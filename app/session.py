"""Session manager: in-memory state + interview state machine.

Python = governance. All hard requirements (question counts, day coverage,
follow-up caps) are enforced here and in planner.py - never by the LLM.

Sessions are kept in-memory by default (the Render/long-lived-container model).
On serverless runtimes (Netlify) an optional file-backed store keeps the
interview state within a warm function instance.
"""

import os
import re
import tempfile

from fastapi import HTTPException

from . import config, planner
from .data_loader import Curriculum
from .evaluator import Evaluator
from .feedback import FeedbackSynthesizer, compute_day_results
from .interviewer import Interviewer
from .llm import LLMClient
from .profiler import build_profile
from .schemas import (
    CoverageState,
    CurrentQuestionState,
    InterviewResponse,
    InterviewState,
    LastEvalState,
    Question,
    Session,
    StartRequest,
    StrategyStep,
    Turn,
    TurnRequest,
)

_DIFFICULTY_LABELS = {1: "FOUNDATIONAL", 2: "INTERMEDIATE", 3: "ADVANCED"}


def _difficulty_label(level: int) -> str:
    return _DIFFICULTY_LABELS.get(level, "INTERMEDIATE")


def _default_store_dir() -> str | None:
    """Best-effort session persistence for serverless runtimes.

    Locally (and on Render) the store stays purely in-memory - the exact
    historical behavior. On AWS Lambda / Netlify functions it falls back to the
    ephemeral /tmp filesystem so interview turns survive function warm-instance
    recycling within a container's lifetime.
    """
    configured = os.getenv("SESSION_STORE_DIR")
    if configured:
        return configured
    if os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
        return os.path.join(tempfile.gettempdir(), "abtalks_sessions")
    return None


class SessionManager:
    def __init__(self, curriculum: Curriculum, llm: LLMClient, store_dir: str | None = None):
        self.curriculum = curriculum
        self.llm = llm
        self.interviewer = Interviewer(llm, curriculum)
        self.evaluator = Evaluator(llm, curriculum)
        self.feedback = FeedbackSynthesizer(llm, curriculum)
        self.store_dir = store_dir if store_dir is not None else _default_store_dir()
        self.sessions: dict[str, Session] = {}
        if self.store_dir:
            os.makedirs(self.store_dir, exist_ok=True)

    # -- lifecycle ---------------------------------------------------------
    def start(self, req: StartRequest) -> InterviewResponse:
        profile = build_profile(req.candidate, self.curriculum)
        session = Session(session_id=req.sessionId, candidate=req.candidate, profile=profile)
        self.sessions[req.sessionId] = session
        self._save(session)

        step = planner.next_step(session)
        question = planner.pick_question(session, step, self.curriculum) if step else None
        if question is not None:
            response = self._ask_main(session, step, question)
            opener = response.reply
        else:
            opener = self.interviewer.wrapup()

        reply = self.interviewer.welcome(profile, req.candidate.get("member", {})) + "\n\n" + opener
        self._record(session, "assistant", reply, meta={"type": "welcome"})
        return self._respond(session, reply)

    def turn(self, req: TurnRequest) -> InterviewResponse:
        session = self._get(req.sessionId)
        if session is None:
            raise HTTPException(status_code=404, detail="Unknown sessionId")
        if session.done:
            raise HTTPException(status_code=409, detail="Interview already completed")

        msg = req.message.strip()
        if not msg:
            return self._respond(
                session, "Take your time - I didn't quite catch that. Could you repeat it?"
            )

        self._record(session, "candidate", msg, meta={"type": "answer"})

        if self._is_end(msg) or session.phase == "WRAPUP":
            resp = self._finalize(session)
        else:
            resp = self._handle_answer(session, msg)
        self._save(session)
        return resp

    # -- per-turn core -------------------------------------------------------
    def _handle_answer(self, session: Session, msg: str) -> InterviewResponse:
        last_eval = None
        if session.current_question_idx >= 0:
            q = session.questions[session.current_question_idx]
            q.answer = msg
            last_eval = self.evaluator.evaluate(q, msg)
            q.evals.append(last_eval)
            if q.parent_idx is not None:
                session.questions[q.parent_idx].evals.append(last_eval)

        if planner.should_wrapup(session):
            return self._wrapup(session)

        tier = planner.decide_followup(session, last_eval)
        if tier:
            return self._ask_followup(session, tier, msg)

        session.followups_used_on_current = 0
        session.phase = "QUESTIONING"
        return self._ask_next(session)

    def _ask_next(self, session: Session) -> InterviewResponse:
        if planner.should_wrapup(session):
            return self._wrapup(session)

        step = planner.next_step(session)
        if step is not None:
            question = planner.pick_question(session, step, self.curriculum)
            if question is not None:
                return self._ask_main(session, step, question)

        # strategy exhausted but MIN not yet met -> keep asking to reach guarantees
        candidate_days = [
            m["day"] for m in session.candidate.get("missions", []) if m.get("passed") is True
        ]
        fallback = planner.fallback_question(session, self.curriculum, candidate_days)
        if fallback is not None:
            step = StrategyStep(day=fallback.day, role="STRENGTH_DEEP", reason=fallback.reason or "Coverage")
            return self._ask_main(session, step, fallback, source="fallback")

        return self._wrapup(session)

    # -- asking -----------------------------------------------------------------
    def _ask_main(self, session: Session, step: StrategyStep, q, source: str | None = None) -> InterviewResponse:
        if planner.should_wrapup(session):
            return self._wrapup(session)  # never ask question MAX_QUESTIONS + 1
        question = Question(
            day=q.day,
            day_title=q.day_title,
            qtype=q.qtype,
            text=q.text,
            expected_points=q.expected_points,
            difficulty=q.difficulty,
            reason=q.reason or step.reason,
            source=source or q.source or "question_bank",
            is_followup=False,
        )
        session.questions.append(question)
        session.current_question_idx = len(session.questions) - 1
        session.days_covered.add(q.day)
        session.followups_used_on_current = 0
        session.phase = "QUESTIONING"

        text = self.interviewer.phrase(session, step, q)
        self._record(session, "assistant", text, meta={"type": "question", "day": q.day})
        return self._respond(session, text)

    def _ask_followup(self, session: Session, tier: str, answer: str) -> InterviewResponse:
        if planner.should_wrapup(session):
            return self._wrapup(session)  # a follow-up must never become question MAX_QUESTIONS + 1
        parent_idx = (
            session.questions[session.current_question_idx].parent_idx
            if session.questions[session.current_question_idx].is_followup
            else session.current_question_idx
        )
        parent = session.questions[parent_idx]
        number = session.followups_used_on_current + 1
        text = self.interviewer.followup(session, tier, parent, answer, number=number)
        fq = Question(
            day=parent.day,
            day_title=parent.day_title,
            qtype="FOLLOWUP",
            text=text,
            expected_points=parent.expected_points,
            difficulty=parent.difficulty,
            reason=f"{tier} follow-up on the candidate's previous answer",
            source="followup",
            is_followup=True,
            parent_idx=parent_idx,
        )
        session.questions.append(fq)
        session.current_question_idx = len(session.questions) - 1
        session.followups_used_on_current += 1
        session.phase = "FOLLOWUP"
        self._record(session, "assistant", text, meta={"type": "followup", "tier": tier, "day": parent.day})
        return self._respond(session, text)

    # -- closing ----------------------------------------------------------------
    def _wrapup(self, session: Session) -> InterviewResponse:
        session.phase = "WRAPUP"
        text = self.interviewer.wrapup()
        self._record(session, "assistant", text, meta={"type": "wrapup"})
        return self._respond(session, text)

    def _finalize(self, session: Session) -> InterviewResponse:
        session.phase = "DONE"
        session.done = True
        results = compute_day_results(session, self.curriculum)
        session.feedback = self.feedback.build(session, results)
        self._record(session, "assistant", "Interview completed.", meta={"type": "close"})
        return self._respond(
            session,
            reply=self.interviewer.closing(),
            done=True,
            feedback=session.feedback,
        )

    # -- response envelope + state metadata ---------------------------------------
    def _respond(
        self,
        session: Session,
        reply: str,
        done: bool = False,
        feedback=None,
    ) -> InterviewResponse:
        return InterviewResponse(
            reply=reply,
            done=done,
            feedback=feedback,
            state=self._state(session),
        )

    def _state(self, session: Session) -> InterviewState:
        questions_asked = len(session.questions)  # every question, follow-ups included
        days_covered = sorted(session.days_covered)

        current = None
        if session.current_question_idx >= 0:
            q = session.questions[session.current_question_idx]
            current = CurrentQuestionState(
                day=q.day,
                title=q.day_title,
                type=q.qtype,
                difficulty=_difficulty_label(q.difficulty),
                reason=q.reason or "",
            )

        # most recent evaluation across the whole transcript (chronological order)
        last_eval = None
        for q in session.questions:
            if q.evals:
                e = q.evals[-1]
                last_eval = LastEvalState(
                    score=e.score,
                    understanding=e.understanding,
                    probe_suggested=e.probe_suggested,
                )

        return InterviewState(
            questions_asked=questions_asked,
            days_covered=days_covered,
            coverage=CoverageState(
                questions_current=questions_asked,
                questions_required=config.MIN_QUESTIONS,
                days_current=len(days_covered),
                days_required=config.MIN_DAYS,
            ),
            tier=session.profile.tier,
            phase=session.phase,
            current_question=current,
            last_eval=last_eval,
        )

    # -- helpers ----------------------------------------------------------------
    @staticmethod
    def _session_file(store_dir: str, session_id: str) -> str:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", session_id)
        return os.path.join(store_dir, f"{safe}.json")

    def _save(self, session: Session) -> None:
        """Persist a session to the store (best-effort - never breaks the flow)."""
        if not self.store_dir:
            return
        try:
            with open(
                self._session_file(self.store_dir, session.session_id), "w", encoding="utf-8"
            ) as f:
                f.write(session.model_dump_json())
        except Exception:
            pass

    def _load(self, session_id: str) -> Session | None:
        if not self.store_dir:
            return None
        try:
            with open(self._session_file(self.store_dir, session_id), encoding="utf-8") as f:
                return Session.model_validate_json(f.read())
        except Exception:
            return None

    def _get(self, session_id: str) -> Session | None:
        """Session from memory, falling back to the store (cold-instance recovery)."""
        session = self.sessions.get(session_id)
        if session is None:
            session = self._load(session_id)
            if session is not None:
                self.sessions[session_id] = session
        return session

    def _record(self, session: Session, role: str, content: str, meta: dict | None = None) -> None:
        session.transcript.append(Turn(role=role, content=content, meta=meta or {}))

    @staticmethod
    def _is_end(msg: str) -> bool:
        """Detect "please stop" style messages, tolerant of apostrophes/punctuation.

        Exact match against the phrase list after normalisation, plus short
        (<4 words) messages clearly signalling the interview is over. A longer
        answer that merely contains "done" is never treated as ending.
        """
        import re

        low = re.sub(r"['`]|[\.,;:!?]+$", "", msg.lower()).strip()
        phrases = {re.sub(r"['`]", "", p) for p in config.END_PHRASES}
        if low in phrases:
            return True
        words = low.split()
        if len(words) <= 3 and any(w in {"stop", "done", "end", "finish", "conclude", "enough"} for w in words):
            return True
        return False

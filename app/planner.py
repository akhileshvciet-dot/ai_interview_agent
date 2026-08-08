"""Coverage-aware planner.

Python = governance. This module owns the hard requirements:
  - >= MIN_QUESTIONS main questions
  - >= MIN_DAYS distinct curriculum days
  - per-day cap and total cap
The LLM (if available) may refine *which* question is asked, but never the
guarantees. The planner works fully deterministically without any LLM.
"""

from typing import Optional

from . import config
from .data_loader import Curriculum
from .schemas import (
    AnswerEval,
    PlannedQuestion,
    Question,
    Session,
    StrategyStep,
)

FollowupTier = Optional[str]  # "scaffold" | "deepen" | "challenge"


def main_questions(session: Session) -> list[Question]:
    return [q for q in session.questions if not q.is_followup]


def main_count(session: Session) -> int:
    return len(main_questions(session))


def total_count(session: Session) -> int:
    """Every question shown to the candidate - main AND follow-up."""
    return len(session.questions)


def per_day_count(session: Session, day: int) -> int:
    return len([q for q in main_questions(session) if q.day == day])


def remaining_plan(session: Session) -> list[StrategyStep]:
    asked_days = {q.day for q in main_questions(session)}
    return [s for s in session.profile.strategy if s.day not in asked_days]


def coverage_met(session: Session) -> bool:
    return (
        total_count(session) >= config.MIN_QUESTIONS
        and len(session.days_covered) >= config.MIN_DAYS
    )


def _followup_tier_for(score: int) -> FollowupTier:
    if score <= 2:
        return "scaffold"
    if score == 3:
        return "deepen"
    return "challenge"


def decide_followup(session: Session, last_eval: Optional[AnswerEval]) -> FollowupTier:
    """Should we follow up on the last answer? Returns the follow-up tier or None."""
    if last_eval is None:
        return None
    if total_count(session) >= config.MAX_QUESTIONS:
        return None  # hard maximum - never ask a follow-up that would exceed it
    if session.followups_used_on_current >= config.MAX_FOLLOWUPS_PER_QUESTION:
        return None
    score = last_eval.score
    tier = _followup_tier_for(score)
    if tier == "challenge":
        # Challenge a strong claim once, then move on (realistic pressure test).
        if not last_eval.probe_suggested or session.followups_used_on_current >= 1:
            return None
    return tier


def _asked_texts(session: Session, day: int) -> set[str]:
    return {q.text for q in main_questions(session) if q.day == day}


def _generic_question(day: int, curriculum: Curriculum, tier: str) -> PlannedQuestion | None:
    d = curriculum.get(day)
    if not d or not d.objectives:
        return None
    obj = d.objectives[0]
    points = [o.lower()[:40] for o in d.objectives[:3]]
    return PlannedQuestion(
        day=day,
        day_title=d.title,
        qtype="CONCEPT",
        difficulty={"STRONG": 3, "MID": 2, "FOUNDATIONS": 1}[tier],
        text=f"Let's talk about Day {day}: {d.title}. {obj} - how did you approach that, and what did you learn?",
        expected_points=points,
        reason="Auto-generated from curriculum objectives",
        source="fallback",
    )


def pick_question(
    session: Session,
    step: StrategyStep,
    curriculum: Curriculum,
    used_question: Optional[PlannedQuestion] = None,
) -> PlannedQuestion | None:
    """Pick a concrete question for a strategy step.

    `used_question` may come from an LLM planner; if it is invalid (wrong day,
    already asked, breaks coverage) it is ignored and the deterministic bank wins.
    """
    from . import question_bank

    # Validate an LLM-proposed question before ever accepting it.
    if used_question is not None:
        if (
            used_question.day == step.day
            and used_question.text not in _asked_texts(session, used_question.day)
            and per_day_count(session, used_question.day) < config.MAX_QUESTIONS_PER_DAY
        ):
            used_question.reason = step.reason or used_question.reason
            used_question.source = "planner"
            return used_question

    return question_bank.pick(step.day, session.profile.tier, _asked_texts(session, step.day))


def next_step(session: Session) -> StrategyStep | None:
    """The next strategy step whose day can still take a question.

    Returns None once the session is at the hard maximum - the planner can
    never produce a new question when the interview is already full.
    """
    if total_count(session) >= config.MAX_QUESTIONS:
        return None
    for s in remaining_plan(session):
        if per_day_count(session, s.day) < config.MAX_QUESTIONS_PER_DAY:
            return s
    return None


def fallback_question(
    session: Session,
    curriculum: Curriculum,
    candidate_days: list[int],
) -> PlannedQuestion | None:
    """Reach MIN_QUESTIONS when the strategy plan is exhausted.

    Ask a second question on an already-covered day (up to the per-day cap),
    then spill onto any passed day, then skipped days as a last resort.
    """
    from . import question_bank

    if total_count(session) >= config.MAX_QUESTIONS:
        return None

    def try_day(day: int, priority: int) -> PlannedQuestion | None:
        if per_day_count(session, day) >= config.MAX_QUESTIONS_PER_DAY:
            return None
        q = question_bank.pick(day, session.profile.tier, _asked_texts(session, day))
        q = q or _generic_question(day, curriculum, session.profile.tier)
        if q:
            q.source = "fallback"
        return q

    # 1. second questions on days already covered
    for day in sorted(session.days_covered, key=lambda d: -per_day_count(session, d)):
        q = try_day(day, 1)
        if q:
            return q
    # 2. any passed day not yet asked
    for day in candidate_days:
        if day not in session.days_covered:
            q = try_day(day, 2)
            if q:
                return q
    # 3. last resort: skipped days (better than ending too early)
    for m in session.candidate.get("missions", []):
        if m.get("skipped") is True:
            q = try_day(m["day"], 3)
            if q:
                return q
    return None


def should_wrapup(session: Session) -> bool:
    """Termination check, in strict priority order:

    1. Hard maximum reached (>= MAX_QUESTIONS total questions) -> stop,
       even if the minimum coverage guarantee has not been met.
    2. Minimum satisfied (>= MIN_QUESTIONS questions AND >= MIN_DAYS days) -> may stop.
    3. Otherwise keep interviewing.
    """
    if total_count(session) >= config.MAX_QUESTIONS:
        return True
    return (
        total_count(session) >= config.MIN_QUESTIONS
        and len(session.days_covered) >= config.MIN_DAYS
    )

"""Feedback synthesis: per-day aggregates -> spec-compliant Feedback."""

from dataclasses import dataclass, field

from pydantic import BaseModel

from . import config
from .data_loader import Curriculum
from .llm import LLMClient
from .schemas import (
    AnswerEval,
    AssessedDay,
    CoverageDetail,
    Feedback,
    FeedbackDetails,
    HistoricalSignal,
    Session,
)

STRENGTH_THRESHOLD = 3.7
GAP_THRESHOLD = 2.6


def _day_status(score: float) -> str:
    if score >= STRENGTH_THRESHOLD:
        return "strong"
    if score >= GAP_THRESHOLD:
        return "solid"
    return "needs_improvement"


@dataclass
class DayResult:
    day: int
    title: str
    score: float
    questions: int = 0
    notes: list[str] = field(default_factory=list)


class _FeedbackOut(BaseModel):
    summary: str
    strengths: list[str]
    gaps: list[str]
    next: list[str]


def _effective_score(evals: list[AnswerEval]) -> float:
    return max(e.score for e in evals) if evals else 0.0


def compute_day_results(session: Session, curriculum: Curriculum) -> list[DayResult]:
    by_day: dict[int, list[float]] = {}
    notes_by_day: dict[int, list[str]] = {}
    for q in session.questions:
        if q.is_followup:
            continue
        score = _effective_score(q.evals)
        by_day.setdefault(q.day, []).append(score)
        d = curriculum.get(q.day)
        title = d.title if d else f"Day {q.day}"
        notes_by_day.setdefault(q.day, []).append(
            f"Q: {q.text} | score {score:.1f}"
        )
    results = []
    for day, scores in by_day.items():
        d = curriculum.get(day)
        results.append(
            DayResult(
                day=day,
                title=d.title if d else f"Day {day}",
                score=sum(scores) / len(scores),
                questions=len(scores),
                notes=notes_by_day.get(day, []),
            )
        )
    results.sort(key=lambda r: r.day)
    return results


class FeedbackSynthesizer:
    def __init__(self, llm: LLMClient, curriculum: Curriculum):
        self.llm = llm
        self.curriculum = curriculum

    def build(self, session: Session, results: list[DayResult]) -> Feedback:
        historical = self._historical_signals(session, results)
        strengths, gaps = self._interview_findings(results)
        next_steps = self._next_steps(results, historical, session)
        details = self._details(session, results, historical)

        if self.llm.enabled:
            prompt = self._prompt(session, results, historical)
            system = (
                "You write concise, actionable interview feedback for a learner. "
                "Be specific and reference their actual performance. "
                "Return JSON with keys: summary (string), strengths (string[]), "
                "gaps (string[]), next (string[]). Keep each item short and concrete. "
                "CRITICAL: historical cohort signals (attempts/passes from the learning "
                "journey) are NOT interview weaknesses - never list them under gaps."
            )
            out = self.llm.structured(system, prompt, _FeedbackOut)
            if out is not None:
                return Feedback(
                    summary=out.summary or self._summary(session, results, strengths, gaps),
                    strengths=out.strengths or strengths,
                    gaps=out.gaps or gaps,
                    next=out.next or next_steps,
                    details=details,
                )

        return Feedback(
            summary=self._summary(session, results, strengths, gaps),
            strengths=strengths,
            gaps=gaps,
            next=next_steps,
            details=details,
        )

    # -- details ------------------------------------------------------------
    def _details(
        self,
        session: Session,
        results: list[DayResult],
        historical: list[HistoricalSignal],
    ) -> FeedbackDetails:
        assessed = [
            AssessedDay(day=r.day, title=r.title, score=round(r.score, 1), status=_day_status(r.score))
            for r in results
        ]
        return FeedbackDetails(
            overall_score=round((sum(r.score for r in results) / len(results)) if results else 0.0, 1),
            assessed_days=assessed,
            historical_signals_not_assessed=historical,
            coverage=CoverageDetail(questions=len(session.questions), days=len(session.days_covered)),
        )

    def _historical_signals(
        self, session: Session, results: list[DayResult]
    ) -> list[HistoricalSignal]:
        """Cohort learning signals that were NOT probed in this interview.

        Kept strictly separate from interview findings - these are never framed
        as interview weaknesses.
        """
        covered = {r.day for r in results}
        notable = []
        for m in session.candidate.get("missions", []):
            if m["day"] in covered:
                continue
            if m.get("skipped") is True:
                notable.append(m)
            elif m.get("passed") is True and m.get("attempts", 0) >= 3:
                notable.append(m)
            elif m.get("passed") is False:
                notable.append(m)

        notable.sort(key=lambda m: (-(m.get("attempts") or 0), m["day"]))
        out = []
        for m in notable[:5]:
            d = self.curriculum.get(m["day"])
            title = m.get("title") or (d.title if d else f"Day {m['day']}")
            out.append(
                HistoricalSignal(
                    day=m["day"],
                    title=title,
                    attempts=m.get("attempts", 0),
                    status="historical_signal",
                )
            )
        return out

    # -- deterministic path -------------------------------------------------
    def _interview_findings(self, results: list[DayResult]) -> tuple[list[str], list[str]]:
        """Strengths and gaps derived ONLY from what happened in the interview."""
        strengths: list[str] = []
        gaps: list[str] = []

        for r in results:
            if r.score >= STRENGTH_THRESHOLD:
                strengths.append(
                    f"Day {r.day} ({r.title}): strong understanding - explained the system and its trade-offs well"
                )
            elif r.score <= GAP_THRESHOLD:
                gaps.append(
                    f"Day {r.day} ({r.title}): struggled to explain core concepts clearly"
                )

        if not strengths:
            strengths.append("Showed willingness to engage with all questions")
        if not gaps:
            gaps.append("No critical gaps observed - focus on depth for senior-level questions")

        return strengths[:4], gaps[:4]

    def _next_steps(
        self,
        results: list[DayResult],
        historical: list[HistoricalSignal],
        session: Session,
    ) -> list[str]:
        steps: list[str] = []
        for r in results:
            if r.score <= GAP_THRESHOLD:
                steps.append(self._next_for(r))
        for h in historical:
            steps.append(self._next_for_historical(h))
        if not steps:
            steps.append("Re-attempt a mock interview after reviewing your capstone architecture")
        return steps[:5]

    def _next_for_historical(self, h: HistoricalSignal) -> str:
        d = self.curriculum.get(h.day)
        if d and d.tools:
            return (
                f"Revisit Day {h.day} ({h.title}) - rework the {', '.join(d.tools[:3])} "
                "pipeline and explain each step out loud"
            )
        return f"Review Day {h.day} ({h.title}) objectives and practice explaining them"

    def _next_for(self, r: DayResult) -> str:
        d = self.curriculum.get(r.day)
        if d and d.tools:
            return (
                f"Revisit Day {r.day} ({r.title}) - rework the {', '.join(d.tools[:3])} "
                "pipeline and explain each step out loud"
            )
        return f"Review Day {r.day} ({r.title}) objectives and practice explaining them"

    def _summary(
        self,
        session: Session,
        results: list[DayResult],
        strengths: list[str],
        gaps: list[str],
    ) -> str:
        name = session.candidate.get("member", {}).get("name", "the candidate").split()[0]
        n = len(results)
        if n == 0:
            base = f"{name} completed the interview."
        else:
            avg = sum(r.score for r in results) / n
            level = "strong" if avg >= 3.7 else ("solid" if avg >= 2.8 else "developing")
            strong_days = ", ".join(f"Day {r.day}" for r in results if r.score >= STRENGTH_THRESHOLD) or "none"
            real_gaps = [r for r in results if r.score <= GAP_THRESHOLD]
            gap_note = (
                "Key gaps remain in the areas listed below."
                if real_gaps
                else "No major gaps surfaced."
            )
            base = (
                f"{name} gave a {level} interview overall (average score {avg:.1f}/5 across {n} topics). "
                f"Strongest on: {strong_days}. {gap_note}"
            )
        if self._max_reached_before_coverage(session):
            return (
                base + " The interview reached the maximum question limit "
                f"({config.MAX_QUESTIONS}) before full curriculum coverage could be completed."
            )
        return base

    @staticmethod
    def _max_reached_before_coverage(session: Session) -> bool:
        return (
            len(session.questions) >= config.MAX_QUESTIONS
            and len(session.days_covered) < config.MIN_DAYS
        )

    def _prompt(self, session: Session, results: list[DayResult], historical: list[HistoricalSignal]) -> str:
        lines = [f"CANDIDATE: {session.candidate.get('member', {}).get('name')}"]
        lines.append("PER-DAY RESULTS (interview findings only):")
        for r in results:
            lines.append(f"- Day {r.day} ({r.title}): avg score {r.score:.1f}/5")
            for n in r.notes:
                lines.append(f"    {n}")
        if self._max_reached_before_coverage(session):
            lines.append(
                f"NOTE: The interview hit the hard maximum of {config.MAX_QUESTIONS} questions "
                "before the full curriculum could be covered. The summary MUST state clearly "
                "that the maximum question limit was reached before full curriculum coverage."
            )
        if historical:
            lines.append("HISTORICAL COHORT SIGNALS (NOT assessed in this interview - keep OUT of gaps):")
            for h in historical:
                lines.append(f"- Day {h.day} ({h.title}): attempts={h.attempts}, status={h.status}")
        return "\n".join(lines)

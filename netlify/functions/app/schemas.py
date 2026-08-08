"""Pydantic models: wire contract (verified against technical-spec.md) + internal state."""

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Wire contract - POST /api/interview
# ---------------------------------------------------------------------------
class StartRequest(BaseModel):
    sessionId: str
    candidate: dict[str, Any]


class TurnRequest(BaseModel):
    sessionId: str
    message: str


class Feedback(BaseModel):
    summary: str
    strengths: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    next: list[str] = Field(default_factory=list)
    details: Optional["FeedbackDetails"] = None


class AssessedDay(BaseModel):
    day: int
    title: str
    score: float
    status: str  # strong | solid | needs_improvement


class HistoricalSignal(BaseModel):
    day: int
    title: str
    attempts: int
    status: str  # historical_signal


class CoverageDetail(BaseModel):
    questions: int
    days: int


class FeedbackDetails(BaseModel):
    overall_score: float
    assessed_days: list[AssessedDay] = Field(default_factory=list)
    historical_signals_not_assessed: list[HistoricalSignal] = Field(default_factory=list)
    coverage: CoverageDetail


class CoverageState(BaseModel):
    questions_current: int
    questions_required: int
    days_current: int
    days_required: int


class CurrentQuestionState(BaseModel):
    day: int
    title: str = ""
    type: str
    difficulty: str  # FOUNDATIONAL | INTERMEDIATE | ADVANCED
    reason: str = ""


class LastEvalState(BaseModel):
    score: int
    understanding: str = ""
    probe_suggested: bool = False


class InterviewState(BaseModel):
    questions_asked: int
    days_covered: list[int] = Field(default_factory=list)
    coverage: CoverageState
    tier: str
    phase: str
    current_question: Optional[CurrentQuestionState] = None
    last_eval: Optional[LastEvalState] = None


class InterviewResponse(BaseModel):
    reply: str
    done: bool
    feedback: Optional[Feedback] = None
    state: InterviewState


# ---------------------------------------------------------------------------
# Internal state
# ---------------------------------------------------------------------------
Role = Literal["OPEN", "STRENGTH_DEEP", "RISK_PROBE", "GAP_SUPPORTIVE", "CHALLENGE"]
QType = Literal[
    "OPEN", "CONCEPT", "DESIGN", "TRADEOFF", "DEBUG",
    "FOLLOWUP", "PROBE", "SCAFFOLD", "CHALLENGE",
]


class StrategyStep(BaseModel):
    day: int
    role: Role
    reason: str


class CandidateProfile(BaseModel):
    tier: Literal["STRONG", "MID", "FOUNDATIONS"]
    strengths: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    strategy: list[StrategyStep] = Field(default_factory=list)


class PlannedQuestion(BaseModel):
    day: int
    day_title: str
    qtype: QType
    difficulty: int  # 1..3
    text: str
    expected_points: list[str] = Field(default_factory=list)
    reason: str = ""
    source: str = "question_bank"  # question_bank | planner | followup | fallback


class Question(BaseModel):
    """A question actually asked, plus the evals attached to it."""

    day: int
    day_title: str
    qtype: QType
    text: str
    expected_points: list[str] = Field(default_factory=list)
    difficulty: int = 0  # 1..3 (followups inherit the parent's difficulty)
    reason: str = ""
    source: str = "question_bank"  # question_bank | planner | followup | fallback
    is_followup: bool = False
    parent_idx: Optional[int] = None
    answer: str = ""
    evals: list["AnswerEval"] = Field(default_factory=list)


class AnswerEval(BaseModel):
    score: int  # 1..5
    understanding: str = ""
    notes: str = ""
    probe_suggested: bool = False
    source: Literal["llm", "heuristic"] = "heuristic"


class Turn(BaseModel):
    role: Literal["assistant", "candidate"]
    content: str
    meta: dict[str, Any] = Field(default_factory=dict)


class Session(BaseModel):
    session_id: str
    candidate: dict[str, Any]
    profile: CandidateProfile
    phase: Literal["INTRO", "QUESTIONING", "FOLLOWUP", "WRAPUP", "DONE"] = "INTRO"
    transcript: list[Turn] = Field(default_factory=list)
    questions: list[Question] = Field(default_factory=list)
    current_question_idx: int = -1
    followups_used_on_current: int = 0
    days_covered: set[int] = Field(default_factory=set)
    done: bool = False
    feedback: Optional[Feedback] = None

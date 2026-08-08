"""Candidate profiling: turn raw candidate signals into an interview strategy.

Cohort performance weighs ~70%, background ~30%, because the PS is about
the learning journey - not generic experience.
"""

from .schemas import CandidateProfile, StrategyStep
from .data_loader import Curriculum

# Core curriculum days that matter most for a technical interview.
CORE_DAYS = {7, 8, 9, 10, 11, 12, 13, 16, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31}

TECH_ROLE_KEYWORDS = (
    "ai", "data", "software", "engineer", "developer", "architect",
    "scientist", "backend", "full-stack", "fullstack", "ml", "devops",
)


def _role_is_technical(role: str) -> bool:
    low = role.lower()
    return any(k in low for k in TECH_ROLE_KEYWORDS)


def _cohort_score(missions: list[dict], signals: dict) -> float:
    """0..1 cohort performance score."""
    completed = max(signals.get("missionsCompleted", 0), 1)
    first_try = signals.get("missionsFirstTry", 0)
    failed = [m for m in missions if m.get("passed") is False]
    attempts = sum(m.get("attempts", 0) for m in missions)
    max_possible = max(len(missions) * 5, 1)

    first_try_ratio = first_try / completed
    attempt_penalty = min(1.0, attempts / max_possible)
    failed_ratio = min(1.0, len(failed) / max(len(missions), 1))

    score = (
        0.45 * first_try_ratio
        + 0.15 * min(1.0, completed / 31.0)
        + 0.20 * (1.0 - attempt_penalty)
        + 0.20 * (1.0 - failed_ratio)
    )
    return max(0.0, min(1.0, score))


def _background_score(member: dict) -> float:
    years = member.get("yearsExperience", 0)
    technical = _role_is_technical(member.get("jobRole", ""))
    return 0.6 * technical + 0.4 * min(1.0, years / 12.0)


def compute_tier(candidate: dict) -> str:
    missions = candidate.get("missions", [])
    signals = candidate.get("signals", {})
    member = candidate.get("member", {})
    cohort = _cohort_score(missions, signals)
    background = _background_score(member)
    total = 0.7 * cohort + 0.3 * background

    failed = [m for m in missions if m.get("passed") is False]
    completed = max(signals.get("missionsCompleted", 0), 1)
    first_try_ratio = signals.get("missionsFirstTry", 0) / completed

    if total >= 0.75 and not failed and first_try_ratio >= 0.7:
        return "STRONG"
    if total <= 0.45 or len(failed) >= 2 or first_try_ratio < 0.35:
        return "FOUNDATIONS"
    return "MID"


def build_profile(candidate: dict, curriculum: Curriculum) -> CandidateProfile:
    missions = candidate.get("missions", [])
    signals = candidate.get("signals", {})
    member = candidate.get("member", {})

    passed = {m["day"]: m for m in missions if m.get("passed") is True}
    failed = [m for m in missions if m.get("passed") is False]
    skipped = [m for m in missions if m.get("skipped") is True]

    def title(day: int) -> str:
        d = curriculum.get(day)
        return d.title if d else f"Day {day}"

    # strengths: first-try passes (attempts == 1), prefer core days
    first_try_days = sorted(
        (m for m in missions if m.get("passed") is True and m.get("attempts", 1) == 1),
        key=lambda m: (m["day"] in CORE_DAYS, -m["day"]),
        reverse=True,
    )
    strengths = [f"Day {m['day']}: {title(m['day'])}" for m in first_try_days[:4]]

    # risks: high-attempt passes (>=3) and failed missions
    hard_passes = [m for m in passed.values() if m.get("attempts", 0) >= 3]
    risks = [
        f"Day {m['day']}: {title(m['day'])} (passed after {m['attempts']} attempts)"
        for m in sorted(hard_passes, key=lambda m: -m.get("attempts", 0))[:3]
    ]
    risks += [
        f"Day {m['day']}: {title(m['day'])} (not passed after {m['attempts']} attempts)"
        for m in failed[:2]
    ]

    # gaps: skipped core days + failed days, framed as topics to probe
    skipped_core = [m for m in skipped if m["day"] in CORE_DAYS]
    gaps = [f"Day {m['day']}: {title(m['day'])}" for m in skipped_core[:3]]
    gaps += [f"Day {m['day']}: {title(m['day'])}" for m in failed[:2]]

    strategy = _build_strategy(missions, first_try_days, failed, skipped, curriculum, signals)
    return CandidateProfile(
        tier=compute_tier(candidate),
        strengths=strengths,
        risks=risks,
        gaps=gaps,
        strategy=strategy,
    )


def _build_strategy(
    missions: list[dict],
    first_try_days: list[dict],
    failed: list[dict],
    skipped: list[dict],
    curriculum: Curriculum,
    signals: dict,
) -> list[StrategyStep]:
    passed = {m["day"]: m for m in missions if m.get("passed") is True}
    core_passed = [d for d in sorted(passed, key=lambda x: -passed[x].get("attempts", 0)) if d in CORE_DAYS]
    all_passed_sorted = sorted(passed, key=lambda x: -passed[x].get("attempts", 0))

    def t(day: int) -> str:
        d = curriculum.get(day)
        return d.title if d else f"Day {day}"

    steps: list[StrategyStep] = []

    # 1. Opener: capstone (day 31) if completed, else the candidate's hardest-passed day.
    #    Degrades gracefully for sparse/empty profiles (still interviewable on the capstone).
    if 31 in passed:
        opener = 31
    elif core_passed:
        opener = core_passed[0]
    elif all_passed_sorted:
        opener = all_passed_sorted[0]
    else:
        opener = 31
    steps.append(StrategyStep(day=opener, role="OPEN", reason="Capstone warm-up - opens the interview on their own work"))

    # 2-3. Strength deep dives: first-try core days not already used.
    strength_days = [
        m["day"] for m in first_try_days
        if m["day"] in CORE_DAYS and m["day"] != opener
    ][:2]
    for d in strength_days:
        steps.append(StrategyStep(day=d, role="STRENGTH_DEEP", reason="Passed on first attempt - deep dive into implementation"))

    # 4. Risk probe: failed days, then high-attempt passes.
    risk_days = [m["day"] for m in failed]
    if not risk_days:
        risk_days = [
            d for d in core_passed
            if d != opener and d not in strength_days and passed[d].get("attempts", 0) >= 3
        ][:1]
    for d in risk_days[:1]:
        steps.append(StrategyStep(day=d, role="RISK_PROBE", reason="Multiple attempts / not passed - probe understanding supportively"))

    # 5. Gap supportive: skipped core days.
    gap_days = [m["day"] for m in skipped if m["day"] in CORE_DAYS and m["day"] not in {s.day for s in steps}]
    for d in gap_days[:1]:
        steps.append(StrategyStep(day=d, role="GAP_SUPPORTIVE", reason="Skipped topic - test knowledge supportively"))

    # 6. Fill to >= MIN_QUESTIONS distinct days with remaining core passed days,
    #    so the plan alone can satisfy the coverage guarantee.
    from . import config

    target = max(4, config.MIN_QUESTIONS)
    for d in core_passed:
        if d not in {s.day for s in steps}:
            steps.append(StrategyStep(day=d, role="CHALLENGE", reason="Coverage - reinforce with a challenge question"))
        if len(steps) >= target:
            break

    # Fallback: if still < 4 distinct days (sparse candidate), use any passed day.
    for d in all_passed_sorted:
        if len({s.day for s in steps}) >= 4:
            break
        if d not in {s.day for s in steps}:
            steps.append(StrategyStep(day=d, role="STRENGTH_DEEP", reason="Coverage fallback"))

    return steps

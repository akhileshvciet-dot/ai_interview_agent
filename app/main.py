"""FastAPI application: POST /api/interview (single endpoint, no auth).

Contract verified against technical-spec.md:
  - start:  { sessionId, candidate }                    -> { reply, done:false }
  - turn:   { sessionId, message }                      -> { reply, done:false }
  - end:    { reply, done:true, feedback:{summary, strengths[], gaps[], next[]} }
"""

import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError

from .config import LLM_PROVIDER, LLM_MODEL
from .data_loader import load_candidates, load_curriculum
from .llm import LLMClient
from .profiler import build_profile
from .schemas import InterviewResponse, StartRequest, TurnRequest
from .session import SessionManager

app = FastAPI(
    title="ABTalks AI Interview Agent",
    description="Build the interviewer, not the interview.",
    version="1.0.0",
)

curriculum = load_curriculum()
_candidates = load_candidates()
llm = LLMClient()
manager = SessionManager(curriculum, llm)
_profiles = {c["member"]["id"]: build_profile(c, curriculum) for c in _candidates}

_STATIC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static")


def _candidate_blurb(tier: str, member: dict) -> str:
    return {
        "STRONG": "Strong AI systems background",
        "MID": "Solid technical foundation with room to deepen",
        "FOUNDATIONS": "Building foundational AI skills",
    }.get(tier, "AI cohort participant")


def _day_title_map(candidate: dict) -> dict[int, str]:
    titles = {}
    for m in candidate.get("missions", []):
        if m.get("day") is not None:
            titles[m["day"]] = m.get("title", "") or titles.get(m["day"], "")
    return titles


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm": LLM_PROVIDER, "model": LLM_MODEL, "llm_ready": llm.enabled}


@app.get("/api/health")
def health_api_alias() -> dict:
    """Netlify rewrites /health through the function's /api prefix - mirror it."""
    return health()


@app.get("/api/candidates")
def list_candidates() -> dict:
    items = []
    for c in _candidates:
        member = c["member"]
        profile = _profiles[member["id"]]
        titles = _day_title_map(c)
        skipped = [m for m in c.get("missions", []) if m.get("skipped") is True]
        signals = c.get("signals", {})
        items.append(
            {
                "id": member["id"],
                "name": member["name"],
                "role": member["jobRole"],
                "years_experience": member.get("yearsExperience", 0),
                "education": member.get("education", ""),
                "blurb": _candidate_blurb(profile.tier, member),
                "profile": {
                    "tier": profile.tier,
                    "strengths": profile.strengths,
                    "risk_areas": profile.risks,
                    "skipped": [{"day": m["day"], "title": titles.get(m["day"], m.get("title", ""))} for m in skipped],
                    "target_days": [
                        {"day": s.day, "title": titles.get(s.day) or (curriculum.summary(s.day).split("\n")[0] if curriculum.get(s.day) else f"Day {s.day}")}
                        for s in profile.strategy
                    ],
                    "learning_signals": {
                        "missions_completed": signals.get("missionsCompleted", 0),
                        "missions_first_try": signals.get("missionsFirstTry", 0),
                        "commit_days": signals.get("commitDays", 0),
                    },
                },
                "data": c,
            }
        )
    return {"candidates": items, "total": len(items)}


@app.get("/", include_in_schema=False)
def demo_ui():
    path = os.path.join(_STATIC, "index.html")
    if os.path.exists(path):
        return FileResponse(path)
    # On Netlify the UI ships as a static site (publish = "static"); the bundle
    # has no index.html, so fall back gracefully when the function is hit directly.
    return JSONResponse(
        status_code=404,
        content={"detail": "The demo UI is published as the static site root - open the site URL."},
    )


@app.post("/api/interview", response_model=InterviewResponse)
def interview(payload: dict) -> InterviewResponse:
    try:
        if "message" in payload:
            req = TurnRequest(**payload)
            return manager.turn(req)
        req = StartRequest(**payload)
        return manager.start(req)
    except ValidationError:
        raise HTTPException(status_code=422, detail="Invalid payload - expected {sessionId, candidate} or {sessionId, message}")
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=f"Internal error: {exc}")

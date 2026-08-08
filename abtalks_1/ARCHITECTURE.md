# AI Interview Agent — Architecture Design

**Hackathon**: ABTalks AI Cohort · "The Interview Agent"
**Stack**: Python 3.11+ · FastAPI · OpenAI-compatible LLM (Ollama local / OpenAI / Groq)

---

## 1. Design Principles

1. **Personalized, not scripted.** Every question is chosen from the candidate's actual learning journey (missions passed/failed/skipped, attempts, signals, background).
2. **Deterministic coverage, adaptive content.** Hard guarantees (≥8 questions, ≥4 days) come from explicit planning logic; the *quality* of questions comes from the LLM.
3. **A real interview, not a quiz.** Open-ended opener on their capstone, follow-ups that dig into the last answer, low-stakes probes of weak/skipped areas, and a wrap-up.
4. **Python = governance, LLM = intelligence.** The LLM never decides the requirements. Hard guarantees (≥8 questions, ≥4 days, caps) live in Python logic; the LLM only makes conversations smarter. The system works end-to-end even with the LLM unplugged.
5. **Dogfood the cohort.** The architecture mirrors what learners studied: RAG-ish retrieval of objectives, prompt engineering, agentic orchestration, structured outputs (Pydantic), deployment with Docker.

> **Core selling point: "build the interviewer, not the interview."** The demo story is the *conversation* — the agent understands an answer, notices a weakness or an interesting claim, challenges it with a contextual follow-up, connects it to the candidate's actual cohort journey, and moves on. Architecture is a means to that end, never the pitch itself.

---

## 2. System Overview

```
                  ┌────────────────────────────────────────────────┐
   POST /api/interview                                              │
   {sessionId, candidate|message}                                   │
                  ▼                                                │
┌──────────────────────────────────────────────────────┐            │
│  FASTAPI API LAYER (app/main.py)                    │            │
│  • validates request shape (start vs turn)          │            │
│  • delegates to SessionManager                      │            │
└──────────────────────────┬───────────────────────────┘            │
                           ▼                                       │
┌──────────────────────────────────────────────────────┐            │
│  SESSION MANAGER (app/session.py)                   │            │
│  • in-memory store keyed by sessionId (no persistence)│           │
│  • owns the interview state machine                 │            │
└──────────┬───────────────┬───────────────┬───────────┘            │
           ▼               ▼               ▼                        │
┌──────────────┐  ┌────────────────┐  ┌──────────────────┐          │
│ PROFILER     │  │ PLANNER        │  │ EVALUATOR        │          │
│ (1x / start) │  │ (per turn)     │  │ (per answer)     │          │
│ tier+risks   │  │ next question  │  │ score + notes    │          │
└──────┬───────┘  └───────┬────────┘  └────────┬─────────┘          │
       │                  │                    │                     │
       │         ┌────────▼────────┐           │                     │
       │         │ QUESTION BANK   │           │                     │
       │         │ (seed per day)  │           │                     │
       │         └────────┬────────┘           │                     │
       ▼                  ▼                    ▼                     │
┌──────────────────────────────────────────────────────┐            │
│  LLM ADAPTER (app/llm.py) — OpenAI-compatible        │            │
│  • Ollama (offline demo) / OpenAI / Groq             │            │
│  • JSON-mode structured outputs (Pydantic)           │            │
└───────────────┬──────────────────────────┬───────────┘            │
                │                          │                        │
                ▼                          ▼                        │
        interviewer/phrasing          FEEDBACK SYNTHESIZER          │
        + follow-up generation        (summary/strengths/gaps/next) │
```

**Multi-agent pattern** (matches cohort Day 21–22): three specialized roles —
- **Planner** decides *what to ask next* (topic, day, type, difficulty).
- **Interviewer** turns the plan into *human, conversational wording* and generates follow-ups.
- **Evaluator** scores each answer and writes per-day notes.

---

## 3. Interview State Machine

Session state (per `sessionId`):

```python
@dataclass
class Session:
    session_id: str
    candidate: dict              # raw candidate object
    profile: CandidateProfile    # profiler output
    phase: str                   # INTRO | QUESTIONING | FOLLOWUP | WRAPUP | DONE
    transcript: list[Turn]       # {role, content, meta}
    questions: list[Question]    # asked questions (day, type, difficulty)
    days_covered: set[int]       # curriculum days asked so far
    eval_log: list[AnswerEval]   # evaluator results per question
    plan: deque[PlannedTopic]    # remaining planned topics
    pending_followups: int       # follow-ups left on current answer
    done: bool
```

| Phase | Trigger | Behavior |
|---|---|---|
| `INTRO` | start request | Welcome; open with capstone warm-up question |
| `QUESTIONING` | normal turn | Planner picks next planned topic → interviewer asks |
| `FOLLOWUP` | weak/interesting answer | 1–2 short dig-in questions on same day (max 2 per question) |
| `WRAPUP` | coverage met OR user ends | "Anything to add?" → finalize |
| `DONE` | wrap-up turn processed | Return `done: true` + feedback |

**Transitions & guarantees**
- `QUESTIONING` → `FOLLOWUP` when the latest answer scores ≤2 (weak) or has notable claims worth probing (max 2 follow-ups per question).
- Follow-up ends → back to `QUESTIONING`; next plan entry must not repeat a day already at 2 questions.
- **Termination**: `questions_asked ≥ 8` AND `days_covered ≥ 4` AND plan exhausted → `WRAPUP`. Absolute cap of 12 questions and 3 follow-ups/day prevent infinite sessions.
- User can say "end interview / that's all / stop" at any point → `WRAPUP` (still produces feedback).
- `done: true` sessions reject further turns with the final feedback.

---

## 4. Candidate Profiling (personalization core)

Runs once at session start. Produces `CandidateProfile`:

```python
class CandidateProfile:
    tier: str            # "STRONG" | "MID" | "FOUNDATIONS"
    strengths: list[str] # first-try passes, role/experience fit
    risks: list[str]     # failed missions, high-attempt missions
    gaps: list[str]      # skipped / failed topics worth a supportive probe
    strategy: list[StrategyStep]  # ordered interview plan
```

**The profiler outputs an interview strategy, not just attributes.** Candidate signals are compiled once into an ordered plan, so the interview is *driven by their journey*:

```python
class StrategyStep:
    day: int
    role: str   # OPEN | STRENGTH_DEEP | RISK_PROBE | GAP_SUPPORTIVE | CHALLENGE
    reason: str # why this topic now (e.g., "passed on first try", "3 attempts")
```

Interview strategy template (per candidate):
1. `OPEN` — capstone opener ("walk me through what you built"), regardless of tier.
2. `STRENGTH_DEEP` — a first-try-pass core day, deep-dive design/trade-off questions.
3. `STRENGTH_DEEP` / core day #2.
4. `RISK_PROBE` — a failed or high-attempt day, asked supportively.
5. `GAP_SUPPORTIVE` — an adjacent skipped/failed topic, framed as low-stakes ("a lot of candidates find X tricky — where did you land on it?").
6. `CHALLENGE` — end on a strength, pushing depth.

**Tier weighting — cohort beats experience.** The learning journey dominates the difficulty call; background only nudges it. Composite score ≈ 70% cohort performance (first-try ratio, failed missions, total attempts, missions completed) + 30% background (role keywords + years). Example signals that move tiers:
- `FOUNDATIONS`: ≥2 failed missions, or first-try ratio < 0.4, or low completion + non-engineering role.
- `STRONG`: 0 failures, first-try ratio ≥ 0.8, high completion, technical role.
- `MID`: everything else.

**Tier affects difficulty & framing**:
- `STRONG`: trade-off and system-design depth ("vector search vs SQL", "how would you scale retrieval").
- `MID`: build walkthroughs ("walk me through your retrieval engine").
- `FOUNDATIONS`: scaffolded concepts, supportive hints, more follow-ups on clarity.

---

## 5. Question Plan & Coverage

**Hybrid question generation** (reliable + realistic):
- A **seed question bank** (`question_bank.py`) keyed by curriculum day, built from that day's `objectives`/`tools`. Each entry: `{day, type, difficulty, text, expected_points}`. Guarantees the ≥8 questions / ≥4 days minimum even if the LLM degrades.
- The **Planner** uses the LLM to adapt: re-order topics, pick difficulty, or generate fresh questions from objectives.

**Question types**
| Type | Example |
|---|---|
| `OPEN` | "Walk me through the system you built for your capstone." |
| `CONCEPT` | "Why does RAG reduce hallucination compared to raw prompting?" |
| `DESIGN` | "How would you add metadata filtering to your vector search?" |
| `TRADEOFF` | "SQL vs vector search for structured plans/claims — when do you pick each?" |
| `DEBUG` | "Retrieval returns irrelevant chunks. How do you diagnose it?" |
| `FOLLOWUP` | Short, derived from the candidate's last answer. |
| `PROBE` | Low-stakes surface of a skipped/failed area. |

**Coverage tracking** (enforced in `planner.py`, not by the LLM):
- `questions_asked` counts **main questions only** — follow-ups never inflate the ≥8 requirement.
- `days_covered` set, per-day caps (max 2 main questions/day).
- Planner cannot emit a question that breaks coverage; it must pick another planned topic.

**Follow-up strategy = the differentiator.** Follow-ups are *contextual and score-driven*, never "can you elaborate?":

| Last answer score | Interviewer move | Example |
|---|---|---|
| 1–2 (weak) | **Scaffold** — simpler diagnostic, same day | "Before the LLM generates the answer, what does the retriever actually return?" |
| 3 (average) | **Deepen** — one level deeper | "What factors would affect retrieval quality?" |
| 4–5 (strong) | **Challenge** — test the engineering claim | "You chose FAISS for speed. What breaks when you need frequent metadata filtering on 10M vectors?" |

Rules: max 2 follow-ups per main question; a follow-up is *generated from the candidate's actual last answer* (the interviewer quotes their claim, e.g., "you said speed was the deciding factor…"), so it reads like a human interviewer pressing on a specific point. A follow-up that earns a strong recovery score counts toward the day (growth is rewarded).

---

## 6. LLM Adapter & Structured Outputs

```python
class LLMClient:               # app/llm.py
    def chat(messages) -> str          # free-form (interviewer phrasing)
    def structured(prompt, model: type[BaseModel]) -> BaseModel  # JSON mode
```

- Config via env: `LLM_PROVIDER=ollama|openai|groq`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`.
- Default demo runs fully **offline with Ollama** (e.g., `qwen2.5-coder` or any chat model) — same tooling as curriculum Day 2.
- **Evaluator** returns Pydantic `AnswerEval {score: 1..5, understanding: str, notes: str, probe_suggested: bool}`.
- **Planner** returns `PlanDecision {day, question_type, difficulty, reason, new_question?}`.
- **Feedback** returns `Feedback {summary, strengths: [], gaps: [], next: []}`.
- If JSON parsing fails, fall back to deterministic bank selection + heuristic eval (below).

---

## 7. Evaluation & Feedback

**Scoring rubric** (per answer, used by Evaluator):
| Score | Signal |
|---|---|
| 1 | Incorrect / no understanding |
| 2 | Vague, high-level, missing specifics |
| 3 | Correct core concept, limited depth |
| 4 | Correct + specific (names tools, trade-offs) |
| 5 | Deep engineering judgment + concrete examples |

Per-day aggregates are computed from `eval_log` (day score = average of that day's main-question scores, with follow-up recovery reflected in the question score). Fallback heuristic eval (no-LLM): keyword/TF-overlap against `expected_points` + answer length + coverage of key terms.

**Feedback synthesis** (`feedback.py`) → spec-compliant shape:

| Field | Source |
|---|---|
| `summary` | Narrative: overall impression across covered days |
| `strengths[]` | Days with avg score ≥4 + profile first-try signals |
| `gaps[]` | Days with avg score ≤2.5, failed missions, or probed skipped areas |
| `next[]` | Concrete actions: "Review Day 10 objectives — query routing", "Revisit ChromaDB metadata filtering", each mapped to a real curriculum day/tool |

---

## 8. API Contract (verified against `technical-spec.md`)

```
POST /api/interview            # single endpoint, no auth
```

**Start** (first request — carries `candidate`):
```json
{ "sessionId": "abc-123", "candidate": { ...candidate.json object } }
```
→ `{ "reply": "Welcome. Let's begin your interview.", "done": false }`
(our reply leads with the spec's welcome line, then asks the capstone opener)

**Conversation turn** (every subsequent request — carries `message`):
```json
{ "sessionId": "abc-123", "message": "..." }
```
→ `{ "reply": "...", "done": false }`

**End** (when the interview completes):
```json
{ "reply": "Interview completed.",
  "done": true,
  "feedback": { "summary": "...", "strengths": [], "gaps": [], "next": [] } }
```

Verified spec details:
- Feedback field types: `summary: string`, `strengths/gaps/next: string[]` (concise, actionable).
- State is maintained server-side keyed by the supplied `sessionId`; the `candidate` object follows the `candidate.json` schema (`member` + `missions` + `signals`).
- The spec's response bodies are illustrative; the important part is the conversational loop ending in `done: true` + structured feedback. We stay byte-compatible with the field names above.

**Errors**: unknown `sessionId` → `404`; turn on a `done` session → `409` with existing feedback; bad shape → `422` (Pydantic).

---

## 9. Project Layout

```
abtalks_1/
├─ app/
│  ├─ main.py            # FastAPI app, POST /api/interview, GET /health
│  ├─ config.py          # env-based LLM config
│  ├─ schemas.py         # request/response Pydantic models
│  ├─ data_loader.py     # load curriculum.json, candidates.json
│  ├─ profiler.py        # CandidateProfile: tier/strengths/risks/target_days
│  ├─ planner.py         # coverage-aware next-question decisions
│  ├─ question_bank.py   # seed questions per day (fallback + grounding)
│  ├─ interviewer.py     # conversational phrasing + follow-up generation
│  ├─ evaluator.py       # AnswerEval (LLM + heuristic fallback)
│  ├─ feedback.py        # final Feedback synthesis
│  ├─ session.py         # in-memory session store + state machine
│  └─ llm.py             # OpenAI-compatible client (Ollama/OpenAI/Groq)
├─ data/curriculum.json
├─ data/candidates.json
├─ tests/test_interview.py   # end-to-end via TestClient + mocked LLM
├─ demo/
│  └─ ui.py              # (optional) Streamlit demo frontend
├─ Dockerfile
├─ requirements.txt
├─ .env.example
└─ README.md             # setup, run, curl examples
```

---

## 10. Robustness & Failure Handling

- **LLM down / slow**: question bank supplies the next question; evaluator uses heuristic scoring; feedback falls back to profile signals + eval_log.
- **JSON-mode failures**: re-request once, then fallback (bank/heuristic).
- **Retries & timeouts** on LLM calls (mirrors Day 24 production hardening).
- **Session TTL**: optional eviction of stale sessions to bound memory (out of scope per spec, but cheap to add).

---

## 11. Optional Stretch Goals (nice for judging)

1. **RAG over curriculum** — embed objectives locally (ChromaDB + sentence-transformers) and have the Planner retrieve the most relevant objective for the next question. Demonstrates the cohort's own RAG + vector DB content.
2. **Streaming replies** (SSE) — Day 18 skills.
3. **Demo frontend** — Streamlit chat UI wired to the endpoint (Day 17).
4. **Docker + health checks** — Day 28 deployment story, one-command `docker run`.
5. **LLM-as-judge eval** of the interviewer itself — Day 25 skills, great for the pitch.

---

## 12. Build Order (hackathon sprint)

1. **M0 — Foundation**: FastAPI + Pydantic schemas, data loaders, session store, `POST /api/interview` returns a valid start reply.
2. **M1 — Core interview (NO LLM)**: profiler → strategy, question bank, coverage-aware planner, state machine. **The full ≥8 questions / ≥4 days interview already works deterministically** — this is the reliability backbone.
3. **M2 — Intelligence**: LLM adapter (Ollama/OpenAI/Groq) → interviewer wording, answer evaluation, score-driven follow-ups (scaffold/deepen/challenge).
4. **M3 — Feedback**: per-day aggregates → strengths/gaps/next; `done: true` contract.
5. **M4 — Polish**: tests (mocked LLM), Docker, README, demo UI. *Only after M1–M3 work*: RAG-over-curriculum, SSE streaming, LLM-as-judge.

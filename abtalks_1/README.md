# ABTalks AI Interview Agent

> **Build the interviewer, not the interview.**

A personalized, multi-turn technical interview agent for the ABTalks AI Cohort.
It interviews each candidate about the *actual systems they built* during the
31-day program, adapts difficulty and follow-ups to their performance, and
delivers structured feedback at the end.

## Highlights

- **Personalized by design.** The agent reads the candidate's learning journey
  (missions passed/failed/skipped, attempts, commit days) and turns it into an
  interview strategy: open on their capstone, deep-dive their strengths, probe
  their risks, supportively test skipped topics.
- **Real interview, not a quiz.** Score-driven follow-ups:
  weak answer → *scaffold*, average answer → *deepen*, strong answer →
  *challenge* the specific claim they made.
- **Python = governance, LLM = intelligence.** Hard guarantees live in code —
  ≥8 questions, ≥4 curriculum days, follow-up caps — so the interview is
  reliable even with the LLM unplugged. The LLM (Ollama/OpenAI/Groq) only makes
  the conversation smarter.
- **Dogfoods the cohort.** The system mirrors what learners studied: prompt
  engineering, agentic orchestration (profiler → planner → interviewer →
  evaluator → feedback), structured outputs (Pydantic), and Docker deployment.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open the demo UI at http://localhost:8000 or drive the API directly.

### LLM configuration

The agent runs fully offline with **no LLM** (deterministic mode). To enable
conversational intelligence, point it at an OpenAI-compatible endpoint:

```bash
# Local (Ollama) - recommended for offline demo
LLM_PROVIDER=ollama LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:7b

# Hosted
LLM_PROVIDER=openai  LLM_BASE_URL=https://api.openai.com/v1 LLM_MODEL=gpt-4o-mini LLM_API_KEY=sk-...
LLM_PROVIDER=groq    LLM_BASE_URL=https://api.groq.com/openai/v1 LLM_MODEL=llama-3.3-70b-versatile LLM_API_KEY=...
```

Copy `.env.example` to `.env` and edit. The client probes the endpoint at
startup and self-disables (falling back to the deterministic engine) if the
model is unreachable.

## API contract (`POST /api/interview`, no auth)

**Start**
```json
{ "sessionId": "abc-123", "candidate": { ...candidate.json object } }
```
→ `{ "reply": "Welcome. Let's begin your interview. ...", "done": false }`

**Conversation turn**
```json
{ "sessionId": "abc-123", "message": "..." }
```
→ `{ "reply": "...", "done": false }`

**End**
```json
{ "reply": "Interview completed.", "done": true,
  "feedback": { "summary": "...", "strengths": [], "gaps": [], "next": [] } }
```

Errors: `404` unknown sessionId, `409` turn after completion, `422` bad shape.

```bash
curl -X POST http://localhost:8000/api/interview -H "Content-Type: application/json" \
  -d '{"sessionId":"abc-123","candidate":{}}'     # start (full candidate object)
curl -X POST http://localhost:8000/api/interview -H "Content-Type: application/json" \
  -d '{"sessionId":"abc-123","message":"..."}'    # turn
```

## Deploy on Netlify (serverless)

The repo ships a Netlify-ready layout:

- `netlify.toml` — build/publish config plus `/api/*` and `/health` redirects
  into a single FastAPI function (pins Python 3.13, see `.python-version`).
- `netlify/functions/api.py` — Mangum adapter + an ASGI middleware that maps
  Netlify's `/.netlify/functions/api/...` mount onto FastAPI's routes.
- `netlify/functions/requirements.txt` — function deps (adds `mangum`).
- `scripts/prepare_netlify.py` — the build command; copies `app/` and `data/`
  into `netlify/functions/` so `zip-it-and-ship-it` bundles them with the function.

Deploy steps:

1. Push this repo to GitHub and connect it in the Netlify dashboard
   (build command, publish directory, and functions are all read from
   `netlify.toml`).
2. That's it. The function runs in **deterministic mode** (`LLM_PROVIDER=off`
   is enforced by the handler), so no API keys are required. To enable a hosted
   LLM later, set `LLM_PROVIDER`/`LLM_BASE_URL`/`LLM_MODEL`/`LLM_API_KEY` in the
   Netlify dashboard environment variables.
3. Verify locally first: `python scripts/prepare_netlify.py`, then
   `netlify dev` (or `netlify functions:serve`), or run
   `python scripts/verify_netlify.py`.

Note: Netlify functions are serverless. The interview state is kept in-memory
and mirrored to `/tmp` (best-effort persistence) per warm instance; the demo
UI is designed to restart an interview if a cold start ever resets a session.

## Project layout

```
app/
  main.py          FastAPI app, POST /api/interview, demo UI, /health
  session.py       in-memory session store + interview state machine
  profiler.py      candidate signals -> tier + interview strategy
  planner.py       coverage-aware next-question decisions (governance)
  question_bank.py seed questions per curriculum day (reliability backbone)
  interviewer.py   conversational wording + score-driven follow-ups
  evaluator.py     per-answer scoring (LLM + heuristic fallback)
  feedback.py      per-day aggregates -> strengths/gaps/next
  llm.py           OpenAI-compatible client (Ollama/OpenAI/Groq) w/ probe
  config.py        env config + interview guarantee constants
data/              curriculum.json, candidates.json (provided)
static/index.html  zero-dependency demo chat UI
tests/             unittest suite (deterministic + mocked-LLM paths)
scripts/simulate.py  CLI transcript demo
```

## Tests

```bash
python -m unittest discover -s tests -v
```

Runs the full interview for all 20 candidates, verifies the ≥8 questions /
≥4 days guarantees, follow-up caps, feedback shape, HTTP semantics (404/409/422),
and the LLM code path with a mocked model.

## Demo / judging flow

1. `python scripts/simulate.py` — full scripted interview in the terminal.
2. Open `http://localhost:8000` — pick a candidate profile, interview live.
3. `.venv\Scripts\python.exe scripts/simulate.py --id CAND-006 --weak` — watch
   the interviewer scaffold a non-technical candidate.

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design: the profiler →
planner → interviewer → evaluator → feedback agent pipeline, the state
machine, personalization logic, and how the design maps to the problem
statement requirements.

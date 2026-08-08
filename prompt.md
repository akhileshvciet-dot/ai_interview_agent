# Prompts Used to Build This Project

A record of the key prompts used to design and build the ABTalks AI Interview Agent.

---

## 1. Project Kickoff

```
Build a personalized AI interview agent for an AI cohort program.

The agent should:
- Read a candidate's learning journey (missions passed/failed/skipped, attempts, signals)
- Build a personalized interview strategy based on their actual performance
- Ask 8–10 questions covering at least 4 curriculum days
- Adapt follow-up questions based on the quality of each answer
- Score-driven follow-ups: weak answer → scaffold, average → deepen, strong → challenge
- Produce structured feedback at the end (summary, strengths, gaps, next steps)

The system must work even without an LLM (deterministic fallback using a question bank).
Python handles all hard guarantees. The LLM only makes conversations smarter.

Tech stack: FastAPI, Pydantic, OpenAI-compatible client (Ollama/OpenAI/Groq).
Single endpoint: POST /api/interview — no auth, stateful by sessionId.
```

---

## 2. Architecture Design

```
Design a multi-agent pipeline for the interview system with these roles:

1. Profiler — runs once at session start
   - Input: raw candidate JSON (member, missions, signals)
   - Output: tier (STRONG/MID/FOUNDATIONS), strengths, risks, gaps, interview strategy
   - Cohort performance weighs 70%, background 30%
   - Strategy is an ordered list of StrategyStep(day, role, reason)
   - Roles: OPEN, STRENGTH_DEEP, RISK_PROBE, GAP_SUPPORTIVE, CHALLENGE

2. Planner — runs per turn
   - Owns the coverage guarantee: >=8 questions, >=4 days, per-day cap of 2
   - Never lets the LLM break hard limits
   - Returns the next StrategyStep or None when done

3. Interviewer — converts a planned question into natural spoken wording
   - With LLM: rewords conversationally, references candidate journey
   - Without LLM: uses question text directly

4. Evaluator — scores each answer 1–5
   - 1 = wrong/no understanding, 5 = deep engineering judgment
   - With LLM: structured JSON output
   - Without LLM: keyword overlap heuristic against expected_points

5. Feedback Synthesizer — builds final structured feedback
   - Per-day aggregates → strengths/gaps/next steps
   - Separates interview findings from historical cohort signals
```

---

## 3. Candidate Profiler Prompt (runtime LLM not used — pure Python logic)

The profiler is deterministic Python, but this was the design prompt:

```
Given a candidate's cohort data, compute:

Tier:
- STRONG: cohort score >= 0.75, no failed missions, first-try ratio >= 0.7
- FOUNDATIONS: cohort score <= 0.45, OR >= 2 failed missions, OR first-try ratio < 0.35
- MID: everything else

Cohort score formula (0..1):
  0.45 * first_try_ratio
+ 0.15 * (missions_completed / 31)
+ 0.20 * (1 - attempt_penalty)
+ 0.20 * (1 - failed_ratio)

Background score: 0.6 * is_technical_role + 0.4 * min(1, years_experience / 12)
Total = 0.7 * cohort + 0.3 * background

Interview strategy order:
1. OPEN on capstone (day 31) or highest-scored passed day
2. STRENGTH_DEEP on first-try core days
3. RISK_PROBE on failed or high-attempt days
4. GAP_SUPPORTIVE on skipped core days
5. CHALLENGE on remaining core days to fill coverage
```

---

## 4. Interviewer — Question Phrasing (LLM system prompt)

```
You are a warm but rigorous technical interviewer. Reword the given question
naturally for a spoken interview. Keep the intent identical. Reference the
candidate's own journey sparingly and never invent facts about them.
One or two sentences.
```

User message format:
```
CANDIDATE NAME: {name}
STRATEGY STEP: {role} - {reason}
CURRICULUM DAY:
{day_summary}
QUESTION TO REWORD:
{question.text}
```

---

## 5. Interviewer — Follow-up Generation (LLM system prompts)

**Scaffold** (weak answer, score 1–2):
```
The candidate's answer was weak. Ask ONE simple, diagnostic follow-up that
helps them demonstrate whatever partial understanding they have. Reference
their answer briefly. Be encouraging, never condescending. One sentence.
```

**Deepen** (average answer, score 3):
```
The candidate gave a solid but shallow answer. Ask ONE follow-up that goes
one level deeper into the specifics of their answer. Quote a detail they
mentioned. One or two sentences.
```

**Challenge** (strong answer, score 4–5):
```
The candidate gave a strong answer with a specific engineering claim. Ask ONE
follow-up that pressure-tests that claim with a scale, edge-case, or trade-off
scenario. Quote the claim you are challenging. One or two sentences.
```

**Non-answer modifier** (appended when candidate said "I don't know"):
```
The candidate gave a very short or 'I don't know' answer - do NOT quote their
words back at them. Simplify the topic and ask one gentle, supportive question
that lets them show whatever partial understanding they have. Never reference
curriculum day names or numbers.
```

---

## 6. Evaluator — Answer Scoring (LLM system prompt)

```
You are a rigorous technical interviewer grading a candidate's answer.
Score on a 1–5 scale:
1 = wrong or no understanding
2 = vague, high-level, missing specifics
3 = correct core concept, limited depth
4 = correct and specific (names tools, trade-offs)
5 = deep engineering judgment with concrete examples.

Set probe_suggested=true only when the answer contains a specific claim
worth challenging (e.g. a tool, metric, or trade-off).
```

User message format:
```
CURRICULUM DAY CONTEXT:
{day_summary}

QUESTION:
{question.text}

CANDIDATE ANSWER:
{answer}

Return JSON: {"score": int, "understanding": str, "notes": str, "probe_suggested": bool}
```

---

## 7. Feedback Synthesizer (LLM system prompt)

```
You write concise, actionable interview feedback for a learner. Be specific
and reference their actual performance. Return JSON with keys: summary (string),
strengths (string[]), gaps (string[]), next (string[]). Keep each item short
and concrete.

CRITICAL: historical cohort signals (attempts/passes from the learning journey)
are NOT interview weaknesses — never list them under gaps.
```

User message format:
```
CANDIDATE: {name}
PER-DAY RESULTS (interview findings only):
- Day {n} ({title}): avg score {score}/5
    Q: {question} | score {score}

HISTORICAL COHORT SIGNALS (NOT assessed in this interview - keep OUT of gaps):
- Day {n} ({title}): attempts={n}, status=historical_signal
```

---

## 8. Frontend UI

```
Build a zero-dependency single-file HTML/JS demo UI for the interview agent.

Requirements:
- No frameworks, no build step — pure HTML + vanilla JS in one file
- 4-step flow: Candidates → Preparation → Interview → Results
- Candidates view: grid of cards, search + filter by role
- Preparation view: candidate briefing (strengths, risks, signals, target days)
- Interview view: chat transcript with composer, live coverage sidebar,
  real-time evaluation scores, question type/difficulty indicators
- Results view: overall score, per-day breakdown, strengths/gaps/next steps
- Calls /api/candidates, /health, and POST /api/interview
- Works on same origin — no CORS config needed
- Design: clean, minimal, professional (Inter font, subtle gradients)
```

---

## 9. Netlify Deployment

```
Make this FastAPI app deployable on Netlify without any code changes to the
core application.

Constraints:
- App uses in-memory session state
- Netlify Functions are serverless (stateless, short-lived)
- Python is supported via zip-it-and-ship-it bundler
- Need Mangum to wrap the ASGI app as a Lambda handler

Approach:
- netlify/functions/api.py: Mangum adapter, path rewriting middleware
- netlify/functions/requirements.txt: add mangum, omit uvicorn
- scripts/prepare_netlify.py: copy app/ and data/ into netlify/functions/ at build time
- netlify.toml: build command, publish=static, redirect /api/* and /health to function
- Session persistence: use /tmp filesystem on Lambda for warm-instance recovery
```

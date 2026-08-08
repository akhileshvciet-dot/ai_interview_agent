"""Simulate Netlify function invocations against the built bundle.

Drives the Mangum handler in `netlify/functions/api.py` with API Gateway v1
style events (the format Netlify sends), exercising:

- the prefix-stripping middleware (single, double, and passthrough paths),
- all three UI endpoints through the function URL,
- the full interview flow,
- best-effort session persistence across a simulated cold start.

Run `python scripts/prepare_netlify.py` first, then this script. Exits
non-zero on any failed assertion.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FUNC_DIR = ROOT / "netlify" / "functions"

# Point session persistence at a fresh temp dir so recovery is exercised.
os.environ["SESSION_STORE_DIR"] = tempfile.mkdtemp(prefix="abtalks_verify_")

sys.path.insert(0, str(FUNC_DIR))

from api import handler  # noqa: E402
from app.data_loader import load_candidates  # noqa: E402
from app.main import manager  # noqa: E402

STRONG_ANSWER = (
    "I built the system end to end. The retrieval engine used a vector database with "
    "embeddings from a sentence transformer, and we routed queries between SQL and "
    "semantic search with a query router. The LLM was grounded with a prompt that only "
    "used retrieved context, which reduced hallucination. We added metadata filtering, "
    "evaluated against a benchmark dataset, and deployed with Docker and Kubernetes "
    "behind a FastAPI backend with health checks and monitoring."
)

candidates = load_candidates()
by_id = {c["member"]["id"]: c for c in candidates}

checks = 0


def ok(cond, label):
    global checks
    checks += 1
    if not cond:
        print(f"FAIL: {label}")
        sys.exit(1)
    print(f"ok:   {label}")


def invoke(path, method="POST", body=None):
    # No `resource` key: Netlify's real Python-function events don't reliably
    # carry it, and `Mangum.infer` needs it - the handler must force the
    # APIGateway handler instead (see _NetlifyMangum in netlify/functions/api.py).
    event = {
        "httpMethod": method,
        "path": path,
        "headers": {"content-type": "application/json"},
        "multiValueHeaders": {},
        "body": json.dumps(body) if body is not None else None,
        "isBase64Encoded": False,
        "queryStringParameters": None,
        "multiValueQueryStringParameters": None,
        "requestContext": {
            "apiId": "verify",
            "stage": "production",
            "httpMethod": method,
            "path": path,
            "resourcePath": "/{proxy+}",
            "requestId": "req-verify",
            "protocol": "HTTP/1.1",
        },
    }
    resp = handler(event, {})
    parsed = json.loads(resp["body"]) if resp.get("body") else None
    return resp["statusCode"], parsed


# -- routing: passthrough paths ----------------------------------------------
status, body = invoke("/health", method="GET")
ok(status == 200 and body["status"] == "ok", "GET /health (passthrough)")

status, body = invoke("/.netlify/functions/api/health", method="GET")
ok(status == 200 and body["status"] == "ok", "GET /.netlify/functions/api/health (prefix -> /api/health)")

status, body = invoke("/.netlify/functions/api/candidates", method="GET")
ok(status == 200 and body["total"] == len(candidates), "GET candidates via single-prefix mount")

status, body = invoke("/.netlify/functions/api/api/candidates", method="GET")
ok(status == 200 and body["total"] == len(candidates), "GET candidates via doubled /api/ mount")

# -- full interview through the function --------------------------------------
cand = by_id["CAND-001"]
session_id = "netlify-demo-1"
status, resp = invoke(
    "/.netlify/functions/api/interview",
    body={"sessionId": session_id, "candidate": cand},
)
ok(status == 200 and resp["done"] is False, "start interview (done=False)")
ok(resp["reply"].lower().startswith("welcome"), "start reply is the welcome message")
ok(resp["state"]["questions_asked"] == 1, "state present on start")

status, resp = invoke(
    "/.netlify/functions/api/api/interview",
    body={"sessionId": session_id, "message": STRONG_ANSWER},
)
ok(status == 200 and resp["done"] is False, "turn 1 (done=False)")
q1 = resp["state"]["questions_asked"]
ok(q1 > 1, f"questions_asked advanced ({q1})")

# -- simulated cold start: drop memory, must recover from the store -----------
manager.sessions.clear()
ok(session_id not in manager.sessions, "cold start: in-memory sessions dropped")

status, resp = invoke(
    "/.netlify/functions/api/interview",
    body={"sessionId": session_id, "message": STRONG_ANSWER},
)
ok(status == 200 and resp["done"] is False, "turn after cold start recovered from store")
ok(resp["state"]["questions_asked"] > q1, "state continued after cold start (no reset)")

# -- finish ------------------------------------------------------------------
status, resp = invoke(
    "/.netlify/functions/api/interview",
    body={"sessionId": session_id, "message": "stop"},
)
ok(status == 200 and resp["done"] is True, "end interview (done=True)")
ok(resp["feedback"]["summary"], "feedback summary present")
ok(set(resp["feedback"].keys()) >= {"summary", "strengths", "gaps", "next"}, "feedback shape")

# -- error semantics ----------------------------------------------------------
status, body = invoke(
    "/.netlify/functions/api/interview",
    body={"sessionId": "ghost-session", "message": "hi"},
)
ok(status == 404, "unknown sessionId -> 404")

status, body = invoke(
    "/.netlify/functions/api/interview",
    body={"sessionId": session_id, "message": "hi"},
)
ok(status == 409, "turn after completion -> 409")

status, body = invoke("/.netlify/functions/api/interview", body={"bogus": 1})
ok(status == 422, "invalid payload -> 422")

print(f"\nAll {checks} Netlify handler checks passed.")

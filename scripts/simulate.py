"""Drive a full interview from the CLI for demos and debugging.

Usage:
    python scripts/simulate.py                      # scripted strong answers, CAND-001
    python scripts/simulate.py --id CAND-006 --weak # weak answers, foundations candidate
    python scripts/simulate.py --interactive        # type your own answers
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.data_loader import load_candidates, load_curriculum  # noqa: E402
from app.llm import LLMClient  # noqa: E402
from app.schemas import StartRequest, TurnRequest  # noqa: E402
from app.session import SessionManager  # noqa: E402

STRONG = (
    "I built the system end to end. The retrieval engine used a vector database with "
    "embeddings from a sentence transformer, and we routed queries between SQL and "
    "semantic search with a query router. The LLM was grounded with a prompt that only "
    "used retrieved context, which reduced hallucination. We added metadata filtering, "
    "evaluated against a benchmark dataset, and deployed with Docker and Kubernetes "
    "behind a FastAPI backend with health checks and monitoring."
)

WEAK = "Not really sure, I did not spend enough time on that one."


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulate an AI Interview Agent session.")
    ap.add_argument("--id", default="CAND-001", help="candidate member id")
    ap.add_argument("--weak", action="store_true", help="use weak scripted answers")
    ap.add_argument("--interactive", action="store_true", help="type answers yourself")
    args = ap.parse_args()

    candidates = load_candidates()
    candidate = next(c for c in candidates if c["member"]["id"] == args.id)
    curriculum = load_curriculum()
    manager = SessionManager(curriculum, LLMClient())

    print(f"\n=== Candidate: {candidate['member']['name']} ({candidate['member']['jobRole']}) ===\n")
    sid = f"sim-{args.id}"
    resp = manager.start(StartRequest(sessionId=sid, candidate=candidate))
    answer = STRONG if not args.weak else WEAK

    turns = 0
    while not resp.done and turns < 80:
        turns += 1
        print(f"[AGENT] {resp.reply}\n")
        if args.interactive:
            answer = input("[YOU] ").strip()
        resp = manager.turn(TurnRequest(sessionId=sid, message=answer))

    print(f"[AGENT] {resp.reply}\n")
    fb = resp.feedback
    print("=" * 60)
    print("FEEDBACK")
    print("=" * 60)
    print(f"Summary: {fb.summary}")
    print(f"Strengths: {', '.join(fb.strengths)}")
    print(f"Gaps: {', '.join(fb.gaps)}")
    print(f"Next: {', '.join(fb.next)}")
    print("=" * 60)


if __name__ == "__main__":
    main()

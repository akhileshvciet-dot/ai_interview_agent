"""Verify the LLM code paths (M2/M3) with a mocked model.

The real Ollama/OpenAI path is optional at runtime; this proves the
orchestration, structured-output parsing, and LLM-vs-heuristic switching
all work.
"""

import os
import sys
import unittest

os.environ["LLM_PROVIDER"] = "off"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.data_loader import load_candidates, load_curriculum  # noqa: E402
from app.schemas import StartRequest, TurnRequest  # noqa: E402
from app.session import SessionManager  # noqa: E402


class MockLLM:
    """Duck-typed stand-in for LLMClient that always 'succeeds'."""

    enabled = True
    provider = "mock"

    def __init__(self):
        self.chat_calls = 0
        self.structured_calls = 0

    def chat(self, system, user, temperature=0.7):
        self.chat_calls += 1
        return "Let me push on the retrieval decision you mentioned - what made you pick that approach?"

    def structured(self, system, user, model_cls):
        self.structured_calls += 1
        fields = set(model_cls.model_fields.keys())
        data = {}
        if "score" in fields:
            data["score"] = 4
        if "understanding" in fields:
            data["understanding"] = "solid"
        if "notes" in fields:
            data["notes"] = "names tools and trade-offs"
        if "probe_suggested" in fields:
            data["probe_suggested"] = True
        if "summary" in fields:
            data["summary"] = "Candidate interviewed confidently across all covered topics."
        if "strengths" in fields:
            data["strengths"] = ["Clear on RAG grounding"]
        if "gaps" in fields:
            data["gaps"] = ["Could go deeper on scaling"]
        if "next" in fields:
            data["next"] = ["Review retrieval evaluation"]
        return model_cls(**data)


class TestLLMPath(unittest.TestCase):
    def setUp(self):
        self.curriculum = load_curriculum()
        self.mock = MockLLM()
        self.manager = SessionManager(self.curriculum, self.mock)

    def drive(self, candidate, sid, answer):
        resp = self.manager.start(StartRequest(sessionId=sid, candidate=candidate))
        self.assertFalse(resp.done)
        turns = 0
        while not resp.done and turns < 60:
            turns += 1
            resp = self.manager.turn(TurnRequest(sessionId=sid, message=answer))
        self.assertTrue(resp.done)
        return resp

    def test_llm_used_for_wording_eval_and_feedback(self):
        candidate = next(c for c in load_candidates() if c["member"]["id"] == "CAND-001")
        final = self.drive(candidate, "m-1", "I built a RAG pipeline with a query router, embeddings, metadata filtering, and a grounded prompt.")

        self.assertGreater(self.mock.structured_calls, 0)   # evaluator + feedback
        self.assertGreater(self.mock.chat_calls, 0)         # interviewer wording + follow-ups

        # evaluator used LLM scores
        s = self.manager.sessions["m-1"]
        llm_evals = [e for q in s.questions for e in q.evals if e.source == "llm"]
        self.assertGreater(len(llm_evals), 0)
        self.assertTrue(all(e.score == 4 for e in llm_evals))

        fb = final.feedback
        self.assertEqual(fb.summary, "Candidate interviewed confidently across all covered topics.")
        self.assertEqual(fb.strengths, ["Clear on RAG grounding"])

    def test_mock_followup_uses_llm_wording(self):
        candidate = next(c for c in load_candidates() if c["member"]["id"] == "CAND-001")
        resp = self.manager.start(StartRequest(sessionId="m-2", candidate=candidate))
        resp = self.manager.turn(TurnRequest(sessionId="m-2", message="The vector database was the core of the system."))
        self.assertFalse(resp.done)
        s = self.manager.sessions["m-2"]
        followups = [q for q in s.questions if q.is_followup]
        self.assertEqual(len(followups), 1, "score 4 with probe_suggested should trigger a challenge follow-up")
        self.assertIn("retrieval decision", followups[0].text)


if __name__ == "__main__":
    unittest.main(verbosity=2)

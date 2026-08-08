"""End-to-end tests for the interview engine (deterministic, LLM disabled).

Structural guarantees are the point: >= 8 total questions (main + follow-ups),
>= 4 distinct days, a hard maximum of 10 total questions, spec-compliant
feedback, and correct HTTP semantics.

Runs with stdlib unittest (no pytest) so it works even where the `py`
module is shadowed.
"""

import os
import sys
import unittest

os.environ["LLM_PROVIDER"] = "off"  # must be set before importing app.main
os.environ["MIN_QUESTIONS"] = "8"
os.environ["MIN_DAYS"] = "4"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

from app import config  # noqa: E402
from app.data_loader import load_candidates  # noqa: E402
from app.main import app, manager  # noqa: E402

client = TestClient(app)
candidates = load_candidates()

STRONG_ANSWER = (
    "I built the system end to end. The retrieval engine used a vector database with "
    "embeddings from a sentence transformer, and we routed queries between SQL and "
    "semantic search with a query router. The LLM was grounded with a prompt that only "
    "used retrieved context, which reduced hallucination. We added metadata filtering, "
    "evaluated against a benchmark dataset, and deployed with Docker and Kubernetes "
    "behind a FastAPI backend with health checks and monitoring."
)

WEAK_ANSWER = "Not really sure, I did not spend enough time on that one."

# A sparse candidate whose interview can only reach 3 distinct days - used to
# verify the hard maximum takes priority over the minimum coverage guarantee.
EDGE_CANDIDATE = {
    "member": {"id": "CAND-EDGE", "name": "Ed Case", "jobRole": "Data Engineer",
               "yearsExperience": 5, "education": "BS CS", "status": "COMPLETED"},
    "missions": [
        {"day": 7, "title": "Embeddings Explained", "passed": True, "attempts": 1},
        {"day": 8, "title": "RAG Concepts", "passed": True, "attempts": 1},
        {"day": 9, "title": "Prompting", "passed": True, "attempts": 1},
    ],
    "signals": {"missionsCompleted": 3, "missionsFirstTry": 3, "commitDays": 5},
}


def by_id(cid: str) -> dict:
    return next(c for c in candidates if c["member"]["id"] == cid)


def drive(candidate: dict, msg_factory, session_id: str = "test-session") -> tuple[dict, int]:
    resp = client.post(
        "/api/interview", json={"sessionId": session_id, "candidate": candidate}
    ).json()
    assert resp["done"] is False
    turns = 0
    while resp["done"] is False and turns < 60:
        turns += 1
        message = msg_factory(resp, turns)
        resp = client.post(
            "/api/interview", json={"sessionId": session_id, "message": message}
        ).json()
    assert resp["done"] is True, f"interview did not complete after {turns} turns"
    return resp, turns


class TestInterview(unittest.TestCase):
    def setUp(self):
        manager.sessions.clear()

    def main_followup_counts(self, sid):
        s = manager.sessions[sid]
        mains = len([q for q in s.questions if not q.is_followup])
        followups = len([q for q in s.questions if q.is_followup])
        return mains, followups

    # -- HTTP semantics -----------------------------------------------------
    def test_start_reply_is_welcome_and_not_done(self):
        resp = client.post(
            "/api/interview", json={"sessionId": "s-welcome", "candidate": by_id("CAND-001")}
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["done"])
        self.assertTrue(body["reply"].lower().startswith("welcome"))
        self.assertIsNone(body.get("feedback"))

    def test_unknown_session_returns_404(self):
        resp = client.post("/api/interview", json={"sessionId": "nope", "message": "hello"})
        self.assertEqual(resp.status_code, 404)

    def test_turn_after_done_returns_409(self):
        client.post("/api/interview", json={"sessionId": "s-done", "candidate": by_id("CAND-001")})
        client.post("/api/interview", json={"sessionId": "s-done", "message": "stop"})
        resp = client.post("/api/interview", json={"sessionId": "s-done", "message": "hello"})
        self.assertEqual(resp.status_code, 409)

    def test_invalid_payload_returns_422(self):
        resp = client.post("/api/interview", json={"foo": "bar"})
        self.assertEqual(resp.status_code, 422)

    def test_bare_candidate_object_does_not_crash(self):
        """A minimal/malformed candidate must not 500 - degrade gracefully."""
        resp = client.post(
            "/api/interview", json={"sessionId": "s-bare", "candidate": {}}
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["done"])
        self.assertTrue(body["reply"])

    # -- structural guarantees ----------------------------------------------
    def test_full_interview_meets_requirements(self):
        final, _ = drive(by_id("CAND-001"), lambda resp, t: STRONG_ANSWER, "s-full")
        s = manager.sessions["s-full"]
        total = len(s.questions)  # every question, follow-ups included
        mains, followups = self.main_followup_counts("s-full")

        self.assertGreaterEqual(total, config.MIN_QUESTIONS)
        self.assertGreaterEqual(len(s.days_covered), config.MIN_DAYS)
        self.assertLessEqual(total, config.MAX_QUESTIONS)
        self.assertGreaterEqual(mains, 1)
        self.assertGreaterEqual(followups, 1, "strong answers should still get challenge follow-ups")

        fb = final["feedback"]
        self.assertEqual(set(fb.keys()), {"summary", "strengths", "gaps", "next", "details"})
        self.assertTrue(isinstance(fb["summary"], str) and fb["summary"])
        for key in ("strengths", "gaps", "next"):
            self.assertIsInstance(fb[key], list)
            self.assertTrue(all(isinstance(x, str) for x in fb[key]))
        self.assertEqual(final["reply"], "Interview completed.")
        self.assertTrue(final["done"])

    def test_weak_answers_trigger_scaffold_followups(self):
        drive(by_id("CAND-006"), lambda resp, t: WEAK_ANSWER, "s-weak")
        s = manager.sessions["s-weak"]
        mains, followups = self.main_followup_counts("s-weak")
        self.assertGreaterEqual(len(s.questions), config.MIN_QUESTIONS)
        self.assertGreaterEqual(followups, 1)

        for i, q in enumerate(s.questions):
            if not q.is_followup:
                children = [f for f in s.questions if f.is_followup and f.parent_idx == i]
                self.assertLessEqual(len(children), config.MAX_FOLLOWUPS_PER_QUESTION)

    def test_end_early_via_stop_still_returns_feedback(self):
        client.post("/api/interview", json={"sessionId": "s-stop", "candidate": by_id("CAND-003")})
        resp = client.post("/api/interview", json={"sessionId": "s-stop", "message": "stop"}).json()
        self.assertTrue(resp["done"])
        self.assertIsNotNone(resp["feedback"])
        self.assertTrue(resp["feedback"]["summary"])

    def test_end_phrase_apostrophe_variants(self):
        for msg in ("thats all", "that's all", "that is all", "please stop", "im done"):
            with self.subTest(msg=msg):
                client.post(
                    "/api/interview",
                    json={"sessionId": f"s-{hash(msg) % 100000}", "candidate": by_id("CAND-003")},
                )
                resp = client.post(
                    "/api/interview", json={"sessionId": f"s-{hash(msg) % 100000}", "message": msg}
                ).json()
                self.assertTrue(resp["done"], f"'{msg}' should end the interview")

    def test_long_answer_containing_done_does_not_end(self):
        sid = "s-notend"
        client.post("/api/interview", json={"sessionId": sid, "candidate": by_id("CAND-003")})
        resp = client.post(
            "/api/interview",
            json={"sessionId": sid, "message": STRONG_ANSWER + " That's all I would change."},
        ).json()
        self.assertFalse(resp["done"])

    # -- termination: hard 10-question maximum --------------------------------
    def test_stops_at_exactly_10_questions(self):
        final, _ = drive(EDGE_CANDIDATE, lambda resp, t: STRONG_ANSWER, "s-max")
        s = manager.sessions["s-max"]
        self.assertEqual(len(s.questions), config.MAX_QUESTIONS)
        self.assertTrue(final["done"])
        self.assertEqual(final["state"]["questions_asked"], config.MAX_QUESTIONS)
        self.assertEqual(final["state"]["phase"], "DONE")

    def test_followups_count_toward_maximum(self):
        drive(EDGE_CANDIDATE, lambda resp, t: STRONG_ANSWER, "s-fucount")
        s = manager.sessions["s-fucount"]
        mains, followups = self.main_followup_counts("s-fucount")
        self.assertGreaterEqual(followups, 1)
        # the global counter includes follow-ups: total is the cap, but main questions alone are fewer
        self.assertEqual(len(s.questions), config.MAX_QUESTIONS)
        self.assertLess(mains, config.MAX_QUESTIONS)

    def test_question_10_can_be_a_followup(self):
        drive(EDGE_CANDIDATE, lambda resp, t: STRONG_ANSWER, "s-q10")
        s = manager.sessions["s-q10"]
        self.assertEqual(len(s.questions), config.MAX_QUESTIONS)
        self.assertTrue(s.questions[-1].is_followup, "question 10 itself may be a follow-up")

    def test_question_11_never_generated(self):
        drive(EDGE_CANDIDATE, lambda resp, t: STRONG_ANSWER, "s-q11")
        s = manager.sessions["s-q11"]
        self.assertLessEqual(len(s.questions), config.MAX_QUESTIONS)
        self.assertEqual(len(s.questions), config.MAX_QUESTIONS)  # stopped exactly at the cap
        self.assertEqual(s.phase, "DONE")

    def test_can_finish_normally_after_8_questions_and_4_days(self):
        final, _ = drive(by_id("CAND-001"), lambda resp, t: STRONG_ANSWER, "s-normal")
        s = manager.sessions["s-normal"]
        self.assertGreaterEqual(len(s.questions), config.MIN_QUESTIONS)
        self.assertGreaterEqual(len(s.days_covered), config.MIN_DAYS)
        self.assertTrue(final["done"])

    def test_stops_at_10_even_with_only_3_days(self):
        final, _ = drive(EDGE_CANDIDATE, lambda resp, t: STRONG_ANSWER, "s-edge")
        s = manager.sessions["s-edge"]
        self.assertEqual(len(s.questions), config.MAX_QUESTIONS)
        self.assertEqual(len(s.days_covered), 3)  # minimum coverage NOT reached
        self.assertTrue(final["done"])
        self.assertIn("maximum question limit", final["feedback"]["summary"])

    def test_all_20_candidates_complete(self):
        for i, c in enumerate(candidates):
            with self.subTest(cid=c["member"]["id"]):
                drive(c, lambda resp, t: STRONG_ANSWER, f"s-{i}")
                s = manager.sessions[f"s-{i}"]
                self.assertGreaterEqual(len(s.questions), config.MIN_QUESTIONS)
                self.assertLessEqual(len(s.questions), config.MAX_QUESTIONS)
                self.assertGreaterEqual(len(s.days_covered), config.MIN_DAYS)

    def test_personalization_differs_across_candidates(self):
        drive(by_id("CAND-001"), lambda resp, t: STRONG_ANSWER, "s-p1")
        drive(by_id("CAND-003"), lambda resp, t: STRONG_ANSWER, "s-p2")
        days1 = [q.day for q in manager.sessions["s-p1"].questions if not q.is_followup]
        days2 = [q.day for q in manager.sessions["s-p2"].questions if not q.is_followup]
        # both open on the capstone, but their coverage paths diverge from there
        self.assertEqual(days1[0], 31)
        self.assertEqual(days2[0], 31)
        self.assertNotEqual(days1, days2)

    # -- state metadata ------------------------------------------------------
    def test_state_present_on_start_and_every_turn(self):
        resp = client.post(
            "/api/interview", json={"sessionId": "s-state", "candidate": by_id("CAND-001")}
        ).json()
        state = resp["state"]
        self.assertEqual(set(state.keys()), {
            "questions_asked", "days_covered", "coverage", "tier", "phase",
            "current_question", "last_eval",
        })
        self.assertEqual(state["coverage"]["questions_required"], config.MIN_QUESTIONS)
        self.assertEqual(state["coverage"]["days_required"], config.MIN_DAYS)
        self.assertEqual(state["questions_asked"], 1)
        self.assertEqual(state["days_covered"], [31])  # opens on the capstone
        self.assertEqual(state["tier"], manager.sessions["s-state"].profile.tier)
        self.assertEqual(state["phase"], "QUESTIONING")
        self.assertIsNone(state["last_eval"])  # no answer yet
        self.assertEqual(state["current_question"]["day"], 31)
        self.assertIn(state["current_question"]["difficulty"], {"FOUNDATIONAL", "INTERMEDIATE", "ADVANCED"})
        self.assertTrue(state["current_question"]["reason"])

        turn = client.post(
            "/api/interview", json={"sessionId": "s-state", "message": STRONG_ANSWER}
        ).json()
        self.assertIn("state", turn)
        self.assertIsInstance(turn["state"]["last_eval"], dict)
        self.assertIn("score", turn["state"]["last_eval"])
        self.assertIn("understanding", turn["state"]["last_eval"])

    def test_state_never_exposes_reasoning_or_prompts(self):
        final = client.post(
            "/api/interview", json={"sessionId": "s-safe", "candidate": by_id("CAND-001")}
        ).json()
        text = str(final)
        for leak in ("chain-of-thought", "system prompt", "SYSTEM:", "user:", "<secret"):
            self.assertNotIn(leak.lower(), text.lower())

    # -- per-question metadata ------------------------------------------------
    def test_questions_carry_metadata_and_sources(self):
        drive(by_id("CAND-001"), lambda resp, t: STRONG_ANSWER, "s-meta")
        s = manager.sessions["s-meta"]
        for q in s.questions:
            self.assertTrue(q.reason, "every question needs a debug-safe reason")
            self.assertIn(q.source, {"question_bank", "planner", "followup", "fallback"})
            self.assertIn(q.difficulty, {0, 1, 2, 3})
        mains = [q for q in s.questions if not q.is_followup]
        self.assertTrue(all(q.source in {"question_bank", "planner", "fallback"} for q in mains))
        followups = [q for q in s.questions if q.is_followup]
        if followups:
            self.assertTrue(all(q.source == "followup" for q in followups))

    # -- feedback.details -----------------------------------------------------
    def test_feedback_details_structure(self):
        final, _ = drive(by_id("CAND-001"), lambda resp, t: WEAK_ANSWER, "s-details")
        d = final["feedback"]["details"]
        self.assertEqual(set(d.keys()), {"overall_score", "assessed_days", "historical_signals_not_assessed", "coverage"})
        self.assertIsInstance(d["overall_score"], (int, float))
        self.assertEqual(set(d["coverage"].keys()), {"questions", "days"})
        self.assertEqual(d["coverage"]["questions"], len(
            manager.sessions["s-details"].questions
        ))
        self.assertEqual(d["coverage"]["days"], len(manager.sessions["s-details"].days_covered))
        for day in d["assessed_days"]:
            self.assertEqual(set(day.keys()), {"day", "title", "score", "status"})
            self.assertIn(day["status"], {"strong", "solid", "needs_improvement"})
        for h in d["historical_signals_not_assessed"]:
            self.assertEqual(set(h.keys()), {"day", "title", "attempts", "status"})
            self.assertEqual(h["status"], "historical_signal")
        # historical signals must never be labeled as interview gaps
        assessed_days = {day["day"] for day in d["assessed_days"]}
        self.assertTrue(all(h["day"] not in assessed_days for h in d["historical_signals_not_assessed"]))
        gap_text = " ".join(final["feedback"]["gaps"]).lower()
        for h in d["historical_signals_not_assessed"]:
            self.assertNotIn(f"day {h['day']}", gap_text)

    # -- short answers --------------------------------------------------------
    def test_short_answers_scaffold_without_quoting(self):
        for msg in ("idk", "I don't know", "not sure", "that'all", "thatall", "no idea"):
            with self.subTest(msg=msg):
                client.post(
                    "/api/interview",
                    json={"sessionId": f"s-short-{abs(hash(msg)) % 99999}", "candidate": by_id("CAND-003")},
                )
                resp = client.post(
                    "/api/interview", json={"sessionId": f"s-short-{abs(hash(msg)) % 99999}", "message": msg}
                ).json()
                self.assertFalse(resp["done"])
                self.assertNotIn("You said", resp["reply"])
                self.assertNotIn(msg, resp["reply"])

    # -- candidates endpoint --------------------------------------------------
    def test_candidates_endpoint_returns_profiles(self):
        body = client.get("/api/candidates").json()
        self.assertEqual(set(body.keys()), {"candidates", "total"})
        self.assertEqual(body["total"], len(candidates))
        self.assertEqual(len(body["candidates"]), len(candidates))
        sarah = next(c for c in body["candidates"] if c["id"] == "CAND-001")
        self.assertEqual(sarah["name"], "Sarah Johnson")
        self.assertEqual(sarah["role"], "Senior Data Engineer")
        self.assertEqual(set(sarah["profile"].keys()), {"tier", "strengths", "risk_areas", "skipped", "target_days", "learning_signals"})
        self.assertIn(sarah["profile"]["tier"], {"STRONG", "MID", "FOUNDATIONS"})
        self.assertTrue(all(isinstance(s, str) for s in sarah["profile"]["strengths"]))
        self.assertTrue(all(isinstance(t, dict) and "day" in t for t in sarah["profile"]["target_days"]))
        self.assertIn("data", sarah)  # full candidate object retained

    # -- full Sarah Johnson interview ------------------------------------------
    def test_full_sarah_johnson_interview(self):
        final, turns = drive(by_id("CAND-001"), lambda resp, t: STRONG_ANSWER, "s-sarah")
        s = manager.sessions["s-sarah"]
        self.assertGreaterEqual(len(s.questions), config.MIN_QUESTIONS)
        self.assertLessEqual(len(s.questions), config.MAX_QUESTIONS)
        self.assertTrue(final["done"])
        self.assertIsNotNone(final["feedback"]["details"])
        self.assertGreaterEqual(final["feedback"]["details"]["coverage"]["days"], config.MIN_DAYS)
        self.assertGreaterEqual(final["feedback"]["details"]["coverage"]["questions"], config.MIN_QUESTIONS)

    # -- error states ----------------------------------------------------------
    def test_api_error_states_are_typed(self):
        r404 = client.post("/api/interview", json={"sessionId": "ghost", "message": "hi"})
        self.assertEqual(r404.status_code, 404)
        r422 = client.post("/api/interview", json={"bogus": 1})
        self.assertEqual(r422.status_code, 422)
        r409 = client.post("/api/interview", json={"sessionId": "s-409", "candidate": by_id("CAND-003")})
        self.assertEqual(r409.status_code, 200)
        client.post("/api/interview", json={"sessionId": "s-409", "message": "stop"})
        r409b = client.post("/api/interview", json={"sessionId": "s-409", "message": "hello"})
        self.assertEqual(r409b.status_code, 409)


if __name__ == "__main__":
    unittest.main(verbosity=2)

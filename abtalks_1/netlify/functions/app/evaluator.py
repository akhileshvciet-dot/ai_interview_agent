"""Answer evaluator: scores a candidate's response 1..5.

LLM-first with a keyword-overlap heuristic fallback so scoring always works.
"""

import re

from pydantic import BaseModel, Field

from .data_loader import Curriculum
from .llm import LLMClient
from .schemas import AnswerEval, Question


class _EvalOut(BaseModel):
    score: int = Field(ge=1, le=5)
    understanding: str = ""
    notes: str = ""
    probe_suggested: bool = False


TECH_TERMS = (
    "vector", "embedding", "retrieval", "rag", "sql", "query", "database",
    "model", "prompt", "api", "tool", "agent", "chunk", "metadata", "filter",
    "evaluate", "deploy", "docker", "kubernetes", "context", "hallucination",
    "pipeline", "latency", "token", "streaming", "memory", "session", "lora",
    "mcp", "function calling", "grounding", "grounded", "benchmark", "index",
    "semantic", "schema", "relevance", "monitor", "cache", "router",
)

HEDGES = (
    "not sure", "don't know", "do not know", "no idea", "unsure", "i think",
    "i guess", "not really", "never", "no clue", "didn't", "did not",
)


def _word_count(text: str) -> int:
    return len(text.split())


def _sentence_count(text: str) -> int:
    return max(1, len(re.findall(r"[.!?]", text)))


def _matched_points(text: str, points: list[str]) -> int:
    low = text.lower()
    return sum(1 for p in points if p and p.lower() in low)


def heuristic_eval(question: Question, answer: str) -> AnswerEval:
    text = answer.strip()
    low = text.lower()
    n_words = _word_count(text)
    n_sentences = _sentence_count(text)
    n_points = max(len(question.expected_points), 1)
    matched = _matched_points(low, question.expected_points)
    ratio = matched / n_points
    tech_hits = sum(1 for t in TECH_TERMS if t in low)
    hedged = any(h in low for h in HEDGES)

    if hedged or n_words < 8:
        score = 1 if n_words < 5 else 2
    else:
        score = 3  # substantive baseline
        if ratio >= 0.5 or tech_hits >= 2:
            score = 4
        if (ratio >= 0.8 or tech_hits >= 4) and n_words >= 40 and n_sentences >= 2:
            score = 5

    notes = f"Heuristic: {matched}/{len(question.expected_points)} expected points, {tech_hits} tech terms, {n_words} words."
    understanding = (
        "deep and specific" if score == 5
        else "solid with specifics" if score == 4
        else "core concept present" if score == 3
        else "vague or hedged"
    )
    return AnswerEval(
        score=score,
        understanding=understanding,
        notes=notes,
        probe_suggested=score >= 4,
        source="heuristic",
    )


class Evaluator:
    def __init__(self, llm: LLMClient, curriculum: Curriculum):
        self.llm = llm
        self.curriculum = curriculum

    def evaluate(self, question: Question, answer: str) -> AnswerEval:
        if not answer.strip():
            return AnswerEval(
                score=1, understanding="no answer",
                notes="Candidate did not answer.", probe_suggested=False,
            )

        if self.llm.enabled:
            day_summary = self.curriculum.summary(question.day)
            system = (
                "You are a rigorous technical interviewer grading a candidate's answer. "
                "Score on a 1-5 scale:\n"
                "1 = wrong or no understanding\n"
                "2 = vague, high-level, missing specifics\n"
                "3 = correct core concept, limited depth\n"
                "4 = correct and specific (names tools, trade-offs)\n"
                "5 = deep engineering judgment with concrete examples.\n"
                "Set probe_suggested=true only when the answer contains a specific claim "
                "worth challenging (e.g. a tool, metric, or trade-off)."
            )
            user = (
                f"CURRICULUM DAY CONTEXT:\n{day_summary}\n\n"
                f"QUESTION:\n{question.text}\n\n"
                f"CANDIDATE ANSWER:\n{answer}\n\n"
                "Return JSON: {\"score\": int, \"understanding\": str, \"notes\": str, \"probe_suggested\": bool}"
            )
            out = self.llm.structured(system, user, _EvalOut)
            if out is not None:
                return AnswerEval(
                    score=out.score,
                    understanding=out.understanding,
                    notes=out.notes,
                    probe_suggested=out.probe_suggested,
                    source="llm",
                )

        return heuristic_eval(question, answer)

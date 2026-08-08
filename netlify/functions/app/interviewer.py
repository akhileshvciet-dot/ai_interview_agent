"""Interviewer: natural, conversational wording for every turn.

The Planner decides WHAT to ask; the Interviewer decides HOW to say it.
With an LLM this produces contextual, human phrasing and follow-ups that
quote the candidate's own answer. Without one, templates keep the
interview moving.
"""

import re

from .data_loader import Curriculum
from .llm import LLMClient
from .schemas import CandidateProfile, PlannedQuestion, Session, StrategyStep


def _snippet(answer: str, limit: int = 120) -> str:
    cleaned = re.sub(r"\s+", " ", answer).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rsplit(" ", 1)[0] + "..."


def _topic_label(day_title: str) -> str:
    """Strip any 'Day N — ' prefix so curriculum names stay internal metadata."""
    return day_title.split("—")[-1].split("-")[-1].strip()


NON_ANSWER_PHRASES = {
    "i dont know", "dont know", "i dunno", "dunno", "idk", "not sure",
    "unsure", "no idea", "i have no idea", "no clue", "i dont remember",
    "cant remember", "can't remember", "i dont have an answer", "i am not sure",
    "im not sure", "na", "n a", "n/a", "not really", "thats all", "that all",
    "thatall", "that'all", "that is all", "no answer", "i dont think so",
}


def _is_non_answer(answer: str) -> bool:
    """True when the whole reply is an 'I don't know' style hedge.

    A long, substantive answer that merely contains a hedge is never treated
    as a non-answer.
    """
    low = re.sub(r"['`]", "", answer.lower())
    low = re.sub(r"[.,;:!?]+$", "", low).strip()
    low = re.sub(r"\s+", " ", low)
    if low in NON_ANSWER_PHRASES:
        return True
    words = low.split()
    return len(words) <= 4 and any(w in {"idk", "dunno", "na"} for w in words)


class Interviewer:
    def __init__(self, llm: LLMClient, curriculum: Curriculum):
        self.llm = llm
        self.curriculum = curriculum

    # -- welcome -----------------------------------------------------------
    def welcome(self, profile: CandidateProfile, member: dict) -> str:
        name = member.get("name", "there").split()[0]
        return (
            f"Welcome, {name}. Let's begin your interview. I'll be asking about "
            "the systems you built through the cohort, digging into how they work "
            "and why you made the choices you made. Answer as you would in a real "
            "technical interview - it's fine to think out loud."
        )

    # -- phrasing a planned question ----------------------------------------
    def phrase(self, session: Session, step: StrategyStep, question: PlannedQuestion) -> str:
        name = session.candidate.get("member", {}).get("name", "there").split()[0]
        if self.llm.enabled:
            system = (
                "You are a warm but rigorous technical interviewer. Reword the given "
                "question naturally for a spoken interview. Keep the intent identical. "
                "Reference the candidate's own journey sparingly and never invent facts "
                "about them. One or two sentences."
            )
            day = self.curriculum.summary(step.day)
            user = (
                f"CANDIDATE NAME: {name}\n"
                f"STRATEGY STEP: {step.role} - {step.reason}\n"
                f"CURRICULUM DAY:\n{day}\n"
                f"QUESTION TO REWORD:\n{question.text}"
            )
            out = self.llm.chat(system, user, temperature=0.7)
            if out and out.strip():
                return out.strip()
        return question.text

    # -- follow-ups ---------------------------------------------------------
    def followup(self, session: Session, tier: str, question, answer: str, number: int = 1) -> str:
        topic = _topic_label(question.day_title)
        snippet = _snippet(answer)
        gentle = _is_non_answer(answer) or len(answer.split()) < 6
        if self.llm.enabled:
            system = self._followup_system(tier)
            if gentle:
                system += (
                    " The candidate gave a very short or 'I don't know' answer - do NOT quote "
                    "their words back at them. Simplify the topic and ask one gentle, "
                    "supportive question that lets them show whatever partial understanding "
                    "they have. Never reference curriculum day names or numbers."
                )
            user = (
                f"TOPIC: {topic}\n"
                f"MAIN QUESTION: {question.text}\n"
                f"CANDIDATE ANSWER: {answer}\n\n"
                f"Ask exactly ONE follow-up (number {number})."
            )
            out = self.llm.chat(system, user, temperature=0.7)
            if out and out.strip():
                return out.strip()

        if tier == "scaffold" and gentle:
            templates = [
                f"No worries. Let's simplify that. At a high level, what is the core idea behind {topic}?",
                f"That's okay. Let's approach it from the basics - what does {topic} actually mean in practice?",
            ]
        else:
            templates = {
                "scaffold": [
                    f'Let\'s take a step back. You said: "{snippet}". '
                    f"At its core, what is the main idea behind {topic}?",
                    f"If you had to explain {topic} to someone with no background, "
                    f"what would the one-sentence version be?",
                ],
                "deepen": [
                    f'You said: "{snippet}". What trade-offs or decisions did you '
                    "actually face when you built that?",
                    f"Let's go a level deeper on that. Which specific tools or "
                    f"approaches did you use for {topic}, and how did you choose between them?",
                ],
                "challenge": [
                    f'Interesting - you said: "{snippet}". If you had to scale that '
                    "to 10x the data and users, what would you change and why?",
                    f'You mentioned "{snippet}" as the deciding factor. When would that '
                    "decision start to hurt, and what would you measure to catch it early?",
                ],
            }
            templates = templates.get(tier, templates["deepen"])
        return templates[(number - 1) % len(templates)]

    def _followup_system(self, tier: str) -> str:
        if tier == "scaffold":
            return (
                "The candidate's answer was weak. Ask ONE simple, diagnostic "
                "follow-up that helps them demonstrate whatever partial understanding "
                "they have. Reference their answer briefly. Be encouraging, never "
                "condescending. One sentence."
            )
        if tier == "challenge":
            return (
                "The candidate gave a strong answer with a specific engineering claim. "
                "Ask ONE follow-up that pressure-tests that claim with a scale, edge-case, "
                "or trade-off scenario. Quote the claim you are challenging. One or two sentences."
            )
        return (
            "The candidate gave a solid but shallow answer. Ask ONE follow-up that goes "
            "one level deeper into the specifics of their answer. Quote a detail they "
            "mentioned. One or two sentences."
        )

    # -- wrap-up -------------------------------------------------------------
    def wrapup(self) -> str:
        return (
            "That covers the topics I wanted to explore. Before we close - is there "
            "anything you'd like to add, or any question you have for me?"
        )

    def closing(self) -> str:
        return "Interview completed."

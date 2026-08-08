"""Load curriculum and candidate data into indexed structures."""

import json
from dataclasses import dataclass
from typing import Any

from . import config


@dataclass
class CurriculumDay:
    day: int
    title: str
    type: str
    tools: list[str]
    objectives: list[str]


class Curriculum:
    def __init__(self, days: list[CurriculumDay]):
        self.days: dict[int, CurriculumDay] = {d.day: d for d in days}

    def get(self, day: int) -> CurriculumDay | None:
        return self.days.get(day)

    def summary(self, day: int) -> str:
        d = self.get(day)
        if not d:
            return ""
        return (
            f"Day {d.day} - {d.title}\n"
            f"Type: {d.type}\n"
            f"Tools: {', '.join(d.tools)}\n"
            f"Objectives:\n" + "\n".join(f"  - {o}" for o in d.objectives)
        )


def load_curriculum(path: str | None = None) -> Curriculum:
    with open(path or config.CURRICULUM_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    days = [CurriculumDay(**d) for d in raw["days"]]
    return Curriculum(days)


def load_candidates(path: str | None = None) -> list[dict[str, Any]]:
    with open(path or config.CANDIDATES_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    return raw["candidates"]


def find_candidate(candidates: list[dict[str, Any]], member_id: str) -> dict[str, Any] | None:
    for c in candidates:
        if c["member"]["id"] == member_id:
            return c
    return None

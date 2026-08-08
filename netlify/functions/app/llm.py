"""LLM adapter - OpenAI-compatible (Ollama local / OpenAI / Groq).

Every LLM call is optional: the system degrades gracefully to deterministic
fallbacks (question bank, heuristic eval) when the model is unavailable.
"""

import json
import re
from typing import Any, Type, TypeVar

from pydantic import BaseModel

from . import config

T = TypeVar("T", bound=BaseModel)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: str) -> Any | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = _JSON_BLOCK_RE.search(text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return None


class LLMClient:
    def __init__(self) -> None:
        self.provider = config.LLM_PROVIDER
        self.enabled = self.provider != "off"
        self.model = config.LLM_MODEL
        self._client = None
        if self.enabled:
            try:
                from openai import OpenAI

                self._client = OpenAI(
                    base_url=config.LLM_BASE_URL,
                    api_key=config.LLM_API_KEY,
                    timeout=config.LLM_TIMEOUT,
                )
                # Fast startup probe: self-disable instead of hanging each call.
                if not self._probe():
                    self._client = None
                    self.enabled = False
            except Exception:
                self._client = None
                self.enabled = False

    def _probe(self) -> bool:
        import urllib.request

        url = config.LLM_BASE_URL.rstrip("/") + "/models"
        request = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {config.LLM_API_KEY}",
                # Groq (and others) block urllib's default "Python-urllib" UA.
                "User-Agent": "abtalks-interview-agent/1.0",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=2.5) as resp:  # noqa: S310
                return resp.status == 200
        except Exception:
            return False

    # -- low level ---------------------------------------------------------
    def _raw_chat(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        json_mode: bool,
    ) -> str | None:
        if not self.enabled or self._client is None:
            return None
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = self._client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content
        except Exception:
            return None

    def chat(self, system: str, user: str, temperature: float = 0.7) -> str | None:
        """Free-form generation (interviewer wording). Returns None on failure."""
        return self._raw_chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            json_mode=False,
        )

    def structured(self, system: str, user: str, model_cls: Type[T]) -> T | None:
        """Structured output (planner / evaluator / feedback). Returns None on failure."""
        # attempt 1: native JSON mode
        content = self._raw_chat(
            [
                {"role": "system", "content": system + "\nRespond with valid JSON only."},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            json_mode=True,
        )
        # attempt 2: plain completion + JSON extraction
        if content is None:
            content = self._raw_chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user + "\n\nReturn your answer as valid JSON."},
                ],
                temperature=0.0,
                json_mode=False,
            )
        if content is None:
            return None
        data = _extract_json(content)
        if data is None:
            return None
        try:
            return model_cls(**data)
        except Exception:
            return None

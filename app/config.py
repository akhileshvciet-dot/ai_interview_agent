"""Environment configuration for the Interview Agent.

Python = governance. These constants enforce the interview guarantees;
the LLM never decides them.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# LLM provider
# ---------------------------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")  # ollama | openai | groq | off
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))

# ---------------------------------------------------------------------------
# Interview guarantees (governance layer - never overridable by the LLM)
# ---------------------------------------------------------------------------
MIN_QUESTIONS = int(os.getenv("MIN_QUESTIONS", "8"))  # required total questions
MIN_DAYS = int(os.getenv("MIN_DAYS", "4"))            # required distinct days
MAX_QUESTIONS = int(os.getenv("MAX_QUESTIONS", "10"))  # hard cap - includes follow-ups
MAX_QUESTIONS_PER_DAY = int(os.getenv("MAX_QUESTIONS_PER_DAY", "2"))
MAX_FOLLOWUPS_PER_QUESTION = int(os.getenv("MAX_FOLLOWUPS", "2"))

# Words/phrases a candidate can use to end the interview early.
END_PHRASES = (
    "end interview", "stop", "that's all", "that is all", "we are done",
    "we're done", "done", "no more questions", "i'm done", "im done",
    "wrap up", "let's wrap", "lets wrap", "conclude",
)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CURRICULUM_PATH = os.getenv("CURRICULUM_PATH", os.path.join(DATA_DIR, "curriculum.json"))
CANDIDATES_PATH = os.getenv("CANDIDATES_PATH", os.path.join(DATA_DIR, "candidates.json"))

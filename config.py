"""Central configuration. Values come from environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DEFAULT_DATASET_PATH = BASE_DIR / "data" / "college_faq.csv"
EVAL_QUESTIONS_PATH = BASE_DIR / "data" / "eval_questions.csv"
REPORT_PATH = BASE_DIR / "reports" / "test_report.md"

NOT_FOUND_MESSAGE = "I could not find this information in the provided dataset."

SYSTEM_PROMPT = (
    "You are a dataset-based question-answering assistant. "
    "Answer the user's question using ONLY the retrieved context provided below. "
    "Do not use your general knowledge. Do not make assumptions or invent information. "
    "If the answer cannot be found in the context, respond exactly: "
    f"{NOT_FOUND_MESSAGE}"
)

KNOWN_LLAMA_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    groq_model: str
    embedding_model: str
    top_k: int
    similarity_threshold: float
    max_chunk_chars: int


def get_settings() -> Settings:
    """Read settings fresh from the environment (so tests can override them)."""
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip(),
        top_k=max(1, min(10, _env_int("TOP_K", 4))),
        similarity_threshold=max(0.0, min(1.0, _env_float("SIMILARITY_THRESHOLD", 0.30))),
        max_chunk_chars=_env_int("MAX_CHUNK_CHARS", 800),
    )

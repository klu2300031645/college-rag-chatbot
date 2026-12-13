"""Shared fixtures.

IMPORTANT: the unit tests use `HashingEmbedder`, a tiny deterministic bag-of-words embedder, so they run
offline and fast. It only matches on shared words (not meaning). Semantic quality of the real
all-MiniLM-L6-v2 model is checked by the tests marked `integration` and by the Evaluation page.
"""
from __future__ import annotations

import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DEFAULT_DATASET_PATH, NOT_FOUND_MESSAGE  # noqa: E402
from src.data_loader import load_dataset  # noqa: E402
from src.rag_pipeline import RAGPipeline  # noqa: E402

STOPWORDS = set(
    "a an and are at be by can do does for from has have how i if in is it me my of on or the to what when "
    "where which who will with you your there any".split()
)


def _tokens(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOPWORDS:
            continue
        if len(w) > 3 and w.endswith("s"):
            w = w[:-1]
        out.append(w)
    return out


class HashingEmbedder:
    model_name = "test-hashing-embedder"
    dim = 2048

    def encode(self, texts):
        vecs = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for tok in _tokens(t):
                vecs[i, zlib.crc32(tok.encode()) % self.dim] += 1.0
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vecs / norms).astype("float32")


class RecordingLLM:
    """Fake LLM: records what it was sent and returns the first chunk's answer."""

    model = "fake-recording"

    def __init__(self, reply: str | None = None):
        self.calls: list[tuple[str, list]] = []
        self.reply = reply

    def generate(self, question, chunks):
        self.calls.append((question, list(chunks)))
        return self.reply if self.reply is not None else chunks[0].document.answer


class ExplodingLLM:
    """Fails the test if it is ever called (used to prove out-of-dataset questions never reach the LLM)."""

    model = "fake-exploding"

    def generate(self, question, chunks):
        raise AssertionError("The LLM must not be called for this question.")


@pytest.fixture(scope="session")
def embedder():
    return HashingEmbedder()


@pytest.fixture(scope="session")
def real_df():
    df, _ = load_dataset(DEFAULT_DATASET_PATH)
    return df


@pytest.fixture()
def small_df():
    return pd.DataFrame(
        {
            "id": ["A-1", "A-2", "A-3"],
            "category": ["Fees", "Hostel", "Library"],
            "question": [
                "What is the tuition fee for engineering?",
                "What are the hostel gate timings?",
                "What are the library opening hours?",
            ],
            "answer": [
                "The tuition fee for engineering is Rs 1,00,000 per year.",
                "The hostel gate closes at 10 PM.",
                "The library opens from 8 AM to 8 PM.",
            ],
            "source": ["Fee sheet", "Hostel rules", "Library guide"],
            "data_status": ["SAMPLE"] * 3,
        }
    )


@pytest.fixture()
def small_pipeline(small_df, embedder):
    llm = RecordingLLM()
    return RAGPipeline.from_dataframe(small_df, embedder, llm, top_k=3, threshold=0.2)


@pytest.fixture(scope="session")
def real_pipeline(real_df, embedder):
    return RAGPipeline.from_dataframe(real_df, embedder, RecordingLLM(), top_k=4, threshold=0.2)


__all__ = ["NOT_FOUND_MESSAGE"]

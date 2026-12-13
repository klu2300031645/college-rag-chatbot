"""STEP 3 - Sentence-Transformers embeddings (all-MiniLM-L6-v2)."""
from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np


class EmbeddingError(Exception):
    """Raised when the embedding model cannot be loaded or used."""


class EmbedderProtocol(Protocol):
    """Anything with these members can be used by the pipeline (handy for tests)."""

    model_name: str

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class Embedder:
    """Thin wrapper around SentenceTransformer that returns L2-normalised float32 vectors.

    Because vectors are normalised, the inner product used by FAISS equals cosine similarity.
    The model is loaded lazily on first use (the first run downloads ~90 MB).
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EmbeddingError(
                    "sentence-transformers is not installed. Run: pip install -r requirements.txt"
                ) from exc
            try:
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:  # network / disk / bad model name
                raise EmbeddingError(
                    f"Could not load embedding model '{self.model_name}'. "
                    f"Check your internet connection for the first download. Details: {exc}"
                ) from exc
        return self._model

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dimension), dtype="float32")
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.ascontiguousarray(vectors, dtype="float32")

"""STEP 4 - FAISS vector index (exact cosine search via inner product)."""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from src.document_processor import Document


class VectorStore:
    """Stores normalised embeddings in a FAISS IndexFlatIP plus the matching documents."""

    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.documents: list[Document] = []

    def __len__(self) -> int:
        return self.index.ntotal

    def add(self, embeddings: np.ndarray, documents: list[Document]) -> None:
        embeddings = np.ascontiguousarray(embeddings, dtype="float32")
        if embeddings.ndim != 2 or embeddings.shape[1] != self.dimension:
            raise ValueError(f"Expected embeddings of shape (n, {self.dimension}), got {embeddings.shape}.")
        if len(embeddings) != len(documents):
            raise ValueError("Number of embeddings and documents must match.")
        self.index.add(embeddings)
        self.documents.extend(documents)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Document, float]]:
        """Return up to k (document, cosine_score) pairs, best first."""
        if len(self) == 0:
            return []
        q = np.ascontiguousarray(query_vector, dtype="float32").reshape(1, -1)
        if q.shape[1] != self.dimension:
            raise ValueError(f"Query vector has dimension {q.shape[1]}, index expects {self.dimension}.")
        scores, ids = self.index.search(q, min(k, len(self)))
        return [
            (self.documents[i], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1
        ]

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        (directory / "documents.json").write_text(
            json.dumps([d.to_dict() for d in self.documents], ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> "VectorStore":
        directory = Path(directory)
        index = faiss.read_index(str(directory / "index.faiss"))
        store = cls(index.d)
        store.index = index
        raw = json.loads((directory / "documents.json").read_text(encoding="utf-8"))
        store.documents = [Document(**d) for d in raw]
        return store

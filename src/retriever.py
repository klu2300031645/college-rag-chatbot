"""STEP 5 - Retrieve the top-k records and reject weak matches."""
from __future__ import annotations

from dataclasses import dataclass, field

from src.document_processor import Document
from src.embeddings import EmbedderProtocol
from src.vector_store import VectorStore


@dataclass
class RetrievedChunk:
    document: Document
    score: float
    rank: int


@dataclass
class RetrievalResult:
    query: str
    threshold: float
    chunks: list[RetrievedChunk] = field(default_factory=list)      # passed the threshold
    candidates: list[RetrievedChunk] = field(default_factory=list)  # all top-k, for transparency

    @property
    def has_context(self) -> bool:
        return bool(self.chunks)

    @property
    def top_score(self) -> float:
        return self.candidates[0].score if self.candidates else 0.0


class Retriever:
    def __init__(
        self,
        embedder: EmbedderProtocol,
        store: VectorStore,
        top_k: int = 4,
        threshold: float = 0.30,
    ):
        self.embedder = embedder
        self.store = store
        self.top_k = max(1, int(top_k))
        self.threshold = float(threshold)

    def retrieve(self, query: str, top_k: int | None = None, threshold: float | None = None) -> RetrievalResult:
        k = max(1, int(top_k if top_k is not None else self.top_k))
        thr = float(threshold if threshold is not None else self.threshold)
        result = RetrievalResult(query=query, threshold=thr)
        if not query or not query.strip():
            return result

        vector = self.embedder.encode([query.strip()])[0]
        hits = self.store.search(vector, k)
        result.candidates = [RetrievedChunk(doc, score, rank) for rank, (doc, score) in enumerate(hits, start=1)]
        result.chunks = [c for c in result.candidates if c.score >= thr]
        return result

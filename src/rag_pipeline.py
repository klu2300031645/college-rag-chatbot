"""Ties the steps together: question -> embed -> FAISS -> threshold -> Groq -> grounded answer."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import pandas as pd

from config import NOT_FOUND_MESSAGE
from src.document_processor import build_documents
from src.embeddings import EmbedderProtocol
from src.llm import LLMError, LLMProtocol
from src.retriever import RetrievalResult, RetrievedChunk, Retriever
from src.vector_store import VectorStore


@dataclass
class RAGResponse:
    question: str
    answer: str
    refused: bool = False
    reason: str = "ok"  # ok | no_relevant_context | llm_refused | empty_question
    sources: list[RetrievedChunk] = field(default_factory=list)
    candidates: list[RetrievedChunk] = field(default_factory=list)
    top_score: float = 0.0
    latency_s: float = 0.0


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def is_refusal(answer: str) -> bool:
    """True if the model's answer is (or contains) the mandatory refusal sentence."""
    return _normalise(NOT_FOUND_MESSAGE) in _normalise(answer)


def build_store(df: pd.DataFrame, embedder: EmbedderProtocol, max_chunk_chars: int = 800) -> VectorStore:
    """STEPS 2-4: documents -> embeddings -> FAISS index."""
    documents = build_documents(df, max_chunk_chars)
    vectors = embedder.encode([d.text for d in documents])
    store = VectorStore(vectors.shape[1])
    store.add(vectors, documents)
    return store


class RAGPipeline:
    def __init__(
        self,
        embedder: EmbedderProtocol,
        store: VectorStore,
        llm: LLMProtocol | None = None,
        top_k: int = 4,
        threshold: float = 0.30,
    ):
        self.llm = llm
        self.retriever = Retriever(embedder, store, top_k=top_k, threshold=threshold)

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        embedder: EmbedderProtocol,
        llm: LLMProtocol | None = None,
        top_k: int = 4,
        threshold: float = 0.30,
        max_chunk_chars: int = 800,
    ) -> "RAGPipeline":
        return cls(embedder, build_store(df, embedder, max_chunk_chars), llm, top_k, threshold)

    def retrieve(self, question: str) -> RetrievalResult:
        return self.retriever.retrieve(question)

    def ask(self, question: str) -> RAGResponse:
        start = time.perf_counter()
        question = (question or "").strip()
        if not question:
            return RAGResponse(question, "Please type a question.", reason="empty_question")

        retrieval = self.retrieve(question)
        response = RAGResponse(
            question=question,
            answer=NOT_FOUND_MESSAGE,
            candidates=retrieval.candidates,
            top_score=retrieval.top_score,
        )

        # Guard 1: nothing relevant enough -> refuse WITHOUT calling the LLM at all.
        if not retrieval.has_context:
            response.refused, response.reason = True, "no_relevant_context"
            response.latency_s = time.perf_counter() - start
            return response

        if self.llm is None:
            raise LLMError("No LLM is configured.")

        # Only the retrieved chunks that passed the threshold are sent to the model.
        raw_answer = self.llm.generate(question, retrieval.chunks)

        # Guard 2: the model itself decided the context does not contain the answer.
        if is_refusal(raw_answer):
            response.refused, response.reason = True, "llm_refused"
        else:
            response.answer = raw_answer
            response.sources = retrieval.chunks
        response.latency_s = time.perf_counter() - start
        return response

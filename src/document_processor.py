"""STEP 2 - Turn dataset rows into searchable documents (with chunking)."""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Document:
    doc_id: str          # unique id of this chunk, e.g. "FAQ-001" or "FAQ-001#2"
    record_id: str       # id of the original dataset row
    text: str            # text that is embedded and later sent to the LLM
    category: str
    question: str
    answer: str
    source: str
    data_status: str = ""
    row_number: int = 0  # 1-based row position in the cleaned dataset
    chunk_index: int = 1
    chunk_count: int = 1

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _split_answer(answer: str, max_chars: int) -> list[str]:
    """Split a long answer on sentence boundaries into pieces <= max_chars."""
    if len(answer) <= max_chars:
        return [answer]
    sentences = re.split(r"(?<=[.!?])\s+", answer)
    chunks, current = [], ""
    for sentence in sentences:
        while len(sentence) > max_chars:  # a single very long sentence
            if current:
                chunks.append(current)
                current = ""
            chunks.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(current) + 1 + len(sentence) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def build_documents(df: pd.DataFrame, max_chunk_chars: int = 800) -> list[Document]:
    """One document per row; rows with very long answers become several chunks.

    Every chunk repeats the category and question so it stays meaningful on its own,
    and keeps the original record id / source so answers can be traced back.
    """
    docs: list[Document] = []
    for row_number, row in enumerate(df.itertuples(index=False), start=1):
        pieces = _split_answer(str(row.answer), max_chunk_chars)
        for n, piece in enumerate(pieces, start=1):
            doc_id = str(row.id) if len(pieces) == 1 else f"{row.id}#{n}"
            text = f"Category: {row.category}\nQuestion: {row.question}\nAnswer: {piece}"
            docs.append(
                Document(
                    doc_id=doc_id,
                    record_id=str(row.id),
                    text=text,
                    category=str(row.category),
                    question=str(row.question),
                    answer=piece,
                    source=str(row.source),
                    data_status=str(row.data_status),
                    row_number=row_number,
                    chunk_index=n,
                    chunk_count=len(pieces),
                )
            )
    return docs

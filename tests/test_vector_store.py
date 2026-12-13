import numpy as np
import pytest

from src.document_processor import build_documents
from src.vector_store import VectorStore


def _store(small_df, embedder):
    docs = build_documents(small_df)
    store = VectorStore(embedder.dim)
    store.add(embedder.encode([d.text for d in docs]), docs)
    return store


def test_index_holds_every_document(small_df, embedder):
    assert len(_store(small_df, embedder)) == 3


def test_nearest_neighbour_and_cosine_score(small_df, embedder):
    store = _store(small_df, embedder)
    q = embedder.encode(["hostel gate timings"])[0]
    hits = store.search(q, 3)
    assert hits[0][0].doc_id == "A-2"
    assert hits[0][1] == pytest.approx(float(q @ embedder.encode([hits[0][0].text])[0]), abs=1e-5)
    assert [h[1] for h in hits] == sorted([h[1] for h in hits], reverse=True)


def test_k_larger_than_index_is_clamped(small_df, embedder):
    assert len(_store(small_df, embedder).search(embedder.encode(["fee"])[0], 50)) == 3


def test_empty_index_returns_nothing(embedder):
    assert VectorStore(embedder.dim).search(embedder.encode(["x"])[0], 3) == []


def test_dimension_and_count_mismatch_are_rejected(small_df, embedder):
    store = VectorStore(embedder.dim)
    docs = build_documents(small_df)
    with pytest.raises(ValueError):
        store.add(np.zeros((3, 5), dtype="float32"), docs)
    with pytest.raises(ValueError):
        store.add(np.zeros((2, embedder.dim), dtype="float32"), docs)
    with pytest.raises(ValueError):
        _store(small_df, embedder).search(np.zeros(7, dtype="float32"), 1)


def test_save_and_load_roundtrip(small_df, embedder, tmp_path):
    store = _store(small_df, embedder)
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    q = embedder.encode(["library hours"])[0]
    assert len(loaded) == 3
    assert loaded.search(q, 1)[0][0].doc_id == store.search(q, 1)[0][0].doc_id == "A-3"

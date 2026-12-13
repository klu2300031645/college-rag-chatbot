import sys

import numpy as np
import pytest

from src.embeddings import Embedder, EmbeddingError


def test_stand_in_embedder_returns_normalised_float32(embedder):
    v = embedder.encode(["library timings", "hostel fees"])
    assert v.shape == (2, embedder.dim)
    assert v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)


class _FakeST:
    def __init__(self):
        self.kwargs = None

    def get_sentence_embedding_dimension(self):
        return 4

    def encode(self, texts, **kwargs):
        self.kwargs = kwargs
        return np.ones((len(texts), 4), dtype="float64")


def test_embedder_wrapper_requests_normalised_vectors_and_casts_to_float32():
    e = Embedder()
    e._model = _FakeST()
    out = e.encode(["a", "b", "c"])
    assert out.shape == (3, 4) and out.dtype == np.float32
    assert e._model.kwargs["normalize_embeddings"] is True
    assert e.dimension == 4


def test_embedder_handles_empty_input():
    e = Embedder()
    e._model = _FakeST()
    assert e.encode([]).shape == (0, 4)


def test_default_model_name_is_all_minilm():
    assert Embedder().model_name == "all-MiniLM-L6-v2"


def test_missing_sentence_transformers_gives_helpful_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # forces ImportError
    with pytest.raises(EmbeddingError, match="pip install"):
        Embedder().encode(["hello"])


@pytest.mark.integration
def test_real_minilm_model_dimension_and_semantic_similarity():
    emb = Embedder("all-MiniLM-L6-v2")
    try:
        _ = emb.model
    except EmbeddingError as exc:
        pytest.skip(f"Real embedding model not available here: {exc}")
    assert emb.dimension == 384
    a, b, c = emb.encode(["How much is the yearly tuition?", "What is the annual course fee?", "Who won the football match?"])
    assert float(a @ b) > float(a @ c)

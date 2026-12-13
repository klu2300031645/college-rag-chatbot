"""UI smoke test using Streamlit's AppTest, with the embedder and LLM replaced by offline stand-ins."""
import pytest
from streamlit.testing.v1 import AppTest

from config import NOT_FOUND_MESSAGE
from pathlib import Path

from tests.conftest import HashingEmbedder

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture()
def app(monkeypatch):
    import src.embeddings as emb
    import src.llm as llm

    class FakeEmbedder(HashingEmbedder):
        def __init__(self, model_name="all-MiniLM-L6-v2"):
            self.model_name = model_name

    monkeypatch.setattr(emb, "Embedder", FakeEmbedder)
    monkeypatch.setattr(llm.GroqLLM, "configured", property(lambda self: True))
    monkeypatch.setattr(llm.GroqLLM, "generate", lambda self, q, chunks: chunks[0].document.answer)
    monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.2")
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    return at


def _button(at, text):
    return next(b for b in at.button if text in b.label)


def test_app_starts_without_errors_and_shows_dataset_size(app):
    assert not app.exception
    assert not app.error
    assert any("Dataset records" in m.value and "78" in m.value for m in app.markdown)


def test_sample_question_gets_a_grounded_answer_with_sources(app):
    _button(app, "What are the library timings?").click().run()
    assert not app.exception
    answers = [m for m in app.chat_message if m.name == "assistant"]
    assert answers and "8:30 AM" in answers[-1].markdown[0].value
    assert any("Sources used" in e.label for e in app.expander)


def test_unrelated_question_is_refused_with_exact_message(app):
    app.chat_input[0].set_value("What is the capital of France?").run()
    assert not app.exception
    last = [m for m in app.chat_message if m.name == "assistant"][-1]
    assert NOT_FOUND_MESSAGE in last.markdown[0].value


def test_clear_conversation_button_empties_history(app):
    app.chat_input[0].set_value("What are the library timings?").run()
    assert len(app.chat_message) >= 2
    _button(app, "Clear conversation").click().run()
    assert len(app.chat_message) == 0


def test_dataset_and_evaluation_pages_render(app):
    _button(app, "Dataset").click().run()
    assert not app.exception and app.dataframe
    _button(app, "Evaluation").click().run()
    assert not app.exception
    _button(app, "Run retrieval evaluation").click().run()
    assert not app.exception and len(app.dataframe) >= 1

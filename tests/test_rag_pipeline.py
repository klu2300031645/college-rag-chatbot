import pytest

from config import NOT_FOUND_MESSAGE, SYSTEM_PROMPT
from src.llm import LLMError, build_messages
from src.rag_pipeline import RAGPipeline, is_refusal
from tests.conftest import ExplodingLLM, RecordingLLM


def test_answerable_question_returns_answer_with_sources(small_pipeline):
    r = small_pipeline.ask("What time does the hostel gate close?")
    assert not r.refused and r.reason == "ok"
    assert "10 PM" in r.answer
    assert r.sources[0].document.record_id == "A-2"
    assert r.sources[0].score > 0.2


def test_llm_receives_only_retrieved_chunks_and_the_question(small_pipeline):
    small_pipeline.ask("What time does the hostel gate close?")
    question, chunks = small_pipeline.llm.calls[0]
    assert question == "What time does the hostel gate close?"
    sent = {c.document.record_id for c in chunks}
    assert "A-2" in sent
    assert "A-3" not in sent  # unrelated record must not be sent to the model


def test_out_of_dataset_question_is_refused_without_calling_llm(small_df, embedder):
    pipe = RAGPipeline.from_dataframe(small_df, embedder, ExplodingLLM(), top_k=3, threshold=0.2)
    r = pipe.ask("Who won the football world cup?")
    assert r.refused and r.reason == "no_relevant_context"
    assert r.answer == NOT_FOUND_MESSAGE  # exact mandatory sentence
    assert r.sources == []


@pytest.mark.parametrize(
    "q", ["What is the capital of France?", "Write a Python function to reverse a string.", "Who won the FIFA World Cup in 2022?"]
)
def test_completely_unrelated_questions_never_reach_the_llm_on_real_dataset(real_df, embedder, q):
    pipe = RAGPipeline.from_dataframe(real_df, embedder, ExplodingLLM(), top_k=4, threshold=0.2)
    r = pipe.ask(q)
    assert r.refused and r.answer == NOT_FOUND_MESSAGE


@pytest.mark.parametrize(
    "reply",
    [
        NOT_FOUND_MESSAGE,
        "I could not find this information in the provided dataset",
        "  i could not find this information in the provided dataset!  ",
        "Sorry. I could not find this information in the provided dataset.",
    ],
)
def test_llm_refusals_are_normalised_to_the_exact_message_and_sources_hidden(small_df, embedder, reply):
    pipe = RAGPipeline.from_dataframe(small_df, embedder, RecordingLLM(reply), top_k=3, threshold=0.2)
    r = pipe.ask("What is the hostel gate timing?")
    assert r.refused and r.reason == "llm_refused"
    assert r.answer == NOT_FOUND_MESSAGE
    assert r.sources == []


def test_is_refusal_detection():
    assert is_refusal(NOT_FOUND_MESSAGE)
    assert not is_refusal("The hostel gate closes at 10 PM.")


def test_prompt_contains_strict_system_prompt_context_and_question_only(small_pipeline):
    res = small_pipeline.retrieve("What time does the hostel gate close?")
    msgs = build_messages("What time does the hostel gate close?", res.chunks)
    assert [m["role"] for m in msgs] == ["system", "user"]
    system = msgs[0]["content"]
    assert system.startswith(SYSTEM_PROMPT)
    assert "ONLY the retrieved context" in system
    assert "Do not use your general knowledge" in system
    assert NOT_FOUND_MESSAGE in system
    assert "[Source: A-2" in system and "The hostel gate closes at 10 PM." in system
    assert "library opens" not in system  # records that were not retrieved are not sent
    assert msgs[1]["content"] == "What time does the hostel gate close?"


def test_empty_question_is_handled(small_pipeline):
    r = small_pipeline.ask("   ")
    assert r.reason == "empty_question"
    assert small_pipeline.llm.calls == []


def test_missing_llm_raises_a_clear_error_when_context_exists(small_df, embedder):
    pipe = RAGPipeline.from_dataframe(small_df, embedder, None, top_k=3, threshold=0.2)
    with pytest.raises(LLMError):
        pipe.ask("What is the hostel gate timing?")


def test_llm_errors_propagate_to_the_ui(small_df, embedder):
    class Broken:
        model = "x"

        def generate(self, q, c):
            raise LLMError("Groq rate limit reached.")

    pipe = RAGPipeline.from_dataframe(small_df, embedder, Broken(), top_k=3, threshold=0.2)
    with pytest.raises(LLMError, match="rate limit"):
        pipe.ask("What is the hostel gate timing?")


@pytest.mark.integration
def test_live_groq_and_real_embeddings_end_to_end(real_df):
    import os

    from src.embeddings import Embedder, EmbeddingError
    from src.llm import GroqLLM

    llm = GroqLLM()
    if not llm.configured:
        pytest.skip("GROQ_API_KEY not set")
    emb = Embedder()
    try:
        _ = emb.model
    except EmbeddingError as exc:
        pytest.skip(str(exc))
    pipe = RAGPipeline.from_dataframe(real_df, emb, llm, top_k=4, threshold=float(os.getenv("SIMILARITY_THRESHOLD", 0.3)))
    try:
        good = pipe.ask("What is the application fee for general category students?")
        bad = pipe.ask("Who won the FIFA World Cup in 2022?")
    except LLMError as exc:
        pytest.skip(f"Groq not reachable: {exc}")
    assert "1,000" in good.answer and not good.refused
    assert bad.answer == NOT_FOUND_MESSAGE

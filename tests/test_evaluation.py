import pandas as pd
import pytest

from config import EVAL_QUESTIONS_PATH, NOT_FOUND_MESSAGE
from src.evaluation import evaluate_answers, evaluate_retrieval, load_eval_questions, results_to_markdown, threshold_sweep
from src.rag_pipeline import RAGPipeline
from tests.conftest import RecordingLLM


@pytest.fixture(scope="module")
def eval_df():
    return load_eval_questions(EVAL_QUESTIONS_PATH)


def test_eval_file_has_at_least_10_questions_covering_all_five_kinds(eval_df):
    assert len(eval_df) >= 10
    assert {"Direct factual", "Paraphrased", "Multi-record", "No matching information", "Completely unrelated"} <= set(eval_df["type"])


def test_expected_ids_exist_in_dataset(eval_df, real_df):
    ids = {i for v in eval_df["expected_ids"] for i in v.split("|") if i}
    assert ids <= set(real_df["id"])


def test_retrieval_metrics_structure_and_unrelated_questions_rejected(real_pipeline, eval_df):
    results, m = evaluate_retrieval(real_pipeline, eval_df)
    assert len(results) == len(eval_df)
    assert 0.0 <= m["hit_rate"] <= 1.0 and 0.0 <= m["mrr"] <= 1.0
    unrelated = results[results["type"] == "Completely unrelated"]
    assert unrelated["retrieval_ok"].all()


def test_threshold_sweep_is_monotonic(real_pipeline, eval_df):
    results, _ = evaluate_retrieval(real_pipeline, eval_df)
    sweep = threshold_sweep(results)
    assert sweep["answerable_kept"].is_monotonic_decreasing
    assert sweep["unanswerable_rejected"].is_monotonic_increasing


def test_answer_evaluation_status_logic(real_df, embedder):
    small_eval = pd.DataFrame(
        {
            "test_id": ["T1", "T2", "T3"],
            "type": ["Direct factual", "Direct factual", "Completely unrelated"],
            "question": ["What is the application fee?", "What is the application fee?", "What is the capital of France?"],
            "expected_ids": ["", "", ""],
            "expected_keywords": ["1,000", "999999", ""],
            "expected_answer": ["", "", ""],
            "should_refuse": [False, True, True],
        }
    )
    fee_id = real_df.loc[real_df.question == "What is the application fee?", "id"].iloc[0]
    small_eval.loc[0, "expected_ids"] = fee_id
    pipe = RAGPipeline.from_dataframe(real_df, embedder, RecordingLLM(), top_k=4, threshold=0.2)
    out = evaluate_answers(pipe, small_eval)
    assert out.loc[0, "status"] == "PASS"   # answered, keyword present, expected source used
    assert out.loc[1, "status"] == "FAIL"   # should have refused but answered
    assert out.loc[2, "status"] == "PASS" and out.loc[2, "actual_answer"] == NOT_FOUND_MESSAGE


def test_markdown_report_contains_required_columns(real_df, embedder, eval_df):
    pipe = RAGPipeline.from_dataframe(real_df, embedder, RecordingLLM(), top_k=4, threshold=0.2)
    md = results_to_markdown(evaluate_answers(pipe, eval_df), "# Report")
    for col in ("Question", "Expected answer", "Actual answer", "Grounded", "Status"):
        assert col in md
    assert md.count("\n| T") == len(eval_df)

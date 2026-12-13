"""Run the 21 evaluation questions through the REAL pipeline and write reports/test_report.md.

Needs: internet (first-time model download), GROQ_API_KEY in .env.
Usage:  python scripts/generate_test_report.py
Every number in the report is produced by this run - nothing is filled in by hand.
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DEFAULT_DATASET_PATH, EVAL_QUESTIONS_PATH, REPORT_PATH, get_settings
from src.data_loader import load_dataset
from src.embeddings import Embedder
from src.evaluation import evaluate_answers, evaluate_retrieval, load_eval_questions, results_to_markdown
from src.llm import GroqLLM, LLMError
from src.rag_pipeline import RAGPipeline


def main() -> int:
    s = get_settings()
    df, _ = load_dataset(DEFAULT_DATASET_PATH)
    embedder = Embedder(s.embedding_model)
    llm = GroqLLM()
    pipe = RAGPipeline.from_dataframe(df, embedder, llm, s.top_k, s.similarity_threshold, s.max_chunk_chars)
    eval_df = load_eval_questions(EVAL_QUESTIONS_PATH)

    _, rmetrics = evaluate_retrieval(pipe, eval_df)
    try:
        results = evaluate_answers(pipe, eval_df, progress=lambda p: print(f"\r{p:5.0%}", end=""))
    except LLMError as exc:
        print(f"\nCannot run answer evaluation: {exc}")
        return 1
    print()

    header = (
        "# Test Report - College RAG Chatbot\n\n"
        f"- Generated: {dt.datetime.now():%Y-%m-%d %H:%M}\n"
        f"- Dataset: `{DEFAULT_DATASET_PATH.name}` ({len(df)} records, fictional sample data)\n"
        f"- Embedding model: `{s.embedding_model}` | LLM: `{llm.model}` | top_k={s.top_k} | threshold={s.similarity_threshold}\n"
        f"- Retrieval hit rate (answerable): {rmetrics['hit_rate']:.0%} | MRR: {rmetrics['mrr']:.2f} | "
        f"Out-of-dataset rejected by retrieval: {rmetrics['rejection_rate']:.0%}\n\n"
        "The *Grounded* and *Status* columns are automatic checks (refusal sentence, expected keywords, expected source used). "
        "Read the actual answers yourself as well before submitting."
    )
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(results_to_markdown(results, header), encoding="utf-8")
    print(f"Wrote {REPORT_PATH}  ({(results.status == 'PASS').sum()}/{len(results)} passed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

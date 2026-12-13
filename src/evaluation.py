"""Retrieval and answer evaluation helpers (used by the Evaluation page and the report script)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import NOT_FOUND_MESSAGE
from src.rag_pipeline import RAGPipeline

EVAL_COLUMNS = ["test_id", "type", "question", "expected_ids", "expected_keywords", "expected_answer", "should_refuse"]


def _split(value) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return [p.strip() for p in str(value).split("|") if p.strip()]


def load_eval_questions(source) -> pd.DataFrame:
    df = pd.read_csv(source, dtype=str, keep_default_na=False)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in ("question", "should_refuse") if c not in df.columns]
    if missing:
        raise ValueError(f"Evaluation file is missing column(s): {', '.join(missing)}")
    for col in EVAL_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    if not df["test_id"].astype(bool).all():
        df["test_id"] = [f"T{i:02d}" for i in range(1, len(df) + 1)]
    df["should_refuse"] = df["should_refuse"].str.strip().str.lower().isin(["yes", "true", "1", "y"])
    return df[EVAL_COLUMNS]


def evaluate_retrieval(pipeline: RAGPipeline, eval_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Retrieval-only evaluation (no LLM, no API key needed).

    Answerable question  -> hit if an expected record is inside the chunks that passed the threshold.
    Unanswerable question -> correct if retrieval returns nothing above the threshold.
    """
    rows = []
    for r in eval_df.itertuples(index=False):
        res = pipeline.retrieve(r.question)
        expected = set(_split(r.expected_ids))
        returned = [c.document.record_id for c in res.chunks]
        candidate_ids = [c.document.record_id for c in res.candidates]
        if r.should_refuse:
            ok = not res.has_context
            rank = None
        else:
            ok = bool(expected & set(returned))
            rank = next((i for i, rid in enumerate(candidate_ids, 1) if rid in expected), None)
        rows.append(
            {
                "test_id": r.test_id,
                "type": r.type,
                "question": r.question,
                "should_refuse": r.should_refuse,
                "expected_ids": "|".join(sorted(expected)),
                "retrieved_ids": ", ".join(returned),
                "top_score": round(res.top_score, 3),
                "retrieval_ok": ok,
                "first_hit_rank": rank,
            }
        )
    out = pd.DataFrame(rows)
    ans, una = out[~out.should_refuse], out[out.should_refuse]
    ranks = ans["first_hit_rank"].dropna()
    metrics = {
        "answerable": len(ans),
        "unanswerable": len(una),
        "hit_rate": float(ans["retrieval_ok"].mean()) if len(ans) else float("nan"),
        "mrr": float((1 / ranks).sum() / len(ans)) if len(ans) else float("nan"),
        "rejection_rate": float(una["retrieval_ok"].mean()) if len(una) else float("nan"),
    }
    return out, metrics


def threshold_sweep(results: pd.DataFrame, thresholds=None) -> pd.DataFrame:
    """For each threshold: share of answerable questions whose top score passes, and of unanswerable ones rejected.

    Uses only the best score per question, so it is an approximation that is good enough to pick a threshold.
    """
    thresholds = thresholds if thresholds is not None else np.round(np.arange(0.05, 0.80, 0.05), 2)
    ans = results[~results.should_refuse]["top_score"]
    una = results[results.should_refuse]["top_score"]
    rows = []
    for t in thresholds:
        rows.append(
            {
                "threshold": float(t),
                "answerable_kept": float((ans >= t).mean()) if len(ans) else np.nan,
                "unanswerable_rejected": float((una < t).mean()) if len(una) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def evaluate_answers(pipeline: RAGPipeline, eval_df: pd.DataFrame, progress=None) -> pd.DataFrame:
    """Full end-to-end evaluation (calls the LLM). Automatic checks are heuristics - review answers manually too.

    PASS rules
      should_refuse = yes : answer must be exactly the mandatory refusal sentence.
      should_refuse = no  : answer must not be a refusal, must contain every expected keyword
                            (case-insensitive) and the cited sources must include an expected record.
    """
    rows = []
    total = len(eval_df)
    for i, r in enumerate(eval_df.itertuples(index=False), start=1):
        resp = pipeline.ask(r.question)
        expected_ids = set(_split(r.expected_ids))
        keywords = _split(r.expected_keywords)
        source_ids = [c.document.record_id for c in resp.sources]
        if r.should_refuse:
            grounded = resp.answer.strip() == NOT_FOUND_MESSAGE
            status = "PASS" if grounded else "FAIL"
            note = "Correctly refused." if grounded else "Answered a question that is not in the dataset."
        else:
            kw_ok = all(k.lower() in resp.answer.lower() for k in keywords)
            src_ok = bool(expected_ids & set(source_ids))
            grounded = (not resp.refused) and src_ok
            status = "PASS" if (grounded and kw_ok) else "FAIL"
            note = (
                "Correct and grounded."
                if status == "PASS"
                else f"refused={resp.refused}, keywords_ok={kw_ok}, expected_source_used={src_ok}"
            )
        rows.append(
            {
                "test_id": r.test_id,
                "type": r.type,
                "question": r.question,
                "expected_answer": r.expected_answer,
                "actual_answer": resp.answer,
                "sources": ", ".join(source_ids),
                "top_score": round(resp.top_score, 3),
                "grounded": "Yes" if grounded else "No",
                "status": status,
                "note": note,
            }
        )
        if progress:
            progress(i / total)
    return pd.DataFrame(rows)


def results_to_markdown(results: pd.DataFrame, header: str) -> str:
    def esc(x) -> str:
        return str(x).replace("|", "\\|").replace("\n", " ")

    passed = int((results["status"] == "PASS").sum())
    lines = [header, "", f"**Result: {passed}/{len(results)} tests passed.**", ""]
    lines += [
        "| ID | Type | Question | Expected answer | Actual answer | Sources | Top score | Grounded | Status |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results.itertuples(index=False):
        lines.append(
            f"| {r.test_id} | {esc(r.type)} | {esc(r.question)} | {esc(r.expected_answer)} | "
            f"{esc(r.actual_answer)} | {esc(r.sources) or '-'} | {r.top_score} | {r.grounded} | {r.status} |"
        )
    return "\n".join(lines) + "\n"

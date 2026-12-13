from src.retriever import Retriever
from src.rag_pipeline import build_store


def _retriever(df, embedder, **kw):
    return Retriever(embedder, build_store(df, embedder), **kw)


def test_relevant_record_is_ranked_first(small_df, embedder):
    res = _retriever(small_df, embedder, top_k=3, threshold=0.1).retrieve("When does the library open?")
    assert res.chunks[0].document.record_id == "A-3"
    assert res.chunks[0].rank == 1


def test_top_k_limits_results(real_df, embedder):
    res = _retriever(real_df, embedder, top_k=3, threshold=0.0).retrieve("hostel fees")
    assert len(res.candidates) == 3


def test_threshold_rejects_weak_matches(small_df, embedder):
    r = _retriever(small_df, embedder, top_k=3, threshold=0.2)
    res = r.retrieve("Who won the football world cup?")
    assert not res.has_context
    assert res.chunks == []
    assert len(res.candidates) == 3  # still kept for transparency


def test_threshold_is_configurable_per_call(small_df, embedder):
    r = _retriever(small_df, embedder, top_k=3, threshold=0.99)
    assert not r.retrieve("library opening hours").has_context
    assert r.retrieve("library opening hours", threshold=0.1).has_context


def test_scores_are_sorted_and_within_range(real_df, embedder):
    res = _retriever(real_df, embedder, top_k=5, threshold=0.0).retrieve("What is the application fee?")
    scores = [c.score for c in res.candidates]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= s <= 1.0001 for s in scores)
    assert res.top_score == scores[0]


def test_blank_query_returns_nothing(small_df, embedder):
    res = _retriever(small_df, embedder).retrieve("   ")
    assert not res.has_context and res.candidates == []


def test_multi_record_question_retrieves_both_records(real_df, embedder):
    res = _retriever(real_df, embedder, top_k=5, threshold=0.1).retrieve(
        "Which documents are required for admission and what is the application fee?"
    )
    ids = {c.document.record_id for c in res.chunks}
    docs_id = real_df.loc[real_df.question.str.contains("documents are required"), "id"].iloc[0]
    fee_id = real_df.loc[real_df.question == "What is the application fee?", "id"].iloc[0]
    assert {docs_id, fee_id} <= ids

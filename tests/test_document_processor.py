from src.document_processor import build_documents


def test_one_document_per_row(small_df):
    docs = build_documents(small_df)
    assert len(docs) == 3
    assert [d.doc_id for d in docs] == ["A-1", "A-2", "A-3"]


def test_text_contains_category_question_answer_and_source_is_kept(small_df):
    d = build_documents(small_df)[0]
    assert "Category: Fees" in d.text
    assert "Question: What is the tuition fee" in d.text
    assert "Answer: The tuition fee" in d.text
    assert d.source == "Fee sheet"
    assert d.record_id == "A-1"


def test_long_answers_are_split_into_chunks_that_keep_the_question(small_df):
    small_df.loc[0, "answer"] = " ".join(f"Sentence number {i} is here." for i in range(40))
    docs = [d for d in build_documents(small_df, max_chunk_chars=200) if d.record_id == "A-1"]
    assert len(docs) > 1
    assert docs[0].doc_id == "A-1#1"
    assert all(len(d.answer) <= 200 for d in docs)
    assert all("What is the tuition fee" in d.text for d in docs)
    assert all(d.chunk_count == len(docs) for d in docs)


def test_single_very_long_sentence_is_hard_split(small_df):
    small_df.loc[0, "answer"] = "x" * 500
    docs = [d for d in build_documents(small_df, max_chunk_chars=100) if d.record_id == "A-1"]
    assert len(docs) == 5

import io

import pandas as pd
import pytest

from config import DEFAULT_DATASET_PATH
from src.data_loader import DatasetError, clean_dataframe, load_dataset, read_raw, validate_columns

REQUIRED_TOPICS = {
    "College Introduction", "Courses and Departments", "Admissions", "Eligibility Criteria", "Fee Structure",
    "Scholarships", "Examination Details", "Academic Calendar", "Hostel Facilities", "Library Facilities",
    "Placement Information", "Internship Opportunities", "Contact Information",
}


def test_default_dataset_loads_and_covers_all_required_topics():
    df, report = load_dataset(DEFAULT_DATASET_PATH)
    assert len(df) >= 50
    assert report.rows_final == len(df)
    assert list(df.columns) == ["id", "category", "question", "answer", "source", "data_status"]
    assert REQUIRED_TOPICS <= set(df["category"])
    assert df["id"].is_unique


def test_default_dataset_is_clearly_labelled_as_sample():
    df, _ = load_dataset(DEFAULT_DATASET_PATH)
    assert df["data_status"].str.contains("SAMPLE", case=False).all()


def test_default_dataset_is_already_clean():
    _, report = load_dataset(DEFAULT_DATASET_PATH)
    assert report.rows_missing_values == 0
    assert report.rows_duplicate == 0


def test_missing_required_column_raises():
    with pytest.raises(DatasetError, match="answer"):
        validate_columns(pd.DataFrame({"question": ["q"]}))


def test_column_names_are_normalised():
    df = validate_columns(pd.DataFrame({" Question ": ["q"], "ANSWER": ["a"]}))
    assert {"question", "answer"} <= set(df.columns)


def test_cleaning_removes_missing_and_duplicates_and_trims_text():
    raw = pd.DataFrame(
        {
            "id": ["1", "2", "3", "4", "5"],
            "question": ["  What is  X? ", "what is x?", "Missing answer?", "", "Other?"],
            "answer": ["Answer   one", "ANSWER ONE", "", "No question", "Fine"],
        }
    )
    df, report = clean_dataframe(raw)
    assert report.rows_loaded == 5
    assert report.rows_missing_values == 2   # blank answer, blank question
    assert report.rows_duplicate == 1        # case/whitespace-insensitive duplicate
    assert report.rows_final == 2 == len(df)
    assert df.loc[0, "question"] == "What is X?"
    assert df.loc[0, "answer"] == "Answer one"


def test_optional_columns_are_filled_and_ids_generated():
    df, _ = clean_dataframe(pd.DataFrame({"question": ["q1", "q2"], "answer": ["a1", "a2"]}))
    assert list(df["id"]) == ["REC-001", "REC-002"]
    assert (df["category"] == "General").all()


def test_duplicate_ids_are_made_unique():
    raw = pd.DataFrame({"id": ["X", "X"], "question": ["q1", "q2"], "answer": ["a1", "a2"]})
    df, report = clean_dataframe(raw)
    assert df["id"].is_unique
    assert report.ids_made_unique == 1


def test_everything_removed_raises():
    with pytest.raises(DatasetError, match="No usable rows"):
        clean_dataframe(pd.DataFrame({"question": ["", ""], "answer": ["", ""]}))


def test_uploaded_csv_file_object():
    buf = io.BytesIO(b"question,answer\nHello?,World\n")
    df, _ = load_dataset(buf, name="upload.csv")
    assert len(df) == 1


def test_uploaded_json_file_object():
    buf = io.BytesIO(b'[{"question": "Q?", "answer": "A."}]')
    df, _ = load_dataset(buf, name="upload.json")
    assert df.loc[0, "answer"] == "A."


def test_unsupported_extension_and_missing_file():
    with pytest.raises(DatasetError, match="Unsupported"):
        read_raw(io.BytesIO(b"x"), name="data.xlsx")
    with pytest.raises(DatasetError, match="not found"):
        read_raw("does_not_exist.csv")


def test_empty_file_raises():
    with pytest.raises(DatasetError):
        read_raw(io.BytesIO(b""), name="empty.csv")

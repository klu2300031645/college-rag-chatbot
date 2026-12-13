"""STEP 1 - Load, validate and clean the dataset with Pandas."""
from __future__ import annotations

import io
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO

import pandas as pd

REQUIRED_COLUMNS = ["question", "answer"]
OPTIONAL_COLUMNS = ["id", "category", "source", "data_status"]
TEXT_COLUMNS = REQUIRED_COLUMNS + OPTIONAL_COLUMNS


class DatasetError(Exception):
    """Raised when a dataset cannot be loaded or is invalid."""


@dataclass
class CleaningReport:
    rows_loaded: int = 0
    rows_missing_values: int = 0
    rows_duplicate: int = 0
    rows_final: int = 0
    ids_made_unique: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


def read_raw(source: str | Path | BinaryIO, name: str | None = None) -> pd.DataFrame:
    """Read a CSV or JSON file from a path or an uploaded file object."""
    file_name = name or (str(source) if isinstance(source, (str, Path)) else getattr(source, "name", ""))
    suffix = Path(file_name).suffix.lower()
    try:
        if suffix == ".csv":
            return pd.read_csv(source, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if suffix == ".json":
            if hasattr(source, "read"):
                return pd.read_json(io.BytesIO(source.read()), dtype=False)
            return pd.read_json(source, dtype=False)
    except FileNotFoundError as exc:
        raise DatasetError(f"Dataset file not found: {file_name}") from exc
    except pd.errors.EmptyDataError as exc:
        raise DatasetError("The dataset file is empty.") from exc
    except (pd.errors.ParserError, ValueError, UnicodeDecodeError) as exc:
        raise DatasetError(f"Could not parse the dataset file: {exc}") from exc
    raise DatasetError(f"Unsupported file type '{suffix}'. Use a .csv or .json file.")


def validate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names and make sure the required columns exist."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Found columns: {', '.join(df.columns) or 'none'}."
        )
    return df


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Trim text, drop incomplete and duplicate rows, and guarantee unique ids."""
    df = validate_columns(df)
    report = CleaningReport(rows_loaded=len(df))

    for col in OPTIONAL_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    for col in TEXT_COLUMNS:
        s = df[col].astype("string")
        s = s.str.replace(r"\s+", " ", regex=True).str.strip()
        df[col] = s.mask(s == "")

    before = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS)
    report.rows_missing_values = before - len(df)

    key = df["question"].str.lower() + "||" + df["answer"].str.lower()
    before = len(df)
    df = df[~key.duplicated(keep="first")]
    report.rows_duplicate = before - len(df)

    if df.empty:
        raise DatasetError("No usable rows remain after cleaning (every row was empty or duplicated).")

    df = df.reset_index(drop=True)
    df["category"] = df["category"].fillna("General")
    df["source"] = df["source"].fillna("Dataset row")
    df["data_status"] = df["data_status"].fillna("Not specified")

    ids, seen = [], {}
    for i, raw_id in enumerate(df["id"].tolist(), start=1):
        base = str(raw_id) if pd.notna(raw_id) else f"REC-{i:03d}"
        if base in seen:
            seen[base] += 1
            report.ids_made_unique += 1
            base = f"{base}-{seen[base]}"
        else:
            seen[base] = 1
        ids.append(base)
    df["id"] = ids

    df = df[["id", "category", "question", "answer", "source", "data_status"]].astype(object)
    report.rows_final = len(df)
    return df, report


def load_dataset(source: str | Path | BinaryIO, name: str | None = None) -> tuple[pd.DataFrame, CleaningReport]:
    """Read + validate + clean in one call."""
    return clean_dataframe(read_raw(source, name))

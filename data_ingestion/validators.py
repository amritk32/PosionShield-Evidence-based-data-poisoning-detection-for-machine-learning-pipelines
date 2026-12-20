"""Validation helpers for uploaded datasets."""

import csv
from pathlib import Path

import pandas as pd

from data_ingestion.config import (
    MAX_COLUMNS,
    MAX_FILE_SIZE_MB,
    MAX_ROWS,
    SUPPORTED_EXTENSIONS,
)


def validate_extension(file_name: str) -> list[str]:
    """Return extension validation errors for a file name."""
    extension = Path(file_name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        return [f"Unsupported file extension '{extension}'. Supported extensions: {supported}."]
    return []


def validate_file_size(file_size: int) -> list[str]:
    """Return file-size validation errors."""
    max_size_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
    if file_size > max_size_bytes:
        return [f"File exceeds the maximum size of {MAX_FILE_SIZE_MB} MB."]
    return []


def read_column_names(path: Path) -> list[str]:
    """Read the CSV header without pandas renaming duplicate columns."""
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.reader(file):
            if row:
                return row
    return []


def validate_column_names(column_names: list[str]) -> list[str]:
    """Return errors for missing, blank, or duplicate column names."""
    errors: list[str] = []
    if len(column_names) < 2:
        errors.append("Dataset must contain at least 2 columns.")

    blank_columns = [
        str(index + 1)
        for index, name in enumerate(column_names)
        if not name.strip()
    ]
    if blank_columns:
        errors.append(
            "Column names must not be blank (column positions: "
            f"{', '.join(blank_columns)})."
        )

    seen: set[str] = set()
    duplicates: list[str] = []
    for name in column_names:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        errors.append(f"Column names must be unique (duplicates: {', '.join(duplicates)}).")
    return errors


def validate_dataframe(
    dataframe: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """Return data-shape errors and non-blocking warnings."""
    errors: list[str] = []
    warnings: list[str] = []

    if dataframe.empty:
        errors.append("Dataset must not be empty.")
    if len(dataframe.index) > MAX_ROWS:
        errors.append(f"Dataset exceeds the maximum of {MAX_ROWS} rows.")
    if len(dataframe.columns) > MAX_COLUMNS:
        errors.append(f"Dataset exceeds the maximum of {MAX_COLUMNS} columns.")

    empty_columns = [
        str(column)
        for column in dataframe.columns
        if bool(dataframe[column].isna().all())
    ]
    if empty_columns:
        warnings.append(f"Columns are entirely empty: {', '.join(empty_columns)}.")

    duplicate_count = int(dataframe.duplicated().sum())
    if duplicate_count:
        warnings.append(f"Dataset contains {duplicate_count} duplicate row(s).")

    return errors, warnings

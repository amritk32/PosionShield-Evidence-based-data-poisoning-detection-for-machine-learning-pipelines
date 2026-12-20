"""Infer semantic column types from pandas Series."""

import pandas as pd
from pandas.api.types import (
    is_datetime64_any_dtype,
    is_float_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)

from schemas.common_schema import ColumnType


def _parses_as_datetime(values: pd.Series) -> bool:
    """Return whether all non-null string values parse as datetimes."""
    if values.empty or not all(isinstance(value, str) for value in values):
        return False
    parsed = pd.to_datetime(
        values,
        format="mixed",
        errors="coerce",
        utc=True,
    )
    return bool(parsed.notna().all())


def infer_column_type(series: pd.Series) -> ColumnType:
    """Infer a column type from its dtype, cardinality, and values."""
    dtype = series.dtype
    values = series.dropna()
    row_count = len(series)
    cardinality = int(values.nunique(dropna=True))

    if is_datetime64_any_dtype(dtype):
        return ColumnType.DATETIME
    if cardinality == 0:
        return ColumnType.CATEGORICAL
    if is_object_dtype(dtype) or is_string_dtype(dtype):
        if _parses_as_datetime(values):
            return ColumnType.DATETIME
    if cardinality == 2:
        return ColumnType.BINARY

    if (
        is_object_dtype(dtype)
        and row_count > 0
        and cardinality / row_count > 0.5
    ):
        average_length = float(values.map(str).str.len().mean())
        if average_length > 30:
            return ColumnType.TEXT

    if (
        cardinality > 1
        and row_count > 0
        and cardinality / row_count >= 0.95
        and not is_float_dtype(dtype)
    ):
        return ColumnType.ID_LIKE

    # Numeric codes such as MSSubClass will be treated as numeric; this is a
    # known, accepted limitation.
    if is_numeric_dtype(dtype):
        return ColumnType.NUMERIC

    return ColumnType.CATEGORICAL

"""Build deterministic numeric matrices for model-based checks."""

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from common.exceptions import ModuleSkipped


def build_model_matrix(
    df: pd.DataFrame,
    feature_cols: list[str],
    seed: int,
) -> np.ndarray:
    """Impute, scale, and encode features without mutating the source frame.

    Ordinal codes impose a fake order on nominal categories.
    """
    del seed  # Kept in the interface so model-based callers share one seed argument.
    if not feature_cols:
        raise ModuleSkipped("No feature columns are available.")

    working = df.loc[:, feature_cols].copy(deep=True)
    matrix = np.zeros((len(working.index), len(feature_cols)), dtype=np.float64)

    for column_index, column in enumerate(feature_cols):
        series = working[column]
        if is_numeric_dtype(series.dtype):
            numeric = pd.to_numeric(series, errors="coerce").replace(
                [np.inf, -np.inf],
                np.nan,
            )
            median = numeric.median()
            imputed = numeric.fillna(float(median) if pd.notna(median) else 0.0)
            values = imputed.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        else:
            values_as_strings = series.astype(str).where(series.notna(), "nan")
            codes, _ = pd.factorize(values_as_strings, sort=True)
            values = codes.astype(np.float64, copy=True)

        standard_deviation = float(np.std(values))
        if standard_deviation > 0:
            matrix[:, column_index] = (
                values - float(np.mean(values))
            ) / standard_deviation

    return matrix

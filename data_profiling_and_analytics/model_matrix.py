"""Build deterministic numeric matrices for model-based checks."""

import numpy as np
import pandas as pd

from common.exceptions import ModuleSkipped
from data_profiling_and_analytics.type_inference import infer_column_type
from schemas.common_schema import ColumnType


def build_model_matrix(
    df: pd.DataFrame,
    feature_cols: list[str],
    seed: int,
) -> np.ndarray:
    """Impute, scale, and encode feature columns without mutating the source frame."""
    del seed  # Kept in the interface so model-based callers share one seed argument.
    if not feature_cols:
        raise ModuleSkipped("No feature columns are available.")

    working = df.loc[:, feature_cols].copy(deep=True)
    matrix = np.zeros((len(working.index), len(feature_cols)), dtype=np.float64)

    for column_index, column in enumerate(feature_cols):
        series = working[column]
        if infer_column_type(series) == ColumnType.NUMERIC:
            numeric = pd.to_numeric(series, errors="coerce").to_numpy(
                dtype=np.float64,
                na_value=np.nan,
            )
            numeric[~np.isfinite(numeric)] = np.nan
            finite_values = numeric[np.isfinite(numeric)]
            median = float(np.median(finite_values)) if finite_values.size else 0.0
            imputed = np.where(np.isnan(numeric), median, numeric)
            standard_deviation = float(np.std(imputed))
            if standard_deviation > 0:
                matrix[:, column_index] = (
                    imputed - float(np.mean(imputed))
                ) / standard_deviation
        else:
            codes, _ = pd.factorize(
                series.astype("object"),
                sort=False,
                use_na_sentinel=False,
            )
            matrix[:, column_index] = codes.astype(np.float64)

    return matrix

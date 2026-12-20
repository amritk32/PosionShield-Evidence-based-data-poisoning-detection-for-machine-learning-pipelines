"""IQR-based univariate anomaly detection."""

import numpy as np
import pandas as pd

from common.exceptions import ModuleSkipped
from data_profiling_and_analytics.type_inference import infer_column_type
from schemas.analytics_schema import AnomalyEvidence, DatasetAnalyticsInput
from schemas.common_schema import ColumnType


def run(
    df: pd.DataFrame,
    feature_cols: list[str],
    input: DatasetAnalyticsInput,
) -> list[AnomalyEvidence]:
    """Flag numeric feature values outside their 1.5-IQR bounds."""
    del input
    numeric_columns = [
        column
        for column in feature_cols
        if column in df.columns
        and infer_column_type(df[column]) == ColumnType.NUMERIC
    ]
    if not numeric_columns:
        raise ModuleSkipped("IQR requires at least one numeric feature.")

    evidence: list[AnomalyEvidence] = []
    for column in numeric_columns:
        values = pd.to_numeric(df[column], errors="coerce").to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )
        valid_positions = np.flatnonzero(np.isfinite(values))
        finite_values = values[valid_positions]
        if finite_values.size == 0:
            continue

        q1, q3 = np.quantile(finite_values, [0.25, 0.75])
        interquartile_range = q3 - q1
        if interquartile_range == 0:
            continue

        lower_bound = q1 - 1.5 * interquartile_range
        upper_bound = q3 + 1.5 * interquartile_range
        flagged_positions = valid_positions[
            (finite_values < lower_bound) | (finite_values > upper_bound)
        ]
        if flagged_positions.size == 0:
            continue

        flagged_count = int(flagged_positions.size)
        flagged_fraction = flagged_count / len(df.index)
        evidence.append(
            AnomalyEvidence(
                evidence_id=f"iqr-{len(evidence) + 1:03d}",
                column_name=str(column),
                detector_name="iqr",
                flagged_count=flagged_count,
                anomaly_score=float(min(1.0, flagged_fraction / 0.10)),
                sample_indices=sorted(int(index) for index in flagged_positions),
            )
        )
    return evidence

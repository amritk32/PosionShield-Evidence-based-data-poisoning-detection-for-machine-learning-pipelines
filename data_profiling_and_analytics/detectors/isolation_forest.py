"""Isolation Forest multivariate anomaly detection."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from common.exceptions import ModuleSkipped
from data_profiling_and_analytics.model_matrix import build_model_matrix
from schemas.analytics_schema import AnomalyEvidence, DatasetAnalyticsInput


def run(
    df: pd.DataFrame,
    feature_cols: list[str],
    input: DatasetAnalyticsInput,
) -> list[AnomalyEvidence]:
    """Detect multivariate anomalies with a seeded Isolation Forest."""
    if len(df.index) < 2:
        raise ModuleSkipped("Isolation Forest requires at least two rows.")

    matrix = build_model_matrix(df, feature_cols, input.random_seed)
    model = IsolationForest(
        contamination="auto",
        random_state=input.random_seed,
    )
    predictions = model.fit_predict(matrix)
    flagged_positions = np.flatnonzero(predictions == -1)
    if flagged_positions.size == 0:
        return []

    anomaly_values = -model.score_samples(matrix)
    value_range = float(np.max(anomaly_values) - np.min(anomaly_values))
    if value_range > 0:
        normalized_scores = (anomaly_values - np.min(anomaly_values)) / value_range
    else:
        normalized_scores = np.zeros_like(anomaly_values)

    return [
        AnomalyEvidence(
            evidence_id="isolation_forest-001",
            column_name="__multivariate__",
            detector_name="isolation_forest",
            flagged_count=int(flagged_positions.size),
            anomaly_score=float(np.mean(normalized_scores[flagged_positions])),
            sample_indices=sorted(int(index) for index in flagged_positions),
        )
    ]

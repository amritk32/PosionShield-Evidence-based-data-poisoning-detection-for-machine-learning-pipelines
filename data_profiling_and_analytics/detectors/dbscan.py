"""DBSCAN-based multivariate anomaly detection."""

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from common.exceptions import ModuleSkipped
from data_profiling_and_analytics.model_matrix import build_model_matrix
from schemas.analytics_schema import AnomalyEvidence, DatasetAnalyticsInput

DBSCAN_EPSILON = 0.5
DBSCAN_MIN_SAMPLES = 5


def run(
    df: pd.DataFrame,
    feature_cols: list[str],
    input: DatasetAnalyticsInput,
) -> list[AnomalyEvidence]:
    """Flag rows DBSCAN classifies as noise."""
    row_count = len(df.index)
    if row_count < DBSCAN_MIN_SAMPLES:
        raise ModuleSkipped("DBSCAN requires at least five rows.")

    matrix = build_model_matrix(df, feature_cols, input.random_seed)
    labels = DBSCAN(
        eps=DBSCAN_EPSILON,
        min_samples=DBSCAN_MIN_SAMPLES,
    ).fit_predict(matrix)
    flagged_positions = np.flatnonzero(labels == -1)
    if flagged_positions.size == 0:
        return []

    fraction = flagged_positions.size / row_count
    return [
        AnomalyEvidence(
            evidence_id="dbscan-001",
            column_name="__multivariate__",
            detector_name="dbscan",
            flagged_count=int(flagged_positions.size),
            anomaly_score=float(min(1.0, fraction)),
            sample_indices=sorted(int(position) for position in flagged_positions),
        )
    ]

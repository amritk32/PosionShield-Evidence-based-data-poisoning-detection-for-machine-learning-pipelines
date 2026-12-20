"""Local Outlier Factor multivariate anomaly detection."""

import numpy as np
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor

from common.exceptions import ModuleSkipped
from data_profiling_and_analytics.model_matrix import build_model_matrix
from schemas.analytics_schema import AnomalyEvidence, DatasetAnalyticsInput

MAX_FLAG_FRACTION = 0.10
_MAX_TRAINING_ROWS = 20000


def _normalized_flag_score(anomaly_values: np.ndarray, flagged: np.ndarray) -> float:
    """Return mean min-max normalized anomaly score for flagged rows."""
    value_range = float(np.max(anomaly_values) - np.min(anomaly_values))
    if value_range == 0:
        return 0.0
    normalized = (anomaly_values - np.min(anomaly_values)) / value_range
    return float(np.mean(normalized[flagged]))


def run(
    df: pd.DataFrame,
    feature_cols: list[str],
    input: DatasetAnalyticsInput,
) -> list[AnomalyEvidence]:
    """Detect multivariate anomalies with Local Outlier Factor."""
    row_count = len(df.index)
    if row_count < 2:
        raise ModuleSkipped("LOF requires at least two rows.")

    matrix = build_model_matrix(df, feature_cols, input.random_seed)
    if row_count <= _MAX_TRAINING_ROWS:
        model = LocalOutlierFactor(
            n_neighbors=min(20, row_count - 1),
            contamination="auto",
        )
        predictions = model.fit_predict(matrix)
        anomaly_values = -model.negative_outlier_factor_
        scored_positions = np.arange(row_count, dtype=np.int64)
    else:
        rng = np.random.default_rng(input.random_seed)
        training_positions = np.sort(
            rng.choice(row_count, size=_MAX_TRAINING_ROWS, replace=False)
        )
        remaining_mask = np.ones(row_count, dtype=bool)
        remaining_mask[training_positions] = False
        scored_positions = np.flatnonzero(remaining_mask)

        model = LocalOutlierFactor(
            n_neighbors=20,
            contamination="auto",
            novelty=True,
        )
        model.fit(matrix[training_positions])
        predictions = model.predict(matrix[scored_positions])
        anomaly_values = -model.score_samples(matrix[scored_positions])

    flagged = predictions == -1
    flagged_prediction_positions = np.flatnonzero(flagged)
    max_flagged_count = int(row_count * MAX_FLAG_FRACTION)
    if flagged_prediction_positions.size > max_flagged_count:
        order = np.argsort(anomaly_values[flagged_prediction_positions])[::-1]
        flagged_prediction_positions = flagged_prediction_positions[
            order[:max_flagged_count]
        ]
        flagged = np.zeros_like(flagged, dtype=bool)
        flagged[flagged_prediction_positions] = True
    flagged_positions = scored_positions[flagged_prediction_positions]
    if flagged_positions.size == 0:
        return []

    return [
        AnomalyEvidence(
            evidence_id="lof-001",
            column_name="__multivariate__",
            detector_name="lof",
            flagged_count=int(flagged_positions.size),
            anomaly_score=_normalized_flag_score(anomaly_values, flagged),
            sample_indices=sorted(int(index) for index in flagged_positions),
        )
    ]

"""Nearest-neighbour label-consistency evidence."""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from common.exceptions import ModuleSkipped
from data_profiling_and_analytics.model_matrix import build_model_matrix
from schemas.analytics_schema import (
    ColumnAnalytics,
    DatasetAnalyticsInput,
    DatasetProfile,
    IntegrityEvidence,
)
from schemas.common_schema import TaskType

_CLASSIFICATION_TASKS = {
    TaskType.BINARY_CLASSIFICATION,
    TaskType.MULTICLASS_CLASSIFICATION,
}
LABEL_CONSISTENCY_SATURATION = 0.25


def run(
    df: pd.DataFrame,
    feature_cols: list[str],
    profile: DatasetProfile,
    column_analytics: list[ColumnAnalytics],
    correlation_data: dict[str, dict[str, float]],
    input: DatasetAnalyticsInput,
) -> list[IntegrityEvidence]:
    """Flag labels that disagree with a strong majority of feature neighbours."""
    del profile, column_analytics, correlation_data
    if input.task_type not in _CLASSIFICATION_TASKS:
        raise ModuleSkipped("classification only")
    if not feature_cols:
        raise ModuleSkipped("Label consistency requires feature columns.")
    if df[input.target_column].isna().any():
        raise ModuleSkipped("Label consistency cannot use missing target labels.")

    row_count = len(df.index)
    if row_count < 2:
        raise ModuleSkipped("Label consistency requires at least two rows.")

    labels, label_categories = pd.factorize(df[input.target_column], sort=False)
    if len(label_categories) < 2:
        raise ModuleSkipped("Label consistency requires at least two classes.")

    matrix = build_model_matrix(df, feature_cols, input.random_seed)
    neighbour_count = min(5, row_count - 1)
    query_count = min(neighbour_count + 1, row_count)
    neighbours = NearestNeighbors(n_neighbors=query_count)
    neighbours.fit(matrix)
    neighbour_positions = neighbours.kneighbors(matrix, return_distance=False)

    flagged_positions: list[int] = []
    for row_position, candidate_positions in enumerate(neighbour_positions):
        other_positions = [
            int(position)
            for position in candidate_positions
            if int(position) != row_position
        ][:neighbour_count]
        if not other_positions:
            continue

        neighbour_labels, counts = np.unique(
            labels[np.asarray(other_positions, dtype=np.int64)],
            return_counts=True,
        )
        majority_position = int(np.argmax(counts))
        majority_label = int(neighbour_labels[majority_position])
        agreement_fraction = float(counts[majority_position] / len(other_positions))
        if majority_label != int(labels[row_position]) and agreement_fraction >= 0.8:
            flagged_positions.append(row_position)

    if not flagged_positions:
        return []

    flagged_count = len(flagged_positions)
    fraction = flagged_count / row_count
    percentage = fraction * 100
    return [
        IntegrityEvidence(
            evidence_id="label_consistency-001",
            check_name="label_consistency",
            column_name="__label__",
            metric_value=float(fraction),
            flagged_count=flagged_count,
            evidence_summary=(
                f"{flagged_count} rows ({percentage:.1f}%) were flagged because "
                f"their label disagrees with at least 80% of their "
                f"{neighbour_count} nearest neighbours."
            ),
            evidence_score=float(
                min(1.0, fraction / LABEL_CONSISTENCY_SATURATION)
            ),
            sample_indices=sorted(int(position) for position in flagged_positions),
        )
    ]

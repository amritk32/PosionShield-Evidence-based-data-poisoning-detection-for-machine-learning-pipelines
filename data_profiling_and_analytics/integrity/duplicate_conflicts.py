"""Evidence for duplicate feature rows with inconsistent labels."""

import pandas as pd

from common.exceptions import ModuleSkipped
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
DUPLICATE_CONFLICTS_SATURATION = 0.25
DUPLICATE_CONFLICTS_SCORE_OFFSET = 0.001


def run(
    df: pd.DataFrame,
    feature_cols: list[str],
    profile: DatasetProfile,
    column_analytics: list[ColumnAnalytics],
    correlation_data: dict[str, dict[str, float]],
    input: DatasetAnalyticsInput,
) -> list[IntegrityEvidence]:
    """Flag duplicate feature groups that contain multiple target labels."""
    del profile, column_analytics, correlation_data
    if input.task_type not in _CLASSIFICATION_TASKS:
        raise ModuleSkipped("classification only")
    if not feature_cols:
        raise ModuleSkipped("Duplicate conflict checks require feature columns.")

    feature_frame = df.loc[:, feature_cols].copy(deep=True)
    grouped = feature_frame.groupby(
        feature_cols,
        dropna=False,
        sort=False,
        observed=True,
    )
    target = df[input.target_column]
    flagged_positions: set[int] = set()
    for positions in grouped.indices.values():
        if target.iloc[positions].nunique(dropna=True) > 1:
            flagged_positions.update(int(position) for position in positions)

    if not flagged_positions:
        return []

    ordered_positions = sorted(flagged_positions)
    flagged_count = len(ordered_positions)
    fraction = flagged_count / len(df.index)
    percentage = fraction * 100
    return [
        IntegrityEvidence(
            evidence_id="duplicate_conflicts-001",
            check_name="duplicate_conflicts",
            column_name="__label__",
            metric_value=float(fraction),
            flagged_count=flagged_count,
            evidence_summary=(
                f"{flagged_count} rows ({percentage:.1f}%) were flagged in "
                "duplicate feature groups with inconsistent labels."
            ),
            evidence_score=float(
                min(
                    1.0,
                    fraction / DUPLICATE_CONFLICTS_SATURATION
                    + DUPLICATE_CONFLICTS_SCORE_OFFSET,
                )
            ),
            sample_indices=ordered_positions,
        )
    ]

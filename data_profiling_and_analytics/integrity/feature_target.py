"""Evidence for suspiciously strong feature-target associations."""

import pandas as pd

from common.exceptions import ModuleSkipped
from schemas.analytics_schema import (
    ColumnAnalytics,
    DatasetAnalyticsInput,
    DatasetProfile,
    IntegrityEvidence,
)


def run(
    df: pd.DataFrame,
    feature_cols: list[str],
    profile: DatasetProfile,
    column_analytics: list[ColumnAnalytics],
    correlation_data: dict[str, dict[str, float]],
    input: DatasetAnalyticsInput,
) -> list[IntegrityEvidence]:
    """Flag feature-target associations above the configured threshold."""
    del df, profile, correlation_data
    if not feature_cols:
        raise ModuleSkipped("Feature-target checks require feature columns.")

    features = set(feature_cols)
    evidence: list[IntegrityEvidence] = []
    for column in column_analytics:
        association = column.target_association
        if (
            column.column_name not in features
            or column.column_name == input.target_column
            or association is None
            or association <= 0.95
        ):
            continue

        evidence.append(
            IntegrityEvidence(
                evidence_id=f"feature_target-{len(evidence) + 1:03d}",
                check_name="feature_target",
                column_name=column.column_name,
                metric_value=float(association),
                flagged_count=0,
                evidence_summary=(
                    f"Feature '{column.column_name}' had a target association of "
                    f"{association:.3f} and was flagged as suspiciously strong; "
                    "this column-level evidence flags 0 rows."
                ),
                evidence_score=float(association),
                sample_indices=[],
            )
        )
    return evidence

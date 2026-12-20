"""Evidence for highly correlated feature pairs."""

import math
from itertools import combinations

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
    """Flag feature pairs whose absolute Spearman correlation exceeds 0.98."""
    del df, profile, column_analytics, input
    if len(feature_cols) < 2:
        raise ModuleSkipped("Correlation checks require at least two feature columns.")

    evidence: list[IntegrityEvidence] = []
    usable_pairs = 0
    for column_a, column_b in combinations(feature_cols, 2):
        correlation = correlation_data.get(column_a, {}).get(column_b)
        if correlation is None:
            correlation = correlation_data.get(column_b, {}).get(column_a)
        if correlation is None or not math.isfinite(correlation):
            continue
        usable_pairs += 1

        effect_size = abs(float(correlation))
        if effect_size <= 0.98:
            continue
        evidence.append(
            IntegrityEvidence(
                evidence_id=f"correlation_check-{len(evidence) + 1:03d}",
                check_name="correlation_check",
                column_name=f"{column_a}|{column_b}",
                metric_value=effect_size,
                flagged_count=0,
                evidence_summary=(
                    f"Features '{column_a}' and '{column_b}' had an absolute "
                    f"Spearman correlation of {effect_size:.3f} and were flagged; "
                    "this column-level evidence flags 0 rows."
                ),
                evidence_score=effect_size,
                sample_indices=[],
            )
        )
    if usable_pairs == 0:
        raise ModuleSkipped("Correlation checks require numeric feature pairs.")
    return evidence

"""Cleanlab out-of-fold label-issue evidence."""

import importlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder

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
CONFIDENT_LEARNING_SATURATION = 0.25


def run(
    df: pd.DataFrame,
    feature_cols: list[str],
    profile: DatasetProfile,
    column_analytics: list[ColumnAnalytics],
    correlation_data: dict[str, dict[str, float]],
    input: DatasetAnalyticsInput,
) -> list[IntegrityEvidence]:
    """Find likely label issues using cleanlab and out-of-fold probabilities."""
    del profile, column_analytics, correlation_data
    if input.task_type not in _CLASSIFICATION_TASKS:
        raise ModuleSkipped("classification only")

    try:
        cleanlab_filter = importlib.import_module("cleanlab.filter")
    except ModuleNotFoundError as exc:
        if exc.name not in {"cleanlab", "cleanlab.filter"}:
            raise
        raise ModuleSkipped("cleanlab not installed") from exc
    find_label_issues = getattr(cleanlab_filter, "find_label_issues", None)
    if not callable(find_label_issues):
        raise ModuleSkipped("cleanlab.find_label_issues is unavailable.")

    if not feature_cols:
        raise ModuleSkipped("Confident learning requires feature columns.")
    target = df[input.target_column]
    if target.isna().any():
        raise ModuleSkipped("Confident learning cannot use missing target labels.")

    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(target.to_numpy())
    if len(label_encoder.classes_) < 2:
        raise ModuleSkipped("Confident learning requires at least two classes.")

    _, class_counts = np.unique(encoded_labels, return_counts=True)
    fold_count = min(5, int(class_counts.min()))
    if fold_count < 2:
        raise ModuleSkipped("Confident learning requires at least two samples per class.")

    matrix = build_model_matrix(df, feature_cols, input.random_seed)
    splitter = StratifiedKFold(
        n_splits=fold_count,
        shuffle=True,
        random_state=input.random_seed,
    )
    classifier = RandomForestClassifier(
        n_estimators=100,
        random_state=input.random_seed,
    )
    probabilities = cross_val_predict(
        classifier,
        matrix,
        encoded_labels,
        cv=splitter,
        method="predict_proba",
    )
    label_issues = np.asarray(
        find_label_issues(labels=encoded_labels, pred_probs=probabilities),
        dtype=bool,
    )
    flagged_positions = np.flatnonzero(label_issues)
    if flagged_positions.size == 0:
        return []

    flagged_count = int(flagged_positions.size)
    fraction = flagged_count / len(df.index)
    percentage = fraction * 100
    return [
        IntegrityEvidence(
            evidence_id="confident_learning-001",
            check_name="confident_learning",
            column_name="__label__",
            metric_value=float(fraction),
            flagged_count=flagged_count,
            evidence_summary=(
                f"{flagged_count} rows ({percentage:.1f}%) were flagged as label "
                "issues by out-of-fold confident learning."
            ),
            evidence_score=float(
                min(1.0, fraction / CONFIDENT_LEARNING_SATURATION)
            ),
            sample_indices=sorted(int(position) for position in flagged_positions),
        )
    ]

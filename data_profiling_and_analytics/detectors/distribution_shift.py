"""Fold-versus-remainder distribution-shift evidence."""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.model_selection import KFold, StratifiedKFold

from common.exceptions import ModuleSkipped
from data_profiling_and_analytics.type_inference import infer_column_type
from schemas.analytics_schema import AnomalyEvidence, DatasetAnalyticsInput
from schemas.common_schema import ColumnType, TaskType

_MAX_FOLDS = 5
_P_VALUE_THRESHOLD = 0.01
_MIN_EFFECT_SIZE = 0.2
_RARE_CATEGORY_FRACTION = 0.02


def _categorical_test(
    feature: pd.Series,
    is_validation_fold: np.ndarray,
) -> tuple[float, float] | None:
    """Return chi-square p-value and Cramer's V for a categorical feature."""
    values = feature.astype("object")
    category_counts = values.value_counts(dropna=False)
    rare_categories = category_counts[
        category_counts < len(values) * _RARE_CATEGORY_FRACTION
    ].index
    if len(rare_categories):
        values = values.mask(values.isin(rare_categories), "__rare__")

    codes, categories = pd.factorize(
        values,
        sort=False,
        use_na_sentinel=False,
    )
    if len(categories) < 2:
        return None

    contingency = np.zeros((len(categories), 2), dtype=np.float64)
    np.add.at(contingency, (codes, is_validation_fold.astype(np.int64)), 1)
    if np.any(contingency.sum(axis=0) == 0):
        return None

    chi_squared, p_value, _, _ = chi2_contingency(contingency, correction=False)
    sample_count = float(contingency.sum())
    denominator = sample_count * min(len(categories) - 1, 1)
    if denominator <= 0:
        return None
    effect_size = float(np.sqrt(chi_squared / denominator))
    return float(p_value), float(np.clip(effect_size, 0.0, 1.0))


def _numeric_test(
    feature: pd.Series,
    is_validation_fold: np.ndarray,
) -> tuple[float, float] | None:
    """Return the two-sample KS p-value and statistic for a numeric feature."""
    numeric = pd.to_numeric(feature, errors="coerce").replace(
        [np.inf, -np.inf],
        np.nan,
    )
    values = numeric.to_numpy(
        dtype=np.float64,
        na_value=np.nan,
        copy=True,
    )
    validation_values = values[is_validation_fold]
    reference_values = values[~is_validation_fold]
    validation_values = validation_values[np.isfinite(validation_values)]
    reference_values = reference_values[np.isfinite(reference_values)]
    if validation_values.size == 0 or reference_values.size == 0:
        return None

    result = ks_2samp(validation_values, reference_values)
    return float(result.pvalue), float(result.statistic)


def run(
    df: pd.DataFrame,
    feature_cols: list[str],
    input: DatasetAnalyticsInput,
) -> list[AnomalyEvidence]:
    """Detect per-feature shifts between shuffled folds and their remainders."""
    usable_columns = [
        column
        for column in feature_cols
        if column in df.columns and int(df[column].nunique(dropna=True)) > 1
    ]
    if not usable_columns:
        raise ModuleSkipped("Distribution shift requires a variable feature column.")
    numeric_columns = {
        column: infer_column_type(df[column]) == ColumnType.NUMERIC
        for column in usable_columns
    }

    row_count = len(df.index)
    if row_count < _MAX_FOLDS:
        raise ModuleSkipped("Distribution shift requires at least five rows.")

    positions = np.arange(row_count, dtype=np.int64)
    if input.task_type in {
        TaskType.BINARY_CLASSIFICATION,
        TaskType.MULTICLASS_CLASSIFICATION,
    }:
        target = df[input.target_column]
        if target.isna().any():
            raise ModuleSkipped(
                "Stratified distribution shift cannot use missing target labels."
            )
        target_codes, _ = pd.factorize(target, sort=False, use_na_sentinel=False)
        _, class_counts = np.unique(target_codes, return_counts=True)
        smallest_class = int(class_counts.min()) if class_counts.size else 0
        if smallest_class < _MAX_FOLDS:
            raise ModuleSkipped(
                "Stratified distribution shift requires at least five rows per class."
            )
        splitter = StratifiedKFold(
            n_splits=_MAX_FOLDS,
            shuffle=True,
            random_state=input.random_seed,
        )
        folds = splitter.split(np.zeros(row_count), target_codes)
    else:
        splitter = KFold(
            n_splits=_MAX_FOLDS,
            shuffle=True,
            random_state=input.random_seed,
        )
        folds = splitter.split(positions)

    n_tests = len(usable_columns) * _MAX_FOLDS
    p_value_threshold = _P_VALUE_THRESHOLD / n_tests
    best_effect_by_column: dict[str, float] = {}
    significant_columns: set[str] = set()
    for _, validation_positions in folds:
        is_validation_fold = np.zeros(row_count, dtype=bool)
        is_validation_fold[validation_positions] = True
        for column in usable_columns:
            series = df[column]
            numeric = numeric_columns[column]
            result = (
                _numeric_test(series, is_validation_fold)
                if numeric
                else _categorical_test(series, is_validation_fold)
            )
            if result is None:
                continue
            p_value, effect_size = result
            key = str(column)
            best_effect_by_column[key] = max(
                effect_size,
                best_effect_by_column.get(key, 0.0),
            )
            if (
                p_value < p_value_threshold
                and effect_size >= _MIN_EFFECT_SIZE
            ):
                significant_columns.add(key)

    # Distribution shifts in shuffled data are a weak signal even after correction.
    evidence: list[AnomalyEvidence] = []
    for column, effect_size in best_effect_by_column.items():
        if column not in significant_columns:
            continue
        evidence.append(
            AnomalyEvidence(
                evidence_id=f"distribution_shift-{len(evidence) + 1:03d}",
                column_name=column,
                detector_name="distribution_shift",
                flagged_count=0,
                anomaly_score=float(effect_size),
                sample_indices=[],
            )
        )
    return evidence

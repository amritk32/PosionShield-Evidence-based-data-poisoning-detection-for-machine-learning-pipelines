"""Dataset profiling and feature analytics."""

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from data_profiling_and_analytics.type_inference import infer_column_type
from schemas.analytics_schema import (
    ColumnAnalytics,
    DatasetAnalyticsInput,
    DatasetProfile,
    NumericStats,
)
from schemas.common_schema import ColumnType, TaskType

HIGH_CARDINALITY_MIN_DISTINCT = 20
HIGH_CARDINALITY_RATIO = 0.5

_CLASSIFICATION_TASKS = {
    TaskType.BINARY_CLASSIFICATION,
    TaskType.MULTICLASS_CLASSIFICATION,
}


# Numeric Columns
def _numeric_array(series: pd.Series) -> np.ndarray:
    """Convert values to floats, representing non-numeric and missing values as NaN."""
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.to_numpy(dtype=np.float64, na_value=np.nan)


def _finite_numeric_values(series: pd.Series) -> np.ndarray:
    """Return finite numeric values from a Series."""
    values = _numeric_array(series)
    return values[np.isfinite(values)]


def _numeric_summary(
    series: pd.Series,
    row_count: int,
) -> tuple[NumericStats | None, float | None, int, float]:
    """Compute numeric statistics, skewness, and IQR outlier metrics."""
    values = _finite_numeric_values(series)
    if values.size == 0:
        return None, None, 0, 0.0

    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    lower_bound = q1 - 1.5 * (q3 - q1)
    upper_bound = q3 + 1.5 * (q3 - q1)
    outlier_count = int(
        np.count_nonzero((values < lower_bound) | (values > upper_bound))
    )
    outlier_percentage = float(outlier_count / row_count * 100) if row_count else 0.0

    standard_deviation = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    stats = NumericStats(
        mean=float(np.mean(values)),
        std=standard_deviation,
        min=float(np.min(values)),
        q1=float(q1),
        median=float(median),
        q3=float(q3),
        max=float(np.max(values)),
    )
    skewness: float | None = None
    if values.size >= 3 and np.ptp(values) > 0:
        computed_skewness = float(pd.Series(values).skew())
        if np.isfinite(computed_skewness):
            skewness = computed_skewness

    return stats, skewness, outlier_count, outlier_percentage


# Categorical Columns
def _string_counts(series: pd.Series, limit: int | None = None) -> dict[str, int]:
    """Count string representations of non-null values."""
    counts = series.dropna().map(str).value_counts(sort=True)
    if limit is not None:
        counts = counts.head(limit)
    return {str(value): int(count) for value, count in counts.items()}


def _eta(response: pd.Series, groups: pd.Series) -> float | None:
    """Compute eta for a numeric response and categorical groups."""
    numeric_values = _numeric_array(response)
    group_codes, _ = pd.factorize(groups, sort=False)
    valid = np.isfinite(numeric_values) & (group_codes >= 0)
    numeric_values = numeric_values[valid]
    group_codes = group_codes[valid]
    if numeric_values.size < 2 or np.unique(group_codes).size < 2:
        return None

    total_sum_squares = float(np.sum((numeric_values - np.mean(numeric_values)) ** 2))
    if total_sum_squares == 0:
        return None

    between_group_sum_squares = 0.0
    for group_code in np.unique(group_codes):
        group_values = numeric_values[group_codes == group_code]
        between_group_sum_squares += (
            len(group_values)
            * (float(np.mean(group_values)) - float(np.mean(numeric_values))) ** 2
        )
    eta_squared = between_group_sum_squares / total_sum_squares
    return float(np.sqrt(np.clip(eta_squared, 0.0, 1.0)))


def _cramers_v(feature: pd.Series, target: pd.Series) -> float | None:
    """Compute Cramer's V for two categorical Series."""
    valid = feature.notna() & target.notna()
    feature_codes, feature_categories = pd.factorize(feature[valid], sort=False)
    target_codes, target_categories = pd.factorize(target[valid], sort=False)
    observation_count = len(feature_codes)
    row_cardinality = len(feature_categories)
    column_cardinality = len(target_categories)
    if observation_count == 0 or row_cardinality < 2 or column_cardinality < 2:
        return None

    contingency = np.zeros((row_cardinality, column_cardinality), dtype=np.float64)
    np.add.at(contingency, (feature_codes, target_codes), 1)
    expected = (
        np.outer(contingency.sum(axis=1), contingency.sum(axis=0)) / observation_count
    )
    nonzero_expected = expected > 0
    chi_squared = float(
        np.sum(
            (contingency[nonzero_expected] - expected[nonzero_expected]) ** 2
            / expected[nonzero_expected]
        )
    )
    denominator = observation_count * min(row_cardinality - 1, column_cardinality - 1)
    if denominator <= 0:
        return None
    return float(np.clip(np.sqrt(chi_squared / denominator), 0.0, 1.0))


def _spearman_association(feature: pd.Series, target: pd.Series) -> float | None:
    """Compute absolute Spearman correlation for two numeric Series."""
    feature_values = _numeric_array(feature)
    target_values = _numeric_array(target)
    valid = np.isfinite(feature_values) & np.isfinite(target_values)
    if np.count_nonzero(valid) < 2:
        return None

    correlation = float(
        pd.Series(feature_values[valid]).corr(
            pd.Series(target_values[valid]),
            method="spearman",
        )
    )
    if not np.isfinite(correlation):
        return None
    return float(abs(correlation))


def _target_association(
    feature: pd.Series,
    target: pd.Series,
    column_type: ColumnType,
    task_type: TaskType,
) -> float | None:
    """Compute the task-appropriate association between a feature and target."""
    # Classification uses eta for numeric features and Cramer's V for categorical
    # ones; regression uses absolute Spearman correlation for numeric features
    # and eta for categorical features.
    if task_type in _CLASSIFICATION_TASKS:
        if column_type == ColumnType.NUMERIC:
            return _eta(feature, target)
        return _cramers_v(feature, target)
    if column_type == ColumnType.NUMERIC:
        return _spearman_association(feature, target)
    return _eta(target, feature)


def profile_dataset(
    df: pd.DataFrame,
    input: DatasetAnalyticsInput,
) -> tuple[list[ColumnAnalytics], DatasetProfile]:
    """Profile every column and summarize dataset-level characteristics."""
    row_count = int(df.shape[0])
    column_count = int(df.shape[1])
    target = df[input.target_column] if input.target_column in df.columns else None
    column_types: dict[str, ColumnType] = {}
    cardinalities: dict[str, int] = {}
    excluded_columns: list[str] = []
    constant_columns: list[str] = []
    high_cardinality_columns: list[str] = []
    columns_with_missing: list[str] = []
    columns_with_outliers: list[str] = []
    highly_skewed_columns: list[str] = []
    numeric_columns: list[str] = []
    categorical_columns: list[str] = []
    column_analytics: list[ColumnAnalytics] = []

    for column in df.columns:
        column_name = str(column)
        series = df[column]
        column_type = infer_column_type(series)
        cardinality = int(series.nunique(dropna=True))
        missing_count = int(series.isna().sum())
        missing_percentage = (
            float(missing_count / row_count * 100) if row_count else 0.0
        )
        is_all_missing = cardinality == 0
        is_constant = cardinality == 1
        is_high_cardinality = (
            column_type == ColumnType.ID_LIKE
            or (
                column_type == ColumnType.TEXT
                and row_count > 0
                and cardinality > HIGH_CARDINALITY_RATIO * row_count
            )
            or (
                column_type == ColumnType.CATEGORICAL
                and cardinality > HIGH_CARDINALITY_MIN_DISTINCT
                and row_count > 0
                and cardinality > HIGH_CARDINALITY_RATIO * row_count
            )
        )
        is_excluded = (
            column_type in {ColumnType.ID_LIKE, ColumnType.TEXT, ColumnType.DATETIME}
            or is_constant
            or is_all_missing
            or is_high_cardinality
        )

        column_types[column_name] = column_type
        cardinalities[column_name] = cardinality
        if is_excluded:
            excluded_columns.append(column_name)
        if is_constant:
            constant_columns.append(column_name)
        if is_high_cardinality:
            high_cardinality_columns.append(column_name)
        if missing_count > 0:
            columns_with_missing.append(column_name)
        if column_type == ColumnType.NUMERIC:
            numeric_columns.append(column_name)
        elif column_type in {ColumnType.CATEGORICAL, ColumnType.BINARY}:
            categorical_columns.append(column_name)

        numeric_stats: NumericStats | None = None
        skewness: float | None = None
        outlier_count = 0
        outlier_percentage = 0.0
        top_values: dict[str, int] = {}
        if column_type == ColumnType.NUMERIC:
            (
                numeric_stats,
                skewness,
                outlier_count,
                outlier_percentage,
            ) = _numeric_summary(series, row_count)
            if outlier_count > 0:
                columns_with_outliers.append(column_name)
            if skewness is not None and abs(skewness) > 1:
                highly_skewed_columns.append(column_name)
        elif column_type in {ColumnType.CATEGORICAL, ColumnType.BINARY}:
            top_values = _string_counts(series, limit=10)

        association: float | None = None
        if target is not None and column != input.target_column and not is_excluded:
            association = _target_association(
                series,
                target,
                column_type,
                input.task_type,
            )

        column_analytics.append(
            ColumnAnalytics(
                column_name=column_name,
                column_type=column_type,
                missing_percentage=missing_percentage,
                cardinality=cardinality,
                skewness=skewness,
                outlier_count=outlier_count,
                outlier_percentage=outlier_percentage,
                numeric_stats=numeric_stats,
                top_values=top_values,
                target_association=association,
            )
        )

    overall_missing_percentage = (
        float(df.isna().to_numpy().sum() / (row_count * column_count) * 100)
        if row_count and column_count
        else 0.0
    )
    try:
        duplicate_row_count = int(df.duplicated().sum())
    except TypeError:
        duplicate_row_count = 0

    class_distribution: dict[str, int] | None = None
    class_imbalance_ratio: float | None = None
    if input.task_type in _CLASSIFICATION_TASKS and target is not None:
        class_distribution = _string_counts(target)
        if len(class_distribution) >= 2:
            counts = list(class_distribution.values())
            minority_count = min(counts)
            if minority_count > 0:
                class_imbalance_ratio = float(max(counts) / minority_count)

    profile = DatasetProfile(
        row_count=row_count,
        column_count=column_count,
        duplicate_row_count=duplicate_row_count,
        overall_missing_percentage=overall_missing_percentage,
        target_column=input.target_column,
        task_type=input.task_type,
        class_distribution=class_distribution,
        class_imbalance_ratio=class_imbalance_ratio,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        excluded_columns=excluded_columns,
        columns_with_missing=columns_with_missing,
        columns_with_outliers=columns_with_outliers,
        highly_skewed_columns=highly_skewed_columns,
        constant_columns=constant_columns,
        high_cardinality_columns=high_cardinality_columns,
    )
    return column_analytics, profile


def get_feature_columns(df: pd.DataFrame, profile: DatasetProfile) -> list[str]:
    """Return all feature columns except target and explicitly excluded columns."""
    excluded = set(profile.excluded_columns)
    return [
        str(column)
        for column in df.columns
        if str(column) != profile.target_column and str(column) not in excluded
    ]


def compute_correlation_matrix(
    df: pd.DataFrame,
    numeric_cols: list[str],
) -> dict[str, dict[str, float]]:
    """Compute Spearman correlations for numeric features and a numeric target.

    Include the target name in numeric_cols when it is numeric.
    """
    columns = [
        column
        for column in numeric_cols
        if column in df.columns and is_numeric_dtype(df[column].dtype)
    ]
    if not columns:
        return {}

    correlation = df[columns].corr(method="spearman").fillna(0.0)
    return {
        str(column): {
            str(other_column): float(correlation.loc[column, other_column])
            for other_column in columns
        }
        for column in columns
    }

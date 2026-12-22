"""Statistical analysis for feature-level preprocessing recommendations."""

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_numeric_dtype

from data_profiling_and_analytics.type_inference import infer_column_type
from schemas.analytics_schema import DatasetAnalyticsOutput
from schemas.common_schema import ColumnType
from schemas.investigation_schema import StructuredInvestigationResults
from schemas.preprocessing_schema import (
    PreprocessingColumnAnalysis,
    PreprocessingThresholds,
)

CATEGORICAL_FREQUENCY_LIMIT = 20
IDENTIFIER_MIN_DISTINCT = 20
IQR_OUTLIER_MULTIPLIER = 1.5
IDENTIFIER_UNIQUE_RATIO = 0.95


def _numeric_values(series: pd.Series) -> tuple[np.ndarray, int]:
    numeric = pd.to_numeric(series, errors="coerce").replace(
        [np.inf, -np.inf],
        np.nan,
    )
    values = numeric.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    missing_count = int(np.count_nonzero(~np.isfinite(values)))
    return values[np.isfinite(values)], missing_count


def _column_correlation(
    correlation_data: Mapping[str, Mapping[str, float]],
    column: str,
) -> dict[str, float]:
    correlations: dict[str, float] = {}
    for other, value in correlation_data.get(column, {}).items():
        if other == column:
            continue
        try:
            correlation = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(correlation):
            correlations[str(other)] = correlation
    return correlations


def _is_suspicious_column(
    column: str,
    analytics: DatasetAnalyticsOutput,
    investigation: StructuredInvestigationResults,
) -> bool:
    if any(
        item.column_name == column and item.flagged_count > 0
        for item in analytics.anomaly_evidence
    ):
        return True
    if any(
        item.flagged_count > 0
        and column in item.column_name.split("|")
        for item in analytics.integrity_evidence
    ):
        return True
    for finding in [*investigation.agent_1_findings, *investigation.agent_2_findings]:
        if column in finding.affected_columns:
            return True
    return False


def analyze_feature_columns(
    df: pd.DataFrame,
    feature_columns: list[str],
    thresholds: PreprocessingThresholds,
    correlation_data: Mapping[str, Mapping[str, float]],
    analytics: DatasetAnalyticsOutput,
    investigation: StructuredInvestigationResults,
) -> list[PreprocessingColumnAnalysis]:
    """Compute validated numerical/categorical statistics for each feature."""
    row_count = len(df.index)
    analyses: list[PreprocessingColumnAnalysis] = []
    for column in feature_columns:
        if column not in df.columns:
            raise ValueError(f"Feature column {column!r} is missing from the dataset.")

        series = df[column]
        column_type = infer_column_type(series)
        is_numeric = (
            is_numeric_dtype(series.dtype)
            and column_type != ColumnType.DATETIME
        )
        if is_numeric:
            values, missing_count = _numeric_values(series)
            cardinality = int(np.unique(values).size)
            unique_ratio = cardinality / row_count if row_count else 0.0
            q1 = median = q3 = None
            mean = standard_deviation = minimum = maximum = skewness = None
            iqr = None
            zero_percentage = negative_percentage = None
            outlier_count = 0
            if values.size:
                q1, median, q3 = (
                    float(value) for value in np.quantile(values, [0.25, 0.5, 0.75])
                )
                mean = float(np.mean(values))
                standard_deviation = (
                    float(np.std(values, ddof=1)) if values.size > 1 else 0.0
                )
                minimum = float(np.min(values))
                maximum = float(np.max(values))
                iqr = q3 - q1
                if values.size >= 3 and np.ptp(values) > 0:
                    candidate_skewness = float(pd.Series(values).skew())
                    if math.isfinite(candidate_skewness):
                        skewness = candidate_skewness
                zero_percentage = float(np.count_nonzero(values == 0) / values.size * 100)
                negative_percentage = float(
                    np.count_nonzero(values < 0) / values.size * 100
                )
                if iqr > 0:
                    lower_bound = q1 - IQR_OUTLIER_MULTIPLIER * iqr
                    upper_bound = q3 + IQR_OUTLIER_MULTIPLIER * iqr
                    outlier_count = int(
                        np.count_nonzero((values < lower_bound) | (values > upper_bound))
                    )

            outlier_percentage = (
                float(outlier_count / row_count * 100) if row_count else 0.0
            )
            unique_count = int(series.nunique(dropna=True))
            constant = unique_count == 1
            dominant_fraction = (
                float(pd.Series(values).value_counts(normalize=True).iloc[0])
                if values.size
                else 0.0
            )
            near_constant = bool(
                not constant
                and values.size > 0
                and dominant_fraction >= thresholds.near_constant_dominant_fraction
            )
            potential_identifier = bool(
                column_type == ColumnType.ID_LIKE
                or (
                    cardinality > IDENTIFIER_MIN_DISTINCT
                    and unique_ratio >= IDENTIFIER_UNIQUE_RATIO
                    and (
                        not is_float_dtype(series.dtype)
                        or series.is_monotonic_increasing
                        or series.is_monotonic_decreasing
                    )
                )
            )
            transformation_eligibility = {
                "log1p": bool(
                    values.size >= thresholds.transform_min_rows
                    and cardinality > 1
                    and minimum is not None
                    and minimum > -1
                ),
                "yeo_johnson": bool(
                    values.size >= thresholds.transform_min_rows and cardinality > 1
                ),
                "box_cox": bool(
                    values.size >= thresholds.transform_min_rows
                    and cardinality > 1
                    and minimum is not None
                    and minimum > 0
                ),
                "quantile": bool(
                    values.size >= thresholds.quantile_transform_min_rows
                    and cardinality >= 10
                ),
            }
            category_frequencies: dict[str, int] = {}
            most_frequent_category = None
            rare_category_count = 0
            rare_category_value_count = 0
        else:
            category_values = series.dropna().map(str)
            counts = category_values.value_counts(sort=False).sort_index()
            counts = counts.sort_values(ascending=False, kind="stable")
            cardinality = int(counts.size)
            unique_ratio = cardinality / row_count if row_count else 0.0
            missing_count = int(series.isna().sum())
            category_frequencies = {
                str(value): int(count)
                for value, count in counts.head(CATEGORICAL_FREQUENCY_LIMIT).items()
            }
            most_frequent_category = str(counts.index[0]) if not counts.empty else None
            rare_threshold = max(
                thresholds.rare_category_min_count,
                int(math.ceil(len(category_values) * thresholds.rare_category_fraction)),
            )
            rare_counts = counts[counts < rare_threshold]
            rare_category_count = int(rare_counts.size)
            rare_category_value_count = int(rare_counts.sum())
            constant = cardinality == 1
            dominant_fraction = (
                float(counts.iloc[0] / counts.sum()) if not counts.empty else 0.0
            )
            near_constant = bool(
                not constant
                and cardinality > 0
                and dominant_fraction >= thresholds.near_constant_dominant_fraction
            )
            potential_identifier = bool(
                column_type == ColumnType.ID_LIKE
                or (
                    cardinality > IDENTIFIER_MIN_DISTINCT
                    and unique_ratio >= IDENTIFIER_UNIQUE_RATIO
                )
                or (
                    cardinality > thresholds.one_hot_max_categories
                    and unique_ratio > thresholds.high_cardinality_ratio
                )
            )
            mean = median = standard_deviation = minimum = maximum = None
            q1 = q3 = iqr = skewness = None
            zero_percentage = negative_percentage = None
            outlier_count = 0
            outlier_percentage = 0.0
            transformation_eligibility = {}

        redundant_with = sorted(
            other
            for other, correlation in _column_correlation(correlation_data, column).items()
            if abs(correlation) >= thresholds.redundant_correlation_threshold
            and other in feature_columns
        )
        requires_human_review = bool(
            potential_identifier
            or constant
            or near_constant
            or column_type == ColumnType.DATETIME
            or redundant_with
            or _is_suspicious_column(column, analytics, investigation)
        )
        analyses.append(
            PreprocessingColumnAnalysis(
                column_name=column,
                column_type=column_type,
                numeric_storage=is_numeric,
                row_count=row_count,
                missing_count=missing_count,
                missing_percentage=(
                    float(missing_count / row_count * 100) if row_count else 0.0
                ),
                cardinality=cardinality,
                unique_value_ratio=float(unique_ratio),
                mean=mean,
                median=median,
                standard_deviation=standard_deviation,
                minimum=minimum,
                maximum=maximum,
                q1=q1,
                q3=q3,
                iqr=iqr,
                skewness=skewness,
                zero_percentage=zero_percentage,
                negative_percentage=negative_percentage,
                outlier_count=outlier_count,
                outlier_percentage=outlier_percentage,
                most_frequent_category=most_frequent_category,
                category_frequencies=category_frequencies,
                rare_category_count=rare_category_count,
                rare_category_value_count=rare_category_value_count,
                potential_identifier=potential_identifier,
                constant=constant,
                near_constant=near_constant,
                potentially_redundant_with=redundant_with,
                transformation_eligibility=transformation_eligibility,
                requires_human_review=requires_human_review,
            )
        )
    return analyses

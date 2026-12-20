"""Tests for profiling and analytics helpers."""

import math

import pandas as pd
import pytest

from data_profiling_and_analytics.profiler import (
    compute_correlation_matrix,
    get_feature_columns,
    profile_dataset,
)
from data_profiling_and_analytics.type_inference import infer_column_type
from schemas.analytics_schema import DatasetAnalyticsInput
from schemas.common_schema import ColumnType, TaskType


def test_infer_column_type_handles_requested_column_kinds():
    assert infer_column_type(pd.Series([True, False])) == ColumnType.BINARY
    assert infer_column_type(pd.Series(range(20))) == ColumnType.ID_LIKE
    assert infer_column_type(
        pd.Series(["2024-01-01", "2024-01-02"])
    ) == ColumnType.DATETIME
    assert infer_column_type(
        pd.Series(
            [f"long-text-value-{index}-" + "x" * 40 for index in range(4)],
            dtype=object,
        )
    ) == ColumnType.TEXT
    assert infer_column_type(pd.Series([0.1, 0.2, 0.3])) == ColumnType.NUMERIC
    assert infer_column_type(pd.Series([1, 1, 2, 2, 3, 3])) == ColumnType.NUMERIC
    assert infer_column_type(pd.Series([None, None])) == ColumnType.CATEGORICAL


def test_regression_profile_computes_metrics_and_exclusions():
    dataframe = pd.DataFrame(
        {
            "feature": [1.1] * 10 + [100.2, 101.3],
            "segment": ["a"] * 6 + ["b"] * 6,
            "target": list(range(12)),
            "record_id": list(range(12)),
            "constant": [1] * 12,
            "constant_numeric": [0.5] * 12,
            "all_missing": [None] * 12,
            "date": [f"2024-01-{day:02d}" for day in range(1, 13)],
        }
    )
    request = DatasetAnalyticsInput(
        dataset_id="dataset",
        target_column="target",
        task_type=TaskType.REGRESSION,
    )

    analytics, profile = profile_dataset(dataframe, request)
    by_name = {column.column_name: column for column in analytics}

    assert profile.row_count == 12
    assert profile.column_count == 8
    assert profile.duplicate_row_count == 0
    assert by_name["feature"].outlier_count == 2
    assert by_name["feature"].numeric_stats is not None
    assert by_name["feature"].target_association is not None
    assert 0.0 <= by_name["feature"].target_association <= 1.0
    assert by_name["constant_numeric"].column_type == ColumnType.NUMERIC
    assert by_name["segment"].target_association == pytest.approx(
        math.sqrt(0.7552447552447552)
    )
    assert by_name["segment"].top_values == {"a": 6, "b": 6}
    assert by_name["target"].target_association is None
    assert profile.class_distribution is None
    assert profile.overall_missing_percentage == 12.5
    assert "all_missing" in profile.columns_with_missing
    assert {"record_id", "constant", "constant_numeric", "all_missing", "date"} <= set(
        profile.excluded_columns
    )
    assert "constant" in profile.constant_columns
    assert "record_id" in profile.high_cardinality_columns
    assert get_feature_columns(dataframe, profile) == ["feature", "segment"]

    correlations = compute_correlation_matrix(
        dataframe,
        profile.numeric_columns + ["target"],
    )
    assert "target" in correlations
    assert correlations["constant_numeric"]["constant_numeric"] == 0.0


def test_classification_profile_uses_eta_and_cramers_v():
    labels = [0] * 6 + [1] * 6
    dataframe = pd.DataFrame(
        {
            "numeric_feature": [
                0.1, 0.2, 0.3, 0.4, 0.5, 0.6,
                10.1, 10.2, 10.3, 10.4, 10.5, 10.6,
            ],
            "category_feature": ["low"] * 6 + ["high"] * 6,
            "label": labels,
        }
    )
    request = DatasetAnalyticsInput(
        dataset_id="dataset",
        target_column="label",
        task_type=TaskType.BINARY_CLASSIFICATION,
    )

    analytics, profile = profile_dataset(dataframe, request)
    by_name = {column.column_name: column for column in analytics}

    assert by_name["numeric_feature"].target_association > 0.99
    assert by_name["category_feature"].target_association == 1.0
    assert profile.class_distribution == {"0": 6, "1": 6}
    assert profile.class_imbalance_ratio == 1.0


def test_classification_numeric_association_reports_eta_not_eta_squared():
    dataframe = pd.DataFrame(
        {
            "feature": [0, 0, 1, 3],
            "label": ["a", "a", "b", "b"],
        }
    )
    request = DatasetAnalyticsInput(
        dataset_id="dataset",
        target_column="label",
        task_type=TaskType.BINARY_CLASSIFICATION,
    )

    analytics, _ = profile_dataset(dataframe, request)
    association = next(
        column.target_association
        for column in analytics
        if column.column_name == "feature"
    )

    assert association == pytest.approx(math.sqrt(2 / 3))


def test_high_cardinality_categoricals_are_excluded_but_numeric_columns_are_not():
    row_count = 1000
    dataframe = pd.DataFrame(
        {
            "many_categories": [
                f"category-{index % 800}" for index in range(row_count)
            ],
            "dense_numeric": [float(index % 800) for index in range(row_count)],
            "label": [index % 2 for index in range(row_count)],
        }
    )
    request = DatasetAnalyticsInput(
        dataset_id="dataset",
        target_column="label",
        task_type=TaskType.BINARY_CLASSIFICATION,
    )

    analytics, profile = profile_dataset(dataframe, request)
    by_name = {column.column_name: column for column in analytics}
    features = get_feature_columns(dataframe, profile)

    assert "many_categories" in profile.excluded_columns
    assert "many_categories" in profile.high_cardinality_columns
    assert by_name["many_categories"].target_association is None
    assert "many_categories" not in features
    assert "dense_numeric" in profile.numeric_columns
    assert "dense_numeric" not in profile.excluded_columns
    assert "dense_numeric" not in profile.high_cardinality_columns

    medium_cardinality_data = pd.DataFrame(
        {
            "category": [f"group-{index % 15}" for index in range(100)],
            "label": [index % 2 for index in range(100)],
        }
    )
    _, medium_profile = profile_dataset(medium_cardinality_data, request)

    assert "category" not in medium_profile.excluded_columns
    assert "category" not in medium_profile.high_cardinality_columns
    assert "category" in get_feature_columns(medium_cardinality_data, medium_profile)


def test_numeric_rating_is_profiled_but_not_marked_high_cardinality():
    ratings = [value for _ in range(4) for value in range(1, 11)]
    ratings[0] = 100
    dataframe = pd.DataFrame(
        {
            "rating": ratings,
            "dense_numeric": [float(value % 30) for value in range(40)],
            "category": ["a", "b"] * 20,
            "label": [0, 1] * 20,
        }
    )
    request = DatasetAnalyticsInput(
        dataset_id="dataset",
        target_column="label",
        task_type=TaskType.BINARY_CLASSIFICATION,
    )

    analytics, profile = profile_dataset(dataframe, request)
    rating = next(column for column in analytics if column.column_name == "rating")

    assert rating.column_type == ColumnType.NUMERIC
    assert rating.numeric_stats is not None
    assert rating.outlier_count > 0
    assert rating.skewness is not None
    assert rating.target_association is not None
    assert "rating" in profile.numeric_columns
    assert "rating" not in profile.high_cardinality_columns
    assert "dense_numeric" in profile.numeric_columns
    assert "dense_numeric" not in profile.high_cardinality_columns


def test_profile_handles_mixed_values_and_small_class_samples():
    dataframe = pd.DataFrame(
        {
            "mixed": [1, "one", 2, "two"],
            "category": ["a", "a", "b", "b"],
            "constant": [7, 7, 7, 7],
            "empty": [None, None, None, None],
            "label": [0, 1, 1, 1],
        }
    )
    request = DatasetAnalyticsInput(
        dataset_id="dataset",
        target_column="label",
        task_type=TaskType.BINARY_CLASSIFICATION,
    )

    analytics, profile = profile_dataset(dataframe, request)
    by_name = {column.column_name: column for column in analytics}

    assert profile.class_distribution == {"1": 3, "0": 1}
    assert profile.class_imbalance_ratio == 3.0
    assert by_name["category"].target_association is not None
    assert 0.0 <= by_name["category"].target_association <= 1.0
    assert {"constant", "empty"} <= set(profile.excluded_columns)

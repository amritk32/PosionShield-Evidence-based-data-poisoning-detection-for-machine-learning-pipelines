"""Synthetic-data checks for the profiling and analytics pipeline."""

import hashlib
import importlib.util
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

import common.paths as storage_paths
from common.json_io import save_json
from data_profiling_and_analytics.detectors import isolation_forest, iqr
from data_profiling_and_analytics.integrity.label_consistency import run as run_label_consistency
from data_profiling_and_analytics.profiler import (
    get_feature_columns,
    profile_dataset,
)
from data_profiling_and_analytics.runner import run_analytics
from schemas.analytics_schema import DatasetAnalyticsInput
from schemas.common_schema import ModuleStatus, TaskType
from schemas.ingestion_schema import DatasetInfo

_CLASSIFICATION_SAMPLE_COUNT = 500
_LABEL_FLIP_FRACTION = 0.05


def _store_dataset(dataset_id: str, dataframe: pd.DataFrame) -> None:
    """Write a test dataset and its metadata to isolated storage."""
    dataset_path = storage_paths.dataset_dir(dataset_id)
    dataset_path.mkdir(parents=True)
    source_path = storage_paths.source_path(dataset_id)
    dataframe.to_csv(source_path, index=False)
    content = source_path.read_bytes()
    metadata = DatasetInfo(
        dataset_id=dataset_id,
        dataset_name="Synthetic dataset",
        file_name="synthetic.csv",
        row_count=len(dataframe),
        column_count=len(dataframe.columns),
        column_names=[str(column) for column in dataframe.columns],
        checksum=hashlib.sha256(content).hexdigest(),
        uploaded_at=datetime.now(timezone.utc),
    )
    save_json(storage_paths.info_path(dataset_id), metadata.model_dump(mode="json"))


def test_synthetic_profile_metrics_and_exclusions(synthetic_classification_dataset):
    dataframe, request, _, extreme_indices = synthetic_classification_dataset

    analytics, profile = profile_dataset(dataframe, request)
    by_name = {column.column_name: column for column in analytics}
    expected_counts = dataframe["label"].value_counts()

    assert by_name["signal"].skewness is not None
    assert by_name["signal"].skewness > 1
    assert by_name["signal"].outlier_count == len(extreme_indices)
    assert profile.class_imbalance_ratio == max(expected_counts) / min(expected_counts)
    assert {"record_id", "constant"} <= set(profile.excluded_columns)


def test_synthetic_iqr_and_isolation_forest_flag_outliers(synthetic_classification_dataset):
    dataframe, request, _, extreme_indices = synthetic_classification_dataset
    _, profile = profile_dataset(dataframe, request)
    features = get_feature_columns(dataframe, profile)

    iqr_evidence = iqr.run(dataframe, features, request)
    forest_first = isolation_forest.run(dataframe, features, request)
    forest_second = isolation_forest.run(dataframe, features, request)
    signal_evidence = next(item for item in iqr_evidence if item.column_name == "signal")
    forest_indices = {
        position
        for item in forest_first
        for position in item.sample_indices
    }

    assert set(extreme_indices) <= set(signal_evidence.sample_indices)
    assert forest_first == forest_second
    assert set(extreme_indices) <= forest_indices


def test_synthetic_label_consistency_flags_flipped_labels(synthetic_classification_dataset):
    dataframe, request, flipped_indices, _ = synthetic_classification_dataset
    column_analytics, profile = profile_dataset(dataframe, request)
    evidence = run_label_consistency(
        dataframe,
        get_feature_columns(dataframe, profile),
        profile,
        column_analytics,
        {},
        request,
    )
    flagged_positions = {
        position
        for item in evidence
        for position in item.sample_indices
    }

    assert len(set(flipped_indices) & flagged_positions) >= len(flipped_indices) // 2


def test_regression_runner_skips_classification_only_checks(
    synthetic_classification_dataset,
    tmp_path,
    monkeypatch,
):
    dataframe, request, _, _ = synthetic_classification_dataset
    regression_dataframe = dataframe.copy(deep=True)
    regression_dataframe["regression_target"] = (
        regression_dataframe["signal"] * 0.25
        + regression_dataframe["supporting_signal"]
    )
    regression_request = request.model_copy(
        update={
            "target_column": "regression_target",
            "task_type": TaskType.REGRESSION,
        }
    )
    monkeypatch.setattr(storage_paths, "STORAGE_ROOT", tmp_path / "storage")
    _store_dataset(regression_request.dataset_id, regression_dataframe)

    output = run_analytics(regression_request)
    statuses = {status.module_name: status.status for status in output.module_status}

    assert statuses["label_consistency"] == ModuleStatus.SKIPPED
    assert statuses["confident_learning"] == ModuleStatus.SKIPPED
    assert statuses["duplicate_conflicts"] == ModuleStatus.SKIPPED


def test_classification_runner_handles_flipped_labels(
    tmp_path,
    monkeypatch,
):
    random_seed = 31
    features, original_labels = make_classification(
        n_samples=_CLASSIFICATION_SAMPLE_COUNT,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_clusters_per_class=1,
        class_sep=2.0,
        random_state=random_seed,
    )
    rng = np.random.default_rng(random_seed)
    flipped_indices = rng.choice(
        _CLASSIFICATION_SAMPLE_COUNT,
        size=int(_CLASSIFICATION_SAMPLE_COUNT * _LABEL_FLIP_FRACTION),
        replace=False,
    )
    labels = original_labels.copy()
    labels[flipped_indices] = 1 - labels[flipped_indices]
    dataframe = pd.DataFrame(
        {
            **{
                f"feature_{index}": features[:, index]
                for index in range(features.shape[1])
            },
            "category": np.where(original_labels == 0, "group-a", "group-b"),
            "label": labels,
        }
    )
    request = DatasetAnalyticsInput(
        dataset_id="classification-flipped-labels",
        target_column="label",
        task_type=TaskType.BINARY_CLASSIFICATION,
        random_seed=random_seed,
    )

    monkeypatch.setattr(storage_paths, "STORAGE_ROOT", tmp_path / "storage")
    _store_dataset(request.dataset_id, dataframe)
    output = run_analytics(request)
    statuses = {status.module_name: status.status for status in output.module_status}

    assert all(status != ModuleStatus.FAILED for status in statuses.values())
    assert statuses["label_consistency"] == ModuleStatus.SUCCESS
    assert statuses["duplicate_conflicts"] == ModuleStatus.SUCCESS
    assert statuses["confident_learning"] == (
        ModuleStatus.SUCCESS
        if importlib.util.find_spec("cleanlab") is not None
        else ModuleStatus.SKIPPED
    )
    flagged_positions = {
        position
        for item in output.integrity_evidence
        if item.check_name == "label_consistency"
        for position in item.sample_indices
    }
    assert set(flipped_indices) & flagged_positions

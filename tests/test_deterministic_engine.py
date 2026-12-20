"""Tests for deterministic detectors, integrity checks, and runner."""

import hashlib
import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

import common.paths as storage_paths
import data_profiling_and_analytics.detectors.lof as lof_module
import data_profiling_and_analytics.runner as analytics_runner
from common.exceptions import ModuleSkipped
from common.json_io import save_json
from data_profiling_and_analytics.detectors import (
    distribution_shift,
    iqr,
    isolation_forest,
    lof,
)
from data_profiling_and_analytics.integrity import (
    confident_learning,
    correlation_check,
    duplicate_conflicts,
    feature_target,
    label_consistency,
)
from data_profiling_and_analytics.model_matrix import build_model_matrix
from data_profiling_and_analytics.profiler import profile_dataset
from data_profiling_and_analytics.runner import (
    CHECKS,
    DETECTORS,
    calculate_anomaly_score,
    calculate_integrity_score,
    run_analytics,
    summarize_for_agents,
)
from schemas.analytics_schema import (
    AnomalyEvidence,
    DatasetAnalyticsInput,
    IntegrityEvidence,
    ModuleRunStatus,
)
from schemas.common_schema import ModuleStatus, TaskType
from schemas.ingestion_schema import DatasetInfo


@pytest.fixture
def classification_data():
    """Provide deterministic data with a clear isolated label inconsistency."""
    dataframe = pd.DataFrame(
        {
            "feature": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 10.0, 10.1],
            "category": ["a", "a", "a", "a", "b", "b", "b", "b"],
            "label": [0, 0, 0, 0, 0, 0, 0, 1],
        }
    )
    request = DatasetAnalyticsInput(
        dataset_id="dataset",
        target_column="label",
        task_type=TaskType.BINARY_CLASSIFICATION,
        random_seed=42,
    )
    column_analytics, profile = profile_dataset(dataframe, request)
    return dataframe, request, column_analytics, profile


def test_model_matrix_is_numeric_and_does_not_mutate_dataframe():
    dataframe = pd.DataFrame(
        {
            "numeric": [1.5, np.nan, 3.5, 5.5],
            "category": ["a", None, "b", "a"],
        }
    )
    original = dataframe.copy(deep=True)

    matrix = build_model_matrix(dataframe, ["numeric", "category"], seed=12)

    assert matrix.shape == (4, 2)
    assert np.isfinite(matrix).all()
    np.testing.assert_allclose(
        matrix[:, 0],
        [-np.sqrt(2), 0.0, 0.0, np.sqrt(2)],
    )
    assert matrix[:, 1].tolist() == [0.0, 1.0, 2.0, 0.0]
    pd.testing.assert_frame_equal(dataframe, original)
    with pytest.raises(ModuleSkipped):
        build_model_matrix(dataframe, [], seed=12)


def test_dataset_scores_count_distinct_successful_detectors():
    evidence = {
        "iqr": [
            AnomalyEvidence(
                evidence_id="iqr-001",
                column_name="x",
                detector_name="iqr",
                flagged_count=2,
                anomaly_score=1.0,
                sample_indices=[0, 1],
            )
        ],
        "isolation_forest": [
            AnomalyEvidence(
                evidence_id="isolation_forest-001",
                column_name="__multivariate__",
                detector_name="isolation_forest",
                flagged_count=2,
                anomaly_score=1.0,
                sample_indices=[1, 2],
            )
        ],
        "lof": [],
    }
    status = [
        ModuleRunStatus(module_name="iqr", status=ModuleStatus.SUCCESS),
        ModuleRunStatus(module_name="isolation_forest", status=ModuleStatus.SUCCESS),
        ModuleRunStatus(module_name="lof", status=ModuleStatus.SKIPPED),
    ]
    integrity = [
        IntegrityEvidence(
            evidence_id="feature_target-001",
            check_name="feature_target",
            column_name="x",
            metric_value=0.99,
            flagged_count=0,
            evidence_summary="Feature x was flagged at 0.99 association.",
            evidence_score=0.99,
        )
    ]

    assert calculate_anomaly_score(4, evidence, status) == 0.25
    assert calculate_anomaly_score(4, evidence, status[:1]) == 0.0
    assert calculate_integrity_score(integrity) == 0.99
    assert calculate_integrity_score([]) == 0.0


def test_iqr_flags_all_outlier_positions():
    dataframe = pd.DataFrame({"value": [float(value) for value in range(10)] + [100.0]})
    request = DatasetAnalyticsInput(
        dataset_id="dataset",
        target_column="value",
        task_type=TaskType.REGRESSION,
    )

    evidence = iqr.run(dataframe, ["value"], request)

    assert len(evidence) == 1
    assert evidence[0].evidence_id == "iqr-001"
    assert evidence[0].sample_indices == [10]
    assert evidence[0].flagged_count == 1
    assert evidence[0].anomaly_score == pytest.approx((1 / 11) / 0.1)


def test_model_detectors_are_seeded_and_return_sorted_positions(classification_data):
    dataframe, request, _, _ = classification_data
    features = ["feature", "category"]

    isolation_first = isolation_forest.run(dataframe, features, request)
    isolation_second = isolation_forest.run(dataframe, features, request)
    lof_first = lof.run(dataframe, features, request)
    lof_second = lof.run(dataframe, features, request)

    assert isolation_first == isolation_second
    assert lof_first == lof_second
    for evidence in isolation_first + lof_first:
        assert evidence.sample_indices == sorted(evidence.sample_indices)
        assert all(isinstance(index, int) for index in evidence.sample_indices)

    with pytest.raises(ModuleSkipped):
        isolation_forest.run(dataframe, [], request)
    with pytest.raises(ModuleSkipped):
        lof.run(dataframe.iloc[:1], features, request)


def test_lof_uses_seeded_novelty_path_for_large_datasets(monkeypatch):
    monkeypatch.setattr(lof_module, "_MAX_TRAINING_ROWS", 21)
    dataframe = pd.DataFrame(
        {"feature": [float(value) for value in range(21)] + [100.0]}
    )
    request = DatasetAnalyticsInput(
        dataset_id="dataset",
        target_column="feature",
        task_type=TaskType.REGRESSION,
        random_seed=11,
    )

    evidence = lof.run(dataframe, ["feature"], request)

    assert all(
        0 <= position < len(dataframe)
        for item in evidence
        for position in item.sample_indices
    )


def test_label_consistency_and_duplicate_conflicts(classification_data):
    dataframe, request, analytics, profile = classification_data
    features = ["feature", "category"]

    consistency = label_consistency.run(
        dataframe,
        features,
        profile,
        analytics,
        {},
        request,
    )
    assert consistency
    assert consistency[0].sample_indices == [7]
    assert "flagged" in consistency[0].evidence_summary

    conflicts_df = pd.DataFrame(
        {
            "feature": ["same", "same", "other", "other"],
            "label": [0, 1, 0, 0],
        }
    )
    conflicts = duplicate_conflicts.run(
        conflicts_df,
        ["feature"],
        profile,
        analytics,
        {},
        request,
    )
    assert conflicts[0].sample_indices == [0, 1]
    assert conflicts[0].metric_value == 0.5


def test_column_integrity_checks(classification_data):
    dataframe, request, analytics, profile = classification_data
    analytics[0].target_association = 0.99

    feature_evidence = feature_target.run(
        dataframe,
        ["feature"],
        profile,
        analytics,
        {},
        request,
    )
    correlation_evidence = correlation_check.run(
        dataframe,
        ["feature", "category"],
        profile,
        analytics,
        {"feature": {"category": -0.995}},
        request,
    )

    assert feature_evidence[0].flagged_count == 0
    assert feature_evidence[0].evidence_id == "feature_target-001"
    assert correlation_evidence[0].column_name == "feature|category"
    assert correlation_evidence[0].evidence_score == pytest.approx(0.995)
    assert "flagged" in feature_evidence[0].evidence_summary
    assert "flagged" in correlation_evidence[0].evidence_summary
    with pytest.raises(ModuleSkipped, match="numeric feature pairs"):
        correlation_check.run(
            dataframe,
            ["feature", "category"],
            profile,
            analytics,
            {},
            request,
        )


def test_confident_learning_skips_when_cleanlab_is_missing(classification_data):
    if importlib.util.find_spec("cleanlab") is not None:
        pytest.skip("cleanlab is installed in this environment")

    dataframe, request, analytics, profile = classification_data
    with pytest.raises(ModuleSkipped, match="cleanlab not installed"):
        confident_learning.run(
            dataframe,
            ["feature", "category"],
            profile,
            analytics,
            {},
            request,
        )

    regression_request = DatasetAnalyticsInput(
        dataset_id="dataset",
        target_column="feature",
        task_type=TaskType.REGRESSION,
    )
    for check in (
        label_consistency,
        confident_learning,
        duplicate_conflicts,
    ):
        with pytest.raises(ModuleSkipped, match="classification only"):
            check.run(
                dataframe,
                ["feature", "category"],
                profile,
                analytics,
                {},
                regression_request,
            )


def test_distribution_shift_handles_seeded_small_dataset():
    dataframe = pd.DataFrame(
        {
            "feature": [0.0, 0.1, 0.2, 0.3, 0.4, 10.0, 10.1, 10.2, 10.3, 10.4],
            "category": ["a"] * 5 + ["b"] * 5,
            "label": [0] * 5 + [1] * 5,
        }
    )
    request = DatasetAnalyticsInput(
        dataset_id="dataset",
        target_column="label",
        task_type=TaskType.BINARY_CLASSIFICATION,
        random_seed=42,
    )

    evidence = distribution_shift.run(dataframe, ["feature", "category"], request)

    assert all(item.sample_indices == sorted(item.sample_indices) for item in evidence)
    with pytest.raises(ModuleSkipped):
        distribution_shift.run(dataframe.iloc[:4], ["feature", "category"], request)


def test_runner_persists_json_and_agent_digest_omits_raw_values(tmp_path, monkeypatch):
    monkeypatch.setattr(storage_paths, "STORAGE_ROOT", tmp_path / "storage")
    dataset_id = "dataset-1"
    dataset_path = storage_paths.dataset_dir(dataset_id)
    dataset_path.mkdir(parents=True)
    source = storage_paths.source_path(dataset_id)
    source.write_text(
        "feature,category,label\n"
        "0.0,a,0\n0.1,a,0\n0.2,a,0\n0.3,a,0\n"
        "0.4,b,0\n0.5,b,0\n10.0,b,0\n10.1,b,1\n",
        encoding="utf-8",
    )
    content = source.read_bytes()
    dataset_info = DatasetInfo(
        dataset_id=dataset_id,
        dataset_name="test dataset",
        file_name="data.csv",
        row_count=8,
        column_count=3,
        column_names=["feature", "category", "label"],
        checksum=hashlib.sha256(content).hexdigest(),
        uploaded_at=pd.Timestamp("2026-01-01", tz="UTC").to_pydatetime(),
    )
    save_json(storage_paths.info_path(dataset_id), dataset_info.model_dump(mode="json"))

    request = DatasetAnalyticsInput(
        dataset_id=dataset_id,
        target_column="label",
        task_type=TaskType.BINARY_CLASSIFICATION,
        random_seed=17,
    )

    def fail_detector(df, feature_cols, input):
        raise RuntimeError(
            f"intentional test failure for {len(df)} rows, "
            f"{len(feature_cols)} features, seed {input.random_seed}"
        )

    monkeypatch.setitem(analytics_runner.DETECTORS, "iqr", fail_detector)
    output = run_analytics(request)
    digest = summarize_for_agents(output)

    assert set(DETECTORS) == {"iqr", "isolation_forest", "lof", "distribution_shift"}
    assert set(CHECKS) == {
        "label_consistency",
        "confident_learning",
        "feature_target",
        "correlation_check",
        "duplicate_conflicts",
    }
    assert storage_paths.analytics_path(dataset_id).is_file()
    saved = json.loads(storage_paths.analytics_path(dataset_id).read_text(encoding="utf-8"))
    assert saved["dataset_id"] == dataset_id
    assert output.random_seed == 17
    assert len(digest["module_status"]) == len(DETECTORS) + len(CHECKS)
    assert "category" in digest["profile_highlights"]["categorical_columns"]
    assert next(
        status for status in output.module_status if status.module_name == "iqr"
    ).status == ModuleStatus.FAILED
    assert next(
        status
        for status in output.module_status
        if status.module_name == "isolation_forest"
    ).status == ModuleStatus.SUCCESS
    assert all(
        status.status in {ModuleStatus.SUCCESS, ModuleStatus.SKIPPED, ModuleStatus.FAILED}
        for status in output.module_status
    )
    assert "10.1" not in json.dumps(digest)
    for evidence_list in (digest["anomaly_evidence"], digest["integrity_evidence"]):
        assert all(len(item["sample_row_positions"]) <= 10 for item in evidence_list)

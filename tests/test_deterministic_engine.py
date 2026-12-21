"""Tests for deterministic detectors, integrity checks, and runner."""

import hashlib
import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest as SklearnIsolationForest
from sklearn.model_selection import KFold
from sklearn.neighbors import LocalOutlierFactor as SklearnLocalOutlierFactor

import common.paths as storage_paths
import data_profiling_and_analytics.detectors.lof as lof_module
import data_profiling_and_analytics.runner as analytics_runner
from common.exceptions import ModuleSkipped
from common.json_io import save_json
from data_profiling_and_analytics.detectors import (
    dbscan,
    distribution_shift,
    iqr,
    isolation_forest,
    kmeans,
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
from data_profiling_and_analytics.profiler import (
    compute_correlation_matrix,
    get_feature_columns,
    profile_dataset,
)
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
    np.testing.assert_allclose(
        matrix[:, 1],
        [-0.90453403, 1.50755672, 0.30151134, -0.90453403],
    )
    pd.testing.assert_frame_equal(dataframe, original)
    with pytest.raises(ModuleSkipped):
        build_model_matrix(dataframe, [], seed=12)


def test_model_matrix_cleans_scales_and_is_row_order_independent():
    dataframe = pd.DataFrame(
        {
            "numeric": [1.0, 2.0, np.nan, np.inf, -np.inf, 5.0],
            "all_missing": [np.nan] * 6,
            "constant": [7] * 6,
            "category": ["b", None, "a", "b", "c", None],
            "object_feature": ["z", "x", None, "y", "x", "z"],
        },
        index=[12, 4, 25, 8, 31, 17],
    )
    original = dataframe.copy(deep=True)
    features = list(dataframe.columns)

    matrix = build_model_matrix(dataframe, features, seed=3)
    shuffled = dataframe.sample(frac=1, random_state=7)
    shuffled_matrix = build_model_matrix(shuffled, features, seed=99)
    shuffled_positions = shuffled.index.get_indexer(dataframe.index)

    assert matrix.shape == (len(dataframe), len(features))
    assert matrix.dtype == np.float64
    assert np.isfinite(matrix).all()
    np.testing.assert_allclose(matrix, shuffled_matrix[shuffled_positions])
    np.testing.assert_array_equal(matrix[:, 1], np.zeros(len(dataframe)))
    np.testing.assert_array_equal(matrix[:, 2], np.zeros(len(dataframe)))
    pd.testing.assert_frame_equal(dataframe, original)


def test_dirty_dataframe_modules_do_not_fail_for_classification_or_regression():
    row_count = 30
    labels = [0] * 15 + [1] * 15
    ratings = [index % 10 + 1 for index in range(row_count)]
    ratings[0] = 100
    numeric = [float(index % 7) for index in range(row_count)]
    numeric[2] = np.nan
    numeric[7] = np.inf
    numeric[18] = -np.inf
    numeric[24] = np.nan
    categories = [None if index % 8 == 0 else f"group-{index % 3}" for index in range(row_count)]
    dataframe = pd.DataFrame(
        {
            "numeric": numeric,
            "rating": ratings,
            "category": categories,
            "object_feature": [f"object-{index % 4}" for index in range(row_count)],
            "constant": [1] * row_count,
            "label": labels,
            "regression_target": [float(index % 6) for index in range(row_count)],
        }
    )
    original = dataframe.copy(deep=True)

    for task_type, target_column in (
        (TaskType.BINARY_CLASSIFICATION, "label"),
        (TaskType.REGRESSION, "regression_target"),
    ):
        request = DatasetAnalyticsInput(
            dataset_id="dirty-data",
            target_column=target_column,
            task_type=task_type,
        )
        column_analytics, profile = profile_dataset(dataframe, request)
        features = get_feature_columns(dataframe, profile)
        numeric_columns = [
            column
            for column in profile.numeric_columns
            if column != target_column
        ]
        correlations = compute_correlation_matrix(dataframe, numeric_columns)

        for name, detector in DETECTORS.items():
            _, status = analytics_runner._run_detector(
                name,
                detector,
                dataframe,
                features,
                request,
            )
            assert status.status != ModuleStatus.FAILED, status.error_message

        for name, check in CHECKS.items():
            _, status = analytics_runner._run_check(
                name,
                check,
                dataframe,
                features,
                profile,
                column_analytics,
                correlations,
                request,
            )
            assert status.status != ModuleStatus.FAILED, status.error_message

    pd.testing.assert_frame_equal(dataframe, original)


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
            ),
            AnomalyEvidence(
                evidence_id="iqr-002",
                column_name="y",
                detector_name="iqr",
                flagged_count=2,
                anomaly_score=1.0,
                sample_indices=[0, 1],
            ),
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


def test_anomaly_score_requires_two_iqr_columns_for_a_row_flag():
    statuses = [
        ModuleRunStatus(module_name="iqr", status=ModuleStatus.SUCCESS),
        ModuleRunStatus(module_name="isolation_forest", status=ModuleStatus.SUCCESS),
    ]
    isolation_evidence = [
        AnomalyEvidence(
            evidence_id="isolation_forest-001",
            column_name="__multivariate__",
            detector_name="isolation_forest",
            flagged_count=1,
            anomaly_score=1.0,
            sample_indices=[1],
        )
    ]
    single_column_iqr = [
        AnomalyEvidence(
            evidence_id="iqr-001",
            column_name="x",
            detector_name="iqr",
            flagged_count=1,
            anomaly_score=1.0,
            sample_indices=[1],
        )
    ]
    two_column_iqr = single_column_iqr + [
        AnomalyEvidence(
            evidence_id="iqr-002",
            column_name="y",
            detector_name="iqr",
            flagged_count=1,
            anomaly_score=1.0,
            sample_indices=[1],
        )
    ]

    assert calculate_anomaly_score(
        4,
        {"iqr": single_column_iqr, "isolation_forest": isolation_evidence},
        statuses,
    ) == 0.0
    assert calculate_anomaly_score(
        4,
        {"iqr": two_column_iqr, "isolation_forest": isolation_evidence},
        statuses,
    ) == 0.25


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


def test_multivariate_detectors_cap_flagged_rows_and_keep_top_scores():
    random_seed = 42
    rng = np.random.default_rng(random_seed)
    values = np.concatenate(
        (
            rng.normal(0.0, 0.2, size=(85, 2)),
            rng.uniform(10.0, 100.0, size=(15, 2)),
        )
    )
    dataframe = pd.DataFrame(values, columns=["feature_x", "feature_y"])
    features = ["feature_x", "feature_y"]
    request = DatasetAnalyticsInput(
        dataset_id="dataset",
        target_column="target",
        task_type=TaskType.REGRESSION,
        random_seed=random_seed,
    )
    matrix = build_model_matrix(dataframe, features, random_seed)
    maximum_flagged = int(len(dataframe) * 0.10)

    forest_model = SklearnIsolationForest(
        contamination="auto",
        random_state=random_seed,
    )
    forest_predictions = forest_model.fit_predict(matrix)
    forest_candidates = np.flatnonzero(forest_predictions == -1)
    forest_scores = -forest_model.score_samples(matrix)
    assert len(forest_candidates) > maximum_flagged
    expected_forest_positions = sorted(
        forest_candidates[
            np.argsort(forest_scores[forest_candidates])[-maximum_flagged:]
        ].tolist()
    )

    lof_model = SklearnLocalOutlierFactor(
        n_neighbors=20,
        contamination="auto",
    )
    lof_predictions = lof_model.fit_predict(matrix)
    lof_candidates = np.flatnonzero(lof_predictions == -1)
    lof_scores = -lof_model.negative_outlier_factor_
    assert len(lof_candidates) > maximum_flagged
    expected_lof_positions = sorted(
        lof_candidates[np.argsort(lof_scores[lof_candidates])[-maximum_flagged:]].tolist()
    )

    forest_evidence = isolation_forest.run(dataframe, features, request)
    lof_evidence = lof.run(dataframe, features, request)

    assert forest_evidence[0].flagged_count == maximum_flagged
    assert forest_evidence[0].sample_indices == expected_forest_positions
    assert lof_evidence[0].flagged_count == maximum_flagged
    assert lof_evidence[0].sample_indices == expected_lof_positions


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


def test_duplicate_conflicts_score_for_known_fraction(classification_data):
    _, request, analytics, profile = classification_data
    conflicting_count = 94
    row_count = 1000
    dataframe = pd.DataFrame(
        {
            "feature": ["shared"] * conflicting_count
            + [f"unique-{position}" for position in range(row_count - conflicting_count)],
            "label": [0] * (conflicting_count // 2)
            + [1] * (conflicting_count // 2)
            + [0] * (row_count - conflicting_count),
        }
    )

    evidence = duplicate_conflicts.run(
        dataframe,
        ["feature"],
        profile,
        analytics,
        {},
        request,
    )

    assert evidence[0].metric_value == pytest.approx(0.094)
    assert evidence[0].evidence_score == pytest.approx(0.377)


def test_confident_learning_score_for_known_fraction(monkeypatch):
    row_count = 1000
    flagged_count = 94
    dataframe = pd.DataFrame(
        {
            "feature": np.arange(row_count, dtype=np.float64),
            "label": [0] * (row_count // 2) + [1] * (row_count // 2),
        }
    )
    request = DatasetAnalyticsInput(
        dataset_id="dataset",
        target_column="label",
        task_type=TaskType.BINARY_CLASSIFICATION,
        random_seed=42,
    )

    def fake_import_module(name: str):
        assert name == "cleanlab.filter"

        def find_label_issues(labels, pred_probs):
            del pred_probs
            return np.arange(len(labels)) < flagged_count

        return SimpleNamespace(find_label_issues=find_label_issues)

    monkeypatch.setattr(
        confident_learning.importlib,
        "import_module",
        fake_import_module,
    )

    def fake_cross_val_predict(*args, **kwargs):
        del args, kwargs
        return np.full((row_count, 2), 0.5)

    monkeypatch.setattr(
        confident_learning,
        "cross_val_predict",
        fake_cross_val_predict,
    )

    evidence = confident_learning.run(
        dataframe,
        ["feature"],
        None,
        [],
        {},
        request,
    )

    assert evidence[0].metric_value == pytest.approx(0.094)
    assert evidence[0].evidence_score == pytest.approx(0.376)


def test_kmeans_and_dbscan_flag_distant_samples_deterministically():
    rng = np.random.default_rng(42)
    dense_points = rng.normal(0.0, 0.2, size=(100, 2))
    values = np.vstack([dense_points, [[8.0, 8.0]]])
    dataframe = pd.DataFrame(values, columns=["feature_a", "feature_b"])
    request = DatasetAnalyticsInput(
        dataset_id="dataset",
        target_column="unused",
        task_type=TaskType.REGRESSION,
        random_seed=42,
    )

    for detector in (kmeans, dbscan):
        first = detector.run(dataframe, ["feature_a", "feature_b"], request)
        second = detector.run(dataframe, ["feature_a", "feature_b"], request)

        assert first == second
        assert first
        assert 100 in first[0].sample_indices


def test_label_consistency_saturates_score_at_twenty_five_percent(monkeypatch):
    row_count = 1000
    flagged_count = 150
    dataframe = pd.DataFrame(
        {
            "feature": np.arange(row_count),
            "label": [1] * flagged_count + [0] * (row_count - flagged_count),
        }
    )
    request = DatasetAnalyticsInput(
        dataset_id="dataset",
        target_column="label",
        task_type=TaskType.BINARY_CLASSIFICATION,
    )

    class FixedNeighbors:
        def __init__(self, n_neighbors: int):
            self.n_neighbors = n_neighbors

        def fit(self, matrix: np.ndarray) -> "FixedNeighbors":
            return self

        def kneighbors(
            self,
            matrix: np.ndarray,
            return_distance: bool = False,
        ) -> np.ndarray:
            del return_distance
            zero_label_neighbors = np.arange(flagged_count, flagged_count + 5)
            return np.array(
                [
                    np.concatenate(([position], zero_label_neighbors))
                    for position in range(len(matrix))
                ],
                dtype=np.int64,
            )[:, : self.n_neighbors]

    monkeypatch.setattr(label_consistency, "NearestNeighbors", FixedNeighbors)
    evidence = label_consistency.run(
        dataframe,
        ["feature"],
        None,
        [],
        {},
        request,
    )

    assert evidence[0].flagged_count == flagged_count
    assert evidence[0].evidence_score == pytest.approx(0.6)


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


def test_distribution_shift_merges_rare_categories(monkeypatch):
    rare_values = [f"rare-{index}" for index in range(5)]
    feature = pd.Series(["common"] * 95 + rare_values)
    validation_fold = np.array([False] * 95 + [True] * 5)
    contingency_shapes: list[tuple[int, ...]] = []

    def capture_contingency(contingency, correction):
        del correction
        contingency_shapes.append(contingency.shape)
        return 0.0, 0.5, 1, None

    monkeypatch.setattr(
        distribution_shift,
        "chi2_contingency",
        capture_contingency,
    )

    assert distribution_shift._categorical_test(feature, validation_fold) is not None
    assert contingency_shapes == [(2, 2)]
    assert distribution_shift._categorical_test(
        pd.Series(range(100)),
        np.array([True] * 20 + [False] * 80),
    ) is None


def test_distribution_shift_corrects_for_all_feature_fold_tests():
    row_count = 1000
    feature_count = 40
    seed = 41
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(row_count, feature_count))
    columns = [f"feature_{index}" for index in range(feature_count)]
    dataframe = pd.DataFrame(values, columns=columns)
    dataframe["target"] = np.arange(row_count, dtype=np.float64)
    request = DatasetAnalyticsInput(
        dataset_id="distribution-shift",
        target_column="target",
        task_type=TaskType.REGRESSION,
        random_seed=seed,
    )

    assert distribution_shift.run(dataframe, columns, request) == []

    shifted_data = dataframe.copy(deep=True)
    first_fold_positions = next(
        KFold(n_splits=5, shuffle=True, random_state=seed).split(
            np.arange(row_count)
        )
    )[1]
    shifted_data.loc[first_fold_positions, "feature_0"] += 20.0
    evidence = distribution_shift.run(shifted_data, columns, request)

    shifted_evidence = next(item for item in evidence if item.column_name == "feature_0")
    assert shifted_evidence.sample_indices == []
    assert shifted_evidence.flagged_count == 0
    assert 0.2 <= shifted_evidence.anomaly_score <= 1.0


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

    assert set(DETECTORS) == {
        "iqr",
        "isolation_forest",
        "lof",
        "kmeans",
        "dbscan",
        "distribution_shift",
    }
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

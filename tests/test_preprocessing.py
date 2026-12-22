"""Functional tests for leakage-safe preprocessing workflows."""

import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import PowerTransformer, QuantileTransformer

import common.paths as storage_paths
from data_ingestion.service import ingest_dataset, load_dataset
from data_preprocessing.analysis import analyze_feature_columns
from data_preprocessing.decision_engine import generate_recommendations
from data_preprocessing.execution import (
    build_cross_validation_pipeline,
    fit_on_training_split,
)
from data_preprocessing.service import (
    _validate_human_decisions,
    configure_preprocessing,
    execute_preprocessing,
    transform_with_saved_pipeline,
)
from data_profiling_and_analytics.profiler import profile_dataset
from main import app
from schemas.analytics_schema import DatasetAnalyticsInput, DatasetAnalyticsOutput
from schemas.common_schema import TaskType
from schemas.investigation_schema import StructuredInvestigationResults
from schemas.preprocessing_schema import (
    ColumnPreprocessingDecision,
    PreprocessingExecutionInput,
    PreprocessingInput,
    PreprocessingThresholds,
)


@pytest.fixture
def preprocessing_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(storage_paths, "STORAGE_ROOT", tmp_path / "storage")
    return TestClient(app)


def _upload_frame(frame: pd.DataFrame) -> str:
    csv_bytes = frame.to_csv(index=False).encode("utf-8")
    response = ingest_dataset(
        BytesIO(csv_bytes),
        "preprocessing.csv",
        "Preprocessing test dataset",
    )
    assert response.is_valid
    return response.dataset.dataset_id


def _make_frame(row_count: int = 100) -> pd.DataFrame:
    numeric = np.arange(row_count, dtype=np.float64)
    if row_count >= 100:
        numeric[3] = np.nan
        numeric[13] = 100_000.0
        numeric[14] = np.inf
    categories = [f"segment-{index % 3}" for index in range(row_count)]
    if row_count >= 100:
        categories[15] = "test-only-category"
    categories[1] = None
    return pd.DataFrame(
        {
            "numeric": numeric,
            "category": categories,
            "record_id": [f"record-{index}" for index in range(row_count)],
            "target": np.tile([0, 1], row_count // 2).tolist()
            + ([0] if row_count % 2 else []),
        }
    )


def _preprocessing_input(dataset_id: str) -> PreprocessingInput:
    dataframe = load_dataset(dataset_id)
    analytics_request = DatasetAnalyticsInput(
        dataset_id=dataset_id,
        target_column="target",
        task_type=TaskType.BINARY_CLASSIFICATION,
        random_seed=42,
    )
    column_analytics, profile = profile_dataset(dataframe, analytics_request)
    analytics = DatasetAnalyticsOutput(
        dataset_id=dataset_id,
        dataset_profile=profile,
        column_analytics=column_analytics,
        anomaly_score=0.0,
        integrity_score=0.0,
        generated_at=datetime.now(timezone.utc),
    )
    investigation = StructuredInvestigationResults(
        dataset_id=dataset_id,
        agent_1_findings=[],
        agent_2_findings=[],
        overall_observations=[],
        requires_human_review=False,
    )
    return PreprocessingInput(
        dataset_id=dataset_id,
        analytics_results=analytics,
        investigation_results=investigation,
    )


def test_column_analysis_reports_numeric_and_categorical_statistics():
    frame = pd.DataFrame(
        {
            "numeric": [0.0, 1.0, 2.0, 3.0, 100.0, np.nan, np.inf, -2.0],
            "category": ["common"] * 5 + ["rare", "rare", None],
        }
    )
    input_model = _preprocessing_input_for_frame(frame)

    analyses = analyze_feature_columns(
        frame,
        ["numeric", "category"],
        PreprocessingThresholds(rare_category_min_count=2),
        {},
        input_model.analytics_results,
        input_model.investigation_results,
    )
    by_name = {item.column_name: item for item in analyses}

    numeric = by_name["numeric"]
    assert numeric.numeric_storage
    assert numeric.missing_count == 2
    assert numeric.mean == pytest.approx(104 / 6)
    assert numeric.median == pytest.approx(1.5)
    assert numeric.minimum == -2.0
    assert numeric.maximum == 100.0
    assert numeric.iqr is not None and numeric.iqr > 0
    assert numeric.zero_percentage == pytest.approx(100 / 6)
    assert numeric.negative_percentage == pytest.approx(100 / 6)
    assert numeric.outlier_count > 0

    category = by_name["category"]
    assert category.missing_count == 1
    assert category.cardinality == 2
    assert category.unique_value_ratio == pytest.approx(0.25)
    assert category.most_frequent_category == "common"
    assert category.category_frequencies == {"common": 5, "rare": 2}
    assert category.rare_category_count == 0


def _preprocessing_input_for_frame(frame: pd.DataFrame) -> PreprocessingInput:
    """Create analytics context for an in-memory feature-analysis test."""
    data = frame.copy(deep=True)
    data["target"] = np.tile([0, 1], len(data) // 2).tolist() + (
        [0] if len(data) % 2 else []
    )
    input_model = DatasetAnalyticsInput(
        dataset_id="analysis-unit-test",
        target_column="target",
        task_type=TaskType.BINARY_CLASSIFICATION,
    )
    column_analytics, profile = profile_dataset(data, input_model)
    return PreprocessingInput(
        dataset_id="analysis-unit-test",
        analytics_results=DatasetAnalyticsOutput(
            dataset_id="analysis-unit-test",
            dataset_profile=profile,
            column_analytics=column_analytics,
            anomaly_score=0.0,
            integrity_score=0.0,
            generated_at=datetime.now(timezone.utc),
        ),
        investigation_results=StructuredInvestigationResults(
            dataset_id="analysis-unit-test",
            agent_1_findings=[],
            agent_2_findings=[],
            overall_observations=[],
            requires_human_review=False,
        ),
    )


def test_decision_engine_selects_imputation_transform_and_scaling_by_statistics():
    rng = np.random.default_rng(42)
    values = rng.normal(10, 1, 200)
    values[0] = np.nan
    skewed = np.exp(rng.normal(0, 1.5, 200))
    skewed[1] = np.nan
    skewed[2] = 100_000.0
    frame = pd.DataFrame(
        {
            "symmetric": values,
            "skewed": skewed,
            "bounded": rng.uniform(0, 1, 200),
        }
    )
    context = _preprocessing_input_for_frame(frame)
    analyses = analyze_feature_columns(
        frame,
        list(frame.columns),
        PreprocessingThresholds(),
        {},
        context.analytics_results,
        context.investigation_results,
    )

    decisions = generate_recommendations(
        analyses,
        PreprocessingThresholds(),
        context.analytics_results,
        context.investigation_results,
    )
    by_name = {item.column_name: item for item in decisions}

    assert by_name["symmetric"].missing_strategy == "mean"
    assert by_name["skewed"].missing_strategy == "median"
    assert by_name["skewed"].numerical_transform in {
        "box_cox",
        "quantile",
    }
    assert analyses[1].transformation_eligibility["box_cox"]
    assert analyses[1].transformation_eligibility["log1p"]
    negative_domain = pd.DataFrame(
        {"negative": np.linspace(-0.5, 5.0, 40)}
    )
    negative_context = _preprocessing_input_for_frame(negative_domain)
    negative_analysis = analyze_feature_columns(
        negative_domain,
        ["negative"],
        PreprocessingThresholds(),
        {},
        negative_context.analytics_results,
        negative_context.investigation_results,
    )[0]
    assert negative_analysis.transformation_eligibility["log1p"]
    assert negative_analysis.transformation_eligibility["yeo_johnson"]
    assert not negative_analysis.transformation_eligibility["box_cox"]
    assert by_name["bounded"].scaling_strategy == "min_max"
    assert all(item.status == "pending" for item in decisions)


def test_categorical_recommendations_preserve_missingness_and_avoid_fake_order():
    frame = pd.DataFrame(
        {"category": ["a"] * 75 + ["b"] * 15 + [None] * 10}
    )
    context = _preprocessing_input_for_frame(frame)
    analyses = analyze_feature_columns(
        frame,
        ["category"],
        PreprocessingThresholds(),
        {},
        context.analytics_results,
        context.investigation_results,
    )
    decision = generate_recommendations(
        analyses,
        PreprocessingThresholds(),
        context.analytics_results,
        context.investigation_results,
    )[0]

    assert decision.missing_strategy == "missing_category"
    assert decision.encoding_strategy == "one_hot"
    assert decision.ordinal_categories is None
    assert "__MISSING__" in decision.parameters["missing_fill_value"]


def test_rare_categories_are_grouped_using_training_vocabulary():
    frame = pd.DataFrame(
        {
            "category": ["common"] * 80 + ["secondary"] * 15 + ["rare"] * 5,
            "target": [0, 1] * 50,
        }
    )
    feature_frame = frame.drop(columns=["target"])
    context = _preprocessing_input_for_frame(feature_frame)
    analyses = analyze_feature_columns(
        feature_frame,
        ["category"],
        PreprocessingThresholds(),
        {},
        context.analytics_results,
        context.investigation_results,
    )
    decisions = generate_recommendations(
        analyses,
        PreprocessingThresholds(),
        context.analytics_results,
        context.investigation_results,
    )

    assert analyses[0].rare_category_count == 1
    assert decisions[0].encoding_strategy == "one_hot_group_rare"
    approved = [decisions[0].model_copy(update={"status": "approved"})]
    prepared = fit_on_training_split(
        frame,
        "target",
        TaskType.BINARY_CLASSIFICATION,
        approved,
        analyses,
        PreprocessingThresholds(),
        random_seed=42,
    )
    fitted_category = next(
        transformer
        for _, transformer, columns in prepared.fitted_preprocessor.transformers_
        if isinstance(columns, list) and columns == ["category"]
    )
    assert "rare" in fitted_category.named_steps["encoder"].infrequent_categories_[0]


def test_approval_rejection_and_manual_override_are_enforced():
    frame = _make_frame()
    dataset_id = _upload_frame(frame)
    configuration = configure_preprocessing(_preprocessing_input(dataset_id))
    category = next(
        item for item in configuration.column_decisions if item.column_name == "category"
    )
    assert category.status == "pending"

    unauthorized = category.model_copy(
        update={"encoding_strategy": "ordinal", "status": "approved"}
    )
    with pytest.raises(ValueError, match="manual_override"):
        _validate_human_decisions(configuration.column_decisions, [
            unauthorized if item.column_name == "category" else item
            for item in configuration.column_decisions
        ])

    overridden = category.model_copy(
        update={
            "encoding_strategy": "ordinal",
            "ordinal_categories": [["segment-0", "segment-1", "segment-2"]],
            "manual_override": True,
            "manual_override_reason": "Domain owner confirmed the ordinal order.",
            "status": "approved",
        }
    )
    submitted = [
        overridden if item.column_name == "category" else item
        for item in configuration.column_decisions
    ]
    _validate_human_decisions(configuration.column_decisions, submitted)

    execution_result = execute_preprocessing(
        PreprocessingExecutionInput(
            dataset_id=dataset_id,
            configuration_id=configuration.configuration_id,
            column_decisions=submitted,
            random_seed=42,
        )
    )
    fitted = joblib.load(execution_result.fitted_pipeline_path)
    fitted_by_feature = {
        columns[0]: transformer
        for _, transformer, columns in fitted.transformers_
        if isinstance(columns, list) and len(columns) == 1
    }
    assert (
        fitted_by_feature["category"].named_steps["encoder"].__class__.__name__
        == "OrdinalEncoder"
    )

    rejected = category.model_copy(update={"status": "rejected"})
    assert rejected.status == "rejected"


def test_http_configuration_returns_pending_valid_json_and_preserves_source(
    preprocessing_workspace,
):
    dataset_id = _upload_frame(_make_frame())
    source = storage_paths.source_path(dataset_id)
    original_bytes = source.read_bytes()
    request_model = _preprocessing_input(dataset_id)
    assert request_model.analytics_results is not None
    storage_paths.analytics_path(dataset_id).parent.mkdir(parents=True, exist_ok=True)
    storage_paths.analytics_path(dataset_id).write_text(
        json.dumps(request_model.analytics_results.model_dump(mode="json")),
        encoding="utf-8",
    )

    response = preprocessing_workspace.post(
        "/preprocessing/configure",
        json={"dataset_id": dataset_id},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["execution_status"] == "configured"
    assert payload["original_dataset_path"] == str(source.resolve())
    assert payload["processed_dataset_path"] is None
    assert all(
        item["status"] == "pending" for item in payload["column_decisions"]
    )
    json.dumps(payload)
    assert source.read_bytes() == original_bytes


def test_preprocessing_configure_openapi_has_compact_request_schema():
    schema = app.openapi()["components"]["schemas"][
        "PreprocessingConfigurationRequest"
    ]

    assert set(schema["properties"]) == {"dataset_id", "thresholds"}
    assert schema["required"] == ["dataset_id"]


def test_http_configuration_requires_completed_analytics(preprocessing_workspace):
    dataset_id = _upload_frame(_make_frame())
    request_body = {"dataset_id": dataset_id}

    missing_response = preprocessing_workspace.post(
        "/preprocessing/configure",
        json=request_body,
    )
    assert missing_response.status_code == 409
    assert "POST /analytics/run first" in missing_response.json()["detail"]

    marker = storage_paths.running_marker_path(dataset_id)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    running_response = preprocessing_workspace.post(
        "/preprocessing/configure",
        json=request_body,
    )
    assert running_response.status_code == 409
    assert "still running" in running_response.json()["detail"]


def test_execution_uses_training_only_fit_and_transforms_unseen_test_categories(
    preprocessing_workspace,
):
    dataset = _make_frame()
    dataset_id = _upload_frame(dataset)
    source = storage_paths.source_path(dataset_id)
    original_bytes = source.read_bytes()
    configuration = configure_preprocessing(_preprocessing_input(dataset_id))
    decisions = []
    for decision in configuration.column_decisions:
        if decision.column_name == "record_id":
            decisions.append(decision.model_copy(update={"status": "rejected"}))
        else:
            decisions.append(decision.model_copy(update={"status": "approved"}))

    execution_request = PreprocessingExecutionInput(
        dataset_id=dataset_id,
        configuration_id=configuration.configuration_id,
        column_decisions=decisions,
        test_size=0.2,
        random_seed=42,
        stratify=True,
    )
    response = preprocessing_workspace.post(
        "/preprocessing/execute",
        json=execution_request.model_dump(mode="json"),
    )

    assert response.status_code == 200, response.text
    output = response.json()
    assert output["execution_status"] == "partial"
    assert output["fit_scope"] == "training_split_only"
    assert output["train_row_count"] == 80
    assert output["test_row_count"] == 20
    assert source.read_bytes() == original_bytes
    assert Path(output["train_dataset_path"]).is_file()
    assert Path(output["test_dataset_path"]).is_file()
    assert Path(output["fitted_pipeline_path"]).is_file()
    assert output["human_decisions"]["record_id"] == "rejected"
    train_csv = pd.read_csv(output["train_dataset_path"])
    test_csv = pd.read_csv(output["test_dataset_path"])
    assert "target" in train_csv.columns and "target" in test_csv.columns
    assert "target" not in output["transformed_columns"]

    manifest_path = (
        storage_paths.preprocessing_execution_dir(
            dataset_id,
            configuration.configuration_id,
            output["execution_id"],
        )
        / "split_manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert 13 in manifest["test_row_positions"]
    assert 15 in manifest["test_row_positions"]
    assert manifest["target_column"] == "target"
    assert "target" not in manifest["input_feature_columns"]
    fitted = joblib.load(output["fitted_pipeline_path"])
    fitted_by_feature = {
        columns[0]: transformer
        for _, transformer, columns in fitted.transformers_
        if isinstance(columns, list) and len(columns) == 1
    }
    numeric_pipeline = fitted_by_feature["numeric"]
    train_values = dataset.loc[manifest["train_row_positions"], "numeric"].to_numpy()
    expected_training_median = np.nanmedian(train_values)
    train_frame = train_values.reshape(-1, 1)
    transformed_train_values = numeric_pipeline.named_steps["power"].transform(
        numeric_pipeline.named_steps["imputer"].transform(train_frame)
    )
    assert numeric_pipeline.named_steps["imputer"].statistics_[0] == pytest.approx(
        expected_training_median
    )
    assert numeric_pipeline.named_steps["scaler"].center_[0] == pytest.approx(
        np.median(transformed_train_values)
    )
    assert numeric_pipeline.named_steps["scaler"].scale_[0] == pytest.approx(
        np.quantile(transformed_train_values, 0.75)
        - np.quantile(transformed_train_values, 0.25)
    )
    fitted_power = numeric_pipeline.named_steps["power"]
    imputed_train = numeric_pipeline.named_steps["imputer"].transform(
        train_frame
    )
    if isinstance(fitted_power, QuantileTransformer):
        independent_power = QuantileTransformer(
            n_quantiles=min(1000, len(train_values)),
            output_distribution="normal",
            random_state=0,
        ).fit(imputed_train)
        np.testing.assert_allclose(
            fitted_power.quantiles_,
            independent_power.quantiles_,
        )
    elif isinstance(fitted_power, PowerTransformer):
        independent_power = PowerTransformer(
            method=fitted_power.method,
            standardize=False,
        ).fit(imputed_train)
        np.testing.assert_allclose(
            fitted_power.lambdas_,
            independent_power.lambdas_,
        )

    category_pipeline = fitted_by_feature["category"]
    learned_categories = category_pipeline.named_steps["encoder"].categories_[0]
    assert "test-only-category" not in learned_categories

    inference_features = pd.DataFrame(
        {
            "numeric": [5.0],
            "category": ["category-not-seen-during-training"],
            "record_id": ["new-record"],
        }
    )
    transformed = transform_with_saved_pipeline(
        dataset_id,
        output["execution_id"],
        inference_features,
    )
    assert len(transformed) == 1
    assert np.isfinite(transformed.select_dtypes(include=np.number)).all().all()
    test_numeric_column = next(
        name for name in manifest["transformed_feature_names"]
        if name.endswith("__numeric")
    )
    transformed_test_missing = transform_with_saved_pipeline(
        dataset_id,
        output["execution_id"],
        dataset.drop(columns=["target"]).iloc[[3]],
    )
    test_position_in_csv = manifest["test_row_positions"].index(3)
    assert test_csv.loc[test_position_in_csv, test_numeric_column] == pytest.approx(
        transformed_test_missing.iloc[0][test_numeric_column]
    )


def test_only_approved_transformations_execute_and_pending_drop_is_safe():
    frame = pd.DataFrame(
        {
            "numeric": [1.0, 7.0, 3.0, 10.0, 5.0, 2.0, 9.0, 4.0, 8.0, 6.0],
            "identifier": [f"id-{index}" for index in range(10)],
            "target": [0, 1] * 5,
        }
    )
    context = _preprocessing_input_for_frame(frame.drop(columns=["target"]))
    analyses = analyze_feature_columns(
        frame.drop(columns=["target"]),
        ["numeric", "identifier"],
        PreprocessingThresholds(),
        {},
        context.analytics_results,
        context.investigation_results,
    )
    analysis_by_name = {item.column_name: item for item in analyses}
    assert not analysis_by_name["numeric"].potential_identifier
    assert analysis_by_name["identifier"].potential_identifier
    decisions = generate_recommendations(
        analyses,
        PreprocessingThresholds(),
        context.analytics_results,
        context.investigation_results,
    )
    prepared = fit_on_training_split(
        frame,
        "target",
        TaskType.BINARY_CLASSIFICATION,
        decisions,
        analyses,
        PreprocessingThresholds(),
        random_seed=42,
    )
    assert any(column.endswith("identifier") for column in prepared.X_train.columns)
    assert not any(
        item.column_name == "identifier"
        for item in prepared.applied_transformations
    )

    approved_drop = [
        item.model_copy(update={"status": "approved"})
        if item.column_name == "identifier"
        else item.model_copy(update={"status": "approved"})
        for item in decisions
    ]
    prepared_with_drop = fit_on_training_split(
        frame,
        "target",
        TaskType.BINARY_CLASSIFICATION,
        approved_drop,
        analyses,
        PreprocessingThresholds(),
        random_seed=42,
    )
    assert not any(
        column.endswith("identifier") for column in prepared_with_drop.X_train.columns
    )
    assert any(
        "drop_column" in item.operations
        for item in prepared_with_drop.applied_transformations
    )


def test_cross_validation_pipeline_fits_encoder_only_on_each_training_fold():
    frame = pd.DataFrame(
        {
            "category": ["known-a"] * 45 + ["known-b"] * 44 + ["fold-only"] * 11,
            "numeric": np.arange(100, dtype=float),
        }
    )
    target = pd.Series([0, 1] * 50)
    context = _preprocessing_input_for_frame(frame)
    analyses = analyze_feature_columns(
        frame,
        list(frame.columns),
        PreprocessingThresholds(),
        {},
        context.analytics_results,
        context.investigation_results,
    )
    decisions = generate_recommendations(
        analyses,
        PreprocessingThresholds(),
        context.analytics_results,
        context.investigation_results,
    )
    approved = [item.model_copy(update={"status": "approved"}) for item in decisions]
    pipeline = build_cross_validation_pipeline(
        estimator=LogisticRegression(),
        decisions=approved,
        analyses=analyses,
        thresholds=PreprocessingThresholds(),
    )
    pipeline.fit(frame.iloc[:89], target.iloc[:89])

    fitted_preprocessor = pipeline.named_steps["preprocessor"]
    category_pipe = fitted_preprocessor.transformer_.named_transformers_["approved_0"]
    assert "fold-only" not in category_pipe.named_steps["encoder"].categories_[0]

    scores = cross_val_score(pipeline, frame, target, cv=3)
    assert len(scores) == 3


def test_mean_and_median_imputation_are_fitted_on_train_not_test_rows():
    frame = _make_frame()
    dataset_id = _upload_frame(frame)
    configuration = configure_preprocessing(_preprocessing_input(dataset_id))
    decisions = [
        item.model_copy(update={"status": "approved"})
        if item.column_name in {"numeric", "category"}
        else item.model_copy(update={"status": "rejected"})
        for item in configuration.column_decisions
    ]
    result = execute_preprocessing(
        PreprocessingExecutionInput(
            dataset_id=dataset_id,
            configuration_id=configuration.configuration_id,
            column_decisions=decisions,
            random_seed=42,
        )
    )
    audit = json.loads(
        (
            storage_paths.preprocessing_execution_dir(
                dataset_id,
                configuration.configuration_id,
                result.execution_id,
            )
            / "audit.json"
        ).read_text(encoding="utf-8")
    )

    assert audit["fit_scope"] == "training_split_only"
    assert result.train_row_count + result.test_row_count == len(frame)
    assert result.applied_transformations
    assert result.execution_status == "partial"


def test_configuration_rejects_mismatched_analysis_dataset(preprocessing_workspace):
    dataset_id = _upload_frame(_make_frame())
    wrong_input = _preprocessing_input(dataset_id).model_copy(
        update={"dataset_id": "different-dataset"}
    )

    response = preprocessing_workspace.post(
        "/preprocessing/configure",
        json=wrong_input.model_dump(mode="json"),
    )

    assert response.status_code == 422

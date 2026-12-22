"""Configuration, approval validation, execution, and audit persistence."""

import logging
import re
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd

from common.exceptions import AnalyticsError
from common.json_io import load_json, save_json
from common.paths import (
    analytics_path,
    preprocessing_configuration_path,
    preprocessing_execution_dir,
    running_marker_path,
    source_path,
)
from data_ingestion.service import get_dataset_info, load_dataset
from data_preprocessing.analysis import analyze_feature_columns
from data_preprocessing.decision_engine import generate_recommendations
from data_preprocessing.execution import fit_on_training_split
from schemas.analytics_schema import DatasetAnalyticsOutput
from schemas.investigation_schema import StructuredInvestigationResults
from schemas.preprocessing_schema import (
    ColumnPreprocessingDecision,
    PreprocessingExecutionInput,
    PreprocessingInput,
    PreprocessingOutput,
)

logger = logging.getLogger(__name__)

_RUN_ID_PATTERN = re.compile(r"[0-9a-f]{32}\Z")
_DATASET_ID_PATTERN = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z"
)
_OVERRIDE_FIELDS = (
    "missing_strategy",
    "encoding_strategy",
    "outlier_strategy",
    "numerical_transform",
    "scaling_strategy",
    "drop_column",
    "ordinal_categories",
    "parameters",
)
_ALLOWED_DECISION_PARAMETERS = {
    "missing_fill_value",
    "rare_category_fraction",
    "rare_category_min_count",
    "quantile_transform_n_quantiles",
}


def _validate_dataset_id(dataset_id: str) -> None:
    if _DATASET_ID_PATTERN.fullmatch(dataset_id) is None:
        raise ValueError("Invalid dataset identifier.")


def _resolve_analytics_results(input: PreprocessingInput) -> DatasetAnalyticsOutput:
    if input.analytics_results is not None:
        return input.analytics_results

    if running_marker_path(input.dataset_id).is_file():
        raise AnalyticsError(
            "Analytics is still running for this dataset; retry configuration "
            "after it completes."
        )
    result_path = analytics_path(input.dataset_id)
    if not result_path.is_file():
        raise AnalyticsError(
            "Analytics output was not found for this dataset; run "
            "POST /analytics/run first."
        )
    try:
        return DatasetAnalyticsOutput.model_validate(load_json(result_path))
    except FileNotFoundError as exc:
        raise AnalyticsError(
            "Analytics output is no longer available; run POST /analytics/run first."
        ) from exc
    except (ValueError, TypeError) as exc:
        raise AnalyticsError("Stored analytics output is invalid.") from exc


def configure_preprocessing(input: PreprocessingInput) -> PreprocessingOutput:
    """Analyze the stored dataset and persist pending, evidence-based decisions."""
    _validate_dataset_id(input.dataset_id)
    info = get_dataset_info(input.dataset_id)
    dataframe = load_dataset(input.dataset_id)
    analytics_results = _resolve_analytics_results(input)
    investigation_results = input.investigation_results or (
        StructuredInvestigationResults(
            dataset_id=input.dataset_id,
            agent_1_findings=[],
            agent_2_findings=[],
            overall_observations=[],
            requires_human_review=False,
        )
    )
    if analytics_results.dataset_id != input.dataset_id:
        raise ValueError("Analytics results do not match the requested dataset.")
    if investigation_results.dataset_id != input.dataset_id:
        raise ValueError("Investigation results do not match the requested dataset.")

    profile = analytics_results.dataset_profile
    target_column = profile.target_column
    if target_column not in dataframe.columns:
        raise ValueError(
            f"Analytics target column {target_column!r} is not in the stored dataset."
        )
    if len(dataframe.index) != profile.row_count or len(dataframe.index) != info.row_count:
        raise ValueError("Stored dataset and analytics have different row counts.")

    feature_columns = [
        str(column) for column in dataframe.columns if str(column) != target_column
    ]
    analyses = analyze_feature_columns(
        dataframe,
        feature_columns,
        input.thresholds,
        analytics_results.correlation_data,
        analytics_results,
        investigation_results,
    )
    decisions = generate_recommendations(
        analyses,
        input.thresholds,
        analytics_results,
        investigation_results,
    )
    configuration_id = uuid4().hex
    review_columns = [
        item.column_name for item in decisions if item.human_approval_required
    ]
    warnings = [
        "Recommendations are not transformations; all decisions remain pending "
        "until explicitly approved."
    ]
    if review_columns:
        warnings.append(
            "Human review is required for: " + ", ".join(sorted(review_columns))
        )
    if analytics_results.anomaly_evidence:
        warnings.append(
            "Flagged anomalies and suspicious samples are retained; no rows are "
            "deleted or clipped by preprocessing."
        )

    output = PreprocessingOutput(
        dataset_id=input.dataset_id,
        target_column=target_column,
        task_type=profile.task_type,
        thresholds=input.thresholds,
        original_dataset_path=str(source_path(input.dataset_id).resolve()),
        column_analyses=analyses,
        column_decisions=decisions,
        review_required_columns=review_columns,
        warnings=warnings,
        execution_status="configured",
        configuration_id=configuration_id,
    )
    path = preprocessing_configuration_path(input.dataset_id, configuration_id)
    save_json(path, output.model_dump(mode="json"))
    logger.info(
        "Configured preprocessing for dataset %s with configuration %s.",
        input.dataset_id,
        configuration_id,
    )
    return output


def _read_configuration(
    dataset_id: str,
    configuration_id: str,
) -> PreprocessingOutput:
    if _RUN_ID_PATTERN.fullmatch(configuration_id) is None:
        raise ValueError("Invalid preprocessing configuration identifier.")
    path = preprocessing_configuration_path(dataset_id, configuration_id)
    if not path.is_file():
        raise FileNotFoundError(
            f"Preprocessing configuration {configuration_id!r} was not found."
        )
    return PreprocessingOutput.model_validate(load_json(path))


def _validate_human_decisions(
    configured: list[ColumnPreprocessingDecision],
    submitted: list[ColumnPreprocessingDecision],
) -> None:
    configured_by_name = {item.column_name: item for item in configured}
    submitted_by_name = {item.column_name: item for item in submitted}
    if len(submitted_by_name) != len(submitted):
        raise ValueError("Submitted preprocessing decisions contain duplicate columns.")
    if set(configured_by_name) != set(submitted_by_name):
        raise ValueError(
            "Execution must include exactly the configured feature decisions."
        )

    for column, decision in submitted_by_name.items():
        original = configured_by_name[column]
        unknown_parameters = (
            set(decision.parameters) - _ALLOWED_DECISION_PARAMETERS
        )
        if unknown_parameters:
            raise ValueError(
                f"Unsupported preprocessing parameters for {column!r}: "
                + ", ".join(sorted(unknown_parameters))
            )
        if decision.status not in {"pending", "approved", "rejected"}:
            raise ValueError(
                f"Decision status for {column!r} must be pending, approved, or rejected."
            )
        changed_fields = [
            field
            for field in _OVERRIDE_FIELDS
            if getattr(decision, field) != getattr(original, field)
        ]
        if changed_fields and (
            not decision.manual_override
            or not decision.manual_override_reason
        ):
            raise ValueError(
                f"Changes to {column!r} require manual_override and a reason."
            )
        if decision.manual_override and not decision.manual_override_reason:
            raise ValueError(
                f"Manual override for {column!r} requires a reason."
            )
        if decision.encoding_strategy == "ordinal" and (
            not decision.ordinal_categories or not decision.manual_override
        ):
            raise ValueError(
                f"Ordinal encoding for {column!r} requires an explicit order "
                "and a justified manual override."
            )
def execute_preprocessing(
    input: PreprocessingExecutionInput,
) -> PreprocessingOutput:
    """Execute only approved decisions after a target-separated train/test split."""
    _validate_dataset_id(input.dataset_id)
    configuration = _read_configuration(input.dataset_id, input.configuration_id)
    if configuration.configuration_id != input.configuration_id:
        raise ValueError("Preprocessing configuration identifier mismatch.")
    if configuration.target_column is None or configuration.task_type is None:
        raise ValueError("Configuration is missing its target or task type.")
    if configuration.thresholds is None:
        raise ValueError("Configuration is missing its preprocessing thresholds.")
    _validate_human_decisions(configuration.column_decisions, input.column_decisions)

    dataframe = load_dataset(input.dataset_id)
    if configuration.target_column not in dataframe.columns:
        raise ValueError("Configured target column is missing from the source dataset.")

    prepared = fit_on_training_split(
        dataframe,
        configuration.target_column,
        configuration.task_type,
        input.column_decisions,
        configuration.column_analyses,
        configuration.thresholds,
        test_size=input.test_size,
        random_seed=input.random_seed,
        stratify=input.stratify,
    )
    execution_id = uuid4().hex
    artifact_dir = preprocessing_execution_dir(
        input.dataset_id,
        input.configuration_id,
        execution_id,
    )
    artifact_dir.mkdir(parents=True, exist_ok=False)

    train_path = artifact_dir / "train.csv"
    test_path = artifact_dir / "test.csv"
    pipeline_path = artifact_dir / "preprocessor.joblib"
    prepared.X_train.join(prepared.y_train.rename(configuration.target_column)).to_csv(
        train_path,
        index=False,
    )
    prepared.X_test.join(prepared.y_test.rename(configuration.target_column)).to_csv(
        test_path,
        index=False,
    )
    joblib.dump(prepared.fitted_preprocessor, pipeline_path)

    applied_columns = {item.column_name for item in prepared.applied_transformations}
    submitted_by_name = {item.column_name: item for item in input.column_decisions}
    pending_columns = [
        item.column_name
        for item in input.column_decisions
        if item.status != "approved"
        and (
            any(
                getattr(item, field) is not None
                for field in (
                    "missing_strategy",
                    "encoding_strategy",
                    "numerical_transform",
                    "scaling_strategy",
                )
            )
            or item.drop_column
        )
    ]
    warnings = list(configuration.warnings)
    if pending_columns:
        warnings.append(
            "Pending or rejected recommendations were left unchanged: "
            + ", ".join(sorted(pending_columns))
        )
    if any(
        "drop_column" in item.operations
        for item in prepared.applied_transformations
    ):
        warnings.append(
            "Approved columns were omitted from processed features. The original "
            "dataset remains unchanged."
        )

    output_payload = configuration.model_dump(mode="python")
    output_payload.update(
        {
            "processed_dataset_path": str(train_path.resolve()),
            "column_decisions": input.column_decisions,
            "transformed_columns": sorted(applied_columns),
            "applied_transformations": prepared.applied_transformations,
            "human_decisions": {
                column: (
                    decision.status
                    if not decision.manual_override
                    else f"{decision.status}: {decision.manual_override_reason}"
                )
                for column, decision in submitted_by_name.items()
            },
            "warnings": warnings,
            "execution_status": "partial" if pending_columns else "completed",
            "execution_id": execution_id,
            "train_dataset_path": str(train_path.resolve()),
            "test_dataset_path": str(test_path.resolve()),
            "fitted_pipeline_path": str(pipeline_path.resolve()),
            "train_row_count": len(prepared.train_positions),
            "test_row_count": len(prepared.test_positions),
            "fit_scope": "training_split_only",
        }
    )
    output = PreprocessingOutput.model_validate(output_payload)
    split_manifest = {
        "configuration_id": input.configuration_id,
        "execution_id": execution_id,
        "dataset_id": input.dataset_id,
        "target_column": configuration.target_column,
        "fit_scope": "training_split_only",
        "train_row_positions": prepared.train_positions.tolist(),
        "test_row_positions": prepared.test_positions.tolist(),
        "input_feature_columns": [
            str(column)
            for column in dataframe.columns
            if str(column) != configuration.target_column
        ],
        "dropped_columns": [
            item.column_name
            for item in prepared.applied_transformations
            if "drop_column" in item.operations
        ],
        "transformed_feature_names": prepared.X_train.columns.tolist(),
        "test_size": input.test_size,
        "random_seed": input.random_seed,
        "stratify": input.stratify,
        "human_decisions": output.human_decisions,
    }
    save_json(artifact_dir / "split_manifest.json", split_manifest)
    save_json(artifact_dir / "audit.json", output.model_dump(mode="json"))
    logger.info(
        "Executed preprocessing for dataset %s as run %s (%d training, %d test rows).",
        input.dataset_id,
        execution_id,
        len(prepared.train_positions),
        len(prepared.test_positions),
    )
    return output


def transform_with_saved_pipeline(
    dataset_id: str,
    execution_id: str,
    feature_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Transform inference features with a saved training-fitted preprocessor."""
    _validate_dataset_id(dataset_id)
    if _RUN_ID_PATTERN.fullmatch(execution_id) is None:
        raise ValueError("Invalid preprocessing execution identifier.")
    execution_root = (
        Path(source_path(dataset_id).parent)
        / "preprocessing"
    )
    candidates = list(execution_root.glob(f"*/executions/{execution_id}"))
    if len(candidates) != 1:
        raise FileNotFoundError(f"Preprocessing execution {execution_id!r} was not found.")
    artifact_dir = candidates[0]
    manifest = load_json(artifact_dir / "split_manifest.json")
    expected_columns = manifest["input_feature_columns"]
    if list(feature_frame.columns) != expected_columns:
        raise ValueError(
            "Inference features must match the original feature columns and order."
        )
    dropped_columns = manifest["dropped_columns"]
    transformed_input = feature_frame.drop(columns=dropped_columns, errors="ignore")
    preprocessor = joblib.load(artifact_dir / "preprocessor.joblib")
    transformed = preprocessor.transform(transformed_input)
    return pd.DataFrame(
        transformed,
        columns=manifest["transformed_feature_names"],
        index=feature_frame.index,
    )

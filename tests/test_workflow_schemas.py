"""Tests for preprocessing and investigation schema contracts."""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from schemas.analytics_schema import (
    DatasetAnalyticsOutput,
    DatasetProfile,
)
from schemas.common_schema import TaskType
from schemas.investigation_schema import (
    InvestigationFinding,
    InvestigationInput,
    StructuredInvestigationResults,
)
from schemas.preprocessing_schema import (
    ColumnPreprocessingDecision,
    PreprocessingInput,
    PreprocessingOutput,
)


def _analytics_output() -> DatasetAnalyticsOutput:
    profile = DatasetProfile(
        row_count=3,
        column_count=2,
        duplicate_row_count=0,
        overall_missing_percentage=0.0,
        target_column="target",
        task_type=TaskType.BINARY_CLASSIFICATION,
        numeric_columns=["feature"],
        categorical_columns=["target"],
    )
    return DatasetAnalyticsOutput(
        dataset_id="dataset-1",
        dataset_profile=profile,
        column_analytics=[],
        anomaly_score=0.0,
        integrity_score=0.0,
        generated_at=datetime.now(timezone.utc),
    )


def test_investigation_schema_validates_diagram_fields():
    analytics = _analytics_output()
    finding = InvestigationFinding(
        finding="Outlier evidence",
        affected_columns=["feature"],
        affected_samples=[2],
        severity="medium",
        explanation="The sample was flagged by multiple detectors.",
    )
    results = StructuredInvestigationResults(
        dataset_id="dataset-1",
        agent_1_findings=[finding],
        agent_2_findings=[],
        overall_observations=["Review the outlier before training."],
        requires_human_review=True,
    )
    investigation_input = InvestigationInput(
        dataset_id="dataset-1",
        task_type="binary_classification",
        dataset_profile=analytics.dataset_profile,
        analytics_results=analytics,
        correlation_data={"feature": {"feature": 1.0}},
    )

    assert investigation_input.analytics_results.dataset_id == "dataset-1"
    assert results.agent_1_findings[0].severity == "medium"

    with pytest.raises(ValidationError):
        InvestigationFinding(
            finding="Invalid severity",
            affected_columns=[],
            affected_samples=[],
            severity="critical",
            explanation="Severity is constrained by the schema.",
        )


def test_preprocessing_schema_validates_diagram_fields():
    analytics = _analytics_output()
    investigation_results = StructuredInvestigationResults(
        dataset_id="dataset-1",
        agent_1_findings=[],
        agent_2_findings=[],
        overall_observations=[],
        requires_human_review=False,
    )
    preprocessing_input = PreprocessingInput(
        dataset_id="dataset-1",
        analytics_results=analytics,
        investigation_results=investigation_results,
    )
    decision = ColumnPreprocessingDecision(
        column_name="feature",
        missing_strategy=None,
        encoding_strategy=None,
        outlier_strategy="review",
        reason="Outlier investigation recommends review.",
        status="review_required",
    )
    preprocessing_output = PreprocessingOutput(
        dataset_id="dataset-1",
        processed_dataset_path="/data/processed.csv",
        column_decisions=[decision],
        transformed_columns=[],
        review_required_columns=["feature"],
    )

    assert preprocessing_input.analytics_results.dataset_id == "dataset-1"
    assert preprocessing_output.column_decisions[0].missing_strategy is None

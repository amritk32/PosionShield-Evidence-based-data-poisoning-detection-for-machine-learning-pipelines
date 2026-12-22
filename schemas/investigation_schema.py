"""Pydantic models for structured investigation inputs and findings."""

from typing import Literal

from pydantic import BaseModel

from schemas.analytics_schema import DatasetAnalyticsOutput, DatasetProfile


class InvestigationInput(BaseModel):
    dataset_id: str
    task_type: str
    dataset_profile: DatasetProfile
    analytics_results: DatasetAnalyticsOutput
    correlation_data: dict[str, dict[str, float]]


class InvestigationFinding(BaseModel):
    finding: str
    affected_columns: list[str]
    affected_samples: list[int]
    severity: Literal["low", "medium", "high"]
    explanation: str


class StructuredInvestigationResults(BaseModel):
    dataset_id: str
    agent_1_findings: list[InvestigationFinding]
    agent_2_findings: list[InvestigationFinding]
    overall_observations: list[str]
    requires_human_review: bool

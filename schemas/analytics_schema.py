"""Pydantic models for dataset profiling and analytics."""

from datetime import datetime

from pydantic import BaseModel, Field

from schemas.common_schema import ColumnType, ModuleStatus, TaskType


class DatasetAnalyticsInput(BaseModel):
    dataset_id: str
    target_column: str
    task_type: TaskType
    random_seed: int = 42


class NumericStats(BaseModel):
    mean: float
    std: float
    min: float
    q1: float
    median: float
    q3: float
    max: float


class ColumnAnalytics(BaseModel):
    column_name: str
    column_type: ColumnType
    missing_percentage: float = Field(ge=0, le=100)
    cardinality: int = Field(ge=0)
    skewness: float | None = None
    outlier_count: int = Field(default=0, ge=0)
    outlier_percentage: float = Field(default=0, ge=0, le=100)
    numeric_stats: NumericStats | None = None
    top_values: dict[str, int] = {}
    target_association: float | None = None


class DatasetProfile(BaseModel):
    row_count: int
    column_count: int
    duplicate_row_count: int
    overall_missing_percentage: float
    target_column: str
    task_type: TaskType
    class_distribution: dict[str, int] | None = None
    class_imbalance_ratio: float | None = None
    numeric_columns: list[str]
    categorical_columns: list[str]
    excluded_columns: list[str] = []
    columns_with_missing: list[str] = []
    columns_with_outliers: list[str] = []
    highly_skewed_columns: list[str] = []
    constant_columns: list[str] = []
    high_cardinality_columns: list[str] = []


class AnomalyEvidence(BaseModel):
    evidence_id: str
    column_name: str
    detector_name: str
    flagged_count: int = Field(ge=0)
    anomaly_score: float = Field(ge=0, le=1)
    sample_indices: list[int] = []


class IntegrityEvidence(BaseModel):
    evidence_id: str
    check_name: str
    column_name: str
    metric_value: float
    flagged_count: int = Field(ge=0)
    evidence_summary: str
    evidence_score: float = Field(default=0, ge=0, le=1)
    sample_indices: list[int] = []


class ModuleRunStatus(BaseModel):
    module_name: str
    status: ModuleStatus
    error_message: str | None = None


class DatasetAnalyticsOutput(BaseModel):
    dataset_id: str
    dataset_profile: DatasetProfile
    column_analytics: list[ColumnAnalytics]
    correlation_data: dict[str, dict[str, float]] = {}
    anomaly_evidence: list[AnomalyEvidence] = []
    integrity_evidence: list[IntegrityEvidence] = []
    anomaly_score: float = Field(ge=0, le=1)
    integrity_score: float = Field(ge=0, le=1)
    module_status: list[ModuleRunStatus] = []
    random_seed: int = 42
    generated_at: datetime

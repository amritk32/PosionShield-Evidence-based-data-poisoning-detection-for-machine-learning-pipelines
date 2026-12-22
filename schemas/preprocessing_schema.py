"""Pydantic models for preprocessing decisions and results."""

from typing import Any

from pydantic import BaseModel, Field

from schemas.analytics_schema import DatasetAnalyticsOutput
from schemas.common_schema import ColumnType, TaskType
from schemas.investigation_schema import StructuredInvestigationResults

DEFAULT_HIGH_SKEWNESS_THRESHOLD = 1.0
DEFAULT_SEVERE_SKEWNESS_THRESHOLD = 2.0
DEFAULT_OUTLIER_FRACTION_THRESHOLD = 0.05
DEFAULT_MISSING_CATEGORY_THRESHOLD = 0.10
DEFAULT_RARE_CATEGORY_FRACTION = 0.01
DEFAULT_RARE_CATEGORY_MIN_COUNT = 10
DEFAULT_HIGH_CARDINALITY_RATIO = 0.50
DEFAULT_NEAR_CONSTANT_DOMINANT_FRACTION = 0.99
DEFAULT_REDUNDANT_CORRELATION_THRESHOLD = 0.95
DEFAULT_ONE_HOT_MAX_CATEGORIES = 20
DEFAULT_TRANSFORM_MIN_ROWS = 30
DEFAULT_QUANTILE_TRANSFORM_MIN_ROWS = 100
DEFAULT_QUANTILE_TRANSFORM_N_QUANTILES = 1000


class PreprocessingThresholds(BaseModel):
    """Configurable thresholds used to generate preprocessing recommendations."""

    high_skewness_threshold: float = Field(
        default=DEFAULT_HIGH_SKEWNESS_THRESHOLD,
        ge=0,
    )
    severe_skewness_threshold: float = Field(
        default=DEFAULT_SEVERE_SKEWNESS_THRESHOLD,
        ge=0,
    )
    outlier_fraction_threshold: float = Field(
        default=DEFAULT_OUTLIER_FRACTION_THRESHOLD,
        ge=0,
        le=1,
    )
    missing_category_threshold: float = Field(
        default=DEFAULT_MISSING_CATEGORY_THRESHOLD,
        ge=0,
        le=1,
    )
    rare_category_fraction: float = Field(
        default=DEFAULT_RARE_CATEGORY_FRACTION,
        ge=0,
        le=1,
    )
    rare_category_min_count: int = Field(
        default=DEFAULT_RARE_CATEGORY_MIN_COUNT,
        ge=1,
    )
    high_cardinality_ratio: float = Field(
        default=DEFAULT_HIGH_CARDINALITY_RATIO,
        ge=0,
        le=1,
    )
    near_constant_dominant_fraction: float = Field(
        default=DEFAULT_NEAR_CONSTANT_DOMINANT_FRACTION,
        ge=0,
        le=1,
    )
    redundant_correlation_threshold: float = Field(
        default=DEFAULT_REDUNDANT_CORRELATION_THRESHOLD,
        ge=0,
        le=1,
    )
    one_hot_max_categories: int = Field(
        default=DEFAULT_ONE_HOT_MAX_CATEGORIES,
        ge=2,
    )
    transform_min_rows: int = Field(default=DEFAULT_TRANSFORM_MIN_ROWS, ge=3)
    quantile_transform_min_rows: int = Field(
        default=DEFAULT_QUANTILE_TRANSFORM_MIN_ROWS,
        ge=3,
    )
    quantile_transform_n_quantiles: int = Field(
        default=DEFAULT_QUANTILE_TRANSFORM_N_QUANTILES,
        ge=2,
    )


class PreprocessingInput(BaseModel):
    dataset_id: str
    analytics_results: DatasetAnalyticsOutput | None = None
    investigation_results: StructuredInvestigationResults | None = None
    thresholds: PreprocessingThresholds = Field(
        default_factory=PreprocessingThresholds
    )


class PreprocessingColumnAnalysis(BaseModel):
    """Validated statistics and review signals for one feature column."""

    column_name: str
    column_type: ColumnType
    numeric_storage: bool = False
    row_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    missing_percentage: float = Field(ge=0, le=100)
    cardinality: int = Field(ge=0)
    unique_value_ratio: float = Field(ge=0, le=1)
    mean: float | None = None
    median: float | None = None
    standard_deviation: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    q1: float | None = None
    q3: float | None = None
    iqr: float | None = None
    skewness: float | None = None
    zero_percentage: float | None = None
    negative_percentage: float | None = None
    outlier_count: int = Field(default=0, ge=0)
    outlier_percentage: float = Field(default=0, ge=0, le=100)
    most_frequent_category: str | None = None
    category_frequencies: dict[str, int] = Field(default_factory=dict)
    rare_category_count: int = Field(default=0, ge=0)
    rare_category_value_count: int = Field(default=0, ge=0)
    potential_identifier: bool = False
    constant: bool = False
    near_constant: bool = False
    potentially_redundant_with: list[str] = Field(default_factory=list)
    transformation_eligibility: dict[str, bool] = Field(default_factory=dict)
    requires_human_review: bool = False


class ColumnPreprocessingDecision(BaseModel):
    column_name: str
    missing_strategy: str | None
    encoding_strategy: str | None
    outlier_strategy: str | None
    reason: str
    status: str
    numerical_transform: str | None = None
    scaling_strategy: str | None = None
    drop_column: bool = False
    ordinal_categories: list[list[str]] | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    human_approval_required: bool = False
    manual_override: bool = False
    manual_override_reason: str | None = None


class AppliedTransformation(BaseModel):
    """Transformation parameters actually fitted and applied to a column."""

    column_name: str
    operations: list[str]
    parameters: dict[str, Any] = Field(default_factory=dict)


class PreprocessingOutput(BaseModel):
    dataset_id: str
    target_column: str | None = None
    task_type: TaskType | None = None
    thresholds: PreprocessingThresholds | None = None
    original_dataset_path: str | None = None
    processed_dataset_path: str | None = None
    column_analyses: list[PreprocessingColumnAnalysis] = Field(default_factory=list)
    column_decisions: list[ColumnPreprocessingDecision] = Field(default_factory=list)
    transformed_columns: list[str] = Field(default_factory=list)
    review_required_columns: list[str] = Field(default_factory=list)
    applied_transformations: list[AppliedTransformation] = Field(default_factory=list)
    human_decisions: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    execution_status: str = "configured"
    configuration_id: str | None = None
    execution_id: str | None = None
    train_dataset_path: str | None = None
    test_dataset_path: str | None = None
    fitted_pipeline_path: str | None = None
    train_row_count: int | None = Field(default=None, ge=0)
    test_row_count: int | None = Field(default=None, ge=0)
    fit_scope: str | None = None


class PreprocessingExecutionInput(BaseModel):
    """Human-approved preprocessing decisions and deterministic split settings."""

    dataset_id: str
    configuration_id: str
    column_decisions: list[ColumnPreprocessingDecision]
    test_size: float = Field(default=0.2, gt=0, lt=1)
    random_seed: int = 42
    stratify: bool = True

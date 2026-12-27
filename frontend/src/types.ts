export type TaskType =
  | "binary_classification"
  | "multiclass_classification"
  | "regression";

export interface DatasetInfo {
  dataset_id: string;
  dataset_name: string;
  file_name: string;
  row_count: number;
  column_count: number;
  column_names: string[];
  checksum: string;
  uploaded_at: string;
}

export interface DatasetUploadResponse {
  is_valid: boolean;
  dataset: DatasetInfo | null;
  errors: string[];
  warnings: string[];
}

export interface NumericStats {
  mean: number;
  std: number;
  min: number;
  q1: number;
  median: number;
  q3: number;
  max: number;
}

export interface ColumnAnalytics {
  column_name: string;
  column_type: string;
  missing_percentage: number;
  cardinality: number;
  skewness: number | null;
  outlier_count: number;
  outlier_percentage: number;
  numeric_stats: NumericStats | null;
  top_values: Record<string, number>;
  target_association: number | null;
}

export interface DatasetProfile {
  row_count: number;
  column_count: number;
  duplicate_row_count: number;
  overall_missing_percentage: number;
  target_column: string;
  task_type: TaskType;
  class_distribution: Record<string, number> | null;
  class_imbalance_ratio: number | null;
  numeric_columns: string[];
  categorical_columns: string[];
  excluded_columns: string[];
  columns_with_missing: string[];
  columns_with_outliers: string[];
  highly_skewed_columns: string[];
  constant_columns: string[];
  high_cardinality_columns: string[];
}

export interface AnomalyEvidence {
  evidence_id: string;
  column_name: string;
  detector_name: string;
  flagged_count: number;
  anomaly_score: number;
  sample_indices: number[];
}

export interface IntegrityEvidence {
  evidence_id: string;
  check_name: string;
  column_name: string;
  metric_value: number;
  flagged_count: number;
  evidence_summary: string;
  evidence_score: number;
  sample_indices: number[];
}

export interface ModuleRunStatus {
  module_name: string;
  status: "success" | "failed" | "skipped";
  error_message: string | null;
}

export interface AnalyticsOutput {
  dataset_id: string;
  dataset_profile: DatasetProfile;
  column_analytics: ColumnAnalytics[];
  correlation_data: Record<string, Record<string, number>>;
  anomaly_evidence: AnomalyEvidence[];
  integrity_evidence: IntegrityEvidence[];
  anomaly_score: number;
  integrity_score: number;
  module_status: ModuleRunStatus[];
  random_seed: number;
  generated_at: string;
}

export type DecisionStatus = "pending" | "approved" | "rejected";

export interface ColumnDecision {
  column_name: string;
  missing_strategy: string | null;
  encoding_strategy: string | null;
  outlier_strategy: string | null;
  reason: string;
  status: DecisionStatus;
  numerical_transform: string | null;
  scaling_strategy: string | null;
  drop_column: boolean;
  ordinal_categories: string[][] | null;
  parameters: Record<string, string | number | boolean>;
  human_approval_required: boolean;
  manual_override: boolean;
  manual_override_reason: string | null;
}

export interface PreprocessingAnalysis {
  column_name: string;
  column_type: string;
  numeric_storage: boolean;
  row_count: number;
  missing_count: number;
  missing_percentage: number;
  cardinality: number;
  unique_value_ratio: number;
  mean: number | null;
  median: number | null;
  standard_deviation: number | null;
  minimum: number | null;
  maximum: number | null;
  q1: number | null;
  q3: number | null;
  iqr: number | null;
  skewness: number | null;
  zero_percentage: number | null;
  negative_percentage: number | null;
  outlier_count: number;
  outlier_percentage: number;
  most_frequent_category: string | null;
  category_frequencies: Record<string, number>;
  rare_category_count: number;
  rare_category_value_count: number;
  potential_identifier: boolean;
  constant: boolean;
  near_constant: boolean;
  potentially_redundant_with: string[];
  transformation_eligibility: Record<string, boolean>;
  requires_human_review: boolean;
}

export interface PreprocessingOutput {
  dataset_id: string;
  target_column: string | null;
  task_type: TaskType | null;
  original_dataset_path: string | null;
  processed_dataset_path: string | null;
  column_analyses: PreprocessingAnalysis[];
  column_decisions: ColumnDecision[];
  transformed_columns: string[];
  review_required_columns: string[];
  applied_transformations: {
    column_name: string;
    operations: string[];
    parameters: Record<string, unknown>;
  }[];
  human_decisions: Record<string, string>;
  warnings: string[];
  execution_status: string;
  configuration_id: string | null;
  execution_id: string | null;
  train_dataset_path: string | null;
  test_dataset_path: string | null;
  fitted_pipeline_path: string | null;
  train_row_count: number | null;
  test_row_count: number | null;
  fit_scope: string | null;
}

export interface ApiErrorPayload {
  detail?: string | { msg?: string }[] | null;
  errors?: string[];
}

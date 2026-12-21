"""Coordinate deterministic profiling, anomaly detectors, and integrity checks."""

import logging
from datetime import datetime, timezone
from typing import Callable

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from common.exceptions import InvalidDatasetError, ModuleSkipped
from common.json_io import save_json
from common.paths import analytics_path
from data_ingestion.service import (
    get_dataset_info,
    load_dataset,
    validate_target,
)
from data_profiling_and_analytics.detectors import (
    dbscan,
    distribution_shift,
    isolation_forest,
    iqr,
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
from data_profiling_and_analytics.profiler import (
    compute_correlation_matrix,
    get_feature_columns,
    profile_dataset,
)
from schemas.analytics_schema import (
    AnomalyEvidence,
    ColumnAnalytics,
    DatasetAnalyticsInput,
    DatasetAnalyticsOutput,
    DatasetProfile,
    IntegrityEvidence,
    ModuleRunStatus,
)
from schemas.common_schema import ModuleStatus

logger = logging.getLogger(__name__)

MIN_IQR_COLUMNS_FOR_ROW_FLAG = 2

Detector = Callable[
    [pd.DataFrame, list[str], DatasetAnalyticsInput],
    list[AnomalyEvidence],
]
IntegrityCheck = Callable[
    [
        pd.DataFrame,
        list[str],
        DatasetProfile,
        list[ColumnAnalytics],
        dict[str, dict[str, float]],
        DatasetAnalyticsInput,
    ],
    list[IntegrityEvidence],
]

DETECTORS: dict[str, Detector] = {
    "iqr": iqr.run,
    "isolation_forest": isolation_forest.run,
    "lof": lof.run,
    "kmeans": kmeans.run,
    "dbscan": dbscan.run,
    "distribution_shift": distribution_shift.run,
}

CHECKS: dict[str, IntegrityCheck] = {
    "label_consistency": label_consistency.run,
    "confident_learning": confident_learning.run,
    "feature_target": feature_target.run,
    "correlation_check": correlation_check.run,
    "duplicate_conflicts": duplicate_conflicts.run,
}

_ROW_LEVEL_DETECTORS = {"iqr", "isolation_forest", "lof", "kmeans", "dbscan"}


def _run_detector(
    name: str,
    detector: Detector,
    df: pd.DataFrame,
    feature_cols: list[str],
    input: DatasetAnalyticsInput,
) -> tuple[list[AnomalyEvidence], ModuleRunStatus]:
    """Run one detector while isolating its status and failure."""
    try:
        evidence = detector(df, feature_cols, input)
    except ModuleSkipped as exc:
        return [], ModuleRunStatus(
            module_name=name,
            status=ModuleStatus.SKIPPED,
            error_message=exc.reason,
        )
    except Exception as exc:
        logger.exception("Detector %s failed.", name)
        return [], ModuleRunStatus(
            module_name=name,
            status=ModuleStatus.FAILED,
            error_message=str(exc),
        )
    return evidence, ModuleRunStatus(
        module_name=name,
        status=ModuleStatus.SUCCESS,
    )


def _run_check(
    name: str,
    check: IntegrityCheck,
    df: pd.DataFrame,
    feature_cols: list[str],
    profile: DatasetProfile,
    column_analytics: list[ColumnAnalytics],
    correlation_data: dict[str, dict[str, float]],
    input: DatasetAnalyticsInput,
) -> tuple[list[IntegrityEvidence], ModuleRunStatus]:
    """Run one integrity check while isolating its status and failure."""
    try:
        evidence = check(
            df,
            feature_cols,
            profile,
            column_analytics,
            correlation_data,
            input,
        )
    except ModuleSkipped as exc:
        return [], ModuleRunStatus(
            module_name=name,
            status=ModuleStatus.SKIPPED,
            error_message=exc.reason,
        )
    except Exception as exc:
        logger.exception("Integrity check %s failed.", name)
        return [], ModuleRunStatus(
            module_name=name,
            status=ModuleStatus.FAILED,
            error_message=str(exc),
        )
    return evidence, ModuleRunStatus(
        module_name=name,
        status=ModuleStatus.SUCCESS,
    )


def calculate_anomaly_score(
    row_count: int,
    evidence_by_detector: dict[str, list[AnomalyEvidence]],
    module_status: list[ModuleRunStatus],
) -> float:
    """Score rows flagged by at least two successful row-level detectors."""
    successful = {
        status.module_name
        for status in module_status
        if status.status == ModuleStatus.SUCCESS
        and status.module_name in _ROW_LEVEL_DETECTORS
    }
    if row_count <= 0 or len(successful) < 2:
        return 0.0

    detector_flags: list[set[int]] = []
    for detector_name in sorted(successful):
        flagged_rows: set[int] = set()
        detector_evidence = evidence_by_detector.get(detector_name, [])
        if detector_name == "iqr":
            flagged_columns_by_row: dict[int, set[str]] = {}
            for evidence in detector_evidence:
                for position in evidence.sample_indices:
                    flagged_columns_by_row.setdefault(position, set()).add(
                        evidence.column_name
                    )
            flagged_rows = {
                position
                for position, columns in flagged_columns_by_row.items()
                if len(columns) >= MIN_IQR_COLUMNS_FOR_ROW_FLAG
            }
        else:
            for evidence in detector_evidence:
                flagged_rows.update(evidence.sample_indices)
        detector_flags.append(flagged_rows)

    at_least_two = sum(
        sum(position in flags for flags in detector_flags) >= 2
        for position in range(row_count)
    )
    return float(min(1.0, max(0.0, at_least_two / row_count)))


def calculate_integrity_score(evidence: list[IntegrityEvidence]) -> float:
    """Return the largest integrity evidence score, or zero when absent."""
    if not evidence:
        return 0.0
    return float(max(item.evidence_score for item in evidence))


def run_analytics(input: DatasetAnalyticsInput) -> DatasetAnalyticsOutput:
    """Run the deterministic analytics engine and persist its output."""
    df = load_dataset(input.dataset_id).reset_index(drop=True)
    dataset_info = get_dataset_info(input.dataset_id)
    target_errors = validate_target(dataset_info, input.target_column)
    if target_errors:
        raise InvalidDatasetError("; ".join(target_errors))

    column_analytics, profile = profile_dataset(df, input)
    feature_cols = get_feature_columns(df, profile)

    numeric_columns = list(profile.numeric_columns)
    if (
        input.target_column in df.columns
        and is_numeric_dtype(df[input.target_column].dtype)
        and not is_bool_dtype(df[input.target_column].dtype)
        and input.target_column not in numeric_columns
    ):
        numeric_columns.append(input.target_column)
    correlation_data = compute_correlation_matrix(df, numeric_columns)

    anomaly_evidence: list[AnomalyEvidence] = []
    integrity_evidence: list[IntegrityEvidence] = []
    module_status: list[ModuleRunStatus] = []
    evidence_by_detector: dict[str, list[AnomalyEvidence]] = {}

    for name, detector in DETECTORS.items():
        evidence, status = _run_detector(name, detector, df, feature_cols, input)
        evidence_by_detector[name] = evidence
        anomaly_evidence.extend(evidence)
        module_status.append(status)

    for name, check in CHECKS.items():
        evidence, status = _run_check(
            name,
            check,
            df,
            feature_cols,
            profile,
            column_analytics,
            correlation_data,
            input,
        )
        integrity_evidence.extend(evidence)
        module_status.append(status)

    output = DatasetAnalyticsOutput(
        dataset_id=input.dataset_id,
        dataset_profile=profile,
        column_analytics=column_analytics,
        correlation_data=correlation_data,
        anomaly_evidence=anomaly_evidence,
        integrity_evidence=integrity_evidence,
        anomaly_score=calculate_anomaly_score(
            len(df.index),
            evidence_by_detector,
            module_status,
        ),
        integrity_score=calculate_integrity_score(integrity_evidence),
        module_status=module_status,
        random_seed=input.random_seed,
        generated_at=datetime.now(timezone.utc),
    )
    save_json(analytics_path(input.dataset_id), output.model_dump(mode="json"))
    return output


def _anomaly_digest(
    evidence: list[AnomalyEvidence],
    limit: int,
) -> list[dict[str, object]]:
    """Create a compact digest of anomaly evidence without row contents."""
    selected = sorted(
        evidence,
        key=lambda item: (-item.anomaly_score, -item.flagged_count, item.evidence_id),
    )[:limit]
    return [
        {
            "evidence_id": item.evidence_id,
            "detector_name": item.detector_name,
            "column_name": item.column_name,
            "flagged_count": int(item.flagged_count),
            "total_flagged_count": int(item.flagged_count),
            "score": float(item.anomaly_score),
            "sample_row_positions": [
                int(position) for position in item.sample_indices[:10]
            ],
        }
        for item in selected
    ]


def _integrity_digest(
    evidence: list[IntegrityEvidence],
    limit: int,
) -> list[dict[str, object]]:
    """Create a compact digest of integrity evidence without row contents."""
    selected = sorted(
        evidence,
        key=lambda item: (-item.evidence_score, -item.flagged_count, item.evidence_id),
    )[:limit]
    return [
        {
            "evidence_id": item.evidence_id,
            "check_name": item.check_name,
            "column_name": item.column_name,
            "flagged_count": int(item.flagged_count),
            "total_flagged_count": int(item.flagged_count),
            "score": float(item.evidence_score),
            "evidence_summary": item.evidence_summary,
            "sample_row_positions": [
                int(position) for position in item.sample_indices[:10]
            ],
        }
        for item in selected
    ]


def _status_digest(status: ModuleRunStatus) -> dict[str, object]:
    """Keep statuses and safe skip reasons without exposing failure payloads."""
    digest: dict[str, object] = {
        "module_name": status.module_name,
        "status": status.status.value,
    }
    if status.status == ModuleStatus.SKIPPED and status.error_message:
        digest["reason"] = status.error_message
    return digest


def summarize_for_agents(
    output: DatasetAnalyticsOutput,
    top_n: int = 5,
) -> dict[str, object]:
    """Build a bounded, value-free digest for downstream interpretation agents."""
    limit = min(max(int(top_n), 0), 10)
    profile = output.dataset_profile
    class_distribution = profile.class_distribution
    return {
        "dataset_id": output.dataset_id,
        "profile_highlights": {
            "row_count": int(profile.row_count),
            "column_count": int(profile.column_count),
            "duplicate_row_count": int(profile.duplicate_row_count),
            "overall_missing_percentage": float(profile.overall_missing_percentage),
            "target_column": profile.target_column,
            "task_type": profile.task_type.value,
            "class_count": len(class_distribution) if class_distribution is not None else None,
            "class_imbalance_ratio": profile.class_imbalance_ratio,
            "numeric_columns": profile.numeric_columns[:10],
            "categorical_columns": profile.categorical_columns[:10],
            "columns_with_missing": profile.columns_with_missing[:10],
            "columns_with_outliers": profile.columns_with_outliers[:10],
            "highly_skewed_columns": profile.highly_skewed_columns[:10],
            "excluded_columns": profile.excluded_columns[:10],
        },
        "scores": {
            "anomaly_score": float(output.anomaly_score),
            "integrity_score": float(output.integrity_score),
        },
        "module_status": [_status_digest(status) for status in output.module_status],
        "anomaly_evidence": _anomaly_digest(output.anomaly_evidence, limit),
        "integrity_evidence": _integrity_digest(output.integrity_evidence, limit),
    }

"""Deterministic, evidence-based preprocessing strategy recommendations."""

from schemas.analytics_schema import DatasetAnalyticsOutput
from schemas.common_schema import ColumnType
from schemas.investigation_schema import StructuredInvestigationResults
from schemas.preprocessing_schema import (
    ColumnPreprocessingDecision,
    PreprocessingColumnAnalysis,
    PreprocessingThresholds,
)

DEFAULT_CATEGORY_MISSING_TOKEN = "__MISSING__"
RETAIN_OUTLIERS_STRATEGY = "retain_flagged_values"


def _investigation_columns(
    investigation: StructuredInvestigationResults,
) -> set[str]:
    return {
        column
        for finding in [*investigation.agent_1_findings, *investigation.agent_2_findings]
        for column in finding.affected_columns
    }


def generate_recommendations(
    analyses: list[PreprocessingColumnAnalysis],
    thresholds: PreprocessingThresholds,
    analytics: DatasetAnalyticsOutput,
    investigation: StructuredInvestigationResults,
) -> list[ColumnPreprocessingDecision]:
    """Recommend strategies without applying them or dropping data."""
    suspicious_columns = _investigation_columns(investigation)
    flagged_columns = {
        item.column_name
        for item in analytics.anomaly_evidence
        if item.flagged_count > 0
    }
    decisions: list[ColumnPreprocessingDecision] = []

    for item in analyses:
        column = item.column_name
        is_numeric = item.numeric_storage
        missing_strategy: str | None = None
        encoding_strategy: str | None = None
        numerical_transform: str | None = None
        scaling_strategy: str | None = None
        outlier_strategy: str | None = None
        drop_column = False
        parameters: dict[str, object] = {}
        if not is_numeric:
            parameters.update(
                {
                    "rare_category_fraction": thresholds.rare_category_fraction,
                    "rare_category_min_count": thresholds.rare_category_min_count,
                }
            )
        reasons: list[str] = []

        if item.missing_count:
            if is_numeric:
                if item.mean is None or item.median is None:
                    missing_strategy = "constant"
                    parameters["missing_fill_value"] = 0.0
                    reasons.append(
                        "No finite training observations are available, so a "
                        "constant fallback is recommended."
                    )
                elif (
                    abs(item.skewness or 0.0) >= thresholds.high_skewness_threshold
                    or item.outlier_percentage / 100
                    >= thresholds.outlier_fraction_threshold
                ):
                    missing_strategy = "median"
                    reasons.append(
                        "Median imputation is less sensitive to the observed skew "
                        "or IQR outlier fraction."
                    )
                else:
                    missing_strategy = "mean"
                    reasons.append(
                        "Mean imputation is suitable because the observed numeric "
                        "distribution is not strongly skewed and has a low IQR "
                        "outlier fraction."
                    )
            elif (
                item.missing_percentage / 100
                >= thresholds.missing_category_threshold
            ):
                missing_strategy = "missing_category"
                parameters["missing_fill_value"] = DEFAULT_CATEGORY_MISSING_TOKEN
                reasons.append(
                    "A missing-category token preserves information because the "
                    "missing fraction is above the configured threshold."
                )
            else:
                missing_strategy = "most_frequent"
                reasons.append(
                    "Most-frequent imputation is recommended for the low "
                    "categorical missing fraction."
                )

        if item.potential_identifier:
            drop_column = True
            reasons.append(
                "The column has identifier-like cardinality; dropping is only a "
                "pending recommendation and requires explicit approval."
            )
        elif item.constant:
            drop_column = True
            reasons.append(
                "The feature is constant in the observed dataset; dropping is "
                "pending and requires explicit approval."
            )
        elif is_numeric:
            if item.transformation_eligibility:
                has_material_skew = (
                    item.skewness is not None
                    and abs(item.skewness) >= thresholds.high_skewness_threshold
                    and item.outlier_count > 0
                )
                if has_material_skew:
                    eligible = item.transformation_eligibility
                    if (
                        abs(item.skewness or 0.0)
                        >= thresholds.severe_skewness_threshold
                        and eligible.get("quantile", False)
                    ):
                        numerical_transform = "quantile"
                        parameters["quantile_transform_n_quantiles"] = (
                            thresholds.quantile_transform_n_quantiles
                        )
                        reasons.append(
                            "Quantile transformation is considered because the "
                            "feature has severe skew, enough observations, and "
                            "observed IQR outliers."
                        )
                    elif eligible.get("box_cox", False):
                        numerical_transform = "box_cox"
                        reasons.append(
                            "Box-Cox is eligible because observed values are "
                            "strictly positive and skew is accompanied by IQR "
                            "outliers."
                        )
                    elif eligible.get("log1p", False) and (item.minimum or 0) >= 0:
                        numerical_transform = "log1p"
                        reasons.append(
                            "Log1p is eligible on non-negative values and the "
                            "skew is accompanied by IQR outliers."
                        )
                    elif eligible.get("yeo_johnson", False):
                        numerical_transform = "yeo_johnson"
                        reasons.append(
                            "Yeo-Johnson supports the observed value domain and is "
                            "considered because skew co-occurs with IQR outliers."
                        )

            outlier_fraction = item.outlier_percentage / 100
            if item.outlier_count:
                outlier_strategy = RETAIN_OUTLIERS_STRATEGY
                reasons.append(
                    f"{item.outlier_count} IQR outlier(s) will be retained; "
                    "preprocessing will not remove suspicious samples."
                )
            if (
                item.minimum is not None
                and item.maximum is not None
                and item.minimum >= 0
                and item.maximum <= 1
                and outlier_fraction < thresholds.outlier_fraction_threshold
            ):
                scaling_strategy = "min_max"
                reasons.append("Values are already bounded in [0, 1].")
            elif outlier_fraction >= thresholds.outlier_fraction_threshold:
                scaling_strategy = "robust"
                reasons.append(
                    "Robust scaling is selected because the IQR outlier fraction "
                    "meets the configured threshold."
                )
            elif (
                item.skewness is not None
                and abs(item.skewness) >= thresholds.high_skewness_threshold
                and item.outlier_count > 0
            ):
                scaling_strategy = "robust"
                reasons.append(
                    "Robust scaling is selected because skew co-occurs with IQR "
                    "outliers; this does not remove outlier rows."
                )
            else:
                scaling_strategy = "standard"
                reasons.append(
                    "Standard scaling is suitable for the observed distribution "
                    "with no substantial IQR outlier fraction."
                )
        elif item.column_type == ColumnType.DATETIME:
            reasons.append(
                "Datetime columns need explicit temporal feature engineering; "
                "no automatic categorical encoding is recommended."
            )
        else:
            if item.missing_count and missing_strategy is None:
                missing_strategy = "most_frequent"
            if not item.potential_identifier:
                encoding_strategy = (
                    "one_hot_group_rare"
                    if item.cardinality > thresholds.one_hot_max_categories
                    or item.rare_category_count > 0
                    else "one_hot"
                )
                reasons.append(
                    "One-hot encoding avoids imposing an artificial order on "
                    "nominal categories; infrequent categories are grouped when "
                    "their counts meet the configured rarity rule."
                )
            else:
                reasons.append(
                    "Automatic ordinal encoding is not justified because no "
                    "semantic category ordering was supplied."
                )

        needs_human_review = bool(
            item.requires_human_review
            or item.missing_percentage >= 50
            or item.potentially_redundant_with
            or column in suspicious_columns
            or column in flagged_columns
        )
        if item.potentially_redundant_with:
            related = ", ".join(item.potentially_redundant_with)
            reasons.append(
                f"Potentially redundant with {related} at or above the configured "
                "correlation threshold; review before dropping either feature."
            )
        if column in suspicious_columns or column in flagged_columns:
            reasons.append(
                "Analytics or investigation evidence references this feature; "
                "flagged rows and values will be retained pending human review."
            )
        if needs_human_review:
            reasons.append("Human review is required before applying this recommendation.")

        decisions.append(
            ColumnPreprocessingDecision(
                column_name=column,
                missing_strategy=missing_strategy,
                encoding_strategy=encoding_strategy,
                outlier_strategy=outlier_strategy,
                numerical_transform=numerical_transform,
                scaling_strategy=scaling_strategy,
                drop_column=drop_column,
                reason=" ".join(reasons) or "No preprocessing change is recommended.",
                status="pending",
                parameters=parameters,
                human_approval_required=needs_human_review,
            )
        )
    return decisions

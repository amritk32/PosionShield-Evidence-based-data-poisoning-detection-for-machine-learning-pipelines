"""Leakage-safe preprocessing and model-training interfaces."""

import math
from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

from schemas.common_schema import TaskType
from schemas.preprocessing_schema import (
    AppliedTransformation,
    ColumnPreprocessingDecision,
    PreprocessingColumnAnalysis,
    PreprocessingThresholds,
)

_CLASSIFICATION_TASKS = {
    TaskType.BINARY_CLASSIFICATION,
    TaskType.MULTICLASS_CLASSIFICATION,
}
ALLOWED_DECISION_STATUSES = {"pending", "approved", "rejected"}
NUMERIC_SCALERS = {
    "standard": StandardScaler,
    "robust": RobustScaler,
    "min_max": MinMaxScaler,
}
NUMERIC_TRANSFORMS = {"log1p", "yeo_johnson", "box_cox", "quantile"}


@dataclass
class PreparedTrainingData:
    """Train/test arrays and the preprocessor fitted only on training rows."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    fitted_preprocessor: ColumnTransformer
    train_positions: np.ndarray
    test_positions: np.ndarray
    applied_transformations: list[AppliedTransformation]


def _as_strings(values: np.ndarray) -> np.ndarray:
    return values.astype(str)


def _replace_nonfinite(values: np.ndarray) -> np.ndarray:
    numeric = np.asarray(values, dtype=np.float64).copy()
    numeric[~np.isfinite(numeric)] = np.nan
    return numeric


def _positive_integer_parameter(
    decision: ColumnPreprocessingDecision,
    name: str,
    default: int,
    minimum: int = 1,
) -> int:
    value = decision.parameters.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"Preprocessing parameter {name!r} must be an integer.")
    if int(value) < minimum:
        raise ValueError(
            f"Preprocessing parameter {name!r} must be at least {minimum}."
        )
    return int(value)


def _fraction_parameter(
    decision: ColumnPreprocessingDecision,
    name: str,
    default: float,
) -> float:
    value = decision.parameters.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Preprocessing parameter {name!r} must be numeric.")
    result = float(value)
    if not 0 <= result <= 1:
        raise ValueError(f"Preprocessing parameter {name!r} must be in [0, 1].")
    return result


def _numeric_pipeline(
    decision: ColumnPreprocessingDecision,
    train_row_count: int,
    thresholds: PreprocessingThresholds,
    random_seed: int,
) -> Pipeline:
    steps: list[tuple[str, object]] = [
        (
            "sanitize",
            FunctionTransformer(
                _replace_nonfinite,
                feature_names_out="one-to-one",
                validate=False,
            ),
        )
    ]
    strategy = decision.missing_strategy
    if strategy in {"mean", "median", "constant"}:
        imputer_args: dict[str, object] = {"strategy": strategy}
        if strategy == "constant":
            imputer_args["fill_value"] = decision.parameters.get(
                "missing_fill_value",
                0.0,
            )
        steps.append(("imputer", SimpleImputer(**imputer_args)))
    elif strategy == "most_frequent":
        steps.append(("imputer", SimpleImputer(strategy="most_frequent")))
    elif strategy not in {None}:
        raise ValueError(f"Unsupported numeric missing strategy: {strategy!r}.")

    numerical_transform = decision.numerical_transform
    if numerical_transform is not None:
        if numerical_transform not in NUMERIC_TRANSFORMS:
            raise ValueError(
                f"Unsupported numerical transformation: {numerical_transform!r}."
            )
        if numerical_transform == "log1p":
            steps.append(
                (
                    "power",
                    FunctionTransformer(
                        np.log1p,
                        inverse_func=np.expm1,
                        feature_names_out="one-to-one",
                        validate=False,
                    ),
                )
            )
        elif numerical_transform in {"yeo_johnson", "box_cox"}:
            method = "yeo-johnson" if numerical_transform == "yeo_johnson" else "box-cox"
            steps.append(
                (
                    "power",
                    PowerTransformer(method=method, standardize=False),
                )
            )
        else:
            requested_quantiles = _positive_integer_parameter(
                decision,
                "quantile_transform_n_quantiles",
                thresholds.quantile_transform_n_quantiles,
                minimum=2,
            )
            steps.append(
                (
                    "power",
                    QuantileTransformer(
                        n_quantiles=min(
                            requested_quantiles,
                            max(2, train_row_count),
                        ),
                        output_distribution="normal",
                        random_state=random_seed,
                    ),
                )
            )

    if decision.scaling_strategy is not None:
        try:
            scaler = NUMERIC_SCALERS[decision.scaling_strategy]()
        except KeyError as exc:
            raise ValueError(
                f"Unsupported scaling strategy: {decision.scaling_strategy!r}."
            ) from exc
        steps.append(("scaler", scaler))
    if not steps:
        return Pipeline([("passthrough", FunctionTransformer(validate=False))])
    return Pipeline(steps)


def _categorical_pipeline(
    decision: ColumnPreprocessingDecision,
    train_row_count: int,
    thresholds: PreprocessingThresholds,
) -> Pipeline:
    steps: list[tuple[str, object]] = []
    strategy = decision.missing_strategy
    if strategy in {"most_frequent", "missing_category", "constant"}:
        fill_value = decision.parameters.get("missing_fill_value", "__MISSING__")
        imputer_args: dict[str, object] = {"strategy": "most_frequent"}
        if strategy in {"missing_category", "constant"}:
            imputer_args = {"strategy": "constant", "fill_value": fill_value}
        steps.append(("imputer", SimpleImputer(**imputer_args)))
    elif strategy is not None:
        raise ValueError(f"Unsupported categorical missing strategy: {strategy!r}.")

    encoding = decision.encoding_strategy
    if encoding == "ordinal" and (
        not decision.manual_override or not decision.manual_override_reason
    ):
        raise ValueError(
            "Ordinal encoding requires a justified manual override."
        )
    if encoding in {"one_hot", "one_hot_group_rare"}:
        rare_category_min_count = _positive_integer_parameter(
            decision,
            "rare_category_min_count",
            thresholds.rare_category_min_count,
        )
        rare_category_fraction = _fraction_parameter(
            decision,
            "rare_category_fraction",
            thresholds.rare_category_fraction,
        )
        steps.extend(
            [
                (
                    "stringify",
                    FunctionTransformer(
                        _as_strings,
                        feature_names_out="one-to-one",
                        validate=False,
                    ),
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        min_frequency=(
                            max(
                                rare_category_min_count,
                                int(
                                    ceil(
                                        train_row_count
                                        * rare_category_fraction
                                    )
                                ),
                            )
                            if encoding == "one_hot_group_rare"
                            else None
                        ),
                        sparse_output=False,
                    ),
                ),
            ]
        )
    elif encoding == "ordinal":
        if not decision.ordinal_categories:
            raise ValueError(
                "Ordinal encoding requires explicit ordered ordinal_categories."
            )
        steps.extend(
            [
                (
                    "stringify",
                    FunctionTransformer(
                        _as_strings,
                        feature_names_out="one-to-one",
                        validate=False,
                    ),
                ),
                (
                    "encoder",
                    OrdinalEncoder(
                        categories=decision.ordinal_categories,
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
            ]
        )
    elif encoding is not None:
        raise ValueError(f"Unsupported categorical encoding: {encoding!r}.")
    if not steps:
        return Pipeline([("passthrough", FunctionTransformer(validate=False))])
    return Pipeline(steps)


def build_preprocessing_pipeline(
    feature_frame: pd.DataFrame,
    decisions: list[ColumnPreprocessingDecision],
    analyses: list[PreprocessingColumnAnalysis],
    thresholds: PreprocessingThresholds,
    training_row_count: int,
    random_seed: int = 0,
) -> tuple[ColumnTransformer, list[str]]:
    """Build transformations for approved columns; pending columns pass through."""
    decision_by_column = {item.column_name: item for item in decisions}
    analysis_by_column = {item.column_name: item for item in analyses}
    if len(decision_by_column) != len(decisions):
        raise ValueError("Preprocessing decisions contain duplicate column names.")
    if set(decision_by_column) != set(feature_frame.columns):
        raise ValueError(
            "Exactly one preprocessing decision is required for every feature column."
        )

    dropped_columns: list[str] = []
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    for column in feature_frame.columns:
        decision = decision_by_column[str(column)]
        if decision.status not in ALLOWED_DECISION_STATUSES:
            raise ValueError(
                f"Unsupported decision status {decision.status!r} for {column!r}."
            )
        if decision.status != "approved":
            # A pending/rejected drop recommendation never removes a feature.
            continue
        if decision.manual_override and not decision.manual_override_reason:
            raise ValueError(
                f"Manual override for {column!r} requires a reason."
            )
        if decision.outlier_strategy not in {None, "retain_flagged_values"}:
            raise ValueError(
                f"Unsupported outlier strategy for {column!r}: "
                f"{decision.outlier_strategy!r}. Flagged values are never silently "
                "clipped or deleted."
            )
        if decision.drop_column:
            dropped_columns.append(str(column))
            continue

        analysis = analysis_by_column.get(str(column))
        if analysis is None:
            raise ValueError(f"Analysis for feature {column!r} is missing.")
        if analysis.numeric_storage:
            if decision.encoding_strategy is not None:
                raise ValueError(
                    f"Categorical encoding is not valid for numeric feature {column!r}."
                )
            train_values = pd.to_numeric(
                feature_frame[column],
                errors="coerce",
            ).replace([np.inf, -np.inf], np.nan)
            finite_train_values = train_values.dropna().to_numpy(dtype=np.float64)
            if (
                np.count_nonzero(~np.isfinite(train_values.to_numpy(dtype=np.float64)))
                > 0
                and decision.missing_strategy is None
            ):
                raise ValueError(
                    f"Feature {column!r} has missing or infinite training values "
                    "but no approved missing-value strategy."
                )
            if (
                finite_train_values.size == 0
                and decision.missing_strategy != "constant"
                and (
                    decision.missing_strategy is not None
                    or decision.numerical_transform is not None
                    or decision.scaling_strategy is not None
                )
            ):
                raise ValueError(
                    f"Approved numeric transformations for {column!r} cannot be "
                    "fitted because the training split has no finite observations."
                )
            if decision.numerical_transform in {"log1p", "box_cox"}:
                minimum = (
                    float(np.min(finite_train_values))
                    if finite_train_values.size
                    else None
                )
                if (
                    decision.numerical_transform == "log1p"
                    and minimum is not None
                    and minimum <= -1
                ):
                    raise ValueError(
                        f"Log1p cannot be applied to {column!r}: training values "
                        "must be greater than -1."
                    )
                if (
                    decision.numerical_transform == "box_cox"
                    and minimum is not None
                    and minimum <= 0
                ):
                    raise ValueError(
                        f"Box-Cox cannot be applied to {column!r}: training values "
                        "must be strictly positive."
                    )
                if (
                    decision.numerical_transform == "box_cox"
                    and np.unique(finite_train_values).size < 2
                ):
                    raise ValueError(
                        f"Box-Cox requires at least two distinct training values "
                        f"for {column!r}."
                    )
                if (
                    decision.missing_strategy == "constant"
                    and decision.numerical_transform == "log1p"
                    and float(decision.parameters.get("missing_fill_value", 0.0)) <= -1
                ):
                    raise ValueError(
                        f"Log1p fill value for {column!r} must be greater than -1."
                    )
                if (
                    decision.missing_strategy == "constant"
                    and decision.numerical_transform == "box_cox"
                    and float(decision.parameters.get("missing_fill_value", 0.0)) <= 0
                ):
                    raise ValueError(
                        f"Box-Cox fill value for {column!r} must be strictly positive."
                    )
            pipeline = _numeric_pipeline(
                decision,
                training_row_count,
                thresholds,
                random_seed,
            )
        else:
            if (
                decision.numerical_transform is not None
                or decision.scaling_strategy is not None
            ):
                raise ValueError(
                    f"Numeric transformations are not valid for categorical "
                    f"feature {column!r}."
                )
            has_missing_training_values = bool(feature_frame[column].isna().any())
            if (
                has_missing_training_values
                and decision.missing_strategy is None
                and decision.encoding_strategy is not None
            ):
                raise ValueError(
                    f"Categorical feature {column!r} has missing training values "
                    "but no approved missing-value strategy."
                )
            if (
                decision.missing_strategy == "most_frequent"
                and feature_frame[column].notna().sum() == 0
            ):
                raise ValueError(
                    f"Most-frequent imputation for {column!r} cannot be fitted "
                    "because the training split has no observed categories."
                )
            if decision.encoding_strategy == "ordinal":
                if (
                    not decision.ordinal_categories
                    or len(decision.ordinal_categories) != 1
                ):
                    raise ValueError(
                        "Ordinal encoding requires one explicit ordered category "
                        "list for the feature."
                    )
                training_categories = set(
                    feature_frame[column].dropna().map(str).unique()
                )
                ordered_categories = set(decision.ordinal_categories[0])
                if not ordered_categories <= training_categories:
                    raise ValueError(
                        f"Ordinal categories for {column!r} must be observed in "
                        "the training split."
                    )
            pipeline = _categorical_pipeline(
                decision,
                training_row_count,
                thresholds,
            )
        if pipeline.steps and pipeline.steps[0][0] != "passthrough":
            transformers.append((f"approved_{len(transformers)}", pipeline, [str(column)]))

    if not transformers and len(dropped_columns) == len(feature_frame.columns):
        raise ValueError("Approved decisions cannot drop every feature column.")
    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="passthrough",
        sparse_threshold=0,
        verbose_feature_names_out=True,
    )
    return preprocessor, dropped_columns


def _jsonable_array(values: object) -> object:
    if isinstance(values, np.ndarray):
        return [_jsonable_array(value) for value in values.tolist()]
    if isinstance(values, (np.integer,)):
        return int(values)
    if isinstance(values, (np.floating,)):
        number = float(values)
        return number if math.isfinite(number) else None
    if isinstance(values, list):
        return [_jsonable_array(value) for value in values]
    return values


def _fitted_parameters(pipeline: Pipeline) -> dict[str, object]:
    parameters: dict[str, object] = {}
    for name, transformer in pipeline.named_steps.items():
        if name == "imputer" and hasattr(transformer, "statistics_"):
            parameters["imputation_statistics"] = _jsonable_array(
                transformer.statistics_
            )
        elif name == "power" and hasattr(transformer, "lambdas_"):
            parameters["power_lambdas"] = _jsonable_array(transformer.lambdas_)
        elif name == "power" and hasattr(transformer, "quantiles_"):
            parameters["quantile_fit"] = {
                "n_quantiles": int(transformer.n_quantiles_),
                "reference_min": _jsonable_array(transformer.quantiles_[0]),
                "reference_max": _jsonable_array(transformer.quantiles_[-1]),
            }
        elif name == "scaler":
            for attribute in (
                "mean_",
                "scale_",
                "center_",
                "data_min_",
                "data_max_",
                "min_",
            ):
                if hasattr(transformer, attribute):
                    parameters[attribute] = _jsonable_array(
                        getattr(transformer, attribute)
                    )
        elif name == "encoder":
            if hasattr(transformer, "categories_"):
                parameters["learned_categories"] = _jsonable_array(
                    transformer.categories_
                )
            if hasattr(transformer, "infrequent_categories_"):
                parameters["infrequent_categories"] = _jsonable_array(
                    transformer.infrequent_categories_
                )
    return parameters


def _applied_transformations(
    fitted_preprocessor: ColumnTransformer,
    decisions: list[ColumnPreprocessingDecision],
    dropped_columns: list[str],
) -> list[AppliedTransformation]:
    fitted_pipelines = {
        str(columns[0]): transformer
        for _, transformer, columns in fitted_preprocessor.transformers_
        if isinstance(columns, list)
        and len(columns) == 1
        and isinstance(transformer, Pipeline)
    }
    result: list[AppliedTransformation] = []
    for decision in decisions:
        if decision.status != "approved":
            continue
        if decision.drop_column and decision.column_name in dropped_columns:
            result.append(
                AppliedTransformation(
                    column_name=decision.column_name,
                    operations=["drop_column"],
                    parameters={
                        "approval_status": decision.status,
                        "manual_override_reason": decision.manual_override_reason,
                    },
                )
            )
            continue
        pipeline = fitted_pipelines.get(decision.column_name)
        if pipeline is None:
            continue
        operations: list[str] = []
        for name, _ in pipeline.steps:
            if name in {"sanitize", "imputer", "scaler", "encoder"}:
                operations.append(name)
            elif name == "power" and decision.numerical_transform is not None:
                operations.append(decision.numerical_transform)
            elif name == "stringify" and decision.encoding_strategy is not None:
                operations.append(name)
        result.append(
            AppliedTransformation(
                column_name=decision.column_name,
                operations=operations,
                parameters={
                    "fit_scope": "training_split_only",
                    "fitted_parameters": _fitted_parameters(pipeline),
                    "manual_override": decision.manual_override,
                    "manual_override_reason": decision.manual_override_reason,
                },
            )
        )
    return result


def fit_on_training_split(
    df: pd.DataFrame,
    target_column: str,
    task_type: TaskType,
    decisions: list[ColumnPreprocessingDecision],
    analyses: list[PreprocessingColumnAnalysis],
    thresholds: PreprocessingThresholds,
    test_size: float = 0.2,
    random_seed: int = 42,
    stratify: bool = True,
) -> PreparedTrainingData:
    """Split first, then fit every learned preprocessing step on training rows only."""
    if target_column not in df.columns:
        raise ValueError(f"Target column {target_column!r} is missing.")
    if df[target_column].isna().any():
        raise ValueError("Target values must not be missing for preprocessing execution.")
    feature_frame = df.drop(columns=[target_column])
    if feature_frame.empty:
        raise ValueError("The dataset has no feature columns.")
    row_positions = np.arange(len(df.index), dtype=np.int64)
    y = df[target_column].copy(deep=True)
    stratification = (
        y
        if stratify and task_type in _CLASSIFICATION_TASKS
        else None
    )
    train_positions, test_positions = train_test_split(
        row_positions,
        test_size=test_size,
        random_state=random_seed,
        stratify=stratification,
    )
    X_train = feature_frame.iloc[train_positions].copy(deep=True)
    X_test = feature_frame.iloc[test_positions].copy(deep=True)
    y_train = y.iloc[train_positions].copy(deep=True)
    y_test = y.iloc[test_positions].copy(deep=True)

    preprocessor, dropped_columns = build_preprocessing_pipeline(
        X_train,
        decisions,
        analyses,
        thresholds,
        len(train_positions),
        random_seed,
    )
    # Fit is deliberately restricted to X_train; the test set is transform-only.
    preprocessor.fit(X_train.drop(columns=dropped_columns, errors="ignore"))
    transformed_train = preprocessor.transform(
        X_train.drop(columns=dropped_columns, errors="ignore")
    )
    transformed_test = preprocessor.transform(
        X_test.drop(columns=dropped_columns, errors="ignore")
    )
    output_columns = preprocessor.get_feature_names_out()
    X_train_result = pd.DataFrame(
        transformed_train,
        columns=output_columns,
        index=X_train.index,
    )
    X_test_result = pd.DataFrame(
        transformed_test,
        columns=output_columns,
        index=X_test.index,
    )
    applied = _applied_transformations(
        preprocessor,
        decisions,
        dropped_columns,
    )
    return PreparedTrainingData(
        X_train=X_train_result,
        X_test=X_test_result,
        y_train=y_train,
        y_test=y_test,
        fitted_preprocessor=preprocessor,
        train_positions=np.asarray(train_positions, dtype=np.int64),
        test_positions=np.asarray(test_positions, dtype=np.int64),
        applied_transformations=applied,
    )


def build_cross_validation_pipeline(
    estimator: object,
    decisions: list[ColumnPreprocessingDecision],
    analyses: list[PreprocessingColumnAnalysis],
    thresholds: PreprocessingThresholds,
) -> Pipeline:
    """Return a model pipeline whose learned preprocessing is fitted per CV fold."""
    from sklearn.pipeline import Pipeline as SklearnPipeline

    # Column names are resolved when the CV pipeline receives its training frame.
    # Build the transformer dynamically through a lightweight sklearn estimator.
    return SklearnPipeline(
        [
            (
                "preprocessor",
                _CrossValidationPreprocessor(decisions, analyses, thresholds),
            ),
            ("estimator", estimator),
        ]
    )


class _CrossValidationPreprocessor(BaseEstimator, TransformerMixin):
    """Cloneable sklearn transformer that builds preprocessing from each fold."""

    def __init__(
        self,
        decisions: list[ColumnPreprocessingDecision],
        analyses: list[PreprocessingColumnAnalysis],
        thresholds: PreprocessingThresholds,
    ) -> None:
        self.decisions = decisions
        self.analyses = analyses
        self.thresholds = thresholds

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None):
        del y
        self.transformer_, self.dropped_columns_ = build_preprocessing_pipeline(
            X,
            self.decisions,
            self.analyses,
            self.thresholds,
            len(X.index),
        )
        self.transformer_.fit(X.drop(columns=self.dropped_columns_, errors="ignore"))
        self.feature_names_out_ = self.transformer_.get_feature_names_out()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        values = self.transformer_.transform(
            X.drop(columns=self.dropped_columns_, errors="ignore")
        )
        return pd.DataFrame(values, columns=self.feature_names_out_, index=X.index)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        del input_features
        return np.asarray(self.feature_names_out_, dtype=object)

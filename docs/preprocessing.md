# Preprocessing subsystem

The preprocessing workflow is separate from analytics and never modifies
`source.csv`.

## Configure and approve

`POST /preprocessing/configure` can be called with only the dataset ID:

```json
{
  "dataset_id": "00000000-0000-0000-0000-000000000000"
}
```

The endpoint retrieves and validates the dataset's saved `analytics.json`.
Analytics must have completed first; a missing or currently running analytics
job returns HTTP 409 with a message describing the next step. Optional
threshold overrides may also be supplied. Analytics and investigation objects
are not part of this endpoint's request body. The response contains per-feature
analysis and editable, pending recommendations; configuration does not modify
the source data or fit transformations.

Approve or reject each recommendation in the returned `column_decisions`, then
submit the decisions with the returned `configuration_id` to
`POST /preprocessing/execute`. A manual change to a strategy must set
`manual_override: true` and provide `manual_override_reason`. Ordinal encoding
also requires explicit ordered `ordinal_categories`. Only decisions whose
status is `approved` are applied. A pending/rejected column passes through
unchanged; a recommended column drop only occurs after explicit approval.

Example decision fragment:

```json
{
  "column_name": "amount",
  "missing_strategy": "median",
  "encoding_strategy": null,
  "outlier_strategy": "retain_flagged_values",
  "numerical_transform": "yeo_johnson",
  "scaling_strategy": "robust",
  "drop_column": false,
  "reason": "Median imputation and robust scaling are supported by the observed statistics.",
  "status": "approved",
  "parameters": {},
  "human_approval_required": true,
  "manual_override": false,
  "manual_override_reason": null
}
```

## Leakage-safe model integration

There is not yet a model-training API in this repository. Training code should
use `data_preprocessing.execution.fit_on_training_split` to split the target
from features first, then fit only on `X_train`; use its returned `y_train` and
`y_test` without preprocessing them. For cross-validation, pass feature-only
dataframes to `build_cross_validation_pipeline(estimator, decisions, analyses,
thresholds)` and run CV on that pipeline so each fold fits its own imputer,
scaler, category vocabulary, and power transformation.

The execution endpoint persists the fitted preprocessor and split manifest.
Inference features can be transformed with
`data_preprocessing.service.transform_with_saved_pipeline`; it applies the
saved training-fitted pipeline and ignores unseen one-hot categories without
refitting.

Execution artifacts include separate `train.csv` and `test.csv`, a
`preprocessor.joblib`, `split_manifest.json`, and `audit.json`. The audit
records the fit scope, row positions, human decisions, applied operations, and
fitted imputation/scaler/encoder/power parameters. The original source file is
left read-only and unchanged.

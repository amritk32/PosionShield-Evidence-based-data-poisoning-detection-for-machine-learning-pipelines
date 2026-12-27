# PoisonShield

PoisonShield is an evidence-based data-poisoning analysis and preprocessing system for machine-learning pipelines. It combines dataset validation, deterministic profiling, anomaly and integrity analysis, human-reviewed preprocessing recommendations, and leakage-safe train/test preparation in a FastAPI backend with a React/TypeScript dashboard.

The system is designed to preserve evidence and retain suspicious rows for human review. It does not silently delete poisoned or anomalous samples.

## System Overview

```text
React / TypeScript UI
        |
        | HTTP
        v
FastAPI application
        |
        +-- Dataset ingestion and validation
        +-- Profiling and anomaly/integrity analytics
        +-- Preprocessing configuration and approval
        +-- Leakage-safe split and pipeline execution
        |
        v
Local file-based storage
```

### Implemented Workflow

1. Upload a CSV dataset.
2. Validate its structure and persist read-only source data.
3. Select a target column and task type.
4. Run profiling and deterministic analytics in the background.
5. Inspect per-column statistics, anomaly evidence, integrity evidence, and module status.
6. Generate evidence-based preprocessing recommendations.
7. Approve, reject, or manually override each feature decision.
8. Execute only approved decisions after separating the target and splitting train/test data.
9. Persist train/test CSV files, the fitted preprocessor, a split manifest, and an audit record.

Model training, authentication, database-backed persistence, final risk reporting, and review-agent orchestration are not implemented yet. The corresponding Python packages are currently placeholders or reserved subsystem directories.

## Features

### Dataset Ingestion

- Accepts `.csv` files only.
- Streams uploads to a temporary file and enforces a 2 GB size limit.
- Allows at most 2,000,000 rows and 300 columns.
- Rejects missing or duplicate column names.
- Renames blank or pandas-generated `Unnamed:` columns and reports a warning.
- Recognizes common missing-value markers, including `NA`, `N/A`, `NaN`, `NULL`, and `#N/A`.
- Returns metadata, validation errors, and non-blocking warnings.
- Stores source data as read-only (`chmod 444`).
- Computes a SHA-256 checksum for the uploaded source.

### Profiling and Analytics

Profiling reports:

- Row and column counts
- Duplicate row count
- Overall missing percentage
- Numeric and categorical column classifications
- Missing values, skewness, outliers, cardinality, and top values
- Target association
- Spearman correlations
- Classification class distribution and imbalance ratio

Supported task types:

- `binary_classification`
- `multiclass_classification`
- `regression`

Anomaly detectors:

- IQR
- Isolation Forest
- Local Outlier Factor
- KMeans
- DBSCAN
- Distribution Shift

Integrity checks:

- Label consistency
- Cleanlab confident learning, when available
- Feature-target analysis
- Correlation checks
- Duplicate-label conflicts

Modules may return `success`, `failed`, or `skipped`. A skipped or failed module is recorded with context rather than replacing the entire analytics run.

The analytics result contains no raw row values in its agent summary. Evidence records include detector/check names, flagged counts, scores, summaries, and bounded sample row positions.

### Preprocessing and Human Review

The preprocessing engine provides recommendations for:

- Missing-value strategies: mean, median, constant, most-frequent, or missing-category
- Categorical encoding: one-hot or grouped one-hot; ordinal encoding is manual
- Outlier handling: retain flagged values
- Numeric transforms: log1p, Box-Cox, Yeo-Johnson, or quantile
- Scaling: standard, robust, or min-max
- Column drops

A recommendation remains pending until the submitted decision is `approved`. Manual strategy changes require both `manual_override: true` and a reason. Ordinal encoding requires an explicit category order and manual override.

Approved preprocessing is fitted only on the training split. Test rows are transformed only. The original source CSV is never modified or overwritten.

### Generated Preprocessing Artifacts

For each executed configuration:

```text
storage/datasets/<dataset_id>/
|-- source.csv
|-- info.json
|-- analytics.json
|-- analytics.running
`-- preprocessing/
    `-- <configuration_id>/
        |-- configuration.json
        `-- executions/
            `-- <execution_id>/
                |-- train.csv
                |-- test.csv
                |-- preprocessor.joblib
                |-- split_manifest.json
                `-- audit.json
```

The split manifest records train/test row positions and fit scope. The audit records submitted human decisions and the actual fitted parameters.

### React Dashboard

The frontend provides:

- CSV selection and drag-and-drop upload
- Dataset metadata and target/task selection
- Session restoration by dataset ID
- Analytics polling and progress display
- Profile and class-distribution views
- Anomaly and integrity evidence tables
- Module status reporting
- Searchable preprocessing review
- Per-column approve/reject/manual override controls
- Train/test and pipeline artifact summaries

The frontend uses `sessionStorage` only to restore the last dataset ID.

## Technology Stack

### Backend

- Python
- FastAPI
- Pydantic
- Pandas
- NumPy
- scikit-learn
- SciPy
- Cleanlab
- Joblib
- Uvicorn

### Frontend

- React 19
- TypeScript
- Vite
- Recharts
- Framer Motion
- Lucide React

## Project Structure

```text
PoisonShield/
|-- api/
|   |-- datasets.py             # Upload and metadata routes
|   |-- analytics.py            # Analytics run/status routes
|   `-- preprocessing.py        # Configure and execute routes
|-- data_ingestion/
|   |-- service.py              # Streaming ingestion and metadata
|   |-- validators.py           # CSV and dataframe validation
|   `-- config.py               # Size and shape limits
|-- data_profiling_and_analytics/
|   |-- profiler.py             # Column and dataset profiling
|   |-- runner.py               # Analytics orchestration
|   |-- model_matrix.py         # Model-compatible numeric matrix
|   |-- type_inference.py       # Column type inference
|   |-- detectors/              # Six anomaly detectors
|   `-- integrity/              # Five integrity checks
|-- data_preprocessing/
|   |-- analysis.py             # Feature-level preprocessing analysis
|   |-- decision_engine.py      # Evidence-to-recommendation engine
|   |-- execution.py            # Leakage-safe split and sklearn pipelines
|   `-- service.py              # Persistence and inference helpers
|-- schemas/
|   |-- common_schema.py
|   |-- ingestion_schema.py
|   |-- analytics_schema.py
|   |-- preprocessing_schema.py
|   `-- investigation_schema.py
|-- common/
|   |-- paths.py                # Configurable storage layout
|   |-- json_io.py
|   `-- exceptions.py
|-- frontend/
|   |-- src/api.ts              # Browser API client
|   |-- src/types.ts            # Frontend response types
|   |-- src/App.tsx             # Dashboard workflow
|   `-- src/styles.css
|-- tests/
|-- docs/
|   |-- frontend.md
|   `-- preprocessing.md
`-- main.py                     # FastAPI application
```

## Setup

### Prerequisites

- Python 3.10 or newer
- Node.js and npm
- A writable local filesystem for `storage/`

### Backend

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the API:

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Interactive API documentation:

- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open the URL printed by Vite, usually `http://127.0.0.1:5173`.

In development, Vite proxies `/datasets`, `/analytics`, and `/preprocessing` to `http://127.0.0.1:8000`. Override the backend target:

```bash
VITE_API_TARGET=http://127.0.0.1:9000 npm run dev
```

For a frontend build against a separate API origin:

```bash
VITE_API_BASE_URL=https://api.example.com npm run build
```

Build and preview the frontend:

```bash
cd frontend
npm run build
npm run preview
```

## Configuration

Set `STORAGE_ROOT` to change the root for datasets and generated artifacts:

```bash
STORAGE_ROOT=/var/lib/poisonshield uvicorn main:app
```

The default storage root is `./storage`.

Set `VITE_API_TARGET` for Vite development proxying.

Set `VITE_API_BASE_URL` for a frontend production build. The current FastAPI application does not configure CORS middleware, so a separate frontend/API origin should use a reverse proxy or require CORS support to be added to `main.py`.

## API Reference

### Dataset Upload

```http
POST /datasets
Content-Type: multipart/form-data
```

Form fields:

- `file`: CSV file
- `dataset_name`: display name
- `project_type`: optional project label

Example:

```bash
curl -X POST http://127.0.0.1:8000/datasets \
  -F "file=@dataset.csv" \
  -F "dataset_name=Customer churn" \
  -F "project_type=classification"
```

A valid upload returns status `200` and dataset metadata. Rejected uploads return `422` with `is_valid: false`, errors, and warnings.

### Dataset Metadata

```http
GET /datasets/{dataset_id}
```

Returns `404` when the dataset is not found.

### Start Analytics

```http
POST /analytics/run
Content-Type: application/json
```

```json
{
  "dataset_id": "00000000-0000-0000-0000-000000000000",
  "target_column": "label",
  "task_type": "binary_classification",
  "random_seed": 42
}
```

Starts the run as a FastAPI background task and returns `202`.

Possible responses:

- `409`: the same dataset already has an analytics marker
- `422`: Pydantic request validation failed

### Read Analytics

```http
GET /analytics/{dataset_id}
```

- `{"status": "running"}` while the marker is present
- Saved analytics JSON after completion
- `404` if no result exists

Analytics failures are isolated per module and stored in `module_status`; the run does not normally fail because one detector or integrity check failed.

### Configure Preprocessing

```http
POST /preprocessing/configure
Content-Type: application/json
```

```json
{
  "dataset_id": "00000000-0000-0000-0000-000000000000"
}
```

Optional threshold overrides use `thresholds` from `PreprocessingThresholds`.

This endpoint requires completed analytics. It returns:

- Per-feature analysis
- Pending per-feature decisions
- Review-required columns
- Warnings
- A configuration ID

It does not alter source data or fit transformations.

### Execute Preprocessing

```http
POST /preprocessing/execute
Content-Type: application/json
```

Submit the exact configured feature decisions, with all statuses set to `pending`, `approved`, or `rejected`:

```json
{
  "dataset_id": "00000000-0000-0000-0000-000000000000",
  "configuration_id": "00000000000000000000000000000000",
  "column_decisions": [
    {
      "column_name": "amount",
      "missing_strategy": "median",
      "encoding_strategy": null,
      "outlier_strategy": "retain_flagged_values",
      "numerical_transform": "yeo_johnson",
      "scaling_strategy": "robust",
      "drop_column": false,
      "reason": "Median imputation and robust scaling match the observed distribution.",
      "status": "approved",
      "parameters": {},
      "human_approval_required": true,
      "manual_override": false,
      "manual_override_reason": null
    }
  ],
  "test_size": 0.2,
  "random_seed": 42,
  "stratify": true
}
```

Only approved decisions are applied. Pending and rejected recommendations pass through unchanged.

## Leakage-Safe Use

The execution pipeline deliberately separates model preparation from test data:

1. Split row positions, target, and features.
2. Fit learned transformations on `X_train` only.
3. Transform `X_train` and `X_test` using the fitted pipeline.
4. Write separate train and test CSV files.
5. Serialize the pipeline for later inference.

For cross-validation, use `build_cross_validation_pipeline(estimator, decisions, analyses, thresholds)`. The returned sklearn pipeline builds and fits preprocessing inside each training fold.

For inference, use `transform_with_saved_pipeline(dataset_id, execution_id, feature_frame)`. The original feature columns and order must match the recorded split manifest.

## Tests

Run the backend suite:

```bash
source .venv/bin/activate
pytest -q
```

The repository's backend test suite currently has a collection gap: `tests/test_detection_scripts.py` imports a `scripts` package that is not present in the workspace. Run the implemented test modules explicitly when validation is needed:

```bash
pytest -q \
  tests/test_api_routes.py \
  tests/test_data_ingestion.py \
  tests/test_preprocessing.py \
  tests/test_profiling.py \
  tests/test_synthetic_analytics.py \
  tests/test_deterministic_engine.py \
  tests/test_workflow_schemas.py
```

At this version, the implemented module subset passes 57 tests with 1 skipped test.

Build the frontend:

```bash
cd frontend
npm run build
```

The frontend production build has been validated successfully.

## Current Limitations

- No model-training or model-inference HTTP API yet
- No authentication or authorization
- No database-backed dataset or run registry
- File-based storage only
- FastAPI background tasks use process-local lifecycle and are not durable job queues
- No artifact download endpoints; API responses expose server-side paths
- No CORS configuration in `main.py`
- Cross-origin deployments require a reverse proxy or explicit CORS middleware
- No implemented detection utility scripts in the `scripts/` package
- Agents, database, human-review, final-risk, and model-runner directories are placeholders
- Analytics and preprocessing should be treated as decision support; they do not prove that poisoning occurred

## Security and Operational Notes

- Do not expose the API or storage directory to untrusted networks without authentication.
- Protect `STORAGE_ROOT` and generated audit artifacts with appropriate filesystem permissions.
- Dataset IDs are identifiers, not authorization credentials.
- Review server logs, resource limits, and upload concurrency for production deployments.
- Back up storage atomically if analytics or preprocessing are used as audit evidence.
- Pin and review dependencies before deploying to a regulated environment.

## Related Documentation

- [Frontend guide](docs/frontend.md)
- [Preprocessing guide](docs/preprocessing.md)

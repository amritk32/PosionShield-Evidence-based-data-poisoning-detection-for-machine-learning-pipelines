"""Tests for thin dataset and analytics API routes."""

import hashlib
import os
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

import api.analytics as analytics_api
import common.paths as storage_paths
from common.json_io import save_json
from data_ingestion.service import load_dataset
from data_profiling_and_analytics.profiler import profile_dataset
from main import app
from schemas.analytics_schema import (
    DatasetAnalyticsInput,
    DatasetAnalyticsOutput,
)
from schemas.common_schema import TaskType


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    """Use isolated storage for requests made through FastAPI."""
    monkeypatch.setattr(storage_paths, "STORAGE_ROOT", tmp_path / "storage")
    return TestClient(app)


def _upload_dataset(client: TestClient) -> tuple[str, bytes]:
    """Upload a small valid CSV through the public route."""
    content = b"feature,target\n1,a\n2,b\n3,a\n"
    response = client.post(
        "/datasets",
        files={"file": ("sample.csv", content, "text/csv")},
        data={"dataset_name": "API dataset"},
    )
    assert response.status_code == 200
    return response.json()["dataset"]["dataset_id"], content


def test_dataset_routes_validate_upload_and_return_metadata(api_client):
    invalid = api_client.post(
        "/datasets",
        files={"file": ("invalid.txt", b"feature,target\n1,a\n", "text/plain")},
        data={"dataset_name": "Invalid"},
    )
    assert invalid.status_code == 422
    assert invalid.json()["is_valid"] is False
    assert not (storage_paths.STORAGE_ROOT / "datasets").exists()

    dataset_id, content = _upload_dataset(api_client)
    source_path = storage_paths.source_path(dataset_id)
    assert storage_paths.info_path(dataset_id).is_file()
    assert source_path.stat().st_mode & 0o777 == 0o444
    assert hashlib.sha256(source_path.read_bytes()).hexdigest() == hashlib.sha256(
        content
    ).hexdigest()

    metadata = api_client.get(f"/datasets/{dataset_id}")
    assert metadata.status_code == 200
    assert metadata.json()["dataset_id"] == dataset_id
    assert api_client.get("/datasets/missing").status_code == 404


def test_analytics_routes_handle_marker_background_and_output(api_client, monkeypatch):
    dataset_id, _ = _upload_dataset(api_client)
    marker = storage_paths.running_marker_path(dataset_id)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    assert api_client.get(f"/analytics/{dataset_id}").json() == {"status": "running"}
    marker.unlink()

    input_model = DatasetAnalyticsInput(
        dataset_id=dataset_id,
        target_column="target",
        task_type=TaskType.BINARY_CLASSIFICATION,
        random_seed=29,
    )
    marker_observations: list[bool] = []

    def fake_run(input: DatasetAnalyticsInput) -> None:
        marker_observations.append(
            storage_paths.running_marker_path(input.dataset_id).is_file()
        )
        dataframe = load_dataset(input.dataset_id)
        column_analytics, profile = profile_dataset(dataframe, input)
        output = DatasetAnalyticsOutput(
            dataset_id=input.dataset_id,
            dataset_profile=profile,
            column_analytics=column_analytics,
            anomaly_score=0.0,
            integrity_score=0.0,
            random_seed=input.random_seed,
            generated_at=datetime.now(timezone.utc),
        )
        save_json(
            storage_paths.analytics_path(input.dataset_id),
            output.model_dump(mode="json"),
        )

    monkeypatch.setattr(analytics_api, "run_analytics", fake_run)
    response = api_client.post("/analytics/run", json=input_model.model_dump(mode="json"))

    assert response.status_code == 202
    assert response.json() == {"dataset_id": dataset_id}
    assert marker_observations == [True]
    assert not marker.exists()

    output = api_client.get(f"/analytics/{dataset_id}")
    assert output.status_code == 200
    assert output.json()["dataset_id"] == dataset_id
    assert api_client.get("/analytics/missing").status_code == 404


def test_background_run_always_clears_marker(api_client, monkeypatch):
    dataset_id, _ = _upload_dataset(api_client)
    input_model = DatasetAnalyticsInput(
        dataset_id=dataset_id,
        target_column="target",
        task_type=TaskType.BINARY_CLASSIFICATION,
    )
    marker = storage_paths.running_marker_path(dataset_id)
    marker.touch()

    def fail_run(_: DatasetAnalyticsInput) -> None:
        raise RuntimeError("expected test failure")

    monkeypatch.setattr(analytics_api, "run_analytics", fail_run)
    with pytest.raises(RuntimeError, match="expected test failure"):
        analytics_api._run_analytics_and_clear_marker(input_model)

    assert not marker.exists()

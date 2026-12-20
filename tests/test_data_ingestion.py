"""Tests for dataset ingestion."""

import hashlib
import io
import os

import pytest

import common.paths as storage_paths
import data_ingestion.service as ingestion_service
import data_ingestion.validators as ingestion_validators
from common.exceptions import DatasetNotFoundError
from data_ingestion.service import (
    get_dataset_info,
    ingest_dataset,
    load_dataset,
    validate_target,
)


@pytest.fixture
def storage_root(tmp_path, monkeypatch):
    """Use isolated temporary storage for each ingestion test."""
    monkeypatch.setattr(storage_paths, "STORAGE_ROOT", tmp_path / "storage")
    return storage_paths.STORAGE_ROOT


def test_ingest_dataset_saves_metadata_and_read_only_source(storage_root):
    csv_content = b"feature,target,empty\n1,a,\n1,a,\n2,b,\n"

    response = ingest_dataset(
        io.BytesIO(csv_content),
        "training.csv",
        "Training dataset",
        "finance",
    )

    assert response.is_valid is True
    assert response.errors == []
    assert response.dataset is not None
    assert response.dataset.row_count == 3
    assert response.dataset.column_count == 3
    assert response.dataset.checksum == hashlib.sha256(csv_content).hexdigest()
    assert any("empty" in warning for warning in response.warnings)
    assert any("duplicate row" in warning for warning in response.warnings)

    source = storage_paths.source_path(response.dataset.dataset_id)
    assert source.read_bytes() == csv_content
    assert os.stat(source).st_mode & 0o777 == 0o444
    assert (storage_root / "datasets" / response.dataset.dataset_id / "info.json").is_file()
    assert get_dataset_info(response.dataset.dataset_id) == response.dataset
    assert len(load_dataset(response.dataset.dataset_id)) == 3
    assert validate_target(response.dataset, "target") == []


def test_ingest_dataset_collects_errors_without_writing_storage(storage_root):
    csv_content = b"same,same, \n1,2,3\n"

    response = ingest_dataset(io.BytesIO(csv_content), "data.txt", "Invalid")

    assert response.is_valid is False
    assert response.dataset is None
    assert any("Unsupported file extension" in error for error in response.errors)
    assert any("unique" in error for error in response.errors)
    assert any("blank" in error for error in response.errors)
    assert not (storage_root / "datasets").exists()


def test_ingest_dataset_rejects_empty_csv(storage_root):
    response = ingest_dataset(io.BytesIO(b""), "empty.csv", "Empty")

    assert response.is_valid is False
    assert response.dataset is None
    assert any("empty" in error.lower() for error in response.errors)
    assert not (storage_root / "datasets").exists()


def test_validate_target_reports_missing_and_all_null_targets(storage_root):
    response = ingest_dataset(
        io.BytesIO(b"feature,target\n1,\n2,\n"),
        "data.csv",
        "Dataset",
    )
    assert response.dataset is not None
    assert (storage_root / "datasets" / response.dataset.dataset_id / "info.json").is_file()

    assert "does not exist" in validate_target(response.dataset, "unknown")[0]
    assert "entirely null" in validate_target(response.dataset, "target")[0]


def test_ingest_dataset_enforces_size_while_streaming(storage_root, monkeypatch):
    monkeypatch.setattr(ingestion_service, "MAX_FILE_SIZE_MB", 0)
    monkeypatch.setattr(ingestion_validators, "MAX_FILE_SIZE_MB", 0)

    response = ingest_dataset(io.BytesIO(b"feature,target\n1,a\n"), "data.csv", "Dataset")

    assert response.is_valid is False
    assert any("maximum size" in error for error in response.errors)
    assert not (storage_root / "datasets").exists()


def test_dataset_access_raises_for_missing_metadata(storage_root):
    assert not storage_root.exists()
    with pytest.raises(DatasetNotFoundError):
        get_dataset_info("missing")

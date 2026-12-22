"""Paths for dataset storage."""

import os
from pathlib import Path


STORAGE_ROOT = Path(os.environ.get("STORAGE_ROOT", "storage"))


def dataset_dir(dataset_id: str) -> Path:
    """Return the directory for a dataset."""
    return STORAGE_ROOT / "datasets" / dataset_id


def source_path(dataset_id: str) -> Path:
    """Return the original CSV path for a dataset."""
    return dataset_dir(dataset_id) / "source.csv"


def info_path(dataset_id: str) -> Path:
    """Return the dataset metadata path."""
    return dataset_dir(dataset_id) / "info.json"


def analytics_path(dataset_id: str) -> Path:
    """Return the analytics output path."""
    return dataset_dir(dataset_id) / "analytics.json"


def running_marker_path(dataset_id: str) -> Path:
    """Return the analytics-in-progress marker path."""
    return dataset_dir(dataset_id) / "analytics.running"


def preprocessing_configuration_path(dataset_id: str, configuration_id: str) -> Path:
    """Return one persisted preprocessing recommendation configuration."""
    return (
        dataset_dir(dataset_id)
        / "preprocessing"
        / configuration_id
        / "configuration.json"
    )


def preprocessing_execution_dir(
    dataset_id: str,
    configuration_id: str,
    execution_id: str,
) -> Path:
    """Return the artifact directory for one preprocessing execution."""
    return (
        dataset_dir(dataset_id)
        / "preprocessing"
        / configuration_id
        / "executions"
        / execution_id
    )

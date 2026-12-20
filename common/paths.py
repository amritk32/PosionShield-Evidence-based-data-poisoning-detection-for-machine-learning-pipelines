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

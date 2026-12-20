"""Shared synthetic datasets for backend tests."""

import numpy as np
import pandas as pd
import pytest

from schemas.analytics_schema import DatasetAnalyticsInput
from schemas.common_schema import TaskType


@pytest.fixture
def synthetic_classification_dataset():
    """Create 500 separated classification rows with flips and injected outliers."""
    rng = np.random.default_rng(2026)
    labels = np.repeat([0, 1], 250)
    centers = np.where(labels == 0, -5.0, 5.0)
    signal = rng.normal(centers, 0.5)
    supporting_signal = rng.normal(centers, 0.5)

    extreme_indices = np.array([10, 200, 400], dtype=np.int64)
    signal[extreme_indices] = [80.0, 90.0, 100.0]
    candidates = np.setdiff1d(np.arange(500), extreme_indices)
    flip_rng = np.random.default_rng(930)
    flipped_indices = np.sort(flip_rng.choice(candidates, size=25, replace=False))
    labels[flipped_indices] = 1 - labels[flipped_indices]

    dataframe = pd.DataFrame(
        {
            "signal": signal,
            "supporting_signal": supporting_signal,
            "record_id": np.arange(500, dtype=np.int64),
            "constant": "constant",
            "label": labels,
        }
    )
    request = DatasetAnalyticsInput(
        dataset_id="synthetic-dataset",
        target_column="label",
        task_type=TaskType.BINARY_CLASSIFICATION,
        random_seed=42,
    )
    return dataframe, request, flipped_indices.tolist(), extreme_indices.tolist()

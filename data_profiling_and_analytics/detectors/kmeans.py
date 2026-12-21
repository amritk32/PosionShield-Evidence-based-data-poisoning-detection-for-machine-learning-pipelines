"""KMeans-based multivariate anomaly detection."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from common.exceptions import ModuleSkipped
from data_profiling_and_analytics.model_matrix import build_model_matrix
from schemas.analytics_schema import AnomalyEvidence, DatasetAnalyticsInput

KMEANS_MAX_CLUSTERS = 8
KMEANS_MIN_CLUSTERS = 2
KMEANS_MIN_CLUSTER_SIZE = 5
KMEANS_DISTANCE_MAD_MULTIPLIER = 3.0
KMEANS_MAD_TO_STD = 1.4826


def run(
    df: pd.DataFrame,
    feature_cols: list[str],
    input: DatasetAnalyticsInput,
) -> list[AnomalyEvidence]:
    """Flag samples in undersized clusters or far from their assigned centroid."""
    row_count = len(df.index)
    if row_count < 2 * KMEANS_MIN_CLUSTER_SIZE:
        raise ModuleSkipped("KMeans requires at least ten rows.")

    matrix = build_model_matrix(df, feature_cols, input.random_seed)
    unique_count = int(np.unique(matrix, axis=0).shape[0])
    cluster_count = min(
        KMEANS_MAX_CLUSTERS,
        max(KMEANS_MIN_CLUSTERS, int(np.sqrt(row_count / 2))),
        row_count // KMEANS_MIN_CLUSTER_SIZE,
        unique_count,
    )
    if cluster_count < KMEANS_MIN_CLUSTERS:
        raise ModuleSkipped("KMeans requires at least two distinct feature rows.")

    model = KMeans(
        n_clusters=cluster_count,
        n_init=10,
        random_state=input.random_seed,
    )
    labels = model.fit_predict(matrix)
    distances = np.linalg.norm(matrix - model.cluster_centers_[labels], axis=1)
    cluster_sizes = np.bincount(labels, minlength=cluster_count)
    flagged_mask = np.zeros(row_count, dtype=bool)
    sparsity_scores = np.zeros(row_count, dtype=np.float64)

    for cluster_label, cluster_size in enumerate(cluster_sizes):
        cluster_positions = np.flatnonzero(labels == cluster_label)
        if cluster_size < KMEANS_MIN_CLUSTER_SIZE:
            flagged_mask[cluster_positions] = True
            sparsity_scores[cluster_positions] = (
                1.0 - cluster_size / KMEANS_MIN_CLUSTER_SIZE
            )
            continue

        cluster_distances = distances[cluster_positions]
        median = float(np.median(cluster_distances))
        median_absolute_deviation = float(
            np.median(np.abs(cluster_distances - median))
        )
        threshold = (
            median
            + KMEANS_DISTANCE_MAD_MULTIPLIER
            * KMEANS_MAD_TO_STD
            * median_absolute_deviation
        )
        flagged_mask[cluster_positions] = cluster_distances > threshold

    flagged_positions = np.flatnonzero(flagged_mask)
    if flagged_positions.size == 0:
        return []

    distance_range = float(np.max(distances) - np.min(distances))
    if distance_range > 0:
        distance_scores = (distances - np.min(distances)) / distance_range
    else:
        distance_scores = np.zeros_like(distances)
    anomaly_scores = np.maximum(distance_scores, sparsity_scores)

    return [
        AnomalyEvidence(
            evidence_id="kmeans-001",
            column_name="__multivariate__",
            detector_name="kmeans",
            flagged_count=int(flagged_positions.size),
            anomaly_score=float(np.mean(anomaly_scores[flagged_positions])),
            sample_indices=sorted(int(position) for position in flagged_positions),
        )
    ]

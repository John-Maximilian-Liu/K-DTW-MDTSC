"""Shared utilities for partitional multivariate time-series clustering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass
class ClusteringResult:
    labels: np.ndarray
    centroids: np.ndarray
    inertia: float
    n_iter: int
    history: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def init_centroids_from_data(
    X: np.ndarray,
    n_clusters: int,
    rng: np.random.Generator,
    init_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample initial centroids from data series. Returns (centroids, indices)."""
    n = X.shape[0]
    if init_indices is not None:
        idx = np.asarray(init_indices, dtype=int)
        if len(idx) != n_clusters:
            raise ValueError("init_indices length must equal n_clusters")
    else:
        idx = rng.choice(n, size=n_clusters, replace=False)
    return X[idx].copy(), idx


def assign_labels(
    X: np.ndarray,
    centroids: np.ndarray,
    distance_fn: Callable[[np.ndarray, np.ndarray], float],
) -> tuple[np.ndarray, np.ndarray]:
    """Assign each series to nearest centroid. Returns labels, distances."""
    n, k = X.shape[0], centroids.shape[0]
    dists = np.empty((n, k), dtype=float)
    for i in range(n):
        for j in range(k):
            dists[i, j] = distance_fn(X[i], centroids[j])
    labels = dists.argmin(axis=1)
    return labels, dists


def repair_empty_clusters(
    X: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    distance_fn: Callable[[np.ndarray, np.ndarray], float],
) -> tuple[np.ndarray, np.ndarray]:
    """K-MDTSC empty-cluster repair: take farthest series from largest cluster."""
    k = centroids.shape[0]
    for c in range(k):
        if np.sum(labels == c) > 0:
            continue
        # Largest cluster
        sizes = np.bincount(labels, minlength=k)
        donor = int(np.argmax(sizes))
        members = np.where(labels == donor)[0]
        # Farthest from donor centroid
        d = np.array([distance_fn(X[i], centroids[donor]) for i in members])
        far = members[int(np.argmax(d))]
        labels[far] = c
        centroids[c] = X[far].copy()
    return labels, centroids


def inertia_from_assignment(
    X: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    distance_fn: Callable[[np.ndarray, np.ndarray], float],
) -> float:
    total = 0.0
    for i, lab in enumerate(labels):
        total += distance_fn(X[i], centroids[lab])
    return float(total)

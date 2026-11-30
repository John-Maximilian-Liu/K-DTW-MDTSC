"""Original K-MDTSC: Euclidean multivariate K-means with empty-cluster repair.

Reference: Cagliero et al., Electronics 2021 — generalized Euclidean distance
on synchronous multi-dimensional time series; arithmetic-mean centroids.
"""

from __future__ import annotations

import numpy as np

from kdtw_mdtsc.algorithms.kmeans_base import (
    ClusteringResult,
    assign_labels,
    init_centroids_from_data,
    inertia_from_assignment,
    repair_empty_clusters,
)
from kdtw_mdtsc.centroids.arithmetic import arithmetic_mean_centroid
from kdtw_mdtsc.distances.euclidean import euclidean_mdtsc


class KMDTSC:
    def __init__(
        self,
        n_clusters: int,
        max_iter: int = 100,
        tol: float = 1e-6,
        random_state: int | None = 0,
        init_indices: np.ndarray | None = None,
    ):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.init_indices = init_indices

    def fit(self, X: np.ndarray) -> ClusteringResult:
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        centroids, init_idx = init_centroids_from_data(
            X, self.n_clusters, rng, self.init_indices
        )
        history = []
        labels = np.full(X.shape[0], -1)
        dist_fn = euclidean_mdtsc

        for it in range(self.max_iter):
            labels, _ = assign_labels(X, centroids, dist_fn)
            labels, centroids = repair_empty_clusters(X, labels, centroids, dist_fn)
            new_centroids = centroids.copy()
            for c in range(self.n_clusters):
                members = X[labels == c]
                new_centroids[c] = arithmetic_mean_centroid(members)
            shift = float(np.linalg.norm(new_centroids - centroids))
            centroids = new_centroids
            inert = inertia_from_assignment(X, labels, centroids, dist_fn)
            history.append({"iter": it, "inertia": inert, "centroid_shift": shift})
            if shift <= self.tol:
                break

        return ClusteringResult(
            labels=labels,
            centroids=centroids,
            inertia=inertia_from_assignment(X, labels, centroids, dist_fn),
            n_iter=len(history),
            history=history,
            meta={
                "algorithm": "K-MDTSC",
                "distance": "euclidean_frobenius",
                "centroid": "arithmetic_mean",
                "init_indices": init_idx.tolist(),
            },
        )

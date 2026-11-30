"""K-DTW-MDTSC: K-means-style clustering with multivariate DTW distances.

Supports three distance formulations and two centroid updates so that
ablations can isolate alignment strategy vs. barycenter mechanism.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from kdtw_mdtsc.algorithms.kmeans_base import (
    ClusteringResult,
    assign_labels,
    init_centroids_from_data,
    inertia_from_assignment,
    repair_empty_clusters,
)
from kdtw_mdtsc.centroids.arithmetic import arithmetic_mean_centroid
from kdtw_mdtsc.centroids.dba import dba_centroid
from kdtw_mdtsc.distances.dtw import Formulation, get_distance_fn

CentroidMode = Literal["arithmetic", "dba"]


class KDTWMDTSC:
    def __init__(
        self,
        n_clusters: int,
        formulation: Formulation = "shared",
        centroid_mode: CentroidMode = "dba",
        window: int | None = None,
        max_iter: int = 50,
        dba_inner_iter: int = 5,
        tol: float = 1e-6,
        random_state: int | None = 0,
        init_indices: np.ndarray | None = None,
    ):
        self.n_clusters = n_clusters
        self.formulation = formulation
        self.centroid_mode = centroid_mode
        self.window = window
        self.max_iter = max_iter
        self.dba_inner_iter = dba_inner_iter
        self.tol = tol
        self.random_state = random_state
        self.init_indices = init_indices

    def fit(self, X: np.ndarray) -> ClusteringResult:
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        centroids, init_idx = init_centroids_from_data(
            X, self.n_clusters, rng, self.init_indices
        )
        dist_fn = get_distance_fn(self.formulation, window=self.window)
        history = []
        labels = np.full(X.shape[0], -1)

        for it in range(self.max_iter):
            labels, _ = assign_labels(X, centroids, dist_fn)
            labels, centroids = repair_empty_clusters(X, labels, centroids, dist_fn)
            new_centroids = centroids.copy()
            for c in range(self.n_clusters):
                members = X[labels == c]
                if self.centroid_mode == "arithmetic":
                    new_centroids[c] = arithmetic_mean_centroid(members)
                else:
                    # DBA is defined for shared-path MDTW; for other
                    # formulations we still use shared-path DBA as an
                    # alignment-aware update, documented in meta.
                    new_centroids[c] = dba_centroid(
                        members,
                        init=centroids[c],
                        n_iter=self.dba_inner_iter,
                        window=self.window,
                    )
            shift = float(np.mean(np.abs(new_centroids - centroids)))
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
                "algorithm": "K-DTW-MDTSC",
                "formulation": self.formulation,
                "centroid": self.centroid_mode,
                "window": self.window,
                "init_indices": init_idx.tolist(),
            },
        )

"""Flattened Euclidean K-means on concatenated channels (control baseline)."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from kdtw_mdtsc.algorithms.kmeans_base import ClusteringResult


class FlattenedEuclideanKMeans:
    def __init__(
        self,
        n_clusters: int,
        max_iter: int = 100,
        random_state: int | None = 0,
        init_indices: np.ndarray | None = None,
    ):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        self.init_indices = init_indices

    def fit(self, X: np.ndarray) -> ClusteringResult:
        X = np.asarray(X, dtype=float)
        n, T, D = X.shape
        flat = X.reshape(n, T * D)
        if self.init_indices is not None:
            init = flat[np.asarray(self.init_indices)]
            km = KMeans(
                n_clusters=self.n_clusters,
                init=init,
                n_init=1,
                max_iter=self.max_iter,
                random_state=self.random_state,
            )
        else:
            km = KMeans(
                n_clusters=self.n_clusters,
                n_init=10,
                max_iter=self.max_iter,
                random_state=self.random_state,
            )
        labels = km.fit_predict(flat)
        centroids = km.cluster_centers_.reshape(self.n_clusters, T, D)
        return ClusteringResult(
            labels=labels,
            centroids=centroids,
            inertia=float(km.inertia_),
            n_iter=int(km.n_iter_),
            history=[],
            meta={
                "algorithm": "FlattenedEuclideanKMeans",
                "distance": "euclidean_flattened",
                "centroid": "arithmetic_mean",
            },
        )

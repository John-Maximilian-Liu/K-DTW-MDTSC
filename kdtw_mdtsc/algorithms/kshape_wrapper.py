"""k-Shape wrapper via tslearn (multivariate via channel concatenation).

The original K-MDTSC paper feeds k-Shape a channel-concatenated univariate
series. We preserve that protocol and document it in result meta.
"""

from __future__ import annotations

import numpy as np
from tslearn.clustering import KShape
from tslearn.preprocessing import TimeSeriesScalerMeanVariance

from kdtw_mdtsc.algorithms.kmeans_base import ClusteringResult


class KShapeClusterer:
    def __init__(
        self,
        n_clusters: int,
        max_iter: int = 50,
        random_state: int | None = 0,
        multivariate_mode: str = "concatenate",
    ):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        self.multivariate_mode = multivariate_mode

    def fit(self, X: np.ndarray) -> ClusteringResult:
        X = np.asarray(X, dtype=float)
        n, T, D = X.shape
        if self.multivariate_mode == "concatenate":
            # (n, T*D, 1) for tslearn
            X_in = X.transpose(0, 2, 1).reshape(n, T * D, 1)
        elif self.multivariate_mode == "first_channel":
            X_in = X[:, :, 0:1]
        else:
            raise ValueError(self.multivariate_mode)

        scaler = TimeSeriesScalerMeanVariance()
        X_scaled = scaler.fit_transform(X_in)
        model = KShape(
            n_clusters=self.n_clusters,
            max_iter=self.max_iter,
            random_state=self.random_state,
            verbose=False,
        )
        labels = model.fit_predict(X_scaled)
        # Map centroids back approximately to T x D by splitting concat
        centers = model.cluster_centers_  # (k, T*D, 1)
        if self.multivariate_mode == "concatenate":
            centroids = centers.reshape(self.n_clusters, D, T).transpose(0, 2, 1)
        else:
            centroids = np.zeros((self.n_clusters, T, D))
            centroids[:, :, 0] = centers[:, :, 0]

        return ClusteringResult(
            labels=np.asarray(labels, dtype=int),
            centroids=centroids,
            inertia=float("nan"),
            n_iter=int(getattr(model, "n_iter_", self.max_iter)),
            history=[],
            meta={
                "algorithm": "k-Shape",
                "multivariate_mode": self.multivariate_mode,
                "note": "k-Shape receives channel-concatenated univariate series",
            },
        )

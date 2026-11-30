"""DTW k-medoids using shared-path multivariate DTW (PAM-lite)."""

from __future__ import annotations

import numpy as np

from kdtw_mdtsc.algorithms.kmeans_base import ClusteringResult
from kdtw_mdtsc.distances.dtw import Formulation, pairwise_distance_matrix


class DTWKMedoids:
    def __init__(
        self,
        n_clusters: int,
        formulation: Formulation = "shared",
        window: int | None = None,
        max_iter: int = 50,
        random_state: int | None = 0,
        init_indices: np.ndarray | None = None,
    ):
        self.n_clusters = n_clusters
        self.formulation = formulation
        self.window = window
        self.max_iter = max_iter
        self.random_state = random_state
        self.init_indices = init_indices

    def fit(self, X: np.ndarray) -> ClusteringResult:
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        rng = np.random.default_rng(self.random_state)
        D = pairwise_distance_matrix(
            X, formulation=self.formulation, window=self.window
        )
        if self.init_indices is not None:
            medoids = np.asarray(self.init_indices, dtype=int).copy()
        else:
            medoids = rng.choice(n, size=self.n_clusters, replace=False)

        history = []
        labels = np.full(n, -1)
        for it in range(self.max_iter):
            # Assign
            labels = D[:, medoids].argmin(axis=1)
            # Update medoids
            new_medoids = medoids.copy()
            for c in range(self.n_clusters):
                members = np.where(labels == c)[0]
                if len(members) == 0:
                    # steal farthest point from largest cluster
                    sizes = np.bincount(labels, minlength=self.n_clusters)
                    donor = int(np.argmax(sizes))
                    donor_members = np.where(labels == donor)[0]
                    costs = D[np.ix_(donor_members, [medoids[donor]])].ravel()
                    far = donor_members[int(np.argmax(costs))]
                    new_medoids[c] = far
                    labels[far] = c
                    members = np.array([far])
                # Choose medoid minimizing within-cluster sum
                sub = D[np.ix_(members, members)]
                costs = sub.sum(axis=1)
                new_medoids[c] = members[int(np.argmin(costs))]
            changed = not np.array_equal(new_medoids, medoids)
            medoids = new_medoids
            inert = float(D[np.arange(n), medoids[labels]].sum())
            history.append({"iter": it, "inertia": inert})
            if not changed:
                break

        centroids = X[medoids].copy()
        return ClusteringResult(
            labels=labels,
            centroids=centroids,
            inertia=float(D[np.arange(n), medoids[labels]].sum()),
            n_iter=len(history),
            history=history,
            meta={
                "algorithm": "DTW-k-medoids",
                "formulation": self.formulation,
                "medoid_indices": medoids.tolist(),
                "window": self.window,
            },
        )

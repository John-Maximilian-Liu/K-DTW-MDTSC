"""DTW k-medoids (PAM-lite) with pluggable shared / independent MDTW distances."""

from __future__ import annotations

import numpy as np

from kdtw_mdtsc.algorithms.kmeans_base import ClusteringResult
from kdtw_mdtsc.distances.dtw import Formulation, pairwise_distance_matrix


def kmedoids_from_distance_matrix(
    D: np.ndarray,
    n_clusters: int,
    init_indices: np.ndarray,
    max_iter: int = 50,
) -> tuple[np.ndarray, np.ndarray, float, int, list[dict]]:
    """Run k-medoids given a fixed pairwise distance matrix.

    Assignment and medoid updates use only ``D``; the distance formulation is
    entirely determined by how ``D`` was built. Empty clusters are repaired by
    taking the farthest member of the largest cluster (same rule for all
    formulations).
    """
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    medoids = np.asarray(init_indices, dtype=int).copy()
    if len(medoids) != n_clusters:
        raise ValueError("init_indices length must equal n_clusters")
    history: list[dict] = []
    labels = np.full(n, -1, dtype=int)
    for it in range(max_iter):
        labels = D[:, medoids].argmin(axis=1)
        new_medoids = medoids.copy()
        for c in range(n_clusters):
            members = np.where(labels == c)[0]
            if len(members) == 0:
                sizes = np.bincount(labels, minlength=n_clusters)
                donor = int(np.argmax(sizes))
                donor_members = np.where(labels == donor)[0]
                costs = D[np.ix_(donor_members, [medoids[donor]])].ravel()
                far = donor_members[int(np.argmax(costs))]
                new_medoids[c] = far
                labels[far] = c
                members = np.array([far])
            sub = D[np.ix_(members, members)]
            costs = sub.sum(axis=1)
            new_medoids[c] = members[int(np.argmin(costs))]
        changed = not np.array_equal(new_medoids, medoids)
        medoids = new_medoids
        inert = float(D[np.arange(n), medoids[labels]].sum())
        history.append({"iter": it, "inertia": inert})
        if not changed:
            break
    inertia = float(D[np.arange(n), medoids[labels]].sum())
    return labels, medoids, inertia, len(history), history


class DTWKMedoids:
    def __init__(
        self,
        n_clusters: int,
        formulation: Formulation = "shared",
        window: int | None = None,
        max_iter: int = 50,
        random_state: int | None = 0,
        init_indices: np.ndarray | None = None,
        precomputed_distances: np.ndarray | None = None,
    ):
        self.n_clusters = n_clusters
        self.formulation = formulation
        self.window = window
        self.max_iter = max_iter
        self.random_state = random_state
        self.init_indices = init_indices
        self.precomputed_distances = precomputed_distances

    def fit(self, X: np.ndarray) -> ClusteringResult:
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        rng = np.random.default_rng(self.random_state)
        if self.precomputed_distances is not None:
            D = np.asarray(self.precomputed_distances, dtype=float)
            if D.shape != (n, n):
                raise ValueError(f"precomputed_distances shape {D.shape} != {(n, n)}")
        else:
            D = pairwise_distance_matrix(
                X, formulation=self.formulation, window=self.window
            )
        if self.init_indices is not None:
            init = np.asarray(self.init_indices, dtype=int)
        else:
            init = rng.choice(n, size=self.n_clusters, replace=False)

        labels, medoids, inertia, n_iter, history = kmedoids_from_distance_matrix(
            D, self.n_clusters, init, max_iter=self.max_iter
        )
        return ClusteringResult(
            labels=labels,
            centroids=X[medoids].copy(),
            inertia=inertia,
            n_iter=n_iter,
            history=history,
            meta={
                "algorithm": "DTW-k-medoids",
                "formulation": self.formulation,
                "medoid_indices": medoids.tolist(),
                "init_indices": init.tolist(),
                "window": self.window,
                "used_precomputed_distances": self.precomputed_distances is not None,
            },
        )

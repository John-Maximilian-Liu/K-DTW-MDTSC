"""Method registry used by benchmark scripts."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from kdtw_mdtsc.algorithms import (
    DTWKMedoids,
    FlattenedEuclideanKMeans,
    KDTWMDTSC,
    KMDTSC,
    KShapeClusterer,
)


def build_estimator(method: str, n_clusters: int, seed: int, **kwargs) -> Any:
    window = kwargs.get("window", None)
    max_iter = kwargs.get("max_iter", 30)
    dba_inner_iter = kwargs.get("dba_inner_iter", 5)
    tol = kwargs.get("tol", 1e-6)
    init_indices = kwargs.get("init_indices", None)
    # Canonical aliases
    if method == "k_dtw_shared_arithmetic":
        method = "k_dtw_mdtsc"
    if method == "k_dtw_shared_dba":
        method = "shared_mdtw_dba"

    if method == "k_mdtsc":
        return KMDTSC(
            n_clusters=n_clusters,
            random_state=seed,
            max_iter=max_iter,
            tol=tol,
            init_indices=init_indices,
        )
    if method == "flattened_euclidean_kmeans":
        return FlattenedEuclideanKMeans(
            n_clusters=n_clusters,
            random_state=seed,
            max_iter=max_iter,
            init_indices=init_indices,
        )
    if method == "k_dtw_mdtsc":
        # K-DTW-MDTSC: shared MDTW + arithmetic mean (unique vs DBA: UPDATE step)
        return KDTWMDTSC(
            n_clusters=n_clusters,
            formulation="shared",
            centroid_mode="arithmetic",
            window=window,
            random_state=seed,
            max_iter=max_iter,
            dba_inner_iter=dba_inner_iter,
            tol=tol,
            init_indices=init_indices,
        )
    if method == "shared_mdtw_dba":
        # Standard shared-path MDTW + DBA baseline
        return KDTWMDTSC(
            n_clusters=n_clusters,
            formulation="shared",
            centroid_mode="dba",
            window=window,
            random_state=seed,
            max_iter=max_iter,
            dba_inner_iter=dba_inner_iter,
            tol=tol,
            init_indices=init_indices,
        )
    if method == "k_dtw_independent_dba":
        return KDTWMDTSC(
            n_clusters=n_clusters,
            formulation="independent",
            centroid_mode="dba",
            window=window,
            random_state=seed,
            max_iter=max_iter,
            dba_inner_iter=dba_inner_iter,
            tol=tol,
            init_indices=init_indices,
        )
    if method == "k_dtw_flattened_dba":
        return KDTWMDTSC(
            n_clusters=n_clusters,
            formulation="flattened",
            centroid_mode="dba",
            window=window,
            random_state=seed,
            max_iter=max_iter,
            dba_inner_iter=dba_inner_iter,
            tol=tol,
            init_indices=init_indices,
        )
    if method == "dtw_kmedoids_shared":
        return DTWKMedoids(
            n_clusters=n_clusters,
            formulation="shared",
            window=window,
            random_state=seed,
            max_iter=max_iter,
            init_indices=init_indices,
        )
    if method == "dtw_kmedoids_independent":
        return DTWKMedoids(
            n_clusters=n_clusters,
            formulation="independent",
            window=window,
            random_state=seed,
            max_iter=max_iter,
            init_indices=init_indices,
        )
    if method == "kshape_concat":
        return KShapeClusterer(
            n_clusters=n_clusters,
            random_state=seed,
            max_iter=max_iter,
            multivariate_mode="concatenate",
        )
    raise KeyError(method)


METHOD_LABELS = {
    "k_mdtsc": "K-MDTSC (Euclidean)",
    "flattened_euclidean_kmeans": "Flattened Euclidean K-means",
    "k_dtw_mdtsc": "K-DTW-MDTSC (shared MDTW + arithmetic)",
    "shared_mdtw_dba": "Shared MDTW + DBA",
    "k_dtw_shared_arithmetic": "K-DTW-MDTSC (shared MDTW + arithmetic)",
    "k_dtw_shared_dba": "Shared MDTW + DBA",
    "k_dtw_independent_dba": "Independent-channel DTW + DBA",
    "k_dtw_flattened_dba": "Flattened DTW + DBA",
    "dtw_kmedoids_shared": "Shared MDTW k-medoids",
    "dtw_kmedoids_independent": "Independent-channel DTW k-medoids",
    "kshape_concat": "k-Shape (channel-concat)",
}


def sample_init_indices(
    n_samples: int,
    n_clusters: int,
    seed: int,
) -> np.ndarray:
    """Deterministic initial sample indices shared across paired methods."""
    rng = np.random.default_rng(seed)
    return rng.choice(n_samples, size=n_clusters, replace=False)

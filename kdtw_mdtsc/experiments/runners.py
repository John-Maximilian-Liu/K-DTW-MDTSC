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
    if method == "k_mdtsc":
        return KMDTSC(n_clusters=n_clusters, random_state=seed, max_iter=max_iter)
    if method == "flattened_euclidean_kmeans":
        return FlattenedEuclideanKMeans(
            n_clusters=n_clusters, random_state=seed, max_iter=max_iter
        )
    if method == "k_dtw_shared_arithmetic":
        return KDTWMDTSC(
            n_clusters=n_clusters,
            formulation="shared",
            centroid_mode="arithmetic",
            window=window,
            random_state=seed,
            max_iter=max_iter,
        )
    if method == "k_dtw_shared_dba":
        return KDTWMDTSC(
            n_clusters=n_clusters,
            formulation="shared",
            centroid_mode="dba",
            window=window,
            random_state=seed,
            max_iter=max_iter,
        )
    if method == "k_dtw_independent_dba":
        return KDTWMDTSC(
            n_clusters=n_clusters,
            formulation="independent",
            centroid_mode="dba",
            window=window,
            random_state=seed,
            max_iter=max_iter,
        )
    if method == "k_dtw_flattened_dba":
        return KDTWMDTSC(
            n_clusters=n_clusters,
            formulation="flattened",
            centroid_mode="dba",
            window=window,
            random_state=seed,
            max_iter=max_iter,
        )
    if method == "dtw_kmedoids_shared":
        return DTWKMedoids(
            n_clusters=n_clusters,
            formulation="shared",
            window=window,
            random_state=seed,
            max_iter=max_iter,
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
    "k_dtw_shared_arithmetic": "Shared MDTW + arithmetic mean",
    "k_dtw_shared_dba": "Shared MDTW + DBA (DTW+DBA)",
    "k_dtw_independent_dba": "Independent-channel DTW + DBA",
    "k_dtw_flattened_dba": "Flattened DTW + DBA",
    "dtw_kmedoids_shared": "Shared MDTW k-medoids",
    "kshape_concat": "k-Shape (channel-concat)",
}

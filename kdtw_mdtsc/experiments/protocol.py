"""Frozen experimental protocol (see docs/PROTOCOL.md)."""

from __future__ import annotations

DEFAULT_PROTOCOL = {
    "n_clusters": "n_ground_truth_classes",
    "n_seeds": 10,
    "seeds": list(range(10)),
    "primary_metric": "ari",
    "secondary_metrics": ["ami", "runtime_sec", "rss_delta_mb", "objective"],
    "warping_window": None,  # full DTW for primary experiments; document explicitly
    "timeout_sec": 600,
    "znormalize": True,
    "merge_train_test": True,
    "statistical_unit": "dataset",
    "baseline_for_delta": "shared_dba",  # DTW+DBA shared-path
    "methods": [
        "k_mdtsc",
        "flattened_euclidean_kmeans",
        "k_dtw_shared_arithmetic",
        "k_dtw_shared_dba",
        "k_dtw_independent_dba",
        "k_dtw_flattened_dba",
        "dtw_kmedoids_shared",
        "kshape_concat",
    ],
}

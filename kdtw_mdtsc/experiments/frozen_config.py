"""Frozen configuration for the six-dataset main table and ablations.

Do not change these values between the paired K-DTW-MDTSC and shared MDTW+DBA
runs. Seeds measure initialization stability within a dataset; the dataset is
the statistical unit for cross-dataset inference.
"""

from __future__ import annotations

from copy import deepcopy

FROZEN_CONFIG = {
    "name": "uea6_main_table_v1",
    "datasets": [
        "BasicMotions",
        "RacketSports",
        "Epilepsy",
        "UWaveGestureLibrary",
        "NATOPS",
        "FingerMovements",
    ],
    "dataset_version": "uea_fullres_merged_train_test",
    "preprocess": {
        "merge_train_test": True,
        "znormalize": True,
        "channel_weights": "uniform",  # local cost ||x_t - y_s||_2^2
    },
    "distance": {
        "formulation": "shared",
        "local_cost": "squared_l2_over_channels",
        "warping_window": None,  # full DTW
    },
    "optimization": {
        "max_iter": 30,
        "tol": 1e-6,
        "dba_inner_iter": 5,
        "empty_cluster_repair": True,  # shared by both methods
    },
    "seeds": list(range(10)),  # predetermined; shared init indices per seed
    "timeout_sec": 900,
    "n_clusters": "n_ground_truth_classes",
    # Canonical names for the paired comparison:
    # K-DTW-MDTSC = shared MDTW + arithmetic mean (K-MDTSC skeleton)
    # shared_mdtw_dba = shared MDTW + DBA (standard elastic baseline)
    "paired_methods": ["k_dtw_mdtsc", "shared_mdtw_dba"],
    "ablation_note": (
        "Under identical shared-path MDTW, the two methods differ only in the "
        "prototype-update step (arithmetic mean vs DBA). Assignment is identical."
    ),
}


def get_frozen_config() -> dict:
    return deepcopy(FROZEN_CONFIG)

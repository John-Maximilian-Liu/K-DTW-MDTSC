"""Pointwise arithmetic mean centroid (original K-MDTSC update).

Note: under a DTW objective, arithmetic averaging does not guarantee
monotone decrease of the DTW within-cluster sum of distances.
"""

from __future__ import annotations

import numpy as np


def arithmetic_mean_centroid(members: np.ndarray) -> np.ndarray:
    """Mean over samples. members: (n, T, D) -> (T, D)."""
    members = np.asarray(members, dtype=float)
    if members.ndim != 3:
        raise ValueError(f"Expected (n,T,D), got {members.shape}")
    if members.shape[0] == 0:
        raise ValueError("Empty cluster")
    return members.mean(axis=0)

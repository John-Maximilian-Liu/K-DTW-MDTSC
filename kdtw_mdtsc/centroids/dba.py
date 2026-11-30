"""DTW Barycenter Averaging (DBA) for multivariate shared-path DTW.

Implements Petitjean et al. DBA using shared-path MDTW alignments so that
all channels share the same warping path when associating sample timesteps
to barycenter timesteps.
"""

from __future__ import annotations

import numpy as np

from kdtw_mdtsc.distances.dtw import shared_path_mdtw_path


def dba_update(
    members: np.ndarray,
    centroid: np.ndarray,
    window: int | None = None,
) -> np.ndarray:
    """One DBA iteration given current centroid. members: (n, T, D)."""
    members = np.asarray(members, dtype=float)
    centroid = np.asarray(centroid, dtype=float)
    T, D = centroid.shape
    acc = np.zeros((T, D), dtype=float)
    counts = np.zeros(T, dtype=float)
    for series in members:
        _, path = shared_path_mdtw_path(centroid, series, window=window)
        for i_c, i_s in path:
            acc[i_c] += series[i_s]
            counts[i_c] += 1.0
    counts = np.maximum(counts, 1.0)
    return acc / counts[:, None]


def dba_centroid(
    members: np.ndarray,
    init: np.ndarray | None = None,
    n_iter: int = 10,
    window: int | None = None,
) -> np.ndarray:
    """Compute DBA barycenter for a set of multivariate series."""
    members = np.asarray(members, dtype=float)
    if members.shape[0] == 0:
        raise ValueError("Empty cluster")
    if init is None:
        centroid = members[0].copy()
    else:
        centroid = np.asarray(init, dtype=float).copy()
    for _ in range(n_iter):
        centroid = dba_update(members, centroid, window=window)
    return centroid

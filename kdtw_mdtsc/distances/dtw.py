"""Multivariate DTW formulations used in the research experiments.

Three formulations are implemented and must not be conflated:

1. Flattened DTW
   Concatenate channels into a length-(T*D) univariate series, then run
   univariate DTW. The warping path may cross channel boundaries.

2. Independent-channel DTW
   Run univariate DTW on each channel and sum the distances. Each channel
   has its own warping path (inter-channel temporal order is not preserved).

3. Shared-path multivariate DTW (dependent / MDTW)
   At each time step compare D-dimensional vectors with local cost
   ||x_t - y_s||_2^2 and compute a single warping path over the T x T grid.
   This preserves inter-channel temporal relationships.

Sakoe-Chiba band window is optional (fraction of series length).
"""

from __future__ import annotations

from typing import Callable, Literal

import numpy as np

from kdtw_mdtsc.distances.dtw_numba import (
    _dtw_univariate_numba,
    _shared_mdtw_numba,
    _shared_mdtw_path_numba,
    window_to_int,
)

Formulation = Literal["flattened", "independent", "shared"]


def dtw_univariate(
    x: np.ndarray,
    y: np.ndarray,
    window: int | None = None,
    return_cost: bool = False,
) -> float | tuple[float, np.ndarray]:
    """Squared-cost DTW between two univariate series."""
    x = np.ascontiguousarray(x, dtype=np.float64).ravel()
    y = np.ascontiguousarray(y, dtype=np.float64).ravel()
    if return_cost:
        # Path reconstruction still needs the cost matrix (Python fallback).
        n, m = len(x), len(y)
        cost = np.full((n + 1, m + 1), np.inf)
        cost[0, 0] = 0.0
        w = window
        for i in range(1, n + 1):
            if w is None:
                j_start, j_end = 1, m + 1
            else:
                center = int(round((i - 1) * (m - 1) / max(n - 1, 1))) + 1
                j_start = max(1, center - w)
                j_end = min(m + 1, center + w + 1)
            for j in range(j_start, j_end):
                c = (x[i - 1] - y[j - 1]) ** 2
                cost[i, j] = c + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
        return float(cost[n, m]), cost
    return float(_dtw_univariate_numba(x, y, window_to_int(window)))


def dtw_path_univariate(
    x: np.ndarray,
    y: np.ndarray,
    window: int | None = None,
) -> tuple[float, list[tuple[int, int]]]:
    """Return DTW distance and warping path (0-based indices into x,y)."""
    dist, cost = dtw_univariate(x, y, window=window, return_cost=True)
    n = len(np.asarray(x).ravel())
    m = len(np.asarray(y).ravel())
    i, j = n, m
    path: list[tuple[int, int]] = []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        candidates = [
            (cost[i - 1, j - 1], i - 1, j - 1),
            (cost[i - 1, j], i - 1, j),
            (cost[i, j - 1], i, j - 1),
        ]
        _, i, j = min(candidates, key=lambda t: t[0])
    path.reverse()
    return float(dist), path


def flattened_dtw(
    x: np.ndarray,
    y: np.ndarray,
    window: int | None = None,
) -> float:
    """DTW after concatenating channels along the time axis (T*D length)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    # Channel-major flatten: [ch0_t0..ch0_tT, ch1_t0..] would also cross
    # boundaries; we use time-major C-order flatten which concatenates
    # channel values within each timestep then advances time — still allows
    # paths that match end of one channel block with start of another when
    # using pure channel-concatenation. Here we explicitly concatenate
    # channels as separate contiguous blocks (as naive K-MDTSC+DTW would).
    xf = np.concatenate([x[:, d] for d in range(x.shape[1])], axis=0)
    yf = np.concatenate([y[:, d] for d in range(y.shape[1])], axis=0)
    return float(dtw_univariate(xf, yf, window=window))


def flattened_dtw_path(
    x: np.ndarray,
    y: np.ndarray,
    window: int | None = None,
) -> tuple[float, list[tuple[int, int]], int]:
    """Flattened DTW with path. Returns (dist, path, channel_length T)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    T = x.shape[0]
    xf = np.concatenate([x[:, d] for d in range(x.shape[1])], axis=0)
    yf = np.concatenate([y[:, d] for d in range(y.shape[1])], axis=0)
    dist, path = dtw_path_univariate(xf, yf, window=window)
    return dist, path, T


def path_crosses_channel_boundary(
    path: list[tuple[int, int]],
    T: int,
    D: int,
) -> dict:
    """Detect flattened-path matches that cross channel block boundaries.

    Flattened indices map as: index = channel * T + time.
    A boundary violation is a path cell where the channel of i differs from
    the channel of j, or where consecutive path steps jump across a channel
    cut in a way that pairs end-of-channel-c with start-of-channel-c'.
    """
    violations = []
    for ii, jj in path:
        ch_i, t_i = divmod(ii, T) if False else (ii // T, ii % T)
        ch_j, t_j = jj // T, jj % T
        # Cross-channel pairing: matching time from different channel blocks.
        if ch_i != ch_j:
            violations.append(
                {
                    "type": "channel_mismatch",
                    "i": ii,
                    "j": jj,
                    "ch_i": int(ch_i),
                    "ch_j": int(ch_j),
                    "t_i": int(t_i),
                    "t_j": int(t_j),
                }
            )
        # Boundary-adjacent: i near end of a channel block, j near start of another.
        if T >= 2:
            near_end_i = (ii % T) >= T - 2
            near_start_j = (jj % T) <= 1
            if near_end_i and near_start_j and (ii // T) != (jj // T):
                violations.append(
                    {
                        "type": "boundary_adjacency",
                        "i": ii,
                        "j": jj,
                        "ch_i": int(ii // T),
                        "ch_j": int(jj // T),
                    }
                )
    # Also flag transitions that jump across a channel cut in one series
    # while staying continuous in the other.
    cut_crossings = 0
    for (i0, j0), (i1, j1) in zip(path, path[1:]):
        for a0, a1 in ((i0, i1), (j0, j1)):
            if a0 // T != a1 // T and (a1 - a0) == 1:
                # stepping into next channel block
                cut_crossings += 1
    return {
        "n_path_cells": len(path),
        "n_channel_mismatch": sum(1 for v in violations if v["type"] == "channel_mismatch"),
        "n_boundary_adjacency": sum(1 for v in violations if v["type"] == "boundary_adjacency"),
        "n_cut_step_crossings": cut_crossings,
        "violations": violations[:50],
        "has_cross_channel_violation": bool(violations) or cut_crossings > 0,
        "T": T,
        "D": D,
    }


def independent_channel_dtw(
    x: np.ndarray,
    y: np.ndarray,
    window: int | None = None,
) -> float:
    """Sum of per-channel univariate DTW distances."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
        y = y[:, None]
    if x.shape[1] != y.shape[1]:
        raise ValueError("Channel count mismatch")
    total = 0.0
    for d in range(x.shape[1]):
        total += float(dtw_univariate(x[:, d], y[:, d], window=window))
    return total


def shared_path_mdtw(
    x: np.ndarray,
    y: np.ndarray,
    window: int | None = None,
    return_cost: bool = False,
) -> float | tuple[float, np.ndarray]:
    """Shared-path multivariate DTW with local cost ||x_t - y_s||_2^2."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    if x.shape[1] != y.shape[1]:
        raise ValueError("Channel count mismatch")
    if return_cost:
        n, m = x.shape[0], y.shape[0]
        cost = np.full((n + 1, m + 1), np.inf)
        cost[0, 0] = 0.0
        for i in range(1, n + 1):
            if window is None:
                j_start, j_end = 1, m + 1
            else:
                center = int(round((i - 1) * (m - 1) / max(n - 1, 1))) + 1
                j_start = max(1, center - window)
                j_end = min(m + 1, center + window + 1)
            xi = x[i - 1]
            for j in range(j_start, j_end):
                c = float(np.sum((xi - y[j - 1]) ** 2))
                cost[i, j] = c + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
        return float(cost[n, m]), cost
    return float(_shared_mdtw_numba(x, y, window_to_int(window)))


def shared_path_mdtw_path(
    x: np.ndarray,
    y: np.ndarray,
    window: int | None = None,
) -> tuple[float, list[tuple[int, int]]]:
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    dist, pi, pj = _shared_mdtw_path_numba(x, y, window_to_int(window))
    path = [(int(pi[t]), int(pj[t])) for t in range(len(pi))]
    return float(dist), path


def get_distance_fn(
    formulation: Formulation,
    window: int | None = None,
) -> Callable[[np.ndarray, np.ndarray], float]:
    if formulation == "flattened":
        return lambda a, b: flattened_dtw(a, b, window=window)
    if formulation == "independent":
        return lambda a, b: independent_channel_dtw(a, b, window=window)
    if formulation == "shared":
        return lambda a, b: float(shared_path_mdtw(a, b, window=window))
    raise ValueError(f"Unknown formulation: {formulation}")


def pairwise_distance_matrix(
    X: np.ndarray,
    Y: np.ndarray | None = None,
    formulation: Formulation | Literal["euclidean"] = "shared",
    window: int | None = None,
) -> np.ndarray:
    """Pairwise distances. X shaped (N, T, D).

    When ``Y is None``, exploits symmetry (D[i,j]=D[j,i], diag=0).
    """
    X = np.asarray(X, dtype=float)
    if formulation == "euclidean":
        from .euclidean import euclidean_mdtsc

        fn = euclidean_mdtsc
    else:
        fn = get_distance_fn(formulation, window=window)

    if Y is None:
        n = X.shape[0]
        out = np.zeros((n, n), dtype=float)
        for i in range(n):
            for j in range(i + 1, n):
                d = fn(X[i], X[j])
                out[i, j] = d
                out[j, i] = d
        return out

    Y = np.asarray(Y, dtype=float)
    n, m = X.shape[0], Y.shape[0]
    out = np.empty((n, m), dtype=float)
    for i in range(n):
        for j in range(m):
            out[i, j] = fn(X[i], Y[j])
    return out

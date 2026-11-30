"""Numba-accelerated DTW kernels (same semantics as dtw.py)."""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _dtw_univariate_numba(x: np.ndarray, y: np.ndarray, window: int) -> float:
    n = x.shape[0]
    m = y.shape[0]
    # Use flat DP of size (n+1)*(m+1) would be large; 2-row is enough for distance
    # but path needs full matrix. For distance-only use classic O(nm) matrix.
    cost = np.empty((n + 1, m + 1))
    for i in range(n + 1):
        for j in range(m + 1):
            cost[i, j] = np.inf
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        if window < 0:
            j_start = 1
            j_end = m + 1
        else:
            center = int(round(((i - 1) * (m - 1)) / max(n - 1, 1))) + 1
            j_start = max(1, center - window)
            j_end = min(m + 1, center + window + 1)
        xi = x[i - 1]
        for j in range(j_start, j_end):
            c = (xi - y[j - 1]) ** 2
            best = cost[i - 1, j]
            if cost[i, j - 1] < best:
                best = cost[i, j - 1]
            if cost[i - 1, j - 1] < best:
                best = cost[i - 1, j - 1]
            cost[i, j] = c + best
    return cost[n, m]


@njit(cache=True)
def _shared_mdtw_numba(x: np.ndarray, y: np.ndarray, window: int) -> float:
    n = x.shape[0]
    m = y.shape[0]
    d = x.shape[1]
    cost = np.empty((n + 1, m + 1))
    for i in range(n + 1):
        for j in range(m + 1):
            cost[i, j] = np.inf
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        if window < 0:
            j_start = 1
            j_end = m + 1
        else:
            center = int(round(((i - 1) * (m - 1)) / max(n - 1, 1))) + 1
            j_start = max(1, center - window)
            j_end = min(m + 1, center + window + 1)
        for j in range(j_start, j_end):
            c = 0.0
            for k in range(d):
                diff = x[i - 1, k] - y[j - 1, k]
                c += diff * diff
            best = cost[i - 1, j]
            if cost[i, j - 1] < best:
                best = cost[i, j - 1]
            if cost[i - 1, j - 1] < best:
                best = cost[i - 1, j - 1]
            cost[i, j] = c + best
    return cost[n, m]


@njit(cache=True)
def _shared_mdtw_path_numba(x: np.ndarray, y: np.ndarray, window: int):
    n = x.shape[0]
    m = y.shape[0]
    d = x.shape[1]
    cost = np.empty((n + 1, m + 1))
    for i in range(n + 1):
        for j in range(m + 1):
            cost[i, j] = np.inf
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        if window < 0:
            j_start = 1
            j_end = m + 1
        else:
            center = int(round(((i - 1) * (m - 1)) / max(n - 1, 1))) + 1
            j_start = max(1, center - window)
            j_end = min(m + 1, center + window + 1)
        for j in range(j_start, j_end):
            c = 0.0
            for k in range(d):
                diff = x[i - 1, k] - y[j - 1, k]
                c += diff * diff
            best = cost[i - 1, j]
            if cost[i, j - 1] < best:
                best = cost[i, j - 1]
            if cost[i - 1, j - 1] < best:
                best = cost[i - 1, j - 1]
            cost[i, j] = c + best
    # Backtrack into fixed-size arrays
    max_len = n + m + 1
    pi = np.empty(max_len, dtype=np.int64)
    pj = np.empty(max_len, dtype=np.int64)
    i = n
    j = m
    length = 0
    while i > 0 and j > 0:
        pi[length] = i - 1
        pj[length] = j - 1
        length += 1
        a = cost[i - 1, j - 1]
        b = cost[i - 1, j]
        c = cost[i, j - 1]
        if a <= b and a <= c:
            i -= 1
            j -= 1
        elif b <= c:
            i -= 1
        else:
            j -= 1
    # reverse
    out_i = np.empty(length, dtype=np.int64)
    out_j = np.empty(length, dtype=np.int64)
    for t in range(length):
        out_i[t] = pi[length - 1 - t]
        out_j[t] = pj[length - 1 - t]
    return cost[n, m], out_i, out_j


def window_to_int(window: int | None) -> int:
    return -1 if window is None else int(window)

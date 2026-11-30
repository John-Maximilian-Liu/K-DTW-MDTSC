"""Original K-MDTSC generalized Euclidean distance (Electronics 2021).

For two synchronous multivariate series X, Y in R^{T x D}:

    d(X, Y) = (sum_{t=0}^{T-1} sum_{d=0}^{D-1} |X[t,d] - Y[t,d]|^L )^{1/L}

with L=2 (Euclidean). Equivalently, Frobenius norm of X - Y.
"""

from __future__ import annotations

import numpy as np


def euclidean_mdtsc(x: np.ndarray, y: np.ndarray, p: float = 2.0) -> float:
    """K-MDTSC generalized distance between two T x D series."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"Shape mismatch: {x.shape} vs {y.shape}")
    diff = np.abs(x - y)
    if p == 2.0:
        return float(np.linalg.norm(diff))
    return float(np.sum(diff**p) ** (1.0 / p))


def pairwise_euclidean_mdtsc(X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
    """Pairwise Frobenius distances. X,Y shaped (N, T, D)."""
    X = np.asarray(X, dtype=float)
    if Y is None:
        Y = X
    else:
        Y = np.asarray(Y, dtype=float)
    n, m = X.shape[0], Y.shape[0]
    D = np.empty((n, m), dtype=float)
    for i in range(n):
        for j in range(m):
            D[i, j] = euclidean_mdtsc(X[i], Y[j])
    return D

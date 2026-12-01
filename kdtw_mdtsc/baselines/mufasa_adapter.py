"""Thin adapter around the pinned official MUFASA implementation.

Upstream: third_party/MUFASA @ 9c05d415efee81fca1a87c1e91623db613ea2ecc
Native code uses unseeded numpy RNG; we set np.random.seed(seed) before each call.
Input layout: (N, T, D) as in the author H5 archive.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

MUFASA_ROOT = Path("/workspace/third_party/MUFASA/Clustering")
MUFASA_COMMIT = "9c05d415efee81fca1a87c1e91623db613ea2ecc"


def _ensure_path():
    root = str(MUFASA_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def run_mufasa(
    X: np.ndarray,
    n_clusters: int,
    seed: int,
    max_iter: int = 100,
    centroid_init: str = "zero",
) -> dict:
    """Run official MUFASA; return labels, runtime, meta.

    Compatibility: no source patch required for basic call. Progress bars from
    tqdm remain; set TQDM_DISABLE where supported via env.
    """
    _ensure_path()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    # Reduce tqdm noise
    os.environ["TQDM_DISABLE"] = "1"

    from MUFASA.MUFASA import MUFASA  # type: ignore

    X = np.asarray(X, dtype=float)
    if X.ndim != 3:
        raise ValueError(f"MUFASA expects (N,T,D), got {X.shape}")
    np.random.seed(seed)
    t0 = time.perf_counter()
    clusters = MUFASA(X, n_clusters, centroid_init=centroid_init, max_iter=max_iter)
    elapsed = time.perf_counter() - t0
    labels = np.full(X.shape[0], -1, dtype=int)
    for i, (_cent, members) in enumerate(clusters):
        for j in members:
            labels[j] = i
    if np.any(labels < 0):
        raise RuntimeError("MUFASA left unassigned samples")
    return {
        "labels": labels,
        "runtime_sec": float(elapsed),
        "meta": {
            "algorithm": "MUFASA",
            "upstream_commit": MUFASA_COMMIT,
            "seed": seed,
            "centroid_init": centroid_init,
            "max_iter": max_iter,
            "randomness": "np.random.seed(seed) before call; upstream uses randint/choice",
        },
    }

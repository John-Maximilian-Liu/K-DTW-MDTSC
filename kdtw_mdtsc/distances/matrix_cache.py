"""Disk-backed symmetric pairwise DTW matrix cache with atomic writes."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from kdtw_mdtsc.distances.dtw import pairwise_distance_matrix


def matrix_path(cache_dir: Path, dataset: str, formulation: str, x_sha: str) -> Path:
    return cache_dir / f"{dataset}__{formulation}__{x_sha[:16]}.npz"


def meta_path(cache_dir: Path, dataset: str, formulation: str, x_sha: str) -> Path:
    return cache_dir / f"{dataset}__{formulation}__{x_sha[:16]}.meta.json"


def load_or_compute_matrix(
    X: np.ndarray,
    *,
    dataset: str,
    formulation: str,
    x_sha: str,
    cache_dir: Path,
    window: int | None = None,
) -> tuple[np.ndarray, dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    mp = matrix_path(cache_dir, dataset, formulation, x_sha)
    metap = meta_path(cache_dir, dataset, formulation, x_sha)
    if mp.exists() and metap.exists():
        D = np.load(mp)
        meta = json.loads(metap.read_text())
        meta["cache_hit"] = True
        return D, meta

    t0 = time.perf_counter()
    D = pairwise_distance_matrix(X, formulation=formulation, window=window)
    elapsed = time.perf_counter() - t0
    tmp = mp.with_suffix(".tmp.npy")
    np.save(tmp, D)
    tmp.replace(mp)  # atomic on same filesystem
    meta = {
        "dataset": dataset,
        "formulation": formulation,
        "x_sha256": x_sha,
        "shape": list(D.shape),
        "precompute_sec": float(elapsed),
        "window": window,
        "cache_hit": False,
    }
    metap.write_text(json.dumps(meta, indent=2))
    return D, meta

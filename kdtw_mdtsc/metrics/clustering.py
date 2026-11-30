"""External clustering metrics and resource measurement helpers."""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import psutil
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score


def peak_rss_mb() -> float:
    proc = psutil.Process()
    return proc.memory_info().rss / (1024 * 1024)


def evaluate_clustering(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    objective_value: float | None = None,
) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "ami": float(adjusted_mutual_info_score(y_true, y_pred)),
    }
    if objective_value is not None and np.isfinite(objective_value):
        out["objective"] = float(objective_value)
    return out


def timed_fit(
    fit_fn: Callable[[], Any],
) -> tuple[Any, dict[str, float]]:
    """Run fit_fn measuring wall time and peak RSS delta approximation."""
    rss_before = peak_rss_mb()
    t0 = time.perf_counter()
    result = fit_fn()
    elapsed = time.perf_counter() - t0
    rss_after = peak_rss_mb()
    return result, {
        "runtime_sec": float(elapsed),
        "rss_before_mb": float(rss_before),
        "rss_after_mb": float(rss_after),
        "rss_delta_mb": float(max(0.0, rss_after - rss_before)),
    }

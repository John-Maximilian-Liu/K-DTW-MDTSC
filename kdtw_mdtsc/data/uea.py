"""UEA Multivariate Time Series Archive loaders via aeon.

Protocol notes (aligned with MUFASA / SIGMOD 2026 reporting practice):
- Clustering uses the merged train+test partition (unsupervised).
- Class labels are used only for external evaluation (ARI/AMI).
- Full-resolution subset and downsampled-archive runs must never be mixed
  in the same result table.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from aeon.datasets import load_classification
from sklearn.preprocessing import LabelEncoder

FULLRES_SUBSET = [
    {
        "name": "BasicMotions",
        "purpose": "Small end-to-end reproducibility; inspect centroids/paths",
    },
    {
        "name": "RacketSports",
        "purpose": "Short sequences; limited warping space",
    },
    {
        "name": "Epilepsy",
        "purpose": "Low-dimensional human activity",
    },
    {
        "name": "UWaveGestureLibrary",
        "purpose": "Gesture speed variation robustness",
    },
    {
        "name": "NATOPS",
        "purpose": "Short high-dimensional (24 ch); shared vs independent paths",
    },
    {
        "name": "FingerMovements",
        "purpose": "High-dimensional binary MTS",
    },
]


@dataclass
class UEADataset:
    name: str
    X: np.ndarray  # (N, T, D) after transpose from aeon (N, D, T)
    y: np.ndarray  # integer labels
    y_raw: np.ndarray
    n_classes: int
    version: str = "uea_fullres_merged_train_test"

    @property
    def shape_str(self) -> str:
        n, t, d = self.X.shape
        return f"{n} samples, {d} x {t}"


def _to_ntd(X: np.ndarray) -> np.ndarray:
    """aeon returns (N, D, T); convert to (N, T, D)."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 3:
        raise ValueError(f"Expected 3D array, got {X.shape}")
    return np.transpose(X, (0, 2, 1))


def load_uea_dataset(
    name: str,
    merge_train_test: bool = True,
    znormalize: bool = True,
) -> UEADataset:
    X, y = load_classification(name, split=None if merge_train_test else "train")
    X = _to_ntd(X)
    y_raw = np.asarray(y)
    y_enc = LabelEncoder().fit_transform(y_raw)
    if znormalize:
        # Per-series, per-channel z-normalization (common MTS practice)
        mean = X.mean(axis=1, keepdims=True)
        std = X.std(axis=1, keepdims=True)
        std = np.where(std < 1e-8, 1.0, std)
        X = (X - mean) / std
    return UEADataset(
        name=name,
        X=X,
        y=y_enc,
        y_raw=y_raw,
        n_classes=int(len(np.unique(y_enc))),
        version="uea_fullres_merged_train_test" if merge_train_test else "uea_fullres_train",
    )


def load_uea_subset(
    names: list[str] | None = None,
    **kwargs,
) -> list[UEADataset]:
    if names is None:
        names = [d["name"] for d in FULLRES_SUBSET]
    out = []
    for name in names:
        out.append(load_uea_dataset(name, **kwargs))
    return out

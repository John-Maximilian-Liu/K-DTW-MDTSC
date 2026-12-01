"""Loader for the MUFASA author-released UEA clustering H5 archive.

Data layout (verified): X shaped (N, T, D), already z-normalized (mean≈0, std≈1).
Labels are external evaluation only; known K = n_unique_labels.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

ARCHIVE_ROOT = Path(
    "/workspace/data/mufasa/downsampled_clustering/z_norm_mul_data_concat_downsampled_V2"
)

EXPLORATORY_SIX = [
    "BasicMotions",
    "RacketSports",
    "Epilepsy",
    "UWaveGestureLibrary",
    "NATOPS",
    "FingerMovements",
]

UEA30 = [
    "ArticularyWordRecognition",
    "AtrialFibrillation",
    "BasicMotions",
    "CharacterTrajectories",
    "Cricket",
    "DuckDuckGeese",
    "Epilepsy",
    "EthanolConcentration",
    "ERing",
    "FingerMovements",
    "HandMovementDirection",
    "Handwriting",
    "Heartbeat",
    "JapaneseVowels",
    "Libras",
    "LSST",
    "MotorImagery",
    "NATOPS",
    "PenDigits",
    "PEMS-SF",
    "PhonemeSpectra",
    "RacketSports",
    "SelfRegulationSCP1",
    "SelfRegulationSCP2",
    "SpokenArabicDigits",
    "StandWalkJump",
    "UWaveGestureLibrary",
    "EigenWorms",
    "FaceDetection",
    "InsectWingbeat",
]


@dataclass
class MufasaDataset:
    name: str
    X: np.ndarray  # (N, T, D)
    y: np.ndarray
    n_classes: int
    version: str
    observation_ids: np.ndarray
    x_sha256: str

    @property
    def shape_str(self) -> str:
        n, t, d = self.X.shape
        return f"{n} samples, {d} x {t}"


def list_archive_datasets(root: Path = ARCHIVE_ROOT) -> list[str]:
    names = []
    for d in sorted(root.iterdir()):
        if (d / f"{d.name}_DATA.h5").exists():
            names.append(d.name)
    return names


def load_mufasa_dataset(
    name: str,
    root: Path = ARCHIVE_ROOT,
    version: str = "mufasa_downsampled_clustering_V2",
) -> MufasaDataset:
    dp = root / name / f"{name}_DATA.h5"
    lp = root / name / f"{name}_LABEL.h5"
    if not dp.exists() or not lp.exists():
        raise FileNotFoundError(f"Missing H5 for {name} under {root}")
    with h5py.File(dp, "r") as f:
        X = np.array(f["data"], dtype=np.float64)
    with h5py.File(lp, "r") as f:
        y = np.array(f["data"]).ravel()
    if X.ndim != 3:
        raise ValueError(f"{name}: expected 3D X, got {X.shape}")
    # Preserve supplied order; stable observation IDs = row index in archive
    obs = np.arange(X.shape[0], dtype=np.int64)
    sha = hashlib.sha256(X.tobytes()).hexdigest()
    # Encode labels to 0..K-1 for sklearn metrics while preserving partition
    # structure (order of unique by first appearance).
    _, y_enc = np.unique(y, return_inverse=True)
    return MufasaDataset(
        name=name,
        X=X,
        y=y_enc.astype(int),
        n_classes=int(len(np.unique(y_enc))),
        version=version,
        observation_ids=obs,
        x_sha256=sha,
    )


def additional_24() -> list[str]:
    return [n for n in UEA30 if n not in EXPLORATORY_SIX]


def write_partition_manifest(path: Path) -> dict:
    man = {
        "uea30": UEA30,
        "exploratory_six": EXPLORATORY_SIX,
        "additional_24": additional_24(),
        "n_uea30": len(UEA30),
        "n_exploratory": len(EXPLORATORY_SIX),
        "n_additional": len(additional_24()),
    }
    assert len(man["uea30"]) == 30
    assert len(set(man["uea30"])) == 30
    assert len(man["exploratory_six"]) == 6
    assert len(man["additional_24"]) == 24
    assert set(man["exploratory_six"]).isdisjoint(man["additional_24"])
    assert set(man["exploratory_six"]) | set(man["additional_24"]) == set(man["uea30"])
    path.write_text(json.dumps(man, indent=2))
    return man

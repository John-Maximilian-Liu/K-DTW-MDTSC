"""Unified run-level results store (JSONL + CSV aggregation)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


class ResultsDB:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("")

    def append(self, record: dict[str, Any]) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(record, default=_json_default) + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        rows = []
        if not self.path.exists() or self.path.stat().st_size == 0:
            return rows
        with self.path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.read_all())

    def aggregate_by_dataset_method(
        self,
        metric: str = "ari",
    ) -> pd.DataFrame:
        df = self.to_frame()
        if df.empty:
            return df
        g = (
            df.groupby(["dataset", "dataset_version", "method"], dropna=False)[metric]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        return g


def _json_default(obj: Any):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def paired_delta_ari(
    df: pd.DataFrame,
    baseline_method: str,
    metric: str = "ari",
) -> pd.DataFrame:
    """Dataset-level mean metric deltas vs baseline (avoids pseudoreplication)."""
    means = (
        df.groupby(["dataset", "method"])[metric]
        .mean()
        .reset_index()
        .pivot(index="dataset", columns="method", values=metric)
    )
    if baseline_method not in means.columns:
        raise KeyError(f"Baseline {baseline_method} missing")
    base = means[baseline_method]
    deltas = means.subtract(base, axis=0)
    return deltas

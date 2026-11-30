#!/usr/bin/env python3
"""Recompute UEA-6 arithmetic-vs-DBA win/tie/loss with explicit tie rule."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))

from kdtw_mdtsc.experiments.stats_rules import DISPLAY_TIE_EPS, win_tie_loss_counts

OUT = ROOT / "results"


def main():
    summary = pd.read_csv(OUT / "table_uea6_paired_main.csv")
    deltas = {
        row["dataset"]: float(row["delta_ari_mean"]) for _, row in summary.iterrows()
    }
    wtl = win_tie_loss_counts(deltas)
    # Also show 3-decimal display values
    display = {k: round(v, 3) for k, v in deltas.items()}
    report_path = OUT / "table_uea6_paired_main_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    report.update(
        {
            "per_dataset_delta_ari_kdtw_minus_dba": deltas,
            "per_dataset_delta_ari_display_3dp": display,
            "win_tie_loss": wtl,
            "dataset_wins_kdtw": wtl["wins"],
            "dataset_ties": wtl["ties"],
            "dataset_losses_kdtw": wtl["losses"],
            "tie_rule": wtl["tie_rule"],
            "note": (
                "Prefer per-dataset ΔARI over win counts. "
                f"Tie if |ΔARI| < {DISPLAY_TIE_EPS} (3-decimal display). "
                "Raw-sign counts ignore magnitude. "
                "Seeds measure init stability; dataset is the unit."
            ),
        }
    )
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate manuscript-oriented tables/figures from the unified results DB."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kdtw_mdtsc.experiments.results_db import ResultsDB, paired_delta_ari

OUT = ROOT / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def load_concat() -> pd.DataFrame:
    frames = []
    for name in ["verification.jsonl", "interchannel.jsonl", "uea_fullres.jsonl"]:
        path = OUT / "runs" / name
        if path.exists() and path.stat().st_size > 0:
            frames.append(ResultsDB(path).to_frame())
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def main():
    df = load_concat()
    if df.empty:
        print("No results yet.")
        return
    df.to_csv(OUT / "all_runs.csv", index=False)

    ok = df[df.get("status", "ok") == "ok"] if "status" in df.columns else df
    if "ari" in ok.columns:
        uea = ok[ok.get("dataset_version", "") == "uea_fullres_merged_train_test"] if "dataset_version" in ok.columns else ok
        if not uea.empty and "method" in uea.columns:
            pivot = uea.pivot_table(
                index="dataset", columns="method", values="ari", aggfunc="mean"
            )
            pivot.to_csv(OUT / "table2_fullres_ari_means.csv")
            print("Wrote table2_fullres_ari_means.csv")
            print(pivot.to_string())

            fig, ax = plt.subplots(figsize=(9, 4))
            pivot.plot(kind="bar", ax=ax)
            ax.set_ylabel("Mean ARI")
            ax.set_title("Full-resolution UEA subset (ARI)")
            ax.legend(fontsize=7, loc="best")
            fig.tight_layout()
            fig.savefig(FIG / "table2_fullres_ari.png", dpi=150)
            plt.close(fig)

            if "k_dtw_shared_dba" in pivot.columns:
                deltas = paired_delta_ari(uea, "k_dtw_shared_dba", "ari")
                deltas.to_csv(OUT / "table2_delta_ari.csv")
                print("\nPaired ΔARI vs shared MDTW+DBA:")
                print(deltas.to_string())
                print("\nCross-dataset mean ΔARI:")
                print(deltas.mean().to_string())

    # Interchannel summary if present
    if "scenario" in ok.columns:
        sub = ok[ok["scenario"].notna()]
        if not sub.empty:
            g = sub.groupby(["scenario", "method"])["ari"].agg(["mean", "std", "count"])
            g.to_csv(OUT / "table_interchannel_ari.csv")
            print("\nInterchannel ARI:")
            print(g.to_string())

    print(f"\nCombined runs: {len(df)} -> {OUT / 'all_runs.csv'}")


if __name__ == "__main__":
    main()

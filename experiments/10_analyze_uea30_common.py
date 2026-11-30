#!/usr/bin/env python3
"""Aggregate UEA-30 common-input results; primary estimand on additional-24."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kdtw_mdtsc.data.mufasa_archive import EXPLORATORY_SIX, UEA30, additional_24
from kdtw_mdtsc.experiments.results_db import ResultsDB
from kdtw_mdtsc.experiments.stats_rules import win_tie_loss_counts

OUT = ROOT / "results" / "uea30_common"
FIG = OUT / "figures"
RUNS = OUT / "runs" / "uea30_common.jsonl"
TIE_EPS = 0.0005
BOOT_N = 10_000
BOOT_SEED = 20261130
SEEDS = list(range(10))


def bootstrap_mean_ci(values: np.ndarray, n=BOOT_N, seed=BOOT_SEED):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    means = values[idx].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
        "min": float(values.min()),
        "max": float(values.max()),
        "n": int(len(values)),
        "n_bootstrap": n,
        "bootstrap_seed": seed,
    }


def dataset_means(df: pd.DataFrame, method: str) -> pd.Series:
    sub = df[(df.method == method) & (df.status == "ok")]
    return sub.groupby("dataset")["ari"].mean()


def coverage_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in sorted(df.method.unique()):
        for ds in UEA30:
            sub = df[(df.method == method) & (df.dataset == ds)]
            ok = sub[sub.status == "ok"]
            rows.append(
                {
                    "method": method,
                    "dataset": ds,
                    "partition": "exploratory" if ds in EXPLORATORY_SIX else "additional",
                    "n_ok_seeds": int(ok.seed.nunique()) if len(ok) else 0,
                    "n_records": len(sub),
                    "statuses": ",".join(sorted(sub.status.unique())) if len(sub) else "missing",
                }
            )
    return pd.DataFrame(rows)


def paired_delta(df, a="dtw_kmedoids_shared", b="dtw_kmedoids_independent", require_full=True):
    ma = dataset_means(df, a)
    mb = dataset_means(df, b)
    cov = coverage_table(df)
    rows = []
    for ds in UEA30:
        ca = cov[(cov.method == a) & (cov.dataset == ds)].iloc[0]
        cb = cov[(cov.method == b) & (cov.dataset == ds)].iloc[0]
        full = ca.n_ok_seeds == 10 and cb.n_ok_seeds == 10
        if require_full and not full:
            rows.append(
                {
                    "dataset": ds,
                    "partition": "exploratory" if ds in EXPLORATORY_SIX else "additional",
                    "ari_shared": float(ma[ds]) if ds in ma.index else None,
                    "ari_independent": float(mb[ds]) if ds in mb.index else None,
                    "delta_ari": None,
                    "included_primary": False,
                    "reason": f"incomplete seeds shared={ca.n_ok_seeds} indep={cb.n_ok_seeds}",
                    "n_ok_shared": int(ca.n_ok_seeds),
                    "n_ok_indep": int(cb.n_ok_seeds),
                }
            )
            continue
        if ds not in ma.index or ds not in mb.index:
            rows.append(
                {
                    "dataset": ds,
                    "partition": "exploratory" if ds in EXPLORATORY_SIX else "additional",
                    "ari_shared": None,
                    "ari_independent": None,
                    "delta_ari": None,
                    "included_primary": False,
                    "reason": "missing method means",
                    "n_ok_shared": int(ca.n_ok_seeds),
                    "n_ok_indep": int(cb.n_ok_seeds),
                }
            )
            continue
        dlt = float(ma[ds] - mb[ds])
        rows.append(
            {
                "dataset": ds,
                "partition": "exploratory" if ds in EXPLORATORY_SIX else "additional",
                "ari_shared": float(ma[ds]),
                "ari_independent": float(mb[ds]),
                "delta_ari": dlt,
                "included_primary": True,
                "reason": "ok",
                "n_ok_shared": int(ca.n_ok_seeds),
                "n_ok_indep": int(cb.n_ok_seeds),
            }
        )
    return pd.DataFrame(rows)


def summarize_partition(deltas: pd.DataFrame, partition: str | None):
    if partition is None:
        sub = deltas[deltas.included_primary]
        name = "all30_included"
    else:
        sub = deltas[(deltas.partition == partition) & (deltas.included_primary)]
        name = partition
    vals = sub["delta_ari"].dropna().to_numpy()
    wtl_dict = {d: float(v) for d, v in zip(sub["dataset"], sub["delta_ari"]) if v == v}
    wtl = win_tie_loss_counts(wtl_dict, tie_eps=TIE_EPS) if wtl_dict else {"wins": 0, "ties": 0, "losses": 0}
    boot = bootstrap_mean_ci(vals)
    return {
        "partition": name,
        "denominator": int(len(vals)),
        "bootstrap": boot,
        "win_tie_loss": wtl,
        "datasets": sub["dataset"].tolist(),
    }


def verify_ari_from_labels(df: pd.DataFrame, n_check: int = 5) -> dict:
    """Recompute ARI from saved labels for a few OK rows."""
    from kdtw_mdtsc.data.mufasa_archive import load_mufasa_dataset

    ok = df[df.status == "ok"].copy()
    if ok.empty:
        return {"checked": 0}
    sample = ok.sample(n=min(n_check, len(ok)), random_state=0)
    mismatches = []
    for _, r in sample.iterrows():
        ds = load_mufasa_dataset(r.dataset)
        labels = np.asarray(r.labels)
        # align by observation order
        ari = float(adjusted_rand_score(ds.y, labels))
        if abs(ari - float(r.ari)) > 1e-9:
            mismatches.append({"dataset": r.dataset, "method": r.method, "seed": int(r.seed), "saved": r.ari, "recomputed": ari})
    return {"checked": int(len(sample)), "mismatches": mismatches}


def plot_paired_effects(deltas: pd.DataFrame, path: Path):
    sub = deltas[deltas.delta_ari.notna()].copy()
    sub = sub.sort_values("delta_ari")
    colors = ["#b85c38" if p == "exploratory" else "#2f5d8a" for p in sub.partition]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(sub.dataset, sub.delta_ari, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("ΔARI (shared − independent)")
    ax.set_title("UEA-30 common-input: paired medoid ΔARI")
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color="#b85c38", label="exploratory-6"), Patch(color="#2f5d8a", label="additional-24")])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def plot_quality_runtime(df: pd.DataFrame, path: Path):
    ok = df[df.status == "ok"]
    means = (
        ok.groupby(["dataset", "method"])
        .agg(ari=("ari", "mean"), runtime=("runtime_sec", "mean"))
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(7, 5))
    for method, g in means.groupby("method"):
        ax.scatter(g.runtime, g.ari, label=method, alpha=0.75, s=28)
    ax.set_xscale("log")
    ax.set_xlabel("Mean fit runtime (s, log)")
    ax.set_ylabel("Mean ARI")
    ax.set_title("Quality–runtime (common-input UEA-30)")
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    db = ResultsDB(RUNS)
    rows = db.read_all()
    if not rows:
        print("No runs yet at", RUNS)
        return
    df = pd.DataFrame(rows)
    # dedupe: keep last record per key
    df = df.sort_index().drop_duplicates(
        subset=["experiment", "dataset", "method", "seed"], keep="last"
    )

    cov = coverage_table(df)
    cov.to_csv(OUT / "coverage_by_method_dataset.csv", index=False)

    deltas = paired_delta(df)
    deltas.to_csv(OUT / "table_primary_shared_minus_indep.csv", index=False)

    summaries = {
        "additional_24": summarize_partition(deltas, "additional"),
        "exploratory_6": summarize_partition(deltas, "exploratory"),
        "all_30_included": summarize_partition(deltas, None),
    }

    # MUFASA contrasts vs shared / indep
    mufasa_contrasts = {}
    for other in ("dtw_kmedoids_shared", "dtw_kmedoids_independent"):
        ma = dataset_means(df, "mufasa")
        mb = dataset_means(df, other)
        common = sorted(set(ma.index) & set(mb.index))
        # full seed coverage both
        cov_m = cov[cov.method == "mufasa"].set_index("dataset")
        cov_o = cov[cov.method == other].set_index("dataset")
        full = [
            d
            for d in common
            if cov_m.loc[d, "n_ok_seeds"] == 10 and cov_o.loc[d, "n_ok_seeds"] == 10
        ]
        vals = np.array([float(ma[d] - mb[d]) for d in full])
        wtl_d = {d: float(ma[d] - mb[d]) for d in full}
        mufasa_contrasts[f"mufasa_minus_{other}"] = {
            "denominator": len(full),
            "datasets": full,
            "bootstrap": bootstrap_mean_ci(vals),
            "win_tie_loss": win_tie_loss_counts(wtl_d, tie_eps=TIE_EPS) if wtl_d else {},
        }

    # Secondary arithmetic vs DBA
    arith = dataset_means(df, "k_dtw_mdtsc")
    dba = dataset_means(df, "shared_mdtw_dba")
    common = sorted(set(arith.index) & set(dba.index))
    vals = np.array([float(arith[d] - dba[d]) for d in common])
    wtl_d = {d: float(arith[d] - dba[d]) for d in common}
    secondary = {
        "arith_minus_dba": {
            "denominator": len(common),
            "datasets": common,
            "bootstrap": bootstrap_mean_ci(vals),
            "win_tie_loss": win_tie_loss_counts(wtl_d, tie_eps=TIE_EPS) if wtl_d else {},
        }
    }

    verify = verify_ari_from_labels(df)
    plot_paired_effects(deltas, FIG / "fig_paired_delta_ari_uea30.png")
    plot_quality_runtime(df, FIG / "fig_quality_runtime_uea30.png")

    # per-dataset wide table
    methods = sorted(df.method.unique())
    wide_rows = []
    for ds in UEA30:
        row = {"dataset": ds, "partition": "exploratory" if ds in EXPLORATORY_SIX else "additional"}
        for m in methods:
            sub = df[(df.dataset == ds) & (df.method == m) & (df.status == "ok")]
            row[f"ari_{m}"] = float(sub.ari.mean()) if len(sub) else None
            row[f"runtime_{m}"] = float(sub.runtime_sec.mean()) if len(sub) else None
            row[f"n_ok_{m}"] = int(sub.seed.nunique()) if len(sub) else 0
        wide_rows.append(row)
    wide = pd.DataFrame(wide_rows)
    wide.to_csv(OUT / "table_per_dataset_methods.csv", index=False)

    report = {
        "protocol_id": "uea30_electronics_v1",
        "n_raw_records": len(rows),
        "n_deduped_records": len(df),
        "methods_seen": methods,
        "primary_summaries": summaries,
        "mufasa_contrasts": mufasa_contrasts,
        "secondary_arith_dba": secondary,
        "label_ari_verification": verify,
        "tie_eps": TIE_EPS,
        "artifacts": {
            "coverage": str(OUT / "coverage_by_method_dataset.csv"),
            "primary_table": str(OUT / "table_primary_shared_minus_indep.csv"),
            "per_dataset": str(OUT / "table_per_dataset_methods.csv"),
            "paired_plot": str(FIG / "fig_paired_delta_ari_uea30.png"),
            "qr_plot": str(FIG / "fig_quality_runtime_uea30.png"),
        },
    }
    (OUT / "analysis_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: summaries[k] for k in summaries}, indent=2))
    print("MUFASA contrasts:", json.dumps(mufasa_contrasts, indent=2)[:1500])
    print("Wrote", OUT / "analysis_report.json")


if __name__ == "__main__":
    main()

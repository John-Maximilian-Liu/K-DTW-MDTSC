#!/usr/bin/env python3
"""UEA-6 paired table: shared-path vs independent-channel DTW k-medoids.

Isolates the alignment mechanism on real data without centroid-update
confounds: both methods use the same PAM-lite k-medoids code, the same
initial medoid indices, and the same stopping rule. Only the pairwise
distance matrix changes.

Independent-path aggregation (documented in METHOD.md):
    d_Ind(X,Y) = sum_{d=1..D} DTW(X[:,d], Y[:,d])
with the same squared local cost as shared-path MDTW.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kdtw_mdtsc.algorithms.dtw_kmedoids import kmedoids_from_distance_matrix
from kdtw_mdtsc.data.uea import load_uea_dataset
from kdtw_mdtsc.distances.dtw import pairwise_distance_matrix
from kdtw_mdtsc.experiments.frozen_config import get_frozen_config
from kdtw_mdtsc.experiments.results_db import ResultsDB
from kdtw_mdtsc.experiments.runners import sample_init_indices
from kdtw_mdtsc.experiments.stats_rules import win_tie_loss_counts
from kdtw_mdtsc.metrics.clustering import evaluate_clustering, peak_rss_mb

OUT = ROOT / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

METHODS = [
    ("shared", "dtw_kmedoids_shared"),
    ("independent", "dtw_kmedoids_independent"),
]


def main():
    cfg = get_frozen_config()
    seeds = cfg["seeds"]
    max_iter = cfg["optimization"]["max_iter"]
    window = cfg["distance"]["warping_window"]
    db = ResultsDB(OUT / "runs" / "uea6_shared_vs_indep_medoids.jsonl")
    db.path.write_text("")

    print("UEA-6 shared vs independent DTW k-medoids")
    print("Seeds:", seeds, "max_iter:", max_iter)
    print(
        "Only distance formulation differs; init medoids and PAM updates are shared."
    )

    for ds_name in cfg["datasets"]:
        ds = load_uea_dataset(
            ds_name,
            merge_train_test=cfg["preprocess"]["merge_train_test"],
            znormalize=cfg["preprocess"]["znormalize"],
        )
        print(f"\n=== {ds.name}: {ds.shape_str}, K={ds.n_classes} ===", flush=True)
        matrices = {}
        matrix_stats = {}
        for formulation, _ in METHODS:
            print(f"  precomputing {formulation} distance matrix ...", flush=True)
            rss0 = peak_rss_mb()
            t0 = time.perf_counter()
            D = pairwise_distance_matrix(
                ds.X, formulation=formulation, window=window
            )
            elapsed = time.perf_counter() - t0
            matrices[formulation] = D
            matrix_stats[formulation] = {
                "precompute_sec": float(elapsed),
                "rss_delta_mb": float(max(0.0, peak_rss_mb() - rss0)),
            }
            print(f"    done in {elapsed:.1f}s", flush=True)

        for seed in seeds:
            init_idx = sample_init_indices(ds.X.shape[0], ds.n_classes, seed)
            for formulation, method in METHODS:
                record = {
                    "experiment": "uea6_shared_vs_indep_medoids",
                    "config_name": cfg["name"],
                    "dataset": ds.name,
                    "dataset_version": ds.version,
                    "n_samples": int(ds.X.shape[0]),
                    "T": int(ds.X.shape[1]),
                    "D": int(ds.X.shape[2]),
                    "n_classes": ds.n_classes,
                    "method": method,
                    "formulation": formulation,
                    "seed": seed,
                    "init_indices": init_idx.tolist(),
                    "warping_window": window,
                    "channel_weights": "uniform",
                    "indep_aggregation": "sum_of_per_channel_squared_cost_dtw",
                    "local_cost": "squared_l2",
                    "max_iter": max_iter,
                    "status": "ok",
                    "distance_precompute_sec": matrix_stats[formulation][
                        "precompute_sec"
                    ],
                }
                try:
                    t0 = time.perf_counter()
                    labels, medoids, inertia, n_iter, _ = kmedoids_from_distance_matrix(
                        matrices[formulation],
                        ds.n_classes,
                        init_idx,
                        max_iter=max_iter,
                    )
                    runtime = time.perf_counter() - t0
                    metrics = evaluate_clustering(ds.y, labels, inertia)
                    record.update(metrics)
                    record["runtime_sec"] = float(runtime)
                    # End-to-end cost attribution: share precompute equally across seeds
                    record["runtime_with_precompute_share_sec"] = float(
                        runtime
                        + matrix_stats[formulation]["precompute_sec"] / len(seeds)
                    )
                    record["n_iter"] = n_iter
                    record["medoid_indices"] = medoids.tolist()
                    print(
                        f"  {method:28s} seed={seed:2d} ARI={metrics['ari']:.4f} "
                        f"cluster_t={runtime:.3f}s",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    record["status"] = "error"
                    record["error"] = f"{type(exc).__name__}: {exc}"
                    record["traceback"] = traceback.format_exc()
                    print(f"  {method:28s} seed={seed:2d} ERROR: {exc}", flush=True)
                db.append(record)

    write_summary(db, cfg)


def write_summary(db: ResultsDB, cfg: dict) -> None:
    df = db.to_frame()
    ok = df[df["status"] == "ok"].copy()
    rows = []
    for ds_name in cfg["datasets"]:
        sub = ok[ok["dataset"] == ds_name]
        a = sub[sub["formulation"] == "shared"].copy()
        b = sub[sub["formulation"] == "independent"].copy()
        a["init_key"] = a["init_indices"].apply(lambda x: json.dumps(x))
        b["init_key"] = b["init_indices"].apply(lambda x: json.dumps(x))
        m = a.merge(b, on=["dataset", "seed", "init_key"], suffixes=("_sh", "_ind"))
        n = len(m)
        if n == 0:
            rows.append({"dataset": ds_name, "n_paired_seeds": 0})
            continue
        m["delta_ari"] = m["ari_sh"] - m["ari_ind"]
        rows.append(
            {
                "dataset": ds_name,
                "dataset_version": cfg["dataset_version"],
                "n_paired_seeds": n,
                "ari_mean_shared": float(m["ari_sh"].mean()),
                "ari_std_shared": float(m["ari_sh"].std(ddof=1)) if n > 1 else 0.0,
                "ari_mean_independent": float(m["ari_ind"].mean()),
                "ari_std_independent": float(m["ari_ind"].std(ddof=1)) if n > 1 else 0.0,
                "delta_ari_mean": float(m["delta_ari"].mean()),
                "delta_ari_raw": float(m["delta_ari"].mean()),
                "runtime_mean_shared_cluster_sec": float(m["runtime_sec_sh"].mean()),
                "runtime_mean_indep_cluster_sec": float(m["runtime_sec_ind"].mean()),
                "precompute_sec_shared": float(m["distance_precompute_sec_sh"].iloc[0]),
                "precompute_sec_independent": float(
                    m["distance_precompute_sec_ind"].iloc[0]
                ),
                "runtime_e2e_share_shared": float(
                    m["runtime_with_precompute_share_sec_sh"].mean()
                ),
                "runtime_e2e_share_independent": float(
                    m["runtime_with_precompute_share_sec_ind"].mean()
                ),
                "n_timeout": 0,
                "n_error": int(
                    ((df["dataset"] == ds_name) & (df["status"] == "error")).sum()
                ),
            }
        )

    summary = pd.DataFrame(rows)
    summary_path = OUT / "table_uea6_shared_vs_indep_medoids.csv"
    summary.to_csv(summary_path, index=False)

    deltas = {
        r["dataset"]: r["delta_ari_mean"]
        for r in rows
        if r.get("n_paired_seeds", 0) > 0
    }
    wtl = win_tie_loss_counts(deltas)
    report = {
        "experiment": "uea6_shared_vs_indep_medoids",
        "question": (
            "On real UEA-6 data, with identical k-medoids machinery, does "
            "shared-path MDTW retain more class agreement than independent-channel DTW?"
        ),
        "indep_aggregation": "sum_d DTW_squared(X[:,d], Y[:,d])",
        "summary_csv": str(summary_path),
        "per_dataset_delta_ari_shared_minus_indep": deltas,
        "cross_dataset_mean_delta_ari": float(np.mean(list(deltas.values())))
        if deltas
        else None,
        "cross_dataset_median_delta_ari": float(np.median(list(deltas.values())))
        if deltas
        else None,
        "win_tie_loss": wtl,
        "note": "Dataset is the statistical unit; seeds measure init stability.",
    }
    (OUT / "table_uea6_shared_vs_indep_medoids_report.json").write_text(
        json.dumps(report, indent=2)
    )

    # Figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    x = np.arange(len(summary))
    w = 0.35
    ax.bar(
        x - w / 2,
        summary["ari_mean_shared"],
        w,
        yerr=summary["ari_std_shared"],
        capsize=3,
        label="Shared-path MDTW",
    )
    ax.bar(
        x + w / 2,
        summary["ari_mean_independent"],
        w,
        yerr=summary["ari_std_independent"],
        capsize=3,
        label="Independent-channel DTW",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(summary["dataset"], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Mean ARI (10 shared init medoids)")
    ax.set_title("UEA-6: shared vs independent (k-medoids)")
    ax.legend(fontsize=8)
    ax.set_ylim(-0.05, 1.05)

    ax = axes[1]
    colors = [
        "#2ca02c" if d > 5e-4 else ("#d62728" if d < -5e-4 else "#7f7f7f")
        for d in summary["delta_ari_mean"]
    ]
    ax.bar(x, summary["delta_ari_mean"], color=colors)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["dataset"], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("ΔARI (shared − independent)")
    ax.set_title("Alignment mechanism on real data")
    fig.tight_layout()
    fig.savefig(FIG / "uea6_shared_vs_indep_medoids.png", dpi=150)
    plt.close(fig)

    print("\n=== Per-dataset ΔARI (shared − independent) ===")
    print(summary.to_string(index=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

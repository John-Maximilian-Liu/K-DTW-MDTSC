#!/usr/bin/env python3
"""Frozen six-dataset main table: K-DTW-MDTSC vs shared MDTW+DBA.

Paired design:
- Identical preprocessing, shared MDTW local cost, warping window, max_iter.
- Predetermined seeds 0..9; for each seed both methods share the same init indices.
- Seeds measure initialization stability within a dataset.
- Cross-dataset inference uses one paired ΔARI per dataset (not per seed).
"""

from __future__ import annotations

import json
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kdtw_mdtsc.data.uea import load_uea_dataset
from kdtw_mdtsc.experiments.frozen_config import get_frozen_config
from kdtw_mdtsc.experiments.results_db import ResultsDB
from kdtw_mdtsc.experiments.runners import METHOD_LABELS, build_estimator, sample_init_indices
from kdtw_mdtsc.metrics.clustering import evaluate_clustering, timed_fit

OUT = ROOT / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def run_with_timeout(fn, timeout_sec: float):
    # Clustering is CPU-bound; timeout via thread is soft but records overruns.
    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(fn)
        return fut.result(timeout=timeout_sec)


def main():
    cfg = get_frozen_config()
    db = ResultsDB(OUT / "runs" / "uea6_paired_main.jsonl")
    # Fresh file for this frozen table
    db.path.write_text("")

    opt = cfg["optimization"]
    methods = cfg["paired_methods"]
    seeds = cfg["seeds"]
    timeout = cfg["timeout_sec"]

    print("Frozen config:", cfg["name"])
    print("Methods:", methods)
    print("Seeds:", seeds)
    print(cfg["ablation_note"])

    for ds_name in cfg["datasets"]:
        ds = load_uea_dataset(
            ds_name,
            merge_train_test=cfg["preprocess"]["merge_train_test"],
            znormalize=cfg["preprocess"]["znormalize"],
        )
        assert ds.version == cfg["dataset_version"]
        print(f"\n=== {ds.name}: {ds.shape_str}, K={ds.n_classes} ===", flush=True)

        for seed in seeds:
            init_idx = sample_init_indices(ds.X.shape[0], ds.n_classes, seed)
            for method in methods:
                record = {
                    "experiment": "uea6_paired_main",
                    "config_name": cfg["name"],
                    "dataset": ds.name,
                    "dataset_version": ds.version,
                    "n_samples": int(ds.X.shape[0]),
                    "T": int(ds.X.shape[1]),
                    "D": int(ds.X.shape[2]),
                    "n_classes": ds.n_classes,
                    "method": method,
                    "method_label": METHOD_LABELS.get(method, method),
                    "seed": seed,
                    "init_indices": init_idx.tolist(),
                    "warping_window": cfg["distance"]["warping_window"],
                    "channel_weights": cfg["preprocess"]["channel_weights"],
                    "local_cost": cfg["distance"]["local_cost"],
                    "max_iter": opt["max_iter"],
                    "dba_inner_iter": opt["dba_inner_iter"],
                    "status": "ok",
                    "timeout": False,
                }
                try:
                    est = build_estimator(
                        method,
                        n_clusters=ds.n_classes,
                        seed=seed,
                        window=cfg["distance"]["warping_window"],
                        max_iter=opt["max_iter"],
                        dba_inner_iter=opt["dba_inner_iter"],
                        tol=opt["tol"],
                        init_indices=init_idx,
                    )

                    def _fit(est=est, X=ds.X):
                        return est.fit(X)

                    def _timed():
                        return timed_fit(_fit)

                    res, stats = run_with_timeout(_timed, timeout)
                    metrics = evaluate_clustering(ds.y, res.labels, res.inertia)
                    record.update(metrics)
                    record.update(stats)
                    record["n_iter"] = res.n_iter
                    record["algo_meta"] = res.meta
                    print(
                        f"  {method:18s} seed={seed:2d} ARI={metrics['ari']:.4f} "
                        f"t={stats['runtime_sec']:.2f}s init={init_idx.tolist()}",
                        flush=True,
                    )
                except FuturesTimeout:
                    record["status"] = "timeout"
                    record["timeout"] = True
                    record["error"] = f"exceeded {timeout}s"
                    print(f"  {method:18s} seed={seed:2d} TIMEOUT", flush=True)
                except Exception as exc:  # noqa: BLE001
                    record["status"] = "error"
                    record["error"] = f"{type(exc).__name__}: {exc}"
                    record["traceback"] = traceback.format_exc()
                    print(f"  {method:18s} seed={seed:2d} ERROR: {exc}", flush=True)
                db.append(record)

    write_paired_summary(db, cfg)


def write_paired_summary(db: ResultsDB, cfg: dict) -> None:
    df = db.to_frame()
    if df.empty:
        print("No results")
        return

    ok = df[df["status"] == "ok"].copy()
    rows = []
    for ds_name in cfg["datasets"]:
        sub = ok[ok["dataset"] == ds_name]
        a = sub[sub["method"] == "k_dtw_mdtsc"].copy()
        b = sub[sub["method"] == "shared_mdtw_dba"].copy()
        # Pair by seed + shared init indices (list -> JSON key)
        a["init_key"] = a["init_indices"].apply(lambda x: json.dumps(x))
        b["init_key"] = b["init_indices"].apply(lambda x: json.dumps(x))
        merged = a.merge(
            b,
            on=["dataset", "seed", "init_key"],
            suffixes=("_kdtw", "_dba"),
            how="inner",
        )
        if merged.empty:
            delta_mean = float("nan")
            n_paired = 0
            ari_k = float("nan")
            ari_d = float("nan")
            std_k = float("nan")
            std_d = float("nan")
            rt_k = float("nan")
            rt_d = float("nan")
            win = tie = loss = 0
        else:
            merged["delta_ari"] = merged["ari_kdtw"] - merged["ari_dba"]
            delta_mean = float(merged["delta_ari"].mean())
            n_paired = int(len(merged))
            ari_k = float(merged["ari_kdtw"].mean())
            ari_d = float(merged["ari_dba"].mean())
            std_k = float(merged["ari_kdtw"].std(ddof=1)) if n_paired > 1 else 0.0
            std_d = float(merged["ari_dba"].std(ddof=1)) if n_paired > 1 else 0.0
            rt_k = float(merged["runtime_sec_kdtw"].mean())
            rt_d = float(merged["runtime_sec_dba"].mean())
            win = int((merged["delta_ari"] > 1e-12).sum())
            loss = int((merged["delta_ari"] < -1e-12).sum())
            tie = int(n_paired - win - loss)

        n_timeout = int(
            ((df["dataset"] == ds_name) & (df["status"] == "timeout")).sum()
        )
        n_error = int(((df["dataset"] == ds_name) & (df["status"] == "error")).sum())
        rows.append(
            {
                "dataset": ds_name,
                "dataset_version": cfg["dataset_version"],
                "n_paired_seeds": n_paired,
                "ari_mean_k_dtw_mdtsc": ari_k,
                "ari_std_k_dtw_mdtsc": std_k,
                "ari_mean_shared_mdtw_dba": ari_d,
                "ari_std_shared_mdtw_dba": std_d,
                "delta_ari_mean": delta_mean,  # K-DTW-MDTSC - DBA
                "seed_win_kdtw": win,
                "seed_tie": tie,
                "seed_loss_kdtw": loss,
                "runtime_mean_k_dtw_mdtsc": rt_k,
                "runtime_mean_shared_mdtw_dba": rt_d,
                "runtime_ratio_dba_over_kdtw": (rt_d / rt_k) if rt_k and rt_k > 0 else None,
                "n_timeout": n_timeout,
                "n_error": n_error,
            }
        )

    summary = pd.DataFrame(rows)
    summary_path = OUT / "table_uea6_paired_main.csv"
    summary.to_csv(summary_path, index=False)

    # Dataset is the statistical unit
    deltas = summary["delta_ari_mean"].dropna()
    report = {
        "config": cfg["name"],
        "unique_difference": "prototype update only (arithmetic vs DBA)",
        "summary_csv": str(summary_path),
        "per_dataset_delta_ari_kdtw_minus_dba": {
            r["dataset"]: r["delta_ari_mean"] for r in rows
        },
        "cross_dataset_mean_delta_ari": float(deltas.mean()) if len(deltas) else None,
        "cross_dataset_median_delta_ari": float(deltas.median()) if len(deltas) else None,
        "dataset_wins_kdtw": int((deltas > 1e-12).sum()) if len(deltas) else 0,
        "dataset_ties": int((deltas.abs() <= 1e-12).sum()) if len(deltas) else 0,
        "dataset_losses_kdtw": int((deltas < -1e-12).sum()) if len(deltas) else 0,
        "note": (
            "Seeds measure init stability within a dataset; do not treat "
            "seed-runs as independent clustering tasks across datasets."
        ),
    }
    (OUT / "table_uea6_paired_main_report.json").write_text(json.dumps(report, indent=2))

    print("\n=== Per-dataset paired ΔARI (K-DTW-MDTSC − shared MDTW+DBA) ===")
    print(summary.to_string(index=False))
    print("\nReport:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

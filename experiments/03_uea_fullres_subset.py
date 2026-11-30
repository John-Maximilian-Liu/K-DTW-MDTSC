#!/usr/bin/env python3
"""Full-resolution UEA subset benchmark (Table 2 pipeline).

Default: BasicMotions only for a fast smoke/end-to-end run.
Pass --all-subset to run all six recommended full-resolution datasets.
Pass --datasets A,B to select specific names.

MUFASA downsampled-archive runs belong in a separate table and must not
mix dataset_version with these full-resolution results.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kdtw_mdtsc.data.uea import FULLRES_SUBSET, load_uea_dataset
from kdtw_mdtsc.experiments.results_db import ResultsDB, paired_delta_ari
from kdtw_mdtsc.experiments.runners import METHOD_LABELS, build_estimator
from kdtw_mdtsc.metrics.clustering import evaluate_clustering, timed_fit

OUT = ROOT / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Keep primary methods tractable on CPU for first validation pass.
DEFAULT_METHODS = [
    "k_mdtsc",
    "k_dtw_shared_dba",
    "k_dtw_independent_dba",
    "k_dtw_shared_arithmetic",
    "dtw_kmedoids_shared",
    "kshape_concat",
]


def run_one(
    dataset_name: str,
    methods: list[str],
    seeds: list[int],
    max_iter: int,
    db: ResultsDB,
) -> None:
    ds = load_uea_dataset(dataset_name, merge_train_test=True, znormalize=True)
    print(f"\n=== {ds.name}: {ds.shape_str}, K={ds.n_classes}, version={ds.version} ===")
    for method in methods:
        for seed in seeds:
            record = {
                "dataset": ds.name,
                "dataset_version": ds.version,
                "n_samples": int(ds.X.shape[0]),
                "T": int(ds.X.shape[1]),
                "D": int(ds.X.shape[2]),
                "n_classes": ds.n_classes,
                "method": method,
                "method_label": METHOD_LABELS.get(method, method),
                "seed": seed,
                "status": "ok",
            }
            try:
                est = build_estimator(
                    method, n_clusters=ds.n_classes, seed=seed, max_iter=max_iter
                )

                def _fit(est=est, X=ds.X):
                    return est.fit(X)

                res, stats = timed_fit(_fit)
                metrics = evaluate_clustering(ds.y, res.labels, res.inertia)
                record.update(metrics)
                record.update(stats)
                record["n_iter"] = res.n_iter
                record["algo_meta"] = res.meta
                print(
                    f"  {method:28s} seed={seed} ARI={metrics['ari']:.3f} "
                    f"AMI={metrics['ami']:.3f} t={stats['runtime_sec']:.2f}s"
                )
            except Exception as exc:  # noqa: BLE001
                record["status"] = "error"
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["traceback"] = traceback.format_exc()
                print(f"  {method:28s} seed={seed} ERROR: {exc}")
            db.append(record)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--all-subset", action="store_true")
    p.add_argument("--datasets", type=str, default="BasicMotions")
    p.add_argument("--seeds", type=int, default=3, help="Number of seeds (protocol uses 10)")
    p.add_argument("--max-iter", type=int, default=15)
    p.add_argument(
        "--methods",
        type=str,
        default=",".join(DEFAULT_METHODS),
    )
    args = p.parse_args()

    if args.all_subset:
        names = [d["name"] for d in FULLRES_SUBSET]
    else:
        names = [x.strip() for x in args.datasets.split(",") if x.strip()]

    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    seeds = list(range(args.seeds))
    db = ResultsDB(OUT / "runs" / "uea_fullres.jsonl")

    for name in names:
        run_one(name, methods, seeds, args.max_iter, db)

    df = db.to_frame()
    if df.empty:
        print("No results")
        return
    # Only rows from this file's datasets for summary tables
    df = df[df["dataset"].isin(names) & (df["status"] == "ok")].copy()
    if df.empty:
        print("No successful runs")
        return

    agg = (
        df.groupby(["dataset", "dataset_version", "method", "method_label"])
        .agg(
            ari_mean=("ari", "mean"),
            ari_std=("ari", "std"),
            ami_mean=("ami", "mean"),
            runtime_mean=("runtime_sec", "mean"),
            n_runs=("ari", "count"),
        )
        .reset_index()
    )
    agg_path = OUT / "uea_fullres_summary.csv"
    agg.to_csv(agg_path, index=False)
    print("\n=== Summary ===")
    print(agg.to_string(index=False))

    # Paired deltas vs shared DBA when available
    if "k_dtw_shared_dba" in set(df["method"]):
        deltas = paired_delta_ari(df, baseline_method="k_dtw_shared_dba", metric="ari")
        deltas_path = OUT / "uea_fullres_delta_ari_vs_shared_dba.csv"
        deltas.to_csv(deltas_path)
        print("\nDelta ARI vs shared MDTW+DBA (dataset-level means):")
        print(deltas.to_string())

    meta = {
        "datasets": names,
        "methods": methods,
        "seeds": seeds,
        "max_iter": args.max_iter,
        "summary": str(agg_path),
        "note": "Full-resolution UEA; do not mix with MUFASA downsampled versions.",
    }
    (OUT / "uea_fullres_run_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

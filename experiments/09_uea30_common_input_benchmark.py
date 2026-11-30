#!/usr/bin/env python3
"""UEA-30 common-input benchmark (MUFASA downsampled clustering archive).

Primary: shared vs independent DTW k-medoids (matched init medoids).
Secondary: MUFASA, shared+arith, shared+DBA, flattened Euclidean K-means.

Resumable JSONL records. Distance matrices cached on disk once per dataset/metric.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from kdtw_mdtsc.algorithms.dtw_kmedoids import kmedoids_from_distance_matrix
from kdtw_mdtsc.algorithms.euclidean_kmeans import FlattenedEuclideanKMeans
from kdtw_mdtsc.algorithms.k_dtw_mdtsc import KDTWMDTSC
from kdtw_mdtsc.baselines.mufasa_adapter import run_mufasa
from kdtw_mdtsc.data.mufasa_archive import (
    EXPLORATORY_SIX,
    UEA30,
    additional_24,
    load_mufasa_dataset,
    write_partition_manifest,
)
from kdtw_mdtsc.distances.matrix_cache import load_or_compute_matrix
from kdtw_mdtsc.experiments.runners import sample_init_indices
from kdtw_mdtsc.experiments.results_db import ResultsDB
from kdtw_mdtsc.metrics.clustering import peak_rss_mb, timed_fit

OUT = ROOT / "results" / "uea30_common"
CACHE = ROOT / "data" / "mufasa" / "distance_cache"
RUNS = OUT / "runs" / "uea30_common.jsonl"
SEEDS = list(range(10))
MAX_ITER = 30
DBA_INNER = 5
PROTOCOL_ID = "uea30_electronics_v1"


def already_done(db: ResultsDB, key: dict) -> bool:
    for r in db.read_all():
        if all(r.get(k) == key[k] for k in key):
            if r.get("status") in ("ok", "timeout", "error", "skipped"):
                return True
    return False


def append(db: ResultsDB, record: dict) -> None:
    record["protocol_id"] = PROTOCOL_ID
    record["peak_rss_mb"] = peak_rss_mb()
    db.append(record)


def run_medoid_pair(ds, seeds, db: ResultsDB, formulations=("shared", "independent")):
    matrices = {}
    for form in formulations:
        method = f"dtw_kmedoids_{form}"
        print(f"  [{ds.name}] matrix {form} ...", flush=True)
        D, meta = load_or_compute_matrix(
            ds.X,
            dataset=ds.name,
            formulation=form,
            x_sha=ds.x_sha256,
            cache_dir=CACHE,
        )
        matrices[form] = (D, meta)
        print(
            f"    cache_hit={meta.get('cache_hit')} precompute={meta.get('precompute_sec', 0):.1f}s",
            flush=True,
        )
        for seed in seeds:
            key = {
                "experiment": "uea30_common",
                "dataset": ds.name,
                "method": method,
                "seed": seed,
            }
            if already_done(db, key):
                continue
            init = sample_init_indices(ds.X.shape[0], ds.n_classes, seed)
            rec = {
                **key,
                "dataset_version": ds.version,
                "partition": "exploratory" if ds.name in EXPLORATORY_SIX else "additional",
                "formulation": form,
                "n_samples": int(ds.X.shape[0]),
                "T": int(ds.X.shape[1]),
                "D": int(ds.X.shape[2]),
                "n_classes": ds.n_classes,
                "x_sha256": ds.x_sha256,
                "init_indices": init.tolist(),
                "distance_precompute_sec": meta.get("precompute_sec"),
                "distance_cache_hit": meta.get("cache_hit"),
                "status": "ok",
            }
            try:
                t0 = time.perf_counter()
                labels, medoids, inertia, n_iter, _ = kmedoids_from_distance_matrix(
                    D, ds.n_classes, init, max_iter=MAX_ITER
                )
                rt = time.perf_counter() - t0
                rec.update(
                    {
                        "ari": float(adjusted_rand_score(ds.y, labels)),
                        "ami": float(adjusted_mutual_info_score(ds.y, labels)),
                        "objective": float(inertia),
                        "runtime_sec": float(rt),
                        "runtime_with_precompute_share_sec": float(
                            rt + float(meta.get("precompute_sec") or 0.0) / len(seeds)
                        ),
                        "n_iter": n_iter,
                        "medoid_indices": medoids.tolist(),
                        "labels": labels.tolist(),
                    }
                )
                print(
                    f"    {method} seed={seed} ARI={rec['ari']:.4f} t={rt:.3f}s",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                rec["status"] = "error"
                rec["error"] = f"{type(exc).__name__}: {exc}"
                rec["traceback"] = traceback.format_exc()
                print(f"    ERROR {method} seed={seed}: {exc}", flush=True)
            append(db, rec)


def run_mufasa_seeds(ds, seeds, db: ResultsDB):
    for seed in seeds:
        key = {
            "experiment": "uea30_common",
            "dataset": ds.name,
            "method": "mufasa",
            "seed": seed,
        }
        if already_done(db, key):
            continue
        rec = {
            **key,
            "dataset_version": ds.version,
            "partition": "exploratory" if ds.name in EXPLORATORY_SIX else "additional",
            "n_samples": int(ds.X.shape[0]),
            "T": int(ds.X.shape[1]),
            "D": int(ds.X.shape[2]),
            "n_classes": ds.n_classes,
            "x_sha256": ds.x_sha256,
            "status": "ok",
        }
        try:
            out = run_mufasa(ds.X, ds.n_classes, seed=seed, max_iter=100)
            labels = out["labels"]
            rec.update(
                {
                    "ari": float(adjusted_rand_score(ds.y, labels)),
                    "ami": float(adjusted_mutual_info_score(ds.y, labels)),
                    "runtime_sec": out["runtime_sec"],
                    "labels": labels.tolist(),
                    "algo_meta": out["meta"],
                }
            )
            print(
                f"    mufasa seed={seed} ARI={rec['ari']:.4f} t={out['runtime_sec']:.2f}s",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            rec["status"] = "error"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()
            print(f"    ERROR mufasa seed={seed}: {exc}", flush=True)
        append(db, rec)


class FitTimeout(Exception):
    pass


def _run_with_timeout(fn, timeout_sec: float):
    """Best-effort wall-clock timeout via SIGALRM (Unix main thread)."""
    import signal

    def _handler(signum, frame):  # noqa: ARG001
        raise FitTimeout(f"exceeded {timeout_sec}s")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, float(timeout_sec))
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old)


def run_secondary_kmeans_family(ds, seeds, db: ResultsDB, methods, timeout_sec: float = 900.0):
    for method in methods:
        for seed in seeds:
            key = {
                "experiment": "uea30_common",
                "dataset": ds.name,
                "method": method,
                "seed": seed,
            }
            if already_done(db, key):
                continue
            init = sample_init_indices(ds.X.shape[0], ds.n_classes, seed)
            rec = {
                **key,
                "dataset_version": ds.version,
                "partition": "exploratory" if ds.name in EXPLORATORY_SIX else "additional",
                "n_samples": int(ds.X.shape[0]),
                "T": int(ds.X.shape[1]),
                "D": int(ds.X.shape[2]),
                "n_classes": ds.n_classes,
                "x_sha256": ds.x_sha256,
                "init_indices": init.tolist(),
                "status": "ok",
            }
            try:
                if method == "k_dtw_mdtsc":
                    est = KDTWMDTSC(
                        n_clusters=ds.n_classes,
                        formulation="shared",
                        centroid_mode="arithmetic",
                        max_iter=MAX_ITER,
                        random_state=seed,
                        init_indices=init,
                    )
                elif method == "shared_mdtw_dba":
                    est = KDTWMDTSC(
                        n_clusters=ds.n_classes,
                        formulation="shared",
                        centroid_mode="dba",
                        max_iter=MAX_ITER,
                        dba_inner_iter=DBA_INNER,
                        random_state=seed,
                        init_indices=init,
                    )
                elif method == "flattened_euclidean_kmeans":
                    est = FlattenedEuclideanKMeans(
                        n_clusters=ds.n_classes,
                        max_iter=MAX_ITER,
                        random_state=seed,
                        init_indices=init,
                    )
                else:
                    raise KeyError(method)

                def _fit(est=est):
                    return est.fit(ds.X)

                # Euclidean is cheap; DTW methods use timeout for large cases
                if method == "flattened_euclidean_kmeans":
                    res, stats = timed_fit(_fit)
                else:
                    t0 = time.perf_counter()
                    res = _run_with_timeout(_fit, timeout_sec)
                    stats = {"runtime_sec": time.perf_counter() - t0}
                rec.update(
                    {
                        "ari": float(adjusted_rand_score(ds.y, res.labels)),
                        "ami": float(adjusted_mutual_info_score(ds.y, res.labels)),
                        "objective": float(res.inertia) if np.isfinite(res.inertia) else None,
                        "runtime_sec": stats["runtime_sec"],
                        "n_iter": res.n_iter,
                        "labels": res.labels.tolist(),
                        "algo_meta": res.meta,
                    }
                )
                print(
                    f"    {method} seed={seed} ARI={rec['ari']:.4f} t={stats['runtime_sec']:.2f}s",
                    flush=True,
                )
            except FitTimeout as exc:
                rec["status"] = "timeout"
                rec["error"] = str(exc)
                print(f"    TIMEOUT {method} seed={seed}: {exc}", flush=True)
            except Exception as exc:  # noqa: BLE001
                rec["status"] = "error"
                rec["error"] = f"{type(exc).__name__}: {exc}"
                rec["traceback"] = traceback.format_exc()
                print(f"    ERROR {method} seed={seed}: {exc}", flush=True)
            append(db, rec)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", type=str, default="all")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--skip-mufasa", action="store_true")
    p.add_argument("--skip-secondary", action="store_true")
    p.add_argument("--primary-only", action="store_true", help="shared/indep medoids only")
    p.add_argument("--mufasa-only", action="store_true")
    p.add_argument("--secondary-only", action="store_true")
    p.add_argument("--secondary-only-exploratory", action="store_true")
    p.add_argument("--cheap-first", action="store_true", help="order by estimated DTW cost")
    p.add_argument("--smoke", action="store_true", help="BasicMotions only, 2 seeds")
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    write_partition_manifest(OUT / "partition_manifest.json")
    db = ResultsDB(RUNS)

    seeds = list(range(args.seeds))
    if args.smoke:
        names = ["BasicMotions"]
        seeds = [0, 1]
    elif args.datasets == "all":
        names = list(UEA30)
    elif args.datasets == "additional24":
        names = additional_24()
    elif args.datasets == "exploratory":
        names = list(EXPLORATORY_SIX)
    else:
        names = [x.strip() for x in args.datasets.split(",") if x.strip()]

    if args.cheap_first and not args.smoke:
        def _cost(n):
            ds = load_mufasa_dataset(n)
            n_, t, d = ds.X.shape
            return 0.5 * n_ * (n_ - 1) * t * t * d

        names = sorted(names, key=_cost)

    if args.primary_only:
        args.skip_mufasa = True
        args.skip_secondary = True
    if args.mufasa_only:
        args.skip_secondary = True
    if args.secondary_only:
        args.skip_mufasa = True

    print("Protocol:", PROTOCOL_ID)
    print("Datasets:", len(names), "Seeds:", seeds)
    print("Order:", names)
    print("Additional-24 names:", additional_24())

    for name in names:
        ds = load_mufasa_dataset(name)
        print(f"\n=== {ds.name}: {ds.shape_str} K={ds.n_classes} sha={ds.x_sha256[:12]} ===", flush=True)
        if args.mufasa_only:
            run_mufasa_seeds(ds, seeds, db)
            continue
        if args.secondary_only:
            sec = [
                "flattened_euclidean_kmeans",
                "k_dtw_mdtsc",
                "shared_mdtw_dba",
            ]
            if args.secondary_only_exploratory and name not in EXPLORATORY_SIX:
                continue
            run_secondary_kmeans_family(ds, seeds, db, sec)
            continue
        run_medoid_pair(ds, seeds, db)
        if not args.skip_mufasa:
            run_mufasa_seeds(ds, seeds, db)
        if not args.skip_secondary:
            if args.secondary_only_exploratory and name not in EXPLORATORY_SIX:
                continue
            sec = [
                "flattened_euclidean_kmeans",
                "k_dtw_mdtsc",
                "shared_mdtw_dba",
            ]
            run_secondary_kmeans_family(ds, seeds, db, sec)

    print("\nDone. Records:", len(db.read_all()), "->", RUNS)


if __name__ == "__main__":
    main()

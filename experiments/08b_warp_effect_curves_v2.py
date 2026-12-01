#!/usr/bin/env python3
"""Versioned warp-effect curves with ≥30 generated datasets per condition.

Preserves experiment 08 historical outputs. Generation seeds are distinct
from optimization seeds. Protocol: uea30_electronics_v1 synthetic section.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kdtw_mdtsc.data.synthetic import (
    _gaussian_bump,
    _monotonic_time_warp,
    apply_common_warp,
)
from kdtw_mdtsc.distances.dtw import independent_channel_dtw, shared_path_mdtw_path
from kdtw_mdtsc.experiments.results_db import ResultsDB
from kdtw_mdtsc.experiments.runners import build_estimator, sample_init_indices
from kdtw_mdtsc.metrics.clustering import timed_fit

OUT = ROOT / "results" / "synthetic_v2"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

WARP_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
N_REPLICATES = 30  # generation seeds 1000..1029
GEN_SEED_BASE = 1000
OPT_SEEDS = list(range(5))  # distinct from generation
METHODS = [
    "dtw_kmedoids_shared",
    "dtw_kmedoids_independent",
    "k_dtw_mdtsc",
    "k_dtw_independent_dba",
]
MAX_ITER = 15
VERSION = "synthetic_warp_v2"


def make_at_strength(
    strength,
    *,
    class_dependent_delay,
    random_state,
    n_per_class=24,
    T=40,
    delay=8,
):
    """Same construction as experiment 08; amplitude cue for Task B explicit."""
    rng = np.random.default_rng(random_state)
    X, y = [], []
    for cls in (0, 1):
        for _ in range(n_per_class):
            base = np.zeros((T, 2), dtype=float)
            if class_dependent_delay:
                if cls == 0:
                    c0, c1 = 0.30 * (T - 1), 0.30 * (T - 1) + delay
                else:
                    c1, c0 = 0.30 * (T - 1), 0.30 * (T - 1) + delay
                amp0 = amp1 = 1.0
            else:
                # Amplitude carries class; delay sign is nuisance
                sign = rng.choice([-1.0, 1.0])
                c0 = 0.35 * (T - 1)
                c1 = 0.35 * (T - 1) + sign * delay
                amp0, amp1 = (1.6, 0.5) if cls == 0 else (0.5, 1.6)
            c0 = float(np.clip(c0, 2, T - 3))
            c1 = float(np.clip(c1, 2, T - 3))
            base[:, 0] = _gaussian_bump(T, c0, width=3.0, amp=amp0)
            base[:, 1] = _gaussian_bump(T, c1, width=3.0, amp=amp1)
            warp = _monotonic_time_warp(T, rng, strength)
            series = apply_common_warp(base, warp)
            series += rng.normal(0.0, 0.05, size=series.shape)
            X.append(series)
            y.append(cls)
    meta = {
        "warp_strength": strength,
        "class_dependent_delay": class_dependent_delay,
        "n_per_class": n_per_class,
        "T": T,
        "delay": delay,
        "task": "lead_defines_class" if class_dependent_delay else "lead_nuisance_amplitude_class",
        "preprocess": "none_beyond_construction_noise",
        "amplitude_cue_survives": (not class_dependent_delay),
    }
    return np.asarray(X, float), np.asarray(y, int), meta


def already(db, key):
    for r in db.read_all():
        if all(r.get(k) == key[k] for k in key) and r.get("status") == "ok":
            return True
    return False


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--n-replicates", type=int, default=N_REPLICATES)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    n_rep = 2 if args.smoke else args.n_replicates
    grid = [0.0, 1.0] if args.smoke else WARP_GRID
    db = ResultsDB(OUT / "runs" / "warp_effect_v2.jsonl")

    for task_name, class_dep in (("A_lead_defines_class", True), ("B_lead_nuisance", False)):
        for strength in grid:
            for r in range(n_rep):
                gen_seed = GEN_SEED_BASE + r
                X, y, meta = make_at_strength(
                    strength, class_dependent_delay=class_dep, random_state=gen_seed
                )
                for method in METHODS:
                    for seed in OPT_SEEDS:
                        key = {
                            "experiment": VERSION,
                            "task": task_name,
                            "warp": strength,
                            "gen_seed": gen_seed,
                            "method": method,
                            "seed": seed,
                        }
                        if already(db, key):
                            continue
                        init = sample_init_indices(X.shape[0], 2, seed)
                        est = build_estimator(
                            method, n_clusters=2, seed=seed, max_iter=MAX_ITER, init_indices=init
                        )
                        try:
                            res, stats = timed_fit(lambda est=est: est.fit(X))
                            labels = res.labels
                            rec = {
                                **key,
                                "status": "ok",
                                "ari": float(adjusted_rand_score(y, labels)),
                                "runtime_sec": stats["runtime_sec"],
                                "n_iter": res.n_iter,
                            }
                        except Exception as exc:  # noqa: BLE001
                            rec = {**key, "status": "error", "error": str(exc)}
                        db.append(rec)
                print(
                    f"{task_name} warp={strength} gen={gen_seed} done",
                    flush=True,
                )

    df = pd.DataFrame(db.read_all())
    ok = df[df.status == "ok"]
    # Aggregate: mean over opt seeds within generated dataset, then mean/CI over gen datasets
    g = (
        ok.groupby(["task", "warp", "gen_seed", "method"])["ari"]
        .mean()
        .reset_index()
    )
    summary = (
        g.groupby(["task", "warp", "method"])["ari"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary.to_csv(OUT / "warp_effect_v2_summary.csv", index=False)
    g.to_csv(OUT / "warp_effect_v2_within_replicate.csv", index=False)

    # Paired delta shared-indep medoids across generated datasets
    piv = g.pivot_table(index=["task", "warp", "gen_seed"], columns="method", values="ari")
    if "dtw_kmedoids_shared" in piv.columns and "dtw_kmedoids_independent" in piv.columns:
        piv["delta_shared_minus_indep"] = (
            piv["dtw_kmedoids_shared"] - piv["dtw_kmedoids_independent"]
        )
        deltas = (
            piv.groupby(["task", "warp"])["delta_shared_minus_indep"]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        deltas.to_csv(OUT / "warp_effect_v2_deltas.csv", index=False)

    # Curves
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, task in zip(axes, ("A_lead_defines_class", "B_lead_nuisance")):
        sub = summary[summary.task == task]
        for method, gg in sub.groupby("method"):
            gg = gg.sort_values("warp")
            ax.plot(gg.warp, gg["mean"], marker="o", label=method)
            ax.fill_between(
                gg.warp,
                gg["mean"] - gg["std"].fillna(0),
                gg["mean"] + gg["std"].fillna(0),
                alpha=0.15,
            )
        ax.set_title(task)
        ax.set_xlabel("Warp strength")
        ax.set_ylabel("ARI (mean over generated datasets)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_warp_effect_v2.png", dpi=150)
    fig.savefig(FIG / "fig_warp_effect_v2.pdf")
    plt.close(fig)

    # Alignment path example: fixed rule — task A, warp=1.0, gen_seed=1000, first two class prototypes
    X, y, _ = make_at_strength(1.0, class_dependent_delay=True, random_state=GEN_SEED_BASE)
    i0 = int(np.where(y == 0)[0][0])
    i1 = int(np.where(y == 1)[0][0])
    dist, path = shared_path_mdtw_path(X[i0], X[i1])
    path_rec = {
        "rule": "taskA_warp1_gen1000_first_of_each_class",
        "i0": i0,
        "i1": i1,
        "shared_dist": dist,
        "indep_dist": independent_channel_dtw(X[i0], X[i1]),
        "path": path,
    }
    (OUT / "alignment_path_example_v2.json").write_text(json.dumps(path_rec, indent=2))

    report = {
        "version": VERSION,
        "n_replicates": n_rep,
        "warp_grid": grid,
        "gen_seed_base": GEN_SEED_BASE,
        "opt_seeds": OPT_SEEDS,
        "methods": METHODS,
        "note": "Historical experiment 08 outputs preserved separately under results/",
    }
    (OUT / "warp_effect_v2_report.json").write_text(json.dumps(report, indent=2))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()

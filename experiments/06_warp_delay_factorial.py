#!/usr/bin/env python3
"""2D synthetic: common temporal warp × class-discriminative channel delay.

Compares:
  - Euclidean K-MDTSC
  - K-DTW-MDTSC (shared MDTW + arithmetic)
  - shared MDTW+DBA
  - independent-channel DTW + DBA

Warp levels: none / weak / strong.
Multiple independently generated datasets (replicates) at each warp level.
Seeds measure init stability within a generated dataset; replicates are the
units for summarizing each warp condition.
"""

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

from kdtw_mdtsc.data.synthetic import WARP_STRENGTH, make_warp_delay_factorial
from kdtw_mdtsc.experiments.results_db import ResultsDB
from kdtw_mdtsc.experiments.runners import METHOD_LABELS, build_estimator, sample_init_indices
from kdtw_mdtsc.metrics.clustering import timed_fit

OUT = ROOT / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

METHODS = [
    "k_mdtsc",
    "k_dtw_mdtsc",
    "shared_mdtw_dba",
    "k_dtw_independent_dba",
]
WARP_LEVELS = ["none", "weak", "strong"]
N_REPLICATES = 5  # independent dataset generations per warp level
SEEDS = list(range(5))  # init seeds within each replicate
MAX_ITER = 20
DBA_INNER = 3


def main():
    db = ResultsDB(OUT / "runs" / "warp_delay_factorial.jsonl")
    db.path.write_text("")

    for warp_level in WARP_LEVELS:
        for rep in range(N_REPLICATES):
            # Independent generation seed per replicate
            gen_seed = 1000 + 17 * rep + {"none": 0, "weak": 1, "strong": 2}[warp_level]
            X, y, meta = make_warp_delay_factorial(
                n_per_class=30,
                T=48,
                delay=10,
                warp_level=warp_level,
                noise=0.05,
                random_state=gen_seed,
                class_dependent_delay=True,
            )
            ds_name = f"warp_{warp_level}_rep{rep}"
            print(
                f"\n=== {ds_name} strength={meta['warp_strength']} "
                f"N={X.shape[0]} T={X.shape[1]} ===",
                flush=True,
            )
            for seed in SEEDS:
                init_idx = sample_init_indices(X.shape[0], 2, seed)
                for method in METHODS:
                    est = build_estimator(
                        method,
                        n_clusters=2,
                        seed=seed,
                        max_iter=MAX_ITER,
                        dba_inner_iter=DBA_INNER,
                        init_indices=init_idx,
                    )

                    def _fit(est=est, X=X):
                        return est.fit(X)

                    res, stats = timed_fit(_fit)
                    ari = float(adjusted_rand_score(y, res.labels))
                    ami = float(adjusted_mutual_info_score(y, res.labels))
                    print(
                        f"  {method:24s} seed={seed} ARI={ari:.3f} "
                        f"t={stats['runtime_sec']:.2f}s",
                        flush=True,
                    )
                    db.append(
                        {
                            "experiment": "warp_delay_factorial",
                            "dataset": ds_name,
                            "dataset_version": "synthetic_warp_delay_v1",
                            "warp_level": warp_level,
                            "warp_strength": meta["warp_strength"],
                            "replicate": rep,
                            "gen_seed": gen_seed,
                            "method": method,
                            "method_label": METHOD_LABELS.get(method, method),
                            "seed": seed,
                            "init_indices": init_idx.tolist(),
                            "ari": ari,
                            "ami": ami,
                            "runtime_sec": stats["runtime_sec"],
                            "rss_delta_mb": stats["rss_delta_mb"],
                            "objective": res.inertia,
                            "status": "ok",
                            "meta": meta,
                        }
                    )

    write_summary(db)


def write_summary(db: ResultsDB) -> None:
    df = db.to_frame()
    if df.empty:
        return

    # Within each (warp_level, replicate, method): mean over seeds
    within = (
        df.groupby(["warp_level", "replicate", "method"], as_index=False)
        .agg(
            ari_mean=("ari", "mean"),
            ari_std=("ari", "std"),
            runtime_mean=("runtime_sec", "mean"),
            n_seeds=("ari", "count"),
        )
    )
    within.to_csv(OUT / "warp_delay_within_replicate.csv", index=False)

    # Across replicates for each warp_level × method (replicate = unit)
    across = (
        within.groupby(["warp_level", "method"], as_index=False)
        .agg(
            ari_mean=("ari_mean", "mean"),
            ari_std_across_reps=("ari_mean", "std"),
            runtime_mean=("runtime_mean", "mean"),
            n_replicates=("ari_mean", "count"),
        )
    )
    # Stable row order
    across["warp_level"] = pd.Categorical(
        across["warp_level"], categories=WARP_LEVELS, ordered=True
    )
    across["method"] = pd.Categorical(
        across["method"], categories=METHODS, ordered=True
    )
    across = across.sort_values(["warp_level", "method"])
    across.to_csv(OUT / "warp_delay_summary.csv", index=False)

    # Paired ΔARI vs shared_mdtw_dba within each replicate, then mean over reps
    deltas = []
    for (warp, rep), g in within.groupby(["warp_level", "replicate"]):
        base = g.loc[g["method"] == "shared_mdtw_dba", "ari_mean"]
        if base.empty:
            continue
        b = float(base.iloc[0])
        for _, row in g.iterrows():
            deltas.append(
                {
                    "warp_level": warp,
                    "replicate": rep,
                    "method": row["method"],
                    "delta_ari_vs_dba": float(row["ari_mean"]) - b,
                    "ari_mean": float(row["ari_mean"]),
                }
            )
    delta_df = pd.DataFrame(deltas)
    if not delta_df.empty:
        delta_sum = (
            delta_df.groupby(["warp_level", "method"], as_index=False)
            .agg(
                delta_ari_mean=("delta_ari_vs_dba", "mean"),
                delta_ari_std=("delta_ari_vs_dba", "std"),
            )
        )
        delta_sum.to_csv(OUT / "warp_delay_delta_vs_dba.csv", index=False)

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.18
    x = np.arange(len(WARP_LEVELS))
    for i, method in enumerate(METHODS):
        means, stds = [], []
        for wl in WARP_LEVELS:
            row = across[(across["warp_level"] == wl) & (across["method"] == method)]
            means.append(float(row["ari_mean"].iloc[0]) if len(row) else np.nan)
            stds.append(
                float(row["ari_std_across_reps"].iloc[0]) if len(row) else np.nan
            )
        ax.bar(
            x + (i - 1.5) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=METHOD_LABELS.get(method, method),
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{w}\n(σ={WARP_STRENGTH[w]})" for w in WARP_LEVELS])
    ax.set_ylabel("Mean ARI (across replicates)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Common warp × class-dependent channel delay")
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(FIG / "warp_delay_factorial_ari.png", dpi=150)
    plt.close(fig)

    report = {
        "experiment": "warp_delay_factorial",
        "warp_levels": WARP_LEVELS,
        "n_replicates": N_REPLICATES,
        "seeds_per_replicate": SEEDS,
        "methods": METHODS,
        "summary_csv": str(OUT / "warp_delay_summary.csv"),
        "figure": str(FIG / "warp_delay_factorial_ari.png"),
        "question": (
            "When Euclidean cannot rely on fixed time coordinates (strong common "
            "warp), does shared-path MDTW still preserve class-discriminative "
            "inter-channel order, and does K-DTW-MDTSC add anything beyond DBA?"
        ),
    }
    (OUT / "warp_delay_report.json").write_text(json.dumps(report, indent=2))
    print("\n=== Summary (replicate-level means) ===")
    print(across.to_string(index=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

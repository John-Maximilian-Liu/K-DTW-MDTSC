#!/usr/bin/env python3
"""Warp-strength effect curves for two generative tasks.

Task A — lead channel defines class (class-dependent delay).
Task B — lead channel is random / class-independent; class from amplitudes.

At each warp strength, multiple independently generated datasets are the
statistical units. Methods are paired on the same generated sample set.
Init seeds measure stability within a generated dataset only.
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
    WARP_STRENGTH,
    _monotonic_time_warp,
    apply_common_warp,
    make_warp_delay_factorial,
)
from kdtw_mdtsc.distances.dtw import (
    dtw_path_univariate,
    independent_channel_dtw,
    shared_path_mdtw_path,
)
from kdtw_mdtsc.experiments.results_db import ResultsDB
from kdtw_mdtsc.experiments.runners import build_estimator, sample_init_indices
from kdtw_mdtsc.metrics.clustering import timed_fit

OUT = ROOT / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Continuous warp grid (effect estimate, not just none/weak/strong labels)
WARP_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
N_REPLICATES = 8
SEEDS = list(range(5))
METHODS = ["k_mdtsc", "k_dtw_mdtsc", "shared_mdtw_dba", "k_dtw_independent_dba"]
MAX_ITER = 15
DBA_INNER = 2


def make_at_strength(
    strength: float,
    *,
    class_dependent_delay: bool,
    random_state: int,
    n_per_class: int = 30,
    T: int = 48,
    delay: int = 10,
):
    """Build one dataset at an exact warp strength (not only named levels)."""
    # Temporarily map through named API by patching strength via direct construction
    from kdtw_mdtsc.data import synthetic as syn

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
                sign = rng.choice([-1.0, 1.0])
                c0 = 0.35 * (T - 1)
                c1 = 0.35 * (T - 1) + sign * delay
                amp0, amp1 = (1.6, 0.5) if cls == 0 else (0.5, 1.6)
            c0 = float(np.clip(c0, 2, T - 3))
            c1 = float(np.clip(c1, 2, T - 3))
            base[:, 0] = syn._gaussian_bump(T, c0, width=3.0, amp=amp0)
            base[:, 1] = syn._gaussian_bump(T, c1, width=3.0, amp=amp1)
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
        "task": "lead_defines_class"
        if class_dependent_delay
        else "lead_nuisance_amplitude_class",
    }
    return np.asarray(X, float), np.asarray(y, int), meta


def run_task(task_name: str, class_dependent: bool, db: ResultsDB) -> None:
    for s_i, strength in enumerate(WARP_GRID):
        for rep in range(N_REPLICATES):
            gen_seed = 10_000 + 100 * s_i + 7 * rep + (0 if class_dependent else 500)
            X, y, meta = make_at_strength(
                strength,
                class_dependent_delay=class_dependent,
                random_state=gen_seed,
            )
            ds_name = f"{task_name}_w{strength:.2f}_rep{rep}"
            print(
                f"\n=== {ds_name} N={len(y)} task={meta['task']} ===",
                flush=True,
            )
            for seed in SEEDS:
                init_idx = sample_init_indices(len(X), 2, seed)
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
                    print(
                        f"  {method:24s} seed={seed} ARI={ari:.3f}",
                        flush=True,
                    )
                    db.append(
                        {
                            "experiment": "warp_effect_curves",
                            "task": task_name,
                            "dataset": ds_name,
                            "dataset_version": "synthetic_warp_effect_v1",
                            "warp_strength": strength,
                            "replicate": rep,
                            "gen_seed": gen_seed,
                            "method": method,
                            "seed": seed,
                            "init_indices": init_idx.tolist(),
                            "ari": ari,
                            "runtime_sec": stats["runtime_sec"],
                            "status": "ok",
                            "meta": meta,
                        }
                    )


def write_summaries(db: ResultsDB) -> None:
    df = db.to_frame()
    ok = df[df["status"] == "ok"]
    # Mean over seeds within (task, strength, replicate, method)
    within = (
        ok.groupby(["task", "warp_strength", "replicate", "method"], as_index=False)
        .agg(ari_mean=("ari", "mean"), runtime_mean=("runtime_sec", "mean"))
    )
    within.to_csv(OUT / "warp_effect_within_replicate.csv", index=False)

    # Across replicates
    across = (
        within.groupby(["task", "warp_strength", "method"], as_index=False)
        .agg(
            ari_mean=("ari_mean", "mean"),
            ari_std=("ari_mean", "std"),
            n_reps=("ari_mean", "count"),
            runtime_mean=("runtime_mean", "mean"),
        )
    )
    across.to_csv(OUT / "warp_effect_summary.csv", index=False)

    # Paired deltas vs Euclidean and vs independent, within each replicate
    delta_rows = []
    for (task, strength, rep), g in within.groupby(
        ["task", "warp_strength", "replicate"]
    ):
        euc = g.loc[g["method"] == "k_mdtsc", "ari_mean"]
        indep = g.loc[g["method"] == "k_dtw_independent_dba", "ari_mean"]
        dba = g.loc[g["method"] == "shared_mdtw_dba", "ari_mean"]
        if euc.empty or indep.empty or dba.empty:
            continue
        euc_v, indep_v, dba_v = float(euc.iloc[0]), float(indep.iloc[0]), float(dba.iloc[0])
        for _, row in g.iterrows():
            delta_rows.append(
                {
                    "task": task,
                    "warp_strength": strength,
                    "replicate": rep,
                    "method": row["method"],
                    "ari_mean": row["ari_mean"],
                    "delta_vs_euclidean": float(row["ari_mean"]) - euc_v,
                    "delta_vs_independent": float(row["ari_mean"]) - indep_v,
                    "delta_vs_dba": float(row["ari_mean"]) - dba_v,
                }
            )
    deltas = pd.DataFrame(delta_rows)
    delta_sum = (
        deltas.groupby(["task", "warp_strength", "method"], as_index=False)
        .agg(
            delta_vs_euclidean_mean=("delta_vs_euclidean", "mean"),
            delta_vs_euclidean_std=("delta_vs_euclidean", "std"),
            delta_vs_independent_mean=("delta_vs_independent", "mean"),
            delta_vs_independent_std=("delta_vs_independent", "std"),
            ari_mean=("ari_mean", "mean"),
            ari_std=("ari_mean", "std"),
        )
    )
    delta_sum.to_csv(OUT / "warp_effect_deltas.csv", index=False)

    # Main figure: ARI vs warp for both tasks
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    colors = {
        "k_mdtsc": "#1f77b4",
        "k_dtw_mdtsc": "#ff7f0e",
        "shared_mdtw_dba": "#2ca02c",
        "k_dtw_independent_dba": "#d62728",
    }
    labels = {
        "k_mdtsc": "Euclidean K-MDTSC",
        "k_dtw_mdtsc": "Shared + arithmetic",
        "shared_mdtw_dba": "Shared + DBA",
        "k_dtw_independent_dba": "Independent DTW",
    }
    for ax, task, title in zip(
        axes,
        ["lead_defines_class", "lead_nuisance"],
        [
            "Task A: lead channel = class",
            "Task B: lead random (amplitude = class)",
        ],
    ):
        sub = across[across["task"] == task]
        for method in METHODS:
            m = sub[sub["method"] == method].sort_values("warp_strength")
            ax.errorbar(
                m["warp_strength"],
                m["ari_mean"],
                yerr=m["ari_std"],
                marker="o",
                capsize=3,
                color=colors[method],
                label=labels[method],
            )
        ax.set_xlabel("Common warp strength σ")
        ax.set_title(title)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Mean ARI (± std across replicates)")
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle("Common temporal warp × inter-channel delay tasks", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "warp_effect_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Delta figure for Task A: shared DBA − Euclidean
    fig, ax = plt.subplots(figsize=(7, 4))
    for method, lab in [
        ("shared_mdtw_dba", "Shared+DBA − Euclidean"),
        ("k_dtw_mdtsc", "Shared+arith − Euclidean"),
        ("k_dtw_independent_dba", "Independent − Euclidean"),
    ]:
        m = delta_sum[
            (delta_sum["task"] == "lead_defines_class")
            & (delta_sum["method"] == method)
        ].sort_values("warp_strength")
        ax.errorbar(
            m["warp_strength"],
            m["delta_vs_euclidean_mean"],
            yerr=m["delta_vs_euclidean_std"],
            marker="o",
            capsize=3,
            label=lab,
        )
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Common warp strength σ")
    ax.set_ylabel("ΔARI vs Euclidean")
    ax.set_title("Task A: advantage over Euclidean as warp grows")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "warp_effect_delta_vs_euclidean.png", dpi=150)
    plt.close(fig)

    report = {
        "experiment": "warp_effect_curves",
        "warp_grid": WARP_GRID,
        "n_replicates": N_REPLICATES,
        "seeds_per_replicate": SEEDS,
        "tasks": ["lead_defines_class", "lead_nuisance"],
        "unit": "independently generated dataset (replicate)",
        "summary_csv": str(OUT / "warp_effect_summary.csv"),
        "deltas_csv": str(OUT / "warp_effect_deltas.csv"),
        "figures": [
            str(FIG / "warp_effect_curves.png"),
            str(FIG / "warp_effect_delta_vs_euclidean.png"),
        ],
    }
    (OUT / "warp_effect_report.json").write_text(json.dumps(report, indent=2))
    print(across.to_string(index=False))
    print(json.dumps(report, indent=2))


def write_alignment_path_figure() -> None:
    """One illustrative pair: shared path vs independent per-channel paths."""
    X, y, meta = make_at_strength(
        1.25, class_dependent_delay=True, random_state=7, n_per_class=20, T=64
    )
    # Pick one series from each class
    a = X[y == 0][0]
    b = X[y == 1][0]
    shared_dist, shared_path = shared_path_mdtw_path(a, b)
    indep_dist = independent_channel_dtw(a, b)
    path0 = dtw_path_univariate(a[:, 0], b[:, 0])[1]
    path1 = dtw_path_univariate(a[:, 1], b[:, 1])[1]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes[0, 0].plot(a[:, 0], label="A ch0 (lead)")
    axes[0, 0].plot(a[:, 1], label="A ch1")
    axes[0, 0].set_title("Class-0 sample (sensor0 leads)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].plot(b[:, 0], label="B ch0")
    axes[0, 1].plot(b[:, 1], label="B ch1 (lead)")
    axes[0, 1].set_title("Class-1 sample (sensor1 leads)")
    axes[0, 1].legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot([p[1] for p in shared_path], [p[0] for p in shared_path], "-o", ms=2)
    ax.set_title(f"Shared-path MDTW (d={shared_dist:.2f})")
    ax.set_xlabel("time B")
    ax.set_ylabel("time A")
    ax.invert_yaxis()

    ax = axes[1, 1]
    ax.plot(
        [p[1] for p in path0],
        [p[0] for p in path0],
        "-o",
        ms=2,
        label="ch0 path",
    )
    ax.plot(
        [p[1] for p in path1],
        [p[0] for p in path1],
        "-o",
        ms=2,
        label="ch1 path",
    )
    ax.set_title(f"Independent paths (sum d={indep_dist:.2f})")
    ax.set_xlabel("time B")
    ax.set_ylabel("time A")
    ax.invert_yaxis()
    ax.legend(fontsize=8)
    fig.suptitle(
        "Independent alignment can match each channel's peak separately,\n"
        "erasing who-leads-whom; shared path keeps one common timeline.",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(FIG / "alignment_paths_shared_vs_independent.png", dpi=150)
    plt.close(fig)
    meta_out = {
        "shared_dist": shared_dist,
        "independent_dist": indep_dist,
        "figure": str(FIG / "alignment_paths_shared_vs_independent.png"),
        "generation": meta,
    }
    (OUT / "alignment_path_example.json").write_text(json.dumps(meta_out, indent=2))
    print("Wrote alignment path figure")


def main():
    db = ResultsDB(OUT / "runs" / "warp_effect_curves.jsonl")
    db.path.write_text("")
    write_alignment_path_figure()
    run_task("lead_defines_class", True, db)
    run_task("lead_nuisance", False, db)
    write_summaries(db)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Priority-1: verify multivariate DTW formulations and centroid updates.

Produces:
- Cross-channel boundary violation report for flattened DTW
- Warping-path visualizations
- Iteration-by-iteration comparison under identical initialization:
  K-MDTSC, Flattened Euclidean K-means, Shared MDTW+arithmetic,
  Shared MDTW+DBA
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kdtw_mdtsc.algorithms import FlattenedEuclideanKMeans, KDTWMDTSC, KMDTSC
from kdtw_mdtsc.data.synthetic import make_cross_channel_trap, make_interchannel_delay_classes
from kdtw_mdtsc.distances.dtw import (
    flattened_dtw,
    flattened_dtw_path,
    independent_channel_dtw,
    path_crosses_channel_boundary,
    shared_path_mdtw,
    shared_path_mdtw_path,
)
from kdtw_mdtsc.distances.euclidean import euclidean_mdtsc
from kdtw_mdtsc.experiments.results_db import ResultsDB


OUT = ROOT / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def experiment_cross_channel_paths() -> dict:
    a, b, meta = make_cross_channel_trap(T=20)
    flat_dist, flat_path, T = flattened_dtw_path(a, b)
    shared_dist, shared_path = shared_path_mdtw_path(a, b)
    indep_dist = independent_channel_dtw(a, b)
    euc = euclidean_mdtsc(a, b)
    report = path_crosses_channel_boundary(flat_path, T=T, D=2)

    # Visualize series and flattened path matrix
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes[0, 0].plot(a[:, 0], label="A ch0")
    axes[0, 0].plot(a[:, 1], label="A ch1")
    axes[0, 0].set_title("Series A")
    axes[0, 0].legend()
    axes[0, 1].plot(b[:, 0], label="B ch0")
    axes[0, 1].plot(b[:, 1], label="B ch1")
    axes[0, 1].set_title("Series B")
    axes[0, 1].legend()

    # Flattened path scatter in (i,j) flattened index space with channel cuts
    ax = axes[1, 0]
    pi = [p[0] for p in flat_path]
    pj = [p[1] for p in flat_path]
    ax.plot(pj, pi, "-o", markersize=3)
    for cut in (T,):
        ax.axhline(cut - 0.5, color="red", ls="--", lw=1, label="channel cut")
        ax.axvline(cut - 0.5, color="red", ls="--", lw=1)
    ax.set_xlabel("flattened index B")
    ax.set_ylabel("flattened index A")
    ax.set_title("Flattened DTW warping path")
    ax.invert_yaxis()
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[1, 1]
    pi = [p[0] for p in shared_path]
    pj = [p[1] for p in shared_path]
    ax.plot(pj, pi, "-o", markersize=3, color="green")
    ax.set_xlabel("time B")
    ax.set_ylabel("time A")
    ax.set_title("Shared-path MDTW warping path")
    ax.invert_yaxis()
    fig.tight_layout()
    fig_path = FIG / "cross_channel_warping_paths.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    result = {
        "experiment": "cross_channel_path_audit",
        "meta": meta,
        "distances": {
            "euclidean_mdtsc": euc,
            "flattened_dtw": flat_dist,
            "independent_channel_dtw": indep_dist,
            "shared_path_mdtw": shared_dist,
        },
        "flattened_path_audit": {
            k: v for k, v in report.items() if k != "violations"
        },
        "flattened_has_cross_channel_violation": report["has_cross_channel_violation"],
        "n_channel_mismatch_pairs": report["n_channel_mismatch"],
        "figure": str(fig_path),
        "recommendation": (
            "Preserve flattened DTW as a reproducibility / negative-control "
            "baseline; use shared-path MDTW as the channel-boundary-preserving "
            "primary method."
            if report["has_cross_channel_violation"]
            else "No cross-channel violations detected on this trap; still "
            "formalize shared-path local cost ||x_t-y_s||_2^2 in the manuscript."
        ),
    }
    (OUT / "cross_channel_path_audit.json").write_text(json.dumps(result, indent=2))
    return result


def experiment_iteration_equivalence() -> dict:
    """Compare algorithms iteration-by-iteration under fixed init on synthetic data."""
    X, y, meta = make_interchannel_delay_classes(
        n_per_class=20, T=40, delay=8, random_state=0
    )
    # Fixed initialization: first sample of each class
    init = np.array([0, 20])
    methods = {
        "k_mdtsc": KMDTSC(n_clusters=2, init_indices=init, random_state=0, max_iter=15),
        "flat_euc": FlattenedEuclideanKMeans(
            n_clusters=2, init_indices=init, random_state=0, max_iter=15
        ),
        "shared_arith": KDTWMDTSC(
            n_clusters=2,
            formulation="shared",
            centroid_mode="arithmetic",
            init_indices=init,
            random_state=0,
            max_iter=15,
        ),
        "shared_dba": KDTWMDTSC(
            n_clusters=2,
            formulation="shared",
            centroid_mode="dba",
            init_indices=init,
            random_state=0,
            max_iter=15,
            dba_inner_iter=3,
        ),
        "indep_dba": KDTWMDTSC(
            n_clusters=2,
            formulation="independent",
            centroid_mode="dba",
            init_indices=init,
            random_state=0,
            max_iter=15,
            dba_inner_iter=3,
        ),
        "flat_dba": KDTWMDTSC(
            n_clusters=2,
            formulation="flattened",
            centroid_mode="dba",
            init_indices=init,
            random_state=0,
            max_iter=15,
            dba_inner_iter=3,
        ),
    }

    from sklearn.metrics import adjusted_rand_score

    rows = []
    histories = {}
    for name, est in methods.items():
        res = est.fit(X)
        ari = float(adjusted_rand_score(y, res.labels))
        histories[name] = res.history
        rows.append(
            {
                "method": name,
                "ari": ari,
                "inertia": res.inertia,
                "n_iter": res.n_iter,
                "meta": res.meta,
                "final_labels": res.labels.tolist(),
            }
        )

    # Plot objective trajectories (each method uses its own objective)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, hist in histories.items():
        if not hist:
            continue
        xs = [h["iter"] for h in hist]
        ys = [h["inertia"] for h in hist]
        ax.plot(xs, ys, marker="o", label=name)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Method-specific objective")
    ax.set_title("Iteration trajectories under identical initialization")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig_path = FIG / "iteration_trajectories.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    # Equivalence check: K-MDTSC vs flattened Euclidean labels
    same_as_kmdtsc = {
        r["method"]: r["final_labels"] == rows[0]["final_labels"] for r in rows
    }

    out = {
        "experiment": "iteration_equivalence",
        "data_meta": meta,
        "init_indices": init.tolist(),
        "results": rows,
        "label_equivalence_to_k_mdtsc": same_as_kmdtsc,
        "figure": str(fig_path),
        "finding": (
            "K-MDTSC Euclidean and DTW-based methods optimize different "
            "objectives; arithmetic-mean under DTW is not equivalent to DBA."
        ),
    }
    (OUT / "iteration_equivalence.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def main():
    db = ResultsDB(OUT / "runs" / "verification.jsonl")
    cross = experiment_cross_channel_paths()
    db.append(
        {
            "dataset": "synthetic_cross_channel_trap",
            "dataset_version": "synthetic_v1",
            "method": "path_audit",
            "seed": 0,
            "ari": None,
            "extra": cross,
        }
    )
    print("=== Cross-channel path audit ===")
    print(json.dumps({k: cross[k] for k in [
        "distances",
        "flattened_has_cross_channel_violation",
        "n_channel_mismatch_pairs",
        "recommendation",
    ]}, indent=2))

    it = experiment_iteration_equivalence()
    for r in it["results"]:
        db.append(
            {
                "dataset": "synthetic_interchannel_delay",
                "dataset_version": "synthetic_v1",
                "method": r["method"],
                "seed": 0,
                "ari": r["ari"],
                "ami": None,
                "objective": r["inertia"],
                "n_iter": r["n_iter"],
            }
        )
    print("\n=== Iteration equivalence (ARI) ===")
    for r in it["results"]:
        print(f"  {r['method']:16s} ARI={r['ari']:.3f}  inertia={r['inertia']:.3f}  iters={r['n_iter']}")
    print("Label equivalence to K-MDTSC:", it["label_equivalence_to_k_mdtsc"])
    print(f"\nWrote figures under {FIG}")


if __name__ == "__main__":
    main()

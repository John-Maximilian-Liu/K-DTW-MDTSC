#!/usr/bin/env python3
"""Priority experiment: inter-channel temporal dependency preservation.

Compares shared-path MDTW vs independent-channel DTW when:
  (A) delay sign encodes class membership (should preserve)
  (B) delay is class-independent nuisance (may remove)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kdtw_mdtsc.algorithms import KDTWMDTSC, KMDTSC
from kdtw_mdtsc.data.synthetic import make_interchannel_delay_classes
from kdtw_mdtsc.experiments.results_db import ResultsDB
from kdtw_mdtsc.metrics.clustering import timed_fit

OUT = ROOT / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

METHODS = [
    ("k_mdtsc", lambda k, s: KMDTSC(n_clusters=k, random_state=s, max_iter=25)),
    (
        "shared_dba",
        lambda k, s: KDTWMDTSC(
            n_clusters=k,
            formulation="shared",
            centroid_mode="dba",
            random_state=s,
            max_iter=12,
            dba_inner_iter=2,
        ),
    ),
    (
        "independent_dba",
        lambda k, s: KDTWMDTSC(
            n_clusters=k,
            formulation="independent",
            centroid_mode="dba",
            random_state=s,
            max_iter=12,
            dba_inner_iter=2,
        ),
    ),
    (
        "flattened_dba",
        lambda k, s: KDTWMDTSC(
            n_clusters=k,
            formulation="flattened",
            centroid_mode="dba",
            random_state=s,
            max_iter=12,
            dba_inner_iter=2,
        ),
    ),
]


def run_scenario(class_dependent: bool, n_seeds: int = 10) -> list[dict]:
    X, y, meta = make_interchannel_delay_classes(
        n_per_class=25,
        T=40,
        delay=10,
        random_state=42,
        class_dependent_delay=class_dependent,
    )
    rows = []
    scen = (
        "class_dependent_delay" if class_dependent else "class_independent_delay"
    )
    for seed in range(n_seeds):
        for name, factory in METHODS:
            print(f"  [{scen}] method={name} seed={seed}", flush=True)
            est = factory(2, seed)

            def _fit(est=est):
                return est.fit(X)

            res, res_stats = timed_fit(_fit)
            ari = float(adjusted_rand_score(y, res.labels))
            ami = float(adjusted_mutual_info_score(y, res.labels))
            print(
                f"    ARI={ari:.3f} AMI={ami:.3f} t={res_stats['runtime_sec']:.2f}s",
                flush=True,
            )
            rows.append(
                {
                    "scenario": scen,
                    "dataset": "synthetic_interchannel",
                    "dataset_version": "synthetic_v1",
                    "method": name,
                    "seed": seed,
                    "ari": ari,
                    "ami": ami,
                    "runtime_sec": res_stats["runtime_sec"],
                    "rss_delta_mb": res_stats["rss_delta_mb"],
                    "objective": res.inertia,
                    "meta": meta,
                }
            )
    return rows


def main():
    db = ResultsDB(OUT / "runs" / "interchannel.jsonl")
    all_rows = []
    for dep in (True, False):
        print(f"Running scenario class_dependent={dep} ...")
        rows = run_scenario(dep, n_seeds=10)
        all_rows.extend(rows)
        for r in rows:
            db.append(r)

    # Aggregate
    import pandas as pd

    df = pd.DataFrame(all_rows)
    summary = (
        df.groupby(["scenario", "method"])[["ari", "ami", "runtime_sec"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.to_csv(OUT / "interchannel_summary.csv", index=False)
    print(summary)

    # Plot mean ARI
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, scen in zip(axes, ["class_dependent_delay", "class_independent_delay"]):
        sub = df[df["scenario"] == scen]
        means = sub.groupby("method")["ari"].mean().reindex([m[0] for m in METHODS])
        stds = sub.groupby("method")["ari"].std().reindex([m[0] for m in METHODS])
        ax.bar(range(len(means)), means.values, yerr=stds.values, capsize=4)
        ax.set_xticks(range(len(means)))
        ax.set_xticklabels(means.index, rotation=30, ha="right", fontsize=8)
        ax.set_title(scen)
        ax.set_ylabel("ARI")
        ax.set_ylim(-0.05, 1.05)
    fig.suptitle("Inter-channel delay: shared vs independent alignment")
    fig.tight_layout()
    fig.savefig(FIG / "interchannel_ari.png", dpi=150)
    plt.close(fig)

    finding = {
        "experiment": "interchannel_dependency",
        "summary_csv": str(OUT / "interchannel_summary.csv"),
        "figure": str(FIG / "interchannel_ari.png"),
        "hypothesis": (
            "When inter-channel delay encodes class, shared-path MDTW should "
            "outperform independent-channel DTW; when delay is nuisance-only, "
            "independent alignment may match or exceed shared-path."
        ),
    }
    (OUT / "interchannel_finding.json").write_text(json.dumps(finding, indent=2))
    print(json.dumps(finding, indent=2))


if __name__ == "__main__":
    main()

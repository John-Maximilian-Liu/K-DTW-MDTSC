#!/usr/bin/env python3
"""Verify numerical identities before Electronics manuscript freeze.

Identity (same 30 datasets, equal weights, same seed-averaged ARIs):
  mean(ARI_shared - ARI_indep)
    == mean(ARI_mufasa - ARI_indep) - mean(ARI_mufasa - ARI_shared)

Also:
  mean_30 == (24 * mean_additional24 + 6 * mean_common_input_uea6) / 30
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "uea30_common"
WIDE = OUT / "table_per_dataset_methods.csv"
PRIM = OUT / "table_primary_shared_minus_indep.csv"
VER = OUT / "numerical_identity_verification.json"
EXPL = OUT / "table_common_input_uea6_vs_original_resolution_uea6.csv"


def main():
    wide = pd.read_csv(WIDE)
    prim = pd.read_csv(PRIM)

    si = wide["ari_dtw_kmedoids_shared"] - wide["ari_dtw_kmedoids_independent"]
    ms = wide["ari_mufasa"] - wide["ari_dtw_kmedoids_shared"]
    mi = wide["ari_mufasa"] - wide["ari_dtw_kmedoids_independent"]

    mean_si = float(si.mean())
    mean_ms = float(ms.mean())
    mean_mi = float(mi.mean())
    implied = mean_mi - mean_ms
    per_ds_gap = float(np.max(np.abs((mi - ms) - si)))

    d24 = prim.loc[prim["partition"] == "additional", "delta_ari"].astype(float)
    d6 = prim.loc[prim["partition"] == "exploratory", "delta_ari"].astype(float)
    mean24 = float(d24.mean())
    mean6 = float(d6.mean())
    recon30 = (24 * mean24 + 6 * mean6) / 30
    back_out_6 = (30 * mean_si - 24 * mean24) / 6

    report = {
        "identity_mufasa_diffs_minus_equals_shared_minus_indep": {
            "mean_mufasa_minus_shared": mean_ms,
            "mean_mufasa_minus_independent": mean_mi,
            "implied_shared_minus_indep": implied,
            "direct_shared_minus_indep_all30": mean_si,
            "absolute_difference": abs(mean_si - implied),
            "max_abs_per_dataset_gap": per_ds_gap,
            "holds_to_machine_precision": abs(mean_si - implied) < 1e-15 and per_ds_gap < 1e-15,
            "rounded_display_check": {
                "0.0430_minus_0.0232": 0.0430 - 0.0232,
                "unrounded_implied": implied,
                "note": "Display rounding 0.0430-0.0232=+0.0198; unrounded mean is +0.0197415...",
            },
        },
        "partition_weighted_mean": {
            "additional_24_mean_delta_ari": mean24,
            "common_input_uea6_mean_delta_ari": mean6,
            "all30_mean_delta_ari": mean_si,
            "reconstructed_all30_from_24_and_6": recon30,
            "back_out_common_input_uea6_from_30_and_24": back_out_6,
            "holds": abs(recon30 - mean_si) < 1e-15,
        },
        "n_datasets": {"all30": int(len(wide)), "additional24": int(len(d24)), "common_input_uea6": int(len(d6))},
    }
    VER.write_text(json.dumps(report, indent=2))

    # Explicitly labeled comparison table (avoid mixing versions)
    orig = pd.read_csv(ROOT / "results" / "table_uea6_shared_vs_indep_medoids.csv")
    rows = []
    for _, r in orig.iterrows():
        name = r["dataset"]
        p = prim.loc[prim["dataset"] == name].iloc[0]
        rows.append(
            {
                "dataset": name,
                "delta_ARI_shared_minus_indep__original_resolution_UEA6": float(r["delta_ari_mean"]),
                "delta_ARI_shared_minus_indep__common_input_UEA6": float(p["delta_ari"]),
                "data_version_original": r["dataset_version"],
                "data_version_common_input": "mufasa_downsampled_clustering_V2",
            }
        )
    cmp = pd.DataFrame(rows)
    cmp.to_csv(EXPL, index=False)

    # Also rewrite the short comparison with explicit headers
    short = cmp.rename(
        columns={
            "delta_ARI_shared_minus_indep__original_resolution_UEA6": "original_resolution_UEA6",
            "delta_ARI_shared_minus_indep__common_input_UEA6": "common_input_UEA6",
        }
    )[["dataset", "original_resolution_UEA6", "common_input_UEA6"]]
    short.to_csv(OUT / "table_exploratory_version_comparison.csv", index=False)

    print(json.dumps(report, indent=2))
    print("Wrote", VER)
    print("Wrote", EXPL)


if __name__ == "__main__":
    main()

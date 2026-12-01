#!/usr/bin/env python3
"""Acceptance checks for the Electronics UEA-30 package."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kdtw_mdtsc.data.mufasa_archive import EXPLORATORY_SIX, UEA30, additional_24, load_mufasa_dataset

OUT = ROOT / "results" / "uea30_common"
RUNS = OUT / "runs" / "uea30_common.jsonl"
MAN = OUT / "expected_runs_manifest.json"
REPORT = OUT / "acceptance_report.json"


def main():
    checks = []
    man = json.loads(MAN.read_text())
    assert len(man["uea30"]) == 30 and len(set(man["uea30"])) == 30
    assert len(man["exploratory_six"]) == 6 and len(man["additional_24"]) == 24
    assert set(man["exploratory_six"]).isdisjoint(man["additional_24"])
    assert set(man["exploratory_six"]) | set(man["additional_24"]) == set(man["uea30"])
    checks.append({"id": "manifest_partition_6_24", "ok": True})

    rows = []
    for line in RUNS.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    last = {}
    for r in rows:
        last[(r["dataset"], r["method"], r["seed"])] = r

    # Primary cells disposition
    primary_methods = ["dtw_kmedoids_shared", "dtw_kmedoids_independent"]
    missing_primary = []
    for ds in UEA30:
        for m in primary_methods:
            for s in range(10):
                rec = last.get((ds, m, s))
                if not rec or rec.get("status") != "ok":
                    missing_primary.append((ds, m, s, None if not rec else rec.get("status")))
    checks.append(
        {
            "id": "primary_medoids_full_coverage",
            "ok": len(missing_primary) == 0,
            "missing": missing_primary[:20],
            "n_missing": len(missing_primary),
        }
    )

    # Shared/indep same x_sha per dataset
    sha_ok = True
    sha_issues = []
    for ds in UEA30:
        shas = {
            last[(ds, m, 0)]["x_sha256"]
            for m in primary_methods
            if (ds, m, 0) in last
        }
        if len(shas) != 1:
            sha_ok = False
            sha_issues.append((ds, list(shas)))
    checks.append({"id": "shared_indep_same_observations", "ok": sha_ok, "issues": sha_issues})

    # MUFASA official
    mufasa_meta_ok = True
    mufasa_missing = []
    for ds in UEA30:
        for s in range(10):
            rec = last.get((ds, "mufasa", s))
            if not rec or rec.get("status") != "ok":
                mufasa_missing.append((ds, s))
                continue
            meta = rec.get("algo_meta") or {}
            if meta.get("upstream_commit") != "9c05d415efee81fca1a87c1e91623db613ea2ecc":
                mufasa_meta_ok = False
    checks.append(
        {
            "id": "mufasa_pinned_official",
            "ok": mufasa_meta_ok and len(mufasa_missing) == 0,
            "n_missing": len(mufasa_missing),
            "missing": mufasa_missing[:20],
        }
    )

    # Secondary disposition counts
    sec = defaultdict(lambda: defaultdict(int))
    for m in ["flattened_euclidean_kmeans", "k_dtw_mdtsc", "shared_mdtw_dba"]:
        for ds in UEA30:
            for s in range(10):
                rec = last.get((ds, m, s))
                st = "missing" if not rec else rec.get("status", "missing")
                sec[m][st] += 1
    checks.append({"id": "secondary_disposition", "ok": True, "counts": {m: dict(v) for m, v in sec.items()}})

    # Version labeling
    versions = sorted({r.get("dataset_version") for r in last.values()})
    checks.append(
        {
            "id": "dataset_version_labels",
            "ok": "mufasa_downsampled_clustering_V2" in versions,
            "versions": versions,
            "original_res_tables_separate": (ROOT / "results" / "table_uea6_shared_vs_indep_medoids.csv").exists(),
        }
    )

    # Protocol freeze hash present
    freeze = ROOT / "protocols" / "uea30_electronics_v1.FREEZE.txt"
    checks.append({"id": "protocol_freeze_present", "ok": freeze.exists(), "text": freeze.read_text()[:300] if freeze.exists() else None})

    # Spot-check one small case from raw input
    ds = load_mufasa_dataset("BasicMotions")
    rec = last[("BasicMotions", "dtw_kmedoids_shared", 0)]
    from sklearn.metrics import adjusted_rand_score
    import numpy as np

    ari = float(adjusted_rand_score(ds.y, np.asarray(rec["labels"])))
    checks.append(
        {
            "id": "spotcheck_basicmotions_ari",
            "ok": abs(ari - float(rec["ari"])) < 1e-9,
            "saved": rec["ari"],
            "recomputed": ari,
            "x_sha": ds.x_sha256,
        }
    )

    overall = all(c.get("ok") for c in checks if c["id"] != "secondary_disposition")
    # secondary may be partial — not a primary failure
    report = {
        "overall_primary_acceptance": overall,
        "checks": checks,
        "n_deduped_records": len(last),
        "partition": {
            "uea30": UEA30,
            "exploratory": EXPLORATORY_SIX,
            "additional24": additional_24(),
        },
    }
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2)[:4000])
    print("Wrote", REPORT)
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())

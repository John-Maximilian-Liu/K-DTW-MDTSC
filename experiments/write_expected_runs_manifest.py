#!/usr/bin/env python3
"""Write machine-readable expected-runs manifest for protocol uea30_electronics_v1."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))

from kdtw_mdtsc.data.mufasa_archive import EXPLORATORY_SIX, UEA30, additional_24

OUT = ROOT / "results" / "uea30_common" / "expected_runs_manifest.json"
SEEDS = list(range(10))
PROTOCOL = "uea30_electronics_v1"

# Primary: all 30 × 2 methods × 10 seeds
# MUFASA: all 30 × 10 seeds
# Secondary: all 30 for euclidean + k_dtw_mdtsc; DBA on exploratory + small-cost sets
PRIMARY = ["dtw_kmedoids_shared", "dtw_kmedoids_independent"]
MUFASA = ["mufasa"]
SECONDARY_ALWAYS = ["flattened_euclidean_kmeans", "k_dtw_mdtsc"]
SECONDARY_DBA = ["shared_mdtw_dba"]


def cells():
    rows = []
    for ds in UEA30:
        part = "exploratory" if ds in EXPLORATORY_SIX else "additional"
        for m in PRIMARY + MUFASA + SECONDARY_ALWAYS:
            for s in SEEDS:
                rows.append(
                    {
                        "dataset": ds,
                        "partition": part,
                        "method": m,
                        "seed": s,
                        "required": True,
                    }
                )
        # DBA on all 30 as secondary (protocol); may be marked timeout later
        for m in SECONDARY_DBA:
            for s in SEEDS:
                rows.append(
                    {
                        "dataset": ds,
                        "partition": part,
                        "method": m,
                        "seed": s,
                        "required": True,
                        "note": "secondary_prototype_ablation",
                    }
                )
    return rows


def main():
    rows = cells()
    man = {
        "protocol_id": PROTOCOL,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "uea30": UEA30,
        "exploratory_six": EXPLORATORY_SIX,
        "additional_24": additional_24(),
        "seeds": SEEDS,
        "n_cells": len(rows),
        "n_datasets": 30,
        "methods": PRIMARY + MUFASA + SECONDARY_ALWAYS + SECONDARY_DBA,
        "cells": rows,
    }
    assert len(UEA30) == 30 and len(set(UEA30)) == 30
    assert len(additional_24()) == 24
    OUT.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(man, indent=2)
    OUT.write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    stamp = OUT.with_suffix(".sha256")
    stamp.write_text(digest + "\n")
    print("Wrote", OUT)
    print("sha256", digest)
    print("n_cells", len(rows))


if __name__ == "__main__":
    main()

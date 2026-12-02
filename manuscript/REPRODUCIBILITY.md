# Reproducibility — Electronics UEA-30 study

## Code snapshot

- Protocol ID: `uea30_electronics_v1`
- Protocol files: `protocols/uea30_electronics_v1.yaml`, `protocols/uea30_electronics_v1.FREEZE.txt`
- Starting commit at freeze: see FREEZE.txt (`code_snapshot_commit`)
- MUFASA upstream: `9c05d415efee81fca1a87c1e91623db613ea2ecc` (`third_party/MUFASA_PIN.txt`)

## Environment

```bash
pip install -e ".[dev]"
pip install h5py gdown tqdm  # archive + MUFASA adapter deps
bash scripts/fetch_mufasa_code.sh
bash scripts/fetch_mufasa_archive.sh
```

Capture versions after install:

```bash
python3 - <<'PY'
import platform, numpy, sklearn, numba, h5py, sys
print(platform.platform())
print(sys.version)
print('numpy', numpy.__version__)
print('sklearn', sklearn.__version__)
print('numba', numba.__version__)
print('h5py', h5py.__version__)
PY
```

## Commands (copy-paste)

```bash
# Semantic tests
python3 -m pytest tests/test_mdtw_semantics_freeze.py tests/test_dtw_formulations.py -q

# Expected-run manifest
python3 experiments/write_expected_runs_manifest.py

# Smoke (BasicMotions, 2 seeds, all methods)
python3 experiments/09_uea30_common_input_benchmark.py --smoke

# Full primary (shared vs independent medoids, 10 seeds, all 30)
python3 experiments/09_uea30_common_input_benchmark.py --primary-only --cheap-first --seeds 10

# Official MUFASA adapter
python3 experiments/09_uea30_common_input_benchmark.py --mufasa-only --cheap-first --seeds 10

# Secondary (Euclidean, shared+arith, shared+DBA)
python3 experiments/09_uea30_common_input_benchmark.py --secondary-only --cheap-first --seeds 10

# Synthetic Task A/B, 30 generated datasets
python3 experiments/08b_warp_effect_curves_v2.py --n-replicates 30

# Analyze + figures
python3 experiments/10_analyze_uea30_common.py

# Numerical identity check (MUFASA contrasts ↔ all-30 ΔARI; 24/6 partition weights)
python3 experiments/12_verify_delta_identity.py

# Historical original-resolution UEA-6 (separate tables; do not mix with common-input UEA-6)
python3 experiments/07_uea6_shared_vs_independent_medoids.py  # already frozen results in results/
python3 experiments/05_uea6_paired_main_table.py
```

Resume is automatic: completed `(dataset, method, seed)` rows in
`results/uea30_common/runs/uea30_common.jsonl` are skipped. Distance matrices
are cached under `data/mufasa/distance_cache/` keyed by dataset, formulation,
and input SHA-256.

## Outputs

| Artifact | Path |
|----------|------|
| Run JSONL | `results/uea30_common/runs/uea30_common.jsonl` |
| Analysis report | `results/uea30_common/analysis_report.json` |
| Primary ΔARI table | `results/uea30_common/table_primary_shared_minus_indep.csv` |
| Coverage | `results/uea30_common/coverage_by_method_dataset.csv` |
| Manuscript | `manuscript/electronics_kdtw_mdtsc.md` |
| Original-res UEA-6 | `results/table_uea6_*` (do not mix with common-input) |

## Constraints

- Do not re-normalize the MUFASA H5 archive.
- Do not impute missing cells; mark status explicitly.
- Labels never enter fitting except scalar K.
- Outer square-root is **not** applied to DTW costs before the medoid solver.

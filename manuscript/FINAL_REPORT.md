# Final report — Electronics UEA-30 study

**Protocol:** `uea30_electronics_v1` (frozen before additional-24 scoring)  
**Branch:** `cursor/electronics-uea30-manuscript-313f`  
**Starting commit at freeze:** `f750c9af74bd656ac5c9acd3e6c68dc0607bc15d`  
**MUFASA pin:** `9c05d415efee81fca1a87c1e91623db613ea2ecc`

## Coverage (actual, verified)

| Method | Full 10-seed / 30 | Status |
|--------|-------------------|--------|
| `dtw_kmedoids_shared` | **30/30** | ok |
| `dtw_kmedoids_independent` | **30/30** | ok |
| `mufasa` | **30/30** | ok (pinned official) |
| `flattened_euclidean_kmeans` | **30/30** | ok |
| `k_dtw_mdtsc` | **30/30** | ok |
| `shared_mdtw_dba` | **30/30** | ok |

Manifest cells: **1800/1800** with final disposition `ok`. Acceptance: **pass**.

## Primary estimand (additional-24)

- Denominator: **24/24**
- Mean ΔARI(shared − independent): **+0.017543**
- Bootstrap 95% CI (10,000; seed 20261130): **[0.000279, 0.035211]**
- Median / range: 0.006053 / [−0.088017, 0.110091]
- WTL (|Δ|<0.0005): **12 / 5 / 7**

## MUFASA contrasts (30/30)

- MUFASA − shared: mean **+0.0232**, CI [−0.0061, 0.0526], WTL 21/2/7
- MUFASA − independent: mean **+0.0430**, CI [0.0079, 0.0794], WTL 19/1/10

## Numerical identity (verified, unrounded)

On the same 30 datasets and weights:
`mean(MUFASA−indep) − mean(MUFASA−shared) = mean(shared−indep) = 0.0197415014008882`
(display check \(0.0430-0.0232=+0.0198\)).  
Also `(24·0.017543 + 6·0.028535)/30 = 0.019742`, so common-input UEA-6 mean ≈ **+0.029** at three decimals.  
Artifact: `results/uea30_common/numerical_identity_verification.json`.  
Labeled UEA-6 comparison: `table_common_input_uea6_vs_original_resolution_uea6.csv`.

## Secondary arithmetic − DBA (30/30)

- Mean ΔARI: **−0.0049**, CI [−0.0208, 0.0097], WTL 16/3/11

## Prior six / original-resolution

- Historical tables preserved under `results/table_uea6_*` (separate from common-input).
- Epilepsy reversal (−0.287) preserved on both versions.
- FingerMovements near-zero sign flip across versions: `table_exploratory_version_comparison.csv`.

## Synthetic Task A/B (30 generated datasets)

- Task A: large positive shared−indep ΔARI across warp grid.
- Task B: near-zero/negative.
- Artifacts: `results/synthetic_v2/`

## Artifact paths

- Runs: `results/uea30_common/runs/uea30_common.jsonl`
- Analysis: `results/uea30_common/analysis_report.json`
- Acceptance: `results/uea30_common/acceptance_report.json`
- Manuscript: `manuscript/electronics_kdtw_mdtsc.md` / `.html`
- Repro: `manuscript/REPRODUCIBILITY.md`
- Protocol: `protocols/uea30_electronics_v1.yaml`

## Reproduction commands

```bash
bash scripts/fetch_mufasa_code.sh
bash scripts/fetch_mufasa_archive.sh
pip install -e ".[dev]" && pip install h5py gdown tqdm
python3 -m pytest tests/test_mdtw_semantics_freeze.py tests/test_dtw_formulations.py -q
python3 experiments/09_uea30_common_input_benchmark.py --smoke
python3 experiments/09_uea30_common_input_benchmark.py --primary-only --cheap-first --seeds 10
python3 experiments/09_uea30_common_input_benchmark.py --mufasa-only --cheap-first --seeds 10
python3 experiments/09_uea30_common_input_benchmark.py --secondary-only --cheap-first --seeds 10
python3 experiments/08b_warp_effect_curves_v2.py --n-replicates 30
python3 experiments/10_analyze_uea30_common.py
python3 experiments/11_acceptance_check.py
python3 manuscript/render_html.py
```

## Scientific vs execution

- Primary question answered with complete measurements: small positive mean favor for shared; CI barely excludes zero.
- Negative/near-zero effects on many datasets (including Epilepsy) are retained as scientific results.
- No execution failures on the frozen primary or secondary cells.
- Paper not submitted; archives not redistributed; no new charges incurred.

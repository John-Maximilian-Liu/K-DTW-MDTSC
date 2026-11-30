# Experimental Protocol (Frozen)

This protocol is fixed **before** interpreting main benchmark results.

## Configuration

| Item | Value |
|---|---|
| \(K\) | Number of ground-truth classes (disclosed assumption) |
| Preprocessing | Per-series, per-channel z-normalization; merge UEA train+test |
| Primary warping window | Full DTW (`window=None`) |
| Seeds | 10 independent runs for stochastic methods (`0..9`) |
| Hyperparameters | Not selected using labels |
| Timeout | 600 s per (dataset, method, seed) when enforced by runner |
| Hardware / threads | Recorded in run metadata; keep constant within a table |
| Result store | JSONL run records under `results/runs/` |
| Figures/tables | Generated only from the results DB (`experiments/04_generate_tables.py`) |

## Metrics

| Metric | Role |
|---|---|
| ARI | **Primary** external agreement with UEA class labels |
| AMI | Secondary external metric |
| Runtime (s) | Efficiency |
| RSS delta (MB) | Coarse memory proxy |
| Completion / errors | Feasibility |
| Objective | Method-specific; **not** compared across different distances |

## Statistical analysis

1. Aggregate seeds **within** each dataset (mean ARI).
2. Treat each **dataset** as one paired unit.
3. Report \(\Delta\mathrm{ARI}_{m,d}=\overline{\mathrm{ARI}}_{m,d}-\overline{\mathrm{ARI}}_{\mathrm{shared\_dba},d}\).
4. Summarize mean/median \(\Delta\mathrm{ARI}\), win/tie/loss, completion counts.
5. Do **not** treat 10 seeds as 10 independent datasets (avoids pseudoreplication).

## Tables

- **Table 1 (planned):** MUFASA downsampled UEA-30 versions — separate `dataset_version` tag.
- **Table 2:** Full-resolution six-dataset subset (`uea_fullres_merged_train_test`).

Never mix runtime from a downsampled version with ARI from full resolution for the same named dataset.

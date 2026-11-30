# Experimental Protocol (Frozen)

This protocol is fixed **before** interpreting main benchmark results.

Canonical machine-readable freeze: `kdtw_mdtsc/experiments/frozen_config.py`
(`uea6_main_table_v1`).

## Configuration

| Item | Value |
|---|---|
| \(K\) | Number of ground-truth classes (disclosed assumption) |
| Preprocessing | Per-series, per-channel z-normalization; merge UEA train+test |
| Channel weights | Uniform (local cost \(\|x_t-y_s\|_2^2\)) |
| Primary warping window | Full DTW (`window=None`) |
| Seeds | 10 predetermined seeds (`0..9`); paired methods share init indices |
| Hyperparameters | Not selected using labels |
| Timeout | 900 s per (dataset, method, seed) in the paired main-table runner |
| Hardware / threads | Recorded in run metadata; keep constant within a table |
| Result store | JSONL run records under `results/runs/` |
| Figures/tables | Generated only from the results DB |

## Paired main-table rule

For each dataset and seed, **K-DTW-MDTSC** and **shared MDTW+DBA** receive the
same input tensor, preprocessing, distance, window, and initial sample indices.
They differ only in the prototype-update step (arithmetic mean vs DBA).
Report per-dataset mean ARI, seed-wise ARI std, mean runtime, timeouts/errors,
and dataset-level \(\Delta\mathrm{ARI}=\overline{\mathrm{ARI}}_{\mathrm{K\text{-}DTW}}-\overline{\mathrm{ARI}}_{\mathrm{DBA}}\).
Seeds measure initialization stability; **do not** treat seed-runs as independent tasks.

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
- **Table 2 (frozen main):** Full-resolution six-dataset paired K-DTW-MDTSC vs shared MDTW+DBA (`experiments/05_uea6_paired_main_table.py`).
- **Synthetic factorial:** common warp × channel delay (`experiments/06_warp_delay_factorial.py`).

Never mix runtime from a downsampled version with ARI from full resolution for the same named dataset.

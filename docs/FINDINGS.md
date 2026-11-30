# Experimental Findings

## Positioning (from ablation)

Under identical shared-path MDTW, **K-DTW-MDTSC** and **shared MDTW+DBA** differ **only** in the prototype-update step (pointwise arithmetic mean vs DBA). Assignment, local cost, window, channel weights, empty-cluster repair, and (in the main table) init indices are shared. See `docs/METHOD.md`.

**Implication:** there is no separate assignment-rule novelty. Dataset-level mean \(\Delta\mathrm{ARI}\) of arithmetic vs DBA is near zero / slightly negative. The distinctive empirical contribution is the **alignment-mechanism study** (shared path vs independent vs Euclidean under controlled common warp × channel delay).

---

## 1. Frozen UEA-6 paired main table (`uea6_main_table_v1`)

Config: seeds `0..9`, shared init indices per seed, full DTW, uniform channel weights, max_iter=30, dba_inner_iter=5, timeout=900s.  
Source: `results/table_uea6_paired_main.csv`, `results/runs/uea6_paired_main.jsonl`.

| Dataset | ARI K-DTW-MDTSC | ±std | ARI MDTW+DBA | ±std | ΔARI (K−DBA) | t_K (s) | t_DBA (s) | DBA/K cost | timeout/err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BasicMotions | 0.528 | 0.111 | 0.509 | 0.174 | **+0.019** | 0.21 | 0.44 | 2.1× | 0/0 |
| RacketSports | 0.466 | 0.015 | 0.548 | 0.106 | **−0.083** | 0.24 | 0.68 | 2.8× | 0/0 |
| Epilepsy | 0.068 | 0.048 | 0.194 | 0.081 | **−0.125** | 7.55 | 8.99 | 1.2× | 0/0 |
| UWaveGestureLibrary | 0.666 | 0.052 | 0.617 | 0.082 | **+0.049** | 17.4 | 76.1 | 4.4× | 0/0 |
| NATOPS | 0.524 | 0.044 | 0.519 | 0.052 | **+0.006** | 1.03 | 2.33 | 2.3× | 0/0 |
| FingerMovements | 0.005 | 0.002 | 0.004 | 0.002 | **+0.000** | 0.37 | 1.79 | 4.8× | 0/0 |

Cross-dataset (dataset = unit): mean ΔARI = **−0.022**, median **+0.003**, wins/losses = **4/2**.  
Seeds measure init stability only — not independent tasks.

**Ablation takeaway:** replacing DBA with arithmetic mean does **not** yield a consistent ARI gain; DBA costs ~1.2–4.8× runtime. Report the update-step ΔARI table; do not claim a new objective beyond DTW+DBA.

---

## 2. Common warp × channel-delay factorial

Design: all channels share one random monotonic time warp; class label = which sensor leads. Warp levels none/weak/strong (σ = 0 / 0.35 / 1.50). Five independent replicates × 5 init seeds.  
Source: `results/warp_delay_summary.csv`.

| Warp | K-MDTSC (Euc) | K-DTW-MDTSC | MDTW+DBA | Independent DTW |
|---|---:|---:|---:|---:|
| none | 1.00 | 1.00 | 1.00 | ≈0 |
| weak | 1.00 | 1.00 | 1.00 | ≈0 |
| **strong** | **0.15** | **0.61** | **0.66** | ≈0 |

- Independent-channel DTW **destroys** class-discriminative lead/lag at every warp level.
- Strong common warp **breaks Euclidean** (fixed time coordinates).
- Shared-path MDTW **preserves** lead/lag under strong warp; DBA slightly ahead of arithmetic on mean ARI, at higher cost.

---

## 3. Earlier verification (unchanged)

Flattened DTW crosses channel boundaries (11 mismatch cells on the trap). See `results/cross_channel_path_audit.json`.

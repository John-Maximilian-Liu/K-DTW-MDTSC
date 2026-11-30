# Experimental Findings

## Paper framing

**Mechanism question:** when multi-sensor events vary in overall speed but inter-sensor lead/lag carries class information, which temporal alignment preserves that information?

**Engineering question (UEA-6 arithmetic vs DBA):** after choosing shared-path DTW, what ARI cost comes from cheap arithmetic-mean prototypes vs DBA?

---

## 0. Win / tie / loss rule (arithmetic vs DBA table)

Tie if \(|\Delta\mathrm{ARI}| < 0.0005\) (3-decimal display). FingerMovements raw \(\Delta=+0.000444\) → **tie** when displayed as `0.000`.

| Dataset | ΔARI (raw) | 3-dp | Call |
|---|---:|---:|---|
| BasicMotions | +0.0189 | +0.019 | win |
| RacketSports | −0.0827 | −0.083 | loss |
| Epilepsy | −0.1255 | −0.125 | loss |
| UWaveGestureLibrary | +0.0486 | +0.049 | win |
| NATOPS | +0.0055 | +0.006 | win |
| FingerMovements | +0.0004 | 0.000 | **tie** |

**3 wins / 1 tie / 2 losses.** Cross-dataset mean ΔARI = **−0.0223**. Prefer listing per-dataset deltas over win counts.

---

## 1. UEA-6 shared vs independent (k-medoids) — real-data alignment

Same PAM-lite k-medoids, same init medoids, same stop rule; only distance changes.  
Independent aggregation: \(d_{\mathrm{Ind}}=\sum_d\mathrm{DTW}^2(X_{:,d},Y_{:,d})\).  
Source: `results/table_uea6_shared_vs_indep_medoids.csv`.

| Dataset | ARI shared | ARI indep | ΔARI (sh−ind) | precompute sh/ind (s) |
|---|---:|---:|---:|---:|
| BasicMotions | 0.542 | 0.373 | **+0.169** | 0.27 / 0.42 |
| RacketSports | 0.345 | 0.309 | **+0.037** | 0.27 / 0.60 |
| Epilepsy | 0.168 | 0.455 | **−0.287** | 6.8 / 12.3 |
| UWaveGestureLibrary | 0.608 | 0.459 | **+0.149** | 40.1 / 76.6 |
| NATOPS | 0.492 | 0.391 | **+0.101** | 1.7 / 8.0 |
| FingerMovements | 0.000 | −0.001 | **+0.001** | 2.5 / 12.3 |

Cross-dataset mean ΔARI ≈ **+0.028**, median **+0.069** (5 wins / 1 loss under the 0.0005 tie rule; FingerMovements is a near-zero “win”).  
**Disclose Epilepsy:** independent path is substantially better there — shared path is not uniformly superior on real data.

---

## 2. Warp-effect curves (replicate = unit)

### Task A — lead channel defines class

| σ | Euclidean | Shared+arith | Shared+DBA | Independent |
|---:|---:|---:|---:|---:|
| 0.00–0.50 | ~1.00 | ~1.00 | ~1.00 | ~0 |
| 1.00 | lower | high | high | ~0 |
| 1.50 | ~0.15–0.3 | ~0.61–0.72 | ~0.66–0.72 | ~0 |

Shared-path methods **mitigate** Euclidean collapse under strong common warp; independent paths **erase** lead/lag at every σ. See `results/figures/warp_effect_curves.png` and alignment-path figure.

### Task B — lead random; amplitude defines class

Independent DTW reaches **ARI ≈ 1.0** at low/moderate σ (lead is nuisance to remove). Shared-path methods are competitive but not always best. This separates “independent is always bad” from “independent removes the feature that defines the class.”

---

## 3. Arithmetic vs DBA (engineering table; unchanged numbers)

Mean ΔARI ≈ −0.022; DBA costs ~1.2–4.8× runtime. Dataset-dependent (UWave +0.049, Epilepsy −0.125). Compares **centroid update only**, not shared vs independent.

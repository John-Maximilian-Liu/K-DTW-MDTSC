# Experimental Findings (Initial Snapshot)

Generated from the unified results database under `results/`. Times below refer to this agent run (2026-11-30, Asia/Shanghai).

## Audit (priority 0)

- Prior repo `k-means-vs.-NMTF` contains **K-means++ vs sklearn NMF** on tabular CSVs — **no DTW / MTS code**.
- NMTF claim in that repo is implemented as **NMF** (`sklearn.decomposition.NMF`), not a tri-factorization with explicit \(S\).
- Original **K-MDTSC** (Electronics 2021) uses **Euclidean / Frobenius** distance on synchronous \(T\times D\) series with **arithmetic-mean** centroids — not DTW.

## Priority 1 — Implementation verification

### Cross-channel path audit

On the bivariate trap (`make_cross_channel_trap`):

| Distance | Value |
|---|---|
| Euclidean (K-MDTSC) | ≈ 3.26 |
| Flattened DTW | ≈ 0.035 |
| Independent-channel DTW | ≈ 0.035 |
| Shared-path MDTW | ≈ 5.33 |

Flattened DTW reported **`has_cross_channel_violation=true`** with **11 channel-mismatch path cells**.

**Decision:** keep flattened DTW as a **negative-control / reproducibility baseline**; use **shared-path MDTW** (`\|x_t-y_s\|_2^2` local cost) as the channel-boundary-preserving primary method.

### Iteration equivalence (fixed init)

On class-dependent inter-channel delay data, under identical init indices:

- `k_mdtsc`, flattened Euclidean, shared MDTW+arithmetic, shared MDTW+DBA → **ARI = 1.0**
- independent-channel DTW+DBA and flattened DTW+DBA → **ARI = 0.0**

Independent / flattened alignment **destroys** the delay-order signal that shared-path MDTW preserves.

## Priority 4 — Inter-channel dependency stress test (10 seeds)

| Scenario | shared_dba mean ARI | independent_dba mean ARI | flattened_dba mean ARI | k_mdtsc mean ARI |
|---|---|---|---|---|
| Class-dependent delay | **1.00** | **0.00** | **0.00** | **1.00** |
| Class-independent delay (amplitude classes + random delay) | high (≈1.0 on most seeds) | high | high | lower / unstable |

**Interpretation:** when inter-channel order is discriminative, shared-path alignment is necessary; independent/flattened DTW can erase that information. When class identity is carried by amplitude and delay is nuisance, independent alignment is competitive.

## Priority 2 — UEA full-resolution subset (Table 2 pipeline)

Mean ARI snapshot (seed counts differ by dataset in this first pass; see JSONL for exact `n_runs`):

| Dataset | k_mdtsc | shared_dba | independent_dba | shared_arith | k-medoids | k-Shape |
|---|---:|---:|---:|---:|---:|---:|
| BasicMotions | 0.099 | 0.352 | 0.406 | 0.490 | 0.553 | 0.555 |
| RacketSports | 0.086 | **0.602** | 0.452 | 0.450 | 0.314 | 0.422 |
| Epilepsy | 0.038 | 0.198 | 0.347 | 0.047 | 0.174 | **0.490** |
| UWaveGestureLibrary | 0.522 | **0.685** | 0.478 | 0.636 | 0.573 | — |
| NATOPS (24 ch) | 0.303 | **0.535** | 0.517 | 0.515 | 0.513 | — |
| FingerMovements | ≈0.00 | ≈0.00 | ≈0.00 | ≈0.00 | ≈0.00 | — |

Notable patterns:

- **K-MDTSC (Euclidean)** is consistently weaker than DTW methods on five of six datasets.
- **Shared MDTW+DBA** leads on RacketSports, UWaveGestureLibrary, and NATOPS in this snapshot.
- **k-Shape (concat)** remains competitive on BasicMotions / Epilepsy but is not uniformly best.
- **FingerMovements** yields near-chance ARI for all methods here — useful negative result for claims of universal gains.
- Arithmetic-mean centroids under DTW can help or hurt by dataset — report **DBA vs arithmetic** as an ablation.

Machine-readable: `results/table2_fullres_ari_means.csv`, `results/all_runs.csv`.

## What remains for a full paper table

1. Complete **10 seeds × 6 full-resolution datasets × all methods** (protocol).
2. Separate **UEA-30 MUFASA-downsampled** table with its own `dataset_version`.
3. Optional external **MUFASA** binary/baseline once the authors’ release is wired in.
4. Peak-memory via `resource`/`psutil` under fixed thread caps; timeout accounting.

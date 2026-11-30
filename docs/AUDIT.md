# Source-Code Audit: Prior Repository and Method Claims

**Audited repository:** [Ziming-Maximilian-Liu/k-means-vs.-NMTF](https://github.com/Ziming-Maximilian-Liu/k-means-vs.-NMTF)  
**Target research repository:** [John-Maximilian-Liu/K-DTW-MDTSC](https://github.com/John-Maximilian-Liu/K-DTW-MDTSC)  
**Audit date:** 2026-11-30 (Asia/Shanghai)

## 1. What the prior repository actually contains

| Claim / expectation | Audit finding |
|---|---|
| Multivariate DTW formulation | **Not present.** No DTW, warping paths, or time-series distance code. |
| Centroid update under DTW / DBA | **Not present.** |
| NMTF in experiments | **Present as sklearn `NMF`**, used as a clustering proxy (`labels = argmax(W)`), ranks/components swept from 2–10. This is NMF / matrix factorization, not a dedicated Non-negative Matrix *Tri*-Factorization solver with an explicit linking matrix \(S\). |
| K-means++ | **Present** as a custom implementation using Euclidean distance on tabular feature vectors. |
| Datasets | Static tabular: synthetic Gaussian blobs, `penguins.csv`, `Country-data.csv`, `wine-clustering.csv`. |
| Metrics | Inertia / k-means objective \(\Phi_K\), silhouette, NMF reconstruction error. **No ARI/AMI on labeled MTS benchmarks.** |

**Conclusion:** The prior notebook is an empirical comparison of **K-means++ vs NMF-as-clustering on static tables**. It cannot answer questions about multivariate DTW alignment, channel-boundary warping, or UEA MTS clustering. Those contributions must be (and are) implemented in this repository.

## 2. Original K-MDTSC paper (Electronics 2021) — distance & centroids

From Cagliero et al., *K-MDTSC: K-Multi-Dimensional Time-Series Clustering Algorithm*:

- Input assumption: **synchronous** multi-dimensional series of equal length.
- Distance: generalized \(L\)-norm summed over dimensions and time; implementation uses **\(L=2\) (Euclidean / Frobenius)**.
- **Not DTW.** The paper explicitly contrasts with k-Shape’s alignment-based distance.
- Centroid update: standard **arithmetic mean** of assigned series (K-means style).
- Empty-cluster repair: re-seed from farthest member of the largest cluster.
- For k-Shape comparisons, multi-dimensional series are **concatenated into a univariate series**.

Therefore “replacing Euclidean with DTW” is a methodological change relative to K-MDTSC, and the multivariate DTW variant must be specified carefully (shared-path vs independent vs flattened).

## 3. Implications for K-DTW-MDTSC

1. **Flattened DTW** (concatenate channels, then univariate DTW) can allow warping paths to **cross channel boundaries** — a distinct failure mode from shared-path MDTW.
2. **Shared-path MDTW** with local cost \(\|x_t - y_s\|_2^2\) compares \(D\)-vectors at aligned times and preserves inter-channel order.
3. **Arithmetic mean under DTW** does not guarantee decrease of the DTW objective; **DBA** is the alignment-aware update used as the DTW+DBA baseline.
4. NMTF from the prior work is **out of scope** for the MTS DTW study unless reintroduced as a separate tabular/feature baseline; it was **not** part of any DTW experiment.

## 4. Verification status

| Item | Status |
|---|---|
| Formal definitions of three DTW formulations | Implemented in `kdtw_mdtsc/distances/dtw.py` |
| Cross-channel path audit | `experiments/01_implementation_verification.py` |
| Iteration-wise comparison under fixed init | Same script |
| UEA full-resolution subset pipeline | `experiments/03_uea_fullres_subset.py` |
| Inter-channel delay stress test | `experiments/02_interchannel_dependency.py` |
| MUFASA algorithm itself | **Not reimplemented here yet**; reserved as external baseline with citation to SIGMOD 2026 paper / authors’ release. Protocol matches merged train+test clustering evaluation. |

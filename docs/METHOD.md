# Method Formalization

## Research question (paper framing)

**When multi-sensor events vary in overall execution speed, but inter-sensor lead/lag carries class information, which temporal alignment preserves that information?**

Controlled warp×delay experiments address this mechanism question. The UEA-6 arithmetic-vs-DBA table answers a separate engineering question: *after choosing shared-path DTW, what ARI cost (if any) comes from using cheap arithmetic-mean prototypes instead of DBA?*

## Input

Each sample is a multivariate time series \(X \in \mathbb{R}^{T \times D}\), where \(T\) is the number of time steps and \(D\) is the number of channels. A dataset is a collection \(\{X^{(i)}\}_{i=1}^{N}\) with common \(T, D\) after preprocessing (UEA series are already fixed-length within a dataset). Channel weights are **uniform**: every channel enters the local cost with equal weight.

## Distance functions

### K-MDTSC Euclidean (baseline)

\[
d_{\mathrm{Euc}}(X,Y) = \Big(\sum_{t=1}^{T}\sum_{d=1}^{D}|X_{t,d}-Y_{t,d}|^{2}\Big)^{1/2}
= \|X-Y\|_{F}.
\]

### Shared-path multivariate DTW (primary)

Local cost \(c(t,s)=\|X_{t,:}-Y_{s,:}\|_{2}^{2}\).  
DTW finds a warping path \(\pi\) on the \(T\times T\) grid:

\[
d_{\mathrm{MDTW}}(X,Y)=\min_{\pi}\sum_{(t,s)\in\pi} c(t,s).
\]

Optional Sakoe–Chiba window \(w\) restricts \(|t-s|\le w\). Primary / frozen main-table experiments use full DTW (\(w=\infty\)).

### Independent-channel DTW

Each channel is warped separately with the same squared local cost \(c_d(t,s)=(X_{t,d}-Y_{s,d})^2\), then distances are **summed** across channels (equal weights):

\[
d_{\mathrm{Ind}}(X,Y)=\sum_{d=1}^{D}\min_{\pi_d}\sum_{(t,s)\in\pi_d}(X_{t,d}-Y_{s,d})^2.
\]

Cross-channel aggregation is therefore \(\sum_d\), not an average or max. Each \(\pi_d\) is independent, so lead/lag between channels need not be preserved.

### Shared vs independent on real data (k-medoids protocol)

To compare alignment mechanisms without centroid-update confounds, both formulations feed the **same** PAM-lite k-medoids procedure with identical initial medoid indices and stopping rule. Only the pairwise distance matrix changes (`experiments/07_uea6_shared_vs_independent_medoids.py`).

### Flattened DTW (negative control)

Concatenate channel blocks: \(\tilde{x}=[X_{:,1};\,X_{:,2};\,\ldots;\,X_{:,D}]\in\mathbb{R}^{TD}\), likewise \(\tilde{y}\), then

\[
d_{\mathrm{Flat}}(X,Y)=\mathrm{DTW}(\tilde{x},\tilde{y}).
\]

Warping indices live in \(\{0,\ldots,TD-1\}\) and **may cross channel cuts**.

## Centroid updates

| Mode | Definition | Notes |
|---|---|---|
| Arithmetic mean | \(C=\frac{1}{|S|}\sum_{X\in S} X\) (pointwise in \(t,d\)) | Exact for Euclidean K-means; **not** guaranteed to reduce DTW inertia. |
| DBA (shared-path) | Petitjean-style barycenter: align each member to the current prototype with \(d_{\mathrm{MDTW}}\), average values associated to each prototype time index | Alignment-aware update for the DTW objective. |

## K-DTW-MDTSC vs shared MDTW+DBA — where they differ

Both algorithms use the **same** shared-path MDTW distance, the same preprocessing, uniform channel weights, the same warping window, the same empty-cluster repair, and (in the frozen main table) the **same initial sample indices**.

Pseudocode (common skeleton):

```
Input: X[1..N], K, init indices I[1..K]
C_k ← X[I_k]  for k=1..K
repeat
  # ---- Step ASSIGN (identical for both methods) ----
  for i=1..N:
      y_i ← argmin_k  d_MDTW(X_i, C_k)

  repair empty clusters  # identical K-MDTSC rule

  # ---- Step UPDATE (the only algorithmic difference) ----
  for k=1..K:
      S_k ← { X_i : y_i = k }
      if method == K-DTW-MDTSC:
          C_k ← (1/|S_k|) * sum_{X in S_k} X          # arithmetic mean
      if method == shared_MDTW_DBA:
          C_k ← DBA(S_k; init=C_k, n_inner)           # alignment-aware

until centroid shift ≤ tol or max_iter
```

### Unique contribution under shared MDTW

| Step | K-DTW-MDTSC | Shared MDTW+DBA | Same? |
|---|---|---|---|
| Local cost / path | \(c(t,s)=\|x_t-y_s\|_2^2\), one shared path | identical | Yes |
| Assignment | nearest centroid under \(d_{\mathrm{MDTW}}\) | identical | Yes |
| Empty-cluster repair | farthest from largest cluster | identical | Yes |
| **Prototype update** | **pointwise arithmetic mean** | **DBA** | **No — unique difference** |

Therefore the paired main-table comparison / ablation **isolates only the prototype-update step**. There is no separate assignment-rule difference to ablate.

**Interpretation rule:** if K-DTW-MDTSC does not improve dataset-level mean ARI over shared MDTW+DBA under matched seeds, the paper’s contribution should emphasize the **empirical study of multivariate alignment mechanisms** (shared vs independent vs Euclidean under controlled warp/delay), not a novel clustering objective beyond standard DTW+DBA.

## Stopping criteria

Assignment + update iterates until mean absolute centroid change \(\le 10^{-6}\) or `max_iter` is reached. Empty clusters are repaired as in K-MDTSC (farthest member of the largest cluster).

## Algorithms compared

| ID | Distance | Centroid | Role |
|---|---|---|---|
| `k_mdtsc` | Euclidean | Arithmetic | Original K-MDTSC |
| `k_dtw_mdtsc` | Shared MDTW | Arithmetic | **Proposed K-DTW-MDTSC** (direct K-MDTSC generalization) |
| `shared_mdtw_dba` | Shared MDTW | DBA | **Standard DTW+DBA** baseline |
| `k_dtw_independent_dba` | Independent DTW | DBA | Alignment ablation |
| `k_dtw_flattened_dba` | Flattened DTW | DBA | Negative control |
| `dtw_kmedoids_shared` | Shared MDTW | Medoid | Elastic medoid baseline |
| `dtw_kmedoids_independent` | Independent DTW (\(\sum_d\)) | Medoid | Same PAM as shared; alignment-only contrast |
| `kshape_concat` | SBD (tslearn) | Shape extraction on concatenated channels | Original-report baseline |

Aliases retained for older result files: `k_dtw_shared_arithmetic` ≡ `k_dtw_mdtsc`, `k_dtw_shared_dba` ≡ `shared_mdtw_dba`.

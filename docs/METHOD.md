# Method Formalization

## Input

Each sample is a multivariate time series \(X \in \mathbb{R}^{T \times D}\), where \(T\) is the number of time steps and \(D\) is the number of channels. A dataset is a collection \(\{X^{(i)}\}_{i=1}^{N}\) with common \(T, D\) after preprocessing (UEA series are already fixed-length within a dataset).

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

Optional Sakoe–Chiba window \(w\) restricts \(|t-s|\le w\). Primary experiments use full DTW (\(w=\infty\)) unless stated otherwise.

### Independent-channel DTW

\[
d_{\mathrm{Ind}}(X,Y)=\sum_{d=1}^{D}\mathrm{DTW}(X_{:,d}, Y_{:,d}).
\]

Each channel has its own path; inter-channel temporal order need not be preserved.

### Flattened DTW (negative control)

Concatenate channel blocks: \(\tilde{x}=[X_{:,1};\,X_{:,2};\,\ldots;\,X_{:,D}]\in\mathbb{R}^{TD}\), likewise \(\tilde{y}\), then

\[
d_{\mathrm{Flat}}(X,Y)=\mathrm{DTW}(\tilde{x},\tilde{y}).
\]

Warping indices live in \(\{0,\ldots,TD-1\}\) and **may cross channel cuts**.

## Centroid updates

| Mode | Definition | Notes |
|---|---|---|
| Arithmetic mean | \(C=\frac{1}{|S|}\sum_{X\in S} X\) | Exact for Euclidean K-means; **not** guaranteed to reduce DTW inertia. |
| DBA (shared-path) | Petitjean-style barycenter using MDTW paths to associate sample times to centroid times | Used as **DTW+DBA** baseline / proposed shared update. |

## Stopping criteria

Assignment + update iterates until mean absolute centroid change \(\le 10^{-6}\) or `max_iter` is reached. Empty clusters are repaired as in K-MDTSC (farthest member of the largest cluster).

## Algorithms compared

| ID | Distance | Centroid |
|---|---|---|
| `k_mdtsc` | Euclidean | Arithmetic |
| `k_dtw_shared_arithmetic` | Shared MDTW | Arithmetic |
| `k_dtw_shared_dba` | Shared MDTW | DBA |
| `k_dtw_independent_dba` | Independent DTW | DBA (shared-path associations) |
| `k_dtw_flattened_dba` | Flattened DTW | DBA |
| `dtw_kmedoids_shared` | Shared MDTW | Medoid |
| `kshape_concat` | SBD (tslearn k-Shape) | Shape extraction on concatenated channels |

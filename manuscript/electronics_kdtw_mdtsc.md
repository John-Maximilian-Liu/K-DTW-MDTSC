# Shared versus Independent Multivariate DTW Alignment for Multi-Sensor Clustering

**Target venue:** *Electronics* (MDPI).  
**Protocol:** `uea30_electronics_v1` (frozen before scoring the additional-24 datasets).  
**Status:** English manuscript freeze for author review prior to submission.  
**Declarations requiring the authors (not invented here):** funding; institutional review / ethics; authorship contributions (CRediT); conflicts of interest; final data-availability wording beyond checksums and fetch scripts.

## Abstract

Multi-sensor recordings often share a global execution tempo while inter-sensor lead/lag still carries class information. Under a matched medoid solver and a frozen protocol on identical common-input tensors, we quantify how a shared multivariate dynamic time warping (DTW) path changes clustering agreement relative to independently warped channels, using adjusted Rand index (ARI) as the primary metric. On 24 additional UEA datasets evaluated under a frozen protocol, shared-path DTW medoids achieved a mean paired ARI gain of 0.0175 over independent-channel DTW medoids (dataset-level bootstrap 95% CI, 0.0003 to 0.0352), with 12 wins, 5 ties, and 7 losses. Across all 30 datasets, official MUFASA achieved a higher mean ARI than either medoid variant, by 0.0232 and 0.0430, respectively. The equal-dataset-weighted all-30 shared-minus-independent mean equals 0.0197 and matches mean(MUFASA−independent) − mean(MUFASA−shared) to machine precision; the common-input UEA-6 mean is 0.0285. Synthetic tasks confirm that shared alignment helps when lead/lag defines class and not when delay is a nuisance. We keep original-resolution UEA-6 tables separate from the common-input benchmark.

**Keywords:** multivariate time series; dynamic time warping; clustering; multi-sensor alignment; MUFASA; UEA archive

## 1. Introduction

Wearable and industrial sensing yield multivariate series in which channels are physically coupled. Global tempo changes are common, yet relative timing across sensors can encode the event class. Alignment choices therefore matter for unsupervised grouping when \(K\) is known from an external reference labeling used only for evaluation.

This paper separates two questions:

1. **Alignment constraint (primary):** under the same PAM-lite k-medoids procedure and matched initial medoids, how much does a shared warping path change external agreement relative to summing per-channel DTW costs?
2. **Prototype update (secondary engineering):** after fixing shared-path assignment, what ARI and runtime change arises from arithmetic-mean prototypes versus DTW barycenter averaging (DBA)?

We report evidence about alignment constraints and prototype trade-offs. Near-zero or negative mean effects remain scientifically informative and are not suppressed.

## 2. Related Work

Dependent (shared-path) and independent multivariate DTW are established formulations; this study does not claim novelty of the distance definitions themselves. K-MDTSC provides a lock-step Euclidean baseline. DBA supplies an alignment-aware barycenter. MUFASA (Li and Paparrizos, 2026; DOI 10.1145/3802090) releases a multivariate clustering evaluation protocol and archive that we adopt as the common-input benchmark and as the official comparator implementation (pinned upstream commit recorded in `third_party/MUFASA_PIN.txt`).

## 3. Materials and Methods

### 3.1 Distance Formulations

For \(X,Y\in\mathbb{R}^{T\times D}\) with uniform channel weights and squared local costs:

- **Shared-path MDTW:** \(d_{\mathrm{sh}}(X,Y)=\min_{\pi}\sum_{(t,s)\in\pi}\|X_t-Y_s\|_2^2\).
- **Independent-channel DTW:** \(d_{\mathrm{ind}}(X,Y)=\sum_{d=1}^{D}\min_{\pi_d}\sum_{(t,s)\in\pi_d}(X_{t,d}-Y_{s,d})^2\).

Full DTW (no Sakoe–Chiba window) is used. Accumulated squared costs are passed to the medoid solver **without** an outer square root. Under matching unrooted conventions, \(d_{\mathrm{ind}}\le d_{\mathrm{sh}}\). Flattened DTW is a negative control only and is not in the primary comparison.

### 3.2 Algorithms and Matching

- **Primary pair:** PAM-lite k-medoids on precomputed symmetric matrices; matched `init_indices`; `max_iter=30`; seeds \(0,\ldots,9\).
- **MUFASA:** official clustering implementation at the pinned commit; `np.random.seed(seed)` before each call; native initialization disclosed.
- **Secondary:** shared MDTW + arithmetic mean; shared MDTW + DBA; flattened Euclidean K-means (channel–time concatenation axes).

Matrices are computed once per dataset/metric, checkpointed, and reused across seeds.

### 3.3 Metrics and Inference

ARI is primary. Dataset-level means average ARI over ten seeds. Primary inclusion requires both medoid methods to complete all ten seeds. Dataset-level paired bootstrap (10,000 resamples, seed 20261130) summarizes the mean ΔARI. Ties use \(|\Delta|<0.0005\).

### 3.4 Data Tracks (Do Not Mix)

| Track | Label used in tables | Archive |
|-------|----------------------|---------|
| Common-input UEA-30 (primary) | **common-input** | MUFASA author-released downsampled clustering H5 (already z-normalized; train/test merged) |
| Common-input exploratory six | **common-input UEA-6** | Same H5 files for the six exploratory names |
| Historical exploratory six | **original-resolution UEA-6** | Full-resolution merged train/test via the project UEA loader |

Canonical exploratory six: BasicMotions, RacketSports, Epilepsy, UWaveGestureLibrary, NATOPS, FingerMovements. Additional 24: the complementary UEA-30 names. Provenance and checksums: `docs/DATA_PROVENANCE_UEA30.md`.

## 4. Experiments

1. Semantic verification and channel-boundary trap regressions.
2. Synthetic Task A (lead defines class) and Task B (lead nuisance, amplitude class); 30 generated datasets per warp condition; optimization seeds distinct from generation seeds.
3. UEA-30 common-input benchmark for all methods above.
4. Preservation of original-resolution UEA-6 tables as a separate historical track.

## 5. Results

All reported estimates are recomputed from saved partitions. Label–ARI spot checks matched. Every planned primary and secondary cell completed (1800/1800).

### 5.1 Primary Estimand (Additional-24, Common-Input)

- Denominator: **24/24**.
- Mean ΔARI (shared − independent): **0.017543**.
- Bootstrap 95% CI: **[0.000279, 0.035211]**.
- Median / range: 0.006053 / [−0.088017, 0.110091].
- Wins / ties / losses: **12 / 5 / 7**.

### 5.2 Numerical Consistency Across Contrasts

On the same 30 datasets, equal weights, and seed-averaged ARIs,

\[
\overline{\mathrm{ARI}}_{\mathrm{sh}}-\overline{\mathrm{ARI}}_{\mathrm{ind}}
=
\bigl(\overline{\mathrm{ARI}}_{\mathrm{MUFASA}}-\overline{\mathrm{ARI}}_{\mathrm{ind}}\bigr)
-
\bigl(\overline{\mathrm{ARI}}_{\mathrm{MUFASA}}-\overline{\mathrm{ARI}}_{\mathrm{sh}}\bigr).
\]

Unrounded verification (`experiments/12_verify_delta_identity.py`):

| Quantity | Value |
|----------|-------|
| mean(MUFASA − shared) | 0.0232194017512637 |
| mean(MUFASA − independent) | 0.0429609031521519 |
| Implied shared − independent | 0.0197415014008882 |
| Direct all-30 shared − independent | 0.0197415014008882 |
| Absolute gap | \(<10^{-15}\) (machine precision) |
| Display check \(0.0430-0.0232\) | \(+0.0198\) (rounded) |

Partition weights also hold exactly:

\[
\overline{\Delta}_{30}=\tfrac{24}{30}\overline{\Delta}_{24}+\tfrac{6}{30}\overline{\Delta}_{\text{common-input UEA-6}}.
\]

With \(\overline{\Delta}_{24}=0.0175431635684006\) this recovers \(\overline{\Delta}_{\text{common-input UEA-6}}=0.0285348527308384\) (about \(+0.029\) when stated to three decimals).

### 5.3 Common-Input UEA-6 versus Original-Resolution UEA-6

These are **different data versions**. Do not mix rows across columns.

**Table. Paired ΔARI (shared − independent) on the exploratory six**

| Dataset | original-resolution UEA-6 | common-input UEA-6 |
|---------|---------------------------:|--------------------:|
| BasicMotions | 0.169052 | 0.169052 |
| RacketSports | 0.036655 | 0.036655 |
| Epilepsy | −0.287298 | −0.287298 |
| UWaveGestureLibrary | 0.149038 | 0.149038 |
| NATOPS | 0.101132 | 0.105690 |
| FingerMovements | 0.000946 | −0.001928 |
| **Equal-weight mean** | **0.028254** | **0.028535** |

Epilepsy remains a large negative ΔARI on both versions. FingerMovements is near zero but flips sign on the common-input archive. Full CSV: `results/uea30_common/table_common_input_uea6_vs_original_resolution_uea6.csv`.

**Common-input UEA-6** (descriptive only): mean ΔARI 0.028535; bootstrap CI [−0.109686, 0.129754]; WTL 4/0/2.  
**All-30 common-input** (descriptive): mean ΔARI 0.019742; CI [−0.010487, 0.046345]; WTL 16/5/9.

### 5.4 MUFASA Contrasts (Common-Input UEA-30)

Coverage **30/30** for both contrasts.

- Mean MUFASA − shared: **0.0232** (CI [−0.0061, 0.0526]); WTL 21/2/7.
- Mean MUFASA − independent: **0.0430** (CI [0.0079, 0.0794]); WTL 19/1/10.

### 5.5 Prototype Ablation (Common-Input)

Coverage **30/30**. Arithmetic − DBA mean ΔARI **−0.0049** (CI [−0.0208, 0.0097]); WTL 16/3/11.  
Original-resolution arithmetic−DBA remains a **separate** historical table (`results/table_uea6_paired_main.csv`; mean ≈ −0.022; WTL 3/1/2).

### 5.6 Synthetic Tasks

Task A (lead defines class): shared−independent ΔARI stays large and positive across the warp grid. Task B (amplitude class; delay nuisance): mean ΔARI near zero to negative. Figures under `results/synthetic_v2/figures/`.

## 6. Discussion

The additional-24 interval lies just above zero: shared-path medoids show a small average paired gain over independent-channel medoids under the frozen solver, without implying uniform superiority. The MUFASA contrasts use the same thirty common-input datasets; their difference recovers the all-30 shared−independent mean, which readers can use as an arithmetic check. Mechanistic claims for individual observational datasets (including Epilepsy) are not inferred from ARI alone; synthetic Task A/B isolates when lead/lag is informative. Runtime comparisons are local and hardware-dependent.

## 7. Limitations

Known-\(K\); archive labels as external reference only; transductive merge; resolution differences between original-resolution UEA-6 and common-input UEA-6/30; dataset heterogeneity; MUFASA randomness via seeded upstream NumPy draws.

## 8. Conclusions

Under a frozen common-input protocol, shared-path DTW medoids yield a small positive mean paired ARI gain over independent-channel DTW medoids on 24 held-out UEA datasets, while official MUFASA achieves higher mean ARI than either medoid variant on all 30. Original-resolution UEA-6 and common-input UEA-6 tables are labeled separately and must not be pooled.

## Author Declarations (to be completed by the authors)

- Funding  
- Institutional Review Board Statement  
- Informed Consent Statement  
- Data Availability Statement (beyond checksummed fetch scripts)  
- Conflicts of Interest  
- Author Contributions (CRediT)

## References

1. Cagliero, L.; et al. K-MDTSC. *Electronics* **2021**.
2. Petitjean, F.; Ketterlin, A.; Gançarski, P. A global averaging method for dynamic time warping. *Pattern Recognit.* **2011**.
3. Bagnall, A.; et al. The UEA multivariate time series classification archive.
4. Li, J.; Paparrizos, J. MUFASA. *Proc. ACM Manag. Data* **2026**, DOI: 10.1145/3802090.

## Supplementary Materials

Per-dataset tables and figures: `results/uea30_common/`, `results/synthetic_v2/`, original-resolution `results/table_uea6_*`. Identity verification: `results/uea30_common/numerical_identity_verification.json`. Reproduction: `manuscript/REPRODUCIBILITY.md`.

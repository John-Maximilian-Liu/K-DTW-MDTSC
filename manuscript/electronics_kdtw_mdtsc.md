# Shared versus Independent Multivariate DTW Alignment for Multi-Sensor Clustering

**Status:** Draft for *Electronics* (MDPI). Not submitted.  
**Protocol:** `uea30_electronics_v1` (frozen before scoring the additional-24 datasets).  
**Declarations requiring authors:** funding, institutional review, authorship contributions, conflicts of interest, data-availability wording beyond checksums.

## Abstract

Multi-sensor time series often vary in overall execution speed while inter-sensor lead/lag remains informative for class membership. We ask, under a matched medoid solver, how much a **shared** multivariate dynamic time warping (DTW) path changes clustering agreement relative to **independently** warped channels. The primary estimand is the equal-dataset-weighted mean of dataset-level ARI(shared) − ARI(independent) on the **additional 24** UEA multivariate datasets in the author-released MUFASA downsampled clustering archive, with identical inputs for every method. We report the six exploratory datasets and all thirty descriptively as separate groups, keep the historical original-resolution UEA-6 tables separate, and compare both medoid methods to official MUFASA as a secondary contrast. A further engineering question concerns arithmetic-mean versus DTW barycenter (DBA) prototypes after fixing shared-path assignment. Synthetic Task A/B experiments isolate when lead/lag is class-defining versus a nuisance. On the additional-24 datasets the mean ΔARI(shared−independent) is **+0.0175** (bootstrap 95% CI [0.0003, 0.0352]; denominator 24/24; wins/ties/losses 12/5/7). Official MUFASA tends to exceed both medoid methods where coverage is complete. Synthetic Task A (lead defines class) favors shared alignment; Task B (amplitude class, delay nuisance) does not.

**Keywords:** multivariate time series; dynamic time warping; clustering; multi-sensor alignment; MUFASA; UEA archive

## 1. Introduction

Wearable and industrial sensing yield multivariate series in which channels are physically coupled. Global tempo changes (stretch) are common, yet relative timing across sensors can encode the event class. Alignment choices therefore matter for unsupervised grouping when \(K\) is known from an external reference labeling used only for evaluation.

This paper separates two questions:

1. **Alignment constraint:** under the same PAM-lite k-medoids procedure and matched initial medoids, does a single shared warping path retain more external agreement than summing per-channel DTW costs?
2. **Prototype update (engineering):** after choosing shared-path DTW assignment, what quality and runtime change arises from arithmetic-mean prototypes versus DBA?

We position the work as **evidence about alignment constraints and prototype trade-offs**, not as a claim of universal superiority. Negative or near-zero primary effects remain scientifically informative.

**Primary measurement (additional-24, common-input):** equal-dataset-weighted mean ΔARI(shared−independent) = **0.0175** with bootstrap 95% CI **[0.0003, 0.0352]** (denominator 24/24; WTL 12/5/7 at \(|\Delta|<0.0005\)).

## 2. Related Work

Dependent (shared-path) and independent multivariate DTW appear throughout classification and clustering literature; we verify sources in the compiled reference list rather than asserting novelty of the distance definitions themselves. K-MDTSC Euclidean clustering provides a lock-step baseline. DBA supplies an alignment-aware barycenter. MUFASA (Li & Paparrizos, SIGMOD 2026; DOI 10.1145/3802090) releases a multivariate clustering evaluation protocol and archive that we adopt as the common-input benchmark and official comparator implementation (pinned commit in `third_party/MUFASA_PIN.txt`).

## 3. Methods

### 3.1 Distances

For \(X,Y\in\mathbb{R}^{T\times D}\) with uniform channel weights and squared local costs:

- **Shared-path MDTW:** \(d_{\mathrm{sh}}(X,Y)=\min_{\pi}\sum_{(t,s)\in\pi}\|X_t-Y_s\|_2^2\).
- **Independent-channel DTW:** \(d_{\mathrm{ind}}(X,Y)=\sum_{d=1}^{D}\min_{\pi_d}\sum_{(t,s)\in\pi_d}(X_{t,d}-Y_{s,d})^2\).

Full DTW (no Sakoe–Chiba window) is used. Accumulated **squared** costs are passed to the medoid solver **without** an outer square root (protocol: `outer_sqrt_to_medoid_solver: false`). Under matching unrooted conventions, \(d_{\mathrm{ind}}\le d_{\mathrm{sh}}\). Flattened DTW is retained only as a negative control and is **not** in the primary comparison; flattening for Euclidean K-means does not authorize flattened DTW as a primary method.

### 3.2 Algorithms

- **Primary pair:** PAM-lite k-medoids on precomputed symmetric distance matrices; matched `init_indices` across formulations; `max_iter=30`; seeds \(0\ldots9\).
- **MUFASA:** official `Clustering/MUFASA` at the pinned commit; `np.random.seed(seed)` before each call; native initialization; randomness disclosed.
- **Secondary:** shared MDTW + arithmetic mean (K-DTW-MDTSC); shared MDTW + DBA; flattened Euclidean K-means (axes = channel-time concatenation).

Exact symmetric matrices are computed once per dataset/metric, checkpointed atomically, and reused across seeds. Shared cache cost is attributed as precompute time plus amortized share across seeds.

### 3.3 Metrics and inference

ARI is primary; AMI and runtime are secondary. Dataset-level means average ARI over the ten seeds. The primary inclusion rule requires both medoid methods to complete all ten seeds. Dataset-level paired bootstrap (10,000 resamples, seed 20261130) summarizes the mean ΔARI; ties use \(|\Delta|<0.0005\). Initialization spread is descriptive only.

## 4. Data Provenance

See `docs/DATA_PROVENANCE_UEA30.md`. The common-input track uses the author-released downsampled clustering H5 archive (already z-normalized; train/test merged). The exploratory original-resolution UEA-6 track remains a separate table. Checksums and fetch scripts are provided; archives are not redistributed here.

**Exploratory six (canonical):** BasicMotions, RacketSports, Epilepsy, UWaveGestureLibrary, NATOPS, FingerMovements.  
**Additional 24:** the complementary UEA-30 names.

## 5. Experiments

1. Semantic verification and channel-boundary trap regressions (`tests/`).
2. Synthetic Task A (lead defines class) and Task B (lead nuisance, amplitude class) on a frozen warp grid with 30 generated datasets per condition (`experiments/08b_warp_effect_curves_v2.py`); optimization seeds distinct from generation seeds.
3. UEA-30 common-input benchmark (`experiments/09_uea30_common_input_benchmark.py`).
4. Historical original-resolution UEA-6 arith↔DBA and shared↔indep medoid tables (preserved).

## 6. Results

Numbers below are recomputed from saved partitions (`experiments/10_analyze_uea30_common.py`). Label-ARI spot checks: 5/5 matched.

### 6.1 Primary estimand (additional-24)

- **Denominator:** 24/24 (both medoid methods completed all 10 seeds on every additional dataset).
- **Mean ΔARI (shared − independent):** 0.017543
- **Bootstrap 95% CI** (10,000 resamples, seed 20261130): [0.000279, 0.035211]
- **Median / range:** 0.006053 / [−0.088017, 0.110091]
- **Wins / ties / losses** (\(|\Delta|<0.0005\)): 12 / 5 / 7

### 6.2 Exploratory-6 and all-30 (descriptive)

- Common-input exploratory-6 mean ΔARI: 0.028535 (CI [−0.109686, 0.129754]); WTL 4/0/2.
- **Epilepsy** remains a large negative ΔARI (−0.287) on both original-resolution and common-input versions.
- **FingerMovements** is near zero but flips sign on the common-input archive (−0.0019 vs +0.0009 original-res); see `table_exploratory_version_comparison.csv`.
- All-30 mean ΔARI: 0.019742 (CI [−0.010487, 0.046345]); WTL 16/5/9.

### 6.3 MUFASA contrasts

- Paired coverage: **30/30** for both MUFASA−shared and MUFASA−independent (official adapter; all seeds OK).
- Mean MUFASA − shared ΔARI: **0.0232** (CI [−0.0061, 0.0526]); WTL 21/2/7.
- Mean MUFASA − independent ΔARI: **0.0430** (CI [0.0079, 0.0794]); WTL 19/1/10.

### 6.4 Prototype ablation and Euclidean reference

- Common-input secondary coverage: **30/30** for Euclidean, shared+arith, and shared+DBA (no timeouts).
- Arithmetic − DBA mean ΔARI: **−0.0049** (CI [−0.0208, 0.0097]; denominator 30/30); WTL 16/3/11.
- Quality–runtime figure: `results/uea30_common/figures/fig_quality_runtime_uea30.pdf`.
- Original-resolution arith−DBA table remains separate (`results/table_uea6_paired_main.csv`; mean ≈ −0.022, WTL 3/1/2).

### 6.5 Synthetic tasks

- Task A (lead defines class): mean ΔARI(shared−indep medoids) stays large and positive across the warp grid (≈0.76–0.98 over 30 generated datasets).
- Task B (amplitude class): mean ΔARI near zero to negative (shared does not help when delay is nuisance).
- Figures: `results/synthetic_v2/figures/fig_warp_effect_v2.pdf`; path example under fixed rule in `alignment_path_example_v2.json`.

## 7. Discussion

Interpret intervals as variation across benchmark datasets under resampling. Do not attribute a single observational dataset’s ARI to a mechanism without design evidence; synthetic tasks supply that mechanism. Hardware-dependent runtime claims are limited to comparable local runs. Near-zero or negative mean ΔARI on the additional-24 is an admissible scientific outcome.

## 8. Limitations

Known-\(K\) assumption; archive labels as external reference only; transductive merge; resolution changes between original-res exploratory tables and the common-input archive; dataset heterogeneity; computational coverage gaps marked explicitly; MUFASA randomness tied to NumPy seeding of upstream `randint`/`choice`.

## 9. Conclusions

We report matched-solver evidence on shared versus independent multivariate DTW for multi-sensor clustering under a frozen Electronics protocol, with official MUFASA as an external comparator and a secondary prototype-update ablation.

## References

1. Cagliero et al., K-MDTSC, *Electronics*, 2021.
2. Petitjean et al., DBA.
3. Bagnall et al., UEA multivariate archive.
4. Li & Paparrizos, MUFASA, *Proc. ACM Manag. Data* (SIGMOD), 2026. DOI: 10.1145/3802090.
5. Additional verified references to be completed in the compiled PDF bibliography.

## Supplementary Note

Tables S1–S4 and figure sources: `results/uea30_common/`, `results/synthetic_v2/`, historical `results/table_uea6_*`. Reproduction commands: `manuscript/REPRODUCIBILITY.md`.

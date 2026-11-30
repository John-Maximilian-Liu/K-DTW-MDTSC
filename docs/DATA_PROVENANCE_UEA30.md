# Data provenance — UEA-30 common-input archive

**Protocol:** `uea30_electronics_v1`  
**Freeze file:** `protocols/uea30_electronics_v1.yaml`  
**Freeze stamp:** `protocols/uea30_electronics_v1.FREEZE.txt`

## Sources

| Item | Value |
|------|-------|
| MUFASA paper | https://doi.org/10.1145/3802090 |
| MUFASA code | https://github.com/thedatumorg/MUFASA @ `9c05d415efee81fca1a87c1e91623db613ea2ecc` |
| Clustering archive (author-released) | Google Drive file id `1SFdxUlX1RB6DGe9anC9S5sI-eU2z2ows` (multivariate **clustering**, not distance-eval) |
| Local zip | `data/mufasa/uea_downsampled_clustering.zip` |
| Zip SHA-256 | `ecd9426b37edf15bfed24a573a6697d14e53c05a756aadce57e198d5f1386848` |
| Extracted root | `data/mufasa/downsampled_clustering/z_norm_mul_data_concat_downsampled_V2/` |
| Inventory | `data/mufasa/inventory_downsampled.json` |

## Layout and preprocessing

- Each dataset directory contains `{Name}_DATA.h5` and `{Name}_LABEL.h5`.
- Array key: `data`.
- Verified layout: `X` shaped `(N, T, D)` (samples × time × channels).
- Archive mean≈0, std≈1 → **already z-normalized**; protocol sets `additional_znormalize: false`.
- Train/test already concatenated in the author H5 files (transductive clustering protocol).
- Observation IDs = row index in the archive order (preserved).
- Labels used only for external ARI/AMI and the scalar `K = n_unique_labels`.

## Partition

- **Exploratory six:** BasicMotions, RacketSports, Epilepsy, UWaveGestureLibrary, NATOPS, FingerMovements.
- **Additional 24:** the remaining UEA-30 names in `UEA30` (`kdtw_mdtsc/data/mufasa_archive.py`).
- Historical **original-resolution** UEA-6 tables remain under `results/table_uea6_*` and must not be mixed with downsampled common-input scores.

## Provenance check (original-resolution exploratory track)

Reported shared−independent medoid ΔARI (original resolution, experiment 07):

| Dataset | Approx. reported | Recorded in `table_uea6_shared_vs_indep_medoids_report.json` |
|---------|------------------|---------------------------------------------------------------|
| BasicMotions | +0.169 | +0.16905 |
| RacketSports | +0.037 | +0.03666 |
| Epilepsy | −0.287 | −0.28730 |
| UWaveGestureLibrary | +0.149 | +0.14904 |
| NATOPS | +0.101 | +0.10113 |
| FingerMovements | +0.001 | +0.00095 (win at `|Δ|<0.0005` tie rule → WTL 5/0/1) |

Arithmetic−DBA (experiment 05): mean ≈ −0.022, WTL 3/1/2 at tie eps 0.0005.

Common-input (downsampled) exploratory scores are a **separate table**; resolution and some channel counts differ (e.g. FingerMovements D=15 in the MUFASA archive).

## Redistribution

Author archive files are **not redistributed** in the manuscript package. Fetch scripts and checksums are preserved for local reconstruction.

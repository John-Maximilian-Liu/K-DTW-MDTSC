# K-DTW-MDTSC

Research codebase for **multivariate time-series clustering** with explicit DTW formulations, centroid updates, and UEA benchmarks.

This repository continues from the prior static clustering study
([k-means-vs.-NMTF](https://github.com/Ziming-Maximilian-Liu/k-means-vs.-NMTF)),
which compared K-means++ and NMF on tabular data and **did not implement DTW**.
See [`docs/AUDIT.md`](docs/AUDIT.md).

## Research question

Under what conditions does multivariate temporal alignment improve clustering, and when does excessive alignment destroy class-discriminative **inter-channel** timing?

## What is implemented

- **K-MDTSC** Euclidean baseline (Electronics 2021)
- **Shared-path MDTW**, **independent-channel DTW**, **flattened DTW** (negative control)
- Centroid updates: **arithmetic mean** vs **DBA**
- **DTW k-medoids** and **k-Shape** (channel-concatenation protocol)
- Priority experiments: path audit, inter-channel delay stress tests, UEA full-resolution subset pipeline
- Unified JSONL results database → auto-generated tables/figures

Formal definitions: [`docs/METHOD.md`](docs/METHOD.md)  
Protocol: [`docs/PROTOCOL.md`](docs/PROTOCOL.md)

## Quick start

```bash
pip install -e ".[dev]"
pytest
python experiments/01_implementation_verification.py
python experiments/02_interchannel_dependency.py
python experiments/03_uea_fullres_subset.py --datasets BasicMotions --seeds 3
python experiments/04_generate_tables.py
python experiments/05_uea6_paired_main_table.py   # frozen 6-dataset paired table
python experiments/06_warp_delay_factorial.py     # common warp × channel delay
```

Full-resolution six-dataset subset:

```bash
python experiments/03_uea_fullres_subset.py --all-subset --seeds 10
```

## Layout

```
kdtw_mdtsc/          # library (distances, centroids, algorithms, data, metrics)
experiments/         # runnable experiment scripts
docs/                # audit, method, protocol
results/             # JSONL runs, CSV tables, figures (generated)
tests/
```

## Citation notes

- K-MDTSC: Cagliero et al., Electronics 2021.
- UEA MTS archive: Bagnall et al.
- MUFASA evaluation protocol (merged train/test, downsampled archive): Li & Paparrizos, SIGMOD 2026.
- DBA: Petitjean et al.

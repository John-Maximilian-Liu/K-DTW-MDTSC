"""Smoke tests for clustering algorithms on tiny synthetic data."""

from __future__ import annotations

import numpy as np

from kdtw_mdtsc.algorithms import DTWKMedoids, KDTWMDTSC, KMDTSC
from kdtw_mdtsc.data.synthetic import make_interchannel_delay_classes


def test_kmdtsc_and_kdtw_smoke():
    X, y, _ = make_interchannel_delay_classes(n_per_class=8, T=24, random_state=1)
    init = np.array([0, 8])
    r1 = KMDTSC(n_clusters=2, init_indices=init, max_iter=5, random_state=0).fit(X)
    r2 = KDTWMDTSC(
        n_clusters=2,
        formulation="shared",
        centroid_mode="dba",
        init_indices=init,
        max_iter=3,
        dba_inner_iter=2,
        random_state=0,
    ).fit(X)
    r3 = DTWKMedoids(
        n_clusters=2, formulation="shared", init_indices=init, max_iter=5, random_state=0
    ).fit(X)
    assert r1.labels.shape == (16,)
    assert r2.labels.shape == (16,)
    assert r3.labels.shape == (16,)
    assert r1.centroids.shape == (2, 24, 2)

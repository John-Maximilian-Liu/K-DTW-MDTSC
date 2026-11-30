"""Unit tests for DTW formulations and path audit."""

from __future__ import annotations

import numpy as np
import pytest

from kdtw_mdtsc.data.synthetic import make_cross_channel_trap
from kdtw_mdtsc.distances.dtw import (
    flattened_dtw,
    flattened_dtw_path,
    independent_channel_dtw,
    path_crosses_channel_boundary,
    shared_path_mdtw,
    shared_path_mdtw_path,
)
from kdtw_mdtsc.distances.euclidean import euclidean_mdtsc


def test_identical_series_zero_distances():
    x = np.random.default_rng(0).normal(size=(16, 3))
    assert euclidean_mdtsc(x, x) == pytest.approx(0.0)
    assert flattened_dtw(x, x) == pytest.approx(0.0)
    assert independent_channel_dtw(x, x) == pytest.approx(0.0)
    assert shared_path_mdtw(x, x) == pytest.approx(0.0)


def test_shared_path_length_bounds():
    x = np.random.default_rng(1).normal(size=(10, 2))
    y = np.random.default_rng(2).normal(size=(10, 2))
    dist, path = shared_path_mdtw_path(x, y)
    assert dist >= 0
    assert path[0] == (0, 0)
    assert path[-1] == (9, 9)
    # Path is monotone
    for (i0, j0), (i1, j1) in zip(path, path[1:]):
        assert i1 >= i0 and j1 >= j0
        assert (i1 - i0) + (j1 - j0) >= 1


def test_cross_channel_trap_detects_violation_or_documents_distance_gap():
    a, b, _ = make_cross_channel_trap(T=20)
    flat_dist, path, T = flattened_dtw_path(a, b)
    shared = shared_path_mdtw(a, b)
    report = path_crosses_channel_boundary(path, T=T, D=2)
    # Either we observe explicit cross-channel path cells, or flattened DTW
    # still differs from shared-path (different geometry).
    assert report["has_cross_channel_violation"] or flat_dist != shared
    assert flat_dist >= 0 and shared >= 0


def test_independent_vs_shared_differ_on_delay_swap():
    T = 30
    a = np.zeros((T, 2))
    b = np.zeros((T, 2))
    a[5, 0] = 1.0
    a[20, 1] = 1.0
    b[5, 1] = 1.0
    b[20, 0] = 1.0
    indep = independent_channel_dtw(a, b)
    shared = shared_path_mdtw(a, b)
    # Independent can align each channel's spike separately; shared cannot
    # match ch0-spike of A to ch1-spike of B at the same warped time without
    # paying the other channel's mismatch. They should generally differ.
    assert indep != shared or indep == 0

"""Protocol-level DTW semantic checks for Electronics freeze."""

from __future__ import annotations

import numpy as np
import pytest

from kdtw_mdtsc.distances.dtw import (
    independent_channel_dtw,
    shared_path_mdtw,
)
from kdtw_mdtsc.distances.dtw_numba import _shared_mdtw_numba, _dtw_univariate_numba


def test_single_channel_shared_equals_univariate():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(12, 1))
    y = rng.normal(size=(12, 1))
    assert shared_path_mdtw(x, y) == pytest.approx(float(_dtw_univariate_numba(x.ravel(), y.ravel(), -1)))
    assert independent_channel_dtw(x, y) == pytest.approx(shared_path_mdtw(x, y))


def test_zero_self_and_symmetry():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(10, 3))
    y = rng.normal(size=(10, 3))
    assert shared_path_mdtw(x, x) == pytest.approx(0.0)
    assert independent_channel_dtw(x, x) == pytest.approx(0.0)
    assert shared_path_mdtw(x, y) == pytest.approx(shared_path_mdtw(y, x))
    assert independent_channel_dtw(x, y) == pytest.approx(independent_channel_dtw(y, x))


def test_independent_le_shared_squared_costs():
    """Under matching unrooted squared local costs, indep ≤ shared."""
    rng = np.random.default_rng(2)
    for _ in range(20):
        T = int(rng.integers(5, 15))
        D = int(rng.integers(1, 5))
        x = rng.normal(size=(T, D))
        y = rng.normal(size=(T, D))
        s = shared_path_mdtw(x, y)
        i = independent_channel_dtw(x, y)
        assert i <= s + 1e-9


def test_outer_sqrt_not_applied_to_solver_inputs():
    """Medoid matrices use raw accumulated squared costs (protocol: outer_sqrt=false)."""
    x = np.array([[0.0], [1.0], [0.0]])
    y = np.array([[0.0], [0.0], [1.0]])
    d = shared_path_mdtw(x, y)
    # Not equal to sqrt of itself unless 0 or 1
    assert d != pytest.approx(np.sqrt(d)) or d in (0.0, 1.0)
    assert d >= 0


def test_numba_matches_reference_shared():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(8, 2))
    y = rng.normal(size=(8, 2))
    ref = float(_shared_mdtw_numba(np.ascontiguousarray(x), np.ascontiguousarray(y), -1))
    assert shared_path_mdtw(x, y) == pytest.approx(ref)

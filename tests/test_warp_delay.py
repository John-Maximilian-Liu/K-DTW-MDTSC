"""Tests for common-warp × channel-delay synthetic design."""

from __future__ import annotations

import numpy as np

from kdtw_mdtsc.data.synthetic import (
    _monotonic_time_warp,
    apply_common_warp,
    make_warp_delay_factorial,
)


def test_monotonic_warp_endpoints_and_order():
    rng = np.random.default_rng(0)
    for strength in (0.0, 0.25, 0.75):
        w = _monotonic_time_warp(32, rng, strength)
        assert w[0] == 0.0
        assert abs(w[-1] - 31.0) < 1e-9
        assert np.all(np.diff(w) >= -1e-12)


def test_common_warp_applies_same_grid_to_all_channels():
    rng = np.random.default_rng(1)
    series = np.stack(
        [np.sin(np.linspace(0, 6, 40)), np.cos(np.linspace(0, 6, 40))], axis=1
    )
    warp = _monotonic_time_warp(40, rng, 0.5)
    out = apply_common_warp(series, warp)
    assert out.shape == series.shape


def test_warp_delay_factorial_shapes_and_labels():
    X, y, meta = make_warp_delay_factorial(
        n_per_class=10, T=32, warp_level="strong", random_state=3
    )
    assert X.shape == (20, 32, 2)
    assert set(y.tolist()) == {0, 1}
    assert meta["warp_level"] == "strong"
    assert meta["class_dependent_delay"] is True

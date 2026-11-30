"""Controlled synthetic multivariate series for verification and stress tests."""

from __future__ import annotations

import numpy as np


def _gaussian_bump(T: int, center: float, width: float, amp: float = 1.0) -> np.ndarray:
    t = np.arange(T, dtype=float)
    return amp * np.exp(-0.5 * ((t - center) / width) ** 2)


def make_cross_channel_trap(
    T: int = 20,
    lag: int = 8,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Two bivariate series designed so flattened DTW benefits from
    cross-channel boundary matches.

    Series A: channel0 peak early, channel1 peak late.
    Series B: nearly the reverse placement in the concatenated layout:
    early energy in what becomes the second flattened block matching A's
    first block, encouraging paths that pair across channel cuts.
    """
    a = np.zeros((T, 2), dtype=float)
    b = np.zeros((T, 2), dtype=float)
    a[:, 0] = _gaussian_bump(T, center=4, width=1.5, amp=1.0)
    a[:, 1] = _gaussian_bump(T, center=T - 5, width=1.5, amp=1.0)
    # B: put a similar bump at the start of channel1 and end of channel0 so
    # flattened alignment can match A's ch0-start with B's ch1-start.
    b[:, 0] = _gaussian_bump(T, center=T - 5, width=1.5, amp=1.0)
    b[:, 1] = _gaussian_bump(T, center=4, width=1.5, amp=1.0)
    meta = {
        "T": T,
        "D": 2,
        "description": (
            "Peaks swapped across channels: flattened DTW can match "
            "channel blocks across the concatenation cut; shared-path "
            "MDTW cannot pair different time indices' channel identities."
        ),
        "lag": lag,
    }
    return a, b, meta


def make_interchannel_delay_classes(
    n_per_class: int = 30,
    T: int = 64,
    delay: int = 10,
    stretch_range: tuple[float, float] = (0.8, 1.2),
    noise: float = 0.05,
    random_state: int = 0,
    class_dependent_delay: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Class A: sensor1 precedes sensor2; Class B: reverse.

    Global stretch varies execution speed while preserving relative order
    when class_dependent_delay=True. If False, delay sign is random and
    independent of class (nuisance-only control).
    """
    rng = np.random.default_rng(random_state)
    X = []
    y = []
    for cls in (0, 1):
        for _ in range(n_per_class):
            stretch = rng.uniform(*stretch_range)
            # Base event length in a canonical timeline, then resample.
            T_hi = int(round(T * stretch))
            T_hi = max(T_hi, T // 2)
            base = np.zeros((T_hi, 2), dtype=float)
            c0 = T_hi * 0.35
            c1 = T_hi * 0.35
            if class_dependent_delay:
                if cls == 0:
                    c0 = T_hi * 0.30
                    c1 = T_hi * 0.30 + delay * stretch
                else:
                    c1 = T_hi * 0.30
                    c0 = T_hi * 0.30 + delay * stretch
                amp0 = amp1 = 1.0
            else:
                # Class identity from channel amplitudes; delay sign is nuisance.
                sign = rng.choice([-1, 1])
                c0 = T_hi * 0.35
                c1 = T_hi * 0.35 + sign * delay * stretch
                amp0, amp1 = (1.6, 0.5) if cls == 0 else (0.5, 1.6)
            base[:, 0] = _gaussian_bump(T_hi, c0, width=3.0 * stretch, amp=amp0)
            base[:, 1] = _gaussian_bump(T_hi, c1, width=3.0 * stretch, amp=amp1)
            # Resample to fixed length T
            idx = np.linspace(0, T_hi - 1, T)
            series = np.stack(
                [
                    np.interp(idx, np.arange(T_hi), base[:, 0]),
                    np.interp(idx, np.arange(T_hi), base[:, 1]),
                ],
                axis=1,
            )
            series += rng.normal(0.0, noise, size=series.shape)
            X.append(series)
            y.append(cls)
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    meta = {
        "n_per_class": n_per_class,
        "T": T,
        "delay": delay,
        "stretch_range": stretch_range,
        "noise": noise,
        "class_dependent_delay": class_dependent_delay,
        "n_classes": 2,
    }
    return X_arr, y_arr, meta


def make_global_stretch_nuisance(
    n_per_class: int = 30,
    T: int = 64,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Two shape classes with only global stretch as within-class variation.

    Inter-channel relative timing is identical across classes; class identity
    is determined by which channel has larger amplitude.
    """
    rng = np.random.default_rng(random_state)
    X, y = [], []
    for cls in (0, 1):
        for _ in range(n_per_class):
            stretch = rng.uniform(0.75, 1.25)
            T_hi = max(int(round(T * stretch)), T // 2)
            base = np.zeros((T_hi, 2))
            c = T_hi * 0.4
            amp0, amp1 = (1.5, 0.5) if cls == 0 else (0.5, 1.5)
            base[:, 0] = _gaussian_bump(T_hi, c, 3.0 * stretch, amp0)
            base[:, 1] = _gaussian_bump(T_hi, c + 6 * stretch, 3.0 * stretch, amp1)
            idx = np.linspace(0, T_hi - 1, T)
            series = np.stack(
                [np.interp(idx, np.arange(T_hi), base[:, d]) for d in range(2)],
                axis=1,
            )
            series += rng.normal(0, 0.03, size=series.shape)
            X.append(series)
            y.append(cls)
    return (
        np.asarray(X, dtype=float),
        np.asarray(y, dtype=int),
        {"description": "amplitude-based classes; global stretch nuisance"},
    )

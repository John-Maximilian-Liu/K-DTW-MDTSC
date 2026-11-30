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


def _monotonic_time_warp(
    T: int,
    rng: np.random.Generator,
    strength: float,
) -> np.ndarray:
    """Random strictly increasing map from [0,T-1] onto itself.

    strength=0 → identity. Larger strength → more irregular cumulative speed.
    All channels of one sample share this same warp (common temporal distortion).
    """
    if strength <= 0:
        return np.linspace(0, T - 1, T)
    # Positive increments with controlled variability
    base = np.ones(T, dtype=float)
    noise = rng.normal(0.0, strength, size=T)
    increments = np.exp(noise)  # always > 0
    # Mild edge dampening so endpoints stay anchored
    increments[0] = 1.0
    increments[-1] = 1.0
    cdf = np.cumsum(increments)
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0]) * (T - 1)
    return cdf


def apply_common_warp(series: np.ndarray, warp_positions: np.ndarray) -> np.ndarray:
    """Resample all channels with the same warped time grid."""
    T, D = series.shape
    t = np.arange(T, dtype=float)
    out = np.empty_like(series)
    for d in range(D):
        out[:, d] = np.interp(warp_positions, t, series[:, d])
    return out


WARP_STRENGTH = {
    "none": 0.0,
    "weak": 0.35,
    "strong": 1.50,  # large cumulative speed jitter; breaks fixed-index Euclidean
}


def make_warp_delay_factorial(
    n_per_class: int = 40,
    T: int = 64,
    delay: int = 12,
    warp_level: str = "none",
    noise: float = 0.05,
    random_state: int = 0,
    class_dependent_delay: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """2D design: common monotonic time warp × class-relevant channel delay.

    Construction for each sample:
      1. Build bivariate bumps on a canonical timeline with class-dependent
         (or nuisance) inter-channel delay.
      2. Apply one random strictly-monotonic time warp shared by BOTH channels.
      3. Add small iid noise.

    A good method must tolerate common speed changes while preserving who-leads-whom.
    """
    if warp_level not in WARP_STRENGTH:
        raise ValueError(f"warp_level must be one of {list(WARP_STRENGTH)}")
    strength = WARP_STRENGTH[warp_level]
    rng = np.random.default_rng(random_state)
    X, y = [], []
    for cls in (0, 1):
        for _ in range(n_per_class):
            base = np.zeros((T, 2), dtype=float)
            if class_dependent_delay:
                if cls == 0:
                    c0, c1 = 0.30 * (T - 1), 0.30 * (T - 1) + delay
                else:
                    c1, c0 = 0.30 * (T - 1), 0.30 * (T - 1) + delay
            else:
                sign = rng.choice([-1.0, 1.0])
                c0 = 0.35 * (T - 1)
                c1 = 0.35 * (T - 1) + sign * delay
            c0 = float(np.clip(c0, 2, T - 3))
            c1 = float(np.clip(c1, 2, T - 3))
            base[:, 0] = _gaussian_bump(T, c0, width=3.0)
            base[:, 1] = _gaussian_bump(T, c1, width=3.0)
            warp = _monotonic_time_warp(T, rng, strength)
            series = apply_common_warp(base, warp)
            series += rng.normal(0.0, noise, size=series.shape)
            X.append(series)
            y.append(cls)
    meta = {
        "design": "common_warp_x_channel_delay",
        "n_per_class": n_per_class,
        "T": T,
        "delay": delay,
        "warp_level": warp_level,
        "warp_strength": strength,
        "noise": noise,
        "class_dependent_delay": class_dependent_delay,
        "n_classes": 2,
        "n_samples": 2 * n_per_class,
    }
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int), meta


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

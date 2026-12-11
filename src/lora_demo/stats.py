"""Statistical helpers: Wilson intervals and bootstrap confidence intervals.

These are used to quantify uncertainty on the held-out NL-to-SQL metrics so that
point estimates from a single seed are not over-interpreted.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable

import numpy as np

_Z_95 = 1.959963984540054


def wilson_interval(successes: int, n: int, z: float = _Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion, returned as fractions in [0, 1]."""
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt(p * (1.0 - p) / n + (z * z) / (4.0 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _mean_axis1(samples: np.ndarray) -> np.ndarray:
    """Mean across resamples (axis 1) for a `(n_boot, n)` bootstrap matrix."""
    return np.mean(samples, axis=1)


def bootstrap_ci(
    values: Iterable[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    stat: Callable[[np.ndarray], np.ndarray] = _mean_axis1,
) -> tuple[float, float]:
    """Percentile bootstrap CI for `stat(values)`.

    Deterministic for a fixed `seed`. Returns `(low, high)`; `(0.0, 0.0)` for empty input.
    """
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return (0.0, 0.0)
    if arr.size == 1:
        return (float(arr[0]), float(arr[0]))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, arr.size, size=(max(1, n_boot), arr.size))
    samples = arr[indices]
    estimates = stat(samples)
    lo = float(np.quantile(estimates, alpha / 2.0))
    hi = float(np.quantile(estimates, 1.0 - alpha / 2.0))
    return (lo, hi)


def paired_bootstrap_diff(
    a: Iterable[float],
    b: Iterable[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float | bool]:
    """Bootstrap CI for `mean(a - b)` on paired observations (e.g. per-example correctness)."""
    a_arr = np.asarray(list(a), dtype=float)
    b_arr = np.asarray(list(b), dtype=float)
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"paired arrays must match: {a_arr.shape} vs {b_arr.shape}")
    if a_arr.size == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "significant": False}
    diff = a_arr - b_arr
    lo, hi = bootstrap_ci(diff, n_boot=n_boot, alpha=alpha, seed=seed)
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "significant": bool(lo > 0.0 or hi < 0.0),
    }

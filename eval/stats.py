"""Confidence intervals for evaluation numbers. numpy only; everything is seeded.

wilson_interval      - yes/no rates (stays inside [0, 1], sane for small n and extreme rates)
bootstrap_interval   - means of continuous scores (Tanimoto, log error)
paired_difference    - model B minus model A on the SAME items (cancels item difficulty)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

Z_95 = 1.959963984540054
DEFAULT_SEED = 42
DEFAULT_RESAMPLES = 2000
ALPHA = 0.05


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    n: int


_EMPTY = Interval(math.nan, math.nan, math.nan, 0)


def wilson_interval(successes: int, n: int, z: float = Z_95) -> Interval:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return _EMPTY
    if not 0 <= successes <= n:
        raise ValueError(f"successes {successes} outside 0..{n}")
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    # At 0 or n successes the bound is exactly 0 or 1; pin it so rounding noise cannot leave 0.9999999999999999.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return Interval(p, low, high, n)


def proportion(flags: Sequence[bool]) -> Interval:
    return wilson_interval(sum(bool(f) for f in flags), len(flags))


def _resample_means(values: np.ndarray, resamples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(resamples, len(values)))
    return values[idx].mean(axis=1)


def bootstrap_interval(
    values: Sequence[float], resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED
) -> Interval:
    """Mean with a 95% percentile-bootstrap interval."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return _EMPTY
    means = _resample_means(arr, resamples, seed)
    low, high = np.percentile(means, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return Interval(float(arr.mean()), float(low), float(high), len(arr))


@dataclass(frozen=True)
class Difference:
    estimate: float  # mean(b) - mean(a)
    low: float
    high: float
    n: int
    prob_b_better: float  # share of resamples where b's mean beats a's


def paired_difference(
    a: Sequence[float], b: Sequence[float], resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED
) -> Difference:
    """b minus a on the same items; the same resampled item indices are used for both models.
    For yes/no results pass 0/1 values."""
    if len(a) != len(b):
        raise ValueError(f"paired scores need equal length, got {len(a)} and {len(b)}")
    if len(a) == 0:
        return Difference(math.nan, math.nan, math.nan, 0, math.nan)
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    means = _resample_means(diff, resamples, seed)
    low, high = np.percentile(means, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return Difference(float(diff.mean()), float(low), float(high), len(diff), float((means > 0).mean()))

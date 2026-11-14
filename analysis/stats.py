"""Confidence intervals. Standard library only.

Rounds within a game are not independent, so pooled rates get a game-level bootstrap:
resample whole games with replacement and recompute the statistic (analysis plan, change 7).
A single round across games is independent (one move per game), so per-round rates use Wilson.

Resamples are drawn once per group of games (resample_indices) and reused for every statistic of
that group: faster, and a difference between groups then uses the same resamples as each group's CI.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

Z95 = 1.959963984540054
Indices = list[list[int]]


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def _percentile(sorted_values: list[float], q: float) -> float:
    """Linear interpolation between order statistics (numpy's default)."""
    if not sorted_values:
        return math.nan
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def _interval(values: list[float], level: float) -> tuple[float, float]:
    values = sorted(values)
    tail = (1 - level) / 2
    return (_percentile(values, tail), _percentile(values, 1 - tail))


def ratio(nums: Sequence[float], dens: Sequence[float]) -> float:
    d = sum(dens)
    return sum(nums) / d if d else math.nan


def resample_indices(n: int, n_boot: int, seed: int) -> Indices:
    """n_boot resamples of n games, drawn with replacement."""
    rng = random.Random(seed)
    population = range(n)
    return [rng.choices(population, k=n) for _ in range(n_boot)] if n else []


def _ratios(nums: Sequence[float], dens: Sequence[float], indices: Indices) -> list[float | None]:
    out = []
    for idx in indices:
        d = sum(dens[i] for i in idx)
        out.append(sum(nums[i] for i in idx) / d if d else None)
    return out


def ratio_ci(nums: Sequence[float], dens: Sequence[float], indices: Indices,
             level: float = 0.95) -> tuple[float, float]:
    """Percentile CI for sum(nums)/sum(dens), one num/den pair per game.
    A per-game mean is the special case dens = [1, 1, ...]."""
    if len(nums) != len(dens):
        raise ValueError("nums and dens differ in length")
    values = [v for v in _ratios(nums, dens, indices) if v is not None]
    return _interval(values, level) if values else (math.nan, math.nan)


def ratio_diff_ci(a: tuple[Sequence[float], Sequence[float]], b: tuple[Sequence[float], Sequence[float]],
                  indices_a: Indices, indices_b: Indices, level: float = 0.95) -> tuple[float, float]:
    """CI for ratio(b) - ratio(a); the two groups' games are resampled independently."""
    diffs = [y - x for x, y in zip(_ratios(*a, indices_a), _ratios(*b, indices_b))
             if x is not None and y is not None]
    return _interval(diffs, level) if diffs else (math.nan, math.nan)


def bootstrap_ratio(nums: Sequence[float], dens: Sequence[float], n_boot: int, seed: int,
                    level: float = 0.95) -> tuple[float, float]:
    return ratio_ci(nums, dens, resample_indices(len(nums), n_boot, seed), level)


def bootstrap_ratio_diff(a: tuple[Sequence[float], Sequence[float]], b: tuple[Sequence[float], Sequence[float]],
                         n_boot: int, seed: int, level: float = 0.95) -> tuple[float, float]:
    rng = random.Random(seed)
    ia = resample_indices(len(a[0]), n_boot, rng.randrange(2**32))
    ib = resample_indices(len(b[0]), n_boot, rng.randrange(2**32))
    return ratio_diff_ci(a, b, ia, ib, level)

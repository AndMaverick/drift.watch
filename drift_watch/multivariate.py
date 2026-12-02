"""Multivariate two sample drift: the energy distance with a permutation p value.

For samples X (m points) and Y (n points) in R^d the energy statistic is
E = 2 E|X-Y| - E|X-X'| - E|Y-Y'|, which is zero exactly when the two distributions are equal and, unlike per feature tests,
sees a change in the relationship between features (a correlation flip with identical marginals). The p value is the share of
random relabelings of the pooled sample with a statistic at least as large, counting the observed one (the +1 rule), so it is
valid at any sample size. Features should be put on a comparable scale first: ``standardise`` does that with the reference.
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence

Point = Sequence[float]


def standardise(reference: Sequence[Point], *others: Sequence[Point]) -> list[list[list[float]]]:
    """Scale every column by the reference mean and standard deviation. Returns the reference followed by each other sample."""
    d = len(reference[0])
    mu = [sum(p[j] for p in reference) / len(reference) for j in range(d)]
    sd = [math.sqrt(sum((p[j] - mu[j]) ** 2 for p in reference) / max(len(reference) - 1, 1)) or 1.0 for j in range(d)]
    return [[[(p[j] - mu[j]) / sd[j] for j in range(d)] for p in s] for s in (reference, *others)]


def _dist(a: Point, b: Point) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=True)))


def _energy_from(dm: list[list[float]], xs: list[int], ys: list[int]) -> float:
    m, n = len(xs), len(ys)
    xx = sum(dm[xs[i]][xs[j]] for i in range(m) for j in range(i + 1, m))
    yy = sum(dm[ys[i]][ys[j]] for i in range(n) for j in range(i + 1, n))
    xy = sum(dm[i][j] for i in xs for j in ys)
    return 2 * xy / (m * n) - 2 * xx / (m * m) - 2 * yy / (n * n)


def energy_distance(x: Sequence[Point], y: Sequence[Point]) -> float:
    """The V statistic form of the energy distance (the within sample terms divide by m squared, so the value is nonnegative)."""
    pooled = [*x, *y]
    dm = [[_dist(a, b) for b in pooled] for a in pooled]
    return _energy_from(dm, list(range(len(x))), list(range(len(x), len(pooled))))


def energy_test(x: Sequence[Point], y: Sequence[Point], permutations: int = 199, seed: int = 0) -> tuple[float, float]:
    """Return ``(statistic, p_value)``. The permutation p value is (1 + count of >=) / (1 + permutations)."""
    if len(x) < 2 or len(y) < 2:
        raise ValueError("each sample needs at least two points")
    pooled = [*x, *y]
    dm = [[_dist(a, b) for b in pooled] for a in pooled]
    m = len(x)
    idx = list(range(len(pooled)))
    obs = _energy_from(dm, idx[:m], idx[m:])
    rng = random.Random(seed)
    ge = 0
    for _ in range(permutations):
        rng.shuffle(idx)
        if _energy_from(dm, idx[:m], idx[m:]) >= obs - 1e-12:
            ge += 1
    return obs, (1 + ge) / (1 + permutations)

"""Seasonal baselines: a mean and spread per position in a cycle (hour of day, day of week), and a detector on the residuals.

A global mean and spread treat the daily cycle as noise, so the test is blind to a shift smaller than the cycle and raises
false alarms when a window happens to sit on one phase. ``SeasonalBaseline`` standardises each value against its own bucket
(``t % period``), and ``SeasonalDetector`` runs the always valid ``MixtureSPRT`` on those residuals.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

from .sequential import MixtureSPRT


class SeasonalBaseline:
    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("period must be at least 1")
        self.period = period
        self.n = [0] * period
        self.mean = [0.0] * period
        self._m2 = [0.0] * period

    def fit(self, values: Sequence[float], start: int = 0) -> SeasonalBaseline:
        """Welford update per bucket, so ``fit`` can be called again with later reference data."""
        for i, v in enumerate(values):
            b = (start + i) % self.period
            self.n[b] += 1
            d = v - self.mean[b]
            self.mean[b] += d / self.n[b]
            self._m2[b] += d * (v - self.mean[b])
        return self

    def sd(self, bucket: int) -> float:
        if self.n[bucket] < 2:
            raise ValueError(f"bucket {bucket} has fewer than two reference values")
        return math.sqrt(self._m2[bucket] / (self.n[bucket] - 1))

    def residual(self, t: int, x: float) -> float:
        b = t % self.period
        return (x - self.mean[b]) / self.sd(b)


class SeasonalDetector:
    """Feed ``update(x)`` in time order, starting at phase ``start``. True when the residual stream has shifted."""

    def __init__(self, baseline: SeasonalBaseline, alpha: float = 0.01, tau: float = 1.0, start: int = 0) -> None:
        self.baseline, self.t = baseline, start
        self.test = MixtureSPRT(0.0, 1.0, alpha, tau)

    def update(self, x: float) -> bool:
        z = self.baseline.residual(self.t, x)
        self.t += 1
        return self.test.update(z)

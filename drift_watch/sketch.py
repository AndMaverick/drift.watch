"""Mergeable quantile sketch with a deterministic, checkable rank error bound.

Values live in levels. An item at level h stands for 2**h observations. When a level holds ``k`` items it is sorted and every
other item is promoted one level up (the starting parity comes from a seeded generator, so runs are reproducible). One
compaction at level h moves the weighted rank of any query point by at most 2**h, so the sum of those weights over every
compaction ever performed is a worst case bound on the absolute rank error of ``rank`` and ``quantile``. ``error_bound``
reports that sum, it holds for every input order and every merge tree, and the tests compare it against brute force.
"""
from __future__ import annotations

import bisect
import json
import random
from collections.abc import Iterable


class QuantileSketch:
    def __init__(self, k: int = 128, seed: int = 0) -> None:
        if k < 8 or k % 2:
            raise ValueError("k must be an even number of at least 8")
        self.k = k
        self.seed = seed
        self._rng = random.Random(seed)
        self.levels: list[list[float]] = [[]]
        self.n = 0
        self._bound = 0
        self._min = float("inf")
        self._max = float("-inf")

    def update(self, x: float) -> None:
        x = float(x)
        if x != x:
            raise ValueError("NaN cannot be sketched")
        self.n += 1
        self._min, self._max = min(self._min, x), max(self._max, x)
        self.levels[0].append(x)
        if len(self.levels[0]) >= self.k:
            self._compress()

    def extend(self, xs: Iterable[float]) -> None:
        for x in xs:
            self.update(x)

    def _compress(self) -> None:
        h = 0
        while h < len(self.levels):
            buf = self.levels[h]
            if len(buf) < self.k:
                h += 1
                continue
            buf.sort()
            keep_back = [buf.pop()] if len(buf) % 2 else []
            parity = self._rng.getrandbits(1)
            promoted = buf[parity::2]
            self.levels[h] = keep_back
            if h + 1 == len(self.levels):
                self.levels.append([])
            self.levels[h + 1].extend(promoted)
            self._bound += 1 << h
            h += 1

    def merge(self, other: QuantileSketch) -> QuantileSketch:
        """Fold ``other`` into this sketch. The error bounds add, so merging stays within a bound you can still read."""
        if other.k != self.k:
            raise ValueError("sketches must share k")
        while len(self.levels) < len(other.levels):
            self.levels.append([])
        for h, buf in enumerate(other.levels):
            self.levels[h].extend(buf)
        self.n += other.n
        self._bound += other._bound
        self._min, self._max = min(self._min, other._min), max(self._max, other._max)
        self._compress()
        return self

    def error_bound(self) -> int:
        """Worst case absolute error, in observations, of any ``rank`` answer."""
        return self._bound

    def _weighted(self) -> list[tuple[float, int]]:
        return sorted((v, 1 << h) for h, buf in enumerate(self.levels) for v in buf)

    def rank(self, x: float) -> int:
        """Estimated number of observations less than or equal to ``x``."""
        return sum(1 << h for h, buf in enumerate(self.levels) for v in buf if v <= x)

    def quantile(self, q: float) -> float:
        if not 0 <= q <= 1:
            raise ValueError("q must be in [0, 1]")
        if self.n == 0:
            raise ValueError("empty sketch")
        if q == 0:
            return self._min
        if q == 1:
            return self._max
        target = q * self.n
        acc = 0
        items = self._weighted()
        for v, w in items:
            acc += w
            if acc >= target:
                return v
        return items[-1][0]

    def cdf(self, x: float) -> float:
        return self.rank(x) / self.n if self.n else 0.0

    def size(self) -> int:
        return sum(len(b) for b in self.levels)

    def to_json(self) -> str:
        return json.dumps({"k": self.k, "seed": self.seed, "n": self.n, "bound": self._bound, "min": self._min, "max": self._max,
                           "levels": self.levels, "rng": list(self._rng.getstate()[1])}, allow_nan=True)

    @classmethod
    def from_json(cls, text: str) -> QuantileSketch:
        d = json.loads(text)
        s = cls(d["k"], d["seed"])
        s.n, s._bound, s._min, s._max, s.levels = d["n"], d["bound"], d["min"], d["max"], [list(b) for b in d["levels"]]
        s._rng.setstate((3, tuple(d["rng"]), None))
        return s

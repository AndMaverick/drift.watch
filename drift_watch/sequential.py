"""Always valid sequential tests: look after every value and the false alarm probability stays bounded.

``MixtureSPRT`` tests that the mean of a stream equals ``mu0`` (known ``sd``) against any shift, with a normal mixing prior of
standard deviation ``tau`` on the standardised shift. The mixture likelihood ratio has the closed form

    L_n = (1 + n tau^2) ** -0.5 * exp(tau^2 S_n^2 / (2 (1 + n tau^2))),   S_n = sum (x_i - mu0) / sd

and under the null it is a nonnegative martingale with mean one, so by Ville's inequality P(sup_n L_n >= 1/alpha) <= alpha for
every horizon. Stopping at the first crossing therefore holds the false alarm rate at ``alpha`` however often you peek, which a
fixed sample test cannot do. The statistic weighs the whole history since the last reset, so a change that follows a long quiet stretch takes
longer to confirm than it does for a chart that forgets (CUSUM): a tradeoff measured in the tests, not hidden. ``Cusum`` is the classical one sided chart with an exact average run length by numerical solution.
"""
from __future__ import annotations

import math


def mixture_log_lr(s: float, n: int, tau: float) -> float:
    """Log of the normal mixture likelihood ratio for standardised sum ``s`` after ``n`` values."""
    v = 1 + n * tau * tau
    return -0.5 * math.log(v) + tau * tau * s * s / (2 * v)


class MixtureSPRT:
    def __init__(self, mu0: float, sd: float, alpha: float = 0.01, tau: float = 1.0) -> None:
        if sd <= 0 or tau <= 0 or not 0 < alpha < 1:
            raise ValueError("sd and tau must be positive and alpha in (0, 1)")
        self.mu0, self.sd, self.alpha, self.tau = mu0, sd, alpha, tau
        self.threshold = math.log(1 / alpha)
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.s = 0.0
        self.log_lr = 0.0

    @property
    def e_value(self) -> float:
        return math.exp(min(self.log_lr, 700))

    @property
    def p_value(self) -> float:
        """Always valid p value: the running minimum of 1/L is not needed here, 1/L_n alone is valid at any stopping time."""
        return min(1.0, math.exp(-self.log_lr))

    def update(self, x: float) -> bool:
        """Feed one value. True when evidence crosses 1/alpha, and the test restarts."""
        self.n += 1
        self.s += (x - self.mu0) / self.sd
        self.log_lr = mixture_log_lr(self.s, self.n, self.tau)
        if self.log_lr >= self.threshold:
            self.reset()
            return True
        return False


class Cusum:
    """One sided CUSUM for an upward mean shift of at least ``shift`` (in sd units): S = max(0, S + z - shift/2), alarm at ``h``."""

    def __init__(self, mu0: float, sd: float, shift: float = 1.0, h: float = 5.0) -> None:
        if sd <= 0 or shift <= 0 or h <= 0:
            raise ValueError("sd, shift and h must be positive")
        self.mu0, self.sd, self.k, self.h = mu0, sd, shift / 2, h
        self.s = 0.0

    def update(self, x: float) -> bool:
        self.s = max(0.0, self.s + (x - self.mu0) / self.sd - self.k)
        if self.s >= self.h:
            self.s = 0.0
            return True
        return False


def _nrm(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2))


def cusum_arl(k: float, h: float, mean: float = 0.0, cells: int = 400) -> float:
    """Average run length of the one sided CUSUM for N(mean, 1) input, by the Brook and Evans Markov chain on ``cells`` states.
    A numerical reference, accurate to a fraction of a percent for the default grid."""
    w = h / cells
    size = cells
    a = [[0.0] * size for _ in range(size)]
    for i in range(size):
        ci = i * w + w / 2 if i else 0.0
        for j in range(size):
            lo, hi = (0.0 if j == 0 else j * w - ci + k), (j + 1) * w - ci + k
            if j == 0:
                a[i][j] = _nrm(hi - mean)
            else:
                a[i][j] = _nrm(hi - mean) - _nrm(lo - mean)
    # solve (I - A) L = 1 by Gaussian elimination
    m = [[(1.0 if i == j else 0.0) - a[i][j] for j in range(size)] + [1.0] for i in range(size)]
    for c in range(size):
        p = max(range(c, size), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        piv = m[c][c]
        for r in range(c + 1, size):
            f = m[r][c] / piv
            if f:
                for cc in range(c, size + 1):
                    m[r][cc] -= f * m[c][cc]
    x = [0.0] * size
    for r in range(size - 1, -1, -1):
        x[r] = (m[r][size] - sum(m[r][c] * x[c] for c in range(r + 1, size))) / m[r][r]
    return x[0]

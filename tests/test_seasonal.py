import math
import random

import pytest

from drift_watch.seasonal import SeasonalBaseline, SeasonalDetector
from drift_watch.sequential import MixtureSPRT

P = 24


def series(rng, n, shift_from=None, shift=0.0, start=0):
    return [4.0 * math.sin(2 * math.pi * ((start + t) % P) / P) + rng.gauss(shift if shift_from is not None and t >= shift_from else 0, 1)
            for t in range(n)]


def test_bucket_statistics_match_direct_computation():
    rng = random.Random(1)
    data = series(rng, P * 40)
    b = SeasonalBaseline(P).fit(data)
    for k in (0, 5, 17):
        xs = data[k::P]
        mean = sum(xs) / len(xs)
        sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (len(xs) - 1))
        assert b.mean[k] == pytest.approx(mean) and b.sd(k) == pytest.approx(sd)
    with pytest.raises(ValueError):
        SeasonalBaseline(P).fit([1.0]).sd(0)


def run(make, streams, seed, change_at=None, shift=0.0, length=480):
    rng = random.Random(seed)
    fa = 0
    delays = []
    for _ in range(streams):
        det = make()
        xs = series(rng, length, shift_from=change_at, shift=shift)
        for t, x in enumerate(xs):
            if det.update(x):
                if change_at is None or t < change_at:
                    fa += 1
                else:
                    delays.append(t - change_at + 1)
                break
    return fa, delays


def test_seasonal_detector_has_power_and_the_global_one_does_not():
    ref = series(random.Random(0), P * 60)
    base = SeasonalBaseline(P).fit(ref)
    gmean = sum(ref) / len(ref)
    gsd = math.sqrt(sum((x - gmean) ** 2 for x in ref) / (len(ref) - 1))
    seasonal = lambda: SeasonalDetector(base, alpha=0.01)  # noqa: E731
    global_ = lambda: MixtureSPRT(gmean, gsd, alpha=0.01)  # noqa: E731
    # Measured (seed 12, 200 streams, 480 values): seasonal false alarm 4 (2.0%, a little above alpha because the bucket mean and sd
    # are estimated from 60 cycles and one reference is shared), global 6 (3.0%). Shift 0.5 sd at 240: seasonal finds 189, global 0.
    fa_s, _ = run(seasonal, 200, 12, change_at=240, shift=0.0)
    fa_g, _ = run(global_, 200, 12, change_at=240, shift=0.0)
    assert fa_s / 200 <= 0.03 and fa_g >= fa_s
    _, small_s = run(seasonal, 200, 12, change_at=240, shift=0.5)
    _, small_g = run(global_, 200, 12, change_at=240, shift=0.5)
    assert len(small_s) > 150 and len(small_g) < 20
    _, big_s = run(seasonal, 200, 12, change_at=240, shift=1.0)
    _, big_g = run(global_, 200, 12, change_at=240, shift=1.0)
    assert sorted(big_s)[len(big_s) // 2] < sorted(big_g)[len(big_g) // 2]

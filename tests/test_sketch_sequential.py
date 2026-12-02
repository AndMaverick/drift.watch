import bisect
import math
import random

import pytest

from drift_watch.evaluate import evaluate
from drift_watch.sequential import Cusum, MixtureSPRT, cusum_arl, mixture_log_lr
from drift_watch.sketch import QuantileSketch


def brute_rank(sorted_vals, x):
    return bisect.bisect_right(sorted_vals, x)


@pytest.mark.parametrize("order", ["random", "sorted", "reversed", "ties"])
def test_rank_error_within_deterministic_bound(order):
    rng = random.Random(11)
    vals = [rng.gauss(0, 1) for _ in range(20000)]
    if order == "sorted":
        vals.sort()
    elif order == "reversed":
        vals.sort(reverse=True)
    elif order == "ties":
        vals = [float(rng.randrange(50)) for _ in range(20000)]
    sk = QuantileSketch(k=64, seed=3)
    sk.extend(vals)
    ref = sorted(vals)
    assert sk.n == len(vals)
    bound = sk.error_bound()
    worst = 0
    for x in [ref[i] for i in range(0, len(ref), 97)] + [ref[0] - 1, ref[-1] + 1]:
        worst = max(worst, abs(sk.rank(x) - brute_rank(ref, x)))
    assert worst <= bound
    assert bound < 0.2 * len(vals)
    assert sk.size() < 1000


def test_total_weight_is_conserved():
    sk = QuantileSketch(k=16)
    sk.extend(range(5000))
    assert sum((1 << h) * len(b) for h, b in enumerate(sk.levels)) == 5000


def test_merge_matches_bound_and_brute_force():
    rng = random.Random(5)
    parts = [[rng.expovariate(1.0) for _ in range(3000 + 700 * i)] for i in range(6)]
    sketches = []
    for i, p in enumerate(parts):
        s = QuantileSketch(k=64, seed=i)
        s.extend(p)
        sketches.append(s)
    # a skewed merge tree
    total = sketches[0]
    for s in sketches[1:]:
        total.merge(s)
    allv = sorted(v for p in parts for v in p)
    assert total.n == len(allv)
    for q in (0.01, 0.1, 0.5, 0.9, 0.99):
        est = total.quantile(q)
        err = abs(brute_rank(allv, est) - q * len(allv))
        assert err <= total.error_bound() + 1
    assert total.quantile(0) == allv[0] and total.quantile(1) == allv[-1]


def test_json_roundtrip_continues_identically():
    a = QuantileSketch(k=32, seed=9)
    a.extend(random.Random(1).random() for _ in range(3000))
    b = QuantileSketch.from_json(a.to_json())
    more = [random.Random(2).random() for _ in range(2000)]
    a.extend(more)
    b.extend(more)
    assert a.levels == b.levels and a.error_bound() == b.error_bound()


def test_sketch_validation():
    with pytest.raises(ValueError):
        QuantileSketch(k=7)
    with pytest.raises(ValueError):
        QuantileSketch().update(float("nan"))
    with pytest.raises(ValueError):
        QuantileSketch().quantile(0.5)


def test_mixture_lr_matches_numerical_integration():
    tau = 0.8
    for n, s in [(5, 2.0), (40, -7.5), (200, 11.0)]:
        lo, hi, steps = -12.0, 12.0, 48000
        h = (hi - lo) / steps
        tot = 0.0
        for i in range(steps + 1):
            th = lo + i * h
            dens = math.exp(-th * th / (2 * tau * tau)) / (tau * math.sqrt(2 * math.pi))
            f = math.exp(th * s - n * th * th / 2) * dens
            tot += f * (0.5 if i in (0, steps) else 1.0)
        assert math.log(tot * h) == pytest.approx(mixture_log_lr(s, n, tau), abs=1e-6)


def test_mixture_sprt_false_alarm_rate_under_continuous_peeking():
    alpha, horizon, runs = 0.05, 500, 4000
    rng = random.Random(2024)
    fa = 0
    for _ in range(runs):
        t = MixtureSPRT(0.0, 1.0, alpha=alpha, tau=0.5)
        if any(t.update(rng.gauss(0, 1)) for _ in range(horizon)):
            fa += 1
    rate = fa / runs
    # Ville: rate <= alpha. Allow 3 binomial standard errors above alpha.
    assert rate <= alpha + 3 * math.sqrt(alpha * (1 - alpha) / runs)
    assert rate > 0.005  # the test is not vacuous


def test_mixture_sprt_detects_shift_and_both_signs():
    for sign in (1, -1):
        rng = random.Random(8)
        t = MixtureSPRT(0.0, 1.0, alpha=0.001, tau=1.0)
        n = next(i for i in range(1, 2000) if t.update(rng.gauss(sign * 1.0, 1.0)))
        assert n < 60


def test_p_value_is_inverse_e_value():
    t = MixtureSPRT(0, 1, alpha=1e-9)
    for _ in range(30):
        t.update(1.0)
    assert t.p_value == pytest.approx(min(1.0, 1 / t.e_value))


def test_cusum_arl_closed_form_check_and_simulation():
    k, h = 0.5, 4.0
    arl0 = cusum_arl(k, h, 0.0)
    arl1 = cusum_arl(k, h, 1.0)
    # Tabulated two sided ARL for k=.5, h=4 is 168 (in control) and 8.38 (shift 1); the one sided chart's in control ARL is twice 168.
    assert arl0 == pytest.approx(336.0, rel=0.02)
    assert arl1 == pytest.approx(8.38, rel=0.02)
    rng = random.Random(3)
    lens = []
    for _ in range(600):
        c = Cusum(0.0, 1.0, shift=1.0, h=h)
        n = 0
        while True:
            n += 1
            if c.update(rng.gauss(0, 1)):
                break
        lens.append(n)
    assert sum(lens) / len(lens) == pytest.approx(arl0, rel=0.12)


def test_evaluate_harness_measures_delay_and_false_alarms():
    quiet = evaluate(lambda: MixtureSPRT(0, 1, alpha=0.01, tau=1.0), streams=150, shift=0.0, seed=1)
    assert quiet.false_alarm_rate <= 0.01 + 3 * math.sqrt(0.01 * 0.99 / 150) + 0.01
    moved = evaluate(lambda: MixtureSPRT(0, 1, alpha=0.01, tau=1.0), streams=150, shift=1.5, seed=1)
    assert moved.detected > 140 and moved.mean_delay < 90
    # The mixture test weighs the whole history, so a change after a long quiet stretch is slower to confirm than for CUSUM.
    fast = evaluate(lambda: Cusum(0, 1, shift=1.5, h=5.0), streams=150, shift=1.5, seed=1)
    assert fast.detected > 0 and fast.median_delay < moved.median_delay
    assert moved.false_alarm_rate < 0.05


def test_cli_evaluate(capsys):
    from drift_watch.cli import main
    assert main(["evaluate", "--detector", "cusum", "--shift", "2", "--streams", "30", "--seed", "1"]) == 0
    out = capsys.readouterr().out
    assert "cusum: 30 streams" in out and "delay mean" in out

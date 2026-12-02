import itertools
import random

import pytest

from drift_watch.multivariate import energy_distance, energy_test, standardise


def brute(x, y):
    d = lambda a, b: sum((p - q) ** 2 for p, q in zip(a, b, strict=True)) ** 0.5  # noqa: E731
    xy = sum(d(a, b) for a in x for b in y) / (len(x) * len(y))
    xx = sum(d(a, b) for a in x for b in x) / len(x) ** 2
    yy = sum(d(a, b) for a in y for b in y) / len(y) ** 2
    return 2 * xy - xx - yy


def test_energy_distance_matches_definition_and_known_value():
    rng = random.Random(1)
    x = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(9)]
    y = [[rng.gauss(1, 1), rng.gauss(0, 2)] for _ in range(7)]
    assert energy_distance(x, y) == pytest.approx(brute(x, y))
    assert energy_distance(x, x) == pytest.approx(0.0, abs=1e-12)
    # two point masses at distance 3: E = 2*3 - 0 - 0
    assert energy_distance([[0.0]] * 4, [[3.0]] * 5) == pytest.approx(6.0)


def test_permutation_p_value_is_exact_on_tiny_case():
    # with 2 and 2 points the 6 labelings are enumerable: p is (1 + ge) / (1 + B) with B random draws, so check the extremes
    x, y = [[0.0], [0.1]], [[10.0], [10.1]]
    _, p = energy_test(x, y, permutations=299, seed=3)
    # only 2 of 6 labelings (the observed and its mirror) reach the observed value: p near 1/3
    assert 0.2 < p < 0.5
    all_stats = []
    pooled = x + y
    for a in itertools.combinations(range(4), 2):
        b = [i for i in range(4) if i not in a]
        all_stats.append(energy_distance([pooled[i] for i in a], [pooled[i] for i in b]))
    top = max(all_stats)
    assert sum(1 for s in all_stats if s >= top - 1e-12) == 2


def test_false_positive_rate_under_null_is_controlled():
    rng = random.Random(77)
    runs, alpha, hits = 120, 0.05, 0
    for r in range(runs):
        x = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(20)]
        y = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(20)]
        hits += energy_test(x, y, permutations=99, seed=r)[1] <= alpha
    assert hits / runs <= alpha + 3 * (alpha * (1 - alpha) / runs) ** 0.5


def test_sees_correlation_flip_that_marginals_miss():
    rng = random.Random(5)

    def sample(rho, n):
        out = []
        for _ in range(n):
            a, b = rng.gauss(0, 1), rng.gauss(0, 1)
            out.append([a, rho * a + (1 - rho * rho) ** 0.5 * b])
        return out

    ref, new = sample(0.9, 60), sample(-0.9, 60)
    ref, new = standardise(ref, new)
    # per feature means and spreads are alike, the joint distribution is not
    assert abs(sum(p[0] for p in new) / 60 - sum(p[0] for p in ref) / 60) < 0.5
    assert energy_test(ref, new, permutations=199, seed=1)[1] <= 0.01


def test_validation():
    with pytest.raises(ValueError):
        energy_test([[0.0]], [[1.0], [2.0]])

"""Finite checks of the coverage examples. These do not prove the general theorems."""

from collections import defaultdict
from fractions import Fraction
from math import comb


def conditional_coverage(N, a, b, j):
    """Exclude a low and b high ranks, then condition on calibration order statistic j."""
    pool = list(range(1, N + 1))
    hits = defaultdict(list)
    for test in pool:
        past = sorted(set(pool) - {test})
        covered = (not a or test >= past[a - 1]) and (not b or test <= past[-b])
        hits[past[j - 1]].append(covered)
    return {value: Fraction(sum(group), len(group)) for value, group in hits.items()}


def check_ranks():
    central = conditional_coverage(20, 1, 1, 10)
    upper = conditional_coverage(20, 0, 2, 10)
    assert central == {10: Fraction(9, 10), 11: Fraction(9, 10)}
    assert upper == {10: Fraction(8, 10), 11: Fraction(10, 10)}

    count = 0
    for N in range(2, 21):
        for excluded in range(1, N):
            target = Fraction(N - excluded, N)
            for a in range(excluded + 1):
                b = excluded - a
                for j in range(1, N):
                    rates = conditional_coverage(N, a, b, j)
                    safe = set(rates.values()) == {target}
                    assert safe == (j * excluded == N * a), (N, a, b, j)
                count += 1
    print(f"Checked {count} rank intervals. In the two median groups, the central")
    print("interval covers 90% in both and the upper bound covers 80% and 100%.")


def check_selection():
    # All 20 possible test rows in a uniformly permuted pool.
    pool = [(i, i) for i in range(1, 19)] + [(19, 20), (20, 19)]
    hits = []
    for test in pool:
        past = [pair for pair in pool if pair != test]
        margins = [max(column) for column in zip(*past)]
        a, b = (score <= margin for score, margin in zip(test, margins))
        hits.append((a, b, a if margins[0] <= margins[1] else b))
    assert [sum(column) for column in zip(*hits)] == [19, 19, 18]
    print("Permuting the pairs gives 95% for either model and 90% for the narrower interval.")

    # Independent continuous errors. Split 38 ranks uniformly between two models.
    # Either model can have the smaller maximum k, with 18 other ranks below k.
    # Its independent test error lands in one of the first k of 39 slots to cover.
    n = 19
    ways = {k: 2 * comb(k - 1, n - 1) for k in range(n, 2 * n)}
    assert sum(ways.values()) == comb(2 * n, n)
    favorable = sum(k * count for k, count in ways.items())
    coverage = Fraction(favorable, (2 * n + 1) * comb(2 * n, n))
    assert coverage == Fraction(361, 390)
    print(f"With independent errors the narrower interval covers with probability {coverage}.")


def check_subsamples():
    # Reveal s of 99 calibration scores uniformly. The test rank remains uniform
    # over the other 100-s ranks. At worst all possible revealed ranks are hits.
    floors = [Fraction(max(90 - s, 0), 100 - s) for s in range(100)]
    assert floors[9] == Fraction(81, 91)
    for percent, expected in [(89, 9), (90, 0)]:
        limit = max(s for s, p in enumerate(floors) if p >= Fraction(percent, 100))
        assert limit == expected
        print(f"The {percent}% coverage floor permits a uniform subsample of up to {limit} of 99.")


if __name__ == "__main__":
    check_ranks()
    check_selection()
    check_subsamples()

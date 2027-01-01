"""Exact conditional-rank sum for the two-group baseLCP example.

Threshold arithmetic uses fractions; binomial masses use a mode-centered
floating-point recurrence. Run with Python 3, no external dependencies.
"""
from fractions import Fraction as F
from math import ceil, isclose


def coverage(n, alpha=F(1, 10), rho=F(1, 2), q=F(3, 40)):
    p = 1 - q
    c = 1 - alpha
    mode = int((n + 1) * p)
    prob = [0.0] * (n + 1)
    prob[mode] = 1.0
    for m in range(mode, 0, -1):
        prob[m - 1] = prob[m] * m / (n - m + 1) * float(q / p)
    for m in range(mode, n):
        prob[m + 1] = prob[m] * (n - m) / (m + 1) * float(p / q)
    norm = sum(prob)
    a = b = 0.0
    for m, mass in enumerate(prob):
        ell = n - m
        ta = c * (1 + m + rho * ell)
        tb = c * (1 + ell + rho * m)
        a += mass * min(F(1), F(ceil(ta), m + 1))
        b += mass * max(F(0), min(F(1), F(ceil(tb - rho * m), ell + 1)))
    a, b = a / norm, b / norm
    return a, b, float(p) * a + float(q) * b


if __name__ == "__main__":
    print("n        A         B         marginal")
    for n in (20, 50, 100, 200, 500, 1000, 2000, 5000):
        print(f"{n:5d}    " + "  ".join(f"{x:.8f}" for x in coverage(n)))
    assert coverage(200)[2] < 0.9
    assert abs(coverage(5000)[2] - 0.8875) < 0.001
    # Uniform weighting is ordinary split conformal, independent of grouping.
    for n in (20, 50, 100, 200):
        assert isclose(coverage(n, rho=F(1))[2], ceil(F(9, 10) * (n + 1)) / (n + 1))

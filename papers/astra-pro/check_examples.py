"""Reproduce the population examples with Python 3.9+ and no dependencies."""

from math import fsum, isclose, log, sqrt
from statistics import NormalDist

normal = NormalDist()
alpha = 0.10


def coverage(z):
    """Coverage for a half-width of z standard deviations."""
    return 2 * normal.cdf(z) - 1


def interval_score(z):
    """Expected central interval score in units of the standard deviation."""
    # Each tail contributes E[(Z - z)_+] to the mean distance outside.
    return 2 * z + 4 / alpha * (normal.pdf(z) - z * normal.cdf(-z))


def gaussian_example():
    # Let a and b be the calm and stressed half-widths in standard deviations.
    # Equal boundary densities require phi(a) = phi(b) / 10.
    lo, hi = 0.0, 4.0
    for _ in range(60):
        b = (lo + hi) / 2
        a = sqrt(b * b + 2 * log(10))
        if 0.9 * coverage(a) + 0.1 * coverage(b) < 1 - alpha:
            lo = b
        else:
            hi = b

    z = normal.inv_cdf(1 - alpha / 2)
    print("Gaussian example (calm, stressed)")
    cases = [
        ("Density cutoff", a, b, 4.596393, 14.822368),
        ("Standardized", z, z, 6.250444, 7.838309),
    ]
    for name, calm, stress, expected_width, expected_score in cases:
        p, q = coverage(calm), coverage(stress)
        width = 2 * (0.9 * calm + 0.1 * 10 * stress)
        score = 0.9 * interval_score(calm) + 0.1 * 10 * interval_score(stress)
        assert isclose(0.9 * p + 0.1 * q, 1 - alpha)
        assert isclose(width, expected_width, abs_tol=1e-6)
        assert isclose(score, expected_score, abs_tol=1e-6)
        print(f"{name:15} half-widths ({calm:.6f}, {10 * stress:.6f})  "
              f"coverage ({p:.4%}, {q:.4%})  width {width:.6f}  score {score:.6f}")


def pit_example():
    # Conditional CDFs for densities 2u and 2(1-u) on the unit interval.
    cdfs = (lambda u: u**2, lambda u: 2 * u - u**2)
    for i in range(101):
        p = i / 100
        assert isclose(sum(F(p) for F in cdfs) / 2, p)
        for F in cdfs:
            assert isclose(F((1 + p) / 2) - F((1 - p) / 2), p)

    print("Pooled PIT and conditional central coverage verified on a 1% grid.")
    # Midpoint quadrature avoids evaluating log(0) at either endpoint.
    n = 100_000
    densities = (lambda u: 2 * u, lambda u: 2 * (1 - u))
    for F, density, target in zip(cdfs, densities, (0.75, 0.25)):
        prob = 1 - F(0.5)
        values = (density((i + 0.5) / n) for i in range(n))
        gap = fsum(v * log(v) for v in values) / n
        assert isclose(prob, target)
        assert isclose(gap, log(2) - 0.5, abs_tol=1e-9)
        print(f"P(U > 1/2) = {prob:.2f}  log score gap {gap:.9f} nats")


if __name__ == "__main__":
    gaussian_example()
    pit_example()

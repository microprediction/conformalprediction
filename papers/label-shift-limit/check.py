"""Numerical checks for label-shift-limit.tex. Needs numpy. Takes a few seconds.

Source Y ~ N(0,1), ratio r(y) = exp(b*y), normalized rho(y) = exp(b*y - b^2/2), target N(b,1).
1. Exact weighted conformal must obey the lower bound of Theorem 1 at every y.
2. The calibration-only rule must obey Proposition 2. Prints the rows of Table 1.
"""
import numpy as np

A = 0.1
rng = np.random.default_rng(0)


def rho(y, b):
    return np.exp(b * y - b * b / 2)


def exact_wcp_accepts(Y, W, y, b, score):
    w = rho(y, b)
    return (W * (score(Y) >= score(y))).sum(1) + w > A * (W.sum(1) + w)


SCORES = (("|y|", np.abs), ("y", lambda v: v), ("-y", lambda v: -v))

for n, b in ((50, 1.0), (300, 1.0), (300, 0.5)):
    Y = rng.standard_normal((4000, n)); W = rho(Y, b)
    for _name, s in SCORES:
        for y in np.linspace(-5, 25, 31):
            p = exact_wcp_accepts(Y, W, y, b, s).mean()
            assert p >= 1 - A - 2 * np.sqrt(A * n / rho(y, b)) - 0.02, (n, b, y, p)
print("Theorem 1 bound respected by exact weighted conformal")

for n, b in ((50, 0.5), (50, 1.0), (300, 0.5), (300, 1.0), (300, 1.5)):
    hit = {k: 0 for k, _s in SCORES}; share = 0.0; R = 40000; B = 4000
    for _ in range(R // B):
        Y = rng.standard_normal((B, n)); W = rho(Y, b)
        yt = rng.standard_normal(B) + b; wt = rho(yt, b)
        share += (np.maximum(W.max(1), wt) / (W.sum(1) + wt)).sum()
        for k, s in SCORES:
            o = np.argsort(s(Y), 1)
            cw = np.cumsum(np.take_along_axis(W, o, 1), 1)
            i = (cw < (1 - A) * cw[:, -1:]).sum(1)
            q = np.take_along_axis(s(Y), o, 1)[np.arange(B), i]
            hit[k] += (s(yt) <= q).sum()
    g = 1 - A - (1 - A) * share / R
    cov = [hit[k] / R for k, _s in SCORES]
    assert min(cov) >= g - 0.005, (n, b, cov, g)
    print(f"{n} & {b} & {g:.3f} & " + " & ".join(f"{c:.3f}" for c in cov) + r"\\")

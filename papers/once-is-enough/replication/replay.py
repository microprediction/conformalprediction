"""Evaluate the smooth corrections in the final sections of Once Is Enough.

Run python replay.py. To use fresh arrays from PR 259 instead, pass the
replication/data directory as the first argument. Requires NumPy and SciPy.
"""
from pathlib import Path
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent


def moment(s, u):
    return np.clip(3 * (s * (1 - 2 * u)).mean(axis=-1, keepdims=True), -.99, .99)


def gain(a, s, u):
    """Log density ratio. The original density cancels."""
    return np.log1p(s * a * (1 - 2 * u))


def crps_gain(a, s, u):
    """Base minus adjusted CRPS on the original percentile scale."""
    return s * a * (1/6 - u**2 + 2*u**3/3) - a**2/30


def project(pair, s, selected):
    # The pair contains the CDF values at the recorded observations.
    # Use selected columns to fit and all columns to evaluate.
    g = (pair[0] + pair[1]) / 2
    a = moment(s[:, selected], g[:, selected])
    h = a * g * (1 - g)
    return (g + h, g - h), a


def logistic_fit(s, u):
    # The score equation is mean(expit(s*logit(u) + c)) = 1/2.
    # Log odds at the endpoints are +/- infinity, with finite expit.
    return signed_offset(s * logit(u))


def signed_offset(z):
    lo = np.full((len(z), 1), -50.)
    hi = -lo
    assert (expit(z + lo).mean(axis=1) < .5).all()
    assert (expit(z + hi).mean(axis=1) > .5).all()
    for _ in range(55):
        b = (lo + hi) / 2
        high = expit(z + b).mean(axis=1, keepdims=True) > .5
        hi = np.where(high, b, hi)
        lo = np.where(high, lo, b)
    return b


def report(label, name, values):
    wins = int((values.mean(axis=1) > 0).sum())
    print(f'{label:8s} {name:34s} {values.mean():+.8f}   {wins:3d}/{len(values)}')
    return values.mean(), wins


def experiment(label, z, holdout):
    # Time increases across columns. Fix the state from the unadjusted model.
    assert np.isfinite(z).all() and ((z >= 0) & (z <= 1)).all()
    s = np.where(z[:, :-1] > .5, 1., -1.)
    u = z[:, 1:]
    pre = slice(None, -holdout)
    test = slice(-holdout, None)
    t, x = s[:, pre], u[:, pre]
    v, y = s[:, test], u[:, test]
    assert (x.shape[1], y.shape[1]) in [(17519, 17520), (447, 48)]

    a0 = moment(np.ones_like(x), x)
    report(label, 'Ignoring the state', gain(a0, 1, y))
    one, a = project((u, u), s, pre)
    single = report(label, 'Quadratic, one fit', gain(a, v, y))
    print('  Mean CRPS reduction on PIT scale', crps_gain(a, v, y).mean())

    pair = (u, u)
    for _ in range(100):
        pair, b = project(pair, s, pre)
    np.testing.assert_allclose(pair, one, rtol=0, atol=2e-14)
    np.testing.assert_allclose(b, a, rtol=0, atol=2e-14)
    many = report(label, 'Quadratic, 100 replacements', gain(b, v, y))
    np.testing.assert_allclose(single, many, rtol=0, atol=2e-14)

    # Also check replacement on genuinely different samples.
    even = slice(None, -holdout, 2)
    earlier, _ = project((u, u), s, even)
    both, _ = project(earlier, s, pre)
    np.testing.assert_allclose(both, one, rtol=0, atol=2e-14)

    # Direct iteration, same sample. Accumulate log Jacobians at test points.
    updated = u.copy()
    total = np.zeros_like(y)
    for _ in range(100):
        c = moment(t, updated[:, pre])
        total += gain(c, v, updated[:, test])
        updated += s * c * updated * (1 - updated)
    report(label, 'Quadratic, 100 direct fits', total)

    c = logistic_fit(t, x)
    d = logistic_fit(t[:, ::2], x[:, ::2])
    residual = logistic_fit(t, expit(logit(x) + t * d))
    np.testing.assert_allclose(c, d + residual, atol=2e-13, rtol=0)
    report(label, 'Proportional odds', v*c - 2*np.log1p(np.expm1(v*c)*y))

    # Keep signed log odds throughout. The incoming values are the entire
    # state for the next fit. The raw forecast below serves only as a control.
    signed = s * logit(u)
    for j in range(100):
        train = signed[:,pre]
        selected = (train[:,::2], train[:,1::2], train, train)[j%4]
        signed = signed + signed_offset(selected)
    delta = abs(expit(v*signed[:,test])-expit(logit(y)+v*c))
    print(label, '100 log-odds replacements, maximum test CDF discrepancy',delta.max())
    assert delta.max()<1e-12

    # A different experiment. Estimate at each date using only earlier pairs.
    for n in (15, 240):
        def past(arr):
            return sliding_window_view(arr, n, axis=1)[:, -holdout-1:-1]
        np.testing.assert_array_equal(past(u)[:, 0], x[:, -n:])
        rolling = moment(past(s), past(u))[:, :, 0]
        report(label, f'Quadratic, previous {n} pairs', gain(rolling, v, y))


def check_algebra():
    # Exact-on-polynomials quadrature, split at the observation.
    q, w = np.polynomial.legendre.leggauss(5)
    for u in (.03, .4, .72, .97):
        for a in (-.98, .35, .73):
            for s in (-1, 1):
                total = 0.
                for lo, hi, jump in ((0, u, 0), (u, 1, 1)):
                    z = (q + 1) * (hi - lo) / 2 + lo
                    adjusted = z + s*a*z*(1-z)
                    total += (hi-lo) * np.dot(w, (z-jump)**2-(adjusted-jump)**2)/2
                assert abs(total - crps_gain(a, s, u)) < 1e-14
    for a in (-.8, 0., .55):
        # The two signs give the same first and second moments of 3s(1-2U).
        for s in (-1, 1):
            prob = w * (1 - s*a*q) / 2
            z = -3*s*q
            assert abs(prob @ z - a) < 1e-14
            assert abs(prob @ ((z-a)**2) - (3-a*a)) < 1e-14


if __name__ == '__main__':
    check_algebra()
    if len(sys.argv) == 2:
        data = Path(sys.argv[1])
        victoria = np.load(data / 'victoria.npz')['u']
        m4 = np.load(data / 'm4.npz')['u']
    else:
        data = np.load(HERE / 'percentiles.npz')
        victoria, m4 = data['victoria'], data['m4']
    assert victoria.shape == (35040,) and m4.shape == (414, 496)
    experiment('Victoria', victoria[None, :], 17520)
    experiment('M4', m4, 48)

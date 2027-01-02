"""Rolling split-conformal recalibration, its exact noise by simulation, and the quantile helpers."""
import numpy as np

T, WINDOWS = 64, (64, 128, 256, 500)                       # scored steps; calibration windows
L21 = np.array([.01, .05] + [round(.1 + .05 * i, 2) for i in range(17)] + [.95, .99])
LEVELS = {21: L21, 9: np.arange(1, 10) / 10, 5: np.array([.05, .25, .5, .75, .95]), 3: np.array([.1, .5, .9])}


def recalibrated_edges(h, L):
    """Rows of h are sorted past transforms. Empirical quantiles at ranks (w+1)L, interpolated, with 0 and 1 added."""
    w = h.shape[1]; pos = np.clip(L * (w + 1) - 1, 0, w - 1); lo = np.minimum(np.floor(pos + 1e-9).astype(int), w - 2)
    a = h[:, lo] + (pos - lo) * (h[:, lo + 1] - h[:, lo])
    a = np.maximum.accumulate(np.clip(a, 1e-9, 1 - 1e-9), 1) + np.arange(len(L)) * 1e-12
    return np.minimum(np.c_[np.zeros(len(a)), a, np.ones(len(a))], 1)


def noise(w, L, reps=60000, seed=0):
    """Calibration noise C for window w and levels L, for uniform transforms. Uses no data."""
    rng = np.random.default_rng([seed, w, len(L)]); d = np.diff(np.r_[0, L, 1]); s = 0
    for _ in range(reps // 5000):
        p = np.maximum(np.diff(recalibrated_edges(np.sort(rng.random((5000, w)), 1), L), axis=1), 1e-300)
        s += (p * np.log(p / d)).sum(1).mean()
    return s / (reps // 5000)


def pit_logpdf(q, y):
    """Transform and log density of a Gaussian-kernel law on the 21 issued quantiles."""
    from scipy.special import logsumexp, ndtr
    w = (np.r_[L21[1:], 1] - np.r_[0, L21[:-1]]) / 2; w = w / w.sum()
    bw = np.maximum(.5 * np.abs(np.column_stack([q[:, 1] - q[:, 0], (q[:, 2:] - q[:, :-2]) / 2, q[:, -1] - q[:, -2]])), 1e-9)
    z = (y[:, None] - q) / bw
    return np.clip((ndtr(z) * w).sum(1), 1e-9, 1 - 1e-9), logsumexp(-.5 * z * z - np.log(bw) - .5 * np.log(2 * np.pi) + np.log(w), axis=1)


DL = np.arange(1, 10) / 10


def q_loss(q, y): return np.maximum(DL * (y[:, None] - q), (DL - 1) * (y[:, None] - q)).mean(1)


def q_transform(a, x):
    a = a + np.arange(9) * 1e-12
    if x < a[0]: return .1 * np.exp(-.7 * (a[0] - x) / max(a[1] - a[0], 1e-12))
    if x > a[-1]: return 1 - .1 * np.exp(-.7 * (x - a[-1]) / max(a[-1] - a[-2], 1e-12))
    return np.interp(x, a, DL)


def q_inverse(a, u):
    a = a + np.arange(9) * 1e-12; r = np.interp(u, DL, a)
    r = np.where(u < .1, a[0] + np.log(np.maximum(u, 1e-9) / .1) * (a[1] - a[0]) / .7, r)
    return np.where(u > .9, a[-1] - np.log(np.maximum(1 - u, 1e-9) / .1) * (a[-1] - a[-2]) / .7, r)

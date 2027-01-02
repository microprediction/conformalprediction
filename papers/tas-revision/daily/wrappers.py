"""The daily study under four wrappers: rolling split, NexCP, ACI and a conformal PID controller.

    python wrappers.py STORE N   # writes wrappers.csv (per series) and wrapper_noise.csv (uniform transforms, no data)

The rules and constants are those of the public benchmark. Rolling split and NexCP read a window of the last w
transforms. ACI and PID start from the nominal levels w steps before the scored block and update online.

Four variants are run beside them, to measure what the benchmark's choices cost:
  rollb    rolling split with the benchmark's quantile position, numpy's quantile at L(w+1)/w for every level
  nexcpt   NexCP with the unit mass the published method places on the test point, at the upper end
  acii     ACI with each level's error read off the issued (sorted, clipped) threshold
  pidi     PID likewise
"""
import csv, os, sys
import numpy as np
from calib import L21 as L, WINDOWS, T, recalibrated_edges
from build_daily import transforms, DENSITY

HERE = os.path.dirname(os.path.abspath(__file__)); K = np.r_[0, L, 1]
GAMMA, RHO, KI, CSAT = 0.02, 0.99, 0.02, 4.0
METHODS = ('roll', 'nexcp', 'aci', 'pid', 'rollb', 'nexcpt', 'acii', 'pidi')


def issue(a):
    a = np.maximum.accumulate(np.clip(np.sort(a, 1), 1e-9, 1 - 1e-9), 1) + np.arange(a.shape[1]) * 1e-12
    return np.minimum(np.c_[np.zeros(len(a)), a, np.ones(len(a))], 1)


def nexcp_levels(h, test_mass=0.0):
    w = h.shape[1]; o = np.argsort(h, 1); x = np.take_along_axis(h, o, 1); wt = (RHO ** np.arange(w)[::-1])[o]
    c = np.cumsum(wt, 1) / (wt.sum(1, keepdims=True) + test_mass); r = np.arange(len(h))[:, None]
    k = np.clip((c[:, :, None] < L).sum(1), 1, w - 1)
    v = x[r, k - 1] + (L - c[r, k - 1]) / (c[r, k] - c[r, k - 1]) * (x[r, k] - x[r, k - 1])
    v = np.where(L <= c[:, :1], x[:, :1], np.minimum(v, x[:, -1:]))
    return np.where(L > c[:, -1:], 1.0, v)                       # levels the past weights do not reach fall on the test point's mass


def bench_levels(h):
    w = h.shape[1]; return np.quantile(h, np.clip(L * (w + 1) / w, 0, 1), axis=1).T


def gains(U, P, method, w):
    """Mean change in log score over the last T steps of each row of U (transforms) with base log densities P."""
    n = U.shape[1]; r = np.arange(len(U)); g = np.zeros(len(U)); a = np.tile(L, (len(U), 1)); integ = np.zeros_like(a); online = method in ('aci', 'pid', 'acii', 'pidi')
    for t in range(n - T - w if online else n - T, n):
        h = U[:, t-w:t]
        if t >= n - T:
            if method == 'roll': e = recalibrated_edges(np.sort(h, 1), L)
            else: e = issue(nexcp_levels(h) if method == 'nexcp' else nexcp_levels(h, 1.0) if method == 'nexcpt' else bench_levels(h) if method == 'rollb' else a)
            j = np.clip((e < U[:, t, None]).sum(1) - 1, 0, len(L))             # bins are closed on the right, as in the text
            g += np.log((K[j+1] - K[j]) / np.maximum(e[r, j+1] - e[r, j], 1e-300))   # the base log density cancels from the gain
        if online:
            thr = issue(a)[:, 1:-1] if method in ('acii', 'pidi') else a
            err = (U[:, t, None] <= thr).astype(float); a = a + GAMMA * (L - err)
            if method in ('pid', 'pidi'):
                integ += L - err; a = a + KI * np.tanh(integ / (CSAT * np.sqrt(t - (n - T - w) + 1)))
    return g / T


if __name__ == '__main__':
    S, N = sys.argv[1], int(sys.argv[2]); rng = np.random.default_rng(0)
    with open(f'{HERE}/wrapper_noise.csv', 'w', newline='') as f:
        o = csv.writer(f); o.writerow(['wrapper', 'window', 'noise', 'se'])
        for m in METHODS:
            for w in WINDOWS:
                g = np.concatenate([gains(rng.random((500, w + T)), np.zeros((500, w + T)), m, w) for _ in range(6)])
                o.writerow([m, w, f'{-g.mean():.5f}', f'{g.std(ddof=1) / len(g) ** .5:.5f}'])
    with open(f'{HERE}/wrappers.csv', 'w', newline='') as f:
        o = csv.writer(f); o.writerow(['model', 'series', 'wrapper', 'window', 'gain'])
        for model in DENSITY:
            ids, U = transforms(S, N, model); P = np.zeros_like(U)
            for m in METHODS:
                for w in WINDOWS:
                    for i, v in zip(ids, gains(U, P, m, w)): o.writerow([model, i, m, w, f'{v:.5f}'])
    print('written')

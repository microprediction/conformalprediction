"""The daily study under four wrappers: rolling split, NexCP, ACI and a conformal PID controller.

    python wrappers.py STORE     # writes wrappers.csv (per series) and wrapper_noise.csv (uniform transforms, no data)

The rules and constants are those of the public benchmark. Rolling split and NexCP read a window of the last w
transforms. ACI and PID start from the nominal levels w steps before the scored block and update online.
"""
import csv, os, sys
import numpy as np
from calib import L21 as L, WINDOWS, T, recalibrated_edges, pit_logpdf

HERE = os.path.dirname(os.path.abspath(__file__)); K = np.r_[0, L, 1]
GAMMA, RHO, KI, CSAT = 0.02, 0.99, 0.02, 4.0
METHODS = ('roll', 'nexcp', 'aci', 'pid')


def issue(a):
    a = np.maximum.accumulate(np.clip(np.sort(a, 1), 1e-9, 1 - 1e-9), 1) + np.arange(a.shape[1]) * 1e-12
    return np.minimum(np.c_[np.zeros(len(a)), a, np.ones(len(a))], 1)


def nexcp_levels(h):
    w = h.shape[1]; o = np.argsort(h, 1); x = np.take_along_axis(h, o, 1); wt = (RHO ** np.arange(w)[::-1])[o]
    c = np.cumsum(wt, 1) / wt.sum(1, keepdims=True); r = np.arange(len(h))[:, None]
    k = np.clip((c[:, :, None] < L).sum(1), 1, w - 1)
    v = x[r, k - 1] + (L - c[r, k - 1]) / (c[r, k] - c[r, k - 1]) * (x[r, k] - x[r, k - 1])
    return np.where(L <= c[:, :1], x[:, :1], np.minimum(v, x[:, -1:]))


def gains(U, P, method, w):
    """Mean change in log score over the last T steps of each row of U (transforms) with base log densities P."""
    n = U.shape[1]; r = np.arange(len(U)); g = np.zeros(len(U)); a = np.tile(L, (len(U), 1)); integ = np.zeros_like(a)
    for t in range(n - T - w if method in ('aci', 'pid') else n - T, n):
        if t >= n - T:
            e = recalibrated_edges(np.sort(U[:, t-w:t], 1), L) if method == 'roll' else issue(nexcp_levels(U[:, t-w:t]) if method == 'nexcp' else a)
            j = np.clip((e <= U[:, t, None]).sum(1) - 1, 0, len(L))
            h = np.log((K[j+1] - K[j]) / np.maximum(e[r, j+1] - e[r, j], 1e-300)); g += np.maximum(P[:, t] + h, -20) - np.maximum(P[:, t], -20)
        if method in ('aci', 'pid'):
            err = (U[:, t, None] <= a).astype(float); a = a + GAMMA * (L - err)
            if method == 'pid':
                integ += L - err; a = a + KI * np.tanh(integ / (CSAT * np.sqrt(t - (n - T - w) + 1)))
    return g / T


def density(S, m):
    if m == 'laplace':
        z = np.load(f'{S}/lap.npz'); return z['ids'], z['u'][:, -564:], z['lp'][:, -564:]
    z = np.load(f'{S}/' + ('c2.npz' if m == 'chronos2' else f'f_{m}.npz')); q = z['q'][:, -564:]; y = z['y'][:, -564:]
    u, p = pit_logpdf(q.reshape(-1, 21), y.ravel()); return z['ids'], u.reshape(y.shape), p.reshape(y.shape)


if __name__ == '__main__':
    S = sys.argv[1]; rng = np.random.default_rng(0)
    with open(f'{HERE}/wrapper_noise.csv', 'w', newline='') as f:
        o = csv.writer(f); o.writerow(['wrapper', 'window', 'noise', 'se'])
        for m in METHODS:
            for w in WINDOWS:
                g = np.concatenate([gains(rng.random((500, w + T)), np.zeros((500, w + T)), m, w) for _ in range(6)])
                o.writerow([m, w, f'{-g.mean():.5f}', f'{g.std(ddof=1) / len(g) ** .5:.5f}'])
    with open(f'{HERE}/wrappers.csv', 'w', newline='') as f:
        o = csv.writer(f); o.writerow(['model', 'series', 'wrapper', 'window', 'gain'])
        for model in ('laplace', 'chronos2', 'timestral', 't0'):
            ids, U, P = density(S, model)
            for m in METHODS:
                for w in WINDOWS:
                    for i, v in zip(ids, gains(U, P, m, w)): o.writerow([model, i, m, w, f'{v:.5f}'])
    print('written')

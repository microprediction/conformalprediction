"""Per-series evidence for the daily economic study, from the stored one-step forecasts.

    python build_daily.py STORE N      # STORE/out/<model>.<N>.npz as written by forecast/forecast.py

noise.csv     change in log score (nats) under rolling recalibration, by model, series, number of levels and window, with
              the same figure when hits in a bin narrower than 1e-6 are scored as no change, and the number of such hits
clipped.csv   transforms at the clip 1e-9 or 1 - 1e-9, by model
coverage.csv  coverage of the central 90% interval before and after, 21 levels
deciles.csv   mean quantile loss over the nine deciles, tail rates, and the change (%) under rolling recalibration
plane.csv     coverage of the 10%-90% interval and quantile loss, before and after, for the coverage-score plane
Every forecast is scored on the last 64 changes of its series. Every model is checked to hold the same series, in
the same order, with the same targets.
"""
import csv, os, sys
import numpy as np
from calib import LEVELS, WINDOWS, T, recalibrated_edges, pit_logpdf, q_transform, q_inverse, q_loss, DL

HERE = os.path.dirname(os.path.abspath(__file__)); L21 = LEVELS[21]; DEC = [int(np.argmin(abs(L21 - d / 10))) for d in range(1, 10)]
DENSITY = ('laplace', 'chronos2', 'timestral', 't0'); QUANTILE = ('bolt', 'chronos2', 'chronos3', 'timestral', 'moirai2', 't0', 'tirex2', 'toto2')
_ref = {}


def store(S, N, m):
    """The assembled forecasts of one model, checked against the first model loaded."""
    z = np.load(f'{S}/out/{m}.{N}.npz'); ids = [str(i) for i in z['ids']]; y = z['y']
    assert len(ids) == N == len(set(ids)) and y.shape == (N, 564) and np.isfinite(y).all(), m
    if not _ref: _ref.update(ids=ids, y=y)
    assert ids == _ref['ids'], f'{m}: series differ from the panel'; assert np.array_equal(y, _ref['y']), f'{m}: targets differ from the panel'
    return z, ids, y


def transforms(S, N, m):
    """ids and the transform u of every stored change (N x 564)."""
    z, ids, y = store(S, N, m)
    if m == 'laplace': u = z['u']
    else:
        q = z['q']; assert q.shape == (N, 564, 21) and np.isfinite(q).all() and (np.diff(q, axis=2) >= 0).all(), m
        u = pit_logpdf(q.reshape(-1, 21), y.ravel())[0].reshape(y.shape)
    assert np.isfinite(u).all() and (u > 0).all() and (u < 1).all(), m
    return ids, u


def deciles(S, N, m):
    z, ids, y = store(S, N, m); q = z['q']; q = q[:, :, DEC] if q.shape[2] == 21 else q
    assert q.shape == (N, 564, 9) and np.isfinite(q).all() and (np.diff(q, axis=2) >= 0).all(), m
    return ids, y, q


def rolling(U, L, w):
    """Per series: gain in log score, the same with hits in a bin narrower than 1e-6 scored as no change, the number of
    such hits, and the coverage of the central 90% interval."""
    n = U.shape[1]; r = np.arange(len(U)); K = np.r_[0, L, 1]; g = np.zeros(len(U)); g0 = np.zeros(len(U)); c = np.zeros(len(U)); flat = np.zeros(len(U), int)
    for t in range(n - T, n):
        e = recalibrated_edges(np.sort(U[:, t-w:t], 1), L); x = U[:, t]
        j = np.clip((e < x[:, None]).sum(1) - 1, 0, len(L)); wd = e[r, j+1] - e[r, j]          # bins are closed on the right, as in the text
        h = np.log((K[j+1] - K[j]) / np.maximum(wd, 1e-300)); nar = wd < 1e-6                   # the base log density cancels from the gain
        g += h; g0 += np.where(nar, 0, h); flat += nar
        if len(L) == 21: c += (x > e[:, 2]) & (x <= e[:, 20])
    return g / T, g0 / T, flat, c / T


if __name__ == '__main__':
    S, N = sys.argv[1], int(sys.argv[2]); clip = {}
    with open(f'{HERE}/noise.csv', 'w', newline='') as a, open(f'{HERE}/coverage.csv', 'w', newline='') as b:
        A, B = csv.writer(a), csv.writer(b); A.writerow(['model', 'series', 'levels', 'window', 'gain', 'gain_narrow_zeroed', 'narrow_hits']); B.writerow(['model', 'series', 'raw', 'w128', 'w500'])
        for m in DENSITY:
            ids, U = transforms(S, N, m); n = U.shape[1]; cov = {'raw': ((U[:, n-T:] > .05) & (U[:, n-T:] <= .95)).mean(1)}
            ends = (U <= 1e-9) | (U >= 1 - 1e-9); clip[m] = (int(ends.sum()), int(ends[:, n-T:].sum()), U.size)
            for k, L in LEVELS.items():
                for w in WINDOWS:
                    g, g0, f, c = rolling(U, L, w)
                    for i in range(N): A.writerow([m, ids[i], k, w, f'{g[i]:.5f}', f'{g0[i]:.5f}', f[i]])
                    if k == 21 and w in (128, 500): cov[w] = c
            for i in range(N): B.writerow([m, ids[i]] + [f'{cov[k][i]:.5f}' for k in ('raw', 128, 500)])
    with open(f'{HERE}/clipped.csv', 'w', newline='') as f:
        o = csv.writer(f); o.writerow(['model', 'clipped_transforms', 'of_which_scored', 'transforms']); o.writerows([m, *v] for m, v in clip.items())
    with open(f'{HERE}/deciles.csv', 'w', newline='') as a, open(f'{HERE}/plane.csv', 'w', newline='') as b:
        A, B = csv.writer(a), csv.writer(b); A.writerow(['model', 'series', 'loss', 'below10', 'above90'] + [f'w{w}' for w in WINDOWS]); B.writerow(['model', 'series', 'state', 'coverage', 'loss'])
        differ = {}
        for m in QUANTILE:
            ids, Y, Q = deciles(S, N, m)
            for i, (y, q) in enumerate(zip(Y, Q)):
                n = len(y); u = np.array([q_transform(qq, v) for qq, v in zip(q, y)]); tt = range(n - T, n); base = q_loss(q[-T:], y[-T:]).mean(); row = []
                B.writerow([m, ids[i], 'raw', f'{np.mean((y[-T:] > q[-T:, 0]) & (y[-T:] <= q[-T:, 8])):.5f}', f'{base:.6g}'])   # coverage is read off the issued endpoints
                for w in WINDOWS:
                    lv = np.array([np.quantile(u[t-w:t], np.clip((DL * (w + 1) - 1) / (w - 1), 0, 1)) for t in tt]); qq = np.array([q_inverse(q[t], a) for t, a in zip(tt, lv)]); new = q_loss(qq, y[-T:]).mean(); inside = (y[-T:] > qq[:, 0]) & (y[-T:] <= qq[:, 8])
                    row.append(100 * (new / base - 1))
                    if w in (128, 500): B.writerow([m, ids[i], f'w{w}', f'{inside.mean():.5f}', f'{new:.6g}']); differ[m] = differ.get(m, 0) + int((inside != ((u[-T:] > lv[:, 0]) & (u[-T:] <= lv[:, 8]))).sum())
                A.writerow([m, ids[i], f'{base:.6g}', f'{(y[-T:] <= q[-T:, 0]).mean():.5f}', f'{(y[-T:] > q[-T:, 8]).mean():.5f}'] + [f'{v:.4f}' for v in row])
    print('recalibrated intervals where the endpoints and the transform disagree on coverage:', {k: v for k, v in differ.items() if v} or 'none')
    print('written')

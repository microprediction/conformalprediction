"""Per-series evidence for the daily economic study, from stored one-step forecasts.

    python build_daily.py STORE      # STORE holds the .npz files written by the scripts in forecast/

noise.csv     change in log score (nats) under rolling recalibration, by model, series, number of levels and window
coverage.csv  coverage of the central 90% interval before and after, 21 levels
deciles.csv   change in mean quantile loss (%) over the nine deciles, for every pretrained model
Every forecast is scored on the last 64 changes of its series.
"""
import csv, os, sys
import numpy as np
from calib import LEVELS, WINDOWS, T, recalibrated_edges, pit_logpdf, q_transform, q_inverse, q_loss

HERE = os.path.dirname(os.path.abspath(__file__)); S = sys.argv[1]
L21 = LEVELS[21]; DEC = [int(np.argmin(abs(L21 - d / 10))) for d in range(1, 10)]; DL = np.arange(1, 10) / 10
ids = [str(i) for i in np.load(f'{S}/c2.npz')['ids']]


def density(m):
    if m == 'laplace':
        z = np.load(f'{S}/lap.npz'); assert [str(i) for i in z['ids']] == ids; return z['u'][:, -564:], z['lp'][:, -564:]
    z = np.load(f'{S}/' + ('c2.npz' if m == 'chronos2' else f'f_{m}.npz')); q = z['q'][:, -564:]; y = z['y'][:, -564:]
    assert [str(i) for i in z['ids']] == ids[:len(y)]
    u, p = pit_logpdf(q.reshape(-1, 21), y.ravel()); return u.reshape(y.shape), p.reshape(y.shape)


def deciles(m):
    f = {'bolt': 'r_bolt', 'chronos3': 'r_c3', 'chronos2': 'c2'}.get(m, f'f_{m}')
    if not os.path.exists(f'{S}/{f}.npz'): return None
    z = np.load(f'{S}/{f}.npz')
    if m in ('bolt', 'chronos3'):   # stored flat, one id per forecast: check every block is one series, in the panel's order, with the panel's targets
        y = z['y'].reshape(-1, 564)[:100]; b = z['ids'].reshape(-1, 564)[:100]
        assert (b == b[:, :1]).all() and [str(i) for i in b[:, 0]] == ids[:100], f'{m}: series out of order'
        assert np.array_equal(y, np.load(f'{S}/c2.npz')['y'][:100, -564:]), f'{m}: targets differ from the panel'
        return y, z['q'].reshape(-1, 564, 9)[:100]
    assert [str(i) for i in z['ids'][:100]] == ids[:100]; q = z['q'][:100, -564:]
    return z['y'][:100, -564:], q[:, :, DEC] if q.shape[2] == 21 else q


if __name__ == '__main__':
    with open(f'{HERE}/noise.csv', 'w', newline='') as a, open(f'{HERE}/coverage.csv', 'w', newline='') as b:
        A, B = csv.writer(a), csv.writer(b); A.writerow(['model', 'series', 'levels', 'window', 'gain']); B.writerow(['model', 'series', 'raw', 'w128', 'w500'])
        for m in ('laplace', 'chronos2', 'timestral', 't0'):
            U, P = density(m); n = U.shape[1]; r = np.arange(len(U)); cov = {'raw': ((U[:, n-T:] > .05) & (U[:, n-T:] <= .95)).mean(1)}
            for k, L in LEVELS.items():
                K = np.r_[0, L, 1]
                for w in WINDOWS:
                    g = np.zeros(len(U)); c = np.zeros(len(U))
                    for t in range(n - T, n):
                        e = recalibrated_edges(np.sort(U[:, t-w:t], 1), L); x = U[:, t]; j = np.clip((e <= x[:, None]).sum(1) - 1, 0, len(L))
                        h = np.log((K[j+1] - K[j]) / np.maximum(e[r, j+1] - e[r, j], 1e-300)); g += h   # the base log density cancels from the gain
                        if k == 21: c += (x > e[:, 2]) & (x <= e[:, 20])
                    for i in range(len(U)): A.writerow([m, ids[i], k, w, f'{g[i]/T:.5f}'])
                    if k == 21 and w in (128, 500): cov[w] = c / T
            for i in range(len(U)): B.writerow([m, ids[i]] + [f'{cov[k][i]:.5f}' for k in ('raw', 128, 500)])
    with open(f'{HERE}/deciles.csv', 'w', newline='') as a:
        A = csv.writer(a); A.writerow(['model', 'series', 'loss', 'below10', 'above90'] + [f'w{w}' for w in WINDOWS])
        for m in ('bolt', 'chronos2', 'chronos3', 'timestral', 'moirai2', 't0', 'tirex2', 'toto2'):
            d = deciles(m)
            if d is None: print('missing', m); continue
            for i, (y, q) in enumerate(zip(*d)):
                n = len(y); u = np.array([q_transform(qq, v) for qq, v in zip(q, y)]); base = q_loss(q[-T:], y[-T:]).mean(); row = []
                for w in WINDOWS:
                    r = np.clip((DL * (w + 1) - 1) / (w - 1), 0, 1)
                    row.append(100 * (q_loss(np.array([q_inverse(q[t], np.quantile(u[t-w:t], r)) for t in range(n - T, n)]), y[-T:]).mean() / base - 1))
                A.writerow([m, ids[i], f'{base:.6g}', f'{(y[-T:] <= q[-T:, 0]).mean():.5f}', f'{(y[-T:] > q[-T:, 8]).mean():.5f}'] + [f'{v:.4f}' for v in row])
    print('written')

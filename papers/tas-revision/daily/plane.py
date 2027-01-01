"""Coordinates for the coverage-score plane: each forecaster before and after rolling split recalibration.

    python plane.py STORE      # writes plane.csv, one row per model, series and state (raw, w128, w500)

kind 'deciles': coverage of the 10%-90% interval and mean quantile loss over the nine deciles.
kind 'density': coverage of the 5%-95% interval and mean log score, for the forecasters that issue 21 quantiles or a density.
"""
import csv, os, sys
import numpy as np
from calib import LEVELS, T, recalibrated_edges, q_transform, q_inverse, q_loss, DL
from build_daily import density, deciles, ids

HERE = os.path.dirname(os.path.abspath(__file__)); L = LEVELS[21]; K = np.r_[0, L, 1]
with open(f'{HERE}/plane.csv', 'w', newline='') as f:
    o = csv.writer(f); o.writerow(['kind', 'model', 'series', 'state', 'coverage', 'score'])
    for m in ('bolt', 'chronos2', 'chronos3', 'timestral', 'moirai2', 't0', 'tirex2', 'toto2'):
        d = deciles(m)
        if d is None: continue
        for i, (y, q) in enumerate(zip(*d)):
            n = len(y); u = np.array([q_transform(a, v) for a, v in zip(q, y)]); tt = range(n - T, n)
            o.writerow(['deciles', m, ids[i], 'raw', f'{np.mean((u[-T:] > .1) & (u[-T:] <= .9)):.5f}', f'{q_loss(q[-T:], y[-T:]).mean():.6g}'])
            for w in (128, 500):
                lv = np.array([np.quantile(u[t-w:t], np.clip((DL * (w + 1) - 1) / (w - 1), 0, 1)) for t in tt])
                qq = np.array([q_inverse(q[t], a) for t, a in zip(tt, lv)])
                o.writerow(['deciles', m, ids[i], f'w{w}', f'{np.mean((u[-T:] > lv[:, 0]) & (u[-T:] <= lv[:, 8])):.5f}', f'{q_loss(qq, y[-T:]).mean():.6g}'])
    for m in ('laplace', 'chronos2', 'timestral', 't0'):
        U, P = density(m); U, P = U[:100], P[:100]; n = U.shape[1]; r = np.arange(len(U)); X = U[:, n-T:]
        out = {'raw': (((X > .05) & (X <= .95)).mean(1), np.maximum(P[:, n-T:], -20).mean(1))}
        for w in (128, 500):
            g = np.zeros(len(U)); c = np.zeros(len(U))
            for t in range(n - T, n):
                e = recalibrated_edges(np.sort(U[:, t-w:t], 1), L); x = U[:, t]; j = np.clip((e <= x[:, None]).sum(1) - 1, 0, len(L))
                g += np.maximum(P[:, t] + np.log((K[j+1] - K[j]) / np.maximum(e[r, j+1] - e[r, j], 1e-300)), -20); c += (x > e[:, 2]) & (x <= e[:, 20])
            out[f'w{w}'] = (c / T, g / T)
        for st, (c, g) in out.items():
            for i in range(len(U)): o.writerow(['density', m, ids[i], st, f'{c[i]:.5f}', f'{g[i]:.5f}'])
print('written')

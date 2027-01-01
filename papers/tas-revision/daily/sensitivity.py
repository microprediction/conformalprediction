"""Three sensitivity checks on the daily study.

    python sensitivity.py STORE RAW      # RAW holds the downloaded series, one csv each; writes sensitivity.csv

floor    the loss with and without the floor of -20 on log densities, and how often the floor binds
prefix   the loss on the series that also pass the distinct-values rule on the 64 changes before the stored forecasts
         (the study selects on the last 64), and the number of series whose transformation (log or plain differences)
         would differ if positivity were judged only on values before the stored forecasts
"""
import csv, os, sys
import numpy as np
from calib import LEVELS, WINDOWS, T, recalibrated_edges
from build_daily import density, ids

HERE = os.path.dirname(os.path.abspath(__file__)); RAW = sys.argv[2]; L = LEVELS[21]; K = np.r_[0, L, 1]
keep = []; differ = 0
for s in ids:
    v = []
    for r in list(csv.reader(open(f'{RAW}/{s}.csv')))[1:]:
        try: v.append(float(r[1]))
        except (ValueError, IndexError): pass
    v = np.array(v); full = (v > 0).all(); differ += full != (v[:-564] > 0).all(); c = np.diff(np.log(v)) if full else np.diff(v)
    keep.append(len(set(c[-564-64:-564].tolist())) >= 20)
keep = np.array(keep)
with open(f'{HERE}/sensitivity.csv', 'w', newline='') as f:
    o = csv.writer(f); o.writerow(['model', 'series', 'window', 'loss', 'loss_no_floor', 'floor_raw', 'floor_recalibrated', 'passes_prefix_rule', 'transform_differs_total'])
    for m in ('laplace', 'chronos2', 'timestral', 't0'):
        U, P = density(m); n = U.shape[1]; r = np.arange(len(U))
        for w in WINDOWS:
            gf = np.zeros(len(U)); gu = np.zeros(len(U)); a0 = np.zeros(len(U), int); a1 = np.zeros(len(U), int)
            for t in range(n - T, n):
                e = recalibrated_edges(np.sort(U[:, t-w:t], 1), L); x = U[:, t]; j = np.clip((e <= x[:, None]).sum(1) - 1, 0, len(L))
                h = np.log((K[j+1] - K[j]) / np.maximum(e[r, j+1] - e[r, j], 1e-300)); gf += np.maximum(P[:, t] + h, -20) - np.maximum(P[:, t], -20); gu += h
                a0 += P[:, t] < -20; a1 += P[:, t] + h < -20
            for i in range(len(U)): o.writerow([m, ids[i], w, f'{-gf[i]/T:.5f}', f'{-gu[i]/T:.5f}', a0[i], a1[i], int(keep[i]), differ])
print('written')

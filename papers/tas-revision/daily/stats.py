"""Every number the paper quotes from the daily study, recomputed from the csv files."""
import csv, os
from collections import defaultdict
import numpy as np
from calib import LEVELS, WINDOWS, noise
HERE = os.path.dirname(os.path.abspath(__file__)); NAMES = {'laplace': 'laplace', 'chronos2': 'Chronos-2', 'timestral': 'Timestral', 't0': 't0-gamma'}
rows = lambda f: list(csv.DictReader(open(f'{HERE}/{f}.csv')))
C = {(k, w): noise(w, L) for k, L in LEVELS.items() for w in WINDOWS}
LOSS = defaultdict(list)
for r in rows('noise'): LOSS[r['model'], int(r['levels']), int(r['window'])].append(-float(r['gain']))
LOSS = {k: np.array(v) for k, v in LOSS.items()}
se2 = lambda x: 2 * np.std(x, ddof=1) / len(x) ** .5


def slope(m, keys, reps=4000, seed=0):
    x = np.array([C[k] for k in keys]); M = np.stack([LOSS[(m,) + k] for k in keys], 1); rng = np.random.default_rng(seed)
    b = np.polyfit(x, M.mean(0), 1); B = [np.polyfit(x, M[rng.integers(0, len(M), len(M))].mean(0), 1)[0] for _ in range(reps)]
    return b[0], *np.percentile(B, [2.5, 97.5]), -b[1], np.corrcoef(x, M.mean(0))[0, 1] ** 2


if __name__ == '__main__':
    print('noise', {k: round(v, 4) for k, v in C.items()})
    for m in NAMES:
        print(m, len(LOSS[m, 21, 64]), 'loss', [f'{LOSS[m,21,w].mean():.3f}±{se2(LOSS[m,21,w]):.3f}' for w in WINDOWS], 'worse', [f'{(LOSS[m,21,w]>0).mean():.0%}' for w in WINDOWS])
        print('   slope 21', np.round(slope(m, [(21, w) for w in WINDOWS]), 3), 'all16', np.round(slope(m, list(C)), 3), 'levels@128', [round(LOSS[m,k,128].mean(), 3) for k in (3, 5, 9, 21)])
        c = [r for r in rows('coverage') if r['model'] == m]; a, b, d = (np.array([float(r[k]) for r in c]) for k in ('raw', 'w128', 'w500'))
        for w, z in ((128, b), (500, d)):
            i = abs(z - .9) < abs(a - .9); print('   cov', w, f'{a.mean():.3f}->{z.mean():.3f} improved {i.mean():.0%}, of those worse {(LOSS[m,21,w][i]>0).mean():.0%}')
    D = defaultdict(list)
    for r in rows('deciles'): D[r['model']].append(r)
    ref = np.array([float(r['loss']) for r in D['chronos2']])
    for m, v in D.items():
        g = lambda k: np.array([float(r[k]) for r in v]); print(m, len(v), f"rel {np.median(g('loss')/ref):.3f} out {g('below10').mean():.3f} {g('above90').mean():.3f}", {w: f"{g(f'w{w}').mean():+.2f}±{se2(g(f'w{w}')):.2f} ({(g(f'w{w}')<0).mean():.0%})" for w in (128, 500)})

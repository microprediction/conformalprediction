"""Every number the paper quotes from the daily study, recomputed from the csv files."""
import csv, os, re
from collections import defaultdict
import numpy as np
from calib import LEVELS, WINDOWS, noise
HERE = os.path.dirname(os.path.abspath(__file__)); NAMES = {'laplace': 'laplace', 'chronos2': 'Chronos-2', 'timestral': 'Timestral', 't0': 't0-gamma'}
FM = {'bolt': 'Chronos-Bolt', 'chronos2': 'Chronos-2', 'chronos3': 'Chronos-3', 'timestral': 'Timestral', 'moirai2': 'Moirai 2', 't0': 't0-gamma', 'tirex2': 'TiRex-2', 'toto2': 'Toto 2'}
rows = lambda f: list(csv.DictReader(open(f'{HERE}/{f}.csv')))
C = {(k, w): noise(w, L) for k, L in LEVELS.items() for w in WINDOWS}
LOSS, LOSS0, HITS, _ids = defaultdict(list), defaultdict(list), defaultdict(int), defaultdict(list)
for r in rows('noise'):
    k = (r['model'], int(r['levels']), int(r['window'])); LOSS[k].append(-float(r['gain'])); LOSS0[k].append(-float(r['gain_narrow_zeroed'])); HITS[k] += int(r['narrow_hits']); _ids[k].append(r['series'])
LOSS = {k: np.array(v) for k, v in LOSS.items()}; LOSS0 = {k: np.array(v) for k, v in LOSS0.items()}
IDS = _ids['laplace', 21, 64]; assert all(v == IDS for v in _ids.values()), 'series differ between models, levels or windows'
family = lambda s: re.match('[A-Z]*', s).group(0)[:6]          # the leading letters of the FRED identifier, at most six
FAM = np.array([family(s) for s in IDS]); FAMILIES = sorted(set(FAM)); BIG = ('NASDAQ', 'IHLIDX')
GROUP = {'NASDAQ': FAM == 'NASDAQ', 'IHLIDX': FAM == 'IHLIDX', 'other': ~np.isin(FAM, BIG)}
se2 = lambda x: 2 * np.std(x, ddof=1) / len(x) ** .5


def fit(x, M): b = np.polyfit(x, M.mean(0), 1); return b[0], np.corrcoef(x, M.mean(0))[0, 1] ** 2


def slope_of(x, M, cluster, reps=4000, seed=0):
    """Slope of mean loss on noise, a 95% interval from resampling whole families of series, and the squared correlation."""
    rng = np.random.default_rng(seed); u = sorted(set(cluster)); idx = [np.where(cluster == f)[0] for f in u]
    B = [fit(x, M[np.concatenate([idx[i] for i in rng.integers(0, len(u), len(u))])])[0] for _ in range(reps)]
    return (fit(x, M)[0], *np.percentile(B, [2.5, 97.5]), fit(x, M)[1])


def slope(m, keys, loss=None, sel=None):
    L = LOSS if loss is None else loss; sel = np.ones(len(IDS), bool) if sel is None else sel
    return slope_of(np.array([C[k] for k in keys]), np.stack([L[(m,) + k][sel] for k in keys], 1), FAM[sel])


K21 = [(21, w) for w in WINDOWS]

if __name__ == '__main__':
    print('noise', {k: round(float(v), 4) for k, v in C.items()}); print(len(IDS), 'series,', len(FAMILIES), 'families,', {g: int(s.sum()) for g, s in GROUP.items()})
    for m in NAMES:
        print(m, 'loss', [f'{LOSS[m,21,w].mean():.3f}±{se2(LOSS[m,21,w]):.3f}' for w in WINDOWS], 'worse', [f'{(LOSS[m,21,w]>0).mean():.0%}' for w in WINDOWS])
        print('   narrow hits', [HITS[m, 21, w] for w in WINDOWS], 'zeroed', [f'{LOSS0[m,21,w].mean():.3f}' for w in WINDOWS])
        print('   slope 21', np.round(slope(m, K21), 3), 'all16', np.round(slope(m, list(C)), 3), 'by group', {g: round(slope(m, K21, sel=s)[0], 2) for g, s in GROUP.items()})
        c = [r for r in rows('coverage') if r['model'] == m]; a, b, d = (np.array([float(r[k]) for r in c]) for k in ('raw', 'w128', 'w500'))
        for w, z in ((128, b), (500, d)):
            i = abs(z - .9) < abs(a - .9); print('   cov', w, f'{a.mean():.3f}->{z.mean():.3f} improved {i.mean():.0%}, of those worse {(LOSS[m,21,w][i]>0).mean():.0%}')
    D = defaultdict(list)
    for r in rows('deciles'): D[r['model']].append(r)
    for m, v in D.items():
        g = lambda k: np.array([float(r[k]) for r in v]); print(m, len(v), f"out {g('below10').mean():.3f} {g('above90').mean():.3f}", {w: f"{g(f'w{w}').mean():+.2f}±{se2(g(f'w{w}')):.2f} ({(g(f'w{w}')<0).mean():.0%})" for w in (128, 500)})

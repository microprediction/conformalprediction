"""The coverage-score plane with real forecasts: eight foundation models before and after rolling split recalibration.

    python fig_plane.py        # reads plane.csv, writes ../figures/fig_plane.pdf
"""
import csv, os
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {'bolt': 'Chronos-Bolt', 'chronos2': 'Chronos-2', 'chronos3': 'Chronos-3', 'timestral': 'Timestral', 'moirai2': 'Moirai 2', 't0': 't0-gamma',
         'tirex2': 'TiRex-2', 'toto2': 'Toto 2'}
OFFSET = {'bolt': (-6, -10, 'right'), 'chronos2': (-6, 5, 'right'), 'moirai2': (-7, 6, 'right'), 't0': (8, -10, 'left'), 'chronos3': (6, 7, 'right'), 'tirex2': (-4, 6, 'left')}


def points():
    """model -> state -> (coverage of the 10%-90% interval, quantile loss relative to raw Chronos-2, in percent)."""
    D = defaultdict(dict)
    for r in csv.DictReader(open(f'{HERE}/plane.csv')):
        if r['kind'] == 'deciles': D[r['model'], r['state']][r['series']] = (float(r['coverage']), float(r['score']))
    ref = {s: v[1] for s, v in D['chronos2', 'raw'].items()}; out = defaultdict(dict)
    for (m, st), v in D.items():
        out[m][st] = (100 * np.mean([x[0] for x in v.values()]), 100 * (np.exp(np.mean([np.log(x[1] / ref[s]) for s, x in v.items()])) - 1))
    return out


if __name__ == '__main__':
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    P = points(); fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True)
    for a, w in zip(ax, (128, 500)):
        a.axvline(80, color='#191919', lw=1); a.text(80.12, -8.55, 'nominal', fontsize=8.5, color='#666666', va='top')
        for m, p in P.items():
            (x0, y0), (x1, y1) = p['raw'], p[f'w{w}']
            a.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color='#257de0', lw=1.4, shrinkA=0, shrinkB=0, mutation_scale=11), zorder=3)
            a.plot([x0], [y0], 'o', color='#257de0', ms=5.5, mec='white', mew=.7, zorder=4)
            dx, dy, ha = OFFSET.get(m, (-7, 5, 'right'))
            a.annotate(NAMES[m], (x0, y0), xytext=(dx, dy), textcoords='offset points', ha=ha, fontsize=8.5, color='#191919')
        a.set(xlim=(74.2, 84.6), ylim=(2.4, -8.6), xlabel='coverage of the 80% interval (%)'); a.set_title(f'recalibrated from {w} past errors', fontsize=10, loc='left')
    ax[0].set_ylabel('quantile loss relative to Chronos-2 (%)'); ax[0].text(74.45, -8.5, '\u2191 better', fontsize=8.5, color='#666666', va='top')
    ax[1].text(84.4, 2.0, 'dot: as issued\narrowhead: after split conformal prediction', fontsize=8.5, color='#666666', ha='right', va='bottom')
    fig.tight_layout(); fig.savefig(os.path.join(HERE, '..', 'figures', 'fig_plane.pdf'))
    if 'PREVIEW' in os.environ: fig.savefig(os.path.join(os.environ['PREVIEW'], 'fig_plane.png'), dpi=130)

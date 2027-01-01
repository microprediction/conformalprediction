"""Measured loss against predicted calibration noise. Writes ../figures/fig_noise.pdf"""
import os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from stats import C, LOSS, NAMES, HERE, se2
from calib import WINDOWS
plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
STYLE = dict(zip(NAMES, [('#257de0', 'o'), ('#f47230', 's'), ('#00b894', '^'), ('#6a4ce2', 'D')]))
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.9))
for a, keys in zip(ax, ([(21, w) for w in WINDOWS], list(C))):
    a.plot([0, .15], [0, .15], color='#191919', lw=1); a.axhline(0, color='#bbbbbb', lw=.7, zorder=0)
    for i, (m, name) in enumerate(NAMES.items()):
        col, mk = STYLE[m]; two = a is ax[0]; x = [C[k] + (i - 1.5) * .0013 * two for k in keys]; y = [LOSS[(m,) + k].mean() for k in keys]
        if two: a.errorbar(x, y, [se2(LOSS[(m,) + k]) for k in keys], fmt='none', ecolor=col, lw=1)
        a.plot(x, y, mk, color=col, ms=6 if two else 5, mec='white', mew=.6, label=name, zorder=3)
    a.set(xlim=(0, .15), ylim=(-.022, .15), xlabel='predicted noise (nats)')
ax[0].set_ylabel('measured loss (nats)'); ax[0].set_title('21 levels', fontsize=10, loc='left'); ax[1].set_title('3, 5, 9 and 21 levels', fontsize=10, loc='left')
for w in WINDOWS: ax[0].text(.149 if w == 64 else C[21, w], -.019, '64 past errors' if w == 64 else f'{w}', ha='right' if w == 64 else 'center', fontsize=8.5, color='#666666')
ax[0].text(.085, .108, 'loss = noise', fontsize=8.5, rotation=38, ha='center', color='#191919'); ax[0].legend(frameon=False, loc='upper left', fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(HERE, '..', 'figures', 'fig_noise.pdf'))

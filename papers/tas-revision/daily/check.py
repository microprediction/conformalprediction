"""Recompute every number in Sections 4 and 5 and fail if the manuscript disagrees; test the two theorems by simulation.

    python check.py
"""
import csv, os, sys
import numpy as np
from scipy.special import digamma
from scipy.stats import spearmanr
from calib import LEVELS, WINDOWS, L21
from stats import C, LOSS, NAMES, HERE, rows, se2, slope
TEX = ' '.join(open(f'{HERE}/../marginally-useful.tex').read().split()); bad = []; n = 0


def want(s):
    global n; n += 1
    if ' '.join(s.split()) not in TEX: bad.append(s)


f3 = lambda v: f'{v:.3f}' if round(v, 3) else '0.000'
sg = lambda v, d: f'${v:+.{d}f}'
# Table: loss by window
for w in WINDOWS: want(f'{w} & ' .replace('64 &', '64  &') + f3(C[21, w]) + ' & ' + ' & '.join(f'${f3(LOSS[m, 21, w].mean())}\\pm{f3(se2(LOSS[m, 21, w]))}$' for m in NAMES))
S = {m: slope(m, [(21, w) for w in WINDOWS]) for m in NAMES}; A = {m: slope(m, list(C)) for m in NAMES}; v = list(S.values())
want(' & '.join(f'{s[0]:.2f}' for s in v)); want(' & '.join(f'({s[1]:.2f}, {s[2]:.2f})' for s in v))
assert all(s[1] < 1 < s[2] for s in v); want('slopes are {:.2f} to {:.2f}, and each interval contains one'.format(min(s[0] for s in v), max(s[0] for s in v)))
a = list(A.values()); want('slopes are {:.2f} to {:.2f}'.format(min(s[0] for s in a), max(s[0] for s in a))); want(f'squared correlation is at least {np.floor(min(s[4] for s in a)*100)/100:.2f} for every forecaster')
assert [m for m in NAMES if A[m][2] < 1] == ['laplace', 'chronos2', 't0'], [(m, A[m][1:3]) for m in NAMES]; want('For \\texttt{laplace}, Chronos-2 and t0-gamma the interval excludes one')
W = [(LOSS[m, 21, 128] > 0).mean() for m in NAMES]; want(f'{100*min(W):.0f}\\% to {100*max(W):.0f}\\% of series are made worse'); assert all(abs(LOSS[m, 21, 500].mean()) < se2(LOSS[m, 21, 500]) for m in NAMES)
want(f'from {f3(C[21,128])} to {f3(C[3,128])}, and it falls from {f3(LOSS["laplace",21,128].mean())} to {f3(LOSS["laplace",3,128].mean())}')
# Table: coverage
fell = []
for m, name in NAMES.items():
    c = [r for r in rows('coverage') if r['model'] == m]; r0, r1, r5 = (np.array([float(r[k]) for r in c]) for k in ('raw', 'w128', 'w500'))
    want(('\\texttt{laplace}' if m == 'laplace' else name) + ' & ' + ' & '.join(f'{100*z.mean():.1f}\\%' for z in (r0, r1, r5)) + ' & ' + ' & '.join(sg(-LOSS[m, 21, w].mean(), 3) + '$' for w in (128, 500)))
    i = abs(r1 - .9) < abs(r0 - .9); fell.append((LOSS[m, 21, 128][i] > 0).mean())
want(f'fell in {100*min(fell):.0f}\\% to {100*max(fell):.0f}\\%')
# Table: pretrained models
T = {'bolt': 'Chronos-Bolt', 'chronos2': 'Chronos-2', 'chronos3': 'Chronos-3', 'timestral': 'Timestral', 'moirai2': 'Moirai 2', 't0': 't0-gamma', 'tirex2': 'TiRex-2', 'toto2': 'Toto 2'}
D = {}; FMROWS = []
for r in rows('deciles'): D.setdefault(r['model'], []).append(r)
ref = np.array([float(r['loss']) for r in D['chronos2']])
for m, d in D.items():
    g = lambda k: np.array([float(r[k]) for r in d]); w1, w5 = g('w128'), g('w500')
    want(f"& {100*g('below10').mean():.1f}\\% & {100*g('above90').mean():.1f}\\% & {sg(w1.mean(),2)}\\pm{se2(w1):.2f}$\\% & {sg(w5.mean(),2)}\\pm{se2(w5):.2f}$\\% & {100*(w5<0).mean():.0f}\\% \\\\".replace('& ', T[m] + ' & ', 1)); FMROWS.append((T[m], D[m]))
    assert w1.mean() > se2(w1) and w5.mean() > -se2(w5), m
m128 = [np.mean([float(r['w128']) for r in d]) for d in D.values()]; want(f'{min(m128):.1f}\\% to {max(m128):.1f}\\%')
# benchmark panels
P = [r for r in csv.DictReader(open(f'{HERE}/panels.csv')) if r['wrapper'] == 'roll']; x = lambda R: spearmanr([float(r['strength_median']) for r in R], [float(r['gain_mean']) for r in R])[0]
want(f'${x(P):.2f}$, and ${x([r for r in P if "hourly" not in r["panel"]]):.2f}$ without the hourly set'); assert len(P) == 35
top = max(P, key=lambda r: float(r['gain_mean'])); print('largest gain', top['panel'], top['base'], top['gain_mean']); want(f"{float(top['gain_mean']):.2f} nats, goes to AutoARIMA")
for r in P:
    if r['base'] == 'laplace' and r['panel'] == 'daily-econ': want(f"{100*float(r['share_worse']):.0f}\\% of 2{{,}}042"); assert r['n'] == '2042'
    if r['base'] == 'laplace' and 'weekly' in r['panel']: want(f"${float(r['gain_mean']):.3f}\\pm{2*float(r['gain_se']):.3f}$")
# four wrappers
WN = {(r['wrapper'], int(r['window'])): float(r['noise']) for r in rows('wrapper_noise')}; WG = {}
for r in rows('wrappers'): WG.setdefault((r['model'], r['wrapper'], int(r['window'])), []).append(-float(r['gain']))
WG = {k: np.array(v) for k, v in WG.items()}
for m in ('roll', 'nexcp', 'aci', 'pid'):
    wr = lambda w: f'& {w} & {WN[m, w]:.3f} & ' + ' & '.join(f'{WG[d, m, w].mean():.3f}' for d in NAMES) + ' \\\\'
    want({'roll': 'rolling split', 'nexcp': 'NexCP', 'aci': 'ACI', 'pid': 'PID'}[m] + ' ' + wr(128) + ' ' + wr(500))
    assert all(abs(WG[d, 'roll', w].mean() - LOSS[d, 21, w].mean()) < 1e-4 for d in NAMES for w in WINDOWS)
kk = list(WN); xx = np.array([WN[k] for k in kk]); rg = np.random.default_rng(0); sl = []; r2 = []; ci = []
for d in NAMES:
    Mx = np.stack([WG[(d,) + k] for k in kk], 1); sl.append(np.polyfit(xx, Mx.mean(0), 1)[0]); r2.append(np.corrcoef(xx, Mx.mean(0))[0, 1] ** 2)
    ci.append(np.percentile([np.polyfit(xx, Mx[rg.integers(0, len(Mx), len(Mx))].mean(0), 1)[0] for _ in range(4000)], [2.5, 97.5]))
want('{:.2f}, {:.2f}, {:.2f} and {:.2f} for the four forecasters'.format(*sl)); want(f'at least {np.floor(min(r2)*100)/100:.2f}. The interval contains one for three'); want('For Chronos-2 it is ({:.2f}, {:.2f})'.format(*ci[1]))
assert [c[0] < 1 < c[1] for c in ci] == [True, False, True, True]
want(f"near {WN['nexcp', 500]:.2f} nats"); want(f"about {np.mean([WN['aci', w] for w in WINDOWS]):.2f} nats at every window"); want(f"PID pays {min(WN['pid', w] for w in WINDOWS):.2f} to {max(WN['pid', w] for w in WINDOWS):.2f}")
want(f"at least {100*min((WG[d, m, w] > 0).mean() for d in NAMES for m in ('nexcp', 'aci', 'pid') for w in WINDOWS):.0f}\\% of series worse")
# the plane
from fig_plane import points
PL = points(); mv = lambda w, i: [p[f'w{w}'][i] - p['raw'][i] for p in PL.values()]; raw = [p['raw'][1] for p in PL.values()]; end = [p['w500'][0] for p in PL.values()]
want(f'Coverage changes by up to {max(abs(v) for v in mv(500, 0)):.1f} points, and loss by at most {max(abs(v) for v in mv(500, 1)):.2f}\\%, against a spread of {max(raw) - min(raw):.1f}\\% between the models')
want(f'between {min(end):.1f}\\% and {max(end):.1f}\\% coverage'); assert max(end) < 80 and min(mv(128, 1)) > 0
want(f"{sum(abs(p['w128'][0] - 80) > abs(p['raw'][0] - 80) for p in PL.values())} of the eight end further"); assert len(PL) == 8
# sensitivity: floor and retrospective selection; tail rates on the scored block
SR = rows('sensitivity'); SG = {}
for r in SR: SG.setdefault((r['model'], int(r['window'])), []).append(r)
smean = lambda c, key, sel=lambda r: True: np.mean([float(r[c]) for r in SG[key] if sel(r)])
sdp = max(abs(smean('loss_no_floor', q) - smean('loss_no_floor', q, lambda r: r['passes_prefix_rule'] == '1')) for q in SG)
sid = {r['series']: r['passes_prefix_rule'] for r in SR}; sfail = sum(v == '0' for v in sid.values())
want(f"differ for {SR[0]['transform_differs_total']} series of {len(sid)}")
want(f'{sfail} would fail the distinct-values rule'); want(f'Without those {sfail}, no mean loss moves by more than {np.ceil(sdp*1000)/1000:.3f} nats')
assert all(abs(smean('loss_no_floor', (m, w)) - LOSS[m, 21, w].mean()) < 1e-4 for m in NAMES for w in WINDOWS)
PC = {}
for r in rows('plane'):
    if r['kind'] == 'deciles' and r['state'] == 'raw': PC[r['model'], r['series']] = float(r['coverage'])
assert all(abs(float(r['below10']) + float(r['above90']) + PC[r['model'], r['series']] - 1) < 1e-4 for r in rows('deciles')), 'tails and central coverage use different windows'
# column order of the tables with one column per forecaster, and a label-swap test of this check
for h in ('window & predicted noise & \\texttt{laplace} & Chronos-2 & Timestral & t0-gamma', 'wrapper & window & predicted noise & \\texttt{laplace} & Chronos-2 & Timestral & t0-gamma'): want(h)
assert len(FMROWS) == 8 and all(len(d) == 100 and len({r['series'] for r in d}) == 100 for _, d in FMROWS)
_keep, _n, _bad = TEX, n, list(bad); TEX = TEX.replace('Chronos-Bolt &', '@@ &').replace('Chronos-2 & 1', 'Chronos-Bolt & 1').replace('@@ &', 'Chronos-2 &')
g0 = lambda m, c: np.array([float(r[c]) for r in D[m]])
want(f"Chronos-2 & {100*g0('chronos2','below10').mean():.1f}\\% & {100*g0('chronos2','above90').mean():.1f}\\% & {sg(g0('chronos2','w128').mean(),2)}")
assert len(bad) == len(_bad) + 1, 'the check does not catch swapped model labels'; TEX, n, bad = _keep, _n, _bad
# interpolated quantiles: the noise under a skewed transform density p(u) = 2u, against the uniform figure
from calib import recalibrated_edges, LEVELS as _LV
_rg = np.random.default_rng(1); _d = np.diff(np.r_[0, _LV[21], 1]); _gap = []
for w in WINDOWS:
    _e = recalibrated_edges(np.sort(np.sqrt(_rg.random((40000, w))), 1), _LV[21]); _P = np.maximum(np.diff(_e ** 2, axis=1), 1e-300)
    _gap.append(abs((_P * np.log(_P / _d)).sum(1).mean() - C[21, w]))
print('noise under p(u)=2u minus uniform, by window', np.round(_gap, 5)); assert max(_gap) < .001; want('the noise is within 0.001 nats of the uniform figure at every window')
# quoted values of coverage errors, and the thresholds
kl = lambda c, t=.9: c * np.log(c / t) + (1 - c) * np.log((1 - c) / (1 - t))
for c in (.88, .85, .8): want(f'{kl(c):.3f}')
for k in (128, 500): want(f'{100*np.sqrt(.09/(k+1)):.1f}')
# Proposition (noise): closed form, simulation under a non-uniform p, and the bound on M
rng = np.random.default_rng(0); N = 200; tau = np.r_[0, np.arange(1, 10) / 10, 1]; d = np.diff(tau)
closed = (d * (digamma(N * d + 1) - digamma(N + 1) - np.log(d))).sum(); reps = 100000
V = rng.beta(2, 1.5, (reps // 10, N - 1)); V.sort(1); from scipy.stats import beta
b = np.c_[np.zeros(len(V)), V[:, (N * tau[1:-1]).round().astype(int) - 1], np.ones(len(V))]; p = np.diff(beta.cdf(b, 2, 1.5), axis=1)
sim = (p * np.log(p / d)).sum(1); print(f'noise: closed {closed:.5f}, simulated {sim.mean():.5f} ± {2*sim.std()/len(sim)**.5:.5f}, (K-1)/2N {9/2/N:.5f}'); assert abs(sim.mean() - closed) < 4 * sim.std() / len(sim) ** .5
M = (p * np.log(p / np.diff(b, axis=1))).sum(1).mean(); g = np.linspace(1e-6, 1 - 1e-6, 200001); q = beta.pdf(g, 2, 1.5); full = np.mean(np.where(q > 0, q * np.log(np.maximum(q, 1e-300)), 0)); assert 0 <= M <= full; print(f'repaired {M:.4f} <= KL {full:.4f}')
# Corollary (one standard error): 2N * gain should approach k^2 - 1
for t in (.9, .5):
    N = 10000; out = []
    for k in (0, 1, 2):
        c = t + k * np.sqrt(t * (1 - t) / N); q = rng.beta(t * N, N - t * N, 4000000); e = np.where(q <= c, q * t / c, t + (q - c) * (1 - t) / (1 - c)); out.append(2 * N * (q * np.log(t / e) + (1 - q) * np.log((1 - t) / (1 - e))).mean())
    print(f'level {t}: 2N x gain at 0, 1, 2 standard errors', np.round(out, 2), 'theory -1, 0, 3'); assert np.allclose(out, [-1, 0, 3], atol=.25)
# Exact break-even coverage error at the 90% level, in standard errors (text: 1.10 to 1.23 at N=130, 1.03 to 1.05 at N=2000)
from scipy import stats as _st, integrate as _in, optimize as _op
def _gain(c, N, t=.9):
    B = _st.beta(N * t, N - N * t)
    f = lambda P: B.pdf(P) * (P * np.log(t / (t * P / c if P <= c else 1 - (1 - t) * (1 - P) / (1 - c))) + (1 - P) * np.log((1 - t) / (1 - (t * P / c if P <= c else 1 - (1 - t) * (1 - P) / (1 - c)))))
    return _in.quad(f, 0, c, limit=200)[0] + _in.quad(f, c, 1, limit=200)[0]
for N, want in ((130, ('1.10', '1.23')), (2000, ('1.03', '1.05'))):
    se = np.sqrt(.09 / N); got = sorted(((_op.brentq(_gain, .9 + 1e-4, .99, args=(N,)) - .9) / se, (.9 - _op.brentq(_gain, .7, .9 - 1e-4, args=(N,))) / se))
    print(f'exact break-even at N={N}: {got[0]:.2f} and {got[1]:.2f} standard errors'); assert (f'{got[0]:.2f}', f'{got[1]:.2f}') == want
print(f'{n - len(bad)} of {n} quoted numbers agree'); [print('  NOT IN TEXT:', s) for s in bad]; sys.exit(bool(bad))

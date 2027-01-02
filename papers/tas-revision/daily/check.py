"""Recompute every number in Sections 4 and 5 and fail if the manuscript disagrees; test the two theorems by simulation.

    python check.py
"""
import csv, os, sys
import numpy as np
from scipy.special import digamma
from scipy.stats import spearmanr
from calib import LEVELS, WINDOWS, L21
from stats import C, LOSS, LOSS0, HITS, NAMES, FM, HERE, IDS, FAM, FAMILIES, GROUP, K21, rows, se2, slope, slope_of
TEX = ' '.join(open(f'{HERE}/../marginally-useful.tex').read().split()); bad = []; n = 0


def want(s):
    global n; n += 1
    if ' '.join(s.split()) not in TEX: bad.append(s)


f3 = lambda v: f'{v:.3f}' if round(v, 3) else '0.000'
sg = lambda v, d: f'${v + 0 if round(v, d) else 0:+.{d}f}'
NS = len(IDS); assert NS == 800
# the panel: manifest counts up to the last series used, and its families
MAN = list(csv.DictReader(open(f'{HERE}/forecast/panel_manifest.csv'))); sel = [i for i, r in enumerate(MAN) if r['status'] == 'selected']
assert [MAN[i]['series'] for i in sel[:NS]] == IDS, 'the scored series are not the first of the manifest'
seen = MAN[:sel[NS - 1] + 1]; cnt = lambda st: sum(r['status'] == st for r in seen); assert cnt('selected') == NS and cnt('download failed') == 0 and cnt('not needed') == 0
want(f"Of the first {format(len(seen), ',').replace(',', '{,}')} candidates, {NS} qualified, {cnt('short')} were too short, {cnt('fewer than 20 distinct')} failed the distinct-values rule and {cnt('nonpositive in block')} could not be continued in logarithms")
want(f"{int(GROUP['NASDAQ'].sum())} are Nasdaq indices and {int(GROUP['IHLIDX'].sum())} are Indeed job-postings indices. The other {int(GROUP['other'].sum())} come from {len(FAMILIES) - 2} families")
# Table: loss by window
for w in WINDOWS: want(f'{w} & ' .replace('64 &', '64  &') + f3(C[21, w]) + ' & ' + ' & '.join(f'${f3(LOSS[m, 21, w].mean())}\\pm{f3(se2(LOSS[m, 21, w]))}$' for m in NAMES))
S = {m: slope(m, K21) for m in NAMES}; A = {m: slope(m, list(C)) for m in NAMES}; v = list(S.values())
want(' & '.join(f'{s[0]:.2f}' for s in v)); want(' & '.join(f'({s[1]:.2f}, {s[2]:.2f})' for s in v))
assert all(s[1] < 1 < s[2] for s in v); want('slopes are {:.2f} to {:.2f}, and each interval contains one'.format(min(s[0] for s in v), max(s[0] for s in v)))
G = {g: [slope(m, K21, sel=q)[0] for m in NAMES] for g, q in GROUP.items()}; big = G['NASDAQ'] + G['IHLIDX']
want(f"slopes of {min(big):.2f} to {max(big):.2f}. On the other {int(GROUP['other'].sum())} series the slopes are {min(G['other']):.2f} to {max(G['other']):.2f}")
a = list(A.values()); want('slopes are {:.2f} to {:.2f}'.format(min(s[0] for s in a), max(s[0] for s in a))); want(f'squared correlation is at least {np.floor(min(s[3] for s in a)*100)/100:.2f} for every forecaster')
assert [m for m in NAMES if A[m][2] < 1] == ['laplace', 'chronos2', 't0'], [(m, A[m][1:3]) for m in NAMES]; want('For \\texttt{laplace}, Chronos-2 and t0-gamma the interval excludes one')
W = [(LOSS[m, 21, 128] > 0).mean() for m in NAMES]; want(f'{100*min(W):.0f}\\% to {100*max(W):.0f}\\% of series are made worse')
far = max(abs(LOSS[m, 21, 500].mean()) for m in NAMES); assert far < .02; want('within 0.02 nats of zero for every forecaster')
want(f'from {f3(C[21,128])} to {f3(C[3,128])}, and it falls from {f3(LOSS["laplace",21,128].mean())} to {f3(LOSS["laplace",3,128].mean())}')
# bins of almost no width
assert all(HITS[m, k, w] == 0 for m in ('laplace',) for k in LEVELS for w in WINDOWS); A0 = slope('t0', list(C), loss=LOSS0)
want(f"There are {HITS['t0', 21, 128]} such hits among its {NS * 64:,} scored changes".replace(',', '{,}'))
want(f"its loss at 128 is {f3(LOSS0['t0', 21, 128].mean())} in place of {f3(LOSS['t0', 21, 128].mean())}, and its slope over the sixteen combinations is {A0[0]:.2f} in place of {A['t0'][0]:.2f}")
oth = max(abs(LOSS0[m, 21, w].mean() - LOSS[m, 21, w].mean()) for m in ('chronos2', 'timestral') for w in WINDOWS); want(f'by at most {np.ceil(oth*1000)/1000:.3f} nats')
# Table: coverage
fell = []; toward = {}
for m, name in NAMES.items():
    c = [r for r in rows('coverage') if r['model'] == m]; assert [r['series'] for r in c] == IDS; r0, r1, r5 = (np.array([float(r[k]) for r in c]) for k in ('raw', 'w128', 'w500'))
    want(('\\texttt{laplace}' if m == 'laplace' else name) + ' & ' + ' & '.join(f'{100*z.mean():.1f}\\%' for z in (r0, r1, r5)) + ' & ' + ' & '.join(sg(-LOSS[m, 21, w].mean(), 3) + '$' for w in (128, 500)))
    i = abs(r1 - .9) < abs(r0 - .9); fell.append((LOSS[m, 21, 128][i] > 0).mean()); toward[m] = abs(r5.mean() - .9) < abs(r0.mean() - .9)
want(f'fell in {100*min(fell):.0f}\\% to {100*max(fell):.0f}\\%'); assert all(toward[m] for m in ('chronos2', 'timestral', 't0')) and all(LOSS[m, 21, 128].mean() > se2(LOSS[m, 21, 128]) for m in NAMES)
# Table: pretrained models
D = {}; FMROWS = []
for r in rows('deciles'): D.setdefault(r['model'], []).append(r)
assert list(D) == list(FM)
for m, d in D.items():
    g = lambda k: np.array([float(r[k]) for r in d]); w1, w5 = g('w128'), g('w500')
    want(f"& {100*g('below10').mean():.1f}\\% & {100*g('above90').mean():.1f}\\% & {sg(w1.mean(),2)}\\pm{se2(w1):.2f}$\\% & {sg(w5.mean(),2)}\\pm{se2(w5):.2f}$\\% & {100*(w5<0).mean():.0f}\\% \\\\".replace('& ', FM[m] + ' & ', 1)); FMROWS.append((m, d))
    assert w1.mean() > se2(w1), m; assert (w5.mean() < -se2(w5)) == (m == 'chronos3'), m
m128 = [np.mean([float(r['w128']) for r in d]) for d in D.values()]; want(f'{min(m128):.1f}\\% to {max(m128):.1f}\\%')
c3 = np.array([float(r['w500']) for r in D['chronos3']]); want(f'is helped by {-c3.mean():.2f}\\%')
mo = np.array([float(r['w500']) for r in D['moirai2']]); j = int(np.argmax(abs(mo))); assert D['moirai2'][j]['series'] == 'NASDAQOMRXTBILL' and mo[j] > 200
want(f'Without that series it is {sg(np.delete(mo, j).mean(), 2)}\\pm{se2(np.delete(mo, j)):.2f}$\\%')
# scored after the checkpoint was committed
BD = {r['series']: r['first_scored'] for r in rows('block_dates')}; CK = {r['model']: r for r in rows('checkpoints')}; assert set(BD) == set(IDS)
late = {m: np.array([BD[r['series']] > CK[m]['revision_committed'] for r in d]) for m, d in D.items()}
assert sorted(m for m in late if late[m].sum() >= 100) == ['chronos2', 'moirai2', 'tirex2', 'toto2'] and all(late[m].sum() < NS / 50 for m in ('bolt', 'chronos3', 'timestral', 't0'))
lg = lambda m: np.array([float(r['w128']) for r, q in zip(D[m], late[m]) if q])
want('on ' + ', '.join(str(int(late[m].sum())) for m in ('chronos2', 'moirai2', 'toto2')) + f" and {int(late['tirex2'].sum())} of the {NS} series")
want('the losses at 128 past errors are ' + ', '.join(f'{lg(m).mean():.2f}\\%' for m in ('chronos2', 'moirai2', 'toto2')) + f" and {lg('tirex2').mean():.2f}\\%"); assert all(lg(m).mean() > se2(lg(m)) for m in ('chronos2', 'moirai2', 'toto2', 'tirex2'))
# benchmark panels
P = [r for r in csv.DictReader(open(f'{HERE}/panels.csv')) if r['wrapper'] == 'roll']; x = lambda R: spearmanr([float(r['strength_median']) for r in R], [float(r['gain_mean']) for r in R])[0]
want(f'${x(P):.2f}$, and ${x([r for r in P if "hourly" not in r["panel"]]):.2f}$ without the hourly set'); assert len(P) == 35
xp = lambda p: x([r for r in P if r['panel'] == p]); assert all(len({r['n'] for r in P if r['panel'] == p}) == 1 for p in {r['panel'] for r in P})
want(f"${xp('monthly-econ'):.2f}$ on monthly series, ${xp('weekly-econ'):.2f}$ on weekly and ${xp('m4-hourly-econ'):.2f}$ on hourly"); want(f"(${xp('daily-econ'):.2f}$ and ${xp('daily-price'):.2f}$)")
top = max(P, key=lambda r: float(r['gain_mean'])); print('largest gain', top['panel'], top['base'], top['gain_mean']); want(f"{float(top['gain_mean']):.2f} nats, goes to AutoARIMA")
for r in P:
    if r['base'] == 'laplace' and r['panel'] == 'daily-econ': want(f"{100*float(r['share_worse']):.0f}\\% of {int(r['n']):,}".replace(',', '{,}')); assert all(float(q['strength_median']) <= 0 for q in P)
    if r['base'] == 'laplace' and 'weekly' in r['panel']: want(f"${float(r['gain_mean']):.3f}\\pm{2*float(r['gain_se']):.3f}$"); want(f"loses {-float(r['gain_median']):.3f} nats, and {100*float(r['share_worse']):.0f}\\% of them are made worse")
# four wrappers and their variants
WN = {(r['wrapper'], int(r['window'])): float(r['noise']) for r in rows('wrapper_noise')}; WG = {}
for r in rows('wrappers'): WG.setdefault((r['model'], r['wrapper'], int(r['window'])), []).append(-float(r['gain']))
WG = {k: np.array(v) for k, v in WG.items()}; MAIN = ('roll', 'nexcp', 'aci', 'pid')
for m in MAIN:
    wr = lambda w: f'& {w} & {WN[m, w]:.3f} & ' + ' & '.join(f'{WG[d, m, w].mean():.3f}' for d in NAMES) + ' \\\\'
    want({'roll': 'rolling split', 'nexcp': 'NexCP', 'aci': 'ACI', 'pid': 'PID'}[m] + ' ' + wr(128) + ' ' + wr(500))
    assert all(abs(WG[d, 'roll', w].mean() - LOSS[d, 21, w].mean()) < 1e-4 for d in NAMES for w in WINDOWS)
kk = [(m, w) for m in MAIN for w in WINDOWS]; xx = np.array([WN[k] for k in kk]); WS = [slope_of(xx, np.stack([WG[(d,) + k] for k in kk], 1), FAM) for d in NAMES]
want('{:.2f}, {:.2f}, {:.2f} and {:.2f} for the four forecasters'.format(*[s[0] for s in WS])); want(f'at least {np.floor(min(s[3] for s in WS)*100)/100:.2f}'); assert all(s[1] < 1 < s[2] for s in WS), [s[1:3] for s in WS]
want(f"near {WN['nexcp', 500]:.2f} nats"); want(f"about {np.mean([WN['aci', w] for w in WINDOWS]):.2f} nats at every window"); want(f"PID pays {min(WN['pid', w] for w in WINDOWS):.2f} to {max(WN['pid', w] for w in WINDOWS):.2f}")
want(f"at least {100*min((WG[d, m, w] > 0).mean() for d in NAMES for m in ('nexcp', 'aci', 'pid') for w in WINDOWS):.0f}\\% of series worse")
dv = lambda a, b: [WG[d, a, 128].mean() - WG[d, b, 128].mean() for d in NAMES]
want(f"changes the NexCP losses at 128 past errors by at most {np.ceil(max(abs(v) for v in dv('nexcpt', 'nexcp'))*1000)/1000:.3f} nats"); want(f"changes ACI by at most {np.ceil(max(abs(v) for v in dv('acii', 'aci'))*1000)/1000:.3f}")
assert min(dv('pidi', 'pid')) > 0; want(f"makes PID worse by {min(dv('pidi', 'pid')):.3f} to {max(dv('pidi', 'pid')):.3f}")
assert min(dv('rollb', 'roll')) > 0; want(f"its noise at 128 past errors is {WN['rollb', 128]:.3f} in place of {WN['roll', 128]:.3f}, and the losses are higher by {min(dv('rollb', 'roll')):.3f} to {max(dv('rollb', 'roll')):.3f} nats")
# the plane
from fig_plane import points
PL = points(); mv = lambda w, i: [p[f'w{w}'][i] - p['raw'][i] for p in PL.values()]; raw = [p['raw'][1] for p in PL.values()]; end = [p['w500'][0] for p in PL.values()]
want(f'Coverage changes by up to {max(abs(v) for v in mv(500, 0)):.1f} points, and loss by at most {max(abs(v) for v in mv(500, 1)):.2f}\\%, against a spread of {max(raw) - min(raw):.1f}\\% between the models')
want(f'between {min(end):.1f}\\% and {max(end):.1f}\\% coverage'); assert max(end) < 80 and min(mv(128, 1)) > 0
want(f"{sum(abs(p['w128'][0] - 80) > abs(p['raw'][0] - 80) for p in PL.values())} of the eight end further"); assert len(PL) == 8
PC = {(r['model'], r['series']): float(r['coverage']) for r in rows('plane') if r['state'] == 'raw'}
assert all(abs(float(r['below10']) + float(r['above90']) + PC[r['model'], r['series']] - 1) < 1e-4 for r in rows('deciles')), 'tails and central coverage use different windows'
# column order of the tables with one column per forecaster, and a label-swap test of this check
for h in ('window & predicted noise & \\texttt{laplace} & Chronos-2 & Timestral & t0-gamma', 'wrapper & window & predicted noise & \\texttt{laplace} & Chronos-2 & Timestral & t0-gamma'): want(h)
assert len(FMROWS) == 8 and all([r['series'] for r in d] == IDS for _, d in FMROWS)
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

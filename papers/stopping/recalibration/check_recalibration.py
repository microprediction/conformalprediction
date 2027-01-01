"""Recompute every number in the recalibration section and fail if stopping.tex disagrees.

    python check_recalibration.py

Reads panels.csv and chronos2_hourly.csv. Tests the calibration-noise formula against simulation for three
laws of the probability integral transform.
"""
import csv
import os

import numpy as np
from scipy.special import digamma
from scipy.stats import beta, rankdata, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = " ".join(open(os.path.join(HERE, "..", "stopping.tex")).read().split())
LEVELS = np.array([.01, .05] + [round(.1 + .05 * i, 2) for i in range(17)] + [.95, .99])
RNG = np.random.default_rng(1)


def need(text):
    assert " ".join(text.split()) in TEX, "not in stopping.tex: " + text


def formula(n, tau):
    d, N = np.diff(np.r_[0, tau, 1]), n + 1
    return float((d * (digamma(N * d + 1) - digamma(N + 1) - np.log(d))).sum())


def simulate(n, tau, a=1., b=1., reps=40000):
    """Mean gain, recovered R and noise C when the transforms are Beta(a, b), at interpolated ranks."""
    d, out = np.diff(np.r_[0, tau, 1]), []
    pos = np.clip(tau * (n + 1) - 1, 0, n - 1)
    lo = np.minimum(np.floor(pos + 1e-9).astype(int), n - 2)
    for _ in range(reps // 4000):
        u = np.sort(RNG.beta(a, b, (4000, n)), axis=1)
        q = u[:, lo] + (pos - lo) * (u[:, lo + 1] - u[:, lo])
        e = np.c_[np.zeros(4000), q, np.ones(4000)]
        w, P = np.diff(e, axis=1), np.diff(beta.cdf(e, a, b), axis=1)
        out.append(np.c_[(P * np.log(d / w)).sum(1), (P * np.log(P / w)).sum(1), (P * np.log(P / d)).sum(1)])
    out = np.concatenate(out)
    return out.mean(0), out.std(0) / len(out) ** .5


# Proposition (calibration noise): integer ranks, three laws, the same C
tau = np.arange(1, 20) / 20
for n in (59, 199):
    for a, b in ((1, 1), (.8, .8), (1.3, 1)):
        m, se = simulate(n, tau, a, b)
        x = np.linspace(1e-7, 1 - 1e-7, 400001)
        kl = np.trapezoid(beta.pdf(x, a, b) * beta.logpdf(x, a, b), x)
        assert abs(m[2] - formula(n, tau)) < 5 * se[2], (n, a, b, m, formula(n, tau))
        assert abs(m[0] - (m[1] - m[2])) < 1e-12 and -1e-9 <= m[1] <= kl + 1e-3
        print(f"n {n} Beta({a},{b}): noise simulated {m[2]:.4f} formula {formula(n, tau):.4f}; "
              f"recovered {m[1]:.4f} <= KL {kl:.4f}; gain {m[0]:+.4f}")
assert abs(formula(9999, tau) * 2 * 10000 / 19 - 1) < .01
assert round(21 / 258, 2) == round(formula(128, LEVELS), 2) == .08

# Chronos-2 window table
rows = list(csv.DictReader(open(os.path.join(HERE, "chronos2_hourly.csv"))))
for w in (64, 128, 256, 500):
    loss = -np.array([float(r["gain"]) for r in rows if int(r["window"]) == w])
    assert len(loss) == 414
    c, se = (v[2] for v in simulate(w, LEVELS, reps=400000))
    assert se < 2e-4
    line = (f"{w} & {c:.3f} & ${loss.mean():.3f}\\pm{2 * loss.std(ddof=1) / len(loss) ** .5:.3f}$ & "
            f"{c - loss.mean():.3f} & {100 * (loss > 0).mean():.0f}\\% \\\\")
    print(line)
    need(line)

# Panels
P = list(csv.DictReader(open(os.path.join(HERE, "panels.csv"))))
f = lambda r, k: float(r[k])
rho = {w: spearmanr([f(r, "strength_median") for r in P if r["wrapper"] == w],
                    [f(r, "gain_mean") for r in P if r["wrapper"] == w])[0] for w in ("roll", "nexcp", "aci", "pid")}
print({k: round(float(v), 3) for k, v in rho.items()})
need(f"${rho['roll']:.2f}$ for rolling split")
rest = [rho[w] for w in ("nexcp", "aci", "pid")]
need(f"between ${max(rest):.2f}$ and ${min(rest):.2f}$ for the other three")
roll = [r for r in P if r["wrapper"] == "roll"]
for panel, label in [("daily-econ", "daily economic"), ("daily-price", "daily prices"), ("monthly-econ", "monthly economic"),
                     ("weekly-econ", "weekly economic"), ("m4-hourly-econ", "M4 hourly")]:
    q = [r for r in roll if r["panel"] == panel]
    rank = dict(zip([r["base"] for r in q], rankdata([-f(r, "strength_median") for r in q], method="min")))
    r = next(r for r in q if r["base"] == "laplace")
    n = f"{int(r['n']):,}".replace(",", "{,}")
    line = (f"{label} & {n} & {rank['laplace']:.0f} & ${f(r, 'gain_mean'):+.3f}\\pm{2 * f(r, 'gain_se'):.3f}$ & "
            f"{100 * f(r, 'share_worse'):.0f}\\% \\\\")
    print(line)
    need(line)
weakest = min(roll, key=lambda r: f(r, "strength_median"))
assert (weakest["base"], weakest["panel"]) == ("AutoARIMA", "weekly-econ") and round(f(weakest, "gain_mean"), 2) == .89
fm = [r for r in roll if r["base"] not in ("laplace", "AutoARIMA")]
other = [f(r, "gain_mean") for r in fm if r["panel"] != "weekly-econ"]
assert (round(-max(other), 2), round(-min(other), 2)) == (.03, .08), (min(other), max(other))
assert max(abs(f(r, "gain_mean")) for r in fm if r["panel"] == "weekly-econ") < .02
crps = {r["base"]: f(r, "crps_vs_laplace") for r in roll if r["panel"] == "daily-econ"}
assert max(crps, key=crps.get) == "laplace" and 1 / min(crps.values()) < 1.05, crps

# Chronos releases
G = list(csv.DictReader(open(os.path.join(HERE, "chronos_generations.csv"))))
level = {}
for key, label, date in (("bolt", "Chronos-Bolt", "11/2024"), ("chronos2", "Chronos-2", "10/2025"), ("chronos3", "Chronos-3", "11/2026")):
    col = lambda k: np.array([float(r[k]) for r in G if r["model"] == key])
    level[key] = np.median(col("scaled_loss"))
    a, b = col("change_128"), col("change_500")
    assert len(a) == 207
    pm = lambda x: f"${x.mean():+.2f}\\pm{2 * x.std(ddof=1) / len(x) ** .5:.2f}$\\%"
    line = (f"{label} & {date} & {100 * col('below_q10').mean():.1f}\\% & {100 * col('above_q90').mean():.1f}\\% & "
            f"{pm(a)} & {pm(b)} & {100 * (b < 0).mean():.0f}\\% \\\\")
    print(line)
    need(line)
    if key == "chronos3":
        need(f"{100 * (col('below_q10') + col('above_q90')).mean():.1f}\\% of outcomes outside")
print({k: round(float(v), 4) for k, v in level.items()})
assert all(round(1 - level[k] / level["bolt"], 2) == .17 for k in ("chronos2", "chronos3"))
print("all numbers agree with stopping.tex")

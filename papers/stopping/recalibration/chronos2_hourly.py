"""Chronos-2 on the M4 hourly set: what rolling recalibration costs at four calibration windows.

    pip install chronos-forecasting==2.3.1 torch==2.13.0 transformers==5.14.1 numpy==2.4.6 scipy
    python chronos2_hourly.py forecast <Hourly-train.csv> quantiles.npz [cpu|mps|cuda]
    python chronos2_hourly.py score quantiles.npz          # writes chronos2_hourly.csv

Each series is differenced (log-differenced if positive). Every one of the last 564 changes is forecast one
step ahead from the preceding 128. The last 64 are scored at every window, so the windows are compared on
the same outcomes. The 21 native quantiles become a Gaussian mixture density with the benchmark's bandwidths;
log densities are floored at -20 for both arms.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LEVELS = np.array([.01, .05] + [round(.1 + .05 * i, 2) for i in range(17)] + [.95, .99])
KNOTS = np.r_[0, LEVELS, 1]
CTX, TEST, STEPS, WINDOWS = 128, 64, 564, (64, 128, 256, 500)


def forecast(data, out, device="cpu"):
    import torch
    from chronos import Chronos2Pipeline
    ids, ctx, ys = [], [], []
    for row in list(csv.reader(open(data)))[1:]:
        v = np.array([float(x) for x in row[1:] if x != ""])
        c = np.diff(np.log(v)) if (v > 0).all() else np.diff(v)
        for t in range(len(c) - min(STEPS, len(c) - CTX - 1), len(c)):
            ids.append(row[0]); ctx.append(c[t - CTX:t]); ys.append(c[t])
    pipe = Chronos2Pipeline.from_pretrained(
        "amazon/chronos-2", revision="29ec3766d36d6f73f0696f85560a422f50e8498c", device_map=device)
    ctx, qs = np.array(ctx, dtype=np.float32), []
    with torch.no_grad():
        for i in range(0, len(ctx), 8192):
            f = pipe.predict(torch.from_numpy(ctx[i:i + 8192, None, :]), prediction_length=1, batch_size=512,
                             cross_learning=False, limit_prediction_length=False)
            qs.append(np.sort(np.stack([np.asarray(a.cpu(), float)[0, :, 0] for a in f]), axis=1))
    np.savez(out, ids=np.array(ids), y=np.array(ys), q=np.concatenate(qs))


def pit_and_logpdf(q, y):
    from scipy.special import logsumexp, ndtr
    w = (np.r_[LEVELS[1:], 1] - np.r_[0, LEVELS[:-1]]) / 2
    w = w / w.sum()
    sp = np.column_stack([q[:, 1] - q[:, 0], (q[:, 2:] - q[:, :-2]) / 2, q[:, -1] - q[:, -2]])
    bw = np.maximum(.5 * np.abs(sp), 1e-9)
    z = (y[:, None] - q) / bw
    u = np.clip((ndtr(z) * w).sum(1), 1e-9, 1 - 1e-9)
    return u, logsumexp(-.5 * z * z - np.log(bw) - .5 * np.log(2 * np.pi) + np.log(w), axis=1)


def rolling_levels(u):
    """Empirical quantiles of u at ranks (n+1)*level, interpolated and clipped to the sample."""
    n = len(u)
    a = np.quantile(u, np.clip((LEVELS * (n + 1) - 1) / (n - 1), 0, 1))
    a = np.maximum.accumulate(np.clip(a, 1e-9, 1 - 1e-9)) + np.arange(len(a)) * 1e-12
    return np.maximum.accumulate(np.minimum(np.r_[0, a, 1], 1))


def score(npz):
    z = np.load(npz)
    u, lp = pit_and_logpdf(z["q"], z["y"])
    with open(os.path.join(HERE, "chronos2_hourly.csv"), "w", newline="") as fh:
        out = csv.writer(fh, lineterminator="\n")
        out.writerow(["series", "window", "gain"])
        for s in dict.fromkeys(z["ids"]):
            i = np.flatnonzero(z["ids"] == s)
            if len(i) < max(WINDOWS) + TEST or len(set(z["y"][i[-TEST:]])) < 3:
                continue
            for w in WINDOWS:
                g = []
                for t in range(len(i) - TEST, len(i)):
                    a, x = rolling_levels(u[i[t - w:t]]), u[i[t]]
                    j = int(np.clip(np.searchsorted(a, x, side="right") - 1, 0, len(a) - 2))
                    h = (KNOTS[j + 1] - KNOTS[j]) / max(a[j + 1] - a[j], 1e-300)
                    g.append(max(lp[i[t]] + np.log(h), -20) - max(lp[i[t]], -20))
                out.writerow([s, w, f"{np.mean(g):.5f}"])


if __name__ == "__main__":
    {"forecast": forecast, "score": score}[sys.argv[1]](*sys.argv[2:])

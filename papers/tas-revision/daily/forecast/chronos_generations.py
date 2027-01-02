"""Chronos releases on the M4 hourly set: what rolling recalibration does to each, in quantile loss.

    python chronos_generations.py forecast <Hourly-train.csv> <model key> out.npz [cpu|mps|cuda]
    python chronos_generations.py score key=out.npz [key=out.npz ...]     # writes chronos_generations.csv

Packages: chronos-forecasting 2.3.1 for bolt and chronos2; 3.0.0 for chronos3. Every second series, 207 in all.
The forecasts use the contexts of chronos2_hourly.py. Only the nine deciles are common to every release, so the score
is the mean quantile loss over deciles and no density is built. The transform of an outcome interpolates linearly
between deciles, with exponential tails scaled by the outer spacing. All windows are scored on the last 64 steps.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LV = np.arange(1, 10) / 10
CTX, TEST, STEPS, WINDOWS = 128, 64, 564, (64, 128, 256, 500)
MODELS = {"bolt": ("amazon/chronos-bolt-small", "a910a04544e1ca518777f0ebc30f0ca2a0ea08bb"),
          "chronos2": ("amazon/chronos-2", "29ec3766d36d6f73f0696f85560a422f50e8498c"),
          "chronos3": ("amazon/chronos-3-base", "82143e8cca06")}


def load(key, device):
    """A function from a batch of contexts to an array of deciles."""
    import torch
    name, rev = MODELS[key]
    if key == "bolt":
        from chronos import BaseChronosPipeline
        p = BaseChronosPipeline.from_pretrained(name, revision=rev, device_map=device, dtype=torch.float32)
        return (lambda x: p.predict_quantiles(inputs=x, prediction_length=1,
                                              quantile_levels=LV.tolist())[0][:, 0, :].cpu()), 2048
    if key == "chronos3":
        import chronos.chronos3.text_layers as layers
        from chronos import Chronos3Pipeline as Pipeline
        inner = layers.context_scale_features            # uses float64, which mps lacks
        layers.context_scale_features = lambda c, s: inner(c.cpu(), s.cpu()).to(c.device)
        extra = dict(clip_nonnegative=False, snap_integers=False)
    else:
        from chronos import Chronos2Pipeline as Pipeline
        extra = dict(limit_prediction_length=False)
    p = Pipeline.from_pretrained(name, revision=rev, device_map=device)
    native = np.array([float(a) for a in p.quantiles])
    ix = [int(np.flatnonzero(np.isclose(native, a))[0]) for a in LV]
    return (lambda x: torch.stack([torch.as_tensor(f).cpu()[0, ix, 0] for f in p.predict(
        x[:, None, :], prediction_length=1, batch_size=512, cross_learning=False, **extra)])), 2048


def forecast(data, key, out, device="cpu"):
    import torch
    ids, ctx, ys = [], [], []
    for row in list(csv.reader(open(data)))[1:][::2]:
        v = np.array([float(x) for x in row[1:] if x != ""])
        c = np.diff(np.log(v)) if (v > 0).all() else np.diff(v)
        for t in range(len(c) - STEPS, len(c)):
            ids.append(row[0]); ctx.append(c[t - CTX:t]); ys.append(c[t])
    ctx = torch.tensor(np.array(ctx), dtype=torch.float32)
    q, batch = load(key, device)
    with torch.no_grad():
        qs = [np.sort(np.asarray(q(ctx[i:i + batch]), float), axis=1) for i in range(0, len(ctx), batch)]
    np.savez(out, ids=np.array(ids), y=np.array(ys), q=np.concatenate(qs))


def loss(q, y):
    return np.maximum(LV * (y[:, None] - q), (LV - 1) * (y[:, None] - q)).mean(1)


def transform(a, x):
    a = a + np.arange(9) * 1e-12
    if x < a[0]:
        return .1 * np.exp(-.7 * (a[0] - x) / max(a[1] - a[0], 1e-12))
    if x > a[-1]:
        return 1 - .1 * np.exp(-.7 * (x - a[-1]) / max(a[-1] - a[-2], 1e-12))
    return np.interp(x, a, LV)


def inverse(a, u):
    a = a + np.arange(9) * 1e-12
    r = np.interp(u, LV, a)
    r = np.where(u < .1, a[0] + np.log(np.maximum(u, 1e-9) / .1) * (a[1] - a[0]) / .7, r)
    return np.where(u > .9, a[-1] - np.log(np.maximum(1 - u, 1e-9) / .1) * (a[-1] - a[-2]) / .7, r)


def score(*args):
    with open(os.path.join(HERE, "chronos_generations.csv"), "w", newline="") as fh:
        out = csv.writer(fh, lineterminator="\n")
        out.writerow(["model", "series", "scaled_loss", "below_q10", "above_q90"] + [f"change_{w}" for w in WINDOWS])
        for arg in args:
            key, path = arg.split("=")
            z = np.load(path)
            for s in dict.fromkeys(z["ids"]):
                i = np.flatnonzero(z["ids"] == s)
                y, q, n = z["y"][i], z["q"][i], len(i)
                test = np.arange(n - TEST, n)
                if len(set(y[test])) < 3:
                    continue
                u = np.array([transform(a, x) for a, x in zip(q, y)])
                base = loss(q[test], y[test]).mean()
                change = []
                for w in WINDOWS:
                    r = np.clip((LV * (w + 1) - 1) / (w - 1), 0, 1)
                    new = np.array([inverse(q[t], np.quantile(u[t - w:t], r)) for t in test])
                    change.append(100 * (loss(new, y[test]).mean() / base - 1))
                row = [base / np.abs(np.diff(y[test])).mean(), (y <= q[:, 0]).mean(), (y > q[:, -1]).mean(), *change]
                out.writerow([key, s, *(f"{v:.5f}" for v in row)])


if __name__ == "__main__":
    {"forecast": forecast, "score": score}[sys.argv[1]](*sys.argv[2:])

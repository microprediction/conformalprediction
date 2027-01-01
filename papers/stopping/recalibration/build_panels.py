"""Arm-level summaries behind Section 5, from the benchmark's published per-series score differences.

    python build_panels.py <foundationalprediction clone>     # writes panels.csv

strength_*: log score of the bare forecaster minus the best forecaster's in that panel (0 = best), where
each is first taken relative to laplace on common series (median or mean over series).
crps_vs_laplace: median over series of the CRPS ratio to laplace (below 1 = better).
gain_*: log score of the wrapped forecaster minus the bare one, same series. Positive = wrapping helped.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PANELS = ["daily-econ", "daily-price", "monthly-econ", "weekly-econ", "m4-hourly-econ"]
BASES = ["laplace", "AutoARIMA", "Chronos-2", "Chronos-3-base(q103)", "TimeH2O-v1(wide)",
         "Timestral-209M(q21)", "Toto2-2.5B(wide)"]
WRAPPERS = ["roll", "nexcp", "aci", "pid"]


def main(site):
    rows = []
    for panel in PANELS:
        pairs, ratio = {}, {}
        for f in glob.glob(os.path.join(site, "docs", "data", panel + ".r[0-9]*.json")):
            for k, v in json.load(open(f)).items():
                if "|" in k:       # d: milli-nats, first arm minus second
                    pairs[tuple(k.split("|"))] = np.array([x for x in v["d"] if x is not None]) / 1000
                    c = np.median([x for x in v["c"] if x]) / 1000          # c: CRPS ratio, first arm over second
                    ratio[tuple(k.split("|"))], ratio[tuple(k.split("|")[::-1])] = c, 1 / c

        def diff(a, b):
            return pairs[a, b] if (a, b) in pairs else -pairs[b, a]

        rel = {b: np.zeros(1) if b == "laplace" else diff(b, "laplace") for b in BASES}
        med, mean = ({b: float(fn(rel[b])) for b in BASES} for fn in (np.median, np.mean))
        for b in BASES:
            for w in WRAPPERS:
                g = -diff(b, f"{b}+{w}")
                rows.append([panel, b, w, len(g), med[b] - max(med.values()), mean[b] - max(mean.values()),
                             np.median(g), g.mean(), g.std(ddof=1) / len(g) ** 0.5, (g < 0).mean(),
                             1.0 if b == "laplace" else ratio[b, "laplace"]])
    with open(os.path.join(HERE, "panels.csv"), "w", newline="") as fh:
        out = csv.writer(fh, lineterminator="\n")
        out.writerow("panel base wrapper n strength_median strength_mean gain_median gain_mean gain_se share_worse crps_vs_laplace".split())
        out.writerows([[*r[:4], *(f"{x:.5f}" for x in r[4:])] for r in rows])


if __name__ == "__main__":
    main(sys.argv[1])

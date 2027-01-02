"""Arm-level summaries behind Section 5, from the benchmark's published per-series score differences.

    python build_panels.py <foundationalprediction clone>     # writes panels.csv

strength_*: log score of the bare forecaster minus the best forecaster's in that panel (0 = best), where
each is first taken relative to laplace on common series (median or mean over series).
crps_vs_laplace: median over series of the CRPS ratio to laplace (below 1 = better).
gain_*: log score of the wrapped forecaster minus the bare one, same series. Positive = wrapping helped.
Every figure for a panel is computed on the series that all seven forecasters and all four wrappers were run on.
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


COMMIT = "4b7b6beed02d16e70fa859acdb36346b85a34336"      # the benchmark commit these files are read from


def main(site):
    import subprocess
    head = subprocess.run(["git", "-C", site, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert head == COMMIT, f"benchmark checkout is at {head}, expected {COMMIT}"
    rows = []
    for panel in PANELS:
        pairs, ratio = {}, {}
        for f in glob.glob(os.path.join(site, "docs", "data", panel + ".r[0-9]*.json")):
            for k, v in json.load(open(f)).items():
                if "|" in k:       # i: series index; d: milli-nats, first arm minus second; c: CRPS ratio, first arm over second
                    if not all(x.split("+")[0] in BASES for x in k.split("|")): continue
                    idx = v["i"] if v["i"] is not None else range(len(v["d"]))        # no index means every series of the panel, in order
                    assert len(idx) == len(v["d"]) == len(v["c"]) and len(set(idx)) == len(idx), k
                    new = {i: (d / 1000, c / 1000 if c else c) for i, d, c in zip(idx, v["d"], v["c"]) if d is not None}
                    assert pairs.setdefault(tuple(k.split("|")), new) == new, k        # a pair stored in two files must agree

        def pair(a, b):
            return (pairs[a, b], 1) if (a, b) in pairs else (pairs[b, a], -1)

        need = [pair(b, "laplace")[0] for b in BASES if b != "laplace"] + [pair(b, f"{b}+{w}")[0] for b in BASES for w in WRAPPERS]
        common = sorted(set.intersection(*(set(p) for p in need)))       # the series every forecaster and every wrapper was run on

        def diff(a, b):
            p, sign = pair(a, b)
            return sign * np.array([p[i][0] for i in common])

        rel = {b: np.zeros(len(common)) if b == "laplace" else diff(b, "laplace") for b in BASES}
        med, mean = ({b: float(fn(rel[b])) for b in BASES} for fn in (np.median, np.mean))
        for b in BASES:
            if b != "laplace":
                p, sign = pair(b, "laplace"); c = np.median([p[i][1] for i in common if p[i][1]]); ratio[b] = c if sign == 1 else 1 / c
            for w in WRAPPERS:
                g = -diff(b, f"{b}+{w}")
                rows.append([panel, b, w, len(g), med[b] - max(med.values()), mean[b] - max(mean.values()),
                             np.median(g), g.mean(), g.std(ddof=1) / len(g) ** 0.5, (g < 0).mean(),
                             1.0 if b == "laplace" else ratio[b]])
    with open(os.path.join(HERE, "panels.csv"), "w", newline="") as fh:
        out = csv.writer(fh, lineterminator="\n")
        out.writerow("panel base wrapper n strength_median strength_mean gain_median gain_mean gain_se share_worse crps_vs_laplace".split())
        out.writerows([[*r[:4], *(f"{x:.5f}" for x in r[4:])] for r in rows])


if __name__ == "__main__":
    main(sys.argv[1])

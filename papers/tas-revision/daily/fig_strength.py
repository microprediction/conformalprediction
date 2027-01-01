"""Figure 3: what rolling recalibration does to a forecaster, against how strong the forecaster is.

    python fig_strength.py        # reads panels.csv, writes ../figures/fig_strength.pdf
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "legend.fontsize": 8.5, "savefig.bbox": "tight",
                     "axes.grid": True, "grid.alpha": 0.25, "font.family": "serif", "axes.axisbelow": True})
SHORT = {"daily-econ": "daily econ.", "daily-price": "daily prices", "monthly-econ": "monthly",
         "weekly-econ": "weekly", "m4-hourly-econ": "hourly"}
GROUPS = [("foundation models", "#257de0", "o"), ("laplace", "#f47230", "D"), ("AutoARIMA", "#00b894", "s")]
OFFSET = {("laplace", "daily-econ"): (-10, 7, "right"), ("laplace", "daily-price"): (-9, -12, "right"),
          ("laplace", "monthly-econ"): (0, 8, "center"), ("AutoARIMA", "m4-hourly-econ"): (7, 5, "left")}
SKIP = {("AutoARIMA", "daily-price")}                 # sits in the cluster at the right edge
OFF_SCALE = ("AutoARIMA", "weekly-econ")

rows = [r for r in csv.DictReader(open(os.path.join(HERE, "panels.csv"))) if r["wrapper"] == "roll"]
fig, ax = plt.subplots(figsize=(6.6, 3.7))
ax.axhline(0, color="#666666", lw=1)
for name, colour, marker in GROUPS:
    pts = [r for r in rows if (r["base"] if r["base"] in ("laplace", "AutoARIMA") else "foundation models") == name]
    ax.scatter([float(r["strength_median"]) for r in pts], [float(r["gain_mean"]) for r in pts], s=72 if name == "AutoARIMA" else 42, c=colour,
               marker=marker, edgecolors="white", linewidths=0.9, label=name, zorder=4 if name == "laplace" else 3)
    if name != "foundation models":
        for r in pts:
            if (name, r["panel"]) in SKIP | {OFF_SCALE}:
                continue
            dx, dy, ha = OFFSET.get((name, r["panel"]), (7, 4, "left"))
            ax.annotate(SHORT[r["panel"]], (float(r["strength_median"]), float(r["gain_mean"])), xytext=(dx, dy),
                        textcoords="offset points", ha=ha, fontsize=8, color="#333333",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.85})
ax.set_xlabel("log score behind the panel's best forecaster (nats; 0 is the best)")
ax.set_ylabel("gain from recalibrating (nats)")
off = next(r for r in rows if (r["base"], r["panel"]) == OFF_SCALE)
ax.set_xlim(-0.265, 0.012)
ax.set_ylim(-0.11, 0.25)
ax.annotate(f"AutoARIMA, weekly: off scale at ({float(off['strength_median']):.2f}, +{float(off['gain_mean']):.2f})".replace("(-", "($-$"),
            (-0.262, 0.243), xytext=(-0.243, 0.226), fontsize=8, color="#333333",
            arrowprops={"arrowstyle": "->", "color": "#333333"})
for y, va, label in ((0.007, "bottom", "\u2191 helped by split\n    conformal prediction"), (-0.009, "top", "\u2193 harmed by split\n    conformal prediction")):
    ax.text(-0.262, y, label, va=va, ha="left", fontsize=8.5, color="#191919")
ax.legend(loc="upper right")
fig.savefig(os.path.join(HERE, "..", "figures", "fig_strength.pdf"))
if "PREVIEW" in os.environ:
    fig.savefig(os.path.join(os.environ["PREVIEW"], "fig_strength.png"), dpi=130)

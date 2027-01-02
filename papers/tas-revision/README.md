# TAS revision: Marginally Useful: The Information Gap in Conformal Prediction, with Evidence from Foundation Models

Revision of TAS-26-231, due 28 March 2027. It returns to the submitted paper's argument and adds the calibration-noise result.
The early-stopping material stays in `papers/stopping` for a separate paper.

- `marginally-useful.tex`, and `marginally-useful-anon.tex` for the blinded build. Run pdflatex three times.
- `daily/check.py` recomputes the quoted numbers, tests the noise formula and the one-standard-error rule by simulation, and fails if the text disagrees.
- `daily/stats.py` prints the tables. `daily/fig_noise.py` and `daily/fig_strength.py` draw Figures 2 and 4; `fig_gap.py` draws Figure 1.
- `check_gap.py` checks the information-gap identity by grid integration.
- `daily/wrappers.py` reruns the study under rolling split, NexCP, ACI and PID, and writes `wrappers.csv` and `wrapper_noise.csv`.
- `daily/plane.py` writes `plane.csv`, and `daily/fig_plane.py` draws Figure 3, the coverage-score plane.
- `daily/sensitivity.py` writes `sensitivity.csv`: the losses without the floor on log densities, and on the series that pass the selection rules judged before the stored forecasts.
- `daily/noise.csv`, `coverage.csv`, `deciles.csv` hold per-series results; `panels.csv` summarises the public benchmark.

## Rebuilding the forecasts

`daily/forecast/` has the scripts as run. `get.py` downloads the FRED series, `lap.py` runs laplace, `run.py` runs Chronos-2, and `fmq.py` runs
Timestral 209M, Moirai 2 small, t0-gamma and Toto 2 313m (`tx.py` runs TiRex-2). Chronos-Bolt and Chronos-3 use the loaders in
`chronos_generations.py`. They need the skaters repository at commit 28365ac (branch `study/nn-orbit`), whose `benchmarks/arm_adapters.py` pins
the checkpoint revisions. The stored forecasts (about 100 MB) are not in the repository; `build_daily.py` turns them into the csv files.

The csv files and the paper's numbers currently come from that first run: 200 series, selected with rules that looked at the whole series.
`panel.py`, `forecast.py`, `run_all.sh`, `series_ids.json` and `panel_manifest.csv` are a second pipeline that selects 800 series on data before the
evaluation block, in a different order. Its manifest does not describe the committed csv files. The paper will move to the second panel once all nine
forecasters have run on it, and the csv files will be regenerated then.

`arxiv/` is the packet for the arXiv replacement of 2608.07479: the tex (inline bibliography, so no bbl) and the four figures.

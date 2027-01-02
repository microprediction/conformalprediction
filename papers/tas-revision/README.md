# TAS revision: Marginally Useful: The Information Gap in Conformal Prediction, with Evidence from Foundation Models

Revision of TAS-26-231, due 28 March 2027. It returns to the submitted paper's argument and adds the calibration-noise result.
The early-stopping material stays in `papers/stopping` for a separate paper.

- `marginally-useful.tex`, and `marginally-useful-anon.tex` for the blinded build. Run pdflatex three times.
- `daily/check.py` recomputes the quoted numbers, tests the noise formula and the one-standard-error rule by simulation, and fails if the text disagrees.
- `daily/stats.py` prints the tables. `daily/fig_noise.py` and `daily/fig_strength.py` draw Figures 2 and 4; `fig_gap.py` draws Figure 1.
- `check_gap.py` checks the information-gap identity by grid integration.
- `daily/wrappers.py` reruns the study under rolling split, NexCP, ACI and PID, and writes `wrappers.csv` and `wrapper_noise.csv`.
- `daily/build_daily.py` writes the per-series files from the stored forecasts: `noise.csv`, `coverage.csv`, `deciles.csv`, `plane.csv` and `clipped.csv`. `daily/fig_plane.py` draws Figure 3, the coverage-score plane.
- `daily/block_dates.py` writes `block_dates.csv`, the dates of each series' scored changes. `daily/checkpoints.csv` lists each foundation model's repository, the revision used, and the dates of both, read from the model hub on 2 January 2027.
- `daily/build_panels.py` writes `panels.csv` from the public benchmark at the commit it pins, on the series every forecaster in a panel was run on.

## Rebuilding the forecasts

`daily/forecast/` has the pipeline. `panel.py STORE 800` downloads the FRED series and freezes the panel: candidates from `series_ids.json` in a seeded
random order, each judged on data before its evaluation block, with every decision recorded in `panel_manifest.csv`. A panel of 400 is the first half
of the panel of 800. `forecast.py STORE MODEL SKATERS N` runs one forecaster and resumes if stopped, and `run_all.sh` runs all nine. `verify.py STORE N`
checks that the stores were made from the frozen panel. The foundation models need the skaters repository at commit 28365ac (branch
`study/nn-orbit`), whose `benchmarks/arm_adapters.py` pins the checkpoint revisions. The stored forecasts are not in the repository.

The csv files and the paper's numbers come from the first 400 series of that panel, with all nine forecasters on the same series. The scripts
`get.py`, `lap.py`, `run.py`, `fmq.py` and `tx.py` are from an earlier run on 200 series and are kept for the record. The new stores agree with that run
on the series they share.

`arxiv/` is the packet for the arXiv replacement of 2608.07479: the tex (inline bibliography, so no bbl) and the four figures.

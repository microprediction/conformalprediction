# Repeated conformal calibration

The computations accompany [Conformal Prediction Squared](../conformal-prediction-squared.pdf) and [Conformal Agreement](../../conformal-agreement/conformal-agreement.pdf). Each manuscript has a self-contained LaTeX file beside its PDF. Run pdfLaTeX twice for the cross-references.

## Half past three in Melbourne

From this directory, run `python3 ../check_flat.py` with Python 3.10 or later. The check uses the standard library and [240 earlier forecast percentiles](../trace.json). These are the percentiles of observed Victorian demand in the original half-hour-ahead forecasts at 3.30 p.m. Melbourne time, oldest first. The target is January 10, 2014. Its realized demand is unnecessary.

The first fifteen cut points partition the unit interval into sixteen gaps. The check follows each gap, all the cut points and both endpoints. A later layer can merge gaps, but it cannot split one. The penultimate curve takes values from 6/32 to 8/32. The last fifteen archived scores include six at or below 5/32 and nine at or above 11/32. Every candidate gets (6 + τ)/16, or 0.40625 at the midpoint. The [browser replay](../trace.js) makes the same calculation.

## Holding the model fixed

The input and output of the following wrapper are whole predictive systems. Each calibration curve is held fixed while scoring a batch. The optional randomizer for the incoming curve defaults to one half. The order and ties are the same at every interior value of that randomizer for this procedure. The final call uses a fresh uniform draw shared by the entire query curve.

```python
import numpy as np
from compose import original, Conformal

rng = np.random.default_rng(22)
model = original
for batch in rng.random((8, 15)):
    model = Conformal.fit(model, batch)
grid = np.linspace(0, 1, 501)
curve = model(grid, tau=rng.random())
```

The rank calculation follows [Vovk et al., equation (2)](https://proceedings.mlr.press/v128/vovk20a/vovk20a.pdf). The fitting operator is deterministic given a calibration batch and the incoming score. The curve is a randomized rank function. For a strictly increasing initial score and independent continuous examples, its positive-length flat intervals can only merge. The simulation counts surviving intervals, excluding endpoints. It does not count atoms in an ordinary probability law.

## Reproducing the tables

Run the commands below from this directory in a working copy. Use Python 3.12, Git and curl. The scripts check the digests of the three public data files before fitting. The requirements pin crepes to the revision used for the package checks. The code also needs local time zone data for Australia/Melbourne. On systems without a time zone database, install the Python package `tzdata`.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p inputs data results
```

### Victoria

The series is [Victoria half-hourly operational demand](https://tsibbledata.tidyverts.org/reference/vic_elec.html) from the Australian Energy Market Operator via tsibbledata. The [CSV mirror](https://github.com/skforecast/skforecast-datasets/blob/main/data/vic_electricity.csv) had Git blob d4a830fa76ea09d8104702a2f5fe240daa546450. The script verifies its SHA256 before use. UTC timestamps are converted to Australia/Melbourne. Grouping uses local half hour and preserves missing or duplicate clock readings on the daylight saving transitions. The three quantile fits are sorted before forming the Student location and scale. The script writes the 2013 and 2014 forecasts to `data/victoria.npz`.

```sh
curl -fL https://raw.githubusercontent.com/skforecast/skforecast-datasets/main/data/vic_electricity.csv -o inputs/vic_electricity.csv
python victoria.py inputs/vic_electricity.csv
python ../check_flat.py data/victoria.npz
```

### M4 hourly

Use [skaters, revision 28365ac7](https://github.com/microprediction/skaters/tree/28365ac7d37a98f94ce9c9e824eaf452ddd6602a) and the official M4 hourly data. The script saves 496 one-step percentiles per series. The last 48 correspond to the competition test observations. This is a rolling one-step experiment. At each series the base model works with log differences if training levels are positive, and ordinary differences otherwise. The empirical history can contain repeats, which are retained by the rank calculation.

```sh
git clone --no-checkout https://github.com/microprediction/skaters.git skaters-source
git -C skaters-source checkout --detach 28365ac7d37a98f94ce9c9e824eaf452ddd6602a
curl -fL https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/Train/Hourly-train.csv -o inputs/Hourly-train.csv
curl -fL https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/Test/Hourly-test.csv -o inputs/Hourly-test.csv
PYTHONPATH="$PWD/skaters-source/src" python m4_forecasts.py --workers 4
```

### Experiments and checks

```sh
python run.py
```

This regenerates the six summary files in [results](results/) and writes additional diagnostics there. For a clean comparison keep a copy of the summaries before running. The computations are deterministic given the input arrays, with possible last-digit differences across systems. To check the rank formula without downloading either dataset, run `python compose.py`, `python verify_risk.py` and `python check_cps.py` after installing the requirements.

| Program | Purpose |
| --- | --- |
| compose.py | Literal model-to-model wrapper and comparison with the faster array implementation |
| check_cps.py | Checks with the crepes 0.9.1 predictive system including ties and reused samples. Tests ordinary nested WrapRegressor as a control |
| verify_risk.py | Exact multinomial enumeration of the integrated score on 32 small examples |
| absorption.py | Fixed-size fresh batches under the uniform law. Each row reports the state after the indicated depth and the risk at the next fit |
| system.py | Full predictive system fitted to consecutive disjoint blocks within each forecast history. Earlier layers stay fixed over the next block |
| issued.py, check_issued.py | Rolling calibration of historical scores as issued. Separate midpoint, randomized and pooled cases. The check processes dates in order |
| dynamics.py | Two median adjustments, crossing probability and seasonal quantile crossings |
| demand.py, update.py, history.py | Continuous median adjustments and restart schedules for the companion paper |
| verify.py | A second density implementation that inserts each cut only when it arrives and accumulates log densities |

The CRPS and randomized central frequencies integrate out the final randomizer. The scores are in original percentile units. For the archived rule we report a pointwise rank score even if the candidate curve has become constant. Such a curve can fail the tail conditions imposed on a randomized predictive system. The fresh-batch validity theorem does not apply to archived scores. The time series comparisons are descriptive. Overlapping dates are dependent. No external statistical significance claim is attached to the number of forecasts.

The file [issued.csv](results/issued.csv) uses `kind=issued` for the chronological midpoint rule and `pass=16` for the last layer. The `flat` column counts the fraction of forecast dates on which only one positive-length range remained. Compare [system_real.csv](results/system_real.csv) for the calculation that holds a single scoring rule fixed within each batch. [absorption.csv](results/absorption.csv) reports the independent-sample simulation. The remaining three summaries concern the median adjustments in the companion paper.

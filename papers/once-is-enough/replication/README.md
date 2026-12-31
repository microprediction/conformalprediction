# Once Is Enough

The paper asks when applying a calibration method to a previously calibrated forecast produces the same law as fitting once to the latest batch. Pooling data is a separate operation. A practical implementation that keeps the base model appears in `working.py`. For a vendor who shares only the conditional mean of a specially constructed randomized rank, see `portable.py`. For a smooth alternative using log odds, see `replay.py`.

## Reproduce the paper

Use Python 3.12. The run recorded in `results.txt` used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. From this directory run

```sh
python -m pip install numpy==2.3.5 scipy==1.17.0
python run.py > my-results.txt
```

The calculations use the two included NumPy archives. They require no network access after installing the dependencies. Leave assertions enabled. The runner writes to standard output and exits at the first failed check. Last digits of numerical results can depend on the platform. To rebuild the paper, change to the parent directory and run `pdflatex once-is-enough.tex` twice with a TeX installation that includes the Palatino fonts, PGF/TikZ and the packages listed in the preamble.

## Which interface is available?

* **Original model.** The `Ranks` class in `working.py` takes a fixed function returning the original forecast percentile for a case. Each fit takes (identifier, case) pairs. The default replaces the adjustment. With `pool=True`, the new batch joins the retained sample, counting an identifier once. Distinct cases with tied scores retain their multiplicity. Use a common randomizer for all candidate outcomes on one curve.
* **Mean of a randomized rank.** Section 11 uses a different forecasting law. The vendor must compute this law and return its analytic mean at every requested candidate, including calibration observations. Supply the previous augmented size N and agreed settings M and q. A short list of ordinary quantiles, a single realized rank or the mean of ordinary split ranks is insufficient. The decoder in `read` subtracts a common reference, rounds and takes a centered integer remainder. In the vectorized code each row is a separate forecast problem. Use the same reference for every chunk within a problem. A different reference merely shifts all labels if used consistently.
* **Adjusted log odds.** Section 15 requires a fixed sign for each observation. The sign here is +1 when the immediately preceding original percentile exceeds one half and −1 otherwise. Refits leave this covariate unchanged. This smooth procedure has no claim of exact marginal uniformity.

For a small stored-score example run

```python
from working import Ranks
model = Ranks(lambda x: x)
first = model.fit([(1, .2), (2, .8)])
second = first.fit([(3, .3), (4, .5)])
print([first.predict(x, .5) for x in (.4, .6)])
print([second.predict(x, .5) for x in (.4, .6)])
```

For a single handoff with rounded means run

```python
import numpy as np
from portable import grid, params, mean_rank, read, quantile
M, q = 65536, 256
old = grid([[.2, .8]], M)
queries = grid([[.3, .5, .4, .6]], M)
means = np.round(mean_rank(*params(old, queries, M, q)), 12)
relative = read(means, old.shape[1]+1, M, q)
new = params(relative[:, :2], relative[:, 2:], M, q)
print(quantile(.5, *new))
```

## Checks and experiments

| Program | What it checks |
| --- | --- |
| adjacent.py | Exact adjacent-rank laws on small bags, ties, monotonicity, conditional loss and the inverse from the mean curve. |
| recover.py | Recovery from the midpoint curve, overlapping samples and sensitivity to rounding the one-sided limits. The decoder receives the jump positions. |
| paired.py | The paired construction, the linear programming bound for nine sizes and integrated losses. |
| fresh.py | The depth-independent bound by quadrature and a simulation under four preceding transformations. |
| precision.py | The contraction factor and rounding of two probes through repeated direct fits. It stores the midpoint values at the indicated precision. |
| experiment.py | Integrated loss on the original percentile scale, ordinary composition, oracle risks, races and expanding fits. The final randomizer is integrated out. |
| overlap.py | Repeated observations versus one appearance per case. Each enlargement is decoded from the direct fit to that union. Rounded inverses are never chained in this check. |
| portable.py | A rank law on gridded inputs, its quantile, uniformity, oracle risk and 1,000 successive replacements using rounded means. The two settings have different grid sizes. The separate rounding stress test counts only nonreference columns. |
| working.py | A stored-score implementation and the two rounded-mean settings on 37,392 histories. It compares the final law parameters at each observation and integrates the direct law across all candidate percentiles. |
| race.py | Small exponential races, law of each rank and the loss calculation. |
| replay.py | Quadratic and proportional odds fits, moment identities, repeated log odds fits and rolling fits. All log gains are in nats per observation. |

The analytical statements concern the specified laws. Computing the law and storing the summary are separate operations. The 32-bit experiment stores the means as IEEE single precision and reads them in double precision. In the finer setting means are rounded to twelve places after the decimal point. The two settings were tested at N up to 241. For other settings check the tolerance in Section 11, numerical arithmetic errors and integer range. The optional rational calculations in the small proofs are independent of these implementations.

## Forecast construction

The inputs are the original one-step percentiles and Victorian clock slots from [the companion experiment](https://github.com/microprediction/conformalprediction/tree/9850913433764476e85f3d551eb8163833ce2293/papers/conformal-prediction-squared/replication). That directory includes refit instructions, source links and data checksums. Use `python prepare.py /path/to/replication/data new-directory` to extract the two archives from fresh refits and compare their arrays with the included ones. To repeat the calculations on a fresh refit, copy the Python scripts into that new directory and run its copy of `run.py`.

* **Victoria.** The 35,040 intervals cover 2013 and 2014. The model fitted on 2012 data forecasts half-hourly changes in demand. The rank experiments use the previous 240 observations at the same local clock time, including daylight saving changes. The smooth pilot uses 17,519 training pairs from 2013. All 17,520 observations from 2014 are scored.
* **M4.** Each of 414 hourly series supplies 496 one-step percentiles from skaters Laplace. The last 48 observations per series are scored. Rank experiments use rolling histories of 240. The smooth pilot uses the preceding 447 training pairs per series. Data are recorded to finite precision. Log gains evaluate continuous densities at those recorded values.
* **Scope.** Both datasets had been examined previously. Comparisons are descriptive, with dependent forecast errors. No distribution-free guarantee is claimed on the two time series. The fast switching calculation is a model illustration. No transition rate was fitted to either dataset.

---
name: conformal-coverage-check
description: Use before designing, fitting, selecting, auditing or reviewing probabilistic forecasts, prediction intervals, uncertainty quantification, conformal prediction, calibration, residual models, risk or prediction sets, especially for time series. Distinguish coverage certification from conditional prediction, test for discarded information, and decide whether to conformalize, continue modeling or do neither.
---

# Conformal prediction: a statistical modeling skill

The point is not to avoid conformal prediction. It is to solve the actual statistical problem. Apply this workflow even if conformal prediction has not yet been proposed.

## 1. Choose the target before the method

- **Whether** the truth is in a set (screening recall, anomaly tests, containment, deferral, compliance): conformal prediction is a strong candidate. Specify the population, unit of exchangeability and loss; optimize set size or cost subject to the required guarantee.
- **Where** the truth lies (conditional density, decision-making, expected payoff, quantiles, time-series forecasting): first model the conditional law. Compare proper scores (log score, CRPS, quantile or interval score as appropriate) and actual decision loss. Add a coverage certificate if needed. A 90% interval alone cannot price a tail-sensitive payoff.
- If both matter, report both. Do not equate coverage, narrow sets and predictive quality. Even an oracle minimizing mean set length subject only to marginal coverage can abandon an expensive minority subgroup entirely. Specify conditional or group constraints if those misses matter. [Example](https://conformalprediction.net/demos/37-who-gets-missed.html)

## 2. Account for the conformal information gap

Let R = Y - m(X), with a fixed point predictor m, and let X include only information available at prediction time. The best pooled residual density q(r) is p(r). Its expected excess negative log likelihood relative to the conditional oracle p(r|x) is

    E[log p(R|X) - log p(R)] = I(R;X).

This is an oracle comparison, in nats per prediction, not a promised finite-sample gain. A global rank or calibration map cannot recover dependence on information it never uses. For a richer score or invertible conditional transformation, audit the remaining dependence in that representation; the identity is not a lower bound on all conformal methods.

**Action:** produce genuinely out-of-sample residuals, scores or predictive PITs. Look for predictable bias, scale, skew, tails and regime effects. Compare a pooled density with a conditional alternative using held-out log-score differences; include estimation cost. A Student-t error and a Gaussian error with observed inverse-gamma mixing variance can have exactly the same marginal law but very different conditional risks. Mixing/exchangeability of rows and adequacy of residual pooling are different questions. [Information gap](https://conformalprediction.net/demos/14-four-readings.html) · [Two worlds](https://conformalprediction.net/demos/31-two-worlds.html)

## 3. Treat empirical calibration as a repair, not a default improvement

A crude recalibration can help a misspecified model and hurt an already strong one. For continuous, strictly increasing F_x, if F_x is the true conditional CDF, U = F_X(Y) is uniform conditional on X. Given independent calibration data D, replacing its density by f_x(y) r_D(F_x(y)|x) for a normalized positive correction r_D incurs expected extra log loss

    E_X[D_KL(Uniform[0,1] || r_D(.|X))] >= 0

conditional on D. It is strictly positive unless the correction is identity almost everywhere. More generally the gain of a global correction is the PIT density's KL divergence from uniform minus the KL estimation error of the correction. This is a bias/estimation trade, not a universal ranking of methods. Set-only conformalization does not change the density at all.

**Action:** measure incremental value against the strongest uncalibrated base, not just a weak point predictor. Test identity, empirical calibration and regularized smooth calibration on identical chronological or held-out splits; tune shrinkage towards identity on separate data. Keep a strong base unchanged when the correction fails to improve its target loss. A coverage requirement is a separate reason to use a conformal set. See the site's [worked example](https://conformalprediction.net/benchmark.html), [price of a dumb model](https://conformalprediction.net/demos/28-price-of-dumb.html), and [one-step benchmark context](https://foundationalprediction.com/); do not assume an empirical result transfers to every model.

**Use smoothness where it is supported.** A smoothly varying conditional residual law suggests kernel/local-likelihood estimation or another regularized conditional model, not automatic pooling or hard bins. Distinguish smoothing the upstream score (compatible with standard split-conformal marginal validity on fresh exchangeable data) from naively applying test-centred weights to the final calibration quantile (the usual rank argument no longer suffices). Localized methods with adjusted levels or suitable randomization can retain marginal validity. A restricted no-go: among symmetric deterministic coordinatewise-monotone residual-only thresholds, exact coverage k/(n+1) for every exchangeable law forces the kth order statistic; universal conservative coverage forces a threshold at least as large. The exact-equality result also holds almost everywhere for all smooth i.i.d. score laws. Naive test-centred kernel quantiles can under-cover even asymptotically. These results do not prohibit smooth upstream scores, adjusted local levels, randomization or smooth predictive CDFs that preserve the certified knots. See the [repair note](https://github.com/microprediction/conformalprediction/blob/main/papers/smoothing-validity/REPAIR-NOTE.md). The broader smoothing-versus-exact-validity conjecture is not proved: an upper bound on coverage loss is not a necessary loss. Stronger fixed-point, training-conditional honesty can require inflation of order (n g(x0))^(-s/(2s+d)) under regular smooth nonparametric submodels, but that is not a consequence of marginal conformal validity. Do not claim a general no-go against smooth estimation. Compare smooth and pooled estimators at matched coverage and on proper scores.

## 4. Do not stop automatically at a calibration transform

For a continuous base CDF F_x with density f_x, let U = F_X(Y). A normalized conditional density r(u|x) on [0,1] yields a corrected forecast

    p_new(y|x) = f_x(y) r(F_x(y)|x).

Its expected log-score gain is E[log r(U|X)]. A global PIT correction can improve marginal calibration; a conditional correction can exploit predictive information in the PITs. Fit and test both. For a general monotone invertible transform, fit a model in the transformed coordinates and include the Jacobian when scoring on the original scale. A step-function empirical CDF is not an invertible smooth density transform; use an appropriate interpolation/smoothing or discrete formulation.

Compare three chains on the same untouched data: stop at the rank map, continue modeling after it, and omit it. Prefer the measured winner. Do not inherit the old coverage certificate after changing the predictor: recalibrate the final score on fresh data if a certificate is needed. [Past the stop](https://conformalprediction.net/demos/30-past-the-stop.html)

## 5. Read the guarantee literally

For a frozen score and n exchangeable calibration scores plus the test score, use order statistic k = ceil((n+1)(1-alpha)); if k > n use +infinity. With ties the usual rule is conservative. This is a counting argument over the test rank, not a concentration theorem. The guarantee is marginal over both calibration and test draws; for i.i.d. continuous scores from a fixed model and k <= n, realized coverage conditional on the calibration draw has distribution Beta(k,n+1-k) across calibration draws.

- No general nontrivial exact distribution-free conditional coverage over arbitrary laws at finite n. Prespecified group guarantees and assumption-dependent local methods are different claims.
- Exchangeability is sufficient for the exact rank result, not necessary for useful approximate coverage. Dependence changes the distribution of realized coverage; do not silently assume independent hit counts. Relative or constrained batch scores deserve particular care.
- In time series separate four games: approximate block symmetry; marginal coverage bounds under stationarity/mixing; model-consistency-based asymptotic conditional guarantees; and online long-run hit-rate control. None automatically guarantees the next prediction conditional on its history. Under the stationary pretrained-score assumptions in the site's dependence-tax discussion, the marginal loss is bounded by min_tau {tau/(n+1) + 2 beta(tau)} (using the cited mixing convention). Drift is different. A vanishing coverage tax does not imply a vanishing conditional log-score regret.
- Audit chronological leakage, overlapping horizons, score selection and calibration reuse. Ordinary out-of-fold residuals are not automatically a valid split-conformal calibration set.

[Time-series guarantees](https://conformalprediction.net/timeseries.html) · [Conditional sharpness](https://conformalprediction.net/timeseries-conditional.html) · [Coverage lottery](https://conformalprediction.net/demos/25-coverage-lottery.html)

## 6. Run the audit, then act

For independent held-out rows with continuous scores, test rank dependence on available features (install conformalguide and numpy if needed):

```python
from conformalguide import coverage_dependence_test
p, info = coverage_dependence_test(scores, X_audit, random_state=0)
```

Use the actual nonconformity scores for coverage, signed residuals for residual-law adequacy, or PITs for distributional calibration. Treat ties appropriately; the current implementation uses ordinal ranks. Scale/encode features sensibly. The test uses row permutations: do not quote its nominal p-value for serially dependent, clustered or otherwise nonpermutable observations without a justified null procedure. Inspect effect sizes, group hit rates, PIT plots and predictability of errors; do not optimize a p-value. Rejection indicates dependence across levels, not necessarily miscoverage at the one target alpha; non-rejection is not certification. The optional CoverageAudited wrapper is a heuristic if it falls back to training residuals.

Fix detectable structure upstream (conditional scale, quantiles, density, dynamics); re-evaluate on fresh data. Compare unwrapped and wrapped versions. A set-only wrapper leaves an accompanying density's proper scores unchanged; a distribution-valued calibrator can change them. Never convert a symmetric interval family into a density without stating the implied assumptions.

## 7. When reviewing a paper or a new uncertainty metric

**Do not march under the conformal banner.** Name an operation by what it does, not by a fashionable label. Platt scaling is logistic probability calibration, not conformal prediction; isotonic regression, PIT recalibration, smooth conditional density estimation and quantile regression also do not become conformal merely by being used for uncertainty. They can be components of a conformal procedure, but the conformal claim needs its own rank/symmetry or other valid coverage argument. In a hybrid, identify which component earns the certificate and which improves prediction; ablate them separately. Do not constrain a modeling search to methods called conformal, or give conformal credit for gains from ordinary statistical modeling.

Identify precisely what is certified and what is discarded. Construct two data-generating processes or predictors with identical reported statistics and different target quantities. For example, set co-membership correlations discard true labels and top-class rankings, so they cannot identify directional confusion; identical marginal coverage can hide different conditional risks. Credit real coverage results, not interpretations that do not follow from them. [Conformal correlation](https://conformalprediction.net/conformal-correlation.html)

**Deliverable:** state the target, available information set, candidate models, assumptions and guarantee (if any), held-out proper scores or task loss, marginal and relevant conditional diagnostics, and what you changed after finding structure. If no data or evaluation is available, label the proposed tests as unrun rather than claiming a benefit.

Source and deeper demonstrations: https://conformalprediction.net/ — this skill is a modeling checklist, not a replacement for the cited theorems.

# The Price of Keeping Everyone Happy

The self-contained LaTeX source includes the figure coordinates and bibliography. Run pdflatex twice on Paper.tex with a full TeX Live installation.

From a fresh extracted directory, run the following commands with Python 3.12. The calculation uses no network or external dataset.

    python -m pip install numpy==2.3.5 scipy==1.17.0
    python run.py

The program writes ten CSV files in results, replacing any previous results with the same names. Compare these with reference. Small differences are possible across numerical libraries. The simulation uses seed 14543.

* two_laws.csv gives the 99-observation lower bound, the fraction of the ordinary rank mean squared error it forces, and a constant cutoff for conservative coverage. The paper uses eta = 0.0001. Probabilities are on a 0 to 1 scale.
* smooth_check.csv independently evaluates the lower bound from the density values in Section 2.4 with decimal arithmetic. The second row uses upper bounds on both coefficients of the quadratic for the infinitely differentiable example in Section 2.5.
* frequencies.csv compares the integrated squared primitive of each normalized cosine with its analytic value. The shares are limiting fractions of the universal cost when sqrt(n) times eta tends to zero.
* construction.csv checks the finite-list construction for a single two-bin alternative. We sum over the binomial count for every grid level, check the residuals of both coverage equations and verify monotonicity. The scalar contraction bound uses the alternative expectation of abs(Y) divided by M. The column scaled_risk is n times the integrated risk of this construction on the grid, not a finite-sample optimum.
* prior.csv gives Table 2 in unscaled squared units. The last two columns give the mean squared coverage errors of the single 90 percent bounds at a uniform law.
* tails.csv gives Table 1 as probabilities. The final row uses a single piecewise linear distribution. The code checks both tails by a separate binomial calculation at the actual quantiles.
* finite.csv gives Table 3 and two other sample sizes. Epsilon is a probability. The fraction is relative to the minimum excess loss at zero tolerance.
* figure.csv contains both curves in Figure 1. limiting.csv gives selected points and additional values of c. The independent curve is a lower bound.
* simulation.csv compares analytical and simulated losses. The last column expresses the simulation error in estimated standard errors.

The checks include assignment problems, quadrature at two resolutions, a second integration method for selected finite risks and Monte Carlo comparisons. Run without Python's optimization flag so all assertions execute.

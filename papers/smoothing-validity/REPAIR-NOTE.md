# Repair note: what exact rank validity actually forbids

Working mathematical note, 2026-12-19. This replaces neither the August
draft nor its conjecture. The original smoothing-validity.tex argument is
not a proof: a bound on a possible shortfall is not a lower bound on an
actual shortfall; an atomic empirical measure is at TV distance one from
an absolutely continuous law; and uniform pooling does not make
conditional TV distances vanish. The blanket separation between smooth
estimation and marginal validity is false. See Lei & Wasserman (2014),
Guan (2023), Hore & Barber (2025).

Below are three precisely delimited substitutes. The first is a
structural characterization; the second is a finite-sample weighted-rank
obstruction; the third is a quantitative example at an arbitrary level.
Their novelty relative to existing results has not been established.

## 1. Uniqueness of the deterministic monotone exact quantile

Let $N=n+1$ and $1\le k\le n$. Let $T:\mathbb R^n\to
\mathbb R\cup\{\pm\infty\}$ be a measurable symmetric deterministic
calibration threshold, coordinatewise nondecreasing in its arguments.
Define the one-sided prediction set by $s\le T(S_1,\ldots,S_n)$.

**Proposition A.** If its coverage is exactly $k/N$ for every exchangeable
joint law of $N$ distinct scores, then
$T(d)=d_{(k)}$ for every vector of distinct calibration scores.
If its coverage is at least $k/N$ for every such law, then
$T(d)\ge d_{(k)}$ for every such vector.

**Proof.** Fix any ordered distinct tuple $z_1<\cdots<z_N$ and randomize
its permutation uniformly. Denote the leave-one-out threshold by
$t_j=T(z_{-j})$. As $j$ increases, the sorted vector of remaining scores
decreases coordinatewise, so $t_j$ is nonincreasing. The indicators
$1\{z_j\le t_j\}$ are therefore a prefix of ones followed by zeros. The
coverage of the random permutation is their sum divided by $N$.
Equality forces exactly the first $k$ slots to be accepted; the lower
bound forces at least the first $k$ slots.

Now fix an arbitrary distinct calibration vector $d$. Insert a trial
score $s$ not equal to any entry of $d$. Its rank in the enlarged tuple
is at most $k$ exactly when $s<d_{(k)}$. Equality therefore accepts every
$s<d_{(k)}$ and rejects every $s>d_{(k)}$; the only threshold with these
properties is $d_{(k)}$. The lower-bound version similarly accepts
every $s<d_{(k)}$ and implies $T(d)\ge d_{(k)}$. QED.

**Proposition B (i.i.d. smooth-law version).** Exact equality for every
i.i.d. law with a smooth compactly supported density already forces
$T(d)=d_{(k)}$ for Lebesgue-almost every distinct $d$, and everywhere
on the distinct-score domain if $T$ is continuous there.

**Proof.** Let
$H(z)=\sum_{j=1}^N1\{z_j\le T(z_{-j})\}-k$.
This is bounded and symmetric. The hypothesis gives
$\int H(z)\prod_j f(z_j)\,dz=0$ for every smooth density $f$.
For any $N$ smooth compactly supported densities $f_1,\ldots,f_N$,
substitute their mixture with arbitrary positive weights normalized to
sum one. Homogeneity makes the resulting degree-$N$ polynomial zero
on the positive orthant. Its coefficient of the product of all $N$
weights is $N!\int H(z)\prod_j f_j(z_j)\,dz$, which is therefore zero.
Taking approximate identities at Lebesgue points (or using the
separating product test functions) gives $H=0$ almost everywhere.
Coordinatewise monotonicity again gives a prefix almost everywhere.
Fubini, holding $d$ fixed and varying the inserted score $s$, implies
$1\{s\le T(d)\}=1\{s<d_{(k)}\}$ for almost every $(d,s)$.
Two thresholds that agree for almost every trial score are identical,
so $T(d)=d_{(k)}$ almost everywhere. Continuity upgrades this to equality
on the distinct-score domain. QED.

**Interpretation.** Exact distribution-free coverage at the attainable
rank levels is incompatible with deterministic monotone interpolation
of the *final residual threshold* away from the order statistic. For
all exchangeable laws even conservative validity cannot make this
threshold smaller. This does not prohibit a smooth score model, a
separate calibration sample, randomization, approximate validity, or
a smooth predictive CDF that preserves the certified knots. Nor does
the proof of B establish the one-sided inequality under i.i.d. laws
alone: a nonnegative integral against all product laws need not imply
a nonnegative symmetric integrand. Equality, not inequality, is what
allows polarization.

### A statistical efficiency price, not just a uniqueness claim

Take a genuinely smooth submodel: i.i.d. $S_i\sim N(\mu,\sigma^2)$ with
known $\sigma>0$ and unknown $\mu$. Let $k_N/N=c_N\to c\in(0,1)$ with
$1\le k_N<N$. Write $z_N=\Phi^{-1}(c_N)$, $z=\Phi^{-1}(c)$, and let
$q_N=\mu+\sigma z_N$ be the oracle conditional quantile.

The unique deterministic monotone exact distribution-free rule from A/B
is the order statistic. Its asymptotic mean-squared error is

$n\,\mathbb E(T_{\rm rank}-q_N)^2
\longrightarrow \sigma^2\frac{c(1-c)}{\phi(z)^2}.$

The smooth location-model rule

$T_{\rm G}=\overline S+\sigma\sqrt{1+1/n}\,z_N$

has exact marginal coverage $c_N$ for every $\mu$ in the Gaussian model,
since $(S_N-\overline S)/(\sigma\sqrt{1+1/n})$ is standard normal.
It is also symmetric and coordinatewise nondecreasing, and

$n\,\mathbb E(T_{\rm G}-q_N)^2\longrightarrow\sigma^2.$

(The Gaussian threshold's bias is $O(1/n)$.) At $c=0.9$, the ratio of
the rank rule's asymptotic MSE to the smooth rule's is approximately
$2.92$. At $c=0.5$ it is $\pi/2$. These are standard sample-quantile
asymptotics; for Gaussian samples the needed second-moment convergence
follows from binomial order-statistic tail bounds. The first-order
ratio also applies to expected excess pinball loss: the population
loss expanded about $q_N$ is
$f(q_N)(t-q_N)^2/2+o((t-q_N)^2)$, and the Gaussian tails control the
remainder in expectation.

Even the weaker requirement of at-least-$c_N$ coverage for *every
exchangeable law* forces any rule in A's class to be at least
$T_{\rm rank}$ pointwise. Consequently its squared error is at least
$(T_{\rm rank}-q_N)_+^2$, giving an asymptotic lower bound on $n$ times
MSE of $\sigma^2 c(1-c)/(2\phi(z)^2)$ by the centered quantile CLT and
nonnegative-moment lower semicontinuity. At $c=0.9$ this is about
$1.46\sigma^2$, still strictly larger than the model-based limit.
This last one-sided conclusion uses all exchangeable laws, not merely
smooth i.i.d. laws.

This is a concrete efficiency separation at matched exact coverage:
universal rank validity versus a smooth model-based calibration rule.
It is a constant-factor separation in a parametric submodel, not a
general nonparametric rate separation; the smooth rule earns its
certificate only under its Gaussian assumption. The point is that
demanding the broader certificate can rule out the more efficient
calibration *even when the smooth model is correct*. No theorem here
requires the forecaster to use an empirical law as its predictive density.

## 2. Fixed-test-mass weighted rank fails even for a pivotal score

Let the $N$ scores be i.i.d. continuous and independent of all features.
Choose nonnegative calibration weights $w_1,\ldots,w_n$ measurable in
features alone, and fix the test weight $a=1/N$ with
$\sum_i w_i=1-a$. Let $V$ be independent Uniform(0,1). Define the naive
randomized upper-tail weighted p-value

$$P=aV+\sum_{i=1}^n w_i 1\{S_i>S_N\}.$$

**Proposition C.** At level $a$,

$$\Pr(P\le a)\ \ge\ a+\frac1{Nn}\mathbb E\sum_{i=1}^n(1-w_i/a)_+.$$

Thus any nonuniform weights with positive probability make this rule
anti-conservative. Uniform weights give an exactly uniform p-value.

**Proof.** Conditional on the weights the score ordering is a uniform
permutation. The test score is largest with probability $1/N$, in which
case $P=aV$ always passes the rejection threshold. It is second-largest
with probability $1/N$; conditional on that event the unique greater
calibration score has a uniformly chosen label $i$. Its contribution
to the rejection probability is $(1-w_i/a)_+$. Remaining ranks contribute
nonnegative terms. Take expectations. Since the average weight is $a$,
nonuniformity implies at least one below-average weight. For uniform
weights the p-value is a uniform mixture over the $N$ adjacent
intervals of length $1/N$. QED.

This is not a theorem about the ordinary deterministic weighted quantile,
and it assumes a fixed test mass. In particular it does not invalidate
kernel methods whose test mass is normalized with the local weights.

## 3. A nonvanishing marginal coverage deficit for naive kernel quantiles

Let $c=1-\alpha$, $0<\alpha<1$, and choose any cross-weight
$0<\rho<1$. Let $X$ have two values A and B, with masses
$p=1-q$ and $q$. Take continuous scores with disjoint ordered supports:
all A scores are below all B scores. Use any symmetric localizer with
diagonal weight 1 and cross-weight $\rho$ (a Gaussian kernel can realize
any such $\rho$). For a test feature $x$ take the nominal weighted
$c$-quantile of the calibration scores plus a unit mass at infinity,
normalizing by the total weight. This is the unadjusted baseLCP rule.

**Proposition D.** For every $\alpha,\rho\in(0,1)$, select

$$\frac{\rho\alpha}{1-\alpha+\rho\alpha}<q<\alpha.$$

Then the marginal coverage of this rule converges as $n\to\infty$ to

$$c-\rho(\alpha-q)<c.$$

Consequently it fails finite-sample distribution-free marginal validity
for all sufficiently large $n$. The deficit is not a finite-sample
order-statistic effect.

**Proof.** The unit test mass vanishes in the limit. By the strong law,
the local empirical CDF at A converges to
$(p F_A+\rho q F_B)/(p+\rho q)$, and at B to
$(\rho p F_A+q F_B)/(\rho p+q)$. The displayed condition on $q$ puts the
nominal threshold strictly inside the A support for an A test point,
and strictly inside the B support for a B test point. For example, use
uniform scores on [0,1] and [2,3]; the same argument works for smooth
densities strictly positive on the interiors of separated supports.
The limiting conditional coverages are

$$C_A=c(1+\rho q/p),\qquad C_B=c-\alpha\rho p/q.$$

The strict inequalities ensure the quantiles are uniquely defined at
interior points with positive density (choose the stated score laws).
The usual quantile convergence or the conditional binomial argument
below then yields convergence of coverage. Averaging gives

$$pC_A+qC_B=c+\rho(cq-\alpha p)=c-\rho(\alpha-q).$$

QED.

Example: $\alpha=0.1,\rho=0.5,q=0.075$ gives limiting conditional
coverages $0.9364864865$ and $0.2833333333$ and marginal coverage
$0.8875$ instead of $0.9$. No drift, no dependence, no model fitting.

The two-point design is compatible with a smooth conditional-law
extension: between the two covariate points interpolate their score
densities using a smooth mixing function constant near the endpoints.
The TV distance between the two mixtures is at most the difference in
mixing coefficients, giving Hölder continuity for $0<s\le1$ on a
bounded domain. The example uses a fixed bandwidth; it does not imply
that a shrinking bandwidth has a nonvanishing deficit. With smooth
atomless feature distributions concentrated in small disjoint
neighborhoods of the two points, the population local CDFs and their
interior quantiles converge to the two-point calculation as the
neighborhoods shrink, so the strict deficit persists for sufficiently
small neighborhoods. This last extension assumes a continuous positive
kernel near the two groups and score laws constant within each
neighborhood.

### Exact finite-n calculation (no simulation)

Let $M$ be the number of A calibration scores; $M\sim
\mathrm{Binomial}(n,p)$; write $L=n-M$. Conditional on $M=m$, define

$$t_A=c(1+m+\rho L),\qquad t_B=c(1+L+\rho m).$$

The test score's rank within its own group is uniform among $m+1$ or
$L+1$ positions. As all A scores precede B scores, conditional coverage is

$$C_{A,n}(m)=\min(1,\lceil t_A\rceil/(m+1)),$$
$$C_{B,n}(m)=\max(0,\min(1,\lceil t_B-\rho m\rceil/(L+1))).$$

These expressions include the infinite-threshold case. Average over
the binomial counts and test feature. The accompanying Python script
uses exact rational threshold arithmetic and a stable binomial
recurrence (probabilities computed in floating point).

## 4. What remains open

The useful next theorem is a *rate or finite-sample excess risk*
comparison of specific architectures on a smooth local alternative class,
not an impossibility theorem for all conformal prediction. For example,
fix a pretrained score and compare its unsmoothed empirical quantile to
a smooth shrinkage estimate under a proper distributional score or
quantile loss, separating the price of exact calibration from ordinary
estimation error. Proposition A gives the exact admissible threshold
under exchangeability and deterministic monotonicity; B gives uniqueness
for exact i.i.d. smooth-law equality. Neither says that a distribution-free
marginal certificate is incompatible with minimax-rate conditional
estimation of a smooth score on another fold.

Prior art: Lei and Wasserman, Distribution-free prediction bands for
non-parametric regression (2014); Guan, Localized conformal prediction:
a generalized inference framework for conformal prediction (2023),
https://arxiv.org/abs/2106.08460; Hore and Barber, Conformal prediction
with local weights: randomization enables robust guarantees (2025),
https://academic.oup.com/jrsssb/article/87/2/549/7889096. In particular
baseLCP undercoverage is already known; the quantitative two-group
formula is a transparent illustration, not a claim of discovery.

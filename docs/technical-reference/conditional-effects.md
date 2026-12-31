# Conditional effects

## What this solves

`ConditionalContrast` reports how a contrast of two treatment arms varies with a declared set of
baseline modifiers $V \subseteq W$. With a finite basis $\varphi(V)$ declared before the fit, the
target is the projection of the conditional contrast onto $\operatorname{span}(\varphi)$, a
coefficient vector of fixed dimension with an efficient influence curve. TMLE targets it, and
the coefficients, the curve $\varphi(v)^\top\beta$ at declared points, a simultaneous band over
a declared grid, and a Wald test of the non-constant terms all carry intervals.

| output | interval | why |
| --- | --- | --- |
| projection coefficients on either scale, with or without missing outcomes | Wald, with the joint covariance | a pathwise-differentiable parameter of fixed dimension whose remainder is a product of nuisance errors |
| heterogeneity test | joint Wald test of the non-constant terms, read against the law of the statistic with an estimated covariance ([joint test](inference.md#joint-test-of-projection-coefficients)) | a fixed-dimension stack of the coefficients |
| curve $\varphi(v)^\top\beta$ at declared points; band over a declared finite grid | pointwise Wald; multiplier band | linear in $\beta$; the shipped multiplier band over a fixed finite set |
| risk difference and calibration of a fixed external score, and the paired risk difference of two (`assess_score`, `compare=`), on either scale | Wald, from one TMLE fit | the efficient influence curve of the risk at a fixed function, and its difference for two; the calibration is a projection onto $(1, s(V))$ |
| the conditional effect itself, with no basis (`model=None`), by `method="ep"` | none: `predict(interval=True)` refuses | not pathwise differentiable; the EP learner's theorems give rates, not a limit law |

The [user guide page](../user-guide/conditional-effects.md) gives the workflow. Two tutorials fit
these outputs: [who gains most from a coupon](../examples/conditional-effects.ipynb) (the EP curve,
a `Cosine` projection, the score checks and a log-CRR projection on `Linear`) and
[effects by group](../examples/subgroup-effects.ipynb) (projections on `Indicators` and on
`Additive(Indicators, Linear)` with the band and the test, a controlled direct effect by group,
`strata=`, and a log-CRR projection on `Indicators`).

## Estimands

For a binary treatment, or the declared pair $t, r$ of a multi-valued one, write
$\bar Q(a, W) = E[Y \mid A = a, W]$ and $\tau(W) = \bar Q(t, W) - \bar Q(r, W)$. The modifiers
are a subset $V$ of the adjustment columns $W$, and $\varphi(V) \in \mathbb{R}^p$ is a known
basis.

**CATE projection** (`scale="difference"`, reported as `cate_projection[term]`). With
$M = E[\varphi(V)\varphi(V)^\top]$ invertible,

$$
\beta_0 = M^{-1} E[\varphi(V)\,\tau(W)] = \arg\min_b E\big[\{E[\tau(W)\mid V] - \varphi(V)^\top b\}^2\big],
$$

the best linear projection of $E[\tau(W) \mid V]$ onto the basis. The working model need not be
correct. With $\varphi = (1)$ it is the ATE.

**log-CRR projection** (`scale="log_ratio"`, reported as `log_crr_projection[term]`).
$\beta_0$ solves

$$
U(\beta) = E\big[\varphi(V)\{(\bar Q_t + \bar Q_r)\,\operatorname{expit}(\varphi(V)^\top\beta) - \bar Q_t\}\big] = 0,
$$

the minimizer over $\{\varphi^\top b\}$ of the log-CRR risk
$E[(\bar Q_t + \bar Q_r)\log(1 + e^{\theta}) - \bar Q_t\,\theta]$, whose minimizer over all
functions of $V$ is $\log E[\bar Q_t \mid V] - \log E[\bar Q_r \mid V]$ (van der Laan, Carone and
Luedtke, Section 2.2, Example 2). The risk is strictly convex (their Lemma 16). With
$\varphi = (1)$, $\beta = \log(E\bar Q_t / E\bar Q_r)$, the marginal log risk ratio. It needs
$\bar Q(a, W) > 0$ for both arms.

On a continuous outcome with `q_bounds=(a, b)` the difference scale is reported on the outcome's
scale, $b - a$ times the contrast of the scaled outcome. The log ratio needs $a = 0$, because a
ratio of means is not invariant to a shift; `scale="log_ratio"` with a lower bound other than 0
is refused before any fit.

## Identification

The conditions are the shipped point-treatment ones: consistency, no interference, no unmeasured
confounding given $W$, and positivity for the two compared arms. Then
$E[Y^t - Y^r \mid V] = E[\tau(W) \mid V]$ and $E[Y^a \mid V] = E[\bar Q(a, W) \mid V]$, which
holds only when $V$ is part of $W$. A modifier outside the adjustment set is therefore refused:
adding it to $W$ is a different adjustment set, and it can break no unmeasured confounding. With
missing outcomes, add missingness at random given $(A, W)$ and $\Pi(a, W) > 0$, the shipped
missing-outcome conditions; $\bar Q$ is then the regression among observed rows. The source
states no identification list. `_CONDITIONAL_CONTRAST_ID` in
[`targets/builtin.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/targets/builtin.py)
records these conditions, with a known basis, an invertible $M$, a bounded outcome and strong
positivity.

## Influence curves

Write $s(A) = 1\{A = t\} - 1\{A = r\}$, which is 0 on a third arm, and

$$
\tilde D = \frac{s(A)\,\Delta}{g(A \mid W)\,\Pi(A, W)}\{Y - \bar Q(A, W)\} + \tau(W),
$$

with $\Delta = \Pi = 1$ when every outcome is observed.

**CATE projection.** $E[\varphi\tau]$ is a mean with the known weight $\varphi(V)$, so its
efficient influence curve is $\varphi\tilde D - E[\varphi\tau]$. $M$ is a mean of a known
function of $V$. The delta method on $(M, m) \mapsto M^{-1}m$ gives

$$
\mathrm{IC}_\beta = M^{-1}\Big[\varphi(V)\{\tau(W) - \varphi(V)^\top\beta\} + \varphi(V)\,\frac{s(A)\,\Delta}{g(A \mid W)\,\Pi(A, W)}\{Y - \bar Q(A, W)\}\Big].
$$

Van der Laan, Carone and Luedtke, Section 4, Example 1, identify this estimator, the debiasing
regression with a linear class of fixed size, as a TMLE of the best linear projection.

**log-CRR projection.** $U$ is linear in $\bar Q$. With $\eta = \varphi(V)^\top\beta$, its
influence curve at fixed $\beta$ is

$$
\mathrm{IC}_U = \varphi\{(\bar Q_t + \bar Q_r)\operatorname{expit}(\eta) - \bar Q_t\}
+ \varphi\,\frac{\Delta}{g(A \mid W)\,\Pi(A, W)}\big[1\{A = r\}\operatorname{expit}(\eta) - 1\{A = t\}\{1 - \operatorname{expit}(\eta)\}\big]\{Y - \bar Q(A, W)\} - U,
$$

and the implicit-function step gives $\mathrm{IC}_\beta = -J^{-1}\mathrm{IC}_U$ with
$J = E[\varphi\varphi^\top(\bar Q_t + \bar Q_r)\operatorname{expit}(\eta)\{1 - \operatorname{expit}(\eta)\}]$.

Both curves enter the engine through the MSM machinery: the clever covariate carries one column
per basis term, the fluctuation solves one score equation per coefficient, and on the log-ratio
scale the fluctuation and the projection alternate until both equations hold. The alternation stops
on the largest shift of $\varphi(V)^\top\beta$ over the rows of positive weight, relative to its
size, so the last round does not depend on the units of the modifiers. The one-step walk, a step
bound and a declared stopping rule do not read the coding of the basis either
([columns the user codes](point-treatment-tmle.md#columns-the-user-codes)).

### Known assignment probabilities for log ratios

With complete point-treatment data and unchanged known assignment probabilities in the target
population, log-ratio calibration and projection use residual-corrected arm totals for the interval
derivative. The point estimate stays the same. A small sample can give negative totals. We blend
toward the fitted derivative when needed for stability. These intervals remain experimental.

Existing safeguards can withhold an interval even on ordinary data. In trials with few events,
5 of 703 previously reported intervals disappeared and one became available. In most designs
almost none is lost. When one arm has hardly any events at one end of the score, about one in
five disappeared at 120 rows and one in forty at 600.

On the six-score law in the derivative test, the independent screen lost 74 of 387 intervals
and gained 31 at 120 rows. With logistic regression at 600 rows it lost 5 of 211 and gained
none. We never weaken or bypass safeguards or choose a matrix according to whether it gives
an interval. The [cluster study](method-evidence/few-cluster-point-estimands.md#the-replaced-log-ratio-projections)
fitted its log-ratio projections again with this derivative, and no cluster count from which an
interval loses its experimental label changed.

Write $X=\varphi(V)$ or $(1,S)^\top$ for one fixed external score, $e=\operatorname{expit}(X^\top\hat\beta)$
and $v_i=w_i/\sum_j w_j$ on the rows of this projection. In original outcome units, set
$d_a=q_a+1\{A=a\}(Y-q_a)/g_a$ with the final targeted predictions $q_a$. The score is
$U=X[(d_t+d_r)e-d_t]$. Its derivative and the fitted derivative are

$$
A_1=\sum_i v_i X_iX_i^\top e_i(1-e_i)(d_{it}+d_{ir}),\qquad
B=\sum_i v_i X_iX_i^\top e_i(1-e_i)(q_{it}+q_{ir}).
$$

Skip zero mass. Symmetrize both matrices and scale each entry $jk$ by dividing by
$\sqrt{B_{jj}B_{kk}}$ for the generalized eigenvalues. For their minimum $m$ relative to
$B$, halve $k$ from 1 until $1-k+km\ge\lVert v\rVert_2$. Use zero on underflow or if the
floor rounds to one and $m$ falls below it. Both scaled $B$ and scaled $J=(1-k)B+kA_1$
must admit Cholesky factors. Invalid matrices raise a data error.

The first-order curve is $-w J^{-1}U/Ew$. Use $J$ also in the joint coefficient map
and the projection fluctuation metric. Local leverage still reads the fitted equations.
Sum within independent clusters, with expected cluster mass as denominator, keeping
row weights in the blend. Each stratum, fold and score uses its own matrix.

The gate reads the whole fit, including zero-weight rows for truncation. A varying-weight
sample-law declaration estimates a tilted mechanism. It stays outside this rule, as do
missing data, observation mechanisms, intermediates, two-phase and case-control designs.

Assume consistency, exchangeability given baseline variables including $X$, overlap,
bounded nonnegative outcomes and bounded fixed-dimensional regressors. Require a
unique regular finite solution with positive definite truth and limiting fitted derivatives.
Under the weighted law, the conditional mean of $d_a$ equals the true arm mean for
any fixed regression when $g_a$ is correct. This gives the correct limiting derivative
even with a wrong regression. The full correction then wins asymptotically as the
largest mass share vanishes. Efficiency at a wrong regression does not follow.

Require stable common square-integrable limits in score norms, a derivative law of large
numbers, stochastic equicontinuity, a consistent root and solver error negligible relative
to the inverse square root of the independent unit count. Unit sums need a central limit
theorem with no dominant clusters or weights. Use fixed cluster-disjoint folds with
nonvanishing shares and a regular smooth finite-dimensional update, or Donsker or
equivalent stability in sample. For separate fold solves, expansion about each fold root
uses the same limiting fitted derivative, giving the mass-weighted expansion on pooling.

These conditions give no new guarantee for few clusters, early stops, repeat medians or bootstrap intervals.

## Remainders

With cross-fitted nuisances and the pooled fluctuation, the CATE projection's second-order
remainder is

$$
M^{-1} P_0\Big[\varphi(V) \sum_{a \in \{t, r\}} s(a)\,\frac{(g_0\Pi_0 - g_n\Pi_n)(a, W)}{(g_n\Pi_n)(a, W)}\,(\bar Q_0 - \bar Q_n^*)(a, W)\Big],
$$

a product of the two nuisance errors. The submodel's features $s(A)\varphi(V)$ are fixed and
known, so the estimator does not regress on an estimated index, and the remainder is not of the
linear-remainder form. It is identically 0 with a known treatment mechanism and no missing
outcomes.

The log-CRR remainder at fixed $\beta$ is the same product with weight
$\varphi(V)\{\operatorname{expit}(\eta) - 1\{a = t\}\}$, plus the $O(\lVert\beta_n - \beta_0\rVert^2)$
term of a Z-estimator. With estimated assignment, intervals require both nuisance limits and the product rate.
One consistent nuisance suffices for the point. With [unchanged known assignment](#known-assignment-probabilities-for-log-ratios)
the product vanishes even at a wrong regression limit.

The score assessment's parameters have the same product remainder with weight $c_a(W)$ (see
[External scores](#external-scores)), and it is not of the linear-remainder form either: the
fluctuation's features are known functions of the fixed scores, and the only estimated quantity
inside them, the log-ratio calibration $\beta_k$, enters quadratically. A single score's risk
difference adds the error of its best constant. On the difference scale that is
$(\widehat{\mathrm{ATE}} - \mathrm{ATE})^2$. On the log-ratio scale $c_n$ minimizes the estimated
risk among constants, so the row is biased upward by about
$\operatorname{Var}(R_n'(c_0))/(2R''(c_0))$, which is $O(1/n)$, and its curve evaluated at $c_n$
overstates the SE slightly. The [score-assessment study](method-evidence/score-assessment.md)
measured 0.09 to 0.13 SD of bias on the calibration groups' log-ratio rows at n = 4,000 (0.08
to 0.10 under a wrong outcome regression) and 0.03 to 0.05 SD on the difference scale at 2,000. The paired row carries neither term, because the constant cancels.

## Controlled direct effects

`ControlledDirectEffect(intermediate=z, contrast=ConditionalContrast(..., model=basis))`, on a
design that declares a binary intermediate $Z$ and $z \in \{0, 1\}$, projects the controlled
direct effect at $Z = z$ onto the basis. With
$\tau_z(W) = \bar Q(t, z, W) - \bar Q(r, z, W)$ and $\bar Q(a, z, W) = E[Y \mid A = a, Z = z, W]$,
the difference-scale target is $\beta_z = M^{-1}E[\varphi(V)\tau_z(W)]$, and the log-ratio target
solves the log-CRR equation of [Estimands](#estimands) at $\bar Q(\cdot, z, W)$. The coefficients
keep the names of the total-effect projection, the summary states the level held fixed, and the
curve's target sentence ends with it. The two levels are different parameters. An engine fit
with `intermediate=` returns both, keyed by level, from one set of nuisances.

Identification is that of the scalar controlled direct effect
([point-treatment TMLE](point-treatment-tmle.md#missing-outcomes-and-controlled-direct-effects)): consistency, no
unmeasured confounding of $A$ given $W$ and of $Z$ given $(A, W)$, positivity
$g(a \mid W)\,q_z(a, W)\,\Pi(a, W) > 0$, and outcomes missing at random with $\Delta$ independent
of $Z$ given $(A, W)$. Then $E[Y(a, z) \mid W] = \bar Q(a, z, W)$, and averaging over $W$ given
$V \subseteq W$ gives the conditional controlled effect. With
$H_a(O) = 1\{A = a\}1\{Z = z\}\Delta/\{g(a \mid W)\,q_z(a, W)\,\Pi(a, W)\}$ the difference-scale
influence curve is

$$
\mathrm{IC}_{\beta_z} = M^{-1}\Big[\varphi(V)\{\tau_z(W) - \varphi(V)^\top\beta_z\} + \varphi(V)\sum_{a \in \{t, r\}} s(a)\,H_a(O)\,\{Y - \bar Q(a, z, W)\}\Big],
$$

and the log-ratio curve is $-J_z^{-1}$ times the analogous stack with $c_a(V)$ in place of
$s(a)\varphi(V)$ and $J_z$ the Jacobian at $\bar Q(\cdot, z, W)$. The clever covariate is
$c_a(V)H_a(O)$ on the observed row and $c_a(V)/\{g\,q_z\,\Pi\}$ on the counterfactual rows, which
predict at $Z = z$. The remainder is the product form of [Remainders](#remainders) with
$(g\,q_z\,\Pi)_0/(g\,q_z\,\Pi)_n - 1$ as the mechanism error, so the interval needs every factor and
the outcome regression to converge at the product rate. One consistent side gives a consistent
point estimate and no interval claim.

Three of the covariate's terms vanish when the outcome regression is correct: the selection
$1\{Z = z\}$, the density $q_z$ and $1/\Pi$. Two more vanish on special laws: averaging the
contrast over the $Z = z$ rows when $\tau_z$ is in the basis span, and predicting at the observed
$Z$ when $\bar Q$ does not depend on $Z$. `tests/unit/test_cde_projection.py` holds a witness for
each on a discrete law whose $\tau_z$ is not linear: the fit reproduces the exact projection at
both levels and on both scales, and each mutant misses it by a tabled vector, the covariate
mutants at an arm-specific wrong outcome regression where the full covariate still recovers the
truth. The same file fits the pooled and per-arm outcome regressions, row weights, clusters, the
pair of a three-arm treatment, repeats and the full-refit bootstrap.

The stacked cross-fitted fit, a declared treatment law, `randomized=True` and fold-wise targeting
(`targeting_scheme="fold"`) each reproduce the projection exactly on the same law, also at a wrong
outcome regression. The fold-wise check groups six whole copies of the law into three folds,
because a fold's own fluctuation reads its cell imbalance on a random split. A fold that holds no
row of a rare modifier level leaves the estimate in place and has
[no coefficients of its own](msm-projections.md#a-validation-fold-without-the-feature). The registered
[`projection-evidence`](method-evidence/projection-evidence.md) study measures the stacked
cross-fitted fit with a per-arm outcome regression at both levels on both scales, with a control
for each vanishing term, so that fit reads `supported` on rows `T49.intermediate` and
`T50.intermediate`. Every other CDE composition reads `experimental`, among them a declared
treatment law, `randomized=True` and fold-wise targeting. The refusals it meets are in
[Refusals](#refusals).

## Curve, band and heterogeneity test

The curve at a declared point is $\varphi(v)^\top\hat\beta$, with standard error
$\{\varphi(v)^\top\hat\Sigma\varphi(v)\}^{1/2}$ from the joint covariance. Over a declared finite
grid $v_1, \dots, v_K$ the band is the shipped multiplier band of the curves
$\varphi(v_k)^\top\mathrm{IC}_\beta$, Rademacher by default. A conditional multiplier central limit theorem for a fixed number of jointly normal estimates
makes it valid over a fixed finite set, as the
[reference list](../references.md#point-treatment-and-stochastic-interventions) records for the
shipped band. A point
outside a declared domain is refused unless `Modifiers(outside="clip")` maps it to the nearest
end, for the fit and for prediction alike.

The band carries its own support label (`CurveBand.support`), classified from the fit's key with
the band's multiplier kind and draw count, so it reads `supported` only where a registered study
measured the joint coverage of that band on that key, and the coefficients' label says nothing
about it. The summary's band note says which. The registered
[`projection-evidence`](method-evidence/projection-evidence.md) study measured the Rademacher band
with 1,000 draws on the `T49`, `T50`, `T49.clustered` and `T49.repeats` keys, each beside a
pointwise control whose joint coverage fell below 0.95. That band reads `supported` on those four
keys, and any other multiplier kind, draw count or key reads `experimental`.

`heterogeneity_test()` tests $\beta_j = 0$ for every term except the intercept, with the Wald
statistic $T$ of the $q$ tested terms. The reference allows for the estimated covariance, so a
fit whose test rests on few rows or clusters gets a larger p-value than the chi-square gives
([joint test](inference.md#joint-test-of-projection-coefficients)). A large fit on rows, where no
row holds much of the variance, reads the chi-square itself, and a test of one term returns that
coefficient's own p-value.

A clustered fit below 40 effective clusters has $\nu$ degrees of
freedom ($J - 2$ at equal cluster masses,
[the effective number of clusters](inference.md#the-effective-number-of-clusters)). Its p-value is
at least that of the Hotelling law, $T(\nu - q + 1)/(\nu q)$ against $F(q, \nu - q + 1)$. A basis
with $q > \nu$ has no such reference and is refused there. A joint covariance of rank below $q$, as when the outcome
is constant within each arm, is refused on every fit, and so is a test of a coefficient that fewer than 3
units decide. The test is of the absence of variation along the basis, not the absence of
heterogeneity.

### Thin features

A coefficient rests on the rows where its feature varies, and an interval at a curve point on the
rows that decide that point. The influence curve carries the
[leverage correction](inference.md#leverage-of-a-projection-coefficient) of those rows. When fewer
than 40 rows or clusters decide an estimate, its interval reads a Student $t$ on their number.
When fewer than 3 do, the estimate keeps its value and has no interval
(`few_deciding_units_plugin`). The same holds when the rows that decide it show no variation in the outcome, such as
a level where one arm has no event ([rows of one outcome value](inference.md#rows-of-one-outcome-value)).

Every other coefficient and point keeps its own reference, so a
dense point has an interval beside a thin one. A curve's band needs every point dense:
`curve.band()` refuses a grid with a thin point and names the reason, which
`curve.band_refusal(grid)` returns without raising. If a feature is on in few rows, merge its level
with another, drop the feature, or use cross-fitting.

## The EP learner

`method="ep"` (`EPMethod`, `cleverly/estimators/ep.py`) is the efficient plug-in learner of
van der Laan, Carone and Luedtke (arXiv:2402.01972v2, "EPL" below). It runs in three steps.

1. **Nuisances.** The cross-fitted $\bar Q_n(a, W)$, $g_n(a \mid W)$ and, with missing
   outcomes, $\Pi_n(a, W)$ of the shipped point fit, each row with its own out-of-fold fit,
   $g$ truncated at the resolved `g_bounds` and $\bar Q$ clipped into its
   [outcome floor](point-treatment-tmle.md#the-outcome-floor) on the scale `q_bounds` declares.
2. **Debiasing** (EPL Algorithm 2 and App C.1, Method 1). One pooled logistic regression of
   the scaled outcome on features $x$, with offset $\operatorname{logit}\bar Q_n(A, W)$ and
   weight $\Delta w / \{g_n(A \mid W)\Pi_n(A, W)\}$. On the difference scale
   $x = (1\{A = t\} - 1\{A = r\})\varphi_k(V)$; on the log-ratio scale
   $x = (1\{A \in \{t, r\}\}\varphi_k, 1\{A = t\}\varphi_k)$, which span the blocks
   $H_1 = 1$ and $H_2 = -a$ of EPL eq (3). Its score is zero at the fit, which is EPL's
   equations (6), and the updated $\bar Q^*$ stays inside $(0, 1)$. Rows of a third arm carry
   no feature.
3. **Final stage** (EPL Algorithm 3). On the difference scale, least squares of
   $\bar Q^*(t, W) - \bar Q^*(r, W)$ on $\varphi_k(V)$, times $b - a$ of the declared outcome
   range, or a declared `final_learner` on the modifier columns. On the log-ratio scale, the
   logistic regression of $p = \bar Q^*_t / (\bar Q^*_t + \bar Q^*_r)$ on $\varphi_k$ with
   weight $T = \bar Q^*_t + \bar Q^*_r$ (EPL Section 3.2), or a declared `final_learner`
   classifier. Because $w T \ell(p, m) = (w \bar Q^*_t)(-\log m) + (w \bar Q^*_r)(-\log(1 - m))$
   for the log loss $\ell$, that risk is the weighted log loss of the doubled set in which
   each row appears with label 1 and weight $w \bar Q^*_t$ and with label 0 and weight
   $w \bar Q^*_r$. The classifier is fitted on that set, the two rows of a pair sharing one
   `groups` code, and the curve is the logit of its class-1 probability (read through
   `classes_`), clipped to $[\min_i p_i, \max_i p_i]$. A learner saturated in $V$ is never
   clipped at the fit's rows; a smoother class or an extrapolation can be, and the result
   records the clipped share of its rows as `ep_clipped_share`.

The sieve is `Sieve(basis, size=...)`, by default `Sieve.default(modifiers)`: additive cosines
of each continuous modifier and indicators of each categorical one, up to 6 terms per
component. A fixed size, or a schedule $n \mapsto k(n)$ declared before the fit, is used as
given. `size="cv"` chooses $k$ by EPL Algorithm 4: the cross-validated one-step risk
$P_n[\theta^2 - 2\theta(D_t - D_r)]$, or $P_n[(D_t + D_r)\log(1 + e^\theta) - D_t\theta]$ on
the log-ratio scale. Each training fold refits the nuisances by an inner cross-fit of 5 folds
(clusters kept whole) before it debiases and fits the curve at each size, and the held-out
fold's risk uses the outer out-of-fold pseudo-outcomes. No nuisance and no curve that is
evaluated on a fold saw that fold, which is EPL's own remedy for the leakage it notes after
Algorithm 4. The result records the sizes, the risks, the chosen size and the inner seeds.

What the theory claims, by configuration:

| configuration | claim |
| --- | --- |
| difference, fixed size $k$, default final stage | the projection onto $\operatorname{span}(\varphi_k)$, the target of the TMLE projection: the EP coefficients solve both parts of its efficient estimating equation, $P_n\varphi\{(2A - 1)(Y - \bar Q^*)/g\} = 0$ and $P_n\varphi(\tau^* - \varphi^\top\beta) = 0$. Consistent if either nuisance is; no interval |
| difference, a declared schedule $k(n)$ | EPL Theorems 4 and 5 under their conditions C1 to C6, which the user must judge, for empirical risk minimisation over a fixed, uniformly bounded convex class $\mathcal F$ that meets C4. The default final stage is least squares over the growing, unbounded span of $\varphi_{k(n)}$, so the user must also judge that it behaves as such a class. Then: a rate, and $\lVert\theta^*_n - \theta_{n0}\rVert = o_p(E\lVert\theta_{n0} - \theta_0\rVert)$ for the oracle DR-learner $\theta_{n0}$ |
| log ratio, a declared schedule $k(n)$ | EPL Theorems 4 and 5 under C1 to C6 for the log-CRR risk of eq (3), whose population risk is strictly convex (Lemma 16), with the same caveat on the final stage, a weighted logistic regression over the span of $\varphi_{k(n)}$. The one-step empirical risk need not be convex (Section 3.2) |
| `size="cv"` (the default) | none: EPL proves no theorem for the selected size (Section 5.1) |
| a declared `final_learner` | none: the theorems cover least squares over a declared convex class (Section 7.1) |
| log ratio, fixed size | the log-CRR projection's target, but the two-block debiasing does not solve that projection's efficient score $\varphi\{\operatorname{expit}(\eta) - 1\{A = t\}\}$, so no root-$n$ claim |
| any EP curve | no interval: `predict(interval=True)` raises the R1 refusal |

With `model=None` on the difference scale the curve is clipped to $[-(b - a), b - a]$, where
the target lies, and the result records the clipped share. With `model=` declared the target is
that projection and nothing is clipped.

An EP curve's sensitivity and truncation rows are resolved against the `method="tmle"`
projection on the curve's own basis, and redirect to it where its row runs
([assessing a curve](#assessing-a-curve)). That projection is a related estimand and not always
the same one. On the difference scale, with a fixed sieve size and the default
least-squares final stage, the EP curve and that projection target the same best approximation
of the CATE in the basis. With a size chosen by cross-validation or a declared `final_learner`
they do not. The average effect in a subgroup, which an average of the curve would estimate, is
fitted directly: `PointTreatment(..., strata=[s])` with `ATE()` gives one estimate per level of a
declared baseline column, and a projection on the subgroup indicators with no intercept column
gives each subgroup's average as a coefficient. A subgroup of a continuous modifier needs a
derived column.

An EP fit reads `supported` only in a composition a registered study measured on the fit's outcome
type (`EP_MEASURED` in `cleverly/estimators/ep.py`, which names the study for each outcome type):
the declared schedule the studies ran, $k(n) = 3 + \lfloor\log_2(n/1000)\rfloor$
(`measured_schedule`; a schedule reads it when it gives the same size at $n = 1{,}000$, $2{,}000$,
$4{,}000$ and at the fit's $n$), with `model=None` on the difference scale on a continuous outcome
(`ep-cate`) or a binary one ([`ep-outcome-types`](method-evidence/ep-outcome-types.md)), or on the
log-ratio scale on a binary outcome (`ep-crr`); or a fixed size with `model=` declared on the
difference scale on a binary outcome (`ep-cate`'s `ep_fixed_obs_4k` cells) or a continuous one
(`ep-outcome-types`). Each runs one outcome regression per arm, two arms, an estimated mechanism and
no weights, clusters or missing outcomes. Every cell ran 5 outer folds, so a fit whose split has
fewer reads `experimental` and names both counts (`EP_MEASURED_FOLDS`); the debiasing regression
pools the rows, so more folds keep the label
([why](cv-tmle.md#the-fold-count-in-the-support-label)). The studies ran `Sieve.default`'s additive
cosines (and `Linear` at a fixed size) on continuous modifiers at 1,000 to 4,000 rows. As in the
projection's rows, the sieve family, the modifiers, the law and $n$ are not in the key: another
family (`BSpline`, `Tensor`, `Indicators`), law or $n$ reads `supported` and rests on the theory
alone, and the reason says so.

A continuous outcome on the log-ratio scale reads `experimental`: `ep-outcome-types` declared and
piloted it and did not run it, because its pilot read EP well above the oracle on the complex laws
with the regression ensemble. The label carries no interval. A size chosen by cross-validation (the default) or a declared
`final_learner` lies outside EPL's theorems and stays `experimental` after any study, and
[F42](../roadmap.md#f42-ep-learner-theory) keeps both claims. So
do a pooled outcome regression, a fixed size with `model=None`, the log-ratio fixed size (its
debiasing does not solve the projection's efficient score), more than two arms and declared
treatment probabilities. Weights, clusters and missing outcomes are implemented (the weighted
law, the cluster as the unit with grouped folds, the $\Delta/(g\Pi)$ weight) without a study
and read `experimental`. `diagnostics.score_equations()` reports each debiasing feature's weighted mean
score before and after the regression.

A fixed `g_bounds` narrower than `(0.01, 0.99)` and than `"auto"` at the fit's effective sample
size reads `experimental` too: the pseudo-outcomes divide by the truncated propensity, and a bound
inside its range leaves a first-order remainder that no study measured. The same rule labels
`assess_score`, whose scores read the ATE fit's truncated propensity.

## External scores

`assess_score` reads a column $s(V)$ computed from declared adjustment columns by a rule fitted
on other rows. From one TMLE fluctuation of an ATE fit on the same study it estimates three
parameters of the score, and with `compare=` the same three of a second score $s_2$ and the
paired risk difference of the two. Each carries a Wald interval from its influence curve.
The score is a column of the study's frame that the `PointTreatment` design gives no role, which
the study keeps for this purpose, or a numeric or boolean adjustment column, read from the
prepared covariates. A `phase_one=` column of a two-phase design that has no other role, and a
known `treatment_probabilities=` column, count as columns with no role here. The study keeps no
other column of the frame beside its prepared data.

**Difference scale.** The risk of a score is $R(s) = E[s^2 - 2s\tau] = E[(s - \tau)^2] - E[\tau^2]$.
The best constant is the ATE, with $R = -\mathrm{ATE}^2$, and the **risk difference**
$R(s) + \mathrm{ATE}^2$ is negative when the score predicts $\tau$ better than the constant does.
The **paired risk difference** is

$$
\psi_{12} = R(s_1) - R(s_2) = E[(s_1 - \tau)^2] - E[(s_2 - \tau)^2],
$$

the difference of the two scores' mean squared errors for the conditional effect, negative when
$s_1$ predicts better. When both scores read only $V$, the $E[\operatorname{Var}(\tau \mid V)]$
terms cancel and $\psi_{12}$ is the difference of mean squared errors for $E[\tau \mid V]$.

**Log-ratio scale.** With $\ell_t(\theta) = \log(1 + e^{-\theta})$ and
$\ell_r(\theta) = \log(1 + e^{\theta})$, the risk is $R_L(s) = E[\bar Q_t\ell_t(s) + \bar Q_r\ell_r(s)]$,
the loss of the log-CRR projection. The best constant is $c = \log(E\bar Q_t / E\bar Q_r)$, and
the paired risk is $R_L(s_1) - R_L(s_2)$. Since
$R_L(s) - R_L(\theta^*) = E[(\bar Q_t + \bar Q_r)\,\mathrm{KL}(\pi_t \,\|\, \operatorname{expit} s)]$
with $\pi_t = \bar Q_t / (\bar Q_t + \bar Q_r)$ and $\theta^* = \log(\bar Q_t / \bar Q_r)$, the
paired risk is a difference of weighted Bernoulli divergences from the true log-CRR.

The **calibration** is the projection of the contrast onto $(1, s(V))$, the CATE or log-CRR
projection with that basis: a slope of 1 and an intercept of 0 say the score is calibrated.

**Influence curves.** Each risk has the form $E[k(W) + c_t(W)\bar Q_t + c_r(W)\bar Q_r]$ with
known weight functions, for example $k = s^2$, $c_t = -2s$, $c_r = 2s$ on the difference scale
and $k = 0$, $c_t = \ell_t(s)$, $c_r = \ell_r(s)$ on the log-ratio scale. Its efficient influence
curve at a fixed $s$ is van der Laan, Carone and Luedtke, Theorem 1 (arXiv:2402.01972v2):

$$
k + c_t\bar Q_t + c_r\bar Q_r - R + \sum_{a \in \{t, r\}} \frac{1\{A = a\}\Delta}{g(a \mid W)\Pi(a, W)}\,c_a(W)\,(Y - \bar Q_a).
$$

The single-score risk difference adds the comparator's curve, $2\,\mathrm{ATE}(\tilde D - \mathrm{ATE})$
on the difference scale and the curve of $R_L(c)$ with $c$ held fixed on the log-ratio scale; the
derivative of $R(c)$ in $c$ vanishes at the best constant, so estimating it adds no first-order
term. The paired curve is the difference of the two single-score curves, and the comparator
terms cancel exactly:
$\mathrm{IC}_{12} = (s_1^2 - s_2^2) - 2(s_1 - s_2)\tilde D - \psi_{12}$ on the difference scale.
The two blocks and the paired row form one fixed-dimension stack on the same rows.

**The TMLE.** The ATE fit supplies cross-fitted $\bar Q^0$, $g$ and $\Pi$. On the difference
scale the columns $\{1, s_1, s_2\}$ are reduced to an orthonormal basis of their span by the thin
SVD of the targeting curves, and one logistic fluctuation of $\bar Q^0$ runs along
$H = \sum_a 1\{A = a\}B_a(W)/(g\Pi)(a, W)$ with numerators $B$ at arm $t$ and $-B$ at arm $r$.
Every parameter on this scale is linear in $\tau$ with features in that span, so one solve
targets all of them. On the log-ratio scale $c_t \ne -c_r$, so the numerators are arm specific:
$(1, 0)$ and $(0, 1)$ for the arm means that fix $c$, $(\ell_t(s_k), \ell_r(s_k))$ for each risk,
and the log-CRR projection's covariate for each calibration. The calibration columns read
$\beta_k$, so the fluctuation and the projection alternate until the relative shift in the
calibrated scores, not in $\beta$, is within tolerance, and a fit that does not settle raises a
`DataError`. Every reported value
is the substitution estimate from the targeted $\bar Q^*$, for example
$\hat\psi_{12} = P_n[s_1^2 - s_2^2] - 2P_n[(s_1 - s_2)(\bar Q^*_t - \bar Q^*_r)]$.

**Score units.** The fit uses $z=(s-\bar s)/d$, with the weighted mean and standard deviation
on rows of positive weight. Those rows alone determine the span. For coefficients $b$ on $(1,z)$,
the reported intercept and slope are $b_0-\bar s b_1/d$ and $b_1/d$. The same linear map takes
both influence curves and their leverage correction back to the score's units. This change of
coordinates leaves the estimating equations equivalent in the sample.

On the difference scale the calibration agrees across units after conversion. On the log-ratio
scale each risk column uses $[\ell_a(s)-\ell_a(\bar s)]/d$, since the span already holds the arm
constants. Changing the unit changes the score's risk and can change the targeted fit in a finite
sample. On either scale an intercept far from the observed scores extrapolates and can have a
wide interval.

When the level exceeds about 100,000 standard deviations, cancellation can spoil the
variance of a fitted value computed from the reported covariance. Subtract a constant near the
centre before assessment to read the line there as the intercept.

**Reduced-span retry.** Near a calibration slope of about 0 or 0.5, a score's log-ratio
numerators are collinear to second order, and the rounds can cycle. A fit whose full-span rounds
do not settle retries from its best round at a fixed rank one below the widest rank seen, then
two below for a pair. It accepts the first fit that settles with every numerator within a relative
distance $3\cdot10^{-3}$ of the span and every original equation within the `scaled_var` threshold.
Otherwise it raises `DataError`.

The span record's `reduced` counts directions removed on retry.
A relative distance above $10^{-8}$ makes a fit `experimental` however the direction was lost.
Coverage where retries persist as $n$ grows has not been measured.

**Paired risk.** The fit forms the loss difference directly from $s_1-s_2$. If the rank falls
below the column count, let $L$ be the paired loading and $P$ the projection onto the kept span.
The fraction $\|wH(L-PL)\|/\|wH(L)\|$ may be at most 0.01. With
$V=wH(L-PL)(Y-\bar Q^*)$, the fit also requires
$|P_n V|+2\,\mathrm{SE}(V)\le 0.02\,\mathrm{SE}(\text{pair})$.
Both errors use the sampling design and the full first-order paired curve supplies the reference
before leverage correction.

When $\mathrm{SE}(\text{pair})$ is 0 up to rounding, as with identical clusters, the second limit
cannot be read, and the comparison is refused. This also refuses two scores that carry the same
information, such as $s$ and $-s$, although their dropped columns lose nothing. Each score can
still be assessed without `compare=`.

These checks limit the contribution omitted in this fit. A wider
targeting span can still give a different estimate.

**Why a TMLE.** The TMLE and the one-step share the influence curve and the remainder, so
neither is more efficient. The substitution has three exact properties the one-step lacks. The
paired estimate on the difference scale is $P_n(s_1 - \tau^*)^2 - P_n(s_2 - \tau^*)^2$ against one
bounded $\tau^*$, and the single-score risk difference is at least $-\operatorname{Var}_n(\tau^*)$, so it never says a
score beats the constant by more than the estimated heterogeneity. The log-ratio calibration
projects $\bar Q^*$ under a strictly convex loss, so it is unique, where the one-step's weights
$D_t + D_r$ can be negative. Every estimate is a functional of one $\bar Q^*$. The one-step
$P_n[s^2 - 2s\tilde D]$ survives as an auxiliary: at the targeted fit it equals the substitution
to the solver's tolerance, which the tests check, and the `score-assessment` study publishes it
at the initial fit beside the TMLE.

With `compare=` the span grows from $\{1, s_1\}$ to $\{1, s_1, s_2\}$, so the first score's own
rows differ in finite samples from a call without it. The two TMLEs have the same limiting
influence curve when both nuisances converge.

**Few rows and cells without information.** The risk rows and the calibration carry one joint
[leverage correction](inference.md#leverage-of-a-projection-coefficient), with a Student $t$ when fewer
than 40 rows or clusters decide a row. A cell is one arm at one value of a score. It is empty when no
row received the arm there, and constant when a yes/no outcome takes one value there. In both cases no
residual shows how far the arm's prediction is from the truth. A set of values is read only when it has
at most 10 (`SCORE_CELL_LIMIT`).

A calibration coefficient of a score with two values is withheld when it reads such a cell. With more
values the line pools the cells and keeps its interval. A risk row reads a cell in proportion to the
cell's share of the rows, so it is withheld only when the cell could matter. Let $\omega_a$ be the
derivative of the row in the prediction of arm $a$, which is $\mp2(s-\mathrm{ATE})$ for one score on the
difference scale. Let $r_a$ be the largest move of a row's own prediction that stays within the
outcome's range. The bound is

$$
B = \sum_{\text{cells}} P_n\left[w\,1\{\text{cell}\}\,|\omega_a|\,r_a\right] + D .
$$

$D$ is the largest gap between the risk of the best constant and its tangent over the arm means that the
cells allow. The paired row has $D = 0$, because the constant cancels, and it reads the values of
each score and of the two together. A row with $B$ above 0.25 of its standard error has no interval. A bias
of that size takes a 95% interval to 94.3%. The range of a continuous outcome is its declared `q_bounds`,
so bounds much wider than the outcome withhold more rows. Without declared bounds $r_a$ is the outcome's
standard deviation, which is a scale and not a bound.

An empty cell gives `few_deciding_units_plugin` and a constant one `constant_arm_cell_plugin`. An arm
whose outcomes are all equal within numerical tolerance withholds every row. A score with more than 10 values, such as a continuous
one, is not checked: its risk row does not see that a group has no untreated rows. A cell with a few
rows is not empty, and the interval can then cover far below its level
([limits](inference.md#leverage-of-a-projection-coefficient)). `tests/unit/test_score_silent_cells.py`
checks the bound against moved cells on both scales.

The calibration coefficients follow the [rule for rows of one outcome
value](inference.md#rows-of-one-outcome-value): with few high scores and no event among them in one arm, the slope
has no interval. The risk rows do not read that rule.

For the calibration derivative see [known assignment probabilities for log ratios](#known-assignment-probabilities-for-log-ratios).

**Conditions.** The remainder is the product of nuisance errors of
[Remainders](#remainders), with $c_a$ in place of $s(a)\varphi$, so with estimated assignment the intervals need both
nuisances to converge at the product rate, strong positivity, a bounded outcome and bounded
scores. With a known mechanism, complete outcomes and a truncation that does not bind, any
outcome regression suffices for the risks and the difference-scale calibration. For log-ratio
calibration the same conclusion requires the stability and regularity conditions above. A single score's risk difference also carries the best-constant term
of Remainders, and the paired row does not.

Every interval needs each score to be a fixed function, fitted on other rows. A score fitted on
this study's outcomes or treatments is an estimated index: the target becomes the random
$R(s_n)$, and the projection onto it has a remainder the interval ignores. Out-of-fold
predictions of a model trained on these rows are not external either, because the function
changes with the fold and depends on these rows' outcomes. `score_kind="external"` is the
declaration the interval rests on, for both columns. A column equal to an in-sample curve of the
same identified effect, or named with the `effect_curve:` prefix, is refused, and that detection
is best effort. The paired interval covers $R(s_1) - R(s_2)$ for the one pair named before the
fit; trying many pairs and reporting the best is a selection it does not cover.

## Targeting curves

The gain checks both treatment arms in the top fraction. TOC below 1 also checks the
remaining rows, with a split tie on both sides. A group effect checks its own group.
The ATE, gain at 1, AUTOC and Qini check the whole sample. A comparison checks both scores.

An empty arm or one with a single observed outcome in a set removes the interval and
p-value for the quantities that use it. A withheld TOC below 1 removes the band's
critical value for that score. Only the evaluation sample decides, so a half-sample
with a constant arm still contributes a draw.

`IdentifiedEffect.targeting_curve(column, computed_from=..., score_kind="external")` asks how
much treating by a priority score $S = s(W)$ first gains over treating at random. With $u$ the
rank position by decreasing $S$ (ties broken by an independent uniform, so $u \sim U(0, 1)$),
it estimates, on the difference scale whatever the scale of $S$:

| quantity | definition | reference |
| --- | --- | --- |
| $\mathrm{TOC}(q)$ | $E[\tau \mid u \le q] - \mathrm{ATE}$ at each grid point; $\mathrm{TOC}(1) = 0$ | 0 |
| $G(q)$ | $q\,E[\tau \mid u \le q]$, so $G(q) - q\,\mathrm{ATE} = q\,\mathrm{TOC}(q)$ | $q\,\mathrm{ATE}$ |
| AUTOC | $\int_0^1 \mathrm{TOC}(q)\,dq$ | 0 |
| Qini | $\int_0^1 q\,\mathrm{TOC}(q)\,dq$ | 0 |
| group effect | $(G(q_k) - G(q_{k-1})) / (q_k - q_{k-1})$ for group edges on the grid | the ATE |

These are Yadlowsky et al. (2025), Definition 2 and Examples 2 and 3 (arXiv:2111.07966v2). In
the $n$ evaluation rows each is a weighted mean $n^{-1}\sum_i c(i)\Gamma_i$ of doubly robust
scores: $m_q(i)/q - 1$ for the TOC, with $m_q$ the row's fractional membership of the top
fraction ($\sum_i m_q(i) = nq$ exactly); $H_n - H_{k-1} - 1$ for the AUTOC and
$(n + 1 - 2k)/(2n)$ for the Qini at rank $k$, which `tests/unit/test_targeting_curves.py`
checks against the double sums of (2.9). A tied block takes the mean of its weights, which is
the average over all orderings within it (the 720 orderings of a six-row example are checked).

**The TMLE.** The weight columns of every score, with the ATE column, are reduced to an
orthonormal basis of their span by a thin SVD (singular values above $10^{-10}$ times the
largest are kept), so a score with few distinct values does not make the Newton Hessian
singular. One pooled fluctuation of the ATE fit's cross-fitted outcome regression runs along
that basis, with clever covariate $b(W)(1\{A = t\} - 1\{A = r\})/(g\Pi)$ and the fit's own
truncated $g$. Every reported value is the substitution estimate
$n^{-1}\sum_i c(i)(\bar Q^*_t - \bar Q^*_r)(W_i)$, and solving the score equations makes it equal
$n^{-1}\sum_i c(i)\Gamma^*_i$, with $\Gamma^*$ the AIPW score built from $\bar Q^*$; the unit test
checks the equality to $10^{-8}$ under a tight targeting tolerance, and the shipped stopping
rule bounds the gap by its own tolerance. On a binary outcome the substitution estimate keeps
the top-fraction mean in $[-1, 1]$, which the one-step score form can leave. `TargetingCurve.ate`
is the fluctuation's own ATE column, so $\mathrm{TOC}(q)$ is the top-fraction mean minus it
exactly.

**Inference.** The standard error is the SD of $B$ half-sample draws (2,000 by default) of
$\lfloor n/2 \rfloor$ rows, or whole clusters, without replacement and with no rescaling; the
interval is $\hat\theta \pm z_{1-\alpha/2}\,\sigma^*$ (Lemma 4, Corollary 5). Each draw keeps
$\Gamma^*$ fixed and recomputes the ranks, cuts, tie blocks and weights on its rows; the
nuisances are not refit. The areas are the published results (Theorem 3, Corollary 7 for the
Qini, Proposition 8 for the AUTOC). The rest rests on four natural extensions
([verdicts](natural-extension-verdicts.md)):

- D1, the TOC at a fixed $q$: asymptotically linear with influence function
  $1\{S \ge s_q\}\Gamma/q - E[\tau \mid S \ge s_q] - \mu(s_q)(1\{S \ge s_q\} - q)/q - (\Gamma - \mathrm{ATE})$,
  $\mu(s) = E[\tau \mid S = s]$, when $S$ has no atom at its $1 - q$ quantile $s_q$, that
  quantile is unique, $\mu$ is continuous at $s_q$ and Theorem 3's Assumption C holds. Only
  the first condition can be checked in the sample (the `tied_cut` column), approximately.
- D2, the sup-t band over the grid points below 1: simultaneous coverage at the grid points,
  not over continuous $q$, with the critical value of `studentized_critical_value`. It is
  withheld when any point's SE is 0 or withheld.
- D3, ties. A cut strictly inside a population atom admits the delta method on five sample
  means. A cut at the atom's edge has a non-normal limit. Sample ties alone cannot determine
  which limit applies.

  The fit sets `tied_cut` and marks the row `experimental` when the cut
  falls inside a tied block, on its boundary or partway through an adjacent single row.
  Adjacency skips blocks of zero mass. Only a cut inside the tied block has a finite
  `tie_share`.

  Areas on a score with finitely many values are smooth functions of block
  masses and sums. Areas on a continuous score with atoms (a block holding at least 1% of the
  rows, and more than $n/10$ distinct values) rest on the source's unproved statement and read `experimental`.
- D4, bootstrapping $\Gamma^*$: the targeting update is a fixed-dimension nuisance. With an
  inconsistent $\bar Q$ this holds only under a known mechanism (`treatment_probabilities=`),
  where the TMLE and the one-step have different influence functions and the draws carry the
  TMLE's. On the study's cell K (a main-terms outcome regression with the known mechanism) the
  TMLE's AUTOC draws are 1.25 to 1.3 times as wide as the one-step's, while at TOC(0.5) and the
  Qini the two agree to 2% (`k_untargeted_ratio` in `tests/studies/targeting_curves.py`).

The remainder is not of the linear-remainder form: $S$ is fixed given the evaluation rows, and
the cut's first-order term is part of $\psi$ and is redrawn with each draw.

**The bootstrap at the study's sizes.** With the true nuisances, so that only the half-sample
SE is measured, its ratio to the estimator's SD lies between 0.987 and 1.027 for every row the
study gates at $n = 2{,}000$, on 18,000 to 30,000 replicates per cell
(`tests/studies/targeting_curves_oracle.csv`). The AUTOC of cell H reads 1.002 (SE 0.004).
The exception is the paired difference of two correlated scores at TOC(0.1): 1.063 at
$n = 2{,}000$, 1.051 at 4,000 and 1.024 at 8,000. That interval is conservative by a
finite-sample amount that shrinks with $n$. The study reports the row with a one-sided gate:
the lower ends of its 99% SE-ratio and coverage intervals must still reach 0.93 and 0.92, so
an interval that became too narrow would fail. Only a row that errs on the safe side can be
reported this way.

**Routes.** Route 1 takes a study column fitted on other rows, with the three checks of
`assess_score` on it and on a `compare=` column. Route 2,
`curve.diagnostics.targeting_curve(split=0.5)`, refits the producing estimator on a share of
the units, scores the other rows with that refit (kept as `TargetingCurve.score_curve`) and
fits the ATE on them only; the curve is that of the refit, not of the curve fitted on all rows.
A paired `compare=` column shares the draws, and the SE of a difference is the SD of the
per-draw differences.

**Memory.** The draws are made and reduced in blocks of about 64 MiB (`BLOCK_BYTES`), or one
draw when a single draw takes more, so memory grows with the evaluation rows and not with
$B \times n$. Each draw's keys, ranks and sums depend on that draw's keys alone, which come from
the random stream in draw order, so the block size never changes a draw. `max_memory_bytes=` on
both routes and on `control_values` caps what the draws add above the arrays already held;
`None` uses the memory available now. It sets the block size and never lowers $B$. A request
whose setup, outputs and one draw would exceed it raises `MethodConfigurationError` before any
fit (before the refits on the split route, which bounds the score's ties by the rows); it does
not bound the fits or the pooled fluctuation. The curve's own ATE fit runs no
[point-treatment memory check](point-treatment-tmle.md#memory), which would read the memory
available now and not this budget; `tests/unit/test_point_memory_guard.py` runs both routes with
that reading at one byte.

**Guards.** A grid point with fewer than 50 rows in its top fraction (`TARGETING_MIN_TOP_ROWS`, a
declared guard with no source) keeps its point and withholds its interval and the band; 50 to 199
rows read `experimental`, because the study calibrates no interval with fewer than 200 top rows.
Weights, clusters, missing outcomes and a multi-arm pair are computed and read `experimental`; fewer
than 40 clusters withhold the intervals. A row whose half-sample draws do not vary (SE at most
$10^{-12}$, as for every TOC of a score that ties all rows) withholds its interval rather than
report a width of rounding. With weights, every rank weight reads the row mass normalised to mean
one, so the weighted AUTOC is defined in those units.

The status reads the configuration, the folds of the ATE fit and the top-fraction rows. A
cross-fitted ATE fit with fewer than 10 folds, the count every cell ran, reads `experimental` and
names both counts (`TARGETING_MEASURED_FOLDS`). The learners and $n$ are not checked against the
study's cells, and an area row carries no size guard of its own.

**Status.** The registered [targeting-curves study](method-evidence/targeting-curves.md)
ran 6,000 replicates per cell at $n = 2{,}000$ (800 at $n = 1{,}000$ for the band's power), the
count its declaration fixed from the oracle and pilot ratios. Every gated cell passed, and no
fit failed. The 33 gated calibration rows have SE-ratio intervals inside 0.93 to 1.07 and
coverage intervals inside 0.92 to 0.98. The one red cell is the reporting row,
the paired TOC(0.1) difference with SE ratio 1.060
(99% interval 1.035 to 1.086) and coverage 0.963 (0.956 to 0.969). It is conservative, as the
oracle computation predicted, and both lower ends clear its one-sided gate.

Row status starts with the configurations the study measured. These require a binary
treatment, iid unweighted rows, complete outcomes, one split and nuisances cross-fitted
on 10 folds or more (`TARGETING_MEASURED` in `cleverly.targeting_curves`):

| configuration | cells |
| --- | --- |
| an external score, a continuous outcome, an estimated mechanism | `H`, `N`, `P`, and the paired difference `C` |
| an external score, a binary outcome, an estimated mechanism | `B`, `U`, `D` |
| an external score, a continuous outcome, a known mechanism | `K` |
| a declared split, a continuous outcome, an estimated mechanism | `S` |

A paired difference reads `supported` in the first configuration only. Any other configuration,
a grid point with fewer than 200 top rows, a flagged cut (`tied_cut`) and an area on a continuous
score with atoms read `experimental`. These are Python property results. The `grf`
comparison is pending.

### Simultaneous coverage of the TOC

The [targeting-curves study](method-evidence/targeting-curves.md) checked joint coverage under
law H, with treatment effect $1 + W_1$ and $n = 2{,}000$. The pooled fluctuation used both
external scores, $S = W_1 + 0.5 W_3$ and $S_B = W_1 + 1.5 W_3$. The study checked the band for
$S$ alone. Its nominal 95% band covered all nine true TOCs in 95.55% of 6,000 replications
(99% interval 94.82% to 96.21%). The pointwise 95% intervals covered all nine together in
76.17%.

Laws N and U measured rejection under the all-zero TOC (4.23% and 4.07%), and P
measured power (87.38%). These checks leave joint calibration under varying effects open
for those settings.

A computed band reads `supported` in `band_support` when all three conditions hold.

- It belongs to the primary score in a pooled fit of two external scores with a continuous
  outcome, binary treatment and estimated treatment probabilities. The fit uses one split,
  complete iid unweighted evaluation rows and cross-fitted nuisance estimates.
- The fractions below 1 are exactly $0.1, 0.2, \ldots, 0.9$ in order, with `alpha=0.05`
  and `n_half_samples=2000`. Including 1 leaves the band unchanged.
- All nine TOC rows for that score read `supported`. Each top group must contain at least
  200 rows and pass the sample tie check in D3 (`tied_cut` is false).

Every other computed band reads `experimental`. Omitting the comparison score can change the
span available to the pooled fit, and H did not check the comparison score's own band.
The label records the scope of the evidence. It does not check the data law, learners, fold
count or exact sample size against H.

The maximum over the grid determines one critical value, so one experimental TOC makes
the entire band experimental. Other quantities and the other score's row labels do not
enter this check. Each member repeats `band_support`, `band_support_reason`,
`band_support_evidence` and `band_support_limits`. All four are null on rows without band
limits, including TOC(1).

## Weights, clusters and missing outcomes

Weights define the weighted law, as for every point target. With `PointTreatment(cluster=...)` the cluster is the unit:
the variance sums the influence curve within clusters, with the $G/(G - 1)$ factor of the shipped
cluster-robust variance at equal clusters ([unequal cluster sizes](inference.md#unequal-cluster-sizes)),
and folds are grouped by cluster. $G$ counts the clusters the estimate reads, those of the stratum for
a stratum coefficient. Below 40 effective clusters, a `cate_projection` or `log_crr_projection`
coefficient reads a measured cluster floor only for a basis like the one its study ran, a constant
and one covariate that varies within clusters, on two arms ([conditions](inference.md#few-clusters)).
With missing outcomes the clever
covariate carries $\Delta/\Pi$, and a cross-fitted fit meets the
[arm-indexed contract](scope-and-refusals.md#missing-outcome-arm-indexed-contract).

`assess_score` inherits all three from its ATE fit, without a study. A clustered assessment
follows the library's few-cluster rule: with fewer than 40 effective clusters the interval takes a
$t$ reference on $\max(K_{df} - 2, 1)$ degrees of freedom ($J - 2$ at equal masses), from 3 to 9
effective clusters it is labelled
`few_cluster_plugin`, and below 3 only the point estimate is reported. Every row
also carries the [leverage correction](inference.md#leverage-of-a-projection-coefficient) and its count of
deciding rows or clusters, and the rule for [cells without information](#external-scores). The
clustered score
assessment was measured on 800 equal clusters of 5, so from 40 clusters the clustered
composition lifts only on equal clusters: an assessment whose largest cluster is more than 1.00
times the mean cluster size, by rows or by weight (two decimals), reads `experimental` and names
that limit ([unequal cluster sizes](inference.md#unequal-cluster-sizes);
`effect_curves.SCORE_CLUSTER_LIMIT`). An assessment with 40 to 799 clusters reads `experimental`
too, and names the 800 clusters the cell drew (`effect_curves.SCORE_CLUSTER_COUNT`).

## Missing treatments

With `PointTreatment(treatment_missingness=...)` an in-sample projection fit reads the
treatment through the composite indicator $C_a = \Delta_A \Delta 1\{A = a\}$, whose mechanism is
$g_{c,a}(W) = \pi_A(W)\, g(a \mid \Delta_A = 1, W)\, \Pi(a, W)$, with $\pi_A(W) = P(\Delta_A = 1
\mid W)$ and $\Pi = 1$ without `missingness=`. Identification needs the treatment and the outcome
missing at random given $(A, W)$ and $g_{c,a} > 0$; the target is the full-data projection, and
every row's $W$ enters the plug-in and the Gram matrix $M$. The clever covariate is the shipped
one with $1\{A = a\}/(g \Pi)$ replaced by $C_a / g_{c,a}$; the composite is clipped as a product
([DR-TMLE theorem](dr-tmle/theorem.md)). The remainder is the shipped product of the outcome error
and the error of $g_{c,a}$. A cross-fitted fit refuses: its fold-local product of three factors is
[X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants) (c).
`tests/unit/test_projection_compositions.py` checks the point and the curve at oracle factors on
an exact law, the $\pi_A$ factor through a wrong outcome regression, the complete-case and
masking mutations, and the reduction to the missing-outcome projection.

## Baseline strata

With `strata=` the fit reports, beside the marginal coefficients `cate_projection[term]`, each
stratum's coefficients `cate_projection[term][S=s]`: the projection $\beta_s = M_s^{-1}
P_0[\phi(V)\tau(W) \mid S = s]$ under the law of $V$ within the stratum. The marginal and stratum
coefficients are related by $\beta = M^{-1} \sum_s p_s M_s \beta_s$. Each stratum's clever
covariate is the block $1\{S = s\} H_s / P_n(S = s)$, and its influence curve is the stratum's own
curve scaled by $n / n_s$. The nuisances are fitted once on every row; each stratum gets its own
score block. A stratum whose working-model Gram matrix is singular (a modifier constant within it, or an `Indicators` level absent from it)
refuses before any learner, and again inside each bootstrap replicate. So does a stratum whose rows
do not identify its [targeting update](msm-projections.md#rows-that-identify-a-point-treatment-model).

On the difference scale the stratified fluctuation solves the marginal score too, since the
marginal clever covariate is a linear combination of the blocks, so the marginal names come from
the same fluctuation. On the log-ratio scale the clever covariate reads $\beta$, and the blocks
at $\beta_s$ do not span the marginal covariate at $\beta$: the marginal names come from a second,
unstratified fluctuation, the shipped log-ratio projection, run as its own target group
(`effect_modification_ratio_strata` holds the stratum names). Each name comes from exactly one
group; a name two groups produce raises. The covariance across a marginal and a stratum name reads
the stored influence curves of both groups. `heterogeneity_test(stratum=)` and
`effect_curve(stratum=)` read one stratum's coefficients.

## Repeated splits

With `repeats` above 1 each repeat $r$ refits the projection on its own split and stores its
coefficients $\beta_r$, covariance $\Sigma_r$ and influence curves. The point is the coordinate-wise
median $\tilde\beta$, and the covariance is the matrix rule of Chernozhukov et al. (2018),
equation 3.14: among the candidates $\Sigma_r + d_r d_r'$ with $d_r = \beta_r - \tilde\beta$, the
one of median operator norm, which `covariance()` returns over projection names. Each name's
reported standard error is the scalar rule, the square root of the median of $\sigma_{j,r}^2 +
d_{j,r}^2$, which a one-name `covariance()` equals; `se_without_displacement` is
$\operatorname{median}_r \sigma_{j,r}$, the rule with $d_r = 0$, published beside it.

| consumer | what it reads on a repeated fit |
| --- | --- |
| point, standard error, interval | the median and the scalar rule, per name |
| `covariance(names)` | the matrix rule, over projection names and every other reported name, as on any repeated point fit ([CV-TMLE](cv-tmle.md)) |
| `heterogeneity_test()` | $\tilde\beta' \tilde\Sigma^{-1} \tilde\beta$ over the tested coefficients, with $\tilde\Sigma$ the matrix rule, and the largest p-value over the repeats' references |
| `effect_curve().predict(v, interval=True)` | the median over repeats of $\phi(v)'\beta_r$, with the median rule's variance |
| the simultaneous band | the median over repeats of each repeat's critical value, around the median-rule curve and standard error (the construction of `median_bands`); the Rademacher band with 1,000 draws reads supported on row `T49.repeats`, where `projection-evidence` measured it at `repeats=3`, and experimental elsewhere |

Few rows can decide a coefficient in one split and more in another. The median reads the
smallest count of the splits. A repeat that withholds inference in one coefficient withholds it in the report:
`heterogeneity_test()`, the curve's standard error and its band refuse with that repeat's status,
and the points stay available. `covariance()` then returns the matrix rule over the repeats'
plug-in matrices, a diagnostic that licenses no interval, as on a single-split fit and on a
repeated longitudinal fit.

## Bootstrap

`n_bootstrap=` refits the whole estimator, nuisances included, on each resample of the units
(clusters when declared) and publishes the percentile interval of each projection coefficient.
A cross-fitted fit's bootstrap reads experimental with the reason of
[F2](../roadmap.md#f2-targeted-bootstrap-inference). A replicate that raises, for example one
whose resample leaves a stratum's Gram matrix singular, is dropped and counted. When more than half of
the requested replicates fail because their rows do not identify the working model, the fit reports
no bootstrap interval ([the rule](inference.md#bootstrap)).

For both the difference and log-ratio projections, an eligible in-sample fit needs exactly
200 requested refits with no failures for a two-sided 95% percentile interval to read
`supported`. Each coefficient needs 200 finite estimates. A failed refit affects the whole
fit, whereas a missing coefficient in a successful refit reduces only its own usable count.
The affected intervals read `experimental` and use the remaining finite values, with no
limits below two values ([bootstrap](inference.md#bootstrap)).
`heterogeneity_test()` and `effect_curve()` read the influence curves, not the replicates.

With parametric nuisances, an in-sample fit with a fixed basis solves a finite set of smooth
estimating equations: the nuisance models' score equations and the projection's targeted score. The
coefficients and nuisance parameters together are then a finite-dimensional Z-estimator, and the
nonparametric bootstrap of such an estimator has the Wald interval's limit. That is the package's
own step, not a read source. With data-adaptive nuisances the in-sample bootstrap's limit is not
shown, as for every in-sample point bootstrap (roadmap
[X55](../roadmap.md#x55-bootstrap-extensions)).

## Assessing a curve

You choose and [validate the nuisance learners](nuisance-learners.md#checks-of-one-fits-learners).
No support label certifies them. On a projection curve, including a controlled direct effect
curve, `result.diagnostics.learners()` reads the producing fit (`curve.fit`). On an EP curve it
reads `nuisance_fit`. Unit tests check the routing of these
[learner checks](validation-methods.md#refutation-operations) without measuring convergence rates.

`EffectCurveResult.diagnostics` reads the producing fit for `support()`, `nuisance_models()`
and `score_equations()`, and refits the producing estimator for four point readings with no
interval. The out-of-fold refits run on folds of independent units (clusters kept whole), and
each held-out prediction is compared with the doubly robust pseudo-outcome
$\tilde D = D_t - D_r$ of the producing fit's cross-fitted nuisances, which never saw that row.

- `calibration()`: the least-squares line of $\tilde D$ on $(1, \hat\tau_{-k})$, and the bin
  means of both over quantile bins of $\hat\tau_{-k}$. On the log-ratio scale the line
  minimises the one-step loss $(D_t + D_r)\log(1 + e^\eta) - D_t\eta$ and a bin reports
  $\log(\bar D_t / \bar D_r)$.
- `risk_comparison()`: the out-of-fold risk $P_n[s^2 - 2 s\tilde D]$ (on the log-ratio scale
  the one-step loss) of the curve, the training-fold constant, the T-learner and, for a
  difference, the DR-learner on the same basis. No log-ratio DR-learner exists to compare.
- `stability()`: the mean across rows of the SD of the refitted curves over 5 split seeds,
  over the SD of the curve; above 0.5 it warns. Every refit uses the same sample, so the
  reading measures sensitivity to the cross-fitting split, not sampling noise, and a low value
  does not mean the curve is well determined (the `ep-assessment` pilot reads 0.09 on a curve
  of noise at a constant effect). For that, read the heterogeneity test and the projection's
  intervals. A cosine basis is also refitted as a B-spline of the same size, and the reverse.
- `modifier_stability()`: the out-of-fold risk with each modifier dropped from the basis.

`truncation_curve` reads the producing fit's truncation curve: the coefficients retargeted at
each bound from the cached nuisances, so each row equals a refit at that bound with the same
learners. An EP curve keeps the refusal, since its debiasing regression has no clever covariate
to retarget. `corrections` reads the producing fit's correction check on a DR-TMLE projection
and is declared unavailable on any other curve. `refute` redirects to the producing fit,
because a curve reports no estimand of its own. `tests/unit/test_projection_refutations.py`
checks the truncation rows against refits on both scales. `tests/unit/test_curve_assessment.py`
checks the other rows, that a held-out fold's predictions do
not move when its own outcomes are flipped (and that a refit on every row does move them), and
each reading against its formula.

Each refit's row reads the predicate its call raises from and carries the call's own record.
`modifier_stability` refuses a basis of fewer than two modifiers, a `UserBasis` (its one
function cannot be rebuilt without a column), and a basis that keeps nothing once a modifier is
dropped. Dropping a modifier from a `Tensor` keeps the other factor, and from an `Interactions`
basis rebuilds its additive basis. `stability` refuses a curve of zero spread, and an EP sieve
whose size the matched family cannot hold at the fit's $n$. `targeting_curve` refuses a
producing fit with `repeats` above 1. `n_folds`, `split` and `compare` resolve the row per
request, as the call reads them.

`EffectCurveResult.sensitivity` declares every sensitivity route and runs none, because a curve
is computed from a fit and reports no estimand of its own. Each row is resolved, operation by
operation, against the fit that answers it. On a projection curve that is the producing fit:
where the fit's row runs, the curve's row is an `api_redirection` to it, and where it refuses,
the curve's row carries that refusal with its code and roadmap item. On an EP curve it is the
`method="tmle"` projection on the curve's own basis at the size the curve used
(`curve.model.basis`), read without a refit, and a carried refusal opens with "An EP curve has no
influence curve."

The `truncation_curve` row of an EP curve is resolved against the same projection, because the
truncation curve reports an interval at each bound and an EP curve has none. Where the
projection's call runs, the row redirects to it; where it refuses, as on a fit with the
jackknife variance, the row carries that refusal. `assess()` composes
`validate()` (the producing fit's support, nuisance and score checks), the diagnostics and the
sensitivity rows. The five curve operations refit, so they run only with
`include_refits=True`. An EP curve's `score_equations` row
reads `completed`, with the largest weighted debiasing score after the debiasing regression as a
fact. `DebiasingScores` carries no standard error, so no pass rule applies.

The summaries read the producing fit, and the refits rerun its estimator. `curve.replayability`
reads both, and a projection's producing fit passes its own refit preflight. A curve that keeps
neither, such as `dataclasses.replace(curve, fit=None)`, refuses each row it cannot serve through
its replay gate, and the call raises the same record. `diagnostics.influence()` redirects to
`curve.fit.diagnostics.influence()` on a projection, whose coefficients carry the influence
curves, and refuses on an EP curve, which has none.

## Assessing a projection fit

`refute` refits the producing estimator and compares a named coefficient with its reference.
No evidence row licenses a verdict for a projection, so every reading prints `passed = None`.
The placebo reference is 0 on both scales. The generated truth of `plasmode`, `dummy_outcome`
and `simulated_outcome` is the projection of the simulated contrast
$\tau_{sim}(W) = \bar Q_{sim}(t, W) - \bar Q_{sim}(r, W)$ over the held rows or the plasmode
support: $M_n^{-1} P_n[w \varphi \tau_{sim}]$ on the difference scale, and the root of the
empirical log-CRR equation on the log ratio. A stratum coefficient sums over its stratum, and a
controlled direct effect holds the intermediate at its declared level. A Gaussian process on the
log ratio refuses under the shipped outcome rule, and a plasmode with two observation mechanisms
refuses as it does for an arm mean. `tests/unit/test_projection_refutations.py` checks each truth
against an independent finite sum to $10^{-12}$.

The omitted-variable bound covers a difference-scale coefficient
$\beta_j = e_j^\top M^{-1} E[\varphi(V)\{\bar Q(t, W) - \bar Q(r, W)\}]$. For the fixed
$M = E[\varphi\varphi^\top]$, which reads only $V$, the map $\bar Q \mapsto \beta_j$ is
linear, with Riesz representer $\alpha_j = e_j^\top M^{-1} \varphi(V) s(A) / g(A \mid W)$ (the
fit's own clever covariate, so a response, recording or intermediate mechanism composes as it
does for the arm bound). Theorem 2 of Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis covers
it, by the argument of the identity-link MSM axis. Each row's Gram contribution
$\varphi\varphi^\top$ differs from $M$, so the curve of $\hat\nu^2$ carries the $\hat M$
term, and the residual is masked to the rows where $e_j^\top M^{-1}\varphi(V) \ne 0$. The limits
are descriptive, since no `ovb_limit` row covers the `projection` feature. On
`Indicators(V, intercept=False)` the bound equals the stratum-conditional bound of `ATE()` with
`strata=["V"]`, curve included. `tests/unit/test_omitted_variable_axes.py` checks the Riesz
identity per feature, the oracle representer, the $\hat M$ term against a Gateaux derivative,
the mask and that bridge.

## The DR-TMLE projection

For a difference-scale projection let $M=P_n w\varphi\varphi^\top$ with weights of mean one.
Write $s(a)$ for the sign of an arm in the contrast and $\tau^*$ for the targeted contrast.
The ordinary TMLE solves (8) along $\varphi s(A)/g_A$ and projects $\tau^*$ to give
$\hat\beta_T$. An empty guard gives that fit.

**Coding the terms.** Only the reduced regressions use $Z=\varphi T$. Move the constant
first, keep the other terms in declaration order and divide each by its weighted root mean
square. Take the QR factorization of the scaled design multiplied rowwise by $\sqrt{w_i/n}$,
with positive diagonal in $R$. Applying $R^{-1}$ to the scaled columns gives $Z$, including
on rows with zero weight. Then $Z^\top\operatorname{diag}(w)Z/n=I$.

Every arm and fold uses the same transform. The fit multiplies fresh predictions by $T^{-1}$ on the term axis,
including those on the foldwise training rows. Targeting, stored predictions and reported
coefficients use the declared basis.

For fixed primary predictions, $\varphi'=\varphi B$ gives the same $Z$ when $B$ is upper
triangular with positive diagonal in that order. On each split the estimate and standard
error of the same contrast agree up to numerical error (tested to $10^{-6}$ standard errors).
This covers a change of units, a shift with an intercept, and a shift inside a product or
power whose factors and lower powers come first. A negative unit also needs a learner whose
prediction changes sign when its target does. A tree can choose either of two splits whose
gains tie to rounding, moving a fit by a substantial fraction of a standard error.

A new reference level, a different order or a product before its factors can change the
correction. Without a constant or a required lower term, a shift can change the projection.
The guarantee excludes designs rejected by the rank check, simultaneous bands and the
intercept combined across splits, since each coefficient has its own median. A stopped
solve can also change the decision of `score_check`, which compares scores in the original
units with a common threshold.

**Declared probabilities.** The default guard and `guard=("Q",)` give a TMLE plus one correction.
After ordinary targeting, regress $Z_j(Y-\bar Q^1)$ on $g_{0,a}$ within arm $a$.
Read the prediction at the nearest index among that fit's positive-weight training rows in
the arm, choosing the smaller value in a tie. Map the predictions back to $Q_{r,a}$. Define

$$
C=\sum_a s(a)\frac{Q_{r,a}}{g_{0,a}}(1\{A=a\}-g_{0,a}),\qquad
\hat\beta=\hat\beta_T-M^{-1}P_n w C.
$$

The first-order curve before weighting is

$$
M^{-1}\left[\varphi(\tau^*-\varphi^\top\hat\beta)
+\varphi\frac{s(A)}{g_{0,A}}(Y-\bar Q^1(A,W))-C\right].
$$

A true declaration for the target population gives $E[C\mid W]=0$ for any fixed reduced
regression. The interval needs no consistent outcome or reduced regression **provided** both
converge in mean square to some limits, the weighted scores also converge after summing within
clusters, and the fits are cross-fitted or belong to a Donsker class such as fixed low-degree
polynomials.

For each fold $k$, arm $a$ and term, let $q_{-k,e}$ denote the cross-fitted $Q_r$ at
shared parameters $e$, including both the coefficients of (8) and the entries of $T$.
For their fixed limit $e_0$, the interval requires

$$
n^{-1/2}\sum_{i\in k} w_i
\frac{1\{A_i=a\}-g_{0,a}(W_i)}{g_{0,a}(W_i)}
\{q_{-k,\hat e}(W_i)-q_{-k,e_0}(W_i)\}
\xrightarrow{P}0.
$$

The transform depends smoothly on weighted second moments at full rank. For a reduction
linear in its target with a common design and weights, it cancels in exact arithmetic.
For the change in $T$ alone, condition on the training rows and the held-out covariates
and weights. If assignments are then independent with the declared probabilities bounded
away from zero and one, the sum has mean zero and its variance is bounded by a constant
times $n^{-1}\sum_{i\in k}w_i^2(\Delta q_i)^2$, where $\Delta q_i$ is the prediction
change on that fold. Convergence of this bound to zero is an assumption for trees.
For independent clusters use the variance of the cluster sums.

A declaration for the weighted law alone need not give that independence. The shared
coefficients of (8) also read held-out treatments and outcomes, and pooled training targets
can depend on the held-out fold. In these cases the displayed condition itself is needed.
Mean-square convergence alone does not establish it. In sample the Donsker class must be
fixed independently of $T$.

Equation (10) addresses mechanism error. With known probabilities its estimated direction is
noise and fitting it can still move the outcome regression by a nonvanishing amount. The fit
omits it, keeps the probabilities fixed and treats `guard=("g",)` as an empty guard. A wrong
declaration goes unrepaired. A small site missing one arm can still have poor coverage. The
correction can widen an interval, especially with weights, clusters or a pair from several arms.

**Estimated probabilities.** With both guards the fit solves (8), fits $Q_r$ on the bounded
initial probability $\bar g$, then tilts the mechanism once from $\hat g$ with columns fixed at
$Q_r/\bar g$. A regression on the raw $\hat g$ can add a direction that is nonzero only on the
rows outside the bounds, and the bounded score of (9) may have no root along it. It fits
$g_{r1,a}$ and $g_{r2,j,a}$ by regressing $1_a$ and $Z_j(1_a-g^*_a)/g^*_a$ on the first
targeted arm prediction.

It then solves (8) and (10) jointly for all arms. The additional solves
use the span of the columns and report scores in the original basis. Only the guarded equations
contribute.

Consistency of the reductions must hold for the orthonormal targets. A class
closed under linear combinations can represent either set of conditional means. A monotone
class need not. The map preserves the exact span, but the relative singular-value cutoff
of $10^{-9}$ after scaling can retain different directions near the boundary.

The point projects the final contrast. In the curve use the final outcome regression and
bounded $g^*$ in the ordinary score and replace $C$ by the signed sum of
$Q_{r,a}(1_a-g^*_a)/\bar g_a$ and $1_a g_{r2,a}(Y-\bar Q^*_a)/g_{r1,a}$.
A [linear remainder](dr-tmle/theorem.md#the-conditioning-terms-are-linear-in-one-error)
can remain, so `reduced_regression_plugin` withholds the interval for a nonempty guard.

**Evidence.** Take $W_1, W_2$ standard normal,
$g_0(1 \mid W) = \mathrm{expit}(0.6 W_1 + 0.3 W_2)$,
$\bar Q_0(a, W) = \mathrm{expit}(-0.2 + a(0.5 + 0.6 W_1) - W_1 + 2 W_2)$, the basis
`Linear(["W1"])` and an outcome regression that omits $W_2$. Both fits target that regression, so
the SDs are taken at its limit after the projection's fluctuation, not at the regression itself.
Fits at $n = 200{,}000$ give, scaled to $n = 4{,}000$, intercept and slope SDs of about 0.0157
and 0.0162 for the DR-TMLE projection with the mechanism declared and 0.0163 and 0.0170 for the
TMLE projection, about 4% and 5% wider (`tests/studies/projection_methods_limit.csv`). Quadrature
gives the same 0.0157 and 0.0162 for the DR-TMLE projection. The efficient bound, which needs a
correct outcome regression, is 0.0128 and 0.0136.

The registered [projection-methods study](method-evidence/projection-methods.md) fitted the
DR-TMLE projection with the mechanism declared on this law at $n = 4{,}000$. Over 5,600
replications its estimates spread with SDs of 0.0158 and 0.0162, and the reported intervals are
calibrated, with SE ratios of 0.9949 and 0.9935. On a second law with a continuous outcome and the
basis `Linear(["V", "W"])`, the three SE ratios are 0.9861, 0.9611 and 0.9810, and coverage is 0.948
to 0.951. Rows `T49.drtmle.known` and `T49.drtmle.known.continuous` label these in-sample
compositions `supported`. The study did not refit the TMLE projection, so the 4% and 5% gap stays a
prediction. On the second law the SE of a fit that does not subtract the correction is 1.24 times the
spread of the $W$ coefficient, so the study shows that the subtraction matters there. On the first law
the two curves differ by less than the study can see. The exact-law curve test in
`tests/unit/test_drtmle_projection.py` checks the term on its own.

With an estimated mechanism the study measured the withheld interval and the point. At the
correct logistic mechanism the plug-in interval is conservative on the intercept (SE ratio
1.1606) and valid on the slope (0.9976). With both nuisances correct the bias of the point lies
within the margin of 0.25 SD, at $-0.006$ and 0.031 SD, and
row `T49.drtmle` labels the point `supported`. Under a mechanism error that breaks the level sets
of $g_0$, the bias grows with $n$, to 1.54 and 0.91 SD at 64,000 rows.

`tests/unit/test_reduced_projection.py` checks each weighted reduced regression against its
closed form on exact laws, with ties in $g_0$ and in $\bar Q_0(1, \cdot)$ that catch a weight
applied after the regression. `tests/unit/test_drtmle_projection.py` checks the point and the
curve row by row with a known and an estimated mechanism, each guard, the cross-fitted law under
both `reduced_crossfit` settings, a multi-arm pair, a finite-sample correction with the declared mechanism
held fixed, and the engine against the study to $10^{-12}$. `correction_check`
reports one row per arm, basis term and equation.

## Per-arm C-TMLE points

`CollaborativeTMLEMethod(strategy="oat")`, whose design is `oat_design="per_arm"`, fits the
projection as a point estimate. Each arm's mechanism is $G_n(a \mid \bar Q_n(a, W))$, and the
projection's covariate reads $\varphi(V) s(a) / G_n(a)$. The point is the plug-in of the
fluctuated regression, so it is consistent when $\bar Q_n$ is, whatever $G_n$ converges to; a
correct treatment model alone does not make it consistent. No interval is reported
(`generated_design_plugin`): condition (v) of Benkeser, Cai and van der Laan (2020) fails for an
estimated outcome regression, and the fluctuated regression reads $\varphi(V)$ as well as the
outcome prediction, so their measurability step does not apply. The plug-in curve
$M^{-1}[\varphi(\tau - \varphi^\top\beta) + \varphi \sum_a s(a) 1\{A = a\}(Y - \bar Q^*_a) / G_n(a)]$
stays as a diagnostic. `tests/unit/test_ctmle_projection.py` checks the point at the oracle
regression on both scales, the curve row by row on a law where the per-arm design differs from
$g_0$, and that an arm-specific wrong regression moves the point. The projection-methods study
measured the in-sample points with a correct outcome regression, at standardized biases of
$-0.0123$ and $-0.0108$, and row `T49.ctmle_oat` labels them `supported`.

## Refusals

| request | reason | refusal |
| --- | --- | --- |
| `model=None` with `method="tmle"` | the conditional effect is not pathwise differentiable | `invalid_declaration` |
| a basis that needs a domain or levels that were not declared, `outside="clip"` without a domain, or a user basis not declared known | a basis read off the sample is a functional of the observed law, and the influence curve has no term for it | `invalid_declaration` |
| `Sieve(basis)` with its size chosen by cross-validation | no reviewed result covers inference after the selection | `invalid_declaration` |
| `scale="log_ratio"` with `q_bounds` not starting at 0 | a ratio of means is not invariant to a shift | `invalid_declaration` |
| rows that do not identify a targeting update: every row that holds a level of the modifier has a missing outcome or received a third arm, in the sample, in a stratum, or in a validation fold under `targeting_scheme="fold"` | the update there has many solutions that fit equally well, and the estimate would depend on how the modifier is coded ([the rule](msm-projections.md#rows-that-identify-a-point-treatment-model)) | `DataError` |
| a modifier outside the adjustment set | the contrast given $V$ is identified only when $V \subseteq W$ | `invalid_declaration` |
| a modifier the fit dropped from the adjustment set as constant, or as an exact duplicate | a constant modifier carries no variation; a duplicate's twin is the column to declare, and the refusal names it | `invalid_declaration` |
| a basis that names two terms alike (a modifier column named like a generated product, such as `a:b`) | each coefficient is reported under its term's name, so two terms with one name would collapse into one estimate | `invalid_declaration` |
| a continuous or vector treatment | a conditional contrast compares two arms, and a dose has none; the effect of two fixed doses is not pathwise differentiable in a nonparametric model | `invalid_declaration` |
| a bare `ConditionalContrast` on a design with an intermediate | the projection of the total effect would ignore the intermediate the design declares; wrap the contrast in `ControlledDirectEffect(intermediate=z, contrast=...)` | `invalid_declaration` |
| `strata=` with an intermediate | the stratified projection's clever covariate with the intermediate mechanism has no exact-law test and no study cell | `implementation_gap`, roadmap X63 |
| `method="ep"` with an intermediate | the EP curve's debiasing step has no clever covariate with the intermediate mechanism, so it does not estimate a controlled direct effect | `implementation_gap`, roadmap X63 |
| `assess_score`, `targeting_curve` or the held-out curve checks on a controlled direct effect | each builds pseudo-outcomes without the selection $1\{Z = z\}$ and the density $q_z$, so it would check a different estimand | `implementation_gap`, roadmap X63 |
| a missing treatment with cross-fitting | the fold-local product of the three factors of $g_{c,a}$ is not built | `implementation_gap`, roadmap X53 |
| `strata=` with a stratum whose working-model Gram matrix is singular | the stratum's coefficients are not identified | `DataError` |
| `method="ep"` with a missing treatment | the EP learner cross-fits its nuisances, and the cross-fitted composite is not built | `implementation_gap`, roadmap X53 |
| a projection (`method="tmle"`) on a two-phase or case-control sample | a projection's curve is not the normalised design weight times a curve at the tilted law, so the two-phase augmentation cannot be read off it ([two-phase and case-control samples](point-treatment-tmle.md#two-phase-and-case-control-samples)) | `implementation_gap`, roadmap X7 |
| `method="ep"` with a two-phase or case-control sample (`phase_two=`, `case_control=`) | the design corrections need the full-data curve as the design weight times a curve at the tilted law, which is tested for the point `TMLE` only ([two-phase and case-control samples](point-treatment-tmle.md#two-phase-and-case-control-samples)) | `implementation_gap`, roadmap X7 |
| `method="ep"` with `strata=` | a baseline stratum is one more modifier; declare the stratum column as a modifier, with an `Indicators` basis of it in the sieve | `api_redirection` |
| `assess_score` with a missing treatment or `strata=` | the score assessment fits one pooled fluctuation over the ATE fit's mechanism, and its composite and stratified forms are not built | `implementation_gap`, roadmap X98 |
| `missingness`, `tipping_gamma`, `simulated_confounding` or `marginal_bounds` on a projection fit | each is defined for a mean or a contrast of means | `implementation_gap`, roadmap X82 |
| the omitted-variable bound of a log-ratio coefficient | the coefficient is not linear in the outcome regression, so the linearized bound it would need is not derived | `implementation_gap`, roadmap X82 |
| the omitted-variable bound of a stratified projection | its stratum and marginal coefficients read different representers | `implementation_gap`, roadmap X82 |
| `benchmark` naming a modifier | the short model would project onto another basis | `invalid_declaration` |
| `evalue` on a projection fit | an E-value maps a risk ratio, and a working-model coefficient is not one; on the log ratio with the constant basis alone, the constant is the marginal log risk ratio, so the refusal redirects to `RiskRatio()` | `invalid_declaration`; `api_redirection` for the constant |
| `refute` on a curve | a curve is computed from a fit and reports no estimand of its own; run it on the producing fit | `api_redirection` |
| a sensitivity route on a projection curve | a curve reports no estimand of its own. Where the producing fit's row runs, the curve redirects to it; where it refuses, the curve carries that refusal | `api_redirection`, or the producing fit's own record |
| a sensitivity route on an EP curve | an EP curve has no influence curve. Where the row of the `method="tmle"` projection on `curve.model.basis` runs, the curve redirects to it; where it refuses, the curve carries that refusal after the sentence "An EP curve has no influence curve." | `api_redirection`, or that projection's own record |
| `truncation_curve` on an EP curve | the truncation curve reports an estimate and its interval at each bound, and an EP curve has no interval; the projection on `curve.model.basis` has both; where that projection's call refuses, the row carries its refusal | `api_redirection`, or that projection's own record |
| `method="collaborative_tmle"` with a strategy other than `"oat"` with `oat_design="per_arm"` | a selector path chooses its treatment model by the loss of the arm means, and the shared design's vector mechanism has no derivation for a weighted target | `implementation_gap`, roadmap F5 |
| the per-arm C-TMLE projection with `strata=`, a missing outcome or a missing treatment | its point contract for strata and missing data covers the arm means | `implementation_gap`, roadmap X51 |
| the five held-out curve checks on a curve of a per-arm C-TMLE projection | they rebuild the TMLE pseudo-outcome, and the estimate also reads the per-arm design. The support, nuisance, score and truncation rows still answer | `implementation_gap`, roadmap X62 |
| `method="drtmle"` with `scale="log_ratio"` | a log-ratio coefficient weights the arm regressions by $\mathrm{expit}(\varphi^\top\beta)$, which moves with the coefficients, so the reduced regressions would regress on a target the fit changes | `implementation_gap`, roadmap F5 |
| `method="drtmle"` with `reduction="bivariate"` | no derivation says what the bivariate reduction must condition on when each basis term weights the target | `implementation_gap`, roadmap F5 |
| `method="drtmle"` with a missing outcome or a missing treatment | the randomized and composite routes would need a block of reduced regressions per basis term over the response or composite mechanism | `implementation_gap`, roadmap X62 |
| `method="drtmle"` with `strata=` | the stratified fluctuation has no reduced regressions per stratum and basis term | `implementation_gap`, roadmap X62 |
| `method="drtmle"` with `targeting="one_step"` or `evaluation=` | the one-step update and the companion carry one scalar per arm, and the projection needs one per arm and basis term | `implementation_gap`, roadmap X62 |
| the five held-out curve checks on a curve of a DR-TMLE projection | they rebuild the TMLE pseudo-outcome, and the estimate also solves the reduced-regression equations. The support, nuisance, score, truncation and correction rows still answer | `implementation_gap`, roadmap X62 |
| `method="drtmle"` or `"collaborative_tmle"` with `model=None` or a sieve sized by cross-validation | each fits the projection on a fixed basis, as `method="tmle"` does, so the method record is the TMLE refusal | `invalid_declaration` |
| `method="adaptive_iptw"`, `"atmle"`, `"sdr"`, `"ipsi"` or `"riesz_tmle"` | the method has no projection target for a conditional contrast; fit `method="tmle"` with a fixed basis, or `method="ep"` for the curve where the EP learner accepts the declaration | `api_redirection` |
| `method="gcomp"`, `"ipw"` or `"parametric_gformula"` | each is a baseline of a longitudinal fit; the record names the working call of a conditional contrast | `api_redirection` |
| `heterogeneity_test()` on a basis without an intercept column | its coefficients being zero says the contrast is zero, not that it is constant | `invalid_declaration` |
| `heterogeneity_test()` on a clustered fit with fewer than 40 clusters and more than $J - 2$ non-constant terms | the Hotelling reference on $J - 2$ degrees of freedom has no law for more terms | `inference_gap` |
| `heterogeneity_test()`, the interval of a curve point, or a band, where fewer than 3 rows or clusters decide a tested coefficient or a point | the variance of that estimate cannot be read from so few ([the count](inference.md#leverage-of-a-projection-coefficient)); other points and coefficients keep their intervals | `inference_gap` |
| `curve.band()` over a grid with a point that fewer than 40 rows or clusters decide | the multiplier band reads the normal reference, which is too narrow there. The pointwise intervals and a band over dense points still answer | `inference_gap` |
| `method="ep"` for an estimand other than `ConditionalContrast` | it estimates a different target | `different_estimand` |
| `predict(interval=True)` on an EP curve, or a non-default `Inference` on `EPMethod` | EPL proves rates, not a limit law for the curve | `inference_gap`, roadmap F42 |
| `method="ep"` with `model=Sieve(basis)` sized by cross-validation | the model is a declared projection target; pass the sieve as `sieve=` with `model=None` | `invalid_declaration` |
| `method="ep"` with both `model=` and `sieve=`, or `final_learner=` with `model=` | two bases for one fit; with a model the final stage is least squares on it | `invalid_declaration` |
| a log-ratio `final_learner` without `predict_proba`, or whose `fit` does not name `sample_weight` (a `fit(**kwargs)` might drop the weights, which carry the targeted means) | the final stage is a weighted log loss on two labels | `invalid_declaration` |
| `EPMethod` with `cross_fit=False`, `repeats` above 1, `cv_evaluation=True`, a non-default targeting scheme, or a fluctuation setting | the debiasing pools every row with its own out-of-fold nuisances and fits no fluctuation | `invalid_declaration` |
| `assess_score` without `score_kind="external"`, with `computed_from` outside the adjustment set, or on an in-sample curve | the interval needs a fixed function of adjustment columns | `invalid_declaration` |
| either score in `assess_score` has a range within 16 floating-point spacings of its largest absolute value on positive-weight rows | the calibration has no reliable slope | `DataError` |
| either score on those rows has magnitude above $10^{30}$ or largest absolute deviation from its weighted mean below $10^{-30}$ | interval arithmetic can exceed double precision's range. Change units | `DataError` |
| `compare=` repeats the column or its values on positive-weight rows | the paired risk is zero with no spread | `DataError` |
| `compare=` where the fit dropped a direction and the paired risk has a standard error of 0 up to rounding, as with identical clusters | nothing can judge what the dropped direction carried. Assess each score without `compare=` | `DataError` |
| the two losses differ by a constant | the paired row has no spread | `DataError` |
| the paired direction exceeds either [loss limit](#external-scores) | the fit cannot distinguish the scores reliably. Assess each separately | `DataError` |
| `assess_score` or `targeting_curve` naming another design column: the outcome, the treatment, an indicator, weights, a cluster, replicate or sampling column, an encoded categorical, or an adjustment column dropped as constant | the study keeps such a column only as prepared, and a score computed from adjustment columns by a rule fitted on other rows is none of them | `DataError` |
| `assess_score` or `targeting_curve` naming a two-phase adjustment column that is not in `phase_one=` | the study holds it filled outside phase two; a column recorded on every row is named in `phase_one=` | `DataError` |
| `assess_score` with `compare=` a sequence of two or more columns | a joint interval over every pair of three or more scores is not built | `implementation_gap`, roadmap X98 |
| `assess_score` with `repeats` above 1 | a median over splits of jointly targeted risks has no reviewed joint covariance | `inference_gap` |
| `assess_score` with `n_bootstrap` above 0 | the refit bootstrap is not built; the influence-curve intervals are reported | `inference_gap` |
| `assess_score` on a fit with `cluster_variance="jackknife"` or `replicate_variance="refit"` | the assessment is one fluctuation of the parent fit, and its rows are not refitted. A linearized replicate variance is supported | `inference_gap` |
| `assess_score` with `target_weights=True`, a declared stopping rule, a non-pooled targeting scheme or `cv_evaluation=True` | every row loads several score columns, which the weighted submodel cannot carry; the fluctuation is one pooled solve under the relative stopping test | `implementation_gap`, roadmap X98 |
| `targeting_curve` without `score_kind="external"`, with `computed_from` outside the adjustment set, or on an in-sample curve, for the score or the `compare=` column | as `assess_score` | `invalid_declaration` |
| `curve.diagnostics.targeting_curve(split=...)` with a split that is not a fraction in $(0, 1)$ | a fold average of fold-specific curves is a property of the learning algorithm; its only source (Imai and Li 2023, Section 4) covers difference-in-means scores in a randomized experiment | `invalid_declaration` |
| a targeting curve with `repeats` above 1 | a median over splits of a whole curve has no reviewed joint law | `inference_gap` |
| a targeting curve with `target_weights=True` or a declared stopping rule | every row loads several weight columns, which the weighted submodel cannot carry; a declared stopping rule needs a stopping context no curve builds | `implementation_gap`, roadmap X92 |
| a targeting curve on an ATE fit with a non-pooled targeting scheme or `cv_evaluation=True` | the curve fits one pooled fluctuation over every evaluation row | `implementation_gap`, roadmap X92 |
| a targeting curve on an ATE fit with `n_bootstrap` above 0 | the curve's intervals come from its half-sample bootstrap | `inference_gap` |
| `compare=` on route 2 of an engine fit | the column is read from the producing study, which an engine fit does not keep | `invalid_declaration` |

Each one is raised before any learner is fitted. `tests/unit/test_conditional_contrast.py`
pins its text, the score assessment's among them, and `tests/unit/test_projection_compositions.py`
pins the rows of the four compositions above.

## Status and evidence

The registered [conditional-projection study](method-evidence/conditional-projection.md)
passed every one of its 64 property cells and its three primary tests, and the registered
[projection-compositions study](method-evidence/projection-compositions.md) passed every one of
its 56 gated property cells and its two primary tests, and the registered
[projection-evidence study](method-evidence/projection-evidence.md) passed every one of its 37
gated property cells and its two primary tests, and the registered
[projection-methods study](method-evidence/projection-methods.md), under the `reporting`
policy, passed every one of its 25 gated property cells and its primary test. The registered
[study of few deciding rows](method-evidence/projection-thin-cells.md), under the `reporting` policy,
passed all of its gates on thin modifiers of a conditional contrast, and adds the Student $t$ to `T49.known`. Their support rows `T49` (the CATE projection,
family `P13`) and `T50` (the log-CRR projection, `P14`) label a fit `supported` when its key is
one a study measured, with binary outcome (continuous on the `.continuous` row) and treatment, and, except on the `.pooled`, `.drtmle` and `.ctmle_oat` rows, one
outcome regression per arm (`outcome_by_arm=True`):

| row | composition | study |
| --- | --- | --- |
| `T49`, `T50` | complete outcomes, stacked cross-fitting | conditional-projection |
| `T49.known` | the same with `treatment_probabilities=`, and the Student $t$ of a coefficient that fewer than 40 rows decide | conditional-projection, projection-thin-cells |
| `T49.arms3` | three arms | conditional-projection |
| `T49.weighted` | sampling weights | conditional-projection |
| `T49.clustered` | equal clusters | conditional-projection |
| `T49.missing`, `T50.missing` | outcomes missing at random | conditional-projection |
| `T49.in_sample`, `T50.in_sample` | the in-sample fit with its Wald interval, and separately the [full-refit percentile interval](#bootstrap) at the measured settings | projection-compositions |
| `T49.in_sample.missing_treatment`, `T50.in_sample.missing_treatment` | a treatment missing at random, fitted in sample | projection-compositions |
| `T49.in_sample.missing_both` | a missing treatment and missing outcomes, in sample | projection-compositions |
| `T49.strata`, `T50.strata` | `strata=` with stacked cross-fitting | projection-compositions |
| `T49.repeats`, `T50.repeats` | `repeats=3` with stacked cross-fitting | projection-compositions |
| `T49.pooled`, `T50.pooled` | one pooled outcome regression, iid rows, complete outcomes, stacked cross-fitting | projection-evidence |
| `T49.intermediate`, `T50.intermediate` | the controlled direct effect with Z held at 0 or 1, stacked cross-fitting | projection-evidence |
| `T49.drtmle.known` | the DR-TMLE projection in sample with `"Q"` in the guard and `treatment_probabilities=`, with its interval | projection-methods |
| `T49.drtmle.known.continuous` | the same with a continuous outcome | projection-methods |
| `T49.drtmle` | the DR-TMLE projection in sample with a binary outcome and an estimated mechanism, the point only | projection-methods |
| `T49.ctmle_oat` | the per-arm outcome-adaptive C-TMLE projection in sample, the point only | projection-methods |

The simultaneous band has its own label: the Rademacher band with 1,000 draws reads `supported`
on `T49`, `T50`, `T49.clustered` and `T49.repeats`, where `projection-evidence` measured its
joint coverage (`PROJECTION_BAND_CELLS` in `cleverly/_support_families/_projection.py`). A pooled outcome
regression with any other composition, a composition no group measured (weights with clusters,
or strata with a missing treatment, for example), the bootstrap of a cross-fitted fit and the
band on any other key or with other settings read `experimental`. The cross-fitted bootstrap's label names
[F2](../roadmap.md#f2-targeted-bootstrap-inference); the study published its readings on that fit,
coverage 0.927 to 0.952, without a verdict. On this axis the
outcome-regression option reads the other way round from the point estimands: the measured fit
is the per-arm one, and the support key holds `outcome_by_arm`, so a pooled projection matches
only the `.pooled` rows. The key keeps the option now that the point study `option-outcome-by-arm`
is registered and the option's fit condition is deleted
(`tests/unit/test_option_outcome_by_arm_witness.py`). The external-score check
has its own measured configurations, below.

The in-sample composite fit and the in-sample log ratio read SE ratios up to 2.4% below 1 at
n = 2,000 and 4,000, inside the declared band. A diagnosis on fresh draws traced this to a
finite-sample effect that closes as n grows and that the shipped composite ATE shares
([projection compositions](method-evidence/projection-compositions.md#rows-that-read-just-below-1)).

The study was declared in `tests/studies/conditional_projection.py` with its verdicts in
`tests/studies/conditional_projection_properties.py`, and its declared run is
`python -m tests.canonical.conditional_projection.regenerate`, whose docstring holds the
red-cell reading. The declaration fixed, before the run:

| family | groups | rule |
| --- | --- | --- |
| `interval_calibration` | `trial_2k`, `obs_1k`, `obs_4k`, `crr_1k`, `crr_4k`, `multi_4k`, `clustered_4k`, `obs_missing_4k`, `obs_missing_crr_4k`, `assess_score_2k` (R = 4,800), and `weighted_sl_2k` with the ensemble learner and 5 outer folds (R = 3,600) | 99% bootstrap SE-ratio interval in [0.93, 1.07] and 99% Clopper-Pearson coverage interval in [0.92, 0.98] |
| `bias` | `slow_1k`, `slow_4k`, `slow_16k` (both nuisances off by $5 n^{-1/3}$ on the logit scale; R = 4,800, slope over the rungs reported); `noweight_dr_4k` and `missing_dr_4k` (a declared wrong outcome regression) | 99% interval of the standardized bias inside $\pm 0.25$ |
| `type_i_error`, `power` | the df-2 heterogeneity test at slope 0 ($n = 2{,}000$, R = 2,400) and 0.10 ($n = 4{,}000$, R = 1,000; power 0.933, noncentrality 14.27) | rejection upper end at most 0.10; lower end at least 0.80 |

The ladder claims bias and not interval calibration. With both nuisances wrong on purpose, the
plug-in variance overstates the spread at 1k (the re-review's pilot read SE ratios up to about
1.06), so the band would read a conservative interval as a defect. Its coverage is published
on the bias rows without a gate.

Each control shares its group's draws and must fail: the row-level SE of the intercept and the
`W1` slope on `clustered_4k`, where `W1` and the treatment are cluster level, falls below the
SE-ratio band. The `W3` slope varies within clusters, so its row-level SE is close to the
clustered one and carries no control row. The T-learner (the projection of
$\bar Q_1 - \bar Q_0$), the IPW projection, the one-step with unit weights in place of $1/g$,
the one-step without $1/\Pi$, and the spline-GLM fit that drops the sampling weights each have
a bias interval wholly outside $\pm 0.25$ of their own spread.
`tests/unit/test_conditional_projection_design.py` computes the power and type-I pass
probabilities and each control's detection probability (above 0.99) from the laws by quadrature.
The plan's fixed-size EP cell, `ep_fixed_obs_4k`, moved to the `ep-cate` study.

The calibration rows' pass probabilities are read at SE ratios from a pilot on its own seed
stream, committed as `tests/studies/conditional_projection_pilot.csv`: 2,400 fits of each GLM
group and 960 of `weighted_sl_2k`. At a calibrated SE the family of 33 rows passes with
probability 0.996. The piloted ratios of each learner spread no more than their noise
(Cochran's $Q$, $p = 0.79$ for the GLM rows and 0.86 for the ensemble rows), around common
ratios of 1.002 and 1.012. At those common ratios the family passes with probability 0.962.
Read row by row, the pilot's own noise counts as miscalibration and the family rate falls to
0.78, mostly from the three ensemble rows. The pilot also gives the row-level SE ratios on
`clustered_4k`: 0.78 and 0.77 for the intercept and `W1`, and 0.97 for `W3`.

The fast-tier instruments are:

- exact-law point and influence-curve checks against a Gâteaux derivative on the binary,
  missing-outcome, three-arm and weighted discrete laws, with clusters, both scales, and double
  robustness of the point under a wrong outcome regression
  (`tests/unit/test_effect_modification_exact.py`);
- the identity MSM `[1, a, W, aW]` cross-check, and the constant basis against the ATE and the
  log risk ratio;
- nonzero witnesses of the residual term, and mutation controls that the exact checks must
  fail: the arm sign replaced by its absolute value, a third arm given a nonzero weight, and the
  reference arm dropped from the log-ratio curve;
- the heterogeneity statistic on a two-modifier exact law, equal to the exact noncentrality on 2
  degrees of freedom, with clusters summed within each cluster, and the intercept-free basis
  refused because its test would reject a constant effect;
- the row weights reaching each candidate of the ensemble in every outer and inner fold, by a
  spy, with the weightless member fit as a mutation that must fail;
- Gâteaux checks of the score risk on both scales, on the complete and the missing-outcome law, with the risk curve that omits the term for the
  constant as a mutation that must fail, and the true CATE calibrated to intercept 0 and slope 1
  (`tests/unit/test_conditional_contrast.py`).

The registered [score-assessment study](method-evidence/score-assessment.md)
(`tests/studies/score_assessment.py`, run by
`python -m tests.canonical.score_assessment.regenerate`) passed its primary test and all 49
property cells, with no failed fit. Its 32 calibration rows, at R = 15,200, read SE ratios from
0.989 to 1.017 and coverage from 0.948 to 0.953. The paired Wald test rejects in 0.050 of the
replications at equal risks and in 0.896 at the declared difference. Under a declared wrong
outcome regression every TMLE risk difference stays within 0.11 SD of the truth, while the
untargeted plug-in misses by 4 to 49 SD. An estimate of `assess_score` reads `supported` when
its configuration is one a group measured, with a binary treatment, iid unweighted rows,
complete outcomes, nuisances cross-fitted on 10 folds or more and every numerator within
relative distance $10^{-8}$ of the retained span:

| scale, outcome, mechanism | single-score rows | paired row |
| --- | --- | --- |
| difference, binary, estimated | `conditional-projection` `assess_score_2k`; `score-assessment` `paired_2k` | `paired_2k` |
| difference, binary, known | `paired_trial_2k` | `paired_trial_2k` |
| difference, continuous, estimated | `paired_cont_2k` | `paired_cont_2k`, `equal_cont_2k`, `power_cont_2k` |
| log ratio, binary, estimated | `single_crr_4k`, `paired_crr_4k` | `paired_crr_4k` |

`cleverly.effect_curves.SCORE_ASSESSMENT_MEASURED` and `SCORE_PAIRED_MEASURED` hold the table, and
`tests/unit/test_score_assessment_tmle.py` checks that every group it names ran and passed. Every
cross-fitted group ran 10 folds (`SCORE_MEASURED_FOLDS`). An assessment on an ATE fit whose split
has fewer reads `experimental` and names both counts, under any composition below but the in-sample
one, which has no split. The difference-scale groups of `score-assessment` run at n = 2,000 and the
log-ratio groups at 4,000: at 2,000 rows the pilot's SE ratio of 1.047, the best-constant term plus
an unexplained excess, predicted that no replication count up to 50,000 meets the calibration rule,
and no interval was measured there. The study page gives that term's measured size, the reduced-span
counts, and the limits of what the study can see.

Weights, clusters, missing outcomes, a pair of arms of a multi-arm treatment, an ATE fit without
cross-fitting, a larger distance and every other configuration read `experimental`, except the
single compositions measured next. A clustered fit with fewer than 40 clusters gives the reason
that its interval takes a $t(J - 2)$ reference no score-assessment study measures, in place of
the reason for clusters. The registered
[`score-assessment-compositions`](method-evidence/score-assessment-compositions.md) study measured
the first five of these, one at a time, on the difference-scale binary paired design with an
estimated mechanism: sampling weights at n = 2,000, 800 clusters of 5, outcomes missing at random
and the pair $(2, 0)$ of three arms at n = 4,000, and an ATE fit in sample at n = 2,000.
`cleverly.effect_curves.SCORE_COMPOSITIONS_MEASURED` lists those five, and an assessment with
exactly one of them on that configuration reads `supported`, naming both studies. Two of them
together, or one on another scale, outcome or mechanism, stays `experimental`.

The score assessment's fast-tier instruments (`tests/unit/test_score_assessment_tmle.py`) are:

- the paired point against the functional and its curve against the Gâteaux derivative on a
  three-cell law, on both scales, with the sign following the order, and mutations of the
  second-moment term, the residual term and the cancelled comparator term, each with a witness
  that the term is not small;
- on a six-cell law where the fluctuation does not saturate, the paired row equal to the
  difference of the single rows of one fit; every estimate exact under a wrong outcome
  regression and the oracle mechanism, while three mutations of the numerators miss it; and the
  substitution equal to the one-step at the targeted fit;
- the targeted regressions in range where the one-step's weights turn negative, the log-ratio
  calibration as the unique minimizer of a convex loss, and a loud failure when the log-ratio
  alternation cannot settle;
- missing outcomes, observation weights and the three cluster cases, the support labels and
  their tables, and the report.

The [`ep-cate` study](method-evidence/ep-cate.md), declared in `tests/studies/ep_cate.py` with
its verdicts in `tests/studies/ep_cate_properties.py` and run by
`python -m tests.canonical.ep_cate.regenerate`, passed every primary test and all 21 gated
cells. At 4,000 rows the upper bounds of the oracle comparison run from 0.033 to 0.076 and every
growth bound is at most 0.065. On the rescue laws EP reads 0.67 and 0.72 (upper bounds 0.72 and
0.77) while its T-learner reads 3.08 and 2.94. The fixed-size coefficients have standardized
biases of at most 0.030.

Its laws are hte3's code at `eac64673` (the d = 3 generator differs from EPL App B.2: noise SD 1, `positivity=TRUE` is the limited overlap,
and the simple CATE under moderate overlap is $1 + W_1$), with the noise truncated at $\pm 4$.
The two rescue laws are the complex d = 3 laws with App B.2's noise, SD 2 truncated at
$\pm 8$. Each gate reads the paired mean of
$\log \mathrm{ISE}(\text{EP}) - \log \mathrm{ISE}(\theta_{n0})$ over replicates, one-sided at
99%:

| gate | cells | rule |
| --- | --- | --- |
| oracle comparison (EPL Theorem 5) | every law but the rescue laws, the plan's ensemble, the schedule $k(n) = 3, 4, 5$ at $n = 1{,}000, 2{,}000, 4{,}000$ | upper bound at 4,000 below $\log 1.5$ |
| no growth | the same | upper bound of the change from 1,000 to 4,000 below $\log 1.25$ |
| DR rescue | the rescue laws, both overlaps, a per-arm main-terms linear outcome learner | upper bound at 4,000 below $\log 3$, and no growth |
| control that must fail | the T-learner at that learner | lower bound at 4,000 above $\log 3$ |
| fixed size, `ep_fixed_obs_4k` | the observational law of `conditional-projection`, `model=Linear(["W1", "W3"])`, R = 2,400 | each coefficient's standardized bias inside $\pm 0.25$ |

The rescue claim depends on the outcome noise. With a wrong outcome regression the EP curve
stays consistent when the propensity is right, but the residual $Y - \bar Q_n$ enters its
variance, and the oracle's does not carry it. When the outcome noise is small, that residual
dominates. In the pilot at hte3's noise SD of 1 the misspecified-learner EP has a mean log ratio
of about 1.45 at $n = 4{,}000$ under both overlaps, an ISE about four times the oracle's, against
$\log 3 = 1.10$. Under App B.2's SD of 2, the setting of the paper's rescue claim, it reads 0.71
(moderate overlap) and 0.64 (limited). The code-law reading stays in the study as an ungated
diagnostic row, and the gate runs at App B.2's noise, as the study declared before its run.

The replicate count of each law comes from pilots on their own streams
(`tests/studies/ep_cate_pilot.csv`; the rescue laws' stream is separate) by the plan's sizing
rule, and `tests/unit/test_ep_cate_design.py` pins it: 300 for the d = 3 laws and the rescue
laws and 200 for the d = 20 laws. Each gate's pass probability is averaged over the pilot's
own uncertainty in its mean and spread, and every gate passes with probability at least 0.9;
the whole family passes with probability 0.93. A growth row red while its 1,000-row mean is
below 0 and the same estimator's 4,000-row gate is green is read before the run as EP
approaching the oracle from below, and is reported rather than treated as a defect; with that
reading the family is free of a defect suspect with probability 0.97. The 2,000-row d = 3 groups feed only the ungated rate report and run
100 replicates.

No comparator is registered. A comparison artifact (`tests/studies/ep_hte3.py`) pairs the EP
curve with hte3 `Lrnr_cate_EP(targeting_style="dr")` at `eac64673` on the same draws and
nuisance estimates, 100 replicates per cell. In all eight cells, the four d = 3 laws, the two
d = 20 laws and the two rescue laws, the one-sided 99% upper bound of
$D = \log \mathrm{ISE}(\text{cleverly}) - \log \mathrm{ISE}(\text{hte3})$ is at most 0.069,
below the margin $\log 1.25 = 0.223$, and the two-sided 98% interval lies inside $\pm\log 1.25$
([comparison with hte3](method-evidence/ep-cate.md#comparison-with-hte3)). hte3's debiasing is
the linear Method 2, so the two agree only to $o_p(n^{-1/2})$ and the comparison is of different
estimators; its mutation control, which removes the propensity, fails as required.

The [`ep-crr` study](method-evidence/ep-crr.md) (`tests/studies/ep_crr.py`, run by
`python -m tests.canonical.ep_crr.regenerate`) passed every primary test and all 13 gated
cells, and every oracle Hessian was positive definite. At 4,000 rows EP's upper bounds run from
$-0.063$ to $-0.017$; the intercept-only learner's EP reads $-0.09$ against its T-learner's 0.92,
and the offset learner's EP 0.25 (upper bound 0.30) against 1.22.

Its laws are hte3's `generate_data_RR.R`: $W \sim U(-1, 1)^3$, a binary outcome with
$\operatorname{logit} \mu_0(0, w) = -1 + 0.3 \sum_k (w_k + \sin 4 w_k)$, the log CRR
$0.1(-1 + \sum_k w_k)$ (simple) or $0.1(-1 + \sum_k \{w_k + \sin 4w_k\})$ (complex), and the
two overlaps; $\mu(1, w)$ stays below 0.8, so nothing is clipped.

The `ep-crr` oracle minimises the
one-step log-CRR risk at the true nuisances on the same sieve. That risk is not convex in
general (EPL Section 3.2), so each replicate records whether the oracle's Hessian is positive
definite. A replicate where it is not is excluded from its group's comparisons, and a gated row
is red when more than 1% of its group's replicates were excluded.

The gates are as in
`ep-cate`, with the rescue margin at $\log 1.5$, on the complex law at limited overlap with two
wrong outcome learners, each with its T-learner as the control. The first ignores $W$. The
log-ratio debiasing features span a per-arm logistic model on the sieve and this law's
$\operatorname{logit} \mu_0$ is nearly additive, so even a debiasing without the $1/\pi$ weight
recovers the curve there: that cell shows that the debiasing corrects an intercept-only $\mu$,
and does not see the weight. The second is the true regression with the treated arm's logit
off by $2\{(\sum_k W_k)^2 - 1\}$, whose cross terms lie outside the additive sieve, so only the
weighted correction removes the error; its growth row is reported, not gated, because with
$\mu$ wrong the remainder is first order in the error of $\pi$ and no theorem bounds the
ratio's growth. No DR-learner is compared, since the ratio has no such pseudo-outcome.

In the `ep-crr` pilot
(`tests/studies/ep_crr_pilot.csv`) EP reads between $-0.08$ and $-0.02$ at 4,000 on every law,
and the intercept-learner EP $-0.08$ against its T-learner's $1.02$. A second pilot of 100
replicates at each end of the simple law at limited overlap
(`tests/studies/ep_crr_growth_pilot.csv`) reads $-0.14$ at 1,000 and $-0.08$ at 4,000. The
offset pilot (`tests/studies/ep_crr_offset_pilot.csv`, 31 replicates at each end) reads the
offset-learner EP at 0.25 (SD 0.34) at 4,000, its T-learner at 1.35, and EP with the weight
replaced by 1 at 1.72, so that mutation fails the rescue gate with probability above 0.999.
At R = 300 every gate passes with probability at least 0.95 averaged over the pilots'
uncertainty, and the family with probability 0.93. The test
`test_the_inverse_propensity_weight[log_ratio]` in `tests/unit/test_ep_exact.py` checks the
weight exactly on a small population. No oracle Hessian failed in 24,000 checks on the gated
laws and sizes (`tests/studies/ep_crr_hessian_pilot.csv`), so the 1% exclusion bound turns no
row red with probability above 0.9999 even at the 95% upper rate.

No comparator is registered for `ep-crr` either. The same comparison artifact pairs this curve
with hte3 `Lrnr_crr_EP` on the same draws and nuisance estimates. In all six cells the upper
bound of $D$ is at most 0.081, below $\log 1.25$, the cells are similar within $\pm\log 1.25$,
and the mutation control that sets the propensity to 0.5 fails as required
([comparison with hte3](method-evidence/ep-crr.md#comparison-with-hte3)).

The [`ep-outcome-types` study](method-evidence/ep-outcome-types.md)
(`tests/studies/ep_outcome_types.py`) carries `ep-cate`'s gates to the outcome types `ep-cate` did
not draw, and passed all 21 gated cells and its 3 primary rows. On a binary outcome at the declared
schedule, EP's mean log ISE ratio against the oracle at $n = 4{,}000$ is at most 0.004 on every law
(upper bounds $-0.023$ to $0.0085$, against $\log 1.5$), and no growth bound from 1,000 to 4,000
exceeds 0.0089. On a continuous outcome every fixed-size EP coefficient's standardized bias is
below 0.03, with the spline learner and with the rescue learner. Both controls fail as declared:
the T-learner on the offset learner reads 1.11 (lower bound 1.09), and the rescue learner's plug-in
W3 slope reads 146 error SDs off its truth. The log ratio on a continuous outcome was declared and
piloted but not run: the pilot read EP well above the oracle on the complex laws, which the
diagnosis traced to the ensemble's slow outcome-regression rate through the log contrast's
second-order term, not to a defect in the fit, so that composition stays `experimental`.

The [`ep-assessment` study](method-evidence/ep-assessment.md) (`tests/studies/ep_assessment.py`)
passed its three gated cells: the calibration slope reads 0.986 (99% interval 0.985 to 0.987),
the stretched control 0.657, and the risk difference has the right sign in all 300 strong-law
replicates. `relative_sd` reads 0.009 and 0.077, and no replicate warns. It reads the
diagnostics of an EP curve on the complex d = 3 law at moderate overlap and on a weak law with
the constant CATE 0.1, at $n = 2{,}000$ with the ensemble:

| reading | claim | control |
| --- | --- | --- |
| out-of-fold calibration slope, 300 replicates | the 99% interval of its mean inside $[0.85, 1.15]$ | the curve stretched by 1.5 about its mean on the same folds, whose slope is exactly $1/1.5$ of the curve's: its 99% upper bound below 0.85 |
| stability, `relative_sd` over 5 split seeds, 100 replicates per law | none: reported only, with the share of each law's replicates above 0.5 | none |
| risk comparison, EP against the constant | the share of complex-law replicates whose reported DR risk difference has the sign of its exact value at the true CATE, with the same bound | none; at the weak law the share is reported only |

The pilot (`tests/studies/ep_assessment_pilot.csv`) reads the slope at 0.987 (SD 0.005) and
the stretched slope at 0.658, so the calibration claim and its control pass with probability
1.0, as does the sign share. The study declared stability as reported, not gated.
Refits under other split seeds reuse the same draw, and a curve's wiggle at a constant effect
comes from the draw, so `relative_sd` reads 0.088 at the weak law (0.009 at the complex law).
A claim that the weak law reads above 0.5 would fail at any R, and no control could make the
reading's warning fail.

The EP learner's fast-tier instruments are:

- the debiasing on finite-support populations with the curve indexed by part of $W$: the
  projection exact at a wrong outcome regression and at a wrong propensity, under missing
  outcomes and with a third arm, the saturated log ratio exact, and the unsaturated log ratio's
  gap reported (`tests/unit/test_ep_exact.py`);
- a mutation of each component that the exact checks must fail: the targeting sign, a dropped
  basis column, the contrast's direction, the third arm's feature, the offset, the $(2A - 1)$
  factor, the $1/g$ weight on both scales, the $1/\Pi$ weight, the log ratio's second block and
  its final-stage weight;
- the study layer at the oracle, the $b - a$ factor, the clip, the estimating equation against
  the TMLE projection, fold locality of the size selection (with a refit that sees its fold as
  the mutation), clusters kept whole in outer and inner folds, the row weights in every outer
  and inner outcome and treatment fit (with a fit that drops them as the mutation), and each
  refusal before any learner, a declared size above the family's largest member among them
  (`tests/unit/test_ep_contract.py`);
- frequency weights: on both scales, integer row weights fit the same curve as the rows
  repeated, to $10^{-10}$, and dropping the row weight from the debiasing weight or from the
  final stage breaks the equality;
- the cross-validated risk table recomputed by hand, on a weighted sample and both scales, from
  each fold's curves, the outer out-of-fold pseudo-outcomes at the held-out rows and the row
  weights, to $10^{-12}$: evaluating on the training rows, swapping $D_t$ and $D_r$, or dropping
  the weights moves it.

The [evidence manifest](evidence.md#the-table) lists them. The source is
van der Laan, Carone and Luedtke (2024; v2 dated 2026), arXiv:2402.01972v2, a preprint; see the
[reference list](../references.md#conditional-effects).

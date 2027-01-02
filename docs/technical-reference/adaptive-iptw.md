# Adaptive-propensity IPTW

## What this solves

`AdaptiveIPTW` reports the Horvitz-Thompson mean of each treatment arm. It tilts the fitted
propensity along the reduced regression of the outcome on that propensity. The estimator fits no
outcome regression. `AdaptiveIPTWMethod` selects it through `CausalStudy`.

The estimator reports a point estimate for every supported fit. It reports a standard error, an
interval and a p-value only when the treatment mechanism is known. [When an interval is
reported](#when-an-interval-is-reported) gives the reason.

| fit | point estimate | standard error, interval, p-value |
| --- | --- | --- |
| complete data, treatment probabilities declared with `treatment_probabilities=` | yes | yes, from the influence curve, unless an arm the estimate reads has one observed outcome value in its stratum |
| complete data, treatment mechanism estimated | yes | no. The status is `estimated_mechanism_plugin` |
| missing outcome or missing treatment | yes | no. The response factor is estimated |
| complete-data `ey_obs` alone | yes, the sample mean | yes. The estimate reads no mechanism |

The example fits one estimator twice on one sample. The first fit estimates the mechanism. The
second fit declares it.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators import AdaptiveIPTW

rng = np.random.default_rng(0)
n = 600
w = rng.normal(size=n)
g = 1 / (1 + np.exp(-0.8 * w))
a = rng.binomial(1, g)
y = rng.binomial(1, 1 / (1 + np.exp(-(0.5 * a + 0.7 * w))))
frame = pd.DataFrame({"W": w, "A": a, "Y": y})

estimator = AdaptiveIPTW(
    treatment_learner=LogisticRegression(),
    reduced_outcome_learner=LinearRegression(),
    estimands=["ey1", "ey0", "ate"],
    cross_fit=False,
    simultaneous=False,
    random_state=0,
)
columns = dict(outcome="Y", treatment="A", covariates=["W"])
estimated = estimator.fit(frame, **columns).single()
known = estimator.fit(
    frame, treatment_probabilities=np.column_stack([1 - g, g]), **columns
).single()
print(estimated.inference_status, known.inference_status)
```

The first fit prints `estimated_mechanism_plugin`. Its `std_error`, `ci` and `pvalue` raise
`CapabilityError`. The second fit prints `influence_curve`. Pass explicit learners in a fit. With
the default learner library, a cross-fitted fit at the default 10 folds makes up to 475 Super
Learner fits (`effect.planned_fits(method=AdaptiveIPTWMethod())` gives the count) and takes about 20 minutes at 3,000 rows and five
covariates with a binary outcome on one core.

The [randomized-pilot example](../examples/randomized-pilot.ipynb) fits `AdaptiveIPTWMethod` with
recorded treatment probabilities and five folds, beside cross-fitted TMLE on the same declaration.

## The estimator

A key is one targeting problem with an indicator $I$, a mechanism $g$ and an outcome $T$. Each key
has its own tilt, reduced regression and score equation. Baseline strata add one of each per
stratum. The preview and fit check that each reported mean or contrast has a distinct
name across the marginal and stratum estimates, as in
[point-treatment TMLE](point-treatment-tmle.md).

| key kind | indicator $I$ | outcome $T$ | mechanism $g$ |
| --- | --- | --- | --- |
| arm | $1\{A = a\}$ | $Y$ | $g(a \mid W)$ |
| composite arm, with `delta=` or `treatment_delta=` | $\Delta_A \Delta 1\{A = a\}$ | $Y$ | $P(\Delta_A = 1 \mid W) P(A = a \mid \Delta_A = 1, W) \pi(a, W)$ |
| deterministic regime $d$ | $1\{A = d(W)\}$ | $Y$ | $\sum_a g(a \mid W) 1\{d(W) = a\}$ |
| stochastic regime, one key per regime and arm | $1\{A = a\}$ | $g^*(a \mid W) Y$ | $g(a \mid W)$ |
| natural course, with `delta=` | $\Delta$ | $Y$ | $\pi(A, W) = P(\Delta = 1 \mid A, W)$ |

A regime key needs a density that is known before the fit. A density that is 0 or 1 on every row
takes the deterministic key. Any other known density takes the stochastic key.

For each key, with weights $w$ and the fitted mechanism $g$ clipped to `g_bounds`, the loop runs
in this order.

1. Fit the reduced regression $Q_r = E(T \mid I = 1, g)$ on the rows with $I = 1$. Set
   $H = Q_r / g$ and $D_g = H (I - g)$.
2. Compute the one-step value $P_n[w I T / g] / P_n[w] - P_n[w D_g] / P_n[w]$ at these initial
   nuisances.
3. Tilt the mechanism by $\operatorname{logit} g^* = \operatorname{logit} g + \epsilon H$. Solve
   $\epsilon$ by weighted logistic maximum likelihood on $I$. The solver clips $g^*$ to `g_bounds`
   at every step. In each round the solver divides each column of $H$ by its
   weighted mean absolute value $d_j = P_n[w |H_j|] / P_n[w]$, using 1 for a zero
   mean. It divides the fitted coefficient by the same $d_j$ to record $\epsilon_j$
   and apply it to each fold's original column. This preserves the linear predictor
   and keeps the inner stopping tests independent of the units of the direction.
4. Refit $Q_r$ on $g^*$. Repeat steps 3 and 4 until the relative score $P_n[w D_{g^*}]$ meets
   `tol`, or `max_iter` rounds pass.
5. Report $P_n[w I T / g^*] / P_n[w]$ with the influence curve at the refitted $Q_r$ and $g^*$.

`form="targeted"` reports the value of step 5. `form="one_step"` reports the value of step 2.
A fit computes both forms. `result.extra["adaptive_iptw"]` records the other form, the untargeted
Horvitz-Thompson value, the tilt steps, the rounds and the stop reason.

**Changing units.** Multiplying a continuous outcome by a positive constant
scales the tilt direction by that factor if the reduced learner scales its
predictions accordingly. The internal rescaling removes that factor from the
solve. The refitted score in the original units still decides convergence.

**Changing the zero of a continuous outcome.** Adding a constant to every outcome
leaves the causal ATE unchanged but can move the targeted estimate and its interval.
Even if each arm's reduced prediction increases by 7 when you add 7, the tilt
direction changes from $Q_r/g$ to $Q_r/g + 7/g$. Solving that score does not
force each arm's inverse weights to sum to the same total.

In one simulated sample of 600 people with declared treatment probabilities and a
true ATE of 1, adding 7 moved the estimate from 1.1533 (95% interval 0.8333 to
1.4718) to 1.1434 (0.8170 to 1.4663). Both fits converged. In simulations with
declared probabilities, the change was typically about 0.05 standard errors and
reached about a third of a standard error in small samples. The estimate can also
move with fitted treatment probabilities.

Choose and report the outcome origin before fitting and keep it fixed when
comparing results. If the ATE estimate must stay the same when you add a constant,
use `form="one_step"`. This works provided each arm's reduced regression shifts
its predictions by the same constant.

Contrasts, ratios, `ey_obs`, `par` and `paf` come from the shipped target machinery over the arm
means. A Horvitz-Thompson mean is not a substitution estimator. A binary-outcome mean can leave
$(0, 1)$.

A request for `rr`, `or` or `paf` raises `DataError` after targeting when a mean it
needs leaves its domain. The test has a margin of `tol` times the summed score scale of the arm's
keys. For an arm whose observed outcomes are all 1, the score is the mean minus 1. So the fit does
not resolve that mean closer to 1 than the margin. The default report and `estimands="all"` drop
that target instead, and the fit warns with `DataWarning`.

## Contract

Before fitting the propensity or reduced regression, both forms check the
[observation weights](point-treatment-tmle.md#weights-strata-and-clusters) of each
requested arm. A group with only zero weights raises `DataError` before averaging.

| item | contract |
| --- | --- |
| base result | van der Laan (2012), WP302, Theorem 1, Section 2, pp. 5-6, with Lemma 1, p. 27, and Lemma 2, p. 28. The treatment-specific mean is $\psi_0 = E_0 E_0(Y \mid A = 1, W)$. The IPTW functional is $\Psi(g) = P_n D(g)$ with $D(g) = Y I(A = 1) / g(1 \mid W)$ |
| reduced regression | $Q_{r,0} = E_0(Y \mid A = 1, g_0(W))$. The estimator $Q_{r,n}$ regresses $Y$ on $g_n(W)$ among the rows with $A = 1$, and treats $g_n$ as a fixed covariate |
| targeting | WP302 fits one logistic step with the covariate $H_n = Q_{r,n} / g_n$. The loop above refits $Q_r$ on $g^*$ and steps again. Lemma 2 takes any $g^*_n$ that solves $P_n D_{H_n}(g^*_n) = 0$ and writes $\Psi_1(g^*_n) - \Psi_1(g_0)$ as the curve term plus remainders $R_{1,n}$, $R_{2,n}$ and $R_{3,n}$. The conclusion is an expansion only when the three are $o_P(n^{-1/2})$, which needs $\bar g^*_n \to \bar g_0$. So the converged loop is covered under the conditions at the fitted bound |
| influence curve | $IC = D(g_0) - \psi_0 - H_0 (A - g_0)$, evaluated at the final nuisances. The sign of the last term is minus. [The defects of WP302](#defects-of-wp302) record the printed sign |
| one-step form | $\psi_{os} = P_n D(g_n) - P_n D_{H_n}(g_n)$ at the initial $(g_n, Q_{r,n})$. WP302 does not state it. The `drtmle` vignette, lines 1317-1323, and `R/adaptive_iptw.R`, lines 208-215, give the form. The exact identity $P_0 D(g) - P_0 D_{Q_r/g}(g) - \psi_0 = P_0[(Q_{r,0,g} - Q_r)(g_0 - g)/g]$ holds, with $Q_{r,0,g} = E_0(Y \mid A = 1, g_0(W), g(W))$. The remainder is second order under H1, and identically 0 under H2. Otherwise it carries the linear term of [the validity condition](#the-validity-condition), so the one-step form takes the same H2 rule |
| data-adaptive choices | Theorem 1 takes $g_n$ as any estimator. It names the super learner with cross-validated weights as its example, on pp. 4-7. So learner selection inside $g_n$ supports the point estimate. The interval needs the condition below |

The steps from Theorem 1 to each key kind are standard steps of the roadmap
[Eligibility](../roadmap.md#eligibility) table. [Natural-extension
verdicts](natural-extension-verdicts.md) records each step. The table states the step, and the
consequence for the interval.

| step | statement | point estimate | interval |
| --- | --- | --- | --- |
| S1 | an indicator reduction to $1\{A = a\}$ for each arm | all arms | known mechanism only |
| S2 | a fixed-dimension stack of the arm curves. Contrasts, ratios, `par` and `paf` follow by linearity and the delta method. Complete-data `ey_obs` is the sample mean with curve $Y - EY$ | all targets | known mechanism only |
| S3 | the composite indicator $\Delta_A \Delta 1\{A = a\}$ with the composite mechanism, under the missing-at-random identification of the composite contract | arm keys and regime keys, in sample and cross-fitted | none. The response factor is estimated |
| S4 | a known mechanism: Theorem 1 at $g_n = g_0$. The tilt is $O_P(n^{-1/2})$ and the remainders are $o_P(n^{-1/2})$ under C2 | complete data | yes |
| S5 | cross-fitting. Theorem 1 assumes a Donsker class. With `cross_fit=True`, fold $k$ fits its own $Q_r$ on designs from mechanism models that never saw fold $k$, and one pooled $\epsilon$ tilts every fold | all keys with a point estimate | known mechanism only, with the $\epsilon$-path condition below open. With `repeats > 1` the interval is the median rule of [Repeated splits](#repeated-splits) |
| S6 | observation weights: Theorem 1 on the weight-tilted law, by the chain rule for a known weight. The curve is $(w / P_n w)(D - \psi - D_g)$. A declaration beside non-constant weights must be read as the tilted law's mechanism, `mechanism_law="target"`. Under `"sample"` the fit refuses before any learner, because its reduced regression would read the declared mechanism rather than the tilted one | all keys | known mechanism only |
| S7 | clusters: the same result with independent clusters as the units and cluster-summed curves | all keys | known mechanism only, with the shipped few-cluster rules |
| S8 | baseline strata: Theorem 1 inside each fixed stratum, then a stack | all keys | known mechanism only |
| S9 | a deterministic regime $d$: $B = 1\{A = d(W)\}$ is a binary treatment with mechanism $g_d(W)$. Theorem 1 applies to $(W, B, Y)$ | in sample and cross-fitted, also with missing data | known mechanism, complete data |
| S10 | the natural-course mean: $\Delta$ is the treatment, $(A, W)$ is the covariate, and $\pi(A, W)$ is the mechanism | with `delta=`, in sample and cross-fitted | none. $\pi$ is estimated |
| S11 | a known stochastic regime: one key per arm with $T = g^*(a \mid W) Y$, summed by linearity | as S9 | known mechanism, complete data |

S5 uses a fold-wise construction. Fold $k$ fits its reduced regression $Q_{r,k}$ on the rows of
the other folds. At a row of fold $m \ne k$, the design is $g^{(-k,-m)}(W)$, from a mechanism
model fitted without folds $k$ and $m$. At the rows of fold $k$, the design is the production
$g^{(-k)}(W)$. So no row of fold $k$ reaches $Q_{r,k}$ through a generated design. Term [B] of
[DR-TMLE targeting](dr-tmle/targeting.md) is the term that this design removes.

The targeting solves one pooled $\epsilon$ at each row's own fold. The step then moves each fold's
designs along that fold's own covariate $Q_{r,k} / g_k$, from the first step on. This is the
cross-validated TMLE shape: fold-specific initial fits and one pooled fluctuation (Zheng and van
der Laan (2011), Sections 2 and 2.1, pages 2 to 6).

After the first step, fold $k$ reaches
$Q_{r,k}$ only through the steps $\epsilon_1, \dots, \epsilon_r$, at most `max_iter` of them,
one coordinate for each step and block. The interval argument then needs the reduced fit to be
continuous in those steps for a fixed training set. That is condition (S) of the DR-TMLE page,
restricted to that finite-dimensional path. This page does not prove it, so it stays
open. A key with an estimated mechanism reports a point only. Point consistency needs the
mechanism and $Q_r$ to converge.

The leave-two-out designs cost $K(K - 1)/2$ further fits of each estimated mechanism factor,
one per unordered pair of folds: 45 at the default `n_folds=10`. `fit_fold_mechanisms`
(`src/cleverly/estimators/_nuisance.py`) fits each pair $\{k, m\}$ once, on the rows outside
both folds. It reads that model at fold $m$'s rows for slab $k$ and at fold $k$'s rows for slab
$m$. At fold $k$'s own rows, slab $k$ holds the production mechanism, which the construction does
not read. `tests/unit/test_adaptive_iptw_fold_mechanism_cache.py` pins the slabs, bit for bit, to
a reference that fits each ordered pair separately. The construction needs at least three folds,
so a cross-fitted fit with `n_folds=2` is refused (R21).

A drawn split in which two
folds hold every trainable row of a class that an estimated factor needs is refused with a
`DataError` before any learner runs. The classes are each arm, both values of $\Delta$ and both
values of $\Delta_A$, counted over the rows outside the pair. More folds do not help, so use more
data or `cross_fit=False`. The X21 run-1 diagnosis
measured the pooled design that this replaced. On law WT at $n = 2{,}000$, its bias was about 0.4
SD. That diagnosis is planning evidence outside the repository.
`tests/unit/test_adaptive_iptw_foldwise.py` pins the construction.

The inherited conditions are as follows.

| id | condition |
| --- | --- |
| C1 | $D(g^*_n)$ and $D_{H_n}(g^*_n)$ lie in a $P_0$-Donsker class with probability tending to 1 in sample, or (E) and (S) hold under `cross_fit=True` |
| C2 | $P_0\{D(g^*_n) - D(g_0)\}^2 = o_P(1)$ and $P_0\{D_{H_n}(g^*_n) - D_{H_0}(g_0)\}^2 = o_P(1)$ |
| C3 | the three second-order terms of WP302 are $o_P(n^{-1/2})$. The middle term does not follow from any rate. [When an interval is reported](#when-an-interval-is-reported) treats it |
| C4 | the targeted score $P_n D_{H_n}(g^*_n)$ is $o_P(n^{-1/2})$. The fit's score check reports it |
| C5 | identification: consistency, no unmeasured confounding and positivity. S3 also needs the missing-at-random condition for $\Delta_A$ and $\Delta$ |

A wrong $g_n$ makes the estimator inconsistent, because the estimator has single robustness. Suppose
$Q_{r,n}$ does not converge to $Q_{r,0}$. A first-order term $P_0[(H_0 - H_\infty)(g_n - g_0)]$
then remains, and the reported curve omits it. The one-step standard error uses
the untargeted $g_n$, so its error is first order in $\lVert g_n - g_0 \rVert$.

`reduced_outcome_learner=` fits $Q_r$. When it is `None`, the fit uses `outcome_learner=` and then
the default regression Super Learner. A selecting learner is outside conditions (E) and (S) under
the default `cross_fit=True`. Use a fixed-basis learner of the one-dimensional covariate $g$. A
cross-fitted fit refits $Q_r$ once per fold, round and key. With an estimated mechanism, it also
fits the $K(K - 1)/2$ further mechanism models of S5 once per fit.

The support key reads the family of each learner. A selecting reduced regression, or an adaptive
mechanism learner under an estimated mechanism, matches no support row. Such a fit carries the
`experimental` label. The [support label](method-evidence/adaptive-iptw.md#support-label) defines
the families.

### Repeated splits

With `cross_fit=True` and `repeats=R` above 1, each draw $r$ redraws the outer folds and the
leave-two-out slabs, then fits and targets the whole construction of S5. Draw $r$ gives
$\hat\psi_r$ and $\hat\sigma^2_r$. The report is $\tilde\psi = \operatorname{median}_r
\hat\psi_r$ on each estimate's inference scale (log for a ratio), with $\tilde\sigma^2 =
\operatorname{median}_r\{\hat\sigma^2_r + (\hat\psi_r - \tilde\psi)^2\}$. This is the rule of
Chernozhukov et al. (2018), Definition 3.3 and equation (3.14), which `TMLE` and `DRTMLE` use for
`repeats=`. A fit in sample refuses `repeats > 1`, because it has no split to redraw.

For an eligible policy difference, $\hat\sigma^2_r$ includes the variance added in
that split. Keep the displacement on the same scale. Correct only the base median
for leverage and preserve the difference between the complete and base medians.

The interval under H2 follows in three steps.

1. *Each draw.* Under H2, Theorem 1 with S4 and S5 gives $\hat\psi_r - \psi_0 = (P_n - P_0) IC +
   \rho_r$ with $\rho_r = o_P(n^{-1/2})$ for each fixed draw, under the same open $\epsilon$-path
   condition. The curve $IC$ is evaluated at $(g_0, Q_{r,0})$, so it does not depend on the draw.
2. *The median of a fixed number of draws.* The median is monotone and translation-equivariant,
   so $\lvert \operatorname{median}_r(a + \rho_r) - a \rvert \le \max_r \lvert \rho_r \rvert$
   for any real $a$. With $R$ fixed, $\max_r \lvert \rho_r \rvert = o_P(n^{-1/2})$, so
   $\tilde\psi$ has the same expansion and the same curve. A ratio is a smooth transform within
   each draw, and its median is taken on the log scale.
3. *The variance.* $n\hat\sigma^2_r \to \operatorname{Var}(IC)$ for each $r$ under C2, and
   $(\hat\psi_r - \tilde\psi)^2 \le 4 \max_s \rho_s^2 = o_P(n^{-1})$. So $n\tilde\sigma^2$ has
   the single-draw limit, and the Wald interval at $\tilde\sigma$ keeps the single-draw
   asymptotic coverage. In a finite sample the displacement term only adds width.

The argument is complete without a further source. Corollary 3.3 of Chernozhukov et al. (2018)
states the same result under the double machine learning assumptions, without a proof. The
H2 rule is unchanged: only a known complete-data mechanism gives an interval. An estimated
mechanism, a composite key and the natural course keep the status
`estimated_mechanism_plugin`, because each draw carries its own linear term
$P_0[(Q_0 - Q_{r,0})(g^{(r)}_n - g_0)/g_0]$. The median of the draws is then consistent when each
draw is, and `plugin_std_error` applies the same rule to the plug-in spreads as a diagnostic.

A coordinatewise median keeps no identity across estimands: the median `ate` differs from the
median `ey1` minus the median `ey0`. So a repeated fit forms `contrast()` and `ratio()` in every
draw and takes the median rule of the per-draw values, and `covariance()` is the matrix rule over
the draws, as a repeated `TMLE` fit does ([CV-TMLE](cv-tmle.md)). A contrast or ratio requested as
an estimand before the fit is targeted directly in each draw. The simultaneous band is not built
over the median report, so a repeated fit with `simultaneous=True` and more than one estimate is
refused before any learner runs when the fit would report intervals. A fit with an estimated
mechanism builds no band and runs.

The treatment and missingness learners take each draw's seed, so their inner folds and any
random fit vary with the draw. The reduced regression takes the estimator's `random_state`, as
in `DRTMLE`, so that `retarget` and a refit reproduce each draw. `result.repeats` keeps each
draw's points and descriptive spreads on repeated fits. `result.extra["adaptive_iptw"]` describes draw 0, and its `describe()` names the
number of draws. `tests/unit/test_adaptive_iptw_repeats.py` pins each draw against its
single-draw fit at the draw's seed, the median rule with nonzero displacement, the ratio scale,
the refusals and the seeds. The [repeated-splits study](method-evidence/adaptive-iptw-repeats.md)
measures the median at five draws, and a repeated fit that one of its support rows covers carries
the `supported` label.

### Truncation curve

`result.diagnostics.truncation_curve()` reports the estimator at each bound pair of a grid: with
`g_bounds=pair` on the treatment axis, or with `nuisance_bound=lower` on the observation axis
(`mechanism=True`). Each point reuses the cached mechanism fits. For each key it clips the initial
mechanism to the pair, refits $Q_r$ on the clipped index, and reruns the targeting loop with the
bounded score $P_n[w H \{I - \bar g_\epsilon\}] = 0$ until the score rule is met. A cross-fitted
fit clips and tilts its fold slabs at the pair too, and a repeated fit retargets every draw and
reports their median. So every point is the fit at that bound, bit for bit, and the curve costs a
refit of the reduced regressions per bound, per key and per draw. The capability row reports it
as `refit` work.

What a point estimates depends on whether the bound clips $g_0$. With two arms the clip acts on
$g(1 \mid W)$ and sets $g(0 \mid W)$ to its complement, so a pair $(l, u)$ leaves $g_0$ unclipped
when $l \le g_0(1 \mid W) \le u$ almost surely. With three or more arms each arm is clipped to
$[l, u]$ on its own. On the observation axis each factor must lie at or above its floor.

- *A bound that leaves $g_0$ unclipped.* Lemma 2 covers the point under the conditions at that
  bound. Clipping onto an interval that contains $g_0$ is non-expansive, so $\lvert
  \operatorname{clip} g_n - g_0 \rvert \le \lvert g_n - g_0 \rvert$ row by row, and the remark
  after Theorem 1 (p. 6), the paper's only bound, holds with $\delta = \min(l, 1 - u)$ for two
  arms and $\delta = l$ for more. The target of the refit $Q_r$,
  $E_0(Y \mid A = 1, g_0, \operatorname{clip} g_n)$, is no farther from $Q_{r,0}$ in $L_2$ than
  the unclipped one, by the tower property. The learner's own rate on the clipped index is an
  assumption at that bound. The clever covariate $Q_r / \operatorname{clip} g$ is Lipschitz on
  the clipped range. So $R_{1,n}$ and $R_{2,n}$ are $o_P(n^{-1/2})$ when the rate conditions
  hold in their norm-product form at that bound, with the clipped-index rate in place of the
  unclipped one. A product condition stated on the unclipped functions does not transfer.
  $R_{3,n}$ needs cross-fitting or a Donsker class of $g_n$, which the 1-Lipschitz clip
  preserves, and of the reduced learner on the clipped index, which is an assumption at that
  bound. The argument covers a bound that touches $g_0$ on a set of positive mass.
- *A bound that clips $g_0$ on a set of positive mass.* $\bar g^*_n$ does not converge to
  $\bar g_0$ there, and Lemma 2 gives nothing. A Horvitz-Thompson mean divides by the truncated
  mechanism, so the point moves toward the truncated functional
  $E[I T / \operatorname{clip}_b(g_0)]$, and the drift along the curve is then first-order
  truncation bias as well as remainder. That functional is the package's descriptive step. No
  source states what the point converges to, and the package makes no limit claim for it.
- *Across bounds* the curve makes no joint statement, names no preferred bound, and does not
  clear positivity.

A row takes the inference status of the fit at its bound. A known complete-data mechanism keeps
its interval. The grid admits only pairs that move no declared value, so at every admitted pair
the declared $g_0$ lies in $[l, u]$ and H2 holds. Every other fit reports the plug-in spread as a
diagnostic, because the package cannot tell whether a bound clips an estimated $g_0$.

A pair touches the declared mechanism when a declared value equals one of its bounds, lower or
upper. The default grid holds the pairs $(l, 1 - l)$ for $l$ in 0.001, 0.005, 0.01, 0.025, 0.05,
0.1 and 0.2, and the fitted pair joins it, so a design probability such as 0.05, 0.1, 0.2, 0.8,
0.9 or 0.95 touches a grid pair, which the grid keeps when it moves no declared value. There the
targeted tilt can cross the bound and the bounded solver runs. The interval there rests on the
argument above, as a direct fit at that `g_bounds` does. The registered calibration cells
measured only bounds that do not bind, where the bounded solver returns the unconstrained root.

The tests do not establish interval coverage, a preferred bound, positivity clearance, or external
implementation parity under active truncation. The registered rows remain evidence for their
fixed-bound points only. `tests/unit/test_adaptive_iptw_truncation.py` pins each point against a
fresh fit at its pair: known and estimated arms, a composite fit on both axes, the natural course,
regimes, three arms, in sample, cross-fitted, and over three draws. On a law where a bound of 0.2
binds, three mutations each move that point off the fresh fit: ignoring the bound, reusing the
fitted $Q_r$, and reporting the one-step value. At a touching pair of a declared mechanism the
test checks that the bounded solver ran, that the bounded score meets the rule, and that the
standard error equals a longhand of the curve at the clipped targeted mechanism and not at the raw
tilt.

## When an interval is reported

For a known regime with declared probabilities, [the constant-arm check](inference.md#small-sample-scale) uses only the observed positive-weight rows with nonzero regime density in the requested stratum, in both forms.

For attributable risk and fraction, the interval uses the outcome predictions
and treatment probabilities from the fit to check for unseen outcomes.
For a binary fraction, the risk replacement uses the updated regression for the
targeted form and the initial regression for the one-step form. It keeps the
correction to the regression mean fixed. With complete data the natural mean
uses the observed outcome.
See [small-sample inference](inference.md).

A fit reports `std_error`, `ci` and `pvalue` when the whole treatment mechanism of every reported
key is known. This is the H2 rule. A fit with any other key takes the status
`estimated_mechanism_plugin` for every estimate.

### The validity condition

Theorem 1 of WP302 carries a negligibility condition. It defines
$Q_{r,0,n} = E_0(Y \mid A = 1, g_0(W), g_n(W))$ at the foot of p. 5. The second of three displays
at the top of p. 6 assumes $P_0 (Q_{r,0,n} - Q_{r,0}) (g_0 - g_n) / g_0 = o_P(n^{-1/2})$.
WP302 numbers no equations. The
derivation in four steps shows that no convergence rate satisfies the condition.

1. For any fixed $g$, $P_0 D(g) - \psi_0 = P_0[Q_0 (g_0 - g) / g]$.
2. Linearize the targeted score at $g_0$. The $Q_{r,0}$ part of $Q_0$ cancels. The error is then
   $\psi^*_n - \psi_0 = (P_n - P_0) IC - P_0[(Q_0 - Q_{r,0})(g^*_n - g_0) / g_0] + R_n$. The
   remainder $R_n$ has order $\lVert g^*_n - g_0 \rVert^2 + \lVert g^*_n - g_0 \rVert \lVert H_n - H_0 \rVert$.
3. The ratio $(g_0 - g_n) / g_0$ is a function of $(g_0(W), g_n(W))$. So the term of WP302 equals
   exactly $P_0[(Q_0 - Q_{r,0})(g_0 - g_n) / g_0]$. This term is linear in $g_n - g_0$.
4. For $\operatorname{logit} g_n = \operatorname{logit} g_0 + \delta_n h$, the term equals
   $-\delta_n E[(Q_0 - Q_{r,0})(1 - g_0) h] + O(\delta_n^2)$.

A linear term is $o_P(n^{-1/2})$ only if it vanishes. The term vanishes in two cases.

| case | statement | who can guarantee it |
| --- | --- | --- |
| H1 | $Q_0 = Q_{r,0}$. The outcome regression is a function of the true $g_0$ | no fit can check it |
| H2 | $g_n$ is a function of $g_0$. The term is identically 0 when the whole mechanism is known | the design, when the fit declares the mechanism |

A parametric $g$ with design $X$ also satisfies the condition when
$c = E[(Q_0 - Q_{r,0})(1 - g_0) X] = 0$. No fit can check that. A saturated fit on a finite support
is a function of $W$, not of $g_0$, so it is not H2.

When the term does not vanish, the effect depends on the learner.

| mechanism | effect on the Theorem 1 interval | source |
| --- | --- | --- |
| correct parametric $g$ | the curve is $IC - c' I^{-1} S$, the residual after projection on the GLM score. The Theorem 1 standard error is conservative | a planning simulation outside the repository. The study cell `spread/parametric_q_ne_qr` (law VL1, logistic $g$) reports the same ratio |
| a learner whose error breaks the level sets of $g_0$, with error of order $r_n$ | a bias of order $r_n$ at first order | a planning simulation outside the repository. The study cell `bias/ey1__level_set_breaking` (law VL1) measures the bias as a control |

Williamson, Forbes and White (2014), Section 3.3, show that for plain IPTW with a parametric
propensity, a sandwich variance which ignores the estimated propensity is typically conservative. Ertefaie, Hejazi and van der Laan, arXiv:2005.11303v2, p. 2, say that the targeted IPW
estimator "has been shown to suffer from issues of irregularity".
Benkeser, Cai and van der Laan, arXiv:1901.05056v1, Appendix F, condition (v), treat the
mirror-image term of the doubly robust case. They assume smoothness for it explicitly.
[The references](../references.md#adaptive-propensity-iptw-adaptiveiptw) give the locators.

### The status of a fit

The estimator decides the status from the configuration and the names that a call reports. It
reads no fitted quantity. A key has a known mechanism only on complete data that declares the
treatment probabilities. These keys have an estimated mechanism.

| key | reason |
| --- | --- |
| a key with an estimated $g$ | the learner fits $g$ |
| a composite key, with or without a known $g$ | a known $g$ times an estimated response factor is not H2 |
| the natural-course key with `delta=` | $\pi$ is estimated |
| any key of a fit with `treatment_covariates=` | the mechanism fits on a subset of the covariates |

A complete-data `ey_obs` reads no key. A fit that reports `ey_obs` alone keeps `influence_curve`,
also with weights declared estimated. A fit that reports `ey_obs` beside an estimated key loses
its interval, because a fit has one status. A call to `retarget` decides the status from the names
that it reports.

A fit with an estimated mechanism and estimated weights takes
`estimated_mechanism_plugin`, because a withheld status outranks a shown one. A fit with a known
mechanism, complete data and weights declared estimated takes `estimated_weight_plugin`. Its
interval is shown under the `experimental` label. The reduced regression of the weighted law holds
the weights fixed. The shared-follower check uses those same weights and adds no
allowance for estimating them. `few_cluster_plugin` resolves through the shipped precedence rule.

A user who wants the intervals of the known-mechanism keys fits those keys on their own. The
fit passes `treatment_probabilities=` and reports nothing that reads an estimated mechanism.

### What a withheld fit carries

The point estimates stand. Both forms and the untargeted value stay in
`result.extra["adaptive_iptw"]`. `std_error`, `ci` and `pvalue` raise `CapabilityError` with the
reason of the status. `plugin_std_error` and `plugin_interval` return the spread of the Theorem 1
curve. That spread is a diagnostic. It is not valid inference here, for the reasons in the table
above.

The summary prints the column `plug-in SE (diagnostic)`, and the fit builds no simultaneous
band. [Inference status](inference.md#inference-status) lists the status beside its siblings.
The roadmap item [X36](../roadmap.md#x36-projected-variance-for-adaptiveiptw-with-a-declared-parametric-mechanism)
holds the projected variance for a declared parametric mechanism.

### Defects of WP302

| defect | where | correction |
| --- | --- | --- |
| the influence curve prints the term $H_0 (A - g_0)$ with a plus sign | the Theorem 1 display on p. 6 and Section 2.1 on p. 7 | the sign is minus. The proof preamble on p. 26 gives $P_0(D(g_n) - D(g_0)) \approx -(\Psi^r_1(g_n) - \Psi^r_1(g_0))$, and Lemma 2 gives the difference. WP302 p. 7 says the curve is the efficient influence function of $E Y(1)$ for the reduced data $(g_0(W), A, Y)$, and that function has the minus sign. `drtmle` `cov.t` uses `eval_Diptw - eval_Diptw_g`. `tests/unit/test_adaptive_iptw_exact.py::TestW3CurveSign` pins the fitted curve SD at the closed-form minus value (arm 1, 0.7623) and away from the plus value (1.228) |
| the gloss on p. 6 says that the second and third conditions again require $g_n$ to converge at rate $o(n^{-1/4})$ | p. 6, after the displays | false for the second condition. The term is linear in $g_n - g_0$, and no rate makes it small |
| Section 2.1 claims that a correct parametric model in the library makes all the consistency and second-order conditions hold | p. 7 | false when $Q_0 \ne Q_{r,0}$. The residual after projection on the score is not the Theorem 1 curve |
| the proof of Lemma 1 writes $(\bar g_0 - \bar g^*_n)$ | p. 27 | the statement needs $(\bar g^*_n - \bar g_0)$. No formula of the package changes |
| the remainder $R_{1,n}$ of Lemma 2 contains the estimator $\bar Q^r_n$ | p. 28 | the identity needs $\bar Q^r_{0,n} = E_0(Y \mid A = 1, \bar g_0(W), \bar g_n(W))$. No formula of the package changes |

The `drtmle` documentation calls `iptw_os` "not recommended" in the docstring of `R/confint.R`,
lines 179-181. The vignette says only that `iptw_tmle` is expected to behave better in finite
samples, "though further study is needed" (lines 1345-1348).

The journal version of WP302 was not available to this project. This page cites the working paper
only.

## Result surface

A refused call raises `CapabilityError` with a `Refusal` record. The row `capability(operation)`
agrees with the call. `tests/unit/test_adaptive_iptw_surface.py` calls every public method of the
result on thirteen fits, two of them over repeated splits.

| surface | status |
| --- | --- |
| `estimate`, `estimates`, `influence_curves`, `to_frame`, `summary`, `save`, `load`, `inference_status` | supported |
| `covariance` | supported. On a fit with `repeats > 1` it is the matrix median rule over the draws ([Repeated splits](#repeated-splits)) |
| `contrast`, `ratio` | supported. On a fit with `repeats > 1`, each draw builds its own contrast or ratio, and the report is their median |
| `nuisance`, `fluctuations` | supported. The outcome accessors raise a named `CapabilityError`: the fit has no outcome regression |
| `diagnostics.support`, `nuisance_models`, `score_equations` | supported. The outcome row reads "not fitted". The model check carries no [inverse-weight calibration](validation-methods.md#inverse-weight-calibration): the test covers TMLE estimators, so the reading is omitted with an `api_redirection` that names TMLE, and `inverse_weight_calibration()` raises it. `covariate_balance` prints its differences with empty [null bands](validation-methods.md#covariate-balance-and-its-null-bands) and the same text as `band_note` |
| `sensitivity.evalue` | supported on a fit that reports inference, including the risk ratio derived from an ATE or odds ratio on a binary outcome. Refused on a fit with an estimated mechanism |
| `validate` | refused: `api_redirection` to `diagnostics.nuisance_models` |
| `diagnostics.truncation_curve` | supported on the treatment axis, and on the observation axis of a missing-data fit, priced as refitting work. Each point is the fit at that bound, and the curve is descriptive ([Truncation curve](#truncation-curve)) |
| `diagnostics.refute` | supported for every point test. [Refutation operations](validation-methods.md#refutation-operations) gives, under "Adaptive-propensity IPTW refutation", the readings that differ from TMLE |
| `sensitivity.omitted_confounding`, `robustness_value`, `elements`, `benchmark`, `contour` | refused: `api_redirection` to TMLE. The bound needs an outcome regression |
| `sensitivity.simulated_confounding` | supported on the arm axis (arm means, ATE, risk ratio and odds ratio) and on the regime axis (`ey_regime` and `ate_regime`, with each declared density frozen per row), marginal or in a baseline stratum. [The stress surface](validation-methods.md#simulated-common-cause-stress-surface) states the replay. The estimator fits no MSM, so an MSM request is `api_redirection` to TMLE (R3) |
| `sensitivity.missingness`, `tipping_gamma` | refused: `api_redirection` to TMLE |

## Differences from `drtmle`

| id | `drtmle` 1.1.2 | `AdaptiveIPTW` |
| --- | --- | --- |
| D1 | one fluctuation per arm, so $g^*_0 + g^*_1 \ne 1$ | the same at every arm count |
| D2 | `tolg` floors an estimated $g$ and trims the offset. It does not clip a supplied $g$ | `g_bounds` clips both sides at every step. The per-key solver returns the unconstrained root bit for bit when no bound binds |
| D3 | stops at `max abs(P_n D_g) <= tolIC`, with `maxIter = 2` | the shipped relative score rule and `max_iter` |
| D4 | `stats::cov(D) / n`, with denominator $n - 1$ | the shipped `make_estimate` convention. The standard error ratio is $\sqrt{n / (n - 1)}$ |
| D5 | the `glm_Qr` branch keeps rows with `A == a & DeltaY == 1` | $\Delta_A \Delta 1\{A = a\}$. The two agree, because $A$ is missing where $\Delta_A = 0$ |
| D6 | the fluctuation retries without a start, and sets $\epsilon = 0$ if it fails | the shipped solver, which records the stop reason |
| D7 | a constant design gives $Q_r$ as the arm mean | the same. No learner runs |
| D8 | `ci` and `wald_test` report the Theorem 1 interval for an estimated `gn` | no interval unless the mechanism is known |
| D9 | cross-fitted `Qr` of fold $k$ trains on the supplied out-of-fold `gn`, and the targeted step moves each row along its own fold's $Q_r / g$ | fold $k$ trains on leave-two-folds-out designs and moves its whole fold along its own $Q_r / g$. With a known mechanism, or a learner that ignores its training data, the initial fit and the one-step form are equal and the targeted forms differ at order $1/n$. With a learner that reads its training data they are different estimators |

## Refusals

[Scope and refusals](scope-and-refusals.md#adaptiveiptw-refusals) lists each refusal with its
code. Every refusal is raised before any learner fits, except the range rule. A spy learner shows
zero `fit` calls in `tests/unit/test_adaptive_iptw_refusals.py`.

## Validation

The registered [adaptive IPTW study](method-evidence/adaptive-iptw.md) is the validation row of
`AdaptiveIPTW` in the [implementation validation grid](method-evidence/validation-grid.md). Its own
record is Python property evidence, with comparator runs pending. The separate
[pairing study](method-evidence/adaptive-iptw-pairing.md) runs the comparison against `drtmle`
replicate by replicate, and all 82 judged keys pass the agreement check. The gate study publishes
3 red cells, those of a gradient-boosting mechanism, under the `reporting` policy. Each one has an
owner in the [red-cell ledger](method-evidence/red-cells.md).

The [cross-fitted regime study](method-evidence/adaptive-iptw-regime-missing-crossfit.md) is the
validation row of a cross-fitted regime with missing data. It reads the point estimates of the
rule and the stochastic regime with a missing outcome, and of the rule with a missing treatment,
against exact truths, with a targeting-necessity control. It has no comparator, because `drtmle`
has no regime key, and every one of its cells passes.

The [repeated-splits study](method-evidence/adaptive-iptw-repeats.md) is the validation row of a
fit with `repeats > 1`. It reads the twenty known-mechanism calibration cells of law PD at
`repeats=5` and 6,400 replications, three bias cells with an estimated mechanism, and a
level-set-breaking control that must fail. Two diagnostics read the spread of a parametric fit
and the spread of the five-draw report across fold seeds on one sample, which is about half that
of one draw. A sizing stage on fresh frames set the calibration count before the run. It has no
comparator, because `drtmle` has no repeat aggregate, and every one of its cells passes.

A binary regime difference stays `experimental` when the policies share observed
followers. On independent rows with known treatment probabilities, complete
outcomes and weights held fixed, the fit checks the variance of a difference between
distinct policies. A cluster, replicate design, transform, separate reference or
separate refusal precludes this calculation. With no observed policy gap the
interval provides no evidence of equality. Disjoint policies keep their previous
intervals and labels.

Within a stratum or the whole sample, use positive weights $w$ with sum $W$.
A deterministic key predicts $Y$ on its chosen arm. A stochastic key predicts
$p_aY$ on arm $a$, even where the policy probability $p_a$ vanishes. For key
outcome $T$, indicator $I$, mechanism $G$ and regression $R$, its uncentred
curve term is $I(T-R)/G+R$. Subtract the two policies after summing their keys.
Targeting uses the final iterate and the one-step form uses initial values.

For each arm and sign of the probability gap, order the mass $w|p_1-p_0|$
divided by the raw chance and by the excess policy's $G$. Also order by that
policy's initial regression. Adjacent predictions tie within the larger of
$10^{-10}$ and $10^{-9}$ times the larger absolute prediction. The weight order
uses only relative tolerance. From the squared [reach](inference.md#small-sample-scale)
divided by the squared normal critical value, subtract
$\sum_i [w_i I_i(L_{1i}-L_{0i})]^2/W^2$ in the group, with observed loads
$L=(T-R)/G$ and zero for unused keys. Add the positive parts across groups.

If a level has a single outcome among a policy's scored followers, also
check its [full group](inference.md#a-difference-with-a-constant-treatment-level).
Weight each observed row by $w|p_1/G_1-p_0/G_0|$. Equal policy probabilities
can leave a nonzero coefficient because the two targeted mechanisms can differ.
Use the same cuts with no residual credit, even if the probability gap gave
no group there.

Keep the larger of this variance and the sum already assigned
to the level. The affected policy mean keeps its refusal. Recompute the
difference within each split, stratum and replay before combining repeats.

At true indicator chance $g_0$ and conditional key mean $m$, the conditional
remainder is $(g_0-G)(m-R)/G$. Targeting also requires a negligible empirical
score and orthogonality along the fitted path within each score block. Validate
your learner and refits against C1 through C5. Thin samples, binding limits and
unstable paths can still give unreliable intervals.

Otherwise a fit that a support row covers carries the `supported` label. Any other fit carries the
`experimental` label, with the reason that no registered study covers its configuration. The
[support label](method-evidence/adaptive-iptw.md#support-label) of the gate study lists its rows,
and the [support label](method-evidence/adaptive-iptw-regime-missing-crossfit.md#support-label)
of the cross-fitted regime study lists the two rows of the cross-fitted regimes with missing data,
and the [support label](method-evidence/adaptive-iptw-repeats.md#support-label) of the
repeated-splits study lists the five rows of a repeated fit.

| instrument | what it checks | what it cannot see |
| --- | --- | --- |
| `tests/unit/test_adaptive_iptw_exact.py` | on exact finite laws, the shipped value, tilt steps and score equal values computed in the test from the law tables, for the arm keys, the one-step form, the weights, the bound and the constant design. A GLM reduced regression separates the refit from the one-step | the truth at a fitted learner |
| `tests/unit/test_adaptive_iptw_composite.py` | the composite mechanism and its targeting equal the test-side product, in sample with wrong factors and cross-fitted, and the cross-fitted training designs are leave-two-folds-out | the $\epsilon$-path condition of S5 |
| `tests/unit/test_adaptive_iptw_untrainable.py` | a pair of folds that holds every row of an arm, of a $\Delta$ value or of a $\Delta_A$ value is refused with zero learner fits | none |
| `tests/unit/test_adaptive_iptw_foldwise.py` | fold $k$'s reduced regression ignores fold $k$'s treatment and outcome, at round 0 and on a design grid in every round with the $\epsilon$ history replayed, for the arm keys, for the natural-course key with $\Delta$, and for the rule key with $\Delta$ or $\Delta_A$. The shipped loop equals a test-side fold-wise loop, and an adaptive mechanism learner trains on leave-two-out designs. A pooled design fails each check | the $\epsilon$-path condition of S5 |
| `tests/unit/test_adaptive_iptw_regimes.py` | the deterministic, stochastic and natural-course keys, the strata and the clusters equal test-side values. Cross-fitted with a missing outcome and a missing treatment, the rule and the stochastic regime equal a test-side fold-wise loop, and dropping a factor, the response mask or the density weight, regressing $Y$ for $g^*(a \mid W) Y$, or a pooled design moves the value | the $\epsilon$-path condition of S5 |
| `tests/unit/test_adaptive_iptw_repeats.py` | each draw of a repeated fit equals its `repeats=1` fit at the draw's seed, and `retarget` reproduces each draw. The report is the median with the displacement term, on the log scale for a ratio, and a mean or a rule without displacement fails. The status, the band preflight, the joint refusals and the seeds. A `repeats=1` fit equals its record from before `repeats` was admitted, bit for bit | the $\epsilon$-path condition of S5, and coverage |
| `tests/unit/test_adaptive_iptw_status.py` | each status of a construction, the withheld accessors, and the validity identity with a nonzero term | the size of the term at a fitted nuisance |
| `tests/unit/test_adaptive_iptw_refusals.py`, `_api.py`, `_surface.py`, `_support.py` | each refusal text and code, the keyword inventory, every public call, and the support key | coverage |

Each test pins a nonzero witness against a value that the test computes itself, or against a
count. A deleted sign, factor, mask or tilt therefore fails at least one of them.

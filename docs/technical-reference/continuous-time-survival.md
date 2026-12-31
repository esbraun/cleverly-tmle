# Continuous-time survival and competing risks

`ContinuousSurvivalTMLE` in `cleverly.survival` estimates the absolute risk of each cause of a
competing-risks outcome under each arm of a binary baseline treatment, at declared times, with
no time grid. It is the one-step TMLE of Rytgaard and van der Laan (2024). The study route reaches
it through `TimeToEvent(grid="continuous")` with `TMLEMethod`, whose groups carry the hazard and
censoring libraries, the norm, the variance, the bootstrap interval and the memory budget to it.
The restricted horizons are targets, so the study declares them on the estimand,
`RegimeMean(..., restricted_horizons=(tau,))` or `RegimeContrast(..., restricted_horizons=(tau,))`,
which passes them to the estimator's `restricted_horizons=`; the method objects refuse the
keyword. The discrete-time engines are in
[longitudinal TMLE](longitudinal-tmle.md#survival-and-competing-risks). The tutorial
[readmission or death with exact event times](../examples/exact-event-times.ipynb) fits the study
route with two causes and one restricted horizon.

## Estimand and identification

A unit has baseline covariates $L$, a treatment $A \in \{0, 1\}$, a follow-up time $\tilde T$ and
an event code $\Delta \in \{0, 1, \dots, J\}$, with $0$ for censored. For arm $a$, cause $j$ and
time $t$ the target is

$$
\psi_{a,j,t} = E_L\, F_j(t \mid a, L), \qquad
F_j(t \mid a, L) = \int_0^t S(u^- \mid a, L)\, \Lambda_j(du \mid a, L),
$$

where $\Lambda_j$ is the cause-specific cumulative hazard and $S$ the product limit of the summed
hazards. The fit reports every $\psi_{a,j,t}$, the risk differences $\psi_{1,j,t} - \psi_{0,j,t}$
and, when both risks are positive, the risk ratios. With one cause the names read
`risk_regimen[arm @ t=...]`, and with several `cif_regimen[arm, cause @ t=...]`.

$\psi_{a,j,t}$ is the counterfactual risk under four conditions: consistency, no unmeasured
confounder of $A$ given $L$, censoring independent of the event times given $(A, L)$, and
positivity, $\pi(a \mid L)\, S_c(t^- \mid a, L) > 0$, with $\pi$ the treatment probability and
$S_c$ the censoring survival. No data check verifies the first three.

## Selecting an estimate by time

For a fit with `horizons=(1209600, 1209601)` in seconds, select the later time numerically.
Each row's `parameter` is the key of its stored risk or risk difference, even when
`scale="survival"` transforms the values in the frame.

```python
later = result.curve(times=[1209601])
estimates = [result[key] for key in later["parameter"]]
```

Each time in a key preserves the exact floating-point value, including a restricted horizon.
For example, the keys end in `@ t=1209600]` and `@ t=1209601]`. Choose arm and cause labels
that give unique keys. The preview and fit raise `DataError` before fitting any model
if two risks, comparisons or restricted means would share a name,
as when the arm and cause pairs `("a, b", "c")` and `("a", "b, c")` both read `a, b, c`.

For `overlap(result, censoring=True, horizon=1209601)`, the time must match a declared risk
time exactly. Omitting `horizon` selects the last time. In `calibration(result, horizon=1)`,
the argument is the zero-based index of the second time.

## Initial fits

Each cause hazard and the censoring hazard is chosen from a library of Cox models by
cross-validated partial likelihood, inside the training folds, and refitted with the Breslow
baseline. The default library holds three unstratified models: on the treatment alone, on main
terms, and on main terms with their treatment interactions. The treatment model is chosen between
a main-terms logistic model and L1 logistic models by cross-validated log loss. With
`cross_fit=True`, the default, every nuisance is fitted out of fold on ten folds stratified by
event code. A user treatment learner needs cross-fitting: in sample the interval assumes a
finite-dimensional model.

Every hazard is fitted on the window the targets read, up to the last target time or restricted
horizon $\tau$. A row followed past $\tau$ enters each fit as at risk to $\tau$ with no event there,
and a censoring at exactly $\tau$ is not counted as one, because the clever covariate reads only
$S_c(u^- \mid a, L)$ for $u \le \tau$. Follow-up past $\tau$ would otherwise weigh on the fit
inside the window, and a common end of follow-up after $\tau$ enters the censoring fit as a mass
of censorings that pulls a Cox coefficient toward zero
(`tests/unit/test_continuous_survival.py::test_the_censoring_fit_stops_short_of_the_last_target_time`).
An event and a censoring at one time are ordered event first, so the censoring hazard leaves the
event out of its risk set. The weight $1 / \{\pi(a \mid L)\, S_c(u^- \mid a, L)\}$ is bounded by
raising its denominator to `g_bounds`, by default $5 / (\sqrt n \log n)$. Two checks read the
initial fits and raise a `DataError`, which a study records as a failed fit: an infinite cause
hazard jump, and an initial survival below $10^{-250}$ before the grid's end, the last target
time or restricted horizon, where double precision no longer holds the clever covariate.

### Hazard learners

`cleverly.survival` exports the hazard learners a library holds. `CoxHazard(terms, penalty)` fits
the treatment alone (`"treatment"`), main terms (`"main"`, the default) or main terms with their
treatment interactions (`"interaction"`), with an optional ridge `penalty` on the standardized
coefficients; `CoxHazard("treatment")` at a zero coefficient is the Nelson-Aalen estimator.
`StratifiedNelsonAalen(by)` is the Nelson-Aalen cumulative hazard within each cell of discrete
columns. `select_hazard` chooses a member by the cross-validated partial likelihood of Verweij and
van Houwelingen (1993) and refits it, returning a `HazardSelection` with the losses and the choice.
A library of more than one member holds `CoxHazard` models only, because the partial likelihoods
compare only over the same risk sets; a one-member library may hold a `StratifiedNelsonAalen`.

Each member is fitted on an unfitted copy of itself, rebuilt by the scikit-learn convention: its
class is called with each `__init__` argument read from the attribute of the same name. So a
subclass of either learner is fitted as that subclass, with its overrides and with any state its
`__init__` derives. A subclass whose `__init__` takes `*args` or `**kwargs`, or does not store an
argument under its own name, is refused with a `TypeError` (`tests/unit/test_cox_clone.py`).

`CoxHazard` sets `converged_` when the largest score entry on the standardized scale falls below
$10^{-10}$ or the Newton step falls below rounding. Near the maximum a small Newton step whose
predicted gain is below $10^{-13} |\ell|$, about ten times the likelihood's rounding, is taken
whole rather than halved, since the likelihood cannot check it; halving there crawled to the
iteration cap at about a thousand events with a spurious `ConvergenceWarning`. After the 100-step
cap it also accepts a score below $10^{-10}$ per event, because the summed score's rounding
floor grows with the events (about $10^{-8}$ at 5,000).

On separated data, such as a cause with no events in one arm or a covariate that orders the event
times, the partial likelihood rises toward a limit it never reaches. `CoxHazard` then stops along
its Newton path where the Breslow sums still hold full precision. When the infinite-coefficient
test of R's `survival::coxph` detects the case, a heuristic that a small separated sample can pass,
the fit sets `monotone_likelihood_` and emits a `ConvergenceWarning` that names the coefficients
that may be infinite. That fit is not a maximum-likelihood estimate: the hazards the separating
direction sends toward zero or infinity are effectively at their limit. A positive `penalty` gives
the likelihood a finite maximum, and a `StratifiedNelsonAalen` on a separating discrete column fits
the limit exactly. Neither the warning nor `monotone_likelihood_` is an input of the support label,
though the event shares, the influence curve's sparsity and the jump bound it does read come from
the fit. A member with a non-finite cross-validated loss cannot be selected.
`tests/unit/test_continuous_survival.py` checks the stopping point and the warning
(`test_a_separated_fit_stops_inside_the_resolved_range_and_says_why`), the finite penalized maximum
and a regular fit with no warning.

### The jump bound

Where the cause jumps of a unit at one arm and time sum to $s \ge 1$, the cells the engine
used to refuse, it multiplies each by $(1 - \delta) / s$, with $\delta = 10^{-8}$
(`cleverly.survival._chunked.JUMP_BOUND`). The cell then sums to $1 - \delta$, each cause keeps
its share $d\Lambda_j / s$, and the product-limit survival falls to $\delta$ there rather than
to zero or below. A cell below one, however close, is not touched, so every fit that ran before
the bound computes the same arrays. At $s = 1$ the survival factor steps from 0 to $\delta$,
below the walk's floor, which moves $\psi$ by at most $\delta / n$ per pair. The bound acts in every fit, the original and each bootstrap refit, in the one place every
reader of the initial hazards takes them from, so the checks and the walk read the same jumps.

A Cox jump is $s_i\, d / \sum_{R} s$, unit $i$'s risk score times the tied events over the risk
set's summed scores. With one event at a time it stays below one for a unit at risk at its
received arm, so on data with distinct times the bound acts only on extrapolated cells: a unit
read at its counterfactual arm, with covariates outside that arm's range, whose score exceeds the
risk set's sum, or a time after the unit left follow-up. Tied events, as in a bootstrap resample,
multiply the atom and can reach a unit at risk. In refitted cases from the switched-variance study
and the bootstrap pilot, the offending unit had one of the sample's most extreme covariate values
and was read at the arm that does not cover it, at times with 140 to 350 units at risk. The
bound is therefore mainly a positivity signal
(`tests/canonical/continuous_survival_bootstrap/pilot-diagnosis.md`).

The bound changes the initial estimator only on an event whose probability tends to zero at a
fixed law: with finite coefficients the Breslow atom is $O_p(1/n)$, and the largest risk score and
tie count grow slowly enough that the bound is inactive with probability tending to one. The
estimand, the initial fit's consistency, the score equation the walk solves and the efficient
influence curve are unchanged. At a bounded counterfactual cell the factual score is untouched,
and only the plug-in $F_j(t \mid a, L_i)$ moves, by at most $k / n$ for $k$ copies. The kink sits
where the true law never is, so the bootstrap delta method's differentiability is not affected;
a bound applied to the refits alone would bootstrap a different estimator.

A NaN jump is walked as before, and an infinite one has no share to keep, so it is refused. A
pair whose jumps reach the bound at $k$ grid times has survival near $\delta^k$, which underflows
double precision after about 40 such times. [Survivals that underflow](#survivals-that-underflow)
says how the engine computes such a pair. Of the ten fits the registered studies had lost to the
old combined-jump refusal, seven fit under the bound. The other three, with one pair bounded at
27 to 1,141 times, then raised the survival-underflow refusal of that time, and so did the
refuter-calibration study's lost size trial
(`tests/canonical/continuous_survival_bootstrap/pilot-diagnosis.md`).

A bounded pair's survival at the grid's end is $\delta$ or less, below the walk's floor of
$10^{-8}$. Each bounded pair therefore takes its own floor, the lower of the others' floor and its
own initial survival, and the other pairs' floor is read over the other pairs only, so the bound
lowers no other pair's floor (`run_walk(own_floor=...)`). A bounded pair still enters the score,
the direction and the step search, so it does move the other pairs' path. A fit where the bound acted emits one
`PositivityWarning` that names the arm, the causes and the number of pairs, and every estimate
reads experimental with a reason that names the extrapolation, because no registered study gates
such a fit. `result.record.jump_bound_share` is the share of (unit, arm) pairs with a bounded
cell, and `jump_bound_at_risk_share` the share with one at the received arm while at risk. A
bootstrap refit warns of nothing; `result.bootstrap_jump_bounded` counts the refits where the
bound acted, and every bootstrap interval's reason names that count when it is nonzero. The
witnesses are in `tests/unit/test_continuous_survival_jump_bound.py` and
`tests/unit/test_continuous_survival_blocks.py`.

### Survivals that underflow

An extrapolating hazard fit can take a unit's product-limit survival below $10^{-308}$ at its
counterfactual arm, or at its received arm after it left follow-up, where double precision
holds zero. A Cox fit that reads a unit outside its counterfactual arm's covariate range does
this through the jump bound's factors of $\delta$, though $e^{-\Lambda}$ stays far above the
range. The survival values then read zero, which is the right value to double precision. The
quotients of the walk would read $0/0$: the clever covariate's conditional risk
$H_j(u_k) = \sum_{s > k} W(u_s)\, S(u_{s-1})\, d\Lambda_j(u_s) / S(u_k)$ and the residual
ratio $\sum_l w\, (dN_l - Y d\Lambda_l) / S$.

A pair whose survival at the grid's end is below $10^{-250}$
(`cleverly.survival._targeting.SURVIVAL_UNDERFLOW`) is *deep*. On a deep pair the engine computes
the conditional risk by the backward recurrence

$$
H_j(u_k) = W(u_{k+1})\, d\Lambda_j(u_{k+1}) + \{1 - d\Lambda(u_{k+1})\}\, H_j(u_{k+1}),
\qquad H_j(u_M) = 0,
$$

with $d\Lambda$ the all-cause jump. It is the same sum, because
$S(u_{s-1}) / S(u_k) = \{1 - d\Lambda(u_{k+1})\}\, S(u_{s-1}) / S(u_{k+1})$, and it holds no
survival. The factors are the survival's own, so the recurrence and the product limit describe
one curve. The residual ratio divides only its nonzero entries there: the other arm's unit, and a
time after the unit left, give zero. Every other pair keeps the expressions above bit for bit, so
a fit with no deep pair computes what it computed before. This is a change of numerical
representation; the estimand, the score and the walk are unchanged.

A deep pair takes its own walk floor on the log scale, $\sum_m \log\{1 - d\Lambda(u_m)\}$ at the
grid's end, so it lowers no other pair's floor. `result.record.survival_underflow_share` is the
share of (unit, arm) pairs that are deep; it is a reading, and no label depends on it.

The score still divides a nonzero residual by the survival at the arm a unit received while the unit
is followed, up to its own observed time. When that survival is below $10^{-250}$ the quotient
cannot be held, and the fit raises a `DataError` that gives the number of such units. A step that
would take such a survival, on a pair deep at its received arm, below the lower of $10^{-8}$ and its
initial value holds the pair for that step. A fit that returns a non-finite initial influence curve
with no NaN jump raises a `DataError` too, rather than walking NaN.

Before this, the engine refused any fit with a deep pair, at either arm, though a counterfactual
deep pair divides no nonzero residual. The witnesses, which compare each quotient with arithmetic
in an unbounded exponent range, are in `tests/unit/test_continuous_survival_underflow.py`. Under
the narrowed refusal every fit the registered studies had recorded as lost to it fits, the two
withheld bootstrap fits included. A bootstrap fit the records kept could also have lost up to 1%
of its refits to the old refusal, which its committed rows do not show. The screen of every
bootstrap fit (`tests/studies/continuous_survival_bootstrap_screen.py`) ran each refit's initial
pass, where that refusal was raised, and found 120 such refits in 52 fits: the two withheld fits
and 50 kept ones, each of which lost 1 to 5 refits.

A targeted rerun (`tests/studies/continuous_survival_underflow_rerun.py`) put the recorded
failures' rows in the six records and refits all 52 bootstrap fits with every refit, so the
records' accounting covers every fit the change moved. No refit of the 52 failed, and no verdict
moved. Bootstrap records fit before the held-pair retry fix (#996) may contain rare stalled refits.
Slice checks found none in about 2,500 refits per bootstrap study, and the inherited fits are not
claimed to match the current code exactly.

## The one-step walk

The efficient influence curve of $\psi_{a,j,t}$ (Rytgaard and van der Laan 2024, Section 3.1) is

$$
D_{a,j,t} = \frac{1\{A = a\}}{\pi(a \mid L)} \sum_{l=1}^J \int_0^t
\frac{c_{l}(u)}{S_c(u^- \mid a, L)} \bigl\{N_l(du) - Y(u)\, \Lambda_l(du \mid a, L)\bigr\}
+ F_j(t \mid a, L) - \psi_{a,j,t},
\qquad
c_l(u) = 1\{l = j\} - \frac{F_j(t \mid a, L) - F_j(u \mid a, L)}{S(u \mid a, L)},
$$

with $N_l$ the counting process of cause $l$ and $Y$ the at-risk indicator. The quotient in $c_l$
is the conditional risk of a cause-$j$ event in $(u, t]$ given survival past $u$,
$\sum_{u < s \le t} S(s^- \mid a, L)\, \Lambda_j(ds \mid a, L) / S(u \mid a, L)$. The engine
computes it in that form: it sums the incidence increments after $u$, each no larger than
$S(u)$, and divides by $S(u)$, except on a pair whose survival underflows
([Survivals that underflow](#survivals-that-underflow)). The difference of two incidences near one loses every digit where
an extrapolating hazard fit takes the survival to $10^{-20}$; the sum keeps them, which
`test_the_conditional_risk_holds_every_digit_where_the_survival_is_tiny` in
`tests/unit/test_continuous_survival.py` checks against exact rational arithmetic.

The walk moves every cause hazard of both arms, for every unit, along the multinomial logistic
path

$$
\Lambda_l^{\varepsilon}(du) = \frac{\Lambda_l(du)\, e^{\varepsilon x_l(u)}}
{1 - \sum_k \Lambda_k(du) + \sum_k \Lambda_k(du)\, e^{\varepsilon x_k(u)}}, \qquad
x_l = \sum_p v_p\, \frac{c_{l,p}}{\pi\, S_c},
$$

on the observed jump times. The direction $v = \Sigma^{-1} P_n D / \lVert P_n D \rVert_{\Sigma}$
uses the covariance $\Sigma$ of the influence curves, held at the initial fit as Remark 2 holds
the metric. In
continuous time this is the source's exponential tilt; on observed jumps it keeps each cell's
summed jump below one, so the incidences and the survival add to one at every step. A step is
accepted when it lowers $\lVert P_n D \rVert_\Sigma$, and halved otherwise. The walk stops when
$\max_p |P_n D_p| / \hat\sigma_p \le 1 / (\sqrt n \log n)$ (Section 4.3), or at `max_iter`
accepted steps, at `2 * max_iter` rejected ones, or at a step below $10^{-8}$, with a
`ConvergenceWarning`.

Two departures from `concrete` 1.0.5 are deliberate. Each arm's hazard is tilted for every unit,
as the source's submodel tilts the hazard function; `concrete` tilts only the units whose received
arm is the target's arm, which a mutation test shows is not doubly robust, and which the
[`concrete` comparator phase](method-evidence/continuous-time-survival.md#the-concrete-comparator-phase)
confirms against `concrete` itself. And a step that would
take some unit's survival at the grid's end below $10^{-8}$, or below the initial fit's smallest
survival there when that is lower, holds that (unit, arm) pair
still for that step and tries the step again; the pair moves on the next step. The record's
`frozen_share` counts the pairs ever held.

### Run time

Each pass of the walk visits every unit at every time of the walk's grid for each cause, so a
pass costs about $n G J$, with $G$ the kept times up to the last target time. With the default
Cox library $G$ is about the number of observed event times before the last target.
At fixed $J$, a pass costs about $n^2$ when $G$ grows proportionally to $n$ and about
$n$ when ties keep $G$ fixed. The number of passes can vary. On one core, with ten covariates and the default
library, it took about $1.3 \times 10^{-6}$ s per unit, kept time and cause (0.98 to
$1.78 \times 10^{-6}$ over 2,000 to 12,000 units with one or two causes): 21 s of a 30 s fit at
4,000 units with two causes and 137 s of a 179 s fit at 12,000. `n_jobs=2` and `n_jobs=4` ran the
8,000-unit walk in 70.0 s and 69.5 s against 73.0 s on one thread, so more threads do not shorten
one walk. The cells above had three target times; more targets or more accepted steps raise the rate.
At 100,000 units with 100 covariates and two causes (37,913 kept times) each pass took 35 to 46
minutes on one core, and the walk had not finished after three hours.

`planned_fits()` and the fit itself price the walk before any learner runs
(`cleverly.survival._walk_cost.point_walk_seconds`), from the event-support grid up to the full
grid of distinct times, which a hazard learner that jumps at every time walks, with a typical
band of $0.7$ to $1.5$ times the rate rather than a bound. The fit's walk runs in turn; the
bootstrap replicates' walks are priced on the fit's grid and share `min(n_jobs, n_bootstrap)`
workers. When the best-case wall time passes an hour the fit emits a `CostWarning` that names the
units, the grid and the cheaper routes: a binned-time fit (`TimeToEvent(grid=...)`), whose cost
is about linear in $n$ at a fixed grid but whose target is the risk on that grid, or fewer or
earlier target times. A price past the largest calibrated cell ($1.075 \times 10^8$
unit-time-cause cells) says it is extrapolated. `tests/unit/test_continuous_survival_cost.py`
checks that the priced grid is the walked grid and that the warning comes before any learner.

## Inference

The switched-variance and both bootstrap studies were rerun on the window fit of
[Initial fits](#initial-fits), and the figures this section quotes from them are current.

Each interval is a Wald interval. A risk is a mean bounded by 0 and 1, so its interval is formed
on the logit scale and mapped back, as for every unclustered bounded mean ([small-sample
scale](inference.md#small-sample-scale)). A risk difference uses the difference of the two curves
on its own scale, and a risk ratio is built on the log scale. Each reads the normal reference; a
Student $t$ at the curve's degrees of freedom was measured and did not ship ([a Student $t$
reference](#a-student-t-reference-measured-not-shipped)). The study's committed rows were
written under the identity interval of a risk. On the same estimates and standard errors the logit
interval moves no group's coverage by more than 0.008 and changes no verdict
(`tests/canonical/interval-audit-screen.csv`).

### The switched variance

The default, `variance="switched"`, reports the influence-curve variance $\hat\sigma^2_{IC}$
unless the curve is sparse, and then the larger of it and the predictable variation
$\hat\sigma^2_{pv}$ of the curve's martingale part:

$$
\hat\sigma^2 =
\begin{cases}
  \max(\hat\sigma^2_{IC},\, g^\top \hat\Sigma_{pv}\, g) & \text{if } r > 0.125,\\
  \hat\sigma^2_{IC} & \text{otherwise,}
\end{cases}
$$

where $r = \sqrt{(\hat\kappa - 1)/n}$ is the relative standard deviation of the estimate's own
influence-curve variance (`variance_rel_sd` of `cleverly.inference.sparse.influence_row`) and $g$
is the estimate's gradient over the targeted levels. The influence-curve variance squares the
realized martingale increments $\int c(u)\,dM(u)$. The predictable variation integrates their
conditional variance under the fitted law instead:

$$
\hat\Sigma_{pv} = \widehat{\mathrm{Cov}}_n(\hat F) + P_n \sum_a \sum_{u_m}
  S(u_m^-)\, \pi_a S_c(u_m^-)\, w_a(u_m)^2\, V_a(u_m),
\qquad
V_{pq} = \sum_l c_{lp} c_{lq}\, d\Lambda_l - \Big(\sum_l c_{lp}\, d\Lambda_l\Big)\Big(\sum_l c_{lq}\, d\Lambda_l\Big),
$$

with $c_{lp}$ the clever covariate of target $p$ for cause $l$, $w_a = 1/\max(\pi_a S_c, \text{floor})$
and $V$ the covariance of one multinomial jump of the causes. The martingale block is zero
across arms. `predictable_covariance` in `cleverly.survival._targeting` computes the whole matrix
in one pass, and the result stores it as `result.predictable` on the scale of the influence-curve
variance (divided by $n - 1$). At the true nuisances $\hat\Sigma_{pv}$ and the influence curve's
covariance have the same expectation; `tests/unit/test_continuous_survival_variance.py` checks
the identity on an exact law to $10^{-10}$, with a mutation control for the multinomial square,
the left limit $S(u^-)$, one arm's martingale block, the floored weight and the off-diagonal
entries. A fit with $\tau = 1.5$ and a binding positivity floor checks that each stored variance
reads the walk's matrix in time units, over $n - 1$, with the floored weight.

Three properties follow. The switched variance is never below the influence-curve variance, so
its interval at the same centre contains the influence-curve interval and keeps its double
robustness. Because $r$ falls like $1/\sqrt n$, it equals the influence-curve variance with
probability tending to one. The threshold 0.125, close to a Kish count of 64, was chosen after
the X39 truth pilots were read (`cleverly.inference.sparse`); here it selects an estimator, and it
was not tuned on these laws. `variance="influence_curve"` reports the influence-curve variance
alone. Each estimate keeps both variances in `estimate.switched` and names the one it reports in
`estimate.variance_source`.

Use `ContinuousSurvivalResult.contrast`, `ContinuousSurvivalResult.ratio`,
`ContinuousSurvivalResult.rmtl` or `ContinuousSurvivalResult.rmst`. Each method uses the stored
matrix and applies the switch to the derived estimate's own influence curve.
The lower-level helpers `cleverly.inference.results.smooth_contrast` and
`cleverly.inference.results.ratio_contrast` refuse switched estimates because they lack that
matrix. The refusal names `ContinuousSurvivalResult.contrast` and
`variance="influence_curve"`. The sup-t band takes its critical value from the curves
standardized by their influence-curve standard errors and its half-widths from the reported ones.

### Why the early-time interval under-covered

In the registered study's record written under the influence-curve variance, at the first
quartile ($t = 0.46$, n = 1,000, 7,586 fits), the estimates had the efficient spread, but treated
cause 2, with about 16 expected events, covered 0.881 with a mean standard error 8% below its
spread. Two mechanisms are at work. In a
sparse cell a few squared increments carry the influence-curve variance: its standard error varied
by 30% between draws and moved with the estimate, so the misses were one-sided. A smaller excess
spread appears at control cause 1, whose weights are heaviest.

The predictable variation repairs
the first: it varies less between draws and does not hinge on whether the few events occurred. Its
level is biased low by the fitted hazards in sparse cells (11% for treated cause 2 at the median in
1,040 exploratory fits), and for that reason the switched variance raises the influence-curve
variance and never replaces it with a smaller one. On exploratory fits its gain over the influence
curve came mostly from a wider interval in the rows where the curve is sparse, not from per-draw
information at matched width. The study
[continuous-time survival switched variance](method-evidence/continuous-survival-variance.md)
decided on five fresh laws that the switched variance stays the default; the floors it set are
stated under [evidence](#evidence). The registered study's record regenerated under the switched
default reads, at the first quartile, an SE ratio of 0.997 and coverage 0.933 for treated cause 2,
and SE ratios 0.990 to 1.036 and coverage 0.933 to 0.960 over the six targets (`early-time.csv`).
The first quartile still reads experimental, because 9 of the 30 first-quartile rows of the
switched-variance study fail its calibration rule.

With `simultaneous=True` the fit adds a sup-t band over every risk and risk difference. The record
reports the selected models, the steps, whether the stopping rule held, each target's final
standardized score, the plug-in before any step (`initial_estimates`), and four shares: the
weights raised to the positivity floor (`bounded_share`), the pairs below it at the last time
(`last_time_floor_share`), the pairs held by the walk (`frozen_share`), and the random times at
which the score equation also holds (`off_grid_share`).

The record also stores the factors of the positivity condition, for overlap plots and the
support diagnostic below. `p1` holds each row's $\hat\pi(1 \mid L_i)$, the probability of the
treated arm, with shape `(n,)`. `retention_before` holds $\hat S_c(t_k^- \mid a, L_i)$, the
probability of remaining uncensored just before each target time had the row received arm $a$,
with shape `(2, n, n_target_times)` and the arms in the order of `arms`. Both are predicted out of
fold when the fit is cross-fitted, in sample otherwise, and stored as fitted, before any bound.
The weights bound the product $\hat\pi(a \mid L) \hat S_c(u^- \mid a, L)$ for both arms and
never $\hat\pi$ alone, and `weight_floor` records that bound as resolved. `arm` holds each row's
received arm, `0` for the reference arm and `1` for the treated arm. No estimate reads these
arrays.

### A Student t reference (measured, not shipped)

The study [continuous-time survival early interval](method-evidence/continuous-survival-early-interval.md)
measured whether every risk and risk difference should take its critical value from a Student
$t$ with

$$
\nu = \max\!\left(\frac{2\,(\sum_i u_i^2)^2}{\sum_i (u_i^2 - \overline{u^2})^2},\; 5\right)
$$

degrees of freedom, where $u_i$ are the centred non-zero terms of the estimate's own influence
curve (`satterthwaite_df`). The candidate keeps the interval's scale and its standard error and
widens most where few rows carry the curve, mostly the treated arm's rarer cause at the first
quartile. It is an empirical widening indexed by sparsity, not derived from the law of the
studentized estimate.

On 6,000 fits in each of four gated cells, the declared ship rule failed, so the default interval
keeps the normal reference (`ship-rule.csv`). Over the 24 first-quartile risks and differences,
the shipped interval's mean $\lvert \hat c - 0.95\rvert$ was 0.0102 (coverage 0.929 to 0.965)
and the $t$'s 0.0089 (0.942 to 0.975). The rule's debiased mean squared deviation of coverage from
0.95 read no gain over the shipped interval (shipped minus $t$, $-6.1 \times 10^{-6}$, 99% interval
$-5.2 \times 10^{-5}$ to $4.0 \times 10^{-5}$, declared gain $1.3 \times 10^{-4}$). The $t$ did
beat a constant widening of the same average size and a within-cell permutation of its df, so the
df carries information about where an interval runs short, but not enough to improve on the
switched default at the first quartile. Its later rows and the ratios and restricted means caused
no harm, and both controls fired.

`cleverly.survival.result.CURVE_T_RISKS` and `CURVE_T_FUNCTIONALS` hold the two verdicts (both
false), and `tests/unit/test_continuous_survival_early_interval_design.py` ties them to the
committed record. With a flag on, the estimate carries `curve_t_reference`, `effective_df` and a
df column in `summary()`; `tests/unit/test_continuous_survival_early_interval.py` checks that
candidate against the formula by hand, so a later study can read it again.

### The full-refit bootstrap

`n_bootstrap=B` on `ContinuousSurvivalTMLE` (at least 2), or on the study route, refits the whole
estimator on $B$ resamples of the units: initial fits, library selection, the walk and the
variance. Only the studentized band below reads a replicate's standard error, so without the band
a replicate computes the influence-curve variance instead of the switched one; the switched
variance never enters the walk, so every replicate estimate is the same to the bit, and a
replicate costs about 0.8 of a switched one in sample and 0.93 cross-fitted
(`ContinuousSurvivalTMLE._replica`). Replicate $b$ draws the row index that `cleverly.inference.bootstrap.run_index_bootstrap`
draws for the fit's `random_state` and refits at the seed spawned beside it. Every fold is drawn
on the resample's distinct units and then copied to their rows (`replicate_plan` in
`cleverly.survival.engine`): a unit drawn several times has all its copies in one cross-fitting
fold and in one learner-selection fold, so no copy predicts or validates another. The outer folds
are stratified on the event, as the fit's own are. A replicate keeps the fit's causes, so a
resample that loses every event of a cause fails rather than reporting fewer risks.

Each estimate then carries `estimate.bootstrap`, a percentile interval by default or, with
`bootstrap_interval="bca"`, the BCa interval with its acceleration from the estimate's influence
curve, both through `cleverly.inference.BootstrapResult.interval`. The percentile interval is
read on the estimate's own scale; percentiles respect a monotone map, so it equals the interval
read on the range-logit scale up to the quantiles' interpolation. With `simultaneous=True` the fit
adds the studentized bootstrap band over every risk and risk difference
(`result.bootstrap_band`, from `cleverly.inference.bootstrap.bootstrap_band` on each replicate's
estimates and standard errors). The band is $\hat\psi \pm c^* \widehat{\mathrm{SE}}$ on the
identity scale, where $c^*$ is the $1-\alpha$ quantile over replicates of the largest deviation
from $\hat\psi$, each replicate studentized by its own standard error. A replicate with a standard
error of 0 for any risk or difference counts as an infinite deviation, and the fit warns and holds
no band when $c^*$ falls on one ([bootstrap](inference.md#bootstrap)). The band is not formed on the
logit scale, so a small risk's band can cross 0, and it ignores `band_scale`, which shapes only the
multiplier band. The Wald intervals above are unchanged, and `to_frame()` and `to_dict()` add the
bootstrap's.

A replicate whose refit raises a `CleverlyError` (the engine's refusals on the drawn data, such
as a lost cause, an infinite jump, an underflow or a memory refusal), `numpy.linalg.LinAlgError` or
`FloatingPointError` is counted with its reason and never redrawn. Any other exception propagates,
including one a learner raises, because counting a defect as a failed refit would hide it below
the failure share. When more than 1% of the
$B$ refits fail (`BOOTSTRAP_FAILURE_SHARE`), the fit warns with `ConvergenceWarning`, names each
reason with its count, withholds every bootstrap interval and the band, and keeps the Wald
intervals; `result.bootstrap_status` reads `"bootstrap_unstable"` and `result.bootstrap_failures`
lists the reasons. Using only successful refits would condition on which resamples fit.
Even when enough refits remain to compute limits, `result.bootstrap.interval(name)` marks
the interval as diagnostic and withheld.

At or below 1%, every bootstrap interval and the band read the refits that fit, with no warning;
`result.bootstrap.n_failed` and `result.bootstrap_failures` say how many did not and why. The
summary's bootstrap note gives the same counts, and `to_dict()` records `n_requested`, `n_failed`
and `n_kept`, also when every refit failed.

No bootstrap interval of this engine reads `supported`
(`cleverly.survival.result.continuous_bootstrap_support`):

| fit | label | reason |
| --- | --- | --- |
| in sample (`cross_fit=False`) | experimental | the bootstrap delta method for a Hadamard-differentiable map (van der Vaart and Wellner 1996, Theorems 3.9.11 and 3.9.13, relayed through Beutner and Zähle) would cover it, and its conditions are not yet read first-hand |
| cross-fitted, the default | experimental | no theorem covers a bootstrap of a cross-fitted fit with a selected library. Cai and van der Laan (2020) warn that a cross-validation selector rerun on each resample makes the nonparametric bootstrap generally inconsistent and can make its intervals too narrow |
| the studentized band | experimental | the reason of its fit, and no study measures the band |

Two studies measure the two fits on the registered law at n = 1,000 with $B = 500$. The
registered study [continuous-time survival full-refit
bootstrap](method-evidence/continuous-survival-bootstrap.md)
(`tests/studies/continuous_survival_bootstrap.py`) gates the in-sample fit's percentile interval
on the 12 risks and risk differences at the median and upper quartile, at 3,200 fits, by the
primary rule: the lower 99% limit of coverage at least 0.90, the 99% interval of the SE ratio
inside (0.80, 1.20), and bias within 0.2 empirical SDs. All 12 rows pass on 3,199 fits, with
coverage 0.940 to 0.951 and SE ratio 0.973 to 1.004.

The study reports, with no verdict that stops the run, the calibration rule on the bootstrap standard error (SE-ratio interval inside (0.93, 1.07),
coverage interval inside (0.92, 0.98)) with a control that shrinks the standard error by 0.85.
Every percentile and BCa row meets that rule, and the control falls below its band on every row.
The pilot had predicted 1.2 to 3.1 rows outside the coverage band, from the in-sample fit's own
Wald coverage of 0.937 to 0.951
(`tests/canonical/continuous_survival_bootstrap/pilot-diagnosis.md`). On the same fits the mean
bootstrap SE is 0.978 to 1.027 times the mean Wald SE, and the percentile interval covers within
-0.0025 to +0.0069 of the Wald interval. One fit is lost to the
1% failure rule, inside the declared bound of 32. The study also reports the six first-quartile targets, as the registered
`continuous-survival` study does.

The registered record [continuous-time survival full-refit bootstrap,
cross-fitted](method-evidence/continuous-survival-bootstrap-cross-fitted.md)
(`tests/studies/continuous_survival_bootstrap_cross_fitted.py`) reports the default cross-fitted
fit on all 18 targets, the first quartile included, at 1,000 fits and gates nothing. On 999 fits
the percentile interval covers 0.930 to 0.960 with SE ratio 0.965 to 1.050, and every row meets
the primary rule as a reading. The SE half of the calibration rule is not powered at 1,000 fits,
and both the percentile and Wald intervals mildly undercover the risks of cause 2. One fit is
lost to the 1% failure rule, inside the published bound of 10. Neither study sets a label alone:
the in-sample label waits on the reading of the theorem's conditions, and the cross-fitted label
on a theorem.
`tests/unit/test_continuous_survival_bootstrap.py` checks the shared folds of a unit's copies
against a witness of more than 1,000 shared training copies, that a replicate equals the fit
refitted on its resample and plan, the 1% boundary and the refusal's text, and the percentile and
BCa limits against the shared bootstrap's, with mutation controls on each.

## Restricted means, ratios and the curve

The restricted mean time lost to cause $j$ up to $\tau$ and the restricted mean survival time are

$$
\mathrm{RMTL}_{a,j}(\tau) = E_L \int_0^\tau F_j(u \mid a, L)\, du, \qquad
\mathrm{RMST}_a(\tau) = \tau - \sum_{j=1}^J \mathrm{RMTL}_{a,j}(\tau).
$$

The fitted $F_j$ is a step function on the grid $u_1 < \dots < u_M$ of observed times, so its
integral is $\sum_{u_m \le \tau} F_j(u_m)\, \Delta_m(\tau)$ with
$\Delta_m(\tau) = \min(u_{m+1}, \tau) - u_m$, exactly. Every observed time up to $\tau$ is a
grid point, so $D_{a,j,u}$ is constant between grid points and the efficient influence curve of
the RMTL is $\sum_m \Delta_m(\tau)\, D_{a,j,u_m}$. A test checks it against the Gateaux derivative
of an exact law.

The walk solves the score equations of the risks at the target times only. In the registered
study the score equation also held at about 40% of 100 random times on average
(`tests/canonical/continuous_survival/targeting-readings.csv`, `mean_off_grid_share`), so the
integral of the targeted curve has no solved score. Rytgaard and van der Laan (2024), Theorem 1,
cover the whole curve only on a grid of mesh $O_P(n^{-1/3-\eta})$, which a user's few target times
do not meet. Each restriction time in `restricted_horizons=`, or in the estimand field of the same name on the
study route, therefore adds
$\mathrm{RMTL}_{a,j}(\tau)$, for both arms and every cause, to the targets of the walk.

A target
with grid weights $\omega_m$ has the clever covariate
$1\{l = j\}\, W(u) - \{\sum_{u_m \ge u} \omega_m F_j(u_m) - W(u) F_j(u)\} / S(u)$, with
$W(u) = \sum_{u_m \ge u} \omega_m$, divided by $\pi\, S_c$. Both sums are reverse cumulative sums,
so a step still costs $O(JnM)$, and a risk is the target whose weights pick one grid point. The RMST
is linear in the RMTLs, so its score is solved with theirs. The extra targets change the walk, so
the risks of a fit with restricted horizons differ slightly from those of a fit without them; a fit
without them is unchanged bit for bit.

The result reads only targeted estimates and smooth functions of them:

| method | reports |
| --- | --- |
| `rmtl(arm, tau, cause, versus=)` | a targeted $\mathrm{RMTL}_{a,j}(\tau)$, or the difference of the two arms' |
| `rmst(arm, tau, versus=)` | $\mathrm{RMST}_a(\tau)$, or the difference of the two arms' |
| `ratio(numerator, denominator, kind=, view=)` | the risk ratio or odds ratio of the two arms' risks at one cause and time, on the log scale; `view="survival"` takes the ratio of $1 - F$ on a fit with one event type |
| `contrast(function, names)` | a smooth function of reported estimates by the delta method |
| `curve(scale=, times=)` | the risks and risk differences at the target times, with [the band's limits and label](inference.md#simultaneous-bands) when the fit has one; `scale="survival"` reports $1 - F$ on a fit with one event type |
| `to_dict()` | every estimate's record, the selected models, the walk's record, the settings, and each band with its limits and label, ready for JSON |

The result stores risk ratios with the reference arm in the denominator, restricted means and
their differences from the reference. Other ratios and reversed restricted differences are
computed on request. Their default labels start with `derived:` if the usual label could also
name another comparison or restricted mean, even one the fit omitted. The prefix precedes a
tuple giving the measure, both arms in order, the cause (or `None`) and the time as text.

Use `ratio(..., name=...)` to label the returned estimate. This creates no lookup key and raises
`ValueError` if the label names a different stored estimate. In either direction, a risk ratio
against the reference carries the stored pair's support when available. Otherwise the result
combines the ratio's support with that of both inputs.

An RMTL and an RMST carry the bounds $(0, \tau)$, and their differences $(-\tau, \tau)$. A
level's interval is the range-logit interval on $(0, \tau)$ of [small-sample
scale](inference.md#small-sample-scale), so it stays inside its range, while its standard
error and curve stay in time units, as a risk's stay on the risk scale. A difference keeps the
identity scale, as a risk difference does.
`cleverly.sensitivity.evalue(result, (numerator, denominator))` reads the E-value of
`result.ratio(numerator, denominator)`, the two arms' risks at one cause and time. The bound needs
the unmeasured confounder to affect the treatment and the event only, and not censoring given
$(A, L)$. No coverage study registers its confidence-limit E-value, so the limit prints as
descriptive.

## Assessment

`ContinuousSurvivalResult` declares a capability row for every assessment operation, so
`result.assess()` reports each operation as run or refused and does not raise for a refused one.
The support, score, nuisance and influence diagnostics read the record and the influence curves
and refit nothing. The result also stores a copy of its estimator and hazard learners, with the
seed resolved and the outer fold labels recorded, and its data, so
`result.estimator.refit(result.data, random_state=result.estimator.random_state)` reproduces the
fit bit for bit in one process. The refutation, the truncation curve and the simulated common cause
refit that copy.

| operation | status | what it reads, or why it refuses |
| --- | --- | --- |
| `diagnostics.support()` | runs, `completed`; `warning` when the floor raised more than 1% of the followed cells | the quantiles of $\hat\pi(1 \mid L)$ overall and by arm, its tail shares, the Kish ratio of $1 / \hat\pi(A \mid L)$ in each arm, the quantiles of $\hat S_c(t_k^- \mid A, L)$ at each target time, `bounded_share` (which grades the row on the point support report's 1% and 5% truncation tiers), `last_time_floor_share` and `frozen_share` |
| `diagnostics.score_equations()` | runs, `passed` or `failed` | each target's $\lvert P_n D^* \rvert / \hat\sigma$ against the walk's cutoff, the steps and halvings; an explicit `tolerance` is refused, because the cutoff is the fit's own stopping rule |
| `diagnostics.nuisance_models()` | runs, `completed`; `warning` when a licensed censored PIT verdict rejects either curve | each cause hazard's, the censoring hazard's and the treatment model's candidates, cross-validated losses and choice (a cross-fitted fit records the first fold's); the [censored PIT](#calibration-of-the-fitted-curves) of the survival and censoring curves (`calibration`) and the time-t risk table (`risk_calibration`). A reading prints a verdict only inside the [registered study's](method-evidence/survival-calibration-continuous.md) scope; elsewhere the row reads `completed` with both p-values. Either of the two readings rejects in about 10% to 12% of draws on the true curves (the study's O cells) and in 0.023 to 0.031 of correctly specified fitted curves. The [local calibration test](#local-calibration-of-the-fitted-curves) is a separate call, `survival.diagnostics.local_calibration(result)` |
| `diagnostics.influence()` | runs, a direct call | the Kish count, skewness and kurtosis of each estimate's influence curve (`cleverly.inference.sparse`) |
| `diagnostics.corrections()` | `not_applicable` | the engine uses no correction system |
| `diagnostics.refute()` | runs; a verdict on a risk difference inside the calibrated scope, descriptive (`passed=None`) elsewhere | the placebo on `ate_regimen` (null 0) and `rr_regimen` (null 1), `random_common_cause` and `subset` on any estimate, each refitting the stored estimator on a perturbed copy of the data; the continuous-time survival part of [refutation operations](validation-methods.md#refutation-operations) states the draws, nulls, limits and refusals |
| `diagnostics.truncation_curve()` | runs, descriptive | the walk rerun at each floor on $\hat\pi(a \mid L) \hat S_c(u^- \mid a, L)$ from refitted initial hazards, after an exact replay of the fit at its own floor; [truncation stability](validation-methods.md#truncation-stability) states the grid and columns |
| `sensitivity.simulated_confounding(estimand=..., grid=...)` | runs, descriptive; deferred without a grid and an estimand | returns the original estimate at zero strengths. Each other cell that completes replay refits the estimator once without the bootstrap. The replay shifts the selected cause-specific log-hazards by $\gamma U$ and redraws latent censoring times where treatment changed. The estimator reuses its fold plan under its own seed. A cell that drives the initial survival to zero is a recorded failure. [Continuous-time survival replay](validation-methods.md#simulated-common-cause-stress-surface) states the law and its checks |
| `sensitivity.omitted_confounding()`, `robustness_value()`, `elements()`, `contour()`, `benchmark()` | refused, [F16](../roadmap.md#f16-longitudinal-sensitivity-bound-estimation) | the point-treatment bound reads the Riesz representer of a mean of one outcome regression, and none is derived for a cause-specific risk under censoring |
| `sensitivity.marginal_bounds()` | refused, F16 | the point-treatment bound tilts the outcome regression of an arm mean, and no tilt of the cause-specific hazards is derived |
| `sensitivity.missingness()`, `tipping_gamma()` | refused, F16 | the tilt perturbs a missing-at-random outcome, and no tilt of independent censoring in continuous time is derived |
| `sensitivity.evalue(estimand=(numerator, denominator))` | runs, `passed`; deferred without an estimand | the E-value of `result.ratio(numerator, denominator)`, the two arms' risks at one cause and target time, as [above](#restricted-means-ratios-and-the-curve) |

Each refusal is a `CapabilityError` carrying the record its row declares. The free functions of
`cleverly.sensitivity` and `cleverly.validation` raise the same record before they read any
point-treatment attribute, and `cleverly.validation.refute` and
`cleverly.sensitivity.truncation_curve` run as the facade does.
`tests/unit/test_continuous_survival_assessment.py` checks every row and every refusal, and that
`influence()` reads each estimate's influence curve. The capability sweep
(`tests/unit/test_capability_row_sweep.py`) asks every row of a continuous-time fit whether its call
agrees, and requires `refute`, `truncation_curve` and `simulated_confounding` to answer.
`tests/unit/test_simulated_confounding_continuous.py` checks the replay.

A refute with the default tests and replicates costs 60 refits of the fit (40 on an arm risk), and the curve one refit
of the nuisances plus one walk per floor. Even for the zero pair alone, a simulated common-cause
surface fits its own Cox models, draws latent levels and checks the replay at zero once.
A successful 3 by 3 grid containing that pair adds eight estimator refits.
At n = 4,000 with ten covariates a default fit took about 30 s on one
core with two causes. Each walk depends on the number of distinct times
([Run time](#run-time)). The curve holds one extra copy of the initial hazard
jumps and the weight product, about 600 MB, while it runs. `planned_refits()` counts a refute's
refits before they run, which leave out the fit's own bootstrap, and `refute(result, sample_limit=m)` refits on
a random sample of `m` units; [refutation operations](validation-methods.md#refutation-operations)
states both rules ("Counting the refits before they run" and "Refuting a sample of the units").

The [continuous-time survival refutation study](method-evidence/refuter-calibration-continuous-survival.md)
calibrates the placebo `t` and the subset `rho` on a risk difference, so each prints a verdict on a
fit inside its scope: two causes, n of at least 1,000, the default hazard libraries and treatment
learner, the default targeting and automatic `g_bounds`, three target times and no restricted
horizon, unweighted rows, the switched variance, ten-fold cross-fitting, 20 refits, at least 17 events in every arm
and cause by the target time, and a target time holding 43% to 79% of the observed events. The
study's size rule tolerates more than the 17-of-200 rule does (no more than 122 rejections in 1,000
trials), and the subset rule's measured false-alarm rate is 0.076 to 0.093, against a nominal 0.05.
Every other reading, and every reading on another fit, prints its numbers without a verdict.

You choose and validate the learners. A support label does not certify them.
`result.diagnostics.learners()` reads the fit's learners: the calibration slopes, the history
test of the propensity, drift, the overfit gap, the swaps and the subsample ladder
([learner checks on the remaining families](validation-methods.md#refutation-operations)). The propensity enters the remainder only
multiplied by the hazards' errors (Rytgaard, Eriksson and van der Laan 2023, Lemma 1). Each share
refit of drift reruns the hazard library's and the default propensity's selections on the kept
units, so drift includes their response, and its 80 refits on a default-library fit take minutes.
On the law of the [families study](method-evidence/learner-assessment-families.md) at $n = 1000$ with four baseline covariates, the
history test flagged a propensity fitted on two of the four on all 200 data sets. Its ladder at
the 0.7 rung gives no verdict: a cross-fitted pipeline with five folds and interaction Cox
hazards rejected with $\rho > 1$ on 13.5% and with $\rho < 1$ on 8.5% of data sets, beside the
subset rule's 0.076 to 0.093 above, which was measured with ten folds and the default learners.

The test's witnesses are a failed walk that fails the score row, a binding floor that warns on the
support row, and a censoring model that depends on the arm. Under that model each arm's stored
censoring survival matches the model's prediction under that arm, recomputed as the product over the
observed times strictly before each target, and the two arms differ. One target sits on an observed
censoring time, so a lookup that includes that time's own jump fails. Under cross-fitting, a patched
treatment fit whose value encodes its training rows shows that each row stores the probability from
the model its own fold did not train. `tests/unit/test_continuous_survival_refute.py` holds the
witnesses and mutation controls of the stored estimator, the refutation and the curve: a refit at
another seed moves a cross-fitted estimate, an unseeded SAGA treatment learner breaks the replay
unless the fit seeds it, and the curve and refutation controls listed in the validation reference.

### Calibration of the fitted curves

`result.diagnostics.nuisance_models().calibration` holds two `CensoredPIT` readings, keyed
`"survival"` and `"censoring"`, one of the
all-cause survival curve $\hat S = \prod\{1 - \sum_j d\hat\Lambda_j\}$ and one of the censoring
curve $\hat S_c$, read off the record with no refit, at each row's received arm and out of fold
on a cross-fitted fit. `cleverly.survival.diagnostics.censored_pit(result, bins=B)` reads them at
another bin count $B$ from 2 to 50, and `cleverly.plotting.calibration(result)` draws them. The
user owns the validation of their learners: the test reads one fit's curves and certifies none.

Each row contributes the uniform distribution on an interval of $[0, 1]$, and a bin's mass is the
mean over rows of the share of each interval inside it. In the survival run an event row at
$\tilde T$ contributes $[\hat S(\tilde T), \hat S(\tilde T^-)]$ and a censored row
$[0, \hat S(\tilde T)]$ (Haider, Hoehn, Davis and Greiner 2020, App. B.5, eqs 21-23, which places
an event at one point instead of spreading it over the curve's own jump). The censoring run swaps
the roles: an observed censoring contributes $[\hat S_c(\tilde T), \hat S_c(\tilde T^-)]$ and an
event row $[0, \hat S_c(\tilde T^-)]$, since its censoring time is at least $\tilde T$; a tie
counts as an event, as the censoring fit reads it. If the curves are the true ones and censoring
is independent of the event times given $(A, L)$, every bin's expected mass is its width, whatever
steps and ties the law has: the event intervals tile $[S(c), 1]$ and the censored interval
$[0, S(c)]$ for every censoring time $c$. This is Haider et al.'s Theorem B.3 without its strict
monotonicity, and a censored row with $\hat S(\tilde T) = 0$ is a point mass at 0, so no floor is
needed. `tests/unit/test_censored_pit.py` checks the claim to $10^{-12}$ by enumerating a finite
law with steps, ties and an administrative cut, with a mutation control for each step of the
construction.

The record stores each row's curves at its received arm: `survival_before_time` and
`survival_through_time` ($\hat S(\tau_i^-)$ and $\hat S(\tau_i)$ with
$\tau_i = \min(\tilde T_i, u_M)$), `retention_at_time` and `retention_through_time` (the same for
$\hat S_c$), `risk_at_targets` (each cause's risk at each target time) and `grid_end` ($u_M$).
The curves stop at $u_M$, the last observed time at or before the last target time or restricted
horizon. A row with $\tilde T > u_M$ is read as censored at $u_M$ in both runs, so the reading
tests the survival curve on $[0, \text{last}]$; it equals the reading with a deterministic cut at
the last target time, because no observed time lies after $u_M$ there. The censoring fit stops
short of the last time, so the censoring run reads every row with $\tilde T \ge \text{last}$, a
censoring at the last time included, at $[0, \hat S_c(\text{last}^-)]$, and tests the censoring
curve on $[0, \text{last})$. The report gives `last`, `grid_end`
($u_M$), the censored share of each run (`censored_share`) and the observed occurrences per bin
(`events_per_bin`).

The test merges the bins from the lowest up until each group holds 10 observed occurrences (events
in the survival run, censorings in the censoring run, each counted at its interval's lower end); a
short top group joins the group below it. With $z_i$ a row's group masses minus the group widths
over the first $G - 1$ groups, $\hat\Sigma_0 = n^{-1}\sum_i z_i z_i^\top$ and $d = \bar z$, the
statistic $n\, d^\top \hat\Sigma_0^{+} d$ is read on $\chi^2_r$ with $r$ the rank of
$\hat\Sigma_0$. The covariance is centred at the null rather than at the bin means. Haider et al.'s
Pearson statistic is not used: with censored rows the bin vector is not multinomial, and its size
falls far below the nominal level. Under cross-fitting the bin means are asymptotically normal
around the fold-weighted calibration of the fitted curves, so the null the test reads is that the
fitted curves are calibrated. An efficient fit of a correctly specified model makes the test
conservative; another learner's estimation error can move it either way.

The test is withheld (`p_value=None`) on an in-sample fit, whose curves were fitted on the rows the
check reads, and when fewer than two groups form. A reading at another bin count prints its p-value
with `passed=None`.

The registered study [`survival-calibration-continuous`](method-evidence/survival-calibration-continuous.md)
licenses the rules `censored_pit/survival` and `censored_pit/censoring`. It is Python property
evidence only: no maintained package computes a censored PIT Wald test, so it has no comparator.
Each rule covers ten-fold cross-fitted fits with one or two causes, $n \ge 2000$, and a censoring
burden inside its size cells' range: the run's observed
occurrences at or before $u_M$ over $n$ lie in 0.1725 to 0.5705 for the survival run and in 0.236
to 0.6375 for the censoring run.

Each rule also caps the covariates and the columns of the run's Cox models, because
[a correct model with many of them can fail](validation-methods.md#covariates-and-columns-against-the-rows).
It covers at most 0.004 covariates per row and a squared covariate count over $n$ of at most 0.032,
which is 8 covariates at 2,000 rows and 16 at 8,000. The columns beside the treatment, squared over
$n$, may not exceed 0.128: 16 columns at 2,000 rows and 32 at 8,000. A `CoxHazard` has none with
`"treatment"`, one for each covariate with `"main"` and two with `"interaction"`. The count is that of
the widest member of the library, whichever member the folds choose. A `StratifiedNelsonAalen`
by treatment alone has none, and one with strata of a covariate is outside the rules. So is a class of
your own, unless it declares both `cleverly_learner_family` and
[`cleverly_design_columns`](../user-guide/methods-learners.md#choosing-and-checking-learners).
The caps come from the study
[`calibration-columns`](method-evidence/calibration-columns.md). A rejection past a cap is no verdict.

A covered reading prints `passed=False` on a rejection at 5%. Otherwise
it prints `passed=None` with the row's sentence in `scope_sentence`, since a non-rejection certifies
nothing; every other reading prints its p-value with `passed=None`, and `reason` names how the fit
differs.

On correctly specified fitted curves the study measured a rejection rate of 0.009 to 0.016 in each
run, and 0.048 to 0.064 on the true curves, which estimate the test's own size; the gate holds
each cell's Wilson upper limit at 0.075. It detected a covariate effect that changes sign over time
in 0.879 to 0.943 of fits. It rejected an event model that omits an interaction between covariates
in 0.020 to 0.046 of fits. That rate is at about the nominal 5% and far below the power. At
0.046 it is still about three times the 0.016 of a correctly specified fit of the same law.

With 8 to 16 covariates the [second study](method-evidence/calibration-columns.md) measured 0.011 to
0.036 on correct models, at up to 8,000 rows. Larger fits rest on the $d^2/n$ scaling. With 8 covariates
the default library detects a changing censoring effect of the first study's size in 0.614 to 0.627 of
fits, against 0.879 to 0.881 with three.

A rejection is the only verdict read; a non-rejection never certifies a curve. What
the reading cannot show is printed with every reading:

- it holds only under the estimator's own assumption that censoring is independent of the event
  times given treatment and baseline covariates;
- it is global over the covariates, so a curve equal to the law given fewer covariates passes, and
  an omitted interaction between covariates can leave the curve close to such a law;
- the more rows are censored, the more mass the curve itself spreads and the less the test can see;
  with heavy early censoring any curve looks calibrated (Haider et al., footnote 24);
- calibration is necessary, not sufficient, for the rate the estimator needs.

No source defines a censored PIT of one cause's cumulative incidence, so no per-cause check is
offered; the all-cause and censoring curves stay well defined under competing risks.

`nuisance_models().risk_calibration` holds, for each target time $t_k$ and cause $j$, a
`RiskCalibration` table: the rows binned at the deciles of their predicted risk
$\hat F_j(t_k \mid A_i, L_i)$ (duplicate edges collapse, so tied rows share a bin), each bin's mean
predicted risk and its IPCW observed risk $n_b^{-1}\sum_{i \in b} \mathbb 1(\tilde T_i \le t_k,
D_i = j) / \hat S_c(\tilde T_i^- \mid A_i, L_i)$, with the largest weight among the bin's events
(`largest_weight`) and
the share of them with $\hat S_c(\tilde T_i^-)$ below the fit's `weight_floor`. The censoring
curve is clipped, not bounded away from 0, so an event row can have $\hat S_c(\tilde T_i^-) = 0$;
its weight is infinite, its bin's observed risk is reported as `nan` (undefined) and its
`largest_weight` as `inf`, and the below-floor share counts it. The weights are
the event half of those of Mogensen, Ishwaran and Gerds (2012, Section 4.1, eq 3); given $x$, the
weighted indicator has mean $F_j(t_k \mid x)$ when $\hat S_c$ is the true censoring curve. No source
gives a variance, so the table is descriptive, and it is biased when the censoring model is wrong
(Mogensen et al., Section 6.2), which the censoring run tests. `plotting.calibration(result,
horizon=k)` draws it at `result.horizons[k]`.

### Local calibration of the fitted curves

The censored PIT above is global over the covariates. A curve equal to the true law given fewer
covariates, for instance an event model that omits an interaction, has bin means equal to the
widths and passes it at any sample size (Zhao, Dalmasso, Izbicki and Lee 2021, Theorem 1).
`cleverly.survival.diagnostics.local_calibration(result)` tests the stronger claim the censored
PIT's construction gives: under true curves, and censoring independent of the event times given
$(A, L)$, each row's ten bin masses $c_i$ have mean $w = (1/10, \dots, 1/10)$ given its own
$(A_i, L_i)$, not only on average. The proof above holds for each covariate value, so no model of
the other curve is needed.

The test splits the rows in half at random. On the training half it regresses each bin's mass on
$X = (A, L)$, with the arm entered as the fit's own 0/1 code, giving $\hat r(X)$. On the held-out
half it forms $f_i = (c_i - w)^\top (\hat r(X_i) - w)$, which has mean 0 given the training half
under the null and a positive mean when the regression found a direction in which the masses
differ from uniform, and reads $t = \sqrt{m}\, \bar f / s_f$ on the standard normal, one-sided
(Kim and Ramdas 2024, Lemma 2.1 and Remark 2.4). The studentization is what makes the limit
normal: under the null $\hat r$ shrinks towards $w$ and the variance of $f_i$ with it. The
regressor is `default_regressor()`, a histogram gradient boosting regressor with fixed settings
and early stopping off, cloned once per bin; `regressor=` accepts any scikit-learn regressor, and
its reading prints a p-value with no verdict, even when it equals the default (only
`regressor=None` reads the registry). The split and the regressor's seed derive from the
fit's recorded `random_state`, so a repeated call reads the same split; `seed=` overrides it.
`LocalCalibration.n_train` and `n_test` count the rows of the two halves.

`LocalCalibration.where` sorts the held-out rows into ten groups of rising predicted deviation
$\lVert \hat r(X_i) - w \rVert^2$ and gives each group's predicted and observed bin masses and the
mean and absolute mean of each covariate, so a rejection shows where the curve misses.
`cleverly.plotting.calibration(reading)` draws the most and least deviating groups' predicted
masses against the uniform line. The table is descriptive and carries no interval: inference on
$\hat r(x)$ at a point needs a rate and a bias bound for the regression there, which a generic
learner does not give. For the same reason no local p-value at a chosen covariate value is offered.
Zhao et al.'s pointwise test (Algorithm 1) draws its null with the PIT independent of $X$, and
under censoring whether a row's PIT is observed depends on the censoring law, so that null would
need a model of the other curve.

The curves are read as in the censored PIT: at the received arm, out of fold, on $[0, u_M]$. $X$
holds only the covariates the fit received, so a curve that ignores a covariate the fit never saw,
such as an unrecorded cause of censoring, is outside the test: that is the estimator's own
independent-censoring assumption, which these data cannot check. On correctly specified
cross-fitted Cox curves the Part B pilot measured the test as conservative (mean $t$ of $-0.37$ and
$-0.17$ in the two runs). The argument, not a proof, is that a test row's curve was fitted on
training-half rows, so a correct model's estimation error moves the row's contribution against
their noise, and $\hat r$, learned partly from that noise, points away from the test rows'
deviation. Another learner's error can move the test either way.

The test is withheld on an in-sample fit,
on a result without its data or its estimator, with fewer than 200 rows, and when every held-out
term is the same.

A reading prints a verdict only with the default regressor and only inside the
scope of the registered study [`survival-calibration-local`](method-evidence/survival-calibration-local.md):
a ten-fold cross-fitted fit of at least 2,000 rows, at most 0.0015 covariates per row, one or two
causes and an observed share inside its size cells' range. Elsewhere it prints its p-value with
`passed=None`, and `reason` names how the fit differs. On correctly specified fitted curves the
study measured a rejection rate of 0.024 to 0.032 in each run, and 0.037 to 0.051 on the true
curves. It detected an interaction between covariates that the fitted hazard omits in 0.870 to
0.993 of fits, where the global censored PIT rejected 0.016 to 0.030 of the same fits.

What a reading cannot show is printed with it
(`LocalCalibration.caveats`): a miss that keeps every bin's local mass at its width, a pattern the
regressor cannot learn from half the rows, and a miss hidden by heavy censoring at late times. A
non-rejection never certifies a curve.

### Covariate balance

`covariate_balance(result)` returns a `BalanceOverTime` with three diagnostics, each over the
baseline covariates $W$, unweighted and weighted. The [inverse-weight
calibration](validation-methods.md#inverse-weight-calibration) members of the propensity and,
per arm, of the cumulative weight over the censoring steps are read by
`cleverly.validation.inverse_weight_calibration(result)` and by the calibration check of
`diagnostics.learners()`, in one family with the propensity's slope. The weighted rows carry
[null bands](validation-methods.md#covariate-balance-and-its-null-bands): an exact redraw on the
confounding rows and a normal band in inverse-probability-of-censoring form on the joint and
censoring rows. The general definitions and
the averages are in [covariate balance over time](longitudinal-tmle.md#covariate-balance-over-time).

| diagnostic | rows | compares | weight |
| --- | --- | --- | --- |
| `"confounding"` | every unit | the arms | $1 / \hat\pi(A \mid L)$, the point-treatment ATE weight |
| `"joint"`, at each $t_k$ | units whose status at $t_k$ is known: an event of any cause at $\tilde T \le t_k$, or $\tilde T \ge t_k$ | the arms | $1 / \max(\hat\pi(A \mid L)\,\hat S_c(\min(\tilde T, t_k)^- \mid A, L), \text{floor})$ |
| `"censoring"`, at each $t_k$ and arm $a$ | the arm's status-known units against the whole arm | known against all | $1 / \hat S_c(\min(\tilde T, t_k)^- \mid a, L)$ on the known units |

For a continuous all-cause $T$, $E[\mathbb 1\{\text{known}\} / S_c(\min(\tilde T, t_k)^-) \mid A, L]
= P(T \le t_k \mid A, L) + P(T \ge t_k \mid A, L) = 1$, so under correct models both weighted
differences are zero in expectation. The `"joint"` row is the weighted population the risk at
$t_k$ stands on, but it is an arm contrast and cannot see a censoring-model error that shifts both
arms alike; the `"censoring"` row can. Its standardized column divides by the arm's unweighted
standard deviation. A unit with an event before $t_k$ reads $\hat S_c(\tilde T^-)$ from
`record.retention_at_time`; the others read `record.retention_before`. A result built by hand with
no data is refused, and there is no feedback diagnostic, because the fit has no covariates after
baseline. `tests/unit/test_balance_over_time.py` checks both rows at large $n$ under the true
censoring model and under one that ignores $W$.

## Memory

The walk needs each unit's hazards only through means over units, so the engine walks blocks of
$c = \max(1, \lfloor 2^{18} / (J M) \rfloor)$ units, with $M$ the distinct observed times up to
the last target time or restricted horizon (`cleverly.survival._chunked`). A block holds both
arms' hazard jumps, survival and incidences on the walk's grid: every time where some initial
hazard jump is not zero, some event is observed or a risk's target time sits. At any other time
every jump is zero and the tilt keeps it zero, so the curves there repeat the last kept time's. A
restricted mean's weights also sit on the dropped times, so its sums run on the full grid and read
the block's curves through a forward-fill map. When some block is not kept, each pass over the
blocks evaluates up to four trial step sizes at once and takes them in the order the dense walk
would, holding and halving as it does; with every block kept, a pass tries one.

Beside the blocks the walk holds $(n, P)$ arrays: the initial and current influence curves and
each trial's score terms, with $P = 2 J Q$ targets. It keeps as many blocks between passes as the
budget allows, about $(33 J + 33)$ bytes per unit and kept time each, and rebuilds the others from
the fitted hazard models and the record of accepted steps. With no block kept, the peak grows with
$n P$ and the off-grid diagnostic's $(n, 200 J)$ array, not with $n M$: about 0.3 GB at
$n = 100{,}000$ with one cause, two target times and $M = 59{,}980$, against about 1 TB to hold every
unit's arrays at once. Keeping every block at that size would take about 400 GB, so a large fit
rebuilds most blocks on every pass. A block rebuilt in the pass after accepted step $s$ replays all
$s$ steps, so a walk of $S$ accepted steps replays about $S (S + 1) / 2$ steps per block not kept,
and a larger `max_iter` lengthens a long walk quadratically.

The switched variance (`variance="switched"`, the default) adds its predictable variation in the
final pass. Each block's targeted jumps are copied, on the walk's grid of $G$ times, into a
buffer of $b = \max(1, \lfloor 6 \times 10^6 / (J^2 Q M) \rfloor)$ units, the blocks over which
`cleverly.survival._targeting.predictable_covariance` sums. When the buffer fills, its units'
survival, incidences, bounded weight and floored ratio $\min(1, \hat\pi \hat S_c / g_{\min})$
are built and its martingale term is added, and every unit's plug-ins, $(n, P)$, are kept for
the centred plug-in covariance. The pass holds $16 J b G$ bytes for the buffer and at most about
$8 b G (J^2 Q + 3 J Q + 8)$ more while a buffer's term is formed, besides the censoring weight
formed on the full grid: at most about 0.4 GB with one cause and two targets, whatever $n$. So the default's peak grows with $n P$ too, plus that bounded
term: about 0.7 GB at $n = 100{,}000$ with one cause, two target times and $M = 59{,}980$.
`variance="influence_curve"` skips the pass and needs the 0.3 GB above. A refusal whose peak is
this pass's names the final pass and `variance="influence_curve"` with its own prediction.

At a time the walk's grid drops every targeted jump is zero, since no step moves it, so the
multinomial covariance there is zero and the pass sums over the kept times only. It reads the
weights at the kept times from the full grid's censoring product, and adds each target's weights
at a dropped time onto the kept time before it, which keeps every tail sum and plug-in of the full
grid. The matrix is the full grid's in exact arithmetic; in floating point the sums run in another
order, and the block tests hold it to $10^{-12}$ of its largest entry against a pass on the full
grid (`tests/unit/test_continuous_survival_blocks.py`).

The buffer is cut where the sum's blocks are, so the pass adds the same blocks whatever the walk's
block size, the blocks kept or `n_jobs`, and gives the same bits under each.

Before fitting any nuisance, the fit predicts each phase's peak with no block kept and the walk on
the full grid (`cleverly.survival._memory.peak_bytes`), and refuses with
`MethodConfigurationError` when that prediction exceeds the budget. The budget is the memory
available at that moment (`cleverly.utils.memory.available_memory`, which reads the control
group's limit on Linux), or `max_memory_bytes=` (on `ContinuousSurvivalTMLE`, or on `estimate()` and
`Runtime` on the study route), which overrides it in
either direction. Where the platform reports no available memory, as on macOS, nothing is checked
and the default keeps blocks up to 2 GiB. After the initial pass the walk keeps blocks up to the
budget, or under the default up to the smaller of three quarters of the memory available and
2 GiB (`cleverly.survival._memory.default_budget`), less a 15% margin for memory the C library's allocator keeps after freeing block arrays (the
resident set read 7% to 9% above the predicted arrays at 8,000 to 32,000 units).

The budget sets how many blocks are kept and never what the walk returns: the X170 re-measure's
pairs returned the same estimates at every budget. On a walk of the default's few steps,
rebuilding a block costs little beside the walk's own arithmetic on it. At 10,000 units with 100
covariates, two causes and 455 blocks, the default kept 203 and the fit took 160 s (warm median
of three), against 153 s with every block kept and 171 s with a 1 GB budget's 82; with the hazard
models called to rebuild each block, as for a learner other than `CoxHazard`, it took 81 s against
77 s, predicting 66,000 more rows. A block not kept replays every accepted step, so a long walk
pays for it: 17 steps (`step_size=0.00125`) took 760 s under the default against 351 s with every
block kept, and a larger `max_memory_bytes=` keeps more. At 100,000 units the default kept 135 of
50,000 blocks and the fit's peak was 1.9 GB, against 8.9 GB before the 2 GiB cap.

The nuisance phase's prediction grows linearly in the training rows $n$ times the Cox design's
width $q$ (`nuisance_bytes`). A Cox fit holds two arrays of the design's shape and two row blocks
of fixed size while it forms the information as
$Z^\top \operatorname{diag}(r H) Z - \bar Z^\top \operatorname{diag}(m) \bar Z$, with $r$ the
rows' relative risks, $m_e$ the events tied at time $t_e$, $\bar Z_e$ the risk set's weighted
mean there, and $H_i$ the sum of $m_e / S_0(t_e)$ over the event times whose risk set holds row
$i$, so it never builds an $(n, q, q)$ array. The phase holds the largest job's arrays once per
thread running, beside each unit's kept predictions. Each of the $V$ folds keeps its fitted
cause and censoring models from then on, with their baselines' event times and jumps and the
baseline on the grid, at most $8 V ((J + 1) M + 2 n)$ bytes (`fitted_hazards_bytes`), which every
phase's prediction counts. With the default library at 20,000 units and
100 covariates the phase predicts about 0.2 GiB and the whole fit about 0.7 GiB, where an earlier
$3 \times 8 n q^2$ term predicted 16 GiB and refused the fit on a 13 GiB machine.

Every refit of a result, and so every refutation, assessment replay and truncation curve, uses the
fit's `max_memory_bytes`, and a truncation curve holds no more than its fit.
The simulated common-cause surface also checks its [preparation arrays](validation-methods.md#simulated-common-cause-stress-surface)
against that budget before fitting the replay models.

With `n_jobs=` above one on `ContinuousSurvivalTMLE` (or `Runtime(n_jobs=...)` on the study
route), the nuisance fits and each pass's blocks run on that many threads. The nuisance phase runs
one job per fold and model (each cause's hazard, the censoring hazard, the treatment model), each
at the fit's `threads_per_fit` native threads, with its warnings merged in job order; with
`threads_per_fit=None`, a job on one of several threads gets the CPUs divided by `n_jobs`. Each
block writes only its own rows, and the off-grid sums and any floating-point signal are taken in
row order, at most $2 \times$ `n_jobs` blocks ahead, so at an integer `threads_per_fit` every
result is bit for bit the same at any `n_jobs`. A user
learner is called by one thread at a time, in the nuisance fits and in the walk, and the walk's
threads leave the BLAS thread settings alone. Each thread holds one fit's or one block's working
arrays, which the prediction and the budget count. `-1` takes the CPUs
the process may use, capped by a control group's quota.

With `n_bootstrap=` the replicates run on $W$ worker processes, the smaller of `n_jobs` and
$B$, each walking on one thread, so the walk's threads do not multiply a replicate's arrays. The
prediction adds a `bootstrap` phase: the fit's result, about $8 n (E + (J + 2) Q + p + 12) + 16 B E$
bytes for $E$ estimates and $J$ causes (`bootstrap_held`), the record's readers of the censored PIT
and the risk table among them, beside $W$ times one replicate's peak, predicted as a fit of
$n$ training rows on the fit's grid with no band. A resample has at most $n$ distinct units and
no more distinct times than the fit, so no replicate's peak exceeds it. At the study's design
($n = 1{,}000$, two causes, three target times, $M = 719$) that reads about 0.18 GB with one worker
and 0.72 GB with four, against 0.18 GB for the fit alone.

The $16 B E$ term is the replicates'
estimates and standard errors; a replicate's row index is drawn inside its worker from its seed,
so the $B$ indices are never held together. With an explicit `max_memory_bytes`, each replicate's
budget is that budget less the result, divided by $W$, so a fit that passes the check never refuses
inside a replicate. Under the default budget each replicate takes $1/W$ of the memory free when
the bootstrap starts, which already excludes the result the parent holds, so a replicate can still
refuse if other processes take memory meanwhile. A refusal whose peak is this phase says so and
suggests a smaller `n_jobs`. The worker interpreters and their imported libraries are outside the
prediction.

Rebuilding a block calls the hazard learner again, so a learner's `cumulative_hazard` must return
the same values for the same rows on every call, each row predicted from that row alone. The fit
predicts the first block's cause and censoring hazards twice and refuses a user learner whose
predictions differ; it cannot check that a learner predicts each row from that row alone. The shipped
learners are read from their linear predictors and baseline hazards, or their strata, without a
second call.

For risks with the shipped learners, every estimate, standard error, influence curve, band and
record field equals the dense walk's bit for bit, whatever the block size, the blocks kept, the
number of trial steps per pass or the budget. With a restricted mean or a user hazard learner the
matrix products run over a block's rows rather than all $n$, so BLAS adds in another order: every
step count, halving, convergence flag and share is unchanged, and floats agree to $10^{-8}$
relative (the largest difference over 200 replayed study fits was $1.6 \times 10^{-9}$, and the same
fit run as one block was bit for bit the dense walk's).
`tests/unit/test_continuous_survival_blocks.py` checks both against a transcription of the dense
walk run from the same nuisance fits, anchored to numbers the dense engine produced, with mutation
controls on the event-support grid, the replay, the trial ladder and the off-grid sums.

The prediction counts NumPy arrays the engine and the shipped hazard learners allocate. It does
not count a user learner's own allocations, which can only make the check miss a refusal.
`tests/unit/test_continuous_survival_memory.py` checks that each phase's `tracemalloc` peak stays at
or below its prediction in fits that keep every block, none or half, with one to three causes, a
restricted mean or two, cross-fitting, the factual tilt and both variances, and at 24 target
times, where the record's $8 n (J K + 3)$ bytes of censored PIT and risk-table readers exceed the
final pass's slack. The walk's and the final
pass's predictions stay within 10% of their peaks. The nuisance phase's prediction bounds what
the fits add to their inputs, with one to sixty covariates and at the default ten folds with
three causes; its jobs' term is within 25% of that growth from twenty covariates. A fit at 20,000
rows and 100 covariates, or 5,000 rows and 300, is not refused under 13 GiB. Dropping one term
from the walk's or the final pass's prediction falls below its peak, and dropping the Cox design
arrays, the per-row vectors (with one covariate) or the fitted models' baselines falls below the
nuisance growth.

Doubling $n$ with no block kept, under the default with a predictable-variation
buffer smaller than a block, at most multiplies the peak by 2.5. Coarsening the time grid would
lower $M$ but changes the analysis, so the engine never does it.

## Settings

The table lists every argument of `ContinuousSurvivalTMLE` with its default, where a `CausalStudy`
fit takes it from, and whether the support label reads it as part of the configuration. The label
also reads the fit itself (the event shares, the influence curve's sparsity and the jump bound),
which `random_state` moves through the folds. `simultaneous` and `n_bootstrap` add a band and
bootstrap intervals with labels of their own. A study fit reads the
target times, restricted horizons and arms from the estimand, and the rest from the method through
`continuous_kwargs`. `causes` and `tilt` are reachable only on the class. The label reads a
supported configuration as the registered studies measured it: the settings of
`MEASURED_DEFAULTS` (`cleverly.survival.result`) and the conditions [Evidence](#evidence) states.
The label does not certify the learners: the analyst brings them and judges them on their own
data. It reads one fact of their class: an in-sample fit (`cross_fit=False`) reads experimental
when a hazard or censoring learner is outside the Donsker classes
([nuisance learners](nuisance-learners.md)), because fitted and predicted on the same rows its
remainder vanishes only there. `tests/unit/test_continuous_survival_settings_table.py`
rebuilds the first four columns from the code.

| setting | default | on a study fit, from | read by the label | what it sets |
| --- | --- | --- | --- | --- |
| `horizons` | required | the estimand | yes | the target times; the label reads the share of events by each one |
| `restricted_horizons` | `()` | the estimand | yes | the restriction times of the restricted means; more than one reads experimental |
| `arms` | `None` | the estimand | no | the label of each of the two treatment levels |
| `reference` | `None` | the estimand | no | the comparison arm of the contrasts |
| `causes` | `None` | none | no | the label of each event code; every observed code must be named, so the cause count the label reads stays the observed one |
| `cross_fit` | `True` | the method | yes | out-of-fold nuisances; an in-sample fit is supported only in the variance study's in-sample cell |
| `n_folds` | `10` | the method | yes | the cross-fitting folds |
| `learner_folds` | `5` | the method | yes | the folds of each nuisance's model selection |
| `hazard_library` | `None` | the method | yes | the cause hazard learners; see [hazard learners](#hazard-learners). In sample, the label reads whether each is a Donsker class |
| `censoring_library` | `None` | the method | yes | the censoring hazard learners; in sample, as for `hazard_library` |
| `treatment_learner` | `None` | the method | no | the treatment model |
| `norm` | `"covariance"` | the method | yes | the inner product of the universal submodel (`"covariance"`, `"variance"`, `"euclidean"`) |
| `g_bounds` | `"auto"` | the method | yes | the lower bound on $\pi(a \mid L)\, S_c(u^- \mid a, L)$ |
| `max_iter` | `500` | the method | yes | the cap on accepted steps of the walk |
| `step_size` | `0.1` | the method | yes | the first step size |
| `tol` | `None` | the method | yes | the stopping cutoff; `None` is $1 / (\sqrt n \log n)$ |
| `alpha` | `0.05` | the method | yes | the significance level |
| `random_state` | `None` | the method | no | the seed of the folds, the selections, the lasso members and the band |
| `run_id` | `None` | the method | no | a name for the run, recorded in the result's provenance |
| `tilt` | `"all"` | none | yes | `"factual"` reproduces the `concrete` 1.0.5 update, for the mutation control only |
| `simultaneous` | `False` | the method | no | a sup-t band over every risk and risk difference; the study route turns it on by default |
| `n_multiplier` | `10000` | the method | no | the band's multiplier draws |
| `multiplier_kind` | `"mammen"` | the method | no | the band's multiplier distribution |
| `band_scale` | `"logit"` | the method | no | the band's scale for a bounded estimate |
| `variance` | `"switched"` | the method | yes | `"switched"` or `"influence_curve"`; see [the switched variance](#the-switched-variance) |
| `max_memory_bytes` | `None` | the method | no | the memory budget; see [Memory](#memory) |
| `n_jobs` | `1` | the method | no | the nuisance fits' and the walk's threads, and the bootstrap's worker processes |
| `threads_per_fit` | `None` | the method | no | the native threads of each nuisance fit; `None` keeps the setting in force ([use more cores](../user-guide/run-time-and-memory.md#use-more-cores)) |
| `n_bootstrap` | `0` | the method | no | full-refit bootstrap replicates; see [the full-refit bootstrap](#the-full-refit-bootstrap) |
| `bootstrap_interval` | `"percentile"` | the method | no | `"percentile"` or `"bca"` |

## What is refused

| request | why |
| --- | --- |
| a treatment with more than two levels, a rule, a stochastic policy | every source has two static arms |
| a text or category covariate | `DataError` naming the column: the hazard models read numbers, and this container does not encode levels as the discrete-time containers do. Encode the column as 0/1 indicators first |
| a time or event column of text, categories, dates or durations | `DataError` naming the column and its role: both are read as numbers, and numeric-looking text is not parsed |
| `TimeToEvent(grid="continuous")` with clusters, weights, replicate weights, a dose, declared mechanisms or eliminated causes | the continuous-time TMLE has no source or study for them ([X6](../roadmap.md#x6-continuous-time-survival-and-competing-risks)); declare `grid=` for the binned survival estimators, which take them |
| a target time before the first event of some cause in some arm | that risk's influence curve is zero and its interval undefined |
| a target time past one arm's follow-up | the risk there would be an extrapolation of the hazard model |
| a declared cause with no event | its risk is zero by construction |
| a user treatment learner with `cross_fit=False` | the in-sample interval assumes a finite-dimensional model |
| a method other than `TMLEMethod`, or a setting the engine does not read, such as `variance="policy_weighted"` | the continuous-time engine runs this one estimator, and the policy-weighted variance needs a modified treatment policy |
| `rmtl()` or `rmst()` at a $\tau$ not in `restricted_horizons=` | the risks at the target times do not solve the score of their integral |
| `curve()` or `ratio()` at a time that is not a target time | a risk between target times solves no score equation of the fit |
| `ratio()` of anything but the two arms' risks at one cause and one time | `contrast()` takes any other smooth function of reported estimates |
| a restricted horizon past one arm's follow-up, or before the first event of some cause in some arm | as for a target time |
| `scale="survival"` or `view="survival"` on a fit with several causes | event-free survival is one minus the sum of the incidences |
| a fit whose predicted peak memory with no block kept exceeds the memory available or `max_memory_bytes=` | the fit would not fit even rebuilding every block; see [Memory](#memory) |
| a user hazard learner whose predictions change between calls | a block's hazards are rebuilt from the model on every pass; see [Memory](#memory) |
| an initial hazard fit with an infinite cause jump | the product-limit survival is not defined there, and the [jump bound](#the-jump-bound) has no share of each cause to keep |
| an initial hazard fit whose survival at a unit's received arm falls below $10^{-250}$ by the unit's own observed time | the score divides the unit's residual by that survival, which double precision cannot hold there; see [Survivals that underflow](#survivals-that-underflow) |
| an initial fit whose efficient influence curve is not finite though no hazard jump is NaN | the walk has no score to start from |
| the bootstrap intervals and band of a fit where more than 1% of the `n_bootstrap=` refits fail | the kept replicates would condition on the resamples that fit; the fit warns, keeps its Wald intervals and sets `bootstrap_status="bootstrap_unstable"`; see [The full-refit bootstrap](#the-full-refit-bootstrap) |
| `bootstrap_interval="bca"` without `n_bootstrap=` | there are no replicates to read |
| a hazard library of more than one member with a member that is not a `CoxHazard` | the cross-validated partial likelihood compares members over the same risk sets, which a stratified or nonparametric learner does not share ([X6](../roadmap.md#x6-continuous-time-survival-and-competing-risks)) |
| a hazard library every member of which has a non-finite cross-validated loss | each member's coefficients run to a monotone-likelihood boundary on some training fold; add a penalized member |
| a sample with no event, or with no unit in one of the two arms | every risk is zero by construction, or one arm has no data and no propensity can be fitted |
| more cross-fitting folds than the largest event-code stratum holds units | a fold label past that count would hold no unit, so the split would have fewer folds than the record states |
| a missing data column, or an empty `baseline` | the container names the missing column; the hazard and treatment models need at least one covariate |
| `n_folds` (cross-fitted) or `learner_folds` not an integer of at least 2; `g_bounds` other than `"auto"` or a number strictly between 0 and 1; `tilt` other than `"all"` or `"factual"`; `step_size` not positive and finite; `tol` not `None` and not positive; a `max_iter` that is not a non-negative integer; an empty `hazard_library` or `censoring_library` | each is a setting with no meaning there; `None` takes the default library, and `max_iter=0` returns the initial estimate untargeted |

The rows on an arm's first event of a cause, on an arm's follow-up, on an infinite jump, on an
underflowing received-arm survival, on a non-finite initial curve, on a library with no
finite cross-validated loss, on a sample with no event or an empty arm, on the fold count, on
a missing column and on a text or category covariate read the drawn data, not the request, so they
raise `DataError` before any nuisance is fitted, and a repeated-sampling study records such
a draw as a lost replicate. The withheld bootstrap warns and returns the fit, and `n_bootstrap=`,
`bootstrap_interval=`, an empty `baseline` or a setting in the last row set wrongly raises
`ValueError` (at construction, or at fit for `baseline`). The other rows raise
`CapabilityError`; a mixed hazard library does so at fit, when its selection runs.

## Evidence

The registered study [continuous-time survival TMLE](method-evidence/continuous-time-survival.md)
gates the default cross-fitted fit at n = 1,000 on one law with two causes, at the median and the
upper quartile of the observed event times. An estimate reads `supported` when its fit matches
that configuration: cross-fitted (see below for in-sample fits), the default settings, two causes (see below for one and three), a risk or a
risk difference, at a time by which 40% to 85% of the observed events of any cause have happened
(`cleverly.survival.result.continuous_survival_support`), and the two floors of the switched-variance
study below. Its record was regenerated under the switched default and the window fit: all 12 primary rows pass, with
coverage 0.942 to 0.953 and SE ratio 0.993 to 1.032 over 7,600 fits, and the six property cells
pass. At the lower quartile it covered 0.933 to 0.960, but an estimate at a time that early reads
experimental because the switched-variance study's first-quartile rows do not all pass. The time
condition is calibrated on this one law and does not read how many events each arm and cause has.

The registered study [continuous-time survival restricted means and risk
ratios](method-evidence/continuous-survival-functionals.md) gates the same configuration with
`restricted_horizons=(2.32,)`, the upper quartile and last target time: the risks and risk
differences of that fit, whose extra targets move them, the log risk ratios at the median and
upper quartile, and the RMTL of each arm and cause, the RMST of each arm and their differences
at $\tau$. Its record was regenerated under the switched default interval and the window fit. All
25 rows pass, with coverage 0.939 to 0.954, and the RMST difference meets the calibration bands
(coverage 0.947, SE ratio 0.997). A fit with one restricted horizon at or before
its last target time reads `supported` under the conditions above with at least 1,000 units
(`FUNCTIONALS_N`), the one size that study ran, and its restricted means read
`supported` only at a $\tau$ by which 67% to 85% of the observed events have happened
(`RESTRICTED_EVENT_SHARE`). The measured $\tau$ sits at about 75%, and a restricted mean at an
earlier $\tau$ weights the sparse early times, where the risks' standard error ran low, more
heavily.

A fit with several restricted horizons, or one past its last target time, whose grid
the walk then extends, reads experimental for every estimate: only the exact-law tests below
measure that extension. The risk ratio of a fit without restricted means, an odds ratio, the
survival view, a smooth contrast and the band read experimental. A risk-only walk on the
study's draws left the RMTL score above the cutoff in 24% to 51% of fits but was unbiased on
this law, so the claim that a restricted mean must be targeted rests on the score test below.

The registered study [continuous-time survival switched
variance](method-evidence/continuous-survival-variance.md) ships the switched variance as the
default: it passes its ship rule with 20 rows improved and none harmed, and every gated row of its
four gated cells passes at 6,000 replicates.

The switched-variance study sets three floors. A risk or risk difference whose `variance_rel_sd`
lies above 0.246 (`MEASURED_REL_SD`) reads experimental. The share floor stays at 0.40, because
not every first-quartile row passed. The study's gated 500-unit cell, which fits no restricted
horizon, passed every row, so a risk or risk difference of a fit without restricted horizons
needs 500 units (`MEASURED_N`), not the 1,000 the first study gated, and a fit with restricted
horizons keeps 1,000. A supported risk or risk difference names this study in its evidence beside
the study that measured its configuration.

An in-sample fit (`cross_fit=False`) is measured by this study's gated in-sample cell, the base
law with two causes and no restricted horizon at n = 1,000, where every primary row passed with
coverage 0.938 to 0.950 and SE ratio 0.954 to 1.002. Its risks and risk differences read
`supported` under the conditions above with two causes, no restricted horizon and at least 1,000
units (`IN_SAMPLE_N`), and name this study alone. An in-sample fit with fewer units, with one or
three causes, or with a restricted horizon reads experimental, since the other studies gate
cross-fitted fits.

The registered study [continuous-time survival with one and three
causes](method-evidence/continuous-survival-causes.md) fits the default cross-fitted
configuration at n = 1,000 on two laws built from the registered one: one cause, its cause-2
hazard removed, and three causes, with a third hazard
$h_3 = \exp(-2.5 + 0.5 X_1 + 0.5 X_3 + 0.5 Z)$, constant in time, added. It gates every risk and
risk difference at each law's median and upper quartile. All 24 rows pass over 7,200 fits per
law, with coverage 0.951 to 0.956 for one cause and 0.932 to 0.959 for three. Its 15 property
cells pass: a calibration cell per law with the shrunk-SE and noise controls, and per law, on
1,600 draws, the doubly robust cell with wrong hazards and the right propensity beside two
controls on the same draws, the initial plug-in and the factual tilt, each of which stays biased.

A fit with one cause or with three (`MEASURED_CAUSES`) therefore reads `supported` under the
conditions above with at least 1,000 units (`CAUSES_N`), since the 500-unit floor was measured
with two causes, and names that study in place of the two-cause one. A fit with one or three
causes and a restricted horizon reads experimental, because the functionals study measures two
causes only. No study measures four or more causes, so such a fit always reads experimental.

`tests/unit/test_continuous_survival.py` checks the influence curve
against the Gateaux derivative of an exact law, the path and the stopping rule, and a mutation
control for each censoring, survival and tilting term. `tests/unit/test_continuous_survival_functionals.py`
checks the restricted mean's curve against the Gateaux derivative of the same law and the weighted
direction against a sum over grid points, with the term $W(u) F_j(u)$ dropped as a mutation. It
also checks that the walk removes the bias of a restricted mean under a wrong hazard, and that a
restricted mean left out of the direction stays unsolved and biased.
`tests/unit/test_continuous_survival_variance.py` checks the predictable-variation covariance
against the influence curve's on an exact law, the switch on both sides of its threshold, and the
derived estimates against the stored ones.
`tests/unit/test_continuous_survival_causes.py` builds an exact law with any number of causes and
checks, with one cause and with three, the influence curve against the Gateaux derivative, the
predictable-variation covariance against the influence curve's, and that the walk from hazards
that ignore the covariate reaches the truth with the incidences and the survival adding to one.
It also checks that the log-likelihood's path derivative along the walk's direction equals the
score norm. With three causes the exact law's all-cause hazard varies with the covariate, so the
fit that ignores the covariate has the wrong survival and the term of the direction that every
cause shares does not vanish from the score. Its mutations freeze the third cause's tilt,
drop the third cause from the survival, from the multinomial cross term or from the term of the
direction that every cause shares, drop the one-cause square $d\Lambda^2$, and tilt only the
received arm; each breaks its identity or keeps the bias. Reading the targets in cause-major
order moves the curve off the Gateaux derivative.

The registered study [continuous-time survival full-refit
bootstrap](method-evidence/continuous-survival-bootstrap.md) gates the in-sample fit's percentile
interval at n = 1,000 with 500 refits, and its 12 rows pass; the [cross-fitted
record](method-evidence/continuous-survival-bootstrap-cross-fitted.md) reports the default fit's
interval with no verdict. The percentile, BCa and band still
read experimental, for the reasons given in [The full-refit bootstrap](#the-full-refit-bootstrap):
the in-sample label waits on a first-hand reading of the bootstrap delta method's conditions, the
cross-fitted fit has no theorem, and no study measures the band.

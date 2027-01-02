# Longitudinal TMLE

## What this solves

Treatment is given more than once, and what happens between the doses matters. A patient's lab
value at month three both responds to the first dose and decides the second. Adjusting for that lab
value blocks the confounding of the second dose and also blocks part of the first dose's effect.
Not adjusting for it leaves the second dose confounded. No single regression can do both.

This is time-varying confounding, and it is the reason a longitudinal question is not a
point-treatment question with more columns. Longitudinal TMLE estimates the mean outcome under a
treatment plan followed at every node, by iterating a regression backward through the nodes.

| your situation | what this method buys | what it costs |
| --- | --- | --- |
| repeated treatment with time-varying confounders | the mean outcome under a plan, identified by the g-formula and estimated as a plug-in | one regression per node per regimen, and positivity is now a statement about a *cumulative* product |
| units drop out over time | censoring enters the same cumulative product as treatment, and each node's regression uses only its uncensored followers | a censoring model per node |
| the plan depends on the history | fixed, rowwise dynamic rules receive the history available at their node, and no static plan can express them | the fixed rule is part of the estimand. A rule learned from the same sample needs additional inference; [learned regimens](#learned-regimens) give it for binary rules at two or more nodes |
| the plan draws the arm at random | a known policy $q_t(a \mid H_t)$ at a node, with the integrated influence curve | the policy is part of the estimand and must be fixed before the fit |
| you want a survival curve | the same recursion, seeded at the horizon, reports cumulative risk at each horizon you name | each horizon is its own backward pass. The cost is quadratic in the node count |
| you want a survival curve that never decreases | `survival_model="hazard", targeting="one_step"` reads every horizon from one set of targeted hazards. `isotonic=True` projects any curve onto a non-decreasing one | the hazard model takes one baseline treatment held over the nodes or [a categorical treatment at several nodes](#a-treatment-at-several-nodes-on-the-hazard-path), and needs `targeting="one_step"` when a covariate is measured after baseline. A projected level has a valid pointwise interval only where the true curve strictly increases |
| several causes of failure compete | cause-specific cumulative incidence, with the competing causes left alone | that is a *total* effect. Eliminating the competing event is a different question, and is refused by name |
| you want the effects summarised across regimens | a working model over regimen and horizon cells | see [MSM projections](msm-projections.md) |

Reach for [point-treatment TMLE](point-treatment-tmle.md) when the exposure is measured once.
Reach for [`IPSI`](#incremental-interventions-over-time) when the plan multiplies each node's odds of
treatment.
Reach for [`SequentialGComputation` and `SequentialIPW`](sequential-baselines.md) for the
plug-in and weighting baselines of the same target. Their intervals hold only under correctly
specified `GLM` models.
Reach for [`ParametricGFormula`](parametric-gformula.md) for the forward-simulation form of the same
target and for a fixed or rule-set continuous dose. Its interval holds only under correctly specified models.

DR-TMLE has a survival derivation, through `SurvivalDRTMLE`, for one binary baseline treatment,
baseline covariates, one event type and right censoring
([DR-TMLE: time-to-event outcomes](dr-tmle/theorem.md#time-to-event-outcomes)), and none for a
treatment at several nodes. Collaborative TMLE has one for the risk curve of a binary
baseline treatment under right censoring, through `SurvivalCTMLE`
([collaborative TMLE: time-to-event outcomes](collaborative-tmle.md#time-to-event-outcomes)), and
none for a treatment at several nodes. `available_methods()` says which applies before any model is
fitted.

A worked applied analysis is in the
[sequential pricing tutorial](../examples/sequential-pricing.ipynb). It runs two single
regressions of the same data as controls. One omits the engagement and one holds it fixed, and both
miss the policy effect.
[Readmission when death can come first](../examples/longitudinal-survival.ipynb) is the companion tutorial for
the event-process extensions below.

## The algorithm as implemented

### End-of-study regimen means

Let $L_t$ be the time-varying history, $A_t$ the treatment, $C_t$ the censoring indicator, and $Y$
the final outcome. For a regimen $g^*$, sequential regression works backward from $Q_{T+1}=Y$:

$$
Q_t(h_t)=E\{Q_{t+1}(H_{t+1})\mid H_t=h_t,\ A_t\sim g_t^*,\ C_t=0\}.
$$

The target is $\psi_{g^*}=E\{Q_0(W)\}$. Its efficient influence function is a telescoping sum

$$
D(P)(O)=\sum_{t=0}^{T} H_t(P)(O)\{Q_{t+1}(O)-Q_t(O)\} + Q_0(W)-\psi_{g^*},
$$

where $H_t$ is the cumulative product of the regimen-to-observed treatment and uncensoring density
ratios through node $t$.

Each regression is fitted on the units that followed the plan and stayed under observation through
$t$. It predicts for those that did so through $t-1$, which are *exactly* the units the previous
step is fitted on. That is what makes the recursion close, and a test asserts the two masks are the
same set rather than leaving it to be read off a paragraph.

The untargeted substitution estimator does not generally solve the efficient influence-curve
equation. `LTMLE` therefore gives each node a loss-weighted logistic intercept submodel,

$$
\operatorname{logit} Q_t(\epsilon) = \operatorname{logit} Q_t + \epsilon ,
$$

fitted with loss weight $H_t$. Its score is the $t$-th term of the sum above, so solving all $T$ of
them makes the fit solve $P_n D = 0$. The recursion carries the **targeted** prediction forward,
not the initial one, so a residual left by one node is regressed away by the next instead of
accumulating.

Bang and Robins (2005) supplies the sequential-regression foundation. Van der Laan and Gruber
(2012) gives longitudinal TMLE for multiple intervention points. Chaffee and van der Laan (2012)
covers fixed rowwise dynamic rules. See the
[longitudinal references](../references.md#longitudinal-survival-and-marginal-structural-models).
Implementation:
[`longitudinal/sequential.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/longitudinal/sequential.py),
[`longitudinal/regimen.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/longitudinal/regimen.py),
and
[`longitudinal/estimator.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/longitudinal/estimator.py).

### Finite-sample choices that are part of the algorithm

Four choices are algorithm rather than notation. Each one changes the finite-sample answer, and no
exact law can see any of them, because every fluctuation coefficient is zero at the truth.

| choice | what `cleverly` does | what the alternative would be |
| --- | --- | --- |
| where the bound is applied | the raw treatment and censoring factors are multiplied first, and each cumulative prefix is then truncated | bounding each factor before multiplication, which is a different regularisation |
| where the loss weight sits | $H_t$ is the loss weight of the logistic submodel | putting $H_t$ in the submodel instead, which solves the same score along a different path |
| what the recursion carries | the targeted prediction | the initial prediction, which accumulates residuals |
| how a categorical node is read | one probability per declared level, selected by the raw label assigned on that row | a binary complement shortcut, which is wrong above two arms |

Each node owns its own level set and dense encoding, so labels and level counts may differ over
time. History designs contain the dense codes. Plans, settings, and errors retain your labels.
Every mechanism training fold must contain every observed level. A missing level is refused before
fitting, because probability-column alignment cannot identify an arm that is absent from that
training law.

The split reads no treatment, so it cannot deliver that property. The fit checks the realized draw
instead. `preflight_mechanism_support` runs once, over every node, before the first learner. It
checks the first node at any level count under cross-fitting, and a later node from three levels
up.

`g_bounds` defaults to `"auto"`, which resolves once per fit to the lower-only pair
$(\min(0.01,\, 5/(\sqrt{n}\log n)),\ 1)$, with $n$ the Kish effective sample size of the whole
data, before any fold split. The rate is the sample-size-based truncation rule of Gruber et al.
(2022, *Am J Epidemiol* 191(9):1640-1651, section "A sample-size-based truncation strategy",
p. 1642), the point-treatment default of R `tmle` 2.1.1. That paper's scope is a marginal
point-treatment effect, and its $n$ is the plain sample size, or the number of observed outcomes
when outcomes are missing. Resolving at the Kish effective size of the observation weights is this
package's extension and is not in the paper. A censored panel resolves at the effective size of all
its units, not at the count of observed outcomes the paper would use.

Use on a cumulative path probability is an extrapolation with no published rule behind it. The
paper states that longitudinal use needs the constant tuned separately, and it gives no theorem
for TMLE, nor for a cumulative $g$. R `ltmle` keeps the fixed `gbounds = c(0.01, 1)` on the
cumulative probability. The two terms cross at an effective size of 3,702.8, so up to 3,702
`"auto"` is exactly R `ltmle`'s default, and above it no R comparator exists.

The gated [rate-based cumulative bound study](method-evidence/cumulative-bound-rate.md) checks
the rule on one five-node law family, for `LTMLE` and `SDR`, with no comparator. At 32,000 rows `"auto"` meets
the coverage and SE-ratio lines that `(0.01, 1)` fails, at 8,000 it is non-inferior to
`(0.01, 1)`, and where no scored cumulative probability falls below 0.01 the two agree bit for
bit. The study does not derive the constant, its intervals under-cover at 2,000 rows, and an
interval it shows is one the status did not flag, not one the study validated.

The settings line prints the rule and the pair, for example `auto -> [0.008, 1]`, and every later use (`refit`, the bootstrap replicates, the
truncation curve's fitted entry, derived contrasts) reads that resolved pair, never the rule.
`result.config.g_bounds` holds the resolved pair and `result.config.g_bounds_spec` holds `"auto"`
or the pair passed.

The shrinking bound removes the truncation bias and the omitted term
$(1 - g/g_b)(Q^* - Q_0)$ on the clipped rows only under **strict cumulative positivity**: once the
bound plus the error of the fitted mechanism falls below the smallest cumulative probability with
positive mass. A law with no such floor stays in the binding regime at any realistic $n$, and the
weights the bound admits grow with $n$. The rule makes no interval doubly robust: under a wrong
outcome regression the plug-in curve is valid only if the mechanism converges fast enough, which
the rule does not ensure. The constant 5 was tuned by simulation for unstabilized IPW of a marginal
point-treatment effect (Gruber et al. 2022, Web Appendix 3), and whether it should depend on the
number of nodes has no theory either way. A cumulative probability falling
below the bound does not by itself prove a node-level positivity failure, and clipping can replace
every scored row and make the clever covariate constant.
`res.diagnostics.support().to_frame()["share_truncated"]` reports the effect per regimen and node.

An `LTMLE` or `SDR` estimate takes the withheld status `"truncated_cumulative_plugin"` in two
cases. In the first, under any bound, its bound ratio is below 0.95 and its omission reach is at
least 0.65. In the second, under `"auto"`, a regimen it reads admits a cumulative probability below
0.01 and a few rows carry the influence curve (relative SD of the variance above 0.125). The
estimate then reports no interval, p-value or standard error, and the plug-in standard error stays
as a diagnostic. A contrast has a ratio and a reach of its own and also takes the status when either
regimen does.

**The bound ratio.** Let $g_t$ be the fitted cumulative probability at node $t$,
$g_{b,t}$ its bounded value and $e_t = Q^*_{t+1} - Q^*_t$ the residual. The bound removes from the
influence curve $D_b$ the *omitted curve*

$$O = \sum_t I_t\, e_t \left(\frac{1}{g_t} - \frac{1}{g_{b,t}}\right),$$

which is 0 off the clipped rows. $D_b + O$ is the curve at the unclipped weights with the same
residuals. When the mechanism is right, the mean $\bar O$ estimates minus the bias
$(1 - g/g_b)(Q^* - Q_0)$ that the clipping leaves, and $D_b + O$ has the variance that it hides. The
bound ratio compares the reported standard error with the error at the unclipped weights:

$$R = \frac{\widehat{SE}(D_b)}{\sqrt{\widehat{SE}(D_b + O)^2 + \bar O^2}}.$$

The standard errors read cluster sums when the fit has clusters. `estimate.bound_ratio` holds $R$,
1 where no scored row is clipped, and `estimate.omitted_curve` holds $O$. A derived contrast or
ratio combines the omitted curves of its inputs by its gradient and gets its own $R$. The cut follows
from the absolute coverage line of 0.935 in the study above: whether the shortfall is all variance or
all bias, an interval at $R = 0.95$ covers 0.937 under a normal limit, and 0.94 would give 0.9346.

**The omission reach.** The ratio is noisy where few followers are clipped: two rows with large raw
weights can put it at 0.5 although the bound hides nearly nothing. So a low ratio withholds an
interval only when the clipped part of the population is also large enough to hide an error that
matters. For a static or rule plan the bound leaves the error $\sum_t E[v_t (Q^*_t - Q_{0,t})]$ with

$$0 \le v_t \le \frac{I_{t-1}}{g_{b,t-1}}\left(1 - \frac{g_t}{g_{b,t}}\right).$$

The mean of the right-hand side over the rows at risk is the clipped mass $m_t$. It reads the
probability of the plan's arm whether or not the row took it, so it needs no follower. At a
stochastic policy node it is a mean over the arms by the policy's density, with the retention
predicted at each arm. The error $Q^*_t - Q_{0,t}$ adds up over node $t$ and the later nodes. Nobody
sees it, and the size $s_t$ of the residuals stands in for it. The reach is

$$C = \frac{1}{\widehat{SE}(D_b)} \sum_t m_t \sum_{k \ge t} s_k.$$

$s_t$ is the largest of four root mean squares of $e_t$:

- over the followers, by their bounded weight
- over the clipped followers with a positive raw probability, by the weight that the bound takes
  from them
- over the followers with a raw probability of 0
- over all clipped followers.

On a hazard fit $\sum_{k \ge t} s_k$ is 1, the largest error of a risk.

`estimate.omission_reach` holds $C$, and `estimate.omission_error` the sum before the division, on
the scale of the estimate. A derived contrast adds the errors of its inputs with the absolute slopes
and divides by its own standard error. A repeated fit reports the ratio and the
reach of one draw: of the draws that the rule withholds, the one with the smallest ratio.

An error of $x$ standard errors with a right standard error covers 0.90 at $x = 0.652$, which sets
the cut of 0.65. A mean squared residual holds the outcome's own variance too. So an error no larger
than the outcome's standard deviation is at most 0.46 standard errors at the cut, which covers 0.925.

The reach has no definition on some fits, and the ratio then decides alone (`omission_reach` is
`inf`):

- a separable effect
- a continuous dose, a modified treatment policy, an odds tilt or `ratio_trim=`
- a stochastic policy with a censoring model that is pooled over time or declared by the user
- a fit whose upper bound clips a row at risk.

**What a shown interval promises.** With a ratio of at least 0.95 it covers about as the fit without
a bound does. With a lower ratio and a small reach it can cover about 0.90. In simulations with a
wrong outcome model it covered 0.80 to 0.87 where a dozen or fewer followers, or clusters, carry the
clipped weight. The gated study of
[intervals that a cumulative bound makes too narrow](method-evidence/cumulative-bound-omission.md)
checks both parts of the rule on simulated laws. On its law built against the reach the intervals
that a small reach keeps cover 0.917, and the unclipped fit covers 0.958 on the same draws.

The number of clipped rows does not decide. A cell of 0.1% of the followers with a probability far
below the bound can hold most of the variance, and a bound just above the probabilities of half the
followers leaves almost nothing out.

A learner that saw no unit take an arm in some cell of its training rows can predict exactly 0
there, and a held-out unit of the cell can still take the arm. Its unclipped weight does not exist,
so nothing measures what the bound left out, and $R$ is 0 for each estimate that reads the unit. The
reach then decides.
Cell means, trees and nearest neighbours predict 0 in this way. An unpenalized logistic regression
with a term for each cell predicts a tiny number in its place, which also gives an $R$ near 0.

A lower bound does not help here. Fewer strata, larger leaves or a smoother learner for the treatment
and the censoring do.

The rule has three limits. The ratio reads followers, so a clipped cell that holds almost none is
invisible to it, and the unclipped fit misses there as well. The rule needs a consistent mechanism. With
a parametric outcome model that borrows from other rows, $D_b + O$ is wider than the true error, so
the rule can withhold an interval that would cover. On a cap tuned to the population, the
derivative term of the curve stays at the bounded mechanism.

[Inference status](inference.md) holds the record, and [F33](../roadmap.md#f33-other-intervention-and-design-compositions) reopens it with a
bound-selection rule that carries interval theory. [Working-model coefficients](msm-projections.md#cumulative-clipping) use the joint rule alone,
including under automatic bounds. `SurvivalCTMLE` and
`SurvivalDRTMLE` with its drift correction do not read this status. `SurvivalDRTMLE(guard=())`
runs hazard `LTMLE` and reads it.

`share_truncated` reads the followers only, and a node-level positivity failure hides from them:
a unit follows a plan by taking an arm it was likely to take, so the units whose plan arm is
nearly impossible are the ones that stop following.

The column `share_at_risk_below_bound` reads
every unit at risk at the node instead, as the point family's positivity check reads every unit.
That is a unit observed at the node that followed the plan through the node before, and on a
survival outcome one still free of the event. It reports
the share of them whose node factor is below a threshold: the probability of the plan's own arm,
or of staying uncensored after it, whichever share is larger. Neither factor is divided out of the
cumulative product, so an exact zero is counted. A depth-driven cumulative below the bound does not
raise it.

At a categorical node with a [known policy](#known-stochastic-policies) or a modified treatment
policy the plan has no single arm. There the treatment share is the mean over the units at risk of
$\sum_a q_t(a \mid H_t)\, 1\{g_t(a \mid H_t) < \text{threshold}\}$, the part of the policy's draws that
go to a level with a small probability. It is the share above when $q_t$ puts all its mass on one
level. Odds tilts, continuous nodes and mixed nodes are not read.

The threshold is the larger of a lower limit and $5/(\sqrt{n}\log n)$, the automatic bound the
point family's warning reads, with $n$ the Kish effective sample size, the number of units when the
weights are constant. The lower limit is 0.01 under `g_bounds="auto"`, so the warning does not
loosen as the bound shrinks, and the explicit lower limit otherwise.

A hazard fit scores only the followers at each node, so there the check reads the panel's rows at
risk, `LongitudinalData.at_risk(plan, t)`, and the factors at the plan's label, which multiply to
the cumulative the fit divides by. Through a stochastic policy node a row follows the plan when the
policy can draw its observed arm, and through a modified treatment policy node every row with a
treatment there follows. Both hazard engines read this off the plan's own `Plan.support` and
store it on the fit (`RegimenFit.at_risk_support`).
`SurvivalCTMLE` reads its full-set candidate for this check
(`LongitudinalRepeat.at_risk_mechanism`), as
[Time-to-event outcomes](collaborative-tmle.md#time-to-event-outcomes) states.
`tests/unit/test_longitudinal_at_risk_positivity.py` pins each count by hand on declared and
separated laws, with mutations that read the followers, every row or the observed arm, and with
policy witnesses that fail when the ratio numerator replaces the plan's support.

A separable run fits every regimen, its static arms included, on the observed arm, so the check
reads the rows of each treatment level the target uses (`RegimenFit.at_risk_levels`) from that
level's static plan, and reports the larger share. A plan with two levels thus warns when either
arm is nearly impossible. That is the treatment and censoring part of the separable positivity
condition of Stensrud et al. (2022). Its cross-arm condition on the hazard of $Y$ at $a_Y$, their
positivity (7), is a refusal, as [Separable effects](#separable-effects) states.

The automatic term matters for a penalized logistic fit, which floors a separated arm's
probability just above the fixed 0.01: about 0.012 for scikit-learn's default on a
deterministic node of 2,000 units. The limit alone would miss it.

Above 5% at any node the fit raises one `PositivityWarning`
naming the plan, the node and whether the factor was estimated or declared, and `assess()` marks
the support check for attention. On a repeated fit the share is the largest over the draws. The
share is unweighted and noisy on a small at-risk set. It is `nan` at a tilt node, at a continuous or
mixed node, and on a fit with neither a backward recursion nor a hazard fit, which the check does not cover.

A bound narrower than `(0.01, 1.0)` makes a fit experimental when its cumulative product holds an estimated
factor that the bound reaches: no longitudinal study ran a narrower bound, and a bound inside the
range of the true cumulative probability leaves a first-order remainder that the interval does not
include. A bound at least as wide, such as a lower bound below `0.01` or any pair `"auto"` resolves to, keeps the label. `SequentialGComputation` and `ParametricGFormula`,
whose bound moves diagnostics only, a direct representer, and a fit whose every factor is declared
known keep it at any bound.

An estimate that reads a regimen few rows follow through every time takes the `sparse_arm_plugin`
label and keeps its interval. The count is the Kish count of the followers' weights $w/\prod g$
at the final node, the smallest over the regimens the estimate reads and the draws, against
`ARM_SUPPORT_FLOOR` (20) with or without cross-fitting. The leverage factor of the point-treatment
fit is not applied to a regimen mean, because it is not derived for a sequential recursion ([arm
leverage correction](inference.md#arm-leverage-correction)). A coefficient of a working model (`msm=`)
does carry a [leverage correction](inference.md#leverage-of-a-projection-coefficient), derived for
the solved scores of each node, and a reference for the rows or clusters that decide it. It has no
interval when those rows [show one outcome value](inference.md#rows-of-one-outcome-value) at too much of its variance.

You choose and validate the nuisance learners for your data. A support label does not certify
them. The [learner checks](nuisance-learners.md#checks-of-one-fits-learners) help locate errors
in the sequence of regressions and treatment or censoring probabilities.

`res.diagnostics.learners()` reads each node's treatment, censoring and regression models
through their effect on the estimate: per-node calibration slopes, the history test of each
binary or categorical node mechanism, the coverage and balance checks of a continuous node, and
share refits that keep whole units across nodes. The "Longitudinal learner checks" part of
[refutation operations](validation-methods.md#refutation-operations) gives each check's
remainder, conditions and refusals.

`res.diagnostics.truncation_curve(bounds=...)` repeats this finite-sample choice over an explicit
grid. A scalar `b` resolves to the cumulative lower-only pair `(b, 1)`. An explicit
`(lower, upper)` pair keeps both limits. It never uses the point-treatment scalar convention
`(b, 1 - b)`.

Each grid point keeps the fitted treatment and censoring predictions fixed. It recomputes their
bounded cumulative prefixes and reruns the complete backward recursion. It refits every
bound-dependent outcome or pseudo-outcome regression and every targeting update. Reusing an
earlier-node prediction would change the next regression's response and is outside this contract.

The result is a descriptive ordinary LTMLE point estimate at each fixed bound. It changes the
finite-sample estimator, not the causal estimand. It provides no standard error, interval,
preferred bound, selection correction, or positivity verdict. The
[source audit](../references.md#longitudinal-survival-and-marginal-structural-models) records the
algorithm provenance and the boundary of that claim.

This replay keeps the realized data, resolved plans, folds, weights, clusters, and parameter
structure fixed. A clustered replay keeps the whole-cluster folds of its fit, and its variance
stays cluster-summed.

A cross-fitted replay rebuilds the out-of-fold mechanism pair at each bound. The pooled
fluctuation divides by that pair alone, and the untargeted fold regressions read no mechanism. The
result must retain a replay recipe, and that
recipe's outcome and pseudo-outcome learners must be cloneable.
[Replay-only unavailability](scope-and-refusals.md#replay-only-unavailability) states the
`random_state` rule each learner must satisfy, and lists every code that makes the operation
unavailable. [Truncation stability](validation-methods.md#truncation-stability) holds the frame
schema and the score-cell counting rules.

Before evaluating the requested grid, replay at the fitted pair must reproduce every retained
estimate, regimen fit, and MSM fit exactly. This preflight also runs when the grid omits that pair.
A mismatch makes the operation unavailable instead of reporting a different fitted procedure.

### The outcome floor over time

`alpha="auto"` (`submodel_alpha` on a study method) resolves the interval of each solve by the rule of
[the point-treatment outcome floor](point-treatment-tmle.md#the-outcome-floor), whose formula $r(y)$, cap,
solution test and few-event label apply here. This section states what differs.

**Backward recursion.** Each node's fluctuation resolves its own interval. A group is the followers of
one regimen at that node, a stochastic policy's followers weighted by the probability that the policy draws
the observed path, and each of these within a baseline stratum of the target or a level of a working model's
modifier. The clip touches the start alone. A `prefix` pooled fit keeps the fixed pair at 0.9995.

**Hazard walks.** The walk resolves one interval per reported horizon. The rows of a group are its
person-visits up to that horizon, so a rare early risk sets its own floor. The one-step walk serves
every horizon together and takes the lowest floor and the highest ceiling. The floor is the smallest $r(y)$ over the groups
and causes. The ceiling uses only the first term of the minimum. A rare hazard has small
residuals, so the second term would move the ceiling toward one in almost every fit, where a walk that
overshoots finds a false root.

The walks clip after every step at every setting. They also refuse a step that takes the loss above that of
the initial hazards by more than 0.1%, or 5% with a bounded node ([targeting the hazards](#hazard-based-survival-targeting)). Both
algorithms apply the check, also under a fixed number. A bounded step without a search
(`step_bound=`, `step_search=False`) is taken whole and has no check. With a bounded node, the maximum-likelihood
fallback of the per-horizon walk has no check either.

With a covariate after baseline, the interval of a cross-fitted pass reads the events of every follower, held
out or not. It is one scalar per node and no learner reads it.

**The few-event label.** An estimate takes the label of every solve it reads, in any draw of a repeated fit:

- The backward recursion solves each regimen, cause and horizon by itself. A risk or mean reads its own
  solves, and a contrast reads those of both regimens.
- With `isotonic=True` a level reads every horizon of its curve, because the projection averages them.
- A per-horizon hazard walk is one solve over every regimen and cause at that horizon, and a one-step walk is
  one solve over all horizons too. Few events in one group label every estimate that reads the walk.
- With a covariate after baseline, one hazard pass serves every cause and horizon of a regimen. A
  [separable-effects](#separable-effects) fit shares one record over all its estimates.
- A working model takes one label for all its coefficients, and a band reads every estimate of the fit.

### Targeting options at each node

`LTMLE` accepts the four targeting options of [point-treatment TMLE](point-treatment-tmle.md#stopping-rules-step-bound-and-best-iterate):
`stopping=`, `step_bound=`, `step_search=` and `iterate=`. Set them on `LTMLE`, or through
`Targeting` on a longitudinal `TMLEMethod`. Each default runs the shipped node solver unchanged.
The solver applies the options at each node of each regimen.

| item | rule |
| --- | --- |
| units $n_u$ | the clusters with positive observation weight when `cluster=` is set, else the positive-weight rows. Nonfollowers contribute zero to the score but still count if their observation weight is positive. This applies to hazard walks too |
| `msm=` | one stacked solve over the regimen cells. The unit codes are tiled, so a subject counts once across its cells. The steps, norms and rules of a node are read in the scale of its own design, so they do not depend on how the basis is coded ([columns the user codes](point-treatment-tmle.md#columns-the-user-codes)) |
| cross-fitting | the pooled targeting pass applies the options once over every fold |
| repeated outcomes | each horizon applies the options at its own nodes |
| long panels | the same node solver, so each node applies them |
| the one-column node | the node with one clever covariate. Under `step_bound=` its direction is $\operatorname{sign}(s)$ |
| `survival_model="hazard"` | applies `stopping=` and `iterate=` under either algorithm, and `step_bound=` under `targeting="iterative"`. See "Targeting rules on the hazard walk" under [hazard-based survival targeting](#hazard-based-survival-targeting) |
| `fluctuation=` | not a longitudinal setting. `LTMLE` takes no `fluctuation=` keyword, and a longitudinal `TMLEMethod` refuses `Targeting(fluctuation="linear")` as a point-treatment option |
| truncation replay | the replay recipe repeats the options, so a replay reruns the same node solve |

A fit under a declared rule prints a `stopping_rule` note in `res.summary()`: the largest score
remainder in standard errors. Each Wald interval and band adds the remainder of its own quantity
to its half-width, and the bootstrap is refused
("The interval under a declared rule" in [stopping rules](point-treatment-tmle.md#stopping-rules-step-bound-and-best-iterate)).
A level reads the remainder of its hazard walk or node fluctuations, and a contrast the mean of its
own curve, which carries both regimens' remainders. When a node misses its
rule, a `score_unsolved` warning names each node over its threshold once for each stacked solve. A
`LongitudinalResult` has no `score_check()`, so the summary note is its report.

A targeting `TMLE` fit whose node walk leaves a score unsolved reads experimental and keeps its
row. Under the default rule a row of `diagnostics.score_equations()` is unsolved when its
relative score exceeds the report's tolerance, 0.001 (not the solver's `tol=`); under a declared
rule, when its rule ratio exceeds one. The reason names the unsolved nodes, for example a
`step_bound=` too short to finish within `max_iter`. One verdict covers every draw of a
cross-fitted or repeated fit, and the band, the contrasts and the bootstrap interval carry it. A
truncation replay keeps the verdict of the fit it replays.

The label reads the score alone, so it can differ from the report's `passed`. A row passes the
report only when its node also converged and its relative score is at most 0.001. A node that
solved its score but stopped on another criterion (a separated cell, a step failure at a tiny
residual) fails the report and keeps the label, because its fit is the targeted estimator. A fit
that met its declared rule with a relative score above 0.001 fails the report and keeps the label
too, as a point fit under a declared rule is judged by its rule ratio. `tests/unit/test_longitudinal_score_label.py` checks the bounded
fit, the declared-rule exception on the `G55` law and a mutation that drops the verdict.

`tests/unit/test_stopping_rule_longitudinal.py` computes the threshold and the ratio of every node
by hand with `pandas`. It covers a single fold, cross-fitting, survival, competing risks, every
repeated-outcome composition, a long panel, clusters and stacked MSM nodes. The crafted-node
witness uses confident-wrong offsets. The shipped test takes 3 iterations there and the rule takes
1, and the estimates differ by more than $10^{-4}$. Three mutation controls fail the tests. They
drop the cluster code, the span or the MSM tile. `tests/unit/test_step_bound.py` checks every node
against a SciPy walk from the node's own pseudo-outcome. `tests/unit/test_best_iterate.py` covers
the best iterate per node. With `step_bound=` and `iterate="best"`, each stacked iterated-mean
MSM update keeps the step that meets the rule, or the first minimum of the information norm
if none passes. `tests/unit/test_projection_basis.py` checks both nodes of a two-node MSM.

### Node bounds

`LTMLE(node_bounds=)` and `Targeting(node_bounds=)` declare an outcome range for chosen nodes of an
iterated-mean fit. On a fit with `survival_model="hazard"` they bound the cause-specific hazards
instead, as "Bounded hazards" under
[hazard-based survival targeting](#hazard-based-survival-targeting) states.

The value maps a grid time to a pair $(l_t, u_t)$ on the reported outcome scale.
A competing-risk fit takes one such mapping for each cause name. The fit maps the bounds through
the outcome scaler. A node with no entry runs the shipped fit, bit for bit. So do `None`, `{}` and
bounds that equal the outcome range.

| item | rule |
| --- | --- |
| regression | the node regresses $\tilde Y_t = (Y_t - l_t) / (u_t - l_t)$ with `pseudo_learner`. The prediction $p$ is clipped to $[0, 1]$ and maps to $l_t + (u_t - l_t)\,p$ |
| fluctuation | the logistic submodel $\operatorname{logit}\{(Q - l_t)/(u_t - l_t)\} + \epsilon H$ with outcome $\tilde Y_t$, the bounded fluctuation of Gruber and van der Laan (2010), Section 2 and Lemma 1. The targeted prediction stays inside $[l_t, u_t]$ |
| score | the node solves $P_n H (Y_t - Q^*_t) = 0$ over its followers. The reported score is in the units of the $[0, 1]$ outcome scale. It equals $(u_t - l_t)$ times the score of the rescaled problem |
| solver | the shipped node solver runs on the rescaled outcome. So `stopping=`, `step_bound=`, `step_search=` and `iterate=` act as they do at an unbounded node. The threshold of a declared rule stays in outcome units |
| cross-fitting | the fold regressions and the pooled fluctuation of a named node are bounded |
| replay and bootstrap | the replay recipe holds the bounds, so a truncation replay and each bootstrap replicate refit the same bounded nodes |
| jackknife and refitted replicates | each refit of `cluster_variance="jackknife"` or `replicate_variance="refit"` keeps the bounds. If targeting stops short at a bounded node, a `DataWarning` gives the count of matching refits and the first match's bounds in outcome units. [Check sensitivity](inference.md#checking-node-bounds-in-variance-refits) even after convergence if the event proportion is near a bound |
| competing risks | a cause mapping applies to the recursion of that cause only |
| report | `res.summary(detail="full")` prints the declared pairs under Settings. `res.config.node_bounds` holds `(cause, grid time, lower, upper)` |

The score equation has a root only when the weighted mean of $\tilde Y_t$ over the followers lies in
$(0, 1)$. The weight is the observation weight times the clever covariate. That condition says the
weighted mean outcome lies inside $(l_t, u_t)$. Without a root the quasi-likelihood has no
maximiser, and Newton steps run away. The solver checks the condition first. A node that already
equals its one target value, 0 or 1 on the rescaled outcome, has a zero score and skips the check.

When the check fails, the node runs no Newton step. The fit warns with `ConvergenceWarning` and
reports the node as not converged. The node keeps the bounded initial regression. Its fluctuation
has `failure="bound_excludes_data"`, `converged=False` and `n_iter=0`. The warning names the
regimen label, the weighted mean on the reported scale and the declared pair:

```text
the declared node bound at {t!r} excludes the data: the weighted mean outcome of the {arm}
followers at that node, {m:.4g}, lies outside ({l:g}, {u:g}), so no fluctuation inside the bound
solves the score equation. Widen node_bounds at {t!r}.
```

The refusals are in [targeting and fitting option refusals](scope-and-refusals.md#targeting-and-fitting-option-refusals)
(R-i1 to R-i6). A bound that excludes the data is a result and not a refusal.

`tests/unit/test_longitudinal_node_bounds.py` checks the claims on the exact laws of
`tests/discrete_law_longitudinal.py`, `tests/discrete_law_survival.py` and
`tests/discrete_law_competing.py`.

| claim | test |
| --- | --- |
| $Q^*$ lies in $[l_t, u_t]$, and the score is below $10^{-9}$ | `TestBoundedNodesAreExact`, on bounds that bind the saturated regression |
| bounds that hold the truth return it to $10^{-10}$ and leave the regression at the oracle | `check_exact_truth`, for the end-of-study, survival and competing-risk laws |
| the root check and the pinned text | `check_root_check` |
| the unbounded regression leaves the bounds and the estimates differ by more than $10^{-4}$ | `TestBoundsChangeTheFit`, on a finite sample with estimated mechanisms |
| mutation controls: invert the map, apply the bounds of node $t$ at node $t - 1$, skip the root check | `TestMutationControls`. Each mutant fails one of the tests above |

An exact law cannot show the witness. With exact mechanisms the estimate is the truth for any
initial regression, so a bound changes no estimate there. The witness uses a finite sample.

The [node-bounds study](method-evidence/survival-node-bounds.md) measures bounded fits in repeated
samples. It fits a held survival law with five visits, every node bounded and pooled censoring. It
covers the iterated-mean fit and the bounded hazard fit of
[hazard-based survival targeting](#hazard-based-survival-targeting). Its 15 gated cells pass, and
its `survtmle` comparator runs are pending.

### Survival and competing risks

At the horizon the level check uses the event of the reported cause among followers still at risk.

[Readmission when death can come first](../examples/longitudinal-survival.ipynb) works this section applied.

An outcome sequence represents an absorbing event process. **Which population each node's
regression is fitted on is the whole of what changes**, and it is the one thing here that is easy
to get backwards. The recursion is seeded at the horizon with $Q_{k+1}=0$ and carries back

$$
Z_t = Y_t + (1 - Y_t)\,Q^*_{t+1},
$$

fitted on the units at risk *entering* $t$, which means event-free through $t-1$. That is one node
earlier than the censoring factor runs to. A unit that has the event at $t$ **is** in node $t$'s
regression, because it is the observation that the event happened. It is not in node $t+1$'s. So
the identity the end-of-study recursion closed on generalises rather than holds:

```text
at_risk(t + 1) == following(t) & event-free at t
```

For competing risks the pseudo-outcome carried back is

$$
Z_t = \mathbb{1}\{\text{cause } j \text{ at } t\} + \mathbb{1}\{\text{no event at } t\}\,Q^*_{t+1},
$$

a **cause-specific numerator** against an **all-cause survival factor**. A unit that left through a
competing cause contributes a zero and carries nothing forward. It is no more available to have
this cause's event than one that already had it.

`curve(scale="survival")` reports the complement of a risk curve. It mirrors a level interval and
it negates a contrast interval. A fit that declares two or more causes refuses this view, because
one minus a cause-specific incidence is not all-cause survival. A fit that declares one cause
reports the view, because the sum over the causes is that one incidence.

`incidence_total()` sums
the cause-specific influence curves. Each total has its own
[check for missing survival variation](#when-every-follower-has-had-an-event).
A mixed table shows `std_err` on each inferential row and `plugin_std_err` on each withheld
row. A fit without inference reports diagnostic spread alone, and `curve()` renames its
spread columns as `to_frame()` does ([inference status](inference.md#inference-status)).

On a fit with a simultaneous band, `to_frame()` adds the band's limits and label under the prefix
`simultaneous`, and `curve()` adds them under `band`, on the requested view
([the band's columns](inference.md#simultaneous-bands)).

Two vocabularies describe a row of the curve. Each vocabulary gets its own column.

| column | values | what it says |
| --- | --- | --- |
| `scale` | `level`, `difference` | the word `to_frame()` uses for the same idea |
| `view` | `risk`, `survival` | the view the caller requested |
| `estimand` | a parameter name | the name of the quantity the row reports |
| `parameter` | a key of the result | the estimate the row derives from |

On the survival view a level row reports the name `survival_regimen[...]`. The fit holds no
estimate under that name. Read the `parameter` column to get the estimate behind any row.

What does **not** change is the positivity story. Being event-free is part of the history and not
an intervened node, so it enters the *indicator* of the clever covariate and never its denominator.
The cumulative product is still over the $2T$ treatment and censoring factors. The causes share
every nuisance fit and differ only in what is regressed, so $J$ causes cost $J$ backward passes and
one mechanism.

Two reductions pin these as generalisations rather than as second estimators. A fit whose event can
only happen at the last node reproduces the end-of-study fit **bit for bit**. A fit declaring a
single cause reproduces a single-event survival fit **bit for bit**. Stitelman, De Gruttola and van
der Laan (2012) is the survival implementation reference.

### When every follower has had an event

A sum over competing causes can have almost no estimated variance even though each cause
varies. In a saturated cell, the sum of the first-event indicators is one on every failure.
Centring removes that variation. An interior event probability $p$ would still give variance
$p(1-p)$. The data cannot distinguish certainty from a small chance of survival.

For a derived result marked `constant_node_plugin` by this check, read the following note.

> Every observed follower still at risk had an event by the final visit. The spread of this combination can miss variation from people who would remain event-free. Read the point estimate only. An earlier horizon may have survivors.

Check both visits in this example. Each baseline stratum has ten people per treatment.
Everyone following the plan to treat has an event by visit two.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.longitudinal import LTMLE

w, a, i = np.indices((2, 2, 10)).reshape(3, -1)
data = pd.DataFrame({"W": w, "A": a})
for t in (1, 2):
    event = i < np.where(a == 1, 5 * t, 2 * t)
    data[f"P{t}"] = (event & (i % 2 == 0)).astype(int)
    data[f"Q{t}"] = (event & (i % 2 == 1)).astype(int)

fit = LTMLE(
    {"treat": 1, "control": 0},
    horizons=[1, 2],
    n_folds=1,
    outcome_learner=LogisticRegression(random_state=408002),
    pseudo_learner=LinearRegression(),
    treatment_learner=LogisticRegression(random_state=408003),
    random_state=408004,
).fit(data, treatment="A", baseline=["W"], outcome={"P": ["P1", "P2"], "Q": ["Q1", "Q2"]})
table = fit.incidence_total().set_index(["regimen", "time"])
assert np.isfinite(table.loc[("treat", 1), "std_err"])
assert table.loc[("treat", 2), "inference"] == "constant_node_plugin"
assert np.isnan(table.loc[("treat", 2), "std_err"])
```

At visit one the treated group includes survivors. At visit two `plugin_std_err` gives the
diagnostic spread. The row has no public standard error. A fit of a single indicator of
any event makes its own [range check](inference.md#inference-status) and can withhold at
one even where the sum retains inference.

#### The observed range of a combination

The check applies to a derived function with at least two declared causes. Within a complete
fold draw, take each plan's last fitted visit $H$. At each visit through $H$, use the union
over causes of the rows scored by the $H$ fits with nonzero clever covariate, positive
observation weight, uncensored through that visit and event-free before it. Record the first
events by cause and visit, including visits whose risks the fit does not report. A full plan
has at least one such row at $H$ and no survivor there. Simulations and split interventions
without a single follower path do not contribute.

Let $b_{djh}$ be the reported-scale derivative with respect to the incidence of cause $j$
by visit $h$ under plan $d$. Expand differences with opposite signs and use the supplied
gradient or the same central differences as the delta method. A failure at $s$ contributes
$A_d(j,s)=\sum_{h\ge s} b_{djh}$. Treat a sum within $10^{-6}$ times the sum of the
absolute contributions as zero, using contributions before cancellation. A survivor
contributes zero. Let $[l_d,u_d]$ span the observed scores, skipping empty sets.

For a full plan set $g_d=\max(0,l_d,-u_d)$, its distance to survival. Otherwise set $g_d=0$.
With $G=\max_d g_d$ and $W=\sum_d(u_d-l_d)$, withhold when $G>0$ and
$W<(1-10^{-6})G$.

If every input slope is exactly zero, also withhold when the selected
inputs include the last visit for every observed cause of a full plan. For instance, a
large additive constant can erase the numerical increment. An earlier refusal stands.
Neither the point nor its curve changes.

A total has distance one and range zero. Subtracting a control total with failures and survivors
adds a range of one. Subtracting 0.9 times that control total adds only 0.9, so the check can
remove a covering interval. Even one survivor can change the decision. The ranges allow plans
to vary separately even when they share people, so keeping an interval gives no coverage
guarantee. With a small first hazard even a retained restricted-mean interval can miss badly, because one early event can supply the whole observed range.

#### Static hazards and working models

Exclude a full static hazard plan from both distance and range when the
[node supplement](#a-hazard-cell-with-no-event) covers its missing direction. Every seen
cause's terminal level must carry its own unit gradient and positive terminal loading.
Mass-bearing all-event cells must cover every terminal follower for each such cause. Every
positive-weight member of each cell must fail there, including nonfollowers.

A variance
replacement must retain the loading on each input that still reads the level. The exemption
belongs to that plan alone. A dynamic plan, a projection or an iterated mean cannot use it.
An interval for a protected sum may extend above one.

For a working model let $D_{ic}$ be the design row in plan and visit cell $c$, $w_i$ the
observation weight and $h_{ic}$ the projection weight. Differentiating the projection score
gives the row of coefficient derivatives
$w_i h_{ic} D_{ic}(\sum_{i,c} w_i h_{ic} \sigma_{ic} D_{ic}^T D_{ic})^{-1}$.
The inverse-link slope $\sigma$ is one for identity, the fitted mean for log and the mean
times its complement for logit.

Sum the rows within cell, keeping positive and negative
contributions separate for the tolerance. When row loadings are proportional to observation
weights within cell, these are derivatives in the marginal risks. With person-varying designs
or projection weights they describe a common shift in conditional inputs. They need not
reconstruct a coefficient from marginal risks or detect a subgroup total.

You choose the learners and check their performance for your data.
[Assess the fit](../user-guide/assessment.md#run-every-check-at-once) before interpreting a
retained interval. The remaining uncertainty is tracked under
[F31](../roadmap.md#f31-inference-at-a-boundary-node-estimate).

### Eliminated competing events

A competing-risk fit reports each cause's incidence with the other causes left as they are. The
risk under elimination asks a different question: the risk of cause $j$ by node $k$ had the
competing causes been prevented. Young, Stensrud, Tchetgen Tchetgen and Hernán (2020) define it,
their Equation (5), as a controlled direct effect on the cause-specific incidence. Declare the
causes to prevent with the data, `eliminate=["death"]`, on `LongitudinalData.from_frame`,
`from_long_panel`, `from_time_to_event`, `LTMLE.fit`, or the `TimeToEvent`,
`LongitudinalTreatment` and `LongPanel` designs. The estimator keyword `eliminate=` redirects to
these, because the elimination changes what the data's censoring is.

Their Section 5 identifies the risk by treating a prevented event as censoring, and Section 6.1,
Equations (20) to (23), gives the conditions and the g-formula. Within a node the order is
censoring $C_t$, then the prevented cause $D_t$, then the remaining causes $Y_t$, then the
covariates $L_t$. The identified hazard of $Y_t$ is $\lambda_Y/(1 - \lambda_D)$ among units free of
both. Two conditions beyond the competing-risk fit's are needed: no unmeasured common cause of
$D$ and $Y$ given the history, and positivity of remaining free of $D$,
$P(D_t = 0 \mid \bar L_{t-1}, \bar A_t, C_t = 1) > 0$ under each regimen.

The node retention is the product of two factors,

$$
P(C_t = 1 \mid H_t)\;P(D_t = 0 \mid H_t, C_t = 1),
$$

each fitted as its own model. The censoring factor is fitted on the units at risk with target
`retained`, the censoring record alone. The competing factor is fitted on the units that passed
censoring at the node, with target `uncensored`, which is now the composite $1\{C_t = 1, D_t = 0\}$
that every mask reads. `competing_learner=` sets its learner on every engine; the default is the
censoring learner. Two separate models show which factor is extreme, where one composite model
would mix two mechanisms. The product enters the clever covariate's cumulative denominator, the
hazard path's censoring product, the truncation replay and `ratio_trim=`. `SequentialIPW` with
GLM factors stacks a third projected score block for the competing factor.

After the recode the prevented causes leave `cause_labels`. With one remaining cause the fit is a
single-cause survival fit, so `curve(scale="survival")`, `ratio()` and `rmst()` read it as one.
The summary names the prevented cause and its model, reports the share of prevented events apart
from the share censored, and words each row as "probability of relapse by time 3 if every unit
followed plan a1, had death been prevented". The support key marks these fits apart from
censoring alone. The registered study [eliminated competing
events](method-evidence/eliminated-competing-events.md) measures iterated-mean `LTMLE` with one
and two folds on two binary nodes and hazard `LTMLE` on a held three-level baseline treatment, at
n = 16,000 with saturated learners. The [targets it scored](#which-estimates-a-support-row-covers)
read supported from rows `G48`; every other
composition with `eliminate=` reads experimental.

| check | what it shows |
| --- | --- |
| exact law, six engines (iterated-mean and hazard `LTMLE`, `SDR`, both `SequentialIPW` normalizations, `SequentialGComputation`) and `ParametricGFormula` | the estimate is Young et al.'s g-formula (23), and each reported influence curve is its Gateaux derivative |
| witness | the eliminated risk differs from the total-effect incidence by more than 0.01 on that law |
| mutations | dropping the competing factor, counting $D$ twice (the composite as the censoring target), dropping the IPW block, and the other within-node order each move the influence curve or the estimate off the truth |
| exact law with a treatment at each node (iterated-mean `LTMLE`, a dynamic plan) | the estimate is the eliminated g-formula and the influence curve is its Gateaux derivative |
| pooled factors | with `hazard_pooling="pooled"` the iterated-mean and hazard curves are still the Gateaux derivative |
| reductions | with no prevented event the fit is the relapse-only fit; a hand-built composite censoring column gives the same estimate, for `LTMLE` and for `IPSI` |

The exact law realises its probabilities, so a saturated outcome fit is the oracle and the point
estimate cannot see the mechanism. The competing factor is therefore checked through the
influence curve. The mechanism diagnostics report it as its own `competing` row at each node,
scored on the units that passed censoring, beside a `censoring` row that scores the censoring
factor alone. `tests/unit/test_eliminated_competing_law.py` holds these checks.

The E-value, the simulated common-cause replay, the generated-outcome and plasmode refutations,
and structural nested means refuse an eliminated fit; [scope and
refusals](scope-and-refusals.md#eliminated-competing-events) gives each reason. A learned regimen
refuses it through its survival refusal. `IPSI` composes through the shared mechanism: on the
two-cause law with a treatment at each node, its estimates and influence curves equal those of a
fit with death folded into censoring by hand.

### Separable effects

A competing-risk fit compares arms of the whole treatment. The separable effects of Stensrud,
Young, Didelez, Robins and Hernán (2022) split the treatment into a component $A_Y$ that acts on
the event of interest $Y$ and a component $A_D$ that acts on the competing event $D$, and set the
two to different levels. In the observed data the two components always agree. Declare the split
as a regimen, `Separable(arms={"relapse": 1, "death": 0}, first="death")`, beside at least one
static arm, and fit `LTMLE(survival_model="hazard", targeting="one_step")` on a design with one
baseline treatment and exactly two causes. The fit reports `cif_regimen[sep, relapse @ t=h]` and
`cif_regimen[sep, death @ t=h]`, the incidence of each cause under the joint intervention.

The estimand is their estimand (5). Identification (8), with censoring (10), needs exchangeability,
consistency, positivity (6) and (7), and the dismissible-component conditions $\Delta 1$ and
$\Delta 2$ of their Section 5.1. Within a node the declared first cause comes first. Write
$\lambda_l(k \mid a, W)$ for the cause-specific hazard of the hazard engine and
$h_Y(k \mid a) = \lambda_Y(k \mid a)/(1 - \lambda_D(k \mid a))$ for the hazard of $Y$ among units
also free of $D$ at node $k$. With $W$ suppressed, the composed hazards are

$$
\tilde\lambda_D(k) = \lambda_D(k \mid a_D), \qquad
\tilde\lambda_Y(k) = h_Y(k \mid a_Y)\,\bigl(1 - \lambda_D(k \mid a_D)\bigr),
$$

and $\psi_j(t; a_Y, a_D) = E_W \sum_{k \le t} \tilde\lambda_j(k)\,\tilde S(k-1)$ with
$\tilde S(k) = \prod_{s \le k} (1 - h_Y(s \mid a_Y))(1 - \lambda_D(s \mid a_D))$. Their argument,
node by node, identifies the joint law of both causes under $(a_Y, a_D)$, so the incidence of $D$
is identified with that of $Y$. At $a_Y = a_D$ both reduce to the static arm's cumulative
incidence.

The declared order is part of the estimand. With $a_Y \ne a_D$, counting $Y$ before $D$ in a node
gives a different functional, and the data cannot settle which is meant, so `first=` is required.
The order matters little on a fine time grid and can matter on a coarse one. $\Delta 1$ and
$\Delta 2$ fail when an unmeasured common cause of $D$ and $Y$ exists, and no data check verifies
them unless $A_Y$ and $A_D$ were randomized apart. The separable direct effect varies $a_Y$ at a
fixed $a_D$ and the separable indirect effect varies $a_D$ at a fixed $a_Y$. With a binary
treatment, the direct effect at $a_D = 0$ and the indirect effect at $a_Y = 1$ sum to the total
effect; `contrast` computes each from the reported parameters.

**Influence curve.** No source gives the discrete-time curve. Martinussen and Stensrud (2023)
derive the continuous-time influence function and a one-step estimator, and Breum, Munch, Gerds
and Martinussen (2024) extend it to an illness-death model. Neither treats ties within a time
step, so neither settles the order. The discrete functional
is a smooth map of the hazards at two levels, so its curve follows from the hazard engine's by the
chain rule through $(\lambda_D, h_Y)$, a natural extension. With
$c_l(k) = 1\{l = j\} - (\tilde F_j(t) - \tilde F_j(k))/\tilde S(k)$ for target cause $j$, the
target has a clever covariate for each factor at each level it reads:

$$
H_Y(k, a_Y) = \frac{\tilde S(k-1)\,(1 - \lambda_D(k \mid a_D))\,c_Y(k)}
{g(a_Y)\,G_k(a_Y)\,S(k-1 \mid a_Y)\,(1 - \lambda_D(k \mid a_Y))}, \qquad
H_D(k, a_D) = \frac{\tilde S(k-1)\,\bigl(c_D(k) - h_Y(k \mid a_Y)\,c_Y(k)\bigr)}
{g(a_D)\,G_k(a_D)\,S(k-1 \mid a_D)},
$$

for $k \le t$. $H_Y$ multiplies the residual of $Y$ among units at risk and free of $D$, and
$H_D$ the residual of $D$ among units at risk. Unlike the static case,
$\tilde S(k-1)/S(k-1 \mid a)$ does not cancel, and `g_bounds=` does not bound that ratio.

**Targeting.** `cleverly.longitudinal.separable` targets each factor apart, on the logit scale of
$\lambda_D$ and of $h_Y$, with one coefficient per factor and per target, along the one-step walk
of the hazard engine. When the walk's relative score stops halving over 50 steps, the fit
continues with the classical iterative TMLE (van der Laan and Rubin 2006): it freezes the clever
covariates, fits each factor's coefficients by maximum likelihood on that factor's rows, and
recomputes the covariates. If that stops short, Newton steps on the full Jacobian of the factor
scores finish the fit. Each phase is capped (30 iterative updates, 20 Newton steps, and six steps
without a 10% fall in the relative score), and the fit reports the state with the smallest
relative score; `HazardFit.phase` names the phase that reached it. Every phase moves each factor
only along its own covariates at its own level, so the robustness below holds whichever phase
converges. The reported state is a finite number of finite-dimensional fluctuations of the
initial fit, so the structure of the cross-fitted argument of Zheng and van der Laan (2011) applies to it; that
needs the caps.

The static arms of the same fit go through the same walk as separable interventions with equal levels, so one pair of
factors carries every reported curve. At the truth this is the shipped static estimate and curve.
From a fitted start it is a different TMLE of the same static parameter. The initial hazards are
fitted in the declared order.

With cross-fitted initial hazards, the root lies far from an out-of-fold start. In the
`separable-effects` study the 12 targets that move a factor at a level have rank 10 or 11 among
its 12 (fold, $W$, node) cells, so solving their scores pulls those cells toward their own fold's
empirical hazard, by up to two logits. Along the one or two directions per factor that the
targets leave free, the reported state depends on the solver's path: on 60 draws of that study,
a prototype of two solvers that both reach `tol` gave estimates up to 0.13 standard errors
apart.

When the rows of a cell hold no event of a cause (or only such events), that cell's score is
solved only at a hazard of zero (or one), outside the bound set by `alpha`. The fit then
stops with the cell on the bound, warns, and reports `failure="cell_separated"`, as separation
stops a logistic regression. In the `separable-effects` study at n = 16,000 this happened in
64 of 9,200 two-fold fits (0.7%), at relative scores of at most $2.3 \times 10^{-5}$, and
never in sample. Two more two-fold fits, and one calibration fit, stopped at 1.2 to 2.4 times
`tol` (`failure="newton_stalled"`): their remaining score lies in two directions where the Jacobian of
the scores is singular to rounding, which the Newton steps discard. Steps forced along them reach
a root within `tol` that moves no estimate by more than 0.0015 standard errors
(`tests/studies/separable_effects_stalls.py`).

**Robustness.** With the treatment and censoring mechanisms right, the estimate is consistent when
$\lambda_D$ is right at both levels or $h_Y$ is right at both levels, the counterparts of
Stensrud's IPW forms (11) and (12); with both hazards right it is consistent under any mechanism that keeps
positivity and bounded weights.
These are sufficient conditions, the discrete-time counterpart of Martinussen and Stensrud (2023),
Section 3.1. With both hazards wrong, consistency is not guaranteed even under the exact
mechanism: the remainder holds the product of the two hazard errors, so the estimate is biased in
general, and the exact-law control shows one such case. A fluctuation shared by the two factors, as in
the softmax submodel of a competing-risk fit, loses the first two cases. Many targets on few
covariate cells can pin a factor at its cell means, so a check of robustness fits one target.

**Positivity.** The target reads the hazards at both levels. If every unit at risk at $a_Y$ in a
node had $D$, $h_Y$ is not identified there and the fit raises. If no unit at $a_D$ stays
event-free past a node, the fit warns, names the node, and drops the later horizons from that
regimen. The at-risk positivity check reads the treatment and retention factors at both levels,
each on its own level's rows at risk, and its warning names the arm, as
[Finite-sample choices](#finite-sample-choices-that-are-part-of-the-algorithm) states. It covers
the treatment and censoring part of the separable positivity condition, and the raise above
covers the cross-arm condition on $h_Y$, positivity (7) of Stensrud et al. (2022).

| check | what it shows |
| --- | --- |
| exact law, two causes, every horizon and cause | the estimate is identification (8) in the declared order and the influence curve is its Gateaux derivative |
| static arms in a separable fit | each is the static cumulative incidence and its curve |
| reduction | a `Separable` with equal levels gives the static estimate |
| order | the other `first=` gives the other functional, which differs |
| witness | at $a_Y \ne a_D$ the separable risk differs from both static risks |
| robustness from a wrong start | a wrong $h_Y$ or a wrong $\lambda_D$ is corrected; both wrong miss the truth |
| mutation | one coefficient shared by both factors misses the truth |
| loss derivative | the walk loss falls at the rate of the factor scores |

`tests/unit/test_separable_effects_law.py` holds these checks. The registered study [separable
effects](method-evidence/separable-effects.md) measures the fit with one and two folds on a held
three-level baseline treatment, at n = 16,000 with saturated learners, counting the second of the
data's two causes first. The [targets it scored](#which-estimates-a-support-row-covers) read
supported from rows `G49`. No separable-effects TMLE
implementation was located to compare against. The [separable effects tutorial](../examples/separable-effects.ipynb) runs one
analysis end to end.

The rows key the position of the cause counted first, so a fit that counts the first-listed cause
first reads experimental, as does every other composition with a `Separable` regimen.
[Scope and refusals](scope-and-refusals.md#separable-effects) lists what a separable fit refuses,
including time-varying common causes: Stensrud et al. (2021), Equation (19), identify that case
but no source gives its influence curve.

### Repeated outcomes

A repeated outcome is measured at every node and is not absorbing. A unit with $Y_1 = 1$ can have
$Y_2 = 0$. Declare it with `outcome=Repeated(["Y1", "Y2", "Y3"])`. The node order is

$$
W,\; L_1, A_1, C_1, Y_1,\; L_2, A_2, C_2, Y_2,\; \ldots,\; L_T, A_T, C_T, Y_T.
$$

The parameter is the curve of means $E[Y_h^d]$, one for each plan $d$ and horizon $h$. A fit
reports `ey_regimen[d @ t=h]` and `ate_regimen[d vs ref @ t=h]`. The
[weekly outcomes tutorial](../examples/weekly-outcomes.ipynb) fits this curve for a weekly order,
with a dynamic plan and the total over the horizons by `contrast`.

The construction is a reduction to the end-of-study fit. The container puts $Y_s$ first in the
covariate block of node $s + 1$, before the covariate screen. Each later treatment, censoring and
outcome regression can then read it. At horizon $h$ the fit seeds the recursion with the observed
$Y_h$ and runs the end-of-study recursion over nodes $1, \ldots, h$. That fit is the end-of-study
fit of the panel truncated after $h$, with $Y_h$ as its outcome. The base for each horizon is the
end-of-study derivation of Bang and Robins (2005) and van der Laan and Gruber (2012). Kim, Kennedy
and Naimi (2021, arXiv v3 preprint) discuss the repeated-outcome setting. This implementation does
not rely on that preprint.

| item | value |
| --- | --- |
| history at node $t$ | $W, L_1, Y_1, L_2, \ldots, Y_{t-1}, L_t$ and the earlier treatments |
| seed at horizon $h$ | the scaled $Y_h$ on the rows uncensored through $h$ |
| missing $Y_t$ on a row uncensored through $t$ | refused. Encode it as $C_t = 0$ |
| outcome scale | one scale over the observed values of every node, so a continuous curve has one scale |
| family | resolved over the observed values of every node |
| influence curve at $(d, h)$ | the end-of-study influence curve of the truncated panel |
| joint band | the multiplier band over the stacked curves of every reported $(d, h)$ |
| working model, `msm=` | a design over $(d, h)$ cells. Each cell seeds its own $Y_h$ |
| full-refit bootstrap | shown with the label `experimental`. No support row lists `bootstrap` for this outcome |

The remainder at each horizon is the end-of-study product remainder. The stack over horizons adds
no remainder term. The interval at $(d, h)$ is therefore the end-of-study interval of the truncated
panel, under the same inference statuses.

| composition | status |
| --- | --- |
| static, dynamic and known stochastic plans, modified treatment policies | fits. A rule may read $Y_{t-1}$ |
| cross-fitting, clusters, weights, a held treatment, known mechanisms | fits |
| `msm=` over $(d, h)$ cells | fits |
| `repeats` above 1 | fits. Each horizon's mean and contrast take the median rule of [repeated fold draws](#repeated-fold-draws) |
| `stopping=`, `step_bound=`, `step_search=`, `iterate=` | fit. Each horizon applies them at its nodes ([targeting options at each node](#targeting-options-at-each-node)) |
| `SDR` | fits. Each horizon is the end-of-study fit of the truncated panel ([below](#sdr-on-a-repeated-outcome)) |
| `IPSI` | fits. Each horizon is the end-of-study fit of the truncated panel ([below](#ipsi-on-a-repeated-outcome)) |
| competing causes | not declarable. A cause mapping declares an absorbing outcome |
| `rmst()`, `rmtl()`, `incidence_total()`, `ratio(view="survival")` | refused. A mean of a repeated outcome is not a cumulative risk |
| `curve()` | `scale="mean"`, the default for this outcome. `"risk"` and `"survival"` are refused |

This construction does not cover a recurrent-event count process or truncation by death. If death
is encoded as censoring, the parameter is the mean in a population where death is prevented.

| estimator | status | source for horizon $h$ |
| --- | --- | --- |
| `LTMLE` | fits | Bang and Robins (2005); van der Laan and Gruber (2012) |
| `SDR` | fits | Díaz et al. (2023), Equation (4), Lemma 4 and Theorem 4 on the prefix |
| `IPSI` | fits | Kim, Kennedy and Naimi (2021), Theorems 3.1, 4.1 and 5.1 |

The allowlist `REPEATED_OUTCOME_KINDS` holds the kinds in this table that fit.
`tests/unit/test_repeated_outcome_subclasses.py` fits every estimator subclass and requires
either the reduction or the refusal.

A level of $E[Y_h^d]$ is checked against the range of its own horizon. The outcome scale pools
every node, so a level of $Y_2$ outside the range of $Y_2$ and inside the range of $Y_1$ would
pass the pooled range. `SDR` and `IPSI` warn with `ParameterSpaceWarning` and name the range of
that horizon. `LTMLE` has no per-horizon range check. A fit with `msm=` runs no range check. A
declared `q_bounds` replaces the derived range (`tests/unit/test_repeated_outcome_container.py`,
W16).

`tests/unit/test_repeated_outcome.py` checks the reduction at every horizon for each composition
of `LTMLE`, `SDR` and `IPSI` that the end-of-study fit admits: the estimate, the influence curve, every node regression and the cumulative mechanism, at
`rtol=1e-12`. A plan with an odds tilt refuses in `SDR`, and the repeated fit raises the same
message as the end-of-study fit. An `IPSI` composition that the end-of-study fit
refuses raises the same message. `tests/unit/test_influence_gateaux_repeated.py` checks the influence curve against
the complex-step Gateaux derivative of the g-formula on two exact laws in
`tests/discrete_law_repeated.py`. One law is binary. The other has three values per node. Ten
mutation controls fail these tests, among them the absorbing seed $\max_{s \le h} Y_s$, a history
without $Y_{s}$, and one seed at $Y_T$ for every horizon.

The registered [repeated-outcome study](method-evidence/repeated-outcome-longitudinal-tmle.md) pairs these fits
with R `ltmle` 1.3-0 (`survivalOutcome = FALSE`).

### Known stochastic policies

A plan node can hold a known policy density instead of a label or a rule. The unit then draws its
arm at that node with probability $q_t(a \mid H_t)$. Write the node as a
`Stochastic(q, name, density_kind="known")` inside a `DynamicRegimen`:

```python
import numpy as np
import pandas as pd

from cleverly.interventions import Stochastic
from cleverly.longitudinal import DynamicRegimen


LEVELS = ["high", "low", "standard"]  # each node's levels, sorted


def first(history):
    return np.tile([0.5, 0.25, 0.25], (len(history), 1))


def second(history):
    # Draw the first node's arm again with probability one half.
    drawn = pd.get_dummies(history["A1"]).reindex(columns=LEVELS, fill_value=0)
    drawn = drawn.to_numpy(dtype=float)
    return 0.5 * drawn + 0.25 * (1.0 - drawn)


mix = DynamicRegimen(
    "mix",
    (
        Stochastic(first, "first", density_kind="known"),
        Stochastic(second, "second", density_kind="known"),
    ),
)
```

The density function receives the policy frame: the history $[W, L_1, \ldots, L_t]$ and the
earlier treatments as labels. It never receives $A_t$, a censoring indicator, or a later column.
It returns one column per level in `treatment_levels[t - 1]` order, or a dataframe whose columns
are the levels. `resolve_plans` evaluates it once, before any learner. A density that is one-hot
on every reachable row resolves as the rule it equals, and `config.policy_point_mass_nodes` names
that node.

Write $\pi_t(a \mid h)$ for the node's intervention density. The table gives each part of the
estimator at the two kinds of node.

| part | label or rule node | policy node |
| --- | --- | --- |
| $\pi_t(a \mid h)$ | $1\{a = d_t(h)\}$ | $q_t(a \mid h)$ |
| rows that stay on the plan | the rows whose observed arm is the assigned arm | the rows whose observed arm has $q_t > 0$ |
| node regression | covariate history, plus the arms of earlier policy nodes, on the rows that stay on the plan | one fit with the current arm and the arms of earlier policy nodes as columns, predicted at every level |
| value carried to node $t - 1$ | $Q^*_t(H_t)$ | $\sum_j q_t(j \mid H_t)\, Q^*_t(j, H_t)$ |
| clever covariate | $1 / \operatorname{bound}(\prod_{s \le t} g_s c_s)$ | $\prod_{s \le t} \pi_s(A_s \mid H_s) / \operatorname{bound}(\prod_{s \le t} g_s c_s)$ |
| fluctuation | intercept, offset $Q_t$ at the observed arm, loss weight $w R_t$ | the same, and every level's prediction moves by the same $\epsilon_t$ |

The influence curve is the integrated one:

$$
D^*(O) = \bar Q^*_1(H_1) - \Psi + \sum_{t=1}^{T} R_t\,\{Z_t - Q^*_t(A_t, H_t)\},
$$

with $\bar Q^*_1$ the carried value at node 1 and $R_t$ the clever covariate. The fluctuation is
the `ltmle::UpdateQ` placement. It is also the `lmtp` placement in `R/tmle.R`, where the natural
prediction is the offset and the shifted prediction takes the same coefficient.

The mechanism is evaluated at the observed history at a policy node. `g_bounds` bounds the
cumulative denominator only, with its `CalcCumG` meaning. The numerator is at most one, so
$R_t \le 1/\text{lower}$. A side effect follows: when $\prod q$ and $\prod g c$ are both below the
lower bound, the bound shrinks a moderate ratio. Take $\prod q = \prod g c = 0.001$ and a lower
bound of 0.01. The ratio is then 1 unbounded and 0.1 bounded. `share_truncated` counts denominator truncation,
so a truncated cell need not carry a large ratio.

The base result is Díaz, Williams, Hoffman and Schenck (2023). The table gives each step of the
extension and the condition it reads.

| item | statement |
| --- | --- |
| base result | Section 2, journal page 849, admits a random regime $d(a_t, h_t, \varepsilon_t)$ whose randomizer is drawn independently across units and of $U$, with a law that does not depend on $P$. The section places $\varepsilon_t$ in $L_t$. Theorem 3, page 853, then covers the estimator that records the randomizer |
| step | the integrated estimator above. Its curve is $E[D_{aug} \mid O]$, the conditional expectation of the Theorem 3 curve given the data without the randomizer. Its remainder is the conditional expectation of the Theorem 3 remainder. The Eligibility rule lists this step as the chain rule with a known weight |
| conditions met by construction | no $Q_t$ reads a randomizer; each ratio reads its own node only; the randomizers are independent across nodes; $q_t$ reads $H_t$ only |
| identification | sequential exchangeability, consistency, and positivity $g_t c_t > 0$ wherever $q_t > 0$. The policy history excludes $A_t$, so Assumption 2 suffices and Assumption 3 is not needed |
| inherited conditions | the Theorem 3 rate condition, bounded ratios, and a policy density known and fixed before the fit (`density_kind="known"`) |

The same construction runs on every composition the fit supports. The table gives each one and
its evidence.

| composition | what changes | evidence |
| --- | --- | --- |
| cross-fitting | each fold's untargeted recursion carries the fold's policy mean. The parent stitches the held-out per-level predictions, and the pooled fluctuation moves them | `tests/unit/test_pooled_longitudinal_policy_targeting.py` recomputes the stitch by hand. Three mutations fail it or the pooled score: a per-fold fluctuation, an observed-arm carry in the fold recursion, and per-level blocks moved to other rows |
| censoring, survival, competing risks | the pseudo-outcome is unchanged and composes the carried policy mean | exact-law curves on the survival and competing-risk laws in `tests/unit/test_influence_gateaux_longitudinal_policy.py` |
| observation weights | the weight enters every regression and the loss weight, never $R_t$ | the weighted exact law in the same file |
| clusters | the split, the inner groups, the cluster-summed curve and the status are target-agnostic | `tests/e2e/test_ltmle_multivalue.py` |
| `msm=` over policy cells, in sample and cross-fitted | the stacked fluctuation moves each policy cell's per-level predictions along that cell's block of the design | `tests/unit/test_longitudinal_policy_msm.py`, at one and at five folds, under the identity and logit links, and over survival cells |
| contrasts, bands, `longitudinal_truncation_curve` | none; they read the stacked curves and the frozen plans | `tests/unit/test_longitudinal_policy_plumbing.py` replays a policy fit under truncation. The `simultaneous_coverage` cells of the [registered study](method-evidence/stochastic-categorical-longitudinal-tmle.md) measure the band and its pointwise control |

A level that the policy can draw at an at-risk row must also appear among the rows the node is
fitted on. Otherwise its design column is all zero, and the regression extrapolates where no
residual of the curve can see it. `LTMLE.fit` refuses that sample before any learner, per outer
training fold.

A level that is present at the node can still be missing after one treatment history that the policy
uses. That fit runs, and [Histories that no unit has](#histories-that-no-unit-has) says when it
reports no interval.

A deterministic rule receives the history frame, which holds no earlier treatment. A rule that
must read an arm drawn at an earlier policy node, such as "continue the arm drawn at the first
node", is a one-hot `Stochastic` node that reads the policy frame. It resolves as that rule.

Two neighbouring targets are outside this section. The table names where each one is covered.

| target | why it is not a known policy | owner |
| --- | --- | --- |
| a policy that reads the natural value $A_t$, such as a modified treatment policy | its ratio reads the fitted mechanism, and identification needs Assumption 3 | [modified treatment policies at a node](#modified-treatment-policies-at-a-node) |
| a policy density that depends on $P$, such as an incremental odds tilt | page 850 records that multiply robust estimation "is not generally possible" for such a regime; the curve needs a mechanism-derivative term | [incremental interventions over time](#incremental-interventions-over-time) |

`tests/unit/test_influence_gateaux_longitudinal_policy.py` holds the exact-law evidence. The point
estimate and the curve equal the g-formula of
`tests/discrete_law_longitudinal_policy.py` and its Gateaux derivative to $10^{-10}$, on mixed
plans in both orders and on a partial-support policy.

Mutations M1 to M7 each move the estimate or the curve away from the oracle by more than
$10^{-4}$. M8 and M9 each fail the targeting witness by more than $10^{-4}$: the carried mean
against its longhand, and the solved score. A misspecified initial fit gives every node a
coefficient above 0.05 and pins the per-level update. A one-hot policy is its rule bit for bit.
On an augmented law that records a uniform randomizer, the integrated curve is the mean of the
recorded curve over the randomizer, and its variance is smaller.

The registered study `stochastic-categorical-ltmle` pairs the in-sample fit with R `lmtp` 1.5.4.
`lmtp` takes one shifted value per unit, so `tests/canonical/lmtp_policy_adapter.R` realises each
policy by copying every unit four times. Copy $c$ takes its shifted arm from row $c$ of the node's
allocation table, and every policy probability is a multiple of one quarter. The pre-declaration
smoke run required the policy mean to pair within $10^{-6}$.

Over the 2,000 committed
replications its mean paired difference is $4.9 \times 10^{-11}$, and the largest is
$6.3 \times 10^{-10}$. The `low` mean and the two contrasts are not exactness pairs, because
`lmtp` pools label nodes over every arm. Their mean absolute paired difference is about
$9 \times 10^{-3}$, and the largest is 0.042. The
[study page](method-evidence/stochastic-categorical-longitudinal-tmle.md) gives every verdict.

### Histories that no unit has

A policy, or an odds tilt, can send units with treatment history $h$ to a level that no unit
following the plan received after $h$. Every node can hold every level and this can still happen: at
node 3 of a late start, treated units exist, but all of them started earlier. The outcome regression
then extrapolates to the pair of history and level. The influence curve sums residuals over units,
and this pair has none, so the standard error does not measure an error there, which moves the
estimate.

An estimate therefore takes the withheld status `"unseen_history_plugin"` when such an error could
move it by at least half its standard error. The error counted is one standard deviation of the
outcome. The point estimate stands, `plugin_std_error` and `plugin_interval` keep the plug-in values
as a diagnostic, and the fit emits a `PositivityWarning` that names the plan, the node and the
history that carries most of the share.

**The share.** Let $h_i$ be the treatments of unit $i$ before node $k$, $q_k$ the plan's density, $w_i$
the observation weight scaled to mean 1, and $W_{i,k-1}$ the fit's cumulative weight through node
$k-1$, before `g_bounds` and `ratio_trim`. A follower is a unit that follows the plan through $k$ and is
uncensored there. The policy's share in empty histories through node $t$ is

$$
U(t) = \frac1n \sum_i w_i \sum_{k \le t} W_{i,k-1} \sum_a q_k(a \mid H_i)\,
1\{\text{no follower holds } (h_i, a)\},
$$

where node $k$ counts the units at risk there. The weights turn the units that hold a history into the
policy's own population. A history that was counted has no holders at the next node, so nothing counts
twice. Holders are read from the whole sample, also on a cross-fitted fit. Continuous nodes, mixed
nodes and held visits do not enter the history.

**The rule.** Let $\sigma$ be the standard deviation of the outcome: $\sqrt{\hat\psi(1 - \hat\psi)}$ for
a risk or a binary outcome, and otherwise the weighted standard deviation of the observed outcome. An
estimate with gradient $\lambda$ over the regimen means $c$ is withheld when

$$
\sum_c |\lambda_c|\, U_c\, \sigma_c \ge 0.5 \times \text{SE}.
$$

Where a node held one value, SE counts its supplement with $\hat h(1-\hat h)$ over the whole cell and
$\kappa = 1$ ([a node with no event](#a-node-with-no-event)). The rest of the supplement pays for the
error that such a node hides, so it must not make room for an empty history as well.
The gradient is the one of its variance: 1 and $-1$ for a contrast, $1 / \hat\psi$ for a log risk
ratio, the time weights for a restricted mean. Each estimate is judged by its own shift and its own
standard error, so a difference of two policies can lose its interval while both means keep theirs. A
share of zero withholds nothing. A positive share with $\sigma = 0$ or a standard error of zero
withholds. So does a share that cannot be computed, because a treatment or censoring model gave a
unit on the plan a probability that is zero or not finite. The next paragraph lowers the sum for some contrasts.

**Policies that share an empty history.** At the last node of a horizon, the outcome regressions of all
policies predict one quantity: the outcome given the unit's history and level. At a unit and an empty
level there, let $m_c$ be how far the estimate moves per unit of error of mean $c$, and $p_c$ the
prediction of its own regression. The errors of two means then differ by $p_c - p_o$, which the fit
knows, so with $o$ the mean of the largest $|m_c|$ the unit and level add the smaller of

$$
\sigma_o \Bigl|\sum_c m_c\Bigr| + \sum_{c \ne o} |m_c|\,|p_c - p_o|
\quad\text{and}\quad \sum_c \sigma_c |m_c| .
$$

Two policies that send the same share to the same empty history can therefore keep the interval of
their difference. Absolute values are still added over units, over earlier nodes, over horizons and
over causes. These keep the plain sum:

- sequential IPW, where a weighted mean predicts its own value in an empty history, so the errors of two
  policies differ;
- every hazard fit, and a working-model coefficient;
- a last node that is a held visit, is continuous, or has a tilt of a fitted treatment model;
- a level that `isotonic=True` pooled over horizons.

| fit | what the share reads |
| --- | --- |
| iterated means, `SDR`, the hazard fit with later covariates, sequential IPW and g-computation | the formula above |
| a tilt of a fitted treatment model | two terms per unit, because the influence function also reads the received level: $W q_a + W^b r(1\{A = a\} - q_a)$ and $W^b[q_a + r(1\{A = a\} - q_a)]$, with $r = \delta_A / \sum_b \delta_b \hat\pi_b$ and $W^b$ the bounded weight. They are averaged within a node, history and level, the larger absolute mean counts, and the absolute means are added |
| the hazard fit [at several nodes](#a-treatment-at-several-nodes-on-the-hazard-path) | the policy's probability of the paths that lose their last holder at $k$, times the unit's own probability of no event before $k$ on that path under the initial hazards |
| `msm=` | each coefficient multiplies the unit's terms by its own loading before the mean. Units with positive and with negative loadings have one error each |
| `repeats=` | each draw's own weights and plan. One draw with the status gives it to the combined estimate |
| a policy with the fold-average target | each unit has the policy of its own fold, and each fold counts the same in the mean |
| `isotonic=True`, truncation replay | the shifts averaged over the pooled horizons, and the shares again from the replay's weights |

With a normal estimate and a right standard error, a bias of half a standard error leaves a 95%
interval with 92% coverage, and a bias of one standard error with 83%. The cutoff is a chosen
tolerance. It says nothing about the coverage of the intervals that remain. An error of more than
one standard deviation of the outcome is outside the rule, for a mean and for a difference. In a law
with a risk of .03 to .05 and a true risk of .60 in the empty history, two policies with the same late
start had shifts just below the cutoff. The interval of one mean covered .73 and the interval of the
difference .77 (n = 1,000, 300 samples).

The cutoff reads the shift in standard errors, so it also selects samples by their standard error.
Where the outcome is skewed, an estimate and its standard error rise together, and the samples that
keep the interval are those with the larger estimates. In a law with a rare large outcome (n = 1,000),
the intervals shown for policies just past the cutoff covered .77 of 115 for a mean and .89 of 278 for
a difference, with no error in the empty history. Over all samples the coverage was .93 and .96.

[F46](../roadmap.md#f46-inference-for-histories-that-no-unit-has) names the result that reopens the
interval.

`res.diagnostics.support().to_frame()["unseen_history_share"]` reports $U(t)$ per plan and node,
also where the interval stays. The column is present when some plan draws or tilts. It is missing for a
plan that does neither, and where the share cannot be computed. At a tilt of a fitted treatment model
it is the move of the estimate per unit of error, which can be smaller than the part of the population
in empty histories.

The rule has limits.

- One holder of a history sets its share to zero, and the interval can still be short. The
  `share_at_risk_below_bound` warning covers that case when the treatment model sees the low
  probability.
- A combination of *covariates* and treatment that no unit has is not counted. That is the
  ordinary positivity question, and the same warning reads it.
- $U$ is an estimate. It reads the fitted treatment and censoring models and is wrong when they are.
- An outcome model can be off by more than one standard deviation of the outcome.
- At a tilt of a fitted treatment model, units of one history and level are added with their signs.
  An error that differs between covariate groups there can move the estimate by more than the share
  says.
- An error at a visit after a tilt of a fitted treatment model also passes through the tilt's own
  terms. That part averages to zero only when the treatment and censoring models fit.
- The hazard fit at several nodes reads the initial hazards. Targeting can move them where a few
  followers carry very large weights.
- A bound that cuts, beside an earlier regression without the needed interactions, can carry the
  error into units that had little of it.

`tests/unit/test_unseen_history_share.py` compares the share with a second implementation and with
the move of a refit whose prediction is changed in the empty history, for each row of the table.
`tests/unit/test_unseen_history_status.py` holds the rule for means, contrasts, ratios, restricted
means and coefficients.

### Modified treatment policies at a node

A node of a `DynamicRegimen` plan can be a modified treatment policy. That policy reads the
natural value $A_t$ and the history. The classes are those of the
[point-treatment section](point-treatment-tmle.md#modified-treatment-policies). Díaz, Williams,
Hoffman and Schenck (2023), Theorem 1, identifies the mean under Assumption 3. Equation (3)
gives the ratio at a continuous node, and the discrete formula gives it at a categorical node.

| node kind | how to declare it | ratio |
| --- | --- | --- |
| continuous dose | `LTMLE.fit(..., continuous_treatment=["A1", "A2"])` | the stacked classifier by default, or a pooled-hazard density requesting `density_bins` core bins under `ratio="density"`. [The density-ratio route](scope-and-refusals.md#density-ratio-route) gives the default rule |
| categorical | the default | the discrete formula over the fitted mechanism |
| vector of categorical columns | a list of columns as one entry of `treatment=` | the discrete formula over the joint levels |
| mixed vector, with categorical and continuous columns | a list of columns as one entry of `treatment=`, with a column of the list in `continuous_treatment=` | the joint ratio of a `JointPolicy`: a chain-rule density with `ratio="density"`, or `ratio="classifier"`. See [vector nodes with a continuous component](#vector-nodes-with-a-continuous-component) |

At a continuous node the treatment factor of the cumulative product is the ratio itself. So
`g_bounds` bounds the censoring and categorical factors only, and the fit stores each node's
ratio as `node_ratio`. A cross-fitted fit (`n_folds` above one) uses the pooled
construction of the other plan kinds. `msm=` accepts modified treatment policy cells.

**Censoring at a continuous node.** With `censoring=`, the censoring indicator is part of the
intervention at each node and the plan sets it to one. Díaz, Williams, Hoffman and Schenck (2023),
arXiv v4, Section 3, identify the mean by Theorem 1 with that component set to one. The condition
adds positivity of staying uncensored and censoring at random given $(H_t, A_t)$. By the chain
rule the joint ratio of node $t$ is

$$r_t = \frac{g^d_t(A_t \mid H_t)}{g_t(A_t \mid H_t)} \cdot \frac{1\{C_t = 1\}}{P(C_t = 1 \mid A_t, H_t)},$$

with the retention evaluated at the **observed** treatment. The policy ratio sits in the numerator
of the cumulative product and the learned retention in the bounded denominator, so `g_bounds`
reaches the retention and not the policy ratio. The classifier trains on the units uncensored
through $t - 1$.

At a scalar dose without declared support, each fold learns the edges
from its own training rows at risk with positive weight, excluding declared atoms.
Each declared atom needs positive mass in each training set, including at a vector node.

The exact-law witnesses and their four mutation controls are in
`tests/unit/test_longitudinal_mtp_censored.py`. The
[censored continuous-policy study](method-evidence/mtp-pricing-censored.md) supports `LTMLE` and
`SDR` at three cross-fitted nodes on the classifier route (`G39.<engine>.tau3_cross_fitted_censored`).
Other censored continuous-policy keys stay experimental.

**The grid of the density route.** The pooled-hazard fit gives each row a probability for each
bin of a grid. The fit requests `density_bins` equal-mass bins and drops duplicate quantiles.
The surviving bins form the core.

At each visit, the grid uses the recorded doses of people still at risk just before that decision
who have positive observation weight. Each continuous component excludes its own declared atoms.
The number of these doses sets the default core count. They also determine which bins are empty
and where the tails split or merge.

Each fold and restricted fit retains the shared grid and its occupancy. Only eligible training rows supply hazard records. Predictions stay in
the original row order.

A core bin wider than $h$, the mean width of the interior core bins, is cut into pieces
of width at most $h$. An empty
run of pieces longer than $2h$, and longer than the span of the 20 observations on its inner side,
becomes a gap bin of its own. The other pieces are merged from the outer end inward until each
holds at least $\min(20, m)$ of the $m$ observations of its stretch. Refinement keeps every
surviving core edge, so `DensityDiagnostics.n_bins` is at least `realized_core_bins`.
Ties can leave both counts below the requested `core_bins`.

A cut that would leave fewer than 20 observations beyond the run, a thin stretch, needs a run
longer than 3 local spans (`THIN_STRETCH_FACTOR`) in place of one. At 1, an ordinary top spacing
of an exponential tail is cut in about 9% of samples and leaves the extreme alone in a bin whose
reading carries the tail; at 3 that falls to about 0.2%. The observations beyond are counted up to
the nearest run in the same core bin that is longer than $2h$ and its own local span, cut or not,
or to the sample's end. A far cluster beyond a second such run therefore does not lift the count
of the stretch between the two runs to 20.

A binned density at a fixed bin count is not consistent: a
growing count is necessary, and the hazard learner must also be consistent. So the default
`density_bins=None` grows the core count with the sample, `max(20, ceil(2 n^(1/3)))`. Scott (1979) derives that rate for a fixed-width histogram
with two bounded derivatives, so for this grid and reading it is the package's own choice. An
explicit `density_bins=` sets the requested count. The analyst chooses and
[checks the learners](nuisance-learners.md#checks-of-one-fits-learners).

**The reading of the density route.** The ratio reads each row's bin probabilities $p_b$ as a
corrected log frequency polygon. Bin $b$ of width $w_b$ has a knot at its centre,
$c_b = \log(p_b / w_b) - \varphi(s_b w_b)$ with $\varphi(x) = \log\{\sinh(x/2) / (x/2)\}$. The
slope $s_b$ is the mean of the secants to the two neighbouring knots, or the one secant at the end
of a run, and the knots are iterated to a fixed point. Between two centres the log density is
linear, so an exponential law is read exactly on bins of any width.

A run of linked bins, a segment, ends at an empty bin, at a bin of probability at most $10^{-10}$, and at a bin outside the
row's declared support. Each segment is rescaled to its total probability, and a bin alone in its
segment reads $p_b / w_b$. A declared support, `continuous_treatment={"A1": Support(lower, upper)}`,
cuts each row's bins at its own bounds, so a support edge that depends on the history is not read
as a thin tail. `tests/unit/test_density_reconstruction.py` holds the witnesses and their mutation
controls, and `tests/unit/test_density_bins_consistency.py` shows the tail error shrinking with
$n$ under the default, where a count held at 20, the equal-mass grid and a range-based width cap
each fail.

**The memory of the density route.** The pooled hazard design holds about $n (K + 1) / 2$
records of the covariates and $K - 1$ bin columns, at 8 bytes each, where $K$ is the refined bin
count, which the fit computes before it counts. At the default count it grows as $n^{5/3}$. The table gives the design at one covariate column.

| n | default bins | design |
| ---: | ---: | ---: |
| 10,000 | 44 | 0.07 GiB |
| 100,000 | 93 | 3.2 GiB |
| 300,000 | 134 | 20 GiB |
| 1,000,000 | 200 | 150 GiB |

A fit counts the design before it allocates it. When the design exceeds the available memory, the
fit raises `MethodConfigurationError`. The message gives the size and the largest core count whose
refined design fits in half of the memory, and states that the check reads the memory available
now, not `max_memory_bytes=`. `cleverly.learners.density.hazard_design_bytes` gives the
estimate. A learner copies its design, so the peak can be a multiple of the table.

Two consequences follow. When the outcome regression is wrong, the density's error enters the bias
at first order, so double robustness through the density alone needs a ratio error of
$o(n^{-1/2})$. When the outcome regression is right, the density's error does not bias the
estimate at first order. The Wald variance then reads the influence curve at the fitted ratio,
which need not be the efficient one.

Theorem 3 of Díaz, Williams, Hoffman and Schenck (2023,
arXiv v4, 2006.01366v4) needs the density ratios to stay bounded. That holds for a capped shift on
a bounded dose and for a policy held below a declared support's upper end. An uncapped shift on an
unbounded dose has an unbounded ratio and lies outside that theorem. When efficiency matters,
keep the default classifier route with a flexible classifier, or pass `ratio="density"` with a higher `density_bins=`.

`regimens=` takes the policy as a plan node, and the `policies=` keyword stays refused by name:
`regimens={"+0.5": DynamicRegimen("+0.5", (Shift(0.5, cap=4.0),) * 2)}`.

The [sequential pricing tutorial](../examples/sequential-pricing.ipynb) fits a price rise and a price
cut at three nodes under a declared band. It reads the support of larger rises and compares the fit
with two single regressions.

Evidence: `tests/unit/test_influence_gateaux_longitudinal_mtp.py` checks the estimate and the
curve against the g-formula of `tests/discrete_law_longitudinal_mtp.py` and its Gateaux
derivative. `tests/unit/test_longitudinal_mtp_targeting.py` holds the mutation controls, and
`tests/unit/test_longitudinal_mtp_compositions.py` covers survival, `msm=`, cross-fitting and the
refusals. The registered study is
[`longitudinal-mtp`](method-evidence/longitudinal-modified-treatment-policies.md). Its
mechanism-only cells read oracle bins that grow as $n^{2/3}$, 320 at n = 2,000, for the reason
above. So they test the targeting with a nearly exact ratio and not the default density.

### Data-tuned caps and fitted policies

A `Shift` or `Scale` may take its cap from the at-risk dose law through a tuner, `DoseQuantile`
or `SupportBoundary`, and declare `target="population"` or `target="fold_average"`. The module
docstring of `cleverly.interventions.tuning` states the two parameters. The population target
$\Psi = \Phi(\theta(P))$ adds the chain-rule term $\partial_t\Phi(\theta_0)' \mathrm{IF}_t$ of
each tuned node to the curve. The fold-average target is the average
$V^{-1}\sum_v \Phi(P_0, \theta_{n,v})$ of Hubbard, Kherad-Pajouh and van der Laan (2016),
estimated by a TMLE per fold on the fold's held-out rows.

**Odds tilts at other visits.** In `LTMLE`, each `Incremental` visit in the same plan needs
a treatment mechanism $g_t$ known in the target population. With varying sampling weights,
a sample declaration suffices only when it is degenerate. In every fold the tilt then equals
the known stochastic policy
$q_t(a\mid h)=\delta_a g_t(a\mid h)/\sum_b \delta_b g_t(b\mid h)$.
The training recursion and the held-out predictions use the same function of history.
The tilt adds no mechanism term to the influence curve.

For `target="fold_average"`, each fold retains its own fitted rule or cap.
For `target="population"`, the fold regressions use training caps, while the reported
target uses the full-sample cap and retains the chain-rule term above. A callable
`FittedPolicy` admits only the fold average. The comparisons with explicit policies in
`tests/unit/test_fitted_policy.py` and `tests/unit/test_cluster_jackknife_fitted.py`
check numerical equality, including refits. They establish no coverage guarantee.

**Atoms.** At a node with declared atoms, `dose_atoms={name: (...)}`, the at-risk dose law is
$F = F_c + \sum_k p_k 1\{\cdot \ge a_k\}$. Along a smooth submodel the atoms keep their place
and only their masses and the continuous part move. So the sample quantile has the influence
function $-(1\{A \le \theta_0\} - q) 1\{r\} / (\pi f_c(\theta_0))$ when $\theta_0$ is a
continuity point with $f_c(\theta_0) > 0$, where $f_c$ is the sub-density of the continuous part
(Hjort and Pollard 1993, Sections 3A and 3B). It has influence function zero when $q$ falls inside
a jump, where the cap is the atom with probability tending to one. When $q$ sits at a jump's edge
(condition A3) the quantile is not pathwise differentiable. The kernel estimate of $f_c$ sums over
the at-risk rows off the atoms and divides by the weight of every at-risk row.

The atom-image rule R-b3 holds for the map at $\theta_n$ and for each fold map: an atom may move
only onto a declared atom, and a draw on which the cap lets it move elsewhere is refused. The
derivative of the mean in the cap then has two terms: the continuous Leibniz term, read at the
sub-density, and an atom term where an atom $a_k$ moves onto $a_j$ once the cap passes
$b_k = a_k + \delta$ (`Shift`) or $a_k f$ (`Scale`). For a `DoseQuantile` the boundary is
constant, so the atom term is zero in a neighbourhood of $\theta_0$ when $\theta_0 \ne b_k$
(condition A4), and the code reports it as exactly zero. For a `LinearQuantileRegression`
boundary whose index has a density at $b_k$, the term is a surface integral over
$\{c(H) = b_k\}$, estimated with a normal kernel at Silverman's bandwidth of the at-risk
boundary. The quantile regression's Jacobian gains the atoms' index term, which Powell's box
estimator already counts; Hjort and Pollard's Theorem 2.1 covers it, because it needs only the
averaged expansion. A boundary whose index sits on an atom with positive probability, detected as
more than $p$ at-risk atom rows on the fitted index, is refused (R75-3).

A3 and A4 are properties of $P_0$ that no pre-fit check can see. `diagnostics.tuning()` reports,
for each tuned map, the case it read, the distance of $q$ to the nearest jump edge in units of
$\sqrt{q(1-q)/n_r}$, and the distance of $\theta_n$ to each $b_k$ in tuner standard errors. For a
boundary it reports the at-risk share of rows whose index lies within one Powell bandwidth of an
atom, without a warning. A distance below 2 raises `TuningEdgeWarning`, which changes no
estimate and no label.

**Fitted policies.** `FittedPolicy(name, fit=..., target="fold_average")` passes a fitting step in
place of a policy. The fit calls `fit` once per outer fold on the training rows at risk at the
node (the node's policy frame, the node's dose under its column name, and the outcome columns),
and evaluates fold $v$'s held-out rows under fold $v$'s returned policy. Hubbard et al. (2016),
Section 2 and Theorem 1, let the fitting step depend arbitrarily on the training rows, the
outcome included, and give the fold-average variance $V^{-1}\sum_v \sigma_v^2$ when each fold's
TMLE is asymptotically linear for its fixed policy and each fold's curve converges in
$L_2(P_0)$. The second condition fails when a discrete choice has a tied best value, which no
check can see. `fit` must return a fixed known policy (R75-6). The population target is refused
(R75-1), because a callable declares no pathwise derivative of its fitting rule, and a fitted
policy meets every refusal of the fold-average target (R75-5).

With `cluster_variance="jackknife"` each refit keeps the policies of the full fit's folds. An
interval that reads a policy fitted at a visit with treatment categories states what a near tie can
do to its coverage
([a fitted policy under the jackknife](inference.md#a-fitted-policy-under-the-jackknife)).

At a categorical visit, both the regression and the treatment ratio use the held-out
row's fold policy. If branch $b$ of fold $v$ maps level $a$ to $d_{vb}(a,H)$ with probability
$p_{vb}$, the regression averages its predictions at $d_{vb}(A,H)$ with weights $p_{vb}$.
The numerator at the observed level $A$ is
$\sum_b p_{vb}\sum_a g(a\mid H) 1\{d_{vb}(a,H)=A\}$. The number of branches can vary by
fold.

At a dose or mixed visit, the regression averages the predictions at the doses or component
vectors assigned by that fold, with its branch probabilities. The density route sums the
same fold's branch contributions to the ratio. The classifier trains on observed and mapped
treatments under the policy learned on its training rows, weighting each mapped block by
its branch probability. The finite-law checks in `tests/unit/test_fitted_policy.py` cover
both routes.

The [Riesz estimator](riesz-tmle.md#catalog-refusals-and-evidence) refuses a fitted policy
before calling its fitting function (R-G6).

**Targeting options.** On the fold-average target a declared `stopping`, `step_bound`,
`step_search` or `iterate` applies to each fold's fluctuation. Scores are means over all $n$
rows and a fold's column is zero off its fold. With positive weights and independent rows, the `sample_size` threshold $1/n$ on the
all-rows score reads $|P_{n,v} S_v| \le 1/n_v$ on the fold. The interval adds the mean of the
fold-average curve, the exact remaining score, to the half-width, as for any declared rule.

**Repeated splits.** On the population target every split estimates the same $\Psi(P_0)$. The
tuner reads every at-risk row, and the split changes only the nuisances, so `repeats=` takes the
shipped median aggregate. Each repeat refits the tuner on its own split. The fold-average target
with `repeats=` stays refused (R75-4), because each split defines its own parameter.

### Limits of the continuous-policy evidence

The registered studies [`mtp-boundaries`](method-evidence/mtp-boundaries.md),
[`mtp-pricing`](method-evidence/mtp-pricing.md), [`mtp-pricing-censored`](method-evidence/mtp-pricing-censored.md),
[`mtp-tuning`](method-evidence/mtp-tuning.md) and
[`mtp-tuning-extensions`](method-evidence/mtp-tuning-extensions.md) test the continuous policies
of this section.
They publish these limits.

| limit | what it means for use |
| --- | --- |
| a continuous outcome needs `Targeting(q_bounds=(lower, upper))` | a longitudinal fit with a modified treatment policy refuses a continuous outcome with `q_bounds=None`. A revenue outcome is unbounded and positive, so declare its known support. The fit never clips an outcome |
| the learned-density ratio arms of `mtp-pricing` publish as `reporting` | the screen read SE ratios above 1.05: 1.052, 1.105 and 1.079 at tau 2, 3 and 5 |
| the screened ratio learner is the quadratic logistic classifier | the study uses it at every tau, with `ratio="classifier"` |
| the cross-fold leak pair `classifier_split` is not registered | the pilot read a necessity power of 0.0002, so the pair cannot discriminate. The fast tier shows the effect of the leak only. In `tests/unit/test_classifier_ratio_controls.py`, `test_t_c1_no_unit_trains_the_model_that_predicts_it` shows no leak under unit folds. `test_m_c1_folds_over_stacked_rows_leak` shows a leak under row folds |
| censoring at a continuous policy node is covered at three cross-fitted nodes on the classifier route only | `mtp-pricing-censored` validates `LTMLE` and `SDR` with a correctly specified main-terms logistic censoring model, per-node retention of at least 0.58 and one plan. In-sample fits, the density route, other node counts, a continuous outcome, survival outcomes and pooled censoring with a continuous policy stay experimental. Its `lmtp` comparison is pending and would read this package's own joint ratio, so it cannot check the retention model |
| the tuned-cap rows `G41` cover additive shifts only | `mtp-tuning` and `mtp-tuning-extensions` fit `Shift(1.0)` with a tuned cap, and a `FittedPolicy` that returns shifts on `G41.ltmle_cross_fitted_fitted`. A fit with a `Scale`, `Piecewise` or declared `ModifiedPolicy` node, or a fitted node whose fold maps are not shifts, keeps its row and reads experimental, since no cell measured the Jacobian term or the piece code such a map adds |

### Vector nodes with a continuous component

Each visit applies the [categorical combination check](point-treatment-tmle.md#vector-treatments)
to rows still under observation and event-free entering that visit. A policy requests
a combination only on histories that follow its earlier rules and have positive weight.
A fitted policy requests it on the rows held out for that policy. The comparison uses
all eligible observations at that visit, including those in other folds.

A node can hold several treatment columns. A list of columns is one entry of `treatment=`, and
`continuous_treatment=` names the columns that hold a dose. A node with a dose and a categorical
column is a *mixed node*. Díaz, Williams, Hoffman and Schenck (2023), Section 2, let the
treatment at a node be a vector $A_t = (C_t, D_t)$. Their Theorem 1 gives the mean two readings
for a vector node. Each reading needs its own exchangeability assumption at every node.

| reading | the history at each node holds every common cause of | source |
| --- | --- | --- |
| modified treatment policy effect | the vector, the outcome, and the later covariates and treatments | Theorem 1 (ii) and Assumption 3; Williams & Díaz (2025) |
| stochastic intervention (LMTP-SI) | the vector and the next covariates, which at the last node are the outcome | Theorem 1 (i) and Assumption 2 |

`Identification.interpretations` records both readings (`tests/unit/test_mtp_interpretations.py`).

```text
LTMLE(regimens, ratio="classifier", ...).fit(
    frame,
    outcome="Y",
    treatment=[["flag1", "dose1"], ["flag2", "dose2"]],
    baseline=["W"],
    continuous_treatment=["dose1", "dose2"],
)
```

`LTMLE` and `SDR` fit a mixed node. Each regimen sets the node with a `JointPolicy`, which
[the point-treatment section](point-treatment-tmle.md#vector-treatments) defines. The policy
frame at the node holds the history. Each map reads the natural values of the components as the
table of that section states.

| item | rule at a mixed node |
| --- | --- |
| ratio | the joint ratio $g^d / g$ at the observed vector. It sits in the numerator of the cumulative product, as the ratio of a continuous node does |
| `ratio="density"` | the chain rule: the categorical mechanism, then a pooled-hazard density for each dose in `order`. A sum over the categorical preimages and Equation (3) for each dose give the induced density. `g_bounds` bounds the categorical factor in the running denominator |
| `ratio="classifier"` | the stacked classification of Section 5.4. The design holds the history, an indicator for each categorical component and the raw doses. The classifier cannot split the ratio, so `g_bounds` reaches no factor of the node |
| history of a later node | both components of an earlier node, with a dose as a dose column and a categorical component as its own drop-first indicators |
| a flag with a dose | the dose map of one mixed node reads the natural flag. Two consecutive nodes, a flag node and then a dose node, read the flag that the first node assigned. With an identity flag map the two readings coincide, and the fits are equal (W10) |

**What composes.** Each row has a witness in `tests/unit/test_longitudinal_mixed_node.py`.

| composition | status |
| --- | --- |
| censoring, whose retention reads both components of an earlier node | supported (W9) |
| survival outcomes and one-cause competing risks | supported. A one-cause fit equals the survival fit |
| weights, clusters with `id=`, cross-fitting | supported. A cluster stays whole, and the folds split units |
| `msm=` over joint-policy plans | supported. A saturated working model equals the separate fits |
| truncation replay, bootstrap, `subset`, `dumps` and `loads` | supported |
| `SDR` | supported on both routes, in sample and with folds that are each an exact copy of the law |
| a known randomizer on the `JointPolicy` or on one component | supported (W11, `tests/unit/test_vector_component_randomizer.py`) |
| `RiskRatioTilt` on a binary component | supported. It joins the product randomizer |
| a declared support for a dose, `continuous_treatment={name: Support}` | supported. The support is given the history, the categorical components and the earlier doses of the node. The fit checks each branch at the components it assigns (`tests/unit/test_mtp_vector_support.py`) |

[Scope and refusals](scope-and-refusals.md#vector-treatments) lists what a vector refuses and
gives the reason for each refusal.

**Evidence.** `tests/unit/test_longitudinal_mixed_node.py` checks the estimate and the influence
curve of every plan on the two-node mixed law of `tests/discrete_law_longitudinal_mtp.py`
against the g-formula and its complex-step Gateaux derivative (W3). The law gives each node a
flag and a dose on the grid $\{0, 1, 2\}$. W4 sets the flag and gates the dose on the natural
flag. Its law moves the estimand by more than $10^{-2}$ between that reading and the reading of
the assigned flag. W5 checks that the later history holds both components.

`tests/unit/test_longitudinal_mixed_node_mutations.py` holds the mutation controls, and each
control moves a witness by more than $10^{-4}$. They drop the flag or the dose from the
classifier, read the assigned flag, drop the earlier flag from the history, read the kind off the
first component only, and drop a component from the censoring or outcome design.
`tests/unit/test_vector_density_route.py` repeats the plans on the density route and adds an
ordered plan on a law with two doses per node. The registered study is
[`vector-mtp`](method-evidence/vector-modified-treatment-policies.md).

### One baseline treatment held over the nodes

A point-treatment survival analysis has one treatment decision, at baseline, and an event process
over $K$ visits. Declare it with one column name: `treatment="A"` on `LTMLE.fit`,
`LongitudinalData.from_frame` and `LongitudinalTreatment`. Node 1 is the decision. Each later node
is an *identity node*.

| item | rule |
| --- | --- |
| identity node | its plan value is the observed node-1 value, and its factor is exactly one in the ratio numerator and in the denominator. It fits no model, it is never a policy or modified treatment policy node, and it adds no block to any mechanism or outcome design |
| node count | a survival outcome gives one node per event column. An end-of-study outcome takes the count from `censoring=`, else from `time_varying=`, else it is one. Lengths that disagree raise `DataError` |
| regimens | each regimen resolves on node 1, once, on the node-1 history. A static plan that repeats one label over the nodes reads as that label. Any other plan of more than one node raises `ValueError` before any learner |
| plans at node 1 | an arm, a known rule, a known stochastic policy, or a modified treatment policy (categorical or continuous), as for an ordinary node 1 |
| identification | without $L_t$, Benkeser, Carone and Gilbert (2018), Section 2.3. With $L_t$, Díaz, Williams, Hoffman and Schenck (2023), Theorem 1, with the identity policy $d_t(a_t, h_t) = a_t$ at $t \ge 2$ |
| influence curve | the shipped telescoping curve, with $H_t = 1\{A^d = A\}\,(q_1/g_1) \prod_{s \le t} 1\{C_s = 1\}/c_s$. For an arm or a rule, $q_1/g_1 = 1/g_1(d \mid W)$, which is $H_k$ of Benkeser et al. (2018), Section 4 |
| end-of-study outcome | the same held design with the shipped end-of-study recursion. Without $L_t$ it equals point TMLE with `delta=` and $\Delta = C_1 \cdots C_K$, because with saturated nuisances the curve keeps only its last term |
| report | `summary()` prints the treatment as `A, given at baseline` and each plan as held from baseline, and `summary(detail="full")` adds the number of time points it is held over. The nuisance report shows `LONGITUDINAL_HELD_DECISION` in place of a treatment row at each identity node. No support row lists a held baseline treatment with `bootstrap`, so the percentile interval is shown and carries the label `experimental` |

The wide layout with one treatment column per node gives the same fit when the later columns copy
node 1. With cell-mean learners at one fold the copied fit's later factor is exactly one, so the
two agree to the last bit. With a penalized treatment learner the copied fit's later factor is not
one, and the two fits differ.

`lmtp` with `trt` of length one evaluates every node's regression at the shifted treatment. For a
policy that is not idempotent, such as a stochastic draw or `a - 1`, that applies the policy once
per node, which is a different estimand. Copied treatment columns with the identity policy after
node 1 reproduce the held estimand in `lmtp` (`point-treatment-survival-policies`).

| test module | what it checks |
| --- | --- |
| `tests/unit/test_point_survival_law.py` | the estimate against the g-formula of `tests/discrete_law_point_survival.py`, the curve against its Gateaux derivative, and the held fit against the copied-column fit |
| `tests/unit/test_point_end_of_study_law.py` | the same three identities on the end-of-study law, and the point-TMLE reduction |
| `tests/unit/test_point_policy_mtp.py` | a policy and a modified treatment policy at node 1. A mutation that makes the identity nodes policy nodes fails the Gateaux check |
| `tests/unit/test_point_survival_mutations.py` | the other witnesses and mutations |

### Time-to-event input

`LongitudinalData.from_time_to_event` and the design `TimeToEvent` read one row per unit: a time,
an event code (`0` for censored), one baseline treatment and the baseline covariates. Node $k$
covers the interval $(g_{k-1}, g_k]$ of a grid $0 = g_0 < g_1 < \dots < g_K$. The rules follow the
visit structure of Benkeser, Carone and Gilbert (2018), Section 2.1.

| unit | nodes |
| --- | --- |
| an event of cause $j$ at $T \le g_K$ | the event at the node $k$ with $g_{k-1} < T \le g_k$ |
| censored at a grid time $g_j < g_K$ | observed through node $j$, then censored |
| an event or a censoring after $g_K$, or censored at $g_K$ | event-free and observed through node $K$, the administrative end. This is the `survtmle` `t0` convention (`makeDataList.R`) |

An event and a censoring at one grid time are ordered event first, as `survtmle`, `tmle3` and MOSS
order them. `grid=None` needs integer times and uses $g_k = k$ up to the largest event time. Each
regimen and cause costs $K(K+1)/2$ sequential regressions, so a default grid on day-level times can
hold thousands of nodes. `summary()` prints the grid. On a gridded fit, `horizons=` and the `tau`
of `rmst` take grid times, `curve()` reports the grid time in its `time` column, and `to_frame()`
adds a `time` column. A parameter name keeps the node index. `continuous_treatment=True` declares
the treatment a continuous dose. Node 1 then fits one conditional density, and a regimen is a
modified treatment policy.

A censoring time strictly between two grid times is refused. Such a time cannot be ordered against
the events of its interval, and both conventions are biased. Declare the grid at the visit times.

Take one interval $(0, 1]$, an exponential event time with rate 0.3 and an independent exponential
censoring time with rate 0.2. The truth is $P(T \le 1) = 0.259$. The rule that censors the unit
inside the interval estimates 0.280. The rule that observes it through the interval estimates
0.236. `test_both_off_grid_censoring_conventions_are_biased` derives the three numbers in closed
form.

Each refusal of the input is raised before any learner.

| trigger | type |
| --- | --- |
| a time that is missing, not finite, or at or below zero | `DataError` |
| `grid=None` with a time that is not an integer | `DataError` |
| a grid that is not strictly increasing, positive and finite | `ValueError` |
| an event code that is missing, negative, not an integer, or not named by `causes=`; a cause with no event at or before $g_K$ | `DataError` |
| a horizon or an RMST time off the grid, or past $g_K$ on a declared grid | `ValueError` |
| `time_varying=` on `TimeToEvent` | `CapabilityError`, code `api_redirection` |
| a censoring time between two grid times | `DataError` |

`to_time_to_event()` returns each unit's grid time and event code. It is the inverse map on a law
whose times sit on the grid. `tests/unit/test_time_to_event_input.py` checks one refusal per row
and the round trip on two grids. It also checks the long fit against the wide held fit. Floor
binning and the censor-first map are its mutations, and each one misses the truth.

[Discharge to readmission](../examples/discharge-to-readmission.ipynb) applies this input to
readmission times on a grid of check days.

### Long-panel input

`LongitudinalData.from_long_panel` and the design `LongPanel` read one row per unit and decision
time. A row holds the covariates measured before its decision, the decision, and the censoring
indicator of the node. The reader reshapes the rows into the wide arrays and calls
`LongitudinalData.from_frame`, so the wide checks apply unchanged. The estimand, the recursion, and
the influence curve are those of the wide layout. One unit is one observation, and `cluster=` maps to the cluster
contract. The targeting options apply at each node, as they do on the wide layout.

| item | rule |
| --- | --- |
| node | the $t$-th decision time, counted from 1. `times=` declares the grid in time order and cannot coarsen it. Without it the reader sorts the times, which must be numbers, dates or durations |
| generated column | `"column@t"` for the treatment, each time-varying column, the censoring column, each event column and each known probability column. `PanelLayout` keeps the original time labels |
| unit order | the sorted unit identifiers. Unsorted input gives the same container |
| history | the baseline columns and the time-varying columns of nodes 1 to $t$. Every $L_t$ block adds columns to the history design of every later node |
| text and category covariates | expanded on the long frame, before the reshape, into indicators `f"{column}__{level}"` for every sorted non-null level but the first, so a time-varying column has one level set at every node. A null is `nan` in each indicator. The wide layout encodes the same way, and `LongitudinalData.encodings` records both. A category of numbers is read as labels. More than 50 levels, or a level containing `@`, is refused |
| leaving the study | censoring 0 on the last row of a unit that left, or the event row. A row after that row is refused |
| event and censoring | an event value on a row whose censoring is 0 is refused on both layouts, because the order at a node is $A_t, C_t, Y_t$ |
| leading missing values | a time-varying column with no value at the first nodes starts at its first recorded node. `PanelLayout.omitted` records the nodes left out |
| report | `summary()` counts units rather than rows, and `summary(detail="full")` adds the `PanelLayout.describe()` text under Settings |
| inverse | `to_long_panel()` returns one row per unit and node in the study. It normalizes the weights to mean one, leaves a screened-out covariate missing, and omits the known probability columns |

A time-varying column is measured before the row's decision, and the declaration states it. A
rule at node $t$ reads the columns of nodes 1 to $t$ through `each_node`. The reader refuses what
the data can show: a unit-level column that varies, a covariate that copies the outcome, and a
time-varying column that stops being recorded.
The [scope and refusals](scope-and-refusals.md) page lists them. The registered evidence for fits
of three to five decisions is in [three to five decisions](#three-to-five-decisions).

`tests/unit/test_long_panel.py` checks the round trip on irregular censoring and unsorted input,
one refusal per row of the table, and the equality of `LTMLE` and `SDR` fits on the adapted panel
and on the equivalent wide frame. The `LTMLE` comparison also checks a nonzero targeting update, so
the equality is not between two plug-in estimates.

### A censoring node with no censoring

A censoring node at which no eligible unit is censored has the fixed factor one and fits no
learner. The eligible rows are the rows at risk before the node with positive weight. On the long
layout node 1 always has this shape, because every censoring time is at least $g_1$. A cross-fitted training
fold with no censored unit predicts one, its empirical rate. The nuisance report shows
`LONGITUDINAL_NO_CENSORING`, or `LONGITUDINAL_NO_CENSORING_IN_FOLD` beside the node's row.
`survtmle` sets `G_dC = 1` at `t = 1` and has a `noCens` branch for the same case. Before this rule a
standard classifier raised on the constant target. `tests/unit/test_no_censoring_node.py` removes
the rule and sees that error return.

### A node with no event

The [check on a sum of incidences](#when-every-follower-has-had-an-event) can also withhold
a derived interval when the individual causes vary.

At each reported horizon, the final observed outcomes of followers with positive weight
and nonzero clever covariate are checked in their original units. A single value within
[numerical tolerance](inference.md#small-sample-scale), including a constant cost inside
the range, gives `constant_node_plugin` outside the supplement's reach. A contrast or
an iterated-mean working-model coefficient that reads that regimen and horizon inherits it.

When these outcomes vary, group the scored rows by the treatment received at each
categorical visit through the horizon, even at a visit left natural by the plan. For an
event, restrict to followers still at risk and use this cause's event at the horizon.
One nonempty level with a single value normally withholds the mean's interval.
This includes two levels constant at different values.

An unpooled single-event hazard `LTMLE` can keep an individual risk interval
within the supplement's reach. Every constant level must have value zero.
For each such level at any visit, every scored row with nonzero coefficient
must belong to a zero-event path at the reported horizon with order, mass
and a loading for this risk. An earlier empty path alone cannot qualify.
All ordinary checks still apply, including the unseen-history check with
the binomial part alone. Functions carry the node loadings. The band still
excludes supplemented estimates. This exception does not extend to repeated
splits, cluster or replicate inference, or pooled hazards.

A level with only events keeps the refusal on the mean. A
[direct risk difference](inference.md#a-difference-with-a-constant-treatment-level)
checks its own net coefficients among observed followers still at risk at
the horizon. Earlier events cannot supply variation there. The fit keeps
the full allowance and checks separation independently. The difference
stays out of the band.

The ratio exception covers eligible iterated risks and final binary outcomes
under fixed or known deterministic plans. It excludes hazard fits.

The check skips the observed course, a continuous or mixed node,
separable effects and parametric simulation. A treatment set once counts at visit one.

A policy leaves a categorical visit unchanged only if every branch of positive probability
preserves every input level at each positive-weight history still at risk, including those
missing a later outcome. A joint policy must also leave its doses unchanged. Equal tilt
factors preserve a visit. A declared rule or stochastic assignment still counts if it
happens to match the observed law. Each split and each bound replay uses its own scores.
A pooled isotonic value reads all horizons in its block, including a middle value that
did not move. The band omits withheld members.

A working model checks each coefficient on the rows it loads on within regimen, cause
and horizon, together and within each separate part. Each part uses the same rounding
tolerance, set by the largest absolute scored outcome that coefficient reads in the cell. See
[the longitudinal projection](msm-projections.md#the-longitudinal-projection).

Separate fitted lines for two groups are checked separately. With columns 1, V and Z,
the groups share the Z slope. A constant outcome within V = 1 at one treatment level can
then go undetected. In a cost example the interval for V covered the true value in 0 of
29 such samples. Count followers with observed outcomes at the horizon and list the
smallest and largest outcome by V and treatment received at each visit. For events,
include only followers still at risk and use the event of interest at that horizon.
Equal limits in a nonempty group deserve attention even when the fit shows an interval.

In 60 samples of 600 people, an indicator for a group of 8 lost its interval 19 times.
For groups of 12, 20 and 40 the counts were 15, 3 and 0. With effect coding the intercept
also depends on that group and loses its interval too.

The check uses outcomes at the horizon. An earlier visit without an event can go
undetected by an iterated mean when later events enter the carried response (X386).
An earlier prediction carried back from a regression can be constant inside the range
without this defect.

For a node regression, check the target on the fitted rows with positive observation weight.
If every such row holds exactly 0 or every row holds exactly 1, the regression predicts that
value without fitting a learner. For example, suppose that at visit two the three followers
still at risk have outcomes $(0,0,1)$ and weights $(1,1,0)$. The fitted hazard is zero.
The third follower contributes nothing to the weighted score. Even a weight of $10^{-12}$
on that follower would make the target vary.

Each outer fold checks its own training rows. The pooled check reads the regression targets
stitched across held-out rows, so one constant training fold need not make the node constant.
An intercept fluctuation skips the solve only if the initial predictions also equal the
endpoint on the positive-weight rows of that solve. A replicate refit uses its own weights.
Rows of weight zero stay in the panel, so deleting them can change the split.
The [variance correction](inference.md#influence-curve-variance), follower counts,
overlap shares, SDR target ranges and bounds check on declared chances use positive
observation weights. A mixed policy that declares an identity on every active branch
has treatment ratio exactly one where supported, before bounding the categorical
factor and accounting for censoring. A computed ratio close to one can still be trimmed.

| case | result |
| --- | --- |
| fitted risk of 0 or 1, including zero risk when no positive-weight follower had the event through the horizon | no interval or p-value. The risk takes `out_of_range_plugin` unless an earlier status already withholds inference. A contrast against it also loses its interval |
| a node of the recursion read a constant, at a horizon with events at other nodes, inside the supplement's reach | the point estimate stands, and the variance adds the node-variance supplement below |
| the same, outside the reach | the point estimate stands. The node's term of the influence curve is zero, so the parameter takes the `constant_node_plugin` status |
| the followers of one outer training fold all hold 0, or all hold 1 | that fold's regression is the value. The pooled fluctuation then bounds its predictions as it does any prediction |
| pooled `LTMLE` with `msm=` when all fitted followers of a cell, including those of weight zero, hold 0 or all hold 1 | `CapabilityError`. The pooled logistic fluctuation would move the value into its bounds |
| a pseudo-outcome that holds one value inside $(0, 1)$, such as an intercept-only regression carried back | not read by this rule. The learner fits it and the fluctuation moves it, so a fit that ran before the rule keeps its numbers |

The pooled working-model refusal keeps all fitted rows because refusing an entire fit can
discard an estimable reference coefficient. When only the positive-weight followers agree,
the pooled update can move the endpoint into the interior. A difference that reads that
cell can lack a variance contribution. Dropping a cell can change the common bound,
the pooled score and the earlier regressions.

**Survival projections with SDR or IPSI.** The project withholds the interval of each
coefficient that reads a regression target fixed at zero or one. Check each plan, cause
and horizon separately, pooling the positive-weight training rows across folds. An empty
selection gives no hit. An early visit without events can have a varying target because
the regression carries later risks back. A constant strictly between zero and one also
leaves this check clear.

For each term, the inverse derivative of the projection score maps the design rows to
coefficient loadings. A single nonzero loading on a live row of the cell suffices, even
if the observed treatment of that person differed from the plan. The numerical check
scales columns and compares loadings relative to the largest magnitude for that term
within the block. Its tolerance is the larger of a fixed minimum and a multiple of
machine precision times the scaled design's condition number. A tiny positive loading
can disappear. If the calculation fails for a term, it counts as reading the cell.

In a check with two plans requiring the same uncommon second treatment, both plans had people under observation
and no second event in 105 of 3,000 panels. Of the 105 previously shown intervals for
the difference, 29 covered the true difference of 0.0432. This measures coverage
conditional on that selection only. A proposed exception based on fitted treatment
probabilities showed 40 intervals without a caution when the treatment model was wrong.
Only 31 covered. The project uses no such exception.

A node's term of the influence curve, $C_{t,i}(Z_{t,i} - \bar Q^*_{t,i})$, is identically zero
when the node reads a constant. The true residual variance there can still be positive, so the
plug-in standard error leaves that node's variance out.

**The node-variance supplement.** The fit also holds the node's hazard at 0. Where the true hazard
is $d$, the estimate is off by $d$ times the share of the plug-in that rests on the node. The
supplement adds a variance that reaches this error. It works cell by cell. A cell is a node, a treatment
level or path, and the units at risk there (rows, or clusters on a fit with `id=`).

With no event among $m$ independent units, the exact one-sided $1 - \alpha/2$ upper limit of the
hazard is $\hat h(m) = 1 - (\alpha/2)^{1/m}$. A common risk is needed
to apply that limit to every row. With unlike risks, large weights or clusters can
concentrate variance on high-risk rows. The uncapped binomial term uses $\hat h(1-\hat h)$,
the largest variance up to the limit only if $\hat h\le 1/2$ (at least six units at 95%).
Otherwise the maximum is $1/4$, as used in the reach calculation.
A cluster holds no event with probability at most
$1 - h$ whatever the dependence inside it, so the clustered limit needs no dependence model. All ones
is the mirror image. Three quantities of row $i$ turn the limit into a limit of the error:

- $C_i$, the weighted clever covariate, with the bounded treatment chance;
- $M_i$, the plug-in mass: the row's weight, times the plan's probability of the cell for the row,
  times the fitted probability of being event-free before the node;
- $\omega_i$, the weight at the plan: the clever weight the plan would give the row in the cell, with
  the treatment chance before `g_bounds` and `ratio_trim`. Every row at risk has one, whether or not it
  follows the plan.

The reach limits the error the cell can hide:

$$R = \max_c\; \hat h(m(c))\, \max\Big(n^{-1}\sum_{\omega_i \ge c} M_i,\;
n^{-1}\sum_{\text{cell},\, \omega_i \ge c} |C_i|\Big), \qquad \hat h(0) = 1,$$

where $m(c)$ counts the units of the cell that hold a row with $C_i \ne 0$ and $\omega_i \ge c$. With a
known mass and true treatment chances, the limit has the stated level when the units share one hazard.
For unlike hazards it is an approximation. It needs many units at least as heavy as the heaviest ones
that hold risk, and weights that no clipping or trimming lowers. The default `g_bounds` can clip a
cumulative probability too.

The cuts matter when the weights differ. A few followers with a large weight can carry the estimate, and
one count over the whole cell would hide them among many followers with a small weight. "No event"
limits how many rows of a stratum can be at risk, which is the stratum's mass over its weight, so the
cuts run by weight. When a cluster holds more than one such row in the cell, a second set of cuts
orders the clusters by their total $|C_u|$, because the rows of a cluster can share one fate, and $R$
is the larger of the two.

The cuts compare the weights $\omega_i$, multiplied by the share of rows with a positive observation
weight, after rounding to nine significant digits. When two of these products nearly agree, rounding can
join them in one cut or keep them apart. The interval can then change materially when the rows are
reordered or the observation weights are rescaled, although the estimated risk stays the same. If a fit
has such weights at a boundary node, refit it both ways with the same folds and compare the estimated
risks and the interval limits. If only the limits differ, the wider interval is the cautious choice.

Each unit $u$ carries the loading $\ell_u = \kappa\, k \sqrt{p(1-p)} \sum_{i \in u} |C_i|$, with
$p = \min(\hat h(m), 1/2)$ and $k$ the residuals the node dropped (the causes held at zero, plus one
for a cell held at one). The factor $\kappa \ge 1$ is the smallest for which
$z\, n^{-1} (\sum_u \ell_u^2)^{1/2} \ge R$. An estimate with gradient $\lambda$ over the levels adds

$$\hat\sigma^2_{node} = n^{-2} \sum_u \Big(\sum_t \sum_r |\lambda_r|\,\ell_{r,t,u}\Big)^2$$

when clustered, and $n^{-2}\sum_u \sum_t (\sum_r |\lambda_r| \ell_{r,t,u})^2$ on independent rows,
whose residuals at different nodes are uncorrelated martingale increments. On the hazard path
$C$ is the clever weight at the node, which bounds the coefficient of every residual of the cell.
The reported variance is $\hat\sigma^2_{IC} + \hat\sigma^2_{node}$, on the interval scale and
reference the estimate already uses, and `variance_source` reads `"boundary_node"`
(`cleverly.inference.node_variance`). `tests/unit/test_boundary_node_reach.py` checks the reach
against an enumeration of every cut, and seven wrong orders or counts fail there.
`tests/unit/test_boundary_node_mass.py` checks the mass on both algorithms.

At three kinds of node $\omega_i$ is not known for a row that does not follow: every node of a modified
treatment policy, an iterated-mean fit with `ratio_trim`, and an iterated-mean node at which the plan
draws the treatment. There the cuts run by $|C_i|$, and the rows that carry no weight come last.
A cell in which no row has $C_i \ne 0$ adds nothing. An estimate at 0 or 1 reports no interval, and its
diagnostic standard error uses $\hat h(1-\hat h)$ with $\kappa = 1$.

In `tests/unit/test_boundary_node_variance.py` a central difference of the estimate in one
unit's weight, on cell-mean learners, gives the coefficient of the last node's residual without
reading the clever weight, and it equals the clever weight to $10^{-6}$; a stored weight off by
half, or without its censoring inverse, fails that check.

**What it claims.** On the scale of the risk, take one hidden cell beside a known rest, with a known
mass and true treatment chances. The error exceeds $R$ with probability at most $\alpha/2$ when the
rows of the cell share one hazard, at any $m$. For any hazards the same holds approximately, when the
heaviest group of rows that holds risk has many units. With clusters it holds with the cluster as the
unit, when `g_bounds` clips no chance. Where the cuts run by $|C_i|$, both statements need a weight
that `g_bounds` and `ratio_trim` leave alone.

In large samples, at a law whose node hazards lie in $(0, 1)$ and whose node risk sets grow with $n$, a
flagged node has probability at most $(1 - h_{min})^{cn}$, and the supplemented interval differs from
the ordinary one only on that event. At a true hazard of exactly 0 the node term is zero and the
supplement only widens a correct interval.

**What it does not claim.**

- The weights are fitted. A treatment model that gives a thin stratum too large a chance of treatment
  puts the rows in the wrong order, and the reach misses that stratum. The same holds where the cuts run
  by $|C_i|$ and `g_bounds` or `ratio_trim` lowers that weight. The gap has no general size. In one
  constructed sample of 5,000 rows a plan treats 99% of a stratum in which 1% are treated, and the 19
  treated rows there show no event. The true risk is 0.240. Without a bound the interval is 0.158 to
  0.241. With `g_bounds=(0.25, 1)` it is 0.185 to 0.208.
- The reach takes the largest cut and does not add the strata. It can fall short when a stratum with few
  followers or none holds risk and a second stratum holds risk as well.
- The mass is estimated from the followers of earlier nodes, so it is too small when they had more
  events than expected.
- The supplement does not repair truncation.
- The limit uses the fit's `alpha`. An interval read later at another level keeps it.
- Coverage where no node is flagged, but one or two events carry the estimate, is a limit of the
  ordinary interval ([F31](../roadmap.md#f31-inference-at-a-boundary-node-estimate)).
  [`thin-node-supplement`](method-evidence/thin-node-supplement.md#limitations) reports it on thin
  laws.

The supplement also reaches `SurvivalDRTMLE(guard=())`, which runs hazard `LTMLE`. With the drift
correction the curve carries residual-regression terms at the node, and the fit is outside the
reach.

The registered study [`boundary-node-ltmle`](method-evidence/boundary-node-ltmle.md) measures it.
[`thin-node-supplement`](method-evidence/thin-node-supplement.md) measures it on the hazard path where
few units, or few heavy units, show no event. Its interval covers there at the visit that each law
gates. With a wrong hazard model and few treated rows it covers too rarely at later visits.
A supplemented estimate carries the support label its fit already has, with one exception. The studies
[`hazard-multinode`](method-evidence/hazard-multinode.md),
[`hazard-time-varying`](method-evidence/hazard-time-varying.md),
[`hazard-time-varying-multinode`](method-evidence/hazard-time-varying-multinode.md) and
[`survival-node-bounds`](method-evidence/survival-node-bounds.md) counted a fit with a flagged node as a
lost draw. Under their rows a supplemented estimate therefore reads `experimental`, and so does a
contrast that reads it. The run of `boundary-node-ltmle` used
$\hat h(1-\hat h)$ over the whole cell with $\kappa = 1$, so its intervals are never wider than the
ones that ship now. Its gates read only what
the supplement changes: coverage on the draws where node 4 is flagged, bias, and a zero-hazard
cell. Every gated row passes. On the iterated-mean path at n = 200, the supplemented interval
covers every one of the 2,039 draws where node 4 is flagged under `always`. The interval without
the supplement covers 0.830 of them, and the same estimate with the flagged node's true variance
added covers 346 draws more than it, an exact 99% lower end of 0.149 against the declared 0.05.

On the hazard path, which targets a held baseline treatment only, a flagged node carries a small
share of the variance, so no such paired control has power. Law B measures the coverage of the
hazard-path interval on draws with a flagged node, and the coefficient bound rests on its unit
witness.

The supplement is a bound, so it costs width. In the recorded run, on the flagged draws of the law A
cells, the interval for the risk under `always` was 1.6 to 1.8 times as wide as the one with the
node's true variance, 3.2 times in the zero cell, and 1.07 times on law B. The primary's
standard-error ratio read 1.26 for the risk under `always` and 1.17 for the contrast, above the 1.20
band's upper end or with an interval reaching past it, and their coverage read 0.927 and 0.947. The
shipped supplement reads 1.66 and 1.47 on the same draws
([the recorded run](method-evidence/boundary-node-ltmle.md)). Those two SE-ratio legs were declared red
before the run under the owner `X54-supplement-width`. A draw on which no node is flagged or supplemented
keeps the ordinary interval at a node with one or two events. The study publishes that coverage,
whose exact lower end falls below 0.90 at n = 100 and 200, as F31's rare-event limit and not as a
failure of the supplement (`tests/canonical/boundary_node_ltmle/regenerate.py`).

A [binary rule mean](inference.md#a-binary-rule-mean-with-a-constant-final-level) can instead
lose variation at just one final treatment level. Its separate allowance uses the preceding
treatment and retention probabilities. For a whole node without cell mass the diagnostic
spread uses the largest Bernoulli variance up to the hazard bound, capped at one quarter.
The unseen-history decision still uses the variance at the bound.

The supplement covers an `LTMLE` iterated-mean or hazard fit of a binary outcome or event, with
one fold draw, the default variance, and no isotonic projection, fold average, learned rule or
separable intervention. A hazard fit with covariates measured after baseline is outside it: its
curve adds at each node the residual of a regression of the future, which no binomial bound
covers. Every other fit keeps `constant_node_plugin`, and its warning names what
is missing (`BOUNDARY_NODE_OUT_OF_REACH` in `cleverly._inference_status`).

| output | what it shows |
| --- | --- |
| the fit | one `DataWarning` per kind: the supplemented parameters, and the `constant_node_plugin` ones with the reason. `boundary_node_parameters(result)` and `constant_node_parameters(result)` list them |
| `to_frame()` | `variance_source`, `influence_curve_std_err` and `boundary_node_std_err` beside the reported standard error |
| a contrast, a ratio, `rmst()` and `rmtl()` | the supplement at their own gradient, through the same loadings |
| `covariance()` | `CapabilityError`: the supplement bounds each functional's variance and is not a quadratic form |
| the simultaneous band | the other parameters only. The multiplier process does not carry the node term, and the summary and the curve plot name the parameters it leaves out |
| `n_bootstrap=` | a diagnostic range for each supplemented parameter, and the bootstrap sup-t band leaves it out. Every row resample keeps the flagged node's one value, so the bootstrap cannot see the variance the supplement bounds; the summary's `bootstrap_diagnostic` note says so |
| `diagnostics.score_equations()` | unchanged: each node's relative score is read on the curve, which the supplement does not enter |
| `refute()` | the reported standard error, supplement included. A placebo refit permutes treatment, so the refitted arm can hold events at the node, and the supplement is then part of the spread the reading compares. For a refit that keeps the node's one value, such as an added common cause or a subset, the larger scale makes the reading conservative |
| a `constant_node_plugin` parameter | as an estimate with no interval: `-` in `summary()`, NaN in the inferential columns of `curve()` and `to_frame()`, the plug-in spread in the `plugin_` columns, and out of the band |

[F31](../roadmap.md#f31-inference-at-a-boundary-node-estimate) keeps the kinds outside the reach
and the rare-event regime.
The nuisance report shows `LONGITUDINAL_CONSTANT_TARGET` in place of the node's row, with the
regimen, the cause and the horizon. A cross-fitted training fold that reads a constant while the
sample does not adds `LONGITUDINAL_CONSTANT_TARGET_IN_FOLD`, which names the folds, and the node's
row stays.

`tests/unit/test_event_free_node.py` checks the zero risk, the status of each flagged parameter,
the omission rows and the absent learner fits. One mutation removes the rule and sees the bounded
fluctuation move the risk off zero. Another removes the status and sees the interval $[0, 0]$
return. `tests/e2e/test_ltmle.py` checks the fold-level omission, and its mutation removes the
in-fold reading and sees the omission go.

### Hazard-based survival targeting

`survival_model="hazard"` models a survival or competing-risk curve through its discrete
cause-specific hazards. The iterated-mean recursion targets each horizon in its own backward pass,
so its curve can decrease. A hazard fit reads every horizon from targeted hazards. Its one-step
algorithm reports a curve that never decreases. The implementation is
[`longitudinal/hazard.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/longitudinal/hazard.py).

The symbol $r$ indexes a regimen, $j$ and $l$ index a cause, $k$ is a
node, and $t$ is a reported horizon.

| item | contract |
| --- | --- |
| design | one baseline treatment held over every node (`treatment="A"` or `TimeToEvent`), or a categorical treatment at several nodes ([a treatment at several nodes on the hazard path](#a-treatment-at-several-nodes-on-the-hazard-path)). The held treatment is categorical, or continuous or a vector with a dose under a modified treatment policy. The outcome is a survival or competing-risk outcome. A covariate measured after baseline is taken under `targeting="one_step"`, on a held design and beside a categorical treatment at several nodes ([covariates after baseline on the hazard path](#covariates-after-baseline-on-the-hazard-path)). Every other design is refused before any learner ([hazard and isotonic refusals](scope-and-refusals.md#hazard-and-isotonic-survival-refusals)) |
| regimens | a static arm, a known rule $d(W)$, or a known stochastic policy $q(a \mid W)$ at the baseline decision. A static arm is $q = \delta_a$, and a rule is $q = \delta_{d(W)}$. A modified treatment policy at the baseline decision is targeted by its own weighted walk ([a modified treatment policy on the hazard path](#a-modified-treatment-policy-on-the-hazard-path)). With a treatment at several nodes, a regimen sets a static arm, a known rule of $W$ or a known policy at each node |
| estimand | $\psi_{r,j}(t) = E \sum_a q_r(a \mid W) F_j(t \mid a, W)$, the estimand of the [held design](#one-baseline-treatment-held-over-the-nodes). Contrasts, ratios, the survival view, `rmst` and `rmtl` derive from it as on an iterated-mean fit. No parameter name changes |
| identification | no unmeasured confounding of $A$ given $W$, censoring at random given $(A, W)$, and positivity. Moore and van der Laan (2009), Section 2. Cai and van der Laan (2020), Section 2 |
| hazard | $\lambda_l(k \mid a, W) = P(\text{cause } l \text{ at } k \mid \text{uncensored through } k,\ \text{event-free before } k,\ A = a,\ W)$. Then $S(k) = \prod_{s \le k}(1 - \sum_l \lambda_l(s))$ and $F_j(t) = \sum_{k \le t} S(k - 1)\,\lambda_j(k)$ |
| initial fit | the sequential pseudo-hazards of `survtmle` (`hazards_estimate.R`). Cause $j$ at node $k$ regresses its event on the rows at risk with no event of an earlier cause. Then $\lambda_j = \rho_j (1 - \sum_{i < j} \lambda_i)$. `outcome_learner` fits each node and cause, and the fit predicts every treatment level for every unit |
| influence curve | $D_{r,j,t} = \sum_{k \le t} \sum_l h^{r,j,t}_l(k, A, W)\,R_k\,(dN_l(k) - \lambda_l(k \mid A, W)) + \sum_a q_r(a \mid W) F_j(t \mid a, W) - \psi_{r,j}(t)$. $R_k$ indicates a unit uncensored through $k$ and event-free before $k$ |
| clever covariate | $h^{r,j,t}_l(k, a, W) = \frac{q_r(a \mid W)}{g(a \mid W)\,G_k(a, W)}\,1\{k \le t\}\bigl[1\{l = j\} - \frac{F_j(t \mid a, W) - F_j(k \mid a, W)}{S(k \mid a, W)}\bigr]$, with the retention $G_k = \prod_{s \le k} c_s$. Moore and van der Laan (2009), (11) to (16), at one cause. Rytgaard and van der Laan (2024), Section 3.1 |
| submodel | the multinomial logistic fluctuation $\eta_l(\epsilon) = \eta_l + \sum_m \epsilon_m h^m_l$ of the softmax logits $\eta_l = \log(\lambda_l / \lambda_0)$. $\lambda_0$ is the probability of no event. In a full cell (a cell whose followers all have an event), $\lambda_0 = 0$ and the softmax runs over the causes alone, $\lambda_l = e^{\eta_l} / \sum_m e^{\eta_m}$. At one cause the submodel is (10) of Moore and van der Laan (2009) |
| bound | the fit clips the logits into $[\operatorname{logit}(f), \operatorname{logit}(c)]$ after every update, with $f$ and $c$ the [outcome floor and ceiling](#the-outcome-floor-over-time) of `alpha=`. When a unit's largest logit at a node passes the upper end, every cause logit of that unit and node first moves down by the same amount, so the largest sits at the bound and each ratio $\lambda_j / \lambda_l$ is kept. Each logit is then clipped from below. With one cause this is the plain clip. So $\sum_l \lambda_l < 1$ holds, and no renormalization follows a clip |
| inference | the influence-curve variance and the multiplier band over the reported parameters, as on an iterated-mean fit. With `id=`, the cluster sums and the fit statuses of [clusters](#clusters) apply |
| cross-fitting | with `n_folds > 1`, the hazards, $g$ and $G$ are out of fold. One pooled targeting then runs over every row |

`outcome_learner` is the hazard learner on a hazard fit. On a design with baseline covariates only,
`pseudo_learner=` is refused (H6), because the fit regresses the event indicator at each node and
fits no pseudo-outcome. With a covariate after baseline it fits the regressions of the future
([covariates after baseline on the hazard path](#covariates-after-baseline-on-the-hazard-path)).
Every arm is targeted together, so the score of every contrast is solved.

`SurvivalCTMLE` runs this per-horizon targeting on a collaborative selection of its treatment and
censoring models, one arm at a time
([collaborative TMLE: time-to-event outcomes](collaborative-tmle.md#time-to-event-outcomes)).
Its paper checks for the event before censoring within an interval, while a node here puts
censoring first. A wide panel coded in the paper's order records a loss after interval $k$ at the
next node's censoring column. These two units are event-free through interval 1, and the second is
lost after it:

| unit | `C1` | `Y1` | `C2` | `Y2` |
| --- | --- | --- | --- | --- |
| followed to the end, event at 2 | 1 | 0 | 1 | 1 |
| lost after interval 1 | 1 | 0 | 0 | missing |

`TimeToEvent` places a censoring at grid time $g_j$ at node $j + 1$ in the same way.

#### Two algorithms

`targeting=` chooses the algorithm. Both stop on the relative score. That score is each target's
score divided by its scale $\operatorname{mean}(\lvert w \rvert \sum_l \lvert h_l \rvert)$ over the rows at risk.

Both algorithms take the targeting rules of point-treatment TMLE.
"Targeting rules on the hazard walk" below states how.

| item | per horizon, `targeting="iterative"` (default) | one step, `targeting="one_step"` |
| --- | --- | --- |
| source | Moore and van der Laan (2009), Section 4.1. Benkeser, Carone and Gilbert (2018), Appendix. `survtmle` `method = "hazard"` | Cai and van der Laan (2020), Section 5, Algorithm 2. Rytgaard and van der Laan (2024), Sections 3.3 and 3.4 |
| targets | every regimen and cause at one horizon | every regimen, cause and reported horizon together |
| one update | a finite-difference Newton step on the target scores along the current clever covariates. This step departs from the source. When the step does not reduce the scores, or takes the likelihood loss more than 0.1% above that of the initial hazards (5% with a bounded node), the fit falls back to the maximum-likelihood fluctuation with $h$ held fixed (Moore and van der Laan 2009, (13)) | a step of length `step_size` along $\Sigma^{-1} s / \lVert s \rVert_\Sigma$, with $s = P_n D^{(1)}$. A step that raises $\lVert s \rVert_\Sigma$, or takes the likelihood loss more than 0.1% above that of the initial hazards (5% with a bounded node), is halved |
| after each update | the fit rebuilds $h$ | the fit rebuilds $h$ |
| metric | none | $\Sigma = \operatorname{diag}(\max(P_n D_m^2, 10^{-12}))$ at the initial fit, fixed for the whole walk (Rytgaard and van der Laan 2024, Remark 2) |
| stop | every relative score at most `tol` or the declared `stopping=` rule met, or `max_iter` outer iterations | every relative score at most `tol` or the declared `stopping=` rule met, 20,000 accepted steps, or a step below $10^{-14}$ |
| next horizon | restarts from the initial hazards, as `survtmle` refits for each `t0` | not applicable. Every horizon reads the one set of hazards |
| ignored settings | `step_size` is accepted and unused, as on point `TMLE` | `max_iter` |

The loss condition picks the root. A hazard driven to one also has a small score, at a loss far
above that of the start. In `tests/unit/test_outcome_floor_hazard.py` a tree-learner draw without the
condition reports a risk of one where the truth is below 0.11.

The condition reads the negative log-likelihood of the hazards themselves, also at a node with
`node_bounds=`. The quasi-binomial walk loss does not serve there: it can take either sign, and it can change
by much as a hazard nears its bound, although the hazard hardly moves. The update at a bounded node solves
the score of that loss and not of the likelihood, so the likelihood can rise on the way to the right
solution. With a bounded node the limit is therefore 5% in place of 0.1%. In simulated samples the right solution raised it by at most 1.7%, and a
hazard driven to one in the draw above raises it by 872%.

The limit holds for the Newton step and the one-step walk. The maximum-likelihood fallback of the per-horizon
walk has no limit. Without a bounded node it cannot raise the loss. With a bounded node it can pass 5% and
converge. In simulated samples these fits had the bias and coverage of the Newton step without the limit,
so refusing them would lose a solved score equation.

The limit is a share of the loss over all nodes and rows. A much larger group at a bounded node can therefore
hide a false solution in a small group at a free node. That took a bounded group of 10,000 rows beside 25
targeted rows in a constructed sample. The walk then stopped with `converged=False`.

A fit that stops short sets `converged` to false and raises `ConvergenceWarning`. Its record names
the failure class. A walk that stops with a score unsolved reads experimental
([targeting options at each node](#targeting-options-at-each-node)).

The accepted $\Sigma$-norm trace of a walk never rises. The walk loss is the negative weighted
log-likelihood at each unbounded node plus the quasi-binomial loss at each bounded node, as
"Bounded hazards" below states. It rises by at most $10^{-8}$ per step, because a finite step
carries a second-order term. The test `test_e11_the_walk_trace` checks both traces and the fixed
$\Sigma$. `test_the_bounded_walk_loss_never_rises` checks the walk loss of a bounded fit.

| output | what it shows |
| --- | --- |
| `summary(detail="full")` | under Settings, the step count and the estimates of a one-step walk, its largest relative score, and whether it solved its equations, or the per-horizon form with the horizon count and the largest step count |
| `result.fits[...].hazard` | the targeting record: the targets, the initial and final scores, the relative-score trace, and the fixed $\Sigma$ of a walk. A one-step fit shares one record between every reported parameter |
| `diagnostics.score_equations()` | one `solver` row per regimen, cause and horizon, at the horizon node |
| `diagnostics.nuisance_models()` | one `hazard` row per node and cause, which scores the pseudo-hazard $\rho_j$ the learner fitted |
| `truncation_curve()` | a rerun of the targeting at each bound from the stored initial hazards. It refits no learner. A fit with a modified treatment policy refuses it (H25) |
| `n_bootstrap=` | shown with the label `experimental`. No support row lists `bootstrap` for a hazard fit |

#### A working model over the hazard curve

`msm=` with `survival_model="hazard"` and `targeting="one_step"` projects the hazard fit's cells onto
a working model, as `msm=` does on an iterated-mean fit
([marginal structural models](msm-projections.md#the-longitudinal-projection)). A cell is a regimen
$r$ and a horizon $t$, and each cause $j$ gets its own projection. The implementation is
`target_hazard_msm` in `longitudinal/hazard.py`.

| item | contract |
| --- | --- |
| estimand | $\beta_j$ solves $E\bigl[\sum_c h(c, V)\,\varphi(c, V)\,\{\Psi_{c,j}(W) - m(c, V; \beta)\}\bigr] = 0$, with $\Psi_{c,j}(W) = \sum_a q_r(a \mid W) F_j(t \mid a, W)$ and $V$ among the baseline covariates. Under the logit link this is the parameter of Rosenblum and van der Laan (2010), (14). It is defined whether or not $m$ holds |
| influence curve | $D^*_\beta = M^{-1} \sum_c h\varphi\, w\,\bigl[D^{(1)}_{c,j} + \Psi_{c,j}(W) - m(c, V; \beta)\bigr]$, where $D^{(1)}_{c,j}$ is the hazard part of the cell's influence curve above, $w$ the observation weight, and $M = E[\sum_c h\,\tfrac{dm}{d\eta}\,\varphi\varphi^\top]$. The chain rule of Rosenblum and van der Laan (2010), (17), applied to the cell curves. It is the iterated-mean MSM curve with the cell residual replaced by $D^{(1)}_{c,j}$ |
| targets | the $p$ coefficient scores of each cause, $P_n\, w \sum_c h\varphi\, D^{(1)}_{c,j}$, walked together over every cause. Each is a per-unit sum of the cell scores, so the walk's direction is the cell direction with per-unit coefficients $\sum_m \gamma_{jm} h\varphi_m$. Solving the cell scores instead solves these only when $h\varphi$ does not vary with $V$ |
| projection | `cleverly.msm.solve_projection` of the targeted plug-ins $\Psi^*_{c,j}(W_i)$, the solver of the iterated-mean MSM. A hazard fit has no outcome scaler, so the plug-ins enter raw |
| metric | the full empirical covariance of the targets' cell-centred curves at the initial fit, floored at $10^{-12}$ on its diagonal and fixed for the walk. The coefficient scores of an intercept, a dose and a trend share most of their cells, and a diagonal metric then walks thousands of steps. It is fixed at the initial fit, as Remark 2 of Rytgaard and van der Laan (2024) fixes its diagonal metric. The ridge on the coded columns can change the path and the estimate at a short stop |
| remainder | each cell's hazard remainder, a sum over nodes of products of the hazard error and the error of $q/(gG)$ (Moore and van der Laan 2009, Section 4.1.2), plus the second-order term of the projection. No regression is fitted on an estimated index |
| settings | competing causes, observation weights, clusters, cross-fitting, the declared `stopping=` rules and `iterate="best"` apply as on the cell walk. A declared rule reads every combination of the coefficient targets ([targeting rules on the hazard walk](#targeting-rules-on-the-hazard-walk)) |
| refused | the per-horizon algorithm (H14) and `isotonic=True` (H5) ([hazard and isotonic refusals](scope-and-refusals.md#hazard-and-isotonic-survival-refusals)). `node_bounds=` beside `msm=` stays refused on either survival model (R-i3) |

`result.msm_fits[j].hazard` holds the walk record, shared by every cause: its targets are
`(term, cause)` pairs and its initial levels are the coefficients projected from the initial
hazards. `converged` reads the walk and the projection. `diagnostics.score_equations()` gives one
`solver` row per term and cause, at the last horizon. `truncation_curve()` re-targets the
coefficient scores from the stored initial hazards. Each cell's fit in `result.fits` reads the
walked hazards and serves the positivity diagnostics; its own score is not solved.

| evidence | what it shows |
| --- | --- |
| `tests/unit/test_hazard_msm.py` | on finite laws realised exactly, a wrong hazard learner with the true mechanism gives the exact projection within `1e-8`, for one cause and for each of two competing causes, while its plug-in misses. The parameter is computed by a Newton solve in the test, and its efficient influence function by complex-step derivatives; with saturated hazards the curve equals it within `1e-10`. The same holds for observation weights, against the projection and the curve of the tilted law; for a projection weight $h$ that varies with $V$ and the cell; for the curve of each competing cause; and for a known stochastic regimen. Clusters leave the coefficients unchanged and move the variance. Mutation: targeting the cells misses the modifier's coefficient, with a control on a model without a modifier. A saturated design reproduces the cell estimates. A diagonal metric reaches the same coefficients in more than ten times the steps |

The [hazard working-model study](method-evidence/hazard-msm.md) covers the in-sample fit of a
held two-level baseline treatment with correctly specified logistic learners, on one cause and
on two competing causes. Support rows `G60` license its point estimates and Wald intervals, and
the simultaneous band on one cause. Another composition, such as cross-fitting, observation
weights, clusters or a flexible learner, matches no row and is labelled `experimental`.

#### Targeting rules on the hazard walk

`stopping=`, `iterate=` and `step_bound=` act on the hazard targeting as follows. Without a working
model the default settings leave the original fit bit-identical. With a working model the
relative rule can take more steps or report an unsolved equation.

| setting | per horizon, `targeting="iterative"` | one step, `targeting="one_step"` |
| --- | --- | --- |
| `stopping=` | the Newton loop of each horizon stops when the largest score over its threshold, over the targets of that horizon, is at most one | the walk stops when the largest score over its threshold, over every target, is at most one |
| `iterate="best"` | reports the iterate $k \ge 1$ with the smallest raw score 2-norm, the first of any tie | reports the step $k \ge 1$ with the smallest $\Sigma$-norm, the last of any tie. The walk accepts no step that raises that norm, so this step is the last accepted one |
| `step_bound=` | each iteration steps by a length in $(0, \delta]$ along $s / \lVert s \rVert_2$, with $s$ the score vector of the horizon. `step_search=True` takes the length that minimises the walk loss with $h$ held fixed (the root of its slope, to machine precision) | refused (R-c4, `api_redirection`): the walk takes its steps in `step_size` |

A declared rule reads the threshold of [stopping rules](point-treatment-tmle.md#stopping-rules-step-bound-and-best-iterate).
For $n_u$, count each cluster with positive weight once when the data declare `id=` and each positive
row otherwise. To check for unit weights and compute the initial metric of the one-step
walk, use the positive rows with weights rescaled to mean one over those rows.
This applies to both the diagonal second moments and the covariance for `msm=`.

The span is one, because a hazard lies on $[0, 1]$. The contribution of a target is its influence
curve with unit weights, and its score part with other weights, as the declared difference D4
states. Under a declared rule the inner maximum-likelihood fit of a per-horizon step stops at
`min(tol, 1e-12)`. The shipped bar is `tol * 1e-2`.

With `msm=` the targets are the coefficients of a basis the user codes, so a declared rule is asked
of every combination of them, as [for a point fit](point-treatment-tmle.md#columns-the-user-codes).

| part | the walk with `msm=` under a declared rule |
| --- | --- |
| $C$ of `scaled_var` | the covariance of the reported coefficients' influence curves before their inverse Jacobian. So each coefficient's residual is at most $1/\min(\log n_u, 10)$ of its first-order standard error, when the joint inequality itself holds. A fit accepted as solved has a residual at the solver's tolerance instead. With weights other than one it is the covariance of the score parts |
| $G$ of `sample_size` | $P_n\, w \sum_{k,l} h h^\top$ over the nodes $k$ where the unit is at risk and the causes $l$, with $h$ the coefficients' clever covariate at the initial hazards |
| ridge of the metric | $10^{-12}\, t\, G$ with $t = \operatorname{tr}(G^+ \Sigma) / p$, in place of the $10^{-12}$ floor. It follows a recoding of the basis, so a walk that stops short of the root stops at the same hazards. With a cause that has very few events, $\Sigma$ is nearly singular and rounding is larger: with one event in 300 rows, a coefficient of that cause moved by $2.4\times10^{-3}$ standard errors between two codings, and as much when the rows were reordered |
| solved | a relative score of at most `min(tol, 1e-10)` in every column of every coding also meets the rule. It is judged by the bound $L\sqrt{s^\top G^+ s}$ of a point fit, with $G$ and $L$ read at the current hazards |

With `msm=` and `stopping="relative"`, the largest coded relative score and the bound
$B=L\sqrt{s^\top G^+s}$ must both be finite and at most `tol`. For the current coefficient
score $s$, take a covariate row $x$ per person, node and residual cause, with mass $w_i/n$.
Then $G=\sum (w_i/n)xx^\top$ and $L^2$ is the largest $x^\top G^+x$ over positive mass.
In the retained singular directions, Cauchy–Schwarz bounds $|a^\top s|$ by
$\sqrt{a^\top Ga}\sqrt{s^\top G^+s}$, and $\sqrt{a^\top Ga}$ is at most
$L\sum (w_i/n)|a^\top x|$. The coded scale sums absolute contributions before cancellation,
so the bound suffices for every such direction.

`trace` and the individual score rows show the coded scores. The walk evaluates the bound
only when the coded score passes. The record's `coding_bound` gives the bound at the reported
hazards, infinity on numerical failure of that calculation, or `None` when skipped.
The score rows share the walk's verdict. The default metric still depends on coding,
so recoding can change the steps and estimates.

A shift can hide a light group's score even at the default `alpha` and with events in both
groups. In the test below, 20 of 300 people have relative weight 0.0001. Coding the groups
as 2010 and 2011 lets the raw test accept a zero interaction at the start. The walk reaches
$-0.16985$ and warns. With a far-off coding and relative weights of $10^{-4}$ or less,
rounding can keep the bound above `tol` even at a solution. The rule makes no allowance
for rounding.

`tests/unit/test_projection_basis_longitudinal.py`
compares both ratios with a hand computation, from the reported influence curves and from numerical
slopes of the score, with one and two causes, uneven weights and clusters. It checks that a shift of the modifier by 1,000 standard deviations moves a
coefficient by at most $10^{-6}$ standard errors, and one by 10,000 by at most $10^{-5}$.

The record holds `stopping`, `thresholds`, `rule_ratio` and `best_iterate`. The fit judges
`converged`, `failure` and the rule ratio at the reported iterate. A fit under a declared rule
prints the `stopping_rule` note in `res.summary()`, and a missed rule prints the `score_unsolved`
warning that names it.

`tests/unit/test_hazard_targeting_rules.py` checks these rules with the exact mechanism and a wrong
hazard learner.

| claim | test |
| --- | --- |
| each threshold equals the hand computation from the reported influence curves | `test_the_thresholds_are_the_hand_computation_from_the_influence_curves` |
| a rule stops at its first iterate that meets it, and one iterate fewer misses it | `test_a_rule_stops_the_per_horizon_fit_at_its_first_iterate_that_meets_it`, `test_a_rule_stops_the_one_step_walk_at_its_first_step_that_meets_it` |
| a per-horizon best iterate equals the fit capped at that iterate | `test_best_on_the_per_horizon_fit_is_the_fit_capped_at_its_iterate` |
| a one-step best iterate is the last accepted step | `test_best_on_the_one_step_walk_is_the_last_accepted_step` |
| a step bound changes the per-horizon walk, and with a search it reaches the truth | `test_a_step_bound_changes_the_per_horizon_walk` |
| the defaults written out are bit-identical | `test_the_written_out_defaults_are_bit_identical_to_the_omitted_ones` |

#### Monotonicity

| fit | what holds | evidence |
| --- | --- | --- |
| one step | each level curve $\psi_{r,j}(t)$ is non-decreasing in $t$ in floating point, with no tolerance, for every regimen and cause | `test_w1_the_one_step_curve_never_decreases` and `test_w1_each_cause_and_their_sum_never_decrease` in `tests/unit/test_survival_monotone.py` |
| one step or per horizon | at one horizon, the cause-specific incidences sum to one minus the all-cause survival, to a relative tolerance of $10^{-12}$ | `test_e6_the_causes_and_survival_add_to_one` |
| per horizon | no claim across horizons, because each horizon reads its own targeted hazards. On the W1 witness the curve decreases by a rounding error | `test_w1_the_per_horizon_curve_decreases_in_floating_point` |
| iterated mean | no claim. On the W1 witness the curve of arm 1 decreases by about $10^{-3}$ between horizons 2 and 3 | `test_w1_the_iterated_mean_curve_decreases` asserts a decrease larger than $10^{-6}$ |
| a contrast | no claim | none |

The one-step guarantee has a floating-point condition. Each unit's $F_j(t)$ is a running sum of
non-negative terms, and a policy mixture of such sums is a sum of non-negative products. The fit
then reduces each horizon's column in one order that does not depend on the values. Rounding to
nearest is monotone, so a weighted mean of non-decreasing columns in that order is non-decreasing.
The W1 witness is
`make_point_survival(n=300, seed=3, layout="wide", hazard_scale={3: 0.1})` with logistic learners
that draw no random number.

#### Conditions the interval inherits

| condition | statement | source |
| --- | --- | --- |
| identification | the conditions of the contract table | Moore and van der Laan (2009), Cai and van der Laan (2020), and Rytgaard and van der Laan (2024), each in Section 2 |
| positivity | $g(a \mid W)\,G_k(a, W) > \delta$ wherever $q_r(a \mid W) > 0$, and $S(k \mid a, W) > 0$ for $k < t$. `g_bounds` bounds the cumulative product as on an iterated-mean fit, and `alpha` bounds the softmax logits | Rytgaard and van der Laan (2024), Assumption 1 |
| remainder | the second-order remainder is $o_P(n^{-1/2})$. Its terms are products of $\hat g - g_0$ or $\hat G - G_0$ with $\hat\lambda - \lambda_0$. Donsker classes or cross-fitting control the empirical-process term | Moore and van der Laan (2009), Section 4.1.2 and Appendix E. Cai and van der Laan (2020), Section 4.3 |
| grid | the reported horizons are a finite grid fixed before the sample, so the band is over a stack of fixed dimension | the refining-grid Theorem 1 of Rytgaard and van der Laan (2024), Section 4.2, is not claimed |
| solver | every relative score is at most `tol`. Otherwise `converged` is false, and the fit warns | the shipped solver rule |
| cross-fitting | the out-of-fold nuisances and one pooled targeting solve every component score | Zheng and van der Laan (2011), Section 2, applied to each algorithm's endpoint. The [cross-fitted hazard study](method-evidence/point-survival-curve-crossfit.md) measures the one-step walk and one per-horizon cell at five folds |

The registered studies under "Evidence" below measure the interval in repeated samples. The tests
below are the exact-law and mutation evidence.

#### A hazard cell with no event

For a sum over causes, see [which static plans retain inference](#static-hazards-and-working-models).

A hazard cell is one node, one treatment level and one cause. Its followers are the rows at risk at
the node, with positive weight, that received the level. The fit holds a cell's hazard at exactly
zero for every unit when its followers exist and none has an event of that cause. Zero is the
maximum-likelihood value, and no fluctuation moves it.

The hold replaces the learner's prediction for every unit in the cell, whatever the learner.
A zero that holds only within a stratum of $W$ is not a held cell. A whole regimen can
still be at a limit when its followers share that zero across strata. The fit clips its logit to the
[floor](#the-outcome-floor-over-time), and the fluctuation then moves it. At the default the
floor falls with the event rate. A fixed `alpha=0.9995` holds every hazard above $5 \times 10^{-4}$, which
biases a fit whose true per-node hazards lie below it.

For a direct hazard risk without a working model, the fit also checks each regimen, cause
and horizon. At each node a follower is a person at risk with positive observation weight
whose treatment history has positive probability under the plan. A modified policy uses
a positive cumulative density ratio. The check reads only followers, even when a rule
assigns some people a treatment that none of them received.

| Observed among followers through the horizon | Risk when the bounds allow it |
| --- | --- |
| No event of the cause | 0 |
| Everyone at risk has an event at some one node and nobody has a competing event through the horizon | 1 |

With no event, the single-cause score has one sign at every positive hazard. A numerical
floor can stop the update with a tiny standard error. With competing causes a score can
vanish even at an interior estimate, but the data still supply no variation at the decisive
node. Both algorithms remove the target from the update, keep its initial prediction in
`initial_levels` and record it in `HazardFit.limit_targets` with a zero score. The estimate
has a zero influence curve and no interval. A contrast or restricted mean that reads it
also loses its interval.

The [boundary supplement](#a-node-with-no-event) remains diagnostic. Keep the held cells
through the horizon. At each decisive node where they do not cover all followers for this
cause, replace that node's cells by one cell of followers. Every node is decisive for zero,
and the full nodes are decisive for one. A later horizon with a first event can have an
ordinary interval.

A positive lower bound on the cause through the horizon excludes zero. The fit sets its
hazard to the lower bound at each node, zero where free. One is excluded if no full node
allows one or a competing cause has a positive lower bound through the first full node
that allows one. The fit puts the cause at its upper bound at a full node and the others
at their lower bounds. Earlier partial nodes use the last ordinary horizon's hazards
for that regimen and cause, or the current update if there is no such horizon.

An excluded target keeps the plug-in and its curve without an interval. Isotonic regression
leaves it out and then raises its value to at least the largest preceding risk. With covariates
after baseline, a separate backward pass supplies the bounded estimate and curve. The floor
can put this value above the bound (for example, 0.0119 for a lower bound of 0.01).
The target record gives that pass's convergence and step count. A bound that conflicts
with a varying outcome can still yield a narrow interval. The limit check cannot verify
the declared bounds.

Two ordinary targets can still have no joint solution, for example when two regimens
share their only events or two horizons have no intervening event. Check convergence
even when neither target is at a limit. See `tests/unit/test_hazard_limit_targets.py`.

A cell whose followers all have an event is *full*. The fit holds the all-cause hazard of a full
cell at exactly one, its maximum-likelihood value. The survival after a full cell is zero, and each ratio over that survival is zero there.

The hold fixes only the sum of the cause hazards. With competing causes, each unit's logits in a
full cell are $\log(\lambda_j / \max_l \lambda_l) + \operatorname{logit}(c)$, with $c$ the ceiling, so the largest
cause sits at the upper clip. The fit keeps the learner's split of the event among the causes,
down to a share $f(1 - c) / (c(1 - f))$ of the largest, where the lower clip binds, and the fluctuation moves that split while the sum
stays at one. In the witness of `test_a_correct_cause_split_survives_a_wrong_treatment_mechanism`, every
unit has one of two causes at the one node, the fitted split is correct, and the treatment model is
wrong. Both algorithms return the true risk of 0.5 for each cause and arm. Before the fix, the
start state replaced the split by equal shares, and the one-step walk reported risks of 0.32 and
0.68 (external review finding CDR-003). `test_m_a_no_event_reference_loses_the_shares` is that
mutation.

The hold is necessary. Without it, the fit clips the logit at its floor. The joint score equations
then need that hazard below the floor, so the one-step walk cannot solve them.
The mutation `test_m_a_clipped_cell_stalls_the_walk` removes the hold and sees the walk fail to converge.
The full-cell module has a mutation of the same name, and it clips the full cell instead.

Each parameter whose regimen reads a flagged cell at a node up to its horizon adds the
node-variance supplement, or outside its reach takes the `constant_node_plugin` status, as
[a node with no event](#a-node-with-no-event) states. A regimen reads a level when it puts mass on
that level for at least one unit with positive observation weight. For a continuous dose policy,
the cell key comes from the unit's observed slot. `RegimenFit.hazard_constant_nodes` lists the flagged
nodes, `constant_nodes(fit)` reports them, and `RegimenFit.hazard_boundary` holds each flagged
cell's rows and dropped residuals.

The empty-cell witness is
`make_point_survival(n=400, seed=36, layout="wide", hazard_scale={3: 0.05})`. Arm 1 has followers at
risk at node 3, and none has the event. Its risks at horizons 3 to 5 take the status, and its risks
at horizons 1 and 2 keep their intervals (`tests/unit/test_hazard_empty_cells.py`). In the
full-cell witness, every arm-1 follower at node 2 has the event. Its risk at horizon 2 is 1 and
takes the status (`tests/unit/test_hazard_full_cells.py`).

A node and cause whose training rows hold no event of that cause fits no learner. The nuisance
report shows `LONGITUDINAL_CONSTANT_TARGET` in place of its `hazard` row.

#### Bounded hazards

`node_bounds=` on a fit with `survival_model="hazard"` bounds the cause-specific hazards of the
named nodes. This is the bounded hazard model of Benkeser, Carone and Gilbert (2018), Section 3,
eq. (3), and `survtmle` `bounds=` with `method = "hazard"`. Every other node keeps the softmax
logits of the [contract table](#hazard-based-survival-targeting).

| item | rule |
| --- | --- |
| declaration | a grid time maps to $(l_j, u_j)$ on the hazard scale, inside $[0, 1]$. A competing-risk fit names each cause. A named node bounds every cause (R-i6), and its upper bounds sum to at most one (R-i2). A width $u_j - l_j$ below $10^{-4}$ warns |
| scale | the fixed scale $s_j = u_j - l_j$ |
| parameter | cause $j$ holds $\theta_j = \operatorname{logit}((\lambda_j - l_j) / s_j)$, clipped into $[\operatorname{logit}(f), \operatorname{logit}(c)]$ with the floor and ceiling of the walk |
| submodel | the fluctuation adds $s_j \sum_m \epsilon_m h^m_j$ to $\theta_j$. The one-step walk moves $\theta_j$ along $s_j\, h \cdot d$ |
| loss | the quasi-binomial loss of $(dN_j - l_j) / s_j$ with mean $\operatorname{expit}(\theta_j)$. Its derivative in $\epsilon_m$ is $h^m_j (dN_j - \lambda_j)$, the hazard score of the influence curve. So both algorithms solve the shipped score equations |
| information | $\sum_j (s_j h_j)^2 p_j (1 - p_j)$ at a bounded node, with $p_j = \operatorname{expit}(\theta_j)$ and no cross-cause term |
| initial hazards | the shipped pseudo-hazards, clipped into $[l_j + f s_j, l_j + c s_j]$. `HazardFit.share_clipped` holds the clipped share of `(unit, level)` cells per bounded node and cause |
| held cells | the regimen limit rule above applies across levels. Within a level, an empty cell is held at zero only when $l_j = 0$. Any other empty cell, and every full cell, is an ordinary cell that the clip pins. `HazardFit.bound_excludes_data` lists such cells, the fit warns with `ConvergenceWarning`, and the cells take no `constant_node_plugin` status. An unconverged horizon reports `failure="bound_excludes_data"` only when such a cell lies at a node at or before the horizon. Otherwise the failure reads the step count |
| variance refits | an unconverged walk with a bound through the fitted horizon can trigger the [variance refit warning](inference.md#checking-node-bounds-in-variance-refits) even with no excluded cells. The warning lists the targeted regimens and horizons and applicable hazard bounds without assigning the failure to one cause or node |
| report | `res.summary(detail="full")` prints the declared bounds on the hazard scale under Settings, and the largest clipped share |

The fixed scale is a choice. `survtmle` uses $\min(u_j, 1 - \sum_{i \ne j} \lambda_i) - l_j$ and
updates one cause at a time. A joint step of that scale moves the scale too, so its path
derivative is no longer the score. Under R-i2 the clip keeps $\lambda_i \le u_i$, so
$1 - \sum_{i \ne j} \lambda_i \ge u_j$, and the two scales are equal. The expected loss of cause $j$
is smallest at $p_j = (\lambda_j - l_j) / s_j$, so the summed loss is a valid loss when every true
hazard lies in its bound.

The iterated-mean recursion bounds a node through `pseudo_learner` on the rescaled outcome. The
hazard fit clips instead, because its learner is the shipped hazard classifier, which has no fit
on a rescaled outcome. `survtmle` fits a bounded GLM when the learner is a GLM, and its
SuperLearner path clips only through the offset guard.

| condition | statement |
| --- | --- |
| scope | the bound holds the conditional hazard $\lambda_j(k \mid a, W)$ for every $(a, W)$ and not a mean over $W$ |
| validity | the bounded hazard model holds when every true hazard lies inside its bound. A true hazard outside it makes the hazard fit wrong, so consistency then rests on the mechanism alone, as for any wrong hazard fit |
| boundary | a true hazard on the boundary changes the tangent space, and the influence curve of the bounded model does not cover that case |

`tests/unit/test_hazard_node_bounds.py` checks the claims.

| claim | test |
| --- | --- |
| R-i1 reads $[0, 1]$, and R-i2 and R-i6 come before any learner. Upper bounds that sum to one are accepted | `TestRefusals` |
| a bound of $(0, 1)$ at one cause equals the softmax node. The start, its score and its first direction agree to $10^{-12}$, and the endpoints agree with equal steps | `TestIdentities` |
| bounds that hold the truth return it, from the wrong learner and from a learner above every bound | `test_bounds_that_hold_the_truth_return_it` |
| an initial hazard outside the bound is clipped, and the clipped share is one | `test_an_initial_hazard_outside_the_bound_is_clipped` |
| bounded and softmax nodes, with two causes, solve every score, and the targeted hazards lie in their bounds | `test_mixed_nodes_and_competing_causes_solve_every_score` |
| on a finite sample the bound clips 32% of the initial hazards and moves an estimate by more than $10^{-4}$ | `TestBoundsChangeTheFit` |
| the held and the excluded cells | `TestHeldCells` |
| the walk loss falls along each direction at minus $n$ times the score. Each mutation fails it: the step without $s_j$, the scale $u_j$ in place of $u_j - l_j$, a reversed bounded step. A fourth mutation reads softmax initial logits at a bounded node and fails the clip check | `TestMutationControls` |

An exact law cannot show the witness. With the exact mechanism the estimate is the truth for any
initial hazard, so a bound moves no estimate there. `test_w1_a_bounded_one_step_curve_never_decreases`
in `tests/unit/test_survival_monotone.py` checks a bounded one-step curve.

The [node-bounds study](method-evidence/survival-node-bounds.md) measures a per-horizon hazard fit
with every node bounded, at one cause. Its `survtmle` 1.1.1 pairing is pending. A pairing can use
one cause only, because with two causes `survtmle` uses a different scale.

#### Evidence

| test module | what it checks |
| --- | --- |
| `tests/unit/test_hazard_survival_law.py` | on the exact law of `tests/discrete_law_point_survival.py`, both algorithms: the saturated estimate equals the g-formula, the influence curve equals the Gateaux derivative, and targeting repairs a wrong hazard fit with the exact mechanism. The maximum-likelihood fallback alone also repairs it. Also every score solved, one set of hazards per one-step fit, the competing-risk identity, policies, weights, the replay, and the walk trace |
| `tests/unit/test_hazard_survival_mutations.py` | M1 to M9, M11, M12 and M14: each deliberate mutation breaks the identity it should break. M14 reads the metric from the coefficients of each step. M4 (a sign flip under per-horizon targeting), M12 (the cause order) and M15 (the softmax clip) are positive controls |
| `tests/unit/test_survival_monotone.py` | the W1 witness of the monotonicity table |
| `tests/unit/test_hazard_empty_cells.py` | the hold, its mutation, and the status |
| `tests/unit/test_hazard_full_cells.py` | the hold of a full cell at one, its mutation, the status, and per-horizon convergence. With two and three causes, a full cell keeps the fitted shares, the maximum-likelihood fallback reads it over the causes alone, and a correct split survives a wrong treatment model. The upper clip keeps the cause ratios of a unit outside a full cell, and with one cause it equals the plain clip. Each has a deliberate mutation |
| `tests/unit/test_hazard_refusals.py` | each refusal H3 to H6, H8 to H10, H12, H14 to H16, H18 to H24 and H26 by type and the named part of its message, before any learner, and H25 before any targeting. Also a fit of the design H11 refused |
| `tests/unit/test_hazard_targeting_rules.py` | the targeting rules on both algorithms, and H13 |
| `tests/unit/test_hazard_node_bounds.py` | bounded hazards: the refusals, the identities, the exact checks, the finite-sample witness, the held cells and the mutation controls |
| `tests/e2e/test_hazard_survival.py` | the `TimeToEvent` study path with three arms, two causes, a policy, weights, clusters and two folds. Also the replay, the bootstrap diagnostic, the summary, the nuisance report, and `save` and `load` |

The registered study [point survival hazard](method-evidence/point-survival-hazard.md) validates
the per-horizon algorithm on repeated samples of two exact laws. Its 21 paired comparisons with R
`survtmle`, `method = "hazard"`, pass under the default margins.

The registered study [point survival curve](method-evidence/point-survival-curve.md) validates the
one-step walk on repeated samples of the `survival` law and on further exact laws in its property
cells. Its 15 paired comparisons with R `tmle3` `tmle_survival` pass under the default margins.

The registered study [point survival curve crossfit](method-evidence/point-survival-curve-crossfit.md)
validates the one-step walk at five folds on the same exact laws. It has no comparator.

### Calibration of the fitted hazards

`cleverly.survival.diagnostics.censored_pit(result)` and `local_calibration(result)` read a
TMLE, SDR, IPSI or Riesz-TMLE fit's out-of-fold hazards with no refit and return a dict keyed by
clock: `"survival"`, the all-cause event hazard summed over causes at each unit's observed
treatment path (`initial_hazards`), and `"censoring"`, one minus the out-of-fold retention at the
observed history (`mechanism.censoring_observed`). Within a node censoring comes first: a unit
censored at node $t$ leaves the event clock after $t - 1$, and a unit with an event at $t$ leaves
the censoring clock after $t$. A node whose retention is declared, or that has no censoring, is not
a step of the censoring clock. The registered study
[`longitudinal-calibration`](method-evidence/longitudinal-calibration.md) licenses a verdict on
both clocks of a ten-fold cross-fitted `LTMLE` hazard fit with $n \ge 2000$ on a six-node survival
panel whose treatment is decided at baseline, with unit weights, no clusters and no declared
censoring node, inside the burden its size cells ran. The global reading also needs at most 7
covariates and models of at most 7 columns beside the treatment at 2,000 rows, and more only as the
square root of $n$, because [a correct model with many columns can
fail](validation-methods.md#covariates-and-columns-against-the-rows). The count is that of the clock's
own learner at its widest node, and a rejection past the cap is no verdict. A learner with no column
count, such as a tree or the default library, answers to the covariate cap alone. One whose columns
`cleverly` cannot read is outside the row. Every other reading, a competing-risk,
`SurvivalCTMLE`, SDR or IPSI fit's included, prints its p-value with `passed=None` and a reason:
no power cell ran them.

The censored PIT reads each unit's path. With $\hat P_i(s) = \prod_{r \le s}(1 - \hat\lambda_{ir})$
over the nodes the unit was at risk at, a unit that fired at node $s$ contributes the uniform
distribution on $[\hat P_i(s), \hat P_i(s - 1)]$ and a unit that stopped without firing contributes
$[0, \hat P_i(s)]$ (`cleverly.survival._pit.path_intervals`). Under the true hazards given any
filtration that holds the clock's own past, each bin's expected mass is its width: the path is a
unit-rate Poisson clock on the scale $-\log(1 - \lambda)$, and the interval form is Czado, Gneiting
and Held's randomized PIT (2009, eqs 1 to 5) in expectation. For a clock that fires, this is the
discrete time-rescaling theorem of Haslinger, Pipa and Brown (2010, section 2.4, eqs 23 to 25),
whose history is the clock's own past and external covariates. The interval of a stopped clock and
the general filtration are derived in this library and are not in that paper.

The Wald test of the bin masses uses unit sums, or cluster sums with `id=`, and the fit's
observation weights. Because the argument holds for any such filtration, the global reading cannot
see a covariate that the fitted hazard omits at every node, and it can reject a hazard that is
correct given its own window (`markov_order=`), which the reading's text says.

`local_calibration(result)` on these families is the per-step split test
(`LocalCalibration.form == "per_step"`). Each at-risk unit-node's residual
$e_{is} = dN_{is} - \hat\lambda_{is}$ has mean 0 given the unit's full observed history at the
node under the true hazard. The test regresses the residuals on that history (the node index, the
baseline covariates, every covariate block and treatment measured by the node, later columns set
to 0) on a random half of the units, forms $f_i = \omega_i \sum_s e_{is} \hat h(X_{is})$ on the
other half, and reads the studentized mean of the unit sums one-sided (Kim and Ramdas 2024,
Lemma 2.1). It sees a covariate omitted inside the observed history; a rejection can also be a
window too short or a wrong functional form.

| case | outcome |
| --- | --- |
| an in-sample fit (`n_folds=1`) | both clocks withheld, as on a continuous-time survival fit |
| an iterated-mean fit, or an outcome that is not a time to event | the survival clock withheld: no event hazard is fitted |
| no censoring model, or no censored unit | the censoring clock withheld |
| `SurvivalCTMLE` | read, with a note that the censoring model is the collaboratively selected one |
| several fold draws | the first draw's nuisances, with a note |
| an eliminated competing event | `CapabilityError`, implementation gap |
| `SequentialGComputation`, `SequentialIPW`, the parametric g-formula | `CapabilityError`, API redirection |

The readings test the fitted hazard against the observed-data hazard; coarsening at random is what
makes that the full-data hazard, and they cannot check it. They read the initial hazards, not the
targeted ones. `tests/unit/test_path_calibration.py` checks the bin masses under the true hazards
at $n = 20{,}000$, the node order against the raw data, that the per-step history holds no later
value, that each clock reads its own stored array and the observed treatment level, a declared
node, clusters and weights, and the in-sample, iterated-mean, eliminated-event and non-TMLE cases.

### A modified treatment policy on the hazard path

`survival_model="hazard"` takes a modified treatment policy at the baseline decision, on both
algorithms. The node can be categorical, continuous, or a vector with a dose (a mixed node). A
policy is a `Shift`, `Scale`, `ModifiedPolicy` or `JointPolicy`, deterministic or with a
`Randomizer` over branches $b$ with probabilities $p_b$. The implementation is `mtp_slots`,
`mtp_inputs` and `target_mtp` in `longitudinal/hazard.py`. The notation is that of
[hazard-based survival targeting](#hazard-based-survival-targeting).

| item | contract |
| --- | --- |
| estimand | $\psi_{d,j}(t) = E\bigl[\sum_b p_b\, F_j(t \mid d_b(A, W), W)\bigr]$. A deterministic policy has one branch with $p_1 = 1$ |
| identification | no unmeasured confounding of $A$ given $W$, censoring at random given $(A, W)$, positivity of the policy ($g^d(a \mid W) > 0 \Rightarrow g(a \mid W) > 0$) and $G_k(A, W) > 0$. Díaz et al. (2023), Theorem 1, at one decision. The modified treatment policy support checks of the iterated-mean path run unchanged, before the survival model is read |
| influence curve | $D_{d,j,t} = \sum_{k \le t} \sum_l \frac{r(A, W)}{G_k(A, W)}\,\kappa^l_{j,t}(k, A, W)\,R_k\,(dN_l(k) - \lambda_l(k \mid A, W)) + \sum_b p_b F_j(t \mid d_b(A, W), W) - \psi_{d,j}(t)$, with $r = g^d(A \mid W) / g(A \mid W)$ and $\kappa^l_{j,t}$ the bracket of the clever covariate above: $1\{k \le t\}[1\{l = j\} - (F_j(t) - F_j(k)) / S(k)]$. It is Result 1 of Díaz Muñoz and van der Laan (2012) with the outcome regression replaced by the smooth functional $F_j(t \mid a, W)$ of the hazards, whose conditional influence curve is (15) and (16) of Moore and van der Laan (2009). With a randomizer, $g^d$ is the mixture density over the branches |
| weight | the covariate is $\kappa$ alone, and the loss of node $k$ for unit $i$ is weighted by $\omega_{ik} = w_i\, r(A_i, W_i) / G_k(A_i, W_i)$ at the observed treatment. The fit reads $\omega_k$ as $w$ times the plan's cumulative ratio numerator over the bounded cumulative mechanism of the plan, the convention of the iterated-mean path: at a categorical node the numerator is $g^d(A \mid W)$ and the cumulative holds $g(A \mid W)\,G_k$; at a continuous or mixed node the numerator is $r$ (`ratio=` chooses the density or the classifier route) and the cumulative holds $G_k$. The mechanism is evaluated at the plan only, never at a shifted treatment |
| submodel | the fluctuation of the logits along $\kappa$ under the $\omega$-weighted log-likelihood. Its derivative is $P_n \sum_k \omega_k \sum_l \kappa^l R_k (dN_l - \lambda_l)$, the hazard part of $P_n D_{d,j,t}$, so a walk that solves the weighted scores solves the influence-curve equation. This is the weighted fluctuation Díaz et al. (2023) use for a modified treatment policy on the iterated-mean path. The estimate is the substitution estimator $P_n \sum_b p_b F^*_j(t \mid d_b(A, W), W)$ |
| walks | the weights of two policies differ, so each modified treatment policy regimen is targeted by its own walk, over every horizon and cause of that regimen. A static arm, rule or known stochastic policy of the same fit keeps the shared unweighted walk. A contrast across walks takes the difference of the two substitution estimators and of their influence curves. Each one-step walk reports a non-decreasing curve, by the argument of "Monotonicity" in [hazard-based survival targeting](#hazard-based-survival-targeting), applied to its own state |
| state | at a categorical node, the shipped state over treatment levels, with the policy's per-unit mixture over levels in place of $q$. At a continuous or mixed node, $1 + B$ slots per unit: slot 0 at the observed treatment, which carries the residual, and slot $b$ at the treatment branch $b$ assigns, which carries the plug-in. The hazard learner predicts each slot from its own design. At a mixed node, slot $b$'s design is the node-1 design with the observed treatment block replaced by `component_design(1, values=...)` at the branch's assignment |
| held cells | an excluded regimen limit sets both the observed and assigned slots to the endpoint. At a categorical node, the shipped empty and full cells of node, level and cause, applied to every unit through the level its slot takes. At a continuous node the cell is (node, cause) with no dose in the key: when no follower at risk has an event of cause $j$ at node $k$, every slot is held at that node. At a mixed node the cell is (node, values of the categorical components, cause) and holds every slot whose categorical values match. A vector with no categorical component has the one cell (node, cause), as a continuous node. The holds then apply as "A hazard cell with no event" in [hazard-based survival targeting](#hazard-based-survival-targeting) states them |
| remainder | a sum over nodes of products of the hazard error and the error of $r / G$, which is second order. The plug-in averages over the empirical law of $(A, W)$, so no term in the error of that law remains. The variance estimate is consistent when both the mechanism and the hazards are (Díaz Muñoz and van der Laan 2012, Section 4.3). No regression is fitted on an estimated index |
| settings | competing causes, cross-fitting, and `targeting="iterative"`, whose Newton step and maximum-likelihood fallback read the weighted loss. With `n_folds > 1` the slot predictions are out of fold. Observation weights enter $\omega$. `node_bounds=`, clusters, the declared `stopping=` rules, `step_bound=` and `iterate=` pass to each walk as to the shared one |
| refused | a tuned cap (H16), `msm=` beside a policy (H19), a `Separable` regimen beside a policy (H20), `hazard_pooling="pooled"` beside a policy (H24), and `truncation_curve()` or any other hazard replay of a fit with a policy (H25) ([hazard and isotonic refusals](scope-and-refusals.md#hazard-and-isotonic-survival-refusals)) |

`result.fits[...].hazard` holds each walk's record. Every parameter of one policy shares its walk's
record, and the regimens of the shared walk share theirs. `diagnostics.nuisance_models()` scores the
hazard learner at the observed treatment.

| evidence | what it shows |
| --- | --- |
| `tests/unit/test_hazard_mtp.py` | on finite grid laws realised exactly, with censoring, a wrong hazard learner with the true mechanism gives the exact $\psi_{d,j}(t)$ within `1e-8` on both algorithms, at a categorical node, and at a continuous and a mixed node on the density and the classifier routes, for a deterministic policy and a randomizer, while its plug-in misses. The held-cell checks give the same for each of two competing causes. Mutations: dropping $r$ or $1/G$ from $\omega$ misses; an unweighted loss breaks the derivative identity; predicting the mixed slots at the observed components misses; reading the first branch of a randomizer misses; one walk shared by two policies misses; an unheld empty or full dose cell leaves a score the walk cannot solve; with observation weights that are not one, dropping $w$ from $\omega$ breaks the derivative identity; dropping the plug-in term from the influence curve misses. Also $\omega / w$ equals the iterated-mean clever covariate of the same plan at every node, each slot is predicted at its own design, the held cells hold every slot or level they key, the cross-fitted slot hazards equal a manual refit, and each one-step curve never decreases. The same exactness holds for the law as weighted data, for a vector of two doses (where it also equals the iterated-mean estimate), and for a mixed policy that sets the categorical component. With saturated hazards and the true mechanism the influence curve equals the iterated-mean curve within `1e-10` row by row, at each node kind, for a randomizer, and for contrasts with another policy walk and with a static arm. Bounded nodes with a zero and a positive floor, `iterate="best"` and `step_bound=` keep the estimate exact; a floored empty slot cell is excluded; `stopping="scaled_var"` stops at its rule; with `id=` the variance is that of the cluster-summed curve |
| `tests/unit/test_hazard_refusals.py` | H16, H19, H20 and H24 by type and the named part of the message, before any learner, H25 before any targeting, and a fit of the design that H11 refused |

The [hazard modified-treatment-policy study](method-evidence/hazard-mtp.md) covers one-step fits of
a deterministic policy beside the natural course, with correctly specified low-dimensional learners
and one cause: a dose on six levels, a Gaussian dose on the density route (a bounded dose under a
capped shift) and on the classifier route, in sample and on five folds, and a one-visit arm-and-dose
vector. Support rows `G61` license, for the [targets it
scored](#which-estimates-a-support-row-covers), their point estimates and Wald intervals, and the
simultaneous band on the six-level and density fits. Another composition, such as
`targeting="iterative"`, observation weights, clusters or `node_bounds=`, matches no row and is
labelled `experimental`. The Gaussian-dose rows `G61.density`, `G61.classifier` and
`G61.cross_fitted` fit a shift beside the natural course only, so a fit there with a `Scale`,
`Piecewise` or declared `ModifiedPolicy` keeps its row and reads experimental. The same holds for
the parametric g-formula row `G29.g4`, whose study simulated shifts only ([parametric
g-formula](parametric-gformula.md)).

### Covariates after baseline on the hazard path

`survival_model="hazard"` with `targeting="one_step"` takes a baseline treatment held over the
nodes beside covariates $L_k$ measured at nodes $k \ge 2$. It follows the form of Rytgaard, Gerds
and van der Laan (2022): no model of $p(L_{k+1} \mid \text{past})$ is fitted, and at each node the
event hazards and a regression that integrates the next covariates out are fluctuated with the
regimen's clever weight. The implementation is `longitudinal/hazard_backward.py`. A block at node 1
alone precedes the treatment, so it is a baseline confounder, and such a design runs the hazard
engine above unchanged, or on a treatment at several nodes the path engine of
[a treatment at several nodes on the hazard path](#a-treatment-at-several-nodes-on-the-hazard-path).
The same pass takes a categorical treatment at several nodes; the table below states the held
design, and [a treatment at several nodes with covariates after baseline](#a-treatment-at-several-nodes-with-covariates-after-baseline)
states what changes.

Write $H_k = (W, \bar L_k, A_1)$ for the history at node $k$ on the rows uncensored and event-free
through $k - 1$, $\bar q_{r,k}$ for the regimen's density at node 1 (one at each later node, which
holds $A_1$), and $h^r_k = \bar q_{r,k} / \prod_{s \le k} g_s c_s$, the iterated-mean clever
covariate of the plan at node $k$.

| item | contract |
| --- | --- |
| design | one baseline treatment held over every node, a survival or competing-risk outcome, and a `time_varying=` block at some node $k \ge 2$. $L_k$ may be binary, categorical or continuous: no density is fitted |
| regimens | at node 1: a static arm, a known rule, a known stochastic policy, an odds tilt of a declared mechanism (which `_resolve_tilts` turns into a known policy before the hazard route runs), or a modified treatment policy. The tests cover a modified treatment policy on a categorical node and a shift of a continuous dose |
| estimand | $\psi_{r,j}(t) = E\,Q^r_{1,jt}(H_1)$ with $Q^r_{k,jt}(H_k) = \sum_a q_{r,k}(a \mid H_k)[\lambda_j(k \mid H_k, a) + (1 - \sum_l \lambda_l(k \mid H_k, a)) M^r_{k,jt}(H_k, a)]$, $M^r_{k,jt} = E[Q^r_{k+1,jt}(H_{k+1}) \mid H_k, A = a, C_k = 1, Y_k = 0]$ for $k < t$ and $M^r_{t,jt} = 0$. It is the iterated-mean survival recursion with its node regression split by the value of $Y_k$, so the parameter names, contrasts, `rmst` and `rmtl` are those of the iterated-mean fit |
| identification | that of the iterated-mean fit on the same design: no unmeasured confounding of $A$ given $(W, L_1)$, censoring at random given $(H_k, A)$, and positivity of the regimen. Díaz et al. (2023), Theorem 1, with the identity policy at $k \ge 2$ ([held design](#one-baseline-treatment-held-over-the-nodes)) |
| influence curve | the iterated-mean EIF regrouped by the identity $Z_k - \bar Q_k = \sum_l (dN_l(k) - \lambda_l(k))(1\{l = j\} - M_k) + (1 - \sum_l dN_l(k))(Q_{k+1} - M_k)$, so $D_{r,j,t} = \sum_{k \le t} h^r_k R_k [\sum_l \kappa^l(k)(dN_l(k) - \lambda_l(k)) + (1 - \sum_l dN_l(k))(Q^r_{k+1,jt} - M^r_{k,jt})] + Q^r_{1,jt}(H_1) - \psi_{r,j}(t)$, with $\kappa^l(k) = 1\{l = j\} - M^r_{k,jt}$. The first bracket is the hazard term, the second the covariate term. The identity holds for any nuisances, so the efficiency is the iterated-mean fit's. At one cause on the grid it is display (19) of Rytgaard et al. (2022) |
| continuation | $M^r_{k,jt}$ for every $(j, t)$ is the incidence of one hazard curve $\nu^r_k(s, l \mid H_k, a)$ over the later nodes $s = k + 1, \ldots, t_{\max}$. Its pseudo-outcome is the sub-distribution $p(s, l)$ that node $k + 1$'s targeted curve implies, with soft at-risk $\rho(s) = 1 - \sum_{u < s, l} p(u, l)$. `pseudo_learner` fits it cause by cause, regressing $p(s, j)/(\rho(s) - \sum_{l < j} p(s, l))$ with weight $w(\rho(s) - \sum_{l < j} p(s, l))$ on the node design stacked over the later nodes with one indicator per node, clipped into $[0, 1]$ |
| node panel | the node hazard (sub-node 0) and the continuation (sub-nodes $\sigma \ge 1$) as one curve, in the weighted `HazardInputs` form: at sub-node 0 the events $dN_l(k)$, inverse $h^r_k$ and loss weight $w h^r_k$; at sub-node $\sigma$ the events $p(s, l)/\rho(s)$, inverse $h^r_k \rho(s)$ and loss weight $w h^r_k \rho(s)$. The shipped $\kappa$ read on this curve is $1\{l = j\} - M^r_{k,jt}$ at sub-node 0 and the continuation's own bracket after it, so the shipped score of the panel is the node-$k$ bracket of $D_{r,j,t}$ for every horizon and cause together. The panel holds the rows at risk entering node $k$ |
| targeting | one backward pass per regimen. At node $t_{\max}$ down to 1 the shipped one-step walk runs once on the node panel, over every horizon $t \ge k$ and cause; node $k$'s pseudo-outcome is then read from its targeted curve, and $\nu^r_{k-1}$ is fitted on it. No score of node $k$ reads an earlier node, so after node 1 every term of $P_n D^*$ is solved. The record sums each node's score and scale times $n_k / n$, its `relative_score` and the score-equation row read the largest node walk's own relative score, so a stalled node is not diluted by the others, and `converged` holds when every node walk converged; `result.fits[...].hazard.nodes` holds the node records, node 1 first |
| slots and held cells | node 1 takes the slots of the held engine (the arm, the policy's levels, or the observed dose and the branch doses); a later node has one slot, the observed $A_1$. A cell (sub-node, slot key, cause) is held at zero when no follower with positive loss weight has a (soft) event of that cause, and the all-cause hazard is held at one when every such follower's event fraction is one |
| remainder | $\sum_{k \le t} E_0[(\hat h^r_k - h^r_{0,k}) R_k \{\sum_l (\lambda_{0,l} - \hat\lambda_l)(k)\hat\kappa^l(k) + (1 - \sum_l \lambda_{0,l}(k))(\tilde M_k - \hat M_k)\}]$, with $\tilde M_k$ the true regression of the estimated next stage: the iterated-mean product with its node error split into a hazard and a continuation error. It is zero when the mechanism is right, or when every hazard and continuation is. Rytgaard et al. (2022), display (13), is its continuous-time form; their Theorem 2 gives asymptotic linearity in sample under its Donsker condition |
| cross-fitting | with `n_folds > 1`, each fold fits its node hazards and runs an untargeted backward pass on its training rows; the held-out continuations are stitched, and one pooled pass walks every node over every row, as the cross-fitted iterated-mean recursion does ([cross-fitting the recursion](#cross-fitting-the-recursion)). That Theorem 3 of Díaz et al. (2023) carries to the node-panel walk is this package's reading, not the paper's |
| settings | competing causes, observation weights, clusters, `g_bounds` (on the cumulative), `alpha`, `node_bounds=` (on the node hazard only; a bound that excludes a cell is stamped on the record and warned, as on the held engine), cross-fitting, `iterate=` and the bootstrap. `pseudo_learner` defaults to `outcome_learner`'s library read as a regression, so a single classifier passed as `outcome_learner` needs an explicit `pseudo_learner`. The nuisance report scores the node hazards and lists each continuation as `LONGITUDINAL_CONTINUATION_NOT_SCORED` |
| refused | the per-horizon algorithm (H28), `msm=` (H29), a declared `stopping=` rule (H30) and any hazard replay, such as `truncation_curve()` (H31) ([hazard and isotonic refusals](scope-and-refusals.md#hazard-and-isotonic-survival-refusals)) |

Each one-step node walk keeps the hazards and each continuation in $[0, 1)$ with
$\sum_l < 1$, so each unit's $p(s, l)$ is a sub-distribution and the reported curve is a mean of
running sums of non-negative terms. Every curve is then non-decreasing in floating point, as
"Monotonicity" in [hazard-based survival targeting](#hazard-based-survival-targeting) argues, and
each unit's incidences and the all-cause survival from the same hazards sum to one.

| property | iterated mean with $L_k$ | hazard fit with $L_k$ |
| --- | --- | --- |
| estimand, identification, EIF, efficiency | the same | the same; the EIF is regrouped by an identity |
| remainder | product of weight and node-regression errors | the same product, the node error split into hazard and continuation errors |
| curve over horizons | no claim; `isotonic=True` projects each curve on its own and keeps its influence curves | non-decreasing in floating point, with the influence curve of the reported estimate |
| causes | each cause its own recursion | one sub-distribution per unit, so $\sum_j F_j \le 1$ |
| fits per regimen and cause, every horizon reported | $T(T + 1)/2$ regressions of composite pseudo-outcomes | $T$ node hazard fits shared by the regimens, and $T - 1$ continuation fits pooled over the later nodes |
| node bounds | bounds on each node regression | bounds on the cause-specific hazards |

| evidence | what it shows |
| --- | --- |
| `tests/unit/test_hazard_time_varying.py` | on law (H) of `tests/discrete_law_hazard_time_varying.py` passed as weighted data, a wrong hazard and a wrong continuation (both without $L_k$) with the true mechanism give the enumerated truth within `1e-8` at one and two causes, for static arms, a rule, a known policy, an odds tilt at node 1, a "one level up" policy on three arms and a shift of a continuous dose; the untargeted pass misses. A hazard that reads $L_k$ but is misspecified, with a constant continuation, is exact too: the one witness whose covariate term is first order at the initial fit (without $L_k$ in the hazard, every fitted $Q_{k+1}$ is a function of $(W, A)$ and the covariate term is zero there). Saturated learners leave every walk still, and the influence curve equals the iterated-mean curve and the exact EIF within `1e-10`. The regrouping and soft-hazard identities, the held-cell variant, the panel rows and scale, and $w h^r_k$ against the iterated-mean clever covariate. Mutations, each detected by more than `1e-3` and with a control on which its term vanishes: the curve or the panel without the covariate term, without the hazard term, a weight with its own node's retention, a stale pseudo-outcome, a hard at-risk set, $\kappa$ without its tail (on a fit reporting the last horizon only, since a walk over every horizon masks it), and the observed slot at a policy node. Also a coherent curve on a draw where the iterated-mean curve decreases, held continuation cells, $L_1$ alone (also under pooled censoring on the iterated-mean path), `node_bounds=` and an excluded cell, five folds on 20,000 draws within four standard errors, a continuous $L_k$ against a Gauss-Hermite truth, clusters, `iterate="best"` and the bootstrap, the nuisance-report omissions, a walk stopped short, H6 and H28 to H31, and `markov_order=0` on law (H): with saturated outcome learners and a wrong treatment model the fit is exact, and a window whose first arm skips the held treatment (the pre-Fix-12 `window_arm_start`) misses by more than `1e-3` |
| `tests/unit/test_hazard_time_varying_multinode.py` | on law (M) of the same module, three binary nodes with $A_k$ reading $(W_1, A_{k-1}, L_k)$ and a hazard reading $A_{k-1}$, passed as weighted data: a wrong hazard and continuation with the true mechanism give the truth within `1e-8` at one and two causes for static arms, a rule of $L_k$ and a known policy reading $A_{k-1}$, and the untargeted pass misses. The influence curve equals the iterated-mean curve and the exact EIF; the weight is the iterated-mean clever covariate; a multi-node fit whose later treatments copy $A_1$ equals the held fit within `1e-10`. Slot defects are invisible under a true mechanism, so their mutations run with saturated hazard and continuation and a mechanism without $L_k$, each with a control: the held slot at later nodes, the level-plan predictions, a policy read at the level path, and the observed slot at every policy node. A three-level node 2, a held cell keyed by $A_3$, `markov_order=0`, declared factors at every node, $L_1$ alone (path engine, H23 and H26 still refusing), a continuous $L_k$ against a Gauss-Hermite truth, five folds on 20,000 draws, H27 and the refusal order |

The [hazard covariates-after-baseline study](method-evidence/hazard-time-varying.md) covers one-step
fits with one binary covariate per node after baseline on Markov laws, with correctly specified or
misspecified low-dimensional learners: two static arms with one cause and with two causes, in sample
and on five folds, and a policy one level up at node 1 against the natural course on three levels.
Support rows `G63.held` license, for the [targets it scored](#which-estimates-a-support-row-covers),
their point estimates and Wald intervals, and the simultaneous band on the one-cause and two-cause
fits. The support key marks these fits with its `later_covariates` option, so no row of the hazard
engine above covers them. Another composition, such as a rule or known policy, observation weights,
clusters, `node_bounds=` or a Markov order, matches no row and is labelled `experimental`.

### A treatment at several nodes with covariates after baseline

With a categorical treatment $A_k$ at every node, the history is
$H_k = (W, \bar L_k, \bar A_{k-1})$, a regimen sets a static arm, a known rule $d_k(W, \bar L_k)$, which reads no earlier treatment, or a
known policy $q_{r,k}(a \mid H_k)$ at each node, and $h^r_k = \prod_{s \le k} q_{r,s}(A_s \mid H_s) / (g_s c_s)$
is the iterated-mean clever covariate at the observed history. The estimand, the influence curve,
the node panel, the backward pass and the remainder are those of this section's first table with $H_k$ in
place of $(W, \bar L_k, A_1)$. Identification is sequential randomization of $A_k$ given $H_k$,
censoring at random and positivity of the regimen, Díaz et al. (2023), Theorem 1. The pass reads
each node at the observed history and builds no treatment path, so the path enumeration and its cap
(H17) do not arise.

| item | contract |
| --- | --- |
| slots | the regimen's values of $A_k$ at the observed history. A static arm or a rule has one slot, its level at $H_k$; a known policy has every level of node $k$, with $q = q_{r,k}(\cdot \mid H_k)$ read at the observed earlier treatments, and its observed slot is the observed $A_k$ |
| initial hazards | the current-level predictions: slot $a$ at node $k$ holds $\lambda_l(k \mid H_k, A_k = a)$, the hazard learner's prediction at the observed $\bar A_{k-1}$ with only $A_k$ set to $a$ |
| held cells | keyed by the level of $A_k$, with node $k$'s own level count, so nodes may differ in their number of levels |
| mechanism | fitted on the regimens' plans at the observed histories and read as the iterated-mean cumulative. A declared treatment or retention factor is one value per row at the observed history, which is what the pass reads, so declared factors fit at every node (H26 does not apply) |
| `markov_order=` | each nuisance design reads the window of `LongitudinalData.window_arm_start`, which keeps the arm before the window's first covariate, as on the iterated-mean path (H23 does not apply) |
| refused | H28 to H31 as on a held design; a continuous or mixed node (H22); a modified treatment policy or an odds tilt of a declared mechanism at any node (H27), which is not built on this route yet. A tilt of an estimated mechanism meets the targeted fit's tilt refusal ([hazard and isotonic refusals](scope-and-refusals.md#hazard-and-isotonic-survival-refusals)) |

`refuse_hazard_design` checks H3, then H28, H29 and H30, then H22, then H27 per regimen and node, a
modified treatment policy before a tilt at each node, all before any learner.

The [hazard multi-node covariates-after-baseline
study](method-evidence/hazard-time-varying-multinode.md) covers one-step fits on one law with a
binary treatment at each of three nodes and one binary Markov covariate before the treatment at
nodes 2 and 3, under always, never, a known rule and a known policy, with correctly specified or
misspecified low-dimensional learners, in sample and on five folds. Support rows `G63.multinode`
license, for the [targets it scored](#which-estimates-a-support-row-covers), their point estimates
and Wald intervals, and the simultaneous band on the in-sample fit. The key's `later_covariates`
option on the unheld treatment axis keeps these fits off the rows of the path engine (`G62`) and of
the held design (`G63.held`). Another composition, such as competing causes, more than two levels at
a node, observation weights, clusters, `node_bounds=`, declared factors or a Markov order, matches
no row and is labelled `experimental`.

### A treatment at several nodes on the hazard path

`survival_model="hazard"` takes a categorical treatment at several nodes,
$O = (W, A_1, C_1, Y_1, \ldots, A_T, C_T, Y_T)$ with no covariate measured after baseline, on both
algorithms. With a covariate after baseline the fit is the backward pass of
[a treatment at several nodes with covariates after baseline](#a-treatment-at-several-nodes-with-covariates-after-baseline),
which builds none of the paths below. A regimen sets a known density $q_{r,k}(a_k \mid \bar a_{k-1}, W)$ at each node: one-hot
for a static arm or a known rule of $W$, and the declared density for a known stochastic policy. The
implementation is `path_slots` and the multi-node branches of `longitudinal/hazard.py`. The notation
is that of [hazard-based survival targeting](#hazard-based-survival-targeting), with a treatment path
$u = (u_1, \ldots, u_T)$ and $\lambda_l(k \mid \bar u_k, W)$ the hazard given the treatment history
through node $k$.

| item | contract |
| --- | --- |
| estimand | $\psi_{r,j}(t) = E \sum_u q_r(u \mid W)\, F_j(t \mid u, W)$ with $q_r(u \mid W) = \prod_k q_{r,k}(u_k \mid \bar u_{k-1}, W)$ and $F_j(t \mid u, W)$ built from $\lambda(\cdot \mid \bar u_k, W)$ as in the held case |
| identification | sequential randomization of $A_k$ given $(W, \bar A_{k-1})$ among the units at risk, censoring at random given $(W, \bar A_k)$, and positivity of the regimen along every path it puts mass on. This is the g-formula of a longitudinal design without covariates after baseline |
| influence curve | $D_{r,j,t} = \sum_{k \le t} \sum_l \bigl[\sum_{u:\, \bar u_k = \bar A_k} \frac{q_r(u \mid W)}{\prod_{s \le k} g_s(u_s \mid \bar u_{s-1}, W)\, c_s(\bar u_s, W)}\, \kappa^l_{j,t}(k, u, W)\bigr] R_k\,(dN_l(k) - \lambda_l(k \mid \bar A_k, W)) + \sum_u q_r(u \mid W) F_j(t \mid u, W) - \psi_{r,j}(t)$, with $\kappa^l_{j,t}(k, u, W) = 1\{k \le t\}[1\{l = j\} - (F_j(t \mid u) - F_j(k \mid u)) / S(k \mid u)]$ read on path $u$'s own curve. The inner sum runs over the paths that agree with the observed history through $k$. It is the discrete-time special case of the canonical gradient of Rytgaard, Gerds and van der Laan (2022), Theorem 1, display (19), with no covariate intensity: only the event intensities carry a term, and the treatment and censoring factors enter the weight $h^G$ alone. On a held design the inner sum has one term and the curve is the held one |
| submodel | the multinomial logistic fluctuation of the held case, with direction $\sum_{u:\, \bar u_k = \bar s_k} q_r(u \mid W) \kappa_r(k, u, W) / \overline{gc}_k(u, W)$ at slot $s$ and node $k$. The treatment and censoring factors are never fluctuated (Rytgaard, Gerds and van der Laan 2022, Section 5.2) |
| slots | every slot is a full treatment path for every unit, built from the regimen on every row: a static arm broadcasts its labels, a rule is evaluated on $W$, and a policy contributes every path with positive mass for some unit, enumerated node by node from the declared density at each counterfactual prefix, with prefixes of zero mass pruned. Each regimen owns its slots, so a path two regimens share is two slots, each carrying only its own regimen's mass |
| one law | one hazard $\lambda(k \mid \bar a_k, W)$ appears in every slot whose prefix through $k$ is $\bar a_k$. The initial copies are equal, and the direction is summed over the prefix class, so every copy moves by the same amount and the state stays one law. The plug-in is then a substitution estimator |
| at risk | the risk set at node $k$ is the units at risk whose observed history through $k$ matches some slot's prefix. A unit that left every slot keeps no residual, and its own hazard on a path that no slot follows is never moved |
| mechanism | the weight of slot $u$ needs $g_s(u_s \mid \bar u_{s-1}, W)$ and $c_s(\bar u_s, W)$ at the slot's own history, also where it differs from the unit's observed history. Each slot is filed as an internal static plan with the slot's codes, so an estimated mechanism is predicted at that history and the cumulative $\prod_{s \le k} g_s c_s$ is the iterated-mean cumulative of that plan, with `g_bounds` on the product. A declared factor is one value per row at the observed history, so it can stand only where every history agrees: the treatment probabilities of the first node, declared in the mapping form `treatment_probabilities={first column: {level: column or array}}` (an array over every node is refused even with missing later columns). A declared treatment factor at a later node, or declared retention at any node, is refused (H26); with it the copies of one hazard drift apart across units and the estimate misses the truth while the walk converges. The cumulative diagnostics read the mechanism at the observed history |
| cap (H17) | when a regimen draws from a known policy, the fit refuses before any learner if the predicted traced (`tracemalloc`, not resident) peak $(a + bJ)\,nTU + c\,nUp$ passes 2 GiB, where $U$ counts the slots over every regimen and $p$ the design columns. The walk state and its copies hold $(n, T, U, J)$ arrays, and the curves, weights and copy structure hold $(n, T, U)$ arrays that do not grow with the causes. Eight whole one-step fits at `iterate="best"` gave $a \approx 145$ and $b \approx 132$ bytes by least squares, raised to `PATH_SLOT_BYTES` $a = 165$ and `PATH_STATE_BYTES` $b = 150$. Re-measured on the eight fixtures with both `targeting` values, and on two of them at ten folds with both `iterate` values (24 fits, `PEAKS` in `tests/unit/test_hazard_multinode.py`), the prediction with the design floor sits 18 to 53 per cent above every measured peak (18 to 31 per cent except at the 44-column fixture, where the floor adds), with no growth of the bytes per value in $T$ or $U$ up to $U = 128$ and no higher peak at ten folds. A design with 44 columns peaked no higher than one with 5, and `PATH_DESIGN_BYTES` $c = 8$ is a floor. A fit with `ratio_trim=` also holds the trimmed weight, its implied cumulative and bound, the moved cells and each regimen's own walk state, so `path_peak(trimmed=True)` adds 33 bytes per $(n, T, U)$ value and 8 per $(n, T, U, J)$ value, counted from the array sizes. A static arm or rule adds one slot per regimen, as an arm adds one level on the held design, which has no cap, so a fit without a policy draw is never capped. `LTMLE(max_memory_bytes=...)` replaces the 2 GiB limit, higher or lower; the targeting and its replays rebuild the slots without checking the cap again |
| held cells | a cell is (node $k$, prefix value $\bar a_k$, cause), and its followers are the units at risk at $k$, of positive weight, whose observed history through $k$ is $\bar a_k$. When followers exist and none has an event of that cause, every copy of that hazard is held at zero; a full cell holds every copy at all-cause one. A prefix with no follower holds nothing, and [the policy's share in it](#histories-that-no-unit-has) can withhold the interval |
| remainder | a sum over nodes of products of the hazard error and the error of the cumulative path weight $q_r / \overline{gc}$ (Rytgaard, Gerds and van der Laan 2022, display (13) and Remark 1), so the estimate is consistent when either every hazard or every treatment and censoring factor is consistent. Asymptotic linearity follows under a remainder of $o_P(n^{-1/2})$ and a Donsker condition (their Theorem 2) |
| settings | competing causes, observation weights, clusters, cross-fitting, `node_bounds=`, `stopping=`, `step_bound=`, `iterate=`, `msm=` and `truncation_curve()` act on the walk as on a held design |
| refused | `markov_order=` (H23), a continuous or mixed node (H22), a modified treatment policy at the first node (H21) or after it (H15), a declared treatment factor after the first node or declared retention at any node, which also covers a tilt of a declared mechanism there (H26), and `hazard_pooling="pooled"`, a `Separable` regimen, `SurvivalCTMLE` and `SurvivalDRTMLE` (H18) ([hazard and isotonic refusals](scope-and-refusals.md#hazard-and-isotonic-survival-refusals)) |

| evidence | what it shows |
| --- | --- |
| `tests/unit/test_hazard_multinode.py` | on an exact law with two and three binary nodes, realised exactly as weighted data, a wrong hazard learner with the true mechanism gives the exact $\psi_{r,j}(t)$ within `1e-8` on both algorithms for a static arm, a rule of $W$, a policy that reads the earlier arm, and a regimen that draws at node 1 and then stays, while its plug-in misses. The same holds for each of two competing causes and for a working model over four two-node paths. The copies of one hazard are bit-equal after the walk, and with saturated hazards the influence curve equals the iterated-mean curve within `1e-10`. Declared first-node treatment probabilities give the same exactness, and the true mechanism declared at every node, or the true retention declared, is refused before any learner (H26). Mutations: dropping the plug-in term, slots read from the observed plan values, each slot's later treatment factor read at the unit's observed history (the walk converges and the estimate misses), copies updated apart, slot mass counted twice, a wrong node-1 weight, a residual kept for a deviated unit, and a working model targeting the cells, each miss or break an identity. Also an empty prefix cell holds every copy, a treatment that never changes reduces to the held fit, the settings above carry over, the cluster variance is that of the summed curve, the cross-fitted path hazards equal a manual refit, the replay at the fitted bound is bit-identical, H17 fires before any learner when a policy draws, and static arms past the same predicted peak reach the learners |
| `tests/unit/test_hazard_refusals.py` | H15, H18, H21, H22, H23 and H26 by type and the named part of the message, before any learner |

The registered study [treatment at several nodes on the hazard path](method-evidence/hazard-multinode.md)
measures this fit on a three-node and a four-node law with a binary treatment, one cause and
logistic learners, in sample, at n = 2,000. Its regimen fits use `targeting="iterative"`, and the
support rows `G62.three_node` and `G62.four_node` license static arms, known rules and known
policies there, with the simultaneous band. `G62.msm` licenses a working model over the static
paths of three nodes with `targeting="one_step"`. The one-step walk over regimen curves is reported
on 200 draws with no verdict, so a one-step regimen fit matches no row. A cross-fitted or
competing-risk fit, another node count, or a treatment with more than two levels also matches
no row. Each is labelled `experimental`.

### The isotonic projection

`isotonic=True` projects each survival or competing-risk curve onto a non-decreasing curve over the
reported horizons. It applies to an `LTMLE` fit with either survival model. Westling, van der Laan
and Carone (2020), Section 2.1, give the rule. On a grid in one dimension the projection is the
pool-adjacent-violators algorithm (PAVA).

| item | rule |
| --- | --- |
| levels | the fit projects the reported levels of each regimen and cause, in horizon order, by unit-weight PAVA (`scipy.optimize.isotonic_regression`). A curve that does not decrease is returned bit for bit |
| curve band limits | the fit builds the band at the unprojected levels. It then projects each curve's lower limits and upper limits by the same PAVA (Westling et al. 2020, Theorem 1 (iv) and (v)) |
| contrasts | each contrast is the difference or ratio of projected levels. Its band is kept as built |
| what does not move | every influence curve, every standard error, and the critical value |
| a parameter with no interval or a supplemented variance | a `constant_node_plugin` parameter, and one that adds the node-variance supplement, is left out of the band, and so out of the band projection |
| record | `result.isotonic_moves` lists `(regimen, cause, horizon, before, after)` for each moved level. `summary()` prints an `isotonic_moves` note that names each moved level, in any split |
| identity | a one-step hazard fit, a fit with one reported horizon, and a curve that does not decrease |
| refused | an end-of-study outcome (H3), `msm=` (H5), and a point-treatment functional (H10) |
| bootstrap | shown with the label `experimental`. No support row lists `bootstrap` for a projected fit |

R `lmtp` 1.5.4 `lmtp_survival` projects over every grid time with `isotone::gpava` and unit
weights. `cleverly` projects over the reported horizons only. The two agree when the reported
horizons are every grid time. `test_e9_the_projection_is_pava_and_lmtps_transcription` transcribes
the `lmtp` arithmetic over all grid times and compares it with the fit.

The projection changes what the reported numbers mean, and each claim below holds only under its
condition.

| claim | condition | source |
| --- | --- | --- |
| the projected curve band covers the truth whenever the unprojected band covers it | any $n$ | Westling et al. (2020), Theorem 1 (iv). `test_e9b_the_projected_band_keeps_coverage_and_is_no_wider` |
| the projected curve band is no wider on average or at its maximum | any $n$ | Theorem 1 (v). The same test |
| the projected levels have a sup error over the reported horizons no larger than the unprojected levels | any $n$ | Theorem 1 (i) |
| a pointwise interval at a projected level, with the unprojected standard error, is valid | only when the true curve is strictly increasing at the reported horizons. On a fixed finite grid the projection is then the identity with probability tending to one | Theorem 2, and the sentence after Corollary 1 |
| the influence curve of a projected level is the unprojected one | a reporting convention, not an asymptotic statement. At a flat region the limit law of a projected level is not Gaussian | Theorem 2 and Corollary 1 cover the strictly increasing case only |

Two mutation controls guard the rule. The test
`test_m13_a_band_centred_on_the_projected_estimate_fails_e9b` centres a band on the projected
estimate with the unprojected half-widths, and that band loses coverage. The test
`test_m10_an_influence_curve_moved_with_its_level_fails_e9` moves the influence curve with the
level, and the identity check fails.

The `isotonic_t2` cell of the [point survival curve study](method-evidence/point-survival-curve.md)
fits `isotonic=True` with saturated cell-mean learners, so the projection moved no level in its
4,800 replications. On a two-horizon iterated-mean fit the difference of the two levels is
$D = P_n[H_1\, dY] + P_n[(1 - H_1)\, dQ^*]$ up to the node-1 score residuals, with
$dY = (1 - Y_1) Q^*_{2} \ge 0$ and $dQ^*$ the gap between the two horizons' node-1 regressions.
The second term is zero when the node regressions are saturated cell means and the treatment
and censoring mechanisms are cell shares that no `g_bounds` truncation touches, because $H_1$
then sums to the cell count in each cell. Such a fit never binds once the node-1 score is
solved, while a residual left by a loose solver tolerance can still move a level slightly.

A logistic outcome learner beside a linear pseudo-outcome learner on a continuous covariate can
bind. The registered study [binding isotonic projection](method-evidence/isotonic-binding.md)
fits that pairing on a two-node law with a continuous covariate and a strictly increasing risk.

| claim | cell | measured |
| --- | --- | --- |
| the interval at the projected level, with the unprojected SE, is calibrated where the projection binds | `interval_calibration/projected_t1` | coverage 0.942, SE ratio 0.98, inside the calibration bands |
| the projection moves the never horizon-1 level | `binding_witness/never_t1` | 0.354 of draws |
| it moves the level materially | `material_move/never_t1` | at least 0.1 SE on 0.193 of draws, at most 0.564 SE |

The projected and unprojected intervals disagree on 0.64% of draws, so the study bounds the
coverage the projection costs at these move sizes and cannot show a gain. A flat truth and other
learner pairings are untested.

### Known node mechanisms

A sequentially randomized trial, such as a SMART, fixes its treatment probabilities by design. A
study can also know its retention probabilities. Declare either with `treatment_probabilities=`
and `censoring_probabilities=` in `LTMLE.fit` or in `LongitudinalData.from_frame`. In the study
API, declare them with `LongitudinalTreatment(treatment_probabilities=...,
censoring_probabilities=...)`. A time-to-event input declares its baseline mechanism as a level to
column mapping, in `LongitudinalData.from_time_to_event(treatment_probabilities=...)` or in
`TimeToEvent(treatment_probabilities=...)`. A declared node fits no learner, so the fold-support
check skips it.

| keyword | form | reading |
| --- | --- | --- |
| `treatment_probabilities` | `{"A1": {0: "p1_0", 1: "p1_1"}, ...}` | each node's levels mapped to frame columns of $P(A_t=a\mid\text{observed past})$. Nodes left out are estimated. This form is required when the nodes have different level sets |
| `treatment_probabilities` | `(n, T)` array | $P(A_t=\text{levels}_t[1]\mid\text{observed past})$, at binary nodes only |
| `treatment_probabilities` | `(n, T, K)` array | the full matrix, when every node shares $K$ levels |
| `censoring_probabilities` | `{"C1": "r1", ...}` or `(n, T)` array | $P(C_t=1\mid\text{observed past})$ |

A value on a row that is not at risk at its node is never read, and it may be missing. A missing
value on an at-risk row is refused with the row count. A node may give an arm probability one, as a
SMART does for the units it does not re-randomize. A declared zero for the arm an at-risk unit took
is refused, because the data contradict it. A declared retention of zero for a unit that stayed is
refused for the same reason.

A declared zero can also leave a regimen unidentified. The fit refuses such a regimen before any
learner. The check reads the rows that followed the plan through the previous node and are at risk
at this one.

| node | refused when, on a row at risk under the plan |
| --- | --- |
| label or rule | the declared probability of the assigned arm is zero |
| known stochastic policy | the policy puts mass on an arm whose declared probability is zero |
| modified treatment policy | the policy sends a unit to a level whose declared probability is zero |
| declared censoring | the declared retention of a unit that took the plan's arm is zero |

No unit with such a history can follow the regimen, so its mean there would extrapolate the
outcome regression. The message names the regimen, the node and the row count.
`tests/unit/test_known_node_mechanisms.py` checks a SMART whose responders keep their first arm with
certainty: the regimen that switches them is refused, and `always` is fitted.

A node's factor is the declared probability of the arm each row is *assigned*. The clever covariate
is nonzero only where the plan's history equals the observed one. The declaration describes the
observed history, so the fit reads it only where the two agree. That is the meaning of `ltmle`'s
numeric `gform`. On a held design the one decision is the one declared node.

With every treatment and censoring factor known, the remainder is zero and the curve is
$D^*(\bar Q_\infty,g_0)$ for any outcome regression. Theorem 2 of van der Laan and Gruber (2012)
states the double robustness. Their Section 4, page 19, states the curve at $g_n=g_0$. Petersen et
al. (2014), Appendix B, Corollary 1, give the identity $-P_0D^*(Q,g_0)=\Psi(Q)-\psi_0$.

With the treatment declared and the censoring estimated, the censoring factor must be consistent.
That is the common SMART analysis. With a wrong outcome regression, the interval is conservative
for a correctly specified parametric censoring model. It is not established for a flexible
censoring learner.

**Bounds.** The cumulative bound applies to the running product of the declared factors on every
row that follows a plan. A product outside `g_bounds` moves the estimate with no variance reason,
so the fit refuses before any learner. The message names `g_bounds` and the node where the product
first leaves the bounds. Products fall fast: 0.5 at each node reaches 0.01 near the seventh node.
Pass a lower bound below the smallest declared product, such as `g_bounds=(1e-8, 1.0)`.

`truncation_curve()` runs the same check on each pair of its grid before any replay. A pair that
the fit refuses is refused with a sentence that quotes the fit's condition, and with the
`invalid_declaration` code. A curve row therefore never truncates a declared product. With every factor declared, the curve over
admitted pairs is flat. With the censoring estimated, an admitted pair can still truncate the
estimated factor, and the curve reports that movement. `tests/unit/test_known_node_mechanisms.py`
pins the refusal, the flat curve and the estimated-censoring case.

| composition | result |
| --- | --- |
| static, dynamic and known stochastic plans, `msm=`, cross-fitting, clusters, survival and competing risks, held and time-to-event designs, `n_bootstrap=` | supported. A bootstrap replicate carries the declared values of its own rows |
| a modified treatment policy at a categorical declared node | supported. The ratio numerator $g^d_t(A_t\mid H_t)$ reads the declared matrix by the discrete formula. A declared node is the degenerate estimate $g_n=g_0$, so the remainder, a product of the ratio error and the outcome error, is zero |
| a continuous node | refused. A known density is not supported |

The support key names each declared factor by role and node, `known_treatment@t` or
`known_censoring@t`, and never by column name, so renaming the columns leaves the support row and
label unchanged. `LongitudinalConfig.known_factors` and the summary keep the column names. On a
time-to-event design, grid time $g_j$ declares the retention of node $j+1$, so the key reads the
node and not the grid value. A drift-corrected survival fit that declares some censoring factors
and estimates others also names each estimated node, `estimated_censoring@t`
([time-to-event outcomes](dr-tmle/theorem.md#time-to-event-outcomes)). `tests/unit/test_known_node_support_keys.py` refits two registered
cases with every column renamed, and on a grid of 2 to 10.

**Weights.** A weighted fit estimates the regimen mean in the tilted law
$dP_w = w\,dP/E[w]$ and divides by that law's node factors. At a treatment node Bayes' rule gives
$P_w(A_t=a\mid H_t) \propto g_{0,t}(a\mid H_t)\,E[w\mid A_t=a,H_t]$, and a retention node is the
same with $C_t$ given $(H_t, A_t)$. Beside non-constant weights a declared node therefore needs
`mechanism_law=`, as in the [point case](point-treatment-tmle.md#known-treatment-mechanism). A
node whose every declared value is 0 or 1, such as a retention of one for every unit still
observed, is the same law under both readings and needs none, and constant weights tilt nothing.

| `mechanism_law` | at each declared node with a value in $(0,1)$ |
| --- | --- |
| `"target"` | the fit divides by the declaration, and everything above holds in $P_w$ |
| `"sample"` | the fit estimates the tilted factor as the normalised product of the declaration and the node learner's classification on the rows at risk, with weights $w$ over the declared probability of what each row did, normalised to mean one in each training fold. A treatment or retention factor reads the classifier at each plan's history and the declaration at the observed row |

A `"sample"` node is an estimated factor: it is not a known factor in
`LongitudinalConfig.known_factors`, the support key or the summary, and `g_bounds` truncates it
like any estimate. The remainder is then the ordinary product of the factor errors and the outcome
errors, so the interval holds when both are consistent at a product rate faster than
$n^{-1/2}$, and the fit is not efficient in the model in which the declaration is known. The node
learner must accept `sample_weight`. `LTMLE` refuses an odds tilt (`Incremental`) at a
`"sample"` node, because it reads a tilt as a known policy only from a declaration it divides by;
`IPSI` estimates that tilt with its mechanism term. The parametric g-formula draws the natural
treatment at a `"sample"` node from the same product. `tests/unit/test_known_mechanism_weights_longitudinal.py`
checks LTMLE, SDR and IPSI against a longhand g-formula on $P_w$ on the censored SMART law with a
weight that reads $L_0$, $A_1$, $C_1$ and $L_1$, with mutation controls for the training rows,
`fit_rows`, the plan history of the retention and the declared factor.
The registered study
[a declared treatment mechanism beside sample-reading weights](method-evidence/known-mechanism-sample-weights.md)
measures cross-fitted `LTMLE` under `"sample"` on a two-node law with a continuous outcome and a
weight that tilts the first node, at n = 4,000 (support row `G64`, which requires the
qualifier `tilted_mechanism` and so covers no ordinary weighted fit). The interval is calibrated with
every nuisance correct, the estimate stays unbiased with the first node regression wrong, and the
`"target"` reading is biased.

The nuisance report shows `LONGITUDINAL_KNOWN_MECHANISM` in place of each declared node's row.
`LongitudinalConfig.known_factors` names the declared treatment and censoring columns, and the
summary prints them on one line.
`tests/unit/test_known_node_mechanisms.py` checks a two-node SMART exact law: a wrong outcome
regression with every factor declared returns the truth, with and without declared censoring. It
also checks four compositions: a modified treatment policy, a held survival design, competing risks
and a time-to-event container. In each one, a declared factor and a learner that returns it give
one fit. The
registered [known-node-mechanisms study](method-evidence/known-node-mechanisms-ltmle.md) pairs
the fit with R `ltmle` at a numeric `gform`. The
[sequential offers tutorial](../examples/sequential-offers.ipynb) declares a three-level offer at
three nodes beside an estimated consent model.

### Learned regimens

Each learned regimen is checked on its own scored followers in each draw.

`LTMLE(regimens=LearnedRegimen())` estimates the value of a sequence of treatment rules learned
from the data, one rule at each of $K \ge 2$ decision nodes. It needs a binary treatment at each
node, an end-of-study outcome and at least five folds. The target is the stacked value of
[part (e) of the learned-rule contract](point-treatment-tmle.md#learned-rules),

$$
\psi_n^{\mathrm{target}} = \sum_{v=1}^{V} \frac{n_v}{n}\, \Psi_{d_{nv}}(P_0),
$$

where $d_{nv} = (d_{nv,1}, \dots, d_{nv,K})$ is the rule sequence learned on the training rows of
fold $v$ and
$\Psi_d$ is the mean outcome had every unit followed $d$ and stayed uncensored. Nodes are counted
from 1 here, so node $t$ is the intervention node $A(t-1)$ of van der Laan and Luedtke (2015). The
target depends on the sample through the rules (Section 7 of that paper).

The interval covers the target under the conditions of that paper's Theorem 6, read node by node:
a fixed limit rule sequence, a bounded efficient influence function and the usual second-order remainder. An optimal
rule can be nonregular at a tie, which this limit condition excludes. With an estimated
mechanism, the reported curve omits the $D_g$ term of Corollary 3. It is then the influence curve
when the outcome regressions are consistent, and conservative when each fold's mechanism is a
maximum-likelihood fit in a correct model.

The source treats two time points. At $K$ nodes the step is the package's own extension: within a
fold the rules are fixed, so each fold's target is the value of a fixed dynamic regime, whose
sequential g-formula and influence function are the ones `LTMLE` uses at any number of nodes.
The remainder is the double-robust product summed over the $K$ nodes, and the limit-rule condition
must hold at every node, so the count enters only as a finite sum. The positivity product has
$K$ factors, so the mechanism bounds bind sooner.

Each fold learns its sequence by backward plug-in Q-learning on its training rows (van der Laan
and Luedtke 2015, Theorem 1), from node $K$ down. Node $k$ is fitted once per arm prefix
$\bar a_{k-1} = (a_1, \dots, a_{k-1})$ and arm $a_k$, on the training rows uncensored through
node $k$ that took $\bar a_{k-1}$ and $a_k$. At node $K$ the regression is of the outcome; below
it, of the node-$(k+1)$ value carried at that node's rule under the prefix $(\bar a_{k-1}, a_k)$.
Then
$d_{nv,k}(\bar a_{k-1}, \bar L(k)) = 1\{\bar Q_{k}(\bar a_{k-1}, \bar L(k), 1) - \bar Q_{k}(\bar a_{k-1}, \bar L(k), 0) > 0\}$,
with a tie to arm 0, so each earlier rule reads the learned later ones. A fold fits
$2^{K+1} - 2$ regressions, 6 at two nodes and 14 at three.

Each row's rule sequence is read forward: node $k$'s rule is the one of the prefix the earlier rules assigned. Each validation row
is evaluated under its own fold's sequence. The mechanism is fitted after the rules, at the
stitched plan of each row's own sequence, so the clever covariate $H_t$ reads each row's own
rule. Before any learner, a fold whose training rows hold no at-risk row of a prefix and arm
refuses, and the message names that branch, such as `learned regimen branch (1, 1, 1)`.

Targeting fits one pooled logistic fluctuation per node, from node $K$ down to node 1, over every
validation row (van der Laan and Luedtke 2015, Appendix B). The curve of row $i$ is
$Z_i - \hat\psi$, with $Z_i = \bar Q^*_{1}(d_{n v(i)}) + \sum_t H_{t,i}(\bar Q^*_{t+1,i} - \bar Q^*_{t,i})$
and $\bar Q^*_{K+1} = Y$. The curve variance is $\frac{1}{n(n-1)}\sum_i (Z_i - \hat\psi)^2$. It is the
fold-centred form of Appendix B plus the spread of the fold means around $\hat\psi$, so it is
never smaller. Under Theorem 6's fixed limit the spread is $O_P(1/n)$, and both forms estimate the
same variance. The fit uses the pooled-centred form for its stacked target, as the point-treatment
report does.

**Covariance between folds.** Each fold helps train the rules scored on the other folds.
The reported variance adds $\max(0,C)$ to the curve variance. Write $D_v$ for $Z$ evaluated
with fold $v$'s **untargeted** regressions, rules and mechanism, and $D_{uv}$ for the same
function fitted without either fold. With $P_v$ the average over fold $v$ and $w_v=n_v/n$,

$$
T_{vu}=P_v(D_v-D_{uv}),\qquad C=\sum_{u\ne v}w_v w_u T_{vu}T_{uv}.
$$

To see the identity behind this approximation, put $F_v=(P_v-P)D_v$ and
$F_v^u=(P_v-P)D_{uv}$. For independent rows, splits drawn independently of the data and
data-independent learner randomness, condition on the split, randomness and rows outside
$v$. Both functions are fixed, including every earlier regression on later predictions,
for any $K$. Both errors therefore have conditional mean zero. Since $F_u^v$ depends only
on rows outside $v$, $E[F_v F_u^v]=E[F_v^u F_u^v]=0$. Exchanging the folds also gives
$E[F_u F_v^u]=0$. Expanding the product now gives

$$
E[F_u F_v]=E[(F_u-F_u^v)(F_v-F_v^u)].
$$

The fit omits the unknown population centring in each difference. The resulting cross terms
have no known sign. The calculation also leaves out the shared fluctuation, the drift and
the mechanism estimation term of Corollary 3. With `ratio_trim=` the pair uses its own ratios
at the full fit's threshold, which reads both held-out folds and breaks the conditioning
argument. When the trim binds, only the plug-in spread includes the addition. For a continuous
outcome the moves return to outcome units before the products are taken.

The new interval contains the curve interval on the same scale. This preserves its limiting
coverage under the stated conditions. Where rules fail to settle, the correction can stay
random and there is no general coverage guarantee. All learned regimens read experimental.
With two folds, `LearnedRegimen(fold_covariance=False)` or a failed pair the whole fit keeps
the curve variance and reports `no_fold_covariance` in its support key. A failed pair gives
a warning naming both folds. Lack of followers in a pair can cause this even when every
ordinary training fold has followers.

The $V(V-1)/2$ additional fits run under `n_jobs`. Each fits $2^{K+1}-2$ rule regressions,
$K$ outcome regressions and up to $2K$ treatment and retention models. A known factor
needs no regression. The [covariance study](method-evidence/learned-regimen-fold-covariance.md)
measures the interval: it covers 0.943 at two nodes with no effect, and 0.873 without the
term. `tests/unit/test_learned_regimen_fold_covariance.py` checks
the identity by enumeration and the moves by independent refits at two to four nodes.

`result.learned_regimen` is a `LearnedRegimenRecord`. It holds each fold's stored rule
sequences, `fold_rules` with shape (folds, rows, $K$), each fold's blips, the fold weights
$n_v/n$ and a `LearnedRegimenNode` per node. A node record gives each fold's treated share among
its held-out rows at risk, quantiles of the absolute blip and the share of rows on which two
folds' rules disagree. At node $k$ the rows at risk are the rows uncensored through node $k-1$
whose arms at every earlier node are the ones their fold's rules assign. Node $k$'s disagreement
reads every row uncensored through node $k-1$, and it also counts a row whose folds chose
different earlier arms, because each fold's node-$k$ rule is the one of its chosen prefix. The
summary prints the target and these shares.

| request | result |
| --- | --- |
| two nodes, with censoring after each node and every option at its default | experimental. The [learned-regimen study](method-evidence/learned-regimen-ltmle.md) measured the interval without the covariance between folds |
| two nodes on an uncensored panel | experimental. The key reads no censoring, and no cell measures it |
| `node_bounds=`, `ratio_trim=`, a stopping rule, `treatment_probabilities=`, a continuous outcome with `q_bounds=` | experimental. Bounds and trimming change the estimator and leave the target unchanged. A node bound also bounds the Q-learning regression of its node, so it can change the rules. A trimmed ratio reads the node-2 code on every uncensored row, so the rule is evaluated there. On a continuous outcome the regressions run on the outcome rescaled to $[0, 1]$ by the declared support. The rule is the sign of a blip, so a wider support leaves it unchanged under a learner whose predictions follow an affine change of the outcome, such as least squares |
| three nodes, with censoring after each node and every option at its default | experimental. The [three-node learned-regimen study](method-evidence/learned-regimen-ltmle-three-node.md) measured the interval without the covariance between folds |
| three nodes on an uncensored panel | experimental. The key reads no censoring, and no cell measures it |
| four or more nodes | experimental. The node count is part of the support key, so no row covers it, and no study cell measures it. The construction at four nodes is checked below |
| one node | refused. One node is a point treatment; use the [learned rules](point-treatment-tmle.md#learned-rules) of a point treatment |
| a survival, competing or repeated outcome; a node that is not one binary treatment; `msm=`; `SDR`, `IPSI` or another estimator; another regimen beside it | refused (X11 (b2)). No source for these compositions was read, and no construction of them is checked |
| `repeats` above 1 | refused (X11 (b2)). The median over draws estimates no defined parameter. Use `repeats=1` |
| `n_folds=1` | refused (X11 (b2)). Theorem 5 of the source covers the in-sample rule sequence, which is not built |
| `weights=`, `id=`, a Markov order | refused (X11 (b2)). No construction is checked on the longitudinal path |
| the one-step targeting option | refused (X11 (b2)). Appendix B states the logistic fluctuation |
| a `pseudo_learner` (the regressions below the last node) that selects by an internal cross-validated risk: a `SuperLearner`, a class whose name ends in `CV`, or a learner with a `cv` setting, alone or inside any wrapper; with `pseudo_learner=None`, an `outcome_learner` of that kind, or the default library | refused (X11 (b2)). Its internal risk would read a later rule trained on its own validation rows. Luedtke and van der Laan (2016) nest the rule inside each inner fold, which is not built. Pass one learner |
| `n_bootstrap=`, `refit()`, the truncation curve and the refit surfaces, a subset refutation | refused (F27). Each refit relearns the rules, so it targets other rule sequences |
| `DynamicRegimen(..., rule_kind="estimated")` | refused. The message names `LearnedRegimen` |

A learned regimen is fitted alone, so no simultaneous band is formed. The
[two-decision rules tutorial](../examples/two-decision-rules.ipynb) fits it on the law of the
registered study and reads the rule record.

`tests/unit/test_longitudinal_learned_regimen.py` checks the construction. With stubs that
return the rule pair $(1\{W_1 > 0.2\}, 1\{L_2 > -0.1\})$, the estimate and curve equal those of the known
`DynamicRegimen` fit bit for bit. With a different known pair in each fold, a longhand of the two
pooled fluctuations gives the targeted values, the estimate and the curve to $10^{-8}$. Each
fold's stored pair equals a longhand scikit-learn Q-learning refit on its training rows. A
perturbed validation outcome moves no rule of its fold and more than 2% of the other folds'
rules, and a node-2 rule fitted on every row of its stratum moves more than 2% of that fold's
rules. A binding node bound narrows both nodes' blips to its width, and equal predictions under
both arms assign arm 0 at both nodes.

Each pooled score is below $10^{-8}$ at each row's own rule and above $10^{-3}$ at fold 0's rule.
The node-1 rule under treat-all at node 2 differs from the learned one on more than 15% of the
rows in each fold. The curve variance matches the pooled-centred identity. At the test's seed the
observed values are 0.21 and 0.15 for the moved folds, 0.10 for the mutation, 0.28 to 0.49 for
the treat-all share, and a 0.4% gap to the fold-centred variance.

`tests/unit/test_longitudinal_learned_regimen_k.py` checks the construction on censored panels
whose node-3 effect reads both earlier arms. At three and four nodes each fold's stored sequence
and every branch blip equal a scikit-learn-only longhand Q-learning
(`tests/studies/_learned_regimen_k.py`) on its training rows, and at two nodes the rules equal
the two-node code they replace, array for array. The remaining checks run at three nodes.
Stubbed known rules give the known `DynamicRegimen` estimate and curve bit for bit, and fold-specific rules
give a longhand of the three pooled fluctuations to $10^{-8}$. Each node's pooled score is solved at each row's own rule and not at
another fold's, the node-3 rule changes when either earlier arm changes, and each earlier rule
changes when a later rule is replaced. Mutations of the prefix index, the node-$K$ strata, the
carried value, the record's at-risk rows and the targeting horizon each fail a check.

## Which estimates a support row covers

For an unclustered difference of two bounded means, the
[interval rule](inference.md#small-sample-scale) uses the difference's own curve
when the regimens share rows or their estimated means have correlation above 0.3.
If no row distinguishes them, the fit keeps MOVER and marks the difference
`experimental`. A second [check for hidden variance](inference.md#the-flag-for-several-treatment-decisions)
can change the interval and label at one visit while leaving earlier visits alone.
A median over repeated splits can carry that flag without any increase in variance.

A support row matches a fit by its configuration: engine, splitting, treatment levels, nodes and
options. The row also states the targets that its gated cells scored, and the label of each estimate
is read against them, on a curve and on an outcome measured once. A target is a statistic (a level,
a difference, a risk ratio, an odds ratio or a survival ratio), the regimens it reads, the position of the cause, the visit, and the interval
kinds measured for it. An estimate whose row declares targets and that no target covers reads
`experimental`, keeps its number, standard error and interval, and names the measured targets in
its reason. A level and a difference are separate targets because their influence curves differ: a
remainder common to two regimens cancels in the difference and stays in each level.

| part of the target | how an estimate matches it |
| --- | --- |
| regimen | by what the plan assigns at each node up to the visit, in the fitted level codes, never by its label. A constant rule or a one-point policy is its static arm. A held node adds nothing. A tilt, on the odds or on the risk ratio, matches at its factors only, so a factor between two measured ones does not match |
| rules, known policies and modified treatment policies | as a class: a row whose study scored one rule covers another rule of the same kind on the same fit. The row's `limits` name the plan that was studied |
| learned rules, tuned caps and fitted policies | as a class too. The policy at a population tuner and the average over the folds are separate targets. A cap tuned by a quantile regression matches only where a cell fitted that tuner |
| doses of a continuous treatment | one fixed dose at every node, or a dose rule, as a class. For structural nested mean models, the exact sequence of doses must match, including any changes by node |
| rules of the parametric g-formula | always as a rule, since the fit applies them to simulated histories |
| cause | by its position in the data's cause order |
| visit | the scored visits and every visit between two scored ones, for the same statistic, regimens and cause |
| difference or ratio | in either direction. A reversal negates a difference, or a log ratio, together with its curve, and reflects the interval |
| interval | the kind the cell measured: Wald, percentile, BCa, or the Wald interval of `variance="policy_weighted"`. A `point` reading matches any kind, so a withheld interval can leave a `supported` point estimate |
| ratio | at the visit and regimens where a ratio cell measured it, whatever the labels of its two levels |
| simultaneous band | a band needs the row's `band` kind and every member supported, or the exact set of targets that a passing band cell scored, on `G23.cross_fitted`, `G46.tmle.binary_k5` and `G46.tmle.categorical_k5` |
| width of the in-sample regressions | the 31-column exception is specific to the visit-3 three-arm difference between arms 2 and 0 in either direction. A regression past the limit needs a [studied design](inference.md#width-of-a-longitudinal-regression) of the row for the same kind of interval |
| `contrast(function, names)` | never supported on a row that states its targets, since the label cannot read a user's function. For a difference of two plans, name one as `reference=` in the fit |

The bracketing of visits is an interpolation: a cell that passes at two visits bounds no remainder
between them, and the rows assume that the bias and the variance ratio change smoothly along the
grid.

| what the study scored | rows |
| --- | --- |
| each regimen's level and each difference from the reference, at every visit of the study | `G11`, `G12`, `G13`, `G14.survival`, `G17.survival`, `G18`, `G24.survival.in_sample`, `G27`, `G30.survival`, `G31.survival`, `G32.survival`, `G34.survival`, `G37.in_sample`, `G37.cross_fitted`, `G38.in_sample`, `G38.cross_fitted`, `G44.law_s`, `G48`, `G49`, `G61.levels`, `G61.density`, `G61.classifier`, `G61.vector`, `G62.three_node`, `G62.four_node`, `G63.held.in_sample`, `G63.held.competing`, `G63.held.mtp`, `G63.multinode.in_sample` |
| the same, at a subset of the visits | `G14.competing`, `G30.competing`, `G37.bounded`, `G38.continuous`, `G45`, `G51`, `G68` |
| some levels or differences only | `G14.three_arm`, `G14.continuous_time`, `G15`, `G16`, `G17.three_arm`, `G24.survival.cross_fitted`, `G24.competing`, `G29.g3`, `G31.competing`, `G31.three_arm`, `G31.weighted`, `G31.weighted_per_horizon`, `G31.clustered`, `G31.clustered_per_horizon`, `G31.isotonic`, `G32.survival_per_horizon`, `G32.competing`, `G34.competing`, `G50`, `G55.scaled_var.survival`, `G55.sample_size.survival`, `G61.cross_fitted`, `G63.held.cross_fitted`, `G63.multinode.cross_fitted`, `G65` |
| ratios and restricted means for Wald intervals, and always 1 at visits 2 to 4 for percentile intervals | `G11.nodes4` |
| restricted means only | `G12.nodes4` |

These rows hold an outcome measured once, after one or more decisions. Every target is at the last
node.

| what the study scored | rows |
| --- | --- |
| each regimen's level and each difference from the reference | `G02`, `G03`, `G04`, `G05.cross_fitted`, `G06`, `G07`, `G08.in_sample`, `G10.continuous_cross_fitted`, `G10.categorical`, `G10.rr_tilt`, `G10.continuous_atoms`, `G21`, `G23`, `G24.mtp.in_sample_atoms`, `G24.policy.in_sample`, `G34.in_sample`, `G34.cross_fitted`, `G35.density`, `G36.classifier`, `G39.ltmle.tau3`, `G39.sdr.tau3`, `G43`, `G44.law_c`, `G44.law_i`, `G57`, `G67.linearized_in_sample_brr` |
| the same, and the risk ratio of always against never | `G44.law_d` |
| the same, with the odds ratio too, and percentile intervals for always and for always against never | `G01` |
| each level and each difference, and those of the policy again with `variance="policy_weighted"` | `G10.continuous`, `G24.mtp.in_sample`, `G39.ltmle.tau2`, `G39.sdr.tau2`, `G39.ltmle.tau5`, `G39.sdr.tau5` |
| some levels and some differences | `G08.cross_fitted`, `G28`, `G29.g1`, `G29.g2_g5`, `G29.g4`, `G33.cross_fitted`, `RZ04`, `RZ05` |
| selected static means and differences from the all-zero plan | `G42.two_nodes`, `G42.repeated`, `G42.categorical`, `G42.dose`, `G42.weighted`, `G42.clustered` |
| the mean under the all-zero plan and two differences from it | `G42.three_nodes` |
| one difference only | `G14.end_of_study`, `G24.mtp.cross_fitted`, `G24.policy.cross_fitted`, `G25`, `G26`, `G33.in_sample`, `G33.two_nodes`, `G34.weighted`, `G35.classifier`, `G36.density`, `G55.scaled_var.end_of_study`, `G55.sample_size.end_of_study`, `G64`, `G67.linearized_in_sample_jkn`, `G67.refit_in_sample_brr`, `G67.refit_in_sample_jkn` |
| levels only, of the tilt, the policy or the tuned policy | `G33.known`, `G34.clustered`, `G39.ltmle.tau3_cross_fitted`, `G39.sdr.tau3_cross_fitted`, `G39.ltmle.tau3_cross_fitted_censored`, `G39.sdr.tau3_cross_fitted_censored`, `G39.ltmle.tau3_revenue`, `G40`, `G41` |
| the level of always, as a point only | `G05.in_sample`, `G56` |
| levels and differences, each with a Wald interval, a BCa interval or both | `G46.tmle.binary_k3`, `G46.tmle.binary_k4`, `G46.tmle.binary_k5`, `G46.tmle.categorical_k3`, `G46.tmle.categorical_k4`, `G46.tmle.categorical_k5`, `G46.tmle.categorical_k5_crossfit`, `G46.sdr.sdr_binary_k3`, `G46.sdr.sdr_binary_k4`, `G46.sdr.sdr_binary_k5`, `G46.sdr.sdr_categorical_k3`, `G46.sdr.sdr_categorical_k4`, `G46.sdr.sdr_categorical_k5`, `G46.sdr.sdr_categorical_k5_crossfit` |
| none | `G46.tmle.categorical_k5_learned`, `G46.sdr.sdr_categorical_k5_learned` |

The two rows with none cite a control cell whose bias is the point of the check, so no estimate on
them reads `supported`. `G05.in_sample` lists the point kind alone, because its other
[percentile cell](inference.md#bootstrap) failed. `RZ05` scored the level of never as a point. `ratio()` is `supported` only on
`G01`, `G44.law_d` and `G11.nodes4`, where a cell scored it. `G02`, `G55`, `RZ04` and `RZ05` list the
`derived` kind, but no study scored a ratio on them.

On the curve rows, two need an exception. On `G49` the difference of the arm that sets relapse to level 1 and
death to level 0 from arm 0 is exactly zero for death at visit 1, so no cell scored it. The study
also scored two of its three levels, so a risk under level 2, and a difference that reads it, are
experimental. `G11.nodes4` also calibrates the percentile
[restricted mean](#restricted-means-declared-on-the-estimand) of always 1.

A rule that assigns one level to everyone at visit 1 was scored there as that static arm. So on
`G11`, `G12`, `G13`, `G24.survival.in_sample`, `G27`, `G38.in_sample`, `G38.cross_fitted`,
`G48.in_sample` and `G48.cross_fitted` a rule that reads the data at visit 1 is experimental at that
visit.

The declarations are in the family modules of `src/cleverly/_support_families/`.
`tests/unit/test_measured_target_inventory.py` reads the primary scenarios and every calibration
cell of each study's committed artifacts. It requires that the two agree in both directions, and that
a row states the shortfall of each red cell it rests on.
`tests/unit/test_measured_targets.py` refits the studies' own draws and pins which estimates read
`supported`. For [structural nested mean models](structural-dynamic-effects.md#support-label),
the label depends on the fit configuration alone for blip coefficients and `ey_reference`.
The same holds for working-model coefficients.

A row of a one-time treatment can declare targets too, by arm code and without a visit. The
[missing-treatment rows](point-treatment-tmle.md#which-estimates-a-study-scored) do.

## Functionals of a fitted result

The ratio of two plans that share followers at any visit uses a skew-widened $t$
on the log scale. This includes plans that part only after the first visit. The
[variance check and its limits](inference.md#small-sample-scale) apply to both risk
and survival ratios. An earlier shared level with no followers can escape the check.

Each method below reads the influence curves of the reported estimates. Each one is an exact
delta-method or linear-functional computation, so it needs no new theory. Each derived estimate
takes the inference status, the covariance rule and the cluster unit of its inputs.

| method | value | influence curve |
| --- | --- | --- |
| `ratio(a, b)` | $\psi_a / \psi_b$, interval on the log scale | $IC_a/\psi_a - IC_b/\psi_b$ |
| `ratio(a, b, kind="or")` | the ratio of the odds, interval on the log scale | $IC_a/(\psi_a(1-\psi_a)) - IC_b/(\psi_b(1-\psi_b))$ |
| `ratio(a, b, view="survival")` | the ratio of $1 - \psi_a$ and $1 - \psi_b$ | the same curves after $\psi \mapsto 1 - \psi$ and $IC \mapsto -IC$ |
| `rmst(d, tau)` | $\tau - \sum_{t=1}^{\tau-1} F_d(t)$ | $-\sum_{t=1}^{\tau-1} IC_{F_d(t)}$ |
| `rmtl(d, tau, cause)` | $\sum_{t=1}^{\tau-1} F_{d,j}(t)$ | $\sum_{t=1}^{\tau-1} IC_{F_{d,j}(t)}$ |

The ratio curves are those of `lmtp_contrast(type = "rr")` and `type = "or"` in `lmtp` 1.5.4
(`R/contrasts.R`, lines 19 to 57). A ratio of two `ey_regimen`, `risk_regimen` or `cif_regimen`
levels at one cause and horizon takes the name `rr_regimen[a vs b @ t=h]`. The survival view
takes `survival_rr_regimen[...]`. The view is refused on an end-of-study fit, and on a fit that
declares two or more causes, for the reason `curve()` gives. An odds ratio of end-of-study means
needs a binary outcome. `concrete` reports a relative risk of cumulative incidence with a
linear-scale interval and no arm covariance. This package uses the joint curve and the log scale,
as `lmtp` does.

Let $T$ be the node of the first event, with $T = K + 1$ for a unit that is event-free through
node $K$. Then $\mathrm{RMST}_d(\tau) = E[\min(T^d, \tau)]$ for $2 \le \tau \le K + 1$. The
restricted mean time lost to cause $j$ is $E[(\tau - \min(T^d, \tau))\,\mathbb 1\{J = j\}]$.
Royston and Parmar (2013) define the RMST. Andersen, Hansen and Klein (2004) define the time lost
to one cause.

The unit is the node index. For nodes $\Delta$ apart, the RMST in calendar time is
$\Delta \times \mathrm{RMST}$.

On a fit with a time grid, $\tau$ is a grid time $g_m$ with $2 \le m \le K$, and

$$
\mathrm{RMST}_d(g_m) = \sum_{k \le m} (g_k - g_{k-1})\,S_d(g_{k-1})
  = g_m - \sum_{k=2}^{m} (g_k - g_{k-1})\,F_d(g_{k-1}),
$$

with the curve $-\sum_{k=2}^{m} (g_k - g_{k-1})\,IC_{F_d(g_{k-1})}$. `rmtl` takes the same
spacings with a plus sign. This is $E[\min(\tilde T^d, g_m)]$, with $\tilde T$ the grid ceiling of
the event time. It equals $\int_0^{g_m} S_d(u)\,du$ only when the events sit on the grid, and for a
continuous event time it is larger. The name carries the node index $m$. On the unit grid
$g_k = k$ the time $\tau = K + 1$ is also accepted, and `rmst` equals the wide fit's
`rmst` (`test_on_the_unit_grid_rmst_is_the_wide_rmst`). On a competing-risk fit, $F_d$ is the sum of the cause-specific
incidences, so `rmst` needs every declared cause. `rmst` refuses a fit that omits a horizon below
$\tau$, an end-of-study fit, and a working-model fit.

`tests/unit/test_contrast_conveniences.py` checks each row on the exact laws. A four-node law in
`tests/studies/survival_grid_law.py` states the RMST truth by enumeration over the event times. It
sums no risk curve.

### Restricted means declared on the estimand

`RegimeMean(..., restricted_horizons=(tau,))` and `RegimeContrast(..., restricted_horizons=(tau,))`
on a time-to-event design declare restricted means as targets. The study passes the field to
`LTMLE(restricted_horizons=...)`, `SDR(restricted_horizons=...)` or `SurvivalCTMLE`, adds every
grid time below each $\tau$ to the fitted horizons, and reports only the declared risks. The fit
stores $\mathrm{RMST}_d(\tau)$ and $\mathrm{RMTL}_{d,j}(\tau)$ for each regimen, and their
differences against the reference, under the node-indexed names of the table above, keyed by
`ParameterKey(measure="rmst" | "rmtl", horizon=m)`. `RegimeMean` keeps the levels and
`RegimeContrast` the differences. `rmst` and `rmtl` read the stored estimate for $\tau$, $\tau$
given as the grid time or as a float equal to it. On the exact-time route the field is the
engine's `restricted_horizons=`, which adds each $\mathrm{RMTL}_{a,j}(\tau)$ to the walk's targets
([continuous-time survival](continuous-time-survival.md#restricted-means-ratios-and-the-curve)).

On the binned route the restricted mean is read from the targeted risks, not targeted again. It is
a fixed linear combination $\psi = c + \sum_k \omega_k F_d(g_k)$ of the risks, so its efficient
influence curve is $\sum_k \omega_k D_k$, with $D_k$ the curve of $F_d(g_k)$. Each risk solves
$P_n D_k^* = 0$ at its targeted fit, so the plug-in solves $P_n \sum_k \omega_k D_k^* = 0$, and its
remainder is the same combination of the risks' second-order remainders. The plug-in is therefore
the TMLE of $\psi$ with the risks' conditions. `score_equations()` keeps one solver row per node
and adds none for a restricted mean, whose equation is that weighted sum of the listed ones. On
the default iterated-mean model the added grid times leave the declared risks unchanged. On
`survival_model="hazard", targeting="one_step"` they join the joint walk, which then moves the
declared risks slightly; the fit stays a TMLE of each reported risk and restricted mean.

The binned $\mathrm{RMST}_d(g_m)$ is the left Riemann sum of $S_d$ on the grid, so for a continuous
event time $0 \le \mathrm{RMST}^{\text{binned}} - \int_0^{g_m} S_d(u)\,du \le
\max_k (g_k - g_{k-1})\,\{1 - S_d(g_m)\}$, with $g_0 = 0$. The Wald interval of a stored binned
restricted mean level is symmetric. The exact-time interval is bounded on $(0, \tau)$.

A difference with one spacing $h=g_2-g_1$ and one risk per regimen is $h$ times a risk
difference. RMST subtracts the first risk from the second, and cause-specific RMTL subtracts
the second from the first. When the pair qualifies for an
[asymmetric interval](inference.md#small-sample-scale), the unscaled risks and their
difference determine the rule. The influence curve, standard error and limits scale by $h$,
and the variance by $h^2$, including the variance added for a [constant treatment
level](inference.md#a-difference-with-a-constant-treatment-level). Converting weeks to days
multiplies both limits by seven and leaves the test unchanged when the null is converted too.

Three study rows support computed and stored restricted means for one event type on the
iterated-mean `LTMLE` fit. Each requires a unit grid starting at 1 with restriction 5, and input
risks that lose no label for a reason of the fit itself, such as a truncated mechanism or an
unsolved score. An input risk that reads `experimental` only because no cell measured it does not
bar the restricted mean, which has its own cell. On the held design, 5 is the final visit. On the
four-decision design, 5 is one step past the last decision. Arm codes refer to the fitted binary
treatments, regardless of the plan names.

| Design and support row | Wald interval for RMST | Percentile interval for RMST |
| --- | --- | --- |
| Baseline treatment held over five visits, in sample (`G14.survival`) | Arm 1 minus arm 0 (`rmst_5`) | None |
| Four decisions, in sample (`G11.nodes4`) | Always 1 (`rmst_survival`) and always 1 minus always 0 (`rmst_contrast_survival`) | Always 1 (`boot_rmst_survival`) |
| Four decisions, cross-fitted (`G12.nodes4`) | Always 1 (`rmst_crossfit`) and always 1 minus always 0 (`rmst_contrast_crossfit`) | None |

The [held-treatment study](method-evidence/point-treatment-survival.md) measured a difference
only. Bias common to both arms cancels, so that result cannot establish coverage for either
level. The [four-decision study](method-evidence/full-refit-bootstrap-and-derived-contrasts.md)
also measured the always-1 level. Other binned requests, including switched plans, other
cut-offs and competing events, remain experimental or share the risks' withholding status.

Reversing the difference negates it. With one event type, $\mathrm{RMTL}_d = \tau -
\mathrm{RMST}_d$. Both transformations reflect the interval, exchanging its endpoints and
preserving coverage. The percentile interval also requires the `derived` kind, input intervals under the
same condition and a finite restricted mean on every one of the 200 requested refits at 95%
confidence ([the full-refit bootstrap](#the-full-refit-bootstrap)).

The study refuses, before any learner, a restricted mean on an end-of-study or repeated outcome
(`CapabilityError`, `different_estimand`), a $\tau$ that is not a grid time from the second on
(`DataError`), `method="drtmle"` (`inference_gap`: the drift correction regresses residuals on
scalar indices of the initial fits, Díaz 2019, Section 5, a pattern whose remainder has not been
audited for any new target), and the sequential g-computation, IPW and parametric g-formula
baselines (`api_redirection`; their engine results still compute `rmst` from the risks). A read
from a `RegimeContrast` result other than a declared difference raises `CapabilityError` (`api_redirection`), since that
result holds no risk curve of a single regimen.
[Restricted means on the study route](scope-and-refusals.md#restricted-means-on-the-study-route)
lists every case.

### The full-refit bootstrap

`LTMLE(n_bootstrap=B)` refits the whole estimator on `B` resamples.

| question | contract |
| --- | --- |
| the unit | one row of the wide table: the whole trajectory of a unit, with its censoring and event nodes. A censored row and an event row resample as whole rows |
| a cluster | `bootstrap_resampling="auto"` resamples whole clusters when `id=` is declared. Each drawn occurrence gets its own cluster code. `"cluster"` without `id=` is refused before any learner |
| weights | the weights resample with their rows and are renormalized to mean one. They are not derived again |
| what a replicate refits | everything: the outer split, the treatment and censoring mechanisms, every backward regression and fluctuation for every regimen, cause and horizon, and the working-model projection. The replicate uses the same regimens, reference, horizons, bounds and learner specifications, with `simultaneous=False` |
| the outer split | a replicate draws its split from the fit's own `random_state`, as the point-treatment bootstrap does. Two copies of one unit can fall in different folds |
| what a replicate returns | the point estimate and the influence-curve standard error of every reported parameter. A refit that returns no standard error raises `TypeError` |
| the fast path | an unclustered, unweighted, in-sample `LTMLE` or `SDR` fit of one end-of-study horizon uses `FrequencyReplicate` when every treatment and censoring factor is declared, every treatment node is categorical, the fit has no `ratio_trim` and the relative stopping rule, and the outcome and pseudo-outcome learners declare `frequency_exact`. The replicate carries the fit's `step_bound`, `step_search` and `iterate`. Before the draws, the replicate of the identity resample must return every estimate of the fit, or the bootstrap refits instead. `planned_fits()` prices that check as one more replicate, and it prices the fast path, so after such a fallback the refits are not in its count. The replicate fits the distinct rows with the resample counts as weights. With fewer than ten distinct rows it keeps the full panel and counts each original row separately. It reads the row index that `run_bootstrap` draws for the same seed. `tests/unit/test_bootstrap_fast_path.py` checks each draw and standard error against the materialized refit to $10^{-10}$. Any other fit refits the materialized resample |
| the interval | `bootstrap_interval="percentile"` (default) takes `np.quantile` of the finite values for each estimate. `"bca"` reads bias-corrected and accelerated limits as order statistics, with the acceleration from each estimate's own influence curve. With `id=` the bootstrap resamples clusters, so the acceleration reads the cluster sums of the curve. A derived estimate reads its own curve on the scale of its draws, with a ratio's log and a decreasing `transform=` undone. A draw equal to the estimate counts for half in $z_0$. `"bca"` without `n_bootstrap` raises `ValueError` |
| the band | with `simultaneous=True` and two or more estimates that supply inference, `result.bootstrap_band` holds the studentized sup-t band. Its critical value is the $\lceil (1-\alpha)(B+1) \rceil$-th order statistic of $\max_j \lvert\psi^*_{bj}-\hat\psi_j\rvert / SE^*_{bj}$. The multiplier band in `result.simultaneous` does not change. A `CausalStudy` result recomputes the band over the rows it reports, as [reporting a subset of a family](inference.md#reporting-a-subset-of-a-family) states, so a `RegimeContrast` fit's band holds its contrasts and none of the levels the engine built |
| a failed replicate | the fit warns and drops it without replacement, or raises if all fail. `n_failed_refits` counts these failures. A derived summary also counts missing inputs and undefined transformations in `n_failed` ([inference status](inference.md#inference-status)). A resample that leaves a regimen with no followers fails |
| status | a replicate carries no status. The fit's status names the bootstrap columns. Below the estimate's interval floor ([floors of `LTMLE` estimates](inference.md#floors-of-ltmle-estimates); 40 for an `LTMLE` estimate no study measured, and 20 for a fit outside the floor families) the bootstrap is a diagnostic whatever the status, and so it is under a status that withholds the interval: the summary's bootstrap table reads `bootstrap SD (diagnostic)` and `percentile range (diagnostic)`, or `BCa range (diagnostic)`, with a `bootstrap_diagnostic` note. An estimate with a Student $t$ reference, from its floor to 39 clusters, prints `bootstrap SE` and a percentile CI |
| replay | `truncation_curve()` does not rerun the bootstrap. Its check at the fitted bound compares the estimates without their bootstrap summaries |
| random draws | `run_bootstrap` spawns the stream from `random_state`. The stream draws nothing the fit uses, so every analytic field of the fit is unchanged. `tests/unit/test_ltmle_bootstrap.py` pins a committed `canonical-ltmle` row at `n_bootstrap=0` and at `n_bootstrap=2` |
| parallel layers | the replicates run in parallel over `n_jobs`, and each replicate fit runs with one worker |
| licensing scope | The two-sided percentile interval needs a `bootstrap` row and [95% confidence with exactly 200 requested refits](inference.md#bootstrap), zero failures and 200 finite values per estimate. A fit can qualify when it has an end-of-study or single-cause survival outcome, is fitted in sample, uses static regimens, one treatment decision per node, a binary outcome, no weights and no working model. Any other fit, such as a held baseline treatment, matches no such row. The rows `G01` and `G11.nodes4` list it, each for the [estimates its cells scored](inference.md#bootstrap), and the [full-refit bootstrap study](method-evidence/full-refit-bootstrap-and-derived-contrasts.md) measured them. A cross-fitted fit, a clustered fit and a clustered cross-fitted fit have no such row, so their percentile interval carries the label `experimental`. Owner `X20-bootstrap` holds the red cells. The study measures correctly specified cell-mean nuisances on finite binary laws, at $n = 1000$, and at 1,500 rows in 60 clusters for the cluster bootstrap. No result covers a data-adaptive nuisance. Cai and van der Laan (2020) is the warning for that case |
| BCa and band scope | A BCa interval needs the `bootstrap_bca` kind, and the bootstrap band needs the `bootstrap_band` kind. The rows `G46` list `bootstrap_bca` for ten single-fold rows: `G46.tmle.binary_k3`, `binary_k4`, `binary_k5`, `categorical_k3`, `categorical_k4` and `categorical_k5`, and `G46.sdr.sdr_binary_k3`, `sdr_binary_k4`, `sdr_binary_k5` and `sdr_categorical_k5`. Six of them, the rows of three and four decisions, license BCa for plans without a known stochastic node only. The study gates no BCa row of a stochastic plan there. `G46.sdr.sdr_categorical_k3` and `sdr_categorical_k4` are Wald-only, and the learned-mechanism rows list `point` only. The rows list `bootstrap_band` for the three-level `LTMLE` row `G46.tmle.categorical_k5`, and `band` for `G46.tmle.binary_k5`. The three long-horizon studies measured these kinds. Each study gates a BCa interval only where its Wald interval does not gate, that is where $n$ is below twice the exact-law tail size $n_\kappa$. Where the Wald row gates, the BCa row reports. A row checks the plan family, and [the quantity with its interval kind](#which-estimates-a-support-row-covers). It does not check $n$ or the learners. A fit at another $n$ reads as the row, and the first note of the row states the sizes at which the study gates each interval. A cross-fitted fit, an MSM fit and the `SDR` bootstrap band carry the label `experimental`. A fit outside every `G46` row carries it too, such as a clustered fit. R `ltmle` 1.3-0 and R `lmtp` 1.5.5 match the long-horizon point estimates and standard errors on the cells their exact gates cover, so the comparators check the fit and not these interval kinds: neither fits a bootstrap. `SparseInfluenceWarning` fires on an unclustered Wald fit when the relative standard deviation of the variance estimate exceeds 0.125. A fit with a percentile bootstrap warns too, because its first interval is the Wald one, and a fit with `bootstrap_interval="bca"` does not. A `CausalStudy` fit reads every row the engine builds, including the levels and contrasts its identified quantity drops, so its trigger is the engine's; the text names a flagged row the result drops as unreported, with each reported bounded contrast whose interval reads it through its `components`, and names no reader for a contrast without components. A reported restricted mean usually sums risks without recording components, so a flagged input is named with no reader. An eligible difference with one spacing and one risk per regimen records both risks and can be named as their reader. `result.diagnostics.influence()` is a direct call and is not part of `run_all()`. With `id=` it reports the cluster-level measures. The study set that threshold after it read the pilots |
| derived estimates | `ratio`, `rmst`, `rmtl` and `contrast` apply the same function to each replicate's estimates, and attach the percentile interval of those values. Every input interval must qualify, apart from the [target check](#which-estimates-a-support-row-covers), which the derived estimate meets with its own cell. For [restricted means](#restricted-means-declared-on-the-estimand), only the always-1 level at restriction 5 on the `G11.nodes4` unit grid has percentile calibration, including its one-event time-lost reflection |

## Covariate balance over time

`covariate_balance(result)` on a longitudinal, discrete-time survival or IPSI fit returns a
`BalanceOverTime`: the time-varying diagnostics of Jackson (2016, Table 1) computed from the fit's
own first-repeat treatment and censoring probabilities. It is descriptive and carries no interval.
For a diagnostic, an exposure node $t$, a covariate node $t_c$, a history stratum $h$ and a
covariate $C$, each row is

$$
Q_{h} = M_{a'} - M_{a''}, \qquad
M_a = \frac{\sum_i w_i\,\mathbb 1\{A_{it} = a, H_i = h\}\,C_i}{\sum_i w_i\,\mathbb 1\{A_{it} = a, H_i = h\}},
$$

with $w_i = b_i$ (the observation weight) in the unweighted column and $w_i = b_i W_i$ in the
weighted one. $a''$ is the reference arm and each other arm is an $a'$. The standardized column
divides both differences by $s_h = \sqrt{(v_{a',h} + v_{a'',h})/2}$, the unweighted variances in the
stratum (Table 1, footnote a); a stratum with $s_h = 0$ or one row in an arm has no standardized
value.

| diagnostic | Jackson | compares | within | rows | $W_i$ |
| --- | --- | --- | --- | --- | --- |
| `"confounding"` | Diagnostics 1 and 3 | $W, L_1, \dots, L_t$ across $A_t$ | $\bar A_{t-1}$ | at risk before $A_t$: uncensored, and event-free on a survival fit, through $t-1$ | $1 / \mathrm{bound}(\prod_{s \le t} g_s \prod_{s < t} c_s)$ |
| `"feedback"` | Diagnostic 2a | $L_t$ across an earlier $A_s$, $s < t$ | $\bar A_{s-1}$ | at risk before node $t$ | $1 / (g_s\, \mathrm{bound}(\prod_{u < t} c_u))$ |
| `"censoring"` | censoring as an exposure | $W, L_1, \dots, L_t$ across staying after $t$ and leaving at $t$ | $\bar A_t$ | at risk before $C_t$ | the confounding weight through $g_t$, times one over the probability of the unit's own censoring outcome at $t$ |

$g_s$ is the fitted probability of the observed arm at node $s$ given the observed history, and
$c_s$ the fitted probability of staying observed after $s$; `bound` clips the product into
`g_bounds`, as the fit bounds its cumulative prefix. The unit's own factor at the exposure
($g_s$ in the feedback row, the censoring outcome in the censoring row) multiplies in after the
bound, unclipped, apart from a floor of $10^{-9}$ that keeps a fitted probability of zero finite. Jackson's Diagnostic 3 reweights treatment
alone among the uncensored. The retention factors before $A_t$ move the reference population to
the one without censoring, the population of the fit's estimand, and leave the expected difference
at zero: once $1/g_t$ makes $A_t$ independent of the past, a factor fixed before $A_t$ multiplies
both arms' cell means alike. After $A_s$ in the feedback diagnostic, the retention factors select
on $A_s$ and do move the expectation.

Jackson weights with stabilized weights. Their numerators depend on the treatment history alone,
which is fixed inside a cell $(H = h, A_t = a)$, so the cell means are the same with the
unstabilized inverse probabilities the report uses. The stabilized weights enter only the
person-time $N_h$, the stratum's summed weight, with the empirical frequency of each observed
treatment among the units at risk as numerator. `average(over=...)` gives the $N$-weighted signed
averages of Table 2 over the history, over history and time, or over everything; the unweighted
and weighted columns average with their own $N$, and a stratum with no standardized value leaves
the standardized average. Strata with only one arm present are counted in `dropped`, as Section 7
of the paper allows.

A fit that eliminates competing causes uses the composite retention ($c_s$ times the competing
factor) in every prefix and the composite risk set. Each removal is its own exposure: the
`"censoring"` row at $t$ reads the censoring node alone with its own factor, and a row whose
exposure reads `eliminated causes at t` reads the competing event with its factor, among the units
that passed the censoring node, with the censoring factor of $t$ in the prefix.

A survival fit omits `"feedback"`: its later covariates exist only on units free of the event, so
a difference across an earlier treatment mixes the treatment's effect on the covariate with its
effect on survival. A held baseline treatment is an exposure at its first node only. A continuous
or mixed treatment node raises `DataError`. The strata are every observed treatment history, as in
the paper, not only the histories a regimen follows, because balance is a property of the
treatment and censoring models; the regimen does not enter. A collaborative fit's summary notes that
its treatment model is the selection, so covariates the selection left out are not expected to
balance.

`tests/unit/test_balance_over_time.py` computes a ten-unit report by hand, and checks each
diagnostic at large $n$ on laws where the true probabilities give zero imbalance and a wrong factor
gives a nonzero one: the cumulative treatment factors, the feedback retention, the censoring
outcome's own factor, and the pairing of the eliminated-cause factors. A factor fixed before the
exposure cannot move the expected difference, so only the hand computation pins the retention
prefix. A control at `g_bounds=(0.05, 1)` checks that the bound leaves each unit's own factor out.

## Variations

| option | what it does |
| --- | --- |
| `regimens=` | static plans, fixed rowwise dynamic rules, categorical arms, or [known stochastic policies](#known-stochastic-policies). A plan is a sequence of arms, or one arm meaning that arm at every node. A plan with a callable node must be a `DynamicRegimen` declared `rule_kind="known"`. `LTMLE.fit` refuses an undeclared or `"estimated"` rule, and a callable written inline in a mapping, before any learner. Sample-adaptive thresholds and learned rules need additional inference and are outside this contract, except `LearnedRegimen`, the binary rules at two or more nodes of [learned regimens](#learned-regimens). The [scope page](scope-and-refusals.md#wrong-by-construction) gives the threshold witness |
| `reference=` | which regimen the contrasts are taken against. It is part of the estimand rather than a display setting |
| `horizons=` | which time points a survival fit reports cumulative risk at. `None` reports the whole curve. Name the horizons you will report: the cost is $T(T+1)/2$ regressions per regimen rather than $T$ |
| `survival_model=` | `"iterated_mean"` (default) runs one backward recursion per horizon. `"hazard"` fits and targets the cause-specific hazards, as [hazard-based survival targeting](#hazard-based-survival-targeting) states. The outcome learner is then the hazard learner |
| `targeting=`, `step_size=` | the hazard targeting algorithm: `"iterative"` (default) per horizon, or `"one_step"` over the whole curve. `step_size` is the first step of the one-step walk. `"one_step"` requires `survival_model="hazard"` |
| `isotonic=` | projects each curve's levels and band limits onto a non-decreasing curve, as [the isotonic projection](#the-isotonic-projection) states |
| `msm=` | a working model over the regimen and horizon cells, in sample or cross-fitted. See [MSM projections](msm-projections.md) |
| four learner slots | `outcome_learner`, `pseudo_learner`, `treatment_learner`, `censoring_learner`. The pseudo learner fits the intermediate regressions. Under `LTMLE` their outcome is a bounded prediction. Under [`SDR`](#the-sequentially-doubly-robust-estimator) it is a transform that can leave $[0, 1]$, so the pseudo learner must fit a real-valued target |
| `n_folds=`, `learner_folds=` | one outer split serves every node and regimen. At $n = 500$ a split of two folds covered less often than one of ten, and five folds did not, so one split of two to four folds is refused ([one split of two folds](cv-tmle.md#one-split-of-two-folds)). The split is unstratified: `random_partition` draws it from the row count and the seed, and it balances no treatment node. Each fold fits the mechanism and an untargeted backward regression sequence on its training rows. One pooled fluctuation per node then targets the out-of-fold predictions, as [cross-fitting the recursion](#cross-fitting-the-recursion) states. The mechanism keeps the out-of-fold probabilities only, so its memory does not grow with $K$ |
| `g_bounds=`, `q_bounds=`, `alpha=` | cumulative truncation, outcome scaling, and the [outcome floor](#the-outcome-floor-over-time). Above one fold, a continuous outcome must declare `q_bounds` |
| `alpha_sig=`, `simultaneous=`, `n_multiplier=`, `multiplier_kind=`, `band_scale=`, `band_reference=` | interval level, and the simultaneous bands across the reported regimens. [Simultaneous bands](inference.md#simultaneous-bands) states each band option and the rows that license it |
| `n_bootstrap=`, `bootstrap_resampling=` | the full-refit bootstrap. [The bootstrap contract](#the-full-refit-bootstrap) states what each replicate resamples and refits |
| `cluster_variance=` | `"jackknife"` replaces the cluster influence-curve variance with the delete-one-cluster jackknife on a clustered fit with parametric nuisances, keeping the $t_{J-2}$ reference, under the `experimental` label. [Cluster jackknife](inference.md#cluster-jackknife) states its conditions and refusals. `SDR` and `IPSI` take no such argument |
| `ratio_trim=` | trims the per-node density ratios at a declared quantile, as `lmtp` does. A fit whose trim moves a ratio reports no interval. [Ratio trimming](#ratio-trimming) states the rule |
| `hazard_pooling=` | `"pooled"` fits one censoring model over every at-risk unit and node, with the grid time as a column. Under `survival_model="hazard"` it also fits each cause's hazard once over every node. [Pooled censoring](#pooled-censoring) states the rows |
| `LongitudinalTreatment(markov_order=k)` | restricts every nuisance design to `W` and a window of the last nodes. The estimand does not change. [Markov order](#markov-order) states the windows |

### Ratio trimming

`LTMLE(ratio_trim=q)` and `SDR(ratio_trim=q)` apply the trimming rule of `lmtp` 1.5.4,
`lmtp_control(.trim=q)`. The fit builds one matrix of per-node ratios for each regimen. It trims
that matrix at one quantile and then multiplies the trimmed ratios. `Targeting(ratio_trim=q)`
reaches the same option through a `CausalStudy`. `IPSI` refuses the option with
`CapabilityError`, because an IPSI tilt node has no per-node density ratio in its weight.

| step | rule | `lmtp` source |
| --- | --- | --- |
| entry | $r_t(i) = \pi_t(A_t \mid H_t)\,1\{C_t = 1\} / \{g_t(A_t \mid H_t)\,c_t\}$ at the observed arm and history, from the unbounded mechanism | `density_ratios.R:55-61` |
| zero pattern | an entry is zero when the unit is not at risk at node $t$, is censored at $t$, or has zero intervention density at $t$. Node $t$ alone decides it. A unit that leaves a static plan at node 1 and takes the plan's arm at node 2 has a positive entry at node 2 | `density_ratios.R:55-61` (`followed`) |
| threshold | $Q_q$, the type-7 quantile of all $n \times T$ entries, zeros included. Rows of observation weight 0 are left out of the quantile and of the shares below. A cross-fitted fit trims the pooled out-of-fold matrix once | `utils.R:41-42`, `density_ratios.R:21` |
| trimmed ratio | $\tilde R_t = \prod_{s \le t} \min(r_s, Q_q)$ | `eif.R:8-15` |
| composition with `g_bounds` | the clever covariate is $\mathrm{num}_t / \mathrm{bound}(\mathrm{num}_t / \tilde R_t)$, with $\mathrm{num}_t$ the running product of $\pi_s$. On a row whose ratios the trim never moved, this is the untrimmed clever covariate for every bound pair. On a trimmed row of a plan with a policy node, only the lower limit applies: the policy density sits in the numerator there, so the implied mechanism exceeds one, and an upper limit would restore the untrimmed weight | not in `lmtp`, which has no bound |
| SDR weight | $W_{t,s}$ is the product of $\min(r_k, Q_q)$ for $k = t..s$, through the same bound composition, with the same lower-limit-only rule on a trimmed row of a policy plan. Every cross-fitted fold trims its own mechanism's ratios at the pooled $Q_q$ | `eif.R` (`compute_weights`) |

The trim changes the fitted estimator, not the estimand. A trim that binds keeps a fixed share of
the ratios at every sample size. The remainder therefore keeps a term of the size of the
outcome-regression error. No source read here gives an interval for the trimmed fit.

A fit whose trim moves a positive ratio of any regimen takes the `"trimmed_ratio_plugin"` status.
It reports the point estimate and the plug-in diagnostic, which is the standard error `lmtp`
reports. [F30](../roadmap.md#f30-inference-after-quantile-ratio-trimming) owns the interval.

| record | where |
| --- | --- |
| the threshold $Q_q$ | `RegimenFit.trim_threshold` |
| the share of positive entries the trim moved | `RegimenFit.trimmed_share` |
| the entries, the trimmed product and the trimmed cells | `RegimenFit.ratio_trim` |
| the share of each node's scored rows whose node ratio the trim moved | the `share_trimmed` column of `res.diagnostics.support().to_frame()`, present on a trimmed fit |

A quantile outside $(0, 1)$ raises `ValueError`. A quantile at which $Q_q = 0$ would set every
ratio to zero, so the fit raises `DataError` and names the share of zero entries. A
point-treatment fit refuses `ratio_trim=` and names `g_bounds=`.
A `Separable(...)` regimen refuses `ratio_trim=` with `CapabilityError`
(`SEPARABLE_RATIO_TRIM_REFUSAL`): its weight reads two treatment arms and a ratio of hazard
factors, so it has no single matrix of per-node density ratios to set the threshold.

`tests/unit/test_longitudinal_ratio_trim.py` holds the evidence. It checks every entry, the
threshold, the trimmed product and every clever covariate against a hand construction on the
two-node SMART law with declared mechanisms. Mutation controls that trim the cumulative ratio,
drop the zeros from the quantile, trim per fold, drop the censoring factor, or zero an entry by
"followed through $t$" each fail it. With every factor known the untrimmed fit returns the
truth, and the trimmed fit moves away from it. The same file checks every SDR partial weight against
$\prod_{k=t}^{s} \min(r_k, Q_q)$, in sample and in each of three folds. A weight that ignores
the trim, and a threshold from one fold's rows, each fail that check.

`tests/unit/test_mtp_route_operations.py` fits `LTMLE` and `SDR` on a continuous-node panel on
both routes and checks that a binding trim moves the estimate. A mutation that restores the upper
limit on trimmed rows fails it, and a static plan is unchanged under that mutation.

On a fit with a modified treatment policy regimen whose cumulative bound reaches no factor of the
mechanism, because the panel is uncensored and every node is continuous or mixed on the classifier
route, `longitudinal_truncation_curve()` sweeps `ratio_trim=` rather than the cumulative bound. On a
censored panel the bound reaches the censoring factor, so the curve sweeps the bound.

Each row of that sweep replays the retained draw at one
quantile at the fitted `g_bounds=`, and reports `ratio_trim`, `psi`, `trimmed_share` and the
inference status of that replay. A row whose trim binds reads `trimmed_ratio_plugin`. A row under
the sparse-history floor at its own trim reads `sparse_arm_plugin`. The row at
the fitted quantile must reproduce the fitted estimate. G-computation reads no treatment
mechanism and refuses the curve, and `IPSI` refuses it with its `ratio_trim=` refusal.

The SDR threshold reads every row, so a fold's transform depends on its held-out rows through
one number. A continuous node's bin edges read the held-out rows in the same way
(`cleverly.longitudinal.sdr`).

Targeting solves the trimmed score at every node, so in the limit the trimmed fit misses the
truth by $\sum_t P_0[(\tilde R_t - R_t)(Q^*_{t+1} - Q^*_t)]$, with $Q^*_{T+1} = Y$. The factor
$\tilde R_t - R_t$ does not vanish on the trimmed share, so the fit is consistent when every
outcome regression is, and double robustness is lost there. With a correct parametric outcome
regression the extra term is of order $n^{-1/2}$ and the plug-in curve omits it. With a
nonparametric outcome regression the term decays at that regression's rate, which is slower.

**Evidence.** The registered study [`option-ratio-trim`](method-evidence/option-ratio-trim.md)
backs the point-only support rows `G56`. On a two-node law with weak support it measures the bias of LTMLE and SDR
trimmed at $q = 0.95$ with linear outcome regressions, which contain every iterated regression
of the law, in sample and cross-fitted. A W-blind outcome regression gives the control: trimmed,
its exact bias is 0.068 (LTMLE) and 0.083 (SDR), about 2 SDs at $n = 2{,}000$. Untrimmed, double
robustness removes it. The study claims the point estimate only, and only with the linear
outcome regressions; the `G56` rows pin that learner, so a trimmed fit with another outcome
learner reads `experimental`.

In the committed run the trimmed fits' biases are within 0.025 SD
and the controls read 1.90 (LTMLE) and 2.43 (SDR) SDs. The untrimmed fits with correct
regressions cover 0.896 (LTMLE) and 0.905 (SDR) on this law, with SE ratios 0.928 and 0.939.
No registered cell measures a larger n. A separate diagnosis outside the study found the
shortfall to be a finite-sample effect of the heavy weight tail: coverage rose to 0.946 at
$n = 16{,}000$, and $n$ times the mean squared standard error converged to the exact efficient
variance (6.23 against 6.25 for LTMLE).

On the 4,000-draw pilot the plug-in SE of a correctly specified trimmed fit was 0.57 of the
spread of its estimates, so the diagnostic is not a standard error. At $q = 0.99$ the W-blind
controls read 0.41 and 0.52 SDs, too close to the 0.45 SD floor to gate, so the study reports
them. `tests/unit/test_option_ratio_trim_witness.py` fits the quadrature form of the law at the
law's own quantile. The trimmed W-blind LTMLE limit equals the remainder above at $10^{-8}$, and
a clever covariate without the trim, or a node-1 trim not carried to node 2, fails that check.

### Ratio trimming on the hazard path

`LTMLE(survival_model="hazard", ratio_trim=q)` keeps the same threshold. $Q_q$ is read from the
matrix of observed entries above, so the threshold, `trimmed_share` and the inference status are
the iterated-mean fit's. The hazard clever covariate is a function of the arm, or of the treatment
path, which the score reads at the observed one and the submodel at the regimen's ones. The
trimmed weight caps every per-node factor $e_{r,s}(a) = q_{r,s}(a)/\{g_s(a)\,c_s\}$ of that
function at $Q_q$, at every arm, and composes the capped product with `g_bounds` as the table above
does. At the observed arm of a unit at risk the factors are the entries, so the trimmed weight
there is the iterated-mean one. On a path slot the weight is the prefix mass over the bounded
implied cumulative mechanism, times the uncapped policy mass of the later nodes, as the untrimmed
slot weight is (`cleverly.longitudinal.ratio_trim`).

The fit solves the trimmed score $P_n D_{\tilde w}(\lambda^*) = 0$. With the true mechanisms
$\psi(\lambda) - \psi_0 = -P_0 D_{w_0}(\lambda)$ for any hazards, so the limit $\bar\lambda$ misses
the truth by

$$
\sum_{k \le t} P_0\Big[(\tilde w_k - w_k)(A, W)\, R_k
  \sum_l \bar\kappa_l(k)\,\big(dN_l(k) - \bar\lambda_l(k)\big)\Big],
$$

with $R_k$ the at-risk indicator and $\bar\kappa_l$ the bracket of cause $l$. Each martingale
increment has mean zero for any bounded weight, so the term vanishes when every node's hazard
regression is correct and stays on the trimmed share when one is wrong.

This is the package's step, not a published result. Petersen et al. (2012), Section 3.3, give the matching
point-treatment condition: a doubly robust estimator stays consistent when the outcome
regression is consistent and the fitted mechanism converges to one that satisfies positivity,
which a bounded mechanism does. Gruber et al. (2022) find in simulation that a
fixed-quantile truncation leaves a bias that persists as $n$ grows when the outcome regression is
wrong. At a fixed $q$ the trimmed share of a regimen's weights grows with the number of nodes,
because more products contain a capped factor.

Under a binding trim each regimen is targeted by its own walk, on both algorithms. A joint walk
would let one regimen's capped weight move another's limit, and the joint one-step walk can stall
when the regimens' trimmed scores disagree. A fit whose trim binds for no regimen runs the shipped
joint walk and returns the untrimmed fit bit for bit. A fit with `msm=` keeps one joint walk, which
converges because its working-model score is one equation set. The trimmed weight also enters the
path engine's memory guard (H17).

`tests/unit/test_longitudinal_ratio_trim_hazard.py` checks the held weights, the level and path
slot weights and every engine's trimmed records against a hand construction whose threshold lies
below one, so every node's factor is capped. A mutation that caps node 1 alone fails it for both
algorithms. `tests/unit/test_option_ratio_trim_hazard_witness.py` fits the quadrature form of law
LH and checks the remainder above at $10^{-8}$, with mutation controls.

**Evidence.** The registered study
[`option-ratio-trim-hazard`](method-evidence/option-ratio-trim-hazard.md) backs the point-only
support rows `G65`: a single cause, one baseline treatment over three nodes, static and known
policy regimens, both algorithms, in sample and cross-fitted. With correct node-wise logistic
hazards the trimmed fits at $q = 0.95$ are unbiased (within 0.10 SD). With hazards that ignore
$W$ the trimmed always-treat fits read $-3.09$ to $-3.10$ SD, on their exact limit of $-0.043$, while the
untrimmed fits stay unbiased. On law LH the trim binds at node 1 only, so the cap at a later node
rests on the unit tests above. Every other hazard composition with `ratio_trim=` reads
`experimental`.

### Markov order

`LongitudinalTreatment(markov_order=k)` declares a statistical-model restriction of order $k$.
Each nuisance model at node $t$ reads `W` and a window of the last nodes. The estimand stays
$E[Y^d]$. Identification still needs consistency, sequential exchangeability and positivity given
the full history.

| design | full history | window under order $k$ |
| --- | --- | --- |
| treatment and censoring mechanism | $W, L_1..L_t, A_1..A_{t-1}$, plus $A_t$ for censoring | $W, L_{t-k}..L_t, A_{t-k-1}..A_{t-1}$, plus $A_t$ for censoring |
| outcome regression, static node | $W, L_1..L_t$ | $W, L_{t-k}..L_t$ |
| outcome regression, rule node | $W, L_1..L_t$ | adds the assigned arm of each rule node in $[t-k-1, t]$ |
| outcome regression, policy node | the policy blocks of nodes $1..t$ | the policy blocks of nodes in $[t-k-1, t]$ |
| rule and policy frames | $W, L_1..L_t$, and the earlier arms for a policy | unchanged |

A static node adds no block, because its arm is one constant among the rows that follow the plan.
A rule node in the window adds its arm. The rule reads the full history, so the window's
covariates do not determine the arm. The arm blocks start at $t-k-1$, as the mechanism's arms
do, so the outcome regression conditions on every arm the mechanism reads. `lmtp`'s
`LmtpVars$history` starts the mechanism's arms at $t-k-1$ too, but its outcome history starts
them at $t-k$, so `markov_order=k` holds one more arm in the outcome regression than `lmtp` at
the same $k$. Indices below 1 are dropped.

On a held design, one baseline decision $A$ held over
every node, the arm of every window node is $A$, so every design with a non-empty arm range keeps
$A$'s block at every node: the observed arm in a mechanism, and the rule or policy block in an
outcome regression. Without it, retention that depends on $A$ and the outcome regression under a
rule or policy of $L_1$ would both pool over the arms.

When the restriction is false, the nuisance fits converge to projections on the window. The fit
is consistent when one nuisance family, fitted on the window, is consistent. That family needs the
restriction to hold for it. The interval needs the restriction and a consistent fit for both
families, at the usual product rate. The restriction text that a fit records is `markov_restriction(k)` in
`cleverly.longitudinal.data`.

| condition | refusal |
| --- | --- |
| `markov_order` is not a non-negative integer | `ValueError` |
| $k \ge T - 1$, so the window keeps every earlier node | `DataError` |
| one baseline treatment and no time-varying covariate | `CapabilityError` |
| `ParametricGFormula` or `StructuralNestedMean` on the design | `CapabilityError`, `api_redirection`. Their models condition on the full history |

`tests/unit/test_longitudinal_markov_order.py` holds the evidence. It checks each design's columns
against the source columns for $T = 4$ and $k \in \{0, 1, 2\}$. On a three-node law whose
nuisances read the order-1 window, order 1 returns the truth and order 0 does not. On a law whose
mechanisms read the order-0 window, order 0 returns the truth through the mechanisms. On a law
whose outcome reads a rule arm at $t-k-1$, order 0 returns the truth through the outcome
regressions. A window one node short, a dropped rule block and an arm window that starts at
$t-k$ each fail an exact-law check. `SDR` reads the same designs, and the
same file runs the witnesses and the rule-block control on `SDR`.

On a three-node held law whose retention, covariates and outcome read $A$, order 0 returns
the truth at $10^{-10}$ for a static plan, a rule and a policy of $L_1$: `LTMLE` and `SDR` with
both families right and with either family wrong, `SequentialGComputation` and `SequentialIPW`.
Two controls drop $A$ after node 2. Dropped from the treatment and censoring models, it makes
`SequentialIPW` miss every plan by more than $10^{-3}$. Dropped from the outcome regressions, it
makes `SequentialGComputation` miss the rule and the policy by more than $10^{-3}$, and the static
plans stay exact.

The restriction is a statement about the observed-data law, so data can contradict it, but the
fit does not test it. It shrinks the model's tangent space, so the efficient influence curve of
the restricted model can differ from the full-history one. The windowed fit uses the
full-history curve form on smaller designs, so a study can claim a valid interval under the
restriction and claims no efficiency.

**Evidence.** The registered study
[`option-markov-order`](method-evidence/option-markov-order.md) backs the support row `G57`.
Its law has four nodes, and the treatment and outcome read one node back, so order 1 is the
smallest correct window. The study measures the interval of order 1 on
$E[Y^{\text{always}}]$ and the ATE and of order 2 on the ATE, beside the full-history fit on the
same draws; the three cells cover 0.946, 0.943 and 0.940. Order 0 drops both sides. Its exact-law ATE bias is 1.37 SDs at $n = 2{,}000$, where
the SD is the limit fit's plug-in curve SD, $\sqrt{E[D^2]/n}$, not the estimator's sampling SD.

On a second law the treatment reads only $A_{t-1}$, which the order-0 window keeps, and the
outcome leans on $L_3$, which it drops. There the order-0 fit is unbiased for
$E[Y^{\text{never}}]$ through its mechanisms, and with intercept-only mechanisms it misses by
0.54 plug-in SDs (about 1.2 sampling SDs), so the mechanisms do the rescue.

A first version of the law had a heavy-tailed cumulative ratio, from weak support for the
always-treated path. Its order-1 and full-history fits both covered 0.919 for $E[Y^{\text{always}}]$ at $n = 2{,}000$. The shortfall
was the law's, not the window's, so the declared law replaced it.

`tests/unit/test_option_markov_order_witness.py` fits the study law's quadrature form with
probability weights. Order 1, order 2 and the full history return the truth to $10^{-8}$, and
order 0 misses it. A window one node short fails the order-1 check, and a mechanism arm window
that starts at $t-k$ fails the second law's check.

### Pooled censoring

`LTMLE(hazard_pooling="pooled")` replaces the censoring model of each node with one logistic
regression over the stacked rows. `ModelSpec(hazard_pooling="pooled")` reaches the same option
through a `CausalStudy`. The default `"node"` fits one model per node.

| item | rule |
| --- | --- |
| rows | every `(unit, node)` row at risk of censoring: uncensored and event-free before the node |
| design | the node's censoring design, then one column that holds the node's grid time. Without a grid the column holds the node index |
| folds | each unit keeps its outer fold at every node |
| declared retention | a node with a declared retention keeps it, and its rows stay out of the pooled fit |
| cause hazards | under `survival_model="hazard"`, each cause's pseudo-hazard is one regression over the rows at risk with no earlier-cause event at the node, stacked over every node with the same time column. A cause with no event at any node has zero hazard |

The design matches `survtmle`'s `glm.ctime` in `t`. A linear time column is invariant to a
constant offset, because the intercept absorbs it. Every node's design must have the same columns.
So the option needs one baseline treatment and no covariate block at a node after the first, and a
fit refuses other designs with `CapabilityError`. A block at node 1 alone enters every node's design
as a baseline column does, so it is accepted, though under `markov_order=` the window leaves it out
of the later nodes' designs. A point-treatment fit refuses `hazard_pooling=`.

Because every node's design is the same, the fit holds that one design and the grid times, and
builds the stacked rows a learner is given or predicts at when it asks for them (`StackedRows` in
`src/cleverly/longitudinal/pooled_hazards.py`). A cross-fitted fit gathers each fold's training
rows in blocks, so it holds the training matrix once. Every fit predicts a stack in blocks of
65,536 rows, so a fit with one fold never builds a whole stack either.

Each block holds the stack's rows in its memory order. A learner whose numerical library runs one thread therefore returns
exactly the whole-stack values. A library that splits rows among several threads by the row count
can move a value in its last digit, the same change a different thread count makes
(`src/cleverly/learners/_threads.py`). The rows and their order are those the stack held before
(`tests/unit/test_survival_memory.py`).

`tests/unit/test_hazard_pooled.py` holds the evidence for the cause hazards. It checks the
stacked rows, the fold of each unit, the hazards against a hand-fit pooled regression, and a
time-trend witness, and two mutation controls fail it.

`tests/unit/test_longitudinal_pooled_censoring.py` holds the evidence for censoring. It checks the stacked rows,
the predictions against a hand-fit pooled logistic regression, and the fold of each unit. A
mutation that drops the time column, and one that keeps the rows after the event, each fail it. On a
cross-fitted `SDR` fit, it checks that each fold's own mechanism pools that fold's training rows.

The [node-bounds study](method-evidence/survival-node-bounds.md) fits pooled censoring in repeated
samples, beside node bounds.

### Cross-fitting the recursion

Above one fold, a per-regimen fit follows Section 5.2, Steps 1 to 4, of Díaz, Williams, Hoffman
and Schenck (2023). Those steps are on journal pages 852 and 853. arXiv:2006.01366 v4 uses the
same section and step numbers. The functions `_fit_regimen_crossfit` and `_pooled_targeting` in
[`longitudinal/sequential.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/longitudinal/sequential.py)
implement the steps.

| part of the fit | rows | what the fit does | Section 5.2 |
| --- | --- | --- | --- |
| fold regressions | the training rows of fold $k$ | fit the treatment and censoring mechanism, and run an untargeted backward regression sequence. Node $t$ regresses the fold's own untargeted prediction from node $t + 1$ | the cross-fitted nuisance estimates that Step 1 takes as its start |
| out-of-fold estimate | the held-out rows of fold $k$ | predict each node's regression and each mechanism factor. The $K$ folds give one out-of-fold prediction per row and node | Step 1 |
| loss weight | every follower of node $t$ | the observation weight times the inverse of the out-of-fold cumulative mechanism | Step 2 |
| pooled fluctuation | every follower of node $t$, from $t = T$ back to node 1 | fit one logistic fluctuation. Its offset is the out-of-fold prediction, and its outcome is the pooled targeted prediction from node $t + 1$ | Step 3, which fits "using all the data points in the sample" |
| estimate | every row | average the targeted node-1 prediction | Step 4 |

Each node's fluctuation solves its score over every follower. The fit therefore solves the
estimated efficient score equation, as a single-fold fit does.
`res.diagnostics.score_equations()` reports one `solver` row per node on both fits.

Theorem 3, on journal page 853, gives weak convergence at the nonparametric efficiency bound for
this construction. Its proof in the supplement, Section 6 of arXiv v4, conditions on each fold's
initial nuisance fit being fixed given its training data. The pooled coefficients depend on the
full sample and are handled as a low-dimensional fluctuation class. The untargeted fold
regressions meet the conditional requirement. Carrying a pooled coefficient back into a fold's
initial regression would not, so the package does not carry it back.

`tests/unit/test_pooled_longitudinal_targeting.py` recomputes each row of the table by hand. It
also carries four mutation controls. One fits the coefficient on one fold's training rows. The
others drop the loss weight, read a refit of one fold's mechanism model, or carry targeted values
back into the folds.

`n_folds=1` keeps the canonical single-fold recursion. Each node regresses the targeted prediction
from node $t + 1$, and each fluctuation solves over the rows its regression was fitted on. Those
regressions are scored on the rows that fitted them, so an estimate that reads one with more than
.02 columns per effective row, or per four events, reads `experimental`
([width of a longitudinal regression](inference.md#width-of-a-longitudinal-regression)).

The package also computes specializations and compositions that Section 5.2 does not state. The
[Eligibility rule](../roadmap.md#eligibility) admits a natural extension of a published result.
The table identifies a direct specialized source where one exists and otherwise gives the base,
step, and established argument.

| composition | base result | the step | the established argument | evidence |
| --- | --- | --- | --- | --- |
| cumulative risk at a horizon | Díaz, Hoffman, Hejazi and Williams (2024), corrected in 2025, with one cause | $Y$ is the indicator of an event by the horizon. The survival pseudo-outcome is $Z_t = Y_t + (1 - Y_t)\,\bar Q^*_{t+1}$ | Appendix E gives the cross-fitted pooled TMLE directly; a single event type is its one-cause reduction | [survival-curve study](method-evidence/cross-fitted-survival-curve-longitudinal-tmle.md) |
| cause-specific cumulative incidence | Díaz, Hoffman, Hejazi and Williams (2024), corrected in 2025 | $Y$ is the indicator of an event of one cause by the horizon. A competing event ends follow-up, and the regression is zero after it | Proposition 1 identifies the target and Appendix E gives the out-of-fold nuisances, all-row per-node fluctuation, pooled backward carry, and score argument | [competing-risk study](method-evidence/cross-fitted-competing-risk-longitudinal-tmle.md) |
| known observation weights | Theorem 3 under iid sampling | the target is a weighted mean of the node-1 regression, and every fluctuation carries the weight in its loss | the chain rule for influence functions, applied to a ratio of two means under iid draws of the observation and its known, bounded weight | [weighted study](method-evidence/cross-fitted-weighted-end-of-study-longitudinal-tmle.md), which fails two property cells and publishes them under a `reporting` policy |
| categorical treatments and deterministic dynamic rules | Theorem 3 for a fixed modified treatment policy $d(a_t, h_t)$ that does not depend on $P$ | a fixed rowwise rule assigns one level from that unit's history | Section 2 lets a fixed policy depend on the unit's history, and Section 4, journal page 850, gives the intervention density for a discrete exposure. A sample-adaptive threshold or learned rule is outside this result | [categorical study](method-evidence/cross-fitted-categorical-longitudinal-tmle.md), and the fixed dynamic rule in the [end-of-study study](method-evidence/cross-fitted-end-of-study-longitudinal-tmle.md) |
| several horizons, causes, regimens, and their contrasts | Theorem 3 for each parameter | each parameter has its own recursion on one shared split, and the report stacks their influence curves | a fixed-dimension stack by Cramér–Wold, then linearity or the delta method for each contrast | the survival-curve and competing-risk studies |
| ratios of regimen levels, RMST and RMTL | the stacked curves of the row above | a log ratio is a smooth function of two levels. RMST and RMTL are fixed linear combinations of the risks below the horizon | the delta method, and linearity | the ratio and RMST cells of the [full-refit bootstrap study](method-evidence/full-refit-bootstrap-and-derived-contrasts.md) |
| the full-refit bootstrap | the estimator of each row above | refit the whole estimator on each resample | none for this estimator. The percentile interval is labelled `supported` only at the [measured settings](#the-full-refit-bootstrap) when a support row lists `bootstrap` and its cells are green, with correctly specified cell-mean nuisances on finite binary laws | the bootstrap cells of the [full-refit bootstrap study](method-evidence/full-refit-bootstrap-and-derived-contrasts.md) |

Theorem 3 also requires every mechanism ratio and targeted sequential regression to be consistent,
the sum over nodes of their error products to be $o_P(n^{-1/2})$, and the density ratios to stay
bounded. On a continuous node a binned density meets the mechanism-ratio rate only if its bin
count grows with $n$ (see the grid paragraph under modified treatment policies). Those are conditions on the targeted regressions. Appendix E of the competing-risk paper
shows that a sufficient condition stated in terms of the initial recursive learners can contain
cross-time products between a mechanism error at node $t$ and regression errors at later nodes.
The weighted row additionally needs weights that are known and bounded.

The split balances nothing. It used to balance the first treatment node, and the reviewed
longitudinal theorem defines a random near-balanced row partition instead. The audit in
[fold and outcome-scale rules](cv-tmle.md#fold-and-outcome-scale-rules) found no source for the
first-node strata, so the package now draws the partition from the seed alone. Each fold must also
carry enough events for each declared cause, which
[scope and refusals](scope-and-refusals.md#how-to-read-a-refusal) states with its remedy.

One design is refused above one fold. A continuous outcome with `q_bounds=None` is refused,
because the sample outcome range would take the scale from held-out rows. The message names the
in-sample fit, which is `CrossFitting(enabled=False)`, or `n_folds=1` on the engine. A fit with
`id=` cross-fits with whole-cluster folds, as [clusters](#clusters) states.

Longitudinal `msm=` cross-fits the same way. Each fold runs the untargeted recursion of every
regimen and horizon cell. One stacked fluctuation per node then pools the update over every
follower of every cell. [MSM projections](msm-projections.md#the-longitudinal-projection) states the
construction and its evidence. The score report has one `solver` row per node and term.

`LTMLE` refuses each point-treatment keyword in `_REFUSED` in
[`longitudinal/estimator.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/longitudinal/estimator.py)
by name, with its own reason. Some keywords redirect to the argument that does the work.
`interventions=` redirects to `regimens=`. `eliminate=` redirects to the data or to `fit()`
([eliminated competing events](#eliminated-competing-events)). `incremental=` redirects to
[`IPSI`](#incremental-interventions-over-time), which fits the odds tilt over time. The table gives the
refusals that are statements about the question, the construction, or coverage.

| refused | code | what it would need |
| --- | --- | --- |
| `intermediate=` | `different_estimand` | a controlled direct effect fixes a mediator at one time point. Over a sequence, with mediators that are themselves time-varying, that is a different identification rather than a further column |
| a `truncation_curve()` pair that truncates a declared cumulative product | `invalid_declaration` | the fit refuses the same pair as `g_bounds`, because truncating a known product moves the estimate with no variance reason. A curve row at that pair would show a movement that no admitted fit has. Remove the pair from the grid. A pair `(lower, 1)` with `lower` below the smallest declared product is admitted |
| `mechanism=True` on `truncation_curve()` | `invalid_declaration` | a longitudinal fit holds one cumulative treatment-and-censoring bound, and it fits no separate observation mechanism to sweep. The option names a point-treatment axis, so the call raises `CapabilityError` rather than sweeping the cumulative bound under another name |
| a callable node that is not declared `"known"`, or that is declared `"estimated"` | `invalid_declaration` when undeclared, `implementation_gap` when `"estimated"` | the fit treats each rule as fixed. A rule learned from the analysis sample needs a learned-policy estimand and its own inference. `LTMLE.fit` raises `CapabilityError` before any learner. Declare a rule fixed before the fit with `DynamicRegimen(label, plan, rule_kind="known")` |
| a callable written inline in a `regimens=` mapping | `invalid_declaration` | an inline callable carries no declaration, so the fit refuses it before any learner. Write the plan as a `DynamicRegimen` declared `rule_kind="known"`, with `(rule,) * T` for one rule at every node |
| an outcome missing for a reason other than censoring | `api_redirection` | left as it is, the probability of observing it is silently taken to be one. Encode it as a final censoring column, so it is estimated and enters the cumulative product |
| longitudinal sensitivity-bound estimation | `implementation_gap` | a sample estimator and sampling theory for its bound functionals. [F16](../roadmap.md#f16-longitudinal-sensitivity-bound-estimation) holds the stop |
| a continuous outcome with `q_bounds=None` above one fold | `invalid_declaration` | with `q_bounds=None` the scale comes from every observed outcome, held-out rows included, and no shipped result covers that scale |

Two plan shapes raise `DataError` before any learner. Each one is a statement about the input, so
the table of codes above does not list it.

| plan | what the refusal asks for |
| --- | --- |
| an iterator in `regimens=`, such as a generator | a tuple, or a `DynamicRegimen`, which reads its plan once and stores it as a tuple. The fit does not read the iterator: a fit reads `regimens=` at each call, and an iterator is empty after its first read |
| a `DynamicRegimen` plan that is one label or one callable | one entry per node. Write one rule for every node as `(rule,) * T` |

See [scope and refusals](scope-and-refusals.md#how-to-read-a-refusal) for what each code means.

### Repeated fold draws

`repeats=R` on `LTMLE`, `SDR` and `IPSI` runs the complete single-draw fit at `R` independent fold
assignments. `CrossFitting(repeats=R)` sets it on the `CausalStudy` route. Each draw fits its own
mechanism, its own training-fold mechanisms, its own recursion and its own estimates.
With several draws, `result.repeats` gives one `LongitudinalSplit` per draw, with points
and descriptive spreads. For inference on a drawn split with at least five realized folds,
fit separately with `repeats=1` and `random_state=result.repeats[r].seed`, subject to the fit's
own checks. Supplied or frozen splits also need the matching `result.repeats[r].folds`.
Redraws and seed-dependent selection can change a separate fit.

The fit combines the draws by the rule of Chernozhukov et al. (2018, Definition 3.3 and equation
(3.14), pp. C29-C30). Let $t_r$ be draw $r$'s value on the estimate's inference scale and
$\hat\sigma_r^2$ its variance on that scale. The reported value is $\tilde t = \operatorname{median}_r
t_r$, and the reported variance is $\operatorname{median}_r\{\hat\sigma_r^2 + (t_r - \tilde
t)^2\}$.

At an even draw count the median is the mean of the two central values.

| quantity | rule under `repeats` above 1 |
| --- | --- |
| level, risk, incidence, MSM coefficient | the rule above, per name |
| in-fit contrast `ate_regimen[a vs ref]` | the rule above on the per-draw contrast. Each draw forms the contrast from its own two fits, so its variance keeps that draw's paired covariance |
| `contrast()`, `ratio()`, `rmst()`, `rmtl()`, `incidence_total()` | the single-draw functional in every draw, then the rule above on its inference scale. A ratio uses the log scale. `contrast(..., transform=T)` uses the scale of `T` and reports $T^{-1}(\tilde t)$ |
| `covariance(names)` | the matrix rule of equation (3.14) for the selected names. See the next paragraph |
| simultaneous band | $\tilde\psi_j \pm c_{\mathrm{med}}\,\tilde\sigma_j$. Here $c_{\mathrm{med}}$ is the median of the per-draw multiplier critical values, and $\tilde\sigma_j$ is the reported standard error |
| inference status | each name takes the precedent status of its draws before any median |
| repeated outcome, `Repeated([...])` | the rule above for each horizon's mean and contrast. `curve(scale="mean")` reports the combined values |
| `influence_curves` | the curve of the central draw, or the mean of the two central curves at an even draw count. It serves marginal diagnostics only |
| `repeat_spread()` | the standard deviation of the draws on the inference scale, a diagnostic |

`covariance(names)` builds one candidate per draw, $C_r = \hat\Sigma_r + d_r d_r^\top$. Here
$\hat\Sigma_r$ is draw $r$'s covariance of the selected names, and $d_r$ is that draw's
displacement from the coordinatewise median. The method returns the candidate with the median
largest eigenvalue, with ties to the lower draw. At an even draw count it returns the mean of the
two candidates with the central largest eigenvalues.

The draw that the rule picks depends on the selection. So an entry of the matrix can differ
between two selections that share a name, and from the reported variance. A one-name call equals
the reported variance exactly, because it runs the same scalar rule. The reported intervals,
contrasts and bands read the per-name rule and not this matrix.

**Why the median keeps each draw's expansion.** Draw $r$ is the shipped single-draw estimator at
its own split. The expansion
$\hat\psi_r - \psi_0 = P_n D^* + \mathrm{Rem}_r + o_P(n^{-1/2})$ with
$\mathrm{Rem}_r = o_P(n^{-1/2})$ holds under the conditions that the single-draw row of the
estimator states. For `LTMLE` that is the product rate over the outcome and mechanism errors, or a
known mechanism. `SDR` has no interval when only one nuisance is consistent, a boundary fit has no
interval, and a few-cluster fit has an `experimental` $t$ interval that no study measures. Under those conditions, for a fixed `R`, the median lies
between the smallest and the largest draw. Its remainder is therefore at most
$\max_r |\mathrm{Rem}_r|$, which is $o_P(n^{-1/2})$. The displacement term is $o_P(n^{-1})$, so it
is a finite-sample split adjustment.

A draw whose status supplies no inference gives the median no inference either. Each name takes
the precedent status of its draws before the median, as **Status across draws** states.

The argument holds on any inference scale that is differentiable at $\psi_0$. Corollary 3.3 of
Chernozhukov et al. (2018) states the analogue for the DML estimators. It is not the licence. A
single curve does not represent the split variability of the median in a finite sample.
Asymptotically at a fixed `R` the median has the curve of each draw.

The [range of a combination](#the-observed-range-of-a-combination) is computed within
each draw before the median. A resample that loses its last survivor does not change the
full sample's decision.

**Status across draws.** A node regression can read a constant target in the training rows of one
draw only. That draw then stamps `constant_node_plugin` on the level. Every route that combines
draws first gives each name the precedent status of its draws. Those routes are the reported
estimates, `contrast()`, `ratio()`, `rmst()`, `rmtl()`, `incidence_total()`, `covariance()` and
the band. A name that withholds inference in one draw withholds it in the report. The stored
private estimates keep their own statuses. Public split points carry neither a status nor an interval.

**Seeds.**

| part | `repeats=1` | `repeats` above 1 |
| --- | --- | --- |
| fold assignment | `random_state`, or a fresh seed under `None` | seed $r$ of `CrossFitPlan(random_state=..., repeats=R).seeds()`. A fresh seed replaces each `None` |
| learners | `random_state`, given to every learner `random_state` that is `None`, including a Super Learner's candidates | the seed of the draw, given the same way, so a Super Learner's inner folds and its candidates with no seed of their own draw again |
| multiplier band | `random_state` | `random_state` when it is an integer. Under `None` the fit draws one seed and records it as `config.multiplier_seed`. Every draw and a `CausalStudy` band use it |

At one draw a `random_state=None` fit sends `None` to its learners, as before. The point-treatment
engine sends the fresh fold seed to its learners at one draw. The two engines differ there.

**Diagnostics and replay.** Some reports of a repeated fit read draw 1 only.

| report | what it reads |
| --- | --- |
| `support()`, `nuisance_models()` | draw 1. The report states `n_repeats` and `reported_repeat`. `support()` also holds `draw_max_share_truncated`, `draw_max_share_at_risk_below_bound` and `draw_converged`, one value per draw, and the `support` row of `validate()` grades truncation on every draw and names the draw. `nuisance_models()` also carries one `repeat_spread` row per name |
| `score_equations()` | every draw. Its frame gains a `draw` column, one-based, only when `R` is above 1 |
| `truncation_curve()` | a replay of every draw at each bound. Each row reports the median rule over the draws, and the score-cell counts sum over the draws |
| `converged` | true only when every node of every draw converged |
| `provenance.fold_fingerprint` | every draw in fit order. It equals `result.split_plan.fingerprint` |

**Refusals.** Each refusal raises before any learner, except the per-draw ones, which raise when
the method is called.

| composition | exception | what to do |
| --- | --- | --- |
| `repeats` that is not an integer of at least 1 | `ValueError` | set an integer of 1 or more |
| `repeats` above 1 with `n_folds=1` | `MethodConfigurationError`, code `invalid_declaration` | set `n_folds` to 2 or more, or set `repeats=1` |
| `repeats` above 1 with `n_bootstrap` above 0 | `MethodConfigurationError`, code `inference_gap` | fit with `repeats=1` for the bootstrap, or with `n_bootstrap=0` for the split-adjusted median interval. No registered study measures a bootstrap of the median, and each replicate would refit every draw |
| `contrast(..., transform=T)` where `T` has no finite value or slope at one draw's value | `CapabilityError` that names the draw, code `invalid_declaration` | use a transform defined at every draw, drop `transform=`, or fit separately under the [conditions above](#repeated-fold-draws) |
| any other refusal of a per-draw functional | the original type, with the message prefixed `draw r of R:` | the remedy of the original message |
| `ratio()` on an `SDR` or `IPSI` fit where one draw's level is outside the log or odds domain | `CapabilityError` that names the draw, code `invalid_declaration` | report the difference scale. The fit checks every draw and not the median |

A fit with `repeats` above 1 carries `repeated` in the `splitting` axis of its support key
(`longitudinal_key` in `src/cleverly/_support.py`). No single-draw row matches that key, so every
estimate reads `experimental` unless a registered row names `repeated`. The rows that do are
`G41.ltmle_repeated_classifier`, a tuned cap on the population target over two continuous nodes on
the classifier route ([`mtp-tuning-extensions`](method-evidence/mtp-tuning-extensions.md)), and the
`G44` rows of the [repeated cross-fitting study](method-evidence/repeated-cross-fitted-longitudinal.md).

These rows cover five realized folds and an odd number of at least three draws. A single-draw row covers
its study's realized fold count and every larger one
([the fold count in the support label](cv-tmle.md#the-fold-count-in-the-support-label)).
`survival_model="hazard"` and `isotonic=True` fit with `repeats` above 1 and read `experimental`,
because no registered row covers them. Each
draw projects its levels under `isotonic=True`, and the median of non-decreasing curves is
non-decreasing. No source gives the projection of the limits of a median band, so that fit builds
no simultaneous band and the summary says so.

`split_plan=` stays refused on the longitudinal engine. A fit records its plan as
`result.split_plan` and accepts none back.

`tests/unit/test_longitudinal_repeats.py` holds the evidence. It checks that `repeats=1` equals a
record captured before the change. It checks that each draw of every design in
`tests/unit/_longitudinal_repeats_support.py` equals a single-draw fit. It gives a nonzero witness
for every rule in the tables above.

A registry test maps every estimator keyword and data declaration to a repeated-fit witness. The
[repeated cross-fitted longitudinal study](method-evidence/repeated-cross-fitted-longitudinal.md)
measures the coverage of the median over draws.

### The Deep LTMLE joint learner

`LTMLE(joint_learner=TDTransformer(...))` replaces the untargeted fold recursions of
[cross-fitting the recursion](#cross-fitting-the-recursion) with one decoder-only transformer per
outer fold, after Shirakawa, Li, Wu, Qiu, Li, Zhao, Iso and van der Laan (2024, Section 4,
Algorithm 1, equations (8) to (17); [references](../references.md#neural-network-learners)). The
pooled per-node fluctuation then targets the network's predictions unchanged. With the network's
$\hat Q_t$ as the offset and no re-regression, that step solves the efficient influence function
equation (their Lemma 4.4 and Algorithm 3), so no common fluctuation is added. The code is
[`learners/torch/transformer.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/learners/torch/transformer.py)
and [`longitudinal/joint.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/longitudinal/joint.py).
It needs the optional extra `cleverly[torch]`.

**Tokens and heads.** A unit is one $W$ token followed by $L_t$, $A_t$, $C_t$ and $Y_t$ tokens
for each node, $1 + 4T$ in all, each a linear embedding of its standardized values plus a learned
type and node embedding. Attention is causal: a position reads itself and earlier visible tokens.
A unit censored at $t$ keeps its $L_t$, $A_t$ and $C_t$ tokens and loses every token from $Y_t$
on, and a unit with an event at $t$ loses every token after $Y_t$. Each head is read at the token
before the quantity it predicts, so no head sees its own target.

| head | read at | predicts |
| --- | --- | --- |
| treatment | $L_t$ | $P(A_t = 1 \mid H_t)$ |
| censoring | $A_t$ | $P(C_t = 0 \mid H_t, A_t)$; the mechanism reads its complement |
| sequential mean, one per regimen $r$ and horizon $k \ge t$ | $C_t$ | $Q^{r,k}_t = E_r[Y_k \mid H_t, A_t, C_t = 1]$ on the scaled outcome |

**The regimen pass and the loss.** For each regimen one counterfactual pass sets every treatment
token to the regimen's arm and every censoring token to observed. Its sequential-mean head at
node $t + 1$ gives $\hat V^{r,k}_{t+1}$. On each training fold the loss sums, over regimens,
horizons and nodes $t \le k$, the cross-entropy of $\hat Q^{r,k}_t$ against the detached target
$Z^{r,k}_k = Y_k$ at the horizon and, below it, $Z^{r,k}_t = Y_t + (1 - Y_t)\hat V^{r,k}_{t+1}$
on a survival outcome or $\hat V^{r,k}_{t+1}$ otherwise. It adds `alpha` times the treatment
cross-entropy and `beta` times the censoring cross-entropy over the units at risk (their (14)
and (46)).

The sequential-mean term reads only the units that followed $r$ through $t$, stayed
observed and, on a survival outcome, had no event before $t$. On those units the one regimen pass
is exact, and they are the rows the shipped stratified recursion fits each node on. A unit that
left the regimen would need a pass per node with only $A_{t+1}$ moved, and the targeting never
reads its prediction.

**Cross-fitting.** Fold $k$ trains one network on its training rows, and early stopping reads
only those rows. Its held-out predictions fill each regimen's and horizon's stitched initial fit
exactly where the shipped fold recursions fill it: the regimen pass's $\hat Q^{r,k}_t$ on every
held-out row still at risk at $t$, with the fold's constant where every training follower's
target is one value. The treatment and censoring factors are the held-out heads, under the fit's
`g_bounds`. A declared factor, a node where nobody is censored, and an explicit
`treatment_learner=` or `censoring_learner=` keep the shipped factor, and the heads are then not
read.

On a joint fit an unset `censoring_learner` reads the censoring head; it does not fall back
to the treatment learner as it does on the shipped path. A truncation curve re-targets the stored
initial fits and trains no network. The support key carries the option
`("joint_learner", "deep_ltmle")`, and `result.diagnostics.nuisance_models().networks` holds each
fold's epochs and loss curves.

**The fold networks.** By default the result drops each fold network's weights after the
fold's predictions. Under `keep_learners=True`, `result.repeats[r].fitted_learners["joint"]`
holds each draw's networks by the fold each one held out, so network `k` predicts fold `k` out
of fold ([fitted learners on the result](nuisance-learners.md#fitted-learners-on-the-result)).
A network is also reached outside `LTMLE`: `cleverly.longitudinal.joint.panel_inputs(data,
regimens)` returns the tokens, the followers mask and the arms, `TDTransformer.fit_panel` trains
one network on them, and `build_module()` returns it. That network has seen every unit it
predicts for, so its predictions are in-sample.

**What the interval rests on.** The second-order remainder is the shipped one: a sum over nodes
of products of the node-$t$ regression error and the cumulative mechanism error (their
Theorem C.1). Cross-fitting removes any Donsker condition. The interval then assumes each product
is $o_P(n^{-1/2})$, and no theorem shows that this network, trained by a stochastic optimizer with
early stopping, converges that fast. `n_folds=1` trains one network on every row and targets its
in-sample predictions; no Donsker argument covers a network of this size, so that fit has no
argument behind its interval and reads experimental on that ground as well. The source fits
without cross-fitting, and its coverage on the complex survival law falls to 0.78 at 30 periods
(Table 1, 100 replications).

**What the simulation measured.** The reduced study `deep-ltmle-crossfit` fitted 1,600 draws at
$n = 2000$ and $T = 5$, with five outer folds, two static regimens, censoring, and each regimen's
risk and their difference at nodes 3 and 5. The default joint fit reports a standard error 8 to
16% above the spread of its estimates on all six targets (each 99% interval lies above 1), with
coverage 0.954 to 0.964 and bias under 0.015, which is 0.29 to 0.50 of each target's standard
deviation across draws. Its median standard error is 2 to 10% above that
spread, so a right tail of large standard errors carries part of the excess. The same fit with the true treatment and censoring
probabilities declared, on the same draws and networks, is calibrated: SE ratio 0.97 to 1.01,
coverage 0.944 to 0.954. A smooth fitted treatment model in place of the network's heads leaves
the excess about where it was (mean SE ratio over the six targets 1.09 against 1.10 on 120 of the
draws, each target's ratio uncertain by about 0.15 at that size), so the heads are not its main
source. It fits the known behaviour of the plug-in influence-curve variance when the initial
sequential means are not consistent and the mechanism is estimated: that variance omits the
projection that estimating the mechanism removes, and so overstates the variance.

Deliberately broken seams (the observed arm's prediction read in place of the regimen's, and node $t + 1$'s
read as node $t$'s) move every estimate by 38 to 225 Monte Carlo standard errors, so the study can
see a seam defect. The reading and its checks are in
[`tests/diagnostics/x94_sc/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/x94_sc).
The excess is larger than the study rules accept as a conservative reading, so the declared
property run was not made, no row covers the joint fit, and its rows read experimental. Its
intervals are wider than needed on this law; no law shows how they behave elsewhere.

**Opt-in improvements to the initial fit.** The wide interval and the bias both come from error
in the initial $\hat Q_t$, so three opt-in settings aim at that error and leave the targeting and
the influence curve unchanged. The defaults reproduce the canonical network.

| setting | what changes | default |
| --- | --- | --- |
| `TDTransformer(td_lambda=λ)` | the sequential-mean target becomes the $\lambda$-return $Z^\lambda_t = Y_t + (1 - Y_t)B_{t+1}$, with $B_{t+1} = \lambda Z^\lambda_{t+1} + (1 - \lambda)\hat V_{t+1}$ on a unit that still follows the regimen and stays observed at $t + 1$ and $B_{t+1} = \hat V_{t+1}$ otherwise | `0.0`, the one-step target above |
| `TDTransformer(n_networks=m)` | each fold trains $m$ networks from seeds spawned from `random_state` on one validation split, and every head is the mean of their logits | `1` |
| `LTMLE(joint_initial="stack")` | node $t$'s initial is $\operatorname{expit}(w_t \operatorname{logit} N_t + (1 - w_t)\operatorname{logit} S_t)$, $N$ the network and $S$ the cross-fitted recursion of `outcome_learner` and `pseudo_learner`, both clipped to $[1 - \alpha, \alpha]$ | `"network"` |

The $\lambda$-return's conditional mean given a follower's history at $t$ is the sequential mean
whenever the later heads are exact, by iterated expectations alone, and $\lambda = 0$ is the
one-step target (`tests/unit/test_torch_td_lambda.py` checks both on an exact finite law, with a
mutation for each half of the switch).

Under the stack, $w_t$ is the point of a 101-point grid on
$[0, 1]$ with the smallest held-out weighted cross-entropy against the common target
$\tilde Z_t = Y_t + (1 - Y_t)\tilde Q_{t+1}$, from the horizon backwards, ties going to the
network. Both candidates are out of fold on every row, so the risk is a cross-validated one, and
neither is refit to $\tilde Z_t$, which keeps each fold's initial a function of that fold's
training rows. The loss is strictly convex in $w$ when the two candidates differ on the
followers, so its minimizer is unique. For the finite grid of $K = 101$ points and a loss bounded
by the clip, the selected weight's risk at each node is at most $(1 + 2\delta)$ times the best
grid point's plus $C(\delta) \log K / n$, for any $\delta > 0$ (van der Vaart, Dudoit and van der
Laan 2006; [references](../references.md#collaborative-tmle)); the target $\tilde Z_t$ depends
on the selection at later nodes, so the end-to-end rate is not proved.

A fold in which either
candidate is its training constant keeps that constant, and its rows leave the weight's risk.
The stack is refused on one fold, where both candidates would be scored in sample, and the
support key adds `("joint_initial", "stack")`
([`tests/unit/test_joint_stack.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/unit/test_joint_stack.py)
holds the stack's checks).

A stacked fit, cross-fitted on a censored five-node survival panel of static regimens, matches
row `G68`, which the
[stacked Deep LTMLE study](method-evidence/deep-ltmle-stack.md) licenses for the point estimate
and the Wald interval. On its law, with `TDTransformer.full_path_ensemble()` and a degree-2
quasibinomial recursion at n = 2,000, the fit with the true mechanism declared is calibrated and
unbiased on every target. The shipped fit's SE ratio is 1.053 to 1.058 at the always-treat
risks (99% intervals up to 1.090), which the row states as a conservative limit traced to the
estimated mechanism. Its learner-remainder bias of about 0.15 to 0.22 SD on the always-treat risk
by node 5 and both risk differences is the row's other stated limit. The key holds the structure
alone, so any such stacked fit matches `G68` whatever its network, recursion, sample size or law,
and neither `td_lambda` nor `n_networks` is in it.

The label then covers the [targets it scored](#which-estimates-a-support-row-covers): always, never
and their difference at visits 3 to 5. A joint fit with the network's initial alone
keys no `joint_initial` option and reads experimental.

**Access to the network.** `TDTransformer` takes the architecture (`d_model`, `n_heads`,
`n_layers`, `d_ff`), the loss weights (`alpha`, `beta`), the training settings (`lr`,
`weight_decay`, `batch_size`, `max_epochs`, `patience`, `validation_fraction`, `random_state`,
`predict_batch_size`) and five hooks.

| hook | what it receives | what it must return |
| --- | --- | --- |
| `module=` | a `JointSpec` (the token width, the number of tokens, nodes, regimens and horizons, and the architecture) and the fit's `torch.Generator`, at each fold's training and at each rebuild from the fitted weights | a new `torch.nn.Module` that maps a `TokenBatch` (values, token types, node indices and a boolean attention mask) to `JointHeads`, logits at every token: `q` of shape `(n, tokens, R, K)`, `treatment` and `censoring` of shape `(n, tokens)`. Every call with the same arguments must build the same architecture, or the rebuild is refused. `TDTransformerModule(spec, generator, encoder=...)` swaps only the body |
| `param_groups=`, `optimizer=`, `lr_scheduler=` | the module, its parameter groups, the optimizer | parameter groups, an optimizer, a scheduler stepped each epoch or each batch (`lr_scheduler_interval`) |
| `train_step=` | a `TrainStep` with the module, optimizer, scheduler and a closure that computes the weighted batch loss and its gradients | nothing; it takes the step |
| `train_fn=` | the module, a `TrainingData` and the generator | a `TrainingRecord` or `None`. It replaces the package's loop, so the training-loop settings beside it are refused |

A `train_fn` receives, in `TrainingData`, `batch(rows)`, which builds the fold's tensors for
those units on demand (the standardized token values of the observed pass and of each regimen's
pass, the attention mask, the followers mask, the at-risk mask, the treatments, the censoring
indicators, the events and the final outcomes), so no full-size padded input is held, the
`(n,)` weights, the
package's seeded training and validation positions, `loss(module, batch)`, the per-unit loss of
the construction, `batch_loss(rows)`, the weighted batch loss the package's loop minimizes, and
the settings (`lr`, `weight_decay`, `batch_size`, `max_epochs`, `patience`, `alpha`, `beta`).
Every unit belongs to the fold's training rows. The function must leave the module trained in
place, may split the rows as it likes, and must compute its regimen-pass targets without
gradient if it writes its own loss; the probe below still checks the trained module.

A hook takes a factory, never a live object: one module, optimizer or scheduler shared across
folds would carry one fold's training into the next. A live one is refused, and a module that
holds a tensor an earlier fit in this process trained is refused at the next fold. That check
sees only tensors a `cleverly` fit trained, so a module pretrained outside the fit on this fit's
rows passes it and leaks their outcomes into the held-out predictions undetected. Do not do that.

One `random_state` gives bitwise equal fits on CPU and leaves the caller's PyTorch and NumPy
random state untouched; an unset one draws a seed from fresh operating-system entropy. The fit
forks the PyTorch generator around user code, which is not thread safe: two fits in threads of
one process can race on it. NumPy's and Python's global generators are not seeded for the hooks,
a user kernel may be nondeterministic, and no test runs on a GPU. Each unit must be predicted
independently of the others in its batch.

A fitted learner has `build_module()`, a new module with the fitted weights in `eval()` mode,
`to_tensor()`, the inputs the module was trained on, `predict_heads()`, every head at every token,
and `predict_panel()`, the heads at their read positions. Every prediction, the probe's and the
fit's included, reads a module rebuilt from `state_`, so a `module=` factory runs twice per fold
and a buffer outside `state_dict()` does not reach a prediction. `predict_batch_size` bounds the
units per forward pass and per input tensor. `training_record`, `spec_`, `state_` and, with
`keep_optimizer_state=True`, `optimizer_state_` are kept. On a GPU, build the module and the
inputs on the device yourself:
`m = learner.build_module().to("cuda")`, then `m(learner.to_tensor(tokens, device="cuda"))`.
Pickling packs the hooks with cloudpickle, so a lambda factory round-trips, and loading a learner
with hooks needs PyTorch. A hook that closes over an object cloudpickle cannot serialize fails at
`save()` and at `n_jobs` greater than 1.

**The causality probe.** The construction needs each head to read only earlier tokens of its own
unit, and a module built by `module=` can break that. After every fold's training, on up to 16
training units that include units with an event, censored units, units with a masked token before
their last token and each regimen's followers when the fold has them, the probe re-draws at random
every token value after each read position and flips at random the attention entries whose query or
key is after it, on the observed pass and on each regimen's pass. It refuses the fit when an output
at the position moves by more than $10^{-6}$ of its scale or is not finite. It then predicts each
unit alone and in two permuted batches, each replacing by noise the values of the half of the units
the other keeps, and refuses a module whose output for a unit moves by more than $10^{-5}$. The
probe is a randomized check, not a proof: a module that leaks only for inputs it does not draw
passes it.

A network built by `module=`, or trained by your own
`optimizer=`, `lr_scheduler=`, `train_step=` or `train_fn=`, keeps the support key, because the
probe enforces the causal reads the construction needs. The heads still estimate the sequential
means and the mechanisms, and a `train_fn` that minimizes another loss estimates something else;
the targeting step then corrects only through the mechanism.

**Scope.** The source covers one cause, discrete time and a binary treatment (Section 6). The joint
path is refused, before any learner, for more than one cause or a separable effect, a repeated
outcome, a treatment node that is not binary, a Markov order, a learned regimen, a stochastic or
modified treatment policy or a tilt, a declaration read in the weighted sample,
`survival_model="hazard"`, `hazard_pooling="pooled"`, `msm=`, `node_bounds=` and `ratio_trim=`.
`LTMLE` takes `joint_learner=` only as a `TDTransformer` itself, not a subclass, refuses
`outcome_learner=` or `pseudo_learner=` beside it, and checks these again at `fit()` when the
attribute is set after construction. Only `LTMLE` itself, not a subclass, takes
`joint_learner=`: a subclass such as `SurvivalCTMLE`, or your own, may change the fit the
support row rests on. `SDR`, `IPSI` and the sequential baselines refuse it too, and `cluster_variance="jackknife"` on a joint fit is refused by
name, since the cluster jackknife does not cover the network. [Scope and refusals](scope-and-refusals.md)
holds the texts.

| check | test |
| --- | --- |
| the seam: with the network replaced by the shipped fit's own initials and mechanism, the joint path reproduces the shipped `LTMLE` to $10^{-12}$, including a fold whose target is constant and a fold with no censoring; mutations of the censoring flip, the treatment read position and the regimen pass each break it; the truncation replay, the planned-fit count, the support option and every refusal | `tests/unit/test_joint_seam.py` |
| the learner: the loss against a hand computation of every term with a position-dependent module, so moving any read one token fails; separate witnesses for the treatment and the censoring overwrite of the regimen pass; the detached target against a gradient control; the followers mask and the horizon seed; the probe's refusals of an unmasked encoder, a mask-reading module, a leak seen only on a regimen pass, a unit-mixing module, a module that reads replaced units and a non-finite output, and that rare strata reach the probe; predictions from the stored weights; each hook; seeding, with an unseeded fit leaving NumPy's global state alone; a held-out unit that moves no fold's network; a simulated-confounding replay | `tests/unit/test_torch_joint_learner.py`, run by the CI torch job |

### Clusters

`LTMLE.fit(id=...)` treats the cluster as the unit. The cluster is the fold unit and the variance
unit, in sample and under cross-fitting. The table gives each part of a clustered fit.

A plan contributes one indicator per visit through the horizon if it fixes treatment, applies
a treatment rule or assigns zero probability to any arm for anyone under observation. At visit
$t$, include a person still observed before $t$ whose recorded treatments through $t$ match
each assignment and have strictly positive probability at each stochastic draw. A shift or
odds tilt uses the natural treatment, so it requires only its presence. A plan that allows
every arm throughout contributes no indicator.

This convention can widen an interval discontinuously as a probability reaches zero. It
does not measure concentration of the policy weights. Every cluster still enters the variance.

| part | rule |
| --- | --- |
| outer split | `random_partition` draws whole clusters from the labels and `random_state`. `LTMLE.fit` checks the drawn split with `check_integrity` before any learner. A split cluster raises `DataError` |
| fold count | the requested `n_folds`, capped at the cluster count with a `UserWarning` |
| inner Super Learner folds | grouped on the same labels, at every mechanism and node regression |
| targeting | the pooled fluctuation over every follower of each node, as on an unclustered fit |
| curve and variance | the row curve summed within each cluster. The variance is $J\,\widehat{\mathrm{var}}(S_c)/n^2$, with $S_c = \sum_{i \in c} D_i$ and $J$ clusters, when the clusters hold equal masses, and the [general form](inference.md#unequal-cluster-sizes) otherwise |
| status, reference and bands | the rules of [clusters](inference.md#clusters) for a longitudinal fit. Below 40 effective clusters $K$, the Kish count of the subjects' squared-weight masses, the reference is Student $t$ with $\max(K_{df}-2,1)$ degrees of freedom, $J - 2$ at equal masses when no arm or curve lowers the count. The label also reads the dominance factor $I$. Each estimate's count also reads the follow indicator, at every node through its horizon, of each regimen it reads: when the indicators' shares vary by cluster, $K$ is the smallest arm count over them, as for the treatment arms of a point fit. The visit rule above determines which plans contribute indicators. Below its floor the fit takes `"few_cluster_plugin"`: 6 clusters in sample and 5 cross-fitted for the always-against-never contrast, the counts from which the registered floor studies pass. Every other estimate reads its own floor by panel design and kind, and takes `"few_cluster_estimand_plugin"` below it ([floors of `LTMLE` estimates](inference.md#floors-of-ltmle-estimates)). An estimate no study measured, such as any estimate on a panel of four nodes or a coefficient of a working model with unequal projection weights, reads 40 and takes `"unmeasured_estimand_plugin"` below it. Simultaneous bands need 40 or more |
| jackknife | `cluster_variance="jackknife"` replaces the cluster influence-curve variance, as [cluster jackknife](inference.md#cluster-jackknife) states. A study declares it as `Inference(cluster_variance="jackknife")` |
| bootstrap | no support row lists `bootstrap` for a clustered cross-fitted fit, so the percentile interval is shown with the label `experimental`. Each replicate redraws a grouped split over its resampled clusters, so two copies of one cluster can land in different folds |

The base result is Díaz, Williams, Hoffman and Schenck (2023), Section 5.2, journal page 852, and
Theorem 3, page 853. Theorem 3 takes $n$ iid units and a random partition of them.

Take the unit to be the cluster $O_c = (O_{c1}, \dots, O_{cN_c})$, with $\varphi_c = \sum_i \varphi(O_{ci})$. The
row estimating equation is then $\sum_c \{\varphi_c - N_c \hat\theta\} = 0$. That is a
cluster-level equation for $E\varphi_c / E N_c$. A partition of clusters is a random partition of
the iid units, so each training fold is independent of its validation fold. The remainder rates
then read $o_P(J^{-1/2})$, and the curve is $(\varphi_c - N_c\theta)/E(N)$.

The targeting pools every follower, so the curve is centred at the pooled estimate. The variance
therefore takes `ddof=1` over all $J$ cluster sums, and the fold count does not enter the degrees
of freedom. A fold-targeted or fold-evaluated `LTMLE` would need the centred rule of the
fold-evaluated point-treatment fit. The package ships neither.

The result inherits five conditions: independent clusters, no interference between units, a
bounded cluster size, the Theorem 3 rates and bounded density ratios in the cluster count, and the
unequal-size and few-cluster rules of [clusters](inference.md#clusters). Wang, Park, Small and Li
(2024), Remark 3, caution against complex learners at about 20 clusters.
[`few-cluster-adaptive-learners`](method-evidence/few-cluster-adaptive-learners.md) measures a
cross-fitted `LTMLE` with the default learner library for every outcome node at 20 clusters, and
it passes every gated clause, so the cross-fitted fit with the default library keeps its label
from 20 clusters. Below 40 clusters an in-sample `LTMLE` with a data-adaptive nuisance learner,
and a cross-fitted one below 20 clusters or with another adaptive learner, is experimental with
its interval shown, as [clusters](inference.md#clusters) explains.

The cluster handling does not depend on the target. The split, the inner groups, the
cluster-summed curve and the status are the same for every target, a
[known policy](#known-stochastic-policies) included. A [modified treatment policy](#modified-treatment-policies-at-a-node)
node is included too. [`IPSI`](#incremental-interventions-over-time) uses the same handling for an odds
tilt.

Two side effects follow from the cross-fitted default. A fit with fewer than 10 clusters warns that
it reduces `n_folds` to the cluster count. 3 clusters take `"few_cluster_plugin"`, and fewer
than 3 take `"no_cluster_variance_plugin"`, which withholds the interval. An estimate below its own floor takes `"few_cluster_estimand_plugin"`, and one without a floor takes `"unmeasured_estimand_plugin"` below 40: each such $t$ interval is shown under the `experimental` label. At few clusters a training fold can lack a first-node
level. The fit then raises `LongitudinalError` after the draw, and the message names the
in-sample fit. A training fold whose followers all hold one outcome value reads that value, as
[a node with no event](#a-node-with-no-event) states.

`tests/unit/test_clustered_cross_fitted_ltmle.py` holds the fast evidence. Each witness has a
mutation control that fails it.

| claim | witness |
| --- | --- |
| every cluster lands in one fold | the fit's split equals the grouped draw. A draw without `cluster=`, or an overriding `_folds`, raises `DataError` before any learner |
| the inner folds are grouped | a recording learner receives the codes of exactly its training rows at every nuisance fit |
| a held-out cluster is unseen | a learner that memorizes a site cannot see its own cluster. Under row-level folds, the flip of a cluster mate moves the prediction |
| the curve is cluster-summed | the variance of every reported and derived estimate equals the cluster-sum variance of its curve to `rel=1e-12`. At 60 clusters of 10 to 70 rows it exceeds the row variance by a factor above 3 |
| the size term is carried | the variance reads $A_c - N_c\hat\psi$, which differs from $A_c$ by more than 10% at unequal sizes |
| every target kind | end of study (static, dynamic, categorical), survival, competing risks with `incidence_total()`, weights with a zero-mass cluster, ratios, RMST and RMTL, at 40 and 21 clusters |
| the floor | the cross-fitted floor of 5 keeps $t_3$ and 4 clusters take `"few_cluster_plugin"`; the in-sample floor is 6. Every other estimate keeps the floor of its design and kind. A fit that reads the point-treatment floor of 10 fails it |

Two registered studies measure the fit, and both publish under `reporting`. The
[clustered cross-fitted study](method-evidence/clustered-cross-fitted-longitudinal-tmle.md) pairs
the fit with R `lmtp` 1.5.4 at 100 clusters of 40 rows. Its four cluster-robust pairs and five
paired comparisons pass. Its band, on the default since band-finite-sample (Mammen multiplier,
logit scale, 10,000 draws), covers 0.939 with a 99% interval of 0.926 to 0.951, inside the
calibration band. The former Rademacher identity-scale band covered 0.933 on the same fits and
was red. The
[few-cluster study](method-evidence/few-cluster-cross-fitted-longitudinal-tmle.md) measures the
$t$ reference at 20 and 30 clusters, and all 8 scored cells pass.

| limit | reason |
| --- | --- |
| no competing-risk study | `make_longitudinal_competing` has no cluster option. The fast tier pins the exact clustered identity for every incidence and for `incidence_total()` |
| no informative-size cell | the size enters no longitudinal study law. `clustered-unequal-cvtmle` measures the row-weighted target for point treatment |
| no bootstrap licence | the `cluster_cross_fit` kind has no study cell |
| the `lmtp` pair at equal sizes only | `ife` aggregates cluster means, which equal cluster sums at equal sizes only |
| 5 to 19 clusters | [`few-cluster-floor-cross-fitted-ltmle`](method-evidence/few-cluster-floor-cross-fitted-ltmle.md) measures every count from 4 for always against never, which passes at each count from 5, so its floor is 5. [`few-cluster-arm-means-cross-fitted-ltmle`](method-evidence/few-cluster-arm-means-cross-fitted-ltmle.md) measures the two static regimen means from 4, and their floor is 5. [`few-cluster-longitudinal-designs`](method-evidence/few-cluster-longitudinal-designs.md) measures the other means and contrasts on 30 panel designs, and [`few-cluster-longitudinal-msm`](method-evidence/few-cluster-longitudinal-msm.md) the working-model coefficients. **Rerun pending** for the lowest counts of those coefficients |

[Discharge to readmission](../examples/discharge-to-readmission.ipynb) fits a clustered
two-decision program at 100 teams, and compares its interval with the fit that leaves `cluster=`
out.

### Replicate-weight designs

A container with `replicates=` (`LongitudinalData.from_frame`, `from_long_panel`,
`from_time_to_event`, or the `LongitudinalTreatment`, `LongPanel` and binned `TimeToEvent`
designs) gives its PSU groups to the fit as clusters for the outer split and the support key.
The variance is the replicate design's, never the cluster rule above.

| part | rule |
| --- | --- |
| linearized (default) | each draw's estimates are stamped with the replicate variance of their stored curves before the median over repeats; contrasts, ratios, restricted means, working-model coefficients and competing-risk totals read the same records |
| refit | in-sample `LTMLE` with parametric roles refits the first draw once per replicate column, on the full fit's split and seed; a refit whose node has no follower under the column's weights, or that raises, withholds the interval of each estimate that reads it (`"replicate_refit_plugin"`) |
| reference and bands | a Student $t$ reference on the design df, whatever the PSU count, so no default band. A working-model coefficient reads the units that decide it when their degrees of freedom are fewer, and its linearized curve is corrected ([replicate weights and the correction](inference.md#leverage-of-a-projection-coefficient)) |
| centring | a linearized fit warns when an estimate's curve mean exceeds the bound its targeting's stopping rule implies |
| folds | whole PSUs, dealt within each stratum under `strata=`; a stratified type (BRR, Fay, JKn) without `strata=`, or a declared split that misses the balance, reads experimental ([cross-fitting by whole PSUs](replicate-weights.md#cross-fitting-by-whole-psus)) |

[Replicate weights](replicate-weights.md#longitudinal-and-survival-fits) gives the derivation,
the conditions and the refusals.

## The sequentially doubly robust estimator

SDR checks treatment levels using the final outcome residual weight at the reported horizon.

`SDR` estimates the same parameters as `LTMLE` with the sequentially doubly robust estimator of
Díaz, Williams, Hoffman and Schenck (2023), Section 5.3. It fits no fluctuation. Each node's
regression fits a transformed outcome, and the estimate is the mean of the first transform. The
estimator is consistent when, at each node, either the mechanism ratio or the regression of the
transform is consistent (Lemma 4). That property is sequential double robustness.

LTMLE does not have it. In `tests/unit/test_sdr_double_robustness.py`, node 1's mechanism and
node 2's regression are both wrong. SDR is exact on that law, and LTMLE is not.

In the [visit-two example](#a-node-with-no-event), the per-regimen SDR estimate keeps
the risk and the risk difference but withholds both intervals. The binary variance
supplement does not cover transformed outcomes. Each regression checks its own target
on positive-weight fitted rows, including within a training fold.

```python
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.datasets import make_longitudinal
from cleverly.longitudinal import SDR

frame, _ = make_longitudinal(n=300, seed=0)
result = SDR(
    {"always": 1, "never": 0},
    reference="never",
    outcome_learner=LogisticRegression(),
    pseudo_learner=LinearRegression(),
    treatment_learner=LogisticRegression(),
    censoring_learner=LogisticRegression(),
    n_folds=1,
    simultaneous=False,
).fit(
    frame,
    outcome="Y",
    treatment=["A1", "A2"],
    baseline=["W1", "W2"],
    time_varying=[[], ["L2"]],
    censoring=["C1", "C2"],
)
print(result.summary())
```

`sdr()` is the one-call form, and `CausalStudy(...).estimate(method="sdr")` routes a
longitudinal functional to the same engine. A point-treatment functional refuses
`method="sdr"`.

### The transform

Write $\pi_t$ for the intervention density at the observed arm. It is 1 at a label or rule node,
$q_t$ at a [known stochastic policy](#known-stochastic-policies) node, and the policy numerator at
a [modified treatment policy](#modified-treatment-policies-at-a-node) node. Write $p_t = g_t c_t$
for the treatment and censoring mechanism at the observed arm on the plan. Write $\check m_t$ for
the node regression. The transformed outcome is Equation (4) of the paper:

$$
\varphi_t = v_t + \sum_{s=t}^{h} W_{t,s} \bigl(Z_s - \check m_s(A_s, H_s)\bigr),
\qquad
W_{t,s} = \frac{\prod_{k=t}^{s} \pi_k}{\operatorname{bound}\bigl(\prod_{k=t}^{s} p_k\bigr)}.
$$

| term | definition |
| --- | --- |
| $v_t$ | the value node $t$ carries: the regression at the plan's arm, or the policy-weighted mean of the per-arm regressions at a policy node |
| $Z_s$ | $v_{s+1}$ composed with the event at node $s$, as the shipped pseudo-outcome composes it. $v_{h+1}$ is the scaled outcome, or 0 at a survival horizon |
| $W_{t,s}$ | the weight of the path from node $t$ to node $s$, on the rows that follow the plan through $s$, and 0 elsewhere |
| node-$t$ regression target | $\varphi_{t+1}$ composed with the node's event for $t < h$, and the outcome at the horizon |
| estimate | the weighted mean of $\varphi_1$ |
| influence curve | $w(\varphi_1 - \hat\psi)$. The standard error is the empirical standard deviation of this curve, the sentence below Theorem 4 |

`_recursion` in
[`longitudinal/sdr.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/longitudinal/sdr.py)
implements the table. `tests/unit/test_sdr_construction.py` compares it with an independent numpy
recursion to `1e-12`, in sample and at five folds.

### Contract

| item | contract |
| --- | --- |
| base result | Díaz, Williams, Hoffman and Schenck (2023), *Journal of the American Statistical Association* 118(542). Equation (4) defines $\varphi_t$. Theorem 2 gives the efficient influence function $\varphi_1 - \theta$. Section 5.3, journal page 854, gives the estimator, Lemma 3, Lemma 4 and Theorem 4 |
| rate condition | $\sum_t \lVert \hat r_t - r_t \rVert\, \lVert \check m_t - \tilde m_t \rVert = o_P(n^{-1/2})$, Theorem 4. Here $\tilde m_t$ is the regression of the estimated transform, not of the true one |
| efficiency | the variance reaches the bound only when every nuisance is consistent, and when $\lVert \varphi_1(\hat\eta) - \varphi_1(\eta) \rVert = o_P(1)$ |
| exact or known ratios | the remainder is 0 for any outcome learner. With the fold-measurable construction below and a GLM regression that converges to a fixed limit, the estimate is asymptotically normal with variance $\operatorname{Var} \varphi_1(r, \bar m)$ |
| bounded ratios | $P\{r_t < c\} = P\{\hat r_t < c\} = 1$ for some $c$. `g_bounds` gives the second |
| consistency without a rate | Lemma 4: at each node, the ratio is consistent or $\lVert \check m_t - \tilde m_t \rVert \to 0$. Lemma 4 gives no interval |
| in sample | `n_folds=1` rests on Donsker-type conditions (Luedtke et al. 2017, condition DC), not on Theorem 4, as for LTMLE |
| no interval claimed | multiply robust intervals. Page 854 states that neither SDR nor TMLE gives them |

The registered [sequentially doubly robust study](method-evidence/sequentially-doubly-robust-estimation.md)
pairs `SDR` with R `lmtp` 1.5.4 (`cf_sdr`) on end-of-study, cross-fitted, survival, modified
treatment policy and stochastic-policy scenarios.

### Cross-fitting

Section 5.3, Step 2 composes a training row's transform from the folds that hold that row out.
`lmtp` reads a training row's ratio from the out-of-fold mechanism. Neither transform is fixed
given the fold's training rows. The proof of Theorem 3 (supplement Section 6) conditions on that
fixed fit. Section 5.4 states that cross-fitting keeps the independences that the proofs of
Theorems 3 and 4 need. `SDR` therefore ships the training-fold recursion.

| part of the fit | rows | what the fit does |
| --- | --- | --- |
| fold mechanism | the training rows of fold $k$ | fit the treatment and censoring mechanism, and read it at every row |
| fold recursion | the training followers of fold $k$ | run the recursion of the transform table, with the fold's own regressions and its own mechanism in each training row's transform |
| held-out transform | the held-out rows of fold $k$ | compute $\varphi_1$ from fold $k$'s regressions and mechanism |
| estimate | every row | average the stitched $\varphi_1$ |

With ratios that do not depend on the fold, such as a known mechanism, the construction equals
`lmtp::cf_sdr`. Rotnitzky, Robins and Babino (2017), Section 5.2.1, leave the rate of an
in-fold transform's regression open. Theorem 4 assumes that rate, as the LTMLE contract assumes
its own. `tests/unit/test_sdr_construction.py` carries two mutation controls. The stitched Step 2
moves the estimate by more than `1e-4`, and so does a training row that reads the out-of-fold
mechanism.

### The interval under heavy cumulative density ratios

Under a modified treatment policy whose cumulative density ratio $\prod_t r_t$ has a heavy tail, the
default Wald interval of `LTMLE` and `SDR` runs short of nominal at sizes the usual studies use. The
cause is the variance estimate, not the estimator. Its relative SD is large, and it is coupled with
the error: a sample that holds none of the rare large-ratio rows reports a small standard error and
also tends to miss.

On the five-node `price_down` plan of `mtp-pricing` at n = 5,000 the identity Wald interval
covers 0.922 to 0.925 overall. In the quarter of samples with the smallest standard
error it covers 0.727 to 0.741
([`mtp-policy-variance`](method-evidence/mtp-policy-variance.md)). The
percentile and BCa intervals do no better: the BCa interval covers 0.908 to 0.923, and the
equal-tailed bootstrap-t at most 0.937 (`tests/diagnostics/fix5_heavy_ratios/probe1.csv`), so
neither is validated for these fits.
Each study gates a Wald reading only at an $n$ of at least twice the tail size of its quantity
(`X39-below-tail-size` in the [roadmap](../roadmap.md)). In that regime the default twins of these
rows pass the 0.90 floor.

**`variance="policy_weighted"`.** The option keeps the estimate and reports the standard error
from $\hat\sigma^2 = \max(\hat\sigma^2_{IC}, \hat\sigma^2_{pw})$. For $k \ge 1$ and integrable $f$, the
change of measure from the observed treatment law $g$ to the intervened law $g^d$ gives

$$
E\left[r_t(A_t, H_t)^k f(A_t, H_t) \mid H_t\right]
  = E\left[r_t(A^d_t, H_t)^{k-1} f(A^d_t, H_t) \mid H_t\right],
$$

with $A^d_t = d_t(A_t, H_t)$ the policy dose. It needs positivity and no invertibility of $d_t$, so
a two-branch map and a map with an atom are covered.

Applied backwards to the efficient influence
curve with residuals $e_t = Q_{t+1}(A^d_{t+1}, H_{t+1}) - Q_t(A_t, H_t)$, it gives
$\sigma^2 = E[b^2] + E[r_1(A^d_1, H_1) S_1(A^d_1, H_1)]$, where $b$ is the baseline term,
$S_\tau = E[e_\tau^2 \mid A_\tau, H_\tau]$ and
$S_t = E[e_t^2 + r_{t+1}(A^d_{t+1}, H_{t+1}) S_{t+1}(A^d_{t+1}, H_{t+1}) \mid A_t, H_t]$. This form
holds when each $e_t$ has conditional mean zero, as at the truth.

$\hat\sigma^2_{pw}$ replaces each
conditional mean by a boosted-tree regression of depth 5, fitted on the observed $(A_t, H_t)$ and
evaluated at the policy dose, with the fit's own $Q$ and $r$. A contrast reads the same recursion
on the product of the two plans' residuals, with one plan's ratio evaluated at the other's
policy dose. For a linear functional $\lambda$ of the levels the
variance is $\max(\lambda^\top \hat\Sigma_{IC} \lambda, \lambda^\top \hat\Sigma_{pw} \lambda)$. A
non-finite or non-positive $\hat\sigma^2_{pw}$ takes the influence-curve value, and
`variance_source` records which one each estimate reports.
When the default interval is on the
range-logit scale, the option keeps that scale and widens the half-width to
$\max(\text{default half-width}, z\,\widehat{SE}_{pw})$ on it; under a Student t reference the
half-width is $\max(t_\nu \widehat{SE}_{IC}, z\,\widehat{SE}_{pw})$, so the degrees of freedom never
apply to the policy-weighted variance.

The guarantee needs no condition on the variance regressions: $\hat\sigma \ge \hat\sigma_{IC}$ in
every sample, so the option's interval contains the default one, and its asymptotic coverage is at
least nominal wherever the default is asymptotically valid. With an exact or known ratio the
remainder is zero for any outcome model. With a learned ratio and a misspecified outcome model, the
estimator gains a ratio-estimation term that neither variance estimates, so the coverage claim
then needs a consistent outcome model. What the maximum buys at finite $n$ is measured, not proved:
$\hat\sigma_{pw}$ reads the large-ratio rows' contribution through every row's policy dose, so it
lifts the standard error in the samples where $\hat\sigma_{IC}$ is too small.

On a `CausalStudy` the option is `variance="policy_weighted"` with `cross_fit=False`, and an unset
`simultaneous` then reads `False`.

The option is refused, before any learner fits, with cross-fitting, `repeats`, clusters, weights,
right-censoring, a survival or repeated outcome, `msm=`, `simultaneous=True`, `n_bootstrap`,
`ratio_trim`, a data-tuned cap, a learned or separable regimen, a treatment held from baseline, or
a node that holds a vector of treatments. On a fit with the option, `covariance()` and `simultaneous_bands()` are refused,
because the fit defines the variance of each linear functional as a maximum, which is not a
covariance matrix. `contrast()`, `ratio()` and a `transform=` read the maximum for their gradient.
`influence_curves` returns the curves, which do not carry the option's variance.

**What it was validated against.** In [`mtp-policy-variance`](method-evidence/mtp-policy-variance.md)
with an exact ratio, the five-visit `price_down` normal intervals read conservative
(SE ratio 1.113 to 1.143, coverage 0.981 to 0.982). The
[reported contrast intervals](method-evidence/mtp-policy-variance.md#reported-intervals-for-policy-contrasts)
are far too long even without a flag. On plan `p4` of law B the normal intervals also
read conservative (SE ratio 1.042 to 1.084, coverage 0.961 to 0.972).
At two pricing visits they read calibrated (SE ratio 0.985 to 1.019).
The support rows `G39.*.tau2`, `G39.*.tau5`, `G10.continuous`
and `G24.mtp.in_sample` license it; at three nodes it stays experimental, because that
configuration was held out for the screen that chose the regressions.

**The `SDR` interval.** At n = 4,000 under plan `p4`, the `p4_sdr` cell of `mtp-boundaries` reads a
standard-error ratio of 0.9412 (99% interval 0.9087 to 0.9764) and coverage of 0.9347 with a
pseudo-outcome learner that projects onto [0, 1]; the re-run in `mtp-policy-variance` reads 0.952
(0.924 to 0.983) and 0.939. The `LTMLE` cell of the same plan reads 0.9569. The shortfall grows
when the pseudo-outcome regression is not projected. On 240 paired draws a projected rich basis
gives an SE ratio of 0.982 and coverage of 0.950, and the same basis unprojected gives 0.799 and
0.904 (`tests/diagnostics/fix5_heavy_ratios/probe4.csv`). The default `SuperLearner` pseudo learner
covers 0.940 (99% interval 0.920 to 0.956) over 1,200 draws. With the same learner,
the policy-weighted normal interval covers 0.967.

**Scale policies on the classifier route.** The variance is the fitted influence curve's, and
that curve is first order in the fitted ratio's error. A scale policy's ratio rises steeply just
below its cap, so a classifier whose ratio is shrunk there reports a narrow interval. In
[`mtp-density-tails`](method-evidence/mtp-density-tails.md) the registered classifier's SE ratio
is 0.955 to 0.972 at n = 2,000. These intervals are labelled `experimental`, a limit of the
route. The default ratio library is not gated or labelled by any study.

### Choices that differ from LTMLE

| choice | `SDR` | reason |
| --- | --- | --- |
| fluctuation | none. `alpha=`, `max_iter=`, `tol=`, `stopping=`, `step_bound=`, `step_search=` and `iterate=` raise `MethodConfigurationError` with code `invalid_declaration` | the transform replaces the targeting step, so no stopping rule, step bound or iterate exists |
| regression clip | none. The default `pseudo_learner` is `SuperLearner(task="regression", clip=None)` | a transform can leave $[0, 1]$, and `lmtp` predicts it unbounded. A clipping pseudo learner is accepted and moves the estimate away from `lmtp_sdr` (`tests/unit/test_sdr_bounds_and_clipping.py`) |
| `g_bounds=` | bounds each partial path probability $\prod_{k=t}^{s} p_k$ | at $t = 1$ this is the cumulative product that LTMLE divides by, equal to rounding. Where a bound binds, the bounded weight is a misspecified ratio on that path, and no SDR property is claimed there. `diagnostics.support()` reports the binding share per node, over the paths that the estimate reads. A cross-fitted fit counts the held-out rows of each fold |
| a level outside the outcome range | reported as computed, with `ParameterSpaceWarning` | an average of transforms can leave $[0, 1]$, or $[q_\text{lo}, q_\text{hi}]$ on a continuous outcome (page 854) |
| `ratio()` of such a level | `CapabilityError` on the log scale for a level at or below 0, and on the odds scale outside $(0, 1)$ | the scale is undefined there. The difference scale stays available |
| `msm=` | the identity link always. A logit or log link when its projection converges, and `CapabilityError` otherwise | a transform mean outside the link's range has no finite solution |
| full-refit bootstrap | runs. The percentile interval reads `experimental`. The BCa interval (`bootstrap_interval="bca"`) is `supported` on a single-fold fit that matches a `G46.sdr` row ([long-horizon SDR study](method-evidence/long-horizon-sequentially-doubly-robust-estimation.md)) and `experimental` otherwise | no row lists the percentile interval; the long-horizon SDR study gates BCa |
| score equations | `diagnostics.score_equations()` is `not_applicable` | no node fits a fluctuation |

Clusters, observation weights, survival, competing risks, known policies, modified treatment
policies, contrasts, simultaneous bands and the truncation replay behave as they do for LTMLE.
Each composition reuses the step that the LTMLE contract states. `tests/unit/test_sdr_e2e.py`
runs each one end to end.

### SDR on a repeated outcome

`SDR` accepts `outcome=Repeated(["Y1", "Y2", "Y3"])`. The fit reports one mean per plan and horizon,
named `ey_regimen[always @ t=2]`, and the contrasts `ate_regimen[always vs never @ t=2]`. Each
horizon $h$ is the end-of-study fit of the panel truncated after node $h$, with $Y_h$ as the
outcome and each earlier $Y_s$ as a covariate of node $s + 1$. In a `CausalStudy`,
`RegimeMean(..., horizons=[1, 3])` with `method="sdr"` takes the same horizons. The
[weekly outcomes tutorial](../examples/weekly-outcomes.ipynb) fits the cross-fitted form beside
LTMLE.

The transform of the [section "The transform"](#the-transform) runs over the nodes $t, \ldots, h$ only. The
seed $v_{h+1}$ is the scaled $Y_h$ on the rows uncensored through $h$. So $\varphi_1$ at horizon $h$
is Equation (4) of the paper on the prefix. A node after $h$ enters no weight and no regression.

| source | statement | code | witness |
| --- | --- | --- | --- |
| Equation (4) | $\varphi_t = v_t + \sum_{s=t}^{h} W_{t,s}(Z_s - \check m_s)$ | `sdr._recursion`, `seed_carried(horizon=h)` | E1 compares the fitted curve with the complex-step Gateaux derivative. E3 compares it with an independent transform |
| Lemma 4 | the estimate at horizon $h$ is consistent when, at each node $t \le h$, the ratio or the sequential regression is consistent | the regression of each node fits $\varphi_{t+1}$, not the plug-in | E2b, with the mutation control NS that regresses on the plug-in |
| Theorem 4 | asymptotic linearity with the efficient influence function, when the products of the ratio and regression errors are $o_P(n^{-1/2})$ | per-cell Wald interval, multiplier band over the stacked curves | E1 and E8 |

**Sequential double robustness.** The tests run on two exact laws with $T = 2$ in
`tests/discrete_law_repeated.py`. The law has a non-absorbing outcome, so $Y_2 = 0$ can follow
$Y_1 = 1$. The sample realises the law exactly, so a saturated fit holds the exact nuisances.

| witness | fit | result on the binary law at $h = 2$ |
| --- | --- | --- |
| E1 | saturated regressions, estimated mechanisms | the estimate equals the g-formula and the curve equals its Gateaux derivative, to $10^{-11}$ |
| E2 | regressions on $W$ alone, mechanisms declared with `treatment_probabilities=` and `censoring_probabilities=` | the estimate equals the truth to $10^{-12}$. The plug-in of the same regressions misses by +0.1141 (`never`), −0.1050 (`always`) and −0.0024 (`treat_if_high`) |
| E3 | the fit of E2 | the curve equals the law-side transform $\varphi_1 - \hat\psi$ at every plan and horizon. It is not the efficient curve |
| E2b | node-2 regression on $W$ alone with the true ratio. Node-1 regression saturated in $W$, with an intercept treatment mechanism and a censoring mechanism on $A_1$ alone | the estimate equals the truth. The estimator that regresses node 1 on the plug-in $\check m_2$ misses by −0.0016 (`never`), −0.0018 (`always`) and −0.0014 (`treat_if_high`) |
| E8 | the default band | the critical value equals the multiplier band over the stacked curves, and the correlation between the horizons of one plan is not zero |

At $h = 1$ the regression on $W$ is saturated, so the plug-in gap is zero by construction. E3
carries that horizon. On the `T2_BINARY` law (`BINARY` in `tests/discrete_law_repeated.py`),
scaling the correction by 0.9 at every node moves the E2 estimate by +0.0114, −0.0105 and −0.0002. Replacing the censoring factor of the ratio by one moves it by +0.0883,
−0.0849 and +0.0011. Both faults move the curve of every plan and horizon, by at least 0.13 and
0.33.

**The band.** The default `simultaneous=True` band covers every plan, every horizon and every
contrast. It is the multiplier band over the stacked influence curves.

| claim | condition |
| --- | --- |
| $\sqrt{n}(\hat\theta - \theta)$ is jointly normal | Theorem 4 at every plan and horizon, and positivity. The dimension is fixed, so the Cramér–Wold device applies |
| the multiplier critical value is consistent | the stacked curves estimate their covariance consistently |
| the horizons are dependent | the horizons share units and mechanisms, so the band uses the joint covariance. E8 rebuilds the critical value from the stacked curves with the library's own `simultaneous_bands`, so it checks the stacked-curve input and not the multiplier algorithm |
| maximum-likelihood mechanisms in a correctly specified parametric model, no binding `g_bounds`, and an inconsistent regression | the Wald interval is conservative, not calibrated. The default `SuperLearner` mechanisms do not meet these conditions. The influence function of $\hat\psi$ is $\varphi(\bar m, r)$ minus its projection on the mechanism scores. The Wald variance reads $\operatorname{Var}\varphi(\bar m, r)$, which is at least the true variance. This is the projection argument for a doubly robust estimator with maximum-likelihood mechanisms |
| sequential double robustness alone | the estimate is consistent (Lemma 4). The stacked curve is not the influence function of $\hat\psi$, so no interval claim |

The registered study [SDR on a repeated outcome](method-evidence/repeated-outcome-sdr.md)
measures the coverage of this curve. In its 28 positive interval cells, the coverage intervals span
0.9357 to 0.9549 and the SE-ratio intervals span 0.9459 to 1.0169. The study pairs with R `lmtp`
1.5.4 on the same draws, and the paired estimates agree to 1.2e-15. The exact-law witnesses E1 to E3, E2b
and E8, and the mutation controls in `tests/unit/test_repeated_outcome_sdr_mutations.py`,
stand behind the point estimate and the curve.

## Incremental interventions over time

For `IPSI`, a fixed regimen compared with a tilt can have a
[constant node](#a-node-with-no-event) even when the tilted regimen has none.
Only fitted rows with positive observation weight count. The affected regimen and its
contrast keep their estimates and withhold their intervals.

An incremental intervention multiplies each unit's odds of treatment by a fixed $\delta$ at each
node. With more than two levels at a node it multiplies the odds of each level by that level's
factor. It shifts the treatment mechanism and does not assign an arm. Every unit at risk stays in
the plan, so the estimand needs no treatment positivity at a tilt node. A static plan such as
"always treat" needs positivity wherever it puts mass.

`IPSI` in `cleverly.longitudinal` fits this estimand on a `LongitudinalData` panel. A node with
two levels takes a scalar $\delta$, which multiplies the odds of the larger of the node's two
sorted codes. A node with more levels takes one factor per level. `IPSI` implements the one-step
estimator of Kennedy (2019), Algorithm 1. It adds the dropout weights of Kim, Kennedy and Naimi
(2021), Appendix A, Algorithm 1. It is not a TMLE, and it fits no fluctuation.

| your situation | what `IPSI` gives | what it costs |
| --- | --- | --- |
| some histories almost never receive one arm | a plan mean with no treatment positivity at a tilt node | the treatment mechanism must be consistent at every tilt node, because the estimator is not doubly robust |
| you want a dose-response in the odds of treatment | one plan per $\delta$, with contrasts and a simultaneous band over the declared plans | the band covers the declared plans, not a continuum of $\delta$ |
| units drop out | the dropout weights of Kim et al. (2021) | a censoring model per node, and positivity of remaining under observation |
| the plan mixes a tilt with label, rule or known-policy nodes | one recursion that covers every node kind | positivity at each label and rule node |

`IPSI` is Kennedy's odds tilt. `lmtp::ipsi` is a risk-ratio tilt, which this package fits as
`RiskRatioTilt` with `LTMLE` or `SDR`. Its study fits $\delta = 0.25$ alone, so on its row
`G10.rr_tilt` an estimate at another $\delta$, apart from 1, which changes nothing, reads `experimental`
([which estimates a support row covers](#which-estimates-a-support-row-covers)). A $\delta$ above 1
moves the untreated instead, so it also takes a condition of its own on the fit (X157-F10). The point-treatment odds tilt is
[`TMLE(incremental=...)`](point-treatment-tmle.md#incremental-propensity-score-interventions).
Implementation:
[`longitudinal/ipsi.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/longitudinal/ipsi.py)
holds the recursion, and the `IPSI` class is in
[`longitudinal/estimator.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/longitudinal/estimator.py).

### The incremental estimand

Write $\pi_t(a \mid H_t) = P(A_t = a \mid H_t)$ for the treatment mechanism at node $t$ among
the units at risk. A tilt node with levels $a = 1, \ldots, K_t$ and factors $\delta_{t,a} > 0$
draws the arm from the exponential tilt

$$
q_t(a \mid H_t) = \frac{\delta_{t,a}\, \pi_t(a \mid H_t)}{D_t(H_t)},
\qquad D_t(H_t) = \sum_b \delta_{t,b}\, \pi_t(b \mid H_t).
$$

Multiplying every factor of a node by one constant changes nothing, so a node has $K_t - 1$ free
parameters. With two levels and $(\delta_{t,0}, \delta_{t,1}) = (1, \delta_t)$ the formula is
Equation (1) of Kennedy (2019):
$q_t(1 \mid H_t) = \delta_t \pi_t / (\delta_t \pi_t + 1 - \pi_t)$.

The target $\psi$ is the mean outcome when every node follows its plan. Theorem 1 of Kennedy
(2019) identifies it under consistency and sequential exchangeability (Assumptions 1 and 2). It
needs no positivity, for each $\delta_{t,a}$ in a compact subset of $(0, \infty)$. The
finite partition of the treatment into $K_t$ levels changes no step of the proof.

Under dropout, Theorem 3.1 of Kim et al. (2021) adds missing at random given the history
(Assumption A2-M). It also adds dropout positivity (Assumption A3). Then $\psi$ is the plan mean
with dropout prevented. At $\delta = 1$ it is the natural course with dropout prevented, not the observed mean.

| plan | how to declare it |
| --- | --- |
| one $\delta$ at every node | `IPSI([Incremental(0.5), Incremental(1.0), Incremental(2.0)])`. Each `Incremental` is one plan, and its `name` is the label |
| one $\delta_t$ per node | `DynamicRegimen("ramp", (Incremental(1.5), Incremental(2.0)))` |
| one factor per level at a node with three or more levels | `Incremental({"high": 2.0, "low": 0.5})`. A level that the mapping does not name keeps the factor 1 |
| a tilt beside label, rule or known-policy nodes | `DynamicRegimen("tilt then stop", (Incremental(2.0), 0))` |
| a plan with no tilt node | a static or dynamic plan, so a tilt can be contrasted with it on one fit |

One `Incremental` applies to every node of its plan. The fit resolves its keys against the levels
of each node in turn. A key that is not a level of some node meets the key refusal at that node.
A scalar declaration at a node with other than two levels meets the scalar refusal at that node.
Both refusals run before any learner. A vector node whose components are all categorical is one
categorical node over its observed tuples, and its keys are the tuples.

`reference=` must name one of the declared plans. List `Incremental(1.0)` to contrast each plan
with the natural course. The parameter names are the longitudinal ones, such as
`ey_regimen[odds x2]` and `ate_regimen[odds x2 vs natural course]`.

A mean of a non-absorbing outcome $Y_t$ under a tilt is the end-of-study estimand on the panel
truncated after node $t$. `IPSI` fits it with `outcome=Repeated([...])`
([below](#ipsi-on-a-repeated-outcome)).

### The tilt recursion and its influence function

Each node regression $m_t(H_t, A_t)$ fits the target $Z_{t+1}$ on the rows at risk and under
observation through $t$. The node carries the tilted mean of its per-arm predictions,
$\bar m_t = \sum_a q_t(a \mid H_t)\, m_t(H_t, a)$. That is Remark 2 of Kennedy (2019). The
recursion runs from the horizon $h$ back to node 1.

| quantity | definition |
| --- | --- |
| $Z_{h+1}$ | the outcome, or the event indicator at a survival horizon |
| $Z_{t+1}$, survival | $Y_t + (1 - Y_t)\,\bar m_{t+1}$. A competing-risk fit uses one cause's indicator and the all-cause survival factor |
| tilt factor $r_t$ | $\delta_{t,A_t} / D_t$. With two levels it is $(\delta_t A_t + 1 - A_t)/(\delta_t \pi_t + 1 - \pi_t)$. The fit never computes it as $q_t / \pi_t$ |
| label, rule or policy factor | the plan's density at the observed arm over the treatment mechanism |
| censoring factor | $1\{C_t = 1\}/\omega_t$, with $\omega_t$ the probability of remaining under observation |
| weight $W_t$ | the product of every node factor through $t$, and 0 off the rows that follow the plan through $t$. $W_0 = 1$ |

The uncentred efficient influence function at the fitted nuisances is

$$
\varphi = \bar m_1(H_1) + \sum_{t=1}^{h} W_t \{Z_{t+1} - m_t(H_t, A_t)\}
  + \sum_{t \in \text{tilt}} W_{t-1}\, \frac{\delta_{t,A_t}}{D_t}\,
    \{m_t(H_t, A_t) - \bar m_t(H_t)\}.
$$

The form follows Kennedy (2019), Theorem 2 and Appendix Lemmas 2 to 4. Kim et al. (2021),
Theorem 4.1, adds the censoring factors. The last sum is the *mechanism term*. It exists because
$q_t$ reads $\pi_t$. A known policy has no such term, and a label or rule node has none.

Only Lemma 4 changes with the number of levels. The chain rule through $\pi_t$ gives the
influence function of $q_t(a \mid h)$ as
$\{1\{H_t = h\}/p(h)\}(\delta_{t,A_t}/D_t)(1\{A_t = a\} - q_t(a \mid h))$.
The sum of this function against $m_t(H_t, a)$ is the mechanism term above. With two levels the term
is $\delta_t \{m_t(H_t, 1) - m_t(H_t, 0)\}(A_t - \pi_t)/(\delta_t \pi_t + 1 - \pi_t)^2$, which is
Kennedy's Lemma 4. A node with two levels runs this binary arithmetic with
$\delta_t = \delta_{t,1}/\delta_{t,0}$, so its results are bit-identical to the results before the
categorical change. The factor $\delta_{t,A_t}/D_t$ and the term are unchanged when every
$\delta_{t,a}$ is multiplied by one constant.

**The remainder is a product.** Kennedy's telescoped sum has one term per node. Each term carries
$(\hat\pi_t - \pi_t)$ through $\hat D_t - D_t = \sum_b \delta_{t,b}(\hat\pi_{t,b} - \pi_{t,b})$, as in the
[point-treatment remainder](point-treatment-tmle.md#incremental-propensity-score-interventions).
No term is linear in one nuisance's error, so the construction exposes no linear remainder. Under
dropout the remainder also holds products of the form
$\lVert \hat\omega_t - \omega_t \rVert\, \lVert \hat m_t - m_t \rVert$ (Kim et al. 2021,
Theorem 5.1). The mechanism term carries $W_{t-1}$, which holds the censoring factors, so a
fit that drops them from $W_{t-1}$ changes the curve.

The rate condition has the form of Kennedy (2019), Theorem 3, with the norm taken over the
levels of each node:
$\lVert \hat\pi_t - \pi_t \rVert\,(\lVert \hat m_s - m_s \rVert + \lVert \hat\pi_s - \pi_s \rVert) = o_P(n^{-1/2})$
for every $s \ge t$. Under dropout, the Kim et al. (2021) Theorem 5.1 products must also be
$o_P(n^{-1/2})$. The point-treatment page gives the one-node form in its verdict row (ae).

The estimate is the weighted mean $\hat\psi = \sum_i w_i \varphi_i / \sum_i w_i$. The influence
curve is $w_i(\varphi_i - \hat\psi)$, summed within a cluster under `id=`. The standard error is
the empirical standard deviation of that curve, as in Kennedy (2019), Theorem 3.

`tests/unit/test_categorical_ipsi_exact.py` makes the same comparison on three-level nodes, on the
law of `tests/discrete_law_longitudinal_categorical_incremental.py`. The cases are the censored
law, the same law without dropout, a survival law and a competing-risk law. Each law has a tilt at
one node, at both nodes with different factors, and beside a label node.

The module asserts at import that no term can vanish unnoticed. Each mechanism term holds at least
a twentieth of the curve's variance on the censored laws and a fiftieth on the survival and
competing-risk laws. The complete-case functional differs from the parameter by more than $0.01$.

`tests/unit/test_categorical_ipsi_longhand.py` matches the cross-fitted engine to an independent
numpy longhand to $10^{-12}$, with a non-saturated multinomial logistic mechanism.
`tests/unit/test_categorical_ipsi_mutations.py` breaks one line at a time and requires a witness
to fail by more than $10^{-4}$ in a value. A mutation that raises an error does not count.
`tests/unit/test_categorical_ipsi_exact.py` also checks that integer weights equal row
duplication, that `id=` changes only the variance, that five exact copies as five folds give the
exact cross-fitted fit, and that a bootstrap replicate equals the fit on the resampled rows.
This is Python property evidence. No registered study covers a three-level node yet.

`tests/unit/test_ipsi_exact_laws.py` compares each estimate with the g-formula of
`tests/discrete_law_longitudinal_ipsi.py` to $10^{-12}$. It compares each curve with the
complex-step Gateaux derivative to $10^{-10}$. The oracle reads $\pi_t$ off the perturbed law, so
its derivative holds the mechanism term without being told. The cases are a censored two-node law,
a three-node law with a tilt at every node, survival, competing risks and a no-positivity law.
On two of these laws each mechanism term holds at least a tenth of the curve's variance.
`tests/unit/test_ipsi_construction.py` matches $\varphi$ to transcriptions of `npcausal` `ipsi.R`
and of Kim et al. (2021), Algorithm 1, to $10^{-12}$.

### Cross-fitting the tilt recursion

Kennedy (2019), Algorithm 1, constructs every nuisance "using only $D_0$", the training rows. A
training row's target is therefore built from the fold's own predictions. `IPSI` ships this
training-fold recursion.

| part of the fit | rows | what the fit does |
| --- | --- | --- |
| fold mechanism | the training rows of fold $k$ | fit the treatment and censoring mechanisms, and read them at every row |
| fold recursion | the training rows of fold $k$ | run the backward recursion, with the fold's own regressions and mechanism in each training target |
| held-out curve | the held-out rows of fold $k$ | compute $\varphi$ from fold $k$'s regressions and mechanism |
| estimate | every row | the weighted mean of the stitched $\varphi$ |

Algorithm 1 averages the $K$ fold means, and so does estimator (6) of Kim et al. (2021). The
package pools every row, $P_n \varphi(Z;
\hat\eta_{-S})$, which is the form of Theorem 3 and of `npcausal` `ipsi.R` line 208. The two
differ by $\sum_k (n_k/n - 1/K) P_n^k \varphi$, which is 0 at equal fold sizes. Whole-cluster
folds under `id=` can be unequal.

`n_folds=1` fits every nuisance in sample. That is Algorithm 2 of Kennedy (2019), Appendix 8.3,
which needs Donsker-type conditions. The default is `n_folds=10`.
`tests/unit/test_ipsi_construction.py` compares the cross-fitted engine with an independent
scikit-learn longhand to $10^{-12}$. Two rejected constructions move the estimate by more than
$10^{-4}$: a stitched training target, and the average of fold means on unequal folds.

### IPSI on a repeated outcome

`IPSI` accepts `outcome=Repeated(["Y1", "Y2", "Y3"])`. The fit reports one mean per tilt and horizon,
named `ey_regimen[odds x2 @ t=2]`, and the contrasts `ate_regimen[odds x2 vs natural course @ t=2]`.
Each horizon $h$ is the end-of-study fit of the panel truncated after node $h$, with $Y_h$ as the
outcome and each earlier $Y_s$ as a covariate of node $s + 1$. `IncrementalMean(horizons=[1, 3])`
and `IncrementalEffect(horizons=[1, 3])` take the same horizons in a `CausalStudy`. The
[weekly outcomes tutorial](../examples/weekly-outcomes.ipynb) fits the in-sample form with
$\delta = 2$ against the natural course.

The parameter is $\psi_h(\delta) = E[Y_h^{Q(\delta)}]$. The plan $Q(\delta)$ draws $A_t$ from
$q_t(1 \mid H_t)$ at every $t \le h$ and prevents dropout. Theorem 3.1 of Kim et al. (2021) at
$t = h$ identifies it under consistency, exchangeability with dropout missing at random
(Assumption A2-M), and dropout positivity (Assumption A3). A tilt needs no treatment
positivity for $\delta \in (0, \infty)$.

| source (arXiv v3) | statement | code | witness |
| --- | --- | --- | --- |
| Theorem 3.1 | $\psi_t(\delta)$ is an integral of $E[Y_t \mid H_t, A_t, R_{t+1} = 1]$ over the tilted arms | `tilt_propensities`, `ipsi._recursion`, `seed_carried(horizon=h)` | E4 compares the cell form with forward composition. E5 compares the fit with it |
| Theorem 4.1 | the uncentered influence function, summed over $s \le t$ | `ipsi._weights`, `ipsi._recursion` | E5 compares the fitted curve with the complex-step Gateaux derivative on an exact law |
| Theorem 5.1 | a Gaussian process over $(\delta, t)$ under conditions 1 to 4 | per-cell Wald interval, multiplier band over the stacked curves | E8 |

Kim's $X_t$ is $L_t$ here, and $R_{t+1}$ is $C_t$. The arXiv v3 text has four typographical
errors that this page and the code follow in their intended form: `Algorithm 1, step 4b` indexes
$\omega_s$ where it means $\omega_t$. Condition 3 of Theorem 5.1 lacks two minus signs. The
conclusion of Theorem 5.1 divides by $n$ where it means $\sqrt{n}$. The pointwise interval of
Section 5.2 prints $\hat\sigma^2$ where it means $\hat\sigma$.

**Single robustness.** `IPSI` is consistent when $\pi$ and $\omega$ are consistent, whatever $m$
is. It is not doubly robust. The tests below run on two exact laws with $T = 2$ in
`tests/discrete_law_repeated.py`. The law has a non-absorbing outcome, so $Y_2 = 0$ can follow
$Y_1 = 1$.

| witness | fit | result on the binary law at $h = 2$ |
| --- | --- | --- |
| E5 | saturated $m$, estimated $\pi$ and $\omega$ | the estimate equals the tilt functional, and the curve equals its Gateaux derivative, to $10^{-11}$ |
| E6 | $m$ on $W$ and the arm, estimated $\pi$ and $\omega$ | the estimate equals the truth. The plug-in of that $m$ misses by +0.0471 ($\delta = 0.5$) and −0.0293 ($\delta = 2$) |
| E6, known $\pi$ | the same, with `treatment_probabilities=` | the mechanism term is zero, and the estimate equals the truth |
| E7 | saturated $m$, $\pi$ and $\omega$ on $W$ alone | the estimate misses by +0.0008 ($\delta = 0.5$) and −0.0009 ($\delta = 2$). With $\pi$ on $W$ alone it misses by +0.0015 and −0.0003. With $\omega$ on $W$ alone it is exact |

The E7 bias is small, and no sampled family can power it at the studied sizes. The exact law
records it. `tests/unit/test_repeated_law_values.py` pins the same claim on the three-node law of
the study: a saturated $m$ with $\pi$ and $\omega$ on $W$ alone misses by +0.0028 at
$\delta = 0.5$ and $h = 3$.

**Dropout.** The censoring factor $1\{C_t = 1\}/\omega_t$ enters every weight $W_t$ up to $h$. With
a consistent $m$ the estimate does not read $\omega$, but the curve does. Replacing $1/\omega_t$
by one leaves the E5 estimate and moves its curve by at least 0.5 at every tilted cell, with $\delta = 1$ included. With a wrong $m$
it moves the estimate (E6): by +0.0413 ($\delta = 0.5$) and −0.0235 ($\delta = 2$) on the
binary law at $h = 2$.

**The band.** The default `simultaneous=True` band covers every declared $\delta$ and horizon, and
every contrast against the reference. It is the multiplier band over the stacked influence
curves.

| claim | condition |
| --- | --- |
| $\sqrt{n}(\hat\theta - \theta)$ is jointly normal | Kim conditions 1 to 4 at every declared $(\delta, h)$. The dimension is fixed, so the Cramér–Wold device applies. This is Theorem 5.1 restricted to a finite grid |
| the multiplier critical value is consistent | the stacked curves estimate their covariance consistently |
| the horizons are dependent | the horizons share units and mechanisms, so the band uses the joint covariance. E8 requires a nonzero correlation between the horizons of one tilt and rebuilds the critical value from the stacked curves |
| no band over a continuum of $\delta$ | the band covers the declared grid. It does not cover the points between the nodes of the grid |
| an inconsistent $m$ | no interval claim. The product $(\hat\pi - \pi)(\hat m - m)$ is first order, so the curve is not the influence function. $\psi(\delta)$ depends on $\pi$, so the projection argument of a doubly robust estimator does not apply |

The [registered study](method-evidence/repeated-outcome-ipsi.md) measures the coverage of this
curve on one three-node law. With $n$ = 8,000 in sample, the coverage of the 15 reported
parameters lies between 0.945 and 0.955, and the default band covers them jointly at 0.949. The
interval at $(\delta, h)$ is an asymptotic statement under the conditions above. The exact-law witnesses E4 to E8 and the
mutation controls in `tests/unit/test_repeated_outcome_ipsi_mutations.py` stand behind the point
estimate and the curve.

### The IPSI contract

IPSI checks treatment levels with its own residual weights unless all tilts through that horizon preserve the observed course.

| item | contract |
| --- | --- |
| base result, complete data | Kennedy (2019): Equation (1), Theorem 1, Theorem 2, Remark 2, Algorithm 1, Theorem 3 and Theorem 4 |
| base result, dropout | Kim, Kennedy and Naimi (2021): Theorem 3.1, Theorem 4.1, estimator (6), Theorem 5.1 and Appendix A, Algorithm 1. Appendix F, Lemmas F.2 to F.5, proves the Lemma 2 to 4 statements that Kennedy (2019) leaves unproved |
| rate condition | $\sup_\delta \bigl(\lVert \hat m_t - m_t \rVert + \lVert \hat\pi_t - \pi_t \rVert\bigr) \lVert \hat\pi_s - \pi_s \rVert = o_P(n^{-1/2})$ over the node pairs of Theorem 3, condition 4. Under dropout, Kim et al. (2021), Theorem 5.1, adds the $\lVert \hat\omega_t - \omega_t \rVert$ terms |
| other conditions | each $\delta_t$ in a compact subset of $(0, \infty)$; bounded $m_t$ and $\hat m_t$; consistency of $\varphi(\hat\eta)$ and of the variance (Theorem 3, conditions 1 to 3) |
| positivity | none at a tilt node. Positivity at each label and rule node, and dropout positivity (Kim et al. 2021, Assumption A3) |
| not doubly robust | every product in the rate condition holds a mechanism error, so the mechanism must be consistent at every tilt node (Kennedy 2019, Section 3.3) |
| in sample | `n_folds=1` rests on Donsker-type conditions (Algorithm 2), not on the sample-splitting argument of Theorem 3 |

`tests/unit/test_ipsi_exact_laws.py` witnesses the missing double robustness. With an exact
mechanism, a constant regression leaves no error. With an exact regression and a constant
mechanism, each tilt plan misses its truth by more than $10^{-3}$. A static plan on the same fit
stays exact to $10^{-12}$. The Taylor remainder along a path is second order and nonzero.

### IPSI compositions

| composition | behaviour | evidence |
| --- | --- | --- |
| censoring | the censoring factor enters every $W_t$. `g_bounds` bounds the cumulative censoring, label, rule and policy product | the censored exact laws; the Kim et al. (2021) transcription |
| survival horizons | one backward pass per horizon, with the survival target above | the survival exact law |
| competing risks | one cause at a time, with the all-cause survival factor | the competing exact law |
| observation weights | every regression and mechanism is weighted, and the estimate is the weighted mean of $\varphi$ | the weighted exact law. A second test shows that the weights move $\pi_t$ by more than 0.05 |
| clusters, `id=` | whole-cluster folds and a cluster-summed curve. The default longitudinal floor applies, not the lower floors of `LTMLE` ([few clusters](inference.md#few-clusters)): from 3 to 19 clusters the fit takes `"few_cluster_plugin"` and shows an `experimental` $t$ interval, and below 3 it takes `"no_cluster_variance_plugin"`, which withholds the interval | `tests/unit/test_ipsi_e2e.py` at 19 and 20 clusters |
| contrasts and bands | a fixed-dimension stack of the plan and horizon curves. The multiplier band covers the declared plans and horizons | `tests/unit/test_ipsi_e2e.py` |
| `msm=` | each cell's $\varphi$ is projected onto the working model. The identity link is supported. A logit or log link is accepted only when its projection converges | the exact-law projection linear in $\log\delta$; the logit refusal in `tests/unit/test_ipsi_e2e.py` |
| known treatment mechanism | `treatment_probabilities=` on `fit` declares $\pi_t$ for every level of the node. The tilt is then a known policy, and the curve has no mechanism term (Kennedy 2019, Section 3.3) | the known-mechanism exact law; for three levels, `tests/unit/test_categorical_ipsi_declaration.py` |
| `CausalStudy` | `IncrementalMean` and `IncrementalEffect` on a `LongitudinalTreatment` design list `ipsi` as available. `tmle` and `sdr` list the reasons below | `tests/unit/test_ipsi_e2e.py` |

`LTMLE` also fits a tilt when every tilt node has a declared treatment mechanism. It translates
each tilt node to a known stochastic policy, which divides by the bounded mechanism. It reads the
whole declared matrix, one column per level, so a node with three levels is translated too and
equals the hand-built known `Stochastic` regimen to $10^{-12}$. Where
`g_bounds` moves that mechanism, `LTMLE` refuses the fit before any learner. `IPSI` keeps the
cancelled tilt factor and needs no such bound.

### IPSI choices that differ from LTMLE

| choice | `IPSI` | reason |
| --- | --- | --- |
| fluctuation | none. `alpha=`, `max_iter=`, `tol=`, `stopping=`, `step_bound=`, `step_search=`, `iterate=`, `targeting=` and `fluctuation=` raise `MethodConfigurationError` with code `invalid_declaration` | the estimator averages the influence function at the fitted nuisances |
| `g_bounds=` | bounds the cumulative censoring, label, rule and policy product. The tilt product multiplies in after the bound | the tilt factor lies in $[\min_a \delta_{t,a} / \max_a \delta_{t,a},\ \max_a \delta_{t,a} / \min_a \delta_{t,a}]$ and divides by no mechanism. With two levels this is $[\min(\delta, 1/\delta), \max(\delta, 1/\delta)]$ |
| regression clip | none. The default `pseudo_learner` is a regression Super Learner with `clip=None` | `npcausal` predicts the targets unbounded |
| a level outside the outcome range | reported as computed, with `ParameterSpaceWarning` | an average of $\varphi$ can leave $[0, 1]$, or the `q_bounds` range of a continuous outcome |
| `ratio()` of such a level | `CapabilityError` on the log scale at or below 0, and on the odds or logit scale outside $(0, 1)$ | the scale is undefined there. The difference scale stays available |
| full-refit bootstrap | runs, and reports the percentile interval, or the BCa interval with `bootstrap_interval="bca"`, under the `experimental` label | no registered study measures it |
| `truncation_curve()` | replays the bounded factors only | the tilt factor has no bound to sweep |
| score equations | `diagnostics.score_equations()` is `not_applicable` | no node fits a fluctuation |
| diagnostics | `diagnostics.support()` reports each tilt node's factor range, the mechanism term's share of the curve variance, and the share of rows where some level has $\hat\pi_t$ at exactly 0 | a tilt needs no positivity, so a degenerate $\hat\pi_t$ is reported and not warned. With two levels the share counts $\hat\pi_t$ at exactly 0 or 1 |

A survival risk curve from this estimator can be non-monotone across horizons. Each horizon is its
own one-step average. The hazard model and the isotonic projection are `LTMLE` settings, and
`IPSIMethod` refuses them ([H12](scope-and-refusals.md#hazard-and-isotonic-survival-refusals)).

### IPSI refusals

| refusal | message source |
| --- | --- |
| `LTMLE` with an estimated mechanism at a tilt node, or `LTMLE(incremental=...)` | `LTMLE_TILT_REFUSAL` in `cleverly.methods` |
| `SDR` with a tilt node | `SDR_TILT_REFUSAL` in `cleverly.methods` |
| a scalar `Incremental` at a node with other than two levels | the scalar refusal of `Incremental.factors`, which names the node and shows a mapping. Reason `invalid_declaration` |
| an `Incremental` key that is not a level of a node | the key refusal of `Incremental.factors`, which names the key, the node and its levels. Reason `invalid_declaration` |
| an `IPSI` plan with a modified treatment policy or a `RiskRatioTilt` node | `tilt_mix_message` in `longitudinal/regimen.py` |
| an odds tilt at a continuous node, on `IPSI`, `LTMLE` or `SDR` | `tilt_continuous_message` in `longitudinal/regimen.py` |
| a fluctuation setting on `IPSI` or `IPSIMethod`, including `stopping=`, `step_bound=`, `step_search=` and `iterate=` | `IPSI_NO_FLUCTUATION` in `cleverly.methods` |
| `ratio_trim=` on `IPSI` or `IPSIMethod` | `IPSI_RATIO_TRIM_REFUSAL` in `cleverly.methods` |
| a point-treatment container, or `IPSIMethod` on a point functional | `IPSI_POINT_REFUSAL` in `cleverly.methods` |
| a design that holds one baseline decision over every node | `IPSI` names `TMLE(incremental=[...])` on the baseline row |
| an odds tilt at a vector node with a continuous component | `tilt_mixed_refusal` in `longitudinal/regimen.py`. It runs before the node's levels are read |

[Scope and refusals](scope-and-refusals.md#not-written-yet) quotes the first, second and fourth
messages. `tests/unit/test_ipsi_e2e.py` pins each refusal before any learner runs, except the
`ratio_trim=` refusal. `tests/unit/test_longitudinal_ratio_trim.py` pins that one.

### IPSI limitations

| limitation | detail |
| --- | --- |
| finite-sample bias at one fold | on the declared study laws, a one-fold fit carries a plug-in-order bias of about 0.2 standardized units at $n$ = 8,000. The design probe reads -0.18 on law `A` and -0.19 on law `C`. Source: `tests/diagnostics/x19_sizing/reading.csv`. Kennedy (2019), Algorithm 2 (Appendix 8.3), gives the one-fold interval under Donsker conditions. Saturated cell means on a finite history set form a Donsker class. Kim et al. (2021), Theorem 5.1, states the dropout result with sample splitting only, and the same Donsker argument extends it to one fold. Both studies gate the one-fold fits at sizes where this bias is small |
| finite-sample bias at five folds | the cross-fitted contrasts carry a second-order bias of order $1/n$. At $n$ = 8,000 the design probe reads 0.25 to 0.27 standardized units on law `A` at five folds, 0.35 at two folds, and 0.28 to 0.31 on law `C`. A sizing rule sets each gated cell before its run. A primary or rate cell passes with a probability of at least 0.95 at the projected bias, and a calibration cell with at least 0.90. The primary studies run at $n$ = 96,000 and 80,000 for this reason. Source: `tests/unit/test_longitudinal_incremental_design.py` |
| support label of a three-level node | the rows `G43` of the registered study [categorical incremental policies](method-evidence/categorical-incremental.md) cover two nodes with three levels, a tilt regimen and a cross-fitted split. The study fitted saturated learners and five folds, and the rows match any learner and [five folds or more](cv-tmle.md#the-fold-count-in-the-support-label). Any other fit with a node of other than two levels is `experimental`. The label reads `.support` on each estimate |
| support label and the size of the tilt | a row covers tilts whose largest level factor over the smallest, at the worst node, is at most the ratio its study measured: 2 for the binary rows (`G33`, `G34`, `G37`, `G44` with factors 0.5 to 2, and `G29` with factor 2), 4 for `G43`. The `nine_tilts` band cell of `G33` spans 0.25 to 4, but its pointwise reading is a control expected to fail, so `G33` reads 2. A wider tilt makes every estimate of the fit `experimental`, with a reason that gives both ratios (X157-F3, `tests/unit/test_incremental_tilt_range_support.py`). Within the ratio, an estimate is `supported` [at the factors its study scored](#which-estimates-a-support-row-covers) |
| a band over the continuum of $\delta$ | not offered. Theorem 4 of Kennedy (2019) gives a band over a compact set of $\delta$, and the API represents a finite grid only |
| the no-effect test | not offered. Kennedy (2019), Section 4.4, gives it, and `npcausal` does not return it |
| a TMLE for the tilt over time | not offered. The package ships Kennedy's own estimator, which Theorem 3 covers with no extension |
| separate covariate sets for the mechanism and the regressions | not offered. Each nuisance reads the full history |

Two registered studies measure the estimator. The
[complete-data study](method-evidence/longitudinal-incremental-interventions.md) carries Python
property evidence and agrees with R `npcausal` 0.1.0 at commit `56a5ac11` within 1e-6 on every
paired replicate. The
[dropout study](method-evidence/longitudinal-incremental-interventions-dropout.md) calibrates
dropout, survival, weights and clusters against exact truths, with no comparator. This page
claims no result from either study.

The natural-course value is the sample mean of the outcome. A tilt of 1 sets every weight to 1,
so the correction terms cancel. Each contrast with the natural course is therefore the tilted
value minus that mean. Source: `test_the_fitted_natural_course_is_the_sample_mean` in
`tests/unit/test_longitudinal_incremental_design.py`.

## Memory

For a working model (`msm=`), full-refit bootstrap memory includes the workspace of
concurrent refits and the records the parent keeps for all replicates. Before the margin,
each replicate adds 1,024 bytes for its seed and containers, 320 bytes per
coefficient for values, pairs and arrays, and the size of the reported coefficient names across causes.
The parent also reserves 8 KiB once for the design and collection. Cluster resampling
keeps one 8-byte index per original row plus an array header and a tuple slot per
cluster. Independent row resampling keeps no index arrays between draws.

`LTMLE`, `SDR` and `IPSI` predict the peak memory of the whole call before any learner, and
refuse a call whose prediction exceeds its budget with `LongitudinalMemoryError`, a
`MethodConfigurationError` with code `invalid_declaration`. The check reads counts that are known
once the plans, the horizons and the outer splits are resolved. It allocates nothing the fit uses
and changes no value, so an admitted fit runs as it did before the guard. The guard runs at the end
of the preflight, so `planned_fits` refuses the same call with the same message, and an admitted
preview carries a note with the predicted bytes. A bootstrap replicate does not run it again,
because its call counted the replicates.

`CausalStudy` passes `Runtime(max_memory_bytes=)`, or the `max_memory_bytes=` keyword of
`estimate()`, to the estimator it builds, and guards at the default budget without it. The guard covers `LTMLE` with every outcome form and every survival model (the iterated mean, and
the hazard fit with one treatment node, with a backward pass, with path fits and with separable
arms), `SDR`, `IPSI`, `SurvivalDRTMLE` ([its drift loop](#the-drift-correction-in-the-guard)),
and every route that builds them. `SurvivalCTMLE` runs a guard of its own with the same budget
([the collaborative selection in the guard](#the-collaborative-selection-in-the-guard)).
`SequentialGComputation`, `SequentialIPW` and `ParametricGFormula` run a guard of their own with the
same budget and the same `LongitudinalMemoryError`
([the baselines' memory](sequential-baselines.md#memory)).
`BlipProjection` and `StructuralNestedMean` run guards of their own, each with its own
phase-by-phase family and the same `LongitudinalMemoryError`
([blip projection memory](blip-projections.md#memory),
[structural nested mean memory](structural-dynamic-effects.md#memory)). `BlipProjection` reads each
declared node's counts from the inner `LTMLE`'s preview, composes one prediction for the whole
fit, and turns the inner fits' own guard off, so the budget is checked once. The guard predicts one call. A caller that runs guarded refits in
parallel processes owns their sum.

The guard does not count the fold learners a fit keeps under `keep_learners=True`, which stay on
the result after the call. [Fitted learners on the result](nuisance-learners.md#fitted-learners-on-the-result)
gives their count over nodes, regimens, horizons and causes.

### What the prediction counts

| count | meaning |
| --- | --- |
| $n$ | units |
| $T$ | nodes |
| $R$ | the plans the recursion fits: the declared regimens and separable arms, and the $2^K$ branch plans of a learned regimen at $K$ nodes, an upper bound. On a path fit a regimen that draws from a policy counts once, and its treatment paths are $U$ |
| $H$, $S$ | the number of reported horizons, and their sum (the horizon-node pairs the recursion fits); $H = 1$ and $S = T$ at the end of the study |
| $J$ | causes, 1 without competing events |
| $F$ | outer folds |
| $p$ | the columns of the widest history design over the nodes. Under `markov_order=` an early node can be the widest |
| $B$ | density bins at a continuous node: `density_bins=`, or the default the fit would use, 0 without a continuous node |
| $U$ | the treatment paths of a path fit whose regimen draws from a known policy, 0 otherwise |

One draw is predicted as

$$
\text{draw} = c_0 + 8 n \sum_k c_k x_k ,
$$

where $x_k$ runs over the products of the counts in the table below and each constant $c_k$ is in
units of $8n$ bytes per count, so $c_k = 1$ is one double per unit per count. A path fit with a
policy regimen takes the larger of this and the `path_peak` prediction of the path guard (H17). The
whole call is

$$
\text{predicted} = 1.35 \left( \max(r \cdot \text{draw},\ (r - 1)\,\text{draw} + \text{pooled}) + \max(\text{workers}, \text{bootstrap}) + \text{band} \right),
$$

with $r$ the `repeats` draws, all kept by the result, and pooled the largest pooled phase of a
`hazard_pooling="pooled"` fit ([pooled hazards](#pooled-hazards-in-the-guard)), 0 for a
node-wise fit. In the workers and bootstrap terms below a pooled fit's draw is
$\max(\text{draw}, \text{pooled})$, because a worker or a replicate rebuilds the stacks.
With $j$ the worker count `n_jobs` resolves to (`joblib.effective_n_jobs`) and $b$ =
`n_bootstrap`,

$$
\begin{aligned}
\text{workers} &= (m(F) - 1)\,\text{draw} + \min(j, F)\, w(F)\, \text{draw} + c(F) + j \cdot 240\ \text{MiB} + 64\ \text{MiB} && (j > 1,\ F > 1), \\
\text{bootstrap} &= \text{draw} + H + b L && (j = 1,\ b > 0), \\
\text{bootstrap} &= H + b L + \min(j, b)\,(\text{draw} + \text{panel}) + j \cdot 240\ \text{MiB} + 64\ \text{MiB} && (j > 1,\ b > 0),
\end{aligned}
$$

and each term is 0 otherwise. Here $L$ is the per-replicate storage and $H$ the shared design allowance for a working model, both
zero otherwise.

The panel term is the bytes of the prepared panel's arrays, which a
parallel replicate copies. The 240 MiB is the resident set of a started loky worker (213 to 238 MiB
measured after the light fits), and the 64 MiB covers loky's two helper processes (14 and 39 MiB
measured). loky starts all $j$ workers on the first parallel submit, however many tasks there are,
so the term counts $j$ workers, not $\min(j, F)$. $w(F)$ is the share of a draw a fold worker holds
and $m(F)$ the multiple of a draw the parent holds. Add the fixed allowance $c(F)$ once,
converting the interpolated table value from MiB to bytes by multiplying by $2^{20}$.

For example, take IPSI with 10,000 units, five nodes, three regimens, one final horizon,
155 design columns, one draw, the default simultaneous band, four jobs and no refits.
At ten folds the 453 MiB allowance brings the prediction to 2,965,049,359 bytes.
At three folds the allowance is zero and the prediction is 1,962,774,723 bytes.
Both calculations use unrounded coefficients.

With `simultaneous=True`, the default, the multiplier band reuses a buffer of $\text{block}(n)$
replicates of $n$ doubles, where $\text{block}(n)$ is `cleverly.inference.multiplier._block_size(n,
n_multiplier)`: a 32 MiB budget, clamped to 4 to 256 replicates and rounded down to a multiple of
four. The term is $\text{band} = 2 \cdot \text{block}(n) \cdot 8n$ bytes, about 7.8 MiB at 2,000
units and 64 MiB at 20,000, and 0 with `simultaneous=False`.

The factor 2 is set on the band runs, not derived. The measured increment, band-on minus band-off peak, is at most 1.85 buffers: 1.56 to
1.85 for `LTMLE` iterated-mean fits (largest on survival fits), up to 1.53 for `SDR` and `IPSI`, up to
1.6 on the classifier route, and up to 1.36 for the hazard families and the binned and index-only
continuous routes (`rev9/band-*.jsonl`). It grows with the number of estimates, which fits the centred
$n \times k$ copies of the influence curves. Those
copies are covered by the margined draw, not by the term; that cover was checked only up to the band
cells' estimate counts. The term counts once per call, because the band runs in the parent after the
workers return and a repeated fit builds its draws' bands one at a time, and whatever the number of
estimates. It sits inside the margin because, added outside it, band-on cells read down to 1.30
(`rev9/band_check-outside.out`).

The `hazard_one_node` and `hazard_separable` constants were fitted on calls given an already
prepared `LongitudinalData`. When those fits receive a frame, the panel the fit builds, about
$8n(3T+2)$ bytes (about 20 MiB at 100,000 units and eight nodes), is not in their constants, and
the margin absorbs it.

Each family has its own constants. The family is `hazard_separable` for a hazard fit with a
separable arm, `hazard_one_node`, `hazard_backward` or `hazard_paths` for any other hazard fit (one
treatment node; several nodes with covariates after baseline; several nodes without them), `ipsi`
for `IPSI`, and `ltmle` or `sdr`, with `_continuous` when a node is continuous or mixed, for the
rest. For a working model with $p$ coefficients over its causes the prediction of a draw then adds
$8n\,(p + p(p+1)/2)$ bytes, the corrected curves and the record of the rows that decide each
[coefficient](inference.md#leverage-of-a-projection-coefficient). A continuous family also names the route its density step takes, as [the density
route](#the-density-route) describes. Fixed term in MiB, the others in units of $8n$ bytes per count:

| count | `ltmle` | `ltmle_continuous` | `sdr` | `sdr_continuous` | `ipsi` | `hazard_one_node` | `hazard_backward` | `hazard_paths` | `hazard_separable` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed, MiB | 0.329 |  | 1.02 |  | 0.364 | 0.161 | 0.847 | 0.206 | 0.512 |
| $R S J$ | 2.05 | 5.77 | 18 | 7.87 | 17.4 | 0.00311 | 2.61 |  | 7.69 |
| $R T$ | 3.79 |  |  |  |  |  |  | 13.6 |  |
| $R T J$ |  |  |  |  |  | 5.8 | 9.53 | 25.3 |  |
| $T$ |  |  |  |  |  | 28.8 |  |  | 44.9 |
| $T J$ |  |  |  |  |  | 27.1 | 22.6 |  |  |
| $R H J$ | 16 |  | 0.0886 |  | 1.98 | 1.01 |  | 1.01 | 0.787 |
| $p$ | 4.61 |  | 4.7 |  | 7.33 | 1.98 | 3.37 | 3.89 | 0.00216 |
| $R p$ | 0.76 |  | 0.502 |  |  | 0.728 | 0.181 | 1.06 |  |
| $T p$ |  | 1.65 |  |  |  | 0.613 | 1.63 | 0.168 |  |
| $1$ |  | 276 |  | 261 | 13.4 |  | 20.3 | 18.8 |  |
| $F R T$ | 0.506 | 0.178 | 2.67 | 0.564 | 3.45 | 0.00134 | 2.27 | 0.00131 |  |
| $F T$ |  |  | 0.955 | 26.6 | 1.15 | 0.0043 |  |  | 0.00776 |
| $T B$ |  | 1.86 |  |  |  |  |  |  |  |
| $F T B$ |  |  |  | 3.03 |  |  |  |  |  |
| $p B$ |  | 0.452 |  | 0.476 |  |  |  |  |  |
| $B^2$ |  | 0.491 |  | 0.503 |  |  |  |  |  |
| $T B^2$ |  | 0.0125 |  |  |  |  |  |  |  |
| $R S$ (working model) | 2.11 |  |  |  |  |  |  |  |  |
| $T U$ |  |  |  |  |  |  |  | 8.04 |  |
| $T U J$ |  |  |  |  |  |  |  | 16.6 |  |
| $U p$ |  |  |  |  |  |  |  | 2.85 |  |

A treatment or censoring node holds one read-only history design at the observed arms, and each
regimen's design is built from it by row: the observed design with the regimen's arm columns
written over its own, for the rows a fold fits or predicts (`PlanRows` in
`cleverly.longitudinal.data`). A categorical node whose plan draws the arm from a policy, as an
`IPSI` tilt does, builds each arm's prediction design the same way on a full-history design: the
node's design with its own indicators set to that arm, so the node holds one design rather than one
per arm. The constants were fitted when every regimen held a whole design,
so the $R p$ terms now over-count. Rechecked on 86 node-wise cells of the `ltmle`, `sdr`, `ipsi`,
`hazard_one_node`, `hazard_backward` and `hazard_separable` families at 5,000 to 100,000 units, the
prediction is 1.37 to 3.38 times the traced peak, under the factor 3.5 the refusal states, and no
constant changed.

The separable walk then moved to row blocks: it holds its two hazard factors' coefficients and
builds the hazards, scores and steps one block of rows at a time, bit for bit the full-panel
result, so its peak fell by a factor of two to over four. The blocks cost time at small panels and
save it at large ones: at 100 covariates a fit took 1.29 times as long at 100,000 units and 0.67
times as long at 300,000. The `hazard_separable` constants above were then
refitted on the same 98 fitted and 3 checked cells traced again on the row-blocked walk
(`tests/diagnostics/x106_j2d_memory/separable/`, the part D grid and linear program with the
same margin): the prediction reads 1.35 to 2.30 times the traced peak on the fitted cells and 1.38
to 1.39 on the checked ones. The cells and their counts are unchanged, so the family's range is
too. The band, parallel and fixture readings of [Accuracy](#accuracy) for this family were taken
before the refit.

`tests/diagnostics/x106_j2d_memory/generate.py` writes this table, the route families' table below,
the two tables of [calibrated ranges](#calibrated-ranges) and the guard's literals from the
calibration records copied beside it, and `tests/unit/test_longitudinal_memory_guard.py` checks that
all of them match.

The constants solve a linear program over each family's fitted cells, subject to covering every
cell's `tracemalloc` peak, with every constant non-negative. It minimizes the summed prediction
for seven families, and the summed ratio of prediction to peak for the six continuous families, so
each of their cells weighs by its ratio and not its bytes. That objective was chosen after the
summed prediction, on the first refit of the binned families, read 3.99 on a fitted `sdr_continuous`
cell at 5,000 units, above the 3.5 bound (`rev9/fit11c-sum.out`); the four route families were
declared with it. Either way the constraint
and the margin make every fitted cell read at least 1.35 times its traced peak; the objective moves
only the cells left out of the fit. The fitted cells ran with GLM, logistic and linear learners at
5,000, 20,000 and 100,000 units, and the continuous families also at 2,000 units, all with one
draw, no bootstrap, no censoring and one worker. Cells the unpenalized GLM refused as singular were
refitted with a least-squares outcome regression on the same counts.

The worker share $w$ and the parent multiple $m$ are multiples of the draw; $c$ is a fixed term
that does not grow with the draw, in MiB here and zero for every family but `sdr`, `ipsi` and
`sdr_continuous_tablefree`. The other families' points were measured in a fresh process per case on cold workers at 20,000 units
and on warm workers at 100,000, with the larger figure taken. The `sdr` and `ipsi` points were
refitted by X157-F7 (below), and the table-free families' were fitted by its program on their
parallel cells (X142 part I-b, `tablefree/share.out`):

| family | $(F, w, m, c)$ |
| --- | --- |
| `sdr` | (3, 0.186, 1.715, 0), (5, 0.172, 2.420, 0), (10, 0.603, 1.000, 359), (20, 0.254, 5.303, 0) |
| `ipsi` | (3, 0.388, 1.497, 0), (5, 0.557, 1.000, 102), (10, 0.700, 1.000, 453), (20, 1.083, 1.000, 727) |
| `ltmle_continuous_tablefree` | (3, 0.000, 1.000, 0), (10, 0.063, 1.000, 0) |
| `sdr_continuous_tablefree` | (3, 0.000, 1.000, 61), (10, 0.000, 1.000, 0) |
| `ltmle` | 0.39, 1.54 at every $F$ |
| `ltmle_continuous` | 0.80, 1.00 at every $F$ |
| `sdr_continuous` | 0.68, 1.61 at every $F$ (measured at 10) |
| `ltmle_continuous_index` | 0.49, 1.00 at every $F$ (measured at 10) |
| `sdr_continuous_index` | 0.16, 1.15 at every $F$ (measured at 10) |
| `ltmle_continuous_classifier` | 0.01, 1.15 at every $F$ (measured at 10) |
| `sdr_continuous_classifier` | 0.75, 3.11 at every $F$ (measured at 10) |
| `hazard_one_node` | 0.06, 1.07 at every $F$ |
| `hazard_backward` | 0.12, 1.20 at every $F$ |
| `hazard_paths` | 0.09, 1.20 at every $F$ |
| `hazard_separable` | 0.02, 1.09 at every $F$ (measured at 10) |

Between measured fold counts $w$, $m$ and $c$ are linear, and below the first they are flat. Above
their last measured fold count (20 for `sdr` and `ipsi`, 10 for the table-free families) the
families with several points follow their last segment's slope, never below the largest measured
value. The $w$ and $m$ form, and the two process constants, were chosen after the worker runs were
seen.

A pure per-draw share took up the fixed part of a worker's memory at 20,000 units and then scaled
it with the draw, so the earlier `ipsi` and `sdr` points over-predicted by about 3.4 times at
100,000 units and two workers (audit finding X157-F7). The refit
(`tests/diagnostics/x106_j2d_memory/x157/fit/fitshare.py`, whose last output line the points are)
solves a linear program per family and fold count over every parallel run of those families: the
X157 cold runs on current code at 20,000 to 200,000 units, the X106 J2d rev 9 cold runs that ran
before X137 part 2a cut these families' memory and were not measured again, and drift rows that
hold the current runs at the archived shapes to the largest environment ratio between November's
runs and the same pre-X137 code run today. Each row is held to at least 1.29 times its footprint and
to its proportional-set-size rise, each shape measured at two sizes to the growth it showed, and
within that the program minimizes the largest ratio, then $c$, then $m$, then $w$.

### Pooled hazards in the guard

With `hazard_pooling="pooled"` a fit stacks its node designs into one regression per factor, and
the stacks, not the recursion, set its peak. Each pooled phase stacks $k$ designs of $n T_p$ rows
and $p + 1$ columns (the grid time is the extra column) over the $T_p$ nodes it pools:

| phase | $k$ | $T_p$ |
| --- | --- | --- |
| censoring, iterated mean and `SDR` | plans + 1 | the nodes whose retention is not declared known |
| censoring, hazard fit | plans + treatment levels + 1 | as above |
| competing factor under `eliminate=` | as the censoring phase | $T$ |
| cause hazards, hazard fit | treatment levels + 1 | $T$ |

The phases run one after another and free their stacks before the recursion, so the guard counts the
largest phase, and a draw peaks at the larger of the phase and the node-wise draw:

$$
\text{pooled} = c_0 + 8 n \max_{\text{phases}} \left( T_p (p + 1)\, c_{\text{stack}} + T_p (k + 6)\, c_{\text{rows}} + (p + 1)(k + 1)\, c_{\text{design}} \right).
$$

A phase holds its $k$ node designs, and about one more while it gathers a block, and builds the
stacked rows a learner reads from them ([pooled censoring](#pooled-censoring)): a fold's training
rows, gathered in blocks, then the rows it predicts at, so it holds about one stack, not $k$. The $k
+ 6$ row vectors are the target, the mask, the tiled weights, folds and units, and the predictions.
`SDR` fits its pooled censoring inside its recursion, so its phases peak beside the recursion's
arrays, and it has its own constants. Per group, the constants solve the linear program that
minimises the largest margined prediction over traced peak while covering every pooled phase's
`tracemalloc` peak (the node-wise constants held fixed). The cells are X168-F6's grid, rerun on the
stacks built by index (X137), and a second grid where 99% of the units stay at risk to the last
node, so the stacks are full (`rows/X137/cal/grid_x137.py`): 77 fitted cells of `ltmle`, `sdr` and
`hazard_one_node` on `make_point_survival` with censoring, extra baseline columns and calibration
learners, at one worker:

| quantity | `ltmle`, `hazard_one_node` | `sdr` |
| --- | --- | --- |
| $c_0$, bytes | 11,662,457 | 0 |
| $c_{\text{stack}}$ | 0.881 | 0.616 |
| $c_{\text{rows}}$ | 4.35 | 7.45 |
| $c_{\text{design}}$ | 1.4 | 2.67 |

| range | value |
| --- | --- |
| families | `hazard_one_node`, `ltmle`, `sdr` |
| units | 5,000 to 100,000 |
| nodes | 4 to 20 |
| design columns $p$ | 5 to 101 |
| folds | 1 to 10 |
| plans | 2 to 3 |
| causes | 1 to 2 |

Every fitted cell reads 1.35 to 3.28 times its traced peak with the margin, and the nine held-out
cells (separable arms, eliminated causes, 50,000 units at 12 nodes and 51 columns, with and without
full stacks) read 1.48 to 2.49 (`pooled/fit.out`). Before this term a pooled fit read 0.43 to 2.48
of its peak; the largest cell, `SDR` at 100,000 units, 20 nodes and 101 columns, traced 2.9 GB
against a 2.8 GB prediction without it. Before the stacks were built by index, the pooled hazard fit
at that size traced 10.0 GB (audit findings X168-F5 and X168-F6). A pooled fit is inside the
calibrated range only on one worker, in a fitted family and within the pooled bounds above, besides
its family's own range; outside, the preview and the refusal name it. A pooled fit of one regimen is
outside these bounds, so its prediction reads as an extrapolation. `IPSI` reaches pooling only on a
design with one decision, which it refuses, and hazard fits over several decisions refuse pooling,
so neither is calibrated. `tests/unit/test_longitudinal_memory_guard_pooled.py` counts the stacks
each kind of pooled fit builds against the guard's phases, and holds a traced fit that the node-wise
prediction misses and the pooled term covers.

### The drift correction in the guard

`SurvivalDRTMLE` fits the hazard nuisances as hazard `LTMLE` does, keeps them, and then runs the
drift correction of Díaz (2019) for one arm and horizon after another, so the guard reads its
nuisances as the `hazard_one_node` family and adds the drift loop as a separate phase (audit finding
X168-F7). The arrays live when the loop starts are the panel and the kept nuisances, and the loop
at the largest horizon $\tau$ holds the fixed products of eq. (9), stored packed in
$\tau(\tau + 1)$ columns of $n$, its state, covariates and submodel arrays, and the arm's view:

$$
\text{drift} = c_0 + 8 n \left( p\, c_{w} + T c_{T} + p T c_{wT} \right) + 8 n \left( \tau (\tau + 1) + \tau c_{\tau} + T c_{\text{view}} \right).
$$

A draw peaks at the larger of the drift phase, the pooled phase of a pooled fit, and the node-wise
draw. The loop runs in the parent after the fold workers return, and the fit takes one repeat and no
bootstrap, so the worker term keeps the draw. The first constants solve the linear program over the
bytes live at the loop's start and the others over the loop's own `tracemalloc` peak, as the pooled
constants do, on X168-F7's grid (`rows/X168/fixes/F7/cal/grid.py`): `make_point_survival` with
censoring, extra baseline columns and logistic learners, node hazards scaled by $6 / T$ from 20
nodes on so units stay at risk, two arms and one worker:

| constant | value |
| --- | --- |
| $c_0$, bytes | 32,116 |
| $c_{w}$ | 0 |
| $c_{T}$ | 19.2 |
| $c_{wT}$ | 0.000101 |
| $c_{\tau}$ | 10 |
| $c_{\text{view}}$ | 25.2 |

| range | value |
| --- | --- |
| units | 5,000 to 100,000 |
| nodes | 4 to 40 |
| largest horizon | 4 to 40 |
| design columns $p$ | 5 to 101 |

Every fitted cell reads 1.41 to 2.83 times its traced peak with the margin, and five held-out cells
(50,000 units at 12 nodes, in sample, pooled hazards, two short horizons, no censoring) read 2.04 to
2.41 (`drift/fit.out`). Without the drift term the same cells read 1.05 to 2.83: from 30 nodes on a
narrow design the nuisances' draw covers the loop with little to spare, and at 500 units and 36
nodes the draw alone, before the margin, reads 0.77 of the traced peak, so only the margin would
cover the fit (the traced test below). A drift fit is inside the calibrated range when its
units, nodes, largest horizon and columns are within the bounds above, which replace the family's node
bound (so a drift fit with two or three nodes, below the loop's calibration, reads as an
extrapolation), and every other field, folds included, is within the family's range. Above 20
nodes the calibration measured only 5 design columns and 5,000 to 20,000 units, so a drift fit with
more nodes than 20 is inside the range only within those bounds. The drift term
sets the prediction only at long horizons on narrow designs; elsewhere the nuisances' draw does. On
the pooled-hazards check cell the drift term reads about 4% under that cell's traced peak, which the
pooled phase sets and the pooled term covers. `guard=()` is hazard `LTMLE` and predicts as it.
`tests/unit/test_longitudinal_memory_guard_drift.py` replays the records and holds a traced fit
where the drift loop sets the peak.

### The joint learner in the guard

An `LTMLE` with a `joint_learner` (Deep LTMLE, above) fits one network per fold on the whole panel
before the recursion, so the guard adds that phase as its own term (audit finding X167-F1). The
parent holds the prepared panel's token arrays, in the compact layout of $n (8 c_w + S + 11 T + 8)$
bytes, where $S = 1 + 4T$ is the token count and $c_w$ the values stored per row, the regimens'
inputs and indicators ($9 n R T + 8 n$ bytes for $R$ regimens), the stitched predictions and PyTorch
itself ($c_{\text{torch}}$); `_joint_parts` in `cleverly.longitudinal._memory_guard` lists every
term. One fold's network holds its training rows' compact cache, one padded input chunk and one
forward chunk (each at most 64 MiB), its parameters $P$ with their gradients, two Adam moments and
the best-epoch copy ($20 P$ bytes per network), its held-out predictions, and the fitted share of
one training batch's activations and of the stored values:

$$
\text{one} = \text{computed} + c_{\text{act}}\, b\, a + c_{\text{res}}\, n_{\text{fit}}\, c_w,
$$

with $a = 4 S L (8 d + d_{ff} + h S)$ bytes of activations per row at batch size $b$. At one worker
the folds run in turn in the parent, so the phase peaks at the parent's part, $c_{\text{torch}}$ and
one network. At $j > 1$ workers $\min(j, F)$ networks run at once, the workers map the shared token
arrays, and every worker adds the base worker allowance and $c_{\text{torch,worker}}$: the fixed
intercept of PyTorch in a worker, which the guard states as its own term rather than capping the
workers. Through the recursion the phase leaves the stitched predictions, the fitted networks,
PyTorch in the parent and, when the recursion runs workers, PyTorch in each of them; the call peaks
at the larger of the joint phase and the recursion with that residue.

`tracemalloc` does not see PyTorch's allocator, so the resident readings set the constants: the
linear program minimizes the largest margined prediction over a one-process resident peak, subject
to at least the margin times every traced peak and 1.10 times every resident one, and the worker
intercept is then the least that keeps each four-worker tree, and each worker's share of it, at the
same floor. The cells are X167-F1's calibration (`rows/X167/fixes/F1/guard/cells.py`, records in
`joint/cells.jsonl`): the X106 longitudinal law with censoring and ten folds, the default and a
small network, 2,000 to 30,000 units, 3 to 8 nodes, one to four regimens, 20 to 400 baseline
covariates, one or five networks, batch sizes 64 and 1,024, and one or four workers. A held-out
run (`joint/held.jsonl`, 32 cells off that grid: other node, regimen, network, fold and worker
counts, the ensemble, the stacked initial fit, 100,000 and 300,000 units) then checked the
constants; four cells missed a floor at the first constants (the 100,000-unit cell at 300
covariates, the 300,000-unit cell, the default network at 300 covariates with the R1 learners and
the small network's worker share at four workers), so they joined the fit once, which raised
$c_{\text{res}}$, and every one of those 32 cells meets its floors and the factor at the constants below.
Seven replacement cells, written before that refit, then checked it with no further refit: the small
network at 20,000 units and four workers, repeats of the two-fold four-worker cell and the default
network at batch size 256, and both networks at 100,000 units and 400 covariates. The two
100,000-unit cells missed their floors (the joint phase predicted 1.05 times its resident peak with
either network, and 1.29 times the small network's traced one), so, as the plan set out before the run,
no held-out cell extends the range: it stays the calibration box below, and a fit past 30,000 units
or at other than ten folds gets the extrapolation clause:

| constant | value |
| --- | --- |
| $c_{\text{torch}}$, bytes | 294,949,719 |
| $c_{\text{torch,worker}}$, bytes | 15,281,033 |
| $c_{\text{act}}$ | 1.69 |
| $c_{\text{res}}$ | 8.28 |

| range | value |
| --- | --- |
| units | 2,000 to 30,000 |
| nodes | 3 to 8 |
| regimens | 1 to 4 |
| stored values per row | 136 to 1,467 |
| networks per fold | 1 to 5 |
| batch size | 64 to 1,024 |
| model width | 8 to 32 |
| attention heads | 2 to 4 |
| feed-forward width | 16 to 64 |
| layers | 1 to 2 |
| outer folds | 10 |

The miss is in the joint phase alone. The guard refuses on the whole-call prediction, and on the
two missed cells that prediction read 2.45 times the resident peak and 3.01 times the traced one,
inside every floor and the factor. Inside the box, the corner at 30,000 units and 400 covariates
was not measured; the joint phase there projects to about 1.08 to 1.13 times its peak, so it may
sit under the resident floor, while the whole call projects to about 2.2 times.

With the margin, the joint phase reads 1.10 to 2.98 times its peak and the whole call reads 1.14 to
3.19 times its peak over the cells that bound it from above (a traced reading at four workers sees
the parent's Python allocations only and counts as a floor). Without the joint terms the guard's
estimate before the margin is 0.10 to 1.91 of the resident peak, so the guard without this term
would admit a joint fit at a budget its resident peak exceeds. A joint fit is inside the calibrated
range when every field above is within its bounds, with one horizon, one repeat, no bootstrap, no
refits, no user hook and the network as the initial fit (the cells never ran
`joint_initial="stack"`); anything else gets the extrapolation clause "with the joint learner".
Because the cells measured the whole call, recursion included, a joint fit inside that box on the
same plain setup (binary treatment, one cause, no working model, learned nodes, pooled stacks, drift
correction or binned density, with or without censoring) is not also held to the recursion family's
own box above. `tests/unit/test_longitudinal_memory_guard_joint.py` replays the records and the held-out cells, holds the
parameter count against the network, and holds a traced fit whose token arrays the computed part
covers.

### The collaborative selection in the guard

`SurvivalCTMLE` fits its initial hazard once and then runs a greedy search over treatment and
censoring adjustment sets, so its peak comes from the positions the search holds rather than from
a learner recursion. It runs its own guard with the same budget and the same refusal type
(audit finding X169-F2). A candidate's targeted position holds its treatment and censoring
predictions and their cumulative products, the targeted hazard state and the targeting inputs,
each $n \times T$ per treatment level. The search keeps such a position only while it can still
read it: the latest accepted one, the best of the pass in progress and one under construction. The
other moves of a pass are scored as trials, whose arrays cover one arm and the nodes up to the
horizon ([trials](collaborative-tmle.md#time-to-event-outcomes)). The selected full-data position of
each arm and horizon is kept until the end.

The pooled censoring fits never build the stacked design. They read it one block of rows at a time beside four doubles
per stacked row (target, weights, linear predictor and mean), and their cached fits keep only
coefficients. With $n$ units, $T$ nodes, $w$ baseline columns, $a$ static arms, $h$ horizons and
$s$ stacked censoring rows, the prediction is

$$
1.35 \left( 8 n T \left( c_{\text{base}} + a\, c_{\text{plan}} + w\, c_{w} \right) + 8 n T\, a h\, c_{\text{kept}} + 8 s\, c_{\text{stack}} + \text{workers} \right),
$$

where the workers term is the baseline of $\min(j, F)$ worker processes when $j > 1$ workers run
$F > 1$ outer folds, and 0 otherwise. $c_{\text{stack}}$ is not fitted: it counts the four row vectors
of a stacked row. The other constants solve a linear program over 25 whole-fit peaks of
`discrete_survival` from the audit harness, with a binomial GLM outcome learner and one worker.
Eleven cells at 2,000 and 4,000 units are `tracemalloc` peaks, and fourteen at 2,000 to 30,000 units
are resident-set peaks, including the default of every horizon at 5, 10 and 20 nodes.
`tests/diagnostics/x169_f2_memory/` holds the probes, their outputs and `fit.py`, which solves the
constants from the original records; the guard test replays both those and the later peaks. As in
the other families, the draw before the margin covers each traced peak, and the margined prediction
covers each resident-set peak.

| constant | value |
| --- | --- |
| $c_{\text{base}}$ | 11.3 |
| $c_{\text{plan}}$ | 34.64 |
| $c_{\text{kept}}$ | 17.94 |
| $c_{w}$ | 3.59 |
| $c_{\text{stack}}$ | 4 |

| range | value |
| --- | --- |
| units | 2,000 to 30,000 |
| nodes | 5 to 40 |
| baseline columns $w$ | 7 to 20 |
| arm-horizon pairs $a h$ | 1 to 40 |
| outer folds | 1 to 2 |

The constants were fitted before the search stopped building each trial's whole fit. They were kept,
because they still cover each of the same 25 fits: the margined prediction reads 1.43 to 1.94 times
each traced peak and 1.21 to 2.05 times each resident-set peak, so the refusal states a factor of
2.1. The widest reading is the 8,000-unit, 20-node, 20-column cell. A pooled initial hazard fit, two
outer folds, ten selection folds, no penalty and the censoring fits' design block measured about the
same peak as the cells without them, so none has a term, and no peak needed a constant in bytes. A
fit outside the range above, or with $j > 1$ workers over outer folds, is an extrapolation, and the
refusal and the preview's note say which count is outside. The outcome learner's own memory beyond
its predictions is not counted. `tests/unit/test_survival_ctmle_memory_guard.py` replays the
records, holds a witness for each term, refuses the 100,000-unit, 100-column R0 size at half its
prediction through the preview before any learner, and holds a traced fit within the factor.

### The density route

At a continuous node the density step takes one of four routes, and each has its own pair of
families.

| route | when | what the density step holds | families |
| --- | --- | --- | --- |
| binned | the default | the pooled hazard design with its bin-indicator block, about $8 n B^2$ bytes | `ltmle_continuous`, `sdr_continuous` |
| index-only | the treatment learner sets `bin_design = "index"` | the pooled design without the indicator block, linear in $B$ | `ltmle_continuous_index`, `sdr_continuous_index` |
| classifier | `ratio="classifier"` | a density-ratio classifier and no binned density, so $B$ counts as 0 | `ltmle_continuous_classifier`, `sdr_continuous_classifier` |
| table-free | the treatment learner is a bare `PooledHazardLogistic`, with either bin design | no pooled design, and a per-bin part that does not grow with $n$ | `ltmle_continuous_tablefree`, `sdr_continuous_tablefree` |

`ratio="classifier"` decides first, then a bare `PooledHazardLogistic`, then `bin_design`. The
density step reads `bin_design` from the treatment learner
it is given, which is `treatment_learner` or its seeded clone, so the guard reads the index route
only when both carry it. A `bin_design` set on an instance and dropped by cloning counts as binned,
which over-counts the fit. A `SuperLearner` carries no `bin_design`, so the density step builds the
indicator block whatever its library holds, and the guard counts it as binned.

In the J2d runs, before the part
D change to the binned density, the three routes at 2,000 units, two nodes, four regimens, one
fold and 320 bins traced about 1,600 MiB (`rev9/bins.jsonl`), 43 MiB and 3.5 to 3.9 MiB
(`rev9/dens.jsonl`). A table-free treatment learner, `PooledHazardLogistic`, builds no pooled
design ([the table-free hazard learner](nuisance-learners.md#the-table-free-hazard-learner)).
Bare, with either bin design, it has its own families, `ltmle_continuous_tablefree` and
`sdr_continuous_tablefree` (X142 part I-b, `tests/diagnostics/x106_j2d_memory/tablefree/`). Behind
a training share or a screen it makes covariate copies and a screen's fit the calibration did not
measure, so the guard counts it under the binned or index-only family, which over-counts the fit,
and a refusal says so and names `max_memory_bytes=`.

The table-free families were fitted on the X106 part D `mtp` and `sdr_mtp` cells rerun with the
learner (binned cases with bin indicators, index-only cases without), part H's width cells, a
corner at eight nodes, ten folds and 320 bins, and cells from 100,000 to 1,000,000 units.
With the guard's terms alone the program could not keep every fitted cell under the 3.5 ceiling:
cells at 20,000 units and about 390 counted bins read up to 10.4. The density holds a part that
does not grow with the units, about 0.6 MB per counted bin, so these families take one more term,
$B / n$, which counts $8 B$ bytes per unit of its constant.

Of the 865 records, the 781 fitted cells read 1.35 to 3.50 times the traced peak (margined draw),
the 44 checked cells read 1.35 to 2.89 (the band on, and the bin and density checks), the 14
one-worker resident cells read 1.33 to 2.39 times the resident rise, and the 24 parallel resident
cells read 1.29 to 2.72 against the worker share fitted on them by X157-F7's program
(`tablefree/share.out`). Two sealed cells off the fitted lattice (`SDR` at six nodes, three
regimens, five folds, 240 bins and 30,000 units; `LTMLE` index-only at four nodes, 60 design
columns and 300,000 units) read 1.76 and 1.95.

The fitted bounds stop at 100,000 units. Above, each family has one extension box of the shapes
measured there (the extensions table below), so a larger fit at another shape takes the
extrapolation clause. The box cells are fitted cells, not held-out ones, and a box's corner
combines the largest count of each kind across its cells, so it admits shapes no single cell ran
at its top size. Six `SDR` cells at eight nodes, ten folds, 320 bins and 20,000 units ran
out of memory on a 15 GiB machine; the same shape traced 3.5 GiB at 5,000 units, and the guard
predicts 30.4 GiB at 20,000.

The route families' constants, fitted on the `dens` grid with the same program, and the table-free
families' on the part I-b grid:

| count | `ltmle_continuous_index` | `sdr_continuous_index` | `ltmle_continuous_classifier` | `sdr_continuous_classifier` | `ltmle_continuous_tablefree` | `sdr_continuous_tablefree` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed, MiB | 2.87 |  | 0.124 | 0.182 |  |  |
| $R S J$ |  |  | 22.9 | 29.5 |  | 3.02 |
| $T$ |  |  | 0.897 | 0.314 |  |  |
| $R H J$ | 4.77 | 19.1 | 1.64 |  | 8.6 |  |
| $p$ |  |  |  |  | 1.01 |  |
| $R p$ |  |  |  |  | 0.493 | 0.986 |
| $T p$ |  |  | 0.224 | 0.0293 |  |  |
| $1$ | 2,037 | 1,760 | 32.1 | 18.3 | 427 | 424 |
| $F R T$ |  |  | 0.166 | 3.12 |  | 1.81 |
| $F T$ |  |  | 0.244 | 1.41 |  |  |
| $T B$ | 2.67 |  |  |  | 4.52 |  |
| $R T B$ | 0.0303 |  |  |  |  |  |
| $F T B$ |  | 4.65 |  |  |  | 4.66 |
| $p B$ | 0.262 | 0.265 |  |  |  |  |
| $B / n$ |  |  |  |  | 79,362 | 79,556 |
| $B^2$ | 0.0401 | 0.032 |  |  | 0.0198 | 0.014 |

### Accuracy

The outputs this section quotes are copied byte for byte into
`tests/diagnostics/x106_j2d_memory/`: `rev9/` holds the J2d calibration's runs and `part_d/` the
refit of the four continuous families described below, whose `fit.out` reads every family's
cells against the shipped constants, except `hazard_separable`, refitted since on `separable/`,
and the four continuous families, refitted since on `part_h/`. `generate.py` there reads each quoted range from them, and
`tests/unit/test_longitudinal_memory_guard.py` checks this text against it.

Over every fitted cell the margined draw reads 1.35 to 3.50 times the traced peak (3.50 on
index-route cells at 20,000 units, where the refit caps it), and over every checked cell in the calibrated range 1.33 (a censored `SDR` fit at 20,000 units) to 3.31
(a learned regimen, whose four branch plans are counted against one fitted rule), in
`part_d/fit.out` and `part_h/fit.out`. The margin of 1.35 covers the largest resident set over the traced peak that any
calibration run measured, 1.32 (`rev9/packet10.out`). That cover is shown on the measured cells
only, and it is not guaranteed between grid points.

Every calibration cell above ran with `simultaneous=False`. Over 280 cells run with the band on and
off (`rev9/band_check.out`, before the part D refit: every family at two and four regimens,
except `hazard_one_node` at two only because its harness has no four-regimen case; two and four nodes; one fold; 2,000 to 100,000 units),
the band-on cells read 1.54 to 5.02 and the band-off cells 1.35 and up. Three band-on cells read
above 3.5, all `hazard_separable` at two nodes with traced peaks under 20 MiB, where the band's
fixed buffer dominates: 5.02 and 4.08 at 2,000 units (outside that family's range) and 3.58 at
5,000.

Because the largest reading without the band is 3.50, the refusal states: "At one worker it can
exceed the true peak by up to 3.5 times, more on fits under about 20 MiB with the simultaneous band
on, and more with n_jobs > 1 or a liblinear treatment learner." Over the 92 parallel runs in a fresh process (2,000 to 100,000 units,
two and four workers, 2 to 20 folds, and parallel bootstraps) the J2d rev 9 prediction read 1.29 to 1.94
times the measured resident footprint of the parent and every worker. The lowest, 1.29 to 1.30, are
`SDR` and `IPSI` at 5,000 units and 7 to 10 folds (`rev9/coldterm.out`).

Those readings are of the J2d rev 9 points, which X157-F7 replaced for `SDR` and `IPSI`. Over the 96
parallel `IPSI` and `SDR` rows the refit covers (67 on current code, 26 archived rev 9 rows and 3
drift rows), the prediction reads 1.29 to 2.24 times the measured resident footprint, at the shapes
the refit fitted and checked (`x157/fit/fit.out`). Every fitted fold count of both families (3, 5,
10 and 20) has a row at 1.29, where the floor binds: 9 archived rev 9 rows and 4 current-code `IPSI`
rows at 100,000 units. The highest, 2.24, is the linearity check at 200,000 units, above the fitted range, which is
held to the floor but not to the sharpness objective; the audit cell, `IPSI` at 10 folds and 100,000
units, reads 1.80 to 1.97. The archived rows ran on code that used more memory than today's, so
their ratios understate how far today's fits sit above the floor.

Two limits remain. The fixed term $c$ is identified only where a fold count has rows at two sample
sizes, which today means 100,000 units on current code: `SDR` at 3, 5 and 20 folds and `IPSI` at 3
folds rest on rows at 20,000 units or fewer, so their $c$ is zero and their fan-out sits in $m$, and
at 100,000 units they may still over-predict by more than the audit cell. Above 20 folds each of
$(w, m, c)$ is extrapolated separately, so the fan-out steps up just past 20 folds (`SDR` from
$(0.254, 5.303, 0)$ to about $(0.603, 5.733, 359\text{ MiB})$ at 21); the step only adds memory.

The pair phase counts a Q-learning, a recursion and a mechanism per active pair worker.
A learned regimen at $K$ nodes counts each of its $2^K$ branch plans as a full recursion, with no
simultaneous band, which it never builds. The count is an upper bound that over-predicts by more
as $K$ grows: at one worker the prediction read 3.54 to 3.86 times the traced peak of a two-node
fit at 20,000 to 100,000 units, and about 3 to 11 at three and four nodes and 2,000 to 20,000 units
(`tests/unit/test_longitudinal_learned_regimen_k.py`, which checks at least 1.35 and that the guard
receives the $2^K$ plans). From three nodes the plan count is outside the calibrated range, and
the `outside_range` note names it. Because 3.5 does not bound these fits, their refusal states no
factor: "For a learned regimen at $K$ nodes the prediction counts each of its $2^K$ branch plans as
a full recursion, an upper bound that over-predicts by more as the node count grows; no factor is
stated." A large $K$ can therefore refuse well before memory runs out. Raise `max_memory_bytes=`,
which the guard honours above the memory available.

The prediction counts the arrays the estimator holds, calibrated with logistic and linear learners
and a GLM outcome. On the binned density route the default learner library as treatment learner adds its
own memory once per process that fits (the parent, and each worker that fits folds or bootstrap
replicates): `LEARNER_FIXED` plus `LEARNER_ALLOWANCE` bytes per training row, density bin and
pooled-design column, $K + a\,n_{\mathrm{train}}\,B\,(B + p + 1)$, where
$n_{\mathrm{train}} = n(F-1)/F$ with $F \ge 2$ folds and $n$ with one, $B$ counts the bins and
$p$ the design columns. The library's forest and boosting candidates copy one node's pooled hazard
design, and they allocate tree buffers in C that `tracemalloc` does not see, so the resident set
of a default-library fit ran 1.3 to 2.5 times its traced peak, past what `MARGIN` covers.

The constants were fitted by linear program, per estimator, so that every base and check cell reads
at least 1.35 times its traced peak and 1.10 times its largest resident rise
(`LEARNER_RESIDENT_FLOOR`); the two estimators' constants also absorb their bare models'
different resident error at large $n$. X142 part H refitted them with 24 cells at 60 and 100 design
columns, 500 and 2,000 units and 40 and 93 bins (`part_d/allowance-h.jsonl`). Over the 34 traced and
45 resident default-library cells the constants were fitted to (500 to 10,000 units, two to four
nodes, one to ten folds, 28 to 160 bins, 5 to 100 design columns, two to four regimens, up to five
repeats, up to four bootstrap replicates and up to four workers; `part_d/allowance*.jsonl`,
`part_d/gap*.jsonl`), the prediction reads 2.16 to 3.67 times the traced peak and 1.10 to 2.06
times the resident rise, and at one worker, without the allowance, the resident readings are 0.23
to 1.18.

One resident width cell (`LTMLE`, 500 units, 100 columns, 40 bins) sampled a forked child whose
resident set equalled the parent's, a process forked before its exec whose pages are the parent's.
It read 329 MiB and is counted at the parent's own rise, 49 MiB. A one-worker fit starts no worker,
and no other one-worker cell had a child.

Against the refitted constants the 6 traced and 6 resident cells of the sealed final set read 2.12
to 3.15 and 1.27 to 1.93. X106's ten cells cover 1,500 to 8,000 units, two or three nodes, two,
three, five and ten folds, up to 33 design columns and up to two repeats. Part H's two cells are at
60 and 100 design columns. X106's ten stay sealed: the refit did not use them, and they still read
above both floors.

A default-library fit can exceed its traced peak by up to 3.75 times
at one worker (`LEARNER_FACTOR`; a repeated fit counts the bare draw per repeat beside the
learner's fixed part), and the refusal says so. The cells ran the default library for every
learner. With the default library as treatment learner alone, the readings match the all-default
ones within 0.1% traced and 1.1% resident. A default-library binned fit with any count outside
its measured range gets the extrapolation clause; the counts were not measured jointly at
every corner.

A main-terms `GLM` as treatment learner on the binned density route takes a term of its own
(X166-F8). `GLM.fit` reads the pooled design by row blocks and holds a few copies of one block of at
most 4,096 rows (or as many as the columns) and of its information matrix. So the term does
not grow with the units: it is `GLM_FIXED` plus `GLM_ALLOWANCE` times the bytes of one block and
the information, 2.44 times for `LTMLE` and 3.8 for `SDR`, with a fixed part of 1.38 MB for `LTMLE`
and none for `SDR`.

Without the term, the prediction read 0.90 to 2.33 times the peak of one-worker cells: the bare
prediction's own slack covers the block on large fits and not on small ones. The
constants come from the same linear program on 125 base and check cells (`glm/allowance.jsonl` and
the width cells of `glm/allowance-h.jsonl`: 2,000 to 20,000 units, two to four nodes, two or four
regimens, one or three folds, 31 to 140 bins, 5 to 100 design columns, up to four workers). X137
measured every cell again after `GLM` began to fit by row blocks, and sealed two new
configurations (`glm/allowance-x137.jsonl`) that the fit does not read.

On them the prediction reads 1.35 to 2.01 times the traced peak at one worker and
1.10 to 1.96 times the resident rise. The resident cells with two or four workers read 1.28 to 1.54.
The two sealed final cells read 2.38 traced and 1.62 resident.
The largest reading sets `GLM_FACTOR` at 2.5, under the 3.5 the refusal states.

A `GLM` fit outside that box gets the extrapolation clause "with a GLM density
learner". A `GLM` that was not measured puts the fit outside the calibrated range: one with
`interactions` of two or more, a `Pipeline` ending in a `GLM`, or a `SuperLearner` whose library
holds one. The classifier ratio route is not covered, because `GLM()` as its learner was singular
on the calibration law.

Other learners' own memory is not counted. With the default learner library the other families'
six small `gap` cells read 1.00 to 1.40 times the traced peak (5,000 units, two nodes, four for the
one-node hazard fit, and two regimens; `part_d/fit.out`), so a fit with heavier learners can pass
the check and still run out of memory.

The four continuous families of the binned and index routes were refitted in X106 part D, after the
binned density began to build its pooled hazard design once rather than twice. Their fitted
bounds, in the ranges table below, start at 12 binned and 31 index bins (`extbox.out`).

The part D refit reran every J2d cell of the four families on the code of the time, 2,000 to 100,000
units, with the same program, objective and margin, and one added constraint: the margined draw is
at most 3.5 times the traced peak on every fitted cell. Without it the index families read up to 3.57
and 3.69 at 20,000 units. Their band cells read 1.36 to 3.30 against the part D constants
(`part_d/band_check.out`). Two 20,000-unit `SDR` index cells at eight nodes, ten folds and 320 bins
have no record (one ran out of memory on a 16 GB machine, the other was refused for memory) and
were left out.

X142 part H refitted the four families again, with a term in design columns times bins, $p B$.
The part D cells had 4 to 17 design columns, and wider fits were under-predicted. Part H reran the
part D cells on current code and added width cells at 30, 60 and 100 design columns with 20, 40
and 93 declared bins at 20,000 units, the same width pair at four nodes, and 100-column cells at one
and ten folds, one and four regimens, eight nodes and 5,000 units
(`tests/diagnostics/x106_j2d_memory/part_h/`). A rule fixed before the run chose between $p B$ and
$T p B$. On every route the rise in peak from 17 to 60 columns at four nodes was 0.96 to 0.98 times
the rise at two nodes, so the term is $p B$.

With the same program, objective, margin and ceiling,
the constants were refitted on 708 fitted and 8 checked cells: the prediction reads 1.35 to 3.50
times the traced peak on the fitted cells and 1.35 to 1.62 on the checked ones. On current code
the 78 width cells read 0.70 to 3.06 against the part D constants and 1.35 to 3.38 against the
refit.

Two 100-column cells were sealed out of the fit: `LTMLE` on the index route at four regimens, and
`SDR` on the binned route at 5,000 units and 93 bins. They read 1.12 and 1.13 against the part D
constants and 1.85 and 1.70 against the refit. The fitted bounds now reach 100 design columns
(`extbox.out`). Fits that wide were measured only at 5,000 and 20,000 units and up to 93 declared
bins; the default-library width cells ran at 500 and 2,000 units, and the `GLM` ones at 5,000 and
20,000. The band, parallel and fixture readings of these four families were taken before
the refit.

A treatment learner that is scikit-learn's `LogisticRegression` with `solver="liblinear"` fits the
binned design from a sparse copy holding each record's covariates, bin index and one bin indicator.
It gives the same model with less memory, and the families still count the dense design, so the
prediction reads higher. On shift fits with 2,000 units, four nodes, four regimens and three folds,
`LTMLE` read 1.72, 4.30 and 7.76 times the traced peak at 60, 200 and 320 bins with liblinear
(1.72, 1.99 and 2.07 with the default solver), and `SDR` read 1.50, 2.66 and 4.03
(`part_d/liblinear-readings.jsonl`). The prediction, and so every refusal, is the dense design's.

The worker constants assume workers that start cold. A second call with `n_jobs > 1` in the same
session finds its workers already started and outside the memory available, so it is over-counted
by about $1.35\,(240 j + 64)$ MiB, about $j \times 324$ MiB: 1.4 GiB at four workers. Near the
budget this errs toward a needless refusal, and `max_memory_bytes=` overrides it.

### Calibrated ranges

A fit is in the calibrated range when it has no Markov order, no mixed treatment node, at most four
workers, binary treatment nodes, and every count within its family's fitted bounds below, or when it
lies in a checked extension further down. No mixed node was calibrated, so a mixed node puts the fit out of
range with "a mixed treatment node"; its prediction is unchanged. Every fitted cell had one draw, no
bootstrap and no censoring, except the time-to-event panels of `hazard_one_node` and
`hazard_separable`, which are censored. The `ltmle` cells include a regimen working model.

| family | units | nodes | regimens | causes | folds | design columns | density bins | treatment paths | horizons |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ltmle` | 5,000 to 100,000 | 2 to 8 | 1 to 4 | 1 to 2 | 1 to 10 | 5 to 143 | 0 | 0 | 1 to 8 |
| `ltmle_continuous` | 2,000 to 100,000 | 2 to 8 | 1 to 4 | 1 | 1 to 10 | 4 to 100 | 12 to 320 | 0 | 1 |
| `ltmle_continuous_index` | 2,000 to 100,000 | 2 to 8 | 1 to 4 | 1 | 1 to 10 | 5 to 100 | 31 to 394 | 0 | 1 |
| `ltmle_continuous_classifier` | 2,000 to 100,000 | 2 to 8 | 1 to 4 | 1 | 1 to 10 | 5 to 17 | 0 | 0 | 1 |
| `ltmle_continuous_tablefree` | 2,000 to 100,000 | 2 to 8 | 1 to 4 | 1 | 1 to 10 | 4 to 100 | 12 to 394 | 0 | 1 |
| `sdr` | 5,000 to 100,000 | 2 to 8 | 1 to 4 | 1 to 2 | 1 to 10 | 5 to 143 | 0 | 0 | 1 to 8 |
| `sdr_continuous` | 2,000 to 100,000 | 2 to 8 | 1 to 4 | 1 | 1 to 10 | 4 to 100 | 12 to 320 | 0 | 1 |
| `sdr_continuous_index` | 2,000 to 100,000 | 2 to 8 | 1 to 4 | 1 | 1 to 10 | 5 to 100 | 31 to 394 | 0 | 1 |
| `sdr_continuous_classifier` | 2,000 to 100,000 | 2 to 8 | 1 to 4 | 1 | 1 to 10 | 5 to 17 | 0 | 0 | 1 |
| `sdr_continuous_tablefree` | 2,000 to 100,000 | 2 to 8 | 1 to 4 | 1 | 1 to 10 | 4 to 100 | 12 to 394 | 0 | 1 |
| `ipsi` | 5,000 to 100,000 | 2 to 8 | 1 to 4 | 1 to 2 | 1 to 10 | 5 to 143 | 0 | 0 | 1 to 8 |
| `hazard_one_node` | 5,000 to 100,000 | 2 to 8 | 1 to 2 | 1 to 2 | 1 to 10 | 3 to 129 | 0 | 0 | 1 to 8 |
| `hazard_backward` | 5,000 to 100,000 | 2 to 8 | 1 to 4 | 1 to 2 | 1 to 10 | 5 to 135 | 0 | 0 | 1 to 8 |
| `hazard_paths` | 5,000 to 100,000 | 2 to 12 | 1 to 4 | 1 to 2 | 1 to 10 | 4 to 132 | 0 | 0 to 18 | 1 to 12 |
| `hazard_separable` | 5,000 to 100,000 | 2 to 8 | 2 to 4 | 2 | 1 to 3 | 3 to 33 | 0 | 0 | 1 to 8 |

A fit outside the fitted bounds is still in range when it lies in one checked extension: each
count up to the largest value over that extension's checked cells. The checked cells read at
least 1.33 times their traced peak. Path fits at eight regimens read 1.22 and are excluded. They
ran the calibration learners, and a user-chosen learner's own memory is not part of that reading. With
scikit-learn's `LogisticRegression` as the binned density's treatment learner, the X166 audit
read 1.17 at 5,000 units and 10 columns.

| family | reaches | only with |
| --- | --- | --- |
| `ltmle` | nodes 12 | units at most 20,000, regimens at most 2, causes at most 1, folds at most 3, design columns at most 25, horizons at most 1, no working model |
| `ltmle` | nodes 12, horizons 12 | units at most 20,000, regimens at most 2, causes at most 1, folds at most 3, design columns at most 25, no working model |
| `ltmle` | bootstrap replicates 3 | units at most 20,000, nodes at most 4, regimens at most 2, causes at most 1, folds at most 3, design columns at most 9, horizons at most 4, no working model |
| `ltmle` | causes 3 | units at most 20,000, design columns at most 17, no working model |
| `ltmle` | censoring | units at most 20,000, nodes at most 4, regimens at most 2, folds at most 3, design columns at most 9, horizons at most 4, no working model |
| `ltmle` | treatment levels 6 | units at most 20,000, nodes at most 4, regimens at most 2, causes at most 1, folds at most 3, design columns at most 25, horizons at most 4, no working model |
| `ltmle` | regimens 8 | units at most 20,000, nodes at most 4, causes at most 1, folds at most 3, design columns at most 9, horizons at most 4, no working model |
| `ltmle` | repeats 2 | units at most 20,000, nodes at most 4, regimens at most 2, causes at most 1, folds at most 3, design columns at most 9, horizons at most 4, no working model |
| `ltmle_continuous_tablefree` | units 1,000,000 | nodes at most 4, regimens at most 2, design columns at most 60, density bins at most 290 |
| `sdr` | nodes 12 | units at most 20,000, regimens at most 2, causes at most 1, folds at most 3, design columns at most 25, horizons at most 1 |
| `sdr` | nodes 12, horizons 12 | units at most 20,000, regimens at most 2, causes at most 1, folds at most 3, design columns at most 25 |
| `sdr` | bootstrap replicates 3 | units at most 20,000, nodes at most 4, regimens at most 2, causes at most 1, folds at most 3, design columns at most 9, horizons at most 4 |
| `sdr` | causes 3 | units at most 20,000, nodes at most 4, regimens at most 2, folds at most 3, design columns at most 9, horizons at most 4 |
| `sdr` | censoring | units at most 20,000, nodes at most 4, regimens at most 2, folds at most 3, design columns at most 9, horizons at most 4 |
| `sdr` | treatment levels 6 | units at most 20,000, nodes at most 4, regimens at most 2, causes at most 1, folds at most 3, design columns at most 25, horizons at most 1 |
| `sdr` | regimens 8 | units at most 20,000, nodes at most 4, causes at most 1, folds at most 3, design columns at most 9, horizons at most 1 |
| `sdr` | repeats 2 | units at most 20,000, nodes at most 4, regimens at most 2, causes at most 1, folds at most 3, design columns at most 9, horizons at most 4 |
| `sdr_continuous_tablefree` | units 500,000 | nodes at most 4, regimens at most 2, folds at most 3, design columns at most 17, density bins at most 92 |
| `ipsi` | nodes 12 | units at most 20,000, regimens at most 2, causes at most 1, folds at most 3, design columns at most 25, horizons at most 1 |
| `ipsi` | nodes 12, horizons 12 | units at most 20,000, causes at most 1, design columns at most 25 |
| `ipsi` | bootstrap replicates 3 | units at most 20,000, nodes at most 4, regimens at most 2, causes at most 1, folds at most 3, design columns at most 9, horizons at most 4 |
| `ipsi` | causes 3 | units at most 20,000, nodes at most 4, regimens at most 2, folds at most 3, design columns at most 9, horizons at most 4 |
| `ipsi` | censoring | units at most 20,000, nodes at most 4, regimens at most 2, folds at most 3, design columns at most 9, horizons at most 4 |
| `ipsi` | repeats 2 | units at most 20,000, nodes at most 4, regimens at most 2, causes at most 1, folds at most 3, design columns at most 9, horizons at most 4 |
| `hazard_backward` | regimens 8 | units at most 20,000, causes at most 1, folds at most 3, design columns at most 17 |

Outside the range the guard still checks with the same formula, and the refusal and the preview
note name the counts outside and say the prediction is an extrapolation. Joint corners inside a
row were fitted where the grid crossed the counts (nodes, regimens, folds and horizons for the
iterated-mean, `SDR` and `IPSI` estimators; width with nodes and regimens at three folds; ten folds
at two regimens; two causes at up to two regimens; the continuous families and the hazard families
over all their counts). Seven probe cells at joint corners
of `hazard_paths`, `IPSI`, `LTMLE` and `hazard_backward`, such as twelve nodes with ten folds or
eight regimens at eight nodes, are the `rev10` rows of `part_d/fit.out`, which read 1.37 to 2.27.
No other corner was probed. Below 5,000 units, where only the continuous families were fitted,
the fixed term is a larger share, and the other families' fast-suite fixtures at 2,000 units read 1.35 to
2.12 (`rev9/witness11.jsonl`).

### The budget and the two guards

`max_memory_bytes=` on `LTMLE`, `SDR` and `IPSI` is read once, in the preflight, and the estimator
keeps it, so a refit for a refutation reads it too.

| guard | applies to | `None` | a positive integer |
| --- | --- | --- | --- |
| path cap (H17) | hazard path fits with a regimen that draws from a known policy | the fixed 2 GiB limit | that limit |
| memory guard | every guarded fit | the memory available when the fit starts (`cleverly.utils.memory.available_memory`), and no check where the platform does not report it, as on macOS | that budget, higher or lower |

A policy path fit meets the path cap first, then the memory guard. One budget feeds both, and
the memory guard's prediction of a policy path fit is at least 1.35 times the path cap's, so a
budget set at the path cap's prediction is refused by the memory guard. The binned density's own
refusal during the fit reads the available memory only, and `max_memory_bytes=` does not override
it. Because the memory guard counts the bins before any learner, it now refuses some fits that the
binned density used to refuse part way through. The refusal names the counts, the prediction, the
budget and its source, offers `n_jobs=1` when the worker term is not zero and fewer
`density_bins=` when bins are counted.
[Scope and refusals](scope-and-refusals.md#the-longitudinal-memory-guard) quotes it.

## Validation issues special to this method

**The reported standard error is the plug-in influence-curve variance.** It does not implement R
`ltmle`'s default recursive `variance.method="tmle"`, which takes the larger of that variance and a
robust estimate. R itself warns that influence-curve-only inference can be substantially
anti-conservative under positivity problems or rare outcomes, and its robust method has its own
availability restrictions. Active truncation is a reason to qualify the interval. It is not
evidence that the interval has absorbed truncation uncertainty.

**The exact laws cannot see the finite-sample choices, because every fluctuation coefficient is
zero there.** That is why the canonical R fixture exists, and why it is deliberately narrow. It
freezes R `ltmle` 1.3-0 with fixed numeric mechanism predictions, intercept-only outcome
regressions, no cross-fitting, and bounds of `(0.2, 0.99)`. One baseline stratum binds only at the
second cumulative prefix, and the deepest fluctuation coefficient exceeds 0.4 in magnitude. A
second, censoring-active variant exists so the `uncensored` and `trained_on` masks are not inferred
from a fixture in which every censoring indicator equals one. The fixture compares the estimate,
every row of the influence curve, the used cumulative probabilities, and the targeting
coefficients.

Its interpretation is equally narrow, and is predetermined. Disagreement means the implementation
choices differ and must be reconciled. Agreement is evidence for those choices only. The
independently derived law and the Gateaux checks remain the acceptance evidence for the parameter
and the influence curve.

**A point estimate can stay green while six influence-curve comparisons go red.** Evaluating the
mechanism at a constant arm does exactly that, because with an exact initial fit the fluctuation
coefficient is zero, the estimate is the plug-in, and no error in the mechanism can move it. That
mutation is one of two the dynamic-rule oracle carries.

**Tidying a `t-1` to a `t` reads like a correction and is not.** On the survival path it silently
drops every failure from its own node's regression, biases the risk downwards, and leaves every
score at `1e-16` and every convergence flag green. It is a deliberate mutation, and it turns 26 of
that module's 30 tests red.

**Writing the cause's own survival factor is wrong by exactly the mass that left through the other
causes.** On the competing-risks path that mutation takes 21 of 130 tests, every one of them at the
second horizon, because at the first horizon there is no survival factor to get wrong.

**The exact law is blind to how an earlier arm is *coded* into the mechanism's design.** Its
learners are saturated and partition by distinct design row, under which an ordinal code and a
drop-first indicator tuple are a bijection. Only a separate non-monotone `glm` witness separates
them, and it covers one node, one link, and one truth.

**A dynamic rule needs a quadrature truth, and a wider rule is not a better one.** An indicator puts
a step function into the integrand, where a Gauss-Hermite rule converges algebraically rather than
spectrally. The naive version moved by `1.7e-3` between 48 and 64 nodes, which is worse than the
Monte Carlo it exists to avoid. The axis is therefore integrated as two Gauss-Legendre panels
meeting at the jump, which makes the arm constant *within* a panel and the answer stable to `1e-13`
under refinement.

| where to read the evidence | what is there |
| --- | --- |
| [ordinary end-of-study longitudinal TMLE](method-evidence/ordinary-end-of-study-longitudinal-tmle.md) | comparator-backed, against R `ltmle` 1.3-0, including a targeted-versus-unfluctuated pair that measures what the paired comparison cannot |
| [cross-fitted end-of-study longitudinal TMLE](method-evidence/cross-fitted-end-of-study-longitudinal-tmle.md) | comparator-backed, against R `lmtp` 1.5.4 on one exact five-fold assignment, with the mechanism supplied to both, plus held-out recursion checks and independent theory properties |
| [ordinary weighted end-of-study longitudinal TMLE](method-evidence/ordinary-weighted-end-of-study-longitudinal-tmle.md) | comparator-backed reporting evidence against weighted R `ltmle` on exact-size selected samples, with target-weight and learner-weight controls |
| [cross-fitted weighted end-of-study longitudinal TMLE](method-evidence/cross-fitted-weighted-end-of-study-longitudinal-tmle.md) | comparator-backed reporting evidence against weighted R `lmtp` on identical five-fold assignments, with a dedicated weighted-learner adapter |
| [ordinary survival-curve longitudinal TMLE](method-evidence/ordinary-survival-curve-longitudinal-tmle.md) | comparator-backed, against R `ltmle` 1.3-0 with `survivalOutcome=TRUE`, across two horizons and with survival-recursion controls |
| [cross-fitted survival-curve longitudinal TMLE](method-evidence/cross-fitted-survival-curve-longitudinal-tmle.md) | comparator-backed, against R `lmtp` 1.5.4 across both horizons on one exact five-fold assignment, with held-out and survivor-only controls |
| [ordinary categorical longitudinal TMLE](method-evidence/ordinary-categorical-longitudinal-tmle.md) | comparator-backed, against R `lmtp` 1.5.4 with exact categorical mechanisms, for three treatment levels at two nodes |
| [cross-fitted categorical longitudinal TMLE](method-evidence/cross-fitted-categorical-longitudinal-tmle.md) | comparator-backed, against R `lmtp` 1.5.4 on the identical five-fold assignment, with a flexible-tree cross-fit control |
| [ordinary competing-risk longitudinal TMLE](method-evidence/ordinary-competing-risk-longitudinal-tmle.md) | comparator-backed, against R `lmtp` 1.5.4 with the other cause in `compete=` and exact mechanisms supplied to both |
| [cross-fitted competing-risk longitudinal TMLE](method-evidence/cross-fitted-competing-risk-longitudinal-tmle.md) | comparator-backed, against R `lmtp` 1.5.4 on the identical five-fold assignment, with a flexible-tree cross-fit pair |
| [longitudinal estimands outside the target registry](evidence.md#longitudinal-estimands-outside-the-target-registry) | the parameter and influence-curve oracle, the mutation witness, and the declared gaps, for each of the five longitudinal variants |
| [clustered cross-fitted end-of-study longitudinal TMLE](method-evidence/clustered-cross-fitted-longitudinal-tmle.md) | comparator-backed, against R `lmtp` 1.5.4 with `ife` 0.2.3 at 100 clusters of 40 rows, on the realized whole-cluster folds, with four cluster-robust pairs and a cluster multiplier band |
| [cross-fitted clustered longitudinal TMLE at few clusters](method-evidence/few-cluster-cross-fitted-longitudinal-tmle.md) | the $t_{J-2}$ reference at 20 and 30 clusters of equal and unequal sizes, with an IID control |
| [the implementation validation grid](method-evidence/validation-grid.md) | every registered longitudinal row, including those of the later sections, and each row's declared limits |

Competing-risk correctness also rests on the independent finite law, the Gateaux comparison, the
all-cause-versus-cause-specific mutation, and the one-cause reduction. The two competing-risk rows
add the R `lmtp` comparison. Both rows keep the competing event natural and supply the mechanisms.
Neither row covers weights, clustering, or an eliminated competing event; the
[eliminated competing events](#eliminated-competing-events) section lists that fit's checks.

### Three to five decisions

Three registered studies measure fits of three, four and five decisions:
[binary `LTMLE`](method-evidence/long-horizon-longitudinal-tmle.md),
[three-level `LTMLE`](method-evidence/long-horizon-categorical-longitudinal-tmle.md) and
[`SDR`](method-evidence/long-horizon-sequentially-doubly-robust-estimation.md). Their laws are the
family of `tests/discrete_law_longitudinal_horizon.py`, with binary or three-level treatment nodes
and no continuous covariate or outcome. Apart from the reported `learned_mechanism` cells, each fit
declares the exact treatment and censoring mechanisms and regresses the outcome with a
quasibinomial GLM. `SDR` regresses its earlier transforms by least squares. The fits are in sample,
except one five-fold scenario in the three-level `LTMLE` study and one in the `SDR` study, and the binary study adds a working model
over treatment duration at five decisions. The support rows `G46.tmle.*` and `G46.sdr.*` cite the
studies.

The "BCa and band scope" row of [the full-refit bootstrap](#the-full-refit-bootstrap) gives the
licence of each row and the rule that decides whether the Wald or the BCa interval gates. The cross-fitted and
working-model scenarios write Wald rows only. `G46.sdr.sdr_categorical_k3` and `sdr_categorical_k4`
rest on calibration cells only. The two learned rows cite only a control
cell, which is biased by design, so they support no estimate
([targets](#which-estimates-a-support-row-covers)).

One reporting row is red. In the `sdr_categorical_k5_switch` scenario, the Wald interval of
`ey_regimen[switch]` covers 0.9133 at $n$ = 72,000, below its $n_\kappa$ of 134,244. The owner
`X39-below-tail-size` holds it.

### Refutation and sensitivity checks

`refute()` runs on `LTMLE`, `SDR`, `IPSI`, the sequential baselines and `ParametricGFormula`
fits, survival, competing-risk, repeated-outcome and MSM fits included
([which operations each result family runs](validation-methods.md#which-operations-each-result-family-runs)). The "Longitudinal refutation" part of
[refutation operations](validation-methods.md#refutation-operations) gives each test and the scope
inside which it prints a verdict. The
[longitudinal refutation study](method-evidence/refuter-calibration-longitudinal.md) and the
[band-rank placebo study](method-evidence/refuter-calibration-band.md) calibrate those verdicts.

The [E-value](validation-methods.md#e-value) of a longitudinal fit covers one case: the risk ratio
of two static regimens at one horizon of a `TimeToEvent` fit. A `TimeToEvent` fit without an
explicit pair reports `deferred`, and every other longitudinal fit reports `unavailable`. The
[simulated common-cause stress surface](validation-methods.md#simulated-common-cause-stress-surface)
runs on `LTMLE`, `SDR`, the sequential baselines and `ParametricGFormula`, on an unclustered panel
with no time-varying covariate after the first node. The outcome is an uncensored end-of-study
outcome, or a survival or competing-risk outcome with the treatment held from baseline, censored or
not, whose follow-up the surface replays; the stress-surface section states the scope and its
refusals. It
reports a displacement and claims no interval. Bound estimation for an unmeasured confounder over time is
refused, as the refusal table under [cross-fitting the recursion](#cross-fitting-the-recursion) states.

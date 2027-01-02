# Point-treatment TMLE

For a [DR-TMLE difference projection](conditional-effects.md#the-dr-tmle-projection), the
target context sets `corrects_point` when the draw stores a point correction. The same
ordinary outcome update then serves the projection and its held-out predictions.

## What this solves

A rule, policy or tilt can lose its interval when outcomes are constant on the [rows it uses within one arm](inference.md#small-sample-scale), even if the arm varies overall.

You have one exposure, measured once, and an outcome measured after it. You want the effect of that
exposure on that outcome, and the exposure was not randomized. Adjusting for confounders by putting
them in a regression gives you a coefficient whose meaning depends on the model. Weighting by the
inverse propensity gives you an estimate whose variance depends on the worst-behaved row.

Point-treatment TMLE gives you a plug-in estimate of a parameter you named before you fitted
anything. You [choose and validate the learners](../user-guide/methods-learners.md#choosing-and-checking-learners)
for the outcome regression and the treatment mechanism. Use `result.assess()` for diagnostics.
A supported interval does not certify either learner.

| your situation | what this method buys | what it costs |
| --- | --- | --- |
| observational data, confounders measured | a doubly-robust estimate: consistent if the outcome regression **or** the treatment mechanism is consistent | you must name the estimand first. The method will not tell you which contrast you meant |
| you want flexible learners for the nuisances | the estimate stays a plug-in, so it respects the outcome's bounds and the parameter's range | a valid interval needs a *product* rate on the two nuisances, which flexible learners do not guarantee. See [CV-TMLE](cv-tmle.md#what-this-solves) |
| you want more than a difference in means | arm means, ATE, ATT, ATC, natural-course mean, PAR, PAF, risk ratio, and odds ratio from one fit | each target is a separate registered parameter with its own influence curve. Two axes cannot share one fit |
| some outcomes are missing, or you want an effect at a fixed intermediate | missingness and a controlled direct effect compose into the same clever covariate | arm-indexed targets need positivity for the product of the mechanisms; the natural-course mean needs response positivity only |
| the exposure is continuous, or the policy is a rule rather than a level | regimes, modified treatment policies, and incremental tilts run through the same engine | each axis is a different estimand with a different influence curve. They are not interchangeable |

Reach for a different entry in four cases.

| when | read |
| --- | --- |
| the exposure repeats over time | [longitudinal TMLE](longitudinal-tmle.md) |
| you want the effect summarised by a working model | [MSM projections](msm-projections.md) |
| the adjustment set is large and mostly irrelevant | [collaborative TMLE](collaborative-tmle.md) |
| you expect one nuisance to be inconsistent and still want an interval | a declared [known treatment mechanism](#known-treatment-mechanism), or [DR-TMLE](dr-tmle/index.md), whose one-wrong interval is established only in [the listed cases](dr-tmle/theorem.md#the-conditioning-terms-are-linear-in-one-error) |

Four worked applied analyses cover this entry. The
[point-treatment tutorial](../examples/point-treatment-tmle.ipynb) is the main one, and it also
demonstrates the conditional-population effects below. The intervention axes have their own
tutorial, [choosing a navigation policy](../examples/interventions.ipynb). Missing outcomes have theirs in
[survey non-response](../examples/survey-nonresponse.ipynb), and sampling weights, baseline
strata and a missing treatment have theirs in
[an interview of a sample of patients](../examples/sampling-weights.ipynb).

## The algorithm as implemented

The ordinary fit does five things in order. It fits the outcome regression $Q$ and the treatment
mechanism $g$. It bounds the predictions where the estimand requires it. It fluctuates $Q$ along a
least-favorable logistic submodel. It evaluates the targeted counterfactual means. It builds the
interval from the targeted influence curve.

Implementation:
[`estimators/tmle.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/estimators/tmle.py),
[`estimators/targeting.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/estimators/targeting.py),
and
[`targets/builtin.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/targets/builtin.py).
The theory is van der Laan and Rubin (2006) and Gruber and van der Laan (2010); see the
[targeted-learning references](../references.md#targeted-learning-in-general). R `tmle` and the
pinned `tmle3` update and parameter source are implementation references and not oracles.

### Counterfactual means and arm contrasts

For observed data $O=(W,A,Y)$ and treatment level $a$, the counterfactual mean is

$$
\psi_a(P) = E_P\{Q_P(a,W)\}, \qquad Q_P(a,w)=E_P(Y\mid A=a,W=w).
$$

Under consistency, no interference, conditional exchangeability, and treatment positivity, this
observed-data functional identifies $E(Y^a)$. Its efficient influence function is

$$
D_a(P)(O)=\frac{\mathbb{1}(A=a)}{g_P(a\mid W)}\{Y-Q_P(A,W)\}
            + Q_P(a,W)-\psi_a(P).
$$

`CounterfactualMean` reports one or all $\psi_a$. `ATE` reports $\psi_a-\psi_{a_0}$ for each
non-reference arm. `RiskRatio` and `OddsRatio` apply smooth transformations and use delta-method
influence curves. Binary and multi-valued discrete treatments run through the same code. The arm
label stays a structured parameter-key field rather than a string to parse.

The preview and fit check the names of requested parameters before training. For example,
with baseline strata `S=0` and `S=1`, regimens `a` and `a][S=1` would both use
`ey_regime[a][S=1]` for different means. Rename the second regimen to `a-S1` to keep
the marginal and conditional estimates distinct. A label containing ` vs ` is legal
when the full names differ. Contrasts use the declared reference.

A tuned policy with a separate cap per baseline stratum adds `, stratum caps` to its name.
Fold averages append `, fold average` after any cap suffix. Fitted policies use only the
fold suffix. The fit also checks the component names separately, so with five folds
`up [fold 1]` conflicts with the first component of a fold-average policy called `up`,
while `up [fold 6]` is available.

### Conditional-population effects

`ATT` and `ATC` condition the effect on the population that received one observed arm. Their
influence curves include the randomness of that conditioning event. They are not ATE curves with a
different summary label. Positivity is needed at the counterfactual reference arm *within* the
conditioning population.

**A fitted arm probability of zero.** A `PositivityWarning` names an arm when its fitted
probability before truncation is exactly zero for every positive-weight row in a group.
The check uses all rows together unless folds have separate updates or evaluations.
It checks each baseline stratum separately and uses only phase-two participants in a
two-phase sample. If the arm has zero probability throughout every repeat, the warning
gives the total number of rows used once. Otherwise it identifies the affected groups.

A zero on either side of an ATT or ATC comparison can matter, even when both arms have
observed members. Arm means and other contrasts can also depend heavily on the outcome
regression because truncation cannot recover variation in treatment probabilities.
A requested estimate may use none of the predictions for the named arm.
Even a constant positive prediction can miss confounding without triggering this warning.
You choose and validate the learners. Check the [held-out treatment predictions](../user-guide/assessment.md#run-one-check-at-a-time)
with `result.diagnostics.nuisance_models()` on a cross-fitted analysis and refit with a
different treatment model.

With a declared mechanism, `conditional_form="known_score"` reports the known-score efficient form
([known treatment mechanism](#known-treatment-mechanism)).

The estimators are `att_estimate` and `atc_estimate` in
[`inference/influence.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/inference/influence.py).

### Population interventions

`NaturalCourseMean` reports $E(Y)$. With a declared reference intervention $a_0$,

$$
\operatorname{PAR}=E(Y)-E(Y^{a_0}), \qquad
\operatorname{PAF}=1-\frac{E(Y^{a_0})}{E(Y)}.
$$

The intervention mean uses the targeted arm mean. With complete outcomes, the natural-course mean
uses the empirical distribution: the estimate is the weighted mean of $Y$, and its influence curve
is $w\{Y-\hat\psi\}$. The complete-data construction follows Díaz Muñoz and van der Laan (2012).
Hubbard and van der Laan (2008), Equation (2), give the two transforms. The missing-outcome
natural-course construction is stated below, and
[PAR and PAF with missing outcomes](#par-and-paf-with-missing-outcomes) gives the attributable
stack.

A TMLE fit whose only target is the complete-outcome natural-course mean, with no baseline
strata, reads the observed law alone. It fits no outcome regression and no treatment mechanism,
and `planned_fits()` counts no learner fit. Beside an arm target, with missing outcomes, or with
baseline strata (whose per-stratum means and simultaneous band take the stratified route), the
mean is reported from a fit that runs the nuisances the other targets need. A diagnostic that
reads a nuisance (`support()`, `truncation_curve()`, `learners()`, `nuisance_models()`) does not
apply to the learner-free fit and raises `CapabilityError`.

PAF is undefined when the observed outcome risk is zero, and raises `DataError` there. A binary
outcome with one value on every row the outcome regression is fitted on raises `DataError` before
any learner, because there is no regression to learn. When that value is zero and PAF is
requested, the message first says that PAF is undefined at zero observed risk. The learner-free natural-course mean of such
an outcome reports the constant, with its interval withheld at the boundary.

The [population-impact example](../examples/population-impact.ipynb) fits the natural-course mean,
PAR and PAF with missing outcomes, cross-fitted, and the controlled direct effect below in sample.

### Missing outcomes and controlled direct effects

With binary outcomes and `delta=`, a group with few responses can widen
a fixed treatment mean, difference or ratio even when the arms share no
followers. The [interval calculation](inference.md#binary-risks-with-missing-outcomes)
uses the targeted risks in that group. When nobody responds, it allows
for sampling noise beyond the possible change in risk. The estimate stays
the same. With rare events and poor overlap, [intervals can widen substantially](policy-ratio-interval.md#missing-outcomes-in-point-estimates).
A response model can hide low response in a subgroup. Check response counts
by treatment and by covariates that could modify response, even if the fit
gives no caution.

For attributable risk and fraction, a responder can contribute to both means.
The [interval](inference.md) combines the two residual contributions before
squaring them. With missing outcomes the two predictions may differ.
For binary PAF at zero tilt, the same group can move both risks. The interval
checks that change using the two targeted predictions, with the observed
outcome in place of the natural prediction for complete data.
For independent binary PAR and PAF, an empty group can shift the risks
while sampling error acts in the same direction. The [interval calculation](inference.md#independent-attributable-intervals)
keeps the two contributions from each person together.

With an observation indicator $\Delta$, let $X=(A,W)$,
$m(X)=E(Y\mid\Delta=1,X)$, and $\pi(X)=P(\Delta=1\mid X)$. Under missingness at random given
$(A,W)$ and response positivity, `NaturalCourseMean` identifies

$$
\psi=E\{m(X)\}, \qquad
D(O)=\frac{\Delta}{\pi(X)}\{Y-m(X)\}+m(X)-\psi.
$$

The estimator fits the logistic fluctuation among respondents with the clever covariate
$1/\pi(X)$. It then averages the targeted outcome regression over every input row. This target
has two nuisance functions: the outcome regression and the response mechanism. It is consistent
when either is correct, and its exact remainder is

$$
R_2(P,P_0)=E_0\left[\left\{1-\frac{\pi_0(X)}{\pi(X)}\right\}
  \{m(X)-m_0(X)\}\right].
$$

For the ordinary first-order interval, the fitted response probability is bounded away from zero.
The estimated influence curve converges in $L_2(P_0)$ inside one Donsker class. The remainder is
$o_P(n^{-1/2})$. A sufficient remainder rate is
$\|\hat\pi-\pi_0\|_{P_0}\|\hat m^\star-m_0\|_{P_0}=o_P(n^{-1/2})$.

The efficiency claim also requires the bounded response fit to converge to $\pi_0$. Clipping cannot
supply that condition below the true response probability on a set with positive probability.

**An arm with no respondent.** Response positivity fails in the sample when an arm holds
positive-weight rows but none of them has an observed outcome. Then $m(a,W)$ is not identified at
that arm, and $\pi(a,W)$ is zero there. Every missing-outcome fit that reads the arm refuses with
a `DataError` before any learner, in sample and cross-fitted: the natural-course mean, PAR and PAF
read every arm a row takes, and an arm-indexed target reads the arms it reports. The same check
runs in each baseline stratum, over the arms the target reads there. A target that does not read
the arm, such as `ey1` alone with no respondent at arm 0, still fits, with or without strata.

#### Stacked CV-TMLE for this target

The cross-fitted implementation uses one package-generated, near-balanced V-fold partition. For
fold $v$, it fits $m_v$ and $\pi_v$ on the training complement. The outcome regression uses only
respondents in that complement. Both nuisances predict only the held-out rows.

One common fluctuation coefficient targets the stacked predictions:

$$
\operatorname{logit}m_{v,\epsilon}(X)
=\operatorname{logit}m_v(X)+\frac{\epsilon}{\pi_v(X)},
\qquad
P_n\!\left[\frac{\Delta}{\pi_v(X)}\{Y-m_{v,\epsilon}(X)\}\right]=0.
$$

Here $v$ is the fold that holds each row. The estimator evaluates the point and influence curve on
the same stacked rows:

$$
\widehat\psi=P_n m_{v,\widehat\epsilon}(X),
\qquad
D_i=\frac{\Delta_i}{\pi_v(X_i)}\{Y_i-m_{v,\widehat\epsilon}(X_i)\}
    +m_{v,\widehat\epsilon}(X_i)-\widehat\psi.
$$

The variance is $P_nD_i^2/n$, the raw second moment of the curve. The score equation and the
plug-in point above give $P_nD_i=0$ to targeting tolerance. This variance therefore equals the
centered-rule variance $\{n(n-1)\}^{-1}\sum_i(D_i-\bar D)^2$ times $(n-1)/n$. The estimate
declares the `"second_moment"` covariance rule, so `covariance()` and contrasts use the same moment. See
[covariance rules](inference.md#covariance-rules).

The estimator needs at least one respondent and one nonrespondent in each training complement. It
checks the sample and then every complement, before either learner receives data. Each failure
raises `DataError`.

| failure | what the message tells you to do |
| --- | --- |
| the sample holds fewer than two nonrespondents | use the in-sample estimator. No fold count or `random_state` can succeed |
| the sample holds fewer than two respondents | none: some arm then has no respondent, which [the identification refusal](#missing-outcomes-and-controlled-direct-effects) states for the in-sample fit too |
| one training complement holds no respondent or no nonrespondent | use the in-sample estimator, or collect more observations at the rare level |

Both messages name the in-sample estimator as `CrossFitting(enabled=False)`. The engine form is
`cross_fit=False`. Change that one setting. The complement message names no redraw. The split is
drawn from the seed alone, so a fold count or a seed that happens to fit was chosen by reading the
values the split must not read.

`stratify_by="none"` is the default, and it is the only policy any fit that draws a split accepts.
A non-collaborative in-sample fit draws no split, so it keeps whichever policy the declaration
carries and applies none of it. The
[fold and outcome-scale rules](cv-tmle.md#fold-and-outcome-scale-rules) give the refusals in full.

Cross-fitting removes the Donsker condition on the initial nuisance classes. It does not remove
response positivity, $L_2(P_0)$ convergence of the estimated curve, or the second-order condition.
The common coefficient must converge. Its finite-dimensional fluctuation class must satisfy the
source's entropy condition.

The fold-specific remainder is

$$
R_{2,v}=P_0\!\left[
  \left\{1-\frac{\pi_0(X)}{\pi_v(X)}\right\}
  \{m_{v,\widehat\epsilon}(X)-m_0(X)\}
\right].
$$

The stacked remainder $\sum_v(n_v/n)R_{2,v}$ must be $o_P(n^{-1/2})$. The corresponding product
rate for the response and targeted outcome errors is sufficient.

After relabeling the response indicator as its treatment, Levy (2018) supplies the stacked update
and whole-sample plug-in in its abstract. Levy's Section 3.1 supplies the asymptotic expansion
after the pooled score is solved. Zheng and van der Laan (2011), Sections 2 and 2.1, supply the
training-complement nuisance construction and the untargeted empirical-distribution component.
Their Theorem 2 gives the partial-targeting expansion and its conditions. The
[CV-TMLE reference](cv-tmle.md) gives the fold-weighting boundary.

No treatment mechanism enters either implementation of the scalar `ey_obs`. Both fits require
iterative unweighted logistic targeting. The treatment may have two or more arms. The covariate of
the natural course is $(A,W)$, so the number of arms changes nothing in the derivation.

The in-sample fit admits fixed analysis weights (`weights=`) and clusters (`id=`), with the rules of
[weights, strata, and clusters](#weights-strata-and-clusters). The stacked fit covers unweighted
iid rows. With three or more arms, the stacked fit also needs two respondents in each arm in the
sample and one in each training complement. It checks this before any learner and raises
`DataError` otherwise.

| fit | outcome | cross-fitting declaration |
| --- | --- | --- |
| ordinary | binary, or continuous with fixed `q_bounds` | `CrossFitting(enabled=False)` |
| stacked | binary | `CrossFitting(enabled=True, n_folds=10, repeats=1, stratify_by="none", targeting_scheme="pooled", fold_evaluation=False, split_plan=None)`. `n_folds` must be 2 or more. The registered study uses 10 |

One fold is the in-sample estimator. `CrossFitting(enabled=True, n_folds=1)` is therefore refused
when the declaration is constructed, with `MethodConfigurationError`. The engine raises
`ValueError` for the same input. The refusal stops that estimate from being reported under the
stacked contract and its second-moment covariance rule.

[Missing-outcome natural-course contracts](scope-and-refusals.md#missing-outcome-natural-course-contracts)
lists every refusal for both fits. The same refusals apply to a fit that reports `ey_obs`, PAR
or PAF beside arm targets. The source for the ordinary fit is
Díaz, Carone and van der Laan (2016), Section 2 and Equations (1)–(5). The registered
[ordinary missing-outcome natural-course TMLE study](method-evidence/ordinary-missing-outcome-natural-course-tmle.md)
checks both robustness halves, targeting, complete-case controls, root-$n$ behavior, efficiency,
and interval calibration. It also compares both laws with the R `tmle` 2.1.1 population-mean path.
The separate
[stacked missing-outcome natural-course CV-TMLE study](method-evidence/stacked-missing-outcome-natural-course-cvtmle.md)
checks the cross-fitted estimator under its own contract.

For arm-indexed counterfactual means, the outcome residual instead carries the inverse product of
the treatment mechanism $g(A\mid W)$ and the observation mechanism $\pi(A,W)$. That
missing-at-random composition needs positivity of both mechanisms wherever the intervention places
mass. Missingness is a design role. Missing adjustment values are not covered. A missing treatment
is covered only when it is declared, as the next paragraph says.

**A missing treatment.** Declare the treatment observation indicator with `treatment_delta=<column>`
on `fit()` or `CausalData`, `treatment_missingness=<column>` on `PointTreatment`, or `DeltaA=` on
`tmle()`. The indicator is 1 where the treatment is recorded. The package does not infer a missing
treatment from a missing value. The fit then runs the composite TMLE for the arm means and their
contrasts. For arm $a$ its clever covariate is $C_a / g_{c,a}$, with the composite indicator
$C_a = \Delta_A \Delta 1\{A = a\}$ and the composite mechanism
$g_{c,a}(W) = P(\Delta_A = 1 \mid W)\,g(a \mid \Delta_A = 1, W)\,\pi(a, W)$. The table gives
the conditions, and the [DR-TMLE contract](dr-tmle/theorem.md#observational-missing-data-the-composite-indicator)
gives the argument.

| condition | statement |
| --- | --- |
| treatment missing at random | $Y(a)$ is independent of $\Delta_A$ given $(A, W)$. The recording may depend on $A$ |
| outcome missing at random | $Y$ is independent of $\Delta$ given $(A, \Delta_A = 1, W)$ |
| composite positivity | $g_{c,a}(W) > 0$ for every arm |
| fit | in sample, `cross_fit=False`; `W` complete on every row |

The recording may depend on the treatment, so $P(A = a \mid W)$ is not identified. The ATT, the
ATC, `ey_obs`, the PAR and the PAF each read the treatment law of every row, and the fit refuses
each one by name. The default and `"all"` target lists drop them. Fixed weights, clusters, baseline
strata and the bootstrap are admitted, with the rules of the next section.

For a declared intermediate $Z$, `ControlledDirectEffect(intermediate=z)` targets the treatment
contrast with $Z$ fixed at $z$. The intermediate is binary, and $z$ is one of its column's two
values: the data codes the column to 0/1 by sorted value, and the fit maps $z$ onto its code, so
`intermediate=1` on a 1/2 column holds $Z$ at 1. A value the column does not take raises
`DataError`. `result.intermediate_value` is the code; `summary()` and the `intermediate` column of
`to_frame()` report the column value.

Its clever covariate composes the treatment, intermediate, and
observation mechanisms. This is a controlled direct effect at a specified level. It is not a
mediation decomposition. Its projection onto a basis of baseline modifiers,
`ControlledDirectEffect(intermediate=z, contrast=ConditionalContrast(..., model=basis))`, is in
[Conditional effects](conditional-effects.md#controlled-direct-effects).

**Double robustness differs between these targets.** The natural-course mean is consistent if
$m$ is right or if $\pi$ is right. An arm-indexed target with missingness is consistent if $Q$ is
right, or if the *product* $g\pi$ is right. A correct treatment mechanism buys nothing on its own
when the response mechanism is wrong, and errors in the two mechanisms can cancel exactly.

Arm-indexed and controlled-direct-effect implementation:
[`estimators/direct_effect.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/estimators/direct_effect.py).
Diaz and van der Laan (2017) supplies the randomized-trial missing-outcome construction. The
composite construction is in
[`estimators/composite.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/estimators/composite.py).
[Stacked CV-TMLE for arm-indexed targets](#stacked-cv-tmle-for-arm-indexed-targets) states the
cross-fitted contract and its evidence.

### Which estimates a study scored

One fit reports every arm mean and every contrast with the reference, and evidence for one of them
does not carry to another. An error common to two arms cancels in their difference and stays in
each mean and in both ratios. Two calibrated means do not calibrate their difference, whose
variance reads their covariance.

So each support row of the table below lists the functionals of the arms that its studies scored, by
arm code. Any other estimate of such a fit reads `experimental`, with a reason that names the
measured ones. The number, the standard error and the interval do not change.

The `D10` rows cover in-sample fits of static arms with a binary outcome: a `TMLE` or `DRTMLE` with
both the treatment and the outcome missing for some rows, and a two-arm `DRTMLE` with only the
outcome missing and an observational treatment. The other rows cover complete-data `TMLE` fits of
two arms, each at settings whose study scored the difference alone.

The [observational missing-data study](method-evidence/observational-missing-data-dr-tmle.md)
scored the `DRTMLE` rows and one difference of each `TMLE` row. The
[arm-functional study](method-evidence/composite-tmle-targets.md) scored every functional of the
`TMLE` rows, and the comparison of codes 1 and 2 on the three-arm `DRTMLE`.

| row | fit | functionals scored |
| --- | --- | --- |
| `D10.tmle_outcome_treatment` | `TMLE`, two arms | both means, the difference and both ratios |
| `D10.tmle_three_arm` | `TMLE`, three arms | the three means, and the difference and both ratios of every pair |
| `D10.outcome`, `D10.outcome_treatment` | `DRTMLE`, two arms | both means, the difference and both ratios |
| `D10.three_arm` | `DRTMLE`, three arms | the three means, and the difference and both ratios of every pair |
| `T04` | `TMLE` with `targeting_scheme="fold"` and `cv_evaluation=True` ([study](method-evidence/fold-targeted-point-treatment-cv-tmle.md)) | the difference |
| `T53.stacked.binary`, `T53.stacked.bounded` | stacked `TMLE` with `outcome_by_arm=True` ([study](method-evidence/option-outcome-by-arm.md)) | the difference |
| `T54.stacked` | stacked `TMLE` with `treatment_adjustment=` ([study](method-evidence/option-treatment-adjustment.md)) | the difference |

A code is the position of an arm in the sorted treatment labels. A comparison also matches when it
is reversed, because the reversal only changes the sign of the estimate, or of the log ratio, and of
its curve.

`ratio()` is read as the ratio of its two means, whatever `name=` it is given. It can read
`supported` only at the 95% level, the one level the studies scored. One of the two arms must also
be the fit's reference, because the interval must match
[a ratio of the fit](inference.md#transformed-parameters).

A `contrast()` is an arbitrary function that no study scored, so it is experimental on these rows. So
is a direct call of a function in `cleverly.inference.results`, such as `smooth_contrast` or
`linear_functional`, which sees the estimates and not the fit.
Request the difference as `ate` to read its own label.
`tests/unit/test_measured_target_inventory.py` compares the list with the studies' committed
artifacts, and `tests/unit/test_point_measured_targets.py` pins the label of every reported name.

### PAR and PAF with missing outcomes

With missing outcomes, PAR and PAF compare two parameters of one observed law. The reference arm is
$a_0$, and $g(a\mid W)=P(A=a\mid W)$:

$$
\psi_{\mathrm{obs}}=E\{m(A,W)\},\qquad \psi_{a_0}=E\{m(a_0,W)\},\qquad
\operatorname{PAR}=\psi_{\mathrm{obs}}-\psi_{a_0},\qquad
\operatorname{PAF}=1-\psi_{a_0}/\psi_{\mathrm{obs}}.
$$

Each parent is a shipped estimator. The natural-course mean is the estimator above. The arm mean
is the missing-outcome arm mean of the previous section, with the clever covariate
$1\{A=a_0\}/\{g(a_0\mid W)\pi(a_0,W)\}$. The fit solves the two fluctuations separately, from
one initial fit. It then reports every estimate from one stack on the same rows. The table gives
each step.

| step | statement |
| --- | --- |
| stack | both parents are asymptotically linear on the same rows, with curves $D_{\mathrm{obs}}$ and $D_{a_0}$, so the pair is jointly normal with the covariance of the same-row curves |
| PAR | linearity: $D_{\mathrm{PAR}}=D_{\mathrm{obs}}-D_{a_0}$ |
| PAF | the delta method: $D_{\mathrm{PAF}}=-D_{a_0}/\psi_{\mathrm{obs}}+\psi_{a_0}D_{\mathrm{obs}}/\psi_{\mathrm{obs}}^2$ |
| targeting | each parent keeps its own fluctuation. The stack needs only that each parent is asymptotically linear, so separate targeting is valid |
| weights | a fixed weight defines a tilted law, and both curves carry the weight |
| clusters | the cluster is the unit, and both curves are summed within each cluster |

The two points are plug-ins of two different targeted regressions. The report is therefore not one
substitution estimator, and $\hat\psi_{\mathrm{obs}}$ need not equal
$\sum_aP_n[1\{A=a\}\hat m^\star_{\mathrm{mean}}(a,W)]$. Validity does not depend on that
equality. Each coordinate is the shipped estimator: the joint `ey_obs` equals the scalar fit, and
each arm mean equals the arm-only fit (`tests/unit/test_attributable_mar_stack.py`). The
covariance, a contrast and the default band read the cross-covariance of the two curves. On the
registered law their correlation is 0.775.

| condition | from |
| --- | --- |
| iid rows, or independent clusters as the units, with optional fixed analysis weights; one outcome regression $m$ fitted on respondents; $\pi(A,W)$ and $g$ fitted on all rows | both parents |
| missing at random, $Y\perp\Delta\mid A,W$; consistency and $Y(a_0)\perp A\mid W$ for the reference arm | both parents. The natural course needs no treatment exchangeability |
| response positivity $\pi(A,W)>0$, and product positivity $g(a_0\mid W)\pi(a_0,W)>0$ | the natural course; the reference arm |
| each parent's remainder is $o_P(n^{-1/2})$: $E_0[(1-\pi_0/\hat\pi)(\hat m-m_0)]$ and $E_0[(1-g_0\pi_0/(\hat g\hat\pi))(\hat Q-Q_0)(a_0,\cdot)]$ | Díaz, Carone and van der Laan (2016), Equation (3); the arm-mean remainder |
| in sample, the Donsker conditions of each parent. Stacked, each parent's stacked remainder | the parents |
| PAF: a binary outcome, and $\psi_{\mathrm{obs}}$ bounded away from zero | the delta method |

PAR and PAF are consistent if $m$ is consistent, or if both $\hat\pi$ and the product
$\hat g\hat\pi$ at $a_0$ are consistent. A correct product with a wrong $\hat\pi$ rescues the
reference arm and not the natural course. `tests/unit/test_remainder_attributable_mar.py` checks
this case on an exact law. The PAF uses the shipped denominator rule. It raises when
$\hat\psi_{\mathrm{obs}}\le0$, and no other guard is added. `res.ratio("ey0", "ey_obs")` gives the log-scale interval of
$1-\operatorname{PAF}=\psi_{a_0}/\psi_{\mathrm{obs}}$ from the same-row curves.

The table gives the admitted fits. Each fit is `TMLE` or `TMLEMethod`. A request that reads the
natural course beside arm targets takes this route: `par`, `paf`, or `ey_obs` beside any arm mean,
contrast, or, in sample, the ATT and the ATC.

| fit | admitted |
| --- | --- |
| in sample | two or more arms; binary outcome, or PAR with a continuous outcome and fixed `q_bounds`; fixed `weights=` and `id=` |
| stacked | the binary outcome, two or more arms, unweighted iid rows, and both stacked contracts: this one and the [arm-indexed contract](#stacked-cv-tmle-for-arm-indexed-targets) |

`estimands="all"` keeps its arm-only target list with missing outcomes. A joint fit adds a second
fluctuation, so it is a named request. The refusals keep their reasons:

| composition | reason |
| --- | --- |
| `DRTMLE`, `CTMLE` other than the per-arm `oat` design | no DR-TMLE natural-course mean ships, and no selector-based or shared-design collaborative one. The per-arm `oat` design reports a point estimate. Its observation factor is `P(Delta = 1 \| A, Qbar(A, W))`, read at the realised arm ([collaborative TMLE](collaborative-tmle.md#baseline-strata-and-missing-data-in-the-per-arm-design)). `DRTMLE(guard=())` is the ordinary TMLE, and the message says to use `TMLE`. [X50](../roadmap.md#x50-further-dr-tmle-compositions) part (c) tracks the DR-TMLE natural-course mean, and [X51](../roadmap.md#x51-c-tmle-point-estimates-for-further-targets) part (a) the C-TMLE point estimates |
| stacked PAR, PAF, or `ey_obs` beside arm targets, with baseline strata | the arm-indexed stacked contract runs baseline strata under the experimental label. The finite-partition step qualifies, and it needs a witness and a registered cell ([X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants) part (e)) |
| `n_bootstrap > 0` | the fit runs and carries the experimental label. [X55](../roadmap.md#x55-bootstrap-extensions) part (a) holds the in-sample fit, and [F2](../roadmap.md#f2-targeted-bootstrap-inference) the stacked fit |
| stacked `weights=` or `id=`, stacked continuous outcome, fold evaluation, repeats | the fit runs and carries the experimental label. The stacked contracts cover unweighted iid rows and a binary outcome ([X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants) parts (a), (b) and (e)). Fold targeting stays refused |

The registered
[missing-outcome attributable-effect TMLE study](method-evidence/missing-outcome-attributable-effects-tmle.md)
checks the stack on two laws, both robustness halves, the product-only case, calibration of PAR and
PAF, the default band, and fixed weights and clusters. It pairs every scenario with R `tmle` 2.1.1.

### Stacked CV-TMLE for arm-indexed targets

Ordinary TMLE cross-fits arm-indexed means and contrasts with missing outcomes under one stacked
CV-TMLE contract. The contract applies to a fit when all of the conditions below hold
(`_is_arm_indexed_missing_crossfit` in `estimators/tmle.py`):

- the outcome is missing for at least one row;
- `CrossFitting(enabled=True)`;
- the parameters are indexed by the arms of a discrete treatment;
- the design declares no intermediate; and
- the request is not the scalar `NaturalCourseMean`.

The shift, incremental, regime, MSM, and controlled-direct-effect fits are outside this contract.
The scalar natural-course mean has its own contract above. A fit that reports `ey_obs`, PAR or PAF
beside arm targets meets both contracts, and it may also request `ey_obs`, `par` and `paf`.

The table gives the admitted settings. Before fold generation, the fit refuses a departure from
each row except the band settings in the inference row. The table leaves other settings open, for
example the learners and `g_bounds`.
[Missing-outcome arm-indexed contract](scope-and-refusals.md#missing-outcome-arm-indexed-contract)
lists each refusal and its order.

| setting | admitted |
| --- | --- |
| estimator | `TMLE` or `TMLEMethod` |
| targets | `ey`, `ey0`, `ey1`, and `ate`. `rr` and `or` for a binary outcome. With K arms, `ey` reports `ey[a]` for each arm, and `ate`, `rr`, and `or` compare each non-reference arm with the reference arm |
| treatment | two or more arms |
| outcome | binary, or continuous with a fixed `q_bounds` equal to the known outcome support |
| folds | package-generated, `stratify_by="none"`, `n_folds` of at least 5, `repeats=1`, and `split_plan=None` |
| targeting | `Targeting(fluctuation="logistic", algorithm="iterative", target_weights=False)`, with `targeting_scheme="pooled"` and `fold_evaluation=False` |
| rows | unweighted iid rows, with no clusters and no baseline strata |
| inference | pointwise influence-curve Wald intervals with the [arm leverage correction](inference.md#arm-leverage-correction), and `n_bootstrap=0`. The simultaneous band is on by default. It admits every `multiplier_kind`, both band scales, both band references and a custom `n_multiplier`. The registered study measures only the default band (Mammen multiplier, logit scale, normal reference, 10,000 draws), so a band with another kind, scale or reference, or fewer draws, reads `experimental` while the pointwise intervals keep their label |

`CrossFitting` defaults to `stratify_by="none"`, so this contract's fold policy needs no setting.
The default estimand list of a two-arm fit includes `att` and `atc`, so a two-arm fit must name its
estimands. Unstratified folds and a prespecified `q_bounds` are not special to this contract. The
[fold and outcome-scale rules](cv-tmle.md#fold-and-outcome-scale-rules) apply them to every
cross-fitted fit, because the audit found no result for treatment-stratified folds and none for an
outcome scale taken from held-out rows.

**The joint vector.** For fold $v$, the fit trains $Q_v$ on the respondents of the training
complement, and it trains $g_v$ and $\pi_v$ on the whole complement. Each nuisance predicts only
the held-out rows. One logistic fluctuation has one coefficient for each arm. The clever
covariate for arm $a$ is

$$
H_a(O)=\frac{\mathbb 1\{A=a\}\,\Delta}{g_v(a\mid W)\,\pi_v(a,W)}.
$$

The fluctuation fits on the respondents only. Each row has at most one nonzero column
(`src/cleverly/fluctuation/submodel.py`). The arm-$a$ counterfactual prediction moves by
$\epsilon_a/\{g_v(a\mid W)\pi_v(a,W)\}$ on the logit scale. The point and the curve for arm $a$ are

$$
\widehat\psi_a=P_n Q^\star_v(a,W),
\qquad
D_{a,i}=\frac{\mathbb 1\{A_i=a\}\Delta_i}{g_v(a\mid W_i)\pi_v(a,W_i)}
  \{Y_i-Q^\star_v(a,W_i)\}+Q^\star_v(a,W_i)-\widehat\psi_a.
$$

For a continuous outcome, $Y$ enters on the scale that `q_bounds` fixes, and the fit reports the
original units. Each `ate`, `rr`, and `or` is a function of two coordinates of the joint vector.
Its curve is the delta-method combination of the two same-row arm curves, with ratios on the log
scale. The gradient and the Hessian separate by arm, but the line search and the stopping rule act
on the whole vector. The joint fit therefore equals separate per-arm fits to solver tolerance only.

**The centered rule and the band.** Each estimate declares the `"centered"` covariance rule. The
variance is $\operatorname{var}(D_a)/n$ with the $n-1$ denominator. `covariance()` and
`contrast()` use the sample covariance of the same-row curves. See
[covariance rules](inference.md#covariance-rules). The stacked natural-course mean keeps the
`"second_moment"` rule. The two rules agree to first order. The reported standard error and the
interval then take the [arm leverage correction](inference.md#arm-leverage-correction), which
widens the variance by a multiplier (set by the smallest arm on independent rows, and
[arm by arm](inference.md#clustered-arm-estimates) on a clustered fit) and reads the interval from
a $t$ at the correction's degrees of freedom. `covariance()` scales each estimate's row and column by the
square root of its multiplier.

`TMLE.retarget` applies this correction to the supplied split at the requested bounds.
Use its interval directly. For a [repeated fit](cv-tmle.md), the interval for one split
excludes variation across splits.

A band is built by default: `Inference(simultaneous=None)` asks for one wherever the fit defines
one. A repeated fit with `repeats` above 1 defines none and reports pointwise intervals. The
exceptions are an effect-modification projection (`median_bands`) and a learned rule's stratified
value band. An explicit `simultaneous=True` on a repeated fit refuses. It refuses before any
learner when the fit's targets already show several estimates, and otherwise where the band would
be built.

The band draws multipliers on the matrix of centered curves. The default multipliers are Mammen's, and `multiplier_kind="rademacher"` or `"normal"` also
fits. The band takes the max-t quantile of those draws, scaled by the pointwise standard errors,
and by default builds the limits of a probability on its logit scale
([the band scale](inference.md#the-band-scale)). `band_reference="t"` reads each estimate's
slice on its own Student $t$ reference; [the t reference](inference.md#the-t-reference) lists
the rows a registered study licenses it on.

The band rests on two results. The first is the joint expansion of Zheng and van der Laan
(2011), Theorem 2. The second is a conditional multiplier central limit theorem for a fixed number
of estimands. No reviewed paper states this band. The
[audit record](../references.md#point-treatment-and-stochastic-interventions) gives the support
chain for each step.

**The preflight.** After fold generation and before any learner call, the fit checks the minimum
content below. A failure raises `DataError`, and the message names the remedy in the last column.
In that column, "in sample" is `CrossFitting(enabled=False)`. The engine form is
`cross_fit=False`.

| scope | minimum content | remedy the message names |
| --- | --- | --- |
| sample | two respondents, two nonrespondents, and two respondents in each arm | fit in sample. An arm the target reads with no respondent meets [the identification refusal](#missing-outcomes-and-controlled-direct-effects) first, which names no in-sample remedy |
| sample, binary outcome | two respondents with each outcome | fit in sample. With no respondent at one outcome, no remedy: an in-sample fit sees the same single class |
| sample, each role whose learner is a package `SuperLearner` with a classification task | three rows in each class of the role target | replace that learner. With exactly two rows in the class, the message also names fit in sample |
| each training complement | one respondent, one nonrespondent, one row in each arm, and one respondent in each arm | fit in sample, or collect more observations at the rare level |
| each training complement, binary outcome | both outcome classes among the respondents | the same as the row above |
| each training complement, each role whose learner is a package `SuperLearner` with a classification task | two rows in each class of the role target. A binary outcome role asks it only of a class the complement holds: with none, the regression is the value and no Super Learner runs ([one value](#a-binary-outcome-regression-with-one-value)) | the same as the row above |

The role targets are the outcome among respondents (per arm under `outcome_by_arm=True`), the response indicator, and the treatment. The
outcome target is the scaled outcome that the fit trains on. A complement failure names the repeat
and the fold. It names no redraw, because the split reads no treatment and no outcome, and a fold
count or a seed that happens to fit was chosen by reading them.

A cross-fitted fit outside this contract runs the same three questions under
`_preflight_training_support`. It asks that each arm appear in at least two independent units,
that each training complement hold every arm and both observed outcome classes of a binary
outcome, and that a package classification `SuperLearner` hold two rows of each class in each
complement. A plain `TMLE` of a discrete treatment without a learned rule asks less of the
outcome: each class in one independent unit, and nothing of a complement, whose regression takes
the [one-value rule](#a-binary-outcome-regression-with-one-value) when it holds one class. The
independent unit is the row, and it is the *cluster* when `id=` declares one. The
[fold and outcome-scale rules](cv-tmle.md#fold-and-outcome-scale-rules) give every message.

Each sample row is the least count that some partition can satisfy. A class with $c$ rows puts at
least one row in some validation fold, so that fold's complement holds at most $c - 1$. With
`n_folds` equal to $n$, every complement drops exactly one row and holds $c - 1$. A complement
minimum of $k$ therefore needs $c \ge k + 1$ in the sample, and no fold count or `random_state`
rescues a smaller sample. The comment above the check in `src/cleverly/estimators/tmle.py` gives
the same argument.

A `SuperLearner` fitted in sample runs its own stratified split over all $c$ rows. That split
needs two rows in each class, so the in-sample remedy holds for a Super Learner class only at
$c = 2$.

The last row follows from the package `SuperLearner`. For a classification task, its inner split
stratifies on the learner target (`src/cleverly/learners/super_learner.py`), and the fold resolver
raises when a class has one member (`src/cleverly/learners/crossfit.py`). With two rows in each
class, every inner training set holds both classes. A classification role passes its task to a
`SuperLearner` with `task=None` (`resolve_learner`), so that learner counts too, at any number of
arms. The default learner for a binary role is a classification `SuperLearner`, so the rule
applies when you pass no learner.

The preflight reads the resolved learner of each role and fits nothing. It cannot see a
`SuperLearner` nested inside a user pipeline or another wrapper. That learner can still fail
inside the fit with too few rows in a class.

**Sources and evidence.** Díaz and van der Laan (2017), Section 2.1 and Equation (1), give the
per-arm curve. Gruber and van der Laan (2012), Section 2.3, give the clever covariate for a
generic arm, and their Appendix A gives each contrast. Zheng and van der Laan (2011), Section 2
and Theorem 2, give the vector parameter and the training-complement construction. Levy (2018)
gives the stacked update and the whole-sample plug-in. The
[audit record](../references.md#point-treatment-and-stochastic-interventions) gives each locator.

| evidence | what it checks |
| --- | --- |
| [stacked arm-indexed missing-outcome CV-TMLE study](method-evidence/stacked-arm-indexed-missing-outcome-cvtmle.md) | truth tests, paired R `tmle` 2.1.1 comparisons, calibration, band joint coverage, union-model cells, and overfitting controls on two-arm and three-arm laws. |
| `tests/unit/test_arm_indexed_stacked_mar.py` | each refusal and preflight row with zero learner calls, and nonzero witnesses with deliberate mutations for the fluctuation, the mask, both inverse factors, the contrasts, the covariance, the band, the held-out scale, and training-set leakage |

### Weights, strata, and clusters

A stratum estimate embedded in the full fit shares the fit's positive row count with
other estimates, including rows outside the stratum. A separate subset fit counts its
own rows. Each bootstrap refit counts positive-weight occurrences, including repeats.
A saved estimate retains the count for [covariances and contrasts](inference.md#influence-curve-variance).

Deleting zero-weight rows before fitting can change folds, penalty strength, tree sizes
or internal cross-validation. For an analysis on the reduced data, remove those rows
before generating splits. Check that the learners handle the weights as intended.

For a discrete point treatment, an arm held only by rows of weight zero cannot identify
its counterfactual mean. The fit raises `DataError` before fitting a learner. The check
uses the original arm labels and covers references, requested strata, training sets in
every repeat, and the selection and inner splits of collaborative TMLE. A single-arm
mean or a known regime needs only the arms it uses. The natural-course mean alone
does not request any counterfactual arm. Guarded DR-TMLE also needs training data
for its [arm-specific reduced regressions](dr-tmle/supported-estimands.md#complete-arm-requests).

A bootstrap or subset refutation discards a draw that loses the last positive weight
on a required arm. A survey refit records a failed replicate and withholds the interval
under the [replicate-weight rules](replicate-weights.md).

Fixed observation weights define the tilted target law $dP_w=w\,dP/E_P(w)$. They are used in the
nuisance losses, in targeting, in the plug-in average, and in the influence-curve covariance.
The registered [weighted point-treatment study](method-evidence/weighted-point-treatment-tmle.md)
checks that construction against R `tmle` and includes an omitted-weight control that recovers the
exact selected-population target.
The [learned-nuisance weighted study](method-evidence/learned-weighted-point-treatment-tmle.md)
also fits both nuisance regressions with those weights. Its learner-only control separates the
target and selected plug-ins, while weighted targeting repairs the control under a correct
treatment mechanism.
[An interview of a sample of patients](../examples/sampling-weights.ipynb) fits the weighted ATE
on a sample selected by a recorded covariate.

`strata=` produces stratum-specific parameters. A stratum parameter is the marginal parameter of
the law given $S=s$, for a fixed partition $S$ of the adjustment columns with $P(S=s)>0$. Every
target group solves one score block $I(S=s) H_s / P_n(S=s)$ for each equation of its targeting.
Each stratum curve is $I(S=s) D_s / P_n(S=s)$. With clusters, its variance reads the rows and the
clusters of the stratum alone ([unequal cluster sizes](inference.md#unequal-cluster-sizes)). The table gives the construction of each group.

| target group | stratum construction |
| --- | --- |
| arm means and contrasts, ATT, ATC, PAR, regimes, shifts, MSMs under every link, the natural-course mean in sample and stacked | the blocks in one pooled fluctuation |
| incremental interventions (`incremental=`) | outcome blocks and treatment-mechanism blocks, alternating until both settle |
| continuous-dose MSMs | as the MSMs above; a dose has no arm share |
| a shift with a data-tuned cap | the blocks in one pooled fluctuation, with each stratum's tuner fitted on that stratum's rows and its tuning term added to the stratum curve |
| `DRTMLE` at a non-empty `guard` | every equation and tilt in blocks, with every reduced regression fitted inside each stratum |

A tuned cap inside strata estimates $\Phi_s(\theta_s)$, the mean under the cap tuned on the
stratum's own dose law. Its tuning term is $\partial\Phi_s/\partial\theta_s'\,\mathrm{IF}_{\theta,s}$
with the stratum's conditional quantile influence function, so the prefactor $I(S=s)/P_n(S=s)$
enters once. The marginal row, labelled `ey_policy[<name>, stratum caps]`, is the
$P_n(S=s)$-weighted mixture. It estimates the mean under the policy whose cap is each stratum's
own quantile, which is not the parameter of the unstratified `DoseQuantile` fit, whose cap is the
pooled quantile.

The marginal estimate of an alternating group is the $P_n(S=s)$-weighted mixture of the stratum
estimates. A linked MSM is the exception: its marginal coefficients come from their own
fluctuation, because each stratum block reads that stratum's coefficients. The stratum
coefficients are the coefficients of one MSM with the expanded design $(I(S=s)\varphi)_s$, whose
projection loss separates by stratum. The marginal estimate of a stratified `DRTMLE` fit reduces
on $(g_n(W), S)$, so it differs from the unstratified fit. The
[DR-TMLE estimands page](dr-tmle/supported-estimands.md) states the conditions under which it is
valid.

The extension is the finite-partition step of each base result: Kennedy (2019), Theorem 2 of
arXiv v3, for the incremental curve; the package's least-squares projection for MSMs; Díaz,
Carone and van der Laan (2016) for the natural course; Benkeser et al. (2017), Theorem 1, for
DR-TMLE. Each stratum inherits the base result's conditions inside the stratum. The
[baseline-strata study](method-evidence/stratified-point-treatment-tmle.md) measures the arm
targets against an exact law and pairs them with R `tmle3` `tmle_stratified`.

Exact-law tests pin each new construction: `tests/unit/test_stratified_incremental_exact.py`,
`tests/unit/test_stratified_msm_exact.py`, `tests/unit/test_stratified_continuous_msm_exact.py`,
`tests/unit/test_stratified_natural_course_exact.py` and
`tests/unit/test_stratified_drtmle_exact.py`. Three registered studies measure them: the
[stratified incremental MSM study](method-evidence/stratified-incremental-msm.md), the
[stratified identity-link MSM study](method-evidence/stratified-msm-identity.md), and the
[stratified DR-TMLE study](method-evidence/stratified-dr-tmle.md).

With `cv_evaluation=True` a stratified fit reports the arm means, their linear contrasts, the
regime means and their contrasts, and the [learned-rule value](#learned-rules).
Each stratum estimate is the $1/V$ average of the stratum
plug-ins of the validation folds. Each fold's stratum curve divides by the fold's own share
$P_{n,v}(S=s)$, and the update weights solve each reported stratum score
([fold evaluation with baseline strata](cv-tmle.md#the-algorithm-as-implemented)). The marginal
estimate is $\sum_s P_n(S=s)\hat\psi_s$, whose own score the fold-local stratum weights leave
unsolved. With `repeats > 1` that identity holds on each draw, and the reported marginal is the
median of the draws' mixtures. The learned-rule value takes the mean over draws instead, which
keeps the identity.

`tests/unit/test_fold_evaluated_strata_exact.py` checks the construction on an exact law. The
[stratified fold-evaluated study](method-evidence/fold-evaluated-strata.md) calibrates the arm
means and the ATE at n = 1,000 with five folds and three strata, so that fit reads supported with
exactly five folds, `repeats=1` and pointwise intervals. The regime means, `repeats` above 1 and the simultaneous band
read experimental ([X28](../roadmap.md#x28-fold-evaluated-cv-tmle-with-baseline-strata)). The
learned-rule value within strata has its own study
([baseline strata of a learned rule](#learned-rules)).

These requests with `strata=` refuse before any learner:

| request | reason |
| --- | --- |
| `targeting_scheme="fold"` | fold targeting fits the fluctuation on the validation rows. Montoya et al. (2023), Section 3.2, Step 2(c), publish that update, and the package does not implement it with strata. [X61](../roadmap.md#x61-fold-targeting-and-fold-evaluation) part (b) holds this composition |
| `cv_evaluation=True` with a target other than the arm or regime means and their contrasts or the learned-rule value, a missing outcome, an intermediate variable, or `id=` | the fold-evaluated stratum construction is derived and checked for those means on complete data with rows as the unit. The ATT, the ATC, the population-intervention targets, incremental and policy targets each need their own construction, and the clustered stratum variance and its $t$ reference are unchecked ([X28](../roadmap.md#x28-fold-evaluated-cv-tmle-with-baseline-strata)). Ratios and MSM coefficients keep their [X61](../roadmap.md#x61-fold-targeting-and-fold-evaluation) refusal under `cv_evaluation=True` |
| `cv_evaluation=True` and a drawn validation fold with no row of a stratum, or no row of an arm inside a stratum | the fold has no stratum plug-in or share, or it adds nothing to that arm's stratum score. The check reads the drawn split before any learner and raises `DataError` |
| an incremental target with a stratum that lacks a treatment arm | the stratum's treatment-mechanism equation may have no finite root. It has none only if some direction of the covariate separates, which depends on the fitted outcome regression, so the guard reads the data alone |
| an MSM whose design is singular inside a stratum | the stratum projection is not one coefficient vector; the shipped rank rule decides |
| a `DRTMLE` stratum with no trainable rows of an arm in some training complement | its reduced regressions cannot be fitted inside the stratum |
| a stacked PAR, PAF, or `ey_obs` beside arm targets | the arm-indexed stacked contract refuses strata. The step qualifies, and it needs a witness and a registered cell ([X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants) part (e)) |

`cluster=` changes the independent unit for covariance and fold construction, and it does not
change the estimand. The estimand is the row-weighted mean $\mu_I$ of Wang, Park, Small and Li
(2024), Section 2, at equal or unequal cluster sizes. Pass `weights` equal to one over the
cluster size to estimate the cluster-average mean $\mu_C$. Below 40 effective clusters
([the effective number of clusters](inference.md#the-effective-number-of-clusters)) the interval
uses a Student $t$ reference, a fold-evaluated estimate uses $t_{J-V}$ at every
cluster count, an estimate of inverse-propensity arms also reads the
[degrees of freedom of its arms](inference.md#clustered-arm-estimates), and below 3 clusters the
fit withholds the interval ([clusters](inference.md#clusters)).

Without a learned rule, `cv_evaluation=True` checks the denominator mass across clusters
of positive total weight before fitting any learner. The means and the ATE use total weight,
or row count without weights. The ATT checks each non-reference arm and the ATC checks
the reference arm. The default sums weights in that arm even with declared probabilities.
`conditional_form="known_score"` instead sums the declared probabilities of that arm,
weighted by observation weight, across the cluster. For unequal masses, the
[`api_redirection` refusal](cv-tmle.md#clusters-of-unequal-mass) recommends
`cv_evaluation=False` to estimate the same parameter from the pooled folds.

A fit with a declared missing treatment admits fixed weights, clusters and baseline strata, as the
missing-outcome TMLE does. The weights tilt the law, and the composite mechanism is the tilted
law's mechanism, because every factor is fitted with weighted loss. A cluster stays the unit of
the covariance. Each stratum's score block uses the composite covariate.

A grouped fold draw permutes the distinct cluster labels and cuts them into near-equal parts, so
every row of a cluster lands in one fold. The cluster is then the independent unit the preflight
counts, so each arm must appear in two distinct clusters. See
[how every method reports uncertainty](inference.md#clusters) and the
[fold and outcome-scale rules](cv-tmle.md#fold-and-outcome-scale-rules).

A replicate-weight design (`replicates=`) keeps the full-sample weight as the tilt, so every
estimate is the weighted fit's. Its PSU groups become the clusters, and a cross-fitted fit with
design `strata=` draws its folds of whole PSUs, dealt evenly within each stratum, with
$V=\min(\texttt{n\_folds},\min_h n_h)$. The variance of every estimate is the replicate
variance of its curve, or of its refits under `replicate_variance="refit"`. See
[replicate weights](replicate-weights.md) and its [operator](inference.md#replicate-weights).

### Two-phase and case-control samples

Two designs measure the analysis variables on a sample chosen by design, and the point `TMLE`
reads both (`src/cleverly/estimators/two_phase.py`). Fixed observation weights estimate the same
point in design I below, but neither design's variance is the i.i.d.-row variance of a weighted
fit, and a two-phase cohort carries information in its unmeasured rows that a weighted fit drops.

**Two-phase sampling.** A cohort of $n$ units records the phase-one columns $V \subseteq X =
(W, A, Y)$ on every unit, and $C$ marks the phase-two units whose remaining columns were measured,
with $P(C = 1 \mid X) = \pi_0(V) \ge \pi_{\min} > 0$. $V$ may hold the outcome, the treatment and
any adjustment column, so case-cohort and other outcome-dependent second phases are covered. The
design is declared by `phase_two=`, `phase_one=` (`PointTreatment.sampling_design` then reads
`True`, as it does for `case_control=`), and either `sampling_probability=` (the known
$\pi_0$) or nothing, in which case `sampling_learner` fits $\pi$ on the cohort. On phase two,
$dP^X \propto C/\pi_0(V)\,dP$, so the full-data parameter is $\Psi^F(P_{C/\pi_0})$. Its efficient
influence curve (Hejazi, van der Laan, Janes, Gilbert and Benkeser 2021, Section 2.3, Eq. (3);
Rose and van der Laan 2011, Section 3.2.1) is

$$
D(O) = \frac{C}{\pi_0(V)} D^F(X) - \Big(\frac{C}{\pi_0(V)} - 1\Big) G_0(V), \qquad
G_0(V) = E[D^F(X) \mid V, C = 1],
$$

the same whether $\pi_0$ is known or not, and nonzero on the rows outside phase two, where it is
$G_0(V)$. Rows sampled with certainty are declared with `certain=`, a 0/1 function of $V$. They
carry no $G$ term, and they are left out of the sampling model and of the lower bound.

The fit is the augmented two-phase TMLE of Hejazi et al. (2021), Section 3.2.2, with Rose and van
der Laan (2011), Section 3.2.1, for a general $V$ (`fit_two_phase`).

1. $\pi_n$ is declared or fitted out of fold on the rows not certain, with the columns of $V$
   that are constant there dropped (in a case-cohort study, $Y$), and bounded to
   $[\ell, 1 - 10^{-6}]$ on those rows. The lower bound $\ell$ is `sampling_bounds`, by default
   $5/(\sqrt n \log n)$ at the cohort $n$. A declared $\pi$ is bounded the same way, unlike a
   declared treatment mechanism, whose bounds are refused when they would move it. The fit then
   raises a `PositivityWarning` that names the column and the rows moved; a `sampling_bounds`
   below the smallest declared $\pi$ keeps the declaration.
2. The first pass is the point TMLE at weights $C/\pi_n$. Its curves read the fitted propensity,
   because they build the weights of the estimate: `calibrate_propensity` applies to the second pass
   only. A column-pivoted QR at relative
   tolerance $10^{-10}$ selects a basis of its full-data curves $D^F_n = \mathrm{IC}/\tilde w$ on
   phase two, the arm curves of every contrast included, and `phase_one_learner` regresses each
   basis curve on $V$ among the phase-two rows not certain, giving $G_{n,j}$ on every row.
3. The sampling tilt fits $\operatorname{logit}\pi_\epsilon = \operatorname{logit}\pi +
   \epsilon^\top x/\pi$ along the selected columns of $(1, G_{n,1..J})$ by logistic maximum
   likelihood of $C$, re-offset at the current $\pi$, until every score
   $n^{-1}\sum_i (C_i - \pi^*_i)(1, G_{n,j,i})/\pi^*_i$ is below $\hat\sigma_j/(\sqrt n \log n)$
   and a step no longer moves it, at most 200 steps (`sampling_tilt`). The constant direction
   makes $\sum_i C_i/\pi^*_i = n$ when no row sits at the lower bound, and to the tolerance
   otherwise.
4. The second pass refits every nuisance and the fluctuation at weights $C/\pi^*$, on the same
   cohort folds.
5. Each reported curve is $\frac{C}{\pi^*} D^{F*}_k - (\frac{C}{\pi^*} - 1) G_{n,k}$ on all $n$
   rows, with $G_{n,k}$ the same linear map of the basis as the curve, and the variance is
   $\operatorname{Var}_n(\mathrm{IF})/n$.

Every nuisance learner of both passes is fitted on the phase-two rows of its training fold only,
so the fill values outside phase two reach no learner. When the fit is cross-fitted, one fold
partition over the cohort, stratified by $C$, serves every learner. The remainder is the full-data second-order term plus
$E_0[(\pi_0 - \pi^*)/\pi^*\,(G^*_0 - G_n)]$, a product of the sampling error and the error of
$G_n$, so the interval needs both small enough that the product is $o_P(n^{-1/2})$. The variance
models phase two as independent Bernoulli sampling given $V$; a phase two drawn without
replacement at a fixed size is not covered by the sources. A tilt that does not solve its
equations within 200 steps raises `DataError`, and the message counts the rows at the lower
bound. A fitted $\pi_n$ that reaches the upper bound on a row not declared certain refuses.

`result.extra["two_phase"]` records the cohort and phase-two counts, the sampling route, the
bounds and the share at the lower bound, the count of declared probabilities the bounds moved
(`declared_moved`), the tilt's steps and scores, the basis, the
out-of-fold $R^2$ of each $G_{n,j}$, and the first pass's estimates.
Under `keep_learners=True` the fit keeps every learner of both passes, the sampling model and
each $G_{n,j}$ in its one draw on the cohort folds; the first pass's nuisances carry scope
`"first-pass"` ([fitted learners on the result](nuisance-learners.md#fitted-learners-on-the-result)).

**Case-control sampling.** Design I draws $n_1$ cases and $n_0$ controls in counts fixed by
design, from a population whose prevalence $q_0 = P(Y = 1)$ is known (`CaseControl(prevalence=)`).
The weights are those of van der Laan (2008), Definition 1: $q_0/n_1$ on cases and
$(1 - q_0)/n_0$ on controls, normalised to mean one. The point estimate is the weighted TMLE at
those weights (`fit_case_control`). Because the counts are fixed, the variance centres each curve
within its outcome stratum:

$$
\hat V = n^{-2} \sum_{y \in \{0, 1\}} \frac{n_y}{n_y - 1} \sum_{i : Y_i = y}
(\mathrm{IC}_i - \overline{\mathrm{IC}}_y)^2 ,
$$

which in expectation equals the variance of the case-control curve $D_{q_0}$ of the paper's
Definition 1, and is smaller than the i.i.d.-row variance by
$q_0^2 m_1^2/n_1 + (1 - q_0)^2 m_0^2/n_0$, $m_y = E[D^F \mid Y = y]$. A prevalence estimated in an
independent sample with standard error $\sigma$ (`prevalence_se=`) adds $\sigma^2 a_0 a_0^\top$
(Appendix), where for the admitted mean-type parameters $a_0$ is the mean of $D^F$ over cases
minus its mean over controls, and ratios take it by the delta method of their arms.

Design II matches each case with $J$ controls on a discrete $M$ (`matched_set=`, `matched_on=`,
`prevalence_given_match=`). Cases carry $q_0$ and controls $\bar q_0(M)/J$ with
$\bar q_0(m) = q_0\, q_0(0 \mid m)/q_0(1 \mid m)$; the common factor $q_0$ cancels under the
normalisation, so only $q_0(1 \mid m)$ for each level is needed
(`CaseControl.match_prevalences` holds the declared pairs). The matched sets are the
independent units, and the variance is the cluster variance over sets. Theorems 5 and 6 of van
der Laan (2008) make $D_{q_0}$ the canonical gradient in both designs. `result.extra["case_control"]`
records the design, the prevalence and its standard error, and the counts of cases, controls and
sets.

**Admitted fits.** Both designs admit the point `TMLE` in sample or cross-fitted, with
`cv_evaluation=False`, `repeats=1` and `n_bootstrap=0`: the arm means and their contrasts, `att`
and `atc` of a discrete treatment, and the modified treatment policies of a continuous dose, with
simultaneous bands rebuilt from the reported curves. A declared treatment mechanism is admitted
under `mechanism_law="target"`, and a two-phase design admits user `weights=`, whose pass weights
are $w/\pi$. The support key records `weighting="two_phase"` or `"case_control"`, and a two-phase
key records whether $\pi$ was declared or fitted and whether its user weights vary over the
phase-two rows. No two-phase cell passed `weights=`, so a fit with non-constant user weights
matches no row and reads experimental; constant weights rescale to the unweighted fit. Such a
fit is not the fit of rows duplicated by their weights: the sampling model, the phase-one
regression and the tilt are fitted unweighted. It records no learner.

**Support.** The support rows
`T-two-phase-tmle` cover an in-sample fit of a binary outcome for the arm means and their
contrasts of a binary treatment, and for a shift of a continuous dose on the density route with
a known density, each with $\pi$ declared or fitted. For a binary treatment, the case-control rows
`T-case-control.design-i` and `T-case-control.design-ii` cover only the arm means, ATE and
risk ratio fitted in sample with an exact prevalence (`prevalence_se = 0`). A design-I fit
with an estimated prevalence reads `experimental`. The
[matched-set limits](method-evidence/case-control-known-prevalence.md#limitations) still apply.
Other admitted fits outside these rows read `experimental`.

Support for a case-control [post-fit risk ratio](inference.md#transformed-parameters) from
`result.ratio()` requires supported arm means and a match to the measured comparison and
base pointwise 95% log Wald interval. The reported limits include any
[static risk ratio widening](inference.md#risk-ratios-of-static-arms). Reversing the arms negates the log risk ratio and its influence curve, so the
reciprocal interval has the same coverage and retains the same limitations. Neither design
measured the odds ratio interval. The odds ratio in either direction and any custom function
passed to `result.contrast()` remain `experimental`, regardless of the display name.

**Refusals.** Each composition below raises `CapabilityError` before any learner, with the text of
`two_phase.DESIGN_REFUSALS`. An `implementation_gap` names
[X7](../roadmap.md#x7-two-phase-and-outcome-dependent-sampling).
`tests/unit/test_two_phase.py` (`TestRefusals`) and `tests/unit/test_case_control.py`
(`TestRefusals`) check each one.

| request | code | reason |
| --- | --- | --- |
| an estimator other than the point `TMLE` | `implementation_gap` | the corrections need the full-data curve as the design weight times the curve at the tilted law, tested for the point TMLE only |
| `id=` beside a two-phase design | `implementation_gap` | sampling inside clusters makes the cluster the sampling unit, with $C$ constant within it |
| `id=` beside a case-control design | `implementation_gap` | the design weights $q_0/n_1$ and $(1-q_0)/n_0$ would apply to whole clusters; drop `id=`, or declare matched sets, whose variance is already the cluster variance over the sets |
| `cv_evaluation=True`, `repeats` above 1, a learned rule, `msm=`, `incremental=`, effect modification, a conditional form, `strata=`, `intermediate=` or a natural-course target | `implementation_gap` | the option's curve is not the normalised weight times a curve at the tilted law |
| `n_bootstrap` above 0, and the bootstrap refutations | `implementation_gap` | a replicate must redraw cohort units and refit both passes, or resample within the outcome strata or the sets |
| `interventions=` or a regime | `implementation_gap` | no identity test covers a regime curve under these designs |
| a vector treatment on the two-phase density route, or the classifier density-ratio route | `implementation_gap` | the joint density blocks and the classifier have no phase-two restriction |
| `targeting_scheme="fold"` or `target_weights=True` | `implementation_gap` | neither curve is shown to be the globally normalised weight times a curve at the tilted law |
| `delta=`, `treatment_delta=` or a missing outcome | `invalid_declaration` | the design already declares what is unrecorded |
| `mechanism_law="sample"` | `invalid_declaration` | the population effect needs the declared chances under the target law |
| a nuisance learner without `sample_weight` | `invalid_declaration` | the design reaches the learners only through their weights |
| a classifier as `phase_one_learner` | `invalid_declaration` | the phase-one regression's target is a signed full-data curve, so it needs a regressor |
| a fitted $\pi_n$ at the upper bound on a row not certain, a declared $\pi$ of 1 on a row not certain (its own text, which names `certain=`), or a declared $\pi$ below 1 on a certain row | `invalid_declaration` | declare the certainty stratum, or correct the column |
| `weights=` beside a case-control sample | `invalid_declaration` | a tilt of the population needs the prevalence under the tilt |
| a non-binary outcome, or a prevalence outside $(0, 1)$, or none in design I | `invalid_declaration` | the case-control sample does not identify the prevalence (van der Laan 2008, pp. 4-5) |
| design II without $q_0(1 \mid m)$ for a level, or with `prevalence_se` above 0 | `invalid_declaration` | the normalisation removes $q_0$, and no read source covers uncertainty in $q_0(1 \mid m)$ |
| the placebo refutation of a two-phase fit whose treatment is in $V$, a generated-outcome refutation, the omitted-variable and marginal sensitivity bounds | `implementation_gap` | the permuted or generated column would no longer match the sampling, and the bounds read the i.i.d.-row variance |

The truncation curve and the E-value run on both designs and retarget through the design, and the
random-common-cause and subset refutations rerun the whole fit.

**Evidence.** `tests/unit/test_two_phase.py` checks the curve as the Gateaux derivative on an exact
law with mutation controls on the augmentation and on $G$, every equation solved, the reductions to
the complete-case and the ordinary fit, the certainty stratum, fill invariance, one fold partition
and the refits. `tests/unit/test_case_control.py` checks the weights of both designs, the stratified
variance in expectation, the prevalence term against a Monte Carlo over the prevalence, and the
cluster variance over matched sets. The gated [two-phase study](method-evidence/two-phase-tmle.md)
passes its 8 primary rows and 25 of its 28 gated property cells on a shift family and a case-cohort
family at n = 4,000, with every control failing as designed. The other three read slightly too wide
on the case-cohort family, with SE ratios of 1.04. R `txshift` 0.4.0, its comparator on the
shift family, agrees on all 1,200 of the study's draws within 0.21 subject standard errors.

The
[case-control study](method-evidence/case-control-known-prevalence.md) at 2,000 cases reports
12 of 12 primary checks and 49 of 52 gated property cells passing. In design I the untreated mean
at one and three controls per case and the risk ratio at one failed calibration on the high side
(an accepted limit under X315). Reporting records publish the primary
reading at [n = 1,000](method-evidence/two-phase-tmle-small.md) and at
[500 cases](method-evidence/case-control-known-prevalence-small.md).

## Variations

### Estimator options

| option | what it changes | is it a different estimator? |
| --- | --- | --- |
| `fluctuation="logistic"` or `"linear"` | the submodel the outcome regression is fluctuated along | no. Both solve the same score |
| `algorithm="iterative"` or `"one_step"` | Newton iteration, or the universal least-favorable submodel of van der Laan and Gruber (2016) | no. The two are pinned to agree by an exact identity |
| `target_weights=` | whether the fluctuation carries the covariate as a weight or as a regressor | no. The weighted and clever-covariate forms solve the same equation. A continuous-dose MSM always fits the weighted form, so the option leaves it unchanged ([MSM projections](msm-projections.md#the-algorithm-as-implemented)) |
| `g_bounds=` | the treatment-mechanism truncation. `"auto"` is target-aware | it changes the finite-sample procedure. Report it with the support diagnostics. A fixed bound narrower than the one the fit's studies ran, and than `"auto"` at the fit's sample size, makes the fit experimental: a bound inside the range of the true propensity leaves a first-order remainder that the interval does not include, and the estimate is no longer doubly robust |
| `nuisance_bound=` | the lower bound on the fitted outcome-missingness, treatment-missingness and intermediate mechanisms | it changes the finite-sample procedure. Every study ran 0.01. A higher floor on a fit with one of these mechanisms makes the fit experimental: a floor inside the range of the true probability leaves a first-order remainder that the interval does not include |
| `q_bounds=` | the outcome scaling | no. A cross-fitted fit of a continuous outcome refuses `q_bounds=None` |
| `submodel_alpha=` | the interval that holds the starting predictions of a logistic update on the unit scale. `"auto"` resolves it from the outcomes. See [the outcome floor](#the-outcome-floor) | no at `"auto"`, whose clip of the start shrinks faster than the standard error until it reaches $10^{-12}$ of the range. A fixed number leaves a bias where a mean lies below it. The linear update ignores this bound |
| `screen_treatment=`, `min_retain=` | keeps the treatment-mechanism covariates that predict the outcome with the treatment held fixed. See [covariate screening](#covariate-screening) | no. It changes the treatment-mechanism estimator |
| `stopping=` | the rule that decides the score equation is solved. `"relative"` is the shipped test | it changes when the targeting stops and how the result judges the residual. See [stopping rules](#stopping-rules-step-bound-and-best-iterate) |
| `step_bound=`, `step_search=` | the longest step of one iteration, and whether a line search sets its length | it changes the path of the iteration. The score equation is the same |
| `iterate=` | which iterate of the walk the fit reports | it changes the reported fit only when the walk oscillates |
| `outcome_by_arm=` | one outcome regression for each treatment arm | it changes the nuisance estimator. See [per-arm outcome regression](#per-arm-outcome-regression) |
| `conditional_form=` | the ATT and ATC plug-in: the mean over the conditioning arm (`"arm_mean"`), or the declared-score weighted mean (`"known_score"`) | **yes.** The second is the TMLE of the model with a known mechanism and needs one. See [known treatment mechanism](#known-treatment-mechanism) |
| `treatment_adjustment=` | the adjustment columns the treatment mechanism reads | **yes.** It restricts the statistical model. See [treatment-mechanism covariates](#treatment-mechanism-covariates) |
| `cross_fit=`, `n_folds=`, `repeats=` | sample splitting for the nuisances | **yes.** See [CV-TMLE](cv-tmle.md). `cross_fit=True` with fewer than two folds is refused at construction |
| `cluster_variance=` | `"jackknife"` replaces the cluster influence-curve variance with the delete-one-cluster jackknife. `TMLE` takes it on a stacked cross-fitted fit from 10 positive-mass clusters, under the experimental label, and refuses it before any learner in sample and below 10 ([cluster jackknife](inference.md#cluster-jackknife)) | no. It changes the variance estimator only |

The method's `alpha` sets the interval's significance level, independently of `submodel_alpha`.

The interval's shape follows the estimate: [small-sample scale](inference.md#small-sample-scale)
explains when shared rows or correlation above 0.3 lead to the skew-widened
$t$, and the `interval_scale` column of `to_frame()` names the one each estimate used.

For a categorical modified treatment policy with a binary outcome, the interval
uses three fields of the nuisance fit. `record_predictions` holds the initial
outcome predictions by treatment level, keyed by the intermediate level or
`None` when absent. `record_missingness` and `record_intermediate` hold the
unbounded probabilities of observation and of intermediate value one,
respectively, where applicable. All three use propensity column order so that
the check can evaluate a treatment level even for a person assigned another one.

### The outcome floor

A logistic update starts at $\operatorname{logit}\hat Q$, so $\hat Q$ must lie inside $(0, 1)$. R `tmle`
clips it into $[1 - \alpha, \alpha]$ with $\alpha = 0.9995$. A fixed floor of 0.0005 is large when an event
is rarer than that, or when `q_bounds` is wide: at `q_bounds=(0, 1_000_000)` it is a cost of 500.
The clip then changes a correct $\hat Q$, and with a wrong propensity model nothing removes the
change. `submodel_alpha="auto"` resolves the floor from the sample.

**The rule.** Let $y$ be the outcome on the unit scale, $w$ the observation weights and $Q$ the
initial prediction before any clip. A *group* is a set of scored rows that carries one reported
mean: an arm, the followers of a rule or a policy (weighted by its probability of the received
arm), and each of these within a baseline stratum. In a working model a group is also an arm within
each level of a design column that takes at most 20 values, and within each combination of the values
of all such columns. The combinations include the level that a set of indicators leaves out, whose
mean is the intercept. More than 20 combinations are groups only when the columns fit each one its own
mean, as one factor or two factors with every product do. Per group, with
$E(y) = (\sum w y)^2 / \sum w^2 y^2$ the effective number of events,

$$
r(y) = \frac{\min\bigl\{\sqrt{\sum w^2 y^2},\; \sqrt{\sum w^2 (y - Q)^2}\bigr\}}
            {\sum w \;\max\{1, \log E(y)\}}.
$$

The floor is the smallest $r(y)$ over the groups and at most 0.0005. The distance of the ceiling from
one is the smallest $r(1 - y)$ and at most 0.0005. A group without an event is skipped. No inverse
probability enters.

**Why this rate.** A clip at $f$ moves a group's plug-in mean by at most $f$. The first term of the
minimum is the group mean over $\sqrt{E}$, about the standard error of a rare mean, and the second
covers an outcome that the covariates nearly fix. Dividing by $\log E$ makes the clip small
against the standard error as events accumulate. A smaller floor would let a learner that
memorizes start at a logit that a few contrary rows drag back over a long way.

Two cases fall outside this argument. The rule reads rows
and not clusters, so with `id=` it does not cover residuals that cancel within the clusters of an arm. And no
floor is below $10^{-12}$, so a `q_bounds` more than about $10^{10}$ times a mean can still move that mean without a
convergence warning.

**What is clipped.** `"auto"` clips the start of the first update and nothing after it. A later
update of the same fit (a round of DR-TMLE or of a tilt, a later C-TMLE candidate) starts at a
targeted fit and keeps its predictions. A number clips the start and every step, as R `tmle` does.

**A solution must exist.** The update has a finite solution unless some combination of its columns
separates the outcomes. Without a clip after each step a separated fit would drift to 0 or 1 while
its score goes to zero, so the solver tests for a solution and not for a small score. A fit without
one reports `converged=False` and `failure="separation_suspected"`.

An estimate whose own column has no
solution withholds its interval
([`constant_arm_cell_plugin` or `separated_score_plugin`](inference.md#inference-status)). With fold-specific steps,
one fold whose rows leave the column open is enough.

An estimate whose column the other rows fix keeps its
interval. That interval leaves out the variance of the separated rows it averages, such as a stratum without
events in a mean over the whole sample, so every estimate of the fit reads experimental. The exception applies
when the separated rows all lie in arms with one outcome value. No estimate that averages those
rows keeps an interval, so the other arms keep their label. A Riesz stage raises a `CleverlyError` instead.

**Few events.** The rate argument needs events. A fit reads experimental when a group has an initial
prediction within 0.0005 of an end of the range and fewer than ten effective events at that end, or
fewer than ten effective residuals. An arm with one outcome value does not count, because
its status already withholds. A small score does not lift this label.

A point-treatment fit takes one label for all estimates. A fit over time without a working model labels
[each estimate by the solves it reads](longitudinal-tmle.md#the-outcome-floor-over-time).

A registered study can cover a configuration whose smaller samples read experimental, because the label
depends on the sample.

The registered [study of the floor](method-evidence/outcome-floor-targeting.md) measures the rule on wide
bounds, rare events and learners that memorize. It shows two limits:

- **Above ten events an interval can still be too narrow.** The 95% interval of a risk with about 20
  events covered 0.928, and 0.951 at four times the rows. The floor is not the cause. The label counts events under the
  observation weights alone, and unequal inverse probability weights cut these 20 to about 13. So a passing
  `effective_events` does not clear the interval of a rare risk in an arm with unequal weights. A
  `SparseInfluenceWarning` reads those weights too.
- **Two visits with risks near both ends keep a bias.** With risks of 0.0002 and 0.9998, a wrong treatment model and
  20,000 rows, the difference of the regimens had a bias of 0.38 standard deviations, and its interval covered
  0.801. Every one of these fits reads experimental.

**A number.** `submodel_alpha=0.9995` gives the fixed pair of R `tmle`, for a comparison with it. The
registered comparisons with R passed that number and cover it alone. Every number
makes the result experimental.

`diagnostics.score_equations()` shows the resolved pair as `outcome_lower` and `outcome_upper`, the
smallest `effective_events` of a group, and `share_floored`, the share of scored predictions that the
clip moved.

`tests/unit/test_outcome_floor.py` checks the rule, and the solution test against a linear program.
`test_outcome_floor_fits.py` and `test_outcome_floor_groups.py` fit laws with a true outcome model and a
wrong propensity, where a floor of 0.0005, or a floor that pools a group with its arm, moves the
estimate by more than its standard error. A hazard walk clips every step, so its tests read the resolved
pair of each group. `test_outcome_floor_hazard.py` checks the loss limit of a walk, and
`test_outcome_floor_witnesses.py` checks every other reader of the floor and of a missing solution.

### Stopping rules, step bound and best iterate

`Targeting` carries four options of the `tmle3` updater. Each default runs the shipped code path
unchanged.

| option | values | `tmle3` option | what it decides |
| --- | --- | --- | --- |
| `stopping=` | `"relative"` (default), `"scaled_var"`, `"sample_size"` | `convergence_type` | when the score equation counts as solved |
| `step_bound=` | `None` (default) or a positive number | `constrain_step`, `delta_epsilon` | the longest step of one outer iteration |
| `step_search=` | `True` (default) or `False` | `optim_delta_epsilon` | whether a line search sets the length of a bounded step |
| `iterate=` | `"last"` (default), `"best"` | `use_best` | which iterate the fit reports |

The tests in `tests/unit/test_stopping_rule.py`, `test_step_bound.py` and `test_best_iterate.py`
assert that a written-out default gives the same fit as an omitted option. The
[architecture invariants](../architecture-invariants.md#option-defaults-keep-the-shipped-code-path)
state the rule that holds the defaults.

The refits of a cluster jackknife or of `replicate_variance="refit"` take these options too
([cluster jackknife](inference.md#cluster-jackknife) gives what that means for the interval).

#### The three rules

A rule compares the score of each fluctuation column with a threshold. Let $n_u$ be the number of
distinct units with positive observation weight among the rows the solver receives. A unit is a cluster when `id=` is set, and a
row otherwise. Let "span" be the range of the outcome.

| rule | statistic of column $j$ | threshold |
| --- | --- | --- |
| `relative` | $\lvert P_n S_j\rvert / \operatorname{mean}\lvert w h_j\rvert$ | `tol`. This is the shipped test |
| `sample_size` | $\lvert P_n S_j\rvert \cdot \text{span}$ | $1/n_u$ |
| `scaled_var` | $\lvert P_n S_j\rvert \cdot \text{span}$ | $\mathrm{sd}_j / (\sqrt{n_u}\,\min(\log n_u, 10))$ |

The fit meets a declared rule when the largest ratio of statistic to threshold is at most one.
`Fluctuation.rule_ratio` holds that ratio, and `Fluctuation.thresholds` holds the thresholds.
Both are `None` under `relative`. The columns of a working model or a conditional contrast take a
rule over every combination of them ([columns the user codes](#columns-the-user-codes)).

For a solve on $n$ rows with $k$ positive observation weights, the declared rules use those
$k$ rows, including rows with missing outcomes. Let $p$ be the share of rows with positive
weight in the full sample. Multiplying the observation weights by $p$ gives mean one over
the positive rows of the full sample. Within a fold their mean can differ from one.
In the per-unit curve, use $k$ for $n$ and take the arm mean over the $k$ positive rows
of the solve. The unit-weight case applies when each rescaled positive weight is one.

The reported score keeps its original normalization. To compare it with the threshold
computed on the positive rows, divide that threshold by $p n/k$. For a joint walk,
the information matrix scales by the same factor, so divide the unit direction by
$\sqrt{p n/k}$. In a pooled solve $p n/k = 1$.

This restriction also applies to joint rules and to collaborative TMLE candidates. The outer split,
predictions and stored influence curves keep all rows. Reported uncertainty uses the original
sampling design. Deleting rows can change the split or a learner's regularization.

The standard deviation $\mathrm{sd}_j$ is the sample standard deviation, with `ddof=1`, of the
per-unit curve $IC_{uj} = (n_u / n)\sum_{i \in u} c_{ij}$. The contribution $c_{ij}$ depends on the
column.

| column | contribution $c_{ij}$ |
| --- | --- |
| one arm mean of the `mean` group, with unit weights | the full arm curve $\text{span}\,\{w h (Y - Q^*) + Q^*_a(W) - P_n Q^*_a\}$, as `tmle3` uses |
| every other column, and every fit with unequal positive weights | the score column $\text{span}\, w h (Y - Q^*)$ |

The second row is a declared difference from `tmle3` (D4). The score column has no
$Q^*_a(W)$ term, so the threshold of such a column is about the one an arm column would have.
`tests/unit/test_stopping_rule.py` computes each threshold by hand with `pandas` group sums for a
clustered continuous fixture.

The rule decides the outer test of the solver. The inner Newton step keeps `tol=min(tol, 1e-12)`,
divided by $L$ when that is above one for [columns the user codes](#columns-the-user-codes).
On an unbounded iterative fit the rule therefore changes `converged`, `failure`, `n_iter` and the
warning. It moves the estimate when a fixed `submodel_alpha` binds after the first step, under `step_bound=`,
and under `algorithm="one_step"`. The witnesses are in `tests/unit/test_stopping_rule.py`.

| fit | what the witness shows |
| --- | --- |
| one-step walk, `sample_size` | the estimate differs from the full walk by more than $10^{-6}$. The walk stops at the index the hand count gives |
| iterative fit with separation and `submodel_alpha=0.99` | `sample_size` converges at iteration 1. The shipped test stays unconverged after 20 iterations |

A fit under `fluctuation="linear"` solves the score equation in one closed-form step. It has no
iterate, rule or step bound, so `Targeting` refuses all three beside it.

When a fit misses its rule, it warns with a pinned text:

> targeting step did not meet the {rule} stopping rule after {k} iteration(s) (largest score over
> its threshold = {x:.3g}): ...

#### What a declared rule leaves in the estimate

A declared rule leaves a score residual by design. The residual is a score residual and not a
nuisance remainder, so it is not a linear-remainder term. Write $c = 1/\min(\log n_u, 10)$.

| column | bound on the residual of a fit that met `scaled_var` |
| --- | --- |
| one arm-mean column with unit weights | $\lvert r_j\rvert \le c\, \mathrm{se}_j$, so the residual is at most $c$ standard errors |
| a score-column arm row (D4) | about $c$. The score part and $Q^*_a(W)$ are uncorrelated in the population and not exactly in the sample |
| a coefficient of a working model or a conditional contrast, solved in one block | at most $c$ standard errors of its score part, when the joint inequality itself holds. A fit accepted as solved has a residual at the solver's tolerance instead ([columns the user codes](#columns-the-user-codes)) |
| a contrast $g$ of other columns | $\lvert g\cdot r\rvert \le c \sum_j \lvert g_j\rvert\, \mathrm{se}_j$, so $b \le c \sum_j \lvert g_j\rvert\, \mathrm{se}_j / \mathrm{se}_{\text{contrast}}$ |

Such a contrast has no small a priori bound. The threshold of each column uses the full arm curve. The
two arm curves share the $Q^*_a(W)$ terms, and the contrast cancels them. So the ratio
$\sum_j \lvert g_j\rvert\, \mathrm{se}_j / \mathrm{se}_{\text{contrast}}$ can be large.

The witness is the law $W \sim N(0,1)$, $A \sim \text{Bern}(0.5)$, $Y = W + A + 0.1\varepsilon$.
`TestTheRuleBound` in `tests/unit/test_stopping_rule_report.py` fits it with seed 3 and
$n = 2{,}000$. The ratio is 9.95, so the `ate` row has a `rule_bound_se` of 1.31 against
$\sqrt{2}\,c = 0.19$.

#### The interval under a declared rule

The estimate's error is $\widehat{\mathrm{se}}\,(Z - B)$, where $Z$ is asymptotically standard
normal and $B = r_n / \widehat{\mathrm{se}}$ is the residual the rule left, in standard errors.
The walk decides when to stop from the same data, so $B$ can depend on $Z$, and no bound on the
plain interval's coverage holds for every such dependence. The reported interval therefore adds
the residual to its half-width:

$$
\hat\psi \pm \bigl(z\,\widehat{\mathrm{se}} + \lvert r_n\rvert\bigr),
$$

on the scale the interval is built on ([small-sample scale](inference.md#small-sample-scale)):
the logit or log scale for a transformed estimate, the log scale for a ratio. On an unclustered
mean of a binary outcome, whose interval is built on the logit scale, the residual enters as
$\lvert r_n\rvert / \bigl(\hat\psi(1 - \hat\psi)\bigr)$, the slope that carries the standard
error. On an unclustered difference of two such means with recorded components (MOVER or the skew-widened $t$) and on an unclustered estimate of a continuous outcome (the skew-widened $t$),
$\lvert r_n\rvert$ is added to each side's half-width. It covers whenever $\lvert Z\rvert \le z$, whatever $B$ is, so it keeps
its level asymptotically. `ParameterEstimate.rule_widened` records the widening, which every
fit under `scaled_var` or `sample_size` sets. Each derived estimate inherits it with its own
curve's mean: a contrast, a ratio, a transform, a stratum, a fold average, the median over
repeats, a working-model coefficient and a simultaneous band, where each component adds its own
residual. `plugin_interval` is the widened interval too. Under the default rule `rule_widened` is
`False` and the interval is unchanged.

The p-value inverts the widened interval,
$p = 2\Phi\bigl(-\max(0, \lvert T\rvert - \lvert r_n\rvert / \widehat{\mathrm{se}})\bigr)$, and
the statistic $T$ stays the plain Wald statistic. An interval built from the coefficients of a
working model reads the linear functional $\varphi^\top\hat\beta$, whose residual is
$\varphi^\top s$ for the coefficients' scores $s$. So an effect curve's pointwise interval and
band, and a working model's fitted means on the link scale, add $\lvert\varphi^\top s\rvert$.
`heterogeneity_test()` reads $\max(0, \sqrt{T} - m)^2$ in place of $T$ against [its
reference](inference.md#joint-test-of-projection-coefficients), with
$m = (s^\top\hat\Sigma^{-1}s)^{1/2}$, by the triangle inequality in the norm the statistic
reads. An omitted-variable limit adds $\lvert r_n\rvert$ to its one-sided half-width.

The full-refit bootstrap is refused under a declared rule. Each refit stops with its own residual,
and no derivation bounds what those residuals do to the bootstrap law.
`tests/unit/test_rule_widened_interval.py` checks the arithmetic on each scale, a nonzero
residual on a one-step walk, the inheritance, each consumer above, the refusal, and mutations
that drop the margin, add it on the reported scale, or add it unscaled on the logit scale.

The widened interval costs little when the residual is small. A one-step `scaled_var` walk that
met its rule leaves a residual of at most $c$ standard errors on an arm mean, so the half-width
grows by at most $c/z$ of itself, about 7 per cent at $n_u = 2{,}000$. Under `sample_size` with
small outcome units the residual can exceed a standard error, and the interval absorbs it.

A cap $c$ fixed before the data are read gives a floor for the plain interval
$\hat\psi \pm z\,\widehat{\mathrm{se}}$. If $\lvert B\rvert \le c$ on every draw, that interval
covers whenever $\lvert Z\rvert \le z - c$, so its asymptotic coverage is at least
$2\Phi(z - c) - 1$. The floor is sharp: $B = -c\,\operatorname{sign}(Z)$ attains it.
`cleverly.fluctuation._score.rule_coverage_floor` computes it. Only an arm-mean column with unit
weights of an unstratified fit under `scaled_var` has such a cap, $c = 1/\min(\log n_u, 10)$. A residual measured on the
fit is not a cap, because it was chosen by the data. The table gives the 95% floor at that cap.

| $n_u$ | $c$ | floor of the plain 95% interval, one arm-mean column |
| ---: | ---: | ---: |
| 50 | 0.256 | 0.9117 |
| 100 | 0.217 | 0.9186 |
| 500 | 0.161 | 0.9280 |
| 1,000 | 0.145 | 0.9305 |
| 2,000 | 0.132 | 0.9325 |
| 22,026 and above | 0.100 | 0.9371 |

`tests/unit/test_stopping_rule_report.py` checks the table against `scipy.stats.norm`, and checks
that the extreme dependence attains the floor. The floor is conditional on the residual being the
only error. It does not replace the interval's own conditions.

`sample_size` leaves a residual of at most $1/(n_u\, \mathrm{se})$ standard errors. That is
$o(n^{-1/2})$, and it depends on the outcome's units. For a rare binary outcome or a narrow
`span` it can reach about one standard error at $n = 100$. The realised line reports the exact
value on every fit.

**Evidence.** The registered study
[`option-stopping-point`](method-evidence/option-stopping-point.md) measures the widened interval
in sample at n = 2,000 on the `canonical-tmle` binary and continuous laws, under both rules, on
the Newton and the one-step walk. The widened interval covers 0.949 to 0.957 of the ATE. On the
one-step walk a `scaled_var` residual reaches 0.01 SE on 0.854 (binary) and 0.999 (continuous) of
draws. With every threshold eight times larger, so that the rule binds hard, the plain interval
of the mean under treatment covers 0.837 and the widened one 0.977.

The `T52` rows record these measurements. The binary rows can support intervals for genuinely
binary outcomes. The continuous rows lack declared bounds, so their intervals read
[experimental](inference.md#rare-outcomes-in-point-tmle). A rule with `step_bound=` or `iterate="best"` reads
`experimental`.

The committed rows record the identity interval. Read under the logit interval
of a binary mean, they move no verdict (`tests/canonical/interval-audit-screen.csv`). A refit of
the committed draws under MOVER and the skew-widened $t$ moves none either
(`tests/canonical/asymmetric-audit-screen.csv`, with the refits in
`tests/canonical/asymmetric-refit/option-stopping-point/`).

#### What the result reports

| output | content |
| --- | --- |
| `res.summary()` | the note "Under the declared stopping rule the estimating equation is solved up to a remainder worth {b} standard errors (on {name}). Each Wald interval and band adds the remainder of its own quantity to its half-width." It names the estimand with the largest residual. A residual below 0.001 prints as "less than 0.001" |
| `res.summary()`, rule missed | the warning "The fit did not meet its declared stopping rule for {names}, so the {spread} may be off by more than the rule allows. result.diagnostics.score_equations() gives the numbers." |
| `score_check().rule_line()`, `rule_failure_line()` | the pinned lines "stopping rule {rule}: the largest score residual is {b:.3g} standard errors, on {name}. Each Wald interval and band adds the residual of its own quantity to its half-width." and "the targeting did not meet the {rule} stopping rule; {detail}". Each is empty when it does not apply. `score_check().one_line()` prints the second when the rule is missed |
| `score_check()`, fluctuation rows | the bar is `Fluctuation.thresholds`. A row passes when the rule ratio is at most one. The rule also judges the `(strata)` row of a stratified working model and the `(reduced)` row of a `DRTMLE` fit, because the rule stops those outcome solves too. A `(mechanism)` row keeps the default bar |
| `score_check()`, `DRTMLE` correction rows | under a declared rule, a `D*_Q` or `D*_Y` row is a `"diagnostic"`, because it restates the outcome columns that the `(reduced)` row judges. A `D*_g`, `D*_A` or `D*_M` row and every identity row keep their bars |
| `score_check()`, estimand rows | kind `"diagnostic"`. They cannot fail. They carry `residual_se` and, under `scaled_var`, `rule_bound_se`. A single-column row (an arm mean, `att` or `atc`) of an unstratified fit that met `scaled_var` also carries `coverage_floor`, the floor of the plain interval at its cap. Every other row carries `nan` there, a stratum's row included, because a stratum block's bound depends on the data |
| `score_check().to_frame()` | the columns `stopping`, `residual_se`, `coverage_floor` and `rule_bound_se`, only under a declared rule |
| `score_check()` and the support label | a fit whose check fails reads experimental and keeps its row, and the reason names the unsolved equations. Identity rows are software checks, not equations, and leave the label alone. The label ignores a withheld estimate's influence curve and the columns of a globally constant arm. Each other column keeps its own threshold in each fold. A joint equation counts if any member remains, and mechanism scores always count |

The residual in standard errors is $\lvert P_n IC\rvert / \mathrm{se}$ on the scale of the
estimate. The bound before the fit is read is
$\texttt{rule\_bound\_se} = c \sum_j \lvert g_j\rvert\, \mathrm{se}_j / \mathrm{se}$. Here $g$ holds
the column weights of the estimand. The term $\mathrm{se}_j = \mathrm{sd}_j / \sqrt{n_u}$ is the
standard error of the threshold's own column. It equals the package variance for the same curve
(`inference/cluster.py`). The threshold reads the curve at the fitted mechanism, which targeting
solved, and `se` is the reported one, which reads the calibrated variance propensity
([inference](inference.md#calibrated-variance-propensity)). So the table's values hold with
`calibrate_propensity=False`; on a default fit each row is its value times
$\mathrm{se}_{\text{fitted}}/\mathrm{se}$, the inverse square root of
`propensity_calibration_shift`.

| estimand row | `rule_bound_se`, with `calibrate_propensity=False` |
| --- | --- |
| arm mean, unit weights | $c$, to $10^{-12}$ |
| `att`, `atc` | about $c$ |
| `ate` and other contrasts | $c \sum_j \lvert g_j\rvert\, \mathrm{se}_j / \mathrm{se}$, with no a priori value |
| weighted arm row | computed by hand in the test, and not asserted at most $c$ |
| stratified fit, marginal row | $\sum_s w_s\, \mathrm{threshold}_s / \mathrm{se}$ over the stratum blocks. $w_s$ is $P_n(S=s)$ for an arm mean or a difference, times $P_n(A=a \mid S=s) / P_n(A=a)$ for `att` or `atc` |
| stratified fit, stratum row | the thresholds of that stratum's block over the stratum standard error |
| `DRTMLE`, and a fit with several draws | `nan`. The corrected curve carries terms that the outcome columns do not |
| incremental tilt | `nan`. The curve also carries the treatment-mechanism equation, which the rule does not govern |
| working-model coefficient | `nan`. The curve is the score columns times the inverse normalising matrix, which the result does not carry |
| shift, policy, regime, ratio | `nan`. The result does not map these estimates to score columns |

A stratified block uses the score column as its contribution (declared difference D4), so its
marginal row is not $c$. `TestTheRuleBound` computes the stratified rows by hand. It also checks
that the weights reproduce the mean of each reported curve to $10^{-10}$ on a one-step walk.

For a fit that met its rule, `residual_se` is at most `rule_bound_se`. An unconverged fit can
exceed it. `TestTheRuleBound` asserts the inequality only on fits that met the rule. It also holds two
mutation controls. One computes `rule_bound_se` as $\sqrt{2}\,c$, and the other drops the weight of
the second arm. Each fails the contrast test.

#### Alternating engines

Three engines alternate between the outcome equation and another equation. Their outer exits
judge the outcome equation by the rule ratio under a declared rule. Each other equation keeps
`tol`.

| engine | outer exit under a declared rule |
| --- | --- |
| point IPSI | the outcome entry is `tol` times the solver's ratio, and the mechanism score keeps `tol`. The solver's ratio is current, because the outcome solve ends each round |
| `DRTMLE` | the ratio restated at the pair after the last move, in both update orders. Equations (9) and (10) keep `tol` |
| `DRTMLE` with a missing outcome | the outcome entry of the worst score is `tol` times the ratio restated from the stacked scores. The drift blocks keep `tol` |

A ratio is valid only at the pair of fit and score where it was computed. The `"benkeser"` order
and the missing-outcome reduction both move the regression or the mechanism after the outcome
solve. So `_restated_outcome_score` recomputes thresholds and ratio at the restated pair. No exit
reads a stale ratio. The scaled quantity $\texttt{tol} \cdot \text{ratio}$ is one ruler on every
round, so the stall rule still compares like with like.

`tests/unit/test_stopping_rule_engines.py` audits each exit. It recomputes the ratio by hand at
every round of the trace with `pandas`, and asserts that the ratio the exit read equals it. In the
stale-ratio witness (`order="benkeser"`, seed 5, step 0.01) the restated ratio reaches 1.75 while
the solver's own ratio is 0.966. Six mutation controls fail the audit, among them an exit that
reads the solver's ratio and a restatement that keeps the old thresholds.

The exit of a log-ratio projection of a contrast tests the shift in the fitted log ratio
$\varphi(V)^\top\beta$ over the rows of positive weight. It is not an outcome-score test, and the
rule does not change it.

#### Where the rule applies

| engine | (a) to (c) | $n_u$ counts |
| --- | --- | --- |
| `TMLE`, every point group | yes | the clusters among the solver's rows, else the rows |
| point IPSI, `DRTMLE`, `CTMLE` | yes | as `TMLE`. A C-TMLE candidate counts the units of its training rows |
| CV-TMLE, pooled, fold-targeted or repeated | yes | the units of the rows each solve receives. A fold-targeted fit counts its fold's units, so the bound is per fold |
| `LTMLE`, per node | yes | the clusters of the panel, else the rows of the panel. The node solver receives every row. See [longitudinal targeting options](longitudinal-tmle.md#targeting-options-at-each-node) |
| `SDR`, longitudinal `IPSI`, the sequential baselines | refused | none. They fit no fluctuation |

The estimator builds the context once, in `_retarget_detailed`. So `TMLE.retarget` and the
truncation curve use the same context, and the bootstrap is refused under a rule.
`tests/unit/test_stopping_rule_engines.py` fits every point group of the table under both rules.
It also covers a fold solve, a candidate solve, a truncation curve and the bootstrap refusal.

#### The step bound

`step_bound=delta` needs `algorithm="iterative"` and `fluctuation="logistic"`. Each outer
iteration takes the `tmle3` constrained step.

1. Read the score $s$. Stop when $\lVert s\rVert_2 = 0$.
2. Set the direction $d = s/\lVert s\rVert_2$. The collapsed covariate is $Hd$. A single column has $d = \operatorname{sign}(s)$.
3. With `step_search=True`, find $t^*$ in $(0, \delta]$ that minimises the weighted mean quasi-loss along $d$. The loss is convex in $t$, so $t^*$ is the root of its slope $-\sum_i w_i (y_i - p_i(t))(Hd)_i / \sum_i w_i$, found by Brent's root finder to machine precision. When the slope at $\delta$ is not positive, $t^* = \delta$.
4. With `step_search=False`, take $t^* = \delta$.
5. Add $t^* d$ to $\epsilon$. Carried fits move by the same step.

At unit weights the loss is the unweighted loss of `tmle3`. With weights, it is the weighted
extension. Under `target_weights` the loss is the fit's own weighted form. The direction $d$ comes
from the unweighted score of the same equation.

`tests/unit/test_step_bound.py` checks the whole path against a walk written from the `tmle3`
description with `numpy` only, at $10^{-10}$. Its length is exact: bisection on the analytic slope
down to adjacent floats. The first step binds at 0.15 and is below the Newton step of 0.2157. The
second step is interior at 0.0657. Seven mutation controls fail the reference: an un-normalised
$Hs$, a reversed direction, the bounded Brent search on loss values that shipped before, a loose
root tolerance, an upper bound of $2\delta$, the Newton direction and an unweighted loss.

A bounded walk whose initial fit already meets its rule takes no step. Under a loose declared
rule this can mean no targeting at all. In `tests/unit/test_step_bound.py`, `scaled_var` on a
point TMLE with seed 2 gives `n_iter=0`. A step that moves nothing also ends the walk. With the
search on, that means a length of 0 or no fitted prediction changed; the fixed step keeps the test
$\max_m |t^* d_m| \le$ `tol`. The Newton path under a declared rule takes one step before it tests
the rule, as `tmle3` does.

**Is `relative` reachable under a step bound?** With the search on, yes. `TestRelativeReachability`
measured it on arm-mean fits with `step_bound` in $\{0.01, 0.05, 0.25\}$, and the node rows come
from the `LTMLE` fit of `TestEveryPerRegimenEngine` (`make_longitudinal(n=300, seed=12)`,
`step_bound=0.05`).

| setting | result in the recorded run |
| --- | --- |
| `step_search=True`, default `max_iter=20` | 6 of 6 point fits reach `tol=1e-10`: 5 iterations on the continuous outcome, 7 or 8 on the binary one. A budget of 1,000 gives the same fits bit for bit |
| `step_search=False`, any `max_iter` up to 1,000 | never reached. The walk lands within one bound of the root and oscillates, with a relative score of $5\times10^{-4}$ to $0.12$ on the point fits. It alternates between two values with the parity of the iteration |
| `LTMLE` nodes (one column), search on | 4 of 4 nodes reach `relative` in 3 to 5 iterations. With search off, 0 of 4 within 200 |
| `stopping="sample_size"` or `"scaled_var"`, search on | met in 0 to 5 iterations. The point fits take 0 or 1. With search off, 3 of 4 `LTMLE` nodes meet it within 20 |

The walk is steepest descent with an exact line search, so it converges linearly, down to a
round-off floor in relative score near $10^{-17}$ on the point walk and $3\times10^{-16}$ on the
hazard walk. With one column the rate is fast. With several
targets the factor per iteration is set by the spread of curvatures across the score columns, so
the walk zig-zags. The two-cause hazard fit of `test_a_two_cause_walk_converges_linearly`
(`tests/unit/test_hazard_targeting_rules.py`), with six targets, needs 43 iterations at horizon 2,
more than the default `max_iter`.

The `tmle3` pairing is therefore a declared rule with a larger `max_iter`. A bounded walk that stops
short of its rule warns, reports `converged=False` and `failure="max_iter_reached"`, and fails
`score_check()`. On a binary outcome with a linear learner the label is `bounds_pinned` when more
than 1% of the predictions sit at the bounds of a fixed `submodel_alpha`, or within $10^{-12}$ of 0 or 1
under `"auto"`. The Newton path reports the same label.

#### The best iterate

`iterate="best"` ranks steps $k \ge 1$ by the 2-norm of the raw score vector, taking the first
minimum. For a working model or a conditional contrast it uses the [information norm](#columns-the-user-codes).

With `step_bound=` on either projection, the step that meets the stopping rule takes precedence.
Only the last step can pass because the walk stops on success. If none passes, the first minimum
still wins. With no step, `best_iterate` is 0. Separation still prevents convergence.

The loop still stops by the rule. `n_iter` and `trace` describe the whole walk. `converged` is
judged at the reported iterate. `Fluctuation.best_iterate` holds the index.

| path | what `"best"` does |
| --- | --- |
| the iterative walk with Newton steps | the norm falls at each step, so best equals last in the usual case |
| a walk that oscillates, such as `step_search=False` | best can differ from last, and the estimates differ by more than $10^{-6}$ in `tests/unit/test_best_iterate.py` |
| `algorithm="one_step"` | the walk rejects every norm increase, so best equals last. A tie takes the last iterate |

`tests/unit/test_best_iterate.py` replays $k^*$ steps on an oscillating fixed-step walk and
compares the result. Four mutation controls fail it. They report $k^*+1$, rank by the relative
statistic, include iterate 0, or take the first of ties on the one-step path.

#### Declared differences from `tmle3`

| difference | what `cleverly` does |
| --- | --- |
| D4 | a column that is not one unit-weight arm mean uses the score column as its contribution, not the full curve |
| D5 | the columns of a working model or a conditional contrast take their steps, step lengths, norms and rules in the design's own scale ([columns the user codes](#columns-the-user-codes)). With `step_bound=`, `"best"` keeps a passing step before considering the minimum norm. `tmle3` ranks by the raw score |
| first step | `tmle3_Update$update` takes a step before it first tests the rule. The Newton path of `solve_fluctuation` under a declared rule also steps first. The bounded walk (`step_bound=`) and the one-step walk test first, so a fit whose initial score meets the rule takes no step there |
| unconstrained update | `tmle3` takes one maximum-likelihood step. `cleverly` solves the Newton equation, not a walk |
| ranking | `use_best` ranks by the raw score vector, which is what `cleverly` does outside D5. The relative statistic does not rank the steps |
| weights | a weighted fit uses the weighted loss in the line search, which `tmle3` does not define |

The R fixture `tmle3_updater.json` compares the updater steps, epsilons and estimates at the
default `alpha`. All ten updater runs agree with R at the tolerances of the fixture README. See the
[evidence manifest](evidence.md#targeting-and-fitting-options).

### Columns the user codes

The columns of `msm=` and `effect_modification=` are the terms of a basis, and the user chooses its
coding: age in years or centred, a feature as 0/1 or 1/0. Recoding the basis by an invertible
matrix $B$ turns the covariate $H$ into $HB$ and leaves the submodel unchanged. The score vector,
its 2-norm and one threshold per column would still read $B$. So for these columns `TMLE`, `CTMLE`
and the nodes of `LTMLE(msm=)` measure each of them in the design's own scale. Let $s$ be the score
on the $[0, 1]$ outcome scale, $q$ the initial fit after its clip, and

$$
A = P_n\, w H H^\top q(1 - q), \qquad G = P_n\, w H H^\top, \qquad L^2 = \max_i h_i^\top G^+ h_i .
$$

Each block of rows that solves an update, the sample or a fold, builds its own $A$ and $G$ from its
scored rows and holds them fixed.

| part | what replaces the raw columns |
| --- | --- |
| direction of `algorithm="one_step"` and of `step_bound=` | $A^+ s / \sqrt{s^\top A^+ s}$. For the one-step walk this is the walk of Rytgaard and van der Laan (2024), Section 3.3, with $\Sigma = A$ |
| step length, `step_size=` and `step_bound=` | the length $\sqrt{\Delta\epsilon^\top A\, \Delta\epsilon}$, which is the root mean square change of the logit with each row weighted by $w\,q(1-q)$ |
| the one-step walk's test that a step does not raise the score, and the norm used by `iterate="best"` when no passing bounded step takes precedence | $\sqrt{s^\top A^+ s}$ |
| the default test of the one-step and the bounded walk | $L\sqrt{s^\top G^+ s} \le$ `tol` |
| `scaled_var` | $\sqrt{s_u^\top C^{-1} s_u}\,\sqrt{n_u}\,\min(\log n_u, 10) \le 1$, with $s_u = \text{span}\cdot s$ and $C$ the sample covariance of the per-unit score columns |
| `sample_size` | $n_u \cdot \text{span} \cdot \sqrt{s^\top G^+ s} \le 1$ |

Every quantity on the right is the same number at every $B$, and so are the fits along the walk, up
to rounding. A walk that ends early, by a loose `tol` or a declared rule, can carry that rounding
into the estimate. In 2,400 small fits the largest change between codings was $8\times10^{-4}$
standard errors, in a fit with 120 rows, and reordering the rows at one coding does the same.
$q(1-q)$ is small for a rare outcome, so there a bound allows a larger change of the logit: at a
risk of 0.1%, `step_bound=0.05` allows about 1.6.

By the Cauchy-Schwarz inequality, $\lvert a^\top s\rvert / P_n w\lvert Ha\rvert \le L\sqrt{s^\top G^+ s}$
for every combination $a$ of the columns. So a fit that meets the default test has a relative score
of at most `tol` in every column of every coding. The left side of `scaled_var` is the largest value
over $a$ of the one-column ratio of the column $Ha$. A coefficient's residual is one such
combination, so in one block it is at most $c = 1/\min(\log n_u, 10)$ standard errors of its score
part when that inequality itself holds. A fit accepted as solved, as below, has a residual at the
solver's tolerance instead, which can be more standard errors than $c$. Under fold targeting each fold meets the rule on its own $n_k$ units and the residuals can
add up, to at most $\sqrt{\frac{n-1}{n}\sum_k n_k / \{(n_k - 1)\,b_k^2\}}$ standard errors with
$b_k = \min(\log n_k, 10)$. The bar of `sample_size` for column $j$ is $\sqrt{G_{jj}} / n_u$, and it
bounds no residual in standard errors.

Under a declared rule a fit also counts as met when it meets the default test at
`min(tol, 1e-10)`. That case is needed when one row carries a direction alone, because its
`scaled_var` ratio is $\log n_u$ however small the score is. The rule does not read a looser `tol`.
`Fluctuation.rule_ratio` holds the joint ratio, or the statistic of the default test over that
tolerance when it is smaller. `Fluctuation.thresholds` keeps one threshold per column, raised to
what that tolerance allows.

| case | what happens |
| --- | --- |
| `algorithm="iterative"` with every option at its default | the shipped Newton solver. Its root does not depend on the coding. Its inner exits read the raw columns, so with a column in very small units a solve can end just short of `tol` and warn |
| `algorithm="iterative"` with a declared rule or `iterate="best"` | the Newton solve runs in the basis that makes $A$ the identity, because its exits read each column |
| `target_weights=True` | the weighted form moves the covariate's size into the weights, so each column is first divided by its weighted mean size |
| a continuous-dose `msm=` | $A$ and $G$ read the fitting covariate and weights of its weighted form |
| a singular $A$, such as a fold that holds no row of a feature | the walk moves on the span of the scored rows |
| a direction that rests on one row whose weight is far below the mean | rounding can leave the score unsolved, and the fit warns. Whether it does can then depend on the coding, while the predictions of the other rows agree. In a test with 500 rows this began at a weight of $10^{-5}$ of the mean, for a coding that also shifts the lone feature |
| predictions that meet an explicit `submodel_alpha` | the walks can end at another fit than Newton does, the same at every coding |
| `submodel_alpha="auto"` with a column of at most 20 distinct values | [the limit](#the-outcome-floor) reads the levels of such columns and the combinations of their values. Another reference level or a shift keeps the combinations. Three cases can still change the limit, and with it the few-events label. A coding can mix such a column into a continuous one, as $V + W$ in place of $V$. An indicator also makes a group of the rows where it is zero, which pools the other levels, so the reference level can change the limit by a small factor. And with more than 20 combinations that the columns do not fit one by one, only the levels of single columns count. The three move a fit only where an initial prediction lies beyond the limit. Where the mean of a level is hundreds of times below the others, the first can then shift an estimate by more than a standard error. The other two moved none by more than 0.01 standard errors in the cases tried |
| `method="drtmle"` | the walk and its rules read the columns as they are coded. The reduced regressions of a projection are fitted one basis column at a time, so the construction reads the coding under any solver |

The log-ratio scale alternates the fluctuation with the projection, and that exit reads `tol`. Under
a declared rule each round ends at a whole step, so the alternation can cycle and never settle. The
fit then warns once and names the number of folds that did not settle.

`tests/unit/test_projection_basis.py` compares the first steps, both ratios and the thresholds with a
`numpy` reference. It fits each axis, scale and targeting scheme at three codings, and asserts equal
estimates, errors, intervals and verdicts within $10^{-6}$ of a standard error. Its mutation controls
replace the metric by the identity or by a scaling of each column, drop $q(1-q)$, accept steps on the
raw norm, rank the iterates another way, sum the score in the raw columns, and let a declared rule
read `tol`.

### Per-arm outcome regression

`ModelSpec(outcome_by_arm=True)` fits one outcome regression for each treatment arm. The R
comparator is `drtmle(stratify=TRUE)`. The default fits one regression on the covariates and the
treatment.

| item | rule |
| --- | --- |
| training rows | in each fold, the rows with an observed outcome, a recorded treatment, and $A = a$ |
| design | the covariates alone, plus the intermediate under `intermediate=`. The treatment column is absent |
| prediction at the observed arm | the model of the row's own arm |
| prediction at a counterfactual $a$ | the model of arm $a$, on every row |
| arm-coded modified treatment policy | each row reads the model of its shifted arm |
| companion predictions | the same rule, for the evaluation companion of a doubly robust fit |

`_fit_outcome_by_arm` serves four sites: the primary nuisances, the nested inner designs of
`DRTMLE`, the C-TMLE selection base, and the honest base of `CTMLE(strategy="oat")`. Each site
runs the shipped call when the option is off.

The option composes with missing outcomes and missing treatment, an intermediate, strata,
clusters, weights, arm MSMs, point IPSI, C-TMLE base fits, OAT and `DRTMLE`. It adds a diagnostic
for each arm and fold under `diagnostics["outcome"]`. A Super Learner asks its split rule of each
arm's rows.

| refusal | trigger |
| --- | --- |
| R-f1 | a continuous dose. It has no arms. The error is a `CapabilityError` with code `invalid_declaration` |
| R-f2 | an arm with no training row in a fold. The error is a `DataError` that names the fold |
| R-f3 | a longitudinal design. The point-only message of the method applies |

[Scope and refusals](scope-and-refusals.md#targeting-and-fitting-option-refusals) gives each text.

`tests/unit/test_outcome_by_arm.py` compares the predictions with a hand fit of
`LogisticRegression` for each arm and fold at $10^{-12}$. It covers 12 compositions, among them
three arms, weights, clusters, strata, an arm MSM, point IPSI and a controlled direct effect. The
witness is an $A \times W$ interaction law. There the per-arm and pooled predictions differ by more
than $10^{-3}$ at the primary, nested, selection and OAT sites.

Mutation controls swap the arm models, drop the arm from the mask, and read the observed arm for a
shifted arm. Each fails the hand comparison. On the R fixture `drtmle_stratify.json`, the arm
regressions agree with `drtmle(stratify = TRUE)` to $10^{-8}$ and the estimates to $10^{-6}$.

The option changes the outcome model class and nothing else. The remainder is the ordinary
product $P_0[(g_0 - g_n)/g_n\,(\bar Q_0 - \bar Q_n)]$, so the Wald interval needs both nuisances
at a product rate, and double robustness is unchanged. A per-arm fit helps where a pooled
regression misses an arm-by-covariate interaction. An arm with few rows gives its regression
few rows to learn from.

**Evidence.** The [per-arm study](method-evidence/option-outcome-by-arm.md) checked ATE
interval calibration in four settings. Its primary accuracy checks also measured coverage for
both arm means on the binary law in sample. For independent observations and two treatment
arms, these are the Wald intervals that can read `supported` under the usual conditions.

| fit | outcome | eligible estimates on the T53 rows |
| --- | --- | --- |
| in sample | binary | ATE and both arm means |
| in sample | continuous without declared bounds | none, even for the ATE |
| stacked | binary or bounded | ATE only |

Request `ate` directly, alone or with either or both arm means. On a stacked fit the means
read `experimental` even when the ATE reads `supported`. Asking for a risk ratio (`rr`) or an
odds ratio (`or`) takes the whole request outside T53, so every interval in that fit reads
`experimental`, including the ATE. The study did not check either ratio, the ATT or the ATC.

After fitting, `ratio()` and `contrast()` give experimental intervals on these rows, even
for the difference of two supported means. The original estimates keep their labels. A stacked
mean whose interval is withheld is experimental too: an error common to both arms cancels in
the ATE and stays in the mean.

No study cell can show that the option was honoured: with the correct mechanism the pooled fit
is also unbiased in the exact-law limit, with an SE ratio of 1.0001 (binary) and 1.0010
(bounded), so every cell would read the same if the option were ignored. The pooled rows are
reported for comparison and are not evidence that the option helps. The per-arm fit is more
efficient by 0.19% of SD on the binary law and 2.36% on the bounded law.

The evidence that the option does what it says is the fast tier. In
`tests/unit/test_option_outcome_by_arm_witness.py`, on an exact finite law with an
intercept-only mechanism, the per-arm fit returns the truth to $10^{-10}$ and the pooled fit
misses it by the exact targeting limit of its regression. A spy on the study's own fits checks
that each arm's regression reads only that arm's rows and the covariates.

### A binary outcome regression with one value

A binary outcome regression whose training rows all hold 0, or all hold 1, is that value, and no
learner runs there. One is the maximum-likelihood probability of the value the rows hold. A
standard classifier such as `LogisticRegression` refuses such a target, and a learner that
accepts it returns a value at or near the class. The targeting step starts a prediction of 0 or 1
at its probability bound (`alpha`), as it does any prediction. This is the point-treatment form of
the longitudinal rule in [a node with no event](longitudinal-tmle.md#a-node-with-no-event).

The [interval check](inference.md#a-difference-with-a-constant-treatment-level)
uses scored followers of each policy. If just one treatment level among
them has no events, the mean can lose its interval even when training
succeeded. A direct comparison checks the net contribution of those rows
on its own scale.

| regression | result |
| --- | --- |
| the pooled outcome regression of a cross-fitted plain `TMLE` of a discrete treatment without a learned rule, stacked or fold-evaluated, outside the arm-indexed stacked contract | that fold's regression is the value. The sample still needs each class in one independent unit |
| the pooled outcome regression of any other cross-fitted fit (the arm-indexed stacked contract, `CTMLE`, `DRTMLE`, `AdaptiveIPTW`, a learned rule, a continuous dose) | not reached. A training complement without both outcome classes is refused before any learner, as the preflight of [stacked CV-TMLE for arm-indexed targets](#stacked-cv-tmle-for-arm-indexed-targets) states. Those fits read the outcome regression in a search, a rule or a reduced regression that the rule has not been checked against |
| the per-arm outcome regression (`outcome_by_arm=True`), one arm's training rows in a fold | that arm's regression in the fold is the value. With a package `SuperLearner`, the preflight asks two rows of a class only of a complement that holds at least one, because a complement with none fits no Super Learner. One row of a class is still refused |
| the `DRTMLE` leave-two-out outcome regressions of `reduced_crossfit="foldwise"`, pooled or per arm, the rows outside a pair of folds | that pair's regression is the value. With a package `SuperLearner`, a pair that keeps one row of a class is refused after the fold draw and before any learner, and the refusal names the pair and `reduced_crossfit="pooled"` |
| a treatment-mechanism regression | not read by this rule. A complement without an arm is a positivity failure, and the fit keeps its refusal |
| the per-arm outcome regression of an in-sample fit, an arm whose observed outcomes hold one value | that arm's regression is the value. The estimates that read the arm withhold the interval through the `constant_arm_cell_plugin` status ([inference status](inference.md#inference-status)) |
| the pooled outcome regression of an in-sample fit | not read by this rule |

With three or more arms, `att[a]` and `atc[a]` read only arm `a` and the reference.
A constant third arm does not withhold those intervals. A controlled direct effect checks
the arms at the fixed intermediate level.

A constant fold changes no status. A sample arm whose outcomes hold one value takes
`constant_arm_cell_plugin` with or without the rule. The nuisance report of the outcome model
names `TMLE_CONSTANT_TARGET_IN_FOLD` in `fold_omission` and the one-based folds in
`omitted_folds`, and the full summary adds a line for them. The model's row stays and reads every
fold's predictions, so its log loss reads a fold's exact 0 or 1 at the report's clip of
$10^{-12}$. The leave-two-out regressions are not reported, because the report reads the
production predictions.

`tests/unit/test_constant_target_in_fold.py` builds a fold of one value for the per-arm and the
leave-two-out regressions, and an in-sample arm of one value.
`TestAPlainTMLETakesTheRule` in `tests/unit/test_fold_policy_rules.py` strands both events of a
sample in one fold of a pooled fit, stacked and fold-evaluated, and checks that fold's exact 0
and its record; its control turns the rule off and sees the complement refused again. It checks the predictions, the
targeting bound, the report and the status. Its mutations remove the rule and see the
classifier's two-class error return. A second control passes the rule to the treatment-mechanism
regression and sees the pinned refusal change, and a third restores the Super Learner preflight's
two-row rule and sees the constant fold refused. `TestLeaveTwoOutSuperLearner` does the same
for a leave-two-out pair, and its controls remove the pair check, which lets the Super Learner's
own one-member error through, or the exemption, which refuses the constant pair.

### Treatment-mechanism covariates

`PointTreatment(treatment_adjustment=[...])` lets the treatment mechanism read a subset $W_g$ of the
adjustment set $W$. `TMLE.fit(treatment_covariates=)` is the low-level entry. The R comparator is
`ctmle` with `Wg=`. The subset may be empty. The outcome regression and every other nuisance keep
the full set.

| nuisance | covariates it reads |
| --- | --- |
| treatment mechanism, including the dose density and the classifier ratio | $W_g$ |
| covariate screening and the retained set | $W_g$ |
| outcome regression | $W$ |
| outcome and treatment observation | $W$ |
| policy rule evaluation | $W$ |

The declaration restricts the observed-data model, and it does not change the estimand. The
design carries a pinned text in `Identification.model_restrictions`. Every estimator on the design
prints it under Assumptions in `summary(detail="full")`, and a low-level fit prints the same text
from the data. The text reads, with $W_g$ written as `{name, name}`:

> statistical-model restriction, treatment-mechanism covariates {Wg}: the treatment mechanism
> depends on the adjustment covariates only through {Wg}. It restricts the observed-data model and
> does not change the estimand. The fit is consistent when the treatment mechanism fitted on {Wg}
> is consistent, which needs the restriction, or when the outcome regression is consistent. The
> interval needs the restriction and both fitted models consistent at the usual product rate. When the
> restriction fails, the remainder is first order in the outcome-regression error. To exclude
> instruments, omit them from adjustment= instead: the outcome regression and the treatment
> mechanism then both use {Wg}.

The inference status stays `influence_curve`, claimed under the declared restriction.

The interval needs no new variance under the restriction. The ATE $\psi = E[Q(1, W) - Q(0, W)]$
does not depend on $g$, and its nonparametric efficient influence curve
$D^* = (A/g - (1 - A)/(1 - g))(Y - Q) + Q(1, W) - Q(0, W) - \psi$ is also the canonical gradient
in the model with $g_0$ known (van der Laan & Gruber 2012, Section 2.3; see
[known treatment mechanisms](../references.md#known-treatment-mechanisms)). The restricted
model lies between the two, so its tangent space contains the known-mechanism one, and $D^*$ is
its canonical gradient too. With $g$ fitted inside the restriction the remainder is the ordinary
product, and the Wald interval of the plug-in variance is valid and efficient in the restricted
model.

The restriction can be tested from the data: it says that $A$ is independent of
$Z = W \setminus W_g$ given $W_g$. A likelihood-ratio test of the columns of $Z$ in a treatment
regression on $W$ is one such test. It detects only the dependence that the regression can
represent, and a non-rejection does not establish the restriction. Choosing the declaration from
the same data is a data-adaptive selection that the interval does not account for, so the
declaration should rest on design knowledge, such as a known treatment assignment rule.

#### The remainder when the restriction fails

Write $Z = W \setminus W_g$ and $\bar g(W_g) = E[g_0(W) \mid W_g]$. A fit on $W_g$ has
$g_n \to \bar g$. For the arm-1 mean the remainder splits in two:

$$
R_2 = P_0\big[(1 - g_0/\bar g)(Q^* - Q_0)\big] + P_0\big[(g_0/\bar g - g_0/g_n)(Q^* - Q_0)\big].
$$

Because $E[1 - g_0/\bar g \mid W_g] = 0$, the first part equals
$P_0[(1 - g_0/\bar g)\{(Q^* - Q_0) - E[Q^* - Q_0 \mid W_g]\}]$. So it is linear in the part of the
outcome error that varies with $Z$ given $W_g$, and its factor does not shrink. The second part is
a product, and it is first order in $g_n - \bar g$ when $Q$ is wrong, which is the ordinary
one-wrong case.

| case | first part | interval |
| --- | --- | --- |
| A: $g_0$ depends on $W$ only through $W_g$ | 0 (the H1 analogue) | covered at the product rate |
| B: instruments in $Z$, $Q_0$ free of $Z$ given $(A, W_g)$, $Q_n$ on the full $W$ | linear in the $Z$-varying outcome error | **not covered** |
| B, with $Z$ also removed from `adjustment=` | 0 (the H2 analogue: a TMLE of $(W_g, A, Y)$) | covered |
| $Z$ holds confounders | linear | not covered |

For $Q = Q_0 + \delta k$ the identity $\text{error} = P_0[(1 - g_0/\bar g)\,\delta k]$ is exact only for
`fluctuation="linear"`. There targeting moves $Q$ by $\epsilon/\bar g$, a function of $W_g$, which
the factor annihilates. Under the default logistic fluctuation the update is not a function of
$W_g$. The exact identity is $\text{error} = P_0[(1 - g_0/\bar g)(Q^* - Q_0)]$ with the targeted
$Q^*$.

The exact-law check draws $W_1$ and $Z$ as independent Bernoulli(1/2) variables.

| quantity | value |
| --- | --- |
| true mechanism $g_0$ | $0.25 + 0.25 W_1 + 0.25 Z$ |
| projected mechanism $\bar g$ | $0.375 + 0.25 W_1$ |
| true outcome regression $Q_0(a, W_1)$ | $0.2 + 0.3a + 0.2W_1$ |
| fitted outcome regression $Q$ | $Q_0 + 0.1Z$ |

The cell probabilities are multiples of 1/16, so $16m$ rows give $P_n = P_0$ exactly.

| case | linear fluctuation, arm-1 error | logistic fluctuation, arm-1 error |
| --- | --- | --- |
| $k = Z$ | $-0.0133333$ ($-1/75$, equal to the $\delta$-formula) | $-0.0138815$ (equal to the $Q^*$ formula) |
| $k = W_1$ | 0 | 0 |
| $g_0 = \bar g$ | 0 | 0 |

`tests/unit/test_treatment_covariates.py` reproduces the table with $m = 64$ (1,024 rows),
`cross_fit=False`, `q_bounds=(0, 1)` and `g_bounds=(0.01, 0.99)`. The default `q_bounds` widen the
outcome range by 10%, which moves the errors to $-0.0080000$ and $-0.0069586$. The test uses a
cell-mean classifier, which returns $\bar g$ on $\{W_1\}$ and $g_0$ on $\{W_1, Z\}$ exactly, and a
raw-scale outcome stub.

| test | assertion |
| --- | --- |
| witness, linear | the error equals $P_0[(1 - g_0/\bar g)\,\delta k]$ at $10^{-10}$, and $\lvert\text{error}\rvert > 10^{-3}$ |
| witness, logistic | the error equals the $Q^*$ formula at $10^{-10}$, and $\lvert\text{error}\rvert > 10^{-3}$ |
| vanishing controls | $k = W_1$ and $g_0 = \bar g$ give 0 at $10^{-10}$ |
| case B with $Z$ out of `adjustment=` | the error is 0 at $10^{-10}$ |
| mutation: fit $g$ on the full set | the classifier then returns $g_0$, the error becomes 0, and the witness fails |
| spy learner | the mechanism learner sees exactly $W_g$ at every site. The other learners see the full set |

**Advice.** To exclude instruments, omit them from `adjustment=`. Both models then use $W_g$.
Use `treatment_adjustment=` when the outcome regression needs the columns and you can justify
the restriction on the treatment mechanism.

**Evidence.** For a binary outcome under the restriction, the
[study](method-evidence/option-treatment-adjustment.md) tests ATE interval calibration in
sample and stacked. Each fit requests both arm means, but only the in-sample primary analysis
reports their coverage. With the ATE and both means together, `T54.in_sample` supports all
three intervals and `T54.stacked` supports only the ATE interval.

A request that includes a risk ratio or an odds ratio makes every estimate in that fit
`experimental`. The same label applies to the ATT, ATC and post-fit ratios and contrasts,
even a difference of supported means. Request `ate` directly for that difference
([scope and refusals](scope-and-refusals.md#targeting-and-fitting-option-refusals)).

The study also checks double robustness with the mechanism on $W_g$. It examines case B
with an instrument $Z$, an outcome GLM on $W$ and the constructed outcome error
$n^{-1/4} Z$ on the logit scale. That fit's exact-law bias is 0.95, 1.35 and 1.91 standard
deviations at n = 1,000, 4,000 and 16,000, and with the mechanism on the whole set it stays
below 0.001. Without the constructed error, the case-B fit is unbiased, but its reported
standard error converges to 0.916 of its true one, from the stacked estimating equations of the
two GLMs and the targeting step.

#### Compositions

| composition | result |
| --- | --- |
| `DRTMLE` | the design prints the restriction. The full summary adds a line under Method details: when treatment depends on other covariates too, the treatment model is wrong, and no result shows that the interval keeps its coverage. The mechanism-wrong rows of the [case table](dr-tmle/theorem.md#the-conditioning-terms-are-linear-in-one-error) decide the interval |
| `CTMLE` | the pool, the ordering, the candidates and the lasso design read $W_g$. See [collaborative TMLE](collaborative-tmle.md#treatment-mechanism-covariates-and-the-candidate-pool) |
| the omitted-variable bound | admitted on a plain `TMLE` fit, under the restriction. The fitted Riesz representer uses $g_n(W_g)$. See [the bound](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours) |
| `with_extra_covariate`, used by the common-cause refutation | the new column joins $W_g$, so the refit keeps the restriction on the old columns |
| `without_covariates` | the field is intersected with the remaining columns |

A refusal covers each composition that has no meaning.

| refusal | trigger |
| --- | --- |
| R-h1 | a column outside `adjustment=` |
| R-h2 | `CTMLE(strategy="oat")` |
| R-h3 | point `incremental=`, because the shift is a function of the fitted propensity score |
| R-h4 | a known `treatment_probabilities` |
| R-h5 | a C-TMLE `candidates=` or `ordering=` outside the subset |
| R-h6 | a repeated name |

[Scope and refusals](scope-and-refusals.md#targeting-and-fitting-option-refusals) gives each text.
The R fixture `ctmle_wg.json` checks the candidate pool of the restriction. See
[treatment-mechanism covariates and the candidate pool](collaborative-tmle.md#treatment-mechanism-covariates-and-the-candidate-pool).

### Covariate screening

`screen_treatment=True` fits the treatment mechanism on a subset of $W_g$ chosen by the outcome.
Inside each training set, $Y$ and every column of $[W_g,\ W_g \cdot T]$ are regressed on a basis
$B(A)$ of the treatment, and a lasso of the outcome residual on the covariate residuals, weighted
and standardized, chooses its penalty by cross-validation at the minimum (`lambda.min`). A
covariate is kept when its main term or any of its products with $T$ is nonzero.
`min_retain=` is the fewest kept; `None` is R's `min(ceil(n_eff / 20), p)`, with
`n_eff = min(5 * smallest arm count, n)` on a discrete treatment and `n_eff = n` otherwise, so the
default keeps every covariate unless $p$ is large next to the effective sample size. Below the
floor, covariates are added in the order they enter the lasso path, then by their residual
correlation with the outcome.

| treatment | $B(A)$, held fixed | $T$, the interaction terms |
| --- | --- | --- |
| binary or categorical | intercept and drop-first arm indicators | the arm indicators |
| continuous dose | intercept and a cubic spline with four interior quantile knots | the centred dose |
| vector | each component's basis above | each component's terms above |

The rule holds the treatment fixed because an exposure-only covariate (an instrument) predicts
the outcome marginally through $A$, so a marginal outcome screen keeps it. Shortreed and
Ertefaie (2017, Section 3) weight their propensity penalty by an outcome regression on $X$ and
$A$ for this reason, adding treatment-covariate interactions under effect heterogeneity
(Section 5). Brookhart et al. (2006, pages 1152 and 1155 to 1156) define the covariate roles by
an outcome model that includes the exposure. Both report that exposure-only covariates inflate
the variance without reducing bias, and that outcome-only covariates reduce it.

A confounder dropped from the treatment mechanism leaves the estimate consistent when the
outcome regression is consistent. The remainder is then first order in the outcome-regression
error, so the influence-curve interval also needs that error to be $o_P(n^{-1/2})$, which a
data-adaptive regression does not give ([DR-TMLE](dr-tmle/index.md) addresses this case). The
estimate is biased when the outcome regression is not consistent. Brookhart et al. (2006, page 1156) advise
against excluding an exposure-related covariate in a moderate-sized study unless it is known to
be unrelated to the outcome. `lambda.min` errs towards keeping covariates, which reduces the
risk of that bias and lets some exposure-only or noise covariates through. The
selection is data-adaptive, so the plug-in robustness value refuses it (`screened` and
`treatment_design` in [validation methods](validation-methods.md)).

| | R `tmle` 2.1.1 `.prescreenW.g` | this package |
| --- | --- | --- |
| outcome model | lasso of $Y^\*$ on $W$ alone, family of $Q$ | lasso of the residuals after $B(A)$, squared loss, with $W \cdot T$ |
| floor default | `min(ceil(n_eff / 20), p)` | the same; `n_eff = n` for a dose or vector, where R's binary rule gives 5 |
| fill below the floor | `order(abs(cor(A, W)))`, ascending | lasso path entry, then residual correlation |
| outcome-missingness model | screened with the same set | not screened |
| where | the whole sample | each training set; the reported set is the whole-sample support |

Partialling on $B(A)$ is done once per training set, and the penalty search then runs on the
residuals. Inner folds keep each cluster whole and otherwise assign a unit by a fixed hash of
its index, so the screen reads neither treatment nor outcome to split. The witnesses with their
mutation controls are in `tests/unit/test_outcome_screen.py`: each law was checked on 200 seeds,
the witness holding on every seed and each control failing on every seed.

### Known treatment mechanism

For complete arm targets, [DR-TMLE](dr-tmle/index.md#which-guard-runs) also uses
ordinary targeting at the declaration when an in-sample or pooled reduced regression
is flexible. The cached probabilities must agree by row and arm. Bounds that move
them are refused. Varying weights require the probabilities of the target population.

A randomized trial fixes its treatment mechanism $g_0(a\mid W)$ by design. Declare it with
`treatment_probabilities=` in `TMLE.fit` or in `CausalData.from_frame`. In the study API, declare
it with `PointTreatment(treatment_probabilities=...)`. The fit then divides by $g_0$, and it fits no
treatment learner.

| form | reading |
| --- | --- |
| `{level: "column"}` | each level's probability is the named frame column. The columns are not adjustment covariates |
| `{level: array}` | one `(n,)` array per arm. Every arm must be named |
| `(n, K)` array | columns in the sorted level order |
| `(n,)` array | two arms only, read as $P(A = \text{levels}[1]\mid W)$ |

The declaration is a data field (`CausalData.known_treatment`), not an estimator setting.
`TMLE.fit` accepts it beside a dataframe, and the array forms beside a prepared `CausalData`. A
container that already declares a mechanism refuses a second declaration. A known mechanism also
refuses `treatment_adjustment=`, because the declaration restricts a fitted mechanism and a known
one is not fitted.

The claims below hold when every mechanism the fit divides by is declared. For a
point treatment, that is complete data with no `intermediate=`.

With $g=g_0$ the remainder
$P_0\{(g-g_0)/g\,(\bar Q-\bar Q_0)\}$ is zero. The estimate is then consistent for any limit
$\bar Q_\infty$ of the outcome regression. When the regression is fitted out of fold, or lies in a
Donsker class, the estimate is asymptotically linear with influence curve exactly
$D^*(\bar Q_\infty,g_0)$. Moore and van der Laan (2009), Section 2, state the consistency.
Their Section 5 states that inference with the true mechanism is not conservative. The table gives
the curve each fit reports.

| fit with a declared mechanism | reported curve | source |
| --- | --- | --- |
| arm means, ATE, RR, OR, PAR, PAF, regimes and MSMs, on complete data | the ordinary curve at $g_0$, which is the exact influence curve | Moore and van der Laan (2009), Sections 2 and 5 |
| missing outcomes (`delta=`) and a controlled direct effect (`intermediate=`) | the ordinary curve at $g_0$ and at the estimated second mechanism. The declaration replaces the treatment mechanism only. The observation mechanism $\hat\pi$, or the intermediate mechanism $\hat q_z$, is still estimated. The remainder is the product of that mechanism's error and the outcome error, so the ordinary TMLE conditions apply. The interval is established when both are consistent at a product rate. It is not established for a wrong outcome regression | the missing-outcome and controlled-direct-effect contracts above |
| ATT and ATC | the shipped curve at $g_0$, which is exact. With `conditional_form="known_score"`, the known-score curve, which is the efficient one in the model with $g_0$ known | the algebra below; Chen, Hong and Tarozzi (2008), Theorems 1 and 2 |
| `incremental=` | the curve of the known stochastic regime $q_\delta(g_0)$, with no mechanism term, for any number of levels | Kennedy (2019), the remark after Corollary 2 |
| `learned_rule=` | the shipped learned-rule curve. The rule reads the outcome regression only | the learned-rule contract above |
| `DRTMLE` | see the [DR-TMLE contract](dr-tmle/theorem.md#a-known-treatment-mechanism) | Benkeser et al. (2017), Theorem 1 |
| `LTMLE` | see [known node mechanisms](longitudinal-tmle.md#known-node-mechanisms) | van der Laan and Gruber (2012), Theorem 2 and Section 4 |

A known mechanism is not the only choice. The table compares the three mechanisms a trial analyst
can use.

| mechanism | what the interval means |
| --- | --- |
| the declared design mechanism, on complete data with no `intermediate=` | an interval that is not conservative, for any limit of the outcome regression. The regression must still be fitted out of fold or lie in a Donsker class, such as a fixed parametric model: an adaptive learner fitted in sample can overfit, and then the empirical-process term is not $o_P(n^{-1/2})$, which biases the estimate, and the in-sample residuals understate the influence-curve variance |
| maximum likelihood in a parametric model that contains $g_0$, such as a logistic regression on the randomization strata | a smaller true variance when $\bar Q$ is wrong. The reported standard error is then conservative (Moore and van der Laan 2009, Section 4.2 and Section 7.3, Table IV; Petersen et al. 2014, Section 3.7) |
| a flexible treatment learner, with an outcome regression that can be wrong | the TMLE need not be asymptotically linear (Benkeser et al. 2017). Use the declared mechanism |

The registered [known-mechanism TMLE study](method-evidence/known-treatment-mechanism.md) reports
the spread of the first two side by side, as a row with no verdict. The
[randomized-pilot example](../examples/randomized-pilot.ipynb) fits a stratified pilot with its
declared chances, and beside it the same TMLE with a misspecified fitted mechanism and the same
wrong outcome regression.

**The ATT and the ATC.** Write $p=P(A=1)$ and $\bar Q_{a,0}$ for the true arm regression. At the
declared mechanism,

$$
P_0\{A(Y-\bar Q_1)\} = P_0\{g_0(\bar Q_{1,0}-\bar Q_1)\}, \qquad
P_0\Big\{(1-A)\frac{g_0}{1-g_0}(Y-\bar Q_0)\Big\} = P_0\{g_0(\bar Q_{0,0}-\bar Q_0)\}.
$$

The shipped plug-in is the treated mean of $\bar Q^*_1-\bar Q^*_0$. With the ATT score
equation, it gives $\hat\psi-\psi_0=(P_n-P_0)D^*_{\text{ATT}}(\bar Q_\infty,g_0)$ up to
the empirical-process term. The remainder is zero for any $\bar Q$, and the ATC is the mirror
image.

The shipped curve is not the efficient one when the score is known. The bound for the ATT with a
known score is smaller than with an unknown one, by
$E_0\{g_0(1-g_0)(\tau_0-\psi_0)^2\}/p^2$, where $\tau_0=\bar Q_{1,0}-\bar Q_{0,0}$ and $\psi_0$
is the ATT. Chen, Hong and Tarozzi (2008, Theorems 1 and 2), Imbens (2004, Section 2.5) and
Frölich (2002, displays (9) and (10)) state both bounds and credit Hahn (1998). The ATE bound is
the same for both.

`TMLE(conditional_form="known_score")` reports the TMLE of the model in which $g_0$ is known. With
$g_0$ known the ATT is the functional $E\{g_0(W)\tau(W)\}/E\{g_0(W)\}$ of the covariate law
and the outcome regression alone. The fit runs the shipped targeting step and reports the plug-in

$$
\hat\psi=\frac{P_n\{g_0(\bar Q^*_1-\bar Q^*_0)\}}{P_n g_0}
$$

with influence curve

$$
D_{\text{KS}}=\frac{1}{p}\Big[A(Y-\bar Q_1)-(1-A)\frac{g_0}{1-g_0}(Y-\bar Q_0)+g_0(\tau-\psi)\Big].
$$

It is the shipped curve minus its projection $(A-g_0)(\tau-\psi)/p$ on the mechanism's tangent
space. By the identities above, $\hat\psi-\psi_0=(P_n-P_0)D_{\text{KS}}(\bar Q_\infty,g_0)$ up
to the empirical-process term, for any limit of the outcome regression. With missing outcomes or
a controlled direct effect the residual carries the shipped factors, and the remainder is the
shipped product of the second mechanism's error and the outcome error. The ATC is the mirror
image, with weight $1-g_0$. With $K$ arms, the ATT of arm $a$ weights by $g_0(a\mid W)$ and the ATC
by $g_0(r\mid W)$.

At a consistent outcome regression $D_{\text{KS}}$ attains the known-score bound, so its variance
is the smaller one. The gain is zero only when the effect $\tau_0$ is constant where
$0<g_0<1$, and a completely randomized trial gains too: the known-score form averages every
unit's covariates, the default form only the treated units'. With a wrong outcome regression
neither curve's variance is smaller in general.

Both forms estimate the population ATT. As an
estimate of the effect among the treated units actually in the sample, the known-score form
carries the extra term $-(A-g_0)(\tau-\psi)/p$, so the default `"arm_mean"` form suits that
question. Without a declared mechanism the option is refused: the weighting term would carry the
first-order error of $g_n$, which the curve omits. `tests/unit/test_known_score_att.py` checks the
curve against the numerical Gateaux derivative of the fixed-$g_0$ functional on the binary,
weighted, three-arm, missing-outcome and controlled-direct-effect laws, and the variance gain
exactly. In the [known-score ATT study](method-evidence/known-score-att.md), the continuous
in-sample row (`T55.in_sample`) lacks declared bounds. Its intervals read experimental even
with the correct assignment probabilities. The binary and stacked bounded rows retain their
[population outcome conditions](inference.md#rare-outcomes-in-point-tmle).

**Incremental interventions.** With $g_0$ known, $q_\delta(g_0)=\delta g_0/(\delta g_0+1-g_0)$ is
a known stochastic regime. With $K$ levels it is $q_\delta(a\mid W)=\delta_a g_0(a\mid W)/D_\delta(W)$. The model with a known mechanism has no mechanism scores, so the
efficient curve is Kennedy's curve projected off that tangent space. The projection removes the
middle term in $(A-g)$ and leaves the regime curve. Kennedy (2019), arXiv v3, states it after
Corollary 2: "If the propensity scores were known, the efficient influence function would just be
the first weighted average term." The fit therefore solves no mechanism equation.
`tests/unit/test_known_treatment_mechanism.py` checks that the fit equals the
`Stochastic(density_kind="known")` fit at $q_\delta(g_0)$.

**Modified treatment policies.** A discrete `policies=` fit reads $g$ only in the ratio
$g^d/g$, and the plug-in reads the observed treatment. A declared $g_0$ is the degenerate estimate
$g_n=g_0$. The remainder is a product of the ratio error and the outcome error, so it is zero.
The shipped curve at $(\bar Q_\infty,g_0)$ is therefore exact. The fit evaluates the discrete formula at the
declaration. `tests/unit/test_known_treatment_mechanism.py` checks that the fit equals the fit
whose learner returns $g_0$, at two and three arms. An explicit `ratio="classifier"` learns the ratio, so it
is refused beside a declaration, and the default `ratio=None` resolves to the density route.

**Weights.** A weighted fit estimates the parameter of the tilted law $dP_w = w\,dP/E[w]$
(see the module docstring of `cleverly.data.weighting`) and divides by that law's mechanism. By Bayes' rule

$$
P_w(A=a\mid W) = \frac{g_0(a\mid W)\,m(a,W)}{\sum_{a'} g_0(a'\mid W)\,m(a',W)},
\qquad m(a,W) = E[w\mid A=a,W],
$$

which equals $g_0$ when $w$ depends on $W$ only. A declaration beside non-constant weights
therefore has two readings that the data cannot tell apart, and `mechanism_law=` names one. Without
it the fit refuses before any learner. Constant weights tilt nothing, so they need no reading.

| `mechanism_law` | the declaration is | the fit |
| --- | --- | --- |
| `"target"` | the tilted law's mechanism: randomization before sampling, as in a case-cohort subsample of a trial whose weights undo the subsampling, or weights that read $W$ only | divides by it. Every claim above holds, with $P_w$ in place of $P_0$ |
| `"sample"` | the mechanism of the rows as drawn, which the weights may tilt because they read $A$ or $Y$ | estimates $\hat g_w(a\mid W) \propto g_0(a\mid W)\,\hat r(a\mid W)$, where $\hat r$ is the treatment learner's classification of $A$ on $W$ with weights $v = w/g_0(A\mid W)$, normalised to mean one in each training fold |

When TMLE learns a discrete treatment mechanism with unequal design weights, each classifier's
`fit` must name `sample_weight`. This includes the final classifier of a nested pipeline and
every candidate in a treatment ensemble. Accepting `**kwargs` alone gives no assurance that the
classifier uses the weights. Without a declaration, each training fold receives its rows of the
design weights normalized to mean one over the full sample. Only the sample-law tilt above
rescales $v$ within each training fold. See [pipeline weight routing](nuisance-learners.md#what-a-learner-must-provide).

The `"sample"` route rests on $P_v(A=a\mid W) = m(a,W)/\sum_{a'}m(a',W)$, so the normalised
product is $P_w(A=a\mid W)$ for any positive $g_0$. The result is an estimated mechanism, and the
fit is an ordinary estimated-mechanism TMLE. Its remainder is
$P_w\{(\hat g_w-g_w)/\hat g_w\,(\bar Q-\bar Q_{w})\}$, so the estimate is consistent when either
$\hat r$ or the outcome regression is, and the interval holds when both are consistent and the
product of their errors is $o_P(n^{-1/2})$. The fit is not efficient in the smaller model in which
$g_0$ is known: the declaration enters only as an offset of the classifier, and no projection onto
that model is taken. `TMLEConfig.treatment_mechanism` reads `"estimated"`, the support key carries
no `known_mechanism` qualifier, and every reader below treats the fit as estimated. The treatment
learner must accept `sample_weight`, or the fit refuses before any learner, because an unweighted
classifier returns the sample shares and the product would be $g_0^2$ normalised.

Both readings are exact on a case-cohort sample of a trial whose design mechanism is declared
(`tests/unit/test_known_mechanism_weights.py`, W3), since the `"sample"` product equals $P_w$ for
any positive $g_0$. The choice decides what the interval needs: `"target"` needs nothing of the
outcome regression, and `"sample"` needs the classifier and the regression consistent. Use
`"target"` when the randomization happened before the sampling that the weights undo. Both
readings treat the weights as fixed. A cohort whose subsample was measured with declared or
modelled chances is a two-phase design, which
[two-phase and case-control samples](#two-phase-and-case-control-samples) reads from the cohort
rows, with an interval that credits the unmeasured ones.

The registered study
[a declared treatment mechanism beside sample-reading weights](method-evidence/known-mechanism-sample-weights.md)
measures the `"sample"` fit on a binary law whose weight reads $A$ and $W_1$, cross-fitted on five
folds with parametric learners. The interval is calibrated at n = 1,000, 4,000 and 16,000 when both
nuisances are correct, the estimate stays unbiased with either the outcome regression or the tilt
classifier wrong, and the `"target"` reading of the same declaration is biased. Its support row
`T56` requires the support-key qualifier `tilted_mechanism`, so it covers this route and not an
ordinary weighted fit with an estimated mechanism.

The causal reading needs one more condition when the weight reads $Y$. The tilted parameter
$E_w[\bar Q_w(a,W)]$ is computed from $P_w$, and it equals a counterfactual mean of the target
population only when the weights describe how that population was sampled. A weight that reads
the outcome, such as an outcome-dependent sampling weight, keeps the reading only when the
sampling fractions are known (see the module docstring of `cleverly.data.weighting`). Under
`"sample"`, randomization holds in the rows as drawn, $A \perp Y(a) \mid W$ under $P_0$. A weight
$w(A, W)$ keeps it under $P_w$, because $dP_w(Y(a), A \mid W) \propto dP_0(Y(a)\mid W)\,
g_0(A\mid W)\,w(A, W)$ factorises. A weight that reads $Y$ does not, so $\Psi(P_w)$ then has no
causal reading without a further argument.

A treatment learner given `treatment_covariates=` is refused beside a declaration in both readings,
so the classifier always sees the whole adjustment set.

**Bounds.** Truncating a known mechanism moves the estimate with no variance reason. Before any
learner, the fit checks each declared value against every bound pair it uses. These are the
ATE-family pair, and the ATT and ATC pair when `att` or `atc` is requested. If a pair would move
a value, the fit refuses:

> treatment_probabilities has {k} values outside the truncation bounds [{lo}, {hi}] (smallest
> {min}, largest {max}). Truncating a known design mechanism moves the estimate with no variance
> reason. Pass g_bounds=(lower, upper) that contains every known probability.

`truncation_curve()` evaluates only the pairs that the fit admits. An explicit bound whose
symmetric pair moves a declared value is refused with a sentence that quotes the
fit's condition, and with the `invalid_declaration` code. The default grid omits each canned pair that moves a declared value.
An admitted pair moves no declared value. Each row carries a `treatment_mechanism`
column that reads `"known"`. `tests/unit/test_known_treatment_mechanism.py` pins the refusal and
the default grid.

**Readers.** Each reader that refits uses the data it is handed, so the declaration follows the
rows.

| reader | declared mechanism |
| --- | --- |
| `n_bootstrap=` and the subset refutation | carried. Each replicate reads the declared values of the rows it drew |
| the placebo refutation | replaced by the placebo law's own mechanism. The placebo treatment is drawn independently of $W$ with the original arm shares, so each refit declares those constant shares and fits no treatment learner. Beside weights the shares read as `"target"`, because the placebo treatment is independent of $(W, w)$ |
| simulated confounding | carried as the flipped mechanism. The flip of strength $s$ is independent of $W$, so the flipped treatment's mechanism is $g_s(a\mid W)=(1-s)\,g_0(a\mid W)+s\,g_0(1-a\mid W)$. Each cell declares $g_s$, and its refit fits no treatment learner |
| `random_common_cause`, measurement error and the negative-control outcome | carried |
| replay and `refit` | carried. A refit of a known-mechanism fit reproduces it bit for bit |
| `retarget`, the truncation curve, the MNAR tilt, and the omitted-variable bound | read the cached declared mechanism |
| the omitted-variable `benchmark` | refused. A declared mechanism does not change when a covariate is dropped. Under `mechanism_law="sample"` it is refused too, because a refit without the covariates would still divide by the declaration that reads them |
| `rank_exposures` | not carried. Each candidate is a different treatment with no declaration |

A fit with `conditional_form="known_score"` (below) keeps that form in every reader that refits
or re-solves through the estimator: the bootstrap, `refit`, `retarget`, the truncation curve, and
the placebo, subset, simulated-confounding and other refit refutations. The dummy and simulated
outcome refutations take the ATT and ATC truth as the mean over every held row weighted by the
declared probability of the conditioning arm, the functional that form estimates. The MNAR tilt,
the omitted-variable bound (with its contour, elements and robustness value) and the marginal
sensitivity bound rebuild the ATT and ATC as the mean
over the conditioning arm, so they refuse those two estimands of a known-score fit, and run on
its other estimands. `rank_exposures` fits each candidate treatment with the arm-mean form,
because a candidate declares no mechanism. The figures read what the fit reports: the influence
plot of the ATT draws the known-score curve, and the truncation-curve figure draws the carried
sweep.

**Refusals.** Each of these refuses before any learner.

| composition | error | reason |
| --- | --- | --- |
| `CTMLE`, or `CollaborativeTMLEMethod` on a declaring design | `CapabilityError` | C-TMLE selects or fits the mechanism, and the declaration leaves nothing to select or fit |
| a continuous treatment | `CapabilityError` | the declaration gives arm probabilities, and a dose has a conditional density |
| `policies=` with an explicit `ratio="classifier"` | `CapabilityError` | the classifier learns the ratio that the declaration fixes. Pass `ratio="density"` |
| `treatment_delta=` | `CapabilityError` | a missing treatment needs $P(A=a\mid\Delta_A=1,W)$, which equals the design mechanism only when recording is independent of treatment given $W$ |
| `screen_treatment=True` | `ValueError` | the screen selects covariates for the treatment learner, which the declaration replaces |
| `DRTMLE(evaluation=...)` whose companion declares no mechanism | `CapabilityError` | the companion's mechanism must be its own declaration. Declare the same columns on an evaluation frame, or pass a `CausalData` companion that declares its own |
| a second declaration of the mechanism | `ValueError` | declare it once, on the data or at fit |
| `conditional_form="known_score"` without a declared mechanism | `CapabilityError` | the weighting term would carry the first-order error of the estimated mechanism, which the curve omits |
| `conditional_form="known_score"` on a fit that requests neither `att` nor `atc` | `MethodConfigurationError` | the option changes only those two estimates |
| `conditional_form="known_score"` on `DRTMLE`, `CTMLE` or `AdaptiveIPTW` | `MethodConfigurationError` | the form is a plug-in of `TMLE` |

The result records the choice. `TMLEConfig.treatment_mechanism` reads `"known"`, the summary
header prints `Treatment model: known (declared)`, and `to_frame()` adds a `treatment_mechanism`
column. A saved result keeps the record.

### Known regimes

For a known stochastic intervention $g^*(a\mid w)$,

$$
\psi_{g^*}(P)=E_P\left\{\sum_a Q_P(a,W)g^*(a\mid W)\right\}.
$$

Its efficient influence function has residual weight $g^*(A\mid W)/g_P(A\mid W)$ and a centered
plug-in term. Deterministic static and dynamic rules are degenerate cases of $g^*$. Identification
needs positivity only where the regime assigns mass. A fixed rule does not depend on $P$, so its
influence function carries no term for learning the rule.

`Rule` asks for this condition as a declaration: pass `rule_kind="known"`. The package refuses an
undeclared rule, and a rule declared `"estimated"`, when the rule is built. `TMLE` refuses both
again before any learner. For a threshold at a sample mean, the
[scope page](scope-and-refusals.md#wrong-by-construction) gives the ratio of the reported to the
exact standard error on one exact law.

A user-written `Intervention` class declares `density_kind = "known"` as an attribute. `TMLE`
refuses the class before any learner when that attribute is missing, `None`, or `"estimated"`.
Code cannot inspect a closure, so a false `"known"` declaration on a rule or a class still fits.
[RM28](https://github.com/esbraun/cleverly-tmle/blob/4ce96cda2bda93ba9233026977e3ff63ea3e0003/docs/roadmap.md#rm28-declared-densities-of-user-written-interventions) records the decision.

`Stochastic` asks for this condition as a declaration: pass `density_kind="known"`. The package
refuses an undeclared density, and a density declared `"estimated"`, when the regime is built.
`TMLE` refuses both again before any learner. For a population-law odds tilt of the mechanism,
the [scope page](scope-and-refusals.md#wrong-by-construction) gives the omitted variance term on
one exact law. A realized learned density defines a different target. Its inference needs
conditions that the `Stochastic` API does not check. The
[treatment-rules example](../examples/treatment-rules.ipynb) fits a random offer with known chances in sample.

`Static`, `Rule`, and `Stochastic` implement the intervention protocol. `RegimeMean` and
`RegimeContrast` define the levels and the contrasts. See Robins (2004), Diaz Munoz and van der
Laan (2012), and Diaz and van der Laan (2013). Implementation:
[`interventions/base.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/interventions/base.py)
and
[`interventions/support.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/interventions/support.py).

### Learned rules

`LearnedRuleValue` estimates the value of a treatment rule that the fit learns. The engine
spelling is `TMLE(learned_rule=LearnedRule())`. Van der Laan and Luedtke (2015), Section 7, define
the target, and their Appendix B gives its CV-TMLE. The target is a data-adaptive parameter. It
depends on the realized split and on the rules that the fit learns:

$$
\tilde\psi_{0n} = \frac1V \sum_{v=1}^V \Psi_{d_{nv}}(P_0),\qquad
\Psi_d(P) = E_P\,\bar Q_P(d(W), W),\qquad
d_{nv}(w) = \arg\max_a \bar Q_{nv}(a, w).
$$

Here $\bar Q_{nv}$ is the outcome regression that the fit trains on the training rows of fold
$v$, and $d_{nv}$ is its plug-in rule, the default `LearnedRule()`. A tie assigns the lowest arm
code. At two arms the rule is $\mathbb 1\{\bar Q_{nv}(1, w) - \bar Q_{nv}(0, w) > 0\}$, and a tie
assigns control. A treatment with more than two arms takes the argmax over every arm
([more than two arms](#learned-rules)).

Under the rule learners described below, a declared learner fits the rule on the same training rows
instead, and the target keeps its form. The target is not the value of one rule fitted on all
rows, which the in-sample fit of [one rule fitted on all rows](#learned-rules)
estimates, and it is not the value of the optimal rule, which
[the value of the optimal rule](#learned-rules) below reads from the same fit under further
conditions. The
[treatment-rules example](../examples/treatment-rules.ipynb) fits this target end to end.

This is the target of the fold-evaluated report, `cv_evaluation=True`
(`CrossFitting(fold_evaluation=True)`). The default stacked report weights the folds by their
weight mass instead, and [the stacked report](#learned-rules) below states it. The fold-evaluated
fit reuses the regime fluctuation and the fold-evaluated CV-TMLE. The table gives each step.

| step | what the fit computes | source |
| --- | --- | --- |
| rule | $d_i = d_{n,v(i)}(W_i)$ from the out-of-fold outcome regression, or from the fold's rule learner, so no fit that saw row $i$ sets its rule | JCI, Section 7.1 |
| clever covariate | $H_i = \mathbb 1\{A_i = d_i\} / g_{n,v(i)}(A_i \mid W_i)$, with $g$ truncated at `g_bounds` | JCI, Appendix B |
| fluctuation | one $\varepsilon$ on the pooled validation rows, with the weights $n / (V n_v)$ | JCI, Appendix B, Equation (21) |
| estimate | $\psi^*_n = (1/V) \sum_v \psi^*_{nv}$, where $\psi^*_{nv}$ is the mean of $\bar Q^*_{nv}(d_i, W_i)$ over the validation rows of fold $v$ | Montoya (2023b), Section 3.2 |
| influence curve | $D_i = H_i\,(Y_i - \bar Q^*_{nv}(A_i, W_i)) + \bar Q^*_{nv}(d_i, W_i) - \psi^*_{nv}$, centred at each fold's own estimate | Montoya (2023b), Section 4.2 |
| variance | $V^{-2} \sum_v n_v^{-2} \sum_{i \in v} D_i^2 + \max(0, C)$, where $C$ estimates [the covariance between the folds](#learned-rules) | the first part is JCI, Section 7.2, at equal folds. The second is this package's step |
| interval | the Wald interval at the 0.975 normal quantile, formed on the logit scale for a binary outcome ([inference](inference.md), the range-logit rule) and on the identity scale otherwise | Montoya (2023b), Section 4.2 |

"JCI" is van der Laan and Luedtke (2015). "Montoya (2023b)" is Montoya, van der Laan, Skeem and
Petersen (2023), *International Journal of Biostatistics* 19(1):239–259. The
[references](../references.md#point-treatment-and-stochastic-interventions) give every locator
and the version of each source that this project read.

The conditions come from JCI, Theorem 6 and Corollary 3. The data cannot confirm C2 to C4.

| id | condition |
| --- | --- |
| C1 | a bounded outcome: a binary outcome, or a continuous outcome with a declared `q_bounds` |
| C2 | strong positivity at every arm. `g_bounds` regularizes the fitted denominator only |
| C3 | a limiting rule: the fold curves converge to the curve of one fixed rule. Over more than two arms the package asks that the top two arms of the learner's limit tie only on a set of probability zero (its best arm is unique almost surely) |
| C4 | the fold-average remainder is $o_P(n^{-1/2})$. Alternatively, Corollary 3 requires Theorem 6 with $g=g_0$, negligible remainder replacement, and the linearization in Equation (14). Under these conditions, each fold's maximum-likelihood mechanism fit in a correct model gives a conservative interval |
| C5 | no Donsker condition, so the learners can be flexible |
| C6 | iid rows; or, under `id=`, iid clusters of bounded size whose number grows with $n$, with a fixed number of folds and at least 2 clusters in every validation fold; bounded observation weights under `weights=`, known and fixed, or declared estimated (`weights_estimated=True`), when the target is the value on the population the supplied weights describe and the interval treats them as fixed; no missing outcomes; an intermediate only as [an intermediate held at each level](#learned-rules) states |

C3 fails at an exceptional law, where the effect is zero for a share of units and the learner is
consistent. The fold rules then have no fixed limit. The curve's variance alone is too small
there, because the folds are correlated, and the covariance between the folds is added for that
reason. No limit theorem covers the interval at such a law, with the added part or without it. Two
registered studies measured the interval before that part existed, and a third measures it with that part. The
table gives their readings.

The omitted-variable bound's limits need three more conditions of their own, stated with the bound
([the bound of a learned-rule value](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)).
C3ν: the Lemma 3 score of each fold's rule converges in $L^2$ to the score of a fixed rule. C4ν:
$\lVert\hat g_v - g_0\rVert^2 = o_P(n^{-1/2})$ in each fold. C6ν: each fold norm $\nu_v^2$ stays
away from 0.

| study | laws | reading |
| --- | --- | --- |
| [gated study](method-evidence/learned-rule-cvtmle.md) | `non_exceptional` and `misspecified_limit`, which meet C3 | every primary test and every property cell passes. Coverage is 0.9465 and 0.9413 over 6,000 replications at n = 2,000 |
| [boundary study](method-evidence/learned-rule-cvtmle-boundary.md) | `exceptional`, where C3 fails, and `weak_blip`, within C3 | the interval without the covariance between the folds under-covers at each law. Coverage is 0.8938 and 0.8948, and the SE ratio is 0.8211 and 0.8314 |
| [study of the covariance between the folds](method-evidence/learned-rule-fold-covariance.md) | the same two laws and a constant effect of 0.05 | with that covariance the value covers 0.9376, 0.9435 and 0.9393 at n = 2,000, over 20,000 to 100,000 replications |

#### The covariance between the folds

The rule $d_v$ of fold $v$ is learned on the rows of every other fold, so it reads the rows on which
fold $u$ is evaluated, and $d_u$ reads the rows of fold $v$. The curve's variance sums the
variances of the fold errors as if they were uncorrelated. A cross-fitted fit of at least 3 folds
therefore also learns the rule $d_{uv}$ without each pair of folds, $V(V-1)/2$ more fits, and adds an
estimate of the covariance that the sum leaves out:

$$
T_{vu} = P_{n,v}\{D_v(d_v) - D_v(d_{uv})\},\qquad
C = \sum_{u \ne v} \omega_v\,\omega_u\,T_{vu}\,T_{uv},\qquad
\hat\sigma^2 = \hat\sigma^2_{\text{curve}} + \max(0, C),
$$

where $D_v(d) = H_d\,(Y - \bar Q^*_v) + \bar Q^*_v(d, W)$ is uncentred, $H_d = \mathbb 1\{A = d\}/g_v$,
$P_{n,v}$ is the mean over the rows of fold $v$, and $\omega_v$ is the fold's weight in the report:
$1/V$ on the fold-evaluated report, the fold's share of the weight mass on the stacked one. The
standard error, the intervals, the p-values, the simultaneous band and the omitted-variable limits
read $\hat\sigma^2$. No published source gives this term. It rests on the following identity, which is
this package's step.

Take the one-step estimate of each fold with no shared fluctuation, and let
$F_v = (P_{n,v} - P_0) D_v(d_v)$ be its error. Let $F_v^u$ be the same error when every fitted part, the
rule and the nuisances, comes from the fit without folds $u$ and $v$, and let
$\bar T_{vu} = F_v - F_v^u$. Then, at any sample size, at any law and for any learner,

$$
E[F_u F_v] = E[\bar T_{uv}\,\bar T_{vu}].
$$

The proof expands the product. Given the rows outside fold $v$, $F_v$ and $F_v^u$ have mean 0,
because their fitted parts do not read fold $v$. $F_v^u$ and $F_u^v$ share the fit without either
fold, so given the rows outside $u$ and $v$ they are independent with mean 0, and
$E[F_v^u F_u^v] = 0$. $F_v^u$ does not read fold $u$ at all, and $F_u$ has mean 0 given every row
outside $u$, so $E[F_v^u F_u] = 0$, and $E[F_u^v F_v] = 0$ in the same way. The identity needs
independent rows, or whole independent clusters in each fold; folds drawn without reading the data;
and learner randomness that does not depend on the data. It needs no limiting rule.

Four parts of the fit are outside the identity, so $C$ is approximate:

- $T_{vu}$ keeps the outcome regression of fold $v$ in both terms and changes only the rule. The
  difference is $o_P(1/n)$ once the regressions of the fold and of the pair converge to one limit,
  right or wrong. A known regime beside the rule then has a term of exactly 0.
- $T_{vu}$ is not centred at $P_0$. When the pair's rules differ on units with a nonzero effect,
  $C$ also holds the product of the two folds' differences in rule value. At equal folds the
  expected value of that product is not negative.
- The fluctuation and, under `weights=`, the normalization read the validation rows.
- The dependence between folds through an estimated treatment mechanism is not in $T_{vu}$. It is of the order
  that C4 sets aside.

$\max(0, C)$ is never negative, so on a symmetric scale the interval of one learned value or of its contrast with a known
regime contains the interval without the term. Where the
curve's interval covers at least 95% in the limit, the reported one does too. Under C3 the term
vanishes in the limit when the regret of the fold rules is $o_P(n^{-1/2})$. It can stay positive when the
limiting rule sits at a boundary where the effect is not 0, as under a wrong outcome model, and
the interval is then longer than it needs to be. At an exceptional law $C$ does not settle to a
constant, and its spread is about as large as its mean.

| setting | the term |
| --- | --- |
| a contrast, a transform, a stratum mixture | $T$ is linear in the estimate, as the curve is. The fit combines the matrices $\omega_v T_{vu}$ first and forms $C$ from the result. A known regime and the natural course have $T = 0$ |
| a contrast whose learned rule gives every row the comparator's arm | none. The estimated difference is 0 and so is its curve's variance, and the summary says that the two treatments agree on every row of the fit |
| strata, or an intermediate level | one $T$ for each stratum or level, on its own rows and fold weights |
| `id=` | each fold holds whole clusters, and $T_{vu}$ is the weighted mean over the rows of the fold's clusters. The $t$ reference is the curve's |
| `repeats` above 1 | the mean of the splits' $C$, clipped after the mean. The splits share rows, and their joint covariance is not separated, so the identity does not reach this case |
| a rule learner | the learner and its inner nuisance fits run again without each pair, with a seed that both orders of the pair share |
| a joint covariance, a band or a MOVER interval | see [covariance rules](inference.md#covariance-rules) |
| a rule replayed from `freeze_learned_rule(result)` | the frozen rule carries the pairs' rules, and a replay on the fit's own data and folds has the fit's term. A replay on a changed outcome or treatment has none, because the frozen rules did not read the new values |

The fit has no term, its key carries the qualifier `no_fold_covariance` and its `support.reason` says
so, in four cases: `LearnedRule(fold_covariance=False)`; 2 folds, where nothing is left to learn from without
both; a frozen rule replayed on other folds; and a pair whose remaining rows cannot teach a rule. Those
rows may lack an arm or an outcome class, or hold too few rows, clusters or cases for a learner,
which then raises a `ValueError`. In the last case the whole result keeps the curve's variance, and a
warning names the pair. An in-sample fit has no folds and no term.

`ParameterEstimate.folds` stores the matrices (`FoldTransfer`), `curve_std_error` gives the standard
error without the term, and `to_frame()` carries `variance_source="fold_covariance"`,
`influence_curve_std_err` and `fold_covariance_std_err`.
`tests/unit/test_learned_rule_fold_covariance.py` enumerates a law of 3 folds, where the identity
holds with refitted nuisances and the kept regression misses it by a known amount, and rebuilds the
stored matrices by hand.
`tests/unit/test_learned_rule_fold_pairs.py` checks that no pair's rule reads either fold.

#### When a fit withholds the interval

The [fold covariance study](method-evidence/learned-rule-fold-covariance.md) and the
[regret study](method-evidence/learned-rule-optimal-regret.md) report the intervals from
their runs on 2026-12-28. A fit can now return a point and a diagnostic standard error
but withhold its interval because the score separates. Each value and contrast counts
separately, including contrasts built after fitting.

A coverage floor asks how often a fit delivers an interval that covers. A withheld
interval counts as a miss. A ceiling or a control meant to detect undercoverage reads
only the intervals shown and fails if none were shown. Both readings use exact 99%
binomial limits. Bias and standard error calibration keep all successful fits. For lost
fits the study also checks each possible count of hits, restoring the losses to both
denominators.

The original pilots no longer assure a 0.90 chance of passing all gates together.
In the fold covariance screen, 33 of 563 hits in 600 draws of `fold_targeting` were
among 36 withheld intervals. That leaves 530/600 delivered and 530/564 shown.
Projecting the lost hit shares to the registered sizes gives lower limits below 0.92
for `fold_targeting` (0.8794) and for `strata` at W2 = 0 (0.9166) and W2 = 1 (0.9197).
This calculation holds hits on shown intervals fixed and ignores uncertainty in the
withheld shares. The earlier regret screen found 4 of 328 draws withheld in the
diagnostic setting `small_constant_effect`. Neither screen changes a verdict or label.

#### The label of a learned rule's value

Every fit that targets the learned rule's own value or its contrast with a known regime reads `experimental`, whichever
composition below it uses. Where the rules settle, the studies
cited below found intervals that cover well. At small effects the interval covers less, even with the
covariance between the folds.

The gated [study of that covariance](method-evidence/learned-rule-fold-covariance.md) shows how much.
The table gives the coverage of the 95% interval at 2,000 rows, with known treatment probabilities,
2 covariates and 10 folds, or 5 to 10 for the last two rows. Only the first two rows are gated,
with the 99% lower end at or above 0.92.

| outcome model and effect on the logit scale | the value | the contrast with treating no one | the contrast with treating everyone |
| --- | --- | --- | --- |
| logistic, with treatment-by-covariate terms, a clear effect that varies by unit | 0.949 | 0.947 | 0.955 |
| the same, effects of 0 to 0.15 | 0.938 to 0.943 | 0.930 to 0.937 | 0.933 to 0.940 |
| the same, no effect for 60% of units | 0.947 | 0.951 | 0.939 |
| logistic, main terms only, effects of 0.05 and 0.10 | 0.893 to 0.927 | 0.862 to 0.896 | 0.923 to 0.969 |
| terms chosen by BIC, an effect of 0.20 | 0.896 to 0.936 | 0.912 to 0.960 | 0.885 to 0.902 |

The high contrast numbers of the last two rows come largely from draws whose rule equals the known regime, where the
difference and its interval are 0. Without the term the second row covers 0.886 to 0.900, 0.848 to 0.868 and 0.832 to 0.862. The study also gates three rule
learners and eight compositions where no unit has an effect, and their values cover 0.931 to 0.946. It does not measure poor
overlap. In the package's simulations with poor overlap and no effect, on a numpy copy of the fit, the
value covers 0.89 and the contrast 0.88. The interval of a known regime alone covers 0.86 there, so most of
that miss is not the rule's.

No number of a fit shows which case it is. A label read from the estimated effect or from the
agreement of the fold rules would be read from the sample whose interval it judges, and it would be
granted most often where the interval misses. So no support row covers the value, and each estimate's
`support.reason` says so. A known regime or the natural course beside the rule has a fixed rule, but its
fit is no fit that a study licenses, and it reads `experimental` too, with a reason of its own. In a fit of its own it gets its own label.
`tests/unit/test_learned_rule_fold_covariance_readers.py` checks the label of each name, and a control that puts
one withdrawn row back shows that the row alone decides it.

#### Fold targeting, weights and clusters

Three settings of the fold-evaluated engine also apply to the learned-rule value. Each reuses the
construction that the engine ships for arm and regime targets, with the fold-local rule as the
regime.

| setting | what changes | source |
| --- | --- | --- |
| `targeting_scheme="fold"` | each validation fold fits its own $\varepsilon_v$ on its own rows, so each fold's score is solved exactly. The estimate and the variance keep the form above, also when a fold [does not identify a projection](msm-projections.md#a-validation-fold-without-the-feature) | Montoya (2023b), Section 3.2, Step 2(c), and Section 4.2. That each fold's remainder is then its own second-order term under C3 and C4 is this package's step |
| `weights=` | the target is the fold-average value in the weighted population of [weights, strata, and clusters](#weights-strata-and-clusters). The rule is the plug-in of the weighted outcome regression, so it is the rule of the weighted population. Each validation fold normalises its weights, its estimate $\psi^*_{nv}$ is the weighted mean over its rows, and its curve term is $(w_i/\bar w_v) D_i$ | the shipped weighted fold-evaluated fit. Weighted and unweighted rules differ in the limit only when the outcome regression is misspecified or the weight depends on the outcome |
| `id=` | the cluster is the unit. Folds move whole clusters, so each rule is learned on training clusters. Each fold term is the centred variance of the fold's cluster totals, with a $t$ reference on $J-V$ degrees of freedom at every cluster count ([CV-TMLE](cv-tmle.md#the-algorithm-as-implemented)). | the shipped clustered fold-evaluated fit |

A cluster effect on the outcome makes a main-terms outcome learner misspecified for the row-level
regression, which averages over the effect. The interval then rests on condition C4 through a
correct treatment model. When rule value varies with cluster size, equal fold weights can
amplify [ratio bias](cv-tmle.md#clusters-of-unequal-mass). For an
unweighted fit the bias vanishes at equal sizes. A weighted fold mean is a ratio of weighted sums
at any sizes. The learned-rule value is exempt from the refusal that bias triggers elsewhere,
because its target is defined by the $1/V$ average, and the stacked report is a different
data-adaptive target rather than a redirect.

The [compositions study](method-evidence/learned-rule-compositions.md) measures each setting at
n = 2,000. Coverage is 0.9427 under fold targeting, 0.9537 with
known weights at `misspecified_limit`, and 0.9465 at 200 equal clusters of 10. At 30 clusters the
t interval covers 0.9400 to 0.9528, on one law at one count, which sets no floor ([clusters](inference.md#clusters)). The study draws equal cluster sizes only, and no
cell has both weights and clusters. The key marks a learned-rule fit with unequal sizes
(`unequal_clusters`).

Weights declared estimated (`weights_estimated=True`) give the reading that the ordinary TMLE
gives them ("Estimated weights" in
[`data/weighting.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/data/weighting.py)). The target is the
value of the learned rules on the population that the supplied weights describe, and the
interval treats those weights as fixed numbers, so it leaves out the uncertainty of estimating
them. The point, the interval and the fold rules equal those of the same fit with the weights
declared known. No study measures such a fit. An interval for the whole population that credits the weight estimate needs
the model that produced the weights, which the package never sees from the weights alone.

A two-phase design supplies that model for the targets it admits, from the cohort, the phase-one
columns and the phase-two indicator
([two-phase and case-control samples](#two-phase-and-case-control-samples)). A learned rule is
not one of them, and that composition stays with
[X7](../roadmap.md#x7-two-phase-and-outcome-dependent-sampling).

#### The mean over splits

With `repeats=R` above 1, the fit draws $R$ independent splits and reports the mean of the $R$
split estimates. Each split $r$ learns its own fold rules, so it defines its own target
$\tilde\psi^{(r)}_{0n}$, and the reported target is
$\bar\psi_{0n} = R^{-1}\sum_r \tilde\psi^{(r)}_{0n}$. The median of the split estimates
estimates no defined parameter, so this target never takes the median rule that
[CV-TMLE](cv-tmle.md) applies to every other target.

| step | what the fit computes | source |
| --- | --- | --- |
| estimate | $\hat\psi = R^{-1} \sum_r \hat\psi_r$, where $\hat\psi_r$ is the estimate above on split $r$ | JCI, Theorem 6, for each split |
| influence curve | $\bar\phi_i = R^{-1} \sum_r \phi_{r,i}$, where $\phi_{r,i} = (n / (V n_{v_r(i)}))\, D_{r,i}$ is the stored curve of split $r$ | linearity over a fixed $R$, this package's step |
| variance | $n^{-2} \sum_i \bar\phi_i^2$, which is the curve's variance above at $R = 1$, plus the clipped mean of the splits' [covariances between the folds](#learned-rules) | the same step |

Under C3 every split is asymptotically linear with one limit curve, so the mean is too. The mean
and the median then differ by $o_P(n^{-1/2})$: the median is refused because it has no defined
target, not because its interval would under-cover. By Jensen's inequality the variance estimate
is at most the mean of the split variance estimates on every draw. Curves centred on different
partitions lose about $(2V - V/R - 1)/n$ of their degrees of freedom when they are averaged, and
the fit ignores that loss on rows. With clusters the loss is about $2V - V/R - 1$ cluster degrees
of freedom, and no correction is derived, so `repeats` above 1 with `id=` refuses
([X11](../roadmap.md#x11-learned-policy-follow-ups) part (i2)).

Known weights and `targeting_scheme="fold"` compose with `repeats`, because the argument needs
only that each split is asymptotically linear with its stored curve, and both paths store that
curve. `covariance()`, `contrast()` and `ratio()` read the mean curve $\bar\phi$ as they read the
curve of one split, since the mean is linear.

The [split-mean study](method-evidence/learned-rule-split-mean.md) measures five splits of ten
folds at n = 2,000, on unweighted rows with pooled targeting.
Coverage is 0.9500 at `non_exceptional` and 0.9440 at `misspecified_limit`, and the SE ratio is
1.0050 and 0.9753. Its band cannot separate the declared variance from the mean of the split
variances, so the exact formula rests on the unit tests below. No cell measures a weighted or fold-targeted fit at
`repeats` above 1. The study draws five splits,
and the argument covers any fixed $R$.

`tests/unit/test_learned_rule_split_mean.py` checks the point and the variance against single-split
fits at the same split seeds, unweighted, with known weights, with fold targeting, and at unequal
folds ($n = 403$, $V = 5$), where $n / (V n_v)$ differs from 1. It checks the covariance and a
contrast against the mean curve rebuilt from those fits. On its witness draw the mean and the
median of four split estimates differ by more than 0.002.

#### Rule learners

`LearnedRule(loss="blip", learner=...)` and `LearnedRule(loss="weighted_classification",
learner=...)` learn each fold's rule from a pseudo-outcome instead of reading it off the outcome
regression. Luedtke and van der Laan (2016, *International Journal of Biostatistics*) give the two
losses: Section 4.1 the blip losses with a known or an estimated mechanism, Section 4.3 the
weighted classification, and Appendix A the doubly robust versions. The pseudo-outcome below is
this package's choice of the doubly robust blip pseudo-outcome, written for one time point and
a binary treatment. Both losses compare two arms, so a treatment with more than two arms refuses
them ([more than two arms](#learned-rules)):

$$
\tilde D_i = \frac{2A_i - 1}{g(A_i \mid W_i)}\bigl(Y_i - \bar Q(A_i, W_i)\bigr)
  + \bar Q(1, W_i) - \bar Q(0, W_i),
$$

with $Y$ and $\bar Q$ on the fit's scaled $[0, 1]$ outcome and $g$ truncated at the fit's
resolved `g_bounds`. The bound is resolved at the full sample's effective size, the value that
`result.config` records, and reads no outcome or treatment. When $\bar Q$ is correct, or $g$ is correct and the truncation does not bind,
$E[\tilde D \mid W]$ is the blip $\bar Q_0(1, W) - \bar Q_0(0, W)$ on that scale, so its sign is
the sign of the optimal rule.

| step, inside the training rows $T_v$ of fold $v$ | what the fit computes |
| --- | --- |
| inner nuisances | $\bar Q$ and $g$ cross-fitted over 5 random inner folds of $T_v$, or one per cluster when $T_v$ holds fewer than 5 clusters (with a `UserWarning`), with the fit's own outcome and treatment learners. Under `id=` the inner folds move whole clusters, and under `weights=` every inner fit is weighted. The inner seed derives from the split seed and the fold, and the record keeps it. An inner training complement without an arm, or for a binary outcome without an outcome class, refuses with a `DataError` before any inner learner |
| pseudo-outcome | $\tilde D_i$ at every row of $T_v$, from the inner predictions of models that did not train on row $i$ |
| `loss="blip"` | the learner regresses $\tilde D$ on $W$, with the observation weights under `weights=`, and $d_{nv}(w) = \mathbb 1\{\hat b_v(w) > 0\}$. A `SuperLearner` rule learner scores its candidates on its own `n_folds`, not on the fit's `learner_folds` |
| `loss="weighted_classification"` | the classifier fits the label $\mathbb 1\{\tilde D > 0\}$ on $W$ with sample weights $\lvert\tilde D\rvert$, times the observation weights under `weights=`, and $d_{nv}(w) = \mathbb 1\{\hat P_v(\tilde D > 0 \mid w) > 1/2\}$ |

The fold rule then enters the construction above unchanged: the fluctuation, the estimate and the
form of the variance do not move. Theorem 6 of JCI holds for any rule that is a function of $T_v$ with a fixed
limit, so the inner cross-fit is a choice for the quality of the rule, not a condition of the
interval. What it excludes is the outer out-of-fold predictions. At a row of $T_v$ those come from
a model trained on rows that include fold $v$'s validation rows, so a rule built from them would
read the outcomes that then evaluate it. With saturated learners on a discrete $W$ the two losses
give the same rule, the sign of each cell's sum of $\tilde D$; an unweighted classifier would
learn each cell's majority sign instead.

C3 reads, for a rule learner, that the fold rules converge to the rule of the learner's limit fit
to the limit pseudo-outcome, and that the limit score sits at its threshold on a set of
probability zero. For the blip loss with $g$ correct and a truncation that does not bind, a
least-squares learner over a fixed class converges to the $L^2(P_0)$ projection of the true blip on
that class, whatever the outcome regression's limit. Under `weights=` it is the weighted
projection in the tilted law. So a blip learner can improve on the plug-in rule of a misspecified
outcome regression. At an exceptional law a consistent learner has no fixed limit, as for the
plug-in rule.

The EP rule learner subsection below states C3 on the EP curve. Each outer fold adds 5 inner
outcome fits, 5 inner treatment fits and one rule-learner fit, and each pair of outer folds repeats
those 11 fits for [the covariance between the folds](#learned-rules). With $V$ folds that is $2V + 11V(V+1)/2$ fits,
625 at ten folds, where the plug-in fit makes $2V + V(V-1)/2$, or 65.

`LearnedRule` refuses a learner that does not suit its loss when it is built. It refuses a learner
beside `loss="plug_in"` and a missing learner beside another loss. It also refuses a classifier
for the blip, a regressor for the classification, and a `SuperLearner` that clips the blip. A
classifier whose `fit` takes no `sample_weight` refuses too, because it would learn the majority
sign, and so does a `SuperLearner` with a library member whose `fit` takes none. A weighted blip
fit applies the same check to its regressor (row 10).

The key of a rule-learner fit carries the qualifier `rule_learner_blip`,
`rule_learner_weighted_classification` or `rule_learner_ep`. The
[rule-learner study](method-evidence/learned-rule-learners.md) measures an unweighted fit of the
blip and classification losses on rows with pooled targeting, `repeats=1` and no `id=`. The EP rule has its own study, in the subsection below. No
cell measures a fit with weights, clusters, fold targeting or `repeats` above 1.

The reading has a size. The interval is calibrated at n = 4,000, with SE ratios of 1.0080 for the
blip and 0.9886 for the classification and coverage of 0.9501 and 0.9456. At n = 2,000 the SE
ratios are 0.9644 and 0.9525 with coverage 0.9375 and 0.9380, and at n = 1,000 they are 0.9615 and
0.9557 with coverage 0.9410 and 0.9325, so the SE of that run is about 3.5% to 5% small. The run
read the curve's variance alone.

The deficit is the
[covariance between the folds](#learned-rules), which the reported variance now adds. It is a second-order
remainder of relative order about $1/n$ that is larger for a pseudo-outcome learner than for the
plug-in rule. The study measures a linear regression and a logistic regression on a quadratic
basis of two covariates at one law, so a more flexible learner rests on the theory alone. Its
fold-locality control resolves a rule learned on the validation rows, and the subtler reuse of the
outer nuisances rests on the unit witnesses W-g3 and W-g4. The value gain over the plug-in rule is
descriptive.

`tests/unit/test_learned_rule_learners.py` holds the witnesses. At `misspecified_limit` with the
main-terms outcome learner, the population projections put the plug-in rule and a blip rule on a
basis with $W_1^2$ apart on 0.147 of the population, and the blip rule's value is higher, 0.5602
against 0.5547. On a discrete law with saturated learners both losses give the sign of each
cell's sum, and the majority sign differs on the declared cell. Flipping fold $v$'s validation
outcomes leaves fold $v$'s rule unchanged, and the mutation that reads the outer predictions moves
it.

Changing one training outcome by $\Delta Y$ moves that row's pseudo-outcome by exactly
$(2A - 1)\Delta Y / g$. At a row where a declared bound $\ell$ binds the change is
$(2A - 1)\Delta Y / \ell$, and on a continuous outcome with `q_bounds=(a, b)` it is
$(2A - 1)\Delta Y / \{(b - a) g\}$. Under `weights=` a spy confirms that every inner outcome and
treatment fit receives its rows' weights. A fold whose positive-weight rows carry one label gives
that label's constant rule, and a score exactly at its threshold assigns control.

#### The EP rule learner

`LearnedRule(loss="ep", modifiers=Modifiers(...))` sets each fold's rule to the sign of the EP
curve of the effect given the declared modifiers $V$, a subset of the adjustment columns $W$ (van
der Laan, Carone and Luedtke, [arXiv:2402.01972v2](https://arxiv.org/html/2402.01972v2), a
preprint; [conditional effects](conditional-effects.md) states the curve). Inside $T_v$ the inner
nuisances are those of the rule learners above. The curve then reads them:

| step, inside $T_v$ | what the fit computes |
| --- | --- |
| debiasing | the pooled offset-logistic regression of $Y$ on $(2A - 1)\varphi_k(V)$ with offset $\operatorname{logit} \bar Q$, weighted by $w / g(A \mid W)$ with $g$ truncated at the fit's `g_bounds` and $\bar Q$ shrunk by the fit's `alpha` (EPL Algorithm 2, Method 1) |
| final stage | weighted least squares of the debiased contrast $\bar Q^*(1, W) - \bar Q^*(0, W)$ on $\varphi_k(V)$, or a declared regressor `learner=` on the modifier columns, fitted with the observation weights; predictions clipped to $[-(b - a), b - a]$ |
| size $k$ | a fixed size or a schedule `Sieve(basis, size=...)` read at $T_v$'s size. By default (`sieve=None`, `Sieve.default(modifiers)` with `size="cv"`), $k$ minimises the weighted one-step risk against $\tilde D$ over the 5 inner folds, with the nuisances refitted in 5 folds of each inner training fold (EPL Algorithm 4), and the curve is refitted at $k$ on all of $T_v$ |
| rule | $d_{nv}(w) = \mathbb 1\{\hat\theta_v(v) > 0\}$, which reads the modifiers only |

The size step is fold-local at both levels. The curve scored on inner fold $j$ comes from
nuisances fitted without fold $j$, and $\tilde D$ at fold $j$'s rows comes from the inner
cross-fit, whose models did not train on those rows. The outer construction does not move.

C3 reads on the EP limit $\theta_1$, and asks that $\theta_1(V) = 0$ only on a set of
probability zero. At a declared fixed size, least squares on the sieve converges to the
projection of the blip $\bar Q_0(1, W) - \bar Q_0(0, W)$ onto the span of that member. The EP
risk is doubly robust, so this holds when either the inner outcome fit or the inner treatment
fit is consistent. The default sieve chooses its size by cross-validation among 6 members, and
then $\theta_1$ is the projection onto the largest member's span: 6 cosines of each continuous
modifier and the indicators of each categorical one. That step is the package's own argument
over a finite family, not a theorem of the EP paper.

A schedule reads the closure of the family, under the EP paper's conditions, which the user
judges. A declared final learner carries no limit claim.

The value of the optimal rule (`OptimalRuleValue`, `ey_optimal_rule`) needs the modifiers to be
the whole adjustment set, and narrower modifiers refuse with `DIFFERENT_ESTIMAND` (R12). Even
then the limit rule is the sign of the class's projection, which equals $d_0$ only when the sign
of the blip is that of a function in the class (C3f). At RM30's `non_exceptional` law the
limit rule differs from $d_0$ on 0.98% of the population near the threshold, and its regret is
$2.4 \times 10^{-5}$, 0.005 SE at n = 16,000 (`tests/studies/_learned_rule_ep_law.py`).

`LearnedRule` refuses `modifiers=` or `sieve=` beside another loss, a missing `Modifiers`, a
classifier as the final learner and a `SuperLearner` that clips. At the fit, before any learner,
it refuses a modifier outside the adjustment set (R6), more than two arms (X11 (d2)), an
intermediate (X11 (j2)), a basis that reads an undeclared domain or level, a row outside a
declared domain, a sieve member that is collinear on the rows, a declared size above the
family's largest, and under `weights=` a final learner whose `fit` takes no `sample_weight`.

The key carries `rule_learner_ep`. The registered, gated
[EP rule-learner study](method-evidence/learned-rule-ep.md) measures the default sieve with
least squares, on unweighted rows with pooled targeting, `repeats=1` and no `id=`, at both RM30
laws. It also measures the value of the optimal rule with the treatment mechanism supplied
(`treatment_probabilities=`). Every fit of either target reads experimental
([the value of the optimal rule](#the-value-of-the-optimal-rule)).

The registered, gated [declared-curve study](method-evidence/learned-rule-ep-declared.md) measures a
fixed-size B-spline sieve and a shallow gradient-boosting final learner at both laws. With any other declared sieve, fixed size, schedule or final
learner the interval needs the fold rules to converge to a fixed rule
(C3), which the package cannot check for the user's learner. For the value of the optimal
rule no limit is claimed with a declared final learner, and the study's cell for it states no verdict. An EP
rule fit reports `rule_disagreement` for each split, as every learned rule does. No cell measures weights, clusters, fold targeting, `repeats`
above 1, known regimes or a continuous outcome.

The interval is calibrated at n = 16,000, with SE ratios of 0.9987 at `non_exceptional` and
1.0079 at `misspecified_limit` and coverage of 0.9506 and 0.9539 (7,200 draws each). The value
of the optimal rule with $g_0$ supplied reads 0.9852 and 0.9468 against $\Psi_{d_0}$. At
n = 2,000 the SE ratios are 0.9938 and 0.9827 with coverage 0.9505 and 0.9440. At n = 1,000 they
are 0.9872 and 0.9111 with coverage 0.9480 and 0.9180, so at the law whose outcome regression is
wrong the SE is about 9% small. The calibration size was moved from 4,000 to 16,000 before any
declared draw, after a pilot at 4,000 read an SE ratio of 0.970 at `non_exceptional`.

The SE of that run is the fixed-rule SE of the realized rules, and rule learning adds the
[covariance between the folds](#learned-rules), which the reported variance now includes. The pilots read it as
about 13% (SD 9%) of the error variance at n = 2,000 and 6.5% (SD 3%) at 4,000. In the
declared run each calibration draw also fits the fit whose rule is fixed at the EP limit rule,
on the same draws. Its error variance is within about 1% of the learned fit's at both laws and
about 2% for the optimal value, and its own SE ratios are 1.004, 1.011 and 0.996.

With the declared sieve and the declared learner the interval is calibrated at n = 16,000 too:
SE ratios 0.9965 and 0.9919 for the sieve and 0.9980 and 0.9956 for the learner at the two laws,
and 0.9967 for the optimal value with the sieve, with coverage 0.9469 to 0.9501 (12,000 draws
each). At n = 2,000 the SE ratios are 0.9289 and 0.9522 for the sieve and 1.0096 and 0.9544 for
the learner, so a declared curve at that size can give an interval up to about 7% narrow.

At the RM30 `exceptional` law the effect is zero everywhere, so C3 fails. Without the covariance between the folds the interval
under-covers: coverage 0.901 (99% interval 0.885 to 0.916) and SE ratio 0.833 at n = 2,000. With it the value covers 0.946
([study](method-evidence/learned-rule-fold-covariance.md)). No
check detects such a law, and the study makes no claim there. With the size chosen by
cross-validation, each outer fold fits 5 inner and 25 inner-inner nuisance pairs, and each pair of outer
folds fits as many again. With ten folds that is 55 curves in place of 10: a fit at n = 2,000 takes
about 22 CPU-seconds, against about 1 for the plug-in rule.

Only the optimal-value cell sees whether the EP rule is a good rule. The learned-value target
moves with the learned rule, so a rule learner that never treats still covers its own value
there, and the optimal cell is the study's one witness of rule quality. At `non_exceptional`
the main-terms outcome regression is correct, so the debiasing's $1/g$ weight multiplies a zero
residual and no study cell sees it. The unit witness W-c1 does, with an outcome regression that
is wrong in the blip.

`tests/unit/test_learned_rule_ep.py` holds the witnesses. On a finite population whose training
folds are whole copies of it, with $g$ known and an outcome regression that is wrong in the
blip, every fold curve equals the effect given $V$ to $10^{-10}$, while the plug-in rule of the
same regression has the wrong sign at $V = 0$. Skipping the debiasing, unit $1/g$ weights,
dropping the row weights, an unweighted final stage or dropping the $(2A - 1)$ factor each
breaks it. Flipping fold $v$'s validation outcomes leaves fold $v$'s curve unchanged bit for
bit, and a curve fitted from the outer nuisances at $T_v$ moves. Flipping the outcomes of inner
fold $j$ leaves the size step's curves on fold $j$ unchanged, and a size step that fits on all
of $T_v$ moves them. Under `weights=` a spy confirms that every inner, inner-inner and final
fit receives its rows' weights.

#### Baseline strata of a learned rule

With `strata=` the fit also reports the learned-rule value inside each baseline stratum. One
rule is learned per fold and read stratum by stratum. The strata are adjustment columns, so the
plug-in rule $d_{nv}$ already reads $S$. A rule learned separately inside each stratum would be a
different learner, and no request reaches one. Stratum $s$ reports the data-adaptive target

$$
\tilde\psi_{s,0n} = \frac1V \sum_{v=1}^V \Psi_{s,d_{nv}}(P_0),\qquad
\Psi_{s,d}(P) = E_P\bigl[\bar Q_P(d(W), W) \mid S = s\bigr],
$$

under the tilted law when weighted. The marginal estimate's interval targets
$\sum_s P_0(S = s)\,\tilde\psi_{s,0n} = V^{-1}\sum_v \Psi_{d_{nv}}(P_0)$, the target of the
unstratified fit at the same fold rules; the share term of its curve accounts for the estimated
shares. The fit applies the
[fold evaluation with baseline strata](cv-tmle.md#the-algorithm-as-implemented) of the arm and
regime means, with the fold's one-hot rule density as the regime.

| step | what the fit computes |
| --- | --- |
| stratum estimate | $\hat\psi_s = V^{-1}\sum_v \psi^*_{s,v}$, where $\psi^*_{s,v}$ is the weighted mean of $\bar Q^*_{nv}(d_i, W_i)$ over the rows of fold $v$ in stratum $s$ |
| fold curve | $I(S = s)\,D_{s,v} / P_{n,v}(S = s)$, the curve above restricted to the stratum and divided by the fold's own stratum share |
| fluctuation | one coefficient per stratum on the pooled validation rows, with row weights $w_i\,n P_n(S = s) / (V W_{v,s})$, so each reported stratum score is solved exactly |
| marginal estimate | $\sum_s P_n(S = s)\hat\psi_s$, with the delta-method curve of the share mixture. Its own score is not solved under the fold-local stratum weights |
| record | `LearnedRuleRecord` describes the marginal value. Its `fold_estimates` are the share mixtures $\sum_s P_n(S = s)\psi^*_{s,v}$ |

With `repeats` above 1 each stratum estimate and its curve are the mean over the splits. The
shares do not depend on the split, so the mean of the splits' mixtures is the mixture of the
reported stratum means, unlike the median of the other targets. The simultaneous band reads the
mean curves, as one split's band reads its curves. Known weights and the rule learners compose
too, because each changes only the rule or the fold weights that the construction reads.

Conditions C1 to C6 apply inside each stratum, with positivity inside each stratum and a fixed
number of strata. C3 reads that the fold curves of each stratum converge to the curve of one
fixed rule. A stratum with a zero effect on a share of its units is an exceptional law inside that
stratum, where the stratum interval can under-cover. Every validation fold must hold every
stratum and every arm inside it. A drawn split that does not raises `DataError` before any
learner, and its remedy names the stacked report or fewer strata, as for an arm fit.

| request with `strata=` | result |
| --- | --- |
| rows or a known weight (`weights=`), with the plug-in rule, `repeats=1` and pointwise intervals | admitted, measured by [the learned-rule strata study](method-evidence/learned-rule-strata.md) |
| a rule learner, `repeats` above 1, the simultaneous band | admitted, not measured |
| the stacked report, `cv_evaluation=False` | admitted, not measured. Stratum $s$ targets $\sum_v (W_{v,s}/W_s)\Psi_{s,d_{nv}}(P_0)$ ([the stacked report](#learned-rules)) |
| `id=` | refused before any learner under either report, [X28](../roadmap.md#x28-fold-evaluated-cv-tmle-with-baseline-strata): the clustered stratum variance and its $t$ reference are unchecked |
| `targeting_scheme="fold"` | refused before any learner, [X61](../roadmap.md#x61-fold-targeting-and-fold-evaluation) part (b), as for every stratified fit |
| the omitted-variable bound | runs, with its limits. A stratum value reads the combined representer restricted to its stratum, $1\{S = s\} g^\star / (g\, p_s)$, and the marginal value the unrestricted one. Its limits' curve adds the stratum share's term |
| `freeze_learned_rule`, the frozen-rule replay, `simulated_confounding`, the `refute` tests that hold the rules, `placebo` | admitted on one split, for the marginal and for each stratum. The placebo of a stratum reads against the stratum's outcome mean $E[Y \mid S = s]$, the value of every rule inside the stratum under the placebo law |

`tests/unit/test_learned_rule_strata.py` checks the construction on an exact discrete law whose
folds learn different rules. Each stored fold rule is the sign of its training cell means, each
stratum estimate is the fold average of the plug-ins at the fold rules, and each fold's stratum
curve is the Gateaux derivative of $\Psi_{s,d_{nv}}$ at the fold's law, unweighted and under a
covariate weight. Each reported stratum score is solved, and each fold's own score is not. The
covariate weight is constant inside each value of $W$, so the weighted rules equal the
unweighted ones here, and the weighted rule rests on the witnesses of known weights.

A mutation of the fit fails these checks: the full-sample rule in place of the fold rules. Three
perturbations of the reported curve show that the checks have power: the global stratum share
in place of the fold's (a nonzero curve mean), another fold's rule in the derivative, and a
curve without the stratum share. On the support law, a placebo that reads every stratum against
the marginal outcome mean fails.

The registered [learned-rule strata study](method-evidence/learned-rule-strata.md) calibrates the
interval of each stratum value and of the marginal value at n = 1,000 with five folds and three
strata whose smallest share is 0.2, on a bounded and a binary outcome, rows only and with a known
weight. Its laws give the blip a nonzero slope at the rule boundary, which lies in a stratum of
share 0.35 or 0.45 and never in the smallest. The five fold rules disagreed on about 8% (bounded)
and 14% (binary) of the boundary stratum's rows. With a weaker margin the fold rules disagree on
more rows and the interval under-covers in every stratum, as the unstratified learned-rule fit does
on the same draws. That is the finite-sample limit of
[F27](../roadmap.md#f27-learned-policy-value-outside-the-published-conditions), not of the
stratified construction.

#### The stacked report

`cv_evaluation=False`, the default of `TMLE` and of `CrossFitting()`, gives the stacked report
of the same fold rules. One pooled $\varepsilon$ fluctuates every validation row with the
observation weights alone, and the report is the pooled plug-in. Its target weights each fold by
its share of the weight mass:

$$
\tilde\psi^{s}_{0n} = \sum_{v=1}^V \frac{W_v}{W}\,\Psi_{d_{nv}}(P_0),\qquad
W_v = \sum_{i \in v} w_i,\quad W = \sum_v W_v,
$$

so $W_v/W = n_v/n$ without weights. At equal masses it is the fold-evaluated target
$\tilde\psi_{0n}$.

| step | what the fit computes | source |
| --- | --- | --- |
| fluctuation | one $\varepsilon$ on the pooled validation rows, with the observation weights | polle, Algorithm 4; JCI, Appendix B |
| estimate | $\hat\psi = \sum_v (W_v/W)\,\psi^*_{nv}$, the weighted mean of $\bar Q^*(d_i, W_i)$ over every row. Under one pooled $\varepsilon$ this plug-in equals the one-step estimate at $\bar Q^*$ | polle, Algorithm 4 |
| influence curve | $\phi_i = w_i\,(Z_i - \hat\psi)$ with $Z_i = H_i\,(Y_i - \bar Q^*(A_i, W_i)) + \bar Q^*(d_i, W_i)$, centred at the pooled estimate | polle, Algorithm 4 |
| variance | $\{n(n-1)\}^{-1}\sum_i (\phi_i - \bar\phi)^2$, the centred rule of the stacked regime report, plus $\max(0, C)$ with $\omega_v = W_v/W$ ([the covariance between the folds](#learned-rules)). The pooled score is solved, so $\bar\phi = 0$ to solver tolerance and this is $W^{-2}\sum_i w_i^2 (Z_i - \hat\psi)^2$ times $n/(n-1)$ on the mean-one weight scale. Under `id=` it is the cluster-robust variance of the cluster totals | polle, Algorithm 4, with the factor $n/(n-1)$ |

"polle" is Nordland and Holst (2026), whose Algorithm 4 weights the folds by $n_m/N$ and centres
the variance at the pooled estimate. Asymptotic linearity follows from JCI, Theorem 6, with the
weights $W_v/W$ in place of $1/V$. That substitution is this package's step, and the proof does
not use the weights. Conditions C1 to C6 are unchanged.

The stacked variance is not conservative at finite n. Write $\psi_v$ for fold $v$'s plug-in,
$s_v = n_v^{-1}\sum_{i \in v} H_i(Y_i - \bar Q^*_i)$, and $D_i = Z_i - \psi_{v(i)}$ for the
fold-evaluated curve. Then, unweighted,

$$
\sum_i (Z_i - \hat\psi)^2 = \sum_i D_i^2 + 2\sum_v n_v(\psi_v - \hat\psi)\,s_v
+ \sum_v n_v(\psi_v - \hat\psi)^2 .
$$

The pooled $\varepsilon$ solves only $\sum_v n_v s_v = 0$, so the cross term can be negative and
larger than the last term. Divided by $n$, both extra terms are $o_P(1)$ under C3. Under `targeting_scheme="fold"`
each fold's $\varepsilon_v$ sets $s_v = 0$, so the cross term vanishes, and the target stays
$\tilde\psi^{s}_{0n}$.

| composition | result |
| --- | --- |
| known weights (`weights=`) or `id=` at 200 clusters or more, with the plug-in rule, pooled targeting and `repeats=1` | admitted, measured by [the stacked study](method-evidence/learned-rule-stacked.md), as is such a fit on rows. Unequal cluster sizes are measured at the scope below |
| `targeting_scheme="fold"`, a rule learner, weights with `id=`, fewer than 200 clusters | admitted, not measured. Each changes only the rule, the fluctuation or the variance rule that the construction reads |
| `repeats` above 1 on rows | admitted, not measured. The fit reports the mean of the split estimates, and the variance is the centred rule applied to the mean of the split curves, each centred at its own pooled estimate |
| `repeats` above 1 with `id=` | refused, row 8 of the table below |
| `strata=` | admitted, not measured. Stratum $s$ targets $\sum_v (W_{v,s}/W_s)\,\Psi_{s,d_{nv}}(P_0)$, with $W_{v,s}$ the weight mass of fold $v$ in the stratum, and the shipped stratified fluctuation solves each stratum's pooled score under that weighting |
| `strata=` with `id=` | refused, row 7 of the table below, as under fold evaluation |
| the omitted-variable bound | runs, with its limits. Its combined representer averages the fold rules with the weights $W_v/W$, and the limits' curve carries the estimated fold weights |

The stacked report avoids the potential amplification of ratio bias by equal fold weights.
At 200 clusters in 5 folds, the [unequal-size study](method-evidence/clustered-unequal-cv-tmle.md)
measured bias of 0.13 empirical SDs for the fold-evaluated arm contrast and 0.02 for the
stacked contrast before `cv_evaluation=True` refused such clusters ([clusters of unequal mass](cv-tmle.md#clusters-of-unequal-mass)).

The registered [stacked study](method-evidence/learned-rule-stacked.md) calibrates the stacked
learned-rule interval at nominal n = 2,000 with ten folds and the RM30 logistic learners, in
three settings: equal folds on rows, the known weight $w = 1 + 1.5 \cdot 1\{W_1 > 0\}$, and 200
clusters of size 5 to 15 whose size rises with the cluster's outcome effect. Its cluster cell
passed the rule declared before the run, at about 200 clusters. A fit with 40 to 199 clusters was not measured. On the same clustered draws the fold-evaluated report sat 0.11 stacked
SDs below its target, inside the bias margin, and it keeps the `unequal_clusters` qualifier by
the $V/\sqrt{J}$ order of its bias. The realized cross term moved the stacked SE by under 0.1%,
which the study cannot resolve.

`tests/unit/test_learned_rule_stacked.py` holds the witnesses. On an exact discrete law whose
three unequal folds learn different rules, it rebuilds $Z_i$ from the oracle mechanism and
checks the identity above against the stored variance. There the cross term is $-0.44$ and the
last term $0.07$, and a variance without the cross term misses the stored value. Under fold targeting each $s_v$
is 0. On an unequal cluster plan, unweighted and weighted, the point is
$\sum_v (W_v/W)\psi^*_{nv}$, and the $1/V$ weighting fails by a declared amount. A fit of four
splits reports their mean, and each stratum estimate weights its folds by $W_{v,s}/W_s$ while
each stratum's pooled score is solved. `cleverly.datasets.learned_rule_truth` weights the
refitted fold rules by the fit's own `fold_weights`.

#### One rule fitted on all rows

`cross_fit=False` (`CrossFitting(enabled=False)` on the method) learns one rule $d_n$ on every
row: the plug-in rule of the outcome regression fitted on every row, or the rule of a rule
learner fitted on every row, whose inner cross-fit then runs over all rows. The target is the
value of that full-sample rule (JCI, Section 6):

$$
\Psi_{d_n}(P_0) = E_{P_0}\,\bar Q_0(d_n(W), W).
$$

It is neither the fold average $\tilde\psi_{0n}$ nor the value of the optimal rule. The estimator
is the shipped in-sample regime TMLE at $d = d_n$, with $d_n$ treated as known: it solves
$P_n D^*(d_n, \bar Q^*_n, g_n) = 0$ with $H_i = \mathbb 1\{A_i = d_n(W_i)\} / g_n(A_i \mid W_i)$,
reports the plug-in mean of $\bar Q^*_n(d_n(W_i), W_i)$, and stores the centred variance
$\{n(n-1)\}^{-1}\sum_i (\phi_i - \bar\phi)^2$ of the regime report. The score is solved, so
$\bar\phi = 0$ to solver tolerance, and this is $n/(n-1)$ times $n^{-2}\sum_i \phi_i^2$.

JCI, Theorem 5, licenses the interval. C1, C2 and C6 stay, and three conditions replace C3 to C5.
In sample, a continuous outcome without `q_bounds` is scaled by its observed range, as the shipped
in-sample TMLE does, so C1's declared `q_bounds` is needed only under cross-fitting.

| id | condition |
| --- | --- |
| C3a | $d_n$ converges to a fixed rule $d_1$, and $P_0\{D^*(d_n, \bar Q^*_n, g_n) - D^*(d_1, \bar Q_1, g_1)\}^2 \to 0$, with $(\bar Q_1, g_1)$ the limits of the targeted outcome fit and the treatment fit. Neither limit need be the truth, because C4a carries the remainder. JCI prints $O_P(1)$ in its Equation (12); the proof needs convergence to 0 |
| C4a | the remainder $R_1$ is the product remainder of the outcome and treatment fits, $o_P(n^{-1/2})$, the first branch of C4. It is 0 with known treatment probabilities (`treatment_probabilities=`), and with $g$ a maximum-likelihood fit in a correct model the interval is conservative (JCI, Corollary 2) |
| C5a | $D^*(d_n, \bar Q^*_n, g_n)$ lies in a $P_0$-Donsker class with probability tending to 1. It limits how adaptive the rule, the outcome regression and the fitted treatment model can be, and it replaces C5 |

The non-exceptional law is not assumed: $d_n$ need only converge to some $d_1$. At an exceptional
law the blip is 0 on a set of positive probability, and the rule of a consistent outcome learner
need not converge there, so C3a can fail. A misspecified outcome model whose limiting blip is
nonzero almost everywhere can restore it. No data check confirms C5a, so the support label
carries it.

Under the in-sample scheme only, the support key reads the family of each learner the fit uses
(`outcome_learner_family`, `treatment_learner_family`, which is `known` under
`treatment_probabilities=`, and `rule_learner_family` for a rule learner). Each reads `donsker`
when the learner's class is Donsker by `nuisance_class` (a parametric or penalized generalized
linear model on a fixed design, a fixed-basis `Pipeline` before one, a fixed library of them, or a
class that declares `cleverly_learner_family = "donsker"`), and it meets C5a. Every other learner
reads `adaptive` ([nuisance learners](nuisance-learners.md) lists the classes).

An EP sieve of fixed size is a fixed-dimension class and reads `donsker`. A size scheduled before
the fit is a non-random sieve that meets C5a when its dimension $k_n$ grows slowly enough (roughly
$\delta_n \sqrt{k_n \log n} \to 0$, with $\delta_n$ the fit's $L^2$ rate), and reads `donsker`
too. A size chosen by cross-validation is selected from the outcome and reads `adaptive`. An
adaptive in-sample fit reads experimental with a condition that names its adaptive learners, and
it warns (`InSampleLearnerWarning`) that the interval needs a Donsker class and that
cross-fitting removes that condition. Cross-fitted learned-rule keys hold no family.

The [in-sample study](method-evidence/learned-rule-in-sample.md) calibrates the plug-in rule with
a parametric outcome learner and a parametric treatment learner at n = 2,000, on a correctly
specified and a misspecified RM30 law. Its outcome model has 6 columns on 2,000 rows. A wider model, or
fewer rows, leans further ([width](inference.md#width-of-an-in-sample-outcome-model)), and
the learner's rate is the analyst's to judge.

The point leans optimistic, by +0.16 and +0.21 error SDs at that size, because the rule is chosen and scored on the same rows; theory makes
the lean vanish beside the SE once the rule settles (C3a), and it was measured at n = 2,000 only.
The study's weak-limit diagnostic shows C3a failing for a parametric learner: with a limit blip
of 0.037 and 0.049 the rule flipped in 19.4% of draws, and the targeted point leaned +1.07 SDs on
those draws. No check in the package detects such a fit. At this size
the calibration verdicts cannot tell $\Psi_{d_n}(P_0)$ from the fold average $\tilde\psi_{0n}$
(gap SD 0.008 and 0.015 error SDs), so the witnesses below establish the target.

| composition | result |
| --- | --- |
| known weights | admitted, not measured. The rule is the plug-in of the weighted outcome regression on every row, the rule of the weighted population, as in [fold targeting, weights and clusters](#learned-rules) |
| `id=` | admitted, not measured. The shipped in-sample variance of the cluster totals and its few-cluster $t$ reference ([F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals)) apply, a natural extension from iid rows |
| `strata=` | admitted, not measured. The one rule is read stratum by stratum, and each stratum estimate is the plug-in over the stratum's rows under the shipped stratified fluctuation |
| a rule learner, known treatment probabilities | admitted, not measured |
| `strata=` with `id=` | refused, row 7 of the table below |
| `n_bootstrap` above 0 | refused, row 9 of the table below. Its remedy keeps the in-sample fit, with `n_bootstrap=0` |
| `repeats` above 1, or `cross_fit=True` with one fold | the shared fold-policy refusal. Its in-sample offer reads "fit the value of the full-sample rule with cross_fit=False, a different target from the cross-fitted learned-rule value" |
| the omitted-variable bound | runs, with its limits. With one rule the combined representer is the known-regime representer $\mathbb 1\{a = d_n(w)\}/g$, and the limits need the same Donsker condition for the bound's curves of $\theta$, $\sigma^2$ and $\nu^2$, which the learner families that meet C5a also give. No `ovb_limit` row licenses them, so they read as descriptive |

Every remedy that offers an in-sample fit to a learned-rule caller names the change of target in
those words, never as a bare "fit in sample": the shared fold-policy sentences on the engine,
the post-draw and arm-minimum remedies, the outcome-scale remedy, and the learned-rule clause
that ends each method-layer sentence ([the refusals a caller can meet](cv-tmle.md#the-refusals-a-caller-can-meet)).

`tests/unit/test_learned_rule_in_sample.py` holds the witnesses. A stub outcome regression whose
blip has the sign of $W_1$ gives the point, the curve and the standard error of the known rule
$\mathbb 1\{W_1 > 0\}$ fitted in sample, at a fluctuation of $|\varepsilon| > 0.01$, and the
two omitted-variable bounds agree, limits included. Each row's rule is the sign of the blip of
the outcome regression refitted on every row, and the rule read off cross-fitted predictions
differs on at least 1% of the rows. A rule learner's rule is reproduced from the whole sample.

On a fixed draw of the study law, at least one fold rule of a 10-fold split disagrees with the
full-sample rule on at least 2% of the truth grid, and the fold-rule harness of the learned-rule
studies refuses the in-sample fit by its rule L4. With `treatment_probabilities=` the score is
solved at the supplied probabilities. $H$ rebuilt at an estimated $g$ leaves the score unsolved,
and a fit with an estimated $g$ moves the point by more than 0.01. A cross-fitted fit of the
[gated study](method-evidence/learned-rule-cvtmle.md) configuration keeps its key.
`cleverly.datasets.learned_rule_truth` refits the one rule on every row.

#### Contrasts with known regimes

`TMLE(learned_rule=LearnedRule(), interventions=[Static(1)])` fits the learned rule beside known
regimes. The typed spelling is `LearnedRuleContrast(against=(Static(1),))`, and
`OptimalRuleContrast(against=...)` is the same fit for the value of the optimal rule. Each
estimates the engine fit bit for bit, and reports the same names. Each known regime $K$ of `interventions=` is one more column of the fit's regime set,
after the learned rule, on the same folds, and one fluctuation targets every column. The fit
reports three kinds of parameter. `ey_learned_rule[...]` is the learned-rule value of the
fit's report, `ey_known_regime[K]` targets $\Psi_K(P_0)$, and `ate_learned_rule[... vs K]`
targets $\tilde\psi_{0n} - \Psi_K(P_0)$, one contrast per known regime. With `reference=` naming
the learned rule, each contrast is $\Psi_K(P_0) - \tilde\psi_{0n}$, with the same curve up to
sign.

| step | what the fit computes |
| --- | --- |
| regime set | the learned column $d_i$ at code 0, then each known regime's density at codes 1 to $K$; `fold_rules` and the margin stay on the learned column |
| fluctuation | the shipped regime fluctuation over every column: one $\varepsilon$ per column, on the pooled validation rows, so each column's fold-average score is solved |
| known value | the regime estimate of its column under the fit's report: fold-evaluated, stacked or in sample |
| contrast | the learned point minus the known point, with the curve $D_{L,i} - D_{K,i}$ on the same folds. Under fold evaluation the variance is $V^{-2}\sum_v n_v^{-2}\sum_{i \in v}(D_{L,i} - D_{K,i})^2$, and under the stacked or in-sample report it is the centred rule of the difference. A cross-fitted contrast adds [the covariance between the folds](#learned-rules), whose $T$ is the learned value's |
| repeats | every name reports the mean over splits, so a known regime reports the mean here and the median when it is fitted alone |

No source states a joint result for the learned-rule value and a known regime. The package's
step is that each estimator is asymptotically linear with a fixed curve: the learned rule by JCI,
Theorem 6 or Corollary 3, under C1 to C6, and the known regime by the regime TMLE. The stack is
then jointly normal with covariance $P_0[\phi\phi^\top]$, and the contrast's curve is $D_L - D_K$
on the same folds. Nordland and Holst (2026), Sections 5.1 and 6, merge influence curves the same
way in software. Under the first branch of C4 the contrast variance is consistent.

With $\bar Q$ misspecified, Corollary 3's $D_g$ is whatever term makes the $g$-remainder
asymptotically linear (eq. 14), not a projection. The projection is Corollary 2 (eq. 11): for a
maximum-likelihood $g$ in a correct model each true curve is $D_j - \Pi(D_j \mid T_g)$, so the
reported variance is conservative, and the paper extends this to the cross-validated TMLE only
by analogy. The projection is linear, so when both columns share the one fitted $g$ the
contrast's true curve is $(D_L - D_K) - \Pi(D_L - D_K \mid T_g)$, with variance at most
$\mathrm{Var}(D_L - D_K)$. That step for the contrast is the package's own derivation, not a
statement in the paper. With a known $g$ the variance is exact, and with a misspecified or
flexible $g$ neither result applies.

A static arm is the known regime `Static(a)`, and an arm estimand such as `ate` refuses with that
spelling as its remedy. `ey_regime` and `ate_regime` refuse with the names of this fit. Every
reported contrast reads the learned rule, so `reference=` naming a known regime refuses, and a
contrast of two known regimes is a regime fit of its own. A known regime with the learned rule's
name refuses, and so do `reference=` and the two contrast targets on a fit without
`interventions=`. The learned-rule value is always reported, because every contrast reads it and
the record describes it.

| composition | result |
| --- | --- |
| either report on rows, with pooled targeting, the plug-in rule and `repeats=1`, beside `Static` regimes and known `Rule`s | admitted, measured by the [contrast study](method-evidence/learned-rule-contrast.md) beside `Static(1)` and `Static(0)` at n = 2,000 with ten folds. |
| any other known regime beside the rule, such as a `Stochastic` regime, on rows under either report with the same settings | admitted, measured by the [comparators study](method-evidence/learned-rule-contrast-comparators.md). The key adds the qualifier `known_stochastic_regimes` (see "Stochastic regimes and the natural course beside a learned rule" under [Learned rules](#learned-rules)) |
| `NaturalCourse()` beside the rule, on rows under either report with the same settings | admitted, measured by the same study. The key adds the qualifier `natural_course` (see "Stochastic regimes and the natural course beside a learned rule" under [Learned rules](#learned-rules)) |
| the in-sample fit, fold targeting, known weights, `id=`, `strata=`, a rule learner, `repeats` above 1, supplied treatment probabilities | admitted, not measured |
| `simultaneous` unset (the default) or `True` | no band over a known value or a contrast, [X11](../roadmap.md#x11-learned-policy-follow-ups) (c2). The fit skips the band and `summary()` says why, as for a Student $t$ reference, and `simultaneous_bands()` called on those estimates raises `CapabilityError` (`inference_gap`). The stratified band of the learned-rule value alone still runs when only `ey_learned_rule` is requested |
| `policies=`, `incremental=` or `msm=` | refused, X11 (c2), row 2 of the table below |
| `repeats` above 1 with `id=`, and `strata=` with `id=` | refused, rows 8 and 7 |
| the omitted-variable bound | the bound of each value runs, the learned-rule value with its limits and each known value as a regime bound. The bound of a contrast runs, with its limits, and representer $(g^\star - K)/g$ |

`tests/unit/test_learned_rule_contrast.py` holds the witnesses. At unequal folds with a
misspecified outcome regression, the contrast's point, variance and curve equal the difference
rebuilt longhand from the targeted fit, under either report. A stub outcome regression whose blip
has the sign of $W_1$ makes every fold rule $\mathbb 1\{W_1 > 0\}$, and every value, contrast,
curve and value bound then equals the shipped regime fit of `Rule(1{W1 > 0})` and `Static(1)`
on the same folds, bit for bit, at a nonzero $\varepsilon$. With `repeats=4` every name is the
mean of four single-split fits. The joint standard error is more than 5 times
$|se_L - se_K|$ and below 0.7 times $\sqrt{se_L^2 + se_K^2}$, and misaligning the two curves by
one row raises it by more than half. Each column's fold-average score is solved, and the
fluctuation of the learned column alone leaves the known score above 0.01.

Inside each baseline stratum, and under known weights, the contrast's point and curve are the
differences, and its variance is the report's rule applied to that curve. With the constructor's
defaults the fit skips the band and says so in `summary()`, and `simultaneous_bands()` called on
a known value or a contrast refuses.

The [contrast study](method-evidence/learned-rule-contrast.md) calibrates all five parameters
of a fit beside `Static(1)` and `Static(0)` under both reports on RM30's correctly specified law:
SE ratios of 0.975 to 1.004 and coverage of 0.946 to 0.956 over 5,600 draws. On the law whose
outcome model cannot represent the treated arm, with the correct logistic $g$ fitted by maximum
likelihood, every parameter covers at or above 0.92 (0.942 to 0.951) at SE ratios of 0.991 to
1.004. There the omitted projection term is negligible (a predicted SE ratio of at most 1.0005),
so the study measures coverage under a misspecified treated arm and does not test the
conservative-variance route. The contrast's SE keeps the covariance: at correlation one the
contrasts cover 0.04 to 0.09, and as if independent their SE ratios are 1.34 to 1.48. Other fold
counts, `reference=` naming the rule, dynamic known rules and more than two known regimes share
the rows' key and rest on the witnesses above.

#### Stochastic regimes and the natural course beside a learned rule

A known `Stochastic` regime is one more column of the regime set, with density $g^\star$, so its
curve is the shipped regime curve
$D_K = g^\star(A \mid W)/g_n(A \mid W)\,(Y - \bar Q^*_K(A, W)) + \sum_a g^\star(a \mid W)\bar
Q^*_K(a, W) - \psi_K$. Every check that admits a known regime admits it, and the contrast is the
difference of curves as above. A known `Rule` reduces bit for bit to a one-hot column, which the
[contrast study](method-evidence/learned-rule-contrast.md) measures. A density that is not one-hot changes the clever covariate, the variance and the
covariance with the learned column, so the support key marks it with the qualifier
`known_stochastic_regimes` unless every regime is exactly a `Static` or a known `Rule`.

`NaturalCourse()` declares the mean of the observed outcome, $\mu_0 = E_0 Y$, as a comparator.
`LearnedRuleContrast(against=(NaturalCourse(),))` reports `ey_learned_rule[...]`,
`ey_natural_course[natural course]` and `ate_learned_rule[... vs natural course]`, which targets
$\tilde\psi_{0n} - \mu_0$. Under consistency that is $E[Y^{d}] - E[Y^{g_0}]$, the gain over
current practice. The engine spelling passes it in `interventions=` beside a `learned_rule=`.

The natural course stays outside the regime set, the joint fluctuation and the density array.
Its point is the fold mean $\sum_v (1/V)\bar Y_v$ under fold evaluation and $\bar Y$ under the
stacked report or in sample, with the curve $D_N = Y - \bar Y_{v(i)}$ or $Y - \bar Y$. The
contrast's curve is $D_L - D_N$ under the report's variance rule. Because the natural course
never enters the fluctuation, a fit beside `[Static(0), coin, NaturalCourse()]` reports the
learned and regime columns of the fit beside `[Static(0), coin]` bit for bit.

The variance results differ from the shared-$g$ case above. Write $P = \Pi(D_L \mid T_g)$.

| case | reported variance of the natural-course contrast |
| --- | --- |
| $\bar Q$ consistent | consistent, since $P = 0$ |
| $g$ known (`treatment_probabilities=`) | consistent, since no projection arises |
| $\bar Q$ misspecified, $g$ by maximum likelihood in a correct model | no conservativeness result. $\bar Y$ reads no $g$, so the true curve is $(D_L - P) - D_N$, and the reported $\mathrm{Var}(D_L - D_N)$ exceeds the true variance by $\mathrm{Var}(P) - 2\,\mathrm{Cov}(D_N, P)$, which can take either sign. On RM30's `misspecified_limit` law the predicted reported over true SE is about 0.998 (`tests/unit/test_learned_rule_contrast_comparators_design.py`) |
| flexible or misspecified $g$ | neither result, as for a known regime |

The contrasts against `Static`, `Rule` and `Stochastic` regimes keep the shared-$g$ argument
above.

| composition | result |
| --- | --- |
| `NaturalCourse()` as the only regime of a fit without `learned_rule=` | refused (`api_redirection`) to `NaturalCourseMean()`, which estimates $E[Y]$ |
| `NaturalCourse()` beside known regimes without a learned rule, in `RegimeMean`, `RegimeContrast` or a longitudinal regimen | refused (`implementation_gap`): a regime fit has no natural-course column. A known regime against the natural course is [X11](../roadmap.md#x11-learned-policy-follow-ups) part (c4), and `PopulationAttributableRisk(reference=a)` gives $E[Y] - E[Y^a]$ for a static arm |
| two natural courses (`DataError`), or two comparators with one name | refused as declaration errors |
| `intermediate=` beside a natural course | refused (`different_estimand`). The learned value holds the intermediate at a level and the natural course does not hold it |
| `ey_natural_course` without a declared natural course | refused as a declaration error |
| fold-evaluated `strata=` | refused with the stratified fold-evaluated refusal, [X28](../roadmap.md#x28-fold-evaluated-cv-tmle-with-baseline-strata) |
| the omitted-variable bound | `ey_natural_course` refuses, since it has no confounding to bound. Its contrast runs, with its limits, and representer $g^\star/g - 1$ |
| `simulated_confounding` | the contrast replays: the frozen rule (or, for the optimal rule, the relearned rule) beside the natural course, whose cell is the perturbed outcome mean. `ey_natural_course` refuses (`invalid_declaration`): it is $E[Y]$, which no simulated common cause moves |

`tests/unit/test_learned_rule_natural_course.py` and `tests/unit/test_learned_rule_contrast_study.py`
hold the witnesses. The natural course's point is the fold-weighted mean outcome exactly, under
both reports. The natural-course-only fit equals a stub-rule fit's value minus
$\sum_v (1/V)\bar Y_v$, built longhand.

The combined fit's learned and regime columns equal the fit
without the natural course bit for bit, and dropping $D_N$ from the curve fails the Gateaux
check in `tests/unit/test_influence_gateaux_learned_rule_contrast.py`. A one-hot `Stochastic`
equals the known `Rule` of the same plan bit for bit, and the offer
$0.5\,\mathbb 1\{W_1 > 0\}$ differs from its one-hot rounding. The
[comparators study](method-evidence/learned-rule-contrast-comparators.md) passed every
verdict at n = 2,000 beside `Static(0)`, two known stochastic regimes and the natural course.
The contrast against the stochastic `offer` regime reads an SE about 2% small (SE ratio 0.977, 99%
interval 0.959 to 0.996), inside the calibration band.

#### More than two arms

On a treatment with $K > 2$ arms the plug-in rule is
$d_{nv}(w) = \arg\max_a \bar Q_{nv}(a, w)$ over every arm, and a tie between two or more arms
assigns the lowest of their arm codes. That is the convention of Nordland and Holst (2026). At
$K = 2$ it is the rule $\mathbb 1\{\bar Q_{nv}(1, w) - \bar Q_{nv}(0, w) > 0\}$ above, and the
estimates, curves, stored fold rules and bound are the binary fit's bit for bit. The record's
`gap_quantiles` then holds the absolute blip, where the signed blip was stored before. The clever covariate stays
$H_i = \mathbb 1\{A_i = d_i\} / g_{n,v(i)}(A_i \mid W_i)$, with the multinomial mechanism of the
fit. The regime density of the learned column is one-hot over the $K$ arms, so the fluctuation,
the variance and both reports are the shipped ones.

Nordland and Holst (2026), Theorem 3.1 and the influence curve of Section 3.4 under a limiting
policy, cover a finite action set, with positivity at every arm. JCI, Theorem 6, reads the
treatment only through the class of the rule, so C1 to C6 carry over with C2 at every arm. C3 for
an argmax asks that the top two arms of the learner's limit $\bar Q_1$ tie only on a set of
probability zero, so that its best arm is unique almost surely. The sources are silent on multi-arm exceptional laws, so that form of C3 is the
package's own step. A limit can also lose an arm entirely, which C3 allows: the rule then never
assigns that arm.

| composition | result |
| --- | --- |
| the plug-in rule under the fold-evaluated report on rows, at three arms | admitted, experimental. The key's treatment reads `arms3` in place of `binary`. The [three-arm study](method-evidence/learned-rule-arms.md) registered row `T45` for it, and the row was withdrawn when the study's conservative coverage cell failed under the shipped logit interval |
| the plug-in rule under the stacked report or in sample, fold targeting, known weights, `id=`, `strata=`, `repeats` above 1 on rows, and known regimes beside the rule; and every fit over four or more arms | admitted, experimental. The key's treatment reads `arms3` or `arms4` and above, and no row declares these compositions |
| `LearnedRule(loss="blip")` or `loss="weighted_classification"` | refused, row 4 of the table below, [X11](../roadmap.md#x11-learned-policy-follow-ups) (d2). Both pseudo-outcomes compare two arms. The remedy is the plug-in rule `LearnedRule()`, or a fixed rule `TMLE(interventions=[Rule(..., rule_kind="known")])` |
| the omitted-variable bound | runs, with its limits, and the combined representer averages the fold rules' one-hot densities over every arm |
| `simulated_confounding` and the `refute` tests that hold the rules | run, with each row's realized arm held fixed. Over more than two arms `simulated_confounding` swaps one declared `arm_pair`, as for any multi-arm fit |

`tests/unit/test_learned_rule_arms.py` holds the witnesses. At two arms six configurations
(pooled and per-arm regression, the stacked report, the in-sample fit, the blip learner and a
contrast) reproduce the pinned estimates, stored fold rules and bound of the two-arm
implementation bit for bit, two levels coded as strings give the numeric fit, and every two-arm support
key and row is unchanged. A stub outcome regression whose argmax is a known function of $W_1$
makes every fold rule that function, and the fit then equals the shipped fit of
`Rule(..., rule_kind="known")` on three arms, alone and beside `Static(2)`, under either report,
at a nonzero $\varepsilon$. Exact ties between two and between three arms assign the lowest code
under the pooled and the per-arm regression, and the last-code mutation moves the tied rows or
breaks the stored diagonal. The record's arm shares are those of the rule on each fold, and they
match the population shares of the stub's argmax regions, which an arm-index shift fails.

The [three-arm study](method-evidence/learned-rule-arms.md) calibrates the fold-evaluated value
over three arms at n = 2,000 with ten folds, on one law whose learners' limits give every arm a
share of at least 0.175 and put the top two arms within 0.01 of each other on at most 1.8% of
the population. With a correct outcome model the SE ratio is 0.986 and the coverage 0.9419 over
3,200 draws. When arm 2's outcome regression omits its quadratic term, with the correct
multinomial $g$ fitted by maximum likelihood, the interval covers 0.9375 at an SE ratio of 0.996,
and the lower end of its 99% coverage interval, 0.9173, falls below the cell's floor of 0.92.
There the omitted projection term is negligible (a predicted SE ratio of 1.0004), so the study
measures coverage under a misspecified arm and does not test the conservative-variance route.

#### The value of the optimal rule

`OptimalRuleValue()` targets the value of the optimal rule, and the engine spelling is
`TMLE(learned_rule=LearnedRule(), estimands=["ey_optimal_rule"])`. The target is the fixed
parameter

$$
\Psi_{d_0}(P_0) = E_{P_0}\,\bar Q_0(d_0(W), W),\qquad d_0(w) = \arg\max_a \bar Q_0(a, w),
$$

with a tie assigned to the lowest arm code. The estimator is the shipped TMLE of the learned-rule
value with the same setting, under either report or in sample, so on the same data, settings and
seeds the point, the variance and the curve are those of `ey_learned_rule`. On two arms a
cross-fitted fit also [allows for the regret](#learned-rules) of its fold rules in the interval. The
fit reports the value as `ey_optimal_rule[...]`. Beside known regimes it also reports their values and its contrasts with
them, as [the compositions below](#learned-rules) describe. The default report and
`estimands="all"` keep the learned-rule value.

JCI, Section 7.2, last paragraph, gives the licence. With $d_1 = d_0$, a non-exceptional law
(their condition (5)), $g$ known and $(1/V)\sum_v R_2(\bar Q_{nv}, \bar Q_0) = o_P(n^{-1/2})$, the
CV-TMLE is consistent and asymptotically normal for $\Psi_{d_0}(P_0)$, and efficient if
$\bar Q_{d_0} = \bar Q_{0,d_0}$. Lemma 1 bounds each fold's $R_2$, the regret
$\Psi_{d_0}(P_0) - \Psi_{d_{nv}}(P_0) \ge 0$, under the margin condition
$P_0(0 < |b_0(W)| \le t) \le C t^{\alpha}$ (moment condition (6)), with the rates of their Table 1
for the outcome regression or the rule learner. Nothing is guaranteed at an exceptional law, where
$\Psi_{d_0}$ is not pathwise differentiable.

| id | condition added to C1 to C6 |
| --- | --- |
| C3f | the fold rules converge to the optimal rule itself, $d_1 = d_0$. A learner whose limit rule differs from $d_0$ estimates $\Psi_{d_1} \le \Psi_{d_0}$, and the interval need not cover $\Psi_{d_0}$ |
| C7 | a non-exceptional law: the blip is 0 with probability zero. Over more than two arms the top two arms of $\bar Q_0$ tie with probability zero, the package's own step |
| C8 | the fold-average regret is $o_P(n^{-1/2})$, by Lemma 1 under the margin condition and the Table 1 rates. Over more than two arms the margin is read on the gap between the top two arms, $P_0(0 < \bar Q_0(d_0(W), W) - \max_{a \ne d_0(W)} \bar Q_0(a, W) \le t) \le C t^{\alpha}$, the package's own step, since Lemma 1 is a two-arm result. Under `id=` the condition is read with clusters as units, the package's step. For the plug-in rule these conditions read only the outcome regression. For a pseudo-outcome rule learner the blip estimate is built with $g_n$ (or the known $g$), so its rate, and with it C8, also depends on $g_n$ |

The source states the result with $g$ known. The package admits an estimated $g$ on the
decomposition

$$
\hat\psi - \Psi_{d_0}(P_0) = (\hat\psi - \tilde\psi_{0n}) + (\tilde\psi_{0n} - \Psi_{d_0}(P_0)).
$$

The first term is the learned-rule claim, which covers an estimated $g$ under C4 or Corollary 3.
The second is the regret, which C8 makes $o_P(n^{-1/2})$. For the plug-in rule it reads only the
outcome regression. For a pseudo-outcome rule learner the blip estimate is built with $g_n$, so
the regret's rate also depends on $g_n$, and C8 then needs that learner's rate under the estimated
$g$. That step is the package's.

**The allowance for regret.** The regret is a bias toward lower values, and no influence curve
holds it. The estimate reads the effects that every fold's model gives every row. With $b_v(W_i)$
the effect from fold $v$, $\bar b_i$ the mean over the folds and
$s_i^2 = \sum_v (b_v(W_i) - \bar b_i)^2$,

$$
\hat R = P_n\,|\bar b|\,\Phi(-|\bar b| / s), \qquad U = P_n\,2\Phi(-|\bar b| / s),
$$

with $P_n$ the weighted mean that the estimate itself uses: over a fold's rows and then over the
folds, over a stratum, or over the stacked rows. The interval adds $\hat R$ to its upper end for
$\Psi_{d_0}$ and for a contrast that adds it, and to its lower end for a contrast that subtracts it.
The ends move on the reported scale and stay in the parameter's range. The point, the standard
error and the curve do not read $\hat R$. `estimate.regret` holds what each end gains and $U$, the
share of rows on which a fold's rule could go either way
(`cleverly.inference.RegretAllowance`).

- *Why the sum is not divided by $V$.* The grouped jackknife variance of the full-sample effect is
  $(V-1)/V$ times the sum, and a rule learned on $(V-1)/V$ of the rows has $V/(V-1)$ times that
  variance. The two factors cancel, for folds of about equal size and an estimate that is close to
  an average over rows. The step is the package's.
- *Validity.* $\hat R \ge 0$, so the interval contains the one without it, within the parameter's
  range, on every sample. Wherever the interval without it has asymptotic coverage of at least
  $1-\alpha$, so has this one, for any learner. This says nothing where the other fails, as at
  effects of about one standard error.
- *Accuracy.* Where the density of the true effect is about flat over several $s$ around 0, and the
  fitted effects are close to normal around the true one with that spread, the mean of $\hat R$ is
  close to the mean regret (`tests/unit/test_optimal_rule_regret.py`, 1,600 simulated fits). It is
  not right row by row. With $s$ held fixed, a row whose true effect is 0 has no regret and
  $\hat R$ has mean $.117 s$ there, and a row whose effect is $s$ has regret $.159 s$ and
  $\hat R$ has mean $.103 s$. So $\hat R$ runs about a third low when most effects are near one
  $s$, and high when they are near 0.
- *Learners that select, and few folds.* A learner that selects variables gives folds that agree
  with one another, so its $\hat R$ can be far too low. In the same file, a learner that keeps a
  constant effect only when BIC prefers it gives about 2% of the mean regret at an effect of .05
  outcome standard deviations and 1,000 rows, 5% at .1 and 20% at .2.
  With 2 or 3 folds the spread is read from too few fits to be reliable, and it can run high or low.
- *A rule that never uses the treatment.* Where every fold gives an effect of exactly 0, the row adds
  nothing to $\hat R$ and counts in $U$ as unsettled. A contrast with the comparator that every
  fold rule copies then reads 0 with the interval $[0, 0]$, and the summary's note says that this
  shows nothing about how much a better rule could gain.
- *Fits without it.* A regret estimate needs effects from several folds on two arms. An in-sample
  fit, a fit on more than two arms, `loss="weighted_classification"` (whose score is no effect)
  and a frozen-rule replay have none, `estimate.regret` is `None`, and the full summary says why.
- *Its test.* The p-value is the largest one without the allowance over the nulls from the tested
  null minus the upper allowance to the null plus the lower one, so it is 1 when that range holds
  the estimate. It inverts the interval wherever the interval without the allowance grows with its
  level. The [skew-widened interval](inference.md#small-sample-scale) grows with the level.
  A difference that still uses MOVER can shrink instead.
  With an allowance above 0, a null outside the parameter's range has p-value 0.
- *Functions of estimates.* A contrast, a ratio or a transform takes the allowance by its gradient
  on the reported scale, and a negative slope swaps the ends. This is a first-order step. Odds bend
  upward, so an odds ratio with the optimal value on top gains less than the full move of that value
  would give: .50 for .63 at a value of .90, a comparator of .80 and an allowance of .02. Strata, folds
  and splits average it with the weights of the estimate. A simultaneous band and the
  [omitted-variable limits](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)
  add it once at the finished end.
- *A shared regret.* Two inputs that share one regret both add it, even where it would cancel: the
  difference of two contrasts with the optimal value gains the allowance at both ends. Write such a
  comparison from the values themselves in one `result.contrast()` call, where the optimal value
  drops out.

**The label.** Every fit of the optimal value reads experimental, its contrasts, compositions and the
in-sample fit included. Where the effects are small, the interval can
miss more often than its level allows, because $\hat R$ is itself an estimate. It can run low on average,
and where it does not, it can still be too small in the samples whose regret is large. The
[study of the allowance](method-evidence/learned-rule-optimal-regret.md) measures 0.939 to 0.956 for
the value and 0.911 to 0.976 for its contrasts, at four small effects with a correct model. A
learner that selects variables, or that gives every row the
same effect, gives folds that agree, and then both $\hat R$ and the [covariance between the
folds](#the-covariance-between-the-folds) can be too small. A model that BIC picks covers 0.324 for the
value in that study. No number of the fit tells a
user that they are in this case. A label that read $U$, $\hat R$ or the size of the effects would be
read from the sample whose interval it judges, and would pick samples whose interval misses.

**Measured coverage.** The same study gates the interval where the effects are clear and a model with
fixed terms fits the law. It covers 0.957 to 0.971 with 2 to 40 covariates, 5 or 10 folds and 500 to
10,000 rows, and as little as 0.840 without the allowance. The two studies in the table below measured
the interval without the allowance.

With `repeats` above 1 the fit reports the mean of $R$ estimators of this one fixed parameter.
Luedtke and van der Laan (2016), *Annals of Statistics*, Section 5.1, warn that averaging
estimators over swapped sample splits fails under nonregularity. That warning concerns
$\Psi_{d_0}$ at an exceptional law, where C7 fails and this target makes no claim. Their online
estimator, which is valid there, is a different estimator, and
[X11](../roadmap.md#x11-learned-policy-follow-ups) part (f2b) holds it.

| composition | result |
| --- | --- |
| the fold-evaluated report on rows with known $g$ (`treatment_probabilities=`), the plug-in rule, two arms, `repeats=1` and pooled targeting | admitted. The [optimal-value study](method-evidence/learned-rule-optimal-value.md) measured it without the allowance, and the [study of the allowance](method-evidence/learned-rule-optimal-regret.md) with it. The key's family reads `P12` in place of `P11`, with the qualifier `known_mechanism`. The first measures one law with a correct parametric outcome model at n = 2,000 |
| the stacked report, fold targeting, `id=`, `repeats` above 1 on rows, a rule learner other than `loss="ep"`, an estimated $g$, more than two arms | admitted. No study measured these. More than two arms have no allowance for regret |
| `loss="ep"` with known $g$ | admitted. The [EP study](method-evidence/learned-rule-ep.md) measured it without the allowance, and the [study of the allowance](method-evidence/learned-rule-optimal-regret.md) reports it with 2 covariates |
| `weights=`, fixed, with known $g$ supplied as the weighted population's $g_w$ | admitted, and measured by the [optimal-compositions study](method-evidence/learned-rule-optimal-compositions.md). The target is the optimal value of the weighted population, $\Psi^w_{d_0^w}(P_w)$ below. The key cannot tell $g_w$ from the design $g_0$, the Fix-16 case below |
| `weights=`, estimated, or with an estimated $g$ | admitted, not measured |
| `strata=` | admitted, and measured with known $g$ under the fold-evaluated report. Each stratum targets its own optimal value, and the marginal estimate $\Psi_{d_0}$ |
| known regimes beside it (`interventions=`, `reference=`, or `OptimalRuleContrast(against=...)`) | admitted, and measured with known $g$ under the fold-evaluated report beside `Static` regimes. The fit reports `ey_known_regime[...]` and the contrasts `ate_optimal_rule[...]`, $\Psi_{d_0} - \Psi_{d_k}$. A `Stochastic` regime or `NaturalCourse()` beside it was not measured |
| `cross_fit=False` | admitted, and measured with known $g$ and a parametric outcome learner. It has no allowance for regret. The in-sample TMLE of the full-sample rule's value, under C5a |
| `intermediate=` with the plug-in rule, and `OptimalRuleValue(intermediate=z)` | admitted, and measured with known $g$ under the fold-evaluated report. Each level targets $\Psi^z_{d_0^z}$ |
| `ey_learned_rule` or `ate_learned_rule` beside it, or `ate_optimal_rule` without it | refused as a declaration, row 2: the names would read one estimate as two targets |
| strata with `id=`, a rule learner with `intermediate=`, and every other row of the table below | refused as for the learned-rule value with the same setting, with the same text |
| the omitted-variable bound | an asymmetric bound in every setting of the learned-rule bound and beside known regimes, with the strengths read uniformly over every regime; for the contrast with the natural course, over every deterministic rule and the fold rules' average regime only. One side is the learned-rule bound, and the side the rule's value pushes (the lower side of comparator minus rule) reads the largest second moment over regimes at each row, $\nu^2_{\sup} = E[\max_a 1/g(a \mid W)]$ for the plain value ([the bound of the value of the optimal rule](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)). Its limits run: the learned-rule side reads the learned-rule limits, and the other side the exact known $\nu^2_{\sup}$ or, with an estimated mechanism, a doubly robust majorant of it. `benchmark()` runs with an estimated mechanism, with gains uniform over every regime of the remaining covariates and `rho = 1`, and keeps the known-treatment refusal with a known one ([benchmarks of learned-rule values](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)) |
| `simulated_confounding` | each cell relearns the rule on the fit's folds and repeat seeds, so it reads the optimal value of its perturbed law ([the simulated common-cause surface](validation-methods.md#simulated-common-cause-stress-surface)). Beside known regimes or a natural course the comparators stay at their stored densities; with strata the rule is relearned once per fold for every stratum; at a level of the intermediate the level's rules are relearned. The E-value and the missingness tilt keep their F27 rows. The `refute` tests run as on the learned-rule value |

Every composition decomposes the error as above, under the setting's law:

$$
\hat\psi - \Psi_{\rm opt} = (\hat\psi - \tilde\psi_{0n}) + (\tilde\psi_{0n} - \Psi_{\rm opt}).
$$

The first term is the learned-rule claim with that setting: Theorem 6 or Corollary 3 cross-fitted,
and Theorem 5 in sample, applied under the tilt $P_w$, within the stratum or at the level $z$. The
second is minus the regret, at most 0, which Lemma 1 makes $o_P(n^{-1/2})$ for any rule estimate
under its margin and rate conditions. No composition fits a regression on an estimated index, so the
remainder is the learned-rule double-robust product plus the regret. The compositions differ in
their target and in where C3f, C7 and C8 are read.

- Weights. Under `weights=` the fit targets the tilt $dP_w = w\,dP/E[w]$, whose outcome regression
  is $\bar Q_w(a, W) = E[wY \mid a, W]/E[w \mid a, W]$. The rule is learned by weighted loss, so
  its limit is $d_0^w = \arg\max_a \bar Q_w(a, \cdot)$, and the target is
  $\Psi^w_{d_0^w}(P_w) = E_{P_w}\bar Q_w(d_0^w(W), W)$, with C3f, C7 and C8 read under $P_w$. A
  weight in $W$ or $A$ alone leaves the rule at $d_0$, and so does a weight in $(W, Y)$ with a binary
  outcome, which keeps the blip's sign, though the value still differs from $\Psi_{d_0}(P_0)$: by
  0.0537 on the `non_exceptional` law with the weight $1 + 1.5\cdot 1\{W_1 > 0\}$. A weight joint in $A$ and
  $Y$ moves the rule: under $1 + AY$ the weighted optimum treats a further 0.347 of the population,
  and its value under $P_w$ exceeds that of $d_0$ by 0.028. Estimated weights take the conditional
  reading of every estimated-weight fit: the target is the optimal value on the tilt the supplied
  weights define, and the interval treats them as fixed.
- Weights with known treatment probabilities. The treatment mechanism of $P_w$ is
  $g_w(a \mid W) = g_0(a \mid W)\,E[w \mid a, W]/E[w \mid W]$, which equals $g_0$ only for a
  weight in $W$ alone. The fit reads `treatment_probabilities=` beside `weights=` as $g_w$. With
  the design probabilities $g_0$ and a weight in $A$ or $Y$, such as $1 + AY$, the limit misses
  $\Psi^w_{d_0^w}$ whenever $\bar Q$ is misspecified, and the fit does not detect it. With such a
  weight, estimate $g$. With estimated $g$ at $n = 40{,}000$, the fit under $1 + AY$ lands within
  3 standard errors of $\Psi^w_{d_0^w}$ (`test_learned_rule_optimal_compositions.py`).
- Strata. With $S = s(W)$, the optimal rule restricted to a stratum is the stratum's optimal rule,
  so one learned rule per fold serves every stratum, as the
  [fold-evaluated stratum construction](cv-tmle.md) does for the learned rule. Each stratum targets
  $E_0[\bar Q_0(d_0(W), W) \mid S = s]$, its regret is at most the marginal regret over
  $P_0(S = s)$, and its margin is read within the stratum. The marginal estimate is the share
  mixture of the stratum values, whose target is $\Psi_{d_0}$. The fit refuses strata with `id=`
  (X28), as the learned-rule value does.
- Known regimes. Beside `interventions=` the fit reports each known regime's value
  `ey_known_regime[...]`, a fixed-rule value, and the contrast `ate_optimal_rule[...]`, whose target
  is $\Psi_{d_0} - \Psi_{d_k}$, or $\Psi_{d_k} - \Psi_{d_0}$ when `reference=` names the learned
  rule. Its estimator is the learned-rule contrast `ate_learned_rule`, and its error is the
  learned-rule contrast's minus the regret, since the known regime's value carries none. Naming
  `ey_optimal_rule` alone reports the value and every contrast, and an explicit list beside it
  reports the names it holds. The default band is skipped, `simultaneous_bands()` refuses these
  names (X11 (c2)) as it refuses the learned-rule contrasts, and the composition runs on the
  engine only.
- In sample. Under `cross_fit=False` the estimator is the in-sample TMLE of the full-sample rule
  $d_n$ (JCI, Theorem 5), whose interval needs C5a. Lemma 1 bounds the regret of $d_n$ as it bounds a
  fold rule's. The in-sample fit's optimistic lean and the regret act in opposite directions. An
  adaptive learner keeps the in-sample warning.
- An intermediate. With $Z$ held at $z$ the fold rules are the plug-in rules at $(a, z)$, whose
  limit is $d_0^z(w) = \arg\max_a \bar Q_0(a, z, w)$, and the target is
  $\Psi^z_{d_0^z} = E_0\bar Q_0(d_0^z(W), z, W)$, under the intermediate's assumptions and
  positivity at $z$. C3f, C7 and C8 are read on the level's blip $\bar Q_0(1, z, W) - \bar Q_0(0, z,
  W)$. The target is not the value of the total-effect rule
  $\arg\max_a \sum_{z'} q_0(z' \mid a, w)\bar Q_0(a, z', w)$: on the intermediate law of the
  [intermediate study](method-evidence/learned-rule-intermediate.md) the two values at a level
  differ by 0.0068 and 0.0043.

Their point and standard error are the learned-rule fit's with the same setting, and their interval
adds the allowance for regret. The
[optimal-compositions study](method-evidence/learned-rule-optimal-compositions.md) measured each
composition with known $g$ under the fold-evaluated report, the in-sample one with a parametric
outcome learner, before the interval had the allowance.

The record's target reads `"value of the optimal rule, a fixed parameter"`, and its summary line
states C3f, C7 and C8 in words, with C7 read as a tie of the best arm with another when there are
more than two arms. A frozen-rule replay of such a fit, which `refute` builds for its subset and
bootstrap tests, keeps the name `ey_optimal_rule[...]` so that the estimates match, but its rules
learn nothing. Its target reads `"replay of the frozen fold rules of a fit of the value of the
optimal rule"`, and its summary line drops the three conditions. Its `rule_disagreement` gives, for each split, the share of rows
at which the fold rules do not all assign the same arm. Rules near one limit keep it small. On the
fixed draws of the witness at n = 4,000 it is 0.052 at the `non_exceptional` law and 0.284 at the
`exceptional` law. The share is descriptive, and no threshold detects an exceptional law.

`tests/unit/test_learned_rule_optimal.py` holds the witnesses. Under eight compositions (both
reports, `repeats=3`, fold targeting, a blip learner, clusters, known $g$ and three arms) the point,
variance, curve and record equal the learned-rule fit's bit for bit, at a nonzero $\varepsilon$, the
interval differs by the allowance for regret and nothing else, and
`tests/unit/test_learned_rule_optimal_compositions.py` shows the same under weights, strata, known
regimes, the in-sample fit and each level of an intermediate, engine and method layer. Its
quadrature pins the weighted, stratum and level gaps above, and at oracle nuisances each fold's
curve of `ate_optimal_rule` is the Gateaux derivative of the optimal value minus the known
regime's, which the optimal value alone fails. At
oracle nuisances on the discrete law of `tests/discrete_law.py`, every fold learns $d_0$ and each
fold's curve is the Gateaux derivative of $\Psi_{d_0}$, which the value of the worst arm fails. At
a law with a zero blip in one cell, the two one-sided slopes of $\Psi_{d_0}$ differ, which is the
nonregularity that C7 excludes.

On a wrong-limit law with the blip $3(W_1^2 - 0.5)$, the population limit of the declared
main-terms learner treats nobody, and $\Psi_{d_0} - \Psi_{d_1}$ by quadrature is 0.045, more than
3 influence-curve standard errors at n = 2,500. The same quadrature gives no gap at the
`non_exceptional` law, and the amplitude 1 would need about 16,400 rows. Under known $g$ the score
is solved at the supplied probabilities, and an estimated $g$ moves the point by more than 0.01.

The gated [optimal-value study](method-evidence/learned-rule-optimal-value.md) measures the
fold-evaluated fit with known $g$ at the `non_exceptional` law, where the correct logistic outcome
model meets C3f, C7 and C8, at n = 2,000. Against $\Psi_{d_0}$ the calibration cell reads an SE
ratio of 0.997 and coverage of 0.949 over 13,200 draws. The interval covers $\Psi_{d_0}$ only up
to the regret, which is $O_P(1/n)$ here: its mean is 0.00138, about 0.09 estimate SDs, so the
primary bias interval excludes zero, and against $\tilde\psi_{0n}$ the same cell reads a
standardized bias of +0.004 and coverage of 0.952. At n = 2,500 the wrong-limit law's interval
covers $\Psi_{d_0}$ at 0.09 and its own $\tilde\psi_{0n}$ at 0.958. With an estimated $g$, and at
a law whose blip is zero on 60% of the population (coverage 0.912), the study reports readings
and makes no claim.

The gated [optimal-compositions study](method-evidence/learned-rule-optimal-compositions.md)
measures the five compositions above with known $g$ at n = 2,000: the weight $1 + AY$ with $g_w$
supplied, strata of $W_2$, the contrasts against `Static(1)` and `Static(0)`, the in-sample fit
with the correct parametric outcome model, and an intermediate at each level. Every calibration
positive passes over 10,000 draws, with SE ratios of 0.972 to 1.002 and coverage of 0.937 to
0.950 against the fixed targets. Read against $\Psi_{d_0}(P_0)$ and against
$\Psi^w_{d_0}(P_w)$, the weighted interval covers at 0.000 and 0.503, so it targets the weighted
population's optimum and not the value of a rule learned without the weights. The in-sample
label leans +0.096 SDs against $\Psi_{d_0}$ and +0.179 against the value of its own rule.

#### An intermediate held at each level

`TMLE(learned_rule=LearnedRule()).fit(..., intermediate="Z")` learns a rule for the treatment
with a binary intermediate $Z$ held at each of its levels. As every controlled-direct-effect fit
does, it returns one result per level $z$, a `TMLEResultSet` keyed by the level, and the two
levels share every nuisance fit. Each level learns its own fold rules from the outcome regression
at $(a, z)$, and its target is

$$
\tilde\psi^z_{0n} = \frac1V \sum_{v=1}^V E_{P_0}\,\bar Q_0(d^z_{nv}(W), z, W),\qquad
d^z_{nv}(w) = \arg\max_a \bar Q_{nv}(a, z, w),
$$

with $\bar Q_0(a, z, w) = E_0(Y \mid A = a, Z = z, W = w)$, under the identification of
[controlled direct effects](#missing-outcomes-and-controlled-direct-effects). The rule
$d^z_{nv}$ is the best treatment given $Z = z$, not the best pair of treatment and intermediate.
A tie assigns the lowest arm code. No source names this per-level target, so the contract states
it.

The fit changes one step of the table above. The clever covariate is
$H_i = \mathbb 1\{A_i = d^z_i\}\,\mathbb 1\{Z_i = z\} / (g_{n,v(i)}(A_i \mid W_i)\,
q_{n,v(i)}(z \mid A_i, W_i))$, with $q$ truncated below at `nuisance_bound`, which is the shipped
controlled-direct-effect covariate at the regime $d^z$. The fluctuation, the influence curve, the
variance and both reports are the shipped ones, read at the level. JCI, Section 2, lets the rule
class hold a constant component, and Theorems 5 and 6 hold for any rule estimator into that class
with a fixed limit, so the pair of the learned rule at $A$ and the static $Z = z$ takes the same
curve with the factor $\mathbb 1\{Z = z\}/q$. Luedtke and van der Laan (2016), *International Journal of Biostatistics*, Section 4, learn
the first rule of a pair under a fixed, possibly suboptimal, later rule, which is the reading of
$d^z$ here.

C1 and C3 to C5 hold at each level. C2 adds positivity of the intermediate:
$q_0(z \mid a, W)$ is bounded away from 0 at every arm $a$. C3 asks for a limiting rule at each
level separately, and C6 admits the intermediate on complete data. Missing outcomes keep row 5 of
the table below.

The fit at level $z$ needs a positive-weight row, with an observed outcome under `delta=`, in
every (arm, $Z = z$) cell it reads, and it refuses with a `DataError` before any learner
otherwise, because $\bar Q_0(a, z, \cdot)$ and so the level's value are not identified on an empty
cell. Inside each baseline stratum it reads every arm. In the whole sample it reads every arm,
except that a fit of known-regime values and contrasts reads only the arms its regimes assign,
and a fit of `ey1` or `ey0` only that arm. The check applies to every controlled-direct-effect
fit, each bootstrap replicate included (a refused replicate is dropped and counted in
`n_failed`). The two levels are different parameters: a study estimand at one level fits that
level only, and `TMLE.fit`, which reports both, refuses when either is not identified and names
the other level as a fit of its own when it passes. `tests/unit/test_learned_rule_intermediate.py`
(`TestTheEmptyLevelCell`) holds the witnesses.

| composition | result |
| --- | --- |
| the plug-in rule under the fold-evaluated report on rows | admitted, measured at each level |
| the plug-in rule under the stacked report, in sample, with fold targeting, `repeats` above 1 on rows, known weights, `id=`, known treatment probabilities, the per-arm regression, more than two arms, `strata=` under the stacked report, and known regimes beside the rule | admitted, not measured |
| `LearnedRule(loss="blip")` or `loss="weighted_classification"` | refused, row 6 of the table below, [X11](../roadmap.md#x11-learned-policy-follow-ups) (j2). The shipped pseudo-outcome does not read $Z$, so it would learn the rule of another blip. The rule at $Z = z$ needs $\mathbb 1\{Z = z\}(2A - 1)/(g\,q)\,(Y - \bar Q(A, z, W)) + \bar Q(1, z, W) - \bar Q(0, z, W)$ and its own exact witness. The remedy is the plug-in rule `LearnedRule()` |
| `ey_optimal_rule` (`OptimalRuleValue(intermediate=z)`) | admitted, experimental: the [value of the optimal rule](#learned-rules) at each level, $\Psi^z_{d_0^z}$ |
| missing outcomes, `delta=` | refused, row 5, [F27](../roadmap.md#f27-learned-policy-value-outside-the-published-conditions) |
| `strata=` under `cv_evaluation=True` | refused, the [X28](../roadmap.md#x28-fold-evaluated-cv-tmle-with-baseline-strata) refusal of an intermediate variable beside fold-evaluated strata. The remedy is the stacked report |
| `LearnedRuleValue(intermediate=z)` beside `PointTreatment(intermediate=...)` | runs: the method layer fits the engine's level-$z$ result, the same numbers bit for bit. A learned-rule estimand without `intermediate=` on such a design, or with it on a design without one, refuses as a declaration error. `OptimalRuleValue(intermediate=z)` runs the same way |
| the omitted-variable bound of every name of the fit | runs, with its limits. At level $z$ the representer is $1\{Z = z\} g^\star_z(A \mid W) / (g(A \mid W)\, q(z \mid A, W))$ |
| `simulated_confounding` and the E-value | a method-layer fit (`LearnedRuleValue(intermediate=z)`) replays the rules frozen at the level, and `OptimalRuleValue(intermediate=z)` relearns them, with every cell holding $Z = z$; a treatment strength keeps the F15 refusal. An engine fit records no identification metadata for `simulated_confounding`. The E-value keeps its F27 row |
| `refute`, and a `FrozenLearnedRule` replay | run at the level the rules were frozen from. The replay holds each row's rule by position, so `freeze_learned_rule` records the fit's data fingerprint, and a replay on other data, such as the same rows in another order, raises `DataError` before any learner. A replay at another level, or `TMLE.fit` with `intermediate=` and a frozen rule, refuses, because each level learns its own rules. The placebo permutes $A$ alone, so every rule's value at $z$ is $E_W E(Y \mid Z = z, W)$, not $E[Y]$; the placebo of a level, a known-regime value beside it or a stratum alias reads against a TMLE of that value with $Z$ as the treatment, and the reading is descriptive ([refutation operations](validation-methods.md#refutation-operations)). The placebo of a contrast beside a known regime runs against 0. `random_common_cause` and `subset` run |

Each level's result records its rules under `result.extra["learned_rule"]`, whose
`intermediate_name` and `intermediate_level` name the level, and whose summary line says that the
rule holds the intermediate there. The regime set and `fold_rules` of `result.nuisance` are the
level's, and a frozen rule keeps the level in `intermediate_level`.

`tests/unit/test_learned_rule_intermediate.py` holds the witnesses. A stub outcome regression whose
blip has the sign of $W_1$ at both levels makes every fold rule $\mathbb 1\{W_1 > 0\}$, and each
level's fit then equals the controlled-direct-effect fit of `Rule(1{W1 > 0}, known)` bit for bit,
at a nonzero $\varepsilon$, under either report, in sample, with fold targeting, beside
`Static(1)` and with strata under the stacked report (W-j1). With the blip $W_1 - 0.5 Z$ the rules
at the two levels differ on about a quarter of the rows, and the fit that holds the level-0 rule
at level 1 misses the level-1 value (W-j2). The targeted fit solves the score of $H$, and the
covariate without $\mathbb 1\{Z = z\}/q$ leaves a score above 0.015 at each level (W-j3). A
longhand refit of each fold's outcome regression gives the stored fold rules at each level, pooled,
per arm and over three arms (rule L4). At oracle nuisances on the complete-outcome rows of
`tests/discrete_law_cde.py`, each level's in-sample curve is the Gateaux derivative of the value
of its rule, and the functional that lets $Z$ follow $A$ fails.

The gated [intermediate study](method-evidence/learned-rule-intermediate.md) measures the
fold-evaluated fit on rows at n = 2,000 on one law whose optimal rules at the two levels differ on
30% of the population, with correct logistic outcome, treatment and intermediate models. At each
level the calibration cell reads an SE ratio of 0.998 (99% interval 0.985 to 1.010) and 0.983
(0.971 to 0.996) over 20,000 draws, with coverage of 0.949 and 0.946. The curve without the factor
$\mathbb 1\{Z = z\}/q$ reads 0.591 and 0.731, and an outcome model that omits $W_1$ shows the bias
that targeting removes. The known rule $\mathbb 1\{W_1 > 0\}$ through the same fold-evaluated
controlled-direct-effect path, the path W-j1 reduces the learned fit to, reads 1.007 and 0.997 over
10,000 draws (row `T48`). That row's key also covers static regimes, contrasts between known regimes
and every deterministic rule on the path, and the study measures one rule's value only.

#### Refusals and the result record

A cross-fitted fit needs at least five folds, `CrossFitting(enabled=True)`, and every fit needs
no full-refit bootstrap. Either report runs, and so does the in-sample fit of
[one rule fitted on all rows](#learned-rules).
`refuse_learned_rule_composition` in
[`interventions/learned.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/interventions/learned.py)
refuses every other composition before any learner, in the order that the table gives. A refusal
that no setting repairs comes before a refusal whose remedy is a setting, as the
[RM24](https://github.com/esbraun/cleverly-tmle/blob/4ce96cda2bda93ba9233026977e3ff63ea3e0003/docs/roadmap.md#rm24-refusals-after-the-nuisance-fit) order rule requires. For
`LearnedRuleValue` and `OptimalRuleValue`, `CausalStudy.identify` runs the rows that the data
decide, and `IdentifiedEffect.estimate` runs the rows that the settings decide.

| order | request | item |
| ---: | --- | --- |
| 1 | `CTMLE` or `DRTMLE` with `learned_rule=` | [F27](../roadmap.md#f27-learned-policy-value-outside-the-published-conditions) |
| 2 | `learned_rule=` beside `policies=`, `incremental=` or `msm=`; an arm estimand; a contrast declaration that the fit cannot report ([contrasts with known regimes](#learned-rules)); `ey_optimal_rule` beside `ey_learned_rule` or `ate_learned_rule`; or `ate_optimal_rule` without `ey_optimal_rule` | [X11](../roadmap.md#x11-learned-policy-follow-ups) (c2) for another axis. The others are redirections (`api_redirection`: `Static(a)` for an arm, and `ey_known_regime` or `ate_learned_rule` for `ey_regime` or `ate_regime`) or declaration errors (`invalid_declaration`), each with the spelling that runs as its remedy |
| 3 | a continuous treatment | F27 |
| 4 | a rule learner, `loss="blip"` or `loss="weighted_classification"`, on a treatment with more than two arms | X11 (d2). The remedy is the plug-in rule, `LearnedRule()` |
| 5 | missing outcomes, `delta=` | F27, with a learned-rule text that runs before the missing-outcome refusal |
| 6 | `intermediate=` with a rule learner, `loss="blip"` or `loss="weighted_classification"` | X11 (j2). The remedy is the plug-in rule ([an intermediate held at each level](#learned-rules)) |
| 7 | `strata=` with clusters, `id=` | [X28](../roadmap.md#x28-fold-evaluated-cv-tmle-with-baseline-strata). The remedy is a fit without one of the two |
| 8 | `repeats` above 1 with clusters, `id=` | X11 (i2). The remedy is `repeats=1` |
| 9 | `n_bootstrap` above 0, the full-refit bootstrap | F27. The remedy keeps the caller's scheme |
| 10 | `loss="blip"` with `weights=` and a learner whose `fit` takes no `sample_weight`, or a `SuperLearner` with such a member | a declaration error. The unweighted fit would learn the rule of the unweighted population |

The first two rows run when the estimator is built. `CrossFitting`, `TMLEMethod` and the `TMLE`
constructor also refuse a fold policy that the shared rules forbid, before the data exist, such
as `cross_fit=True` with one fold or `repeats` above 1 without cross-fitting. On a learned-rule
`TMLE`, the setting rows replace such a refusal where one of them applies.
[The refusals a caller can meet](cv-tmle.md#the-refusals-a-caller-can-meet) quotes each remedy.

The result records the fit under `result.extra["learned_rule"]`, a `LearnedRuleRecord`. Its
`splits` field holds one `LearnedRuleSplit` per split, in the order of `result.repeats`. The table
gives the fields of a split.

| field | content |
| --- | --- |
| `seed`, `scheme`, `estimate` | the seed of the split, the scheme (`"fold_evaluated"`, `"stacked"`, or `"in_sample"` under `cross_fit=False`), and its estimate $\hat\psi_r$ |
| `fold_sizes`, `fold_masses`, `fold_weights` | the validation rows of each fold, its weight mass $W_v$ on the mean-one weight scale, and its weight in the target: $1/V$ under fold evaluation and $W_v/W$ under the stacked report. An in-sample fit has one pseudo-fold of every row, with weight 1, whose estimate is the fit's |
| `fold_estimates` | $\psi^*_{nv}$ for each fold. Under the stacked report each is descriptive: the weighted mean of $\bar Q^*(d_i, W_i)$ over the fold's rows at the pooled fluctuation, which does not solve the fold's score |
| `arm_shares` | for each fold, the share of its validation rows that its rule assigns to each arm, in arm-code order, the order of the record's `arms`. At two arms the second share is the share the rule treats |
| `gap_quantiles` | quantiles of the outer outcome regression's top-two gap, $\max_a \bar Q_v(a, W) - \max_{a \ne d_v(W)} \bar Q_v(a, W)$, on each fold's validation rows; at two arms the absolute blip. For the plug-in rule this is the margin of the rule's own argmax, so its mass at 0 speaks to C3. Under a rule learner it describes that regression, not the rule |
| `score_quantiles` | under a rule learner, quantiles of the rule learner's score minus its threshold on each fold's validation rows: $\hat b_v(w)$ for the blip, $\hat P_v(\tilde D > 0 \mid w) - 1/2$ for the classification. Its mass at 0 speaks to C3. Empty for the plug-in rule and for a frozen rule |
| `inner_seeds` | the seed of each fold's inner cross-fit and rule learner, empty for the plug-in rule |
| `rule_disagreement` | the share of the split's rows at which the fold rules do not all assign the same arm, read from `fold_rules`; 0 in sample and `nan` for a frozen rule |

The record has no fold fields of its own, because fold 3 of one split is not fold 3 of another.
`loss` and `learner` name the rule learner, `arms` the treatment levels in arm-code order,
`estimand` the reported target (`ey_learned_rule` or `ey_optimal_rule`), `intermediate_name` and
`intermediate_level` the level of a fit with an intermediate (`None` otherwise), and `scheme`, `rule`,
`target` and `quantile_levels` give the report, the rule class of that loss, the target kind and
the levels of both quantile fields.

`result.summary(detail="full")` prints the target line of `LearnedRuleRecord.describe()` under
Method details, which gives the range of the split estimates and of the treated shares over every
split, or over more than two arms the range of each arm's share. The rule of each row in split
$r$ is the arm whose entry of the one-hot density `result.repeats[r].nuisance.regimes.values[:, :, 0]`
is 1, which `cleverly.interventions.learned.realized_arms` returns as arm codes; at two arms it is
`values[:, 1, 0]`.

The regime set also holds `fold_rules`, an $n \times V$ matrix of `int8` arm
codes of every fold's rule at every row, evaluated while each fold's model was in memory. Its
entry at each row's own fold is the row's rule, which the fit checks. A `FrozenLearnedRule` holds
the arm code of one realized rule per row, with the treatment levels of its fit, and a refit with
other levels refuses. Its replay's regime set has no `fold_rules` attribute, so read the matrix with
`cleverly.interventions.learned.fold_rules`, which returns `None` there. The fit keeps no fitted fold model, and the saved folds, learner templates and
seeds, with the inner seeds of a rule learner, replay it.

A refit relearns the rules, so the full-refit bootstrap refuses.
`simulated_confounding` and the `refute` tests `subset`, `random_common_cause`, `bootstrap_stability` and `bootstrap_measurement_error` hold each row's realized rule fixed. `placebo` relearns the rules, because without an intermediate the placebo law gives every rule the value `E[Y]`.
The [simulated common-cause surface](validation-methods.md#simulated-common-cause-stress-surface) states that reading.
A fit of several splits has one rule per row in each split. So `freeze_learned_rule`,
`simulated_confounding`, the `refute` tests that hold the rules, and the support report refuse it.
`truncation_curve` refuses it too, because its sweep combines the splits by their median. Each
refusal names a refit with `repeats=1`, and `placebo` runs on every split.

The omitted-variable bound holds the fold rules fixed. The value is then the regime functional of
the stochastic regime that averages the $V$ rules with the report's fold weights, and the bound
reads its representer from `fold_rules`
([omitted-variable bounds](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)).

Each limit adds to its end of the bound the sampling uncertainty of the estimate and of the bias.
Under cross-fitting the bias it reads is a fold-norm scale, each fold's rule scored only on the
rows it was not learned from, and a limit is clamped at the end of its point bound. The limits
are refused (C6ν) when fewer than 10 effective held-out units carry a fold norm, or when a fold
norm estimate is not more than two standard errors above 0. The units are the rows where the rule
differs from a contrast's comparator, or a value's rows in its population, and they are clusters
on a clustered fit
([the fold-norm scale](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)). The in-sample fit's limits read
the point scale ([one rule fitted on all rows](#learned-rules)). `benchmark()` refits the short
model with every fold rule held fixed, or with the in-sample fit's one rule, so both models value
the same rules. It runs when no rule reads a dropped covariate, and otherwise refuses with
`invalid_declaration`: an EP rule reads its modifiers, and every other rule reads every covariate
([benchmarks of learned-rule values](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)).

The bound and its limits run in every setting the fit admits. The bound of a fit of several splits reads
the mean of every split's regime as one draw and is centred at the reported mean. The stacked
report weights each fold's rule by its fold's share $W_v/W$ of the weight mass. A stratum value
restricts the representer to its stratum, a fit over more than two arms averages the rules over
every arm, and at a level of an intermediate the representer divides by the level's mechanism too.
A contrast with a known regime or the natural course reads the difference of the two
representers.

The [learned-rule omitted-variable bound limits](method-evidence/learned-rule-ovb-limits.md) study measured the limits. They print as descriptive, because a limit cannot read better than its estimate, which reads experimental. A `FrozenLearnedRule` replay refuses, because it holds no fold rule.

A fit of the value of the optimal rule gets an asymmetric bound in the same settings: one side is
the learned-rule bound above, and the side the rule's value pushes adds the bound over every rule,
with $\nu^2_{\sup} = E[\max_a 1/g(a \mid W)]$ for the plain value
([the bound of the value of the optimal rule](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)).
Its limits read the learned-rule limits on one side, and on the other the exact $\nu^2_{\sup}$ when
the mechanism is known or a doubly robust majorant of it when it is estimated. With an estimated
mechanism `benchmark()` reads the largest treatment gain over every regime of the remaining
covariates, with `rho = 1`, and with a known one it refuses. Beside known regimes
the contrast `ate_optimal_rule` gets the same asymmetric bound. The doubly robust estimate of
$\nu^2_{\sup}$ runs only with a known treatment mechanism and no intermediate, and refuses
otherwise ([F27](../roadmap.md#f27-learned-policy-value-outside-the-published-conditions)). Its `simulated_confounding` relearns the rule in every cell on the fit's folds and repeat seeds, at any
`repeats`, beside known regimes or a natural course, with strata and at a level of the intermediate.

The E-value and the missingness tilt read `unavailable`, because the package does not implement
them for this target, and
[F27](../roadmap.md#f27-learned-policy-value-outside-the-published-conditions) holds them. On a
fit of one split the support report and `truncation_curve` run, because they read the same rules.

### Modified treatment policies

For a continuous exposure and an invertible shift $d(a,w)$, a modified treatment policy targets

$$
\psi_d(P)=E_P\{Q_P(d(A,W),W)\}.
$$

The residual clever covariate is a conditional-density ratio. For a simple additive shift by
$\delta$ away from a boundary it takes the form

$$
H_d(A,W)=\frac{g_P(A-\delta\mid W)}{g_P(A\mid W)},
$$

with the inverse-map and Jacobian terms the declared policy needs. Identification requires the
shifted dose to stay inside the observed conditional support. A fixed `cap=` is part of the policy.
Estimating the cap from the same data would define a different, pathwise-dependent intervention.

`TMLE(policies=...)` accepts the policy classes in the table. On a continuous dose, each class
gives the ratio by Equation (3) of Díaz, Williams, Hoffman and Schenck (2023):
$g^d(b \mid w) = \sum_j 1\{b \in I_j\}\, g(b_j(b) \mid w)\, |b_j'(b)|$. Here piece $j$ maps the
interval $I_j$, and $b_j$ is the inverse of that piece.

| class | map $d(a, w)$ | ratio source |
| --- | --- | --- |
| `Shift(delta, cap)` | $a + \delta$, held at $a$ where $a + \delta$ exceeds `cap` | closed form |
| `Scale(factor, cap)` | $a \cdot$ `factor`, held at $a$ where the product exceeds `cap` | closed form, Jacobian `1 / factor` |
| `Piecewise(pieces, closed)` | a `Shift` or a `Scale` on each interval | closed form per piece |
| `ModifiedPolicy(name, pieces=...)` | a declared `map`, `inverse` and `derivative` per `Piece` | Equation (3) |
| `ModifiedPolicy(name, apply=...)` | any function that returns a level | categorical treatment only |
| `ModifiedPolicy(..., randomizer=Randomizer(...))` | one branch per randomizer value, with known probabilities | the weighted mean of the branch ratios |
| `RiskRatioTilt(delta)` | the `ipsi` rule of `lmtp` on a 0/1 treatment | discrete formula |

Every observed dose must lie in exactly one piece of a `ModifiedPolicy`. A `Piecewise` policy
leaves a dose in no interval unchanged, and its ratio counts that dose as an identity piece.
Each moving piece must be strictly monotone, and its declared inverse must invert its map. The
declared derivative of the inverse must equal $1 / d'(a)$ from a central difference of the map.
`policy_kind="known"` declares that the map does not
depend on the observed-data law, and a fit accepts no other value. A policy that fails these
checks is refused before any nuisance fit. `ModifiedTreatmentPolicyEffect` contrasts each
policy with a reference policy, so it needs at least two policies, and two policies may not share
a name, since each estimate is labelled by its policy's name. Both are refused
(`invalid_declaration` and `DataError`) when the request is built
(`tests/unit/test_policy_request_refusals.py`), as is a one-tilt `IncrementalEffect` or a one-regimen
`RegimeContrast`.

Two density studies measured pointwise Wald intervals for fixed additive shifts.
On the in-sample known-density row [T21](method-evidence/continuous-modified-treatment-policies.md#limits),
eligibility depends on the [fitted core grid](nuisance-learners.md#what-the-checks-do-not-establish) and the individual estimate.
The two studied counts give no basis for interpolating between them or extrapolating to finer grids.
T21 is an in-sample fit, so an outcome model past its
[width limit](inference.md#width-of-an-in-sample-outcome-model) makes every estimate experimental
at either count.

| density and design | eligible means | eligible differences against natural course, either direction |
| --- | --- | --- |
| T21, 320 intact core bins | natural course, +0.25 uncapped and +0.5 with cap 3 | both shifts |
| T21, 20 intact core bins | none | +0.5 with cap 3 only, with both nuisance models correct |
| T21, any other count, lost core bins or unknown grid | none | none |
| [T-point-shift-learned-density](method-evidence/point-shift-learned-density.md#result), learned density with stacked cross-fitting and explicit `density_bins=40` | natural course, +0.5 and +1 uncapped and +0.5 with cap 5 | all three shifts |

At 20 core bins the evidence comes solely from a Python interval calibration check.
The capped difference can qualify alongside experimental means and an experimental +0.25
difference. The separate learned-density study calibrated all three of its differences.
The analyst must [validate the learners](nuisance-learners.md#checks-of-one-fits-learners)
and assess the product-rate condition for the outcome regression and density ratio.

Both rows check the policy maps even for a request for means alone (`ey_policy`).
T21 checks the same two shifts and the natural course at both grid sizes.
Changing the cap can change which doses move and hence the density ratio.
For example, +0.5 uncapped qualifies only on the learned row.

Each `ate_policy` difference must pair one listed shift with one natural course. The first
policy is the default reference. With a natural reference, several listed shifts can pass
the comparison check together. With a listed shift as reference, several named identities
such as `Shift(0, cap=None, name="A")` and `Scale(1, cap=None, name="B")` can also pass.
Each difference then reverses a measured comparison, negating
the estimate and reflecting the interval about zero with the same standard error and coverage.

Neither study measured a difference between two active shifts or the zero difference between
two identities. One unmeasured policy or comparison makes every estimate in the fit
`experimental`, including otherwise eligible means. The fit keeps its row and explains the
gap without changing estimates, intervals, inference status or diagnostics
(`tests/unit/test_policy_map_label.py`). Independently, `PositivityWarning` flags doses
assigned outside the observed range. The range and the fraction outside it use recorded
rows with positive observation weight. A supported shift can trigger it, and a shift outside
the study can stay within that range.

When retargeting, both rows check the original density, splitting scheme and actual folds
on every draw. Declaring a known density on the receiving estimator cannot qualify a
learned fit for T21. Neither row covers repeated splits or a supplied split plan.
T21 uses the fitted core grid even if the receiving estimator changes the bin setting.
The learned row requires explicit `density_bins=40` on both estimators.

Both rows verify the saved policy names, order and fixed maps against the request.
The saved reference determines every requested difference, even if the receiving
estimator names another reference. Requesting only means drops the comparison check.
Missing or inconsistent records leave the fit experimental.

The two support rows above, the six `T-point-mtp-tuning` rows and the two
`T-two-phase-tmle.shift` rows all lack evidence for nonidentity `Scale`, `Piecewise` and declared `ModifiedPolicy` maps.
Additive shifts have unit Jacobian and do not exercise the code that assigns doses to declared
pieces. A fit with such a nonidentity map keeps its row and reads `experimental`. On
`T-point-mtp-tuning.fitted`, the check examines the maps a `FittedPolicy` returned on each
fold. Row `T22` measured all three kinds of map.

A cap may instead come from the data through a tuner, `Shift(delta, cap=DoseQuantile(q),
target=...)` or `cap=SupportBoundary(...)`, with the two targets and the atom rules stated in
[data-tuned caps and fitted policies](longitudinal-tmle.md#data-tuned-caps-and-fitted-policies).
At a point treatment the tuned cap composes with `dose_atoms=`, `strata=` (above), a missing
outcome and an intermediate. With `delta=` every dose is observed, so the tuner reads every row
and its influence function is unchanged, and the derivative of the mean in the cap is the kernel
average at the respondent outcome regression. A tuner fitted on the respondents alone would
estimate the quantile of the respondent dose law, which differs from the dose law when response
depends on the dose. With `intermediate=` the tuner reads the dose law, which $Z$ does not change,
and each level $z$ carries its own term
$\partial\Phi_z/\partial\theta'\,\mathrm{IF}_\theta$ with the outcome regression read at
$(c(W), z, W)$. A `FittedPolicy` takes the fold-average target as at a longitudinal node: `fit`
reads each outer fold's training covariates, treatment and outcome, and fold $v$'s held-out rows
are evaluated under fold $v$'s returned policy.

On a categorical treatment the ratio is the discrete formula
$g^d(b \mid w) = \sum_a 1\{d(a, w) = b\}\, g(a \mid w)$, and a map must return a level of the
treatment. A map that returns a value outside the treatment's levels, such as a `Shift` on a
binary treatment, is refused in the shared preflight before any nuisance fit, so `planned_fits`
refuses it too. `RiskRatioTilt` reports on its own axis, `ey_rr_tilt` and `ate_rr_tilt`, and needs the
levels 0 and 1. A randomized policy reports one mean. That mean and its influence curve are the
mixtures of the branch means and curves, with the known probabilities as weights.

The mixture needs a randomizer with finitely many values of known probability, the
`Randomizer` of Díaz, Williams, Hoffman and Schenck (2023), Section 2. A `randomizer=` that is
not a `Randomizer`, such as a continuous draw, raises `CapabilityError` (`implementation_gap`)
when the `ModifiedPolicy` is built, before any data are read. A uniform draw compared with
`delta` is the two-point randomizer `Randomizer((True, False), (delta, 1 - delta))`, which the
fit accepts. [X64](../roadmap.md#x64-intervention-and-policy-declarations) tracks a continuous
randomizer (`tests/unit/test_policy_randomizer_refusal.py`).

On a continuous or vector dose the default `ratio=None` resolves to `ratio="classifier"`, which
replaces the density with the stacked classification of Section 5.4 of Díaz et al. (2023). The
treatment learner classifies an observed row against its policy copy, and the ratio is the odds
$u / (1 - u)$. `ratio="density"`, a set `density_bins=`, a learner that declares `bin_design`, a
table-free hazard learner (`PooledHazardLogistic`) and the estimators that read the density only
resolve to the binned density instead.
[The density-ratio route](scope-and-refusals.md#density-ratio-route) gives every rule, the record
the result keeps, and the warning of an isolated dose cluster on the classifier route. This route fits no density, so the support report gives
`min_density` and `unsupported` as `None` and says that they are not measured.

On a dose of one column the stacked design is $[a$, the declared atoms' indicators, the step
columns, $h]$. By Equation (3) the true ratio jumps in $a$ only where an indicator jumps: per
smooth piece $k$ of a branch's lowered map, $s_k(a) = 1\{b_k(a)$ finite, $b_k(a) \in I_k,
L \le b_k(a) \le U\}$, and per identity piece $j$, $t_j(a) = 1\{a \in J_j\}$. A smooth
classifier cannot place those jumps from $a$ alone, so they are appended as columns (a learner
with `policy_steps = "omit"` gets none).

$[L, U]$ is the declared support. Without one, each fold
uses training rows with positive observation weight, off the declared atoms and at risk at a
longitudinal node. Each side of their observed range stands in for the support only if
some such row's image $b_k(a)$ passes it. Otherwise that side is infinite.

The heuristic keeps the step one shift inside a bounded dose's edge, which the
sample's extreme approaches, and leaves a held-out row beyond a side no training row reaches
without a spurious zero. The columns are features, so the estimand does not change. A column
constant on the stacked training rows with positive observation weight, or equal there to an
atom indicator, is dropped. A vector dose takes no step columns.
Witnesses W11a to W11e are in `tests/unit/test_classifier_policy_steps.py`.

The study that will gate this default, `mtp-density-tails`, is declared and has not run yet. It
gates the classifier route's interval calibration on two laws: G, a Gaussian dose with an
unbounded ratio, and T, the same dose truncated with a capped shift. S is a dose with Student-t
tails of 5 degrees of freedom, whose influence curve has an infinite fourth moment. Its SE ratio
then spreads more widely than the calibration rule's sizing allows at any feasible replicate
count.
The study therefore reports calibration on S as a reading with no verdict, and makes no gated
claim for it ([`tests/studies/canonical_mtp_density_tails.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/canonical_mtp_density_tails.py)).

Evidence: `tests/unit/test_policy_point_exact.py` checks the ratio and the influence curve of each
class on the exact laws of `tests/discrete_law_policy_point.py`. Its mutation controls drop the
inverse and the Jacobian, and each control fails. `tests/unit/test_influence_gateaux_rr_tilt.py`
checks the tilt on `tests/discrete_law.py`. The registered study is
[`policy-point-mtp`](method-evidence/point-modified-treatment-policies.md).

The density route at a point treatment uses the grid and the reading of a longitudinal node
([the grid and reading paragraphs](longitudinal-tmle.md#modified-treatment-policies-at-a-node)):
an equal-mass core after dropping tied quantiles, refined in the outer bins, read as a corrected log
frequency polygon whose segments break at empty bins, at bins of probability at most $10^{-10}$
and at a declared support. The default `density_bins=None` grows the core count with the sample,
`max(20, ceil(2 n^(1/3)))`, and the hazard learner must also be consistent. An explicit
`density_bins=` sets the requested core count. The memory paragraph there applies here too.

For each dose, $n$ in this bin rule counts recorded rows with positive observation weight
outside the declared atoms. A continuous working model uses the same pooled bin edges and
centres for integration, including in checks within strata. Excluded rows remain in the
data, fold assignments and influence curves. Adding such rows can change the splits,
so deleting them before fitting can give a different answer.

`treatment_support=Support(lower, upper)` declares the support of the dose given the covariates.
Besides the refusals of a dose or a policy outside it, it drives the reading: each row's bins are
cut at its own bounds and the density is zero outside them, so a support edge that moves with the
covariates is not read as a thin tail (`tests/unit/test_density_reconstruction.py`, W9). Where few
bins cover a region in which the density changes fast, the reading's discretisation error enters
the ratio. Set `density_bins=` higher there, or use the classifier route with a flexible
classifier. The ratio enters the clever covariate unnormalised: the fit does not
divide by its sample mean, so it is not the self-normalised weighting of Haneuse and Rotnitzky
(2013), which is a different estimator.

The implementation fits a conditional density, targets the outcome regression as a function of
dose, and evaluates it at $d(A,W)$. Missingness and intermediate mechanisms multiply the density
ratio when those roles are declared. The estimator is doubly robust in the outcome regression and
the complete density-and-mechanism product.

**A modified treatment policy is not the stochastic regime it induces.** The shift $d$ induces
$g^d(b \mid W) = \sum_{a: d(a,W)=b} g(a \mid W)$, and a `Stochastic` regime at that density has the
same mean *and* the same clever covariate, entry for entry. The influence curves differ anyway. A
regime's plug-in term averages $Q$ over the doses and is a function of $W$ alone. A shift's reads
the dose the unit actually received. The gap is exactly

$$
\operatorname{Var}(D_{\text{mtp}}) = \operatorname{Var}(D_{\text{regime}})
  + \operatorname{Var}\{Q(d(A,W),W) - E[Q(d(A,W),W) \mid W]\},
$$

so a modified treatment policy has variance at least as large as the regime inducing the same mean.
The added term is a conditional variance, and it is positive wherever the shift moves the dose.
Delegating one to the other omits that term and reports a standard error that is too small.

**The standard error reads the estimated density ratio.** When that ratio is far from the true
ratio, the standard error does not describe the spread of the TMLE. In the probe below, a flexible
density fitted out of fold overstates the spread. An overfit density fitted in sample understates
it. The table gives
the mean standard error over the empirical SD for the `+1.0` uncapped shift. The data are
`make_shift_dose(n=3000)` on 60 seeds, with three folds when cross-fitted. The outcome learner is
`HistGradientBoostingRegressor` in every row.

| density learner | bins | fit | mean SE / empirical SD |
| --- | --- | --- | --- |
| `HistGradientBoostingClassifier`, default settings | 40 | cross-fitted | 3.91 |
| `HistGradientBoostingClassifier`, default settings | 40 | cross-fitted, ratio trimmed at its 0.999 quantile | 2.46 |
| `HistGradientBoostingClassifier`, default settings | 40 | in sample | 0.76 |
| exact law | 320 | cross-fitted | 0.98 |

The probe build trimmed the ratio at its 0.999 quantile in the last three rows. The shipped
estimator applies no bound to the ratio, and the first row is its behavior. The trim bound 3 of
3000 rows on seed 9000. The influence curve matched an independent recomputation to 5e-12 in
every fit, so the cause is the ratio and not the formula.

The registered [learned-density study](method-evidence/point-shift-learned-density.md) fits a
regularized booster (`max_depth=2`, `learning_rate=0.05`, `max_iter=200`,
`l2_regularization=1.0`) with a degree-2 least-squares outcome model on 1,200 draws of the same
law. For the contrast between the uncapped `+1.0` shift and current practice, the
in-sample learned density gave an SE ratio of 0.8025 with
coverage 0.8967. With cross-fitting and a declared outcome range, the SE ratio was 1.0382
with coverage 0.9583. The in-sample exact-density SE ratio was 0.9570.

The study used three folds and a correctly specified
outcome regression. The learned row requires stacked cross-fitting and explicit `density_bins=40`, while
the fold count and learner settings can differ. An in-sample learned density reads
`experimental`. Even the default booster in the probe can match the learned row despite its
SE ratio of 3.91. The analyst chooses and [checks the learners](nuisance-learners.md#checks-of-one-fits-learners)
for the data at hand.

The table gives the expected ratio at the observed dose under the true density.
An upper cap alone does not preserve conditional support for negative shifts or support gaps.

| policy condition | expected ratio under the true density |
| --- | --- |
| any capped or uncapped shift | $P(d(A,W) \in \operatorname{supp} g(\cdot \mid W))$ |
| policy preserves conditional support | 1 |

`diagnostics.support()` reports that mean as `mean_ratio` and its value on the rows each fold
holds out as `fold_mean_ratio`. The `+1.0` probe shift is uncapped. The `make_shift_dose` dose is
normal given the covariates, so the reference mean is 1. On seed 9000 the cross-fitted booster
reads fold means 1.46, 1.20 and 1.87. The exact law reads 1.03, 0.98 and 1.07.

A fold mean far from its reference value can signal density estimation error, but sampling variation also affects it.
Estimated zero densities at assigned doses flag model support failures.
These diagnostics do not establish true conditional support or identification.

No source here calibrates a threshold, so the report gives the number and no warning. The
learned-density study above measures one learned shift density and calibrates no threshold.

Evidence: the probe scripts and logs in `reviews/notebook-review/probes/iv-n3/` (`probe_ic.py`,
`summary_ic.log`, `fold_check.log`), the analysis in
`reviews/notebook-review/investigations/iv-n3.md`, and `tests/unit/test_shift_ratio_mean.py`.

Theory: Díaz Muñoz and van der Laan (2012), Haneuse and Rotnitzky (2013), and Díaz, Williams,
Hoffman and Schenck (2023). Implementation:
[`interventions/policy.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/interventions/policy.py),
[`learners/density.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/learners/density.py),
and
[`fluctuation/submodel.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/fluctuation/submodel.py).

### Vector treatments

A vector treatment holds several treatment columns. Díaz, Williams, Hoffman and Schenck (2023),
Section 2, let the treatment be a vector $A = (C, D)$. The components $C$ are categorical and the
components $D$ are continuous. Theorem 1 identifies the policy mean for such a vector. Part (ii)
reads the mean as the modified treatment policy effect, and part (i) reads it as a stochastic
intervention. At one decision both parts need the same exchangeability assumption.
`Identification.interpretations` records the two readings (`tests/unit/test_mtp_interpretations.py`).

Hoffman et al. (2024), Introduction, name interventions on several exposures at once. This
section covers the point treatment. The
[longitudinal section](longitudinal-tmle.md#vector-nodes-with-a-continuous-component) covers a
node of `LTMLE` and `SDR`.

| declaration | what `CausalData` stores | what the fit reports |
| --- | --- | --- |
| `treatment=["A1", "A2"]`, all columns categorical | one categorical treatment over the observed tuples. Each tuple is a level, and there are at most 20 | every estimand of a categorical treatment, with tuple levels. `policies=` takes a `JointPolicy` or a `ModifiedPolicy` that maps tuples |
| `treatment=["flag", "dose"]` with `continuous_treatment=["dose"]` | the components in an $(n, d)$ array, with `treatment_kind == "vector"` | `ey_policy` and `ate_policy` of `TMLE(policies=[JointPolicy(...)])`, or of `ModifiedTreatmentPolicy` and `ModifiedTreatmentPolicyEffect` with `JointPolicy` declarations on a `CausalStudy`, and nothing else |
| the same, with `treatment_support={"dose": Support(lower, upper)}` | the declared support of the dose, given the covariates, the categorical components and the earlier doses | the same estimands. Before any learner, the fit refuses an observed dose outside the support and a branch that assigns a dose outside the support at the components the branch assigns (`tests/unit/test_mtp_vector_support.py`). The density of the dose is read over each row's support |

`from_arrays` and `PointTreatment` take the same two keywords. A vector names two or more
distinct columns. `treatment_kind=` describes a treatment of one column, so a vector refuses it.
The treatment name joins the columns with `+`.

A vector with a dose has no arms. Every reader of an arm raises `CapabilityError`. On a
`CausalStudy` the message names `ModifiedTreatmentPolicy` and `ModifiedTreatmentPolicyEffect`
with `JointPolicy` declarations, and on `CausalData` it names
`TMLE(policies=[JointPolicy(...)])`. An all-categorical vector is one categorical treatment, so it
has arms and every arm-indexed estimand runs. A level is a tuple, and
`ey[(1, 2.0)]` is the mean when the intervention sets every component. The fit of every default
estimand equals the fit of the same data with the tuples pre-combined into one column
(`tests/unit/test_point_vector_treatment.py`, W12).

For a vector with a dose, the fit raises `DataError` if a policy assigns a categorical
combination with positive probability on a positive-weight row and no eligible
positive-weight row holds it. Both ratio methods check this before nuisance fitting.
With one categorical component the same condition applies to its requested levels.
One observation suffices for this check. It covers only the categorical part and
says nothing about support for the dose within a combination.

The check pools eligible rows across histories, strata and training folds of one fit.
It cannot establish conditional overlap. A separate subset or bootstrap refit has its
own eligible rows. A resample that loses a required combination counts as a failed
draw. See `tests/unit/test_required_cells.py`.

**The policy.** `JointPolicy(name, components={column: policy}, policy_kind="known")` declares
one policy for each component. A component that `components` leaves out keeps its natural value.
The table gives the policy classes and what each map reads. A read of any other component raises
`DataError`, and `h.get(...)` counts as a read.

| component | policy | what the map reads |
| --- | --- | --- |
| dose | `Shift`, `Scale`, `Piecewise`, or a `ModifiedPolicy` with `pieces` | the covariates, the natural values of the categorical components, and the natural values of the doses before it in `order` |
| categorical | a `ModifiedPolicy` with `apply`, an arithmetic map on numeric labels, or a `RiskRatioTilt` on a component coded 0 and 1 | the covariates and the natural values of every other component, doses included |

`order=` lists the doses, and it defaults to the column order. A dose map reads only the doses
before it in `order`. A map that reads a later dose raises `DataError`, and the message names an
`order` that resolves the read. Maps that read each other in a cycle are refused.

A dose map reads the natural flag, as the vector shift of `lmtp` does. It does not read the flag
that the policy assigns. `tests/unit/test_point_vector_treatment.py` (W4) sets the flag and gates
the dose on the natural flag. The law makes that estimand differ by more than $10^{-2}$ from the
estimand of a map that reads the assigned flag. A mutation that reads the assigned flag fails the
witness (M3, `tests/unit/test_point_vector_mutations.py`).

A `Randomizer` may sit on the `JointPolicy` or on one component. The component randomizers are
independent. The fit reads them as one joint randomizer over the product of their values, with the
product of their probabilities. A `RiskRatioTilt` of a binary component desugars to the two-point
randomizer that `lmtp::ipsi` draws, and it joins that product
(`tests/unit/test_vector_component_randomizer.py`).

**The ratio.** `ratio=` selects the route, and the default is `"density"`. The ratio is the joint
ratio $g^d(a \mid w) / g(a \mid w)$ at the observed vector.

| route | how the fit finds the ratio | what it needs |
| --- | --- | --- |
| `ratio="density"` | the chain rule. The fit estimates the law of the categorical components, then a pooled-hazard density for each dose in `order`. The induced density sums over the categorical preimages and applies Equation (3) of Díaz et al. (2023) to each dose in turn | the dose maps are strictly monotone piecewise maps with a declared inverse and derivative. Each map reads the doses before it in `order` and never a later one |
| `ratio="classifier"` | the stacked classification of Section 5.4 of Díaz et al. (2023). The design holds the covariates, an indicator for each categorical component, and the raw doses | the ratio exists and is bounded. The fit never evaluates a map's inverse |

The density of the induced law at $(c', b)$ is
$g^d(c', b \mid w) = \sum_c \sum_j 1\{d^C(c, \beta, w) = c'\}\, 1\{\beta_k \in I_{j_k}\}\,
g(c, \beta \mid w) \prod_k |\partial \beta_k / \partial b_k|$. Here $\beta = \beta(c, b)$ is the
preimage of $b$ along the pieces $j$, computed one dose at a time in `order`. The sum counts every
categorical cell $c$ that the policy sends to $c'$. The module docstring of
`cleverly/interventions/joint_density.py` gives the derivation. The identity piece of a capped or
uncovered dose is an explicit piece with inverse and derivative one. A shortcut that gives it the
ratio one is wrong when the cell or an earlier dose moved (W17, M14).

The fit checks the declarations before any learner. The checks run on each frame that the ratio
evaluates, which includes each candidate cell and each preimage of an earlier dose. A check
covers the partition of the pieces, strict monotonicity, the inverse, the derivative, and the
level of each categorical map. A `PositivityWarning` reports a dose that a policy assigns outside
the doses observed in the cell it sends a unit to. Positivity needs this: when the categorical
map moves a unit from cell $c$ to $c'$, the assigned dose must lie in the support of the dose in
$c'$.

**Bounds, cells and memory.** The density route bounds the mechanism of the categorical
components with `g_bounds`. The classifier route cannot split the ratio, so `g_bounds` does not
reach it. With a dose independent of the flag, a flag-only policy at the vector equals the
categorical fit of the flag with the bound binding
(`test_m1_a_flag_only_policy_equals_the_categorical_fit_with_the_bound_binding` in
`tests/unit/test_vector_density_route.py`).
The density route refuses a categorical cell that a training fold lacks, before any learner, and
its message names `ratio='classifier'`. The route also counts the counterfactual designs before it
allocates them. It raises `MethodConfigurationError` when they do not fit in the memory.

**What composes.** The table lists each composition and its evidence. The fit equals the fit of
the same data read as a scalar dose, where that reading exists
(`test_h1_every_reader_of_a_vector_result_equals_its_scalar_reading`).

| composition | status | evidence |
| --- | --- | --- |
| weights, clusters with `id=`, cross-fitting | supported. Integer weights equal the expanded sample, a cluster stays whole, and the classifier folds split units, not stacked rows | `tests/unit/test_point_vector_treatment.py`, on the classifier route |
| `delta=`, `strata=`, `intermediate=` | supported. The component columns enter the missingness, intermediate and outcome designs | `tests/unit/test_point_vector_coarsened.py`, on both routes |
| `dumps`, `loads`, `subset`, `retarget` | supported | `tests/unit/test_point_vector_treatment.py` |
| assessment and sensitivity rows | the capability table of a vector fit equals that of a scalar dose fit. A truncation row equals the refit at its bound. The simulated common-cause surface takes one strength axis for each component. The placebo permutes whole component rows | `tests/unit/test_point_vector_assessment.py`, `tests/unit/test_vector_simulated_confounding.py` |
| `CausalStudy` | `PointTreatment(treatment=[...], continuous_treatment=[...])` with `ModifiedTreatmentPolicy`. `ModelSpec(ratio=...)` selects the route, and `density_bins` reaches the density route | `tests/unit/test_vector_study_spine.py` |

`ModelSpec(ratio=...)` and the shortcut `ratio=` on a method reach both the
point and the longitudinal engine, and the default `None` resolves per fit as an estimator does. A
study refuses an explicit `ratio="classifier"` where it estimates no
policy ratio, such as an `ATE`, a declared mechanism, `DRTMLEMethod`, `CollaborativeTMLEMethod`
and `IPSIMethod`. Each refusal runs before any learner.

[Scope and refusals](scope-and-refusals.md#vector-treatments) lists what a vector refuses and the
theoretical reason for each refusal.

**Evidence.** `tests/unit/test_point_vector_treatment.py` checks five plans on the mixed law of
`tests/discrete_law_policy_point.py` (W1). It also checks the all-categorical reading (W2).
`tests/unit/test_vector_density_route.py` checks every plan on the density route. It adds a
many-to-one flag map (W16) and an ordered plan on a law with two doses (W15). Each check compares
the estimate and the influence curve with the g-formula and its complex-step Gateaux derivative.
The agreement is within $10^{-10}$.

The mutation controls are in `tests/unit/test_point_vector_mutations.py` and
`tests/unit/test_vector_density_mutations.py`. Each control moves a witness by more than
$10^{-4}$. The registered study is
[`vector-mtp`](method-evidence/vector-modified-treatment-policies.md). The
[more contacts and more service time example](../examples/schedules-and-intensity.ipynb) raises two capped
doses, alone and together, on the classifier route.

### Incremental propensity-score interventions

For binary treatment, an incremental intervention multiplies the observed odds by $\delta$:

$$
q_\delta(1\mid W)=\frac{\delta g_P(1\mid W)}
                       {\delta g_P(1\mid W)+1-g_P(1\mid W)}.
$$

The denominator keeps the clever covariate bounded even when the observed propensity approaches
zero, so this parameter does not need conventional treatment positivity.

**Support label and the size of the tilt.** The bound on the clever covariate is the ratio of the
largest level factor to the smallest, counting 1 for a level the declaration leaves alone
($\max(\delta, 1/\delta)$ for a scalar $\delta$). The support key of a fit holds the largest
such ratio over its tilts as `tilt_ratio`, and each incremental row holds the ratio its study
measured: 2 for `T15`, `T23` and `T31.incremental` (factors 0.5 and 2), 4 for `T35` (the tilts
`T_a` and `T_b`). A fit whose ratio exceeds its row's reads `experimental`, every estimate of the
fit included, and the reason states both ratios (`option_covered` in `src/cleverly/_support.py`,
`tests/unit/test_incremental_tilt_range_support.py`). Finite-sample behaviour at larger ratios is
not measured: at weak overlap and $\delta = 1000$ an audit smoke run read coverage 0.875
(X157-F3).

**Categorical treatment.** A treatment with $K$ levels takes one factor $\delta_a>0$ for each level. The intervention
draws the level from the exponential tilt of the observed mechanism:

$$
q_\delta(a\mid W)=\frac{\delta_a\, g_P(a\mid W)}{D_\delta(W)},
\qquad D_\delta(W)=\sum_b \delta_b\, g_P(b\mid W).
$$

Multiplying every factor by one constant changes nothing. The family therefore has $K-1$ free
parameters: the odds of level $a$ against level $b$ are multiplied by $\delta_a/\delta_b$. With
$K=2$ and $(\delta_0,\delta_1)=(1,\delta)$ the formula is the binary one above.

The package declares the factors as `Incremental({label: factor})`. A level that the mapping does
not name keeps the factor 1. A scalar `Incremental(delta)` names two arms, so a treatment with
other than two levels refuses it before any learner. The table lists the declarations.

| declaration | two levels | three or more levels |
| --- | --- | --- |
| `Incremental(2.0)` | the odds of the second sorted level times 2 | refused with `invalid_declaration` |
| `Incremental({"high": 2.0, "low": 0.5})` | the factors of the named levels, the others keep 1 | the same |
| `Incremental({"nope": 2.0})` | refused when `"nope"` is not a level | refused when `"nope"` is not a level |

Keys are the treatment labels that `CausalData.treatment_levels` reports. A vector treatment
whose components are all categorical is one categorical treatment over its observed tuples. Its
keys are the tuples. A vector with a continuous component is refused.

Identification is Kennedy (2019), Theorem 1, applied to a finite partition of the treatment. It
needs consistency and exchangeability. It needs no positivity, because
$q_\delta(a\mid W)=0$ wherever $g_P(a\mid W)=0$.

The derivative of $m(W)=\sum_a q_\delta(a\mid W)Q(a,W)$ in the mechanism is
$\partial m/\partial g_b=\delta_b\{Q(b,W)-m\}/D_\delta$. The mechanism score of level $b$ is
$1\{A=b\}-g_b$. Because $\sum_b \delta_b g_b\{Q(b,W)-m\}/D_\delta=0$, the sum collapses and
the efficient influence function is

$$
D=\frac{\delta_A}{D_\delta}\{Y-Q(A,W)\}+\frac{\delta_A}{D_\delta}\{Q(A,W)-m(W)\}+m(W)-\psi(\delta)
 =\frac{\delta_A}{D_\delta}\{Y-m(W)\}+m(W)-\psi(\delta).
$$

At $K=2$ the middle term is Kennedy's $\delta\{Q(1,W)-Q(0,W)\}(A-g)/D_\delta^2$. The clever
covariate $\delta_A/D_\delta$ lies in $[\min\delta/\max\delta,\ \max\delta/\min\delta]$, so it never
divides by $g$. `IncrementalSupport.guaranteed` reports this interval.
The fit reads the untruncated mechanism, so it applies no truncation and issues no truncation
warning. Where $\hat g_b(W)=1$ for one level, $q_\delta=\hat g$ for every $\delta$ and the
tilted mean is the natural course at that row. `IncrementalSupport.degenerate_share` reports the
share of rows with $\max_b\hat g_b(W)\ge 1-10^{-6}$, and an estimated mechanism raises a
`PositivityWarning` above 5%.

**The remainder is exact.** Let $\hat m$ and $\hat D$ be the tilted mean and normaliser at the
fitted nuisances, and $m_0$ and $D_0$ the values at the truth. Then

$$
R=E_0\!\left[(\hat m-m_0)\,\frac{\hat D-D_0}{\hat D}\right],
\qquad \hat D-D_0=\sum_b \delta_b(\hat g_b-g_{0b}).
$$

Every term of $R$ carries $(\hat g-g_0)$. Hence $R$ is zero when $\hat g=g_0$. No term is linear
in the error of one nuisance alone, so the construction exposes no linear remainder. The interval
holds under $\|\hat g-g_0\|(\|\hat g-g_0\|+\|\hat Q-Q_0\|)=o_P(n^{-1/2})$ with the
$L_2(P_0)$ norm over the levels. `tests/unit/test_categorical_incremental_exact.py` checks $R$
against the closed form to $10^{-12}$.

**The mechanism fluctuation is a softmax.** With three or more levels the treatment-mechanism
submodel is $g_\epsilon(a)\propto \hat g(a)\exp\{\epsilon^\top H(a)\}$. The covariate of
tilt $r$ is $H_r(a,W)=\{\delta_{r,a}/D_{\delta_r}\}\{Q^*(a,W)-m_r(W)\}$, the coefficient of level
$a$ in the mechanism score. The weighted log-likelihood is concave in $\epsilon$. A damped Newton
step with backtracking solves it and keeps every row on the simplex. Two levels keep the logistic
submodel and Kennedy's arithmetic bit for bit, with $\delta=\delta_1/\delta_0$. This is the binary
surface rule in [the architecture invariants](../architecture-invariants.md).

**Evidence class.** The estimator is validated by Python property evidence: exact-law checks of
the estimate, the curve and the remainder, deliberate-mutation controls, and the registered study
[categorical incremental policies](method-evidence/categorical-incremental.md). The rows `T35` match a three-level treatment with a continuous outcome, complete data, no weights and independent units, in sample or cross-fitted, and cross-fitted with a declared mechanism or with `strata=` (`_categorical_point_rows` in `src/cleverly/_support_families/_tmle.py`). The study fitted saturated learners, in sample and at five folds, and the rows match any learner, and a cross-fitted fit on [five folds or more](cv-tmle.md#the-fold-count-in-the-support-label), for tilts whose largest level factor is at most 4 times the smallest. A categorical fit outside
those rows has the support label `experimental`. No external comparator exists for the categorical
tilt. The [more contacts and more service time example](../examples/schedules-and-intensity.ipynb)
fits two tilts of a three-level schedule with parametric learners, in sample.

`tests/unit/test_categorical_incremental_compositions.py` checks four compositions against
identities. Integer weights equal row duplication. Singleton clusters equal the iid fit, and
clusters of four give the cluster standard error written longhand. Five exact copies of the sample
as five folds give the exact cross-fitted fit. A bootstrap replicate equals the fit on the
resampled rows. The mutation controls clear a margin of $10^{-4}$, except one that rescales the
rows of $g^*$, which clears $10^{-5}$ because it leaves the estimate unchanged.

**This is the one axis that targets the treatment mechanism.** The intervention is a functional of
$P$, so the efficient influence function carries a term for the pathwise derivative through $g$.
For binary treatment it is:

$$
D = \frac{\delta A + 1 - A}{D_\delta}\{Y-Q(A,W)\}
  + \frac{\delta\{Q(1,W)-Q(0,W)\}}{D_\delta^2}(A-g)
  + m(W) - \psi(\delta).
$$

The middle term lives in the tangent space of the treatment mechanism, so no fluctuation of $Q$
reaches it. The mechanism therefore gets a submodel of its own whose score is exactly that
term. The submodel is logistic for two levels and a softmax for more. Each covariate reads the other's fitted value, so the two alternate. The alternation is
coordinate ascent on one joint likelihood, because the outcome and treatment quasi-likelihoods are
separate factors, so the joint value never decreases. `score_check()` reports two rows for such a
fit rather than one.

Under a declared `stopping=` rule the outer exit judges the outcome equation by the rule ratio.
The mechanism equation keeps `tol`. [Stopping rules](#stopping-rules-step-bound-and-best-iterate)
gives the exit. A `treatment_adjustment=` declaration is refused beside `incremental=`. The shift
is a function of the fitted propensity score. A mechanism on a subset would define the shift on
that subset, and that changes the estimand.

**It is the only estimand here that is not doubly robust.** Because $g$ appears in the estimand,
every term of the second-order remainder carries $(\hat g - g_0)$ as a factor. A consistent
mechanism kills the remainder whatever $Q$ does. A consistent $Q$ does not, and no accuracy in it
can. Read the interval as conditional on $g$ being right, which is why `diagnostics.support()`
matters more here than elsewhere. There is no doubly-robust fallback.

With `delta=` the guarantee *tightens* rather than weakening: $\hat g$ right **and** one of
$\hat\pi$, $Q$ right, because the squared mechanism-error term is free of $\pi$ and survives
everything else.

With `strata=`, the outcome and mechanism equations each take one block per stratum, so each
stratum's mechanism is tilted along its own covariate. A stratum that holds no row of some arm
refuses before any learner, because its mechanism equation may then have no finite root. The root is
missing only if some direction separates: every observed level maximises the covariate in its row.
That condition depends on the fitted outcome regression, so the guard reads the data alone and is
conservative, as the binary guard is.

Kennedy (2019),
arXiv v3, Section 6, lists "how mean outcomes under different interventions vary with covariates" as future
work. That is a conditional curve in the covariates. A fixed finite partition is the marginal
result applied inside each stratum, so the passage records no objection to it.
`tests/unit/test_stratified_incremental_exact.py` checks each stratum curve against Theorem 2.

Kennedy (2019) is the primary theory reference. Implementation:
[`interventions/incremental.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/interventions/incremental.py)
and
[`fluctuation/mechanism.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/fluctuation/mechanism.py).

### Support reports

Arm positivity, regime support, shift support, and incremental support answer four different
questions. The intervention classes therefore expose distinct reports rather than reducing every
overlap question to one propensity histogram.

The regime support table reads two mechanisms. `min probability`, `max ratio` and `effective n`
read the treatment mechanism before truncation, which is what the data support. `score load` reads
the clever covariate of the targeting step, which divides by the truncated mechanism. A note under
the table states both facts. A bound that binds makes the two counts differ.
`TestTheSupportTableStatesEachColumnsBasis` in `tests/unit/test_summary_and_message_accuracy.py`
checks each count against its own mechanism at such a bound.

## Memory

For a working model (`msm=`), full-refit bootstrap memory includes the workspace of
concurrent refits and the records the parent keeps for all replicates. Before the margin,
each replicate adds 1,024 bytes for its seed and containers, 320 bytes per
coefficient for values, pairs and arrays, and the size of the reported coefficient names across strata.
The parent also reserves 8 KiB once for the design and collection. Cluster resampling
keeps one 8-byte index per original row plus an array header and a tuple slot per
cluster. Independent row resampling keeps no index arrays between draws.

A point-treatment `TMLE` fit predicts the peak memory of its arrays before any learner, and
refuses a fit whose prediction exceeds its budget with `PointMemoryError`
(`cleverly.estimators._memory`), a `MethodConfigurationError` with code `invalid_declaration`. The
budget is `max_memory_bytes=`, or the memory available when the fit starts if it is `None`; where
the platform reports none, as on macOS, nothing is checked. The prediction counts the arrays the
fit holds. A learner's own working memory, the default learner library's included, is not
counted, so a fit that passes can still run out of memory.

The check runs once, in the outer `fit`, after every configuration refusal and the fold draw and
before the first learner. A refit, a bootstrap replicate, a cluster-jackknife or replicate-weight
refit, a refuter's or a learner check's refit and the replay slot of `assessment.replayability`
never run it, so no refusal can turn into a failed refit. The targeting curve's own ATE fit does
not run it either: the curve's `max_memory_bytes=` sets that diagnostic's budget, and its own
check reads it. For a conditional contrast the check evaluates the basis and checks its rank
before comparing the budget. The budget cannot prevent this first allocation. The check
draws no random number. `planned_fits` shows the prediction without enforcing the budget.

### What the prediction counts

With $D = 8nw$ the bytes of one design of $n$ rows and $w$ columns (the wider of the outcome
design $[A \mid (Z) \mid W]$ and the treatment-mechanism covariates), $r$ the rows of the largest
training fold ($n(F-1)/F$ with $F$ folds, $n$ in sample or with clusters, whose folds are unequal),
$k = \min(j, F)$ the fold fits running at once on $j$ workers (1 in sample), and $c$ the kept
vectors of $n$ doubles (twice each predicted key, three times each reported estimate, per draw,
plus 16, and for $p$ coefficients of a marginal structural model on $q$ terms
$3p + \lceil p(q+1)/2 \rceil + 2p + 5\lceil p/q \rceil$ more, with $p(q+1)$ in place of its half with
clusters, for the design, both curves, the record of the rows that decide each coefficient, and the
loadings, weights, outcomes and residuals of the [rows that show an
outcome](inference.md#rows-of-one-outcome-value)), the prediction is $\text{MARGIN}$ times the largest phase less $m$, plus $m$:

| phase | bytes |
| --- | --- |
| nuisance fits | $h D + 8 k r w + s + \omega + 8nc + m$ |
| simultaneous band | $\text{band} + 8nc + m$ |
| bootstrap | $\min(j, B)(D + 8 k r w) + \omega + 8nc + m + H + B L$ |
| cluster jackknife, replicate refits | $\min(j, G)(D + 8 r w) + \omega + 8nc + m$ over $G$ clusters or weight columns |
| treatment mechanism (a continuous dose) | $\max(k M, \rho + 2K_d + K_r) + (R - 1) K + s + \omega + 8nc$ |

Here $L$ is the per-replicate storage and $H$ the shared design allowance for a working model, both zero otherwise.

On a continuous dose the treatment mechanism has a phase of its own, and the other phases change
with it (X142 part 3). $M$ is the largest single fold fit of the mechanism over every draw's
folds. On the binned density's route it is the fold's hazard table on the grid the fit reads (the
compressed sparse build with a `liblinear` learner), its four record vectors (five with
clusters), the covariate gather the table is filled from, one fill block's gather, and the
fit's output bin probabilities of $n$ rows over the grid (allocated before the fold loop, so $k$
concurrent folds count it $k$ times where it is held once). On the
classifier ratio's route it is one branch's stacked design, $2r(t + S + p)$ doubles with $t$ the
dose and its atom columns and $S$ every step column of the branch, its three record vectors, one
block of the history gather, and the dose and step blocks the fit keeps referenced, counted twice.
$\rho$ is the knot reading that follows the density's fold loop, about 30 blocks of at most
500,000 entries; $K_d = 24 n B$ bytes is what one draw's density of $B$ bins keeps; $K_r = 8 n b^2$
is one draw's ratios over $b$ branches, which the policy set keeps on either route. With $K = K_d + K_r$ and $R$ draws, $R K$ joins the
nuisance and band phases, a bootstrap replicate holds $D + \max(8 k r w + K, \max(k M, \rho + 2K_d
+ K_r))$ and a jackknife or replicate refit $D + \max(8 r w + K, \max(M, \rho + 2K_d + K_r))$,
each beside the outer $R K$. The mechanism phase holds no array of the current draw's MSM: the
fit builds the MSM's by-row arrays after the treatment mechanism, once every refusal of the
working model has run on the declaration (`MSMSet.precheck`, which reads the observed dose and
every coarse node one at a time and fits nothing; a failure only at a node of the doubled rule is
raised after the mechanism). So
the margin multiplies all of it, and the $R - 1$ earlier draws' MSM arrays are added to it
unmargined. A learner's copies of the table or stack are not counted: a Super Learner's inner folds
gather their training rows, and can add about one table more.

$h$ is 1 while a whole $[A, W]$ mechanism design is live (`delta=` or an intermediate), else 0. A
missing treatment's mechanism reads $W$ alone, so it holds none. With a process backend and
$k > 1$, $s$ is the designs joblib memory-maps to the workers (one, three with a held design). No
process-tree record covers a parallel fit with a missing treatment, whose shared copies are
counted as one design.

$\omega = (j - v) \cdot \text{WORKER\_BYTES} + \text{HELPER\_BYTES}$ is the started workers
(240 and 64 MiB, the longitudinal guard's measured constants). loky starts all $j$ workers on the
first parallel call, whatever the number of tasks, so the term counts $j$ and not $k$. The $v$
workers already alive in loky's reusable executor are outside the available memory already, so
they are not counted again, and neither is the helper while they run. Both $s$ and $\omega$ are 0
under `joblib.parallel_config(backend="threading")`.

Outside conditional contrasts the band is the multiplier buffer, twice `block x n` doubles (about 64 MiB from 16,000 to a
million rows), counted whenever the fit may build a band. $m$ is a continuous-dose MSM's quadrature arrays
([memory](msm-projections.md#the-algorithm-as-implemented)) times the draws and the bootstrap
replicates running at once, added to every phase because the fit keeps them to the end. It is an
upper bound of its own (it counts the held arrays and one 64 MiB row tile above them), so the margin
does not multiply it.
A controlled direct effect that shares its nuisances across levels counts both levels' estimates.

**Conditional contrasts.** The forecast uses the resolved basis width $p$ for coefficient
storage and counts the target itself once per stratum and level in the generic vectors.
Each draw keeps one $n \times p$ design across intermediate levels. With leverage correction,
each reported block adds two curves per coefficient and a $p \times p$ matrix of coefficient
directions. Each row in the block stores the smaller of two factors of length $p$ and
the $p(p+1)/2$ entries of a triangle. A clustered fit also keeps one triangle per cluster.
Without replicate weights, a cluster count that rules out inference leaves just one
curve per coefficient and no such record.

With linearized replicate weights, the fit keeps the correction even when the cluster
count alone would rule out inference. Each block of $G$ sampling units and $R$ replicate
columns keeps a factor of size $G \times \min(G,R)$, $G$ weights and three $p \times p$
matrices. Each of the two score pieces also keeps a unit code and three $p \times p$
matrices per unit. For a marginal difference, the first piece counts a unit once per
stratum it enters. A marginal log ratio counts it once across all strata.

The check allows for gathering the replicate columns, centring the unit means and
transforming the score matrices. A stratum also copies its rows of the replicate weights.
The fit reads one coefficient at a time to find its degrees of freedom. The check
compares that workspace with the space needed to build the correction.

The check compares basis construction and rank testing, fold fits, targeting, blocked
coefficient solves, leverage correction, bands and concurrent refits. It includes earlier
draws and levels while the next one runs.

For each baseline stratum, targeting builds one observed matrix and one matrix per
treatment arm, each with $n$ rows and $p$ columns. The original matrices, their scaled
copies and the combined matrices coexist with the marginal model. A log ratio can also
keep the previous combined matrices and the designs on each stratum's rows. Without strata,
a log ratio keeps the previous observed and treatment-arm matrices while it builds
the next set.

The correction packs whole clusters into blocks. The row arrays depend on the number
of rows in a block. The variance and pull sums need one matrix per cluster in that
block, split by targeting group. The matrix roots use one group at a time and can
overlap the previous group's roots and maps.

After those blocks are released, the [bound across contrasts](inference.md#leverage-of-a-projection-coefficient)
needs the first-order curve, the mixture, covariance matrices and a symmetric eigenvalue
solve. The memory check counts this peak separately, including the workspace for cluster
totals or replicate deviations.

A cluster bootstrap draws $J$ clusters with replacement from the $J$ observed clusters.
Let $m_j$ be their sizes, $M$ the largest size and $S$ the row count of one sample.
For any $a>0$, the Chernoff bound gives
$P(S \ge t) \le e^{-at} (J^{-1} \sum_j e^{a m_j})^J$.

Let $B$ count the requested replicates across all intermediate levels.
Repeats and baseline strata share each sample. For $a=10^{k/12-3}/M$ with
$k=0,\ldots,60$, the check takes the smallest value of
$(\log(10^6 B) + J \log(J^{-1} \sum_j e^{a m_j}))/a$.
It rounds up to whole rows and caps the count at $JM$.
The chance that any sample exceeds this count is at most $10^{-6}$.

Each active worker uses this row count for the sample, training arrays and projection.
The check draws no samples. Row resampling keeps $n$ rows.

A band spans the coefficients and strata of one level. Repeated fits build bands in
sequence. Normal multipliers use the covariance and
Gaussian draws. Mammen and Rademacher multipliers use a block of draws over rows or clusters
and temporary arrays for generating and scoring them. A disabled band costs nothing.

With replicate weights, the fit skips the automatic band because the estimates use a
$t$ reference. The check excludes a separate call to `simultaneous_bands()` after fitting.

A complete log-ratio projection that may use declared assignment probabilities reserves
$8[12n+12p^2+3\min(n,4096)p+2na]$ more bytes per concurrent fit for $p$ terms and $a$
arms. The check precedes truncation and uses the resampled row bound for bootstrap workers.
For [known assignment](conditional-effects.md#known-assignment-probabilities-for-log-ratios),
`TargetContext.ratio_inverse` carries the inverse probability of the received arm on
positive-weight rows in the pair and zero elsewhere. Each fold or stratum reads its slice.

The same 1.35 margin applies to the largest phase. These projection estimates have no
calibrated upper ratio to observed memory. A band reserved before fitting can turn out
to be unavailable once the fit checks individual coefficients.

`MARGIN` = 1.35, the longitudinal guard's ratio of the cold resident set to the traced peak, which
covers every reading below. `FACTOR` = 2.0, the largest margined prediction over a reading rounded
up to a quarter (every reading but the two narrow classifier records named below), is the
over-prediction the refusal states; a continuous-dose MSM's term keeps
its own bound of 1.7. A fit under about 100 MiB whose band the fit skips, such as a clustered fit with a Student t reference, is over-predicted by more,
because the band is counted. `tests/diagnostics/x136_point_memory/generate.py` reads both
constants off the readings, and `tests/unit/test_point_memory_guard.py` checks them, retraces the
bound cells, pins hand-computed predictions and shows that dropping the held design, the training
rows, the concurrent folds, the band, the shared copies, or any term of the treatment mechanism
(its concurrent fits, the knot reading, the kept density or ratios, the earlier draws' kept terms)
breaks a prediction or a bound. On a continuous dose it also checks the counted table and stack
against the ones the fit builds, byte for byte.

### The calibration

The records are the X136 A4 harness cells (route `point_tmle`, binary treatment and outcome, ten
folds, 100 covariates encoded to 356 columns, a five-column logistic learner L0), copied to
`tests/diagnostics/x136_point_memory/records.json`. A cell's peak is its largest fit-stage reading
above the prepared data: the resident set at `n_jobs=1`, the proportional set over the process
tree at `n_jobs > 1`.

| cell | peak | prediction / peak |
| --- | ---: | ---: |
| n = 30,000, `n_jobs=1` | 75.7 MiB | 1.43 |
| n = 100,000, `n_jobs=1` (two records) | 286.1, 290.1 MiB | 1.26, 1.24 |
| n = 300,000, `n_jobs=1` | 770.9 MiB | 1.40 |
| n = 100,000, `n_jobs=2` | 1,211.9 MiB | 1.48 |
| n = 100,000, `n_jobs=4` | 2,103.2 MiB | 1.47 |
| n = 300,000, `n_jobs=4` | 4,558.8 MiB | 1.43 |
| n = 100,000, `delta=`, `n_jobs=1` | 554.4 MiB | 1.32 |
| n = 100,000, `delta=`, `n_jobs=4` | 2,351.1 MiB | 1.79 |
| n = 100,000, four bootstrap replicates, `n_jobs=4` | 6,823.0 MiB | 1.20 |
| n = 100,000, CatBoost (L1), `n_jobs=1` | 516.7 MiB | 0.70 |

The CatBoost cell is reported, not fitted: its own working memory is a learner's, which the guard
does not count. It reads 0.70 of the prediction, so no allowance was added for a learner (one would
be added above a ratio of 2).

The continuous-dose records (X142 part 3, route `point_mtp_route.py` beside A4's, the same law
with a normal dose, two `Shift` policies, L0 learners, no band) are:

| cell | peak | prediction / peak |
| --- | ---: | ---: |
| density, 10 bins, 3 folds: n = 30,000, 100,000 at 356 columns | 856.4, 2,661.4 MiB | 1.39, 1.43 |
| density, 10 bins: n = 30,000 and 100,000 at 11 columns, 30,000 at 72 | 113.0, 363.6, 172.3 MiB | 1.86, 1.19, 1.81 |
| density, 10 bins: n = 300,000 at 72 columns | 2,512.5 MiB | 1.32 |
| density, default bins (28 hazards), 10 folds, n = 30,000 | 5,443.5 MiB | 1.34 |
| density, n = 50,000, `n_jobs=3` | 3,731.1 MiB | 1.79 |
| density, two bootstrap replicates, `n_jobs=2`, n = 30,000 | 3,082.2 MiB | 1.86 |
| continuous-dose MSM alone, n = 30,000 | 1,036.9 MiB | 1.15 |
| classifier, 10 folds: n = 30,000, 100,000, 300,000 at 356 columns | 175.8, 584.5, 1,649.5 MiB | 1.47, 1.30, 1.33 |
| classifier, n = 100,000, `n_jobs=4` | 3,168.4 MiB | 1.48 |
| classifier, n = 30,000 at 11 and 72 columns | 7.1, 8.7 MiB | 3.68, 8.89 |
| density, the default library, n = 5,000 at 11 columns | 69.5 MiB | 0.59 |

The two narrow classifier records lie under their predictions but are too small for a resident set
to bound from above: at 7 and 9 MiB it mostly reuses pages the data build freed. The generator
names them (`LOWER_ONLY`) so they do not set `FACTOR`, and the traced classifier cell covers that
shape. The default-library record is
reported, not checked: its Super Learner's inner folds gather a second copy of each table, the
learner's own memory, which the guard does not count (the prediction says so on a continuous
dose). The 300,000-row density cell runs at 72 columns and the parallel one at 50,000 rows, because
at 356 columns the density's own check refuses a 12 GiB table on a 15 GB machine.

The traced cells are `tracemalloc` peaks at 10,000 rows on this
library's own fit. At 400 columns with no band, a binary fit, three arms, in sample, `delta=`, an
intermediate, `repeats=2`, baseline strata, clusters, two bootstrap replicates, two static
`interventions=`, a linear effect modification and an in-sample missing treatment read 1.08 to
1.46 of the prediction. A 10-column fit whose band sets its peak reads 1.65
(`tests/diagnostics/x136_point_memory/traced.json`). At 20,000 rows a continuous dose under two
shifts with three folds reads 1.35 (100 covariates) and 1.74 (5) on the density with 10 bins, and
1.43 and 1.34 on the classifier. No cell traces a parallel fit, whose workers
`tracemalloc` cannot see. The process-tree records cover it, `delta=` with four workers among them,
and an intermediate holds the same design and shared copies as `delta=`.

### What the check does not cover

| fit | the check |
| --- | --- |
| `TMLE` on a scalar binary or categorical treatment, with or without cross-fitting, repeats, fold targeting, strata, clusters, `delta=`, a missing treatment, an intermediate, `interventions=`, `policies=`, effect modification, a bootstrap or a jackknife | runs |
| `TMLE` on a continuous treatment with fixed policies (a `Shift`, a `Scale`, a piecewise map) on either ratio route, or a continuous-dose MSM | runs, with the mechanism phase above. The binned density also keeps its own check of its long table, which covers nested and refit density fits and reads the memory available now, not `max_memory_bytes=` |
| `TMLE` on a continuous treatment with a tuned value or a `FittedPolicy`, or with `dose_atoms=` on the density route | does not run; an explicit `max_memory_bytes=` is refused by name. The tuners' fits and per-fold maps, and the mixed density's atom model, are not counted. On the classifier route the atoms are dose columns of the stack, which is counted |
| `TMLE` on a vector treatment, with `learned_rule=` (and so a natural course), or on a two-phase or case-control sample | does not run; an explicit `max_memory_bytes=` is refused by name |
| `RieszTMLE` | runs. A direct representer adds its own phase, with its own margin ([Riesz memory](riesz-tmle.md#memory)); an analytic one runs the point model alone, so a fit with no `max_memory_bytes=` is checked against the memory available |
| `CTMLE`, `DRTMLE`, `AdaptiveIPTW`, the EP learner | does not run; an explicit `max_memory_bytes=` is refused. Each builds whole designs the model does not count, and no calibration cell measured `DRTMLE` |
| `DoseResponseTMLE`, mediation | keep their own guards, unchanged |

Some hosts report less available memory than an allocation could reclaim (a ZFS cache, for
example); pass `max_memory_bytes=` there. A tuned value or a fitted policy is resolved per fold
after the check, and such a fit runs no check, so "No learner was fitted" holds whenever the check
refuses.

## Validation issues special to this method

The generic instruments are described in
[sensitivity and validation methods](validation-methods.md#how-the-library-certifies-itself). Five
things about *this* method are not generic.

**The learner checks include the history test.** On a point `TMLE`, `CTMLE` or `DRTMLE` fit,
`result.diagnostics.learners()` with its default checks runs the history test of each estimated
binary mechanism (the propensity, and missingness or an intermediate where the fit has one) given
its declared covariates; on `CTMLE` the selected propensity is read with numbers only. On a
two-phase or case-control sample the share refits thin within the design's strata
([learner checks on the remaining families](validation-methods.md#refutation-operations)). On the law of the
[families study](method-evidence/learner-assessment-families.md) at $n = 1000$ with six covariates, the test flagged a propensity fitted
without one covariate it depends on in all 200 data sets, where the calibration slope flagged 1%.

**Two arms cannot distinguish arm-keyed code from two-column code.** A law with three arms can, and
its labels sort into a different order than they were written in, so a helper that equates an arm
code with an arm position fails rather than passes. Every multi-arm claim is made on that law.

**Two static regimes cannot distinguish mixing over the arms from picking a column.** The regime
oracle therefore carries three kinds of regime: a static one, a rule that depends on $W$, and a
stochastic one that is degenerate nowhere.

**A cap above the largest dose never exercises the shift's boundary indicator.** A unit can only
have been shifted *to* dose $a$ if the shift from $a-\delta$ was not itself held back, so the
covariate carries a further indicator. The shift law therefore has two caps, and the tight one is
what caught that indicator missing.

**A Gateaux check on an exact law cannot see a mechanism read at the wrong dose.** At the truth
$\epsilon$ is zero, so the reported curve reads the observed block and the untargeted $Q$, and no
counterfactual block is read at all. That mutation is pinned structurally in
`tests/unit/test_shift_submodel.py` and behaviourally at nonzero $\epsilon$ in
`tests/unit/test_shift_fit.py`. It was applied and seen to pass the Gateaux module first.

**The two halves of double robustness are not interchangeable when positivity is strained.** With
$Q$ right, the estimand is recovered by integrating a regression over the covariate distribution,
which needs no overlap at all. With only $g$ right, everything rests on inverse-propensity weights.
On a process with 11% of the population below $g=0.05$, that half stops delivering, at a measured
bias of $-0.13$ against $-0.01$ for the outcome half. That is the positivity premise failing rather
than a truncation artefact. `tests/e2e/test_double_robustness.py` runs both overlap regimes and
pins the asymmetry.

| where to read the evidence | what is there |
| --- | --- |
| [implementation validation grid](method-evidence/validation-grid.md) | the registered study row for ordinary point-treatment TMLE |
| [canonical point-treatment TMLE](method-evidence/canonical-point-treatment-tmle.md) | 34 accuracy tests, 17 comparator-backed paired comparisons against R `tmle3`, and 12 theory-property cells, test by test |
| [ordinary missing-outcome TMLE](method-evidence/ordinary-missing-outcome-tmle.md) | observational MAR truth tests, comparator-backed paired R `tmle` comparisons, and the three-nuisance robustness contract |
| [stacked arm-indexed missing-outcome CV-TMLE](method-evidence/stacked-arm-indexed-missing-outcome-cvtmle.md) | cross-fitted two-arm and three-arm MAR means and contrasts, comparator-backed paired R `tmle` comparisons, calibration, a simultaneous band, union-model cells, and overfitting controls |
| [controlled direct-effect TMLE](method-evidence/controlled-direct-effect-tmle.md) | both intermediate levels, comparator-backed paired recoded R `tmle` comparisons, four-nuisance robustness, exact efficiency, and a frozen native-result defect |
| [deterministic regimes](method-evidence/deterministic-point-treatment-regimes.md) | a dynamic rule and static reduction, comparator-backed against pinned R `lmtp`, with rule and targeting mutations |
| [known stochastic regimes](method-evidence/stochastic-point-treatment-regimes.md) | a comparator-free known-density study with stochastic-density and targeting controls |
| [continuous modified treatment policies](method-evidence/continuous-modified-treatment-policies.md) | natural, uncapped, and actively capped policies, comparator-backed against pinned R `lmtp`, with density-ratio and cap controls |
| [incremental interventions](method-evidence/incremental-propensity-interventions.md) | a treatment-mechanism-dependent curve, including its treatment-score control and a gated, comparator-backed R `npcausal` comparison |
| [the evidence manifest](evidence.md#the-table) | which oracle, Gateaux, remainder, and identity instruments each registered target has, and what none of them would see |

# Methods, learners, and cross-fitting

The default method is `"tmle"` except for [a trial with outside records](#a-trial-with-outside-records).
For that design, [adaptive TMLE](trial-with-external-data.md) (`"atmle"`) is the default
and the only available method.

Where you have a choice, the methods estimate the same quantity. Some search over treatment
models or give extra protection when one model is wrong. Find your data's shape among the
three headings below. The first two match the headings of the
[examples](../examples/index.md). Each lists the methods that fit it and links to where each one
is explained. The sections after them, from
[immutable configuration](#immutable-configuration) on, apply to every method.

`effect.available_methods()` lists every method for your question, with the reason for each one
that cannot fit. Check the `only` field for required settings. Try them with
`effect.planned_fits()` before fitting. For example, on clustered data, pass
`method=CollaborativeTMLEMethod(strategy="derivative")` if the list offers it.
The
[settings reference](settings.md) lists every option of each method object.

## One treatment, outcome measured once

| method object | `method=` name | what it is for | where to read |
| --- | --- | --- | --- |
| `TMLEMethod` | `"tmle"` | the default: TMLE, with the outcome model corrected by the treatment model | [why TMLE](../getting-started/quickstart.md#why-tmle-with-these-settings) |
| `CollaborativeTMLEMethod` | `"collaborative_tmle"` | let the data choose which covariates the treatment model uses | [collaborative TMLE](#collaborative-tmle) |
| `DRTMLEMethod` | `"drtmle"` | keep the interval valid when the outcome model or the treatment model, but not both, is wrong | [DR-TMLE](#dr-tmle) |
| `AdaptiveIPTWMethod` | `"adaptive_iptw"` | weight by the treatment model alone, adapted to the outcome | [adaptive-propensity IPTW](#adaptive-propensity-iptw) |
| `EPMethod` | `"ep"` | a conditional effect curve without choosing a basis | [efficient plug-in learner](#efficient-plug-in-learner) |
| `RieszTMLEMethod` | `"riesz_tmle"` | learn the weights of the correction directly, without a treatment model | [weights learned without a treatment model](capabilities.md#weights-learned-without-a-treatment-model) |

```python
from sklearn.linear_model import LinearRegression, LogisticRegression
from cleverly import CollaborativeTMLEMethod, DRTMLEMethod, ModelSpec

parametric = ModelSpec(
    outcome_learner=LinearRegression(),
    treatment_learner=LogisticRegression(max_iter=1000),
)

collaborative = effect.estimate(
    method=CollaborativeTMLEMethod(models=parametric, strategy="greedy"),
    random_state=3,
)
doubly_robust = effect.estimate(
    method=DRTMLEMethod(models=parametric),
    random_state=3,
)
```

Collaborative TMLE and DR-TMLE each fit more models than TMLE, and how many depends on the data.
Collaborative TMLE fits one treatment model for each candidate along its search. DR-TMLE refits
its reduced regressions on every round of its correction loop ([DR-TMLE](#dr-tmle)). The
cross-fitting folds and the size of the learner library multiply each of those fits. With the
default library the same data can take hours instead of seconds, so choose the learners for these
two methods yourself. A custom learner or splitter can prevent the automatic time warning,
even when another model uses the default library. The fit skips an extra plan that could
call your code. Collaborative TMLE still checks the plan it makes for its search. [Know what the default learners
cost](run-time-and-memory.md#know-what-the-default-learners-cost) explains how to budget learner time.

### Collaborative TMLE

Collaborative TMLE builds the treatment model step by step and keeps the candidate whose corrected
estimate fits the outcome best, so a covariate that predicts treatment but not the outcome can stay
out of it. `strategy=` chooses how collaborative TMLE builds and picks its candidate treatment models.

| strategy | what it selects | cost |
| --- | --- | --- |
| `"greedy"` (default) | adds, at each step, the covariate whose treatment model best improves the corrected fit | one treatment model per covariate tried at each step: $p'(p'+1)/2$ models per search branch over $p'$ encoded mechanism columns, about 1.6 million top-level fits at 100,000 rows and 100 covariates (355 encoded) |
| `"ordered"` | adds covariates in a fixed order, set by `preorder=` or `ordering=` | one treatment model per step |
| `"discrete"` | picks among adjustment sets you declare in `candidates=` | one treatment model per set |
| `"lasso"` | walks a lasso penalty grid, `lambdas=` | one lasso fit per penalty |
| `"learners"` | picks among treatment learners you declare, least to most flexible | one fit per learner |
| `"derivative"` | selects nothing; adds one extra term per option to the correction step, along the lasso penalty | one TMLE |
| `"oat"` | fits, for each option, a treatment model on that option's predicted outcome | one treatment model per option |

A search that plans more than 100,000 top-level treatment-learner fits raises a `CostWarning`
before its first learner, whatever the learners are. The warning states the count, as an upper
bound under `patience=`, and names cheaper strategies. `planned_fits()` gives the same count.

The selecting strategies (`"greedy"`, `"ordered"`, `"discrete"`, `"lasso"` and `"learners"`)
report no confidence interval, p-value or standard error, and each estimate keeps
`plugin_std_error` and `plugin_interval` as a diagnostic. `"derivative"` reports the ordinary
TMLE interval. `"oat"` reports none with flexible learners, and can report one when both models
are the parametric `ParametricOutcome` and `ParametricMechanism`. The
[inference status table](../technical-reference/inference.md) says which fit reports an interval and
why, and [collaborative TMLE](../technical-reference/collaborative-tmle.md) gives the reason for
each strategy.

`strategy="oat"` fits, for each arm, a treatment model on that arm's predicted outcome. It can
report an interval when the outcome learner is exactly `ParametricOutcome` and the treatment
learner exactly `ParametricMechanism`, both from `cleverly.learners`. The data must be complete,
with no strata and no clusters, and the outcome binary or continuous with declared `q_bounds`. The
fit may be in sample or cross-fitted with at most 20 folds of at least 30 rows each. It may have
three or more arms and fixed weights. A treatment with $K$ arms needs
`ParametricOutcome(arm_columns=K - 1)`.

The `CTMLE` estimator in `cleverly.estimators` also fits
the targets `ey_obs`, `par` and `paf` this way. `effect.estimate()` offers C-TMLE only for the ATE,
the arm means, the risk ratio and the odds ratio, and refuses it for PAR and PAF
([collaborative TMLE](../technical-reference/collaborative-tmle.md#parametric-per-arm-intervals)).

A fit outside these conditions, for example one with `split_plan=`, keeps its point estimates and
reports no interval. `cleverly.estimators.ctmle.per_arm_parametric_support(estimator, data)` names
the first condition that a configuration misses. Studies cover in-sample fits and five-fold
cross-fitted fits with two or three arms. Other fold counts, and four or more arms, print the
interval under the `experimental` label.
[Parametric per-arm intervals](../technical-reference/collaborative-tmle.md#parametric-per-arm-intervals)
gives each condition and the support table.

When outcome predictions are close together, `ParametricMechanism` can retry the fit after
centering and scaling their log odds. If you use the learner directly, call `predict` or
`predict_proba`. Multiplying by the printed coefficients can lose precision. See
[how the retry works](../technical-reference/nuisance-learners.md#parametric-learners-with-a-stacked-score).

#### C-TMLE0: a derivative covariate with an interval

`strategy="derivative"` fits one TMLE with an extra covariate for each arm. That covariate is the
derivative of the clever covariate along the lasso penalty. The strategy selects nothing, so it
reports the TMLE interval. Declare two penalties in `lambdas=`: the mechanism first, then its
partner. Omit `lambdas=` to choose the mechanism penalty by cross-validation.

The strategy fits both as L1-penalized logistic regressions, so a `treatment_learner` fits no
treatment mechanism and the fit warns. Leave it out of the `ModelSpec`.

```python
outcome_only = ModelSpec(outcome_learner=LinearRegression())
derivative = effect.estimate(
    method=CollaborativeTMLEMethod(
        models=outcome_only, strategy="derivative", lambdas=(0.02, 0.01)
    ),
    random_state=3,
)
print(derivative.extra["ctmle"].summary())
```

The summary prints the penalty pair of each training set. The default cross-fit has 10. The
[C-TMLE0 section](../technical-reference/collaborative-tmle.md#c-tmle0-the-derivative-covariate)
lists the other two sources of the pair and the refusals.

#### A lasso grid that starts at a cross-validated penalty

`strategy="lasso"` takes its penalties from `lambdas=`. To start the grid at a cross-validated
penalty, fit `LogisticRegressionCV` with an L1 penalty on standardized covariates. Then convert its
`C` with `lambda = 1 / (C n)`. Use the `saga` solver. The `liblinear` solver penalizes the
intercept, and the lasso candidates do not. Every candidate is a lasso fit, so this example reuses
`outcome_only` and passes no `treatment_learner`.

`l1_ratios=(1.0,)` selects the L1 penalty in scikit-learn 1.8 and later. `cleverly` requires
scikit-learn 1.8 or later. Earlier releases ignore `l1_ratios` without `penalty="elasticnet"` and
fit an L2 penalty. `use_legacy_attributes=False` makes `C_` one number.

```python
import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler

scaled = StandardScaler().fit_transform(frame[["W1", "W2", "W3"]])
search = LogisticRegressionCV(
    Cs=10,
    l1_ratios=(1.0,),
    solver="saga",
    scoring="neg_log_loss",
    max_iter=5000,
    use_legacy_attributes=False,
)
search.fit(scaled, frame["A"])
start = 1.0 / (search.C_ * len(frame))
lambdas = start * np.geomspace(1.0, 0.01, 6)
lasso = effect.estimate(
    method=CollaborativeTMLEMethod(models=outcome_only, strategy="lasso", lambdas=lambdas),
    random_state=3,
)
```

`StandardScaler` divides by the population standard deviation, as the lasso candidates do.
`tests/unit/test_ctmle_candidate_sequences.py::TestConfiguration::test_the_public_lambda_cv_recipe`
runs this recipe. It also checks that the search sets some coefficients to exactly 0, which an L2
search never does.

#### Declared learner candidates

`strategy="learners"` reads `treatment_candidates=` in the declared order, then appends
`treatment_learner` on every covariate. Order the candidates from the least to the most adaptive.
Each candidate must fit the treatment better than the candidate before it. The search tries the
candidates in this order, so an unordered list can stop the search before a confounder enters.

Nested candidates are the safest declaration. Make each candidate read the covariates of the
candidate before it, and add more. The table shows a declaration on the instrument law of
`tests/studies/ctmle_sequence_properties.py`, where `W1` is the confounder and `W2` the instrument.

| declaration | candidates, then the terminal | treatment loss |
| --- | --- | --- |
| nested | `W2`, then `W1` and `W2`, then every covariate | decreases, except for ties |
| not nested | `W2`, then `W1`, then every covariate | rises at the `W1` candidate |

The fit warns with a `UserWarning` when the treatment negative log likelihood of a candidate rises
by more than 1% above the candidate before it. The warning names each such candidate by its index
and label. The fit continues, because a nested candidate with an uninformative covariate can rise
by sampling noise under the propensity bounds. The 1% threshold separates the two cases on the
instrument law. There the nested terminal rises by about 0.2%, and the `W1` candidate by about 19%.
`CTMLESelection.treatment_risk_increases` holds the same indices.
`tests/unit/test_ctmle_candidate_sequences.py::TestLearners` checks the warning.

### DR-TMLE

Keep the default cross-fitting to train the extra models separately for each fold.
If you turn it off or pool predictions across folds, a flexible extra model can
[change the result](../technical-reference/dr-tmle/index.md#which-guard-runs).
With known treatment probabilities the fit then uses ordinary TMLE. With estimated
probabilities the interval may be too short. Both fits warn you.

`DRTMLEMethod` solves extra equations beside the one TMLE solves. They are meant to keep the
interval valid when one of the two models is wrong, under conditions on the models that a fit
cannot check ([DR-TMLE](../technical-reference/dr-tmle/index.md) states them). For guarded arm means the fit repeats the reduced regressions on the
current outcome and treatment predictions at each round. A projection uses one pass.

On a cross-fitted fit each fold refits its own reduced regressions so that the fold's own data never
reach them (`reduced_crossfit="foldwise"`, the default).
[Reduced-regression cross-fitting](../technical-reference/dr-tmle/targeting.md#reduced-regression-cross-fitting)
states the fold rule. With two sampling units per stratum in balanced repeated
replication, leaving out two folds leaves no training rows. Adding rows within those
units cannot help. With `reduced_crossfit="pooled"`, a fold can influence the
predictions used to train its own reduced regressions.

`DRTMLEMethod` takes `guard=` (which extra equations to solve), `reduction=`, `update_order=` and
`randomized=`. Leave `update_order=` and `max_outer=` at their defaults for a projection.
Choose learners for its reduced regressions
([doubly-robust inference](../technical-reference/dr-tmle/index.md)).

### Adaptive-propensity IPTW

`AdaptiveIPTWMethod` selects the adaptive-propensity IPTW estimator for a point-treatment
functional: it weights each row by its fitted chance of treatment, with that chance adapted to
the outcome, and fits no outcome regression. Its `reduced_outcome_learner` fits the regression of
the outcome on the fitted propensity, and it falls back to `models.outcome_learner`. The estimator
reports a point estimate for every supported fit.

A standard error, an interval and a p-value need a known treatment mechanism: the design declares
`treatment_probabilities=`, and no outcome or treatment value is missing. Other fits keep their
point estimates and report no interval, with the status `estimated_mechanism_plugin` in most
cases.
[When an interval is reported](../technical-reference/adaptive-iptw.md#when-an-interval-is-reported)
states the rule and the reason. The [randomized pilot](../examples/randomized-pilot.ipynb) example
fits it with recorded chances.

A cross-fitted fit refits each estimated mechanism once for each unordered pair of folds, so
`n_folds=10` adds 45 fits per estimated factor. With the default learner library, a fit takes
about 20 minutes at 3,000 rows and five covariates with a binary outcome on one core.
`effect.planned_fits(method=...)` states the count before the fit, so pass explicit learners when
the cost matters. Fitting in sample (`cross_fit=False`) is faster too, but with a flexible learner such as the default library its interval reads
`experimental`.

```python
from cleverly import AdaptiveIPTWMethod

adaptive = effect.estimate(
    method=AdaptiveIPTWMethod(models=parametric),
    random_state=3,
)
print(adaptive.inference_status)
```

This fit estimates the mechanism, so it prints `estimated_mechanism_plugin`. `form="targeted"`
or `"one_step"` chooses a targeted or a one-step correction
([adaptive-propensity IPTW](../technical-reference/adaptive-iptw.md)).

### Efficient plug-in learner

`EPMethod` selects the efficient plug-in learner of a conditional effect curve, for a
`ConditionalContrast` only: it fits the curve with a flexible model after correcting the data it
learns from, so you do not choose the curve's shape. It fits the nuisances out of fold and fits no fluctuation, so it
refuses `cross_fit=False`, `repeats` above 1, `cv_evaluation=True` and every targeting setting
except the bounds
([conditional effects refusals](../technical-reference/conditional-effects.md)). It reports no
interval. `EPMethod(sieve=..., final_learner=...)` sets the
smooth functions the correction uses and the model of the last step: a regressor for a
difference, or a classifier that accepts row weights for a log ratio.
[Conditional effects](conditional-effects.md#fit-the-effect-without-choosing-a-basis) shows the
workflow.

## Repeated treatments, or time until an event

| method object | `method=` name | what it is for | where to read |
| --- | --- | --- | --- |
| `TMLEMethod` | `"tmle"` | the default: longitudinal TMLE for treatments over time, and the risk-curve fits | [longitudinal TMLE](longitudinal-estimators.md#longitudinal-tmle-the-default), [risks at set check times](survival.md) |
| `CollaborativeTMLEMethod` | `"collaborative_tmle"` | a risk curve with the treatment and censoring models built one covariate at a time | [collaborative TMLE of a risk curve](#collaborative-tmle-of-a-risk-curve) |
| `DRTMLEMethod` | `"drtmle"` | a risk curve whose interval holds when the event model, or the treatment and censoring models, are wrong | [keep the interval when one set of models is wrong](survival-fitting.md#keep-the-interval-when-one-set-of-models-is-wrong) |
| `SDRMethod` | `"sdr"` | the sequentially doubly robust estimator over time | [sequentially doubly robust estimator](#sequentially-doubly-robust-estimator) |
| `IPSIMethod` | `"ipsi"` | an incremental change in the odds of treatment over time | [incremental estimator](#incremental-estimator) |
| `GComputationMethod` | `"gcomp"` | sequential g-computation over time, a reference estimator | [report the sequential baselines](longitudinal-estimators.md#report-the-sequential-baselines) |
| `IPWMethod` | `"ipw"` | sequential inverse probability weighting over time, a reference estimator | [report the sequential baselines](longitudinal-estimators.md#report-the-sequential-baselines) |
| `ParametricGFormulaMethod` | `"parametric_gformula"` | the parametric g-formula over time | [simulate the parametric g-formula](longitudinal-estimators.md#simulate-the-parametric-g-formula) |
| `RieszTMLEMethod` | `"riesz_tmle"` | the mean of a fixed or rule-based plan over time, and the contrast of two, with the correction's weights learned directly | [weights learned without a treatment model](capabilities.md#weights-learned-without-a-treatment-model) |

The three reference estimators fit a longitudinal design or a time-to-event design on a grid of
check times, and a point-treatment fit refuses them. Over time, `CollaborativeTMLEMethod` and
`DRTMLEMethod` fit only an event outcome with one treatment at the start
([time-to-event outcomes](survival.md)). A fit on exact event times
(`TimeToEvent(grid="continuous")`) takes `TMLEMethod` only.

### Collaborative TMLE of a risk curve

`CollaborativeTMLEMethod` also fits a `TimeToEvent` design with a two-level treatment. For each
arm and time point it builds the treatment and censoring models (which predict who is treated and
who drops out) one covariate at a time. Each step adds the covariate whose model gives the best
penalized fit of the event data once the risk curve is updated to it, and cross-validation picks
how many steps to keep. It reports point estimates of the risk only. A
[simulation study](../technical-reference/method-evidence/survival-ctmle.md) measured those points
with a correct outcome model and `hazard_pooling="pooled"`; other settings are marked experimental
([time-to-event outcomes](../technical-reference/collaborative-tmle.md#time-to-event-outcomes)).

Through `CausalStudy` the starting outcome model is cross-fitted with 10 folds, the `CrossFitting`
default; `SurvivalCTMLE` called directly fits it on all rows (`n_folds=1`), as the source does. [Let
the data choose the treatment and censoring
models](survival-fitting.md#let-the-data-choose-the-treatment-and-censoring-models) says when it
helps, what the study found and what the search costs: it runs on one core, and its work grows
faster than the square of the covariate count and linearly in the time points, to days per time
point at 100,000 rows and 100 covariates. `planned_fits` counts and prices that work before the fit,
and a fit whose search would take more than an hour warns before it starts.

### Sequentially doubly robust estimator

`SDRMethod` selects the sequentially doubly robust estimator for a longitudinal functional. It
works backward through the time points like longitudinal TMLE, but stays consistent when, at each
time point, either the treatment model or the regression of that time point's transformed outcome
is consistent. A point-treatment functional lists it as unavailable. The estimator fits no fluctuation, so it
refuses a non-default `submodel_alpha`, `max_iter`, `tol`, `stopping`, `step_bound`, `step_search`
or `iterate`.

Its `pseudo_learner` fits a
transform that can leave $[0, 1]$, so give it a learner of a real-valued target, such as
`LinearRegression()`. The default is a regression Super Learner with no clip.
[The sequentially doubly robust estimator](../technical-reference/longitudinal-tmle.md#the-sequentially-doubly-robust-estimator)
states its contract, and
[fit the sequentially doubly robust estimator](longitudinal-estimators.md#fit-the-sequentially-doubly-robust-estimator)
walks through a fit.

### Incremental estimator

`IPSIMethod` selects the incremental estimator of Kennedy (2019) for `IncrementalMean` or
`IncrementalEffect` on a longitudinal design. A point-treatment functional lists it as
unavailable. It fits no fluctuation either, so it refuses the same settings. At a tilt
node the treatment mechanism defines the plan, and the estimator is not doubly robust. Give
`treatment_learner` a learner that can fit the mechanism at every node.
[Incremental interventions over time](../technical-reference/longitudinal-tmle.md#incremental-interventions-over-time) states
its contract, and
[estimate an incremental intervention over time](longitudinal-plans.md#estimate-an-incremental-intervention-over-time)
walks through a fit.

## A trial with outside records

`AdaptiveTMLEMethod` (`method="atmle"`) is the one method for a `TrialWithExternalData` design. It learns how the
external outcomes differ from the trial's with a lasso (a regression that drops unneeded terms) over covariate terms, and it removes that
difference. `form="cv"` (the default) selects those terms on the other folds. `form="pooled"`
selects them on every row and runs faster. Its interval is for the effect within the selected
model, so every result is labelled experimental, although a [simulation
study](../technical-reference/method-evidence/adaptive-tmle-trial.md) checks it. [A small trial with external data](trial-with-external-data.md)
walks through a fit and its options `working_basis=`, `source_learner=` and `force_arm=`, and the
[technical page](../technical-reference/adaptive-tmle.md) states what the interval covers.

## Immutable configuration

```python
from cleverly import CrossFitting, Inference, ModelSpec, Runtime, TMLEMethod, Targeting

method = TMLEMethod(
    models=ModelSpec(
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
    ),
    cross_fitting=CrossFitting(n_folds=5, learner_folds=3, repeats=1),
    targeting=Targeting(g_bounds="auto", algorithm="iterative"),
    inference=Inference(alpha=0.05, simultaneous=False),
    runtime=Runtime(random_state=3, n_jobs=1),
)
result = effect.estimate(method=method)
```

Keyword shortcuts such as `n_folds=`, `alpha=`, and `random_state=` normalize into these same
groups. A method object makes the normalized configuration serializable and reviewable. The
[settings reference](settings.md) lists every setting of each group with its keyword, its default
and the fits that use it.

For `RieszTMLEMethod`, use [`RieszTargeting`](settings.md#riesz-tmle) for the correction
step. The method rejects the `Targeting` object in the `TMLEMethod` example above.

The groups also hold settings that only some estimators read. `Inference` takes
`bootstrap_interval=`, `variance=`, `cluster_variance=` and, for `TMLE`,
`calibrate_propensity=` ([treatment groups with few effective
rows](inference.md#treatment-groups-with-few-effective-rows)). `Runtime` takes
`max_memory_bytes=`, the memory limit the fit checks before it fits anything. A fit with exact event
times also reads `ModelSpec(hazard_library=..., censoring_library=...)`, the candidate models for
each hazard, and `Targeting(norm=...)`, the size measure its update steps use. Each has a keyword
shortcut of the same name. When the chosen estimator cannot use a setting, the call stops before
fitting and says what is missing, instead of fitting without it.

Two settings of the exact-time
estimator stay off the method object: `restricted_horizons=`, which adds quantities to estimate
rather than changing how they are estimated, and `tilt=`, a test control. A study refuses both.
Declare restricted means on the plan comparison instead, as
`RegimeMean(..., restricted_horizons=(tau,))` or `RegimeContrast(..., restricted_horizons=(tau,))`;
the error names that call.
[Engine settings on a method object](../technical-reference/scope-and-refusals.md#engine-settings-on-a-method-object)
lists each refusal.

This example fits a binary outcome, so its `Targeting` declares no `q_bounds`. Read [Two fold layers](#two-fold-layers) below before you copy the shape onto a continuous
outcome, which needs its support declared there.

## Learner choices

Every nuisance slot takes an sklearn-compatible estimator object: any object with `fit`, `predict`
(or `predict_proba` for a probability) and `get_params` and `set_params`, whether or not it comes
from scikit-learn or derives from its `BaseEstimator`, screened (`screen_treatment=True`) or
not. cleverly copies the model once per fold with `sklearn.base.clone`, which reads `get_params`. Strings such as `"glm"` and `"default"` are
rejected so the configuration always identifies the actual model being fitted.

Your model receives a plain numeric array, not your data frame. Numeric covariates come first,
then each text or category column as 0/1 indicator columns, one per level except the first in
sorted order, and `study.data.covariate_names` lists the columns in that order. So a pipeline
step that picks columns, such as `ColumnTransformer`, picks them by position; one that picks them
by name is refused when you build the configuration. For the same reason, leave CatBoost's
`cat_features` unset: your categories arrive already as 0/1 columns
([what a learner receives](../technical-reference/nuisance-learners.md#what-a-learner-must-provide)).

For a binary treatment with unequal sampling weights, give TMLE a classifier whose `fit`
names `sample_weight`. If you use a pipeline, the weights reach its final classifier even
when you nest pipelines or ask the package to select covariates with `screen_treatment=True`.

Scikit-learn's metadata routing lets each step ask for the extra arguments it needs. With
routing on, tell the classifier to use weights and decide whether the scaler should use them
too. For an `effect` with a binary outcome and treatment, this example selects covariates
on each training fold, standardizes them without weights and fits a weighted classifier.

```python
from sklearn import config_context
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

with config_context(enable_metadata_routing=True):
    scale = StandardScaler().set_fit_request(sample_weight=False)
    model = LogisticRegression().set_fit_request(sample_weight=True)
    treatment = Pipeline([("scale", scale), ("classifier", Pipeline([("lr", model)]))])
    result = effect.estimate(
        outcome_learner=LogisticRegression(),
        treatment_learner=treatment,
        screen_treatment=True,
        min_retain=1,
    )
```

With routing off, omit both `set_fit_request` calls and the `config_context` block.
The scaler still uses unweighted means and variances.

When learners are omitted, cleverly constructs a task-appropriate `SuperLearner` over three
concrete sklearn candidates: histogram gradient boosting, a random forest, and lasso (`LassoCV`
for a mean regression or L1 logistic cross-validation for a probability). When the method
estimates a continuous dose's density ratio with a classifier, that ensemble also gets two
logistic regressions in the dose and its square, and its lasso keeps each person's rows in one
fold ([nuisance learners](../technical-reference/nuisance-learners.md#the-default-learner)). No
optional model package is imported. Install XGBoost or LightGBM yourself and pass its estimator object when that
is the model you want.

Construct an ensemble explicitly by passing model objects, optionally paired with report names:

```python
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from cleverly import SuperLearner

outcome_model = SuperLearner(
    library=[
        ("boost", HistGradientBoostingRegressor(random_state=3)),
        ("forest", RandomForestRegressor(n_jobs=1, random_state=3)),
        ("linear", LinearRegression()),
    ],
    n_folds=3,
    random_state=3,
)
```

The estimator clones each candidate before fitting. The objects supplied by the caller therefore
remain unfitted and can be reused in another method configuration. A result keeps
[its own copy of the learners](results-assessment.md#what-a-result-keeps), so a later change to
yours does not reach it. In a learner class of your own, let the constructor only store its
arguments, as scikit-learn requires: one that draws a random number gets another number in each
copy. A randomized candidate built without
a seed of its own, such as a forest with no `random_state`, takes the ensemble's `random_state` on
that clone, so a seeded ensemble fits the same way on every run.

The ensemble scores each candidate on rows it was not trained on, then chooses weights that are
non-negative and add up to one. For a mean regression it picks the weights with the smallest
out-of-fold squared error (`meta_learner="cc_ls"`), and for a probability the smallest
out-of-fold log loss (`"nnloglik"`). With a bounded outcome, that choice does about as well in
large samples as the best weighted mix of the candidates, so at least as well as the best single
one ([`SuperLearner`](../api/learners.md) gives the sources). `meta_learner="nnls"` reproduces
R's `method.NNLS`, which fits weights without the sum-to-one limit and rescales them afterwards.
It carries no such guarantee and can put all its weight on a much worse candidate.

Library size multiplies with both fold layers below, so it is the first thing to reach for when a
fit is slower than expected. The [choosing the prediction models](../examples/learner-choice.ipynb) example declares two
small libraries, reads their weights and risks, and shows what screening the treatment model's
columns can drop.

`cleverly` ships no neural-network learner. To use one, bring your own: any estimator with
scikit-learn's `fit` and `predict` (or `predict_proba`) methods works in any slot or inside a
`SuperLearner` library, including one that wraps a PyTorch model. Give it a seed so the fit
repeats, and fit with cross-fitting (the default: `cross_fit=True` on a point estimator, `n_folds`
of 2 or more on `LTMLE`). An in-sample fit, which trains and predicts on the same rows, has no
theory behind its interval when a learner as flexible as a network is in it
([choosing and checking learners](#choosing-and-checking-learners)).

With clusters (`id=`), the fit hands the cluster codes to each model whose `fit` accepts a
`groups` argument, so the model's own tuning folds keep a cluster together. A model that tunes
itself on folds of its own and cannot take the codes splits clusters in that tuning. Examples are
`LassoCV`, `RidgeCV`, `LogisticRegressionCV`, a grid search, or a boosted model that stops early on
a held-out part. The fit then warns with `UngroupedResamplingWarning` and names the model. The
estimate and its interval keep grouped folds, but the model's tuning is less reliable. Fix a penalty
yourself, or pass a `SuperLearner`, whose folds take the codes
([nuisance learners](../technical-reference/nuisance-learners.md#what-a-learner-must-provide)).

Outcome regressions need predictions on the outcome's mean scale. Binary treatment and censoring
mechanisms need probability predictions. Continuous treatment policies use a conditional density
model.

That model's treatment learner is fitted on one row per person and bin, so at many rows and many
columns that table can need more memory than the machine has. `PooledHazardLogistic` fits the same
logistic model as `LogisticRegression` on that table without building it, and its memory grows
with the data alone. It is opt-in; pass it as `treatment_learner=`. Inside a `SuperLearner` or a
pipeline it receives the table and saves nothing
([the table-free hazard learner](../technical-reference/nuisance-learners.md#the-table-free-hazard-learner)). `cleverly` validates learner task compatibility and sample-weight support. A
`SuperLearner` passed without `task=` takes the task of a classification slot, so in a
treatment slot it fits class probabilities at any number of arms.

A two-phase cohort has two more slots, read by the point TMLE alone: `sampling_learner`, a
classifier of who entered the measured subsample, and `phase_one_learner`, a regression on the
columns recorded for everyone. Both fit without observation weights, and the outcome and
treatment learners of a sampling design must accept them
([two-phase and case-control samples](data-design.md#two-phase-and-case-control-samples)).

A [mediation fit](mediation.md) reads six slots: `outcome_learner`, `treatment_learner`,
`intermediate_learner`, `mediated_treatment_learner`, `mediated_intermediate_learner` and
`pseudo_learner`, which must accept a real-valued target. An incremental mediation fit uses
`pseudo_learner` for four such regressions. You pick and validate each of them, `pseudo_learner`
included; that page says which checks the package runs on them.

## Choosing and checking learners

Choose [learners](#learner-choices) that can use your data and weights, then check how well
they fit your data. The default library is a starting point.

The package validates the method. Its simulation studies show that an estimator's interval covers
the truth when the outcome and treatment models are good enough. So a `supported` label says the
method passed its study for a fit set up like yours. It does not say that your learners are good
enough ([support label](reading-output.md#read-the-support-label)). The learner changes the label
only where the theory needs a property of the learner, such as a simple enough model when you fit
and predict on the same rows, or where no theory covers the setup, such as fewer than 40 clusters
([few clusters](../technical-reference/inference.md#few-clusters)).

"Good enough" has a precise meaning. The interval assumes that the errors of the outcome model and
the treatment model shrink fast enough that their product vanishes faster than one over the square
root of the number of rows. A flexible learner can get there when the true shapes are smooth or
simple enough for it and there are enough rows, and a main-terms regression gets there only when
its straight-line terms are the true shape. No check on
one data set proves the condition holds
([what the checks do not establish](../technical-reference/nuisance-learners.md#what-the-checks-do-not-establish)).

Cross-fitting is the default because it removes a second condition. A model fitted and scored on the
same rows can memorize them, and the interval then needs the model to come from a simple enough
family, which a forest or a boosted tree does not. With cross-fitting each row's prediction comes
from models that never saw it. With `cross_fit=False` and a flexible learner the estimate reads
`experimental`, its interval is still shown, and the reason says to cross-fit; a cross-fitted
continuous outcome then needs `q_bounds`.

A linear or logistic regression is simple enough only while it is narrow. In a fit without
cross-fitting, an outcome model with more than one column for every 50 rows also reads
`experimental`, because its interval can be too narrow. A model of a yes-or-no outcome also needs at
least 12.5 events for every column, or non-events if they are rarer: 200 events allow at most 16
columns, even with many thousands of rows. When the outcome is almost settled for most people and
uncertain for a few, cross-fit even inside both limits.

Columns count the treatment, dummy variables, product terms and spline
terms, also those a penalty shrinks to zero. Clusters and small treatment groups lower the number allowed
([in-sample width](../technical-reference/inference.md#width-of-an-in-sample-outcome-model)).
For a treatment decided more than once, both limits apply at each time point to the rows that still
follow the plan and are still observed ([how to count them](longitudinal-plans.md#count-the-rows-behind-each-plan)).

Past the limit, cross-fit, or choose fewer covariates before you look at the outcomes. A class of your own
that builds its own terms should state how many: define `cleverly_design_columns(self, inputs)`,
which returns the number of fitted columns for a given number of input columns. Count one column for
the treatment, or one for each group beyond the first, also when your class fits products of the
treatment and leaves the treatment itself out. `cleverly` also asks it about the inputs without the
treatment columns, so it must answer for smaller numbers too.

The same method serves a class of your own that models the event or dropout rate in
[a fit with exact event times](survival-exact-times.md). There the
[test of the fitted curves](../technical-reference/continuous-time-survival.md#calibration-of-the-fitted-curves)
reports a failure only when it can count the columns of your model. Your class must also set the class
attribute `cleverly_learner_family`, for example to `"parametric"`
([which value to declare](../technical-reference/nuisance-learners.md)). Without both, the test
prints its p-value and no verdict.

Before you report, check your learners on your data with these tools:

- `result.diagnostics.learners()` runs the learner checks: calibration, the overfit gap,
  training-size drift, learner swaps, the subsample ladder and the reassignment check
  ([run the learner checks](#run-the-learner-checks)).
- `result.diagnostics.nuisance_models()` shows each model's error (out of fold on a cross-fitted
  fit, in sample otherwise), the calibration of the treatment model and of its inverse weights, and
  the Super Learner's weights
  ([read a calibration-slope finding](assessment.md#read-a-calibration-slope-finding)).
- Use `result.check_interval()` to [check the interval on data like yours](inference.md#check-the-interval-on-data-like-yours)
  for a yes/no outcome at one visit. For other outcomes or several visits, run a coverage study.
- `CoverageStudy` runs your analysis on a simulation you write, so you can make it as hard as your
  data ([run a coverage study of your own setup](inference.md#run-a-coverage-study-of-your-own-setup)).
- Refit with a second learner or library and see whether the estimate moves by more than its
  standard error.

Where the package's own studies found a learner failing on their laws, the technical reference
says so beside the method, as information. It is not a rule the label applies to your fit.

### Run the learner checks

The learner checks are readings, not tests: each prints what it measured and what that would look
like if your learners were not good enough, and none passes or fails a learner. A simulation study
ran the subsample ladder and the drift check on data sets of 1,000 rows from one law, with
pipelines whose behaviour was known
([the study](../technical-reference/method-evidence/learner-assessment-point.md)). It confirms
that both compute what they claim, and it measured how often each one fires on each pipeline.

The subsample ladder at 70% rejected the standard error on 42% and 32% of the data sets of two
pipelines that work. It rejected on 199 of 200 data sets of a pipeline that fits and scores its outcome
model (a random forest) on the same rows, where the refits spread about 1.8 times as widely as the
standard error predicts. So a rejection alone does not show that a learner fails, while a
rejection at both shares with a spread near 1.8 times the predicted one is a much stronger sign that
the standard error is too small.

The drift check found the move at half the training rows beyond 0.1 standard errors on 56% of the
data sets of a nearest-neighbour learner that is still learning, and on 20% for a working pipeline. It found none for main-terms regressions that miss part of the true shape,
because a learner that settles on the wrong answer does not drift.

`result.diagnostics.learners()` reads your learners through their effect on the estimate. It
runs on a point-treatment TMLE fit of a yes-or-no or categorical treatment, collaborative and
DR-TMLE included, on a TMLE fit of a continuous dose, alone or as one component of a treatment
with several columns, and on a longitudinal TMLE, sequentially doubly robust or incremental fit
([checks on treatments over time](#checks-on-treatments-over-time)). It also runs on mediation,
continuous-time survival and longitudinal fits, blip projections, trials with external data and
effect curves, and on two-phase, case-control and survey replicate-weight samples, where each
refit keeps the same part of every stratum of the design (whole survey sampling units or matched
sets where the design samples them). Other methods refuse it and name the TMLE fit to use instead
([refusals](../technical-reference/scope-and-refusals.md)).

```python
from cleverly import ModelSpec, TMLEMethod

tmle = effect.estimate(
    method=TMLEMethod(
        models=ModelSpec(
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
        )
    ),
    random_state=3,
)
report = tmle.diagnostics.learners(checks=("calibration", "overfit_gap"), random_state=0)
gap = report["overfit_gap"].values
plan = tmle.diagnostics.learners(plan_only=True)  # counts the refits of the default checks
```

A refit can repeat a warning of the original fit, such as a policy that moves some rows past the
largest observed dose. The call shows one warning for each distinct problem after the last check,
with its count, and each check keeps every message in `refit_warnings`. If your warning filters
turn such a warning into an error, it is raised only once the checks have finished, and the
exception's `assessment` attribute holds the report.

On a dose fit two more checks read the treatment model, and they run by default. The density
check asks whether the fitted dose density is calibrated given the covariates: for each row it
computes where the observed dose falls in its fitted distribution (a value between 0 and 1, the
probability integral transform), and a regression of those values on the covariates should find
nothing. It runs on a cross-fitted fit of the density route (`ratio="density"`). The balance
check asks whether the policy's estimated density ratio reweights the observed doses into the
policy's doses: weighted by the ratio, the mean of a function of the dose and the covariates
should equal its mean at the policy dose. It runs on either route.

```python
from cleverly import ModifiedTreatmentPolicy
from cleverly.interventions import Shift

shifted = dose_study.estimate(
    ModifiedTreatmentPolicy([Shift(0.5, cap=None)]),
    outcome_learner=LogisticRegression(max_iter=1000),
    treatment_learner=LogisticRegression(max_iter=1000),
    ratio="density",
    random_state=3,
)
dose_report = shifted.diagnostics.learners(checks=("density", "ratio_balance"), random_state=0)
largest_z = dose_report["ratio_balance"].values["max_abs_z"]
```

Each check keeps its own 5% error rate, and neither says the density or the ratio is right. The
density check's null is a perfectly calibrated density, which a learned one never is, so at a
large sample almost every learned density is flagged; a flag says the miscalibration is larger
than the sample can hide. The balance check reads a finite set of functions, so a ratio can go
unflagged and still be wrong. Neither refits, so both are free. The package fits no recalibrated
density or ratio for you: to see whether calibrating your treatment model would move the
estimate, wrap a calibrated learner yourself and pass it to the swaps.

A second simulation study ran these checks on data sets of 1,000 rows
([the dose study](../technical-reference/method-evidence/learner-assessment-dose.md)). Given the
true density and ratio, the checks rejected 4.4% to 5.8% of data sets. When the treatment model
left out a covariate that drives the dose, the density check flagged that density on every data
set, and the balance check flagged a classifier ratio fitted without it on every data set (and
the density-route ratio on 197 of 200).

A flag is about the treatment model, not the estimate. The study's density-route pipeline uses a
hazard density that cannot represent the true dose exactly. The density check flagged that
density on 16% of the data sets and the balance check flagged its ratio on 17%, while the
pipeline's interval covered the truth 97% of the time. So a flag alone is not a reason to change
the learner; drift and the swaps show whether the estimate moves.

No flag is not a finding that the model is right either: the same inexact density went
unflagged on 84% of the data sets. At 4,000 rows it was flagged on every data set, because a
fixed misfit is easier to see in a larger sample. A correctly specified classifier ratio was
flagged on 5.5%.

The balance check warns when the ratio's estimated tail is heavy. On the density route that
warning fired on 72% of the same pipeline's fits at 1,000 rows, whose interval still covered the
truth 97% of the time: there the ratio's tail follows the fitted bins, so the warning says the
balance test's reference is less reliable, not that your interval is. It fired on none of 600
classifier-route fits.

The subsample ladder at 70% rejected a pipeline whose standard error was about 11% too small, in
the direction that shows it ($\rho > 1$), on 106 of 200 data sets, so it can miss a short standard
error. It also rejected the valid dose pipeline on 41 of 200 data sets, 38 of them with
$\rho < 1$, where that pipeline's standard error was about 10% longer than its estimates' spread.
Read the direction. Above 1, the refits scatter more than the reported SE predicts, which is the
sign of a standard error that is too short. Below 1, they scatter less: the SE may be longer than
needed, or the estimate's variance may not shrink as $1/m$. That is not the short-SE direction.

`report.summary()` prints each check with what it measured, what it would show if the learners
were not good enough, and what it cannot show. No check says that a learner is adequate. The
checks refit the model, so their cost is counted in refits; `plan_only=True` returns that count
without fitting. Before any check runs, the plan also counts the fits of the default learner
library that the refits make, against the learner fits of one fit of yours, and states their time
where the [cost model](run-time-and-memory.md#know-what-the-default-learners-cost) prices them.
That time covers the priced fits alone. The random forest can take longer than
all the priced fits together.
When that time passes an hour even with every core busy, `learners()` warns once, before the first
check, and names the cheaper routes.

| check | what it reads | refits | what it cannot show |
| --- | --- | --- | --- |
| `"calibration"` | whether each model's out-of-fold predictions are too extreme or too moderate (a calibration slope of 1), and whether one over each predicted chance is calibrated within groups of that chance ([read an inverse-weight finding](assessment.md#read-an-inverse-weight-finding)) | none | a calibrated model can still be the wrong function of the covariates |
| `"overfit_gap"` | the estimate and each model's error with in-sample instead of cross-fitted predictions, or the reverse | 1 | a small gap does not show the cross-fitted estimate is unbiased |
| `"drift"` | how far the estimate moves when every model trains on a half or a quarter of its rows; a large move means the models are still learning at this sample size | 10 to 80, stopping once the move is measured to 0.05 standard errors, plus 1 when the fit set no `random_state` | a model that settles on the wrong answer does not drift |
| `"swaps"` | how far the estimate moves when you swap in other learners, against its own spread across seeds | 3 per learner set, plus 3; a swap to the default library costs three fits with it, so `alternatives=` with one learner is the cheaper route | which learner is right |
| `"density"` | on a dose fit, whether the out-of-fold dose density is calibrated given the covariates (a global test, and local tests that say where to look) | none | a miscalibration along a direction the regression does not read, such as an interaction |
| `"ratio_balance"` | on a dose fit, whether the estimated policy ratio balances bounded functions of the dose and the covariates | none | a ratio wrong only along functions it does not read |
| `"history"` | on a fit over time, whether each estimated yes-or-no or categorical treatment, censoring or competing-event model is calibrated given the declared history window; on a point, mediation or continuous-time survival fit, the same for each estimated yes-or-no treatment, missingness or mediator model given its covariates | none | a miscalibration along a direction the history basis does not read, such as an interaction |
| `"subsample"` | whether the reported standard error matches the scatter of refits on random subsets of the rows, at 70% and at a small share | 120 per subset size | bias |
| `"reassignment"` | whether your whole analysis recovers a known effect on your own rows and outcomes, with the treatment redrawn ([below](#check-your-pipeline-on-your-own-outcomes)) | 400, plus up to 70 model fits to build the simulation (fewer on very wide data, where the selection skips models too large to fit) | a pass: it reports a confident fail or nothing |

The first four run by default, on a dose fit the density and balance checks too, and the history
test on a fit over time and on each estimated yes-or-no model of a point fit, where they apply. `checks="all"` adds the two expensive ones, the subset ladder of the
[refutation tests](refutation.md#run-the-default-checks) and the reassignment check. `alternatives=` chooses the swaps. A single learner replaces both nuisance learners, so it must
suit both tasks (`GLM()` does); a mapping by role swaps each one, as in
`alternatives={"forest": {"outcome": RandomForestRegressor(), "treatment": RandomForestClassifier()}}`.

Without `alternatives=` the check swaps to the default library and to `GLM` where they differ
from yours, on a mediation fit too. The default library is a cross-validated ensemble that, in large samples, does about as well as its
best member, which is why it is the flexible swap rather than one boosting or forest learner. On a
continuous-time survival fit the swap is main-terms Cox models, because the library has no flexible
hazard learner to swap in. On
the classifier route of a modified treatment policy the `GLM` set takes scikit-learn's penalized
`LogisticRegression` as its treatment classifier, because that route's step columns separate its
stacked rows and the unpenalized `GLM` cannot fit them ([modified treatment policies](policies.md#modified-treatment-policies)). A combined report (`result.assess()`) lists these checks but leaves them unrun until you
call `learners()` with `checks=`. [Learners as nuisance models](../technical-reference/nuisance-learners.md)
states what each check assumes and which checks have a flag rule.

### Checks on mediation, survival and point treatment models

On a point-treatment fit the default checks now include the history test of each estimated
yes-or-no model (the treatment, and missingness or an intermediate variable where the fit has
one). It asks whether the model is calibrated given every covariate it was given, which the
calibration slope cannot see when the model leaves a covariate out. On a collaborative fit the
selected treatment model is read with numbers only, because the estimator chose it. On a
mediation fit the test reads the treatment model and the models of the treatment and the
mediator-outcome confounder given the mediators; on a continuous-time survival fit, the
treatment model.

The calibration check on a mediation, continuous-time survival or longitudinal, or trial with
external data fit also tests one over each predicted chance the estimator divides by, within groups
of that chance, in the same family as the slopes
([read an inverse-weight finding](assessment.md#read-an-inverse-weight-finding)). On the
continuous-time fits that includes the running product over the censoring steps. These tests are
checked on small exact examples; their study is pending. The calibration check does not read the
event, censoring or visit hazards of a continuous-time or longitudinal fit: `censored_pit(result)`
and `local_calibration(result)` in `cleverly.survival.diagnostics` read those.

A simulation study measured these checks at three settings only
([the families study](../technical-reference/method-evidence/learner-assessment-families.md)).
Each setting has one sample size and one number of covariates: a mediation law with 2,000 rows,
three covariates and two mediators; a continuous-time survival law with 1,000 rows and four
baseline covariates; and a point-treatment law with 1,000 rows and six covariates. Given the
true models, the history test rejected 4.6% to 5.7% of data sets.

- **A model that leaves out a variable it depends on.** On the point law, a treatment model
  fitted without one covariate the treatment depends on was flagged on all 200 data sets; the calibration slope flagged
  it on 1%. On the survival law, a treatment model fitted on two of the four covariates was
  flagged on all 200, and the slope on none. On the mediation law, the model of the treatment
  given the mediators, fitted without one mediator, was flagged on all 200 at 2,000 rows and on
  69.5% at 1,000 rows, and the slope flagged it on none.
- **Adaptive treatment models.** A Super Learner treatment model was flagged on none of 200 data
  sets on the point and survival laws; its average error against the true model was 0.0755 and
  0.0505, against 0.0713 and 0.0340 for a correctly specified model. On the mediation law a Super
  Learner model of the treatment given the mediators had an average error of 0.0461, more than
  three times the correctly specified model's 0.0128, and the test flagged it on none. That is a
  rate for a model with that error, not a false-alarm rate.
- **Correctly specified models** were flagged rarely (none to 1% of data sets): a cross-fitted
  parametric model reads conservatively.

On a mediation fit, a flag on the model of the treatment or of the confounder given the
mediators matters only when the outcome model is also wrong, because their errors enter the
estimate multiplied together ([learner checks on the remaining families](../technical-reference/validation-methods.md#refutation-operations)).

The subsample ladder also runs on these fits. On the mediation law, a pipeline whose outcome
model was fitted in sample, with a standard error about 11% too small, was rejected with
$\rho > 1$ on 50.5% of data sets, against 5.5% for the cross-fitted pipeline. A cross-fitted
Super Learner outcome model, whose standard error matched its spread (ratio 1.03), was rejected
with $\rho > 1$ on 11%. On the survival law the ladder gives no pass or fail. A cross-fitted
pipeline with five folds was rejected with $\rho > 1$ on 13.5% and with $\rho < 1$ on 8.5%, while
the [refutation study](../technical-reference/method-evidence/refuter-calibration-continuous-survival.md)
measured 7.6% to 9.3% for the subset rule with ten folds and the default learners. Drift on a
survival fit reruns the hazard and treatment model selections on each smaller sample and takes
minutes, so call `learners(plan_only=True)` first to count the refits.

Blip projections, effect curves, trials with external data, continuous-time longitudinal fits
and two-phase, case-control and replicate-weight samples run the same tools, with their wiring
checked by exact unit tests and no rate measured. Nothing is measured outside the three laws
above at their sample sizes and covariate counts, nor for natural or incremental mediation
effects, more than two competing causes, or a restricted time horizon.

### Checks on treatments over time

On a longitudinal fit the same checks read each time point's models. Calibration reads every
treatment, censoring and competing-event model, and every regression of the backward recursion,
and tests one over each time point's predicted chance, and over its running product, within
groups of that chance, in the same family
([read an inverse-weight finding](assessment.md#read-an-inverse-weight-finding)).
The history test asks whether each yes-or-no or categorical treatment, censoring or
competing-event model is calibrated given the declared history window: the gap between the
observed label and its out-of-fold probability is regressed on a fixed spline basis of the
history, and that fit is compared with the same fit on labels redrawn from the fitted model. On a
continuous treatment the density and balance checks read each time point. A treatment with a flag
and a dose at each time point gets both on the density route: the history test reads the flag's
model and the density checks read the dose's. On the classifier route the flag has no model of its
own, so the history test skips it and says so.

```python
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, LongitudinalTreatment, RegimeMean
from cleverly.datasets import make_longitudinal

panel, _ = make_longitudinal(n=500, seed=0)
panel_design = LongitudinalTreatment(
    outcome="Y",
    treatment=["A1", "A2"],
    baseline=["W1", "W2"],
    time_varying=[[], ["L2"]],
    censoring=["C1", "C2"],
)
regimes = (
    CausalStudy(panel, design=panel_design)
    .identify(RegimeMean({"always": 1, "never": 0}))
    .estimate(
        outcome_learner=LogisticRegression(max_iter=1000),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
        n_folds=5,
        random_state=3,
    )
)
panel_report = regimes.diagnostics.learners(checks=("calibration", "history"), random_state=0)
history = panel_report["history"]
```

None of these checks says a learner is adequate, and a flag is about one model, not the estimate.
Each error enters a longitudinal estimate's bias as a product of a treatment-model error and a
regression error, so a flagged treatment model with good regressions can still give a sound
estimate. The exception is the incremental estimator, whose treatment-model error also enters
squared. The history test sees what the calibration slope cannot: a treatment model fitted on
fewer history columns than the treatment depends on. A cross-fitted parametric model reads
conservatively, and a model wrong only along an interaction of history columns can go
unflagged.

The history test reads the model given the declared history window. When the data declare a
`markov_order`, it reads your learner given that restriction and does not test the restriction;
`history_basis="full"` reads the whole history instead, so a flag there may mean the declared
restriction fails. A callable `history_basis` replaces the default basis; it must depend on the
history alone and be fixed before the residuals are seen. It is called once on each time point's
rows to read its width, so a full call builds it twice. The test redraws labels many times, so
`plan_only=True` prints a bound on the whole call first, and `learners()` warns once before a call
bounded above ten minutes.

The regression slopes read different things by estimator. On longitudinal TMLE each slope reads
one regression step against its own composed target, not the total error at that time point,
which also carries every later time point's error. A flag at one time point can come from
overfitting at a later one, so read the later slopes first. On the sequentially doubly robust
estimator and the incremental estimator each slope reads the regression's own error. On an
incremental fit whose tilts are all 1 and whose units are never censored, the estimate is the
mean of the outcome and reads no model, so drift, the overfit gap and the swaps report that they
did not run.

Training-size drift thins whole people across every time point, so a time point's regression and
the later regression that built its target train on the same people. Its readings add how much
each time point's predictions and each regimen's cumulative weight move. The subsample ladder
runs on these fits too. The [registered study](../technical-reference/method-evidence/learner-assessment-longitudinal.md)
measures each check on panels of three and two time points, and
[learners as nuisance models](../technical-reference/nuisance-learners.md) states what each check
assumes.

### Check your pipeline on your own outcomes

The reassignment check asks whether your analysis, run exactly as you ran it, recovers a known
effect on data that look like yours. It keeps your rows, covariates and outcomes. It fits a model
of how your treatment was assigned, draws a new treatment for every row from that model, and fills
in each row's other outcome from a reference estimate of the effect, so the true effect of the
simulated data is known exactly. Your analysis then reruns on 400 such draws, and the check reads
the bias, the standard-error ratio and the coverage of its intervals against that truth.

```python
plan = tmle.diagnostics.learners(checks=("reassignment",), plan_only=True)
```

`plan_only=True` counts the refits first, because the check costs about 400 times one fit. Run it
with `tmle.diagnostics.learners(checks=("reassignment",))`; the check's `flagged` is `True` after a
confident fail and `None` otherwise.

The check reports a confident fail or nothing. A fail means a reading's whole interval lies
outside its band, which is strong evidence of a problem with your pipeline on data like yours.
No fail says nothing about whether your learners are good enough, and the check never reports a
pass. It can miss a wrong outcome model in two ways. When your own treatment model already fits
the simulated assignment, the bias reading cannot see the outcome model, and the report says so
and points to its outcome-only line. A misspecification smaller than about one standard error of
your estimate is usually not shown confidently, which is common for yes-or-no outcomes at
moderate sizes.

The check runs on a fit of a yes-or-no treatment with a numeric or yes-or-no outcome, for the
average effect, the effect on the treated or untreated, an arm's mean, the risk ratio or the odds
ratio. Other fits refuse it with the reason
([refutation runs](../technical-reference/scope-and-refusals.md#refutation-runs)).

It can give a confident fail only for the average effect of a standard TMLE fit with
cross-fitting, at the sizes the registered simulation study measured: 1,000 to 4,000 rows for a
numeric outcome and 4,000 for a yes-or-no one. The study used six covariates, so a fit is covered
with at most six at 1,000 rows and at most six per 4,000 rows above that. A larger sample is not
covered yet, because a working pipeline's small errors can weigh more as the sample grows.
Elsewhere it prints its readings and says no calibration covers the fit.

`refute(tests=("reassignment",))` runs the same test directly, and `ReassignmentLaw` changes the
treatment models it chooses from. In
[that study](../technical-reference/method-evidence/learner-assessment-reassignment.md), the check
failed none of the 80 to 120 samples of each working pipeline it was checked on, and failed a
pipeline with a wrong outcome model in 27 to 30 of 30 samples
([refutation operations](../technical-reference/validation-methods.md#refutation-operations), "The reassignment plasmode").

## One network for every time point

On data over time, `LTMLE` can replace its chain of per-time-point regressions with one transformer
network per fold, the Deep LTMLE joint learner. The network reads each person's history in time
order and predicts, at every time point, the treatment probability, the censoring probability and
the expected outcome under each regimen. `cleverly` then corrects those predictions with its usual
targeting step. It needs the optional extra (`pip install cleverly[torch]`). A fit with the network
alone is marked experimental: in the package's simulation its standard error came out 8 to 16% too
large on average, so its intervals were wider than needed and covered the truth 95.4 to 96.4% of the
time ([the Deep LTMLE joint
learner](../technical-reference/longitudinal-tmle.md#the-deep-ltmle-joint-learner)). The stacked fit
described below is supported on a survival panel of five time points, cross-fitted on five folds or more, for always and
never treating at times 3 to 5.

Pass a `TDTransformer` as `joint_learner=`. Its keywords set the network's size and training,
and the hooks take functions that build PyTorch objects. A function, not a built object, is
required because each fold trains a new network. This fit uses stochastic gradient descent with a
cosine learning-rate schedule:

```python
import torch

from cleverly.datasets import make_longitudinal_survival
from cleverly.learners.torch import TDTransformer
from cleverly.longitudinal import LTMLE

panel, _ = make_longitudinal_survival(n=1_000, seed=12)
columns = dict(
    outcome=["Y1", "Y2"],
    treatment=["A1", "A2"],
    baseline=["W1", "W2"],
    time_varying=[[], ["L2"]],
    censoring=["C1", "C2"],
)


def sgd(parameters):
    return torch.optim.SGD(parameters, lr=0.05, momentum=0.9)


def cosine(optimizer):
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)


network = TDTransformer(optimizer=sgd, lr_scheduler=cosine, max_epochs=30, random_state=0)
joint_fit = LTMLE({"always": 1, "never": 0}, n_folds=5, joint_learner=network, random_state=0).fit(
    panel, **columns
)
joint_fit.diagnostics.nuisance_models().networks
```

The last line lists each fold's epochs and loss curves.

The defaults follow the published Deep LTMLE network with two exceptions, each measured in the
package's simulation: training stops early when held-out loss stops improving, because a fixed
epoch count overfit the treatment predictions, and the treatment loss keeps weight 1, because the
published 0.1 made those predictions worse without improving the outcome predictions.

The network's intervals run wide because its outcome predictions carry error. The same error
biases the estimate: in the package's simulation the bias was 0.3 to 0.5 of the estimate's
standard deviation, and the wide interval is what kept coverage near 95%. So `cleverly` offers an
opt-in version that aims to predict better.
`TDTransformer.full_path_ensemble()` trains each prediction on the person's whole observed path
while they follow the regimen (`td_lambda=1.0`) and averages five networks trained from different
seeds (`n_networks=5`).

`LTMLE(joint_learner=..., joint_initial="stack", outcome_learner=...)` then blends, at each time
point, the network's predictions with those of the usual chain of regressions fitted by
`outcome_learner`, which may be any learner or a `SuperLearner`. The blend weight is chosen on the
people each fold held out, so a better chain earns more weight and a worse one less. A stacked fit
needs at least five folds, and it fits the chain of regressions in every fold besides the network,
so pass an explicit learner: the default library costs far more than a regression. On one core,
with five folds and five time points, the chain took about 1 second with a quadratic logistic
regression at 2,000 and at 8,000 people, against 6 and 15 minutes with the default library, while
the five-network ensemble took about 11 minutes at 2,000 people.
`result.diagnostics.nuisance_models().stacks` records each time point's weight and held-out
losses.

The stacked fit has a registered simulation study: a five-time-point survival law at 2,000
people, the five-network ensemble and a quadratic logistic chain, with 3,600 simulated data sets
([the study](../technical-reference/method-evidence/deep-ltmle-stack.md)). Its estimates carry
the `supported` label, with two limits stated on it. The standard error of the always-treat risk
runs about 5 to 6% too large (up to 9% within the study's uncertainty), so that interval is
slightly wide. The always-treat risk at the last time point and both risk differences kept a bias
of about 0.15 to 0.22 of the estimate's standard deviation, from the network's prediction error,
and the interval does not account for it. A joint fit without the stack stays `experimental`.

The label reads only the structure of the fit: a survival outcome with censoring, one yes-or-no
treatment at each of five time points, cross-fitting on five folds or more, any static plan or known rule (the study
measured always and never treat), the Wald interval, and the stack. Any such fit carries
`supported`, whatever its network, chain of regressions, sample size or data. The study measured
one network, one chain, 2,000 people and one simulated population, so check your own learners'
fit before you lean on the label.

For lower-level control, `module=` builds the network itself from a `JointSpec`, the shapes the
fit needs, and the fit's random generator. `TDTransformerModule` with your own `encoder=` keeps
the package's inputs and outputs and swaps the body. `train_step=` takes over each update, here
to clip the gradients:

```python
import torch

from cleverly.learners.torch import TDTransformerModule


def module(spec, generator):
    layer = torch.nn.TransformerEncoderLayer(
        spec.d_model, spec.n_heads, spec.d_ff, dropout=0.0, batch_first=True
    )
    encoder = torch.nn.TransformerEncoder(layer, num_layers=spec.n_layers)
    return TDTransformerModule(spec, generator, encoder=encoder)


def clipped(step):
    step.closure()
    torch.nn.utils.clip_grad_norm_(step.module.parameters(), max_norm=1.0)
    step.optimizer.step()


own = TDTransformer(module=module, train_step=clipped, max_epochs=30, random_state=0)
own_fit = LTMLE({"always": 1, "never": 0}, n_folds=5, joint_learner=own, random_state=0).fit(
    panel, **columns
)
```

After each fold's training, `cleverly` checks that every prediction reads only earlier entries of
the same person's history, and refuses a network that looks ahead or mixes people
([the causality probe](../technical-reference/longitudinal-tmle.md#the-deep-ltmle-joint-learner)).

By default the result holds each fold's training record, not its network. Pass
`keep_learners=True` ([keep the fitted models](#keep-the-fitted-models)) to keep the networks
too: `result.fitted_learners["joint"][k]` is the network trained without fold `k`'s people. To
train one network on a whole panel instead, `panel_inputs` builds the inputs `LTMLE` builds for
each fold and `fit_panel` trains on them. On either network, `build_module()` returns a PyTorch
module with the trained weights, which you can move to another device or call on new tokens:

```python
import torch

from cleverly.longitudinal import LongitudinalData
from cleverly.longitudinal.joint import panel_inputs

data = LongitudinalData.from_frame(panel, **columns)
tokens, followers, arms = panel_inputs(data, {"always": 1, "never": 0})
network = TDTransformer(max_epochs=30, random_state=0).fit_panel(
    tokens, followers, arms, horizons=[1, 2]
)
module = network.build_module()
with torch.no_grad():
    heads = module(network.to_tensor(tokens))
probabilities = network.predict_panel(tokens, arms, [1, 2])
```

`heads` holds the logits at every token, and `probabilities` the heads at the positions the
estimator reads. This network was trained on every person it predicts for, so use it to inspect
the network, not to estimate an effect.

## Keep the fitted models

A cross-fitted fit trains a separate model for each fold and, by default, keeps only their
predictions. Pass `keep_learners=True` to keep the models too. `result.fitted_learners` maps each
fitted quantity, such as the treatment model (`"propensity"`) or the outcome model
(`"outcome"`), to its models by fold: the model of fold `k` was trained without fold `k`'s
rows, so it predicts them out of fold.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from cleverly.estimators import TMLE

rng = np.random.default_rng(0)
w = rng.normal(size=400)
a = rng.binomial(1, 1 / (1 + np.exp(-w)))
y = rng.binomial(1, 1 / (1 + np.exp(-(w + a - 0.5))))
small = pd.DataFrame({"W": w, "A": a, "Y": y})

kept = (
    TMLE(
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=5,
        random_state=0,
        keep_learners=True,
    )
    .fit(small, outcome="Y", treatment="A")
    .single()
)

treatment_models = kept.fitted_learners["propensity"]
held_out = treatment_models.folds.assignment == 0
print(treatment_models[0].predict_proba(small.loc[held_out, ["W"]].to_numpy())[:3, 1])
```

A fit over time, such as `LTMLE` or `SDR`, keeps one model per time for each fitted quantity,
and its backward regressions also per regimen and horizon. `select()` picks them out by those
labels, as in `kept.fitted_learners.select(nuisance="treatment", node=2)`.

Keeping the models changes no number the result reports. Each repeat of a repeated fit keeps
its own, in `result.repeats[r].nuisance.fitted_learners` (`result.repeats[r].fitted_learners`
over time); bootstrap replicates, replicate-weight refits and later refits keep none. A
two-phase fit also keeps its sampling model (`"sampling"`) and its phase-one regressions
(`"phase_one"`), and its first pass under `scope="first-pass"`. The [technical reference](../technical-reference/nuisance-learners.md#fitted-learners-on-the-result)
lists every key and fold label, and the fits that refuse the option.

### Read one split

For a risk ratio, the point is a ratio and the spread within the split is on the log scale.

```python
from cleverly.datasets import make_binary_outcome
from cleverly.estimators import TMLE
from cleverly.learners import GLM

frame, _ = make_binary_outcome(n=600, seed=3)
result = (
    TMLE(
        estimands=("rr",),
        outcome_learner=GLM(),
        treatment_learner=GLM(),
        n_folds=5,
        repeats=3,
        random_state=0,
    )
    .fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2"])
    .single()
)
print(result.repeats[0].estimates["rr"])
print(result.repeat_spread())
print(result["rr"].ci)
```

The first line describes one split. The second measures how the log ratios vary across
splits. Read the interval from the third line, which uses all the splits.

## Two fold layers

- `n_folds` defines the outer cross-fitting split used to keep each observation out of the nuisance
  fit that predicts it. Default 10. `TMLE`, `LTMLE`, `SDR` and `IPSI` refuse a single split of two to
  four folds ([why](../technical-reference/cv-tmle.md#one-split-of-two-folds)).
- `learner_folds` sets the folds of the model selection inside each training set: the default
  Super Learner's scoring of its candidates, and the penalty or model choice of the adaptive,
  collaborative and survival fits. Default 5, and at least 2. A `SuperLearner` you pass yourself
  keeps its own `n_folds` (default 10).
- `repeats` repeats the outer split and reports the median of the draws; a learned-rule value
  reports their mean ([variations](../technical-reference/cv-tmle.md)). Default 1. The value must
  be at least 1, and a value above 1 requires `enabled=True`. A repeated point-treatment fit
  builds no simultaneous band, because the band needs the joint influence curves of one draw. With
  `simultaneous` unset it reports pointwise intervals and `summary()` says why, and
  `simultaneous=True` refuses before any model is fitted. A longitudinal fit accepts `repeats` and
  builds the band from every draw, as
  [repeated fold draws](../technical-reference/longitudinal-tmle.md#repeated-fold-draws) states.
- `enabled=False` sets a one-fold analysis with no cross-fitting.
- `stratify_by="none"` draws unstratified folds, so the split reads neither the treatment nor the
  outcome. This is the default, and it is the only policy a fit that draws a split accepts.
- `stratify_by="treatment"` and `stratify_by="treatment+outcome"` are refused when the fit draws
  folds. A selector-based collaborative fit refuses them at every setting, because its search draws
  selection folds without cross-fitting
  ([collaborative TMLE](../technical-reference/collaborative-tmle.md)). In-sample outcome-adaptive C-TMLE draws no selection folds
  and accepts an unused policy.

`CrossFitting` raises `MethodConfigurationError` when you construct a declaration its own checks
refuse. Four inputs earn one: `repeats` below 1, `repeats` above 1 with `enabled=False`,
`enabled=True` with fewer than two folds, and a `stratify_by` above. The engine raises `ValueError`
with the same reason. [Fold and outcome-scale rules](../technical-reference/cv-tmle.md#fold-and-outcome-scale-rules)
gives every message and the audit behind it.

A cross-fitted fit of a continuous outcome needs a declared `Targeting(q_bounds=(lower, upper))`
equal to the outcome's known support. With `q_bounds=None` the scale would come from every observed
outcome, held-out rows included. The fit is refused before any learner. Declare the support, or fit
in sample with `CrossFitting(enabled=False)`. Never use the observed range
as population bounds.

For ordinary TMLE with two treatment choices, the in-sample interval
for an arm mean or contrast without declared continuous bounds reads
[experimental](inference.md#when-rare-outcomes-are-missing). Selecting `gaussian` tells
the fit to use regression. It cannot tell you whether the population has normal errors.

The outcome model of a continuous outcome must be a regression model, such as `LinearRegression()`
or `CatBoostRegressor()`. A classifier would predict one of the observed outcome values rather
than an average, so passing one as `outcome_learner=` is refused before any learner
([wrong by construction](../technical-reference/scope-and-refusals.md#wrong-by-construction)).

Because the split reads no treatment, it cannot keep a rare arm in every training complement. The
fit checks the realized draw instead, before the first learner. Each arm must appear in at least
two independent units, which are rows for iid data and clusters when the design declares them (`cluster=`). Each training
complement must hold every arm.

A binary outcome needs both classes in every training complement, with one exception. For
a plain `TMLE` of a two-level or multi-level treatment, each class needs only one unit in the
sample. A training complement that holds one outcome value then predicts that value in its fold
([a binary outcome regression with one value](../technical-reference/point-treatment-tmle.md#a-binary-outcome-regression-with-one-value)).
A package classification `SuperLearner` needs two rows of each class of its target in each
complement, which the default library makes the common case.

None of these refusals names a redraw. The remedy is `CrossFitting(enabled=False)`, or more
observations at the rare level.

| missing-outcome fit | what it needs beyond the rules above | contract table |
| --- | --- | --- |
| binary `NaturalCourseMean`, stacked | a binary outcome, pooled targeting, and one repeat | [natural-course contracts](../technical-reference/scope-and-refusals.md#missing-outcome-natural-course-contracts) |
| arm-indexed means and contrasts, cross-fitted | ordinary TMLE. `ATT` and `ATC` run under the experimental label | [arm-indexed contract](../technical-reference/scope-and-refusals.md#missing-outcome-arm-indexed-contract) |
| arm-indexed means and contrasts, per-arm `CTMLE(strategy="oat")` | a respondent in each arm and stratum of each training complement, and a nonrespondent in each complement. The fit reports a point estimate only | [per-arm design contract](../technical-reference/collaborative-tmle.md#baseline-strata-and-missing-data-in-the-per-arm-design) |
| shift, incremental, regime, MSM, and controlled-direct-effect targets, cross-fitted | no contract. The fit refuses them before the first learner | [not written yet](../technical-reference/scope-and-refusals.md#not-written-yet) |

To fit any target in the table in sample, set `CrossFitting(enabled=False)`. One fold balances nothing, so
the fold policy makes no difference there.

The two layers multiply: one nuisance fit at the defaults is `10 × 5` model fits per library
candidate, before an estimator variant multiplies it again. The examples in this documentation set
`n_folds=5, learner_folds=3` to stay quick to run, which is not a recommendation for an analysis.

Keep all rows from one declared cluster in the same fold. A grouped draw does that by permuting the
distinct cluster labels and cutting them into near-equal parts. Ordinary TMLE, DR-TMLE and
longitudinal TMLE accept a declared cluster under cross-fitting (`cluster=` on the design; the
engine classes spell it `id=`). C-TMLE refuses clusters at every setting, except `strategy="derivative"`
([collaborative TMLE](../technical-reference/collaborative-tmle.md)).
Cross-fitting reduces empirical-process bias. It does not establish positivity, correct
identification, or nuisance consistency.

Four fold declarations are refused by name. A blocked temporal split needs a row-level time
ordering that no design role carries. A rolling-origin split nests its training sets, so no single
fold holds out each row, and `Folds` stores exactly one fold per row. The rolling-origin refusal
would survive a time index; it asks for a different storage contract. The two stratified policies
are refused for a third reason, which the fold and outcome-scale rules give.

## Pool the correction or run it per fold

By default the correction step runs once over the stacked held-out predictions of every fold
(`targeting_scheme="pooled"`). `targeting_scheme="fold"` runs it inside each validation fold, so
no fold's correction reads another fold's rows. With few people from a treatment group in each fold,
`"fold"` gives [intervals that are too narrow](../technical-reference/cv-tmle.md#fold-targeting-with-few-rows-in-a-fold),
so keep `"pooled"` there. With `"fold"`, a model of how the effect varies can also meet a fold
with too few people from a rare group. If the fold holds some of them but only under one treatment,
the fit can stop before it trains any model, and the message suggests `"pooled"`. If the fold holds
none of them, you still get the overall estimate, and a warning says that the fold-by-fold report
leaves the model out.

`fold_evaluation=True` (keyword `cv_evaluation=True`) reports the fold-evaluated estimate: each
fold's estimate on its own rows, averaged over the folds, with a variance computed the same way. A
learned-rule value can be scored this way too, and its variance also counts how the folds move
together ([what the interval allows for](learned-rules.md#what-the-interval-allows-for)). Both are
point-treatment settings. Under
`fold_evaluation=True` the risk ratio, odds ratio and MSM coefficients are refused;
[variations](../technical-reference/cv-tmle.md) gives the estimators and their refusals. With both
settings together, the validation study measured the average treatment effect alone, so the average
outcome under each treatment is marked `experimental`.

## Reuse an outer split

Every point-treatment result records its realized outer folds as an immutable `split_plan`. Most
point-treatment methods accept that plan to compare methods on the same validation rows.

A fit accepts a plan only when the plan records how `random_partition` drew each repeat. Before
the first learner runs, the fit draws each repeat again from that record and compares the labels.
A plan whose labels no recorded draw produces could have been chosen by reading the outcome, and
the fit refuses it. Two plans carry the record: the plan `SplitPlan.from_folds` copies off
`random_partition` draws, and `result.split_plan` from a cross-fitted fit. A plan you build from
labels alone carries no record, and neither does the one-fold plan of an in-sample fit.

```python
from cleverly import SplitPlan
from cleverly.learners import random_partition

plan = SplitPlan.from_folds([random_partition(result.data.n, 5, seed=3)])
reused_method = TMLEMethod(
    models=method.models,
    cross_fitting=CrossFitting(
        n_folds=5,
        learner_folds=3,
        repeats=1,
        split_plan=plan,
    ),
    targeting=method.targeting,
    inference=method.inference,
    runtime=method.runtime,
)
reused_result = effect.estimate(method=reused_method)
assert reused_result.provenance.fold_fingerprint == plan.fingerprint
```

Set `repeats` to the repeat count the plan records. Set `n_folds` to the count the plan was
declared under, which can exceed the plan's own fold count when the data capped it. A declaration
the plan cannot serve raises `MethodConfigurationError` instead of changing the plan.

A plan read off a result is bound to the rows that produced it, by position. Reuse it on those
rows, in that order. Call `plan.unbound()` to reuse the labels on other rows deliberately. The
method keeps the generator record and drops the binding.

The two stacked missing-outcome contracts do not accept `split_plan=`. They cover the binary
`NaturalCourseMean` and the cross-fitted arm-indexed means and contrasts. Each audited contract
covers package-generated near-balanced folds only. The result still records the realized plan for
provenance. The
[natural-course table](../technical-reference/scope-and-refusals.md#missing-outcome-natural-course-contracts)
and the
[arm-indexed table](../technical-reference/scope-and-refusals.md#missing-outcome-arm-indexed-contract)
list the other refusals.

[Reusable outer split plans](../technical-reference/cv-tmle.md#reusable-outer-split-plans) states
the whole contract: the counts, the row binding, what validation checks, and every refusal.

## Targeting and bounds

`g_bounds="auto"` chooses target-aware treatment-mechanism truncation. The bound changes the
finite-sample estimating procedure and should be reported with support diagnostics. A fixed bound
narrower than both the bound the fit's studies ran and `"auto"` at the fit's sample size makes
the fit experimental. Such a bound truncates the propensity inside the range of its true values,
which leaves a first-order remainder that the interval does not include, so the estimate is no
longer doubly robust. The support label names the bound.

Keep `submodel_alpha="auto"`. The logistic correction works on a scale from 0 to 1 and needs
starting predictions away from both ends. The default reads how far away from the observed
outcomes: at most 0.0005, and less when events are rare or when `q_bounds` is wide against
the outcomes. So you can declare the largest cost that could occur without moving the estimate.

When fewer than about ten events support such predictions, the result reads experimental. For
treatments over time, only the estimates that use those predictions do. A number sets a fixed
limit, as the R package `tmle` does, and makes the whole result experimental. The linear
correction ignores this setting.
Use `g_bounds` to limit treatment probabilities and `alpha` to choose the confidence level.

Five of the `Targeting` settings choose how the targeting step runs or how its result is
summarized. Each default runs the shipped step. The [settings reference](settings.md) lists all
18.

| option | what it chooses |
| --- | --- |
| `stopping="scaled_var"` or `"sample_size"` | the `tmle3` rule that decides the score equation is solved. The adjustment can stop with a small error left over, so each interval and band built from the fit's estimates is widened by the leftover amount it carries, to account for that error. The bootstrap is refused under these rules, because nothing bounds what the leftover does to it. The result prints the leftover in standard errors |
| `step_bound=` and `step_search=` | the longest step of one iteration, and whether a line search sets its length |
| `iterate="best"` | report the round with the smallest score norm. With `step_bound=` on a working model or a conditional contrast, keep the round that meets the stopping rule if one does |
| `conditional_form="known_score"` | on a design that declares `treatment_probabilities=`, the ATT and ATC average every unit's effect weighted by its declared chance of the conditioning arm, which is the efficient form when those chances are known ([declare the design](data-design.md)) |

`ModelSpec(outcome_by_arm=True)` fits one outcome regression for each treatment arm.
The [per-arm study](../technical-reference/method-evidence/option-outcome-by-arm.md#limitations)
checked the average treatment effect (ATE) interval in sample and across folds.
With separate regressions by arm or either
[stopping rule](../technical-reference/point-treatment-tmle.md#stopping-rules-step-bound-and-best-iterate)
above, intervals for a continuous outcome without declared bounds read `experimental`.
The same label applies to the ATT and ATC with those options.

`PointTreatment(treatment_adjustment=[...])` restricts the treatment model to a subset of
the adjustment variables. This changes the [statistical model](../technical-reference/point-treatment-tmle.md#treatment-mechanism-covariates).
The [study of this restriction](../technical-reference/method-evidence/option-treatment-adjustment.md#limitations)
checked the ATE interval for binary outcomes in sample and across folds.

With either option on its own, request `ate` alone or with the arm means. Both studies
checked intervals for the arm means only for binary outcomes in sample. When you combine
predictions across folds, the arm mean intervals read `experimental` even when the ATE
interval is supported. Adding a risk or odds ratio makes every estimate in the request
`experimental`, including the ATE. Ratios and contrasts calculated after fitting also
read `experimental`.

You [pick and check the learners](#choosing-and-checking-learners) for your data.
Use `result.assess()` for diagnostics. A supported interval does not certify the learners.

`CollaborativeTMLEMethod(patience=p)` stops the search over treatment models early, once `p`
candidates after the best one so far fail to beat its cross-validated fit. With a search whose order is fixed in
advance (`"ordered"`, `"discrete"`, `"lasso"` or `"learners"`), the result keeps the experimental
label for good. A fixed order can put a covariate the outcome model needs after `p` covariates
that only add noise, and the early stop then leaves the estimate biased at any sample size.
[Patience](../technical-reference/collaborative-tmle.md#patience) gives the details.

A longitudinal fit has more settings of its own, among them a cap on extreme node weights, a
shorter history for each model, one pooled censoring model, a declared outcome range at chosen
nodes, a curve that cannot decrease (`isotonic=True`) and the hazard model of a survival curve
(`survival_model="hazard"`).
[Weight trimming, shorter histories, and node bounds](longitudinal-estimators.md#weight-trimming-shorter-histories-and-node-bounds)
describes them.

Unknown settings and settings an engine cannot use raise `MethodConfigurationError` before fitting
rather than being ignored. A longitudinal fit refuses a point-only control such as
`targeting_scheme=` instead of accepting it and discarding it.

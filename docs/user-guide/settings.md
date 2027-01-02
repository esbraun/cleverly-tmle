# Settings reference

Every setting a fit takes, its default, and the kind of fit that uses it. Look a setting up here
when a guide page names it, or before you change one. [Methods and learners](methods-learners.md)
explains how to choose among them.

You can pass a setting in two ways. Give `estimate` the keyword in the "keyword" column, or build
the group object and pass it inside a method object. These two give the same fit:

```python
from sklearn.linear_model import LinearRegression

from cleverly import CrossFitting, ModelSpec, TMLEMethod

by_keyword = dict(n_folds=5, cross_fit=True, outcome_learner=LinearRegression())
by_object = TMLEMethod(
    models=ModelSpec(outcome_learner=LinearRegression()),
    cross_fitting=CrossFitting(n_folds=5, enabled=True),
)
```

Pass `**by_keyword` or `method=by_object` to `effect.estimate`, where `effect` is the object
`study.identify(...)` returned ([quickstart](../getting-started/quickstart.md)). The usual groups
are `ModelSpec`, `CrossFitting`, `Targeting`, `Inference` and `Runtime`.
[Riesz TMLE](#riesz-tmle) uses `RieszTargeting` for the correction step.

The "used on" column names the fits that read the setting: *point* is a single treatment decision
(`PointTreatment`), *over time* treatments or outcomes recorded at several times, including a time
to an event checked at set times, *exact times* a `TimeToEvent(grid="continuous")` fit, *trial* a
trial with external data, and *dose curve* the average outcome across a range of doses
(`DoseResponseCurve`). A kind of fit not in that column raises an error when you change the setting
from its default.

## Models and learners: `ModelSpec`

Every learner slot takes an unfitted scikit-learn estimator. `None` uses the default library, a
Super Learner that weighs boosting, a random forest and a lasso by their cross-validated fit,
plus two dose candidates when it classifies a continuous dose's density ratio.
You [choose and validate the learners](methods-learners.md#choosing-and-checking-learners)
on your data, even when you use the defaults.

| setting | keyword | default | used on | what it changes |
| --- | --- | --- | --- | --- |
| `outcome_learner` | `outcome_learner` | `None` | point, over time, trial, dose curve, mediation | the model of the outcome given the treatment and the covariates; on a time to an event checked at set times, the model of the event (or, under `survival_model="hazard"`, of its hazard, the event's chance at each time among those at risk) |
| `treatment_learner` | `treatment_learner` | `None` | point, over time, exact times, trial, dose curve, mediation | the model of who gets each treatment option, at each time over time |
| `missingness_learner` | `missingness_learner` | `None` | point, trial | the model of whose outcome is observed, and of whose treatment is observed when a missing treatment is declared |
| `intermediate_learner` | `intermediate_learner` | `None` | point, mediation | the model of the variable after treatment that a controlled direct effect holds fixed, or of the mediator-outcome confounder of a mediation fit |
| `pseudo_learner` | `pseudo_learner` | `None` | over time, mediation | the regression that works backward through the times, with a real-valued target; in a mediation fit, the regressions of its two intermediate targets on the treatment and covariates |
| `mediated_treatment_learner` | `mediated_treatment_learner` | `None` | mediation | the model of who gets each treatment given the mediators and the covariates. `None` uses the treatment learner |
| `mediated_intermediate_learner` | `mediated_intermediate_learner` | `None` | mediation | the model of the mediator-outcome confounder given the treatment, the mediators and the covariates. `None` uses the intermediate learner |
| `censoring_learner` | `censoring_learner` | `None` | over time | the model of who stays in follow-up |
| `competing_learner` | `competing_learner` | `None` | over time | the model of the competing event that `eliminate=` prevents. `None` uses the censoring learner |
| `sampling_learner` | `sampling_learner` | `None` | point | the model of who entered the measured subsample of a two-phase cohort, from the columns recorded on everyone, fitted when no `sampling_probability=` is declared ([two-phase and case-control samples](data-design.md#two-phase-and-case-control-samples)) |
| `phase_one_learner` | `phase_one_learner` | `None` | point | the model that predicts each unit's contribution to the estimate from the columns recorded on everyone, in a two-phase cohort |
| `density_bins` | `density_bins` | `None` | point, over time, dose curve | the requested number of starting intervals for a continuous dose. `None` grows with the sample. [Ties and refinement](policies.md) can change the final count |
| `ratio` | `ratio` | `None` | point, over time | how a dose policy's density ratio is estimated: `"density"` or `"classifier"`. `None` chooses per fit |
| `screen_treatment` | `screen_treatment` | `False` | point | keep in the treatment model only the covariates that predict the outcome with the treatment held fixed |
| `min_retain` | `min_retain` | `None` | point | the fewest covariates screening keeps. `None` is a twentieth of the effective sample size, rounded up and capped at the number of covariates |
| `hazard_pooling` | `hazard_pooling` | `'node'` | over time | one censoring model per time (`"node"`), or one pooled over every time (`"pooled"`) |
| `outcome_by_arm` | `outcome_by_arm` | `False` | point | one outcome model per treatment option, each fitted on that option's rows |
| `survival_model` | `survival_model` | `None` | over time | how a survival curve is modelled: `"iterated_mean"` regressions or `"hazard"` targeting. `None` is the method's own choice |
| `hazard_library` | `hazard_library` | `None` | exact times | the candidate models of each event's hazard, one chosen by cross-validation. `None` is three Cox models |
| `censoring_library` | `censoring_library` | `None` | exact times | the same, for the hazard of leaving follow-up |

Inside each training set, screening runs a cross-validated lasso that asks which covariates predict
the outcome once the treatment is accounted for, as R's `tmle` does. It keeps those, and adds the
next strongest until it has `min_retain`. Screening picks the covariates the fit adjusts for from
the data, so report it. If it drops a common cause of treatment and outcome, the answer leans on the
outcome model being right ([covariate
screening](../technical-reference/point-treatment-tmle.md#covariate-screening)).

The [density-ratio route](../technical-reference/scope-and-refusals.md#density-ratio-route) states
which `ratio` a fit picks under `None`.

## Folds: `CrossFitting`

Outer folds give each row a prediction from models trained without it (cross-fitting).

| setting | keyword | default | used on | what it changes |
| --- | --- | --- | --- | --- |
| `enabled` | `cross_fit` | `True` | point, over time, exact times, trial, dose curve, mediation | whether each row's predictions come from models trained without that row |
| `n_folds` | `n_folds` | `10` | point, over time, exact times, trial, dose curve, mediation | the number of outer folds |
| `learner_folds` | `learner_folds` | `5` | point, over time, exact times, trial, dose curve, mediation | the folds a Super Learner uses inside each training set to weigh its candidates |
| `repeats` | `repeats` | `1` | point, over time | independent fold draws, combined by their median; the value of a treatment rule learned from the data combines them by their mean |
| `stratify_by` | `stratify_folds` | `'none'` | point | fold stratification, which no fit applies yet: a cross-fitted fit refuses any value but `"none"`, and an in-sample fit (`cross_fit=False`) ignores it |
| `targeting_scheme` | `targeting_scheme` | `'pooled'` | point | one correction step over all folds (`"pooled"`), or one per fold (`"fold"`) |
| `fold_evaluation` | `cv_evaluation` | `False` | point | also report the estimate evaluated fold by fold |
| `split_plan` | `split_plan` | `None` | point, trial | reuse the outer folds of an earlier fit |

[Two fold layers](methods-learners.md) explains the two layers and the refusals, and
[CV-TMLE and cross-fitting](../technical-reference/cv-tmle.md) states the contracts.

## The correction step: `Targeting`

After the models are fitted, a correction step uses the treatment model to remove the bias the
outcome model leaves. The rounds drive the score, an average over the rows that measures the
bias left, toward zero.

| setting | keyword | default | used on | what it changes |
| --- | --- | --- | --- | --- |
| `fluctuation` | `fluctuation` | `'logistic'` | point, dose curve | the form of the correction: `"logistic"` keeps predictions inside the outcome's range, `"linear"` does not |
| `algorithm` | `targeting` | `'iterative'` | point, over time | repeat the correction until the score is near zero (`"iterative"`), or take small steps along one path (`"one_step"`) |
| `g_bounds` | `g_bounds` | `'auto'` | point, over time, exact times, trial, mediation | the cap on extreme treatment probabilities. `"auto"` uses 5/(√n log n) for most quantities and 0.025 for the effect among the treated (ATT) or untreated (ATC). Over time it caps each cumulative probability from below at the smaller of 0.01 and 5/(√n log n), which is 0.01 up to about 3,700 units |
| `q_bounds` | `q_bounds` | `None` | point, over time, dose curve, mediation | the known range of a continuous outcome. A cross-fitted fit of a continuous outcome raises an error without it, and a mediation fit does so without cross-fitting too; give the range the outcome can logically take |
| `nuisance_bound` | `nuisance_bound` | `0.01` | point | the smallest fitted chance of an observed outcome (and of the intermediate variable's level a direct effect fixes). On a fit with missing outcomes, missing treatments or an intermediate variable, a value above `0.01`, the floor every study ran, goes beyond the study settings |
| `submodel_alpha` | `submodel_alpha` | `'auto'` | point, over time, mediation | how close to the ends of its range a logistic correction lets a predicted outcome start. `"auto"` reads the limit off the observed outcomes, so a rare event or a wide `q_bounds` does not move the estimate. A number sets fixed limits, `1 - submodel_alpha` and `submodel_alpha` ([the outcome floor](../technical-reference/point-treatment-tmle.md#the-outcome-floor)). Linear corrections ignore it. Use `alpha` for the interval level and `g_bounds` for treatment probabilities |
| `target_weights` | `target_weights` | `False` | point | whether observation weights enter the correction |
| `step_size` | `step_size` | `0.001` | point, over time, exact times | the step of `algorithm="one_step"`. On the working model or the conditional contrast of a point treatment it is measured in [the design's own scale](../technical-reference/point-treatment-tmle.md#columns-the-user-codes) |
| `max_iter` | `max_iter` | `20` | point, over time, exact times | the most correction rounds. A point or over-time fit that stops before its score equations are solved carries a caution |
| `tol` | `tol` | `1e-10` | point, over time, exact times, mediation | the tolerance of the default stopping rule |
| `stopping` | `stopping` | `'relative'` | point, over time | the rule that decides the correction is done: `"relative"`, or the `tmle3` rules `"scaled_var"` and `"sample_size"` |
| `step_bound` | `step_bound` | `None` | point, over time | the longest step of one round. On a working model, also over time, and on a conditional contrast it is measured in [the design's own scale](../technical-reference/point-treatment-tmle.md#columns-the-user-codes). `None` takes the full step. A bound too short for the walk to finish within `max_iter` leaves the score unsolved, so check the remaining score |
| `step_search` | `step_search` | `True` | point, over time | under `step_bound`, search for the best step length |
| `iterate` | `iterate` | `'last'` | point, over time | report the last round (`"last"`) or the round with the smallest score (`"best"`). For a working model or a conditional contrast with `step_bound`, `"best"` keeps the round that meets the stopping rule if one does |
| `conditional_form` | `conditional_form` | `'arm_mean'` | point | how the ATT and ATC average after the correction; `"known_score"` needs declared treatment chances |
| `isotonic` | `isotonic` | `False` | over time | keep the risk curve and its band from going down over time |
| `ratio_trim` | `ratio_trim` | `None` | over time | trim per-time density ratios at this quantile. A trim that moves a ratio removes the interval |
| `node_bounds` | `node_bounds` | `None` | over time | a declared outcome range at chosen times |
| `sampling_bounds` | `sampling_bounds` | `None` | point | the smallest fitted, declared or adjusted chance of entering the measured subsample of a two-phase cohort. `None` uses 5/(√n log n) at the cohort size |
| `norm` | `norm` | `None` | exact times | how the correction weighs the estimates at the different times when it chooses its direction: by their covariance (`None`), their variances alone, or equally |

[Targeting and bounds](methods-learners.md) describes the main choices, and
[stopping rules, step bound and best iterate](../technical-reference/point-treatment-tmle.md#stopping-rules-step-bound-and-best-iterate)
states their contracts.

## Intervals and bands: `Inference`

| setting | keyword | default | used on | what it changes |
| --- | --- | --- | --- | --- |
| `alpha` | `alpha` | `0.05` | point, over time, exact times, trial, dose curve, mediation | one minus the confidence level: `0.05` gives 95% intervals |
| `n_bootstrap` | `n_bootstrap` | `0` | point, over time, exact times | full-refit bootstrap replicates. `0` runs none; a positive count adds a bootstrap standard error and interval beside the usual interval |
| `bootstrap_resampling` | `bootstrap_resampling` | `'auto'` | point, over time | resample rows (`"iid"`) or clusters (`"cluster"`). `"auto"` resamples clusters when the design declares them |
| `simultaneous` | `simultaneous` | `None` | point, over time, exact times, dose curve | whether a fit with several estimates adds a band that covers all of them at once. `None` is the method's own choice |
| `n_multiplier` | `n_multiplier` | `10000` | point, over time, exact times, dose curve | the random draws behind the band; fewer than `1 / alpha` are refused |
| `multiplier_kind` | `multiplier_kind` | `'mammen'` | point, over time, exact times, dose curve | the distribution of those draws |
| `band_scale` | `band_scale` | `'logit'` | point, over time, exact times | build the band of a probability on the logit scale, so it stays inside 0 to 1, or on the estimate's own scale (`"identity"`) |
| `band_reference` | `band_reference` | `'normal'` | point, over time, dose curve | the reference distribution of the band: normal, or a Student t for each estimate (`"t"`) |
| `bootstrap_interval` | `bootstrap_interval` | `'percentile'` | over time, exact times | the bootstrap interval: percentiles of the replicates, or bias-corrected and accelerated (`"bca"`) |
| `variance` | `variance` | `None` | over time, exact times | the variance behind the intervals; `None` is the fit's own. [How every method reports uncertainty](../technical-reference/inference.md) lists the choices |
| `cluster_variance` | `cluster_variance` | `'influence_curve'` | point, over time | the variance of a clustered fit: from each row's contribution, or refit once per left-out cluster (`"jackknife"`). Longitudinal TMLE takes `"jackknife"`, and point TMLE takes it when cross-fitted, without `cv_evaluation=True`, on at least 10 clusters; any other point fit refuses it |
| `replicate_variance` | `replicate_variance` | `'linearized'` | point, over time | the variance of a fit on a replicate-weight design (`replicates=`): the replicate columns applied to each row's contribution, or one refit per replicate column (`"refit"`: in-sample point TMLE with GLM learners and at least 15 design degrees of freedom, or in-sample longitudinal TMLE with GLM learners in every role). [Replicate-weight designs](data-design.md#replicate-weight-designs) says when to choose each |
| `calibrate_propensity` | `calibrate_propensity` | `True` | point | read the standard error and the arm counts of a TMLE fit at a calibrated treatment probability, which corrects intervals that run short where few treated rows sit in a large low-probability region; the estimate is unchanged. Other methods ignore it, and a fit over time refuses `False`. [Calibrated variance propensity](../technical-reference/inference.md#calibrated-variance-propensity) gives the method |

With `simultaneous=None` a fit with several estimates adds the band. Over time, where they fit only
an event outcome, DR-TMLE reports an interval for each estimate and no band, and collaborative TMLE
reports no interval. The collaborative TMLE strategies that select a model report no interval
either. A point fit with repeated outer splits and several estimates raises an error until you set
`simultaneous=False`. [How every method reports uncertainty](../technical-reference/inference.md)
states when each interval and band holds.

Each bootstrap replicate refits every model; [count the fits](methods-learners.md) before a long
run.

## Seeds, run labels and parallel jobs: `Runtime`

| setting | keyword | default | used on | what it changes |
| --- | --- | --- | --- | --- |
| `random_state` | `random_state` | `None` | point, over time, exact times, trial, dose curve, mediation | the seed of the folds, the learners and the resampling |
| `run_id` | `run_id` | `None` | point, over time, exact times, trial, dose curve, mediation | a label of your own, stored with the result |
| `n_jobs` | `n_jobs` | `1` | point, over time, exact times, trial, dose curve | how many model fits run at the same time |
| `threads_per_fit` | `threads_per_fit` | `None` | point, over time, exact times, trial, dose curve, mediation | the threads each model fit may use inside its numerical libraries; `None` keeps the setting in force, by default each library's own count. [Use more cores](run-time-and-memory.md#use-more-cores) |
| `max_memory_bytes` | `max_memory_bytes` | `None` | point, over time, exact times, trial, dose curve | the memory budget a fit checks before any model is fitted (a trial fit checks it again once its working models are chosen, and a Riesz-representer fit checks a rare large linear program when it runs); on a point treatment the `TMLE` fit of a single binary or categorical treatment reads it, and so do a continuous dose under fixed policies, a [model of the effect over a continuous dose](estimands.md) and the smoothed dose-response curve, the Riesz-representer TMLE reads it on a point treatment and over time, and the fits [the memory section](run-time-and-memory.md#set-a-memory-limit) names refuse it; `None` reads the free memory, and a continuous-time fit keeps at most 2 GiB of reusable blocks beside its working peak. It changes how a fit runs, never what it returns |
| `keep_learners` | `keep_learners` | `False` | point, over time, trial, dose curve | keep each fold's fitted model on the result as `result.fitted_learners`. It changes what the result holds, never what it reports; [keep the fitted models](methods-learners.md#keep-the-fitted-models) |

`threads_per_fit=None` reads [`cleverly.learners.set_thread_limit`](../api/learners.md), whose
default the environment variable `CLEVERLY_THREAD_LIMIT` sets, or an enclosing
`thread_limit` block.

## Method options

`TMLEMethod` (the default, targeted maximum likelihood estimation), `SDRMethod` (sequential
doubly robust), `IPSIMethod`
(incremental propensity scores) and `GComputationMethod` (sequential g-computation) take no options
of their own.

### Riesz TMLE

`RieszTMLEMethod` requires `RieszTargeting` for its correction step. Passing `Targeting` raises
`MethodConfigurationError` when you build the method. Both forms below limit the correction
to 23 iterations.

```python
from cleverly import RieszTargeting, RieszTMLEMethod

by_object = RieszTMLEMethod(targeting=RieszTargeting(max_iter=23))
by_keyword = dict(method="riesz_tmle", max_iter=23)
```

Pass `method=by_object` or `**by_keyword` to `effect.planned_fits` or `effect.estimate`.
The separate `max_iter` in `DirectRiesz(tuning="appendix", max_iter=...)` limits the
passes used to learn the weights.

The `representer` option chooses [where the correction weights come from](capabilities.md#weights-learned-without-a-treatment-model).
The default, `DirectRiesz()`, learns them directly. `AnalyticRepresenter()` uses fitted
treatment and, where needed, observation models. A `ProvidedRepresenter` declaration requires
`split_plan` to match the folds used to compute the supplied weights.
[Fitting with supplied weights](../api/methods.md#riesz-representer-tmle) is not yet implemented.

### Collaborative TMLE

`CollaborativeTMLEMethod` chooses the treatment model with the data.

| setting | default | what it changes |
| --- | --- | --- |
| `strategy` | `'greedy'` | how candidate treatment models are built and chosen ([methods and learners](methods-learners.md) compares them) |
| `preorder` | `None` | a rule that orders the covariates before an ordered search |
| `ordering` | `None` | an explicit covariate order |
| `candidates` | `None` | explicit nested adjustment sets for a discrete search |
| `selection_folds` | `5` | the folds that score each candidate |
| `selection_inner_folds` | `2` | the inner folds a learner uses during the selection |
| `loss` | `'auto'` | the loss that scores candidates |
| `penalty` | `True` | whether a larger candidate pays a complexity penalty |
| `selection_estimand` | `None` | the quantity the selection targets. `None` selects for the average the study estimates, such as `'rr'` for a risk ratio, and is `'ate'` for any other question. Over time it selects for each treatment option |
| `oat_design` | `None` | the treatment design of `strategy="oat"`; `None` fits one model per treatment option |
| `lambdas` | `None` | the penalty grid of `strategy="lasso"`, or the penalty pair of `strategy="derivative"` |
| `treatment_candidates` | `None` | the declared learners of `strategy="learners"`, least to most flexible |
| `selection_split` | `None` | fold labels that replace the random selection split |
| `patience` | `None` | stop scoring after this many candidates fail to beat the best |

### DR-TMLE

`DRTMLEMethod` adds equations that keep the interval valid when one of the two models is wrong,
provided the other is right and its reduced regressions fit well.

| setting | default | what it changes |
| --- | --- | --- |
| `guard` | `('Q', 'g')` | which extra equations to solve: `'Q'` against a wrong outcome model, `'g'` against a wrong treatment model |
| `reduction` | `'univariate'` | the form of the reduced regressions, which regress the outcome and the treatment on each other's fitted values: `"univariate"` or `"bivariate"` |
| `reduced_outcome_learner` | `None` | the reduced regression of the outcome |
| `reduced_treatment_learner` | `None` | the reduced regression of the treatment |
| `reduced_mechanism_residual_learner` | `None` | the reduced regression of the treatment model's residual |
| `reduced_crossfit` | `'foldwise'` | keep each fold's reduced regressions apart from its data (`"foldwise"`), or R `drtmle`'s pooled form (`"pooled"`) |
| `update_order` | `'drtmle'` | the order of the extra updates |
| `evaluation` | `None` | separate data for a companion fit |
| `randomized` | `False` | whether treatment was randomized, for a fit with missing outcomes |

A guarded difference projection makes one pass. Leave `update_order=` and `max_outer=` at their defaults.

[Doubly-robust inference](../technical-reference/dr-tmle/index.md) states each option's contract.

### Adaptive-propensity IPTW

| setting | default | what it changes |
| --- | --- | --- |
| `form` | `'targeted'` | report the weighted mean at the adjusted treatment model (`"targeted"`) or the one-step correction (`"one_step"`) |
| `reduced_outcome_learner` | `None` | the regression of the outcome on the fitted treatment probability; `None` takes `outcome_learner` |

[Adaptive-propensity IPTW](../technical-reference/adaptive-iptw.md) explains this inverse
probability weighting (IPTW) and when it reports an interval.

### Adaptive TMLE for a trial with external data

| setting | default | what it changes |
| --- | --- | --- |
| `form` | `'cv'` | choose the working models on the other folds (`"cv"`), or on every row (`"pooled"`) |
| `working_basis` | `None` | the covariate terms the working models choose from |
| `source_learner` | `None` | the model of who is in the trial; `None` takes `treatment_learner` |
| `force_arm` | `False` | leave the treatment column of the bias model unpenalized, as the `atmle` package does |

[A small trial with external data](trial-with-external-data.md) shows the options in use.

### EP learner

`EPMethod` fits how the effect varies with chosen columns, the effect modifiers, without a fixed
formula ([conditional effects](conditional-effects.md#fit-the-effect-without-choosing-a-basis)).

| setting | default | what it changes |
| --- | --- | --- |
| `sieve` | `None` | the smooth functions that correct the curve; `None` chooses their number by cross-validation |
| `final_learner` | `None` | the model of the curve on the effect-modifier columns |

### Sequential IPW

`IPWMethod` weights each row by its inverse treatment probabilities over time
([report the sequential baselines](longitudinal-estimators.md#report-the-sequential-baselines)).

| setting | default | what it changes |
| --- | --- | --- |
| `normalization` | `'hajek'` | divide the weighted sum by the sum of the weights (`"hajek"`) or by the number of rows (`"horvitz_thompson"`) |

### Parametric g-formula

`ParametricGFormulaMethod` simulates each row's covariate history under the plan from fitted models
([simulate the parametric g-formula](longitudinal-estimators.md#simulate-the-parametric-g-formula)).

| setting | default | what it changes |
| --- | --- | --- |
| `n_draws` | `10` | the simulated histories per row behind the estimate |
| `n_derivative_draws` | `None` | the simulated histories behind the derivatives; `None` takes the larger of `n_draws` and 10 |
| `covariate_types` | `None` | the type of each time-varying column |
| `covariate_learner` | `None` | the model of every time-varying covariate; `None` is a main-terms GLM |
| `hazard_learner` | `None` | the model of every hazard of a survival outcome; `None` is a GLM |

## Where a method changes a default

| setting | where | default there |
| --- | --- | --- |
| `n_folds` | `AdaptiveTMLEMethod` | `5` |
| `enabled` | `GComputationMethod` | `False` |
| `enabled` | `IPWMethod` | `False` |
| `enabled` | `ParametricGFormulaMethod` | `False` |
| `simultaneous` | `CollaborativeTMLEMethod` over time | `False` |
| `survival_model` | `CollaborativeTMLEMethod` over time | `'hazard'` |
| `simultaneous` | `DRTMLEMethod` over time | `False` |
| `survival_model` | `DRTMLEMethod` over time | `'hazard'` |
| `max_iter` | `DRTMLEMethod` over time | `200` |
| `max_iter` | exact times | `500` |
| `step_size` | exact times | `0.1` |
| `tol` | exact times | `None` |

On exact times, `tol=None` stops the correction once each score's mean divided by its standard
deviation is at most 1/(√n log n). `GComputationMethod`, `IPWMethod` and
`ParametricGFormulaMethod` also fit a main-terms GLM for every learner left at `None`, in place of
the default library ([report the sequential baselines](longitudinal.md)).

Before reporting an interval, read the [cautions](reading-output.md#cautions) for your fit.

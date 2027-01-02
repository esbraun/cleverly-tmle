# What cleverly can estimate

`cleverly` estimates causal effects with targeted maximum likelihood estimation (TMLE) and related
estimators. The main ones fit a model of the outcome and a model of who gets the treatment, then
runs a correction step that uses the treatment model to remove the bias the outcome model leaves.
For the most common question, whether a yes/no program changed an outcome on average, ask for
`ATE`. The [full list of methods](../technical-reference/index.md) gives the theory and evidence
behind each row. Most rows run through `CausalStudy`, the main entry point; a few call an estimator
directly.

Each row names the design (the data you describe, such as `PointTreatment`) and the estimand (the
quantity you ask for, such as `ATE`). Most answers are causal only if the data record every common
cause of the treatment and the outcome (and of dropout), and every kind of person had a real chance
of each option compared. Some questions, such as changing the odds of treatment, relax the second
condition; each row's guide page states what its answer needs. `cleverly` marks a result
experimental when no validation study covers its setup, and some setups report no interval; each
row's links say which.

The first two headings sort the questions by the shape of your data, as the
[examples](../examples/index.md) do. Fitting choices and figures that apply to any design come
after the designs.

## One treatment, outcome measured once

These rows take a `PointTreatment` design: one treatment, chosen once, and an outcome measured
afterwards. The mediation row takes a `MediatedTreatment` design, which also names the mediators.
The trend and learned-rule rows also apply to a treatment that repeats.

### Average effects and plans

| question you ask | what to ask for | where to read |
| --- | --- | --- |
| What would the average outcome be if everyone got each option (each arm), and how do the options compare? | `CounterfactualMean`, `ATE`, `RiskRatio`, `OddsRatio`, and multi-arm contrasts | [arm-indexed questions](estimands.md#arm-indexed-questions); [theory](../technical-reference/point-treatment-tmle.md#counterfactual-means-and-arm-contrasts) |
| What was the effect among the people who got the treatment, or among those who did not? | `ATT`, `ATC` | [arm-indexed questions](estimands.md#arm-indexed-questions); [theory](../technical-reference/point-treatment-tmle.md#conditional-population-effects) |
| How much of the outcome would go away if no one were exposed? | `NaturalCourseMean`, `PopulationAttributableRisk`, `PopulationAttributableFraction` | [arm-indexed questions](estimands.md#arm-indexed-questions); [theory](../technical-reference/point-treatment-tmle.md#population-interventions) |
| What if everyone followed a rule, such as "treat when the score is above 5"? | `RegimeMean`, `RegimeContrast` with a plan: `Static` (treat everyone, or no one) or `Rule` | [known regimes](estimands.md#known-regimes); [theory](../technical-reference/point-treatment-tmle.md#known-regimes) |
| What if treatment were assigned at random with chances I choose? | `RegimeMean`, `RegimeContrast` with a `Stochastic` plan | [known regimes](estimands.md#known-regimes); [theory](../technical-reference/point-treatment-tmle.md#known-regimes) |
| How does the average outcome trend across options, or across plans over time, summarized by a line or curve? | `MSMProjection`, a marginal structural model (a line or curve across the options) | [marginal structural models](estimands.md#marginal-structural-models); [summarize several plans with a trend line](longitudinal-plans.md#summarize-several-plans-with-a-trend-line); [theory](../technical-reference/msm-projections.md) |
| How well would a treatment rule learned from these data work, and how does it compare with a fixed plan? | `LearnedRuleValue`, `OptimalRuleValue` (the best possible rule), `LearnedRuleContrast`, `OptimalRuleContrast`; for rules learned over two or more treatment times, `LTMLE(regimens=LearnedRegimen())`, called directly (experimental) | [learned treatment rules](learned-rules.md); [declare a dynamic rule](longitudinal-plans.md#declare-a-dynamic-rule); [theory](../technical-reference/point-treatment-tmle.md#learned-rules) |

### Dose shifts and odds changes

| question you ask | what to ask for | where to read |
| --- | --- | --- |
| What if everyone's dose were raised by a fixed amount, or capped? | `ModifiedTreatmentPolicy`, `ModifiedTreatmentPolicyEffect` | [modified treatment policies](policies.md#modified-treatment-policies); [theory](../technical-reference/point-treatment-tmle.md#modified-treatment-policies) |
| The treatment has several continuous parts, such as a price and a discount | `ModifiedTreatmentPolicy` on a treatment with several columns | [modified treatment policies](policies.md#modified-treatment-policies); [theory](../technical-reference/point-treatment-tmle.md#vector-treatments) |
| The changed dose must stay inside limits you declare, or uses a cap learned from the data | `ModifiedTreatmentPolicy` with `treatment_support=` on the design, or a cap tuned on the data | [modified treatment policies](policies.md#modified-treatment-policies); [theory](../technical-reference/longitudinal-tmle.md#modified-treatment-policies-at-a-node) |
| What if everyone's odds of treatment were doubled? | `IncrementalMean`, `IncrementalEffect` | [incremental propensity-score interventions](policies.md#incremental-propensity-score-interventions); [theory](../technical-reference/point-treatment-tmle.md#incremental-propensity-score-interventions) |
| The same, for a treatment with three or more levels | `Incremental` with one odds factor per level | [incremental propensity-score interventions](policies.md#incremental-propensity-score-interventions); [theory](../technical-reference/point-treatment-tmle.md#incremental-propensity-score-interventions) |
| How does the average outcome change across a range of doses? | `DoseResponseCurve`, with intervals and one band over the range | [a curve over a continuous dose](policies.md#a-curve-over-a-continuous-dose); [theory](../technical-reference/dose-response.md) |

### Effects that change with a covariate

| question you ask | what to ask for | where to read |
| --- | --- | --- |
| How does the effect change with a baseline column? | `ConditionalContrast` on columns you choose (the basis), with a curve, a band over the whole curve, and a test that the effect varies | [conditional effects](conditional-effects.md); [theory](../technical-reference/conditional-effects.md) |
| The same, letting the data choose the shape of the curve | `ConditionalContrast` with the efficient plug-in (EP) learner `EPMethod`, which reports no interval | [fit the effect without choosing a basis](conditional-effects.md#fit-the-effect-without-choosing-a-basis); [theory](../technical-reference/conditional-effects.md) |
| Does a priority score put the people who benefit most first? | `effect.targeting_curve`, the gain over random choice | [check how well a score ranks who to treat first](conditional-effects.md#check-how-well-a-score-ranks-who-to-treat-first); [theory](../technical-reference/conditional-effects.md#targeting-curves) |
| Does a score built elsewhere predict who benefits, and is one score better than another? | `effect.assess_score`, with `compare=` for two scores | [check a score fitted elsewhere](conditional-effects.md#check-a-score-fitted-elsewhere); [theory](../technical-reference/conditional-effects.md#external-scores) |

### Direct and indirect effects

| question you ask | what to ask for | where to read |
| --- | --- | --- |
| How much of the effect runs through a later variable (a mediator), and how much does not? | `InterventionalMediation` or `NaturalMediation` on a `MediatedTreatment` design | [direct and indirect effects](mediation.md); [evidence](../technical-reference/method-evidence/mediation-effects.md) |
| The same, for a change in the odds of treatment rather than a set treatment | `IncrementalMediation` on a `MediatedTreatment` design | [effects of making treatment more or less likely](mediation.md#effects-of-making-treatment-more-or-less-likely); [evidence](../technical-reference/method-evidence/incremental-mediation-effects.md) |

### Rank candidate exposures

| question you ask | what to ask for | where to read |
| --- | --- | --- |
| Which of several candidate exposures has an effect on the outcome you can detect, with p-values adjusted for testing many? | `rank_exposures`; `rank_exposures_plan` counts the model fits first | [rank candidate exposures](rank-exposures.md); [method](../technical-reference/validation-methods.md#exposure-ranking) |

### Known chances, samples and missing values

| question you ask | what to ask for | where to read |
| --- | --- | --- |
| The chance of treatment was set by design, as in a randomized trial. Can the analysis use it? | declare `treatment_probabilities=` on the design | [point treatment](data-design.md#point-treatment); [theory](../technical-reference/point-treatment-tmle.md#known-treatment-mechanism) |
| Only a sample chosen by design was fully measured: a subsample of a cohort, or cases and controls drawn separately | `phase_two=`, `phase_one=` and `sampling_probability=` on the design; `case_control=CaseControl(...)` | [two-phase and case-control samples](data-design.md#two-phase-and-case-control-samples); [theory](../technical-reference/point-treatment-tmle.md#two-phase-and-case-control-samples) |
| Some outcomes are missing, or you want the effect with a later variable held at one value (a controlled direct effect) | `missingness=` on the design; `ControlledDirectEffect` with `intermediate=` | [missing outcomes and missing treatments](data-design.md#missing-outcomes-and-missing-treatments); [controlled direct effects](estimands.md#controlled-direct-effects); [theory](../technical-reference/point-treatment-tmle.md#missing-outcomes-and-controlled-direct-effects) |

## Repeated treatments, or time until an event

### Treatments over time

These rows take a `LongitudinalTreatment` design (one row per person) or a `LongPanel` design (one
row per person and time): a treatment decided at several
times, with covariates measured between them.

| question you ask | what to ask for | where to read |
| --- | --- | --- |
| What would the end-of-study outcome be under each treatment plan? | `RegimeMean`, `RegimeContrast`; the default method, longitudinal TMLE | [declare temporal roles](longitudinal.md#declare-temporal-roles); [theory](../technical-reference/longitudinal-tmle.md#end-of-study-regimen-means) |
| The same, with an estimator that stays on target when, at each time, either the outcome model or the treatment model is right | `SDRMethod` | [fit the sequentially doubly robust estimator](longitudinal-estimators.md#fit-the-sequentially-doubly-robust-estimator); [theory](../technical-reference/longitudinal-tmle.md#the-sequentially-doubly-robust-estimator) |
| What do simpler estimators say, beside the targeted one? | `GComputationMethod` (outcome models alone), `IPWMethod` (weights alone) | [report the sequential baselines](longitudinal-estimators.md#report-the-sequential-baselines); [theory](../technical-reference/sequential-baselines.md) |
| What is the effect of each treatment time, and does it vary with a covariate? | `StructuralNestedMean`, a linear model of each time's effect, called directly | [estimate structural blips](longitudinal-estimators.md#estimate-structural-blips); [theory](../technical-reference/structural-dynamic-effects.md) |
| What is the best linear summary of how each treatment time's effect varies with the history, with no model for the effect? | `BlipProjection`, called directly | [summarize the effect of a node by its history](longitudinal-estimators.md#summarize-the-effect-of-a-node-by-its-history); [theory](../technical-reference/blip-projections.md) |
| Can I simulate forward from models of every covariate, or fix a continuous dose at each time? | `ParametricGFormulaMethod` | [simulate the parametric g-formula](longitudinal-estimators.md#simulate-the-parametric-g-formula); [theory](../technical-reference/parametric-gformula.md) |
| What if the odds of treatment were changed at every time? | `IncrementalMean`, `IncrementalEffect` with `IPSIMethod` | [estimate an incremental intervention over time](longitudinal-plans.md#estimate-an-incremental-intervention-over-time); [theory](../technical-reference/longitudinal-tmle.md#incremental-interventions-over-time) |
| The outcome is measured at every time, not only at the end | a design with repeated outcomes; the default method | [repeated outcomes](longitudinal.md#repeated-outcomes); [theory](../technical-reference/longitudinal-tmle.md#repeated-outcomes) |
| The same, with the sequentially doubly robust estimator | repeated outcomes with `SDRMethod` | [repeated outcomes](longitudinal.md#repeated-outcomes); [theory](../technical-reference/longitudinal-tmle.md#sdr-on-a-repeated-outcome) |
| The same, under a change in the odds of treatment | repeated outcomes with `IncrementalMean` and `IPSIMethod` | [repeated outcomes](longitudinal.md#repeated-outcomes); [theory](../technical-reference/longitudinal-tmle.md#ipsi-on-a-repeated-outcome) |
| How far does the evidence for analyses over time reach, in number of treatment times? | studies cover three to five times for a plan that sets the treatment, when you give the chances of treatment and of staying in the data; some other analyses have their own studies at three or more times; a fit no study covers is marked experimental | [long horizons](longitudinal.md#long-horizons); [theory](../technical-reference/longitudinal-tmle.md) |

### Time to an event

These rows take a `TimeToEvent` design, or a longitudinal design with an event outcome. Risks are
read at check times, such as days 30, 60 and 90, or at the exact event times. A person is
censored when follow-up ends before the event; a competing event, such as death before
readmission, prevents it.

| question you ask | what to ask for | where to read |
| --- | --- | --- |
| What is the risk of the event by each check time under each treatment? | `RegimeContrast` of two `Static` plans with `horizons=` on a `TimeToEvent` design, giving risk differences | [one treatment at the start and a time to an event](survival.md#one-treatment-at-the-start-and-a-time-to-an-event); [theory](../technical-reference/longitudinal-tmle.md#one-baseline-treatment-held-over-the-nodes) |
| The same, when treatment changes over follow-up, or when another event can come first | a longitudinal design with an event outcome; for competing events, `causes=` on `TimeToEvent` or a mapping of causes in `outcome=` on a longitudinal design | [treatments over time with an event outcome](survival.md#treatments-over-time-with-an-event-outcome), [when another event can come first](survival-competing-events.md); [theory](../technical-reference/longitudinal-tmle.md#survival-and-competing-risks) |
| What would the risk be had the competing event been prevented, or how much of the effect runs through the competing event? | `eliminate=` on the design; a `Separable` plan, which splits the treatment's effect on the two events | [ask what the risk would be had the other event been prevented](survival-competing-events.md#ask-what-the-risk-would-be-had-the-other-event-been-prevented), [separate a treatment's effect on two events](survival-competing-events.md#separate-a-treatments-effect-on-two-events); [theory](../technical-reference/longitudinal-tmle.md#survival-and-competing-risks) |
| Can the risk curve never dip, with one correction step for every check time at once? | `survival_model="hazard"` with `targeting="one_step"` | [keep the risk curve from dipping](survival-fitting.md#keep-the-risk-curve-from-dipping); [theory](../technical-reference/longitudinal-tmle.md#hazard-based-survival-targeting) |
| Can the data choose the treatment and censoring models? | `CollaborativeTMLEMethod` on a `TimeToEvent` design, which reports point estimates only | [let the data choose the treatment and censoring models](survival-fitting.md#let-the-data-choose-the-treatment-and-censoring-models); [theory](../technical-reference/collaborative-tmle.md#time-to-event-outcomes) |
| Can the risk interval stay valid when the event model, or the treatment and censoring models, are wrong? | `DRTMLEMethod` on a `TimeToEvent` design | [keep the interval when one set of models is wrong](survival-fitting.md#keep-the-interval-when-one-set-of-models-is-wrong); [theory](../technical-reference/dr-tmle/theorem.md#time-to-event-outcomes) |
| Can I use the exact event times instead of a grid? | `TimeToEvent(grid="continuous")`, which takes the default method only | [exact event times, without a grid](survival-exact-times.md); [theory](../technical-reference/continuous-time-survival.md) |
| What if the treatment changes at visits that fall at different times for each person? | `ContinuousLongitudinalTMLE`, fitted directly to one row per stretch between visits, with each plan giving the treatment at the start and at every later visit | [treatments that change at irregular visits](survival.md#treatments-that-change-at-irregular-visits); [theory](../technical-reference/continuous-time-longitudinal.md) |

## A trial with outside records

| question you ask | what to ask for | where to read |
| --- | --- | --- |
| Can outside rows, such as a registry, sharpen a small trial's estimate, correcting for how they differ? | `TrialWithExternalData`, `TrialATE` and `AdaptiveTMLEMethod`, the only method on this design | [a small trial with external data](trial-with-external-data.md); [theory](../technical-reference/adaptive-tmle.md) |

## Fitting choices and figures

### Choosing how to fit

| question you ask | what to ask for | where to read |
| --- | --- | --- |
| Can the data choose which covariates the treatment model uses? | `CollaborativeTMLEMethod`, for one treatment decided once; a risk curve has its own row under [time to an event](#time-to-an-event) | [collaborative TMLE](methods-learners.md#collaborative-tmle); [theory](../technical-reference/collaborative-tmle.md) |
| The default interval needs both models close to right. Can it hold when one is wrong? | `DRTMLEMethod`, for one treatment decided once; a risk curve has its own row under [time to an event](#time-to-an-event) | [DR-TMLE](methods-learners.md#dr-tmle); [theory](../technical-reference/dr-tmle/index.md) |
| Can I learn the weights of the correction directly, without a treatment model? | `RieszTMLEMethod`, for one treatment decided once or a treatment plan over time | [weights learned without a treatment model](#weights-learned-without-a-treatment-model); [theory](../technical-reference/riesz-tmle.md) |
| Can I estimate with treatment weights alone (IPTW), with no outcome model? | `AdaptiveIPTWMethod`, for one treatment decided once | [adaptive-propensity IPTW](methods-learners.md#adaptive-propensity-iptw); [theory](../technical-reference/adaptive-iptw.md) |
| How do I use my own scikit-learn models? | `outcome_learner=`, `treatment_learner=` and other `ModelSpec` settings | [learner choices](methods-learners.md#learner-choices); [theory](../technical-reference/nuisance-learners.md) |
| How are the models trained out of fold, and when are the folds reused? | `CrossFitting` | [two fold layers](methods-learners.md#two-fold-layers); [theory](../technical-reference/cv-tmle.md) |
| How does the correction step stop, and which other fitting options exist? | `Targeting`, `ModelSpec` | [settings reference](settings.md); [theory](../technical-reference/point-treatment-tmle.md#stopping-rules-step-bound-and-best-iterate) |
| How are intervals, bands, diagnostics and sensitivity analyses computed? | `Inference`; `result.diagnostics`, `result.sensitivity` | [results](results-assessment.md), [checks](assessment.md) and [sensitivity](sensitivity.md); [theory](../technical-reference/inference.md) |
| My survey publishes replicate weight columns. Can the interval use them? | `replicates=ReplicateDesign(...)`, `Inference(replicate_variance=)` | [study design](data-design.md#replicate-weight-designs); [theory](../technical-reference/replicate-weights.md) |
| How long will a fit take, and how do I make it faster or fit in memory? | `planned_fits`, `n_jobs`, `threads_per_fit`, `max_memory_bytes`, `RefutationCheckpoint` | [run time and memory](run-time-and-memory.md) |

### Weights learned without a treatment model

`method="riesz_tmle"` fits a point arm mean, an ATE, a risk or odds ratio, and a modified
treatment policy effect, with the outcome recorded on every row or missing at random. It also
fits the mean of a fixed or rule-based treatment plan over several time points, and the contrast
of two plans, with cross-fitting on. `representer=AnalyticRepresenter()` builds the weights from
the fitted treatment model. The default, `representer=DirectRiesz()`, learns the weights on the
same effects without a treatment or censoring model. Each training group needs at least
one person with positive weight. For a treatment plan, check this
[at each visit](../technical-reference/riesz-tmle.md#the-direct-representer) among the people
still at risk.

With the default direct representer and a binary outcome, both arm means, the ATE,
the risk ratio and the odds ratio read
`experimental` (`sparse_arm_plugin`), whether outcomes are complete or missing at random.
Without treatment probabilities, the fit cannot [check the effective number of rows in each arm](inference.md#treatment-groups-with-few-effective-rows).
If the fit converges and qualifies for inference, it reports intervals without adjusting
for the influence of individual rows.

With one round of cross-fitting, no sampling weights or clusters and the default direct weights,
[study row RZ01](../technical-reference/riesz-tmle.md#catalog-refusals-and-evidence) covers all
four types of effect with complete outcomes. RZ02 covers the arm means and ATE with outcomes
missing at random. A smooth policy matching RZ03 reads `supported` (`influence_curve`).
That study used a continuous outcome with declared bounds and a policy defined in one piece
over the declared treatment range.

The [study of treatment plans](../technical-reference/method-evidence/riesz-regimen.md)
covered two time points and a binary outcome with dropout. With one round of cross-fitting
and no sampling weights or clusters, the plan means and their contrast read supported at
the defaults for either kind of correction weight. Other settings over time read experimental
with one exception. A fit with `AnalyticRepresenter()` and `submodel="weighted"` matches
`LTMLE` exactly and takes its label.

`effect.available_methods()` gives the reason `riesz_tmle` refuses every other effect, and
[scope and refusals](../technical-reference/scope-and-refusals.md#riesz-representer-tmle) lists
them. When the
learned weights would need more than 4,096 basis columns at one time point, with the default
basis or your own, the fit stops before any model and suggests a shorter history, a smaller
basis or the analytic weights. Learned weights with `penalty`, `c2` or `inner_folds` changed
from their defaults, or with your own `Sieve` basis, read experimental, because no study ran
those settings.

With your own `Sieve`, choose a fixed size or a size rule. The fit refuses the
default `size="cv"`. An accepted fit gives a point estimate. Even if your size rule keeps growing,
the basis stops at the limits you set and may miss patterns in the weights. The fit therefore
withholds the standard error, confidence interval and p-value. Use `plugin_std_error` and
`plugin_interval` only as [diagnostics](../technical-reference/inference.md#inference-status).

On a point effect the numbers of `representer=AnalyticRepresenter()` equal those of
`method="tmle"` only when its targeting step solves. For a yes/no outcome with one value in a
whole arm, `riesz_tmle` stops with an error, while `method="tmle"` reports the point estimate
without an interval (`tests/unit/test_riesz_parity.py`). A constant cost in an arm also
removes the interval for estimates that use that arm. Over several time points the analytic
numbers equal those of `method="tmle"` when `riesz_tmle` is also given `submodel="weighted"`.
The default `submodel="covariate"` adjusts the same fit along another path, so its estimate
differs slightly (`tests/unit/test_riesz_longitudinal.py`).

A cross-fitted modified treatment policy effect with a missing outcome has no `method="tmle"`
numbers to match: `method="tmle"` refuses it, and roadmap
[X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants) records it as open for want of a
study. `riesz_tmle` fits it with either representer, because the theory of the missing-outcome
representer covers it with the policy in place of the arm. No registered study covers that fit,
so its estimates read experimental.

### Plotting a result

| question you ask | what to ask for | where to read |
| --- | --- | --- |
| Which figure shows the size of an effect, the overlap of the groups, the weights or the sensitivity analyses? | `cleverly.plotting`: `forest`, `overlap`, `weights`, `sensitivity` and ten more | [which plot answers which question](plots.md); [plotting reference](../api/plotting.md) |

## Why a request can be refused

A refusal often marks a scientific boundary rather than a missing feature. Every `CleverlyError` carries `error.refusal`, and `error.refusal.reason` holds one of
five codes.

| `error.refusal.reason` | meaning |
| --- | --- |
| `invalid_declaration` | the requested analysis cannot run on the declared sample or design |
| `different_estimand` | the requested option changes the causal question |
| `implementation_gap` | the method is well posed, and this package has no implementation yet |
| `inference_gap` | the estimate exists, and the requested uncertainty calculation is not derived |
| `api_redirection` | the feature exists through another argument or object |

Use `study.identify(target).available_methods()` to read each method’s reason before
fitting. The exception can add the method and question to that reason. Read
[how to read a refusal](../technical-reference/scope-and-refusals.md#how-to-read-a-refusal) for the
action that each code asks of you.
The list checks the design before training. For example, a fixed dose at a continuous
treatment visit rules out methods that require a shift. A shift asks a different question.
Two-phase and case-control corrections require ordinary point TMLE. The list cannot
foresee a failure that depends on the drawn training splits or fitted models.

Check the outcome before choosing a method. Risk ratios, odds ratios and the
population attributable fraction require a binary outcome. The same requirement
applies to a controlled direct effect on either ratio scale. With clusters and
baseline strata together, no collaborative TMLE strategy fits the design.

Read `only` for settings the method needs. For a separable effect, pass
`survival_model="hazard", targeting="one_step"` together. For a continuous outcome,
direct Riesz learning needs known outcome limits and cross-fitting. To fit in sample
where an analytic formula applies, import `AnalyticRepresenter` from `cleverly.riesz`
and pass `representer=AnalyticRepresenter(), cross_fit=False`.

For a continuous outcome with missing values, ordinary TMLE needs known
`q_bounds=(lower, upper)` for the natural-course mean and population attributable
risk, even with `cross_fit=False`. For a conditional contrast on the log ratio
scale with a continuous outcome, use `q_bounds=(0, upper)` only if the outcome
has that support.

Do not switch to a similarly named estimand to get around a refusal unless it is your question.

## What is not implemented

Mediation effects of a treatment with more than two levels under a change in its odds are roadmap
item [X5](../roadmap.md); the interventional, natural and incremental effects of a binary treatment
ship.
Learning an estimate's weights directly, without a treatment model (the Riesz representer), ships
for the effects in [weights learned without a treatment
model](#weights-learned-without-a-treatment-model); carrying it to other effects is roadmap item
[R2](../roadmap.md#r2-evidence-gated-riesz-catalog-expansion). Effects found from a causal graph
alone, front-door adjustment, instrumental variables (a variable that moves the treatment and
nothing else), and carrying an effect over to another population have no roadmap item and are
outside the current scope. The EP learner fits no target other than a conditional effect and a
learned rule ([conditional
effects](../technical-reference/conditional-effects.md)).

## Extending the package

:::{dropdown} Details: the protocols a contributor implements

The public protocols are `Estimand`, `IdentificationProvider`, `EstimationMethod`, and
`CausalResult`.

- A custom provider returns an `IdentifiedEffect` only when it can name the observed-data
  functional and its assumptions.
- A custom method declares which functionals it supports and returns a result with stable
  parameter keys.
- A new registered analytic target needs the oracle, Gateaux, remainder, and mutation evidence
  that the [evidence manifest](../technical-reference/evidence.md) describes. A typed wrapper
  certifies nothing.

:::

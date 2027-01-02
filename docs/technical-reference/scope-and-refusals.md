# Scope and refusals

A guarded DR-TMLE difference projection refuses `update_order="benkeser"` and any nondefault
`max_outer` as invalid declarations. [Both forms](conditional-effects.md#the-dr-tmle-projection)
make one pass.

`cleverly` refuses a composition it has not derived, rather than returning a convenient
approximation to a different estimand. This page says how to read such a refusal. It also tabulates
the one axis where the answer is least obvious: which surfaces take more than two treatment arms.

## How to read a refusal

A refusal is always *by name*. The keyword is accepted and rejected with a stated reason. It does
not arrive as an `unexpected keyword argument` that names none.

Every `CleverlyError` carries the record of its refusal in `error.refusal`. The record is a frozen
`Refusal` from `cleverly.exceptions`. `str(error)` prints `error.refusal.message()`.

| field | holds |
| --- | --- |
| `reason` | the `RefusalReason` code. The next table lists the five codes |
| `condition` | the sentences that state the failed condition |
| `alternative` | the sentence that names a working call, or `NO_ALTERNATIVE` when no call in the package answers the request. Only `invalid_declaration` may leave it empty |
| `roadmap` | the id of the [roadmap](../roadmap.md) item that tracks a missing capability, or `None` |

The `reason` of the record tells you where the problem is. That decides what to do about it.
A `RefusalReason` is a string enumeration, so `error.refusal.reason == "inference_gap"` is true
for an inference gap. The error class does not fix the code. Read `error.refusal.reason` and not
the class.

| code | where the problem is | what the message holds | what to do about it |
| --- | --- | --- | --- |
| `invalid_declaration` | in the declared sample or design | the failed condition | Correct the declaration, the data, or the design. The request is not well posed as declared |
| `different_estimand` | in the question | both questions: the one you asked and the one the option answers | Decide which question you mean. No flag produces the other, and one that quietly did would answer something nobody asked |
| `implementation_gap` | in this package | the alternatives and the roadmap item that tracks the gap | The parameter is well defined and nobody has written it here. Use the alternative, ask for it, compute it elsewhere, or contribute it. Proposed work is on the [roadmap](../roadmap.md) |
| `inference_gap` | in the uncertainty | the supported inference | The estimate exists, and the requested interval, p-value, or band is not derived. Report the supported inference |
| `api_redirection` | in the call | a working call | The feature exists through another argument or object. Make the call that the message names. This code does not mark a missing capability |

A capability row carries the same record before any call. A row of
`result.diagnostics.capabilities`, an `AssessmentItem`, and a `MethodAvailability` row of
`study.identify(target).available_methods()` each hold it in `refusal`. For these rows `refusal` is `None` when no refusal
applies.

When a method cannot estimate the identified functional, the admission check adds the
method and target to the condition. For example, a refusal for sequential regression on
an average treatment effect starts with `method 'sdr' cannot estimate ATE:`. The list also
reports design restrictions checked later by the engine. Those errors can give the
condition without a prefix.

A built-in `ValueError` or `TypeError` means a malformed argument, such as a wrong type or a value
out of range. It is an invalid declaration, and it carries no record. A misspelled keyword raises
`TypeError` for the same reason.

Some refused requests would run and return a plausible number whose target or interval is wrong.
The [Wrong by construction](#wrong-by-construction) section lists them. Read them as warnings about
the analysis, and not about this package's coverage.

A fit whose *data* cannot support what you declared is an `invalid_declaration` that the package
refuses where the problem arises. Examples are a regimen nobody followed and two absorbing causes
firing at one node. A known policy that can draw a level no fitted row of its node received is
another, and [known stochastic policies](longitudinal-tmle.md#known-stochastic-policies) states
why. Those are statements about the sample.

A level that some rows of the node received, and none after one treatment history that the policy
uses, is not refused. The fit runs, and it withholds the interval where the outcome model's error
there could matter. [Histories that no unit has](longitudinal-tmle.md#histories-that-no-unit-has)
gives the rule.

If followers with positive weight are at risk at a visit and none has the event, the fitted
hazard is zero. An iterated-mean regression at the same visit can carry events from later
visits, so its target can still vary. When a regression is constant at the boundary and the
fitted risk lies strictly between 0 and 1, an eligible `LTMLE` fit adds the node-variance
supplement to bound the error the visit can hide. Outside its reach, the fit withholds the
interval under `constant_node_plugin` and the warning names what it lacks.

A fitted risk of 0 or 1 has no interval. It takes `out_of_range_plugin` unless an earlier
status already withholds inference. A cost also loses its interval when all scored followers at
the reported visit have the same cost, even within one treatment level.
[A node with no event](longitudinal-tmle.md#a-node-with-no-event) gives the rule.

Cross-fitting narrows what the sample supports. Each outer fold fits its regressions and its
mechanism on its training rows alone, so every fold must carry the followers and treatment levels
that each node needs. The split reads no treatment and no outcome, so it cannot protect a rare
level. The package checks the realized draw instead, before the first learner, and the refusal
names no redraw. The [fold and outcome-scale rules](cv-tmle.md#fold-and-outcome-scale-rules) give
every such message.

The sections below list refusals by topic. Each table has a `code` column. The column holds the
code that the raise site assigns, so a section can hold rows of several codes.

| section | what it lists |
| --- | --- |
| [Not written yet](#not-written-yet) | refusals of the request, mostly `implementation_gap` and `inference_gap` |
| [Targeting and fitting option refusals](#targeting-and-fitting-option-refusals) | the refusals of `stopping=`, `step_bound=`, `iterate=`, `outcome_by_arm=`, `patience=` and `treatment_adjustment=` |
| [Experimental compositions](#experimental-compositions) | requests that run and carry the experimental label, and the ones that stay refused |
| [Replay-only unavailability](#replay-only-unavailability) | the omission codes of a result that cannot replay, all `invalid_declaration` |
| [Data-tuned caps](#data-tuned-caps) | the declarations and compositions a data-tuned policy cap refuses |
| [Known-score ATT and ATC](#known-score-att-and-atc) | the refusals of `conditional_form="known_score"` |
| [Refutation runs](#refutation-runs) | the refusals of `sample_limit=`, `sampling=`, `checkpoint=` and `planned_refits()` |
| [A different question](#a-different-question) | requests that ask for another estimand, mostly `different_estimand` |
| [Wrong by construction](#wrong-by-construction) | mistakes that would run and return a wrong number |

A fit that runs under a labelled inference status either shows its plug-in interval under the
experimental label or withholds it, and a call that needs the withheld interval raises. [Inference
status](inference.md#inference-status) lists every status, the fits that take it and what each
withholds, and `tests/unit/test_inference_status_registry.py` ties that table to the code.

### Not written yet

Most rows are gaps in coverage, and the message says so rather than implying the request was
ill-posed. A row marked `implementation_gap` names an
alternative and the roadmap item that tracks the gap. `tests/unit/test_refusal_codes.py` checks
that each such refusal names an item. A row marked `inference_gap` names an alternative, and the
roadmap item when one tracks the gap. A row marked `invalid_declaration` or
`api_redirection` names the declaration to correct or the call to make.

| refused | code | where |
| --- | --- | --- |
| missing-outcome `NaturalCourseMean`, PAR or PAF outside their two TMLE contracts | `implementation_gap`, `inference_gap`, `invalid_declaration`. The [subsection](#missing-outcome-natural-course-contracts) gives the code of each check | [missing-outcome natural-course contracts](#missing-outcome-natural-course-contracts) lists every refusal. [Observed-data extensions](point-treatment-tmle.md#missing-outcomes-and-controlled-direct-effects) defines both estimators, and [PAR and PAF with missing outcomes](point-treatment-tmle.md#par-and-paf-with-missing-outcomes) defines the stack |
| cross-fitted arm-indexed means and contrasts with missing outcomes outside the stacked CV-TMLE contract | `implementation_gap`, `inference_gap`, `invalid_declaration`. The [subsection](#missing-outcome-arm-indexed-contract) gives the code of each check | [missing-outcome arm-indexed contract](#missing-outcome-arm-indexed-contract) lists every refusal. [Stacked CV-TMLE for arm-indexed targets](point-treatment-tmle.md#stacked-cv-tmle-for-arm-indexed-targets) defines the estimator |
| `ConditionalContrast` with no working model, a basis read off the sample, a cross-validated sieve size, a shifted log ratio, a modifier outside the adjustment set, a continuous or vector treatment, `strata=` with an intermediate, a missing treatment with cross-fitting or with the EP method, `strata=` with the EP method or with a stratum whose working-model Gram matrix is singular, the missingness tilt, `tipping_gamma`, simulated confounding, marginal bounds or E-value of a projection, the omitted-variable bound of a log-ratio or stratified projection, a C-TMLE strategy other than the per-arm outcome-adaptive design, a DR-TMLE projection on the log ratio, with the bivariate reduction, missing data, `strata=`, the one-step update or a companion, the EP method, or a score that is not declared external | `implementation_gap` with roadmap [X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants) (a cross-fitted missing treatment), [X63](../roadmap.md#x63-missing-data-intermediates-and-designs) (an intermediate beside strata or the EP method), [X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator) (the sensitivity analyses), [X62](../roadmap.md#x62-other-dr-tmle-and-c-tmle-compositions) and [X51](../roadmap.md#x51-c-tmle-point-estimates-for-further-targets) (DR-TMLE and C-TMLE compositions) or [F5](../roadmap.md#f5-other-refused-c-tmle-and-dr-tmle-compositions) (the ones that need a derivation); `api_redirection`, `invalid_declaration`, `different_estimand`, `DataError` | [conditional effects refusals](conditional-effects.md#refusals) |
| a cross-fitted shift, incremental, regime, MSM, or controlled-direct-effect fit with missing outcomes (`delta=`) | `implementation_gap` | [the refusals a caller can meet](cv-tmle.md#the-refusals-a-caller-can-meet). The [hard-stop review](hard-stop-review.md) reads Díaz et al. (2023), Theorem 3, for the shift, regime, MSM and controlled-direct-effect targets. The incremental target waits on a source read. The package implements neither. The fit raises `CapabilityError` before any learner is fitted. The in-sample fit with `delta=` remains available, except for a continuous-dose MSM, which the next row refuses. [X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants) part (d) reopens it |
| a continuous-dose MSM with missing outcomes (`delta=`, or `PointTreatment(missingness=...)`) or with `intermediate=`, in sample or cross-fitted | `implementation_gap` | [MSM projections](msm-projections.md#variations). The package fits the continuous-dose fluctuation with regression weights $1/g$ at the observed dose. This composition also needs the response or intermediate mechanism there, in those weights and in the influence curve, and the package does not write it. `TMLE` raises `CapabilityError` before any learner. `CausalStudy.identify` raises it for `MSMProjection` with a missing outcome. `tests/unit/test_continuous_msm_mechanism_refusals.py` checks both. [X10](../roadmap.md#x10-continuous-dose-msm-with-a-second-mechanism) reopens it |
| on `ContinuousLongitudinalTMLE`: a policy other than a static level or a deterministic rule, a treatment with more than two levels, `rmtl()` or `rmst()`, `refute()`, the truncation curve, or a sensitivity analysis | `implementation_gap` for the policies, the levels and the refits; `api_redirection` for a restricted mean; `inference_gap` for a sensitivity analysis | [what is refused](continuous-time-longitudinal.md#what-is-refused) gives each text. The continuous-time submodel of a stochastic or modified policy is not written, and the treatment model at a visit is a binary logistic library; neither has a roadmap item. [X105](../roadmap.md#x105-negative-controls-generated-outcomes-and-resampling-for-continuous-time-fits) part (d) holds the refits; `validate()` and `assess()` run and name that refusal in their refutation items. An E-value reads one point exposure's risk ratio, and a sustained regime is not one. `tests/unit/test_continuous_longitudinal.py` checks each text |
| `DRTMLE` with cross-fitted missing outcomes at every `guard` including `guard=()`, `intermediate=`, fold-wise targeting, composition with `CTMLE`, `reduction="bivariate"` composed with `randomized=True`, `evaluation=` on the composite indicator, `targeting="one_step"` with `reduced_crossfit="foldwise"` on a cross-fitted fit at a non-empty `guard`, or `reduced_crossfit="foldwise"` with fewer than three requested folds | `implementation_gap`. `api_redirection` for `reduction="bivariate"` with `randomized=True`, and for `targeting="one_step"` with `reduced_crossfit="foldwise"`. `invalid_declaration` for fewer than three requested folds. Two realized folds after a design cap instead give a post-draw `DataError` for foldwise reduction | [DR-TMLE](../user-guide/methods-learners.md#dr-tmle), and the [DR-TMLE refusals](dr-tmle/supported-estimands.md#refused-by-name) |
| per-arm outcome-adaptive C-TMLE with missing outcomes but no missing outcome among recorded treatments | `invalid_declaration` | Cross-fitting with missing treatment fails first (`implementation_gap`). Otherwise, when outcomes are missing, the response model needs both response classes and the whole sample raises `CapabilityError` if no recorded treatment has a missing outcome. If only a training complement lacks a nonrespondent, the split raises `ValueError`. Fit with `cross_fit=False` in that case. |
| a declared missing treatment (`treatment_delta=`) with `att`, `atc`, `ey_obs`, `par`, `paf`, `incremental=`, `policies=`, `learned_rule=`, `intermediate=`, `cross_fit=True`, `randomized=True`, a declared known mechanism, a selector-based `CTMLE`, or a shared-design `oat` fit | `invalid_declaration` for `att`, `atc`, `ey_obs`, `par`, `paf`, `incremental=`, `policies=`, `randomized=True`, and a declared known mechanism. `implementation_gap` for the rest | [the composite indicator](dr-tmle/theorem.md#observational-missing-data-the-composite-indicator). The recording may depend on the treatment, so `P(A = a \| W)` is not identified, and the first seven read it. No composite derivation is written for a learned rule ([F27](../roadmap.md#f27-learned-policy-value-outside-the-published-conditions)) or a controlled direct effect. One gate in the shared preflight refuses each one by name before any learner. `CausalData` refuses `treatment_delta=` beside a continuous treatment as `invalid_declaration` for the same reason. `tests/unit/test_refusals_before_the_nuisance_fit.py` pins each refusal and a mutation that removes the gate. A cross-fitted `TMLE` waits on [X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants) part (c), and a cross-fitted `DRTMLE` on [F21](../roadmap.md#f21-other-missing-outcome-cv-tmle-variants). A selector-based `CTMLE` waits on [X51](../roadmap.md#x51-c-tmle-point-estimates-for-further-targets) part (d). A cross-fitted per-arm `oat` fit waits on [F19](../roadmap.md#f19-outcome-adaptive-c-tmle-generated-design-inference), which holds the cross-fitted outcome-adaptive construction. An in-sample per-arm `oat` fit reports a point estimate under [the per-arm contract](collaborative-tmle.md#baseline-strata-and-missing-data-in-the-per-arm-design) |
| a two-phase (`phase_two=`) or case-control (`case_control=`) sample beside an estimator other than the point `TMLE`, `id=`, a fold-evaluated, repeated, bootstrapped, stratified, intermediate, learned-rule, MSM, incremental, effect-modification, regime or natural-course fit, fold or weight targeting, a vector treatment or the classifier density-ratio route on a two-phase cohort, a missing outcome or treatment, `mechanism_law="sample"`, a learner without `sample_weight`, a fitted sampling probability of 1 on a row not declared certain, `weights=` beside a case-control sample, a non-binary outcome or an undeclared prevalence, and the placebo, generated-outcome, bootstrap and omitted-variable operations the designs do not cover | `implementation_gap` with roadmap [X7](../roadmap.md#x7-two-phase-and-outcome-dependent-sampling) for the compositions; `invalid_declaration` for the declarations | [two-phase and case-control samples](point-treatment-tmle.md#two-phase-and-case-control-samples) gives the code of each. Each refuses before any learner with the text of `two_phase.DESIGN_REFUSALS`. `tests/unit/test_two_phase.py` and `tests/unit/test_case_control.py` check them |
| an undeclared missing treatment value | `invalid_declaration` | the package does not infer a missing treatment from a missing value. `CausalData` raises `DataError` before any learner and names the declaration |
| a declared known treatment mechanism beside a continuous treatment, a vector treatment with a dose, or `policies=` with an explicit `ratio="classifier"`, and a declared `LTMLE` design that leaves a regimen unidentified | `implementation_gap` for a known density. `api_redirection` for `ratio="classifier"`. `invalid_declaration` for a regimen that no unit follows | [known treatment mechanism](point-treatment-tmle.md#known-treatment-mechanism). A known density is not supported, and the classifier learns the ratio that the declaration fixes. The default `ratio=None` resolves to the density route on such a fit ([density-ratio route](#density-ratio-route)). A declared zero on the arm a regimen needs leaves no unit able to follow it. Each refuses before any learner. `tests/unit/test_known_treatment_mechanism.py` and `tests/unit/test_known_node_mechanisms.py` pin the texts |
| baseline strata (`strata=`) with `targeting_scheme="fold"`, with `cv_evaluation=True` beside a target other than the arm or regime means, their contrasts and the learned-rule value, a missing outcome, an intermediate variable or `id=`, an incremental target with a stratum that lacks a treatment arm, an MSM whose design is singular inside a stratum, or a `DRTMLE` stratum with no trainable rows in some training complement | `implementation_gap` for fold targeting and fold evaluation. `invalid_declaration` for the three data conditions | [weights, strata, and clusters](point-treatment-tmle.md#weights-strata-and-clusters). Fold targeting fits the fluctuation on the validation rows. Montoya et al. (2023), Section 3.2, Step 2(c), publish that update, and the package does not implement it with strata ([X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants) and [X11](../roadmap.md#x11-learned-policy-follow-ups) part (h) hold its other compositions). [X61](../roadmap.md#x61-fold-targeting-and-fold-evaluation) part (b) holds fold targeting with strata. Fold evaluation with strata covers the arm and regime means, their contrasts and the learned-rule value on complete data with rows as the unit, and each other composition needs its own construction ([X28](../roadmap.md#x28-fold-evaluated-cv-tmle-with-baseline-strata)). A [gated study](method-evidence/fold-evaluated-strata.md) calibrates the arm means and the ATE, a [second gated study](method-evidence/learned-rule-strata.md) calibrates the learned-rule value with the plug-in rule, and the regime means read experimental. Ratios and MSM coefficients keep their X61 refusal under `cv_evaluation=True`. A drawn validation fold with no row of a stratum, or of an arm inside a stratum, is a data condition of that report. The other three are data conditions where the root may not exist or no regression is fittable. Each refuses before any learner. `tests/unit/test_refusals_before_the_nuisance_fit.py`, `tests/unit/test_fold_evaluated_strata_refusals.py`, `tests/unit/test_stratified_incremental_exact.py` and `tests/unit/test_stratified_msm_exact.py` check them. Beside the stratum without an arm, a fit at a level $z$ of an intermediate refuses with a `DataError` before any learner when the sample or a stratum holds no positive-weight row in an (arm, $Z = z$) cell it reads, with an observed outcome under `delta=` ([learned rules](point-treatment-tmle.md#learned-rules), "An intermediate held at each level") |
| the MNAR tilt, `missingness_tilt()` and `tipping_gamma()`, on a shift or incremental fit with missing outcomes | `implementation_gap` | [missingness tilt and tipping gamma](validation-methods.md#missingness-tilt-and-tipping-gamma). No derivation here covers the tilt of these parameters ([X57](../roadmap.md#x57-joint-intervention-axes-and-tilt-compositions) part (d)). Both entry points raise the sentence of `fit_wide_tilt_refusal`. Both capability rows read `unavailable` with that sentence before any call. `TestTheTiltRowsReadTheCallsPredicate` in `tests/unit/test_capability_row_predicates.py` checks each kind |
| an interval for the missingness tilt at $\gamma \neq 0$, and `tipping_gamma(use_ci=True)`, for a regime mean or contrast, an MSM coefficient, or any parameter of a `DRTMLE` fit (or one with `solved_corrections`), a `CTMLE` fit of any strategy, another estimator than `TMLE`, a composite missing-data route, or a fit with an intermediate | `implementation_gap`. `inference_gap` for a `DRTMLE` fit or one with `solved_corrections` | [targeted missingness tilt](validation-methods.md#targeted-missingness-tilt). The arm means, contrasts, `att`, `atc`, `rr`, `or`, `ey_obs`, `par` and `paf` of an ordinary `TMLE` fit are re-targeted at each $\gamma$ with their own influence curve. The rest keep the missing-at-random spread centred on the tilted point under the `plugin_` names, a diagnostic. A regime mean and an MSM coefficient have no derived tilted curve ([X57](../roadmap.md#x57-joint-intervention-axes-and-tilt-compositions) part (f)). The tilted parameter is not doubly robust in the outcome regression, so no tilted interval can inherit a `DRTMLE` fit's one-wrong-nuisance guarantee, and no roadmap item tracks it. A collaborative fit estimates its treatment mechanism only as far as the missing-at-random parameter needs, and that this suffices for the tilted parameter is not shown. `tipping_interval_refusal` gives each sentence, and the point search answers. `tests/unit/test_missingness_tilt_targeted.py` checks the regime, `DRTMLE` and `CTMLE` cases |
| a rule learner (`LearnedRule(loss="blip")`, `loss="weighted_classification"` or `loss="ep"`) on a treatment with more than two arms, or a learned rule beside another parameter axis (`policies=`, `incremental=`, `msm=`) | `implementation_gap` | [learned rules](point-treatment-tmle.md#learned-rules). Each request has a published source or a stated step, and no implementation here. `TMLE` raises `CapabilityError` before any learner. The plug-in rule `LearnedRule()` runs on more than two arms, as the argmax over every arm. A contrast with a known regime runs, and an arm estimand beside `learned_rule=` is an `api_redirection` to the known regime `Static(a)` ([contrasts with known regimes](point-treatment-tmle.md#learned-rules)). `CausalStudy.identify` raises it for a rule learner on a categorical treatment. A one-fold cross-fitted declaration meets the shared fold-policy refusal, and `CrossFitting(n_folds=1)` raises `MethodConfigurationError` at construction, before the estimand is known. An in-sample fit (`cross_fit=False`) is no refusal: it estimates the value of the one rule learned on every row, a different target ([one rule fitted on all rows](point-treatment-tmle.md#learned-rules)). [The refusals a caller can meet](cv-tmle.md#the-refusals-a-caller-can-meet) quotes each remedy. Every fit of the learned rule's own value that runs reads experimental ([the label](point-treatment-tmle.md#the-label-of-a-learned-rules-value)). [X11](../roadmap.md#x11-learned-policy-follow-ups) reopens them |
| a learned-rule value with a continuous treatment, a rule learner with `intermediate=`, `strata=` with `id=`, `repeats` above 1 with `id=`, the full-refit bootstrap, `CTMLE` or `DRTMLE`; and, on a learned-rule fit, the E-value and the missingness tilt, and `benchmark()` of a covariate that a rule reads | `implementation_gap`. `inference_gap` for the full-refit bootstrap. `invalid_declaration` for the benchmark | [learned rules](point-treatment-tmle.md#learned-rules). No reviewed source gives the result. The fit refuses before any learner. The `refute` tests that refit hold the realized fold rules fixed, and without an intermediate the placebo law gives every rule the value `E[Y]`. With `intermediate=` that value at level $z$ is $E_W E(Y \mid Z = z, W)$, so the placebo of a level reads against a TMLE of it with $Z$ as the treatment, descriptively, and refuses before any permutation when a baseline stratum holds no positive weight at one level of $Z$. Simulated confounding runs with the fold rules frozen too, and so does the omitted-variable bound with its limits, in every setting the fit admits. `benchmark()` refits with every fold rule held fixed, so it runs when no rule reads a dropped covariate; when one does, the short model would value the rules averaged over that covariate, another target ([benchmarks of learned-rule values](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)). A learned-rule fit with missing outcomes refuses too. The plug-in rule with `intermediate=` runs, and learns its rules at each level from the outcome regression at that level. A rule learner there would learn the rule of a blip that does not read $Z$. [X11](../roadmap.md#x11-learned-policy-follow-ups) parts (i2) and (j2) hold the mean over splits with clusters and the rule learners with an intermediate. [X28](../roadmap.md#x28-fold-evaluated-cv-tmle-with-baseline-strata) holds strata with clusters. [F27](../roadmap.md#f27-learned-policy-value-outside-the-published-conditions) holds the continuous treatment, the bootstrap, `CTMLE`, a fold-evaluated `DRTMLE` rule, missing outcomes, a missing treatment, the E-value and the tilt |
| `NaturalCourse()` outside a learned-rule fit: alone (`TMLE(interventions=[NaturalCourse()])`), beside known regimes without `learned_rule=`, in `RegimeMean`, `RegimeContrast` or a longitudinal regimen; beside a learned rule that holds an intermediate (`intermediate=`); and `ey_natural_course` with no natural course declared | `api_redirection` alone, to `NaturalCourseMean()`. `implementation_gap` beside known regimes, roadmap X11. `different_estimand` with an intermediate. `invalid_declaration` for the name | [stochastic regimes and the natural course beside a learned rule](point-treatment-tmle.md#learned-rules). The natural course is a comparator of a learned rule: the fit reports its mean and the contrast with the learned value, outside the regime set. A regime fit has no natural-course column, so a known regime against it is [X11](../roadmap.md#x11-learned-policy-follow-ups) part (c4). Under an intermediate the learned value holds it at a level and the natural course does not, so their difference is no contrast of two interventions. Each refuses before any learner, and `tests/unit/test_learned_rule_natural_course.py` pins each |
| `LearnedRuleContrast` or `OptimalRuleContrast` with an empty `against=`, or with a second learned rule in it | `DataError` for the empty field. `implementation_gap` for a second rule, roadmap X11 | [contrasts with known regimes](point-treatment-tmle.md#learned-rules). A contrast of two learned rules needs a joint fit of two data-adaptive targets that the package does not build ([X11](../roadmap.md#x11-learned-policy-follow-ups) part (c3)). `tests/unit/test_learned_rule_contrast_study.py` pins both |
| on a fit of the value of the optimal rule (`OptimalRuleValue`, `estimands=["ey_optimal_rule"]`): `nu2_estimator="doubly_robust"` with an estimated treatment mechanism, and `benchmark()` when the short mechanism gives an arm probability 0 or, on a stratum value, of a covariate of the strata; and `ey_learned_rule` or `ate_learned_rule` beside `ey_optimal_rule`, or `ate_optimal_rule` without it | `inference_gap` for the doubly robust $\nu^2$. `invalid_declaration` for the benchmark and the names | [the value of the optimal rule](point-treatment-tmle.md#learned-rules) and [its bound](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours). The bound is asymmetric and runs where the learned-rule bound runs, which is every setting the fit admits. The side the rule's value pushes reads a maximum over arms. With an estimated mechanism the doubly robust estimate of that maximum has no limit at a tie of the arms, so the limits read a doubly robust majorant of it instead; with a known mechanism it is exact. The replay relearns the rule in each cell, beside known regimes frozen at their stored densities, with strata and at a level of an intermediate. With an estimated mechanism `benchmark()` reads gains uniform over every regime of the remaining covariates, with `rho = 1`; at a zero short probability the short second moment of a regime that offers that arm is infinite, and within a stratum its covariate is constant ([benchmarks of learned-rule values](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)). Two names for one estimate is a declaration error, and its remedy names the fit that runs. An in-sample fit, more than two arms, `loss="weighted_classification"` and a frozen replay run too, with an interval that has no [allowance for regret](point-treatment-tmle.md#learned-rules). [F27](../roadmap.md#f27-learned-policy-value-outside-the-published-conditions) the doubly robust estimate, and `tests/unit/test_optimal_rule_sensitivity.py` and `tests/unit/test_learned_rule_optimal_compositions.py` pin each refusal |
| `freeze_learned_rule`, `simulated_confounding`, the `refute` tests that hold the learned rules, the support report and `truncation_curve` on a learned-rule fit with `repeats` above 1 | `different_estimand` | [the mean over splits](point-treatment-tmle.md#learned-rules). Each split learns its own rules, so a row has one rule in each split, and the first four surfaces read one rule per row. The truncation sweep combines the splits by their median, which estimates no defined parameter. Each refusal names a refit with `repeats=1`, and `tests/unit/test_learned_rule_split_mean.py` runs it |
| a `LearnedRule` whose learner does not suit its loss: a learner beside `loss="plug_in"`, none beside `loss="blip"` or `loss="weighted_classification"`, a classifier for the blip, a regressor for the classification, a `SuperLearner` that clips the blip, a classifier whose `fit` takes no `sample_weight`, or a regressor without `sample_weight` for a blip fit with `weights=`, a `SuperLearner` with a library member whose `fit` takes none counting as either | `invalid_declaration` | the rule learners of [learned rules](point-treatment-tmle.md#learned-rules). Each would fit a rule other than the one the loss declares, such as the majority sign of the pseudo-outcome, or the rule of the unweighted population. `LearnedRule` raises at construction, and the weighted row before any learner. `tests/unit/test_learned_rule_learners.py` pins each |
| a `LearnedRule(loss="ep")` declaration that does not suit the EP curve: `modifiers=` or `sieve=` beside another loss, no `Modifiers` beside `loss="ep"`, a `sieve=` that is not a `Sieve`, a classifier or a clipping `SuperLearner` as its final learner, a modifier outside the adjustment set (R6), a basis that reads an undeclared domain or level, a row outside a declared domain, a collinear sieve member, a declared size above the family's largest, or under `weights=` a final learner whose `fit` takes no `sample_weight` | `invalid_declaration` (a row outside a domain and a collinear member raise `DataError`) | [the EP rule learner](point-treatment-tmle.md#learned-rules). `LearnedRule` raises the declaration rows at construction; `TMLE` raises the others before any learner. `tests/unit/test_learned_rule_ep.py` pins each |
| `OptimalRuleValue` (`ey_optimal_rule`) with `LearnedRule(loss="ep")` whose modifiers leave out an adjustment column (R12) | `different_estimand` | [the EP rule learner](point-treatment-tmle.md#learned-rules). The EP rule learns the best rule given the modifiers, and the optimal value is defined over every adjustment column. The message offers modifiers equal to the adjustment columns, or `LearnedRuleValue` for the value of the learned rule |
| `intermediate=` with `incremental=` | `api_redirection` | [incremental interventions](../user-guide/policies.md#incremental-propensity-score-interventions) |
| a hazard-based survival fit with a covariate after baseline beside the per-horizon algorithm, `msm=`, a declared stopping rule or a replay; on a design with a treatment at several nodes, a non-categorical later node or a `Separable` regimen, and then, with a covariate after baseline, a modified treatment policy or an odds tilt of a declared mechanism, or, without one, a modified treatment policy, a declared mechanism after the first node, `markov_order=` or too many enumerated paths; a hazard fit of a modified treatment policy beside a tuned cap, `msm=`, a `Separable` regimen, pooled hazards or a hazard replay; and the isotonic projection on an end-of-study fit or a working model | `invalid_declaration`, `api_redirection` | [hazard and isotonic survival refusals](#hazard-and-isotonic-survival-refusals) lists every refusal. Each message names the call that fits the design, most often `LTMLE` with `survival_model="iterated_mean"`, whose curve `isotonic=True` makes monotone |
| an odds tilt on `LTMLE` with an estimated treatment mechanism, or `incremental=` on `LTMLE` | `api_redirection` | [incremental interventions over time](longitudinal-tmle.md#ipsi-refusals). `LTMLE` raises `CapabilityError` with code `api_redirection` for `incremental=` at construction. It raises `CapabilityError` before any learner for a tilt node whose mechanism is estimated. Both quote `LTMLE_TILT_REFUSAL`: "an odds tilt reads the estimated treatment mechanism, so its influence function has a mechanism term at every node (Kennedy 2019, Theorem 2), and LTMLE fits no mechanism fluctuation over time. Fit IPSI(regimens=[Incremental(2.0), ...]), which runs Kennedy's cross-fitted estimator. With a known treatment mechanism, LTMLE fits the tilt as a known stochastic policy". `tests/unit/test_ipsi_e2e.py` pins the text |
| an odds tilt on `SDR` | `api_redirection` | [incremental interventions over time](longitudinal-tmle.md#ipsi-refusals). `SDR` raises `CapabilityError` before any learner: "the SDR estimator needs a policy that does not depend on the observed-data law (Díaz, Williams, Hoffman and Schenck 2023, Section 4). An odds tilt reads the treatment mechanism, so its estimator is not doubly robust (Kennedy 2019, Section 3.3). Fit IPSI(regimens=[...])". `tests/unit/test_ipsi_e2e.py` pins the text |
| an `IPSI` plan that sets a node by a modified treatment policy or a `RiskRatioTilt` | `implementation_gap` | [incremental interventions over time](longitudinal-tmle.md#ipsi-refusals). `IPSI` raises `CapabilityError` before any learner. For a `Shift` at node `A2` the message reads: "regimen 'tilt then shift' sets node 'A2' by a modified treatment policy (Shift). IPSI estimates no density ratio for a modified treatment policy or a risk-ratio tilt, so it has no estimator for a plan with such a node. F33 in docs/roadmap.md tracks this. Fit that plan without an odds tilt by LTMLE or SDR". `tests/unit/test_ipsi_e2e.py` pins the text. [F33](../roadmap.md#f33-other-intervention-and-design-compositions) holds the request |
| `alpha=`, `max_iter=`, `tol=`, `stopping=`, `step_bound=`, `step_search=`, `iterate=`, `targeting=` or `fluctuation=` on `IPSI`, or a non-default `submodel_alpha`, `max_iter`, `tol`, `stopping`, `step_bound`, `step_search` or `iterate` on `IPSIMethod` | `invalid_declaration` | [incremental interventions over time](longitudinal-tmle.md#ipsi-choices-that-differ-from-ltmle). The estimator fits no fluctuation. `IPSI` and `IPSIMethod` raise `MethodConfigurationError` with code `invalid_declaration`, `IPSI` at construction. `tests/unit/test_ipsi_e2e.py` pins both |
| `ratio_trim=` on `IPSI` or `IPSIMethod` | `invalid_declaration` | [ratio trimming](longitudinal-tmle.md#ratio-trimming). The trim follows the `lmtp` rule for a per-node density ratio, and an IPSI tilt node has no such ratio in its weight. `IPSI` raises `CapabilityError` at construction, and `IPSIMethod` raises `MethodConfigurationError`. Both quote `IPSI_RATIO_TRIM_REFUSAL`. `tests/unit/test_longitudinal_ratio_trim.py` checks both |
| `ratio()` of an `IPSI` level at or below 0 on the log scale, or outside $(0, 1)$ on the odds scale, and an `IPSI` working model under a logit or log link whose projection does not converge | `invalid_declaration` | [incremental interventions over time](longitudinal-tmle.md#ipsi-choices-that-differ-from-ltmle). An average of influence-function values can leave the outcome range. `CapabilityError` names the level or the link. On a fit with `repeats` above 1 the check runs on every draw, and the message names the draw. The difference scale and the identity link stay available |
| `baseline=` with no column on `LongitudinalTreatment`, `LongPanel` or `TimeToEvent` | `implementation_gap` | [what the reader refuses](../user-guide/longitudinal.md#what-the-reader-refuses). The package fits no intercept-only nuisance design. The three layouts share one container, so `LongitudinalData` raises `DataError` before any learner, and the point-treatment covariate check refuses the same way. `tests/unit/test_empty_baseline_refusal.py` pins the code on all three layouts. [X63](../roadmap.md#x63-missing-data-intermediates-and-designs) part (c) reopens it |
| `n_folds` above 1 on `SequentialGComputation` or `SequentialIPW` | `api_redirection` | [sequential g-computation and IPW](sequential-baselines.md#refusals). Neither baseline has a root-n result with a data-adaptive learner, in sample or cross-fitted. The fit raises `CapabilityError` before any learner and names `LTMLE` and `SDR` |
| `repeats` above 1 on `SequentialGComputation` or `SequentialIPW` | `api_redirection` | [sequential g-computation and IPW](sequential-baselines.md#refusals). A baseline fits in sample, and its interval is the stacked estimating equation of one parametric fit. The median rule of Chernozhukov et al. (2018, Definition 3.3) has no split to combine. The fit raises `CapabilityError` before any learner. `tests/unit/test_sequential_baselines_repeats.py` pins the record. The refusal names `LTMLE` and `SDR` |
| `msm=`, `ratio_trim=`, `hazard_pooling="pooled"`, or an odds tilt with an estimated mechanism, on `SequentialGComputation` or `SequentialIPW`; and a modified treatment policy on `SequentialIPW` | `api_redirection` | [sequential g-computation and IPW](sequential-baselines.md#refusals). The fit raises `CapabilityError` before any learner and names `LTMLE`, `SDR`, `IPSI` or `SequentialGComputation`. `tests/unit/test_sequential_baselines.py` pins each text |
| a fluctuation setting on `SequentialGComputation` or `SequentialIPW`, including `stopping=`, `step_bound=`, `step_search=` and `iterate=`, an outcome learner or a density setting on `SequentialIPW`, and a continuous outcome with a binomial `GLM` and `q_bounds=None` on `SequentialGComputation` | `invalid_declaration` | [sequential g-computation and IPW](sequential-baselines.md#refusals). A fluctuation setting raises `MethodConfigurationError`, and the others raise `CapabilityError`, before any learner. The scale refusal names `q_bounds=` and `GLM(family="gaussian")` |
| `SequentialGComputation` or `SequentialIPW` on a repeated outcome | `api_redirection` | [repeated outcomes](longitudinal-tmle.md#repeated-outcomes). The fit raises the shared repeated-outcome refusal before any learner and names `LTMLE`, `SDR` and `IPSI`, which fit one |
| a static level other than the reference, a contrast, or `check_model` on `StructuralNestedMean` when a blip feature reads a time-varying covariate | `api_redirection` | [structural dynamic effects](structural-dynamic-effects.md#refusals). The fit reports the blips and `ey_reference`. The static value needs the law of the covariate under the regimen. `LTMLE` and `SDR` estimate the static value directly |
| a rule, a modified treatment policy, a known stochastic plan, an incremental policy, censoring, a survival outcome, a repeated outcome, a held decision, a declared mechanism, a declared `markov_order`, or `msm=` on `StructuralNestedMean` | `api_redirection` | [structural dynamic effects](structural-dynamic-effects.md#refusals). The fit raises `CapabilityError` before any learner and names `LTMLE`, `SDR` or `IPSI`. `tests/unit/test_structural_nested_mean.py` (W7) pins each code |
| a static dose outside the observed range, a dose node whose range excludes the reference dose 0, a singular diagonal Jacobian block, one row or cluster that alone identifies a blip coefficient, a blip feature that reads a later covariate or an unknown column, and `check_model` on a continuous node, on `StructuralNestedMean` | `invalid_declaration` | [structural dynamic effects](structural-dynamic-effects.md#refusals). The message names the range, the block or the node |
| a cross-fitted split of `StructuralNestedMean` that realizes two to four folds, requested or capped by the row or cluster count, in a fit or in a refit with frozen folds, when the fit combines fewer than 11 splits | `invalid_declaration` | [structural dynamic effects](structural-dynamic-effects.md#refusals). The fit raises `MethodConfigurationError` before any learner. One split with few folds gives intervals that under-cover (Chernozhukov et al. 2018, Remark 3.1). Pass `n_folds >= 5` with at least five clusters, `repeats >= 11`, or `n_folds=1` |
| `ParametricGFormula` on a repeated outcome, or `n_folds` above 1 | `api_redirection` | [parametric g-formula](parametric-gformula.md#refusals). The fit raises `CapabilityError` before any learner and names `LTMLE` or `SDR` |
| `msm=`, a risk-ratio tilt, `markov_order=`, `ratio_trim=` or `hazard_pooling="pooled"` on `ParametricGFormula`, and a truncation curve of its result | `api_redirection` | [parametric g-formula](parametric-gformula.md#refusals). The fit raises `CapabilityError` and names `LTMLE`, `SDR` or `SequentialIPW` |
| an undeclared time-varying column that is not coded 0/1, a learner that is not a `GLM` for a Gaussian column, a learner that nothing reads, and a declared treatment mechanism with a missing value at a tilt or policy node, on `ParametricGFormula` | `invalid_declaration` | [parametric g-formula](parametric-gformula.md#refusals). The fit raises `CapabilityError` before any learner. The message names `covariate_types=` where that applies |
| sample sensitivity-bound estimation for `LTMLE` and `SDR` | `implementation_gap` | [sensitivity analysis of a fit over time](../user-guide/sensitivity.md#sensitivity-analysis-of-a-fit-over-time). See [F16](../roadmap.md#f16-longitudinal-sensitivity-bound-estimation) for the contracts Tan (2025) leaves open |
| `alpha=`, `max_iter=`, `tol=`, `stopping=`, `step_bound=`, `step_search=` or `iterate=` on `SDR`, or a non-default `submodel_alpha`, `max_iter`, `tol`, `stopping`, `step_bound`, `step_search` or `iterate` on `SDRMethod` | `invalid_declaration` | [the sequentially doubly robust estimator](longitudinal-tmle.md#the-sequentially-doubly-robust-estimator). `SDR` fits no fluctuation, so it has no logistic shrink, iteration limit or score tolerance. `SDR` and `SDRMethod` raise `MethodConfigurationError`, `SDR` at construction. The message names the `LTMLE` keyword that takes the setting. `tests/unit/test_sdr_e2e.py` pins both texts |
| `method="sdr"` on a point-treatment functional | `api_redirection` | [the sequentially doubly robust estimator](longitudinal-tmle.md#the-sequentially-doubly-robust-estimator). The estimator is the sequential regression of a longitudinal fit. `available_methods()` lists it as unavailable with the reason, and `estimate()` raises `CapabilityError` before any learner |
| `ratio()` of an `SDR` level at or below 0 on the log scale, or outside $(0, 1)$ on the odds scale | `invalid_declaration` | [the sequentially doubly robust estimator](longitudinal-tmle.md#the-sequentially-doubly-robust-estimator). An average of transforms can leave the outcome range (Díaz et al. 2023, page 854), and the scale is undefined there. `CapabilityError` names the level and its value. On a fit with `repeats` above 1 the check runs on every draw, and the message names the draw. The difference scale stays available |
| `n_bootstrap` above 0 with `repeats` above 1 on `LTMLE`, `SDR` or `IPSI` | `inference_gap` | [repeated fold draws](longitudinal-tmle.md#repeated-fold-draws). No registered study measures a bootstrap of the median over draws, and each replicate would refit every draw. The constructor raises `MethodConfigurationError` and names `n_bootstrap=0` for the split-adjusted median interval. The point-treatment engine runs that bootstrap as a diagnostic |
| an `SDR` working model under a logit or log link whose projection does not converge | `invalid_declaration` | [MSM projections](msm-projections.md#the-longitudinal-projection). A transform mean outside the link's range has no finite solution. The fit raises `CapabilityError` and names the identity link and `LTMLE(msm=...)` |
| blocked-temporal and rolling-origin splits | `implementation_gap` | [two fold layers](../user-guide/methods-learners.md#two-fold-layers) |
| a confidence interval, a p-value, or a standard error on a `CTMLE` fit whose `strategy` is `"greedy"`, `"ordered"`, `"discrete"`, `"lasso"`, or `"learners"`, or on any `SurvivalCTMLE` estimate | `inference_gap` | [collaborative TMLE](collaborative-tmle.md). No result shows the reported curve is the estimator's influence curve when the selected working mechanism is not consistent for the treatment law. `ci`, `pvalue`, and `std_error` raise `CapabilityError`. The point estimate, the selection path, and the curve remain, and `plugin_std_error` and `plugin_interval` report the retained diagnostic. A `discrete` fit with one declared candidate, equal to the full adjustment set, selects nothing and keeps the TMLE interval. A `learners` fit with an empty `treatment_candidates=` list does the same. [F18](../roadmap.md#f18-selector-path-c-tmle-inference) reopens it |
| a confidence interval, a p-value, or a standard error on a `CTMLE` fit with `strategy="oat"`, of either `oat_design=`, unless it is a per-arm fit that `per_arm_parametric_support` admits. A parametric per-arm fit with `strata=`, `delta=` or `treatment_delta=` is still refused | `inference_gap` | [collaborative TMLE](collaborative-tmle.md#the-applied-revert). The fit takes the `"generated_design_plugin"` status. No result covers the shared design. The per-arm design applies Theorem 1 of Benkeser, Cai and van der Laan (2020) to each arm. That theorem's condition (v) fails for an estimated outcome regression, and the registered study `ctmle-oat-per-arm` measured standard errors 8 to 24 percent too small. The point estimate remains, and `plugin_std_error` and `plugin_interval` report the retained diagnostic. [F19](../roadmap.md#f19-outcome-adaptive-c-tmle-generated-design-inference) reopens it. A per-arm fit with `ParametricOutcome` and `ParametricMechanism` reports the interval of one stacked Z-estimator instead, as [parametric per-arm intervals](collaborative-tmle.md#parametric-per-arm-intervals) states |
| an interval that accounts for estimating the weights, on a `DRTMLE` fit with a non-empty `guard` and varying weights declared estimated (`weights_estimated=True`) | `inference_gap` | [DR-TMLE refusals](dr-tmle/supported-estimands.md#refused-by-name). The fit takes the `"estimated_weight_plugin"` status. It reports its interval, p-value and standard error from the plug-in curve with the weights held fixed, under the experimental label. The argument that an interval conditions on the weights concerns $D^*$, and not the reduced regressions. `guard=()` fits the ordinary TMLE and keeps its interval. Constant weights fit the unweighted estimator and keep it too. [X50](../roadmap.md#x50-further-dr-tmle-compositions) part (f) reopens it |
| a confidence interval, a p-value, or a standard error at a constant treatment level in a varying node except for [a supplemented event risk](longitudinal-tmle.md#a-node-with-no-event) or [a fully adjusted pair](inference.md#a-difference-with-a-constant-treatment-level), or at a constant final outcome or a boundary node on a fit outside the reach of the node-variance supplement: an SDR or IPSI fit, an IPW, g-computation or parametric g-formula baseline, repeated fold draws, `variance="policy_weighted"`, a drift-corrected or collaborative survival TMLE, a separable-effects, learned-rule or fold-average fit, an isotonic projection, a hazard fit with covariates measured after baseline, or a continuous outcome | `inference_gap` | [a node with no event](longitudinal-tmle.md#a-node-with-no-event). This includes [hazard limits across treatment levels](longitudinal-tmle.md#a-hazard-cell-with-no-event). The supplement bounds a dropped node term that is one residual times one known coefficient. Each of these curves carries other terms at the node, no node regression, a node coefficient chosen along the fit, or an outcome with no binomial bound. The parameter takes `"constant_node_plugin"` and keeps its point estimate, and the fit's `DataWarning` names the kind and what it lacks (`BOUNDARY_NODE_OUT_OF_REACH` in `cleverly._inference_status`). [F31](../roadmap.md#f31-inference-at-a-boundary-node-estimate) keeps them |
| a confidence interval, a p-value, or a standard error on a fit with `id=` and fewer than 3 effective clusters in the fit or one reported baseline stratum; a validated interval from 3 effective clusters, or where one cluster dominates the mass, up to the fit's interval floor: 10 for a point-treatment fit and 20 for a longitudinal one outside the measured fit families; within them, the family floor for the measured contrast, the measured entry of its kind for every other estimate, and 40 for one no study measured ([the floor table](inference.md#few-clusters)) | `inference_gap` | [clusters](inference.md#clusters). Below 3 effective clusters $K$ the fit takes the `"no_cluster_variance_plugin"` status: a Student $t$ reference with $K - 2$ degrees of freedom has none left, and the fit withholds every interval. From 3 effective clusters to one below the floor, compared as $\lfloor K+0.5\rfloor$, or when one cluster dominates ($I>1.07$), it takes the `"few_cluster_plugin"` status and reports its interval and p-value on the $t(\max(K_{df}-2,1))$ reference under the experimental label. The message names the positive-mass count $J$ and the effective count. From the floor to 39 clusters the interval keeps the $t$ reference, as Nugent et al. (2024), Section 2.2, recommend. A measured floor is the smallest count from which every count of that fit family passes in its registered few-cluster study. One such stratum sets the status of every estimate. `plugin_std_error` and `plugin_interval` keep the diagnostic on the normal reference (`cluster_inference_status` in `src/cleverly/inference/cluster.py`). An estimate other than a family's measured contrast, on a fit between that floor and its own floor, takes `"few_cluster_estimand_plugin"` when its kind has a measured entry and `"unmeasured_estimand_plugin"` below 40 when it has none (`unmeasured_estimand_status` in the same module). [X54](../roadmap.md#x54-small-sample-evidence-for-clustered-intervals-and-boundary-nodes) holds the measurements up to each floor, and [F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals) keeps fits below 3 clusters |
| a confidence interval, a p-value, or a standard error on a projection or working-model coefficient, contrast or curve point that fewer than 3 rows, clusters or replicate-weight sampling units decide, under every variance, or whose deciding rows share one outcome value, or on an estimate of a `StructuralNestedMean` fit that fewer than 3 rows or clusters decide, or whose deciding rows cannot show its variance because their outcome (almost) never varies | `inference_gap` | [leverage of a projection coefficient](inference.md#leverage-of-a-projection-coefficient), [rows of one outcome value](inference.md#rows-of-one-outcome-value) and, for a structural model, [deciding units](structural-dynamic-effects.md#deciding-rows-and-clusters) and [rare events](structural-dynamic-effects.md#rare-events-and-constant-cells). The estimate takes the `"few_deciding_units_plugin"` status, and the other estimates of the fit keep their intervals. With fewer than 3 deciding rows or clusters its variance has fewer than 2 degrees of freedom, and no source read here gives an interval for so few dependent units ([F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals)). Where the outcome (almost) never varies, the data do not show how large the error is. The rule for one outcome value also withholds intervals that would cover, most often in a hazard fit over several visits |
| `cluster_variance="jackknife"` on an in-sample `TMLE` or on a stacked `TMLE` below 10 positive-mass clusters; with a nuisance learner that is not a GLM, a Super Learner of GLMs, a declared-parametric learner or a known mechanism; with a cross-fitted fold of fewer than 2 positive-mass clusters; with several splits given to `refit`; or on a construction whose variance is centred within folds, aggregated over splits, or read at a moving target; and the truncation curve, the marginal sensitivity bounds and the omitted-variable confidence limits of a jackknife fit | `inference_gap`; `invalid_declaration` without `id=` or beside `n_bootstrap` | [cluster jackknife](inference.md#cluster-jackknife). The jackknife agrees with the influence-curve variance to first order only when every refit is a smooth finite-dimensional M-estimator and the split stays fixed. The sensitivity tools re-target or refit nuisances and read the influence-curve variance there. [F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals) |
| a confidence interval, a p-value, or a standard error on a longitudinal estimate whose known policy, categorical modified treatment policy or odds tilt uses treatment histories that no unit following the plan has, where an error of one outcome standard deviation there could move the estimate by at least half its standard error | `inference_gap` | [histories that no unit has](longitudinal-tmle.md#histories-that-no-unit-has). The fit takes the `"unseen_history_plugin"` status. The influence curve sums over units and has no term for a history without one, so its variance leaves the outcome model's error there out. The point estimate remains, and `plugin_std_error` and `plugin_interval` report the plug-in diagnostic ([F46](../roadmap.md#f46-inference-for-histories-that-no-unit-has)) |
| a confidence interval, a p-value, or a standard error on an `LTMLE` or `SDR` fit with `ratio_trim=` whose trim moves a positive per-node density ratio | `inference_gap` | [ratio trimming](longitudinal-tmle.md#ratio-trimming). The fit takes the `"trimmed_ratio_plugin"` status. A trim that binds keeps a fixed share of the ratios at every sample size, so the remainder keeps a term of the size of the outcome-regression error. No source read here gives an interval for the trimmed fit. The point estimate remains, and `plugin_std_error` and `plugin_interval` report the plug-in diagnostic, which is the standard error `lmtp` reports. [F30](../roadmap.md#f30-inference-after-quantile-ratio-trimming) reopens it |
| a confidence interval, a p-value, or a standard error on an estimate of any outcome from a point-treatment TMLE-family fit (an arm mean, a regime, learned-rule, IPSI, policy or risk-ratio-tilt mean of a discrete treatment, or a working-model or projection coefficient, which reads every arm, and on a model saturated over its arm-by-modifier cells also the cells it is a function of) that reads a treatment arm holding a single outcome value among the rows the mean reads; on an estimate of a TMLE-family or longitudinal fit with `bounds` that lies on or outside them; on an estimate whose own column of the targeting score has no finite solution; and on a contrast or ratio, `rr`, `or` and `paf` included, that reads one of them except for [a fully adjusted pair](inference.md#a-difference-with-a-constant-treatment-level) | `inference_gap` | [small-sample scale](inference.md#small-sample-scale). The estimate takes the `"constant_arm_cell_plugin"`, `"separated_score_plugin"` or `"out_of_range_plugin"` status. Its plug-in standard error leaves the variance of the constant arm or of the separated rows out, or its logit is undefined, so no interval built on it can be shown. `plugin_interval` is `(nan, nan)`, a band over a family holding a constant arm cell or such an estimate is refused, and [F41](../roadmap.md#f41-intervals-for-a-constant-arm-cell-or-an-estimate-on-its-bound) holds the route that reopens them |
| `simultaneous_bands()` over an estimate with a Student $t$ reference: below 40 effective clusters ($\lfloor K+0.5\rfloor$ or $\lfloor K_{df}+0.5\rfloor$), an estimate of a clustered `StructuralNestedMean` fit, projection or working model that fewer than 40 clusters decide ([clusters](structural-dynamic-effects.md#deciding-rows-and-clusters)), or a clustered fold-evaluated estimate at any cluster count. On an unclustered `StructuralNestedMean` fit, projection or working model, a band on the normal reference over an estimate that fewer than 40 rows decide ([its count](inference.md#leverage-of-a-projection-coefficient)), and on replicate weights one over a coefficient whose own 95% $t$ quantile is more than 5% above the design's; `band_reference="t"` builds one in both cases | `inference_gap` | [clusters](inference.md#few-clusters). No source read here gives a $t$-calibrated joint band. `simultaneous_bands()` raises `CapabilityError`, and a fit skips its default band and names the reason in `summary()`. The pointwise intervals remain. `tests/unit/test_few_cluster_reference.py` checks both |
| `rank_exposures(adjustment="max_t")`, the default, with `weights_estimated=True` or with fewer than 40 effective clusters in some candidate's data, both before the first fit; and after the fits, a row whose test reads a Student $t$ reference, a row whose curve has no variance, or rows whose correlation is singular to working precision (`CORRELATION_TOLERANCE`) | `inference_gap` | [exposure ranking](validation-methods.md#exposure-ranking). The step-down reads the rows' joint normal law from their curves: an estimated weight's term is missing from the curves, a $t$ reference has no joint normal calibration here, and a singular correlation has no Cholesky factor. `adjustment="bh"` runs in each case, with an experimental label. `tests/unit/test_rank_exposures_max_t.py` checks each |
| `simultaneous_bands()` over a known-regime value (`ey_known_regime`) or a contrast with the learned rule (`ate_learned_rule`) | `inference_gap` | [learned rules](point-treatment-tmle.md#learned-rules). Joint normality gives each contrast its own interval, and a band over a data-adaptive value and fixed regimes has no witness ([X11](../roadmap.md#x11-learned-policy-follow-ups) (c2)). `simultaneous_bands()` raises `CapabilityError`, and a fit skips its default band and names the reason in `summary()`. The pointwise intervals remain. `tests/unit/test_learned_rule_contrast.py` checks both |
| `simultaneous_bands(..., band_scale="logit")` over a probability or a difference of probabilities that lies on or outside its range with a positive standard error | `inference_gap` | [the band scale](inference.md#the-band-scale). The logit of a value on the boundary is infinite and outside it undefined, so no band on that scale exists there. `simultaneous_bands()` and `median_bands()` raise `CapabilityError`, and a fit skips its band and names the estimate in `summary()`. `band_scale="identity"` builds the band. `tests/unit/test_band_scale.py` checks both |
| `std_error`, `ci`, `wald_test()` or `pvalue` of a derived incidence whose observed range cannot account for survival | `inference_gap` | Read the point and diagnostic spread. [The rule for a sum of causes](longitudinal-tmle.md#when-every-follower-has-had-an-event) also applies within each repeat and to restricted means |
| a simultaneous band requiring a pair that relies on the [constant-level exception](inference.md#a-difference-with-a-constant-treatment-level), a contrast outside that exception, any E-value branch, or `rank_exposures()` on the fits of the status rows above that withhold the interval | `inference_gap` | [inference status](inference.md#inference-status). Each one is a confidence statement, or reads an interval that these fits do not supply. `rank_exposures()` refuses at its entry point, because it adjusts one p-value per row. The E-value capability reports `unavailable` rather than raising inside the computation. `truncation_curve()`, `missingness_tilt()`, and the default `tipping_gamma()` still run. On a point-treatment fit their two frames rename their three spread columns. The longitudinal `truncation_curve()` publishes no spread. `LongitudinalResult.curve()` and `incidence_total()` rename their spread columns |
| `stratify_by="treatment"` and `stratify_by="treatment+outcome"` on any fit that draws a split, including selector-based C-TMLE at every setting | `implementation_gap` | [fold and outcome-scale rules](cv-tmle.md#fold-and-outcome-scale-rules). No shipped result covers a partition read off the data the fit then conditions on |
| a cross-fitted continuous outcome with `q_bounds=None`, for `TMLE`, `DRTMLE`, `CTMLE`, `LTMLE` and `SDR` above one fold | `invalid_declaration` | [fold and outcome-scale rules](cv-tmle.md#fold-and-outcome-scale-rules). The sample outcome range would take the scale from held-out rows |
| `CTMLE` with `id=`, at every `cross_fit` setting, on every strategy except `"derivative"` | `implementation_gap` | [fold and outcome-scale rules](cv-tmle.md#fold-and-outcome-scale-rules). No clustered result covers the outcome-adaptive mechanism. Selector-based fits also lack a result for grouped selection and nested folds or candidate-selection variance. A `"derivative"` fit selects nothing and takes the clustered result of `TMLE` |
| a validation fold with no positive weight under `cv_evaluation=True` or a cross-fitted learned rule, a positive-weight fold with an arm share of zero or one for fold-specific ATT or ATC scores, or a selection fold with no positive weight | `invalid_declaration` | [CV-TMLE](cv-tmle.md#the-refusals-a-caller-can-meet) and [selector C-TMLE](collaborative-tmle.md) check every repeat before fitting learners. Drop rows of weight 0 or use fewer folds. For ATT and ATC the pooled update with a stacked report uses the full sample's arm shares |
| `cv_evaluation=True` or `targeting_scheme="fold"` with `id=`, when a validation fold holds 1 cluster | `invalid_declaration` | [the algorithm as implemented](cv-tmle.md#the-algorithm-as-implemented). Each fold's variance takes the variance of the cluster totals inside the fold, and 1 total has none. `TMLE` raises `CapabilityError` before any learner, for a generated or a supplied split. A generated split passes at no more folds than half the cluster count. `tests/unit/test_fold_evaluated_cluster_variance.py` checks it |
| `cv_evaluation=True` (`CrossFitting(fold_evaluation=True)`) with `id=` and no learned rule, when clusters of positive total weight differ in a requested denominator. Means and the ATE use total weight. For each non-reference arm (`att`) or the reference arm (`atc`), the default sums weights in that arm and `conditional_form="known_score"` sums the declared probabilities of that arm times observation weights across the cluster | `api_redirection` | [Clusters of unequal mass](cv-tmle.md#clusters-of-unequal-mass). Equal fold weights can amplify ratio bias. Before any learner and on retargeting, the refusal names the target, range and cluster count and recommends the stacked `cv_evaluation=False` report. `estimands="all"` drops failing conditional targets, but `"known_score"` still requires at least one. `tests/unit/test_fold_evaluated_cluster_refusal.py` checks both forms |
| the `bootstrap_measurement_error` and `bootstrap_stability` refutations on a fit that declared `split_plan=` | `invalid_declaration` | [reusable outer split plans](cv-tmle.md#reusable-outer-split-plans). Each refits on resampled rows the fit never ran, and no rule here says which fold labels those rows inherit (`_PLAN_REFUSING_TESTS` in `src/cleverly/validation/refute.py`). `refute()` raises `CapabilityError` before it refits anything. The `subset` refutation runs, because each kept row carries its original fold label |
| the longitudinal placebo on a vector node with a continuous component | `implementation_gap` | [longitudinal refutation](validation-methods.md#refutation-operations). Every refutation test has a longitudinal adapter, and that section gives each test's longitudinal draw and the refusals of the placebo. A mixed node has no Markov kernel, so the placebo cannot draw its trajectory. `refute()` raises `CapabilityError` before it refits anything. [X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator) tracks it |
| a `placebo` on a dose whose declared support is a function, when a bound is finite on some rows and infinite on others, a declared atom lies outside some row's band, a vector component carries an atom or a zero-width band, a longitudinal node carries an atom, a held node has a callable band, or a cluster's bands share no dose on a placebo history | `implementation_gap`. A bound that is not a row-wise function of its frame, or a band that a placebo history inverts, is `invalid_declaration` | [the band-rank placebo](validation-methods.md#refutation-operations). A draw stratified by the bound pattern or by the atoms each band holds is exact, but it is not built. `refute()` raises `CapabilityError` before it refits anything. [X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator) part J tracks them |
| a structural nested mean refutation other than `placebo`, `random_common_cause`, `subset`, `bootstrap_stability`, and `negative_control_outcome` | `implementation_gap` | [refutation operations](validation-methods.md#refutation-operations). The generated outcomes, the future-treatment control, and the measurement-error bootstrap have no structural adapter. `refute()` raises `CapabilityError` before it refits anything. [X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator) part D tracks them |
| `ReplicateDesign(type="successive-difference")` or `type="ACS"` | `inference_gap` | [replicate-weight designs](../user-guide/data-design.md#replicate-weight-designs). Successive-difference replication is built for systematic samples, and no consistency result for a smooth function of totals is read here. Declare the type the agency's constants describe, or `type="other"` with `scale=` and `rscales=` |
| `ReplicateDesign(type="JK2")` | `invalid_declaration` | its constants differ by agency. Declare `type="JKn"` with `rscales=`, or `type="other"` |
| `ReplicateDesign(fpc=...)` | `different_estimand` | a finite-population correction targets the finite-population parameter; the package estimates the super-population $\Psi(P_w)$ |
| `replicates=` beside `phase_two=` or `case_control=` | `implementation_gap`, X7 | the replicate columns replicate the full-sample weight, which the sampling design replaces with its own weight, and no result read here gives the replicate variance of the augmented curve. Fit one design or the other |
| a replicate declaration the rows contradict: `type="JKn"` with neither `strata=` nor `rscales=`; `combined=True` without `weights=`; a positive replicate weight on a zero-weight row; positive-weight rows no replicate zeroes, or `"other"` columns with no zeros, without `id=`; an `id=` that splits a unit the replicates treat as one; rows of one group zeroed in different replicates; `type="JK1"` columns where a column deletes more than one PSU group or a group is deleted in more than one column; `type="BRR"` columns where a deleted group is deleted in fewer than 3/8 or more than 5/8 of the columns; a `"BRR"` or `"JK1"` declaration whose columns set no positive-weight row to zero; JKn rscales the deletions do not determine; `"other"` without `degf=`; JKn or bootstrap without `strata=` or `degf=`; Fay columns with a factor that does not match exactly one of `rho` and `2 - rho`, as adjusted weights or a wrong `type` or `rho` give, without both `id=` and `degf=` | `invalid_declaration` | each message names the column, the rows or the group and what to pass. `CausalData` raises before any learner |
| `n_bootstrap>0` or `cluster_variance="jackknife"` beside `replicates=`, or beside `replicate_variance="refit"` | `invalid_declaration` | the fit would report two variances for one interval |
| `cv_evaluation=True` beside `replicates=` | `inference_gap` | the fold-evaluated variance is centred within folds, and no replicate form of it is derived |
| `variance="policy_weighted"`, or a stacked cross-fitted natural-course mean (`covariance_rule="second_moment"`), beside `replicates=` | `inference_gap` | neither second moment is a total of the curve |
| `replicate_variance="refit"` with `cross_fit=True` or, on `LTMLE`, `n_folds` above 1, with a cross-fitting split given to `refit`, with several splits given to a longitudinal `refit`, or on a construction the cluster jackknife refuses (a learner outside the GLM family, SDR, IPSI, DR-TMLE, C-TMLE, AdaptiveIPTW, EP, a continuous treatment) | `inference_gap`, F28 for the constructions | the refit holds the split fixed; the other constructions have no linearization result. The messages name `replicate_variance='refit'`. On `SDR` and `IPSI` the engine row comes first, since setting `n_folds=1` would only meet it next |
| `replicate_variance="refit"` on an in-sample `TMLE` whose design, or a declared baseline stratum, has a design df below `REPLICATE_DF_FLOOR` (15, the smallest df the [replicate-weight study](method-evidence/replicate-weight-tmle.md) measured) | `inference_gap`, F28 | raised before any learner, naming the design or the stratum. Below the floor the refit of JK1 deletions is the in-sample jackknife that the registered few-cluster-floor-tmle study refuses |
| `replicates=` on `AdaptiveIPTW`, `SequentialGComputation`, `SequentialIPW`, `ParametricGFormula` or `StructuralNestedMean`, and `Inference(replicate_variance="refit")` on a baseline method | `api_redirection` | the replicate variance is read by the TMLE estimators; fit `TMLE`, `LTMLE`, `SDR` or `IPSI` on the same design ([longitudinal fits](replicate-weights.md#longitudinal-and-survival-fits)) |
| `replicates=` on `SurvivalDRTMLE`, or on `SurvivalCTMLE` | `implementation_gap`, X62 and X51 | the drift correction's reduced-regression remainder has no replicate variance in the source, and the collaborative search has no design-based variance; each message names `replicates=` and points to `LTMLE` on the same design |
| `replicates=` on a learned regimen | `implementation_gap`, X11 (b2) | the learned regimen's variance has no replicate form; the message names `replicates=` |
| a replicate column that takes more than one value within a unit of a long panel | `DataError` | the unit is the sampled row, so each replicate weight is one per unit; the message names the column |
| `replicates=` on a dose-response curve | `implementation_gap`, X95 | the design's PSUs are its clusters, and the curve has no clustered form |
| the targeting curve (`targeting_curve()`) on a replicate design | `inference_gap`, X92 | its intervals and band come from half-sample draws of the PSU groups, which read neither the design strata nor the replicate columns |
| a declared design stratum with fewer than two positive-weight PSU groups under cross-fitting | `invalid_declaration` | PSU-balanced folds need two groups in every stratum; merge the stratum with a neighbour, as the agency's variance strata do |
| the `bootstrap_stability` and `bootstrap_measurement_error` refutations, or `CausalData.subset` with repeated rows, on a replicate design | `invalid_declaration` | a duplicated row carries its replicate weights twice |
| the omitted-variable and marginal-bound limits, the truncation curve, the missingness tilt and `tipping_gamma` of a `replicate_variance="refit"` fit | `inference_gap`, F28 | each would need one refit per replicate column at every point. The points stay available; refit with `replicate_variance="linearized"` for the limits |
| `diagnostics.learners()` and a tuple `subset_fraction` on a fit that is not a TMLE fit, on a dose-response fit, or on an effect curve with no fit to read; the subsample ladder on a sampling design with replicate weights; a tuple `subset_fraction` on a two-phase or case-control sample, a mediation, continuous-time survival, blip or augmented-trial fit | `api_redirection` for a non-TMLE fit (the longitudinal g-computation, IPW and parametric g-formula fits are redirected to LTMLE, SDR or IPSI) and for the tuple `subset_fraction` that `learners(checks=("subsample",))` runs. `implementation_gap` for dose response, a later part of [X130](../roadmap.md#x130-learner-assessment-tools), and for the replicate-weight ladder (R-D9) | You choose and validate your nuisance learners. A support label does not certify them. Use the [checks of one fit's learners](nuisance-learners.md#checks-of-one-fits-learners) to assess them on your data. The learner tools read the nuisance fits a targeted estimator's remainder depends on, so a non-TMLE fit is redirected to its TMLE counterpart. Mediation fits (static or incremental), continuous-time survival and longitudinal fits, blip projections, augmented trials and effect curves (a controlled direct effect curve included) run them; the ladder on these families is `learners(checks=("subsample",))`, so `refute` redirects there. Their own refusals are check statuses: a fit saved without its estimator (every refit check, R-D3), a continuous-time longitudinal fit (every refit check, roadmap X105 (d), R-D2), a cross-fitted continuous-time survival fit with a user treatment learner (the gap, with the estimator's own text, R-D6), an augmented trial without stored working models (every refit check, R-D7) or of the cross-validated form (the gap). Two-phase, case-control and replicate-weight samples run them with the share drawn within the design's strata (whole PSUs or matched sets where the design samples them); a share that keeps no unit of some stratum is omitted before any refit. The two-phase and case-control ladder draws within strata against the per-stratum reference; the replicate-weight ladder refuses as a check status (R-D9): no reference is derived for a subsample of PSUs. A longitudinal `LTMLE`, `SDR` or `IPSI` fit runs them, and its own refusals are check statuses: a Deep LTMLE joint learner (drift, the gap, the swaps), a direct Riesz representer (every refit check), a weighted fit (the history test), `SurvivalCTMLE` (no history test), a switched configuration the estimator refuses (the gap), no continuous node (the density checks), and an uncensored incremental fit at `delta = 1` (drift, the gap, the swaps), listed at [refutation operations](validation-methods.md#refutation-operations), "Longitudinal learner checks" and pinned by `tests/unit/test_learner_assessment_longitudinal.py` (T1). A point `TMLE` fit of a continuous dose, alone or as a component of a vector treatment, runs them; the dose checks' own refusals (an in-sample density, the classifier route, fewer than 100 clusters, a weighted fit, a vector factor with atoms, no policy, an arm-coded fit) are check statuses listed at [the dose checks](validation-methods.md#refutation-operations). `learner_tools_refusal` in `src/cleverly/validation/_learner_refusals.py` and `src/cleverly/validation/_learner_families.py` hold the texts. `tests/unit/test_learner_assessment.py` pins the family and non-TMLE texts, `tests/unit/test_learner_assessment_families.py` the family statuses and the sampling designs, and `tests/unit/test_learner_assessment_dose.py` the dose checks' statuses |
| `inverse_weight_calibration()`, and the inverse-weight reading of `diagnostics.nuisance_models()`, on a fit that is not a TMLE fit, on a longitudinal g-computation, parametric g-formula, `SequentialIPW` or direct `riesz_tmle` fit, on a dose-response fit or an exposure ranking, on an effect-modification curve that keeps no producing fit, on a fit other than a point fit with a two-phase, case-control or replicate-weight design, on a continuous treatment, or on a direct point `riesz_tmle` fit | `api_redirection` for a non-TMLE fit, a continuous treatment, a direct Riesz fit, an exposure ranking (to each kept fit's reading, or the ranking's keep-fits refusal when it kept none) and a curve without its producing fit. `invalid_declaration` for a dose-response fit and a longitudinal g-computation or parametric g-formula fit, which have no treatment arm or no treatment model. `implementation_gap` for the designs | [inverse-weight calibration](validation-methods.md#inverse-weight-calibration). The test reads the weights a targeted estimator's clever covariate divides by, so a non-TMLE fit is redirected to its TMLE counterpart. A continuous treatment's weight is a density ratio, so the alternative is the `ratio_balance` check of `diagnostics.learners()`; a direct Riesz fit has no treatment mechanism, so the alternative is `representer_frame()`. The null variance treats each row's treatment as a draw from its fitted score, which outcome-dependent sampling breaks; a point fit's members and balance bands read the design instead, with the members descriptive and the replicate and case-control bands tested ([sampling designs](validation-methods.md#inverse-weight-calibration)), and no design form is built for the other families. Longitudinal TMLE, SDR and IPSI fits and blip projections are read since Part B, and mediation, augmented-trial, continuous-time survival and longitudinal fits and effect-modification curves since Part C. `nuisance_models()` prints the refusal as the reading's omission and raises nothing, and `covariate_balance` prints the same text as the `band_note` of a table whose [null bands](validation-methods.md#covariate-balance-and-its-null-bands) stay empty, with its differences. `weight_tools_refusal` in `src/cleverly/validation/_weight_refusals.py` holds the texts, and `tests/unit/test_weight_calibration.py` pins each one |
| omitted-variable sensitivity on a `DRTMLE` or `CTMLE` fit, except a `CTMLE` fit with `strategy="derivative"` | `implementation_gap` | [validation and sensitivity methods](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours). Neither estimator assumes a consistent treatment mechanism, and no derivation gives $\nu^2$ or the bound's standard error without that assumption. A `"derivative"` fit assumes a consistent mechanism as `TMLE` does, so the bound admits it. `assume_consistent_mechanism=True` gives a point bound under that assumption, with no limits. A per-arm outcome-adaptive fit needs a declared `mechanism_learner=` for it, because the fit's own treatment learner reads one outcome prediction |
| omitted-variable sensitivity on an `rr_tilt` axis, an MSM with a continuous dose or a non-identity link, a shift on a continuous dose, or a randomized, fold-tuned, fitted (`FittedPolicy`), or joint policy set | `implementation_gap` | [validation and sensitivity methods](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours). The bound covers the `regime` and `msm` axes and the `policy` axis on declared dose atoms. These configurations need a representer that the package does not build |
| omitted-variable sensitivity on an `ipsi` parameter axis | `invalid_declaration` | [validation and sensitivity methods](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours). An incremental intervention tilts the mechanism, so the mechanism is part of the estimand rather than a nuisance |
| omitted-variable sensitivity on an arm-indexed fit that reports no counterfactual mean and no linear contrast. A ratio-only fit, a PAR or PAF fit, and an `ey_obs` fit are such fits | `invalid_declaration` | [validation and sensitivity methods](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours). One bound is the second moment of one contrast's Riesz representer, and the fit reports no such contrast. The five capability rows read `unavailable` with the sentence that each call raises. On a fit that reports `rr` or `or`, the sentence names `sensitivity.evalue()`. `TestTheBoundRowsReadTheCallsTable` in `tests/unit/test_capability_row_predicates.py` checks four such fits |
| `benchmark()` with every covariate of the fit named | `implementation_gap` | [validation and sensitivity methods](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours). The short model would adjust for nothing, and no estimator here fits without a covariate. `benchmark()` raises `CapabilityError` before the refit. On a fit with one covariate, the `benchmark` capability row reads `unavailable`, because no value of `covariates` runs. On a wider fit, a request that names every covariate reads `unavailable`. An unknown name raises `DataError` before this refusal |
| omitted-variable sensitivity when the doubly robust estimate of $\nu^2$ is not positive | `invalid_declaration` | [validation and sensitivity methods](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours). This row reads the data, not the fit class. The other omitted-variable rows refuse a whole class of fit before any computation, and their capability rows report `unavailable`. This one leaves the capability row `available`, and the call raises `CapabilityError` only when the fitted representer gives a nonpositive second moment. An ordinary TMLE script that received a bound before can therefore raise now, because the package substitutes no plug-in value for the refused one |
| the one-sided omitted-variable limits and the confidence-limit robustness value for a median of fold-evaluated estimates under a declared stopping rule | `inference_gap` | [The bound after repeated cross-fitting](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours). The central score widens the estimate's interval, but another draw can become central as strength changes and need a larger margin. The bound withholds otherwise available limits at every strength, including zero (`fold_median_stopping`). The point bounds, point robustness value and contour remain available |
| the one-sided limits and the confidence-limit robustness value under `nu2_estimator="plugin"`, when the treatment learner is not a qualifying `LogisticRegression` | `inference_gap` | [the plug-in learner rule](validation-methods.md#plug-in-limits-and-the-learner-rule). A qualifying learner is a scikit-learn `LogisticRegression`, binary or multinomial, with no penalty or a fixed L2 penalty, fitted bare or after `StandardScaler` steps, in sample or cross-fitted. No source this package cites gives the standard error of a bound built on the plug-in $\nu^2$ for another learner, because it moves at first order with the fitted treatment mechanism. `SuperLearner`, `LogisticRegressionCV`, an L1 or elastic-net penalty, `solver="liblinear"`, `class_weight`, other pipeline steps and `screen_treatment=True` refuse with the roadmap item [F26](../roadmap.md#f26-confidence-limits-of-the-plug-in-omitted-variable-bound). The bounds, `rv`, `max_bias`, `benchmark()` and `contour()` remain. The default doubly robust estimator avoids this learner restriction. Its limits remain subject to the other inference checks, including the stopping rule for fold-evaluated medians |
| the same limits under `nu2_estimator="plugin"`, when a qualifying `LogisticRegression` fails a check on its fit | `inference_gap` | [the plug-in learner rule](validation-methods.md#plug-in-limits-and-the-learner-rule). The check is a missing arm in a fold, a score that is not zero at the coefficients, a singular information matrix, or a mismatch with the stored mechanism. A treatment model that read a different covariate set refuses the same way. These refusals carry no roadmap item, because F26 does not track a declared model that failed a check |
| the same limits under `nu2_estimator="plugin"`, when the second-order correction of $\nu^2$ does not hold on a qualifying fit | `inference_gap` | [the second-order correction](validation-methods.md#plug-in-limits-and-the-learner-rule). Three keys apply. `truncation_active`: a truncation bound clips a cell that the representer reads, or a fitted logit lies within 3 standard errors of a bound. `correction_unstable`: the predicted remainder $\hat B^2/\hat\nu^2$ exceeds 0.25 of the standard error of $\nu^2$. `corrected_nonpositive`: the corrected $\nu^2$ is not positive. These refusals carry no roadmap item. The remedy is `nu2_estimator="doubly_robust"`. The registered [plug-in standard-error study](method-evidence/omitted-variable-bound-plugin-standard-error.md) counts these refusals by key. |
| the same limits under `nu2_estimator="plugin"` with a declared known mechanism that the truncation bounds move | `invalid_declaration` | [the plug-in learner rule](validation-methods.md#plug-in-limits-and-the-learner-rule). The fit refuses `g_bounds` that move a known probability, and the bound repeats the check. Pass `g_bounds` that contain every known probability |
| omitted-variable limits when $\sigma^2=0$ | `inference_gap` | [the bound's standard error](validation-methods.md#standard-error-of-the-omitted-variable-bound) needs a positive maximal-bias scale. The point bounds remain, but the limit accessors refuse. An unreachable point robustness threshold is `None` |
| marginal sensitivity model bounds, `marginal_bounds()`, on a longitudinal fit, a per-arm outcome-adaptive `CTMLE` fit, `att` or `atc` on more than two arms, a controlled direct effect, or a missing treatment | `implementation_gap` | [marginal sensitivity model bounds](validation-methods.md#marginal-sensitivity-model-bounds), whose scope table gives every refusal of the bounds and its code. A longitudinal fit waits on [F16](../roadmap.md#f16-longitudinal-sensitivity-bound-estimation), because Tan (2025) gives population bounds and no sample estimator. The per-arm fit has no learner for the mechanism on every covariate ([X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator)). The other three need a second sensitivity parameter ([X87](../roadmap.md#x87-marginal-sensitivity-model-bounds-that-need-a-second-sensitivity-parameter)). `marginal_bound_refusal` in `src/cleverly/sensitivity/marginal.py` states each one |
| an E-value on a result that names only the column or only the level of an intermediate variable | `invalid_declaration` | [the E-value paths](validation-methods.md#e-value). The controlled direct effect that such a result would report is not defined. A fit made by `intermediate=` names both |
| correction diagnostics after ordinary TMLE or collaborative TMLE | `invalid_declaration` | those methods do not use the DR-TMLE correction system. A DR-TMLE fit with an empty guard also subtracts no correction term |
| a binomial ATT or ATC E-value conversion | `implementation_gap` | the analysis needs a conditional baseline risk and a supported conditional risk-ratio target. The library implements neither |
| a fixed-baseline E-value on a reference-arm mean that its own standard error does not separate from zero | the code of the exact risk-ratio refusal it falls back from: `implementation_gap` or `invalid_declaration` | [the E-value paths](validation-methods.md#e-value). The conversion divides by that mean, so the ratio has no stable denominator. The refusal adds this reason to the exact route's, whose alternative stays the remedy |
| a fixed-baseline E-value whose risk difference is at or below the negative of the reference-arm mean | as the row above | [the E-value paths](validation-methods.md#e-value). The difference implies a nonpositive risk in the contrast arm, and no risk ratio describes one |
| a cached-nuisance risk ratio after CV evaluation | `implementation_gap` | the estimator refuses nonlinear ratio targets on this evaluation path. Post-fit retargeting keeps that boundary |
| a point-treatment `msm=` or `effect_modification=` fit whose rows do not identify a targeting update, or an `msm=` whose terms vary only among rows of weight 0 | `DataError` before any learner | [the rows that identify the model](msm-projections.md#rows-that-identify-a-point-treatment-model). The estimate would depend on how the modifier is coded. The message names the arm and the terms |
| a bootstrap interval of such a fit, when more than half of the requested replicates fail because their rows do not identify the model | the limits are `nan`, with a reason | [the bootstrap rules](inference.md#bootstrap). The replicates left are a selected set |

### Targeting and fitting option refusals

These options are `Targeting(stopping=, step_bound=, step_search=, iterate=, node_bounds=, ratio_trim=)`,
`ModelSpec(outcome_by_arm=)`, `CollaborativeTMLEMethod(patience=)` and
`PointTreatment(treatment_adjustment=)`. A refusal is raised before any learner fits, unless the
row says otherwise. A malformed value raises `ValueError` with no record. Every other row carries
the code shown.
`tests/unit/test_stopping_rule.py`, `test_step_bound.py`, `test_best_iterate.py`,
`test_longitudinal_node_bounds.py`, `test_outcome_by_arm.py`, `test_patience.py`,
`test_treatment_covariates.py`,
`test_treatment_covariates_collaborative.py`, `test_hazard_targeting_rules.py`,
and `test_hazard_node_bounds.py` assert each text
with `pytest.raises(match=re.escape(...))`. `test_hazard_refusals.py` asserts the type and the
named part of each message.

| id | refused | class and code | message |
| --- | --- | --- | --- |
| R-a1 | `iterate=` other than `"last"` or `"best"` | `ValueError` | `iterate must be 'last' or 'best'; got {v!r}` |
| R-b1 | `stopping=` other than `"relative"`, `"scaled_var"` or `"sample_size"` | `ValueError` | `stopping must be 'relative', 'scaled_var' or 'sample_size'; got {v!r}` |
| R-c1 | `step_bound=` that is not a positive finite number, a `bool` included | `ValueError` | `step_bound must be a positive finite number; got {v!r}. step_bound=None takes the full Newton step` |
| R-c1a | `step_search=` that is not a `bool` | `ValueError` | `step_search must be True or False; got {v!r}` |
| R-c2 | `step_bound=` with `targeting="one_step"` on `TMLE`, `TargetingSpec`, `CausalStudy.estimate` or `CausalStudy.planned_fits`, or with `algorithm="one_step"` on `Targeting`. The text names the keyword that was typed. On the study route, a flat `targeting=` with a declared `survival_model="hazard"` raises R-c4 instead. The reroute reads the declared `survival_model`, before an engine resolves its default: `method="collaborative_tmle"` and `method="drtmle"` on a `TimeToEvent` design, whose unset model resolves to `"hazard"` later, get this text. So does a longitudinal design under `survival_model="iterated_mean"`, which builds no one-step walk; without `step_bound=` it meets `targeting='one_step' requires survival_model='hazard'` | `MethodConfigurationError`, `api_redirection` | `targeting='one_step' already walks the universal least-favorable submodel in steps of step_size. step_bound= bounds the steps of targeting='iterative'.` `Targeting` reads `algorithm=` in place of `targeting=` |
| R-c3 | `step_search=False` without `step_bound=` | `MethodConfigurationError`, `invalid_declaration` | `step_search= chooses how a bounded step is taken, so it needs step_bound=` |
| R-c4 | `step_bound=` with `survival_model="hazard"` and `targeting="one_step"`. `LTMLE` raises it when it validates its settings, after the malformed-value checks | `MethodConfigurationError`, `api_redirection` | `targeting='one_step' with survival_model='hazard' already walks the universal least-favorable submodel in steps of step_size. step_bound= bounds the steps of targeting='iterative'.` |
| R-abc1 | `iterate="best"`, a declared `stopping=` or `step_bound=` with `fluctuation="linear"` | `MethodConfigurationError`, `invalid_declaration` | `fluctuation='linear' solves the score equation in one closed-form step, so it has no iterate, stopping rule or step bound to choose. Remove iterate=, stopping= and step_bound=, or use fluctuation='logistic'` |
| R-abc2 | a non-default `stopping=`, `step_bound=`, `step_search=` or `iterate=` on `SDR`, `SDRMethod` | `MethodConfigurationError`, `invalid_declaration` | `the SDR estimator fits no fluctuation, so it has no logistic shrink, iteration limit or score tolerance. LTMLE takes stopping=, so pass the setting there.` The text names the keyword that was declared |
| R-abc3 | the same settings on `IPSI`, `IPSIMethod` | `MethodConfigurationError`, `invalid_declaration` | `IPSI fits no fluctuation: Kennedy's estimator averages the influence function at the fitted nuisances, so it has no logistic shrink, iteration limit, score tolerance or submodel.` |
| R-abc3a | the same settings on `GComputationMethod`, `IPWMethod`, `ParametricGFormulaMethod`, `SequentialGComputation`, `SequentialIPW`, `ParametricGFormula` | `MethodConfigurationError`, `invalid_declaration` | `{estimator} fits no fluctuation, so it has no logistic shrink, iteration limit or score tolerance. LTMLE takes stopping=, so pass the setting there.` |
| R-i1 | `node_bounds=` that names a grid time outside the fit, a cause the fit did not declare, a pair with `lower >= upper`, or a bound outside the outcome range. On a fit with `survival_model="hazard"` the range is $[0, 1]$, the hazard scale. The check runs at fit time before any learner. A value that is not a pair of numbers, or a `node_bounds=` that is not a mapping, raises `ValueError` with its own text | `ValueError` | `node_bounds names grid time {t!r}, which is not a node of this fit; its grid is {grid}`, `node_bounds names cause {c!r}; this fit declared {causes}`, `node_bounds at {t!r} needs lower < upper; got ({l!r}, {u!r})`, `node_bounds at {t!r} lies outside the outcome range [{a:g}, {b:g}]`, and on a hazard fit `node_bounds at {t!r} lies outside the hazard range [0, 1]` |
| R-i2 | a node of a fit with `survival_model="hazard"` whose upper bounds sum to more than one. The check runs at fit time before any learner | `CapabilityError`, `invalid_declaration` | `node_bounds at {t!r} has upper bounds summing to {s:g}; a hazard fit needs them to sum to at most 1, so that the bounded hazards leave room for no event. Lower the upper bounds at {t!r} so that they sum to at most 1.` |
| R-i3 | `node_bounds=` with `msm=` | `CapabilityError`, `implementation_gap`, roadmap X78 | `node_bounds= bounds the intercept fluctuation of a per-regimen mean. A working model over regimens pools one fluctuation across the regimens, and its bounded form is not built. Fit node_bounds= without msm=, and report the regimen levels.` |
| R-i4 | `node_bounds=` on `SDR`, `IPSI`, `SequentialGComputation`, `SequentialIPW`, `ParametricGFormula`, `SDRMethod`, `IPSIMethod`, `GComputationMethod` or `IPWMethod` | `MethodConfigurationError`, `invalid_declaration` | `{estimator} fits no logistic node fluctuation, so a node bound has nothing to bound. LTMLE(node_bounds=...) bounds the logistic fluctuation of each node.` |
| R-i5 | `node_bounds=` on a point-treatment functional | method configuration, `MethodConfigurationError`, `invalid_declaration` | `node_bounds= bounds the logistic fluctuation of each node of a longitudinal iterated-mean fit, and a point-treatment functional has no such nodes. Remove it, or declare a longitudinal or TimeToEvent design.` |
| R-i6 | a competing-risk fit with `survival_model="hazard"` that bounds some causes of a node and not others. The check runs at fit time before any learner | `CapabilityError`, `invalid_declaration` | `node_bounds bounds cause(s) {named} at {t!r} and not {missing}; a hazard fit bounds every cause of a node or none. A bounded node holds each cause on a fixed scale, and an unbounded cause there would share the mass the bounded causes leave. Bound every cause at {t!r}, or none of them.` |
| R-f1 | `outcome_by_arm=True` with a continuous dose, including a dose MSM and a shift policy on a dose. The check runs before any learner fits | `CapabilityError`, `invalid_declaration` | `outcome_by_arm=True fits one outcome regression per treatment arm, so it needs an arm-coded treatment. A continuous dose has no arms. Use outcome_by_arm=False, which fits one regression on the dose.` |
| R-f2 | an arm with no training row in a fold. It is raised at fit time | `DataError` | `outcome_by_arm=True found no row with {treatment} = {arm!r} and an observed outcome in {where}, so that arm's outcome regression has nothing to fit. Use fewer folds, or outcome_by_arm=False`. `{where}` reads "training fold {k}" or "the training sample" |
| R-f3 | `outcome_by_arm=` on a longitudinal design | `MethodConfigurationError`, `invalid_declaration` | `longitudinal TMLE cannot apply point-treatment option(s): ['outcome_by_arm']. Remove them or use a PointTreatment design.` |
| R-g1 | `patience=` that is not a positive integer, a `bool` included | `ValueError` | `patience must be a positive integer; got {p!r}` |
| R-g2 | `patience=` with `strategy="oat"` or `"derivative"`, which score no path | `ValueError` | `patience= stops the cross-validated scoring of a candidate path, and strategy={s!r} scores no path. It applies to 'greedy', 'ordered', 'discrete', 'lasso' and 'learners'` |
| R-h1 | `treatment_adjustment=` that names a column outside `adjustment=` | `DataError` | `treatment_adjustment names {cols} outside adjustment=. The treatment mechanism conditions on a subset of the adjustment set` |
| R-h2 | `treatment_adjustment=` with `CTMLE(strategy="oat")` | `CapabilityError`, `invalid_declaration` | `strategy='oat' fits the treatment mechanism on the outcome predictions, so treatment_adjustment= has no covariates to restrict. Use another strategy, or omit treatment_adjustment=.` |
| R-h3 | `treatment_adjustment=` with a point `incremental=` estimand | `CapabilityError`, `different_estimand` | `incremental= shifts the fitted propensity score, so a mechanism on {Wg} defines the shift on {Wg} and changes the estimand. Omit treatment_adjustment=, or treatment_covariates= in TMLE.fit.` |
| R-h4 | `treatment_adjustment=` with a known `treatment_probabilities=` | `DataError` | `treatment_adjustment= restricts a fitted treatment mechanism, and treatment_probabilities= supplies a known one. Remove one of them` |
| R-h5 | a C-TMLE `candidates=` or `ordering=` that names a covariate outside the declared subset | `ValueError` | `{arg} names {cols} outside treatment_adjustment=` |
| R-h6 | a repeated name in `treatment_adjustment=` | `DataError` | `treatment_adjustment repeats {cols}` |

[X78](../roadmap.md#x78-bounded-node-fits-under-a-working-model) tracks R-i3.

`TMLE.fit(treatment_covariates=)` raises R-h1, R-h4 and R-h6 with the argument named
`treatment_covariates` in place of `treatment_adjustment`.

A declared stopping rule can leave a fit unconverged. That is a result and not a refusal. The
fit warns, reports `converged=False`, and `score_check()` fails it.
[Stopping rules](point-treatment-tmle.md#stopping-rules-step-bound-and-best-iterate) gives the
text.

### AdaptiveIPTW refusals

`AdaptiveIPTW` and `AdaptiveIPTWMethod` raise every refusal in the first table before any learner
fits, except the range rule and the status row, which apply after the fit. A repeated fit forms
`covariance()`, `contrast()` and `ratio()` from its draws, as a repeated `TMLE` fit does. A spy
learner shows zero `fit` calls in `tests/unit/test_adaptive_iptw_refusals.py`. The
[contract page](adaptive-iptw.md) states the estimator. The ids follow the numbering of that test module.

| id | refused | class and code | where |
| --- | --- | --- | --- |
| R1 | a treatment that is not arm-coded, including a deterministic regime on a continuous dose | `CapabilityError`, `api_redirection` | use `TMLE` with `policies=[Shift(...)]` |
| R2b | `incremental=`, `learned_rule=` or `policies=` | `CapabilityError`, `api_redirection` | use `TMLE` |
| R3 | `att`, `atc` or an MSM | `CapabilityError`, `api_redirection` | use `TMLE` |
| R4 | `intermediate=`, or a non-default `intermediate_learner=` | `CapabilityError`, `implementation_gap` | [F5](../roadmap.md#f5-other-refused-c-tmle-and-dr-tmle-compositions). No weighting of `AdaptiveIPTW` is derived for a controlled direct effect |
| R8 | `targeting_scheme="fold"` | `MethodConfigurationError`, `implementation_gap` | [X61](../roadmap.md#x61-fold-targeting-and-fold-evaluation) part (d) |
| R9 | `cv_evaluation=True` | `MethodConfigurationError`, `implementation_gap` | [X61](../roadmap.md#x61-fold-targeting-and-fold-evaluation) part (d) |
| R10 | `n_bootstrap` above 0, or a non-default `bootstrap_resampling` | `MethodConfigurationError`, `inference_gap` | [X55](../roadmap.md#x55-bootstrap-extensions) part (d). Pass `treatment_probabilities=` for a Wald interval |
| R11 | `form` other than `"targeted"` or `"one_step"` | `ValueError` | `form must be 'targeted' or 'one_step'; got {form!r}` |
| R12 | longitudinal data, or `estimator_kwargs(longitudinal=True)` | `api_redirection`: `MethodConfigurationError` from `estimator_kwargs`, `CapabilityError` from `CausalStudy.estimate` | use `SequentialIPW` (`method="ipw"`) |
| R13 | a non-default `fluctuation`, `q_bounds`, `alpha`, `target_weights`, `step_size`, `targeting="one_step"`, `outcome_by_arm`, `iterate`, `stopping`, `step_bound`, `step_search`, `ratio` or `density_bins`; `outcome_learner=` together with `reduced_outcome_learner=` | `MethodConfigurationError`, `invalid_declaration` | the estimator fits no outcome regression, so the keyword does not apply |
| R19 | a classifier as the reduced learner of a stochastic regime | `MethodConfigurationError`, `invalid_declaration` | the regression target $g^*(a \mid W) Y$ is not binary |
| R20 | a known treatment mechanism with a declared missing treatment | the shipped refusal, `invalid_declaration` | a missing treatment needs $P(A = a \mid \text{treatment recorded}, W)$, which equals the declared mechanism only when recording is independent of treatment given $W$, and the fit cannot check that |
| R21 | `cross_fit=True` with `n_folds` below 3 | `MethodConfigurationError`, `invalid_declaration` | the fold-wise reduced regression needs designs from models that left out two folds. Pass `n_folds=3` or more, or `cross_fit=False` |
| repeated band | `repeats` above 1 with `simultaneous=True` and more than one estimate, when the fit would report intervals (a known complete-data mechanism) | `CapabilityError`, `inference_gap` | the band would read one draw's curve, not the median over draws. Leave `simultaneous` unset or pass `False`, request one estimate, or fit one split. A fit with an estimated mechanism builds no band and runs. [Repeated splits](adaptive-iptw.md#repeated-splits) |
| range rule | `rr`, `or` or `paf` requested when a Horvitz-Thompson mean leaves its domain, or lies within `tol` times its score scale of a boundary | `DataError`, `invalid_declaration` | raised after targeting. The default report and `estimands="all"` drop the target and warn with `DataWarning` |
| status | a standard error, an interval or a p-value on a fit with an estimated mechanism | `CapabilityError`, `inference_gap` | the status `estimated_mechanism_plugin`, reopened by [X36](../roadmap.md#x36-projected-variance-for-adaptiveiptw-with-a-declared-parametric-mechanism) |

An operation on the result refuses by name as well.

| operation | code | where |
| --- | --- | --- |
| `validate` | `api_redirection` | use `diagnostics.nuisance_models()` |
| `sensitivity.omitted_confounding`, `robustness_value`, `elements`, `benchmark`, `contour` | `api_redirection` | use `TMLE`. The bound needs an outcome regression |
| `sensitivity.missingness`, `tipping_gamma` | `api_redirection` | use `TMLE`. Each tilts an outcome regression |
| `sensitivity.simulated_confounding` on an MSM | `api_redirection` | use `TMLE`. The estimator fits no MSM (R3) |

### DoseResponseTMLE refusals

`DoseResponse` validates its declaration when it is built, and `DoseResponseTMLE.fit` raises every
other refusal in the table before any learner fits, except the zero-density rule. On a
`CausalStudy`, `identify(DoseResponseCurve(curve))` raises the data refusals, and `estimate()`
the method refusals that [the study route](dose-response.md#study-route) lists. The tests are in
`tests/unit/test_dose_response.py` and `tests/unit/test_dose_response_study.py`. The
[contract page](dose-response.md) states the estimator.

| refused | class and code | where |
| --- | --- | --- |
| a dose interval that is not finite with lower below upper, a dose outside it, doses that are not strictly increasing, bandwidths that are not positive and distinct, more than 200 pairs, two pairs whose names collide, an unknown kernel | `DataError` | fix the declaration |
| a binary, categorical or vector treatment, or a dose with fewer than 20 distinct values among rows with positive weight | `CapabilityError`, `invalid_declaration` | fit the levels as arms with `TMLE` |
| clustered rows (`id=`) | `CapabilityError`, `implementation_gap` | [X95](../roadmap.md#x95-dose-response-intervals-below-the-support-floor) part (b) |
| a cross-fitted continuous outcome with no `q_bounds=` | `CapabilityError`, the shared [outcome-scale refusal](cv-tmle.md#fold-and-outcome-scale-rules) | declare the outcome's range |
| a missing outcome, a missing treatment or an intermediate variable, declared on a prepared `CausalData` | `CapabilityError`, `implementation_gap` | [X10](../roadmap.md#x10-continuous-dose-msm-with-a-second-mechanism). The second mechanism would have to be evaluated at every node |
| a treatment with declared dose atoms; a declared known treatment mechanism | `CapabilityError`, `implementation_gap`. The known mechanism is refused when the data are built, since a continuous treatment has a density, not arm probabilities | dose atoms: [X95](../roadmap.md#x95-dose-response-intervals-below-the-support-floor) part (c); a known density: [X63](../roadmap.md#x63-missing-data-intermediates-and-designs) |
| a dose interval that leaves the observed dose range among rows with positive weight | `DataError` | the binned density is zero outside that range. Declare the interval with a margin inside it |
| an observed dose outside its row's declared support (`treatment_support=`) | `DataError` | the declaration contradicts the data |
| a declared support that excludes, on a positive-weight row, a dose inside a pair's kernel | `CapabilityError`, `invalid_declaration` | positivity fails by declaration. Narrow the bandwidths or move the doses |
| `DoseResponseCurve` on a design other than `PointTreatment`, and a method other than `tmle` or a `TMLEMethod` field the curve does not read | `CapabilityError` or `MethodConfigurationError` | [the study route](dose-response.md#study-route) gives each code |
| either memory phase predicted above `max_memory_bytes=`, or above the memory available when it is `None` (where the platform reports none, nothing is checked): the density's fit, 1.35 (`MARGIN`, the point guard's) times `max(k M, reading + 2 kept)` from `density_fit_memory` (the largest fold's hazard table, its vectors and the output bin probabilities `M` once per fold fitted at the same time `k`, the knot reading after the fold loop, and what the fitted density keeps), or the node pass, `kept` plus `node_memory` (the held per-fold predictions plus 1.25 times the largest of the outcome stage with its parallel workers, one row tile with the cells' per-row arrays, and the band with them). The message names every phase over budget and ends with the point guard's sentence that a learner's own working memory is not counted | `DataError`, after the fold draw and before any learner is fitted | for either phase, fewer density bins change the fitted model, and fewer parallel folds (`n_jobs`) help where the parallel copies set the peak. For the node pass, fewer pairs change the request and fewer `nodes_per_piece` can lower accuracy. Free RAM or raise an explicit budget only with enough RAM |
| a fitted density of zero at an observed dose or a node where a weight is nonzero | `DataError`, raised after the nuisance fit | narrow the dose interval |
| an interval for the unsmoothed curve, or a band over every dose in an interval | not offered | [F39](../roadmap.md#f39-unsmoothed-dose-response-curve) |
| `diagnostics.refute`, and the omitted-variable and marginal bounds of `result.sensitivity` | `CapabilityError`, `implementation_gap` | [X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator) part K. Each capability row reads `unavailable` before any call |
| `sensitivity.simulated_confounding` | `CapabilityError`, `implementation_gap` | [X66](../roadmap.md#x66-simulated-confounding-beyond-x82-part-f) part (l) |
| `sensitivity.evalue`, `missingness` and `tipping_gamma` | `CapabilityError`, `invalid_declaration` | a pair is a mean at one dose, not a contrast, and the fit takes no missing outcome to tilt. [Assessing the curve](dose-response.md#assessing-the-curve) states every row |

### Adaptive TMLE refusals

`TrialWithExternalData`, `TrialATE` and `AdaptiveTMLEMethod` raise every refusal below before any
learner fits. A spy in place of the engine shows zero calls in `tests/unit/test_atmle_refusals.py`.
The [contract page](adaptive-tmle.md) states the estimator.

| refused | class and code | where |
| --- | --- | --- |
| a treatment with more than two levels, a continuous dose, or a vector treatment | `CapabilityError`, `implementation_gap` | [F40](../roadmap.md#f40-adaptive-tmle-the-oracle-approximation-condition-and-the-underived-scope). Fit the trial rows alone with `PointTreatment` |
| a ratio-scale estimand on the pooled design | `CapabilityError`, `implementation_gap` | F40. Request `TrialATE` |
| an estimand other than `TrialATE` on the pooled design | `CapabilityError`, `different_estimand` | the design identifies the trial's effect, not an effect of the external rows |
| `TrialATE` on a design without trial membership | `CapabilityError`, `invalid_declaration` | declare `TrialWithExternalData(source=...)` |
| a method other than `atmle` on the pooled design | `CapabilityError`, `different_estimand` | the other methods read the pooled rows as one population. Fit `method="atmle"` |
| `method="atmle"` on a design without trial membership | `CapabilityError`, `invalid_declaration` | declare `TrialWithExternalData` |
| `CrossFitting(repeats)` above 1 | `MethodConfigurationError`, `inference_gap` | no source combines adaptive working-model fits across splits |
| a classifier `outcome_learner`, or a `SuperLearner` whose candidates are all classifiers, on an outcome that is not binary | `CapabilityError`, `invalid_declaration` | its `predict()` returns a class label, not the conditional mean the outcome regressions need. Pass a regressor |
| `form="cv"` with fewer than three folds, or with cross-fitting off | `MethodConfigurationError`, `invalid_declaration` | the form selects and targets each fold on the other folds. Use three or more folds or `form="pooled"` |
| a setting of `ModelSpec`, `CrossFitting`, `Targeting`, `Inference` or `Runtime` that the method does not read | `MethodConfigurationError`, `invalid_declaration` | each is refused by name, with its reason |
| `weights=`, `cluster=`, `strata=`, `intermediate=`, `treatment_missingness=` or `replicates=` on `TrialWithExternalData` | `CapabilityError`, `implementation_gap`, roadmap F40, when the design is declared | the adaptive TMLE has no weighted, clustered, stratum, held-intermediate, missing-treatment or replicate form. Fit the trial rows alone with `PointTreatment`, which takes each role |
| `treatment_probabilities=` on `TrialWithExternalData`, in any form other than `None` | `CapabilityError`, `implementation_gap`, roadmap F40, when the design is declared | the fit estimates the pooled treatment and trial-membership mechanisms, which a known trial probability does not fix. Fit the trial rows alone with `PointTreatment(treatment_probabilities=...)` |
| a null in the trial-membership column; a frame with no trial row, no external row, or one trial arm; an arm whose outcomes are all missing | `DataError` | the effect would be extrapolated |
| every sensitivity analysis, the refutation operations and the truncation curve | `CapabilityError`, `inference_gap` or `api_redirection` | the bounds assume a point-treatment fit. Each call names its reason |

The memory guard is the one refusal that reads the data's size. Its first check runs before any
learner, from the dictionary widths before the screens; its second runs after the learners, once
the working models are chosen ([memory and run time](adaptive-tmle.md#memory-and-run-time)).
`tests/unit/test_atmle_streamed.py` pins both, the first with learners that count their fits.

| refused | class and code | where |
| --- | --- | --- |
| a selection whose predicted peak exceeds `max_memory_bytes=`, or the memory available when it is `None` | `MethodConfigurationError`, `invalid_declaration` | the message names the effect and bias widths and `cleverly.WorkingBasis(interactions=False)` with its widths and predicted memory, when the basis is the default or a `WorkingBasis` with products |
| the working units at the selected widths, by the same budget | `MethodConfigurationError`, `invalid_declaration` | after the learners; the message names the selected widths and the additive basis |

### MediationTMLE refusals

`MediatedTreatment` refuses its role columns when it is declared. `CausalStudy.identify` raises the
design and estimand refusals, `estimate()` the method refusals, and `MediationTMLE.fit` the data
refusals, each before any learner fits. `tests/unit/test_mediation_refusals.py` checks the design,
estimand, method and data refusals, and `tests/unit/test_mediation_result.py` the capability rows
of the diagnostics and sensitivity analyses.
The [contract page](mediation.md) states the estimator.

| refused | class and code | where |
| --- | --- | --- |
| `missingness=`, `weights=`, `cluster=` or `strata=` on `MediatedTreatment` | `CapabilityError`, `implementation_gap`, roadmap X5, when the design is declared | the targeting step of Díaz et al. (2021) is fitted on complete, unweighted, independent rows. [X5](../roadmap.md#x5-natural-and-interventional-mediation-effects) |
| a treatment with more than 20 levels on `MediatedTreatment`, such as a continuous dose | `DataError`, `invalid_declaration`, when the data are read | a mediation design needs a discrete treatment. `PointTreatment(treatment_kind="continuous")` estimates effects of a dose, which do not split into direct and indirect effects |
| a confounder `Z` (`intermediate_confounder=`) with more than two values | `DataError`, `implementation_gap` | [F43](../roadmap.md#f43-mediation-with-a-non-binary-intermediate-confounder). The $q$ tilt is derived for a binary $Z$ only |
| `NaturalMediation()` on a design that declares `intermediate_confounder=` | `CapabilityError`, `invalid_declaration` | the natural effects are not identified when the treatment affects a mediator-outcome confounder. Identify `InterventionalMediation()` |
| a mediation estimand on a design other than `MediatedTreatment`; `ControlledDirectEffect` or another point estimand on `MediatedTreatment` | `CapabilityError`, `api_redirection` | declare the other design |
| `treated=` or `control=` that is not a level of the treatment, or the same level twice | `DataError`, `invalid_declaration` | fix the declaration |
| `IncrementalMediation()` on a treatment with more than two levels | `CapabilityError`, `invalid_declaration`, from `CausalStudy.identify` | the incremental effects of Hejazi et al. (2023) multiply the odds of a binary treatment. Identify `InterventionalMediation(treated=, control=)` |
| `IncrementalMediation()` with no `Incremental` intervention, or with two interventions of one name | `DataError`, `invalid_declaration`, when the estimand is declared | give at least one `Incremental`, each with its own `name=` |
| a direct `MediationTMLE(functional="incremental")` fit on a treatment with more than two levels, with no `Incremental` intervention, with two of one name, or with `scale="ratio"` | `DataError`, `invalid_declaration` | the incremental effects are defined for a binary treatment and reported on the difference scale. `IncrementalMediation` takes no `scale` |
| an empty adjustment set on `MediatedTreatment` without `randomized=True`, or a role column name that is not a string | `DataError`, when the design is declared | an empty set is an identification claim, not a nuisance-model default. Name the columns as strings |
| a binary outcome with fewer than two rows in either class, or a split in which every row of one class falls in one fold | `DataError`, `invalid_declaration`, before any learner and in `planned_fits` | a cross-fitted outcome regression needs both classes |
| `Targeting(g_bounds=(lower, upper))` with `upper` other than `1 - lower` | `MethodConfigurationError`, `invalid_declaration` | a mediation fit bounds each compared level's probability below only. Pass `g_bounds` as one number |
| `scale="ratio"` with an outcome that is not binary | `CapabilityError`, `invalid_declaration` | report the effects on the difference scale |
| a continuous outcome with no `Targeting(q_bounds=)`, an outcome outside the declared bounds, or `q_bounds=` with a binary outcome | `DataError`, `invalid_declaration` | declare bounds that hold every outcome, or remove them |
| a missing value in a mediator or in the confounder | `DataError` | a mediation fit reads every mediator on every row |
| a method other than `TMLEMethod` named `tmle` | `MethodConfigurationError`, `invalid_declaration` | the static effects have one estimator |
| `Inference(n_bootstrap=)` above 0 | `MethodConfigurationError`, `inference_gap` | [F2](../roadmap.md#f2-targeted-bootstrap-inference). The intervals come from the influence curve |
| a linear fluctuation, the one-step algorithm, another stopping rule, a step bound, the best iterate or, on a static fit, `max_iter`; fold targeting, fold evaluation, repeated splits or a split plan; simultaneous bands | `MethodConfigurationError`, `implementation_gap`, roadmap X5 | each is refused by name with its reason |
| any other setting of `ModelSpec`, `CrossFitting`, `Targeting`, `Inference` or `Runtime` that the fit does not read | `MethodConfigurationError`, `invalid_declaration` | remove it |
| a tilt whose score stays above `Targeting(tol=)` | `DataError`, after the nuisance fit | a clever covariate is too large for its submodel. Check positivity or raise `g_bounds` |
| an incremental targeting loop with a score above `Targeting(tol=)` after its passes (2,000 when `max_iter` keeps its default), or a non-finite score | `DataError`, after the nuisance fit | the message names the unsolved scores. Raise `Targeting(max_iter=)`, or check positivity of $g(1 \mid W)$ |
| `diagnostics.refute`, and the omitted-variable and marginal bounds of `result.sensitivity` | `implementation_gap`, capability row `unavailable` | [X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator) part L |
| `sensitivity.simulated_confounding` | `implementation_gap`, capability row `unavailable` | [X66](../roadmap.md#x66-simulated-confounding-beyond-x82-part-f) part (n) |
| `sensitivity.missingness` and `tipping_gamma` | `invalid_declaration`, capability row `not_applicable` | the fit takes no missing outcome to tilt |
| `diagnostics.truncation_curve` | `implementation_gap`, capability row `unavailable` | [X5](../roadmap.md#x5-natural-and-interventional-mediation-effects). Refitting at other bounds needs the fit's configuration kept |
| `plotting.curve()` on a mediation result | `CapabilityError`, `invalid_declaration` | the blocks and effects have no axis. Draw them with `forest()` |

### Experimental compositions

A [learned regimen](longitudinal-tmle.md#learned-regimens) always reads experimental.
With two folds, a failed pair or `fold_covariance=False`, its curve interval remains
available under the usual checks. The fit records `no_fold_covariance`.

A composition that no study covers, and whose code computes the requested quantity, runs. The
fit returns its estimates under the experimental label. The old refusal text becomes the reason of
the label, and the roadmap id becomes its evidence. `result.summary()` prints the reason, and
`estimate.support` holds it as data.

The preflight collects each such condition and goes on. A later refusal therefore still fires, and
no condition masks it. The fit reads no learner before the preflight ends.

`tests/unit/test_group_a_experimental_fits.py` checks each site below on four points.

1. The preflight collects the condition before any learner.
2. The fit carries the label, the reason, and the roadmap id.
3. The point lies within three standard errors of the truth, where the complete-case answer does not.
4. A deliberate mutation moves the point.

| contract | settings that run as experimental | roadmap |
| --- | --- | --- |
| arm-indexed, stacked | linear fluctuation, one-step update, weighted fluctuation | X60 |
| arm-indexed, stacked | `att` and `atc`, observation weights, clusters | X60 |
| arm-indexed, stacked | fold evaluation, `split_plan=`, `repeats` above 1, baseline strata | X53 |
| arm-indexed, stacked | `n_bootstrap > 0` | F2 |
| natural course, in sample | a linear fluctuation, one-step targeting, weighted targeting, `n_bootstrap > 0` | X60, X55 |
| natural course, stacked | the same settings, and `repeats` above 1, `split_plan=`, weights, clusters, a continuous outcome | X53, X60, F2 |
| `DRTMLE` with missing outcomes | `weights=` that tilt the target law | X62 |

`patience=` on a pre-ordered path runs as experimental. Its condition is collected in the same
preflight, and `tests/unit/test_option_support.py` checks each label against the fit without the
option. The support key records each option too (`point_key`, `longitudinal_key`), and
`step_bound=` and `iterate=` only under a declared stopping rule. A fit that declares an
option then matches only a row whose study declared it. Those are the `conditional-projection`,
`projection-compositions` and `projection-evidence` rows, which fit one outcome regression per arm
(`outcome_by_arm=True`) except on `T49.pooled` and `T50.pooled`, and the option rows below.

When the nearest row differs on options, the reason names each differing option, with
the fit's value when that value is a word, an integer, a truth value or `None`. Each key value
and the reason are checked in `tests/unit/test_support_key.py`. The
[population outcome conditions](inference.md#rare-outcomes-in-point-tmle) apply even on
a matching row. `OutcomeTailWarning` flags an interval with no declared continuous bounds
or one that assumes a binary outcome. Neither case refuses the fit. In the same way, an
interval with a clustered variance states that it describes [a population of
clusters](inference.md#a-population-of-clusters), with no warning and no change of label.

| option | supported on | runs as experimental | keeps the label of the fit | roadmap |
| --- | --- | --- | --- | --- |
| `stopping=` | `"scaled_var"` and `"sample_size"` on the binary `T52` rows ([study](method-evidence/option-stopping-point.md)) and the `G55` rows ([study](method-evidence/option-stopping-ltmle.md)) | the continuous `T52` intervals without declared bounds and a rule outside those rows, for example with `step_bound=`, `iterate="best"`, a learned regimen or a one-step end-of-study `LTMLE` walk | `"relative"` | none |
| `iterate=`, `step_bound=` | the rows of the fit without them | never on their own | under `stopping="relative"` the walk stops only at the solution of the score equation, to `tol` | none |
| `outcome_by_arm=` | `True` for the ATE on binary and stacked bounded outcomes and for arm means on binary outcomes in sample ([T53 study](method-evidence/option-outcome-by-arm.md#limitations)) | stacked arm means, withheld intervals included, continuous in-sample intervals without declared bounds, every interval requested with a risk or odds ratio, post-fit ratios and contrasts, and targets outside T53 such as ATT and ATC | `False` | none |
| `patience=` | `"greedy"` on the `C12.greedy` row ([study](method-evidence/option-patience.md)) | `"greedy"` outside that row, and every value on `"ordered"`, `"discrete"`, `"lasso"` and `"learners"`. On a pre-ordered strategy the label is permanent: the order is fixed before any risk is read, so the counter can stop before a candidate the outcome regression needs, at every sample size | `None` | none |
| `treatment_adjustment=` | a declared subset for binary outcomes, with the ATE in sample or stacked and arm means in sample ([T54 study](method-evidence/option-treatment-adjustment.md#limitations)) | stacked arm means, withheld intervals included, every estimate requested with a risk or odds ratio, post-fit ratios and contrasts, and other fits outside T54 such as ATT and ATC | the whole adjustment set | none |

The longitudinal support rows read the fitting options of `_x33_options` in
`src/cleverly/_support_families/_build.py`. The point-only rows `G56` of the
[ratio-trim study](method-evidence/option-ratio-trim.md) cover `ratio_trim=` on `LTMLE` and
`SDR` with linear outcome regressions. The point-only rows `G65` of the
[hazard ratio-trim study](method-evidence/option-ratio-trim-hazard.md) cover it on the hazard
`LTMLE`, for one cause, one baseline treatment and static or known-policy regimens. The row `G57` of the
[Markov-order study](method-evidence/option-markov-order.md) covers a declared `markov_order` on
`LTMLE`.

The rows `G55` of the
[LTMLE stopping-rule study](method-evidence/option-stopping-ltmle.md) cover a declared stopping
rule on the end-of-study Newton walk and on the held survival hazard walk, each with two static
regimens. Any other longitudinal fit with a stopping rule carries the experimental label. The
rows `G45.mean_model` and `G45.hazard_model` of the
[node-bounds study](method-evidence/survival-node-bounds.md) cover `node_bounds=` together with
`hazard_pooling="pooled"` on a held survival design with two arms, fitted in sample. Any other
fit with `node_bounds=` or pooled censoring carries the experimental label.

These requests stay refused, because the code returns a misleading number or has no path:

| refused | why |
| --- | --- |
| a cross-fitted missing-outcome fit outside the two contracts (`tmle.off_contract_axes`) | the interval is misleading |
| `targeting_scheme="fold"` under either contract | the interval is misleading |
| a clustered `CTMLE` fit with missing outcomes | the interval is misleading |
| fold evaluation of the stacked natural-course mean | the fold-evaluated report has no natural-course mean to read |
| a continuous outcome without `q_bounds`, `intermediate=`, a selector-based `CTMLE`, `DRTMLE` on the natural-course target | an invalid declaration, or an estimator with no written result |

### Missing-outcome natural-course contracts

`NaturalCourseMean()`, `PopulationAttributableRisk()` and `PopulationAttributableFraction()` with
`missingness=` and at least one missing outcome have two TMLE contracts. A request that reads the
natural course beside arm targets meets the same contracts.
`CrossFitting(enabled=...)` selects the contract. The table gives each requirement, the
compositions that each contract refuses, and the compositions that it runs with the
[experimental label](#experimental-compositions).

| requirement | ordinary TMLE, `enabled=False` | stacked CV-TMLE, `enabled=True` |
| --- | --- | --- |
| target | `ey_obs`, `par`, `paf`, or `ey_obs` beside arm means, contrasts, ATT and ATC. `estimands="all"` keeps its arm-only list | the same. ATT and ATC run as experimental under the arm-indexed contract |
| estimator | `TMLE`. `CTMLE` and `DRTMLE` are refused. `DRTMLE(guard=())` is the ordinary TMLE, and the message names `TMLE` | the same |
| treatment | two or more arms | two or more arms. With three or more, the scalar `ey_obs` also needs two respondents in each arm |
| outcome | binary, or continuous with declared `q_bounds`. A continuous outcome without `q_bounds` is refused | binary. A continuous outcome runs as experimental |
| outer folds | one fold | package-generated folds with `stratify_by="none"` and `n_folds` of at least 5. One fold and stratified folds are refused. `split_plan=` runs as experimental |
| repeats | `repeats=1`. A larger value fails when `CrossFitting` is constructed, because no split exists to repeat | `repeats=1`. A larger value runs as experimental ([X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants)) |
| targeting | `Targeting(fluctuation="logistic", algorithm="iterative", target_weights=False)`. A linear fluctuation, one-step targeting, and weighted targeting run as experimental ([X60](../roadmap.md#x60-settings-of-the-stacked-and-natural-course-contracts)) | the same, with `targeting_scheme="pooled"` and `fold_evaluation=False`. Fold targeting and fold evaluation are refused |
| inference | influence-curve Wald interval. `n_bootstrap > 0` runs as experimental ([X55](../roadmap.md#x55-bootstrap-extensions) part (a)) | influence-curve Wald interval. `n_bootstrap > 0` runs as experimental ([F2](../roadmap.md#f2-targeted-bootstrap-inference) holds the bootstrap of the stacked fit) |
| rows | fixed `weights=`, `id=` and baseline strata are admitted. `intermediate=` is refused | unweighted iid rows. Weights and clusters run as experimental. `intermediate=` is refused. The scalar `ey_obs` admits baseline strata. PAR, PAF, and a joint fit meet the arm-indexed contract ([X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants) part (e)) |
| response support | no added check | at least two respondents and two nonrespondents in the sample, and one of each in every training complement |

Three checks enforce the two contracts. Each check runs at a different time and raises a different
error. A composition that runs as experimental raises nothing. The preflight collects its
condition, and the fit carries the condition as the reason of the label.

| check | error | code | when it runs |
| --- | --- | --- | --- |
| a cross-fitting declaration that is invalid by itself | `MethodConfigurationError`. The engine raises `ValueError` with the same reason | `invalid_declaration`, and `implementation_gap` for a stratified fold policy | when `CrossFitting` or `TMLEMethod` is constructed |
| a composition this target does not support | `CapabilityError` | `implementation_gap` or `invalid_declaration`, by requirement | when the fit starts, before any learner is fitted |
| response support | `DataError` | `invalid_declaration` | after fold generation, before either learner receives data |

The composition check refuses a `CTMLE` fit and a `DRTMLE` fit as an `implementation_gap`. The
message names [X51](../roadmap.md#x51-c-tmle-point-estimates-for-further-targets) for `CTMLE` and
[X50](../roadmap.md#x50-further-dr-tmle-compositions) for `DRTMLE`. On the stacked fit it also
refuses fold targeting and fold evaluation ([X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants)),
and `intermediate=`
([X60](../roadmap.md#x60-settings-of-the-stacked-and-natural-course-contracts)). It refuses a
continuous outcome without `q_bounds` as an `invalid_declaration`. Fold targeting and the
cross-fitted off-contract regimes stay refused because the code returns a misleading interval
there. Fold evaluation stays refused because the fold-evaluated report has no natural-course mean
to read.

Every other row of the table above runs. The condition text of the old refusal becomes the reason of
the label, and the roadmap id becomes its evidence. The check collects the condition and
continues, so a condition never hides a later refusal.

The declaration check is not specific to this target. One function runs its steps in a fixed order,
and it returns the first reason it finds. The declaration and the engine therefore give one reason
for one input. A reason that names the cross-fitting switch names `enabled` from the declaration
and `cross_fit` from the engine.
`tests/unit/test_split_plan.py::TestOneInputEarnsOneReasonAtBothLayers` checks that both layers
give the same reason.

| order | the declaration check refuses | code |
| ---: | --- | --- |
| 1 | `repeats` below 1 | `invalid_declaration` |
| 2 | a `split_plan` that is not a `SplitPlan` | `invalid_declaration` |
| 3 | a plan that records no generator. See [reusable outer split plans](cv-tmle.md#reusable-outer-split-plans) for the two plans that carry the record | `invalid_declaration` |
| 4 | a plan that the declared fold policy cannot use. A plan requires cross-fitting with at least two folds, and its fold and repeat counts must fit the declaration | `invalid_declaration` |
| 5 | a plan together with `n_bootstrap` above 0. `TMLEMethod` runs this step, because it holds both settings | `invalid_declaration` |
| 6 | `repeats` above 1 with cross-fitting disabled | `invalid_declaration` |
| 7 | cross-fitting declared with fewer than two folds | `invalid_declaration` |
| 8 | a fold-stratification policy this package draws no split under. `stratify_by` other than `"none"` is refused whenever the fit draws a split, including selector-based C-TMLE at every setting | `implementation_gap` |

A `split_plan` can pass the declaration check and still fail the natural-course contract. Under
`enabled=True`, a valid plan constructs, and the stacked contract refuses it when the fit starts.
Under `enabled=False`, step 4 refuses any plan at construction.

| response-support failure | what the message tells you to do |
| --- | --- |
| the sample holds fewer than two respondents or fewer than two nonrespondents | use the in-sample estimator. No fold count or `random_state` can succeed |
| one training complement holds no respondent or no nonrespondent | the message names the repeat and the fold. Use the in-sample estimator, or collect more observations at the rare level |

Both messages name the in-sample estimator as `CrossFitting(enabled=False)`, or `cross_fit=False`
on the engine. One fold balances nothing, so no fold policy is part of the remedy. Neither message
names a redraw, because the split reads neither the response indicator nor the outcome.

`stratify_by="none"` is the default, and it is the only policy any fit that draws a split accepts.
It is not special to these two contracts. `"treatment"` and `"treatment+outcome"` are refused when
the fit draws a split, and at every setting for selector-based C-TMLE, whose search draws selection
folds without cross-fitting. An in-sample outcome-adaptive fit draws no split. It accepts the
declaration and applies none of it. The
[fold and outcome-scale rules](cv-tmle.md#fold-and-outcome-scale-rules) give the audit behind the
refusal and the message each layer raises.

### Missing-outcome arm-indexed contract

The contract covers the arm-indexed mean group `ey`, `ey0`, `ey1`, `ate`, `rr`, `or`, `att`, and
`atc` under cross-fitting with at least one missing outcome. It applies to an ordinary TMLE or
C-TMLE fit under three conditions. The parameters are indexed by the arms of a discrete treatment.
The design declares no intermediate. The request is not the scalar `NaturalCourseMean`.

A per-arm outcome-adaptive C-TMLE fit reports a point estimate only, so this contract does not
govern it. [The per-arm contract](collaborative-tmle.md#baseline-strata-and-missing-data-in-the-per-arm-design)
states its own preflight.

A request that reports `ey_obs`, PAR or PAF beside arm targets meets this contract and the
natural-course contract, and its admitted list includes `ey_obs`, `par` and `paf`.
[Stacked CV-TMLE for arm-indexed targets](point-treatment-tmle.md#stacked-cv-tmle-for-arm-indexed-targets)
defines the estimator, its preflight, and its evidence.

| requirement | admitted | refused |
| --- | --- | --- |
| estimator | `TMLE` or `TMLEMethod` | `CTMLE` or `CollaborativeTMLEMethod`, other than the per-arm `oat` design. `DRTMLE` raises its own refusal at every `guard`, including `guard=()` |
| targets | `ey`, `ey0`, `ey1`, and `ate`. `rr` and `or` for a binary outcome | `att` and `atc` run as experimental, also when the default list or `"all"` includes them. A continuous `rr` or `or` stays refused, as for every fit |
| treatment | two or more arms | none |
| outcome | binary, or continuous with a fixed `q_bounds` equal to the known support | continuous with `q_bounds=None` |
| outer folds | package-generated folds with `stratify_by="none"` and `n_folds` of at least 5 | `split_plan=` runs as experimental. A stratified policy and one fold are refused earlier, by the declaration check |
| repeats and targeting | `repeats=1` and `targeting_scheme="pooled"` | `repeats` above 1 runs as experimental. `targeting_scheme="fold"` is refused |
| fluctuation | `Targeting(fluctuation="logistic", algorithm="iterative", target_weights=False)` and `fold_evaluation=False` | a linear fluctuation, one-step targeting, weighted targeting, and fold evaluation run as experimental |
| rows | unweighted iid rows | observation weights, clusters, and baseline strata run as experimental |
| inference | pointwise influence-curve Wald intervals and the simultaneous band | `n_bootstrap > 0` runs as experimental |
| content | at least the minimum in the [preflight table](point-treatment-tmle.md#stacked-cv-tmle-for-arm-indexed-targets) | a sample or a training complement below that minimum. A sample below its minimum is refused with a remedy that does not repartition, because no partition can succeed |

Three checks enforce the contract. The table gives the error of each check and the time at
which it runs.

| check | error | code | when it runs |
| --- | --- | --- | --- |
| a composition outside the contract that stays refused | `CapabilityError` | `implementation_gap` or `invalid_declaration`, by requirement | when the fit starts, before fold generation and before any learner is fitted |
| `DRTMLE` with `delta=` and `cross_fit=True` | `CapabilityError` | `implementation_gap` | when the fit starts, before any learner is fitted |
| minimum content | `DataError` | `invalid_declaration` | after fold generation, before any learner is fitted |

A `DRTMLE` fit with missing outcomes and `cross_fit=True` raises the second `CapabilityError` in
the table at every `guard`, including `guard=()`, and under every fold policy.
`tests/unit/test_drtmle_missing.py` checks the `guard=()` case with zero learner calls.

The composition check runs its steps in a fixed order. A fit that breaks several rules meets the
first refusal. Each message names the missing result and the setting that the contract admits.
A setting message gives both the engine keyword and the public spelling. A step marked
*experimental* does not stop the fit. It adds a condition to the label and the check goes on, so a
later refusal still fires.
`tests/unit/test_arm_indexed_stacked_mar.py` checks each step through the engine and through
`TMLEMethod`, with zero learner calls.

| order | the composition check meets | outcome | code | roadmap item |
| ---: | --- | --- | --- | --- |
| 1 | C-TMLE | refused | `implementation_gap` | [X51](../roadmap.md#x51-c-tmle-point-estimates-for-further-targets) |
| 2 | `fluctuation="linear"` | experimental | `implementation_gap` | [X60](../roadmap.md#x60-settings-of-the-stacked-and-natural-course-contracts) |
| 3 | `algorithm="one_step"` | experimental | `implementation_gap` | X60 |
| 4 | `target_weights=True` | experimental | `implementation_gap` | X60 |
| 5 | `fold_evaluation=True` | experimental | `implementation_gap` | [X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants) |
| 6 | `att` or `atc` | experimental | `implementation_gap` | X60 |
| 7 | a continuous outcome with `q_bounds=None` | refused | `invalid_declaration` | none |
| 8 | `split_plan=` | experimental | `implementation_gap` | X53 |
| 9 | `repeats` above 1 | experimental | `implementation_gap` | X53 |
| 10 | `targeting_scheme="fold"` | refused | `implementation_gap` | X53 |
| 11 | observation weights | experimental | `implementation_gap` | X60 |
| 12 | clusters | experimental | `implementation_gap` | X60 |
| 13 | baseline strata | experimental | `implementation_gap` | X53 |
| 14 | `n_bootstrap > 0` | experimental | `inference_gap` | [F2](../roadmap.md#f2-targeted-bootstrap-inference) |

The list once held a stratified fold policy and a fold count below two. The declaration check
refuses both, so neither step can run. A copied or modified estimator can still carry the refused
policy. The fit then raises `CapabilityError`, a subclass of `ValueError`, with the declaration
check's own reason. A result that holds such an estimator reads its `refit_nuisances` replay slot
false, with the code `point_replay_refit_configuration`.

A refusal that has an in-sample alternative names it as `CrossFitting(enabled=False)`. The engine
form is `cross_fit=False`. An in-sample fit that draws no split keeps whatever fold policy the
declaration carries and applies none of it. Selector-based C-TMLE draws selection folds at every
setting, so it refuses a stratified policy in sample as well.

### Replay-only unavailability

The longitudinal truncation grid can be scientifically supported while one result cannot replay
it. `result.replayability.unreconstructible` carries the omission codes below as data. The capability
row states the same codes inside its prose `reason`, so read the attribute when you want them as
data. A refused replay carries the reason code `invalid_declaration`. `cleverly` exports
no name for the omission code literals. Compare an omission code against the spelling in the
table. The fitted-bound equality check is different: it can only run when the curve is invoked.

Replay accepts an outcome or pseudo-outcome learner only when every `random_state` parameter of
the learner as the fit resolved it holds an explicit integer. A fit with an integer `random_state`
first gives that seed to every `random_state` of the learner that is `None`, at any depth, and a
Super Learner with an integer `random_state` gives its own seed to every library member with no
seed of its own. The check reads the resolved learner, each nested learner, and each member of a
Super Learner library, and it reads each library member as the Super Learner's fit seeds it. A
`None` held inside a list or dict parameter, such as a search grid, is out of that seed's reach
and is refused. With `repeats` above 1 each draw passes its own seed, a fresh integer under
`random_state=None`. The check reads the declared parameter and not the fitted behavior, so a
`None` that no seed reaches is refused even where the fit is deterministic.

| the learner you pass | what replay does |
| --- | --- |
| `LinearRegression()` | accepts it, because the class declares no `random_state` |
| `LogisticRegression(random_state=0)` | accepts it, because the declared state is an explicit integer |
| `LogisticRegression()`, fit with an integer `random_state` | accepts it, because the fit gives the learner its seed |
| `LogisticRegression()`, fit with `random_state=None` at one draw | refuses it as `longitudinal_replay_random_state_unseeded` |
| `SuperLearner(library=[LogisticRegression()], random_state=None)`, fit with `random_state=None` at one draw | refuses it as `longitudinal_replay_random_state_unseeded` |
| `LogisticRegression(random_state=rng)`, for a generator `rng` | refuses it as `longitudinal_replay_random_state_non_integer` |

`tests/unit/test_longitudinal_truncation_refit.py` checks an unseeded learner, a non-integer state,
a library member that inherits an integer seed and replays exactly, the same member under an
ensemble no seed reaches, and a seeded stochastic learner that replays exactly.
`tests/unit/test_refusal_paths.py` checks that a forest with no seed of its own is refused under a
fit with `random_state=None` and replays exactly under an integer `random_state`.

| omission code | refusal code | replay boundary |
| --- | --- | --- |
| `longitudinal_replay_learner_unclonable` | `invalid_declaration` | an outcome or pseudo-outcome learner cannot be cloned |
| `longitudinal_replay_random_state_unseeded` | `invalid_declaration` | a replayed learner or nested learner has a random state of `None` that no seed reaches |
| `longitudinal_replay_random_state_non_integer` | `invalid_declaration` | a replayed learner or nested learner declares a non-integer random state |
| `longitudinal_replay_fitted_bound_mismatch` | `invalid_declaration` | invocation-time preflight found that a full replay at the fitted bound differs from the stored fitted artifacts |

The static recipe omissions make the capability row `unavailable`. A fitted-bound mismatch instead
raises a stable `CapabilityError` from that invocation; it is not known when the capability row is
built. Missing `bounds` or the refit opt-in makes a combined report `deferred`, because the caller
can supply either request.

A point-treatment result has two codes of its own. `replayability()` reads each one without a
fit, and every row that needs the false slot reads `unavailable`.

| omission code | refusal code | replay boundary | slots |
| --- | --- | --- | --- |
| `point_replay_function_declaration` | `invalid_declaration` | a stored regime or MSM function lacks an accepted known-function declaration | both slots read false |
| `point_replay_refit_configuration` | `invalid_declaration` | the package refuses the stored estimator configuration before a refit. The slot runs every check that `refit()` runs before a learner, including the design checks of an estimator subclass. A stratified fold policy, a cross-fitted continuous outcome with `q_bounds=None`, and a C-TMLE search on clustered data are such configurations | `refit_nuisances` reads false. `retarget_cached_nuisances` stays true, because the cached nuisances still retarget |

The second code reads the checks that `refit()` runs before its first learner. These are the fold
policy and four data contracts. `TestTheRefitSlotReadsTheRefitPreflight` in
`tests/unit/test_capability_row_predicates.py` checks each slot against the call it describes.

An effect curve has two codes of its own. A row that needs a false slot reads `unavailable`, and
its refusal names a refit of the curve. `test_a_curve_without_its_fit_refuses_every_reading_by_its_replay_record`
in `tests/unit/test_curve_assessment.py` checks both codes.

| omission code | refusal code | replay boundary |
| --- | --- | --- |
| `curve_replay_no_producing_fit` | `invalid_declaration` | the curve keeps no producing fit. Every slot reads false |
| `curve_replay_no_producing_estimator` | `invalid_declaration` | the producing fit keeps no estimator. Only `summarize_existing_artifacts` stays true, so the summaries run and the refits refuse |

An exposure-ranking run with `keep_fits=False` keeps each candidate's estimates and drops its
fit. Its `fits` and every assessment row then refuse as `api_redirection`, its `replayability`
reads every slot false with `("candidate fits",)` as what is missing, and the remedy is a run
with `keep_fits=True`. `tests/unit/test_rank_exposures.py` checks it.

### Hazard and isotonic survival refusals

[Hazard-based survival targeting](longitudinal-tmle.md#hazard-based-survival-targeting) and
[the isotonic projection](longitudinal-tmle.md#the-isotonic-projection) refuse each composition
below by name. Each refusal is raised before any learner. `tests/unit/test_hazard_refusals.py` pins
the type and the named part of the message of each one, with learners that raise if they are fitted. `tests/unit/test_hazard_targeting_rules.py` pins H13.

| id | trigger | when | type and code | message |
| --- | --- | --- | --- | --- |
| H3 | `survival_model="hazard"` on an end-of-study outcome | `fit` | `CapabilityError`, `invalid_declaration` | "survival_model='hazard' needs an event indicator at every node, and this fit declares one end-of-study outcome. A hazard is the chance of the event at a node among the units still at risk, so an outcome measured once has none." |
| H3 | `isotonic=True` on an end-of-study outcome | `fit` | `CapabilityError`, `invalid_declaration` | "isotonic=True makes a curve over the horizons monotone, and an end-of-study fit reports one horizon." |
| H4 | `targeting="one_step"` with `survival_model="iterated_mean"` | construction | `ValueError` | "targeting='one_step' requires survival_model='hazard'. The one-step walk moves one set of hazards toward the score equations of every horizon together (Cai and van der Laan 2020). A one-step update of the iterated-mean recursion is not built. Set survival_model='hazard' on a survival design, or keep targeting='iterative' and set isotonic=True for a monotone curve" |
| H5 | `msm=` with `isotonic=True` | construction | `CapabilityError`, `api_redirection` | "msm= with isotonic=True is not built. The isotonic projection moves the levels of one curve and leaves their influence curves as they were, and a working model fitted to projected levels has no influence curve this package derives. Set isotonic=False. survival_model='iterated_mean' takes msm= on every design, and survival_model='hazard' with targeting='one_step' takes it where the design admits a hazard fit and projects monotone curves." |
| H6 | `pseudo_learner=` with `survival_model="hazard"` on a design without a covariate after baseline | `fit` | `ValueError` | "pseudo_learner= is not used with survival_model='hazard' on a design with baseline covariates only. Such a fit regresses the event indicator at each node and fits no pseudo-outcome. Pass the hazard learner as outcome_learner=". With a covariate after baseline, `pseudo_learner` fits the regressions of the future |
| H8 | an unknown `targeting`, `survival_model` or `isotonic` value, or a `step_size` that is not positive and finite | construction | `ValueError` | "targeting must be 'iterative' or 'one_step'; got {v!r}", "survival_model must be 'iterated_mean' or 'hazard'; got {v!r}", "isotonic must be True or False; got {v!r}", and "step_size must be a positive finite number; got {v!r}". A `step_size` under `targeting="iterative"` is accepted and unused |
| H9 | `q_bounds=` with `survival_model="hazard"` | `fit` | `ValueError` | the binary-outcome refusal, "q_bounds does not apply to a binary outcome" |
| H10 | `survival_model="hazard"` or `isotonic=True` on a point-treatment functional | method configuration | `MethodConfigurationError` | "survival_model= and isotonic= apply to a survival curve over time nodes, and a point-treatment functional has no curve. Remove them, or declare a longitudinal or TimeToEvent design" |
| H12 | a non-default `survival_model`, `targeting`, `step_size` or `isotonic` on `SDRMethod`, `IPSIMethod`, `GComputationMethod`, `IPWMethod` or `ParametricGFormulaMethod` | method configuration | `MethodConfigurationError` | "survival_model=, a hazard targeting= algorithm, step_size= and isotonic= are settings of the targeted fit, method='tmle'. The {method} estimator fits no hazard, and no registered study measures its projected curve. Fit method='tmle', or remove them". The `SDR`, `IPSI`, `SequentialGComputation`, `SequentialIPW` and `ParametricGFormula` engines do not take these keywords, and raise `TypeError` |
| H13 | `step_bound=` with `targeting="one_step"` (R-c4), on `LTMLE` or on `CausalStudy.estimate` and `CausalStudy.planned_fits` with `survival_model="hazard"`. On the study route it is raised while the method's settings are read, so it comes before H10 and H12 | construction | `MethodConfigurationError`, `api_redirection` | "targeting='one_step' with survival_model='hazard' already walks the universal least-favorable submodel in steps of step_size. step_bound= bounds the steps of targeting='iterative'." |
| H14 | `msm=` with `survival_model="hazard"` and `targeting="iterative"` | construction | `MethodConfigurationError`, `api_redirection` | "msm= with survival_model='hazard' needs targeting='one_step'. A working model's cells span the horizons, and the per-horizon algorithm restarts from the initial hazards at each horizon, so no one set of hazards solves the coefficient scores. Set targeting='one_step'." |
| H15 | a modified treatment policy at a node after the first, with `survival_model="hazard"` | `fit` | `CapabilityError`, `api_redirection` | "regimen {label!r} holds a modified treatment policy at node {k}, after the first decision. The policy reads the treatment each unit would have received at that node under the earlier intervention, so the hazard plug-in would need the law of that natural treatment as a targeted factor. Use survival_model='iterated_mean', which supports a modified treatment policy at every node." |
| H16 | a tuned cap (`DoseQuantile`, `SupportBoundary`) or a `FittedPolicy` with `survival_model="hazard"` | `fit` | `CapabilityError`, `api_redirection` | "regimen {label!r} tunes its cap from the treatment law, and survival_model='hazard' does not build the tuner's term in the influence curve. Use survival_model='iterated_mean', which builds it." A fitted policy reads "regimen {label!r} holds a fitted policy, and survival_model='hazard' does not build the fold-average parameter of a policy fitted on each fold. Use survival_model='iterated_mean', which builds it." |
| H17 | a design with a treatment at several nodes where a regimen draws from a known policy and the enumerated treatment paths would put the predicted traced (`tracemalloc`) peak of the hazard fit above 2 GiB, or above `max_memory_bytes=` when it is set. Static arms and rules add one path each and are not capped, as the held design is not | `fit` | `CapabilityError`, `api_redirection` | "regimen {label!r} draws its treatment from a known policy at {m} nodes, which gives {u} treatment paths with positive probability. The hazard fit holds the hazards of every path for every unit and cause, and {n} units, {T} nodes, {U} paths, {J} causes and {p} design columns give a predicted traced peak of {peak} GiB, above the limit of 2 GiB. Use survival_model='iterated_mean', which needs no path enumeration, or pass max_memory_bytes= a limit the machine can hold (an argument of LTMLE, and a keyword of estimate() or a field of Runtime on a study)." With `max_memory_bytes=` set, the limit it names replaces "the limit of 2 GiB" |
| H18 | a `Separable` regimen on a design with a treatment at several nodes | `fit` | `CapabilityError`, `api_redirection` | "a Separable regimen is built for one baseline treatment held over every node, and this design declares a treatment at {k} nodes. A separable effect splits that one treatment into the components that act on each cause. Declare one baseline treatment held over every node, as treatment='A', for separable effects. A treatment at several nodes takes static regimens, known rules and known policies." `hazard_pooling="pooled"` on such a design meets the pooled-design refusal, and `SurvivalCTMLE` and `SurvivalDRTMLE` meet their own refusal of a treatment at several nodes |
| H19 | `msm=` beside a modified treatment policy regimen, with `survival_model="hazard"` | `fit` | `CapabilityError`, `api_redirection` | "msm= with survival_model='hazard' cannot take the modified treatment policy {label!r}. Each such policy is targeted by its own weighted walk, and a coefficient score sums cells of every regimen, so no one walk solves it. Fit msm= with survival_model='iterated_mean', which takes a modified treatment policy cell." |
| H20 | a `Separable` regimen beside a modified treatment policy regimen | `fit` | `CapabilityError`, `api_redirection` | "a Separable regimen and the modified treatment policy {label!r} cannot share one fit. A separable fit targets every regimen of the fit on the two hazard factors, and a modified treatment policy needs its own weighted walk. Fit the separable regimens and the modified treatment policy in two LTMLE calls." |
| H21 | a modified treatment policy at the first node of a design with a treatment at several nodes, with `survival_model="hazard"` | `fit` | `CapabilityError`, `api_redirection` | "regimen {label!r} holds a modified treatment policy at the first of {T} decisions. survival_model='hazard' targets a modified treatment policy on one baseline treatment held over every node, and this design has a treatment at each node. Use survival_model='iterated_mean'." |
| H22 | a continuous or mixed treatment node after the first, with `survival_model="hazard"` | `fit` | `CapabilityError`, `api_redirection` | "survival_model='hazard' on a design with a treatment at several nodes needs a categorical treatment at every node, and node {k} ({name!r}) {what}. Use survival_model='iterated_mean'." `{what}` is "is continuous" or "is a vector with a dose" |
| H23 | `markov_order=` on a design with a treatment at several nodes and no covariate after baseline, with `survival_model="hazard"` | `fit` | `CapabilityError`, `api_redirection` | "markov_order= restricts each node's hazard to the last nodes of the history, and survival_model='hazard' on a design with a treatment at several nodes builds its paths and their hazards on the whole treatment history. Its influence curve under that restriction is not derived here. Use survival_model='iterated_mean' with markov_order=, or drop markov_order=." |
| H24 | `hazard_pooling="pooled"` beside a modified treatment policy regimen, with `survival_model="hazard"` | `fit` | `CapabilityError`, `api_redirection` | "hazard_pooling='pooled' cannot take the modified treatment policy {label!r}. The pooled hazard fit predicts every regimen at its plan's treatment values and builds no design at a shifted dose. Set hazard_pooling='node', which predicts each shifted dose from its own design." |
| H25 | `truncation_curve()`, or any other hazard replay, on a fit with a modified treatment policy regimen | replay | `CapabilityError`, `api_redirection` | "the truncation replay re-targets the retained initial hazards of one shared walk, and regimen {label!r} was targeted by its own weighted walk, whose slot hazards and loss weights the replay does not rebuild. Refit with each g_bounds= value, or replay a fit without a modified treatment policy." |
| H26 | a declared treatment mechanism (`treatment_probabilities=`) at a node after the first, or declared retention probabilities (`censoring_probabilities=`) at any node, on a design with a treatment at several nodes and no covariate after baseline, with `survival_model="hazard"`. A tilt of the declared mechanism after the first node meets it too. With a covariate after baseline the fit reads every declared factor at the observed history, so H26 does not apply | `fit` | `CapabilityError`, `api_redirection` | "{keyword} declares the {treatment or retention} probabilities of {column!r} at node {k}, one value per row at the observed treatment history. survival_model='hazard' on a design with a treatment at several nodes weights the hazards of every treatment path a regimen follows by the mechanism along that path's own treatment history, which a declared value does not give. Only the treatment probabilities of the first node, which follow no earlier treatment, can be declared on this fit. Leave this factor to be estimated by its learner, or use survival_model='iterated_mean', which reads declared factors at the observed history. To declare the treatment probabilities of the first node alone, pass the mapping form treatment_probabilities={'A1': {level: column or array, ...}}; an array over every node is refused even when its later columns are missing." A tilt of an estimated mechanism meets the targeted fit's tilt refusal |
| H27 | on a design with a treatment at several nodes and a covariate after baseline, with `survival_model="hazard"`, a regimen with a modified treatment policy at any node, or with an odds tilt at any node when every tilt node of that regimen has a declared treatment factor. A regimen with a tilt of an estimated mechanism is not checked here and meets the targeted fit's tilt refusal | `fit` | `CapabilityError`, `api_redirection` | "regimen {label!r} holds {kind} at node {k}. survival_model='hazard' on a design with a treatment at several nodes and covariates measured after baseline is not built for this regimen yet. It fits static arms, known rules and known policies at categorical nodes. Use survival_model='iterated_mean', which fits this regimen." `{kind}` is "a modified treatment policy" or "an odds tilt of the declared treatment mechanism". `tests/unit/test_hazard_time_varying_multinode.py` pins it |
| H28 | `targeting="iterative"` with `survival_model="hazard"` on a design with a covariate after baseline | `fit` | `MethodConfigurationError`, `api_redirection` | "survival_model='hazard' with covariates measured after baseline ({names}) needs targeting='one_step'. The fit targets each node's hazards and the regression of its future once, after the later nodes are final, over every horizon and cause together. The per-horizon algorithm restarts from the initial fits at each horizon, and each restart would refit every regression of the future, whose outcome is built from the targeted later hazards. Set targeting='one_step', or use survival_model='iterated_mean'." |
| H29 | `msm=` with `survival_model="hazard"` on a design with a covariate after baseline | `fit` | `CapabilityError`, `api_redirection` | "msm= with survival_model='hazard' on a design with covariates measured after baseline is not built. Each regimen is targeted by its own backward pass, and a coefficient score sums cells of every regimen, so it needs one joint walk per node over every regimen's panel, which this fit does not run. Fit msm= with survival_model='iterated_mean'." |
| H30 | a declared `stopping=` rule with `survival_model="hazard"` on a design with a covariate after baseline | `fit` | `MethodConfigurationError`, `api_redirection` | "stopping={rule!r} with survival_model='hazard' on a design with covariates measured after baseline is not built. The rule sets each target's threshold from the spread of its whole influence curve, which this fit has only after its backward pass, and each node walk stops on its own relative score. No split of the threshold over the node walks is implemented. Use stopping='relative' (the default)." |
| H31 | `truncation_curve()`, or any other hazard replay, on a fit with a covariate after baseline | replay | `CapabilityError`, `api_redirection` | "the replay re-targets retained initial hazards, and this fit's regressions of the future were fitted on outcomes built from targeted later hazards, which change with g_bounds, so a replay would refit learners. Refit with each g_bounds= value." |

The fit checks H3 first. With a covariate after baseline it then checks H28, H29 and H30, and on
any other design H6. On a design with a treatment at several nodes and a covariate after baseline
it then checks H22, and H27 per regimen and node, a modified treatment policy before an odds tilt
at each node. Without a covariate after baseline such a design meets H23, H22 and H26, and per
regimen H21 and H15, so a continuous or mixed later node meets H22 even though only a modified
treatment policy can be declared there.

H16 and H19 then follow, regimen by regimen. H17 is checked as a policy's paths are enumerated, before any
learner. H18 and H20 are checked when the separable regimens are read, before the companion check of
[separable effects](longitudinal-tmle.md#separable-effects) that refuses every other
regimen that is not a static arm. H24 follows the pooled-design check. One hazard-replay check raises
H31, or else H25, before any targeting, and the `truncation_curve` capability row reports the same
record, so the row and the call agree.

A covariate after baseline means a `time_varying=` block at a node after the first. A block at node
1 alone precedes the treatment, so the estimate equals the fit with that block declared baseline.
On a held design the hazard engine fits it, also with `hazard_pooling="pooled"`. On a design with
a treatment at several nodes it reaches the engine of
[a treatment at several nodes on the hazard path](longitudinal-tmle.md#a-treatment-at-several-nodes-on-the-hazard-path),
so H23 and H26 still apply there. Under `markov_order=` the window leaves that block out of the
later nodes' designs, as it does on the iterated-mean path, and keeps the held treatment at every
node (`LongitudinalData.window_arm_start`). `tests/unit/test_hazard_time_varying.py` checks that a
window fit on law (H) is exact with saturated outcome learners and a wrong treatment model, and
that a window whose first arm skips the held treatment misses.

The node designs of a window then differ in width, so `hazard_pooling="pooled"` refuses a node-1
block under `markov_order=`, on either survival model, and names `hazard_pooling="node"`.
`SurvivalCTMLE`, `SurvivalDRTMLE` and a `Separable` regimen still refuse any block, one at node 1
included, because each source fits baseline covariates only. Declare such a block in `baseline=`
instead: it precedes the treatment, so the estimand is the same.

X70 delivered the designs that H1, H2, H7 and H11 refused, and those ids have left the table. Part
(c) fits a modified treatment policy at the baseline decision on a categorical, continuous or mixed
treatment
([a modified treatment policy on the hazard path](longitudinal-tmle.md#a-modified-treatment-policy-on-the-hazard-path)).
Part (a) fits a categorical treatment at several nodes with baseline covariates only, under static
plans, known rules and known policies
([a treatment at several nodes on the hazard path](longitudinal-tmle.md#a-treatment-at-several-nodes-on-the-hazard-path)).
Parts (b1) and (b2) fit covariates after baseline, on a held design and beside a categorical
treatment at several nodes
([covariates after baseline on the hazard path](longitudinal-tmle.md#covariates-after-baseline-on-the-hazard-path)).
`tests/unit/test_hazard_multinode.py`, `tests/unit/test_hazard_mtp.py` and the
`tests/unit/test_hazard_time_varying*.py` modules fit these designs on exact laws.

The fit with covariates after baseline follows Rytgaard, Gerds and van der Laan (2022): a
fluctuation of the hazards and of a regression that integrates each later covariate out, with no
model of the covariate. Beside a treatment at several nodes it evaluates every node at the
observed history, so it builds none of the treatment paths that H17, H23 and H26 concern. H27 is a
scope limit, not a theoretical one: no source refuses a modified treatment policy or a tilt of a
declared mechanism there, and this fit does not build either. Each message names the supported
route. The roadmap carries no row for H4 or for the `api_redirection` refusals.

### The longitudinal memory guard

`LTMLE`, `SDR` and `IPSI` predict the peak memory of the whole call before any learner, as
[Memory](longitudinal-tmle.md#memory) states, and refuse a call whose prediction exceeds the
budget. `tests/unit/test_longitudinal_memory_guard.py` pins the refusal one byte below the
prediction, with learners that raise if they are fitted, and the admitted fit at the prediction.

| trigger | when | type and code | message |
| --- | --- | --- | --- |
| the predicted peak exceeds `max_memory_bytes=`, or the memory available when it is `None` | `fit`, `planned_fits` | `LongitudinalMemoryError` (a `MethodConfigurationError`), `invalid_declaration` | "{Class}'s fit ({n} units, {T} nodes, {R} regimens, {H} horizons, {F} folds, ...) is predicted to need about {X} ({x} bytes) at its peak, counting the whole call including {the prepared panel \| the prepared panel and the simultaneous band \| the prepared panel and the parallel workers \| the prepared panel, the simultaneous band and the parallel workers}; the budget is {Y} ({y} bytes), {which max_memory_bytes sets \| the memory available now}. The prediction counts the arrays the estimator holds, calibrated with logistic and linear learners and a GLM outcome, plus an allowance for the default learner library or a GLM as treatment learner on the binned density route; other learners' own memory is not counted. {At one worker it can exceed the true peak by up to {3.5 \| 3.75} times, more on fits under about 20 MiB with the simultaneous band on, and more with n_jobs > 1 or a liblinear treatment learner. \| For a learned regimen at {K} nodes the prediction counts each of its {2^K} branch plans as a full recursion, an upper bound that over-predicts by more as the node count grows; no factor is stated.} No learner was fitted." A learned regimen takes the second form, and its alternative drops "or fit fewer regimens or horizons per call", since it is fitted alone at one horizon. The count list adds causes, density bins, repeats, bootstrap replicates and `n_jobs` when they are not 1 or 0. A fit outside the calibrated range adds "This fit lies outside the calibrated range of the memory model ({counts}), so the prediction is an extrapolation." The bound reads 3.75 when the default learner library is the binned density's treatment learner, and a default-library binned fit outside the box its allowance was measured on names those counts "with the default learner library" in that clause. A `GLM` binned fit outside its own box names them "with a GLM density learner", and a `GLM` the calibration did not measure (one with interactions, a `Pipeline` ending in one, or a `SuperLearner` whose library holds one) is named "as the density learner" there. The alternative is "Pass max_memory_bytes= a value above {x} (an argument of {Class}, and a keyword of estimate() or a field of Runtime on a study); or fit fewer regimens or horizons per call", with `n_jobs=1` when workers are counted, fewer `density_bins=` when bins are, and `ratio="classifier"` (no binned density) on the binned density route. |

### The sequential baselines' memory guard

`SequentialGComputation`, `SequentialIPW` and `ParametricGFormula` predict the peak memory of the
whole fit before any learner, as [Memory](sequential-baselines.md#memory) states.
`tests/unit/test_baseline_memory_guard.py` pins the refusal one byte below the prediction, before
any learner, and the admitted fit at the prediction.

| trigger | when | type and code | message |
| --- | --- | --- | --- |
| the predicted peak exceeds `max_memory_bytes=`, or the memory available when it is `None` | `fit`, `planned_fits` | `LongitudinalMemoryError`, `invalid_declaration` | "{Class}'s fit ({n} units, {T} nodes, {w} history columns, {R} regimens, ...) is predicted to need about {X} ({x} bytes) at its peak, most of it in {the model fits \| the simulated histories \| the regimens' regressions, curves and node records \| the simultaneous band's multiplier draws \| a bootstrap replicate \| the n_jobs bootstrap workers}; the budget is {Y} ({y} bytes), {which max_memory_bytes sets \| the memory available now}. The prediction counts the arrays the estimator holds, calibrated mostly with GLM learners; a learner's own working memory beyond its design and predictions is not counted, nor are the learners keep_learners=True keeps. Over the calibration fits of at least 64 MiB it exceeded the measured peak by up to 2 times.{ ...extrapolation.} No learner was fitted." The alternative names a larger `max_memory_bytes=`, `n_jobs=1` when workers are counted, `simultaneous=False` when the band is the largest phase, a smaller `n_derivative_draws=` when the simulation is, and fewer covariate columns, regimens or horizons |

### The blip projection and structural nested mean memory guards

`BlipProjection` and `StructuralNestedMean` predict the peak memory of the whole fit before any
learner and refuse a fit whose prediction exceeds the budget, as
[the blip projection's Memory](blip-projections.md#memory) and
[the structural nested mean's Memory](structural-dynamic-effects.md#memory) state. Each takes
`max_memory_bytes=` as an argument of its constructor; neither has a method object, so no study
passes a budget to them. `BlipProjection`'s check reads each declared node's counts from the
inner `LTMLE`'s own preview and composes one prediction for the whole fit; the inner fits do not
check again. `tests/unit/test_blip_memory_guard.py` and
`tests/unit/test_structural_memory_guard.py` pin each refusal before any learner, with
learners that raise if they are fitted, and the preview's figure equal to the fit's.

| trigger | when | type and code | message |
| --- | --- | --- | --- |
| `BlipProjection`: the predicted peak exceeds `max_memory_bytes=`, or the memory available when it is `None` | `fit`, after the folds and before the first learner | `LongitudinalMemoryError`, `invalid_declaration` | "BlipProjection's fit ({n} units, {k} declared nodes, {w} history columns, {f} features a node, {F} folds{, censoring before a node}{, n_jobs {j}}) is predicted to need about {X} ({x} bytes) at its peak, in {the pre-node retention fits \| stage A of node {t} \| the pre-node stage of node {t} \| the estimates and the simultaneous band}; the budget is {Y} ({y} bytes), {which max_memory_bytes sets \| the memory available now}. The prediction counts the arrays the estimator holds, calibrated with GLM learners; a learner's own working memory beyond its design and predictions is not counted. It can exceed the measured peak by up to 2 times.{ This fit lies outside the calibrated range of the model ({counts}), so the prediction is an extrapolation.} No learner was fitted." The alternative names a larger `max_memory_bytes=`, fewer features or declared nodes, and `n_jobs=1` when workers are counted. |
| `StructuralNestedMean`: the same | `fit`, before the first learner | `LongitudinalMemoryError`, `invalid_declaration` | "StructuralNestedMean's fit ({n} units, {T} nodes, {w} history columns, {b} blip coefficients, {F} folds{, {r} repeats}{, {g} regimens}{, n_jobs {j}}) is predicted to need about {X} ({x} bytes) at its peak, most of it in {one cross-fitting draw's nuisances and residuals \| the simultaneous band's multiplier draws \| the n_jobs fold workers}; the budget is {Y} ({y} bytes), {which max_memory_bytes sets \| the memory available now}. The prediction counts the arrays the estimator holds, calibrated with GLM learners; a learner's own working memory beyond its design and predictions is not counted, nor are the fold learners keep_learners=True keeps. It can exceed the measured peak by up to 2.25 times.{ ...extrapolation.} No learner was fitted." The alternative names a larger `max_memory_bytes=`; `n_jobs=1` when workers are counted; `simultaneous=False` when the band is the larger phase, and fewer history columns or blip features otherwise; and fewer `repeats=` when there are several. |

### The point-treatment memory guard

A point-treatment `TMLE` fit predicts the peak of the arrays it holds before any learner, as
[Memory](point-treatment-tmle.md#memory) states, and refuses a fit whose prediction exceeds the
budget. Only the outer `fit` checks; a refit, a replicate and `planned_fits` do not refuse.
`tests/unit/test_point_memory_guard.py` pins the refusal one byte below the prediction, with a
learner that counts its fits, and the admitted fit at the prediction.

| trigger | when | type and code | message |
| --- | --- | --- | --- |
| the predicted peak exceeds `max_memory_bytes=`, or the memory available when it is `None` | `fit`, after the fold draw | `PointMemoryError` (a `MethodConfigurationError`), `invalid_declaration` | "the point-treatment fit ({n} rows, {w} design columns, {F} folds, ...) is predicted to need about {X} ({x} bytes) above the prepared data at its peak; its largest phase is {the nuisance fits \| the simultaneous band \| the bootstrap replicates \| the refits}, with ...; the budget is {Y} ({y} bytes), {which max_memory_bytes sets \| the memory available now}. The prediction counts the arrays the fit holds; a learner's own working memory, the default learner library's included, is not counted, so a fit that passes can still run out of memory. {For a continuous-dose MSM: The conditional density's hazard table is not counted; the density checks it against the memory available when it fits.} The prediction can exceed the arrays' true peak by up to 2 times{ (the MSM quadrature term, unmargined, by up to one 64 MiB row tile)}, and the available memory is read once, before the first learner. No learner was fitted." The alternative names a larger `max_memory_bytes=`, and `n_jobs=1` or the threading backend when workers are counted, fewer bootstrap replicates, and the MSM's settings when a continuous-dose MSM is summed in. |

### Engine settings on a method object

`Inference(bootstrap_interval=, variance=, cluster_variance=, calibrate_propensity=)`,
`Runtime(max_memory_bytes=)`, `ModelSpec(hazard_library=, censoring_library=)` and
`Targeting(norm=)`, and their shortcuts of the same name on `estimate()`, pass to the estimator the
study builds. A method declaration either changes that estimator's request or raises a `CleverlyError` before any learner fits
([architecture invariants](../architecture-invariants.md)). The estimator's own refusals of these
settings stand, such as the in-sample point-TMLE cluster jackknife and the policy-weighted refusals of
[the interval under heavy cumulative density ratios](longitudinal-tmle.md#the-interval-under-heavy-cumulative-density-ratios).
`tests/unit/test_method_engine_options.py` asserts each row.

| refused | where | type and code | why |
| --- | --- | --- | --- |
| `variance=` on a point-treatment fit | translation | `MethodConfigurationError`, `api_redirection` | a point fit reports the influence-curve variance and takes no variance choice |
| `bootstrap_interval="bca"` on a point-treatment fit | translation | `MethodConfigurationError`, `api_redirection` | the point bootstrap reports the percentile interval only |
| `max_memory_bytes=` on a point fit other than `DoseResponseTMLE` or a `TMLE` of a single binary or categorical treatment or of a continuous-dose MSM, on either route | translation, or engine construction and fit | `MethodConfigurationError`, `invalid_declaration` | only `LTMLE`, `SDR`, `IPSI`, `SurvivalDRTMLE`, `SurvivalCTMLE` (its own selection model, X169-F2), the sequential baselines and the parametric g-formula, `ContinuousSurvivalTMLE`, the adaptive TMLE (`AdaptiveTMLEMethod`), `BlipProjection`, `StructuralNestedMean`, the point-treatment `TMLE` and the Riesz-representer TMLE (`RieszTMLE`, [memory](riesz-tmle.md#memory)) predict a fit's peak memory against a budget. The point `TMLE` check ([memory](point-treatment-tmle.md#memory)) covers a binary or categorical treatment and a continuous-dose MSM with no policy, its quadrature arrays included; `CTMLE`, `DRTMLE`, `AdaptiveIPTW` and the EP learner refuse the budget, and so does a `TMLE` fit of a vector treatment, of any other continuous treatment (whose density table and density-ratio stacks the model does not count), with `learned_rule=` or on a two-phase or case-control sample, each by name. `DoseResponseTMLE` budgets the memory of its density fit and its quadrature nodes ([DoseResponseTMLE refusals](#doseresponsetmle-refusals)), and a study passes `Runtime(max_memory_bytes=)` to it for a dose-response curve. A point fit on the binned density route, `DoseResponseTMLE` among them, also counts the density's pooled hazard design against the memory available and refuses a design that does not fit, a check that takes no budget and says so ([the memory of the density route](longitudinal-tmle.md#modified-treatment-policies-at-a-node)). `targeting_curve(max_memory_bytes=)` is a separate budget |
| `calibrate_propensity=False` on a longitudinal fit | translation | `MethodConfigurationError` | only a point-treatment `TMLE` calibrates the propensity its variance reads |
| `calibrate_propensity=False` on `RieszTMLEMethod` | construction | `MethodConfigurationError` | the Riesz engine fits no treatment mechanism, so the setting would be ignored |
| `hazard_library=`, `censoring_library=` or `norm=` on a fit that is not `TimeToEvent(grid="continuous")` | translation | `MethodConfigurationError`, `invalid_declaration` | they configure the continuous-time one-step TMLE |
| `variance="switched"` on a binned longitudinal fit; `variance="policy_weighted"` on a continuous-time fit | translation | `MethodConfigurationError`, `invalid_declaration` | each value belongs to the other estimator |
| `variance="policy_weighted"` with cross-fitting on a study | translation | `MethodConfigurationError`, `api_redirection` | the variance needs fold-wise variance regressions, which no registered study measures. The alternative is `cross_fit=False` |
| `cluster_variance="jackknife"` on `SDRMethod` or `IPSIMethod` | construction | `MethodConfigurationError`, `inference_gap` | the engine's own jackknife refusal: the SDR pseudo-outcomes and the incremental intervention are not GLM fits |
| `variance="policy_weighted"` on `IPSI` or `IPSIMethod` | construction | `CapabilityError` or `MethodConfigurationError`, `inference_gap` | IPSI's influence function (Kennedy 2019, Theorem 2) has a term for the estimated treatment mechanism that the policy-weighted computation does not read |
| `variance="policy_weighted"`, `bootstrap_interval="bca"` or `cluster_variance="jackknife"` on the g-computation, IPW and parametric g-formula baselines | construction | `MethodConfigurationError` on the method, `CapabilityError` on the engine; `invalid_declaration`, `api_redirection` and `inference_gap` in that order | the baselines report their own variance and the percentile bootstrap interval only, under the experimental label. The alternative is `LTMLE` or `SDR` |
| a value outside a field's domain; `bootstrap_interval="bca"` with `n_bootstrap=0`; `cluster_variance="jackknife"` with `n_bootstrap` or `variance="policy_weighted"`; an empty hazard library | construction | `MethodConfigurationError`, `invalid_declaration` | the declaration names no fit |
| `restricted_horizons=` in `with_overrides` or `estimate()` | method configuration | `MethodConfigurationError`, `api_redirection` | restricted means are targets of the estimand, not a method setting. The alternative declares them on the estimand, `RegimeMean(regimens, horizons=..., restricted_horizons=(tau,))` or `RegimeContrast(..., restricted_horizons=(tau,))`, then reads `result.rmst(arm, tau)` or `result.rmtl(arm, tau, cause)` |
| `tilt=` in `with_overrides` or `estimate()` | method configuration | `MethodConfigurationError`, `invalid_declaration` | `tilt="factual"` is a mutation control that loses double robustness |
| `joint_learner=` in `with_overrides` or `estimate()` | method configuration | `MethodConfigurationError`, `api_redirection` | no method object carries the [Deep LTMLE joint learner](longitudinal-tmle.md#the-deep-ltmle-joint-learner), whose fits read experimental unless `joint_initial="stack"` matches row `G68`. The alternative fits the estimator, `LTMLE(regimens, joint_learner=TDTransformer())` |
| `joint_initial=` in `with_overrides` or `estimate()` | method configuration | `MethodConfigurationError`, `api_redirection` | it chooses how a `joint_learner=` fit forms its initial fit, and no method object carries `joint_learner=`. The alternative fits the estimator, `LTMLE(regimens, joint_learner=TDTransformer(), joint_initial="stack")` |

### Kept fold learners

`keep_learners=True` ([fitted learners on the result](nuisance-learners.md#fitted-learners-on-the-result))
is refused where a fit cannot yet keep every learner, before any learner fits. A fit never keeps
some of its learners. `tests/unit/test_keep_learners.py` asserts each row.

| refused | where | type and code | why |
| --- | --- | --- | --- |
| `CTMLE(keep_learners=True)`, and `Runtime(keep_learners=True)` on `CollaborativeTMLEMethod` | construction | `MethodConfigurationError`, `implementation_gap` | the collaborative search fits a treatment mechanism per candidate covariate set on selection splits of its own, which the kept keys and fold labels cannot name |
| `Runtime(keep_learners=True)` on a `TimeToEvent(grid="continuous")` fit | translation | `MethodConfigurationError`, `implementation_gap` | the continuous-time survival engine fits its nuisances outside the shared fold loops |
| `Runtime(keep_learners=True)` on a mediation fit (`MediatedTreatment`) | translation | `MethodConfigurationError`, `implementation_gap` | "keep_learners is not yet available for MediationTMLE; it ships in a later release" |
| `rank_exposures` with an estimator that sets `keep_learners=True` | before the first fit | `MethodConfigurationError`, `implementation_gap` | a ranking keeps no fold learners yet |
| a fitted learner that cannot be pickled, fitted in a worker process | the fold's worker | `MethodConfigurationError`, `invalid_declaration` | the learner travels back to the parent by pickle. It keeps at `n_jobs=1` or under the threading backend |

### Restricted means on the study route

`RegimeMean(..., restricted_horizons=(tau,))` and `RegimeContrast(..., restricted_horizons=(tau,))`
declare restricted means on a time-to-event design
([longitudinal TMLE](longitudinal-tmle.md#restricted-means-declared-on-the-estimand)).
`tests/unit/test_causal_study.py` asserts the `ipsi` row, and
`tests/unit/test_restricted_mean_estimand.py` the others.

| refused | where | type and code | why |
| --- | --- | --- | --- |
| the field on a point-treatment design | `identify` | `CapabilityError`, `invalid_declaration` | the design has one outcome and no follow-up time; the message names `TimeToEvent` |
| the field on an end-of-study or repeated outcome | `identify`, and engine `fit` | `CapabilityError`, `different_estimand` | a restricted mean sums a risk curve, which these designs do not report |
| a binned $\tau$ that is not a grid time, or not an integer from 2 to $K + 1$ on a unit grid | `identify`, and engine `fit` | `DataError` | the restricted mean up to the first time is the constant first grid time |
| an exact-time $\tau$ that is not positive and finite, or times not strictly increasing | estimand construction | `DataError` | the engine's own checks of `restricted_horizons=` |
| `method="drtmle"`, and `SurvivalDRTMLE(restricted_horizons=...)` | `available_methods`, engine construction | `CapabilityError`, `inference_gap`, roadmap X62 | the drift correction regresses residuals on scalar indices of the initial fits (Díaz 2019, Section 5), a pattern whose remainder has not been audited for any new target. `rmst()` and `rmtl()` on its result raise the same reason |
| `method="gcomp"`, `"ipw"` or `"parametric_gformula"` | `available_methods` | `CapabilityError`, `api_redirection` | the baselines are comparators for the targeted fits and take no restricted means. The alternative is `method='tmle'` or `method='sdr'` |
| `method="ipsi"` | `available_methods` | `CapabilityError`, `api_redirection` | the engine stores no restricted means. `result.rmst()` on its `RegimeMean` fit sums the risks, when `horizons=` is omitted or names every grid time below $\tau$. For regimens without an odds tilt, the alternative is also `method='tmle'` or `method='sdr'` |
| engine `restricted_horizons=` with `horizons=` that omit a grid time below $\tau$ | engine `fit`, before any learner | `MethodConfigurationError`, `invalid_declaration` | the restricted mean sums the risk at every grid time below $\tau$ |
| `rmst()` or `rmtl()` on a `RegimeContrast` result, other than a declared difference against the reference | the call | `CapabilityError`, `api_redirection` | the result reports contrasts against the reference only, so it holds no risk curve of one regimen |
| `rmst()` or `rmtl()` at an undeclared $\tau$ whose lower risks the binned fit lacks | the call | `ValueError` | the message adds the estimand field to the refit advice |
| `rmst()` or `rmtl()` at an undeclared $\tau$ on an exact-time result | the call | `CapabilityError` | the risks do not solve the score of the integral; the alternative names the engine keyword and the estimand field |
| `restricted_horizons=` on the method object or `estimate()` | method configuration | `MethodConfigurationError`, `api_redirection` | see [Engine settings on a method object](#engine-settings-on-a-method-object) |

The other methods (`ipsi`, `adaptive_iptw`, `riesz_tmle`, `ep`, `atmle`) refuse `RegimeMean` and
`RegimeContrast` on these designs whatever the field holds, and the exact-time route runs
`tmle` only.

### Collaborative TMLE of a risk curve

[Time-to-event outcomes](collaborative-tmle.md#time-to-event-outcomes) states the estimator.
`tests/unit/test_survival_ctmle.py` pins each refusal with a learner that fails if any fit reaches
it. All but the last row raise before any learner.

| trigger | type and code | message, or what is missing |
| --- | --- | --- |
| two or more causes, `eliminate=`, or a `Separable` regimen | `CapabilityError`, `implementation_gap`, [X62](../roadmap.md#x62-other-dr-tmle-and-c-tmle-compositions) | the paper has one event type, and no source selects a third mechanism or a factor-wise one |
| a rule, a known stochastic policy, or more than two treatment levels | `implementation_gap`, X62 | the paper defines static arms of a binary treatment |
| a modified treatment policy or a tilt; a treatment at several nodes or a covariate after baseline | `implementation_gap`, [F5](../roadmap.md#f5-other-refused-c-tmle-and-dr-tmle-compositions) | each candidate mechanism would define a different parameter; no sequential collaborative score is derived |
| declared treatment or censoring probabilities | `api_redirection` | nothing is left to select: fit hazard `LTMLE` |
| `survival_model` other than `"hazard"` | `api_redirection` | the paper's TMLE fluctuates the hazard |
| `targeting="one_step"`, a strategy other than `"greedy"`, changed `stopping`, `step_bound` or `iterate`, `msm=`, `node_bounds=`, `ratio_trim=`, `isotonic=True` | `implementation_gap`, X62 | not in the paper; a walk or a projection would make the selection joint across horizons |
| `simultaneous=True`, a changed multiplier, `n_bootstrap`, `repeats` or a bootstrap setting | `inference_gap`, [F18](../roadmap.md#f18-selector-path-c-tmle-inference) | no interval claim after the selection |
| `id=` | `implementation_gap`, [X51](../roadmap.md#x51-c-tmle-point-estimates-for-further-targets) | no clustered result for the survival search, as for point `CTMLE` selectors |
| `treatment_learner=`, `censoring_learner=`, `competing_learner=` or `pseudo_learner=` | `api_redirection` | the candidates are the paper's main-term models; `outcome_learner=` fits the hazards |
| the settings of another strategy, `selection_inner_folds` other than 2, `selection_estimand=`, `loss="squared"`, `q_bounds=`, `density_bins=` or `ratio=` | `invalid_declaration` | no inner split; selection is per arm; the penalty is on the log-likelihood; the outcome is an event indicator |
| `selection_folds=` that is not an integer of at least 2, `penalty=` that is not `True` or `False`, or a `selection_split=` whose fold count differs from `selection_folds=` | `MethodConfigurationError`, `invalid_declaration` | the message names the value to pass |
| a node at which every eligible row is censored, at or before the last horizon | `invalid_declaration` | no one is at risk of the event there or later; set `horizons=` before it |
| `truncation_curve()` and `simulated_confounding` on a fitted result, when called | `implementation_gap`, X62 | each replay would rerun the selection, and no study measures that |

### Drift-corrected survival TMLE

[Time-to-event outcomes](dr-tmle/theorem.md#time-to-event-outcomes) states the estimator. Each row is
one refusal record of `src/cleverly/longitudinal/drift.py`, with the first sentence of its
condition; the error prints the full text. `tests/unit/test_scope_survival_drtmle.py` rebuilds the
table from the module. Four stops are not module records: a node at which every eligible row is
censored (the shared `all_censored_refusal`, `invalid_declaration`), `max_memory_bytes=` (the
shared `memory_budget_refusal`, also `invalid_declaration`), a `max_iter` that is not an integer of at least 1 (`ValueError`),
and a drift correction whose logistic submodel has no finite maximum (`LongitudinalError`).

| record | code | roadmap | what is refused | what to do |
| --- | --- | --- | --- | --- |
| `SEQUENTIAL_REFUSAL` | `implementation_gap` | F5 | SurvivalDRTMLE fits one baseline treatment held over every node with baseline covariates only. | Fit LTMLE, which supports a treatment at several nodes and later covariates. |
| `DECLARED_CENSORING_REFUSAL` | `implementation_gap` | X62 | SurvivalDRTMLE with an estimated treatment model cannot read declared censoring probabilities. | Declare the treatment probabilities too (treatment_probabilities=), or let the censoring model be estimated. |
| `CAUSES_REFUSAL` | `implementation_gap` | X62 | SurvivalDRTMLE fits a time-to-event outcome with one event type, and this fit declares two or more causes. | Fit LTMLE(survival_model='hazard') for the hazard TMLE without the drift correction. |
| `ARMS_REFUSAL` | `implementation_gap` | X62 | SurvivalDRTMLE fits static arms of a binary baseline treatment. | Fit LTMLE(survival_model='hazard') for the hazard TMLE without the drift correction. |
| `POLICY_REFUSAL` | `implementation_gap` | F5 | SurvivalDRTMLE does not fit a modified treatment policy or an odds tilt. | Fit LTMLE(survival_model='hazard') for the hazard TMLE without the drift correction. |
| `DOSE_REFUSAL` | `implementation_gap` | X62 | SurvivalDRTMLE needs a categorical baseline treatment. | Fit LTMLE with a modified treatment policy for a dose. |
| `OUTCOME_REFUSAL` | `implementation_gap` | X62 | SurvivalDRTMLE fits a time-to-event outcome, and this fit declares an end-of-study or repeated outcome. | Fit LTMLE for an end-of-study or repeated outcome. |
| `ELIMINATE_REFUSAL` | `implementation_gap` | X62 | SurvivalDRTMLE does not take eliminate=. | Fit LTMLE(survival_model='hazard') for the hazard TMLE without the drift correction. |
| `SEPARABLE_REFUSAL` | `implementation_gap` | X62 | SurvivalDRTMLE does not fit a Separable regimen. | Fit the Separable regimen with LTMLE(survival_model='hazard', targeting='one_step'). |
| `SURVIVAL_MODEL_REFUSAL` | `api_redirection` |  | SurvivalDRTMLE fluctuates the event hazard, as Díaz (2019) does, so survival_model is 'hazard' and there is no pseudo-outcome learner. | Fit LTMLE(survival_model='iterated_mean') for the iterated-mean recursion. |
| `ONE_STEP_REFUSAL` | `implementation_gap` | X62 | SurvivalDRTMLE runs the per-horizon iteration of three logistic submodels of Díaz (2019). | Keep targeting='iterative', or fit LTMLE(targeting='one_step') for a monotone curve. |
| `Q_BOUNDS_REFUSAL` | `invalid_declaration` |  | SurvivalDRTMLE does not take q_bounds=. |  |
| `DOSE_SETTINGS_REFUSAL` | `invalid_declaration` |  | SurvivalDRTMLE does not take density_bins= or ratio='classifier'. |  |
| `COMPETING_LEARNER_REFUSAL` | `implementation_gap` | X62 | SurvivalDRTMLE does not take competing_learner=. | Fit LTMLE(survival_model='hazard') for the hazard TMLE without the drift correction. |
| `BAND_REFUSAL` | `inference_gap` | X62 | SurvivalDRTMLE builds no simultaneous band. | Leave simultaneous=False; each horizon keeps its own interval. |
| `ISOTONIC_REFUSAL` | `implementation_gap` | X62 | SurvivalDRTMLE does not take isotonic=True. | Fit LTMLE(survival_model='hazard') for the hazard TMLE without the drift correction. |
| `PROJECTION_REFUSAL` | `implementation_gap` | X62 | SurvivalDRTMLE does not take msm=, node_bounds= or ratio_trim=. | Fit LTMLE(survival_model='hazard') for the hazard TMLE without the drift correction. |
| `RULES_REFUSAL` | `invalid_declaration` |  | SurvivalDRTMLE stops by the rule of Díaz (2019), max \|epsilon\| below 1e-4 n^(-3/5), so stopping=, step_bound=, iterate=, step_size= and tol= keep their defaults. |  |
| `GUARD_REFUSAL` | `implementation_gap` | X62 | SurvivalDRTMLE fluctuates the treatment, censoring and event models together, or none of them (guard=()). | Pass guard=('Q', 'g') for the drift correction, or guard=() for hazard LTMLE. |
| `EMPTY_GUARD_VARIANCE_REFUSAL` | `api_redirection` |  | SurvivalDRTMLE with guard=() is hazard LTMLE, and this class takes no refitted variance. | Fit LTMLE(survival_model='hazard'), which takes cluster_variance='jackknife', or replicate_variance='refit' with n_folds=1. |
| `POINT_SETTINGS_REFUSAL` | `invalid_declaration` |  | SurvivalDRTMLE does not take the reduced-regression settings of point DRTMLE (reduction=, reduced_outcome_learner=, reduced_treatment_learner=, reduced_mechanism_residual_learner=, reduced_crossfit=, update_order=, evaluation=). |  |
| `RANDOMIZED_REFUSAL` | `api_redirection` |  | SurvivalDRTMLE reads a known treatment mechanism from the design, not from randomized=. | Declare treatment_probabilities= on the TimeToEvent design. |
| `WEIGHTS_REFUSAL` | `implementation_gap` | X62 | SurvivalDRTMLE does not take observation weights. | Fit LTMLE(survival_model='hazard') for the hazard TMLE without the drift correction. |
| `REPLICATES_REFUSAL` | `implementation_gap` | X62 | SurvivalDRTMLE does not take a replicate-weight design (replicates=). | Fit LTMLE on the same design; it takes replicates= on binned survival. |
| `BOOTSTRAP_REFUSAL` | `implementation_gap` | X62 | SurvivalDRTMLE draws no bootstrap and no repeated split. | Fit with repeats=1 and n_bootstrap=0; the interval is the influence-curve one. |
| `RMST_REFUSAL` | `inference_gap` | X62 | SurvivalDRTMLE reports no restricted mean. | Fit LTMLE(restricted_horizons=(tau,)) for the restricted means. |
| `TRUNCATION_REFUSAL` | `implementation_gap` | X62 | A SurvivalDRTMLE result has no truncation curve. | Fit SurvivalDRTMLE at each bound for a curve. |
| `REPLAY_REFUSAL` | `implementation_gap` | X62 | This replay reruns the reductions and the drift loop of a SurvivalDRTMLE result, and no study measures it. | No call in this package answers this request. |

### The Deep LTMLE joint learner

[The Deep LTMLE joint learner](longitudinal-tmle.md#the-deep-ltmle-joint-learner) states the
construction. The source covers one cause, discrete time and a binary treatment (Shirakawa et al.
2024, Section 6), and its heads fit neither a hazard, a projection, a bound nor a tilt. Every row
below raises before any learner, except the probe, which runs after each fold's training. A
`joint_learner` attribute set after construction meets the same checks at `fit()`.
`tests/unit/test_joint_seam.py` and `tests/unit/test_torch_joint_learner.py` pin them.

| trigger | type and code | message, or what is missing |
| --- | --- | --- |
| `joint_learner=` that is not a `TDTransformer` itself, a subclass included | `TypeError` | the joint path needs the package's own module contract and its causality probe |
| `outcome_learner=` or `pseudo_learner=` beside `joint_learner=` | `MethodConfigurationError`, `invalid_declaration` | the joint learner fits every node's sequential mean |
| `survival_model="hazard"`, `hazard_pooling="pooled"`, `msm=`, `node_bounds=` or `ratio_trim=` | `CapabilityError`, `api_redirection` | each changes what the initial fit or the weights are, which the joint learner does not fit; use `outcome_learner=` |
| `joint_learner=` on `SDR`, `IPSI`, `SequentialGComputation`, `SequentialIPW` or `ParametricGFormula` | `CapabilityError`, `api_redirection` | the joint learner replaces the untargeted iterated-mean recursion of `LTMLE` and nothing else; these fit their own regressions or models. Use `LTMLE(joint_learner=...)` |
| `joint_learner=` on a subclass of `LTMLE`, such as `SurvivalCTMLE` or your own | `CapabilityError`, `api_redirection` | `LTMLE` itself, not a subclass, takes it: the joint path and its support row are stated for `LTMLE`'s own fit, which a subclass may change |
| a `module=` factory whose module at the rebuild does not take the trained weights | `RuntimeError` | the factory must build the same architecture on every call with the same `spec` and `generator` |
| `cluster_variance="jackknife"` on a joint fit | `CapabilityError`, `inference_gap` | the cluster jackknife covers GLM-like refits only, not the network ([F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals)). Use the default `cluster_variance="influence_curve"` |
| two or more causes, an eliminated competing event, or a `Separable` regimen | `api_redirection` | the source is defined for one cause |
| a repeated outcome | `api_redirection` | the token layout carries a survival or end-of-follow-up outcome, not an outcome in the history of later nodes |
| a Markov order, or a learned regimen | `api_redirection` | each changes the regressions the shipped recursion fits, which the joint learner does not |
| a treatment node that is not binary | `api_redirection` | the treatment heads are binary |
| declared probabilities read in the weighted sample | `api_redirection` | the fit would estimate a tilt of each with that node's learner; declare them for the target population or use `outcome_learner=` |
| a known stochastic policy, a modified treatment policy, a tilt, or a tuned cap | `api_redirection` | every unit follows a stochastic policy, so the training target needs one counterfactual pass per node, which is not built. Static arms and deterministic rules are supported |
| a live `torch.nn.Module`, optimizer or scheduler in `module=`, `optimizer=` or `lr_scheduler=`, or a hook that is not callable | `TypeError` | each fold needs a new object built from that fold's seed and rows; pass a factory |
| a `module=` factory that returns one module twice | `ValueError` | a cached module would carry one fold's training into the next |
| `train_fn=` beside `param_groups=`, `optimizer=`, `lr_scheduler=`, `train_step=`, `keep_optimizer_state=True` or `lr_scheduler_interval="step"`; `optimizer=` beside a non-default `lr=` or `weight_decay=`; a `predict_batch_size` that is not a positive integer | `ValueError` | the other setting would be ignored |
| a `train_fn` that returns anything but a `TrainingRecord` or `None`, or a module that returns anything but `JointHeads` of the declared shapes | `TypeError` or `ValueError` | the learner reads the heads at fixed positions |
| a trained module whose output at a read position moves when a later token or its mask changes, whose output for a unit depends on the other units of its batch, or that is not finite | `ValueError` | the causality probe: a head that reads its own target, or another held-out unit, breaks the construction |

### Eliminated competing events

[Eliminated competing events](longitudinal-tmle.md#eliminated-competing-events) states the
estimand. Each refusal below raises before any learner, and
`tests/unit/test_eliminated_competing_law.py` pins each one.

| trigger | type and code | message, or what is missing |
| --- | --- | --- |
| `eliminate=` on a longitudinal estimator constructor | `CapabilityError`, `api_redirection` | "the competing causes to prevent are declared with the data, not on the estimator, because they change which events count and what the censoring factor is." The alternative names `fit(eliminate=...)`, `LongitudinalData.from_frame` and the three designs |
| `eliminate=` on data with no competing causes | `DataError` | "eliminate= prevents competing causes, and this fit declares none." |
| an unknown cause, a cause named twice, or every cause | `DataError` | the unknown names and the declared causes; or "names every cause, which leaves no event to estimate the risk of" |
| eliminating a second time, or a design given a container that already eliminates | `DataError` | "already eliminates ...": every cause to prevent goes in one `eliminate=` on the original data, or on the design |
| `with_events()` and `to_long_panel()` on eliminated data | `DataError` | both read observed events, and the prevented events are recoded as censoring. Use the data built without `eliminate=` |
| the E-value | `implementation_gap`, [F16](../roadmap.md#f16-longitudinal-sensitivity-bound-estimation) | the identification also needs no unmeasured common cause of the prevented events and the outcome, which the E-value does not bound |
| `simulated_confounding` | `implementation_gap`, [F13](../roadmap.md#f13-longitudinal-simulated-confounding-replay) | the replay has no step that generates a prevented event or the competing factor |
| `refute` with `dummy_outcome`, `simulated_outcome` or `plasmode` | `implementation_gap`, [X91](../roadmap.md#x91-survival-targets-across-the-estimators) | the generated processes declare no hazard for the prevented causes, so the truth is undefined. The stability tests run |
| `StructuralNestedMean.fit(eliminate=...)` | `api_redirection` | the survival refusal of structural nested means: fit `LTMLE` |

### Separable effects

[Separable effects](longitudinal-tmle.md#separable-effects) states the estimand.
`tests/unit/test_separable_effects_law.py` pins these refusals. All but the positivity
refusal raise before any learner.

| trigger | type and code | message, or what is missing |
| --- | --- | --- |
| a `Separable` on `SDR`, `IPSI`, the sequential estimators, or `LTMLE(survival_model="iterated_mean")` | `CapabilityError`, `api_redirection` | the separable target needs the cause-specific hazards at two levels, which only `LTMLE(survival_model="hazard")` fits |
| `targeting="iterative"` | `api_redirection` | the per-horizon algorithm restarts at each horizon and does not target the two factors apart; set `targeting="one_step"` |
| `stopping=` other than `"relative"`, `iterate="best"`, `n_bootstrap=`, `node_bounds=` | `implementation_gap`, [X91](../roadmap.md#x91-survival-targets-across-the-estimators) | the factor-wise targeting has no form of these yet |
| a learned regimen or a marginal structural model in the same fit | `implementation_gap` | fit the separable regimens in their own fit |
| `ratio_trim=` | `CapabilityError`, `invalid_declaration` (`SEPARABLE_RATIO_TRIM_REFUSAL`, pinned in `tests/unit/test_longitudinal_ratio_trim_hazard.py`) | the separable weight reads two treatment arms and a ratio of hazard factors, so it has no single matrix of per-node density ratios whose quantile would set the threshold, and no result gives the remainder of a trimmed separable fit; fit without `ratio_trim=` and bound the mechanism with `g_bounds=` |
| a rule, a stochastic policy, a shift or a tilt beside a `Separable` | `implementation_gap` | the factor-wise targeting reads every arm as one level of the baseline treatment |
| two `Separable`s with different `first=` | `implementation_gap` | the initial hazards are fitted once, in one order; fit the two orders apart |
| `eliminate=` | `different_estimand` | elimination removes the competing cause, so no component of the treatment acts on it |
| covariates measured after baseline | `inference_gap`, [X91](../roadmap.md#x91-survival-targets-across-the-estimators) (e) | Stensrud et al. (2021), Equation (19), identify this case, but no source gives its influence curve |
| a panel with one cause or more than two | `DataError` | Stensrud et al. (2022) state the separable effects for one competing event |
| `arms` keys that are not the panel's causes, a level the treatment does not take, or `first=` not one of the causes | `DataError` | the unknown names or levels |
| no static arm in `regimens=` | `DataError` | the static arm is the reference of the separable contrasts |
| a node where every unit at risk at the `Y`-component level had `D` | `invalid_declaration` | the hazard of `Y` among the `D`-free is not identified there, positivity (7); raised after the initial fit |

### Blip projections

[Blip projections](blip-projections.md) states the estimand. `BlipProjection` raises
`CapabilityError` with the reason shown. `tests/unit/test_blip_projection_refusals.py` pins
these refusals and shows that every one fires before any learner but two: the pinned cell and
the singular pre-node estimate of $M_t$, which are found after the node's fits start.

| request | reason | why |
| --- | --- | --- |
| `link="logit"` or `"log"` | `different_estimand` | the arm-mean contrast of a nonlinear link is a contrast of two projections, each on its own scale |
| `msm=` or `regimens=` | `api_redirection` | the estimator builds its own two-cell model at each node |
| a continuous or mixed node at or after the first declared node | `different_estimand` | a static dose on a continuous treatment is not pathwise differentiable (Díaz et al. 2023, Section 4) |
| a treatment held over the nodes | `api_redirection` | a held design has one decision; fit `LTMLE` with an MSM over the two arms |
| a feature that reads the node's treatment or later, or a later covariate | `invalid_declaration` | the parser's texts, shared with `StructuralNestedMean` |
| a feature that reads a mixed node before the declared one | `invalid_declaration` | a vector node with a continuous component has no single coding; a mixed node no feature reads is history |
| a malformed `nodes=` or `reference=` entry, a reference level the node does not hold, or a `reference=` key for a node before the first declared node | `invalid_declaration` | a node before the first declared one is history, held as observed, and has no reference |
| two levels of a node whose printed names coincide | `invalid_declaration` | each cell is named by its level's printed name |
| `weights=` without `weights_kind="known"`, `weights_kind=` without `weights=`, or a negative or non-finite weight | `invalid_declaration` | the projection weight must be a known function of the history |
| $M_t$ singular on the rows at $t$, or its pre-node estimate singular under censoring before $t$ | `invalid_declaration` | the shipped rank check, naming the node; the pre-node estimate is checked after its stage runs |
| `horizons=` on an end-of-study outcome | `invalid_declaration` | the outcome's only horizon is the end of the study; pass event columns or a `Repeated` outcome |
| a horizon before a declared node | `invalid_declaration` | the outcome at that horizon is measured before the treatment the blip would set |
| a `horizons=` entry that is not a time point of the panel, an empty list, or a repeated entry | `invalid_declaration` | each horizon names one time point of the outcome |
| a cell whose followers all hold one outcome value | `invalid_declaration` | the shipped pooled-fluctuation refusal, raised inside the node's pass and naming the node |

### Data-tuned caps

A `Shift` or `Scale` may take its cap from the data through a tuner, `DoseQuantile` or
`SupportBoundary`, and declare which parameter it estimates with `target=`
([data-tuned caps and fitted policies](longitudinal-tmle.md#data-tuned-caps-and-fitted-policies),
evidence in [`mtp-tuning`](method-evidence/mtp-tuning.md)). A `FittedPolicy` takes a fitting
step in place of a policy and has the fold-average target. Every refusal below raises
`CapabilityError`, except R75-3 and zero validation weight, which raise `DataError`. The first table applies to every tuned map and
fitted policy, at a point treatment or at a longitudinal node.

| declaration | code | roadmap | what to do |
| --- | --- | --- | --- |
| a tuned map with no `target=` (R-e1) | `invalid_declaration` | | declare `target="population"` or `target="fold_average"` |
| `target="population"` with a `SupportBoundary` whose learner has no finite-dimensional parameter (R-e2) | `inference_gap` | | declare `target="fold_average"`, or tune with `DoseQuantile` or `LinearQuantileRegression` |
| a tuner that reads the outcome (R-e3) | `implementation_gap` | [X11](../roadmap.md#x11-learned-policy-follow-ups) | tune on the treatment law only, or pass the choice as a `FittedPolicy` with `target="fold_average"`; a map chosen to optimize the outcome is a learned policy |
| `target="fold_average"` or a `FittedPolicy` with one fold (R-e4) | `invalid_declaration` | | use at least five folds, or a finite-dimensional tuner with `target="population"` |
| a validation fold whose weights sum to zero after scaling to the sample size for a fold-average target | `invalid_declaration` | | use fewer folds or check the range of the weights. Each fold contributes a weighted mean, which requires positive total weight. With baseline strata this applies to each fold's rows in each stratum, and merging strata can also help |
| two targets on the tuned maps of one policy, or a regimen that mixes a `FittedPolicy` node with a population-target tuned node | `invalid_declaration` | | declare one target per policy or regimen |
| a tuned cap at a node or component that is not a continuous dose | `invalid_declaration` | | tune a continuous dose, or a continuous component of a `JointPolicy` |
| `repeats` above 1 on the fold-average target (R75-4), or several splits given to a longitudinal `refit`, which count as repeats | `different_estimand` | | set `repeats=1` and pass one split; each split defines its own fold-average parameter. The population target takes `repeats`, and each split refits the tuner |
| `FittedPolicy(..., target="population")` (R75-1) | `inference_gap` | | declare `target="fold_average"`; a callable declares no pathwise derivative of its fitting rule |
| a `FittedPolicy` with no `target=` | `invalid_declaration` | | declare `target="fold_average"` |
| a `LinearQuantileRegression` boundary that passes through a declared atom on more at-risk rows than it has coefficients (R75-3): the sample signature of an index with an atom, where the quantile regression is not differentiable | `DataError`, not a `CapabilityError` | | tune with `DoseQuantile`, declare `target="fold_average"`, or add a continuous feature to the boundary |
| `ModifiedPolicy(..., policy_kind="estimated")` (R75-2) | `api_redirection` | | pass the fitting step as `FittedPolicy(name, fit=..., target="fold_average")`, so that each fold's policy is fitted on its training rows |
| a `FittedPolicy` whose `fit` returns a data-dependent policy: a tuned cap, `policy_kind="estimated"`, a `FittedPolicy`, or no shipped policy (R75-6) | `invalid_declaration` | | return a fixed known policy |
| a `FittedPolicy` beside `cv_evaluation=True`, `targeting_scheme="fold"`, the bootstrap, `msm=` or `survival_model="hazard"` (R75-5) | the code of the matching fold-average row | | as for a fold-average tuned map |

A tuned cap at a dose with declared atoms is fitted on each draw: the atom outside the support of
the image meets R-b3 there, as a declared cap does, and `result.diagnostics.tuning()` reports how
far the cap sits from each atom's jump and image (conditions A3 and A4), with a
`TuningEdgeWarning` below two standard errors.

A point-treatment fit refuses these compositions with a tuned cap or a fitted policy
(`refuse_tuned_compositions` in `src/cleverly/estimators/_tuned_policies.py`). Baseline strata
(each stratum fits its own tuner, and the marginal row is the mixture of the stratum-cap
parameters, labelled `stratum caps`), a missing outcome (the tuner reads every row, whose dose is
observed) and an intermediate (one tuning term at each level) compose. A missing treatment is
refused as at any fit, with a `DataError` that the treatment column has missing values. `tests/unit/test_scope_tuned_caps.py` checks that the
table names each one with its code and roadmap item. The other longitudinal compositions, such as
row H16 under [hazard and isotonic survival refusals](#hazard-and-isotonic-survival-refusals) and the
policy-weighted variance, are refused where their tables state.

| composition | code | roadmap | what to do |
| --- | --- | --- | --- |
| `cv_evaluation=True` | `api_redirection` | | use `cv_evaluation=False`; `target="fold_average"` already targets each fold's map on its held-out rows |
| `targeting_scheme='fold'` | `api_redirection` | | use the pooled scheme; `target="fold_average"` fits one fluctuation per fold |
| a treatment that is not one continuous dose | `invalid_declaration`; `api_redirection` at a vector treatment | | declare a numeric cap, or at a vector treatment tune a continuous component of a `JointPolicy` |
| the bootstrap on the fold-average target | `inference_gap` | | set `n_bootstrap=0`, or declare `target="population"` with a finite-dimensional tuner |
| repeated splits on the fold-average target | `different_estimand` | | set `repeats=1`; each split defines its own fold-average parameter |

### Known-score ATT and ATC

`TMLE(conditional_form="known_score")` reports the ATT and ATC with the declared treatment
mechanism as the weight ([known treatment mechanism](point-treatment-tmle.md#known-treatment-mechanism)).

| trigger | type and code | what to do |
| --- | --- | --- |
| the option on a fit that estimates the mechanism | `CapabilityError`, `inference_gap` | declare `treatment_probabilities=`, or keep `conditional_form="arm_mean"`, the default. The weighting term would carry the first-order error of the estimated mechanism, which the reported curve omits |
| the option on a fit that requests neither `att` nor `atc` | `MethodConfigurationError`, `invalid_declaration` | request `att` or `atc`, or drop the option |
| the option on `DRTMLE` or `CTMLE` | `MethodConfigurationError`, `api_redirection` | fit `TMLE(conditional_form="known_score")` on data that declares `treatment_probabilities=` |
| the omitted-variable bound, the marginal sensitivity bound or the MNAR tilt on a known-score `att` or `atc` | `CapabilityError`, `inference_gap` | refit with `conditional_form="arm_mean"`; each reader recomputes the ATT and ATC as the mean over the conditioning arm |

`KNOWN_SCORE_ESTIMATED_REFUSAL`, `KNOWN_SCORE_NO_TARGET_REFUSAL`, `known_score_engine_refusal`
and `known_score_reader_refusal` in `src/cleverly/data/known_mechanism.py` hold the texts.

### Riesz-representer TMLE

`method="riesz_tmle"` ([Riesz-representer TMLE](riesz-tmle.md)) refuses before any learner
everything outside its catalog. The default is a refusal: a catalog cell runs only when its adapter
is built, and any other cell raises `implementation_gap` naming
[R2](../roadmap.md#r2-evidence-gated-riesz-catalog-expansion). The records live in
`src/cleverly/riesz/_refusals.py`, and `tests/unit/test_riesz_refusals.py` pins each one.

A [direct representer](riesz-tmle.md#the-direct-representer) needs positive weight in the
training rows of every stage and outer fold. If none remains, `DataError` names the fold
and stored stage, both numbered from zero. Check the weights and, for a regimen, which
people were still at risk before that visit.

On a direct call to `RieszLTMLE`, the checks inherited from `LTMLE` run first. For example,
`LTMLE` refuses an odds tilt with an estimated treatment mechanism. With declared treatment
probabilities, the tilt reaches R-X1. Both representers also refuse `msm=` (R-G4), a learned
regimen (R-G7), a modified policy (R-G6) or a stochastic policy (R-G3) at any visit.

| trigger | code | what to do |
| --- | --- | --- |
| ATT or ATC (R-G1); a natural-course or attributable target (R-G2); a stochastic regime (R-G3); a marginal structural model (R-G4); a regime on a point treatment (R-G5); a policy outside the initial catalog (R-G6); a learned rule (R-G7); a treatment recorded on some rows (R-G8) | `implementation_gap`, R2 | fit `method='tmle'` |
| a controlled direct effect (R-X2); a survival, competing-risk, horizon or separable target (R-X4); the kernel-smoothed dose-response curve (R-X5) | `implementation_gap`, R2 | fit `method='tmle'` |
| an incremental or risk-ratio-tilt intervention (R-X1) | `api_redirection` | the target depends on the treatment mechanism and has no outcome-regression representer; fit `method='tmle'` or `method='ipsi'` |
| a stage map that is not a finite linear combination of regression evaluations (R-X6) | `invalid_declaration` | declare a linear stage map |
| a direct representer fitted in sample (R-D1) | `inference_gap`, R2 | keep cross-fitting on, or use `AnalyticRepresenter()` |
| `DirectRiesz(target="cumulative")` (R-D2) | `implementation_gap`, R2 | use `target="stage"`, the default |
| a direct representer beside a declared treatment, censoring or missingness learner (R-D3) | `invalid_declaration` | drop the mechanism learner, or use `AnalyticRepresenter()` |
| a default direct dictionary above 4,096 columns in one stage (R-D4) | `implementation_gap`, R2 | declare a smaller history, pass a smaller dictionary (kind `fixed` [withholds the interval](riesz-tmle.md#remainder-and-the-support-condition)), or use `AnalyticRepresenter()` |
| a declared direct dictionary above 4,096 columns in one stage (R-D4) | `implementation_gap`, R2 | pass a dictionary of at most 4,096 columns, or use `AnalyticRepresenter()` |
| a longitudinal fit without cross-fitting (R-L1) | `implementation_gap`, R2 | keep cross-fitting on |
| the full-refit bootstrap (R-O1), fold-evaluated or fold-targeted fits (R-O2), independent nuisance folds (R-O3) | `implementation_gap` or `inference_gap`, R2 | keep the default |
| `submodel="weighted"` on a policy that loads a row in several score equations (R-O4) | `invalid_declaration` | use `submodel="covariate"` |
| constructing `RieszTMLEMethod` with a `targeting` value that is not an instance of `RieszTargeting` | `invalid_declaration` | pass [`RieszTargeting`](../user-guide/settings.md#riesz-tmle) |
| a provided representer without `alpha_star` at every stage (R-P1); a provided representer at fit, which is not built | `invalid_declaration`; `implementation_gap`, R2 | use `AnalyticRepresenter()` or `DirectRiesz()` |

The assessment of a fit reads its own records. On a direct fit, which has no propensity, the
propensity tables and plots, the overlap plot, the plug-in second moment, the truncation curve,
the marginal sensitivity bounds and the missingness tilt refuse with `api_redirection` or
`invalid_declaration`, and the balance over time of a direct regimen fit refuses with
`implementation_gap`, R2. On an analytic fit the truncation curve, the marginal sensitivity bounds
and the missingness tilt refuse with `implementation_gap`, R2, and simulated confounding refuses so
on every Riesz fit. Each names `method='tmle'`. [Riesz TMLE fits](validation-methods.md#riesz-tmle-fits) states which operations
run.

### Refutation runs

The options that shape a refutation run refuse these declarations. The sampling, `split_plan=`
and `planned_refits()` rows refuse before any refit. Of the `checkpoint=` checks, the request key
and the root seed are read when the run opens; the per-test key and each draw's seed are read as
each test starts, after earlier tests have refit. Each owner section states the rule.

| request | code | where it is stated |
| --- | --- | --- |
| `sample_limit=` below 10 units on an unclustered fit; `sampling="units"` on a clustered fit; `sampling="clusters"` on a fit with no clusters | `invalid_declaration` | [refutation operations](validation-methods.md#refutation-operations), "Refuting a sample of the units" |
| a `checkpoint=` directory that holds draws of another request or a draw at another seed, two candidates that map to one subdirectory, or a configuration with no key that survives a new process (a lambda, a local function, an object whose description holds a memory address) | `invalid_declaration` | [refutation operations](validation-methods.md#refutation-operations), "Checkpoints and progress" |
| `planned_refits()` on an estimator that has no preview of its refit | `implementation_gap`, [X106](../roadmap.md#x106-scaling-and-efficiency-of-the-shipped-tmle-paths) | [refutation operations](validation-methods.md#refutation-operations), "Counting the refits before they run" |
| the resampling refutations on a fit that declared `split_plan=` | `invalid_declaration` | the [Not written yet](#not-written-yet) row on `split_plan=` |
| `tests=("reassignment",)` on a longitudinal fit, a continuous treatment, a missing outcome or treatment, an intermediate or clusters (not built: X130 part A4; a longitudinal fit is X130 Part C); on a case-control or two-phase fit, with the design's own generated-outcome text ([X7](../roadmap.md#x7-two-phase-and-outcome-dependent-sampling)); on a weighted fit, replicate weights included ([X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator)); on more than two arms, an outcome that is neither continuous nor binary, `effect="cate"` on a binary outcome, or a target other than an arm level, ATE, ATT, ATC, RR or OR | `implementation_gap`, [X130](../roadmap.md#x130-learner-assessment-tools) unless named | [refutation operations](validation-methods.md#refutation-operations), "The reassignment plasmode" |
| a `ReassignmentLaw` with an `effect` other than `"constant"`, `"cate"` or 0.0, both `propensity=` and `library=`, a library member named `"yours"` or without `predict_proba`, fewer than 2 folds, or more folds than the smaller arm has rows; a binary outcome whose reference arm mean is 0 or 1; a result that records no identification metadata (fit through `CausalStudy`); bands that are not `EquivalenceBands`; fewer than 10 draws | `invalid_declaration` | [refutation operations](validation-methods.md#refutation-operations), "The reassignment plasmode" |

### A different question

These are well-posed parameters, but the selected estimator does not target them. No setting turns
one into the other. The `code` column holds `different_estimand` for most rows. Another code marks a
row where the raise site names a different remedy.

| refused | code | the question it would answer instead |
| --- | --- | --- |
| `CTMLE` on data that declares its treatment mechanism | `api_redirection` | C-TMLE selects or fits a treatment mechanism, and the declaration leaves nothing to select or fit. The question does not change. Fit `TMLE` or `DRTMLE` on the declared data |
| a declared known treatment mechanism beside `treatment_delta=` | `invalid_declaration` | a missing treatment needs $P(A=a\mid\Delta_A=1,W)$, the mechanism among the recorded rows. It equals the design mechanism only when recording is independent of treatment given $W$, which the fit cannot check |
| `ratio_trim=` on a point-treatment fit | `api_redirection` | a trim of the per-node density ratios of a longitudinal fit, as `lmtp`'s `.trim` does. A point-treatment fit bounds its mechanism with `g_bounds=`. Declare the point treatment as a one-node `LongitudinalTreatment` to trim its ratio. `TMLEMethod.estimator_kwargs` raises `MethodConfigurationError` before any learner |
| `intermediate=` on `LTMLE` | `different_estimand` | a controlled direct effect fixes a mediator at one time point. Over a sequence, with mediators that are themselves time-varying, that is a different identification rather than a further column |
| two axis keywords, such as `interventions=` with `policies=` or `incremental=`; an estimand of another axis, such as `ey1` from a fit that declares `interventions=`; `msm=` with `interventions=` or `policies=`; an item of another intervention kind in a typed estimand, such as an `Incremental` in `RegimeContrast` | `implementation_gap` for two axis keywords, for `msm=` beside another axis, and for a typed set that holds two kinds. The message names [X57](../roadmap.md#x57-joint-intervention-axes-and-tilt-compositions). `api_redirection` for an estimand of another axis and for a typed set that holds only the other kind | each keyword declares what "counterfactual" means for the fit, or how the counterfactuals are summarised. One fluctuation solves one set of score equations, so a fit reporting parameters from two axes would put two of them under one heading. `CausalStudy.identify` refuses the typed request with `CapabilityError`, and it names the typed estimand for the item |
| the per-arm propensity table on a continuous fit | `different_estimand` | a per-arm table has no rows when there are no arms. `diagnostics.support()` is not itself refused. On a fit that declared `policies=` it dispatches to the question that does apply, which is whether the density *ratio* stays bounded |
| `res.sensitivity`, `res.diagnostics` and `res.validate()` on an `LTMLE` result | `implementation_gap` for the omitted-variable bound, the marginal bounds, the missingness tilt, and an E-value other than the `TimeToEvent` risk ratio. `api_redirection` for the score equations of `SDR` and `IPSI` | each is part of the shared result contract. Stagewise support, scores, nuisance loss, and the descriptive full-recursion truncation grid are supported. Two sensitivity operations run. `evalue(estimand=(numerator, denominator))` on a `TimeToEvent` fit reads the risk ratio of two static regimens at one horizon ([E-value](validation-methods.md#e-value)). `simulated_confounding` runs on a fit that passes the longitudinal stops of [the simulated common-cause surface](validation-methods.md#simulated-common-cause-stress-surface). On a `TimeToEvent` fit, an E-value of a dynamic regimen names F34, and a request with no `estimand` reads `deferred`. The other sensitivity rows report `unavailable` and name [F16](../roadmap.md#f16-longitudinal-sensitivity-bound-estimation). `res.save()` is supported, and [what a loaded result can redo](../user-guide/results-assessment.md#what-a-loaded-result-can-redo) states its contract |
| `ratio(..., view="survival")` on an end-of-study fit, on a repeated-outcome fit, or on a fit with two or more causes; `rmst`, `rmtl` and `incidence_total()` on an end-of-study, repeated-outcome or working-model fit; `curve(scale="risk")` or `curve(scale="survival")` on a repeated-outcome fit; `ratio` on a working-model fit | `different_estimand` | an end-of-study fit reports means and no survival curve. A repeated outcome can return to zero, so its mean at a horizon is not a cumulative risk. One minus one cause's incidence is not all-cause survival. A coefficient is not a regimen mean. [Functionals of a fitted result](longitudinal-tmle.md#functionals-of-a-fitted-result) gives each message |
| a plan that changes the treatment after baseline on a held design (`treatment="A"` or `TimeToEvent`) | `different_estimand` | a time-varying treatment plan. Declare one treatment column per node on the wide layout. The held design raises `CapabilityError` before any learner, and a plan that repeats one label is read as that label |
| `logistic_plugin` on a fit that is not a selector `CTMLE` fit, or on an `oat`, multi-arm, cross-fitted, weighted, missing-outcome or `intermediate=` fit | `different_estimand` | R `ctmle` defines the logistic-estimation term for a binary treatment whose propensity is fitted once on all rows. [Collaborative TMLE](collaborative-tmle.md) gives the term |
| `logistic_plugin` on a `lasso` or `learners` fit | `different_estimand` | the term is defined for one logistic model on a covariate set. A `lasso` fit fits an L1-penalized path. R `ctmleGlmnet` type 1 reports the plain $D^*$ variance, and the square of `plugin_std_error` equals it. `tests/unit/test_ctmle_sequence_witness.py` checks the equality at a relative `1e-6`. A `learners` fit fits declared candidates |
| `logistic_plugin` on a `derivative` fit | `different_estimand` | the fit adds derivative columns to the fluctuation. R `ctmleGlmnet(ctmletype=3)` reports the plain $D^*$ variance, which `std_error` gives up to $n/(n-1)$ |
| `strategy="derivative"` with `targeting="one_step"` or `target_weights=True` | `api_redirection` | C-TMLE0 is R's single logistic fit of the $2K$ clever covariates. The one-step path targets one parameter along another path. `target_weights=True` moves a row's covariate into one weight, and each treated row loads two columns. [C-TMLE0](collaborative-tmle.md#c-tmle0-the-derivative-covariate) |
| `strategy="derivative"` with baseline strata | `implementation_gap` | No source defines a stratified derivative update. Fit the ordinary TMLE for stratum estimates. [X62](../roadmap.md#x62-other-dr-tmle-and-c-tmle-compositions) part (e) tracks the gap |
| `strategy="derivative"` with a zero or collinear derivative column, or a $2K$ solve that does not converge | none | the partner equals the mechanism after `g_bounds` on every row of an arm, or differs from it by a constant factor, so that arm's derivative equation is empty or repeats $h_a$. The message names the arm and the remedy |
| `strategy="derivative"` with `screen_treatment=True` | `api_redirection` | the lasso pair, the declared learners and the arrays each fit the mechanism and its partner on every covariate. A screen would apply to neither. Fit `TMLE` with a screened mechanism |
| a `strategy="derivative"` pair that is not two entries, a `PropensityArrays` entry, or an array entry with `cross_fit=True`, `n_bootstrap` above 0, or a refit | `invalid_declaration` | the pair is `(mechanism, partner)`. An array holds one full-sample value for each analysis row, so an outer fold, a resample, or a changed covariate breaks it |
| a single propensity array in `treatment_candidates=` | `api_redirection` | an array fitted on every row would score a mechanism that saw the validation rows. Pass `PropensityArrays(full=..., cv=...)` with the split of `cv` as `selection_split=`. [Candidate sequences](collaborative-tmle.md#candidate-sequences) |
| `PropensityArrays` without `selection_split=`, with `cross_fit=True`, or under a refit | `invalid_declaration` | `cv` was fitted under one declared split on the analysis sample. A random split, an outer fold, or an added covariate breaks that match. The message names the way out |
| a `PropensityArrays` row that does not sum to 1 within `1e-9` | `invalid_declaration` | the row is not a distribution over the arms, so the clever covariate weights the arms wrongly. Pass `predict_proba` output in arm order, or divide each row by its sum |
| `lambdas=` with fewer than two penalties | `invalid_declaration` | one penalty gives one candidate, and the fit selects nothing. Pass two or more penalties, or `lambdas=None` for the default grid |
| `selection_split=` with `repeats` above 1, `n_bootstrap` above 0, a `selection_folds=` that differs from the split's fold count, or `strategy="oat"` | `invalid_declaration` | a declared split is fixed on the analysis rows. A repeat redraws it, and a resample changes the rows. `selection_folds=` records the fold count, so it must equal the split's count. `oat` draws no split |
| a non-empty `assess(arguments=...)` block for `score_equations` | `api_redirection` | the validation battery owns that name and runs it argument-free. The battery presents one row per name, and it presents the validation row. A caller's tolerance would be computed and then hidden, so a check that failed at that tolerance would never reach `attention`. Call `res.diagnostics.run_all(arguments=...)`, or the operation itself. The battery also owns `support` and `nuisance_models`, which accept no argument, so an argument for either is a `TypeError` from the signature |

### Wrong by construction

Most of these are mistakes that are easy to make by hand, in any framework, and none announces
itself. They can produce a number for the wrong
target or an interval whose stated conditions are not met. The `code` column names the code of the
raise site. A row marked `none` has no raise site. The package cannot detect the mistake, or its
API does not offer the construction.

| refused | code | what goes wrong if it is done anyway |
| --- | --- | --- |
| one cross-fitted split that realizes two to four folds, in `TMLE` without fold targeting and fold evaluation together, `LTMLE`, `SDR` and `IPSI` | none, a `MethodConfigurationError` that names `n_folds >= 5` or an in-sample fit | the standard error of one split cannot see how far the estimate moves with another split. At $n = 500$ two-fold intervals covered less often than ten-fold ones ([one split of two folds](cv-tmle.md#one-split-of-two-folds), which lists the exceptions) |
| a classifier (`LogisticRegression`, a CatBoost or gradient-boosting classifier), or an ensemble of classifiers, as the `outcome_learner=` of a point `TMLE` (and its `DRTMLE`, Riesz and collaborative forms), `DoseResponseTMLE` or `MediationTMLE` fit, an adaptive TMLE fit of a trial with external data, or a longitudinal fit (`LTMLE`, `SDR`, `IPSI`, the sequential baselines, `ParametricGFormula`, and `StructuralNestedMean`, whose `regression_learner=` is checked the same way), whose outcome family is not binomial | `invalid_declaration` | the outcome is regressed, and the regression reads the learner's `predict`. A classifier learns one class per distinct outcome value, so `predict` returns a class label, which the fit would read as the outcome regression: a step function in place of a conditional mean, with no warning. scikit-learn's classifiers fail on a target with non-integer values, after the treatment fits, but not on a binary outcome declared `"gaussian"`, and CatBoost's classifier fits one class per value whatever the values. Each engine refuses before any learner and in `planned_fits`, and names a regressor, or `family="binomial"` for a 0/1 outcome. A `SuperLearner` whose every candidate is a classifier, or that declares `task="classification"`, is refused with them. A `GLM`, and a `SuperLearner` with no declared task and a regressor among its candidates, serve either task and fit. On a binary outcome, `StructuralNestedMean` still regresses a dose target, and a product with a dose or a continuous blip feature, with `regression_learner=` (or `outcome_learner=` when it is unset); a classifier there is refused when that first regression is resolved, before its fit. `tests/unit/test_classifier_outcome_refusal.py`, `tests/unit/test_longitudinal_classifier_outcome.py`, and `tests/unit/test_atmle_refusals.py` for adaptive TMLE |
| a point-treatment `reference=` that is not one of the treatment's levels, such as the internal arm code `1` when the levels are 10 and 20 | none, a `DataError` that lists the levels | the same number can be one arm's level and another arm's code. With levels -1 and 0, `reference=0` names the second arm, whose code is 1. Reading it as a code gives the effect with the wrong sign |
| `ratio(..., kind="or")` when the outcome family is not binary | `api_redirection` | the odds of a mean outside $(0, 1)$ is not defined. The refusal applies the rule of the registered `or` target, `TARGETS["or"].requires_family`, and names `kind="rr"` |
| a population-mechanism odds tilt supplied as a `Stochastic` density | `implementation_gap` for `density_kind="estimated"`. `invalid_declaration` for `None` | the population-law target depends on `P` through `g*`. Its curve needs a derivative that the regime curve lacks. On one exact law, the reported standard error is 0.62 of the exact one at `delta = 2` (`tests/unit/test_stochastic_regime_densities.py`). A realized learned density instead defines a data-adaptive target; its inference needs conditions this API does not check. `Stochastic` requires `density_kind="known"` and refuses `None` or `"estimated"` at construction and fit. A false `"known"` declaration still fits because code cannot inspect a closure. [RM25](https://github.com/esbraun/cleverly-tmle/blob/4ce96cda2bda93ba9233026977e3ff63ea3e0003/docs/roadmap.md#rm25-declared-stochastic-regime-densities) records the witness and both targets |
| a population-law incremental intervention built by hand as a `Stochastic` regime | `implementation_gap` for `density_kind="estimated"`. `invalid_declaration` for `None` | the missing term has variance `Var(delta * (Qbar(1,W) - Qbar(0,W)) / D^2 * (A - g))` on two levels and `Var(h(A) * {Qbar(A,W) - m(W)})` with `h(a) = delta_a / D` on K levels. For that target, omitting the term understates variance wherever this variance is positive. `Stochastic` refuses the tilt when `density_kind` is `None` or `"estimated"`. `TMLE(incremental=)` fits the population odds tilt and includes the term |
| a user-written `Intervention` class whose density depends on the population mechanism | `implementation_gap` for `"estimated"`. `invalid_declaration` for `None` and for a missing attribute | it can omit the same derivative while reporting an interval for the population-law target. On the RM25 witness law, a class that computes the sample-mechanism odds tilt reports 0.62 of that target's exact standard error (`tests/unit/test_rule_and_intervention_declarations.py`). A realized learned density has a different inference contract. The class must carry `density_kind = "known"`. `TMLE` refuses `None`, a missing attribute, and `"estimated"` before any learner. `RegimeSet.evaluate` refuses them before `density` runs. A false `"known"` declaration still fits because code cannot inspect what `density` computes. [RM28](https://github.com/esbraun/cleverly-tmle/blob/4ce96cda2bda93ba9233026977e3ff63ea3e0003/docs/roadmap.md#rm28-declared-densities-of-user-written-interventions) records the witness |
| a `Rule` or `DynamicRegimen` learned from the analysis sample | `implementation_gap` for `"estimated"`. The message names [X11](../roadmap.md#x11-learned-policy-follow-ups). `invalid_declaration` for `None` and for an inline callable | the fit treats its rule as fixed. A learned policy can instead target a realized policy value or a population-indexed policy. Those targets need distinct inference conditions; an optimal rule can also be nonregular at ties. For a threshold at the sample mean of a continuous covariate, the curve omits a derivative through that mean. On one exact law, the reported standard error is 0.73 of the exact one at one node (`tests/unit/test_rule_and_intervention_declarations.py`). It is 0.77 for a two-node regimen (`tests/unit/test_regimen_rule_declarations.py`). `Rule` and `DynamicRegimen` require `rule_kind="known"` and refuse `None` or `"estimated"` at construction and fit. A plan of labels alone needs no declaration. `LTMLE` refuses a callable written inline in `regimens=`, because it carries no declaration. A false `"known"` declaration still fits because code cannot inspect a closure. For a point treatment, `LearnedRuleValue` estimates the average value of rules learned inside each training fold, or, in sample, the value of one rule learned on every row ([learned rules](point-treatment-tmle.md#learned-rules)). For two or more longitudinal nodes, `LTMLE(regimens=LearnedRegimen())` estimates the stacked value of the rule sequences learned inside each training fold, and the message names it ([learned regimens](longitudinal-tmle.md#learned-regimens)). The refused compositions are [X11](../roadmap.md#x11-learned-policy-follow-ups) part (b2). [RM28](https://github.com/esbraun/cleverly-tmle/blob/4ce96cda2bda93ba9233026977e3ff63ea3e0003/docs/roadmap.md#rm28-declared-densities-of-user-written-interventions) records the witnesses |
| a shift's inference taken from the regime inducing the same density | none | the means and the clever covariates agree entry for entry. The curves do not. The gap is `Var(Qbar(d(A,W),W) - E[Qbar(d(A,W),W) | W])`. Too small, always |
| a shift fit run on the complete cases when outcomes are missing | none | it is an ordinary shift fit on a *different* joint law of `(A, W)`, so it converges to a different number, and nothing in its own output says so. Measured on the dose fixture at 0.17, four standard errors, with a mechanism whose slopes are mild. `delta=` is what corrects it |
| a missingness or intermediate mechanism read at the observed dose rather than the assigned one | none | the fluctuation updates `Qbar` as a function of the dose, so `Qbar*(d(A,W),W)` is the update evaluated where the policy sends the unit. Silent wherever the mechanism does not depend on the dose, and invisible to a Gateaux check on an exact law |
| a "stabilised" MSM weighting `h` by the estimated mechanism | `implementation_gap` for `weights_kind="estimated"`. `invalid_declaration` for a callable with no declaration and for an array | the same argument once more. `h` becomes a functional of `P`, and a term goes missing from the influence curve. `MSM` refuses `weights_kind="estimated"` and a `weights=` callable with no declaration. [MSM projections](msm-projections.md#variations) gives the declaration |
| an MSM `design` that reads a sample statistic, such as a covariate centred at its sample mean | `implementation_gap` for `design_kind="estimated"`. `invalid_declaration` for a callable with no declaration | for the population-law target centred at $E_P[W]$, the projection depends on $P$ through the design. Its reported curve omits that derivative. On one exact law, the reported intercept standard error is 0.893 of the exact one (`tests/unit/test_msm_design_declaration.py`). An interval conditional on the centre learned from the same rows also needs separate validation. `MSM` refuses `design_kind="estimated"` and an undeclared callable. A design built by `MSM.linear` needs no declaration. Code cannot detect a false `"known"` declaration. [MSM projections](msm-projections.md#variations) gives the declaration, and [RM27](https://github.com/esbraun/cleverly-tmle/blob/4ce96cda2bda93ba9233026977e3ff63ea3e0003/docs/roadmap.md#rm27-declared-msm-design-functions) records the witness |
| `g_bounds=` or `truncation_curve()` on an `incremental=` fit | `different_estimand` | `g` is *inside* the estimand, so truncating it moves the parameter rather than regularising a denominator. The result is a number for a parameter nobody declared. `truncation_curve()` refuses the treatment axis with `CapabilityError`, and the omitted `mechanism` selects that axis. The module call and the facade call raise the same sentence. The capability row reads `unavailable`. On a fit with missing outcomes it reads `deferred` on `mechanism`, because `mechanism=True` runs |
| `truncation_curve()` on a point policy fit whose ratios read no treatment-probability bound: a dose's density ratio, a classifier ratio, or a policy that changes no categorical value | `invalid_declaration` | `g_bounds` reaches a policy's ratio only through a categorical factor that the policy changes. A point fit of a continuous or vector dose fits no propensity $g(W)$, so its density ratio is the only treatment weight, and every point of the curve would equal the fit. The treatment axis refuses, and `mechanism=True` runs on a fit with missing outcomes. A categorical or vector policy on the density route that changes a categorical value still sweeps. To trim the ratio, declare the treatment as a one-node `LongitudinalTreatment` and sweep its `ratio_trim=` with `longitudinal_truncation_curve()`. `tests/unit/test_truncation_policy_ratio.py` and `tests/unit/test_mtp_route_operations.py` check the refusal, the cases that sweep, and a mutation that removes it |
| a `truncation_curve()` bound that moves a declared known treatment mechanism at a point treatment, or a cumulative bound that truncates the product of the declared node factors over time | `invalid_declaration` | truncating a known probability moves the estimate with no variance reason, so a curve row at that bound would show a movement that no admitted fit can have. The curve refuses each bound the fit would refuse as `g_bounds`, and quotes the fit's sentence. The default point grid omits such a pair. [Known treatment mechanism](point-treatment-tmle.md#known-treatment-mechanism) and [known node mechanisms](longitudinal-tmle.md#known-node-mechanisms) state the rule. `tests/unit/test_known_treatment_mechanism.py` and `tests/unit/test_known_node_mechanisms.py` check both |
| a cap computed from the data by hand and passed to a `Shift` or `Scale` `cap=` as a number | none | the estimand becomes data-dependent. The interval treats an estimated boundary as fixed, and every bootstrap replicate targets a slightly different policy. Pass a tuner as the cap instead ([data-tuned caps](#data-tuned-caps)) (`DoseQuantile`, `SupportBoundary`) and declare the policy's `target=`. `target="population"` (a `DoseQuantile`, or a `SupportBoundary` with `LinearQuantileRegression`) adds the tuner's influence function to the curve, valid when the outcome regression is consistent near the boundary; `target="fold_average"` takes every tuner ([modified treatment policies at a node](longitudinal-tmle.md#modified-treatment-policies-at-a-node), evidence in [`mtp-tuning`](method-evidence/mtp-tuning.md)) |
| `CTMLE` on an `incremental=` or `policies=` fit | `implementation_gap` | each candidate `ghat` defines a different estimand, so the cross-validated search selects between *estimands* rather than between estimators. The policy mean itself is well posed, and a plain `TMLE` fits it. [F5](../roadmap.md#f5-other-refused-c-tmle-and-dr-tmle-compositions) keeps the collaborative route |
| splitting a cluster across folds to buy more of them | `invalid_declaration` | the out-of-fold predictions stop being independent of the rows they are used on, and the standard error shrinks in exactly the direction `id=` was passed to prevent |
| a supplied `SplitPlan` whose labels no recorded draw produces | `invalid_declaration` | the labels could have been chosen by reading the outcome, the treatment, or a covariate, which is the leak cross-fitting exists to prevent. The fit draws each repeat again from the plan's record and compares it label for label. [Reusable outer split plans](cv-tmle.md#reusable-outer-split-plans) states what a plan records |
| reusing a supplied `SplitPlan` on rows it was not realized on | `invalid_declaration` | a fold label is a row position. A changed fingerprint can reflect a column change or a reordering. Equal row counts cannot establish that units remain in the same positions. [Reusable outer split plans](cv-tmle.md#reusable-outer-split-plans) states how a plan binds to its rows |
| simultaneous bands after `repeats=` on a point-treatment fit other than a `ConditionalContrast` projection | `inference_gap` for a band asked for with `simultaneous=True` (before any learner; an unset `simultaneous` skips the band) | a central-draw curve does not represent the split-adjusted median estimator that a multiplier band needs. Joint covariance, `contrast()` and `ratio()` are formed per draw and combined by the median rules ([CV-TMLE](cv-tmle.md)), as on a longitudinal fit ([repeated fold draws](longitudinal-tmle.md#repeated-fold-draws)). A learned-rule fit takes the mean over splits, not the median, so its covariance, contrasts and band run on the mean curve ([the mean over splits](point-treatment-tmle.md#learned-rules)) |
| a cross-validated variance for the curve a repeated fit retains | none | at equal fold sizes it collapses to the pooled uncentred second moment for *every* partition, so the partition carries no information. That rule was rejected, and the split-adjusted median variance replaced it |
| a censoring time between two grid times, read as censored at a grid time | `invalid_declaration` | the censoring cannot be ordered against the events of its interval, so either reading biases the risk. On one interval with exponential times the two readings give 0.280 and 0.236 against a truth of 0.259 (`test_both_off_grid_censoring_conventions_are_biased`). `LongitudinalData.from_time_to_event` raises `DataError` before any learner and names the visit grid as the remedy |
| an event value on a row whose censoring is 0, on a long panel or on the wide layout | `invalid_declaration` | the order at a node is $A_t, C_t, Y_t$, so the event is unobserved once the unit is censored. Reading past it drops an event that was meant as "had it and left". `LongitudinalData.from_frame` used to drop the value without a message. Both layouts raise `DataError`. Record an event as censoring 1 and event 1, and a loss after an event-free interval as censoring 0 with a missing event (`test_refuses_an_event_on_a_censored_row`, `test_the_wide_path_refuses_an_event_on_a_censored_row`) |
| a long-panel `baseline`, `cluster` or `weights` column that varies within a unit or is first recorded after the first row; an `outcome` that varies within a unit | `invalid_declaration` | a unit-level column is measured before the first decision. A later value read as `W` lets a rule at an earlier node read the future. `LongitudinalData.from_long_panel` raises `DataError` and names the unit |
| a long-panel covariate that equals the outcome, or the row's event, on every row where it is recorded; one column in two roles | `invalid_declaration` | a rule or a history frame could read the outcome under another name. `from_long_panel` raises `DataError` and names both columns. A constant covariate is not mistaken for a copy of a constant outcome |
| a long panel whose time labels are not numbers, dates or durations, with no `times=` | `invalid_declaration` | the sort order of such labels need not be their time order, and the node order is the time order. `from_long_panel` raises `DataError` and asks for `times=` in time order |
| a long panel with a duplicated `(unit, time)` row, late entry, a gap in a unit's rows, rows after a unit left, or rows that stop with no censoring 0 and no event | `invalid_declaration` | intermittent observation is not censoring, and a unit that left does not return. `from_long_panel` raises `DataError` and names the unit and the time. `times=` names every decision time and cannot coarsen a grid |
| a long-panel time-varying column with no value at a node after its first recorded node | `invalid_declaration` | leaving the column out there removes a confounder from that node's adjustment set. A leading run of missing values is not refused. The column starts at its first recorded node, and `PanelLayout.omitted` records each omission |
| a long-panel treatment that never changes within a unit | `invalid_declaration` | one baseline decision held over every node, not a decision at each time. Build the wide frame and declare `treatment="A"` |
| `dataclasses.replace` on `PointTreatment`, `TimeToEvent`, `LongitudinalTreatment` or `LongPanel` with mechanism pairs that repeat a key or hold an unhashable key | `invalid_declaration` | a design stores a declared mapping as a tuple of pairs, and `replace` hands the pairs back. Pairs that repeat a key name two columns for one level, and a mapping keeps only one of them. `DataError` names the key (`_stored_pairs` in `src/cleverly/study.py`, checked by `tests/unit/test_design_replace.py`) |
| frequency (count) weights | `invalid_declaration` | they assert a sample size the variance does not use. Expand the rows instead, which says the same thing where every part of the fit can see it |
| an `LTMLE` outcome missing for a reason other than censoring | `api_redirection` | its probability of being observed is silently taken to be one. Encode it as a final censoring column so that it is estimated and enters the cumulative product |
| a binary-only target on a multi-arm fit | `invalid_declaration` | it would report a contrast of arms `0` and `1` out of five, under the name of a parameter about all of them. Targets declare `requires_binary_treatment` for this |
| `MSM.linear` on non-numeric arm labels | `invalid_declaration` | a model linear in the arm reads it as a dose to interpolate between, and the fallback coding is the sort order. That is a dose scale nobody chose |

The first three rows share one mechanism, and it generalises past this package. **If an
intervention's density is a functional of `P`, the influence function carries its pathwise
derivative.** Omitting that term changes the variance. The direction depends on its covariance
with the retained curve. The MSM rows on a "stabilised" weighting and on a sample-statistic
`design` apply the same argument to a working-model function. The incremental and shift rows above give their own variance
gaps. The rule row shares the
mechanism when a population quantity indexes the rule, as in the threshold witness.

Two more share another. **A nuisance that sits inside the estimand is not a knob.** Truncating `g`
on an incremental fit, or fitting a shift's `cap` from the data, moves the target rather than
regularising the estimator.

Four method entries carry their own detailed refusal tables:
[marginal structural models](msm-projections.md#variations),
[longitudinal TMLE](longitudinal-tmle.md#variations),
[the simulated common-cause surface](validation-methods.md#simulated-common-cause-stress-surface),
and [continuous-time survival](continuous-time-survival.md#what-is-refused), whose table states what
each row raises or returns in the paragraph under it. The first three carry a `code` column, which
holds the reason code of the raise site, as the `code` column of the tables above does.

`_FIT_WIDE_RULES`, in `src/cleverly/sensitivity/_simulated_confounding_request.py`, holds the
stops of the simulated common-cause surface for a whole fit. These are `implementation_gap`: a
longitudinal fit that fails the longitudinal stops of the [surface](validation-methods.md#simulated-common-cause-stress-surface), under its survival and competing-risk replay
(among them a separable-effects fit, X91; a node with more than two levels or a vector node, and a
clustered panel, X66 parts (j) and (k)), the projection of a conditional contrast, a
risk-ratio tilt fit (X85), a binary fit by an estimator whose class does not declare the replay (X82), and a continuous
fit by anything but ordinary `TMLE` (X66). A learned-rule fit of several splits is
`different_estimand`. The rest check the provenance and shape of the result.
[X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator) part F tracks the laws a caller can declare. The
[future investigations grid](../roadmap.md#future-investigations) tracks each part that waits on
published theory, against the result a paper must supply.

The surface accepts fixed probability weights under ordinary TMLE, under binary complete-outcome
collaborative TMLE, and under binary complete-outcome DR-TMLE. Read
[the surface's own refusal table](validation-methods.md#simulated-common-cause-stress-surface) for
every composition it refuses and the code of each one.

The `simulated_confounding` capability row resolves each request by the predicate that the call
raises from. A request for a refused parameter reads `unavailable` with the call's sentence. The
natural-course mean and a zero-delta policy mean are such parameters. A categorical or a constant
benchmark covariate reads `unavailable` in the same way. The bare row of a natural-course fit reads
`unavailable`, because no reported parameter runs.

## Interval check refusals

The [interval check](validation-methods.md#interval-check) covers one-visit TMLE and DR-TMLE
with independent rows and a binary outcome. Treatment may have two or more arms, with
declared or estimated probabilities. Choose an arm mean, difference, ATT, ATC, risk ratio
or odds ratio. The check accepts in-sample, cross-fitted, fold-evaluated and repeated fits
where the estimator permits them.

These cases give `implementation_gap` under
[X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator).

| Fit | Missing ingredient |
| --- | --- |
| Other outcomes or a stratum estimate, including fits with `strata=` | binary risk limits or a rule for selecting groups inside strata |
| Clusters, any declared weights column including equal weights, replicate weights, two-phase or case-control samples | a law for dependence, weighting or sampling |
| Missing treatment or outcome, or an intermediate variable | a draw of the missingness indicators or intermediate |
| Several visits, survival, mediation, dose, policy, tilt, learned rule, working model, natural course, external data, Riesz or exposure ranking | a simulation and target outside one-visit arm comparisons and means |
| Three or more arms whose fitted probabilities fail to sum to one within $10^{-8}$ | a treatment distribution |
| Collaborative TMLE or `AdaptiveIPTW` | a treatment model for generating assignments in the former, an outcome model in the latter |

An `invalid_declaration` arises when the name is unknown or ambiguous, the fitted ratio
uses a zero risk (also a unit risk for odds), or the ATT or ATC conditioning arm has zero
total probability. The estimate must show an interval and the result must retain its
estimator. Refit without `split_plan=`, `frozen_folds=` or `frozen_seeds=` because the
check draws new rows. The estimator's refit configuration must also be usable. For a
design the check cannot draw, [run a coverage study](../user-guide/inference.md#run-a-coverage-study-of-your-own-setup).

## Where a multi-valued treatment is supported

For a weighted point treatment, `DataError` names a requested arm held only by rows
of weight zero, including a reference arm. See
[weights, strata, and clusters](point-treatment-tmle.md#weights-strata-and-clusters).

A multinomial treatment mechanism is the default construction here rather than a variant of a
binary one. `CausalData` carries `treatment_levels`, `Propensity` holds an `(n, K)` simplex, and
`learners._fitting.predict_probabilities` produces it. Two arms are the `K = 2` case of that
construction and not a separate path, which is what the
[bit-for-bit invariant](../architecture-invariants.md#dataframes-and-labels) is about.

So "does this estimator take more than two arms" usually has the answer "yes, through the same code
as two". The informative entries are those that do not. The `status` column holds `supported`,
a reason code from [How to read a refusal](#how-to-read-a-refusal) above, or `waiting on published
theory` from the [roadmap's eligibility rules](../roadmap.md#eligibility).

| surface | status | why |
| --- | --- | --- |
| `TMLE`: `ey` per arm, `ate` / `att` / `atc` per non-reference arm, regimes, MSMs over arms | supported | one counterfactual mean per arm and one contrast per non-reference arm. The [oracle-law gate](validation-methods.md#the-oracle-law-gate) states that a target meant for more than two arms needs a branch on the three-armed law |
| `DRTMLE`: univariate and bivariate reductions | supported | [armwise one-vs-rest](dr-tmle/index.md#variations), with each reduction and correction indexed by a free level. The cited theorem is binary, so this is an implementation-backed armwise extension rather than a claim about that theorem's literal scope |
| `DRTMLE` with `delta=` in a randomized trial | supported | Díaz and van der Laan's missing-outcome construction, applied to each arm indicator and stacked. Each arm's treatment, observation and outcome tilts are its own, so no fluctuation parameter is shared across arms. See [the multi-arm contract](dr-tmle/theorem.md#more-than-two-arms) |
| `TMLE` and `DRTMLE` with an observational missing outcome or a missing treatment | supported | the composite indicator, applied to each arm and stacked. Each arm's column of the composite mechanism is tilted alone, two arms included. See [the composite contract](dr-tmle/theorem.md#observational-missing-data-the-composite-indicator) |
| `CTMLE`: selectors, `strategy="oat"` and `strategy="derivative"` | supported | the selectors fit one shared `n x K` categorical mechanism, selected against one nonredundant vector. See the [standing decision](../architecture-invariants.md#targets-interventions-and-variants). `strategy="oat"` fits one binary mechanism per arm by default, and the `"shared"` design fits one categorical mechanism. See [the per-arm design](collaborative-tmle.md#the-per-arm-outcome-adaptive-design). `strategy="derivative"` fits one multinomial lasso and its partner, and one derivative column per arm |
| `LTMLE`: categorical nodes, static and dynamic regimens | supported | [treatment over time](longitudinal-tmle.md#the-algorithm-as-implemented). Each node owns its level set, and the clever covariate selects the assigned label's probability |
| positivity, omitted-variable, E-value and MNAR sensitivity | supported | each is one parameter per contrast, and each reads its arms from the parameter's structured index rather than assuming two |
| marginal sensitivity model bounds | supported for arm means, contrasts with a reference arm and ratios; `att` and `atc` are `implementation_gap` | on more than two arms the model bounds the odds of each arm against all the others. The effect on the treated also needs $E[Y(b) \mid A = a]$ for a second arm, which that model does not bound ([X87](../roadmap.md#x87-marginal-sensitivity-model-bounds-that-need-a-second-sensitivity-parameter)). See [the bounds' compositions](validation-methods.md#marginal-sensitivity-model-bounds) |
| simulated common-cause sensitivity | supported for binary, multi-arm and continuous treatment; named stops cover the remaining fit-wide gaps | The binary surface accepts marginal and baseline-stratum arm means, ATE, and ratios under ordinary TMLE and C-TMLE. Ordinary TMLE also accepts ATT and ATC with perturbed group membership. Ordinary TMLE alone accepts marginal and baseline-stratum PAR, PAF, fixed-regime parameters, and identity-link MSM coefficients. It also accepts marginal and baseline-stratum incremental targets, on binary and multi-arm fits, and nonlinear MSM coefficients. Complete-outcome DR-TMLE supports marginal arm means, ATE, and ratios only. The continuous surface accepts marginal and baseline-stratum modified-policy means and contrasts under ordinary TMLE. A risk-ratio tilt fit is refused, because no typed study request reports a tilt, so the fit carries no backdoor identification ([X85](../roadmap.md#x85-typed-study-requests-for-the-risk-ratio-tilt)). Every listed row accepts fixed probability weights. Multi-arm fits swap one declared arm pair. Clustered fits declare a latent level. Estimated weights stay fixed, and a categorical covariate calibrates as one block. A missing outcome or treatment runs outcome-axis cells, and its treatment axis needs `observation_reads=`. A controlled direct effect holds the treatment and flips the intermediate. A `q_bounds` fit moves its outcome on the logit or normal-score scale. An uncensored end-of-study longitudinal fit shares one latent across its nodes. A learned-rule fit refits on its own folds with each row's realized rule held fixed, at a level of an intermediate and beside known regimes too, and the value of the optimal rule relearns the rule in each cell. Censored and survival fits report unavailable before work begins. `NaturalCourseMean`, the zero-delta policy mean, and the multiplier-one incremental mean remain refused. See the [population contract and refusal table](validation-methods.md#simulated-common-cause-stress-surface) |
| `ey1` / `ey0` on a multi-arm fit | `invalid_declaration` | they *name* one of exactly two arms, so on five arms they would report a contrast of arms `0` and `1` under the name of a parameter about all of them. Declared by `requires_binary_treatment`. The multi-arm path reports per-arm `ey` instead. The incremental estimands declare no such requirement, because a categorical tilt names a factor for every level |
| a scalar `Incremental(delta)`, as `incremental=` or in an `IPSI` plan, on a treatment or tilt node with other than two levels (R1) | `invalid_declaration` | a scalar odds multiplier names two arms. The refusal runs before any learner, names the treatment or node and its levels, and shows the mapping form: "a scalar odds multiplier names two arms; node 'A1' has 3 levels (['high', 'low', 'standard']). Declare one factor per level, for example Incremental({'high': 2.0}), which multiplies the odds of 'high' against every unnamed level." Declare `Incremental({label: factor})` instead. A level that the mapping does not name keeps the factor 1. See [categorical treatment](point-treatment-tmle.md#incremental-propensity-score-interventions) |
| an `Incremental` mapping with a key that is not a level of the treatment or of a tilt node (R2) | `invalid_declaration` | the refusal runs before any learner and names the key, the treatment or node, and its levels. A key is a label as the data reports it, and a position is not a label. One `Incremental` in a plan meets each node in turn, so a key that is a level of node 1 and not of node 2 is refused at node 2 |
| `LTMLE`: known stochastic categorical policies at a node | supported | [known stochastic policies](longitudinal-tmle.md#known-stochastic-policies). A node holds a policy density fixed before the fit. The recursion carries the policy mean of the per-level predictions, and the clever covariate is the ratio of the policy to the bounded mechanism. Exact-law tests and the [registered study](method-evidence/stochastic-categorical-longitudinal-tmle.md) cover it |
| `LTMLE`: modified treatment policies at a continuous, categorical or vector node | supported | [modified treatment policies at a node](longitudinal-tmle.md#modified-treatment-policies-at-a-node). A plan node holds a `Shift`, `Scale`, `Piecewise`, `ModifiedPolicy` or `RiskRatioTilt`. A continuous node reads a pooled-hazard density or the classifier ratio. Exact-law tests cover it, and the registered study `longitudinal-mtp` validates it |
| `LTMLE` and `SDR`: modified treatment policies at a mixed vector node | supported | [vector nodes with a continuous component](longitudinal-tmle.md#vector-nodes-with-a-continuous-component). A mixed node holds a `JointPolicy`, one policy for each component. The ratio is a chain-rule density or the classifier ratio. Exact-law tests cover it, and the registered study [`vector-mtp`](method-evidence/vector-modified-treatment-policies.md) validates it. [Vector treatments](#vector-treatments) lists the refusals |
| `TMLE`: modified treatment policies on a point vector treatment | supported | [vector treatments](point-treatment-tmle.md#vector-treatments). A vector of categorical columns is one categorical treatment over its tuples. A vector with a dose reports `ey_policy` and `ate_policy`. The registered study `vector-mtp` validates both |
| estimators that take two arms only: `ContinuousSurvivalTMLE`, `SurvivalDRTMLE`, `SurvivalCTMLE` and the adaptive TMLE of a trial with external data | `implementation_gap` | each source states its estimator for a binary treatment. `ContinuousSurvivalTMLE` cites [X6](../roadmap.md#x6-continuous-time-survival-and-competing-risks), `SurvivalDRTMLE` and `SurvivalCTMLE` cite [X62](../roadmap.md#x62-other-dr-tmle-and-c-tmle-compositions), and the adaptive TMLE cites [F40](../roadmap.md#f40-adaptive-tmle-the-oracle-approximation-condition-and-the-underived-scope). Each refusal is listed with its estimator ([continuous-time survival](continuous-time-survival.md#what-is-refused), [drift-corrected survival TMLE](#drift-corrected-survival-tmle), [collaborative TMLE of a risk curve](#collaborative-tmle-of-a-risk-curve), [adaptive TMLE refusals](#adaptive-tmle-refusals)) |
| a rule learner on more than two arms | `implementation_gap` | the [Not written yet](#not-written-yet) table states it and its roadmap item |

The `DRTMLE` row needs no new source. It needs the implementation that its roadmap row
holds.

## Vector treatments

A vector treatment holds several treatment columns. A vector of categorical columns is one
categorical treatment over the observed tuples. A vector with a continuous component has no
arms. `TMLE(policies=[JointPolicy(...)])` fits it at a point treatment, and `LTMLE` and `SDR` fit
it at a node. Each refusal arrives before the nuisance fit.

| surface | status | where |
| --- | --- | --- |
| point treatment, all columns categorical | supported. Every estimand of a categorical treatment runs on the tuple levels | [vector treatments](point-treatment-tmle.md#vector-treatments) |
| point treatment, with a dose | supported for `ey_policy` and `ate_policy`, on `ratio="density"` and `ratio="classifier"`. A dose component may have a data-tuned cap on either `target=`, with the curve terms of the longitudinal node. That fit runs and carries the `experimental` label, because the [point tuned-cap study](method-evidence/point-mtp-tuning.md) measures a scalar dose only | [vector treatments](point-treatment-tmle.md#vector-treatments), `tests/unit/test_point_tuned_components.py` |
| longitudinal node, all columns categorical | supported. The node is one categorical node over the tuples | [modified treatment policies at a node](longitudinal-tmle.md#modified-treatment-policies-at-a-node) |
| longitudinal node, with a dose | supported on both ratio routes, for `LTMLE` and `SDR`. A component may declare atoms, `dose_atoms={name: (...)}`, and each dose component may have a data-tuned cap, `Shift(cap=DoseQuantile(...))` or `Scale(cap=SupportBoundary(...))`, on either `target=`. The curve adds one derivative term for each tuned component in each branch of a `randomizer`, weighted by the branch probability. A vector fit with a tuned cap carries the `experimental` label, because the tuned-cap study `mtp-tuning` fits one scalar dose at two nodes | [vector nodes with a continuous component](longitudinal-tmle.md#vector-nodes-with-a-continuous-component), `tests/unit/test_mtp_component_atoms.py`, `tests/unit/test_mtp_tuned_components.py`, `tests/unit/test_mtp_joint_tuning.py` |

| refused | raised | reason | test |
| --- | --- | --- | --- |
| a policy at a point or a visit assigns a categorical combination absent among eligible rows with positive weight | `DataError` | the check reads positive-probability assignments on eligible rows with positive weight. It does not check the dose within a combination | `tests/unit/test_required_cells.py` |
| a `RiskRatioTilt` on a dose or on a categorical component with other than the levels 0 and 1 | `DataError` | the tilt is the `ipsi` rule of `lmtp`. It keeps a treated unit treated with probability $\delta$ and otherwise sets it to 0. A dose or a three-level component has no treated and untreated label, so the two-point randomizer is not defined. A binary component coded 0 and 1 is supported | `tests/unit/test_vector_component_randomizer.py` |
| an odds tilt, `Incremental`, at a mixed node, and `IPSI` at a mixed node | `CapabilityError` | an odds tilt multiplies the odds of one categorical node (Kennedy 2019, Equation (1)). The joint density of a node with a dose has no odds to multiply. `IPSI` estimates no density ratio, so it has no estimator for a policy node | `tests/unit/test_longitudinal_mixed_node.py` |
| a dose map that reads the natural value of a later dose | `DataError` | the Jacobian determinant of the joint map is the product of the declared derivatives only when each map reads earlier doses. Any acyclic read has an order that makes the map triangular. The message names it, and `JointPolicy(..., order=...)` declares it | `tests/unit/test_longitudinal_mixed_node.py`, `tests/unit/test_vector_density_route.py` |
| dose maps that read each other in a cycle, and any other joint map that is not triangular | `DataError` | Equation (3) of Díaz et al. (2023) needs a map that is one-to-one on each piece. A determinant checked on a grid does not establish that a multivariate map is one-to-one, so no declaration of such a map is checkable | `tests/unit/test_vector_density_route.py` |
| a policy of one column on a point vector with a dose, and a static label, a rule, a known policy density or a policy of one column at a mixed node | `CapabilityError` | a static or dynamic value on a dose is not pathwise differentiable (Díaz et al. 2023, Section 4). A policy of one column does not say which component it moves. Declare a `JointPolicy` | `tests/unit/test_point_vector_treatment.py`, `tests/unit/test_longitudinal_mixed_node.py` |
| a known treatment mechanism, `treatment_probabilities=`, on a vector with a dose | `CapabilityError` | a known mechanism is a probability for each level. A vector with a dose has a conditional density and no levels, and a known density is outside this package | `tests/unit/test_point_vector_treatment.py`, `tests/unit/test_longitudinal_mixed_node.py` |
| a piece that sends an interval to an atom, `Piece(..., to_atom=)`, at a dose of a vector other than the last dose, on `ratio="density"` | `CapabilityError` | the mass that such a piece sends to the atom is an integral of the factors of the later components over the interval. Each later factor conditions on the collapsed dose, so the integral is not a finite sum over preimages. At the last dose, in the column order and in the policy's `order`, the mass is the integral of one binned density, which is a finite sum, and the density route fits the piece. A categorical map that reads that dose is refused. `ratio="classifier"` fits the piece at any dose. Declared atoms, `dose_atoms={name: (...)}`, make the factor of that dose mixed on both routes. A declared support, `treatment_support={name: Support}`, is supported | `tests/unit/test_mtp_component_atoms.py` |
| a declared missing treatment, `treatment_delta=`, on a vector with a dose | `DataError` | the composite indicator divides by the probability that the treatment is recorded and that the arm is $a$. A dose has no arm indicator | `tests/unit/test_point_vector_treatment.py` |
| `DRTMLE` and `CTMLE` on a vector with a dose, and `DRTMLE` with `policies=` at any treatment | `CapabilityError` | the `CTMLE` strategies need a discrete treatment, because `strategy="oat"` fits one prediction of $\bar Q$ for each arm. The reduced-dimension regressions of `DRTMLE` are derived for static treatment, and no theorem read here gives the reductions of a policy | `tests/unit/test_vector_study_spine.py` |
| `msm=` on a point vector with a dose | `CapabilityError` | an `MSM` projects the dose-response curve of one dose. The projection integrates over a dose range on that axis by a Gauss-Legendre rule. A vector has no one dose axis, and the package defines no integration range or cubature over a vector. A longitudinal `msm=` over joint-policy plans ships, because its cells are plans | `tests/unit/test_vector_study_spine.py` |
| an arm-indexed estimand, `interventions=`, `incremental=`, a learned rule, or a fit with no `policies=`, on a point vector with a dose | `DataError` for `interventions=`, `incremental=`, a learned rule and a fit with no `policies=`. `CapabilityError` for an arm-indexed `estimands=` and for a study estimand | such a treatment has no arms, and each of these parameters is indexed by an arm. Say which values to compare with `policies=` | `tests/unit/test_point_vector_treatment.py` |
| an explicit `ratio="classifier"` where no policy ratio is estimated, such as an `ATE` or a declared mechanism | `MethodConfigurationError` | the setting would have no effect, and a silent no-op reads as a validated choice | `tests/unit/test_vector_study_spine.py` |

The refusal of a later-dose read is a scope limit and not a statement about the theory. A map
that reads a later dose is valid after a reorder, and the message names the order that resolves
the read. A cycle has no such order.

## Density-ratio route

A modified treatment policy on a continuous or vector dose reweights each row by the density
ratio of the shifted dose to the observed one. `ratio="density"` estimates that ratio from a
binned conditional density of the dose. `ratio="classifier"` estimates it from a stacked
classification of observed against shifted rows (Díaz et al. 2023, Section 5.4). The default,
`ratio=None`, chooses per fit, and the result records the route and the rule that chose it
(`ratio_route` on the estimator and the configuration, and the `Policy ratio` line of the
summary). An explicit setting is never overridden. A refit, such as `refute` or a truncation
replay, reuses the recorded route.

| the fit | resolved route | recorded rule |
| --- | --- | --- |
| `ratio="density"` or `ratio="classifier"` | as requested | `requested` |
| `CTMLE`, `DRTMLE`, `AdaptiveIPTW`, `IPSI`, `SequentialIPW` or `ParametricGFormula` | density | `default: this estimator reads the density route only` |
| `SurvivalCTMLE` or `SurvivalDRTMLE` | density | `default: this estimator reads static arms only` |
| a point fit that declares its treatment mechanism | density | `default: a declared treatment mechanism fixes the ratio's denominator` |
| a point fit with no policy, or a fit with no continuous or vector dose | density | `default: no policy ratio on a continuous or vector dose` |
| a policy on a dose with `density_bins=` set | density | `default: density_bins is set` |
| a policy on a dose whose treatment learner is a table-free hazard learner, `PooledHazardLogistic` | density | `default: the treatment learner is a table-free hazard learner` |
| a policy on a dose whose treatment learner declares `bin_design` | density | `default: the treatment learner declares bin_design` |
| any other policy on a continuous or vector dose | classifier | `default: a policy on a continuous or vector dose` |

An explicit `ratio="classifier"` keeps its refusals: it raises `MethodConfigurationError`
(`invalid_declaration`) beside `density_bins=`, a table-free hazard learner or a learner that
declares `bin_design`, because
the classifier fits no binned density and the setting would change nothing. The rows above that
refuse the classifier for a declared mechanism or a fit with no policy ratio apply to the
explicit setting only. `tests/unit/test_ratio_route.py` checks every row of the table, and a
mutation that always picks the classifier fails it.

On a fit that resolves to the classifier, each dose with an isolated cluster of observed values
raises a `DataWarning`. The message names the dose, the cluster's rows and range, and
`ratio="density"`, whose bin grid keeps such a cluster. At a longitudinal node the check reads
only the rows at risk at that node. `cleverly.learners.isolated_dose_clusters` exposes the same
check. It is a screen, not a test: [modified treatment policies](../user-guide/policies.md#modified-treatment-policies)
reports how often it fires on clustered, smooth and heavy-tailed doses.

A longitudinal truncation curve on a fit with a modified treatment policy regimen, where the
cumulative bound reaches no factor of the mechanism, sweeps `ratio_trim=` at the fitted
`g_bounds=`, replaying the retained draw at each quantile. The bound reaches no factor when every
node is continuous, or mixed on the classifier route. A fit with a categorical node, or a mixed
node on the density route, keeps the curve over cumulative bounds. The
baseline estimators refuse it (`api_redirection`) and `IPSI` refuses it (`invalid_declaration`),
with the texts of their `ratio_trim=` refusals.


# Roadmap

This page lists the open work on `cleverly`: fixes to shipped behavior, accepted new work, and the
claims that wait on new theory. Shipped capabilities are described in the
[user guide](user-guide/index.md) and the [technical reference](technical-reference/index.md),
validation results in the [evidence manifest](technical-reference/evidence.md), and standing
decisions in the [architecture invariants](architecture-invariants.md). A delivered item leaves
this page, and [Delivered roadmap items](roadmap-delivered.md) says where its record is.

Each item keeps its ID and anchor for good, because refusal messages, code comments and evidence
pages cite them. A new item takes the next number that no earlier item used. An item enters the
[main roadmap](#main-roadmap) through one of the acceptance routes in [Eligibility](#eligibility).
A claim that needs a new identification, regularity, or asymptotic argument waits in
[Future investigations](#future-investigations).

`cleverly` keeps no backward compatibility, so this roadmap carries no compatibility or migration
items. The "Compatibility" section of `CLAUDE.md` states the rule.

## Fixes

A fix corrects shipped behavior: a wrong number, an interval that no claimed contract covers, a
capability row that does not match its call, a late refusal, or a shipped output that no
registered study measures. A defect of the validation harness that can lose or invalidate a
registered study run is a fix too. Fixes come before every item of the main roadmap. A new
capability still needs its own contract and evidence when it is part of a fix.

Each fix takes a tier by the harm its defect does to a user today. The table gives the tiers, from
the most harmful. Inside a tier, a fix with a wider reach comes first, and a fix that another one
depends on comes before it.

| tier | harm |
| --- | --- |
| a | a published number that is wrong, or that no derivation or read source covers. An anti-conservative number ranks above a conservative one |
| b | a crash, an exception that is not a refusal, a capability row that reads available and then raises, or an assessment that returns no report |
| c | a correct refusal that arrives late or as the wrong type |
| d | a diagnostic or a warning that misleads |
| e | a display or a message that misstates a fact that the fit records. By extension, an argument check or a capability row that misstates what a call accepts or needs, when no number moves and nothing raises that is not a refusal |
| f | an investigation, a declared design that moves no verdict, or a shipped output that no registered study measures |
| g | a published method needed to resolve a shipped refusal |

The owner put fixes ahead of every feature on 2026-11-11 and set the order below. Each fix closes
by its owner's acceptance in [Red-cell owners](#red-cell-owners) or by the registered studies its
item names.

| order | fix | owners or item |
| ---: | --- | --- |
| 1 | simultaneous bands that cover below their level | the remaining cells of `band-finite-sample` |
| 2 | Wald intervals in small strata and sparse arms | `X8-drtmle-small-stratum` |
| 3 | heavy inverse weights | `X40-sdr-heavy-ratios`, `mtp-pricing-calibration`. Done on 2026-11-14 by the policy-weighted variance option ([study](technical-reference/method-evidence/mtp-policy-variance.md)); both stay as standing records |
| 4 | study-design faults, re-declared at each study's next regeneration | `RM18-boundary`. The F1-power-design owner closed on 2026-11-29, when the re-declared power cell of the known-policy study passed ([study](technical-reference/method-evidence/stochastic-categorical-longitudinal-tmle.md)). The adaptive-iptw-composite-l3 owner closed on 2026-11-29, when the adaptive IPTW study, sized family-wise, passed its three-arm composite cell ([study](technical-reference/method-evidence/adaptive-iptw.md)). The X82-short-study-sanity owner closed on 2026-11-29, when the sanity phases of the four refutation studies, re-declared at 1,000 replications, passed their six truth rows ([longitudinal](technical-reference/method-evidence/refuter-calibration-longitudinal.md), [point](technical-reference/method-evidence/refuter-calibration-point.md), [band-rank](technical-reference/method-evidence/refuter-calibration-band.md), [sampled](technical-reference/method-evidence/refuter-sampled.md)) |
| 5 | continuous-time studies run before the window fit, which fits every hazard only up to the last target time; the code merged first (the owner, 2026-12-07) | the eleven runs listed in [reruns-pending.md](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/reruns-pending.md), each regenerated and registered in its own change, which removes its row. Done on 2026-12-10: every continuous-time run was regenerated and registered. The continuous-time longitudinal calibration cell the regeneration turned red passed again after the X171-F7 regeneration (2026-12-11), which closed its owner |
| 6 | Recheck the studies affected by the effective cluster reference and arm leverage correction | Done on 2026-12-28: every run is registered. The last was [`few-cluster-point-estimands`](technical-reference/method-evidence/few-cluster-point-estimands.md) |
| 7 | the low-count floors of the longitudinal working models, measured before X319's leverage correction and its rule for coefficients that few clusters decide | X54 part (l) owns the run of the [working-model floor study](technical-reference/method-evidence/few-cluster-longitudinal-msm.md) in [reruns-pending.md](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/reruns-pending.md). It reads the affected low counts again on the shipped code, and its registration removes the entry and the raises. |
| 8 | Recheck the cluster floors for log-ratio projections with known assignment probabilities | Done on 2026-12-31: the 63 affected keys ran again and are registered in [`few-cluster-point-estimands`](technical-reference/method-evidence/few-cluster-point-estimands.md#the-replaced-log-ratio-projections). No entry changed. |

The `composite-high-arm`, `F4-calibration-draws`, `X8-logit-small-stratum` and
`X8-identity-small-stratum` owners are not scheduled among the fixes, because the interval changes
of fix 2 do not reach their red legs. A fix to an interval users already get comes before a new capability. A small-sample correction
with its own registered study is preferred over a rerun at a larger size.

The [red-cell ledger](technical-reference/method-evidence/red-cells.md) lists every red verdict
that a registered study publishes. [Red-cell owners](#red-cell-owners) names the item that owns
each one. `tests/unit/test_red_cell_ledger.py` checks the ledger against the committed results.
Each red verdict stays red under a `reporting` policy, so no verdict is hidden and no margin moves.

## Main roadmap

The tables group the open items by topic. The tier gives the order across topics, and an item that
another one depends on goes first. The owner set the tiers on 2026-11-05 and the order inside each
tier is the one the legend lists.

| tier | what it holds |
| --- | --- |
| scale | the scaling and efficiency work of [X106](#x106-scaling-and-efficiency-of-the-shipped-tmle-paths). The owner put it ahead of every fix and feature not already in progress on 2026-11-14 |
| fix | evidence for an option or an interval that already ships; see [Fixes](#fixes) |
| 2 | survival targets, in this order: X91, X6. Most trial endpoints are times to an event |
| 3 | gaps in shipped functionality, in this order: X54 part (h), X11 |
| 4 | Riesz catalog expansion |
| 5 | further estimands, designs and nuisance learners, in this order: X5, X2, X94 |
| 6 | compositions of advanced options, and the on-demand designs of X7. An item here starts when a user or a higher item needs it |

The readiness labels are defined under
[Classify the analysis and its inference](#classify-the-analysis-and-its-inference).

### Survival and time to event

| item | tier | readiness | depends on |
| --- | --- | --- | --- |
| [X91](#x91-survival-targets-across-the-estimators) Survival targets across the estimators | 2 | the survival targets are delivered; open: the compositions its refusals name (separable effects with other options, generated outcomes for eliminated and separable fits, the separable replay); part (e) refused | the delivered survival paths of `LTMLE` |
| [X6](#x6-continuous-time-survival-and-competing-risks) Continuous-time survival and competing risks | 2 | published support; the one-step TMLE of a baseline treatment shipped as X91 part (g); the early-time standard error is open | the shipped `ContinuousSurvivalTMLE` |
| [X105](#x105-negative-controls-generated-outcomes-and-resampling-for-continuous-time-fits) Negative controls, generated outcomes and resampling for continuous-time fits | 6 | no new theory for the controls and generated outcomes; the resampling part needs the fold rule of X6 (d) | the shipped continuous-time refutation; X6 (d) for resampling |

### Longitudinal and sequential estimators

| item | tier | readiness | depends on |
| --- | --- | --- | --- |
| [X60](#x60-settings-of-the-stacked-and-natural-course-contracts) Settings of the stacked and natural-course contracts | 6 | no new theory for part (a); natural extension for parts (b) to (d) | the shipped stacked and natural-course contracts; the shipped controlled direct effect for part (d) |
| [X78](#x78-bounded-node-fits-under-a-working-model) Bounded node fits under a working model | 6 | the bounded form of a pooled fluctuation is not written | the shipped `node_bounds=` and `msm=` of `LTMLE` |

### Policies and conditional effects

| item | tier | readiness | depends on |
| --- | --- | --- | --- |
| [X11](#x11-learned-policy-follow-ups) Learned-policy follow-ups | 3 | natural extension for parts (i2) and (j2); published support for part (f2b); source audit for parts (c2), (d2) and the other compositions of part (b2) | the shipped learned-rule value |
| [X28](#x28-fold-evaluated-cv-tmle-with-baseline-strata) Fold-evaluated CV-TMLE with baseline strata | 6 | [published support; finite-partition extension](technical-reference/natural-extension-verdicts.md); the regime means are implemented and read experimental | the shipped fold-evaluated estimate and the shipped stratified fluctuation |
| [X64](#x64-intervention-and-policy-declarations) Intervention and policy declarations | 6 | natural extension for parts (a) to (d); no new theory for part (e) | the shipped intervention declarations |
| [X57](#x57-joint-intervention-axes-and-tilt-compositions) Joint intervention axes and tilt compositions | 6 | [natural extension](technical-reference/hard-stop-review.md) | the shipped single-axis fits and the MNAR tilt |
| [X85](#x85-typed-study-requests-for-the-risk-ratio-tilt) Typed study requests for the risk-ratio tilt | 6 | natural extension | the shipped `RiskRatioTilt` fit and the shipped typed policy requests |
| [X10](#x10-continuous-dose-msm-with-a-second-mechanism) Continuous-dose MSM with a second mechanism | 6 | source audit | the shipped continuous-dose MSM targeting, missing-outcome arm targeting, and controlled-direct-effect targeting |
| [X95](#x95-dose-response-intervals-below-the-support-floor) Dose-response intervals below the support floor | 6 | no new theory for part (a), a support diagnostic that tracks the interval's error and a registered study at small bandwidths and tail doses; part (b), clustered rows, needs a few-cluster rule for the multiplier band; part (f), a small-sample correction for the band, needs a calibration study; part (e) holds the study route's refused designs and method settings | the shipped `DoseResponseTMLE` and its support report |
| [X98](#x98-score-assessment-compositions) Score assessment compositions | 6 | natural extension for part (a), a joint band over the pairs and a registered study; no new theory for parts (b) and (c); source audit for part (d) | the shipped `assess_score` and its pooled fluctuation |

### Collaborative and doubly robust TMLE

| item | tier | readiness | depends on |
| --- | --- | --- | --- |
| [X58](#x58-per-arm-outcome-adaptive-c-tmle-intervals-with-a-parametric-outcome) Per-arm outcome-adaptive C-TMLE intervals with a parametric outcome | 6 | parts (a) to (d) delivered; open: fold and repeat counts no study measures, fits with no support row, and the stack-failure status | the delivered per-arm parametric stack |
| [X50](#x50-further-dr-tmle-compositions) Further DR-TMLE compositions | 6 | [natural extension](technical-reference/hard-stop-review.md); no new theory for part (d) | the shipped `DRTMLE` |
| [X51](#x51-c-tmle-point-estimates-for-further-targets) C-TMLE point estimates for further targets | 6 | [natural extension](technical-reference/hard-stop-review.md) | the shipped selector and outcome-adaptive paths |
| [X52](#x52-parametric-c-tmle-intervals) Parametric C-TMLE intervals | 6 | [natural extension](technical-reference/hard-stop-review.md) | the shipped selector path; X58 for part (b) |
| [X53](#x53-missing-outcome-cv-tmle-variants) Missing-outcome CV-TMLE variants | 6 | [natural extension](technical-reference/hard-stop-review.md); pending source read for the incremental and tilt axes of part (d) | the shipped stacked missing-outcome contracts |
| [X61](#x61-fold-targeting-and-fold-evaluation) Fold targeting and fold evaluation | 6 | natural extension for parts (a) to (c) | the shipped fold-specific update and fold-evaluated report |
| [X62](#x62-other-dr-tmle-and-c-tmle-compositions) Other DR-TMLE and C-TMLE compositions | 6 | natural extension for parts (a), (c), (d) and (h); no new theory for part (b) | the shipped `DRTMLE` and `CTMLE`; X50 part (c) and X51 part (a) for part (d) |

### Intervals and evidence for shipped estimators

| item | tier | readiness | depends on |
| --- | --- | --- | --- |
| [X54](#x54-small-sample-evidence-for-clustered-intervals-and-boundary-nodes) Small-sample evidence for clustered intervals and boundary nodes | 3 | [no new theory](technical-reference/hard-stop-review.md) | the shipped clustered intervals and `constant_node_plugin` status |
| [X36](#x36-projected-variance-for-adaptiveiptw-with-a-declared-parametric-mechanism) Projected variance for AdaptiveIPTW with a declared parametric mechanism | 6 | natural extension; the base result is van der Laan (2012), WP302, Section 2.1 | the shipped `AdaptiveIPTW` |
| [X55](#x55-bootstrap-extensions) Bootstrap extensions | 6 | [published support](technical-reference/hard-stop-review.md); the book chapter of part (c) is not read | the shipped full-refit bootstrap; a HAL learner for part (b) |

### Sensitivity and refutation

| item | tier | readiness | depends on |
| --- | --- | --- | --- |
| [X82](#x82-refutation-and-sensitivity-checks-for-every-estimator) Refutation and sensitivity checks for every estimator | 6 | exact references for the generated-outcome readings; a registered short study for each other verdict rule | the shipped `refute` and sensitivity catalogs |
| [X65](#x65-sensitivity-analyses-beyond-the-shipped-scope) Sensitivity analyses beyond the shipped scope | 6 | no new theory | the shipped continuous MSM |
| [X66](#x66-simulated-confounding-beyond-x82-part-f) Simulated confounding beyond X82 part F | 6 | natural extension | X82 part F; X57 for part (c); X50, X51 and X62 for part (h); F5 for a continuous fit in part (f) |
| [X87](#x87-marginal-sensitivity-model-bounds-that-need-a-second-sensitivity-parameter) Marginal sensitivity model bounds that need a second sensitivity parameter | 6 | new theory | X82 part H |

### Estimands and designs

| item | tier | readiness | depends on |
| --- | --- | --- | --- |
| [X5](#x5-natural-and-interventional-mediation-effects) Natural and interventional mediation effects | 5 | the static, natural and incremental effects are delivered; open: the compositions their refusals and labels name, the truncation curve and the pending R `medoutcon` and `medshift` comparator runs | the shipped `MediationTMLE` |
| [X2](#x2-replicate-weight-designs) Replicate-weight designs | 5 | [natural extension](technical-reference/natural-extension-verdicts.md); point-treatment and longitudinal parts delivered and their studies registered (rows `T59` and `G67`); open: the R comparisons | the shipped observation weights and cluster variance |
| [X7](#x7-two-phase-and-outcome-dependent-sampling) Two-phase and outcome-dependent sampling | 6 | published support for the shipped designs; each remaining part needs its own identity test or adapter | the shipped two-phase and case-control designs |
| [X63](#x63-missing-data-intermediates-and-designs) Missing data, intermediates and designs | 6 | natural extension for parts (a), (b) and (e); no new theory for parts (c) and (d) | the shipped controlled direct effect and known treatment mechanism |

### Nuisance learners

| item | tier | readiness | depends on |
| --- | --- | --- | --- |
| [X94](#x94-pytorch-training-core-and-deep-ltmle) PyTorch training core and Deep LTMLE | 5 | published support for targeting from a network's initial fit; no theorem that a network meets the rate conditions, so an interval rests on cross-fitting and the stated rate assumption. The package ships no network nuisance learner: part (a), the training core, is accepted on unit tests, part (b) is dropped, part (c)'s study measured the joint fit's interval as conservative, so its fits read experimental, and part (d)'s stacked initial registered with a conservative SE and a bias limit stated (row `G68`). `keep_learners` on the refusing compositions stays open | the shipped [learner library](technical-reference/nuisance-learners.md) and `LTMLE` per-node targeting |
| [X130](#x130-learner-assessment-tools) Learner-assessment tools | 5 | Parts A, B, C and D ship: a published source for subsampling; the drift bound is this item's derivation. Part A3 ships the reassignment plasmode for a point binary treatment; its [registered study](technical-reference/method-evidence/learner-assessment-reassignment.md) licenses its verdicts. The reassignment law for a dose, an observation process and a cluster (A4) is open. Part C's checks over time and Part D's checks on the remaining families have registered studies ([longitudinal](technical-reference/method-evidence/learner-assessment-longitudinal.md), [families](technical-reference/method-evidence/learner-assessment-families.md)); dose-response storage and checks remain (D2) | the shipped `refute` tests and `nuisance_diagnostics`. |
| [X132](#x132-inverse-weight-calibration-and-tested-balance) Inverse-weight calibration and tested balance | 5 | natural extension: a binned moment test of each fitted score's calibration on the inverse-weight scale (van der Laan, Lin, Carone and Luedtke 2025, sec. 2.2) and a test of the weighted SMDs against the null that the fitted score is the propensity. Part A ships for the point family; its [registered study](technical-reference/method-evidence/inverse-weight-calibration.md) licenses the measured rates. Part B ships for the longitudinal families and blip projections; its [registered study](technical-reference/method-evidence/inverse-weight-calibration-longitudinal.md) licenses the rates on `LTMLE` and IPSI fits; Part C's families are built and unit-tested, their study pending, and the designs remain | the shipped `nuisance_diagnostics` calibration family and `covariate_balance` |

### Riesz representers

| item | tier | readiness | depends on |
| --- | --- | --- | --- |
| [R2](#r2-evidence-gated-riesz-catalog-expansion) Evidence-gated Riesz catalog expansion | 4, target by target | source audit for each target | the delivered Riesz engine and a target-specific derivation |

### Scaling and efficiency

| item | tier | readiness | depends on |
| --- | --- | --- | --- |
| [X106](#x106-scaling-and-efficiency-of-the-shipped-tmle-paths) Scaling and efficiency of the shipped TMLE paths | scale | no new theory; each change preserves the analysis or is a separate opt-in option with its own evidence | the shipped estimators, assessments and plots |

### Plots

| item | tier | readiness | depends on |
| --- | --- | --- | --- |
| [X92](#x92-plots-and-visualizations) Plots of a longitudinal fit, and targeting-curve options | 6 | no new theory | the shipped `cleverly.plotting` and targeting curves |

## Future investigations

This grid is the research queue. Each row holds a claim that needs an argument of a new kind. Move
a claim into the main roadmap when published theory supplies that argument, or when the
[Eligibility](#eligibility) rule qualifies it as a natural extension. A missing comparator never
keeps an item here, and a comparator never removes a stop. The
[hard-stop review](technical-reference/hard-stop-review.md) read each earlier row under that rule.
It moved each part that an established method or a natural extension carries to a main-roadmap row.

| kind of missing argument | what it means |
| --- | --- |
| identification | a law or an assumption that identifies the target from the observed data |
| regularity | a pathwise derivative of the target, or a model in which the estimator is regular |
| asymptotic | a limit theorem for the estimator as the package builds it |
| adaptive-optimum inference | a limit law after a data-adaptive selection, or for a target with no fixed limit |
| arbitrary dependence | an argument for a fixed number of dependent units |
| serial dependence | a limit theorem for split-based TMLE under mixing |
| algorithm definition | a published definition of the procedure that the package would implement |
| efficiency | the efficient influence function of a model, and an estimator that attains its bound |

| investigation | kept claim | kind of missing argument | current boundary | details |
| --- | --- | --- | --- | --- |
| Missing-outcome simulated-confounding replay | a replay of the stored estimator when the response or treatment-observation mechanism reads the treatment | identification | outcome-axis cells on recorded outcomes, and treatment-axis cells under a declared response mechanism that reads the covariates only ([X82](#x82-refutation-and-sensitivity-checks-for-every-estimator) part F) | [F12](#f12-missing-outcome-simulated-confounding-replay) |
| Longitudinal simulated-confounding replay | censoring on end-of-study outcomes, and survival outcomes whose treatment is not held from baseline; a time-varying covariate after the first treatment node; a time-varying latent with treatment feedback | identification | one time-fixed latent on uncensored end-of-study fits ([X82](#x82-refutation-and-sensitivity-checks-for-every-estimator) part F), and on survival and competing-risk fits whose treatment is held from baseline, censored or not ([X91](#x91-survival-targets-across-the-estimators) part C) | [F13](#f13-longitudinal-simulated-confounding-replay) |
| Controlled-direct-effect simulated-confounding replay | the treatment axis on a fit with an intermediate | identification | the outcome axis, and an intermediate axis that holds the treatment ([X82](#x82-refutation-and-sensitivity-checks-for-every-estimator) part F) | [F15](#f15-controlled-direct-effect-simulated-confounding-replay) |
| Plug-in omitted-variable confidence limits | confidence limits of the plug-in $E_n[\hat\alpha^2]$ for a learned mechanism other than the admitted set: a declared known mechanism, or a `LogisticRegression` with no penalty or a fixed L2 penalty, bare or after `StandardScaler`, fitted in sample or cross-fitted | regularity | the plug-in bounds, `rv`, `max_bias`, `benchmark()` and `contour()`. The one-sided limits and `rva` open for the [admitted set](technical-reference/validation-methods.md#plug-in-limits-and-the-learner-rule) and refuse for every other learner under `nu2_estimator="plugin"`. `nu2_estimator="doubly_robust"` gives them for any mechanism learner | [F26](#f26-confidence-limits-of-the-plug-in-omitted-variable-bound) |
| Targeted bootstrap inference | full-refit bootstrap consistency with data-adaptive or cross-fitted nuisances; a row-resampling (nonparametric) targeted bootstrap for learners other than HAL | asymptotic | the in-sample point-treatment `TMLE` bootstrap publishes its percentile interval, with a data-adaptive learner too, although the registered study measured only correctly specified nuisances. A cross-fitted point bootstrap publishes its interval labelled experimental, and every `DRTMLE` and `CTMLE` bootstrap prints as a diagnostic. [X55](#x55-bootstrap-extensions) holds the extensions that published support carries | [F2](#f2-targeted-bootstrap-inference) |
| Longitudinal sensitivity-bound estimation | (a) a sample estimate of the bounds of Tan (2025); (b) its interval; (c) an omitted-variable bound or an E-value on a longitudinal fit; (d) a censoring-node missingness tilt | (a) asymptotic; (b) regularity; (c) and (d) identification | no sensitivity bound on a longitudinal fit | [F16](#f16-longitudinal-sensitivity-bound-estimation) |
| Other refused C-TMLE and DR-TMLE compositions | C-TMLE ATT, ATC, incremental, modified treatment policies, the risk-ratio tilt, controlled direct effects, continuous doses and longitudinal functionals; DR-TMLE ATT, ATC, modified treatment policies, the risk-ratio tilt, incremental, controlled direct effects, longitudinal functionals, continuous doses, a partial guard with missing outcomes, fold targeting and fold evaluation, and a conditional contrast's projection on the log ratio, with the bivariate reduction, or with an interval under an estimated treatment mechanism; DR-TMLE combined with C-TMLE; a C-TMLE projection by a selector path or the shared design | regularity for the C-TMLE targets; asymptotic for the DR-TMLE targets | named pre-fit refusals. [X50](#x50-further-dr-tmle-compositions) and [X51](#x51-c-tmle-point-estimates-for-further-targets) hold the compositions that moved, and [X62](#x62-other-dr-tmle-and-c-tmle-compositions) holds the others | [F5](#f5-other-refused-c-tmle-and-dr-tmle-compositions) |
| Selector-path C-TMLE inference | inference after the shipped stopping-index selection; a fold-specific selection under `cv_evaluation=True` or `targeting_scheme="fold"` | adaptive-optimum inference | point estimates and path diagnostics. The greedy, ordered, discrete, lasso and learners paths refuse `ci`, `pvalue` and `std_error`, except a `discrete` fit whose one declared candidate is the full adjustment set and a `learners` fit with an empty declared list. [X52](#x52-parametric-c-tmle-intervals) holds one declared partial candidate with parametric learners | [F18](#f18-selector-path-c-tmle-inference) |
| Outcome-adaptive C-TMLE generated-design inference | a flexible outcome learner; a nonparametric shared multinomial design; the cross-fitted construction; the fold average and a fold-specific update; local uniformity over the nonparametric model | asymptotic; regularity for the shared design | point estimates only, under the `generated_design_plugin` status. The per-arm study measured the diagnostic 8 to 24 percent too small ([the applied revert](technical-reference/collaborative-tmle.md#the-applied-revert)). [X58](#x58-per-arm-outcome-adaptive-c-tmle-intervals-with-a-parametric-outcome) holds the per-arm cells with a parametric outcome, and [X52](#x52-parametric-c-tmle-intervals) holds the shared and composite parametric cells | [F19](#f19-outcome-adaptive-c-tmle-generated-design-inference) |
| Other missing-outcome CV-TMLE variants | a cross-fitted `DRTMLE` with `delta=` or a missing treatment, which would need the foldwise slabs of the composite and of the randomized missing-outcome reductions | asymptotic | the in-sample composite `DRTMLE`. [X53](#x53-missing-outcome-cv-tmle-variants) holds the `TMLE` variants | [F21](#f21-other-missing-outcome-cv-tmle-variants) |
| Grouped cross-fitting beyond point-treatment TMLE | clustered C-TMLE intervals beyond the parametric cells of X52 | asymptotic | C-TMLE selectors and outcome-adaptive strategies refuse `id=`. [X51](#x51-c-tmle-point-estimates-for-further-targets) holds the clustered point estimates | [F22](#f22-grouped-cross-fitting-beyond-point-treatment-tmle) |
| Time-respecting cross-fitting | blocked-temporal and rolling-origin folds for a dependent calendar series | serial dependence | iid and grouped cross-fitting only | [F7](#f7-time-respecting-cross-fitting) |
| Learned-policy value outside the published conditions | an interval at an exceptional law; the full-refit bootstrap; a continuous treatment; a fold-evaluated `DRTMLE` learned rule; `CTMLE` with `learned_rule=`; a learned rule with missing outcomes or a missing treatment; an E-value for a learned-rule contrast | adaptive-optimum inference; asymptotic; regularity | `LearnedRuleValue` fits the fold-evaluated CV-TMLE of [learned rules](technical-reference/point-treatment-tmle.md#learned-rules) under the limiting-rule condition. Its boundary study measures under-coverage at an exceptional law. [X11](#x11-learned-policy-follow-ups) holds the compositions that moved | [F27](#f27-learned-policy-value-outside-the-published-conditions) |
| Inference at a boundary node estimate | an interval in the rare-event local regime, where the node hazard shrinks with $n$; an interval for a fit outside the reach of the node-variance supplement | asymptotic | an `LTMLE` fit inside the reach adds the node-variance supplement. Any other fit keeps the point estimate under the `constant_node_plugin` status. [X54](#x54-small-sample-evidence-for-clustered-intervals-and-boundary-nodes) holds the measurement at a fixed law | [F31](#f31-inference-at-a-boundary-node-estimate) |
| Inference after quantile ratio trimming | an interval for a longitudinal TMLE whose per-node density ratios are trimmed at a fixed quantile, or a trim level that tends to 1 at stated rates, with its coverage | `LTMLE(ratio_trim=q)` reports the point estimate. A fit whose trim moves a positive ratio takes the `trimmed_ratio_plugin` status and reports the plug-in diagnostic only. `ratio_trim=None` keeps the untrimmed fit and its interval | [F30](#f30-inference-after-quantile-ratio-trimming) |
| Finite-sample limits of clustered intervals | an interval below 4 clusters; coverage when a kind of cluster is too rare to be drawn | arbitrary dependence; asymptotic | `few_cluster_plugin` from 3 effective clusters up to one below the fit's floor, which shows a labelled $t$ interval on $\max(K_{df}-2,1)$ degrees of freedom. A measured family's floor holds for its measured contrast and its arm-mean floor for its two arm means, and every other measured estimate reads its own floor under `few_cluster_estimand_plugin`. `no_cluster_variance_plugin` below 3, and `few_deciding_units_plugin` for one `StructuralNestedMean` estimate that fewer than 3 clusters decide. [X54](#x54-small-sample-evidence-for-clustered-intervals-and-boundary-nodes) holds the cells for the other estimates | [F28](#f28-finite-sample-limits-of-clustered-intervals) |
| The `ctmleGlmnet` type-2 path | a type-2 candidate sequence and its fluctuation | algorithm definition. No published source defines the type-2 sequence, and the R code disagrees with itself | `strategy="lasso"` runs the C-TMLE1 construction only, and no keyword selects a type-2 path | [F29](#f29-the-ctmleglmnet-type-2-path) |
| Fold policies that read the treatment or the outcome | outer folds stratified on the treatment or the outcome | asymptotic | unstratified folds, `stratify_by="none"`, which is the default. A split that reads $A$ or $Y$ refuses before any learner | [F32](#f32-fold-policies-that-read-the-treatment-or-the-outcome) |
| Other intervention and design compositions | the composite missing-treatment indicator with a controlled direct effect; an `IPSI` plan with a modified-policy or risk-ratio-tilt node; an MSM weight from a learned mechanism; collaborative or cross-validated cumulative-bound selection for `LTMLE` | identification; regularity; adaptive-optimum inference | named pre-fit refusals. [X63](#x63-missing-data-intermediates-and-designs) and [X64](#x64-intervention-and-policy-declarations) hold the declarations that a natural extension carries | [F33](#f33-other-intervention-and-design-compositions) |
| E-values beyond the total-population arm contrast | the ATT and ATC E-value on a binomial outcome; the E-value of a regime, policy or incremental contrast, with the derived risk ratio off the arm axis | identification | E-values of total-population arm contrasts, of a controlled direct effect, and the standardized ATT and ATC E-value on a gaussian outcome | [F34](#f34-e-values-beyond-the-total-population-arm-contrast) |
| Unsmoothed dose-response curve | an interval for the curve $\theta(a_0) = E\{\bar Q(a_0, W)\}$ at a fixed dose of a continuous treatment, by an undersmoothed or adaptively smoothed CV-TMLE with an estimated treatment density, and a band over a continuum of doses | adaptive-optimum inference; asymptotic | `DoseResponseTMLE` reports the kernel-smoothed curve at declared bandwidths, with pointwise intervals and a band over the declared pairs | [F39](#f39-unsmoothed-dose-response-curve) |
| Adaptive TMLE for a trial with external data | an interval for the trial effect itself rather than its working-model projection; a treatment with more than two levels; a ratio scale; use of the trial's known randomization probability | adaptive-optimum inference for the interval; regularity for the next two; efficiency for the known probability | `AdaptiveTMLEMethod` reports the projection interval under the `working_model_projection` status, for a binary treatment on the difference scale. Every other treatment and scale refuses before any learner | [F40](#f40-adaptive-tmle-the-oracle-approximation-condition-and-the-underived-scope) |
| Intervals for a constant arm cell or an estimate on its bound | an interval for a mean of a yes/no outcome whose treatment arm holds one observed outcome value in its stratum, or whose estimate lies on its bound, for an estimate whose targeting step has no finite solution, and for every contrast that reads one | asymptotic | the point estimate stands under the `constant_arm_cell_plugin`, `separated_score_plugin` or `out_of_range_plugin` status, with no interval, p-value or band ([small-sample scale](technical-reference/inference.md#small-sample-scale)) | [F41](#f41-intervals-for-a-constant-arm-cell-or-an-estimate-on-its-bound) |
| EP learner theory | an interval for the EP curve, pointwise or over a range; the EP curve with a sieve size chosen by cross-validation; a declared final learner on the curve, on either scale; the value of the optimal rule from an EP rule with a declared final learner | asymptotic; adaptive-optimum inference for the CV size and the optimal value | the EP curve reports points with no interval. A declared schedule reads supported where `ep-cate` (continuous outcomes, difference scale), `ep-outcome-types` (binary outcomes, difference scale) and `ep-crr` (binary outcomes, log ratio) measured it; the log ratio on a continuous outcome reads experimental. A declared model at a fixed size on the difference scale reads supported on a binary outcome, where `ep-cate` measured it, and on a continuous one, where `ep-outcome-types` measured it. A CV-chosen size and a declared final learner read experimental. The EP rule's learned value reads experimental, as every learned rule's value does. The optimal value keeps its interval, always labelled experimental | [F42](#f42-ep-learner-theory) |
| Mediation with a non-binary intermediate confounder | an interventional direct or indirect effect whose mediator-outcome confounder `Z` takes more than two values | algorithm definition | `MediatedTreatment` refuses a confounder with more than two values before any learner | [F43](#f43-mediation-with-a-non-binary-intermediate-confounder) |
| Inverse-propensity arm intervals below the support floor | an interval for a `TMLE` arm mean or contrast whose arm-variance count is below `ARM_SUPPORT_FLOOR` (20 cross-fitted, 160 in sample), and a validated interval for the clustered ATT | asymptotic | the leverage-corrected interval of [Arm leverage correction](technical-reference/inference.md#arm-leverage-correction), shown under the `sparse_arm_plugin` status below the floor. The clustered ATT stays experimental | [F44](#f44-inverse-propensity-arm-intervals-below-the-support-floor) |
| A softer hold at the arm count floor | a rule for the degrees of freedom of independent rows that does not jump where one row holds half of an arm's variance share | asymptotic | the interval at 5 degrees of freedom and a factor of 3 for that arm, shown under the `sparse_arm_plugin` status | [F45](#f45-a-softer-hold-at-the-arm-count-floor) |
| Inference for histories that no unit has | an interval for a longitudinal policy estimate whose policy uses treatment histories that no unit following the plan has | identification | the point estimate, with the interval withheld under `unseen_history_plugin` where an error of one outcome standard deviation there could move it by half its standard error | [F46](#f46-inference-for-histories-that-no-unit-has) |
| Cross-fitted intervals at 500 rows | an interval of the first-visit coefficient of a `BlipProjection` that covers at 500 rows, and `LTMLE` and `SequentialDR` intervals there that are not too wide | asymptotic | the shipped interval at five folds or more. The [two-fold study](technical-reference/cv-tmle.md#one-split-of-two-folds) measured it | [F47](#f47-cross-fitted-intervals-at-500-rows) |

## Eligibility

`cleverly` accepts established methods and natural extensions of established theory. Published
support or a natural extension supplies the theory. An acceptable comparison with an existing
implementation can then supply acceptance evidence for the claims it covers.

A natural extension
is a bounded adaptation of known results. It needs a written statement of its target,
assumptions, estimating equations, and inference. It does not need a separate published theorem
for each composition. When the remaining work is such an adaptation, implement it.

Theory and comparators are separate questions.
[Theory and comparators](architecture-invariants.md#theory-and-comparators) is the repository
standard for both. The absence of a comparator, exact or related, never blocks an item. Missing
fundamental theory blocks the affected claim when a natural extension of established results
cannot supply it. Defer that method, configuration, or inference claim, and keep every unrelated
supported capability. Parity and related comparisons do not excuse a known defect or a misleading
uncertainty estimate.

### Three acceptance routes

| route | sufficient justification | required evidence |
| --- | --- | --- |
| established method | a published method covers the target and the proposed estimator | an assumption map, implementation checks, and scoped statistical validation |
| acceptable implementation comparison | a credible reference gives informative evidence for a method that the first or the third route already covers in theory | the documented target and algorithm differences, a reproducible reference, justified comparison metrics, and independent checks of each claim the comparison does not cover |
| natural extension | existing results extend through routine finite-dimensional or algebraic arguments | a short derivation of the changed terms, explicit assumptions, and tests that expose the change |

A natural extension satisfies every condition in the table below. The
[natural-extension verdicts](technical-reference/natural-extension-verdicts.md) record earlier
readings under this rule.

| condition | what it requires |
| --- | --- |
| a published base | the extension starts from one published result, and it cites that result's exact locator |
| an established argument | each step reuses the base result's own argument, or a standard result. The next table lists the standard results |
| no new fundamental argument | no step needs a new identification, regularity, or asymptotic argument, and no source records a step as open or as a defect |
| inherited conditions | the remainder and rate conditions carry over from the base result, and the contract states each one |
| a written record | the item's contract states the base result, each step, and the argument that carries it |
| its own evidence | each step that can vanish at the truth has a nonzero witness. An interval or another repeated-sampling claim also needs a registered study |

Each step below counts as an established argument. A step of this kind needs no further source.

| standard step | what it carries |
| --- | --- |
| linearity | a sum, a difference or a fixed linear functional of asymptotically linear estimates, such as a contrast, an attributable risk or a restricted mean |
| the delta method | a smooth function of a fixed number of estimates, such as a ratio, a fraction or a transform |
| a fixed-dimension stack | estimates that are each asymptotically linear on the same rows, stacked by Cramér–Wold, with their joint covariance from the stacked curves |
| the chain rule for influence functions | a composition of differentiable functionals, including a known weight or a known design |
| an indicator reduction | a binary-treatment result applied to $1\{A = a\}$ for one arm, or to a composite indicator such as $\Delta \cdot 1\{A = a\}$, when identification holds for that indicator |
| a finite partition | a marginal result applied inside each of a fixed number of baseline strata, then stacked |
| a finite categorical sum | a result for one category applied to each of a fixed number of categories, and summed with known weights that do not depend on the law. At one node, the weights can be known functions of the history at that node, such as a known stochastic policy. Over several nodes the step applies inside each node of the sequential regression, and the chain rule carries the composition |
| a fixed full-rank projection | a fixed working model, with known projection weights, projected over a fixed finite set of jointly asymptotically linear estimates, such as an MSM over declared policies. The derivative of the projection equation is nonsingular at the truth. Estimated projection weights add a derivative term and are outside this step |
| a cluster as the unit | an iid result applied to independent clusters as the sampling units, with cluster-summed curves |
| a stacked estimating equation | a smooth finite-dimensional nuisance whose score is stacked with the target equation, as Saul and Hudgens (2020) describe |

Each adaptation explains why its assumptions and its remainder still apply. Apply the conditions
to reach a verdict, not to find a reason to wait. When every step is in the table above, the
burden falls on an objection: a source that records the step as open or as a defect, or a required
argument of a new kind. Without such an objection, the extension qualifies. A reading that
rejected an extension before this rule is open to a new reading under it.

An extension that fails one condition is new theory. It stays in the future investigations grid.
These examples fail:

| example | why it fails |
| --- | --- |
| inference after a data-adaptive selection step, such as an adaptively selected policy | no established argument carries the selection |
| a fluctuation fitted on each fold's training rows in place of a pooled one | the update reuses the rows that fit the initial nuisances, so the held-out influence function is not mean zero. Upstream `lmtp` commit `9996b04` records this as a bug |
| a growing target dimension | it needs a limit theorem of a new kind |
| arbitrary dependence between units | no independent-unit or independent-cluster argument applies |
| the mean outcome when every unit takes one fixed value of a continuous treatment, in a nonparametric model | the target is not pathwise differentiable, so regular root-n inference does not carry over |

No route accepts an influence function that omits a required term. An intervention law that
depends on the observed law, such as a propensity tilt, adds a derivative term. A comparator that
omits the term cannot justify its omission.

When a proposed algorithm needs new fundamental work, use an existing covered estimator of the same
target where one exists.

### Comparisons

An exact comparator is useful when one exists. Neither an exact nor a related comparator is an
eligibility requirement or a universal release gate. Do not defer a capability only because no
library implements the identical target, algorithm, fold construction, or composition. Use the
strongest feasible comparison and state its scope. A comparison is acceptance evidence for the
claims it covers. The evidence pages label each claim that rests on a comparison as
comparator-backed.

A planned comparator run that has not finished does not block a method either. The method ships
when its Python studies pass with their expected properties. Until the run finishes, the evidence
names the property studies and carries the label "comparator runs pending". A later change registers the
comparator results and fixes each defect that they show.

| comparison | appropriate use | claim it supports |
| --- | --- | --- |
| matching implementation | the same target, and an aligned algorithm and settings | numerical parity within declared tolerances |
| different estimator of a shared target | TMLE, SDR, IPW, or g-computation under aligned causal assumptions | target recovery, and comparative bias, coverage, efficiency, or stability |
| related target or component | an overlapping binary case, a categorical reduction, a density-ratio component, or a projection | evidence for the shared component or reduction. Checks of the extension supplement it |

Differences in learners, targeting, trimming, normalization, or finite-sample construction can be
acceptable. Document their consequences, and choose metrics that suit the comparison. Agreement on
a related target does not establish the full target. Validate the uncovered part through a written
adaptation and independent calculations or studies. Reject a comparison whose differences make
the claimed conclusion uninformative.

A comparator's bug remains a bug when `cleverly` reproduces it. Where code and paper disagree, the published derivation governs, and the discrepancy becomes a
nonzero regression or mutation test.

Record the comparator's source revision when one is available. That record identifies what ran.
It does not require an exact comparator method.

### Classify the analysis and its inference

| status | meaning | public behavior |
| --- | --- | --- |
| supported | an acceptance route and its scoped evidence are complete | normal availability, with stated assumptions and coverage limits |
| experimental | the target is justified, but an algorithm or inference extension has unresolved evidence | no opt-in. The package returns the estimate and, where it can compute one, the interval, and each carries the label with its reason. An interval with no computable plug-in curve is withheld |
| unavailable | the implementation is absent, the request is invalid, or a known defect makes the claimed analysis unreliable | a refusal before fitting where possible, which names the reason and an available alternative |

A supported point estimate does not make its confidence interval supported. Track support by the
combination of target, estimator, outcome, weighting, splitting, and inference. A configuration that
passed does not certify another configuration of the same method. The package reports the
`experimental` label on every estimate, and the support rows of `cleverly._support_rows` decide
it.

The readiness labels rate method support, not programming effort:

- **published support**: a paper derives the method and inference claim;
- **natural extension**: a published base and the standard steps above carry the method and
  inference claim;
- **no new theory**: the item reuses shipped estimators and adds no statistical claim;
- **source audit**: a published paper appears to cover it, but the exact construction must be
  matched and discrepancies resolved before implementation;
- **waiting on published theory**: related methods exist, but the requested composition or
  inference claim needs a new identification, regularity, or asymptotic argument that no bounded
  extension supplies; it belongs only in the future investigations grid; and
- **pending source read**: the governing result is identified but has not been read first-hand
  into this package's contract.

## Definition of done

An item is complete only when all applicable conditions hold:

- the estimand is registered and covered in both directions by the oracle and evidence gates in
  `tests/unit/test_registry.py`, with an [evidence](technical-reference/evidence.md) row naming
  which instruments check its influence curve and which mistakes none can see;
- every well-posed composition still refused has a pre-fit test pinning the refusal and message;
- signs, masks, guards, and counterfactual blocks that can vanish at truth have a nonzero witness
  or deliberate-mutation control in addition to exact-law checks;
- cross-module changes satisfy [the architecture invariants](architecture-invariants.md);
- reader-facing behavior, methodology, references, and evidence are updated without
  presenting a proposal as a release claim, and the
  [docs check](development/pull-requests.md#bring-the-docs-up-to-date) passes; and
- every relevant check has run locally and GitHub Actions is green. CI is the final merge signal,
  not a substitute for the local validation record.

### Validate the claim that a release makes

Each released configuration has a support row and an evidence status that matches its output.
Declare the supported configuration cells first, then choose the studies that cover them. Reuse
existing evidence for unchanged components, and add checks for each changed construction.

| check | purpose |
| --- | --- |
| an exact finite-law or analytic continuous-law calculation | verifies the intended functional independently of the estimator |
| influence-function derivative and remainder checks | verify the changed derivative terms and the stated robustness conditions |
| nonzero updates and deliberate mutations | detect mistakes that vanish under oracle nuisances |
| acceptable comparator runs | establish parity where appropriate, or give informative component and statistical comparisons with documented differences |
| end-to-end learned-nuisance studies | evaluate the user pipeline, not only supplied oracle predictions |
| repeated sampling | measures bias, coverage, SE calibration, and behavior under weak support |
| executable applied examples | verify the public workflow, messages, assumptions, and result persistence |

When no comparator exists, the functional, derivative, mutation, and statistical checks carry the
claim, as [Theory and comparators](architecture-invariants.md#theory-and-comparators) states.
Record comparator commits, dependencies, learner settings, supplied predictions, trimming, and
variance conventions. Numerical parity and statistical performance are separate claims. When a
study compares oracle mechanisms, add learned-mechanism evidence before a production-readiness
claim. Keep historical results and preset margins, and publish failed or inconclusive results
under the [red-cell rule](development/method-benchmarking.md#red-cells).

## Reading a gap correctly

Not every absence is missing package functionality. The five reason codes in
[How to read a refusal](technical-reference/scope-and-refusals.md#how-to-read-a-refusal)
separate an `implementation_gap` and an `inference_gap` from an `invalid_declaration`, a
`different_estimand`, and an `api_redirection`. Only the first two belong on this roadmap.
Each `implementation_gap` refusal names the item that tracks it.
`tests/unit/test_refusal_codes.py` checks each one in the source and in each module-level record.

## Red-cell owners

Each red cell in the [red-cell ledger](technical-reference/method-evidence/red-cells.md) names its
owner by an `id` in the table below. `tests/studies/evidence/red_cells.py` reads this table.
`tests/unit/test_red_cell_ledger.py` fails on four states: a red row with no owner, an owner with
no red row, an owner that the `id` column does not list, and a red row in a `gated` study.

Every red verdict is diagnosed first. A genuine problem (an algorithm defect, an inconsistent
estimator, or a test or design bug) is fixed, and the study re-runs under a fresh declaration that
states the change. A red cell with no defect stays red under `reporting` at its registered budget
and margin, with an owner row below. No change may make a test less meaningful or easier to pass:
moving a margin, adding replications to cross a bound, weakening the law, dropping or relabelling a
cell, or substituting an oracle. The
[red-cell rule](development/method-benchmarking.md#red-cells) gives the full text.

The `RM18-` owners hold the cells that went red when sixteen registered studies moved to
unstratified folds and bounded laws, and five longitudinal studies moved to the pooled update. A
declared diagnostic read each cell once. Each diagnostic directory and its
`tests/unit/test_rm18_*` test rebuild the reading from the committed rows. No reading names a
defect in `cleverly`.

The former owner `RM18-comparator-density` held the paired `ate_policy[+0.25 vs natural course]`
row of `shift-policies`. Its calibration leg failed with a 99% upper endpoint of 0.064762 against
a margin of 0.05, and design CD read the excess as `cleverly density representation`: the binned
density, not targeting or the comparator. Fix-9's conditional density closes that leg.
On the regenerated rows the excess bound is 0.012462 (resolution 0.009881) and the row reads
`equivalent`. Rerun on those rows, design CD reads `unresolved`: the binned fit's mean reported
standard error now departs from the exact efficiency bound by 0.0005 of it, where it departed by
0.0724, so its difference from `lmtp` covers 0 and leaves nothing to attribute.
[`tests/diagnostics/rm18_comparator_density/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/rm18_comparator_density)
keeps the design as a record.

The `strata-boundary-mean` and `band-finite-sample` owners record joint-coverage and calibration
cells that a declared oracle-band diagnostic read as finite-sample.
`tests/unit/test_band_shortfall_reading.py` rebuilds each reading from the committed rows. Like
the `RM18-` owners, they are standing records of a reading. They gate no release.

The `X20-bootstrap` owner holds the bootstrap kinds that stay diagnostic. It gates no release either.

The `adaptive-iptw-flexible-learner` owner holds the three red rows of the `adaptive-iptw` gate
study. The study publishes under `reporting`. The owner is a standing record of a reading declared
before the run. The `adaptive-iptw-finite-sample` and `adaptive-iptw-composite-l3` owners closed on
2026-11-29, when the study, regenerated at its family-wise sizes, passed every cell they held
([study page](technical-reference/method-evidence/adaptive-iptw.md#red-cells-of-this-study)).

The `X94-stack-conservative-se` and `X94-stack-learner-remainder` owners hold the red rows of
the `deep-ltmle-stack` study of the stacked Deep LTMLE initial, `LTMLE(joint_initial="stack")`.
The study publishes under `reporting`, and both readings were declared before the run. The
conservative standard error at the always-treat risks comes from the estimated mechanism, and the
bias of the five-step ATE comes from the network the stack selects. Neither is a defect in the
construction: the arm that declares the true mechanism passes every calibration and bias row. Each
owner is a standing record of a reading, and neither gates a release.

The `X41-negative-control` owner holds the three `misspecification_control` cells of the
`sequential-baselines` study. They are a declared negative control and not a defect. On law `X`
every main-terms `GLM` is wrong, so the rule must fail. No work is owed.

The `F4-calibration-draws` owner holds one calibration cell that reads one draw set of the
multi-arm missing-outcome DR-TMLE study. It is a standing record of a reading, and it gates no
release.

The `composite-high-arm` owner holds the `ey[high]` truth row of both implementations in the
composite missing-data study. It is a standing record of a reading, and it gates no release.

The `X121-learned-density-finite-sample` owner holds the in-sample learned `+1.0` contrast of
`point-shift-learned-density`. The exact density fitted in sample on the same draws is close to
calibrated, and so is the learned density cross-fitted, so the shortfall appears only when the
density is learned and read on the same rows. It is a standing record of a reading, and it
gates no release.

The `X16-plugin-variance` owner holds the `binary_lasso` coverage row of the C-TMLE
candidate-sequence study. Plain TMLE shares its shortfall on the same samples. It is a standing
record of a reading, and it gates no release.

The `X54-supplement-width` owner holds the primary rows of `boundary-node-ltmle` whose standard
error is declared, before the run, to sit above the sanity band because the boundary-node
supplement is a one-sided bound. It covers only the SE-ratio leg, and in the registered run it
holds that leg of the always risk and the contrast. It is a standing record of a reading, and it
gates no release. The study also declared a conditional owner for its `risk[never]` coverage leg,
as F31's rare-event limit; that leg passed, so the owner was not needed and holds no row here.

The `X54-cluster-floor` owner holds the red cells of the three few-cluster floor studies,
`few-cluster-floor-tmle`, `few-cluster-floor-cross-fitted-ltmle` and `few-cluster-floor-stacked`,
declared before their runs.
Below a family's floor a red positive cell reads as availability (withheld and lost draws) or as
a finite-sample miss. A red IID control reads as control power: it cannot show the cluster
effect at that count, its positive reports wide standard errors, or too few intervals are shown
to read it. A red part (c) candidate cell reads as a candidate that is not non-inferior there. A
red at or above an anchor is a defect suspect until a recorded diagnosis finds no defect and the
cell agrees with the committed study's cell at that count. A red at a count no committed cell
measures (15 or 39, or a five-covariate cell) sends its family to a redeclaration, with the floor
at the anchor.

The below-floor readings also hold a primary's truth rows below their estimand's
floor: the family floor for the measured contrast, and its own entry for every other estimate. In the
registered runs the owner holds 59 property cells of `few-cluster-floor-tmle` and 12 of
`few-cluster-floor-stacked`, all below the floors the package ships or part (c) comparisons. It is a
standing record of a reading, and it gates no release.

The `X54-estimand-floor` owner holds the red cells of the two arm-mean floor studies,
`few-cluster-arm-means` and `few-cluster-arm-means-cross-fitted-ltmle`, declared before their runs
(X54 part (k)). It also holds every red cell of `few-cluster-point-estimands`, by estimate kind and fit
family, those of `few-cluster-longitudinal-msm`, and those of
`few-cluster-longitudinal-designs` except the reds of the two measured always-against-never
contrasts, which `X54-cluster-floor` holds.

Below a family's arm-mean floor a red positive reads as availability or as a finite-sample miss, and
a red IID control as control power, as under `X54-cluster-floor`. On the two ATE laws the untreated arm carries almost no cluster dependence, so an IID control there whose
only failing condition is the paired ratio reads `control unpowered by law` at any count. A red
transfer check, the ATE at the default truncation, reads below floor when it lies below its
family's shipped contrast floor. At or above it, a red that agrees with the committed cell it is
compared with reads `finite-sample (plug-in sizing)`, and any other is a defect suspect.

In the latest reruns the owner holds 123 cells of `few-cluster-arm-means` (38 below a floor, 80
unpowered controls and 5 transfer checks) and 2 of `few-cluster-arm-means-cross-fitted-ltmle`. It
is a standing record of a reading, and it gates no release.

The `X54-training-floor` owner holds the positive cells of `few-cluster-fold-variance` that fall
below their configuration's training floor, declared before the run. It covers only their
coverage band and G1 legs, under one of two readings. A red below the predicted floor reads as the
training-floor limit the pilot showed. A red at or above it, or a red count above a passing count,
reads as a finite-sample miss.

In the first registered run it held the three cells at 2 training
clusters under the training-floor reading, with both floors at 4, and
`MINIMUM_FOLD_TRAINING_CLUSTERS` ships them. Those cells passed at release 0.2.12, where the intervals
were too wide, and are red again under the clustered rule that replaced it. The owner holds the two
`equal10` cells, and `X313-fitted-propensity-floor` holds the third. Neither gates a release.

The `X335-rare-arm-withheld` and `X335-adaptive-long-se` owners hold the two red cells of the
[learned-regimen covariance study](technical-reference/method-evidence/learned-regimen-fold-covariance.md).
Both were forecast and declared before the run. Neither gates a release.

The `mtp-point-calibration` owner holds one calibration cell of the point modified-treatment-policy
study. Its standard error is conservative, and the diagnosis finds no defect.

The `mtp-pricing-calibration` owner holds the truth rows of the price study that read a standard
error below the empirical spread at a finite size. The diagnosis finds no defect: the rows sit far
below twice the tail size of their quantity. The `X40-sdr-heavy-ratios` owner holds the `SDR` cell
of the boundaries study, whose standard error runs short at n = 4,000. The heavy-weight fix closed both owners on
2026-11-14 with `variance="policy_weighted"`, which the
[`mtp-policy-variance`](technical-reference/method-evidence/mtp-policy-variance.md) study licenses
on these configurations. The two owner entries retain the measurements at closure.
The [new policy study](technical-reference/method-evidence/mtp-policy-variance.md#reported-intervals-for-policy-contrasts)
finds that the reported five-visit contrast intervals are far too long.
The default Wald interval is unchanged, so its red cells stay published as
standing records that gate no release, and the package labels the five-node default interval
experimental. The `mtp-pricing-learned-density` owner holds the learned-density cells of
`mtp-pricing` at two and three nodes, whose standard error is conservative.

The `X19-competing-calibration` owner holds one calibration cell of the IPSI dropout study. Its
standard error is conservative, and the diagnosis finds no defect.

The `mtp-longitudinal-limits` owner holds one cell of the longitudinal modified-treatment-policy
study whose diagnosis finds no defect: a finite-sample calibration cell. The
`X337-overfitting-control` owner holds the overfitting pair of that study, whose in-sample control
lost its power when targeting began to resolve its floor from the outcome.

The `X39-below-tail-size` owner holds every Wald row or cell that was run at an $n$ below twice
the tail size of its quantity and missed its floor. It holds one Wald truth row of the
`long-horizon-sdr` study and one coverage cell of the `longitudinal-sdr` study. Each keeps its
verdict and stays published red under `reporting`. A gated claim for its quantity can only be a
row or cell at an $n$ of at least twice the tail size; the SDR cell has one, and the long-horizon
row closes when one passes.

The `X45-finite-sample` owner holds one calibration cell of the `parametric-gformula` study.
The study declares the reading before its run, and the diagnosis finds no defect in
`ParametricGFormula`.

The `X26-plugin-finite-sample`, `X26-plugin-conservative` and `X26-refusal-limited` owners were
declared before the run of the `omitted-variable-bound-plugin-se` study. A red cell of that study
takes one of them only under the declared rules of its
[red-cell policy](technical-reference/method-evidence/omitted-variable-bound-plugin-standard-error.md#red-cell-policy).
The committed run left four red cells. `X26-refusal-limited` holds the lower bounds of the ATE and the
ATT. The policy classifies the lower unbalanced ATC bound as refusal-limited and the upper bound
as conservative. Both stay red as a known limit of the calibrated variance under
`X315-calibrated-variance`.
`X26-plugin-conservative` and `X26-plugin-finite-sample` hold no cell.

The `X8-logit-small-stratum` and `X8-identity-small-stratum` owners hold cells of the two
stratified MSM studies in their smallest stratum. Each is a standing record of a reading, and
neither gates a release. The `X8-drtmle-one-sided-bias` and `X8-drtmle-small-stratum`
owners do the same for the stratified DR-TMLE study.

The `F3-normal-reference` owner holds committed rows under an interval the shipped default has
since replaced: the identity interval of a stratified mean near its bound, and the
[small-sample Wald study](technical-reference/method-evidence/small-sample-wald-intervals.md)'s
cells that refuted its rule for bounded differences and for skewed continuous outcomes. The
[asymmetric Wald study](technical-reference/method-evidence/asymmetric-wald-intervals.md)
measured the replacements, which closed the former owners `F3-difference-near-bound` and
`F3-skewed-continuous`. The owner is a standing record, and it gates no release.

| id | work | acceptance |
| --- | --- | --- |
| `F18` | an inference result for the shipped selector path | an influence curve derived after the stopping-index selection, and a registered study whose `selector_necessity` and `type_i_error` cells pass their existing margins at their existing budgets. The multi-arm `interval_calibration/correctly_specified` cell must also pass its band, because its standard-error ratio interval, 0.8987 to 0.9862, measures the fixed-candidate covariance that F18 replaces |
| `F19` | an inference result for the generated design, the red cells of `ctmle-oat-per-arm`, and the short-SE truth rows and ladder rungs of `ctmle-oat-per-arm-strata-missing` | a published result, or an Eligibility-qualifying natural extension, that establishes whether the ordinary adaptive-propensity curve suffices for the cross-fitted shared-multinomial joint target. For the per-arm design, a curve that adds the generated-design term $c^\top \mathrm{IF}_\beta$, with $c = E[(1 - g_0 / G)\, \partial \bar Q / \partial \beta]$, or a source that removes it. Implement any contribution the result requires, then register covariance and coverage evidence at declared budgets. The per-arm revert cells must pass their declared bands under a fresh declaration. [X58](#x58-per-arm-outcome-adaptive-c-tmle-intervals-with-a-parametric-outcome) plans the per-arm part for the configurations that its support predicate admits. The committed red cells keep their verdicts and stay owned here. The `generated_design` pair stays a reporting diagnostic, and acceptance does not require a negative standard-error deficit |
| `F27` | an interval for the fold-average learned-rule value outside the published conditions | [F27](#f27-learned-policy-value-outside-the-published-conditions) gives the acceptance for each request. The `exceptional` row needs a published result. The `weak_blip` row is a finite-sample limit at n = 2,000 inside condition C3 |
| `RM18-fixed-weights` | the `interval_calibration/static__correctly_specified` cell of `weighted-ltmle-crossfit` (coverage 0.9278 to 0.9529, SE ratio 0.9430 to 1.0203) | reading `finite-sample, contracting` ([`tests/diagnostics/rm18_fixed_weights/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/rm18_fixed_weights)). The paired `ey_regimen[never]` row left this owner in Fix-7 part C: with `lmtp`'s rows on the Hájek standard error it reads `equivalent`, coverage difference bound -0.0125 against -0.025. The pooled update applies the weighted targeting equation, so the reading is no reason to revert it. A result for complex surveys, estimated or calibrated weights, clustering or other longitudinal weight laws is still open. Karim (2026), arXiv:2606.30918v2, is adjacent point-treatment survey theory, and it does not cover this construction |
| `RM18-boundary` | cells at a finite-budget boundary: `root_n_and_efficiency/n_500` of `canonical-multi-arm-ctmle-selector`; `double_robust_contraction/treatment_correct_n1500` of `canonical-drtmle`; `double_robust_contraction/outcome_correct_n4000`, `interval_calibration/correctly_specified` and `root_n_and_efficiency/n_500` of `canonical-multi-arm-drtmle`; and `double_robustness/static__both_wrong` of `weighted-ltmle-crossfit` | reading `resolved: truth satisfies the gate` for the six cells ([`tests/diagnostics/rm18_boundary/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/rm18_boundary)). The paired `ey_regimen[always]` and `ey_regimen[treat then continue if l2 positive]` rows, read `comparator SE convention`, left this owner in Fix-7 part C: the paired comparison now reads the Hájek standard error the harness computes from `lmtp`'s influence function, and both rows read `equivalent` (coverage difference bounds -0.0025 and -0.01125 against -0.025) |
| `RM18-one-sided-bias` | `double_robustness/outcome_correct` and `double_robustness/treatment_correct` of `canonical-drtmle`, and `double_robustness/treatment_correct` of `canonical-multi-arm-drtmle` | Standing record of `reduced_crossfit="pooled"`, the R `drtmle` `cvFolds` construction. Corrected on the default: the foldwise reduced regressions (X83) pass on the binary law for `treatment_correct` at n = 1,000 and for both regimes at n = 3,000 (`drtmle-foldwise`), and on the multi-arm law at n = 2,000 on this cell's draws (`drtmle-foldwise`). The owner closes when both paired cells of `drtmle-foldwise-n1500`, the default on the binary cells' own draws at n = 1,500, pass, with the record's primary rows passing; a red cell there is a defect suspect and the owner does not close. The three cells keep their verdicts. **Acceptance met.** The registered [`drtmle-foldwise-n1500` study](technical-reference/method-evidence/dr-tmle-foldwise-n1500.md) fits the default at n = 1,500 on 5,600 draws of each binary cell's stream, the first 800 of them the cell's own registered draws. Both paired cells pass the 0.25 SD margin: standardized bias 0.046 with coverage 0.950 under `outcome_correct`, and 0.110 with coverage 0.944 under `treatment_correct`. Its `both_correct` primary rows at n = 1,500 (2,000 fresh draws) pass. On the first 800 pairs, pooled minus foldwise is +0.111 SD under `outcome_correct` and +0.232 SD under `treatment_correct`. The [`multi-arm-drtmle-foldwise` study](technical-reference/method-evidence/multi-arm-dr-tmle-foldwise.md) adds the multi-arm default's primary rows at n = 2,000 (1,200 draws, all nine pass) and its `outcome_correct` cell at n = 1,000 (800 draws, standardized bias 0.037, coverage 0.940, passes); support row `D12` rests on it. The readings of the pooled cells stand: `shared` and `mixed` on the binary rows, and `finite-sample excess detected` on the multi-arm row ([`tests/diagnostics/rm18_one_sided_bias/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/rm18_one_sided_bias)), with no increment at the declared resolution on 2,000 fresh draws ([`tests/diagnostics/rm19_one_sided_increment/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/rm19_one_sided_increment)). The pooled cells stay red as the stated limit of rows `D01` and `D02` |
| `RM18-ordinary-weighted` | `interval_calibration/static__correctly_specified` of `weighted-ltmle` | reading `finite-sample, contracting` ([`tests/diagnostics/rm18_ordinary_weighted/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/rm18_ordinary_weighted)). On its 2,400 registered draws the cell covers 0.9379 (0.9241 to 0.9499) with an SE ratio of 0.9608 (0.9263 to 0.9985). At n = 32,000 the SE-ratio interval is 0.9788 to 1.0059 (OW-A). The four `targeting_necessity` cells left this owner on 2026-11-29: sized at R = 3,600 from the static untargeted control's exact-law displacement, the control is discriminated (bias -0.0237 to -0.0181 against a margin of 0.0164), and the family displacement is 0.312 against 0.25 |
| `strata-boundary-mean` | no remaining cells | Both simultaneous bands in `canonical-stratified-tmle` pass after regeneration. The in-sample band covers 0.9350 (99% interval 0.9209 to 0.9473) and the oracle band covers 0.9375. The cross-fitted band covers 0.9521. [The band diagnostic](https://github.com/esbraun/cleverly-tmle/blob/main/tests/unit/test_band_shortfall_reading.py) records the finite-sample shortfall. The optional `band_reference="t"` has separate evidence on row `T13` in the [band-t-reference study](technical-reference/method-evidence/band-t-reference.md). |
| `learned-rule-arms-coverage-draws` | the `conservative_coverage/missing_quadratic__declared` cell of `learned-rule-arms`, read under the shipped interval | reading `finite-sample, one draw set`, a standing record. On the committed identity intervals the cell passed with no slack: 1,128 of 1,200 fits covered, the smallest count that clears the floor, and the lower end of the 99% coverage interval was 0.9201 against 0.92. The logit interval of a bounded mean, on that run's estimates and standard errors, covers 1,125, with a lower end of 0.9173. The 11 discordant fits all sit at the boundary of one interval or the other, 4 gained and 7 lost, and the SE ratio is 0.996, so the difference is chance on one draw set and not a defect of either interval. The rerun under the shipped interval on the same seeds reproduced every estimate and standard error bit for bit and covers the same 1,125, coverage 0.9375 with a lower end of 0.9173 (`properties.csv`), so the study's tables carry that interval directly. It publishes under `reporting`, and its support row `T45` was withdrawn under the study's declared condition that both `conservative_coverage` verdicts pass. The owner closes when a re-declared cell, with its size fixed before its run, passes. Until then the cell stays published red |
| `ctmle-derivative-coverage-draws` | the `cleverly` truth row of `binary_declared_pair` in `ctmle-derivative`, read under correlated MOVER | reading `finite-sample, one draw set`, a standing record. The regeneration under the shipped intervals (Fix-3) kept every estimate and standard error and covers 741 of 800 fits against 742 under the identity interval; the lower end of the 99% coverage interval falls from 0.9006 to 0.8992 against the 0.90 floor. The SE ratio is 0.93 on both sides, and R `ctmle` on the same estimates passes at 742, so one boundary fit decides the cell. It publishes under `reporting`. The owner closes when a re-declared cell, with its size fixed before its run, passes. Until then the row stays published red |
| `F3-normal-reference` | the R `tmle3` truth row of `ey[1][V=2]` in `canonical-stratified-tmle`; the `heldout_coverage/ho_sparse_treat_ate`, `heldout_coverage/ho_hurdle_ey1` and `diagnosis_continuous/lognormal06_ey1` cells of `small-sample-wald` | reading `the replaced interval`, a standing record that gates no release. **The stratified mean.** R `tmle3` still reports the identity normal interval for `ey[1][V=2]`, which covers 0.917. The regenerated package rows use the [logit interval](technical-reference/inference.md#small-sample-scale) and pass at 0.956 coverage for the primary row and 0.9533 for the `v2_ey1` calibration cell. On the same estimates and standard errors the normal-reference logit audit gives 0.953 and 0.9504 (`tests/canonical/tmle3_stratified/interval-audit.parquet`). **The small-sample-wald cells.** These hold the rule that study refuted, read by the former owners `F3-difference-near-bound` and `F3-skewed-continuous`. On held-out law H1 the difference under the normal reference covers 0.9285 (SE ratio 0.985, 0.956 at the empirical SD), with its misses 0.0555 above and 0.016 below; on fresh draws the treated arm, whose mean sits near 1, carries a median 0.907 of the difference's variance. The moment-df t covers 0.9304 on H2 and 0.9335 on the lognormal law of error skewness 2.3, with one-sided misses that no symmetric df corrects ([`tests/diagnostics/fix3_postrun/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/fix3_postrun), rebuilt by `tests/unit/test_fix3_postrun_reading.py`). In that study the package formed a bounded difference by correlated MOVER on the arms' logit intervals and a continuous target by the skew-widened t, and the registered study [asymmetric-wald](technical-reference/method-evidence/asymmetric-wald-intervals.md) measured both on fresh seeds of these laws: 0.9583 on H1, 0.9494 on H2 and 0.9470 on the lognormal law, each with its paired gain over the replaced interval. No work is owed; the rows stay published red under `reporting` as the record of the replaced intervals |
| `band-finite-sample` | the `simultaneous_coverage/categorical_ltmle__simultaneous_band` and `simultaneous_coverage/cde_z0__simultaneous_band` cells of `default-simultaneous-bands` | reading `finite-sample, pointwise shortfall inherited`: the oracle band at the design critical value also covers below 0.95, and the source study's pointwise calibration of the same parameters sits near the lower edge of its band. On the Wave 2 rows (Mammen multiplier, logit scale, 10,000 draws) the bands cover 0.9333 (99% interval 0.9191 to 0.9458) and 0.9267 (0.9119 to 0.9397), and the oracle bands 0.9337 and 0.9308. The package critical value averages a little below the design one, so the multiplier explains a small part of each shortfall ([`tests/unit/test_band_shortfall_reading.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/unit/test_band_shortfall_reading.py)). The owner closes when a re-declared cell, with its law or size declared before its run, or a small-sample interval correction with its own registered study passes. A correction that ships as an option closes the owner only when it becomes the default band. Until then each cell stays published red under `reporting`. The tested correction is `band_reference="t"`: the gated [`band-t-reference` study](technical-reference/method-evidence/band-t-reference.md) measured it on both configurations at $n = 2000$ (joint coverage 0.9461 and 0.9543) and licenses it on rows `G08.in_sample` and `T30`. The gated [`band-t-reference-stochastic` study](technical-reference/method-evidence/band-t-reference-stochastic.md) measured it on `G08.in_sample` with known stochastic plans in the fit (0.9454). The default band of the same fits there reads joint coverage 0.9283 to 0.9452 and 0.9295 to 0.9462 (99%) at 5,600 replications, both inside $[0.92, 0.98]$; those controls are not the registered cells and license nothing, and by owner decision the red verdicts stand on the registered 2,400-replication cells. It ships opt-in, and the default band of those rows stays red, so the owner keeps both cells. The `six_regimens__simultaneous_band` cell of `longitudinal-sdr` left the owner on a cell re-declared before its run, with a new band construction rather than a new law or size: on the logit scale with the Mammen multiplier it passed with joint coverage 0.942 ([the study page](technical-reference/method-evidence/sequentially-doubly-robust-estimation.md)). The default band then moved to that construction, and Wave 2 re-measured every default band cell on the committed fits with it (`tests/canonical/band-rerun-decision.json`). Three of this owner's cells passed and left their ledgers under the band-finite-sample declaration's red-turns-green rule, not under the closure rule above: `all_reported__simultaneous_band` of `canonical-ltmle-survival` (0.9308), `categorical_ltmle_crossfit__simultaneous_band` of `default-simultaneous-bands` (0.9421) and `clustered_regimens__simultaneous_band` of `clustered-cross-fitted-ltmle` (0.9392). That rule read a paired re-read of the same replicates, not an independent replication, selected the cells on the same data, and applied no family-wise control over the 81 per-cell 99% tests |
| `F4-calibration-draws` | the `interval_calibration/ate__correctly_specified` cell of `multi-arm-mar-drtmle` | reading `finite-sample, one draw set`. The SE-ratio interval ended at 0.9294 against a floor of 0.93. On the X151 F1+F5 regeneration it starts at 0.933, the cell passes and left the owner, which now holds no cell. There the calibration fits have an empirical SD 1.033 times their mean standard error, and the same configuration gives 0.993 at `n_2000` and 0.985 at `l3_ate_low__both_correct`, on independent draws ([`tests/unit/test_band_shortfall_reading.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/unit/test_band_shortfall_reading.py)). Pooled over the 4,400 independent both-correct fits of `ate[low vs high]` at n = 2,000, the spread was 1.020 times the mean standard error (bootstrap 99% interval 0.991 to 1.047), and is 1.016 on the regenerated rows, and a Bartlett test across the three cells gives p = 0.20, so the draw set differs from its siblings by no more than chance. No defect was found in the K-arm code. The band read off the same 2,400 fits, `simultaneous_coverage/arms__simultaneous_band`, passed on the band-finite-sample rows (Mammen multiplier, logit scale, 1,000 draws, joint coverage 0.9367) and left the owner. The owner closes when a re-declared cell, with its law or size declared before its run, or a small-sample interval correction with its own registered study passes. Until then the cell stays published red under `reporting`. The interval changes of fix 2 do not reach this owner: neither a t reference nor a change of scale moves an SE ratio or a spread at degrees of freedom of this size, so it is not scheduled among the fixes. |
| `composite-high-arm` | the `ey[high]` truth rows of `cleverly-composite-drtmle` and `drtmle-r-composite` on the three-arm scenario of `composite-missing-drtmle` | reading `finite-sample, shared with the comparator` ([`tests/unit/test_composite_high_arm_reading.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/unit/test_composite_high_arm_reading.py)). Coverage is 0.9263 in the package and 0.9237 in R `drtmle`, and the 99% intervals end at 0.8992 and 0.8963 against a floor of 0.90. The paired mean difference is 4e-6. The mean standard error is 0.0342 in both, against an efficiency-bound SD of 0.0344 at n = 2,000, so the variance estimate is not low. The empirical SD of the estimates is 0.0367, 1.066 times the bound. The 47 package fits that reached `max_outer` cover at 0.957, against 0.925 for the fits that met the tolerance, so the cap is not the cause. `high` has the smallest composite mechanism of the law, 0.070 where `W = 0`, which holds half the mass. Every other arm and contrast of the scenario passes. The owner closes when a re-declared cell, with its law or size declared before its run, passes, or when a small-sample interval correction with its own registered study does. Until then both rows stay published red under `reporting`. The X151 regeneration records the package row with the logit interval of a bounded mean, so its 0.9263 and 0.8992 are the shipped interval (`tests/canonical/drtmle_composite/interval-audit.parquet`), still below the floor. The arm mean, about 0.69, sits far from its bounds at about 187 degrees of freedom, so the remaining interval changes of fix 2 do not reach the owner either, and it is not scheduled among the fixes |
| `X121-learned-density-finite-sample` | the `in_sample_learned: ate_policy[+1.0 uncapped vs current practice]` truth row of `point-shift-learned-density`, declared `reporting` with this owner before the run | reading `finite-sample, in-sample learned density`, declared before the run (the docstring of `tests/studies/point_shift_learned_density.py`). Coverage is 0.8967, with a 99% interval ending at 0.8720 against a floor of 0.90, and the SE ratio is 0.8025. The exact density fitted in sample on the same draws covers 0.9442 with an SE ratio of 0.9570, and the same learned density cross-fitted covers 0.9583 with an SE ratio of 1.0382, so the shortfall appears only when the density is learned and read on the same rows; the cross-fitted arm also differs in its outcome fit and declared outcome range, so the comparison does not isolate one cause. The arm adds no support row, and an in-sample density-route fit that learns its density reads `experimental`. It is a standing record of a reading, and it gates no release |
| `X39-below-tail-size` | the Wald truth row `ey_regimen[switch]` of the `sdr_categorical_k5_switch` scenario of `long-horizon-sdr`, and the `sequential_double_robustness/both_correct__n_2000` cell of `longitudinal-sdr` | reading `reporting, below the tail size`, a standing record that gates no release. Each study gates a Wald reading only at an $n$ of at least $2 n_\kappa$, where $n_\kappa$ is the larger of the exact-law tail sizes of the quantity's EIF and of the fit's own exact-law curve, and below it the reading reports. **The long-horizon row.** Coverage is 0.9133, with a 99% interval of 0.8903 to 0.9330 against a floor of 0.90. The bias interval is inside its margin, and the SE ratio is 0.9624 with a 99% interval of 0.9117 to 1.0211. The scenario $n$ of 72,000 is below the tail size $n_\kappa$ = 134,244 of this quantity on this law, so `GATED_ROWS` of [`tests/long_horizon_design.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/long_horizon_design.py) lists no row of it for this scenario. The `__bca` row of the scenario covers 0.9625 and reports too. The gated BCa row of this quantity is in `sdr_categorical_k5_static`. All 32 calibration positives of the study, which run at $2 n_\kappa$, pass. This row closes when a re-declared scenario passes the Wald row at $n$ of at least $2 n_\kappa$ of this quantity, with its law and size declared before its run. **The SDR cell.** Coverage of `ate_regimen[always vs never]` is 0.913, with a 99% interval of 0.888 to 0.934 against a floor of 0.90. The bias interval is inside its margin, and the SE ratio is 0.946. The cell's $n$ of 2,000 is below even the tail size $n_\kappa$ = 2,326 of the contrast on the family law, so `BELOW_TAIL_SIZE` of [`tests/studies/longitudinal_sdr_properties.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/longitudinal_sdr_properties.py) holds it. The always-path cell of the law has probability 0.0015, an inverse weight of 85.3, and 27% of the EIF variance. A diagnostic refitted the cell's fit and the shipped `LTMLE` with the same learners on 1,000 fresh draws; both cover 0.903. In the 528 draws where that path cell carries no within-cell variation, `SDR` covers 0.835, against 0.979 in the 472 others ([`tests/diagnostics/x4_both_correct/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/x4_both_correct), [`tests/unit/test_sdr_below_tail_size_reading.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/unit/test_sdr_below_tail_size_reading.py)). The gated twin `both_correct__n_4800`, declared in the 2026-11 re-declaration at the first size step of 400 at or above $2 n_\kappa$ = 4,652, passes at 0.9313 (99% interval 0.9133 to 0.9466) against a floor of 0.90, and the n = 8,000 cell passes at 0.951. The cell's bias clause and screen stay gated. Its quantity already has its in-regime gated claim in that twin, so the cell stays as a standing record; it turns green only if a small-sample interval correction with its own registered study passes it at n = 2,000. Until then each held row or cell stays published red under `reporting`. **Passing rows below the rule.** The `mtp-policy-variance` study classifies the passing Wald rows of `mtp-pricing` and `mtp-boundaries` by the same rule and runs a gated twin for each one below it: the three-node `price_down` rows (twins at 5,600 rows), the `p5` contrast rows and the `p5` and `p5_sdr` calibration cells (6,400), the `p4` rows (104,400), the `up_oracle_tau5` cell (4,000) and the five-node `price_down` rows (72,800 and 73,600). Every twin passes, so no row moves here |
| `X8-logit-small-stratum` | the `interval_calibration/logit_v2_a__correctly_specified` cell of `canonical-stratified-incremental-msm`, and the `heldout_coverage/ho_logit_msm_a` and `heldout_coverage/ho_logit_msm_w` cells of `small-sample-wald` | reading `finite-sample, inherited from the unstratified fit` for stratum 2. Since the logit MSM became the quasi-likelihood projection (CDR-005), the registered SE ratio is 0.901, and the lower end of its interval is 0.798 against a floor of 0.93. Coverage is 0.951. The stratum 1 cell now passes at 0.982 (0.941 to 1.027), and before that change it read 0.967 (0.927 to 1.010). Stratum 2 holds about 400 of the 2,000 rows. A declared diagnostic, run under the earlier least-squares projection, fitted the shipped unstratified logit MSM on samples of that size from the law given $V = 2$. That fit under-reported as well, 0.896 against the stratified fit's 0.867 on fresh draws, and both were calibrated at four times the size, 0.997 and 1.006 ([`tests/diagnostics/x8_logit_small_stratum/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/x8_logit_small_stratum)). The stratified fit equals the subset fit exactly under fixed nuisances (`tests/unit/test_stratified_msm_exact.py`), so no defect of the stratified construction was found. On held-out law H3 of `small-sample-wald` (about 300 rows in stratum 2) the two coefficients cover 0.935 and 0.8835 under the normal reference, with SE ratios of 0.941 and 0.889. Their coverage at the empirical SD is 0.949 and 0.950. A post-run diagnosis on fresh draws ([`tests/diagnostics/fix3_postrun/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/fix3_postrun), rebuilt by `tests/unit/test_fix3_postrun_reading.py`) found the fitted curve tracking H3's exact efficient influence function at n = 400,000, and the SE ratios of 0.945 and 0.891 at n = 2,000 rose to 1.025 and 0.989 at n = 8,000, so the reading is the same O(1/n) SE shortfall. The owner closes when a re-declared cell, with its law or size declared before its run, or a small-sample interval correction with its own registered study passes. Until then the cells stay published red under `reporting`. The interval changes of fix 2 do not reach this owner: neither a t reference nor a change of scale moves an SE ratio or a spread at degrees of freedom of this size, so it is not scheduled among the fixes. |
| `X8-identity-small-stratum` | the `interval_calibration/identity_v2_a__correctly_specified` cell and the paired `msm[W][V=2]` row of `canonical-stratified-msm-identity` | reading `finite-sample, smallest stratum`. Stratum 2 holds about 400 of the 2,000 rows. The calibration cell's SE-ratio interval is 0.926 to 1.004 against a floor of 0.93, and on the primary draws the same coefficient reads 0.983 in `cleverly` and 0.985 in R `tmle3`. The paired row is inconclusive on its calibration leg alone: the upper limit is 0.0523 against a margin of 0.05, at a resolution of 0.0476. The two estimates differ by 6e-6 on average with the same spread, and R reports a standard error 2.2% above its own spread, consistent with the declared nuisance difference: R fits a Gaussian `Lrnr_glm` inside each subset ([`tests/unit/test_band_shortfall_reading.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/unit/test_band_shortfall_reading.py)). No defect was found. The owner closes when a re-declared cell, with its law or size declared before its run, passes. Until then both stay published red under `reporting`. The interval changes of fix 2 do not reach this owner: neither a t reference nor a change of scale moves an SE ratio or a spread at degrees of freedom of this size, so it is not scheduled among the fixes. |
| `X8-drtmle-one-sided-bias` | the four `double_robustness/*__treatment_correct` cells of `canonical-stratified-drtmle`: the marginal ATE and each stratum ATE | The four cells fit `reduced_crossfit="pooled"` and keep their verdicts. The owner closes as a finite-sample limit of the default when, in `stratified-drtmle-foldwise`, the 99% slope interval of log &#124;bias&#124; on log n has its upper end below -1/2 for the marginal ATE and for `v1` (each read whatever its realised half-width; a half-width above 0.25 for either reads `not resolved`, and the owner does not close), the `both_wrong` control fails to contract, and no rung's SE-ratio row is red (each rung's coverage is published beside the coverage its measured bias and SE ratio imply). Otherwise the red is a defect suspect and is diagnosed, and this owner does not close. **Acceptance met: a finite-sample limit of the default.** In the registered [`stratified-drtmle-foldwise` study](technical-reference/method-evidence/stratified-dr-tmle-foldwise.md), the foldwise default's `treatment_correct` marginal ATE reads +0.40, +0.27 and +0.20 SD at n = 2,000, 4,000 and 8,000 (800 draws per rung for the level rows; 6,000 at the outer rungs for the slopes). Its log-bias slope is -1.07 (99% interval -1.22 to -0.93, half-width 0.14) and `v1`'s is -1.07 (-1.29 to -0.88, half-width 0.20), both read `consistent with second order`. Every `both_wrong` control fails to contract, and no rung's SE-ratio row is red. The pooled cells' own reading stands: `shared` in strata 0 and 1 and `mixed` in stratum 2, in the vocabulary of `RM18-one-sided-bias` ([`tests/diagnostics/x8_drtmle_treatment_correct/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/x8_drtmle_treatment_correct)). The refit reproduces the committed estimates exactly. On each stratum's rows, the shipped unstratified `DRTMLE` and R `drtmle` 1.1.2, handed the same initial arrays, carry a positive bias too. In stratum 2 the package's bias, 0.0237, exceeds R's, 0.0157: the paired difference is 0.0080 with a standard error of 0.0018. The unstratified fit on the stratum's rows matches the package there to 2e-5, so the excess belongs to `DRTMLE` at about 400 rows and not to the strata. In stratum 1 the stratified and subset fits differ by 0.0057 (standard error 0.0013). The stratified marginal is the mixture of the stratum estimates, so it inherits their bias: 0.56 of its spread at n = 2,000 (99% interval 0.43 to 0.69) and 0.43 at n = 8,000 (0.25 to 0.61). The intervals overlap, so on the pooled cells contraction faster than the spread is not established. No defect of the stratified construction was found. The four cells stay published red as the standing record of the pooled option, and the stated limit of row `D03` |
| `X8-drtmle-small-stratum` | the R `drtmle` truth row of `ey[1][V=2]`, the `interval_calibration/v2_ate__correctly_specified` cell and the paired calibration leg of `ate[V=2]` in `canonical-stratified-drtmle` | reading `finite-sample, shared with the comparator` for the truth row and the calibration cell. Stratum 2 holds about 400 of the 2,000 rows. On the X151 F1+F5 regeneration, coverage of `ey[1][V=2]` is 0.940 in the package, whose row passes and left the owner, and 0.8925 in R `drtmle` on the same draws, with estimates 4e-5 apart on average; the package's widened variance accounts for the difference. The calibration cell's SE-ratio interval now starts at 0.959 (it ended at 0.9294 against a floor of 0.93 before), and the cell stays red on its efficiency leg, an empirical efficiency interval ending at 1.124 against 1.10. On the primary draws the same ATE reads an SE ratio of 1.017 in the package and 0.973 in R ([`tests/unit/test_band_shortfall_reading.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/unit/test_band_shortfall_reading.py)). The [foldwise default](technical-reference/method-evidence/stratified-dr-tmle-foldwise.md) also passes for `ey[1][V=2]` with coverage 0.93975 (99% lower endpoint 0.9294) and left the owner. Its SE ratio remains low at 0.9106 (99% interval 0.8862 to 0.9373), which support row `D13` states as a limit of its supported Wald intervals. The paired leg is not shared with R. It passed, with a calibration excess bound of 0.028, before the package widened its variance for arm leverage. It now reads `over-wide, conservative` and underpowered: the bound is 0.062 against 0.05, at a resolution of 0.072, with coverage 0.954 in the package and 0.939 in R. Rescaling the 800 committed rows to the smaller factor of 0.2.12 leaves the bound at 0.056, so the study was not rerun. A later change to the `DRTMLE` variance reopens it. The three cells stay published red under `reporting` until they pass on a law or size declared before the run. |
| `X16-plugin-variance` | the `binary_lasso` truth row of `canonical-ctmle-sequences` | reading `plug-in variance under near-positivity, shared with TMLE`. Coverage is 0.92375, with a 99% interval of 0.896 to 0.946 against a floor of 0.90, and the SE ratio is 0.905. The declaration expected the red: the plan's probe read 0.899 and 0.881. The final step reports the penalty 0 on 771 of 800 fits, so the reported mechanism is the unpenalized logistic fit. Plain TMLE with the same learners and bounds on the same 800 samples covers 0.9225 with an SE ratio of 0.913. Both cover below 0.85 in the lowest quartile of the reported standard error. On average 10.6% of the true propensity lies outside the bounds of 0.025 and 0.975 ([`tests/diagnostics/x16_lasso_coverage/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/x16_lasso_coverage), [`tests/unit/test_x16_lasso_coverage_reading.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/unit/test_x16_lasso_coverage_reading.py)). The selection is not the cause, and the row does not test $\Delta(P_1)$ of F18. The package refuses `ci`, `pvalue` and `std_error` on a lasso fit, which stays correct. The owner closes when a re-declared cell, with its law or size declared before its run, or a small-sample interval correction with its own registered study passes. Until then the row stays published red under `reporting` |
| `mtp-longitudinal-limits` | the `interval_calibration/categorical_mtp__correctly_specified` cell of `longitudinal-mtp` | reading `finite-sample, sparse cells`: the efficiency ratios read 1.120 and 1.098 against a band of 0.9 to 1.1, and coverage 0.9430 and the SE ratio pass. The cell fits saturated cell probabilities for the six-level mechanism. A diagnostic refitted it on fresh draws. The in-sample fit reads a reported efficiency ratio of 1.103 at n = 2,000 and 1.023 at n = 8,000, and the five-fold fit 1.389 and 1.048, on 300 fresh draws per size. The reported ratio's excess falls about four times as n grows four times, the order of the cost of estimating sparse cell probabilities, and reads 1.003 at n = 128,000. A wrong bound or an inefficient curve would keep its excess. Both outcome regressions are misspecified, and the saturated mechanism makes the fit the NPMLE whatever the outcome learner, so the estimate is unaffected ([`tests/diagnostics/longitudinal_mtp_categorical_efficiency/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/longitudinal_mtp_categorical_efficiency), [`tests/unit/test_longitudinal_mtp_reading.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/unit/test_longitudinal_mtp_reading.py)). The cell read the same in runs 2 and 3. The owner closes when a re-declared cell, with its size declared before its run, passes. Until then the cell stays published red under `reporting` |
| `X54-cluster-floor` | the red cells of `few-cluster-floor-tmle`, `few-cluster-floor-cross-fitted-ltmle` and `few-cluster-floor-stacked` (`few_cluster_reference`, `few_cluster_candidate` and `few_cluster_candidate_pooled`), declared `reporting` before the runs; `declared_route` and `candidate_owners` in `tests/studies/few_cluster_floor.py` assign them (`RED_OWNER`) | reading `below floor (availability)` for a red positive cell below its family's floor whose withheld-and-lost share exceeds 3%, whose shown-only 99% coverage interval holds 0.95 and whose SE-ratio interval holds 1. Shown-only means the draws whose interval is shown (`withheld == 0`): the interval is calibrated when shown, and withholding at a constant arm or node, or lost fits, pull all-draw coverage below the floor. The registered run measured the five-covariate estimated stacked configuration losing 13.4% of its draws at 4 clusters to a singular treatment GLM (the pilot read 11.8%). Reading `below floor (finite-sample)` for any other red positive cell below the floor. Reading `control power` for a red IID control below the floor: the paired IID-to-cluster SE ratio cannot be shown below 0.80 at that count (clause 1), or the control turns red with its positive because the positive's shown-only SE-ratio upper end exceeds 1.20 (clause 2), or the cell has fewer than two shown draws, an availability cause. Reading `candidate not non-inferior` for a red `few_cluster_candidate` or pooled row: the part (c) decision reads it and the candidate is refused there or limited to the counts where it passes. Reading `finite-sample (plug-in sizing)` for a red at or above an anchor (10 for point families, 20 for LTMLE) only when a diagnosis recorded in `NO_DEFECT_DIAGNOSES` finds no defect and the cell agrees with the committed anchor cell of `clustered-few-cluster-tmle` or `few-cluster-cross-fitted-ltmle` at the same family, law and count (the two-sample 99% interval of the difference holds 0; `agrees_with_committed`). Otherwise the red is a defect suspect, which no owner holds; one that disagrees with the committed cell, with no code defect found, withdraws the support of the shipped floor for that family. A red at or above the anchor with no committed counterpart (J15 and J39 of the point families, J39 of the LTMLE families, every five-covariate stacked cell) is never read as chance: its family's route is `redeclaration`, its floor stays at the anchor, and it goes to a redeclaration. `tmle_fold_evaluated` is declared to keep its floor of 10: its J10 control cannot show the paired ratio below 0.80. The below-floor readings also hold a primary's truth rows below their estimand's floor (`primary_owners`): the family floor for the measured contrast, and 10 or 20 for every other estimate. A red primary row at or above that floor is a defect suspect. An unowned red fails the post-run test. In the registered runs the owner holds 59 property cells of `few-cluster-floor-tmle`, the one red cell of `few-cluster-floor-cross-fitted-ltmle` at 4 clusters, and the 12 red cells of `few-cluster-floor-stacked` at 4 and 5 clusters. `CLUSTER_INTERVAL_FLOORS` ships the floors. The cells stay red as a standing record and gate no release |
| `X54-estimand-floor` | the red cells of `few-cluster-arm-means`, `few-cluster-arm-means-cross-fitted-ltmle`, `few-cluster-point-estimands`, `few-cluster-longitudinal-designs` and `few-cluster-longitudinal-msm` (`few_cluster_reference`), declared `reporting` before the runs; `route` and `transfer_owners` in their property modules assign them from the committed summary with each cell's failure accounting (`few_cluster_floor.arm_mean_floor`), and `few_cluster_longitudinal_record.routes` those of the last two studies. `few-cluster-point-estimands` reads one floor for each estimate kind and fit family, and gates clause 1 only on the laws its pilot licensed for the estimate | reading `below floor (availability)` or `below floor (finite-sample)` for a red arm-mean positive below its family's arm-mean floor, by the rule of `X54-cluster-floor`, and `control power` for a red IID control below it. Reading `control unpowered by law` for a red IID control on an ATE law (`equal10`, `unequal_informative`) whose only failing condition is the paired ratio (clause 1), at any count: there the untreated arm carries almost no cluster latent, so the control has nothing to detect. A red transfer check (the ATE of an estimated configuration at `g_bounds="auto"`) below its family's shipped contrast floor reads `below floor`; at or above it, a red that agrees with the committed cell it is compared with reads `finite-sample (plug-in sizing)`, and any other is a defect suspect that returns the floor to 10. A cell whose lost fits exceed its failure bound reads red in every role and takes the below-floor reading. In the registered runs the arm-mean entries of `POINT_ESTIMAND_FLOORS` and `LONGITUDINAL_ESTIMAND_FLOORS` ship 8 (fold-evaluated `TMLE`), 15 (declared-mechanism `DRTMLE`), 12 (in-sample `LTMLE`) and 5 (cross-fitted `LTMLE`, 9 before the X151 F1+F5 regeneration), in-sample and stacked `TMLE` read 10 in the first run and ship 15 from `few-cluster-point-estimands` (the latest rerun reads 6 and 7), and in the latest reruns the owner holds 123 cells of `few-cluster-arm-means`, 5 of them transfer checks, and 2 of `few-cluster-arm-means-cross-fitted-ltmle`, both on `unequal40` at 4 clusters. The cells stay red as a standing record and gate no release |
| `mtp-point-calibration` | the `interval_calibration/halve__correctly_specified` cell of `policy-point-mtp` | reading `Monte Carlo excursion`. The SE ratio is 1.0435, with a 99% interval of 1.0017 to 1.0886 against an upper bound of 1.07. It was 1.0430 at 160 bins and 1.0429 under the earlier density reading, so neither the bin count nor the reading moves it. Coverage is 0.9610, and the reported standard error matches the efficiency bound (ratio 1.0018). The influence curve with the binned ratio predicts a ratio of 0.9998. A diagnostic refitted the same configuration on 2,000 fresh draws and read 0.999, with a bootstrap 99% interval of 0.959 to 1.043. Fewer than 1% of its bootstrap ratios reach 1.0429, the ratio of the earlier run ([`tests/diagnostics/mtp_point_halve_excursion/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/mtp_point_halve_excursion)). The diagnostic cannot change the verdict. The owner closes when a re-declared calibration cell for this policy passes, with a budget of no more than 2,000 replications fixed before its run. Until then the cell stays published red under `reporting` |
| `X19-competing-calibration` | the `interval_calibration/competing_contrast_x2_h3__correctly_specified` cell of `longitudinal-incremental-dropout` | reading `finite-sample, conservative`. At n = 96,000 and 3,000 replications the SE ratio is 1.047, with an interval of 1.012 to 1.083 against an upper bound of 1.07. Coverage is 0.959. The reported standard error matches the exact efficient influence-function standard deviation (ratio 1.0006), and the empirical spread sits 4.4% below it. The design probes on other draws read 0.948 at n = 32,000 and 0.980 at n = 64,000 (`tests/diagnostics/x19_sizing/reading.csv`). The owner closes when a re-declared competing-risk calibration cell passes its band at a budget fixed before its run. Until then the cell stays published red under `reporting` |
| `X13-finite-sample` | the `interval_calibration/weighted_t5__correctly_specified` cell of `point-treatment-survival` and the `interval_calibration/three_arm_t3__correctly_specified` cell of `point-treatment-survival-crossfit` | reading `finite-sample`. The weighted cell's SE ratio is 1.027, with a 99% interval of 0.981 to 1.076 against an upper bound of 1.07. Its reported standard error equals the weighted efficiency bound (ratio 1.0007), and the interval of its empirical efficiency ratio, 0.930 to 1.020, contains one. A diagnostic on 1,000 fresh draws ([`tests/diagnostics/x13_weighted_calibration/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/x13_weighted_calibration)) reads an SE ratio of 1.022 and a coverage of 0.957. The cross-fitted three-arm cell's empirical efficiency interval is 1.010 to 1.108 against 1.10, with an SE ratio of 1.008. A diagnostic on fresh draws ([`tests/diagnostics/x13_crossfit_three_arm/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/x13_crossfit_three_arm)) put its reported standard error over the bound at 1.0003 in sample, 1.082 at five folds and 1.055 at ten folds at n = 2,000, and 1.0085 at five folds at n = 8,000, so the excess is the finite-sample cost of cross-fitting saturated cell means. The owner closes when a cell is re-declared with its size and replication count chosen before its run by a stated sizing rule, such as a pass probability of at least 0.90 under exact calibration, and that cell passes. A larger run that happens to pass does not close it. Until then each cell stays published red under `reporting` |
| `X45-finite-sample` | the `interval_calibration/nice_g1_treat_all__correctly_specified` cell of `parametric-gformula` | reading `finite-sample` under the reading that `tests/studies/canonical_parametric_gformula.py` declares before the run. The cell (n = 2,000, R = 2,400) has an SE ratio of 0.9619, with a 99% interval of 0.9259 to 1.0000 against a lower bound of 0.93. Its coverage is 0.9413, with a 99% interval of 0.9278 to 0.9529 inside the band 0.92 to 0.98. Its bias is 0.000158 with a standard error of 0.000393. The same law, plan and size in two independent draws give SE ratios of 1.0022 (`shared_target`, R = 1,192) and 0.9701 (`ice_reported`, R = 1,198). The other `G1` calibration cells read 0.972 to 0.993, and the `G1` contrast ladder reads 1.021, 0.986 and 1.006 at n = 2,000, 4,000 and 8,000. The study declares an expected 1.26 finite-sample reds over 114 gated cells, and a chance of 0.72 of at least one. The owner closes when a cell is re-declared with its size chosen before its run and that cell passes. Until then the cell stays published red under `reporting` |
| `X26-plugin-finite-sample` | a red positive `interval_calibration` cell of `omitted-variable-bound-plugin-se`, only after rule 2 of its red-cell policy finds no defect and its 99% SE-ratio interval contains 1 with coverage consistent with 0.95 | reading `finite-sample, contracting` or `finite-sample, not contracting at n=4000`, from the $n = 4000$ rerun at 5,000 replicates that rule 3 declares before the run. The run holds no cell here. The owner closes when a re-declared cell passes its band at a budget fixed before its run. Until then the cell stays published red under `reporting` |
| `X26-plugin-conservative` | a red positive `interval_calibration` cell of `omitted-variable-bound-plugin-se`, as rule 8 of its red-cell policy defines: the lower endpoints of the 99% SE-ratio and coverage intervals are at least 0.93 and 0.92, the SE ratio is at least 1 and the coverage is at least 0.95 | reading `conservative, contracting` or `conservative, not contracting at n=4000`. The run holds no cell here: the lower ATE bound of arm 2 against 0, which it held, passes its complete case since the rerun at release 0.2.12 and moved to `X26-refusal-limited`, and the unbalanced ATC bounds remain red as an accepted limit under `X315-calibrated-variance` |
| `X26-refusal-limited` | the `interval_calibration/multinomial_logistic_crossfit_ate_2v0_lower__correctly_specified` and `interval_calibration/multinomial_logistic_crossfit_att_2v0_lower__correctly_specified` cells of `omitted-variable-bound-plugin-se`, as rule 7 of its red-cell policy defines: each cell is green on the complete case and red only because a worst-case clause of the failure accounting fails | reading `refusal-limited`. The package refused 32 of 10,000 replicates, all with the key `truncation_active`, a rate of 0.32 percent. The SE ratios are 1.0465 and 1.0448, with 99% intervals that end at 1.0664 and 1.0652, inside the band. The coverages are 0.9607 and 0.9613. The SE-ratio leg of the failure accounting passes on the complete case, at 0.0036 and 0.0048, and fails on the worst case, at -0.0080 and -0.0017. The failure bound of 0.01 holds. Rule 2 found agreement: on 20 replicates the package curve of the plug-in $\hat\nu^2$ departs from an infinitesimal jackknife by at most 6.2e-7 of its largest value and from a numerical sandwich by at most 2.6e-9, against a tolerance of 1e-6 ([`tests/diagnostics/x26_red_cells/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/x26_red_cells), [`tests/unit/test_x26_red_cells_reading.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/unit/test_x26_red_cells_reading.py)). The rerun at $n = 4000$ with 5,000 replicates lost no replicate and reads SE ratios of 0.999 (99% interval 0.974 to 1.026) and 1.005 (0.980 to 1.030), with coverage 0.9514 and 0.9540 (`rerun-reading.csv`). The owner closes when a re-declared cell passes its worst-case clause at a budget fixed before its run. Until then the cells stay published red under `reporting` |
| `F3-constant-arm-replicate` | the `interval_calibration/v0_ate_x2__correctly_specified` cell of `canonical-stratified-incremental-msm`, red in the run regenerated on Fix-9's density only because a worst-case clause of the failure accounting fails | reading `refusal-limited`, as for `X26-refusal-limited`: one lost replicate judged by its worst case. In property replicate 398 the treated arm of stratum $V = 2$ holds one observed outcome value, so the package marks four $V = 2$ estimates `constant_arm_cell_plugin` (Fix-3) and gives them no plug-in interval. The row check then records the replicate's whole calibration fit group, every stratum's cells, as one failure ("non-finite estimate for row"), so this stratum-0 cell loses a replicate that its own estimate did not refuse. One of 2,000 replicates is lost, inside the failure bound of 20. On the complete case the SE ratio is 0.9701, its 99% interval 0.9316 to 1.0113, and the coverage 0.9375 (0.9222 to 0.9506), both inside their bands. The SE-ratio leg of the failure accounting reads 0.0016 on the complete case, which passes, and -0.0014 on the worst case, which fails (`property-failure-accounting.csv`). Fix-9 does not move the cell: on the 1,999 shared replicates its estimates and standard errors equal the previous run's bit for bit, and that run, which kept replicate 398, read it green. The owner closes when a re-declared cell passes its worst-case clause at a budget fixed before its run, or when the row check keeps a replicate's other strata where only one stratum's interval is withheld and a rerun passes. Until then the cell stays published red under `reporting` |
| `mtp-pricing-calibration` | the `ate_regimen[price_down vs natural_prices]` truth rows of `pricing_ltmle_tau5` and `pricing_sdr_tau5` in `mtp-pricing` for `cleverly`, and those rows with the `ey_regimen[price_down]` rows for `lmtp` | reading `finite-sample, influence-curve variance`. At n = 5,000 the coverage is 0.9160 to 0.9230 and the SE ratio is 0.9310 to 0.9518. The standardized bias is at most 0.0342, so the point estimate is not the cause. Each fit reads the exact ratio on the classifier route. The first run at n = 2,000 read coverage 0.903 to 0.912 and an SE ratio near 0.93. A probe on fresh draws read an SE ratio of 0.887 at n = 2,000 and 0.968 at n = 4,000 ([`tests/studies/canonical_mtp_pricing.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/canonical_mtp_pricing.py) declares the move to n = 5,000). The `price_up` rows at five nodes pass. The `lmtp` rows fit the same samples, agree with the `cleverly` rows within 1e-6, and read the same SE ratio, and on the identity interval the same coverage. The owner closed on 2026-11-14 by the owner's decision of 2026-11-12: `variance="policy_weighted"` passes its gated five-node `price_down` cells in [`mtp-policy-variance`](technical-reference/method-evidence/mtp-policy-variance.md), reading conservative with an SE ratio of 1.113 to 1.145 and coverage of 0.980 to 0.983, where the identity Wald interval on the same fits covers 0.911 to 0.929 (the shipped logit interval of the level rows covers 0.922 and 0.937). The support rows `G39.ltmle.tau5` and `G39.sdr.tau5` license that option. The six rows stay published red under `reporting` as standing records of the default interval, which those rows still label experimental. In regime, at 72,800 and 73,600 rows, the default Wald twins pass the 0.90 floor (coverage 0.929 to 0.945); only the `LTMLE` mean shows a measured gain over n = 5,000. The study was regenerated under the shipped intervals on the Fix-9 code, and the `cleverly` estimates and standard errors are those of the first run. On the logit interval of a bounded mean the two `cleverly` `ey_regimen[price_down]` rows cover 0.933 under `LTMLE` and 0.935 under `SDR`, with 99% intervals from 0.9100 and 0.9123, above the floor, so they left the owner. The SE ratio is unchanged; the logit interval offsets its coupling with the error on the level rows. The two `cleverly` contrast rows read the MOVER interval and cover 0.920 and 0.923, and the four `lmtp` rows report the identity interval |
| `mtp-pricing-learned-density` | the two `interval_calibration/up_learned_density_tau{2,3}__correctly_specified` cells of `mtp-pricing` | reading `finite-sample, conservative`. On the regeneration under the Fix-9 density the declared 320-bin density gives an SE ratio of 0.9878 to 1.0786 at tau 2 and 1.0000 to 1.0867 at tau 3, red only on the upper end, with coverage 0.9383 to 0.9683. The tau 5 cell passes (1.0230, 99% interval 0.9822 to 1.0665) and left the owner; the first run read 1.0428 to 1.1323 there. The study declared the three cells `reporting` before the run, after a screen of 2,000 draws per arm read 1.052, 1.105 and 1.079. The interval errs on the safe side. The owner closes when a re-declared learned-density cell passes its band, with its size fixed before its run. Until then the cells stay published red under `reporting` |
| `X40-sdr-heavy-ratios` | the `interval_calibration/p4_sdr__correctly_specified` cell of `mtp-boundaries`, declared `reporting` before the run | reading `finite-sample, influence-curve variance`. At n = 4,000 its SE ratio is 0.9412, with a 99% interval of 0.9087 to 0.9764, and its coverage is 0.9347. The `LTMLE` cell of the same plan reads an SE ratio of 0.9569. The pseudo-outcome learner projects onto [0, 1]. The owner closed on 2026-11-14 by the owner's acceptance: `variance="policy_weighted"` reads conservative on `p4_sdr` (SE ratio 1.046, coverage 0.969) and on the `boundaries_sdr_p4` primary configuration in [`mtp-policy-variance`](technical-reference/method-evidence/mtp-policy-variance.md), and `G24.mtp.in_sample` licenses it. The default `SuperLearner` pseudo learner covers 0.948 (99% interval 0.930 to 0.963) under the default interval, so the declared follow-up trigger did not fire. The cell stays published red under `reporting` as a standing record. The logit interval of a bounded mean does not reach the cell, an effect on the difference scale, so the coverage and the SE ratio above stand |
| `X20-bootstrap` | the `interval_calibration` cells `boot_ey_crossfit__correctly_specified`, `boot_ate_crossfit__correctly_specified` and `boot_ate_clustered__correctly_specified` of `full-refit-bootstrap-and-derived-contrasts` | the declared rule 3 keeps the `end_of_study/cross_fit` and `end_of_study/cluster` kinds without a support row that lists the `bootstrap` kind, so their percentile interval carries the label `experimental`. A diagnostic reading, not a registered result: on this cell the cross-fitted estimator is heavy-tailed. Its 4,000 committed estimates have excess kurtosis 6.7, and about 5% of them lie at the probability boundary, because `g_bounds=(1e-8, 1)` with saturated cell means leaves sparse training cells unbounded. A bootstrap resample holds about 63% unique units, so more replicates reach the boundary and the replicate spread exceeds the sampling spread (SE ratios 1.23 and 1.27). A probe that kept each unit's copies in one fold raised the SE ratio to about 1.65, so the split of copies across folds is not the cause. The cluster contrast covers 0.924 with a calibrated SE ratio (0.977), a finite-sample shortfall of the percentile interval at 60 clusters. The owner closes when a re-declared cell for the kind, with its law, size, nuisance bounds or resampling scheme declared before its run, passes a registered cell |
| `X41-negative-control` | the three `misspecification_control/*_x_contrast__main_terms` cells of `sequential-baselines` (Hajek, Horvitz-Thompson and ICE) | none. The study declares the cells red before the run (`EXPECTED_RED` in `tests/studies/canonical_sequential_baselines.py`). A law whose nuisances are all wrong must fail the calibration rule, and `tests/unit/test_sequential_baselines_design.py` computes the power of that failure. The cells read a standardized bias of 1.7 to 2.0 and a coverage of 0.48 to 0.61, with an SE ratio near 1. A pass would mean the rule cannot detect a misspecified fit |
| `adaptive-iptw-flexible-learner` | the three `bias/{ey0,ey1,ate}__flexible` cells of `adaptive-iptw`, declared `reporting` before the run | reading `flexible-learner limit`, declared in `PRE_ROUTED_GROUPS` of `tests/studies/canonical_adaptive_iptw.py` before the run. Law P is H1, so the validity term vanishes for the gradient-boosting mechanism. The bias comes from the learner's own error terms. The standardized biases are -0.733, 0.805 and 1.170, and the plug-in coverage is 0.893, 0.903 and 0.838. The key of a fit reads the mechanism learner family. A boosted fit matches no row and carries the `experimental` label. The owner closes when a published rate for a flexible mechanism bounds the first and third second-order terms of C3, or when a registered study shows a flexible mechanism that passes `bias_equivalent` at the declared margin. No margin, law or learner of the declared run changes, and the Fix-7 part E run reads the cells on 1,200 draws |
| `X94-stack-conservative-se` | the `interval_calibration/risk_always_t3__stacked_initial` and `interval_calibration/risk_always_t5__stacked_initial` cells of `deep-ltmle-stack`, declared `reporting` before the run | reading `conservative`, declared before the run (`calibration_reading` in `tests/studies/deep_ltmle_stack_properties.py`). The SE ratios are 1.058 (99% interval 1.028 to 1.090) and 1.053 (1.023 to 1.086), with coverage 0.964 and 0.961, at n = 2,000 and 3,600 draws. The same excess shows on every arm that estimates the mechanism, including the arm that fixes the stack weight at 0, and not on the arm that declares the true mechanism, so it traces to the estimated mechanism. The support row of the stacked fit states it as a limit: the interval is conservative at the always-treat risks, its SE about 5 to 6% above the spread of the estimates (99% interval up to 9%). The owner closes when a registered study of the stacked fit reads both cells inside the band, for example after the influence curve accounts for the estimated mechanism. No margin, law, learner or draw count of the declared run changes |
| `X94-stack-learner-remainder` | the `standardized_bias/ate_t5__stacked_initial` cell of `deep-ltmle-stack`, and the `cleverly-deep-ltmle-stack` truth rows `ate_regimen[always vs never @ t=3]`, `ate_regimen[always vs never @ t=5]` and `risk_regimen[always @ t=5]` of its 1,000-fit primary phase, declared `reporting` before the run | reading `remainder_limit`, declared before the run. `bias_readings` in `tests/studies/deep_ltmle_stack_properties.py` computes it for the property cell. The cell's standardized bias is 0.218 (bias 0.00550, 99% interval 0.00441 to 0.00658, against a margin of 0.00631). The arm that declares the true mechanism on the same draws passes, and the paired difference of the two arms, 0.00541 with 99% interval 0.00510 to 0.00572, carries the whole bias. The bias is the learner remainder of `TDTransformer.full_path_ensemble()` as the stack selects it with the degree-2 quasibinomial recursion, at n = 2,000 on this law. The three primary-phase truth rows read 0.18 to 0.22 SD, and on 1,000 fits their 99% intervals reach past the margin of 0.25 SD; the other three primary rows read 0.14 to 0.16 SD and pass. No reading function computes anything for a truth row, so these rows borrow the property phase's basis at the same targets: the true-mechanism arm's bias row passes at `ate_t3`, `ate_t5` and `risk_always_t5`, and the paired `JS - KS` 99% intervals, 0.00276 to 0.00322, 0.00510 to 0.00572 and 0.00247 to 0.00279, lie wholly on the side of the bias. The support row states the limit. The owner closes when a registered study shows a stacked fit whose bias passes `bias_equivalent` at the declared margin on every target. No margin, law, learner or draw count of the declared run changes |
| `X101-short-study-sanity` | the four risk-difference truth rows (`cause1` and `cause2` at `t=1.12` and `t=2.32`) of `refuter-calibration-continuous-survival`, the sanity phase of the default `ContinuousSurvivalTMLE` fit that the refutation rules read | reading `under-resolved at its declared size`, with a small cause-2 bias as a signal. The phase has 200 replications. The figures are from the Fix-21 rerun, which fits every hazard only up to the last target time. The `cause1 @ t=1.12` row reads a coverage of 0.9500 with a 99% lower limit of 0.8960, below the floor of 0.90; its bias interval, -0.0042 to 0.0078, contains 0, and its SE ratio is 0.9862. The `cause1 @ t=2.32` row reads a coverage of 0.9650 with a lower limit of 0.9165, and an SE ratio of 1.0487 whose interval, 0.9337 to 1.2085, contains 1 and crosses the screen limit of 1.20. The `cause2 @ t=1.12` row reads a coverage of 0.9450 with a lower limit of 0.8894, and its bias interval, -0.0020 to 0.0082, contains 0 and crosses the margin of 0.0069. The `cause2 @ t=2.32` row reads a coverage of 0.9600 with a lower limit of 0.9095, above the floor, and is red on its bias leg: the bias interval, 0.0013 to 0.0129, excludes 0 and crosses the margin of 0.0078, a bias of about 0.23 SE that the owner treats as a signal to recheck at a larger size. Every SE-ratio interval contains 1. No reading names a defect, no rule row reads these rows, and the 20 property cells pass. It is a standing record of a reading, and it gates no release |
| `X92-paired-conservative` | the `interval_calibration/H_S_minus_S_B_toc_0.1__correctly_specified` cell of `targeting-curves`, the paired TOC(0.1) difference of two correlated scores, declared `reporting` before the run | reading `conservative, contracting`, declared before the run. With the true nuisances the oracle computation (`tests/studies/targeting_curves_oracle.csv`) read the half-sample SE ratio of this row at 1.063 at n = 2,000, 1.051 at 4,000 and 1.024 at 8,000. The run reads an SE ratio of 1.060 (99% interval 1.035 to 1.086) and coverage 0.963 (0.956 to 0.969). The row's one-sided gate, lower ends of 0.93 and 0.92, passes (`tests/unit/test_targeting_curves_design.py`). The owner closes when a re-declared cell at a size chosen before its run passes the two-sided band. Until then the cell stays published red under `reporting`, and the interval reads `supported` because it errs on the wide side |
| `X93-upper-dose-calibration` | none since the regeneration on Fix-9's density; it owned the paired `dose_response[h=2,a=3.5]` row of `dose-response-npcausal`, declared before the run as the upper-dose red signature | reading `pre-registered upper-dose over-report`. On the first declared run every leg but calibration passed. The upper bound of the calibration excess was 0.0558, above the margin of 0.05. At dose 3.5 `cleverly`'s mean SE was 1.10 efficient SDs, its SE ratio 1.068 and its coverage 0.963, so its interval was too wide, not too narrow. The reflected pilot fits trace the excess to the pooled-hazard density of the dose. The owner asks for a dose density that does not over-report the SE at the upper dose. On the run regenerated with Fix-9's density, with the same declaration and seeds, the bound is 0.0447 and the leg passes on its complete cases; `cleverly`'s mean SE is 1.09 efficient SDs, its SE ratio 1.054 and its coverage 0.958. The row then stayed red only through the failure accounting's worst case, which `X93-failure-worst-case` owned; since X158-F6 it passes. It closes when a re-declared comparison with that density passes the calibration leg at dose 3.5 |
| `X93-failure-worst-case` | none since the regeneration after X158-F6; it owned the paired `dose_response[h=2,a=3.5]` row of `dose-response-npcausal`, diagnosed after the run | reading `failure-accounting worst case, a sizing miss`. On the run on Fix-9's density the row passed every equivalence leg on its complete cases. `ctseff` failed on six of 4,800 replications, and the failure accounting imputes those six at their worst case. That imputation lowered the calibration slack by 0.0125, more than the complete-case slack of 0.0048, so the row read unaccounted. The first declared run read the same signature at `dose_response[h=2,a=2.5]` and `dose_response[h=2.5,a=3.5]` (complete-case slacks 0.0111 and 0.0107); on the run regenerated with Fix-9's density their slacks were 0.0228 and 0.0250 and both passed. The declaration sized the paired legs on complete cases and did not price the imputation in, and it left the calibration leg at dose 3.5 out of the sizing. The owner asks for a re-declared run whose size prices the worst case at the expected number of comparator failures. On the run regenerated after X158-F6, with the same declaration and seeds, the complete-case slack is 0.0293 and the worst case 0.0166, so the row concludes equivalent and the owner holds no row |
| `X54-supplement-width` | the `interior_n200` truth rows `risk_regimen[always @ t=4]` and `ate_regimen[always vs never @ t=4]` of `boundary-node-ltmle`, declared before the run | reading `one-sided bound, wider by design`. On about half the draws the supplement adds a flagged node's variance at the exact one-sided binomial bound of its hazard, not at the hazard itself, so the reported standard error runs above the empirical spread. The registered run reads SE ratios of 1.261 (99% interval 1.160 to 1.370) and 1.171 (1.093 to 1.262), against the band's upper end of 1.20, with coverage 0.927 and 0.947 and both bias legs equivalent. The run predates the wider bound on the error a node hides (X353), under which a new run would read SE ratios further above the band; the 2,000-draw pilot had read 1.29 and 1.19. The owner covers the SE-ratio leg only: a red coverage or bias leg on these rows is a defect suspect (`unowned_primary_failures` in `tests/studies/boundary_node_ltmle.py`). A standing record of a reading; the owner closes when an interval for a flagged node that is not a one-sided bound ships with its own registered study ([F31](#f31-inference-at-a-boundary-node-estimate)) |
| `X313-one-cluster-arm` | the ATT cell `clustered_arm_calibration/site24__att__shipped` of `clustered-arm-reference`: 24 clusters with the treatment assigned by cluster | reading `predicted shortfall`, declared before the run. At cluster counts under 2 the ATT covers 0.9363, with a 99% lower end of 0.9325 against 0.935. The shortfall sits at counts under 1.3 (0.911), where one cluster holds nearly the whole reference arm, and from 1.3 to 2 it covers 0.967. The ATE and the arm means pass on the same fits, and each of these ATT fits is `experimental` with a reason that says one row or cluster holds most of the arm. Closes with part (d) of [F44](#f44-inverse-propensity-arm-intervals-below-the-support-floor) |
| `X343-event-free-visits` | six cells of `projection-thin-cells`: `rows_hazard` for V and A V, and `rows_competing` for V and A V of each cause | reading `withheld by design, conservative`, declared before the rerun. With 60 thin rows over four visits, about 24 of them treated, some visit often has no event among the rows that decide a coefficient. The rule on [rows of one outcome value](technical-reference/inference.md#rows-of-one-outcome-value) then withholds the interval: 8.5% of the attempts of `rows_hazard` and 22.3% of those of `rows_competing`, against a gate of 1%. The kept fits are those with more events. In `rows_hazard` they cover 0.954 and 0.955. In `rows_competing` they run wide for A V: coverage 0.968 and 0.972, and SE ratios of 1.070 and 1.122. No interval is short, and the rule cannot tell these samples from those in which the interval misses. With 140 and 200 thin rows the same laws withhold under 0.1% and pass every gate ([`working-model-few-events`](technical-reference/method-evidence/working-model-few-events.md)). A standing record of an accepted limit, which gates no release |
| `X238-rare-clusters` | seven positive `few_cluster_reference` cells of `clustered-site-composition` on its law where a tenth of the clusters respond to treatment, five at clusters of 30 to 140 rows: `ate` and `ey1` in sample and stacked at 26 clusters, and `ey1` in sample at 52. The other two are `ey1` in sample and stacked at 26 equal clusters. The study was declared `reporting` before the run | reading `predicted shortfall, diagnosed`. The declared route (`cell_reading` in `tests/studies/clustered_site_composition_properties.py`) calls them suspected defects, because two of its clauses read the leverage factor that [Clustered arm estimates](technical-reference/inference.md#clustered-arm-estimates) replaced. The diagnosis finds none: a simulation with a variance computed by hand covers no more than these cells do. Coverage is 0.8662 to 0.9033, and its 99% lower end is below the 0.90 floor. The misses fall in the draws with few responding clusters, and the RMS standard error is 1.00 to 1.02 empirical SDs. The cells are a stated limit of `T11.in_sample` and `T11.stacked`. No repair is owed: no rule on the sample can find a kind of cluster it does not hold ([F28](#f28-finite-sample-limits-of-clustered-intervals)) |
| `X54-training-floor` | the positive `fold_variance_calibration` cells of `few-cluster-fold-variance` below their configuration's training floor (the propensity estimated or declared known), declared `reporting` before the run. The pilot predicts both cells with 2 training clusters in each configuration and the known `equal10__v2_j8` (`PREDICTED_RED_OWNERS` in `tests/studies/few_cluster_fold_variance.py`) | reading `training-floor limit` for a red below the configuration's predicted floor (4 estimated, 6 known: `PREDICTED_FLOOR`). Fitted on 2 or 4 training clusters, the nuisances leave coverage outside the band or withheld and lost draws that pull all-draw coverage below 0.90. Reading `finite-sample (plug-in sizing)` for a red at or above the predicted floor, or for a red count above a count of the same configuration at which every cell passes. That non-monotone pattern is its signature. The plug-in pass figures size the run at 1.000 (estimated) and 0.997 (known), but the Jeffreys-predictive figures, which carry the pilot's uncertainty, are 0.718 and 0.646 (`PREDICTIVE_FAMILY`), so such a red is a chance the declaration names. Either reading holds only a red whose variance-ratio lower end passes and that sits below the measured floor, as `declared_route` in `tests/studies/few_cluster_fold_variance_properties.py` reads it. A red at 24 training clusters leaves no floor. It is a defect suspect unless a diagnosis recorded in `NO_DEFECT_DIAGNOSES` finds no defect. Then the configuration ships no `MINIMUM_FOLD_TRAINING_CLUSTERS` entry, its estimates keep only the cluster-count floor (`few_cluster_plugin` below 10 positive-mass clusters today, and the measured `CLUSTER_INTERVAL_FLOORS` once X54 part (a) ships them), the evidence page and F28 record "no certified training count" for that configuration with the cell's readings, and the owner holds the red under the finite-sample reading. A red variance-ratio lower end and a deflated or IID control that does not do its job are not held: they are a defect suspect or withhold the configuration's licence. In the first registered run `declared_route` read a training floor of 4 in both configurations and held the estimated `cluster_covariate__v2_j4` and `equal10__v2_j4` and the known `equal10__v2_j4` under `training-floor limit`; no finite-sample reading arises. The known cells `cluster_covariate__v2_j4` and `equal10__v2_j8`, predicted red, passed. `MINIMUM_FOLD_TRAINING_CLUSTERS` ships the floors, and a fold-evaluated estimate below them takes `few_cluster_plugin`. In the run at release 0.2.12 the intervals were too wide and every positive cell passed. In the rerun with the rule of [Clustered arm estimates](technical-reference/inference.md#clustered-arm-estimates) the owner holds the estimated and the known `equal10__v2_j4` under `training-floor limit`, and `X313-fitted-propensity-floor` holds the estimated `cluster_covariate__v2_j4`. That red makes the estimated route a defect suspect, which by itself ships no floor. The library keeps the floor of 4 on the recorded diagnosis |
| `X313-fitted-propensity-floor` | the cell `fold_variance_calibration/cluster_covariate__v2_j4__t_reference` of `few-cluster-fold-variance`: a propensity fitted on 2 clusters | reading `training-floor limit, diagnosed`. The declared route calls it a defect suspect, because its variance ratio of 0.903 has a 99% lower end of 0.858 against 0.8649. The diagnosis finds no defect: the same draws and variance rule with the propensity known read 1.00, and the propensity fitted on 2 clusters adds 16% to the variance of the estimate and 5% to the mean squared SE. The cell lies below the shipped floor of 4 training clusters, where a fit takes `few_cluster_plugin`. Closes with a variance that reads the error of a fitted propensity at 2 training clusters, or with a refusal there |
| `X315-calibrated-variance` | four contrasts of `canonical-multi-arm-tmle` (`ate`, `or` and `rr` of medium against high, and `rr` of low against high) and the two `binary_unbalanced` ATC bounds of `omitted-variable-bound-plugin-se`, and three design-I cells of `case-control-known-prevalence` (`ey0` at one and three controls per case, `rr` at one), and the three augmented case-cohort calibration cells of `two-phase-tmle`, all from the re-run of 0.2.12 | reading `over-wide, conservative`. The calibrated propensity adds about 2 percent to the standard errors of the multi-arm study and about 1 percent to those of the two bounds, and moves no estimate. Refitted draws with the calibration off return the earlier standard errors. The multi-arm SE ratios are 1.119 to 1.126, with 99% upper ends of 1.200 to 1.203 against 1.2, and R `tmle3` reads 1.093 to 1.098 on the same samples. The bounds read 1.049 and 1.051, with upper ends of 1.069 and 1.071, and pass at n = 4,000 with 1.017 and 1.016 (`tests/diagnostics/x26_red_cells`). The case-control cells read 1.044 to 1.065, with upper ends of 1.076 to 1.098 against 1.07. There the calibration adds 3 to 6 percent on fresh draws (`tests/diagnostics/x315_calibrated_variance`). The two-phase cells read 1.038 to 1.039, with upper ends of 1.070 to 1.072 against 1.07, and the calibration adds 1.4 percent. X315 closed on 2026-12-24 when the twelve misses were accepted without changing the estimator. All twelve cells stay red as a standing record of a known limit. Their intervals were slightly too wide, never too short, with observed coverage of 0.957 to 0.973 |
| `X313-held-factor` | the `interval_calibration/kappa_cubic__ey0__corrected` cell of `ctmle-oat-per-arm-parametric`, from the re-run of 0.2.12 | reading `over-wide, conservative`: SE ratio 1.071, 99% upper end 1.086 against 1.07, coverage 0.961. C-TMLE does not calibrate its variance. The fits that widen the cell carry the sparse-arm label and hold the leverage factor at 3. Closes with [F45](#f45-a-softer-hold-at-the-arm-count-floor) |
| `X352-incremental-power` | the `power/S_ie_x2__alternative` cell of `mediation-incremental`, from its rerun with the interval that counts shared rows | reading `power below its floor, corrected interval`. The indirect effect at doubled odds on law S is rejected in 0.795 of 1,000 draws (99% interval 0.760 to 0.827) against a floor of 0.80. The earlier interval read 0.880 on the same draws. On the 8,000 calibration draws that interval missed the truth on its far side 3.6% of the time, and the new one 2.4%. The declared diagnosis is no defect. The owner accepted the lower power on 2026-12-31, and the study makes no power claim for this effect. It closes when a narrower interval that keeps its coverage passes the cell |
| `X337-few-events` | the `outcome_floor/hazard_fitted__ey0_t1__auto` cell of `outcome-floor-targeting`, the untreated risk by the first of six visits | reading `finite-sample, few events`: red calibration beside green bias, the declaration's own reading. The SE ratio is 0.949 (99% interval 0.927 to 0.973) and coverage 0.9275, on about 20 events that inverse probability weights cut to 13.4. On the same samples the true nuisance functions cover 0.939 and the untargeted one-step estimate 0.935, so fitting and targeting add about half of the loss. Either of those readings would pass the gates. At four times the rows the published fit covers 0.951, with an SE ratio of 1.018 (0.977 to 1.071). The estimate hardly moves when the floor does (`tests/diagnostics/x337_outcome_floor`). It closes when an interval for a risk with few events covers at this count |
| `X335-rare-arm-withheld` | the `coverage/R1` cell of `learned-regimen-fold-covariance`: treatment rare at both nodes | reading `declared limit`, forecast by the pilot. The package withholds the interval of 7,259 of 64,000 fits under `truncated_cumulative_plugin`, against a limit of 2%. The withheld intervals would cover 0.870 and the shown ones cover 0.940 with an SE ratio of 0.973, so the rule withholds the worse fits. It closes when a fit at this rarity gives an interval that covers |
| `X335-adaptive-long-se` | the `coverage/U10` cell of `learned-regimen-fold-covariance`: three nodes with adaptive learners | reading `declared limit`, forecast by the pilot. The SE ratio is 1.047 (99% interval 1.016 to 1.079, against a limit of 1.07) beside coverage of 0.958. The covariance term makes the SE longer than the estimate needs, and no check has established why. One possibility, not tested, is that the term is not centred where the rules settle. It closes when a variance with the covariance between the folds reads inside the band here and keeps the coverage of the cells where the rules do not settle |
| `X337-overfitting-control` | the `crossfit_overfitting/in_sample_control` and `crossfit_overfitting/cross_fitted_mtp_ltmle` cells of `longitudinal-mtp` | reading `control without power`. The control fits an interpolating ensemble in sample and has to understate its standard error. Its SE ratio is 1.199 (99% interval 1.177 to 1.221) against a ceiling of 0.75, its coverage 0.9604, and the paired coverage gain 0.009 to 0.020 against a floor of 0.15. Before the resolved outcome floor it read 0.678 and 0.652, because the fixed clip at 0.0005 turned a perfect in-sample fit into false residuals. The cross-fitted cell passes its own rule and is red through the joint clause alone. No support row cites the pair ([`tests/unit/test_longitudinal_mtp_reading.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/unit/test_longitudinal_mtp_reading.py)). The margins stay. The owner closes when a new in-sample control, whose power a pre-run probe shows on fresh draws, is declared and the pair passes |

## Detailed implementation contracts

The sections below give one contract for each open item. Their physical order does not override
the tiers of the main roadmap.

### X106. Scaling and efficiency of the shipped TMLE paths

A benchmark of the public estimators, assessments and plots at 100,000 to 1,000,000 subjects found
million-row paths for point TMLE and the longitudinal engines with explicit learners, and
avoidable allocations and repeated work elsewhere. Continuous-time survival allocates hazards of
shape `(2, J, n, M)` over every distinct event time; targeting curves build `(draws, units)` key,
order and mask matrices before reducing them; the binned density and dose-response quadrature
designs grow faster than the sample; the constant-cell check of a projection effect curve is
quadratic in the number of modifier patterns. This item removes those costs without changing any
default learner, fold count, draw count, bin rule or time grid.

Each change is one of four kinds. An equivalent implementation returns the same results, bitwise
where it can and otherwise within a declared tolerance, with every selection, status and refusal
unchanged on a replay of committed study replications. A display limit changes only what a plot
draws, and its default draws what it draws today. A memory guard refuses before allocating when its
predicted peak exceeds the budget, names both, and takes a `max_memory_bytes=` override. A sampled
analysis is a separate opt-in option whose result describes the sampled procedure and needs its
own registered study.

| part | what to change | kind |
| --- | --- | --- |
| (a) exact hot paths | fixed-size digests for duplicate covariates. Delivered: the projection constant-cell check exits when patterns outnumber terms; Breslow event counts come from one grouped count; the weighted AUC fills tie blocks without a loop. A shared sort for top-weight shares was measured below any useful gain and dropped | equivalent |
| (b) targeting curves | half samples generated and reduced in draw blocks, with the same draws; a memory guard | equivalent, guard |
| (c) continuous-time survival | delivered: a memory guard, and a walk over blocks of units on the times where some hazard jumps, with the blocks it keeps sized to the budget, so memory grows with $n$ times the targets and results are bitwise equal for risks with the shipped learners. The switched variance's predictable variation runs in the final pass over buffers of units, so a default fit's memory also grows with $n$ times the targets, beside a working term of about 0.4 GB with one cause that does not grow with $n$. Threads over the blocks of a pass remain | guard, equivalent |
| (d) density and dose response | delivered: the binned density fills its pooled hazard design in place, once, and fits scikit-learn's liblinear `LogisticRegression` on a sparse copy where that counts fewer bytes; a dose-response fit keeps the outcome regression at the quadrature doses per fold and reads it in row tiles, and its preflight counts the tiled pass and takes `max_memory_bytes=`. Results are bitwise equal at one BLAS thread. A 100,000-row fit with 10 bins peaks at 752 MiB instead of 2.38 GiB and runs about 1.2 times as fast, and fits of 100,000 rows with growing bins and of 300,000 and 1,000,000 rows that were refused now complete at the default budget. The longitudinal memory guard's four binned and index continuous families were refitted on current peaks, and the guard counts the default learner library's own memory as treatment learner on the binned density route, fitted to traced and resident peaks and checked on a sealed held-out set ([memory](technical-reference/longitudinal-tmle.md#memory)) | equivalent, guard |
| (e) adaptive TMLE | delivered: working-model selection slices each inner fold's held rows once, copies the penalized columns once and computes one Karush-Kuhn-Tucker residual instead of one per penalty, with bitwise-equal results and fits about 5 times faster at 100,000 to 1,000,000 subjects. A compiled lasso solver was profiled at under a tenth of the fit after that change and not pursued | equivalent |
| (f) plots | `max_points=` on `influence`, `max_rug_points=` on the effect `curve`, `max_intervals=` on `zipper`; one prepared nuisance report shared by `calibration` and `learners` | display, equivalent |
| (g) refutation and sensitivity | delivered: the subset test and the band-rank placebo hold one draw at a time, refitting each draw before the next or regenerating it from its recorded generator state after the checks that read every draw, so their memory no longer grows with `n_replicates` and every draw, including later tests' draws, is bitwise unchanged. Delivered from the profiles: a tilt sweep reuses each draw's read-only inputs and arm weights across every $\Gamma$ and evaluates each Newton iterate once, so `tipping_gamma()` runs about 1.6 times as fast from 100,000 to 1,000,000 rows and `missingness_tilt()` about 1.4 times, with identical results; the continuous marginal sensitivity fits its bound sides on the fit's `n_jobs`, about 3.6 times as fast on four cores at 30,000 rows, with identical results and the serial run's warnings. Its quantile regressions take about 93% of that call and are unchanged. The guarded DR-TMLE truncation curve was profiled: a memo of refits would be exact only for learners known to be pure, so it was not adopted. `planned_refits()` counts the refits and learner fits of a `refute()` call before it runs, through each estimator's refit preview, which `StructuralNestedMean` now has too. `refute(checkpoint=RefutationCheckpoint(directory))` stores each finished draw of the five long tests, so a stopped call resumes and returns the uninterrupted report bit for bit, and `progress=` reports each draw. Refits of a point fit that built a simultaneous band, and the future-treatment control fit, no longer build a band no refutation reads, with every reported number identical; a clustered point plasmode computes its cluster members once; a static regimen's plasmode truth resolves the regimen once rather than per simulated history; the negative-control and future-treatment details name the control's learner and family. Assessed and below the practical threshold, with the measured targets in the X106 G5 packet: the noise draw, the negative-control validation, the generated-outcome draws, the iid point plasmode and the measurement-error resample | equivalent |
| (h) sampled refutation | delivered: `refute(sample_limit=m)` draws a simple random sample of `m` units (whole clusters on a clustered fit, whole trajectories on a panel or survival fit) from its own child of the root seed, refits the stored estimator on it, and runs every test on that sampled baseline exactly as on any `m`-unit fit, for every family `refute` admits. Under i.i.d. units its verdict has the distribution of the full-data verdict at `n = m`, so a verdict prints only where a registered rule covers `m` units; the registered study `refuter-sampled` reads size and power by `m` and `m/n`: the nine size readings reject in 4.4% to 5.8% of 1,000 null trials, every sampled rate lies within 0.05 of the full rate at `n = m`, i.i.d. and in whole clusters, and a reference that reads the full fit's standard error rejects in 79% to 88% of null trials. At 300,000 rows a limit of 20,000 makes the default battery about 12 times as fast, and its extra baseline refit adds about 4% to refuting a fit of the sampled rows directly | sampled analysis |
| (i) fit budget | delivered: `IdentifiedEffect.planned_fits` and `CausalStudy.planned_fits` count the nuisance fits and Super Learner candidate fits `estimate` would make, without fitting. A count is exact where the fit fixes it and an upper bound where it depends on draws or fitted values. The preview refuses what `estimate` refuses before its first learner, or names the checks it leaves to the fit | information |
| (j) longitudinal and survival retention | released candidate states in `SurvivalCTMLE`; shared arrays and released training state in the LTMLE family; streamed summaries for the weights plot and the regimen MSM. Delivered: the LTMLE family's horizons share one read-only copy of each regimen mask, cumulative mechanism product and clever covariate while a record holds it, which cut the memory an eight-node survival fit retains at 100,000 rows from 659 to 379 MiB with identical results; hazard LTMLE keeps one horizon's targeting state at a time, which halves the traced peak of an eight-horizon fit at 100,000 rows (861 to 443 MiB) with identical results, and `LTMLE(max_memory_bytes=)` replaces the 2 GiB limit of the multi-node treatment-path guard; the hazard, separable, backward-hazard and drift survival fits keep one read-only clever weight per regimen, which every cause and horizon reads up to its horizon, which cut what an eight-horizon hazard fit retains at 100,000 rows from 243 to 158 MiB with identical results; a hazard fit with treatment at several nodes and no covariate after baseline counts its held cells by treatment path instead of building an indicator per unit, node and path, which cut the traced peak of a twelve-node fit at 10,000 rows from 560 to 81 MiB, and from 162 to 78 MiB where treatment rarely switches (the saving grows with the number of distinct observed treatment paths), with identical results; `LTMLE`, `SDR` and `IPSI` predict the peak memory of the whole call before any learner, from the units, nodes, regimens, horizons, causes, folds, design width, density bins, repeats, bootstrap replicates and workers, and refuse a call whose prediction exceeds `max_memory_bytes=` or the memory available, with admitted fits unchanged; `SurvivalCTMLE` scores each candidate at one arm and the nodes up to the horizon, and builds a whole fit only for the best one of a pass, which cut one-horizon fits of 20 nodes to between 0.33 and 0.42 of their time at 4,000 to 30,000 rows and 5 to 20 covariates, with identical results | equivalent, guard |
| (k) C-TMLE, DR-TMLE and point TMLE | cached fold-local inputs, fewer slab and arm-design copies, shared nuisance state across targets. Delivered: the default Mammen band writes its multipliers in two exact passes, so the band, most of a conditional effect fit, takes about half as long, and reading its random words straight from the generator makes it about 1.4 times as fast again at 100,000 rows (1.15 times at a million), all with the same draws. Point TMLE builds each fold's counterfactual rows from the shared covariates when a learner needs them, in place of a full copy of the design per treatment level, which cut peak memory by a quarter at 300,000 rows and 50 covariates with identical results. The EP learner's size search, and the EP rule learner's, evaluate the largest sieve member once per set of rows, read each smaller size's columns from it and read the debiasing inputs once per nuisance fit: with identical results, the learner's own work runs about 1.2 times as fast at 100,000 rows and peak memory at a million rows falls by 8%. Reusing basis cross-products was measured below any useful gain on linear and spline bases at 100,000 rows and dropped. The C-TMLE candidate search reads each row's observed-arm column in one vectorized pass instead of a Python loop over rows, which makes greedy fits about 1.24 times as fast from 100,000 rows to a million, with identical results. Each C-TMLE selection record now counts, per search branch, the candidate fluctuations, treatment-mechanism fits and fluctuation solves the search did. The searches run the selection folds before the path on all rows, hold the arrays of one position of a path at a time, and build a fold's design at each treatment level only while a model predicts on it: at 100,000 rows the memory above the input fell from 693 to 276 MB for an ordered search over 100 covariates and from 2,104 to 235 MB for a lasso search over 20, with identical results and about the same run time | equivalent |
| (l) assessment cache | delivered: an optional `max_bytes` budget on `result.assessment_cache` drops, least recently used first, only the answers that compute again bit for bit from the stored fit, and keeps every refit and every answer that draws a seed, fits a learner or runs in parallel. With six omitted-confounder requests on a million-row fit, a 64 MiB budget kept 46 MiB where the unbudgeted cache held 153 MiB; with no budget nothing changes | equivalent |

Acceptance: each change carries a matched baseline and candidate comparison on the same data,
learners, folds and seeds, with a practical gain and nonregression limits fixed before the runs,
and witnesses that fail when the change alters a result it claims to preserve. Acceptance covers
the measured configurations only.

### X58. Per-arm outcome-adaptive C-TMLE intervals with a parametric outcome

Parts (a) to (d) are delivered ([delivered items](roadmap-delivered.md)): the per-arm
outcome-adaptive design with `ParametricOutcome` and `ParametricMechanism` reports a
stacked-equation interval in sample and cross-fitted, at two or more arms, with known fixed
weights, the population targets and the simultaneous band.
[Parametric per-arm intervals](technical-reference/collaborative-tmle.md#parametric-per-arm-intervals)
states the contract, and `per_arm_parametric_support` names the first requirement a fit does not
meet. [F19](#f19-outcome-adaptive-c-tmle-generated-design-inference) keeps the flexible outcome
learner, the shared design, local uniformity, the compositions outside this contract and the
committed red cells.

This item holds what the stack leaves without evidence. Each refusal or status that names X58
points at one of these requests.

| part | request | the evidence that reopens it |
| --- | --- | --- |
| (e) | a cross-fitted interval at a fold count other than 5 that `per_arm_parametric_support` admits, or with `repeats` other than 1 or 3 | a registered measurement at that count. `ctmle-oat-per-arm-parametric-crossfit` measures 5 folds at 1 and 3 repeats, and the fit lists the unmeasured count as an `inference_gap` condition |
| (f) | supported intervals at four or more arms, with estimated weights, for a weighted in-sample fit at three arms, and for repeats with weights | support rows from a registered study. These fits report the `experimental` label today |
| (g) | an interval for an estimate whose arm stack failed on the sample (`stack_failure_plugin`) | a stack that stays defined when the fluctuation does not converge, a diagonal block of its Jacobian is numerically singular, or the solver path meets the outer re-shrink, with a witness on such a sample |

The roadmap at the commit in [delivered items](roadmap-delivered.md) keeps the derivation, the
routes compared and the acceptance list that parts (a) to (d) met. Each part here meets the same
acceptance: a written expansion of the changed contribution, a mutation that fails when it is
removed, and a registered repeated-sampling study declared before its run.

### X2. Replicate-weight designs

Delivered for point treatments: `replicates=` (`ReplicateDesign`) declares BRR, Fay, JK1, JKn,
bootstrap or `"other"` replicate columns, and `Inference(replicate_variance=)` reads them
linearized or by refit ([replicate weights](technical-reference/replicate-weights.md)). The
registered [replicate-weight study](technical-reference/method-evidence/replicate-weight-tmle.md)
measured point `TMLE` arm means and the ATE and kept the df floor at 15.

Interval support
requires the stacked linearized rows of `T59` with declared bounds. Both in-sample routes
read experimental without bounds ([validation](technical-reference/replicate-weights.md#validation)).

Delivered over time: the longitudinal designs take `replicates=`, `LTMLE`, `SDR` and `IPSI` read
the linearized variance, and in-sample parametric-role `LTMLE` reads the refit
([longitudinal and survival fits](technical-reference/replicate-weights.md#longitudinal-and-survival-fits)).
The registered [LTMLE replicate-weight study](technical-reference/method-evidence/replicate-weight-ltmle.md)
supports in-sample `LTMLE` regimen means and their difference on BRR and JKn by both routes, in
the configurations of rows `G67`. Open: the R comparisons of the variance arithmetic, for the
point and the longitudinal studies.

### X36. Projected variance for AdaptiveIPTW with a declared parametric mechanism

An `AdaptiveIPTW` fit with an estimated treatment or missingness mechanism reports a point estimate
and the status `estimated_mechanism_plugin`. Theorem 1 of van der Laan (2012), WP302, needs a term
that is linear in $g_n - g_0$ to vanish. The term vanishes when the reduced regression is a
function of the true $g$, or when the fitted $g$ is a function of the true one. No fit can check
either condition. [The contract page](technical-reference/adaptive-iptw.md#when-an-interval-is-reported)
gives the derivation.

This item gives an interval for a declared fixed-design parametric mechanism, in sample. The
influence curve is $IC_{Th1} - \Pi(IC_{Th1} \mid T_g)$, where $T_g$ is the tangent space of the
mechanism model. It is the Theorem 1 curve with its projection on the GLM score removed. A stacked
M-estimation of the GLM score and the IPTW equation computes it.

The base result is the projection
theorem for an estimating function that is unbiased over a parametric nuisance model. WP302,
Section 2.1, states it for the untargeted IPTW. A planning simulation outside the repository gave
a projected standard error ratio of 0.97 to 1.00 and a coverage of 0.942 to 0.949. No repository
artifact records it yet.

| part | request | step |
| --- | --- | --- |
| (a) | an interval under a declared parametric mechanism | the curve that includes the estimation term of the mechanism, derived for a main-terms GLM |
| (b) | a status for each parameter, in place of one status for each fit | a per-parameter status table (`PARAMETER_STATUSES`). A fit that mixes a known and an estimated key could then report an interval for the known key. Today a fit has one status, and a user fits the known keys on their own |

Acceptance: a contract row on the AdaptiveIPTW page; an exact-law witness of the term with a
nonzero value; a `Q_r`-basis misspecification
term or a full stacked sandwich; a registered coverage study with its own calibration cells. The
item does not cover super learners or cross-fitting. The record of the
status names this item as `reopened_by`.

### X5. Natural and interventional mediation effects

`MediationTMLE` ships the static interventional effects of Díaz, Hejazi, Rudolph and van der Laan
(2021), with a binary intermediate confounder, and the natural effects without one, validated by
the gated [`mediation-static`](technical-reference/method-evidence/mediation-effects.md) study. It
also ships the incremental (IPSI) direct and indirect effects of Hejazi, Rudolph, van der Laan and
Díaz (2023) for a binary treatment, validated by the gated
[`mediation-incremental`](technical-reference/method-evidence/incremental-mediation-effects.md)
study, with the reporting
[slow-g study](technical-reference/method-evidence/incremental-mediation-effects-slow-g.md) beside
it. The static study's comparator, R `medoutcon` at a pinned commit, ran reference-only and every
paired row passes. The incremental study's comparator, `medshift`, is declared at a pinned commit
and its runs are pending; they run locally in a later change and never block. The
[contract page](technical-reference/mediation.md) states the shipped effects.

This item holds the compositions of the shipped effects that a fit still refuses or labels
experimental, and the mediation truncation curve. Each refusal or label that names X5 for missing
work points at one of these requests. A non-binary intermediate confounder is
[F43](#f43-mediation-with-a-non-binary-intermediate-confounder); refutation and sensitivity checks
are [X82](#x82-refutation-and-sensitivity-checks-for-every-estimator) part L and
[X66](#x66-simulated-confounding-beyond-x82-part-f) part (n).

| part | request | base | readiness |
| --- | --- | --- | --- |
| (a) | the truncation curve of a mediation fit | refitting a static fit at other bounds of $g$, $h$ and $r$ needs the fit's configuration kept, as the point curve keeps it | no new theory |
| (b) | supported intervals outside the measured configurations: a three-level treatment, an in-sample fit (`cross_fit=False`), the natural and incremental effects of a bounded continuous outcome, the natural effects on the ratio scale, and, without an intermediate confounder, the interventional effects of a bounded continuous outcome or on the ratio scale | a registered study at that configuration; Theorem 3 of Díaz et al. (2021), and for the incremental effects Theorem 4.1 of Hejazi et al. (2023), need cross-fitting or a Donsker class | no new theory |
| (c) | missing outcomes, weights, clusters and strata on `MediatedTreatment` | the targeting step of both sources fits complete, unweighted, independent rows | natural extension, not yet reviewed |
| (d) | the method settings a mediation fit refuses: a linear fluctuation, the one-step algorithm, other stopping rules, a step bound, the best iterate, fold targeting and evaluation, repeated splits and simultaneous bands | the shipped settings of the point estimators, each needing its own derivation for the mediation tilts | not yet reviewed |
| (e) | incremental effects of a treatment with more than two levels | the multi-level odds shift of `Incremental`; Hejazi et al. (2023) derive the binary case only | needs the multi-level influence function |

Acceptance: each part that ships needs exact-law checks with a nonzero witness of each new term,
a mutation control, and a registered study. Each request that stays refused needs a pre-fit
refusal test.

### X6. Continuous-time survival and competing risks

`ContinuousSurvivalTMLE` ships the one-step TMLE of Rytgaard and van der Laan (2024) for the
risks of competing causes under a binary baseline treatment, with no time grid (X91 part (g)).
The registered study
[continuous-time survival TMLE](technical-reference/method-evidence/continuous-time-survival.md)
gates its default cross-fitted fit at n = 1,000, and
[continuous-time survival restricted means and risk ratios](technical-reference/method-evidence/continuous-survival-functionals.md)
gates the same fit with one restricted horizon, and
[continuous-time survival with one and three causes](technical-reference/method-evidence/continuous-survival-causes.md)
gates it with one cause and with three.
[Continuous-time longitudinal TMLE](technical-reference/method-evidence/continuous-time-longitudinal.md)
gates the default cross-fitted fit of `ContinuousLongitudinalTMLE`, whose treatment and
covariates change at visits. A [comparator
phase](technical-reference/method-evidence/continuous-time-survival.md#the-concrete-comparator-phase)
pairs the archived R `concrete` 1.0.5 with `ContinuousSurvivalTMLE` on the registered law: the plug-ins agree within
1e-5 in `concrete`'s form, and with the event hazards wrong only `cleverly`'s all-unit tilt removes
the bias. This item holds what remains.

| part | what to add | base |
| --- | --- | --- |
| (a2) a corrected interval for the first quartile | the default switched variance (the influence-curve variance raised to the predictable variation where the curve is sparse) shipped with the study `continuous-survival-variance`, which passed its ship rule and set the support floors (`variance_rel_sd` 0.246, share 0.40, 500 units). The first quartile stays experimental under the share floor of 0.40. A Student $t$ at each estimate's own influence-curve degrees of freedom was measured by the study [continuous-time survival early interval](technical-reference/method-evidence/continuous-survival-early-interval.md) on 6,000 fits in each of four gated cells (the 4,000-unit cell among them) and did not ship: it beat a constant widening and a permutation of its degrees of freedom but read no first-quartile gain over the switched interval (99% interval of the gain in mean squared coverage deviation $-5.2 \times 10^{-5}$ to $4.0 \times 10^{-5}$). A shift by the influence curve's skewness, a derivation with no source cited, did not help in exploratory runs, and the full-refit bootstrap of part (d) gives the next reading at the first quartile. What remains is a candidate with a derivation, read against the switched interval. It also owns heavy weights, which both studies report rather than gate: in the held-out cell the switched interval covered as low as 0.835 at the first quartile and 0.874 at the median; no label detects heavy weights, and such estimates read experimental only where their `variance_rel_sd` lies above the floor | [continuous-time survival](technical-reference/continuous-time-survival.md#a-student-t-reference-measured-not-shipped); the early-interval study's `variant-readings.csv` and the switched-variance study's `candidate-readings.csv` |
| (b) four or more causes, and other cause counts with a restricted horizon | the study [continuous-time survival with one and three causes](technical-reference/method-evidence/continuous-survival-causes.md) gates the default fit at n = 1,000 on the registered law with one cause and with a third cause added: its 24 rows and 15 property cells pass, so a fit with one or three causes (`MEASURED_CAUSES`) reads supported from 1,000 units (`CAUSES_N`). Open: four or more causes, which no study measures and which always read experimental, and a fit with one or three causes and a restricted horizon, which reads experimental because the restricted-means study measures two causes only. The exact-law tests in `tests/unit/test_continuous_survival_causes.py` check one and three causes | Rytgaard and van der Laan (2024), Section 3.1, covers any number of causes |
| (c) the band of a fit with restricted means | `curve()`, `contrast()`, `to_dict()`, `ratio()`, `rmtl()`, `rmst()` and `evalue` ship on `ContinuousSurvivalResult`, and `restricted_horizons=` targets each restricted mean. The registered study [continuous-time survival restricted means and risk ratios](technical-reference/method-evidence/continuous-survival-functionals.md) gates the risks, risk ratios and restricted means of a fit with one restricted horizon at the last target time. Its declared band row over every risk and risk difference runs as a second phase after the band thread's PR 2; until then the band reads experimental | the study's declaration in `tests/studies/continuous_survival_functionals_properties.py` |
| (d) a bootstrap | `n_bootstrap=` and `bootstrap_interval=` on `ContinuousSurvivalTMLE` ship the full-refit bootstrap: every copy of a resampled unit shares its cross-fitting and learner-selection folds (`replicate_plan`), the percentile or BCa interval and, with `simultaneous=True`, the studentized band read the replicates, and more than 1% of failed refits withholds them. Every bootstrap interval reads experimental: in sample until the conditions of the bootstrap delta method (van der Vaart and Wellner 1996, Theorems 3.9.11 and 3.9.13) are read first-hand, cross-fitted for want of a theorem (Cai and van der Laan 2020 warn against it). `continuous-survival-bootstrap` is registered: it gates the in-sample fit on the 12 percentile rows at the median and upper quartile by the primary rule (coverage, SE ratio and bias) at 3,200 fits of 500 refits, and all 12 pass on 3,199 fits with coverage 0.940 to 0.951. Every percentile row also meets the reported calibration rule, which the pilot had expected 1.2 to 3.1 rows to miss, and the shrunk-SE control falls below its band on every row ([its page](technical-reference/method-evidence/continuous-survival-bootstrap.md)). `continuous-survival-bootstrap-cross-fitted` is registered too: it reports the default cross-fitted fit on 18 rows at 1,000 fits and gates nothing; on 999 fits the percentile interval covers 0.930 to 0.960 with SE ratio 0.965 to 1.050 ([its page](technical-reference/method-evidence/continuous-survival-bootstrap-cross-fitted.md)). The resampling refutations of [X105](#x105-negative-controls-generated-outcomes-and-resampling-for-continuous-time-fits) can now use the same fold rule. The [exact event times](examples/exact-event-times.ipynb) tutorial's lesson "A second interval from resampled patients" fits `n_bootstrap=500` in sample and reads its interval beside the Wald interval, citing the study; the interval still reads experimental unless this part changes the label | [continuous-time survival](technical-reference/continuous-time-survival.md#the-full-refit-bootstrap); `tests/canonical/continuous_survival_bootstrap/regenerate.py` |
| (e) time-varying fits outside the measured configuration | `ContinuousLongitudinalTMLE` ships the TMLE of Rytgaard, Gerds and van der Laan (2022) for static regimes and declared rules with a binary treatment and covariates that change at irregular visits, with delayed entry (`entry=`) in the hazard learners, a visit cap $K^*_r$ per regime and the influence-curve variance. The registered study [continuous-time longitudinal TMLE](technical-reference/method-evidence/continuous-time-longitudinal.md) gates its default cross-fitted fit at n = 1,000 with two causes on law CT, in continuous time and on whole days, under always, never and the rule "treat when $L(s) = 1$": every gated row passes, both calibration rows among them, and the five exposed rows took no route. A risk or risk difference reads supported inside the measured configuration (`continuous_longitudinal_support`: `LONGITUDINAL_REL_SD` 0.224, event shares 0.092 to 0.244, at least 49 followers, a share past the cap at most 0.189, a weight-floor share at most 0.0019, no bounded jump). Open, each read experimental with this id: another number of causes, fewer than 1,000 units, an in-sample fit, other settings, event shares or sparsity outside the measured ranges, risk ratios, smooth contrasts and the band. A user learner never reads supported | [continuous-time longitudinal TMLE](technical-reference/continuous-time-longitudinal.md); Rytgaard, Gerds and van der Laan (2022), *Annals of Statistics* 50(5) |

A NaN initial hazard jump, which only a user learner can give, is walked, not refused: the jump
bound leaves a NaN cell alone, and the block walk follows the dense walk on it
(`test_a_nan_initial_jump_is_kept_and_walked_as_the_dense_walk_walks_it`). Whether to refuse it
as a learner defect, as the replay check refuses a learner whose predictions change between
calls, is open here and needs its own test rewrite.

### X105. Negative controls, generated outcomes and resampling for continuous-time fits

`refute` on a `ContinuousSurvivalResult` runs the placebo, random-common-cause and subset tests
([X101](roadmap-delivered.md)) and refuses the rest. This item holds
the refused tests that have a construction but no adapter. It starts on demand. Before part (b)
lifts its refusals, the generated-outcome and plasmode verdict rows in `_interpretation.py`, which
name no method today, must exclude continuous-time configurations until a study measures them.

| part | what to add | base |
| --- | --- | --- |
| (a) negative-control outcome | a declaration of a control time-to-event pair, with its own censoring and target times, and a refit on it | the point and longitudinal negative-control readings |
| (b) generated event-time outcomes | `dummy_outcome`, `simulated_outcome` and `plasmode` with an event-time process in continuous time; the shipped survival processes draw per-node indicators on a time grid | the generated-outcome readings of the survival panels |
| (c) resampling refits | `bootstrap_stability` and `bootstrap_measurement_error`. A unit drawn twice must share a cross-fitting fold, and the engine draws its folds from the data | the fold rule of [X6](#x6-continuous-time-survival-and-competing-risks) part (d), which the full-refit bootstrap needs too |
| (d) time-varying continuous fits | `refute()` and the truncation curve on a `ContinuousLongitudinalResult`, which refuse today, as do the refutation items of its `validate()` and `assess()`: an adapter that replays a node pass of `ContinuousLongitudinalTMLE` from the stored estimator and data | the shipped continuous-time refutation; [X6](#x6-continuous-time-survival-and-competing-risks) part (e) |

### X7. Two-phase and outcome-dependent sampling

The point `TMLE` reads a two-phase cohort (`phase_two=`, `phase_one=`, a declared or fitted
sampling probability, a certainty stratum) with the augmented two-phase TMLE of Hejazi, van der
Laan, Janes, Gilbert and Benkeser (2021), and a case-control sample with a known prevalence,
unmatched or matched, with the weights and influence curve of van der Laan (2008)
([two-phase and case-control samples](technical-reference/point-treatment-tmle.md#two-phase-and-case-control-samples)).
The registered studies `two-phase-tmle` and `case-control-known-prevalence` back the support rows
`T-two-phase-tmle` and `T-case-control`. R `txshift` 0.4.0 implements the two-phase correction of
a shift, and its reference-only run pairs every shift draw of `two-phase-tmle`.

This item holds the compositions the shipped designs refuse with an `implementation_gap` that
names X7. Each starts on demand.

| part | what to add | base |
| --- | --- | --- |
| (a) clusters | two-phase or case-control sampling of rows inside clusters (`id=`): the sampling unit becomes the cluster, with $C$ constant within it and $V$ a cluster-level record | the shipped two-phase curve with the cluster as the row |
| (b) other estimators | the designs beside `DRTMLE`, `CTMLE`, `AdaptiveIPTW`, `EP`, `DoseResponseTMLE`, `LTMLE` and the survival designs: each needs its full-data curve shown to be the design weight times a curve at the tilted law | an identity test per estimator, as the point TMLE's |
| (c) other options | `cv_evaluation=True`, `repeats` above 1, learned rules, `msm=`, `incremental=`, effect modification, conditional forms, `strata=`, `intermediate=`, natural-course targets, regimes and `interventions=`, fold or weight targeting, a vector treatment on the density route and the classifier density-ratio route | the identity test of the admitted families |
| (d) the bootstrap | `n_bootstrap` and the bootstrap refutations: a two-phase replicate redraws cohort units and refits the sampling model and both passes; a case-control replicate resamples within the outcome strata or the matched sets | the shipped full-refit bootstrap |
| (e) generated outcomes and the placebo | the generated-outcome refutations, and the placebo of a two-phase fit whose treatment is a phase-one column: an adapter that keeps the original column as a sampling variable, and for case-control generated outcomes a draw that keeps the outcome strata | the shipped refutation adapters |
| (f) omitted-variable and marginal bounds | the omitted-variable bounds and the marginal sensitivity bounds read with the augmented or stratified curve, not the i.i.d.-row variance | the shipped sensitivity catalog |

Out of scope: a second phase that depends on unrecorded variables, which is not identified;
multi-wave adaptive sampling and sampling without replacement, for which no source has been read;
and survey designs with strata and primary sampling units, which [X2](#x2-replicate-weight-designs)
and the survey rows hold.

### X10. Continuous-dose MSM with a second mechanism

`refuse_continuous_msm_mechanisms` in `src/cleverly/msm.py` refuses a continuous-dose MSM fit with a
missing outcome or an intermediate variable, in sample and cross-fitted. The package fits the
continuous-dose fluctuation in weighted form: the covariate $h\varphi(a)$ and the regression weights
$1/g(A \mid W)$ at the observed dose (`build_submodel` in `src/cleverly/estimators/targeting.py`).
The candidate design extends those weights to $\Delta / (g \pi)$, so it needs the second mechanism
at the observed dose only, which `_mechanism_designs` and `_mechanism_columns` in
`src/cleverly/estimators/_nuisance.py` already predict. The targeting step, the influence curve and
the evidence for it are not written.

This item is unwritten work rather than a hard stop. The parameter is well posed. The table gives
the sources that the source audit starts from, and what this project has checked in each.

| mechanism or step | source | what this project checked |
| --- | --- | --- |
| the MSM parameter | Neugebauer and van der Laan (2007) define it as a projection of the dose-response curve onto a working model | only at second hand. Section 1 of Kennedy, Ma, McHugh and Small (2017), *Journal of the Royal Statistical Society Series B* 79(4), 1229–1245, cites them for that projection. This project read that section in the author manuscript, PMC5627792 |
| the response weight | Díaz and van der Laan (2017), Section 2.1 and Equation (1), give it for one arm | the [source audit](references.md#point-treatment-and-stochastic-interventions) of the stacked arm-indexed contract records that locator |
| the intermediate weight | none. The package's [controlled direct effect](technical-reference/point-treatment-tmle.md#missing-outcomes-and-controlled-direct-effects) cites no published derivation. Its evidence is the R `tmle` 2.1.1 comparison of the [controlled direct-effect study](technical-reference/method-evidence/controlled-direct-effect-tmle.md) | the source audit must find a derivation, or record this gap in the contract |
| the coarsening-at-random mapping of a full-data influence function | Kennedy (2020, arXiv:1802.08952) cites Theorem 7.2 of Tsiatis (2006). Baer et al. (arXiv:2306.16571) cite Theorem 8.3 of Tsiatis (2006) and Theorem 1.3 of van der Laan and Robins (2003) | the citing sentences only. This project has not read either book, so each locator is a candidate for the audit |

Match the composition to one published result, or show that it meets the
[Eligibility](#eligibility) conditions. If neither holds, move this item to the future
investigations grid.

Acceptance needs two exact-law Gateaux witnesses: one with a nonzero response weight, and one with
a nonzero intermediate weight. For each weight, a mutation control must drop that weight and fail.
The `continuous` rule of `fit_wide_tilt_refusal` must then name the MSM fit. The cross-fitted fit
stays in [F21](#f21-other-missing-outcome-cv-tmle-variants).

### X11. Learned-policy follow-ups

The [learned-rule contract](technical-reference/point-treatment-tmle.md#learned-rules) estimates one target by one
construction. Each part below is a published follow-up outside that contract. For parts (b2),
(c2), (c3), (c4), (d2) and (j2), the refusal of the request cites the part. No request reaches part (f2b). Each part needs its
own contract, witnesses and registered study before it ships, as the learned-rule value did.

| part | the request that the contract refuses | published source | readiness |
| --- | --- | --- | --- |
| (b2) learned longitudinal regimens beyond the shipped fit | `LearnedRegimen` with a survival, competing or repeated outcome, a node that is not one binary treatment, `msm=`, `SDR`, `IPSI`, another regimen beside it, `repeats` above 1, `n_folds=1`, `weights=`, `id=`, a Markov order or the one-step targeting option; a cross-validated selector as a regression below the last node; a registered study estimand | van der Laan and Luedtke (2015), Sections 2 and 7, and Theorem 5 for `n_folds=1`, cover two time points. The supplement of Luedtke and van der Laan (2016), *Annals of Statistics*, read on 2026-11-04, treats two time points only and states that the general case follows along the same lines. It gives no identification result, influence function or Wald interval for more than two nodes. Luedtke and van der Laan (2016), *International Journal of Biostatistics*, Sections 2.2 and 3.2, nest the second-node rule inside each inner fold of a selector, which is not built. The compositions need their own constructions and witnesses. The value of the learned rules at more than two nodes shipped as the package's own extension ([learned regimens](technical-reference/longitudinal-tmle.md#learned-regimens)), measured at three nodes by the [three-node study](technical-reference/method-evidence/learned-regimen-ltmle-three-node.md). The value of the optimal rule at more than two nodes adds a margin and a no-tie condition at every node and is not part of it | source audit |
| (c2) a learned rule beside another parameter axis, and the simultaneous band of a learned rule with known regimes | `learned_rule=` beside `policies=`, `incremental=` or `msm=`; `simultaneous_bands()` over a known-regime value or contrast, whose default band a fit skips | another axis needs a fit whose one fluctuation solves the score equations of two axes, which no source gives. The band over a data-adaptive value, known regimes and their contrasts follows from the joint normality that part (c) uses, and it needs its own witness | source audit |
| (c3) a contrast of two learned rules | `LearnedRuleContrast(against=...)` or `OptimalRuleContrast(against=...)` holding a second `LearnedRule` | each learned value is a data-adaptive target of its own fold rules. A contrast needs both rule families learned on the same folds, a joint fluctuation of two learned columns and a witness that the difference's curve is the difference of the two curves when both rules move with the data. No source states the joint result | natural extension |
| (c4) a known regime against the natural course | `NaturalCourse()` beside known regimes without `learned_rule=`, in `RegimeMean`, `RegimeContrast` or a longitudinal regimen | the regime fit has no natural-course column. The contrast $\Psi_K - E[Y]$ would carry the regime curve minus $Y - \bar Y$, as the learned-rule fit does, and needs that column outside the regime fluctuation, an exact witness and a registered study. For a static arm, `PopulationAttributableRisk(reference=a)` already reports $E[Y] - E[Y^a]$ | natural extension |
| (d2) rule learners over more than two arms | `LearnedRule(loss="blip")` or `LearnedRule(loss="weighted_classification")` on a treatment with more than two arms | Luedtke and van der Laan (2016), Sections 4.1 to 4.3, state both losses for a binary treatment. A multi-arm pseudo-outcome loss needs a source that this project has not read | source audit |
| (f2b) the online estimator of the value of the optimal rule | no request reaches it | Luedtke and van der Laan (2016), *Annals of Statistics*, Section 5.1 and Theorem 2: an online one-step estimator whose Wald interval holds at an exceptional law. It is another estimator of the target of part (f). The 2021 correction (DOI 10.1214/20-AOS2031) repairs the proof of Lemma 6 and strengthens the step from (C6) to (C7), Theorem 7 and the sufficient conditions for (C4) and (C5) to almost-sure versions, so this part reads the paper with it | published support |
| (j2) rule learners with an intermediate | `LearnedRule(loss="blip")` or `LearnedRule(loss="weighted_classification")` with `intermediate=` | the shipped pseudo-outcome does not read $Z$. The rule at $Z = z$ needs $1\{Z = z\}(2A - 1)/(g\,q)\,(Y - \bar Q(A, z, W)) + \bar Q(1, z, W) - \bar Q(0, z, W)$, the first-node loss of Luedtke and van der Laan (2016), *International Journal of Biostatistics*, Section 4, under the static later rule, and its own exact witness | natural extension |

A rule learned on separate training data and frozen before evaluation is a known rule.
`Rule(..., rule_kind="known")` and `DynamicRegimen(..., rule_kind="known")` evaluate it, and the
interval targets that rule conditional on the training data. A report that selects the best of
several estimated rules changes the meaning of the reported value
([F27](#f27-learned-policy-value-outside-the-published-conditions)).

The [hard-stop review](technical-reference/hard-stop-review.md) moved two of its rows here.
Part (c2) covers a learned rule beside another parameter axis. Under condition C3 in its
fixed-limit form (van der Laan and Luedtke 2015, Theorem 6) the fixed-dimension stack carries that
case, and it shares the source audit of part (c2). Its row on `intermediate=` was part (j), which
ships for the plug-in rule.

Part (b) now ships for two or more nodes: `LTMLE(regimens=LearnedRegimen())` estimates the
stacked value of the rule sequences learned inside each training fold
([learned regimens](technical-reference/longitudinal-tmle.md#learned-regimens)). The gated
[learned-regimen study](technical-reference/method-evidence/learned-regimen-ltmle.md) calibrates
the curve interval on one censored law. The gated
[three-node study](technical-reference/method-evidence/learned-regimen-ltmle-three-node.md)
and [adaptive study](technical-reference/method-evidence/learned-regimen-ltmle-three-node-adaptive.md)
also predate the covariance between folds. Every learned regimen reads experimental.
Part (b2) holds the refused compositions.

The learned-rule value now also runs with fold-specific targeting, known observation weights and
clusters ([learned rules](technical-reference/point-treatment-tmle.md#learned-rules)).
The [compositions study](technical-reference/method-evidence/learned-rule-compositions.md)
measures each setting. No cell measures a fold-evaluated fit with unequal cluster
sizes, or any fit with both weights and clusters.

Every fit of the learned rule's own value, in this part and the parts below, reads experimental, because
its interval can under-cover at small effects
([the label](technical-reference/point-treatment-tmle.md#the-label-of-a-learned-rules-value)).

The stacked report (`cv_evaluation=False`, the default `CrossFitting()`) of part (e) now ships
([the stacked report](technical-reference/point-treatment-tmle.md#learned-rules)). It weights
fold $v$ by its share $W_v/W$ of the weight mass and centres the curve at the pooled estimate, as
Nordland and Holst (2026), Algorithm 4, does. The
[stacked study](technical-reference/method-evidence/learned-rule-stacked.md) calibrates its
interval with the plug-in rule at n = 2,000 with ten folds on rows, with a known weight, and with
200 clusters whose size rises with the outcome effect, each with pooled targeting and
`repeats=1`.

The stacked study's cluster cell, with unequal cluster sizes, passed the rule declared before the run. The fold-evaluated report
keeps the `unequal_clusters` qualifier, because its ratio bias grows as $V/\sqrt{J}$ in SDs. On
the same draws it sits about 0.11 SD below its target, inside the bias margin. A stacked fit with
strata, fold targeting, a rule learner, `repeats` above 1, or weights with clusters is not
measured. Its omitted-variable point bound weights each fold rule by its fold's share of the
weight mass.

The in-sample fit of part (a) now ships
([one rule fitted on all rows](technical-reference/point-treatment-tmle.md#learned-rules)).
`cross_fit=False` learns one rule on every row and estimates the value of that full-sample rule,
a different target, under the Donsker condition of van der Laan and Luedtke (2015), Theorem 5.
Its key reads the learner families. The
[in-sample study](technical-reference/method-evidence/learned-rule-in-sample.md) calibrates the
plug-in rule with a parametric outcome and treatment learner at n = 2,000. Its point leans +0.16 and +0.21 error SDs optimistic there, and a
parametric rule that does not settle (C3a) leans further, which no check detects. An adaptive
learner warns.

No cell measures an adaptive learner, or a fit with a rule learner, known treatment
probabilities, weights, clusters or strata. Every remedy that offers the in-sample fit to a
learned-rule caller names the change of target.

Contrasts with known regimes, part (c), now ship
([contrasts with known regimes](technical-reference/point-treatment-tmle.md#learned-rules)).
`learned_rule=` beside `interventions=` adds each known regime as a column of the fit's regime
set on the same folds, and reports its value and its contrast with the learned rule. The
contrast's curve is the difference of the two curves, by the joint normality of the two
asymptotically linear estimators, a step no source states. A static arm is spelled
`Static(a)`, and arm estimands keep their refusal.

The key carries the qualifier `known_regimes`. The
[contrast study](technical-reference/method-evidence/learned-rule-contrast.md) calibrates the
plug-in rule beside `Static(1)` and `Static(0)` on rows at n = 2,000 with ten folds under either
report. Under a
misspecified treated arm it measured coverage at or above 0.92 with a correct maximum-likelihood
$g$, not a conservative interval. Weights, clusters, strata, fold targeting, a rule learner,
several splits, the in-sample fit and supplied treatment probabilities beside known regimes are not
measured. The simultaneous band and another parameter
axis are part (c2): the fit skips its default band and `summary()` says why, and
`simultaneous_bands()` refuses those estimates. The point bound of a contrast reads the difference
of the two representers.

The typed spelling of part (c) ships as `LearnedRuleContrast(against=...)` and
`OptimalRuleContrast(against=...)`, the engine fit bit for bit (X123 (d)). The comparators widen
to known `Stochastic` regimes and to `NaturalCourse()`, current practice, whose mean $E[Y]$ sits
outside the regime set and the fluctuation. A stochastic regime keys the qualifier
`known_stochastic_regimes` and the natural course the qualifier `natural_course`. The natural-course
contrast has no conservativeness result under a misspecified outcome model with a fitted $g$. The
study [`learned-rule-contrast-comparators`](technical-reference/method-evidence/learned-rule-contrast-comparators.md)
passed every verdict under each report.

The plug-in rule over more than two arms, part (d), now ships
([more than two arms](technical-reference/point-treatment-tmle.md#learned-rules)). Each fold's
rule is $\arg\max_a \bar Q_{nv}(a, w)$ over every arm, a tie going to the lowest arm code, as in
Nordland and Holst (2026), Sections 3.1 to 3.4. At two arms it is the binary rule bit for bit.
C3 for the argmax, no tie between the top two arms of the learner's limit on a set of positive
mass, is the package's own step, because the sources are silent on multi-arm exceptional laws.

The stored fold rules are `int8` arm codes, and the key's treatment reads `arms3` at three arms.
The [three-arm study](technical-reference/method-evidence/learned-rule-arms.md) calibrates the
plug-in rule over three arms under the fold-evaluated report on rows at n = 2,000 with ten folds,
on one law whose learners' limits meet the no-tie condition. Its support row was withdrawn first: when one
arm's outcome regression is misspecified, the cell that claims coverage at or above 0.92 fails
under the shipped logit interval of a bounded mean (owner `learned-rule-arms-coverage-draws`). Four or more arms, and three arms with weights, clusters, strata, fold targeting, several splits, the stacked report, the
in-sample fit or known regimes, are not measured. The rule learners over more than two arms are
part (d2). The omitted-variable point bound averages the fold rules over every arm.

The learned rule with an intermediate held at each level, part (j), now ships for the plug-in
rule ([an intermediate held at each level](technical-reference/point-treatment-tmle.md#learned-rules)).
`intermediate=` reports one result per level $z$, and each level learns its fold rules from the
outcome regression at $(a, z)$: the best treatment given $Z = z$, not the best pair. The clever
covariate is the shipped controlled-direct-effect covariate at that rule, and van der Laan and
Luedtke (2015), Section 2 and Theorems 5 and 6, license a rule class with a constant component.
The key's missing-data axis reads `intermediate`.

The gated
[intermediate study](technical-reference/method-evidence/learned-rule-intermediate.md) calibrates
the fold-evaluated report on rows at each level at n = 2,000 on one law with correct logistic
models, and the known rule through the same
fold-evaluated controlled-direct-effect path reads supported (row `T48`). The stacked report,
the in-sample fit, fold targeting, several splits, weights, clusters, more than two arms, known
regimes beside the rule and a known $g$ are not measured. Rule learners with an intermediate are
part (j2). On the method layer `LearnedRuleValue(intermediate=z)` with
`PointTreatment(intermediate=...)` fits the same engine fit and reports level $z$ (part (j3)). The
placebo of a level reads against a TMLE of $E_W E(Y \mid Z = z, W)$ with the intermediate as the
treatment, descriptively, and `simulated_confounding` replays the rules frozen at the level. The
value of the optimal rule at a level runs too, and so does the point bound at each level.

The value of the optimal rule, part (f), now ships
([the value of the optimal rule](technical-reference/point-treatment-tmle.md#learned-rules)).
`OptimalRuleValue`, or `estimands=["ey_optimal_rule"]` on a learned-rule fit, reads the
learned-rule estimate as an estimate of the fixed parameter $\Psi_{d_0}(P_0)$, as van der Laan
and Luedtke (2015), Section 7.2, last paragraph, licenses under a limit rule equal to the optimal
rule, a non-exceptional law and a fold-average regret of order $o_P(n^{-1/2})$. An estimated
$g$ is admitted on the decomposition into the learned-rule claim and the regret. For the plug-in
rule the regret reads only the outcome regression; for a pseudo-outcome rule learner its rate also
depends on $g_n$. Its key's family is `P12`.

The
[optimal-value study](technical-reference/method-evidence/learned-rule-optimal-value.md)
calibrates the fold-evaluated report on rows with known $g$ at n = 2,000 with ten folds, on one
law where a correct parametric outcome model meets the three conditions. The estimate falls short
of $\Psi_{d_0}$ by the regret, which is $O_P(1/n)$ there (mean 0.00138, about 0.09 estimate SDs),
and a learner whose limit rule is not the optimal rule misses $\Psi_{d_0}$ (coverage 0.09 at
n = 2,500). The study also reports an estimated-$g$ cell and a partially exceptional law, with no
claim. The interval now adds an
[allowance for the regret](technical-reference/point-treatment-tmle.md#learned-rules), and the
[study of that allowance](technical-reference/method-evidence/learned-rule-optimal-regret.md) measures
it. The interval covers 0.957 to 0.971 in the gated settings, as little as 0.911 for a contrast at small
effects, and 0.324 for the value with a model that BIC picks.
Every fit of the optimal value reads experimental, because where effects are small the interval can
miss more often than its level allows, and no number of the fit shows whether it does.

Weights (the optimal value of the weighted population), strata (each stratum's
optimal value), known regimes (the contrasts `ate_optimal_rule`), the in-sample fit and an
intermediate held at a level run too. The
[optimal-compositions study](technical-reference/method-evidence/learned-rule-optimal-compositions.md)
calibrates each with known $g$ at n = 2,000, under weights with the weighted population's own
mechanism supplied. The
[omitted-variable bound](technical-reference/validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)
of the optimal value is an asymmetric point bound, whose lower side is the learned-rule bound and
whose upper side adds the bound over every rule, and its `simulated_confounding` relearns the rule
in each cell, beside known regimes or a natural course, with strata and at a level of an
intermediate. The online estimator that holds at an exceptional law is part (f2b).

With `repeats` above 1 on rows the fit reports
the mean over the splits ([the mean over splits](technical-reference/point-treatment-tmle.md#learned-rules)).
The [split-mean study](technical-reference/method-evidence/learned-rule-split-mean.md) measures
an unweighted fit with pooled targeting. A weighted or fold-targeted fit
at `repeats` above 1 was not measured. The median of split estimates estimates no defined
parameter, so no setting reaches it. Part (i2) is what remains of the splits part.

Weights declared estimated (`weights_estimated=True`, part (k2)) now run with the conditional
reading that the ordinary TMLE gives them: the target is the value on the population the
supplied weights describe, the interval treats them as fixed, and every number equals the
known-weight fit's. No study measures estimated weights. A
variance that credits the weight estimate against the whole population needs the weight model.
The shipped two-phase design supplies it for the targets it admits
([two-phase and case-control samples](technical-reference/point-treatment-tmle.md#two-phase-and-case-control-samples)),
and a learned rule under that design is part (c) of
[X7](#x7-two-phase-and-outcome-dependent-sampling).

The rule learners of [learned rules](technical-reference/point-treatment-tmle.md#learned-rules),
`LearnedRule(loss="blip")` and `LearnedRule(loss="weighted_classification")`, learn each fold's
rule from a doubly robust pseudo-outcome with nuisances cross-fitted inside the training rows.
Their [study](technical-reference/method-evidence/learned-rule-learners.md) calibrates the
interval at n = 4,000 and reports a standard error about 3.5% to 5% small at n = 1,000 and 2,000,
for an unweighted fit with pooled targeting, `repeats=1` and no `id=`. A fit with
weights, clusters, fold targeting or `repeats` above 1 was not measured.

With `strata=` the fit also reports the value inside each baseline stratum
([baseline strata of a learned rule](technical-reference/point-treatment-tmle.md#learned-rules)).
One rule is learned per fold and read stratum by stratum with the fold-evaluated stratum
construction of [X28](#x28-fold-evaluated-cv-tmle-with-baseline-strata). Known weights, the rule
learners and `repeats` above 1 compose with it. The
[strata study](technical-reference/method-evidence/learned-rule-strata.md) (part (m)) calibrates
the plug-in rule's value in three strata and marginally at n = 1,000 with five folds, on a
bounded and a binary outcome, rows only and with a known weight, with `repeats=1`
and pointwise intervals. Its laws put a margin at the rule boundary, and its
`weak_margin_diagnostic` cells show that with a weaker margin the interval under-covers in every
stratum as the unstratified fit does
([F27](#f27-learned-policy-value-outside-the-published-conditions)). A stratified fit with a
rule learner, `repeats` above 1 or the band was not measured.

Strata with `id=` keep the X28 cluster refusal, and strata with fold targeting keep
[X61](#x61-fold-targeting-and-fold-evaluation) part (b).

The [omitted-variable bound](technical-reference/validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)
of a learned-rule value ships with its limits. It holds the fold rules fixed, so the value is the
regime functional of the stochastic regime that averages them, and it reads every fold's rule at
every row, which the fit stores.

The bound runs in every setting the fit admits: the mean
over splits, baseline strata, the stacked report, contrasts with a known regime or the natural
course, more than two arms and an intermediate. Its limits read a fold-norm scale, each fold's
rule scored on its own held-out rows, which is at least the point scale in the population. The
[learned-rule-ovb-limits](technical-reference/method-evidence/learned-rule-ovb-limits.md) study
licenses them on the configurations its cells ran, and its page lists the axes it leaves
unkeyed.

The benchmark ships. It refits the short model with every fold rule held fixed, and it runs when no
rule reads a dropped covariate. The in-sample fit of part (a) has one rule, and its limits read the
point scale. The bound of the value of the optimal rule, one of whose sides is the learned-rule
bound, runs with its limits in the same settings and beside known regimes, and its benchmark reads
gains uniform over every regime of the remaining covariates. Its doubly
robust $\nu^2_{\sup}$ with an estimated mechanism is an [F27](#f27-learned-policy-value-outside-the-published-conditions) row.

| part | the request that the contract refuses | step | readiness |
| --- | --- | --- | --- |
| (i2) the mean over splits with clusters | `repeats` above 1 with `id=` | a variance for the mean of cluster curves centred on different partitions, which lose about $2V - V/R - 1$ cluster degrees of freedom. No finite-sample correction is derived | natural extension |

### X28. Fold-evaluated CV-TMLE with baseline strata

`cv_evaluation=True` with `strata=` reports the arm means and their linear contrasts (`ey`,
`ate`), the regime means and their contrasts, and the learned-rule value of
[X11](#x11-learned-policy-follow-ups), on complete data with rows as the unit. Each
stratum estimate is the fold average of the stratum plug-ins of the validation folds, each fold
curve divides by the fold's own stratum share, and the update weights solve each reported stratum
score ([CV-TMLE](technical-reference/cv-tmle.md#the-algorithm-as-implemented)). The marginal
estimate is the share mixture of the stratum estimates. With `repeats > 1` it is the median of
the draws' mixtures, which need not equal the mixture of the reported stratum medians. The
learned-rule value takes the mean over draws instead, so its marginal is the mixture of the
stratum means and its band reads the mean curves. The
omitted-variable bound of a marginal target carries the feature `fold_evaluated_strata`, so its
limits print as descriptive.

No pinned comparator reports a fold-averaged stratified estimate. The `tmle3` CV-TMLE evaluates a
pooled mean over the validation predictions, and the shipped `cross_fit=True` pooled fit is that
estimator.

| item | contract |
| --- | --- |
| base results | the shipped fold-evaluated estimate ([CV-TMLE](technical-reference/cv-tmle.md)) and the shipped stratified fluctuation ([point-treatment TMLE](technical-reference/point-treatment-tmle.md#weights-strata-and-clusters)) |
| step | a finite partition. Each stratum estimate is the fold average of the stratum plug-ins of the validation folds. Each fold's stratum curve is $I(S=s) D_{s,v} / P_{n,v}(S=s)$ |
| objection search | the [natural-extension verdicts](technical-reference/natural-extension-verdicts.md), part (i), found no objection to a finite partition in Kennedy (2019), Benkeser et al. (2017), or the MSM projection contract. The fold-evaluated base estimate is Zheng and van der Laan (2011), Sections 2 and 2.1, which [F21](#f21-other-missing-outcome-cv-tmle-variants) cites. No source read records the stratum restriction of that estimate as open |
| inherited conditions | the conditions of the fold-evaluated estimate inside each stratum; positivity inside each stratum; a fixed number of strata |

Delivered: the fold average of the per-fold stratum plug-ins equals each reported stratum
estimate, and each fold's stratum curve passes an exact-law test
(`tests/unit/test_fold_evaluated_strata_exact.py`). The
[stratified fold-evaluated study](technical-reference/method-evidence/fold-evaluated-strata.md)
calibrates the interval of the arm means and the ATE in three strata and marginally, at n = 1,000
with five folds, on a bounded and a binary outcome, rows only and with a known weight. Its
controls are the untargeted stratum plug-in of a stratum-blind outcome learner, the stratum curve
without the $1/P_{n,v}(S=s)$ normalisation, and the marginal curve without its share term. The
rows `T40` cover such a fit with `repeats=1` and pointwise intervals, so it reads supported.

The regime means and their contrasts, `repeats` above 1 and the simultaneous band of a stratified
fold-evaluated fit run and read experimental, because no cell measures them. The key holds neither
the learner class nor the stratum shares, so a fit with flexible learners or smaller strata reads
supported, and the rows state the measured setting as limits.

The learned-rule value of [X11](#x11-learned-policy-follow-ups) with strata has its own gated
[study](technical-reference/method-evidence/learned-rule-strata.md), which measures the
plug-in rule on rows and with a known weight, with `repeats=1` and pointwise intervals. Its truth
refits each fold's rule, its targeting control is the untargeted stratum plug-in with an outcome
learner that drops $W_1$ (it changes the rule as well as the regression, so it shows repair of a
stratum-blind fit), and its construction controls are the stratum curve without the
$1/P_{n,v}(S=s)$ normalisation and the marginal curve without its share term.
`tests/unit/test_learned_rule_strata.py` holds its exact-law tests.

Every other target group refuses with this item's id: the ATT and the ATC, the
population-intervention targets, incremental and policy targets, and a fit with a missing
outcome, an intermediate variable or `id=`. Each needs its own construction or, for clusters, a
checked stratum variance and $t$ reference. Ratios and MSM coefficients keep their
[X61](#x61-fold-targeting-and-fold-evaluation) refusal under `cv_evaluation=True`, which they meet
first, with or without strata.

### X50. Further DR-TMLE compositions

The base is Benkeser, Carone, van der Laan and Gilbert (2017), Theorem 1 (PMC5793673), in sample.

| part | request | step |
| --- | --- | --- |
| (a) | `interventions=` | an indicator reduction to $1\{A = d(W)\}$. A known stochastic policy is a known tilt in $W$ for each arm |
| (b) | `msm=` over discrete arms | a fixed full-rank projection of the arm or regime means |
| (c) | `NaturalCourseMean`, PAR and PAF with missing outcomes | Theorem 1 with $\Delta$ as the treatment and $(A, W)$ as the covariates, then a stack, linearity for PAR and the delta method for PAF |
| (d) | `evaluation=` on the composite | a diagnostic only. No new theory |
| (f) | estimated weights with a guard | the conditional reading of the weights does not use efficiency, so it covers the fixed-weight DR-TMLE curve. It reopens `estimated_weight_plugin` for `DRTMLE` |

Part (c) has four steps.

| step | work |
| --- | --- |
| 1 | a realised-arm composite view in `estimators/composite.py`, with the indicator $\Delta$ and the covariates $(A, W)$, and reduced regressions over $\bar m(A, W)$ and $\pi(A, W)$ |
| 2 | the DR-TMLE natural-course mean `ey_obs` at each guard and reduction, with Gateaux and remainder witnesses for the corrected curve $D^*-D^*_Q-D^*_g$, and its post-fit readers |
| 3 | PAR and PAF through the shipped `TargetContext.natural_course` hook |
| 4 | a registered study with one-wrong and both-wrong cells, paired with `drtmle` 1.1.2 through the constant-treatment form (`A = rep(1, n)`, `W = cbind(A, W)`, `DeltaY = !is.na(Y)`). Its one-wrong cells declare their reading from the [case table](technical-reference/dr-tmle/theorem.md#the-conditioning-terms-are-linear-in-one-error) |

Acceptance: a nonzero witness for each changed term; a registered study for each interval claim.

### X51. C-TMLE point estimates for further targets

Points only. Every fit keeps `working_mechanism_plugin` or `generated_design_plugin`. The
observation factors stay full-covariate and off the selection path, as the shipped selector fits
them. A path that holds them needs its own derivation and is out of scope.

| part | request | step |
| --- | --- | --- |
| (a) | the natural course, PAR and PAF with missing outcomes, and cross-fitted arm-indexed missing outcomes, on a selector strategy or the shared design | an ordinary natural-course TMLE stacked beside the C-TMLE arm mean (van der Laan and Gruber 2009, WP 246, Section 2.4) |
| (b) | `interventions=` | an indicator reduction to $1\{A = d(W)\}$ (WP 246, Theorem 2) |
| (c) | `msm=` over discrete arms | a fixed full-rank projection of the arm means, with a declared selection criterion |
| (d) | a missing treatment on a selector strategy, in sample | the composite indicator reduction |
| (e) | `id=` | a cluster as the unit with whole-cluster folds. Each point inherits the fixed-limit assumption for the selected mechanism (WP 246, Section 4) |
| (f) | baseline strata, missing outcomes and a missing treatment on the per-arm outcome-adaptive projection of a `ConditionalContrast` | the per-arm point contract for strata and missing data, which covers the arm means, carried to each basis term of the projection. `estimators/ctmle.py` refuses it before any learner and names this item |

Acceptance: a nonzero witness for each changed term; a registered point study.

### X52. Parametric C-TMLE intervals

The base is a stacked estimating equation (Saul and Hudgens 2020) over every parameter of a fully
parametric fit: the outcome GLM $\beta$, the design or candidate mechanism $\gamma$, the
fluctuation $\epsilon$ and $\psi$. The sandwich supplies the generated-design term and every other
term.

| part | request |
| --- | --- |
| (a) | a selector fit with one declared partial candidate and parametric learners |
| (b) | the composite cells of the per-arm outcome-adaptive design (baseline strata, a missing outcome, a missing treatment), with a parametric outcome, in sample. It builds on [X58](#x58-per-arm-outcome-adaptive-c-tmle-intervals-with-a-parametric-outcome), which delivered the plain per-arm stack ([delivered items](roadmap-delivered.md)) |
| (c) | the shared design with a parametric outcome and a parametric multinomial design |
| (d) | the clustered versions of parts (a) to (c) and of the X58 cells, with the few-cluster rules of [F28](#f28-finite-sample-limits-of-clustered-intervals) |

| item | contract |
| --- | --- |
| learners | unpenalized parametric learners, read from the fit's own learners, as in the [plug-in learner rule](technical-reference/validation-methods.md#plug-in-limits-and-the-learner-rule) |
| bounds | `g_bounds` inactive at the limit |
| coverage, part (a) | coverage of $\psi_0$ needs the outcome GLM correct, or the candidate mechanism equal to $g_0$. Otherwise the interval covers the pseudo-true limit |
| coverage, parts (b) and (c) | coverage of $\psi_0$ needs the outcome GLM correct. Otherwise the interval covers the pseudo-true limit |
| regularity | regular in the declared outcome model. Under a correct candidate mechanism, part (a) is regular in the model where that candidate holds. No part claims regularity over the nonparametric model |

Acceptance: separate nonzero laws for the outcome and mechanism terms; a mutation that drops the
$\epsilon$ and $\gamma$ terms at a law where the design limit differs from the projection; a
registered study.

### X53. Missing-outcome CV-TMLE variants

| part | request | step |
| --- | --- | --- |
| (a) | `targeting_scheme="fold"` with missing outcomes | Montoya et al. (2023), Section 3.2, Step 2(c), with the composite indicator reduction. The coefficient is fit on the validation rows |
| (b) | `repeats` above 1 with the median | base: the shipped stacked contract (Zheng and van der Laan 2010, WP 273, Theorem 1, with the composite indicator reduction), for a fixed number of splits. Each draw is $\psi_0 + P_n D + o_P(n^{-1/2})$ with common nuisance limits, so the median is too. No independence between draws is needed. The split-dispersion term is $o_P(n^{-1})$, so its benefit is a finite-sample evidence claim |
| (c) | a cross-fitted `TMLE` with a missing treatment | a product of fold-local factors estimates $P(C_a = 1 \mid W)$ |
| (d) | shift, regime, controlled-direct-effect and MSM targets, cross-fitted with missing outcomes | Díaz, Williams, Hoffman and Schenck (2023), Theorem 3 (arXiv:2006.01366v4), with $(A, \Delta)$ as the exposure. An MSM adds the projection. The incremental and risk-ratio tilt axes are pending a source read of Kennedy (2019) and Kim et al. (2021), because Theorem 2 assumes that the regime does not depend on $P$ |
| (e) | the four stacked follow-ups | the fold-evaluated construction, supplied split plans, the bounded-continuous stacked natural-course mean, and stacked targets with baseline strata. Each has its own contract and evidence |

[F21](#f21-other-missing-outcome-cv-tmle-variants) keeps the cross-fitted `DRTMLE` compositions.
Acceptance: a nonzero witness for each changed term; a registered study for each part.

### X54. Small-sample evidence for clustered intervals and boundary nodes

The cluster-as-unit theory is the same at 4 clusters as at 10. Each part below needs a registered
measurement or a declared construction, not a theorem.
[F28](#f28-finite-sample-limits-of-clustered-intervals) stays the owner id of the clustered red
cells. Parts (a) to (g) and (i) to (l), and part (h) for the default learner library, are
delivered ([delivered items](roadmap-delivered.md)).

| part | request | the evidence that reopens it |
| --- | --- | --- |
| (h) | data-adaptive nuisance learners at few clusters | closed by X129: the library certifies no nuisance learner, so below 40 clusters every fit with a data-adaptive outcome or treatment learner reads experimental, the default library included. Wang, Park, Small and Li (2024), accepted manuscript PMC11795269, Section 4.2, Remark 3, recommend parsimonious working models at about 20 clusters. [`few-cluster-adaptive-learners`](technical-reference/method-evidence/few-cluster-adaptive-learners.md) measured stacked `TMLE` at 10 to 40 clusters and cross-fitted `LTMLE` at 20 with the default library; its readings are limits for information and license no row. The analyst validates their own learner |

[F31](#f31-inference-at-a-boundary-node-estimate) keeps the rare-event regime, and F28 keeps fits
below 4 clusters. Acceptance: each part's registered study passes under a declaration fixed before
its run.

### X55. Bootstrap extensions

| part | request | base | conditions |
| --- | --- | --- | --- |
| (a) | the natural-course, PAR and PAF bootstrap with missing outcomes, in sample | the bootstrap of a smooth M-estimator, Tang and Westling (2024), arXiv:2404.03064v2, Theorem 3.4 | finite-dimensional nuisances, read off the fit's own learners, as in the [plug-in learner rule](technical-reference/validation-methods.md#plug-in-limits-and-the-learner-rule); a registered study |
| (b) | the HAL-TMLE bootstrap | Cai and van der Laan (2020), arXiv:1905.10299, Section 3.6, Theorem 4 | in sample; a HAL learner, which does not ship; $C$ fixed at the selected value; a per-replicate update |
| (c) | the model-based targeted bootstrap | Coyle (2017), Berkeley dissertation, Section 1.4 and Appendix A.3, Theorem 9 (thesis numbering). The book chapter of Coyle and van der Laan (2018) was not read | resampling from the targeted fit, with Super Learner and TMLE refitted and retargeted on each sample. Theorem 9 needs the efficient score solved to the order it states, a negligible remainder, a uniform Donsker class, and $L_2$ convergence of $D^*$. The local read records that order as $o_P(1/n)$, and the row confirms it against Theorem 9 before it ships. The nuisance rates $o_P(n^{-1/4})$ under the targeted fit, positivity and bounded sectional variation come from Lemma 2 and Corollary 1, for the treatment-specific mean only. Other targets need their own rate lemma |
| (d) | `n_bootstrap=` with `AdaptiveIPTW` and a known mechanism | no read source derives a bootstrap of the targeted propensity | the propensity refitted and retargeted on each sample; a registered study |

[F2](#f2-targeted-bootstrap-inference) keeps bootstrap consistency with data-adaptive or
cross-fitted nuisances. Acceptance: a registered coverage study for each part.

### X57. Joint intervention axes and tilt compositions

| part | request | step |
| --- | --- | --- |
| (a) | two intervention keywords in one fit | separately targeted fits on the same rows, one per axis, then a fixed-dimension stack for the joint curve and covariance. Linearity gives cross-axis contrasts. An incremental axis does not share $g^*$ with a regime axis |
| (b) | `msm=` over declared regimes, shifts or tilts | the shipped MSM score with the arm indicator replaced by $1\{A = d(W)\}$ (an indicator reduction) or by $q(a \mid W)$ (a finite categorical sum). A tilt adds its mechanism term for each declared $\delta$. The score carries the effect modifiers $V$ |
| (c) | an arm MSM beside another axis | a fixed-dimension stack |
| (d) | the MNAR tilt on a shift fit or an incremental fit | the point curve $E[\bar Q_\gamma(d(A, W), W)]$ on a shift fit, and $E[\sum_a q_\delta(a \mid W) \bar Q_\gamma(a, W)]$ on an incremental fit. At $\gamma \neq 0$ the spread columns use the `plugin_std_err` and `plugin_interval_*` names, and no interval is claimed |
| (e) | a controlled direct effect under a tilt | a redirection to the shipped two-node `IPSI` plan, a tilt node and then a label node $Z = z$ (part (s) of the [natural-extension verdicts](technical-reference/natural-extension-verdicts.md)). The refusal names the call |
| (f) | an interval for the missingness tilt of a regime mean or contrast, or an MSM coefficient, at $\gamma \neq 0$ | a TMLE of each tilted parameter with its own influence curve, as [targeted missingness tilt](technical-reference/validation-methods.md#targeted-missingness-tilt) does for the arm means, contrasts, ratios, `ey_obs`, `par` and `paf`. The regime density and the working-model projection enter the curve. Today these rows recentre the reported standard error under the `plugin_` names and claim no interval |

Acceptance: each composition reduces exactly to each standalone fit; nonzero controls for every
cross-axis block; a registered study for each interval claim.

### X60. Settings of the stacked and natural-course contracts

Two audited contracts refuse the requests below. The first is the cross-fitted arm-indexed
stacked contract with missing outcomes. The second is the missing-outcome contract of
`NaturalCourseMean`, PAR and PAF. That contract refuses the three targeting settings in sample and
cross-fitted. It refuses weights and clusters when it is cross-fitted. Each refusal raises before
any learner, in `estimators/tmle.py`.

| part | request | step |
| --- | --- | --- |
| (a) | `fluctuation="linear"`, one-step targeting, and `target_weights=True`, on both contracts | each setting changes the submodel only. The in-sample `TMLE` ships each setting for arm targets. [Estimator options](technical-reference/point-treatment-tmle.md#estimator-options) states that each one solves the same score. No new theory is needed |
| (b) | `att` and `atc` on the arm-indexed stacked fit | the shipped in-sample missing-outcome ATT and ATC curves, cross-fitted under Zheng and van der Laan (2011), WP 273, Theorem 2. That theorem leaves an empirical component untargeted, as the [references](references.md) record. For the ATT, that component is the treated share and the covariate law of the treated. The ATT coordinates join the joint fluctuation over the stacked validation rows |
| (c) | observation weights and clusters on both stacked fits | known weights in each targeting equation, and a cluster as the unit with whole-cluster folds. The clustered fit inherits the four conditions of [grouped folds](technical-reference/cv-tmle.md#grouped-folds): independent clusters, equal cluster sizes, no interference, and the usual remainder rates. [F22](#f22-grouped-cross-fitting-beyond-point-treatment-tmle) records the same conditions |
| (d) | `intermediate=` beside a natural-course target | the mean $E[\bar Q(A, z, W)]$, which sets $Z = z$ and leaves $A$ natural. It is an indicator reduction to $1\{Z = z\}$ with $(A, W)$ as the covariates, as X50 part (c) uses for $\Delta$. It holds under the controlled-direct-effect conditions $Y(a, z) \perp Z \mid A, W$ and $P(Z = z \mid A, W) > 0$. The contract states both. With missing outcomes the indicator is $\Delta \cdot 1\{Z = z\}$. PAR follows by linearity, and PAF by the delta method |

The curve of part (d) is
$1\{Z = z\}/P(Z = z \mid A, W)\,(Y - \bar Q(A, z, W)) + \bar Q(A, z, W) - \psi$. A reading of the
natural course as the observed $E[Y]$ sets no intervention. That request is `different_estimand`,
not a gap.

Acceptance needs each check below.

- unit weights reproduce the unweighted stacked fit exactly;
- one-row clusters with the same folds reproduce the iid stacked point and curve;
- part (d) at a law where every unit has $Z = z$ equals the shipped natural-course mean;
- each setting of part (a) solves the stacked score to solver tolerance at a finite law;
- a nonzero witness for each changed term;
- a pre-fit refusal test for each request that stays refused;
- a registered study for each interval claim.

### X61. Fold targeting and fold evaluation

The fold-specific update fits the fluctuation on the validation rows. Montoya, van der Laan, Skeem
and Petersen (2023), Section 3.2, Step 2(c), publish that update, as
[X11](#x11-learned-policy-follow-ups) part (h) records. Zheng and van der Laan (2011), WP 273,
choose one pooled fluctuation. The [references](references.md) record that WP 273 does not
validate a separate fluctuation in each fold. The parts below compose the fold-specific update, or the fold-evaluated report, with
settings that the package refuses.

| part | request | step |
| --- | --- | --- |
| (a) | `targeting_scheme="fold"` with `incremental=` | each fold's update solves the efficient influence function equation of Kennedy (2019), arXiv v3, Theorem 2, on its validation rows. That equation includes the mechanism term. The fold average is the estimator of Section 4.2, Algorithm 1, and Section 4.3, Theorem 3, gives its limit |
| (b) | baseline strata with `targeting_scheme="fold"` | a finite partition of the fold-specific update. Each stratum solves its own fold-specific equation, and the strata are stacked |
| (c) | `cv_evaluation=True` with `rr`, `or` or `msm=` | the delta method on the fold-evaluated arm means for a ratio, and a fixed full-rank projection of those means for an MSM. The estimator is the ratio of the fold averages, not the fold average of the fold ratios |
| (d) | `targeting_scheme="fold"` or `cv_evaluation=True` with `AdaptiveIPTW` | one targeted propensity for each fold, or the fold-evaluated mean of the Horvitz-Thompson form. No reviewed result covers either |

[F18](#f18-selector-path-c-tmle-inference) keeps a fold-specific selection on the C-TMLE selector
paths. [F19](#f19-outcome-adaptive-c-tmle-generated-design-inference) keeps the fold average of
`strategy="oat"`. [F5](#f5-other-refused-c-tmle-and-dr-tmle-compositions) keeps `DRTMLE` with
fold targeting or fold evaluation.
[F32](#f32-fold-policies-that-read-the-treatment-or-the-outcome) keeps outer folds stratified on
the treatment or the outcome.

Acceptance needs each check below.

- one stratum reproduces the unstratified fold-specific fit exactly;
- the fold-evaluated ratio equals the ratio of the reported fold-evaluated arm means exactly;
- a nonzero witness for the mechanism term of part (a);
- a pre-fit refusal test for each request that stays refused;
- a registered study for each interval claim.

### X62. Other DR-TMLE and C-TMLE compositions

[F5](#f5-other-refused-c-tmle-and-dr-tmle-compositions) keeps the compositions that need a new
regularity or asymptotic argument.
[F21](#f21-other-missing-outcome-cv-tmle-variants) keeps the cross-fitted randomized
missing-outcome `DRTMLE`. X50 and X51 hold the compositions that moved. This item holds
the other refused compositions of `DRTMLE` and `CTMLE`. `study.identify(target).available_methods()` names
this item for part (d). `estimators/drtmle.py`, `estimators/composite.py` and `estimators/ctmle.py`
refuse the other parts before any learner.

| part | request | step |
| --- | --- | --- |
| (a) | observation weights on the randomized missing-outcome `DRTMLE` | known weights in each targeting equation, with the reduced regressions and $\pi$ fitted under weighted loss. The transport argument of the [DR-TMLE supported estimands](technical-reference/dr-tmle/supported-estimands.md) page states this step. The declared mechanism is the tilted-law mechanism under `mechanism_law="target"`, which holds when the randomization precedes the sampling the weights undo or the weights depend on $W$ alone. The contract requires that reading; under `"sample"` the mechanism is an estimated tilt and the randomized construction does not apply. Base: Díaz and van der Laan (2017), Section 2.1 and Equation (1) |
| (b) | `evaluation=` on the randomized missing-outcome `DRTMLE` | a diagnostic only, as X50 part (d). No new theory is needed |
| (c) | the composite missing-data route for a method other than `TMLE`, `DRTMLE` and `CTMLE` | the indicator reduction to $\Delta_A \cdot \Delta \cdot 1\{A = a\}$ for each method whose binary-treatment result ships. No shipped method reaches this refusal |
| (d) | `NaturalCourseMean`, PAR and PAF with complete outcomes under `CTMLE` or `DRTMLE` | the $\Delta \equiv 1$ case of X50 part (c) and X51 part (a). With complete outcomes the natural-course TMLE returns the sample mean and the curve $Y - E[Y]$, as the `ey_obs` row of the [evidence map](technical-reference/evidence.md) records. C-TMLE gives points only, as X51 states |
| (e) | baseline strata (`strata=`), and a declared missing treatment, under `CTMLE(strategy="derivative")` | one derivative fit within each stratum, as the ordinary TMLE fits its stratum estimates; a partner mechanism for the composite indicator $\Delta_A \cdot 1\{A = a\}$. `estimators/ctmle.py` and `estimators/composite.py` refuse both before any learner and name this item |
| (f) | `SurvivalCTMLE` beyond Stitelman and van der Laan (2010): two or more causes, `eliminate=`, a `Separable` regimen, a rule, a known stochastic policy or more than two treatment levels, a strategy other than `"greedy"`, `targeting="one_step"`, changed `stopping`, `step_bound` or `iterate`, `msm=`, `node_bounds=`, `ratio_trim=`, `isotonic=True`, and `truncation_curve()` or `simulated_confounding` on its result | a cause-specific penalty; a selection over the eliminated cause's mechanism; a multinomial main-term treatment model; a selection joint across horizons for a walk or a projection; a measured replay of the selection. `longitudinal/collaborative.py` refuses each before any learner, and the two accessors when called, and names this item |
| (g) | `SurvivalDRTMLE` beyond Díaz (2019), Section 5: an estimated treatment model with declared censoring probabilities, two or more causes, `eliminate=` or `competing_learner=`, a `Separable` regimen, a rule, a known stochastic policy, more than two treatment levels or a dose, an end-of-study or repeated outcome, `targeting="one_step"`, one guard block alone, a simultaneous band, `isotonic=True`, `msm=`, `node_bounds=`, `ratio_trim=`, observation weights, a bootstrap or repeated split, and the restricted mean survival time, `truncation_curve()` or `simulated_confounding` on its result | drift terms for each added factor or target from the same chain-rule decomposition; a retention read under each arm for declared censoring beside an estimated treatment model; the joint curve of separately targeted horizons for a band; for the RMST, an audit of the remainder of the drift correction, which regresses residuals on scalar indices of the initial fits and has not been audited for any new target; a measured replay of the reductions and the loop. `longitudinal/drift.py` refuses each before any learner, and the accessors when called, and names this item |
| (h) | the `DRTMLE` projection of a `ConditionalContrast` with missing outcomes or a missing treatment, with `strata=`, or with the one-step update or an evaluation companion; the five held-out curve checks on a curve of a `DRTMLE` or per-arm `CTMLE` projection | per-term reduced regressions over a shipped mechanism: one block per basis term over the response or composite mechanism, one per stratum and basis term, and one scalar per arm and basis term for the one-step update and the companion. The held-out checks rebuild the TMLE pseudo-outcome, so each needs the reduced-regression equations or the per-arm outcome-adaptive design rebuilt beside it. `estimators/drtmle.py` and `effect_modification.py` refuse each before any learner and name this item |

Acceptance needs each check below.

- part (d) equals X50 part (c) and X51 part (a) at $\Delta \equiv 1$, and its natural-course
  coordinate equals the sample mean exactly;
- unit weights in part (a) reproduce the unweighted fit exactly;
- a nonzero witness for each changed term;
- a pre-fit refusal test for each request that stays refused;
- a registered study for each interval claim.

### X63. Missing data, intermediates and designs

`CausalData`, `LongitudinalData`, the declarations of `data/validate.py` and
`data/known_mechanism.py`, and the natural-course support report refuse the requests below. A
missing treatment beside a continuous treatment or a categorical modified treatment policy is an
`invalid_declaration`, not a gap. The recording may depend on the treatment, so the law of $A$
given $W$ is not identified.
[F33](#f33-other-intervention-and-design-compositions) keeps the composite indicator with a
controlled direct effect.

| part | request | step |
| --- | --- | --- |
| (a) | a declared known density for a continuous treatment | a declared conditional density in place of the fitted one in the density ratio, for a policy whose definition does not read $g$. Base: Díaz, Williams, Hoffman and Schenck (2023), Theorem 3, whose remainder is a product of the ratio error and the outcome error. A declared $g_0$ makes the ratio error zero, as the [known treatment mechanism](technical-reference/point-treatment-tmle.md#known-treatment-mechanism) section states for discrete policies. The curve stays valid at $g_0$. The part claims no efficiency in the known-$g$ model, as that section states for the ATT |
| (b) | a multi-valued intermediate variable | the controlled direct effect at each level $z$, through the indicator $1\{Z = z\}$. The step is an indicator reduction |
| (c) | a fit with no covariates, which includes `baseline=()` on `LongitudinalTreatment`, `LongPanel` and `TimeToEvent` | an intercept-only nuisance design. The arm mean then reduces to the unadjusted mean. No new theory is needed. The three longitudinal layouts share one container, so one refusal in `LongitudinalData` covers them |
| (d) | a support report of the response mechanism for the natural course with missing outcomes | a diagnostic over the fitted response probabilities. It makes no estimator claim |
| (e) | a controlled direct effect with `strata=` on a `ConditionalContrast` projection; the EP curve of a controlled direct effect; the held-out curve checks, the score assessment and the targeting curve on a controlled direct effect projection | the controlled-direct-effect clever covariate or pseudo-outcome, with the selection $1\{Z = z\}$ and the intermediate density $q_z$, in a shipped construction: the stratified projection fluctuation, the EP debiasing regression, and the held-out pseudo-outcome. `effect_modification.py` refuses each before any learner and names this item |

Acceptance needs each check below.

- a two-level intermediate equals the shipped binary controlled direct effect;
- a fit with no covariates equals the unadjusted arm means exactly;
- a long panel with no baseline covariate equals the equivalent wide frame exactly;
- a declared density equal to the fitted one reproduces the fitted-density fit;
- a nonzero witness for each changed term;
- a pre-fit refusal test for each request that stays refused;
- a registered study for each interval claim.

### X64. Intervention and policy declarations

`interventions/base.py`, `interventions/policy.py`, `msm.py` and `CausalStudy` refuse the
requests below before any learner.
[F33](#f33-other-intervention-and-design-compositions) keeps an `IPSI` plan with a modified-policy
or risk-ratio-tilt node, an MSM weight from a learned mechanism, and collaborative or
cross-validated cumulative-bound selection for `LTMLE`.

| part | request | step |
| --- | --- | --- |
| (a) | `Stochastic(density_kind="estimated")`, and a user `Intervention` with an estimated density | the regime curve plus the term of Kennedy (2019), Appendix 8.2, Lemma 3. Kim, Kennedy and Naimi (2021), Appendix F, prove that term for a general intervention distribution. The term needs the derivative of $g^*$ with respect to $P$. A user-written density supplies none, so the part needs a declared family with its derivative. For a declared family it is a natural extension. For an arbitrary user density it stays refused |
| (b) | a policy with a continuous randomizer | an integral over the declared randomizer law. Base: Díaz, Williams, Hoffman and Schenck (2023), Section 2, journal page 849, and Theorem 3, as verdict (c) of the [natural-extension verdicts](technical-reference/natural-extension-verdicts.md) reads them. The law is known, so the chain rule with a known weight carries it. The contract requires the error of the numerical integral to be $o_P(n^{-1/2})$ |
| (c) | a known stochastic density on a continuous dose | the curve of Kennedy (2019), Appendix 8.2, Lemma 2: $g^*(A \mid W)/g(A \mid W)\,(Y - \bar Q(A, W)) + \int \bar Q(a, W) g^*(a \mid W)\,da - \psi$. The contract requires $g^*(\cdot \mid W)$ to be absolutely continuous with respect to $g(\cdot \mid W)$, with a bounded ratio. It states the error of the integral over $a$ |
| (d) | estimated MSM projection weights from arm shares, and an estimated MSM design such as a sample centre | a stacked estimating equation for the finite-dimensional weight or design |
| (e) | a method whose catalog does not declare the requested target | a catalog row and its evidence for each pair of method and target. The catalog row needs no new theory. Each pair inherits the readiness of the item that holds its construction. For example, `CTMLE` ATT stays in F5 |

Acceptance needs each check below.

- a continuous-randomizer declaration with two atoms equals the shipped finite randomizer;
- at an exact law, a known density equal to the true law of $A + \delta$ reproduces the shift
  target;
- a declared family that does not read $P$ reproduces the known-density fit, with a zero derivative
  term;
- a nonzero witness for each changed term, the mechanism term of part (a) included;
- a pre-fit refusal test for each request that stays refused;
- a registered study for each interval claim.

### X65. Sensitivity analyses beyond the shipped scope

The continuous MSM reports no support diagnostic over its dose grid.
[X82](#x82-refutation-and-sensitivity-checks-for-every-estimator) part G holds the other sensitivity requests that this item held.

| part | request | step |
| --- | --- | --- |
| (j) | a dose-grid support diagnostic for a continuous MSM | the fitted treatment density at each grid dose, with the share of rows below a declared floor. It is a diagnostic |

Acceptance: a fixed law on which the floor share is computed exactly, and a mutation control that
reads the density at the wrong dose.

### X66. Simulated confounding beyond X82 part F

The base law is the pinned DoWhy refuter, as in [X82](#x82-refutation-and-sensitivity-checks-for-every-estimator) part F. Each part below needs a
declared reading of the strengths. No part makes an interval claim. The simulated-confounding
request checks in `sensitivity/` refuse each request before any refit.

| part | request | step |
| --- | --- | --- |
| (c) | a fixed regime or MSM beside another axis | a replay of each axis of the joint fit. It depends on X57 |
| (f) | a continuous replay under a method other than `TMLE` | as X82 part F, further replays (e). A continuous fit under `DRTMLE` or `CTMLE` needs F5 first, because neither method fits a continuous dose |
| (h) | PAR or PAF under `DRTMLE` or `CTMLE` | as X82 part F, further replays (e). It depends on X50 part (c), X51 part (a) and X62 part (d) |
| (j) | a longitudinal node with more than two levels, or a vector node | the pairwise swap of point law (a) at each node, with a declared pair for each node, and a law for each component of a vector node |
| (k) | a clustered longitudinal panel | the declared latent level of point law (b), shared by every node |
| (l) | a kernel-smoothed dose-response curve (`DoseResponseTMLE`) | a declared law for a continuous dose in the latent tail, and a replay of each declared pair. The result keeps no estimator, so the replay also needs the fit's configuration kept |
| (m) | a treatment axis on a dose with declared atoms (`dose_atoms=`), at a point treatment or a longitudinal node | a latent law that keeps each atom's recorded mass, such as a shift of the continuous part with a declared flip between atoms. Adding the scaled latent spreads each atom over a continuum, so the refit cannot read the declared atoms. `simulated_confounding` refuses it and names this item |
| (n) | a mediation fit (`MediationTMLE`) | a declared latent law for each of the three no-confounding conditions, and a replay of the fit. The result keeps no estimator, so the replay also needs the fit's configuration kept |

Acceptance: the replay at zero strength reproduces the estimate; a nonzero witness for each part.

### X78. Bounded node fits under a working model

`LTMLE` refuses `node_bounds=` beside `msm=` (R-i3). A working model over regimens pools one
fluctuation across the regimens, and that fluctuation has no bounded form yet.

### X94. PyTorch training core and Deep LTMLE

The package ships no neural-network nuisance learner: a user who wants one brings their own
scikit-learn-compatible estimator, which may wrap a PyTorch model. The optional extra
`cleverly[torch]` holds a shared training core. PyTorch is imported only when a fit uses it, and
the extra adds no lightning, pycox or optuna. The estimators stay TMLE: a network supplies an
initial fit, and the shipped targeting step makes the estimate.

| part | request | the evidence that accepts it |
| --- | --- | --- |
| (a) | the shared PyTorch training core (`cleverly.learners.torch`): one-seed fits that leave the caller's generator and thread count alone, early stopping on training rows only, and the access hooks with their refusals. It ships no learner | unit tests that drive the core through a test-only regressor (`tests/unit/test_torch_core.py`): fixed-seed reproducibility on CPU, weights, early stopping, out-of-fold fits, the access hooks and pickling. No study is registered |
| (b) | dropped (owner decision, 2026-11-30): the package ships no hazard network for `survival_model="hazard"`, and a user brings their own hazard learner | none |
| (c) | the Deep LTMLE joint learner: one decoder-only transformer whose heads give every node's treatment mechanism and sequential mean, trained with a temporal-difference loss on the core of part (a). Shirakawa, Li, Wu, Qiu, Li, Zhao, Iso and van der Laan (2024), PMLR 235, Algorithm 1 and equations (11) to (17) | targeting starts from the network's per-node fits with no re-regression, which solves the efficient influence function equation (Lemma 4.4, Algorithm 3), so the shipped per-node step needs no common fluctuation. The paper fits without cross-fitting and states no theorem that the transformer meets the remainder conditions (Theorems C.1 and C.2), and its coverage on the complex survival law falls to 0.78 at 30 periods (Table 1, 100 replications). The reduced study `deep-ltmle-crossfit` at T = 5 measured the cross-fitted joint fit's interval as conservative (SE ratio 1.08 to 1.16, coverage 0.954 to 0.964 over 1,600 draws), beyond the conservative reading a row accepts, so no row registers and joint fits read experimental |
| (d) | the opt-in improved initial: `TDTransformer.full_path_ensemble()` (full-path targets, five members) and `LTMLE(joint_initial="stack")`, which blends the network's sequential means with a cross-fitted recursion on held-out risk | the registered study [`deep-ltmle-stack`](technical-reference/method-evidence/deep-ltmle-stack.md), declared before its run under `reporting`: every row of the arm with the true mechanism declared passes, the shifted-read control covers below the band on every target, and every declared shift holds. The shipped fit is calibrated on four targets and conservative at the two always-treat risks (SE ratio up to 1.058, 99% interval up to 1.090), and it keeps a learner-remainder bias of about 0.15 to 0.22 SD on the always-treat risk by node 5 and both risk differences. Both are stated on row `G68` and held by the owners `X94-stack-conservative-se` and `X94-stack-learner-remainder` |

Part (a) ships the core ([neural-network learners](technical-reference/nuisance-learners.md#neural-network-learners)).
Part (c)'s code ships, `LTMLE(joint_learner=TDTransformer(...))`, with every row of its fits
marked experimental
([the Deep LTMLE joint learner](technical-reference/longitudinal-tmle.md#the-deep-ltmle-joint-learner)).
Its study measured the interval as conservative, so the fits stay experimental. Part (d) ships the
stacked initial, `LTMLE(joint_learner=..., joint_initial="stack")`, whose fits match row `G68`
with the conservative SE and the bias limit stated; a joint fit of the network alone stays
experimental. What stays open under X94 is `keep_learners` on the compositions that refuse it,
listed below.

The source covers one cause, discrete time and binary treatment with static or precomputed rules
(Section 6). Competing risks and a visit process under part (c) are outside it and stay refused. A
network learner never lifts a refusal that a hard stop or a missing condition imposes.

The estimator-wide option `keep_learners=True` keeps every fold's fitted learner on the result
([fitted learners on the result](technical-reference/nuisance-learners.md#fitted-learners-on-the-result)).
It ships for the point-treatment estimators, adaptive TMLE, EP, `DoseResponseTMLE`,
`StructuralNestedMean` and the longitudinal estimators (`LTMLE`, `SDR`, `IPSI`, the sequential
baselines, the parametric g-formula, `SurvivalCTMLE` and `SurvivalDRTMLE`), whose keys name the
node, regimen, horizon and cause. `CTMLE`, the continuous-time survival engine,
`MediationTMLE` and `rank_exposures` refuse it. The joint learner of part (c) files its fold networks with the same
machinery, under `"joint"`.

### X130. Learner-assessment tools

The user brings the nuisance learners and owns their validation; the library ships the tools for
it and tracks no learner. The tools cover TMLE estimators only. A non-TMLE fit is redirected to
its TMLE counterpart, because no tool here extends a non-TMLE estimator.

| part | request | the evidence that accepts it |
| --- | --- | --- |
| (A) | on point-treatment TMLE fits of a binary or categorical treatment: the subsample ladder (a tuple `subset_fraction`), and `result.diagnostics.learners()` with outcome calibration, the overfit gap, training-size drift and learner swaps | unit witnesses with mutation controls for each part, and a registered study that measures how the subsample ladder and the drift read on laws where the pipeline is and is not adequate |
| (A2) | a checkpoint for the subsample ladder's refits, shipped: `subset`, with `placebo` and `random_common_cause`, stores each draw keyed by the call's shared generator state before it (X174-F1) | the W10 resume tests in `tests/unit/test_refute_checkpoint.py`, which reproduce an interrupted ladder |
| (A3) | the reassignment plasmode, shipped: `refute(tests=("reassignment",))` and the `"reassignment"` learner check keep the rows and outcomes, draw a new treatment from a cross-fitted propensity model of the real one, and read bias, the standard-error ratio and coverage against the exact truth, with a confident fail or nothing, never a pass | a pilot that separated a misspecified pipeline from valid ones for each outcome type (committed in `tests/canonical/reassignment_pilot`), then the study declared in `tests/studies/learner_assessment_reassignment.py`, whose run is committed in `tests/canonical/learner_assessment_reassignment/run`; every rule held, and its arms are the cells of the registry rows. The study is registered, with a primary phase of 1,000 fits per law |
| (A4) | open: the reassignment law for a continuous treatment, an observation process (a missing outcome, a missing treatment or an intermediate) and a clustered fit. `refute(tests=("reassignment",))` refuses each of them as not built, with this item's id | a pilot and a registered study of the same kind as A3's, on a dose law, a law with missing outcomes and a clustered law |
| (B) | the tools for a continuous treatment, an observation process and a clustered fit, and the density checks of a continuous treatment: the probability integral transform and the ratio balance | the same kind of evidence, on a dose law, a law with missing outcomes and a clustered law |
| (C) | the longitudinal families: the per-node checks, and the reassignment plasmode over time | the same kind of evidence, on a longitudinal law |
| (D) | the augmented-trial, effect-modification, continuous-time, dose-response, mediation and blip projection families | the same kind of evidence, family by family |

Part A ships ([checks of one fit's learners](technical-reference/nuisance-learners.md#checks-of-one-fits-learners),
[refutation operations](technical-reference/validation-methods.md#refutation-operations), "The subsample ladder"). Until the
study registers, the spread of the ladder and of the drift on valid pipelines is unmeasured. The drift
ships as a reading: on the study's tuning sets no declared setting of the slow pipeline reached the flag
rate the plan required.

Part A3 ships the `reassignment` test on point-treatment TMLE fits of a binary treatment with a
continuous or binary outcome ([refutation operations](technical-reference/validation-methods.md#refutation-operations), "The reassignment plasmode").
Its fail-only verdicts reach only the ATE of a cross-fitted TMLE fit inside the registered study's
scope (a continuous outcome at 1,000 to 4,000 rows with at most the study's six covariates at 1,000
rows and six per 4,000 rows above that, a binary one at 4,000), from the arms committed
in `tests/canonical/learner_assessment_reassignment/run`; every other fit gets readings. Every rule
of the run held: no valid pipeline's gated arm gave a false fail, and P-mis was detected in 27 to 30
of 30 samples. The study is
[registered](technical-reference/method-evidence/learner-assessment-reassignment.md), and both
rows of its primary phase, 1,000 fits per law, held their margins. A family that a later part reaches refuses
with this item's id.

Part B ships the tools on point `TMLE` fits of a continuous dose, alone or in a vector
treatment, with observation processes and clusters, and the `density` and `ratio_balance`
checks ([the dose checks](technical-reference/validation-methods.md#refutation-operations)). The
registered [dose study](technical-reference/method-evidence/learner-assessment-dose.md) passes
every gated rule. Part D runs them on sampling designs and replicate-weight designs, with the
share drawn within the design's strata; the learned plasmode on a dose waits for A3.
Part B shipped without the reassignment law, which A3 builds for a point binary treatment only;
the law for a dose, an observation process and a cluster is open as part A4.

Part C ships the tools on `LTMLE`, `SDR` and `IPSI` fits over time
([refutation operations](technical-reference/validation-methods.md#refutation-operations), "Longitudinal learner checks"):
the ladder and drift draw the same units at every node, `learners()` reads each node's fits and
adds the `history` test of each yes-or-no or categorical mechanism, and a continuous node reads the
density coverage and the ratio balance. On an `IPSI` fit with every tilt at one and no censored
unit, the estimate is the outcome's sample mean, so the refit checks do not run and the others say
they have no bearing on it. The registered
[longitudinal study](technical-reference/method-evidence/learner-assessment-longitudinal.md)
passes every gated rule. The reassignment law over time is not built (A3 covers a point binary
treatment), and replicate weights and the remaining families are Part D.

Part D ships the tools on static and incremental mediation, continuous-time survival, blip
projections, effect curves (through the fit that produced them), augmented trials (with the
working models held) and point fits on two-phase, case-control and replicate-weight samples,
with share refits drawn within the design's strata
([learner checks on the remaining families](technical-reference/validation-methods.md#refutation-operations)).
A continuous-time longitudinal fit gets calibration and a per-visit history test of its treatment
mechanism; its refit checks wait for X105 (d). On a point `TMLE`, `CTMLE` or `DRTMLE` fit the
default checks add the history test of each estimated binary mechanism. The registered
[families study](technical-reference/method-evidence/learner-assessment-families.md) passes every
gated rule at its three laws; the continuous-time survival ladder gives no verdict, because no
SE-short pipeline was found there. Dose-response storage and checks remain (D2).

### X132. Inverse-weight calibration and tested balance

The clever covariate divides by the inverse weight, not by the propensity. This item tests whether
the weights a TMLE fit used are calibrated within strata of the fitted score, the definition of
inverse-weight calibration in van der Laan, Lin, Carone and Luedtke (2025, sec. 2.2), and gives the
weighted standardized mean differences of `covariate_balance` a test and a null band. It never recalibrates the
weights and never reports that a learner is adequate: a reading is a finding or nothing. It covers
TMLE estimators only; a non-TMLE fit is redirected to its TMLE counterpart.

| part | request | the evidence that accepts it |
| --- | --- | --- |
| (A) | on point fits of `TMLE` (cross-fitted, in sample, repeated, CV-TMLE), `CTMLE` and `DRTMLE` with a binary or categorical treatment: the inverse-weight calibration of each arm of the treatment mechanism and of the missingness and intermediate mechanisms, in one Bonferroni family with the calibration slopes; a test and null band for each weighted SMD of `covariate_balance`, with declared balance functions | unit witnesses with a mutation control for each arm, denominator, realised-arm read, cluster term and spread term, and a registered study of size on oracle scores, false alarm on a correct learner, detection on a misspecified learner whose calibration slope is 1, and the balance tests' size on oracle scores and on functions a learned score does not fit as terms, their scale and their detection, with a flexible learner's rates as information |
| (B) | the longitudinal families (`LTMLE`, `SurvivalCTMLE`, `SurvivalDRTMLE`, `SDR`, `IPSI`) and blip projections: each node's treatment, censoring and competing mechanisms and the cumulative product, the pre-node retention of a blip projection, and bands for `balance_over_time` on those fits | a derivation of the cumulative-product identity, then the same kind of evidence on a longitudinal law |
| (C) | the mediation, continuous-time, augmented-trial and effect-modification families, bands for `balance_over_time` on continuous-time survival fits, sampling and replicate-weight designs, and the placement of the EP learner | the same kind of evidence, family by family, or a refusal with its reason |

**Eligibility.** Natural extension. The tested moment is the source's definition with the indicator
of a finite partition of the score as the test function; the statistic is a Wald statistic with
the null variance of independent Bernoulli rows plus the empirical within-cluster term, referred to
its law under redraws of the indicator from the score (a chi-square reference on clustered fits and
above the work cap); the balance
test's reference is the SMD's law under Monte Carlo redraws of the treatment from the score,
exact for a declared mechanism and measured on out-of-fold learned scores (a normal reference with
the null variance on clustered fits and on calls above the work cap). No
step needs a new limit theorem. A collaborative C-TMLE mechanism, selected on the rows it is read on, gets descriptive
numbers only, because no level guarantee covers a selected mechanism.

**Definition of done.** For each part: every refused composition has a test of its refusal and
text; every arm, denominator, mask and cluster term has a nonzero witness or a mutation control; the
registered study passes its gated cells under a declaration fixed after its pilot; the release notes
state any change to existing critical values; and the docs quote the measured false-alarm and
detection rates, say what a reading cannot show, and lead with the user's ownership of the learners.

Part A ships: the inverse-weight calibration, the balance bands and their refusals are built and
unit-tested, and the registered
[inverse-weight calibration study](technical-reference/method-evidence/inverse-weight-calibration.md)
passes its 19 gated cells. The calibration-slope rule's family grows with it, and the
calibration-slope study's property cells were regenerated in the same change.

Part B is built and unit-tested: the members of longitudinal TMLE, SDR and IPSI fits and of blip
projections (each node fit and the pre-node retention), in one family with the longitudinal
slopes, and null bands for the per-stratum confounding and censoring rows of the balance over
time. The slope cells whose family it moves were regenerated, and the registered
[longitudinal inverse-weight calibration study](technical-reference/method-evidence/inverse-weight-calibration-longitudinal.md)
passes its 106 gated cells.

Part C is in progress. Its families are built and unit-tested: the members of mediation (static
and incremental, with the mediated-treatment, intermediate-confounder and compatibility members),
augmented-trial, continuous-time survival and continuous-time longitudinal fits, the routing of an
effect-modification curve to the fit it came from, the redirect of an exposure ranking to its kept
fits, and normal null bands for the joint and censoring rows of a continuous-time survival fit's
balance over time. The registered
[families study](technical-reference/method-evidence/inverse-weight-calibration-families.md)
passes its 47 gated cells, and the Part A and B studies were rerun on the code that cuts each
member's groups within its cross-fitting folds. The two-phase, case-control and
replicate-weight designs follow in a second change.

### X82. Refutation and sensitivity checks for every estimator

A refutation prints a verdict only where evidence licenses its rule. The registry
`VERDICT_EVIDENCE` in `validation/_interpretation.py` holds that evidence, and a rule that no row
covers prints its numbers with `passed=None`. Part A1 ships the registry, the tri-state verdict,
the t placebo, the subset reference with its fold slice, the paired shift of `random_common_cause`,
the equivalence bands of the generated-outcome tests, the placebo with a known treatment mechanism,
and the default refit cap. Any check that needs more than 20 refits is opt-in.

| part | what to add | evidence |
| --- | --- | --- |
| A2 | the MSM tensor placebo, the learned-rule placebo against the sample outcome mean, point plasmode, and the fold rule of `bootstrap_measurement_error` with `bootstrap_stability` | an exact enumeration of the placebo law for each placebo, and a mutation control for each reference value |
| C | the longitudinal refute adapter, shipped. Part C1 ships the Markov placebo, `random_common_cause` with `noise_nodes`, `subset`, and `bootstrap_stability`. Part C2 ships the negative-control outcome, its pre-treatment form, and the future-treatment control. These are descriptive. Part C3 ships the held-history generated outcomes on end-of-study, repeated, survival and competing-risk fits, descriptive until a longitudinal study registers its rows | the exact enumeration of a two-node panel, and a nonzero witness for each control |
| D | the held-design generated outcomes, the future-treatment control, and the measurement-error bootstrap of the structural nested mean model. Part D ships the `structural` assessment family, one declaration per operation, and the placebo, `random_common_cause`, `subset`, `bootstrap_stability`, and `negative_control_outcome` tests, all descriptive | a nonzero witness for each control, and an exact effect for each generated process |
| E | generated processes beyond the Gaussian ATE. Part E1 ships the Bernoulli and bounded processes, per-arm effects, multi-arm treatments, arm levels, and ratios. Part E2 ships missing outcomes, missing treatments, controlled direct effects, `ey_obs`, PAR, PAF, strata, and the clustered plasmode. Part E5 ships the measurement-error bootstrap on panels and on strata variables. Part E3 ships regimes, incremental tilts, modified treatment policies, and MSM coefficients. Part E4 ships the longitudinal plasmode of an end-of-study, repeated-outcome, survival or competing-risk panel. Risk-ratio tilts, the continuous-dose plasmode, and the DR-TMLE estimated-index witness remain | the effect of each process computed exactly, judged by the bands of A1 |
| F | simulated common cause: point laws, the time-fixed longitudinal latent, and frozen-rule replay for learned rules | a zero-strength reproduction and a nonzero witness for each table row |
| G | E-value and omitted-variable bound coverage, and the missingness tilt | a coverage cell for each new interval claim |
| H | marginal sensitivity model bounds. Part H1 ships the two-arm ATE and arm means of a `TMLE` or `DRTMLE` fit with a Gaussian or binary outcome, clusters and repeats. Study SH registers the `continuous` and `binary` limit rows for the ATE of a five-fold cross-fitted `TMLE` with GLM nuisances at $n \ge 8000$, and every other limit stays descriptive. Part H2 adds multi-arm treatments under the one-against-rest model, ATT and ATC on two arms, risk and odds ratios, weights, strata, missing outcomes, and `CTMLE` fits through a refit of the full mechanism. An `AdaptiveIPTW` fit has no outcome regression, so the bounds redirect it to `TMLE`. The bounds of a working-model coefficient of a `ConditionalContrast` projection need the linear program solved for a coefficient of the projection rather than for a mean; `assessment.py` refuses them and names this item | the linear program of the model solved on a finite law, and a mutation control for each nuisance |
| J | the band-rank placebo on a dose whose declared support is a function of the covariates or the history, shipped: each dose's position within its band is permuted or kernel-drawn, then mapped into the receiving unit's band. The follow-up study SJ registers `L2` rows for its cells PJ1 and LJ1, and every other banded reading stays descriptive. A stratified draw for a bound pattern that varies by row, or for an atom outside some band, is exact but not built | an exact enumeration of the point and the longitudinal placebo laws, and a mutation control for each guard |
| I | every applicable instrument for `AdaptiveIPTW`, shipped: every point `refute` test, simulated confounding on the arm axis, and the derived risk ratio of the E-value. Each study-backed reading stays descriptive until the follow-up study SI registers its rows | an exact enumeration of the placebo law, a zero paired shift on a known mechanism, and a zero-strength reproduction |
| K | refutation and omitted-variable and marginal bounds for a kernel-smoothed dose-response curve (`DoseResponseTMLE`). Each pair is a smoothed mean outcome at one dose, and the placebo, common-cause and subset references of `refute` are written for a contrast or an arm mean of a point treatment. The result keeps no estimator to refit | a reference value for each test at a pair, exact on a finite law, and the representer of a pair for the bounds |
| L | refutation and sensitivity checks for mediation effects (`MediationTMLE`). The identification has three no-confounding conditions, and a cross-world one for the natural effects, so a bound for one missing confounder does not carry over, and the references of `refute` are written for a contrast of a point treatment. The result keeps no estimator to refit | a declared reference for each test of a block or an effect, exact on the finite mediation law, and a derived bound for each no-confounding condition |
| M | refutation and sensitivity for `BlipProjection`: the node-t placebo, the linear program over the coefficients, the missingness tilt, and the sub-panel replay of simulated confounding. Each request refuses today as `implementation_gap`, and the E-value as `different_estimand` | an exact reference for each rule on the discrete laws of `tests/discrete_law_blip.py`, and a nonzero witness for each sign and mask |
| N | extend the [interval check](technical-reference/validation-methods.md#interval-check) beyond binary outcomes, to strata, clusters, weights and sampling designs, missing data, intermediates, multiple visits and collaborative TMLE | specify the sampling law and risk alternatives for each design, then check exact truths and screen ordinary and sparse samples |

Each short-study follow-up adds the registry rows that its passing cells license. A failed cell
keeps its rule descriptive. Parts C to G hold the requests that the tables below list. Each
refusal of such a request names X82.

Acceptance: a fast test of each rule against its exact reference, a nonzero witness or mutation
control for every sign, mask and guard, an empty-registry test that proves each unlicensed rule
prints `passed=None`, and a docs audit for each part.

#### Parts C and E: refute adapters and generated processes

`refute` and `bootstrap_measurement_error` refuse the requests below. Each row needs a
generated-outcome process whose effect is exactly computable from its generated law. Such a row
needs an exact calculation and no new theory.

| part | request | step |
| --- | --- | --- |
| C | a longitudinal refute adapter and a longitudinal generated-outcome process | a sequential outcome process that reads the baseline covariates and the treatments only, or one that also generates each time-varying covariate. Then the sequential g-formula on the generated law gives the effect exactly |
| E (b) | a generated-outcome process for a continuous treatment | a registered process whose mean is linear in the dose, with the policy truths of E (c) |
| E (c) | a generated-outcome truth for a risk-ratio tilt, a modified treatment policy in the plasmode of a continuous dose, or a functional other than `BackdoorMeanContrast` | a risk-ratio tilt reads the propensity, so it runs in the plasmode only. A continuous-dose plasmode needs a frozen law of the dose, such as a Gaussian linear model of `A` on `W`. Part E3 shipped the regimes, the incremental tilts, the modified treatment policies and the MSM coefficients |
| E (d) | a plasmode on a fit with weights, or with two of a missing outcome, a missing treatment and an intermediate | a joint frozen model of the observation processes, and a law for the weights |
| E (e) | a plasmode witness that sees the DR-TMLE linear remainder on a law with an estimated index | a law and a sample size where the remainder is at least 0.5 SD at a test cost that the fast tier allows. The probes of part E2b found none. They used a randomized missing-outcome `DRTMLE` fit, a wrong outcome GLM, and a slow missingness learner with an offset `c n^(-1/3)`. Each refit took about 2 s at n = 500 to 4,000 and about 4 s at n = 16,000. The `ey1` bias reading was +0.02 to +0.12 SD at n = 500 (R = 60), -0.05 to -0.14 SD at n = 2,000 to 4,000 (R = 100 to 200), and -0.02 to -0.23 SD at n = 16,000 (R = 40). The known-mechanism control read about 0. The bias reading fails only when its whole interval leaves the 0.2 SD band. The interval half-width is about 0.3 SD at R = 40 and about 0.1 SD at R = 400, so a reliable failure needs a bias of about 0.3 SD or more. No tested size reached that bias. Section 3 of `LINEAR-REMAINDER-AUDIT.md` in the plans repository measures -1 SD at n = 16,000 on its law M. The plasmode draws `Y` from the declared `BernoulliAdjustmentOutcome`, not from law M, so the wrong outcome GLM has a different error. The probes did not test whether that difference explains the gap. The scripts and logs are in `reviews/x82e2b/` in the plans repository |

Acceptance: each process's effect checked against an exact calculation; a pre-fit refusal test
for each request that stays refused.

#### Part D: structural nested mean model assessment

Part D ships the `structural` assessment family. Each operation runs or refuses with a reason
code, and `tests/unit/test_structural_refutation.py` checks every row. The rest of the part is in
the table.

| part | what to add | evidence |
| --- | --- | --- |
| D | `future_treatment` on a structural fit | a later treatment that an unmeasured cause of the earlier treatment moves, and one it does not |
| D | held-design generated outcomes on a structural fit | the blips of each generated process computed exactly |
| D | `bootstrap_measurement_error` on a structural fit | a declared error that moves the blips by a known amount |

#### Part F: simulated common cause

Part F has four tables: point laws, the longitudinal latent, further replays, and learned rules.
[X66](#x66-simulated-confounding-beyond-x82-part-f) keeps the joint-axis replay and the DR-TMLE
and C-TMLE replays that need another row first.

##### Point laws

Parts (a) to (g) are shipped. The
[point-law table](technical-reference/validation-methods.md#simulated-common-cause-stress-surface)
gives their contracts and witnesses. [F12](#f12-missing-outcome-simulated-confounding-replay) and
[F15](#f15-controlled-direct-effect-simulated-confounding-replay) keep the compositions that
parts (e) and (f) refuse. The [hard-stop review](technical-reference/hard-stop-review.md) found a
declarable law for each part below. Each law is a declaration with a stated reading, not an
estimator claim. The base law is the pinned DoWhy refuter, `_include_confounders_effect` at commit
`2116d5c`.

| part | request | law and reading | witness |
| --- | --- | --- | --- |
| (a), shipped | a multi-arm treatment | the binary flip applied to the two arms of a declared pairwise contrast $a$ against $b$: $g'_a = (1-s)g_a + s g_b$. The swap is label-invariant by construction. A $K \times K$ transition is not adopted, because no source gives its reading | swapping the arm codes gives identical cells |
| (b), shipped | a clustered fit | the caller declares `latent_level` as `"row"`, `"cluster"`, or mixed with a declared $\rho$. `"row"` and mixed are refused when the treatment is constant within clusters and a cell moves it. `treatSens` 3.0 (`R/genU_contY.R`) is a design precedent for the level, not a base | a cluster-level latent is constant within each cluster |
| (c), shipped | a categorical benchmark covariate | a block calibration over every encoded column of one logical covariate, fitted unpenalized. The shipped helper's default L2 penalty breaks reference invariance, so the contract changes the fit | relabelling the reference level gives the same strength |
| (d), shipped | estimated weights | hold the supplied weights fixed. Each cell targets the fit's weighted population, $E[w\,h(W, A', Y')]$. Regenerating the weights is not adopted, because it defines no population that the fit targets | the replay at zero strength reproduces the weighted estimate. At a declared nonzero strength on a finite law, the replay cell equals $E[w\,h(W, A', Y')]$ computed exactly. A mutation that drops $w$ from the perturbed refit fails that check |
| (e), shipped | a missing outcome or a missing treatment | outcome-axis cells, and a declared observation mechanism that reads the covariates only, so $\Delta \perp (A', Y') \mid W$ | a mutation that lets the mechanism read $A$ fails the declaration check |
| (f), shipped | an intermediate | outcome-axis cells, and an intermediate-axis law that flips the binary $Z$ in the latent tail and shifts $Y$ with $A$ held: $g_{Z'} = (1-s)g_Z + s(1-g_Z)$ | $A$ is unchanged. A mutation that flips $A$ fails |
| (g), shipped | a declared `q_bounds` | an outcome shift on the logit scale of $[a, b]$. Values stay inside, and the law is the identity at zero strength. The report gives the share of rows at a bound, which never move. A normal-score option has lower confidence. That option uses $\hat F = \mathrm{rank}/(n + 1)$, so $\Phi^{-1}(\hat F)$ stays finite | each perturbed outcome stays in $[a, b]$ |

Readiness: natural extension, and no new theory for part (d). No part makes an interval claim.
[F12](#f12-missing-outcome-simulated-confounding-replay) and
[F15](#f15-controlled-direct-effect-simulated-confounding-replay) keep the parts that need
identification.

Acceptance: each part's witness; a pre-fit refusal test for each request that stays refused; the
refusal constants changed in the same commit.

##### Longitudinal latent

Shipped. One time-fixed latent is shared by every treatment node, and the DoWhy law applies at each
node. The contract covers uncensored end-of-study fits whose panel has no time-varying covariate
after the first treatment node. That narrowing removes covariates that were generated under the
original treatment. The
[longitudinal-latent table](technical-reference/validation-methods.md#simulated-common-cause-stress-surface)
gives the law and its witnesses. Censoring, survival outcomes, post-treatment covariates, declared
later-node mechanisms, the `IPSI` tilt and time-varying latents stay in
[F13](#f13-longitudinal-simulated-confounding-replay).

A later treatment node has the same structure as a post-treatment covariate when its mechanism
reads an earlier treatment. The data generated $A_2$ under the original $A_1$, so given the
misclassified $A'_1$ the node $A_2$ depends on the latent. The contract defines that induced
association. Each cell reports the association of every node with the latent, and a later node's
value includes the path through the earlier perturbed nodes. The other option restricts the fits
to later-node mechanisms that do not read an earlier treatment. It is not adopted, because every
default nuisance design reads the full treatment history.

Acceptance: the replay at zero strength reproduces the estimate; a nonzero witness at a two-node
law; a pre-fit refusal for each panel outside the contract; for the restricted option, a pre-fit
refusal of a mechanism that reads an earlier treatment.

##### Further replays

The base law is the pinned DoWhy refuter, as in the point laws. Each part below needs a declared
reading of the strengths. No part makes an interval claim.

| part | request | step |
| --- | --- | --- |
| (a), shipped | an MSM with any registered link | the replay refits the MSM under its own link. The law does not read the link |
| (b), shipped | any regime class with a known density | the replay of a regime that is a known function of $W$. A user `Intervention` with `density_kind="known"` qualifies |
| (d), moved to [X85](#x85-typed-study-requests-for-the-risk-ratio-tilt) | a risk-ratio tilt fit | no typed study request reports a tilt, so no tilt fit carries the backdoor identification that the replay reads. X85 adds the requests and the replay |
| (e), shipped | a binary replay under any point estimator whose class declares `simulated_confounding_replay = True` | a refit of the stored estimator on each perturbed draw, with a zero-strength reproduction witness for each estimator. An enumeration test runs every declaring class |
| (g), shipped | a fixed-policy replay under a declaring class | as part (e). X50 and X51 hold the DR-TMLE and C-TMLE regimes and MSMs |
| (j) | a replay of a working-model coefficient of a `ConditionalContrast` projection | a declared reading of a coefficient of the projection under the perturbed draws, with the projection refitted on each cell. `assessment.py` and the replay refuse it and name this item |
| (i), shipped | a binary replay of a parameter off the arm axis, and a continuous replay of a parameter off the policy axis | the replay applied to the refit of that parameter, with a declared reading for each parameter. A multi-arm incremental target swaps the declared arm pair, and each cell refits the mechanism that the odds tilt reads. A known stochastic regime on a continuous dose has no estimator, and [X64](#x64-intervention-and-policy-declarations) holds it |

Acceptance: the replay at zero strength reproduces the estimate; a nonzero witness for each part.

##### Learned rules

| part | request | step | readiness |
| --- | --- | --- | --- |
| (o) simulated confounding, shipped | `simulated_confounding` on a learned-rule fit | each cell refits on the fit's folds with every row's realized fold rule held fixed (`FrozenLearnedRule`), with the $1/V$ fold weights. It reads as confounding of the value of these fixed rules. See [learned rules](technical-reference/validation-methods.md#simulated-common-cause-stress-surface) | natural extension |
| (o) `refute`, shipped | `random_common_cause`, `subset`, `bootstrap_stability` and `bootstrap_measurement_error` on a learned-rule fit | the same frozen-rule replay. A subset or resampled draw carries each kept row's rule value. The generated-outcome tests wait on part E (c) | natural extension |

#### Part G: E-value, omitted-variable bound and missingness tilt

Part G has two tables: the remaining linear functionals and further sensitivity requests. The E-value of a controlled direct effect, of a stratum contrast, of a
standardized contrast with a response mechanism, of a derived `CTMLE` or `DRTMLE` ratio, and of a
`TimeToEvent` pair has shipped. Its confidence limit prints as descriptive until a registered study
covers it ([E-value](technical-reference/validation-methods.md#e-value)).
The missingness tilt of a ratio, of the natural-course mean, PAR and PAF, of a regime mean and of
an MSM coefficient has shipped, with a plug-in spread and no interval away from $\gamma = 0$
([missingness tilt](technical-reference/validation-methods.md#missingness-tilt-and-tipping-gamma)).

The omitted-variable bound of a fit with a response mechanism, a missing treatment, an intermediate
variable, a baseline stratum, or `repeats` above 1 has shipped. Its confidence limits print as descriptive until a
registered study covers them
([omitted-variable bounds](technical-reference/validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)).
The bound of a regime mean, a shift mean on declared dose atoms, and an identity-link MSM coefficient has shipped,
with descriptive limits. The point bound of a DR-TMLE fit and of a selecting C-TMLE fit has shipped under
`assume_consistent_mechanism=True`, with no limits. A per-arm outcome-adaptive fit needs a
declared `mechanism_learner=` for it
([omitted-variable bounds](technical-reference/validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)).

##### Remaining linear functionals

The bound refuses the configurations below. Each parameter is a linear functional of an outcome
regression, or the configuration changes its representer. Theorem 2 of Chernozhukov, Cinelli,
Newey, Sharma and Syrgkanis (2026) gives the bias of a linear functional.

| fit | what the contract must add |
| --- | --- |
| `rr_tilt` axis | the representer of each risk-ratio tilt |
| an MSM with a continuous dose | the representer and the Gram matrix at the quadrature doses |
| an MSM with a link other than `"identity"` | a bound for a coefficient that is not linear in the regression |
| a randomized, fold-tuned, or joint policy set | the combination of the component representers |
| a shift on a continuous dose | a representer for a fitted dose density, and a guarantee that $\hat\nu^2$ is positive |
| a stratified projection of a `ConditionalContrast` | a representer for each stratum coefficient and each marginal coefficient |
| a log-ratio projection coefficient | a bound for a coefficient that is not linear in the regression, as for an MSM with a link other than `"identity"` |

Each contract names the representer, the $\nu^2$ estimator, and its influence curve. The evidence
needs an exact finite-support law, as `tests/unit/test_omitted_variable_axes.py` has for the
shipped axes. Longitudinal fits stay in [F16](#f16-longitudinal-sensitivity-bound-estimation).
The `ipsi` axis stays refused, because its functional depends on the treatment mechanism.

##### Further sensitivity requests

[F34](#f34-e-values-beyond-the-total-population-arm-contrast) keeps the E-value among the treated
or the controls, and the E-value of a regime or policy contrast.

| part | request | step |
| --- | --- | --- |
| (d) | the derived risk ratio after fold evaluation | the fold-evaluated ratio of X61 part (c). No new theory is needed beyond that part |
| (g) | a benchmark that drops every covariate | an intercept-only short model. It depends on X63 part (c) |
| (j) | the missingness tilt and `tipping_gamma` of a working-model coefficient of a `ConditionalContrast` projection | the tilt of each arm regression carried through the projection's coefficient map, with a declared reading of the tilt for a coefficient. `assessment.py` refuses both and names this item |

Acceptance needs each check below.

- a nonzero witness for each changed term;
- a mutation control for each part that adds a term;
- a registered study for each part that reports a confidence limit.

### X85. Typed study requests for the risk-ratio tilt

`study._refuse_typed_tilts` refuses a `RiskRatioTilt` in `ModifiedTreatmentPolicy` and
`ModifiedTreatmentPolicyEffect`. A tilt fit is direct, `TMLE(policies=[RiskRatioTilt(...)])`,
and it records no identified effect. `simulated_confounding` reads backdoor identification, so it
refuses a tilt fit.

| part | request | step |
| --- | --- | --- |
| (a) | typed requests that report `ey_rr_tilt` and `ate_rr_tilt` | a typed mean and a typed contrast on the `rr_tilt` axis, each with its identification artifact |
| (b) | `simulated_confounding` on a tilt fit | the policy reading: the replay applies the known tilt rule to the perturbed treatment of each cell. The incremental reading rebuilds the mechanism, and it belongs to the odds tilt `ipsi` |

Acceptance: the typed requests reproduce the direct fit; the replay at zero strength reproduces the
estimate; on a finite law, a cell equals a hand application of the rule to the perturbed treatment.

### X87. Marginal sensitivity model bounds that need a second sensitivity parameter

`sensitivity.marginal_sensitivity_bounds` refuses the requests below. The marginal sensitivity
model bounds how an unobserved `U` moves the odds of treatment. Each request needs a bound on a
second mechanism, and no read source defines it. A longitudinal fit is refused under
[F16](#f16-longitudinal-sensitivity-bound-estimation).

| part | request | step |
| --- | --- | --- |
| (a) | a controlled direct effect | a bound on the confounding of the intermediate and the outcome, with its own parameter |
| (b) | a missing treatment | a joint model of `U` on the treatment and on its observation |
| (c) | ATT or ATC on more than two arms | a bound on `E[Y(b) | A = a]` for two arms that the one-against-rest model does not restrict |

Acceptance: a read source for each bound; the linear program of the joint model solved on a finite
law; a registered coverage study for each interval.

### X91. Survival targets across the estimators

The survival targets of this item are delivered ([delivered items](roadmap-delivered.md)): the
risk under eliminated competing events, collaborative TMLE of a risk curve (`SurvivalCTMLE`, part
(b)), the simulated common-cause replay of held survival fits (part (c)), separable effects with
baseline covariates (part (d)), the drift-corrected survival TMLE (`SurvivalDRTMLE`, part (f)) and
the continuous-time TMLE of competing risks (`ContinuousSurvivalTMLE`, part (g)). The
[eliminated competing events](technical-reference/method-evidence/eliminated-competing-events.md)
study is paired with R `lmtp`. [X6](#x6-continuous-time-survival-and-competing-risks) holds
what the continuous-time TMLE leaves open.

This item holds the compositions of the delivered parts that a fit still refuses or labels
experimental. Each refusal or label that names X91 for missing work points at one of these
requests. The separable refusals that redirect to `LTMLE(survival_model="hazard",
targeting="one_step")`, or that refuse `eliminate=` beside a `Separable` regimen as a different
estimand, also carry the X91 id, but they mark no missing work.

| part | request | base | readiness |
| --- | --- | --- | --- |
| (e) | separable effects with time-varying common causes | Stensrud et al. (2021), Section 6.2, Equation (19) | refused: no source gives an efficient influence curve |
| (h) | a `Separable` regimen beside a learned regimen or a marginal structural model, with `node_bounds=`, `stopping=` other than `"relative"`, `iterate="best"` or `n_bootstrap=`, beside a regimen that is not one static level, or with two first causes in one fit | the factor-wise targeting of part (d), which has no form of these yet | not yet reviewed |
| (i) | the generated-outcome refutations (`dummy_outcome`, `simulated_outcome`, `plasmode`) of a fit with `eliminate=` or a `Separable` regimen | a generated survival process that declares the eliminated causes' hazards, or each cause's hazard under the two treatment components | no new theory |
| (j) | the simulated common-cause replay of a separable-effects fit | the survival replay of part (c). The latent shifts every cause's event, so it breaks the dismissible-component conditions the separable estimand rests on | needs a replay that keeps those conditions |
| (k) | supported continuous-time intervals outside the measured configuration of part (g): n below 1,000, an in-sample fit, other learners or settings, more than one restricted horizon or one past the last target time, a ratio without restricted means, smooth contrasts, and early or late event shares. The `experimental` label of these fits names X6 | a registered study at that configuration. [X6](#x6-continuous-time-survival-and-competing-risks) holds the early-time standard error, other cause counts and the band | no new theory |
| (l) | the path calibration readings (`censored_pit`, `local_calibration`) of a longitudinal fit with `eliminate=` | the fit reads censoring and the eliminated causes as one composite retention; which clock reads an eliminated cause is not derived (X131 plan, Part C, section 2.6) | needs a derivation of the eliminated cause's clock |

`AdaptiveIPTW` on a survival outcome and a structural nested failure-time model are not planned:
no source extends either, and both refusals name `LTMLE`. The longitudinal sensitivity bounds stay
with [F16](#f16-longitudinal-sensitivity-bound-estimation).

Acceptance: each part that ships needs exact-law checks with a nonzero witness of each new term,
a mutation control, and a registered study. Each request that stays refused needs a pre-fit
refusal test.

### X95. Dose-response intervals below the support floor

`DoseResponseTMLE` labels a pair whose clever covariate has a node Kish effective size below the
declaration's `support_floor` with the `low_dose_support_plugin` status: its interval is shown and
experimental. The default floor of 60 was accepted by an acceptance study on fresh seeds, which
measured the intervals near it; this item is about the intervals below it and about the band.

The
[near-floor study](technical-reference/method-evidence/dose-response-near-floor.md) measures the
shipped interval at four supported pairs just above the floor, at n = 2,000 with the true nuisances,
where it covers 0.946 to 0.962. Reported without a gate, it covers 0.940 at one stratified pair, and
0.939 to 0.944 among the supported fits of a heavy-tailed law. Every coverage quoted below is that of
the Wald interval, which a pair took before it took the skew-widened $t$.

The X93 pilot read the sample Kish size, which the label used then. It found that this fitted Kish
size does not separate the intervals that under-cover from those that do not. At the tail pair
(bandwidth 0.5, dose 0.4, n = 1,000), coverage was 0.938 below the floor and 0.934 above it, and
it fell from 0.944 to 0.924 across the quartiles of the Kish size, because a fit with a larger
Kish size reported a smaller SE without a smaller error. The stratified pair at dose 0.25 in
$V = 1$ at n = 4,000 covered 0.908 at a mean Kish size of 69, with 2.9% of its fits labelled
(`tests/studies/dose_response_pilot.csv.gz`). The previous registered run (`58538bfa`) labelled by
the sample Kish size with a floor of 50. At the tail pair its 3,350 unlabelled fits covered 0.922
and its 650 labelled fits 0.948, and the stratified pair at n = 8,000 covered 0.921.

The current registered run (`d04af48c`, `tests/canonical/dose_response/pair-support.csv`) labels
by the node Kish size with the floor of 60. At the `tail` pair the 2,354 fits above the floor
covered 0.937, and the 1,646 fits below it covered 0.933. The stratified pair at n = 8,000 covered
0.927 with an SE ratio of 0.96. Its mean node Kish size was 139, and all 4,000 fits were above the
floor.

This item has six parts.

- (a) Find a support diagnostic that tracks the interval's error, label by it, and measure the
  interval near the new threshold, at small bandwidths and at tail doses, in a registered study.
  Raising the Kish floor would label more of the fits that cover and few of those that do not.
  The X93 run publishes the coverage split by the current label (`pair-support.csv`). The
  pair's influence-curve Kish size (`diagnostics.influence()`) is one candidate diagnostic.
  The dose-response tutorial's probe (`reviews/notebook-review/probes/dose-response/`) found a
  case neither fitted Kish size flags: at n = 4,000, intervals at a dose the treatment mechanism
  rarely gives some covariate groups covered 0.76 to 0.82 while the clever-covariate Kish size
  stayed far above the floor (median 250 to 330) and the influence-curve Kish size near 70. The
  true nuisances covered 0.93 there (SE ratio 0.81), so the sample is pre-asymptotic at that dose;
  with fitted nuisances the SE ratio fell to 0.60 to 0.69.
- (b) Clustered rows. `DoseResponseTMLE` refuses `id=`. Its intervals and band would need the
  package's few-cluster rule: the status `few_cluster_plugin` and a $t$ reference below 40
  clusters, which the multiplier band does not take.
- (c) A declared treatment mechanism and declared dose atoms. `DoseResponseTMLE` fits its own
  binned dose density and refuses both: a known density would replace the fitted one in the
  clever covariate, and an atom would need a point mass in the quadrature and the band.
- (d) Contrasts between declared dose pairs, such as the difference of the curve at two doses,
  with an interval from the pair's joint influence curve. Experimental until a registered study.
- (e) The study route's open settings. `CausalStudy.identify(DoseResponseCurve(curve))` fits
  `DoseResponseTMLE` on a `PointTreatment` design and refuses, before any learner, a dose given
  over time (`LongitudinalTreatment`, `TimeToEvent` and `LongPanel`) and four method settings:
  repeated cross-fitting (`repeats > 1`), a reused `split_plan`, the bootstrap (`n_bootstrap`,
  `bootstrap_resampling`) and treatment screening (`screen_treatment`). Repeats need a median
  rule for each pair and for the band. The bootstrap needs a refit of the curve per draw. Once
  implemented, each setting reads experimental until a registered study measures it.
- (f) A small-sample correction for the simultaneous band. A pair's own interval reads its moment
  degrees of freedom and its acceleration, and the band reads neither, so near the floor a pair's
  interval can reach past the band (`result.band_shortfalls`). The first candidate is the envelope
  of the band and the pairs' intervals, which contains the band and so cannot lower its joint
  coverage. It needs a study of its joint coverage and its width.

### X98. Score assessment compositions

`study.assess_score` targets the risk of one external CATE score, or the paired risk difference
of two (`compare=`), by one pooled logistic fluctuation along the score columns. The
[score-assessment evidence](technical-reference/method-evidence/score-assessment.md) gives the
measured configurations. Four requests stay open, and each refusal names this item:

- (a) Three or more scores with a joint interval over every pair. Each pairwise difference's
  influence curve is the difference of two single-score curves (van der Laan, Carone and
  Luedtke, arXiv:2402.01972v2, Theorem 1), so the joint law of the differences follows by
  linearity. A max-$t$ band over the pairs and its registered study remain.
- (b) `target_weights=True`. Every row loads several score columns, which the weighted form of
  the fluctuation cannot carry.
- (c) A declared stopping rule, which needs a stopping context the assessment does not build.
- (d) `targeting_scheme="fold"` or `cv_evaluation=True` on the ATE fit. The assessment fits one
  pooled fluctuation over every row; [X61](#x61-fold-targeting-and-fold-evaluation) records the
  sources for fold-specific updates.

Acceptance: a pre-fit refusal test for each request that stays refused, and a registered study
for each interval claim.

### X92. Plots and visualizations

`cleverly.plotting` ships the figures of a result
([plotting API](api/plotting.md), [the plots tutorial](examples/plots.ipynb)). Each plot draws
numbers the object already holds and never draws an interval or band the fit did not compute.
The figure carries no notes: `cleverly.plotting.notes(fig)` gives the reason for a withheld
interval and says when a result is experimental.

Four requests stay open, and each refusal names this item:

- the truncation curve of a longitudinal fit, whose limits bound a cumulative probability;
- a targeting curve fitted with `target_weights=True` or a declared stopping rule. The curve's
  fluctuation carries one weight column under the relative stopping test only.
- a targeting curve on an ATE fit with `targeting_scheme="fold"` or `cv_evaluation=True`. The
  curve fits one pooled fluctuation over every evaluation row.
- a targeting curve on a replicate-weight design (`replicates=`). Its intervals and band come
  from half-sample draws of the independent units, which would resample the PSU groups without
  the design strata or the replicate columns.

The `grf` comparator runs of the targeting-curve study are pending. The red cell of that study,
the conservative paired TOC(0.1) row, is owned by `X92-paired-conservative`. The area estimates
rest on Yadlowsky, Fleming, Shah, Brunskill and Wager (arXiv:2111.07966, Theorem 3 and
Corollary 7); the pointwise TOC at a fixed fraction and a band over the grid are not covered by
that proof.

Acceptance: structural tests that read the plot's artists, one honesty test with a mutation
control per applicable rule, a docstring example and a render check.

### R2. Evidence-gated Riesz catalog expansion

Expand target by target from the delivered engine of R1, described in the
[Riesz TMLE reference](technical-reference/riesz-tmle.md). Mediation, additional longitudinal
targets, sampling designs, and other nested functionals each require a governing derivation, typed
adapter, registry entry, evidence row, refusal boundary, documentation, and applicable statistical
study. Do not expose a generic engine capability as a certified causal estimand.

Each refusal of a `riesz_tmle` fit that names R2 is one of these items, deferred from R1:

- targets: the ATT and ATC; the natural course and the population attributable risk and fraction;
  stochastic regimes; working-model (MSM) projections; point regimes; controlled direct effects;
  survival and competing-risk targets, horizons and separable targets; dose-response curves;
- policies outside the initial catalog: longitudinal policies, atom-valued policies, tuned caps
  and vector doses, and learned and optimal rules;
- fits: single-fold longitudinal fits and in-sample direct fits; direct cumulative
  representers; a provided representer; sieves beyond 4,096 columns; the bootstrap; fold
  evaluation and fold targeting; independent nuisance folds;
- assessment: truncation curves and simulated confounding; the missingness tilt and the
  marginal sensitivity bounds of an analytic fit; the balance over time of a direct regimen fit;
- the default-deny adapter gap (R-G0), which every functional outside the catalog meets;
- a restricted unpickler: a `RieszResult` loads through cloudpickle with a post-load validity
  check, which runs after the stream has executed and so limits loading to trusted files.

## Future investigation contracts

Each contract below states the kept claim, the kind of argument that it needs, and the boundary
that ships. The [hard-stop review](technical-reference/hard-stop-review.md) gives the sources read
for each verdict.

### F12. Missing-outcome simulated-confounding replay

The pinned DoWhy refuter perturbs the treatment and the outcome only.
[X82](#x82-refutation-and-sensitivity-checks-for-every-estimator) part F, point laws (e), ships the outcome-axis cells
on recorded outcomes. It moves the treatment only under `observation_reads=`, a declared response
mechanism that reads the covariates only. There $\Delta \perp (A', Y') \mid W$ holds, so missing
at random holds given $(A', W)$. Without the declaration, a moved treatment is refused and names
this item.

| kept claim | kind | missing argument |
| --- | --- | --- |
| a replay of the stored estimator when the response mechanism or the treatment-observation mechanism reads the treatment | identification | a flip of $A$ breaks missing at random given $A'$, so the stored estimator does not identify the perturbed law. A refit that carries the original $A$ as an auxiliary variable of the response model identifies it, because $\Delta \perp Y' \mid (A', A, W)$. That refit is a different estimator and needs its own contract |

### F13. Longitudinal simulated-confounding replay

The pinned DoWhy law is a single-time-point perturbation.
[X82](#x82-refutation-and-sensitivity-checks-for-every-estimator) part F, longitudinal latent, ships one time-fixed
latent on uncensored end-of-study fits with no time-varying covariate after the first treatment
node. Each kept claim below is refused before any draw and names this item.

| kept claim | kind | missing argument |
| --- | --- | --- |
| censoring on an end-of-study outcome | identification | a unit whose censoring the replay removes has no outcome, and no fitted outcome law is declared for it. [X91](#x91-survival-targets-across-the-estimators) part (c) replays censoring on survival and competing-risk fits with a held treatment |
| a survival or competing-risk outcome whose treatment is not held | identification | a unit kept at risk past its observed follow-up needs a treatment generated given a history it never had |
| eliminated competing causes | identification | an eliminated cause is a coarsening factor of its own, and the eliminated data has folded it into censoring, so which dropped cause fired is lost |
| a repeated outcome | identification | each node's outcome enters the next node as a covariate, which depends on the latent given the perturbed treatment |
| a declared censoring mechanism | identification | the replay redraws censoring at the perturbed treatment from a fitted model, so the declared factor is false on the replayed panel |
| a time-varying covariate after the first treatment node | identification | a covariate generated under the original $A_t$ depends on the latent given $A'_t$, and the sequential regression conditions on it |
| a declared treatment mechanism at a later node | identification | the declared factor reads the earlier treatment, so the factor of the perturbed node given the perturbed history is not a known function. X82 part F carries a declared first-node factor |
| an `IPSI` fit | identification | the odds tilt multiplies a mechanism that reads the earlier perturbed nodes, and no contract names how the latent enters that tilt |
| a time-varying latent with treatment feedback | identification | a law whose strengths name the feedback. Tan (2025), arXiv:2308.15725v1, Equations (11) and (34), gives bounds and no law |

### F15. Controlled-direct-effect simulated-confounding replay

[X82](#x82-refutation-and-sensitivity-checks-for-every-estimator) part F, point laws (f), ships the outcome-axis
cells, and an intermediate-axis law that flips the binary $Z$ and shifts $Y$ with $A$ held. A cell
that moves the treatment is refused and names this item.

| kept claim | kind | missing argument |
| --- | --- | --- |
| the treatment axis on a fit with an intermediate | identification | a flip of $A$ makes the latent confound $Z$ and $Y$ through the misclassified $A$. No law names the strength of that path. `mediationsens` 0.0.3 simulates a pretreatment latent for natural effects only |

### F26. Confidence limits of the plug-in omitted-variable bound

`nu2_estimator="plugin"` estimates the Riesz second moment as $E_n[\hat\alpha^2]$. That value moves
at first order with the fitted treatment mechanism, because
$E[\hat\alpha^2] - \nu_0^2 = 2E[\alpha_0(\hat\alpha - \alpha_0)] + E[(\hat\alpha - \alpha_0)^2]$.
Its curve $\hat\alpha^2 - \hat\nu^2$ has no term for that fit. The shipped limits add that term
for one admitted set, which the
[learner rule](technical-reference/validation-methods.md#plug-in-limits-and-the-learner-rule)
defines.

On `tests/discrete_law.py` with the oracle nuisances, that curve differs from the Gateaux
derivative of $\nu^2$ by up to 21.3 for the ATE and 45.9 for the ATC. Chernozhukov et al. (2018),
arXiv:1608.00060v7, Section 1.1, record that bias for a non-orthogonal plug-in. DoubleML calls its plug-in fallback non-orthogonal.

| kept claim | kind | missing argument |
| --- | --- | --- |
| confidence limits of the plug-in bound for a learned mechanism other than the admitted set: a declared known mechanism, or a `LogisticRegression` with no penalty or a fixed L2 penalty, bare or after `StandardScaler`, fitted in sample or cross-fitted | regularity | a learner-specific argument, such as an undersmoothing rule, that removes the first-order term. No standard step carries it |

The orthogonal estimator is the alternative. `nu2_estimator="doubly_robust"` estimates $\nu^2$
through the orthogonal score of Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis,
arXiv:2112.13398v5, Section 4, Lemma 2. The repository's earlier citation of version 6, not re-read here, numbers that lemma Lemma 3. Their Theorem 4 gives the limits for
any mechanism learner at its rates. The refusal names this alternative.

The [learner rule](technical-reference/validation-methods.md#plug-in-limits-and-the-learner-rule)
opens the limits for the declared known mechanism and for the admitted `LogisticRegression`, fitted in sample or cross-fitted. A
Super Learner that contains that model stays here, because the bound reads the fit's own $\hat g$.
So do `LogisticRegressionCV`, an L1 or elastic-net penalty, and every other learner.

### F2. Targeted bootstrap inference

The package ships the full-refit bootstrap, in which each replicate refits the whole estimator. Its
registered study `full-refit-bootstrap-and-derived-contrasts` measures in-sample fits with
correctly specified nuisances, and it measures the point-treatment `TMLE` only. A cross-fitted
point-treatment `TMLE` fit publishes the percentile interval under its inferential names, labelled
experimental with a reason that names this item; the cross-fitted longitudinal kinds publish
theirs labelled experimental too. Every `DRTMLE` fit and every `CTMLE` fit prints it as a diagnostic too. An in-sample `TMLE`
fit with a data-adaptive learner still publishes the interval. The registered study measured only
correctly specified nuisances, and this row holds the theory for the data-adaptive case.

| kept claim | kind | missing argument |
| --- | --- | --- |
| full-refit bootstrap consistency with data-adaptive or cross-fitted nuisances | asymptotic | Tang and Westling (2024), arXiv:2404.03064v2, Theorem 3.4, needs condition (B2) for the bootstrap nuisance, and the paper does not treat cross-fitting. A resample can put copies of one row in a training fold and its validation fold |
| a row-resampling (nonparametric) targeted bootstrap for learners other than HAL | asymptotic | Cai and van der Laan (2020), arXiv:1905.10299, Theorem 4, covers a HAL learner with the bound $C$ fixed. Coyle (2017), Theorem 9, covers a model-based bootstrap under a uniform Donsker class. No read source covers the nonparametric bootstrap with another learner |

[X55](#x55-bootstrap-extensions) holds the in-sample bootstrap with finite-dimensional nuisances,
the HAL-TMLE bootstrap, and the model-based targeted bootstrap of Coyle (2017), Theorem 9, under a
uniform Donsker class. Resampling stored
curves, retargeting cached arrays and refitting the complete estimator are distinct procedures. Do
not infer one from the name of another.

### F16. Longitudinal sensitivity-bound estimation

Tan (2025) derives population sensitivity bounds for a terminal outcome under binary, static
longitudinal strategies. The table gives the three kept claims.

| kept claim | kind | missing argument |
| --- | --- | --- |
| (a) a sample estimate of the bounds | asymptotic | the consistency of a nested sample program with generated pseudo-outcomes at each period. Tan, arXiv:2308.15725v1, Section 3.1, leaves estimation with sample data to future work. Shen, Bacak and Kennedy, arXiv:2601.17779v1, Section 5.2, do the same for the incremental analogue |
| (b) an interval for that estimate | regularity | sampling inference for non-smooth bound functionals over periods. Bonvini et al., arXiv:2210.04681v2, Section 6.1, leave the time-varying constraint to future work |
| (c) an omitted-variable bound or an E-value on a longitudinal fit | identification | a per-period latent law that identifies the bias of a sequential g-formula target. The bound of Ding and VanderWeele (2016) reads a point exposure. Chernozhukov et al., arXiv:2112.13398v5, Section 4, bound a functional of a known regression form. The risk-ratio E-value of two static regimens of a `TimeToEvent` fit ships, because one baseline treatment is a point exposure |
| (d) a missingness tilt of the censoring nodes on a longitudinal fit | identification | a tilt law at each censoring node of a sequential g-formula target. No source read here gives one for `LTMLE` or for a confounded regime |

Both longitudinal refusals cite this item.

### F7. Time-respecting cross-fitting

Blocked-temporal and rolling-origin folds wait for a published TMLE result whose dependence
assumptions match the supported data. The kind of missing argument is serial dependence.
Ballinari and Wehrli (2024), arXiv:2411.10009v2, Theorem 4, and Semenova et al., arXiv:1712.09988v6,
give DML results under mixing, not TMLE results. The result must specify which rows may train each prediction
and which asymptotic argument licenses the interval. Ordered indices passed through iid fold
machinery are not sufficient.

### F18. Selector-path C-TMLE inference

The greedy, ordered, discrete, lasso and learners paths, and the per-arm, per-horizon greedy
selection of `SurvivalCTMLE` (X91 part (b)), report point estimates and path diagnostics. They refuse `ci`, `pvalue` and `std_error` under the `working_mechanism_plugin`
status. They report the
ordinary curve at the selected candidate as `plugin_std_error` and `plugin_interval`. That curve
does not establish conditional or unconditional coverage after selection. F18 reopens inference
when a published result supplies the influence function and covariance after the shipped
selection.

A result that reopens a selector path, including `lasso` and `learners`, must bound the
adaptive-mechanism term, or Ju et al. (2018)'s $\Delta(P_1)$, without conditioning on the pair
$(\bar Q_n, \bar Q_0)$, or must show that the term is a product. A term that is linear in
$g_n - g_0$ when $\bar Q$ is wrong does not qualify.

[X52](#x52-parametric-c-tmle-intervals) part (a) holds one declared partial candidate with
parametric learners, where a stacked estimating equation carries the fixed candidate. This item
keeps inference after the stopping-index selection. Its kind is adaptive-optimum inference.

C-TMLE0 (`strategy="derivative"`) ships with the TMLE status under a consistent outcome
regression ([C-TMLE0](technical-reference/collaborative-tmle.md#c-tmle0-the-derivative-covariate)).
The collaborative reading of Ju et al. (2018), Section 5.3, for an inconsistent outcome regression
stays here.

F18 also keeps a fold-specific selection and update on the selector paths, which
`cv_evaluation=True` and `targeting_scheme="fold"` request. No read source derives one. `CTMLE`
refuses both before any learner, and the refusal names this item.

F18 is not a natural extension under the [Eligibility](#eligibility) rule. The selector is a
data-adaptive selection step, which the rule names as one with no established argument. No
published base exists for one stopping index shared across arms.

**The fixed-candidate curve comes first.** The curve is unproved when the candidate's mechanism
limit differs from the treatment law. On `make_instrument(n=2000, seed=44)`, an intercept-only
working mechanism gives a standard error of 0.0441. The sampling standard deviation of the
numerically identical least-squares coefficient is 0.0538. Over 300 greedy fits the ratio is
0.844, and nominal 95% intervals cover in 0.92 of fits.
`TestTheWorkingMechanismDiagnosticMissesTheExactVariance` in `tests/unit/test_ctmle.py` pins the
gap.

Ju, Benkeser and van der Laan (2020), Theorem 1 in Section 3.4 of arXiv:1806.06784v3, show
the form a correction can take: the ordinary curve at the propensity limit minus a term $D_r$
that vanishes at the true propensity. Their construction differs from the shipped selector. A
result must settle this fixed-candidate case before it addresses selection. X52 part (a) settles
it for parametric learners only.

**Sources read, and why none closes F18.** The [source audit](references.md#collaborative-tmle)
gives each locator.

| source | what it gives | what it lacks for F18 |
| --- | --- | --- |
| van der Laan and Gruber (2010), Section 4 | an abstract adaptive-mechanism contribution under fixed-limit and regularity assumptions. Section 4.3 leaves cross-validation over-selection open | the curve after the shipped stopping-index selection |
| Ju et al. (2018), Lemma 2 | a continuous-path contribution that is zero in one correct-outcome, product-rate regime. Corollary 4 gives the LASSO-C-TMLE expansion, whose extra term Lemma 2 makes zero under a consistent outcome regression and product rate. The paper gives no estimator of it otherwise. The shipped lasso path lies outside its conditions | a discrete stopping index |
| Ju, Gruber et al. (2019), *SMMR* 28(2); Ju, Wyss et al. (2019), *SMMR* 28(4); Ju, Schwab and van der Laan (2019), *SMMR* 28(6) | ordinary EIF intervals. The last reports standard errors smaller than the sampling spread | a post-selection theorem |
| Cui and Tchetgen Tchetgen (2024), arXiv:1911.02029v6, Theorems 5.1 and 5.2 | an oracle inequality and selector consistency. Section 6 calls a Wald interval at the selected learners "completely blind to the model selection step" | a limit law |
| Liu (2018), Harvard dissertation, Chapter 2 | asymptotic laws for C-TMLE coefficients and risks, with known candidates, known outcome variance and a known covariate law, for one binary treatment-specific mean | learned nuisances, the discrete stopping rule and joint targets |
| Leeb and Pötscher (2006, 2008) | no locally uniform distribution estimation after model selection in finite-dimensional regression | a transfer to this selector |
| Loftus (2015); Markovic, Xia and Taylor (2017) | selective inference when the selection event is quadratic and Gaussian, or the criterion and target are jointly Gaussian | either property for a targeted-loss selector |
| van der Laan, Carone, Luedtke and van der Laan (2026), [arXiv:2307.12544v2](https://arxiv.org/abs/2307.12544v2), Section 2.2; adaptive debiased machine learning v2. The review did not read Theorem 5 or Corollary 1 | inference after data-driven model selection when the selected model approximates an unknown, fixed oracle submodel | a fixed oracle submodel for the shipped path, and a proof that one global depth from nested targeted-loss folds meets the conditions of that framework |
| Qiu, Luedtke and Carone (2021), arXiv:2003.01856v2, Theorem 4 in Section 4.4 | the ordinary influence function after cross-validation selects a sieve dimension, under Condition C5 at every candidate | a targeting step along a propensity path |
| Dang, Tarp, Abrahamsen et al. (2025), *Journal of Causal Inference* 13:20240041; Bibaut and van der Laan, arXiv:1706.07408v2, Theorems 1 and 2 | a selector trained inside each fold, with a nonstandard limit | this criterion, target and shared stopping index |
| Rothenhäusler (2024), *Electronic Journal of Statistics*, Section 3.4, Theorem 2. The preprint arXiv:2008.12892v2 numbers it Section 3.5, Theorem 4 | intervals after a choice among a fixed finite set of estimators, "usually not uniformly valid" | a fixed set. The shipped path is built from the data |
| Schnitzer, Lok and Gruber (2016), Section 5.3 and Table 3 | simulated under-coverage of ordinary curves for TMLE and C-TMLE with Super Learner | a construction |

Three further sources were read from their abstracts only: Schnitzer, Sango, Ferreira Guerra and
van der Laan (2020); Zrnic and Jordan (2023); and Van Lancker, Díaz and Vansteelandt (2024),
arXiv:2404.11150v2.

**Routes that a result can take.**

| route | what it needs |
| --- | --- |
| a uniform expansion | every candidate has the same deterministic curve $D_0$, with $\widehat\psi_{n,k}-\psi_0=(P_n-P_0)D_0+r_{n,k}$ and $\max_{k\leq K_n}\lVert r_{n,k}\rVert=o_p(n^{-1/2})$. Substitution of any data-dependent $\widehat k$ then keeps the expansion, and Cramér--Wold gives the vector result at a fixed number of arms. It is plausible when every candidate converges fast to the same nuisance limits, and not under one-sided robustness |
| selector stability | a unique oracle candidate, a risk margin, uniform risk convergence, and a stable covariate identity at each depth. An oracle risk inequality alone proves none of these. Shao's linear-model result shows that prediction-efficient fixed-fold cross-validation need not select consistently |
| a construction change | select the depth inside each outer training fold, and evaluate on its held-out rows only. Orthogonal-score arguments then treat the selector as nuisance learning, under its rate conditions |
| a data-adaptive target | honest splitting permits any target generation, and the same-sample theorem needs a uniform expansion, Donsker control and curve convergence. Either regime concerns a data-adaptive estimand, not the fixed target that the package reports |

The oracle projection's efficiency bound is typically smaller than the nonparametric bound. A
result could therefore confirm the current curve or require a different one.

**Acceptance.**

- The result covers the selected index and the selector's three split layers: outer nuisance
  folds, selection folds and inner selection-training folds. Learner folds and repeat draws are
  separate layers.
- It establishes whether the current curve suffices or an added contribution is needed. It
  states the remainder, the rate conditions and the covariance for every supported target vector.
- Each analysis regime is its own proof cell. An iid, complete-outcome, unweighted, unstratified,
  single-repeat result certifies only that cell. Missing outcomes need the response-mechanism
  terms, fixed weights a weighted empirical-law result, estimated weights their first-stage
  contribution, clusters a cluster-level expansion, strata stratum-specific expansions and their
  joint covariance, and repeats the median and split-dispersion aggregation.
- The multi-arm case picks one stopping index for every arm. A result gives the full vector
  influence function and its cross-covariance with the ordinary curve, and it differentiates the
  reduction of the target vector to one scalar risk. A per-arm copy of a binary correction does
  not recover those terms.
- A new contribution propagates through pointwise and simultaneous inference. The evidence needs a
  fixed-candidate reduction and repeated-sampling coverage where the chosen candidate changes.
  Each repeat keeps its path and its selected index.
- [Red-cell owners](#red-cell-owners) names the cells of the
  [point-treatment](technical-reference/method-evidence/selector-based-point-treatment-c-tmle.md)
  and [multi-arm](technical-reference/method-evidence/selector-based-multi-arm-c-tmle.md) selector
  studies, and of the [candidate-sequence](technical-reference/method-evidence/c-tmle-candidate-sequences.md)
  study's `selector_necessity` family, that must pass.

### F19. Outcome-adaptive C-TMLE generated-design inference

Outcome-adaptive C-TMLE selects no candidate. Its shared design, `oat_design="shared"`, fits one
categorical treatment mechanism on the estimated vector of arm-specific outcome predictions. Its
per-arm design, the default, fits one binary mechanism per arm on that arm's own prediction.
Every `oat` fit that `per_arm_parametric_support` refuses takes the `generated_design_plugin`
status, including an `ey1`-only request and a per-arm fit with `strata=`, `delta=` or
`treatment_delta=`. A per-arm fit with the pair `ParametricOutcome` and `ParametricMechanism` that
the predicate admits reports an interval
([X58](#x58-per-arm-outcome-adaptive-c-tmle-intervals-with-a-parametric-outcome)).

On the refused fits, `ci`, `pvalue` and `std_error` refuse, and `plugin_std_error` and
`plugin_interval` keep the ordinary adaptive-propensity diagnostic. This item holds the interval of the per-arm
[strata and missing-data fits](technical-reference/collaborative-tmle.md#baseline-strata-and-missing-data-in-the-per-arm-design)
as well. Their observation factors are generated regressors in the same sense.

The cross-fitted fit follows the paper's fold-local nuisance nesting. One outcome model, fitted on
fold `v`'s training rows, creates both sides of that fold's generated design. The adaptive
propensity is fitted on the training side only, and both nuisances are evaluated on the held-out
side. A mutation test changes every evaluation outcome without moving either nuisance on those
rows.

[X58](#x58-per-arm-outcome-adaptive-c-tmle-intervals-with-a-parametric-outcome) holds the per-arm design with a regular parametric outcome model:
a corrected curve, its covariance and its Wald interval under a declared support predicate. X58 parts (a) to (d) are delivered, and X58 holds the unmeasured counts, the unsupported configurations and the stack-failure status.
[X52](#x52-parametric-c-tmle-intervals) part (b) holds the composite per-arm cells, and part (c)
holds the shared design with a parametric outcome and design. This item keeps five claims. The table gives the kind of
argument that each one needs.

| kept claim | kind of missing argument |
| --- | --- |
| a flexible outcome learner. The Riesz representer of the generated-design term reads $1/g_0$ | asymptotic |
| a nonparametric shared multinomial design | regularity |
| the cross-fitted construction. Appendix D states no theorem | asymptotic |
| the $(1/V)\sum_v$ fold average under `cv_evaluation=True`, and a fold-specific update under `targeting_scheme="fold"`. Appendix D outlines the fold average and states no theorem. `CTMLE` refuses both before any learner | asymptotic |
| local uniformity over the nonparametric model | asymptotic |

**The published base.** Benkeser, Cai and van der Laan (2020), *Statistical Science*, Theorem 1,
proves under six regularity conditions that the ordinary curve needs no first-order
generated-design term for one binary treatment-specific mean. This item names each appendix by
its letter in arXiv:1901.05056v1. Appendix D builds a binary ATE with both arm predictions and one
signed fluctuation coefficient, states no theorem for it, and outlines a pooled-validation
CV-C-TMLE. The article points to Appendix G for the conditions of Theorem 1, and Supplement A
labels them Appendix F. The [references](references.md) entry records the mismatch.

**The per-arm design's generated-design term.** The per-arm design is Theorem 1's construction
for each arm. Theorem 1 needs its condition (v), which bounds the derivative of
$P(A = a \mid \bar Q_n, \bar Q_0)$ in $\bar Q_0$. For a root-$n$ outcome regression on a
continuous $W$, that derivative grows like $n^{1/2}$, so the remainder $R_{24}$ is first
order.

For a parametric outcome model, the term is $c^\top \mathrm{IF}_\beta$, with
$c = E[(1 - g_0 / G)\, \partial \bar Q / \partial \beta]$, when the design learner is consistent
for $G = P(A = a \mid \bar Q(a, W))$. With a parametric design learner, the $\epsilon$ and
$\gamma$ terms also enter. [X58](#x58-per-arm-outcome-adaptive-c-tmle-intervals-with-a-parametric-outcome) part (a) derived and implemented the
complete term for the admitted configuration. The x17
ratios below measure the omission on one law. They do not show that it is zero.

The registered study
`ctmle-oat-per-arm` measured standard errors 8 to 24 percent too small, flat in $n$, and its
cells with the design pinned to the truth were calibrated.
`tests/diagnostics/x17_generated_design/run.py` adds the term with the true $g_0$ and restores the
ratio to 1.03 at $n$ = 1,500 and 0.98 at $n$ = 6,000. [The applied revert](technical-reference/collaborative-tmle.md#the-applied-revert) gives the
cells. The term needs $g_0$, which the design exists to avoid, and the influence function of the
outcome learner. No source read here gives either for a flexible learner with the targeting
step.

**What ships against Appendix D.** `CTMLE` refuses `targeting_scheme="fold"`, so the fluctuation is
one pooled coefficient on the stacked out-of-fold rows, as Appendix D outlines. Two divergences
remain.

| divergence | what ships | what Appendix D outlines |
| --- | --- | --- |
| the final average | the stacked whole-sample plug-in, because `CTMLE` refuses `cv_evaluation=True` | the $(1/V)\sum_v$ fold average. With fixed $V$, near-balanced unweighted folds and bounded predictions, the difference is $O(V/n)$ |
| the fluctuation dimension | a joint fluctuation with one column for each arm, from which the means, ATE, RR and OR follow | one signed coefficient for the binary ATE |

**Why the nonparametric shared design is not a natural extension.** It fits one shared
multinomial mechanism on `K` estimated columns and uses a `K`-column joint fluctuation. Cramér--Wold turns
proved scalar joint expansions into a vector limit. It does not prove those expansions, their
remainders, or the covariance that the shared learned mechanism induces. The cross-fitted default
is further outside Theorem 1, because Appendix D only outlines its proof.

**Sources read, and why none closes F19.**

| source | what it lacks |
| --- | --- |
| archived `ctmle3` and the `drtmle` `adapt_g` option | each is implementation provenance and reports the ordinary curve. Neither is an inference theorem |
| DOPE, Theorem 4.3 and Proposition 4.4 | it proves inference for a data-adaptive target conditional on a representation learned on an independent sample. A fixed target can need a further delta-method variance. Its appendix leaves the dependent fold-oracle proof open |
| outcome-adapted AutoDML | a sample-split result, and no result for the cross-fitted construction |
| Escanciano and Pérez-Izquierdo (2023) | second-step orthogonality removes the indirect first-step effect. The direct effect of learning the generated regressor remains |
| Zhang, Shao, Yu and Wang (2018); Ma, Zhu, Zhang, Tsai and Carroll (2019), abstracts only | estimated dimension reduction can change the variance or keep efficiency. Neither has a targeting step or a shared multinomial mechanism |
| Schnitzer, Talbot, Liu et al. (2026), *Statistics in Medicine* 45(1-2):e70316, abstract only | it selects covariates for a longitudinal treatment model, and fits no mechanism on estimated outcome predictions |

**Open items.** A result states a verdict on each one.

| open item | what a result must settle |
| --- | --- |
| the per-arm generated-design term | an analogue of $c^\top \mathrm{IF}_\beta$ for a flexible outcome learner, or an estimator of the term that does not need a consistent full mechanism when no other derivation supplies one, or a source that shows the term vanishes under a stated condition. [X58](#x58-per-arm-outcome-adaptive-c-tmle-intervals-with-a-parametric-outcome) shipped the joint estimating equation for a parametric outcome, which does not settle this item |
| one shared multinomial | one categorical fit on `K` estimated columns supplies every arm's clever covariate, so an inconsistent column for one arm enters every other arm's mechanism |
| vector target and simultaneous inference | the joint covariance and the simultaneous critical value, not the per-arm variance alone |
| uniformity, for both designs | each estimator is superefficient by design, so a pointwise limit law does not give locally uniform coverage. A pointwise claim under stated regularity conditions, such as the [X58](#x58-per-arm-outcome-adaptive-c-tmle-intervals-with-a-parametric-outcome) claim, does not need a uniformity result. It states that it is pointwise |
| transport of the shared design beyond the source law | missing outcomes need the response-mechanism expansion. Fixed weights need a weighted empirical-law result, and estimated weights a first-stage contribution. Clusters and strata need dependence- and stratum-specific expansions. Repeats need the median and split-dispersion aggregation |

**Acceptance.**

- A result covers the exact cross-fitted multi-arm construction, and it separates a fixed target
  from a target conditional on the learned design.
- For the per-arm design, the revert cells of `ctmle-oat-per-arm` pass their declared bands under
  a fresh declaration. The support predicate `per_arm_parametric_support` replaced the global per-arm
  flag, and it admits the validated configurations only.
  [X58](#x58-per-arm-outcome-adaptive-c-tmle-intervals-with-a-parametric-outcome) part (a) shipped its first scope.
- It establishes whether the current curve suffices or an added representation contribution is
  needed.
- It covers the requested joint means or contrasts and their covariance. It states the remainder,
  the nuisance-rate conditions, and whether its claim is pointwise or locally uniform.
- A new contribution propagates through pointwise and simultaneous inference.
- The evidence needs a fixed-design reduction, a generated-design comparison, and registered
  coverage for every claimed treatment and target dimension.
- A contraction of the generated-design pair needs a two-sided equivalence margin or a declared
  sample-size ladder. A deliberately invalid design can serve as a negative control, and the
  learned design cannot.

The registered evidence is in the
[point-treatment](technical-reference/method-evidence/outcome-adaptive-point-treatment-c-tmle.md)
and [multi-arm](technical-reference/method-evidence/outcome-adaptive-multi-arm-c-tmle.md) studies.
The point-treatment generated-design pair passes its own calibration bands. The multi-arm pair
passes its coverage band, and both of its standard-error intervals cross the 1.07 upper bound. No
result there identifies a first-order term.

### F21. Other missing-outcome CV-TMLE variants

[X53](#x53-missing-outcome-cv-tmle-variants) holds the `TMLE` variants: fold targeting, the median
over a fixed number of splits, a cross-fitted missing treatment, the off-contract axes, and the
four stacked follow-ups. This item keeps the cross-fitted `DRTMLE` compositions.

| kept claim | kind | missing argument |
| --- | --- | --- |
| a cross-fitted `DRTMLE` with `delta=` or a missing treatment | asymptotic | the package's argument for the cross-fitted DR-TMLE covers the complete-data foldwise construction ([DR-TMLE targeting](technical-reference/dr-tmle/targeting.md#reduced-regression-cross-fitting)). The composite reductions condition on a mechanism of up to three factors, and the randomized missing-outcome route fits five reductions. Neither route has foldwise slabs or an argument for them. No read source gives one |

A cross-fitted `DRTMLE` fit with missing outcomes refuses before any learner, and its message
names this item. A C-TMLE selector fit takes `working_mechanism_plugin`, which
[F18](#f18-selector-path-c-tmle-inference) holds. Every `strategy="oat"` fit takes
`generated_design_plugin`, which [F19](#f19-outcome-adaptive-c-tmle-generated-design-inference)
holds.

`AdaptiveIPTW` cross-fits the composite with a fold-wise reduced regression on leave-two-folds-out
designs, for the arm keys and the regime keys, so term [B] does not arise there. Its own open condition is continuity of the reduced fit
in the pooled $\epsilon$ ([S5](technical-reference/adaptive-iptw.md#contract)). It reports point
estimates only there. [X53](#x53-missing-outcome-cv-tmle-variants) part (c) holds the construction of
the composite mechanism from out-of-fold factor fits. `AdaptiveIPTW` cites it for that mechanism
only.

Triage question: could the point-only reduction reopen the cross-fitted missing-data refusals of
`DRTMLE` or `TMLE`?

### F22. Grouped cross-fitting beyond point-treatment TMLE

The package draws whole-cluster outer folds for the ordinary cross-fitted point-treatment TMLE,
DR-TMLE and longitudinal TMLE. The C-TMLE selector and outcome-adaptive paths refuse `id=` at
every `cross_fit` setting. `CTMLE(strategy="derivative")` admits `id=` with the TMLE clustered
result.
[X51](#x51-c-tmle-point-estimates-for-further-targets) part (e) holds the clustered point
estimates, with a cluster as the unit and whole-cluster folds. The clustered versions of the
parametric cells, X58's cells included, move with [X52](#x52-parametric-c-tmle-intervals) part (d). This item keeps every
other clustered C-TMLE interval. Its kind is asymptotic.

| composition | what ships | what a result must supply |
| --- | --- | --- |
| a C-TMLE selector or outcome-adaptive interval with `id=` | refused at every `cross_fit` setting (`CTMLE._resolve_estimands_for_data`) | a split law for the selection folds and the nested selection folds under clustering, and the cluster-robust variance of the candidate the search stops at. [F18](#f18-selector-path-c-tmle-inference) and [F19](#f19-outcome-adaptive-c-tmle-generated-design-inference) are open for iid rows, so a clustered result needs them first |

The other grouped compositions take the cluster as the sampling unit, and the
[natural-extension verdicts](technical-reference/natural-extension-verdicts.md) qualify them as
natural extensions. The cross-fitted interval at unequal cluster sizes and the $t$ reference at
few clusters ship ([clusters](technical-reference/inference.md#clusters)), and
[F28](#f28-finite-sample-limits-of-clustered-intervals) holds their finite-sample limits.
Cross-fitted longitudinal TMLE with `id=` ships with whole-cluster folds
([longitudinal clusters](technical-reference/longitudinal-tmle.md#clusters)).

The grouped point-treatment split is supported for the partition alone. Wang, Park, Small and Li
(2024), Section 4.2 and Theorem 4(b), prove a cross-fitted result under a random, roughly equal
partition of the clusters. Their estimator is AIPW-type with a cluster-level treatment. The rest is
the package's own estimating-equation argument, which the
[fold and outcome-scale rules](technical-reference/cv-tmle.md#grouped-folds) state with its four
conditions: independent clusters, equal cluster sizes, no interference, and the usual remainder
rates. The registered
[clustered point-treatment CV-TMLE study](technical-reference/method-evidence/clustered-point-treatment-cv-tmle.md)
is its only empirical witness.

The source audit found related work.
[Grouped folds and clustered cross-fitting](references.md#grouped-folds-and-clustered-cross-fitting)
gives every source the audit read, with the version whose locators it used.

| source | what it covers |
| --- | --- |
| Nugent et al. (2024) | grouped folds and aggregated cluster influence curves in partially clustered trials |
| Balkus, Laith and Hejazi (2026) | splitting correlated units can still remove an empirical-process term under their conditions |
| Karim (2026) | point-treatment survey TMLE |
| the JSS `ltmle` article | longitudinal software |
| Zeileis, Köll and Graham (2020) | clustered sandwich covariances for regression models |

None supplies a split law or a variance for the clustered C-TMLE search.

### F5. Other refused C-TMLE and DR-TMLE compositions

[X50](#x50-further-dr-tmle-compositions) holds the DR-TMLE regimes, discrete-arm MSMs, the natural
course with missing outcomes, `evaluation=` on the composite, the omitted-variable bound, and
estimated weights with a guard. [X51](#x51-c-tmle-point-estimates-for-further-targets) holds the
C-TMLE point estimates for the natural course, regimes, discrete-arm MSMs, a selector missing
treatment, clusters, and the omitted-variable bound.
[X62](#x62-other-dr-tmle-and-c-tmle-compositions) holds the other compositions that a natural
extension carries. This item keeps the compositions below. The refusal of the `AdaptiveIPTW`
controlled direct effect names this item too.

| kept claim | kind | missing argument |
| --- | --- | --- |
| C-TMLE ATT and ATC | regularity | the clever covariate and the treated covariate law read $g$, so the target is not a function of $Q$ alone. van der Laan and Gruber (2009), WP 246, Theorem 2, needs that form |
| C-TMLE incremental, modified treatment policies and the risk-ratio tilt | regularity | each candidate $g$ of the collaborative search defines a different parameter, so collaborative consistency fails. The risk-ratio tilt is the `lmtp` `ipsi` rule, a known two-point randomizer on the natural value, so it joins the modified treatment policies |
| C-TMLE controlled direct effect | regularity | a collaborative path over two mechanisms. Schnitzer, Sango, Ferreira Guerra and van der Laan (2020), *Biometrics* 76(1):145-157, may give a published point method. The review read its abstract only, and its first-hand read is pending |
| C-TMLE on a continuous dose | regularity | a collaborative candidate sequence of conditional density estimators. No read source derives one |
| C-TMLE with a treatment at several nodes or a covariate measured after baseline | regularity | a sequential collaborative score. No read source derives one. A binary baseline treatment with baseline covariates under right censoring ships as `SurvivalCTMLE` (X91 part (b)) |
| DR-TMLE ATT, ATC, modified treatment policies, the risk-ratio tilt and incremental | asymptotic | Benkeser, Carone, van der Laan and Gilbert (2017), PMC5793673, Section 4, name other parameters as future work. Díaz et al., arXiv:2006.01366v4, Theorem 2, assumes that the regime does not depend on $P$ |
| DR-TMLE controlled direct effect and longitudinal functionals | asymptotic | Benkeser et al. (2017), Section 1, name interventions at several time points as future work |
| `SurvivalDRTMLE` with a treatment at several nodes or a covariate measured after baseline, and with a modified treatment policy or an odds tilt | asymptotic | Díaz (2019) has baseline covariates and one decision, and names time-dependent confounding of censoring as future work. A policy changes the clever covariates of the drift correction, and no read source derives them. `longitudinal/drift.py` refuses both and names this item |
| DR-TMLE on a continuous dose, with its evaluation companion and its foldwise construction | asymptotic | reduced regressions that condition on a conditional density in place of an arm probability. No read source derives them |
| AdaptiveIPTW controlled direct effect | asymptotic | the controlled direct effect fixes an intermediate variable. van der Laan (2012), WP302, Theorem 1, gives the targeting for one treatment mechanism. No read source derives the reduced regression for the treatment and the intermediate mechanism together |
| DR-TMLE combined with C-TMLE | asymptotic | a reduced regression conditions on the collaborative $\hat g$. The reduced-dimension correction needs $\hat g \to g_0$, which C-TMLE does not give |
| a partial `guard` on the randomized missing-outcome DR-TMLE | asymptotic | the shipped algorithm targets the treatment, observation and outcome correction blocks jointly. No read source gives a result for a subset of the three blocks |
| DR-TMLE with `targeting_scheme="fold"` or `cv_evaluation=True` | asymptotic | each fold's reduced regressions and alternation, and a corrected curve under fold-wise evaluation. No read source gives a fold-evaluated DR-TMLE, as F27 records for the learned-rule value |
| a derivation of the DR-TMLE projection of a `ConditionalContrast` on the log-ratio scale | asymptotic | a log-ratio coefficient weights the arm regressions by $\mathrm{expit}(\varphi^\top\beta)$, which moves with the coefficients. Benkeser et al. (2017), Theorem 1, holds for a known weight, so the reduced regressions would regress on a target the fit changes, and no read source covers that |
| a derivation of the bivariate reduction for the DR-TMLE projection | asymptotic | the bivariate reduction conditions on $(\bar Q, g)$. No read source says what it must condition on when each basis term weights the target |
| an interval for the DR-TMLE projection with an estimated treatment mechanism | asymptotic | for each basis term the remainder keeps the conditioning term of the reduced regressions, which is linear in $g_n - g_0$ ([the conditioning terms are linear in one error](technical-reference/dr-tmle/theorem.md#the-conditioning-terms-are-linear-in-one-error)). It vanishes only under conditions that no fit can check, so the fit reports points under `reduced_regression_plugin` |
| a derivation of the C-TMLE projection by a selector path or the shared design | regularity | a selector path chooses its treatment model by the loss of the arm means, and the shared design's vector mechanism has no derivation for a weighted target. X51 excludes a path that needs its own derivation |

Ordinary-TMLE implementations do not establish the C-TMLE or DR-TMLE corrections for these
compositions. Each pre-fit refusal names this item and an alternative that ships, in most cases a
plain `TMLE`.

### F27. Learned-policy value outside the published conditions

The [learned-rule contract](technical-reference/point-treatment-tmle.md#learned-rules) refuses each
request below before any learner, except the exceptional-law row. The
[boundary study](technical-reference/method-evidence/learned-rule-cvtmle-boundary.md) measures the
exceptional-law row and the `weak_blip` row without the covariance between the folds, and the [study of
that covariance](technical-reference/method-evidence/learned-rule-fold-covariance.md) measures them
with it. F27 owns every red cell of the boundary study. The
[learned-regimen study](technical-reference/method-evidence/learned-regimen-fold-covariance.md)
measures coverage with the correction at small effects. A limiting argument when the rules
do not settle remains open.
[X11](#x11-learned-policy-follow-ups) parts (c), (c2), (i2) and (j2), and [X82](#x82-refutation-and-sensitivity-checks-for-every-estimator) part F, hold the
compositions that moved.

| kept claim | kind | missing argument |
| --- | --- | --- |
| an interval at an exceptional law, where the limiting-rule condition C3 of that contract fails | adaptive-optimum inference | a CV-TMLE interval for the fold-average target without a limiting rule. van der Laan and Luedtke (2015), Theorem 6, and Hubbard et al. (2016), Theorem 1, both need a limit curve. The interval adds [the covariance between the folds](technical-reference/point-treatment-tmle.md#learned-rules), whose identity needs no limiting rule, but the limit law of the estimate and of the added variance there is not known. With it the value covers 0.938 at n = 2,000 where no unit has an effect ([`learned-rule-fold-covariance`](technical-reference/method-evidence/learned-rule-fold-covariance.md)). Luedtke and van der Laan (2016), *Annals of Statistics*, Section 4.2, name inverse weighting by the standard deviation and a central limit theorem for triangular arrays. Section 5 applies them to the optimal value, and [X11](#x11-learned-policy-follow-ups) part (f2b) holds that online estimator. Fava (2026), arXiv:2610.02944v1, covers a known-propensity IPW score only. The [optimal-value study](technical-reference/method-evidence/learned-rule-optimal-value.md) reports the interval without that covariance at a law whose blip is zero on 60% of the population: against the fold-average target it covers 0.919 at an SE ratio of 0.893, with fold rules that disagree on 0 to 0.735 of rows, and no claim is made. Without it the EP rule reads coverage 0.901 and SE ratio 0.833 at n = 2,000 at the law with no effect anywhere ([`learned-rule-ep`](technical-reference/method-evidence/learned-rule-ep.md)). With it, coverage is 0.947 at the first law (2,000 draws, reported without a gate) and 0.946 for the EP rule at the second |
| the full-refit bootstrap | asymptotic | each resample relearns the rules, so each draw has a different target. No read source gives the bootstrap law of a data-adaptive target |
| a continuous treatment | regularity | a deterministic dose rule gives the value of fixed doses, which is not pathwise differentiable |
| a fold-evaluated `DRTMLE` learned rule | asymptotic | no read source gives a fold-evaluated DR-TMLE. `DRTMLE` refuses `cv_evaluation=True` for that reason |
| `CTMLE` with `learned_rule=` | adaptive-optimum inference | the selector and outcome-adaptive paths have no interval for any target, as F18 and F19 record |
| missing outcomes or a missing treatment with `learned_rule=` | asymptotic | van der Laan and Luedtke (2015) treat complete outcomes, and no read source gives a cross-fitted learned-rule fit with missing outcomes or a missing treatment. The missingness tilt is unreachable for the same reason. The missing-treatment refusal (`composite.py`) cites this row |
| an E-value for a learned-rule contrast, `ate_learned_rule` included | regularity | no E-value of a regime contrast ships (`evalue.py`, the arm-contrast check). A regime contrast is not a contrast of two exposure levels, so the bound needs its own mapping |
| a doubly robust $\nu^2_{\sup}$ with an estimated mechanism, on a fit of the value of the optimal rule | adaptive-optimum inference | at a tie of the arms at which the setting's second moment is largest (every row of a balanced randomized design) the estimated vertex rule has no limit, as at an exceptional law. Near ties, Lemma 1 of van der Laan and Luedtke (2015) transfers to the blip of $1/g$, but the margin condition on $g$ it needs is an assumption the fit cannot check. With a known mechanism the vertex is known and the estimate is exact. |

The `weak_blip` row has no missing result. That law is within C3, and Theorem 6 of van der Laan and
Luedtke (2015) covers it. A red cell there is a finite-sample limit at n = 2,000, and F27 holds it
as the owner of the reporting study. The `weak_margin_diagnostic` cells of the
[learned-rule strata study](technical-reference/method-evidence/learned-rule-strata.md) are a
second measurement of that row, at n = 1,000 with baseline strata: at the blip $0.1 - 0.3 W_1$
the fold rules disagree on 44% of the boundary stratum's rows, the stratified fit covers 0.915 to
0.939 in every stratum and marginally, and the unstratified fit on the same draws covers 0.922.
The cells carry no verdict, so F27 gains no red cell from them.

### F28. Finite-sample limits of clustered intervals

Clustered `TMLE`, `DRTMLE` and `LTMLE` fits use the [effective cluster
counts](technical-reference/inference.md#clusters) to set the interval reference and support
label. Below 3 effective clusters in the fit or a reported baseline stratum, the fit takes
`"no_cluster_variance_plugin"` and withholds the interval. From 3 up to the interval floor,
`"few_cluster_plugin"` shows the Student $t$ interval with the experimental label.

A measured family's floor is the smallest count from which every count of
[`few-cluster-floor-tmle`](technical-reference/method-evidence/few-cluster-floor-tmle.md),
[`few-cluster-floor-stacked`](technical-reference/method-evidence/few-cluster-floor-stacked.md) or
[`few-cluster-floor-cross-fitted-ltmle`](technical-reference/method-evidence/few-cluster-floor-cross-fitted-ltmle.md)
passes, and for the point families also of
[`few-cluster-point-estimands`](technical-reference/method-evidence/few-cluster-point-estimands.md).
Those cells read one contrast, so the floor holds for it alone. Every other point estimate takes
its kind's floor from `few-cluster-point-estimands`, every other `LTMLE` estimate takes the floor of
its panel design and kind from
[`few-cluster-longitudinal-designs`](technical-reference/method-evidence/few-cluster-longitudinal-designs.md)
or, for a working-model coefficient,
[`few-cluster-longitudinal-msm`](technical-reference/method-evidence/few-cluster-longitudinal-msm.md),
and every estimate for which no study sets a floor reads 40 under `"unmeasured_estimand_plugin"`.
**Rerun pending** for the lowest counts of `few-cluster-longitudinal-msm`.

| kept claim | kind | missing argument |
| --- | --- | --- |
| an interval below 4 clusters | arbitrary dependence | a supported construction for a fixed number of dependent units. Below 4 clusters the reference has fewer than 2 degrees of freedom, and at 2 clusters or fewer no independent-cluster argument applies |
| an interval for an estimate of a `StructuralNestedMean` fit, or for a projection or working-model coefficient, that fewer than 3 rows or clusters decide | arbitrary dependence | the same construction as for a fit below 4 clusters. `few_deciding_units_plugin` withholds that estimate's interval alone ([structural model](technical-reference/structural-dynamic-effects.md#deciding-rows-and-clusters), [coefficients](technical-reference/inference.md#leverage-of-a-projection-coefficient)) |
| coverage of the average over a population of clusters when a kind of cluster is too rare to be drawn often enough | asymptotic | the limit theorem holds for a fixed population as the clusters grow, and not at a fixed count uniformly over the share of a kind. No sample can supply it: one without the kind looks regular. Every clustered interval states the condition, with the size of a kind its cluster count can miss where the count is known ([a population of clusters](technical-reference/inference.md#a-population-of-clusters)). A design that samples clusters by kind, with weights, would change the question. Measured by [`clustered-site-composition`](technical-reference/method-evidence/clustered-site-composition.md) and held under [`X238-rare-clusters`](#red-cell-owners) |

The studies record these limits below the shipped floors. Each count below a floor has a red
cell the `X54-cluster-floor` or `X54-estimand-floor` owner holds. The `few-cluster-point-estimands`
readings below are those of its first run (commit `fda49c30`), which set these floors except four
`DRTMLE` entries that the rerun raised. The in-sample, stacked, fold-evaluated and
`DRTMLE` readings of the other studies are those of their reruns with the variance of [clustered arm estimates](technical-reference/inference.md#clustered-arm-estimates).

| fit and estimate | measured limit | source |
| --- | --- | --- |
| in-sample `TMLE`, ATE | 4 clusters fail the coverage floor with either mechanism (`few-cluster-floor-tmle`); on `unequal_share` the ATE covers 0.886 to 0.904 at 6 to 8 clusters; floor 9 | `few-cluster-floor-tmle`, `few-cluster-point-estimands` |
| stacked cross-fitted `TMLE`, ATE | at the default bounds, 4 and 5 clusters fail: the five-covariate estimated fit loses 546 of 4,000 draws to a singular or separated GLM at 4 and covers 0.728 of all draws (`few-cluster-floor-stacked`); on `unequal_share` it covers 0.897 to 0.912 at 6, where two of its four fits fail, and its IID control on `unequal_arms` is red at 7 and 8; floor 9. It holds for a declared mechanism and for an estimated one at `g_bounds="auto"` or at fixed bounds at least as wide as `(0.01, 0.99)`; a narrower fixed bound keeps 10 | `few-cluster-floor-stacked`, `few-cluster-point-estimands` |
| fold-evaluated `TMLE`, ATE | 4 and 5 clusters fail the coverage floor, and the IID controls stay red to 6; floor 8 | `few-cluster-floor-tmle` |
| cross-fitted `DRTMLE` with a declared mechanism, ATE | 4 clusters fail the coverage floor, and the IID controls stay red to 7 (`few-cluster-floor-tmle`); at 8 clusters of `equal10_share` the positive's SE-ratio upper end is 4.93 on heavy-tailed standard errors; floor 9 | `few-cluster-floor-tmle`, `few-cluster-point-estimands` |
| in-sample `LTMLE`, always against never | 4 and 5 clusters fail the coverage floor; floor 6 | `few-cluster-floor-tmle` |
| in-sample and stacked `TMLE`, arm means | positives red below 10 in the first run, on `unequal_arms` up to 9 (stacked `ey1` covered 0.905 at 8); in the latest rerun every positive passes from 6 clusters in sample and 7 stacked; and red at 10 clusters on `unequal_share` and `unequal_arms` in `few-cluster-point-estimands` (`ey0` covers 0.906 to 0.908); arm-mean floor 15 | `few-cluster-arm-means`, `few-cluster-point-estimands` |
| point `TMLE` and `DRTMLE`, every other estimate kind | each kind's floor and its reds are on the study page; at 40: in-sample and stacked learned-rule means and natural contrasts, incremental-propensity and tilt means, identity-link working-model coefficients, and the fold-evaluated attributable fraction | `few-cluster-point-estimands` |
| fold-evaluated `TMLE`, arm means | every count from 8 passes; arm-mean floor 8 | `few-cluster-arm-means` |
| cross-fitted `DRTMLE` with a declared mechanism, arm means | the IID control of `ey1` at 10 clusters of `equal10_arms` cannot be read: its positive's SE-ratio upper end is 1.83, above 1.20; arm-mean floor 15 | `few-cluster-arm-means` |
| in-sample `LTMLE`, arm means | `ey_regimen[never]` on `unequal_arms` covers 0.908 at 11 clusters in the first run and 0.921 in the latest rerun, which reads 6; arm-mean floor 12, kept | `few-cluster-arm-means` |
| cross-fitted `LTMLE`, always against never | every count from 5 passes; at 4 clusters the `unequal40` cell withholds 377 of 4,000 draws and its all-draw coverage is 0.879; floor 5 | `few-cluster-floor-cross-fitted-ltmle` |
| cross-fitted `LTMLE`, regimen means | on `unequal40` two positives at 4 clusters are red; every count from 5 passes; arm-mean floor 5 | `few-cluster-arm-means-cross-fitted-ltmle` |
| `LTMLE`, every other estimate and panel design | each design and kind's floor is on the study page. Most entries read 40 until a study verifies a lower one for this version. On the designs with three nodes of three levels most were also measured at 40, because few rows follow a plan at every node | `few-cluster-longitudinal-designs` |
| `LTMLE`, working-model coefficients | each design and link's floor is on the study page. 60 of the 180 read 40, on the designs with three nodes of three levels and four other competing-risks designs. On the curve designs most floors come from fits that `LTMLE` refuses because one plan's followers share one outcome value | `few-cluster-longitudinal-msm` |

`TMLE` refuses `cluster_variance="jackknife"` in sample, where the floor study found it not
non-inferior to the shipped interval, and on a stacked fit below 10 positive-mass clusters
(`STACKED_JACKKNIFE_CLUSTERS`), where no cell measured it. Both refusals have code
`inference_gap` and name F28.

An in-sample fit on the $t$ tier with a data-adaptive nuisance learner keeps the experimental
label by theory: each learner predicts from its fit to the full sample, so no Donsker argument
covers it. [`few-cluster-adaptive-learners`](technical-reference/method-evidence/few-cluster-adaptive-learners.md)
reports its in-sample cells with the default learner library at coverage 0.906 to 0.919 and a
variance ratio of 0.72 to 0.88 from 10 to 40 clusters, while stacked `TMLE` at 10 to 40 clusters
and cross-fitted `LTMLE` at 20 clusters, with the default library, pass.

[X54](#x54-small-sample-evidence-for-clustered-intervals-and-boundary-nodes) part (h)
holds the remaining small-sample work. The cluster-as-unit theory is the same at 4 clusters as
at 10, so that work needs evidence and not a theorem. F28 stays the owner id of the clustered red
cells.

### F29. The `ctmleGlmnet` type-2 path

R `ctmle` 0.1.2 accepts `ctmletype = 2` in `ctmleGlmnet`. No published source defines it. Its
documentation reads "See more details in !!!" (`R/ctmle_glmnet.R`, lines 11 and 12), and Ju, Wyss
et al. (2019) describe only C-TMLE1 and C-TMLE0. The code is not consistent with itself.

| place | what it does |
| --- | --- |
| construction (`R/functions_glmnet.R`, lines 151 to 155) | the finite difference reads the previous remaining penalty, or the current penalty plus an absolute 0.005 |
| evaluation (`R/functions_glmnet.R`, lines 36 to 40) | the finite difference reads the previous grid penalty |
| `ctmleGeneral` type 2 (`R/functions_general.R`, lines 34 to 36) | errors, because `eps_try` is undefined |

F29 reopens when a published algorithm defines the type-2 sequence and its fluctuation.

### F30. Inference after quantile ratio trimming

`LTMLE(ratio_trim=q)` trims the per-node density ratios at the type-7 quantile `q` of all of
them, as `lmtp` does with `lmtp_control(.trim=)`. The trim binds on a fixed share of the
ratios at every sample size. The trimmed fit therefore converges to a value that differs from
the parameter by a term of the size of the outcome-regression error, and the remainder is not
second order. No source read here gives an interval result for a trimmed fit.

| request | missing published result |
| --- | --- |
| an interval for a fit with a fixed trim quantile | the limit law of the trimmed estimator and the bias term it carries, with a coverage result |
| an interval for a trim that relaxes with `n` | a trim level that tends to 1, with the rate at which the trimmed share vanishes and the conditions under which the bias is negligible |

### F31. Inference at a boundary node estimate

When all observed followers fail, the
[derived incidence check](technical-reference/longitudinal-tmle.md#when-every-follower-has-had-an-event)
can withhold a sum without supplying an interval for the missing survival probability.
An interval valid with censoring, clusters and unequal weights remains open. So does
calibration when a single survivor or early event keeps inference available, or a
person-varying projection hides a subgroup total.

A constant cost at the last visit also leaves a variance term unmeasured. The check now
includes each treatment level among scored followers. A variance bound for unlike
risks and earlier event-free visits with later failures remain open.

A hazard risk at a follower limit keeps no interval even where the node supplement supplies a diagnostic standard error.

A longitudinal fit reads a node regression whose fitted rows all hold 0, or all hold 1, as that
value ([a node with no event](technical-reference/longitudinal-tmle.md#a-node-with-no-event)).
The point estimate is the maximum-likelihood value, and `survtmle` reads such a node the same
way. The node's term of the influence curve is then identically zero, although the true hazard
there can be positive. So the plug-in standard error leaves that node's variance out.

An `LTMLE` fit inside the reach of the node-variance supplement adds a variance that bounds the
error the node can hide, at the exact binomial bound of its hazard, so it reports an interval. The bound
rests on fitted treatment chances and on a stratum that the sample shows
([limits](technical-reference/longitudinal-tmle.md#a-node-with-no-event)). The registered study
[`boundary-node-ltmle`](technical-reference/method-evidence/boundary-node-ltmle.md) measures that
interval at a fixed law (X54 part (i), [delivered](roadmap-delivered.md)), and
[`thin-node-supplement`](technical-reference/method-evidence/thin-node-supplement.md) measures it where
few units, or few heavy units, show no event. F31 keeps the claims below: the rare-event regime, and fits outside the supplement's reach.

| kept claim | kind | missing argument |
| --- | --- | --- |
| an interval in the rare-event local regime, where the node hazard $h_n$ tends to 0 | asymptotic | a limit theorem for a TMLE parameter whose node hazard shrinks with $n$. Boundary theory, such as Andrews (1997), assumes the truth on the boundary. The review read its abstract only |
| the coverage of the ordinary interval when no node is flagged but a node holds one or two events | asymptotic | the same regime seen from the other side: a node flagged with probability $f$ holds about $-\ln f$ expected events. `boundary-node-ltmle` publishes this coverage, and its declaration reads a shortfall there as this limit, not as a failure of the supplement. `thin-node-supplement` reports coverages of 0.52 to 0.99 in such samples of its thin laws |
| an interval at a boundary node for a fit outside the supplement's reach | asymptotic | a bound for a dropped node term that is not one residual times one known coefficient: SDR, IPSI, the baselines, repeated fold draws, `variance="policy_weighted"`, drift-corrected, collaborative, separable, learned-rule and fold-average fits, isotonic projections and continuous outcomes ([scope and refusals](technical-reference/scope-and-refusals.md)) |

### F32. Fold policies that read the treatment or the outcome

`stratify_folds` can draw the outer folds inside strata of the treatment or the outcome.
`learners/crossfit.py` refuses that split before any learner. The
[fold and outcome-scale rules](technical-reference/cv-tmle.md#fold-and-outcome-scale-rules) give
the audit. Zheng and van der Laan (2011), WP 273, draw the split vector uniformly over a finite
support. Polley (2010) proves the Super Learner oracle result for folds drawn independently of the
learning sample.

| kept claim | kind | missing argument |
| --- | --- | --- |
| outer folds stratified on the treatment or the outcome | asymptotic | a result that keeps the cross-fitted remainder argument when the partition is a function of $A$ or $Y$. Each read result draws the split independently of the data |

### F33. Other intervention and design compositions

Each request below is well posed, and each one refuses before any learner.
[X63](#x63-missing-data-intermediates-and-designs) and
[X64](#x64-intervention-and-policy-declarations) hold the declarations that a natural extension
carries. This item keeps the compositions that need an argument of a new kind.

| kept claim | kind | missing argument |
| --- | --- | --- |
| the composite missing-treatment indicator with a controlled direct effect | identification | a stated condition that ties $Z$ to the recording of the treatment. No source read here states one. The shared preflight in `estimators/composite.py` refuses the fit |
| an `IPSI` plan with a modified-treatment-policy node or a risk-ratio-tilt node | regularity | a density ratio at each modified-policy or risk-ratio-tilt node inside the cross-fitted `IPSI` estimator, beside the mechanism term of each odds-tilt node. No read source derives the mixed plan. `longitudinal/regimen.py` refuses it. [X57](#x57-joint-intervention-axes-and-tilt-compositions) holds the point-treatment joint axes |
| an MSM projection weight from a learned mechanism | regularity | the weight is a functional of $P$, so the curve needs the pathwise derivative through the learned mechanism. No read source gives that term for the shipped projection. `msm.py` refuses it. X64 part (d) holds finite-dimensional weights and designs |
| collaborative or cross-validated selection of the cumulative bound for `LTMLE` and `SDR` (Ju, Schwab and van der Laan 2019) | adaptive-optimum inference | inference after a data-adaptive bound selector, and a longitudinal implementation of one. `utils/bounds.py` refuses a named selector. The rate rule `g_bounds="auto"` ships as the default, and an estimate whose bound leaves too much out (`bound_ratio` below 0.95 and `omission_reach` of at least 0.65) or admits weights a few rows dominate takes the withheld status `"truncated_cumulative_plugin"`, which this row reopens |

### F34. E-values beyond the total-population arm contrast

The shipped E-value converts a risk ratio of two exposure levels in the total population. Ding and
VanderWeele (2016), *Sensitivity analysis without assumptions*, give its bounding factor.
The [controlled-direct-effect E-value](technical-reference/validation-methods.md#e-value)
applies that bound to each arm. The requests below refuse before any computation.

| kept claim | kind | missing argument |
| --- | --- | --- |
| the ATT and ATC E-value on a binomial outcome | identification | a cited bound for the causal risk ratio among the treated or the controls, with its reading of the strengths. Among the treated only the control-arm counterfactual is confounded, so the total-population factor does not carry over by name. No source read here states that bound. `sensitivity/evalue.py` refuses the request |
| the E-value of a regime, policy or incremental contrast, and the derived risk ratio off the arm axis | identification | a regime contrast is not a contrast of two exposure levels, so the bound needs its own mapping, as [F27](#f27-learned-policy-value-outside-the-published-conditions) records for a learned rule. The derived ratio off the arm axis has no consumer until that mapping exists. `sensitivity/_derived.py` refuses it |

The open question for the ATT and ATC row is a bounding factor for the causal risk ratio among the
treated or the controls. The first source to read is the published eAppendix of Ding and
VanderWeele (2016). A cited factor removes that exclusion only.

### F39. Unsmoothed dose-response curve

`DoseResponseTMLE` targets the kernel-smoothed curve $\theta_h(a_0)$ at declared bandwidths, which
is pathwise differentiable. The curve at a fixed dose, $\theta(a_0)$, is not, and its interval
needs a bandwidth that shrinks with $n$. Bibaut and van der Laan, arXiv:1706.07408v2, give the
closest results, and none covers the package's setting:

- Their dose-response example holds the treatment density $g_0$ known (Example 3, Section 5.3 and
  Corollary 4, pages 3 and 24-25), so its remainder is zero. The Discussion (page 32) defers an
  estimated mechanism to a forthcoming article. No source read for this item gives a result with
  an estimated density.
- Their CV-TMLE (Theorem 3, page 20) assumes A9 and A12, of which the authors write "we
  conjecture that assumptions A9 and A12 hold in the case where the approximating family is
  obtained by kernel smoothing" (page 20).
- Under a known $g_0$, their one-step estimator (Theorem 1, page 16) has a published limit under
  their assumption A1, a power law in the bandwidth for the bias and the variance. It is not a
  TMLE, so the package does not ship it as a primary estimator.
- Díaz and van der Laan (2013), *Journal of Causal Inference* 1(2), 171-192, give a CV-TMLE of the
  risk of candidate curve estimators and no interval for the curve.

Chapter 25 of *Targeted Learning in Data Science* (van der Laan, Bibaut and Luedtke, 2018) treats
the same question and is unread. It is the first source to read.

| kept claim | kind | missing argument |
| --- | --- | --- |
| an interval for $\theta(a_0)$ with an estimated treatment density | adaptive-optimum inference; asymptotic | a limit law for a CV-TMLE at a data-adaptive, undersmoothing bandwidth when the density is estimated |
| a band over every dose in an interval | adaptive-optimum inference | a limit theorem for a growing number of doses; Kennedy, Ma, McHugh and Small (2017), Appendix 8, leave weak convergence to future work |

### F40. Adaptive TMLE: the oracle-approximation condition and the underived scope

`AdaptiveTMLEMethod` estimates the trial effect of a randomized trial pooled with external data.
It selects a working model for the conditional effect and one for the bias of the external rows,
and its interval covers the projection of the trial effect onto those models. The interval covers
the trial effect itself only under the oracle-approximation condition of arXiv:2405.07186v2,
Theorem 1 (Theorem 2 for the CV form), which makes the gap between the projection and the trial
effect $o_P(n^{-1/2})$. The source states that condition and gives no test of it, so the fit
reports the `working_model_projection` status. A testable form of the condition would reopen it.

| kept claim | kind | missing argument |
| --- | --- | --- |
| an interval for the trial effect, from a testable oracle-approximation condition | adaptive-optimum inference | a rate for the approximation error of the selected working model that the data can check, and a limit law under it. Theorem 1 assumes the rate and does not test it |
| adaptive TMLE for a treatment with more than two levels, a continuous dose or a vector treatment | regularity | the decomposition of Lemma 2 and the working models of Sections 2 to 4 are stated for a binary treatment |
| a ratio scale for the trial effect | regularity | the source gives no working model and no projection parameter for a ratio |
| adaptive TMLE with sampling weights, clusters, strata, a held intermediate or a missing treatment | regularity | a weighted or clustered form of the working-model selection and of the projection the interval covers, a projection per stratum, and a held-intermediate or missing-treatment form of the decomposition. `TrialWithExternalData` refuses each role when it is declared |
| adaptive TMLE that uses the trial's known randomization probability | efficiency | an estimator of the working-model parameter that attains the smaller influence function of the model that knows $P(A = 1 \mid W, S = 1)$. When the external rows' bias is nonzero, $D_w$ is in general not orthogonal to that model's scores, and no projection or estimator is derived here. `TrialWithExternalData(treatment_probabilities=...)` refuses |

### F41. Intervals for a constant arm cell or an estimate on its bound

Nine one-visit entries now require 40 clusters for the supported label.
The [point study](technical-reference/method-evidence/few-cluster-point-estimands.md#floors-awaiting-verification)
measured the earlier rule. Only a complete new run can lower these defaults.

| Family | Kind | Previous | Default | Reason |
| --- | --- | ---: | ---: | --- |
| `tmle_fold_evaluated` | `learned_rule_contrast_static` | 30 | 40 | floor not verified for this version |
| `tmle_fold_evaluated` | `learned_rule_mean` | 39 | 40 | floor not verified for this version |
| `tmle_fold_evaluated` | `regime_contrast` | 8 | 40 | floor not verified for this version |
| `tmle_fold_evaluated` | `regime_mean` | 20 | 40 | floor not verified for this version |
| `tmle_in_sample` | `regime_contrast` | 15 | 40 | floor not verified for this version |
| `tmle_in_sample` | `regime_mean` | 30 | 40 | floor not verified for this version |
| `tmle_stacked` | `learned_rule_contrast_static` | 39 | 40 | floor not verified for this version |
| `tmle_stacked` | `regime_contrast` | 9 | 40 | floor not verified for this version |
| `tmle_stacked` | `regime_mean` | 30 | 40 | floor not verified for this version |

A rule mean checks only the rows whose residuals it weights within an arm. A constant
history or covariate group can still escape detection when the arm varies overall.

The [hazard limit rule](technical-reference/longitudinal-tmle.md#a-hazard-cell-with-no-event) also withholds an interval when a declared bound excludes the limit. Two ordinary risks can still have no joint solution when they share their only events. The fit reports nonconvergence and retains its experimental label.

A TMLE mean of any outcome whose treatment arm holds a single observed outcome value in its
stratum has an influence curve whose term for that arm is close to zero, although the outcome
variance there can be positive. A mean under a regime, a learned rule, an IPSI tilt or a policy of
a discrete treatment that puts weight on that arm has the same defect in proportion to its weight. The plug-in standard error leaves that variance out, so no Wald
interval scale restores the missing variance.

On the registered binary boundary law the plug-in interval covered the
truth in none of 191 such samples
([small-sample-wald](technical-reference/method-evidence/small-sample-wald-intervals.md)). An
estimate on its bound has no logit interval at all. Both statuses withhold the interval, the
p-value and the band, and a contrast or ratio that reads such a mean, `rr`, `or` and `paf`
included, inherits the status. A whole-arm loss applies under both MOVER and the skew-widened t.
A loss confined to one treatment level in a varying node allows [a direct difference](technical-reference/inference.md#a-difference-with-a-constant-treatment-level)
when its full additional variance is included.
A [binary rule mean](technical-reference/inference.md#a-binary-rule-mean-with-a-constant-final-level)
can also recover an interval at one final level with up to two decisions. The gap remains
for a whole arm, a boundary estimate and an unsolved equation.

The check reads the arm means, these regime-type means and the
working-model and projection coefficients of a point-treatment TMLE-family fit; a coefficient reads
every arm, and a coefficient of a model saturated over its arm-by-modifier cells also reads each
cell it is a function of. A coefficient of a model with more cells than terms is
read by the rule for [rows of one outcome
value](technical-reference/inference.md#rows-of-one-outcome-value): it is withheld when such rows would hold more
than a tenth of its variance. No check reads a whole-sample arm mean over a constant stratum, whose standard
error leaves out the variance of that stratum.

| kept claim | kind | missing argument |
| --- | --- | --- |
| an interval for a mean whose arm cell holds one observed outcome value, and for its contrasts | asymptotic | an interval that does not rest on the influence curve of the constant arm, such as a score or exact construction for that arm combined with the TMLE of the others, with a limit law at a fixed law and a registered study. No source read gives one for a TMLE |
| an interval for a whole-sample mean when one stratum holds one outcome value in an arm | asymptotic | a bound on the share of the variance such a cell leaves out before the plug-in interval loses its level, with a registered study |
| an interval for an estimate whose targeting step has no finite solution (`separated_score_plugin`) | asymptotic | the variance of the rows that a combination of arms, strata or design columns separates, which the influence curve leaves out as it does for a constant arm cell |
| an interval for an estimate on or outside its range | asymptotic | the same construction, or an interval on a scale defined at the bound, with its coverage |

### F42. EP learner theory

Van der Laan, Carone and Luedtke, [arXiv:2402.01972v2](https://arxiv.org/html/2402.01972v2), a
preprint read first-hand, define the EP learner (EPL below). `ConditionalContrast` fits the EP
curve of the CATE and of the log conditional risk ratio, and the EP curve is the rule learner of
the learned-rule value ([conditional effects](technical-reference/conditional-effects.md),
[the EP rule learner](technical-reference/point-treatment-tmle.md#learned-rules)). This item keeps
the claims that need a theorem EPL does not give.

| kept claim | kind | missing argument |
| --- | --- | --- |
| an interval for the EP curve | asymptotic | EPL Section 5 proves rates and the efficiency of the risk, not a limit law for the curve. A pointwise or uniform interval for a sieve-debiased curve needs a limit theorem at a growing $k(n)$ |
| the CV-chosen sieve size | adaptive-optimum inference | EPL Theorems 4 and 5 hold for a deterministic $k(n)$. Section 5.1 states the oracle property of Algorithm 4 without proof ("it can be shown") |
| a declared final learner on the curve | asymptotic | the theorems need empirical risk minimization over a declared convex class (Section 7.1). A greedy learner is outside them, and the package cannot check the class |
| the optimal-rule value from an EP rule with a declared final learner | adaptive-optimum inference | the fold rules must converge to a fixed rule (C3), and no limit is claimed for a final learner's rules. [F27](#f27-learned-policy-value-outside-the-published-conditions) keeps the exceptional law |

Acceptance: a published theorem for the claim, read first-hand; then the exact checks and a
registered study of the configuration it covers. A comparator never moves a claim out of this item.


### F43. Mediation with a non-binary intermediate confounder

The interventional effects of Díaz, Hejazi, Rudolph and van der Laan (2021), arXiv:1912.09936v2,
are targeted for a binary intermediate confounder `Z` through the logistic tilt of `q(1 | A, W)`
and the counterfactual regression of `b(a', 1, M, W) - b(a', 0, M, W)` (Section 4.2). The paper
says a continuous `Z` "may also be incorporated" with continuous fluctuation models, which it does
not develop, and that a multivariate `Z` "would require a multivariate fluctuation model and is the
subject of future research" (p. 11-12). `MediatedTreatment` refuses a `Z` with more than two values
before any learner.

Acceptance: a published algorithm for a categorical or continuous `Z`, read first-hand; then the
exact-law checks of `tests/discrete_law_mediation.py` on a law with that `Z`, and a registered
study of the configuration it covers.

### F44. Inverse-propensity arm intervals below the support floor

A point-treatment `TMLE` interval multiplies its influence-curve variance by the leverage factor
derived from its fluctuation and reads a Student $t$ with $c - 1$ degrees of freedom, where $c$ is
the arm-variance count of the arm it reads ([Arm leverage correction](technical-reference/inference.md#arm-leverage-correction)).
An estimate whose count is below `ARM_SUPPORT_FLOOR` (20), or below
`ARM_SUPPORT_FLOOR_IN_SAMPLE` (160) for a fit without cross-fitting, takes the
`sparse_arm_plugin` status: its corrected interval is shown and experimental. A projection or
working-model coefficient has [its own correction and
count](technical-reference/inference.md#leverage-of-a-projection-coefficient) and takes the same
status when fewer than `ATT_ARM_FLOOR` (24) rows decide it on a cross-fitted fit, or a count that
rounds below 40 on an in-sample one. Where such an estimate has events but few of them, its interval can still
run short, because the outcome is skewed. In simulations it covered 0.80 to 0.95 with 12 deciding rows and 0.85 to 0.92 with 24
high doses and a cost. [Rows of one outcome value](technical-reference/inference.md#rows-of-one-outcome-value) lists the
inputs that the check for rows without an event misses.

The development selection of X151-F5 chose the allowance $b = 0$ and both floors, and a second
development selection chose the clustered term $\kappa = (z^2 + 1)/2$ for fits whose treatment varies
within clusters. A third development selection chose `ATT_ARM_FLOOR` = 24 for a
cross-fitted ATT or ATC. The 0.2.12 selection of X151-F5 replaced the first-order factor
$1 + (2 + b)/c$ with the derived one, kept $b = 0$ and the three floors, and dropped the clustered
term ($\kappa = 0$). It ran under a rule corrected after the draws were read, with six post-hoc
departures disclosed in the plans repository (`rows/X151/fixes/F5/v0212/diagnosis-5c.md`); the
registered rule's own fallback picked the same constants.

The registered `sparse-arm-support` study pins every constant
(`tests/canonical/sparse_arm_support/`). Its first record and the development runs left four gaps
that X151 owns: the ATT (and so the ATC) just above the floor in the steep-tail and mixture
families (X151-F15), the steepest propensity tails (X151-F16), the cells at the floor itself
(X151-F17), and supported ATE and treated-mean intervals at n = 8,000 on a law with 120 sparse
strata, which covered 0.913 to 0.919 (X151-F18). The [calibrated variance
propensity](technical-reference/inference.md#calibrated-variance-propensity) of release 0.2.12
targets X151-F18, and revision F18 of the study gates that law.

Revision F18 failed. The current revision states both label rules, and no longer applies the bar on
the labelled share to the law with the treatment assigned by cluster. Under those rules every gate passes
([Arm leverage correction](technical-reference/inference.md#arm-leverage-correction) gives the
readings). On the 120-stratum law, its supported intervals cover 0.950 to 0.971. Few ATT fits
of the mixture family (X151-F15) and few treated-arm fits of the cells at the floor (X151-F17) are
supported, so those two gaps stay open.

The factor is derived from the leverages of each arm's weighted fluctuation. In the development
pilot of X151-F5 the first-order form lifted the pooled cross-fitted coverage above
a count of 20 to 0.946-0.953, and the band of counts from 15 to 20 still read 0.89-0.935 in some
laws. In-sample fits overfit the sparse arm, which the leverage does not capture, and the
correction recovered about a third of their gap. This item has five parts.

- (a) A refit bootstrap on sparse arms. In the pilot the bootstrap interval covered 0.90 to 0.94
  there, short of the 0.95 bar. A bootstrap that refits the nuisances, or a grouped out-of-fold
  calibration of the variance, may close the gap; a registered study would measure it below the
  floor.
- (b) An inflation indexed by the Kish count of the clever covariate, with its own allowance,
  measured against the arm-variance count.
- (c) The in-sample regime. An in-sample fit reuses its propensity on the rows it divides by, and
  its selected floor is eight times the cross-fitted one. A theory of the in-sample remainder at small
  counts, or a registered study, would replace the provisional floor.
- (d) Clustered fits whose treatment is assigned by cluster (X151-F4). The clustered ATT stays
  experimental on every estimand. Over all its fits
  [`clustered-arm-reference`](technical-reference/method-evidence/clustered-arm-reference.md) covers
  0.946 to 0.968 for the ATT, and three gaps stay open.
  - At cluster counts of 3 or more the ATT covers 0.929 on one law and 0.935 on another, without a
    label.
  - Where one cluster holds nearly the whole reference arm the ATT covers 0.911 at 24 clusters and
    0.924 at 80 unequal ones, with a label (`X313-one-cluster-arm`).
  - At counts of 8 or more the arm means cover 0.936 to 0.940 on two laws, without a label. The rule
    that this one replaced covers 0.942 to 0.949 there.

  A rule that closes the first two, on a registered study, would decide whether the ATT leaves the
  experimental label.
- (e) The estimands without a derived count. A deterministic regime's mean is corrected on the
  rows that follow it, and a contrast of regimes no row follows both of takes the contrast
  factor. A learned rule, a stochastic regime or policy, an incremental effect, a marginal
  structural model, an effect modifier, a missing treatment and an intermediate level, a
  contrast of regimes that share rows, and `LTMLE`, SDR and longitudinal `IPSI` fits are
  labelled `sparse_arm_plugin` below the floor, without a correction; a Riesz representer, whose
  count cannot be read, is always labelled. A continuous treatment and
  `ContinuousLongitudinalTMLE` are exempt, because neither has one count of an arm's rows.
  `AdaptiveTMLE` is outside the correction: its estimates are already experimental
  (`working_model_projection`), and its working-model projection is not the per-arm fluctuation
  the correction is derived for.

  On a cross-fitted fit the value of a deterministic rule counts all its followers as one weight.
  An arm mean at an intermediate level still counts the smaller of both arms, which labels more fits
  than its own arm would. The arm and known-regime counts of a fold-evaluated report omit the fold
  masses that a learned rule's count reads, and the floor of 20 is not calibrated for clusters. What
  stays open is a derived count of the
  weight each other labelled curve reads, a count that also reads the residual variances, and a
  measurement of coverage at small counts.
- (f) `DRTMLE`. It cannot take the calibrated variance of `TMLE`, because its mechanism correction
  already repairs the propensity's level
  ([why](technical-reference/inference.md#why-dr-tmle-does-not-calibrate)). On the 120-stratum law
  its interval covers 0.935 for the treated mean in 800 reported fits of `sparse-arm-support`, and
  its median standard error is 0.84 of the spread, almost always without a label.
  What stays open is a variance, or a count for the label, that is right for the corrected curve.

Acceptance: a registered study that measures coverage below the floor for the construction of
part (a) or (b); for part (d), a registered study whose clustered ATT and arm means cover at low and at high counts; and, for part (e), a derived
count and a registered study for each estimand it extends to; and, for part (f), a registered
study of `DRTMLE` on a sparse-stratum law, with a wrong propensity model among its cells.

### F45. A softer hold at the arm count floor

This item covers fits of independent rows. Where `1 - 2A + B < 1/2`, which needs one row with more than half of an arm's variance
share, the library labels the estimate, holds that arm's factor at 3 and the degrees of freedom at
5. The factor is continuous there and the degrees of freedom are not. The interval is shown and is
wide.

The factor held at 3 also widens an interval that takes no calibrated variance. The
`kappa_cubic__ey0__corrected` cell of `ctmle-oat-per-arm-parametric` reads an SE ratio of 1.071
with coverage 0.961, and `X313-held-factor` owns it.

Clustered fits left this item. Their factor and degrees of freedom are read on the clusters, are
continuous at the count floor and do not hold
([clustered arm estimates](technical-reference/inference.md#clustered-arm-estimates)).

Acceptance: a derived rule for the degrees of freedom of independent rows that is continuous at the
count floor, and a registered study on fresh draws that reads both sides of the floor and includes a
mutation that drops the count-floor label.

### F46. Inference for histories that no unit has

A known policy, a categorical modified treatment policy or an odds tilt can use a treatment history
that no unit following the plan has. The estimate then rests on the outcome model's extrapolation,
and the influence curve has no term for its error.
[Histories that no unit has](technical-reference/longitudinal-tmle.md#histories-that-no-unit-has)
gives the share, the rule and its limits.

| request | what is missing |
| --- | --- |
| an interval where the share is large | a declared bound on the outcome model's error in a history that no unit has. The data hold nothing about it. With such a bound the interval would add the largest shift to each limit |
| an interval where a history has one or a few holders | a rule for the variance and the extrapolation error at a small count. The share is zero from the first holder on, and only the at-risk warning reads the case |
| a tilt of a fitted treatment model whose error differs between covariate groups | a share that adds the groups' errors without cancellation and does not overstate the ordinary case |

Acceptance: a derivation of the interval under the declared bound, and a registered study in which it
covers where the history is empty by design, where it is empty by chance, and where the error reaches
the bound.

### F47. Cross-fitted intervals at 500 rows

The [two-fold study](technical-reference/cv-tmle.md#one-split-of-two-folds) compared fold counts at
$n = 500$. Beside the defects of a two-fold split, which the library refuses, some intervals at five
and ten folds read outside the study's calibration band:

<!-- two-fold:open:start -->
| cell | folds | estimate | SE ratio | coverage | reading |
| --- | ---: | --- | ---: | ---: | --- |
| `ltmle:cs` | 10 | `ey_regimen[always]` | 1.071 | 0.967 | **over-conservative** |
| `ltmle:cs` | 10 | `ate_regimen[always vs never]` | 1.062 | 0.965 | **over-conservative** |
| `sdr:cs` | 10 | `ey_regimen[always]` | 1.072 | 0.968 | **over-conservative** |
| `sdr:cs` | 10 | `ate_regimen[always vs never]` | 1.067 | 0.965 | **over-conservative** |
| `sdr:ad` | 10 | `ate_regimen[always vs never]` | 1.044 | 0.956 | **over-conservative** |
| `sdr:ad` | 5 | `ate_regimen[always vs never]` | 1.043 | 0.955 | **over-conservative** |
| `ipsi:cs` | 5 | `ate_regimen[double vs natural]` | 0.978 | 0.948 | **fold effect** |
| `blip:cs` | 10 | `blip_projection[A1:1.0:intercept]` | 1.002 | 0.919 | **under-covers** |
| `blip:cs` | 5 | `blip_projection[A1:1.0:intercept]` | 0.998 | 0.920 | **under-covers** |
<!-- two-fold:open:stop -->

- `blip:cs` is `BlipProjection`. The standard error of the first-visit intercept matches the spread of its
  estimate, so the shortfall lies in the shape of the error and not in its size. These rows predate a
  [change of its standard error](technical-reference/cv-tmle.md#one-split-of-two-folds), which is now about 3% larger.
- `ltmle:cs`, `sdr:cs` and `sdr:ad` are `LTMLE` and `SequentialDR`. Their intervals are safe and wide. In a
  smaller probe at $n = 2{,}000$ the ratio of the first two was 1.00 to 1.02.
- `ipsi:cs` is `LongitudinalIPSI`. One draw of 12,000 widens the interval of the SE ratio past the band.

Acceptance: a derivation of the small-sample term of each interval, and a registered study on fresh
draws in which the corrected interval covers at $n = 500$ and does not lose width at larger $n$.

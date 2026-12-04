# cleverly 0.2.10

This release makes nuisance learners the analyst's own: you bring any scikit-learn-compatible
estimator and own its validation, and support labels no longer certify learners. It adds
checks for those learners, `MediationTMLE`, two-phase and case-control designs for
the point TMLE, learned regimens at more than two nodes, and per-estimate few-cluster floors.

## Upgrade notes

- Results saved by an earlier release load with a `VersionMismatchWarning`, and the load does not
  migrate them. Fit each analysis again with this release.
- `variable_importance()` is renamed `rank_exposures()`, and `variable_importance_plan()` is
  renamed `rank_exposures_plan()`. `VariableImportanceResult`, `VariableImportanceEntry` and
  `ImportanceFacts` are renamed `ExposureRankingResult`, `ExposureRankingEntry` and
  `ExposureRankingFacts`, and the module `cleverly.variable_importance` is now
  `cleverly.exposure_ranking`. The old names are removed.
  ([#889](https://github.com/esbraun/cleverly-tmle/pull/889))
- `rank_exposures` adjusts p-values with a studentized step-down max-T by default
  (`adjustment="max_t"`). Pass `adjustment="bh"` for the Benjamini-Hochberg adjustment of earlier
  releases; it reads `experimental`. ([#875](https://github.com/esbraun/cleverly-tmle/pull/875))
- Support labels no longer read which nuisance learner a fit used, except through a theory
  condition. An in-sample fit with a learner that is not Donsker (`nuisance_class` other than
  `parametric`, `donsker` or `known`) keeps its point label, and every interval reads
  `experimental` with the remedy: cross-fit, or declare `cleverly_learner_family = "donsker"` on a
  learner that meets the condition. A fit that read `supported` only because it used the default
  library may now read `experimental`. `SupportRow.learners` is renamed `stacked_score_learners`.
  ([#933](https://github.com/esbraun/cleverly-tmle/pull/933),
  [#941](https://github.com/esbraun/cleverly-tmle/pull/941))
- Below 40 clusters, an estimate with no measured few-cluster floor reads `experimental` with the
  new status `unmeasured_estimand_plugin`. The few-cluster default-library exception is removed.
  ([#941](https://github.com/esbraun/cleverly-tmle/pull/941),
  [#949](https://github.com/esbraun/cleverly-tmle/pull/949))
- The scalar `subset` refutation verdict is withdrawn on point and longitudinal fits. The test
  still runs and prints its reading, with no verdict.
  ([#950](https://github.com/esbraun/cleverly-tmle/pull/950))
- The calibration findings of `result.diagnostics.nuisance_models()` and of the `calibration`
  check of `result.diagnostics.learners()` now share one Bonferroni family with the new
  inverse-weight calibration tests, so every calibration-slope interval is wider than before. On a
  binary-treatment fit with an outcome model the family grows from 2 to 4 tested models and the
  critical value from 2.2414 to 2.4977, so a slope interval prints as 98.8% where it printed
  97.5%; with a missingness model, from 3 to 6 and from 2.3940 to 2.6383. A slope that was a
  finding can stop being one. (X132 Part A)

## Added

### Methods

- `MediationTMLE` estimates the static interventional direct and indirect effects of Díaz, Hejazi,
  Rudolph and van der Laan (2021) with a binary mediator-outcome confounder, and the natural
  effects without one. `CausalStudy` reaches it through `MediatedTreatment` with the
  `InterventionalMediation` and `NaturalMediation` estimands. A cross-fitted two-arm fit of a
  configuration the registered `mediation-static` study measured reads `supported`.
  ([#948](https://github.com/esbraun/cleverly-tmle/pull/948))
- The point `TMLE` fits two-phase sampling designs with `PointTreatment(phase_two=, phase_one=,
  sampling_probability=, certain=)`, using the augmented two-phase TMLE of Hejazi et al. (2021),
  case-cohort designs included. `CaseControl(prevalence=, prevalence_se=)` declares a
  case-control design with the weights of van der Laan (2008).
  ([#952](https://github.com/esbraun/cleverly-tmle/pull/952))
- `LTMLE(regimens=LearnedRegimen())` estimates the value of learned rules at more than two nodes.
  The cross-fitted censored fit at three binary nodes reads `supported` (row `G66`); four or more
  nodes read `experimental`. ([#947](https://github.com/esbraun/cleverly-tmle/pull/947))
- `LTMLE(survival_model="hazard", ratio_trim=q)` fits instead of refusing. A trimmed fit reports
  a point estimate with no interval, supported on row `G65`.
  ([#892](https://github.com/esbraun/cleverly-tmle/pull/892))
- Data-tuned caps of modified treatment policies extend to dose atoms, `JointPolicy` dose
  components, `LTMLE` and `SDR` nodes with `dose_atoms`, baseline strata, missing outcomes,
  intermediates and `FittedPolicy`. `TuningEdgeWarning` and `result.diagnostics.tuning()` report
  the tuner's edge cases. ([#901](https://github.com/esbraun/cleverly-tmle/pull/901))
- A cross-fitted `AdaptiveIPTW` regime fit with missing outcomes or treatments fits, with point
  estimates only. ([#902](https://github.com/esbraun/cleverly-tmle/pull/902)) A cross-fitted
  `AdaptiveIPTW` fit with `repeats` above 1 reads `supported` where the registered
  `adaptive-iptw-repeats` study measured it.
  ([#936](https://github.com/esbraun/cleverly-tmle/pull/936))

### Learners

- `keep_learners=True` keeps every fold's fitted nuisance learner as `result.fitted_learners`, on
  the point estimators and on `LTMLE`, `SDR`, `IPSI`, `SequentialGComputation`, `SequentialIPW`,
  `ParametricGFormula`, `SurvivalCTMLE` and `SurvivalDRTMLE`, and through
  `Runtime(keep_learners=True)`. ([#943](https://github.com/esbraun/cleverly-tmle/pull/943),
  [#953](https://github.com/esbraun/cleverly-tmle/pull/953))
- `result.diagnostics.learners()` checks the learners of a point-treatment `TMLE`,
  `CTMLE` or `DRTMLE` fit: outcome calibration, the overfit gap, training-size drift and learner
  swaps, with the subsample ladder under `checks=("subsample",)`. Each check reports what it
  measured and what it cannot show; none declares a learner adequate. `refute(subset_fraction=)`
  runs the subsample ladder as a reading. The registered `learner-assessment-point` study confirms,
  on one law at n = 1,000, that the drift and the ladder compute what they claim. Neither is a test
  of a learner: the ladder rejects often on pipelines that work, so a rejection alone does not
  show that a learner fails.
  ([#950](https://github.com/esbraun/cleverly-tmle/pull/950),
  [#964](https://github.com/esbraun/cleverly-tmle/pull/964))
- `UngroupedResamplingWarning` fires when a fit passes unit or cluster codes and a part of the
  learner resamples internally (a `cv` parameter, a search, an early-stopping split, or a Super
  Learner's own folds) without receiving them.
  ([#954](https://github.com/esbraun/cleverly-tmle/pull/954))
- The `torch` extra ships the shared PyTorch training core (`ModuleSpec`, `TrainingData`,
  `TrainStep`, `TrainingRecord`) and no ready-made network learners.
  ([#927](https://github.com/esbraun/cleverly-tmle/pull/927),
  [#934](https://github.com/esbraun/cleverly-tmle/pull/934))

### Sensitivity and diagnostics

- The omitted-variable bound of a learned-rule value runs in every setting the fit admits, with
  one-sided limits licensed by the registered `learned-rule-ovb-limits` study and a benchmark
  against the optimal rule's value.
  ([#885](https://github.com/esbraun/cleverly-tmle/pull/885),
  [#894](https://github.com/esbraun/cleverly-tmle/pull/894),
  [#904](https://github.com/esbraun/cleverly-tmle/pull/904))
- `simulated_confounding` replays learned-rule fits beside comparators, with strata and at a level
  of the intermediate. `SimulatedConfoundingResult` gains `rule_replay`.
  ([#884](https://github.com/esbraun/cleverly-tmle/pull/884))
- On `AdaptiveIPTW` fits, `simulated_confounding` replays regime fits,
  `result.diagnostics.refute()` runs, and `result.diagnostics.truncation_curve()` runs on every
  fit. ([#910](https://github.com/esbraun/cleverly-tmle/pull/910),
  [#919](https://github.com/esbraun/cleverly-tmle/pull/919),
  [#939](https://github.com/esbraun/cleverly-tmle/pull/939))
- Each estimate carries its own few-cluster floor (`result.estimand_floors`), and the stacked TMLE
  floor drops to 6 clusters at the package's truncation bounds.
  ([#921](https://github.com/esbraun/cleverly-tmle/pull/921),
  [#949](https://github.com/esbraun/cleverly-tmle/pull/949))
- `generated_outcome` and `plasmode` band readings report inside, not shown inside, or outside the
  band. Earlier releases called an interval that crossed an edge outside.
  ([#950](https://github.com/esbraun/cleverly-tmle/pull/950))
- `cleverly.validation.inverse_weight_calibration()` and the new `weight_calibration` reading of
  `result.diagnostics.nuisance_models()` test whether the inverse weights of each treatment arm,
  and of the missingness and intermediate mechanisms, are calibrated within groups of the fitted
  score, on point `TMLE`, CV-TMLE, `CTMLE` (descriptive for a collaborative mechanism) and `DRTMLE`
  fits. A reading is a finding or nothing, never a pass, and it prints what it cannot show. Its
  p-values redraw each indicator from the score, exact for a declared mechanism; clustered fits
  and calls above the work cap use a chi-square reference. The registered
  `inverse-weight-calibration` study measured the level on oracle scores, a false-finding rate of
  0.0025 on a correct logistic and detection on 0.997 of fits of a miscalibrated learner whose
  calibration slope is near 1; no maintained package computes the test, so no comparator backs it.
  Other families refuse with their reason. (X132 Part A)
- `covariate_balance` tests each weighted standardized mean difference against the null that the
  fitted score is the propensity: each row gains `smd_weighted_se`, a null band
  (`smd_null_low`, `smd_null_high`) and a p-value `smd_weighted_p` in place of an interval, with
  one Bonferroni family over the rows. `functions=` declares further balance functions, and
  `draws=` and `random_state=` control the randomization reference, whose seed is recorded.
  `plotting.balance` draws the bands. The bands are exact for a declared mechanism, measured on
  learned scores, and empty, with the reason in `band_note`, on fits they do not cover.
  (X132 Part A)

## Changed

- On the classifier density-ratio route of a continuous, vector or mixed dose, the default Super
  Learner adds two second-order logistic candidates, and its lasso's inner folds are grouped by
  unit. ([#935](https://github.com/esbraun/cleverly-tmle/pull/935))
- A cross-fitted `AdaptiveIPTW` fit with an estimated mechanism fits `K(K-1)/2` leave-two-folds-out
  models instead of `K(K-1)`, with the same results.
  ([#893](https://github.com/esbraun/cleverly-tmle/pull/893))
- The longitudinal memory guard counts the default learner library's memory on the binned density
  route. ([#887](https://github.com/esbraun/cleverly-tmle/pull/887))

## Fixed

- Validation verdicts: a fit with a missing outcome, a missing treatment or censoring no longer
  reads a pass or fail verdict from a row whose study recorded every outcome; it reads
  descriptive, naming "missing or censored data". Earlier releases could give such a fit a
  verdict its study never measured. Verdict rows no longer pin their studies' nuisance learners;
  an in-sample fit with a learner outside the Donsker classes leaves a row whose cells ran none.
  ([#958](https://github.com/esbraun/cleverly-tmle/pull/958),
  [#959](https://github.com/esbraun/cleverly-tmle/pull/959))
- `result.validate().summary()` and `result.diagnostics.nuisance_models().summary()` no longer
  raise `ValueError: two notes share a code` when more than one model raises the same finding,
  as on a `MediationTMLE` fit; the findings share one note.
  ([#960](https://github.com/esbraun/cleverly-tmle/pull/960))
- Longitudinal policy fits on the density-ratio route read `supported` only for the density
  learner kind their study measured. Earlier releases labelled an in-sample fit `supported` with
  any density learner. ([#914](https://github.com/esbraun/cleverly-tmle/pull/914),
  [#918](https://github.com/esbraun/cleverly-tmle/pull/918))

## Documentation

- The user guide teaches the learner policy: bring your own nuisance learner, own its validation,
  and use the library's checks. See "Choosing and checking learners".
  ([#956](https://github.com/esbraun/cleverly-tmle/pull/956))

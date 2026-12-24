# cleverly 0.2.12

This release corrects `TMLE` intervals that ran short where few treated rows sit in a large
low-probability group, and cuts the memory and time of fits on wide data.

- **Standard errors:** point `TMLE` reads them at a calibrated propensity and corrects sparse arms
  with an exact leverage factor. Point estimates do not move.
- **New:** a table-free hazard learner, parallel adaptive TMLE, calibration checks for longitudinal
  and continuous-time fits, and cost warnings before long fits.
- **Fixed:** simultaneous bands of repeated fits that were too narrow, close survival horizons that
  overwrote each other, and support labels lost under scikit-learn 1.10.

Before you compare results with 0.2.11, read the [upgrade notes](#upgrade-notes). The
[known limitations](#known-limitations) are at the end.

## Added

### Methods and learners

- `WorkingBasis(n_knots=5, interactions=True)`, the working-model basis of adaptive TMLE, is
  exported from `cleverly`. Pass a smaller one to cut memory.
  ([#1185](https://github.com/esbraun/cleverly-tmle/pull/1185))
- `PooledHazardLogistic`: a table-free hazard learner for the binned conditional density. It
  fits scikit-learn's `LogisticRegression` model on the pooled hazard table without building
  it. The longitudinal memory guard counts it under its own families.
  ([#1219](https://github.com/esbraun/cleverly-tmle/pull/1219),
  [#1230](https://github.com/esbraun/cleverly-tmle/pull/1230))
- `ContinuousLongitudinalData.coarsen(resolution)` and the `resolution=` keyword coarsen event
  and visit times to a grid, which changes the estimand to the coarsened one; the user guide
  states the measured gap. ([#1180](https://github.com/esbraun/cleverly-tmle/pull/1180))
- Adaptive TMLE reads `Runtime.n_jobs`, with a memory-checked parallel route; at an integer
  `threads_per_fit` it is bitwise equal to `n_jobs=1`.
  ([#1207](https://github.com/esbraun/cleverly-tmle/pull/1207))

### Support

- `StructuralNestedMean` with two folds and an odd number of at least 11 distinct splits, on at
  least 500 units, reads `supported` on `G42.repeated` and `G42.repeated_covariate_feature`.
  ([#1199](https://github.com/esbraun/cleverly-tmle/pull/1199),
  [#1214](https://github.com/esbraun/cleverly-tmle/pull/1214))
- Wald intervals of stratified `DRTMLE` with fold-wise reduced regressions, and the default band of
  in-sample stratified `TMLE`, read `supported` for a binary outcome (rows D13 and T13). Their
  measured coverage is stated as limits.
  ([#1200](https://github.com/esbraun/cleverly-tmle/pull/1200))

### Checks and diagnostics

- A local calibration test for continuous-time survival curves, registered as
  `survival-calibration-local`. ([#1156](https://github.com/esbraun/cleverly-tmle/pull/1156))
- Path calibration of longitudinal hazards for `LTMLE`, `SurvivalCTMLE`, SDR, IPSI, Riesz-TMLE
  and `ContinuousLongitudinalTMLE` fits, registered as `longitudinal-calibration`.
  `censored_pit(result)` and `local_calibration(result)` return a dict keyed by clock.
  ([#1173](https://github.com/esbraun/cleverly-tmle/pull/1173))

### Runtime and cost

- `result.diagnostics.learners()` states how many default-library fits its refitting checks will
  make before the first one runs. It gives no time estimate in this release.
  ([#1169](https://github.com/esbraun/cleverly-tmle/pull/1169))
- A collaborative TMLE search that plans more than 100,000 treatment-learner fits states the count
  before it runs.
  ([#1171](https://github.com/esbraun/cleverly-tmle/pull/1171))
- `SurvivalCTMLE` prices its collaborative selection and raises a `CostWarning` before a
  selection over an hour. ([#1205](https://github.com/esbraun/cleverly-tmle/pull/1205))
- `ContinuousSurvivalTMLE` and `ContinuousLongitudinalTMLE` price the targeting walk in
  `planned_fits()` and warn before a fit over an hour.
  ([#1191](https://github.com/esbraun/cleverly-tmle/pull/1191),
  [#1180](https://github.com/esbraun/cleverly-tmle/pull/1180))

### Result fields

- `to_frame()` columns `bootstrap_n_requested`, `bootstrap_n_usable`, `bootstrap_n_failed`,
  `bootstrap_level` and `bootstrap_support_reason`
  ([#1246](https://github.com/esbraun/cleverly-tmle/pull/1246)). Also `RefutationTest.perturbation`,
  `MarginalSensitivityBounds.studied_gamma` and `LearnerCheck.refit_warnings`
  ([#1245](https://github.com/esbraun/cleverly-tmle/pull/1245)), and `PlannedFits.peak_bytes`
  ([#1185](https://github.com/esbraun/cleverly-tmle/pull/1185)).

## Fixed

- The simultaneous bands of a repeated fit came out too narrow in 0.2.11, because each draw's curve
  was divided by a standard error that already held the leverage factor.
  ([#1257](https://github.com/esbraun/cleverly-tmle/pull/1257))
- Refuters, learner checks and sensitivity reports say what ran. A negative control with a
  rounding-scale standard error is no longer called determined by the adjustment set, a placebo on
  a declared band is no longer called independent of the covariates, gamma values that differ
  print apart, and `diagnostics.learners()` shows each distinct refit warning once with its count.
  A survival E-value names the pairs it can use.
  ([#1245](https://github.com/esbraun/cleverly-tmle/pull/1245),
  [#1249](https://github.com/esbraun/cleverly-tmle/pull/1249))
- Support reasons print compared numbers at a precision that separates them, and name the study,
  the floor and the degrees of freedom the interval uses.
  ([#1252](https://github.com/esbraun/cleverly-tmle/pull/1252))
- Eight refusals and input checks name the column, arm, unit or design at fault and a route that
  works. A `PointTreatment` frame may hold an unused column with any label, such as an integer.
  ([#1241](https://github.com/esbraun/cleverly-tmle/pull/1241))
- The dose-response notes state the band's label apart from the points' label, and the band cites
  only the scenario and size that measured joint coverage.
  ([#1243](https://github.com/esbraun/cleverly-tmle/pull/1243))
- Continuous-time survival fits keep distinct horizons distinct. Earlier versions rounded
  times to six significant digits, so two close horizons (for example 1,209,600 and 1,209,601
  seconds) shared a key and the later estimate overwrote the earlier one.
  ([#1231](https://github.com/esbraun/cleverly-tmle/pull/1231))
- `StructuralNestedMean(n_jobs=k)` fits its nuisance folds in up to `k` workers. Earlier
  versions ignored `n_jobs`. Each worker adds its own memory, roughly 200 MB.
  ([#1216](https://github.com/esbraun/cleverly-tmle/pull/1216))
- Under scikit-learn 1.10, learner fingerprints matched no support row for `alpha`-spelled
  logistic regressions and default pipelines, so those fits lost their support labels.
  ([#1183](https://github.com/esbraun/cleverly-tmle/pull/1183))
- Adaptive TMLE's lasso fallback could diverge on a singular active block and refuse a fit;
  Newton now starts from the better of the two points.
  ([#1196](https://github.com/esbraun/cleverly-tmle/pull/1196))
- `ParametricGFormula` keeps a declared `GLM` outcome family, fits a constant outcome model when
  every observed binary outcome has one class, and names the called estimator in its
  no-fluctuation refusal; `share_truncated` reports `nan` when the diagnostic mechanism did not
  fit; a node fit's `DataError` names the model and node.
  ([#1162](https://github.com/esbraun/cleverly-tmle/pull/1162))
- A point MTP policy outside the declared treatment support is refused with point wording.
  ([#1155](https://github.com/esbraun/cleverly-tmle/pull/1155))
- A continuous-dose MSM weight function that returns a read-only array no longer crashes, and
  `n_jobs=-1` counts its workers in the node memory check.
  ([#1195](https://github.com/esbraun/cleverly-tmle/pull/1195),
  [#1197](https://github.com/esbraun/cleverly-tmle/pull/1197))

## Changed

The memory and speed changes below leave estimates and standard errors the same, up to rounding or
the solver's tolerance.

- Memory at wide data: the parametric g-formula curve
  ([#1158](https://github.com/esbraun/cleverly-tmle/pull/1158)), point covariate balance
  ([#1159](https://github.com/esbraun/cleverly-tmle/pull/1159)), mediation designs
  ([#1161](https://github.com/esbraun/cleverly-tmle/pull/1161)), `SequentialIPW`
  ([#1163](https://github.com/esbraun/cleverly-tmle/pull/1163)), collaborative TMLE's cache and
  analysis path ([#1165](https://github.com/esbraun/cleverly-tmle/pull/1165),
  [#1171](https://github.com/esbraun/cleverly-tmle/pull/1171)), the plug-in $\nu^2$
  second-order engine ([#1176](https://github.com/esbraun/cleverly-tmle/pull/1176)), point MTP
  classifier ratios and vector treatments
  ([#1189](https://github.com/esbraun/cleverly-tmle/pull/1189),
  [#1190](https://github.com/esbraun/cleverly-tmle/pull/1190),
  [#1210](https://github.com/esbraun/cleverly-tmle/pull/1210)), the dose-response curve and
  continuous-dose MSM ([#1193](https://github.com/esbraun/cleverly-tmle/pull/1193),
  [#1195](https://github.com/esbraun/cleverly-tmle/pull/1195),
  [#1197](https://github.com/esbraun/cleverly-tmle/pull/1197),
  [#1198](https://github.com/esbraun/cleverly-tmle/pull/1198)), projection TMLE
  ([#1209](https://github.com/esbraun/cleverly-tmle/pull/1209)), the direct Riesz representer
  ([#1222](https://github.com/esbraun/cleverly-tmle/pull/1222)) and the blip projection
  ([#1223](https://github.com/esbraun/cleverly-tmle/pull/1223)).
- Speed at wide data: adaptive TMLE's working-model lasso uses an exact homotopy path and
  streamed per-fold moments ([#1185](https://github.com/esbraun/cleverly-tmle/pull/1185),
  [#1196](https://github.com/esbraun/cleverly-tmle/pull/1196),
  [#1206](https://github.com/esbraun/cleverly-tmle/pull/1206)); the binned density fills its
  hazard table in row blocks ([#1187](https://github.com/esbraun/cleverly-tmle/pull/1187)); the
  density checks build their basis once and draw by row block
  ([#1184](https://github.com/esbraun/cleverly-tmle/pull/1184),
  [#1211](https://github.com/esbraun/cleverly-tmle/pull/1211),
  [#1213](https://github.com/esbraun/cleverly-tmle/pull/1213)).
- Repeated fits of one configuration read a stored support classification instead of matching
  every support row again. A small cross-fitted `LTMLE` fit took about 20 to 28% less time.
  ([#1236](https://github.com/esbraun/cleverly-tmle/pull/1236))
- The longitudinal memory guard counts a `GLM` density learner and design columns times bins,
  refitted on wide cells, so it no longer passes wide fits that then run out of memory.
  ([#1166](https://github.com/esbraun/cleverly-tmle/pull/1166),
  [#1228](https://github.com/esbraun/cleverly-tmle/pull/1228))
- On the classifier ratio route of a modified treatment policy, the learner check's parametric
  swap uses a penalized `LogisticRegression`.
  ([#1157](https://github.com/esbraun/cleverly-tmle/pull/1157))

## Upgrade notes

- Results saved by an earlier release load with a `VersionMismatchWarning`, and the load does not
  migrate them. Fit each analysis again with this release.
- `TMLE` reads its standard errors at a calibrated treatment probability
  (`calibrate_propensity=True`, the default). Point estimates do not move. Intervals get wider where
  a few treated rows sit in a large low-probability group, which release 0.2.11 left too short.
  They can get narrower where the fitted propensity is noisy, and then run about 2% to 8% short on
  the designs read so far. Pass `calibrate_propensity=False` for the standard error at the fitted
  propensity; the fit then reads `experimental`.
  ([#1257](https://github.com/esbraun/cleverly-tmle/pull/1257))
- The calibration applies to arm means, their contrasts, attributable measures, ATT and ATC with an
  estimated propensity. A declared mechanism, regimes, policies, working models, `DRTMLE`, `CTMLE`,
  `AdaptiveIPTW` and `RieszTMLE` keep the fitted propensity. `to_frame()` gains
  `propensity_calibration_shift` and `propensity_calibration_max_weight`.
  ([#1257](https://github.com/esbraun/cleverly-tmle/pull/1257))
- The leverage factor for a sparse arm is now derived from the arm's own weights. A difference or
  ratio of arms usually takes a smaller factor than in 0.2.11, because each arm counts by its share
  of the variance. A single arm mean takes a slightly larger one: at equal weights and effective
  count $c$ it is $(c+1)/(c-1)$, where 0.2.11 used $1+2/c$. The extra term for clustered fits is
  gone. A deterministic regime's mean takes the factor as an arm mean does.
  ([#1257](https://github.com/esbraun/cleverly-tmle/pull/1257))
- A point fit with unequal observation weights reads fewer degrees of freedom, capped at the
  Satterthwaite count of its weighted variance, so its interval can be wider.
  ([#1257](https://github.com/esbraun/cleverly-tmle/pull/1257))
- More estimates take the `sparse_arm_plugin` status, which marks the interval `experimental`:
  learned rules, policies, incremental effects, working models, effect modifiers and longitudinal
  histories below the floor, and any arm where one row or cluster holds more than half of the
  variance share. A baseline stratum is read on its own rows.
  ([#1257](https://github.com/esbraun/cleverly-tmle/pull/1257))
- `marginal_bounds()` stops with an error on some fits it used to answer. It refuses an estimate
  with the `sparse_arm_plugin` status, and the calibration can lower an arm's count under the floor.
  ([#1257](https://github.com/esbraun/cleverly-tmle/pull/1257))
- Support labels cover only what the cited study measured. These fits now read `experimental`, and
  their estimates and intervals stay available:
  - a point fit whose logistic outcome bound (`submodel_alpha`) differs from the one its row
    measured. Derivative C-TMLE is affected at its default of 0.9995, because its rows measured
    0.995 ([#1237](https://github.com/esbraun/cleverly-tmle/pull/1237));
  - a point shift policy, or a comparison of two, outside the policies its density study measured
    ([#1256](https://github.com/esbraun/cleverly-tmle/pull/1256));
  - a restricted mean at another horizon, grid or pair of arms than the measured one
    ([#1253](https://github.com/esbraun/cleverly-tmle/pull/1253));
  - a percentile bootstrap interval, unless it is two-sided 95% with `n_bootstrap=200` and all 200
    refits usable. A larger `n_bootstrap` also reads `experimental`, because the study measured 200
    ([#1246](https://github.com/esbraun/cleverly-tmle/pull/1246));
  - `ratio_contrast` and `smooth_contrast` of mediation estimates that match no support row
    ([#1252](https://github.com/esbraun/cleverly-tmle/pull/1252)).
- A direct call to `median_bands()` returns no support label. Bands that a fit builds keep theirs.
  ([#1240](https://github.com/esbraun/cleverly-tmle/pull/1240))
- `StructuralNestedMean` refuses a blip contrast that the treatment variation cannot identify,
  whichever way a binary treatment is coded. One coding used to pass.
  ([#1239](https://github.com/esbraun/cleverly-tmle/pull/1239))
- `rank_exposures()` gives the same numbers in any order of `candidates=` when the learners and the
  estimator are seeded. Results can differ from 0.2.11, because the other candidates now join the
  design sorted by name. ([#1242](https://github.com/esbraun/cleverly-tmle/pull/1242))
- `to_frame()` prints a simultaneous band's own support label, reason, evidence and limits beside
  its limits, on every result that holds a band except a targeting curve. Code that reads
  columns by position needs an update. ([#1243](https://github.com/esbraun/cleverly-tmle/pull/1243))
- A clustered fit's support key now holds its cluster imbalance (largest over mean cluster, by
  rows and by weight) and its cluster count. A clustered support row covers only the imbalance
  and the fewest clusters its licensing cells measured; outside them the fit reads
  `experimental`. Equal-size rows no longer cover unequal clusters, and T12's
  `large_clusters` qualifier is removed.
  ([#1160](https://github.com/esbraun/cleverly-tmle/pull/1160))
- Point-treatment `TMLE` fits predict the memory their own arrays add before any learner fits.
  If that passes `max_memory_bytes=`, or the memory available when it is `None`, the fit raises
  `PointMemoryError`. The prediction leaves out the learners' own memory. A continuous treatment
  is now counted too, so `max_memory_bytes=` bounds point MTP fits and continuous-dose MSMs. A fit
  the check does not cover, such as a learned rule or a vector treatment, refuses an explicit
  `max_memory_bytes=`.
  ([#1172](https://github.com/esbraun/cleverly-tmle/pull/1172),
  [#1192](https://github.com/esbraun/cleverly-tmle/pull/1192))
- Adaptive TMLE, `RieszTMLE`, `BlipProjection` and `StructuralNestedMean` check their memory before
  any learner fits. They refuse a fit whose predicted peak passes `max_memory_bytes=`, or the
  available memory when it is `None`. Adaptive TMLE and `RieszTMLE` can also refuse later, once
  their working model or linear program is sized. Adaptive TMLE takes the setting through
  `Runtime(max_memory_bytes=...)`.
  ([#1185](https://github.com/esbraun/cleverly-tmle/pull/1185),
  [#1222](https://github.com/esbraun/cleverly-tmle/pull/1222),
  [#1223](https://github.com/esbraun/cleverly-tmle/pull/1223))
- `DoseResponseTMLE`'s memory check runs after the fold draw, counts the density fit, and
  compares with `max_memory_bytes` or the free memory. The fixed 4 GiB `NODE_MEMORY_BUDGET` is
  removed. ([#1194](https://github.com/esbraun/cleverly-tmle/pull/1194),
  [#1197](https://github.com/esbraun/cleverly-tmle/pull/1197))
- Point `TMLE` intervals for arm outcomes of a binary treatment read `experimental` when the outcome
  is continuous and has no declared bounds, with an `OutcomeTailWarning`. A rare large value absent
  from the sample can reverse the effect without the interval showing it. Declare the outcome's
  bounds only where they are known. A fit with a binary outcome keeps its label and now raises the
  warning too, because its interval assumes that the outcome can take only 0 and 1.
  ([#1233](https://github.com/esbraun/cleverly-tmle/pull/1233))
- `censored_pit(result)` returns a dict keyed by clock (`"survival"`, `"censoring"`, `"visit"`)
  instead of a pair. Replace `survival, censoring = censored_pit(result)` with a lookup by key. Its
  `passed` field is `False` or `None`, never `True`.
  ([#1173](https://github.com/esbraun/cleverly-tmle/pull/1173))
- A learner check (`result.diagnostics.learners()`) reports a flag (`True`) or nothing
  (`None`), never `False`. Code that read `flagged is False` as a pass reads `None` now.
  ([#1157](https://github.com/esbraun/cleverly-tmle/pull/1157))
- `DoseResponse` fits read `experimental` with a kernel other than Epanechnikov or a
  `support_floor` below the default 60.
  ([#1167](https://github.com/esbraun/cleverly-tmle/pull/1167))
- The ATT and ATC sparse-arm label floor moves from 40 to 24 on the pooled cross-fitted count.
  The change moves the label and not the interval.
  ([#1202](https://github.com/esbraun/cleverly-tmle/pull/1202))
- Collaborative TMLE refuses, before any learner fits, `candidates=` or `ordering=` that name an
  unknown covariate or repeat one, a candidate set declared twice, and `selection_split=` labels
  that do not run 0 to V-1. Its derivative strategy's data failures raise `DataError`.
  ([#1170](https://github.com/esbraun/cleverly-tmle/pull/1170))
- A saved `PointTreatment` result keeps only the input frame's columns the design does not use,
  and other designs keep none, so the input data are stored once. `assess_score()` refuses a score
  that names the outcome, the treatment, the weights or another column the design uses.
  ([#1174](https://github.com/esbraun/cleverly-tmle/pull/1174))
- A repeated `StructuralNestedMean` fit combines only distinct splits; a fit whose splits are
  all one partition at five folds or more keys a single split and can read `supported`. At two to
  four folds, a fit without enough distinct splits is refused. A repeated fit redraws a split on
  which a nuisance learner fails, where it used to stop.
  ([#1199](https://github.com/esbraun/cleverly-tmle/pull/1199),
  [#1201](https://github.com/esbraun/cleverly-tmle/pull/1201))

## Validation records

- `sparse-arm-support` ran again for the new standard errors (194,000 replicates over 51 cells).
  Its verdict is FAIL; see [Failed study](#failed-study). Its gated calibration cells cover 0.951 to 0.971. On
  the law with 120 sparse strata at n = 8,000, where the 0.2.11 intervals covered 0.913 to 0.919,
  they cover 0.953 to 0.971. ([#1257](https://github.com/esbraun/cleverly-tmle/pull/1257))
- Eight studies ran again under the 0.2.11 correction: `clustered-in-sample-tmle`,
  `inverse-weight-calibration`, `few-cluster-floor-tmle`, `few-cluster-point-estimands`,
  `learner-assessment-point` and the three parametric per-arm C-TMLE studies.
  `few-cluster-floor-tmle`, `few-cluster-point-estimands`, `learner-assessment-point` and the
  in-sample C-TMLE study hold over-wide readings. The shipped cluster floors did not move.
  ([#1208](https://github.com/esbraun/cleverly-tmle/pull/1208),
  [#1215](https://github.com/esbraun/cleverly-tmle/pull/1215),
  [#1217](https://github.com/esbraun/cleverly-tmle/pull/1217),
  [#1220](https://github.com/esbraun/cleverly-tmle/pull/1220),
  [#1221](https://github.com/esbraun/cleverly-tmle/pull/1221),
  [#1224](https://github.com/esbraun/cleverly-tmle/pull/1224))
- The [recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/v0.2.12/tests/canonical/recorded-before.md)
  lists each study whose record predates a later change, and says why its result stands.
  ([#1232](https://github.com/esbraun/cleverly-tmle/pull/1232),
  [#1238](https://github.com/esbraun/cleverly-tmle/pull/1238))

## Known limitations

- With noisy propensity fits, the calibrated standard error of `TMLE` runs about 2% to 8% short on
  the unregistered designs read so far. On one of them (n = 600, 30 covariates), coverage was 0.921
  with boosting and 0.934 with a logistic model. No registered study measures this.
  ([inference reference](../technical-reference/inference.md#where-the-interval-gets-narrower),
  [#1257](https://github.com/esbraun/cleverly-tmle/pull/1257))
- `DRTMLE` does not calibrate its standard error. In very sparse regions its intervals still run
  short, almost always without a label: the ATE interval covered 0.929 in 800 unregistered draws.
  ([#1257](https://github.com/esbraun/cleverly-tmle/pull/1257))
- 18 studies wait for a rerun, 15 of them because of the new standard errors. The
  [rerun ledger](https://github.com/esbraun/cleverly-tmle/blob/v0.2.12/tests/canonical/reruns-pending.md)
  names them, and their labels and verdicts say so. Another 56 studies were recorded before the
  change, and their results are judged to stand. The property cells of the `ep-assessment` and
  `ep-cate` studies were not probed to the end.
  ([#1257](https://github.com/esbraun/cleverly-tmle/pull/1257))
- A three-arm ATT interval has a standard error about 2% to 3% short in development draws. The
  clustered ATT stays `experimental`, and intervals at six or fewer clusters stay too wide.
  ([#1257](https://github.com/esbraun/cleverly-tmle/pull/1257))
- An external audit of the library found cases that this release does not fix:
  - Some intervals covered less than 95% in the audit's simulations, which ran before this release's
    standard error change. These read `supported` in the audit: a clustered ATE where few sites
    respond (4,502 of 5,000 intervals covered), `StructuralNestedMean` near its information floor
    (about 93.3%), and dose-response intervals at some doses (93.3% at one). In-sample ATE fits with
    many covariates for the sample covered in 3,719 of 5,000 draws on one randomized law. Those fits
    declare no outcome bounds and now read `experimental`, but the interval is not fixed.
  - Some support labels credit a study with a target it did not measure. The open cases include
    arm means, ratios or derived contrasts of per-arm outcome models, composite missing-data,
    derivative C-TMLE, fold-targeted CV-TMLE, case-control, weighted survival, mediation and
    percentile bootstrap fits, simultaneous bands over added targets, shift policies on a coarse density grid,
    contrasts built after the fit, and missingness tilts outside the measured shifts.
  - A clustered point fit can crash, or change its interval, when the arm labels change. A treatment
    pipeline can crash when it is screened or nested in another pipeline.
  - The quickstart reads the E-value as a minimum for each association. That holds only when the two
    associations are equally strong. One can be weaker if the other is stronger.

## Failed study

The registered study behind the new standard errors, `sparse-arm-support`, has the verdict FAIL.
The release ships with it as a stated exception.

- The failing gate is a safety check on labels. It states one of the library's two label rules
  and leaves out the other, which labels an estimate when one row or cluster holds more than half
  of an arm's variance share. The check read 488 of 710,000 labels as wrong, all on one law that
  assigns the treatment by cluster. Every other gate passed as declared.
- Read on both rules, every label matches, but the study still misses a bar. It asks that 99% of
  control fits carry no label, and the share is 98.3% for the ATE and 96.5% for the ATT.
- On that law, the labelled fits have intervals 7 to 11 times the uncorrected width, because the
  degrees of freedom fall to 1.
  ([#1257](https://github.com/esbraun/cleverly-tmle/pull/1257))

**Full diff:** [`v0.2.11...v0.2.12`](https://github.com/esbraun/cleverly-tmle/compare/v0.2.11...v0.2.12)

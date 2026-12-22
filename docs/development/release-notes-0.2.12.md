# cleverly 0.2.12

This release completes the December audit fixes: memory guards and cost statements before long
fits, exact memory and speed rewrites of wide-data paths, local and path calibration tests for
survival and longitudinal hazards, and support rows keyed on the cluster sizes and counts their
studies measured.

## Upgrade notes

- Results saved by an earlier release load with a `VersionMismatchWarning`, and the load does not
  migrate them. Fit each analysis again with this release.
- A clustered fit's support key now holds its cluster imbalance (largest over mean cluster, by
  rows and by weight) and its cluster count. A clustered support row covers only the imbalance
  and the fewest clusters its licensing cells measured; outside them the fit reads
  `experimental`. Equal-size rows no longer cover unequal clusters, and T12's
  `large_clusters` qualifier is removed.
  ([#1160](https://github.com/esbraun/cleverly-tmle/pull/1160))
- Point-treatment `TMLE` fits predict the memory their own arrays add before any learner fits.
  If that passes `max_memory_bytes=`, or the memory available when it is `None`, the fit raises
  `PointMemoryError`. The prediction leaves out the learners' own memory. A continuous treatment
  is now counted too, so `max_memory_bytes=` bounds point MTP fits and continuous-dose MSMs.
  ([#1172](https://github.com/esbraun/cleverly-tmle/pull/1172),
  [#1192](https://github.com/esbraun/cleverly-tmle/pull/1192))
- Adaptive TMLE, `RieszTMLE`, `BlipProjection` and `StructuralNestedMean` take
  `max_memory_bytes=` and refuse, before any learner, a fit whose predicted peak passes it.
  ([#1185](https://github.com/esbraun/cleverly-tmle/pull/1185),
  [#1222](https://github.com/esbraun/cleverly-tmle/pull/1222),
  [#1223](https://github.com/esbraun/cleverly-tmle/pull/1223))
- `DoseResponseTMLE`'s memory check runs after the fold draw, counts the density fit, and
  compares with `max_memory_bytes` or the free memory. The fixed 4 GiB `NODE_MEMORY_BUDGET` is
  removed. ([#1194](https://github.com/esbraun/cleverly-tmle/pull/1194),
  [#1197](https://github.com/esbraun/cleverly-tmle/pull/1197))
- Point-treatment `TMLE` arm means and contrasts of a continuous outcome with a binary treatment
  read `experimental` with a warning unless the outcome's bounds are declared, because a rare
  large cost absent from the sample can reverse the effect without the interval showing it.
  Declare the outcome's bounds to keep the stated conditions.
  ([#1233](https://github.com/esbraun/cleverly-tmle/pull/1233))
- A learner check (`result.diagnostics.learners()`) reports a flag (`True`) or nothing
  (`None`), never `False`. Code that read `flagged is False` as a pass reads `None` now.
  ([#1157](https://github.com/esbraun/cleverly-tmle/pull/1157))
- `DoseResponse` fits read `experimental` with a kernel other than Epanechnikov or a
  `support_floor` below the default 60. ([#1167](https://github.com/esbraun/cleverly-tmle/pull/1167))
- The ATT and ATC sparse-arm label floor moves from 40 to 24 on the pooled cross-fitted count.
  It moves only the label; the corrected interval is computed either way.
  ([#1202](https://github.com/esbraun/cleverly-tmle/pull/1202))
- Collaborative TMLE refuses, before any learner fits, `candidates=` or `ordering=` that name an
  unknown covariate or repeat one, a candidate set declared twice, and `selection_split=` labels
  that do not run 0 to V-1. Its derivative strategy's data failures raise `DataError`.
  ([#1170](https://github.com/esbraun/cleverly-tmle/pull/1170))
- A saved `PointTreatment` result keeps only the input frame's columns the design does not use,
  and other designs keep none, so the input data are stored once.
  ([#1174](https://github.com/esbraun/cleverly-tmle/pull/1174))
- A repeated `StructuralNestedMean` fit combines only distinct splits; a fit whose splits are
  all one partition at five folds or more keys a single split and can read `supported`.
  ([#1201](https://github.com/esbraun/cleverly-tmle/pull/1201))

## Added

### Methods and learners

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
- Support rows D13 (stratified DR-TMLE) and T13 (in-sample stratified TMLE, default band) read
  `supported`, with their measured coverage stated as limits.
  ([#1200](https://github.com/esbraun/cleverly-tmle/pull/1200))

### Checks and diagnostics

- A local calibration test for continuous-time survival curves, registered as
  `survival-calibration-local`. ([#1156](https://github.com/esbraun/cleverly-tmle/pull/1156))
- Path calibration of longitudinal hazards for `LTMLE`, `SurvivalCTMLE`, SDR, IPSI, Riesz-TMLE
  and `ContinuousLongitudinalTMLE` fits, registered as `longitudinal-calibration`.
  `censored_pit(result)` and `local_calibration(result)` return a dict keyed by clock.
  ([#1173](https://github.com/esbraun/cleverly-tmle/pull/1173))

### Runtime and cost

- `result.diagnostics.learners()` prices every refitting check before the first one runs.
  ([#1169](https://github.com/esbraun/cleverly-tmle/pull/1169))
- A large collaborative TMLE search states its fit count before it runs.
  ([#1171](https://github.com/esbraun/cleverly-tmle/pull/1171))
- `SurvivalCTMLE` prices its collaborative selection and raises a `CostWarning` before a
  selection over an hour. ([#1205](https://github.com/esbraun/cleverly-tmle/pull/1205))
- `ContinuousSurvivalTMLE` and `ContinuousLongitudinalTMLE` price the targeting walk in
  `planned_fits()` and warn before a fit over an hour.
  ([#1191](https://github.com/esbraun/cleverly-tmle/pull/1191),
  [#1180](https://github.com/esbraun/cleverly-tmle/pull/1180))

## Changed

Every change in this section keeps results exact, up to last-digit rounding.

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
  swap uses a penalized `LogisticRegression`. ([#1157](https://github.com/esbraun/cleverly-tmle/pull/1157))

## Fixed

- Continuous-time survival fits keep distinct horizons distinct. Earlier versions rounded
  times to six significant digits, so two close horizons (for example 1,209,600 and 1,209,601
  seconds) shared a key and the later estimate overwrote the earlier one.
  ([#1231](https://github.com/esbraun/cleverly-tmle/pull/1231))
- `StructuralNestedMean(n_jobs=k)` fits its nuisance folds in up to `k` workers. Earlier
  versions ignored `n_jobs`. ([#1216](https://github.com/esbraun/cleverly-tmle/pull/1216))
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
- The scope and refusals table matches four raised refusals.
  ([#1164](https://github.com/esbraun/cleverly-tmle/pull/1164))

## Validation records

- Studies rerun under 0.2.11's effective-cluster reference and arm leverage correction and
  registered: `few-cluster-point-estimands`, `clustered-in-sample-tmle` (T12),
  `few-cluster-floor-tmle`, the three parametric per-arm C-TMLE studies,
  `inverse-weight-calibration` and `learner-assessment-point`. Shipped floors are kept under
  X151-F5. ([#1208](https://github.com/esbraun/cleverly-tmle/pull/1208),
  [#1215](https://github.com/esbraun/cleverly-tmle/pull/1215),
  [#1217](https://github.com/esbraun/cleverly-tmle/pull/1217),
  [#1220](https://github.com/esbraun/cleverly-tmle/pull/1220),
  [#1221](https://github.com/esbraun/cleverly-tmle/pull/1221),
  [#1224](https://github.com/esbraun/cleverly-tmle/pull/1224))
- The technical reference states X151-F18's measured limit: supported ATE and treated-mean
  intervals cover 0.913 to 0.919 at n = 8,000 on a law with 120 sparse strata.
  ([#1225](https://github.com/esbraun/cleverly-tmle/pull/1225))
- TODO at the cut: X151-F5's registered multiplier re-selection and F18 calibrated variance
  propensity (X151's library PR), and any other PR merged before the cut.

## Known limitations

- TODO at the cut: the reruns still pending in `tests/canonical/reruns-pending.md`, the results
  kept in `tests/canonical/recorded-before.md` (#1238), and the
  external follow-up audit findings that remain open (per Eric's gate decision).

**Full diff:** [`v0.2.11...v0.2.12`](https://github.com/esbraun/cleverly-tmle/compare/v0.2.11...v0.2.12)

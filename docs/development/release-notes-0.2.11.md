# cleverly 0.2.11

This release corrects clustered and sparse-arm intervals after the release audit, ships the
Deep LTMLE joint learner, the nested Riesz TMLE, blip projections of history-dependent effects
and incremental mediation effects, and extends the learner checks and inverse-weight calibration to
every result family.

## Upgrade notes

- Results saved by an earlier release load with a `VersionMismatchWarning`, and the load does not
  migrate them. Fit each analysis again with this release.
- A clustered estimate now reads the effective number of clusters $K$, a Kish count of the
  cluster masses, in place of the raw count. Below 40 effective clusters the interval takes a
  Student t reference on $\max(K_{df}-2, 1)$ degrees of freedom, and below 3 it is withheld with
  the status `no_cluster_variance_plugin`. Fits with clusters of equal mass keep their status,
  interval and reference. Fits with a few dominant clusters get wider intervals and may read
  `experimental`. ([#1152](https://github.com/esbraun/cleverly-tmle/pull/1152))
- A point-treatment `TMLE` arm mean, arm contrast, ATT or ATC that divides by a propensity widens
  its variance by the arm leverage factor $1 + 2/c$, where $c$ is the arm-variance count of the
  inverse-propensity weights, and reads a Student t on $\max(c-1, 1)$ degrees of freedom. An
  estimate whose count falls below 20 (cross-fitted), 160 (in-sample) or 40 (ATT and ATC arms)
  reads `experimental` with the new status `sparse_arm_plugin`. At $c = 200$ the half-width grows
  by about 1.4%. `to_frame()` gains `leverage_multiplier`, `leverage_df` and `arm_count`.
  ([#1152](https://github.com/esbraun/cleverly-tmle/pull/1152))
- The cross-fitted `LTMLE` interval floors move to 5 clusters for contrasts (from 4) and for arm
  means (from 9). ([#1152](https://github.com/esbraun/cleverly-tmle/pull/1152))
- `LTMLE`, `SDR` and the other longitudinal fits default to `g_bounds="auto"`, which resolves to
  `(min(0.01, 5/(sqrt(n) log n)), 1)` with `n` the Kish effective size of the panel. Up to an
  effective size of 3,702 this equals the old default `(0.01, 1)`; above it the lower bound
  shrinks. Pass `g_bounds=(0.01, 1)` to keep the old bound. An `LTMLE` or `SDR` estimate whose
  bound clips more than 5% of a scored node's rows, or whose `"auto"` bound admits a cumulative
  probability below 0.01 while a few rows carry the influence curve, withholds its interval with
  the new status `truncated_cumulative_plugin`.
  ([#1148](https://github.com/esbraun/cleverly-tmle/pull/1148))
- `StructuralNestedMean` refuses a cross-fitted fit or refit that realizes two to four outer folds,
  with `MethodConfigurationError`. One split with that few folds gives intervals that under-cover:
  at n = 500 a 2-fold fit covered 0.942 (GLM) and 0.931 (spline), where a 10-fold fit covered 0.951
  and 0.948. Pass `n_folds >= 5` with at least five clusters, `repeats >= 11`, or `n_folds=1`.
  ([#1142](https://github.com/esbraun/cleverly-tmle/pull/1142))
- `StructuralNestedMeanResult.folds` and `.fitted_learners` are properties now, read from
  `result.repeats[0]`, and refuse on a fit of more than one split. The refit's `frozen_folds=` and
  `frozen_seeds=` take one entry per split. `config.fit_seed` is `None` on a repeated fit.
  ([#1142](https://github.com/esbraun/cleverly-tmle/pull/1142))
- `StructuralNestedMean` refuses a discrete node whose least-informed cell contrast holds fewer than
  5 rows' worth of information (`CELL_INFORMATION_FLOOR`). Such a cell used to report an interval
  that covered far less often than stated. ([#1138](https://github.com/esbraun/cleverly-tmle/pull/1138))
- `ranking.fits[candidate]` returns a new fit object on each read, equal to the last. Hold it in a
  variable to use one fit more than once. ([#1114](https://github.com/esbraun/cleverly-tmle/pull/1114))
- Many malformed inputs that earlier releases accepted are now refused by name: a missing cluster
  identifier of any dtype, non-string column names, text in numeric roles, non-finite covariates in
  GLM fits, a classifier as the outcome learner of a non-binary outcome, replicate columns that
  contradict BRR or JK1, and weights with almost no effective sample.
  ([#1004](https://github.com/esbraun/cleverly-tmle/pull/1004),
  [#1008](https://github.com/esbraun/cleverly-tmle/pull/1008),
  [#1012](https://github.com/esbraun/cleverly-tmle/pull/1012),
  [#1020](https://github.com/esbraun/cleverly-tmle/pull/1020),
  [#1038](https://github.com/esbraun/cleverly-tmle/pull/1038),
  [#1042](https://github.com/esbraun/cleverly-tmle/pull/1042),
  [#1066](https://github.com/esbraun/cleverly-tmle/pull/1066))

## Added

### Methods

- `LTMLE(joint_learner=TDTransformer())` fits every node's treatment and censoring probabilities
  and every regimen's sequential mean with one decoder-only transformer per outer fold (the Deep
  LTMLE of Shirakawa et al. 2024), corrected by the pooled targeting step. It needs the `torch`
  extra and reads `experimental`. ([#969](https://github.com/esbraun/cleverly-tmle/pull/969))
- `TDTransformer(td_lambda=)` gives full-path TD(λ) targets, `n_networks=` seed ensembles, and
  `full_path_ensemble()` combines both. `LTMLE(joint_initial="stack")` stacks the network's
  sequential means with the recursion's by held-out risk. A stacked five-node censored survival fit
  reads `supported` on row `G68`, with a conservative SE on always-treat risks of about 5 to 6%.
  ([#1016](https://github.com/esbraun/cleverly-tmle/pull/1016))
- `method="riesz_tmle"` targets each stage with its Riesz representer, for a point arm mean, ATE,
  risk ratio, odds ratio, arm mean with the outcome missing at random, modified treatment policy,
  and regimen mean or contrast. The representer is analytic (`AnalyticRepresenter()`) or learned
  directly without a treatment model (`DirectRiesz()`, the default).
  ([#973](https://github.com/esbraun/cleverly-tmle/pull/973))
- `BlipProjection` estimates the weighted least-squares projection of each declared node's blip on
  declared features of its history by a two-stage TMLE, with censoring before the node and survival,
  competing-risk and repeated outcomes. The registered `blip-projection` study supports rows
  `G66.end_of_study`, `G66.pre_node_censoring` and `G66.survival`.
  ([#974](https://github.com/esbraun/cleverly-tmle/pull/974))
- `MediationTMLE(functional="incremental")`, reached through `IncrementalMediation`, estimates the
  incremental (IPSI) direct and indirect effects of Hejazi, Rudolph, van der Laan and Díaz (2023)
  for a binary treatment. A cross-fitted two-arm fit of a binary outcome reads `supported`.
  ([#983](https://github.com/esbraun/cleverly-tmle/pull/983))
- Survey replicate weights (`replicates=`) work for `LTMLE`, `SDR`, `IPSI` and survival fits, on
  wide panels, long panels and binned time-to-event designs.
  ([#979](https://github.com/esbraun/cleverly-tmle/pull/979))
- `StructuralNestedMean(repeats=R)` draws R independent splits into folds and combines them by the
  median rule of Chernozhukov et al. (2018). A repeated fit reads `experimental`.
  ([#1142](https://github.com/esbraun/cleverly-tmle/pull/1142))

### Checks and diagnostics

- `refute(tests=("reassignment",))` redraws a binary treatment from a cross-fitted propensity,
  refits the whole pipeline, and reads bias, SE ratio and coverage against the exact finite-sample
  truth. Its verdict is fail-only. ([#990](https://github.com/esbraun/cleverly-tmle/pull/990))
- `result.diagnostics.learners()` runs on point fits of a continuous dose, with the new `density`
  and `ratio_balance` checks ([#982](https://github.com/esbraun/cleverly-tmle/pull/982)); on
  `LTMLE`, `SDR`, `IPSI`, `RieszLTMLE` and survival fits, with the new `history` check
  ([#997](https://github.com/esbraun/cleverly-tmle/pull/997)); and on mediation, continuous-time,
  blip, effect-curve and `ATMLE` fits ([#999](https://github.com/esbraun/cleverly-tmle/pull/999)).
- `cleverly.validation.inverse_weight_calibration()` and the `weight_calibration` reading of
  `nuisance_models()` test whether inverse weights are calibrated within groups of the fitted
  score, and `covariate_balance` gives each weighted SMD a null band and p-value. They cover point
  fits ([#998](https://github.com/esbraun/cleverly-tmle/pull/998)), fits over time
  ([#1003](https://github.com/esbraun/cleverly-tmle/pull/1003)), the remaining families
  ([#1118](https://github.com/esbraun/cleverly-tmle/pull/1118)) and replicate-weight,
  case-control and two-phase designs ([#1128](https://github.com/esbraun/cleverly-tmle/pull/1128)).
- `nuisance_models()` on a `ContinuousSurvivalTMLE` fit reports a censored probability integral
  transform of the survival and censoring curves, and `cleverly.plotting.calibration()` draws it.
  ([#991](https://github.com/esbraun/cleverly-tmle/pull/991))
- Each point estimate a clustered point fit reports has its own measured few-cluster floor
  (`POINT_ESTIMAND_FLOORS`). The in-sample, stacked and `DRTMLE` ATE floors rise to 9 clusters,
  and the in-sample and stacked arm-mean floor to 15.
  ([#1001](https://github.com/esbraun/cleverly-tmle/pull/1001))

### Runtime and cost

- `threads_per_fit=` on `Runtime` and every estimator with `n_jobs` caps each fit's BLAS, OpenMP
  and torch threads. The default `None` adds no limit of the library's own.
  ([#1057](https://github.com/esbraun/cleverly-tmle/pull/1057))
- `planned_fits` prices the default learner library (`PlannedFits.default_core_hours`), and a fit
  whose default library would take more than an hour of best-case wall time raises
  `cleverly.CostWarning` before its first learner fit. The cost model's holdout check did not pass,
  so the stated cost is a rough guide (audit finding X163-F10 stays open).
  ([#1098](https://github.com/esbraun/cleverly-tmle/pull/1098))

## Changed

- Exact-time survival fits run at about a million rows: the Cox information is formed by blocks
  (one Newton step at 20,000 x 101 goes from 16 s to 0.3 s), nuisance fits run on threads with
  `n_jobs > 1`, and the continuous-time longitudinal walk streams row blocks. Results are bitwise
  identical across `n_jobs`. ([#992](https://github.com/esbraun/cleverly-tmle/pull/992),
  [#994](https://github.com/esbraun/cleverly-tmle/pull/994))
- Memory at scale: covariates are built and digested without whole copies, longitudinal nodes share
  one observed design, history designs are bounded at 1M rows, and the memory guards count
  pooled stacks, Deep LTMLE tokens, SurvivalDRTMLE and SurvivalCTMLE.
  ([#1022](https://github.com/esbraun/cleverly-tmle/pull/1022),
  [#1026](https://github.com/esbraun/cleverly-tmle/pull/1026),
  [#1086](https://github.com/esbraun/cleverly-tmle/pull/1086),
  [#1097](https://github.com/esbraun/cleverly-tmle/pull/1097),
  [#1130](https://github.com/esbraun/cleverly-tmle/pull/1130),
  [#1140](https://github.com/esbraun/cleverly-tmle/pull/1140),
  [#1141](https://github.com/esbraun/cleverly-tmle/pull/1141),
  [#1143](https://github.com/esbraun/cleverly-tmle/pull/1143),
  [#1144](https://github.com/esbraun/cleverly-tmle/pull/1144),
  [#1150](https://github.com/esbraun/cleverly-tmle/pull/1150))
- `rank_exposures` keeps one shared copy of the covariates and rebuilds a candidate's fit on each
  read of `ranking.fits`. The estimates are unchanged to the bit.
  ([#1114](https://github.com/esbraun/cleverly-tmle/pull/1114),
  [#1127](https://github.com/esbraun/cleverly-tmle/pull/1127))

## Fixed

These fixes come from the release audit of the shipped methods.

- Omitted-variable sensitivity limits now apply the same arm leverage correction as the
  estimate. With repeated sample splits, the correction includes variation between splits.
  At zero sensitivity the limits recover the estimate's interval.
  ([#1154](https://github.com/esbraun/cleverly-tmle/pull/1154))
- E-values for stratified point-treatment fits now resolve the stratum when called on
  the estimator result directly. ([#1154](https://github.com/esbraun/cleverly-tmle/pull/1154))

- Support labels: a fit now reads `experimental` when its targeting left score equations unsolved
  ([#1072](https://github.com/esbraun/cleverly-tmle/pull/1072),
  [#1105](https://github.com/esbraun/cleverly-tmle/pull/1105)), when a fixed `g_bounds` or
  `nuisance_bound` lies outside the studied range
  ([#1010](https://github.com/esbraun/cleverly-tmle/pull/1010),
  [#1060](https://github.com/esbraun/cleverly-tmle/pull/1060)), for two-phase fits with
  non-constant user weights ([#1102](https://github.com/esbraun/cleverly-tmle/pull/1102)), for the
  EP curve on an outcome type its study did not draw
  ([#1092](https://github.com/esbraun/cleverly-tmle/pull/1092)), for non-shift policies on
  shift-only rows ([#1044](https://github.com/esbraun/cleverly-tmle/pull/1044)), and for
  incremental tilts outside the measured range
  ([#1053](https://github.com/esbraun/cleverly-tmle/pull/1053)). Clustered in-sample `TMLE` keeps
  `supported` at 40 or more clusters ([#1099](https://github.com/esbraun/cleverly-tmle/pull/1099)).
- Continuous-dose fits: the dose-response fluctuation is weighted and the score-weight cap vanishes
  with n ([#1151](https://github.com/esbraun/cleverly-tmle/pull/1151)); continuous-dose MSM
  coefficients license no interval ([#1030](https://github.com/esbraun/cleverly-tmle/pull/1030));
  the stratified dose MSM Wald interval is licensed at n = 8,000
  ([#1122](https://github.com/esbraun/cleverly-tmle/pull/1122)).
- Mediation and controlled direct effects hold the intermediate at the named column value, and
  derived labels and the positivity warning are corrected.
  ([#1089](https://github.com/esbraun/cleverly-tmle/pull/1089),
  [#1095](https://github.com/esbraun/cleverly-tmle/pull/1095),
  [#1103](https://github.com/esbraun/cleverly-tmle/pull/1103))
- Structural nested means refuse unidentified or screened categorical blip features, and few-cluster
  blip bands no longer raise. ([#1090](https://github.com/esbraun/cleverly-tmle/pull/1090),
  [#1096](https://github.com/esbraun/cleverly-tmle/pull/1096))
- Survival: continuous-time hazards are fitted only up to the last target time; underflowed
  survivals are computed; a Cox fit at its maximum is flagged converged; SurvivalCTMLE counts its
  selection work in `planned_fits`; invalid continuous-time settings are refused.
  ([#981](https://github.com/esbraun/cleverly-tmle/pull/981),
  [#986](https://github.com/esbraun/cleverly-tmle/pull/986),
  [#989](https://github.com/esbraun/cleverly-tmle/pull/989),
  [#1082](https://github.com/esbraun/cleverly-tmle/pull/1082),
  [#1104](https://github.com/esbraun/cleverly-tmle/pull/1104),
  [#1133](https://github.com/esbraun/cleverly-tmle/pull/1133),
  [#1134](https://github.com/esbraun/cleverly-tmle/pull/1134),
  [#1135](https://github.com/esbraun/cleverly-tmle/pull/1135))
- Adaptive TMLE's cross-validated degrees of freedom read their within-fold deviations
  ([#1110](https://github.com/esbraun/cleverly-tmle/pull/1110)); fold-evaluated covariance matches
  the stored variance ([#1025](https://github.com/esbraun/cleverly-tmle/pull/1025)); a band over
  clustered estimates refuses without their cluster codes
  ([#1005](https://github.com/esbraun/cleverly-tmle/pull/1005)).
- Sensitivity: marginal-bound limits are licensed only up to the measured Gamma, and
  `tipping_gamma` searches the parameter's own null on a grid refined near crossings.
  ([#1039](https://github.com/esbraun/cleverly-tmle/pull/1039),
  [#1045](https://github.com/esbraun/cleverly-tmle/pull/1045),
  [#1061](https://github.com/esbraun/cleverly-tmle/pull/1061),
  [#1065](https://github.com/esbraun/cleverly-tmle/pull/1065),
  [#1049](https://github.com/esbraun/cleverly-tmle/pull/1049))
- Refutation: the case-control placebo is a null, a continuous negative control uses a regression
  learner, the reassignment check skips fits it cannot hold in memory, and generated-outcome tests
  state their measured false-fail rates.
  ([#1011](https://github.com/esbraun/cleverly-tmle/pull/1011),
  [#1058](https://github.com/esbraun/cleverly-tmle/pull/1058),
  [#1121](https://github.com/esbraun/cleverly-tmle/pull/1121),
  [#1129](https://github.com/esbraun/cleverly-tmle/pull/1129),
  [#1136](https://github.com/esbraun/cleverly-tmle/pull/1136))
- Two-class probabilities are read by label, and `SuperLearner` takes any two numeric labels; a
  dropped duplicate covariate is read through its twin.
  ([#1006](https://github.com/esbraun/cleverly-tmle/pull/1006),
  [#1007](https://github.com/esbraun/cleverly-tmle/pull/1007),
  [#1069](https://github.com/esbraun/cleverly-tmle/pull/1069),
  [#1147](https://github.com/esbraun/cleverly-tmle/pull/1147))
- Datasets: argument checks, exact two-decision cutoffs and capped shift truths.
  ([#1116](https://github.com/esbraun/cleverly-tmle/pull/1116))
- Many smaller refusal, message and summary corrections from the audit's minor findings.
  ([#1013](https://github.com/esbraun/cleverly-tmle/pull/1013),
  [#1015](https://github.com/esbraun/cleverly-tmle/pull/1015),
  [#1017](https://github.com/esbraun/cleverly-tmle/pull/1017),
  [#1018](https://github.com/esbraun/cleverly-tmle/pull/1018),
  [#1019](https://github.com/esbraun/cleverly-tmle/pull/1019),
  [#1031](https://github.com/esbraun/cleverly-tmle/pull/1031),
  [#1033](https://github.com/esbraun/cleverly-tmle/pull/1033),
  [#1036](https://github.com/esbraun/cleverly-tmle/pull/1036),
  [#1037](https://github.com/esbraun/cleverly-tmle/pull/1037),
  [#1041](https://github.com/esbraun/cleverly-tmle/pull/1041),
  [#1043](https://github.com/esbraun/cleverly-tmle/pull/1043),
  [#1047](https://github.com/esbraun/cleverly-tmle/pull/1047),
  [#1073](https://github.com/esbraun/cleverly-tmle/pull/1073),
  [#1101](https://github.com/esbraun/cleverly-tmle/pull/1101),
  [#1123](https://github.com/esbraun/cleverly-tmle/pull/1123),
  [#1146](https://github.com/esbraun/cleverly-tmle/pull/1146))

## Known limitations

- Some validation results still describe earlier inference rules. The
  [study ledger](https://github.com/esbraun/cleverly-tmle/blob/v0.2.11/tests/canonical/reruns-pending.md)
  identifies the affected records. The corresponding support labels and verdicts state
  which change each study still needs to evaluate.
- The arm leverage correction ships provisional: estimates below its floors are labelled
  experimental, and its registered validation (X151-F5) follows in 0.2.12. At few clusters
  (about 8 to 30) and in a few unclustered designs, the corrected intervals are conservative
  (wider than needed, SE up to 1.3x at 8 clusters).
  ([#1152](https://github.com/esbraun/cleverly-tmle/pull/1152))
- Some validation reruns for this release's interval changes are still running and will be
  registered after the release; their method-evidence pages read the records committed here.

## Packaging and compatibility

- Supports scikit-learn 1.10: logistic fits use `alpha`/`alphas` where the installed release has
  them. ([#1120](https://github.com/esbraun/cleverly-tmle/pull/1120),
  [#1124](https://github.com/esbraun/cleverly-tmle/pull/1124))

**Full diff:** [`v0.2.10...v0.2.11`](https://github.com/esbraun/cleverly-tmle/compare/v0.2.10...v0.2.11)

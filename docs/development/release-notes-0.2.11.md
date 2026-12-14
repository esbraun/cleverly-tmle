# cleverly 0.2.11

This release corrects clustered and sparse-arm intervals after the release audit, ships the
Deep LTMLE joint learner, the nested Riesz TMLE, blip projections of history-dependent effects
and incremental mediation effects, and extends learner checks and inverse-weight calibration
to more designs.

## Upgrade notes

- Results saved by an earlier release load with a `VersionMismatchWarning`, and the load does not
  migrate them. Fit each analysis again with this release.
- Clustered fits use [effective cluster counts](../technical-reference/inference.md#clusters)
  for support and inference. A rounded effective count below three triggers
  `no_cluster_variance_plugin` and withholds the interval. Below 40, the marginal cluster
  reference uses Student $t$ with $\max(K_{df}-2,1)$ degrees of freedom before any leverage
  cap. Even with equal cluster sizes, a treatment concentrated in a few clusters can lower
  the effective count.
  ([#1152](https://github.com/esbraun/cleverly-tmle/pull/1152))
- Point-treatment `TMLE` corrects the influence-curve variance of arm means, contrasts, ATT
  and ATC for [arm leverage](../technical-reference/inference.md#arm-leverage-correction).
  For an unclustered arm mean with arm-variance count $c$, the factor is
  $1+2/\max(c,1.01)$. The correction also caps the degrees of freedom. Clustered fits use
  cluster-level weights for the variance factor, with an extra allowance when treatment
  varies within clusters. A cluster jackknife or a replicate variance takes only the cap.
  ([#1152](https://github.com/esbraun/cleverly-tmle/pull/1152))
- Below an effective arm count of 160 in sample or 20 with cross-fitting, the interval
  reads `experimental` with status `sparse_arm_plugin`. For cross-fitted ATT and ATC the
  floor is 40 on the pooled count. `to_frame()` gains `leverage_multiplier`, `leverage_df`
  and `arm_count` on corrected estimates.
  ([#1152](https://github.com/esbraun/cleverly-tmle/pull/1152))
- The cross-fitted `LTMLE` floor moves to 5 effective clusters for the always-treat versus
  never-treat contrast (from 4) and its two arm means (from 9). ([#1152](https://github.com/esbraun/cleverly-tmle/pull/1152))
- `LTMLE`, `SDR` and the other longitudinal fits default to `g_bounds="auto"`, which resolves to
  `(min(0.01, 5/(sqrt(n) log n)), 1)` with `n` the Kish effective size of the panel. Up to an
  effective size of 3,702 this equals the old default `(0.01, 1)`. At larger integer sizes
  the lower bound shrinks. Pass `g_bounds=(0.01, 1)` to keep the old bound.
  ([#1148](https://github.com/esbraun/cleverly-tmle/pull/1148))
- Outside an MSM, `LTMLE` and `SDR` withhold the interval with status
  `truncated_cumulative_plugin` if the bound clips more than 5% of a scored node's rows.
  Under `"auto"` they also withhold it when the cumulative probability falls below 0.01
  and a few rows carry the influence curve. `SurvivalDRTMLE` and `SurvivalCTMLE` do not
  use this status.
  ([#1148](https://github.com/esbraun/cleverly-tmle/pull/1148))
- With fewer than 11 splits, `StructuralNestedMean` raises `MethodConfigurationError` if a
  cross-fitted split realizes two to four folds. This also applies to frozen-fold refits,
  except for subset and clustered-resample refutations. The pilot found undercoverage on one split.
  At n = 500 a 2-fold fit covered 0.942 (GLM) and 0.931 (spline), where a 10-fold fit covered 0.951
  and 0.948. Pass `n_folds >= 5` with at least five clusters, `repeats >= 11`, or `n_folds=1`.
  ([#1142](https://github.com/esbraun/cleverly-tmle/pull/1142))
- `StructuralNestedMeanResult.folds` and `.fitted_learners` are properties now, read from
  `result.repeats[0]`, and refuse on a fit of more than one split. The refit's `frozen_folds=` and
  `frozen_seeds=` take one entry per split. `config.fit_seed` is `None` on a repeated fit.
  ([#1142](https://github.com/esbraun/cleverly-tmle/pull/1142))
- `StructuralNestedMean` refuses a discrete node whose least-informed cell contrast holds fewer than
  5 rows' worth of information (`CELL_INFORMATION_FLOOR`). Such a cell used to report an interval
  that covered far less often than stated. ([#1138](https://github.com/esbraun/cleverly-tmle/pull/1138))
- If you select results by support row, use `G47.three_node` for a three-node
  learned regimen. The old key `G66` now names the blip projection family.
  ([#1106](https://github.com/esbraun/cleverly-tmle/pull/1106))
- Building a request now rejects one-item contrasts, empty requests and repeated
  policy names. A categorical treatment policy must map levels to levels before
  any learner is fit.
  ([#1034](https://github.com/esbraun/cleverly-tmle/pull/1034))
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
  sequential means with the recursion's by held-out risk. Row `G68` supports a cross-fitted
  stack with Wald intervals on censored survival data with five binary treatment nodes
  and a static plan or known rule. The study measured always and never treat at n = 2,000.
  For always-treat risks, standard errors were about 5 to 6% above the empirical SD.
  ([#1016](https://github.com/esbraun/cleverly-tmle/pull/1016),
  [#1145](https://github.com/esbraun/cleverly-tmle/pull/1145))
- `method="riesz_tmle"` targets each stage with its Riesz representer, for a point arm mean, ATE,
  risk ratio, odds ratio, arm mean with the outcome missing at random, modified treatment policy,
  and regimen mean or contrast. The representer is analytic (`AnalyticRepresenter()`) or learned
  directly without a treatment model (`DirectRiesz()`, the default).
  ([#973](https://github.com/esbraun/cleverly-tmle/pull/973))
- `BlipProjection` estimates the weighted least-squares projection of each declared node's blip on
  declared features of its history by a two-stage TMLE, with censoring before the node and survival,
  competing-risk and repeated outcomes. The registered `blip-projection` study supports the
  `G66.end_of_study.*` and `G66.pre_node_censoring.*` rows and `G66.survival`.
  ([#974](https://github.com/esbraun/cleverly-tmle/pull/974))
- `MediationTMLE(functional="incremental")`, reached through `IncrementalMediation`, estimates the
  incremental (IPSI) direct and indirect effects of Hejazi, Rudolph, van der Laan and Díaz (2023)
  for a binary treatment. A cross-fitted two-arm fit of a binary outcome reads `supported`.
  ([#983](https://github.com/esbraun/cleverly-tmle/pull/983))
- [Survey replicate weights](../technical-reference/replicate-weights.md#longitudinal-and-survival-fits)
  (`replicates=`) estimate the variance for the same weighted target $\Psi(P_w)$. Row `G67`
  supports in-sample `LTMLE` with fixed weights, two binary treatment nodes, static regimens,
  no censoring and a binary end-of-study outcome. Linearized and refitted BRR and JKn start
  at 15 design degrees of freedom. The Python study measured 31, and the R comparison is
  pending. `SDR`, `IPSI` and survival fits with replicates read `experimental`.
  ([#979](https://github.com/esbraun/cleverly-tmle/pull/979))
- Longitudinal data containers now encode text and categorical covariates.
  ([#1014](https://github.com/esbraun/cleverly-tmle/pull/1014))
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
- With `keep_learners=True`, two-phase fits retain both passes, including the sampling
  model. The first pass's nuisances carry the scope `"first-pass"`.
  ([#1024](https://github.com/esbraun/cleverly-tmle/pull/1024))
- `cleverly.validation.inverse_weight_calibration()` and the `weight_calibration` reading of
  `nuisance_models()` test whether inverse weights are calibrated within groups of the fitted
  score. `covariate_balance` gives weighted standardized mean differences a null band
  and p-value where a reference is available. These diagnostics cover point
  fits ([#998](https://github.com/esbraun/cleverly-tmle/pull/998)), fits over time
  ([#1003](https://github.com/esbraun/cleverly-tmle/pull/1003)), the remaining families
  ([#1118](https://github.com/esbraun/cleverly-tmle/pull/1118)) and replicate-weight,
  case-control and two-phase designs ([#1128](https://github.com/esbraun/cleverly-tmle/pull/1128)).
- Longitudinal support diagnostics report `share_at_risk_below_bound`. A warning
  flags low probabilities among units still at risk.
  ([#1009](https://github.com/esbraun/cleverly-tmle/pull/1009))
- `nuisance_models()` on a `ContinuousSurvivalTMLE` fit reports a censored probability integral
  transform of the survival and censoring curves, and `cleverly.plotting.calibration()` draws it.
  ([#991](https://github.com/esbraun/cleverly-tmle/pull/991))
- Clustered point-treatment fits now use estimand-specific floors (`POINT_ESTIMAND_FLOORS`).
  The ATE floor rises to 9 effective clusters for in-sample and stacked TMLE and cross-fitted
  `DRTMLE` with a known mechanism. The in-sample and stacked TMLE arm-mean floor rises to 15.
  ([#1001](https://github.com/esbraun/cleverly-tmle/pull/1001))

### Runtime and cost

- `threads_per_fit=` on `Runtime` and every estimator with `n_jobs` caps each fit's BLAS, OpenMP
  and torch threads. Under the default `None`, `ContinuousSurvivalTMLE` divides available
  CPUs by `n_jobs` for concurrent nuisance fits.
  ([#1057](https://github.com/esbraun/cleverly-tmle/pull/1057))
- `covariate_balance` counts the work in each redraw when choosing the default number of
  draws. Balance checks over time use less memory when processing many strata.
  ([#1046](https://github.com/esbraun/cleverly-tmle/pull/1046),
  [#1068](https://github.com/esbraun/cleverly-tmle/pull/1068))
- `planned_fits` lists unpriced default learners in `unpriced_members`. The cost model failed
  its holdout check. `default_core_hours` returns `None`, and learner time cannot trigger
  the one-hour `CostWarning`. Audit finding X163-F10 remains open.
  ([#1098](https://github.com/esbraun/cleverly-tmle/pull/1098))

### Documentation

- The method and capability tables group choices by data shape and link each row to its guide.
  ([#970](https://github.com/esbraun/cleverly-tmle/pull/970))

## Changed

- Direct Riesz fits warn about extreme learned weights. Custom tuning or a declared
  sieve reads `experimental`. A dictionary wider than 4,096 columns is refused before
  fitting any learner. `planned_fits` checks the dictionary size too.
  ([#1035](https://github.com/esbraun/cleverly-tmle/pull/1035),
  [#1050](https://github.com/esbraun/cleverly-tmle/pull/1050),
  [#1054](https://github.com/esbraun/cleverly-tmle/pull/1054),
  [#1055](https://github.com/esbraun/cleverly-tmle/pull/1055))
- Exact-time survival fits run at about a million rows: the Cox information is formed by blocks
  (one Newton step at 20,000 x 101 goes from 16 s to 0.3 s), nuisance fits run on threads with
  `n_jobs > 1`, and the continuous-time longitudinal walk streams row blocks. With an integer
  `threads_per_fit`, `ContinuousSurvivalTMLE` results are bitwise identical across `n_jobs`.
  ([#992](https://github.com/esbraun/cleverly-tmle/pull/992),
  [#994](https://github.com/esbraun/cleverly-tmle/pull/994))
- Memory at scale: covariates are built and digested without whole copies, longitudinal nodes share
  one observed design, history designs are bounded at 1M rows, and the memory guards count
  pooled stacks, Deep LTMLE tokens, SurvivalDRTMLE and SurvivalCTMLE.
  ([#1021](https://github.com/esbraun/cleverly-tmle/pull/1021),
  [#1022](https://github.com/esbraun/cleverly-tmle/pull/1022),
  [#1026](https://github.com/esbraun/cleverly-tmle/pull/1026),
  [#1085](https://github.com/esbraun/cleverly-tmle/pull/1085),
  [#1086](https://github.com/esbraun/cleverly-tmle/pull/1086),
  [#1094](https://github.com/esbraun/cleverly-tmle/pull/1094),
  [#1097](https://github.com/esbraun/cleverly-tmle/pull/1097),
  [#1130](https://github.com/esbraun/cleverly-tmle/pull/1130),
  [#1140](https://github.com/esbraun/cleverly-tmle/pull/1140),
  [#1141](https://github.com/esbraun/cleverly-tmle/pull/1141),
  [#1143](https://github.com/esbraun/cleverly-tmle/pull/1143),
  [#1144](https://github.com/esbraun/cleverly-tmle/pull/1144),
  [#1149](https://github.com/esbraun/cleverly-tmle/pull/1149),
  [#1150](https://github.com/esbraun/cleverly-tmle/pull/1150))
- `rank_exposures` keeps one shared copy of the covariates and rebuilds a candidate's fit on each
  read of `ranking.fits`. The estimates are unchanged to the bit.
  ([#1114](https://github.com/esbraun/cleverly-tmle/pull/1114),
  [#1127](https://github.com/esbraun/cleverly-tmle/pull/1127))

## Fixed

These fixes come from the release audit of the shipped methods.

- Omitted-variable sensitivity limits now apply the same arm leverage correction as the
  estimate. With repeated sample splits, the correction includes variation between splits.
  At zero strength, the limits use the estimate's one-sided interval rule. For example,
  two 97.5% one-sided limits recover the usual two-sided 95% interval on a single split.
  ([#1154](https://github.com/esbraun/cleverly-tmle/pull/1154))
- E-values for stratified point-treatment fits now resolve the stratum when called on
  the estimator result directly. ([#1154](https://github.com/esbraun/cleverly-tmle/pull/1154))
- A direct Riesz stage now uses the same inner folds for every member, so changing
  the order of the policies leaves the split unchanged.
  ([#1052](https://github.com/esbraun/cleverly-tmle/pull/1052))
- `ATMLE` uses a fallback solver when its lasso stalls on nearly duplicate columns.
  It checks the optimality conditions before accepting the fit.
  ([#980](https://github.com/esbraun/cleverly-tmle/pull/980))
- Exact binomial limits now check beta quantiles against the cumulative distribution
  and try a bracketed solution when the probabilities disagree.
  ([#995](https://github.com/esbraun/cleverly-tmle/pull/995))
- Longitudinal bootstrap fits preserve the step rules. Fits with `ratio_trim` use
  the full refit.
  ([#1093](https://github.com/esbraun/cleverly-tmle/pull/1093))
- `Stochastic` reads treatment probabilities in a labelled data frame by column
  name, so reordering columns preserves the intervention.
  ([#1056](https://github.com/esbraun/cleverly-tmle/pull/1056))
- Replaying a frozen learned rule on different data now raises an error.
  ([#1091](https://github.com/esbraun/cleverly-tmle/pull/1091))
- The short refit for an omitted-variable benchmark retains the target stratum.
  A stratum-specific benchmark refuses the covariate that defines that stratum.
  ([#1028](https://github.com/esbraun/cleverly-tmle/pull/1028))
- A fit now reads `experimental` when targeting leaves score equations unsolved
  ([#1072](https://github.com/esbraun/cleverly-tmle/pull/1072),
  [#1105](https://github.com/esbraun/cleverly-tmle/pull/1105)) or when a fixed `g_bounds` or
  `nuisance_bound` lies outside the studied range
  ([#1010](https://github.com/esbraun/cleverly-tmle/pull/1010),
  [#1060](https://github.com/esbraun/cleverly-tmle/pull/1060)).
- Two-phase fits with non-constant user weights now read `experimental`
  ([#1023](https://github.com/esbraun/cleverly-tmle/pull/1023),
  [#1102](https://github.com/esbraun/cleverly-tmle/pull/1102))
- EP curves read `experimental` on an outcome type their study did not draw or
  with a sieve schedule outside the measured rule (`measured_schedule`).
  ([#1027](https://github.com/esbraun/cleverly-tmle/pull/1027),
  [#1040](https://github.com/esbraun/cleverly-tmle/pull/1040),
  [#1092](https://github.com/esbraun/cleverly-tmle/pull/1092))
- Non-shift policies on shift-only rows and incremental tilts outside the measured
  range now read `experimental`.
  ([#1044](https://github.com/esbraun/cleverly-tmle/pull/1044),
  [#1053](https://github.com/esbraun/cleverly-tmle/pull/1053))
- Row `T12` extends support for clustered in-sample `TMLE` to 40 or more effective clusters.
  The study used unweighted data, binary outcomes, an estimated parametric propensity and
  clusters of at most 18 rows. It predates the new cluster rule.
  ([#1099](https://github.com/esbraun/cleverly-tmle/pull/1099)).
- Continuous-dose fits use a weighted dose-response fluctuation and a score-weight cap
  that vanishes with sample size. The default support floor is 60 on both the node Kish
  count and the number of rows in the dose window
  ([#1151](https://github.com/esbraun/cleverly-tmle/pull/1151)).
  After the initial restriction on continuous-dose MSM intervals
  ([#1030](https://github.com/esbraun/cleverly-tmle/pull/1030)), the stratified dose MSM
  study calibrated Wald intervals at n = 8,000 for the identity and logit links
  ([#1122](https://github.com/esbraun/cleverly-tmle/pull/1122)).
- Mediation and controlled direct effects hold the intermediate at the named column value, and
  derived labels and the positivity warning are corrected.
  ([#1089](https://github.com/esbraun/cleverly-tmle/pull/1089),
  [#1095](https://github.com/esbraun/cleverly-tmle/pull/1095),
  [#1103](https://github.com/esbraun/cleverly-tmle/pull/1103))
- Structural nested means refuse unidentified or screened categorical blip features, and few-cluster
  blip bands no longer raise. ([#1090](https://github.com/esbraun/cleverly-tmle/pull/1090),
  [#1096](https://github.com/esbraun/cleverly-tmle/pull/1096))
- A retry in the continuous-time survival walk keeps an already accepted pair
  at its fitted values.
  ([#996](https://github.com/esbraun/cleverly-tmle/pull/996))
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
  [#1129](https://github.com/esbraun/cleverly-tmle/pull/1129)))
- `RefutationCheckpoint` can now resume the default tests draw by draw. The report
  identifies the z statistic obtained by inverting an interval.
  ([#1136](https://github.com/esbraun/cleverly-tmle/pull/1136))
- The g-formula gives `SuperLearner` the classification task for class models
  when no task was set explicitly.
  ([#1084](https://github.com/esbraun/cleverly-tmle/pull/1084))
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
  [#1032](https://github.com/esbraun/cleverly-tmle/pull/1032),
  [#1033](https://github.com/esbraun/cleverly-tmle/pull/1033),
  [#1036](https://github.com/esbraun/cleverly-tmle/pull/1036),
  [#1037](https://github.com/esbraun/cleverly-tmle/pull/1037),
  [#1041](https://github.com/esbraun/cleverly-tmle/pull/1041),
  [#1043](https://github.com/esbraun/cleverly-tmle/pull/1043),
  [#1047](https://github.com/esbraun/cleverly-tmle/pull/1047),
  [#1048](https://github.com/esbraun/cleverly-tmle/pull/1048),
  [#1073](https://github.com/esbraun/cleverly-tmle/pull/1073),
  [#1101](https://github.com/esbraun/cleverly-tmle/pull/1101),
  [#1123](https://github.com/esbraun/cleverly-tmle/pull/1123),
  [#1146](https://github.com/esbraun/cleverly-tmle/pull/1146))

## Known limitations

- Some validation results still describe earlier inference rules. The
  [study ledger](https://github.com/esbraun/cleverly-tmle/blob/v0.2.11/tests/canonical/reruns-pending.md)
  identifies the affected records. The corresponding support labels and verdicts state
  which change each study still needs to evaluate.
  ([#1154](https://github.com/esbraun/cleverly-tmle/pull/1154))
- The arm leverage correction ships provisional: estimates below its floors are labelled
  experimental, and its registered validation (X151-F5) follows in 0.2.12. At few clusters
  (about 8 to 30) and in a few unclustered designs, the corrected intervals are conservative
  (wider than needed, SE up to 1.3x at 8 clusters).
  ([#1152](https://github.com/esbraun/cleverly-tmle/pull/1152))

## Packaging and compatibility

- The `study` extra installs CatBoost for the blip projection study. Fitting
  `BlipProjection` does not require that extra.
  ([#974](https://github.com/esbraun/cleverly-tmle/pull/974))
- Supports scikit-learn 1.10: logistic fits use `alpha`/`alphas` where the installed release has
  them. ([#1120](https://github.com/esbraun/cleverly-tmle/pull/1120),
  [#1124](https://github.com/esbraun/cleverly-tmle/pull/1124))

**Full diff:** [`v0.2.10...v0.2.11`](https://github.com/esbraun/cleverly-tmle/compare/v0.2.10...v0.2.11)

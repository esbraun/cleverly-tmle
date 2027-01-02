# Stacked point-treatment CV-TMLE at five folds

**Recorded before.** The run predates the interval for attributable risk or fraction that accounts for shared observations. Point estimates stand. Wider limits preserve coverage floors on the same fits. Other interval checks describe the recorded run. See the [ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md).
This run also predates the [binary PAF correction](../policy-ratio-interval.md) in X424.
The change leaves bias fixed. No evidence suggests a shift as large as the acceptance margin.

This run predates X433. The [independent interval](../inference.md#independent-attributable-intervals)
can widen for binary attributable effects when a group has no observed
followers. Points and curves stay fixed, with no evidence of a change in verdict.

This study validates `cleverly`'s default point-treatment TMLE when one split has five folds. The
[ten-fold study](stacked-point-treatment-cv-tmle.md) measured the same construction at the default
`n_folds=10`, and a support label covers only the fold counts a study measured and larger ones
([the fold count in the support label](../cv-tmle.md#the-fold-count-in-the-support-label)). With
five folds each nuisance model trains on 80% of the rows instead of 90%.

The study repeats the ten-fold study's laws, exact truths, learners, margins and property families,
except its fold-policy family, which reports and gates nothing. It adds the joint band of the
[default band study](default-simultaneous-bands.md) at five folds. Every sample comes from a new
seed, and the replication counts were set before the run so that a correct method passes every gate
together with probability at least 0.90. Every gate passes.

No canonical implementation is compared. The ten-fold study compares the same construction with R
`tmle3` on identical folds. This study measures bias, coverage and standard errors against known
truth.

## What was fitted

| setting | value |
| --- | --- |
| construction | stacked update, whole-sample plug-in evaluation (Levy, 2018) |
| folds | one unstratified split of five folds, drawn by the estimator. The study stops on any other realized split |
| nuisance learners | unpenalized GLMs; the overfitting family uses a fully grown regression tree |
| propensity bounds | 0.025 to 0.975; the band cells keep the default `g_bounds="auto"`. Neither bound is reached on the binary law |
| continuous outcome | a proportion, with `q_bounds` of 0 to 1 declared |
| intervals | pointwise 95% Wald; the band cells use the default 95% simultaneous band |
| estimands | binary outcome: ten, with the risk ratio and odds ratio. Continuous outcome: seven |

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| binary-outcome law | `atc` | average effect on the untreated | `cleverly` stacked CV-TMLE at five folds | -0.000662 to 0.0018 | 0.9567 | 1.0426 | pass |
| binary-outcome law | `ate` | average treatment effect | `cleverly` stacked CV-TMLE at five folds | -0.000772 to 0.0016 | 0.9573 | 1.0356 | pass |
| binary-outcome law | `att` | average effect on the treated | `cleverly` stacked CV-TMLE at five folds | -0.000965 to 0.0015 | 0.9583 | 1.0375 | pass |
| binary-outcome law | `ey0` | counterfactual mean under no treatment | `cleverly` stacked CV-TMLE at five folds | -0.000805 to 0.000961 | 0.9555 | 1.0225 | pass |
| binary-outcome law | `ey1` | counterfactual mean under treatment | `cleverly` stacked CV-TMLE at five folds | -0.000389 to 0.0014 | 0.9615 | 1.0266 | pass |
| binary-outcome law | `ey_obs` | observed outcome mean under the natural course | `cleverly` stacked CV-TMLE at five folds | -0.000412 to 0.000879 | 0.9490 | 0.9960 | pass |
| binary-outcome law | `or` | marginal odds ratio, reported on the log scale | `cleverly` stacked CV-TMLE at five folds | -0.0017 to 0.0082 | 0.9570 | 1.0354 | pass |
| binary-outcome law | `paf` | population attributable fraction | `cleverly` stacked CV-TMLE at five folds | -0.000970 to 0.0018 | 0.9627 | 1.0343 | pass |
| binary-outcome law | `par` | population attributable risk | `cleverly` stacked CV-TMLE at five folds | -0.000481 to 0.000792 | 0.9595 | 1.0336 | pass |
| binary-outcome law | `rr` | marginal risk ratio, reported on the log scale | `cleverly` stacked CV-TMLE at five folds | -0.0011 to 0.0043 | 0.9607 | 1.0328 | pass |
| bounded continuous-outcome law with effect modification | `atc` | average effect on the untreated | `cleverly` stacked CV-TMLE at five folds | -0.000345 to 0.000221 | 0.9565 | 1.0318 | pass |
| bounded continuous-outcome law with effect modification | `ate` | average treatment effect | `cleverly` stacked CV-TMLE at five folds | -0.000357 to 0.000171 | 0.9640 | 1.0393 | pass |
| bounded continuous-outcome law with effect modification | `att` | average effect on the treated | `cleverly` stacked CV-TMLE at five folds | -0.000323 to 0.000251 | 0.9563 | 1.0107 | pass |
| bounded continuous-outcome law with effect modification | `ey0` | counterfactual mean under no treatment | `cleverly` stacked CV-TMLE at five folds | -0.000360 to 0.000218 | 0.9545 | 0.9963 | pass |
| bounded continuous-outcome law with effect modification | `ey1` | counterfactual mean under treatment | `cleverly` stacked CV-TMLE at five folds | -0.000498 to 0.000170 | 0.9547 | 1.0143 | pass |
| bounded continuous-outcome law with effect modification | `ey_obs` | observed outcome mean under the natural course | `cleverly` stacked CV-TMLE at five folds | -0.000475 to 0.000165 | 0.9443 | 0.9917 | pass |
| bounded continuous-outcome law with effect modification | `par` | population attributable risk | `cleverly` stacked CV-TMLE at five folds | -0.000268 to 0.000100 | 0.9535 | 1.0006 | pass |
<!-- /generated -->

## Repeated-sampling properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `crossfit_overfitting` | `in_sample_control` | control | the same flexible learner fitted in sample, with no cross-fitting | SE ratio must fall below the overfitting ceiling | SE ratio 0.4463 to 0.4728 | pass |
| `crossfit_overfitting` | `stacked_cvtmle` | positive | stacked CV-TMLE with a flexible learner | SE ratio clears the overfitting floor and stays inside the sanity band | SE ratio 0.9595 to 1.0153 | pass |
| `double_robustness` | `both_correct` | positive | both the outcome regression and the treatment mechanism are correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.000483 to 0.000440, margin 0.0028, SE ratio 1.0195 | pass |
| `double_robustness` | `both_wrong` | control | both nuisances are misspecified | bias interval must fall entirely outside the margin, with the reported standard error still on the scale of the empirical spread | bias -0.0357 to -0.0344, margin 0.0039, SE ratio 1.0158 | pass |
| `double_robustness` | `outcome_correct` | positive | only the outcome regression is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.000553 to 0.000330, margin 0.0027, SE ratio 1.0210 | pass |
| `double_robustness` | `treatment_correct` | positive | only the treatment mechanism is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.000555 to 0.000238, margin 0.0024, SE ratio 1.0240 | pass |
| `interval_calibration` | `correctly_specified` | positive | both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9461 to 0.9572, SE ratio 0.9847 to 1.0204 | pass |
| `power` | `alternative` | positive | the same test applied to a law with a real effect | rejection lower bound clears the minimum power | rejection 1, 0.9987 to 1 | pass |
| `root_n_and_efficiency` | `n_2000` | positive | bias, coverage and SE calibration at n = 2,000 | bias inside the margin, coverage clears the floor, SE ratio inside the sanity band | bias -0.000045, coverage 0.9324 to 0.9516, SE ratio 0.9812 | pass |
| `root_n_and_efficiency` | `n_500` | positive | bias, coverage and SE calibration at n = 500 | bias inside the margin, coverage clears the floor, SE ratio inside the band | bias 0.000330, coverage 0.9440 to 0.9614, SE ratio 1.0135 | pass |
| `root_n_and_efficiency` | `n_8000` | positive | bias, coverage and SE calibration at n = 8,000 | bias inside the margin, coverage clears the floor, SE ratio inside the sanity band | bias -0.000026, coverage 0.9415 to 0.9594, SE ratio 0.9994 | pass |
| `root_n_rate` | `empirical_sd` | positive | log empirical spread of the estimates regressed on log n across three sizes | slope interval inside the root-n band and excluding -1/4 | slope -0.5162 to -0.4857 | pass |
| `root_n_rate` | `reported_se` | positive | the same regression applied to the mean reported standard error | slope interval inside the root-n band and excluding -1/4 | slope -0.5063 to -0.5052 | pass |
| `simultaneous_coverage` | `default_fit__pointwise_joint_control` | control | the shipped TMLE() defaults on the binary law: the pointwise 95% intervals of the same fits, read jointly | joint coverage upper endpoint must fall below the nominal rate | joint coverage 0.8609 to 0.8832 | pass |
| `simultaneous_coverage` | `default_fit__simultaneous_band` | positive | the shipped TMLE() defaults on the binary law: the max-t multiplier band over every estimand the law reports, from the same-row centered influence curves | joint coverage interval inside the calibration coverage band | joint coverage 0.9398 to 0.9548 | pass |
| `type_i_error` | `sharp_null` | positive | a confounded law whose true contrast is exactly zero | one-sided rejection bound stays under the declared type-I ceiling | rejection 0.0455, 0.0374 to 0.0547 | pass |
<!-- /generated -->

The `double_robustness`, `root_n_and_efficiency`, `interval_calibration`, `type_i_error` and
`power` cells sample the bounded laws of the [ten-fold
study](stacked-point-treatment-cv-tmle.md#theory-properties), at that study's sample sizes.

The `crossfit_overfitting` pair fits one overgrown tree out of fold and in sample. The in-sample
standard error is less than half the sampling spread, and five-fold predictions restore it.

The `simultaneous_coverage` pair reads the seven estimates that the default binary fit reports
(`ate`, `att`, `atc`, `ey1`, `ey0`, `rr` and `or`). The band covers all seven together at the
nominal rate. Seven pointwise intervals read together, the control, do not.

## Measured values and declared margins

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 4000 | primary replications |
| `n` | 1000 | nominal observations per replication |
| `independent_tests_passed` | 17 | truth tests passing |
| `independent_tests_total` | 17 | truth tests reported |
| `property_cells_passed` | 16 | property cells passing |
| `property_cells_total` | 16 | property cells reported |
| `max_standardized_bias` | 0.0266 | largest primary standardized bias |
| `min_coverage` | 0.9443 | lowest primary coverage |
| `properties[double_robustness/outcome_correct]:bias` | -0.000112 | bias with only the outcome nuisance correct |
| `properties[double_robustness/treatment_correct]:bias` | -0.000158 | bias with only the treatment nuisance correct |
| `properties[double_robustness/both_wrong]:bias` | -0.0350 | both-wrong negative control |
| `properties[root_n_rate/empirical_sd]:slope` | -0.5007 | fitted log-log sampling-spread rate |
| `properties[root_n_rate/empirical_sd]:slope_ci_lower` | -0.5162 | its 99% lower endpoint |
| `properties[root_n_rate/empirical_sd]:slope_ci_upper` | -0.4857 | its 99% upper endpoint |
| `properties[root_n_rate/reported_se]:slope` | -0.5057 | fitted reported-SE rate |
| `properties[interval_calibration/correctly_specified]:se_ratio` | 1.0022 | SE calibration where both nuisances are correct |
| `properties[interval_calibration/correctly_specified]:se_ratio_ci_lower` | 0.9847 | its 99% lower endpoint, against a band of 0.93--1.07 |
| `properties[interval_calibration/correctly_specified]:se_ratio_ci_upper` | 1.0204 | its 99% upper endpoint |
| `properties[interval_calibration/correctly_specified]:coverage` | 0.9519 | coverage of the same cell |
| `properties[type_i_error/sharp_null]:rejection_rate` | 0.0455 | rejection under the confounded sharp null |
| `properties[type_i_error/sharp_null]:rejection_ci_upper` | 0.0547 | its 99% upper endpoint, against 0.10 |
| `properties[power/alternative]:rejection_rate` | 1 | rejection under the positive control |
| `properties[crossfit_overfitting/stacked_cvtmle]:coverage` | 0.9403 | coverage with cross-fitted tree predictions |
| `properties[crossfit_overfitting/stacked_cvtmle]:se_ratio` | 0.9869 | SE calibration with cross-fitting |
| `properties[crossfit_overfitting/in_sample_control]:coverage` | 0.5232 | coverage with the deliberately in-sample tree |
| `properties[crossfit_overfitting/in_sample_control]:se_ratio` | 0.4594 | SE calibration of that control |
| `properties[crossfit_overfitting/stacked_cvtmle]:coverage_gain_ci_lower` | 0.3965 | paired 99% lower bound for coverage gained over the control |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval below |
| `margin:alpha` | 0.0500 | nominal size of the estimator's own intervals |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:coverage_floor` | 0.9000 | validity floor the exact coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations. No cell of this study reads it |
| `margin:coverage_noninferiority` | -0.0250 | smallest coverage difference the one-sided lower bound may reach. No cell of this study reads it |
| `margin:rmse_noninferiority` | 1.1000 | largest RMSE ratio the one-sided upper bound may reach. No cell of this study reads it |
| `margin:calibration_noninferiority` | 0.0500 | largest excess SE-calibration error the upper bound may reach. No cell of this study reads it |
| `margin:root_n_slope` | -0.5000 | the contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | the slower rate the interval must exclude |
| `margin:type_i_ceiling` | 0.1000 | largest size the one-sided type-I bound may establish |
| `margin:minimum_power` | 0.8000 | rejection lower bound the power control must clear |
| `margin:subject_failure_bound` | 0.0100 | the `cleverly` failed-fit bound of the committed run |
| `margin:subject_failures_allowed` | 40 | failed `cleverly` primary fits per cell that bound allows |
| `margin:union_model_se_lower` | 0.1000 | union-model SE-ratio screen, lower limit |
| `margin:union_model_se_upper` | 10 | union-model SE-ratio screen, upper limit |
| `margin:overfit_se_floor` | 0.8500 | SE ratio the cross-fit arm must restore |
| `margin:overfit_control_ceiling` | 0.7500 | ceiling the in-sample control's upper bound must stay below |
| `margin:overfit_coverage_gain` | 0.1500 | coverage cross-fitting must buy over the in-sample control |

## Limits

| limit | what it means for use |
| --- | --- |
| standard errors slightly large for some estimates | at n = 1,000 the standard errors of every binary effect and ratio, and of the continuous ATE and ATC, are 3% to 4% larger than the sampling spread, so those intervals are a little wide |
| the tree cells gate the standard error, not the bias | the cross-fitted tree estimate has a standardized bias of -0.29, as at ten folds. The pair shows that cross-fitting repairs the standard error of an overfit learner. It does not show that such a learner is accurate |
| GLM learners elsewhere | the study does not measure the interval with flexible learners or a learner library |
| independent, complete rows and a binary treatment | no clusters, weights, missing outcomes or more than two arms |
| one five-fold split | no repeated splits, fold evaluation or fold targeting. A single split of two to four folds is refused ([what is refused](../cv-tmle.md#one-split-of-two-folds)) |
| a continuous outcome needs a known range | every continuous cell draws a proportion and declares its range |
| no comparator | the comparison with R `tmle3` is at ten folds |

## Reproduction

The [fixture README](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/five_fold_cvtmle/README.md)
gives the smoke and full commands. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/five_fold_cvtmle/manifest.json)
records the configuration and every result-determining module.

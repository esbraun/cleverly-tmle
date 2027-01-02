# Ordinary multi-arm point-treatment TMLE

This study validates ordinary, non-cross-fitted TMLE for a labelled three-arm treatment.
The canonical comparison uses R [`tmle3`](https://github.com/tlverse/tmle3) at pinned commit
`ed72f8a`. Both implementations receive identical draws, fit the same intercept-only outcome
regression, and use correctly specified multinomial-logistic treatment mechanisms. This nuisance
pair makes the fluctuation load-bearing while retaining consistency through the treatment model.

The binary-outcome law deliberately orders source labels differently from the estimator's
sorted internal codes. It has practical overlap under the declared propensity bounds and
reports every arm mean plus two ATEs, risk ratios, and odds ratios against the `high` arm.

The study was rerun at release 0.2.12, which reads the variance at a calibrated propensity. Every
point estimate is unchanged. Four of the nine `cleverly` estimates now fail the SE-ratio screen: their
SE ratios are 1.119 to 1.126, and their 99% intervals end at 1.200 to 1.203 against the limit of 1.2.
Their coverage is 0.966 to 0.971, so the intervals are too wide and not too short.

Most of that width is common to both implementations: R `tmle3` reads 1.093 to 1.098 on the same
contrasts and samples. The calibration adds about 2 percent. The [red-cell ledger](red-cells.md) keeps
the four failures visible as an accepted limit of the calibrated variance (X315). A named
exception covers only these four rows, so the study stays `gated`.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| three-arm binary-outcome law | `ate[low vs high]` | difference in counterfactual means, low versus high | `cleverly` ordinary multi-arm TMLE | -0.0019 to 0.0035 | 0.9750 | 1.1124 | pass |
| three-arm binary-outcome law | `ate[low vs high]` | difference in counterfactual means, low versus high | R `tmle3` multi-arm TMLE | -0.0020 to 0.0035 | 0.9700 | 1.0938 | pass |
| three-arm binary-outcome law | `ate[medium vs high]` | difference in counterfactual means, medium versus high | `cleverly` ordinary multi-arm TMLE | -0.0033 to 0.0023 | 0.9688 | 1.1261 | **fail** |
| three-arm binary-outcome law | `ate[medium vs high]` | difference in counterfactual means, medium versus high | R `tmle3` multi-arm TMLE | -0.0033 to 0.0023 | 0.9663 | 1.0979 | pass |
| three-arm binary-outcome law | `ey[high]` | counterfactual mean under treatment arm 'high' | `cleverly` ordinary multi-arm TMLE | -0.0023 to 0.0017 | 0.9613 | 1.0874 | pass |
| three-arm binary-outcome law | `ey[high]` | counterfactual mean under treatment arm 'high' | R `tmle3` multi-arm TMLE | -0.0023 to 0.0018 | 0.9537 | 1.0609 | pass |
| three-arm binary-outcome law | `ey[low]` | counterfactual mean under treatment arm 'low' | `cleverly` ordinary multi-arm TMLE | -0.0015 to 0.0025 | 0.9563 | 1.0290 | pass |
| three-arm binary-outcome law | `ey[low]` | counterfactual mean under treatment arm 'low' | R `tmle3` multi-arm TMLE | -0.0015 to 0.0025 | 0.9550 | 1.0206 | pass |
| three-arm binary-outcome law | `ey[medium]` | counterfactual mean under treatment arm 'medium' | `cleverly` ordinary multi-arm TMLE | -0.0028 to 0.0013 | 0.9650 | 1.0782 | pass |
| three-arm binary-outcome law | `ey[medium]` | counterfactual mean under treatment arm 'medium' | R `tmle3` multi-arm TMLE | -0.0028 to 0.0012 | 0.9637 | 1.0497 | pass |
| three-arm binary-outcome law | `or[low vs high]` | marginal odds ratio, low versus high, reported on the log scale | `cleverly` ordinary multi-arm TMLE | -0.0069 to 0.0157 | 0.9750 | 1.1138 | pass |
| three-arm binary-outcome law | `or[low vs high]` | marginal odds ratio, low versus high, reported on the log scale | R `tmle3` multi-arm TMLE | -0.0070 to 0.0156 | 0.9712 | 1.0947 | pass |
| three-arm binary-outcome law | `or[medium vs high]` | marginal odds ratio, medium versus high, reported on the log scale | `cleverly` ordinary multi-arm TMLE | -0.0117 to 0.0123 | 0.9712 | 1.1246 | **fail** |
| three-arm binary-outcome law | `or[medium vs high]` | marginal odds ratio, medium versus high, reported on the log scale | R `tmle3` multi-arm TMLE | -0.0119 to 0.0121 | 0.9675 | 1.0962 | pass |
| three-arm binary-outcome law | `rr[low vs high]` | marginal risk ratio, low versus high, reported on the log scale | `cleverly` ordinary multi-arm TMLE | -0.0038 to 0.0087 | 0.9712 | 1.1190 | **fail** |
| three-arm binary-outcome law | `rr[low vs high]` | marginal risk ratio, low versus high, reported on the log scale | R `tmle3` multi-arm TMLE | -0.0038 to 0.0086 | 0.9650 | 1.0976 | pass |
| three-arm binary-outcome law | `rr[medium vs high]` | marginal risk ratio, medium versus high, reported on the log scale | `cleverly` ordinary multi-arm TMLE | -0.0053 to 0.0066 | 0.9663 | 1.1206 | **fail** |
| three-arm binary-outcome law | `rr[medium vs high]` | marginal risk ratio, medium versus high, reported on the log scale | R `tmle3` multi-arm TMLE | -0.0054 to 0.0065 | 0.9663 | 1.0929 | pass |
<!-- /generated -->

## Agreement with the canonical implementation

<!-- generated: agreement -->
Comparator-backed: a paired comparison with `tmle3-multi-arm` on the same samples. Each row reports estimate equivalence within the declared margin, the RMSE ratio and the coverage difference, and names its comparison kind.

| law | estimand | what was compared | paired difference | share of margin used | RMSE ratio bound | coverage difference | comparison kind | calibration resolution | result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| three-arm binary-outcome law | `ate[low vs high]` | difference in counterfactual means, low versus high | 0.000018 | 0.0039 | 1.0001 | 0.0050 | matching implementation | 0.0016 vs 0.0500 | equivalent |
| three-arm binary-outcome law | `ate[medium vs high]` | difference in counterfactual means, medium versus high | 0.000034 | 0.0075 | 1.0001 | 0.0025 | matching implementation | 0.0022 vs 0.0500 | equivalent |
| three-arm binary-outcome law | `ey[high]` | counterfactual mean under treatment arm 'high' | -0.000017 | 0.0052 | 1.0001 | 0.0075 | matching implementation | 0.0024 vs 0.0500 | superior |
| three-arm binary-outcome law | `ey[low]` | counterfactual mean under treatment arm 'low' | 2.195e-07 | 0.000066 | 1.0000 | 0.0013 | matching implementation | 0.000657 vs 0.0500 | equivalent |
| three-arm binary-outcome law | `ey[medium]` | counterfactual mean under treatment arm 'medium' | 0.000017 | 0.0051 | 1.0001 | 0.0012 | matching implementation | 0.0028 vs 0.0500 | equivalent |
| three-arm binary-outcome law | `or[low vs high]` | marginal odds ratio, low versus high, reported on the log scale | 0.000127 | 0.0039 | 1.0002 | 0.0038 | matching implementation | 0.0016 vs 0.0500 | equivalent |
| three-arm binary-outcome law | `or[medium vs high]` | marginal odds ratio, medium versus high, reported on the log scale | 0.000441 | 0.0075 | 1.0004 | 0.0037 | matching implementation | 0.0022 vs 0.0500 | equivalent |
| three-arm binary-outcome law | `rr[low vs high]` | marginal risk ratio, low versus high, reported on the log scale | 0.000061 | 0.0044 | 1.0002 | 0.0062 | matching implementation | 0.0018 vs 0.0500 | equivalent |
| three-arm binary-outcome law | `rr[medium vs high]` | marginal risk ratio, medium versus high, reported on the log scale | 0.000119 | 0.0072 | 1.0003 | 0 | matching implementation | 0.0023 vs 0.0500 | equivalent |
<!-- /generated -->

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `double_robustness` | `both_correct` | positive | both the outcome regression and the treatment mechanism are correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0013 to 0.0061, margin 0.0088, SE ratio 1.0937 | pass |
| `double_robustness` | `both_wrong` | control | both nuisances are misspecified | bias interval must fall entirely outside the margin, with the reported standard error still on the scale of the empirical spread | bias 0.0686 to 0.0764, margin 0.0093, SE ratio 0.9761 | pass |
| `double_robustness` | `outcome_correct` | positive | only the outcome regression is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0026 to 0.0049, margin 0.0089, SE ratio 0.9676 | pass |
| `double_robustness` | `treatment_correct` | positive | only the treatment mechanism is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0026 to 0.0029, margin 0.0066, SE ratio 1.1235 | pass |
| `interval_calibration` | `correctly_specified` | positive | both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9385 to 0.9662, SE ratio 0.9681 to 1.0591 | pass |
| `power` | `alternative` | positive | the same test applied to a law with a real effect | rejection lower bound clears the minimum power | rejection 1, 0.9868 to 1 | pass |
| `root_n_and_efficiency` | `n_2000` | positive | bias, coverage and SE calibration at n = 2,000 | bias inside the margin, coverage clears the floor, SE ratio inside the sanity band | bias -0.000823, coverage 0.9212 to 0.9774, SE ratio 0.9815 | pass |
| `root_n_and_efficiency` | `n_500` | positive | bias, coverage and SE calibration at n = 500 | bias inside the margin, coverage clears the floor, SE ratio inside the band | bias -0.0021, coverage 0.9307 to 0.9826, SE ratio 1.0519 | pass |
| `root_n_and_efficiency` | `n_8000` | positive | bias, coverage and SE calibration at n = 8,000 | bias inside the margin, coverage clears the floor, SE ratio inside the sanity band | bias -0.000034, coverage 0.9212 to 0.9774, SE ratio 1.0263 | pass |
| `root_n_rate` | `empirical_sd` | positive | log empirical spread of the estimates regressed on log n across three sizes | slope interval inside the root-n band and excluding -1/4 | slope -0.5520 to -0.4533 | pass |
| `root_n_rate` | `reported_se` | positive | the same regression applied to the mean reported standard error | slope interval inside the root-n band and excluding -1/4 | slope -0.5137 to -0.5098 | pass |
| `simultaneous_coverage` | `arms__pointwise_joint_control` | control | the multi-arm fit's three arm means, two differences, two risk ratios and two odds ratios: the pointwise 95% intervals of the same fits, read jointly | joint coverage upper endpoint must fall below the nominal rate | joint coverage 0.8081 to 0.8481 | pass |
| `simultaneous_coverage` | `arms__simultaneous_band` | positive | the multi-arm fit's three arm means, two differences, two risk ratios and two odds ratios: the max-t multiplier band over every estimand the law reports, from the same-row centered influence curves | joint coverage interval inside the calibration coverage band | joint coverage 0.9379 to 0.9611 | pass |
| `type_i_error` | `sharp_null` | positive | a confounded law whose true contrast is exactly zero | one-sided rejection bound stays under the declared type-I ceiling | rejection 0.0425, 0.0208 to 0.0757 | pass |
<!-- /generated -->

The `simultaneous_coverage` pair reads the default band (Mammen multiplier, logit scale, 10,000
draws) of a dedicated batch of in-sample fits. The band-finite-sample rerun re-measured it on the
committed fits when it replaced the Rademacher band on the identity scale.
Each fit uses the calibration cell's learners and reports all nine parameters: three arm means,
two differences, two risk ratios and two odds ratios. The band covers all nine, with the ratio
bands exponentiated from the log scale. The batch draws 2,400 samples of size 2,000 from the
calibration cell's law on its own seed stream.

## Measured values

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 800 | primary replications |
| `n` | 1500 | observations per primary replication |
| `independent_tests_total` | 18 | implementation-estimand truth tests |
| `independent_tests_passed` | 14 | truth tests passing |
| `paired_tests_total` | 9 | paired comparison tests |
| `paired_tests_passed` | 9 | paired tests passing |
| `property_cells_total` | 14 | repeated-sampling property cells |
| `property_cells_passed` | 14 | property cells passing |
| `properties[simultaneous_coverage/arms__simultaneous_band]:coverage` | 0.9504 | joint coverage of the default band over nine parameters |
| `properties[simultaneous_coverage/arms__pointwise_joint_control]:coverage` | 0.8287 | joint coverage of the pointwise intervals of the same fits |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | nominal estimator size |
| `margin:nominal_coverage` | 0.9500 | nominal estimator coverage |
| `margin:bootstrap_replicates` | 10000 | resamples for bootstrap intervals |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin in empirical SDs |
| `margin:coverage_floor` | 0.9000 | lower coverage gate |
| `margin:over_coverage_ceiling` | 0.9900 | reported conservative-coverage ceiling |
| `margin:se_ratio_sanity_lower` | 0.8000 | lower SE-ratio screen |
| `margin:se_ratio_sanity_upper` | 1.2000 | upper SE-ratio screen |
| `margin:calibration_se_ratio_lower` | 0.9300 | lower calibration band |
| `margin:calibration_se_ratio_upper` | 1.0700 | upper calibration band |
| `margin:calibration_coverage_lower` | 0.9200 | lower calibration-coverage band |
| `margin:calibration_coverage_upper` | 0.9800 | upper calibration-coverage band |
| `margin:type_i_ceiling` | 0.1000 | largest supported type-I rate |
| `margin:paired_difference` | 0.1500 | paired similarity margin in empirical SDs |
| `margin:rmse_noninferiority` | 1.1000 | RMSE-ratio non-inferiority margin |
| `margin:coverage_noninferiority` | -0.0250 | coverage-difference non-inferiority margin |
| `margin:calibration_noninferiority` | 0.0500 | SE-calibration non-inferiority margin |
| `margin:minimum_power` | 0.8000 | lower power gate |
| `margin:root_n_slope` | -0.5000 | root-n contraction target |
| `margin:root_n_slope_lower` | -0.6250 | lower contraction band |
| `margin:root_n_slope_upper` | -0.3750 | upper contraction band |
| `margin:excluded_slope` | -0.2500 | slower rate the interval must exclude |
| `margin:union_model_se_lower` | 0.1000 | union-model SE-ratio screen, lower limit |
| `margin:union_model_se_upper` | 10 | union-model SE-ratio screen, upper limit |
| `margin:reference_failure_bound` | 0.0100 | the reference failed-fit bound of the committed run |
| `margin:reference_failures_allowed` | 8 | failed reference primary fits per cell that bound allows |
| `margin:subject_failure_bound` | 0.0100 | the `cleverly` failed-fit bound of the committed run |
| `margin:subject_failures_allowed` | 8 | failed `cleverly` primary fits per cell that bound allows |

## Limitations

The comparison covers one binary-outcome law, one reference arm, pointwise intervals, and
ordinary GLM nuisance fitting. It does not validate conditional effects,
continuous outcomes, cross-fitting, flexible learners, or behavior under serious
practical-positivity failure. It excludes missing outcomes, weights, clusters, fold repeats, and
longitudinal treatment. Each of those is a separate row, not an implied one.

R `tmle3` receives numeric arm codes because the pinned adapter mishandles a factor column in
counterfactual prediction. The law is linear in that code. `cleverly` still receives the original
labels and a saturated arm design, so the label-to-column mapping stays under test.

## Scope of the checks

The interval of the medium against high contrasts and of the low against high risk ratio is
conservative with the variance read at the calibrated propensity: coverage 0.9662 to 0.9712, SE
ratio 1.1190 to 1.1261, with 99% upper ends to 1.2031, past the 1.2 bound.

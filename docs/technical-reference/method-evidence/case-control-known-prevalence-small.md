# The case-control TMLE with a known prevalence at 500 cases

**Recorded before** the [outcome floor](../point-treatment-tmle.md#the-outcome-floor) that targeting
resolves from the outcome (X337). A paired screen of the first 25 draws of each cell at both
versions moves each estimate by less than 0.0001 standard errors and a cell's average standard error
by less than 0.01 percent, and changes the coverage of no interval, so the result stands. The
[recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

This record repeats the primary checks of the [2,000-case study](case-control-known-prevalence.md)
at 500 cases per sample, with the same population and three sampling settings but
its own seeds. It uses the `reporting` policy and declares no property cells. It adds no
support row and has no entry in the [validation grid](validation-grid.md), as explained in
[adding a method row](../../development/method-benchmarking.md#adding-a-method-row).

**No canonical implementation is compared.** No package fits this estimator with this variance. A
zero-row equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| population, designs, nuisances and truths | as in the [2,000-case study](case-control-known-prevalence.md#what-was-tested) |
| primary | 1,200 samples per setting at 500 cases, testing both arm means, ATE and log risk ratio under the same primary criteria |
| seeds | `seed=20271731` and `resampling_seed=20271732` |
| policy | `reporting` |

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of one control per case, 500 cases | `case_control: ate` | average treatment effect; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000819 to 0.000921 | 0.9583 | 1.0415 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of one control per case, 500 cases | `case_control: ey0` | mean outcome under no treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | 0.000387 to 0.0013 | 0.9692 | 1.0878 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of one control per case, 500 cases | `case_control: ey1` | mean outcome under treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | 0.000454 to 0.0014 | 0.9500 | 1.0083 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of one control per case, 500 cases | `case_control: rr` | risk ratio, on the log scale; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.0153 to 0.0080 | 0.9617 | 1.0675 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of three controls per case, 500 cases | `case_control: ate` | average treatment effect; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000208 to 0.0011 | 0.9550 | 1.0345 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of three controls per case, 500 cases | `case_control: ey0` | mean outcome under no treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000397 to 0.000325 | 0.9625 | 1.0611 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of three controls per case, 500 cases | `case_control: ey1` | mean outcome under treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | 0.000080 to 0.000696 | 0.9617 | 1.0190 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of three controls per case, 500 cases | `case_control: rr` | risk ratio, on the log scale; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.0014 to 0.0164 | 0.9567 | 1.0470 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design II: two controls matched to each case on M, a band of W1, 500 cases | `case_control: ate` | average treatment effect; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000377 to 0.0011 | 0.9767 | 1.0210 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design II: two controls matched to each case on M, a band of W1, 500 cases | `case_control: ey0` | mean outcome under no treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000082 to 0.000732 | 0.9692 | 1.0470 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design II: two controls matched to each case on M, a band of W1, 500 cases | `case_control: ey1` | mean outcome under treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | 0.000019 to 0.0013 | 0.9692 | 1.0116 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design II: two controls matched to each case on M, a band of W1, 500 cases | `case_control: rr` | risk ratio, on the log scale; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.0065 to 0.0109 | 0.9808 | 1.0371 | pass |
<!-- /generated -->

## Result

Every primary verdict passed (12 of 12), and no fit failed. Coverage runs from 0.9500 to 0.9808
and the SE ratio from 1.0083 to 1.0878. The largest standardized bias is 0.1490, on design I's
`ey1` at one control per case, inside the 0.25 margin.

The committed run is a rerun at release 0.2.12, on the same draws. Every point estimate is
unchanged, and the matched design's risk ratio, which the previous run read as too wide, passes.

This reporting record adds no support row and has no separate interval calibration checks.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1200 | primary samples per design |
| `n` | 500 | cases per sample |
| `independent_tests_total` | 12 | primary tests against the known truth |
| `independent_tests_passed` | 12 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 0 | repeated-sampling property cells, none declared |
| `property_cells_passed` | 0 | of those, passing |
| `subject_failures` | 0 | failed primary fits |
| `max_standardized_bias` | 0.1490 | largest absolute primary bias in error SDs |
| `min_coverage` | 0.9500 | lowest measured primary coverage |
| `min_coverage_ci_lower` | 0.9315 | lowest exact 99% primary coverage endpoint, against 0.90 |
| `min_se_ratio_ci_lower` | 0.9573 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.1534 | highest bootstrap primary SE-ratio endpoint |
| `performance[cleverly-case-control/design_i_j1/case_control: ey1]:coverage` | 0.9500 | the lowest primary coverage |
| `performance[cleverly-case-control/design_i_j1/case_control: ey1]:se_ratio` | 1.0083 | the lowest primary SE ratio |
| `performance[cleverly-case-control/design_i_j1/case_control: ey0]:se_ratio` | 1.0878 | the highest primary SE ratio |
| `performance[cleverly-case-control/design_ii_j2/case_control: rr]:coverage` | 0.9808 | the highest primary coverage |
| `performance[cleverly-case-control/design_i_j1/case_control: ey1]:standardized_bias` | 0.1490 | the largest standardized bias |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in error SDs |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit. The record declares no calibration cell |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:subject_failure_bound` | 0.0100 | the failed-fit bound of the committed run |
| `margin:subject_failures_allowed` | 12 | failed primary fits that bound allows per setting |
| `margin:type_i_ceiling` | 0.1000 | largest size a one-sided type-I bound may establish |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical SDs |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power control must clear |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |

## Limitations

| limitation | what it means for use |
| --- | --- |
| Reporting only | Only the [2,000-case study](case-control-known-prevalence.md#limitations) provides evidence for the case-control support rows. The matched row requires at least 2,000 sets |
| Learners | The study used the same logistic models as the 2,000-case study. You [choose and validate the outcome and treatment learners](../../user-guide/methods-learners.md#choosing-and-checking-learners) for your population |
| Targets | Neither design measured the odds ratio interval |
| The prevalence is declared exactly | The record does not assess uncertainty in the prevalence |

## Reproduction

The [manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/case_control_known_prevalence_small/manifest.json)
records the seeds, the margins, the estimator configuration, the source hashes and the result
hashes, and the [run log](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/case_control_known_prevalence_small/run.log)
the commit, the clean tree and the runtime. The command
`python -m tests.canonical.case_control_known_prevalence_small.regenerate` reruns the record.

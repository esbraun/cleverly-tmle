# The augmented two-phase TMLE at n = 1,000

**Recorded before** X151's F5 and F18, the smaller sparse-arm leverage correction and the
calibrated variance propensity. A paired probe of one draw of both versions moves the standard
errors by factors of 0.916 to 0.991, and no passing verdict turns red when the committed rows are
rescaled by them, so the result stands.
The [recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). 324 committed draws were fitted with the change,
and 10 of them, all of the `shift` law, bring a prediction near an end of the outcome range. Of the
24 fitted at both versions 5 move, by less than 0.0001 standard errors. No sampled interval changes
whether it covers, so the result stands.

This record publishes the primary reading of the [gated study](two-phase-tmle.md) at a cohort of
n = 1,000: the same two laws, the same four arms and the same verdicts, on its own seeds. It
publishes under the `reporting` policy, so a red verdict would gate nothing, and it declares no
property cell. A study with no property cells is not a validation row, as
[adding a method row](../../development/method-benchmarking.md#adding-a-method-row) states, so the
[validation grid](validation-grid.md) does not list it, and it adds no support row.

**No canonical implementation is compared.** The `txshift` comparison (X7 study S3) pairs with
the gated record's draws at n = 4,000. A zero-row equivalence artifact records the absence of a
comparator.

## What was tested

| setting | declaration |
| --- | --- |
| laws, arms, nuisances and truths | as in the [gated study](two-phase-tmle.md#what-was-tested) |
| primary | 1,200 draws per family at n = 1,000: the three augmented arms and `reweighted_declared`, under the gated study's primary verdicts |
| seeds | `seed=20271711` and `resampling_seed=20271712` |
| policy | `reporting` |

At n = 1,000 the default lower sampling bound $5 / (\sqrt{n} \log n)$ is 0.0229, above the
smallest true control $\pi$ on the case-cohort family, so some sampled controls sit at the bound.
The record declared before its run that the sampling tilt may then take more steps, up to its cap
of 200, and that a tilt that still did not solve would be a recorded fit failure.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the case-cohort family: prevalence 0.15, every case sampled and controls sampled on W1 at a mean rate of 0.25, a confounder and the treatment recorded on phase two only, a cohort of n = 1,000 | `augmented_booster: ate` | average treatment effect; the augmented two-phase TMLE, the sampling probability fitted by a shallow regularized HistGradientBoostingClassifier | `cleverly` TMLE with `TwoPhase` sampling: logistic outcome model, the known dose density or a logistic treatment model, and a degree-2 least-squares phase-one regression | 0.000899 to 0.0050 | 0.9875 | 1.1296 | pass |
| the case-cohort family: prevalence 0.15, every case sampled and controls sampled on W1 at a mean rate of 0.25, a confounder and the treatment recorded on phase two only, a cohort of n = 1,000 | `augmented_declared: ate` | average treatment effect; the augmented two-phase TMLE, the sampling probability declared | `cleverly` TMLE with `TwoPhase` sampling: logistic outcome model, the known dose density or a logistic treatment model, and a degree-2 least-squares phase-one regression | 0.000705 to 0.0047 | 0.9817 | 1.1199 | pass |
| the case-cohort family: prevalence 0.15, every case sampled and controls sampled on W1 at a mean rate of 0.25, a confounder and the treatment recorded on phase two only, a cohort of n = 1,000 | `augmented_parametric: ate` | average treatment effect; the augmented two-phase TMLE, the sampling probability fitted by the correct logistic model | `cleverly` TMLE with `TwoPhase` sampling: logistic outcome model, the known dose density or a logistic treatment model, and a degree-2 least-squares phase-one regression | 0.000719 to 0.0047 | 0.9817 | 1.1204 | pass |
| the case-cohort family: prevalence 0.15, every case sampled and controls sampled on W1 at a mean rate of 0.25, a confounder and the treatment recorded on phase two only, a cohort of n = 1,000 | `reweighted_declared: ate` | average treatment effect; the reweighted TMLE on the phase-two rows at fixed weights 1/pi, the probability declared | `cleverly` TMLE with `TwoPhase` sampling: logistic outcome model, the known dose density or a logistic treatment model, and a degree-2 least-squares phase-one regression | 0.000785 to 0.0049 | 0.9808 | 1.0720 | pass |
| the shift family: Hejazi et al. 2021's covariates, a normal dose and a logistic outcome, cases oversampled to a phase-two share of 0.30, the dose recorded on phase two only, a cohort of n = 1,000 | `augmented_booster: ey_policy[+0.5]` | mean outcome with each dose raised by 0.5; the augmented two-phase TMLE, the sampling probability fitted by a shallow regularized HistGradientBoostingClassifier | `cleverly` TMLE with `TwoPhase` sampling: logistic outcome model, the known dose density or a logistic treatment model, and a degree-2 least-squares phase-one regression | -0.0021 to 0.000647 | 0.9450 | 0.9793 | pass |
| the shift family: Hejazi et al. 2021's covariates, a normal dose and a logistic outcome, cases oversampled to a phase-two share of 0.30, the dose recorded on phase two only, a cohort of n = 1,000 | `augmented_declared: ey_policy[+0.5]` | mean outcome with each dose raised by 0.5; the augmented two-phase TMLE, the sampling probability declared | `cleverly` TMLE with `TwoPhase` sampling: logistic outcome model, the known dose density or a logistic treatment model, and a degree-2 least-squares phase-one regression | -0.0020 to 0.000691 | 0.9467 | 0.9843 | pass |
| the shift family: Hejazi et al. 2021's covariates, a normal dose and a logistic outcome, cases oversampled to a phase-two share of 0.30, the dose recorded on phase two only, a cohort of n = 1,000 | `augmented_parametric: ey_policy[+0.5]` | mean outcome with each dose raised by 0.5; the augmented two-phase TMLE, the sampling probability fitted by the correct logistic model | `cleverly` TMLE with `TwoPhase` sampling: logistic outcome model, the known dose density or a logistic treatment model, and a degree-2 least-squares phase-one regression | -0.0021 to 0.000606 | 0.9417 | 0.9834 | pass |
| the shift family: Hejazi et al. 2021's covariates, a normal dose and a logistic outcome, cases oversampled to a phase-two share of 0.30, the dose recorded on phase two only, a cohort of n = 1,000 | `reweighted_declared: ey_policy[+0.5]` | mean outcome with each dose raised by 0.5; the reweighted TMLE on the phase-two rows at fixed weights 1/pi, the probability declared | `cleverly` TMLE with `TwoPhase` sampling: logistic outcome model, the known dose density or a logistic treatment model, and a degree-2 least-squares phase-one regression | -0.0023 to 0.0022 | 0.9417 | 0.9866 | pass |
<!-- /generated -->

## Result

Every primary verdict passed (8 of 8), and no fit failed. Coverage runs from 0.9417 to 0.9617 and
the SE ratio from 0.9793 to 1.0114. The largest standardized bias is 0.1070, on the case-cohort
family's booster route, inside the 0.25 margin. On the case-cohort family a mean of 1.7% of the
augmented declared fit's free rows sit at the lower sampling bound, against 0.2% at n = 4,000, and
the interval keeps its coverage.

The readings do not show the items in this list.

- Interval calibration at this size. The record has no property cell, so only the primary screens
  read it.
- A support row. The rows of the gated study hold no sample size, and this record adds none.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1200 | primary replications per family |
| `n` | 1000 | cohort size per replication |
| `independent_tests_total` | 8 | primary tests against the known truth |
| `independent_tests_passed` | 8 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 0 | repeated-sampling property cells, none declared |
| `property_cells_passed` | 0 | of those, passing |
| `subject_failures` | 0 | failed primary fits |
| `max_standardized_bias` | 0.1070 | largest absolute primary bias in error SDs |
| `min_coverage` | 0.9417 | lowest measured primary coverage |
| `min_coverage_ci_lower` | 0.9220 | lowest exact 99% primary coverage endpoint, against 0.90 |
| `min_se_ratio_ci_lower` | 0.9298 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.1968 | highest bootstrap primary SE-ratio endpoint |
| `performance[cleverly-two-phase-tmle/shift/augmented_booster: ey_policy[+0.5]]:se_ratio` | 0.9793 | the lowest primary SE ratio |
| `performance[cleverly-two-phase-tmle/case_cohort/augmented_parametric: ate]:se_ratio` | 1.1204 | the highest primary SE ratio |
| `performance[cleverly-two-phase-tmle/case_cohort/reweighted_declared: ate]:coverage` | 0.9808 | the highest primary coverage |
| `performance[cleverly-two-phase-tmle/case_cohort/augmented_booster: ate]:standardized_bias` | 0.1070 | the largest standardized bias |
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

The share of free rows at the sampling bound is the mean of `bound_share` in `harness.csv.gz`
for the `augmented_declared` arm.

## Limitations

| limitation | what it means for use |
| --- | --- |
| Reporting only | A red verdict here would have gated nothing. The [gated study](two-phase-tmle.md) is the evidence of the support rows |
| No property cell | The record reads the primary screens only, with no calibration band or control |
| The comparator run is pending | As for the gated study |

## Reproduction

The [manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/two_phase_tmle_small/manifest.json)
records the seeds, the margins, the estimator configuration, the source hashes and the result
hashes, and the [run log](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/two_phase_tmle_small/run.log)
the commit, the clean tree and the runtime. The command
`python -m tests.canonical.two_phase_tmle_small.regenerate` reruns the record.

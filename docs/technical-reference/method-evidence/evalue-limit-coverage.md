# E-value limit coverage

**Recorded before** X151's F5 and F18, the smaller sparse-arm leverage correction and the
calibrated variance propensity. A paired probe of 20 draws of both versions moves the standard
errors by factors of 0.997 to 1.005, and no passing verdict turns red when the committed rows are
rescaled by them, so the result stands.
The [recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run. It also predates the [static risk ratio adjustment](../inference.md#risk-ratios-of-static-arms)
(X395). In E3, 15 primary and 28 property limits moved. Coverage stayed the same. Neither lost rejection enters a gate.

The run also predates the row-block [`GLM`](../nuisance-learners.md) and the closed form of the hazard
walk's score scale (X137), which move numbers by rounding. Ten replicates on both versions agree
within 1e-13 relative, so the result stands.

This study measures the coverage of the risk-ratio intervals that two part G E-value limits map.
An E-value limit is a monotone map of its risk-ratio limit, so the coverage of that interval is the
claim. Each part G configuration resolves its limit through the evidence registry with the
instrument `evalue_limit` and one rule. A passing cell adds one registry row for the configuration
it measured.

**No canonical implementation is compared.** The zero-row equivalence artifact records the
absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| cells | E3 `stratum` and E4 `time_to_event` |
| E3 law and fit | `tests/studies/stratified_law.py`, three strata of `V`, a binary outcome. In-sample TMLE with logistic outcome and treatment models, estimands `rr`, as `canonical-stratified-tmle` fits |
| E4 law and fit | the `survival` law of `point-treatment-survival`. In-sample hazard LTMLE on a `TimeToEvent` container with unpenalized logistic hazards, as `point-treatment-survival-hazard` fits |
| primary estimands | E3 `rr[V=0]`, `rr[V=1]` and `rr[V=2]`. E4 the ratio of `risk_regimen[arm1 @ t=5]` to `risk_regimen[arm0 @ t=5]` from `result.ratio(..., kind="rr")`, the interval that `evalue(result, (numerator, denominator))` reads |
| primary interval | the reported interval, on the log scale |
| size | 1,600 replications at $n = 2000$ per cell, and 4,000 property draws per cell |
| Monte Carlo inference | 99% intervals around every declared endpoint |

The study fixed the cells, the budget, the seeds and the red-cell route before any run.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `stratified_law`, three strata, as `canonical-stratified-tmle` fits | `rr[V=0]` | marginal risk ratio, reported on the log scale, in stratum V=0 | `cleverly` risk-ratio interval behind the E-value limit | -0.0036 to 0.0043 | 0.9581 | 1.0407 | pass |
| `stratified_law`, three strata, as `canonical-stratified-tmle` fits | `rr[V=1]` | marginal risk ratio, reported on the log scale, in stratum V=1 | `cleverly` risk-ratio interval behind the E-value limit | -0.0028 to 0.0035 | 0.9544 | 0.9907 | pass |
| `stratified_law`, three strata, as `canonical-stratified-tmle` fits | `rr[V=2]` | marginal risk ratio, reported on the log scale, in stratum V=2 | `cleverly` risk-ratio interval behind the E-value limit | -0.000099 to 0.0044 | 0.9531 | 1.0158 | pass |
| the `survival` law of `point-treatment-survival`, hazard LTMLE | `rr_t5` | ratio of the arm-1 and arm-0 risks at t = 5, on the log scale | `cleverly` risk-ratio interval behind the E-value limit | -0.000826 to 0.0057 | 0.9619 | 1.0247 | pass |
<!-- /generated -->

## Theory properties

Each scenario's cells read the same 4,000 draws. A positive cell must put its SE-ratio interval
inside the calibration band and its coverage interval inside the coverage band. Each row also has
an `inflated_se_control`, which multiplies the reported standard error by 1.5. Its SE-ratio
interval must rise above the band.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `interval_calibration` | `E3_rr[V=0]__correctly_specified` | positive | risk ratio in stratum V=0, on the log scale: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9442 to 0.9617, SE ratio 0.9786 to 1.0375 | pass |
| `interval_calibration` | `E3_rr[V=0]__inflated_se_control` | control | risk ratio in stratum V=0, on the log scale: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9923 to 0.9979, SE ratio 1.4661 to 1.5577 | pass |
| `interval_calibration` | `E3_rr[V=1]__correctly_specified` | positive | risk ratio in stratum V=1, on the log scale: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9464 to 0.9635, SE ratio 0.9915 to 1.0474 | pass |
| `interval_calibration` | `E3_rr[V=1]__inflated_se_control` | control | risk ratio in stratum V=1, on the log scale: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9950 to 0.9992, SE ratio 1.4862 to 1.5727 | pass |
| `interval_calibration` | `E3_rr[V=2]__correctly_specified` | positive | risk ratio in stratum V=2, on the log scale: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9535 to 0.9694, SE ratio 0.9955 to 1.0539 | pass |
| `interval_calibration` | `E3_rr[V=2]__inflated_se_control` | control | risk ratio in stratum V=2, on the log scale: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9950 to 0.9992, SE ratio 1.4920 to 1.5801 | pass |
| `interval_calibration` | `E4_rr_t5__correctly_specified` | positive | ratio of the arm-1 and arm-0 risks at t = 5, on the log scale: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9367 to 0.9553, SE ratio 0.9703 to 1.0286 | pass |
| `interval_calibration` | `E4_rr_t5__inflated_se_control` | control | ratio of the arm-1 and arm-0 risks at t = 5, on the log scale: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9933 to 0.9984, SE ratio 1.4551 to 1.5435 | pass |
<!-- /generated -->

## Result

Every primary test and every property cell passed. The registry gains two `evalue_limit` rows.

| rule | covered configuration |
| --- | --- |
| `stratum` | `rr[V=0]` or `rr[V=1]`, in-sample TMLE, logistic learners with `C = 1e6`, binary outcome, unweighted rows, two arms, a smallest event count of 200 |
| `time_to_event` | the ratio of two static regimen risks of an in-sample hazard LTMLE at the last of five nodes, with one treatment held from baseline, iterative targeting, a hazard per node, estimated censoring, no `isotonic=`, no `node_bounds=` narrower than 0 to 1, the default `alpha=`, targeting no looser than the default, unweighted rows, two arms, a smallest event count of 100. The cell ran unpenalized logistic hazards |

Both rows also require influence-curve inference, no declared mechanism, $n \ge 2000$, at most
0.001 adjustment columns per row, and the two-sided 95% interval that the cells read. An in-sample
outcome model past its
[width limit](../inference.md#width-of-an-in-sample-outcome-model) withdraws the
license.

The `stratum` row does not cite the passing `rr[V=2]` cells. In that stratum the weights concentrate
on too few effective rows in one arm. The arm-count floor came after this run and marks the
estimate's interval experimental on nearly every draw (`sparse_arm_plugin`), so its E-value limit
stays descriptive. `tests/unit/test_sensitivity_limit_coverage_registry.py` checks a fresh draw. Coverage
across the full set of draws does not establish coverage conditional on sparse arms.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1600 | primary replications |
| `n` | 2000 | observations per primary replication |
| `independent_tests_total` | 4 | bound-end tests against truth |
| `independent_tests_passed` | 4 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 8 | repeated-sampling property cells |
| `property_cells_passed` | 8 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0616 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9531 | lowest measured primary-study coverage |
| `min_coverage_ci_lower` | 0.9378 | lowest exact 99% primary coverage endpoint |
| `min_se_ratio_ci_lower` | 0.9485 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.0927 | highest bootstrap primary SE-ratio endpoint |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit. A control must rise above it |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:type_i_ceiling` | 0.1000 | largest size a one-sided type-I bound may establish |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power control must clear |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 16 | the same bound, in primary replications |

## Limitations

| limitation | what it means for use |
| --- | --- |
| There is no cross-implementation evidence | No maintained implementation reports these limits |
| One law, size and learner per rule | A fit outside the covered configuration prints the descriptive sentence and names the covered one |
| The settings that the cells ran | The `stratum` row covers the automatic propensity bounds and `g_bounds=(0.01, 0.99)`. Another declared bound stays descriptive under either rule. `SurvivalDRTMLE(guard=())` is the same fit as the hazard `LTMLE`, so the `time_to_event` row covers it |
| The `cde` limit has no row | The `cde-tmle` study measures the `rr` coverage at 0.943 and 0.946, but its fits use oracle nuisances. No user fit has that configuration, so a pointer row would cover nothing |
| `response_sd` and the derived `CTMLE` and `DRTMLE` limits have no cell | The study declared those limits descriptive before the run |

## Reproduction

The [fixture README](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/evalue_limit_coverage/README.md)
gives the regeneration command. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/evalue_limit_coverage/manifest.json)
records the seeds, margins, exact estimator configuration, source hashes, and result hashes.
`cells.csv` records the fit configuration of each row.

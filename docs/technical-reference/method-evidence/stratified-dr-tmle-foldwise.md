# DR-TMLE with baseline strata and fold-wise reduced regressions

**Recorded before** X151's F5, the smaller sparse-arm leverage correction. A paired probe of two
draws of both versions moves the standard errors by factors of 0.995 to 1.001, and no passing
verdict turns red when the committed rows are rescaled by them, so the result stands.
The [recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). A paired probe of 100 committed draws of each cell
that the screen marked, at both versions, moves a cell's mean estimate by at most 0.008 standard
errors, one estimate by 1.00, and a cell's average standard error by at most 0.44 percent, and
changes whether 2 of 3,400 intervals cover; the committed rows, shifted by the probe's changes, keep
every verdict, so the result stands.

This study measures the cross-fitted `DRTMLE` with baseline strata and
`reduced_crossfit="foldwise"`, the shipped default. The
[stratified DR-TMLE study](stratified-dr-tmle.md) fits `reduced_crossfit="pooled"`, the
`cvFolds` construction of R `drtmle`, so a default stratified fit had no registered truth,
coverage or SE-ratio rows of its own. This study refits that study's primary configuration with
the one setting changed, and adds a size ladder for the `treatment_correct` regime, whose pooled
cells are red. Support row `D13` rests on it.

No canonical implementation is compared. R `drtmle` has no foldwise construction, so the study
declares no reference and runs no R. A zero-row equivalence artifact records the absence. The
study uses the `gated` policy. The study modules are `tests/studies/stratified_drtmle_foldwise.py`
and `tests/studies/stratified_drtmle_foldwise_ladder.py`.

## What was fitted

| setting | value |
| --- | --- |
| law | the stratified paper law of `canonical-stratified-drtmle`, with a baseline stratum `V` in {0, 1, 2}; stratum 2 holds about a fifth of the rows |
| primary estimands | the two arm means and the ATE in each stratum, and the marginal ATE `ate`, whose exact truth is the law's mixture |
| learners | the `canonical-stratified-drtmle` GLMs |
| construction | `cross_fit=True`, `n_folds=10`, `reduced_crossfit="foldwise"`, `reduction="univariate"`, `guard=("Q", "g")`, `update_order="drtmle"`; every reduced regression is fitted inside each stratum on `(g_n, V)` |
| folds | the unstratified ten-fold vector of `canonical-stratified-drtmle`, drawn by `random_partition` from the sample seed |
| primary draws | 4,000 replications of `stratified_both_correct` at n = 2,000 from that study's seed and scenario. Replication `r < 800` is its registered replication `r` |
| ladder | `treatment_correct` at n = 2,000, 4,000 and 8,000, with a `both_wrong` control at each size; the marginal ATE and the three stratum ATEs of each fit. The n = 2,000 rung draws from the stream of the pooled `treatment_correct` cells |
| intervals | pointwise 95% Wald from the influence curve |
| failure bound | 0.01 of the replications of a cell |

The arm-pooled joint predictive rule sized the primary budget from the Fix-6 pilots over every
row except `ey[1][V=2]`, with a target of 0.95. The design test,
`tests/unit/test_drtmle_foldwise_fix6_design.py`, pins the paired draws and the budgets, and
`tests/unit/test_drtmle_foldwise_fix6_ladder_reading.py` holds the mutation controls of the
ladder rule.

### The readings, declared before the run

Every primary row answers to the shared margins of `performance-tests.csv`. `ey[1][V=2]` was
declared as an expected finite-sample row, with a predictive pass of 0.73 at the 8,000 ceiling.
Its pooled SE ratio already sat below 1, so a red row was expected to fail the finite-sample
rule. In that case it is a defect suspect, held by `X8-drtmle-small-stratum` until that owner's
small-stratum correction re-reads it.

The regenerated record uses the shipped logit interval for the bounded mean. Its coverage
is 0.93975. On the same estimates and standard errors the normal-reference logit interval
covers 0.92775, with a 99% lower endpoint of 0.9166
(`tests/canonical/stratified_drtmle_foldwise/interval-audit.parquet`).

The ladder reads each rung's SE ratio only; its bias and coverage are published. A rung's
under-coverage is mostly the bias the slope already reads, so each rung's coverage is published
beside the coverage its measured standardized bias `b` and SE ratio `r` imply,
`Phi(1.96 r - b) - Phi(-1.96 r - b)`. The rate rows of the marginal ATE and of `v1` are gated:
the 99% interval of the slope of log |bias| on log n must end below -1/2, with a half-width of at
most 0.25. The `both_wrong` control must fail to contract. The `X8-drtmle-one-sided-bias`
acceptance in the [red-cell owners](../../roadmap.md#red-cell-owners) table reads these rows.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ate` | average treatment effect | `cleverly` cross-fitted DR-TMLE with fold-wise reduced regressions | 0.000140 to 0.0021 | 0.9507 | 0.9852 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ate[V=0]` | average treatment effect, in stratum V=0 | `cleverly` cross-fitted DR-TMLE with fold-wise reduced regressions | -0.000885 to 0.0018 | 0.9515 | 1.0026 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ate[V=1]` | average treatment effect, in stratum V=1 | `cleverly` cross-fitted DR-TMLE with fold-wise reduced regressions | -0.0012 to 0.0025 | 0.9487 | 0.9710 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ate[V=2]` | average treatment effect, in stratum V=2 | `cleverly` cross-fitted DR-TMLE with fold-wise reduced regressions | 0.0011 to 0.0060 | 0.9495 | 0.9498 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[0][V=0]` | counterfactual mean under treatment arm '0', in stratum V=0 | `cleverly` cross-fitted DR-TMLE with fold-wise reduced regressions | -0.0016 to 0.000711 | 0.9470 | 0.9877 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[0][V=1]` | counterfactual mean under treatment arm '0', in stratum V=1 | `cleverly` cross-fitted DR-TMLE with fold-wise reduced regressions | -0.0020 to 0.000612 | 0.9550 | 0.9915 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[0][V=2]` | counterfactual mean under treatment arm '0', in stratum V=2 | `cleverly` cross-fitted DR-TMLE with fold-wise reduced regressions | -0.0014 to 0.0012 | 0.9580 | 1.0133 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[1][V=0]` | counterfactual mean under treatment arm '1', in stratum V=0 | `cleverly` cross-fitted DR-TMLE with fold-wise reduced regressions | -0.000828 to 0.000904 | 0.9533 | 1.0067 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[1][V=1]` | counterfactual mean under treatment arm '1', in stratum V=1 | `cleverly` cross-fitted DR-TMLE with fold-wise reduced regressions | -0.0014 to 0.0014 | 0.9453 | 0.9681 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[1][V=2]` | counterfactual mean under treatment arm '1', in stratum V=2 | `cleverly` cross-fitted DR-TMLE with fold-wise reduced regressions | 0.0013 to 0.0056 | 0.9397 | 0.9106 | pass |
<!-- /generated -->

The accuracy table reads the primary rows at n = 2,000.

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `stratified_contraction` | `marginal_ate__both_wrong_n2000` | control | average treatment effect over every stratum, from the stratified fit: both nuisances are misspecified, on the stratified paper law, at n = 2,000 | published and not read; the control's slope row carries its verdict | SE ratio 0.9124 to 1.0835, bias 10.1370 SD, coverage 0 | pass |
| `stratified_contraction` | `marginal_ate__both_wrong_n4000` | control | average treatment effect over every stratum, from the stratified fit: both nuisances are misspecified, on the stratified paper law, at n = 4,000 | published and not read; the control's slope row carries its verdict | SE ratio 0.8497 to 1.0350, bias 13.7082 SD, coverage 0 | pass |
| `stratified_contraction` | `marginal_ate__both_wrong_n8000` | control | average treatment effect over every stratum, from the stratified fit: both nuisances are misspecified, on the stratified paper law, at n = 8,000 | published and not read; the control's slope row carries its verdict | SE ratio 0.8169 to 0.9930, bias 18.7917 SD, coverage 0 | pass |
| `stratified_contraction` | `marginal_ate__rate_both_wrong` | control | average treatment effect over every stratum, from the stratified fit: the same regression with both nuisances misspecified | for the marginal ATE and stratum 1, the slope interval must end at or above -1/2, so the control fails to contract; for strata 0 and 2, published and not read | slope -0.0041 to 0.0169 | pass |
| `stratified_contraction` | `marginal_ate__rate_treatment_correct` | positive | average treatment effect over every stratum, from the stratified fit: log absolute bias regressed on log n across three sizes, only the treatment mechanism correct | for the marginal ATE and stratum 1, the 99% slope interval ends below -1/2 with a half-width of at most 0.25; for strata 0 and 2, published and not read | slope -1.2198 to -0.9314 | pass |
| `stratified_contraction` | `marginal_ate__treatment_correct_n2000` | positive | average treatment effect over every stratum, from the stratified fit: only the treatment mechanism is correct, on the stratified paper law, at n = 2,000 | SE-ratio interval inside the sanity band; bias and coverage published | SE ratio 0.9397 to 1.0697, bias 0.3967 SD, coverage 0.9300 against 0.9318 implied | pass |
| `stratified_contraction` | `marginal_ate__treatment_correct_n4000` | positive | average treatment effect over every stratum, from the stratified fit: only the treatment mechanism is correct, on the stratified paper law, at n = 4,000 | SE-ratio interval inside the sanity band; bias and coverage published | SE ratio 0.9833 to 1.1222, bias 0.2713 SD, coverage 0.9463 against 0.9522 implied | pass |
| `stratified_contraction` | `marginal_ate__treatment_correct_n8000` | positive | average treatment effect over every stratum, from the stratified fit: only the treatment mechanism is correct, on the stratified paper law, at n = 8,000 | SE-ratio interval inside the sanity band; bias and coverage published | SE ratio 0.9632 to 1.0864, bias 0.2003 SD, coverage 0.9550 against 0.9501 implied | pass |
| `stratified_contraction` | `v0_ate__both_wrong_n2000` | control | average treatment effect in stratum V = 0: both nuisances are misspecified, on the stratified paper law, at n = 2,000 | published and not read; the control's slope row carries its verdict | SE ratio 0.8930 to 1.0876, bias 7.1096 SD, coverage 0 | pass |
| `stratified_contraction` | `v0_ate__both_wrong_n4000` | control | average treatment effect in stratum V = 0: both nuisances are misspecified, on the stratified paper law, at n = 4,000 | published and not read; the control's slope row carries its verdict | SE ratio 0.8312 to 0.9930, bias 9.4772 SD, coverage 0 | pass |
| `stratified_contraction` | `v0_ate__both_wrong_n8000` | control | average treatment effect in stratum V = 0: both nuisances are misspecified, on the stratified paper law, at n = 8,000 | published and not read; the control's slope row carries its verdict | SE ratio 0.7914 to 0.9635, bias 13.0209 SD, coverage 0 | pass |
| `stratified_contraction` | `v0_ate__rate_both_wrong` | control | average treatment effect in stratum V = 0: the same regression with both nuisances misspecified | for the marginal ATE and stratum 1, the slope interval must end at or above -1/2, so the control fails to contract; for strata 0 and 2, published and not read | slope -0.0046 to 0.0257 | pass |
| `stratified_contraction` | `v0_ate__rate_treatment_correct` | positive | average treatment effect in stratum V = 0: log absolute bias regressed on log n across three sizes, only the treatment mechanism correct | for the marginal ATE and stratum 1, the 99% slope interval ends below -1/2 with a half-width of at most 0.25; for strata 0 and 2, published and not read | slope -1.3997 to -0.7754 | pass |
| `stratified_contraction` | `v0_ate__treatment_correct_n2000` | positive | average treatment effect in stratum V = 0: only the treatment mechanism is correct, on the stratified paper law, at n = 2,000 | SE-ratio interval inside the sanity band; bias and coverage published | SE ratio 0.9263 to 1.0512, bias 0.1850 SD, coverage 0.9450 against 0.9421 implied | pass |
| `stratified_contraction` | `v0_ate__treatment_correct_n4000` | positive | average treatment effect in stratum V = 0: only the treatment mechanism is correct, on the stratified paper law, at n = 4,000 | SE-ratio interval inside the sanity band; bias and coverage published | SE ratio 0.9677 to 1.0822, bias 0.1258 SD, coverage 0.9563 against 0.9532 implied | pass |
| `stratified_contraction` | `v0_ate__treatment_correct_n8000` | positive | average treatment effect in stratum V = 0: only the treatment mechanism is correct, on the stratified paper law, at n = 8,000 | SE-ratio interval inside the sanity band; bias and coverage published | SE ratio 0.9519 to 1.0772, bias 0.0754 SD, coverage 0.9500 against 0.9517 implied | pass |
| `stratified_contraction` | `v1_ate__both_wrong_n2000` | control | average treatment effect in stratum V = 1: both nuisances are misspecified, on the stratified paper law, at n = 2,000 | published and not read; the control's slope row carries its verdict | SE ratio 0.9428 to 1.1308, bias 5.9300 SD, coverage 0 | pass |
| `stratified_contraction` | `v1_ate__both_wrong_n4000` | control | average treatment effect in stratum V = 1: both nuisances are misspecified, on the stratified paper law, at n = 4,000 | published and not read; the control's slope row carries its verdict | SE ratio 0.8133 to 0.9803, bias 7.3121 SD, coverage 0 | pass |
| `stratified_contraction` | `v1_ate__both_wrong_n8000` | control | average treatment effect in stratum V = 1: both nuisances are misspecified, on the stratified paper law, at n = 8,000 | published and not read; the control's slope row carries its verdict | SE ratio 0.8829 to 1.0605, bias 11.2560 SD, coverage 0 | pass |
| `stratified_contraction` | `v1_ate__rate_both_wrong` | control | average treatment effect in stratum V = 1: the same regression with both nuisances misspecified | for the marginal ATE and stratum 1, the slope interval must end at or above -1/2, so the control fails to contract; for strata 0 and 2, published and not read | slope -0.0158 to 0.0196 | pass |
| `stratified_contraction` | `v1_ate__rate_treatment_correct` | positive | average treatment effect in stratum V = 1: log absolute bias regressed on log n across three sizes, only the treatment mechanism correct | for the marginal ATE and stratum 1, the 99% slope interval ends below -1/2 with a half-width of at most 0.25; for strata 0 and 2, published and not read | slope -1.2873 to -0.8833 | pass |
| `stratified_contraction` | `v1_ate__treatment_correct_n2000` | positive | average treatment effect in stratum V = 1: only the treatment mechanism is correct, on the stratified paper law, at n = 2,000 | SE-ratio interval inside the sanity band; bias and coverage published | SE ratio 0.9311 to 1.0561, bias 0.2885 SD, coverage 0.9600 against 0.9381 implied | pass |
| `stratified_contraction` | `v1_ate__treatment_correct_n4000` | positive | average treatment effect in stratum V = 1: only the treatment mechanism is correct, on the stratified paper law, at n = 4,000 | SE-ratio interval inside the sanity band; bias and coverage published | SE ratio 0.9549 to 1.0884, bias 0.1896 SD, coverage 0.9513 against 0.9498 implied | pass |
| `stratified_contraction` | `v1_ate__treatment_correct_n8000` | positive | average treatment effect in stratum V = 1: only the treatment mechanism is correct, on the stratified paper law, at n = 8,000 | SE-ratio interval inside the sanity band; bias and coverage published | SE ratio 0.9492 to 1.0819, bias 0.1408 SD, coverage 0.9463 against 0.9504 implied | pass |
| `stratified_contraction` | `v2_ate__both_wrong_n2000` | control | average treatment effect in stratum V = 2: both nuisances are misspecified, on the stratified paper law, at n = 2,000 | published and not read; the control's slope row carries its verdict | SE ratio 0.8741 to 1.0473, bias 4.1923 SD, coverage 0.0300 | pass |
| `stratified_contraction` | `v2_ate__both_wrong_n4000` | control | average treatment effect in stratum V = 2: both nuisances are misspecified, on the stratified paper law, at n = 4,000 | published and not read; the control's slope row carries its verdict | SE ratio 0.9027 to 1.0754, bias 6.0783 SD, coverage 0 | pass |
| `stratified_contraction` | `v2_ate__both_wrong_n8000` | control | average treatment effect in stratum V = 2: both nuisances are misspecified, on the stratified paper law, at n = 8,000 | published and not read; the control's slope row carries its verdict | SE ratio 0.8962 to 1.0829, bias 8.7532 SD, coverage 0 | pass |
| `stratified_contraction` | `v2_ate__rate_both_wrong` | control | average treatment effect in stratum V = 2: the same regression with both nuisances misspecified | for the marginal ATE and stratum 1, the slope interval must end at or above -1/2, so the control fails to contract; for strata 0 and 2, published and not read | slope -0.0218 to 0.0269 | pass |
| `stratified_contraction` | `v2_ate__rate_treatment_correct` | positive | average treatment effect in stratum V = 2: log absolute bias regressed on log n across three sizes, only the treatment mechanism correct | for the marginal ATE and stratum 1, the 99% slope interval ends below -1/2 with a half-width of at most 0.25; for strata 0 and 2, published and not read | slope -1.3532 to -0.8732 | pass |
| `stratified_contraction` | `v2_ate__treatment_correct_n2000` | positive | average treatment effect in stratum V = 2: only the treatment mechanism is correct, on the stratified paper law, at n = 2,000 | SE-ratio interval inside the sanity band; bias and coverage published | SE ratio 0.9641 to 1.1098, bias 0.2383 SD, coverage 0.9537 against 0.9511 implied | pass |
| `stratified_contraction` | `v2_ate__treatment_correct_n4000` | positive | average treatment effect in stratum V = 2: only the treatment mechanism is correct, on the stratified paper law, at n = 4,000 | SE-ratio interval inside the sanity band; bias and coverage published | SE ratio 0.9499 to 1.0933, bias 0.1565 SD, coverage 0.9450 against 0.9512 implied | pass |
| `stratified_contraction` | `v2_ate__treatment_correct_n8000` | positive | average treatment effect in stratum V = 2: only the treatment mechanism is correct, on the stratified paper law, at n = 8,000 | SE-ratio interval inside the sanity band; bias and coverage published | SE ratio 0.9843 to 1.1200, bias 0.1561 SD, coverage 0.9587 against 0.9575 implied | pass |
<!-- /generated -->

## Result

<!-- generated: result -->
10 of 10 primary checks passed. 32 of 32 scored property checks passed both individually and within their family. 16 of 16 positive checks passed. 16 of 16 control checks passed.

The lowest primary coverage is 0.9397 and the largest absolute standardized bias is 0.0665 SD.
The ladder tests whether bias contracts as the sample grows. The primary checks assess accuracy at one size.
For the marginal ATE the log-bias slope is -1.0666 with only the treatment model correct.
<!-- /generated -->

### The ladder

The theory-properties table gives each rung's standardized bias, SE-ratio interval and coverage,
beside the coverage the bias and SE ratio imply. Each `treatment_correct` rung's coverage lies
within 0.021 of its implied coverage, so the shortfall from 0.95 is mostly the bias the slope
reads. The marginal bias falls from 0.40 SD at n = 2,000 to 0.27 and 0.20 SD at 4,000 and 8,000.

The `v0` and `v2` slopes are published at the width they reach and are not read: -1.05 (99%
interval -1.40 to -0.78) and -1.09 (-1.35 to -0.87). Compare the [pooled results](stratified-dr-tmle.md#repeated-sampling-properties) at the same sample size.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 4000 | primary replications |
| `n` | 2000 | observations per primary replication |
| `independent_tests_total` | 10 | primary tests against truth |
| `independent_tests_passed` | 10 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 32 | repeated-sampling property cells |
| `property_cells_passed` | 32 | cells whose own and family verdicts pass |
| `subject_failures` | 0 | primary fits that failed |
| `max_standardized_bias` | 0.0665 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9397 | lowest primary coverage, `ey[1][V=2]` |
| `min_coverage_ci_lower` | 0.9294 | its 99% lower endpoint |
| `min_se_ratio_ci_lower` | 0.8862 | lowest primary SE-ratio 99% lower endpoint, `ey[1][V=2]` |
| `performance[cleverly-drtmle-foldwise/stratified_both_correct/ate]:standardized_bias` | 0.0465 | primary marginal ATE bias in SD |
| `performance[cleverly-drtmle-foldwise/stratified_both_correct/ey[1][V=2]]:se_ratio` | 0.9106 | SE ratio for the smallest stratum's treated mean |
| `performance[cleverly-drtmle-foldwise/stratified_both_correct/ey[1][V=2]]:se_ratio_ci_upper` | 0.9373 | its 99% upper endpoint |
| `properties[stratified_contraction/marginal_ate__rate_treatment_correct]:slope` | -1.0666 | marginal `treatment_correct` contraction slope |
| `properties[stratified_contraction/marginal_ate__rate_treatment_correct]:slope_ci_lower` | -1.2198 | its 99% lower endpoint |
| `properties[stratified_contraction/marginal_ate__rate_treatment_correct]:slope_ci_upper` | -0.9314 | its 99% upper endpoint |
| `properties[stratified_contraction/v1_ate__rate_treatment_correct]:slope` | -1.0693 | `v1` `treatment_correct` contraction slope |
| `properties[stratified_contraction/v1_ate__rate_treatment_correct]:slope_ci_lower` | -1.2873 | its 99% lower endpoint |
| `properties[stratified_contraction/v1_ate__rate_treatment_correct]:slope_ci_upper` | -0.8833 | its 99% upper endpoint |
| `properties[stratified_contraction/marginal_ate__rate_both_wrong]:slope` | 0.0062 | marginal `both_wrong` control slope |
| `properties[stratified_contraction/marginal_ate__treatment_correct_n2000]:standardized_bias` | 0.3967 | marginal bias in SD at n = 2,000 |
| `properties[stratified_contraction/marginal_ate__treatment_correct_n8000]:standardized_bias` | 0.2003 | marginal bias in SD at n = 8,000 |
| `properties[stratified_contraction/marginal_ate__treatment_correct_n2000]:coverage` | 0.9300 | marginal coverage at n = 2,000 |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | primary and rung SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | primary and rung SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit. No cell of this study reads it |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit. No cell of this study reads it |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit. No cell of this study reads it |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit. No cell of this study reads it |
| `margin:type_i_ceiling` | 0.1000 | largest supported type-I rate. No cell of this study reads it |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear. No cell of this study reads it |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations. This study has no comparator |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound. This study has no comparator |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound. This study has no comparator |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound. This study has no comparator |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict; the ladder's slope gate ends below it |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit. No cell of this study reads it |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit. No cell of this study reads it |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude. No cell of this study reads it |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 40 | the same bound, in primary replications |

## Limitations

| limit | what it means for use |
| --- | --- |
| the smallest stratum's treated-mean SE is low | the mean SE for `ey[1][V=2]` falls about 9% below the empirical SD (SE ratio 0.9106, 99% interval 0.8862 to 0.9373). The shipped logit interval still covers 0.93975, and the normal-reference interval on the same estimates covers 0.92775. Support row `D13` supports the default stratified fit's Wald intervals and states this reading as a limit |
| the `treatment_correct` bias is a finite-sample term | the marginal ATE carries 0.40 SD of bias at n = 2,000 and 0.20 SD at 8,000; it contracts faster than n^-1/2, consistent with second order, but is not negligible at these sizes |
| one stratified binary law with GLM nuisance learners | other stratum counts, outcome types, covariate laws and flexible learners have no witness here |
| complete, unweighted, independent data at ten folds | the study measures no missing data, weights, clusters, fold repeats or bands |
| no comparator | no maintained implementation fits the foldwise construction |

## Scope of the checks

The smallest-stratum treated mean ey[1][V=2] (about 400 rows) covers 0.93975 (99% interval 0.9294
to 0.9490) under the shipped logit interval, but its standard error is low: SE ratio 0.9106 (99%
interval 0.8862 to 0.9373), and the normal-reference logit interval on the same estimates covers
0.92775 (stratified-drtmle-foldwise).

The treatment_correct bias is a finite-sample limit: the marginal ATE reads 0.40, 0.27 and 0.20 SD
at n = 2,000, 4,000 and 8,000, and the marginal and v1 biases contract faster than n^-1/2,
consistent with second order (stratified-drtmle-foldwise. X8-drtmle-one-sided-bias).

## Reproduction

The [manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/stratified_drtmle_foldwise/manifest.json)
records the seeds, the margins, the estimator configuration, the source hashes and the result
hashes. Run `python -m tests.canonical.stratified_drtmle_foldwise.regenerate --output <scratch>`
to regenerate the artifacts under the declared run form. The
[run log](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/stratified_drtmle_foldwise/run.log)
records the declared run. The
[property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/stratified_drtmle_foldwise/properties.csv)
carry every published property row.

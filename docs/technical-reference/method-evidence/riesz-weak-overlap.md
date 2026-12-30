# Riesz TMLE under weak overlap

**Recorded before** X151's F5 and F18, the smaller sparse-arm leverage correction and the
calibrated variance propensity. A paired probe of one draw of both versions moves the standard
errors by factors of 0.929 to 1.000, and no passing verdict turns red when the committed rows are
rescaled by them, so the result stands.
The [recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). 310 committed draws were fitted at both versions:
300 ordinary ones, 300 of each cell read, and 10 chosen because they may come near the floor. The
change moves 25 of them. It shifts an estimate by at most 0.025 standard errors and a cell's average
standard error by less than 0.01 percent. No sampled interval changes whether it covers, so the
result stands.

This study measures `RieszTMLE` (`method="riesz_tmle"`) on the ATE as overlap weakens, with the
analytic and the direct representer ([Riesz-representer TMLE](../riesz-tmle.md)). It gates two
things: the shipped extreme-representer flag, `Tails.extreme`, fires under severe overlap and
stays quiet under moderate overlap, and the Wald interval keeps its coverage floor under moderate
overlap. The weak and severe rungs are reported with no verdict. Every fit is cross-fitted on ten
folds.

**No canonical implementation is compared.** No external package reports this flag. A zero-row
equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| law | law WO of `tests/studies/_riesz_laws.py`, law PL with the overlap scale $s$ at 1, 1.8 and 2.6 (moderate, weak and severe). The smallest true propensity is 0.109, 0.022 and 0.0042, $\operatorname{expit}(-2.1 s)$. n = 2,000 throughout |
| estimand | the ATE |
| analytic arm | correct outcome and propensity GLMs, with the shipped default propensity bounds |
| direct arm | the correct outcome GLM and the direct representer on the default cosine dictionary and tuning |
| flag | per draw and arm, `Tails.extreme` on any stage, the flag a user reads in `result.diagnostics.nuisance_models().representer_frame()`. It fires when the Kish share of the weighted representer falls below its shipped threshold or one row's leverage exceeds its shipped threshold |
| study statistics | per draw and arm, the largest $|\alpha|$ over its median, the share of $|\alpha| > 20$ and the Kish share, with thresholds fixed from the pilot before the run (12.08, 0.00084 and 0.615). Their firing rate is reported beside the flag's, with no verdict |
| primary | the analytic arm at the moderate rung, 1,200 draws, with the shared bias, coverage-floor and SE-ratio screen verdicts |
| properties | 3,200 draws per rung, on streams named by rung, size and replicate |
| seeds | `seed=20261475` and `resampling_seed=20261476` |
| policy | `gated` |

The reading was declared before the run, in the docstring of
[`tests/studies/riesz_weak_overlap.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/riesz_weak_overlap.py).
The study gates no calibration row, so any red cell would have been a defect suspect.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law WO at overlap scale 1 (moderate, smallest true propensity 0.109), n = 2,000; correct outcome and propensity GLMs with the shipped propensity bounds | `ate` | average treatment effect | `cleverly` `RieszTMLE` (`method="riesz_tmle"`), analytic representer, ten folds | -0.0019 to 0.0016 | 0.9542 | 1.0032 | pass |
<!-- /generated -->

## Theory properties

| family | what it asks | how it fails |
| --- | --- | --- |
| `diagnostic_response` | does the shipped flag fire under severe overlap and stay quiet under moderate overlap, for both representers | the exact 99% lower bound of the severe firing rate falls below 0.80, or the upper bound of the moderate firing rate exceeds 0.10 |
| `coverage_floor` | does the Wald interval keep 90% coverage at the moderate rung | the exact 99% lower bound of coverage falls below 0.90 |
| `oracle_condition` | does the oracle term of the control-variate reading have the efficient variance and mean zero on the moderate rung's draws | the pooled variance ratio is more than 0.005 from 1, or the mean is more than 4 SEs from 0 |
| `reported` | bias, coverage and SE ratio at the weak and severe rungs | no verdict |

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `coverage_floor` | `analytic_moderate` | positive | average treatment effect on law WO at overlap scale 1 (smallest true propensity 0.109), n = 2,000: correct outcome GLM, analytic representer from the correct propensity GLM | exact 99% lower bound of coverage at least 0.90 | coverage 0.9348 to 0.9557 | pass |
| `coverage_floor` | `direct_moderate` | positive | average treatment effect on law WO at overlap scale 1 (smallest true propensity 0.109), n = 2,000: correct outcome GLM, direct representer on the default cosine dictionary | exact 99% lower bound of coverage at least 0.90 | coverage 0.9233 to 0.9460 | pass |
| `diagnostic_response` | `analytic_moderate` | positive | average treatment effect on law WO at overlap scale 1 (smallest true propensity 0.109), n = 2,000: correct outcome GLM, analytic representer from the correct propensity GLM: the share of draws on which Tails.extreme fires on any stage | exact 99% upper bound of the firing rate at most 0.10 | firing rate 0.000313, 99% interval 0.000002 to 0.0023, study statistics 0 | pass |
| `diagnostic_response` | `analytic_severe` | positive | average treatment effect on law WO at overlap scale 2.6 (smallest true propensity 0.0042), n = 2,000: correct outcome GLM, analytic representer from the correct propensity GLM: the share of draws on which Tails.extreme fires on any stage | exact 99% lower bound of the firing rate at least 0.80 | firing rate 0.9991, 99% interval 0.9966 to 0.9999, study statistics 1 | pass |
| `diagnostic_response` | `direct_moderate` | positive | average treatment effect on law WO at overlap scale 1 (smallest true propensity 0.109), n = 2,000: correct outcome GLM, direct representer on the default cosine dictionary: the share of draws on which Tails.extreme fires on any stage | exact 99% upper bound of the firing rate at most 0.10 | firing rate 0.0100, 99% interval 0.0060 to 0.0155, study statistics 0.0034 | pass |
| `diagnostic_response` | `direct_severe` | positive | average treatment effect on law WO at overlap scale 2.6 (smallest true propensity 0.0042), n = 2,000: correct outcome GLM, direct representer on the default cosine dictionary: the share of draws on which Tails.extreme fires on any stage | exact 99% lower bound of the firing rate at least 0.80 | firing rate 0.9978, 99% interval 0.9947 to 0.9994, study statistics 1 | pass |
| `oracle_condition` | `analytic_moderate` | positive | average treatment effect on law WO at overlap scale 1 (smallest true propensity 0.109), n = 2,000: correct outcome GLM, analytic representer from the correct propensity GLM | the pooled variance of the oracle term over the variance of the influence curve at the truth within 0.005 of 1, and its mean within 4 SEs of 0 | variance ratio 0.9991, mean -0.7694 SEs | pass |
| `oracle_condition` | `direct_moderate` | positive | average treatment effect on law WO at overlap scale 1 (smallest true propensity 0.109), n = 2,000: correct outcome GLM, direct representer on the default cosine dictionary | the pooled variance of the oracle term over the variance of the influence curve at the truth within 0.005 of 1, and its mean within 4 SEs of 0 | variance ratio 0.9991, mean -0.7694 SEs | pass |
| `reported` | `analytic_severe` | diagnostic | average treatment effect on law WO at overlap scale 2.6 (smallest true propensity 0.0042), n = 2,000: correct outcome GLM, analytic representer from the correct propensity GLM | reported with no verdict | bias -0.0030 to 0.000652, coverage 0.9656 to 0.9805, SE ratio 1.0942 | reported |
| `reported` | `analytic_weak` | diagnostic | average treatment effect on law WO at overlap scale 1.8 (smallest true propensity 0.022), n = 2,000: correct outcome GLM, analytic representer from the correct propensity GLM | reported with no verdict | bias -0.0018 to 0.000885, coverage 0.9530 to 0.9706, SE ratio 1.0360 | reported |
| `reported` | `direct_severe` | diagnostic | average treatment effect on law WO at overlap scale 2.6 (smallest true propensity 0.0042), n = 2,000: correct outcome GLM, direct representer on the default cosine dictionary | reported with no verdict | bias -0.0040 to -0.000629, coverage 0.9565 to 0.9734, SE ratio 1.4655 | reported |
| `reported` | `direct_weak` | diagnostic | average treatment effect on law WO at overlap scale 1.8 (smallest true propensity 0.022), n = 2,000: correct outcome GLM, direct representer on the default cosine dictionary | reported with no verdict | bias -0.0017 to 0.000847, coverage 0.9328 to 0.9540, SE ratio 0.9870 | reported |
<!-- /generated -->

## Result

Every primary verdict and every property cell passed. The flag fired on nearly every severe draw
and on about 1% of moderate draws for the direct representer, and less for the analytic one. At
the moderate rung both representers clear the coverage floor. At the severe rung the reported
coverage is 0.94 for the analytic interval and 0.97 for the direct one, with no verdict.

## Measured values and declared margins

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1200 | primary replications |
| `n` | 2000 | observations per primary replication |
| `independent_tests_total` | 1 | implementation-estimand tests against the truth |
| `independent_tests_passed` | 1 | of those, passing |
| `paired_tests_total` | 0 | no comparator |
| `property_cells_total` | 8 | repeated-sampling property cells |
| `property_cells_passed` | 8 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0049 | largest absolute primary bias in empirical standard deviations |
| `properties[diagnostic_response/direct_severe]:firing_rate` | 0.9978 | share of severe draws on which the flag fired, direct arm |
| `properties[diagnostic_response/analytic_severe]:firing_rate` | 0.9991 | share of severe draws on which the flag fired, analytic arm |
| `properties[diagnostic_response/direct_moderate]:firing_rate` | 0.0100 | share of moderate draws on which the flag fired, direct arm |
| `properties[coverage_floor/direct_moderate]:coverage` | 0.9353 | coverage of the direct interval at the moderate rung |
| `properties[reported/direct_severe]:coverage` | 0.9656 | coverage of the direct interval at the severe rung, reported |
| `properties[reported/analytic_severe]:coverage` | 0.9738 | coverage of the analytic interval at the severe rung, reported |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals, and the family level of the rule |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit. No cell of this study reads it |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit. No cell of this study reads it |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound. No cell of this study reads it |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit. No cell of this study reads it |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit. No cell of this study reads it |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound. No cell of this study reads it |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude. No cell of this study reads it |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear. No cell of this study reads it |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations. No cell of this study reads it |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound. No cell of this study reads it |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict. No cell of this study reads it |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit. No cell of this study reads it |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit. No cell of this study reads it |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:type_i_ceiling` | 0.1000 | the rate a positive cell must bound and a control must exceed. No cell of this study reads it |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 12 | the same bound, in primary replications |

## Support label

Row `RZ01` of `cleverly._support_rows` cites this study, with [`riesz-point`](riesz-point.md) and
[`riesz-direct`](riesz-direct.md), as evidence for the direct fit's moderate-overlap interval. The
study is also the evidence for the shipped flag, which certifies no interval.

## Limits

| limit | what it means for use |
| --- | --- |
| no comparator | the claim rests on exact truths and the response gates |
| one law family with two continuous and one binary covariate, n = 2,000 | other laws and sizes are not measured; the flag's firing rate depends on both |
| the flag is a diagnostic | a quiet flag does not certify an interval, and a firing flag does not say the interval failed. The weak and severe rungs carry no coverage verdict |
| correctly specified GLMs | the arms isolate the estimator. No learner is validated |
| unweighted, unclustered, one fold draw | weights, clusters and `repeats > 1` have no cell |

The causal interpretation requires consistency, conditional exchangeability given the covariates
and positivity, which the severe rung strains.

## Reproduction

[`regenerate.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/riesz_weak_overlap/regenerate.py)
runs the declared study. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/riesz_weak_overlap/manifest.json)
records the seeds, the configuration and the artifact hashes, and
[`run.log`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/riesz_weak_overlap/run.log)
records the declared run at `8a03c449`. The
[property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/riesz_weak_overlap/properties.csv)
carry every published cell.

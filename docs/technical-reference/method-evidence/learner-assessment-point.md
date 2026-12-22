# Learner-assessment readings

**Rerun pending.** Its red row rests on a larger sparse-arm leverage correction than the package
now applies.
The [rerun ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/reruns-pending.md)
identifies the recorded run.

This study validates two readings that `cleverly` prints about a user's own nuisance learners,
not the learners themselves. The first is the subsample ladder of `refute`
(`tests=("subset",)` with `subset_fraction=(0.7, 0.2)`), which compares the reported standard
error with the scatter of refits on random subsets of the rows. The second is the training-size
drift of `result.diagnostics.learners()`, which measures how far the estimate moves when every
model trains on half of its rows. [Learners as nuisance models](../nuisance-learners.md) defines
both readings.

The study asks three questions. Does the ladder separate a pipeline whose interval is known to be
too narrow from one known to work? Does the drift check's $\Delta(1/2)$ agree, data set by data
set, with the same quantity computed by independent study code? What do the drift readings look
like on pipelines of known status? Drift ships as a reading with no flag, so the third question
has no verdict.

**No canonical implementation is compared.** No maintained package computes these readings. The
zero-row equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| law | L1: $W = (W_1, \dots, W_4, B_1, B_2)$, four standard normal covariates and two fair coins; $\operatorname{logit} P(A = 1 \mid W) = -0.3 + 1.1 (1.2 W_1 - W_2 + 0.8 B_1 + 1.2 W_3 B_2 - 0.6 W_3)$; $Y = 0.5 W_1^2 + 0.8 W_2 W_3 + 0.9 W_3 B_2 + 1(W_4 > 0.3) + 0.5 B_1 + A (1 + 0.5 B_2 + 0.4 W_1) + e$ with $e \sim (0.6 + 0.4 \lvert W_1 \rvert) N(0, 1)$, so the ATE is exactly 1.25; $n = 1000$ |
| pipelines | P-ok: a cross-fitted `TMLE` with a degree-2 polynomial GLM and extremely randomized trees in the outcome Super Learner and a pairwise-interaction logistic propensity. P-par: a cross-fitted `TMLE` with the true outcome basis. P-mis: main-terms GLMs. P-ins: an in-sample `TMLE` with a random-forest outcome, whose standard error falls short of its spread. P-slow: a cross-fitted `TMLE` with $k$-nearest-neighbour outcome ($k = \operatorname{round}(n^{0.3})$) and propensity ($k = \operatorname{round}(n^{0.5})$) models, consistent but slow |
| subsample ladder | on 200 data sets each of P-ok and P-ins and 100 of P-par, `refute(tests=("subset",), subset_fraction=(0.7, 0.2), n_replicates=120)`; each rung's $\rho$ and whether its two-sided 5% test rejects |
| drift | on 200 data sets each of P-slow and P-ok and 50 of P-mis, `diagnostics.learners(checks=("drift",))`; $\Delta(1/2)$ in standard errors and its interval |
| tuning sets | 200 further data sets each of P-slow and P-ok, each read by the drift check and by the study code's own $\Delta(1/2)$: the mean of 20 refits with every model trained on a random half of its rows, through the public fitting path |
| P-slow's status | 2,000 direct draws at $n = 1000$ and 2,000 at $n = 4000$ |
| primary rows | P-ok's ATE on 1,000 draws of L1, a sanity row on the law that no verdict reads |
| seeds | `seed=20271301` and `resampling_seed=20271302`; every family draws from its own labelled stream |
| policy | `reporting` |

The law, pipelines, rules, counts and seeds were fixed before the run in
`tests/studies/learner_assessment_point.py`, and `tests/unit/test_learner_assessment_point_design.py`
pins the design numbers.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law L1: four normal covariates and two fair coins, a nonlinear outcome with an effect that varies with W1 and B2 and heteroscedastic noise, n = 1,000 | `ate` | the average treatment effect, exactly 1.25 under L1 | `cleverly` cross-fitted `TMLE` of pipeline P-ok (a degree-2 polynomial GLM and extremely randomized trees in the outcome Super Learner, a pairwise-interaction logistic propensity), the primary phase of the learner-assessment study: a sanity row on the law | -0.0066 to 0.0124 | 0.9870 | 1.1554 | **fail** |
<!-- /generated -->

## Theory properties

| family | what it asks | how it fails |
| --- | --- | --- |
| `learner_ladder` | does P-ins reject at the 0.7 rung at a rate of at least 0.80, with its 95% Clopper-Pearson interval above P-ok's; and does a stored SE scaled by 0.8 move every $\rho$ by exactly 1.25 | P-ins's rate below 0.80 or its interval overlapping P-ok's; any $\rho$ off the identity. The other rungs are reported only |
| `learner_drift_tuning` | over the 400 tuning data sets, does the least-squares slope of the drift check's $\Delta(1/2)$ on the study code's, within each pipeline, have a 95% HC1 interval above 0 | the interval reaches 0, or more than 10% of 200 within-pipeline permutations of the check's $\Delta$ pass the same rule (the mutation control) |
| `learner_drift` | the drift readings on P-slow, P-ok and P-mis, and the share of data sets whose $\Delta(1/2)$ interval lies beyond 0.1 standard errors | reported with no verdict: drift ships as a reading |
| `learner_slow_status` | P-slow's bias, SE ratio and coverage at $n = 1000$ and $n = 4000$ | reported with no verdict |

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `learner_drift` | `P-mis__blind_spot` | diagnostic | P-mis, main-terms GLMs, biased: whether the drift record states that a model that settles on the wrong answer does not drift | reported with no verdict | stated on a share 1 of data sets | reported |
| `learner_drift` | `P-mis__delta_half` | diagnostic | P-mis, main-terms GLMs, biased: the drift check's Delta(1/2) in SE, and whether its interval lies beyond 0.1 | reported with no verdict | share beyond 0.1 0, 99% interval 0 to 0.1005, mean Delta(1/2) -0.0071 | reported |
| `learner_drift` | `P-ok__base` | diagnostic | P-ok, a cross-fitted TMLE known to work at n = 1,000: the base fit's ATE beside the drift reading | reported with no verdict | bias -0.0274 to 0.0160, coverage 0.9450 | reported |
| `learner_drift` | `P-ok__delta_half` | diagnostic | P-ok, a cross-fitted TMLE known to work at n = 1,000: the drift check's Delta(1/2) in SE, and whether its interval lies beyond 0.1 | reported with no verdict | share beyond 0.1 0.1750, 99% interval 0.1118 to 0.2542, mean Delta(1/2) 0.0294 | reported |
| `learner_drift` | `P-slow__base` | diagnostic | P-slow, a cross-fitted nearest-neighbour TMLE, consistent but slow: the base fit's ATE beside the drift reading | reported with no verdict | bias 0.0306 to 0.0677, coverage 0.8800 | reported |
| `learner_drift` | `P-slow__delta_half` | diagnostic | P-slow, a cross-fitted nearest-neighbour TMLE, consistent but slow: the drift check's Delta(1/2) in SE, and whether its interval lies beyond 0.1 | reported with no verdict | share beyond 0.1 0.6350, 99% interval 0.5424 to 0.7210, mean Delta(1/2) 0.1888 | reported |
| `learner_drift_tuning` | `P-ok__study` | diagnostic | P-ok, a cross-fitted TMLE known to work at n = 1,000: the study code's own Delta(1/2), the mean of 20 half-share refits through the public fitting path | reported with no verdict | mean Delta(1/2) 0.0311 SE | reported |
| `learner_drift_tuning` | `P-ok__tool` | positive | P-ok, a cross-fitted TMLE known to work at n = 1,000: the drift check's Delta(1/2) on a tuning data set | the within-pipeline least-squares slope of the tool's Delta on the study code's has a 95% HC1 interval above 0, and at most 10% of 200 within-pipeline permutations pass the same rule | mean Delta(1/2) 0.0267 SE | pass |
| `learner_drift_tuning` | `P-slow__study` | diagnostic | P-slow, a cross-fitted nearest-neighbour TMLE, consistent but slow: the study code's own Delta(1/2), the mean of 20 half-share refits through the public fitting path | reported with no verdict | mean Delta(1/2) 0.1119 SE | reported |
| `learner_drift_tuning` | `P-slow__tool` | positive | P-slow, a cross-fitted nearest-neighbour TMLE, consistent but slow: the drift check's Delta(1/2) on a tuning data set | the within-pipeline least-squares slope of the tool's Delta on the study code's has a 95% HC1 interval above 0, and at most 10% of 200 within-pipeline permutations pass the same rule | mean Delta(1/2) 0.1050 SE | pass |
| `learner_ladder` | `P-ins__small` | diagnostic | P-ins, an in-sample TMLE with a random-forest outcome, whose SE falls short: the rejection rate of the subset test at the 0.2 rung (120 refits) | reported with no verdict | rejection rate 1, 99% interval 0.9739 to 1, mean rho 1.8734 | reported |
| `learner_ladder` | `P-ins__top` | positive | P-ins, an in-sample TMLE with a random-forest outcome, whose SE falls short: the rejection rate of the subset test at the 0.7 rung (120 refits) | rate at least 0.80, and its 95% Clopper-Pearson interval lies above P-ok's | rejection rate 1, 99% interval 0.9739 to 1, mean rho 1.8072 | pass |
| `learner_ladder` | `P-ok__scaled_top` | positive | P-ok, a cross-fitted TMLE known to work at n = 1,000: the 0.7 rung's rho read again with the stored SE scaled by 0.8 | every rho moves by exactly 1.25 (relative tolerance 1e-9) | mean rho 1.1644 | pass |
| `learner_ladder` | `P-ok__small` | diagnostic | P-ok, a cross-fitted TMLE known to work at n = 1,000: the rejection rate of the subset test at the 0.2 rung (120 refits) | reported with no verdict | rejection rate 0.6250, 99% interval 0.5321 to 0.7118, mean rho 0.8534 | reported |
| `learner_ladder` | `P-ok__top` | diagnostic | P-ok, a cross-fitted TMLE known to work at n = 1,000: the rejection rate of the subset test at the 0.7 rung (120 refits) | reported with no verdict | rejection rate 0.4400, 99% interval 0.3495 to 0.5335, mean rho 0.9315 | reported |
| `learner_ladder` | `P-par__small` | diagnostic | P-par, a cross-fitted TMLE with the true outcome basis: the rejection rate of the subset test at the 0.2 rung (120 refits) | reported with no verdict | rejection rate 0.7700, 99% interval 0.6451 to 0.8682, mean rho 0.7639 | reported |
| `learner_ladder` | `P-par__top` | diagnostic | P-par, a cross-fitted TMLE with the true outcome basis: the rejection rate of the subset test at the 0.7 rung (120 refits) | reported with no verdict | rejection rate 0.4500, 99% interval 0.3219 to 0.5830, mean rho 0.9165 | reported |
| `learner_slow_status` | `P-slow__n1000` | diagnostic | P-slow, a cross-fitted nearest-neighbour TMLE, consistent but slow: its ATE and SE on 2,000 direct draws at n = 1,000 | reported with no verdict | bias 0.0466 to 0.0579, coverage 0.8750, SE ratio 0.8956 | reported |
| `learner_slow_status` | `P-slow__n4000` | diagnostic | P-slow, a cross-fitted nearest-neighbour TMLE, consistent but slow: its ATE and SE on 2,000 direct draws at n = 4,000 | reported with no verdict | bias 0.0373 to 0.0435, coverage 0.7940, SE ratio 0.7965 | reported |
<!-- /generated -->

## Result

Every gated rule passed. The ladder separates the in-sample pipeline P-ins from the working
pipeline P-ok at the 0.7 rung: P-ins rejects on all 200 data sets, against 0.4400 for P-ok, and
the scaled-SE identity holds on every refit. The drift check's $\Delta(1/2)$ agrees with the
study code's own, data set by data set, within each pipeline, and the permutation control stays
below its ceiling.

The ladder's test is not a test of a learner at its nominal 5% size. On pipelines known to work it
rejects often: 0.4400 of P-ok's data sets and 0.4500 of P-par's at the 0.7 rung, and 0.6250 and
0.7700 at the 0.2 rung. A rejection on its own therefore does not say that a learner fails. What
the study supports is the separation: an in-sample fit whose standard error falls well short
rejects on every data set.

Drift reads as declared. The slow pipeline's direct simulation confirms its status: its coverage
is 0.8750 at $n = 1000$ and 0.7940 at $n = 4000$, with a bias interval above 0 at both sizes. Its
$\Delta(1/2)$ lies beyond 0.1 standard errors on 0.6350 of its data sets, against 0.1750 for P-ok,
so the share differs but neither is near the counts a flag would need. The biased P-mis does not
drift (share 0), and its record states that blind spot on every data set.

The primary sanity row reads over-wide. P-ok's interval on 1,000 draws of L1 covers 0.9870, and
its SE ratio is 1.1554, with a 99% interval of 1.0896 to 1.2311 that crosses the 1.20 screen, so
the row reads red. Its bias stays equivalent to 0. The arm leverage correction widens this
interval; before it, the same draws covered 0.9550 with an SE ratio of 1.0467. No verdict reads
the row. X151-F5 owns it in the [red-cell ledger](red-cells.md) until the declared study of
0.2.12 ([F44](../../roadmap.md#f44-inverse-propensity-arm-intervals-below-the-support-floor))
replaces the correction.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | primary replications |
| `n` | 1000 | observations per primary replication |
| `independent_tests_total` | 1 | primary tests against truth |
| `independent_tests_passed` | 0 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 4 | repeated-sampling property cells |
| `property_cells_passed` | 4 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0249 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9870 | lowest measured primary-study coverage |
| `properties[learner_ladder/P-ins__top]:rejection_rate` | 1 | P-ins's rejection rate at the 0.7 rung |
| `properties[learner_ladder/P-ok__top]:rejection_rate` | 0.4400 | P-ok's rejection rate at the 0.7 rung |
| `properties[learner_ladder/P-par__top]:rejection_rate` | 0.4500 | P-par's rejection rate at the 0.7 rung |
| `properties[learner_ladder/P-ok__small]:rejection_rate` | 0.6250 | P-ok's rejection rate at the 0.2 rung |
| `properties[learner_ladder/P-par__small]:rejection_rate` | 0.7700 | P-par's rejection rate at the 0.2 rung |
| `properties[learner_drift/P-slow__delta_half]:rejection_rate` | 0.6350 | share of P-slow's data sets beyond 0.1 SE |
| `properties[learner_drift/P-ok__delta_half]:rejection_rate` | 0.1750 | share of P-ok's data sets beyond 0.1 SE |
| `properties[learner_drift/P-mis__delta_half]:rejection_rate` | 0 | share of P-mis's data sets beyond 0.1 SE |
| `properties[learner_slow_status/P-slow__n1000]:coverage` | 0.8750 | P-slow's coverage at n = 1,000 |
| `properties[learner_slow_status/P-slow__n4000]:coverage` | 0.7940 | P-slow's coverage at n = 4,000 |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:type_i_ceiling` | 0.1000 | type-I ceiling of the shared rules. No cell of this study reads it |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear. No cell of this study reads it; the ladder's floor of 0.80 is the study's own |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit. No cell of this study reads it |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit. No cell of this study reads it |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit. No cell of this study reads it |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit. No cell of this study reads it |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:subject_failure_bound` | 0.0100 | share of `cleverly` fits a cell may lose |
| `margin:subject_failures_allowed` | 10 | `cleverly` fits a cell may lose |

## Limitations

| limitation | what it means for use |
| --- | --- |
| The row publishes under the reporting policy, not gated | The fast tier recomputes each verdict and does not fail on a red one |
| P-ok's interval is conservative after the arm leverage correction | Its sanity row covers 0.9870 with an SE ratio of 1.1554, so the standard error these readings compare against runs wide. X151-F5 owns it |
| There is no cross-implementation evidence | No maintained package computes these readings |
| One law, one sample size and five pipelines | The readings depend on the learners, the law and $n$. The study shows what the readings do on pipelines of known status, not that they detect every failing learner |
| The ladder rejects often on working pipelines | At $n = 1000$ the subset test rejected on 0.4400 to 0.7700 of the data sets of P-ok and P-par. Read a rejection beside the size of $\rho$ and the other checks, not as a verdict |
| Drift has no flag | No threshold on $\Delta(1/2)$ separated the slow pipeline from the working one at $n = 1000$, so the check reports the move and leaves the judgement to the user |
| A learner that settles on the wrong answer does not drift | P-mis is biased and its models are stable, so drift cannot show its bias. The check states this on every record |
| Point treatment only | The study reads point-treatment TMLE fits of a yes-or-no or categorical treatment. A continuous dose and a longitudinal fit have their own studies ([dose](learner-assessment-dose.md), [longitudinal](learner-assessment-longitudinal.md)), and other fits refuse the readings |

## Reproduction

The [fixture README](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_point/README.md)
gives the regeneration command. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_point/manifest.json)
records the seeds, margins, law, source hashes, and result hashes. The
[replications](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_point/replicates.parquet)
and [property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_point/properties.csv)
carry every published row.

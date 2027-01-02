# Tuned caps and fitted policies at a point treatment

**Recorded before** the [outcome floor](../point-treatment-tmle.md#the-outcome-floor) that targeting
resolves from the outcome (X337). A paired screen of the first five draws of each cell at both
versions moves an estimate by at most 0.0007 standard errors and a cell's average standard error by
less than 0.01 percent, and changes the coverage of no interval, so the result stands. The
[recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

This study validates a modified treatment policy at a point treatment whose cap is tuned on the
data, and a fitted policy at a point treatment. The policy is `Shift(1.0, cap=DoseQuantile(q))`,
fitted by `TMLE`. The study covers this policy in five settings: baseline strata, an outcome
missing at random, a binary intermediate, and a dose with a declared atom. It also covers a
`FittedPolicy` on the fold-average target. The
[modified treatment policies at a node](../longitudinal-tmle.md#modified-treatment-policies-at-a-node)
section states the estimator and its conditions.
[`mtp-tuning`](mtp-tuning.md) covers the same caps at a longitudinal node.

No other implementation fits the tuning term of a tuned cap or the fold-average target of a
fitted policy. The study therefore has no comparator and no pending reference. The publication
policy is `reporting`. A red cell would stay red on this page and in the
[red-cell ledger](red-cells.md), with the owner `point-mtp-tuning-calibration`.

| part | what it is | status |
| --- | --- | --- |
| Python property evidence | exact laws by quadrature, interval calibration of ten rows with their controls | the tables below give the verdicts. It decides whether the method ships |
| comparator runs | none | no implementation fits these targets, so the row rests on the other two columns |

## What was compared

The primary phase draws 1,000 samples of 2,000 rows from the base law and fits the base cell.

| scenario | subject |
| --- | --- |
| `population_quantile_tmle` | `TMLE` in sample, population target, a `DoseQuantile(0.5)` cap, the oracle density on the density route |

The point law (`tests/law_q_point_tuning.py`) is the first node of the law of `mtp-tuning`. The
baseline $W$ is a truncated normal, the dose $A$ is normal given $W$, and a Beta law draws the
outcome. The policy adds 1 to the dose, and holds the dose when the sum passes the cap. Each
setting extends the law in one direction, and the implementation never enters the law module.

| setting | law | parameter |
| --- | --- | --- |
| strata | strata $S = 1\{W > -0.5\} + 1\{W > 0.5\}$, the cap tuned within each stratum | each stratum's mean, and the marginal mean $\sum_s P(S = s)\Psi_s$, at n = 6,000 |
| missing | the outcome observed with a probability that reads the dose and $W$ | the full-data mean, with the cap tuned on every row |
| intermediate | a binary $Z$ given $A$ and $W$, and an outcome that reads $Z$ | the mean with $Z$ set to 0, and to 1 |
| atoms | a dose with a declared atom, the cap at $q = 0.8$ | the population mean, with the atom term of the cap derivative |
| fitted | a `FittedPolicy` whose shift is chosen on each fold's training rows | the mean over folds of $\Phi(\delta_v)$. The truth varies by replication |

The claims are the property cells. Each curve is written longhand, with the tuning term
$\partial\Phi\,\mathrm{IF}$ of the cap, and the design test checks it against the pathwise
derivative.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| point law Q with a dose-quantile cap at q = 0.5, TMLE in sample, the oracle density | `ey_policy[tuned]` | mean outcome under the plan add 1 to the dose where the result stays below the tuned cap | `cleverly` point TMLE under a shift with a tuned cap, and under a fitted policy | -0.000894 to 0.000806 | 0.9520 | 1.0336 | pass |
<!-- /generated -->

## Agreement with the canonical implementation

None claimed. No canonical implementation is compared, because no other implementation fits the tuning term of a tuned cap or a fitted policy's fold-average target. [0/0 external comparisons; the row rests on the other two columns]

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `interval_calibration` | `fold_average_fitted_tau2__correctly_specified` | positive | the fold-average target of a fitted policy, five cross-fitted folds: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9418 to 0.9596, SE ratio 0.9745 to 1.0336 | pass |
| `interval_calibration` | `fold_average_fitted_tau2__noise_control` | control | the fold-average target of a fitted policy, five cross-fitted folds: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8258 to 0.8558, SE ratio 0.6902 to 0.7327 | pass |
| `interval_calibration` | `fold_average_fitted_tau2__shrunken_se_control` | control | the fold-average target of a fitted policy, five cross-fitted folds: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8142 to 0.8450, SE ratio 0.6827 to 0.7237 | pass |
| `interval_calibration` | `population_quantile_atoms_tau2__correctly_specified` | positive | the population target of the dose-quantile cap at q = 0.8 on a dose with a declared atom: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9423 to 0.9601, SE ratio 0.9778 to 1.0382 | pass |
| `interval_calibration` | `population_quantile_atoms_tau2__noise_control` | control | the population target of the dose-quantile cap at q = 0.8 on a dose with a declared atom: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8126 to 0.8436, SE ratio 0.6838 to 0.7247 | pass |
| `interval_calibration` | `population_quantile_atoms_tau2__shrunken_se_control` | control | the population target of the dose-quantile cap at q = 0.8 on a dose with a declared atom: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8178 to 0.8484, SE ratio 0.6850 to 0.7275 | pass |
| `interval_calibration` | `population_quantile_atoms_tau2__term_dropped_control` | control | the population target of the dose-quantile cap at q = 0.8 on a dose with a declared atom: the reported standard error omits the tuning term of the curve | the SE-ratio interval must fall below the calibration band | coverage 0.8432 to 0.8719, SE ratio 0.7259 to 0.7696 | pass |
| `interval_calibration` | `population_quantile_level0_tau2__correctly_specified` | positive | the population target of the dose-quantile cap with the binary intermediate set to 0: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9377 to 0.9562, SE ratio 0.9738 to 1.0304 | pass |
| `interval_calibration` | `population_quantile_level0_tau2__noise_control` | control | the population target of the dose-quantile cap with the binary intermediate set to 0: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8142 to 0.8450, SE ratio 0.6830 to 0.7228 | pass |
| `interval_calibration` | `population_quantile_level0_tau2__shrunken_se_control` | control | the population target of the dose-quantile cap with the binary intermediate set to 0: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8098 to 0.8409, SE ratio 0.6814 to 0.7213 | pass |
| `interval_calibration` | `population_quantile_level0_tau2__term_dropped_control` | control | the population target of the dose-quantile cap with the binary intermediate set to 0: the reported standard error omits the tuning term of the curve | the SE-ratio interval must fall below the calibration band | coverage 0.7768 to 0.8100, SE ratio 0.6292 to 0.6658 | pass |
| `interval_calibration` | `population_quantile_level1_tau2__correctly_specified` | positive | the population target of the dose-quantile cap with the binary intermediate set to 1: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9402 to 0.9582, SE ratio 0.9760 to 1.0330 | pass |
| `interval_calibration` | `population_quantile_level1_tau2__noise_control` | control | the population target of the dose-quantile cap with the binary intermediate set to 1: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8209 to 0.8513, SE ratio 0.6937 to 0.7335 | pass |
| `interval_calibration` | `population_quantile_level1_tau2__shrunken_se_control` | control | the population target of the dose-quantile cap with the binary intermediate set to 1: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8095 to 0.8407, SE ratio 0.6827 to 0.7226 | pass |
| `interval_calibration` | `population_quantile_level1_tau2__term_dropped_control` | control | the population target of the dose-quantile cap with the binary intermediate set to 1: the reported standard error omits the tuning term of the curve | the SE-ratio interval must fall below the calibration band | coverage 0.7560 to 0.7903, SE ratio 0.6075 to 0.6426 | pass |
| `interval_calibration` | `population_quantile_missing_tau2__correctly_specified` | positive | the population target of the dose-quantile cap, the outcome missing at random given the dose: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9404 to 0.9585, SE ratio 0.9733 to 1.0324 | pass |
| `interval_calibration` | `population_quantile_missing_tau2__noise_control` | control | the population target of the dose-quantile cap, the outcome missing at random given the dose: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8183 to 0.8489, SE ratio 0.6860 to 0.7266 | pass |
| `interval_calibration` | `population_quantile_missing_tau2__respondent_truth_control` | control | the population target of the dose-quantile cap, the outcome missing at random given the dose: the rows are scored on the mean under a cap at the respondents' dose quantile | the coverage interval must fall below the calibration band | coverage 0.3228 to 0.3616, SE ratio 0.9732 to 1.0319 | pass |
| `interval_calibration` | `population_quantile_missing_tau2__shrunken_se_control` | control | the population target of the dose-quantile cap, the outcome missing at random given the dose: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8152 to 0.8460, SE ratio 0.6823 to 0.7232 | pass |
| `interval_calibration` | `population_quantile_missing_tau2__term_dropped_control` | control | the population target of the dose-quantile cap, the outcome missing at random given the dose: the reported standard error omits the tuning term of the curve | the SE-ratio interval must fall below the calibration band | coverage 0.7601 to 0.7942, SE ratio 0.6046 to 0.6409 | pass |
| `interval_calibration` | `population_quantile_strata_marginal_tau2__correctly_specified` | positive | the marginal row of the dose-quantile cap tuned within each baseline stratum, at n = 6,000: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9388 to 0.9571, SE ratio 0.9747 to 1.0320 | pass |
| `interval_calibration` | `population_quantile_strata_marginal_tau2__noise_control` | control | the marginal row of the dose-quantile cap tuned within each baseline stratum, at n = 6,000: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8321 to 0.8616, SE ratio 0.7056 to 0.7485 | pass |
| `interval_calibration` | `population_quantile_strata_marginal_tau2__shrunken_se_control` | control | the marginal row of the dose-quantile cap tuned within each baseline stratum, at n = 6,000: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8132 to 0.8441, SE ratio 0.6825 to 0.7220 | pass |
| `interval_calibration` | `population_quantile_strata_marginal_tau2__term_dropped_control` | control | the marginal row of the dose-quantile cap tuned within each baseline stratum, at n = 6,000: the reported standard error omits the tuning term of the curve | the SE-ratio interval must fall below the calibration band | coverage 0.8461 to 0.8745, SE ratio 0.7329 to 0.7750 | pass |
| `interval_calibration` | `population_quantile_stratum0_tau2__correctly_specified` | positive | the stratum S = 0 row of the dose-quantile cap tuned within each baseline stratum: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9367 to 0.9553, SE ratio 0.9724 to 1.0315 | pass |
| `interval_calibration` | `population_quantile_stratum0_tau2__noise_control` | control | the stratum S = 0 row of the dose-quantile cap tuned within each baseline stratum: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8137 to 0.8445, SE ratio 0.6858 to 0.7257 | pass |
| `interval_calibration` | `population_quantile_stratum0_tau2__pooled_tuner_truth_control` | control | the stratum S = 0 row of the dose-quantile cap tuned within each baseline stratum: the stratum row is scored on its mean under a cap at the pooled dose quantile | the coverage interval must fall below the calibration band | coverage 0 to 0.0013, SE ratio 0.9724 to 1.0321 | pass |
| `interval_calibration` | `population_quantile_stratum0_tau2__shrunken_se_control` | control | the stratum S = 0 row of the dose-quantile cap tuned within each baseline stratum: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8256 to 0.8556, SE ratio 0.6809 to 0.7224 | pass |
| `interval_calibration` | `population_quantile_stratum0_tau2__term_dropped_control` | control | the stratum S = 0 row of the dose-quantile cap tuned within each baseline stratum: the reported standard error omits the tuning term of the curve | the SE-ratio interval must fall below the calibration band | coverage 0.8657 to 0.8924, SE ratio 0.7628 to 0.8096 | pass |
| `interval_calibration` | `population_quantile_stratum1_tau2__correctly_specified` | positive | the stratum S = 1 row of the dose-quantile cap tuned within each baseline stratum: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9337 to 0.9527, SE ratio 0.9515 to 1.0060 | pass |
| `interval_calibration` | `population_quantile_stratum1_tau2__noise_control` | control | the stratum S = 1 row of the dose-quantile cap tuned within each baseline stratum: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8258 to 0.8558, SE ratio 0.6971 to 0.7399 | pass |
| `interval_calibration` | `population_quantile_stratum1_tau2__shrunken_se_control` | control | the stratum S = 1 row of the dose-quantile cap tuned within each baseline stratum: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.7943 to 0.8264, SE ratio 0.6656 to 0.7036 | pass |
| `interval_calibration` | `population_quantile_stratum1_tau2__term_dropped_control` | control | the stratum S = 1 row of the dose-quantile cap tuned within each baseline stratum: the reported standard error omits the tuning term of the curve | the SE-ratio interval must fall below the calibration band | coverage 0.7468 to 0.7816, SE ratio 0.5877 to 0.6222 | pass |
| `interval_calibration` | `population_quantile_stratum2_tau2__correctly_specified` | positive | the stratum S = 2 row of the dose-quantile cap tuned within each baseline stratum: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9391 to 0.9573, SE ratio 0.9753 to 1.0331 | pass |
| `interval_calibration` | `population_quantile_stratum2_tau2__noise_control` | control | the stratum S = 2 row of the dose-quantile cap tuned within each baseline stratum: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8147 to 0.8455, SE ratio 0.6800 to 0.7224 | pass |
| `interval_calibration` | `population_quantile_stratum2_tau2__pooled_tuner_truth_control` | control | the stratum S = 2 row of the dose-quantile cap tuned within each baseline stratum: the stratum row is scored on its mean under a cap at the pooled dose quantile | the coverage interval must fall below the calibration band | coverage 0 to 0.0013, SE ratio 0.9739 to 1.0337 | pass |
| `interval_calibration` | `population_quantile_stratum2_tau2__shrunken_se_control` | control | the stratum S = 2 row of the dose-quantile cap tuned within each baseline stratum: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8207 to 0.8510, SE ratio 0.6818 to 0.7232 | pass |
| `interval_calibration` | `population_quantile_stratum2_tau2__term_dropped_control` | control | the stratum S = 2 row of the dose-quantile cap tuned within each baseline stratum: the reported standard error omits the tuning term of the curve | the SE-ratio interval must fall below the calibration band | coverage 0.7758 to 0.8090, SE ratio 0.6145 to 0.6519 | pass |
| `interval_calibration` | `population_quantile_tau2__correctly_specified` | positive | the population target of the dose-quantile cap, in sample: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9467 to 0.9637, SE ratio 1.0023 to 1.0604 | pass |
| `interval_calibration` | `population_quantile_tau2__noise_control` | control | the population target of the dose-quantile cap, in sample: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8155 to 0.8462, SE ratio 0.6844 to 0.7242 | pass |
| `interval_calibration` | `population_quantile_tau2__shrunken_se_control` | control | the population target of the dose-quantile cap, in sample: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8214 to 0.8518, SE ratio 0.7017 to 0.7426 | pass |
| `interval_calibration` | `population_quantile_tau2__term_dropped_control` | control | the population target of the dose-quantile cap, in sample: the reported standard error omits the tuning term of the curve | the SE-ratio interval must fall below the calibration band | coverage 0.7650 to 0.7988, SE ratio 0.6198 to 0.6550 | pass |
<!-- /generated -->

Each positive has a shrunken-SE control and a noise control. The population rows also have
controls that remove or replace a part of the construction.

| control | rows | what it changes | how it fails |
| --- | --- | --- | --- |
| `term_dropped_control` | every population row | the standard error of the curve without the tuning term | SE ratio below the band |
| `pooled_tuner_truth_control` | strata 0 and 2 | the truth: the stratum's mean under a cap at the pooled dose quantile | coverage below the band |
| `respondent_truth_control` | missing | the truth: the mean under a cap at the respondents' dose quantile | coverage below the band |

The strata cell runs at n = 6,000, so each stratum has about 2,000 rows. At n = 2,000 the pilot
read stratum SE ratios of 1.017 to 1.051, a small-sample property of fits on 610 to 780 rows. The
fitted cell has no fold-map control: the pilot read coverage 0.946 to 0.953 for a control that
scores the rows on the population target, so it could not fail.

## Measured values and declared margins

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | paired replications |
| `n` | 2000 | observations per paired replication |
| `independent_tests_passed` | 1 | truth tests passing |
| `independent_tests_total` | 1 | truth tests reported |
| `paired_tests_passed` | 0 | paired comparisons passing |
| `paired_tests_total` | 0 | paired comparisons reported |
| `property_cells_passed` | 42 | property cells passing |
| `property_cells_total` | 42 | property cells reported |
| `max_standardized_bias` | 0.0042 | largest primary standardized bias |
| `min_coverage` | 0.9520 | lowest primary coverage |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | test size |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:bootstrap_replicates` | 10000 | bootstrap replications |
| `margin:standardized_bias` | 0.2500 | standardized-bias margin |
| `margin:coverage_floor` | 0.9000 | primary coverage floor |
| `margin:over_coverage_ceiling` | 0.9900 | descriptive overcoverage threshold |
| `margin:se_ratio_sanity_lower` | 0.8000 | primary SE-ratio lower screen |
| `margin:se_ratio_sanity_upper` | 1.2000 | primary SE-ratio upper screen |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration SE-ratio lower bound |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration SE-ratio upper bound |
| `margin:calibration_coverage_lower` | 0.9200 | calibration coverage lower bound |
| `margin:calibration_coverage_upper` | 0.9800 | calibration coverage upper bound |
| `margin:type_i_ceiling` | 0.1000 | type-I upper bound |
| `margin:paired_difference` | 0.1500 | paired similarity margin in pooled SDs |
| `margin:rmse_noninferiority` | 1.1000 | RMSE-ratio noninferiority bound |
| `margin:coverage_noninferiority` | -0.0250 | coverage-difference noninferiority bound |
| `margin:calibration_noninferiority` | 0.0500 | calibration-excess noninferiority bound |
| `margin:minimum_power` | 0.8000 | power lower bound |
| `margin:root_n_slope` | -0.5000 | expected root-n slope |
| `margin:root_n_slope_lower` | -0.6250 | root-n slope lower bound |
| `margin:root_n_slope_upper` | -0.3750 | root-n slope upper bound |
| `margin:excluded_slope` | -0.2500 | slower rate the interval must exclude |
| `margin:shrunken_se_factor` | 0.7000 | negative-control SE multiplier |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 10 | the same bound, in primary replications |

## Limits

| limit | what it means for use |
| --- | --- |
| one point law with a Beta outcome, extended one direction at a time | the evidence covers each setting alone. Two settings together, such as strata with a missing outcome, are outside it. The study has no size ladder, so it claims no rate |
| the density is an oracle | every cell reads the generating density on the density route. A learned density is outside this evidence |
| the cap is a dose quantile | other tuners at a point treatment are outside this evidence |
| the fitted policy is one shift rule | a `FittedPolicy` that fits another rule is outside this evidence |
| there is no external comparator | no other implementation fits these targets |

## Scope of the checks

Measured at n = 2,000 on one point law with a Beta outcome, the oracle density and a DoseQuantile
cap on the population target. Other tuners, a learned density and two settings together are not
covered.

The policies used additive shifts. Scaling and piecewise maps were outside the comparison.

Measured at n = 2,000 on one point law with a Beta outcome, the oracle density on 320 bins and
five cross-fitted folds, for a FittedPolicy that chooses one capped shift on each fold. Other
fitted rules are not covered.

The fitted policy also returned additive shifts.

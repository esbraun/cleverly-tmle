# Cross-fitted adaptive-propensity IPTW regimes with missing data

**Recorded before.** The [run](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md) predates X429.
X429 rescales each tilt column before fitting. This preserves the score roots
but can change the stopping round and targeted estimates. The recorded result stands
because the roots and clipping stay the same and no evidence points to a failed verdict.

This study measures the point estimates of `AdaptiveIPTW` for a known regime with missing data
and `cross_fit=True`. The key is the composite indicator $\Delta_A \Delta 1\{A = d(W)\}$ for the
rule, and one composite arm key per arm with the target $g^*(a \mid W) Y$ for the stochastic
regime (S3, S9 and S11 of the [contract page](../adaptive-iptw.md#contract)). Each fold fits its
reduced regression on leave-two-folds-out designs, and one pooled $\epsilon$ tilts every fold
(S5). The [gate study](adaptive-iptw.md) measures the same regimes in sample only.

Every response and recording factor is estimated, so no key has a known mechanism and the
estimator reports the status `estimated_mechanism_plugin`. The study reads points only: bias
cells, a targeted necessity cell and its untargeted control. No interval ships, so the study has
no calibration cell.

**No canonical implementation is compared.** R `drtmle` 1.1.2 has no regime key. A zero-row
equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| laws | law C `l1` of the gate study, the binary composite law with a missing outcome, at n = 3,000; law MA, a binary law with a missing treatment and a missing outcome, at n = 7,000. Each size is the gate study's sibling scene. The truths are finite sums over the law tables |
| regimes | the rule $d(W) = 1\{W \ne 0\}$ and the tilt $(0.2, 0.8, 0.8)$ on law C `l1`; the rule alone on law MA |
| fits | `AdaptiveIPTW` with ten folds, the gate's `DesignBasisGLM` reduced regression of degree 2 in $\operatorname{logit} g$, `g_bounds=(0.01, 0.99)`, `tol=1e-8` and `max_iter=100` |
| fit (i) | saturated cell-frequency treatment and response factors on law C `l1`. The factors converge to the law, so the predicted bias is 0 |
| fit (ii) | the treatment factor's logit moved by $2 n^{-1/3} (2 d(W) - 1)$ at the declared $n$, the perturbation of the gate's in-sample `rm` scene. A fold's learner converges to the same perturbed mechanism as the in-sample one |
| law MA fit | saturated cell-frequency factors for the treatment and for each missingness indicator |
| primary | fit (i) on its own seeds, 1,000 draws, point only. The 99% Student bias interval must lie inside 0.25 SD |
| `bias` | `ey_d`, `ey_s` and `ate_s_vs_d` of fit (i), and `ey_d` of the law MA fit, 800 draws each |
| `targeting_necessity` | the targeted rule mean of fit (ii) beside its untargeted Horvitz-Thompson mean on the same 800 draws. The untargeted mean must move at least one targeted SD away and leave the bias margin |
| seeds | `seed=20268102` and `resampling_seed=2026810201` |
| policy | `reporting` |

`tests/unit/test_adaptive_iptw_regime_missing_crossfit_design.py` computes the predicted bias of
every cell, the untargeted displacement and its control's standardized bias, every pass
probability, the replication count and the budget from the population model of the gate study.
To first order the cross-fitted displacement of fit (ii) is the in-sample one, which the population
model puts at 1.110 targeted SDs. A paired probe on 40 draws measured the cross-fitted to in-sample
ratio at 0.9475. Times the gate study's committed in-sample reading of 1.132, the declared
prediction was 1.073 with an SE of 0.027, against the floor of 1.0.

The reading was declared before any run, in the docstring of
[`tests/studies/adaptive_iptw_regime_missing_crossfit.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/adaptive_iptw_regime_missing_crossfit.py).
A red primary row blocks the merge. A red bias row is a finite-sample red only when the 99%
interval of its standardized bias contains the predicted bias and a diagnosis finds no defect. A
red displacement, or an untargeted control that does not fail, is a defect suspect and never a
finite-sample red.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the binary composite law C l1 with a missing outcome at n = 3,000; the cross-fitted targeted fit of the rule 1{W != 0} and the tilt (0.2, 0.8, 0.8) on ten folds with saturated cell-frequency treatment and response factors | `ate_regime[s vs d]` | difference in means, the tilt (0.2, 0.8, 0.8) versus the rule 1{W != 0} | `cleverly` `AdaptiveIPTW`, the Horvitz-Thompson mean with a targeted propensity | -0.000644 to 0.000283 | 0.9490 | 0.9811 | pass |
| the binary composite law C l1 with a missing outcome at n = 3,000; the cross-fitted targeted fit of the rule 1{W != 0} and the tilt (0.2, 0.8, 0.8) on ten folds with saturated cell-frequency treatment and response factors | `ey_regime[d]` | mean under the rule 1{W != 0} | `cleverly` `AdaptiveIPTW`, the Horvitz-Thompson mean with a targeted propensity | -0.0016 to 0.0017 | 0.9370 | 0.9699 | pass |
| the binary composite law C l1 with a missing outcome at n = 3,000; the cross-fitted targeted fit of the rule 1{W != 0} and the tilt (0.2, 0.8, 0.8) on ten folds with saturated cell-frequency treatment and response factors | `ey_regime[s]` | mean under the tilt (0.2, 0.8, 0.8) | `cleverly` `AdaptiveIPTW`, the Horvitz-Thompson mean with a targeted propensity | -0.0015 to 0.0012 | 0.9270 | 0.9657 | pass |
<!-- /generated -->

## Theory properties

| family | what it asks | how it fails |
| --- | --- | --- |
| `bias` | does the 99% interval of each cell's standardized bias lie inside the margin of 0.25 | a positive cell fails when its interval leaves the margin |
| `targeting_necessity` | does the targeting step move the estimate: the targeted mean stays inside the margin and the untargeted mean of the same fit moves at least one targeted SD away | the untargeted control must fail, with its displacement at or above the floor and its bias interval outside the margin |

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `bias` | `ate_s_vs_d__regime_missing_crossfit` | positive | mean under the stochastic rule minus the mean under the deterministic rule: the regime fit with a missing outcome on law C l1, cross-fitted on ten folds with saturated treatment and response factors, at n = 3,000 | bias interval inside the equivalence margin | bias -0.000388 to 0.000644, margin 0.0014 | pass |
| `bias` | `ey_d__regime_missing_crossfit` | positive | mean outcome under the deterministic rule that treats where the rule says so: the regime fit with a missing outcome on law C l1, cross-fitted on ten folds with saturated treatment and response factors, at n = 3,000 | bias interval inside the equivalence margin | bias -0.0032 to 0.000375, margin 0.0049 | pass |
| `bias` | `ey_d__regime_missing_treatment_crossfit` | positive | mean outcome under the deterministic rule that treats where the rule says so: the rule fit with a missing treatment and a missing outcome on law MA, cross-fitted on ten folds with saturated factors, at n = 7,000 | bias interval inside the equivalence margin | bias -0.0016 to 0.000761, margin 0.0032 | pass |
| `bias` | `ey_s__regime_missing_crossfit` | positive | mean outcome under the stochastic rule that treats with the declared probability: the regime fit with a missing outcome on law C l1, cross-fitted on ten folds with saturated treatment and response factors, at n = 3,000 | bias interval inside the equivalence margin | bias -0.0027 to 0.000163, margin 0.0040 | pass |
| `targeting_necessity` | `rm_cf_d__targeted` | positive | mean under the deterministic rule, with a missing outcome, cross-fitted: the targeted mean under the rule 1{W != 0} on law C l1 with a missing outcome, cross-fitted on ten folds, with the treatment factor's logit moved by 2 n^(-1/3) (2 d(W) - 1) | bias interval inside the equivalence margin | bias -0.0029 to 0.000729, margin 0.0049 | pass |
| `targeting_necessity` | `rm_cf_d__untargeted` | control | mean under the deterministic rule, with a missing outcome, cross-fitted: the Horvitz-Thompson mean of the same cross-fitted fit at the estimated composite mechanism, before the targeting step, on the same draws | the displacement from the targeted estimate must reach one standard deviation of the targeted estimate, and the bias interval must fall entirely outside the margin | bias -0.0234 to -0.0200, margin 0.0046 | pass |
<!-- /generated -->

## Result

Every primary verdict and every positive property cell passed, and the untargeted control failed
as designed, so the reading added the support rows `AI.points_regime_missing.cross_fit` and
`AI.points_regime_missing_treatment.cross_fit`. No cell is red and no fit failed. The untargeted
displacement in the table below lies above the floor of 1.0 and within one SE of the declared
prediction. The untargeted rule mean is biased downward, the sign the perturbation predicts.

## Measured values and declared margins

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | primary replications |
| `n` | 3000 | observations per primary replication |
| `independent_tests_total` | 3 | implementation-estimand tests against the truth |
| `independent_tests_passed` | 3 | of those, passing |
| `paired_tests_total` | 0 | no comparator |
| `property_cells_total` | 6 | repeated-sampling property cells |
| `property_cells_passed` | 6 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0318 | largest absolute primary bias in empirical standard deviations |
| `properties[targeting_necessity/rm_cf_d__untargeted]:untargeted_displacement` | 1.0492 | displacement of the untargeted rule mean, in targeted SDs |
| `properties[targeting_necessity/rm_cf_d__untargeted]:standardized_bias` | -1.1651 | standardized bias of the untargeted rule mean |
| `properties[targeting_necessity/rm_cf_d__targeted]:standardized_bias` | -0.0541 | standardized bias of the targeted rule mean |
| `properties[bias/ey_d__regime_missing_treatment_crossfit]:standardized_bias` | -0.0320 | standardized bias of the law MA rule mean |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals, and the family level of the rule |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit. No cell of this study reads it |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit. No cell of this study reads it |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound. No cell of this study reads it |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit. No cell of this study reads it |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit. No cell of this study reads it |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear. The primary is point only, so no verdict reads it |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound. No cell of this study reads it |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude. No cell of this study reads it |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear. No cell of this study reads it |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim. The primary is point only, so no verdict reads it |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid. The primary is point only, so no verdict reads it |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations. No cell of this study reads it |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound. No cell of this study reads it |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict. No cell of this study reads it |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit. No cell of this study reads it |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit. No cell of this study reads it |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit. The primary is point only, so no verdict reads it |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit. The primary is point only, so no verdict reads it |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:targeting_displacement` | 1 | least displacement of the untargeted mean in a necessity pair, in empirical standard deviations |
| `margin:type_i_ceiling` | 0.1000 | the rate a positive cell must bound and a control must exceed. No cell of this study reads it |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 10 | the same bound, in primary replications |

## Support label

The rows `AI.points_regime_missing.cross_fit` and `AI.points_regime_missing_treatment.cross_fit`
of `cleverly._support_rows` cite this study. Each licenses the point estimate only, needs a
parametric mechanism learner and a fixed-basis reduced regression, and names the open
$\epsilon$-path condition of S5 in [AdaptiveIPTW](../adaptive-iptw.md#contract).

| row | configuration | kinds | cells |
| --- | --- | --- | --- |
| `AI.points_regime_missing.cross_fit` | estimated mechanism, missing outcome, a deterministic or known stochastic regime, cross-fitted | point | `bias/*__regime_missing_crossfit` and `targeting_necessity/rm_cf_d__targeted` |
| `AI.points_regime_missing_treatment.cross_fit` | estimated mechanism, missing treatment and missing outcome, a deterministic regime, cross-fitted | point | `bias/ey_d__regime_missing_treatment_crossfit` |

For a binary outcome the difference between two regimes that give positive
weight to the same observed row reads `experimental`, even where the study
measured its point estimate. The two means keep their own labels.

A stochastic regime with a missing treatment has no cell, so its cross-fitted fit stays
`experimental`. The in-sample fits keep the gate study's row `AI.points_regime_missing.in_sample`.

## Limits

| limit | what it means for use |
| --- | --- |
| no comparator | the claim rests on exact truths and the necessity control. No external package fits this key |
| an estimated mechanism has no interval | the cells measure the point estimate only. The plug-in standard error and interval are a diagnostic |
| saturated and perturbed cell-frequency factors on finite laws | the cells measure the composite targeting and the fold-wise reduced regression. They do not measure a learner of continuous covariates |
| two laws, two sizes and ten folds | other laws, sizes and fold counts are not measured |
| the rule alone with a missing treatment | a stochastic regime with a missing treatment has no cell |
| one fold draw per replicate | `repeats > 1` has no cell here |

The causal interpretation requires consistency, conditional exchangeability given the covariates,
positivity, and that the missingness is at random given the covariates and the treatment.

## Reproduction

[`regenerate.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/adaptive_iptw_regime_missing_crossfit/regenerate.py)
runs the declared study. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/adaptive_iptw_regime_missing_crossfit/manifest.json)
records the seeds, the configuration and the artifact hashes, and
[`run.log`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/adaptive_iptw_regime_missing_crossfit/run.log)
records the declared run at `a65c5fac`. The
[property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/adaptive_iptw_regime_missing_crossfit/properties.csv)
carry every published cell.

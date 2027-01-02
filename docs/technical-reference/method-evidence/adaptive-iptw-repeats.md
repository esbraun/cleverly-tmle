# Adaptive-propensity IPTW over repeated cross-fitting splits

**Recorded before** X151's F5 and F18, the smaller sparse-arm leverage correction and the
calibrated variance propensity. A paired probe of one draw of both versions moves the standard
errors by less than 0.05 percent, and no passing verdict turns red when the committed rows are
rescaled by them, so the result stands.
The [recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.
The PD calibration cells for d and s against never, both targeted and one-step,
predate the shared-follower check and the complete split variance. The first
three draws per cell retained their SEs and coverage indicators. The recorded
SE ratios were .998 to 1.006.

This study measures `AdaptiveIPTW` with `cross_fit=True` and `repeats=5`. Each draw fits and
targets the whole cross-fitted construction on its own outer split. The report is the median of
the draws, with the variance $\operatorname{median}_r(\sigma_r^2 + (\psi_r - \tilde\psi)^2)$ of
Chernozhukov et al. (2018), Definition 3.3 and equation 3.14. A ratio's median is taken on the
log scale.

The [contract page](../adaptive-iptw.md#repeated-splits) gives the argument. Under a
known complete-data mechanism each draw is asymptotically linear with the same influence curve,
so the median of a fixed number of draws is too, and the interval keeps the single-draw coverage.
An estimated mechanism reports points only, with the status `estimated_mechanism_plugin`.

The study reads four kinds of cell:

- the twenty known-mechanism calibration cells of law PD, which mirror the
  [gate study's](adaptive-iptw.md) single-draw cells;
- three bias cells with an estimated mechanism;
- a level-set-breaking control that must fail;
- two diagnostics: the spread of a parametric fit, and the spread of the five-draw report across
  fold seeds on one sample.

**No canonical implementation is compared.** R `drtmle` 1.1.2 has no repeat aggregate. A
zero-row equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| laws | law PD of the gate study at n = 2,000 with its declared mechanism; law P at n = 3,000 with the correct logistic mechanism estimated; law VL1 at n = 2,000, on which H1 fails. The truths are those of the gate study |
| fits | `AdaptiveIPTW` with ten folds and `repeats=5`, the gate's `DesignBasisGLM` reduced regression with the gate's degree for each law, `g_bounds=(0.01, 0.99)`, `tol=1e-8` and `max_iter=100`. Each draw's seed is spawned from the replication's seed |
| `interval_calibration` | law PD, the known mechanism: the arms (`ey0`, `ey1`, `ate`, `rr`, `or`) and the regimes (never treat, the rule $1\{W_1 > 0\}$, the stochastic regime $\operatorname{expit}(W_1)$ and their contrasts), each in the targeted and the one-step form. 6,400 draws each |
| `bias` | law P with the correct mechanism: `ey0`, `ey1` and `ate`, 800 draws. The control: law VL1 with a mechanism that breaks the level sets of $g_0$, `ey1`, 800 draws |
| `spread` | law VL1 with the logistic mechanism: the plug-in SE over the empirical SD, 800 draws. A diagnostic |
| `repeat_stability` | one fixed sample of law PD, 400 fold seeds: the SD across seeds of the five-draw report over that of draw 0 alone, for `ate` and `ey1`. A diagnostic |
| primary | the known-mechanism arm fit of law PD on its own seeds, 1,000 draws |
| seeds | `seed=20268101` and `resampling_seed=2026810101` |
| policy | `reporting` |

The calibration count came from a sizing stage that ran before the study. Its frames read the
gate's four single-draw fits beside the four repeated fits on 4,000 fresh frames of law PD, and
it applied the rule of
[`tests/studies/adaptive_iptw_repeats_sizing.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/adaptive_iptw_repeats_sizing.py)
to the gate's first 2,000 replicates and those frames. The rule returned R = 6,400 at stage 1,
with a duplicate check of 0.9936 and no diagnosis, so stage 2 did not run.
`tests/unit/test_adaptive_iptw_repeats_design.py` reruns the rule on the committed frames and
recomputes the control's power, every pass probability and the budget.

The reading was declared before any run, in the docstring of
[`tests/studies/adaptive_iptw_repeats.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/adaptive_iptw_repeats.py).
A red primary row blocks the merge. At the declared R, a red calibration row's 99% SE-ratio
interval cannot contain 1, so every red calibration row is a defect suspect. A red bias row is a
finite-sample red only when its 99% interval contains the predicted bias and a diagnosis finds no
defect. A control that does not fail is a defect suspect in the instrument.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| effect-modified two-arm law with a continuous and a binary covariate; the cross-fitted targeted fit of the arm means and the ATE with the treatment mechanism declared known, reported as the median of five cross-fitting draws | `ate` | average treatment effect | `cleverly` `AdaptiveIPTW`, the Horvitz-Thompson mean with a targeted propensity | -0.0012 to 0.0027 | 0.9520 | 1.0141 | pass |
| effect-modified two-arm law with a continuous and a binary covariate; the cross-fitted targeted fit of the arm means and the ATE with the treatment mechanism declared known, reported as the median of five cross-fitting draws | `ey0` | counterfactual mean under no treatment | `cleverly` `AdaptiveIPTW`, the Horvitz-Thompson mean with a targeted propensity | -0.0020 to 0.000729 | 0.9530 | 1.0033 | pass |
| effect-modified two-arm law with a continuous and a binary covariate; the cross-fitted targeted fit of the arm means and the ATE with the treatment mechanism declared known, reported as the median of five cross-fitting draws | `ey1` | counterfactual mean under treatment | `cleverly` `AdaptiveIPTW`, the Horvitz-Thompson mean with a targeted propensity | -0.0014 to 0.0016 | 0.9560 | 1.0024 | pass |
<!-- /generated -->

## Theory properties

| family | what it asks | how it fails |
| --- | --- | --- |
| `interval_calibration` | do the 99% intervals of the SE ratio and of the coverage lie inside the bands $[0.93, 1.07]$ and $[0.92, 0.98]$. A ratio key is read on the log scale | a cell fails when either interval leaves its band |
| `bias` | does the 99% interval of each cell's standardized bias lie inside the margin of 0.25 | a positive cell fails when its interval leaves the margin. The control must fall entirely outside it |
| `spread` | the plug-in SE over the empirical SD, with its 99% interval | a diagnostic, with no verdict |
| `repeat_stability` | the SD across fold seeds of the five-draw report over that of draw 0, with its paired 99% bootstrap interval | a diagnostic, with no verdict |

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `bias` | `ate__correct_repeated` | positive | average treatment effect: the correct logistic mechanism, cross-fitted, on the law with a correct reduced regression, reported as the median of five cross-fitting draws | bias interval inside the equivalence margin | bias 0.000242 to 0.0037, margin 0.0048 | pass |
| `bias` | `ey0__correct_repeated` | positive | arm-0 mean: the correct logistic mechanism, cross-fitted, on the law with a correct reduced regression, reported as the median of five cross-fitting draws | bias interval inside the equivalence margin | bias -0.0015 to 0.0011, margin 0.0035 | pass |
| `bias` | `ey1__correct_repeated` | positive | arm-1 mean: the correct logistic mechanism, cross-fitted, on the law with a correct reduced regression, reported as the median of five cross-fitting draws | bias interval inside the equivalence margin | bias 0.000507 to 0.0031, margin 0.0036 | pass |
| `bias` | `ey1__level_set_breaking_repeated` | control | arm-1 mean: a mechanism whose error moves across the level sets of the true mechanism (it adds n^(-1/3) W2 to the logit), on a law where the reduced regression is not exact, reported as the median of five cross-fitting draws | bias interval must fall entirely outside the margin | bias -0.0108 to -0.0081, margin 0.0037 | pass |
| `interval_calibration` | `ate__known_arms_repeated__correctly_specified` | positive | average treatment effect: the targeted arm fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9422 to 0.9565, SE ratio 0.9774 to 1.0231 | pass |
| `interval_calibration` | `ate__one_step_known_arms_repeated__correctly_specified` | positive | average treatment effect: the one-step arm fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9411 to 0.9554, SE ratio 0.9752 to 1.0211 | pass |
| `interval_calibration` | `ate_d__known_regimes_repeated__correctly_specified` | positive | mean under the deterministic rule minus the mean if no one is treated: the targeted regime fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9434 to 0.9575, SE ratio 0.9786 to 1.0240 | pass |
| `interval_calibration` | `ate_d__one_step_known_regimes_repeated__correctly_specified` | positive | mean under the deterministic rule minus the mean if no one is treated: the one-step regime fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9422 to 0.9565, SE ratio 0.9762 to 1.0211 | pass |
| `interval_calibration` | `ate_s__known_regimes_repeated__correctly_specified` | positive | mean under the stochastic rule minus the mean if no one is treated: the targeted regime fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9454 to 0.9592, SE ratio 0.9837 to 1.0282 | pass |
| `interval_calibration` | `ate_s__one_step_known_regimes_repeated__correctly_specified` | positive | mean under the stochastic rule minus the mean if no one is treated: the one-step regime fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9436 to 0.9576, SE ratio 0.9810 to 1.0266 | pass |
| `interval_calibration` | `ey0__known_arms_repeated__correctly_specified` | positive | arm-0 mean: the targeted arm fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9416 to 0.9559, SE ratio 0.9691 to 1.0149 | pass |
| `interval_calibration` | `ey0__one_step_known_arms_repeated__correctly_specified` | positive | arm-0 mean: the one-step arm fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9409 to 0.9553, SE ratio 0.9683 to 1.0127 | pass |
| `interval_calibration` | `ey1__known_arms_repeated__correctly_specified` | positive | arm-1 mean: the targeted arm fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9449 to 0.9588, SE ratio 0.9795 to 1.0255 | pass |
| `interval_calibration` | `ey1__one_step_known_arms_repeated__correctly_specified` | positive | arm-1 mean: the one-step arm fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9426 to 0.9568, SE ratio 0.9789 to 1.0247 | pass |
| `interval_calibration` | `ey_d__known_regimes_repeated__correctly_specified` | positive | mean outcome under the deterministic rule that treats where the rule says so: the targeted regime fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9348 to 0.9499, SE ratio 0.9638 to 1.0089 | pass |
| `interval_calibration` | `ey_d__one_step_known_regimes_repeated__correctly_specified` | positive | mean outcome under the deterministic rule that treats where the rule says so: the one-step regime fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9346 to 0.9497, SE ratio 0.9613 to 1.0075 | pass |
| `interval_calibration` | `ey_never__known_regimes_repeated__correctly_specified` | positive | mean outcome if no one is treated: the targeted regime fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9401 to 0.9546, SE ratio 0.9653 to 1.0103 | pass |
| `interval_calibration` | `ey_never__one_step_known_regimes_repeated__correctly_specified` | positive | mean outcome if no one is treated: the one-step regime fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9396 to 0.9541, SE ratio 0.9645 to 1.0093 | pass |
| `interval_calibration` | `ey_s__known_regimes_repeated__correctly_specified` | positive | mean outcome under the stochastic rule that treats with the declared probability: the targeted regime fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9421 to 0.9563, SE ratio 0.9775 to 1.0228 | pass |
| `interval_calibration` | `ey_s__one_step_known_regimes_repeated__correctly_specified` | positive | mean outcome under the stochastic rule that treats with the declared probability: the one-step regime fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9427 to 0.9569, SE ratio 0.9749 to 1.0201 | pass |
| `interval_calibration` | `or__known_arms_repeated__correctly_specified` | positive | marginal odds ratio: the targeted arm fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9426 to 0.9568, SE ratio 0.9768 to 1.0233 | pass |
| `interval_calibration` | `or__one_step_known_arms_repeated__correctly_specified` | positive | marginal odds ratio: the one-step arm fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9414 to 0.9557, SE ratio 0.9768 to 1.0216 | pass |
| `interval_calibration` | `rr__known_arms_repeated__correctly_specified` | positive | marginal risk ratio: the targeted arm fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9429 to 0.9570, SE ratio 0.9768 to 1.0219 | pass |
| `interval_calibration` | `rr__one_step_known_arms_repeated__correctly_specified` | positive | marginal risk ratio: the one-step arm fit with the declared mechanism of the effect-modified two-arm law, reported as the median of five cross-fitting draws, so the validity term is zero and the interval is published | SE-ratio and coverage intervals both inside their calibration bands | coverage 0.9422 to 0.9565, SE ratio 0.9755 to 1.0210 | pass |
| `repeat_stability` | `ate__five_draws` | diagnostic | the median of five cross-fitting draws on one fixed sample of law PD, across 400 fold seeds | reported only: the spread ratio and its paired bootstrap interval, with no verdict | spread ratio 0.5291, 0.4610 to 0.6077 | reported |
| `repeat_stability` | `ate__one_draw` | diagnostic | the first of those draws alone, on the same sample and seeds; the base of the spread ratio | reported only: the spread ratio and its paired bootstrap interval, with no verdict | spread ratio 0.5291, 0.4610 to 0.6077 | reported |
| `repeat_stability` | `ey1__five_draws` | diagnostic | the median of five cross-fitting draws on one fixed sample of law PD, across 400 fold seeds | reported only: the spread ratio and its paired bootstrap interval, with no verdict | spread ratio 0.5062, 0.4446 to 0.5753 | reported |
| `repeat_stability` | `ey1__one_draw` | diagnostic | the first of those draws alone, on the same sample and seeds; the base of the spread ratio | reported only: the spread ratio and its paired bootstrap interval, with no verdict | spread ratio 0.5062, 0.4446 to 0.5753 | reported |
| `spread` | `parametric_q_ne_qr_repeated` | diagnostic | the plug-in standard error over the empirical spread of the estimates, for the correct logistic mechanism on a law where the reduced regression is not exact, reported as the median of five cross-fitting draws | reported only: the ratio and its interval, with no verdict | plug-in SE ratio 1.0722 to 1.2201, coverage 0.9524 to 0.9843 | reported |
<!-- /generated -->

## Result

The primary verdicts and every positive property cell passed, and the level-set-breaking control
failed as designed: its bias interval lies entirely below the margin. So the reading added the
five support rows below. No cell is red and no fit failed.

The two `repeat_stability` cells read a spread ratio of 0.53 for `ate` and 0.51 for `ey1`: five
draws take about half the fold-seed spread of one. Their bias, coverage and SE-ratio columns read
one fixed sample, so they measure that sample, not the estimator. Its realized ATE lies 0.027
above the truth, about 1.2 of the primary's across-sample SDs (0.0236). Both arms carry it alike
(0.02738 and 0.02741), and the known-mechanism Horvitz-Thompson mean on the same sample sits 0.022
above the truth. The SE of each fit is 30 to 60 times the fold-seed SD, so every interval covers.

## Measured values and declared margins

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | primary replications |
| `n` | 2000 | observations per primary replication |
| `independent_tests_total` | 3 | implementation-estimand tests against the truth |
| `independent_tests_passed` | 3 | of those, passing |
| `paired_tests_total` | 0 | no comparator |
| `property_cells_total` | 24 | repeated-sampling property cells |
| `property_cells_passed` | 24 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0384 | largest absolute primary bias in empirical standard deviations |
| `properties[bias/ey1__level_set_breaking_repeated]:standardized_bias` | -0.6391 | standardized bias of the level-set-breaking control |
| `properties[repeat_stability/ate__five_draws]:spread_ratio` | 0.5291 | SD of the five-draw ATE across fold seeds over that of draw 0 |
| `properties[repeat_stability/ey1__five_draws]:spread_ratio` | 0.5062 | the same for `ey1` |
| `properties[spread/parametric_q_ne_qr_repeated]:se_ratio` | 1.1410 | plug-in SE over empirical SD of the logistic fit of law VL1 |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals, and the family level of the rule |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound. No cell of this study reads it |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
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
| `margin:subject_failures_allowed` | 10 | the same bound, in primary replications |

## Support label

For a binary outcome, a regime difference reads `experimental` if both
regimes give positive weight to the same observed row. AdaptiveIPTW does
not check for variance hidden in the rows that decide the difference, so
its interval can be too short. This applies to both targeted and one-step
estimates, on one split and for a median over splits. The means and
differences between disjoint regimes retain their labels.

Five rows of `cleverly._support_rows` cite this study. Each needs `cross_fit=True` with
`repeats` above 1, the splitting `("stacked", "repeated")`, and a fixed-basis reduced regression.
Each names the open $\epsilon$-path condition of S5 in
[AdaptiveIPTW](../adaptive-iptw.md#contract), and states that the median was measured at five
draws. A row covers ten folds and an odd number of splits, five or more.

| row | configuration | kinds | cells |
| --- | --- | --- | --- |
| `AI.known_arms.targeted.repeated` | known mechanism, the arm means and their contrasts, targeted | point, Wald | `interval_calibration/*__known_arms_repeated__correctly_specified` |
| `AI.known_arms.one_step.repeated` | the same, one-step | point, Wald | `interval_calibration/*__one_step_known_arms_repeated__correctly_specified` |
| `AI.known_regimes.targeted.repeated` | known mechanism, a deterministic or known stochastic regime, targeted | point, Wald | `interval_calibration/*__known_regimes_repeated__correctly_specified` |
| `AI.known_regimes.one_step.repeated` | the same, one-step | point, Wald | `interval_calibration/*__one_step_known_regimes_repeated__correctly_specified` |
| `AI.points.cross_fit.repeated` | estimated parametric mechanism, the arm means and the ATE | point | `bias/*__correct_repeated` |

A repeated fit refuses the simultaneous band, the covariance and post-fit contrasts, so the known
rows carry no band kind. A repeated fit with weights, clusters, strata or missing data matches no
row and is `experimental`.

## Limits

| limit | what it means for use |
| --- | --- |
| no comparator | the claim rests on exact truths and the control. No external package fits a repeat aggregate |
| an estimated mechanism has no interval | the bias cells measure the point estimate only. The plug-in standard error and interval are a diagnostic |
| five draws | a larger odd number of repeats matches the same rows on the argument for any fixed count, and no cell measures one |
| three laws, fixed sizes and ten folds | other laws, sizes and fold counts are not measured |
| no calibration-level control of the median | under H2 the draws differ by 2 to 5% of an SE, so a wrong aggregation moves coverage by far less than any feasible R can see. `tests/unit/test_adaptive_iptw_repeats.py` pins the rule exactly instead |
| complete data, no weights, clusters or strata | those configurations have no repeated cell |

The causal interpretation requires consistency, conditional exchangeability given the covariates,
and positivity.

## Scope of the checks

Drtmle 1.1.2 has no repeat aggregate, so the evidence is Python property evidence only.

The report is the median of the draws with the within-plus-between variance, measured at
repeats=5. A fit with a larger odd number of splits rests on the argument for any fixed number,
and no cell measures it. A repeated fit with weights, clusters, strata or missing data falls
outside the study.

The study used the median of 5 splits of 10 folds.

## Reproduction

[`regenerate.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/adaptive_iptw_repeats/regenerate.py)
runs the declared study, unsharded or in shards that its `--merge` joins. The declared run ran in
four shards on four cloud machines and was merged from their checkpoints. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/adaptive_iptw_repeats/manifest.json)
records the seeds, the configuration, the artifact hashes and the four shards, and
[`run.log`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/adaptive_iptw_repeats/run.log)
records the merge at `ee28b380e`. The
[property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/adaptive_iptw_repeats/properties.csv)
carry every published cell, and the
[sizing frames](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/adaptive_iptw_repeats/sizing-replicates.parquet)
the sizing stage's.

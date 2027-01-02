# Per-arm outcome regressions on point TMLE

**Recorded before** X151's F5 and F18, the smaller sparse-arm leverage correction and the
calibrated variance propensity. A paired probe of one draw of both versions moves the standard
errors by factors of 0.996 to 1.023, and no passing verdict turns red when the committed rows are
rescaled by them, so the result stands.
The [recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The run also predates a count of the rows behind a Student $t$ that skips curve values of
rounding size ([small-sample scale](../inference.md#small-sample-scale), X327). One replicate of every
phase on both versions moves the multiplier of an interval by at most 3.5e-4 relative, and ten
replicates of the primary phase change no coverage flag, so the result stands.

This study checks ATE intervals for point `TMLE` with `outcome_by_arm=True` and both arm
mean intervals for the in-sample binary fit. The option fits one outcome
regression per treatment arm on that arm's rows and the covariates alone. The estimand and the
targeting step do not change: the per-arm predictions form $\bar Q(a, W)$, and the fit is
targeted and its interval computed as for one pooled regression. The
[per-arm outcome regression section](../point-treatment-tmle.md#per-arm-outcome-regression)
states the option. The laws give each arm its own outcome index, so a pooled main-terms
regression on $(A, W)$ misses the arm-by-covariate interaction while one main-terms regression
per arm is correct.

No maintained package exposes this option with a TMLE interval, so
no canonical implementation is compared. The study rests on exact truths and on repeated-sampling properties.

No cell of the study could show that the option was honoured. Under the study's correct
treatment mechanism a pooled fit is also unbiased, because targeting removes the outcome
regression's first-order error, and its interval is close to the per-arm one (cells
`pooled_outcome`). The evidence that each arm's regression reads only its own rows is the
exact-law witness in `tests/unit/test_option_outcome_by_arm_witness.py`: with an intercept-only
mechanism the per-arm fit returns the truth to $10^{-10}$, the pooled fit misses it by its
predicted limit, and mutations that ignore the option or read the other arm's model fail it. A
spy learner there also checks that each arm learner sees its arm's rows and two columns.

## What was fitted

| law | outcome given $A = a$ and $W$ | per-arm learner | fits |
| --- | --- | --- | --- |
| LB | $\operatorname{Bernoulli}(\operatorname{expit}(\eta_a))$ | logistic GLM on $(W_1, W_2)$ by Newton | in sample, and stacked over five folds |
| LB-c | $N(\eta_a, 1)$ | linear regression on $(W_1, W_2)$ | in sample |
| LB-b | $\operatorname{Beta}(24 m, 24 (1 - m))$, $m = \operatorname{expit}(\eta_a)$ | fractional logistic GLM by Newton, with `q_bounds=(0, 1)` declared | stacked over five folds |

$W_1, W_2$ are independent standard normal, $g_0 = \operatorname{expit}(0.4 W_1 + 0.4 W_2)$,
$\eta_1 = -0.2 + 0.9 W_1 + 0.2 W_2$ and $\eta_0 = -0.5 + 0.1 W_1 + 0.7 W_2$. The treatment
mechanism in the calibration fits is a correctly specified logistic GLM on $(W_1, W_2)$.

Each fit requests both arm means (`ey1`, `ey0`) and their difference (`ate`) at n = 2,000.
The primary accuracy checks record bias, coverage and the SE ratio for all three estimates
on LB in sample. The interval calibration and double robustness checks use only `ate`.
Returning both means in the stacked fits gives no coverage check for either mean.

The laws, learners and exact limits are in `tests/studies/_option_by_arm_law.py`, and
`tests/unit/test_option_outcome_by_arm_design.py` recomputes the truths, the efficiency bounds
and every exact limit.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| two standard-normal covariates, a binary outcome whose regression differs by arm (law LB); one main-terms logistic GLM per arm and a logistic treatment GLM, in sample, n = 2,000 | `ate` | average treatment effect | `cleverly` | -0.0017 to 0.000489 | 0.9489 | 0.9927 | pass |
| two standard-normal covariates, a binary outcome whose regression differs by arm (law LB); one main-terms logistic GLM per arm and a logistic treatment GLM, in sample, n = 2,000 | `ey0` | counterfactual mean under no treatment | `cleverly` | -0.000539 to 0.0010 | 0.9475 | 0.9952 | pass |
| two standard-normal covariates, a binary outcome whose regression differs by arm (law LB); one main-terms logistic GLM per arm and a logistic treatment GLM, in sample, n = 2,000 | `ey1` | counterfactual mean under treatment | `cleverly` | -0.0011 to 0.000412 | 0.9464 | 0.9898 | pass |
<!-- /generated -->

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `double_robustness` | `both_wrong` | control | both nuisances are misspecified | bias interval must fall entirely outside the margin, with the reported standard error still on the scale of the empirical spread | bias 0.0732 to 0.0761, margin 0.0056, SE ratio 0.9799 | pass |
| `double_robustness` | `treatment_correct` | positive | only the treatment mechanism is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0013 to 0.0015, margin 0.0054, SE ratio 1.0607 | pass |
| `interval_calibration` | `in_sample_binary__correctly_specified` | positive | law LB (binary outcome), in sample, the ATE, n = 2,000: one main-terms regression per arm, each correct: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9479 to 0.9614, SE ratio 0.9817 to 1.0280 | pass |
| `interval_calibration` | `in_sample_binary__noise_control` | control | law LB (binary outcome), in sample, the ATE, n = 2,000: one main-terms regression per arm, each correct: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8224 to 0.8465, SE ratio 0.6896 to 0.7211 | pass |
| `interval_calibration` | `in_sample_binary__shrunken_se_control` | control | law LB (binary outcome), in sample, the ATE, n = 2,000: one main-terms regression per arm, each correct: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8136 to 0.8381, SE ratio 0.6871 to 0.7195 | pass |
| `interval_calibration` | `in_sample_continuous__correctly_specified` | positive | law LB-c (normal outcome), in sample, the ATE, n = 2,000: one main-terms regression per arm, each correct: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9377 to 0.9525, SE ratio 0.9605 to 1.0046 | pass |
| `interval_calibration` | `in_sample_continuous__noise_control` | control | law LB-c (normal outcome), in sample, the ATE, n = 2,000: one main-terms regression per arm, each correct: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8193 to 0.8436, SE ratio 0.6831 to 0.7134 | pass |
| `interval_calibration` | `in_sample_continuous__shrunken_se_control` | control | law LB-c (normal outcome), in sample, the ATE, n = 2,000: one main-terms regression per arm, each correct: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8099 to 0.8346, SE ratio 0.6730 to 0.7033 | pass |
| `interval_calibration` | `stacked_binary__correctly_specified` | positive | law LB (binary outcome), stacked over five folds, the ATE, n = 2,000: one main-terms regression per arm, each correct: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9494 to 0.9627, SE ratio 0.9862 to 1.0319 | pass |
| `interval_calibration` | `stacked_binary__noise_control` | control | law LB (binary outcome), stacked over five folds, the ATE, n = 2,000: one main-terms regression per arm, each correct: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8296 to 0.8533, SE ratio 0.7019 to 0.7351 | pass |
| `interval_calibration` | `stacked_binary__shrunken_se_control` | control | law LB (binary outcome), stacked over five folds, the ATE, n = 2,000: one main-terms regression per arm, each correct: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8158 to 0.8403, SE ratio 0.6894 to 0.7222 | pass |
| `interval_calibration` | `stacked_bounded__correctly_specified` | positive | law LB-b (Beta outcome in (0, 1)), stacked over five folds, the ATE, n = 2,000: one main-terms regression per arm, each correct: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9447 to 0.9587, SE ratio 0.9826 to 1.0278 | pass |
| `interval_calibration` | `stacked_bounded__noise_control` | control | law LB-b (Beta outcome in (0, 1)), stacked over five folds, the ATE, n = 2,000: one main-terms regression per arm, each correct: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8179 to 0.8422, SE ratio 0.6871 to 0.7191 | pass |
| `interval_calibration` | `stacked_bounded__shrunken_se_control` | control | law LB-b (Beta outcome in (0, 1)), stacked over five folds, the ATE, n = 2,000: one main-terms regression per arm, each correct: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8142 to 0.8387, SE ratio 0.6878 to 0.7197 | pass |
| `pooled_outcome` | `in_sample_binary` | diagnostic | law LB (binary outcome), in sample, the ATE, n = 2,000: one pooled main-terms regression on (A, W1, W2), which misses the arm-by-covariate interaction, beside the correct treatment GLM, on the calibration cell's draws | none. The row is a diagnostic and states no verdict | bias -0.000404 to 0.0010, coverage 0.9539, SE ratio 1.0049, exact bias 0 SD, exact SE ratio 1.0001 | reported |
| `pooled_outcome` | `in_sample_continuous` | diagnostic | law LB-c (normal outcome), in sample, the ATE, n = 2,000: one pooled main-terms regression on (A, W1, W2), which misses the arm-by-covariate interaction, beside the correct treatment GLM, on the calibration cell's draws | none. The row is a diagnostic and states no verdict | bias -0.0031 to 0.000251, coverage 0.9455, SE ratio 0.9841 | reported |
| `pooled_outcome` | `stacked_binary` | diagnostic | law LB (binary outcome), stacked over five folds, the ATE, n = 2,000: one pooled main-terms regression on (A, W1, W2), which misses the arm-by-covariate interaction, beside the correct treatment GLM, on the calibration cell's draws | none. The row is a diagnostic and states no verdict | bias -0.000369 to 0.0010, coverage 0.9555, SE ratio 1.0091, exact bias 0 SD, exact SE ratio 1.0001 | reported |
| `pooled_outcome` | `stacked_bounded` | diagnostic | law LB-b (Beta outcome in (0, 1)), stacked over five folds, the ATE, n = 2,000: one pooled main-terms regression on (A, W1, W2), which misses the arm-by-covariate interaction, beside the correct treatment GLM, on the calibration cell's draws | none. The row is a diagnostic and states no verdict | bias -0.000221 to 0.000189, coverage 0.9527, SE ratio 1.0092, exact bias 0 SD, exact SE ratio 1.0010 | reported |
<!-- /generated -->

The four calibration cells read 6,400 draws each; the two binary cells share their draws. The
noise control adds one unit of the exact efficiency bound of the cell's law. The
double-robustness pair fits one intercept per arm for the outcome: with the correct treatment
GLM the bias is inside the margin, and with an intercept-only mechanism the bias is 3.34 SD
against the exact 3.43, so the pair can fail.

## Reported readings

The `pooled_outcome` rows fit one pooled main-terms regression on $(A, W_1, W_2)$ on each
calibration cell's draws. They carry no verdict and are not evidence that the per-arm fit is
better. Their exact limits are zero bias and an SE ratio of 1.0001 (binary) and 1.0010
(bounded); the continuous pooled fit has no fixed exact limit, because its fluctuation runs on
the sample range. The per-arm fit's efficiency gain over the pooled fit's limit is 0.19% on LB
and 2.36% on LB-b, too small for the study to resolve.

## Sizing

Every size was fixed before the run from the pilot in
`tests/studies/option_outcome_by_arm_pilot.py`, on a stream no declared cell reads. The
calibration count, 6,400, is the arm-pooled predictive rule at an 8,000-draw calibration pilot;
the spread between the binary and the continuous SE ratios raised it from the product floor of
2,800. The double-robustness cells run 1,600 and the primary phase 2,800. The design test
recomputes each count.

## Red-cell route

The study is registered under `reporting`, and no cell is red. The declared reading is in
`tests/canonical/option_outcome_by_arm/regenerate.py`.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2800 | primary replications |
| `n` | 2000 | observations per replication |
| `independent_tests_passed` | 3 | truth tests passing |
| `independent_tests_total` | 3 | truth tests reported |
| `property_cells_passed` | 14 | gated property cells passing |
| `property_cells_total` | 14 | gated property cells reported |
| `max_standardized_bias` | 0.0266 | largest primary standardized bias |
| `min_coverage` | 0.9464 | lowest primary coverage |
| `properties[interval_calibration/in_sample_binary__correctly_specified]:se_ratio` | 1.0042 | SE ratio, binary, in sample |
| `properties[interval_calibration/in_sample_continuous__correctly_specified]:se_ratio` | 0.9823 | SE ratio, continuous, in sample |
| `properties[interval_calibration/stacked_binary__correctly_specified]:se_ratio` | 1.0080 | SE ratio, binary, stacked |
| `properties[interval_calibration/stacked_bounded__correctly_specified]:se_ratio` | 1.0046 | SE ratio, bounded, stacked |
| `properties[interval_calibration/in_sample_continuous__correctly_specified]:coverage` | 0.9455 | lowest calibration coverage |
| `properties[double_robustness/both_wrong]:standardized_bias` | 3.3371 | standardized bias of the both-wrong control |
| `properties[double_robustness/both_wrong]:exact_bias_over_sd` | 3.4338 | its exact-law limit |
| `properties[pooled_outcome/stacked_bounded]:se_ratio` | 1.0092 | SE ratio of the pooled fit, bounded, stacked |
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
| `margin:type_i_ceiling` | 0.1000 | type-I upper bound. No cell of this study reads it |
| `margin:paired_difference` | 0.1500 | paired similarity margin in pooled SDs. No cell of this study reads it |
| `margin:rmse_noninferiority` | 1.1000 | RMSE-ratio noninferiority bound. No cell of this study reads it |
| `margin:coverage_noninferiority` | -0.0250 | coverage-difference noninferiority bound. No cell of this study reads it |
| `margin:calibration_noninferiority` | 0.0500 | calibration-excess noninferiority bound. No cell of this study reads it |
| `margin:minimum_power` | 0.8000 | minimum power lower bound. No cell of this study reads it |
| `margin:root_n_slope` | -0.5000 | expected root-n slope. No cell of this study reads it |
| `margin:root_n_slope_lower` | -0.6250 | root-n slope lower bound. No cell of this study reads it |
| `margin:root_n_slope_upper` | -0.3750 | root-n slope upper bound. No cell of this study reads it |
| `margin:excluded_slope` | -0.2500 | slower rate the interval must exclude. No cell of this study reads it |
| `margin:union_model_se_lower` | 0.1000 | union-model SE-ratio screen, lower limit |
| `margin:union_model_se_upper` | 10 | union-model SE-ratio screen, upper limit |
| `margin:shrunken_se_factor` | 0.7000 | negative-control SE multiplier |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 28 | the same bound, in primary replications |

## Limitations

- **The option's correctness rests on the fast tier.** No study cell would read differently if
  the option were ignored, so the exact-law witness and the spy carry that claim.
- **Main-terms GLMs per arm, two binary arms.** The cells measure correct parametric per-arm
  regressions on three laws with two normal covariates. Flexible per-arm learners are not
  measured. You [choose and check the learners](../../user-guide/methods-learners.md#choosing-and-checking-learners)
  for your data.
- **No measured benefit.** The pooled fit is reported beside the per-arm fit and is unbiased
  under the correct mechanism here; the study claims the interval of the per-arm fit, not an
  advantage over the pooled one.
- **Which intervals the study supports.** The `T53` rows cover the ATE on binary outcomes in
  sample and stacked, and on bounded outcomes stacked. Only the in-sample binary fit also supports
  arm means. Stacked means read `experimental`, with or without an interval, as do continuous
  in-sample intervals without [declared bounds](../inference.md#rare-outcomes-in-point-tmle).
  Requesting either a risk ratio or an odds ratio makes every interval in the request
  experimental, including any ATE. A ratio or contrast computed after fitting also reads
  `experimental`, even with supported arm means. For the measured difference, request `ate`
  directly.

  The study does not cover the ATT, ATC, population attributable quantities, DR-TMLE, C-TMLE,
  more than two arms or weighted fits.
- **No comparator.** No maintained implementation reports this interval.

## Scope of the checks

In sample, the study checks ATE calibration and both arm means in the primary run.

The study option-outcome-by-arm measures the interval of a fit with one main-terms regression per
arm. No study cell would read differently if outcome_by_arm=True were ignored, because under the
study's correct treatment mechanism the pooled fit is also unbiased (cells pooled_outcome). The
evidence that each arm's regression reads only its own arm is the exact-law witness in
tests/unit/test_option_outcome_by_arm_witness.py.

In sample, the study checks ATE calibration only. No outcome bounds were declared.

With stacked predictions, the study checks ATE calibration only.

## Reproduction

`tests/canonical/option_outcome_by_arm/regenerate.py` regenerates the study and states the run
form. It runs no reference process, because the study has no comparator. The manifest records
the seeds, the margins, the estimator configuration and the source and result hashes, and the
run log records the commit, the clean tree and the wall time.

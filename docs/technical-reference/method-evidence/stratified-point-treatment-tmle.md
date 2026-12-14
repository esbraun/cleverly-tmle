# Ordinary point-treatment TMLE with baseline strata

This study validates ordinary point-treatment TMLE with baseline strata, `strata=["V"]`. A stratum
parameter is the marginal point-treatment parameter of the law inside one of a fixed number of
baseline strata. The construction is the marginal result applied inside each cell of a finite
partition, which is a standard step under the roadmap's
[Eligibility](../../roadmap.md#eligibility) conditions.

The fit fluctuates once. Its submodel carries one disjoint score block
$I(V=s) H_s / P_n(V=s)$ for each stratum $s$. $H_s$ is the marginal clever covariate built with
the within-stratum arm shares. Each stratum curve is $I(V=s) D_s / P_n(V=s)$, where $D_s$ is
the marginal influence curve computed inside the stratum. The fit also reports the marginal
parameters, and the marginal estimate is the empirical mixture of the stratum estimates.

## What was tested

| setting | declaration |
| --- | --- |
| stratum | $V \in \{0, 1, 2\}$ with probabilities 0.5, 0.3 and 0.2. The strata are unequal, so the $n / n_s$ weight of a stratum curve matters |
| covariate | $W \in \{0, 1, 2\}$ given $V$, with rows $(0.5, 0.3, 0.2)$, $(0.3, 0.4, 0.3)$ and $(0.2, 0.3, 0.5)$ |
| treatment | $g(w, v) = \operatorname{expit}(-0.3 + 0.5 w - 0.4 v)$, between 0.25 and 0.67 |
| outcome | binary, $Q(a, w, v) = \operatorname{expit}(-0.8 + a + 0.6 w + 0.9 v)$ |
| truth | exact. Every variable takes finitely many values, so `tests/studies/stratified_law.py` sums each truth and each efficient influence function over the 36 support points |
| fit | `TMLE(cross_fit=False, estimands=("ey", "ate"))` with main-terms logistic regressions on $(A, W, V)$ and $(W, V)$, which are correct for this law, and `g_bounds=(0.01, 0.99)` |
| primary scenario | `stratified_binary`, the two arm means and the ATE in each stratum, $n = 2000$, 1,000 replications |
| Monte Carlo inference | exact 99% intervals around every rate, and 99% intervals around every primary endpoint |

The law module records why two coefficients of $Q$ moved before the declaration commit. At the
first declared values the stratum ATEs were too close together, and the marginal-fluctuation
control could not move 1 SD in stratum 0. The change also raised the treated mean of stratum 2
from 0.858 to 0.936.

The comparator is R `tmle3` at commit `ed72f8a`, through `tmle_stratified(..., base_estimate = FALSE)`
in two stages. The first stage is `tmle_TSM_all()` and gives the six stratum arm means. The second
stage is `tmle_ATE(1, 0)` and gives the three stratum ATEs. `base_estimate = FALSE` drops the
marginal parameter, because the marginal clever covariate is the sum of the stratum columns and
would make the update collinear. [References](../../references.md#targeted-learning-in-general) gives the source locators.

The two implementations differ in one declared way. The `tmle3` ATE stage fluctuates one
clever-covariate column per stratum. The `cleverly` fit with `estimands=("ey", "ate")`
fluctuates the two arm columns of each stratum, as the
[ordinary point-treatment study](canonical-point-treatment-tmle.md) pairs it.

Two facts about the comparator shape the runner, `tests/canonical/tmle3_stratified/run_tmle3_stratified.R`.

| fact | what the runner does |
| --- | --- |
| `fit$summary` fails on a stratified spec with two base parameters. The fit stores the parameter names and initial estimates as matrices, and the summary builds 12 columns and names them with 10 names | it computes the same summary from `fit$estimates`: the covariance of the stacked curves with an $n - 1$ denominator, $\sqrt{\operatorname{diag} / n}$, and the Wald interval at 1.959964 |
| `get_strata_weights` merges the stratum column with the strata table under `sort = FALSE` | it checks on every replication that each row's one nonzero weight column is its own stratum, and that the weight is $n / n_s$ |

The table gives the estimands that are measured against the exact truth and not paired.

| estimand | why it is not paired |
| --- | --- |
| ATT and ATC | `Param_ATT$estimates` and `Param_ATC$estimates` read the counterfactual tasks of the training task, not of the task they receive. On a stratum subset the arm means and the treated share are then full-length vectors beside a subset-length outcome, and the estimate is the marginal one. The two parameters also update the treatment node, and `cleverly` does not fluctuate it |
| PAR | `Param_PAR` is not verified as safe on a subset at `ed72f8a` |

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| binary-outcome law with three unequal baseline strata | `ate[V=0]` | average treatment effect, in stratum V=0 | `cleverly` ordinary TMLE with baseline strata | -0.0026 to 0.0024 | 0.9530 | 1.0108 | pass |
| binary-outcome law with three unequal baseline strata | `ate[V=0]` | average treatment effect, in stratum V=0 | R `tmle3` stratified TMLE, `tmle_stratified` | -0.0026 to 0.0024 | 0.9500 | 1.0085 | pass |
| binary-outcome law with three unequal baseline strata | `ate[V=1]` | average treatment effect, in stratum V=1 | `cleverly` ordinary TMLE with baseline strata | -0.0014 to 0.0043 | 0.9510 | 1.0001 | pass |
| binary-outcome law with three unequal baseline strata | `ate[V=1]` | average treatment effect, in stratum V=1 | R `tmle3` stratified TMLE, `tmle_stratified` | -0.0014 to 0.0043 | 0.9440 | 0.9977 | pass |
| binary-outcome law with three unequal baseline strata | `ate[V=2]` | average treatment effect, in stratum V=2 | `cleverly` ordinary TMLE with baseline strata | -0.0044 to 0.000590 | 0.9580 | 1.0085 | pass |
| binary-outcome law with three unequal baseline strata | `ate[V=2]` | average treatment effect, in stratum V=2 | R `tmle3` stratified TMLE, `tmle_stratified` | -0.0044 to 0.000587 | 0.9500 | 1.0018 | pass |
| binary-outcome law with three unequal baseline strata | `ey[0][V=0]` | counterfactual mean under treatment arm '0', in stratum V=0 | `cleverly` ordinary TMLE with baseline strata | -0.0030 to 0.000807 | 0.9440 | 0.9699 | pass |
| binary-outcome law with three unequal baseline strata | `ey[0][V=0]` | counterfactual mean under treatment arm '0', in stratum V=0 | R `tmle3` stratified TMLE, `tmle_stratified` | -0.0030 to 0.000807 | 0.9420 | 0.9674 | pass |
| binary-outcome law with three unequal baseline strata | `ey[0][V=1]` | counterfactual mean under treatment arm '0', in stratum V=1 | `cleverly` ordinary TMLE with baseline strata | -0.0027 to 0.0017 | 0.9550 | 0.9781 | pass |
| binary-outcome law with three unequal baseline strata | `ey[0][V=1]` | counterfactual mean under treatment arm '0', in stratum V=1 | R `tmle3` stratified TMLE, `tmle_stratified` | -0.0027 to 0.0017 | 0.9480 | 0.9747 | pass |
| binary-outcome law with three unequal baseline strata | `ey[0][V=2]` | counterfactual mean under treatment arm '0', in stratum V=2 | `cleverly` ordinary TMLE with baseline strata | -0.000833 to 0.0028 | 0.9580 | 1.0103 | pass |
| binary-outcome law with three unequal baseline strata | `ey[0][V=2]` | counterfactual mean under treatment arm '0', in stratum V=2 | R `tmle3` stratified TMLE, `tmle_stratified` | -0.000833 to 0.0028 | 0.9430 | 1.0058 | pass |
| binary-outcome law with three unequal baseline strata | `ey[1][V=0]` | counterfactual mean under treatment arm '1', in stratum V=0 | `cleverly` ordinary TMLE with baseline strata | -0.0030 to 0.000506 | 0.9580 | 1.0189 | pass |
| binary-outcome law with three unequal baseline strata | `ey[1][V=0]` | counterfactual mean under treatment arm '1', in stratum V=0 | R `tmle3` stratified TMLE, `tmle_stratified` | -0.0030 to 0.000506 | 0.9570 | 1.0167 | pass |
| binary-outcome law with three unequal baseline strata | `ey[1][V=1]` | counterfactual mean under treatment arm '1', in stratum V=1 | `cleverly` ordinary TMLE with baseline strata | -0.000962 to 0.0028 | 0.9570 | 1.0240 | pass |
| binary-outcome law with three unequal baseline strata | `ey[1][V=1]` | counterfactual mean under treatment arm '1', in stratum V=1 | R `tmle3` stratified TMLE, `tmle_stratified` | -0.000962 to 0.0028 | 0.9470 | 1.0194 | pass |
| binary-outcome law with three unequal baseline strata | `ey[1][V=2]` | counterfactual mean under treatment arm '1', in stratum V=2 | `cleverly` ordinary TMLE with baseline strata | -0.0027 to 0.000813 | 0.9560 | 0.9933 | pass |
| binary-outcome law with three unequal baseline strata | `ey[1][V=2]` | counterfactual mean under treatment arm '1', in stratum V=2 | R `tmle3` stratified TMLE, `tmle_stratified` | -0.0027 to 0.000813 | 0.9170 | 0.9849 | **fail** |
<!-- /generated -->

## Agreement with the canonical implementation

<!-- generated: agreement -->
Comparator-backed: a paired comparison with `tmle3-stratified` on the same samples. Each row reports estimate equivalence within the declared margin, the RMSE ratio and the coverage difference, and names its comparison kind.

| law | estimand | what was compared | paired difference | share of margin used | RMSE ratio bound | coverage difference | comparison kind | calibration resolution | result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary-outcome law with three unequal baseline strata | `ate[V=0]` | average treatment effect, in stratum V=0 | 0.000001 | 0.000282 | 1.0004 | 0.0030 | matching implementation | 0.000351 vs 0.0500 | equivalent |
| binary-outcome law with three unequal baseline strata | `ate[V=1]` | average treatment effect, in stratum V=1 | 0.000007 | 0.0014 | 1.0037 | 0.0070 | matching implementation | 0.0069 vs 0.0500 | superior |
| binary-outcome law with three unequal baseline strata | `ate[V=2]` | average treatment effect, in stratum V=2 | 0.000001 | 0.000256 | 1.0031 | 0.0080 | matching implementation | 0.0025 vs 0.0500 | equivalent |
| binary-outcome law with three unequal baseline strata | `ey[0][V=0]` | counterfactual mean under treatment arm '0', in stratum V=0 | 4.362e-08 | 0.000012 | 1.0000 | 0.0020 | matching implementation | 0.0050 vs 0.0500 | equivalent |
| binary-outcome law with three unequal baseline strata | `ey[0][V=1]` | counterfactual mean under treatment arm '0', in stratum V=1 | 4.438e-08 | 0.000011 | 1.0000 | 0.0070 | matching implementation | 0.0069 vs 0.0500 | superior |
| binary-outcome law with three unequal baseline strata | `ey[0][V=2]` | counterfactual mean under treatment arm '0', in stratum V=2 | -1.943e-08 | 0.000006 | 1.0000 | 0.0150 | matching implementation | 0.000243 vs 0.0500 | superior |
| binary-outcome law with three unequal baseline strata | `ey[1][V=0]` | counterfactual mean under treatment arm '1', in stratum V=0 | 3.601e-09 | 0.000001 | 1.0000 | 0.0010 | matching implementation | 0.000123 vs 0.0500 | equivalent |
| binary-outcome law with three unequal baseline strata | `ey[1][V=1]` | counterfactual mean under treatment arm '1', in stratum V=1 | 4.951e-08 | 0.000014 | 1.0000 | 0.0100 | matching implementation | 0.000262 vs 0.0500 | equivalent |
| binary-outcome law with three unequal baseline strata | `ey[1][V=2]` | counterfactual mean under treatment arm '1', in stratum V=2 | 1.511e-07 | 0.000047 | 1.0000 | 0.0390 | matching implementation | 0.0173 vs 0.0500 | superior |
<!-- /generated -->

## Theory properties

The property cells fit only `cleverly`, against the exact truth. A label `v<s>_<parameter>` names
one stratum parameter.

| family | cells | n | replications |
| --- | --- | ---: | ---: |
| `interval_calibration` | each of the 18 stratum parameters of in-sample fits with `("ey", "ate", "att", "atc", "par")`, with a shrunken-SE and a noise control each | 2,000 | 2,400 |
| `interval_calibration` | the three stratum ATEs of the default cross-fitted fit, `cross_fit=True` with ten folds, with the same controls | 2,000 | 2,400 |
| `simultaneous_coverage` | `strata`, the default band over the 24 parameters of the in-sample fits, and `crossfit_strata`, the band over the 12 parameters of the cross-fitted fits | 2,000 | 2,400 |
| `double_robustness` | each stratum ATE with both nuisances correct, one correct, or neither. A wrong model is intercept-only | 2,000 | 1,200 |
| `stratum_targeting_necessity` | the outer stratum ATEs of a fit whose outcome regression omits $V$, against a longhand marginal fluctuation of the same regression on the same draws | 2,000 | 1,200 |

The marginal fluctuation solves the marginal score only. A regression that omits $V$ therefore
stays biased inside a stratum. The stratified fit solves each stratum's score, and it is
consistent there because $g$ is correct. The bias of the control is close to linear in $V$ and
its average is zero, so it nearly vanishes in the middle stratum. The family reads the two outer
strata, where `tests/unit/test_simultaneous_cell_design.py` puts the control at least 1 SD from
the truth. `tests/unit/test_stratified_influence_exact.py` checks the score block of every stratum.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `double_robustness` | `v0_ate__both_correct` | positive | average treatment effect in stratum V = 0: both the outcome regression and the treatment mechanism are correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0015 to 0.0031, margin 0.0077, SE ratio 1.0076 | pass |
| `double_robustness` | `v0_ate__both_wrong` | control | average treatment effect in stratum V = 0: both nuisances are misspecified | bias interval must fall entirely outside the margin, with the reported standard error still on the scale of the empirical spread | bias 0.0383 to 0.0430, margin 0.0078, SE ratio 0.9789 | pass |
| `double_robustness` | `v0_ate__outcome_correct` | positive | average treatment effect in stratum V = 0: only the outcome regression is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0030 to 0.0014, margin 0.0074, SE ratio 1.0067 | pass |
| `double_robustness` | `v0_ate__treatment_correct` | positive | average treatment effect in stratum V = 0: only the treatment mechanism is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0023 to 0.0024, margin 0.0079, SE ratio 1.0182 | pass |
| `double_robustness` | `v1_ate__both_correct` | positive | average treatment effect in stratum V = 1: both the outcome regression and the treatment mechanism are correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0024 to 0.0028, margin 0.0087, SE ratio 0.9971 | pass |
| `double_robustness` | `v1_ate__both_wrong` | control | average treatment effect in stratum V = 1: both nuisances are misspecified | bias interval must fall entirely outside the margin, with the reported standard error still on the scale of the empirical spread | bias 0.0272 to 0.0322, margin 0.0083, SE ratio 1.0355 | pass |
| `double_robustness` | `v1_ate__outcome_correct` | positive | average treatment effect in stratum V = 1: only the outcome regression is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0034 to 0.0018, margin 0.0086, SE ratio 0.9806 | pass |
| `double_robustness` | `v1_ate__treatment_correct` | positive | average treatment effect in stratum V = 1: only the treatment mechanism is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0031 to 0.0020, margin 0.0085, SE ratio 1.0528 | pass |
| `double_robustness` | `v2_ate__both_correct` | positive | average treatment effect in stratum V = 2: both the outcome regression and the treatment mechanism are correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0037 to 0.000930, margin 0.0078, SE ratio 0.9942 | pass |
| `double_robustness` | `v2_ate__both_wrong` | control | average treatment effect in stratum V = 2: both nuisances are misspecified | bias interval must fall entirely outside the margin, with the reported standard error still on the scale of the empirical spread | bias 0.0141 to 0.0186, margin 0.0075, SE ratio 1.0424 | pass |
| `double_robustness` | `v2_ate__outcome_correct` | positive | average treatment effect in stratum V = 2: only the outcome regression is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0029 to 0.0016, margin 0.0076, SE ratio 1.0276 | pass |
| `double_robustness` | `v2_ate__treatment_correct` | positive | average treatment effect in stratum V = 2: only the treatment mechanism is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0021 to 0.0027, margin 0.0080, SE ratio 0.9889 | pass |
| `interval_calibration` | `v0_atc__correctly_specified` | positive | average effect on the untreated in stratum V = 0: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9397 to 0.9626, SE ratio 0.9563 to 1.0288, empirical efficiency ratio 0.9752 to 1.0490, reported efficiency ratio 1.0022 to 1.0044 | pass |
| `interval_calibration` | `v0_atc__noise_control` | control | average effect on the untreated in stratum V = 0: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8164 to 0.8556, SE ratio 0.6852 to 0.7405, empirical efficiency ratio 1.3549 to 1.4640, reported efficiency ratio 1.0023 to 1.0043 | pass |
| `interval_calibration` | `v0_atc__shrunken_se_control` | control | average effect on the untreated in stratum V = 0: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8007 to 0.8413, SE ratio 0.6696 to 0.7213, empirical efficiency ratio 0.9737 to 1.0485, reported efficiency ratio 0.7015 to 0.7030 | pass |
| `interval_calibration` | `v0_ate__correctly_specified` | positive | average treatment effect in stratum V = 0: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9425 to 0.9648, SE ratio 0.9516 to 1.0236, empirical efficiency ratio 0.9790 to 1.0534, reported efficiency ratio 1.0014 to 1.0031 | pass |
| `interval_calibration` | `v0_ate__noise_control` | control | average treatment effect in stratum V = 0: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8103 to 0.8501, SE ratio 0.6880 to 0.7404, empirical efficiency ratio 1.3539 to 1.4572, reported efficiency ratio 1.0014 to 1.0031 | pass |
| `interval_calibration` | `v0_ate__shrunken_se_control` | control | average treatment effect in stratum V = 0: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.7977 to 0.8386, SE ratio 0.6656 to 0.7170, empirical efficiency ratio 0.9783 to 1.0540, reported efficiency ratio 0.7010 to 0.7022 | pass |
| `interval_calibration` | `v0_ate_crossfit__correctly_specified` | positive | average treatment effect in stratum V = 0, from the cross-fitted fit: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9425 to 0.9648, SE ratio 0.9591 to 1.0314, empirical efficiency ratio 0.9757 to 1.0490, reported efficiency ratio 1.0054 to 1.0072 | pass |
| `interval_calibration` | `v0_ate_crossfit__noise_control` | control | average treatment effect in stratum V = 0, from the cross-fitted fit: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8037 to 0.8441, SE ratio 0.6619 to 0.7143, empirical efficiency ratio 1.4089 to 1.5203, reported efficiency ratio 1.0055 to 1.0072 | pass |
| `interval_calibration` | `v0_ate_crossfit__shrunken_se_control` | control | average treatment effect in stratum V = 0, from the cross-fitted fit: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8016 to 0.8421, SE ratio 0.6709 to 0.7220, empirical efficiency ratio 0.9757 to 1.0499, reported efficiency ratio 0.7038 to 0.7050 | pass |
| `interval_calibration` | `v0_att__correctly_specified` | positive | average effect on the treated in stratum V = 0: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9397 to 0.9626, SE ratio 0.9488 to 1.0211, empirical efficiency ratio 0.9828 to 1.0582, reported efficiency ratio 1.0024 to 1.0050 | pass |
| `interval_calibration` | `v0_att__noise_control` | control | average effect on the treated in stratum V = 0: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8072 to 0.8473, SE ratio 0.6733 to 0.7240, empirical efficiency ratio 1.3863 to 1.4902, reported efficiency ratio 1.0024 to 1.0050 | pass |
| `interval_calibration` | `v0_att__shrunken_se_control` | control | average effect on the treated in stratum V = 0: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.7959 to 0.8370, SE ratio 0.6640 to 0.7146, empirical efficiency ratio 0.9831 to 1.0576, reported efficiency ratio 0.7017 to 0.7034 | pass |
| `interval_calibration` | `v0_ey0__correctly_specified` | positive | mean under no treatment in stratum V = 0: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9443 to 0.9663, SE ratio 0.9627 to 1.0392, empirical efficiency ratio 0.9647 to 1.0414, reported efficiency ratio 1.0012 to 1.0037 | pass |
| `interval_calibration` | `v0_ey0__noise_control` | control | mean under no treatment in stratum V = 0: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8242 to 0.8627, SE ratio 0.6825 to 0.7387, empirical efficiency ratio 1.3571 to 1.4689, reported efficiency ratio 1.0011 to 1.0037 | pass |
| `interval_calibration` | `v0_ey0__shrunken_se_control` | control | mean under no treatment in stratum V = 0: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.7946 to 0.8358, SE ratio 0.6745 to 0.7286, empirical efficiency ratio 0.9635 to 1.0406, reported efficiency ratio 0.7008 to 0.7026 | pass |
| `interval_calibration` | `v0_ey1__correctly_specified` | positive | mean under treatment in stratum V = 0: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9360 to 0.9597, SE ratio 0.9469 to 1.0187, empirical efficiency ratio 0.9836 to 1.0585, reported efficiency ratio 1.0006 to 1.0032 | pass |
| `interval_calibration` | `v0_ey1__noise_control` | control | mean under treatment in stratum V = 0: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8024 to 0.8429, SE ratio 0.6722 to 0.7231, empirical efficiency ratio 1.3851 to 1.4909, reported efficiency ratio 1.0006 to 1.0032 | pass |
| `interval_calibration` | `v0_ey1__shrunken_se_control` | control | mean under treatment in stratum V = 0: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8055 to 0.8457, SE ratio 0.6634 to 0.7140, empirical efficiency ratio 0.9823 to 1.0570, reported efficiency ratio 0.7004 to 0.7022 | pass |
| `interval_calibration` | `v0_par__correctly_specified` | positive | population attributable risk in stratum V = 0: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9365 to 0.9600, SE ratio 0.9468 to 1.0186, empirical efficiency ratio 0.9853 to 1.0603, reported efficiency ratio 1.0020 to 1.0058 | pass |
| `interval_calibration` | `v0_par__noise_control` | control | population attributable risk in stratum V = 0: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8303 to 0.8683, SE ratio 0.6864 to 0.7413, empirical efficiency ratio 1.3538 to 1.4622, reported efficiency ratio 1.0020 to 1.0058 | pass |
| `interval_calibration` | `v0_par__shrunken_se_control` | control | population attributable risk in stratum V = 0: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.7907 to 0.8322, SE ratio 0.6624 to 0.7126, empirical efficiency ratio 0.9860 to 1.0606, reported efficiency ratio 0.7014 to 0.7041 | pass |
| `interval_calibration` | `v1_atc__correctly_specified` | positive | average effect on the untreated in stratum V = 1: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9393 to 0.9622, SE ratio 0.9684 to 1.0469, empirical efficiency ratio 0.9602 to 1.0379, reported efficiency ratio 1.0025 to 1.0078 | pass |
| `interval_calibration` | `v1_atc__noise_control` | control | average effect on the untreated in stratum V = 1: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8164 to 0.8556, SE ratio 0.6953 to 0.7492, empirical efficiency ratio 1.3419 to 1.4453, reported efficiency ratio 1.0026 to 1.0078 | pass |
| `interval_calibration` | `v1_atc__shrunken_se_control` | control | average effect on the untreated in stratum V = 1: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8168 to 0.8560, SE ratio 0.6774 to 0.7318, empirical efficiency ratio 0.9614 to 1.0388, reported efficiency ratio 0.7017 to 0.7055 | pass |
| `interval_calibration` | `v1_ate__correctly_specified` | positive | average treatment effect in stratum V = 1: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9365 to 0.9600, SE ratio 0.9641 to 1.0412, empirical efficiency ratio 0.9633 to 1.0409, reported efficiency ratio 1.0014 to 1.0051 | pass |
| `interval_calibration` | `v1_ate__noise_control` | control | average treatment effect in stratum V = 1: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8225 to 0.8612, SE ratio 0.6912 to 0.7429, empirical efficiency ratio 1.3505 to 1.4514, reported efficiency ratio 1.0014 to 1.0051 | pass |
| `interval_calibration` | `v1_ate__shrunken_se_control` | control | average treatment effect in stratum V = 1: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8168 to 0.8560, SE ratio 0.6754 to 0.7274, empirical efficiency ratio 0.9652 to 1.0401, reported efficiency ratio 0.7010 to 0.7036 | pass |
| `interval_calibration` | `v1_ate_crossfit__correctly_specified` | positive | average treatment effect in stratum V = 1, from the cross-fitted fit: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9406 to 0.9634, SE ratio 0.9745 to 1.0497, empirical efficiency ratio 0.9577 to 1.0317, reported efficiency ratio 1.0035 to 1.0072 | pass |
| `interval_calibration` | `v1_ate_crossfit__noise_control` | control | average treatment effect in stratum V = 1, from the cross-fitted fit: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8068 to 0.8469, SE ratio 0.6733 to 0.7264, empirical efficiency ratio 1.3844 to 1.4932, reported efficiency ratio 1.0036 to 1.0073 | pass |
| `interval_calibration` | `v1_ate_crossfit__shrunken_se_control` | control | average treatment effect in stratum V = 1, from the cross-fitted fit: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8090 to 0.8489, SE ratio 0.6826 to 0.7355, empirical efficiency ratio 0.9562 to 1.0312, reported efficiency ratio 0.7025 to 0.7050 | pass |
| `interval_calibration` | `v1_att__correctly_specified` | positive | average effect on the treated in stratum V = 1: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9393 to 0.9622, SE ratio 0.9683 to 1.0439, empirical efficiency ratio 0.9653 to 1.0406, reported efficiency ratio 1.0047 to 1.0104 | pass |
| `interval_calibration` | `v1_att__noise_control` | control | average effect on the treated in stratum V = 1: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8137 to 0.8532, SE ratio 0.6839 to 0.7375, empirical efficiency ratio 1.3663 to 1.4739, reported efficiency ratio 1.0047 to 1.0105 | pass |
| `interval_calibration` | `v1_att__shrunken_se_control` | control | average effect on the treated in stratum V = 1: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8159 to 0.8552, SE ratio 0.6766 to 0.7320, empirical efficiency ratio 0.9640 to 1.0428, reported efficiency ratio 0.7033 to 0.7073 | pass |
| `interval_calibration` | `v1_ey0__correctly_specified` | positive | mean under no treatment in stratum V = 1: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9369 to 0.9604, SE ratio 0.9628 to 1.0388, empirical efficiency ratio 0.9659 to 1.0424, reported efficiency ratio 1.0016 to 1.0052 | pass |
| `interval_calibration` | `v1_ey0__noise_control` | control | mean under no treatment in stratum V = 1: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8229 to 0.8616, SE ratio 0.6877 to 0.7418, empirical efficiency ratio 1.3522 to 1.4590, reported efficiency ratio 1.0016 to 1.0053 | pass |
| `interval_calibration` | `v1_ey0__shrunken_se_control` | control | mean under no treatment in stratum V = 1: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8059 to 0.8461, SE ratio 0.6736 to 0.7275, empirical efficiency ratio 0.9660 to 1.0422, reported efficiency ratio 0.7011 to 0.7036 | pass |
| `interval_calibration` | `v1_ey1__correctly_specified` | positive | mean under treatment in stratum V = 1: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9425 to 0.9648, SE ratio 0.9631 to 1.0388, empirical efficiency ratio 0.9634 to 1.0385, reported efficiency ratio 0.9967 to 1.0040 | pass |
| `interval_calibration` | `v1_ey1__noise_control` | control | mean under treatment in stratum V = 1: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8063 to 0.8465, SE ratio 0.6763 to 0.7279, empirical efficiency ratio 1.3737 to 1.4788, reported efficiency ratio 0.9968 to 1.0039 | pass |
| `interval_calibration` | `v1_ey1__shrunken_se_control` | control | mean under treatment in stratum V = 1: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8020 to 0.8425, SE ratio 0.6739 to 0.7270, empirical efficiency ratio 0.9638 to 1.0384, reported efficiency ratio 0.6977 to 0.7027 | pass |
| `interval_calibration` | `v1_par__correctly_specified` | positive | population attributable risk in stratum V = 1: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9397 to 0.9626, SE ratio 0.9634 to 1.0414, empirical efficiency ratio 0.9643 to 1.0422, reported efficiency ratio 1.0014 to 1.0063 | pass |
| `interval_calibration` | `v1_par__noise_control` | control | population attributable risk in stratum V = 1: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8098 to 0.8497, SE ratio 0.6789 to 0.7310, empirical efficiency ratio 1.3732 to 1.4788, reported efficiency ratio 1.0014 to 1.0064 | pass |
| `interval_calibration` | `v1_par__shrunken_se_control` | control | population attributable risk in stratum V = 1: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8133 to 0.8529, SE ratio 0.6745 to 0.7300, empirical efficiency ratio 0.9627 to 1.0420, reported efficiency ratio 0.7010 to 0.7045 | pass |
| `interval_calibration` | `v2_atc__correctly_specified` | positive | average effect on the untreated in stratum V = 2: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9337 to 0.9578, SE ratio 0.9455 to 1.0208, empirical efficiency ratio 0.9874 to 1.0663, reported efficiency ratio 1.0026 to 1.0135 | pass |
| `interval_calibration` | `v2_atc__noise_control` | control | average effect on the untreated in stratum V = 2: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8063 to 0.8465, SE ratio 0.6690 to 0.7208, empirical efficiency ratio 1.3986 to 1.5076, reported efficiency ratio 1.0029 to 1.0137 | pass |
| `interval_calibration` | `v2_atc__shrunken_se_control` | control | average effect on the untreated in stratum V = 2: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8024 to 0.8429, SE ratio 0.6620 to 0.7147, empirical efficiency ratio 0.9876 to 1.0657, reported efficiency ratio 0.7020 to 0.7094 | pass |
| `interval_calibration` | `v2_ate__correctly_specified` | positive | average treatment effect in stratum V = 2: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9420 to 0.9645, SE ratio 0.9433 to 1.0193, empirical efficiency ratio 0.9847 to 1.0647, reported efficiency ratio 0.9993 to 1.0084 | pass |
| `interval_calibration` | `v2_ate__noise_control` | control | average treatment effect in stratum V = 2: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8042 to 0.8445, SE ratio 0.6710 to 0.7230, empirical efficiency ratio 1.3881 to 1.4954, reported efficiency ratio 0.9994 to 1.0084 | pass |
| `interval_calibration` | `v2_ate__shrunken_se_control` | control | average treatment effect in stratum V = 2: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8063 to 0.8465, SE ratio 0.6601 to 0.7134, empirical efficiency ratio 0.9846 to 1.0653, reported efficiency ratio 0.6995 to 0.7059 | pass |
| `interval_calibration` | `v2_ate_crossfit__correctly_specified` | positive | average treatment effect in stratum V = 2, from the cross-fitted fit: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9467 to 0.9681, SE ratio 0.9403 to 1.0116, empirical efficiency ratio 0.9998 to 1.0762, reported efficiency ratio 1.0070 to 1.0163 | pass |
| `interval_calibration` | `v2_ate_crossfit__noise_control` | control | average treatment effect in stratum V = 2, from the cross-fitted fit: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8155 to 0.8548, SE ratio 0.6840 to 0.7351, empirical efficiency ratio 1.3763 to 1.4784, reported efficiency ratio 1.0069 to 1.0164 | pass |
| `interval_calibration` | `v2_ate_crossfit__shrunken_se_control` | control | average treatment effect in stratum V = 2, from the cross-fitted fit: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.7916 to 0.8330, SE ratio 0.6578 to 0.7068, empirical efficiency ratio 1.0013 to 1.0771, reported efficiency ratio 0.7048 to 0.7114 | pass |
| `interval_calibration` | `v2_att__correctly_specified` | positive | average effect on the treated in stratum V = 2: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9369 to 0.9604, SE ratio 0.9534 to 1.0309, empirical efficiency ratio 0.9722 to 1.0515, reported efficiency ratio 0.9980 to 1.0073 | pass |
| `interval_calibration` | `v2_att__noise_control` | control | average effect on the treated in stratum V = 2: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8094 to 0.8493, SE ratio 0.6820 to 0.7339, empirical efficiency ratio 1.3667 to 1.4695, reported efficiency ratio 0.9980 to 1.0074 | pass |
| `interval_calibration` | `v2_att__shrunken_se_control` | control | average effect on the treated in stratum V = 2: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8094 to 0.8493, SE ratio 0.6672 to 0.7212, empirical efficiency ratio 0.9733 to 1.0518, reported efficiency ratio 0.6986 to 0.7051 | pass |
| `interval_calibration` | `v2_ey0__correctly_specified` | positive | mean under no treatment in stratum V = 2: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9379 to 0.9611, SE ratio 0.9549 to 1.0301, empirical efficiency ratio 0.9711 to 1.0488, reported efficiency ratio 0.9967 to 1.0044 | pass |
| `interval_calibration` | `v2_ey0__noise_control` | control | mean under no treatment in stratum V = 2: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.7990 to 0.8398, SE ratio 0.6773 to 0.7273, empirical efficiency ratio 1.3759 to 1.4771, reported efficiency ratio 0.9970 to 1.0045 | pass |
| `interval_calibration` | `v2_ey0__shrunken_se_control` | control | mean under no treatment in stratum V = 2: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8116 to 0.8513, SE ratio 0.6669 to 0.7214, empirical efficiency ratio 0.9712 to 1.0493, reported efficiency ratio 0.6978 to 0.7030 | pass |
| `interval_calibration` | `v2_ey1__correctly_specified` | positive | mean under treatment in stratum V = 2: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9411 to 0.9637, SE ratio 0.9393 to 1.0179, empirical efficiency ratio 0.9753 to 1.0552, reported efficiency ratio 0.9824 to 1.0015 | pass |
| `interval_calibration` | `v2_ey1__noise_control` | control | mean under treatment in stratum V = 2: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8033 to 0.8437, SE ratio 0.6723 to 0.7273, empirical efficiency ratio 1.3655 to 1.4744, reported efficiency ratio 0.9827 to 1.0016 | pass |
| `interval_calibration` | `v2_ey1__shrunken_se_control` | control | mean under treatment in stratum V = 2: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.7972 to 0.8382, SE ratio 0.6572 to 0.7117, empirical efficiency ratio 0.9769 to 1.0558, reported efficiency ratio 0.6878 to 0.7013 | pass |
| `interval_calibration` | `v2_par__correctly_specified` | positive | population attributable risk in stratum V = 2: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9383 to 0.9615, SE ratio 0.9568 to 1.0325, empirical efficiency ratio 0.9704 to 1.0476, reported efficiency ratio 0.9971 to 1.0071 | pass |
| `interval_calibration` | `v2_par__noise_control` | control | population attributable risk in stratum V = 2: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8024 to 0.8429, SE ratio 0.6663 to 0.7173, empirical efficiency ratio 1.3974 to 1.5047, reported efficiency ratio 0.9971 to 1.0072 | pass |
| `interval_calibration` | `v2_par__shrunken_se_control` | control | population attributable risk in stratum V = 2: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8120 to 0.8517, SE ratio 0.6697 to 0.7227, empirical efficiency ratio 0.9695 to 1.0471, reported efficiency ratio 0.6980 to 0.7049 | pass |
| `simultaneous_coverage` | `crossfit_strata__pointwise_joint_control` | control | the three marginal and nine stratum parameters of the cross-fitted fit: the pointwise 95% intervals of the same fits, read jointly | joint coverage upper endpoint must fall below the nominal rate | joint coverage 0.6481 to 0.6978 | pass |
| `simultaneous_coverage` | `crossfit_strata__simultaneous_band` | positive | the three marginal and nine stratum parameters of the cross-fitted fit: the max-t multiplier band over every estimand the law reports, from the same-row centered influence curves | joint coverage interval inside the calibration coverage band | joint coverage 0.9397 to 0.9626 | pass |
| `simultaneous_coverage` | `strata__pointwise_joint_control` | control | the six marginal and eighteen stratum parameters of the in-sample fit: the pointwise 95% intervals of the same fits, read jointly | joint coverage upper endpoint must fall below the nominal rate | joint coverage 0.6029 to 0.6541 | pass |
| `simultaneous_coverage` | `strata__simultaneous_band` | positive | the six marginal and eighteen stratum parameters of the in-sample fit: the max-t multiplier band over every estimand the law reports, from the same-row centered influence curves | joint coverage interval inside the calibration coverage band | joint coverage 0.9209 to 0.9473 | pass |
| `stratum_targeting_necessity` | `v0_ate__marginal_fluctuation` | control | average treatment effect in stratum V = 0: the same outcome regression with one marginal fluctuation per arm, averaged inside each stratum | bias interval must fall entirely outside the margin | bias -0.0371 to -0.0341, margin 0.0052 | pass |
| `stratum_targeting_necessity` | `v0_ate__stratified` | positive | average treatment effect in stratum V = 0: the stratified fit with an outcome regression that omits the stratum, so the per-stratum score blocks do all the adjusting | bias interval inside the equivalence margin | bias -0.0023 to 0.0023, margin 0.0077 | pass |
| `stratum_targeting_necessity` | `v2_ate__marginal_fluctuation` | control | average treatment effect in stratum V = 2: the same outcome regression with one marginal fluctuation per arm, averaged inside each stratum | bias interval must fall entirely outside the margin | bias 0.0758 to 0.0784, margin 0.0044 | pass |
| `stratum_targeting_necessity` | `v2_ate__stratified` | positive | average treatment effect in stratum V = 2: the stratified fit with an outcome regression that omits the stratum, so the per-stratum score blocks do all the adjusting | bias interval inside the equivalence margin | bias -0.0021 to 0.0026, margin 0.0079 | pass |
<!-- /generated -->

## Result

The study publishes under the `reporting` policy. Four verdicts are red. The
[red-cell ledger](red-cells.md) names `strata-boundary-mean` as the owner of the band cell and
`F3-normal-reference` as the owner of the three pointwise verdicts. Every other primary
test, paired comparison and property cell passed. The band rows are those of the band-finite-sample
rerun, which re-measured both bands on the committed fits with the new default band (Mammen
multiplier, 10,000 draws, each probability on its logit scale and each difference on its
$\operatorname{atanh}$ scale). Under the former band (Rademacher, identity scale) both bands were
red, at joint coverage 0.9046 and 0.9192 (`tests/canonical/band-rerun-decision.json`).

| verdict | result | reading |
| --- | --- | --- |
| paired comparison with `tmle3` | 9 of 9 equivalent | the stratum arm means and ATEs agree with `tmle_stratified` |
| primary truth test of `ey[1][V=2]`, both implementations | red. Coverage 0.9170 for each, with the lower 99% endpoint below the 0.90 floor | the bias is inside its margin and the SE ratio is 0.985. The treated mean of stratum 2 is 0.9358. At n = 2,000 the stratum holds about 157 treated rows and about 9 expected non-events, so its Wald interval under-covers, and `tmle3` shows the same coverage on the same draws |
| `v2_ey1` calibration cell | red. Coverage 0.9208 | the same mean, in the property sample |
| `strata` band | red. Joint coverage 0.9337, with a 99% interval from 0.9196 to 0.9462 | the declared diagnostic read the same rows at the design critical value, 2.846. That oracle band covers 0.9350, so it also under-covers, and the multiplier is not the main cause. The package critical value averages 2.834, which accounts for the 0.0013 between the two coverages. The band inherits the shortfall of the pointwise interval above |
| `crossfit_strata` band | pass. Joint coverage 0.9500 | the band over the 12 cross-fitted parameters |
| the other 17 calibration cells, three cross-fitted cells, and their controls | pass | every stratum parameter, ATT, ATC and PAR included, is calibrated at its efficiency bound |
| double robustness and stratum targeting | pass | the marginal-fluctuation control moves at least 1.1515 empirical SDs in each outer stratum, and the stratified fit stays inside its margin |

The route is the finite-sample one. The default band stays on, because nothing in the band's
construction failed. The study module records the diagnostic, and
[`tests/unit/test_band_shortfall_reading.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/unit/test_band_shortfall_reading.py) rebuilds
every number of it from the committed rows. [`strata-boundary-mean`](../../roadmap.md#red-cell-owners) owns the band verdict.

The three pointwise verdicts record the identity interval of a mean near its bound. The package now
forms the interval of an unclustered mean of a yes/no outcome on the logit scale
([small-sample scale](../inference.md#small-sample-scale)). On the same committed estimates and
standard errors that interval covers 0.950 for the `cleverly` row of `ey[1][V=2]` and 0.9496 for
the `v2_ey1` cell (`tests/canonical/tmle3_stratified/interval-audit.parquet`). The committed rows stay
as the record of the identity interval under
[`F3-normal-reference`](../../roadmap.md#red-cell-owners), and `tmle3` still reports the identity
interval.

## Refusals

| refusal | pinning test |
| --- | --- |
| `cv_evaluation=True` or `targeting_scheme="fold"` | `tests/unit/test_natural_course_crossfit.py::test_a_complete_outcome_fit_with_strata_meets_the_generic_strata_gate` |
| an incremental stratum without a treatment arm, an MSM singular inside a stratum, or a `DRTMLE` stratum with no trainable rows | `tests/unit/test_stratified_incremental_exact.py`, `tests/unit/test_stratified_msm_exact.py`, `tests/unit/test_refusals_before_the_nuisance_fit.py` |
| the cross-fitted arm-indexed missing-outcome contract | `tests/unit/test_stratified_refusals.py` |
| a stratum parameter in an omitted-variable or missingness sensitivity analysis | `tests/unit/test_stratified_targets.py` |

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | primary replications |
| `n` | 2000 | observations per primary replication |
| `independent_tests_total` | 18 | primary tests against truth |
| `independent_tests_passed` | 17 | of those, passing |
| `paired_tests_total` | 9 | external comparisons declared |
| `paired_tests_passed` | 9 | external comparisons passing |
| `property_cells_total` | 83 | repeated-sampling property cells |
| `property_cells_passed` | 83 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0626 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9170 | lowest measured primary-study coverage |
| `min_se_ratio_ci_lower` | 0.9177 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.0865 | highest bootstrap primary SE-ratio endpoint |
| `properties[simultaneous_coverage/strata__simultaneous_band]:coverage` | 0.9350 | joint coverage of the in-sample band over 24 parameters |
| `properties[simultaneous_coverage/strata__simultaneous_band]:coverage_ci_upper` | 0.9473 | its 99% upper endpoint |
| `properties[simultaneous_coverage/strata__pointwise_joint_control]:coverage` | 0.6288 | joint coverage of the pointwise intervals of the same fits |
| `properties[simultaneous_coverage/crossfit_strata__simultaneous_band]:coverage` | 0.9521 | joint coverage of the cross-fitted band over 12 parameters |
| `properties[simultaneous_coverage/crossfit_strata__simultaneous_band]:coverage_ci_upper` | 0.9626 | its 99% upper endpoint |
| `properties[simultaneous_coverage/crossfit_strata__pointwise_joint_control]:coverage` | 0.6733 | joint coverage of the cross-fitted pointwise intervals |
| `properties[interval_calibration/v2_ey1__correctly_specified]:coverage` | 0.9533 | coverage of the treated mean in the smallest stratum |
| `properties[stratum_targeting_necessity/v0_ate__stratified]:targeting_displacement` | 1.1515 | displacement of the marginal-fluctuation control, the less displaced outer stratum |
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
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:calibration_coverage_lower` | 0.9200 | calibration and joint-coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration and joint-coverage band, upper limit |
| `margin:type_i_ceiling` | 0.1000 | largest supported type-I rate. No cell of this study reads it |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear. No cell of this study reads it |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict. No cell of this study reads it |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:union_model_se_lower` | 0.1000 | union-model SE-ratio screen, lower limit |
| `margin:union_model_se_upper` | 10 | union-model SE-ratio screen, upper limit |
| `margin:shrunken_se_factor` | 0.7000 | factor the shrunken-SE control multiplies the standard error by |
| `margin:efficiency_ratio_lower` | 0.9000 | efficiency-ratio band, lower limit |
| `margin:efficiency_ratio_upper` | 1.1000 | efficiency-ratio band, upper limit |
| `margin:targeting_displacement` | 0.2500 | smallest displacement of the marginal-fluctuation control, in empirical SDs |
| `margin:reference_failure_bound` | 0.0100 | the reference failed-fit bound of the committed run |
| `margin:reference_failures_allowed` | 10 | failed reference primary fits per cell that bound allows |
| `margin:subject_failure_bound` | 0.0100 | the `cleverly` failed-fit bound of the committed run |
| `margin:subject_failures_allowed` | 10 | failed `cleverly` primary fits per cell that bound allows |
| `bound:ate[V=0]_standard_error` | 0.0308 | exact efficiency bound on the standard error of `ate[V=0]` at this n |
| `bound:ate[V=1]_standard_error` | 0.0347 | exact efficiency bound on the standard error of `ate[V=1]` at this n |
| `bound:ate[V=2]_standard_error` | 0.0309 | exact efficiency bound on the standard error of `ate[V=2]` at this n |
| `bound:ey[0][V=0]_standard_error` | 0.0226 | exact efficiency bound on the standard error of `ey[0][V=0]` at this n |
| `bound:ey[0][V=1]_standard_error` | 0.0259 | exact efficiency bound on the standard error of `ey[0][V=1]` at this n |
| `bound:ey[0][V=2]_standard_error` | 0.0228 | exact efficiency bound on the standard error of `ey[0][V=2]` at this n |
| `bound:ey[1][V=0]_standard_error` | 0.0216 | exact efficiency bound on the standard error of `ey[1][V=0]` at this n |
| `bound:ey[1][V=1]_standard_error` | 0.0235 | exact efficiency bound on the standard error of `ey[1][V=1]` at this n |
| `bound:ey[1][V=2]_standard_error` | 0.0212 | exact efficiency bound on the standard error of `ey[1][V=2]` at this n |

## Limitations

| limitation | what it means for use |
| --- | --- |
| One law with three strata and a binary treatment and outcome | A continuous outcome, more strata, or a multi-arm treatment is not measured |
| Main-terms logistic learners only | A flexible learner is not covered |
| No weights, clusters, missing outcomes or repeats | Each composition with strata is a separate study |
| ATT, ATC and PAR have no comparator | They are measured against the exact truth only |
| The stratum-targeting control reads the outer strata | The middle stratum's control could not fail. The exact-law test checks that stratum's score block |

## Reproduction

The [fixture README](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/tmle3_stratified/README.md)
gives the regeneration command. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/tmle3_stratified/manifest.json)
records the seeds, margins, laws, source hashes, and result hashes.

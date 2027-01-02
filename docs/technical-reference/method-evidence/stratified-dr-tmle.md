# DR-TMLE with baseline strata

**Recorded before** X151's F5, the smaller sparse-arm leverage correction. Refitted draws move the
red standard error comparison in stratum 2 by 0.5 percent. Rescaling all 800 committed rows leaves
it red (0.056 against 0.05), so a rerun would not fix it, and no passing verdict turns red.
The [recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). A paired probe of 100 committed draws of each cell
that the screen marked, at both versions, moves a cell's mean estimate by at most 0.029 standard
errors, one estimate by 1.91, and a cell's average standard error by at most 0.39 percent, and
changes the coverage of no interval; the committed rows, shifted by the probe's changes, keep every
verdict, so the result stands.

This study validates `DRTMLE(guard=("Q", "g"))` with baseline strata, `strata=["V"]`. The fit
solves every equation of the doubly robust alternation with one block per stratum. It fits every
reduced regression inside each stratum. Each stratum's estimate is then the DR-TMLE of the law
given $V = s$. [DR-TMLE estimands](../dr-tmle/supported-estimands.md#baseline-strata) states the
construction.

## What was tested

| setting | declaration |
| --- | --- |
| law | the complete-data binary law of Benkeser et al. (2017), Section 5.1, with a stratum $V \in \{0, 1, 2\}$ (probabilities 0.5, 0.3 and 0.2) that shifts both intercepts and the treatment effect. `tests/studies/stratified_alternating_law.py` computes each truth by one-dimensional quadrature |
| nuisances | a logistic outcome GLM on $(A, W_1, W_2, W_1 W_2, V, A V)$ and a logistic treatment GLM on $(W_1, W_2, W_1 W_2, V)$, both correct. A wrong GLM omits $W_1 W_2$ |
| fit | cross-fitted on ten folds, `reduction="univariate"`, Gaussian and binomial reduced GLMs, `g_bounds=(0.01, 0.99)` |
| primary scenario | `stratified_both_correct`: the two arm means and the ATE in each stratum, $n = 2000$, 800 replications |
| Monte Carlo inference | exact 99% intervals around every rate, and 99% intervals around every primary endpoint |

The comparator is R `drtmle` 1.1.2 at commit `538a3a2`. `drtmle` has no stratified form, so the
runner calls it once per stratum subset. Both sides read the same rows, the same ten-fold
assignment, and the subject's initial nuisance arrays. Inside a stratum, `drtmle` fits its
reduced regressions on the stratum's rows, which is the construction the subject uses.

| difference | effect |
| --- | --- |
| the subject's outer loop stops when every stratum's equations meet the stop rule. R `drtmle` stops on each subset alone | a stratum can take more rounds in the subject than in R |
| the marginal estimate of a stratified fit reduces on $(g_n, V)$. A marginal `drtmle` call reduces on $g_n$ alone | the three marginal names are not paired. The property cells measure the marginal ATE against its exact truth |

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ate[V=0]` | average treatment effect, in stratum V=0 | `cleverly` DR-TMLE with baseline strata | -0.0012 to 0.0046 | 0.9625 | 1.0832 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ate[V=0]` | average treatment effect, in stratum V=0 | R `drtmle`, once per stratum subset | -0.0015 to 0.0043 | 0.9525 | 1.0630 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ate[V=1]` | average treatment effect, in stratum V=1 | `cleverly` DR-TMLE with baseline strata | -0.000489 to 0.0072 | 0.9587 | 1.0246 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ate[V=1]` | average treatment effect, in stratum V=1 | R `drtmle`, once per stratum subset | -0.0012 to 0.0066 | 0.9437 | 1.0057 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ate[V=2]` | average treatment effect, in stratum V=2 | `cleverly` DR-TMLE with baseline strata | 0.0022 to 0.0123 | 0.9537 | 1.0166 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ate[V=2]` | average treatment effect, in stratum V=2 | R `drtmle`, once per stratum subset | 0.0021 to 0.0122 | 0.9387 | 0.9727 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[0][V=0]` | counterfactual mean under treatment arm '0', in stratum V=0 | `cleverly` DR-TMLE with baseline strata | -0.0038 to 0.0012 | 0.9625 | 1.0502 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[0][V=0]` | counterfactual mean under treatment arm '0', in stratum V=0 | R `drtmle`, once per stratum subset | -0.0035 to 0.0014 | 0.9450 | 1.0302 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[0][V=1]` | counterfactual mean under treatment arm '0', in stratum V=1 | `cleverly` DR-TMLE with baseline strata | -0.0054 to 0.000269 | 0.9575 | 1.0049 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[0][V=1]` | counterfactual mean under treatment arm '0', in stratum V=1 | R `drtmle`, once per stratum subset | -0.0053 to 0.000332 | 0.9513 | 0.9952 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[0][V=2]` | counterfactual mean under treatment arm '0', in stratum V=2 | `cleverly` DR-TMLE with baseline strata | -0.0033 to 0.0022 | 0.9688 | 1.0825 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[0][V=2]` | counterfactual mean under treatment arm '0', in stratum V=2 | R `drtmle`, once per stratum subset | -0.0032 to 0.0023 | 0.9575 | 1.0714 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[1][V=0]` | counterfactual mean under treatment arm '1', in stratum V=0 | `cleverly` DR-TMLE with baseline strata | -0.0015 to 0.0023 | 0.9625 | 1.0370 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[1][V=0]` | counterfactual mean under treatment arm '1', in stratum V=0 | R `drtmle`, once per stratum subset | -0.0016 to 0.0022 | 0.9587 | 1.0330 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[1][V=1]` | counterfactual mean under treatment arm '1', in stratum V=1 | `cleverly` DR-TMLE with baseline strata | -0.0021 to 0.0037 | 0.9650 | 1.0238 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[1][V=1]` | counterfactual mean under treatment arm '1', in stratum V=1 | R `drtmle`, once per stratum subset | -0.0027 to 0.0032 | 0.9537 | 1.0052 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[1][V=2]` | counterfactual mean under treatment arm '1', in stratum V=2 | `cleverly` DR-TMLE with baseline strata | 0.0023 to 0.0112 | 0.9400 | 0.9692 | pass |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[1][V=2]` | counterfactual mean under treatment arm '1', in stratum V=2 | R `drtmle`, once per stratum subset | 0.0022 to 0.0111 | 0.8925 | 0.9205 | **fail** |
<!-- /generated -->

## Agreement with the canonical implementation

<!-- generated: agreement -->
Comparator-backed: a paired comparison with `drtmle-r-stratified` on the same samples. Each row reports estimate equivalence within the declared margin, the RMSE ratio and the coverage difference, and names its comparison kind.

| law | estimand | what was compared | paired difference | share of margin used | RMSE ratio bound | coverage difference | comparison kind | calibration resolution | result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ate[V=0]` | average treatment effect, in stratum V=0 | 0.000339 | 0.0715 | 1.0052 | 0.0100 | related target | 0.0123 vs 0.0500 | superior |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ate[V=1]` | average treatment effect, in stratum V=1 | 0.000652 | 0.1025 | 1.0093 | 0.0150 | related target | 0.0123 vs 0.0500 | superior |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ate[V=2]` | average treatment effect, in stratum V=2 | 0.000169 | 0.0203 | 1.0251 | 0.0150 | related target | 0.0725 vs 0.0500 **>** | *underpowered* |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[0][V=0]` | counterfactual mean under treatment arm '0', in stratum V=0 | -0.000248 | 0.0608 | 1.0073 | 0.0175 | related target | 0.0138 vs 0.0500 | superior |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[0][V=1]` | counterfactual mean under treatment arm '0', in stratum V=1 | -0.000066 | 0.0141 | 1.0146 | 0.0062 | related target | 0.0213 vs 0.0500 | equivalent |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[0][V=2]` | counterfactual mean under treatment arm '0', in stratum V=2 | -0.000126 | 0.0276 | 1.0098 | 0.0112 | related target | 0.0106 vs 0.0500 | superior |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[1][V=0]` | counterfactual mean under treatment arm '1', in stratum V=0 | 0.000091 | 0.0292 | 1.0050 | 0.0038 | related target | 0.0039 vs 0.0500 | equivalent |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[1][V=1]` | counterfactual mean under treatment arm '1', in stratum V=1 | 0.000587 | 0.1212 | 1.0089 | 0.0112 | related target | 0.0126 vs 0.0500 | superior |
| Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances | `ey[1][V=2]` | counterfactual mean under treatment arm '1', in stratum V=2 | 0.000043 | 0.0058 | 1.0238 | 0.0475 | related target | 0.0495 vs 0.0500 | superior |
<!-- /generated -->

## Repeated-sampling properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `double_robustness` | `marginal_ate__both_correct` | positive | average treatment effect over every stratum, from the stratified fit: both the outcome regression and the treatment mechanism are correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias 0.0013 to 0.0042, margin 0.0062, SE ratio 0.9687 | pass |
| `double_robustness` | `marginal_ate__both_wrong` | control | average treatment effect over every stratum, from the stratified fit: both nuisances are misspecified | bias interval must fall entirely outside the margin, with the reported standard error still on the scale of the empirical spread | bias 0.2197 to 0.2237, margin 0.0055, SE ratio 2.4295 | pass |
| `double_robustness` | `marginal_ate__outcome_correct` | positive | average treatment effect over every stratum, from the stratified fit: only the outcome regression is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias 0.000440 to 0.0048, margin 0.0059, SE ratio 1.1044 | pass |
| `double_robustness` | `marginal_ate__treatment_correct` | positive | average treatment effect over every stratum, from the stratified fit: only the treatment mechanism is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias 0.0136 to 0.0185, margin 0.0067, SE ratio 0.9963 | **fail** |
| `double_robustness` | `v0_ate__both_correct` | positive | average treatment effect in stratum V = 0: both the outcome regression and the treatment mechanism are correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0011 to 0.0029, margin 0.0087, SE ratio 0.9785 | pass |
| `double_robustness` | `v0_ate__both_wrong` | control | average treatment effect in stratum V = 0: both nuisances are misspecified | bias interval must fall entirely outside the margin, with the reported standard error still on the scale of the empirical spread | bias 0.2267 to 0.2323, margin 0.0077, SE ratio 2.0627 | pass |
| `double_robustness` | `v0_ate__outcome_correct` | positive | average treatment effect in stratum V = 0: only the outcome regression is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.000165 to 0.0060, margin 0.0084, SE ratio 1.0294 | pass |
| `double_robustness` | `v0_ate__treatment_correct` | positive | average treatment effect in stratum V = 0: only the treatment mechanism is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias 0.0094 to 0.0162, margin 0.0093, SE ratio 0.9630 | **fail** |
| `double_robustness` | `v1_ate__both_correct` | positive | average treatment effect in stratum V = 1: both the outcome regression and the treatment mechanism are correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias 0.000831 to 0.0059, margin 0.0109, SE ratio 0.9937 | pass |
| `double_robustness` | `v1_ate__both_wrong` | control | average treatment effect in stratum V = 1: both nuisances are misspecified | bias interval must fall entirely outside the margin, with the reported standard error still on the scale of the empirical spread | bias 0.2218 to 0.2289, margin 0.0097, SE ratio 1.8733 | pass |
| `double_robustness` | `v1_ate__outcome_correct` | positive | average treatment effect in stratum V = 1: only the outcome regression is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0015 to 0.0061, margin 0.0104, SE ratio 1.0531 | pass |
| `double_robustness` | `v1_ate__treatment_correct` | positive | average treatment effect in stratum V = 1: only the treatment mechanism is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias 0.0123 to 0.0214, margin 0.0124, SE ratio 0.9504 | **fail** |
| `double_robustness` | `v2_ate__both_correct` | positive | average treatment effect in stratum V = 2: both the outcome regression and the treatment mechanism are correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias 0.0031 to 0.0097, margin 0.0143, SE ratio 0.9849 | pass |
| `double_robustness` | `v2_ate__both_wrong` | control | average treatment effect in stratum V = 2: both nuisances are misspecified | bias interval must fall entirely outside the margin, with the reported standard error still on the scale of the empirical spread | bias 0.1924 to 0.2010, margin 0.0118, SE ratio 1.7857 | pass |
| `double_robustness` | `v2_ate__outcome_correct` | positive | average treatment effect in stratum V = 2: only the outcome regression is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0027 to 0.0071, margin 0.0134, SE ratio 1.2566 | pass |
| `double_robustness` | `v2_ate__treatment_correct` | positive | average treatment effect in stratum V = 2: only the treatment mechanism is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias 0.0179 to 0.0286, margin 0.0147, SE ratio 1.0977 | **fail** |
| `interval_calibration` | `marginal_ate__correctly_specified` | positive | average treatment effect over every stratum, from the stratified fit: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9389 to 0.9639, SE ratio 0.9795 to 1.0630, empirical efficiency ratio 0.9755 to 1.0587, reported efficiency ratio 1.0322 to 1.0446 | pass |
| `interval_calibration` | `marginal_ate__noise_control` | control | average treatment effect over every stratum, from the stratified fit: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8178 to 0.8605, SE ratio 0.6885 to 0.7502, empirical efficiency ratio 1.3832 to 1.5074, reported efficiency ratio 1.0320 to 1.0450 | pass |
| `interval_calibration` | `marginal_ate__shrunken_se_control` | control | average treatment effect over every stratum, from the stratified fit: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8173 to 0.8601, SE ratio 0.6860 to 0.7453, empirical efficiency ratio 0.9751 to 1.0585, reported efficiency ratio 0.7224 to 0.7314 | pass |
| `interval_calibration` | `v0_ate__correctly_specified` | positive | average treatment effect in stratum V = 0: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9417 to 0.9661, SE ratio 0.9811 to 1.0673, empirical efficiency ratio 0.9672 to 1.0520, reported efficiency ratio 1.0278 to 1.0362 | pass |
| `interval_calibration` | `v0_ate__noise_control` | control | average treatment effect in stratum V = 0: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8236 to 0.8657, SE ratio 0.6966 to 0.7582, empirical efficiency ratio 1.3617 to 1.4803, reported efficiency ratio 1.0280 to 1.0363 | pass |
| `interval_calibration` | `v0_ate__shrunken_se_control` | control | average treatment effect in stratum V = 0: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8162 to 0.8591, SE ratio 0.6856 to 0.7476, empirical efficiency ratio 0.9663 to 1.0532, reported efficiency ratio 0.7197 to 0.7255 | pass |
| `interval_calibration` | `v1_ate__correctly_specified` | positive | average treatment effect in stratum V = 1: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9339 to 0.9600, SE ratio 0.9612 to 1.0451, empirical efficiency ratio 0.9951 to 1.0817, reported efficiency ratio 1.0352 to 1.0444 | pass |
| `interval_calibration` | `v1_ate__noise_control` | control | average treatment effect in stratum V = 1: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8210 to 0.8634, SE ratio 0.6986 to 0.7577, empirical efficiency ratio 1.3734 to 1.4887, reported efficiency ratio 1.0353 to 1.0444 | pass |
| `interval_calibration` | `v1_ate__shrunken_se_control` | control | average treatment effect in stratum V = 1: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8089 to 0.8525, SE ratio 0.6731 to 0.7309, empirical efficiency ratio 0.9966 to 1.0809, reported efficiency ratio 0.7246 to 0.7311 | pass |
| `interval_calibration` | `v2_ate__correctly_specified` | positive | average treatment effect in stratum V = 2: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9372 to 0.9626, SE ratio 0.9592 to 1.0438, empirical efficiency ratio 1.0348 to 1.1237, reported efficiency ratio 1.0626 to 1.0999 | **fail** |
| `interval_calibration` | `v2_ate__noise_control` | control | average treatment effect in stratum V = 2: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8141 to 0.8572, SE ratio 0.6920 to 0.7540, empirical efficiency ratio 1.4368 to 1.5556, reported efficiency ratio 1.0623 to 1.1006 | pass |
| `interval_calibration` | `v2_ate__shrunken_se_control` | control | average treatment effect in stratum V = 2: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.7953 to 0.8402, SE ratio 0.6710 to 0.7301, empirical efficiency ratio 1.0361 to 1.1246, reported efficiency ratio 0.7437 to 0.7701 | pass |
<!-- /generated -->

The property grid calibrates the marginal ATE and each stratum ATE of the both-correct fit, each
with a shrunken-SE control and a noise control. The robustness family fits the same targets under
four nuisance configurations. The marginal cells read the same fits as the stratum cells.

<!-- generated: result -->
17 of 18 primary checks passed. 23 of 28 scored property checks passed both individually and within their family. 11 of 16 positive checks passed. 12 of 12 control checks passed.

The registered pooled fit has marginal ATE bias of 0.6028 SD on 800 draws.
With only the treatment model correct, 4 of 4 pooled checks fail bias equivalence.
For the treated mean in stratum 2, Python passes with coverage 0.9400 (lower bound 0.9150).
For the treated mean in stratum 2, R fails with coverage 0.8925 (lower bound 0.8613).
The stratum 2 ATE calibration check fails. The empirical efficiency ratio has an upper bound of 1.1237 (0.0237 above 1.1000).

The paired ATE comparison is underpowered. Its calibration excess bound is 0.0618
against 0.0500 at resolution 0.0725.
The paired comparison asks whether the package matches R. The truth checks judge each implementation separately.
<!-- /generated -->

In stratum 2 the package's interval is wider than R's, as the SE ratios in the accuracy table
show. The package's variance carries the
[arm leverage correction](../inference.md#arm-leverage-correction), and R `drtmle` has no such
factor. The underpowered comparison therefore leaves open whether the package's interval is too
wide. The owner `X8-drtmle-small-stratum` in the [roadmap](../../roadmap.md#red-cell-owners)
records the three results in stratum 2 that do not pass: the R truth check, the calibration check
and the paired comparison. The owner `X8-drtmle-one-sided-bias` records the four bias failures.

The [foldwise ladder](stratified-dr-tmle-foldwise.md) studies bias under the shipped default.

The separate [X8 diagnostic](https://github.com/esbraun/cleverly-tmle/tree/51c9a6ea3a3/tests/diagnostics/x8_drtmle_treatment_correct) at commit `51c9a6ea3a3` used 400 draws at n = 2,000 and 200 at n = 8,000.
Inside each stratum, the shipped unstratified `DRTMLE` and R `drtmle`, handed the same initial
arrays, carry a positive bias too. The direction is shared in every stratum, and the size mostly is. In stratum 2 the
package's bias, 0.0237, exceeds R's, 0.0157, on the same arrays: the paired difference is 0.0080
with a standard error of 0.0018. The shipped unstratified fit on the stratum's rows has the
package's bias there to 2e-5, so the excess belongs to `DRTMLE` at about 400 rows and not to the
strata. This is the one-sided bias that `RM18-one-sided-bias` records for the unstratified study
on the same law.

The marginal estimate is the mixture of the stratum estimates, so it inherits their bias. Its
bias is 0.56 of its spread at n = 2,000 (99% interval 0.43 to 0.69), and 0.43 at n = 8,000 (0.25
to 0.61). The two intervals overlap, so the diagnostic does not establish that the bias contracts
faster than the spread.

The study was declared under `reporting`.

## Measured values and declared margins

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 800 | paired replications |
| `n` | 2000 | observations per primary replication |
| `independent_tests_passed` | 17 | truth tests passing |
| `independent_tests_total` | 18 | truth tests reported |
| `paired_tests_passed` | 8 | paired comparisons passing |
| `paired_tests_total` | 9 | paired comparisons reported |
| `property_cells_passed` | 23 | property cells passing |
| `property_cells_total` | 28 | property cells reported |
| `max_standardized_bias` | 0.1375 | largest primary standardized bias |
| `min_coverage` | 0.8925 | lowest primary coverage |
| `max_margin_utilization` | 0.1212 | largest paired similarity-margin share |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | nominal test size |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:bootstrap_replicates` | 10000 | bootstrap replications |
| `margin:standardized_bias` | 0.2500 | standardized-bias margin |
| `margin:union_model_se_lower` | 0.1000 | union-model SE-ratio screen, lower limit |
| `margin:union_model_se_upper` | 10 | union-model SE-ratio screen, upper limit |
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
| `margin:minimum_power` | 0.8000 | minimum power lower bound |
| `margin:root_n_slope` | -0.5000 | expected root-n slope |
| `margin:root_n_slope_lower` | -0.6250 | root-n slope lower bound |
| `margin:root_n_slope_upper` | -0.3750 | root-n slope upper bound |
| `margin:excluded_slope` | -0.2500 | slower rate the interval must exclude |
| `margin:efficiency_ratio_lower` | 0.9000 | efficiency-ratio lower bound |
| `margin:efficiency_ratio_upper` | 1.1000 | efficiency-ratio upper bound |
| `margin:shrunken_se_factor` | 0.7000 | negative-control SE multiplier |
| `margin:reference_failure_bound` | 0.0100 | the reference failed-fit bound of the committed run |
| `margin:reference_failures_allowed` | 8 | failed reference primary fits per cell that bound allows |
| `margin:subject_failure_bound` | 0.0100 | the `cleverly` failed-fit bound of the committed run |
| `margin:subject_failures_allowed` | 8 | failed `cleverly` primary fits per cell that bound allows |
| `bound:marginal_ate_standard_error` | 0.0233 | efficiency-bound standard error by quadrature at primary n |
| `bound:v0_ate_standard_error` | 0.0330 | efficiency-bound standard error by quadrature at primary n |
| `bound:v1_ate_standard_error` | 0.0417 | efficiency-bound standard error by quadrature at primary n |
| `bound:v2_ate_standard_error` | 0.0526 | efficiency-bound standard error by quadrature at primary n |

## Limits

- The study covers one law with one three-level stratum and a complete binary outcome.
- The study fits only the univariate reduction at `guard=("Q", "g")`. The exact-law tests in
  `tests/unit/test_stratified_drtmle_exact.py` cover the other guards, the bivariate reduction,
  three arms, and the missing-outcome and composite routes.
- The marginal estimate has no paired comparator.
- The law keeps the symmetry of the paper law in each stratum, so it is H1 in both branches.
  The one-correct cells therefore measure second-order terms only. `tests/unit/test_drtmle_h1_symmetry.py`
  pins it for the unstratified law, and the argument is the same per stratum, and [the theorem](../dr-tmle/theorem.md#the-conditioning-terms-are-linear-in-one-error) states why it matters.

## Scope of the checks

With pooled reductions and a correct treatment model the SE ratio for the marginal ATE was 0.9963.

With pooled reductions and a correct treatment model the SE ratio for V = 0 was 0.9630.

With pooled reductions and a correct treatment model the SE ratio for V = 1 was 0.9504.

With pooled reductions and a correct treatment model the SE ratio for V = 2 was 1.0977.

In stratum 2 the calibration intervals were 0.9372 to 0.9626 for coverage, 0.9592 to 1.0438 for
the SE ratio, 1.0348 to 1.1237 for empirical efficiency and 1.0626 to 1.0999 for reported
efficiency.

The paired ATE comparison at V = 2 lacked power. Its calibration excess bound was 0.0618 against
0.0500 at resolution 0.0725. The estimate difference interval was −0.0011 to 0.0015 within a
margin of 0.0083.

The red treatment_correct cells fit the pooled reduced regressions. Under the foldwise default the
marginal ATE bias reads 0.40, 0.27 and 0.20 SD at n = 2,000, 4,000 and 8,000 and contracts faster
than n^-1/2, consistent with second order (log-bias slope -1.07, 99% interval -1.22 to -0.93.
Stratified-drtmle-foldwise).

For the stratified treated mean at V = 2, coverage was 0.94 for cleverly and 0.8925 for the
reference. Only the reference failed this truth check.

## Reproduction

The [fixture README](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/drtmle_stratified/README.md),
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/drtmle_stratified/manifest.json),
[replications](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/drtmle_stratified/replicates.parquet),
[paired decisions](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/drtmle_stratified/equivalence.csv),
and [property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/drtmle_stratified/properties.csv)
carry the protocol, provenance, and every published row.

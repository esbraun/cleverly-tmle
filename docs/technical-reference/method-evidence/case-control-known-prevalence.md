# The case-control TMLE with a known prevalence

**Rerun pending.** Its over-wide cells rest on a larger sparse-arm leverage correction than the
package now applies.
The [rerun ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/reruns-pending.md)
identifies the recorded run.

This study measures the interval of `TMLE` on a case-control sample whose population prevalence
is known. Design I draws cases and controls independently, the fit weights each control by
$q_0 / ((1 - q_0) J)$ for $J$ controls per case, and the variance is centred within each outcome
stratum. Design II matches $J$ controls to each case on a discrete $M$, weights each control by
$q_0 (1 - q_0(1 \mid m)) / q_0(1 \mid m)$, and reads the matched set as the unit of a cluster
variance (van der Laan 2008;
[two-phase and case-control samples](../point-treatment-tmle.md#two-phase-and-case-control-samples)).
Beside the primary fit, each design fits arms that misread the design, so that the study shows
the failures its property cells target.

**No canonical implementation is compared.** No package fits this estimator with this variance. A
zero-row equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| population | $W_1 \sim N(0, 1)$, $W_2 \sim \mathrm{Bern}(0.4)$, $M = 1[W_1 \ge -0.5] + 1[W_1 \ge 0.5]$, $A \mid W \sim \mathrm{Bern}(\operatorname{expit}(-0.3 + 0.5 W_1 + 0.5 W_2))$, $Y \mid A, W \sim \mathrm{Bern}(\operatorname{expit}(\gamma + 1.2 A + 1.2 W_1 + 0.6 W_2))$ with $\gamma$ setting the prevalence $q_0$ to 0.10 |
| designs | design I at $J = 1$ and $J = 3$ controls per case (`design_i_j1`, `design_i_j3`); design II at $J = 2$ controls matched on $M$ (`design_ii_j2`); 2,000 cases per sample |
| targets | `ey1`, `ey0`, `ate`, and `rr` on the log scale |
| nuisances | logistic outcome and treatment models on $W_1$, $W_2$ and the indicators of $M$. The outcome model is correct under the population and under every sampling law an arm reads, and the treatment model under the population |
| `case_control` | the primary: design I at the declared $q_0$ with the stratified variance, design II at the declared $q_0(1 \mid m)$ with the set variance, `prevalence_se = 0` |
| `iid_rows` (design I) | the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance |
| `own_weights_iid` (design II) | the primary's fit at its own weights held as fixed probability weights, which reads the rows of a matched set as independent |
| `unweighted` (design I) | the TMLE that ignores the design |
| `design_i_weights` (design II) | the matched sample weighted as a design-I sample |
| primary | 1,200 samples per design, the primary arm. The framework defaults: the 99% Student bias interval inside 0.25 SD, the lower end of the 99% Clopper-Pearson coverage interval at or above 0.90, and the SE-ratio interval inside 0.80 to 1.20 |
| property draws | 3,600 per design, every arm of the design on each sample |
| seeds | `seed=20271721` and `resampling_seed=20271722` |
| policy | `reporting`: the X151 F1+F5 regeneration left the three matched two-control `interval_calibration` cells (ATE, treated mean, RR) over-wide, owned by `X151-F5` |

The calibration count was sized at target from a 2,000-draw pilot per design
(`tests/studies/case_control_known_prevalence_pilot.py`), which confirmed no departure, and stayed
at the shared spread constant's 3,600 below the ceiling of 6,000.
`tests/unit/test_case_control_known_prevalence_design.py` recomputes every exact-law constant and
checks it by Monte Carlo.

The reading was declared before any run, in the docstring of
[`tests/studies/case_control_known_prevalence.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/case_control_known_prevalence.py).
That rule governed initial registration. The current reporting record retains the two support
rows with the matched calibration limitation under `X151-F5`.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of one control per case, 2,000 cases | `case_control: ate` | average treatment effect; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000289 to 0.000577 | 0.9508 | 0.9999 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of one control per case, 2,000 cases | `case_control: ey0` | mean outcome under no treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000063 to 0.000390 | 0.9508 | 1.0139 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of one control per case, 2,000 cases | `case_control: ey1` | mean outcome under treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | 0.000077 to 0.000537 | 0.9375 | 0.9860 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of one control per case, 2,000 cases | `case_control: rr` | risk ratio, on the log scale; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.0052 to 0.0064 | 0.9533 | 1.0067 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of three controls per case, 2,000 cases | `case_control: ate` | average treatment effect; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000422 to 0.000223 | 0.9508 | 0.9887 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of three controls per case, 2,000 cases | `case_control: ey0` | mean outcome under no treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000090 to 0.000275 | 0.9458 | 0.9949 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of three controls per case, 2,000 cases | `case_control: ey1` | mean outcome under treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000164 to 0.000151 | 0.9517 | 0.9916 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of three controls per case, 2,000 cases | `case_control: rr` | risk ratio, on the log scale; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.0054 to 0.0037 | 0.9450 | 0.9906 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design II: two controls matched to each case on M, a band of W1, 2,000 cases | `case_control: ate` | average treatment effect; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000094 to 0.000623 | 0.9592 | 1.0154 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design II: two controls matched to each case on M, a band of W1, 2,000 cases | `case_control: ey0` | mean outcome under no treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000045 to 0.000352 | 0.9625 | 1.0444 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design II: two controls matched to each case on M, a band of W1, 2,000 cases | `case_control: ey1` | mean outcome under treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | 0.000102 to 0.000734 | 0.9592 | 1.0233 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design II: two controls matched to each case on M, a band of W1, 2,000 cases | `case_control: rr` | risk ratio, on the log scale; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.0033 to 0.0053 | 0.9642 | 1.0347 | pass |
<!-- /generated -->

## Theory properties

| family | what it asks | how it fails |
| --- | --- | --- |
| `interval_calibration` | do the 99% confidence intervals lie inside 0.93 to 1.07 for the SE ratio and 0.92 to 0.98 for coverage, for each target of each design | a shrunken-SE control multiplies each SE by 0.70, and a noise control adds independent noise at the set curve's SD over $\sqrt{n_1}$. Each must put its SE-ratio interval below 0.93. On design I the i.i.d.-row arm's `ey1` and `ey0`, whose exact SE ratios are 1.56 to 1.73 and 1.14, must put theirs above 1.07 |
| `design_bias` | does an arm that misreads the design leave its standardized-bias interval wholly outside the margin, against the population truth | the unweighted arm of design I, and design II weighted as design I, each on all four targets |

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `design_bias` | `design_i_weights_design_ii_j2_ate__control` | control | the average treatment effect in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the matched sample weighted as a design-I sample, read against the population truth | must fail: the standardized-bias interval wholly outside the margin | bias 0.0068 to 0.0071, margin 0.0011 | pass |
| `design_bias` | `design_i_weights_design_ii_j2_ey0__control` | control | the mean outcome under no treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the matched sample weighted as a design-I sample, read against the population truth | must fail: the standardized-bias interval wholly outside the margin | bias -0.0035 to -0.0033, margin 0.000585 | pass |
| `design_bias` | `design_i_weights_design_ii_j2_ey1__control` | control | the mean outcome under treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the matched sample weighted as a design-I sample, read against the population truth | must fail: the standardized-bias interval wholly outside the margin | bias 0.0035 to 0.0037, margin 0.000573 | pass |
| `design_bias` | `design_i_weights_design_ii_j2_rr__control` | control | the risk ratio, on the log scale in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the matched sample weighted as a design-I sample, read against the population truth | must fail: the standardized-bias interval wholly outside the margin | bias 0.0920 to 0.0973, margin 0.0156 | pass |
| `design_bias` | `unweighted_design_i_j1_ate__control` | control | the average treatment effect in design I: independent samples of cases and of one control per case, 2,000 cases: the unweighted TMLE, which ignores the design, read against the population truth | must fail: the standardized-bias interval wholly outside the margin | bias 0.1350 to 0.1363, margin 0.0038 | pass |
| `design_bias` | `unweighted_design_i_j1_ey0__control` | control | the mean outcome under no treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the unweighted TMLE, which ignores the design, read against the population truth | must fail: the standardized-bias interval wholly outside the margin | bias 0.3079 to 0.3088, margin 0.0026 | pass |
| `design_bias` | `unweighted_design_i_j1_ey1__control` | control | the mean outcome under treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the unweighted TMLE, which ignores the design, read against the population truth | must fail: the standardized-bias interval wholly outside the margin | bias 0.4438 to 0.4443, margin 0.0015 | pass |
| `design_bias` | `unweighted_design_i_j1_rr__control` | control | the risk ratio, on the log scale in design I: independent samples of cases and of one control per case, 2,000 cases: the unweighted TMLE, which ignores the design, read against the population truth | must fail: the standardized-bias interval wholly outside the margin | bias -0.4841 to -0.4809, margin 0.0093 | pass |
| `design_bias` | `unweighted_design_i_j3_ate__control` | control | the average treatment effect in design I: independent samples of cases and of three controls per case, 2,000 cases: the unweighted TMLE, which ignores the design, read against the population truth | must fail: the standardized-bias interval wholly outside the margin | bias 0.0801 to 0.0809, margin 0.0022 | pass |
| `design_bias` | `unweighted_design_i_j3_ey0__control` | control | the mean outcome under no treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the unweighted TMLE, which ignores the design, read against the population truth | must fail: the standardized-bias interval wholly outside the margin | bias 0.0987 to 0.0991, margin 0.0014 | pass |
| `design_bias` | `unweighted_design_i_j3_ey1__control` | control | the mean outcome under treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the unweighted TMLE, which ignores the design, read against the population truth | must fail: the standardized-bias interval wholly outside the margin | bias 0.1792 to 0.1795, margin 0.000932 | pass |
| `design_bias` | `unweighted_design_i_j3_rr__control` | control | the risk ratio, on the log scale in design I: independent samples of cases and of three controls per case, 2,000 cases: the unweighted TMLE, which ignores the design, read against the population truth | must fail: the standardized-bias interval wholly outside the margin | bias -0.2237 to -0.2198, margin 0.0115 | pass |
| `interval_calibration` | `case_control_design_i_j1_ate__gated` | positive | the average treatment effect in design I: independent samples of cases and of one control per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9378 to 0.9571, SE ratio 0.9709 to 1.0327 | pass |
| `interval_calibration` | `case_control_design_i_j1_ate__noise_control` | control | the average treatment effect in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8254 to 0.8570, SE ratio 0.6990 to 0.7424 | pass |
| `interval_calibration` | `case_control_design_i_j1_ate__shrunken_se_control` | control | the average treatment effect in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8150 to 0.8474, SE ratio 0.6795 to 0.7227 | pass |
| `interval_calibration` | `case_control_design_i_j1_ey0__gated` | positive | the mean outcome under no treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9315 to 0.9518, SE ratio 0.9639 to 1.0239 | pass |
| `interval_calibration` | `case_control_design_i_j1_ey0__noise_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8165 to 0.8488, SE ratio 0.6872 to 0.7319 | pass |
| `interval_calibration` | `case_control_design_i_j1_ey0__shrunken_se_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8093 to 0.8421, SE ratio 0.6753 to 0.7171 | pass |
| `interval_calibration` | `case_control_design_i_j1_ey1__gated` | positive | the mean outcome under treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9393 to 0.9584, SE ratio 0.9709 to 1.0339 | pass |
| `interval_calibration` | `case_control_design_i_j1_ey1__noise_control` | control | the mean outcome under treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8237 to 0.8554, SE ratio 0.6888 to 0.7341 | pass |
| `interval_calibration` | `case_control_design_i_j1_ey1__shrunken_se_control` | control | the mean outcome under treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8084 to 0.8413, SE ratio 0.6802 to 0.7232 | pass |
| `interval_calibration` | `case_control_design_i_j1_rr__gated` | positive | the risk ratio, on the log scale in design I: independent samples of cases and of one control per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9369 to 0.9564, SE ratio 0.9703 to 1.0307 | pass |
| `interval_calibration` | `case_control_design_i_j1_rr__noise_control` | control | the risk ratio, on the log scale in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8193 to 0.8514, SE ratio 0.6888 to 0.7310 | pass |
| `interval_calibration` | `case_control_design_i_j1_rr__shrunken_se_control` | control | the risk ratio, on the log scale in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8104 to 0.8431, SE ratio 0.6797 to 0.7226 | pass |
| `interval_calibration` | `case_control_design_i_j3_ate__gated` | positive | the average treatment effect in design I: independent samples of cases and of three controls per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9405 to 0.9594, SE ratio 0.9782 to 1.0406 | pass |
| `interval_calibration` | `case_control_design_i_j3_ate__noise_control` | control | the average treatment effect in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8124 to 0.8450, SE ratio 0.6825 to 0.7250 | pass |
| `interval_calibration` | `case_control_design_i_j3_ate__shrunken_se_control` | control | the average treatment effect in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8162 to 0.8485, SE ratio 0.6847 to 0.7288 | pass |
| `interval_calibration` | `case_control_design_i_j3_ey0__gated` | positive | the mean outcome under no treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9423 to 0.9609, SE ratio 0.9854 to 1.0480 | pass |
| `interval_calibration` | `case_control_design_i_j3_ey0__noise_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8173 to 0.8496, SE ratio 0.6916 to 0.7344 | pass |
| `interval_calibration` | `case_control_design_i_j3_ey0__shrunken_se_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8196 to 0.8517, SE ratio 0.6905 to 0.7335 | pass |
| `interval_calibration` | `case_control_design_i_j3_ey1__gated` | positive | the mean outcome under treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9393 to 0.9584, SE ratio 0.9677 to 1.0280 | pass |
| `interval_calibration` | `case_control_design_i_j3_ey1__noise_control` | control | the mean outcome under treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8214 to 0.8533, SE ratio 0.6880 to 0.7304 | pass |
| `interval_calibration` | `case_control_design_i_j3_ey1__shrunken_se_control` | control | the mean outcome under treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8119 to 0.8445, SE ratio 0.6779 to 0.7205 | pass |
| `interval_calibration` | `case_control_design_i_j3_rr__gated` | positive | the risk ratio, on the log scale in design I: independent samples of cases and of three controls per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9426 to 0.9612, SE ratio 0.9833 to 1.0448 | pass |
| `interval_calibration` | `case_control_design_i_j3_rr__noise_control` | control | the risk ratio, on the log scale in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8237 to 0.8554, SE ratio 0.6960 to 0.7400 | pass |
| `interval_calibration` | `case_control_design_i_j3_rr__shrunken_se_control` | control | the risk ratio, on the log scale in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8191 to 0.8512, SE ratio 0.6880 to 0.7315 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ate__gated` | positive | the average treatment effect in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the case-control TMLE at the known prevalence given M, the matched set as the unit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9533 to 0.9699, SE ratio 1.0157 to 1.0805 | **fail** |
| `interval_calibration` | `case_control_design_ii_j2_ate__noise_control` | control | the average treatment effect in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8390 to 0.8695, SE ratio 0.7248 to 0.7709 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ate__shrunken_se_control` | control | the average treatment effect in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8361 to 0.8669, SE ratio 0.7112 to 0.7567 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ey0__gated` | positive | the mean outcome under no treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the case-control TMLE at the known prevalence given M, the matched set as the unit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9423 to 0.9609, SE ratio 0.9893 to 1.0516 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ey0__noise_control` | control | the mean outcome under no treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8274 to 0.8589, SE ratio 0.7036 to 0.7475 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ey0__shrunken_se_control` | control | the mean outcome under no treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8214 to 0.8533, SE ratio 0.6927 to 0.7360 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ey1__gated` | positive | the mean outcome under treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the case-control TMLE at the known prevalence given M, the matched set as the unit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9554 to 0.9717, SE ratio 1.0087 to 1.0710 | **fail** |
| `interval_calibration` | `case_control_design_ii_j2_ey1__noise_control` | control | the mean outcome under treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8367 to 0.8674, SE ratio 0.7122 to 0.7564 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ey1__shrunken_se_control` | control | the mean outcome under treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8266 to 0.8581, SE ratio 0.7068 to 0.7500 | pass |
| `interval_calibration` | `case_control_design_ii_j2_rr__gated` | positive | the risk ratio, on the log scale in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the case-control TMLE at the known prevalence given M, the matched set as the unit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9508 to 0.9679, SE ratio 1.0160 to 1.0828 | **fail** |
| `interval_calibration` | `case_control_design_ii_j2_rr__noise_control` | control | the risk ratio, on the log scale in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8280 to 0.8594, SE ratio 0.7128 to 0.7573 | pass |
| `interval_calibration` | `case_control_design_ii_j2_rr__shrunken_se_control` | control | the risk ratio, on the log scale in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8396 to 0.8700, SE ratio 0.7114 to 0.7579 | pass |
| `interval_calibration` | `iid_rows_design_i_j1_ate__reported` | diagnostic | the average treatment effect in design I: independent samples of cases and of one control per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | none. The row is reported | coverage 0.9520 to 0.9689, SE ratio 1.0236 to 1.0878 | reported |
| `interval_calibration` | `iid_rows_design_i_j1_ey0__inflated_se_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | the SE-ratio interval must fall above the calibration band | coverage 0.9610 to 0.9761, SE ratio 1.0944 to 1.1650 | pass |
| `interval_calibration` | `iid_rows_design_i_j1_ey1__inflated_se_control` | control | the mean outcome under treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | the SE-ratio interval must fall above the calibration band | coverage 0.9948 to 0.9993, SE ratio 1.5124 to 1.6091 | pass |
| `interval_calibration` | `iid_rows_design_i_j1_rr__reported` | diagnostic | the risk ratio, on the log scale in design I: independent samples of cases and of one control per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | none. The row is reported | coverage 0.9378 to 0.9571, SE ratio 0.9717 to 1.0342 | reported |
| `interval_calibration` | `iid_rows_design_i_j3_ate__reported` | diagnostic | the average treatment effect in design I: independent samples of cases and of three controls per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | none. The row is reported | coverage 0.9569 to 0.9729, SE ratio 1.0435 to 1.1112 | reported |
| `interval_calibration` | `iid_rows_design_i_j3_ey0__inflated_se_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | the SE-ratio interval must fall above the calibration band | coverage 0.9722 to 0.9848, SE ratio 1.1282 to 1.1992 | pass |
| `interval_calibration` | `iid_rows_design_i_j3_ey1__inflated_se_control` | control | the mean outcome under treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | the SE-ratio interval must fall above the calibration band | coverage 0.9979 to 1.0000, SE ratio 1.6701 to 1.7778 | pass |
| `interval_calibration` | `iid_rows_design_i_j3_rr__reported` | diagnostic | the risk ratio, on the log scale in design I: independent samples of cases and of three controls per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | none. The row is reported | coverage 0.9432 to 0.9617, SE ratio 0.9853 to 1.0469 | reported |
| `interval_calibration` | `own_weights_iid_design_ii_j2_ate__reported` | diagnostic | the average treatment effect in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary's fit at its own weights held as fixed probability weights, reading the rows of a matched set as independent | none. The row is reported | coverage 0.9554 to 0.9717, SE ratio 1.0312 to 1.0968 | reported |
| `interval_calibration` | `own_weights_iid_design_ii_j2_ey0__reported` | diagnostic | the mean outcome under no treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary's fit at its own weights held as fixed probability weights, reading the rows of a matched set as independent | none. The row is reported | coverage 0.9548 to 0.9712, SE ratio 1.0389 to 1.1036 | reported |
| `interval_calibration` | `own_weights_iid_design_ii_j2_ey1__reported` | diagnostic | the mean outcome under treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary's fit at its own weights held as fixed probability weights, reading the rows of a matched set as independent | none. The row is reported | coverage 0.9713 to 0.9841, SE ratio 1.1132 to 1.1807 | reported |
| `interval_calibration` | `own_weights_iid_design_ii_j2_rr__reported` | diagnostic | the risk ratio, on the log scale in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary's fit at its own weights held as fixed probability weights, reading the rows of a matched set as independent | none. The row is reported | coverage 0.9478 to 0.9654, SE ratio 0.9991 to 1.0640 | reported |
<!-- /generated -->

## Result

All 12 primary checks passed. Of 52 gated property cells, 49 passed. The eight diagnostics
have no verdict. The recorded run had no failed fits in either the primary or the property draws.

| sample and targets | cells | SE ratio | coverage |
| --- | --- | --- | --- |
| primary, both designs | 12 | 0.9860 to 1.0444 | 0.9375 to 0.9642 |
| positive calibration, design I | 8 | 0.9935 to 1.0161 | 0.9422 to 0.9525 |
| positive calibration, design II | 4 | 1.0192 to 1.0481 | 0.9522 to 0.9642 |

These ranges describe point estimates. Calibration requires the full 99% confidence intervals
to lie within the declared bands. All eight design-I cells and the design-II untreated mean
passed. In design II the SE-ratio upper endpoints exceeded 1.07 for the ATE (1.0805), treated
mean (1.0710) and log risk ratio (1.0828). These three failures account for the conservative
interval limitation under `X151-F5`.

### What the controls show

The 12 shrunken-SE controls gave SE ratios of 0.6954 to 0.7337 and the 12 noise controls
0.7032 to 0.7473. Even the largest upper endpoints (0.7579 and 0.7709 respectively) fell
below 0.93.

In design I, treating rows as independent without centring within outcome strata gave SE
ratios of 1.5593 and 1.7232 for `ey1` and 1.1280 and 1.1629 for `ey0` ($J = 1, 3$).
All four lower endpoints exceeded 1.07. For the same calculation the ATE ratios were 1.0551
and 1.0763 and the SE ratios for log RR were 1.0020 and 1.0159. In design II, keeping the
matched weights but ignoring within-set covariance gave SE ratios from 1.0304 on `rr` to
1.1460 on `ey1`. The four design-I contrast cells and all four design-II calculations with
independent rows are diagnostics only.

All 12 design-bias controls placed their bias intervals outside the declared margins.
Without weights in design I, bias on the risk scale ranged from 0.0805 for the ATE at
$J = 3$ to 0.4440 for the treated mean at $J = 1$. Log risk ratio bias was -0.4825 and
-0.2218 at $J = 1$ and $3$, respectively. Applying design-I weights to design II gave
absolute biases of 1.4479 to 1.5875 empirical error SDs across the four targets.

### What the study leaves unmeasured

- The odds ratio. Both designs measured the arm means, ATE and risk ratio only. An odds
  ratio remains `experimental`, even alongside those targets.
- An estimated prevalence (`prevalence_se > 0`). The support key records whether the prevalence
  was declared exactly, and both rows hold the exact value, so such a fit reads `experimental`.
- Other laws, sizes or learners. The [reporting record at 500 cases](case-control-known-prevalence-small.md)
  publishes the primary reading at the smaller size.
- A cross-fitted fit. The design admits it, but no cell measured it, so it reads
  `experimental`.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1200 | primary samples per design |
| `n` | 2000 | cases per sample |
| `independent_tests_total` | 12 | primary tests against the known truth |
| `independent_tests_passed` | 12 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 52 | gated repeated-sampling property cells |
| `property_cells_passed` | 49 | cells whose own and family verdicts pass |
| `property_cells_reported` | 8 | reported diagnostic cells |
| `subject_failures` | 0 | failed primary fits |
| `max_standardized_bias` | 0.0996 | largest absolute primary bias in error SDs |
| `min_coverage` | 0.9375 | lowest measured primary coverage |
| `min_coverage_ci_lower` | 0.9173 | lowest exact 99% primary coverage endpoint, against 0.90 |
| `min_se_ratio_ci_lower` | 0.9334 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.1040 | highest bootstrap primary SE-ratio endpoint |
| `performance[cleverly-case-control/design_i_j1/case_control: ey1]:coverage` | 0.9375 | lowest primary coverage |
| `performance[cleverly-case-control/design_ii_j2/case_control: rr]:coverage` | 0.9642 | highest primary coverage |
| `properties[interval_calibration/case_control_design_i_j1_ey0__gated]:coverage` | 0.9422 | lowest positive calibration coverage in design I |
| `properties[interval_calibration/case_control_design_i_j3_rr__gated]:coverage` | 0.9525 | highest positive calibration coverage in design I |
| `properties[interval_calibration/case_control_design_ii_j2_ey0__gated]:coverage` | 0.9522 | lowest positive calibration coverage in design II |
| `properties[interval_calibration/case_control_design_ii_j2_ey1__gated]:coverage` | 0.9642 | highest positive calibration coverage in design II |
| `performance[cleverly-case-control/design_i_j1/case_control: ey1]:se_ratio` | 0.9860 | lowest primary SE ratio |
| `performance[cleverly-case-control/design_ii_j2/case_control: ey0]:se_ratio` | 1.0444 | highest primary SE ratio |
| `properties[interval_calibration/case_control_design_i_j1_ey0__gated]:se_ratio` | 0.9935 | lowest positive calibration SE ratio in design I |
| `properties[interval_calibration/case_control_design_i_j3_ey0__gated]:se_ratio` | 1.0161 | highest positive calibration SE ratio in design I |
| `properties[interval_calibration/case_control_design_ii_j2_ey0__gated]:se_ratio` | 1.0192 | lowest positive calibration SE ratio in design II |
| `properties[interval_calibration/case_control_design_ii_j2_rr__gated]:se_ratio` | 1.0481 | highest positive calibration SE ratio in design II |
| `properties[interval_calibration/case_control_design_i_j1_ey0__shrunken_se_control]:se_ratio` | 0.6954 | lowest shrunken-se control SE ratio |
| `properties[interval_calibration/case_control_design_ii_j2_rr__shrunken_se_control]:se_ratio` | 0.7337 | highest shrunken-se control SE ratio |
| `properties[interval_calibration/case_control_design_i_j1_ey0__shrunken_se_control]:se_ratio_ci_upper` | 0.7171 | lowest shrunken-se control SE-ratio upper endpoint |
| `properties[interval_calibration/case_control_design_ii_j2_rr__shrunken_se_control]:se_ratio_ci_upper` | 0.7579 | highest shrunken-se control SE-ratio upper endpoint |
| `properties[interval_calibration/case_control_design_i_j3_ate__noise_control]:se_ratio` | 0.7032 | lowest noise control SE ratio |
| `properties[interval_calibration/case_control_design_ii_j2_ate__noise_control]:se_ratio` | 0.7473 | highest noise control SE ratio |
| `properties[interval_calibration/case_control_design_i_j3_ate__noise_control]:se_ratio_ci_upper` | 0.7250 | lowest noise control SE-ratio upper endpoint |
| `properties[interval_calibration/case_control_design_ii_j2_ate__noise_control]:se_ratio_ci_upper` | 0.7709 | highest noise control SE-ratio upper endpoint |
| `properties[design_bias/unweighted_design_i_j1_rr__control]:bias` | -0.4825 | unweighted log risk ratio bias |
| `properties[design_bias/unweighted_design_i_j3_rr__control]:bias` | -0.2218 | unweighted log risk ratio bias |
| `properties[interval_calibration/case_control_design_ii_j2_ate__gated]:se_ratio_ci_upper` | 1.0805 | matched upper endpoint above 1.07 |
| `properties[interval_calibration/case_control_design_ii_j2_ey1__gated]:se_ratio_ci_upper` | 1.0710 | matched upper endpoint above 1.07 |
| `properties[interval_calibration/case_control_design_ii_j2_rr__gated]:se_ratio_ci_upper` | 1.0828 | matched upper endpoint above 1.07 |
| `properties[interval_calibration/iid_rows_design_i_j1_ate__reported]:se_ratio` | 1.0551 | i.i.d.-row diagnostic |
| `properties[interval_calibration/iid_rows_design_i_j1_rr__reported]:se_ratio` | 1.0020 | i.i.d.-row diagnostic |
| `properties[interval_calibration/iid_rows_design_i_j3_ate__reported]:se_ratio` | 1.0763 | i.i.d.-row diagnostic |
| `properties[interval_calibration/iid_rows_design_i_j3_rr__reported]:se_ratio` | 1.0159 | i.i.d.-row diagnostic |
| `properties[interval_calibration/iid_rows_design_i_j1_ey1__inflated_se_control]:se_ratio` | 1.5593 | the i.i.d.-row `ey1` control, $J = 1$ |
| `properties[interval_calibration/iid_rows_design_i_j3_ey1__inflated_se_control]:se_ratio` | 1.7232 | the i.i.d.-row `ey1` control, $J = 3$ |
| `properties[interval_calibration/iid_rows_design_i_j1_ey0__inflated_se_control]:se_ratio` | 1.1280 | the i.i.d.-row `ey0` control, $J = 1$ |
| `properties[interval_calibration/iid_rows_design_i_j1_ey0__inflated_se_control]:se_ratio_ci_lower` | 1.0944 | its lower endpoint, against 1.07 |
| `properties[interval_calibration/iid_rows_design_i_j3_ey0__inflated_se_control]:se_ratio` | 1.1629 | the i.i.d.-row `ey0` control, $J = 3$ |
| `properties[interval_calibration/own_weights_iid_design_ii_j2_rr__reported]:se_ratio` | 1.0304 | design II read as independent rows, `rr` |
| `properties[interval_calibration/own_weights_iid_design_ii_j2_ey1__reported]:se_ratio` | 1.1460 | design II read as independent rows, `ey1` |
| `properties[design_bias/unweighted_design_i_j3_ate__control]:bias` | 0.0805 | the smallest unweighted risk-scale bias |
| `properties[design_bias/unweighted_design_i_j1_ey1__control]:bias` | 0.4440 | the largest unweighted risk-scale bias |
| `properties[design_bias/design_i_weights_design_ii_j2_ey0__control]:standardized_bias` | -1.4479 | design II weighted as design I, `ey0`, in SDs |
| `properties[design_bias/design_i_weights_design_ii_j2_ate__control]:standardized_bias` | 1.5875 | design II weighted as design I, `ate`, in SDs |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in error SDs |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:shrunken_se_factor` | 0.7000 | factor the shrunken-SE control applies to each SE |
| `margin:subject_failure_bound` | 0.0100 | the failed-fit bound of the committed run |
| `margin:subject_failures_allowed` | 12 | failed primary fits that bound allows per setting |
| `margin:type_i_ceiling` | 0.1000 | largest size a one-sided type-I bound may establish |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical SDs |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power control must clear |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `bound:case_control_design_i_j1_ey1_standard_error` | 0.0030 | the set curve's SD over $\sqrt{n_1}$, the noise control's scale: design I, $J = 1$, `ey1` |
| `bound:case_control_design_i_j1_ey0_standard_error` | 0.0031 | the same, `ey0` |
| `bound:case_control_design_i_j1_ate_standard_error` | 0.0058 | the same, `ate` |
| `bound:case_control_design_i_j1_rr_standard_error` | 0.0785 | the same, `rr` on the log scale |
| `bound:case_control_design_i_j3_ey1_standard_error` | 0.0021 | design I, $J = 3$, `ey1` |
| `bound:case_control_design_i_j3_ey0_standard_error` | 0.0024 | the same, `ey0` |
| `bound:case_control_design_i_j3_ate_standard_error` | 0.0043 | the same, `ate` |
| `bound:case_control_design_i_j3_rr_standard_error` | 0.0599 | the same, `rr` on the log scale |
| `bound:case_control_design_ii_j2_ey1_standard_error` | 0.0042 | design II, $J = 2$, `ey1` |
| `bound:case_control_design_ii_j2_ey0_standard_error` | 0.0027 | the same, `ey0` |
| `bound:case_control_design_ii_j2_ate_standard_error` | 0.0047 | the same, `ate` |
| `bound:case_control_design_ii_j2_rr_standard_error` | 0.0575 | the same, `rr` on the log scale |

## Limitations

| limitation | what it means for use |
| --- | --- |
| There is no cross-implementation evidence | No package fits this estimator with this variance. The rows rest on accuracy against the known truth and on the property cells |
| The prevalence is declared exactly | Every fit declared $q_0$ or $q_0(1 \mid m)$ with `prevalence_se = 0`. An estimated prevalence adds a term to the curve that no cell measured. The rows key the exact value, so a design-I fit with `prevalence_se > 0` reads `experimental` |
| One population and one size | The study fits one logistic population at 2,000 cases. A fit on another population can match the same row. Eligibility also depends on the target and, for matched sets, the cluster checks |
| 2,000 matched sets | The design-II row covers a matched fit only with 2,000 matched sets or more, the count its cells drew, and sets no more unequal than they drew; a smaller matched study reads `experimental` (X182-F13, F14) |
| Correct models | The logistic models were correct for the study population. A support label does not certify your models. You [choose and validate the outcome and treatment learners](../../user-guide/methods-learners.md#choosing-and-checking-learners) on your data |
| In-sample fits only | A cross-fitted case-control fit is admitted and reads `experimental`, since the rows key in-sample fitting. Clustered rows and the other compositions of [X7](../../roadmap.md#x7-two-phase-and-outcome-dependent-sampling) refuse |

## Reproduction

The [manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/case_control_known_prevalence/manifest.json)
records the seeds, the margins, the estimator configuration, the source hashes and the result
hashes. The [run log](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/case_control_known_prevalence/run.log)
records the commit, the clean tree and the runtime. The command
`python -m tests.canonical.case_control_known_prevalence.regenerate` reruns the study. The
[replications](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/case_control_known_prevalence/replicates.parquet),
[primary tests](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/case_control_known_prevalence/performance-tests.csv)
and [property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/case_control_known_prevalence/properties.csv)
carry every published row.

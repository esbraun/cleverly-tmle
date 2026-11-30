# The case-control TMLE with a known prevalence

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
| policy | `gated` |

The calibration count was sized at target from a 2,000-draw pilot per design
(`tests/studies/case_control_known_prevalence_pilot.py`), which confirmed no departure, and stayed
at the shared spread constant's 3,600 below the ceiling of 6,000.
`tests/unit/test_case_control_known_prevalence_design.py` recomputes every exact-law constant and
checks it by Monte Carlo.

The reading was declared before any run, in the docstring of
[`tests/studies/case_control_known_prevalence.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/case_control_known_prevalence.py).
If every primary, `interval_calibration` and `design_bias` verdict passes, the registering change
adds the support rows. A red cell with no code defect would have kept the rows out and published
the record under `reporting` with the owner `X7-case-control-finite-sample`.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of one control per case, 2,000 cases | `case_control: ate` | average treatment effect; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000289 to 0.000577 | 0.9500 | 0.9982 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of one control per case, 2,000 cases | `case_control: ey0` | mean outcome under no treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000063 to 0.000390 | 0.9508 | 1.0126 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of one control per case, 2,000 cases | `case_control: ey1` | mean outcome under treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | 0.000077 to 0.000537 | 0.9367 | 0.9844 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of one control per case, 2,000 cases | `case_control: rr` | risk ratio, on the log scale; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.0052 to 0.0064 | 0.9525 | 1.0050 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of three controls per case, 2,000 cases | `case_control: ate` | average treatment effect; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000422 to 0.000223 | 0.9508 | 0.9882 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of three controls per case, 2,000 cases | `case_control: ey0` | mean outcome under no treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000090 to 0.000275 | 0.9458 | 0.9945 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of three controls per case, 2,000 cases | `case_control: ey1` | mean outcome under treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000164 to 0.000151 | 0.9517 | 0.9910 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of three controls per case, 2,000 cases | `case_control: rr` | risk ratio, on the log scale; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.0054 to 0.0037 | 0.9450 | 0.9900 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design II: two controls matched to each case on M, a band of W1, 2,000 cases | `case_control: ate` | average treatment effect; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000094 to 0.000623 | 0.9417 | 0.9802 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design II: two controls matched to each case on M, a band of W1, 2,000 cases | `case_control: ey0` | mean outcome under no treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000045 to 0.000352 | 0.9600 | 1.0301 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design II: two controls matched to each case on M, a band of W1, 2,000 cases | `case_control: ey1` | mean outcome under treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | 0.000102 to 0.000734 | 0.9500 | 0.9870 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design II: two controls matched to each case on M, a band of W1, 2,000 cases | `case_control: rr` | risk ratio, on the log scale; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.0033 to 0.0053 | 0.9575 | 0.9995 | pass |
<!-- /generated -->

## Theory properties

| family | what it asks | how it fails |
| --- | --- | --- |
| `interval_calibration` | does the SE ratio of the primary fit lie inside 0.93 to 1.07, and its coverage inside 0.92 to 0.98, for each target of each design | a shrunken-SE control multiplies each SE by 0.70, and a noise control adds independent noise at the set curve's SD over $\sqrt{n_1}$. Each must put its SE-ratio interval below 0.93. On design I the i.i.d.-row arm's `ey1` and `ey0`, whose exact SE ratios are 1.56 to 1.73 and 1.14, must put theirs above 1.07 |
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
| `interval_calibration` | `case_control_design_i_j1_ate__gated` | positive | the average treatment effect in design I: independent samples of cases and of one control per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9366 to 0.9561, SE ratio 0.9693 to 1.0310 | pass |
| `interval_calibration` | `case_control_design_i_j1_ate__noise_control` | control | the average treatment effect in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8251 to 0.8567, SE ratio 0.6978 to 0.7412 | pass |
| `interval_calibration` | `case_control_design_i_j1_ate__shrunken_se_control` | control | the average treatment effect in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8147 to 0.8472, SE ratio 0.6783 to 0.7215 | pass |
| `interval_calibration` | `case_control_design_i_j1_ey0__gated` | positive | the mean outcome under no treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9312 to 0.9515, SE ratio 0.9627 to 1.0226 | pass |
| `interval_calibration` | `case_control_design_i_j1_ey0__noise_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8162 to 0.8485, SE ratio 0.6864 to 0.7310 | pass |
| `interval_calibration` | `case_control_design_i_j1_ey0__shrunken_se_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8081 to 0.8410, SE ratio 0.6745 to 0.7162 | pass |
| `interval_calibration` | `case_control_design_i_j1_ey1__gated` | positive | the mean outcome under treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9387 to 0.9579, SE ratio 0.9692 to 1.0321 | pass |
| `interval_calibration` | `case_control_design_i_j1_ey1__noise_control` | control | the mean outcome under treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8225 to 0.8544, SE ratio 0.6876 to 0.7329 | pass |
| `interval_calibration` | `case_control_design_i_j1_ey1__shrunken_se_control` | control | the mean outcome under treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8075 to 0.8405, SE ratio 0.6790 to 0.7220 | pass |
| `interval_calibration` | `case_control_design_i_j1_rr__gated` | positive | the risk ratio, on the log scale in design I: independent samples of cases and of one control per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9363 to 0.9559, SE ratio 0.9687 to 1.0290 | pass |
| `interval_calibration` | `case_control_design_i_j1_rr__noise_control` | control | the risk ratio, on the log scale in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8179 to 0.8501, SE ratio 0.6876 to 0.7298 | pass |
| `interval_calibration` | `case_control_design_i_j1_rr__shrunken_se_control` | control | the risk ratio, on the log scale in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8093 to 0.8421, SE ratio 0.6786 to 0.7214 | pass |
| `interval_calibration` | `case_control_design_i_j3_ate__gated` | positive | the average treatment effect in design I: independent samples of cases and of three controls per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9396 to 0.9586, SE ratio 0.9777 to 1.0401 | pass |
| `interval_calibration` | `case_control_design_i_j3_ate__noise_control` | control | the average treatment effect in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8121 to 0.8448, SE ratio 0.6821 to 0.7246 | pass |
| `interval_calibration` | `case_control_design_i_j3_ate__shrunken_se_control` | control | the average treatment effect in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8162 to 0.8485, SE ratio 0.6843 to 0.7284 | pass |
| `interval_calibration` | `case_control_design_i_j3_ey0__gated` | positive | the mean outcome under no treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9423 to 0.9609, SE ratio 0.9850 to 1.0476 | pass |
| `interval_calibration` | `case_control_design_i_j3_ey0__noise_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8173 to 0.8496, SE ratio 0.6913 to 0.7341 | pass |
| `interval_calibration` | `case_control_design_i_j3_ey0__shrunken_se_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8193 to 0.8514, SE ratio 0.6902 to 0.7332 | pass |
| `interval_calibration` | `case_control_design_i_j3_ey1__gated` | positive | the mean outcome under treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9387 to 0.9579, SE ratio 0.9672 to 1.0274 | pass |
| `interval_calibration` | `case_control_design_i_j3_ey1__noise_control` | control | the mean outcome under treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8214 to 0.8533, SE ratio 0.6876 to 0.7300 | pass |
| `interval_calibration` | `case_control_design_i_j3_ey1__shrunken_se_control` | control | the mean outcome under treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8116 to 0.8442, SE ratio 0.6776 to 0.7202 | pass |
| `interval_calibration` | `case_control_design_i_j3_rr__gated` | positive | the risk ratio, on the log scale in design I: independent samples of cases and of three controls per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9420 to 0.9607, SE ratio 0.9828 to 1.0442 | pass |
| `interval_calibration` | `case_control_design_i_j3_rr__noise_control` | control | the risk ratio, on the log scale in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8237 to 0.8554, SE ratio 0.6956 to 0.7396 | pass |
| `interval_calibration` | `case_control_design_i_j3_rr__shrunken_se_control` | control | the risk ratio, on the log scale in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8188 to 0.8509, SE ratio 0.6876 to 0.7311 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ate__gated` | positive | the average treatment effect in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the case-control TMLE at the known prevalence given M, the matched set as the unit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9423 to 0.9609, SE ratio 0.9808 to 1.0434 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ate__noise_control` | control | the average treatment effect in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8254 to 0.8570, SE ratio 0.6999 to 0.7444 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ate__shrunken_se_control` | control | the average treatment effect in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8202 to 0.8522, SE ratio 0.6868 to 0.7307 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ey0__gated` | positive | the mean outcome under no treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the case-control TMLE at the known prevalence given M, the matched set as the unit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9405 to 0.9594, SE ratio 0.9758 to 1.0372 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ey0__noise_control` | control | the mean outcome under no treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8208 to 0.8528, SE ratio 0.6940 to 0.7373 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ey0__shrunken_se_control` | control | the mean outcome under no treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8150 to 0.8474, SE ratio 0.6833 to 0.7260 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ey1__gated` | positive | the mean outcome under treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the case-control TMLE at the known prevalence given M, the matched set as the unit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9414 to 0.9602, SE ratio 0.9730 to 1.0331 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ey1__noise_control` | control | the mean outcome under treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8242 to 0.8560, SE ratio 0.6870 to 0.7297 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ey1__shrunken_se_control` | control | the mean outcome under treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8121 to 0.8448, SE ratio 0.6819 to 0.7234 | pass |
| `interval_calibration` | `case_control_design_ii_j2_rr__gated` | positive | the risk ratio, on the log scale in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the case-control TMLE at the known prevalence given M, the matched set as the unit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9414 to 0.9602, SE ratio 0.9816 to 1.0462 | pass |
| `interval_calibration` | `case_control_design_ii_j2_rr__noise_control` | control | the risk ratio, on the log scale in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8159 to 0.8482, SE ratio 0.6886 to 0.7317 | pass |
| `interval_calibration` | `case_control_design_ii_j2_rr__shrunken_se_control` | control | the risk ratio, on the log scale in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8257 to 0.8573, SE ratio 0.6874 to 0.7322 | pass |
| `interval_calibration` | `iid_rows_design_i_j1_ate__reported` | diagnostic | the average treatment effect in design I: independent samples of cases and of one control per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | none. The row is reported | coverage 0.9517 to 0.9687, SE ratio 1.0219 to 1.0860 | reported |
| `interval_calibration` | `iid_rows_design_i_j1_ey0__inflated_se_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | the SE-ratio interval must fall above the calibration band | coverage 0.9610 to 0.9761, SE ratio 1.0930 to 1.1635 | pass |
| `interval_calibration` | `iid_rows_design_i_j1_ey1__inflated_se_control` | control | the mean outcome under treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | the SE-ratio interval must fall above the calibration band | coverage 0.9948 to 0.9993, SE ratio 1.5098 to 1.6064 | pass |
| `interval_calibration` | `iid_rows_design_i_j1_rr__reported` | diagnostic | the risk ratio, on the log scale in design I: independent samples of cases and of one control per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | none. The row is reported | coverage 0.9366 to 0.9561, SE ratio 0.9700 to 1.0324 | reported |
| `interval_calibration` | `iid_rows_design_i_j3_ate__reported` | diagnostic | the average treatment effect in design I: independent samples of cases and of three controls per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | none. The row is reported | coverage 0.9569 to 0.9729, SE ratio 1.0430 to 1.1106 | reported |
| `interval_calibration` | `iid_rows_design_i_j3_ey0__inflated_se_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | the SE-ratio interval must fall above the calibration band | coverage 0.9719 to 0.9846, SE ratio 1.1278 to 1.1987 | pass |
| `interval_calibration` | `iid_rows_design_i_j3_ey1__inflated_se_control` | control | the mean outcome under treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | the SE-ratio interval must fall above the calibration band | coverage 0.9979 to 1.0000, SE ratio 1.6692 to 1.7769 | pass |
| `interval_calibration` | `iid_rows_design_i_j3_rr__reported` | diagnostic | the risk ratio, on the log scale in design I: independent samples of cases and of three controls per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | none. The row is reported | coverage 0.9429 to 0.9614, SE ratio 0.9848 to 1.0463 | reported |
| `interval_calibration` | `own_weights_iid_design_ii_j2_ate__reported` | diagnostic | the average treatment effect in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary's fit at its own weights held as fixed probability weights, reading the rows of a matched set as independent | none. The row is reported | coverage 0.9490 to 0.9664, SE ratio 1.0182 to 1.0830 | reported |
| `interval_calibration` | `own_weights_iid_design_ii_j2_ey0__reported` | diagnostic | the mean outcome under no treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary's fit at its own weights held as fixed probability weights, reading the rows of a matched set as independent | none. The row is reported | coverage 0.9536 to 0.9702, SE ratio 1.0350 to 1.0995 | reported |
| `interval_calibration` | `own_weights_iid_design_ii_j2_ey1__reported` | diagnostic | the mean outcome under treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary's fit at its own weights held as fixed probability weights, reading the rows of a matched set as independent | none. The row is reported | coverage 0.9678 to 0.9815, SE ratio 1.0992 to 1.1657 | reported |
| `interval_calibration` | `own_weights_iid_design_ii_j2_rr__reported` | diagnostic | the risk ratio, on the log scale in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary's fit at its own weights held as fixed probability weights, reading the rows of a matched set as independent | none. The row is reported | coverage 0.9411 to 0.9599, SE ratio 0.9865 to 1.0505 | reported |
<!-- /generated -->

## Result

Every primary verdict (12 of 12), every `interval_calibration` verdict and every `design_bias`
verdict passed (52 gated property cells, beside 8 reported ones), and every control failed as
designed, so the reading added the support rows `T-case-control.design-i` and
`T-case-control.design-ii`. No fit failed, in the primary or the property draws. The twelve gated
calibration cells read SE ratios of 0.9922 to 1.0157 and coverage of 0.9419 to 0.9522.

| reading | value | source |
| --- | --- | --- |
| calibration SE ratio, design I | 0.9922 to 1.0157 | `properties.csv` |
| calibration SE ratio, design II | 1.0026 to 1.0126 | `properties.csv` |
| primary coverage, every design and target | 0.9367 to 0.9600 | `performance-tests.csv` |
| primary SE ratio, every design and target | 0.9802 to 1.0301 | `performance-tests.csv` |

### What the controls show

Each shrunken-SE control reads an SE ratio of 0.6946 to 0.7110, and each noise control 0.7028 to
0.7216, so all 24 intervals end below 0.93. On design I the i.i.d.-row variance is too large by
$q_0^2 m_1^2 / n_1 + (1 - q_0)^2 m_0^2 / n_0$, and its `ey1` cells read 1.5567 and 1.7223 and its
`ey0` cells 1.1266 and 1.1624, each interval above 1.07. Its `ate` and `rr` cells, predicted at
1.056 to 1.067 and 1.00, are reported. Design II at its own weights read as independent rows
drops the within-set covariances; its reported ratios run from 1.0173 on `rr` to 1.1316 on `ey1`,
and the gated design-II positive detects the same defect.

The unweighted arm of design I is biased on every target, from 0.0805 on the design-I $J = 3$ ATE
to 0.4440 on $J = 1$'s `ey1`. Design II weighted as design I is biased by 1.45 to 1.59 of its SDs,
a second-order bias because the misweighting is a function of $M$, which both models adjust for.

The readings do not show the items in this list.

- An estimated prevalence (`prevalence_se > 0`). The support key does not read it, so such a
  fit matches the rows, whose limit states that the study declared the prevalence exactly.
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
| `property_cells_passed` | 52 | cells whose own and family verdicts pass |
| `property_cells_reported` | 8 | reported diagnostic cells |
| `subject_failures` | 0 | failed primary fits |
| `max_standardized_bias` | 0.0996 | largest absolute primary bias in error SDs |
| `min_coverage` | 0.9367 | lowest measured primary coverage |
| `min_coverage_ci_lower` | 0.9163 | lowest exact 99% primary coverage endpoint, against 0.90 |
| `min_se_ratio_ci_lower` | 0.9318 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.0889 | highest bootstrap primary SE-ratio endpoint |
| `performance[cleverly-case-control/design_i_j1/case_control: ey1]:coverage` | 0.9367 | the lowest primary coverage |
| `performance[cleverly-case-control/design_ii_j2/case_control: ey0]:coverage` | 0.9600 | the highest primary coverage |
| `performance[cleverly-case-control/design_ii_j2/case_control: ate]:se_ratio` | 0.9802 | the lowest primary SE ratio |
| `performance[cleverly-case-control/design_ii_j2/case_control: ey0]:se_ratio` | 1.0301 | the highest primary SE ratio |
| `properties[interval_calibration/case_control_design_i_j1_ey0__gated]:se_ratio` | 0.9922 | the lowest calibration SE ratio |
| `properties[interval_calibration/case_control_design_i_j3_ey0__gated]:se_ratio` | 1.0157 | the highest calibration SE ratio |
| `properties[interval_calibration/case_control_design_ii_j2_ey1__gated]:se_ratio` | 1.0026 | the lowest calibration SE ratio of design II |
| `properties[interval_calibration/case_control_design_ii_j2_rr__gated]:se_ratio` | 1.0126 | the highest calibration SE ratio of design II |
| `properties[interval_calibration/case_control_design_i_j1_ey0__gated]:coverage` | 0.9419 | the lowest calibration coverage |
| `properties[interval_calibration/case_control_design_i_j3_ey0__gated]:coverage` | 0.9522 | the highest calibration coverage |
| `properties[interval_calibration/case_control_design_i_j1_ey0__shrunken_se_control]:se_ratio` | 0.6946 | the lowest shrunken-SE control SE ratio |
| `properties[interval_calibration/case_control_design_i_j3_ey0__shrunken_se_control]:se_ratio` | 0.7110 | the highest shrunken-SE control SE ratio |
| `properties[interval_calibration/case_control_design_i_j3_ate__noise_control]:se_ratio` | 0.7028 | the lowest noise control SE ratio |
| `properties[interval_calibration/case_control_design_ii_j2_ate__noise_control]:se_ratio` | 0.7216 | the highest noise control SE ratio |
| `properties[interval_calibration/iid_rows_design_i_j1_ey1__inflated_se_control]:se_ratio` | 1.5567 | the i.i.d.-row `ey1` control, $J = 1$ |
| `properties[interval_calibration/iid_rows_design_i_j3_ey1__inflated_se_control]:se_ratio` | 1.7223 | the i.i.d.-row `ey1` control, $J = 3$ |
| `properties[interval_calibration/iid_rows_design_i_j1_ey0__inflated_se_control]:se_ratio` | 1.1266 | the i.i.d.-row `ey0` control, $J = 1$ |
| `properties[interval_calibration/iid_rows_design_i_j1_ey0__inflated_se_control]:se_ratio_ci_lower` | 1.0930 | its lower endpoint, against 1.07 |
| `properties[interval_calibration/iid_rows_design_i_j3_ey0__inflated_se_control]:se_ratio` | 1.1624 | the i.i.d.-row `ey0` control, $J = 3$ |
| `properties[interval_calibration/own_weights_iid_design_ii_j2_rr__reported]:se_ratio` | 1.0173 | design II read as independent rows, `rr` |
| `properties[interval_calibration/own_weights_iid_design_ii_j2_ey1__reported]:se_ratio` | 1.1316 | design II read as independent rows, `ey1` |
| `properties[design_bias/unweighted_design_i_j3_ate__control]:bias` | 0.0805 | the smallest unweighted bias |
| `properties[design_bias/unweighted_design_i_j1_ey1__control]:bias` | 0.4440 | the largest unweighted bias |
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
| The prevalence is declared exactly | Every fit declared $q_0$ or $q_0(1 \mid m)$ with `prevalence_se = 0`. An estimated prevalence adds a term to the curve that no cell measured, and the support key does not read it, so a design-I fit with `prevalence_se > 0` matches `T-case-control.design-i` on this evidence |
| One population and one size | The study fits one logistic population at 2,000 cases. The support key holds neither, so another case-control fit with the same keys reads `supported` on this evidence |
| Correct models | The outcome and treatment models were correct for the law. The rows name no learner, and a fit with other models matches them on this evidence alone |
| In-sample fits only | A cross-fitted case-control fit is admitted and reads `experimental`, since the rows key in-sample fitting. Clustered rows and the other compositions of [X7](../../roadmap.md#x7-two-phase-and-outcome-dependent-sampling) refuse |

## Reproduction

The [manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/case_control_known_prevalence/manifest.json)
records the seeds, the margins, the estimator configuration, the source hashes and the result
hashes. The [run log](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/case_control_known_prevalence/run.log)
records the commit, the clean tree and the runtime. The command
`python -m tests.canonical.case_control_known_prevalence.regenerate` reruns the study. The
[replications](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/case_control_known_prevalence/replicates.parquet)
and the [property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/case_control_known_prevalence/properties.csv)
carry every published row.

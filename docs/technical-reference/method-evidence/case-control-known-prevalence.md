# The case-control TMLE with a known prevalence

**Recorded before** X313, the new arm interval of a clustered estimate. A paired probe of 200 draws
moves the mean standard error of a clustered cell by factors of 0.992 to 1, and the forecast turns no
interval verdict red, so the result stands. The
[recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run. It also predates the [static risk ratio adjustment](../inference.md#risk-ratios-of-static-arms)
(X395). In design I with one control per case, three draws had higher upper limits under both readings. Coverage and rejection stayed the same.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). A paired screen of the first five draws of each
cell at both versions moves each estimate by less than 0.0001 standard errors and a cell's average
standard error by less than 0.01 percent, and changes the coverage of no interval, so the result
stands.

This study checks `TMLE` intervals under two case-control designs with known prevalence.
Both fits normalise the weights to mean one (van der Laan 2008, Definition 1;
[two-phase and case-control samples](../point-treatment-tmle.md#two-phase-and-case-control-samples)).

- **Design I** draws $n_1$ cases and $n_0$ controls independently. Before normalisation,
  each case receives weight $q_0/n_1$ and each control $(1-q_0)/n_0$, where $q_0=P(Y=1)$.
  The variance calculation centres the influence curve within each outcome stratum.
- **Design II** matches each case to $J$ controls on a discrete variable $M$. Write
  $q(m)=P(Y=1 \mid M=m)$. Before normalisation, each case receives weight 1 and each
  control in its set receives $(1-q(m))/(J q(m))$. The common prevalence factor $q_0$
  cancels in the normalisation. The matched set is the unit for the cluster variance.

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
| policy | `reporting`: three design-I `interval_calibration` cells read too wide, an accepted limit (X315) |

The calibration count was sized at target from a 2,000-draw pilot per design
(`tests/studies/case_control_known_prevalence_pilot.py`), which confirmed no departure, and stayed
at the shared spread constant's 3,600 below the ceiling of 6,000.
`tests/unit/test_case_control_known_prevalence_design.py` recomputes every exact-law constant and
checks it by Monte Carlo.

The reading was declared before any run, in the docstring of
[`tests/studies/case_control_known_prevalence.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/case_control_known_prevalence.py).
The initial registration used that rule. The current reporting record retains both support
rows with this accepted limit on design-I calibration.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of one control per case, 2,000 cases | `case_control: ate` | average treatment effect; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000289 to 0.000577 | 0.9575 | 1.0235 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of one control per case, 2,000 cases | `case_control: ey0` | mean outcome under no treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000063 to 0.000390 | 0.9675 | 1.0875 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of one control per case, 2,000 cases | `case_control: ey1` | mean outcome under treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | 0.000077 to 0.000537 | 0.9367 | 0.9803 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of one control per case, 2,000 cases | `case_control: rr` | risk ratio, on the log scale; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.0052 to 0.0064 | 0.9633 | 1.0513 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of three controls per case, 2,000 cases | `case_control: ate` | average treatment effect; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000422 to 0.000223 | 0.9525 | 1.0022 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of three controls per case, 2,000 cases | `case_control: ey0` | mean outcome under no treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000090 to 0.000275 | 0.9600 | 1.0300 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of three controls per case, 2,000 cases | `case_control: ey1` | mean outcome under treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000164 to 0.000151 | 0.9517 | 0.9905 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design I: independent samples of cases and of three controls per case, 2,000 cases | `case_control: rr` | risk ratio, on the log scale; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.0054 to 0.0037 | 0.9517 | 1.0135 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design II: two controls matched to each case on M, a band of W1, 2,000 cases | `case_control: ate` | average treatment effect; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000094 to 0.000623 | 0.9575 | 0.9902 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design II: two controls matched to each case on M, a band of W1, 2,000 cases | `case_control: ey0` | mean outcome under no treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.000045 to 0.000352 | 0.9658 | 1.0461 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design II: two controls matched to each case on M, a band of W1, 2,000 cases | `case_control: ey1` | mean outcome under treatment; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | 0.000102 to 0.000734 | 0.9567 | 0.9972 | pass |
| a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a three-level band of W1; design II: two controls matched to each case on M, a band of W1, 2,000 cases | `case_control: rr` | risk ratio, on the log scale; the case-control TMLE at the known prevalence | `cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and treatment models on W1, W2 and the band's indicators | -0.0033 to 0.0053 | 0.9675 | 1.0133 | pass |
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
| `interval_calibration` | `case_control_design_i_j1_ate__gated` | positive | the average treatment effect in design I: independent samples of cases and of one control per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9438 to 0.9622, SE ratio 0.9939 to 1.0569 | pass |
| `interval_calibration` | `case_control_design_i_j1_ate__noise_control` | control | the average treatment effect in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8352 to 0.8661, SE ratio 0.7156 to 0.7600 | pass |
| `interval_calibration` | `case_control_design_i_j1_ate__shrunken_se_control` | control | the average treatment effect in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8231 to 0.8549, SE ratio 0.6954 to 0.7398 | pass |
| `interval_calibration` | `case_control_design_i_j1_ey0__gated` | positive | the mean outcome under no treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9490 to 0.9664, SE ratio 1.0330 to 1.0975 | **fail** |
| `interval_calibration` | `case_control_design_i_j1_ey0__noise_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8445 to 0.8745, SE ratio 0.7368 to 0.7842 | pass |
| `interval_calibration` | `case_control_design_i_j1_ey0__shrunken_se_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8335 to 0.8645, SE ratio 0.7237 to 0.7684 | pass |
| `interval_calibration` | `case_control_design_i_j1_ey1__gated` | positive | the mean outcome under treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9384 to 0.9576, SE ratio 0.9653 to 1.0279 | pass |
| `interval_calibration` | `case_control_design_i_j1_ey1__noise_control` | control | the mean outcome under treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8202 to 0.8522, SE ratio 0.6848 to 0.7299 | pass |
| `interval_calibration` | `case_control_design_i_j1_ey1__shrunken_se_control` | control | the mean outcome under treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8055 to 0.8386, SE ratio 0.6762 to 0.7190 | pass |
| `interval_calibration` | `case_control_design_i_j1_rr__gated` | positive | the risk ratio, on the log scale in design I: independent samples of cases and of one control per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9475 to 0.9652, SE ratio 1.0125 to 1.0760 | **fail** |
| `interval_calibration` | `case_control_design_i_j1_rr__noise_control` | control | the risk ratio, on the log scale in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8309 to 0.8621, SE ratio 0.7188 to 0.7628 | pass |
| `interval_calibration` | `case_control_design_i_j1_rr__shrunken_se_control` | control | the risk ratio, on the log scale in design I: independent samples of cases and of one control per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8242 to 0.8560, SE ratio 0.7095 to 0.7543 | pass |
| `interval_calibration` | `case_control_design_i_j3_ate__gated` | positive | the average treatment effect in design I: independent samples of cases and of three controls per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9441 to 0.9624, SE ratio 0.9909 to 1.0542 | pass |
| `interval_calibration` | `case_control_design_i_j3_ate__noise_control` | control | the average treatment effect in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8170 to 0.8493, SE ratio 0.6914 to 0.7345 | pass |
| `interval_calibration` | `case_control_design_i_j3_ate__shrunken_se_control` | control | the average treatment effect in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8225 to 0.8544, SE ratio 0.6936 to 0.7383 | pass |
| `interval_calibration` | `case_control_design_i_j3_ey0__gated` | positive | the mean outcome under no treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9523 to 0.9692, SE ratio 1.0192 to 1.0837 | **fail** |
| `interval_calibration` | `case_control_design_i_j3_ey0__noise_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8332 to 0.8642, SE ratio 0.7152 to 0.7594 | pass |
| `interval_calibration` | `case_control_design_i_j3_ey0__shrunken_se_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8367 to 0.8674, SE ratio 0.7141 to 0.7586 | pass |
| `interval_calibration` | `case_control_design_i_j3_ey1__gated` | positive | the mean outcome under treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9390 to 0.9581, SE ratio 0.9666 to 1.0269 | pass |
| `interval_calibration` | `case_control_design_i_j3_ey1__noise_control` | control | the mean outcome under treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8217 to 0.8536, SE ratio 0.6872 to 0.7296 | pass |
| `interval_calibration` | `case_control_design_i_j3_ey1__shrunken_se_control` | control | the mean outcome under treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8116 to 0.8442, SE ratio 0.6772 to 0.7198 | pass |
| `interval_calibration` | `case_control_design_i_j3_rr__gated` | positive | the risk ratio, on the log scale in design I: independent samples of cases and of three controls per case, 2,000 cases: the case-control TMLE at the known prevalence 0.10, the stratified variance | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9502 to 0.9674, SE ratio 1.0053 to 1.0683 | pass |
| `interval_calibration` | `case_control_design_i_j3_rr__noise_control` | control | the risk ratio, on the log scale in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8318 to 0.8629, SE ratio 0.7116 to 0.7565 | pass |
| `interval_calibration` | `case_control_design_i_j3_rr__shrunken_se_control` | control | the risk ratio, on the log scale in design I: independent samples of cases and of three controls per case, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8271 to 0.8586, SE ratio 0.7035 to 0.7477 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ate__gated` | positive | the average treatment effect in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the case-control TMLE at the known prevalence given M, the matched set as the unit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9502 to 0.9674, SE ratio 0.9908 to 1.0538 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ate__noise_control` | control | the average treatment effect in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8306 to 0.8618, SE ratio 0.7068 to 0.7520 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ate__shrunken_se_control` | control | the average treatment effect in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8254 to 0.8570, SE ratio 0.6937 to 0.7379 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ey0__gated` | positive | the mean outcome under no treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the case-control TMLE at the known prevalence given M, the matched set as the unit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9432 to 0.9617, SE ratio 0.9905 to 1.0531 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ey0__noise_control` | control | the mean outcome under no treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8277 to 0.8591, SE ratio 0.7046 to 0.7484 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ey0__shrunken_se_control` | control | the mean outcome under no treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8217 to 0.8536, SE ratio 0.6939 to 0.7372 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ey1__gated` | positive | the mean outcome under treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the case-control TMLE at the known prevalence given M, the matched set as the unit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9505 to 0.9677, SE ratio 0.9832 to 1.0439 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ey1__noise_control` | control | the mean outcome under treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8266 to 0.8581, SE ratio 0.6942 to 0.7373 | pass |
| `interval_calibration` | `case_control_design_ii_j2_ey1__shrunken_se_control` | control | the mean outcome under treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8168 to 0.8490, SE ratio 0.6890 to 0.7310 | pass |
| `interval_calibration` | `case_control_design_ii_j2_rr__gated` | positive | the risk ratio, on the log scale in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the case-control TMLE at the known prevalence given M, the matched set as the unit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9493 to 0.9667, SE ratio 0.9949 to 1.0606 | pass |
| `interval_calibration` | `case_control_design_ii_j2_rr__noise_control` | control | the risk ratio, on the log scale in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, one SD of the set curve of independent noise added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8205 to 0.8525, SE ratio 0.6981 to 0.7415 | pass |
| `interval_calibration` | `case_control_design_ii_j2_rr__shrunken_se_control` | control | the risk ratio, on the log scale in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary fit, each SE multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8303 to 0.8615, SE ratio 0.6967 to 0.7422 | pass |
| `interval_calibration` | `iid_rows_design_i_j1_ate__reported` | diagnostic | the average treatment effect in design I: independent samples of cases and of one control per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | none. The row is reported | coverage 0.9551 to 0.9714, SE ratio 1.0419 to 1.1070 | reported |
| `interval_calibration` | `iid_rows_design_i_j1_ey0__inflated_se_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | the SE-ratio interval must fall above the calibration band | coverage 0.9725 to 0.9850, SE ratio 1.1612 to 1.2362 | pass |
| `interval_calibration` | `iid_rows_design_i_j1_ey1__inflated_se_control` | control | the mean outcome under treatment in design I: independent samples of cases and of one control per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | the SE-ratio interval must fall above the calibration band | coverage 0.9945 to 0.9991, SE ratio 1.5021 to 1.5980 | pass |
| `interval_calibration` | `iid_rows_design_i_j1_rr__reported` | diagnostic | the risk ratio, on the log scale in design I: independent samples of cases and of one control per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | none. The row is reported | coverage 0.9475 to 0.9652, SE ratio 1.0149 to 1.0801 | reported |
| `interval_calibration` | `iid_rows_design_i_j3_ate__reported` | diagnostic | the average treatment effect in design I: independent samples of cases and of three controls per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | none. The row is reported | coverage 0.9607 to 0.9759, SE ratio 1.0532 to 1.1218 | reported |
| `interval_calibration` | `iid_rows_design_i_j3_ey0__inflated_se_control` | control | the mean outcome under no treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | the SE-ratio interval must fall above the calibration band | coverage 0.9783 to 0.9893, SE ratio 1.1608 to 1.2340 | pass |
| `interval_calibration` | `iid_rows_design_i_j3_ey1__inflated_se_control` | control | the mean outcome under treatment in design I: independent samples of cases and of three controls per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | the SE-ratio interval must fall above the calibration band | coverage 0.9979 to 1.0000, SE ratio 1.6650 to 1.7724 | pass |
| `interval_calibration` | `iid_rows_design_i_j3_rr__reported` | diagnostic | the risk ratio, on the log scale in design I: independent samples of cases and of three controls per case, 2,000 cases: the same fit at the same weights held as fixed probability weights, with the i.i.d.-row variance | none. The row is reported | coverage 0.9505 to 0.9677, SE ratio 1.0077 to 1.0708 | reported |
| `interval_calibration` | `own_weights_iid_design_ii_j2_ate__reported` | diagnostic | the average treatment effect in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary's fit at its own weights held as fixed probability weights, reading the rows of a matched set as independent | none. The row is reported | coverage 0.9557 to 0.9719, SE ratio 1.0262 to 1.0914 | reported |
| `interval_calibration` | `own_weights_iid_design_ii_j2_ey0__reported` | diagnostic | the mean outcome under no treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary's fit at its own weights held as fixed probability weights, reading the rows of a matched set as independent | none. The row is reported | coverage 0.9560 to 0.9722, SE ratio 1.0502 to 1.1155 | reported |
| `interval_calibration` | `own_weights_iid_design_ii_j2_ey1__reported` | diagnostic | the mean outcome under treatment in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary's fit at its own weights held as fixed probability weights, reading the rows of a matched set as independent | none. The row is reported | coverage 0.9716 to 0.9843, SE ratio 1.1057 to 1.1726 | reported |
| `interval_calibration` | `own_weights_iid_design_ii_j2_rr__reported` | diagnostic | the risk ratio, on the log scale in design II: two controls matched to each case on M, a band of W1, 2,000 cases: the primary's fit at its own weights held as fixed probability weights, reading the rows of a matched set as independent | none. The row is reported | coverage 0.9502 to 0.9674, SE ratio 0.9997 to 1.0650 | reported |
<!-- /generated -->

## Result

<!-- generated: result -->
12 of 12 primary checks passed. 49 of 52 scored property checks passed both individually and within their family. 9 of 12 positive checks passed. 40 of 40 control checks passed. The other 8 rows are diagnostics without a verdict.

Primary coverage ranges from 0.9367 to 0.9675 and the SE ratio from 0.9803 to 1.0875.
The largest absolute standardized bias is 0.0996 SD.

Calibration requires both full 99% intervals to lie inside their bands.
The ranges compare point estimates across all positive checks, including those that passed.

| Design | checks | SE ratio | coverage | passed |
| --- | --- | --- | --- | --- |
| Independent sampling | 8 | 0.9961 to 1.0647 | 0.9486 to 0.9614 | 5 |
| Matched sampling | 4 | 1.0130 to 1.0264 | 0.9531 to 0.9597 | 4 |

In design I with J = 1, the untreated mean fails calibration. Its SE ratio is 1.0647, with an upper bound of 1.0975 (0.0275 above 1.0700).
In design I with J = 1, the log risk ratio fails calibration. Its SE ratio is 1.0436, with an upper bound of 1.0760 (0.0060 above 1.0700).
In design I with J = 3, the untreated mean fails calibration. Its SE ratio is 1.0507, with an upper bound of 1.0837 (0.0137 above 1.0700).

The controls check whether the study detects artificially small standard errors or extra noise.
For these controls, an upper bound below the calibration band shows that the reported error is too small.

| Control | checks | SE ratio | largest upper bound |
| --- | --- | --- | --- |
| Shrunken standard error | 12 | 0.6973 to 0.7453 | 0.7684 |
| Added noise | 12 | 0.7064 to 0.7599 | 0.7842 |
<!-- /generated -->

The 0.2.12 rerun supersedes commit `ee6d8a45256`, where three matched checks failed.
X315 records the accepted limit for the independent design.

For each of 40
[fresh draws](https://github.com/esbraun/cleverly-tmle/blob/main/tests/diagnostics/x315_calibrated_variance/reading.csv)
per design-I setting, the diagnostic divided the SE with propensity calibration by the SE
without it on the same draw. The mean of these paired ratios was 1.0633 for the untreated
mean at one control per case, 1.0345 at three controls and 1.0379 for the log risk ratio at
one control. For the treated mean, the corresponding averages at one and three controls
were 0.9941 and 0.9989. The
[red-cell ledger](red-cells.md) records the limits of the calibrated variance.

### What the controls show

In design I, treating rows as independent without centring within outcome strata gave SE
ratios of 1.5486 and 1.7180 for `ey1` and 1.1973 and 1.1964 for `ey0` ($J = 1, 3$).
All four lower endpoints exceeded 1.07. For the same calculation the ATE ratios were 1.0739
and 1.0864 and the SE ratios for log RR were 1.0465 and 1.0390. In design II, keeping the
matched weights but ignoring within-set covariance gave SE ratios from 1.0314 on `rr` to
1.1382 on `ey1`. The four design-I contrast cells and all four design-II calculations with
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
| `min_coverage` | 0.9367 | lowest measured primary coverage |
| `min_coverage_ci_lower` | 0.9163 | lowest exact 99% primary coverage endpoint, against 0.90 |
| `min_se_ratio_ci_lower` | 0.9278 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.1493 | highest bootstrap primary SE-ratio endpoint |
| `performance[cleverly-case-control/design_i_j1/case_control: ey1]:coverage` | 0.9367 | the lowest primary coverage |
| `performance[cleverly-case-control/design_i_j1/case_control: ey0]:coverage` | 0.9675 | joint highest primary coverage |
| `performance[cleverly-case-control/design_ii_j2/case_control: rr]:coverage` | 0.9675 | joint highest primary coverage |
| `performance[cleverly-case-control/design_i_j1/case_control: ey1]:se_ratio` | 0.9803 | the lowest primary SE ratio |
| `performance[cleverly-case-control/design_i_j1/case_control: ey0]:se_ratio` | 1.0875 | the highest primary SE ratio |
| `properties[interval_calibration/case_control_design_i_j3_ey1__gated]:se_ratio` | 0.9961 | the lowest calibration SE ratio in design I |
| `properties[interval_calibration/case_control_design_i_j1_ey0__gated]:se_ratio` | 1.0647 | the highest calibration SE ratio in design I |
| `properties[interval_calibration/case_control_design_ii_j2_ey1__gated]:se_ratio` | 1.0130 | the lowest calibration SE ratio of design II |
| `properties[interval_calibration/case_control_design_ii_j2_rr__gated]:se_ratio` | 1.0264 | the highest calibration SE ratio of design II |
| `properties[interval_calibration/case_control_design_i_j1_ey1__gated]:coverage` | 0.9486 | the lowest calibration coverage |
| `properties[interval_calibration/case_control_design_i_j3_ey0__gated]:coverage` | 0.9614 | the highest calibration coverage |
| `properties[interval_calibration/case_control_design_i_j3_ey1__shrunken_se_control]:se_ratio` | 0.6973 | the lowest shrunken-SE control SE ratio |
| `properties[interval_calibration/case_control_design_i_j1_ey0__shrunken_se_control]:se_ratio` | 0.7453 | the highest shrunken-SE control SE ratio |
| `properties[interval_calibration/case_control_design_i_j1_ey1__noise_control]:se_ratio` | 0.7064 | the lowest noise control SE ratio |
| `properties[interval_calibration/case_control_design_i_j1_ey0__noise_control]:se_ratio` | 0.7599 | the highest noise control SE ratio |
| `properties[interval_calibration/iid_rows_design_i_j1_ey1__inflated_se_control]:se_ratio` | 1.5486 | the i.i.d.-row `ey1` control, $J = 1$ |
| `properties[interval_calibration/iid_rows_design_i_j3_ey1__inflated_se_control]:se_ratio` | 1.7180 | the i.i.d.-row `ey1` control, $J = 3$ |
| `properties[interval_calibration/iid_rows_design_i_j1_ey0__inflated_se_control]:se_ratio` | 1.1973 | the i.i.d.-row `ey0` control, $J = 1$ |
| `properties[interval_calibration/iid_rows_design_i_j1_ey0__inflated_se_control]:se_ratio_ci_lower` | 1.1612 | its lower endpoint, against 1.07 |
| `properties[interval_calibration/iid_rows_design_i_j3_ey0__inflated_se_control]:se_ratio` | 1.1964 | the i.i.d.-row `ey0` control, $J = 3$ |
| `properties[interval_calibration/own_weights_iid_design_ii_j2_rr__reported]:se_ratio` | 1.0314 | design II read as independent rows, `rr` |
| `properties[interval_calibration/own_weights_iid_design_ii_j2_ey1__reported]:se_ratio` | 1.1382 | design II read as independent rows, `ey1` |
| `properties[design_bias/unweighted_design_i_j3_ate__control]:bias` | 0.0805 | the smallest unweighted risk-scale bias |
| `properties[design_bias/unweighted_design_i_j1_ey1__control]:bias` | 0.4440 | the largest unweighted risk-scale bias |
| `properties[design_bias/design_i_weights_design_ii_j2_ey0__control]:standardized_bias` | -1.4479 | design II weighted as design I, `ey0`, in SDs |
| `properties[design_bias/design_i_weights_design_ii_j2_ate__control]:standardized_bias` | 1.5875 | design II weighted as design I, `ate`, in SDs |
| `properties[design_bias/unweighted_design_i_j1_rr__control]:bias` | -0.4825 | unweighted log risk ratio bias |
| `properties[design_bias/unweighted_design_i_j3_rr__control]:bias` | -0.2218 | unweighted log risk ratio bias |
| `properties[interval_calibration/case_control_design_i_j1_ey0__gated]:se_ratio_ci_upper` | 1.0975 | design-I upper endpoint above 1.07 |
| `properties[interval_calibration/case_control_design_i_j1_ey0__noise_control]:se_ratio_ci_upper` | 0.7842 | highest upper endpoint for this control type |
| `properties[interval_calibration/case_control_design_i_j1_ey0__shrunken_se_control]:se_ratio_ci_upper` | 0.7684 | highest upper endpoint for this control type |
| `properties[interval_calibration/case_control_design_i_j1_rr__gated]:se_ratio_ci_upper` | 1.0760 | design-I upper endpoint above 1.07 |
| `properties[interval_calibration/case_control_design_i_j3_ey0__gated]:se_ratio_ci_upper` | 1.0837 | design-I upper endpoint above 1.07 |
| `properties[interval_calibration/case_control_design_ii_j2_ey0__gated]:coverage` | 0.9531 | lowest positive calibration coverage in design II |
| `properties[interval_calibration/case_control_design_ii_j2_ey1__gated]:coverage` | 0.9597 | highest positive calibration coverage in design II |
| `properties[interval_calibration/iid_rows_design_i_j1_ate__reported]:se_ratio` | 1.0739 | i.i.d.-row diagnostic |
| `properties[interval_calibration/iid_rows_design_i_j1_rr__reported]:se_ratio` | 1.0465 | i.i.d.-row diagnostic |
| `properties[interval_calibration/iid_rows_design_i_j3_ate__reported]:se_ratio` | 1.0864 | i.i.d.-row diagnostic |
| `properties[interval_calibration/iid_rows_design_i_j3_rr__reported]:se_ratio` | 1.0390 | i.i.d.-row diagnostic |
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
| Slightly wide intervals in design I | The SE-ratio upper bounds exceeded 1.07 for the untreated mean at one and three controls per case and the log risk ratio at one control per case (accepted limit, X315) |
| One population and one size | The study measured the arm means, ATE and risk ratio on one logistic population at 2,000 cases. A fit on another population can match the same row. The odds ratio remains `experimental` in both designs |
| 2,000 matched sets | The design-II row covers a matched fit only with 2,000 matched sets or more, the count its cells drew, and sets no more unequal than they drew; a smaller matched study reads `experimental` (X182-F13, F14) |
| Correct models | The logistic models were correct for the study population. A support label does not certify your models. You [choose and validate the outcome and treatment learners](../../user-guide/methods-learners.md#choosing-and-checking-learners) on your data |
| In-sample fits only | A cross-fitted case-control fit is admitted and reads `experimental`, since the rows key in-sample fitting. Clustered rows and the other compositions of [X7](../../roadmap.md#x7-two-phase-and-outcome-dependent-sampling) refuse |

## Scope of the checks

Design I's interval is conservative for the mean under no treatment and the risk ratio, with the
variance read at the calibrated propensity: coverage 0.9569 to 0.9614, SE ratio 1.0436 to 1.0647,
with 99% upper ends to 1.0975, past the 1.07 bound.

Measured on one logistic population (prevalence 0.10, a binary treatment, two covariates, a
three-level band of one of them as the matching variable) at 2,000 cases, for the arm means, the
ATE and the risk ratio, with logistic outcome and treatment models on the covariates and the
band's indicators, and a prevalence declared exactly (prevalence_se = 0). Design I at one and
three controls per case, design II at two controls matched per case. An estimated prevalence
(prevalence_se > 0) is not measured here.

For design II, the study used at least 2000 clusters. The largest cluster reached 1.00 times the
mean by size and 6.66 times the mean by weight.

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

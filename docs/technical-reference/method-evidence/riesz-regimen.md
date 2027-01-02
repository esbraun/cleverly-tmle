# Riesz TMLE static and dynamic regimen means

**Recorded before** the [outcome floor](../point-treatment-tmle.md#the-outcome-floor) that targeting
resolves from the outcome (X337). A paired probe of 300 committed draws of each cell that the screen
marked, at both versions, moves a cell's mean estimate by at most 0.001 standard errors, one
estimate by 0.05, and a cell's average standard error by less than 0.01 percent, and changes the
coverage of no interval; the committed rows, shifted by the probe's changes, keep every verdict, so
the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

This study measures `RieszLTMLE` (`method="riesz_tmle"`) on two static regimens, a dynamic
regimen and a static contrast, over two treatment nodes with censoring at the second. The
estimator nests one Riesz stage per node, innermost first, with an analytic representer from the
mechanism GLMs or a direct representer learned node by node on the default cosine dictionary
([Riesz-representer TMLE](../riesz-tmle.md)). Every fit is cross-fitted on ten folds.

**No canonical implementation is compared.** RieszCML at commit `892c9b0` joins this study in
its own later change, which regenerates it. A zero-row equivalence artifact records the absence
of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| law | law RL of `tests/studies/_riesz_regimen_law.py`: baseline $W$, treatment $A_1$, a binary $L_1$ with logit $-0.3 + 2.5 A_1 + 1.5 W$, censoring at node 2, treatment $A_2$, and a binary $Y$ with logit $-1.5 + 0.6 A_1 + 0.8 A_2 + 4 L_1 + 2 W - 0.4 A_2 L_1$. The truths and efficiency bounds are computed from the law |
| estimands | `s11`, the mean under $(1, 1)$; `s00`, the mean under $(0, 0)$; `d`, the mean under the dynamic regimen $(1\{W > 0\}, L_1)$; and `contrast`, `s11` minus `s00` |
| ladder | n = 1,000, 2,000 and 4,000 |
| A-both, D-both | correct node-2 outcome and mechanism GLMs, with an analytic and a direct representer. Every arm fits the node-1 pseudo-outcome with the same fixed sieve, whose population error is below $10^{-6}$ |
| A-Qwrong, D-Qwrong | a node-2 outcome GLM without $L_1$, with an analytic and a direct representer. D-Qwrong is reported with no verdict |
| controls | C-bothwrong (node-2 outcome without $L_1$ and intercept-only mechanisms, at n = 4,000, on `s00`, `d` and the contrast) and C-invalid (A-both on the contrast read with the plug-in-only standard error) |
| primary | A-both at n = 2,000, 1,200 draws, with the shared bias, coverage-floor and SE-ratio screen verdicts |
| properties | 3,200 draws per rung and group, on streams named by group, size and replicate |
| seeds | `seed=20261477` and `resampling_seed=20261478` |
| policy | `gated` |

Node 1's curve term holds 25% to 29% of each estimand's efficient variance, so a missing node-1
term fails calibration, and a skipped node-1 fluctuation moves A-Qwrong's `s00`, `d` and contrast
by more than two SDs at n = 4,000. Calibration is read on the control-variate leg, as on
[`riesz-point`](riesz-point.md), with the empirical-leg verdict kept beside it.

The reading was declared before the run, in the docstring of
[`tests/studies/riesz_regimen.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/riesz_regimen.py).
At 3,200 draws no D-both calibration interval could contain 1, so any red D-both calibration row
would have been a defect suspect, diagnosed against the A-both twin on the same draws.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law RL at n = 2,000: two treatment nodes, a binary L1 between them, censoring at node 2 and a binary outcome; correct node-2 outcome and mechanism GLMs, and a fixed sieve for the node-1 pseudo-outcome | `contrast` | the (1, 1) mean minus the (0, 0) mean | `cleverly` `RieszLTMLE` (`method="riesz_tmle"`), analytic representer, ten folds | -0.0023 to 0.0013 | 0.9392 | 0.9723 | pass |
| law RL at n = 2,000: two treatment nodes, a binary L1 between them, censoring at node 2 and a binary outcome; correct node-2 outcome and mechanism GLMs, and a fixed sieve for the node-1 pseudo-outcome | `d` | mean under the dynamic regimen (1{W > 0}, L1) | `cleverly` `RieszLTMLE` (`method="riesz_tmle"`), analytic representer, ten folds | -0.0014 to 0.000819 | 0.9500 | 1.0005 | pass |
| law RL at n = 2,000: two treatment nodes, a binary L1 between them, censoring at node 2 and a binary outcome; correct node-2 outcome and mechanism GLMs, and a fixed sieve for the node-1 pseudo-outcome | `s00` | mean under the static regimen (0, 0) | `cleverly` `RieszLTMLE` (`method="riesz_tmle"`), analytic representer, ten folds | -0.0012 to 0.0019 | 0.9492 | 0.9890 | pass |
| law RL at n = 2,000: two treatment nodes, a binary L1 between them, censoring at node 2 and a binary outcome; correct node-2 outcome and mechanism GLMs, and a fixed sieve for the node-1 pseudo-outcome | `s11` | mean under the static regimen (1, 1) | `cleverly` `RieszLTMLE` (`method="riesz_tmle"`), analytic representer, ten folds | -0.0010 to 0.000813 | 0.9533 | 1.0020 | pass |
<!-- /generated -->

## Theory properties

| family | what it asks | how it fails |
| --- | --- | --- |
| `regimen_bias` | is each regimen mean and the contrast unbiased when either the outcome GLMs or the node representers are right | a positive fails when its 99% standardized-bias interval leaves 0.25 SD; each both-wrong control must fall wholly outside it |
| `interval_calibration` | are the reported SE and coverage calibrated with both halves right, analytic and direct | a positive fails when its control-variate SE-ratio interval leaves 0.93 to 1.07 or its coverage interval leaves 0.92 to 0.98; the plug-in-only control must fall wholly below 0.93 |
| `oracle_condition` | does the oracle term of the control-variate leg have the efficient variance and mean zero on the run's draws | the pooled variance ratio is more than 0.005 from 1, or the mean is more than 4 SEs from 0 |
| `reported`, `direct_analytic_se`, `c1_edges`, `unsolved_fits` | D-Qwrong's bias and coverage, the direct over analytic mean SE, the share of penalty selections at the grid's edges, and the share of fits with an unsolved stage score | no verdict |

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `c1_edges` | `D-Qwrong_contrast_n1000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 1,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.4582, high edge 0.0507 | reported |
| `c1_edges` | `D-Qwrong_contrast_n2000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 2,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.5603, high edge 0.0286 | reported |
| `c1_edges` | `D-Qwrong_contrast_n4000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 4,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.6576, high edge 0.0102 | reported |
| `c1_edges` | `D-Qwrong_d_n1000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 1,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.4582, high edge 0.0507 | reported |
| `c1_edges` | `D-Qwrong_d_n2000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 2,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.5603, high edge 0.0286 | reported |
| `c1_edges` | `D-Qwrong_d_n4000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 4,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.6576, high edge 0.0102 | reported |
| `c1_edges` | `D-Qwrong_s00_n1000` | diagnostic | mean under the static regimen (0, 0): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 1,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.4582, high edge 0.0507 | reported |
| `c1_edges` | `D-Qwrong_s00_n2000` | diagnostic | mean under the static regimen (0, 0): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 2,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.5603, high edge 0.0286 | reported |
| `c1_edges` | `D-Qwrong_s00_n4000` | diagnostic | mean under the static regimen (0, 0): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 4,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.6576, high edge 0.0102 | reported |
| `c1_edges` | `D-Qwrong_s11_n1000` | diagnostic | mean under the static regimen (1, 1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 1,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.4582, high edge 0.0507 | reported |
| `c1_edges` | `D-Qwrong_s11_n2000` | diagnostic | mean under the static regimen (1, 1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 2,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.5603, high edge 0.0286 | reported |
| `c1_edges` | `D-Qwrong_s11_n4000` | diagnostic | mean under the static regimen (1, 1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 4,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.6576, high edge 0.0102 | reported |
| `c1_edges` | `D-both_contrast_n1000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 1,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.4582, high edge 0.0507 | reported |
| `c1_edges` | `D-both_contrast_n2000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.5603, high edge 0.0286 | reported |
| `c1_edges` | `D-both_contrast_n2000__declared` | diagnostic | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000: share of c1 selections at the grid's low and high edges, the declared calibration cell | reported with no verdict | low edge 0.5603, high edge 0.0286 | reported |
| `c1_edges` | `D-both_contrast_n4000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 4,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.6576, high edge 0.0102 | reported |
| `c1_edges` | `D-both_d_n1000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 1,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.4582, high edge 0.0507 | reported |
| `c1_edges` | `D-both_d_n2000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.5603, high edge 0.0286 | reported |
| `c1_edges` | `D-both_d_n2000__declared` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000: share of c1 selections at the grid's low and high edges, the declared calibration cell | reported with no verdict | low edge 0.5603, high edge 0.0286 | reported |
| `c1_edges` | `D-both_d_n4000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 4,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.6576, high edge 0.0102 | reported |
| `c1_edges` | `D-both_s00_n1000` | diagnostic | mean under the static regimen (0, 0): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 1,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.4582, high edge 0.0507 | reported |
| `c1_edges` | `D-both_s00_n2000` | diagnostic | mean under the static regimen (0, 0): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.5603, high edge 0.0286 | reported |
| `c1_edges` | `D-both_s00_n4000` | diagnostic | mean under the static regimen (0, 0): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 4,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.6576, high edge 0.0102 | reported |
| `c1_edges` | `D-both_s11_n1000` | diagnostic | mean under the static regimen (1, 1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 1,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.4582, high edge 0.0507 | reported |
| `c1_edges` | `D-both_s11_n2000` | diagnostic | mean under the static regimen (1, 1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.5603, high edge 0.0286 | reported |
| `c1_edges` | `D-both_s11_n2000__declared` | diagnostic | mean under the static regimen (1, 1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000: share of c1 selections at the grid's low and high edges, the declared calibration cell | reported with no verdict | low edge 0.5603, high edge 0.0286 | reported |
| `c1_edges` | `D-both_s11_n4000` | diagnostic | mean under the static regimen (1, 1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 4,000: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.6576, high edge 0.0102 | reported |
| `direct_analytic_se` | `rl__D-both_over_A-both_contrast_n1000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: mean SE of the direct fit (D-both) over the analytic fit (A-both) on the same draws, at n = 1,000 | reported with no verdict | mean SE ratio 1.0546 | reported |
| `direct_analytic_se` | `rl__D-both_over_A-both_contrast_n2000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: mean SE of the direct fit (D-both) over the analytic fit (A-both) on the same draws, at n = 2,000 | reported with no verdict | mean SE ratio 0.9784 | reported |
| `direct_analytic_se` | `rl__D-both_over_A-both_contrast_n4000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: mean SE of the direct fit (D-both) over the analytic fit (A-both) on the same draws, at n = 4,000 | reported with no verdict | mean SE ratio 0.9866 | reported |
| `direct_analytic_se` | `rl__D-both_over_A-both_d_n1000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): mean SE of the direct fit (D-both) over the analytic fit (A-both) on the same draws, at n = 1,000 | reported with no verdict | mean SE ratio 0.9667 | reported |
| `direct_analytic_se` | `rl__D-both_over_A-both_d_n2000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): mean SE of the direct fit (D-both) over the analytic fit (A-both) on the same draws, at n = 2,000 | reported with no verdict | mean SE ratio 0.9624 | reported |
| `direct_analytic_se` | `rl__D-both_over_A-both_d_n4000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): mean SE of the direct fit (D-both) over the analytic fit (A-both) on the same draws, at n = 4,000 | reported with no verdict | mean SE ratio 0.9706 | reported |
| `direct_analytic_se` | `rl__D-both_over_A-both_s00_n1000` | diagnostic | mean under the static regimen (0, 0): mean SE of the direct fit (D-both) over the analytic fit (A-both) on the same draws, at n = 1,000 | reported with no verdict | mean SE ratio 0.9723 | reported |
| `direct_analytic_se` | `rl__D-both_over_A-both_s00_n2000` | diagnostic | mean under the static regimen (0, 0): mean SE of the direct fit (D-both) over the analytic fit (A-both) on the same draws, at n = 2,000 | reported with no verdict | mean SE ratio 0.9831 | reported |
| `direct_analytic_se` | `rl__D-both_over_A-both_s00_n4000` | diagnostic | mean under the static regimen (0, 0): mean SE of the direct fit (D-both) over the analytic fit (A-both) on the same draws, at n = 4,000 | reported with no verdict | mean SE ratio 0.9902 | reported |
| `direct_analytic_se` | `rl__D-both_over_A-both_s11_n1000` | diagnostic | mean under the static regimen (1, 1): mean SE of the direct fit (D-both) over the analytic fit (A-both) on the same draws, at n = 1,000 | reported with no verdict | mean SE ratio 1.1238 | reported |
| `direct_analytic_se` | `rl__D-both_over_A-both_s11_n2000` | diagnostic | mean under the static regimen (1, 1): mean SE of the direct fit (D-both) over the analytic fit (A-both) on the same draws, at n = 2,000 | reported with no verdict | mean SE ratio 0.9696 | reported |
| `direct_analytic_se` | `rl__D-both_over_A-both_s11_n4000` | diagnostic | mean under the static regimen (1, 1): mean SE of the direct fit (D-both) over the analytic fit (A-both) on the same draws, at n = 4,000 | reported with no verdict | mean SE ratio 0.9791 | reported |
| `interval_calibration` | `A-both_contrast_n2000__declared` | positive | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 2,000, the declared calibration cell | control-variate SE-ratio interval inside 0.93 to 1.07 and coverage interval inside 0.92 to 0.98 | control-variate SE ratio 0.9977 to 1.0099, coverage 0.9348 to 0.9557, empirical SE ratio 0.9972 | pass |
| `interval_calibration` | `A-both_d_n2000__declared` | positive | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 2,000, the declared calibration cell | control-variate SE-ratio interval inside 0.93 to 1.07 and coverage interval inside 0.92 to 0.98 | control-variate SE ratio 0.9953 to 1.0042, coverage 0.9372 to 0.9577, empirical SE ratio 0.9974 | pass |
| `interval_calibration` | `A-both_s11_n2000__declared` | positive | mean under the static regimen (1, 1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 2,000, the declared calibration cell | control-variate SE-ratio interval inside 0.93 to 1.07 and coverage interval inside 0.92 to 0.98 | control-variate SE ratio 0.9937 to 1.0051, coverage 0.9362 to 0.9569, empirical SE ratio 0.9829 | pass |
| `interval_calibration` | `C-invalid_contrast_n2000__plugin_only_control` | control | the (1, 1) mean minus the (0, 0) mean: the A-both fit read with the plug-in-only standard error, at n = 2,000, read with the plug-in-only standard error | control-variate SE-ratio interval must fall wholly below 0.93 | control-variate SE ratio 0.1516 to 0.1541, coverage 0.2141 to 0.2529, empirical SE ratio 0.1534 | pass |
| `interval_calibration` | `D-both_contrast_n2000__declared` | positive | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000, the declared calibration cell | control-variate SE-ratio interval inside 0.93 to 1.07 and coverage interval inside 0.92 to 0.98 | control-variate SE ratio 0.9731 to 0.9874, coverage 0.9301 to 0.9517, empirical SE ratio 0.9737 | pass |
| `interval_calibration` | `D-both_d_n2000__declared` | positive | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000, the declared calibration cell | control-variate SE-ratio interval inside 0.93 to 1.07 and coverage interval inside 0.92 to 0.98 | control-variate SE ratio 0.9582 to 0.9678, coverage 0.9263 to 0.9486, empirical SE ratio 0.9606 | pass |
| `interval_calibration` | `D-both_s11_n2000__declared` | positive | mean under the static regimen (1, 1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000, the declared calibration cell | control-variate SE-ratio interval inside 0.93 to 1.07 and coverage interval inside 0.92 to 0.98 | control-variate SE ratio 0.9633 to 0.9756, coverage 0.9267 to 0.9489, empirical SE ratio 0.9534 | pass |
| `oracle_condition` | `A-both_contrast_n2000__declared` | positive | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 2,000, the declared calibration cell | the pooled variance of the oracle term over the variance of the influence curve at the truth within 0.005 of 1, and its mean within 4 SEs of 0 | variance ratio 1.0015, mean 1.7156 SEs | pass |
| `oracle_condition` | `A-both_d_n2000__declared` | positive | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 2,000, the declared calibration cell | the pooled variance of the oracle term over the variance of the influence curve at the truth within 0.005 of 1, and its mean within 4 SEs of 0 | variance ratio 1.0002, mean 0.6938 SEs | pass |
| `oracle_condition` | `A-both_s11_n2000__declared` | positive | mean under the static regimen (1, 1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 2,000, the declared calibration cell | the pooled variance of the oracle term over the variance of the influence curve at the truth within 0.005 of 1, and its mean within 4 SEs of 0 | variance ratio 0.9978, mean 1.5965 SEs | pass |
| `oracle_condition` | `C-invalid_contrast_n2000__plugin_only_control` | positive | the (1, 1) mean minus the (0, 0) mean: the A-both fit read with the plug-in-only standard error, at n = 2,000, read with the plug-in-only standard error | the pooled variance of the oracle term over the variance of the influence curve at the truth within 0.005 of 1, and its mean within 4 SEs of 0 | variance ratio 1.0006, mean 1.1290 SEs | pass |
| `oracle_condition` | `D-both_contrast_n2000__declared` | positive | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000, the declared calibration cell | the pooled variance of the oracle term over the variance of the influence curve at the truth within 0.005 of 1, and its mean within 4 SEs of 0 | variance ratio 1.0015, mean 1.7156 SEs | pass |
| `oracle_condition` | `D-both_d_n2000__declared` | positive | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000, the declared calibration cell | the pooled variance of the oracle term over the variance of the influence curve at the truth within 0.005 of 1, and its mean within 4 SEs of 0 | variance ratio 1.0002, mean 0.6938 SEs | pass |
| `oracle_condition` | `D-both_s11_n2000__declared` | positive | mean under the static regimen (1, 1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000, the declared calibration cell | the pooled variance of the oracle term over the variance of the influence curve at the truth within 0.005 of 1, and its mean within 4 SEs of 0 | variance ratio 0.9978, mean 1.5965 SEs | pass |
| `regimen_bias` | `A-Qwrong_contrast_n1000` | positive | the (1, 1) mean minus the (0, 0) mean: node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 1,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.0018 to 0.0014, margin 0.0088 | pass |
| `regimen_bias` | `A-Qwrong_contrast_n2000` | positive | the (1, 1) mean minus the (0, 0) mean: node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 2,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.0013 to 0.000951, margin 0.0061 | pass |
| `regimen_bias` | `A-Qwrong_contrast_n4000` | positive | the (1, 1) mean minus the (0, 0) mean: node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 4,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.0012 to 0.000408, margin 0.0044 | pass |
| `regimen_bias` | `A-Qwrong_d_n1000` | positive | mean under the dynamic regimen (1{W > 0}, L1): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 1,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.0013 to 0.000761, margin 0.0056 | pass |
| `regimen_bias` | `A-Qwrong_d_n2000` | positive | mean under the dynamic regimen (1{W > 0}, L1): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 2,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000689 to 0.000727, margin 0.0039 | pass |
| `regimen_bias` | `A-Qwrong_d_n4000` | positive | mean under the dynamic regimen (1{W > 0}, L1): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 4,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000774 to 0.000213, margin 0.0027 | pass |
| `regimen_bias` | `A-Qwrong_s00_n1000` | positive | mean under the static regimen (0, 0): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 1,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.0014 to 0.0015, margin 0.0079 | pass |
| `regimen_bias` | `A-Qwrong_s00_n2000` | positive | mean under the static regimen (0, 0): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 2,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000879 to 0.0011, margin 0.0055 | pass |
| `regimen_bias` | `A-Qwrong_s00_n4000` | positive | mean under the static regimen (0, 0): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 4,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000310 to 0.0011, margin 0.0040 | pass |
| `regimen_bias` | `A-Qwrong_s11_n1000` | positive | mean under the static regimen (1, 1): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 1,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000982 to 0.000749, margin 0.0047 | pass |
| `regimen_bias` | `A-Qwrong_s11_n2000` | positive | mean under the static regimen (1, 1): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 2,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000643 to 0.000572, margin 0.0033 | pass |
| `regimen_bias` | `A-Qwrong_s11_n4000` | positive | mean under the static regimen (1, 1): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 4,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000398 to 0.000448, margin 0.0023 | pass |
| `regimen_bias` | `A-both_contrast_n1000` | positive | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 1,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000838 to 0.0022, margin 0.0083 | pass |
| `regimen_bias` | `A-both_contrast_n2000` | positive | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 2,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000425 to 0.0017, margin 0.0058 | pass |
| `regimen_bias` | `A-both_contrast_n4000` | positive | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 4,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.0010 to 0.000499, margin 0.0041 | pass |
| `regimen_bias` | `A-both_d_n1000` | positive | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 1,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.0012 to 0.000718, margin 0.0052 | pass |
| `regimen_bias` | `A-both_d_n2000` | positive | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 2,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000511 to 0.000830, margin 0.0037 | pass |
| `regimen_bias` | `A-both_d_n4000` | positive | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 4,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000658 to 0.000270, margin 0.0025 | pass |
| `regimen_bias` | `A-both_s00_n1000` | positive | mean under the static regimen (0, 0): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 1,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.0019 to 0.000726, margin 0.0072 | pass |
| `regimen_bias` | `A-both_s00_n2000` | positive | mean under the static regimen (0, 0): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 2,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.0013 to 0.000589, margin 0.0051 | pass |
| `regimen_bias` | `A-both_s00_n4000` | positive | mean under the static regimen (0, 0): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 4,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000418 to 0.000900, margin 0.0036 | pass |
| `regimen_bias` | `A-both_s11_n1000` | positive | mean under the static regimen (1, 1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 1,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000734 to 0.000905, margin 0.0045 | pass |
| `regimen_bias` | `A-both_s11_n2000` | positive | mean under the static regimen (1, 1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 2,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000266 to 0.000872, margin 0.0031 | pass |
| `regimen_bias` | `A-both_s11_n4000` | positive | mean under the static regimen (1, 1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 4,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000409 to 0.000386, margin 0.0022 | pass |
| `regimen_bias` | `C-bothwrong_contrast_n4000` | control | the (1, 1) mean minus the (0, 0) mean: node-2 outcome GLM without L1, analytic representer from intercept-only mechanisms, at n = 4,000 | standardized-bias interval must fall wholly outside +/- 0.25 SDs | bias 0.0819 to 0.0836, margin 0.0047 | pass |
| `regimen_bias` | `C-bothwrong_d_n4000` | control | mean under the dynamic regimen (1{W > 0}, L1): node-2 outcome GLM without L1, analytic representer from intercept-only mechanisms, at n = 4,000 | standardized-bias interval must fall wholly outside +/- 0.25 SDs | bias -0.0245 to -0.0235, margin 0.0027 | pass |
| `regimen_bias` | `C-bothwrong_s00_n4000` | control | mean under the static regimen (0, 0): node-2 outcome GLM without L1, analytic representer from intercept-only mechanisms, at n = 4,000 | standardized-bias interval must fall wholly outside +/- 0.25 SDs | bias -0.0714 to -0.0698, margin 0.0042 | pass |
| `regimen_bias` | `D-both_contrast_n1000` | positive | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 1,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000834 to 0.0022, margin 0.0083 | pass |
| `regimen_bias` | `D-both_contrast_n2000` | positive | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000434 to 0.0017, margin 0.0058 | pass |
| `regimen_bias` | `D-both_contrast_n4000` | positive | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 4,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.0010 to 0.000476, margin 0.0041 | pass |
| `regimen_bias` | `D-both_d_n1000` | positive | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 1,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.0012 to 0.000714, margin 0.0052 | pass |
| `regimen_bias` | `D-both_d_n2000` | positive | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000510 to 0.000831, margin 0.0037 | pass |
| `regimen_bias` | `D-both_d_n4000` | positive | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 4,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000653 to 0.000275, margin 0.0025 | pass |
| `regimen_bias` | `D-both_s00_n1000` | positive | mean under the static regimen (0, 0): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 1,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.0019 to 0.000730, margin 0.0073 | pass |
| `regimen_bias` | `D-both_s00_n2000` | positive | mean under the static regimen (0, 0): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.0012 to 0.000597, margin 0.0051 | pass |
| `regimen_bias` | `D-both_s00_n4000` | positive | mean under the static regimen (0, 0): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 4,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000409 to 0.000909, margin 0.0036 | pass |
| `regimen_bias` | `D-both_s11_n1000` | positive | mean under the static regimen (1, 1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 1,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000730 to 0.000919, margin 0.0045 | pass |
| `regimen_bias` | `D-both_s11_n2000` | positive | mean under the static regimen (1, 1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000267 to 0.000871, margin 0.0031 | pass |
| `regimen_bias` | `D-both_s11_n4000` | positive | mean under the static regimen (1, 1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 4,000 | standardized-bias interval inside +/- 0.25 SDs | bias -0.000423 to 0.000372, margin 0.0022 | pass |
| `reported` | `D-Qwrong_contrast_n1000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 1,000 | reported with no verdict | bias 0.0143 to 0.0175, coverage 0.9485 to 0.9670, SE ratio 1.1319 | reported |
| `reported` | `D-Qwrong_contrast_n2000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 2,000 | reported with no verdict | bias 0.0096 to 0.0117, coverage 0.9488 to 0.9673, SE ratio 1.1344 | reported |
| `reported` | `D-Qwrong_contrast_n4000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 4,000 | reported with no verdict | bias 0.0052 to 0.0067, coverage 0.9540 to 0.9714, SE ratio 1.1328 | reported |
| `reported` | `D-Qwrong_d_n1000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 1,000 | reported with no verdict | bias -0.0031 to -0.0011, coverage 0.9348 to 0.9557, SE ratio 1.0496 | reported |
| `reported` | `D-Qwrong_d_n2000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 2,000 | reported with no verdict | bias -0.0028 to -0.0014, coverage 0.9382 to 0.9586, SE ratio 1.0245 | reported |
| `reported` | `D-Qwrong_d_n4000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 4,000 | reported with no verdict | bias -0.0031 to -0.0021, coverage 0.9447 to 0.9639, SE ratio 1.0495 | reported |
| `reported` | `D-Qwrong_s00_n1000` | diagnostic | mean under the static regimen (0, 0): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 1,000 | reported with no verdict | bias -0.0135 to -0.0108, coverage 0.9537 to 0.9712, SE ratio 1.1157 | reported |
| `reported` | `D-Qwrong_s00_n2000` | diagnostic | mean under the static regimen (0, 0): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 2,000 | reported with no verdict | bias -0.0091 to -0.0072, coverage 0.9571 to 0.9739, SE ratio 1.1650 | reported |
| `reported` | `D-Qwrong_s00_n4000` | diagnostic | mean under the static regimen (0, 0): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 4,000 | reported with no verdict | bias -0.0053 to -0.0040, coverage 0.9620 to 0.9778, SE ratio 1.1523 | reported |
| `reported` | `D-Qwrong_s11_n1000` | diagnostic | mean under the static regimen (1, 1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 1,000 | reported with no verdict | bias 0.0029 to 0.0045, coverage 0.9485 to 0.9670, SE ratio 1.0929 | reported |
| `reported` | `D-Qwrong_s11_n2000` | diagnostic | mean under the static regimen (1, 1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 2,000 | reported with no verdict | bias 0.0019 to 0.0031, coverage 0.9509 to 0.9689, SE ratio 1.0418 | reported |
| `reported` | `D-Qwrong_s11_n4000` | diagnostic | mean under the static regimen (1, 1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 4,000 | reported with no verdict | bias 0.000911 to 0.0017, coverage 0.9506 to 0.9687, SE ratio 1.0598 | reported |
| `unsolved_fits` | `A-Qwrong_contrast_n1000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 1,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-Qwrong_contrast_n2000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 2,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-Qwrong_contrast_n4000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-Qwrong_d_n1000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 1,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-Qwrong_d_n2000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 2,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-Qwrong_d_n4000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-Qwrong_s00_n1000` | diagnostic | mean under the static regimen (0, 0): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 1,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-Qwrong_s00_n2000` | diagnostic | mean under the static regimen (0, 0): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 2,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-Qwrong_s00_n4000` | diagnostic | mean under the static regimen (0, 0): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-Qwrong_s11_n1000` | diagnostic | mean under the static regimen (1, 1): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 1,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-Qwrong_s11_n2000` | diagnostic | mean under the static regimen (1, 1): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 2,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-Qwrong_s11_n4000` | diagnostic | mean under the static regimen (1, 1): node-2 outcome GLM without L1, analytic representer from the correct mechanisms, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-both_contrast_n1000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 1,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-both_contrast_n2000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 2,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-both_contrast_n2000__declared` | diagnostic | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 2,000: share of fits with an unsolved stage score, the declared calibration cell | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-both_contrast_n4000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-both_d_n1000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 1,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-both_d_n2000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 2,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-both_d_n2000__declared` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 2,000: share of fits with an unsolved stage score, the declared calibration cell | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-both_d_n4000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-both_s00_n1000` | diagnostic | mean under the static regimen (0, 0): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 1,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-both_s00_n2000` | diagnostic | mean under the static regimen (0, 0): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 2,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-both_s00_n4000` | diagnostic | mean under the static regimen (0, 0): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-both_s11_n1000` | diagnostic | mean under the static regimen (1, 1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 1,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-both_s11_n2000` | diagnostic | mean under the static regimen (1, 1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 2,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-both_s11_n2000__declared` | diagnostic | mean under the static regimen (1, 1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 2,000: share of fits with an unsolved stage score, the declared calibration cell | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `A-both_s11_n4000` | diagnostic | mean under the static regimen (1, 1): correct node-2 outcome GLM, analytic representer from the correct mechanisms, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `C-bothwrong_contrast_n4000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: node-2 outcome GLM without L1, analytic representer from intercept-only mechanisms, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `C-bothwrong_d_n4000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): node-2 outcome GLM without L1, analytic representer from intercept-only mechanisms, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `C-bothwrong_s00_n4000` | diagnostic | mean under the static regimen (0, 0): node-2 outcome GLM without L1, analytic representer from intercept-only mechanisms, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `C-invalid_contrast_n2000__plugin_only_control` | diagnostic | the (1, 1) mean minus the (0, 0) mean: the A-both fit read with the plug-in-only standard error, at n = 2,000, read with the plug-in-only standard error: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-Qwrong_contrast_n1000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 1,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0.0031 | reported |
| `unsolved_fits` | `D-Qwrong_contrast_n2000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 2,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-Qwrong_contrast_n4000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-Qwrong_d_n1000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 1,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0.0031 | reported |
| `unsolved_fits` | `D-Qwrong_d_n2000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 2,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-Qwrong_d_n4000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-Qwrong_s00_n1000` | diagnostic | mean under the static regimen (0, 0): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 1,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0.0031 | reported |
| `unsolved_fits` | `D-Qwrong_s00_n2000` | diagnostic | mean under the static regimen (0, 0): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 2,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-Qwrong_s00_n4000` | diagnostic | mean under the static regimen (0, 0): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-Qwrong_s11_n1000` | diagnostic | mean under the static regimen (1, 1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 1,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0.0031 | reported |
| `unsolved_fits` | `D-Qwrong_s11_n2000` | diagnostic | mean under the static regimen (1, 1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 2,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-Qwrong_s11_n4000` | diagnostic | mean under the static regimen (1, 1): node-2 outcome GLM without L1, direct representer on the default dictionary, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-both_contrast_n1000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 1,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0.0031 | reported |
| `unsolved_fits` | `D-both_contrast_n2000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-both_contrast_n2000__declared` | diagnostic | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000: share of fits with an unsolved stage score, the declared calibration cell | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-both_contrast_n4000` | diagnostic | the (1, 1) mean minus the (0, 0) mean: correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-both_d_n1000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 1,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0.0031 | reported |
| `unsolved_fits` | `D-both_d_n2000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-both_d_n2000__declared` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000: share of fits with an unsolved stage score, the declared calibration cell | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-both_d_n4000` | diagnostic | mean under the dynamic regimen (1{W > 0}, L1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-both_s00_n1000` | diagnostic | mean under the static regimen (0, 0): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 1,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0.0031 | reported |
| `unsolved_fits` | `D-both_s00_n2000` | diagnostic | mean under the static regimen (0, 0): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-both_s00_n4000` | diagnostic | mean under the static regimen (0, 0): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-both_s11_n1000` | diagnostic | mean under the static regimen (1, 1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 1,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0.0031 | reported |
| `unsolved_fits` | `D-both_s11_n2000` | diagnostic | mean under the static regimen (1, 1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-both_s11_n2000__declared` | diagnostic | mean under the static regimen (1, 1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 2,000: share of fits with an unsolved stage score, the declared calibration cell | reported with no verdict | unsolved share 0 | reported |
| `unsolved_fits` | `D-both_s11_n4000` | diagnostic | mean under the static regimen (1, 1): correct node-2 outcome GLM, direct representer on the default cosine dictionary, at n = 4,000: share of fits with an unsolved stage score | reported with no verdict | unsolved share 0 | reported |
<!-- /generated -->

## Result

Every primary verdict and every positive property cell passed, and every control failed as
designed. The direct calibration cells pass on the control-variate leg with SE ratios between
0.96 and 0.98, below the analytic ones. On `s11` the direct cell's empirical-leg verdict is red
while its control-variate verdict passes. The control-variate leg is the declared verdict, and
the empirical leg is kept only for comparison. D-Qwrong's cells are reported: with a sieve
representer and a wrong outcome regression the remainder is a product of rates, so the study
makes no robustness claim for the direct interval under a wrong outcome regression.

## Measured values and declared margins

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1200 | primary replications |
| `n` | 2000 | observations per primary replication |
| `independent_tests_total` | 4 | implementation-estimand tests against the truth |
| `independent_tests_passed` | 4 | of those, passing |
| `paired_tests_total` | 0 | no comparator |
| `property_cells_total` | 53 | repeated-sampling property cells |
| `property_cells_passed` | 53 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0199 | largest absolute primary bias in empirical standard deviations |
| `properties[interval_calibration/A-both_contrast_n2000__declared]:cv_ratio` | 1.0036 | control-variate SE ratio of the analytic contrast |
| `properties[interval_calibration/D-both_contrast_n2000__declared]:cv_ratio` | 0.9799 | control-variate SE ratio of the direct contrast |
| `properties[interval_calibration/D-both_d_n2000__declared]:cv_ratio` | 0.9629 | control-variate SE ratio of the direct dynamic-regimen mean |
| `properties[interval_calibration/D-both_s11_n2000__declared]:coverage` | 0.9384 | coverage of the direct `s11` interval |
| `properties[interval_calibration/C-invalid_contrast_n2000__plugin_only_control]:cv_ratio` | 0.1529 | control-variate SE ratio of the plug-in-only control |
| `properties[regimen_bias/C-bothwrong_contrast_n4000]:standardized_bias` | 4.4460 | standardized bias of the both-wrong control on the contrast |
| `bound:contrast_standard_error` | 0.0229 | standard deviation of the influence curve of `contrast` at the truth, from the law; the control-variate leg reads it |
| `bound:d_standard_error` | 0.0146 | standard deviation of the influence curve of `d` at the truth, from the law; the control-variate leg reads it |
| `bound:s00_standard_error` | 0.0201 | standard deviation of the influence curve of `s00` at the truth, from the law; the control-variate leg reads it |
| `bound:s11_standard_error` | 0.0122 | standard deviation of the influence curve of `s11` at the truth, from the law; the control-variate leg reads it |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals, and the family level of the rule |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound. No cell of this study reads it |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:coverage_floor` | 0.9000 | validity floor the primary coverage lower endpoint must clear |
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
| `margin:subject_failures_allowed` | 12 | the same bound, in primary replications |

## Support label

An analytic fit whose numbers equal a shipped engine's takes that engine's support row, as the
[support paragraph](../riesz-tmle.md#catalog-refusals-and-evidence) says. Rows `RZ04` and
`RZ05` of `cleverly._support_rows` cite this study for the cross-fitted, unweighted, unclustered
censored two-node fit with one fold draw, the covariate submodel and the logistic fluctuation:
`RZ04` with the analytic representer (arm A-both), `RZ05` with the direct representer on the
default dictionary and tuning (arm D-both). A longitudinal Riesz key names the representer, the
submodel, the dictionary, the tuning and the fluctuation, so a fit on any other configuration
reads `experimental`.

## Limits

| limit | what it means for use |
| --- | --- |
| no comparator | the claim rests on exact truths, the union-model arms and the controls |
| two nodes, one continuous and one binary history column | longer horizons, other histories and outcome types are not measured. The node-2 default dictionary has 9 columns |
| correctly specified or misspecified GLMs and a fixed node-1 sieve | the arms isolate the estimator. The studies fitted GLMs and record what ran; no learner is validated |
| no outcome-misspecification robustness claim for the direct arm | D-Qwrong is reported with no verdict |
| an end-of-study outcome with censoring at node 2 | survival, competing and repeated outcomes are refused by the catalog |
| unweighted, unclustered, one fold draw | weights, clusters and `repeats > 1` have no cell |

The causal interpretation requires sequential consistency, sequential exchangeability, positivity
under each regimen, and censoring at random given the history.

## Scope of the checks

The [Riesz rate and product conditions](../riesz-tmle.md) still apply to the nuisance fits. Check
them for the chosen learners.

Measured on one censored two-node law with a binary outcome and treatment, one baseline and one
binary time-varying covariate, at n = 1,000 to 4,000 with ten outer folds, for the static regimens
(1, 1) and (0, 0), a known dynamic rule, and the contrast of the two static regimens: bias at
every size, and calibration at n = 2,000 on (1, 1), the dynamic rule and the contrast.

## Reproduction

[`regenerate.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/riesz_regimen/regenerate.py)
runs the declared study. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/riesz_regimen/manifest.json)
records the seeds, the configuration and the artifact hashes, and
[`run.log`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/riesz_regimen/run.log)
records the declared run at `a6f56b3a`. The
[property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/riesz_regimen/properties.csv)
carry every published cell.

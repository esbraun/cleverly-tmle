# Riesz TMLE direct representer beside a sieve outcome fit

**Recorded before** the [outcome floor](../point-treatment-tmle.md#the-outcome-floor) that targeting
resolves from the outcome (X337). A paired screen of the first five draws of each cell at both
versions moves each estimate by less than 0.0001 standard errors and a cell's average standard error
by less than 0.01 percent, and changes the coverage of no interval, so the result stands. The
[recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

This study measures `RieszTMLE` (`method="riesz_tmle"`) with the direct representer, learned on
the default cosine dictionary and tuning, beside an adaptive outcome fit
([Riesz-representer TMLE](../riesz-tmle.md#the-direct-representer)). It gates the bias of the
ATE and of a smooth modified-treatment-policy mean at every rung of a sample-size ladder, the
calibration of the direct interval at n = 4,000, the root-n contraction of its spread, and the
level of the learned representer's error on a law the default dictionary can approximate. Every
fit is cross-fitted on ten folds.

**No canonical implementation is compared.** No package fits a direct minimum-distance
representer inside a TMLE. A zero-row equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| laws | four laws of `tests/studies/_riesz_laws.py`. DL-point: $W_1, W_2 \sim U(-1, 1)$, $W_3 \sim \text{Bern}(0.5)$, a binary treatment and a binary outcome with a kink at $W_1 = 0.2$ that lies outside the outcome sieve's span at every knot count. DL-mar: DL-point with the outcome missing at random. DL-mtp: a continuous dose on $[0, 1]$ with a bounded density ratio and a Gaussian outcome. DL-na: law NA of `riesz-point`. The truths and efficient variances are computed from each law |
| estimands | the ATE on DL-point, DL-mar and DL-na. On DL-mtp, the means under P-smooth, $d(a) = a + 0.5 a (1 - a)$, and P-cap, `Shift(0.2, cap=1.0)`, fitted together |
| outcome fit | `FLEX`, a study instrument in `tests/studies/_riesz_flex.py`: tensor cubic B-splines of the ECDF-transformed continuous columns, with $\max(0, \lfloor m^{1/5} \rfloor - 3)$ interior knots on $m$ training rows, crossed with the arm and the $W_3$ cells, with a small ridge penalty. Its population limit is computed exactly, so the `outcome_limit` rows bound the outcome side of the product remainder |
| ladder | n = 1,000, 2,000 and 4,000 |
| D-sieve | the direct representer on the default dictionary and tuning, on every law |
| R-additive | on DL-na, the direct representer on the fixed rev-1 additive dictionary, which misses law NA's representer; it must fail the representer level |
| reported arms | on DL-point, C-fixed (a fixed main-terms dictionary) and D-appendix (`tuning="appendix"`); on DL-mtp, the P-cap mean, whose capped map lies outside the approximation-rate condition |
| control | C-invalid: D-sieve on DL-point at n = 4,000, read with the plug-in-only standard error, on its own stream |
| primary | D-sieve on DL-point at n = 4,000, 1,200 draws, with the shared bias, coverage-floor and SE-ratio screen verdicts |
| properties | 4,800 draws per law and rung, on streams named by law, size and replicate; every arm of a law fits that law's draw |
| seeds | `seed=20261473` and `resampling_seed=20261474` |
| policy | `gated` |

Calibration is read on the control-variate leg, as in [`riesz-point`](riesz-point.md): the SE
ratio is the mean reported SE over the empirical SD after subtracting the oracle term $L$, and
the `oracle_condition` cells check on the run's own draws that $L$ has the variance of the
influence curve at the truth and mean zero. The empirical-leg verdict is kept beside it. Every
cell also reports its control-variate ratio, which at n = 1,000 and 2,000 is the n trend of the
direct representer's shortfall.

The reading was declared before the run, in the docstring of
[`tests/studies/riesz_direct.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/riesz_direct.py).
A red calibration row is a finite-sample red only when the 99% interval of its SE ratio contains
1, its coverage interval reaches 0.95 and a diagnosis finds no defect. Any other red row, and
any control that passes, is a defect suspect. The design expected the direct control-variate
ratio near 0.97 at n = 4,000, so a red direct calibration row would have been a defect suspect.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law DL-point at n = 4,000: W1, W2 ~ U(-1, 1), W3 ~ Bern(0.5), a binary treatment and a binary outcome with a kink at W1 = 0.2; the FLEX sieve outcome fit and the direct representer on the default dictionary | `ate` | average treatment effect | `cleverly` `RieszTMLE` (`method="riesz_tmle"`), direct representer on the default dictionary, ten folds | -0.0011 to 0.0014 | 0.9367 | 0.9729 | pass |
<!-- /generated -->

## Theory properties

| family | what it asks | how it fails |
| --- | --- | --- |
| `root_n_and_efficiency` | is the ATE unbiased at every rung on DL-point, DL-mar and DL-na | the 99% standardized-bias interval leaves 0.25 SD |
| `ladder_bias` | is the P-smooth mean unbiased at every rung on DL-mtp | the 99% standardized-bias interval leaves 0.25 SD |
| `interval_calibration` | are the reported SE and coverage calibrated at n = 4,000 on each law | a positive fails when its control-variate SE-ratio interval leaves 0.93 to 1.07 or its coverage interval leaves 0.92 to 0.98; the plug-in-only control must fall wholly below 0.93 |
| `oracle_condition` | does the oracle term of the control-variate leg have the variance of the influence curve and mean zero on the run's draws | the pooled variance ratio is more than 0.005 from 1, or the mean is more than 4 SEs from 0 |
| `root_n_rate` | do the empirical spread and the mean reported SE contract at the root-n rate on the three arm laws | the slope interval leaves the root-n band or contains -1/4 |
| `representer_level` | is the learned representer close to the truth on law NA at n = 4,000 | D-sieve's mean relative error plus 2.576 SDs over $\sqrt{R}$ reaches 0.20 for either arm; R-additive must reach it |
| `reported`, `outcome_limit`, `representer_rate`, `c1_edges` | the reported arms, the outcome fit's distance from its limit, the slope of the representer error on n, and the share of penalty selections at the edges of the grid | no verdict |

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `c1_edges` | `dl_mar__D-sieve_ate_n1000` | diagnostic | average treatment effect on law DL-mar (DL-point with the outcome missing at random) at n = 1,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.0052, high edge 0.4550 | reported |
| `c1_edges` | `dl_mar__D-sieve_ate_n2000` | diagnostic | average treatment effect on law DL-mar (DL-point with the outcome missing at random) at n = 2,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.0102, high edge 0.2915 | reported |
| `c1_edges` | `dl_mar__D-sieve_ate_n4000` | diagnostic | average treatment effect on law DL-mar (DL-point with the outcome missing at random) at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.0098, high edge 0.1980 | reported |
| `c1_edges` | `dl_mar__D-sieve_ate_n4000__declared` | diagnostic | average treatment effect on law DL-mar (DL-point with the outcome missing at random) at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning, the declared calibration cell: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.0098, high edge 0.1980 | reported |
| `c1_edges` | `dl_mtp__D-sieve_cap_n1000` | diagnostic | mean under the capped policy P-cap, Shift(0.2, cap=1.0) on law DL-mtp (a continuous dose with a bounded density ratio) at n = 1,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.7288, high edge 0 | reported |
| `c1_edges` | `dl_mtp__D-sieve_cap_n2000` | diagnostic | mean under the capped policy P-cap, Shift(0.2, cap=1.0) on law DL-mtp (a continuous dose with a bounded density ratio) at n = 2,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.8406, high edge 0 | reported |
| `c1_edges` | `dl_mtp__D-sieve_cap_n4000` | diagnostic | mean under the capped policy P-cap, Shift(0.2, cap=1.0) on law DL-mtp (a continuous dose with a bounded density ratio) at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.6348, high edge 0 | reported |
| `c1_edges` | `dl_mtp__D-sieve_smooth_n1000` | diagnostic | mean under the smooth policy P-smooth, d(a) = a + 0.5 a (1 - a) on law DL-mtp (a continuous dose with a bounded density ratio) at n = 1,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.7288, high edge 0 | reported |
| `c1_edges` | `dl_mtp__D-sieve_smooth_n2000` | diagnostic | mean under the smooth policy P-smooth, d(a) = a + 0.5 a (1 - a) on law DL-mtp (a continuous dose with a bounded density ratio) at n = 2,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.8406, high edge 0 | reported |
| `c1_edges` | `dl_mtp__D-sieve_smooth_n4000` | diagnostic | mean under the smooth policy P-smooth, d(a) = a + 0.5 a (1 - a) on law DL-mtp (a continuous dose with a bounded density ratio) at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.6348, high edge 0 | reported |
| `c1_edges` | `dl_mtp__D-sieve_smooth_n4000__declared` | diagnostic | mean under the smooth policy P-smooth, d(a) = a + 0.5 a (1 - a) on law DL-mtp (a continuous dose with a bounded density ratio) at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning, the declared calibration cell: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.6348, high edge 0 | reported |
| `c1_edges` | `dl_na__D-sieve_ate_n1000` | diagnostic | average treatment effect on law NA at n = 1,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.0728, high edge 0.0018 | reported |
| `c1_edges` | `dl_na__D-sieve_ate_n2000` | diagnostic | average treatment effect on law NA at n = 2,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.2324, high edge 0.000406 | reported |
| `c1_edges` | `dl_na__D-sieve_ate_n4000` | diagnostic | average treatment effect on law NA at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.2967, high edge 0.000052 | reported |
| `c1_edges` | `dl_na__D-sieve_ate_n4000__declared` | diagnostic | average treatment effect on law NA at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning, the declared calibration cell: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.2967, high edge 0.000052 | reported |
| `c1_edges` | `dl_na__R-additive_ate_n1000` | diagnostic | average treatment effect on law NA at n = 1,000: FLEX outcome fit, direct representer on the fixed rev-1 additive dictionary: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.0583, high edge 0.1078 | reported |
| `c1_edges` | `dl_na__R-additive_ate_n2000` | diagnostic | average treatment effect on law NA at n = 2,000: FLEX outcome fit, direct representer on the fixed rev-1 additive dictionary: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.1831, high edge 0.0221 | reported |
| `c1_edges` | `dl_na__R-additive_ate_n4000` | diagnostic | average treatment effect on law NA at n = 4,000: FLEX outcome fit, direct representer on the fixed rev-1 additive dictionary: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.4302, high edge 0.0011 | reported |
| `c1_edges` | `dl_point__C-fixed_ate_n1000` | diagnostic | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 1,000: FLEX outcome fit, direct representer on a fixed main-terms dictionary: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.9833, high edge 0.000677 | reported |
| `c1_edges` | `dl_point__C-fixed_ate_n2000` | diagnostic | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 2,000: FLEX outcome fit, direct representer on a fixed main-terms dictionary: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.9999, high edge 0.000021 | reported |
| `c1_edges` | `dl_point__C-fixed_ate_n4000` | diagnostic | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 4,000: FLEX outcome fit, direct representer on a fixed main-terms dictionary: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 1, high edge 0 | reported |
| `c1_edges` | `dl_point__C-invalid_ate_n4000__plugin_only_control` | diagnostic | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 4,000: the D-sieve fit read with the plug-in-only standard error, read with the plug-in-only standard error: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.2006, high edge 0.0059 | reported |
| `c1_edges` | `dl_point__D-appendix_ate_n1000` | diagnostic | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 1,000: FLEX outcome fit, direct representer on the default dictionary with tuning="appendix": share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0, high edge 0.000010 | reported |
| `c1_edges` | `dl_point__D-appendix_ate_n2000` | diagnostic | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 2,000: FLEX outcome fit, direct representer on the default dictionary with tuning="appendix": share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0, high edge 0 | reported |
| `c1_edges` | `dl_point__D-appendix_ate_n4000` | diagnostic | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 4,000: FLEX outcome fit, direct representer on the default dictionary with tuning="appendix": share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0, high edge 0 | reported |
| `c1_edges` | `dl_point__D-sieve_ate_n1000` | diagnostic | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 1,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.0665, high edge 0.0976 | reported |
| `c1_edges` | `dl_point__D-sieve_ate_n2000` | diagnostic | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 2,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.1663, high edge 0.0276 | reported |
| `c1_edges` | `dl_point__D-sieve_ate_n4000` | diagnostic | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.2004, high edge 0.0055 | reported |
| `c1_edges` | `dl_point__D-sieve_ate_n4000__declared` | diagnostic | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning, the declared calibration cell: share of c1 selections at the grid's low and high edges | reported with no verdict | low edge 0.2004, high edge 0.0055 | reported |
| `interval_calibration` | `dl_mar__D-sieve_ate_n4000__declared` | positive | average treatment effect on law DL-mar (DL-point with the outcome missing at random) at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning, the declared calibration cell | control-variate SE-ratio interval inside 0.93 to 1.07 and coverage interval inside 0.92 to 0.98 | control-variate SE ratio 0.9374 to 0.9614, coverage 0.9273 to 0.9456, empirical SE ratio 0.9415 | pass |
| `interval_calibration` | `dl_mtp__D-sieve_smooth_n4000__declared` | positive | mean under the smooth policy P-smooth, d(a) = a + 0.5 a (1 - a) on law DL-mtp (a continuous dose with a bounded density ratio) at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning, the declared calibration cell | control-variate SE-ratio interval inside 0.93 to 1.07 and coverage interval inside 0.92 to 0.98 | control-variate SE ratio 0.9841 to 0.9898, coverage 0.9351 to 0.9524, empirical SE ratio 0.9781 | pass |
| `interval_calibration` | `dl_na__D-sieve_ate_n4000__declared` | positive | average treatment effect on law NA at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning, the declared calibration cell | control-variate SE-ratio interval inside 0.93 to 1.07 and coverage interval inside 0.92 to 0.98 | control-variate SE ratio 0.9653 to 0.9832, coverage 0.9384 to 0.9553, empirical SE ratio 0.9914 | pass |
| `interval_calibration` | `dl_point__C-invalid_ate_n4000__plugin_only_control` | control | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 4,000: the D-sieve fit read with the plug-in-only standard error, read with the plug-in-only standard error | control-variate SE-ratio interval must fall wholly below 0.93 | control-variate SE ratio 0.1548 to 0.1579, coverage 0.2255 to 0.2575, empirical SE ratio 0.1574 | pass |
| `interval_calibration` | `dl_point__D-sieve_ate_n4000__declared` | positive | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning, the declared calibration cell | control-variate SE-ratio interval inside 0.93 to 1.07 and coverage interval inside 0.92 to 0.98 | control-variate SE ratio 0.9577 to 0.9756, coverage 0.9277 to 0.9460, empirical SE ratio 0.9614 | pass |
| `ladder_bias` | `dl_mtp__D-sieve_smooth_n1000` | positive | mean under the smooth policy P-smooth, d(a) = a + 0.5 a (1 - a) on law DL-mtp (a continuous dose with a bounded density ratio) at n = 1,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning | standardized-bias interval inside +/- 0.25 SDs | bias -0.0015 to 0.0017, margin 0.0109, control-variate SE ratio 0.9774 | pass |
| `ladder_bias` | `dl_mtp__D-sieve_smooth_n2000` | positive | mean under the smooth policy P-smooth, d(a) = a + 0.5 a (1 - a) on law DL-mtp (a continuous dose with a bounded density ratio) at n = 2,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning | standardized-bias interval inside +/- 0.25 SDs | bias -0.0015 to 0.000839, margin 0.0078, control-variate SE ratio 0.9823 | pass |
| `ladder_bias` | `dl_mtp__D-sieve_smooth_n4000` | positive | mean under the smooth policy P-smooth, d(a) = a + 0.5 a (1 - a) on law DL-mtp (a continuous dose with a bounded density ratio) at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning | standardized-bias interval inside +/- 0.25 SDs | bias -0.0013 to 0.000341, margin 0.0056, control-variate SE ratio 0.9871 | pass |
| `oracle_condition` | `dl_mar__D-sieve_ate_n4000__declared` | positive | average treatment effect on law DL-mar (DL-point with the outcome missing at random) at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning, the declared calibration cell | the pooled variance of the oracle term over the variance of the influence curve at the truth within 0.005 of 1, and its mean within 4 SEs of 0 | variance ratio 1.0007, mean 0.0593 SEs | pass |
| `oracle_condition` | `dl_mtp__D-sieve_smooth_n4000__declared` | positive | mean under the smooth policy P-smooth, d(a) = a + 0.5 a (1 - a) on law DL-mtp (a continuous dose with a bounded density ratio) at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning, the declared calibration cell | the pooled variance of the oracle term over the variance of the influence curve at the truth within 0.005 of 1, and its mean within 4 SEs of 0 | variance ratio 1.0007, mean -1.4928 SEs | pass |
| `oracle_condition` | `dl_na__D-sieve_ate_n4000__declared` | positive | average treatment effect on law NA at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning, the declared calibration cell | the pooled variance of the oracle term over the variance of the influence curve at the truth within 0.005 of 1, and its mean within 4 SEs of 0 | variance ratio 1.0003, mean 0.7055 SEs | pass |
| `oracle_condition` | `dl_point__C-invalid_ate_n4000__plugin_only_control` | positive | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 4,000: the D-sieve fit read with the plug-in-only standard error, read with the plug-in-only standard error | the pooled variance of the oracle term over the variance of the influence curve at the truth within 0.005 of 1, and its mean within 4 SEs of 0 | variance ratio 1.0003, mean 1.2093 SEs | pass |
| `oracle_condition` | `dl_point__D-sieve_ate_n4000__declared` | positive | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning, the declared calibration cell | the pooled variance of the oracle term over the variance of the influence curve at the truth within 0.005 of 1, and its mean within 4 SEs of 0 | variance ratio 0.9991, mean 0.9727 SEs | pass |
| `outcome_limit` | `dl_mar__D-sieve_n1000` | diagnostic | law DL-mar (DL-point with the outcome missing at random) at n = 1,000: the mean outcome-limit statistic of the FLEX fit on the average treatment effect, in SD units | reported with no verdict | mean statistic 0.0017 SDs | reported |
| `outcome_limit` | `dl_mar__D-sieve_n2000` | diagnostic | law DL-mar (DL-point with the outcome missing at random) at n = 2,000: the mean outcome-limit statistic of the FLEX fit on the average treatment effect, in SD units | reported with no verdict | mean statistic 0.0084 SDs | reported |
| `outcome_limit` | `dl_mar__D-sieve_n4000` | diagnostic | law DL-mar (DL-point with the outcome missing at random) at n = 4,000: the mean outcome-limit statistic of the FLEX fit on the average treatment effect, in SD units | reported with no verdict | mean statistic 0.0023 SDs | reported |
| `outcome_limit` | `dl_mtp__D-sieve_n1000` | diagnostic | law DL-mtp (a continuous dose with a bounded density ratio) at n = 1,000: the mean outcome-limit statistic of the FLEX fit on the mean under the smooth policy P-smooth, d(a) = a + 0.5 a (1 - a), in SD units | reported with no verdict | mean statistic -0.000003 SDs | reported |
| `outcome_limit` | `dl_mtp__D-sieve_n2000` | diagnostic | law DL-mtp (a continuous dose with a bounded density ratio) at n = 2,000: the mean outcome-limit statistic of the FLEX fit on the mean under the smooth policy P-smooth, d(a) = a + 0.5 a (1 - a), in SD units | reported with no verdict | mean statistic -0.000067 SDs | reported |
| `outcome_limit` | `dl_mtp__D-sieve_n4000` | diagnostic | law DL-mtp (a continuous dose with a bounded density ratio) at n = 4,000: the mean outcome-limit statistic of the FLEX fit on the mean under the smooth policy P-smooth, d(a) = a + 0.5 a (1 - a), in SD units | reported with no verdict | mean statistic -0.000046 SDs | reported |
| `outcome_limit` | `dl_na__D-sieve_n1000` | diagnostic | law NA at n = 1,000: the mean outcome-limit statistic of the FLEX fit on the average treatment effect, in SD units | reported with no verdict | mean statistic 0.000454 SDs | reported |
| `outcome_limit` | `dl_na__D-sieve_n2000` | diagnostic | law NA at n = 2,000: the mean outcome-limit statistic of the FLEX fit on the average treatment effect, in SD units | reported with no verdict | mean statistic 0.000473 SDs | reported |
| `outcome_limit` | `dl_na__D-sieve_n4000` | diagnostic | law NA at n = 4,000: the mean outcome-limit statistic of the FLEX fit on the average treatment effect, in SD units | reported with no verdict | mean statistic 0.000465 SDs | reported |
| `outcome_limit` | `dl_point__D-sieve_n1000` | diagnostic | law DL-point (a kinked outcome term outside FLEX's span) at n = 1,000: the mean outcome-limit statistic of the FLEX fit on the average treatment effect, in SD units | reported with no verdict | mean statistic 0.0039 SDs | reported |
| `outcome_limit` | `dl_point__D-sieve_n2000` | diagnostic | law DL-point (a kinked outcome term outside FLEX's span) at n = 2,000: the mean outcome-limit statistic of the FLEX fit on the average treatment effect, in SD units | reported with no verdict | mean statistic 0.0104 SDs | reported |
| `outcome_limit` | `dl_point__D-sieve_n4000` | diagnostic | law DL-point (a kinked outcome term outside FLEX's span) at n = 4,000: the mean outcome-limit statistic of the FLEX fit on the average treatment effect, in SD units | reported with no verdict | mean statistic 0.0027 SDs | reported |
| `reported` | `dl_mtp__D-sieve_cap_n1000` | diagnostic | mean under the capped policy P-cap, Shift(0.2, cap=1.0) on law DL-mtp (a continuous dose with a bounded density ratio) at n = 1,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning | reported with no verdict | bias -0.0015 to 0.0020, coverage 0.9416 to 0.9579, SE ratio 0.9910 | reported |
| `reported` | `dl_mtp__D-sieve_cap_n2000` | diagnostic | mean under the capped policy P-cap, Shift(0.2, cap=1.0) on law DL-mtp (a continuous dose with a bounded density ratio) at n = 2,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning | reported with no verdict | bias -0.0014 to 0.0011, coverage 0.9413 to 0.9578, SE ratio 0.9849 | reported |
| `reported` | `dl_mtp__D-sieve_cap_n4000` | diagnostic | mean under the capped policy P-cap, Shift(0.2, cap=1.0) on law DL-mtp (a continuous dose with a bounded density ratio) at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning | reported with no verdict | bias -0.0014 to 0.000353, coverage 0.9322 to 0.9498, SE ratio 0.9736 | reported |
| `reported` | `dl_na__R-additive_ate_n1000` | diagnostic | average treatment effect on law NA at n = 1,000: FLEX outcome fit, direct representer on the fixed rev-1 additive dictionary | reported with no verdict | bias -0.000503 to 0.0020, coverage 0.9081 to 0.9286, SE ratio 0.8935 | reported |
| `reported` | `dl_na__R-additive_ate_n2000` | diagnostic | average treatment effect on law NA at n = 2,000: FLEX outcome fit, direct representer on the fixed rev-1 additive dictionary | reported with no verdict | bias -0.000933 to 0.000836, coverage 0.9134 to 0.9333, SE ratio 0.9137 | reported |
| `reported` | `dl_na__R-additive_ate_n4000` | diagnostic | average treatment effect on law NA at n = 4,000: FLEX outcome fit, direct representer on the fixed rev-1 additive dictionary | reported with no verdict | bias -0.000037 to 0.0012, coverage 0.9248 to 0.9434, SE ratio 0.9439 | reported |
| `reported` | `dl_point__C-fixed_ate_n1000` | diagnostic | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 1,000: FLEX outcome fit, direct representer on a fixed main-terms dictionary | reported with no verdict | bias -0.0022 to 0.000422, coverage 0.9264 to 0.9448, SE ratio 0.9464 | reported |
| `reported` | `dl_point__C-fixed_ate_n2000` | diagnostic | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 2,000: FLEX outcome fit, direct representer on a fixed main-terms dictionary | reported with no verdict | bias -0.000732 to 0.0011, coverage 0.9295 to 0.9475, SE ratio 0.9528 | reported |
| `reported` | `dl_point__C-fixed_ate_n4000` | diagnostic | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 4,000: FLEX outcome fit, direct representer on a fixed main-terms dictionary | reported with no verdict | bias -0.000193 to 0.0011, coverage 0.9253 to 0.9438, SE ratio 0.9479 | reported |
| `reported` | `dl_point__D-appendix_ate_n1000` | diagnostic | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 1,000: FLEX outcome fit, direct representer on the default dictionary with tuning="appendix" | reported with no verdict | bias -0.0020 to 0.000613, coverage 0.9246 to 0.9433, SE ratio 0.9383 | reported |
| `reported` | `dl_point__D-appendix_ate_n2000` | diagnostic | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 2,000: FLEX outcome fit, direct representer on the default dictionary with tuning="appendix" | reported with no verdict | bias -0.000788 to 0.0010, coverage 0.9291 to 0.9471, SE ratio 0.9489 | reported |
| `reported` | `dl_point__D-appendix_ate_n4000` | diagnostic | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 4,000: FLEX outcome fit, direct representer on the default dictionary with tuning="appendix" | reported with no verdict | bias -0.000255 to 0.0010, coverage 0.9253 to 0.9438, SE ratio 0.9485 | reported |
| `representer_level` | `dl_na__D-sieve_arm0_n4000` | positive | law NA at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning: mean relative error of the arm-0 representer | 99% upper bound of the mean relative representer error below 0.20 | mean error 0.1577, 99% upper bound 0.1588 | pass |
| `representer_level` | `dl_na__D-sieve_arm1_n4000` | positive | law NA at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning: mean relative error of the arm-1 representer | 99% upper bound of the mean relative representer error below 0.20 | mean error 0.1280, 99% upper bound 0.1286 | pass |
| `representer_level` | `dl_na__R-additive_arm0_n4000` | control | law NA at n = 4,000: FLEX outcome fit, direct representer on the fixed rev-1 additive dictionary: mean relative error of the arm-0 representer | 99% upper bound of the mean relative representer error at or above 0.20 | mean error 0.3209, 99% upper bound 0.3210 | pass |
| `representer_level` | `dl_na__R-additive_arm1_n4000` | control | law NA at n = 4,000: FLEX outcome fit, direct representer on the fixed rev-1 additive dictionary: mean relative error of the arm-1 representer | 99% upper bound of the mean relative representer error at or above 0.20 | mean error 0.2736, 99% upper bound 0.2736 | pass |
| `representer_rate` | `dl_mar__D-sieve_0` | diagnostic | law DL-mar (DL-point with the outcome missing at random), D-sieve: slope of the log mean relative error of the arm-0 representer on log n over n = 1,000, 2,000 and 4,000 | reported with no verdict | slope -0.5140 | reported |
| `representer_rate` | `dl_mar__D-sieve_1` | diagnostic | law DL-mar (DL-point with the outcome missing at random), D-sieve: slope of the log mean relative error of the arm-1 representer on log n over n = 1,000, 2,000 and 4,000 | reported with no verdict | slope -0.4439 | reported |
| `representer_rate` | `dl_mtp__D-sieve_cap` | diagnostic | law DL-mtp (a continuous dose with a bounded density ratio), D-sieve: slope of the log mean relative error of the P-cap representer on log n over n = 1,000, 2,000 and 4,000 | reported with no verdict | slope -0.0920 | reported |
| `representer_rate` | `dl_mtp__D-sieve_smooth` | diagnostic | law DL-mtp (a continuous dose with a bounded density ratio), D-sieve: slope of the log mean relative error of the P-smooth representer on log n over n = 1,000, 2,000 and 4,000 | reported with no verdict | slope -0.2254 | reported |
| `representer_rate` | `dl_na__D-sieve_0` | diagnostic | law NA, D-sieve: slope of the log mean relative error of the arm-0 representer on log n over n = 1,000, 2,000 and 4,000 | reported with no verdict | slope -0.3139 | reported |
| `representer_rate` | `dl_na__D-sieve_1` | diagnostic | law NA, D-sieve: slope of the log mean relative error of the arm-1 representer on log n over n = 1,000, 2,000 and 4,000 | reported with no verdict | slope -0.2951 | reported |
| `representer_rate` | `dl_point__D-sieve_0` | diagnostic | law DL-point (a kinked outcome term outside FLEX's span), D-sieve: slope of the log mean relative error of the arm-0 representer on log n over n = 1,000, 2,000 and 4,000 | reported with no verdict | slope -0.3874 | reported |
| `representer_rate` | `dl_point__D-sieve_1` | diagnostic | law DL-point (a kinked outcome term outside FLEX's span), D-sieve: slope of the log mean relative error of the arm-1 representer on log n over n = 1,000, 2,000 and 4,000 | reported with no verdict | slope -0.3926 | reported |
| `root_n_and_efficiency` | `dl_mar__D-sieve_ate_n1000` | positive | average treatment effect on law DL-mar (DL-point with the outcome missing at random) at n = 1,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning | standardized-bias interval inside +/- 0.25 SDs | bias -0.0024 to 0.000929, margin 0.0111, control-variate SE ratio 0.9322 | pass |
| `root_n_and_efficiency` | `dl_mar__D-sieve_ate_n2000` | positive | average treatment effect on law DL-mar (DL-point with the outcome missing at random) at n = 2,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning | standardized-bias interval inside +/- 0.25 SDs | bias -0.0011 to 0.0011, margin 0.0075, control-variate SE ratio 0.9404 | pass |
| `root_n_and_efficiency` | `dl_mar__D-sieve_ate_n4000` | positive | average treatment effect on law DL-mar (DL-point with the outcome missing at random) at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning | standardized-bias interval inside +/- 0.25 SDs | bias -0.000861 to 0.000705, margin 0.0053, control-variate SE ratio 0.9491 | pass |
| `root_n_and_efficiency` | `dl_na__D-sieve_ate_n1000` | positive | average treatment effect on law NA at n = 1,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning | standardized-bias interval inside +/- 0.25 SDs | bias -0.0010 to 0.0016, margin 0.0087, control-variate SE ratio 0.9521 | pass |
| `root_n_and_efficiency` | `dl_na__D-sieve_ate_n2000` | positive | average treatment effect on law NA at n = 2,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning | standardized-bias interval inside +/- 0.25 SDs | bias -0.0014 to 0.000415, margin 0.0060, control-variate SE ratio 0.9616 | pass |
| `root_n_and_efficiency` | `dl_na__D-sieve_ate_n4000` | positive | average treatment effect on law NA at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning | standardized-bias interval inside +/- 0.25 SDs | bias -0.000391 to 0.000835, margin 0.0041, control-variate SE ratio 0.9747 | pass |
| `root_n_and_efficiency` | `dl_point__D-sieve_ate_n1000` | positive | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 1,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning | standardized-bias interval inside +/- 0.25 SDs | bias -0.0025 to 0.000160, margin 0.0090, control-variate SE ratio 0.9243 | pass |
| `root_n_and_efficiency` | `dl_point__D-sieve_ate_n2000` | positive | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 2,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning | standardized-bias interval inside +/- 0.25 SDs | bias -0.0011 to 0.000683, margin 0.0062, control-variate SE ratio 0.9453 | pass |
| `root_n_and_efficiency` | `dl_point__D-sieve_ate_n4000` | positive | average treatment effect on law DL-point (a kinked outcome term outside FLEX's span) at n = 4,000: FLEX outcome fit, direct representer on the default cosine dictionary and tuning | standardized-bias interval inside +/- 0.25 SDs | bias -0.000498 to 0.000787, margin 0.0043, control-variate SE ratio 0.9665 | pass |
| `root_n_rate` | `dl_mar__empirical_sd` | positive | law DL-mar (DL-point with the outcome missing at random), D-sieve: log empirical spread of the ATE estimates regressed on log n across three sizes | slope interval inside the root-n band and excluding -1/4 | slope -0.5657 to -0.5093 | pass |
| `root_n_rate` | `dl_mar__reported_se` | positive | law DL-mar (DL-point with the outcome missing at random), D-sieve: the same regression applied to the mean reported standard error | slope interval inside the root-n band and excluding -1/4 | slope -0.5455 to -0.5238 | pass |
| `root_n_rate` | `dl_na__empirical_sd` | positive | law NA, D-sieve: log empirical spread of the ATE estimates regressed on log n across three sizes | slope interval inside the root-n band and excluding -1/4 | slope -0.5636 to -0.5093 | pass |
| `root_n_rate` | `dl_na__reported_se` | positive | law NA, D-sieve: the same regression applied to the mean reported standard error | slope interval inside the root-n band and excluding -1/4 | slope -0.5051 to -0.4995 | pass |
| `root_n_rate` | `dl_point__empirical_sd` | positive | law DL-point (a kinked outcome term outside FLEX's span), D-sieve: log empirical spread of the ATE estimates regressed on log n across three sizes | slope interval inside the root-n band and excluding -1/4 | slope -0.5543 to -0.4989 | pass |
| `root_n_rate` | `dl_point__reported_se` | positive | law DL-point (a kinked outcome term outside FLEX's span), D-sieve: the same regression applied to the mean reported standard error | slope interval inside the root-n band and excluding -1/4 | slope -0.5099 to -0.5015 | pass |
<!-- /generated -->

## Result

Every primary verdict and every gated property cell passed, and both controls failed as
designed. The direct interval is calibrated on all four laws at n = 4,000. Its control-variate
SE ratio sits below 1, from 0.949 on DL-mar to 0.987 on DL-mtp, and rises with n on every law,
as the design's finite-sample shrinkage of a learned representer predicted. The ATE and the
P-smooth mean are unbiased at every rung, and the spread and the reported SE contract at the
root-n rate.

On law NA the learned representer's mean relative error is 0.13 and 0.16 for the two arms,
against 0.27 and 0.32 for the additive dictionary that misses it. The representer error falls
with n on every law, more slowly under P-cap, whose capped map the rate condition excludes.

## Measured values and declared margins

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1200 | primary replications |
| `n` | 4000 | observations per primary replication |
| `independent_tests_total` | 1 | implementation-estimand tests against the truth |
| `independent_tests_passed` | 1 | of those, passing |
| `paired_tests_total` | 0 | no comparator |
| `property_cells_total` | 32 | gated repeated-sampling property cells |
| `property_cells_passed` | 32 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0077 | largest absolute primary bias in empirical standard deviations |
| `properties[interval_calibration/dl_point__D-sieve_ate_n4000__declared]:cv_ratio` | 0.9665 | control-variate SE ratio of the direct ATE on DL-point |
| `properties[interval_calibration/dl_point__D-sieve_ate_n4000__declared]:coverage` | 0.9373 | coverage of the direct ATE interval on DL-point |
| `properties[interval_calibration/dl_mar__D-sieve_ate_n4000__declared]:cv_ratio` | 0.9491 | control-variate SE ratio of the direct ATE on DL-mar |
| `properties[interval_calibration/dl_mtp__D-sieve_smooth_n4000__declared]:cv_ratio` | 0.9871 | control-variate SE ratio of the direct P-smooth mean |
| `properties[interval_calibration/dl_na__D-sieve_ate_n4000__declared]:cv_ratio` | 0.9747 | control-variate SE ratio of the direct ATE on law NA |
| `properties[interval_calibration/dl_point__C-invalid_ate_n4000__plugin_only_control]:cv_ratio` | 0.1563 | control-variate SE ratio of the plug-in-only control |
| `properties[root_n_and_efficiency/dl_point__D-sieve_ate_n1000]:cv_ratio` | 0.9243 | control-variate SE ratio of the direct ATE on DL-point at n = 1,000 |
| `properties[representer_level/dl_na__D-sieve_arm1_n4000]:upper` | 0.1286 | level statistic of the arm-1 representer on law NA |
| `properties[representer_level/dl_na__D-sieve_arm0_n4000]:upper` | 0.1588 | level statistic of the arm-0 representer on law NA |
| `properties[representer_level/dl_na__R-additive_arm0_n4000]:upper` | 0.3210 | level statistic of the additive dictionary's arm-0 representer |
| `properties[root_n_rate/dl_point__empirical_sd]:slope` | -0.5272 | root-n slope of the empirical spread on DL-point |
| `bound:ate_standard_error` | 0.0166 | standard deviation of the influence curve of `ate` on DL-point at the truth, over the square root of n = 4,000 |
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
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear. No cell of this study reads it |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations. No cell of this study reads it |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound. No cell of this study reads it |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:type_i_ceiling` | 0.1000 | the rate a positive cell must bound and a control must exceed. No cell of this study reads it |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 12 | the same bound, in primary replications |

## Support label

Rows `RZ01` to `RZ03` of `cleverly._support_rows` cite this study: `RZ01` with
[`riesz-point`](riesz-point.md) and [`riesz-weak-overlap`](riesz-weak-overlap.md) for the arm
means, ATE, RR and OR of a binary outcome, `RZ02` for the arm mean with the outcome missing at
random, and `RZ03` for a modified treatment policy of one covering piece, as the
[support paragraph](../riesz-tmle.md#catalog-refusals-and-evidence) says. Supported means the
estimator and the configuration passed a registered study. The interval assumes nuisance fits
that meet the rate and product condition of the method page, and no learner is certified.

## Limits

| limit | what it means for use |
| --- | --- |
| no comparator | the claim rests on exact truths, the representer level and the controls |
| two continuous and one binary covariate, at most 51 dictionary columns | other dimensions are not measured. The default dictionary refuses above 4,096 columns |
| the outcome fit is the `FLEX` sieve or a GLM | the studies record what ran; no learner is validated, and the interval assumes nuisance fits that meet the rate and product condition of the method page |
| the default dictionary and tuning | a fixed dictionary withholds the interval, and `tuning="appendix"` is reported with no verdict |
| P-cap is reported | a capped or piecewise policy lies outside the approximation-rate condition and reads experimental |
| the direct shortfall | the control-variate SE ratio sits below 1 at these sizes and rises with n; at n = 1,000 it reads about 0.92 to 0.95 |
| unweighted, unclustered, one fold draw | weights, clusters and `repeats > 1` have no cell |

The causal interpretation requires consistency, conditional exchangeability given the covariates
and positivity, and on DL-mar an outcome missing at random given the treatment and covariates.

## Scope of the checks

The declared map is smooth on the support and maps the support onto itself (Díaz et al. 2023,
Assumption 4), so the density ratio is bounded (Remark 2 (i), CNS Assumption 9).

## Reproduction

[`regenerate.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/riesz_direct/regenerate.py)
runs the declared study. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/riesz_direct/manifest.json)
records the seeds, the configuration and the artifact hashes, and
[`run.log`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/riesz_direct/run.log)
records the declared run at `20e63ff9`. The
[property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/riesz_direct/properties.csv)
carry every published cell.

# Incremental mediation effects under a slowly learned treatment model

**Recorded before.** The run predates the interval for the incremental effects that accounts for shared observations. Point estimates stand. Wider limits preserve coverage floors on the same fits. Other interval checks describe the recorded run. See the [ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md).

This study publishes the coverage of the incremental mediation effects of `MediationTMLE`
([incremental mediation effects](incremental-mediation-effects.md)) when the treatment model is
learned at a slow rate. On law S, the fitted treatment model is
$\hat g = \operatorname{expit}(\operatorname{logit} g - t_n \cdot 2 W_1 W_2)$ with
$t_n = 0.84 (n / 500)^{-r}$, and every other nuisance is correctly specified. The rungs are
$r = 1/3$ at n = 500, 2,000 and 8,000, and $r = 1/5$ at n = 2,000 and 8,000. The two rates share
the n = 500 rung, where both give $t = 0.84$. Each fit is cross-fitted on ten folds with the
static truncation bound $5 / (\sqrt n \log n)$ of its size as a positivity limit.

The publication policy is `reporting`: a red rung is published red and blocks nothing.
No canonical implementation is compared: no maintained package fits a treatment model at a
declared slow rate. It licenses no configuration; the gated
[incremental study](incremental-mediation-effects.md) is the evidence of the incremental
mediation support.

## What was compared

`slow_g_coverage` reads one row per rung and effect, 2,000 draws at each size, with every rung at
one size fitted on the same draw. Each $r = 1/3$ row carries a verdict on its coverage: the lower end of
its 99% Clopper-Pearson interval must reach 0.90. The $r = 1/5$ rows are readings, because at
n of at most 8,000 their bias stays far below detection and the ladder cannot tell the two rates
apart. Every row also publishes its bias, against the large-n limit of its rung in
`SLOW_G_LIMITS` (`tests/studies/mediation_incremental_slow_g.py`, at most 0.11 efficient SD).

The primary rows fit the n = 2,000, $r = 1/3$ rung, 400 draws on their own seed. They are a
reported scenario: they publish bias, coverage and the SE ratio and gate nothing, because the
rung's finite-n bias carries the product of the pseudo-regressions' estimation error and the $g$
error, which no limit gives.

The study makes no claim about the rate conditions of Hejazi et al. (2023). Before the run, the
engine pilot read SE ratios of 0.87 to 0.93 on the direct and indirect effects at n = 500, so the
sentence "with $g$ learned at the $n^{-1/3}$ rate the intervals keep coverage at or above 0.90 at
n of at most 8,000" was declared unclaimed (`SLOW_G_CLAIMED`). It stays unclaimed whatever the run
read.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law S: three baseline covariates, a binary treatment, a binary mediator-outcome confounder Z, a binary and a normal mediator and a binary outcome, at n = 2,000, with the treatment model at expit(logit g - t 2 W1 W2), t = 0.84 (n / 500)^(-1/3) | `de_x0.5` | incremental direct effect of the treatment odds multiplied by 0.5, theta(2,0.5) minus theta(1,0) | `cleverly` `MediationTMLE` with `functional='incremental'`, cross-fitted on ten folds, with the treatment model learned slowly along a declared direction and every other nuisance correctly specified | -0.0020 to -0.000305 | 0.9525 | 1.0104 | pass |
| law S: three baseline covariates, a binary treatment, a binary mediator-outcome confounder Z, a binary and a normal mediator and a binary outcome, at n = 2,000, with the treatment model at expit(logit g - t 2 W1 W2), t = 0.84 (n / 500)^(-1/3) | `de_x2` | incremental direct effect of the treatment odds multiplied by 2, theta(2,2) minus theta(1,0) | `cleverly` `MediationTMLE` with `functional='incremental'`, cross-fitted on ten folds, with the treatment model learned slowly along a declared direction and every other nuisance correctly specified | -0.0020 to 0.000147 | 0.9325 | 0.9244 | pass |
| law S: three baseline covariates, a binary treatment, a binary mediator-outcome confounder Z, a binary and a normal mediator and a binary outcome, at n = 2,000, with the treatment model at expit(logit g - t 2 W1 W2), t = 0.84 (n / 500)^(-1/3) | `ie_x0.5` | incremental indirect effect of the treatment odds multiplied by 0.5, theta(1,0.5) minus theta(2,0.5) | `cleverly` `MediationTMLE` with `functional='incremental'`, cross-fitted on ten folds, with the treatment model learned slowly along a declared direction and every other nuisance correctly specified | 0.000208 to 0.0017 | 0.9650 | 1.0088 | pass |
| law S: three baseline covariates, a binary treatment, a binary mediator-outcome confounder Z, a binary and a normal mediator and a binary outcome, at n = 2,000, with the treatment model at expit(logit g - t 2 W1 W2), t = 0.84 (n / 500)^(-1/3) | `ie_x2` | incremental indirect effect of the treatment odds multiplied by 2, theta(1,2) minus theta(2,2) | `cleverly` `MediationTMLE` with `functional='incremental'`, cross-fitted on ten folds, with the treatment model learned slowly along a declared direction and every other nuisance correctly specified | 0.000386 to 0.0022 | 0.9125 | 0.9160 | pass |
| law S: three baseline covariates, a binary treatment, a binary mediator-outcome confounder Z, a binary and a normal mediator and a binary outcome, at n = 2,000, with the treatment model at expit(logit g - t 2 W1 W2), t = 0.84 (n / 500)^(-1/3) | `te_x0.5` | incremental total effect of the treatment odds multiplied by 0.5, theta(1,0.5) minus theta(1,0) | `cleverly` `MediationTMLE` with `functional='incremental'`, cross-fitted on ten folds, with the treatment model learned slowly along a declared direction and every other nuisance correctly specified | -0.000681 to 0.000306 | 0.9375 | 0.9511 | pass |
| law S: three baseline covariates, a binary treatment, a binary mediator-outcome confounder Z, a binary and a normal mediator and a binary outcome, at n = 2,000, with the treatment model at expit(logit g - t 2 W1 W2), t = 0.84 (n / 500)^(-1/3) | `te_x2` | incremental total effect of the treatment odds multiplied by 2, theta(1,2) minus theta(1,0) | `cleverly` `MediationTMLE` with `functional='incremental'`, cross-fitted on ten folds, with the treatment model learned slowly along a declared direction and every other nuisance correctly specified | -0.000119 to 0.000872 | 0.9350 | 0.9538 | pass |
<!-- /generated -->

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `slow_g_coverage` | `S_de_x0.5__gt0.333_n8000` | positive | incremental direct effect of the treatment odds multiplied by 0.5, theta(2,0.5) minus theta(1,0) on law S at n = 8,000, with the treatment model at expit(logit g - 0.333 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9361 to 0.9617, SE ratio 0.9809, bias -0.000392 to -0.000013 | pass |
| `slow_g_coverage` | `S_de_x0.5__gt0.482_n8000` | diagnostic | incremental direct effect of the treatment odds multiplied by 0.5, theta(2,0.5) minus theta(1,0) on law S at n = 8,000, with the treatment model at expit(logit g - 0.482 2 W1 W2), the n^(-1/5) rung | none. The row is read against its prediction and states no verdict | coverage 0.9361 to 0.9617, SE ratio 0.9873, bias -0.000626 to -0.000245 | reported |
| `slow_g_coverage` | `S_de_x0.5__gt0.529_n2000` | positive | incremental direct effect of the treatment odds multiplied by 0.5, theta(2,0.5) minus theta(1,0) on law S at n = 2,000, with the treatment model at expit(logit g - 0.529 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9361 to 0.9617, SE ratio 0.9864, bias -0.0011 to -0.000317 | pass |
| `slow_g_coverage` | `S_de_x0.5__gt0.637_n2000` | diagnostic | incremental direct effect of the treatment odds multiplied by 0.5, theta(2,0.5) minus theta(1,0) on law S at n = 2,000, with the treatment model at expit(logit g - 0.637 2 W1 W2), the n^(-1/5) rung | none. The row is read against its prediction and states no verdict | coverage 0.9366 to 0.9621, SE ratio 0.9866, bias -0.0013 to -0.000520 | reported |
| `slow_g_coverage` | `S_de_x0.5__gt0.840_n500` | positive | incremental direct effect of the treatment odds multiplied by 0.5, theta(2,0.5) minus theta(1,0) on law S at n = 500, with the treatment model at expit(logit g - 0.840 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9314 to 0.9580, SE ratio 0.9545, bias -0.0020 to -0.000285 | pass |
| `slow_g_coverage` | `S_de_x2__gt0.333_n8000` | positive | incremental direct effect of the treatment odds multiplied by 2, theta(2,2) minus theta(1,0) on law S at n = 8,000, with the treatment model at expit(logit g - 0.333 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9311 to 0.9578, SE ratio 0.9914, bias -0.000228 to 0.000203 | pass |
| `slow_g_coverage` | `S_de_x2__gt0.482_n8000` | diagnostic | incremental direct effect of the treatment odds multiplied by 2, theta(2,2) minus theta(1,0) on law S at n = 8,000, with the treatment model at expit(logit g - 0.482 2 W1 W2), the n^(-1/5) rung | none. The row is read against its prediction and states no verdict | coverage 0.9305 to 0.9573, SE ratio 0.9877, bias -0.000278 to 0.000161 | reported |
| `slow_g_coverage` | `S_de_x2__gt0.529_n2000` | positive | incremental direct effect of the treatment odds multiplied by 2, theta(2,2) minus theta(1,0) on law S at n = 2,000, with the treatment model at expit(logit g - 0.529 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9211 to 0.9497, SE ratio 0.9567, bias -0.000963 to -0.000046 | pass |
| `slow_g_coverage` | `S_de_x2__gt0.637_n2000` | diagnostic | incremental direct effect of the treatment odds multiplied by 2, theta(2,2) minus theta(1,0) on law S at n = 2,000, with the treatment model at expit(logit g - 0.637 2 W1 W2), the n^(-1/5) rung | none. The row is read against its prediction and states no verdict | coverage 0.9205 to 0.9493, SE ratio 0.9525, bias -0.0010 to -0.000091 | reported |
| `slow_g_coverage` | `S_de_x2__gt0.840_n500` | positive | incremental direct effect of the treatment odds multiplied by 2, theta(2,2) minus theta(1,0) on law S at n = 500, with the treatment model at expit(logit g - 0.840 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9159 to 0.9455, SE ratio 0.9068, bias -0.0023 to -0.000159 | pass |
| `slow_g_coverage` | `S_ie_x0.5__gt0.333_n8000` | positive | incremental indirect effect of the treatment odds multiplied by 0.5, theta(1,0.5) minus theta(2,0.5) on law S at n = 8,000, with the treatment model at expit(logit g - 0.333 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9266 to 0.9542, SE ratio 0.9718, bias -0.000134 to 0.000205 | pass |
| `slow_g_coverage` | `S_ie_x0.5__gt0.482_n8000` | diagnostic | incremental indirect effect of the treatment odds multiplied by 0.5, theta(1,0.5) minus theta(2,0.5) on law S at n = 8,000, with the treatment model at expit(logit g - 0.482 2 W1 W2), the n^(-1/5) rung | none. The row is read against its prediction and states no verdict | coverage 0.9289 to 0.9560, SE ratio 0.9737, bias -0.000056 to 0.000288 | reported |
| `slow_g_coverage` | `S_ie_x0.5__gt0.529_n2000` | positive | incremental indirect effect of the treatment odds multiplied by 0.5, theta(1,0.5) minus theta(2,0.5) on law S at n = 2,000, with the treatment model at expit(logit g - 0.529 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9288 to 0.9560, SE ratio 0.9620, bias 0.000038 to 0.000742 | pass |
| `slow_g_coverage` | `S_ie_x0.5__gt0.637_n2000` | diagnostic | incremental indirect effect of the treatment odds multiplied by 0.5, theta(1,0.5) minus theta(2,0.5) on law S at n = 2,000, with the treatment model at expit(logit g - 0.637 2 W1 W2), the n^(-1/5) rung | none. The row is read against its prediction and states no verdict | coverage 0.9266 to 0.9542, SE ratio 0.9592, bias 0.000108 to 0.000823 | reported |
| `slow_g_coverage` | `S_ie_x0.5__gt0.840_n500` | positive | incremental indirect effect of the treatment odds multiplied by 0.5, theta(1,0.5) minus theta(2,0.5) on law S at n = 500, with the treatment model at expit(logit g - 0.840 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9192 to 0.9482, SE ratio 0.9174, bias 0.000087 to 0.0017 | pass |
| `slow_g_coverage` | `S_ie_x2__gt0.333_n8000` | positive | incremental indirect effect of the treatment odds multiplied by 2, theta(1,2) minus theta(2,2) on law S at n = 8,000, with the treatment model at expit(logit g - 0.333 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9372 to 0.9626, SE ratio 1.0071, bias 0.000070 to 0.000427 | pass |
| `slow_g_coverage` | `S_ie_x2__gt0.482_n8000` | diagnostic | incremental indirect effect of the treatment odds multiplied by 2, theta(1,2) minus theta(2,2) on law S at n = 8,000, with the treatment model at expit(logit g - 0.482 2 W1 W2), the n^(-1/5) rung | none. The row is read against its prediction and states no verdict | coverage 0.9389 to 0.9639, SE ratio 1.0098, bias 0.000321 to 0.000683 | reported |
| `slow_g_coverage` | `S_ie_x2__gt0.529_n2000` | positive | incremental indirect effect of the treatment odds multiplied by 2, theta(1,2) minus theta(2,2) on law S at n = 2,000, with the treatment model at expit(logit g - 0.529 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9096 to 0.9403, SE ratio 0.9409, bias 0.000666 to 0.0015 | pass |
| `slow_g_coverage` | `S_ie_x2__gt0.637_n2000` | diagnostic | incremental indirect effect of the treatment odds multiplied by 2, theta(1,2) minus theta(2,2) on law S at n = 2,000, with the treatment model at expit(logit g - 0.637 2 W1 W2), the n^(-1/5) rung | none. The row is read against its prediction and states no verdict | coverage 0.9047 to 0.9362, SE ratio 0.9383, bias 0.000880 to 0.0017 | reported |
| `slow_g_coverage` | `S_ie_x2__gt0.840_n500` | positive | incremental indirect effect of the treatment odds multiplied by 2, theta(1,2) minus theta(2,2) on law S at n = 500, with the treatment model at expit(logit g - 0.840 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9076 to 0.9387, SE ratio 0.8937, bias 0.000865 to 0.0027 | pass |
| `slow_g_coverage` | `S_te_x0.5__gt0.333_n8000` | positive | incremental total effect of the treatment odds multiplied by 0.5, theta(1,0.5) minus theta(1,0) on law S at n = 8,000, with the treatment model at expit(logit g - 0.333 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9244 to 0.9524, SE ratio 0.9839, bias -0.000273 to -0.000061 | pass |
| `slow_g_coverage` | `S_te_x0.5__gt0.482_n8000` | diagnostic | incremental total effect of the treatment odds multiplied by 0.5, theta(1,0.5) minus theta(1,0) on law S at n = 8,000, with the treatment model at expit(logit g - 0.482 2 W1 W2), the n^(-1/5) rung | none. The row is read against its prediction and states no verdict | coverage 0.9167 to 0.9462, SE ratio 0.9758, bias -0.000426 to -0.000213 | reported |
| `slow_g_coverage` | `S_te_x0.5__gt0.529_n2000` | positive | incremental total effect of the treatment odds multiplied by 0.5, theta(1,0.5) minus theta(1,0) on law S at n = 2,000, with the treatment model at expit(logit g - 0.529 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9338 to 0.9599, SE ratio 0.9813, bias -0.000524 to -0.000098 | pass |
| `slow_g_coverage` | `S_te_x0.5__gt0.637_n2000` | diagnostic | incremental total effect of the treatment odds multiplied by 0.5, theta(1,0.5) minus theta(1,0) on law S at n = 2,000, with the treatment model at expit(logit g - 0.637 2 W1 W2), the n^(-1/5) rung | none. The row is read against its prediction and states no verdict | coverage 0.9288 to 0.9560, SE ratio 0.9757, bias -0.000658 to -0.000230 | reported |
| `slow_g_coverage` | `S_te_x0.5__gt0.840_n500` | positive | incremental total effect of the treatment odds multiplied by 0.5, theta(1,0.5) minus theta(1,0) on law S at n = 500, with the treatment model at expit(logit g - 0.840 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9319 to 0.9585, SE ratio 1.0049, bias -0.000662 to 0.000179 | pass |
| `slow_g_coverage` | `S_te_x2__gt0.333_n8000` | positive | incremental total effect of the treatment odds multiplied by 2, theta(1,2) minus theta(1,0) on law S at n = 8,000, with the treatment model at expit(logit g - 0.333 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9250 to 0.9529, SE ratio 0.9880, bias 0.000129 to 0.000342 | pass |
| `slow_g_coverage` | `S_te_x2__gt0.482_n8000` | diagnostic | incremental total effect of the treatment odds multiplied by 2, theta(1,2) minus theta(1,0) on law S at n = 8,000, with the treatment model at expit(logit g - 0.482 2 W1 W2), the n^(-1/5) rung | none. The row is read against its prediction and states no verdict | coverage 0.9173 to 0.9466, SE ratio 0.9813, bias 0.000336 to 0.000551 | reported |
| `slow_g_coverage` | `S_te_x2__gt0.529_n2000` | positive | incremental total effect of the treatment odds multiplied by 2, theta(1,2) minus theta(1,0) on law S at n = 2,000, with the treatment model at expit(logit g - 0.529 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9299 to 0.9568, SE ratio 0.9852, bias 0.000343 to 0.000770 | pass |
| `slow_g_coverage` | `S_te_x2__gt0.637_n2000` | diagnostic | incremental total effect of the treatment odds multiplied by 2, theta(1,2) minus theta(1,0) on law S at n = 2,000, with the treatment model at expit(logit g - 0.637 2 W1 W2), the n^(-1/5) rung | none. The row is read against its prediction and states no verdict | coverage 0.9244 to 0.9524, SE ratio 0.9809, bias 0.000509 to 0.000938 | reported |
| `slow_g_coverage` | `S_te_x2__gt0.840_n500` | positive | incremental total effect of the treatment odds multiplied by 2, theta(1,2) minus theta(1,0) on law S at n = 500, with the treatment model at expit(logit g - 0.840 2 W1 W2), the n^(-1/3) rung | lower end of the 99% coverage interval at or above 0.90 | coverage 0.9381 to 0.9633, SE ratio 1.0098, bias 0.000155 to 0.000998 | pass |
<!-- /generated -->

All 18 rows with a verdict pass. The n = 500 rung reads the lowest coverage, 0.924 to 0.952, with SE
ratios down to 0.89 on the indirect effect at $\delta = 2$. As declared before the run, from the
pilot's truth cell on the same draws, that is the finite-sample shortfall of the truth cell at
that size, which the pilot read at SE ratios of 0.90 to 0.94, not a learner-rate effect. At n = 8,000 the $r = 1/3$ rows cover 0.940 to 0.951. Eight draws at
n = 500 and one at n = 2,000 have no fit: the targeting loop reached its pass cap or a fitted
probability reached 0 or 1. Each is a recorded fitting failure, within the declared bound of 1%,
and `property-failure-accounting.csv` records how each gated row's verdict holds with the lost
draws counted against it.

## Measured values and declared margins

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 400 | primary replications |
| `n` | 2000 | observations per primary replication |
| `property_cells_passed` | 18 | property cells passing |
| `property_cells_total` | 18 | property cells with a verdict |
| `property_cells_reported` | 12 | reading cells, published with no verdict |
| `max_standardized_bias` | 0.1840 | largest primary standardized bias |
| `min_coverage` | 0.9125 | lowest primary coverage |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | test size |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:bootstrap_replicates` | 10000 | bootstrap replications |
| `margin:standardized_bias` | 0.2500 | standardized-bias margin of the primary rows, which gate nothing |
| `margin:coverage_floor` | 0.9000 | primary coverage floor, which gates nothing |
| `margin:over_coverage_ceiling` | 0.9900 | descriptive overcoverage threshold |
| `margin:se_ratio_sanity_lower` | 0.8000 | primary SE-ratio lower screen, which gates nothing |
| `margin:se_ratio_sanity_upper` | 1.2000 | primary SE-ratio upper screen, which gates nothing |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration SE-ratio lower bound. No cell of this study reads it |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration SE-ratio upper bound. No cell of this study reads it |
| `margin:calibration_coverage_lower` | 0.9200 | calibration coverage lower bound. No cell of this study reads it |
| `margin:calibration_coverage_upper` | 0.9800 | calibration coverage upper bound. No cell of this study reads it |
| `margin:type_i_ceiling` | 0.1000 | type-I upper bound. No cell of this study reads it |
| `margin:paired_difference` | 0.1500 | paired similarity margin in pooled SDs. The study has no comparator |
| `margin:rmse_noninferiority` | 1.1000 | RMSE-ratio noninferiority bound. The study has no comparator |
| `margin:coverage_noninferiority` | -0.0250 | coverage-difference noninferiority bound. The study has no comparator |
| `margin:calibration_noninferiority` | 0.0500 | calibration-excess noninferiority bound. The study has no comparator |
| `margin:minimum_power` | 0.8000 | power lower bound. No cell of this study reads it |
| `margin:root_n_slope` | -0.5000 | expected root-n slope. No cell of this study reads it |
| `margin:root_n_slope_lower` | -0.6250 | root-n slope lower bound. No cell of this study reads it |
| `margin:root_n_slope_upper` | -0.3750 | root-n slope upper bound. No cell of this study reads it |
| `margin:excluded_slope` | -0.2500 | slower rate the interval must exclude. No cell of this study reads it |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 4 | the same bound, in primary replications |

## Limits

| limit | what it means for use |
| --- | --- |
| one declared direction of $g$ error, at two rates | the rows show coverage along this direction only and do not certify a learner's rate |
| reporting policy | the rows block nothing and license no configuration |
| the n = 500 rung reads coverage down to 0.924 | at small n the interval of the incremental effects can be short even with a nearly correct $g$ |
| every other nuisance correctly specified | the rows say nothing about a slow learner of another nuisance |

## Reproduction

`tests/canonical/mediation_incremental_slow_g/regenerate.py` regenerates the study. The slow-g
rung pilot of `tests/studies/mediation_incremental_pilot.py` set its declarations before the run.

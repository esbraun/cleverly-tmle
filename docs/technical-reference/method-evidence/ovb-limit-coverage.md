# Omitted-variable bound limit coverage

**Recorded before** X151's F5 and F18, the smaller sparse-arm leverage correction and the
calibrated variance propensity. A paired probe of one draw of both versions moves the standard
errors by less than 0.05 percent, and no passing verdict turns red when the committed rows are
rescaled by them, so the result stands.
The [recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.
X334 adjusts intervals for differences between means that share observations or have correlation above .3. Contrast limits, standard errors and coverage can change. For one treatment decision the variance adjustment is unchanged by the flag. The earlier review found no reversal of a standard error verdict.

The recorded run also predates the [few-row
correction](../inference.md#leverage-of-a-projection-coefficient) of the modifier-projection
limits (X319). A paired probe of the committed draws at both versions (2,400 intervals) moves the
median standard error of a cell by at most 0.3 percent, moves no point estimate and changes
whether 2 intervals cover. Rescaling the committed standard error ratios by that shift leaves
every verdict as it is, so the result stands.

The run also predates a count of the rows behind a Student $t$ that skips curve values of
rounding size ([small-sample scale](../inference.md#small-sample-scale), X327). One replicate of every
phase on both versions moves the multiplier of an interval by at most 8e-5 relative, and ten
replicates of the primary phase change no coverage flag, so the result stands.

This study measures the coverage of the one-sided confidence limits that X82 part G added to
`omitted_variable_bounds`. Each part G configuration resolves its limit through the evidence
registry with the instrument `ovb_limit` and one rule. A passing cell adds one registry row for the
configuration it measured. The study reads each end of a bound as an estimate of its known
population value, with the standard error of that end's own influence curve.

The committed rows were written when each limit was the end plus or minus `z_0.95` standard errors,
so the standard error read back off the limit then is this one. The limits now read the estimate's
own interval rule (MOVER or identity, by parameter), and that of a binary mean moves the mean and
the bias term each on its own scale ([small-sample scale](../inference.md#small-sample-scale)). The row interval stays the normal
one. The interval audits judge the committed rows in
`tests/canonical/asymmetric-audit-screen.csv` and `tests/canonical/interval-audit-screen.csv`. They
read a binary mean on the logit scale at the end, the rule before #1310. The paired probe of
[the default-level study](ovb-limit-default-level.md) covers the new rule on the same laws.

**No canonical implementation is compared.** No maintained implementation computes these bounds
for a response mechanism, an intermediate variable, a regime, an MSM coefficient or a shift. The
zero-row equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| cells | O1 `response`, O2 `intermediate`, O3 `regime`, O4 `msm`, O5 `shift`. One cell for each `ovb_limit` rule |
| laws | `tests/studies/sensitivity_limit_laws.py`: three `W` levels, coded as two indicators, a binary `A` and `Y`, and an `A` by `W` interaction. O1 adds a response indicator that depends on `A` and `W`. O2 adds a binary `Z` that depends on `A` and `W`. O5 reads `tests/discrete_law_shift.py` on its four dose atoms |
| fit | in-sample TMLE. Every nuisance is a logistic regression on all pairwise products of its inputs, with `C = 1e8`. On these laws that model is saturated, so each fit is correctly specified |
| parameters | O1 `ate` and `ey1`. O2 the `ate` at `Z = 0` and at `Z = 1`. O3 `ey_regime[coin]` and `ate_regime[coin vs always]`. O4 `msm[W2]` and `msm[a:W2]` of `MSM.linear(modifiers=("W2",))`. O5 `ey_policy[+1]` and `ate_policy[+1 vs natural course]` |
| strength | $c_Y = 0.3$, $c_D = 0.2$, $\rho = 1$ |
| primary estimands | the lower and the upper bound of each parameter, 20 rows |
| primary standard error | the influence standard error of the end's own curve: the estimate's curve plus the signed strength times the curve of the maximal bias. The harness applies the estimate's arm leverage correction, when present, to check the reported limit. The study records the unscaled standard error |
| primary interval | the bound plus or minus 1.959964 standard errors |
| truth | closed forms of $\psi$, $\sigma^2$ and $\nu^2$ from the law tables. The design test checks each one against the package bound on the weighted exact frame, to 1e-5 |
| size | 1,600 replications at $n = 2000$ per cell, and 4,000 property draws per cell |
| Monte Carlo inference | 99% intervals around every declared endpoint |

The study fixed the cells, the budget, the seeds, the controls and the red-cell route before any
run. A pilot on seeds outside the declared streams sized the run.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| part G law, outcome missing at random given A and W; saturated GLMs | `ate_lower` | lower omitted-variable bound on the ATE, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.0018 to 0.0021 | 0.9475 | 0.9772 | pass |
| part G law, outcome missing at random given A and W; saturated GLMs | `ate_upper` | upper omitted-variable bound on the ATE, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.0015 to 0.0021 | 0.9469 | 0.9849 | pass |
| part G law, outcome missing at random given A and W; saturated GLMs | `ey1_lower` | lower omitted-variable bound on the arm-1 mean, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.0011 to 0.0017 | 0.9494 | 0.9851 | pass |
| part G law, outcome missing at random given A and W; saturated GLMs | `ey1_upper` | upper omitted-variable bound on the arm-1 mean, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.000687 to 0.0019 | 0.9481 | 1.0029 | pass |
| part G law with a binary intermediate Z; saturated GLMs | `cde_z0_lower` | lower omitted-variable bound on the controlled direct effect at Z = 0, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.0012 to 0.0031 | 0.9563 | 1.0010 | pass |
| part G law with a binary intermediate Z; saturated GLMs | `cde_z0_upper` | upper omitted-variable bound on the controlled direct effect at Z = 0, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.000929 to 0.0031 | 0.9575 | 1.0037 | pass |
| part G law with a binary intermediate Z; saturated GLMs | `cde_z1_lower` | lower omitted-variable bound on the controlled direct effect at Z = 1, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.0047 to 0.000362 | 0.9475 | 0.9870 | pass |
| part G law with a binary intermediate Z; saturated GLMs | `cde_z1_upper` | upper omitted-variable bound on the controlled direct effect at Z = 1, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.000305 to 0.0047 | 0.9331 | 0.9592 | pass |
| part G law, complete data, three regimes; saturated GLMs | `coin_lower` | lower omitted-variable bound on the mean under the stochastic regime coin, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.000770 to 0.000945 | 0.9550 | 1.0209 | pass |
| part G law, complete data, three regimes; saturated GLMs | `coin_upper` | upper omitted-variable bound on the mean under the stochastic regime coin, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.000724 to 0.000903 | 0.9575 | 1.0334 | pass |
| part G law, complete data, three regimes; saturated GLMs | `coin_vs_always_lower` | lower omitted-variable bound on the contrast of the regime coin with always treat, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.000476 to 0.000386 | 0.9500 | 1.0017 | pass |
| part G law, complete data, three regimes; saturated GLMs | `coin_vs_always_upper` | upper omitted-variable bound on the contrast of the regime coin with always treat, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.000574 to 0.000367 | 0.9537 | 0.9903 | pass |
| part G law, complete data, linear MSM with modifier W2; saturated GLMs | `a_w2_lower` | lower omitted-variable bound on the treatment-by-W2 coefficient of the linear MSM with modifier W2, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.0070 to 0.0017 | 0.9356 | 0.9652 | pass |
| part G law, complete data, linear MSM with modifier W2; saturated GLMs | `a_w2_upper` | upper omitted-variable bound on the treatment-by-W2 coefficient of the linear MSM with modifier W2, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.0062 to 0.0026 | 0.9406 | 0.9762 | pass |
| part G law, complete data, linear MSM with modifier W2; saturated GLMs | `w2_lower` | lower omitted-variable bound on the W2 coefficient of the linear MSM with modifier W2, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.0013 to 0.0035 | 0.9394 | 0.9567 | pass |
| part G law, complete data, linear MSM with modifier W2; saturated GLMs | `w2_upper` | upper omitted-variable bound on the W2 coefficient of the linear MSM with modifier W2, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.0018 to 0.0027 | 0.9344 | 0.9471 | pass |
| `tests.discrete_law_shift` on its four dose atoms; saturated GLMs | `plus1_lower` | lower omitted-variable bound on the mean under the shift +1 on the dose atoms, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.000588 to 0.0012 | 0.9463 | 1.0197 | pass |
| `tests.discrete_law_shift` on its four dose atoms; saturated GLMs | `plus1_upper` | upper omitted-variable bound on the mean under the shift +1 on the dose atoms, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.000643 to 0.000986 | 0.9606 | 1.0254 | pass |
| `tests.discrete_law_shift` on its four dose atoms; saturated GLMs | `plus1_vs_natural_lower` | lower omitted-variable bound on the contrast of the shift +1 with the natural course, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | -0.000652 to 0.000450 | 0.9469 | 1.0109 | pass |
| `tests.discrete_law_shift` on its four dose atoms; saturated GLMs | `plus1_vs_natural_upper` | upper omitted-variable bound on the contrast of the shift +1 with the natural course, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` omitted-variable bound limits (X82 part G) | 0.000102 to 0.0012 | 0.9469 | 1.0026 | pass |
<!-- /generated -->

## Theory properties

Each scenario's cells read the same 4,000 draws, and one fit per draw gives every row. A positive
cell must put its SE-ratio interval inside the calibration band and its coverage interval inside
the coverage band. Each row also has an `inflated_se_control`, which multiplies the reported
standard error by 1.5. Its SE-ratio interval must rise above the band. The
`response_mask_necessity` family pairs each O1 row with a control whose $\sigma^2$ is the mean over
the observed rows only. The control's bias must leave the margin, and the pair must move by at
least 0.25 positive-arm standard deviations.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `interval_calibration` | `O1_ate_lower__correctly_specified` | positive | lower omitted-variable bound on the ATE, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9377 to 0.9562, SE ratio 0.9656 to 1.0251 | pass |
| `interval_calibration` | `O1_ate_lower__inflated_se_control` | control | lower omitted-variable bound on the ATE, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9930 to 0.9983, SE ratio 1.4493 to 1.5379 | pass |
| `interval_calibration` | `O1_ate_upper__correctly_specified` | positive | upper omitted-variable bound on the ATE, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9345 to 0.9534, SE ratio 0.9674 to 1.0262 | pass |
| `interval_calibration` | `O1_ate_upper__inflated_se_control` | control | upper omitted-variable bound on the ATE, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9930 to 0.9983, SE ratio 1.4516 to 1.5396 | pass |
| `interval_calibration` | `O1_ey1_lower__correctly_specified` | positive | lower omitted-variable bound on the arm-1 mean, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9369 to 0.9555, SE ratio 0.9551 to 1.0127 | pass |
| `interval_calibration` | `O1_ey1_lower__inflated_se_control` | control | lower omitted-variable bound on the arm-1 mean, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9910 to 0.9972, SE ratio 1.4334 to 1.5187 | pass |
| `interval_calibration` | `O1_ey1_upper__correctly_specified` | positive | upper omitted-variable bound on the arm-1 mean, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9348 to 0.9536, SE ratio 0.9610 to 1.0176 | pass |
| `interval_calibration` | `O1_ey1_upper__inflated_se_control` | control | upper omitted-variable bound on the arm-1 mean, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9923 to 0.9979, SE ratio 1.4399 to 1.5266 | pass |
| `interval_calibration` | `O2_cde_z0_lower__correctly_specified` | positive | lower omitted-variable bound on the controlled direct effect at Z = 0, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9453 to 0.9626, SE ratio 0.9901 to 1.0489 | pass |
| `interval_calibration` | `O2_cde_z0_lower__inflated_se_control` | control | lower omitted-variable bound on the controlled direct effect at Z = 0, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9923 to 0.9979, SE ratio 1.4831 to 1.5746 | pass |
| `interval_calibration` | `O2_cde_z0_upper__correctly_specified` | positive | upper omitted-variable bound on the controlled direct effect at Z = 0, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9470 to 0.9639, SE ratio 0.9883 to 1.0478 | pass |
| `interval_calibration` | `O2_cde_z0_upper__inflated_se_control` | control | upper omitted-variable bound on the controlled direct effect at Z = 0, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9920 to 0.9978, SE ratio 1.4829 to 1.5698 | pass |
| `interval_calibration` | `O2_cde_z1_lower__correctly_specified` | positive | lower omitted-variable bound on the controlled direct effect at Z = 1, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9337 to 0.9527, SE ratio 0.9619 to 1.0187 | pass |
| `interval_calibration` | `O2_cde_z1_lower__inflated_se_control` | control | lower omitted-variable bound on the controlled direct effect at Z = 1, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9943 to 0.9989, SE ratio 1.4406 to 1.5272 | pass |
| `interval_calibration` | `O2_cde_z1_upper__correctly_specified` | positive | upper omitted-variable bound on the controlled direct effect at Z = 1, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9238 to 0.9442, SE ratio 0.9333 to 0.9927 | pass |
| `interval_calibration` | `O2_cde_z1_upper__inflated_se_control` | control | upper omitted-variable bound on the controlled direct effect at Z = 1, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9888 to 0.9959, SE ratio 1.3985 to 1.4885 | pass |
| `interval_calibration` | `O3_coin_lower__correctly_specified` | positive | lower omitted-variable bound on the mean under the stochastic regime coin, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9386 to 0.9569, SE ratio 0.9692 to 1.0256 | pass |
| `interval_calibration` | `O3_coin_lower__inflated_se_control` | control | lower omitted-variable bound on the mean under the stochastic regime coin, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9936 to 0.9986, SE ratio 1.4533 to 1.5397 | pass |
| `interval_calibration` | `O3_coin_upper__correctly_specified` | positive | upper omitted-variable bound on the mean under the stochastic regime coin, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9383 to 0.9566, SE ratio 0.9606 to 1.0169 | pass |
| `interval_calibration` | `O3_coin_upper__inflated_se_control` | control | upper omitted-variable bound on the mean under the stochastic regime coin, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9936 to 0.9986, SE ratio 1.4418 to 1.5242 | pass |
| `interval_calibration` | `O3_coin_vs_always_lower__correctly_specified` | positive | lower omitted-variable bound on the contrast of the regime coin with always treat, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9367 to 0.9553, SE ratio 0.9640 to 1.0189 | pass |
| `interval_calibration` | `O3_coin_vs_always_lower__inflated_se_control` | control | lower omitted-variable bound on the contrast of the regime coin with always treat, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9947 to 0.9991, SE ratio 1.4448 to 1.5314 | pass |
| `interval_calibration` | `O3_coin_vs_always_upper__correctly_specified` | positive | upper omitted-variable bound on the contrast of the regime coin with always treat, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9372 to 0.9557, SE ratio 0.9672 to 1.0241 | pass |
| `interval_calibration` | `O3_coin_vs_always_upper__inflated_se_control` | control | upper omitted-variable bound on the contrast of the regime coin with always treat, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9950 to 0.9992, SE ratio 1.4502 to 1.5346 | pass |
| `interval_calibration` | `O4_a_w2_lower__correctly_specified` | positive | lower omitted-variable bound on the treatment-by-W2 coefficient of the linear MSM with modifier W2, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9377 to 0.9562, SE ratio 0.9580 to 1.0174 | pass |
| `interval_calibration` | `O4_a_w2_lower__inflated_se_control` | control | lower omitted-variable bound on the treatment-by-W2 coefficient of the linear MSM with modifier W2, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9930 to 0.9983, SE ratio 1.4371 to 1.5266 | pass |
| `interval_calibration` | `O4_a_w2_upper__correctly_specified` | positive | upper omitted-variable bound on the treatment-by-W2 coefficient of the linear MSM with modifier W2, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9407 to 0.9587, SE ratio 0.9699 to 1.0268 | pass |
| `interval_calibration` | `O4_a_w2_upper__inflated_se_control` | control | upper omitted-variable bound on the treatment-by-W2 coefficient of the linear MSM with modifier W2, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9923 to 0.9979, SE ratio 1.4549 to 1.5413 | pass |
| `interval_calibration` | `O4_w2_lower__correctly_specified` | positive | lower omitted-variable bound on the W2 coefficient of the linear MSM with modifier W2, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9386 to 0.9569, SE ratio 0.9740 to 1.0324 | pass |
| `interval_calibration` | `O4_w2_lower__inflated_se_control` | control | lower omitted-variable bound on the W2 coefficient of the linear MSM with modifier W2, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9936 to 0.9986, SE ratio 1.4604 to 1.5473 | pass |
| `interval_calibration` | `O4_w2_upper__correctly_specified` | positive | upper omitted-variable bound on the W2 coefficient of the linear MSM with modifier W2, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9402 to 0.9582, SE ratio 0.9729 to 1.0303 | pass |
| `interval_calibration` | `O4_w2_upper__inflated_se_control` | control | upper omitted-variable bound on the W2 coefficient of the linear MSM with modifier W2, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9950 to 0.9992, SE ratio 1.4610 to 1.5461 | pass |
| `interval_calibration` | `O5_plus1_lower__correctly_specified` | positive | lower omitted-variable bound on the mean under the shift +1 on the dose atoms, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9467 to 0.9637, SE ratio 0.9771 to 1.0347 | pass |
| `interval_calibration` | `O5_plus1_lower__inflated_se_control` | control | lower omitted-variable bound on the mean under the shift +1 on the dose atoms, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9930 to 0.9983, SE ratio 1.4656 to 1.5539 | pass |
| `interval_calibration` | `O5_plus1_upper__correctly_specified` | positive | upper omitted-variable bound on the mean under the shift +1 on the dose atoms, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9440 to 0.9614, SE ratio 0.9824 to 1.0399 | pass |
| `interval_calibration` | `O5_plus1_upper__inflated_se_control` | control | upper omitted-variable bound on the mean under the shift +1 on the dose atoms, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9943 to 0.9989, SE ratio 1.4721 to 1.5586 | pass |
| `interval_calibration` | `O5_plus1_vs_natural_lower__correctly_specified` | positive | lower omitted-variable bound on the contrast of the shift +1 with the natural course, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9434 to 0.9610, SE ratio 0.9769 to 1.0343 | pass |
| `interval_calibration` | `O5_plus1_vs_natural_lower__inflated_se_control` | control | lower omitted-variable bound on the contrast of the shift +1 with the natural course, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9943 to 0.9989, SE ratio 1.4645 to 1.5524 | pass |
| `interval_calibration` | `O5_plus1_vs_natural_upper__correctly_specified` | positive | upper omitted-variable bound on the contrast of the shift +1 with the natural course, at cf_y 0.3, cf_d 0.2, rho 1: every nuisance is correctly specified, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9432 to 0.9607, SE ratio 0.9915 to 1.0505 | pass |
| `interval_calibration` | `O5_plus1_vs_natural_upper__inflated_se_control` | control | upper omitted-variable bound on the contrast of the shift +1 with the natural course, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9950 to 0.9992, SE ratio 1.4873 to 1.5742 | pass |
| `response_mask_necessity` | `O1_ate_lower__masked` | positive | lower omitted-variable bound on the ATE, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1: the package bound, whose sigma^2 is the masked mean over all rows | bias interval inside the equivalence margin | bias -0.0017 to 0.000708, margin 0.0073 | pass |
| `response_mask_necessity` | `O1_ate_lower__unmasked_sigma2` | control | lower omitted-variable bound on the ATE, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1: sigma^2 read as the mean over the observed rows only | bias interval must fall entirely outside the margin | bias -0.0468 to -0.0444, margin 0.0074 | pass |
| `response_mask_necessity` | `O1_ate_upper__masked` | positive | upper omitted-variable bound on the ATE, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1: the package bound, whose sigma^2 is the masked mean over all rows | bias interval inside the equivalence margin | bias -0.0014 to 0.000809, margin 0.0068 | pass |
| `response_mask_necessity` | `O1_ate_upper__unmasked_sigma2` | control | upper omitted-variable bound on the ATE, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1: sigma^2 read as the mean over the observed rows only | bias interval must fall entirely outside the margin | bias 0.0437 to 0.0459, margin 0.0068 | pass |
| `response_mask_necessity` | `O1_ey1_lower__masked` | positive | lower omitted-variable bound on the arm-1 mean, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1: the package bound, whose sigma^2 is the masked mean over all rows | bias interval inside the equivalence margin | bias -0.000999 to 0.000776, margin 0.0054 | pass |
| `response_mask_necessity` | `O1_ey1_lower__unmasked_sigma2` | control | lower omitted-variable bound on the arm-1 mean, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1: sigma^2 read as the mean over the observed rows only | bias interval must fall entirely outside the margin | bias -0.0338 to -0.0320, margin 0.0055 | pass |
| `response_mask_necessity` | `O1_ey1_upper__masked` | positive | upper omitted-variable bound on the arm-1 mean, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1: the package bound, whose sigma^2 is the masked mean over all rows | bias interval inside the equivalence margin | bias -0.000614 to 0.0011, margin 0.0051 | pass |
| `response_mask_necessity` | `O1_ey1_upper__unmasked_sigma2` | control | upper omitted-variable bound on the arm-1 mean, outcome missing at random, at cf_y 0.3, cf_d 0.2, rho 1: sigma^2 read as the mean over the observed rows only | bias interval must fall entirely outside the margin | bias 0.0322 to 0.0338, margin 0.0052 | pass |
<!-- /generated -->

## Result

Every primary test and every property cell passed. The registry gains one `ovb_limit` row for
each rule: `response`, `intermediate`, `regime`, `msm` and `shift`. Each row covers the measured
configuration only, as the table below states.

| rule | covered configuration |
| --- | --- |
| `response` | `ate` or `ey1`, binary outcome, two arms |
| `intermediate` | the `ate` at a level of `Z`, measured at `Z = 0`, binary outcome, two arms |
| `regime` | `ey_regime[coin]` or `ate_regime[coin vs always]`: the level of a regime that gives arm 1 to every row with probability 0.7, or its difference from always giving arm 1, binary outcome |
| `msm` | `msm[W2]` or `msm[a:W2]` of a linear working model with one modifier and its interactions, the identity link and no projection weights, binary outcome |
| `shift` | `ey_policy[+1]` or `ate_policy[+1 vs natural course]`: the level of a shift by 1 capped at a dose of 3, or its difference from the natural course, a dose on declared atoms, with the density route (`ratio=None` or `"density"`) |

Every row also requires in-sample TMLE, the saturated logistic learner above for every nuisance,
influence-curve inference, no declared mechanism, no repeats, unweighted rows, targeting no looser
than the default, $n \ge 2000$, at most 0.001 adjustment columns per row, a square of those columns
over $n$ of at most 0.002, a square of the columns of any nuisance model over $n$ of at most 0.0125
(0.0405 for O2 and O5), a smallest event count of
250 (O1, O2) or 325 (O3, O4), and a bias multiplier $|\rho|\sqrt{c_y c_d/(1 - c_d)}$ of at most the
cells' 0.274.

For `shift`, the count is that of the outcome model and of the dose density. The dose's declared atoms
count as arms, and every recorded dose must be one of them. The row needs the density route, with `ratio="density"` or `density_bins`: a classifier
of the dose ratio has no count and is outside the row.

The cells read each end plus or minus 1.96 standard errors, so each limit is a one-sided 97.5%
limit. The gate judged the two limits of an end together, not each side. The package default is a
one-sided 95% limit, which this study did not measure. [Omitted-variable bound limits at the default
level](ovb-limit-default-level.md) measured the package's own limits at both levels, one side at a
time, and the rows cover both.

The `intermediate` row does not cite the passing cells at `Z = 1`. The arm-count floor came after
this run and marks the interval of that estimate experimental on nearly every draw of this law
(`sparse_arm_plugin`), so its limits stay descriptive here.
`tests/unit/test_sensitivity_limit_coverage_registry.py` checks a fresh draw. The row does not key
the level of `Z`, so it also licenses the limits at `Z = 1` of a fit whose arms clear the floor.
[On this law such draws are rare, and under the
stronger confounder their limits cover too little](ovb-limit-default-level.md#held-level-one-of-the-cde).

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1600 | primary replications |
| `n` | 2000 | observations per primary replication |
| `independent_tests_total` | 20 | bound-end tests against truth |
| `independent_tests_passed` | 20 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 48 | repeated-sampling property cells |
| `property_cells_passed` | 48 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0768 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9331 | lowest measured primary-study coverage |
| `min_coverage_ci_lower` | 0.9154 | lowest exact 99% primary coverage endpoint |
| `min_se_ratio_ci_lower` | 0.9057 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.0843 | highest bootstrap primary SE-ratio endpoint |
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
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit. A control must rise above it |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:type_i_ceiling` | 0.1000 | largest size a one-sided type-I bound may establish |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power control must clear |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:response_mask_displacement` | 0.2500 | minimum displacement of the observed-rows sigma^2 control |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 16 | the same bound, in primary replications |

## Limitations

| limitation | what it means for use |
| --- | --- |
| There is no cross-implementation evidence | No maintained implementation computes these bounds |
| One law, size, strength and learner per rule | A fit outside the covered configuration prints the descriptive sentence and names the covered one |
| Single-feature rules only | A combined rule such as `response+regime` stays descriptive |
| The scope names the measured targets | Another regime, another working model or term, or another shift is outside the row, even under a measured name. So is a measured regime or shift under another name, because the row also holds the parameter's name |
| The settings that the cells ran | The cells ran `g_bounds=(0.01, 0.99)`, which the rows cover beside the automatic bounds. Another declared bound, one-step targeting, a linear fluctuation or a classifier density ratio stays descriptive |
| The MSM Gram term has no study control | Removing it moves the limit SE by at most 4% up to $n = 40000$, so no SE-ratio control can see it. The Gateaux unit test in `tests/unit/test_omitted_variable_axes.py` is its witness |
| `stratum`, `missing_treatment` and `repeats` have no cell | Those limits stay descriptive |

## Reproduction

The [fixture README](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/ovb_limit_coverage/README.md)
gives the regeneration command. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/ovb_limit_coverage/manifest.json)
records the seeds, margins, exact estimator configuration, source hashes, and result hashes.
`cells.csv` records the fit configuration of each row.

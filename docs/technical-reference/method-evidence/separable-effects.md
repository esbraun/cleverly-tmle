# Separable effects hazard longitudinal TMLE

**Recorded before** the range-logit, MOVER and skew-t interval scales. The committed intervals are
symmetric Wald intervals, while the estimator now forms them on the scale that fits each estimate.
Recomputing the committed bounded level intervals on the range-logit scale turns no passing
coverage-gated verdict red. A MOVER contrast interval is built from those level intervals and is
asymptotically the Wald interval, and the skew-t interval uses a t quantile and a skew term of
order 1/n, so the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.
X334 adjusts intervals for differences between means that share observations or have correlation above .3. Contrast limits, standard errors and coverage can change. For one treatment decision the variance adjustment is unchanged by the flag. The earlier review found no reversal of a standard error verdict.

This study validates `LTMLE(survival_model="hazard", targeting="one_step")` in
`cleverly.longitudinal` with `Separable` regimens beside static arms: the risk of relapse and of
death when the part of the treatment acting on relapse and the part acting on death take
different levels. Stensrud, Young, Didelez, Robins and Hernán (2022) define the estimand and
identify it by their formula (8), with censoring by (10), counting death first within a time
step. The fit targets the death hazard and the relapse hazard among the death-free apart, with
one coefficient per factor and target. The [separable effects](../longitudinal-tmle.md#separable-effects)
section states the estimator, its conditions and its exact-law checks.

No separable-effects TMLE implementation was located, so
no canonical implementation is compared. The study rests on exact truths and on
repeated-sampling properties.

## What was fitted

| scenario | law, engine and estimands | folds |
| --- | --- | --- |
| `in_sample` | a binary baseline covariate, a three-level treatment held over three nodes, censoring, death and relapse. Hazard `LTMLE` with the one-step factor-wise targeting; the risk of each cause at $t = 1, 2, 3$ under `a0`, `a1`, `sep10` and `sep01`, and the contrasts against `a0` | one |
| `cross_fitted` | the same law, engine and estimands. The initial hazards come from the other fold, so the targeting starts away from the truth | two |

`sep10` sets the relapse component to 1 and the death component to 0, and `sep01` the reverse.
The contrast `sep10` against `a0` is the separable direct effect on relapse. The contrast `sep10`
against `a0` for death at $t = 1$ is zero on every sample and is not reported, so each scenario
reports 41 parameters.

The law is in `tests/studies/separable_effects_law.py`, built on
`tests/discrete_law_point_survival.py`. Each truth is identification (8) written as quotients of
cell masses, and each efficiency bound is the exact efficient influence curve, a complex-step
Gateaux derivative. Every nuisance is a saturated cell mean, the nonparametric model on this
support. The cumulative bounds, 0.001, never bind on this law.

In 0.7% of the cross-fitted fits (66 of 9,200) the targeting stopped short of its tolerance,
$10^{-10}$, and warned. In 64 of them a fold's cell held no event of a cause (or only such
events), so that cell's score is solved only at a hazard of zero (or one), outside the bound set
by `alpha` (`cell_separated`), at relative scores of at most $2.3 \times 10^{-5}$. The other two
stopped at $1.2$ and $1.4 \times 10^{-10}$ (`newton_stalled`), as did one calibration fit at
$2.4 \times 10^{-10}$. The declared readings in `regenerate.py` name such fits defect suspects;
after the run, `tests/studies/separable_effects_stalls.py` found each one's remaining score in
two directions where the Jacobian of the scores is singular to rounding, and a root within the
tolerance along them that moves no estimate by more than 0.0015 standard errors, so the three
were kept. The study keeps every fit that stops short, as the shipped fit returns them, and
`convergence.csv` records every fit; no in-sample fit stopped short.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `ate_regimen[a1 vs a0, death @ t=1]` | difference in the risk of death by t = 1 between treatment and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000061 to 0.000594 | 0.9537 | 1.0129 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `ate_regimen[a1 vs a0, death @ t=2]` | difference in the risk of death by t = 2 between treatment and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000084 to 0.000675 | 0.9500 | 1.0120 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `ate_regimen[a1 vs a0, death @ t=3]` | difference in the risk of death by t = 3 between treatment and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000080 to 0.000751 | 0.9532 | 1.0145 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `ate_regimen[a1 vs a0, relapse @ t=1]` | difference in the risk of relapse by t = 1 between treatment and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000340 to 0.000306 | 0.9496 | 1.0092 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `ate_regimen[a1 vs a0, relapse @ t=2]` | difference in the risk of relapse by t = 2 between treatment and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000585 to 0.000179 | 0.9525 | 1.0154 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `ate_regimen[a1 vs a0, relapse @ t=3]` | difference in the risk of relapse by t = 3 between treatment and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000754 to 0.000093 | 0.9510 | 1.0223 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `ate_regimen[sep01 vs a0, death @ t=1]` | difference in the risk of death by t = 1 between the death component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000061 to 0.000594 | 0.9537 | 1.0129 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `ate_regimen[sep01 vs a0, death @ t=2]` | difference in the risk of death by t = 2 between the death component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000021 to 0.000714 | 0.9512 | 1.0096 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `ate_regimen[sep01 vs a0, death @ t=3]` | difference in the risk of death by t = 3 between the death component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000051 to 0.000700 | 0.9507 | 1.0133 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `ate_regimen[sep01 vs a0, relapse @ t=1]` | difference in the risk of relapse by t = 1 between the death component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000282 to 0.000067 | 0.9520 | 1.0045 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `ate_regimen[sep01 vs a0, relapse @ t=2]` | difference in the risk of relapse by t = 2 between the death component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000531 to 0.000022 | 0.9522 | 1.0106 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `ate_regimen[sep01 vs a0, relapse @ t=3]` | difference in the risk of relapse by t = 3 between the death component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000608 to 0.000054 | 0.9508 | 1.0123 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `ate_regimen[sep10 vs a0, death @ t=2]` | difference in the risk of death by t = 2 between the relapse component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000175 to 0.000063 | 0.9509 | 0.9951 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `ate_regimen[sep10 vs a0, death @ t=3]` | difference in the risk of death by t = 3 between the relapse component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000195 to 0.000205 | 0.9546 | 1.0154 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `ate_regimen[sep10 vs a0, relapse @ t=1]` | difference in the risk of relapse by t = 1 between the relapse component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000226 to 0.000427 | 0.9507 | 1.0077 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `ate_regimen[sep10 vs a0, relapse @ t=2]` | difference in the risk of relapse by t = 2 between the relapse component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000340 to 0.000359 | 0.9527 | 1.0057 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `ate_regimen[sep10 vs a0, relapse @ t=3]` | difference in the risk of relapse by t = 3 between the relapse component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000320 to 0.000306 | 0.9530 | 1.0125 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[a0, death @ t=1]` | risk of death by t = 1 under no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000340 to 0.000079 | 0.9534 | 1.0137 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[a0, death @ t=2]` | risk of death by t = 2 under no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000400 to 0.000105 | 0.9510 | 1.0014 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[a0, death @ t=3]` | risk of death by t = 3 under no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000383 to 0.000162 | 0.9518 | 1.0085 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[a0, relapse @ t=1]` | risk of relapse by t = 1 under no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000231 to 0.000213 | 0.9525 | 1.0032 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[a0, relapse @ t=2]` | risk of relapse by t = 2 under no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000174 to 0.000351 | 0.9529 | 1.0128 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[a0, relapse @ t=3]` | risk of relapse by t = 3 under no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000259 to 0.000297 | 0.9495 | 1.0128 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[a1, death @ t=1]` | risk of death by t = 1 under treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000117 to 0.000389 | 0.9510 | 1.0067 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[a1, death @ t=2]` | risk of death by t = 2 under treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000140 to 0.000435 | 0.9513 | 1.0074 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[a1, death @ t=3]` | risk of death by t = 3 under treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000093 to 0.000542 | 0.9509 | 1.0064 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[a1, relapse @ t=1]` | risk of relapse by t = 1 under treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000262 to 0.000210 | 0.9516 | 1.0084 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[a1, relapse @ t=2]` | risk of relapse by t = 2 under treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000396 to 0.000167 | 0.9499 | 1.0042 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[a1, relapse @ t=3]` | risk of relapse by t = 3 under treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000636 to 0.000014 | 0.9538 | 1.0127 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[sep01, death @ t=1]` | risk of death by t = 1 under the death component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000117 to 0.000389 | 0.9510 | 1.0067 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[sep01, death @ t=2]` | risk of death by t = 2 under the death component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000080 to 0.000477 | 0.9526 | 1.0013 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[sep01, death @ t=3]` | risk of death by t = 3 under the death component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000068 to 0.000496 | 0.9513 | 1.0015 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[sep01, relapse @ t=1]` | risk of relapse by t = 1 under the death component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000322 to 0.000090 | 0.9532 | 1.0089 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[sep01, relapse @ t=2]` | risk of relapse by t = 2 under the death component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000421 to 0.000088 | 0.9525 | 1.0086 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[sep01, relapse @ t=3]` | risk of relapse by t = 3 under the death component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000539 to 0.000023 | 0.9512 | 1.0041 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[sep10, death @ t=1]` | risk of death by t = 1 under the relapse component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000340 to 0.000079 | 0.9534 | 1.0137 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[sep10, death @ t=2]` | risk of death by t = 2 under the relapse component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000473 to 0.000066 | 0.9514 | 1.0046 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[sep10, death @ t=3]` | risk of death by t = 3 under the relapse component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000437 to 0.000227 | 0.9493 | 1.0124 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[sep10, relapse @ t=1]` | risk of relapse by t = 1 under the relapse component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000179 to 0.000363 | 0.9515 | 1.0041 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[sep10, relapse @ t=2]` | risk of relapse by t = 2 under the relapse component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000219 to 0.000414 | 0.9488 | 0.9962 | pass |
| the same law and fit with two outer folds, so the targeting starts away from the truth, n = 16,000 | `cif_regimen[sep10, relapse @ t=3]` | risk of relapse by t = 3 under the relapse component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000328 to 0.000352 | 0.9512 | 1.0074 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `ate_regimen[a1 vs a0, death @ t=1]` | difference in the risk of death by t = 1 between treatment and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000344 to 0.000317 | 0.9500 | 1.0010 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `ate_regimen[a1 vs a0, death @ t=2]` | difference in the risk of death by t = 2 between treatment and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000305 to 0.000461 | 0.9484 | 1.0010 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `ate_regimen[a1 vs a0, death @ t=3]` | difference in the risk of death by t = 3 between treatment and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000307 to 0.000530 | 0.9508 | 1.0018 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `ate_regimen[a1 vs a0, relapse @ t=1]` | difference in the risk of relapse by t = 1 between treatment and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000409 to 0.000235 | 0.9520 | 1.0099 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `ate_regimen[a1 vs a0, relapse @ t=2]` | difference in the risk of relapse by t = 2 between treatment and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000448 to 0.000325 | 0.9498 | 1.0014 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `ate_regimen[a1 vs a0, relapse @ t=3]` | difference in the risk of relapse by t = 3 between treatment and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000573 to 0.000282 | 0.9516 | 1.0030 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `ate_regimen[sep01 vs a0, death @ t=1]` | difference in the risk of death by t = 1 between the death component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000344 to 0.000317 | 0.9500 | 1.0010 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `ate_regimen[sep01 vs a0, death @ t=2]` | difference in the risk of death by t = 2 between the death component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000272 to 0.000466 | 0.9498 | 1.0018 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `ate_regimen[sep01 vs a0, death @ t=3]` | difference in the risk of death by t = 3 between the death component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000272 to 0.000484 | 0.9480 | 1.0001 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `ate_regimen[sep01 vs a0, relapse @ t=1]` | difference in the risk of relapse by t = 1 between the death component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000193 to 0.000153 | 0.9547 | 1.0117 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `ate_regimen[sep01 vs a0, relapse @ t=2]` | difference in the risk of relapse by t = 2 between the death component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000308 to 0.000247 | 0.9504 | 1.0018 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `ate_regimen[sep01 vs a0, relapse @ t=3]` | difference in the risk of relapse by t = 3 between the death component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000422 to 0.000244 | 0.9502 | 1.0006 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `ate_regimen[sep10 vs a0, death @ t=2]` | difference in the risk of death by t = 2 between the relapse component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000112 to 0.000126 | 0.9480 | 0.9884 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `ate_regimen[sep10 vs a0, death @ t=3]` | difference in the risk of death by t = 3 between the relapse component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000149 to 0.000255 | 0.9466 | 0.9890 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `ate_regimen[sep10 vs a0, relapse @ t=1]` | difference in the risk of relapse by t = 1 between the relapse component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000470 to 0.000186 | 0.9495 | 1.0012 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `ate_regimen[sep10 vs a0, relapse @ t=2]` | difference in the risk of relapse by t = 2 between the relapse component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000408 to 0.000294 | 0.9461 | 0.9972 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `ate_regimen[sep10 vs a0, relapse @ t=3]` | difference in the risk of relapse by t = 3 between the relapse component of treatment alone and no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000431 to 0.000193 | 0.9500 | 0.9951 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[a0, death @ t=1]` | risk of death by t = 1 under no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000249 to 0.000180 | 0.9451 | 0.9886 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[a0, death @ t=2]` | risk of death by t = 2 under no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000451 to 0.000054 | 0.9470 | 1.0004 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[a0, death @ t=3]` | risk of death by t = 3 under no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000476 to 0.000072 | 0.9488 | 0.9978 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[a0, relapse @ t=1]` | risk of relapse by t = 1 under no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000145 to 0.000298 | 0.9504 | 1.0042 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[a0, relapse @ t=2]` | risk of relapse by t = 2 under no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000143 to 0.000390 | 0.9475 | 0.9954 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[a0, relapse @ t=3]` | risk of relapse by t = 3 under no treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000114 to 0.000443 | 0.9487 | 1.0028 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[a1, death @ t=1]` | risk of death by t = 1 under treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000299 to 0.000203 | 0.9508 | 1.0132 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[a1, death @ t=2]` | risk of death by t = 2 under treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000410 to 0.000168 | 0.9495 | 1.0017 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[a1, death @ t=3]` | risk of death by t = 3 under treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000406 to 0.000226 | 0.9523 | 1.0052 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[a1, relapse @ t=1]` | risk of relapse by t = 1 under treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000248 to 0.000227 | 0.9505 | 1.0000 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[a1, relapse @ t=2]` | risk of relapse by t = 2 under treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000219 to 0.000342 | 0.9483 | 1.0041 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[a1, relapse @ t=3]` | risk of relapse by t = 3 under treatment | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000305 to 0.000342 | 0.9523 | 1.0063 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[sep01, death @ t=1]` | risk of death by t = 1 under the death component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000299 to 0.000203 | 0.9508 | 1.0132 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[sep01, death @ t=2]` | risk of death by t = 2 under the death component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000380 to 0.000176 | 0.9510 | 1.0000 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[sep01, death @ t=3]` | risk of death by t = 3 under the death component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000377 to 0.000185 | 0.9496 | 0.9995 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[sep01, relapse @ t=1]` | risk of relapse by t = 1 under the death component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000151 to 0.000264 | 0.9475 | 0.9990 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[sep01, relapse @ t=2]` | risk of relapse by t = 2 under the death component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000165 to 0.000351 | 0.9493 | 0.9914 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[sep01, relapse @ t=3]` | risk of relapse by t = 3 under the death component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000205 to 0.000355 | 0.9502 | 0.9967 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[sep10, death @ t=1]` | risk of death by t = 1 under the relapse component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000249 to 0.000180 | 0.9451 | 0.9886 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[sep10, death @ t=2]` | risk of death by t = 2 under the relapse component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000463 to 0.000080 | 0.9483 | 0.9949 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[sep10, death @ t=3]` | risk of death by t = 3 under the relapse component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000485 to 0.000188 | 0.9492 | 0.9898 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[sep10, relapse @ t=1]` | risk of relapse by t = 1 under the relapse component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000339 to 0.000208 | 0.9485 | 0.9935 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[sep10, relapse @ t=2]` | risk of relapse by t = 2 under the relapse component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000249 to 0.000381 | 0.9484 | 0.9968 | pass |
| three-node law with a binary baseline covariate, a three-level baseline treatment held over time, censoring, death and relapse; hazard LTMLE with saturated cell means, one fold, n = 16,000 | `cif_regimen[sep10, relapse @ t=3]` | risk of relapse by t = 3 under the relapse component of treatment alone | `cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the death hazard and of the relapse hazard among the death-free | -0.000294 to 0.000385 | 0.9504 | 0.9948 | pass |
<!-- /generated -->

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `double_robustness` | `sep10_relapse_t3__both_hazards_wrong` | control | the separable-effects law, the risk of relapse by t = 3 with the part of the treatment acting on relapse at 1 and the part acting on death at 0, n = 16,000: both hazards shifted, with the mechanisms exact: no sufficient condition holds | bias interval must fall entirely outside the margin | bias 0.0352 to 0.0365, margin 0.0028, SE ratio 1.4380 | pass |
| `double_robustness` | `sep10_relapse_t3__competing_hazard_wrong` | positive | the separable-effects law, the risk of relapse by t = 3 with the part of the treatment acting on relapse at 1 and the part acting on death at 0, n = 16,000: the death hazard shifted on the logit scale at the level the target reads, with the relapse hazard and the mechanisms exact | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0010 to 0.000455, margin 0.0032, SE ratio 1.2562 | pass |
| `double_robustness` | `sep10_relapse_t3__event_hazard_wrong` | positive | the separable-effects law, the risk of relapse by t = 3 with the part of the treatment acting on relapse at 1 and the part acting on death at 0, n = 16,000: the relapse hazard among the death-free shifted on the logit scale at the level the target reads, with the death hazard and the treatment and censoring mechanisms exact, so the targeting step does the adjusting | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.000672 to 0.000862, margin 0.0033, SE ratio 0.9631 | pass |
| `double_robustness` | `sep10_relapse_t3__mechanism_wrong` | positive | the separable-effects law, the risk of relapse by t = 3 with the part of the treatment acting on relapse at 1 and the part acting on death at 0, n = 16,000: saturated hazards fitted out of fold and a treatment model that reads no covariate | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.000943 to 0.000532, margin 0.0032, SE ratio 0.9763 | pass |
| `interval_calibration` | `cross_fitted_sep01_death_t3__correctly_specified` | positive | the separable-effects law, the risk of death by t = 3 with the relapse component at 0 and the death component at 1, two outer folds, n = 16,000: every nuisance (both hazards, treatment and censoring) is a saturated cell mean with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9348 to 0.9529, SE ratio 0.9625 to 1.0191, empirical efficiency ratio 0.9869 to 1.0451, reported efficiency ratio 1.0052 to 1.0065 | pass |
| `interval_calibration` | `cross_fitted_sep01_death_t3__noise_control` | control | the separable-effects law, the risk of death by t = 3 with the relapse component at 0 and the death component at 1, two outer folds, n = 16,000: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8248 to 0.8535, SE ratio 0.6835 to 0.7234, empirical efficiency ratio 1.3905 to 1.4717, reported efficiency ratio 1.0051 to 1.0065 | pass |
| `interval_calibration` | `cross_fitted_sep01_death_t3__shrunken_se_control` | control | the separable-effects law, the risk of death by t = 3 with the relapse component at 0 and the death component at 1, two outer folds, n = 16,000: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8180 to 0.8472, SE ratio 0.6742 to 0.7134, empirical efficiency ratio 0.9869 to 1.0444, reported efficiency ratio 0.7036 to 0.7045 | pass |
| `interval_calibration` | `in_sample_sde_relapse_t3__correctly_specified` | positive | the separable-effects law, the separable direct effect on relapse by t = 3 (relapse component 1 and death component 0 against no treatment), one fold, n = 16,000: every nuisance (both hazards, treatment and censoring) is a saturated cell mean with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9431 to 0.9600, SE ratio 0.9715 to 1.0253, empirical efficiency ratio 0.9781 to 1.0322, reported efficiency ratio 1.0014 to 1.0039 | pass |
| `interval_calibration` | `in_sample_sde_relapse_t3__noise_control` | control | the separable-effects law, the separable direct effect on relapse by t = 3 (relapse component 1 and death component 0 against no treatment), one fold, n = 16,000: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8199 to 0.8489, SE ratio 0.6879 to 0.7264, empirical efficiency ratio 1.3803 to 1.4575, reported efficiency ratio 1.0014 to 1.0039 | pass |
| `interval_calibration` | `in_sample_sde_relapse_t3__shrunken_se_control` | control | the separable-effects law, the separable direct effect on relapse by t = 3 (relapse component 1 and death component 0 against no treatment), one fold, n = 16,000: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8140 to 0.8435, SE ratio 0.6802 to 0.7181, empirical efficiency ratio 0.9776 to 1.0322, reported efficiency ratio 0.7009 to 0.7027 | pass |
<!-- /generated -->

The robustness cells read `cif_regimen[sep10, relapse @ t=3]`. The first three run the
factor-wise engine on one target with the exact treatment and censoring mechanisms and the
sample's cell hazards shifted on the logit scale. `LTMLE` takes one hazard learner for both
causes, so one wrong factor cannot be declared through it, and the primary scenarios measure the
wiring. The target reads the death hazard at level 0 and the relapse hazard at level 1, so only
those shifts reach it. On the exact law each one-factor start sits 2.2 efficient standard errors
off the truth, so the targeting step does the adjusting.

With both hazards wrong the exact-law
limit sits 2.9 efficient standard errors off. The fourth cell runs the cross-fitted fit with a
treatment model that reads no covariate; in sample the saturated hazards already solve every
score, so it would witness nothing. The positive cells' reported standard errors are not claimed
calibrated: with one hazard wrong the influence curve is not the efficient one.

The calibration
cells read the exact efficient influence-curve spread against the band 0.90 to 1.10. The
`nonconverged_fits` column counts the fits that stopped short in each cell and decides no
verdict. `tests/studies/separable_effects_properties.py` declares every cell.

## Sizing

Every size was fixed before the run from the pilot in `tests/studies/separable_effects_pilot.py`,
on seed streams no declared cell reads. The primary replication count follows the shared rule of
`tests/studies/repeated_sizing.py` with one implementation; the cross-fitted scenario's lowest
pilot coverage, 0.924, set it. The calibration count is the smallest multiple of 400 whose
family-wise pass probability reaches the shared share, read from 8,000 pilot draws per cell. The
robustness count is the smallest at which each positive cell passes at its pilot's 80% upper
bias. The design test recomputes all three.

## Red-cell route

The study is gated, and no cell is red. The declared readings are in
`tests/canonical/separable_effects/regenerate.py`.

## Measured values and declared margins

Names beginning `margin:` are thresholds declared before the run. Names beginning `bound:` are
exact standard errors of the efficient influence curve at the primary n. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 9200 | primary replications |
| `n` | 16000 | observations per primary replication |
| `independent_tests_passed` | 82 | truth tests passing |
| `independent_tests_total` | 82 | truth tests reported |
| `property_cells_passed` | 10 | property cells passing |
| `property_cells_total` | 10 | property cells reported |
| `max_standardized_bias` | 0.0257 | largest primary standardized bias |
| `min_coverage` | 0.9451 | lowest primary coverage |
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
| `margin:subject_failures_allowed` | 92 | the same bound, in primary replications |
| `margin:efficiency_ratio_lower` | 0.9000 | exact-EIF ratio lower bound |
| `margin:efficiency_ratio_upper` | 1.1000 | exact-EIF ratio upper bound |
| `bound:ate_regimen[a1 vs a0, death @ t=1]_standard_error` | 0.0123 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:ate_regimen[a1 vs a0, death @ t=2]_standard_error` | 0.0143 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:ate_regimen[a1 vs a0, death @ t=3]_standard_error` | 0.0156 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:ate_regimen[a1 vs a0, relapse @ t=1]_standard_error` | 0.0121 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:ate_regimen[a1 vs a0, relapse @ t=2]_standard_error` | 0.0144 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:ate_regimen[a1 vs a0, relapse @ t=3]_standard_error` | 0.0160 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:ate_regimen[sep01 vs a0, death @ t=1]_standard_error` | 0.0123 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:ate_regimen[sep01 vs a0, death @ t=2]_standard_error` | 0.0138 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:ate_regimen[sep01 vs a0, death @ t=3]_standard_error` | 0.0141 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:ate_regimen[sep01 vs a0, relapse @ t=1]_standard_error` | 0.0065 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:ate_regimen[sep01 vs a0, relapse @ t=2]_standard_error` | 0.0104 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:ate_regimen[sep01 vs a0, relapse @ t=3]_standard_error` | 0.0124 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:ate_regimen[sep10 vs a0, death @ t=2]_standard_error` | 0.0044 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:ate_regimen[sep10 vs a0, death @ t=3]_standard_error` | 0.0074 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:ate_regimen[sep10 vs a0, relapse @ t=1]_standard_error` | 0.0122 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:ate_regimen[sep10 vs a0, relapse @ t=2]_standard_error` | 0.0130 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:ate_regimen[sep10 vs a0, relapse @ t=3]_standard_error` | 0.0115 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[a0, death @ t=1]_standard_error` | 0.0079 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[a0, death @ t=2]_standard_error` | 0.0094 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[a0, death @ t=3]_standard_error` | 0.0102 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[a0, relapse @ t=1]_standard_error` | 0.0083 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[a0, relapse @ t=2]_standard_error` | 0.0099 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[a0, relapse @ t=3]_standard_error` | 0.0104 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[a1, death @ t=1]_standard_error` | 0.0095 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[a1, death @ t=2]_standard_error` | 0.0108 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[a1, death @ t=3]_standard_error` | 0.0118 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[a1, relapse @ t=1]_standard_error` | 0.0088 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[a1, relapse @ t=2]_standard_error` | 0.0105 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[a1, relapse @ t=3]_standard_error` | 0.0121 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[sep01, death @ t=1]_standard_error` | 0.0095 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[sep01, death @ t=2]_standard_error` | 0.0103 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[sep01, death @ t=3]_standard_error` | 0.0105 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[sep01, relapse @ t=1]_standard_error` | 0.0077 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[sep01, relapse @ t=2]_standard_error` | 0.0095 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[sep01, relapse @ t=3]_standard_error` | 0.0104 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[sep10, death @ t=1]_standard_error` | 0.0079 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[sep10, death @ t=2]_standard_error` | 0.0101 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[sep10, death @ t=3]_standard_error` | 0.0124 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[sep10, relapse @ t=1]_standard_error` | 0.0101 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[sep10, relapse @ t=2]_standard_error` | 0.0117 | exact influence-curve standard error of this estimand at the primary n = 16,000 |
| `bound:cif_regimen[sep10, relapse @ t=3]_standard_error` | 0.0125 | exact influence-curve standard error of this estimand at the primary n = 16,000 |

## Limits

| limit | what it means for use |
| --- | --- |
| saturated cell means at every slot | the study does not test a flexible learner. The claim rests on the finite-dimensional class |
| one discrete law at n = 16,000 | smaller samples and other laws are not claimed |
| two causes and baseline covariates only | covariates after baseline are refused; more causes are not measured |
| treatment levels 0 and 1 of the three | a risk under level 2, a separable arm that uses it, and a difference that reads either are experimental ([targets](../longitudinal-tmle.md#which-estimates-a-support-row-covers)) |
| death counted first within a time step | the other order is a different estimand and is not measured |
| robustness cells on the engine with the exact mechanism | `LTMLE` with one wrong hazard learner is not measured |
| 0.7% of cross-fitted fits stop short of the tolerance, nearly all at a cell with no event of a cause | they warn and are kept; their coverage is part of every cross-fitted row |
| no comparator | no separable-effects TMLE implementation was located |
| no weights, clusters or missing outcomes | each is a separate composition and reads experimental |

In sample the study checked two static and two separable arms over 41 risks and contrasts. The
primary rows read coverage 0.945 to 0.955 over 9,200 draws. The separable direct effect's
calibration cell reads SE ratio 0.998 and coverage 0.952 over 4,400 draws. The robustness cells
measure the factor engine with the exact mechanism and one wrong hazard at a time.

A binary baseline covariate, a three-level baseline treatment held over three nodes, censoring,
and relapse and death listed in that order with death counted first. Horizons 1 to 3. A fit that
counts the first-listed cause first is not covered. Every nuisance is a saturated cell mean, n =
16,000, so a flexible learner, a continuous covariate and another n rest on the theory alone. Two
causes, baseline covariates only. No weights, clusters or comparator (none was located).

With two outer folds the calibration target was the death risk under the separable plan `sep01`
at visit 3. The primary rows read coverage 0.949 to 0.955 over 9,200 draws, and the calibration
cell reads SE ratio 0.990 and coverage 0.9443 over 4,400 draws. The analysis retained the 66
fits where targeting stopped short of tolerance.

## Reproduction

`tests/canonical/separable_effects/regenerate.py` regenerates the study. It runs no reference
process, because the study has no comparator.

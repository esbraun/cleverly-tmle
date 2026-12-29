# Path calibration of longitudinal hazards

**Recorded before** the row-block [`GLM`](../nuisance-learners.md) and the closed form of the hazard
walk's score scale (X137), which move numbers by rounding. Ten replicates on both versions are
bit-identical, so the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). A paired probe of 300 committed draws of each cell
that the screen marked, at both versions, moves a cell's mean estimate by at most 0.001 standard
errors, one estimate by 0.01, and a cell's average standard error by less than 0.01 percent, and
changes the coverage of no interval; the committed rows, shifted by the probe's changes, keep every
verdict, so the result stands.

This study validates the readings that `cleverly` prints about a longitudinal or continuous-time
longitudinal fit's own nuisance hazards, not any learner.
`cleverly.survival.diagnostics.censored_pit(result)` reads each clock (the event, the censoring
and, in continuous time, the visits) along each unit's observed path. It bins each path's censored
PIT interval into ten bins and tests the bin masses with a Wald test on unit sums.
`local_calibration(result)` is the per-step reading. It regresses each at-risk step's residual
$dN - \hat\lambda$ on the unit's full observed history on half of the units, with the default
regressor, and reads the other half's unit sums one-sided.
[Calibration of the fitted hazards](../longitudinal-tmle.md#calibration-of-the-fitted-hazards)
defines both readings and what they cannot show.

The study asks three questions of each reading and clock:

- Does it hold its 5% level when the hazard's model is correct, on the fitted hazards and on the
  true ones?
- Does the per-step reading reject a hazard that omits a covariate measured after baseline?
- Does the global reading reject a wrong functional form or a covariate effect that changes over
  time?

**No canonical implementation is compared.** No maintained package computes these readings. This
is Python property evidence only: the zero-row equivalence artifact records the absence of a
comparator.

## What was tested

| setting | declaration |
| --- | --- |
| law LD | six nodes; $W \sim N(0, 1)$; a binary treatment $A$ decided at baseline, expit$(0.3 W)$, and held; a covariate measured at every node, $L_1 = 0.5 W + \varepsilon$ and $L_k = 0.6 L_{k-1} + 0.4 A + \varepsilon$. At node $k$ a unit is first retained with probability expit$(2.6 - 0.6 L_k + 0.3 A)$, then has the event with probability expit$(-2.0 + 0.8 L_k - 0.5 A + 0.2 W)$ |
| law LD variants | LD-h and LD-c move the coefficient of $L_k$ that the wrong fit omits, in the event hazard (0.4) or the retention (-0.5). LDq-h and LDq-c add a quadratic term in $L_k$ (0.6 in the event hazard, -0.4 in the retention) that the fit leaves linear. LDe replaces the event by an end-of-study binary outcome. LC adds a frailty of $\pm 1$ shared by clusters of 10 |
| law LT | a `TimeToEvent` grid of six nodes; baseline $W_1, W_2$; two causes as sequential logits, so each cause-specific hazard is logistic; censoring that depends on $W_2$ and $A$. LT1 has one cause |
| law CT | the [registered continuous-time law](continuous-time-longitudinal.md) with two causes, its visits stopped after three, so that no fold's visit cap falls short of them. CT-d, CT-c and CT-v put the time-varying covariate $L$ into the death, censoring or visit intensity, which the wrong fit omits. CTn-d and CTn-c move the coefficient of $L$ in the death or censoring intensity by 0.7 or 1.5 at day 10, which a proportional fit averages |
| fits | `LTMLE(survival_model="hazard", targeting="one_step", n_folds=10)` with main-terms logistic learners on LD and LT; `SurvivalCTMLE(n_folds=10)` on LT1; iterated-mean `LTMLE` on LDe; `ContinuousLongitudinalTMLE(cross_fit=True, n_folds=10)` with `CoxHazard("main")` for every intensity on CT. $n = 2000$ but where the cell names another $n$ |
| reading | the shipped path readings with the fit's own split seed and the default regressor, ten bins, rejection at $p < 0.05$. A withheld reading counts as a rejection in a size or control reading and as none in a power or mutation reading |
| size cells | LF1 (LD), LF5 (LT), LF6 (LT1, the event clock), LF7 (LDe, the censoring clock) and CF1 (CT, three clocks), 3,000 fits each. LO1, CO1 and CO2 read the true hazards: LO1 and CO1 with no fit, CO2 through the shipped clock pass with the true intensities as its learners, 6,000 draws each. LC reads LD's hazard given each unit's own history with cluster sums, 6,000 draws. Each passes at a 95% Wilson upper limit of at most 0.075 |
| power cells | LF2 (LD-h) and LF3 (LD-c) on the per-step reading; LF4h (LDq-h) and LF4c (LDq-c) on the global reading; CF2 to CF4 (CT-d, CT-c, CT-v) on the per-step reading; CF5d (CTn-d at $n = 4000$) and CF5c (CTn-c at $n = 8000$) on the global reading. 1,000 fits each, each passing at a Wilson lower limit of at least 0.75 |
| mutations | M1: LF1's event clock read at a regime's level of the hazards. M2: CF1's visit clock with its gaps not reset. M3L and M3C: the per-step regression fitted and tested on the same half, on LF1's and CF1's fits. 3,000 each, each passing at a Wilson lower limit of at least 0.90 |
| controls | M4: the per-step power cells' fits read with the regressor given only the baseline history, and with the history's rows permuted. Each passes at a Wilson upper limit of at most 0.20, so the detection runs through the omitted covariate |
| readings | the other clocks and readings of every power cell; LF6's censoring clock (the collaboratively selected censoring model); LC's unit sums; L1LD and L1CT, laws LD and CT at $n = 8000$ (500 fits each). There is no verdict, but a correctly specified clock with a Wilson lower limit above 0.075 is a defect suspect |
| primary phase | 1,000 LF1-type fits of law LD reporting the risk of the event by node six under the regimen that always treats, against its value from the law, 0.598824: a sanity row on the fit whose hazards the readings read |
| seeds | `seed=2026120711` and `resampling_seed=2026120712`; each cell draws from its own named stream |
| policy | `gated` |

The laws, effect sizes, cells, gates and seeds were fixed before the run in
`tests/studies/longitudinal_calibration.py` and `tests/studies/_longitudinal_calibration_laws.py`.
`tests/unit/test_longitudinal_calibration_design.py` pins the design numbers. A pilot (P0,
`tests/studies/longitudinal_calibration_p0.json`) fixed each power law's moved value on the
windowed fits. The continuous-time fits read only the window up to the last target time, where a
proportional fit averages a coefficient that changes at day 10. P0 therefore moved CF5d to
$n = 4000$ and CF5c to $n = 8000$ rather than the effect size.

## Accuracy against known truth

The primary phase checks the fit whose hazards the readings read. It does not calibrate the
readings.

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law LD: six nodes, a binary treatment held over them, a covariate measured at every node that drives the event and the censoring, n = 2,000 | `risk_regimen[always @ t=6]` | the risk of the event by node six under the regimen that always treats | `cleverly` `LTMLE` with a hazard model, one-step targeting and ten folds, main-terms logistic learners, the primary phase of the path calibration study: a sanity row on law LD that no verdict reads | -0.0018 to 0.0013 | 0.9520 | 1.0058 | pass |
<!-- /generated -->

## Theory properties

A `path_calibration` cell is named by its cell, then its reading: the clock (`survival`,
`censoring`, `visit`), then `global` or `step`, with `_unit` for LC's unit-sum contrast. A
mutation or control cell is named by its p-value. Each verdict reads the Wilson interval of the
cell's rejection count.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `path_calibration` | `CF1__censoring_global` | positive | law CT, fitted by ContinuousLongitudinalTMLE with main-terms Cox intensities: the rejection rate at 5% of the global reading of the censoring clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 2 of 3000, rate 0.000667 | pass |
| `path_calibration` | `CF1__censoring_step` | positive | law CT, fitted by ContinuousLongitudinalTMLE with main-terms Cox intensities: the rejection rate at 5% of the per-step reading of the censoring clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 39 of 3000, rate 0.0130 | pass |
| `path_calibration` | `CF1__survival_global` | positive | law CT, fitted by ContinuousLongitudinalTMLE with main-terms Cox intensities: the rejection rate at 5% of the global reading of the event clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 17 of 3000, rate 0.0057 | pass |
| `path_calibration` | `CF1__survival_step` | positive | law CT, fitted by ContinuousLongitudinalTMLE with main-terms Cox intensities: the rejection rate at 5% of the per-step reading of the event clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 43 of 3000, rate 0.0143 | pass |
| `path_calibration` | `CF1__visit_global` | positive | law CT, fitted by ContinuousLongitudinalTMLE with main-terms Cox intensities: the rejection rate at 5% of the global reading of the visit clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 23 of 3000, rate 0.0077 | pass |
| `path_calibration` | `CF1__visit_step` | positive | law CT, fitted by ContinuousLongitudinalTMLE with main-terms Cox intensities: the rejection rate at 5% of the per-step reading of the visit clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 40 of 3000, rate 0.0133 | pass |
| `path_calibration` | `CF2__censoring_global` | diagnostic | law CT-d (the causes' coefficients of L doubled), its death intensity fitted without L: the rejection rate at 5% of the global reading of the censoring clock | reported with no verdict | rejections 1 of 1000, rate 0.0010 | reported |
| `path_calibration` | `CF2__censoring_step` | diagnostic | law CT-d (the causes' coefficients of L doubled), its death intensity fitted without L: the rejection rate at 5% of the per-step reading of the censoring clock | reported with no verdict | rejections 9 of 1000, rate 0.0090 | reported |
| `path_calibration` | `CF2__survival_global` | diagnostic | law CT-d (the causes' coefficients of L doubled), its death intensity fitted without L: the rejection rate at 5% of the global reading of the event clock | reported with no verdict | rejections 0 of 1000, rate 0 | reported |
| `path_calibration` | `CF2__survival_step` | positive | law CT-d (the causes' coefficients of L doubled), its death intensity fitted without L: the rejection rate at 5% of the per-step reading of the event clock | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 888 of 1000, rate 0.8880 | pass |
| `path_calibration` | `CF2__visit_global` | diagnostic | law CT-d (the causes' coefficients of L doubled), its death intensity fitted without L: the rejection rate at 5% of the global reading of the visit clock | reported with no verdict | rejections 5 of 1000, rate 0.0050 | reported |
| `path_calibration` | `CF2__visit_step` | diagnostic | law CT-d (the causes' coefficients of L doubled), its death intensity fitted without L: the rejection rate at 5% of the per-step reading of the visit clock | reported with no verdict | rejections 13 of 1000, rate 0.0130 | reported |
| `path_calibration` | `CF3__censoring_global` | diagnostic | law CT-c (the censoring intensity's coefficient of L is 1), fitted without L: the rejection rate at 5% of the global reading of the censoring clock | reported with no verdict | rejections 0 of 1000, rate 0 | reported |
| `path_calibration` | `CF3__censoring_step` | positive | law CT-c (the censoring intensity's coefficient of L is 1), fitted without L: the rejection rate at 5% of the per-step reading of the censoring clock | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 849 of 1000, rate 0.8490 | pass |
| `path_calibration` | `CF3__survival_global` | diagnostic | law CT-c (the censoring intensity's coefficient of L is 1), fitted without L: the rejection rate at 5% of the global reading of the event clock | reported with no verdict | rejections 6 of 1000, rate 0.0060 | reported |
| `path_calibration` | `CF3__survival_step` | diagnostic | law CT-c (the censoring intensity's coefficient of L is 1), fitted without L: the rejection rate at 5% of the per-step reading of the event clock | reported with no verdict | rejections 11 of 1000, rate 0.0110 | reported |
| `path_calibration` | `CF3__visit_global` | diagnostic | law CT-c (the censoring intensity's coefficient of L is 1), fitted without L: the rejection rate at 5% of the global reading of the visit clock | reported with no verdict | rejections 7 of 1000, rate 0.0070 | reported |
| `path_calibration` | `CF3__visit_step` | diagnostic | law CT-c (the censoring intensity's coefficient of L is 1), fitted without L: the rejection rate at 5% of the per-step reading of the visit clock | reported with no verdict | rejections 18 of 1000, rate 0.0180 | reported |
| `path_calibration` | `CF4__censoring_global` | diagnostic | law CT-v (the visit intensity's coefficient of L is 0.4), fitted without L: the rejection rate at 5% of the global reading of the censoring clock | reported with no verdict | rejections 1 of 1000, rate 0.0010 | reported |
| `path_calibration` | `CF4__censoring_step` | diagnostic | law CT-v (the visit intensity's coefficient of L is 0.4), fitted without L: the rejection rate at 5% of the per-step reading of the censoring clock | reported with no verdict | rejections 11 of 1000, rate 0.0110 | reported |
| `path_calibration` | `CF4__survival_global` | diagnostic | law CT-v (the visit intensity's coefficient of L is 0.4), fitted without L: the rejection rate at 5% of the global reading of the event clock | reported with no verdict | rejections 6 of 1000, rate 0.0060 | reported |
| `path_calibration` | `CF4__survival_step` | diagnostic | law CT-v (the visit intensity's coefficient of L is 0.4), fitted without L: the rejection rate at 5% of the per-step reading of the event clock | reported with no verdict | rejections 9 of 1000, rate 0.0090 | reported |
| `path_calibration` | `CF4__visit_global` | diagnostic | law CT-v (the visit intensity's coefficient of L is 0.4), fitted without L: the rejection rate at 5% of the global reading of the visit clock | reported with no verdict | rejections 5 of 1000, rate 0.0050 | reported |
| `path_calibration` | `CF4__visit_step` | positive | law CT-v (the visit intensity's coefficient of L is 0.4), fitted without L: the rejection rate at 5% of the per-step reading of the visit clock | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 891 of 1000, rate 0.8910 | pass |
| `path_calibration` | `CF5c__censoring_global` | positive | law CTn-c (the censoring coefficient of L moves by 1.5 at day 10), fitted with proportional intensities at n = 8,000: the rejection rate at 5% of the global reading of the censoring clock | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 967 of 1000, rate 0.9670 | pass |
| `path_calibration` | `CF5c__censoring_step` | diagnostic | law CTn-c (the censoring coefficient of L moves by 1.5 at day 10), fitted with proportional intensities at n = 8,000: the rejection rate at 5% of the per-step reading of the censoring clock | reported with no verdict | rejections 128 of 1000, rate 0.1280 | reported |
| `path_calibration` | `CF5c__survival_global` | diagnostic | law CTn-c (the censoring coefficient of L moves by 1.5 at day 10), fitted with proportional intensities at n = 8,000: the rejection rate at 5% of the global reading of the event clock | reported with no verdict | rejections 8 of 1000, rate 0.0080 | reported |
| `path_calibration` | `CF5c__survival_step` | diagnostic | law CTn-c (the censoring coefficient of L moves by 1.5 at day 10), fitted with proportional intensities at n = 8,000: the rejection rate at 5% of the per-step reading of the event clock | reported with no verdict | rejections 23 of 1000, rate 0.0230 | reported |
| `path_calibration` | `CF5c__visit_global` | diagnostic | law CTn-c (the censoring coefficient of L moves by 1.5 at day 10), fitted with proportional intensities at n = 8,000: the rejection rate at 5% of the global reading of the visit clock | reported with no verdict | rejections 6 of 1000, rate 0.0060 | reported |
| `path_calibration` | `CF5c__visit_step` | diagnostic | law CTn-c (the censoring coefficient of L moves by 1.5 at day 10), fitted with proportional intensities at n = 8,000: the rejection rate at 5% of the per-step reading of the visit clock | reported with no verdict | rejections 7 of 1000, rate 0.0070 | reported |
| `path_calibration` | `CF5d__censoring_global` | diagnostic | law CTn-d (the causes' coefficient of L moves by 0.7 at day 10), fitted with proportional intensities at n = 4,000: the rejection rate at 5% of the global reading of the censoring clock | reported with no verdict | rejections 0 of 1000, rate 0 | reported |
| `path_calibration` | `CF5d__censoring_step` | diagnostic | law CTn-d (the causes' coefficient of L moves by 0.7 at day 10), fitted with proportional intensities at n = 4,000: the rejection rate at 5% of the per-step reading of the censoring clock | reported with no verdict | rejections 12 of 1000, rate 0.0120 | reported |
| `path_calibration` | `CF5d__survival_global` | positive | law CTn-d (the causes' coefficient of L moves by 0.7 at day 10), fitted with proportional intensities at n = 4,000: the rejection rate at 5% of the global reading of the event clock | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 948 of 1000, rate 0.9480 | pass |
| `path_calibration` | `CF5d__survival_step` | diagnostic | law CTn-d (the causes' coefficient of L moves by 0.7 at day 10), fitted with proportional intensities at n = 4,000: the rejection rate at 5% of the per-step reading of the event clock | reported with no verdict | rejections 105 of 1000, rate 0.1050 | reported |
| `path_calibration` | `CF5d__visit_global` | diagnostic | law CTn-d (the causes' coefficient of L moves by 0.7 at day 10), fitted with proportional intensities at n = 4,000: the rejection rate at 5% of the global reading of the visit clock | reported with no verdict | rejections 6 of 1000, rate 0.0060 | reported |
| `path_calibration` | `CF5d__visit_step` | diagnostic | law CTn-d (the causes' coefficient of L moves by 0.7 at day 10), fitted with proportional intensities at n = 4,000: the rejection rate at 5% of the per-step reading of the visit clock | reported with no verdict | rejections 16 of 1000, rate 0.0160 | reported |
| `path_calibration` | `CO1__censoring_global` | positive | law CT, read on the true compensators at each unit's own times (no fit): the rejection rate at 5% of the global reading of the censoring clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 311 of 6000, rate 0.0518 | pass |
| `path_calibration` | `CO1__censoring_step` | positive | law CT, read on the true compensators at each unit's own times (no fit): the rejection rate at 5% of the per-step reading of the censoring clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 305 of 6000, rate 0.0508 | pass |
| `path_calibration` | `CO1__survival_global` | positive | law CT, read on the true compensators at each unit's own times (no fit): the rejection rate at 5% of the global reading of the event clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 343 of 6000, rate 0.0572 | pass |
| `path_calibration` | `CO1__survival_step` | positive | law CT, read on the true compensators at each unit's own times (no fit): the rejection rate at 5% of the per-step reading of the event clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 318 of 6000, rate 0.0530 | pass |
| `path_calibration` | `CO1__visit_global` | positive | law CT, read on the true compensators at each unit's own times (no fit): the rejection rate at 5% of the global reading of the visit clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 288 of 6000, rate 0.0480 | pass |
| `path_calibration` | `CO1__visit_step` | positive | law CT, read on the true compensators at each unit's own times (no fit): the rejection rate at 5% of the per-step reading of the visit clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 300 of 6000, rate 0.0500 | pass |
| `path_calibration` | `CO2__censoring_global` | positive | law CT, read through the shipped clock pass with the true intensities as learners: the rejection rate at 5% of the global reading of the censoring clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 301 of 6000, rate 0.0502 | pass |
| `path_calibration` | `CO2__censoring_step` | positive | law CT, read through the shipped clock pass with the true intensities as learners: the rejection rate at 5% of the per-step reading of the censoring clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 287 of 6000, rate 0.0478 | pass |
| `path_calibration` | `CO2__survival_global` | positive | law CT, read through the shipped clock pass with the true intensities as learners: the rejection rate at 5% of the global reading of the event clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 323 of 6000, rate 0.0538 | pass |
| `path_calibration` | `CO2__survival_step` | positive | law CT, read through the shipped clock pass with the true intensities as learners: the rejection rate at 5% of the per-step reading of the event clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 289 of 6000, rate 0.0482 | pass |
| `path_calibration` | `CO2__visit_global` | positive | law CT, read through the shipped clock pass with the true intensities as learners: the rejection rate at 5% of the global reading of the visit clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 341 of 6000, rate 0.0568 | pass |
| `path_calibration` | `CO2__visit_step` | positive | law CT, read through the shipped clock pass with the true intensities as learners: the rejection rate at 5% of the per-step reading of the visit clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 289 of 6000, rate 0.0482 | pass |
| `path_calibration` | `L1CT__censoring_global` | diagnostic | law CT at n = 8,000, fitted as CF1: the rejection rate at 5% of the global reading of the censoring clock | reported with no verdict | rejections 0 of 500, rate 0 | reported |
| `path_calibration` | `L1CT__censoring_step` | diagnostic | law CT at n = 8,000, fitted as CF1: the rejection rate at 5% of the per-step reading of the censoring clock | reported with no verdict | rejections 10 of 500, rate 0.0200 | reported |
| `path_calibration` | `L1CT__survival_global` | diagnostic | law CT at n = 8,000, fitted as CF1: the rejection rate at 5% of the global reading of the event clock | reported with no verdict | rejections 3 of 500, rate 0.0060 | reported |
| `path_calibration` | `L1CT__survival_step` | diagnostic | law CT at n = 8,000, fitted as CF1: the rejection rate at 5% of the per-step reading of the event clock | reported with no verdict | rejections 9 of 500, rate 0.0180 | reported |
| `path_calibration` | `L1CT__visit_global` | diagnostic | law CT at n = 8,000, fitted as CF1: the rejection rate at 5% of the global reading of the visit clock | reported with no verdict | rejections 3 of 500, rate 0.0060 | reported |
| `path_calibration` | `L1CT__visit_step` | diagnostic | law CT at n = 8,000, fitted as CF1: the rejection rate at 5% of the per-step reading of the visit clock | reported with no verdict | rejections 12 of 500, rate 0.0240 | reported |
| `path_calibration` | `L1LD__censoring_global` | diagnostic | law LD at n = 8,000, fitted as LF1: the rejection rate at 5% of the global reading of the censoring clock | reported with no verdict | rejections 3 of 500, rate 0.0060 | reported |
| `path_calibration` | `L1LD__censoring_step` | diagnostic | law LD at n = 8,000, fitted as LF1: the rejection rate at 5% of the per-step reading of the censoring clock | reported with no verdict | rejections 3 of 500, rate 0.0060 | reported |
| `path_calibration` | `L1LD__survival_global` | diagnostic | law LD at n = 8,000, fitted as LF1: the rejection rate at 5% of the global reading of the event clock | reported with no verdict | rejections 2 of 500, rate 0.0040 | reported |
| `path_calibration` | `L1LD__survival_step` | diagnostic | law LD at n = 8,000, fitted as LF1: the rejection rate at 5% of the per-step reading of the event clock | reported with no verdict | rejections 0 of 500, rate 0 | reported |
| `path_calibration` | `LC__censoring_global` | diagnostic | law LC (law LD with a frailty of 1 shared by clusters of 10), read on the hazard given each unit's own history with cluster sums, and unit sums beside it: the rejection rate at 5% of the global reading of the censoring clock | reported with no verdict | rejections 304 of 6000, rate 0.0507 | reported |
| `path_calibration` | `LC__censoring_step` | diagnostic | law LC (law LD with a frailty of 1 shared by clusters of 10), read on the hazard given each unit's own history with cluster sums, and unit sums beside it: the rejection rate at 5% of the per-step reading of the censoring clock | reported with no verdict | rejections 307 of 6000, rate 0.0512 | reported |
| `path_calibration` | `LC__survival_global` | positive | law LC (law LD with a frailty of 1 shared by clusters of 10), read on the hazard given each unit's own history with cluster sums, and unit sums beside it: the rejection rate at 5% of the global reading of the event clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 315 of 6000, rate 0.0525 | pass |
| `path_calibration` | `LC__survival_global_unit` | diagnostic | law LC (law LD with a frailty of 1 shared by clusters of 10), read on the hazard given each unit's own history with cluster sums, and unit sums beside it: the rejection rate at 5% of the global reading of the event clock with unit sums | reported with no verdict | rejections 1034 of 6000, rate 0.1723 | reported |
| `path_calibration` | `LC__survival_step` | positive | law LC (law LD with a frailty of 1 shared by clusters of 10), read on the hazard given each unit's own history with cluster sums, and unit sums beside it: the rejection rate at 5% of the per-step reading of the event clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 321 of 6000, rate 0.0535 | pass |
| `path_calibration` | `LC__survival_step_unit` | diagnostic | law LC (law LD with a frailty of 1 shared by clusters of 10), read on the hazard given each unit's own history with cluster sums, and unit sums beside it: the rejection rate at 5% of the per-step reading of the event clock with unit sums | reported with no verdict | rejections 409 of 6000, rate 0.0682 | reported |
| `path_calibration` | `LF1__censoring_global` | positive | law LD, fitted by LTMLE with a hazard model: the rejection rate at 5% of the global reading of the censoring clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 44 of 3000, rate 0.0147 | pass |
| `path_calibration` | `LF1__censoring_step` | positive | law LD, fitted by LTMLE with a hazard model: the rejection rate at 5% of the per-step reading of the censoring clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 9 of 3000, rate 0.0030 | pass |
| `path_calibration` | `LF1__survival_global` | positive | law LD, fitted by LTMLE with a hazard model: the rejection rate at 5% of the global reading of the event clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 53 of 3000, rate 0.0177 | pass |
| `path_calibration` | `LF1__survival_step` | positive | law LD, fitted by LTMLE with a hazard model: the rejection rate at 5% of the per-step reading of the event clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 4 of 3000, rate 0.0013 | pass |
| `path_calibration` | `LF2__censoring_global` | diagnostic | law LD-h (the event hazard's coefficient of L is 0.4), its event hazard fitted without L: the rejection rate at 5% of the global reading of the censoring clock | reported with no verdict | rejections 8 of 1000, rate 0.0080 | reported |
| `path_calibration` | `LF2__censoring_step` | diagnostic | law LD-h (the event hazard's coefficient of L is 0.4), its event hazard fitted without L: the rejection rate at 5% of the per-step reading of the censoring clock | reported with no verdict | rejections 7 of 1000, rate 0.0070 | reported |
| `path_calibration` | `LF2__survival_global` | diagnostic | law LD-h (the event hazard's coefficient of L is 0.4), its event hazard fitted without L: the rejection rate at 5% of the global reading of the event clock | reported with no verdict | rejections 3 of 1000, rate 0.0030 | reported |
| `path_calibration` | `LF2__survival_step` | positive | law LD-h (the event hazard's coefficient of L is 0.4), its event hazard fitted without L: the rejection rate at 5% of the per-step reading of the event clock | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 965 of 1000, rate 0.9650 | pass |
| `path_calibration` | `LF3__censoring_global` | diagnostic | law LD-c (the retention's coefficient of L is -0.5), its retention fitted without L: the rejection rate at 5% of the global reading of the censoring clock | reported with no verdict | rejections 0 of 1000, rate 0 | reported |
| `path_calibration` | `LF3__censoring_step` | positive | law LD-c (the retention's coefficient of L is -0.5), its retention fitted without L: the rejection rate at 5% of the per-step reading of the censoring clock | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 992 of 1000, rate 0.9920 | pass |
| `path_calibration` | `LF3__survival_global` | diagnostic | law LD-c (the retention's coefficient of L is -0.5), its retention fitted without L: the rejection rate at 5% of the global reading of the event clock | reported with no verdict | rejections 12 of 1000, rate 0.0120 | reported |
| `path_calibration` | `LF3__survival_step` | diagnostic | law LD-c (the retention's coefficient of L is -0.5), its retention fitted without L: the rejection rate at 5% of the per-step reading of the event clock | reported with no verdict | rejections 4 of 1000, rate 0.0040 | reported |
| `path_calibration` | `LF4c__censoring_global` | positive | law LDq-c (a quadratic term of -0.4 in L in the retention), fitted linear in L: the rejection rate at 5% of the global reading of the censoring clock | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 875 of 1000, rate 0.8750 | pass |
| `path_calibration` | `LF4c__censoring_step` | diagnostic | law LDq-c (a quadratic term of -0.4 in L in the retention), fitted linear in L: the rejection rate at 5% of the per-step reading of the censoring clock | reported with no verdict | rejections 1000 of 1000, rate 1 | reported |
| `path_calibration` | `LF4c__survival_global` | diagnostic | law LDq-c (a quadratic term of -0.4 in L in the retention), fitted linear in L: the rejection rate at 5% of the global reading of the event clock | reported with no verdict | rejections 17 of 1000, rate 0.0170 | reported |
| `path_calibration` | `LF4c__survival_step` | diagnostic | law LDq-c (a quadratic term of -0.4 in L in the retention), fitted linear in L: the rejection rate at 5% of the per-step reading of the event clock | reported with no verdict | rejections 4 of 1000, rate 0.0040 | reported |
| `path_calibration` | `LF4h__censoring_global` | diagnostic | law LDq-h (a quadratic term of 0.6 in L in the event hazard), fitted linear in L: the rejection rate at 5% of the global reading of the censoring clock | reported with no verdict | rejections 9 of 1000, rate 0.0090 | reported |
| `path_calibration` | `LF4h__censoring_step` | diagnostic | law LDq-h (a quadratic term of 0.6 in L in the event hazard), fitted linear in L: the rejection rate at 5% of the per-step reading of the censoring clock | reported with no verdict | rejections 2 of 1000, rate 0.0020 | reported |
| `path_calibration` | `LF4h__survival_global` | positive | law LDq-h (a quadratic term of 0.6 in L in the event hazard), fitted linear in L: the rejection rate at 5% of the global reading of the event clock | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 984 of 1000, rate 0.9840 | pass |
| `path_calibration` | `LF4h__survival_step` | diagnostic | law LDq-h (a quadratic term of 0.6 in L in the event hazard), fitted linear in L: the rejection rate at 5% of the per-step reading of the event clock | reported with no verdict | rejections 1000 of 1000, rate 1 | reported |
| `path_calibration` | `LF5__censoring_global` | positive | law LT (a TimeToEvent grid with two causes), fitted by LTMLE with a hazard model: the rejection rate at 5% of the global reading of the censoring clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 23 of 3000, rate 0.0077 | pass |
| `path_calibration` | `LF5__censoring_step` | positive | law LT (a TimeToEvent grid with two causes), fitted by LTMLE with a hazard model: the rejection rate at 5% of the per-step reading of the censoring clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 29 of 3000, rate 0.0097 | pass |
| `path_calibration` | `LF5__survival_global` | positive | law LT (a TimeToEvent grid with two causes), fitted by LTMLE with a hazard model: the rejection rate at 5% of the global reading of the event clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 1 of 3000, rate 0.000333 | pass |
| `path_calibration` | `LF5__survival_step` | positive | law LT (a TimeToEvent grid with two causes), fitted by LTMLE with a hazard model: the rejection rate at 5% of the per-step reading of the event clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 18 of 3000, rate 0.0060 | pass |
| `path_calibration` | `LF6__censoring_global` | diagnostic | law LT1 (law LT with one cause), fitted by SurvivalCTMLE: the rejection rate at 5% of the global reading of the censoring clock | reported with no verdict | rejections 37 of 3000, rate 0.0123 | reported |
| `path_calibration` | `LF6__censoring_step` | diagnostic | law LT1 (law LT with one cause), fitted by SurvivalCTMLE: the rejection rate at 5% of the per-step reading of the censoring clock | reported with no verdict | rejections 2647 of 3000, rate 0.8823 | reported |
| `path_calibration` | `LF6__survival_global` | positive | law LT1 (law LT with one cause), fitted by SurvivalCTMLE: the rejection rate at 5% of the global reading of the event clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 18 of 3000, rate 0.0060 | pass |
| `path_calibration` | `LF6__survival_step` | positive | law LT1 (law LT with one cause), fitted by SurvivalCTMLE: the rejection rate at 5% of the per-step reading of the event clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 39 of 3000, rate 0.0130 | pass |
| `path_calibration` | `LF7__censoring_global` | positive | law LDe (law LD with an end-of-study outcome), fitted by iterated-mean LTMLE: the rejection rate at 5% of the global reading of the censoring clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 36 of 3000, rate 0.0120 | pass |
| `path_calibration` | `LF7__censoring_step` | positive | law LDe (law LD with an end-of-study outcome), fitted by iterated-mean LTMLE: the rejection rate at 5% of the per-step reading of the censoring clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 6 of 3000, rate 0.0020 | pass |
| `path_calibration` | `LO1__censoring_global` | positive | law LD, read on the true hazards and retention (no fit): the rejection rate at 5% of the global reading of the censoring clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 337 of 6000, rate 0.0562 | pass |
| `path_calibration` | `LO1__censoring_step` | positive | law LD, read on the true hazards and retention (no fit): the rejection rate at 5% of the per-step reading of the censoring clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 267 of 6000, rate 0.0445 | pass |
| `path_calibration` | `LO1__survival_global` | positive | law LD, read on the true hazards and retention (no fit): the rejection rate at 5% of the global reading of the event clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 322 of 6000, rate 0.0537 | pass |
| `path_calibration` | `LO1__survival_step` | positive | law LD, read on the true hazards and retention (no fit): the rejection rate at 5% of the per-step reading of the event clock | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 289 of 6000, rate 0.0482 | pass |
| `path_calibration` | `M1__m1_p` | positive | LF1's fits, the event clock read at a regime's level of the hazards (a mutation): the rejection rate at 5% of the global reading of the event clock | 95% Wilson lower limit of the rejection rate at least 0.90 | rejections 2998 of 3000, rate 0.9993 | pass |
| `path_calibration` | `M2__m2_p` | positive | CF1's fits, the visit clock read with its gaps not reset (a mutation): the rejection rate at 5% of the global reading of the visit clock | 95% Wilson lower limit of the rejection rate at least 0.90 | rejections 3000 of 3000, rate 1 | pass |
| `path_calibration` | `M3C__m3_censoring_p` | positive | CF1's fits, the per-step regression fitted and tested on the same half (a mutation): the rejection rate at 5% of the per-step reading of the censoring clock | 95% Wilson lower limit of the rejection rate at least 0.90 | rejections 3000 of 3000, rate 1 | pass |
| `path_calibration` | `M3C__m3_survival_p` | positive | CF1's fits, the per-step regression fitted and tested on the same half (a mutation): the rejection rate at 5% of the per-step reading of the event clock | 95% Wilson lower limit of the rejection rate at least 0.90 | rejections 3000 of 3000, rate 1 | pass |
| `path_calibration` | `M3C__m3_visit_p` | positive | CF1's fits, the per-step regression fitted and tested on the same half (a mutation): the rejection rate at 5% of the per-step reading of the visit clock | 95% Wilson lower limit of the rejection rate at least 0.90 | rejections 3000 of 3000, rate 1 | pass |
| `path_calibration` | `M3L__m3_censoring_p` | positive | LF1's fits, the per-step regression fitted and tested on the same half (a mutation): the rejection rate at 5% of the per-step reading of the censoring clock | 95% Wilson lower limit of the rejection rate at least 0.90 | rejections 3000 of 3000, rate 1 | pass |
| `path_calibration` | `M3L__m3_survival_p` | positive | LF1's fits, the per-step regression fitted and tested on the same half (a mutation): the rejection rate at 5% of the per-step reading of the event clock | 95% Wilson lower limit of the rejection rate at least 0.90 | rejections 3000 of 3000, rate 1 | pass |
| `path_calibration` | `M4-CF2__m4_baseline_p` | positive | CF2's fits, as M4-LF2: the rejection rate at 5% of the per-step reading at baseline history | 95% Wilson upper limit of the rejection rate at most 0.20 | rejections 14 of 1000, rate 0.0140 | pass |
| `path_calibration` | `M4-CF2__m4_permuted_p` | positive | CF2's fits, as M4-LF2: the rejection rate at 5% of the per-step reading with the history's rows permuted | 95% Wilson upper limit of the rejection rate at most 0.20 | rejections 44 of 1000, rate 0.0440 | pass |
| `path_calibration` | `M4-CF3__m4_baseline_p` | positive | CF3's fits, as M4-LF2: the rejection rate at 5% of the per-step reading at baseline history | 95% Wilson upper limit of the rejection rate at most 0.20 | rejections 16 of 1000, rate 0.0160 | pass |
| `path_calibration` | `M4-CF3__m4_permuted_p` | positive | CF3's fits, as M4-LF2: the rejection rate at 5% of the per-step reading with the history's rows permuted | 95% Wilson upper limit of the rejection rate at most 0.20 | rejections 39 of 1000, rate 0.0390 | pass |
| `path_calibration` | `M4-CF4__m4_baseline_p` | positive | CF4's fits, as M4-LF2: the rejection rate at 5% of the per-step reading at baseline history | 95% Wilson upper limit of the rejection rate at most 0.20 | rejections 13 of 1000, rate 0.0130 | pass |
| `path_calibration` | `M4-CF4__m4_permuted_p` | positive | CF4's fits, as M4-LF2: the rejection rate at 5% of the per-step reading with the history's rows permuted | 95% Wilson upper limit of the rejection rate at most 0.20 | rejections 46 of 1000, rate 0.0460 | pass |
| `path_calibration` | `M4-LF2__m4_baseline_p` | positive | LF2's fits, the per-step regressor given baseline history only, and with its rows permuted (a control): the rejection rate at 5% of the per-step reading at baseline history | 95% Wilson upper limit of the rejection rate at most 0.20 | rejections 11 of 1000, rate 0.0110 | pass |
| `path_calibration` | `M4-LF2__m4_permuted_p` | positive | LF2's fits, the per-step regressor given baseline history only, and with its rows permuted (a control): the rejection rate at 5% of the per-step reading with the history's rows permuted | 95% Wilson upper limit of the rejection rate at most 0.20 | rejections 44 of 1000, rate 0.0440 | pass |
| `path_calibration` | `M4-LF3__m4_baseline_p` | positive | LF3's fits, as M4-LF2: the rejection rate at 5% of the per-step reading at baseline history | 95% Wilson upper limit of the rejection rate at most 0.20 | rejections 11 of 1000, rate 0.0110 | pass |
| `path_calibration` | `M4-LF3__m4_permuted_p` | positive | LF3's fits, as M4-LF2: the rejection rate at 5% of the per-step reading with the history's rows permuted | 95% Wilson upper limit of the rejection rate at most 0.20 | rejections 33 of 1000, rate 0.0330 | pass |
<!-- /generated -->

## Result

Every gated cell passes, and no reading is a defect suspect.

On the fitted hazards the size cells reject in at most 0.018 (global) and 0.014 (per-step) of
fits. That is well under 0.05: the readings are conservative on a correctly specified
cross-fitted fit. The oracle cells, which read the true hazards, are the binding size check:
- LO1 rejects in 0.054 and 0.048 (event clock, global and per-step) and 0.056 and 0.044
  (censoring);
- CO1 and CO2 reject in 0.048 to 0.057 on the three clocks.

At $n = 8000$ the fitted hazards read at most 0.024 on 500 fits each (L1LD and L1CT), with no sign
that the conservatism turns into excess.

The per-step reading detects a covariate measured after baseline that the fit omits in 0.965 of
fits (the event hazard, LF2) and 0.992 (the retention, LF3). On CT it detects the omission in
0.888 (death), 0.849 (censoring) and 0.891 (visits) of fits. On the same fits the global reading
rejects in at most 0.005 on the same clock, as the theory says it must: the path PIT is calibrated for any
filtration. With the regressor given only the baseline history, or with the history's rows
permuted, the same fits reject in 0.011 to 0.046 (M4), so the detection runs through the omitted
covariate. The global reading detects a quadratic term the fit leaves linear in 0.984 (event
hazard) and 0.875 (retention) of fits. It detects a coefficient that changes at day 10 in 0.948 of
fits at $n = 4000$ (death) and 0.967 at $n = 8000$ (censoring).

The mutations M1 to M3 reject on at least 2,998 of 3,000 draws. LC's cluster-summed readings
reject in 0.0525 (global) and 0.0535 (per-step). Its unit sums reject in 0.172 on the global
reading, so ignoring the clusters inflates that reading on this law. They reject in 0.068 on the
per-step reading, at the size gate, so clustering is not shown to matter there.

The registry `VERDICT_EVIDENCE` holds nine rows, under the instruments `path_pit` (global) and
`path_step` (per-step). A row covers a composition only where the study ran both a passing fitted
size cell and a passing power cell:

| method | clock | readings | covered fits |
| --- | --- | --- | --- |
| `LTMLE` with a hazard model | event, censoring | per-step | six-node survival panels with a treatment decided at baseline, at most 0.0035 covariates per row, $n \ge 2000$, events in 0.4075 to 0.48 or censorings in 0.2505 to 0.3245 of the units |
| `LTMLE` with a hazard model | event, censoring | global | as above, and squared counts of covariates and of model columns over $n$ of at most 0.0245 each |
| `ContinuousLongitudinalTMLE` | death, censoring, visits | per-step | two causes, $n \ge 2000$, at most 0.0015 covariates per row, deaths in 0.3095 to 0.381 of the units, censorings in 0.095 to 0.1535, a visit ending 0.5027 to 0.5552 of the gaps |
| `ContinuousLongitudinalTMLE` | death | global | as for its per-step row, $n \ge 4000$ (CF5d's $n$), at most 0.00075 covariates per row, a squared covariate count over $n$ of at most 0.00225 and a squared column count over $n$ of at most 0.049 |
| `ContinuousLongitudinalTMLE` | censoring | global | the same, $n \ge 8000$ (CF5c's $n$), at most 0.000375 covariates per row, a squared covariate count over $n$ of at most 0.001125 and a squared column count over $n$ of at most 0.0245 |

The squared counts are a precaution for the global readings, whose false alarms can grow with the
covariates over the square root of $n$. They grow with [the columns of a hazard
model](../validation-methods.md#covariates-and-columns-against-the-rows) too, so each global row also
caps the square of those columns over $n$. The cap of `LTMLE` is this study's own, 0.0245, or 7 columns
at 2,000 rows. The caps of `ContinuousLongitudinalTMLE` are 0.049 (death) and 0.0245 (censoring), or 14
columns at the smallest $n$ of each row. They come from the study of [models with many
columns](calibration-columns.md), which those two rows also cite.
The per-step rows have no such cap. A per-step reading asks whether a regression predicts the residuals
of held-out units, and the estimation noise of a correct model gives it nothing to predict. That is
measured on the [censored local test](survival-calibration-local.md), whose rejections fell as the
covariates grew, and assumed here. A model that leaves out an effect is rejected more often, as CF2 to
CF4 show.

Every row covers only ten-fold cross-fitted fits with unit weights, no clusters and no declared
censoring node. The share ranges are those of the fitted size cells. The learners are a record,
not a scope axis.

A covered reading prints `passed=False` on a rejection at 5% and `passed=None` otherwise, since a
non-rejection certifies nothing. Its `scope_sentence` carries the row's sentence, with
the measured size and power, and the clock's notes join its caveats. A per-step reading with an
explicit regressor, a fit whose treatment is decided at more than one node, a continuous-time fit
with a unit whose visits pass the visit cap, and every reading
outside a row print the p-value with `passed=None` and a reason. An in-sample fit withholds the
readings. `tests/unit/test_longitudinal_calibration_registry.py` checks each scope against the
committed run. It refits declared keys of LF1, LF5, LF6, LF7 and CF1 through the public readings.

The primary sanity row passes: bias $-0.0002$, coverage 0.952 and SE ratio 1.006.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | primary replications |
| `n` | 2000 | observations per primary replication |
| `independent_tests_total` | 1 | primary tests against truth |
| `independent_tests_passed` | 1 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 62 | repeated-sampling property cells |
| `property_cells_passed` | 62 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0120 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9520 | lowest measured primary-study coverage |
| `properties[path_calibration/LF1__survival_global]:rejection_rate` | 0.0177 | LF1's global event-clock rejection rate |
| `properties[path_calibration/LF1__survival_step]:rejection_rate` | 0.0013 | LF1's per-step event-clock rejection rate |
| `properties[path_calibration/LF1__censoring_global]:rejection_rate` | 0.0147 | LF1's global censoring-clock rejection rate |
| `properties[path_calibration/LF1__censoring_step]:rejection_rate` | 0.0030 | LF1's per-step censoring-clock rejection rate |
| `properties[path_calibration/CF1__survival_global]:rejection_rate` | 0.0057 | CF1's global death-clock rejection rate |
| `properties[path_calibration/CF1__survival_step]:rejection_rate` | 0.0143 | CF1's per-step death-clock rejection rate |
| `properties[path_calibration/CF1__censoring_global]:rejection_rate` | 0.000667 | CF1's global censoring-clock rejection rate |
| `properties[path_calibration/CF1__censoring_step]:rejection_rate` | 0.0130 | CF1's per-step censoring-clock rejection rate |
| `properties[path_calibration/CF1__visit_global]:rejection_rate` | 0.0077 | CF1's global visit-clock rejection rate |
| `properties[path_calibration/CF1__visit_step]:rejection_rate` | 0.0133 | CF1's per-step visit-clock rejection rate |
| `properties[path_calibration/LF2__survival_step]:rejection_rate` | 0.9650 | LF2's per-step detection rate |
| `properties[path_calibration/LF3__censoring_step]:rejection_rate` | 0.9920 | LF3's per-step detection rate |
| `properties[path_calibration/LF4h__survival_global]:rejection_rate` | 0.9840 | LF4h's global detection rate |
| `properties[path_calibration/LF4c__censoring_global]:rejection_rate` | 0.8750 | LF4c's global detection rate |
| `properties[path_calibration/CF2__survival_step]:rejection_rate` | 0.8880 | CF2's per-step detection rate |
| `properties[path_calibration/CF3__censoring_step]:rejection_rate` | 0.8490 | CF3's per-step detection rate |
| `properties[path_calibration/CF4__visit_step]:rejection_rate` | 0.8910 | CF4's per-step detection rate |
| `properties[path_calibration/CF5d__survival_global]:rejection_rate` | 0.9480 | CF5d's global detection rate at n = 4,000 |
| `properties[path_calibration/CF5c__censoring_global]:rejection_rate` | 0.9670 | CF5c's global detection rate at n = 8,000 |
| `properties[path_calibration/LC__survival_global]:rejection_rate` | 0.0525 | LC's global rejection rate with cluster sums |
| `properties[path_calibration/LC__survival_global_unit]:rejection_rate` | 0.1723 | LC's global rejection rate with unit sums |
| `properties[path_calibration/LC__survival_step_unit]:rejection_rate` | 0.0682 | LC's per-step rejection rate with unit sums |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals, and the level of the test |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:type_i_ceiling` | 0.1000 | type-I ceiling of the shared rules. No cell of this study reads it; a size cell reads its Wilson upper limit against 0.075 and an M4 control against 0.20 |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear. No cell of this study reads it; a power cell reads its Wilson lower limit against 0.75 |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit. No cell of this study reads it |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit. No cell of this study reads it |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit. No cell of this study reads it |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit. No cell of this study reads it |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:subject_failure_bound` | 0.0100 | share of `cleverly` fits a cell may lose |
| `margin:subject_failures_allowed` | 10 | `cleverly` fits a cell may lose |

## Limitations

| limitation | what it means for use |
| --- | --- |
| There is no cross-implementation evidence | No maintained package computes these readings. This is Python property evidence only |
| Power was measured on one discrete-time law | Every longitudinal power cell ran law LD with `LTMLE`. Competing risks (LF5), `SurvivalCTMLE` (LF6) and an end-of-study outcome's censoring clock (LF7) passed their size cells, at 0.0003 to 0.013, but no power cell ran them, so their readings print no verdict |
| The fitted size cells are conservative | A correctly specified fit rejects in at most 0.018 of fits at $n = 2000$ and 0.024 at $n = 8000$, against a nominal 0.05. The oracle cells estimate the readings' own size at 0.044 to 0.057; another learner's estimation error can move the size either way |
| The kinds of misfit measured | The per-step reading was measured against one omitted covariate per clock, and the global reading against one quadratic term or one change of effect over time. A miss that keeps every step's residual uncorrelated with the history may be harder to see. A non-rejection never certifies a hazard |
| The continuous-time global readings need a larger $n$ | A change of effect over time is detected at $n = 4000$ (death) and $n = 8000$ (censoring) only. Below those sizes the global readings print no verdict. The global visit reading prints none at any size: its size passed (0.008 on CF1), but no misfit power cell ran |
| Clustered and weighted fits | LC's cluster sums hold their size on the true hazards, but no power cell is clustered, and no cell used weights, so such fits print no verdict |
| Few columns in the panel | The `LTMLE` cells fitted 7 columns, and no gated cell ran more. In pilots outside the gates, correct logistic models on law LD at $n = 2000$ failed the global test as follows (survival, censoring; Monte Carlo error in brackets). With 16 columns, 600 fits: 3.0% (0.7) and 5.8% (1.0). With 45 columns, 300 fits: 97.3% (0.9) and 99.7% (0.3). So the rows keep the cap of 7 columns. The records of these pilots are not committed |
| Visits past the continuous-time visit cap | Law CT stops its visits at three, inside every fold's cap, so no reading past the cap was measured. A continuous-time fit with a unit whose visits pass the cap reads each clock at the cap's window there, and prints no verdict |
| A treatment decided at more than one node | Every longitudinal cell decided the treatment at baseline and held it. A fit that decides it at several nodes reads a different hazard array and prints no verdict |
| The power cells' laws have shares of their own | A misfit law moves the share of paths that fire. All of LF4h's events (0.596 to 0.666), LF4c's censorings (0.44 to 0.5105) and CF5c's censorings (0.202 to 0.2311) lie outside the size cells' ranges, which bound the rows, and so do 98% of LF2's fits (0.351 to 0.42), 76% of CF5d's and 59% of CF3's. A fit with such a share prints no verdict, so the power was measured partly outside the covered burden |
| The default regressor and bin count only | A per-step reading with any other regressor, or a global reading with another bin count, prints its p-value with no verdict |
| Several fold draws | A fit with repeated fold draws is read on its first draw, which is itself an out-of-fold fit |

## Reproduction

The [fixture README](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/longitudinal_calibration/README.md)
gives the regeneration command. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/longitudinal_calibration/manifest.json)
records the seeds, the margins, the laws, the source hashes and the result hashes. The
[gates](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/longitudinal_calibration/gates.csv)
and the [property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/longitudinal_calibration/properties.csv)
carry every published row.

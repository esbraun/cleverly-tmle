# The targeting floor of the outcome scale

A logistic targeting step needs predictions strictly between 0 and 1, so it lifts a prediction that
lies too near either end to a *floor*. This study asks three things of the
[default floor](../point-treatment-tmle.md#the-outcome-floor), `submodel_alpha="auto"`:

- It removes nearly all of the bias that a fixed floor of 0.0005 gives when `q_bounds` is wide or the event is rare.
- The interval keeps its calibration.
- The floor still holds back a learner that memorizes its training rows.

It also checks `variance="policy_weighted"` on the default floor, on two cells of the law of
[MTP pricing](mtp-pricing.md).

**Recorded before.** The recorded run predates the bound on the error that [a node with no
event](../longitudinal-tmle.md#a-node-with-no-event) can hide (X353). Only the gates of `hazard_fitted`
read a standard error that it changes. All 604 of the 6,400 committed draws with a visit and arm without
an event were fitted at both versions. The risk of the untreated arm at the last visit has a ratio of
the mean standard error to the empirical SD of 0.973 in the recorded run and 1.023 with the bound, and
its coverage goes from 93.8% to 94.6%. The difference goes from 0.991 to 1.029 and from 94.6% to 95.3%.
Every gate keeps its verdict, so the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

No canonical implementation is compared. No package known to the project resolves this floor from
the sample.

## What was tested

One sample of a cell is fitted once for each floor, so the readings of a cell are paired. The fixed floor of
`hazard` has 100 samples, because its walks are slow: 91% of them stop at the step limit. No fit of
`cost_visits` converges at the fixed floor. The bias of those two controls therefore includes an unfinished update.

| cell | law and fit | n | samples | gated on |
| --- | --- | --- | --- | --- |
| `cost` | a cost up to 1,000,000 with means of 2,014 and 1,350, true outcome function | 5,000 | 4,000 | bias |
| `cost_fitted` | the same with two fitted models | 20,000 | 12,800 | calibration |
| `rare` | risks of 0.0001 and 0.02, true risks | 20,000 | 4,000 | bias |
| `hazard` | hazard `LTMLE` over six visits, true rare hazards | 20,000 | 4,000 | bias |
| `hazard_fitted` | the same with two fitted models | 20,000 | 6,400 | calibration |
| `cost_visits` | the cost law with two treatment visits and no effect | 5,000 | 4,000 | bias |
| `msm_arm` | a working model of two arms with risks near 0.002 and 0.3 | 50,000 | 4,000 | bias of the intercept |
| `near_fixed` | risks of 0.0002 and 0.9998, true risks | 100,000 | 9,000 | bias of the difference |
| `tree_1000`, `tree_2000`, `tree_4000` | unpruned tree hazards over six visits | 1,000 to 4,000 | 3,000 | stability |
| `tree_early`, `tree_onestep`, `tree_causes` | unpruned tree hazards with a rare first visit, with one walk for every risk, and with two causes | 6,000 to 12,000 | 3,000 | stability |
| `near_4000`, `near_20000` | a one-nearest-neighbour outcome regression | 4,000 and 20,000 | 2,000 | spread |
| `pricing_2`, `pricing_5` | `LTMLE` with `variance="policy_weighted"`, two and five nodes | 5,000 | 3,600 and 6,000 | the interval |
| `visits_tree`, `visits_near`, `visits_fixed` | two treatment visits with trees, with one nearest neighbour, and with risks of 0.0002 and 0.9998 | 4,000 to 20,000 | 1,000 | nothing |

The bias cells use the true outcome function and a wrong treatment model. With a right outcome model
the estimate is unbiased unless the floor changes the predictions. Their intervals are not judged,
because a wrong treatment model gives a wrong standard error.

| gate | rule, on a 99% interval |
| --- | --- |
| bias | the mean error over the SD of the estimate lies inside ±0.15 |
| bias control | the same quantity at the fixed floor lies wholly outside ±0.15. It is read on the untreated mean and the difference in `cost`, the treated mean and the difference in `rare`, and one untreated estimate in `hazard` and in `cost_visits`. `msm_arm` has no control. In `near_fixed` the control is the default floor without its residual term |
| calibration | the SE ratio lies inside [0.93, 1.07] and coverage inside [0.92, 0.98] |
| runaway | at most 1% of the fits raise an error or put any risk above 0.5, and at most 0.5% do so and report `converged=True` |
| converged share | the share of converged fits is at most 5 points below that at the fixed floor |
| mean difference | the mean moves less than 0.35 SD from the one at the fixed floor. The control is the untargeted plug-in, which must move more |
| spread | the SD of the estimate over that at the fixed floor stays below 1.10 at n = 4,000 and 1.25 at n = 20,000, and the mean moves less than 0.25 SD. The control is a floor of 1e-9, which must exceed it |
| policy-weighted interval | standardized bias inside ±0.25, coverage above 0.90, and the lower end of the SE ratio inside [0.93, 1.25]. In `pricing_5` the coverage interval must also reach 0.95 |
| policy-weighted controls | the standard error times 0.60 covers below 0.90. In `pricing_5` the default Wald interval covers below 0.95, and the standard error times 1.40 has an SE ratio above 1.25 |

[`gates.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/outcome_floor_targeting/gates.csv) holds the 108 gates and
[`readings.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/outcome_floor_targeting/readings.csv) every reading of every cell.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a cost up to 1,000,000 with a mean near 1,000 to 2,000, two fitted models, n = 20,000 | `ate` | the difference | `cleverly`, default targeting floor | -1.3016 to 2.5990 | 0.9600 | 1.0256 | pass |
| a cost up to 1,000,000 with a mean near 1,000 to 2,000, two fitted models, n = 20,000 | `ey0` | the untreated mean | `cleverly`, default targeting floor | -1.9431 to 1.9542 | 0.9550 | 1.0088 | pass |
| a cost up to 1,000,000 with a mean near 1,000 to 2,000, two fitted models, n = 20,000 | `ey1` | the treated mean | `cleverly`, default targeting floor | -0.8741 to 2.1826 | 0.9590 | 1.0229 | pass |
<!-- /generated -->

## Theory properties

The SE ratio is the mean standard error over the SD of the estimates. A row with a gate prints the interval
that the gate reads.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `outcome_floor` | `cost__ate__auto` | positive | a cost up to 1,000,000 with a mean near 1,000 to 2,000, true outcome function and wrong propensity, n = 5,000; the difference: the default floor | the 99% interval of the standardized bias inside ±0.15 | standardized bias -0.0247 to 0.0568 | pass |
| `outcome_floor` | `cost__ate__fixed` | control | a cost up to 1,000,000 with a mean near 1,000 to 2,000, true outcome function and wrong propensity, n = 5,000; the difference: the floor pair 0.0005 and 0.9995, clipped after each step | the 99% interval of the standardized bias wholly outside ±0.15 | standardized bias 5.3448 to 5.4262 | pass |
| `outcome_floor` | `cost__ey0__auto` | positive | a cost up to 1,000,000 with a mean near 1,000 to 2,000, true outcome function and wrong propensity, n = 5,000; the untreated mean: the default floor | the 99% interval of the standardized bias inside ±0.15 | standardized bias -0.0460 to 0.0355 | pass |
| `outcome_floor` | `cost__ey0__fixed` | control | a cost up to 1,000,000 with a mean near 1,000 to 2,000, true outcome function and wrong propensity, n = 5,000; the untreated mean: the floor pair 0.0005 and 0.9995, clipped after each step | the 99% interval of the standardized bias wholly outside ±0.15 | standardized bias -5.2751 to -5.1936 | pass |
| `outcome_floor` | `cost__ey1__auto` | positive | a cost up to 1,000,000 with a mean near 1,000 to 2,000, true outcome function and wrong propensity, n = 5,000; the treated mean: the default floor | the 99% interval of the standardized bias inside ±0.15 | standardized bias -0.0317 to 0.0498 | pass |
| `outcome_floor` | `cost__ey1__fixed` | diagnostic | a cost up to 1,000,000 with a mean near 1,000 to 2,000, true outcome function and wrong propensity, n = 5,000; the treated mean: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.8132 to 0.8947 | reported |
| `outcome_floor` | `cost_fitted__ate__auto` | positive | a cost up to 1,000,000 with a mean near 1,000 to 2,000, two fitted models, n = 20,000; the difference: the default floor | SE ratio and coverage intervals both inside their calibration bands | mean-SE ratio 1.0038 to 1.0370, coverage 0.9538 to 0.9629 | pass |
| `outcome_floor` | `cost_fitted__ey0__auto` | positive | a cost up to 1,000,000 with a mean near 1,000 to 2,000, two fitted models, n = 20,000; the untreated mean: the default floor | SE ratio and coverage intervals both inside their calibration bands | mean-SE ratio 1.0114 to 1.0448, coverage 0.9556 to 0.9646 | pass |
| `outcome_floor` | `cost_fitted__ey1__auto` | positive | a cost up to 1,000,000 with a mean near 1,000 to 2,000, two fitted models, n = 20,000; the treated mean: the default floor | SE ratio and coverage intervals both inside their calibration bands | mean-SE ratio 0.9885 to 1.0212, coverage 0.9496 to 0.9591 | pass |
| `outcome_floor` | `cost_visits__ate__auto` | positive | two treatment visits and no effect, a cost up to 1,000,000 with a mean near 1,000 to 2,000, true regressions, n = 5,000; the difference: the default floor | the 99% interval of the standardized bias inside ±0.15 | standardized bias -0.0244 to 0.0571 | pass |
| `outcome_floor` | `cost_visits__ate__fixed` | diagnostic | two treatment visits and no effect, a cost up to 1,000,000 with a mean near 1,000 to 2,000, true regressions, n = 5,000; the difference: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 6.9653 to 7.0468 | reported |
| `outcome_floor` | `cost_visits__ey0__auto` | positive | two treatment visits and no effect, a cost up to 1,000,000 with a mean near 1,000 to 2,000, true regressions, n = 5,000; the untreated mean: the default floor | the 99% interval of the standardized bias inside ±0.15 | standardized bias -0.0499 to 0.0316 | pass |
| `outcome_floor` | `cost_visits__ey0__fixed` | control | two treatment visits and no effect, a cost up to 1,000,000 with a mean near 1,000 to 2,000, true regressions, n = 5,000; the untreated mean: the floor pair 0.0005 and 0.9995, clipped after each step | the 99% interval of the standardized bias wholly outside ±0.15 | standardized bias -6.1332 to -6.0517 | pass |
| `outcome_floor` | `cost_visits__ey1__auto` | positive | two treatment visits and no effect, a cost up to 1,000,000 with a mean near 1,000 to 2,000, true regressions, n = 5,000; the treated mean: the default floor | the 99% interval of the standardized bias inside ±0.15 | standardized bias -0.0335 to 0.0480 | pass |
| `outcome_floor` | `cost_visits__ey1__fixed` | diagnostic | two treatment visits and no effect, a cost up to 1,000,000 with a mean near 1,000 to 2,000, true regressions, n = 5,000; the treated mean: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 1.8832 to 1.9647 | reported |
| `outcome_floor` | `hazard__ate_t1__auto` | positive | survival over six visits, true rare hazards and wrong propensity, n = 20,000; the risk difference by visit 1: the default floor | the 99% interval of the standardized bias inside ±0.15 | standardized bias -0.0395 to 0.0420 | pass |
| `outcome_floor` | `hazard__ate_t1__fixed` | diagnostic | survival over six visits, true rare hazards and wrong propensity, n = 20,000; the risk difference by visit 1: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.0392 to 0.5645 | reported |
| `outcome_floor` | `hazard__ate_t6__auto` | positive | survival over six visits, true rare hazards and wrong propensity, n = 20,000; the risk difference by visit 6: the default floor | the 99% interval of the standardized bias inside ±0.15 | standardized bias -0.0449 to 0.0366 | pass |
| `outcome_floor` | `hazard__ate_t6__fixed` | diagnostic | survival over six visits, true rare hazards and wrong propensity, n = 20,000; the risk difference by visit 6: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.8160 to 1.3412 | reported |
| `outcome_floor` | `hazard__ey0_t1__auto` | positive | survival over six visits, true rare hazards and wrong propensity, n = 20,000; the untreated risk by visit 1: the default floor | the 99% interval of the standardized bias inside ±0.15 | standardized bias -0.0348 to 0.0467 | pass |
| `outcome_floor` | `hazard__ey0_t1__fixed` | diagnostic | survival over six visits, true rare hazards and wrong propensity, n = 20,000; the untreated risk by visit 1: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.5908 to -0.0655 | reported |
| `outcome_floor` | `hazard__ey0_t6__auto` | positive | survival over six visits, true rare hazards and wrong propensity, n = 20,000; the untreated risk by visit 6: the default floor | the 99% interval of the standardized bias inside ±0.15 | standardized bias -0.0281 to 0.0534 | pass |
| `outcome_floor` | `hazard__ey0_t6__fixed` | control | survival over six visits, true rare hazards and wrong propensity, n = 20,000; the untreated risk by visit 6: the floor pair 0.0005 and 0.9995, clipped after each step | the 99% interval of the standardized bias wholly outside ±0.15 | standardized bias -1.0870 to -0.5617 | pass |
| `outcome_floor` | `hazard__ey1_t1__auto` | positive | survival over six visits, true rare hazards and wrong propensity, n = 20,000; the treated risk by visit 1: the default floor | the 99% interval of the standardized bias inside ±0.15 | standardized bias -0.0308 to 0.0507 | pass |
| `outcome_floor` | `hazard__ey1_t1__fixed` | diagnostic | survival over six visits, true rare hazards and wrong propensity, n = 20,000; the treated risk by visit 1: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.1971 to 0.3282 | reported |
| `outcome_floor` | `hazard__ey1_t6__auto` | positive | survival over six visits, true rare hazards and wrong propensity, n = 20,000; the treated risk by visit 6: the default floor | the 99% interval of the standardized bias inside ±0.15 | standardized bias -0.0308 to 0.0507 | pass |
| `outcome_floor` | `hazard__ey1_t6__fixed` | diagnostic | survival over six visits, true rare hazards and wrong propensity, n = 20,000; the treated risk by visit 6: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.4808 to 1.0061 | reported |
| `outcome_floor` | `hazard_fitted__ate_t1__auto` | positive | survival over six visits, two fitted models of rare hazards, n = 20,000; the risk difference by visit 1: the default floor | SE ratio and coverage intervals both inside their calibration bands | mean-SE ratio 0.9483 to 0.9917, coverage 0.9334 to 0.9487 | pass |
| `outcome_floor` | `hazard_fitted__ate_t6__auto` | positive | survival over six visits, two fitted models of rare hazards, n = 20,000; the risk difference by visit 6: the default floor | SE ratio and coverage intervals both inside their calibration bands | mean-SE ratio 0.9679 to 1.0151, coverage 0.9384 to 0.9531 | pass |
| `outcome_floor` | `hazard_fitted__ey0_t1__auto` | positive | survival over six visits, two fitted models of rare hazards, n = 20,000; the untreated risk by visit 1: the default floor | SE ratio and coverage intervals both inside their calibration bands | mean-SE ratio 0.9269 to 0.9730, coverage 0.9187 to 0.9356 | **fail** |
| `outcome_floor` | `hazard_fitted__ey0_t6__auto` | positive | survival over six visits, two fitted models of rare hazards, n = 20,000; the untreated risk by visit 6: the default floor | SE ratio and coverage intervals both inside their calibration bands | mean-SE ratio 0.9506 to 0.9973, coverage 0.9303 to 0.9459 | pass |
| `outcome_floor` | `hazard_fitted__ey1_t1__auto` | positive | survival over six visits, two fitted models of rare hazards, n = 20,000; the treated risk by visit 1: the default floor | SE ratio and coverage intervals both inside their calibration bands | mean-SE ratio 0.9793 to 1.0245, coverage 0.9437 to 0.9578 | pass |
| `outcome_floor` | `hazard_fitted__ey1_t6__auto` | positive | survival over six visits, two fitted models of rare hazards, n = 20,000; the treated risk by visit 6: the default floor | SE ratio and coverage intervals both inside their calibration bands | mean-SE ratio 0.9883 to 1.0343, coverage 0.9441 to 0.9581 | pass |
| `outcome_floor` | `msm_arm__intercept__auto` | positive | a working model of two arms with risks near 0.002 and 0.3, n = 50,000; the intercept, which is the untreated risk: the default floor | the 99% interval of the standardized bias inside ±0.15 | standardized bias -0.0215 to 0.0600 | pass |
| `outcome_floor` | `msm_arm__slope__auto` | diagnostic | a working model of two arms with risks near 0.002 and 0.3, n = 50,000; the slope, which is the difference: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.0355 to 0.0460 | reported |
| `outcome_floor` | `near_20000__ate__auto` | diagnostic | 1-nearest-neighbour risks near 0.05 and 0.001, n = 20,000; the difference: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.0272 to 0.0881 | reported |
| `outcome_floor` | `near_20000__ate__fixed` | diagnostic | 1-nearest-neighbour risks near 0.05 and 0.001, n = 20,000; the difference: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0472 to 0.0681 | reported |
| `outcome_floor` | `near_20000__ate__tiny` | diagnostic | 1-nearest-neighbour risks near 0.05 and 0.001, n = 20,000; the difference: the floor pair 1e-9 | none. The row is a diagnostic and states no verdict | standardized bias -0.0228 to 0.0925 | reported |
| `outcome_floor` | `near_20000__ey0__auto` | positive | 1-nearest-neighbour risks near 0.05 and 0.001, n = 20,000; the untreated mean: the default floor | the upper end of the SD ratio to the fixed floor at most 1.25, and the mean difference from it inside ±0.25 SD | SD ratio to the fixed floor 1.1040 to 1.1650, mean difference from the fixed floor, in SDs -0.0365 to 0.0131 | pass |
| `outcome_floor` | `near_20000__ey0__fixed` | diagnostic | 1-nearest-neighbour risks near 0.05 and 0.001, n = 20,000; the untreated mean: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.1492 to 0.2645 | reported |
| `outcome_floor` | `near_20000__ey0__tiny` | control | 1-nearest-neighbour risks near 0.05 and 0.001, n = 20,000; the untreated mean: the floor pair 1e-9 | the lower end of the SD ratio to the fixed floor above 1.25 | SD ratio to the fixed floor 1.6405 to 1.8868 | pass |
| `outcome_floor` | `near_20000__ey1__auto` | diagnostic | 1-nearest-neighbour risks near 0.05 and 0.001, n = 20,000; the treated mean: the default floor | none. The row is a diagnostic and states no verdict | standardized bias 0.0203 to 0.1356 | reported |
| `outcome_floor` | `near_20000__ey1__fixed` | diagnostic | 1-nearest-neighbour risks near 0.05 and 0.001, n = 20,000; the treated mean: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.0035 to 0.1189 | reported |
| `outcome_floor` | `near_20000__ey1__tiny` | diagnostic | 1-nearest-neighbour risks near 0.05 and 0.001, n = 20,000; the treated mean: the floor pair 1e-9 | none. The row is a diagnostic and states no verdict | standardized bias 0.1010 to 0.2163 | reported |
| `outcome_floor` | `near_4000__ate__auto` | diagnostic | 1-nearest-neighbour risks near 0.05 and 0.005, n = 4,000; the difference: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.0286 to 0.0867 | reported |
| `outcome_floor` | `near_4000__ate__fixed` | diagnostic | 1-nearest-neighbour risks near 0.05 and 0.005, n = 4,000; the difference: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0313 to 0.0840 | reported |
| `outcome_floor` | `near_4000__ate__tiny` | diagnostic | 1-nearest-neighbour risks near 0.05 and 0.005, n = 4,000; the difference: the floor pair 1e-9 | none. The row is a diagnostic and states no verdict | standardized bias -0.0584 to 0.0569 | reported |
| `outcome_floor` | `near_4000__ey0__auto` | positive | 1-nearest-neighbour risks near 0.05 and 0.005, n = 4,000; the untreated mean: the default floor | the upper end of the SD ratio to the fixed floor at most 1.10, and the mean difference from it inside ±0.25 SD | SD ratio to the fixed floor 1.0043 to 1.0121, mean difference from the fixed floor, in SDs -0.0135 to -0.0035 | pass |
| `outcome_floor` | `near_4000__ey0__fixed` | diagnostic | 1-nearest-neighbour risks near 0.05 and 0.005, n = 4,000; the untreated mean: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.1337 to 0.2490 | reported |
| `outcome_floor` | `near_4000__ey0__tiny` | control | 1-nearest-neighbour risks near 0.05 and 0.005, n = 4,000; the untreated mean: the floor pair 1e-9 | the lower end of the SD ratio to the fixed floor above 1.10 | SD ratio to the fixed floor 1.2761 to 1.3939 | pass |
| `outcome_floor` | `near_4000__ey1__auto` | diagnostic | 1-nearest-neighbour risks near 0.05 and 0.005, n = 4,000; the treated mean: the default floor | none. The row is a diagnostic and states no verdict | standardized bias 0.0787 to 0.1940 | reported |
| `outcome_floor` | `near_4000__ey1__fixed` | diagnostic | 1-nearest-neighbour risks near 0.05 and 0.005, n = 4,000; the treated mean: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.0805 to 0.1958 | reported |
| `outcome_floor` | `near_4000__ey1__tiny` | diagnostic | 1-nearest-neighbour risks near 0.05 and 0.005, n = 4,000; the treated mean: the floor pair 1e-9 | none. The row is a diagnostic and states no verdict | standardized bias 0.1697 to 0.2850 | reported |
| `outcome_floor` | `near_fixed__ate__auto` | positive | risks of 0.0002 and 0.9998, true risks and wrong propensity, n = 100,000; the difference: the default floor | the 99% interval of the standardized bias inside ±0.15 | standardized bias 0.0456 to 0.0999 | pass |
| `outcome_floor` | `near_fixed__ate__no_residual` | control | risks of 0.0002 and 0.9998, true risks and wrong propensity, n = 100,000; the difference: the default floor without its residual term | the 99% interval of the standardized bias wholly outside ±0.15 | standardized bias 0.5086 to 0.5629 | pass |
| `outcome_floor` | `near_fixed__ey0__auto` | diagnostic | risks of 0.0002 and 0.9998, true risks and wrong propensity, n = 100,000; the untreated mean: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.0274 to 0.0269 | reported |
| `outcome_floor` | `near_fixed__ey0__no_residual` | diagnostic | risks of 0.0002 and 0.9998, true risks and wrong propensity, n = 100,000; the untreated mean: the default floor without its residual term | none. The row is a diagnostic and states no verdict | standardized bias -0.0410 to 0.0133 | reported |
| `outcome_floor` | `near_fixed__ey1__auto` | diagnostic | risks of 0.0002 and 0.9998, true risks and wrong propensity, n = 100,000; the treated mean: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.0232 to 0.0311 | reported |
| `outcome_floor` | `near_fixed__ey1__no_residual` | diagnostic | risks of 0.0002 and 0.9998, true risks and wrong propensity, n = 100,000; the treated mean: the default floor without its residual term | none. The row is a diagnostic and states no verdict | standardized bias -0.0097 to 0.0447 | reported |
| `outcome_floor` | `pricing_2__ate__auto` | positive | 2-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000; the difference: the default floor | standardized bias inside ±0.25, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25 | standardized bias -0.0503 to 0.0357, coverage 0.9484 to 0.9659, mean-SE ratio 0.9941 to 1.0567 | pass |
| `outcome_floor` | `pricing_2__ate__narrow` | control | 2-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000; the difference: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.7549 to 0.7911 | pass |
| `outcome_floor` | `pricing_2__ate__wald` | diagnostic | 2-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000; the difference: the default floor with the default Wald interval | none. The row is a diagnostic and states no verdict | coverage 0.9432 to 0.9617, mean-SE ratio 1.0118 | reported |
| `outcome_floor` | `pricing_2__ate__wide` | diagnostic | 2-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000; the difference: the policy-weighted standard error times 1.40 | none. The row is a diagnostic and states no verdict | coverage 0.9918 to 0.9979, mean-SE ratio 1.4336 | reported |
| `outcome_floor` | `pricing_2__ey__auto` | positive | 2-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000; the mean under price_down: the default floor | standardized bias inside ±0.25, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25 | standardized bias -0.0559 to 0.0300, coverage 0.9481 to 0.9657, mean-SE ratio 0.9873 to 1.0524 | pass |
| `outcome_floor` | `pricing_2__ey__narrow` | control | 2-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000; the mean under price_down: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.7443 to 0.7811 | pass |
| `outcome_floor` | `pricing_2__ey__wald` | diagnostic | 2-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000; the mean under price_down: the default floor with the default Wald interval | none. The row is a diagnostic and states no verdict | coverage 0.9450 to 0.9632, mean-SE ratio 1.0052 | reported |
| `outcome_floor` | `pricing_2__ey__wide` | diagnostic | 2-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000; the mean under price_down: the policy-weighted standard error times 1.40 | none. The row is a diagnostic and states no verdict | coverage 0.9890 to 0.9963, mean-SE ratio 1.4269 | reported |
| `outcome_floor` | `pricing_5__ate__auto` | positive | 5-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000; the difference: the default floor | standardized bias inside ±0.25, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25, and the 99% coverage upper bound reaches 0.95 | standardized bias -0.0380 to 0.0285, coverage 0.9686 to 0.9793, mean-SE ratio 1.0924 to 1.1447 | pass |
| `outcome_floor` | `pricing_5__ate__narrow` | control | 5-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000; the difference: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.8064 to 0.8321 | pass |
| `outcome_floor` | `pricing_5__ate__wald` | control | 5-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000; the difference: the default floor with the default Wald interval | the 99% coverage upper bound must fall below 0.95 | coverage 0.9123 to 0.9303 | pass |
| `outcome_floor` | `pricing_5__ate__wide` | control | 5-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000; the difference: the policy-weighted standard error times 1.40 | the 99% SE-ratio lower bound must lie above 1.25 | mean-SE ratio 1.5307 to 1.6023 | pass |
| `outcome_floor` | `pricing_5__ey__auto` | positive | 5-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000; the mean under price_down: the default floor | standardized bias inside ±0.25, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25, and the 99% coverage upper bound reaches 0.95 | standardized bias -0.0420 to 0.0245, coverage 0.9773 to 0.9863, mean-SE ratio 1.1005 to 1.1522 | pass |
| `outcome_floor` | `pricing_5__ey__narrow` | control | 5-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000; the mean under price_down: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.8055 to 0.8313 | pass |
| `outcome_floor` | `pricing_5__ey__wald` | control | 5-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000; the mean under price_down: the default floor with the default Wald interval | the 99% coverage upper bound must fall below 0.95 | coverage 0.9055 to 0.9242 | pass |
| `outcome_floor` | `pricing_5__ey__wide` | control | 5-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000; the mean under price_down: the policy-weighted standard error times 1.40 | the 99% SE-ratio lower bound must lie above 1.25 | mean-SE ratio 1.5410 to 1.6138 | pass |
| `outcome_floor` | `rare__ate__auto` | positive | a binary outcome with risks 0.0001 and 0.02, true risks and wrong propensity, n = 20,000; the difference: the default floor | the 99% interval of the standardized bias inside ±0.15 | standardized bias -0.0665 to 0.0150 | pass |
| `outcome_floor` | `rare__ate__fixed` | control | a binary outcome with risks 0.0001 and 0.02, true risks and wrong propensity, n = 20,000; the difference: the floor pair 0.0005 and 0.9995, clipped after each step | the 99% interval of the standardized bias wholly outside ±0.15 | standardized bias -0.5704 to -0.4889 | pass |
| `outcome_floor` | `rare__ey0__auto` | positive | a binary outcome with risks 0.0001 and 0.02, true risks and wrong propensity, n = 20,000; the untreated mean: the default floor | the 99% interval of the standardized bias inside ±0.15 | standardized bias -0.0541 to 0.0274 | pass |
| `outcome_floor` | `rare__ey0__fixed` | diagnostic | a binary outcome with risks 0.0001 and 0.02, true risks and wrong propensity, n = 20,000; the untreated mean: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.2057 to 0.2872 | reported |
| `outcome_floor` | `rare__ey1__auto` | positive | a binary outcome with risks 0.0001 and 0.02, true risks and wrong propensity, n = 20,000; the treated mean: the default floor | the 99% interval of the standardized bias inside ±0.15 | standardized bias -0.0794 to 0.0021 | pass |
| `outcome_floor` | `rare__ey1__fixed` | control | a binary outcome with risks 0.0001 and 0.02, true risks and wrong propensity, n = 20,000; the treated mean: the floor pair 0.0005 and 0.9995, clipped after each step | the 99% interval of the standardized bias wholly outside ±0.15 | standardized bias -0.5124 to -0.4309 | pass |
| `outcome_floor` | `tree_1000__ate_t6__auto` | diagnostic | six visits and unpruned tree hazards, few events, n = 1,000; the risk difference by visit 6: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.0039 to 0.0903 | reported |
| `outcome_floor` | `tree_1000__ate_t6__fixed` | diagnostic | six visits and unpruned tree hazards, few events, n = 1,000; the risk difference by visit 6: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0049 to 0.0892 | reported |
| `outcome_floor` | `tree_1000__ate_t6__start` | diagnostic | six visits and unpruned tree hazards, few events, n = 1,000; the risk difference by visit 6: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias -1.8737 to -1.7796 | reported |
| `outcome_floor` | `tree_1000__ey0_t6__auto` | positive | six visits and unpruned tree hazards, few events, n = 1,000; the untreated risk by visit 6: the default floor | the 99% interval of the mean difference from the fixed floor, over the SD there, inside ±0.35 | mean difference from the fixed floor, in SDs -0.0049 to 0.0026 | pass |
| `outcome_floor` | `tree_1000__ey0_t6__fixed` | diagnostic | six visits and unpruned tree hazards, few events, n = 1,000; the untreated risk by visit 6: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.0150 to 0.1091 | reported |
| `outcome_floor` | `tree_1000__ey0_t6__start` | control | six visits and unpruned tree hazards, few events, n = 1,000; the untreated risk by visit 6: the untargeted plug-in | the 99% interval of the mean difference from the fixed floor, over the SD there, wholly outside ±0.35 | mean difference from the fixed floor, in SDs 1.3730 to 1.4650 | pass |
| `outcome_floor` | `tree_1000__ey1_t6__auto` | positive | six visits and unpruned tree hazards, few events, n = 1,000; the treated risk by visit 6: the default floor | the 99% interval of the mean difference from the fixed floor, over the SD there, inside ±0.35 | mean difference from the fixed floor, in SDs -0.0044 to 0.0055 | pass |
| `outcome_floor` | `tree_1000__ey1_t6__fixed` | diagnostic | six visits and unpruned tree hazards, few events, n = 1,000; the treated risk by visit 6: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.0975 to 0.1916 | reported |
| `outcome_floor` | `tree_1000__ey1_t6__start` | diagnostic | six visits and unpruned tree hazards, few events, n = 1,000; the treated risk by visit 6: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias -0.3470 to -0.2529 | reported |
| `outcome_floor` | `tree_1000__fit__auto` | positive | six visits and unpruned tree hazards, few events, n = 1,000; the largest risk of the fit: the default floor | the upper limits of the rate of runaways at most 1% and of converged runaways at most 0.5%, and a share of converged fits no more than 5 points below that at the fixed floor | runaway rate 0 to 0.0015, converged runaway rate 0 to 0.0015, converged share minus that at the fixed floor -0.0022 to 0.0082 | pass |
| `outcome_floor` | `tree_1000__fit__fixed` | diagnostic | six visits and unpruned tree hazards, few events, n = 1,000; the largest risk of the fit: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.1331 to 0.2272 | reported |
| `outcome_floor` | `tree_1000__fit__start` | diagnostic | six visits and unpruned tree hazards, few events, n = 1,000; the largest risk of the fit: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias -0.0907 to 0.0034 | reported |
| `outcome_floor` | `tree_2000__ate_t6__auto` | diagnostic | six visits and unpruned tree hazards, few events, n = 2,000; the risk difference by visit 6: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.0777 to 0.0164 | reported |
| `outcome_floor` | `tree_2000__ate_t6__fixed` | diagnostic | six visits and unpruned tree hazards, few events, n = 2,000; the risk difference by visit 6: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0868 to 0.0073 | reported |
| `outcome_floor` | `tree_2000__ate_t6__start` | diagnostic | six visits and unpruned tree hazards, few events, n = 2,000; the risk difference by visit 6: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias -2.1639 to -2.0698 | reported |
| `outcome_floor` | `tree_2000__ey0_t6__auto` | positive | six visits and unpruned tree hazards, few events, n = 2,000; the untreated risk by visit 6: the default floor | the 99% interval of the mean difference from the fixed floor, over the SD there, inside ±0.35 | mean difference from the fixed floor, in SDs -0.0118 to 0.0282 | pass |
| `outcome_floor` | `tree_2000__ey0_t6__fixed` | diagnostic | six visits and unpruned tree hazards, few events, n = 2,000; the untreated risk by visit 6: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.0641 to 0.1582 | reported |
| `outcome_floor` | `tree_2000__ey0_t6__start` | control | six visits and unpruned tree hazards, few events, n = 2,000; the untreated risk by visit 6: the untargeted plug-in | the 99% interval of the mean difference from the fixed floor, over the SD there, wholly outside ±0.35 | mean difference from the fixed floor, in SDs 1.6232 to 1.7121 | pass |
| `outcome_floor` | `tree_2000__ey1_t6__auto` | positive | six visits and unpruned tree hazards, few events, n = 2,000; the treated risk by visit 6: the default floor | the 99% interval of the mean difference from the fixed floor, over the SD there, inside ±0.35 | mean difference from the fixed floor, in SDs 0.0141 to 0.0342 | pass |
| `outcome_floor` | `tree_2000__ey1_t6__fixed` | diagnostic | six visits and unpruned tree hazards, few events, n = 2,000; the treated risk by visit 6: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.0325 to 0.1266 | reported |
| `outcome_floor` | `tree_2000__ey1_t6__start` | diagnostic | six visits and unpruned tree hazards, few events, n = 2,000; the treated risk by visit 6: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias -0.4045 to -0.3104 | reported |
| `outcome_floor` | `tree_2000__fit__auto` | positive | six visits and unpruned tree hazards, few events, n = 2,000; the largest risk of the fit: the default floor | the upper limits of the rate of runaways at most 1% and of converged runaways at most 0.5%, and a share of converged fits no more than 5 points below that at the fixed floor | runaway rate 0 to 0.0015, converged runaway rate 0 to 0.0015, converged share minus that at the fixed floor 0.0923 to 0.1277 | pass |
| `outcome_floor` | `tree_2000__fit__fixed` | diagnostic | six visits and unpruned tree hazards, few events, n = 2,000; the largest risk of the fit: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.0424 to 0.1365 | reported |
| `outcome_floor` | `tree_2000__fit__start` | diagnostic | six visits and unpruned tree hazards, few events, n = 2,000; the largest risk of the fit: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias -0.2788 to -0.1847 | reported |
| `outcome_floor` | `tree_4000__ate_t6__auto` | diagnostic | six visits and unpruned tree hazards, hazards lower by a factor of 7.4, n = 4,000; the risk difference by visit 6: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.0922 to 0.0019 | reported |
| `outcome_floor` | `tree_4000__ate_t6__fixed` | diagnostic | six visits and unpruned tree hazards, hazards lower by a factor of 7.4, n = 4,000; the risk difference by visit 6: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0776 to 0.0165 | reported |
| `outcome_floor` | `tree_4000__ate_t6__start` | diagnostic | six visits and unpruned tree hazards, hazards lower by a factor of 7.4, n = 4,000; the risk difference by visit 6: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias -1.7105 to -1.6164 | reported |
| `outcome_floor` | `tree_4000__ey0_t6__auto` | positive | six visits and unpruned tree hazards, hazards lower by a factor of 7.4, n = 4,000; the untreated risk by visit 6: the default floor | the 99% interval of the mean difference from the fixed floor, over the SD there, inside ±0.35 | mean difference from the fixed floor, in SDs 0.0719 to 0.1156 | pass |
| `outcome_floor` | `tree_4000__ey0_t6__fixed` | diagnostic | six visits and unpruned tree hazards, hazards lower by a factor of 7.4, n = 4,000; the untreated risk by visit 6: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.0446 to 0.1387 | reported |
| `outcome_floor` | `tree_4000__ey0_t6__start` | control | six visits and unpruned tree hazards, hazards lower by a factor of 7.4, n = 4,000; the untreated risk by visit 6: the untargeted plug-in | the 99% interval of the mean difference from the fixed floor, over the SD there, wholly outside ±0.35 | mean difference from the fixed floor, in SDs 1.1585 to 1.2554 | pass |
| `outcome_floor` | `tree_4000__ey1_t6__auto` | positive | six visits and unpruned tree hazards, hazards lower by a factor of 7.4, n = 4,000; the treated risk by visit 6: the default floor | the 99% interval of the mean difference from the fixed floor, over the SD there, inside ±0.35 | mean difference from the fixed floor, in SDs 0.0855 to 0.1372 | pass |
| `outcome_floor` | `tree_4000__ey1_t6__fixed` | diagnostic | six visits and unpruned tree hazards, hazards lower by a factor of 7.4, n = 4,000; the treated risk by visit 6: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.0384 to 0.1326 | reported |
| `outcome_floor` | `tree_4000__ey1_t6__start` | diagnostic | six visits and unpruned tree hazards, hazards lower by a factor of 7.4, n = 4,000; the treated risk by visit 6: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias -0.3417 to -0.2476 | reported |
| `outcome_floor` | `tree_4000__fit__auto` | positive | six visits and unpruned tree hazards, hazards lower by a factor of 7.4, n = 4,000; the largest risk of the fit: the default floor | the upper limits of the rate of runaways at most 1% and of converged runaways at most 0.5%, and a share of converged fits no more than 5 points below that at the fixed floor | runaway rate 0 to 0.0015, converged runaway rate 0 to 0.0015, converged share minus that at the fixed floor 0.5505 to 0.5928 | pass |
| `outcome_floor` | `tree_4000__fit__fixed` | diagnostic | six visits and unpruned tree hazards, hazards lower by a factor of 7.4, n = 4,000; the largest risk of the fit: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.1723 to 0.2664 | reported |
| `outcome_floor` | `tree_4000__fit__start` | diagnostic | six visits and unpruned tree hazards, hazards lower by a factor of 7.4, n = 4,000; the largest risk of the fit: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias 0.0953 to 0.1894 | reported |
| `outcome_floor` | `tree_causes__a0_death_t1__auto` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of death by visit 1, untreated: the default floor | none. The row is a diagnostic and states no verdict | standardized bias 0.2537 to 0.3478 | reported |
| `outcome_floor` | `tree_causes__a0_death_t1__fixed` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of death by visit 1, untreated: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.2706 to 0.3647 | reported |
| `outcome_floor` | `tree_causes__a0_death_t1__start` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of death by visit 1, untreated: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias 0.0348 to 0.1289 | reported |
| `outcome_floor` | `tree_causes__a0_death_t3__auto` | positive | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of death by visit 3, untreated: the default floor | the 99% interval of the mean difference from the fixed floor, over the SD there, inside ±0.35 | mean difference from the fixed floor, in SDs -0.0092 to 0.0223 | pass |
| `outcome_floor` | `tree_causes__a0_death_t3__fixed` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of death by visit 3, untreated: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.2243 to 0.3184 | reported |
| `outcome_floor` | `tree_causes__a0_death_t3__start` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of death by visit 3, untreated: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias 0.5226 to 0.6167 | reported |
| `outcome_floor` | `tree_causes__a0_relapse_t1__auto` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of relapse by visit 1, untreated: the default floor | none. The row is a diagnostic and states no verdict | standardized bias 0.2988 to 0.3929 | reported |
| `outcome_floor` | `tree_causes__a0_relapse_t1__fixed` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of relapse by visit 1, untreated: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.2378 to 0.3319 | reported |
| `outcome_floor` | `tree_causes__a0_relapse_t1__start` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of relapse by visit 1, untreated: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias 0.6544 to 0.7485 | reported |
| `outcome_floor` | `tree_causes__a0_relapse_t3__auto` | positive | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of relapse by visit 3, untreated: the default floor | the 99% interval of the mean difference from the fixed floor, over the SD there, inside ±0.35 | mean difference from the fixed floor, in SDs -0.0122 to 0.0091 | pass |
| `outcome_floor` | `tree_causes__a0_relapse_t3__fixed` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of relapse by visit 3, untreated: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.0507 to 0.1448 | reported |
| `outcome_floor` | `tree_causes__a0_relapse_t3__start` | control | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of relapse by visit 3, untreated: the untargeted plug-in | the 99% interval of the mean difference from the fixed floor, over the SD there, wholly outside ±0.35 | mean difference from the fixed floor, in SDs 1.0975 to 1.1911 | pass |
| `outcome_floor` | `tree_causes__fit__auto` | positive | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the largest risk of the fit: the default floor | the upper limits of the rate of runaways at most 1% and of converged runaways at most 0.5%, and a share of converged fits no more than 5 points below that at the fixed floor | runaway rate 0 to 0.0015, converged runaway rate 0 to 0.0015, converged share minus that at the fixed floor 0.0052 to 0.0141 | pass |
| `outcome_floor` | `tree_causes__fit__fixed` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the largest risk of the fit: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.3511 to -0.2570 | reported |
| `outcome_floor` | `tree_causes__fit__start` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the largest risk of the fit: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias -0.2508 to -0.1567 | reported |
| `outcome_floor` | `tree_causes__sep_death_t1__auto` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of death by visit 1, under the separable plan: the default floor | none. The row is a diagnostic and states no verdict | standardized bias 0.2537 to 0.3478 | reported |
| `outcome_floor` | `tree_causes__sep_death_t1__fixed` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of death by visit 1, under the separable plan: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.2706 to 0.3647 | reported |
| `outcome_floor` | `tree_causes__sep_death_t1__start` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of death by visit 1, under the separable plan: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias 0.0348 to 0.1289 | reported |
| `outcome_floor` | `tree_causes__sep_death_t3__auto` | positive | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of death by visit 3, under the separable plan: the default floor | the 99% interval of the mean difference from the fixed floor, over the SD there, inside ±0.35 | mean difference from the fixed floor, in SDs 0.0280 to 0.0600 | pass |
| `outcome_floor` | `tree_causes__sep_death_t3__fixed` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of death by visit 3, under the separable plan: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.1814 to 0.2755 | reported |
| `outcome_floor` | `tree_causes__sep_death_t3__start` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of death by visit 3, under the separable plan: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias 0.5739 to 0.6680 | reported |
| `outcome_floor` | `tree_causes__sep_relapse_t1__auto` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of relapse by visit 1, under the separable plan: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.0721 to 0.0221 | reported |
| `outcome_floor` | `tree_causes__sep_relapse_t1__fixed` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of relapse by visit 1, under the separable plan: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0982 to -0.0041 | reported |
| `outcome_floor` | `tree_causes__sep_relapse_t1__start` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of relapse by visit 1, under the separable plan: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias -0.0758 to 0.0183 | reported |
| `outcome_floor` | `tree_causes__sep_relapse_t3__auto` | positive | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of relapse by visit 3, under the separable plan: the default floor | the 99% interval of the mean difference from the fixed floor, over the SD there, inside ±0.35 | mean difference from the fixed floor, in SDs -0.1476 to -0.1147 | pass |
| `outcome_floor` | `tree_causes__sep_relapse_t3__fixed` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of relapse by visit 3, under the separable plan: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.3546 to -0.2605 | reported |
| `outcome_floor` | `tree_causes__sep_relapse_t3__start` | diagnostic | two causes over three visits, unpruned tree hazards and the separable walk, n = 6,000; the risk of relapse by visit 3, under the separable plan: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias -0.2827 to -0.1886 | reported |
| `outcome_floor` | `tree_early__ate_t1__auto` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the risk difference by visit 1: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.1412 to -0.0470 | reported |
| `outcome_floor` | `tree_early__ate_t1__fixed` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the risk difference by visit 1: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.1199 to -0.0258 | reported |
| `outcome_floor` | `tree_early__ate_t1__start` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the risk difference by visit 1: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias -0.6479 to -0.5538 | reported |
| `outcome_floor` | `tree_early__ate_t4__auto` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the risk difference by visit 4: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.0329 to 0.0613 | reported |
| `outcome_floor` | `tree_early__ate_t4__fixed` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the risk difference by visit 4: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0395 to 0.0546 | reported |
| `outcome_floor` | `tree_early__ate_t4__start` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the risk difference by visit 4: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias -0.7790 to -0.6849 | reported |
| `outcome_floor` | `tree_early__ey0_t1__auto` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the untreated risk by visit 1: the default floor | none. The row is a diagnostic and states no verdict | standardized bias 0.1508 to 0.2450 | reported |
| `outcome_floor` | `tree_early__ey0_t1__fixed` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the untreated risk by visit 1: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.1343 to 0.2284 | reported |
| `outcome_floor` | `tree_early__ey0_t1__start` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the untreated risk by visit 1: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias 0.7206 to 0.8147 | reported |
| `outcome_floor` | `tree_early__ey0_t4__auto` | positive | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the untreated risk by visit 4: the default floor | the 99% interval of the mean difference from the fixed floor, over the SD there, inside ±0.35 | mean difference from the fixed floor, in SDs -0.0081 to -0.0013 | pass |
| `outcome_floor` | `tree_early__ey0_t4__fixed` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the untreated risk by visit 4: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0471 to 0.0470 | reported |
| `outcome_floor` | `tree_early__ey0_t4__start` | control | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the untreated risk by visit 4: the untargeted plug-in | the 99% interval of the mean difference from the fixed floor, over the SD there, wholly outside ±0.35 | mean difference from the fixed floor, in SDs 1.0141 to 1.1027 | pass |
| `outcome_floor` | `tree_early__ey1_t1__auto` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the treated risk by visit 1: the default floor | none. The row is a diagnostic and states no verdict | standardized bias 0.0668 to 0.1609 | reported |
| `outcome_floor` | `tree_early__ey1_t1__fixed` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the treated risk by visit 1: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.0877 to 0.1818 | reported |
| `outcome_floor` | `tree_early__ey1_t1__start` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the treated risk by visit 1: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias 0.1504 to 0.2445 | reported |
| `outcome_floor` | `tree_early__ey1_t4__auto` | positive | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the treated risk by visit 4: the default floor | the 99% interval of the mean difference from the fixed floor, over the SD there, inside ±0.35 | mean difference from the fixed floor, in SDs 0.000542 to 0.0094 | pass |
| `outcome_floor` | `tree_early__ey1_t4__fixed` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the treated risk by visit 4: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0350 to 0.0591 | reported |
| `outcome_floor` | `tree_early__ey1_t4__start` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the treated risk by visit 4: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias 0.0020 to 0.0961 | reported |
| `outcome_floor` | `tree_early__fit__auto` | positive | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the largest risk of the fit: the default floor | the upper limits of the rate of runaways at most 1% and of converged runaways at most 0.5%, and a share of converged fits no more than 5 points below that at the fixed floor | runaway rate 0 to 0.0015, converged runaway rate 0 to 0.0015, converged share minus that at the fixed floor 0.1877 to 0.2223 | pass |
| `outcome_floor` | `tree_early__fit__fixed` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the largest risk of the fit: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0350 to 0.0591 | reported |
| `outcome_floor` | `tree_early__fit__start` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, n = 12,000; the largest risk of the fit: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias 0.0020 to 0.0961 | reported |
| `outcome_floor` | `tree_onestep__ate_t1__auto` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the risk difference by visit 1: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.1371 to -0.0430 | reported |
| `outcome_floor` | `tree_onestep__ate_t1__fixed` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the risk difference by visit 1: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.1236 to -0.0295 | reported |
| `outcome_floor` | `tree_onestep__ate_t1__start` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the risk difference by visit 1: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias -0.6616 to -0.5675 | reported |
| `outcome_floor` | `tree_onestep__ate_t4__auto` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the risk difference by visit 4: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.0092 to 0.0849 | reported |
| `outcome_floor` | `tree_onestep__ate_t4__fixed` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the risk difference by visit 4: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0123 to 0.0819 | reported |
| `outcome_floor` | `tree_onestep__ate_t4__start` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the risk difference by visit 4: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias -0.7473 to -0.6532 | reported |
| `outcome_floor` | `tree_onestep__ey0_t1__auto` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the untreated risk by visit 1: the default floor | none. The row is a diagnostic and states no verdict | standardized bias 0.1289 to 0.2230 | reported |
| `outcome_floor` | `tree_onestep__ey0_t1__fixed` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the untreated risk by visit 1: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.1110 to 0.2051 | reported |
| `outcome_floor` | `tree_onestep__ey0_t1__start` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the untreated risk by visit 1: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias 0.6554 to 0.7495 | reported |
| `outcome_floor` | `tree_onestep__ey0_t4__auto` | positive | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the untreated risk by visit 4: the default floor | the 99% interval of the mean difference from the fixed floor, over the SD there, inside ±0.35 | mean difference from the fixed floor, in SDs -0.000954 to 0.0022 | pass |
| `outcome_floor` | `tree_onestep__ey0_t4__fixed` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the untreated risk by visit 4: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0568 to 0.0373 | reported |
| `outcome_floor` | `tree_onestep__ey0_t4__start` | control | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the untreated risk by visit 4: the untargeted plug-in | the 99% interval of the mean difference from the fixed floor, over the SD there, wholly outside ±0.35 | mean difference from the fixed floor, in SDs 0.9794 to 1.0714 | pass |
| `outcome_floor` | `tree_onestep__ey1_t1__auto` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the treated risk by visit 1: the default floor | none. The row is a diagnostic and states no verdict | standardized bias 0.0555 to 0.1497 | reported |
| `outcome_floor` | `tree_onestep__ey1_t1__fixed` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the treated risk by visit 1: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.0536 to 0.1477 | reported |
| `outcome_floor` | `tree_onestep__ey1_t1__start` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the treated risk by visit 1: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias 0.0672 to 0.1613 | reported |
| `outcome_floor` | `tree_onestep__ey1_t4__auto` | positive | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the treated risk by visit 4: the default floor | the 99% interval of the mean difference from the fixed floor, over the SD there, inside ±0.35 | mean difference from the fixed floor, in SDs 0.0034 to 0.0085 | pass |
| `outcome_floor` | `tree_onestep__ey1_t4__fixed` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the treated risk by visit 4: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0022 to 0.0919 | reported |
| `outcome_floor` | `tree_onestep__ey1_t4__start` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the treated risk by visit 4: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias 0.0130 to 0.1071 | reported |
| `outcome_floor` | `tree_onestep__fit__auto` | positive | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the largest risk of the fit: the default floor | the upper limits of the rate of runaways at most 1% and of converged runaways at most 0.5%, and a share of converged fits no more than 5 points below that at the fixed floor | runaway rate 0 to 0.0015, converged runaway rate 0 to 0.0015, converged share minus that at the fixed floor -0.0141 to 0.0261 | pass |
| `outcome_floor` | `tree_onestep__fit__fixed` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the largest risk of the fit: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0022 to 0.0919 | reported |
| `outcome_floor` | `tree_onestep__fit__start` | diagnostic | four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every risk, n = 8,000; the largest risk of the fit: the untargeted plug-in | none. The row is a diagnostic and states no verdict | standardized bias 0.0131 to 0.1072 | reported |
| `outcome_floor` | `visits_fixed__ate__auto` | diagnostic | two treatment visits, risks of 0.0002 and 0.9998, true regressions, n = 20,000; the difference: the default floor | none. The row is a diagnostic and states no verdict | coverage 0.7666 to 0.8325, mean-SE ratio 0.8732 | reported |
| `outcome_floor` | `visits_fixed__ate__no_residual` | diagnostic | two treatment visits, risks of 0.0002 and 0.9998, true regressions, n = 20,000; the difference: the default floor without its residual term | none. The row is a diagnostic and states no verdict | coverage 0.4788 to 0.5610, mean-SE ratio 0.7564 | reported |
| `outcome_floor` | `visits_fixed__ey0__auto` | diagnostic | two treatment visits, risks of 0.0002 and 0.9998, true regressions, n = 20,000; the untreated mean: the default floor | none. The row is a diagnostic and states no verdict | coverage 0.9260 to 0.9636, mean-SE ratio 1.0146 | reported |
| `outcome_floor` | `visits_fixed__ey0__no_residual` | diagnostic | two treatment visits, risks of 0.0002 and 0.9998, true regressions, n = 20,000; the untreated mean: the default floor without its residual term | none. The row is a diagnostic and states no verdict | coverage 0.9237 to 0.9619, mean-SE ratio 1.0135 | reported |
| `outcome_floor` | `visits_fixed__ey1__auto` | diagnostic | two treatment visits, risks of 0.0002 and 0.9998, true regressions, n = 20,000; the treated mean: the default floor | none. The row is a diagnostic and states no verdict | coverage 0.9283 to 0.9652, mean-SE ratio 1.0198 | reported |
| `outcome_floor` | `visits_fixed__ey1__no_residual` | diagnostic | two treatment visits, risks of 0.0002 and 0.9998, true regressions, n = 20,000; the treated mean: the default floor without its residual term | none. The row is a diagnostic and states no verdict | coverage 0.9295 to 0.9661, mean-SE ratio 1.0189 | reported |
| `outcome_floor` | `visits_near__ate__auto` | diagnostic | two treatment visits, 1-nearest-neighbour regressions, n = 4,000; the difference: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.1240 to 0.0392 | reported |
| `outcome_floor` | `visits_near__ate__fixed` | diagnostic | two treatment visits, 1-nearest-neighbour regressions, n = 4,000; the difference: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.1248 to 0.0384 | reported |
| `outcome_floor` | `visits_near__ate__tiny` | diagnostic | two treatment visits, 1-nearest-neighbour regressions, n = 4,000; the difference: the floor pair 1e-9 | none. The row is a diagnostic and states no verdict | standardized bias -0.1679 to -0.0047 | reported |
| `outcome_floor` | `visits_near__ey0__auto` | diagnostic | two treatment visits, 1-nearest-neighbour regressions, n = 4,000; the untreated mean: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.0210 to 0.1422 | reported |
| `outcome_floor` | `visits_near__ey0__fixed` | diagnostic | two treatment visits, 1-nearest-neighbour regressions, n = 4,000; the untreated mean: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0195 to 0.1437 | reported |
| `outcome_floor` | `visits_near__ey0__tiny` | diagnostic | two treatment visits, 1-nearest-neighbour regressions, n = 4,000; the untreated mean: the floor pair 1e-9 | none. The row is a diagnostic and states no verdict | standardized bias 0.0797 to 0.2429 | reported |
| `outcome_floor` | `visits_near__ey1__auto` | diagnostic | two treatment visits, 1-nearest-neighbour regressions, n = 4,000; the treated mean: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.0462 to 0.1170 | reported |
| `outcome_floor` | `visits_near__ey1__fixed` | diagnostic | two treatment visits, 1-nearest-neighbour regressions, n = 4,000; the treated mean: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0447 to 0.1186 | reported |
| `outcome_floor` | `visits_near__ey1__tiny` | diagnostic | two treatment visits, 1-nearest-neighbour regressions, n = 4,000; the treated mean: the floor pair 1e-9 | none. The row is a diagnostic and states no verdict | standardized bias 0.0783 to 0.2416 | reported |
| `outcome_floor` | `visits_tree__ate__auto` | diagnostic | two treatment visits, unpruned tree regressions, n = 4,000; the difference: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.0655 to 0.0977 | reported |
| `outcome_floor` | `visits_tree__ate__fixed` | diagnostic | two treatment visits, unpruned tree regressions, n = 4,000; the difference: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0659 to 0.0973 | reported |
| `outcome_floor` | `visits_tree__ate__tiny` | diagnostic | two treatment visits, unpruned tree regressions, n = 4,000; the difference: the floor pair 1e-9 | none. The row is a diagnostic and states no verdict | standardized bias -0.0917 to 0.0716 | reported |
| `outcome_floor` | `visits_tree__ey0__auto` | diagnostic | two treatment visits, unpruned tree regressions, n = 4,000; the untreated mean: the default floor | none. The row is a diagnostic and states no verdict | standardized bias -0.0609 to 0.1023 | reported |
| `outcome_floor` | `visits_tree__ey0__fixed` | diagnostic | two treatment visits, unpruned tree regressions, n = 4,000; the untreated mean: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias -0.0598 to 0.1034 | reported |
| `outcome_floor` | `visits_tree__ey0__tiny` | diagnostic | two treatment visits, unpruned tree regressions, n = 4,000; the untreated mean: the floor pair 1e-9 | none. The row is a diagnostic and states no verdict | standardized bias 0.0130 to 0.1763 | reported |
| `outcome_floor` | `visits_tree__ey1__auto` | diagnostic | two treatment visits, unpruned tree regressions, n = 4,000; the treated mean: the default floor | none. The row is a diagnostic and states no verdict | standardized bias 0.0085 to 0.1717 | reported |
| `outcome_floor` | `visits_tree__ey1__fixed` | diagnostic | two treatment visits, unpruned tree regressions, n = 4,000; the treated mean: the floor pair 0.0005 and 0.9995, clipped after each step | none. The row is a diagnostic and states no verdict | standardized bias 0.0100 to 0.1732 | reported |
| `outcome_floor` | `visits_tree__ey1__tiny` | diagnostic | two treatment visits, unpruned tree regressions, n = 4,000; the treated mean: the floor pair 1e-9 | none. The row is a diagnostic and states no verdict | standardized bias 0.1172 to 0.2805 | reported |
<!-- /generated -->

## Result

106 of the 108 gates pass, and all 23 controls fail as declared. The two red gates are the SE ratio
and the coverage of one estimate, the untreated risk by visit 1 in `hazard_fitted`.

**Bias.** At the default floor every gated standardized bias lies between -0.04 and 0.08. At the
fixed floor the untreated mean of `cost` is off by 5.2 SD, and that of `cost_visits` by 6.1 SD. The
difference in `rare` is off by 0.53 SD.

**Calibration.** The cost cell covers 0.955 to 0.960. Five of the six hazard estimates cover 0.938 to
0.951, with SE ratios of 0.969 to 1.010.

### The red cell

The untreated risk by visit 1 in `hazard_fitted` covers 0.9275 (99% interval 0.919 to 0.936), with an
SE ratio of 0.949 (0.927 to 0.973). About 20 of the 20,000 rows are untreated and have an event at that
visit. Unequal inverse probability weights leave the information of 13.4 events. The estimate is
unbiased, and so is this risk in `hazard`, where the bias of the floor would show. The declaration reads
that pattern as the number of events and not as the floor. A diagnosis after the run looked for a defect
and found none:

- **The floor does not cause it.** On 300 new samples, a floor of 1e-9 moves this estimate by at most
  0.0011 standard errors, and the fixed floor by at most 0.021. Coverage is 0.913 at all three
  (0.863 to 0.950).
- **Part of it needs no fit.** On the same 6,400 samples, the estimate built from the true nuisance
  functions covers 0.939, with an SE ratio of 0.958. That is about half of the lost coverage and most of
  the short standard error.
- **Targeting is what takes the cell past its limits.** The untargeted one-step estimate at the two fitted
  models covers 0.935, with an SE ratio of 0.957. It would pass both gates, and so would the oracle.
  Targeting costs another 0.75 points of coverage (standard error 0.16).
- **The cost of targeting shrinks as the sample grows.** Beside the one-step estimate, the
  published standard error is 0.56% shorter on 1,000 new samples of 20,000 rows, and 0.20% shorter on 400 of
  80,000. Coverage is 0.8 points lower at the first size (standard error 0.4) and 0.25 points higher at the
  second (0.4).
- **It fades with more events.** At 80,000 rows, with about 78 events, the published fit covers 0.951
  (0.935 to 0.964, on 1,600 new samples) with an SE ratio of 1.018 (0.977 to 1.071). On other samples the
  oracle covers 0.951 at that size and 0.947 at 320,000 rows, with SE ratios of 1.007 and 0.994.

This is the pattern of a finite-sample term and not of a wrong variance. The interval therefore stays as
it is, and the cell is published red. The [red-cell ledger](red-cells.md) names its owner. Two passing
intervals of the same cell sit on the same side of nominal: the untreated risk by visit 6 (coverage 0.930
to 0.946) and the difference by visit 1 (0.933 to 0.949).

**What a user sees.** Every one of the 1,000 new fits at 20,000 rows gave a `SparseInfluenceWarning` for this risk,
which says that the interval may under-cover. So did all 400 at 80,000 rows, where coverage is nominal. These fits also read
[`experimental`](../inference.md#inference-status), because no support row covers their configuration. The library's own check for few events is not the reason. It counts events by the observation
weights and not by the inverse probability weights, so it reads about 20 here and flags 1.4% of the fits,
while 17% have fewer than 10 events after inverse probability weighting.

The script and its tables are in
[`tests/diagnostics/x337_outcome_floor`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/diagnostics/x337_outcome_floor/red_cell.py).

### Learners that memorize

No fit of the six tree cells ran away. The default floor converges at least as often as the fixed
one in each, and in `tree_4000` for 75% of the fits against 18%. The gated means move by at most 0.13 SD.
With one nearest neighbour, the default floor widens the spread by 1% and 13%, where a floor of 1e-9
widens it by 33% and 76%.

Convergence says little in three cells, because few walks converge at either floor: 27% at the default
in `tree_early`, 43% in `tree_onestep` and 1.2% in `tree_causes`. Their evidence is the runaway rate
and the mean.

These cells gate stability, not accuracy, and the estimates of such learners are often poor at both floors:

- In `tree_causes` the library withholds the interval in 31% of the fits. Coverage counts those as
  misses and is 0.50 to 0.69. The separable risk of relapse by visit 3 is biased by -0.44 SD at the default
  floor and -0.31 SD at the fixed one.
- In `tree_4000` the default floor is worse for accuracy. The treated risk covers 0.901, against 0.936 at the
  fixed floor, and the untreated risk 0.919 against 0.933. Their biases are 0.16 and 0.18 SD against 0.09 SD.
- The untreated risk by visit 1 covers 0.891 in `tree_early` and 0.888 in `tree_onestep`.
- With one nearest neighbour the untreated mean covers 0.892 and 0.894.

### The policy-weighted interval

The policy-weighted interval covers 0.958 in `pricing_2`, and 0.982 and 0.974 in `pricing_5`. Its SE
ratios are 1.02 and 1.12 to 1.13, so it is wide at five nodes, by design. There the default Wald interval covers 0.915 and 0.922.

### Two visits with risks at both ends

`visits_fixed` carries no gate, and it shows a limit. With a wrong treatment model, the difference of
the two regimens keeps a bias of 0.38 SD at the default floor, and its interval covers 0.801. Without the
residual term of the rule the bias is 1.61 SD and coverage 0.520. The two means are nearly unbiased,
and the check for few events flags every fit, because fewer than 10 effective events decide one of its means.

## Fitting failures

No fit failed or was refused. The library withheld no interval that a calibration or policy gate reads.
It withheld 31% of those in `tree_causes`, and at most 0.3% of those by the first visit in the other
tree cells and of those in the nearest-neighbour cells. Each counts as a miss.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2000 | primary replications |
| `n` | 20000 | observations per primary replication |
| `max_standardized_bias` | 0.0247 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9550 | lowest measured primary coverage |
| `independent_tests_total` | 3 | implementation-estimand tests against known truth |
| `independent_tests_passed` | 3 | of those, passing |
| `property_cells_total` | 75 | property cells with a verdict |
| `property_cells_passed` | 74 | of those, passing |
| `property_cells_reported` | 135 | property cells reported without a verdict |
| `subject_failures` | 0 | primary replications lost to a fitting failure |
| `properties[outcome_floor/cost_fitted__ey1__auto]:coverage` | 0.9545 | `cost_fitted`, the treated mean, coverage |
| `properties[outcome_floor/cost_fitted__ey0__auto]:coverage` | 0.9602 | `cost_fitted`, the untreated mean, coverage |
| `properties[outcome_floor/cost_fitted__ate__auto]:coverage` | 0.9585 | `cost_fitted`, the difference, coverage |
| `properties[outcome_floor/hazard_fitted__ey1_t1__auto]:coverage` | 0.9511 | `hazard_fitted`, the treated risk by visit 1, coverage |
| `properties[outcome_floor/hazard_fitted__ey0_t1__auto]:coverage` | 0.9275 | `hazard_fitted`, the untreated risk by visit 1, coverage |
| `properties[outcome_floor/hazard_fitted__ate_t1__auto]:coverage` | 0.9414 | `hazard_fitted`, the difference by visit 1, coverage |
| `properties[outcome_floor/hazard_fitted__ey1_t6__auto]:coverage` | 0.9514 | `hazard_fitted`, the treated risk by visit 6, coverage |
| `properties[outcome_floor/hazard_fitted__ey0_t6__auto]:coverage` | 0.9384 | `hazard_fitted`, the untreated risk by visit 6, coverage |
| `properties[outcome_floor/hazard_fitted__ate_t6__auto]:coverage` | 0.9461 | `hazard_fitted`, the difference by visit 6, coverage |
| `properties[outcome_floor/hazard_fitted__ey0_t1__auto]:se_ratio` | 0.9487 | `hazard_fitted`, the untreated risk by visit 1, SE ratio, red |
| `properties[outcome_floor/pricing_2__ey__auto]:coverage` | 0.9575 | `pricing_2`, the mean, coverage of the policy-weighted interval |
| `properties[outcome_floor/pricing_2__ey__wald]:coverage` | 0.9547 | `pricing_2`, the mean, coverage of the default Wald interval |
| `properties[outcome_floor/pricing_2__ate__auto]:coverage` | 0.9578 | `pricing_2`, the difference, coverage of the policy-weighted interval |
| `properties[outcome_floor/pricing_2__ate__wald]:coverage` | 0.9531 | `pricing_2`, the difference, coverage of the default Wald interval |
| `properties[outcome_floor/pricing_5__ey__auto]:coverage` | 0.9822 | `pricing_5`, the mean, coverage of the policy-weighted interval |
| `properties[outcome_floor/pricing_5__ey__wald]:coverage` | 0.9152 | `pricing_5`, the mean, coverage of the default Wald interval |
| `properties[outcome_floor/pricing_5__ate__auto]:coverage` | 0.9743 | `pricing_5`, the difference, coverage of the policy-weighted interval |
| `properties[outcome_floor/pricing_5__ate__wald]:coverage` | 0.9217 | `pricing_5`, the difference, coverage of the default Wald interval |
| `properties[outcome_floor/visits_fixed__ey1__auto]:coverage` | 0.9490 | `visits_fixed`, the treated mean, coverage, reported |
| `properties[outcome_floor/visits_fixed__ey0__auto]:coverage` | 0.9470 | `visits_fixed`, the untreated mean, coverage, reported |
| `properties[outcome_floor/visits_fixed__ate__auto]:coverage` | 0.8010 | `visits_fixed`, the difference, coverage, reported |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:standardized_bias` | 0.2500 | bias margin of the generic accuracy row, in empirical standard deviations |
| `margin:alpha` | 0.0500 | nominal size of the intervals |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:subject_failure_bound` | 0 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 0 | the same bound, in primary replications |
| `margin:type_i_ceiling` | 0.1000 | the rate a size cell must bound |

## Limitations

| limit | what it means for use |
| --- | --- |
| few events under unequal weights | with about 20 events, worth 13 after inverse probability weighting, an interval covered 0.93. The check for few events does not count those weights. A `SparseInfluenceWarning` does, but it also fires where coverage is nominal |
| two visits, risks near 0 and 1 | if the treatment model is wrong, the difference of two regimens can keep a bias of 0.4 SD |
| learners that memorize | the floor keeps the fit stable. It does not make the interval of an unpruned tree cover |
| wrong treatment models | the bias cells measure the estimate and not its interval |
| one-step and two-cause walks | measured with trees only, for stability |
| clusters | no cell has them. The floor counts rows, not clusters |

## Scope of the checks

The fitted hazard check used a pooled hazard over six visits. It gives no evidence for a five-node
pricing policy.

Variance='policy_weighted' (outcome-floor-targeting): calibrated, SE ratio 1.019 to 1.024,
coverage 0.958. Validated with an exact or known ratio. With a learned ratio the outcome model
must be consistent.

## Reproduction

`tests/canonical/outcome_floor_targeting/regenerate.py` is the run, in three shards. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/outcome_floor_targeting/manifest.json)
records the commit, the seeds and the artifact hashes, and
[`properties.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/outcome_floor_targeting/properties.csv)
holds every cell's measured row.

The study was declared under the `gated` policy and is published under `reporting` because of the red
cell. The shards ran before that change. The merge accepts no other difference in the study's code.
Later edits of its modules guard an empty cell and choose the cells of a test, and `gates.csv` recomputes unchanged.
No sample was refitted and no threshold moved.

# Local calibration of continuous-time survival curves

This study validates a test that `cleverly` prints about a `ContinuousSurvivalTMLE` fit's own
nuisance curves, not any learner. `cleverly.survival.diagnostics.local_calibration(result)` reads
each row's censored PIT contribution to ten bins, which under a calibrated curve has mean $1/10$
in every bin given the row's arm and baseline covariates. It splits the rows in half, regresses
each bin's mass on the arm and the covariates on one half with the default regressor, and on the
other half studentizes the mean of $(c_i - 1/10)^\top (\hat r(X_i) - 1/10)$, one-sided.
[Local calibration of the fitted curves](../continuous-time-survival.md#local-calibration-of-the-fitted-curves)
defines the reading and what it cannot show.

The study asks three questions of each run. Does the test hold its 5% level when the curve's
model is correct, on the fitted curves and on the true ones? Does it reject a curve that omits an
interaction between covariates, the miss that the global [censored PIT](survival-calibration-continuous.md)
does not see? Does its power run through the covariates rather than through the split?

**No canonical implementation is compared.** No maintained package computes a censored local
calibration test. This is Python property evidence only: the zero-row equivalence artifact records
the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| covariates and treatment | $L_1, L_2 \sim N(0, 1)$ and $L_3 \sim \text{Bernoulli}(0.5)$; $\operatorname{logit} P(A = 1 \mid L) = 0.3 L_1 - 0.4 L_2 + 0.3 L_3$ |
| correct laws | the [censored PIT study's](survival-calibration-continuous.md#what-was-tested) laws C (one cause), Cc (a competing cause) and Ch (heavy censoring), with main-terms Weibull-type hazards, so a main-terms Cox model of each hazard is correctly specified |
| wrong laws | INT55: C with $0.55 L_1 L_2$ added to the event $\eta$; INT55c: the same with Cc's competing cause and $0.7 L_1 L_2$; CINT: C with $0.55 L_1 L_2$ added to the censoring $\eta_c$; CINTc: the same with the competing cause. Each is fitted with main terms, so the fitted curve omits the interaction. The censored PIT study's INT, INTc, NPH and CW are read as well |
| fit | `ContinuousSurvivalTMLE((t80,), cross_fit=True, n_folds=10)` with `CoxHazard("main")` as the only hazard and censoring learner and a main-terms logistic treatment model, $n = 2000$; $t_{80}$ is each law's 80th percentile of the observed time. The nuisances are fitted on the window up to $t_{80}$ |
| reading | the shipped `local_calibration` path with the default regressor and the fit's own split seed, ten bins, rejection at $p < 0.05$; a withheld test counts as a rejection in a size or control reading and as none in a power or mutation reading. Each fit is also read by the global censored PIT |
| size cells | F1 to F3 on laws C, Cc and Ch, 3,000 fits each; O1 to O3 read the same laws' true curves with no fit, 3,000 draws each. Each run passes at a 95% Wilson upper limit of at most 0.075 |
| power cells | D1 and D2 (INT55, INT55c) on the survival run, D3 and D4 (CINT, CINTc) on the censoring run, 1,000 fits each, pass at a Wilson lower limit of at least 0.75 |
| readings | D5 and D5c (INT, INTc, 500 fits), D6 (NPH) and D7 (CW, 1,000 fits), the other run of D1 to D4, and L1, law C at $n = 8000$ (500 fits); no verdict, but a correctly specified run with a Wilson lower limit above 0.075 is a defect suspect |
| mutation control | M1: law C's true curves read with the regression fitted on the rows it tests, 500 draws, passes at a Wilson lower limit of at least 0.90 on each run |
| covariate control | M2: D1's fits read again with the covariates' rows permuted, 1,000 fits, passes at a Wilson upper limit of at most 0.20: D1's power must run through the covariates |
| primary phase | 1,000 fits of law C reporting the risk difference at $t_{80} = 1.29545$ against its exact value $-0.125039$, a sanity row on the fit whose curves the test reads |
| seeds | `seed=2026120631` and `resampling_seed=2026120632`; each cell draws from its own named stream |
| policy | `gated` |

The laws, interaction sizes, cells, gates and seeds were fixed before the run in
`tests/studies/survival_calibration_local.py` and `tests/studies/_survival_calibration_laws.py`,
and `tests/unit/test_survival_calibration_local_design.py` pins the design numbers. A pilot (P0,
`tests/studies/survival_calibration_local_p0.json`) fixed INT55c, CINT and CINTc at the
smallest candidate size whose broken run the test rejected in at least 0.85 of 200 windowed fits;
INT55 kept 0.55, which an earlier pilot had read on every fit. On P0's fits the global censored
PIT rejected the selected laws' broken runs in at most 3.5% of fits.

A first declared run fitted every nuisance hazard on all follow-up, past the target time. A
library fix fits them on the window up to it ([Calibration of the fitted curves](../continuous-time-survival.md#calibration-of-the-fitted-curves)),
so that run stands as a pilot only, and the study was rerun in full on the windowed fits after P0
reran under the same rule and selected the same sizes. The oracle cells O1 to O3 and the mutation
M1 read no fit, and all 28,000 of their property rows reproduced the earlier run's exactly in
every column but the timing.

## Accuracy against known truth

The primary phase checks the fit whose curves the test reads. It does not calibrate the test.

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law C: Weibull-type event and censoring hazards with log hazards linear in L1, L2, L3 and the treatment, n = 2,000 | `ate_regimen[1 vs 0 @ t=1.29545]` | the risk difference at t80 = 1.29545 between treatment and no treatment, exactly -0.125039 | `cleverly` `ContinuousSurvivalTMLE`, ten-fold cross-fitted with main-terms Cox hazard and censoring models, the primary phase of the local calibration study: a sanity row on the law that no verdict reads | -0.0022 to 0.0024 | 0.9460 | 0.9660 | pass |
<!-- /generated -->

## Theory properties

A `censored_pit_local` cell is named by its cell, then its run: `survival`, `censoring`, or
`either`, the share of fits in which either run rejects. Each verdict reads the Wilson interval of
the cell's rejection count.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `censored_pit_local` | `D1__censoring` | diagnostic | law INT55 (an L1 L2 interaction of size 0.55 in the event hazard), fitted with main terms: the rejection rate at 5% of the local test of the censoring curve | reported with no verdict | rejections 21 of 1000, rate 0.0210 | reported |
| `censored_pit_local` | `D1__either` | diagnostic | law INT55 (an L1 L2 interaction of size 0.55 in the event hazard), fitted with main terms: the share of fits in which either run rejects | reported with no verdict | rejections 993 of 1000, rate 0.9930 | reported |
| `censored_pit_local` | `D1__survival` | positive | law INT55 (an L1 L2 interaction of size 0.55 in the event hazard), fitted with main terms: the rejection rate at 5% of the local test of the all-cause survival curve | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 993 of 1000, rate 0.9930 | pass |
| `censored_pit_local` | `D2__censoring` | diagnostic | law INT55c, INT55 with a competing cause and an interaction of size 0.7: the rejection rate at 5% of the local test of the censoring curve | reported with no verdict | rejections 32 of 1000, rate 0.0320 | reported |
| `censored_pit_local` | `D2__either` | diagnostic | law INT55c, INT55 with a competing cause and an interaction of size 0.7: the share of fits in which either run rejects | reported with no verdict | rejections 871 of 1000, rate 0.8710 | reported |
| `censored_pit_local` | `D2__survival` | positive | law INT55c, INT55 with a competing cause and an interaction of size 0.7: the rejection rate at 5% of the local test of the all-cause survival curve | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 870 of 1000, rate 0.8700 | pass |
| `censored_pit_local` | `D3__censoring` | positive | law CINT (an L1 L2 interaction of size 0.55 in the censoring hazard), fitted with main terms: the rejection rate at 5% of the local test of the censoring curve | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 978 of 1000, rate 0.9780 | pass |
| `censored_pit_local` | `D3__either` | diagnostic | law CINT (an L1 L2 interaction of size 0.55 in the censoring hazard), fitted with main terms: the share of fits in which either run rejects | reported with no verdict | rejections 978 of 1000, rate 0.9780 | reported |
| `censored_pit_local` | `D3__survival` | diagnostic | law CINT (an L1 L2 interaction of size 0.55 in the censoring hazard), fitted with main terms: the rejection rate at 5% of the local test of the all-cause survival curve | reported with no verdict | rejections 27 of 1000, rate 0.0270 | reported |
| `censored_pit_local` | `D4__censoring` | positive | law CINTc, CINT with a competing cause: the rejection rate at 5% of the local test of the censoring curve | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 935 of 1000, rate 0.9350 | pass |
| `censored_pit_local` | `D4__either` | diagnostic | law CINTc, CINT with a competing cause: the share of fits in which either run rejects | reported with no verdict | rejections 936 of 1000, rate 0.9360 | reported |
| `censored_pit_local` | `D4__survival` | diagnostic | law CINTc, CINT with a competing cause: the rejection rate at 5% of the local test of the all-cause survival curve | reported with no verdict | rejections 25 of 1000, rate 0.0250 | reported |
| `censored_pit_local` | `D5__censoring` | diagnostic | law INT (an L1 L2 interaction of size 1 in the event hazard), fitted with main terms: the rejection rate at 5% of the local test of the censoring curve | reported with no verdict | rejections 19 of 500, rate 0.0380 | reported |
| `censored_pit_local` | `D5__either` | diagnostic | law INT (an L1 L2 interaction of size 1 in the event hazard), fitted with main terms: the share of fits in which either run rejects | reported with no verdict | rejections 500 of 500, rate 1 | reported |
| `censored_pit_local` | `D5__survival` | diagnostic | law INT (an L1 L2 interaction of size 1 in the event hazard), fitted with main terms: the rejection rate at 5% of the local test of the all-cause survival curve | reported with no verdict | rejections 500 of 500, rate 1 | reported |
| `censored_pit_local` | `D5c__censoring` | diagnostic | law INTc, INT with a competing cause: the rejection rate at 5% of the local test of the censoring curve | reported with no verdict | rejections 9 of 500, rate 0.0180 | reported |
| `censored_pit_local` | `D5c__either` | diagnostic | law INTc, INT with a competing cause: the share of fits in which either run rejects | reported with no verdict | rejections 500 of 500, rate 1 | reported |
| `censored_pit_local` | `D5c__survival` | diagnostic | law INTc, INT with a competing cause: the rejection rate at 5% of the local test of the all-cause survival curve | reported with no verdict | rejections 500 of 500, rate 1 | reported |
| `censored_pit_local` | `D6__censoring` | diagnostic | law NPH (the event coefficient of L1 changes sign at a knot inside the window), fitted with a proportional-hazards event model: the rejection rate at 5% of the local test of the censoring curve | reported with no verdict | rejections 32 of 1000, rate 0.0320 | reported |
| `censored_pit_local` | `D6__either` | diagnostic | law NPH (the event coefficient of L1 changes sign at a knot inside the window), fitted with a proportional-hazards event model: the share of fits in which either run rejects | reported with no verdict | rejections 1000 of 1000, rate 1 | reported |
| `censored_pit_local` | `D6__survival` | diagnostic | law NPH (the event coefficient of L1 changes sign at a knot inside the window), fitted with a proportional-hazards event model: the rejection rate at 5% of the local test of the all-cause survival curve | reported with no verdict | rejections 1000 of 1000, rate 1 | reported |
| `censored_pit_local` | `D7__censoring` | diagnostic | law CW (the censoring coefficient of L2 changes sign at a knot inside the window), fitted with a proportional-hazards censoring model: the rejection rate at 5% of the local test of the censoring curve | reported with no verdict | rejections 1000 of 1000, rate 1 | reported |
| `censored_pit_local` | `D7__either` | diagnostic | law CW (the censoring coefficient of L2 changes sign at a knot inside the window), fitted with a proportional-hazards censoring model: the share of fits in which either run rejects | reported with no verdict | rejections 1000 of 1000, rate 1 | reported |
| `censored_pit_local` | `D7__survival` | diagnostic | law CW (the censoring coefficient of L2 changes sign at a knot inside the window), fitted with a proportional-hazards censoring model: the rejection rate at 5% of the local test of the all-cause survival curve | reported with no verdict | rejections 33 of 1000, rate 0.0330 | reported |
| `censored_pit_local` | `F1__censoring` | positive | law C (one cause, about 36% censored before t80), fitted: the rejection rate at 5% of the local test of the censoring curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 89 of 3000, rate 0.0297 | pass |
| `censored_pit_local` | `F1__either` | diagnostic | law C (one cause, about 36% censored before t80), fitted: the share of fits in which either run rejects | reported with no verdict | rejections 160 of 3000, rate 0.0533 | reported |
| `censored_pit_local` | `F1__survival` | positive | law C (one cause, about 36% censored before t80), fitted: the rejection rate at 5% of the local test of the all-cause survival curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 75 of 3000, rate 0.0250 | pass |
| `censored_pit_local` | `F2__censoring` | positive | law Cc (two causes), fitted: the rejection rate at 5% of the local test of the censoring curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 77 of 3000, rate 0.0257 | pass |
| `censored_pit_local` | `F2__either` | diagnostic | law Cc (two causes), fitted: the share of fits in which either run rejects | reported with no verdict | rejections 149 of 3000, rate 0.0497 | reported |
| `censored_pit_local` | `F2__survival` | positive | law Cc (two causes), fitted: the rejection rate at 5% of the local test of the all-cause survival curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 73 of 3000, rate 0.0243 | pass |
| `censored_pit_local` | `F3__censoring` | positive | law Ch (one cause, heavy censoring: about 20% of rows have an event before t80), fitted: the rejection rate at 5% of the local test of the censoring curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 88 of 3000, rate 0.0293 | pass |
| `censored_pit_local` | `F3__either` | diagnostic | law Ch (one cause, heavy censoring: about 20% of rows have an event before t80), fitted: the share of fits in which either run rejects | reported with no verdict | rejections 181 of 3000, rate 0.0603 | reported |
| `censored_pit_local` | `F3__survival` | positive | law Ch (one cause, heavy censoring: about 20% of rows have an event before t80), fitted: the rejection rate at 5% of the local test of the all-cause survival curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 96 of 3000, rate 0.0320 | pass |
| `censored_pit_local` | `L1__censoring` | diagnostic | law C at n = 8,000, fitted: the rejection rate at 5% of the local test of the censoring curve | reported with no verdict | rejections 15 of 500, rate 0.0300 | reported |
| `censored_pit_local` | `L1__either` | diagnostic | law C at n = 8,000, fitted: the share of fits in which either run rejects | reported with no verdict | rejections 30 of 500, rate 0.0600 | reported |
| `censored_pit_local` | `L1__survival` | diagnostic | law C at n = 8,000, fitted: the rejection rate at 5% of the local test of the all-cause survival curve | reported with no verdict | rejections 16 of 500, rate 0.0320 | reported |
| `censored_pit_local` | `M1__censoring` | positive | law C, read on the true curves by the test with the regression fitted and evaluated on the same half (a mutation): the rejection rate at 5% of the local test of the censoring curve | 95% Wilson lower limit of the rejection rate at least 0.90 | rejections 500 of 500, rate 1 | pass |
| `censored_pit_local` | `M1__survival` | positive | law C, read on the true curves by the test with the regression fitted and evaluated on the same half (a mutation): the rejection rate at 5% of the local test of the all-cause survival curve | 95% Wilson lower limit of the rejection rate at least 0.90 | rejections 500 of 500, rate 1 | pass |
| `censored_pit_local` | `M2__survival` | positive | law INT55, D1's fits, read with the rows of the covariates permuted (a control): the rejection rate at 5% of the local test of the all-cause survival curve | 95% Wilson upper limit of the rejection rate at most 0.20 | rejections 35 of 1000, rate 0.0350 | pass |
| `censored_pit_local` | `O1__censoring` | positive | law C, read on the true curves (no fit): the rejection rate at 5% of the local test of the censoring curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 126 of 3000, rate 0.0420 | pass |
| `censored_pit_local` | `O1__either` | diagnostic | law C, read on the true curves (no fit): the share of fits in which either run rejects | reported with no verdict | rejections 258 of 3000, rate 0.0860 | reported |
| `censored_pit_local` | `O1__survival` | positive | law C, read on the true curves (no fit): the rejection rate at 5% of the local test of the all-cause survival curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 137 of 3000, rate 0.0457 | pass |
| `censored_pit_local` | `O2__censoring` | positive | law Cc, read on the true curves (no fit): the rejection rate at 5% of the local test of the censoring curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 110 of 3000, rate 0.0367 | pass |
| `censored_pit_local` | `O2__either` | diagnostic | law Cc, read on the true curves (no fit): the share of fits in which either run rejects | reported with no verdict | rejections 248 of 3000, rate 0.0827 | reported |
| `censored_pit_local` | `O2__survival` | positive | law Cc, read on the true curves (no fit): the rejection rate at 5% of the local test of the all-cause survival curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 143 of 3000, rate 0.0477 | pass |
| `censored_pit_local` | `O3__censoring` | positive | law Ch, read on the true curves (no fit): the rejection rate at 5% of the local test of the censoring curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 110 of 3000, rate 0.0367 | pass |
| `censored_pit_local` | `O3__either` | diagnostic | law Ch, read on the true curves (no fit): the share of fits in which either run rejects | reported with no verdict | rejections 258 of 3000, rate 0.0860 | reported |
| `censored_pit_local` | `O3__survival` | positive | law Ch, read on the true curves (no fit): the rejection rate at 5% of the local test of the all-cause survival curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 153 of 3000, rate 0.0510 | pass |
<!-- /generated -->

## Result

Every gated cell passes, and no reading is a defect suspect. On the fitted curves the size cells
reject in 0.0243 to 0.0320 of fits (survival) and 0.0257 to 0.0297 (censoring), about half to two
thirds of 0.05: the test is conservative on an efficient, correctly specified fit. The oracle cells, which read
the true curves, are the binding size check. They reject in 0.0457 to 0.0510 (survival) and
0.0367 to 0.0420 (censoring), each inside its gate. At $n = 8000$ (L1) the fitted curves read
0.032 and 0.030 on 500 fits each, with no sign that the conservatism grows with $n$.

The power cells detect the omitted interaction in 0.993 (INT55) and 0.870 (INT55c) of fits on the
survival run, and in 0.978 (CINT) and 0.935 (CINTc) on the censoring run. On the same fits the
global censored PIT rejected 0.023, 0.016, 0.030 and 0.018: each Wilson upper limit is below
0.05, so these misses are invisible to the global test. The larger interaction of INT and INTc is
detected on every fit. The switch laws NPH and CW, which the global test detects, are detected by
the local test on every fit of the run they break. Their other runs, and the other run of every D
cell, reject in 0.018 to 0.038 of fits.

The fitted regression on the rows it tests (M1) rejects on every draw of both runs. With the
covariates' rows permuted (M2), D1's fits reject in 0.035 of fits against D1's 0.993, so D1's
detection runs through the covariates and not through the split.

The registry `VERDICT_EVIDENCE` holds the rows `censored_pit_local/survival` and
`censored_pit_local/censoring`. Each names F1 to F3 and its two power cells, one with one cause
and one with two. Each covers ten-fold cross-fitted `ContinuousSurvivalTMLE` fits with one or
two causes, $n \ge 2000$ and at most 0.0015 covariates per row, read with the default
regressor, whose observed share lies inside the size cells' range: 0.1735 to 0.5685 for the
survival run and 0.2355 to 0.636 for the censoring run. The learners are a record, not a scope
axis.

A covered reading prints `passed=False` on a rejection at 5% and `passed=True` otherwise, which
means only that the test did not reject. Its `scope_sentence` carries the row's sentence, with the
measured size and power. A reading with an explicit regressor, even an equal one, and every
reading outside the scope print the p-value with `passed=None`, and an in-sample fit withholds the
test. `tests/unit/test_survival_calibration_local_registry.py` checks each scope against the
committed run and refits one declared key through the public reading.

The primary sanity row passes: bias $0.00008$, coverage 0.946 and SE ratio 0.966.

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
| `property_cells_total` | 19 | repeated-sampling property cells |
| `property_cells_passed` | 19 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0029 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9460 | lowest measured primary-study coverage |
| `properties[censored_pit_local/F1__survival]:rejection_rate` | 0.0250 | F1's survival-run rejection rate |
| `properties[censored_pit_local/F2__survival]:rejection_rate` | 0.0243 | F2's survival-run rejection rate |
| `properties[censored_pit_local/F3__survival]:rejection_rate` | 0.0320 | F3's survival-run rejection rate |
| `properties[censored_pit_local/F1__censoring]:rejection_rate` | 0.0297 | F1's censoring-run rejection rate |
| `properties[censored_pit_local/F2__censoring]:rejection_rate` | 0.0257 | F2's censoring-run rejection rate |
| `properties[censored_pit_local/F3__censoring]:rejection_rate` | 0.0293 | F3's censoring-run rejection rate |
| `properties[censored_pit_local/O1__survival]:rejection_rate` | 0.0457 | O1's survival-run rejection rate |
| `properties[censored_pit_local/O2__survival]:rejection_rate` | 0.0477 | O2's survival-run rejection rate |
| `properties[censored_pit_local/O3__survival]:rejection_rate` | 0.0510 | O3's survival-run rejection rate |
| `properties[censored_pit_local/O1__censoring]:rejection_rate` | 0.0420 | O1's censoring-run rejection rate |
| `properties[censored_pit_local/O2__censoring]:rejection_rate` | 0.0367 | O2's censoring-run rejection rate |
| `properties[censored_pit_local/O3__censoring]:rejection_rate` | 0.0367 | O3's censoring-run rejection rate |
| `properties[censored_pit_local/D1__survival]:rejection_rate` | 0.9930 | D1's detection rate on the survival run |
| `properties[censored_pit_local/D2__survival]:rejection_rate` | 0.8700 | D2's detection rate on the survival run |
| `properties[censored_pit_local/D3__censoring]:rejection_rate` | 0.9780 | D3's detection rate on the censoring run |
| `properties[censored_pit_local/D4__censoring]:rejection_rate` | 0.9350 | D4's detection rate on the censoring run |
| `properties[censored_pit_local/M1__survival]:rejection_rate` | 1 | M1's survival-run rejection rate under the mutation |
| `properties[censored_pit_local/M1__censoring]:rejection_rate` | 1 | M1's censoring-run rejection rate under the mutation |
| `properties[censored_pit_local/M2__survival]:rejection_rate` | 0.0350 | M2's rejection rate with the covariates' rows permuted |
| `properties[censored_pit_local/L1__survival]:rejection_rate` | 0.0320 | L1's survival-run rejection rate at n = 8,000 |
| `properties[censored_pit_local/L1__censoring]:rejection_rate` | 0.0300 | L1's censoring-run rejection rate at n = 8,000 |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals, and the level of the test |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:type_i_ceiling` | 0.1000 | type-I ceiling of the shared rules. No cell of this study reads it; a size cell reads its Wilson upper limit against 0.075 and the M2 control against 0.20 |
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
| There is no cross-implementation evidence | No maintained package computes a censored local calibration test. This is Python property evidence only |
| The fitted-curve size cells are conservative | A correctly specified fit rejects in 2% to 3% of fits against a nominal 5%. The oracle cells estimate the test's own size at 0.037 to 0.051, inside the gate's Wilson upper limit of 0.075; another learner's estimation error can move the size either way |
| One kind of omitted interaction | The power cells omit one product of two covariates in one hazard, at the smallest size P0 selected. Another miss of the same size, or a miss that keeps every bin's local mass at 1/10, may be harder to see. A non-rejection never certifies a curve |
| The default regressor only | Its power is the regressor's. A reading with any other regressor prints its p-value with no verdict |
| One size, one fold count, one covariate ratio | The rows cover ten-fold cross-fitted fits at $n \ge 2000$ and at most 0.0015 covariates per row, a bound that scales with $n$. The study measured three covariates at $n = 2000$, and read $n = 8000$ without a gate. A smaller fit, another fold count, an in-sample fit or more covariates per row prints no verdict |
| The size was measured with main-terms Cox learners | The learners are a record, not a scope axis, as for every verdict row, so a covered fit with another learner prints a verdict. The test's size under another learner's estimation error was not measured |
| The share range joins three laws | The range is the hull of three laws' shares, with gaps between them: survival run F3 0.1735 to 0.243, F1 0.406 to 0.4795, F2 0.494 to 0.5685; censoring run F2 0.2355 to 0.2995, F1 0.323 to 0.3945, F3 0.5585 to 0.636. A share in a gap is covered by interpolation, not measured |
| The default bin count only | The test reads ten bins; the reading takes no other count |

## Reproduction

The [fixture README](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/survival_calibration_local/README.md)
gives the regeneration command. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/survival_calibration_local/manifest.json)
records the seeds, the margins, the laws, the source hashes and the result hashes. The
[gates](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/survival_calibration_local/gates.csv)
and the [property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/survival_calibration_local/properties.csv)
carry every published row.

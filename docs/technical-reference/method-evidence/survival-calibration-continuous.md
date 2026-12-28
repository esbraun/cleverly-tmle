# Censored PIT of continuous-time survival curves

This study validates a test that `cleverly` prints about a `ContinuousSurvivalTMLE` fit's own
nuisance curves, not any learner. `result.diagnostics.nuisance_models().calibration` holds the
censored probability integral transform (PIT) of the all-cause survival curve and of the censoring
curve. Each row contributes an interval of $[0, 1]$ read off the fitted curve at its own time. Ten
bins are merged from the lowest up until each group holds 10 observed occurrences, and a Wald
statistic centred at the null is read on $\chi^2_r$. [Calibration of the fitted curves](../continuous-time-survival.md#calibration-of-the-fitted-curves)
defines the reading and what it cannot show.

The study asks three questions of each run. Does the test hold its 5% level when the curve's
model is correct, both on the fitted curves and on the true ones? Does it reject a curve whose
model is wrong in a way a global test can see? Does it see a curve whose covariates interact,
which a global test is expected to miss? The third has no verdict.

**No canonical implementation is compared.** No maintained package computes a censored PIT Wald
test. This is Python property evidence only: the zero-row equivalence artifact records the
absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| covariates and treatment | $L_1, L_2 \sim N(0, 1)$ and $L_3 \sim \text{Bernoulli}(0.5)$; $\operatorname{logit} P(A = 1 \mid L) = 0.3 L_1 - 0.4 L_2 + 0.3 L_3$ |
| law C | Weibull-type hazards $\lambda_0 k t^{k-1} e^{\eta}$ with $k = 1.5$: event $\eta = 0.5 L_1 + 0.3 L_2 - 0.4 A + 0.3 L_3$, censoring $\eta_c = 0.4 L_2 + 0.3 L_1 - 0.2 A$, so a main-terms Cox model of each hazard is correctly specified. Events of any cause before $t_{80}$ in 44% of rows |
| laws Cc and Ch | Cc adds a competing cause with $\eta_2 = -0.3 L_1 + 0.4 L_3$; Ch raises the censoring so that 20% of rows have an event before $t_{80}$ and 60% are censored before it |
| wrong laws | NPH: the event coefficient of $L_1$ is $0.2 + 0.8$ before a knot and $0.2 - 0.8$ after it. CW: the censoring coefficient of $L_2$ is $+1.1$ before a knot and $-1.1$ after it. Each knot halves the events (NPH) or censorings (CW) that law C has before its $t_{80}$, so the fits, which stop at the target time, see both sides of the switch. INT: C with $L_1 L_2$ added to the event $\eta$. NPHc, CWc and INTc add Cc's competing cause, with knots from Cc and switches of 1.2 (NPHc and CWc) |
| fit | `ContinuousSurvivalTMLE((t80,), cross_fit=True, n_folds=10)` with `CoxHazard("main")` as the only hazard and censoring learner and a main-terms logistic treatment model, $n = 2000$; $t_{80}$ is each law's 80th percentile of the observed time |
| reading | 10 bins, merged to 10 occurrences per group, rejection at $p < 0.05$; a withheld test counts as a rejection in a size cell and as none in a power or mutation cell |
| size cells | F1 to F3 on laws C, Cc and Ch, 3,000 fits each; O1 to O3 read the same laws' true curves with no fit, 3,000 draws each. Each run passes at a 95% Wilson upper limit of at most 0.075 |
| power cells | D1 and D4 (NPH, NPHc) on the survival run, D3 and D6 (CW, CWc) on the censoring run, 1,000 fits each, pass at a Wilson lower limit of at least 0.75 |
| readings | D2 and D5 (INT, INTc), and the size run of every D cell, 1,000 fits each; no verdict |
| mutation control | M1: law C read with the censored rows' spreading dropped, 500 fits, passes at a Wilson lower limit of at least 0.90 on each run |
| primary phase | 1,000 fits of law C reporting the risk difference at $t_{80} = 1.29545$ against its exact value $-0.125039$, a sanity row on the fit whose curves the test reads |
| seeds | `seed=2026120231` and `resampling_seed=2026120232`; each cell draws from its own named stream |
| policy | `gated` |

The laws, switch sizes, cells, gates and seeds were fixed before the run in
`tests/studies/survival_calibration_continuous.py` and `tests/studies/_survival_calibration_laws.py`,
and `tests/unit/test_survival_calibration_continuous_design.py` pins the design numbers. A pilot
set the merge threshold at 10 and kept F3 and O3 gated. The switch sizes give each wrong law a
large-sample noncentrality of at least 20 at $n = 2000$, and a pilot of 400 fits per wrong law
confirmed a rejection rate of at least 0.85 on the run each law breaks.

The first declared run lost 36 of D4's 1,000 fits to the engine's survival-underflow refusal,
above the failure bound of 0.01. That refusal was a library defect, fixed before this run
([Survivals that underflow](../continuous-time-survival.md#survivals-that-underflow)), so the first
run is void and the study was rerun in full at the fixed commit under a declaration that nothing
else could move. Every key outside D4's 36 lost fits reproduced the void run's per-fit record
exactly, and only D4's gate rows differ.

The engine then fitted every nuisance hazard on all follow-up, past the target time. A second
library fix fits them on the window up to it ([Calibration of the fitted curves](../continuous-time-survival.md#calibration-of-the-fitted-curves)) and
reads the censoring run only before it. That left the old switch knots, the medians of law C's
event and censoring times, past the target times of NPHc and CWc and near the end of the window of
NPH and CW, with little or no follow-up after the switch for a fit to see. Before any run at the fixed commit the knots moved inside the window, the switch sizes were
searched again on windowed fits and confirmed on 400 fits per law, and the study was rerun in full.
The oracle cells O1 to O3 read no fit, and all 27,000 of their property rows (9,000 draws,
three readings each) reproduced the earlier run's exactly in every column but the timing; the fitted cells moved as declared.

## Accuracy against known truth

The primary phase checks the fit whose curves the test reads. It does not calibrate the test.

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law C: Weibull-type event and censoring hazards with log hazards linear in L1, L2, L3 and the treatment, n = 2,000 | `ate_regimen[1 vs 0 @ t=1.29545]` | the risk difference at t80 = 1.29545 between treatment and no treatment, exactly -0.125039 | `cleverly` `ContinuousSurvivalTMLE`, ten-fold cross-fitted with main-terms Cox hazard and censoring models, the primary phase of the censored PIT study: a sanity row on the law that no verdict reads | -0.0033 to 0.0012 | 0.9470 | 0.9900 | pass |
<!-- /generated -->

## Theory properties

A `censored_pit` cell is named by its cell, then its run: `survival`, `censoring`, or `either`,
the share of fits in which either run rejects. Each verdict reads the Wilson interval of the
cell's rejection count.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `censored_pit` | `D1__censoring` | diagnostic | law NPH (the event coefficient of L1 changes sign at a knot inside the window), fitted with a proportional-hazards event model: the rejection rate at 5% of the test of the censoring curve | reported with no verdict | rejections 12 of 1000, rate 0.0120 | reported |
| `censored_pit` | `D1__either` | diagnostic | law NPH (the event coefficient of L1 changes sign at a knot inside the window), fitted with a proportional-hazards event model: the share of fits in which either run rejects | reported with no verdict | rejections 935 of 1000, rate 0.9350 | reported |
| `censored_pit` | `D1__survival` | positive | law NPH (the event coefficient of L1 changes sign at a knot inside the window), fitted with a proportional-hazards event model: the rejection rate at 5% of the test of the all-cause survival curve | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 934 of 1000, rate 0.9340 | pass |
| `censored_pit` | `D2__censoring` | diagnostic | law INT (an L1 L2 interaction in the event hazard), fitted with main terms: the rejection rate at 5% of the test of the censoring curve | reported with no verdict | rejections 10 of 1000, rate 0.0100 | reported |
| `censored_pit` | `D2__either` | diagnostic | law INT (an L1 L2 interaction in the event hazard), fitted with main terms: the share of fits in which either run rejects | reported with no verdict | rejections 55 of 1000, rate 0.0550 | reported |
| `censored_pit` | `D2__survival` | diagnostic | law INT (an L1 L2 interaction in the event hazard), fitted with main terms: the rejection rate at 5% of the test of the all-cause survival curve | reported with no verdict | rejections 46 of 1000, rate 0.0460 | reported |
| `censored_pit` | `D3__censoring` | positive | law CW (the censoring coefficient of L2 changes sign at a knot inside the window), fitted with a proportional-hazards censoring model: the rejection rate at 5% of the test of the censoring curve | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 879 of 1000, rate 0.8790 | pass |
| `censored_pit` | `D3__either` | diagnostic | law CW (the censoring coefficient of L2 changes sign at a knot inside the window), fitted with a proportional-hazards censoring model: the share of fits in which either run rejects | reported with no verdict | rejections 881 of 1000, rate 0.8810 | reported |
| `censored_pit` | `D3__survival` | diagnostic | law CW (the censoring coefficient of L2 changes sign at a knot inside the window), fitted with a proportional-hazards censoring model: the rejection rate at 5% of the test of the all-cause survival curve | reported with no verdict | rejections 14 of 1000, rate 0.0140 | reported |
| `censored_pit` | `D4__censoring` | diagnostic | law NPHc, NPH with a competing cause: the rejection rate at 5% of the test of the censoring curve | reported with no verdict | rejections 10 of 1000, rate 0.0100 | reported |
| `censored_pit` | `D4__either` | diagnostic | law NPHc, NPH with a competing cause: the share of fits in which either run rejects | reported with no verdict | rejections 943 of 1000, rate 0.9430 | reported |
| `censored_pit` | `D4__survival` | positive | law NPHc, NPH with a competing cause: the rejection rate at 5% of the test of the all-cause survival curve | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 943 of 1000, rate 0.9430 | pass |
| `censored_pit` | `D5__censoring` | diagnostic | law INTc, INT with a competing cause: the rejection rate at 5% of the test of the censoring curve | reported with no verdict | rejections 12 of 1000, rate 0.0120 | reported |
| `censored_pit` | `D5__either` | diagnostic | law INTc, INT with a competing cause: the share of fits in which either run rejects | reported with no verdict | rejections 32 of 1000, rate 0.0320 | reported |
| `censored_pit` | `D5__survival` | diagnostic | law INTc, INT with a competing cause: the rejection rate at 5% of the test of the all-cause survival curve | reported with no verdict | rejections 20 of 1000, rate 0.0200 | reported |
| `censored_pit` | `D6__censoring` | positive | law CWc, CW with a competing cause: the rejection rate at 5% of the test of the censoring curve | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 881 of 1000, rate 0.8810 | pass |
| `censored_pit` | `D6__either` | diagnostic | law CWc, CW with a competing cause: the share of fits in which either run rejects | reported with no verdict | rejections 886 of 1000, rate 0.8860 | reported |
| `censored_pit` | `D6__survival` | diagnostic | law CWc, CW with a competing cause: the rejection rate at 5% of the test of the all-cause survival curve | reported with no verdict | rejections 15 of 1000, rate 0.0150 | reported |
| `censored_pit` | `F1__censoring` | positive | law C (one cause, about 36% censored before t80), fitted: the rejection rate at 5% of the test of the censoring curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 46 of 3000, rate 0.0153 | pass |
| `censored_pit` | `F1__either` | diagnostic | law C (one cause, about 36% censored before t80), fitted: the share of fits in which either run rejects | reported with no verdict | rejections 93 of 3000, rate 0.0310 | reported |
| `censored_pit` | `F1__survival` | positive | law C (one cause, about 36% censored before t80), fitted: the rejection rate at 5% of the test of the all-cause survival curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 47 of 3000, rate 0.0157 | pass |
| `censored_pit` | `F2__censoring` | positive | law Cc (two causes), fitted: the rejection rate at 5% of the test of the censoring curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 40 of 3000, rate 0.0133 | pass |
| `censored_pit` | `F2__either` | diagnostic | law Cc (two causes), fitted: the share of fits in which either run rejects | reported with no verdict | rejections 68 of 3000, rate 0.0227 | reported |
| `censored_pit` | `F2__survival` | positive | law Cc (two causes), fitted: the rejection rate at 5% of the test of the all-cause survival curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 28 of 3000, rate 0.0093 | pass |
| `censored_pit` | `F3__censoring` | positive | law Ch (one cause, heavy censoring: about 20% of rows have an event before t80), fitted: the rejection rate at 5% of the test of the censoring curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 37 of 3000, rate 0.0123 | pass |
| `censored_pit` | `F3__either` | diagnostic | law Ch (one cause, heavy censoring: about 20% of rows have an event before t80), fitted: the share of fits in which either run rejects | reported with no verdict | rejections 82 of 3000, rate 0.0273 | reported |
| `censored_pit` | `F3__survival` | positive | law Ch (one cause, heavy censoring: about 20% of rows have an event before t80), fitted: the rejection rate at 5% of the test of the all-cause survival curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 46 of 3000, rate 0.0153 | pass |
| `censored_pit` | `M1__censoring` | positive | law C, read by the test with the censored rows' spreading dropped (a mutation): the rejection rate at 5% of the test of the censoring curve | 95% Wilson lower limit of the rejection rate at least 0.90 | rejections 500 of 500, rate 1 | pass |
| `censored_pit` | `M1__either` | diagnostic | law C, read by the test with the censored rows' spreading dropped (a mutation): the share of fits in which either run rejects | reported with no verdict | rejections 500 of 500, rate 1 | reported |
| `censored_pit` | `M1__survival` | positive | law C, read by the test with the censored rows' spreading dropped (a mutation): the rejection rate at 5% of the test of the all-cause survival curve | 95% Wilson lower limit of the rejection rate at least 0.90 | rejections 500 of 500, rate 1 | pass |
| `censored_pit` | `O1__censoring` | positive | law C, read on the true curves (no fit): the rejection rate at 5% of the test of the censoring curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 167 of 3000, rate 0.0557 | pass |
| `censored_pit` | `O1__either` | diagnostic | law C, read on the true curves (no fit): the share of fits in which either run rejects | reported with no verdict | rejections 347 of 3000, rate 0.1157 | reported |
| `censored_pit` | `O1__survival` | positive | law C, read on the true curves (no fit): the rejection rate at 5% of the test of the all-cause survival curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 189 of 3000, rate 0.0630 | pass |
| `censored_pit` | `O2__censoring` | positive | law Cc, read on the true curves (no fit): the rejection rate at 5% of the test of the censoring curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 191 of 3000, rate 0.0637 | pass |
| `censored_pit` | `O2__either` | diagnostic | law Cc, read on the true curves (no fit): the share of fits in which either run rejects | reported with no verdict | rejections 334 of 3000, rate 0.1113 | reported |
| `censored_pit` | `O2__survival` | positive | law Cc, read on the true curves (no fit): the rejection rate at 5% of the test of the all-cause survival curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 156 of 3000, rate 0.0520 | pass |
| `censored_pit` | `O3__censoring` | positive | law Ch, read on the true curves (no fit): the rejection rate at 5% of the test of the censoring curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 177 of 3000, rate 0.0590 | pass |
| `censored_pit` | `O3__either` | diagnostic | law Ch, read on the true curves (no fit): the share of fits in which either run rejects | reported with no verdict | rejections 313 of 3000, rate 0.1043 | reported |
| `censored_pit` | `O3__survival` | positive | law Ch, read on the true curves (no fit): the rejection rate at 5% of the test of the all-cause survival curve | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 145 of 3000, rate 0.0483 | pass |
<!-- /generated -->

## Result

Every gated cell passes. On the fitted curves the size cells reject in 0.0093 to 0.0157 of fits
(survival) and 0.0123 to 0.0153 (censoring), far below 0.05: an efficient fit of a correctly
specified model makes the test conservative, so these cells cannot see a moderately oversized
test. The oracle cells, which read the true curves, are the binding size check. They reject in
0.0483 to 0.0630 (survival) and 0.0557 to 0.0637 (censoring), each inside its gate.

The power cells detect a covariate effect that changes sign over time in 0.934 (NPH) and 0.943
(NPHc) of fits on the survival run, and in 0.879 (CW) and 0.881 (CWc) on the censoring run. With
the censored rows' spreading dropped, the test rejects on every fit of both runs. No D cell's size
run is a defect suspect: each rejects in 0.010 to 0.015 of fits.

The omitted interaction is the global test's blind spot, as declared. The survival run rejects
INT in 0.046 of fits (46 of 1,000, Wilson 95% interval 0.035 to 0.061) and INTc in 0.020. INT
rejects about three times as often as F1's 0.0157 on law C, the law INT perturbs, but at about
the nominal 5%, and far below the 0.88 to 0.94 at which the test detects the wrong laws it can
see. A main-terms fit of that law sits close to the law given fewer covariates, which is
calibrated.

The registry `VERDICT_EVIDENCE` holds the rows `censored_pit/survival` and
`censored_pit/censoring`. Each names F1 to F3 and its two power cells. Each covers ten-fold
cross-fitted `ContinuousSurvivalTMLE` fits with one or two causes, $n \ge 2000$, whose observed share lies inside the size cells' range. The caps on covariates and
columns come from a second study, [global calibration tests with many columns](calibration-columns.md),
which the rows also cite: at most 0.004 covariates per row, a squared covariate count over $n$ of at
most 0.032, and a squared column count over $n$ of at most 0.128. That share is the
events of any cause at or before the grid's end over $n$ for the survival run, 0.1725 to 0.5705,
and the censorings for the censoring run, 0.236 to 0.6375. The learners are a record, not a scope
axis.

A covered reading prints `passed=False` on a rejection at 5% and `passed=None` otherwise, since a
non-rejection certifies nothing. Its `scope_sentence` carries the row's sentence, with the
measured size, power and blind spot. Every other reading prints its p-value with `passed=None`,
and an in-sample fit withholds the test.
`tests/unit/test_survival_calibration_continuous_registry.py` checks each scope against the
committed run and refits one declared key through the public reading.

The primary sanity row passes: bias $-0.00104$, coverage 0.947 and SE ratio 0.990.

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
| `property_cells_total` | 18 | repeated-sampling property cells |
| `property_cells_passed` | 18 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0381 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9470 | lowest measured primary-study coverage |
| `properties[censored_pit/F1__survival]:rejection_rate` | 0.0157 | F1's survival-run rejection rate |
| `properties[censored_pit/F2__survival]:rejection_rate` | 0.0093 | F2's survival-run rejection rate |
| `properties[censored_pit/F3__survival]:rejection_rate` | 0.0153 | F3's survival-run rejection rate |
| `properties[censored_pit/F1__censoring]:rejection_rate` | 0.0153 | F1's censoring-run rejection rate |
| `properties[censored_pit/F2__censoring]:rejection_rate` | 0.0133 | F2's censoring-run rejection rate |
| `properties[censored_pit/F3__censoring]:rejection_rate` | 0.0123 | F3's censoring-run rejection rate |
| `properties[censored_pit/O1__survival]:rejection_rate` | 0.0630 | O1's survival-run rejection rate |
| `properties[censored_pit/O2__survival]:rejection_rate` | 0.0520 | O2's survival-run rejection rate |
| `properties[censored_pit/O3__survival]:rejection_rate` | 0.0483 | O3's survival-run rejection rate |
| `properties[censored_pit/O1__censoring]:rejection_rate` | 0.0557 | O1's censoring-run rejection rate |
| `properties[censored_pit/O2__censoring]:rejection_rate` | 0.0637 | O2's censoring-run rejection rate |
| `properties[censored_pit/O3__censoring]:rejection_rate` | 0.0590 | O3's censoring-run rejection rate |
| `properties[censored_pit/D1__survival]:rejection_rate` | 0.9340 | D1's detection rate on the survival run |
| `properties[censored_pit/D4__survival]:rejection_rate` | 0.9430 | D4's detection rate on the survival run |
| `properties[censored_pit/D3__censoring]:rejection_rate` | 0.8790 | D3's detection rate on the censoring run |
| `properties[censored_pit/D6__censoring]:rejection_rate` | 0.8810 | D6's detection rate on the censoring run |
| `properties[censored_pit/D2__survival]:rejection_rate` | 0.0460 | D2's survival-run rejection rate, the blind spot |
| `properties[censored_pit/D5__survival]:rejection_rate` | 0.0200 | D5's survival-run rejection rate, the blind spot |
| `properties[censored_pit/M1__survival]:rejection_rate` | 1 | M1's survival-run rejection rate under the mutation |
| `properties[censored_pit/M1__censoring]:rejection_rate` | 1 | M1's censoring-run rejection rate under the mutation |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals, and the level of the test |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:type_i_ceiling` | 0.1000 | type-I ceiling of the shared rules. No cell of this study reads it; a size cell reads its Wilson upper limit against 0.075 |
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
| There is no cross-implementation evidence | No maintained package computes a censored PIT Wald test. This is Python property evidence only |
| The fitted-curve size cells are conservative | An efficient, correctly specified fit rejects in about 1% of fits, so F1 to F3 cannot see a moderately oversized test. The oracle cells estimate the test's own size at 0.048 to 0.064, inside the gate's Wilson upper limit of 0.075; another learner's estimation error can move the size either way |
| The omitted interaction is not detected | The survival run rejected INT and INTc in 0.046 and 0.020 of fits: INT above a correctly specified fit's 0.0093 to 0.0157, but at about the nominal 5% and far below the power cells' 0.88 to 0.94. A pass never certifies a curve, and this global test does not see a curve that is right given fewer covariates |
| One size, one fold count, one covariate ratio | The study measured three covariates and three columns at $n = 2000$ only. This test rejects a correct fit more often [as the columns grow against the square root of $n$](../validation-methods.md#covariates-and-columns-against-the-rows). A [second study](calibration-columns.md) measured wider models, and the rows take their caps from it: 8 covariates and 16 columns at $n = 2000$, and 25 covariates and 50 columns at $n = 20000$. A smaller fit, another fold count, an in-sample fit or more covariates prints no verdict |
| The size was measured with main-terms Cox learners | The learners are a record, not a scope axis, as for every verdict row, so a covered fit with another learner prints a verdict. The study measured the size with correctly specified Cox models and on the true curves; the test's size under another learner's estimation error was not measured |
| The measured censoring burden | A run whose observed share falls outside the size cells' range prints no verdict; heavy early censoring leaves the test little to see |
| The share range joins three laws | The range is the hull of three laws' shares, with gaps between them: survival run F3 0.1725 to 0.233, F1 0.4055 to 0.4825, F2 0.4935 to 0.5705; censoring run F2 0.236 to 0.305, F1 0.322 to 0.398, F3 0.560 to 0.6375. A share in a gap is covered by interpolation, not measured. The share is not crossed with the cause count: two-cause size fits (F2) were measured at survival-run shares of 0.49 to 0.57 and censoring-run shares of 0.24 to 0.31, so a two-cause fit under heavy censoring rests on the one-cause law F3 |
| The default bin count only | A reading at another bin count prints its p-value with no verdict |
| Each wrong law is one kind of error | The power cells test a covariate effect that changes sign over time. A different misspecification of the same size may be harder to see |

## Reproduction

The [fixture README](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/survival_calibration_continuous/README.md)
gives the regeneration command. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/survival_calibration_continuous/manifest.json)
records the seeds, the margins, the laws, the source hashes and the result hashes. The
[gates](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/survival_calibration_continuous/gates.csv)
and the [property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/survival_calibration_continuous/properties.csv)
carry every published row.

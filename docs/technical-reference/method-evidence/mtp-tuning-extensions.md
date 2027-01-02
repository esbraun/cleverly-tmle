# Tuned caps at a dose with atoms, fitted policies, stopping rules and repeated splits

**Recorded before** the [outcome floor](../point-treatment-tmle.md#the-outcome-floor) that targeting
resolves from the outcome (X337). A paired screen of the first seven draws of each cell at both
versions moves an estimate by at most 0.0002 standard errors and a cell's average standard error by
less than 0.01 percent, and changes the coverage of no interval, so the result stands. The
[recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

This study extends [`mtp-tuning`](mtp-tuning.md) to the compositions of a tuned cap that a
longitudinal fit accepts beyond the shipped ones. They are a cap tuned at a dose with declared
atoms on both targets, a fitted policy and a declared stopping rule on the fold-average target,
and repeated splits on the population target.
The [modified treatment policies at a node](../longitudinal-tmle.md#modified-treatment-policies-at-a-node)
section states the estimators and their conditions.

No other implementation fits a tuned cap or the fold-average target of a fitted policy, so the
study has no comparator and no pending reference. The publication policy is `reporting`. A red
cell would stay red on this page and in the [red-cell ledger](red-cells.md), with the owner
`mtp-tuning-extensions-calibration`.

| part | what it is | status |
| --- | --- | --- |
| Python property evidence | exact laws by quadrature, interval calibration of seven cells with their controls | the tables below give the verdicts. It decides whether the method ships |
| comparator runs | none | no implementation fits these targets, so the row rests on the other two columns |

## Laws

Every cell fits `LTMLE` on 2,000 rows of a two-node law. Law Q is the law of `mtp-tuning`
(`tests/law_q_tuned.py`). Laws QA and Q2A (`tests/law_q_tuned_atoms.py`) replace its node-2 dose
with a mixture: given the history, the dose is a declared atom $a_k$ with probability $p_k$, and
otherwise follows a truncated normal. The implementation never enters either law module.

| law | node-2 dose | atoms | cap at node 2 |
| --- | --- | --- | --- |
| QA | law Q's normal off the atom | 0, of mass 0.5 | a dose quantile, at a level clear of the atom's jump (case A1) or inside it (case A2) |
| Q2A | $N(0.2 + 1.4 W + 0.15 A_1 + 0.1 L_2, 0.7^2)$, with $W \sim U(0, 1)$ | 0 and 1, of masses 0.25 and 0.15 | a linear quantile regression on $W$ whose boundary crosses 1 at $W = 0.57$ and stays below 1.35 |
| Q | law Q's normal | none | a dose quantile at both nodes, or a fitted shift |

On law Q2A, `Shift(1.0)` moves atom 0 onto atom 1 where the boundary is at least 1, and holds
atom 1 everywhere, so the atom-image rule holds on every row. The curve then carries the atom
term of the cap derivative, a surface integral over the histories where the boundary equals 1.
The quadrature writes $D_\Psi = D_\Phi(\theta_0) + \sum_t \partial_t\Phi' \mathrm{IF}_t$ longhand,
and the design test checks it against the pathwise derivative along five tilts (the baseline,
each dose, the covariate and the atom masses) to $10^{-8}$. With no atom the module reproduces
law Q's own quadrature.

## Cells

| cell | law | construction | targeted controls |
| --- | --- | --- | --- |
| `population_quantile_atoms` | QA | one fold, `DoseQuantile(0.75)`: the atom held, case A1 | `term_dropped_control`, `atom_normalisation_control` |
| `population_quantile_in_jump` | QA | one fold, `DoseQuantile(0.45)`: the quantile on the atom, case A2 | `continuity_form_control` |
| `population_regression_atoms` | Q2A | one fold, `LinearQuantileRegression(("W",))` at level 0.6 | `term_dropped_control`, `atom_term_dropped_control` |
| `fold_average_quantile_atoms` | QA | five folds, the fold-average target of the first cell's plan | `population_truth_control` |
| `fold_average_fitted` | Q | five folds, a natural node 1 and a `FittedPolicy` at node 2 whose shift solves its training rows' plug-in equation | none |
| `fold_average_stopping` | Q | five folds, the fold-average target under `stopping="sample_size"` and `step_bound=0.1` | none |
| `population_quantile_repeats` | Q | five folds, the classifier route, `repeats=3` | none |

Node 1 is capped at its median in every cell but the fitted one. Each positive also has a
shrunken-SE control and a noise control. The primary phase draws 1,000 samples of law QA for the
first cell's plan, fitted by `LTMLE` and `SDR`.

Each targeted control is the positive's own fit with one term changed, so it costs no fit. The
expected SE ratio is the SD of the control's curve over the SD of $D_\Psi$ on the exact law.

| control | what it changes | expected SE ratio |
| --- | --- | --- |
| `term_dropped_control` | drops $\sum_t \partial_t\Phi' \mathrm{IF}_t$ | 0.612 (law QA) and 0.629 (law Q2A) |
| `atom_normalisation_control` | divides the continuous sub-density by the weight off the atom, which scales node 2's term by 0.5 | 0.810 |
| `atom_term_dropped_control` | drops the atom term of node 2's cap derivative | 0.752 |
| `continuity_form_control` | adds the continuity form of node 2's influence at a quantile on the atom | 1.349 |
| `population_truth_control` | scores the fold-average rows on $\Psi_0$ | 0.612, coverage 0.770 |

A below-band control must read at most 0.85, an above-band one at least 1.15, and the
population-truth control's coverage at most 0.88. Two controls of the plan are not declared,
each for a measured reason. Keeping the atom's rows in the density kernel reads 1.00 on law QA,
because the atom shrinks the all-rows bandwidth until the kernel no longer reaches it. Scoring the
fitted cell on the mean under the full-sample fitted shift has expected coverage 0.95, because the
fold roots and the full-sample root share their first-order term. The fast tier's mutation tests
catch both defects exactly (`tests/unit/test_tuned_caps_atoms.py`).

## Sizing and the declared reading

The bandwidth of every kernel follows the rule of `mtp-tuning`. Silverman's bandwidth leaves a
relative kernel bias of about 1.9% in node 1's density on both atom laws, so their caps are
undersmoothed, where every bias is at most 0.5%.

An 800-draw pilot of every cell set the declared count and the noise scale of each noise control.
At that pilot size the arm-pooled rule cannot size seven cells even when every pilot ratio is 1, so
the count falls back to the at-target one: 3,600 replications, at which a cell with SE ratio 1
passes with probability 0.997 and all seven pass together with 0.980. An arm whose plug-in pass
probability at 3,600 falls below 0.90, a pilot ratio about 0.02 or more from 1, has its pilot
extended to 2,000 draws. A departure is confirmed when the 99% interval of the extended ratio
excludes 1, and it is diagnosed before the declaration. The count stays at 3,600 whatever the
extension shows.

A fit that refuses counts as a lost replication and is never dropped. On law Q2A the chance that
one fit's boundary reaches 2, which the atom-image rule refuses, is far below one in ten times the
cell's fits.

The red-cell reading is declared before any run. A positive below the band on a cell whose
term-dropped control reads its expected ratio points to an under-counted term. One above the band
on the jump cell points to a nonzero influence there. A failing fitted or repeats cell points to
the fold maps or the repeat aggregate. A red row is a finite-sample red only when the 99% interval
of its SE ratio contains 1, its coverage is consistent with 0.95, and the diagnosis finds no
defect. At 3,600 replications that interval is narrower than half the band, so an SE-ratio red
always excludes 1 and is a defect suspect, with one declared exception.

The exception is the regression cell. A 240-fit probe reads its fitted atom term about 4% above the
law's value, which puts the reported SE about 1.3% high and the cell's pass probability near 0.97
(0.957 for all seven cells together). A red there is diagnosed by its mean atom term and its mean SE
against the SD of $D_\Psi$. When both match the probe within two Monte Carlo SEs and coverage is
consistent with 0.95 or above, the red is recorded as this known drift, with no code change and no
rerun.

The stopping cell is a no-harm check. The per-fold rule acts on some folds but moved the estimate
by at most 0.09 SE in three probe fits, so the cell cannot tell an applied rule from a skipped
one. The fast tier carries the rule itself, in the per-fold threshold test of
`tests/unit/test_mtp_tuned_caps.py` and the fold-average stopping sweep of
`tests/unit/_tuned_sweep_kinds.py`.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| two-node law QA (atom 0 of mass 0.5 at node 2) with dose-quantile caps, LTMLE | `ey_regimen[tuned_cap]` | mean outcome under the plan add 1 to the dose at both times where the result stays below the tuned cap | `cleverly` LTMLE and SDR under tuned caps at a dose with atoms, fitted policies, stopping rules and repeated splits | -0.0011 to 0.000421 | 0.9450 | 1.0092 | pass |
| two-node law QA (atom 0 of mass 0.5 at node 2) with dose-quantile caps, SDR | `ey_regimen[tuned_cap]` | mean outcome under the plan add 1 to the dose at both times where the result stays below the tuned cap | `cleverly` LTMLE and SDR under tuned caps at a dose with atoms, fitted policies, stopping rules and repeated splits | -0.0011 to 0.000419 | 0.9450 | 1.0088 | pass |
<!-- /generated -->

## Agreement with the canonical implementation

None claimed. No canonical implementation is compared, because no other implementation fits a tuned cap or a fitted policy's fold-average target. [0/0 external comparisons; the row rests on the other two columns]

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `interval_calibration` | `fold_average_fitted__correctly_specified` | positive | law Q, five folds, the fold-average target of a fitted policy at node 2: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9414 to 0.9602, SE ratio 0.9774 to 1.0393 | pass |
| `interval_calibration` | `fold_average_fitted__noise_control` | control | law Q, five folds, the fold-average target of a fitted policy at node 2: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8326 to 0.8637, SE ratio 0.7074 to 0.7524 | pass |
| `interval_calibration` | `fold_average_fitted__shrunken_se_control` | control | law Q, five folds, the fold-average target of a fitted policy at node 2: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8170 to 0.8493, SE ratio 0.6836 to 0.7280 | pass |
| `interval_calibration` | `fold_average_quantile_atoms__correctly_specified` | positive | law QA, five folds, the fold-average target of the dose-quantile cap at 0.75: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9453 to 0.9634, SE ratio 0.9761 to 1.0341 | pass |
| `interval_calibration` | `fold_average_quantile_atoms__noise_control` | control | law QA, five folds, the fold-average target of the dose-quantile cap at 0.75: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8055 to 0.8386, SE ratio 0.6716 to 0.7140 | pass |
| `interval_calibration` | `fold_average_quantile_atoms__population_truth_control` | control | law QA, five folds, the fold-average target of the dose-quantile cap at 0.75: the fold-average rows are scored on the population target | the SE-ratio interval must fall below the calibration band | coverage 0.7549 to 0.7911, SE ratio 0.6037 to 0.6401 | pass |
| `interval_calibration` | `fold_average_quantile_atoms__shrunken_se_control` | control | law QA, five folds, the fold-average target of the dose-quantile cap at 0.75: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8168 to 0.8490, SE ratio 0.6835 to 0.7244 | pass |
| `interval_calibration` | `fold_average_stopping__correctly_specified` | positive | law Q, five folds, the fold-average target under stopping='sample_size' with a step bound of 0.1: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9487 to 0.9662, SE ratio 0.9600 to 1.0203 | pass |
| `interval_calibration` | `fold_average_stopping__noise_control` | control | law Q, five folds, the fold-average target under stopping='sample_size' with a step bound of 0.1: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8208 to 0.8528, SE ratio 0.6963 to 0.7386 | pass |
| `interval_calibration` | `fold_average_stopping__shrunken_se_control` | control | law Q, five folds, the fold-average target under stopping='sample_size' with a step bound of 0.1: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8101 to 0.8429, SE ratio 0.6714 to 0.7138 | pass |
| `interval_calibration` | `population_quantile_atoms__atom_normalisation_control` | control | law QA, one fold, the population target of a dose-quantile cap at 0.75 that holds the atom: node 2's tuning term divides the continuous sub-density by the weight off the atom | the SE-ratio interval must fall below the calibration band | coverage 0.8797 to 0.9065, SE ratio 0.7989 to 0.8478 | pass |
| `interval_calibration` | `population_quantile_atoms__correctly_specified` | positive | law QA, one fold, the population target of a dose-quantile cap at 0.75 that holds the atom: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9444 to 0.9627, SE ratio 0.9842 to 1.0456 | pass |
| `interval_calibration` | `population_quantile_atoms__noise_control` | control | law QA, one fold, the population target of a dose-quantile cap at 0.75 that holds the atom: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8205 to 0.8525, SE ratio 0.6927 to 0.7360 | pass |
| `interval_calibration` | `population_quantile_atoms__shrunken_se_control` | control | law QA, one fold, the population target of a dose-quantile cap at 0.75 that holds the atom: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8153 to 0.8477, SE ratio 0.6897 to 0.7312 | pass |
| `interval_calibration` | `population_quantile_atoms__term_dropped_control` | control | law QA, one fold, the population target of a dose-quantile cap at 0.75 that holds the atom: the reported standard error omits the tuning term of the curve | the SE-ratio interval must fall below the calibration band | coverage 0.7520 to 0.7884, SE ratio 0.6047 to 0.6409 | pass |
| `interval_calibration` | `population_quantile_in_jump__continuity_form_control` | control | law QA, one fold, the population target of a dose-quantile cap at 0.45, on the atom: the curve adds the continuity form of node 2's tuner influence at a quantile on the atom | the SE-ratio interval must fall above the calibration band | coverage 0.9869 to 0.9951, SE ratio 1.3364 to 1.4198 | pass |
| `interval_calibration` | `population_quantile_in_jump__correctly_specified` | positive | law QA, one fold, the population target of a dose-quantile cap at 0.45, on the atom: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9432 to 0.9617, SE ratio 0.9863 to 1.0478 | pass |
| `interval_calibration` | `population_quantile_in_jump__noise_control` | control | law QA, one fold, the population target of a dose-quantile cap at 0.45, on the atom: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8277 to 0.8591, SE ratio 0.7036 to 0.7473 | pass |
| `interval_calibration` | `population_quantile_in_jump__shrunken_se_control` | control | law QA, one fold, the population target of a dose-quantile cap at 0.45, on the atom: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8225 to 0.8544, SE ratio 0.6903 to 0.7333 | pass |
| `interval_calibration` | `population_quantile_repeats__correctly_specified` | positive | law Q, five folds on the classifier route repeated three times, the population target: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9384 to 0.9576, SE ratio 0.9700 to 1.0299 | pass |
| `interval_calibration` | `population_quantile_repeats__noise_control` | control | law Q, five folds on the classifier route repeated three times, the population target: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8170 to 0.8493, SE ratio 0.6838 to 0.7250 | pass |
| `interval_calibration` | `population_quantile_repeats__shrunken_se_control` | control | law Q, five folds on the classifier route repeated three times, the population target: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8093 to 0.8421, SE ratio 0.6791 to 0.7214 | pass |
| `interval_calibration` | `population_regression_atoms__atom_term_dropped_control` | control | law Q2A (atoms 0 and 1), one fold, the population target of a linear quantile regression cap on W: the reported standard error omits the atom term of node 2's cap derivative | the SE-ratio interval must fall below the calibration band | coverage 0.8364 to 0.8671, SE ratio 0.7151 to 0.7605 | pass |
| `interval_calibration` | `population_regression_atoms__correctly_specified` | positive | law Q2A (atoms 0 and 1), one fold, the population target of a linear quantile regression cap on W: both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9405 to 0.9594, SE ratio 0.9580 to 1.0178 | pass |
| `interval_calibration` | `population_regression_atoms__noise_control` | control | law Q2A (atoms 0 and 1), one fold, the population target of a linear quantile regression cap on W: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8093 to 0.8421, SE ratio 0.6738 to 0.7175 | pass |
| `interval_calibration` | `population_regression_atoms__shrunken_se_control` | control | law Q2A (atoms 0 and 1), one fold, the population target of a linear quantile regression cap on W: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8044 to 0.8375, SE ratio 0.6705 to 0.7123 | pass |
| `interval_calibration` | `population_regression_atoms__term_dropped_control` | control | law Q2A (atoms 0 and 1), one fold, the population target of a linear quantile regression cap on W: the reported standard error omits the tuning term of the curve | the SE-ratio interval must fall below the calibration band | coverage 0.7574 to 0.7935, SE ratio 0.5968 to 0.6356 | pass |
<!-- /generated -->

The regression cell's declared drift did not show: its SE ratio is 0.987, so no row needed the
declared exception. The three arms extended in the pilot (the jump, fitted and stopping cells)
confirmed no departure, so they carry no declared reading.

## Measured values and declared margins

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | paired replications |
| `n` | 2000 | observations per paired replication |
| `independent_tests_passed` | 2 | truth tests passing |
| `independent_tests_total` | 2 | truth tests reported |
| `paired_tests_passed` | 0 | paired comparisons passing |
| `paired_tests_total` | 0 | paired comparisons reported |
| `property_cells_passed` | 27 | property cells passing |
| `property_cells_total` | 27 | property cells reported |
| `max_standardized_bias` | 0.0355 | largest primary standardized bias |
| `min_coverage` | 0.9450 | lowest primary coverage |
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
| `margin:type_i_ceiling` | 0.1000 | type-I upper bound |
| `margin:paired_difference` | 0.1500 | paired similarity margin in pooled SDs |
| `margin:rmse_noninferiority` | 1.1000 | RMSE-ratio noninferiority bound |
| `margin:coverage_noninferiority` | -0.0250 | coverage-difference noninferiority bound |
| `margin:calibration_noninferiority` | 0.0500 | calibration-excess noninferiority bound |
| `margin:minimum_power` | 0.8000 | power lower bound |
| `margin:root_n_slope` | -0.5000 | expected root-n slope |
| `margin:root_n_slope_lower` | -0.6250 | root-n slope lower bound |
| `margin:root_n_slope_upper` | -0.3750 | root-n slope upper bound |
| `margin:excluded_slope` | -0.2500 | slower rate the interval must exclude |
| `margin:shrunken_se_factor` | 0.7000 | negative-control SE multiplier |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 10 | the same bound, in primary replications |

## Limits

| limit | what it means for use |
| --- | --- |
| three laws with two nodes and a Beta outcome | the evidence covers these laws and claims no rate |
| the density is an oracle on the density route | the classifier cell reads a learned ratio |
| the atoms sit at node 2 | a tuned cap at an atom of node 1 rests on the same code path and on the fast-tier witnesses |
| there is no external comparator | no other implementation fits these targets |

## Scope of the checks

The fitted policy studied keeps the first dose and shifts the second by an amount its fitting step
chose.

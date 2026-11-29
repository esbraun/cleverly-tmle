---
orphan: true
---

# Tuned caps at a dose with atoms, fitted policies, stopping rules and repeated splits

This study is declared and has not run. It extends [`mtp-tuning`](mtp-tuning.md) to the
compositions of a tuned cap that a longitudinal fit accepts beyond the shipped ones. They are a
cap tuned at a dose with declared atoms on both targets, a fitted policy and a declared stopping
rule on the fold-average target, and repeated splits on the population target.
The [modified treatment policies at a node](../longitudinal-tmle.md#modified-treatment-policies-at-a-node)
section states the estimators and their conditions. The page joins the method-evidence index when
the study registers its run.

No other implementation fits a tuned cap or the fold-average target of a fitted policy, so the
study has no comparator and no pending reference. The publication policy is `reporting`.

| part | what it is | status |
| --- | --- | --- |
| Python property evidence | exact laws by quadrature, interval calibration of seven cells with their controls | declared; the pilot sets the replication count |
| comparator runs | none | no implementation fits these targets |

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

An 800-draw pilot of every cell sets the declared count and the noise scale of each noise control.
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

## Limits

| limit | what it means for use |
| --- | --- |
| three laws with two nodes and a Beta outcome | the evidence covers these laws and claims no rate |
| the density is an oracle on the density route | the classifier cell reads a learned ratio |
| the atoms sit at node 2 | a tuned cap at an atom of node 1 rests on the same code path and on the fast-tier witnesses |
| there is no external comparator | no other implementation fits these targets |

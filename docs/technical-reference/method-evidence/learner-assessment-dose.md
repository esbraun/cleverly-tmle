# Learner-assessment readings on a dose

**Recorded before** the [outcome floor](../point-treatment-tmle.md#the-outcome-floor) that targeting
resolves from the outcome (X337). A paired screen of the first five draws of each cell at both
versions moves each estimate by less than 0.0001 standard errors and a cell's average standard error
by less than 0.01 percent, and changes the coverage of no interval, so the result stands. The
[recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

This study validates the readings that `cleverly` prints about a user's own learners on a point
`TMLE` fit of a continuous dose, not the learners themselves. Two are new checks of the treatment
mechanism in `result.diagnostics.learners()`: the coverage test of the out-of-fold dose density
(`checks=("density",)`) and the balance check of the policy's density ratio
(`checks=("ratio_balance",)`). Two are Part A's readings run on a dose: the subsample ladder of
`refute` and the training-size drift. [The dose checks](../validation-methods.md#refutation-operations)
define the statistics, and [learners as nuisance models](../nuisance-learners.md) defines the
ladder and drift.

The study asks four questions. Do the coverage and balance tests hold their level on the true
density and ratio, and fail it when their null is broken on purpose? Does each detect a
mechanism fitted without a confounder, while the weaker tests it replaces do not? Does the
ladder separate an in-sample pipeline, whose standard error is known to fall short, from a
cross-fitted one, on a scalar dose, a clustered dose and a dose with missing outcomes? What do
the drift readings and each pipeline's direct simulation look like? The last question has no
verdict.

**No canonical implementation is compared.** No maintained package computes these readings. The
zero-row equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| laws | D1: $W = (W_1, \dots, W_4, B_1)$, four standard normal covariates and a fair coin; $A = \mu(W) + e_A$ with $\mu(W) = 0.6 W_1 - 0.5 W_2 + 0.4 B_1 + 0.5 W_3 B_1$ and $e_A \sim N(0, 1)$; $Y = A (1 + 0.4 W_1) - 0.15 A^2 + 0.5 W_1^2 + 0.8 W_2 W_3 + B_1 + e_Y$ with $e_Y \sim (0.6 + 0.4 \lvert W_1 \rvert) N(0, 1)$. The target is `Shift(0.5, cap=None)`, whose mean outcome is exactly 1.60025. D1-M: D1 with outcomes missing at random, $\operatorname{logit} P(\Delta = 1 \mid A, W) = 1.5 + 0.5 W_1 - 0.4 A$. D1-C: 200 clusters of 5 rows, with a cluster covariate in the dose and the outcome and cluster effects on both that $W$ does not hold; its target is 1.53875. $n = 1000$ |
| pipelines | Q-ok: a cross-fitted `TMLE` with a degree-2 polynomial GLM and extremely randomized trees in the outcome Super Learner and a logistic hazard density with pairwise $W$ terms. Q-drop: Q-ok with `treatment_covariates` dropping $W_2$, so its density is the true law given the reduction (Zhao et al. 2021, Thm. 1) and its declared restriction is false. Q-ratio-ok, Q-ratio-mis and Q-ratio-int: the classifier route with a logistic on $[a, W, W_3 B_1]$, the same without $W_2$, and without $W_3 B_1$. Q-ins: in sample with a random-forest outcome, whose standard error falls short. Q-slow: a $k$-nearest-neighbour outcome, consistent but slow. Q-ok-M and Q-ins-M on D1-M (in sample, a polynomial or a random-forest outcome), Q-ok-C and Q-ins-C on D1-C. The oracle: the true conditional CDF and ratio passed to the test functions directly |
| coverage and balance | 200 data sets each of Q-ok and Q-drop through `learners(checks=("density", "ratio_balance"))`, with Q-drop's PITs also read on the intercept-only basis (C1) and on the default basis of the declared covariates (C2); 200 each of Q-ratio-ok, Q-ratio-mis and Q-ratio-int through `checks=("ratio_balance",)`, with Q-ratio-mis also read on functions of the declared covariates alone (C4) |
| oracle | 1,000 data sets per cell: the coverage test on D1 and, one row per cluster, on D1-C; the balance test on D1 and, with the cluster sandwich, on D1-C; the right side of the identity read at the observed dose (C3), every row of D1-C in the coverage null (C5) and the row sandwich on D1-C (C6) |
| subsample ladder | on 200 data sets of each of Q-ok, Q-ins, Q-ok-M and Q-ins-M, `refute(tests=("subset",), subset_fraction=(0.7, 0.2005), n_replicates=120)`; on 200 each of Q-ok-C and Q-ins-C, the 0.7 rung only (fewer than 800 clusters). Each rung's $\rho$ and its two-sided 5% test |
| drift | on 200 data sets each of Q-ok and Q-slow, `diagnostics.learners(checks=("drift",))`; on Q-ok-M's ladder data sets, drift and the overfit gap's refusal |
| direct simulations | 2,000 draws of every fitted pipeline at $n = 1000$, and of Q-slow at $n = 4000$ |
| primary rows | Q-ok's shift on 1,000 draws of D1, a sanity row on the law that no verdict reads |
| declared supplement | the 1,000 coverage and balance data sets refitted on their committed seeds, every committed row reproduced (flags exactly, numbers within 1e-9), recording the tail-index warning on each ratio, the three local coverage tests and the ten-bin PIT histogram; and Q-ok's coverage test on 200 data sets of $n = 4000$ on a seed stream of its own |
| seeds | `seed=20271321` and `resampling_seed=20271322`; every family draws from its own labelled stream |
| policy | `reporting` |

The laws, pipelines, rules, counts and seeds were fixed before the run in
`tests/studies/learner_assessment_dose.py` and `tests/studies/_learner_assessment_dose_rules.py`,
and `tests/unit/test_learner_assessment_dose_design.py` pins the design numbers and recomputes
each rule's pass probability from the declared pilots.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law D1: four normal covariates and a fair coin, a Gaussian dose whose mean has a W3 B1 interaction, a nonlinear heteroscedastic outcome, n = 1,000 | `shift` | the mean outcome under Shift(0.5, cap=None), exactly 1.60025 under D1 | `cleverly` cross-fitted `TMLE` of pipeline Q-ok (a degree-2 polynomial GLM and extremely randomized trees in the outcome Super Learner, a pairwise-W logistic hazard density), the primary phase of the dose learner-assessment study: a sanity row on the law | -0.0062 to 0.0053 | 0.9680 | 1.0858 | pass |
<!-- /generated -->

## Theory properties

| family | what it asks | how it fails |
| --- | --- | --- |
| `dose_oracle` | on the true density and ratio, does the coverage test reject in 33 to 69 of 1,000 data sets (G1 on D1, G7 on D1-C one row per cluster), and the balance test in at most 69 (G3 on D1, G8 on D1-C with the cluster sandwich) | a count outside its range; or a mutated test (C3, C5, C6) that does not exceed 69, which would mean the cell cannot see a broken null |
| `dose_coverage` | does the coverage test flag Q-drop in at least 172 of 200 data sets, with its 95% Clopper-Pearson interval above Q-ok's (G2) | Q-drop below the floor or the intervals overlapping; or the intercept-only basis (C1) or the basis on the declared covariates (C2) passing the same rule, which would mean the control sees the reduction |
| `dose_balance` | does the balance check flag Q-ratio-mis in at least 172 of 200, with its interval above Q-ratio-ok's (G4) | as G2; or the functions of the declared covariates alone (C4) passing the rule |
| `dose_ladder` | at the 0.7 rung, does the in-sample pipeline's count of rejections with $\rho > 1$ have a 95% Clopper-Pearson interval above the cross-fitted one's, on D1 (G5), D1-C (G6) and D1-M (G9); does a stored SE scaled by 0.8 move every $\rho$ by exactly 1.25 (G5') | intervals that overlap; any $\rho$ off the identity. The 0.2005 rung, Q-ok-M's drift and the overfit gap's refusal are reported only |
| `dose_drift` | the drift readings on Q-ok and Q-slow | reported with no verdict: drift ships as a reading |
| `dose_status` | each pipeline's bias, SE ratio and coverage by direct simulation | reported with no verdict |

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `dose_balance` | `Q-ratio-int__balance` | diagnostic | Q-ratio-int, the classifier route without the W3 B1 interaction: whether the balance check flags | reported with no verdict | rejection rate 0.0100, 99% interval 0.000519 to 0.0455, mean largest absolute z 1.6698 | reported |
| `dose_balance` | `Q-ratio-mis__balance` | positive | Q-ratio-mis, the classifier route fitted without W2: whether the balance check flags | at least 172 of 200 data sets flagged, with its 95% Clopper-Pearson interval above the valid pipeline's | rejection rate 1, 99% interval 0.9739 to 1, mean largest absolute z 12.1846 | pass |
| `dose_balance` | `Q-ratio-mis__narrow` | positive | Q-ratio-mis, the classifier route fitted without W2: the balance check with its functions on the declared covariates alone (C4) | fails the detection rule (a control: the mutation cannot see the defect) | rejection rate 0.0250, 99% interval 0.0054 to 0.0691 | pass |
| `dose_balance` | `Q-ratio-ok__balance` | positive | Q-ratio-ok, a classifier-route TMLE with the interaction term: whether the balance check flags | read by G4's detection rule; the verdict is G4's, not one on this pipeline's ratio | rejection rate 0.0550, 99% interval 0.0219 to 0.1106, mean largest absolute z 1.7493 | pass |
| `dose_coverage` | `Q-drop__balance` | diagnostic | Q-drop, Q-ok with the density fitted without W2: whether the balance check flags its density-route ratio | reported with no verdict | rejection rate 0.9850, 99% interval 0.9462 to 0.9983, mean largest absolute z 8.5654 | reported |
| `dose_coverage` | `Q-drop__coverage` | positive | Q-drop, Q-ok with the density fitted without W2: whether the coverage test's global p-value is at most 0.05 | at least 172 of 200 data sets flagged, with its 95% Clopper-Pearson interval above the valid pipeline's | rejection rate 1, 99% interval 0.9739 to 1, mean p-value 0.0050 | pass |
| `dose_coverage` | `Q-drop__intercept` | positive | Q-drop, Q-ok with the density fitted without W2: the coverage test on the intercept basis, a PIT uniformity test (C1) | fails the detection rule (a control: the mutation cannot see the defect) | rejection rate 0.0050, 99% interval 0.000025 to 0.0366 | pass |
| `dose_coverage` | `Q-drop__restricted` | positive | Q-drop, Q-ok with the density fitted without W2: the coverage test on the default basis of the declared covariates alone (C2) | fails the detection rule (a control: the mutation cannot see the defect) | rejection rate 0.1100, 99% interval 0.0604 to 0.1790 | pass |
| `dose_coverage` | `Q-ok__balance` | diagnostic | Q-ok, a cross-fitted density-route TMLE with a valid estimate and an inexact hazard density: whether the balance check flags its density-route ratio | reported with no verdict | rejection rate 0.1700, 99% interval 0.1077 to 0.2486, mean largest absolute z 2.5160 | reported |
| `dose_coverage` | `Q-ok__coverage` | positive | Q-ok, a cross-fitted density-route TMLE with a valid estimate and an inexact hazard density: whether the coverage test's global p-value is at most 0.05 | read by G2's detection rule; the verdict is G2's, not one on this pipeline's density | rejection rate 0.1600, 99% interval 0.0995 to 0.2372, mean p-value 0.2875 | pass |
| `dose_drift` | `Q-ok__base` | diagnostic | Q-ok, a cross-fitted density-route TMLE with a valid estimate and an inexact hazard density: the base fit's shift estimate beside the drift reading | reported with no verdict | bias -0.0194 to 0.0071, coverage 0.9600 | reported |
| `dose_drift` | `Q-ok__delta_half` | diagnostic | Q-ok, a cross-fitted density-route TMLE with a valid estimate and an inexact hazard density: the drift check's Delta(1/2) in SE and its interval | reported with no verdict | mean Delta(1/2) -0.0303 SE, mean interval half-width 0.0667 SE | reported |
| `dose_drift` | `Q-slow__base` | diagnostic | Q-slow, a cross-fitted nearest-neighbour outcome, consistent but slow: the base fit's shift estimate beside the drift reading | reported with no verdict | bias -0.0882 to -0.0617, coverage 0.9350 | reported |
| `dose_drift` | `Q-slow__delta_half` | diagnostic | Q-slow, a cross-fitted nearest-neighbour outcome, consistent but slow: the drift check's Delta(1/2) in SE and its interval | reported with no verdict | mean Delta(1/2) -0.5061 SE, mean interval half-width 0.1451 SE | reported |
| `dose_ladder` | `Q-ins-C__top` | positive | Q-ins-C, the in-sample random-forest pipeline on D1-C: rho at the 0.7 rung (120 refits) and its two-sided 5% test, against Q-ok-C (G6) | its rate of upward rejections at the 0.7 rung has a 95% Clopper-Pearson interval above the valid pipeline's | rejection rate 0.5350, 99% interval 0.4417 to 0.6266, mean rho 1.1375; 107 rejections with rho > 1 and 0 with rho < 1 of 200 | pass |
| `dose_ladder` | `Q-ins-M__small` | diagnostic | Q-ins-M, the in-sample random-forest pipeline on D1-M: rho at the 0.2005 rung (120 refits) and its two-sided 5% test | reported with no verdict | rejection rate 0.8200, 99% interval 0.7401 to 0.8841, mean rho 1.2064; 164 rejections with rho > 1 and 0 with rho < 1 of 200 | reported |
| `dose_ladder` | `Q-ins-M__top` | positive | Q-ins-M, the in-sample random-forest pipeline on D1-M: rho at the 0.7 rung (120 refits) and its two-sided 5% test, against Q-ok-M (G9) | its rate of upward rejections at the 0.7 rung has a 95% Clopper-Pearson interval above the valid pipeline's | rejection rate 0.8450, 99% interval 0.7685 to 0.9045, mean rho 1.2403; 169 rejections with rho > 1 and 0 with rho < 1 of 200 | pass |
| `dose_ladder` | `Q-ins__small` | diagnostic | Q-ins, an in-sample TMLE with a random-forest outcome, whose SE falls short: rho at the 0.2005 rung (120 refits) and its two-sided 5% test | reported with no verdict | rejection rate 0.4850, 99% interval 0.3928 to 0.5780, mean rho 1.1241; 96 rejections with rho > 1 and 1 with rho < 1 of 200 | reported |
| `dose_ladder` | `Q-ins__top` | positive | Q-ins, an in-sample TMLE with a random-forest outcome, whose SE falls short: rho at the 0.7 rung (120 refits) and its two-sided 5% test, against Q-ok (G5) | its rate of upward rejections at the 0.7 rung has a 95% Clopper-Pearson interval above the valid pipeline's | rejection rate 0.5350, 99% interval 0.4417 to 0.6266, mean rho 1.1360; 106 rejections with rho > 1 and 1 with rho < 1 of 200 | pass |
| `dose_ladder` | `Q-ok-C__top` | positive | Q-ok-C, Q-ok on D1-C, 200 clusters of 5: rho at the 0.7 rung (120 refits) and its two-sided 5% test | read by G6's separation rule; the verdict is G6's, not one on this pipeline's SE | rejection rate 0.1150, 99% interval 0.0642 to 0.1850, mean rho 0.9542; 0 rejections with rho > 1 and 23 with rho < 1 of 200 | pass |
| `dose_ladder` | `Q-ok-M__drift` | diagnostic | Q-ok-M, an in-sample TMLE with a degree-2 polynomial outcome on D1-M, outcomes missing at random: the drift check's Delta(1/2) on its ladder data sets | reported with no verdict | mean Delta(1/2) -0.0017 SE, mean interval half-width 0.0800 SE | reported |
| `dose_ladder` | `Q-ok-M__overfit_refused` | diagnostic | Q-ok-M, an in-sample TMLE with a degree-2 polynomial outcome on D1-M, outcomes missing at random: whether the overfit gap reports the estimator's refusal | reported with no verdict | refused on a share 1 of data sets | reported |
| `dose_ladder` | `Q-ok-M__small` | diagnostic | Q-ok-M, an in-sample TMLE with a degree-2 polynomial outcome on D1-M, outcomes missing at random: rho at the 0.2005 rung (120 refits) and its two-sided 5% test | reported with no verdict | rejection rate 0.1300, 99% interval 0.0757 to 0.2026, mean rho 1.0068; 14 rejections with rho > 1 and 12 with rho < 1 of 200 | reported |
| `dose_ladder` | `Q-ok-M__top` | positive | Q-ok-M, an in-sample TMLE with a degree-2 polynomial outcome on D1-M, outcomes missing at random: rho at the 0.7 rung (120 refits) and its two-sided 5% test | read by G9's separation rule; the verdict is G9's, not one on this pipeline's SE | rejection rate 0.1300, 99% interval 0.0757 to 0.2026, mean rho 0.9855; 8 rejections with rho > 1 and 18 with rho < 1 of 200 | pass |
| `dose_ladder` | `Q-ok__scaled_top` | positive | Q-ok, a cross-fitted density-route TMLE with a valid estimate and an inexact hazard density: the 0.7 rung's rho read again with the stored SE scaled by 0.8 (G5') | every rho moves by exactly 1.25 (relative tolerance 1e-9) | mean rho 1.1649 | pass |
| `dose_ladder` | `Q-ok__small` | diagnostic | Q-ok, a cross-fitted density-route TMLE with a valid estimate and an inexact hazard density: rho at the 0.2005 rung (120 refits) and its two-sided 5% test | reported with no verdict | rejection rate 0.1700, 99% interval 0.1077 to 0.2486, mean rho 0.9756; 10 rejections with rho > 1 and 24 with rho < 1 of 200 | reported |
| `dose_ladder` | `Q-ok__top` | positive | Q-ok, a cross-fitted density-route TMLE with a valid estimate and an inexact hazard density: rho at the 0.7 rung (120 refits) and its two-sided 5% test | read by G5's separation rule; the verdict is G5's, not one on this pipeline's SE | rejection rate 0.2050, 99% interval 0.1368 to 0.2877, mean rho 0.9319; 3 rejections with rho > 1 and 38 with rho < 1 of 200 | pass |
| `dose_oracle` | `D1-C__balance` | positive | the balance check on D1-C's true ratio with the cluster sandwich (G8) | at most 69 of 1,000 data sets flagged | rejection rate 0.0580, 99% interval 0.0406 to 0.0797 | pass |
| `dose_oracle` | `D1-C__balance_rows` | positive | the balance check on D1-C with the row sandwich (C6) | more than 69 of 1,000 data sets rejected (a control that must fail) | rejection rate 0.1080, 99% interval 0.0841 to 0.1357 | pass |
| `dose_oracle` | `D1-C__coverage` | positive | the coverage test on D1-C's true density, one row per cluster (G7) | at least 33 and at most 69 of 1,000 data sets rejected | rejection rate 0.0490, 99% interval 0.0331 to 0.0693, mean p-value 0.4921 | pass |
| `dose_oracle` | `D1-C__coverage_all_rows` | positive | the coverage test on D1-C reading every row (C5) | more than 69 of 1,000 data sets rejected (a control that must fail) | rejection rate 0.1460, 99% interval 0.1185 to 0.1770 | pass |
| `dose_oracle` | `D1__balance` | positive | the balance check on D1's true shift ratio (G3) | at most 69 of 1,000 data sets flagged | rejection rate 0.0440, 99% interval 0.0290 to 0.0635 | pass |
| `dose_oracle` | `D1__balance_right_at_a` | positive | the balance check with the right side read at the observed dose (C3) | more than 69 of 1,000 data sets rejected (a control that must fail) | rejection rate 1, 99% interval 0.9947 to 1 | pass |
| `dose_oracle` | `D1__coverage` | positive | the coverage test on D1's true density (G1) | at least 33 and at most 69 of 1,000 data sets rejected | rejection rate 0.0500, 99% interval 0.0339 to 0.0705, mean p-value 0.4995 | pass |
| `dose_status` | `Q-drop__n1000` | diagnostic | Q-drop, Q-ok with the density fitted without W2: its estimate and SE on 2,000 direct draws at n = 1,000 | reported with no verdict | bias -0.0057 to 0.0025, coverage 0.9570, SE ratio 1.0091 | reported |
| `dose_status` | `Q-ins-C__n1000` | diagnostic | Q-ins-C, the in-sample random-forest pipeline on D1-C: its estimate and SE on 2,000 direct draws at n = 1,000 | reported with no verdict | bias -0.0256 to -0.0129, coverage 0.9100, SE ratio 0.8749 | reported |
| `dose_status` | `Q-ins-M__n1000` | diagnostic | Q-ins-M, the in-sample random-forest pipeline on D1-M: its estimate and SE on 2,000 direct draws at n = 1,000 | reported with no verdict | bias -0.0390 to -0.0304, coverage 0.8660, SE ratio 0.8615 | reported |
| `dose_status` | `Q-ins__n1000` | diagnostic | Q-ins, an in-sample TMLE with a random-forest outcome, whose SE falls short: its estimate and SE on 2,000 direct draws at n = 1,000 | reported with no verdict | bias -0.0306 to -0.0224, coverage 0.8965, SE ratio 0.8886 | reported |
| `dose_status` | `Q-ok-C__n1000` | diagnostic | Q-ok-C, Q-ok on D1-C, 200 clusters of 5: its estimate and SE on 2,000 direct draws at n = 1,000 | reported with no verdict | bias -0.0095 to 0.0030, coverage 0.9625, SE ratio 1.0741 | reported |
| `dose_status` | `Q-ok-M__n1000` | diagnostic | Q-ok-M, an in-sample TMLE with a degree-2 polynomial outcome on D1-M, outcomes missing at random: its estimate and SE on 2,000 direct draws at n = 1,000 | reported with no verdict | bias -0.0042 to 0.0042, coverage 0.9575, SE ratio 1.0447 | reported |
| `dose_status` | `Q-ok__n1000` | diagnostic | Q-ok, a cross-fitted density-route TMLE with a valid estimate and an inexact hazard density: its estimate and SE on 2,000 direct draws at n = 1,000 | reported with no verdict | bias -0.0048 to 0.0033, coverage 0.9725, SE ratio 1.0980 | reported |
| `dose_status` | `Q-ratio-mis__n1000` | diagnostic | Q-ratio-mis, the classifier route fitted without W2: its estimate and SE on 2,000 direct draws at n = 1,000 | reported with no verdict | bias -0.0058 to 0.0021, coverage 0.9530, SE ratio 0.9968 | reported |
| `dose_status` | `Q-ratio-ok__n1000` | diagnostic | Q-ratio-ok, a classifier-route TMLE with the interaction term: its estimate and SE on 2,000 direct draws at n = 1,000 | reported with no verdict | bias -0.0057 to 0.0023, coverage 0.9485, SE ratio 1.0065 | reported |
| `dose_status` | `Q-slow__n1000` | diagnostic | Q-slow, a cross-fitted nearest-neighbour outcome, consistent but slow: its estimate and SE on 2,000 direct draws at n = 1,000 | reported with no verdict | bias -0.0874 to -0.0779, coverage 0.9165, SE ratio 1.1749 | reported |
| `dose_status` | `Q-slow__n4000` | diagnostic | Q-slow, a cross-fitted nearest-neighbour outcome, consistent but slow: its estimate and SE on 2,000 direct draws at n = 4,000 | reported with no verdict | bias -0.0794 to -0.0742, coverage 0.7735, SE ratio 1.2498 | reported |
<!-- /generated -->

## Result

Every gated rule passed, and every control failed as required.

The coverage test and the balance test hold their level on the truth. On the true density the
coverage test rejected 0.0500 of 1,000 data sets on D1 and 0.0490 on D1-C with one row per
cluster; on the true ratio the balance test rejected 0.0440 on D1 and 0.0580 on D1-C with the
cluster sandwich. Each broken null is visible: the right side read at the observed dose rejected
on every data set, the all-rows coverage null on D1-C rejected 0.1460, and the row sandwich
0.1080.

Both checks see a mechanism fitted without $W_2$, and the tests they replace do not. The
coverage test flagged Q-drop's density on all 200 data sets. The PIT uniformity test (the
intercept-only basis) flagged it on 0.0050 of them, and the basis on the declared covariates on
0.1100, below Q-ok's 0.1600. The balance check flagged Q-ratio-mis's ratio on all 200, against
0.0550 for Q-ratio-ok, and moments in the declared covariates alone flagged it on 0.0250. On the
density route the balance check flagged Q-drop's ratio on 0.9850 of data sets.

The ladder separates the in-sample pipelines from the cross-fitted ones on all three laws. At the
0.7 rung Q-ins rejected with $\rho > 1$ on 106 of 200 data sets, against 3 for Q-ok; Q-ins-C on
107, against 0 for Q-ok-C; Q-ins-M on 169, against 8 for Q-ok-M. The scaled-SE identity held on
every data set. The direct simulations confirm each pipeline's status: the in-sample pipelines
cover 0.8965, 0.9100 and 0.8660, with SE ratios of 0.8886, 0.8749 and 0.8615, and Q-ok covers
0.9725.

The ladder's power against this shortfall is moderate, and a valid pipeline also rejects. A
one-shot ladder caught Q-ins's SE shortfall of about 11% (SE ratio 0.8886) on 106 of 200 data
sets, a rejection with $\rho > 1$; one more rejected with $\rho < 1$. Q-ok was rejected at the
0.7 rung on 41 of 200 data sets: 3 with $\rho > 1$ and 38 with $\rho < 1$. Q-ok-C was rejected on
23, all with $\rho < 1$. Their standard errors are long rather than short: the direct simulations
give SE ratios of 1.0980 and 1.0741.

A rung whose interval lies below 1 says the refits scatter
less than the reported SE predicts, so the SE may be longer than needed, or the variance may not
shrink as $1/m$. It is not the direction of a short SE, which is $\rho > 1$. A ladder rejection
is a reading about the SE, not a finding that the pipeline is wrong.

The readings with no verdict:

- **Coverage test on a learned density.** Q-ok's density was flagged on 0.1600 of data sets at
  $n = 1000$ (mean p-value 0.2875). Its logistic hazard has free bin intercepts and covariate
  effects shared across bins, which cannot represent a Gaussian location family exactly, so a
  flag reads real misfit of the density. Q-ok's estimate still covered 0.9725 over 2,000 direct
  draws: a flag is about the density, and whether the estimate moves is what drift and the swaps
  read. The same density went unflagged on 168 of 200 data sets (0.84), so no flag is not a
  finding that the density is right. At $n = 4000$ the coverage test flagged it on all 200 data
  sets of the supplement: the misfit stays the same, and the test resolves it as $n$ grows. The
  estimate's coverage was measured at $n = 1000$ only.
- **Balance check of a density-route ratio.** Q-ok's ratio, read from its binned density, was
  flagged on 0.1700, and Q-drop's on 0.9850.
- **A missing interaction.** Q-ratio-int, whose ratio omits the $W_3 B_1$ term, was flagged on
  0.0100: the default functions hold no product of covariates, so the check cannot see it.
- **Drift.** Q-slow's mean $\Delta(1/2)$ was -0.5061 standard errors, against -0.0303 for Q-ok
  and -0.0017 for Q-ok-M. Q-slow's direct simulation confirms its status: coverage 0.9165 at
  $n = 1000$ and 0.7735 at $n = 4000$.
- **Overfit gap.** On every one of Q-ok-M's data sets the overfit gap reported the estimator's
  refusal of a cross-fitted dose fit with missing outcomes, and refitted nothing.
- **The tail-index warning** (the supplement). It fired on 0.72 of Q-ok's density-route ratios
  at $n = 1000$ (median tail index 2.2338) and on 0.925 at $n = 4000$ (median 2.0973). It fired
  on 0.155 of Q-drop's, and on none of the 600 classifier-route ratios, whose median tail indices
  were 5.0793 to 5.8319. Q-ok's interval covered 0.9725 at $n = 1000$, so on the density route
  the warning reads the tail of the fitted bins, not the interval. Of Q-ok's 34 balance flags at
  $n = 1000$, 23 carried the warning; at $n = 4000$ the balance check flagged 0.875 of data sets,
  and 161 of those 175 flags carried it.
- **Local tests and the PIT histogram** (the supplement). The local tests, Bonferroni over three
  points and read at 0.05, rejected on 0.555 to 0.605 of Q-drop's data sets, on 0.005 to 0.025 of
  Q-ok's at $n = 1000$ (1 to 5 of 200, readings rather than a measure of power), and on 0.225
  to 0.23 at $n = 4000$; they never flag, and the first point is the end where the component's
  largest loading is low. Q-drop's pooled PIT
  histogram held between 0.0895 and 0.1099 of the PITs in each tenth, close to flat as Zhao et
  al.'s Thm. 1 predicts for a density fitted on a reduction. That is why the PIT uniformity test
  (C1) flagged Q-drop on 0.0050 while the coverage test flagged it on all 200.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | primary replications |
| `n` | 1000 | observations per primary replication |
| `independent_tests_total` | 1 | primary tests against truth |
| `independent_tests_passed` | 1 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 21 | repeated-sampling property cells |
| `property_cells_passed` | 21 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0060 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9680 | lowest measured primary-study coverage |
| `properties[dose_oracle/D1__coverage]:rejection_rate` | 0.0500 | coverage test on D1's true density (G1) |
| `properties[dose_oracle/D1-C__coverage]:rejection_rate` | 0.0490 | coverage test on D1-C, one row per cluster (G7) |
| `properties[dose_oracle/D1__balance]:rejection_rate` | 0.0440 | balance test on D1's true ratio (G3) |
| `properties[dose_oracle/D1-C__balance]:rejection_rate` | 0.0580 | balance test on D1-C, cluster sandwich (G8) |
| `properties[dose_oracle/D1__balance_right_at_a]:rejection_rate` | 1 | right side at the observed dose (C3) |
| `properties[dose_oracle/D1-C__coverage_all_rows]:rejection_rate` | 0.1460 | all-rows coverage null on D1-C (C5) |
| `properties[dose_oracle/D1-C__balance_rows]:rejection_rate` | 0.1080 | row sandwich on D1-C (C6) |
| `properties[dose_coverage/Q-drop__coverage]:rejection_rate` | 1 | coverage test on Q-drop (G2) |
| `properties[dose_coverage/Q-ok__coverage]:rejection_rate` | 0.1600 | coverage test on Q-ok |
| `properties[dose_coverage/Q-drop__intercept]:rejection_rate` | 0.0050 | intercept-only basis on Q-drop (C1) |
| `properties[dose_coverage/Q-drop__restricted]:rejection_rate` | 0.1100 | basis on the declared covariates on Q-drop (C2) |
| `properties[dose_coverage/Q-ok__balance]:rejection_rate` | 0.1700 | balance check on Q-ok's density-route ratio |
| `properties[dose_coverage/Q-drop__balance]:rejection_rate` | 0.9850 | balance check on Q-drop's density-route ratio |
| `properties[dose_balance/Q-ratio-mis__balance]:rejection_rate` | 1 | balance check on Q-ratio-mis (G4) |
| `properties[dose_balance/Q-ratio-ok__balance]:rejection_rate` | 0.0550 | balance check on Q-ratio-ok |
| `properties[dose_balance/Q-ratio-mis__narrow]:rejection_rate` | 0.0250 | functions of the declared covariates on Q-ratio-mis (C4) |
| `properties[dose_balance/Q-ratio-int__balance]:rejection_rate` | 0.0100 | balance check on Q-ratio-int |
| `upward_rejections:dose_ladder/Q-ins__top` | 106 | Q-ins's rejections with rho > 1 at the 0.7 rung (G5) |
| `upward_rejections:dose_ladder/Q-ok__top` | 3 | Q-ok's rejections with rho > 1 at the 0.7 rung |
| `downward_rejections:dose_ladder/Q-ok__top` | 38 | Q-ok's rejections with rho < 1 at the 0.7 rung |
| `upward_rejections:dose_ladder/Q-ins-C__top` | 107 | Q-ins-C's rejections with rho > 1 (G6) |
| `upward_rejections:dose_ladder/Q-ok-C__top` | 0 | Q-ok-C's rejections with rho > 1 |
| `downward_rejections:dose_ladder/Q-ok-C__top` | 23 | Q-ok-C's rejections with rho < 1 |
| `upward_rejections:dose_ladder/Q-ins-M__top` | 169 | Q-ins-M's rejections with rho > 1 (G9) |
| `upward_rejections:dose_ladder/Q-ok-M__top` | 8 | Q-ok-M's rejections with rho > 1 |
| `properties[dose_ladder/Q-ins__top]:rejection_rate` | 0.5350 | Q-ins's two-sided rejection rate at the 0.7 rung |
| `downward_rejections:dose_ladder/Q-ins__top` | 1 | Q-ins's rejections with rho < 1 at the 0.7 rung |
| `upward_rejections:dose_ladder/Q-ins__small` | 96 | Q-ins's rejections with rho > 1 at the 0.2005 rung |
| `downward_rejections:dose_ladder/Q-ins__small` | 1 | Q-ins's rejections with rho < 1 at the 0.2005 rung |
| `upward_rejections:dose_ladder/Q-ok__small` | 10 | Q-ok's rejections with rho > 1 at the 0.2005 rung |
| `downward_rejections:dose_ladder/Q-ok__small` | 24 | Q-ok's rejections with rho < 1 at the 0.2005 rung |
| `downward_rejections:dose_ladder/Q-ok-M__top` | 18 | Q-ok-M's rejections with rho < 1 at the 0.7 rung |
| `upward_rejections:dose_ladder/Q-ok-M__small` | 14 | Q-ok-M's rejections with rho > 1 at the 0.2005 rung |
| `downward_rejections:dose_ladder/Q-ok-M__small` | 12 | Q-ok-M's rejections with rho < 1 at the 0.2005 rung |
| `upward_rejections:dose_ladder/Q-ins-M__small` | 164 | Q-ins-M's rejections with rho > 1 at the 0.2005 rung |
| `downward_rejections:dose_ladder/Q-ins-M__top` | 0 | Q-ins-M's rejections with rho < 1 at the 0.7 rung |
| `mean_log_rho:dose_ladder/Q-ok__top` | -0.0788 | mean log rho, Q-ok at the 0.7 rung |
| `sd_log_rho:dose_ladder/Q-ok__top` | 0.1329 | its SD over data sets |
| `mean_log_rho:dose_ladder/Q-ok__small` | -0.0326 | Q-ok at the 0.2005 rung |
| `sd_log_rho:dose_ladder/Q-ok__small` | 0.1317 | its SD |
| `mean_log_rho:dose_ladder/Q-ins__top` | 0.1247 | Q-ins at the 0.7 rung |
| `sd_log_rho:dose_ladder/Q-ins__top` | 0.0750 | its SD |
| `mean_log_rho:dose_ladder/Q-ins__small` | 0.1143 | Q-ins at the 0.2005 rung |
| `sd_log_rho:dose_ladder/Q-ins__small` | 0.0746 | its SD |
| `mean_log_rho:dose_ladder/Q-ok-C__top` | -0.0493 | Q-ok-C at the 0.7 rung |
| `sd_log_rho:dose_ladder/Q-ok-C__top` | 0.0698 | its SD |
| `mean_log_rho:dose_ladder/Q-ins-C__top` | 0.1266 | Q-ins-C at the 0.7 rung |
| `sd_log_rho:dose_ladder/Q-ins-C__top` | 0.0674 | its SD |
| `mean_log_rho:dose_ladder/Q-ok-M__top` | -0.0177 | Q-ok-M at the 0.7 rung |
| `sd_log_rho:dose_ladder/Q-ok-M__top` | 0.0790 | its SD |
| `mean_log_rho:dose_ladder/Q-ok-M__small` | 0.0027 | Q-ok-M at the 0.2005 rung |
| `sd_log_rho:dose_ladder/Q-ok-M__small` | 0.0906 | its SD |
| `mean_log_rho:dose_ladder/Q-ins-M__top` | 0.2052 | Q-ins-M at the 0.7 rung |
| `sd_log_rho:dose_ladder/Q-ins-M__top` | 0.1301 | its SD |
| `mean_log_rho:dose_ladder/Q-ins-M__small` | 0.1848 | Q-ins-M at the 0.2005 rung |
| `sd_log_rho:dose_ladder/Q-ins-M__small` | 0.0753 | its SD |
| `properties[dose_drift/Q-slow__delta_half]:mean_estimate` | -0.5061 | Q-slow's mean Delta(1/2) in SE |
| `properties[dose_drift/Q-ok__delta_half]:mean_estimate` | -0.0303 | Q-ok's mean Delta(1/2) in SE |
| `properties[dose_ladder/Q-ok-M__drift]:mean_estimate` | -0.0017 | Q-ok-M's mean Delta(1/2) in SE |
| `properties[dose_status/Q-ok__n1000]:coverage` | 0.9725 | Q-ok's coverage, 2,000 direct draws |
| `properties[dose_status/Q-ok__n1000]:se_ratio` | 1.0980 | Q-ok's SE ratio |
| `supplement[Q-ok/4000/coverage_flag/rate]:count` | 200 | supplement: Q-ok's coverage flags at n = 4,000, of 200 |
| `supplement[Q-ok/1000/coverage_flag/rate]:count` | 32 | supplement: the replayed Q-ok coverage flags at n = 1,000, of 200 |
| `supplement[Q-ok/4000/balance_flag/rate]:value` | 0.8750 | supplement: Q-ok's balance flag rate at n = 4,000 |
| `supplement[Q-ok/1000/tail_warning/rate]:value` | 0.7200 | supplement: tail-index warning rate, Q-ok's density-route ratio, n = 1,000 |
| `supplement[Q-ok/4000/tail_warning/rate]:value` | 0.9250 | the same at n = 4,000 |
| `supplement[Q-ok/1000/tail_index/median tail_index[+0.5]]:value` | 2.2338 | Q-ok's median tail index, n = 1,000 |
| `supplement[Q-ok/4000/tail_index/median tail_index[+0.5]]:value` | 2.0973 | the same at n = 4,000 |
| `supplement[Q-ok/1000/tail_warning/with_balance_flag]:count` | 23 | Q-ok's data sets with both the warning and a balance flag, n = 1,000 |
| `supplement[Q-ok/4000/tail_warning/with_balance_flag]:count` | 161 | the same at n = 4,000 |
| `supplement[Q-ok/4000/balance_flag/rate]:count` | 175 | Q-ok's balance flags at n = 4,000, of 200 |
| `supplement[Q-drop/1000/tail_warning/rate]:value` | 0.1550 | tail-index warning rate, Q-drop's density-route ratio |
| `supplement[Q-ratio-ok/1000/tail_warning/rate]:count` | 0 | warnings on Q-ratio-ok's 200 classifier ratios |
| `supplement[Q-ratio-mis/1000/tail_warning/rate]:count` | 0 | warnings on Q-ratio-mis's 200 |
| `supplement[Q-ratio-int/1000/tail_warning/rate]:count` | 0 | warnings on Q-ratio-int's 200 |
| `supplement[Q-ratio-ok/1000/tail_index/median tail_index[+0.5]]:value` | 5.0793 | Q-ratio-ok's median tail index |
| `supplement[Q-ratio-mis/1000/tail_index/median tail_index[+0.5]]:value` | 5.8319 | Q-ratio-mis's median tail index |
| `supplement[Q-drop/1000/local/local_pvalue_1[A]]:value` | 0.5550 | Q-drop's local rejections at the 10th-percentile point |
| `supplement[Q-drop/1000/local/local_pvalue_2[A]]:value` | 0.6050 | at the median point |
| `supplement[Q-drop/1000/local/local_pvalue_3[A]]:value` | 0.5850 | at the 90th-percentile point |
| `supplement[Q-ok/1000/local/local_pvalue_1[A]]:value` | 0.0250 | Q-ok's local rejections, 10th-percentile point, n = 1,000 |
| `supplement[Q-ok/1000/local/local_pvalue_3[A]]:value` | 0.0050 | 90th-percentile point |
| `supplement[Q-ok/4000/local/local_pvalue_2[A]]:value` | 0.2300 | Q-ok's local rejections, median point, n = 4,000 |
| `supplement[Q-ok/4000/local/local_pvalue_1[A]]:value` | 0.2250 | 10th-percentile point, n = 4,000 |
| `supplement[Q-drop/1000/pit/pit_bin_8[A]]:value` | 0.0895 | Q-drop's smallest pooled PIT share, ninth tenth |
| `supplement[Q-drop/1000/pit/pit_bin_2[A]]:value` | 0.1099 | Q-drop's largest pooled PIT share, third tenth |
| `properties[dose_status/Q-ok-C__n1000]:se_ratio` | 1.0741 | Q-ok-C's SE ratio |
| `properties[dose_status/Q-ins__n1000]:coverage` | 0.8965 | Q-ins's coverage |
| `properties[dose_status/Q-ins-C__n1000]:coverage` | 0.9100 | Q-ins-C's coverage |
| `properties[dose_status/Q-ins-M__n1000]:coverage` | 0.8660 | Q-ins-M's coverage |
| `properties[dose_status/Q-ins__n1000]:se_ratio` | 0.8886 | Q-ins's SE ratio |
| `properties[dose_status/Q-ins-C__n1000]:se_ratio` | 0.8749 | Q-ins-C's SE ratio |
| `properties[dose_status/Q-ins-M__n1000]:se_ratio` | 0.8615 | Q-ins-M's SE ratio |
| `properties[dose_status/Q-slow__n1000]:coverage` | 0.9165 | Q-slow's coverage at n = 1,000 |
| `properties[dose_status/Q-slow__n4000]:coverage` | 0.7735 | Q-slow's coverage at n = 4,000 |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:type_i_ceiling` | 0.1000 | type-I ceiling of the shared rules. No cell of this study reads it |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear. No cell of this study reads it; the detection floor of 172 of 200 is the study's own |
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
| The row publishes under the reporting policy, not gated | The fast tier recomputes each verdict and does not fail on a red one |
| There is no cross-implementation evidence | No maintained package computes these readings |
| One family of laws at one sample size, with scalar `Shift(0.5)` fits | The readings depend on the learners, the law, the policy and $n$. The study shows what they do on pipelines of known status, not that they detect every failing learner. Vector treatments, mixed densities with atoms, dose MSMs, fold-average and fitted policies, weighted fits and intermediates are covered by exact unit tests only |
| A flag reads the density, and no flag is not a finding | Q-ok's inexact density was flagged on 0.1600 of data sets at $n = 1000$ while its estimate covered 0.9725, and went unflagged on 0.84. At $n = 4000$ it was flagged on all 200. A flag says the miscalibration exceeds what the sample can hide, not that the estimate moves |
| The balance check reads a finite set of functions | A ratio that omits an interaction was flagged on only 0.0100. Add a `balance_functions` entry holding the product to read it |
| The ladder's power is moderate and a valid pipeline rejects | A one-shot ladder caught an SE about 11% short on 106 of 200 data sets, and Q-ok was rejected on 41 of 200, 38 of them with $\rho < 1$. Read a rejection's direction: below 1 is not the short-SE direction |
| Drift has no flag | The study reports the readings and leaves the judgement to the user |
| The tail-index warning fires on most density-route fits | It fired on 0.72 of Q-ok's ratios at $n = 1000$ and 0.925 at $n = 4000$, while Q-ok's interval covered 0.9725 at $n = 1000$. On the density route it reads the fitted bins' tail, not the interval. It fired on none of the 600 classifier-route ratios |

## Reproduction

The [fixture README](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_dose/README.md)
gives the regeneration command. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_dose/manifest.json)
records the seeds, margins, laws, source hashes, and result hashes. The
[replications](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_dose/replicates.parquet)
and [property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_dose/properties.csv)
carry every published row. The supplement's
[record](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_dose/supplement/manifest.json)
holds its readings, its summary and the replay of every committed row.

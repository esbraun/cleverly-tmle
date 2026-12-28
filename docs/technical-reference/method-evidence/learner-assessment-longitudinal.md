# Learner-assessment readings on longitudinal fits

**Recorded before** the change that withholds inference for an LTMLE or SDR regimen estimate near a
positivity violation. The study is reporting and licenses no row or label, so the result stands as
a record of the earlier route. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The run also predates the [bound ratio and the omission
reach](../longitudinal-tmle.md#finite-sample-choices-that-are-part-of-the-algorithm) (X340). They
withhold the interval of `always` and of the contrast in 1 of 20 replayed draws of `LC`, where the
former rule withheld none. No verdict reads these rows, so the result stands.

This study validates the readings that `cleverly` prints about a user's own learners on a
longitudinal `LTMLE`, `SDR` or `IPSI` fit, not the learners themselves. The checks are those of
`result.diagnostics.learners()` read at every node: the history test of each yes-or-no treatment
and censoring mechanism (`checks=("history",)`), the calibration slope of each
sequential-regression step, and the coverage test of a continuous node's density and the balance
check of its shift ratio (`checks=("density", "ratio_balance")`). Two are Part A's readings run
over time: the subsample ladder of `refute` and the training-size drift.
[Refutation operations](../validation-methods.md#refutation-operations), "Longitudinal learner
checks", defines the statistics, and [learners as nuisance models](../nuisance-learners.md)
defines the ladder and drift.

The study asks four questions. Does each test hold its level when it reads the true mechanism,
density or ratio, and fail it when its null is broken on purpose? Does each detect a nuisance
fitted without a variable it depends on, or an overfitted regression, while the weaker readings
it replaces do not? Does the ladder separate an in-sample pipeline, whose standard error is known
to fall short, from a cross-fitted one? What do the drift readings and each pipeline's direct
simulation look like? The last question has no verdict.

**No canonical implementation is compared.** No maintained package computes these readings. The
zero-row equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| laws | LC: three time points, $W_1 \sim N(0, 1)$, $W_2 \sim \text{Bernoulli}(0.5)$; for $t = 1, 2, 3$, $L_t = 0.4 L_{t-1} + 0.5 A_{t-1} + 0.3 W_1 + N(0, 1)$, $\operatorname{logit} P(A_t = 1 \mid H_t) = -0.3 + 0.6 L_t + 0.4 L_{t-1} + 0.8 A_{t-1} - 0.3 W_2$, retention after node $t$ with $\operatorname{logit} = 2.5 - 0.4 L_t + 0.3 A_t$, and $Y = 0.5 W_1 + 0.4 W_2 + \sum_t (0.4 L_t + 0.5 A_t) + N(0, 1)$. Its static truths are exactly $E[Y^{always}] = 2.18$ and $E[Y^{never}] = 0.20$; the IPSI target (odds times 2 against the natural course) is a declared Monte Carlo sum. LM: two continuous nodes, $A_1 = 0.5 W_1 + 0.4 W_2 + N(0, 1)$, $L_2 = 0.4 A_1 + 0.3 W_1 + N(0, 1)$, $A_2 = 0.5 L_2 + 0.3 A_1 - 0.3 W_2 + N(0, 1)$, $Y = A_1 + A_2 + 0.5 L_2 + 0.5 W_1 + N(0, 1)$, under `Shift(0.5, cap=None)` at both nodes, exactly $\psi = 1.54$. $n = 1000$ |
| pipelines | On LC: P-ok, `LTMLE` with correct GLM nuisances; P-ok-SDR and P-ok-SDR-SL, `SDR` with GLM or Super Learner regressions; P-ok-IPSI, `IPSI` with a correct propensity and misspecified regressions; P-ok-SL, an adaptive outcome regression whose reported SE falls short on most fits; P-gSL, Super Learner treatment and censoring mechanisms; P-gdrop and P-gdrop-IPSI, a treatment mechanism without the current covariate $L_t$; P-overfit, 1-nearest-neighbour outcome and pseudo-outcome regressions, and P-overfit-last, one at the last node only; P-ins, in-sample random-forest regressions; P-slow, nearest-neighbour regressions, consistent but slow. On LM: P-dok, a valid estimate with an inexact hazard density, and P-ddrop, the density without $L_2$; P-rok and P-rdrop, the classifier route with a correct ratio classifier and one without $L_2$. The oracles: LC's true node mechanisms and LM's true densities and ratios read by the same tests |
| history | 200 data sets each of P-ok, P-gSL and P-gdrop through `learners(checks=("history", "calibration"))`, with P-gdrop's fits also read on the own-input basis (K1) and the intercept-only basis (K2); 1,000 oracle data sets of the six node mechanisms |
| slopes | P-ok-SL, P-overfit and P-overfit-last on 200 data sets each, P-ok-SDR on 4,000 and P-ok-SDR-SL on 200; each P-overfit data set also reads a fit recalibrated on an independent draw (K3) |
| continuous nodes | P-dok and P-ddrop through `checks=("density", "ratio_balance")`, with P-ddrop's coverage also read on the basis of the reduced density's own inputs (K4); P-rok and P-rdrop through `checks=("ratio_balance",)`, with P-rdrop's balance also read on the reduced window (K5); 200 data sets each. 1,000 coverage-oracle and 4,000 balance-oracle data sets, with the balance identity's right side read at the observed treatment (K6) |
| ladder and drift | the ladder at the 0.7 rung, 120 refits: P-ok-SL and P-ins on 200 data sets each, P-ok-SDR on 100 and P-ok on 200 (printed); a stored SE scaled by 0.8. Drift on P-ok and P-slow, 200 each |
| direct simulations | 2,000 draws of every pipeline at $n = 1000$ and of P-slow at $n = 4000$, each against the exact truth |
| witnesses | the unit witnesses of the fast suite (T4(c), T5(a), T5(c), T5(e), T5(g), T5(i)) at their declared seed counts |
| pilot | 40 data sets per cell and 400 per oracle at `712deb24`, which fixed the caps of G3a (20 of 200) and G4a (32 of 200), kept G4s on P-ok-SDR and gated G10 at a predictive pass probability of 0.9976 |
| primary rows | P-ok's always-against-never contrast on LC, 1,000 draws: a sanity row that no verdict reads |
| seeds | the run at `seed=20271331`, the primary phase's resampling at `resampling_seed=20271332`; every key's seed is a hash on its own named stream |
| policy | `reporting` |

The laws, pipelines, rules, counts and seeds were fixed before the run in
`tests/studies/learner_assessment_longitudinal.py`, `tests/studies/_learner_assessment_longitudinal_laws.py`
and `tests/studies/_learner_assessment_longitudinal_rules.py`, and
`tests/unit/test_learner_assessment_longitudinal_design.py` pins the design numbers. The pilot's
record is committed in `tests/canonical/learner_assessment_longitudinal/pilot`.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law LC: three time points, a binary treatment, monotone censoring and a linear-Gaussian time-varying covariate and outcome, n = 1,000 | `always_vs_never` | the mean outcome under always treated minus never treated, exactly 2.18 - 0.20 = 1.98 under LC | `cleverly` cross-fitted `LTMLE` of pipeline P-ok (correct GLM nuisances), the primary phase of the longitudinal learner-assessment study: a sanity row on law LC | -0.0079 to 0.0227 | 0.9320 | 0.9503 | pass |
<!-- /generated -->

## Theory properties

| family | what it asks | how it fails |
| --- | --- | --- |
| `longitudinal_history_oracle` | on the true mechanisms, does the history test reject at the declared node in 33 to 69 of 1,000 data sets (G1) | a count outside the range. The Bonferroni family over the six nodes is printed |
| `longitudinal_history` | does the history test flag P-gdrop in at least 172 of 200 data sets, with its 95% Clopper-Pearson interval above P-gSL's (G2); does P-gSL stay at or under the pilot's cap of 20 (G3a) | P-gdrop below the floor or the intervals overlapping; P-gSL over its cap; or the own-input basis (K1) or the intercept-only basis (K2) passing G2's rule, which would mean the control sees the dropped covariate |
| `longitudinal_slope` | does P-overfit's flag rate pass the detection rule against P-ok-SL (G5); does P-ok-SL stay at or under the pilot's cap of 32 (G4a), and P-ok-SDR at or under 243 of 4,000 (G4s) | as G2; a pipeline over its cap; or the recalibrated fit (K3) passing G5's rule |
| `longitudinal_density` | does the coverage test flag P-ddrop under the detection rule against P-dok (G7) | as G2; or the basis on the reduced density's inputs (K4) passing the rule |
| `longitudinal_balance` | does the balance check flag P-rdrop under the detection rule against P-rok (G9) | as G2; or the reduced window (K5) passing the rule |
| `longitudinal_coverage_oracle` | on the true densities, does the coverage test reject at the declared node in 33 to 69 of 1,000 (G6) | a count outside the range |
| `longitudinal_balance_oracle` | on the true ratios, does the balance check flag at most 243 of 4,000 (G8) | a count over the cap; or the mutated identity (K6) staying at or under it |
| `longitudinal_ladder` | at the 0.7 rung, does P-ins's count of rejections with $\rho > 1$ have a 95% Clopper-Pearson interval above P-ok-SL's (G10); does a stored SE scaled by 0.8 move every $\rho$ by exactly 1.25 (G10') | intervals that overlap; any $\rho$ off the identity. P-ok's and P-ok-SDR's ladders are printed |
| `longitudinal_drift` | the drift readings on P-ok and P-slow; their movements are in `printed.csv` | reported with no verdict: drift ships as a reading with no flag |
| `longitudinal_direct` | each pipeline's bias, SE ratio and coverage by direct simulation | reported with no verdict |
| `longitudinal_witness` | each unit witness at its declared seed count | reported with no verdict |

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `longitudinal_balance` | `P-rdrop__K5` | positive | P-rdrop, P-rok with the ratio classifier fitted without L2: the balance check on the reduced window (K5) | fails the detection rule (a control that must fail) | flag rate 0.0100, 99% interval 0.000519 to 0.0455 | pass |
| `longitudinal_balance` | `P-rdrop__balance` | positive | P-rdrop, P-rok with the ratio classifier fitted without L2: whether the per-node balance check flags (G9, against P-rok) | at least 172 of 200 data sets flagged, with its 95% Clopper-Pearson interval above the valid pipeline's | flag rate 1, 99% interval 0.9739 to 1 | pass |
| `longitudinal_balance` | `P-rok__balance` | diagnostic | P-rok, the classifier route on law LM with a correct ratio classifier: whether the per-node balance check flags | read by G9's detection rule; the verdict is G9's, not one on this pipeline's ratio | flag rate 0.0050, 99% interval 0.000025 to 0.0366 | reported |
| `longitudinal_balance_oracle` | `oracle__K6` | positive | the balance check with its right side read at the observed treatment (K6) | more than 243 of 4,000 data sets flagged (a control that must fail) | flag rate 1, 99% interval 0.9987 to 1 | pass |
| `longitudinal_balance_oracle` | `oracle__balance` | positive | the balance check on LM's true ratios at both nodes (G8) | at most 243 of 4,000 data sets flagged | flag rate 0.0483, 99% interval 0.0399 to 0.0577 | pass |
| `longitudinal_coverage_oracle` | `oracle__family` | diagnostic | the coverage test's family over both true node densities | reported with no verdict | flag rate 0.0470, 99% interval 0.0315 to 0.0670 | reported |
| `longitudinal_coverage_oracle` | `oracle__node` | positive | the coverage test on LM's true density at the declared node (G6) | at least 33 and at most 69 of 1,000 data sets rejected at the unadjusted 5% level | flag rate 0.0470, 99% interval 0.0315 to 0.0670 | pass |
| `longitudinal_density` | `P-ddrop__K4` | positive | P-ddrop, P-dok with the hazard density fitted without L2: the coverage test on the reduced density's own inputs (K4) | fails the detection rule (a control that must fail) | flag rate 0.3100, 99% interval 0.2287 to 0.4006 | pass |
| `longitudinal_density` | `P-ddrop__balance` | diagnostic | P-ddrop, P-dok with the hazard density fitted without L2: whether the balance check flags its density-route ratio | reported with no verdict | flag rate 1, 99% interval 0.9739 to 1 | reported |
| `longitudinal_density` | `P-ddrop__density` | positive | P-ddrop, P-dok with the hazard density fitted without L2: whether the per-node coverage test flags (G7, against P-dok) | at least 172 of 200 data sets flagged, with its 95% Clopper-Pearson interval above the valid pipeline's | flag rate 1, 99% interval 0.9739 to 1 | pass |
| `longitudinal_density` | `P-dok__balance` | diagnostic | P-dok, LTMLE under Shift(0.5) on law LM with a valid estimate and an inexact hazard density: whether the balance check flags its density-route ratio | reported with no verdict | flag rate 0.6500, 99% interval 0.5578 to 0.7349 | reported |
| `longitudinal_density` | `P-dok__density` | diagnostic | P-dok, LTMLE under Shift(0.5) on law LM with a valid estimate and an inexact hazard density: whether the per-node coverage test flags | read by G7's detection rule; the verdict is G7's, not one on this pipeline's density | flag rate 0.3100, 99% interval 0.2287 to 0.4006 | reported |
| `longitudinal_direct` | `P-ddrop__n1000` | diagnostic | P-ddrop, P-dok with the hazard density fitted without L2: the direct simulation at n = 1,000, 2,000 draws, against LC's mean under always treated (2.18), LM's psi (1.54) or the declared IPSI contrast | reported with no verdict | bias -0.0052 to 0.0068, coverage 0.9555, SE ratio 1.0159 | reported |
| `longitudinal_direct` | `P-dok__n1000` | diagnostic | P-dok, LTMLE under Shift(0.5) on law LM with a valid estimate and an inexact hazard density: the direct simulation at n = 1,000, 2,000 draws, against LC's mean under always treated (2.18), LM's psi (1.54) or the declared IPSI contrast | reported with no verdict | bias -0.0072 to 0.0047, coverage 0.9605, SE ratio 1.0444 | reported |
| `longitudinal_direct` | `P-gSL__n1000` | diagnostic | P-gSL, LTMLE with Super Learner treatment and censoring mechanisms: the direct simulation at n = 1,000, 2,000 draws, against LC's mean under always treated (2.18), LM's psi (1.54) or the declared IPSI contrast | reported with no verdict | bias -0.0096 to 0.0073, coverage 0.9490, SE ratio 1.0264 | reported |
| `longitudinal_direct` | `P-gdrop-IPSI__n1000` | diagnostic | P-gdrop-IPSI, IPSI with a treatment mechanism without the current covariate: the direct simulation at n = 1,000, 2,000 draws, against LC's mean under always treated (2.18), LM's psi (1.54) or the declared IPSI contrast | reported with no verdict | bias 0.0120 to 0.0147, coverage 0.9025, SE ratio 0.9727 | reported |
| `longitudinal_direct` | `P-gdrop__n1000` | diagnostic | P-gdrop, LTMLE with a treatment mechanism without the current covariate: the direct simulation at n = 1,000, 2,000 draws, against LC's mean under always treated (2.18), LM's psi (1.54) or the declared IPSI contrast | reported with no verdict | bias -0.0085 to 0.0065, coverage 0.9420, SE ratio 0.9603 | reported |
| `longitudinal_direct` | `P-ins__n1000` | diagnostic | P-ins, LTMLE with in-sample random-forest regressions: the direct simulation at n = 1,000, 2,000 draws, against LC's mean under always treated (2.18), LM's psi (1.54) or the declared IPSI contrast | reported with no verdict | bias 0.0610 to 0.0759, coverage 0.6970, SE ratio 0.6192 | reported |
| `longitudinal_direct` | `P-ok-IPSI__n1000` | diagnostic | P-ok-IPSI, IPSI with the propensity correct and the regressions misspecified: the direct simulation at n = 1,000, 2,000 draws, against LC's mean under always treated (2.18), LM's psi (1.54) or the declared IPSI contrast | reported with no verdict | bias 0.0013 to 0.0039, coverage 0.9490, SE ratio 0.9888 | reported |
| `longitudinal_direct` | `P-ok-SDR-SL__n1000` | diagnostic | P-ok-SDR-SL, SDR with a Super Learner outcome and pseudo-outcome regression: the direct simulation at n = 1,000, 2,000 draws, against LC's mean under always treated (2.18), LM's psi (1.54) or the declared IPSI contrast | reported with no verdict | bias -0.0106 to 0.0074, coverage 0.9315, SE ratio 0.9827 | reported |
| `longitudinal_direct` | `P-ok-SDR__n1000` | diagnostic | P-ok-SDR, SDR with correct GLM nuisances: the direct simulation at n = 1,000, 2,000 draws, against LC's mean under always treated (2.18), LM's psi (1.54) or the declared IPSI contrast | reported with no verdict | bias -0.0091 to 0.0068, coverage 0.9460, SE ratio 0.9695 | reported |
| `longitudinal_direct` | `P-ok-SL__n1000` | diagnostic | P-ok-SL, LTMLE with an adaptive outcome regression whose reported SE falls short on most fits: the direct simulation at n = 1,000, 2,000 draws, against LC's mean under always treated (2.18), LM's psi (1.54) or the declared IPSI contrast | reported with no verdict | bias -0.0069 to 0.0107, coverage 0.9295, SE ratio 0.9730 | reported |
| `longitudinal_direct` | `P-ok__n1000` | diagnostic | P-ok, LTMLE with correct GLM nuisances: the direct simulation at n = 1,000, 2,000 draws, against LC's mean under always treated (2.18), LM's psi (1.54) or the declared IPSI contrast | reported with no verdict | bias -0.0102 to 0.0055, coverage 0.9320, SE ratio 0.9726 | reported |
| `longitudinal_direct` | `P-overfit-last__n1000` | diagnostic | P-overfit-last, LTMLE with a 1-nearest-neighbour outcome regression at the last node: the direct simulation at n = 1,000, 2,000 draws, against LC's mean under always treated (2.18), LM's psi (1.54) or the declared IPSI contrast | reported with no verdict | bias 0.0025 to 0.0228, coverage 0.9225, SE ratio 0.9292 | reported |
| `longitudinal_direct` | `P-overfit__n1000` | diagnostic | P-overfit, LTMLE with 1-nearest-neighbour outcome and pseudo-outcome regressions: the direct simulation at n = 1,000, 2,000 draws, against LC's mean under always treated (2.18), LM's psi (1.54) or the declared IPSI contrast | reported with no verdict | bias -0.0075 to 0.0157, coverage 0.9320, SE ratio 0.9425 | reported |
| `longitudinal_direct` | `P-rdrop__n1000` | diagnostic | P-rdrop, P-rok with the ratio classifier fitted without L2: the direct simulation at n = 1,000, 2,000 draws, against LC's mean under always treated (2.18), LM's psi (1.54) or the declared IPSI contrast | reported with no verdict | bias -0.0064 to 0.0052, coverage 0.9400, SE ratio 0.9824 | reported |
| `longitudinal_direct` | `P-rok__n1000` | diagnostic | P-rok, the classifier route on law LM with a correct ratio classifier: the direct simulation at n = 1,000, 2,000 draws, against LC's mean under always treated (2.18), LM's psi (1.54) or the declared IPSI contrast | reported with no verdict | bias -0.0100 to 0.0012, coverage 0.9550, SE ratio 1.0204 | reported |
| `longitudinal_direct` | `P-slow__n1000` | diagnostic | P-slow, LTMLE with nearest-neighbour regressions, consistent but slow: the direct simulation at n = 1,000, 2,000 draws, against LC's mean under always treated (2.18), LM's psi (1.54) or the declared IPSI contrast | reported with no verdict | bias -0.0011 to 0.0179, coverage 0.9160, SE ratio 0.9532 | reported |
| `longitudinal_direct` | `P-slow__n4000` | diagnostic | P-slow, LTMLE with nearest-neighbour regressions, consistent but slow: the direct simulation at n = 4,000, 2,000 draws, against LC's mean under always treated (2.18), LM's psi (1.54) or the declared IPSI contrast | reported with no verdict | bias 0.0068 to 0.0152, coverage 0.9320, SE ratio 1.0085 | reported |
| `longitudinal_drift` | `P-ok__delta_half` | diagnostic | P-ok, LTMLE with correct GLM nuisances: the training-size drift; drift has no flag, so the row records none and its readings are in printed.csv | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `longitudinal_drift` | `P-slow__delta_half` | diagnostic | P-slow, LTMLE with nearest-neighbour regressions, consistent but slow: the training-size drift; drift has no flag, so the row records none and its readings are in printed.csv | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `longitudinal_history` | `P-gSL__history` | positive | P-gSL, LTMLE with Super Learner treatment and censoring mechanisms: whether the history test flags any node mechanism (G3a) | at most 20 of 200 data sets flagged (the pilot's cap) | flag rate 0, 99% interval 0 to 0.0261 | pass |
| `longitudinal_history` | `P-gSL__slope` | diagnostic | P-gSL, LTMLE with Super Learner treatment and censoring mechanisms: whether a sequential-regression slope of the same fits flags | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `longitudinal_history` | `P-gdrop__K1` | positive | P-gdrop, LTMLE with a treatment mechanism without the current covariate: the history test on the own-input basis (K1) | fails the detection rule (a control that must fail) | flag rate 0, 99% interval 0 to 0.0261 | pass |
| `longitudinal_history` | `P-gdrop__K2` | positive | P-gdrop, LTMLE with a treatment mechanism without the current covariate: the history test on the intercept-only basis (K2) | fails the detection rule (a control that must fail) | flag rate 0, 99% interval 0 to 0.0261 | pass |
| `longitudinal_history` | `P-gdrop__history` | positive | P-gdrop, LTMLE with a treatment mechanism without the current covariate: whether the history test flags any node mechanism (G2, against P-gSL) | at least 172 of 200 data sets flagged, with its 95% Clopper-Pearson interval above the valid pipeline's | flag rate 1, 99% interval 0.9739 to 1 | pass |
| `longitudinal_history` | `P-gdrop__slope` | diagnostic | P-gdrop, LTMLE with a treatment mechanism without the current covariate: whether a sequential-regression slope of the same fits flags | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `longitudinal_history` | `P-ok__history` | diagnostic | P-ok, LTMLE with correct GLM nuisances: whether the history test flags any node mechanism | reported with no verdict | flag rate 0.0050, 99% interval 0.000025 to 0.0366 | reported |
| `longitudinal_history` | `P-ok__slope` | diagnostic | P-ok, LTMLE with correct GLM nuisances: whether a sequential-regression slope of the same fits flags | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `longitudinal_history_oracle` | `oracle__family` | diagnostic | the history test's Bonferroni family over the six true node mechanisms | reported with no verdict | flag rate 0.0460, 99% interval 0.0306 to 0.0658 | reported |
| `longitudinal_history_oracle` | `oracle__node` | positive | the history test on the true mechanism at the declared node (G1) | at least 33 and at most 69 of 1,000 data sets rejected at the unadjusted 5% level | flag rate 0.0560, 99% interval 0.0389 to 0.0774 | pass |
| `longitudinal_ladder` | `P-ins__downward` | diagnostic | P-ins, LTMLE with in-sample random-forest regressions: a downward rejection at the 0.7 rung (120 refits) | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `longitudinal_ladder` | `P-ins__scaled` | positive | P-ins, LTMLE with in-sample random-forest regressions: whether rho fails to move by exactly 1.25 when the SE is rescaled (G10') | none of 200 data sets, on P-ins and on P-ok-SL | flag rate 0, 99% interval 0 to 0.0261 | pass |
| `longitudinal_ladder` | `P-ins__upward` | positive | P-ins, LTMLE with in-sample random-forest regressions: an upward rejection at the 0.7 rung (120 refits), against P-ok-SL (G10) | its rate of upward rejections has a 95% Clopper-Pearson interval above P-ok-SL's | flag rate 1, 99% interval 0.9739 to 1 | pass |
| `longitudinal_ladder` | `P-ok-SDR__downward` | diagnostic | P-ok-SDR, SDR with correct GLM nuisances: a downward rejection at the 0.7 rung (120 refits) | reported with no verdict | flag rate 0.0100, 99% interval 0.000050 to 0.0720 | reported |
| `longitudinal_ladder` | `P-ok-SDR__scaled` | diagnostic | P-ok-SDR, SDR with correct GLM nuisances: whether rho fails to move by exactly 1.25 on a rescaled SE | reported with no verdict | flag rate 0, 99% interval 0 to 0.0516 | reported |
| `longitudinal_ladder` | `P-ok-SDR__upward` | diagnostic | P-ok-SDR, SDR with correct GLM nuisances: an upward rejection at the 0.7 rung (120 refits) | reported with no verdict | flag rate 0.4100, 99% interval 0.2853 to 0.5435 | reported |
| `longitudinal_ladder` | `P-ok-SL__downward` | diagnostic | P-ok-SL, LTMLE with an adaptive outcome regression whose reported SE falls short on most fits: a downward rejection at the 0.7 rung (120 refits) | reported with no verdict | flag rate 0.0100, 99% interval 0.000519 to 0.0455 | reported |
| `longitudinal_ladder` | `P-ok-SL__scaled` | diagnostic | P-ok-SL, LTMLE with an adaptive outcome regression whose reported SE falls short on most fits: whether rho fails to move by exactly 1.25 on a rescaled SE | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `longitudinal_ladder` | `P-ok-SL__upward` | diagnostic | P-ok-SL, LTMLE with an adaptive outcome regression whose reported SE falls short on most fits: an upward rejection at the 0.7 rung (120 refits) | reported with no verdict | flag rate 0.6700, 99% interval 0.5785 to 0.7532 | reported |
| `longitudinal_ladder` | `P-ok__downward` | diagnostic | P-ok, LTMLE with correct GLM nuisances: a downward rejection at the 0.7 rung (120 refits) | reported with no verdict | flag rate 0.0300, 99% interval 0.0078 to 0.0764 | reported |
| `longitudinal_ladder` | `P-ok__scaled` | diagnostic | P-ok, LTMLE with correct GLM nuisances: whether rho fails to move by exactly 1.25 on a rescaled SE | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `longitudinal_ladder` | `P-ok__upward` | diagnostic | P-ok, LTMLE with correct GLM nuisances: an upward rejection at the 0.7 rung (120 refits) | reported with no verdict | flag rate 0.3550, 99% interval 0.2697 to 0.4474 | reported |
| `longitudinal_slope` | `P-ok-SDR-SL__slope` | diagnostic | P-ok-SDR-SL, SDR with a Super Learner outcome and pseudo-outcome regression: whether any sequential-regression slope flags | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `longitudinal_slope` | `P-ok-SDR__slope` | positive | P-ok-SDR, SDR with correct GLM nuisances: whether any sequential-regression slope flags (G4s) | at most 243 of 4,000 data sets flagged | flag rate 0, 99% interval 0 to 0.0013 | pass |
| `longitudinal_slope` | `P-ok-SL__slope` | positive | P-ok-SL, LTMLE with an adaptive outcome regression whose reported SE falls short on most fits: whether any sequential-regression slope flags (G4a) | at most 32 of 200 data sets flagged (the pilot's cap) | flag rate 0.0050, 99% interval 0.000025 to 0.0366 | pass |
| `longitudinal_slope` | `P-overfit-last__slope` | diagnostic | P-overfit-last, LTMLE with a 1-nearest-neighbour outcome regression at the last node: whether any sequential-regression slope flags | reported with no verdict | flag rate 1, 99% interval 0.9739 to 1 | reported |
| `longitudinal_slope` | `P-overfit__K3` | positive | P-overfit, LTMLE with 1-nearest-neighbour outcome and pseudo-outcome regressions: the slopes after recalibration on an independent draw (K3) | fails the detection rule (a control that must fail) | flag rate 0.4650, 99% interval 0.3734 to 0.5583 | pass |
| `longitudinal_slope` | `P-overfit__slope` | positive | P-overfit, LTMLE with 1-nearest-neighbour outcome and pseudo-outcome regressions: whether any sequential-regression slope flags (G5, against P-ok-SL) | at least 172 of 200 data sets flagged, with its 95% Clopper-Pearson interval above the valid pipeline's | flag rate 1, 99% interval 0.9739 to 1 | pass |
| `longitudinal_witness` | `T4c__seed` | diagnostic | T4(c): the mean slope SE is at least twice the slopes' SD | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `longitudinal_witness` | `T5a_bernoulli__seed` | diagnostic | T5(a): the history test's 5% count on Bernoulli labels | reported with no verdict | flag rate 0.0430, 99% interval 0.0322 to 0.0561 | reported |
| `longitudinal_witness` | `T5a_indicator_only__seed` | diagnostic | T5(a): the history test's 5% count with an indicator-only history | reported with no verdict | flag rate 0.0390, 99% interval 0.0287 to 0.0515 | reported |
| `longitudinal_witness` | `T5a_three_levels__seed` | diagnostic | T5(a): the history test's 5% count on a three-level node | reported with no verdict | flag rate 0.0470, 99% interval 0.0357 to 0.0606 | reported |
| `longitudinal_witness` | `T5c_default__seed` | diagnostic | T5(c): the default basis flags a mechanism without a history column | reported with no verdict | flag rate 1, 99% interval 0.9155 to 1 | reported |
| `longitudinal_witness` | `T5c_intercept__seed` | diagnostic | T5(c): the intercept basis holds its level on that mechanism | reported with no verdict | flag rate 0, 99% interval 0 to 0.0845 | reported |
| `longitudinal_witness` | `T5c_own_input__seed` | diagnostic | T5(c): the own-input basis holds its level on that mechanism | reported with no verdict | flag rate 0, 99% interval 0 to 0.0845 | reported |
| `longitudinal_witness` | `T5e__seed` | diagnostic | T5(e): the fitted and the oracle S/S* ratios | reported with no verdict | flag rate 0, 99% interval 0 to 0.0516 | reported |
| `longitudinal_witness` | `T5g__seed` | diagnostic | T5(g): the full history flags a Markov restriction that fails; the window does not | reported with no verdict | flag rate 0, 99% interval 0 to 0.0845 | reported |
| `longitudinal_witness` | `T5i_continuous__seed` | diagnostic | T5(i): flags agree on every seed, continuous node | reported with no verdict | flag rate 1, 99% interval 0.9739 to 1 | reported |
| `longitudinal_witness` | `T5i_indicator__seed` | diagnostic | T5(i): flags agree on every seed, indicator node | reported with no verdict | flag rate 0.9600, 99% interval 0.9095 to 0.9870 | reported |
<!-- /generated -->

## Result

Every gated rule passed, and every control failed as required.

The tests hold their level on the truth. The history test rejected the true mechanism at the
declared node on 56 of 1,000 data sets (G1), the coverage test the true density on 47 (G6), and
the balance check flagged the true ratios on 193 of 4,000 (G8). Read at the observed treatment,
the balance identity's right side flagged every one of 4,000 data sets (K6).

Each check sees the defect it is built for, and the weaker readings do not. The history test
flagged P-gdrop's treatment mechanism on all 200 data sets and P-gSL's on none (G2, G3a); the
own-input and intercept-only bases flagged P-gdrop on none (K1, K2). The mechanism's calibration
slope, the reading the history test adds to, flagged P-gdrop on 50 of 200 (`printed.csv`).

The regression slopes
flagged P-overfit on all 200 data sets, against 1 for P-ok-SL (G5, G4a), and P-ok-SDR on none of
4,000 (G4s). The coverage test flagged P-ddrop on all 200 against 62 for P-dok (G7), and the
balance check P-rdrop on all 200 against 1 for P-rok (G9). The controls stayed under the
detection rule's floor of 172: the recalibrated P-overfit fit flagged 93 (K3), the reduced
density's own basis 62 (K4) and the reduced balance window 2 (K5). The slope cells are tested in
the calibration family with the per-node and cumulative inverse-weight members, so a targeted
rerun refitted the 5,400 history and slope data sets and replayed every other row
(`tests/canonical/learner_assessment_longitudinal/family_regen/record.json`).

The ladder separates the in-sample pipeline. At the 0.7 rung P-ins rejected with $\rho > 1$ on
all 200 data sets, against 134 for P-ok-SL, whose SE is known to fall short (G10), and the
scaled-SE identity held on every data set (G10'). The valid pipelines rejected upward too: P-ok on
71 of 200 and P-ok-SDR on 41 of 100. The direct simulations confirm each pipeline's status: P-ins
covers 0.6970 with an SE ratio of 0.6192, P-ok-SL 0.9295, P-ok 0.9320, P-ok-SDR 0.9460 and P-gSL
0.9490. P-gdrop-IPSI, whose propensity error enters an `IPSI` estimate directly, covers 0.9025.

The primary row held its margins: P-ok's always-against-never contrast covered 0.9320 with an SE
ratio of 0.9503 on 1,000 draws.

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
| `property_cells_total` | 18 | repeated-sampling property cells |
| `property_cells_passed` | 18 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0396 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9320 | lowest measured primary-study coverage |
| `summary[cleverly-learner-assessment-longitudinal/LC/always_vs_never]:coverage` | 0.9320 | P-ok's primary coverage on LC |
| `summary[cleverly-learner-assessment-longitudinal/LC/always_vs_never]:se_ratio` | 0.9503 | P-ok's primary SE ratio on LC |
| `properties[longitudinal_history_oracle/oracle__node]:rejection_rate` | 0.0560 | history test on the true mechanism at the declared node (G1) |
| `properties[longitudinal_history/P-gdrop__history]:rejection_rate` | 1 | history test on P-gdrop (G2) |
| `properties[longitudinal_history/P-gSL__history]:rejection_rate` | 0 | history test on P-gSL (G3a) |
| `properties[longitudinal_history/P-ok__history]:rejection_rate` | 0.0050 | history test on P-ok |
| `properties[longitudinal_slope/P-ok-SL__slope]:rejection_rate` | 0.0050 | slopes on P-ok-SL (G4a) |
| `properties[longitudinal_slope/P-overfit__slope]:rejection_rate` | 1 | slopes on P-overfit (G5) |
| `properties[longitudinal_slope/P-overfit__K3]:rejection_rate` | 0.4650 | slopes on P-overfit after recalibration (K3) |
| `properties[longitudinal_slope/P-overfit-last__slope]:rejection_rate` | 1 | slopes on P-overfit-last |
| `properties[longitudinal_density/P-dok__density]:rejection_rate` | 0.3100 | coverage test on P-dok |
| `properties[longitudinal_density/P-ddrop__density]:rejection_rate` | 1 | coverage test on P-ddrop (G7) |
| `properties[longitudinal_density/P-dok__balance]:rejection_rate` | 0.6500 | balance check on P-dok's density-route ratio |
| `properties[longitudinal_balance/P-rdrop__balance]:rejection_rate` | 1 | balance check on P-rdrop (G9) |
| `properties[longitudinal_balance/P-rok__balance]:rejection_rate` | 0.0050 | balance check on P-rok |
| `properties[longitudinal_coverage_oracle/oracle__node]:rejection_rate` | 0.0470 | coverage test on the true density at the declared node (G6) |
| `properties[longitudinal_balance_oracle/oracle__balance]:rejection_rate` | 0.0483 | balance check on the true ratios (G8) |
| `properties[longitudinal_ladder/P-ins__upward]:rejection_rate` | 1 | P-ins's upward rejections at the 0.7 rung (G10) |
| `properties[longitudinal_ladder/P-ok-SL__upward]:rejection_rate` | 0.6700 | P-ok-SL's upward rejections at the 0.7 rung |
| `properties[longitudinal_ladder/P-ok__upward]:rejection_rate` | 0.3550 | P-ok's upward rejections at the 0.7 rung |
| `properties[longitudinal_ladder/P-ok-SDR__upward]:rejection_rate` | 0.4100 | P-ok-SDR's upward rejections at the 0.7 rung |
| `properties[longitudinal_direct/P-ins__n1000]:coverage` | 0.6970 | P-ins's direct-simulation coverage |
| `properties[longitudinal_direct/P-ok-SL__n1000]:coverage` | 0.9295 | P-ok-SL's direct-simulation coverage |
| `properties[longitudinal_direct/P-gdrop-IPSI__n1000]:coverage` | 0.9025 | P-gdrop-IPSI's direct-simulation coverage |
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
| Two laws at one sample size | LC has three time points and LM two, both at $n = 1000$. The readings depend on the learners, the law and $n$. The study shows what they do on pipelines of known status, not that they detect every failing learner |
| A flag reads one model, and no flag is not a finding | P-dok's inexact hazard density was flagged on 62 of 200 data sets, and the balance check flagged its density-route ratio on 130, while its estimate covered 0.9605. A flag says the model's miscalibration exceeds what the sample can hide, not that the estimate moves |
| A recalibrated overfit regression can still flag | After recalibration on an independent draw, P-overfit's slopes still flagged on 93 of 200 data sets. A slope flag at one node can come from overfitting at a later node, so read the later slopes first |
| The ladder rejects upward on valid pipelines over time | At the 0.7 rung P-ok rejected with $\rho > 1$ on 71 of 200 data sets, P-ok-SDR on 41 of 100 and P-ok-SL on 134 of 200. An upward rejection on a fit over time is not evidence that its SE falls short; the separation from P-ins is the rule, not a threshold on one fit |
| Drift has no flag | The study reports the readings and leaves the judgement to the user |
| No reading states a pass | A data set with no flag is not evidence that the learner is adequate |

## Reproduction

The [fixture README](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_longitudinal/README.md)
gives the regeneration command. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_longitudinal/manifest.json)
records the seeds, margins, laws, source hashes, and result hashes. The
[replications](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_longitudinal/replicates.parquet)
and [property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_longitudinal/properties.csv)
carry every published row, and the
[printed readings](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_longitudinal/printed.csv)
the rule verdicts, the pilot's record and each pipeline's status.

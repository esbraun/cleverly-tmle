# Longitudinal inverse-weight calibration

**Recorded before** the row-block [`GLM`](../nuisance-learners.md) and the closed form of the hazard
walk's score scale (X137), which move numbers by rounding. Ten replicates on both versions are
bit-identical, so the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

This study validates two readings of a longitudinal `LTMLE` or IPSI fit. The first is the
inverse-weight calibration members of `result.diagnostics.nuisance_models()` over time: each
node's treatment, censoring and competing factor on the rows its weight divides, a stochastic
policy's and an incremental tilt's members, and per regimen the cumulative member, in one
Bonferroni family with the fit's calibration slopes. The second is the per-stratum null bands of
`covariate_balance` over time. The
[inverse-weight calibration](../validation-methods.md#inverse-weight-calibration) and
[covariate balance](../validation-methods.md#covariate-balance-and-its-null-bands) sections define
the members, references and rules; the [point study](inverse-weight-calibration.md) covers point
fits.

The study asks four questions. Does each member and the family hold its level on the true factors,
with heavy weights, a stochastic policy, an eliminated competing cause, clusters and an
incremental tilt? How often does the shipped rule give a finding on a correct learned fit? Does
it detect a misspecified treatment, lagged or censoring learner, including one the per-node
members cannot see? Do the over-time bands hold their level? Each reading is a finding or nothing,
so the study measures false findings and detections, never a pass.

**No canonical implementation is compared.** No maintained implementation computes either reading
over time. The zero-row equivalence artifact records the absence of a comparator, and the rows
rest on Python property evidence: exact laws, oracle factors and two mutation controls.

## What was tested

| setting | declaration |
| --- | --- |
| fit | `LTMLE` of the always-treat against the never-treat regimen at $n = 2000$ (D-LB1-4000 and D-IPSI at $n = 4000$), three nodes, one draw. Oracle groups declare the law's true factors (`treatment_probabilities=`, `censoring_probabilities=`) in one fold (LB5c in five, for its learned competing factor); learned groups cross-fit main-terms logistic learners in five folds |
| LB0 | $W, L_1 \sim N(0, 1)$, $L_{t+1} = 0.5 L_t + 0.7 A_t + e$; $\operatorname{logit} P(A_t = 1) = -0.3 + 1.2 L_t + 0.6 A_{t-1}$; retention $\operatorname{logit} P(C_t = 1) = 2 - 0.5 L_t + 0.5 A_t$; $Y = 0.5 L_4 + A_3 + 0.3 W + e$ |
| LB1 | node 2's treatment adds $-2 L_2 A_1$, which a main-terms logistic omits |
| LB3, LB3s | LB0 with intercept $-1.5$ (heavy weights), and with slope $2.5$ (steep scores, readings only) |
| LB4 | node 2's treatment adds $-2 L_1$, and node 2's learner is blind to $L_1$, so it fits the projection on $L_2$ and $A_1$ |
| LB5 | retention reads $A_t$ at $-1.5$, and the censoring learner omits $A_t$ |
| LB5c | LB0 with a competing cause $D_t$ and an event $R_t$ after each retention, $D_t$ eliminated; the oracle members read the true competing factor, the learned fit's competing learner reads $L_t$ and $A_t$ |
| LB6 | LB0 under a stochastic policy at node 2 (arm 1 with probability 0.5) |
| LBC | LB0 in 200 clusters of 10 with a $N(0, 1)$ cluster intercept in every treatment logit; the oracle is the marginal factor, by 40-node Gauss-Hermite quadrature over the unit's own earlier treatments, and the fit declares the clusters |
| IPSI | an incremental fit tilting the treatment odds by 2 at every node, on LB0 (size, correct learners) and LB1 at $n = 4000$ (detection) |
| controls | on F-LB0's fits, M-swap divides `treatment[2] arm 1 (always)`'s observed moment by $1 - s$ while its reference stays shipped, and M-post groups the cumulative member by the post-label weight instead of the predictable one; each must give a finding |
| gates | one-sided 99% Clopper-Pearson bounds on each rate against its ceiling or floor. A member's size ceiling is 0.075 at 0.05; the shipped rule's any-finding rate on a correct learned fit is gated at 0.05; the T cells gate the cumulative member's rate at the learned family's level $\alpha' = 0.05/23$ against a ceiling of $1.5\alpha'$; a detection must clear 0.80 |
| Monte Carlo inference | the product over gated cells of each cell's pilot-posterior pass probability was 0.9626 at the declared counts; the cells whose size is exact in theory (oracle per-node members, B-LB0 and B-LB3) were read over the posterior conditioned on a rate at most 0.05 |

The study module, `tests/studies/inverse_weight_calibration_longitudinal.py`, and its laws,
`tests/studies/_inverse_weight_longitudinal_laws.py`, fixed the laws, the cells, their ceilings
and floors, the seeds and the red-cell routes before the declared run. Pilot P0-B chose the
misspecification sizes and showed that the cumulative member's family must be per node, not
pooled. `tests/unit/test_inverse_weight_calibration_longitudinal_design.py` checks the declaration,
the oracles against their laws and every committed truth, and recomputes every gate from the
committed rows.

## Accuracy against known truth

The primary phase is a sanity row: 1,000 oracle fits of LB0, read for the regimen contrast against
its exact value.

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law LB0: three nodes, L_1 ~ N(0, 1), L_{t+1} = 0.5 L_t + 0.7 A_t + e, A_t ~ Bernoulli(expit(-0.3 + 1.2 L_t + 0.6 A_{t-1})), retention expit(2 - 0.5 L_t + 0.5 A_t), Y = 0.5 L_4 + A_3 + 0.3 W + e, n = 2,000 | `ate_regimen[always vs never]` | the always-treat against never-treat contrast, exactly 1.6125 | `cleverly` `LTMLE` with LB0's true treatment and retention factors declared, one fold, the primary phase of the longitudinal inverse-weight calibration study: a sanity row on the law | -0.0112 to 0.0192 | 0.9440 | 0.8827 | pass |
<!-- /generated -->

## Theory properties

Cells named S read the true factors; T the cumulative members' tail; F a correct learned fit;
D a misspecified one; M the controls; B the over-time bands. Each S group publishes one row per
member and one for the family (`__any`). The two controls publish the role `positive` because each
is gated on a rate like any other cell: their row passes when the mutated reading gives a finding
above its floor. Cells named R, C and U, and the cells with no rule, are readings with no verdict.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `balance` | `B-F-LB0` | positive | LB0, a cross-fitted main-terms logistic, `covariate_balance`, 1,000 fits: any balance finding over time | rejection upper bound at or below 0.075 | 17 of 1,000, rate 0.0170, 99% upper bound 0.0291 | pass |
| `balance` | `B-LB0` | positive | LB0, the true factors declared, `covariate_balance`, 2,000 fits: any balance finding over time | rejection upper bound at or below 0.075 | 71 of 2,000, rate 0.0355, 99% upper bound 0.0463 | pass |
| `balance` | `B-LB1` | positive | LB1, LB0 whose node-2 treatment adds -2 L_2 A_1, a cross-fitted main-terms logistic, `covariate_balance`, 1,000 fits: any confounding row's finding | rejection lower bound at or above 0.80 | 1,000 of 1,000, rate 1, 99% lower bound 0.9954 | pass |
| `balance` | `B-LB3` | positive | LB3, LB0 with intercept -1.5 (heavy weights), the true factors declared, `covariate_balance`, 2,000 fits: any balance finding over time | rejection upper bound at or below 0.075 | 102 of 2,000, rate 0.0510, 99% upper bound 0.0636 | pass |
| `balance` | `B-LBC__normal` | diagnostic | LBC, LB0 in 200 clusters of 10 with a N(0, 1) cluster intercept in every treatment logit, the marginal factors declared with clusters, `covariate_balance`, 400 fits: any finding of the clustered normal bands the shipped form withholds | reported with no verdict | 122 of 400, rate 0.3050, two-sided 99% interval 0.2471 to 0.3676 | reported |
| `inverse_weight` | `C-LB1__slope` | diagnostic | LB1, LB0 whose node-2 treatment adds -2 L_2 A_1, a cross-fitted main-terms logistic (misspecified), 1,000 fits: node 2's calibration slope inside its family interval | reported with no verdict | 996 of 1,000, rate 0.9960, two-sided 99% interval 0.9875 to 0.9993 | reported |
| `inverse_weight` | `C-LB4__slope` | diagnostic | LB4, LB0 whose node-2 treatment adds -2 L_1, node 2's learner blind to L_1, 1,000 fits: node 2's calibration slope inside its family interval | reported with no verdict | 1,000 of 1,000, rate 1, two-sided 99% interval 0.9947 to 1 | reported |
| `inverse_weight` | `D-IPSI__any` | positive | LB1, LB0 whose node-2 treatment adds -2 L_2 A_1, a cross-fitted IPSI fit at n = 4,000 (misspecified), 2,400 fits: any finding of the IPSI fit's family | rejection lower bound at or above 0.80 | 2,111 of 2,400, rate 0.8796, 99% lower bound 0.8633 | pass |
| `inverse_weight` | `D-IPSI__tilt` | diagnostic | LB1, LB0 whose node-2 treatment adds -2 L_2 A_1, a cross-fitted IPSI fit at n = 4,000 (misspecified), 2,400 fits: any tilt member's finding | reported with no verdict | 958 of 2,400, rate 0.3992, two-sided 99% interval 0.3734 to 0.4253 | reported |
| `inverse_weight` | `D-LB1-4000__cumulative` | positive | LB1, LB0 whose node-2 treatment adds -2 L_2 A_1, a cross-fitted main-terms logistic at n = 4,000, 1,000 fits: any cumulative finding | rejection lower bound at or above 0.80 | 969 of 1,000, rate 0.9690, 99% lower bound 0.9538 | pass |
| `inverse_weight` | `D-LB1-4000__per_node` | diagnostic | LB1, LB0 whose node-2 treatment adds -2 L_2 A_1, a cross-fitted main-terms logistic at n = 4,000, 1,000 fits: any per-node treatment finding | reported with no verdict | 1,000 of 1,000, rate 1, two-sided 99% interval 0.9947 to 1 | reported |
| `inverse_weight` | `D-LB1__cumulative` | diagnostic | LB1, LB0 whose node-2 treatment adds -2 L_2 A_1, a cross-fitted main-terms logistic (misspecified), 1,000 fits: any cumulative finding | reported with no verdict | 519 of 1,000, rate 0.5190, two-sided 99% interval 0.4778 to 0.5600 | reported |
| `inverse_weight` | `D-LB1__per_node` | positive | LB1, LB0 whose node-2 treatment adds -2 L_2 A_1, a cross-fitted main-terms logistic (misspecified), 1,000 fits: any per-node treatment finding | rejection lower bound at or above 0.80 | 1,000 of 1,000, rate 1, 99% lower bound 0.9954 | pass |
| `inverse_weight` | `D-LB4__cumulative` | positive | LB4, LB0 whose node-2 treatment adds -2 L_1, node 2's learner blind to L_1, 1,000 fits: any cumulative finding | rejection lower bound at or above 0.80 | 885 of 1,000, rate 0.8850, 99% lower bound 0.8595 | pass |
| `inverse_weight` | `D-LB4__per_node` | diagnostic | LB4, LB0 whose node-2 treatment adds -2 L_1, node 2's learner blind to L_1, 1,000 fits: any per-node treatment finding | reported with no verdict | 5 of 1,000, rate 0.0050, two-sided 99% interval 0.0011 to 0.0141 | reported |
| `inverse_weight` | `D-LB5__censoring` | diagnostic | LB5, LB0 whose retention reads A_t at -1.5, a censoring learner without A_t, 1,000 fits: any censoring finding | reported with no verdict | 71 of 1,000, rate 0.0710, two-sided 99% interval 0.0517 to 0.0945 | reported |
| `inverse_weight` | `D-LB5__cumulative` | positive | LB5, LB0 whose retention reads A_t at -1.5, a censoring learner without A_t, 1,000 fits: any cumulative finding | rejection lower bound at or above 0.80 | 947 of 1,000, rate 0.9470, 99% lower bound 0.9282 | pass |
| `inverse_weight` | `F-IPSI__any` | positive | LB0, a cross-fitted IPSI fit with logistic learners (correct), 1,000 fits: any finding under the shipped rule | rejection upper bound at or below 0.05 | 4 of 1,000, rate 0.0040, 99% upper bound 0.0116 | pass |
| `inverse_weight` | `F-LB0__any` | positive | LB0, a five-fold cross-fitted main-terms logistic (correct), 1,000 fits: any finding under the shipped rule | rejection upper bound at or below 0.05 | 11 of 1,000, rate 0.0110, 99% upper bound 0.0214 | pass |
| `inverse_weight` | `F-LB0__per_node` | diagnostic | LB0, a five-fold cross-fitted main-terms logistic (correct), 1,000 fits: any per-node treatment finding | reported with no verdict | 7 of 1,000, rate 0.0070, two-sided 99% interval 0.0020 to 0.0170 | reported |
| `inverse_weight` | `F-LB5c__any` | positive | LB5c, LB0 with an event and an eliminated competing cause after each retention, a correct cross-fitted fit, the competing learner in L_t and A_t, 1,000 fits: any finding under the shipped rule | rejection upper bound at or below 0.05 | 7 of 1,000, rate 0.0070, 99% upper bound 0.0159 | pass |
| `inverse_weight` | `F-LB5c__competing` | diagnostic | LB5c, LB0 with an event and an eliminated competing cause after each retention, a correct cross-fitted fit, the competing learner in L_t and A_t, 1,000 fits: any competing finding under the shipped rule | reported with no verdict | 1 of 1,000, rate 0.0010, two-sided 99% interval 0.000005 to 0.0074 | reported |
| `inverse_weight` | `F-LB5c__competing_1_retention` | diagnostic | LB5c, LB0 with an event and an eliminated competing cause after each retention, a correct cross-fitted fit, the competing learner in L_t and A_t, 1,000 fits: `competing[1] retention` rejects at 0.05 | reported with no verdict | 22 of 1,000, rate 0.0220, two-sided 99% interval 0.0118 to 0.0369 | reported |
| `inverse_weight` | `F-LB5c__competing_2_retention` | diagnostic | LB5c, LB0 with an event and an eliminated competing cause after each retention, a correct cross-fitted fit, the competing learner in L_t and A_t, 1,000 fits: `competing[2] retention` rejects at 0.05 | reported with no verdict | 18 of 1,000, rate 0.0180, two-sided 99% interval 0.0090 to 0.0319 | reported |
| `inverse_weight` | `F-LB5c__competing_3_retention` | diagnostic | LB5c, LB0 with an event and an eliminated competing cause after each retention, a correct cross-fitted fit, the competing learner in L_t and A_t, 1,000 fits: `competing[3] retention` rejects at 0.05 | reported with no verdict | 15 of 1,000, rate 0.0150, two-sided 99% interval 0.0069 to 0.0280 | reported |
| `inverse_weight` | `M-post` | positive | LB0, a five-fold cross-fitted main-terms logistic (correct), 1,000 fits: control: the cumulative member groups by the post-label weight; any cumulative finding | rejection lower bound at or above 0.80 | 1,000 of 1,000, rate 1, 99% lower bound 0.9954 | pass |
| `inverse_weight` | `M-swap` | positive | LB0, a five-fold cross-fitted main-terms logistic (correct), 1,000 fits: control: `treatment[2] arm 1 (always)`'s observed moment divides by 1 - s while the reference stays shipped; that member's finding | rejection lower bound at or above 0.80 | 1,000 of 1,000, rate 1, 99% lower bound 0.9954 | pass |
| `inverse_weight` | `M-swap__unmutated` | diagnostic | LB0, a five-fold cross-fitted main-terms logistic (correct), 1,000 fits: the same member unmutated, at the same level | reported with no verdict | 0 of 1,000, rate 0, two-sided 99% interval 0 to 0.0053 | reported |
| `inverse_weight` | `R-LB3s__any` | diagnostic | LB3s, LB0 with slope 2.5 (steep scores), the true factors declared, 1,000 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | reported with no verdict | 49 of 1,000, rate 0.0490, two-sided 99% interval 0.0331 to 0.0693 | reported |
| `inverse_weight` | `R-LB3s__censoring_1_retention` | diagnostic | LB3s, LB0 with slope 2.5 (steep scores), the true factors declared, 1,000 fits: `censoring[1] retention` rejects at 0.05 | reported with no verdict | 53 of 1,000, rate 0.0530, two-sided 99% interval 0.0364 to 0.0740 | reported |
| `inverse_weight` | `R-LB3s__censoring_2_retention` | diagnostic | LB3s, LB0 with slope 2.5 (steep scores), the true factors declared, 1,000 fits: `censoring[2] retention` rejects at 0.05 | reported with no verdict | 52 of 1,000, rate 0.0520, two-sided 99% interval 0.0356 to 0.0728 | reported |
| `inverse_weight` | `R-LB3s__censoring_3_retention` | diagnostic | LB3s, LB0 with slope 2.5 (steep scores), the true factors declared, 1,000 fits: `censoring[3] retention` rejects at 0.05 | reported with no verdict | 47 of 1,000, rate 0.0470, two-sided 99% interval 0.0315 to 0.0670 | reported |
| `inverse_weight` | `R-LB3s__cumulative_always` | diagnostic | LB3s, LB0 with slope 2.5 (steep scores), the true factors declared, 1,000 fits: `cumulative (always)` rejects at 0.05 | reported with no verdict | 36 of 1,000, rate 0.0360, two-sided 99% interval 0.0226 to 0.0540 | reported |
| `inverse_weight` | `R-LB3s__cumulative_never` | diagnostic | LB3s, LB0 with slope 2.5 (steep scores), the true factors declared, 1,000 fits: `cumulative (never)` rejects at 0.05 | reported with no verdict | 40 of 1,000, rate 0.0400, two-sided 99% interval 0.0258 to 0.0588 | reported |
| `inverse_weight` | `R-LB3s__treatment_1_arm_0_never` | diagnostic | LB3s, LB0 with slope 2.5 (steep scores), the true factors declared, 1,000 fits: `treatment[1] arm 0 (never)` rejects at 0.05 | reported with no verdict | 43 of 1,000, rate 0.0430, two-sided 99% interval 0.0282 to 0.0623 | reported |
| `inverse_weight` | `R-LB3s__treatment_1_arm_1_always` | diagnostic | LB3s, LB0 with slope 2.5 (steep scores), the true factors declared, 1,000 fits: `treatment[1] arm 1 (always)` rejects at 0.05 | reported with no verdict | 60 of 1,000, rate 0.0600, two-sided 99% interval 0.0423 to 0.0820 | reported |
| `inverse_weight` | `R-LB3s__treatment_2_arm_0_never` | diagnostic | LB3s, LB0 with slope 2.5 (steep scores), the true factors declared, 1,000 fits: `treatment[2] arm 0 (never)` rejects at 0.05 | reported with no verdict | 51 of 1,000, rate 0.0510, two-sided 99% interval 0.0348 to 0.0717 | reported |
| `inverse_weight` | `R-LB3s__treatment_2_arm_1_always` | diagnostic | LB3s, LB0 with slope 2.5 (steep scores), the true factors declared, 1,000 fits: `treatment[2] arm 1 (always)` rejects at 0.05 | reported with no verdict | 56 of 1,000, rate 0.0560, two-sided 99% interval 0.0389 to 0.0774 | reported |
| `inverse_weight` | `R-LB3s__treatment_3_arm_0_never` | diagnostic | LB3s, LB0 with slope 2.5 (steep scores), the true factors declared, 1,000 fits: `treatment[3] arm 0 (never)` rejects at 0.05 | reported with no verdict | 41 of 1,000, rate 0.0410, two-sided 99% interval 0.0266 to 0.0600 | reported |
| `inverse_weight` | `R-LB3s__treatment_3_arm_1_always` | diagnostic | LB3s, LB0 with slope 2.5 (steep scores), the true factors declared, 1,000 fits: `treatment[3] arm 1 (always)` rejects at 0.05 | reported with no verdict | 49 of 1,000, rate 0.0490, two-sided 99% interval 0.0331 to 0.0693 | reported |
| `inverse_weight` | `R-LBC__nocross` | diagnostic | LBC, LB0 in 200 clusters of 10 with a N(0, 1) cluster intercept in every treatment logit, the marginal factors declared, fitted with clusters, 14,400 fits: `treatment[1] arm 1 (always)` with the within-cluster cross term dropped rejects at 0.05 | reported with no verdict | 1,461 of 14,400, rate 0.1015, two-sided 99% interval 0.0951 to 0.1081 | reported |
| `inverse_weight` | `S-IPSI__any` | positive | LB0, an IPSI fit (odds x1, x2) with the true factors declared, 7,200 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | rejection upper bound at or below 0.075 | 330 of 7,200, rate 0.0458, 99% upper bound 0.0519 | pass |
| `inverse_weight` | `S-IPSI__censoring_1_retention` | positive | LB0, an IPSI fit (odds x1, x2) with the true factors declared, 7,200 fits: `censoring[1] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 321 of 7,200, rate 0.0446, 99% upper bound 0.0506 | pass |
| `inverse_weight` | `S-IPSI__censoring_2_retention` | positive | LB0, an IPSI fit (odds x1, x2) with the true factors declared, 7,200 fits: `censoring[2] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 348 of 7,200, rate 0.0483, 99% upper bound 0.0545 | pass |
| `inverse_weight` | `S-IPSI__censoring_3_retention` | positive | LB0, an IPSI fit (odds x1, x2) with the true factors declared, 7,200 fits: `censoring[3] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 355 of 7,200, rate 0.0493, 99% upper bound 0.0556 | pass |
| `inverse_weight` | `S-IPSI__cumulative_natural_course` | positive | LB0, an IPSI fit (odds x1, x2) with the true factors declared, 7,200 fits: `cumulative (natural course)` rejects at 0.05 | rejection upper bound at or below 0.075 | 369 of 7,200, rate 0.0512, 99% upper bound 0.0576 | pass |
| `inverse_weight` | `S-IPSI__cumulative_odds_x2` | positive | LB0, an IPSI fit (odds x1, x2) with the true factors declared, 7,200 fits: `cumulative (odds x2)` rejects at 0.05 | rejection upper bound at or below 0.075 | 360 of 7,200, rate 0.0500, 99% upper bound 0.0563 | pass |
| `inverse_weight` | `S-IPSI__treatment_1_tilt_odds_x2` | positive | LB0, an IPSI fit (odds x1, x2) with the true factors declared, 7,200 fits: `treatment[1] tilt (odds x2)` rejects at 0.05 | rejection upper bound at or below 0.075 | 361 of 7,200, rate 0.0501, 99% upper bound 0.0564 | pass |
| `inverse_weight` | `S-IPSI__treatment_2_tilt_odds_x2` | positive | LB0, an IPSI fit (odds x1, x2) with the true factors declared, 7,200 fits: `treatment[2] tilt (odds x2)` rejects at 0.05 | rejection upper bound at or below 0.075 | 373 of 7,200, rate 0.0518, 99% upper bound 0.0582 | pass |
| `inverse_weight` | `S-IPSI__treatment_3_tilt_odds_x2` | positive | LB0, an IPSI fit (odds x1, x2) with the true factors declared, 7,200 fits: `treatment[3] tilt (odds x2)` rejects at 0.05 | rejection upper bound at or below 0.075 | 352 of 7,200, rate 0.0489, 99% upper bound 0.0551 | pass |
| `inverse_weight` | `S-LB0__any` | positive | LB0, the true factors declared, 3,600 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | rejection upper bound at or below 0.075 | 162 of 3,600, rate 0.0450, 99% upper bound 0.0537 | pass |
| `inverse_weight` | `S-LB0__censoring_1_retention` | positive | LB0, the true factors declared, 3,600 fits: `censoring[1] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 173 of 3,600, rate 0.0481, 99% upper bound 0.0570 | pass |
| `inverse_weight` | `S-LB0__censoring_2_retention` | positive | LB0, the true factors declared, 3,600 fits: `censoring[2] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 180 of 3,600, rate 0.0500, 99% upper bound 0.0591 | pass |
| `inverse_weight` | `S-LB0__censoring_3_retention` | positive | LB0, the true factors declared, 3,600 fits: `censoring[3] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 188 of 3,600, rate 0.0522, 99% upper bound 0.0615 | pass |
| `inverse_weight` | `S-LB0__cumulative_always` | positive | LB0, the true factors declared, 3,600 fits: `cumulative (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 155 of 3,600, rate 0.0431, 99% upper bound 0.0516 | pass |
| `inverse_weight` | `S-LB0__cumulative_never` | positive | LB0, the true factors declared, 3,600 fits: `cumulative (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 140 of 3,600, rate 0.0389, 99% upper bound 0.0470 | pass |
| `inverse_weight` | `S-LB0__treatment_1_arm_0_never` | positive | LB0, the true factors declared, 3,600 fits: `treatment[1] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 160 of 3,600, rate 0.0444, 99% upper bound 0.0531 | pass |
| `inverse_weight` | `S-LB0__treatment_1_arm_1_always` | positive | LB0, the true factors declared, 3,600 fits: `treatment[1] arm 1 (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 160 of 3,600, rate 0.0444, 99% upper bound 0.0531 | pass |
| `inverse_weight` | `S-LB0__treatment_2_arm_0_never` | positive | LB0, the true factors declared, 3,600 fits: `treatment[2] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 185 of 3,600, rate 0.0514, 99% upper bound 0.0606 | pass |
| `inverse_weight` | `S-LB0__treatment_2_arm_1_always` | positive | LB0, the true factors declared, 3,600 fits: `treatment[2] arm 1 (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 165 of 3,600, rate 0.0458, 99% upper bound 0.0546 | pass |
| `inverse_weight` | `S-LB0__treatment_3_arm_0_never` | positive | LB0, the true factors declared, 3,600 fits: `treatment[3] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 187 of 3,600, rate 0.0519, 99% upper bound 0.0612 | pass |
| `inverse_weight` | `S-LB0__treatment_3_arm_1_always` | positive | LB0, the true factors declared, 3,600 fits: `treatment[3] arm 1 (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 186 of 3,600, rate 0.0517, 99% upper bound 0.0609 | pass |
| `inverse_weight` | `S-LB3__any` | positive | LB3, LB0 with intercept -1.5 (heavy weights), the true factors declared, 3,600 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | rejection upper bound at or below 0.075 | 152 of 3,600, rate 0.0422, 99% upper bound 0.0507 | pass |
| `inverse_weight` | `S-LB3__censoring_1_retention` | positive | LB3, LB0 with intercept -1.5 (heavy weights), the true factors declared, 3,600 fits: `censoring[1] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 170 of 3,600, rate 0.0472, 99% upper bound 0.0561 | pass |
| `inverse_weight` | `S-LB3__censoring_2_retention` | positive | LB3, LB0 with intercept -1.5 (heavy weights), the true factors declared, 3,600 fits: `censoring[2] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 163 of 3,600, rate 0.0453, 99% upper bound 0.0540 | pass |
| `inverse_weight` | `S-LB3__censoring_3_retention` | positive | LB3, LB0 with intercept -1.5 (heavy weights), the true factors declared, 3,600 fits: `censoring[3] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 157 of 3,600, rate 0.0436, 99% upper bound 0.0522 | pass |
| `inverse_weight` | `S-LB3__cumulative_always` | positive | LB3, LB0 with intercept -1.5 (heavy weights), the true factors declared, 3,600 fits: `cumulative (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 145 of 3,600, rate 0.0403, 99% upper bound 0.0486 | pass |
| `inverse_weight` | `S-LB3__cumulative_never` | positive | LB3, LB0 with intercept -1.5 (heavy weights), the true factors declared, 3,600 fits: `cumulative (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 177 of 3,600, rate 0.0492, 99% upper bound 0.0582 | pass |
| `inverse_weight` | `S-LB3__treatment_1_arm_0_never` | positive | LB3, LB0 with intercept -1.5 (heavy weights), the true factors declared, 3,600 fits: `treatment[1] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 189 of 3,600, rate 0.0525, 99% upper bound 0.0618 | pass |
| `inverse_weight` | `S-LB3__treatment_1_arm_1_always` | positive | LB3, LB0 with intercept -1.5 (heavy weights), the true factors declared, 3,600 fits: `treatment[1] arm 1 (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 184 of 3,600, rate 0.0511, 99% upper bound 0.0603 | pass |
| `inverse_weight` | `S-LB3__treatment_2_arm_0_never` | positive | LB3, LB0 with intercept -1.5 (heavy weights), the true factors declared, 3,600 fits: `treatment[2] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 163 of 3,600, rate 0.0453, 99% upper bound 0.0540 | pass |
| `inverse_weight` | `S-LB3__treatment_2_arm_1_always` | positive | LB3, LB0 with intercept -1.5 (heavy weights), the true factors declared, 3,600 fits: `treatment[2] arm 1 (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 200 of 3,600, rate 0.0556, 99% upper bound 0.0651 | pass |
| `inverse_weight` | `S-LB3__treatment_3_arm_0_never` | positive | LB3, LB0 with intercept -1.5 (heavy weights), the true factors declared, 3,600 fits: `treatment[3] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 183 of 3,600, rate 0.0508, 99% upper bound 0.0600 | pass |
| `inverse_weight` | `S-LB3__treatment_3_arm_1_always` | positive | LB3, LB0 with intercept -1.5 (heavy weights), the true factors declared, 3,600 fits: `treatment[3] arm 1 (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 201 of 3,600, rate 0.0558, 99% upper bound 0.0654 | pass |
| `inverse_weight` | `S-LB5__any` | positive | LB5, LB0 whose retention reads A_t at -1.5, the true factors declared, 7,200 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | rejection upper bound at or below 0.075 | 305 of 7,200, rate 0.0424, 99% upper bound 0.0482 | pass |
| `inverse_weight` | `S-LB5__censoring_1_retention` | positive | LB5, LB0 whose retention reads A_t at -1.5, the true factors declared, 7,200 fits: `censoring[1] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 387 of 7,200, rate 0.0537, 99% upper bound 0.0603 | pass |
| `inverse_weight` | `S-LB5__censoring_2_retention` | positive | LB5, LB0 whose retention reads A_t at -1.5, the true factors declared, 7,200 fits: `censoring[2] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 360 of 7,200, rate 0.0500, 99% upper bound 0.0563 | pass |
| `inverse_weight` | `S-LB5__censoring_3_retention` | positive | LB5, LB0 whose retention reads A_t at -1.5, the true factors declared, 7,200 fits: `censoring[3] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 366 of 7,200, rate 0.0508, 99% upper bound 0.0572 | pass |
| `inverse_weight` | `S-LB5__cumulative_always` | positive | LB5, LB0 whose retention reads A_t at -1.5, the true factors declared, 7,200 fits: `cumulative (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 298 of 7,200, rate 0.0414, 99% upper bound 0.0472 | pass |
| `inverse_weight` | `S-LB5__cumulative_never` | positive | LB5, LB0 whose retention reads A_t at -1.5, the true factors declared, 7,200 fits: `cumulative (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 309 of 7,200, rate 0.0429, 99% upper bound 0.0488 | pass |
| `inverse_weight` | `S-LB5__treatment_1_arm_0_never` | positive | LB5, LB0 whose retention reads A_t at -1.5, the true factors declared, 7,200 fits: `treatment[1] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 317 of 7,200, rate 0.0440, 99% upper bound 0.0500 | pass |
| `inverse_weight` | `S-LB5__treatment_1_arm_1_always` | positive | LB5, LB0 whose retention reads A_t at -1.5, the true factors declared, 7,200 fits: `treatment[1] arm 1 (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 323 of 7,200, rate 0.0449, 99% upper bound 0.0509 | pass |
| `inverse_weight` | `S-LB5__treatment_2_arm_0_never` | positive | LB5, LB0 whose retention reads A_t at -1.5, the true factors declared, 7,200 fits: `treatment[2] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 353 of 7,200, rate 0.0490, 99% upper bound 0.0553 | pass |
| `inverse_weight` | `S-LB5__treatment_2_arm_1_always` | positive | LB5, LB0 whose retention reads A_t at -1.5, the true factors declared, 7,200 fits: `treatment[2] arm 1 (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 377 of 7,200, rate 0.0524, 99% upper bound 0.0588 | pass |
| `inverse_weight` | `S-LB5__treatment_3_arm_0_never` | positive | LB5, LB0 whose retention reads A_t at -1.5, the true factors declared, 7,200 fits: `treatment[3] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 361 of 7,200, rate 0.0501, 99% upper bound 0.0564 | pass |
| `inverse_weight` | `S-LB5__treatment_3_arm_1_always` | positive | LB5, LB0 whose retention reads A_t at -1.5, the true factors declared, 7,200 fits: `treatment[3] arm 1 (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 333 of 7,200, rate 0.0462, 99% upper bound 0.0523 | pass |
| `inverse_weight` | `S-LB5c__any` | positive | LB5c, LB0 with an event and an eliminated competing cause after each retention, treatment and retention declared and the members read the true competing factor, 3,600 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | rejection upper bound at or below 0.075 | 91 of 3,600, rate 0.0253, 99% upper bound 0.0320 | pass |
| `inverse_weight` | `S-LB5c__censoring_1_retention` | positive | LB5c, LB0 with an event and an eliminated competing cause after each retention, treatment and retention declared and the members read the true competing factor, 3,600 fits: `censoring[1] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 163 of 3,600, rate 0.0453, 99% upper bound 0.0540 | pass |
| `inverse_weight` | `S-LB5c__censoring_2_retention` | positive | LB5c, LB0 with an event and an eliminated competing cause after each retention, treatment and retention declared and the members read the true competing factor, 3,600 fits: `censoring[2] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 174 of 3,600, rate 0.0483, 99% upper bound 0.0573 | pass |
| `inverse_weight` | `S-LB5c__censoring_3_retention` | positive | LB5c, LB0 with an event and an eliminated competing cause after each retention, treatment and retention declared and the members read the true competing factor, 3,600 fits: `censoring[3] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 171 of 3,600, rate 0.0475, 99% upper bound 0.0564 | pass |
| `inverse_weight` | `S-LB5c__competing_1_retention` | positive | LB5c, LB0 with an event and an eliminated competing cause after each retention, treatment and retention declared and the members read the true competing factor, 3,600 fits: `competing[1] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 163 of 3,600, rate 0.0453, 99% upper bound 0.0540 | pass |
| `inverse_weight` | `S-LB5c__competing_2_retention` | positive | LB5c, LB0 with an event and an eliminated competing cause after each retention, treatment and retention declared and the members read the true competing factor, 3,600 fits: `competing[2] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 154 of 3,600, rate 0.0428, 99% upper bound 0.0513 | pass |
| `inverse_weight` | `S-LB5c__competing_3_retention` | positive | LB5c, LB0 with an event and an eliminated competing cause after each retention, treatment and retention declared and the members read the true competing factor, 3,600 fits: `competing[3] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 176 of 3,600, rate 0.0489, 99% upper bound 0.0579 | pass |
| `inverse_weight` | `S-LB5c__cumulative_always` | positive | LB5c, LB0 with an event and an eliminated competing cause after each retention, treatment and retention declared and the members read the true competing factor, 3,600 fits: `cumulative (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 155 of 3,600, rate 0.0431, 99% upper bound 0.0516 | pass |
| `inverse_weight` | `S-LB5c__cumulative_never` | positive | LB5c, LB0 with an event and an eliminated competing cause after each retention, treatment and retention declared and the members read the true competing factor, 3,600 fits: `cumulative (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 152 of 3,600, rate 0.0422, 99% upper bound 0.0507 | pass |
| `inverse_weight` | `S-LB5c__treatment_1_arm_0_never` | positive | LB5c, LB0 with an event and an eliminated competing cause after each retention, treatment and retention declared and the members read the true competing factor, 3,600 fits: `treatment[1] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 184 of 3,600, rate 0.0511, 99% upper bound 0.0603 | pass |
| `inverse_weight` | `S-LB5c__treatment_1_arm_1_always` | positive | LB5c, LB0 with an event and an eliminated competing cause after each retention, treatment and retention declared and the members read the true competing factor, 3,600 fits: `treatment[1] arm 1 (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 179 of 3,600, rate 0.0497, 99% upper bound 0.0588 | pass |
| `inverse_weight` | `S-LB5c__treatment_2_arm_0_never` | positive | LB5c, LB0 with an event and an eliminated competing cause after each retention, treatment and retention declared and the members read the true competing factor, 3,600 fits: `treatment[2] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 185 of 3,600, rate 0.0514, 99% upper bound 0.0606 | pass |
| `inverse_weight` | `S-LB5c__treatment_2_arm_1_always` | positive | LB5c, LB0 with an event and an eliminated competing cause after each retention, treatment and retention declared and the members read the true competing factor, 3,600 fits: `treatment[2] arm 1 (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 199 of 3,600, rate 0.0553, 99% upper bound 0.0648 | pass |
| `inverse_weight` | `S-LB5c__treatment_3_arm_0_never` | positive | LB5c, LB0 with an event and an eliminated competing cause after each retention, treatment and retention declared and the members read the true competing factor, 3,600 fits: `treatment[3] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 167 of 3,600, rate 0.0464, 99% upper bound 0.0552 | pass |
| `inverse_weight` | `S-LB5c__treatment_3_arm_1_always` | positive | LB5c, LB0 with an event and an eliminated competing cause after each retention, treatment and retention declared and the members read the true competing factor, 3,600 fits: `treatment[3] arm 1 (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 170 of 3,600, rate 0.0472, 99% upper bound 0.0561 | pass |
| `inverse_weight` | `S-LB6__any` | positive | LB6, LB0 with a stochastic policy at node 2, the true factors declared, 3,600 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | rejection upper bound at or below 0.075 | 139 of 3,600, rate 0.0386, 99% upper bound 0.0467 | pass |
| `inverse_weight` | `S-LB6__censoring_1_retention` | positive | LB6, LB0 with a stochastic policy at node 2, the true factors declared, 3,600 fits: `censoring[1] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 173 of 3,600, rate 0.0481, 99% upper bound 0.0570 | pass |
| `inverse_weight` | `S-LB6__censoring_2_retention` | positive | LB6, LB0 with a stochastic policy at node 2, the true factors declared, 3,600 fits: `censoring[2] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 186 of 3,600, rate 0.0517, 99% upper bound 0.0609 | pass |
| `inverse_weight` | `S-LB6__censoring_3_retention` | positive | LB6, LB0 with a stochastic policy at node 2, the true factors declared, 3,600 fits: `censoring[3] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 190 of 3,600, rate 0.0528, 99% upper bound 0.0621 | pass |
| `inverse_weight` | `S-LB6__cumulative_always` | positive | LB6, LB0 with a stochastic policy at node 2, the true factors declared, 3,600 fits: `cumulative (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 161 of 3,600, rate 0.0447, 99% upper bound 0.0534 | pass |
| `inverse_weight` | `S-LB6__cumulative_half` | positive | LB6, LB0 with a stochastic policy at node 2, the true factors declared, 3,600 fits: `cumulative (half)` rejects at 0.05 | rejection upper bound at or below 0.075 | 175 of 3,600, rate 0.0486, 99% upper bound 0.0576 | pass |
| `inverse_weight` | `S-LB6__cumulative_never` | positive | LB6, LB0 with a stochastic policy at node 2, the true factors declared, 3,600 fits: `cumulative (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 150 of 3,600, rate 0.0417, 99% upper bound 0.0501 | pass |
| `inverse_weight` | `S-LB6__treatment_1_arm_0_never` | positive | LB6, LB0 with a stochastic policy at node 2, the true factors declared, 3,600 fits: `treatment[1] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 176 of 3,600, rate 0.0489, 99% upper bound 0.0579 | pass |
| `inverse_weight` | `S-LB6__treatment_1_arm_1_always_half` | positive | LB6, LB0 with a stochastic policy at node 2, the true factors declared, 3,600 fits: `treatment[1] arm 1 (always, half)` rejects at 0.05 | rejection upper bound at or below 0.075 | 198 of 3,600, rate 0.0550, 99% upper bound 0.0645 | pass |
| `inverse_weight` | `S-LB6__treatment_2_arm_0_half` | positive | LB6, LB0 with a stochastic policy at node 2, the true factors declared, 3,600 fits: `treatment[2] arm 0 (half)` rejects at 0.05 | rejection upper bound at or below 0.075 | 168 of 3,600, rate 0.0467, 99% upper bound 0.0555 | pass |
| `inverse_weight` | `S-LB6__treatment_2_arm_0_never` | positive | LB6, LB0 with a stochastic policy at node 2, the true factors declared, 3,600 fits: `treatment[2] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 177 of 3,600, rate 0.0492, 99% upper bound 0.0582 | pass |
| `inverse_weight` | `S-LB6__treatment_2_arm_1_always` | positive | LB6, LB0 with a stochastic policy at node 2, the true factors declared, 3,600 fits: `treatment[2] arm 1 (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 170 of 3,600, rate 0.0472, 99% upper bound 0.0561 | pass |
| `inverse_weight` | `S-LB6__treatment_2_arm_1_half` | positive | LB6, LB0 with a stochastic policy at node 2, the true factors declared, 3,600 fits: `treatment[2] arm 1 (half)` rejects at 0.05 | rejection upper bound at or below 0.075 | 169 of 3,600, rate 0.0469, 99% upper bound 0.0558 | pass |
| `inverse_weight` | `S-LB6__treatment_3_arm_0_never` | positive | LB6, LB0 with a stochastic policy at node 2, the true factors declared, 3,600 fits: `treatment[3] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 157 of 3,600, rate 0.0436, 99% upper bound 0.0522 | pass |
| `inverse_weight` | `S-LB6__treatment_3_arm_1_always` | positive | LB6, LB0 with a stochastic policy at node 2, the true factors declared, 3,600 fits: `treatment[3] arm 1 (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 199 of 3,600, rate 0.0553, 99% upper bound 0.0648 | pass |
| `inverse_weight` | `S-LB6__treatment_3_arm_1_half` | positive | LB6, LB0 with a stochastic policy at node 2, the true factors declared, 3,600 fits: `treatment[3] arm 1 (half)` rejects at 0.05 | rejection upper bound at or below 0.075 | 185 of 3,600, rate 0.0514, 99% upper bound 0.0606 | pass |
| `inverse_weight` | `S-LBC__any` | positive | LBC, LB0 in 200 clusters of 10 with a N(0, 1) cluster intercept in every treatment logit, the marginal factors declared, fitted with clusters, 14,400 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | rejection upper bound at or below 0.075 | 652 of 14,400, rate 0.0453, 99% upper bound 0.0495 | pass |
| `inverse_weight` | `S-LBC__censoring_1_retention` | positive | LBC, LB0 in 200 clusters of 10 with a N(0, 1) cluster intercept in every treatment logit, the marginal factors declared, fitted with clusters, 14,400 fits: `censoring[1] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 663 of 14,400, rate 0.0460, 99% upper bound 0.0503 | pass |
| `inverse_weight` | `S-LBC__censoring_2_retention` | positive | LBC, LB0 in 200 clusters of 10 with a N(0, 1) cluster intercept in every treatment logit, the marginal factors declared, fitted with clusters, 14,400 fits: `censoring[2] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 726 of 14,400, rate 0.0504, 99% upper bound 0.0548 | pass |
| `inverse_weight` | `S-LBC__censoring_3_retention` | positive | LBC, LB0 in 200 clusters of 10 with a N(0, 1) cluster intercept in every treatment logit, the marginal factors declared, fitted with clusters, 14,400 fits: `censoring[3] retention` rejects at 0.05 | rejection upper bound at or below 0.075 | 690 of 14,400, rate 0.0479, 99% upper bound 0.0522 | pass |
| `inverse_weight` | `S-LBC__cumulative_always` | positive | LBC, LB0 in 200 clusters of 10 with a N(0, 1) cluster intercept in every treatment logit, the marginal factors declared, fitted with clusters, 14,400 fits: `cumulative (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 698 of 14,400, rate 0.0485, 99% upper bound 0.0528 | pass |
| `inverse_weight` | `S-LBC__cumulative_never` | positive | LBC, LB0 in 200 clusters of 10 with a N(0, 1) cluster intercept in every treatment logit, the marginal factors declared, fitted with clusters, 14,400 fits: `cumulative (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 668 of 14,400, rate 0.0464, 99% upper bound 0.0506 | pass |
| `inverse_weight` | `S-LBC__treatment_1_arm_0_never` | positive | LBC, LB0 in 200 clusters of 10 with a N(0, 1) cluster intercept in every treatment logit, the marginal factors declared, fitted with clusters, 14,400 fits: `treatment[1] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 659 of 14,400, rate 0.0458, 99% upper bound 0.0500 | pass |
| `inverse_weight` | `S-LBC__treatment_1_arm_1_always` | positive | LBC, LB0 in 200 clusters of 10 with a N(0, 1) cluster intercept in every treatment logit, the marginal factors declared, fitted with clusters, 14,400 fits: `treatment[1] arm 1 (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 668 of 14,400, rate 0.0464, 99% upper bound 0.0506 | pass |
| `inverse_weight` | `S-LBC__treatment_2_arm_0_never` | positive | LBC, LB0 in 200 clusters of 10 with a N(0, 1) cluster intercept in every treatment logit, the marginal factors declared, fitted with clusters, 14,400 fits: `treatment[2] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 674 of 14,400, rate 0.0468, 99% upper bound 0.0511 | pass |
| `inverse_weight` | `S-LBC__treatment_2_arm_1_always` | positive | LBC, LB0 in 200 clusters of 10 with a N(0, 1) cluster intercept in every treatment logit, the marginal factors declared, fitted with clusters, 14,400 fits: `treatment[2] arm 1 (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 704 of 14,400, rate 0.0489, 99% upper bound 0.0532 | pass |
| `inverse_weight` | `S-LBC__treatment_3_arm_0_never` | positive | LBC, LB0 in 200 clusters of 10 with a N(0, 1) cluster intercept in every treatment logit, the marginal factors declared, fitted with clusters, 14,400 fits: `treatment[3] arm 0 (never)` rejects at 0.05 | rejection upper bound at or below 0.075 | 671 of 14,400, rate 0.0466, 99% upper bound 0.0508 | pass |
| `inverse_weight` | `S-LBC__treatment_3_arm_1_always` | positive | LBC, LB0 in 200 clusters of 10 with a N(0, 1) cluster intercept in every treatment logit, the marginal factors declared, fitted with clusters, 14,400 fits: `treatment[3] arm 1 (always)` rejects at 0.05 | rejection upper bound at or below 0.075 | 686 of 14,400, rate 0.0476, 99% upper bound 0.0519 | pass |
| `inverse_weight` | `T-LB0__always` | positive | LB0, the true factors declared, 34,000 fits: `cumulative (always)` built as in the learned family of 23 rejects at 0.05/23 | rejection upper bound at or below 1.5 x 0.05/23 | 73 of 34,000, rate 0.0021, 99% upper bound 0.0028 | pass |
| `inverse_weight` | `T-LB0__never` | positive | LB0, the true factors declared, 34,000 fits: `cumulative (never)` built as in the learned family of 23 rejects at 0.05/23 | rejection upper bound at or below 1.5 x 0.05/23 | 45 of 34,000, rate 0.0013, 99% upper bound 0.0019 | pass |
| `inverse_weight` | `T-LB3__always` | positive | LB3, LB0 with intercept -1.5 (heavy weights), the true factors declared, 30,000 fits: `cumulative (always)` built as in the learned family of 23 rejects at 0.05/23 | rejection upper bound at or below 1.5 x 0.05/23 | 43 of 30,000, rate 0.0014, 99% upper bound 0.0020 | pass |
| `inverse_weight` | `T-LB3__never` | positive | LB3, LB0 with intercept -1.5 (heavy weights), the true factors declared, 30,000 fits: `cumulative (never)` built as in the learned family of 23 rejects at 0.05/23 | rejection upper bound at or below 1.5 x 0.05/23 | 52 of 30,000, rate 0.0017, 99% upper bound 0.0024 | pass |
| `inverse_weight` | `U-LB4` | diagnostic | LB4, LB0 whose node-2 treatment adds -2 L_1, node 2's learner blind to L_1, 1,000 fits: the cumulative member built with unit weights, statistic and reference; any finding | reported with no verdict | 706 of 1,000, rate 0.7060, two-sided 99% interval 0.6675 to 0.7425 | reported |
<!-- /generated -->

## Result

Every gated cell passed, and both controls failed as declared. The committed run is a rerun on
code that cuts each member's groups within its cross-fitting folds; the learned groups' rates and
LB5c's oracle rates moved, because LB5c's competing and cumulative members are read as fitted on
its five-fold fit, and none moved across a gate.

On the true factors every member's rejection rate at 0.05 lay between 0.039 and 0.056, and each
family's any-finding rate between 0.026 and 0.046: on LB0, heavy weights (LB3), a censoring law
that reads treatment (LB5), a stochastic policy (LB6), clusters (LBC, 0.0453), an eliminated
competing cause (LB5c, 0.0253, read at the fit's family of 29 with the slopes) and an incremental
tilt (0.0458). Dropping the within-cluster cross term raised the clustered rate to 0.101, a
reading. At the learned family's level $\alpha' = 0.05/23$, the cumulative members rejected at
0.99, 0.61, 0.66 and 0.80 times $\alpha'$ on LB0 and LB3 (always and never), each 99% upper bound
within $1.5\alpha'$.

On correct learned fits the shipped rule gave a finding on 0.011 of LB0 fits, 0.007 of LB5c fits
and 0.004 of IPSI fits. LB5c's three competing members, read alone at 0.05, rejected on 0.022,
0.018 and 0.015.

The rule detected LB1's omitted interaction through the per-node members on every
fit; at $n = 2000$ the cumulative member alone found it on 0.519, and at $n = 4000$ on 0.969. On
LB4, where the per-node members found the lagged term on only 0.005 of fits, the cumulative member
found it on 0.885. It found LB5's censoring learner on 0.947, where node-wise censoring members
found it on 0.071. On LB1 the IPSI family gave a finding on 0.880 of fits at $n = 4000$; the tilt
member alone found it on 0.399, so the detection is the family's. The calibration slopes flagged
LB1 on 0.996 and LB4 on every fit.

The over-time bands held their level on the true factors (0.0355, and 0.051 with heavy weights)
and on a correct learned fit (0.017), and found LB1 on every fit. On LBC the clustered normal
reference gave a finding on 0.305 of 400 fits, which is why a clustered call prints the null-form
error with no band or finding.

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
| `properties[inverse_weight/S-LB0__any]:rejection_rate` | 0.0450 | the family's finding rate on LB0's true factors |
| `properties[inverse_weight/S-LB3__any]:rejection_rate` | 0.0422 | the same with heavy weights |
| `properties[inverse_weight/S-LB5__any]:rejection_rate` | 0.0424 | the same on LB5 |
| `properties[inverse_weight/S-LB6__any]:rejection_rate` | 0.0386 | the same under a stochastic policy |
| `properties[inverse_weight/S-LBC__any]:rejection_rate` | 0.0453 | the same with clusters |
| `properties[inverse_weight/S-LB5c__any]:rejection_rate` | 0.0253 | the same with an eliminated competing cause, family of 29 |
| `properties[inverse_weight/S-IPSI__any]:rejection_rate` | 0.0458 | the same on an incremental fit |
| `properties[inverse_weight/R-LBC__nocross]:rejection_rate` | 0.1015 | the clustered rate without the cross term (reading) |
| `properties[inverse_weight/T-LB0__always]:rejection_rate` | 0.0021 | the cumulative member's rate at 0.05/23, always, LB0 |
| `properties[inverse_weight/T-LB0__never]:rejection_rate` | 0.0013 | the same, never |
| `properties[inverse_weight/T-LB3__always]:rejection_rate` | 0.0014 | the same, always, LB3 |
| `properties[inverse_weight/T-LB3__never]:rejection_rate` | 0.0017 | the same, never, LB3 |
| `properties[inverse_weight/F-LB0__any]:rejection_rate` | 0.0110 | the shipped rule's finding rate on a correct learned fit |
| `properties[inverse_weight/F-LB5c__any]:rejection_rate` | 0.0070 | the same on LB5c |
| `properties[inverse_weight/F-IPSI__any]:rejection_rate` | 0.0040 | the same on an incremental fit |
| `properties[inverse_weight/M-swap]:rejection_rate` | 1 | the arm-swap control |
| `properties[inverse_weight/M-post]:rejection_rate` | 1 | the post-node control |
| `properties[inverse_weight/D-LB1__per_node]:rejection_rate` | 1 | per-node detection on LB1 |
| `properties[inverse_weight/D-LB1__cumulative]:rejection_rate` | 0.5190 | cumulative detection on LB1 at n = 2,000 (reading) |
| `properties[inverse_weight/D-LB1-4000__cumulative]:rejection_rate` | 0.9690 | cumulative detection on LB1 at n = 4,000 |
| `properties[inverse_weight/D-LB4__cumulative]:rejection_rate` | 0.8850 | cumulative detection on LB4 |
| `properties[inverse_weight/D-LB4__per_node]:rejection_rate` | 0.0050 | per-node detection on LB4 (reading) |
| `properties[inverse_weight/D-LB5__cumulative]:rejection_rate` | 0.9470 | cumulative detection on LB5 |
| `properties[inverse_weight/D-LB5__censoring]:rejection_rate` | 0.0710 | censoring members' detection on LB5 (reading) |
| `properties[inverse_weight/D-IPSI__any]:rejection_rate` | 0.8796 | the IPSI family's detection on LB1 |
| `properties[inverse_weight/D-IPSI__tilt]:rejection_rate` | 0.3992 | the tilt members' detection on LB1 (reading) |
| `properties[inverse_weight/C-LB1__slope]:rejection_rate` | 0.9960 | the slopes' finding rate on LB1 (reading) |
| `properties[balance/B-LB0]:rejection_rate` | 0.0355 | band size on LB0's true factors |
| `properties[balance/B-LB3]:rejection_rate` | 0.0510 | band size with heavy weights |
| `properties[balance/B-F-LB0]:rejection_rate` | 0.0170 | band size on a correct learned fit |
| `properties[balance/B-LB1]:rejection_rate` | 1 | band detection on LB1 |
| `properties[balance/B-LBC__normal]:rejection_rate` | 0.3050 | the clustered normal reference's rate (reading) |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the primary interval, and the family level of each reading |
| `margin:nominal_coverage` | 0.9500 | nominal coverage the primary interval claims |
| `margin:bootstrap_replicates` | 10000 | resamples behind the primary bootstrap intervals |
| `margin:type_i_ceiling` | 0.1000 | type-I ceiling of the shared rules. No cell of this study reads it; the size cells declare 0.075, 0.05 and $1.5\alpha'$ |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear; the detection cells declare the same 0.80 as their own floor |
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
| There is no cross-implementation evidence | No maintained package computes either reading over time; the rows rest on oracle laws and two mutation controls |
| Three binary nodes, these laws and $n$ of 2,000 to 4,000 | The measured rates reach `LTMLE` and IPSI fits of this shape. SDR, the blip projection, `SurvivalCTMLE`, `SurvivalDRTMLE` and `RieszLTMLE` are covered by the unit witnesses, not by a measured rate |
| A learned factor's size is measured, not guaranteed | The redraw reference is exact for fixed factors. On out-of-fold learned factors the rule's finding rate is what F-LB0, F-LB5c and F-IPSI measured on these laws; the competing factor has no oracle in the engine, so its members' size was read on true factors and on a correct learned fit |
| Detection depends on where the error sits | The per-node members found LB1's interaction but missed LB4's lagged term on almost every fit, which only the cumulative member found; at $n = 2000$ the cumulative member alone found LB1's on about half. A tilt member alone is weaker than the IPSI family |
| Clustered and large calls of the bands | The clustered normal reference over-rejected (0.305 on LBC), so a clustered call, and one above the work cap, prints the null-form error with no band or finding |
| Balance on finitely many functions is a necessary condition only | A calibrated weight can still be the wrong function of the history, and a reading with no finding is not a pass |
| The moment sums over folds | Groups are cut within each fold, but the statistic sums the folds, so opposite miscalibrations in two folds can cancel |
| Other families | The [families study](inverse-weight-calibration-families.md) measures mediation, continuous-time, adaptive and EP fits |

## Reproduction

`tests/canonical/inverse_weight_calibration_longitudinal/regenerate.py` runs the declared study in
shards and merges them. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/inverse_weight_calibration_longitudinal/manifest.json)
records the seeds, margins, laws, source hashes and result hashes. The
[gate table](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/inverse_weight_calibration_longitudinal/gates.csv)
holds every cell's count, rate, bound and verdict, and the
[property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/inverse_weight_calibration_longitudinal/properties.csv)
carry every published row.

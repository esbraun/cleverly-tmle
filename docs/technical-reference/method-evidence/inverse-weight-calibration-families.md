# Inverse-weight calibration of the remaining families

This study validates the inverse-weight calibration members of `inverse_weight_calibration(result)`
on the families that Part C of
[X132](../../roadmap.md#x132-inverse-weight-calibration-and-tested-balance) adds, and the
confounding bands of a continuous-time survival fit's `covariate_balance`. The families are
mediation (static and incremental), continuous-time survival, continuous-time longitudinal,
adaptive TMLE and the EP learner's routed nuisance fit. The
[inverse-weight calibration](../validation-methods.md#inverse-weight-calibration) and
[covariate balance](../validation-methods.md#covariate-balance-and-its-null-bands) sections define
the members, references and rules; the [point study](inverse-weight-calibration.md) and the
[longitudinal study](inverse-weight-calibration-longitudinal.md) cover the other fits.

The study asks three questions. Does each member and each family hold its level at the true
mechanisms? How often does the shipped rule give a finding on a fit whose learners are correctly
specified on the law's own terms? Does it detect an overconfident or misspecified learner in each
mechanism it reads? Each reading is a finding or nothing, so the study measures false findings and
detections, never a pass.

**No canonical implementation is compared.** No maintained implementation computes these
readings. The zero-row equivalence artifact records the absence of a comparator, and the rows rest
on Python property evidence: exact laws, oracle mechanisms and two mutation controls.

## What was tested

| setting | declaration |
| --- | --- |
| mediation | `MediationTMLE` on law S of the [mediation study](mediation-effects.md) at $n = 2000$ (D-S-c at $n = 4000$): A's treatment members, the mediated-treatment member $h$ (weighted by $h(a^*)/g(a^*)$), the mediated-intermediate members $r$ and the compatibility member, which tests $\sum w\,(1\{A = a^*\} - h(a^*))/g(a^*)$ on groups of $g(a^*)$ with the ratio redraw; the incremental fit tilts the treatment odds by 0.5 and 2 |
| continuous-time survival | `ContinuousSurvivalTMLE` on survival law `ties` (two causes, constant hazards, censoring reading $X_3$ and $A$, every time rounded up to a cell of 0.02 so events and censorings tie) at $n = 2000$: the propensity members and each arm's cumulative member of the censoring steps on the exact skip redraw, and the confounding rows of `covariate_balance` |
| continuous-time longitudinal | the continuous-time longitudinal fit on law CT-day at $n = 1000$: each decision visit's treatment member per regime and each regime's cumulative member. The engine takes no declared mechanisms, so the family has no oracle group and its size cell is the correct fit's (F-CL) |
| adaptive TMLE | the `cv` and `pooled` forms on law a5 (outcomes missing at random) and the controls-only design on law a4, at $n = 2000$: the propensity and missingness members |
| EP | an EP curve on point law L0 at $n = 2000$: the members routed to its nuisance fit |
| fits | oracle groups (O) declare the law's true mechanisms; size groups (F) fit learners on the law's own terms, cross-fitted; detection groups (D) scale a fitted logit by 2 or a Cox predictor by 2 (survival) or 6 (longitudinal censoring), an overconfident fit, or omit a covariate (D-S-c: $h$ without $W_1$, which moves $g$; D-CL-a: the visit treatment model without $L$; B-D-CS: the propensity without $X_3$). The readings R fit the default or spline learners, or omit a covariate the members do not see (R-S-g) |
| controls | M-S divides `treatment[1]`'s observed moment by $1 - s$ on F-S's fits while its reference stays shipped. M-CS-tie rebuilds the censoring steps on the `coarse` law (cells of 0.29, doubled censoring, $n = 12000$) with event rows back in the risk set the tie rule leaves them out of. Each must give a finding |
| gates | one-sided 99% Clopper-Pearson bounds on each rate against its ceiling or floor. A member's or an oracle family's size ceiling is 0.075 at 0.05; the shipped rule's any-finding rate on a correct fit is gated at 0.05, except F-CL, the longitudinal family's only size cell, at 0.075 (about 16 near-independent members give a Bonferroni any-rate of 0.049 even when exact); a detection must clear 0.80 |
| Monte Carlo inference | the family-wise pass probability of the gated cells, averaged over the Jeffreys posterior of each probe count, was 0.959 at the declared counts (400 to 7,200 fits a group) |

The study module, `tests/studies/inverse_weight_calibration_families.py`, and its laws,
`tests/studies/_inverse_weight_families_laws.py`, fixed the laws, the cells, their ceilings and
floors, the seeds and the probe counts before the declared run. Pilot P0-C chose the survival
references and the tie rule (`tests/studies/inverse_weight_calibration_families_p0c.json`).
`tests/unit/test_inverse_weight_calibration_families_declared_design.py` checks the declaration and
recomputes every gate from the committed rows.

## Accuracy against known truth

The primary phase is a sanity row: 1,000 oracle mediation fits of law S, read for the
interventional direct effect against its quadrature truth.

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law S of the static mediation study: W1, W2 ~ U(-1, 1), W3 ~ Bern(0.5), a binary treatment, a binary mediator-outcome confounder Z, mediators M1 (binary) and M2 (normal) and a binary outcome, n = 2,000 | `ide` | the interventional direct effect, its truth by the law's quadrature | `cleverly` `MediationTMLE` with law S's true mechanisms declared (O-S's fit), the primary phase of the families' inverse-weight calibration study: a sanity row on the law | -0.0026 to 0.0026 | 0.9440 | 0.9538 | pass |
<!-- /generated -->

## Theory properties

Cells named S read the true mechanisms; F a fit whose learners are correct on the law's terms; D a
misspecified or overconfident one; M the controls; B the confounding bands. Each S group publishes
one row per member and one for the family (`__any`). The two controls publish the role `positive`
because each is gated on a rate like any other cell. Cells named R and T and the cells with no rule
are readings with no verdict.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `balance` | `B-CS` | positive | survival law `ties` (two causes, censoring reading X3 and A, cells of 0.02), `covariate_balance` at the truth, 2,400 fits: any confounding row's finding | rejection upper bound at or below 0.075 | 113 of 2,400, rate 0.0471, 99% upper bound 0.0581 | pass |
| `balance` | `B-D-CS` | positive | survival law `ties` (two causes, censoring reading X3 and A, cells of 0.02), `covariate_balance` with the propensity fitted without X3, 1,000 fits: any confounding row's finding | rejection lower bound at or above 0.80 | 1,000 of 1,000, rate 1, 99% lower bound 0.9954 | pass |
| `balance` | `B-F-CS` | positive | survival law `ties` (two causes, censoring reading X3 and A, cells of 0.02), `covariate_balance` on F-CS's fit, 1,000 fits: any confounding row's finding | rejection upper bound at or below 0.075 | 1 of 1,000, rate 0.0010, 99% upper bound 0.0066 | pass |
| `inverse_weight` | `D-AT-g` | positive | adaptive-TMLE law a5 (outcomes missing at random), the treatment learner overconfident, 1,000 fits: any propensity finding | rejection lower bound at or above 0.80 | 1,000 of 1,000, rate 1, 99% lower bound 0.9954 | pass |
| `inverse_weight` | `D-AT-m` | positive | adaptive-TMLE law a5 (outcomes missing at random), the missingness learner overconfident, 1,000 fits: a missingness finding | rejection lower bound at or above 0.80 | 1,000 of 1,000, rate 1, 99% lower bound 0.9954 | pass |
| `inverse_weight` | `D-CL-a` | positive | CT-day (continuous-time longitudinal, daily visits), n = 1,000, the treatment model on the visit terms without L, 1,000 fits: any visit treatment finding | rejection lower bound at or above 0.80 | 985 of 1,000, rate 0.9850, 99% lower bound 0.9734 | pass |
| `inverse_weight` | `D-CL-c` | positive | CT-day (continuous-time longitudinal, daily visits), n = 1,000, the censoring Cox predictor x6, 1,000 fits: any cumulative finding | rejection lower bound at or above 0.80 | 999 of 1,000, rate 0.9990, 99% lower bound 0.9934 | pass |
| `inverse_weight` | `D-CS` | positive | survival law `ties` (two causes, censoring reading X3 and A, cells of 0.02), F-CS with the censoring Cox predictor x2, 1,000 fits: any cumulative finding | rejection lower bound at or above 0.80 | 1,000 of 1,000, rate 1, 99% lower bound 0.9954 | pass |
| `inverse_weight` | `D-CS__any` | diagnostic | survival law `ties` (two causes, censoring reading X3 and A, cells of 0.02), F-CS with the censoring Cox predictor x2, 1,000 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | reported with no verdict | 1,000 of 1,000, rate 1, two-sided 99% interval 0.9947 to 1 | reported |
| `inverse_weight` | `D-S-c` | positive | S (static mediation), `h` without W1, which moves `g`, n = 4,000, 1,000 fits: a `compatibility` finding | rejection lower bound at or above 0.80 | 989 of 1,000, rate 0.9890, 99% lower bound 0.9786 | pass |
| `inverse_weight` | `D-S-c__treatment` | diagnostic | S (static mediation), `h` without W1, which moves `g`, n = 4,000, 1,000 fits: any `treatment` finding | reported with no verdict | 0 of 1,000, rate 0, two-sided 99% interval 0 to 0.0053 | reported |
| `inverse_weight` | `D-S-g` | positive | S (static mediation), `g` overconfident (logit x2), 1,000 fits: any `treatment` finding | rejection lower bound at or above 0.80 | 1,000 of 1,000, rate 1, 99% lower bound 0.9954 | pass |
| `inverse_weight` | `D-S-h` | positive | S (static mediation), `h` overconfident (logit x2), 1,000 fits: any `mediated_treatment` finding | rejection lower bound at or above 0.80 | 1,000 of 1,000, rate 1, 99% lower bound 0.9954 | pass |
| `inverse_weight` | `D-S-h__any` | diagnostic | S (static mediation), `h` overconfident (logit x2), 1,000 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | reported with no verdict | 1,000 of 1,000, rate 1, two-sided 99% interval 0.9947 to 1 | reported |
| `inverse_weight` | `D-S-r` | positive | S (static mediation), `r` overconfident (logit x2), 1,000 fits: any `mediated_intermediate` finding | rejection lower bound at or above 0.80 | 1,000 of 1,000, rate 1, 99% lower bound 0.9954 | pass |
| `inverse_weight` | `D-S-r__any` | diagnostic | S (static mediation), `r` overconfident (logit x2), 1,000 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | reported with no verdict | 1,000 of 1,000, rate 1, two-sided 99% interval 0.9947 to 1 | reported |
| `inverse_weight` | `F-AT-c__any` | positive | adaptive-TMLE law a4 (controls-only external data), controls only, GLMs on the law's terms, 2,400 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | rejection upper bound at or below 0.05 | 29 of 2,400, rate 0.0121, 99% upper bound 0.0184 | pass |
| `inverse_weight` | `F-AT-pooled__any` | positive | adaptive-TMLE law a5 (outcomes missing at random), the `pooled` form, 2,400 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | rejection upper bound at or below 0.05 | 51 of 2,400, rate 0.0213, 99% upper bound 0.0291 | pass |
| `inverse_weight` | `F-AT__any` | positive | adaptive-TMLE law a5 (outcomes missing at random), adaptive TMLE `cv` form, GLM missingness, spline treatment, 3,200 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | rejection upper bound at or below 0.05 | 66 of 3,200, rate 0.0206, 99% upper bound 0.0273 | pass |
| `inverse_weight` | `F-CL__any` | positive | CT-day (continuous-time longitudinal, daily visits), n = 1,000, treatment on the law's visit terms, main-terms Cox censoring, 2,000 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family); the family's only size cell, at the size ceiling | rejection upper bound at or below 0.075 | 70 of 2,000, rate 0.0350, 99% upper bound 0.0458 | pass |
| `inverse_weight` | `F-CL__cumulative` | diagnostic | CT-day (continuous-time longitudinal, daily visits), n = 1,000, treatment on the law's visit terms, main-terms Cox censoring, 2,000 fits: any cumulative finding | reported with no verdict | 9 of 2,000, rate 0.0045, two-sided 99% interval 0.0016 to 0.0100 | reported |
| `inverse_weight` | `F-CS__any` | positive | survival law `ties` (two causes, censoring reading X3 and A, cells of 0.02), cross-fitted Cox hazards, main-terms Cox censoring, GLM propensity, 1,000 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | rejection upper bound at or below 0.05 | 12 of 1,000, rate 0.0120, 99% upper bound 0.0227 | pass |
| `inverse_weight` | `F-EP__any` | positive | point law L0, an EP curve's routed nuisance fit, GLM learners, 1,200 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | rejection upper bound at or below 0.05 | 8 of 1,200, rate 0.0067, 99% upper bound 0.0144 | pass |
| `inverse_weight` | `F-SI__any` | positive | S (static mediation), incremental mediation with GLMs on the law's terms, 1,000 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | rejection upper bound at or below 0.05 | 19 of 1,000, rate 0.0190, 99% upper bound 0.0316 | pass |
| `inverse_weight` | `F-S__any` | positive | S (static mediation), GLMs on the law's terms, 1,000 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | rejection upper bound at or below 0.05 | 9 of 1,000, rate 0.0090, 99% upper bound 0.0187 | pass |
| `inverse_weight` | `M-CS-tie` | positive | survival law `coarse` (cells of 0.29, doubled censoring), n = 12,000, the true propensity and censoring retention, 1,000 fits: control: the censoring steps rebuilt with event rows back in the risk set the tie rule leaves them out of; any cumulative finding | rejection lower bound at or above 0.80 | 973 of 1,000, rate 0.9730, 99% lower bound 0.9586 | pass |
| `inverse_weight` | `M-S` | positive | S (static mediation), GLMs on the law's terms, 1,000 fits: control: `treatment[1]`'s observed moment divides by 1 - s while the reference stays shipped; that member's finding at the fit's level | rejection lower bound at or above 0.80 | 1,000 of 1,000, rate 1, 99% lower bound 0.9954 | pass |
| `inverse_weight` | `R-AT-c__any` | diagnostic | adaptive-TMLE law a4 (controls-only external data), the spline learners, 400 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | reported with no verdict | 34 of 400, rate 0.0850, two-sided 99% interval 0.0530 to 0.1273 | reported |
| `inverse_weight` | `R-AT__any` | diagnostic | adaptive-TMLE law a5 (outcomes missing at random), the spline learners, 400 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | reported with no verdict | 24 of 400, rate 0.0600, two-sided 99% interval 0.0336 to 0.0974 | reported |
| `inverse_weight` | `R-AT__missingness` | diagnostic | adaptive-TMLE law a5 (outcomes missing at random), the spline learners, 400 fits: a missingness finding | reported with no verdict | 23 of 400, rate 0.0575, two-sided 99% interval 0.0317 to 0.0943 | reported |
| `inverse_weight` | `R-CL__any` | diagnostic | CT-day (continuous-time longitudinal, daily visits), n = 1,000, the default learners, 400 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | reported with no verdict | 18 of 400, rate 0.0450, two-sided 99% interval 0.0226 to 0.0788 | reported |
| `inverse_weight` | `R-S-g` | diagnostic | S (static mediation), `g` without W1, 400 fits: any `treatment` finding of the omission | reported with no verdict | 0 of 400, rate 0, two-sided 99% interval 0 to 0.0132 | reported |
| `inverse_weight` | `S-CS__any` | positive | survival law `ties` (two causes, censoring reading X3 and A, cells of 0.02), the true propensity and censoring retention, 7,200 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | rejection upper bound at or below 0.075 | 256 of 7,200, rate 0.0356, 99% upper bound 0.0410 | pass |
| `inverse_weight` | `S-CS__cumulative_control` | positive | survival law `ties` (two causes, censoring reading X3 and A, cells of 0.02), the true propensity and censoring retention, 7,200 fits: `cumulative[control]` rejects at 0.05 | rejection upper bound at or below 0.075 | 335 of 7,200, rate 0.0465, 99% upper bound 0.0526 | pass |
| `inverse_weight` | `S-CS__cumulative_treated` | positive | survival law `ties` (two causes, censoring reading X3 and A, cells of 0.02), the true propensity and censoring retention, 7,200 fits: `cumulative[treated]` rejects at 0.05 | rejection upper bound at or below 0.075 | 333 of 7,200, rate 0.0462, 99% upper bound 0.0523 | pass |
| `inverse_weight` | `S-CS__propensity_control` | positive | survival law `ties` (two causes, censoring reading X3 and A, cells of 0.02), the true propensity and censoring retention, 7,200 fits: `propensity[control]` rejects at 0.05 | rejection upper bound at or below 0.075 | 343 of 7,200, rate 0.0476, 99% upper bound 0.0538 | pass |
| `inverse_weight` | `S-CS__propensity_treated` | positive | survival law `ties` (two causes, censoring reading X3 and A, cells of 0.02), the true propensity and censoring retention, 7,200 fits: `propensity[treated]` rejects at 0.05 | rejection upper bound at or below 0.075 | 315 of 7,200, rate 0.0437, 99% upper bound 0.0497 | pass |
| `inverse_weight` | `S-SI__any` | positive | S (static mediation), incremental mediation (odds x0.5, x2) at the truth, 2,800 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | rejection upper bound at or below 0.075 | 79 of 2,800, rate 0.0282, 99% upper bound 0.0364 | pass |
| `inverse_weight` | `S-SI__mediated_intermediate_0_0` | positive | S (static mediation), incremental mediation (odds x0.5, x2) at the truth, 2,800 fits: `mediated_intermediate[0, 0]` rejects at 0.05 | rejection upper bound at or below 0.075 | 140 of 2,800, rate 0.0500, 99% upper bound 0.0604 | pass |
| `inverse_weight` | `S-SI__mediated_intermediate_0_1` | positive | S (static mediation), incremental mediation (odds x0.5, x2) at the truth, 2,800 fits: `mediated_intermediate[0, 1]` rejects at 0.05 | rejection upper bound at or below 0.075 | 162 of 2,800, rate 0.0579, 99% upper bound 0.0689 | pass |
| `inverse_weight` | `S-SI__mediated_intermediate_1_0` | positive | S (static mediation), incremental mediation (odds x0.5, x2) at the truth, 2,800 fits: `mediated_intermediate[1, 0]` rejects at 0.05 | rejection upper bound at or below 0.075 | 144 of 2,800, rate 0.0514, 99% upper bound 0.0620 | pass |
| `inverse_weight` | `S-SI__mediated_intermediate_1_1` | positive | S (static mediation), incremental mediation (odds x0.5, x2) at the truth, 2,800 fits: `mediated_intermediate[1, 1]` rejects at 0.05 | rejection upper bound at or below 0.075 | 140 of 2,800, rate 0.0500, 99% upper bound 0.0604 | pass |
| `inverse_weight` | `S-SI__mediated_treatment_0_delta_0_5` | positive | S (static mediation), incremental mediation (odds x0.5, x2) at the truth, 2,800 fits: `mediated_treatment[0] (delta 0.5)` rejects at 0.05 | rejection upper bound at or below 0.075 | 131 of 2,800, rate 0.0468, 99% upper bound 0.0569 | pass |
| `inverse_weight` | `S-SI__mediated_treatment_0_delta_2` | positive | S (static mediation), incremental mediation (odds x0.5, x2) at the truth, 2,800 fits: `mediated_treatment[0] (delta 2)` rejects at 0.05 | rejection upper bound at or below 0.075 | 142 of 2,800, rate 0.0507, 99% upper bound 0.0612 | pass |
| `inverse_weight` | `S-SI__mediated_treatment_1_delta_0_5` | positive | S (static mediation), incremental mediation (odds x0.5, x2) at the truth, 2,800 fits: `mediated_treatment[1] (delta 0.5)` rejects at 0.05 | rejection upper bound at or below 0.075 | 133 of 2,800, rate 0.0475, 99% upper bound 0.0577 | pass |
| `inverse_weight` | `S-SI__mediated_treatment_1_delta_2` | positive | S (static mediation), incremental mediation (odds x0.5, x2) at the truth, 2,800 fits: `mediated_treatment[1] (delta 2)` rejects at 0.05 | rejection upper bound at or below 0.075 | 143 of 2,800, rate 0.0511, 99% upper bound 0.0616 | pass |
| `inverse_weight` | `S-SI__treatment_tilt_delta_0_5` | positive | S (static mediation), incremental mediation (odds x0.5, x2) at the truth, 2,800 fits: `treatment tilt (delta 0.5)` rejects at 0.05 | rejection upper bound at or below 0.075 | 133 of 2,800, rate 0.0475, 99% upper bound 0.0577 | pass |
| `inverse_weight` | `S-SI__treatment_tilt_delta_2` | positive | S (static mediation), incremental mediation (odds x0.5, x2) at the truth, 2,800 fits: `treatment tilt (delta 2)` rejects at 0.05 | rejection upper bound at or below 0.075 | 129 of 2,800, rate 0.0461, 99% upper bound 0.0561 | pass |
| `inverse_weight` | `S-S__any` | positive | S (static mediation), static mediation with every mechanism the law's truth, 2,800 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | rejection upper bound at or below 0.075 | 53 of 2,800, rate 0.0189, 99% upper bound 0.0258 | pass |
| `inverse_weight` | `S-S__compatibility_0` | positive | S (static mediation), static mediation with every mechanism the law's truth, 2,800 fits: `compatibility[0]` rejects at 0.05 | rejection upper bound at or below 0.075 | 159 of 2,800, rate 0.0568, 99% upper bound 0.0678 | pass |
| `inverse_weight` | `S-S__mediated_intermediate_0_0` | positive | S (static mediation), static mediation with every mechanism the law's truth, 2,800 fits: `mediated_intermediate[0, 0]` rejects at 0.05 | rejection upper bound at or below 0.075 | 142 of 2,800, rate 0.0507, 99% upper bound 0.0612 | pass |
| `inverse_weight` | `S-S__mediated_intermediate_0_1` | positive | S (static mediation), static mediation with every mechanism the law's truth, 2,800 fits: `mediated_intermediate[0, 1]` rejects at 0.05 | rejection upper bound at or below 0.075 | 121 of 2,800, rate 0.0432, 99% upper bound 0.0530 | pass |
| `inverse_weight` | `S-S__mediated_intermediate_1_0` | positive | S (static mediation), static mediation with every mechanism the law's truth, 2,800 fits: `mediated_intermediate[1, 0]` rejects at 0.05 | rejection upper bound at or below 0.075 | 146 of 2,800, rate 0.0521, 99% upper bound 0.0627 | pass |
| `inverse_weight` | `S-S__mediated_intermediate_1_1` | positive | S (static mediation), static mediation with every mechanism the law's truth, 2,800 fits: `mediated_intermediate[1, 1]` rejects at 0.05 | rejection upper bound at or below 0.075 | 145 of 2,800, rate 0.0518, 99% upper bound 0.0624 | pass |
| `inverse_weight` | `S-S__mediated_treatment_1` | positive | S (static mediation), static mediation with every mechanism the law's truth, 2,800 fits: `mediated_treatment[1]` rejects at 0.05 | rejection upper bound at or below 0.075 | 150 of 2,800, rate 0.0536, 99% upper bound 0.0643 | pass |
| `inverse_weight` | `S-S__treatment_0` | positive | S (static mediation), static mediation with every mechanism the law's truth, 2,800 fits: `treatment[0]` rejects at 0.05 | rejection upper bound at or below 0.075 | 153 of 2,800, rate 0.0546, 99% upper bound 0.0655 | pass |
| `inverse_weight` | `S-S__treatment_1` | positive | S (static mediation), static mediation with every mechanism the law's truth, 2,800 fits: `treatment[1]` rejects at 0.05 | rejection upper bound at or below 0.075 | 151 of 2,800, rate 0.0539, 99% upper bound 0.0647 | pass |
| `inverse_weight` | `T-CS__any` | diagnostic | survival law `coarse` (cells of 0.29, doubled censoring), n = 12,000, the true propensity and censoring retention, 1,000 fits: any member's finding under the shipped Bonferroni rule (the fit's whole family) | reported with no verdict | 47 of 1,000, rate 0.0470, two-sided 99% interval 0.0315 to 0.0670 | reported |
<!-- /generated -->

## Result

Every gated cell passed, and both controls failed as declared.

At the true mechanisms every member's rejection rate at 0.05 lay between 0.043 and 0.058, and each
family's any-finding rate between 0.019 and 0.036: static mediation (0.0189), incremental
mediation (0.0282) and continuous-time survival (0.0356). The compatibility member rejected on
0.0568 of static fits.

On fits whose learners are correct on the law's terms the shipped rule gave a finding on 0.009 of
static mediation fits, 0.019 of incremental ones, 0.012 of survival fits, 0.035 of continuous-time
longitudinal fits, 0.021, 0.021 and 0.012 of the adaptive `cv`, `pooled` and controls-only fits,
and 0.007 of EP fits. The default continuous-time longitudinal learners gave a finding on 0.045 of
400 fits, and the adaptive spline learners on 0.060 and 0.085, readings.

The rule detected an overconfident $h$, $r$ and $g$ on every mediation fit, and an $h$ without
$W_1$ through the compatibility member on 0.989 of fits at $n = 4000$, where the treatment members
found nothing. A $g$ without $W_1$ stays calibrated on its own score, and the treatment members
found it on none of 400 fits (R-S-g), which is why the detection groups plant overconfident fits.
An overconfident censoring model was found on every survival fit and on 0.999 of longitudinal fits;
the longitudinal visit treatment model without $L$ on 0.985; the adaptive treatment and missingness
learners on every fit. The confounding bands held their level at the truth (0.047) and on a
correct fit (0.001), and found a propensity without $X_3$ on every fit.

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
| `properties[inverse_weight/S-S__any]:rejection_rate` | 0.0189 | the static mediation family's finding rate at the truth |
| `properties[inverse_weight/S-S__compatibility_0]:rejection_rate` | 0.0568 | the compatibility member's rate at the truth |
| `properties[inverse_weight/S-SI__any]:rejection_rate` | 0.0282 | the incremental family's finding rate at the truth |
| `properties[inverse_weight/S-CS__any]:rejection_rate` | 0.0356 | the survival family's finding rate at the truth |
| `properties[inverse_weight/F-S__any]:rejection_rate` | 0.0090 | the shipped rule's finding rate on a correct static mediation fit |
| `properties[inverse_weight/F-SI__any]:rejection_rate` | 0.0190 | the same on an incremental fit |
| `properties[inverse_weight/F-CS__any]:rejection_rate` | 0.0120 | the same on a survival fit |
| `properties[inverse_weight/F-CL__any]:rejection_rate` | 0.0350 | the same on a continuous-time longitudinal fit |
| `properties[inverse_weight/F-AT__any]:rejection_rate` | 0.0206 | the same on an adaptive `cv` fit |
| `properties[inverse_weight/F-AT-pooled__any]:rejection_rate` | 0.0213 | the same on an adaptive `pooled` fit |
| `properties[inverse_weight/F-AT-c__any]:rejection_rate` | 0.0121 | the same on a controls-only fit |
| `properties[inverse_weight/F-EP__any]:rejection_rate` | 0.0067 | the same on an EP fit |
| `properties[inverse_weight/M-S]:rejection_rate` | 1 | the arm-swap control |
| `properties[inverse_weight/M-CS-tie]:rejection_rate` | 0.9730 | the tie-rule control |
| `properties[inverse_weight/D-S-c]:rejection_rate` | 0.9890 | compatibility detection of an `h` without W1 |
| `properties[inverse_weight/R-S-g]:rejection_rate` | 0 | treatment members on a `g` without W1 (reading) |
| `properties[inverse_weight/D-CL-a]:rejection_rate` | 0.9850 | visit treatment detection |
| `properties[inverse_weight/D-CL-c]:rejection_rate` | 0.9990 | longitudinal censoring detection |
| `properties[inverse_weight/R-CL__any]:rejection_rate` | 0.0450 | the default longitudinal learners' finding rate (reading) |
| `properties[inverse_weight/R-AT-c__any]:rejection_rate` | 0.0850 | the controls-only spline learners' finding rate (reading) |
| `properties[balance/B-CS]:rejection_rate` | 0.0471 | band size at the truth |
| `properties[balance/B-F-CS]:rejection_rate` | 0.0010 | band size on a correct fit |
| `properties[balance/B-D-CS]:rejection_rate` | 1 | band detection of a propensity without X3 |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the primary interval, and the family level of each reading |
| `margin:nominal_coverage` | 0.9500 | nominal coverage the primary interval claims |
| `margin:bootstrap_replicates` | 10000 | resamples behind the primary bootstrap intervals |
| `margin:type_i_ceiling` | 0.1000 | type-I ceiling of the shared rules. No cell of this study reads it; the size cells declare 0.075 and 0.05 |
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
| There is no cross-implementation evidence | No maintained package computes these readings; the rows rest on oracle laws and two mutation controls |
| These laws and sizes | The measured rates reach these fits of these laws at $n$ of 1,000 to 4,000; other designs (2.6 of the plan) and the survival variants with heavy weights or a binding floor are covered by the unit witnesses, not by a measured rate |
| A learned score's size is measured, not guaranteed | The redraw reference is exact for fixed mechanisms. On out-of-fold learned scores the rule's finding rate is what the F cells measured on fits whose learners are correct on the law's own terms. The continuous-time longitudinal family has no oracle, so its level rests on F-CL alone |
| Flexible learners | The default and spline learners' rates (R-CL, R-AT, R-AT-c, up to 0.085) are readings: noisy out-of-fold weights can be flagged on a law the learner could represent |
| An omitted covariate can go unseen | A learner that omits a covariate stays calibrated on its own score (R-S-g: no finding on 400 fits), so a reading with no finding is not a pass; the detection cells measure overconfident fits and omissions that move another mechanism's score |
| The moment sums over folds | Groups are cut within each cross-fitting fold, but the statistic sums the folds, so opposite miscalibrations in two folds can cancel |
| Joint and censoring balance rows | They are descriptive after P0-C and carry no band |

## Reproduction

`tests/canonical/inverse_weight_calibration_families/regenerate.py` runs the declared study in
shards and merges them. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/inverse_weight_calibration_families/manifest.json)
records the seeds, margins, laws, source hashes and result hashes. The
[gate table](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/inverse_weight_calibration_families/gates.csv)
holds every cell's count, rate, bound and verdict, and the
[property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/inverse_weight_calibration_families/properties.csv)
carry every published row.

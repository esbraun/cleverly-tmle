# Inverse-weight calibration

**Recorded before** X151's F5 and F18, the smaller sparse-arm leverage correction and the
calibrated variance propensity. A paired probe of one draw of both versions moves the standard
errors by a factor of 1.017, and no passing verdict turns red when the committed rows are rescaled
by them, so the result stands.
The [recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

This study validates two readings of a point `TMLE` fit. The first is the inverse-weight
calibration test of `result.diagnostics.nuisance_models()` and
`cleverly.validation.inverse_weight_calibration()`. It asks whether the weights the clever
covariate divides by are calibrated within groups of the fitted score. The second is the null band
and p-value of each weighted standardized mean difference of
`cleverly.sensitivity.covariate_balance`, under the null that the fitted score is the propensity.
[Inverse-weight calibration](../validation-methods.md#inverse-weight-calibration) and
[covariate balance and its null bands](../validation-methods.md#covariate-balance-and-its-null-bands)
define the statistics, references and rules.

The study asks four questions. Does each reference hold its level on oracle scores, with
independent rows, clusters, weights and a call above the work cap? How often does the shipped rule
give a finding on a correct learner? Does it detect a misspecified learner whose calibration slope
is near 1, and does the balance test detect an omitted interaction? Do the printed scale and the
plug-in centre carry what they claim? Each reading is a finding or nothing, so the study measures
false findings and detections, never a pass.

**No canonical implementation is compared.** No maintained implementation computes either reading.
The zero-row equivalence artifact records the absence of a comparator, and the rows rest on Python
property evidence: exact laws, oracle scores, a mutation control and a centring control.

## What was tested

| setting | declaration |
| --- | --- |
| fit | a ten-fold cross-fitted `TMLE` at $n = 2000$ (cells B2N and S1N at $n = 10^5$), the ATE only, one draw. The outcome learner returns the known regression, so the outcome report is calibrated and a binary fit tests four members in one Bonferroni family: the outcome slope, the propensity slope, `propensity[1]` and `propensity[0]` |
| covariates and outcome | $W_1, W_2$ standard normal; $Y \sim \operatorname{Bernoulli}(\operatorname{expit}(0.5 A + 0.5 W_1 - 0.25))$ |
| L0 | $\operatorname{logit} \pi_0 = -1 + 0.8 W_1 + 0.8 W_2$, with the oracle treatment learner, a main-terms logistic (correct), and the package default library (information only) |
| LC | L0's predictor plus a cluster intercept $b_c \sim N(0, 2^2)$ in 200 clusters of 10; the oracle integrates $b_c$ by 40-node Gauss-Hermite quadrature and the fit declares the clusters |
| LW | L0 with observation weights $1 + 1\{W_1 > 0\}$ and the oracle learner |
| L1 | L0's predictor plus $0.8 W_1 W_2$, with a main-terms logistic learner. The fitted scores reach about 0.002, the slope stays near 1, and the low-score inverse weights are miscalibrated |
| L2 | $\operatorname{logit} \pi_0 = 0.3 W_1 + 0.3 W_2 + 0.18 W_1 W_2$, with a main-terms logistic learner and `functions={"W1*W2": ...}` declared |
| LH | L0 plus 16 independent null covariates, with a main-terms logistic on all 18 |
| controls | S3c drops the within-cluster cross term from the clustered variance. M1 weighs arm 1 by $1/(1 - s)$ in the observed statistic only, so the redraw reference no longer matches it. B2N's control centres the clipped statistic at 0 instead of at the plug-in |
| gates | one-sided 99% Clopper-Pearson bounds on each rate against its ceiling or floor; B1's 99% percentile bootstrap interval of the SE ratio must lie inside [0.93, 1.07] |
| Monte Carlo inference | the family-wise pass probability of the gated cells, averaged over the pilot's uncertainty, was at least 0.95 at the declared counts |

The study module, `tests/studies/inverse_weight_calibration.py`, fixed the laws, the cells, their
ceilings and floors, the seeds and the red-cell routes before the declared run. Pilot P0 set the declared counts and the form of cell S1N; its
summary is committed as `tests/studies/inverse_weight_calibration_p0.json`.
`tests/unit/test_inverse_weight_calibration_design.py` checks the declaration and recomputes every
gate from the committed rows.

## Accuracy against known truth

The primary phase is a sanity row: 1,000 oracle fits of L0, read for the ATE against its exact
value.

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law L0: two standard normal covariates, logit pi0 = -1 + 0.8 W1 + 0.8 W2, Y ~ Bernoulli(expit(0.5 A + 0.5 W1 - 0.25)), n = 2,000 | `ate` | the average treatment effect, by Gauss-Hermite quadrature | `cleverly` ten-fold cross-fitted `TMLE` whose treatment learner returns L0's propensity and whose outcome learner returns the known regression, the primary phase of the inverse-weight calibration study: a sanity row on the law | -0.0023 to 0.0027 | 0.9430 | 0.9977 | pass |
<!-- /generated -->

## Theory properties

A size cell must bound its rejection rate at or below its ceiling (0.075 for one member at 0.05,
0.05 for the shipped rule's any-finding rate, 0.01875 for S1N at the member level). A detection cell
must clear 0.80, and a control must fail as declared. The three controls, S3c, M1 and
`B2N__control`, publish the role `positive` because each is gated on a rate like any other cell:
their row passes when the mutated statistic rejects above its floor, that is, when the control
fails as declared. Cells named C are readings with no verdict; the docs quote them.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `balance` | `B1` | positive | L0, the oracle treatment learner, 16,000 fits: the ratio of the mean null-form SE of W1's weighted SMD to the SD of that SMD | 99% bootstrap interval inside 0.93 to 1.07 | SE ratio 1.0141, 99% bootstrap interval 0.9997 to 1.0291 | pass |
| `balance` | `B2` | positive | L0, the oracle treatment learner, 16,000 fits: any balance finding on W1 and W2 under the redraw reference | rejection upper bound at or below 0.075 | 698 of 16,000, rate 0.0436, 99% upper bound 0.0475 | pass |
| `balance` | `B2C__m2` | positive | LC, L0 with a cluster intercept of SD 2 in 200 clusters of 10, the oracle learner fitted with clusters, 40,000 fits: any balance finding on W1 and W2 under the clustered normal reference | rejection upper bound at or below 0.075 | 1,907 of 40,000, rate 0.0477, 99% upper bound 0.0502 | pass |
| `balance` | `B2C__m4` | positive | LC, L0 with a cluster intercept of SD 2 in 200 clusters of 10, the oracle learner fitted with clusters, 40,000 fits: any balance finding on W1, W2, W1*W2 and W1^2 under the clustered normal reference | rejection upper bound at or below 0.075 | 2,017 of 40,000, rate 0.0504, 99% upper bound 0.0530 | pass |
| `balance` | `B2L` | positive | L0, a main-terms logistic treatment learner (correct), 2,000 fits: any balance finding on W1, W2, W1*W2 and W1^2 under the redraw reference | rejection upper bound at or below 0.075 | 52 of 2,000, rate 0.0260, 99% upper bound 0.0355 | pass |
| `balance` | `B2N__bound` | positive | L0 at n = 100,000, a cross-fitted fit whose treatment learner returns the propensity, above the balance work cap, 5,000 fits: any balance finding on four rows with a fixed bound of 0.05, centred at the plug-in | rejection upper bound at or below 0.075 | 236 of 5,000, rate 0.0472, 99% upper bound 0.0546 | pass |
| `balance` | `B2N__control` | positive | L0 at n = 100,000, a cross-fitted fit whose treatment learner returns the propensity, above the balance work cap, 5,000 fits: control: the bound-0.05 statistic centred at 0 instead of the plug-in | rejection lower bound at or above 0.50 | 4,921 of 5,000, rate 0.9842, 99% lower bound 0.9796 | pass |
| `balance` | `B2N__m20` | positive | L0 at n = 100,000, a cross-fitted fit whose treatment learner returns the propensity, above the balance work cap, 5,000 fits: any balance finding on 20 rows (16 null covariates added) under the large-call normal reference | rejection upper bound at or below 0.075 | 258 of 5,000, rate 0.0516, 99% upper bound 0.0593 | pass |
| `balance` | `B2N__m4` | positive | L0 at n = 100,000, a cross-fitted fit whose treatment learner returns the propensity, above the balance work cap, 5,000 fits: any balance finding on W1, W2, W1*W2 and W1^2 under the large-call normal reference | rejection upper bound at or below 0.075 | 233 of 5,000, rate 0.0466, 99% upper bound 0.0540 | pass |
| `balance` | `B3` | positive | L2, logit pi0 = 0.3 W1 + 0.3 W2 + 0.18 W1 W2, a main-terms logistic learner, 1,000 fits: the declared W1*W2 row is a balance finding, three rows | rejection lower bound at or above 0.80 | 911 of 1,000, rate 0.9110, 99% lower bound 0.8879 | pass |
| `balance` | `C3b` | diagnostic | LH, L0 with 16 null covariates, a main-terms logistic on all 18, 1,000 fits: any balance finding on the 18 covariates and W1*W2 and W1^2 | reported with no verdict | 11 of 1,000, rate 0.0110, two-sided 99% interval 0.0043 to 0.0226 | reported |
| `balance` | `C5__balance2` | diagnostic | L0, the package default learner library, 300 fits: any balance finding on W1 and W2, information only | reported with no verdict | 0 of 300, rate 0, two-sided 99% interval 0 to 0.0175 | reported |
| `balance` | `C5__balance4` | diagnostic | L0, the package default learner library, 300 fits: any balance finding on W1, W2, W1*W2 and W1^2, information only | reported with no verdict | 2 of 300, rate 0.0067, two-sided 99% interval 0.000345 to 0.0305 | reported |
| `inverse_weight` | `C1` | diagnostic | L1, L0 with a 0.8 W1 W2 interaction, a main-terms logistic learner (misspecified, slope near 1), 1,000 fits: the calibration-slope rule's propensity finding | reported with no verdict | 0 of 1,000, rate 0, two-sided 99% interval 0 to 0.0053 | reported |
| `inverse_weight` | `C2` | diagnostic | L1, L0 with a 0.8 W1 W2 interaction, a main-terms logistic learner (misspecified, slope near 1), 1,000 fits: the unweighted residual D - s on the same groups at 0.05/4 | reported with no verdict | 956 of 1,000, rate 0.9560, two-sided 99% interval 0.9365 to 0.9710 | reported |
| `inverse_weight` | `C3__member` | diagnostic | LH, L0 with 16 null covariates, a main-terms logistic on all 18, 1,000 fits: `propensity[1]` rejects at 0.05 | reported with no verdict | 30 of 1,000, rate 0.0300, two-sided 99% interval 0.0179 to 0.0468 | reported |
| `inverse_weight` | `C3__rule` | diagnostic | LH, L0 with 16 null covariates, a main-terms logistic on all 18, 1,000 fits: any inverse-weight finding under the shipped rule | reported with no verdict | 14 of 1,000, rate 0.0140, two-sided 99% interval 0.0063 to 0.0267 | reported |
| `inverse_weight` | `C3__slope` | diagnostic | LH, L0 with 16 null covariates, a main-terms logistic on all 18, 1,000 fits: any calibration-slope finding | reported with no verdict | 19 of 1,000, rate 0.0190, two-sided 99% interval 0.0097 to 0.0331 | reported |
| `inverse_weight` | `C4` | diagnostic | L0, the oracle treatment learner, 16,000 fits: `propensity[1]` rejects at the member level 0.05/4 | reported with no verdict | 216 of 16,000, rate 0.0135, two-sided 99% interval 0.0113 to 0.0160 | reported |
| `inverse_weight` | `C4__cluster` | diagnostic | LC, L0 with a cluster intercept of SD 2 in 200 clusters of 10, the oracle learner fitted with clusters, 40,000 fits: `propensity[1]` rejects at 0.05/4 under the clustered chi-square reference | reported with no verdict | 435 of 40,000, rate 0.0109, two-sided 99% interval 0.0096 to 0.0123 | reported |
| `inverse_weight` | `C4__learned` | diagnostic | L0, a main-terms logistic treatment learner (correct), 2,000 fits: `propensity[1]` rejects at 0.05/4 under the redraw reference on a learned score | reported with no verdict | 3 of 2,000, rate 0.0015, two-sided 99% interval 0.000169 to 0.0055 | reported |
| `inverse_weight` | `C5__rule` | diagnostic | L0, the package default learner library, 300 fits: any inverse-weight finding under the shipped rule, information only | reported with no verdict | 0 of 300, rate 0, two-sided 99% interval 0 to 0.0175 | reported |
| `inverse_weight` | `D1` | positive | L1, L0 with a 0.8 W1 W2 interaction, a main-terms logistic learner (misspecified, slope near 1), 1,000 fits: any inverse-weight finding under the shipped rule, four members | rejection lower bound at or above 0.80 | 997 of 1,000, rate 0.9970, 99% lower bound 0.9900 | pass |
| `inverse_weight` | `F1` | positive | L0, a main-terms logistic treatment learner (correct), 2,000 fits: any inverse-weight finding under the shipped rule, four members | rejection upper bound at or below 0.05 | 3 of 2,000, rate 0.0015, 99% upper bound 0.0050 | pass |
| `inverse_weight` | `M1` | positive | L0, a main-terms logistic treatment learner (correct), 2,000 fits: control: the observed statistic weighs arm 1 by 1/(1 - s) while the redraw reference stays shipped; any finding of the mutated statistic | rejection lower bound at or above 0.80 | 2,000 of 2,000, rate 1, 99% lower bound 0.9977 | pass |
| `inverse_weight` | `S1` | positive | L0, the oracle treatment learner, 16,000 fits: `propensity[1]` rejects at 0.05 under the redraw reference | rejection upper bound at or below 0.075 | 829 of 16,000, rate 0.0518, 99% upper bound 0.0560 | pass |
| `inverse_weight` | `S1N` | positive | L1's oracle score at n = 100,000, the statistic alone, 40,000 draws: `propensity[1]` rejects at the member level 0.0125 under the large-call chi-square fallback | rejection upper bound at or below 0.01875 | 551 of 40,000, rate 0.0138, 99% upper bound 0.0152 | pass |
| `inverse_weight` | `S2` | positive | L0, the oracle treatment learner, 16,000 fits: any inverse-weight finding under the shipped rule, four members | rejection upper bound at or below 0.05 | 284 of 16,000, rate 0.0177, 99% upper bound 0.0203 | pass |
| `inverse_weight` | `S3` | positive | LC, L0 with a cluster intercept of SD 2 in 200 clusters of 10, the oracle learner fitted with clusters, 40,000 fits: `propensity[1]` rejects at 0.05 under the clustered chi-square reference | rejection upper bound at or below 0.075 | 1,846 of 40,000, rate 0.0461, 99% upper bound 0.0486 | pass |
| `inverse_weight` | `S3c` | positive | LC, L0 with a cluster intercept of SD 2 in 200 clusters of 10, the oracle learner fitted with clusters, 40,000 fits: control: the same statistic with the within-cluster cross term dropped rejects at 0.05 | rejection lower bound above 0.075 | 7,679 of 40,000, rate 0.1920, 99% lower bound 0.1874 | pass |
| `inverse_weight` | `S4` | positive | LW, L0 with weights 1 + 1{W1 > 0}, the oracle learner, 3,200 fits: `propensity[1]` rejects at 0.05 under the weighted redraw reference | rejection upper bound at or below 0.075 | 159 of 3,200, rate 0.0497, 99% upper bound 0.0594 | pass |
<!-- /generated -->

## Result

Every gated cell passed, and every control failed as declared. The committed record is the X151
regeneration, run at `08a5e5ac` on the arm leverage correction. The correction changes a point
fit's standard error, not its fitted score. Every property row reads the score, and each
reproduced the record before it value for value. Only the primary row moved: its
coverage rose from 0.931 to 0.943 and its SE ratio from 0.970 to 0.998, and its bias is unchanged.

On oracle scores, `propensity[1]` rejected at 0.05 in 0.0518 of L0 fits, 0.0461 of clustered LC
fits and 0.0497 of weighted LW fits. The shipped four-member rule gave a finding on 0.0177 of L0
oracle fits. The large-call fallback rejected at the member level 0.0125 in 0.0138 of 40,000 draws
at $n = 10^5$, inside its ceiling, so calls above the work cap keep findings. Dropping the cross term
of the clustered variance raised the rejection rate to 0.1920.

On a correct main-terms logistic, the rule gave a finding on 0.0015 of fits, conservative as
expected on a fitted score. It detected L1's miscalibrated low-score weights on
0.9970 of fits, where the calibration-slope rule gave no finding at all. The M1 mismatch was
detected on every fit.

The balance bands held their level on oracle scores (0.0436), with clusters (0.0477 and 0.0504) and
above the work cap (0.0466, 0.0516 and, with a binding bound, 0.0472). On a correct logistic with two
declared functions it rejected on 0.0260 of fits, conservative as expected on a learned score. The
printed scale matched the SMD's spread (SE ratio 1.0141, 99% bootstrap interval 0.9997 to 1.0291). The
declared $W_1 W_2$ row was a finding on 0.9110 of L2 fits, and the centring control failed on 0.9842.

The default library's 300 fits, information only, gave an inverse-weight finding on none and a
balance finding on 0.0067 with the two functions declared. With 18 covariates the correct logistic
gave a rule finding on 0.0140 of fits.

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
| `properties[inverse_weight/S1]:rejection_rate` | 0.0518 | `propensity[1]` size on L0 oracle scores |
| `properties[inverse_weight/S2]:rejection_rate` | 0.0177 | the shipped rule's finding rate on L0 oracle scores |
| `properties[inverse_weight/S3]:rejection_rate` | 0.0461 | `propensity[1]` size on clustered LC oracle scores |
| `properties[inverse_weight/S3c]:rejection_rate` | 0.1920 | the same with the cross term dropped (control) |
| `properties[inverse_weight/S4]:rejection_rate` | 0.0497 | `propensity[1]` size on weighted LW oracle scores |
| `properties[inverse_weight/S1N]:rejection_rate` | 0.0138 | the large-call fallback's member-level rate at 0.0125 |
| `properties[inverse_weight/F1]:rejection_rate` | 0.0015 | the shipped rule's finding rate on a correct logistic |
| `properties[inverse_weight/M1]:rejection_rate` | 1 | detection of the M1 mismatch (control) |
| `properties[inverse_weight/D1]:rejection_rate` | 0.9970 | detection on L1 |
| `properties[inverse_weight/C1]:rejection_rate` | 0 | the slope rule's propensity finding rate on L1 |
| `properties[inverse_weight/C3__member]:rejection_rate` | 0.0300 | `propensity[1]` rate at 0.05 with 18 covariates |
| `properties[inverse_weight/C3__rule]:rejection_rate` | 0.0140 | the rule's finding rate with 18 covariates |
| `properties[inverse_weight/C4__cluster]:rejection_rate` | 0.0109 | clustered member-level rate at 0.0125 |
| `properties[inverse_weight/C4__learned]:rejection_rate` | 0.0015 | learned-score member-level rate at 0.0125 |
| `properties[inverse_weight/C5__rule]:rejection_rate` | 0 | the rule's finding rate under the default library |
| `properties[balance/B1]:se_ratio` | 1.0141 | mean null-form SE of W1's SMD over its SD |
| `properties[balance/B2]:rejection_rate` | 0.0436 | balance size on L0 oracle scores |
| `properties[balance/B2C__m2]:rejection_rate` | 0.0477 | clustered balance size on two rows |
| `properties[balance/B2C__m4]:rejection_rate` | 0.0504 | clustered balance size on four rows |
| `properties[balance/B2N__m4]:rejection_rate` | 0.0466 | large-call balance size on four rows |
| `properties[balance/B2N__m20]:rejection_rate` | 0.0516 | large-call balance size on 20 rows |
| `properties[balance/B2N__bound]:rejection_rate` | 0.0472 | large-call balance size with a bound of 0.05 |
| `properties[balance/B2N__control]:rejection_rate` | 0.9842 | the same centred at 0 (control) |
| `properties[balance/B2L]:rejection_rate` | 0.0260 | balance size on a correct logistic, two functions declared |
| `properties[balance/B3]:rejection_rate` | 0.9110 | detection of the omitted W1*W2 on L2 |
| `properties[balance/C3b]:rejection_rate` | 0.0110 | balance finding rate with 18 covariates and two functions |
| `properties[balance/C5__balance4]:rejection_rate` | 0.0067 | balance finding rate under the default library |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the primary interval, and the family level of each reading |
| `margin:nominal_coverage` | 0.9500 | nominal coverage the primary interval claims |
| `margin:bootstrap_replicates` | 10000 | resamples behind the primary bootstrap intervals; B1's interval uses the study's own 4,000 |
| `margin:type_i_ceiling` | 0.1000 | type-I ceiling of the shared rules. No cell of this study reads it; the size cells declare 0.075 and 0.05 |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear; the detection cells declare the same 0.80 as their own floor |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit; B1 declares the same band as its own |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit; B1 declares the same band as its own |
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
| There is no cross-implementation evidence | No maintained package computes either reading; the rows rest on oracle laws, a mutation control and a centring control |
| Point binary treatments, a calibrated outcome report and these laws | The measured rates reach point `TMLE` fits of a binary treatment. The categorical, missingness and intermediate members, CV-TMLE, `CTMLE` and `DRTMLE` are covered by the unit witnesses, not by a measured rate |
| A learned score's size is measured, not guaranteed | The redraw reference is exact for a fixed score. On an out-of-fold learned score it holds the score fixed, and its size is what F1, B2L and C4 measured on these laws |
| Balance on finitely many functions is a necessary condition only | A calibrated weight can still be the wrong function of $W$, and a reading with no finding is not a pass |
| The moment sums over folds | Groups are cut within each fold, but the statistic sums the folds, so opposite miscalibrations in two folds can cancel, and a coarsened score that is calibrated passes |
| Many covariates and flexible learners | A correct learner with many covariates relative to $n$ can fail the test, because its out-of-fold predictions are noisier than the law; C3 measured that with 18 covariates. A flexible learner's out-of-fold weights can fail the test and the bands on most fits of a law it could represent; on L0 the default library rarely did (C5), which is information about those weights, not a certified learner |
| A learned score nearly balances its own terms | On learned scores the balance test is conservative on the functions the learner fits as terms and informative mainly on other functions; declare them with `functions=` |
| Weighted fits | With weights the null variance is exact when the score is the propensity and approximate when the weights carry information about its error; S4 used oracle scores |
| Other families | The [longitudinal study](inverse-weight-calibration-longitudinal.md) and the [families study](inverse-weight-calibration-families.md) measure the other fits; the measured rates here reach point fits only |

## Reproduction

`tests/canonical/inverse_weight_calibration/regenerate.py` runs the declared study in four shards
and merges them. One machine fitted 67,082 of the committed run's keys in an unsharded attempt at
the same commit. They are every primary replicate, every key of the eight groups at $n = 2000$,
and 1,582 keys of `large` and `L1_large`. Four shard machines, seeded with that machine's
checkpoints, fitted the other 43,418 keys of those two groups, and the merge fitted nothing. The
manifest's shard times cover only those 43,418 keys.

The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/inverse_weight_calibration/manifest.json)
records the seeds, margins, laws, source hashes and result hashes. The
[gate table](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/inverse_weight_calibration/gates.csv)
holds every cell's count, rate, bound and verdict, and the
[property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/inverse_weight_calibration/properties.csv)
carry every published row.

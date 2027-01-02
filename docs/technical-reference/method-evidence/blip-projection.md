# Longitudinal blip projection

**Recorded before** the [leverage
correction](../structural-dynamic-effects.md#the-leverage-correction) of the structural nested mean
standard errors. It moves only the comparison fits of `StructuralNestedMean`, which gate nothing, by
well under 1%. No `BlipProjection` fit reads it, so the result stands.
The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). A paired probe of 100 committed draws of each cell
that the screen marked, at both versions, moves a cell's mean estimate by at most 0.001 standard
errors, one estimate by 0.01, and a cell's average standard error by less than 0.01 percent, and
changes the coverage of no interval; the committed rows, shifted by the probe's changes, keep every
verdict, so the result stands.

The recorded run also predates the [few-row
correction](../inference.md#leverage-of-a-projection-coefficient) of the blip coefficients (X319).
A paired probe of the committed draws at both versions (15,006 intervals) moves the median
standard error of a cell by at most 0.7 percent, moves no point estimate and changes whether 12
intervals cover. Rescaling the committed standard error ratios by that shift leaves every verdict
as it is, so the result stands.
The run also predates the row-block [`GLM`](../nuisance-learners.md) and the closed form of the hazard
walk's score scale (X137), which move numbers by rounding. Ten replicates on both versions agree
within 7e-13 relative, so the result stands.

The run also predates the exact [leverage
correction](../structural-dynamic-effects.md#the-leverage-correction) of a structural nested mean and a
count of the rows behind a Student $t$ that skips curve values of rounding size (X327). Ten replicates on
both versions move the standard errors of the comparison fits of `StructuralNestedMean`, which gate
nothing, by at most 5.4e-4 relative. The multiplier of any other interval moves by at most 4e-4 and no
coverage flag changes, so the result stands.

This study validates `BlipProjection`, the two-stage TMLE of the weighted projection of each
node's blip onto declared features of the history. The page
[Blip projections](../blip-projections.md) states the estimand, the estimator, its influence curve
and its refusals. No external implementation targets the projection.
No canonical implementation is compared, so the study is Python property evidence: every truth is
computed exactly, and `StructuralNestedMean` is a related comparison on two laws. The learned
cell's size ladder is a separate reporting record,
[Longitudinal blip projection: the learned cell's size ladder](blip-projection-ladder.md).

## What was fitted

| setting | value |
| --- | --- |
| primary | P-cf: 4,400 samples of 4,000 rows from law P, the five coefficients of nodes 1 and 2 |
| property scenes | 18 scenes over the finite laws P, P0, Q, K, S and V of `tests/discrete_law_blip.py` and the continuous law N of `tests/studies/blip_projection_laws.py`. Each scene draws its own seed stream, except that the `StructuralNestedMean` fits read the draws of the fit they are compared with. Q-cf and V-cf draw 16,000 rows; every other scene draws 4,000 |
| fits | `BlipProjection` with known projection weights $1 + 0.5 W$ ($1 + 0.5 W_2$ on law N), ten outer folds. The fixed-learner scenes fit the saturated cell-means outcome and main-terms `GLM` mechanisms, which are exact on each finite law. N-sl fits the study Super Learner (main-terms and degree-2 GLMs, a spline and an early-stopped CatBoost member) for every nuisance, with five outer folds |
| intervals | pointwise 95% Wald from the influence curve, and a joint Wald test of each scene's coefficient vector |
| controls | intercept-only outcome, mechanism, retention or stage-B regressions (D-Q, D-g, D-pi, D-R); the curve without its later-node terms (C-later); complete-case stage B (C-pre); stage A on the features alone (C-V); no fluctuation (C-untargeted) |
| related comparison | `StructuralNestedMean` on law S, where the blip is in the span of its features, and on law P0, where it is not |
| initial estimate | not published |

`tests/studies/blip_projection.py` declares the laws, the scenes, the learners, the sizes, the
failure bound and the reading of a red row before the run. The declaration followed the pilot
path of plan section 5.4: no confirmation leg of the 37 gated rows was confirmed and neither
dispersion stop fired.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law P (three binary nodes, censoring at or after each declared node), the saturated outcome and main-terms GLM mechanisms, ten folds, n = 4,000 | `blip_projection[A1:1.0:W]` | node-1 blip projection at level 1, coefficient of W | `cleverly` | -0.0027 to 0.0034 | 0.9530 | 1.0258 | pass |
| law P (three binary nodes, censoring at or after each declared node), the saturated outcome and main-terms GLM mechanisms, ten folds, n = 4,000 | `blip_projection[A1:1.0:intercept]` | node-1 blip projection at level 1, intercept | `cleverly` | -0.0040 to 0.000820 | 0.9523 | 1.0256 | pass |
| law P (three binary nodes, censoring at or after each declared node), the saturated outcome and main-terms GLM mechanisms, ten folds, n = 4,000 | `blip_projection[A2:1.0:A1]` | node-2 blip projection at level 1, coefficient of A1 | `cleverly` | -0.0019 to 0.0019 | 0.9536 | 1.0234 | pass |
| law P (three binary nodes, censoring at or after each declared node), the saturated outcome and main-terms GLM mechanisms, ten folds, n = 4,000 | `blip_projection[A2:1.0:L2]` | node-2 blip projection at level 1, coefficient of L2 | `cleverly` | -0.000825 to 0.0030 | 0.9595 | 1.0314 | pass |
| law P (three binary nodes, censoring at or after each declared node), the saturated outcome and main-terms GLM mechanisms, ten folds, n = 4,000 | `blip_projection[A2:1.0:intercept]` | node-2 blip projection at level 1, intercept | `cleverly` | -0.0022 to 0.0011 | 0.9557 | 1.0458 | pass |
<!-- /generated -->

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `bias` | `a1_1_intercept__d_g` | positive | node-1 blip projection at level 1, intercept: law P with the correct outcome and an intercept-only treatment mechanism | 99% bias interval inside 0.10 SD | bias -0.0026 to 0.0022, margin 0.0063 | pass |
| `bias` | `a1_1_intercept__d_q` | positive | node-1 blip projection at level 1, intercept: law P with intercept-only outcome regressions and correct mechanisms | 99% bias interval inside 0.10 SD | bias -0.0041 to 0.000647, margin 0.0062 | pass |
| `bias` | `a1_1_w__d_g` | positive | node-1 blip projection at level 1, coefficient of W: law P with the correct outcome and an intercept-only treatment mechanism | 99% bias interval inside 0.10 SD | bias -0.0038 to 0.0024, margin 0.0080 | pass |
| `bias` | `a1_1_w__d_q` | positive | node-1 blip projection at level 1, coefficient of W: law P with intercept-only outcome regressions and correct mechanisms | 99% bias interval inside 0.10 SD | bias 0.000056 to 0.0062, margin 0.0080 | pass |
| `bias` | `a2_1_a1__c_pre` | control | node-2 blip projection at level 1, coefficient of A1: law Q, node 2, with stage B on complete cases (the mutation M9) | 99% bias interval lies outside 0.10 SD | bias 0.0319 to 0.0414, margin 0.0058 | pass |
| `bias` | `a2_1_a1__c_untargeted` | control | node-2 blip projection at level 1, coefficient of A1: law P, node 2, D-Q's learners with no fluctuation at any node | 99% bias interval lies outside 0.10 SD | bias 0.0513 to 0.0514, margin 0.000029 | pass |
| `bias` | `a2_1_a1__d_g` | positive | node-2 blip projection at level 1, coefficient of A1: law P with the correct outcome and an intercept-only treatment mechanism | 99% bias interval inside 0.10 SD | bias -0.0010 to 0.0029, margin 0.0051 | pass |
| `bias` | `a2_1_a1__d_q` | positive | node-2 blip projection at level 1, coefficient of A1: law P with intercept-only outcome regressions and correct mechanisms | 99% bias interval inside 0.10 SD | bias -0.0020 to 0.0022, margin 0.0053 | pass |
| `bias` | `a2_1_a1__p0_paired` | positive | node-2 blip projection at level 1, coefficient of A1: law P0 (the blip outside the span of its features), the paired BlipProjection fit | 99% bias interval inside 0.10 SD | bias -0.0015 to 0.0018, margin 0.0043 | pass |
| `bias` | `a2_1_intercept__c_pre` | control | node-2 blip projection at level 1, intercept: law Q, node 2, with stage B on complete cases (the mutation M9) | 99% bias interval lies outside 0.10 SD | bias -0.0404 to -0.0316, margin 0.0054 | pass |
| `bias` | `a2_1_intercept__c_untargeted` | control | node-2 blip projection at level 1, intercept: law P, node 2, D-Q's learners with no fluctuation at any node | 99% bias interval lies outside 0.10 SD | bias -0.0374 to -0.0343, margin 0.0027 | pass |
| `bias` | `a2_1_intercept__c_v` | control | node-2 blip projection at level 1, intercept: law P, node 2, with stage A fitted on the features alone (the mutation M3) | 99% bias interval lies outside 0.10 SD | bias -0.0228 to -0.0149, margin 0.0049 | pass |
| `bias` | `a2_1_intercept__p0_paired` | positive | node-2 blip projection at level 1, intercept: law P0 (the blip outside the span of its features), the paired BlipProjection fit | 99% bias interval inside 0.10 SD | bias -0.0011 to 0.0020, margin 0.0040 | pass |
| `bias` | `a2_1_l2__c_untargeted` | control | node-2 blip projection at level 1, coefficient of L2: law P, node 2, D-Q's learners with no fluctuation at any node | 99% bias interval lies outside 0.10 SD | bias 0.0355 to 0.0355, margin 0.000030 | pass |
| `bias` | `a2_1_l2__d_g` | positive | node-2 blip projection at level 1, coefficient of L2: law P with the correct outcome and an intercept-only treatment mechanism | 99% bias interval inside 0.10 SD | bias -0.0018 to 0.0021, margin 0.0050 | pass |
| `bias` | `a2_1_l2__d_pi` | positive | node-2 blip projection at level 1, coefficient of L2: law Q, nodes 2 and 3, with an intercept-only node-1 retention | 99% bias interval inside 0.10 SD | bias -0.0029 to 0.0019, margin 0.0061 | pass |
| `bias` | `a2_1_l2__d_q` | positive | node-2 blip projection at level 1, coefficient of L2: law P with intercept-only outcome regressions and correct mechanisms | 99% bias interval inside 0.10 SD | bias -0.000609 to 0.0037, margin 0.0055 | pass |
| `bias` | `a2_1_l2__d_r` | positive | node-2 blip projection at level 1, coefficient of L2: law Q, nodes 2 and 3, with intercept-only stage-B regressions | 99% bias interval inside 0.10 SD | bias -0.0024 to 0.0024, margin 0.0062 | pass |
| `bias` | `a2_1_l2__p0_paired` | positive | node-2 blip projection at level 1, coefficient of L2: law P0 (the blip outside the span of its features), the paired BlipProjection fit | 99% bias interval inside 0.10 SD | bias -0.0028 to 0.000620, margin 0.0044 | pass |
| `bias` | `a3_1_intercept__d_pi` | positive | node-3 blip projection at level 1, intercept: law Q, nodes 2 and 3, with an intercept-only node-1 retention | 99% bias interval inside 0.10 SD | bias -0.000654 to 0.0016, margin 0.0030 | pass |
| `bias` | `a3_1_intercept__d_r` | positive | node-3 blip projection at level 1, intercept: law Q, nodes 2 and 3, with intercept-only stage-B regressions | 99% bias interval inside 0.10 SD | bias -0.0012 to 0.0011, margin 0.0029 | pass |
| `bias` | `a3_1_l3__d_pi` | positive | node-3 blip projection at level 1, coefficient of L3: law Q, nodes 2 and 3, with an intercept-only node-1 retention | 99% bias interval inside 0.10 SD | bias -0.0024 to 0.000502, margin 0.0037 | pass |
| `bias` | `a3_1_l3__d_r` | positive | node-3 blip projection at level 1, coefficient of L3: law Q, nodes 2 and 3, with intercept-only stage-B regressions | 99% bias interval inside 0.10 SD | bias -0.0016 to 0.0013, margin 0.0037 | pass |
| `double_robustness` | `a2_1_a1__d_pi` | positive | node-2 blip projection at level 1, coefficient of A1: law Q, nodes 2 and 3, with an intercept-only node-1 retention | 99% bias interval inside 0.10 SD, SE ratio between 0.1 and 10 | bias -0.0031 to 0.0015, margin 0.0060, SE ratio 0.9177 | pass |
| `double_robustness` | `a2_1_a1__d_r` | positive | node-2 blip projection at level 1, coefficient of A1: law Q, nodes 2 and 3, with intercept-only stage-B regressions | 99% bias interval inside 0.10 SD, SE ratio between 0.1 and 10 | bias -0.0017 to 0.0031, margin 0.0062, SE ratio 0.9951 | pass |
| `double_robustness` | `a2_1_intercept__d_g` | positive | node-2 blip projection at level 1, intercept: law P with the correct outcome and an intercept-only treatment mechanism | 99% bias interval inside 0.10 SD, SE ratio between 0.1 and 10 | bias -0.0027 to 0.000848, margin 0.0045, SE ratio 1.0903 | pass |
| `double_robustness` | `a2_1_intercept__d_pi` | positive | node-2 blip projection at level 1, intercept: law Q, nodes 2 and 3, with an intercept-only node-1 retention | 99% bias interval inside 0.10 SD, SE ratio between 0.1 and 10 | bias -0.000831 to 0.0035, margin 0.0056, SE ratio 0.8878 | pass |
| `double_robustness` | `a2_1_intercept__d_q` | positive | node-2 blip projection at level 1, intercept: law P with intercept-only outcome regressions and correct mechanisms | 99% bias interval inside 0.10 SD, SE ratio between 0.1 and 10 | bias -0.0033 to 0.000502, margin 0.0049, SE ratio 0.9904 | pass |
| `double_robustness` | `a2_1_intercept__d_r` | positive | node-2 blip projection at level 1, intercept: law Q, nodes 2 and 3, with intercept-only stage-B regressions | 99% bias interval inside 0.10 SD, SE ratio between 0.1 and 10 | bias -0.0022 to 0.0022, margin 0.0057, SE ratio 0.9916 | pass |
| `interval_calibration` | `a1_1_intercept__k_cf` | positive | node-1 blip projection at level 1, intercept: law K (node 2 of three levels), the saturated fits, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9341 to 0.9522, SE ratio 0.9766 to 1.0327 | pass |
| `interval_calibration` | `a1_1_intercept__n_sl` | positive | node-1 blip projection at level 1, intercept: law N (continuous covariates), the study Super Learner with a CatBoost member for every nuisance, five folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9353 to 0.9533, SE ratio 0.9653 to 1.0199 | pass |
| `interval_calibration` | `a1_1_intercept__p_cf` | positive | node-1 blip projection at level 1, intercept: law P (three binary nodes, censoring at or after each declared node), the saturated outcome and main-terms GLM mechanisms, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9390 to 0.9564, SE ratio 0.9832 to 1.0407 | pass |
| `interval_calibration` | `a1_1_intercept__p_is` | diagnostic | node-1 blip projection at level 1, intercept: law P with the same learners fitted in sample (one fold), n = 4,000 | reported only | coverage 0.9243 to 0.9438, SE ratio 0.9402 to 0.9915 | reported |
| `interval_calibration` | `a1_1_intercept__q_cf` | positive | node-1 blip projection at level 1, intercept: law Q (censoring before nodes 2 and 3, so the pre-node stage B), the saturated fits, ten folds, n = 16,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9456 to 0.9620, SE ratio 0.9949 to 1.0507 | pass |
| `interval_calibration` | `a1_1_intercept__s_cf` | positive | node-1 blip projection at level 1, intercept: law S (three nodes, complete data, the blip in the span of its features), the saturated fits, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9392 to 0.9566, SE ratio 0.9728 to 1.0288 | pass |
| `interval_calibration` | `a1_1_intercept__snm_s` | diagnostic | node-1 blip projection at level 1, intercept: StructuralNestedMean on the draws of law S | reported only | coverage 0.9399 to 0.9573, SE ratio 0.9651 to 1.0186 | reported |
| `interval_calibration` | `a1_1_intercept_t3__v_cf` | positive | node-1 blip projection at level 1, intercept, risk at node 3: law V (survival, the risk at node 3), the saturated fits, ten folds, n = 16,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9412 to 0.9583, SE ratio 0.9826 to 1.0389 | pass |
| `interval_calibration` | `a1_1_w2__n_sl` | positive | node-1 blip projection at level 1, coefficient of W2: law N (continuous covariates), the study Super Learner with a CatBoost member for every nuisance, five folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9404 to 0.9577, SE ratio 0.9812 to 1.0365 | pass |
| `interval_calibration` | `a1_1_w__k_cf` | positive | node-1 blip projection at level 1, coefficient of W: law K (node 2 of three levels), the saturated fits, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9370 to 0.9547, SE ratio 0.9787 to 1.0339 | pass |
| `interval_calibration` | `a1_1_w__p_cf` | positive | node-1 blip projection at level 1, coefficient of W: law P (three binary nodes, censoring at or after each declared node), the saturated outcome and main-terms GLM mechanisms, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9404 to 0.9577, SE ratio 0.9709 to 1.0237 | pass |
| `interval_calibration` | `a1_1_w__p_is` | diagnostic | node-1 blip projection at level 1, coefficient of W: law P with the same learners fitted in sample (one fold), n = 4,000 | reported only | coverage 0.9351 to 0.9531, SE ratio 0.9636 to 1.0179 | reported |
| `interval_calibration` | `a1_1_w__q_cf` | positive | node-1 blip projection at level 1, coefficient of W: law Q (censoring before nodes 2 and 3, so the pre-node stage B), the saturated fits, ten folds, n = 16,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9419 to 0.9589, SE ratio 0.9806 to 1.0353 | pass |
| `interval_calibration` | `a1_1_w__s_cf` | positive | node-1 blip projection at level 1, coefficient of W: law S (three nodes, complete data, the blip in the span of its features), the saturated fits, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9385 to 0.9560, SE ratio 0.9728 to 1.0267 | pass |
| `interval_calibration` | `a1_1_w__snm_s` | diagnostic | node-1 blip projection at level 1, coefficient of W: StructuralNestedMean on the draws of law S | reported only | coverage 0.9380 to 0.9556, SE ratio 0.9708 to 1.0249 | reported |
| `interval_calibration` | `a1_1_w_t3__v_cf` | positive | node-1 blip projection at level 1, coefficient of W, risk at node 3: law V (survival, the risk at node 3), the saturated fits, ten folds, n = 16,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9407 to 0.9579, SE ratio 0.9693 to 1.0233 | pass |
| `interval_calibration` | `a2_1_a1__c_later__term_dropped_control` | control | node-2 blip projection at level 1, coefficient of A1: law P with the influence curve missing its later-node terms (the mutation M4) | the SE-ratio interval must fall below the calibration band | coverage 0.1787 to 0.2461, SE ratio 0.1200 to 0.1342 | pass |
| `interval_calibration` | `a2_1_a1__k_cf` | positive | node-2 blip projection at level 1, coefficient of A1: law K (node 2 of three levels), the saturated fits, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9451 to 0.9616, SE ratio 0.9979 to 1.0519 | pass |
| `interval_calibration` | `a2_1_a1__n_sl` | positive | node-2 blip projection at level 1, coefficient of A1: law N (continuous covariates), the study Super Learner with a CatBoost member for every nuisance, five folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9409 to 0.9581, SE ratio 0.9631 to 1.0186 | pass |
| `interval_calibration` | `a2_1_a1__p_cf` | positive | node-2 blip projection at level 1, coefficient of A1: law P (three binary nodes, censoring at or after each declared node), the saturated outcome and main-terms GLM mechanisms, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9463 to 0.9627, SE ratio 0.9921 to 1.0486 | pass |
| `interval_calibration` | `a2_1_a1__p_is` | diagnostic | node-2 blip projection at level 1, coefficient of A1: law P with the same learners fitted in sample (one fold), n = 4,000 | reported only | coverage 0.9370 to 0.9547, SE ratio 0.9478 to 1.0025 | reported |
| `interval_calibration` | `a2_1_a1__q_cf` | positive | node-2 blip projection at level 1, coefficient of A1: law Q (censoring before nodes 2 and 3, so the pre-node stage B), the saturated fits, ten folds, n = 16,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9397 to 0.9570, SE ratio 0.9650 to 1.0178 | pass |
| `interval_calibration` | `a2_1_a1__s_cf` | positive | node-2 blip projection at level 1, coefficient of A1: law S (three nodes, complete data, the blip in the span of its features), the saturated fits, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9392 to 0.9566, SE ratio 0.9714 to 1.0273 | pass |
| `interval_calibration` | `a2_1_a1__snm_s` | diagnostic | node-2 blip projection at level 1, coefficient of A1: StructuralNestedMean on the draws of law S | reported only | coverage 0.9343 to 0.9524, SE ratio 0.9552 to 1.0093 | reported |
| `interval_calibration` | `a2_1_a1_t3__v_cf` | positive | node-2 blip projection at level 1, coefficient of A1, risk at node 3: law V (survival, the risk at node 3), the saturated fits, ten folds, n = 16,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9414 to 0.9585, SE ratio 0.9808 to 1.0333 | pass |
| `interval_calibration` | `a2_1_intercept__c_later__term_dropped_control` | control | node-2 blip projection at level 1, intercept: law P with the influence curve missing its later-node terms (the mutation M4) | the SE-ratio interval must fall below the calibration band | coverage 0.1750 to 0.2419, SE ratio 0.1273 to 0.1421 | pass |
| `interval_calibration` | `a2_1_intercept__k_cf` | positive | node-2 blip projection at level 1, intercept: law K (node 2 of three levels), the saturated fits, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9333 to 0.9516, SE ratio 0.9619 to 1.0165 | pass |
| `interval_calibration` | `a2_1_intercept__n_sl` | positive | node-2 blip projection at level 1, intercept: law N (continuous covariates), the study Super Learner with a CatBoost member for every nuisance, five folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9365 to 0.9543, SE ratio 0.9740 to 1.0291 | pass |
| `interval_calibration` | `a2_1_intercept__p_cf` | positive | node-2 blip projection at level 1, intercept: law P (three binary nodes, censoring at or after each declared node), the saturated outcome and main-terms GLM mechanisms, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9463 to 0.9627, SE ratio 0.9912 to 1.0480 | pass |
| `interval_calibration` | `a2_1_intercept__p_is` | diagnostic | node-2 blip projection at level 1, intercept: law P with the same learners fitted in sample (one fold), n = 4,000 | reported only | coverage 0.9370 to 0.9547, SE ratio 0.9601 to 1.0154 | reported |
| `interval_calibration` | `a2_1_intercept__q_cf` | positive | node-2 blip projection at level 1, intercept: law Q (censoring before nodes 2 and 3, so the pre-node stage B), the saturated fits, ten folds, n = 16,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9346 to 0.9526, SE ratio 0.9611 to 1.0173 | pass |
| `interval_calibration` | `a2_1_intercept__s_cf` | positive | node-2 blip projection at level 1, intercept: law S (three nodes, complete data, the blip in the span of its features), the saturated fits, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9402 to 0.9575, SE ratio 0.9763 to 1.0300 | pass |
| `interval_calibration` | `a2_1_intercept__snm_s` | diagnostic | node-2 blip projection at level 1, intercept: StructuralNestedMean on the draws of law S | reported only | coverage 0.9358 to 0.9537, SE ratio 0.9530 to 1.0062 | reported |
| `interval_calibration` | `a2_1_intercept_t3__v_cf` | positive | node-2 blip projection at level 1, intercept, risk at node 3: law V (survival, the risk at node 3), the saturated fits, ten folds, n = 16,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9412 to 0.9583, SE ratio 0.9697 to 1.0262 | pass |
| `interval_calibration` | `a2_1_l2__c_later__term_dropped_control` | control | node-2 blip projection at level 1, coefficient of L2: law P with the influence curve missing its later-node terms (the mutation M4) | the SE-ratio interval must fall below the calibration band | coverage 0.1778 to 0.2450, SE ratio 0.1227 to 0.1372 | pass |
| `interval_calibration` | `a2_1_l2__k_cf` | positive | node-2 blip projection at level 1, coefficient of L2: law K (node 2 of three levels), the saturated fits, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9363 to 0.9541, SE ratio 0.9656 to 1.0191 | pass |
| `interval_calibration` | `a2_1_l2__n_sl` | positive | node-2 blip projection at level 1, coefficient of L2: law N (continuous covariates), the study Super Learner with a CatBoost member for every nuisance, five folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9414 to 0.9585, SE ratio 0.9883 to 1.0459 | pass |
| `interval_calibration` | `a2_1_l2__p_cf` | positive | node-2 blip projection at level 1, coefficient of L2: law P (three binary nodes, censoring at or after each declared node), the saturated outcome and main-terms GLM mechanisms, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9456 to 0.9620, SE ratio 0.9844 to 1.0386 | pass |
| `interval_calibration` | `a2_1_l2__p_is` | diagnostic | node-2 blip projection at level 1, coefficient of L2: law P with the same learners fitted in sample (one fold), n = 4,000 | reported only | coverage 0.9387 to 0.9562, SE ratio 0.9573 to 1.0093 | reported |
| `interval_calibration` | `a2_1_l2__q_cf` | positive | node-2 blip projection at level 1, coefficient of L2: law Q (censoring before nodes 2 and 3, so the pre-node stage B), the saturated fits, ten folds, n = 16,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9373 to 0.9549, SE ratio 0.9646 to 1.0193 | pass |
| `interval_calibration` | `a2_1_l2__s_cf` | positive | node-2 blip projection at level 1, coefficient of L2: law S (three nodes, complete data, the blip in the span of its features), the saturated fits, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9395 to 0.9568, SE ratio 0.9718 to 1.0265 | pass |
| `interval_calibration` | `a2_1_l2__snm_s` | diagnostic | node-2 blip projection at level 1, coefficient of L2: StructuralNestedMean on the draws of law S | reported only | coverage 0.9365 to 0.9543, SE ratio 0.9581 to 1.0120 | reported |
| `interval_calibration` | `a2_1_l2_t3__v_cf` | positive | node-2 blip projection at level 1, coefficient of L2, risk at node 3: law V (survival, the risk at node 3), the saturated fits, ten folds, n = 16,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9471 to 0.9633, SE ratio 0.9875 to 1.0428 | pass |
| `interval_calibration` | `a2_2_a1__k_cf` | positive | node-2 blip projection at level 2, coefficient of A1: law K (node 2 of three levels), the saturated fits, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9441 to 0.9608, SE ratio 1.0019 to 1.0595 | pass |
| `interval_calibration` | `a2_2_intercept__k_cf` | positive | node-2 blip projection at level 2, intercept: law K (node 2 of three levels), the saturated fits, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9331 to 0.9514, SE ratio 0.9790 to 1.0346 | pass |
| `interval_calibration` | `a2_2_l2__k_cf` | positive | node-2 blip projection at level 2, coefficient of L2: law K (node 2 of three levels), the saturated fits, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9446 to 0.9612, SE ratio 0.9860 to 1.0423 | pass |
| `interval_calibration` | `a3_1_intercept__q_cf` | positive | node-3 blip projection at level 1, intercept: law Q (censoring before nodes 2 and 3, so the pre-node stage B), the saturated fits, ten folds, n = 16,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9390 to 0.9564, SE ratio 0.9703 to 1.0253 | pass |
| `interval_calibration` | `a3_1_intercept__s_cf` | positive | node-3 blip projection at level 1, intercept: law S (three nodes, complete data, the blip in the span of its features), the saturated fits, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9412 to 0.9583, SE ratio 0.9706 to 1.0248 | pass |
| `interval_calibration` | `a3_1_intercept__snm_s` | diagnostic | node-3 blip projection at level 1, intercept: StructuralNestedMean on the draws of law S | reported only | coverage 0.9375 to 0.9552, SE ratio 0.9687 to 1.0222 | reported |
| `interval_calibration` | `a3_1_l3__q_cf` | positive | node-3 blip projection at level 1, coefficient of L3: law Q (censoring before nodes 2 and 3, so the pre-node stage B), the saturated fits, ten folds, n = 16,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9404 to 0.9577, SE ratio 0.9721 to 1.0278 | pass |
| `interval_calibration` | `a3_1_l3__s_cf` | positive | node-3 blip projection at level 1, coefficient of L3: law S (three nodes, complete data, the blip in the span of its features), the saturated fits, ten folds, n = 4,000 | SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98 | coverage 0.9444 to 0.9610, SE ratio 0.9771 to 1.0333 | pass |
| `interval_calibration` | `a3_1_l3__snm_s` | diagnostic | node-3 blip projection at level 1, coefficient of L3: StructuralNestedMean on the draws of law S | reported only | coverage 0.9407 to 0.9579, SE ratio 0.9740 to 1.0301 | reported |
| `simultaneous_coverage` | `k_cf__joint_wald` | positive | the joint Wald test of every coefficient of law K (node 2 of three levels), the saturated fits, ten folds, n = 4,000 | exact joint coverage interval inside 0.92-0.98 | joint coverage 0.9243 to 0.9438 | pass |
| `simultaneous_coverage` | `n_sl__joint_wald` | positive | the joint Wald test of every coefficient of law N (continuous covariates), the study Super Learner with a CatBoost member for every nuisance, five folds, n = 4,000 | exact joint coverage interval inside 0.92-0.98 | joint coverage 0.9422 to 0.9591 | pass |
| `simultaneous_coverage` | `p_cf__joint_wald` | positive | the joint Wald test of every coefficient of law P (three binary nodes, censoring at or after each declared node), the saturated outcome and main-terms GLM mechanisms, ten folds, n = 4,000 | exact joint coverage interval inside 0.92-0.98 | joint coverage 0.9363 to 0.9541 | pass |
| `simultaneous_coverage` | `p_is__joint_wald` | diagnostic | the joint Wald test of every coefficient of law P with the same learners fitted in sample (one fold), n = 4,000 | reported only | joint coverage 0.9166 to 0.9370 | reported |
| `simultaneous_coverage` | `q_cf__joint_wald` | positive | the joint Wald test of every coefficient of law Q (censoring before nodes 2 and 3, so the pre-node stage B), the saturated fits, ten folds, n = 16,000 | exact joint coverage interval inside 0.92-0.98 | joint coverage 0.9353 to 0.9533 | pass |
| `simultaneous_coverage` | `s_cf__joint_wald` | positive | the joint Wald test of every coefficient of law S (three nodes, complete data, the blip in the span of its features), the saturated fits, ten folds, n = 4,000 | exact joint coverage interval inside 0.92-0.98 | joint coverage 0.9346 to 0.9526 | pass |
| `simultaneous_coverage` | `v_cf__joint_wald` | positive | the joint Wald test of every coefficient of law V (survival, the risk at node 3), the saturated fits, ten folds, n = 16,000 | exact joint coverage interval inside 0.92-0.98 | joint coverage 0.9451 to 0.9616 | pass |
| `structural_comparison` | `a1_1_intercept__snm_s_paired` | diagnostic | node-1 blip projection at level 1, intercept: StructuralNestedMean minus BlipProjection on the same draws of law S | reported only | bias -0.0024 to 0.000874, SE ratio 1.1873 | reported |
| `structural_comparison` | `a1_1_w__snm_s_paired` | diagnostic | node-1 blip projection at level 1, coefficient of W: StructuralNestedMean minus BlipProjection on the same draws of law S | reported only | bias -0.0019 to 0.0031, SE ratio 1.1054 | reported |
| `structural_comparison` | `a2_1_a1__snm_p0` | diagnostic | node-2 blip projection at level 1, coefficient of A1: StructuralNestedMean on law P0, where the blip is outside the span of its features, against the projection's truth | reported only | bias -0.0015 to 0.000614, SE ratio 1.0026 | reported |
| `structural_comparison` | `a2_1_a1__snm_s_paired` | diagnostic | node-2 blip projection at level 1, coefficient of A1: StructuralNestedMean minus BlipProjection on the same draws of law S | reported only | bias -0.000269 to 0.0030, SE ratio 1.2861 | reported |
| `structural_comparison` | `a2_1_intercept__snm_p0` | diagnostic | node-2 blip projection at level 1, intercept: StructuralNestedMean on law P0, where the blip is outside the span of its features, against the projection's truth | reported only | bias -0.000668 to 0.0013, SE ratio 0.9915 | reported |
| `structural_comparison` | `a2_1_intercept__snm_s_paired` | diagnostic | node-2 blip projection at level 1, intercept: StructuralNestedMean minus BlipProjection on the same draws of law S | reported only | bias -0.0019 to 0.000651, SE ratio 1.2697 | reported |
| `structural_comparison` | `a2_1_l2__snm_p0` | diagnostic | node-2 blip projection at level 1, coefficient of L2: StructuralNestedMean on law P0, where the blip is outside the span of its features, against the projection's truth | reported only | bias -0.0010 to 0.0011, SE ratio 0.9834 | reported |
| `structural_comparison` | `a2_1_l2__snm_s_paired` | diagnostic | node-2 blip projection at level 1, coefficient of L2: StructuralNestedMean minus BlipProjection on the same draws of law S | reported only | bias -0.0022 to 0.0012, SE ratio 1.2695 | reported |
| `structural_comparison` | `a3_1_intercept__snm_s_paired` | diagnostic | node-3 blip projection at level 1, intercept: StructuralNestedMean minus BlipProjection on the same draws of law S | reported only | bias -0.000077 to 0.000268, SE ratio 5.0825 | reported |
| `structural_comparison` | `a3_1_l3__snm_s_paired` | diagnostic | node-3 blip projection at level 1, coefficient of L3: StructuralNestedMean minus BlipProjection on the same draws of law S | reported only | bias -0.000361 to 0.000147, SE ratio 4.8548 | reported |
<!-- /generated -->

| family | what it tests | size |
| --- | --- | --- |
| `interval_calibration` | the SE-ratio interval inside 0.93 to 1.07 and the exact coverage interval inside 0.92 to 0.98, for every coefficient of P-cf, K-cf, S-cf, Q-cf, V-cf and N-sl. P-is, the in-sample fit, and `StructuralNestedMean` on law S are reported. C-later's SE-ratio interval must fall below the band | 4,400 replications; C-later 1,000 |
| `simultaneous_coverage` | the joint Wald coverage of each gated scene's coefficient vector inside the coverage band | 4,400 replications |
| `double_robustness` | with one nuisance intercept-only, the bias inside 0.10 SD and the SE ratio between 0.1 and 10, on rows whose both-wrong limit misses the truth by at least 0.3 SD | 4,400 replications |
| `bias` | the D-* rows without that witness and the paired `BlipProjection` fit on law P0 read the bias inside 0.10 SD. The controls C-pre, C-V and C-untargeted must place it outside | 4,400 replications; controls 1,000 or 2,000 |
| `structural_comparison` | `StructuralNestedMean` beside the projection, reported with no verdict | 4,400 replications |

## Fitting failures

No fit failed. Every cell holds its requested replications, and the primary holds all 4,400.
The declared failure bound of 0.01 would have allowed 44 a cell.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 4400 | primary replications |
| `n` | 4000 | observations per primary replication |
| `independent_tests_total` | 5 | implementation-estimand tests against the truth |
| `independent_tests_passed` | 5 | of those, passing |
| `property_cells_total` | 75 | repeated-sampling property cells, reported cells excluded |
| `property_cells_passed` | 75 | cells whose own and family verdicts pass |
| `property_cells_reported` | 23 | cells reported with the `diagnostic` role: P-is, `StructuralNestedMean` and the structural comparison |
| `max_standardized_bias` | 0.0256 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9523 | lowest measured primary coverage |
| `min_se_ratio_ci_lower` | 0.9953 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.0747 | highest bootstrap primary SE-ratio endpoint |
| `properties[simultaneous_coverage/n_sl__joint_wald]:coverage` | 0.9511 | the joint Wald coverage of N-sl |
| `properties[interval_calibration/a1_1_intercept__p_is]:se_ratio` | 0.9652 | the in-sample fit's SE ratio for the node-1 intercept, reported |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:standardized_bias` | 0.1000 | bias equivalence margin, in empirical standard deviations |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 44 | the same bound, in primary replications |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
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
| `margin:type_i_ceiling` | 0.1000 | the rate a size cell must bound |
| `margin:union_model_se_lower` | 0.1000 | SE-ratio screen of a robustness row, lower limit |
| `margin:union_model_se_upper` | 10 | SE-ratio screen of a robustness row, upper limit |

## Limitations

| limit | what it means for use |
| --- | --- |
| binary outcomes, two or three binary nodes | law K has one node of three levels. Other outcome types, competing risks, repeated outcomes, `eliminate=`, clusters and observation weights have exact-law evidence only and read `experimental` |
| the pre-node and survival evidence is at $n$ = 16,000 | at $n$ = 4,000 on law Q the joint Wald coverage was 0.9325 and the SE ratios 0.964 to 1.032 on 2,000 pilot draws, the node-2 intercept's empirical SD 7% above the exact efficient SD. On law V it was 0.927 and 0.968 to 1.012. Each shortfall is a finite-sample term that closes with $n$ |
| the in-sample fit is reported, not gated | P-is under-reads its SE by 3.0 to 3.5% at $n$ = 4,000 against the cross-fitted SE of the same draw, so the in-sample configuration reads `experimental` |
| one adaptive learner on one law | N-sl measures the study Super Learner on law N at $n$ = 4,000. The cross-fitted interval needs nuisance fits that meet the rate condition, which the analyst checks; no row names a learner |
| known projection weights | every fit declares its weight $1 + 0.5 W$ as known. An estimated weight is not measured |

The causal interpretation requires consistency, sequential exchangeability and positivity. The
[identification](../blip-projections.md#identification) section states them.

## Scope of the checks

Measured on binary outcomes over two or three binary nodes (one node of three levels in law K),
with known projection weights 1 + 0.5 W and complete covariates. Other outcome types, competing
risks, repeated outcomes, eliminate=, clusters and observation weights have exact-law evidence
only.

The fixed-learner cells fit the saturated cell-means outcome and the exact main-terms GLM
mechanisms. The cross-fitted interval needs nuisance fits that meet the rate condition, which the
analyst checks. N-sl measured one Super Learner with a CatBoost member on law N at n = 4,000,
which passed.

The in-sample cell-means fit P-is under-reads its SE by 3.0-3.5% at n = 4,000 against the
cross-fitted SE of the same draw, so it is a reporting cell.

The interval evidence of the three-node law Q is at n = 16,000. At n = 4,000, with about 80% of
units retained at node 1, the joint Wald coverage was 0.9325 and the SE ratios 0.964-1.032 on
2,000 draws, the node-2 intercept's empirical SD 7% above the exact efficient SD. The shortfall is
a finite-sample term and closes with n.

The interval evidence is at n = 16,000. At n = 4,000, with about 1,700 units at risk at node 3
over 64 saturated history cells, the joint Wald coverage was 0.927 and the SE ratios 0.968-1.012
on 2,000 draws. The shortfall is a finite-sample variance term of small cells under large inverse
weights, and it closes with n.

Before the standard error change, the first blip intercept at n = 500 covered 0.920 and 0.919 at
five and ten folds. Some longitudinal intervals were wide, including ten-fold always-treat means
with coverage 0.967 and 0.968. The [fold comparison](../../roadmap.md) separates these from the
incremental policy fold effect.

## Reproduction

`tests/canonical/blip_projection/regenerate.py` is the declared run; `--shard i/3` and `--merge`
split it across machines. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/blip_projection/manifest.json)
records the commit, the shards and their machines, the seeds and the artifact hashes.

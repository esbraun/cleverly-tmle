# Sequentially doubly robust longitudinal estimation

**Recorded before** the [few-row correction](../inference.md#leverage-of-a-projection-coefficient)
of the working-model coefficients (X319). A paired probe of the committed draws at both versions
(400 intervals) moves the median standard error of a cell by at most 0.03 percent, moves no point
estimate and changes the coverage of no interval. Rescaling the committed standard error ratios by
that shift leaves every verdict as it is, so the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The recorded run also predates X334. X334 adjusts intervals for differences between means that
share observations or have correlation above .3. Contrast limits, standard errors and coverage can
change. The draws behind every gate that this could turn were refitted, and no verdict changed.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). A paired screen of the first five draws of each
cell at both versions moves each estimate by less than 0.0001 standard errors and a cell's average
standard error by less than 0.01 percent, and changes the coverage of no interval, so the result
stands.

This study validates `SDR`, the sequentially doubly robust estimator of Díaz, Williams, Hoffman
and Schenck (2023), Equation (4) and Section 5.3. The
[sequentially doubly robust estimator](../longitudinal-tmle.md#the-sequentially-doubly-robust-estimator)
section states the estimator, its conditions and its exact-law evidence.

The study pairs each fit with pinned `lmtp` 1.5.4: `cf_sdr` and `theta_dr(is_sdr = TRUE)`. Both
sides read the same shifted values, per-node ratios and fold assignment. The study writes them
beside each replicate, so `lmtp` fits no ratio.

## What was compared

| scenario | law and plans | pairing |
| --- | --- | --- |
| `sdr_end_of_study` | the censored two-node law; `never`, `always` and a dynamic plan | one fold |
| `sdr_end_of_study_crossfit` | the same law and plans at five folds | five folds, identical fold assignment |
| `sdr_survival` | the two-node survival law; the same three plans at horizons 1 and 2 | one fold |
| `sdr_mtp` | a truncated-normal dose at both nodes; `up`, `scale at 2` and `up then history` | one fold, exact |
| `sdr_policy` | a categorical treatment under three known stochastic policies, through four copies of each unit | one fold; `mix` is exact |

| setting | `cleverly` | R `lmtp` |
| --- | --- | --- |
| datasets | 1,000 samples of 2,000 rows per scenario | the identical rows |
| per-node ratio | the generating mechanism, and the oracle binned density of the longitudinal modified-treatment-policy study at a continuous node | the same ratio array, read from the replicate data |
| node regressions | a quasibinomial GLM at the last node and least squares at the earlier node, unclipped | `SL.glm` on the same columns |
| cross-fitting | the training-fold recursion: fold $k$ fits every regression on its training rows | `cf_sdr` on the same folds |
| intervals | pointwise 95% Wald from the influence curve | the same, from `lmtp`'s influence curve |

At five folds the two constructions differ. This package composes each fold's transforms from
that fold's own regressions. `lmtp` stitches each row's later transform from the fold that holds
the row out. The pairing gates (`gates.csv`) therefore hold each scenario to one of two rules.
The `sdr_mtp` rows and `ey_regimen[mix]` are exact pairs, and their largest estimate gap is
3.2e-12. Every other row is a margins pair. All 180 gate rows pass.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| two-node law with monotone censoring, three plans, one fold | `ate_regimen[always vs never]` | difference in mean outcome between the plans "treat at both times" against "treat at neither time" | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0014 to 0.0038 | 0.9470 | 0.9826 | pass |
| two-node law with monotone censoring, three plans, one fold | `ate_regimen[always vs never]` | difference in mean outcome between the plans "treat at both times" against "treat at neither time" | R `lmtp` | -0.0016 to 0.0036 | 0.9470 | 0.9872 | pass |
| two-node law with monotone censoring, three plans, one fold | `ate_regimen[treat then continue if l2 positive vs never]` | difference in mean outcome between the plans "treat, then continue only if L2 is positive" against "treat at neither time" | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.000346 to 0.0049 | 0.9430 | 0.9981 | pass |
| two-node law with monotone censoring, three plans, one fold | `ate_regimen[treat then continue if l2 positive vs never]` | difference in mean outcome between the plans "treat, then continue only if L2 is positive" against "treat at neither time" | R `lmtp` | -0.000724 to 0.0045 | 0.9510 | 1.0046 | pass |
| two-node law with monotone censoring, three plans, one fold | `ey_regimen[always]` | mean outcome under the plan treat at both times | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.000780 to 0.0023 | 0.9450 | 1.0122 | pass |
| two-node law with monotone censoring, three plans, one fold | `ey_regimen[always]` | mean outcome under the plan treat at both times | R `lmtp` | -0.000814 to 0.0022 | 0.9450 | 1.0155 | pass |
| two-node law with monotone censoring, three plans, one fold | `ey_regimen[never]` | mean outcome under the plan treat at neither time | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0025 to 0.0016 | 0.9520 | 0.9909 | pass |
| two-node law with monotone censoring, three plans, one fold | `ey_regimen[never]` | mean outcome under the plan treat at neither time | R `lmtp` | -0.0024 to 0.0017 | 0.9570 | 0.9973 | pass |
| two-node law with monotone censoring, three plans, one fold | `ey_regimen[treat then continue if l2 positive]` | mean outcome under the plan treat, then continue only if L2 is positive | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | 0.000113 to 0.0035 | 0.9400 | 0.9723 | pass |
| two-node law with monotone censoring, three plans, one fold | `ey_regimen[treat then continue if l2 positive]` | mean outcome under the plan treat, then continue only if L2 is positive | R `lmtp` | -0.000117 to 0.0032 | 0.9450 | 0.9795 | pass |
| the same law and plans, five folds | `ate_regimen[always vs never]` | difference in mean outcome between the plans "treat at both times" against "treat at neither time" | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0036 to 0.0017 | 0.9410 | 0.9603 | pass |
| the same law and plans, five folds | `ate_regimen[always vs never]` | difference in mean outcome between the plans "treat at both times" against "treat at neither time" | R `lmtp` | -0.0034 to 0.0019 | 0.9400 | 0.9655 | pass |
| the same law and plans, five folds | `ate_regimen[treat then continue if l2 positive vs never]` | difference in mean outcome between the plans "treat, then continue only if L2 is positive" against "treat at neither time" | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0035 to 0.0020 | 0.9440 | 0.9616 | pass |
| the same law and plans, five folds | `ate_regimen[treat then continue if l2 positive vs never]` | difference in mean outcome between the plans "treat, then continue only if L2 is positive" against "treat at neither time" | R `lmtp` | -0.0034 to 0.0021 | 0.9460 | 0.9681 | pass |
| the same law and plans, five folds | `ey_regimen[always]` | mean outcome under the plan treat at both times | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0016 to 0.0017 | 0.9370 | 0.9435 | pass |
| the same law and plans, five folds | `ey_regimen[always]` | mean outcome under the plan treat at both times | R `lmtp` | -0.0015 to 0.0019 | 0.9360 | 0.9384 | pass |
| the same law and plans, five folds | `ey_regimen[never]` | mean outcome under the plan treat at neither time | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0012 to 0.0031 | 0.9410 | 0.9659 | pass |
| the same law and plans, five folds | `ey_regimen[never]` | mean outcome under the plan treat at neither time | R `lmtp` | -0.0012 to 0.0031 | 0.9410 | 0.9691 | pass |
| the same law and plans, five folds | `ey_regimen[treat then continue if l2 positive]` | mean outcome under the plan treat, then continue only if L2 is positive | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0014 to 0.0019 | 0.9500 | 0.9950 | pass |
| the same law and plans, five folds | `ey_regimen[treat then continue if l2 positive]` | mean outcome under the plan treat, then continue only if L2 is positive | R `lmtp` | -0.0014 to 0.0020 | 0.9480 | 0.9922 | pass |
| two-node law with a truncated-normal dose at both nodes and four plans | `ate_regimen[scale at 2 vs natural]` | difference in mean outcome between the plans "multiply the second dose by 1.25, capped at 5.5" against "leave the observed dose unchanged at both times" | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.000366 to 0.0012 | 0.9550 | 1.0244 | pass |
| two-node law with a truncated-normal dose at both nodes and four plans | `ate_regimen[scale at 2 vs natural]` | difference in mean outcome between the plans "multiply the second dose by 1.25, capped at 5.5" against "leave the observed dose unchanged at both times" | R `lmtp` | -0.000366 to 0.0012 | 0.9550 | 1.0244 | pass |
| two-node law with a truncated-normal dose at both nodes and four plans | `ate_regimen[up then history vs natural]` | difference in mean outcome between the plans "add 0.5 to the first dose, then add 0.5 to the second where the first exceeds 3" against "leave the observed dose unchanged at both times" | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.000532 to 0.000804 | 0.9330 | 1.0041 | pass |
| two-node law with a truncated-normal dose at both nodes and four plans | `ate_regimen[up then history vs natural]` | difference in mean outcome between the plans "add 0.5 to the first dose, then add 0.5 to the second where the first exceeds 3" against "leave the observed dose unchanged at both times" | R `lmtp` | -0.000532 to 0.000804 | 0.9330 | 1.0041 | pass |
| two-node law with a truncated-normal dose at both nodes and four plans | `ate_regimen[up vs natural]` | difference in mean outcome between the plans "add 0.5 to the dose at both times, capped at 5.5" against "leave the observed dose unchanged at both times" | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.000398 to 0.0010 | 0.9420 | 1.0122 | pass |
| two-node law with a truncated-normal dose at both nodes and four plans | `ate_regimen[up vs natural]` | difference in mean outcome between the plans "add 0.5 to the dose at both times, capped at 5.5" against "leave the observed dose unchanged at both times" | R `lmtp` | -0.000398 to 0.0010 | 0.9420 | 1.0122 | pass |
| two-node law with a truncated-normal dose at both nodes and four plans | `ey_regimen[natural]` | mean outcome under the plan leave the observed dose unchanged at both times | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.000841 to 0.000981 | 0.9590 | 0.9974 | pass |
| two-node law with a truncated-normal dose at both nodes and four plans | `ey_regimen[natural]` | mean outcome under the plan leave the observed dose unchanged at both times | R `lmtp` | -0.000841 to 0.000981 | 0.9590 | 0.9974 | pass |
| two-node law with a truncated-normal dose at both nodes and four plans | `ey_regimen[scale at 2]` | mean outcome under the plan multiply the second dose by 1.25, capped at 5.5 | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.000702 to 0.0016 | 0.9530 | 1.0276 | pass |
| two-node law with a truncated-normal dose at both nodes and four plans | `ey_regimen[scale at 2]` | mean outcome under the plan multiply the second dose by 1.25, capped at 5.5 | R `lmtp` | -0.000702 to 0.0016 | 0.9530 | 1.0276 | pass |
| two-node law with a truncated-normal dose at both nodes and four plans | `ey_regimen[up then history]` | mean outcome under the plan add 0.5 to the first dose, then add 0.5 to the second where the first exceeds 3 | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.000903 to 0.0013 | 0.9560 | 1.0219 | pass |
| two-node law with a truncated-normal dose at both nodes and four plans | `ey_regimen[up then history]` | mean outcome under the plan add 0.5 to the first dose, then add 0.5 to the second where the first exceeds 3 | R `lmtp` | -0.000903 to 0.0013 | 0.9550 | 1.0219 | pass |
| two-node law with a truncated-normal dose at both nodes and four plans | `ey_regimen[up]` | mean outcome under the plan add 0.5 to the dose at both times, capped at 5.5 | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.000755 to 0.0015 | 0.9590 | 1.0258 | pass |
| two-node law with a truncated-normal dose at both nodes and four plans | `ey_regimen[up]` | mean outcome under the plan add 0.5 to the dose at both times, capped at 5.5 | R `lmtp` | -0.000755 to 0.0015 | 0.9600 | 1.0258 | pass |
| the three-level law with the plans low, mix and taper | `ate_regimen[mix vs low]` | difference in mean outcome between the plans "draw each arm from a known policy at both times" against "assign the low arm at both times" | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0025 to 0.0032 | 0.9360 | 0.9815 | pass |
| the three-level law with the plans low, mix and taper | `ate_regimen[mix vs low]` | difference in mean outcome between the plans "draw each arm from a known policy at both times" against "assign the low arm at both times" | R `lmtp` | -0.0025 to 0.0033 | 0.9410 | 0.9923 | pass |
| the three-level law with the plans low, mix and taper | `ate_regimen[taper vs low]` | difference in mean outcome between the plans "assign the high arm first, then draw from a known policy" against "assign the low arm at both times" | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0037 to 0.0031 | 0.9420 | 0.9809 | pass |
| the three-level law with the plans low, mix and taper | `ate_regimen[taper vs low]` | difference in mean outcome between the plans "assign the high arm first, then draw from a known policy" against "assign the low arm at both times" | R `lmtp` | -0.0034 to 0.0035 | 0.9510 | 0.9926 | pass |
| the three-level law with the plans low, mix and taper | `ey_regimen[low]` | mean outcome under the plan assign the low arm at both times | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0035 to 0.0020 | 0.9370 | 0.9868 | pass |
| the three-level law with the plans low, mix and taper | `ey_regimen[low]` | mean outcome under the plan assign the low arm at both times | R `lmtp` | -0.0037 to 0.0020 | 0.9370 | 0.9948 | pass |
| the three-level law with the plans low, mix and taper | `ey_regimen[mix]` | mean outcome under the plan draw each arm from a known policy at both times | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0016 to 0.000747 | 0.9530 | 1.0011 | pass |
| the three-level law with the plans low, mix and taper | `ey_regimen[mix]` | mean outcome under the plan draw each arm from a known policy at both times | R `lmtp` | -0.0016 to 0.000747 | 0.9530 | 1.0011 | pass |
| the three-level law with the plans low, mix and taper | `ey_regimen[taper]` | mean outcome under the plan assign the high arm first, then draw from a known policy | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0030 to 0.000884 | 0.9540 | 0.9944 | pass |
| the three-level law with the plans low, mix and taper | `ey_regimen[taper]` | mean outcome under the plan assign the high arm first, then draw from a known policy | R `lmtp` | -0.0027 to 0.0011 | 0.9520 | 1.0043 | pass |
| censored survival law, risks at horizons 1 and 2, one fold | `ate_regimen[always vs never @ t=1]` | difference in cumulative risk between the plans "treat at both times" against "treat at neither time" at horizon t = 1 | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0012 to 0.0019 | 0.9580 | 1.0086 | pass |
| censored survival law, risks at horizons 1 and 2, one fold | `ate_regimen[always vs never @ t=1]` | difference in cumulative risk between the plans "treat at both times" against "treat at neither time" at horizon t = 1 | R `lmtp` | -0.0012 to 0.0019 | 0.9580 | 1.0078 | pass |
| censored survival law, risks at horizons 1 and 2, one fold | `ate_regimen[always vs never @ t=2]` | difference in cumulative risk between the plans "treat at both times" against "treat at neither time" at horizon t = 2 | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0013 to 0.0035 | 0.9410 | 0.9714 | pass |
| censored survival law, risks at horizons 1 and 2, one fold | `ate_regimen[always vs never @ t=2]` | difference in cumulative risk between the plans "treat at both times" against "treat at neither time" at horizon t = 2 | R `lmtp` | -0.0012 to 0.0035 | 0.9450 | 0.9817 | pass |
| censored survival law, risks at horizons 1 and 2, one fold | `ate_regimen[treat then continue if l2 positive vs never @ t=2]` | difference in cumulative risk between the plans "treat, then continue only if L2 is positive" against "treat at neither time" at horizon t = 2 | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0012 to 0.0036 | 0.9470 | 0.9799 | pass |
| censored survival law, risks at horizons 1 and 2, one fold | `ate_regimen[treat then continue if l2 positive vs never @ t=2]` | difference in cumulative risk between the plans "treat, then continue only if L2 is positive" against "treat at neither time" at horizon t = 2 | R `lmtp` | -0.0011 to 0.0037 | 0.9470 | 0.9910 | pass |
| censored survival law, risks at horizons 1 and 2, one fold | `risk_regimen[always @ t=1]` | cumulative risk under the plan treat at both times at horizon t = 1 | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0013 to 0.000623 | 0.9510 | 1.0081 | pass |
| censored survival law, risks at horizons 1 and 2, one fold | `risk_regimen[always @ t=1]` | cumulative risk under the plan treat at both times at horizon t = 1 | R `lmtp` | -0.0013 to 0.000617 | 0.9520 | 1.0099 | pass |
| censored survival law, risks at horizons 1 and 2, one fold | `risk_regimen[always @ t=2]` | cumulative risk under the plan treat at both times at horizon t = 2 | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.000840 to 0.0021 | 0.9440 | 0.9797 | pass |
| censored survival law, risks at horizons 1 and 2, one fold | `risk_regimen[always @ t=2]` | cumulative risk under the plan treat at both times at horizon t = 2 | R `lmtp` | -0.000805 to 0.0021 | 0.9480 | 0.9830 | pass |
| censored survival law, risks at horizons 1 and 2, one fold | `risk_regimen[never @ t=1]` | cumulative risk under the plan treat at neither time at horizon t = 1 | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0020 to 0.000503 | 0.9490 | 1.0029 | pass |
| censored survival law, risks at horizons 1 and 2, one fold | `risk_regimen[never @ t=1]` | cumulative risk under the plan treat at neither time at horizon t = 1 | R `lmtp` | -0.0020 to 0.000509 | 0.9470 | 1.0023 | pass |
| censored survival law, risks at horizons 1 and 2, one fold | `risk_regimen[never @ t=2]` | cumulative risk under the plan treat at neither time at horizon t = 2 | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.0024 to 0.0014 | 0.9470 | 0.9780 | pass |
| censored survival law, risks at horizons 1 and 2, one fold | `risk_regimen[never @ t=2]` | cumulative risk under the plan treat at neither time at horizon t = 2 | R `lmtp` | -0.0024 to 0.0014 | 0.9480 | 0.9945 | pass |
| censored survival law, risks at horizons 1 and 2, one fold | `risk_regimen[treat then continue if l2 positive @ t=2]` | cumulative risk under the plan treat, then continue only if L2 is positive at horizon t = 2 | `cleverly` sequentially doubly robust (SDR) longitudinal estimator | -0.000754 to 0.0022 | 0.9520 | 1.0169 | pass |
| censored survival law, risks at horizons 1 and 2, one fold | `risk_regimen[treat then continue if l2 positive @ t=2]` | cumulative risk under the plan treat, then continue only if L2 is positive at horizon t = 2 | R `lmtp` | -0.000714 to 0.0022 | 0.9510 | 1.0210 | pass |
<!-- /generated -->

## Agreement with the canonical implementation

<!-- generated: agreement -->
Comparator-backed: a paired comparison with `lmtp` on the same samples. Each row reports estimate equivalence within the declared margin, the RMSE ratio and the coverage difference, and names its comparison kind.

| law | estimand | what was compared | paired difference | share of margin used | RMSE ratio bound | coverage difference | comparison kind | calibration resolution | result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| two-node law with monotone censoring, three plans, one fold | `ate_regimen[always vs never]` | difference in mean outcome between the plans "treat at both times" against "treat at neither time" | 0.000180 | 0.0379 | 1.0077 | 0 | matching implementation | 0.0047 vs 0.0500 | equivalent |
| two-node law with monotone censoring, three plans, one fold | `ate_regimen[treat then continue if l2 positive vs never]` | difference in mean outcome between the plans "treat, then continue only if L2 is positive" against "treat at neither time" | 0.000396 | 0.0829 | 1.0160 | -0.0080 | matching implementation | 0.0148 vs 0.0500 | equivalent |
| two-node law with monotone censoring, three plans, one fold | `ey_regimen[always]` | mean outcome under the plan treat at both times | 0.000036 | 0.0129 | 1.0085 | 0 | matching implementation | 0.0114 vs 0.0500 | equivalent |
| two-node law with monotone censoring, three plans, one fold | `ey_regimen[never]` | mean outcome under the plan treat at neither time | -0.000144 | 0.0380 | 1.0093 | -0.0050 | matching implementation | 0.0050 vs 0.0500 | equivalent |
| two-node law with monotone censoring, three plans, one fold | `ey_regimen[treat then continue if l2 positive]` | mean outcome under the plan treat, then continue only if L2 is positive | 0.000252 | 0.0816 | 1.0252 | -0.0050 | matching implementation | 0.0102 vs 0.0500 | equivalent |
| the same law and plans, five folds | `ate_regimen[always vs never]` | difference in mean outcome between the plans "treat at both times" against "treat at neither time" | -0.000219 | 0.0447 | 1.0164 | 0.0010 | different estimator | 0.0067 vs 0.0500 | equivalent |
| the same law and plans, five folds | `ate_regimen[treat then continue if l2 positive vs never]` | difference in mean outcome between the plans "treat, then continue only if L2 is positive" against "treat at neither time" | -0.000092 | 0.0183 | 1.0208 | -0.0020 | different estimator | 0.0070 vs 0.0500 | equivalent |
| the same law and plans, five folds | `ey_regimen[always]` | mean outcome under the plan treat at both times | -0.000165 | 0.0544 | 1.0052 | 0.0010 | different estimator | 0.0070 vs 0.0500 | equivalent |
| the same law and plans, five folds | `ey_regimen[never]` | mean outcome under the plan treat at neither time | 0.000054 | 0.0138 | 1.0126 | 0 | different estimator | 0.0056 vs 0.0500 | equivalent |
| the same law and plans, five folds | `ey_regimen[treat then continue if l2 positive]` | mean outcome under the plan treat, then continue only if L2 is positive | -0.000038 | 0.0123 | 1.0191 | 0.0020 | different estimator | 0.0140 vs 0.0500 | equivalent |
| two-node law with a truncated-normal dose at both nodes and four plans | `ate_regimen[scale at 2 vs natural]` | difference in mean outcome between the plans "multiply the second dose by 1.25, capped at 5.5" against "leave the observed dose unchanged at both times" | -1.029e-16 | 7.301e-14 | 1.0000 | 0 | matching implementation | 3.531e-14 vs 0.0500 | equivalent |
| two-node law with a truncated-normal dose at both nodes and four plans | `ate_regimen[up then history vs natural]` | difference in mean outcome between the plans "add 0.5 to the first dose, then add 0.5 to the second where the first exceeds 3" against "leave the observed dose unchanged at both times" | -1.191e-16 | 9.697e-14 | 1.0000 | 0 | matching implementation | 3.531e-14 vs 0.0500 | equivalent |
| two-node law with a truncated-normal dose at both nodes and four plans | `ate_regimen[up vs natural]` | difference in mean outcome between the plans "add 0.5 to the dose at both times, capped at 5.5" against "leave the observed dose unchanged at both times" | -8.447e-17 | 6.506e-14 | 1.0000 | 0 | matching implementation | 2.554e-14 vs 0.0500 | equivalent |
| two-node law with a truncated-normal dose at both nodes and four plans | `ey_regimen[natural]` | mean outcome under the plan leave the observed dose unchanged at both times | 0 | 0 | 1 | 0 | matching implementation | 3.331e-16 vs 0.0500 | equivalent |
| two-node law with a truncated-normal dose at both nodes and four plans | `ey_regimen[scale at 2]` | mean outcome under the plan multiply the second dose by 1.25, capped at 5.5 | -9.270e-17 | 4.301e-14 | 1.0000 | 0 | matching implementation | 2.021e-14 vs 0.0500 | equivalent |
| two-node law with a truncated-normal dose at both nodes and four plans | `ey_regimen[up then history]` | mean outcome under the plan add 0.5 to the first dose, then add 0.5 to the second where the first exceeds 3 | -1.200e-16 | 5.890e-14 | 1.0000 | 0.0010 | matching implementation | 1.532e-14 vs 0.0500 | equivalent |
| two-node law with a truncated-normal dose at both nodes and four plans | `ey_regimen[up]` | mean outcome under the plan add 0.5 to the dose at both times, capped at 5.5 | -7.822e-17 | 3.757e-14 | 1.0000 | -0.0010 | matching implementation | 1.643e-14 vs 0.0500 | equivalent |
| the three-level law with the plans low, mix and taper | `ate_regimen[mix vs low]` | difference in mean outcome between the plans "draw each arm from a known policy at both times" against "assign the low arm at both times" | -0.000080 | 0.0152 | 0.9893 | -0.0050 | matching implementation | 0.0182 vs 0.0500 | equivalent |
| the three-level law with the plans low, mix and taper | `ate_regimen[taper vs low]` | difference in mean outcome between the plans "assign the high arm first, then draw from a known policy" against "assign the low arm at both times" | -0.000324 | 0.0515 | 0.9955 | -0.0090 | matching implementation | 0.0164 vs 0.0500 | equivalent |
| the three-level law with the plans low, mix and taper | `ey_regimen[low]` | mean outcome under the plan assign the low arm at both times | 0.000080 | 0.0155 | 0.9763 | 0 | matching implementation | 0.0194 vs 0.0500 | equivalent |
| the three-level law with the plans low, mix and taper | `ey_regimen[mix]` | mean outcome under the plan draw each arm from a known policy at both times | -1.272e-13 | 5.993e-11 | 1.0000 | 0 | matching implementation | 6.405e-11 vs 0.0500 | equivalent |
| the three-level law with the plans low, mix and taper | `ey_regimen[taper]` | mean outcome under the plan assign the high arm first, then draw from a known policy | -0.000244 | 0.0693 | 1.0243 | 0.0020 | matching implementation | 0.0150 vs 0.0500 | equivalent |
| censored survival law, risks at horizons 1 and 2, one fold | `ate_regimen[always vs never @ t=1]` | difference in cumulative risk between the plans "treat at both times" against "treat at neither time" at horizon t = 1 | 0.000010 | 0.0034 | 1.0004 | 0 | matching implementation | 0.0013 vs 0.0500 | equivalent |
| censored survival law, risks at horizons 1 and 2, one fold | `ate_regimen[always vs never @ t=2]` | difference in cumulative risk between the plans "treat at both times" against "treat at neither time" at horizon t = 2 | -0.000046 | 0.0104 | 1.0135 | -0.0040 | matching implementation | 0.0053 vs 0.0500 | equivalent |
| censored survival law, risks at horizons 1 and 2, one fold | `ate_regimen[treat then continue if l2 positive vs never @ t=2]` | difference in cumulative risk between the plans "treat, then continue only if L2 is positive" against "treat at neither time" at horizon t = 2 | -0.000051 | 0.0114 | 1.0151 | 0 | matching implementation | 0.0054 vs 0.0500 | equivalent |
| censored survival law, risks at horizons 1 and 2, one fold | `risk_regimen[always @ t=1]` | cumulative risk under the plan treat at both times at horizon t = 1 | 0.000005 | 0.0027 | 1.0033 | -0.0010 | matching implementation | 0.0049 vs 0.0500 | equivalent |
| censored survival law, risks at horizons 1 and 2, one fold | `risk_regimen[always @ t=2]` | cumulative risk under the plan treat at both times at horizon t = 2 | -0.000030 | 0.0112 | 1.0060 | -0.0040 | matching implementation | 0.0028 vs 0.0500 | equivalent |
| censored survival law, risks at horizons 1 and 2, one fold | `risk_regimen[never @ t=1]` | cumulative risk under the plan treat at neither time at horizon t = 1 | -0.000005 | 0.0021 | 1.0011 | 0.0020 | matching implementation | 0.0019 vs 0.0500 | equivalent |
| censored survival law, risks at horizons 1 and 2, one fold | `risk_regimen[never @ t=2]` | cumulative risk under the plan treat at neither time at horizon t = 2 | 0.000016 | 0.0045 | 1.0208 | -0.0010 | matching implementation | 0.0066 vs 0.0500 | equivalent |
| censored survival law, risks at horizons 1 and 2, one fold | `risk_regimen[treat then continue if l2 positive @ t=2]` | cumulative risk under the plan treat, then continue only if L2 is positive at horizon t = 2 | -0.000035 | 0.0129 | 1.0091 | 0.0010 | matching implementation | 0.0115 vs 0.0500 | equivalent |
<!-- /generated -->

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `clustered_calibration` | `clusters_200__known_ratio` | positive | contrast of always against never, 200 clusters of 10 rows: grouped folds, the known ratio and GLM outcome regressions | SE ratio and coverage intervals both inside their calibration bands | SE ratio 0.9699 to 1.0249, coverage 0.9348 to 0.9536 | pass |
| `clustered_calibration` | `clusters_200__noise_control` | control | contrast of always against never, 200 clusters of 10 rows: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | SE ratio 0.6845 to 0.7254, coverage 0.8075 to 0.8388 | pass |
| `clustered_calibration` | `clusters_200__shrunken_se_control` | control | contrast of always against never, 200 clusters of 10 rows: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | SE ratio 0.6777 to 0.7172, coverage 0.8067 to 0.8380 | pass |
| `clustered_calibration` | `clusters_20__known_ratio` | positive | contrast of always against never, 20 clusters of 100 rows: grouped folds, the known ratio and GLM outcome regressions | SE ratio and coverage intervals both inside their calibration bands | SE ratio 0.9511 to 1.0091, coverage 0.9375 to 0.9559 | pass |
| `clustered_calibration` | `clusters_20__noise_control` | control | contrast of always against never, 20 clusters of 100 rows: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | SE ratio 0.6950 to 0.7389, coverage 0.8204 to 0.8508 | pass |
| `clustered_calibration` | `clusters_20__shrunken_se_control` | control | contrast of always against never, 20 clusters of 100 rows: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | SE ratio 0.6660 to 0.7063, coverage 0.7969 to 0.8289 | pass |
| `construction_diagnostic` | `estimated_flexible_mechanism` | diagnostic | the shipped construction with a tree mechanism estimated in each fold, under the default bounds (0.01, 1) | reported only | bias -0.0034 to 0.0015, coverage 0.9742, SE ratio 1.0441 | reported |
| `construction_diagnostic` | `stitched_cross_fit` | diagnostic | the stitched construction: each row's node 2 transform comes from the fold that holds it out, and node 1 regresses the stitched transforms | reported only | bias -0.0029 to 0.0013, coverage 0.9483, SE ratio 0.9859 | reported |
| `crossfit_overfitting` | `cross_fitted_sdr` | positive | five-fold SDR with fully grown outcome trees and the known mechanism | SE ratio clears the overfitting floor and stays inside the sanity band | SE ratio 0.9739 to 1.0132 | pass |
| `crossfit_overfitting` | `in_sample_control` | control | the same flexible learner fitted in sample, with no cross-fitting | SE ratio must fall below the overfitting ceiling | SE ratio 0.3477 to 0.3622 | pass |
| `interval_calibration` | `competing_h2__correctly_specified` | positive | difference of always and never in the death incidence at t = 2: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9348 to 0.9536, SE ratio 0.9617 to 1.0199, empirical efficiency ratio 1.0135 to 1.0732, reported efficiency ratio 1.0297 to 1.0359 | pass |
| `interval_calibration` | `competing_h2__noise_control` | control | difference of always and never in the death incidence at t = 2: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8235 to 0.8537, SE ratio 0.7040 to 0.7453, empirical efficiency ratio 1.3863 to 1.4659, reported efficiency ratio 1.0297 to 1.0360 | pass |
| `interval_calibration` | `competing_h2__shrunken_se_control` | control | difference of always and never in the death incidence at t = 2: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8059 to 0.8373, SE ratio 0.6736 to 0.7140, empirical efficiency ratio 1.0129 to 1.0727, reported efficiency ratio 0.7207 to 0.7252 | pass |
| `interval_calibration` | `dynamic__correctly_specified` | positive | dynamic plan: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9423 to 0.9601, SE ratio 0.9806 to 1.0394, empirical efficiency ratio 0.9686 to 1.0263, reported efficiency ratio 1.0049 to 1.0077 | pass |
| `interval_calibration` | `dynamic__noise_control` | control | dynamic plan: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8217 to 0.8520, SE ratio 0.6934 to 0.7357, empirical efficiency ratio 1.3679 to 1.4513, reported efficiency ratio 1.0049 to 1.0077 | pass |
| `interval_calibration` | `dynamic__shrunken_se_control` | control | dynamic plan: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8139 to 0.8448, SE ratio 0.6863 to 0.7281, empirical efficiency ratio 0.9675 to 1.0261, reported efficiency ratio 0.7034 to 0.7054 | pass |
| `interval_calibration` | `msm_identity__correctly_specified` | positive | the duration coefficient of the identity-link working model: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9350 to 0.9539, SE ratio 0.9683 to 1.0276, empirical efficiency ratio 0.9923 to 1.0523, reported efficiency ratio 1.0170 to 1.0217 | pass |
| `interval_calibration` | `msm_identity__noise_control` | control | the duration coefficient of the identity-link working model: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8245 to 0.8546, SE ratio 0.6990 to 0.7413, empirical efficiency ratio 1.3757 to 1.4584, reported efficiency ratio 1.0171 to 1.0218 | pass |
| `interval_calibration` | `msm_identity__shrunken_se_control` | control | the duration coefficient of the identity-link working model: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8150 to 0.8457, SE ratio 0.6777 to 0.7196, empirical efficiency ratio 0.9919 to 1.0527, reported efficiency ratio 0.7119 to 0.7152 | pass |
| `interval_calibration` | `msm_logit__correctly_specified` | positive | the duration coefficient of the logit-link working model: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9391 to 0.9573, SE ratio 0.9694 to 1.0297, empirical efficiency ratio 1.0016 to 1.0636, reported efficiency ratio 1.0286 to 1.0329 | pass |
| `interval_calibration` | `msm_logit__noise_control` | control | the duration coefficient of the logit-link working model: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8230 to 0.8532, SE ratio 0.6952 to 0.7378, empirical efficiency ratio 1.3971 to 1.4827, reported efficiency ratio 1.0286 to 1.0330 | pass |
| `interval_calibration` | `msm_logit__shrunken_se_control` | control | the duration coefficient of the logit-link working model: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8170 to 0.8477, SE ratio 0.6787 to 0.7203, empirical efficiency ratio 1.0021 to 1.0634, reported efficiency ratio 0.7201 to 0.7230 | pass |
| `interval_calibration` | `mtp_up__correctly_specified` | positive | the shift up at both nodes against the natural course, continuous dose: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9359 to 0.9546, SE ratio 0.9645 to 1.0209, empirical efficiency ratio 0.9928 to 1.0502, reported efficiency ratio 1.0101 to 1.0160 | pass |
| `interval_calibration` | `mtp_up__noise_control` | control | the shift up at both nodes against the natural course, continuous dose: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8279 to 0.8578, SE ratio 0.6942 to 0.7366, empirical efficiency ratio 1.3754 to 1.4591, reported efficiency ratio 1.0100 to 1.0161 | pass |
| `interval_calibration` | `mtp_up__shrunken_se_control` | control | the shift up at both nodes against the natural course, continuous dose: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8054 to 0.8368, SE ratio 0.6747 to 0.7149, empirical efficiency ratio 0.9922 to 1.0512, reported efficiency ratio 0.7070 to 0.7113 | pass |
| `interval_calibration` | `policy_mix__correctly_specified` | positive | contrast of the known policy mix against low, three-level law: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9451 to 0.9623, SE ratio 0.9921 to 1.0521, empirical efficiency ratio 0.9617 to 1.0194, reported efficiency ratio 1.0098 to 1.0131 | pass |
| `interval_calibration` | `policy_mix__noise_control` | control | contrast of the known policy mix against low, three-level law: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8219 to 0.8522, SE ratio 0.6949 to 0.7358, empirical efficiency ratio 1.3750 to 1.4555, reported efficiency ratio 1.0098 to 1.0131 | pass |
| `interval_calibration` | `policy_mix__shrunken_se_control` | control | contrast of the known policy mix against low, three-level law: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8230 to 0.8532, SE ratio 0.6945 to 0.7363, empirical efficiency ratio 0.9619 to 1.0193, reported efficiency ratio 0.7069 to 0.7092 | pass |
| `interval_calibration` | `static__correctly_specified` | positive | static plan: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9369 to 0.9555, SE ratio 0.9637 to 1.0208, empirical efficiency ratio 1.0005 to 1.0589, reported efficiency ratio 1.0189 to 1.0233 | pass |
| `interval_calibration` | `static__noise_control` | control | static plan: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8227 to 0.8530, SE ratio 0.6903 to 0.7336, empirical efficiency ratio 1.3921 to 1.4787, reported efficiency ratio 1.0189 to 1.0233 | pass |
| `interval_calibration` | `static__shrunken_se_control` | control | static plan: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8077 to 0.8390, SE ratio 0.6742 to 0.7144, empirical efficiency ratio 1.0011 to 1.0598, reported efficiency ratio 0.7132 to 0.7163 | pass |
| `interval_calibration` | `survival_h2__correctly_specified` | positive | difference of always and never in the risk at t = 2, survival law: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9481 to 0.9648, SE ratio 0.9772 to 1.0353, empirical efficiency ratio 1.0022 to 1.0608, reported efficiency ratio 1.0342 to 1.0402 | pass |
| `interval_calibration` | `survival_h2__noise_control` | control | difference of always and never in the risk at t = 2, survival law: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8178 to 0.8484, SE ratio 0.7041 to 0.7451, empirical efficiency ratio 1.3925 to 1.4726, reported efficiency ratio 1.0340 to 1.0401 | pass |
| `interval_calibration` | `survival_h2__shrunken_se_control` | control | difference of always and never in the risk at t = 2, survival law: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8095 to 0.8407, SE ratio 0.6847 to 0.7251, empirical efficiency ratio 1.0021 to 1.0603, reported efficiency ratio 0.7239 to 0.7281 | pass |
| `power` | `static__alternative` | positive | static plan: the same test applied to a law with a real effect | rejection lower bound clears the minimum power | rejection 0.9637, 0.9431 to 0.9786 | pass |
| `root_n_and_efficiency` | `static__n_1000` | positive | static plan: bias, coverage and SE calibration at n = 1,000 | bias inside the margin, coverage clears the floor, SE ratio inside the band | bias -0.000706, coverage 0.9369 to 0.9766, SE ratio 1.0228 | pass |
| `root_n_and_efficiency` | `static__n_2000` | positive | static plan: bias, coverage and SE calibration at n = 2,000 | bias inside the margin, coverage clears the floor, SE ratio inside the sanity band | bias -0.000667, coverage 0.9265 to 0.9699, SE ratio 0.9922 | pass |
| `root_n_and_efficiency` | `static__n_8000` | positive | static plan: bias, coverage and SE calibration at n = 8,000 | bias inside the margin, coverage clears the floor, SE ratio inside the sanity band | bias 0.0011, coverage 0.9265 to 0.9699, SE ratio 1.0002 | pass |
| `root_n_rate` | `static__empirical_sd` | positive | static plan: log empirical spread of the estimates regressed on log n across three sizes | slope interval inside the root-n band and excluding -1/4 | slope -0.5565 to -0.4633 | pass |
| `root_n_rate` | `static__reported_se` | positive | static plan: the same regression applied to the mean reported standard error | slope interval inside the root-n band and excluding -1/4 | slope -0.5221 to -0.5150 | pass |
| `sdr_tmle_agreement` | `static` | diagnostic | the absolute difference of SDR and LTMLE over the SE of SDR, for always against never, on the calibration draws | reported only | mean absolute difference / SE 0.0087 | reported |
| `sequential_double_robustness` | `P_A__n_2000` | positive | both outcome regressions are correct and both mechanisms are wrong, at n = 2,000 | absolute bias + 2 MCSE at n = 8,000 below 0.01 and below its value at n = 2,000, SE ratio inside the union-model band | absolute bias + 2 MCSE 0.0069, SE ratio 0.7200, coverage 0.8440 | pass |
| `sequential_double_robustness` | `P_A__n_8000` | positive | both outcome regressions are correct and both mechanisms are wrong, at n = 8,000 | absolute bias + 2 MCSE at n = 8,000 below 0.01 and below its value at n = 2,000, SE ratio inside the union-model band | absolute bias + 2 MCSE 0.0023, SE ratio 0.7498, coverage 0.8720 | pass |
| `sequential_double_robustness` | `P_B__n_2000` | positive | node 1 outcome regression wrong, node 2 mechanism wrong, at n = 2,000 | absolute bias + 2 MCSE at n = 8,000 below 0.01 and below its value at n = 2,000, SE ratio inside the union-model band | absolute bias + 2 MCSE 0.0073, SE ratio 0.6910, coverage 0.8240 | pass |
| `sequential_double_robustness` | `P_B__n_8000` | positive | node 1 outcome regression wrong, node 2 mechanism wrong, at n = 8,000 | absolute bias + 2 MCSE at n = 8,000 below 0.01 and below its value at n = 2,000, SE ratio inside the union-model band | absolute bias + 2 MCSE 0.0023, SE ratio 0.6722, coverage 0.8250 | pass |
| `sequential_double_robustness` | `P_C__n_2000` | positive | both mechanisms are correct and both outcome regressions are wrong, at n = 2,000 | bias inside the margin, SE ratio inside the union-model band; coverage clears the floor, a reporting clause because n is below twice the tail size of the contrast | bias -0.0064 to 0.0074, margin 0.0210, coverage 0.9180 to 0.9577, SE ratio 0.9868 | pass |
| `sequential_double_robustness` | `P_C__n_4800` | positive | both mechanisms are correct and both outcome regressions are wrong, at n = 4,800 | bias inside the margin, SE ratio inside the union-model band, coverage clears the floor | bias -0.0049 to 0.0019, margin 0.0131, coverage 0.9385 to 0.9662, SE ratio 1.0203 | pass |
| `sequential_double_robustness` | `P_C__n_8000` | positive | both mechanisms are correct and both outcome regressions are wrong, at n = 8,000 | bias inside the margin, SE ratio inside the union-model band, coverage clears the floor | bias -0.0014 to 0.0053, margin 0.0103, coverage 0.9318 to 0.9677, SE ratio 1.0106 | pass |
| `sequential_double_robustness` | `P_D__n_2000` | positive | node 1 mechanism wrong, node 2 outcome regression wrong, the pattern LTMLE misses, at n = 2,000 | absolute bias + 2 MCSE at n = 8,000 below 0.01 and below its value at n = 2,000, SE ratio inside the union-model band | absolute bias + 2 MCSE 0.0083, SE ratio 0.6023, coverage 0.7670 | pass |
| `sequential_double_robustness` | `P_D__n_8000` | positive | node 1 mechanism wrong, node 2 outcome regression wrong, the pattern LTMLE misses, at n = 8,000 | absolute bias + 2 MCSE at n = 8,000 below 0.01 and below its value at n = 2,000, SE ratio inside the union-model band | absolute bias + 2 MCSE 0.0036, SE ratio 0.5927, coverage 0.7640 | pass |
| `sequential_double_robustness` | `both_correct__n_2000` | positive | every outcome regression and mechanism is correct, at n = 2,000 | bias inside the margin, SE ratio inside the union-model band; coverage clears the floor, a reporting clause because n is below twice the tail size of the contrast | bias 0.000011 to 0.0112, margin 0.0172, coverage 0.8875 to 0.9344, SE ratio 0.9459 | **fail** |
| `sequential_double_robustness` | `both_correct__n_4800` | positive | every outcome regression and mechanism is correct, at n = 4,800 | bias inside the margin, SE ratio inside the union-model band, coverage clears the floor | bias -0.0037 to 0.0016, margin 0.0102, coverage 0.9133 to 0.9466, SE ratio 0.9884 | pass |
| `sequential_double_robustness` | `both_correct__n_8000` | positive | every outcome regression and mechanism is correct, at n = 8,000 | bias inside the margin, SE ratio inside the union-model band, coverage clears the floor | bias -0.0018 to 0.0033, margin 0.0077, coverage 0.9307 to 0.9669, SE ratio 0.9994 | pass |
| `sequential_double_robustness` | `ltmle_P_D_control` | control | LTMLE in pattern P_D, where its recursion needs the node 2 outcome regression | bias interval at least 3 empirical standard deviations from zero, SE ratio inside the union-model band | bias 0.2158 to 0.2235, empirical SD 0.0468, SE ratio 1.0199 | pass |
| `sequential_double_robustness` | `node2_both_wrong_control` | control | SDR with the outcome regression and the mechanism both wrong at node 2 | bias interval at least 3 empirical standard deviations from zero, SE ratio inside the union-model band | bias 0.2158 to 0.2233, empirical SD 0.0456, SE ratio 1.0690 | pass |
| `simultaneous_coverage` | `six_regimens__identity_scale_control` | scale_control | the six regimen means and five contrasts of the two-node law: the same band on the identity scale at the band's own critical value | the 99% lower bound of the paired coverage gain of the band over this row is at least 0.0001 | joint coverage 0.9272 to 0.9384 | pass |
| `simultaneous_coverage` | `six_regimens__pointwise_joint_control` | control | the six regimen means and five contrasts of the two-node law: the pointwise 95% intervals of the same fits, read jointly | joint coverage upper endpoint must fall below the nominal rate | joint coverage 0.7028 to 0.7229 | pass |
| `simultaneous_coverage` | `six_regimens__rademacher_band_reporting` | diagnostic | the six regimen means and five contrasts of the two-node law: the band on the logit and atanh scales with the Rademacher multiplier at 10,000 draws | none. The row is a diagnostic and states no verdict | joint coverage 0.9354 to 0.9459 | reported |
| `simultaneous_coverage` | `six_regimens__refused_band` | diagnostic | the six regimen means and five contrasts of the two-node law: per replication, whether the fit refused the declared band because an estimate sat on its range boundary; its coverage column is the share of fits refused | none. The row is a diagnostic and states no verdict | joint coverage 0 to 0.000390 | reported |
| `simultaneous_coverage` | `six_regimens__shipped_band_reporting` | diagnostic | the six regimen means and five contrasts of the two-node law: the default band before band-finite-sample: identity scale, Rademacher multiplier, 2,000 draws | none. The row is a diagnostic and states no verdict | joint coverage 0.9255 to 0.9368 | reported |
| `simultaneous_coverage` | `six_regimens__simultaneous_band` | positive | the six regimen means and five contrasts of the two-node law: the max-t band with each regimen mean on its logit scale and each contrast on its atanh scale, at the Mammen multiplier critical value from 10,000 draws; a band the fit refuses for an estimate on its range boundary counts as not covering | joint coverage interval inside the calibration coverage band | joint coverage 0.9366 to 0.9470 | pass |
| `type_i_error` | `static__sharp_null` | positive | static plan: a confounded law whose true contrast is exactly zero | one-sided rejection bound stays under the declared type-I ceiling | rejection 0.0600, 0.0404 to 0.0850 | pass |
| `weighted_calibration` | `selection_weighted__correctly_specified` | positive | contrast of always against never on the selected law, with weights: every nuisance is correct; no efficiency ratio is claimed (RM18-fixed-weights) | SE ratio and coverage intervals both inside their calibration bands, reporting clauses because n is below twice the tail size of the contrast | SE ratio 0.9681 to 1.0272, coverage 0.9310 to 0.9504 | pass |
| `weighted_calibration` | `selection_weighted__noise_control` | control | contrast of always against never on the selected law, with weights: one efficiency-bound unit of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | SE ratio 0.6900 to 0.7323, coverage 0.8093 to 0.8404 | pass |
| `weighted_calibration` | `selection_weighted__shrunken_se_control` | control | contrast of always against never on the selected law, with weights: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | SE ratio 0.6777 to 0.7180, coverage 0.8038 to 0.8354 | pass |
| `weighted_calibration` | `selection_weighted_n2400__correctly_specified` | positive | contrast of always against never on the selected law, with weights, at n = 2,400: every nuisance is correct; no efficiency ratio is claimed (RM18-fixed-weights) | SE ratio and coverage intervals both inside their calibration bands | SE ratio 0.9614 to 1.0113, coverage 0.9325 to 0.9489 | pass |
| `weighted_calibration` | `selection_weighted_n2400__noise_control` | control | contrast of always against never on the selected law, with weights, at n = 2,400: one efficiency-bound unit of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | SE ratio 0.7000 to 0.7356, coverage 0.8235 to 0.8491 | pass |
| `weighted_calibration` | `selection_weighted_n2400__shrunken_se_control` | control | contrast of always against never on the selected law, with weights, at n = 2,400: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | SE ratio 0.6737 to 0.7088, coverage 0.8018 to 0.8287 | pass |
<!-- /generated -->

The `sequential_double_robustness` family reads the two-node law of
`tests/discrete_law_longitudinal_sdr.py`. Each of the patterns P_A to P_D makes one nuisance
wrong at each node, and the pattern `both_correct` makes none wrong. The patterns `both_correct`
and `P_C` keep the ratios exact, so they gate the bias and the reported-error screen at n = 2,000,
4,800 and 8,000. They gate the coverage floor at 4,800 and 8,000 only. The patterns `P_A`, `P_B`
and `P_D` gate the absolute bias at n = 2,000 and n = 8,000, and report their coverage only,
because Theorem 4 needs the rate product for their intervals. Both controls make the same
nuisances wrong at one node, and their bias clears the floor of 3 empirical SDs.

A cell gates a Wald interval only at an $n$ of at least $2 n_\kappa$, where $n_\kappa$ is the
exact-law tail size of the quantity or of the cell's own curve, whichever is larger. The rule is
the one the long-horizon study applies, re-declared for this study in 2026-11 before its rerun.
For `ate_regimen[always vs never]` on the family law $n_\kappa$ = 2,326, so the coverage of the
exact-ratio pair at n = 2,000 reports, and the twins at 4,800 gate it. The weighted contrast has
$n_\kappa$ = 1,159, so the weighted cells at n = 2,000 report their Wald clauses and the cells at
n = 2,400 gate them. A reporting cell keeps its verdict, so a miss on a Wald clause alone still
reads red ([`tests/studies/longitudinal_sdr_properties.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/longitudinal_sdr_properties.py),
`BELOW_TAIL_SIZE`). `tests/unit/test_longitudinal_sdr_design.py` derives the classification from
the exact laws.

The `construction_diagnostic` and `sdr_tmle_agreement` cells state no verdict. The stitched cell
fits Step 2 of Section 5.3 as printed. The tree cell estimates the mechanism with trees of at
least 50 rows a leaf, at the bounds (0.01, 1).

One property cell fails its own rule, and the diagnosis finds no defect in `SDR`. It is a
reporting cell below its tail size, and the
[`X39-below-tail-size`](../../roadmap.md#red-cell-owners) owner holds it.

| cell | measured | reading |
| --- | --- | --- |
| `sequential_double_robustness/both_correct__n_2000` | coverage 0.913, 99% interval 0.888 to 0.934, against a floor of 0.90; bias interval inside its margin; SE ratio 0.946 | reporting, below the tail size |

**The `both_correct` cell at n = 2,000.** The cell's $n$ is below even $n_\kappa$ = 2,326, so its
coverage measures the law in a regime the Wald interval is not validated for. The gated twin
`both_correct__n_4800` covers 0.931 (99% interval 0.913 to 0.947) with an SE ratio of 0.988, and
the cell at n = 8,000 covers 0.951. The always-path cell of the law ($W = 1$, treated and
uncensored at both nodes, $L_2 = 1$) has probability 0.0015, about 2.9 rows at n = 2,000. Its
inverse weight is 85.3, and it carries 27% of the EIF variance.

A diagnostic refitted the cell's own fit and `LTMLE` with the same learners on the same 1,000
fresh draws
([`tests/diagnostics/x4_both_correct/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/x4_both_correct)).

| engine | coverage | SE ratio | coefficient of variation of the SE | correlation of SE and error |
| --- | ---: | ---: | ---: | ---: |
| `SDR` | 0.903 | 0.918 | 0.186 | 0.301 |
| `LTMLE` | 0.903 | 0.917 | 0.187 | 0.321 |

The two engines cover equally on the same draws, so the shortfall belongs to the law at this $n$.
The diagnostic splits the draws by what the always-path cell holds. The split was chosen after
the first run read red and is descriptive, not a declared test. In every stratum but the last the
cell carries no within-cell variation, so no plug-in variance sees its share.

| always-path cell | draws | `SDR` coverage |
| --- | ---: | ---: |
| empty | 50 | 0.860 |
| one row | 149 | 0.805 |
| two or more rows, all $Y = 1$ | 17 | 0.647 |
| two or more rows, all $Y = 0$ | 312 | 0.856 |
| mixed outcomes | 472 | 0.979 |

A cell of equal outcomes is fitted exactly whenever its training folds hold another of its rows,
so its residual is zero. An empty or one-row cell is absent from the training folds of its
held-out row, so the cell mean falls back to the training mean, as it does for a two-row cell
whose rows share one fold. A defect in the `SDR` curve would not be shared with `LTMLE`, and would
not shrink as $n$ grows.

Coverage is 0.913 at n = 2,000, 0.931 at 4,800 and 0.951 at 8,000. At 4,800 the 99% interval clears
the floor of 0.90, but its upper end, 0.947, is below 0.95, so the shortfall narrows and is not
yet gone. `tests/unit/test_sdr_below_tail_size_reading.py` rebuilds the coverage reading from the
committed rows.

**The weighted cell at n = 2,400.** The weighted cell at n = 2,000 sits at 0.86 of twice its tail
size and passes as a reporting cell. Its gated twin `selection_weighted_n2400` runs 5,600
replications. Its SE-ratio interval is 0.961 to 1.011 and its coverage interval 0.932 to 0.949,
inside both bands, and both of its controls fall below the SE-ratio band.

**The band.** The band reads every regimen mean and contrast of the six-plan law. Its first
registration, the shipped band on the identity scale, covered 0.925 (99% interval 0.909 to
0.939) against a band of 0.92 to 0.98. A diagnosis traced the shortfall to the standard error of
a probability moving with its estimate. The scale and multiplier were chosen on those draws, so
the band was re-declared and run on a new seed stream that the choice never saw
([`band-finite-sample`](../../roadmap.md#red-cell-owners)). Each regimen mean is
banded on its logit scale and each contrast on its atanh scale, at the Mammen multiplier critical
value from 10,000 draws (`band_scale="logit"`, `multiplier_kind="mammen"`; see
[the band scale](../inference.md#the-band-scale)). Over 13,600 replications that band covers
0.942 (99% interval 0.937 to 0.947) and passes.

The same band on the identity scale at the same critical value covers 0.933, and the paired
gain of the logit band has a 99% lower bound of 0.0068. The shipped default band (identity
scale, Rademacher multiplier, 2,000 draws) covers 0.931 (99% interval 0.926 to 0.937) on the
same fits, and the logit band with the Rademacher multiplier covers 0.941, so most of the gain
comes from the scale. Neither reporting row states a verdict. A band built with the shipped
default on this support row is experimental. No fit refused the logit band.

## Measured values and declared margins

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | paired replications |
| `n` | 2000 | observations per paired replication |
| `independent_tests_passed` | 60 | truth tests passing |
| `independent_tests_total` | 60 | truth tests reported |
| `paired_tests_passed` | 30 | paired comparisons passing |
| `paired_tests_total` | 30 | paired comparisons reported |
| `property_cells_passed` | 61 | property cells passing |
| `property_cells_total` | 62 | property cells reported |
| `property_cells_reported` | 6 | diagnostic cells with no verdict |
| `max_standardized_bias` | 0.0871 | largest primary standardized bias |
| `min_coverage` | 0.9330 | lowest primary coverage |
| `max_margin_utilization` | 0.0829 | largest paired similarity-margin share |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | test size |
| `margin:bootstrap_replicates` | 10000 | bootstrap replications |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:over_coverage_ceiling` | 0.9900 | descriptive overcoverage threshold |
| `margin:se_ratio_sanity_lower` | 0.8000 | primary SE-ratio lower screen |
| `margin:se_ratio_sanity_upper` | 1.2000 | primary SE-ratio upper screen |
| `margin:coverage_noninferiority` | -0.0250 | coverage-difference noninferiority bound |
| `margin:rmse_noninferiority` | 1.1000 | RMSE-ratio noninferiority bound |
| `margin:calibration_noninferiority` | 0.0500 | calibration-excess noninferiority bound |
| `margin:root_n_slope` | -0.5000 | expected root-n slope |
| `margin:root_n_slope_lower` | -0.6250 | root-n slope lower bound |
| `margin:root_n_slope_upper` | -0.3750 | root-n slope upper bound |
| `margin:excluded_slope` | -0.2500 | slower rate the interval must exclude |
| `margin:overfit_coverage_gain` | 0.1500 | minimum paired coverage gain |
| `margin:standardized_bias` | 0.2500 | standardized-bias margin |
| `margin:coverage_floor` | 0.9000 | primary coverage floor |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration SE-ratio lower bound |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration SE-ratio upper bound |
| `margin:calibration_coverage_lower` | 0.9200 | calibration coverage lower bound |
| `margin:calibration_coverage_upper` | 0.9800 | calibration coverage upper bound |
| `margin:paired_difference` | 0.1500 | paired similarity margin in pooled SDs |
| `margin:efficiency_ratio_lower` | 0.9000 | exact-EIF ratio lower bound |
| `margin:efficiency_ratio_upper` | 1.1000 | exact-EIF ratio upper bound |
| `margin:shrunken_se_factor` | 0.7000 | negative-control SE multiplier |
| `margin:overfit_se_floor` | 0.8500 | cross-fitted tree SE-ratio lower bound |
| `margin:overfit_control_ceiling` | 0.7500 | in-sample tree SE-ratio upper bound |
| `margin:type_i_ceiling` | 0.1000 | type-I upper bound |
| `margin:minimum_power` | 0.8000 | power lower bound |
| `margin:subject_failure_bound` | 0.0100 | share of `cleverly` fits a primary cell may lose |
| `margin:subject_failures_allowed` | 10 | the same bound, in primary replications |
| `margin:reference_failure_bound` | 0.0100 | share of `lmtp` fits a primary cell may lose |
| `margin:reference_failures_allowed` | 10 | the same bound, in primary replications |

## Limits

| limit | what it means for use |
| --- | --- |
| finite-support laws with two nodes, and one continuous-dose law | the evidence covers these laws, with plans and policies fixed before the run |
| the mechanism is known in every primary scenario | both sides read the generating ratio. An estimated mechanism appears in the tree diagnostic cell only, which states no verdict |
| parametric node regressions in the primary scenarios | a quasibinomial GLM and least squares. The overfitting family adds fully grown trees with a known mechanism |
| the cross-fitted pairs compare two constructions | `lmtp` stitches Step 2 across folds, and this package runs the training-fold recursion. The pairs are margins pairs, not exactness checks |
| the one-correct patterns report coverage only | an interval under `P_A`, `P_B` or `P_D` needs the Theorem 4 rate product, which a wrong nuisance does not meet |
| below twice its tail size a Wald interval reports | the coverage of the exact-ratio pair at n = 2,000 and the Wald clauses of the weighted cell at n = 2,000 are not gated. The `both_correct` cell at n = 2,000 covers 0.911 and stays published red under `X39-below-tail-size`; its twin at n = 4,800 is the gated claim |
| clusters, weights and an MSM are calibration cells only | the `clustered_calibration`, `weighted_calibration` and `msm_*` cells have no `lmtp` pairing |
| no multiply robust interval | page 854 of the source states that neither SDR nor TMLE gives one |

The Wald interval is validated only at n of at least twice the exact-law tail size of the
quantity. At n = 2,000, below the tail size 2,326 of `ate_regimen[always vs never]`, coverage
is 0.913. Bias 0.000011 to 0.0112, SE ratio 0.9459.

For SDR the [boundary study](mtp-boundaries.md) measured the contrast of `p4` with the natural
course below its tail size at n = 4,000. In the [policy variance study](mtp-policy-variance.md)
the separate `p4_sdr__wald` cell covered 0.939 with an SE ratio of 0.952 (0.924 to 0.983). At
104,400 rows the calibration check gave 1.016 (0.987 to 1.047) and coverage of 0.954. At 5,000
rows the RMS ratio intervals included 1. With the default `SuperLearner` pseudo-outcome
regression at 4,000 rows the Wald interval covered 0.940 (0.920 to 0.956), with an SE ratio of
0.959 (0.912 to 1.011).

The policy studied shifts the dose by 0.5 under a cap at both decisions.

The known policy studied draws among three arms at each decision. At the second its probabilities
depend on the covariates and the earlier arm.

For the always-minus-never contrast with a known ratio, SDR used grouped folds, equal total
weights and either 200 clusters of 10 rows or 20 clusters of 100 rows.

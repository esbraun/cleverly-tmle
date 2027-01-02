# Arm functionals of the composite TMLE

**Recorded before** X426. The new allowance can widen binary mean, difference and ratio intervals with missing outcomes.
These reporting cells set no coverage floor.
The [ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md) identifies the run.

This study checks the interval of every arm mean, difference and ratio that `TMLE` reports when
both the treatment and the outcome are missing for some rows. The [composite
indicator](../dr-tmle/theorem.md#observational-missing-data-the-composite-indicator) handles both
gaps at once. The [observational missing-data study](observational-missing-data-dr-tmle.md) scored
one difference of this fit on each law. An error common to two arms cancels in their difference, so
that evidence does not carry to the means or to the ratios.

The study also checks the difference and the ratios of arms `low` and `mid` from the guarded
`DRTMLE`. The earlier study compared each of these arms with `high` and not with each other.

No canonical implementation is compared. R `drtmle` already agrees with this TMLE on the two
differences that the earlier study paired. This study reads every cell against its exact truth.

## What was fitted

The laws are the two missing-treatment laws of the earlier study, unchanged. The recording of the
treatment depends on the treatment itself in both. Arm `high` is the reference on the three-arm law.

| law | arms | functionals scored |
| --- | --- | --- |
| `binary_mar_outcome_and_treatment` | 0 and 1 | both means, the difference, the risk ratio and the odds ratio |
| `three_arm_mar_outcome_and_treatment` | `high`, `low` and `mid` | the three means, and the difference, the risk ratio and the odds ratio of each pair |

Every fit is in sample, at n = 3,000. That size puts the smallest arm just above the sparse-arm
floor of the support label ([arm leverage correction](../inference.md#arm-leverage-correction)). Each
setting tests a different part of the interval.

| setting | nuisance estimates | what it tests |
| --- | --- | --- |
| `tables` | the law's own tables | the targeted fit with fixed, correct nuisances |
| `drift` | an outcome regression of 0.5 everywhere, with the true mechanisms | targeting must remove a large bias |
| `saturated` | saturated logistic regressions fitted on the sample | nuisances that a user would estimate |
| `guarded` | the law's own tables, in the guarded `DRTMLE` | the pair `low` and `mid` |

The ratios are read on the log scale, the scale of their intervals. Every fit is scored, whatever
its support label, because leaving out the experimental fits would select draws. On `saturated`
three-arm fits about 6% read experimental for a sparse arm at this size.

`tests/unit/test_composite_tmle_targets_design.py` recomputes the exact truths, the efficiency
bounds, the seeds and the probability that a sound method passes.

## Accuracy against known truth

These rows read the `tables` fits, and the `guarded` fits under the names that begin `guarded_`.

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L1: two-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `ate` | average treatment effect | `cleverly` | -0.0018 to 0.0020 | 0.9490 | 1.0012 | pass |
| L1: two-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `ey0` | counterfactual mean under no treatment | `cleverly` | -0.0016 to 0.0012 | 0.9470 | 0.9935 | pass |
| L1: two-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `ey1` | counterfactual mean under treatment | `cleverly` | -0.0013 to 0.0011 | 0.9540 | 1.0297 | pass |
| L1: two-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `or` | marginal odds ratio, reported on the log scale | `cleverly` | -0.0054 to 0.0105 | 0.9485 | 1.0004 | pass |
| L1: two-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `rr` | marginal risk ratio, reported on the log scale | `cleverly` | -0.0025 to 0.0062 | 0.9465 | 0.9956 | pass |
| L3: three-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `ate[low vs high]` | difference in counterfactual means, low versus high | `cleverly` | -0.0028 to 0.0017 | 0.9485 | 0.9910 | pass |
| L3: three-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `ate[low vs mid]` | difference in counterfactual means, low versus mid | `cleverly` | -0.0028 to 0.0015 | 0.9360 | 0.9530 | pass |
| L3: three-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `ate[mid vs high]` | difference in counterfactual means, mid versus high | `cleverly` | -0.0020 to 0.0023 | 0.9475 | 0.9897 | pass |
| L3: three-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `ey[high]` | counterfactual mean under treatment arm 'high' | `cleverly` | -0.0019 to 0.0013 | 0.9540 | 1.0161 | pass |
| L3: three-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `ey[low]` | counterfactual mean under treatment arm 'low' | `cleverly` | -0.0024 to 0.000780 | 0.9460 | 0.9700 | pass |
| L3: three-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `ey[mid]` | counterfactual mean under treatment arm 'mid' | `cleverly` | -0.0016 to 0.0012 | 0.9400 | 0.9631 | pass |
| L3: three-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `guarded_ate_low_vs_mid` | the difference of arms low and mid, from the guarded DR-TMLE | `cleverly` | -0.0028 to 0.0015 | 0.9390 | 0.9524 | pass |
| L3: three-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `guarded_or_low_vs_mid` | the log odds ratio of arms low and mid, from the guarded DR-TMLE | `cleverly` | -0.0139 to 0.0042 | 0.9395 | 0.9535 | pass |
| L3: three-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `guarded_rr_low_vs_mid` | the log risk ratio of arms low and mid, from the guarded DR-TMLE | `cleverly` | -0.0085 to 0.0016 | 0.9395 | 0.9588 | pass |
| L3: three-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `or[low vs high]` | marginal odds ratio, low versus high, reported on the log scale | `cleverly` | -0.0170 to 0.0032 | 0.9505 | 0.9941 | pass |
| L3: three-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `or[low vs mid]` | marginal odds ratio, low versus mid, reported on the log scale | `cleverly` | -0.0139 to 0.0042 | 0.9340 | 0.9540 | pass |
| L3: three-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `or[mid vs high]` | marginal odds ratio, mid versus high, reported on the log scale | `cleverly` | -0.0115 to 0.0074 | 0.9485 | 0.9931 | pass |
| L3: three-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `rr[low vs high]` | marginal risk ratio, low versus high, reported on the log scale | `cleverly` | -0.0085 to 0.0012 | 0.9420 | 0.9829 | pass |
| L3: three-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `rr[low vs mid]` | marginal risk ratio, low versus mid, reported on the log scale | `cleverly` | -0.0086 to 0.0015 | 0.9400 | 0.9591 | pass |
| L3: three-arm binary-outcome observational law with a MAR outcome and a MAR treatment whose recording depends on the treatment | `rr[mid vs high]` | marginal risk ratio, mid versus high, reported on the log scale | `cleverly` | -0.0037 to 0.0034 | 0.9470 | 0.9847 | pass |
<!-- /generated -->

The rows of `low` against `mid` have the lowest SE ratios, from 0.9524 to 0.9591, with coverage
from 0.9340 to 0.9400. They pass, and the six rows share one set of 2,000 draws. The calibration cells
below read the same intervals on 10,000 separate draws. There the SE ratio of this pair runs from
0.9945 to 1.0003 in the `tables`, `saturated` and `guarded` settings, so the study shows no lasting
shortfall.

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `common_error` | `tables__binary__ate__one_sd_shift` | diagnostic | the two-arm law, the difference of arms 1 and 0: one standard deviation of the arm-1 mean is added to both means | none. The row is a diagnostic and states no verdict | bias -0.0013 to 0.000362, coverage 0.9464 to 0.9575, SE ratio 1.0037 | reported |
| `common_error` | `tables__binary__ey0__one_sd_shift` | diagnostic | the two-arm law, the mean of arm 0: one standard deviation of the arm-1 mean is added to both means | none. The row is a diagnostic and states no verdict | bias 0.0215 to 0.0227, coverage 0.8536 to 0.8714, SE ratio 1.0133 | reported |
| `common_error` | `tables__binary__ey1__one_sd_shift` | diagnostic | the two-arm law, the mean of arm 1: one standard deviation of the arm-1 mean is added to both means | none. The row is a diagnostic and states no verdict | bias 0.0210 to 0.0222, coverage 0.8076 to 0.8275, SE ratio 1.0006 | reported |
| `corrected_mar_inference` | `guarded__three_arm__ate_low_vs_mid__both_wrong` | control | the three-arm law, the difference of arms low and mid: DR-TMLE guarded for both nuisances; the outcome regression and the mechanisms are wrong | bias interval must fall entirely outside the margin | bias 0.0906 to 0.0957, coverage 0.2460 to 0.3041, SE ratio 0.9346 | pass |
| `corrected_mar_inference` | `guarded__three_arm__ate_low_vs_mid__mechanism_drift` | positive | the three-arm law, the difference of arms low and mid: DR-TMLE guarded for both nuisances; the treatment and observation mechanisms are wrong, and most fits have an arm below the sparse-arm floor | bias interval inside the equivalence margin, coverage lower bound at least 0.90 and SE ratio between 0.80 and 1.20 | bias -0.000747 to 0.0039, coverage 0.9357 to 0.9641, SE ratio 0.9811 | pass |
| `corrected_mar_inference` | `guarded__three_arm__ate_low_vs_mid__outcome_drift` | positive | the three-arm law, the difference of arms low and mid: DR-TMLE guarded for both nuisances; the outcome regression is wrong | bias interval inside the equivalence margin, coverage lower bound at least 0.90 and SE ratio between 0.80 and 1.20 | bias -0.0034 to 0.0013, coverage 0.9378 to 0.9657, SE ratio 1.0149 | pass |
| `corrected_mar_inference` | `guarded__three_arm__or_low_vs_mid__both_wrong` | control | the three-arm law, the log odds ratio of arms low and mid: DR-TMLE guarded for both nuisances; the outcome regression and the mechanisms are wrong | bias interval must fall entirely outside the margin | bias 0.3655 to 0.3864, coverage 0.2702 to 0.3298, SE ratio 0.9355 | pass |
| `corrected_mar_inference` | `guarded__three_arm__or_low_vs_mid__mechanism_drift` | positive | the three-arm law, the log odds ratio of arms low and mid: DR-TMLE guarded for both nuisances; the treatment and observation mechanisms are wrong, and most fits have an arm below the sparse-arm floor | bias interval inside the equivalence margin, coverage lower bound at least 0.90 and SE ratio between 0.80 and 1.20 | bias -0.0053 to 0.0140, coverage 0.9336 to 0.9624, SE ratio 0.9799 | pass |
| `corrected_mar_inference` | `guarded__three_arm__or_low_vs_mid__outcome_drift` | positive | the three-arm law, the log odds ratio of arms low and mid: DR-TMLE guarded for both nuisances; the outcome regression is wrong | bias interval inside the equivalence margin, coverage lower bound at least 0.90 and SE ratio between 0.80 and 1.20 | bias -0.0162 to 0.0033, coverage 0.9364 to 0.9646, SE ratio 1.0146 | pass |
| `corrected_mar_inference` | `guarded__three_arm__rr_low_vs_mid__both_wrong` | control | the three-arm law, the log risk ratio of arms low and mid: DR-TMLE guarded for both nuisances; the outcome regression and the mechanisms are wrong | bias interval must fall entirely outside the margin | bias 0.1897 to 0.2016, coverage 0.3494 to 0.4125, SE ratio 0.9412 | pass |
| `corrected_mar_inference` | `guarded__three_arm__rr_low_vs_mid__mechanism_drift` | positive | the three-arm law, the log risk ratio of arms low and mid: DR-TMLE guarded for both nuisances; the treatment and observation mechanisms are wrong, and most fits have an arm below the sparse-arm floor | bias interval inside the equivalence margin, coverage lower bound at least 0.90 and SE ratio between 0.80 and 1.20 | bias -0.0041 to 0.0068, coverage 0.9272 to 0.9576, SE ratio 0.9725 | pass |
| `corrected_mar_inference` | `guarded__three_arm__rr_low_vs_mid__outcome_drift` | positive | the three-arm law, the log risk ratio of arms low and mid: DR-TMLE guarded for both nuisances; the outcome regression is wrong | bias interval inside the equivalence margin, coverage lower bound at least 0.90 and SE ratio between 0.80 and 1.20 | bias -0.0097 to 0.0013, coverage 0.9371 to 0.9651, SE ratio 1.0145 | pass |
| `interval_calibration` | `drift__binary__ate__outcome_drift` | positive | the two-arm law, the difference of arms 1 and 0: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9396 to 0.9514, SE ratio 0.9756 to 1.0120 | pass |
| `interval_calibration` | `drift__binary__ey0__outcome_drift` | positive | the two-arm law, the mean of arm 0: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9402 to 0.9519, SE ratio 0.9699 to 1.0069 | pass |
| `interval_calibration` | `drift__binary__ey1__outcome_drift` | positive | the two-arm law, the mean of arm 1: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9420 to 0.9536, SE ratio 0.9766 to 1.0128 | pass |
| `interval_calibration` | `drift__binary__or__outcome_drift` | positive | the two-arm law, the log odds ratio of arms 1 and 0: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9405 to 0.9522, SE ratio 0.9752 to 1.0113 | pass |
| `interval_calibration` | `drift__binary__rr__outcome_drift` | positive | the two-arm law, the log risk ratio of arms 1 and 0: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9423 to 0.9538, SE ratio 0.9718 to 1.0096 | pass |
| `interval_calibration` | `drift__three_arm__ate_low_vs_high__outcome_drift` | positive | the three-arm law, the difference of arms low and high: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9442 to 0.9555, SE ratio 0.9844 to 1.0189 | pass |
| `interval_calibration` | `drift__three_arm__ate_low_vs_mid__outcome_drift` | positive | the three-arm law, the difference of arms low and mid: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9425 to 0.9540, SE ratio 0.9799 to 1.0162 | pass |
| `interval_calibration` | `drift__three_arm__ate_mid_vs_high__outcome_drift` | positive | the three-arm law, the difference of arms mid and high: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9453 to 0.9565, SE ratio 0.9772 to 1.0137 | pass |
| `interval_calibration` | `drift__three_arm__ey_high__outcome_drift` | positive | the three-arm law, the mean of arm high: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9429 to 0.9543, SE ratio 0.9733 to 1.0106 | pass |
| `interval_calibration` | `drift__three_arm__ey_low__outcome_drift` | positive | the three-arm law, the mean of arm low: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9447 to 0.9560, SE ratio 0.9801 to 1.0161 | pass |
| `interval_calibration` | `drift__three_arm__ey_mid__outcome_drift` | positive | the three-arm law, the mean of arm mid: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9422 to 0.9537, SE ratio 0.9773 to 1.0134 | pass |
| `interval_calibration` | `drift__three_arm__or_low_vs_high__outcome_drift` | positive | the three-arm law, the log odds ratio of arms low and high: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9453 to 0.9565, SE ratio 0.9822 to 1.0173 | pass |
| `interval_calibration` | `drift__three_arm__or_low_vs_mid__outcome_drift` | positive | the three-arm law, the log odds ratio of arms low and mid: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9431 to 0.9545, SE ratio 0.9799 to 1.0165 | pass |
| `interval_calibration` | `drift__three_arm__or_mid_vs_high__outcome_drift` | positive | the three-arm law, the log odds ratio of arms mid and high: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9442 to 0.9555, SE ratio 0.9754 to 1.0118 | pass |
| `interval_calibration` | `drift__three_arm__rr_low_vs_high__outcome_drift` | positive | the three-arm law, the log risk ratio of arms low and high: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9452 to 0.9564, SE ratio 0.9850 to 1.0207 | pass |
| `interval_calibration` | `drift__three_arm__rr_low_vs_mid__outcome_drift` | positive | the three-arm law, the log risk ratio of arms low and mid: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9420 to 0.9536, SE ratio 0.9792 to 1.0151 | pass |
| `interval_calibration` | `drift__three_arm__rr_mid_vs_high__outcome_drift` | positive | the three-arm law, the log risk ratio of arms mid and high: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9452 to 0.9564, SE ratio 0.9776 to 1.0141 | pass |
| `interval_calibration` | `guarded__three_arm__ate_low_vs_mid__correctly_specified` | positive | the three-arm law, the difference of arms low and mid: DR-TMLE guarded for both nuisances, with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9451 to 0.9563, SE ratio 0.9825 to 1.0190 | pass |
| `interval_calibration` | `guarded__three_arm__or_low_vs_mid__correctly_specified` | positive | the three-arm law, the log odds ratio of arms low and mid: DR-TMLE guarded for both nuisances, with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9449 to 0.9561, SE ratio 0.9818 to 1.0182 | pass |
| `interval_calibration` | `guarded__three_arm__rr_low_vs_mid__correctly_specified` | positive | the three-arm law, the log risk ratio of arms low and mid: DR-TMLE guarded for both nuisances, with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9458 to 0.9570, SE ratio 0.9826 to 1.0185 | pass |
| `interval_calibration` | `saturated__binary__ate__correctly_specified` | positive | the two-arm law, the difference of arms 1 and 0: TMLE with saturated logistic regressions fitted on the sample | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9429 to 0.9543, SE ratio 0.9766 to 1.0128 | pass |
| `interval_calibration` | `saturated__binary__ey0__correctly_specified` | positive | the two-arm law, the mean of arm 0: TMLE with saturated logistic regressions fitted on the sample | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9426 to 0.9541, SE ratio 0.9832 to 1.0193 | pass |
| `interval_calibration` | `saturated__binary__ey1__correctly_specified` | positive | the two-arm law, the mean of arm 1: TMLE with saturated logistic regressions fitted on the sample | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9389 to 0.9507, SE ratio 0.9697 to 1.0044 | pass |
| `interval_calibration` | `saturated__binary__or__correctly_specified` | positive | the two-arm law, the log odds ratio of arms 1 and 0: TMLE with saturated logistic regressions fitted on the sample | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9432 to 0.9546, SE ratio 0.9774 to 1.0133 | pass |
| `interval_calibration` | `saturated__binary__rr__correctly_specified` | positive | the two-arm law, the log risk ratio of arms 1 and 0: TMLE with saturated logistic regressions fitted on the sample | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9443 to 0.9556, SE ratio 0.9794 to 1.0159 | pass |
| `interval_calibration` | `saturated__three_arm__ate_low_vs_high__correctly_specified` | positive | the three-arm law, the difference of arms low and high: TMLE with saturated logistic regressions fitted on the sample | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9481 to 0.9590, SE ratio 0.9838 to 1.0200 | pass |
| `interval_calibration` | `saturated__three_arm__ate_low_vs_mid__correctly_specified` | positive | the three-arm law, the difference of arms low and mid: TMLE with saturated logistic regressions fitted on the sample | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9435 to 0.9549, SE ratio 0.9772 to 1.0152 | pass |
| `interval_calibration` | `saturated__three_arm__ate_mid_vs_high__correctly_specified` | positive | the three-arm law, the difference of arms mid and high: TMLE with saturated logistic regressions fitted on the sample | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9444 to 0.9557, SE ratio 0.9770 to 1.0139 | pass |
| `interval_calibration` | `saturated__three_arm__ey_high__correctly_specified` | positive | the three-arm law, the mean of arm high: TMLE with saturated logistic regressions fitted on the sample | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9457 to 0.9569, SE ratio 0.9808 to 1.0176 | pass |
| `interval_calibration` | `saturated__three_arm__ey_low__correctly_specified` | positive | the three-arm law, the mean of arm low: TMLE with saturated logistic regressions fitted on the sample | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9422 to 0.9537, SE ratio 0.9748 to 1.0113 | pass |
| `interval_calibration` | `saturated__three_arm__ey_mid__correctly_specified` | positive | the three-arm law, the mean of arm mid: TMLE with saturated logistic regressions fitted on the sample | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9417 to 0.9533, SE ratio 0.9733 to 1.0086 | pass |
| `interval_calibration` | `saturated__three_arm__or_low_vs_high__correctly_specified` | positive | the three-arm law, the log odds ratio of arms low and high: TMLE with saturated logistic regressions fitted on the sample | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9494 to 0.9602, SE ratio 0.9829 to 1.0193 | pass |
| `interval_calibration` | `saturated__three_arm__or_low_vs_mid__correctly_specified` | positive | the three-arm law, the log odds ratio of arms low and mid: TMLE with saturated logistic regressions fitted on the sample | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9433 to 0.9547, SE ratio 0.9778 to 1.0137 | pass |
| `interval_calibration` | `saturated__three_arm__or_mid_vs_high__correctly_specified` | positive | the three-arm law, the log odds ratio of arms mid and high: TMLE with saturated logistic regressions fitted on the sample | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9436 to 0.9550, SE ratio 0.9760 to 1.0131 | pass |
| `interval_calibration` | `saturated__three_arm__rr_low_vs_high__correctly_specified` | positive | the three-arm law, the log risk ratio of arms low and high: TMLE with saturated logistic regressions fitted on the sample | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9440 to 0.9554, SE ratio 0.9805 to 1.0173 | pass |
| `interval_calibration` | `saturated__three_arm__rr_low_vs_mid__correctly_specified` | positive | the three-arm law, the log risk ratio of arms low and mid: TMLE with saturated logistic regressions fitted on the sample | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9426 to 0.9541, SE ratio 0.9768 to 1.0137 | pass |
| `interval_calibration` | `saturated__three_arm__rr_mid_vs_high__correctly_specified` | positive | the three-arm law, the log risk ratio of arms mid and high: TMLE with saturated logistic regressions fitted on the sample | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9443 to 0.9556, SE ratio 0.9766 to 1.0121 | pass |
| `interval_calibration` | `tables__binary__ate__correctly_specified` | positive | the two-arm law, the difference of arms 1 and 0: TMLE with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9473 to 0.9583, SE ratio 0.9861 to 1.0214 | pass |
| `interval_calibration` | `tables__binary__ate__untargeted_control` | control | the two-arm law, the difference of arms 1 and 0: the plug-in of the same fit without targeting, read with the targeted standard error | the SE-ratio interval must lie above the calibration band | coverage 0.9995 to 1, SE ratio 5.8135 to 6.0251 | pass |
| `interval_calibration` | `tables__binary__ey0__correctly_specified` | positive | the two-arm law, the mean of arm 0: TMLE with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9449 to 0.9561, SE ratio 0.9958 to 1.0318 | pass |
| `interval_calibration` | `tables__binary__ey0__untargeted_control` | control | the two-arm law, the mean of arm 0: the plug-in of the same fit without targeting, read with the targeted standard error | the SE-ratio interval must lie above the calibration band | coverage 0.9995 to 1, SE ratio 9.5170 to 9.8616 | pass |
| `interval_calibration` | `tables__binary__ey1__correctly_specified` | positive | the two-arm law, the mean of arm 1: TMLE with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9424 to 0.9539, SE ratio 0.9830 to 1.0189 | pass |
| `interval_calibration` | `tables__binary__ey1__noise_control` | control | the two-arm law, the mean of arm 1: TMLE with the law's own nuisance tables; noise with the spread of the estimate is added to it | the SE-ratio interval must fall below the calibration band | coverage 0.8248 to 0.8441, SE ratio 0.6967 to 0.7217 | pass |
| `interval_calibration` | `tables__binary__ey1__shrunken_se_control` | control | the two-arm law, the mean of arm 1: TMLE with the law's own nuisance tables; every standard error is multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8173 to 0.8368, SE ratio 0.6882 to 0.7132 | pass |
| `interval_calibration` | `tables__binary__ey1__untargeted_control` | control | the two-arm law, the mean of arm 1: the plug-in of the same fit without targeting, read with the targeted standard error | the SE-ratio interval must lie above the calibration band | coverage 0.9995 to 1, SE ratio 5.0015 to 5.1905 | pass |
| `interval_calibration` | `tables__binary__or__correctly_specified` | positive | the two-arm law, the log odds ratio of arms 1 and 0: TMLE with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9465 to 0.9576, SE ratio 0.9859 to 1.0224 | pass |
| `interval_calibration` | `tables__binary__or__untargeted_control` | control | the two-arm law, the log odds ratio of arms 1 and 0: the plug-in of the same fit without targeting, read with the targeted standard error | the SE-ratio interval must lie above the calibration band | coverage 0.9995 to 1, SE ratio 5.8627 to 6.0775 | pass |
| `interval_calibration` | `tables__binary__rr__correctly_specified` | positive | the two-arm law, the log risk ratio of arms 1 and 0: TMLE with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9471 to 0.9581, SE ratio 0.9893 to 1.0254 | pass |
| `interval_calibration` | `tables__binary__rr__noise_control` | control | the two-arm law, the log risk ratio of arms 1 and 0: TMLE with the law's own nuisance tables; noise with the spread of the estimate is added to it | the SE-ratio interval must fall below the calibration band | coverage 0.8272 to 0.8463, SE ratio 0.6948 to 0.7210 | pass |
| `interval_calibration` | `tables__binary__rr__shrunken_se_control` | control | the two-arm law, the log risk ratio of arms 1 and 0: TMLE with the law's own nuisance tables; every standard error is multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8180 to 0.8375, SE ratio 0.6928 to 0.7179 | pass |
| `interval_calibration` | `tables__binary__rr__untargeted_control` | control | the two-arm law, the log risk ratio of arms 1 and 0: the plug-in of the same fit without targeting, read with the targeted standard error | the SE-ratio interval must lie above the calibration band | coverage 0.9995 to 1, SE ratio 6.5728 to 6.8193 | pass |
| `interval_calibration` | `tables__three_arm__ate_low_vs_high__correctly_specified` | positive | the three-arm law, the difference of arms low and high: TMLE with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9497 to 0.9605, SE ratio 0.9898 to 1.0261 | pass |
| `interval_calibration` | `tables__three_arm__ate_low_vs_high__untargeted_control` | control | the three-arm law, the difference of arms low and high: the plug-in of the same fit without targeting, read with the targeted standard error | the SE-ratio interval must lie above the calibration band | coverage 0.9995 to 1, SE ratio 10.6312 to 11.0263 | pass |
| `interval_calibration` | `tables__three_arm__ate_low_vs_mid__correctly_specified` | positive | the three-arm law, the difference of arms low and mid: TMLE with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9449 to 0.9561, SE ratio 0.9811 to 1.0182 | pass |
| `interval_calibration` | `tables__three_arm__ate_low_vs_mid__untargeted_control` | control | the three-arm law, the difference of arms low and mid: the plug-in of the same fit without targeting, read with the targeted standard error | the SE-ratio interval must lie above the calibration band | coverage 0.9995 to 1, SE ratio 7.8110 to 8.1014 | pass |
| `interval_calibration` | `tables__three_arm__ate_mid_vs_high__correctly_specified` | positive | the three-arm law, the difference of arms mid and high: TMLE with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9455 to 0.9567, SE ratio 0.9861 to 1.0232 | pass |
| `interval_calibration` | `tables__three_arm__ate_mid_vs_high__untargeted_control` | control | the three-arm law, the difference of arms mid and high: the plug-in of the same fit without targeting, read with the targeted standard error | the SE-ratio interval must lie above the calibration band | coverage 0.9995 to 1, SE ratio 5.7154 to 5.9255 | pass |
| `interval_calibration` | `tables__three_arm__ey_high__correctly_specified` | positive | the three-arm law, the mean of arm high: TMLE with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9430 to 0.9544, SE ratio 0.9832 to 1.0197 | pass |
| `interval_calibration` | `tables__three_arm__ey_high__untargeted_control` | control | the three-arm law, the mean of arm high: the plug-in of the same fit without targeting, read with the targeted standard error | the SE-ratio interval must lie above the calibration band | coverage 0.9995 to 1, SE ratio 11.0484 to 11.4472 | pass |
| `interval_calibration` | `tables__three_arm__ey_low__correctly_specified` | positive | the three-arm law, the mean of arm low: TMLE with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9421 to 0.9536, SE ratio 0.9749 to 1.0110 | pass |
| `interval_calibration` | `tables__three_arm__ey_low__untargeted_control` | control | the three-arm law, the mean of arm low: the plug-in of the same fit without targeting, read with the targeted standard error | the SE-ratio interval must lie above the calibration band | coverage 0.9995 to 1, SE ratio 10.3070 to 10.7090 | pass |
| `interval_calibration` | `tables__three_arm__ey_mid__correctly_specified` | positive | the three-arm law, the mean of arm mid: TMLE with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9452 to 0.9564, SE ratio 0.9936 to 1.0309 | pass |
| `interval_calibration` | `tables__three_arm__ey_mid__noise_control` | control | the three-arm law, the mean of arm mid: TMLE with the law's own nuisance tables; noise with the spread of the estimate is added to it | the SE-ratio interval must fall below the calibration band | coverage 0.8250 to 0.8443, SE ratio 0.6964 to 0.7220 | pass |
| `interval_calibration` | `tables__three_arm__ey_mid__shrunken_se_control` | control | the three-arm law, the mean of arm mid: TMLE with the law's own nuisance tables; every standard error is multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8262 to 0.8453, SE ratio 0.6956 to 0.7215 | pass |
| `interval_calibration` | `tables__three_arm__ey_mid__untargeted_control` | control | the three-arm law, the mean of arm mid: the plug-in of the same fit without targeting, read with the targeted standard error | the SE-ratio interval must lie above the calibration band | coverage 0.9995 to 1, SE ratio 6.0254 to 6.2425 | pass |
| `interval_calibration` | `tables__three_arm__or_low_vs_high__correctly_specified` | positive | the three-arm law, the log odds ratio of arms low and high: TMLE with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9494 to 0.9602, SE ratio 0.9892 to 1.0251 | pass |
| `interval_calibration` | `tables__three_arm__or_low_vs_high__untargeted_control` | control | the three-arm law, the log odds ratio of arms low and high: the plug-in of the same fit without targeting, read with the targeted standard error | the SE-ratio interval must lie above the calibration band | coverage 0.9995 to 1, SE ratio 10.7172 to 11.1156 | pass |
| `interval_calibration` | `tables__three_arm__or_low_vs_mid__correctly_specified` | positive | the three-arm law, the log odds ratio of arms low and mid: TMLE with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9444 to 0.9557, SE ratio 0.9801 to 1.0171 | pass |
| `interval_calibration` | `tables__three_arm__or_low_vs_mid__noise_control` | control | the three-arm law, the log odds ratio of arms low and mid: TMLE with the law's own nuisance tables; noise with the spread of the estimate is added to it | the SE-ratio interval must fall below the calibration band | coverage 0.8220 to 0.8413, SE ratio 0.6936 to 0.7192 | pass |
| `interval_calibration` | `tables__three_arm__or_low_vs_mid__shrunken_se_control` | control | the three-arm law, the log odds ratio of arms low and mid: TMLE with the law's own nuisance tables; every standard error is multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8228 to 0.8421, SE ratio 0.6863 to 0.7121 | pass |
| `interval_calibration` | `tables__three_arm__or_low_vs_mid__untargeted_control` | control | the three-arm law, the log odds ratio of arms low and mid: the plug-in of the same fit without targeting, read with the targeted standard error | the SE-ratio interval must lie above the calibration band | coverage 0.9995 to 1, SE ratio 7.9428 to 8.2375 | pass |
| `interval_calibration` | `tables__three_arm__or_mid_vs_high__correctly_specified` | positive | the three-arm law, the log odds ratio of arms mid and high: TMLE with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9461 to 0.9572, SE ratio 0.9842 to 1.0215 | pass |
| `interval_calibration` | `tables__three_arm__or_mid_vs_high__untargeted_control` | control | the three-arm law, the log odds ratio of arms mid and high: the plug-in of the same fit without targeting, read with the targeted standard error | the SE-ratio interval must lie above the calibration band | coverage 0.9995 to 1, SE ratio 5.9096 to 6.1269 | pass |
| `interval_calibration` | `tables__three_arm__rr_low_vs_high__correctly_specified` | positive | the three-arm law, the log risk ratio of arms low and high: TMLE with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9472 to 0.9582, SE ratio 0.9841 to 1.0207 | pass |
| `interval_calibration` | `tables__three_arm__rr_low_vs_high__untargeted_control` | control | the three-arm law, the log risk ratio of arms low and high: the plug-in of the same fit without targeting, read with the targeted standard error | the SE-ratio interval must lie above the calibration band | coverage 0.9995 to 1, SE ratio 10.5065 to 10.8896 | pass |
| `interval_calibration` | `tables__three_arm__rr_low_vs_mid__correctly_specified` | positive | the three-arm law, the log risk ratio of arms low and mid: TMLE with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9435 to 0.9549, SE ratio 0.9772 to 1.0142 | pass |
| `interval_calibration` | `tables__three_arm__rr_low_vs_mid__untargeted_control` | control | the three-arm law, the log risk ratio of arms low and mid: the plug-in of the same fit without targeting, read with the targeted standard error | the SE-ratio interval must lie above the calibration band | coverage 0.9995 to 1, SE ratio 8.6184 to 8.9452 | pass |
| `interval_calibration` | `tables__three_arm__rr_mid_vs_high__correctly_specified` | positive | the three-arm law, the log risk ratio of arms mid and high: TMLE with the law's own nuisance tables | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9446 to 0.9559, SE ratio 0.9883 to 1.0253 | pass |
| `interval_calibration` | `tables__three_arm__rr_mid_vs_high__untargeted_control` | control | the three-arm law, the log risk ratio of arms mid and high: the plug-in of the same fit without targeting, read with the targeted standard error | the SE-ratio interval must lie above the calibration band | coverage 0.9995 to 1, SE ratio 5.5209 to 5.7230 | pass |
| `target_bias` | `drift__binary__ate__outcome_drift` | positive | the two-arm law, the difference of arms 1 and 0: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | bias interval inside the equivalence margin | bias -0.0017 to 0.000080, margin 0.0087 | pass |
| `target_bias` | `drift__binary__ate__untargeted_control` | control | the two-arm law, the difference of arms 1 and 0: the plug-in of the same fit without targeting, read against the spread of the targeted estimate | bias interval must fall entirely outside the margin | bias -0.2100 to -0.2100, margin 0.0087 | pass |
| `target_bias` | `drift__binary__ey0__outcome_drift` | positive | the two-arm law, the mean of arm 0: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | bias interval inside the equivalence margin | bias -0.000461 to 0.000859, margin 0.0064 | pass |
| `target_bias` | `drift__binary__ey0__untargeted_control` | control | the two-arm law, the mean of arm 0: the plug-in of the same fit without targeting, read against the spread of the targeted estimate | bias interval must fall entirely outside the margin | bias 0.1200 to 0.1200, margin 0.0064 | pass |
| `target_bias` | `drift__binary__ey1__outcome_drift` | positive | the two-arm law, the mean of arm 1: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | bias interval inside the equivalence margin | bias -0.0012 to -0.000009, margin 0.0060 | pass |
| `target_bias` | `drift__binary__ey1__untargeted_control` | control | the two-arm law, the mean of arm 1: the plug-in of the same fit without targeting, read against the spread of the targeted estimate | bias interval must fall entirely outside the margin | bias -0.0900 to -0.0900, margin 0.0060 | pass |
| `target_bias` | `drift__binary__or__outcome_drift` | positive | the two-arm law, the log odds ratio of arms 1 and 0: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | bias interval inside the equivalence margin | bias -0.0049 to 0.0027, margin 0.0368 | pass |
| `target_bias` | `drift__binary__or__untargeted_control` | control | the two-arm law, the log odds ratio of arms 1 and 0: the plug-in of the same fit without targeting, read against the spread of the targeted estimate | bias interval must fall entirely outside the margin | bias -0.8535 to -0.8535, margin 0.0368 | pass |
| `target_bias` | `drift__binary__rr__outcome_drift` | positive | the two-arm law, the log risk ratio of arms 1 and 0: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | bias interval inside the equivalence margin | bias -0.0022 to 0.0019, margin 0.0197 | pass |
| `target_bias` | `drift__binary__rr__untargeted_control` | control | the two-arm law, the log risk ratio of arms 1 and 0: the plug-in of the same fit without targeting, read against the spread of the targeted estimate | bias interval must fall entirely outside the margin | bias -0.4400 to -0.4400, margin 0.0197 | pass |
| `target_bias` | `drift__three_arm__ate_low_vs_high__outcome_drift` | positive | the three-arm law, the difference of arms low and high: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | bias interval inside the equivalence margin | bias -0.0015 to 0.000647, margin 0.0102 | pass |
| `target_bias` | `drift__three_arm__ate_low_vs_high__untargeted_control` | control | the three-arm law, the difference of arms low and high: the plug-in of the same fit without targeting, read against the spread of the targeted estimate | bias interval must fall entirely outside the margin | bias 0.3050 to 0.3050, margin 0.0102 | pass |
| `target_bias` | `drift__three_arm__ate_low_vs_mid__outcome_drift` | positive | the three-arm law, the difference of arms low and mid: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | bias interval inside the equivalence margin | bias -0.000615 to 0.0013, margin 0.0095 | pass |
| `target_bias` | `drift__three_arm__ate_low_vs_mid__untargeted_control` | control | the three-arm law, the difference of arms low and mid: the plug-in of the same fit without targeting, read against the spread of the targeted estimate | bias interval must fall entirely outside the margin | bias 0.1600 to 0.1600, margin 0.0095 | pass |
| `target_bias` | `drift__three_arm__ate_mid_vs_high__outcome_drift` | positive | the three-arm law, the difference of arms mid and high: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | bias interval inside the equivalence margin | bias -0.0018 to 0.000248, margin 0.0098 | pass |
| `target_bias` | `drift__three_arm__ate_mid_vs_high__untargeted_control` | control | the three-arm law, the difference of arms mid and high: the plug-in of the same fit without targeting, read against the spread of the targeted estimate | bias interval must fall entirely outside the margin | bias 0.1450 to 0.1450, margin 0.0098 | pass |
| `target_bias` | `drift__three_arm__ey_high__outcome_drift` | positive | the three-arm law, the mean of arm high: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | bias interval inside the equivalence margin | bias -0.000271 to 0.0013, margin 0.0075 | pass |
| `target_bias` | `drift__three_arm__ey_high__untargeted_control` | control | the three-arm law, the mean of arm high: the plug-in of the same fit without targeting, read against the spread of the targeted estimate | bias interval must fall entirely outside the margin | bias -0.1850 to -0.1850, margin 0.0075 | pass |
| `target_bias` | `drift__three_arm__ey_low__outcome_drift` | positive | the three-arm law, the mean of arm low: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | bias interval inside the equivalence margin | bias -0.000620 to 0.000818, margin 0.0070 | pass |
| `target_bias` | `drift__three_arm__ey_low__untargeted_control` | control | the three-arm law, the mean of arm low: the plug-in of the same fit without targeting, read against the spread of the targeted estimate | bias interval must fall entirely outside the margin | bias 0.1200 to 0.1200, margin 0.0070 | pass |
| `target_bias` | `drift__three_arm__ey_mid__outcome_drift` | positive | the three-arm law, the mean of arm mid: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | bias interval inside the equivalence margin | bias -0.000927 to 0.000398, margin 0.0064 | pass |
| `target_bias` | `drift__three_arm__ey_mid__untargeted_control` | control | the three-arm law, the mean of arm mid: the plug-in of the same fit without targeting, read against the spread of the targeted estimate | bias interval must fall entirely outside the margin | bias -0.0400 to -0.0400, margin 0.0064 | pass |
| `target_bias` | `drift__three_arm__or_low_vs_high__outcome_drift` | positive | the three-arm law, the log odds ratio of arms low and high: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | bias interval inside the equivalence margin | bias -0.0120 to -0.0025, margin 0.0457 | pass |
| `target_bias` | `drift__three_arm__or_low_vs_high__untargeted_control` | control | the three-arm law, the log odds ratio of arms low and high: the plug-in of the same fit without targeting, read against the spread of the targeted estimate | bias interval must fall entirely outside the margin | bias 1.2664 to 1.2664, margin 0.0457 | pass |
| `target_bias` | `drift__three_arm__or_low_vs_mid__outcome_drift` | positive | the three-arm law, the log odds ratio of arms low and mid: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | bias interval inside the equivalence margin | bias -0.0047 to 0.0034, margin 0.0395 | pass |
| `target_bias` | `drift__three_arm__or_low_vs_mid__untargeted_control` | control | the three-arm law, the log odds ratio of arms low and mid: the plug-in of the same fit without targeting, read against the spread of the targeted estimate | bias interval must fall entirely outside the margin | bias 0.6499 to 0.6499, margin 0.0395 | pass |
| `target_bias` | `drift__three_arm__or_mid_vs_high__outcome_drift` | positive | the three-arm law, the log odds ratio of arms mid and high: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | bias interval inside the equivalence margin | bias -0.0111 to -0.0021, margin 0.0434 | pass |
| `target_bias` | `drift__three_arm__or_mid_vs_high__untargeted_control` | control | the three-arm law, the log odds ratio of arms mid and high: the plug-in of the same fit without targeting, read against the spread of the targeted estimate | bias interval must fall entirely outside the margin | bias 0.6165 to 0.6165, margin 0.0434 | pass |
| `target_bias` | `drift__three_arm__rr_low_vs_high__outcome_drift` | positive | the three-arm law, the log risk ratio of arms low and high: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | bias interval inside the equivalence margin | bias -0.0044 to -0.000026, margin 0.0213 | pass |
| `target_bias` | `drift__three_arm__rr_low_vs_high__untargeted_control` | control | the three-arm law, the log risk ratio of arms low and high: the plug-in of the same fit without targeting, read against the spread of the targeted estimate | bias interval must fall entirely outside the margin | bias 0.5892 to 0.5892, margin 0.0213 | pass |
| `target_bias` | `drift__three_arm__rr_low_vs_mid__outcome_drift` | positive | the three-arm law, the log risk ratio of arms low and mid: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | bias interval inside the equivalence margin | bias -0.0031 to 0.0014, margin 0.0220 | pass |
| `target_bias` | `drift__three_arm__rr_low_vs_mid__untargeted_control` | control | the three-arm law, the log risk ratio of arms low and mid: the plug-in of the same fit without targeting, read against the spread of the targeted estimate | bias interval must fall entirely outside the margin | bias 0.3514 to 0.3514, margin 0.0220 | pass |
| `target_bias` | `drift__three_arm__rr_mid_vs_high__outcome_drift` | positive | the three-arm law, the log risk ratio of arms mid and high: TMLE with the outcome regression fixed at 0.5 and the true mechanisms | bias interval inside the equivalence margin | bias -0.0031 to 0.000260, margin 0.0162 | pass |
| `target_bias` | `drift__three_arm__rr_mid_vs_high__untargeted_control` | control | the three-arm law, the log risk ratio of arms mid and high: the plug-in of the same fit without targeting, read against the spread of the targeted estimate | bias interval must fall entirely outside the margin | bias 0.2378 to 0.2378, margin 0.0162 | pass |
| `target_bias` | `guarded__three_arm__ate_low_vs_mid__correctly_specified` | positive | the three-arm law, the difference of arms low and mid: DR-TMLE guarded for both nuisances, with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.000249 to 0.0016, margin 0.0090 | pass |
| `target_bias` | `guarded__three_arm__or_low_vs_mid__correctly_specified` | positive | the three-arm law, the log odds ratio of arms low and mid: DR-TMLE guarded for both nuisances, with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.0030 to 0.0047, margin 0.0374 | pass |
| `target_bias` | `guarded__three_arm__rr_low_vs_mid__correctly_specified` | positive | the three-arm law, the log risk ratio of arms low and mid: DR-TMLE guarded for both nuisances, with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.0021 to 0.0022, margin 0.0210 | pass |
| `target_bias` | `saturated__binary__ate__correctly_specified` | positive | the two-arm law, the difference of arms 1 and 0: TMLE with saturated logistic regressions fitted on the sample | bias interval inside the equivalence margin | bias -0.000816 to 0.000893, margin 0.0083 | pass |
| `target_bias` | `saturated__binary__ey0__correctly_specified` | positive | the two-arm law, the mean of arm 0: TMLE with saturated logistic regressions fitted on the sample | bias interval inside the equivalence margin | bias -0.000419 to 0.000852, margin 0.0062 | pass |
| `target_bias` | `saturated__binary__ey1__correctly_specified` | positive | the two-arm law, the mean of arm 1: TMLE with saturated logistic regressions fitted on the sample | bias interval inside the equivalence margin | bias -0.000312 to 0.000821, margin 0.0055 | pass |
| `target_bias` | `saturated__binary__or__correctly_specified` | positive | the two-arm law, the log odds ratio of arms 1 and 0: TMLE with saturated logistic regressions fitted on the sample | bias interval inside the equivalence margin | bias -0.0014 to 0.0058, margin 0.0349 | pass |
| `target_bias` | `saturated__binary__rr__correctly_specified` | positive | the two-arm law, the log risk ratio of arms 1 and 0: TMLE with saturated logistic regressions fitted on the sample | bias interval inside the equivalence margin | bias -0.000663 to 0.0032, margin 0.0188 | pass |
| `target_bias` | `saturated__three_arm__ate_low_vs_high__correctly_specified` | positive | the three-arm law, the difference of arms low and high: TMLE with saturated logistic regressions fitted on the sample | bias interval inside the equivalence margin | bias -0.000828 to 0.0012, margin 0.0097 | pass |
| `target_bias` | `saturated__three_arm__ate_low_vs_mid__correctly_specified` | positive | the three-arm law, the difference of arms low and mid: TMLE with saturated logistic regressions fitted on the sample | bias interval inside the equivalence margin | bias -0.000737 to 0.0011, margin 0.0090 | pass |
| `target_bias` | `saturated__three_arm__ate_mid_vs_high__correctly_specified` | positive | the three-arm law, the difference of arms mid and high: TMLE with saturated logistic regressions fitted on the sample | bias interval inside the equivalence margin | bias -0.000975 to 0.000938, margin 0.0093 | pass |
| `target_bias` | `saturated__three_arm__ey_high__correctly_specified` | positive | the three-arm law, the mean of arm high: TMLE with saturated logistic regressions fitted on the sample | bias interval inside the equivalence margin | bias -0.000886 to 0.000561, margin 0.0070 | pass |
| `target_bias` | `saturated__three_arm__ey_low__correctly_specified` | positive | the three-arm law, the mean of arm low: TMLE with saturated logistic regressions fitted on the sample | bias interval inside the equivalence margin | bias -0.000691 to 0.000716, margin 0.0068 | pass |
| `target_bias` | `saturated__three_arm__ey_mid__correctly_specified` | positive | the three-arm law, the mean of arm mid: TMLE with saturated logistic regressions fitted on the sample | bias interval inside the equivalence margin | bias -0.000795 to 0.000433, margin 0.0060 | pass |
| `target_bias` | `saturated__three_arm__or_low_vs_high__correctly_specified` | positive | the three-arm law, the log odds ratio of arms low and high: TMLE with saturated logistic regressions fitted on the sample | bias interval inside the equivalence margin | bias -0.0085 to 0.000492, margin 0.0435 | pass |
| `target_bias` | `saturated__three_arm__or_low_vs_mid__correctly_specified` | positive | the three-arm law, the log odds ratio of arms low and mid: TMLE with saturated logistic regressions fitted on the sample | bias interval inside the equivalence margin | bias -0.0051 to 0.0027, margin 0.0376 | pass |
| `target_bias` | `saturated__three_arm__or_mid_vs_high__correctly_specified` | positive | the three-arm law, the log odds ratio of arms mid and high: TMLE with saturated logistic regressions fitted on the sample | bias interval inside the equivalence margin | bias -0.0070 to 0.0014, margin 0.0409 | pass |
| `target_bias` | `saturated__three_arm__rr_low_vs_high__correctly_specified` | positive | the three-arm law, the log risk ratio of arms low and high: TMLE with saturated logistic regressions fitted on the sample | bias interval inside the equivalence margin | bias -0.0036 to 0.000643, margin 0.0207 | pass |
| `target_bias` | `saturated__three_arm__rr_low_vs_mid__correctly_specified` | positive | the three-arm law, the log risk ratio of arms low and mid: TMLE with saturated logistic regressions fitted on the sample | bias interval inside the equivalence margin | bias -0.0034 to 0.000926, margin 0.0211 | pass |
| `target_bias` | `saturated__three_arm__rr_mid_vs_high__correctly_specified` | positive | the three-arm law, the log risk ratio of arms mid and high: TMLE with saturated logistic regressions fitted on the sample | bias interval inside the equivalence margin | bias -0.0018 to 0.0013, margin 0.0152 | pass |
| `target_bias` | `tables__binary__ate__correctly_specified` | positive | the two-arm law, the difference of arms 1 and 0: TMLE with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.0013 to 0.000362, margin 0.0082 | pass |
| `target_bias` | `tables__binary__ey0__correctly_specified` | positive | the two-arm law, the mean of arm 0: TMLE with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.000279 to 0.000974, margin 0.0061 | pass |
| `target_bias` | `tables__binary__ey1__correctly_specified` | positive | the two-arm law, the mean of arm 1: TMLE with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.000693 to 0.000422, margin 0.0054 | pass |
| `target_bias` | `tables__binary__or__correctly_specified` | positive | the two-arm law, the log odds ratio of arms 1 and 0: TMLE with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.0036 to 0.0035, margin 0.0345 | pass |
| `target_bias` | `tables__binary__rr__correctly_specified` | positive | the two-arm law, the log risk ratio of arms 1 and 0: TMLE with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.0017 to 0.0021, margin 0.0186 | pass |
| `target_bias` | `tables__three_arm__ate_low_vs_high__correctly_specified` | positive | the three-arm law, the difference of arms low and high: TMLE with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.0019 to 0.000123, margin 0.0097 | pass |
| `target_bias` | `tables__three_arm__ate_low_vs_mid__correctly_specified` | positive | the three-arm law, the difference of arms low and mid: TMLE with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.0010 to 0.000804, margin 0.0090 | pass |
| `target_bias` | `tables__three_arm__ate_mid_vs_high__correctly_specified` | positive | the three-arm law, the difference of arms mid and high: TMLE with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.0017 to 0.000195, margin 0.0092 | pass |
| `target_bias` | `tables__three_arm__ey_high__correctly_specified` | positive | the three-arm law, the mean of arm high: TMLE with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.000411 to 0.0010, margin 0.0070 | pass |
| `target_bias` | `tables__three_arm__ey_low__correctly_specified` | positive | the three-arm law, the mean of arm low: TMLE with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.0013 to 0.000138, margin 0.0068 | pass |
| `target_bias` | `tables__three_arm__ey_mid__correctly_specified` | positive | the three-arm law, the mean of arm mid: TMLE with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.0010 to 0.000159, margin 0.0058 | pass |
| `target_bias` | `tables__three_arm__or_low_vs_high__correctly_specified` | positive | the three-arm law, the log odds ratio of arms low and high: TMLE with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.0131 to -0.0041, margin 0.0432 | pass |
| `target_bias` | `tables__three_arm__or_low_vs_mid__correctly_specified` | positive | the three-arm law, the log odds ratio of arms low and mid: TMLE with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.0064 to 0.0013, margin 0.0374 | pass |
| `target_bias` | `tables__three_arm__or_mid_vs_high__correctly_specified` | positive | the three-arm law, the log odds ratio of arms mid and high: TMLE with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.0102 to -0.0018, margin 0.0405 | pass |
| `target_bias` | `tables__three_arm__rr_low_vs_high__correctly_specified` | positive | the three-arm law, the log risk ratio of arms low and high: TMLE with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.0058 to -0.0016, margin 0.0206 | pass |
| `target_bias` | `tables__three_arm__rr_low_vs_mid__correctly_specified` | positive | the three-arm law, the log risk ratio of arms low and mid: TMLE with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.0045 to -0.000147, margin 0.0211 | pass |
| `target_bias` | `tables__three_arm__rr_mid_vs_high__correctly_specified` | positive | the three-arm law, the log risk ratio of arms mid and high: TMLE with the law's own nuisance tables | bias interval inside the equivalence margin | bias -0.0029 to 0.000173, margin 0.0150 | pass |
<!-- /generated -->

The interval cells and the bias cells of one fit setting read the same 10,000 draws of a law, so
the cells of one law and setting are not independent checks.

The untargeted controls show that the instrument sees a fit with no targeting. With the law's own
tables the untargeted estimate is unbiased and varies little, so its SE ratio lies far above the
band, at 5 to 11. These controls show nothing about a small error. The shrunken-SE and noise
controls carry the sharpness, at SE ratios near 0.70 and 0.71.

In the `drift` setting the untargeted estimate is a constant, so its own spread is 0. The
standardized bias of these controls therefore uses the spread of the targeted estimate on the same
draws.

The `mechanism_drift` cells of the guarded pair read robustness. The wrong mechanism lowers the
effective count of an arm, so most of these fits carry the sparse-arm status and read
experimental. A pass there says that the interval survives a wrong mechanism, and not that such a
fit is supported.

## Reported readings

The `common_error` rows show why evidence on a difference cannot support the means. They add one
standard deviation of the arm-1 mean to both means of the two-arm law. The difference does not move
and keeps its coverage. The coverage of the means falls to 0.8627 and 0.8177. The rows carry no
verdict.

## Sizing

Every size was fixed before the run. A pilot of 2,400 draws a setting, on a seed of its own, put the
probability that every gated cell passes together at 0.71 or more with 6,000 calibration
replications and at 0.97 or more with 10,000, so the study declares 10,000. The guarded cells with a wrong nuisance run
1,600 and the primary phase 2,000. The pilot is
`tests/studies/composite_tmle_targets_pilot.py`.

## Red-cell route

The study is registered under `reporting`, and no cell is red. The declared reading is in
`tests/canonical/composite_tmle_targets/regenerate.py`.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2000 | primary replications |
| `n` | 3000 | observations per replication |
| `independent_tests_passed` | 20 | truth tests passing |
| `independent_tests_total` | 20 | truth tests reported |
| `property_cells_passed` | 159 | gated property cells passing |
| `property_cells_total` | 159 | gated property cells reported |
| `max_standardized_bias` | 0.0435 | largest primary standardized bias |
| `min_coverage` | 0.9340 | lowest primary coverage |
| `properties[interval_calibration/saturated__binary__ey1__correctly_specified]:se_ratio` | 0.9867 | lowest SE ratio of the interval cells |
| `properties[interval_calibration/tables__binary__ey0__correctly_specified]:se_ratio` | 1.0133 | highest SE ratio of the interval cells |
| `properties[interval_calibration/saturated__binary__ey1__correctly_specified]:coverage` | 0.9450 | lowest coverage of the interval cells |
| `properties[interval_calibration/tables__three_arm__ate_low_vs_high__correctly_specified]:coverage` | 0.9553 | highest coverage of the interval cells |
| `properties[target_bias/tables__three_arm__or_low_vs_high__correctly_specified]:standardized_bias` | -0.0498 | largest standardized bias of the bias cells |
| `properties[target_bias/drift__three_arm__ey_mid__untargeted_control]:standardized_bias` | -1.5558 | smallest standardized bias of an untargeted control |
| `properties[common_error/tables__binary__ey0__one_sd_shift]:coverage` | 0.8627 | coverage of `ey0` after the common shift |
| `properties[common_error/tables__binary__ey1__one_sd_shift]:coverage` | 0.8177 | coverage of `ey1` after the common shift |
| `properties[common_error/tables__binary__ate__one_sd_shift]:coverage` | 0.9522 | coverage of `ate` after the common shift |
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
| `margin:type_i_ceiling` | 0.1000 | type-I upper bound. No cell of this study reads it |
| `margin:paired_difference` | 0.1500 | paired similarity margin in pooled SDs. No cell of this study reads it |
| `margin:rmse_noninferiority` | 1.1000 | RMSE-ratio noninferiority bound. No cell of this study reads it |
| `margin:coverage_noninferiority` | -0.0250 | coverage-difference noninferiority bound. No cell of this study reads it |
| `margin:calibration_noninferiority` | 0.0500 | calibration-excess noninferiority bound. No cell of this study reads it |
| `margin:minimum_power` | 0.8000 | minimum power lower bound. No cell of this study reads it |
| `margin:root_n_slope` | -0.5000 | expected root-n slope. No cell of this study reads it |
| `margin:root_n_slope_lower` | -0.6250 | root-n slope lower bound. No cell of this study reads it |
| `margin:root_n_slope_upper` | -0.3750 | root-n slope upper bound. No cell of this study reads it |
| `margin:excluded_slope` | -0.2500 | slower rate the interval must exclude. No cell of this study reads it |
| `margin:union_model_se_lower` | 0.1000 | union-model SE-ratio screen, lower limit |
| `margin:union_model_se_upper` | 10 | union-model SE-ratio screen, upper limit |
| `margin:shrunken_se_factor` | 0.7000 | negative-control SE multiplier |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 20 | the same bound, in primary replications |

## Limitations

- **Which labels the study supports.** On a binary outcome, in sample, with both the treatment and
  the outcome missing, it supports every arm functional of `TMLE` with two or three arms, and the
  `low` and `mid` pair of the three-arm guarded `DRTMLE`. A contrast that you build with
  `result.contrast(...)` stays experimental, because no cell scored it.
- **Two laws with a three-level covariate.** The nuisances are the exact tables, a constant outcome
  regression, or saturated regressions. Flexible learners are not measured. You
  [choose and check the learners](../../user-guide/methods-learners.md#choosing-and-checking-learners)
  for your data.
- **One sample size.** The study runs at n = 3,000 only. A smaller arm reads experimental by the
  sparse-arm rule.
- **Not covered.** Cross-fitting, weights, clusters, simultaneous bands, bootstrap intervals and
  outcomes that are not binary have no cell here.
- **No comparator** for the means and the ratios.

With a wrong treatment mechanism, most of the study's fits that compare arm codes 1 and 2 had an
arm below the sparse-arm floor. This is a robustness check.

The two-arm and three-arm designs each used one binary-outcome law with a three-level covariate
at n = 3,000. The nuisance fits used exact tables, saturated regressions or a constant outcome
regression. Neither design tested a flexible learner.

## Reproduction

`tests/canonical/composite_tmle_targets/regenerate.py` regenerates the study and states the run
form. It runs no reference process, because the study has no comparator. The manifest records the
seeds, the margins, the estimator configuration and the source and result hashes, and the run log
records the commit, the clean tree and the wall time.

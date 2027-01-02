# Clustered arm interval at few effective clusters

**Recorded before** the row-block [`GLM`](../nuisance-learners.md) and the closed form of the hazard
walk's score scale (X137), which move numbers by rounding. Ten replicates on both versions agree
within 1e-13 relative, so the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). 1,541 committed draws were fitted at both versions:
1,500 ordinary ones, 300 of each cell read, and 41 chosen because they may come near the floor. The
change moves 91 of them. It shifts an estimate by at most 0.0026 standard errors and a cell's
average standard error by less than 0.01 percent. No sampled interval changes whether it covers, so
the result stands.

This study checks the 95% interval of a clustered `TMLE` arm mean, difference or ATT where few clusters hold the
weight of an arm. The interval multiplies each arm's own part of the variance by a factor between 1 and 2 and reads
a Student $t$ at the smallest of four counts
([clustered arm estimates](../inference.md#clustered-arm-estimates)). The study asks whether that interval covers,
and whether its standard error is neither short nor wide. It reads the fits on both sides of the count floor
apart, where one cluster holds half of an arm's weight.

No canonical implementation is compared. No package known here gives these degrees of freedom for a cross-fitted
arm, and the zero-row equivalence artifact records the absence. `tests/unit/test_cluster_form.py` checks the rule
against a dense calculation.

## What was tested

Each law has a normal cluster covariate, a normal row covariate, a shared outcome term in each cluster and a binary
outcome. The treatment model is correct. The outcome model leaves out the interaction that the shared
term induces, which the correct treatment model covers.

| cell | clusters | treatment | kept fits |
| --- | --- | --- | --- |
| `site` | 80 of 25 | by cluster, steep in the cluster covariate | 80,000 |
| `siteu` | 80 of lognormal size, with a stronger shared term | as `site` | 80,000 |
| `site24` | 24 of 30 | by cluster | 80,000 |
| `within14` | 14 of 10 to 50, with an effect that varies by cluster | by row | 40,000 |
| `insample14` | as `within14`, fitted in sample | by row | 40,000 |
| `fold15` | 15 of 30, fold-evaluated, no ATT | by row | 40,000 |
| `thin` | 150 of 12 | by row, probability 0.7 in 40 clusters and 0.03 in the others | 40,000 |
| `weights` | 60 of 20, one lognormal weight a cluster | by row | 40,000 |
| `drtmle14` | as `within14`, `DRTMLE` with declared probabilities | by row | 4,000, no gate |

A *kept fit* returns an interval on every estimate. Samples are redrawn until one does, and each lost sample counts
as a miss in the lower coverage gate. Every fit uses `GLM` learners, and five folds in one split unless it is in sample.

| gate | rule |
| --- | --- |
| coverage, low | the exact 99% interval starts at 0.935 or more, over all the samples drawn |
| coverage, high | it ends at 0.98 or less, over the kept fits |
| SE ratio | the 99% bootstrap interval of the root-mean-square SE over the SD of the estimate lies inside [0.93, 1.07] |
| both sides of the floor, by-cluster cells | coverage at cluster counts under 2, and at counts from 2 to 3, starts at 0.935 or more |
| no jump, by-cluster cells | the median width over the uncorrected one at counts 1.7 to 2 is at most 1.3 times that at 2 to 2.3 |
| label | the `sparse_arm_plugin` status, or its note where another status comes first, is there exactly when the declared rule says so, in every fit |
| lost | at most 1.5% of the samples are lost |
| controls | on the same fits, the replaced rule, no factor, fewer constraints on the degrees of freedom and more of them each fail their gate on the declared side |

The verdicts are in
[`gates.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/clustered_arm_reference/gates.csv).
[`attempts.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/clustered_arm_reference/attempts.csv)
holds the lost samples,
[`counts.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/clustered_arm_reference/counts.csv)
the coverage and width by cluster count, and
[`references.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/clustered_arm_reference/references.csv)
the median of each term of the degrees of freedom and the share of labelled fits.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 15 clusters of 30 treated by row, fold-evaluated, n = 450 | `ate` | average treatment effect | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0054 to 0.0018 | 0.9520 | 0.9787 | pass |
| 15 clusters of 30 treated by row, fold-evaluated, n = 450 | `ey0` | counterfactual mean under no treatment | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0017 to 0.0048 | 0.9505 | 0.9674 | pass |
| 15 clusters of 30 treated by row, fold-evaluated, n = 450 | `ey1` | counterfactual mean under treatment | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0041 to 0.0036 | 0.9495 | 0.9790 | pass |
| 14 clusters of 10 to 50 treated by row, fitted in sample | `ate` | average treatment effect | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0045 to 0.0035 | 0.9395 | 0.9314 | pass |
| 14 clusters of 10 to 50 treated by row, fitted in sample | `att` | average effect on the treated | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0047 to 0.0034 | 0.9415 | 0.9405 | pass |
| 14 clusters of 10 to 50 treated by row, fitted in sample | `ey0` | counterfactual mean under no treatment | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0042 to 0.0030 | 0.9525 | 0.9541 | pass |
| 14 clusters of 10 to 50 treated by row, fitted in sample | `ey1` | counterfactual mean under treatment | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0054 to 0.0031 | 0.9505 | 0.9650 | pass |
| 80 clusters of 25 treated by cluster, steep propensity, n = 2,000 | `ate` | average treatment effect | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | 0.000577 to 0.0052 | 0.9665 | 0.9550 | pass |
| 80 clusters of 25 treated by cluster, steep propensity, n = 2,000 | `att` | average effect on the treated | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | 0.0011 to 0.0067 | 0.9415 | 0.9072 | pass |
| 80 clusters of 25 treated by cluster, steep propensity, n = 2,000 | `ey0` | counterfactual mean under no treatment | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0036 to 0.000067 | 0.9535 | 0.9453 | pass |
| 80 clusters of 25 treated by cluster, steep propensity, n = 2,000 | `ey1` | counterfactual mean under treatment | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.000728 to 0.0030 | 0.9560 | 0.9445 | pass |
| 24 clusters of 30 treated by cluster, n = 720 | `ate` | average treatment effect | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0032 to 0.0038 | 0.9755 | 0.9907 | pass |
| 24 clusters of 30 treated by cluster, n = 720 | `att` | average effect on the treated | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0030 to 0.0046 | 0.9615 | 0.9663 | pass |
| 24 clusters of 30 treated by cluster, n = 720 | `ey0` | counterfactual mean under no treatment | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0037 to 0.0020 | 0.9600 | 0.9739 | pass |
| 24 clusters of 30 treated by cluster, n = 720 | `ey1` | counterfactual mean under treatment | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0035 to 0.0024 | 0.9685 | 0.9642 | pass |
| 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000 | `ate` | average treatment effect | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0035 to 0.0049 | 0.9595 | 0.9118 | pass |
| 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000 | `att` | average effect on the treated | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0028 to 0.0069 | 0.9420 | 0.8889 | pass |
| 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000 | `ey0` | counterfactual mean under no treatment | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0036 to 0.0026 | 0.9600 | 0.9110 | pass |
| 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000 | `ey1` | counterfactual mean under treatment | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0030 to 0.0034 | 0.9600 | 0.8947 | pass |
| 150 clusters of 12 treated by row, treatment probability 0.7 in 40 clusters and 0.03 in the others, n = 1,800 | `ate` | average treatment effect | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0039 to 0.0029 | 0.9540 | 1.0214 | pass |
| 150 clusters of 12 treated by row, treatment probability 0.7 in 40 clusters and 0.03 in the others, n = 1,800 | `att` | average effect on the treated | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0040 to 0.0013 | 0.9430 | 0.9673 | pass |
| 150 clusters of 12 treated by row, treatment probability 0.7 in 40 clusters and 0.03 in the others, n = 1,800 | `ey0` | counterfactual mean under no treatment | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.000844 to 0.0011 | 0.9460 | 0.9835 | pass |
| 150 clusters of 12 treated by row, treatment probability 0.7 in 40 clusters and 0.03 in the others, n = 1,800 | `ey1` | counterfactual mean under treatment | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0036 to 0.0029 | 0.9570 | 1.0402 | pass |
| 60 clusters of 20 treated by row, one lognormal weight a cluster, n = 1,200 | `ate` | average treatment effect | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0034 to 0.000950 | 0.9650 | 0.9611 | pass |
| 60 clusters of 20 treated by row, one lognormal weight a cluster, n = 1,200 | `att` | average effect on the treated | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0031 to 0.0015 | 0.9680 | 0.9762 | pass |
| 60 clusters of 20 treated by row, one lognormal weight a cluster, n = 1,200 | `ey0` | counterfactual mean under no treatment | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0027 to 0.0013 | 0.9670 | 1.0084 | pass |
| 60 clusters of 20 treated by row, one lognormal weight a cluster, n = 1,200 | `ey1` | counterfactual mean under treatment | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0040 to 0.000189 | 0.9650 | 0.9738 | pass |
| 14 clusters of 10 to 50 treated by row | `ate` | average treatment effect | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0049 to 0.0028 | 0.9575 | 0.9998 | pass |
| 14 clusters of 10 to 50 treated by row | `att` | average effect on the treated | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0052 to 0.0028 | 0.9580 | 1.0005 | pass |
| 14 clusters of 10 to 50 treated by row | `ey0` | counterfactual mean under no treatment | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0038 to 0.0033 | 0.9490 | 0.9816 | pass |
| 14 clusters of 10 to 50 treated by row | `ey1` | counterfactual mean under treatment | `cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise | -0.0055 to 0.0028 | 0.9530 | 1.0042 | pass |
<!-- /generated -->

## Theory properties

The SE ratio printed here divides the mean SE by the SD. On a few degrees of freedom it reads below
the gated root-mean-square ratio, because the mean of a square root is below the root of the mean.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `clustered_arm_calibration` | `drtmle14__ate__shipped` | diagnostic | 14 clusters of 10 to 50 treated by row, `DRTMLE` with declared treatment probabilities; the ATE: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9445 to 0.9619, mean-SE ratio 0.9986 | reported |
| `clustered_arm_calibration` | `drtmle14__ey0__shipped` | diagnostic | 14 clusters of 10 to 50 treated by row, `DRTMLE` with declared treatment probabilities; the control mean: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9377 to 0.9562, mean-SE ratio 1.0001 | reported |
| `clustered_arm_calibration` | `drtmle14__ey1__shipped` | diagnostic | 14 clusters of 10 to 50 treated by row, `DRTMLE` with declared treatment probabilities; the treated mean: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9388 to 0.9571, mean-SE ratio 0.9949 | reported |
| `clustered_arm_calibration` | `fold15__ate__shipped` | positive | 15 clusters of 30 treated by row, fold-evaluated, n = 450; the ATE: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9477 to 0.9533, mean-SE ratio 0.9752 | pass |
| `clustered_arm_calibration` | `fold15__ey0__shipped` | positive | 15 clusters of 30 treated by row, fold-evaluated, n = 450; the control mean: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9455 to 0.9512, mean-SE ratio 0.9805 | pass |
| `clustered_arm_calibration` | `fold15__ey1__shipped` | positive | 15 clusters of 30 treated by row, fold-evaluated, n = 450; the treated mean: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9454 to 0.9512, mean-SE ratio 0.9791 | pass |
| `clustered_arm_calibration` | `insample14__ate__shipped` | positive | 14 clusters of 10 to 50 treated by row, fitted in sample; the ATE: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9468 to 0.9524, mean-SE ratio 0.9696 | pass |
| `clustered_arm_calibration` | `insample14__att__shipped` | positive | 14 clusters of 10 to 50 treated by row, fitted in sample; the ATT: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9489 to 0.9544, mean-SE ratio 0.9745 | pass |
| `clustered_arm_calibration` | `insample14__ey0__shipped` | positive | 14 clusters of 10 to 50 treated by row, fitted in sample; the control mean: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9466 to 0.9523, mean-SE ratio 0.9827 | pass |
| `clustered_arm_calibration` | `insample14__ey1__shipped` | positive | 14 clusters of 10 to 50 treated by row, fitted in sample; the treated mean: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9442 to 0.9500, mean-SE ratio 0.9804 | pass |
| `clustered_arm_calibration` | `site24__ate__arms` | control | 24 clusters of 30 treated by cluster, n = 720; the ATE: the smallest degrees of freedom over the arms | control: coverage is too high | coverage 0.9918 to 0.9933, mean-SE ratio 0.9902 | pass |
| `clustered_arm_calibration` | `site24__ate__former` | control | 24 clusters of 30 treated by cluster, n = 720; the ATE: the rule the reported one replaced | control: the SE ratio is too high, and the width jumps at the count floor | coverage 0.9877 to 0.9896, mean-SE ratio 1.1319 | pass |
| `clustered_arm_calibration` | `site24__ate__half` | control | 24 clusters of 30 treated by cluster, n = 720; the ATE: half the reported degrees of freedom | control: coverage is too high | coverage 0.9912 to 0.9928, mean-SE ratio 0.9902 | pass |
| `clustered_arm_calibration` | `site24__ate__plain` | diagnostic | 24 clusters of 30 treated by cluster, n = 720; the ATE: no factor, at the cluster reference and the row count | none. The row is a diagnostic and states no verdict | coverage 0.9277 to 0.9324, mean-SE ratio 0.8584 | reported |
| `clustered_arm_calibration` | `site24__ate__shipped` | positive | 24 clusters of 30 treated by cluster, n = 720; the ATE: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost; coverage at least 0.935 at cluster counts under 2 and in 2 to 3, and a width that does not jump at 2 | coverage 0.9723 to 0.9752, mean-SE ratio 0.9902 | pass |
| `clustered_arm_calibration` | `site24__att__arms` | control | 24 clusters of 30 treated by cluster, n = 720; the ATT: the smallest degrees of freedom over the arms | control: coverage is too high | coverage 0.9923 to 0.9939, mean-SE ratio 0.9558 | pass |
| `clustered_arm_calibration` | `site24__att__former` | control | 24 clusters of 30 treated by cluster, n = 720; the ATT: the rule the reported one replaced | control: the SE ratio is too high, and the width jumps at the count floor | coverage 0.9855 to 0.9876, mean-SE ratio 1.0863 | pass |
| `clustered_arm_calibration` | `site24__att__plain` | diagnostic | 24 clusters of 30 treated by cluster, n = 720; the ATT: no factor, at the cluster reference and the row count | none. The row is a diagnostic and states no verdict | coverage 0.9251 to 0.9298, mean-SE ratio 0.8336 | reported |
| `clustered_arm_calibration` | `site24__att__shipped` | positive | 24 clusters of 30 treated by cluster, n = 720; the ATT: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost; coverage at least 0.935 at cluster counts under 2 and in 2 to 3, and a width that does not jump at 2 | coverage 0.9560 to 0.9596, mean-SE ratio 0.9558 | **fail** |
| `clustered_arm_calibration` | `site24__ey0__former` | control | 24 clusters of 30 treated by cluster, n = 720; the control mean: the rule the reported one replaced | control: the SE ratio is too high, and the width jumps at the count floor | coverage 0.9784 to 0.9810, mean-SE ratio 1.1582 | pass |
| `clustered_arm_calibration` | `site24__ey0__plain` | diagnostic | 24 clusters of 30 treated by cluster, n = 720; the control mean: no factor, at the cluster reference and the row count | none. The row is a diagnostic and states no verdict | coverage 0.9322 to 0.9367, mean-SE ratio 0.8775 | reported |
| `clustered_arm_calibration` | `site24__ey0__shipped` | positive | 24 clusters of 30 treated by cluster, n = 720; the control mean: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost; coverage at least 0.935 at cluster counts under 2 and in 2 to 3, and a width that does not jump at 2 | coverage 0.9642 to 0.9675, mean-SE ratio 0.9682 | pass |
| `clustered_arm_calibration` | `site24__ey0__whole` | diagnostic | 24 clusters of 30 treated by cluster, n = 720; the control mean: the factor on the whole variance | none. The row is a diagnostic and states no verdict | coverage 0.9697 to 0.9727, mean-SE ratio 1.0138 | reported |
| `clustered_arm_calibration` | `site24__ey1__former` | control | 24 clusters of 30 treated by cluster, n = 720; the treated mean: the rule the reported one replaced | control: the SE ratio is too high, and the width jumps at the count floor | coverage 0.9787 to 0.9813, mean-SE ratio 1.1643 | pass |
| `clustered_arm_calibration` | `site24__ey1__plain` | diagnostic | 24 clusters of 30 treated by cluster, n = 720; the treated mean: no factor, at the cluster reference and the row count | none. The row is a diagnostic and states no verdict | coverage 0.9333 to 0.9378, mean-SE ratio 0.8808 | reported |
| `clustered_arm_calibration` | `site24__ey1__shipped` | positive | 24 clusters of 30 treated by cluster, n = 720; the treated mean: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost; coverage at least 0.935 at cluster counts under 2 and in 2 to 3, and a width that does not jump at 2 | coverage 0.9657 to 0.9689, mean-SE ratio 0.9722 | pass |
| `clustered_arm_calibration` | `site24__ey1__whole` | diagnostic | 24 clusters of 30 treated by cluster, n = 720; the treated mean: the factor on the whole variance | none. The row is a diagnostic and states no verdict | coverage 0.9709 to 0.9739, mean-SE ratio 1.0187 | reported |
| `clustered_arm_calibration` | `site__ate__arms` | control | 80 clusters of 25 treated by cluster, steep propensity, n = 2,000; the ATE: the smallest degrees of freedom over the arms | control: coverage is too high | coverage 0.9849 to 0.9871, mean-SE ratio 0.9625 | pass |
| `clustered_arm_calibration` | `site__ate__former` | control | 80 clusters of 25 treated by cluster, steep propensity, n = 2,000; the ATE: the rule the reported one replaced | control: the SE ratio is too high, and the width jumps at the count floor | coverage 0.9664 to 0.9696, mean-SE ratio 1.0759 | pass |
| `clustered_arm_calibration` | `site__ate__plain` | control | 80 clusters of 25 treated by cluster, steep propensity, n = 2,000; the ATE: no factor, at the cluster reference and the row count | control: the SE ratio and the coverage are too low | coverage 0.9005 to 0.9059, mean-SE ratio 0.8451 | pass |
| `clustered_arm_calibration` | `site__ate__shipped` | positive | 80 clusters of 25 treated by cluster, steep propensity, n = 2,000; the ATE: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost; coverage at least 0.935 at cluster counts under 2 and in 2 to 3, and a width that does not jump at 2 | coverage 0.9618 to 0.9652, mean-SE ratio 0.9625 | pass |
| `clustered_arm_calibration` | `site__att__arms` | diagnostic | 80 clusters of 25 treated by cluster, steep propensity, n = 2,000; the ATT: the smallest degrees of freedom over the arms | none. The row is a diagnostic and states no verdict | coverage 0.9779 to 0.9805, mean-SE ratio 0.9172 | reported |
| `clustered_arm_calibration` | `site__att__former` | control | 80 clusters of 25 treated by cluster, steep propensity, n = 2,000; the ATT: the rule the reported one replaced | control: the SE ratio is too high, and the width jumps at the count floor | coverage 0.9487 to 0.9526, mean-SE ratio 1.0332 | pass |
| `clustered_arm_calibration` | `site__att__plain` | control | 80 clusters of 25 treated by cluster, steep propensity, n = 2,000; the ATT: no factor, at the cluster reference and the row count | control: the SE ratio and the coverage are too low | coverage 0.8728 to 0.8788, mean-SE ratio 0.7861 | pass |
| `clustered_arm_calibration` | `site__att__reference` | control | 80 clusters of 25 treated by cluster, steep propensity, n = 2,000; the ATT: the factor, at the cluster reference and the row count | control: coverage is too low | coverage 0.9115 to 0.9166, mean-SE ratio 0.9172 | pass |
| `clustered_arm_calibration` | `site__att__shipped` | positive | 80 clusters of 25 treated by cluster, steep propensity, n = 2,000; the ATT: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost; coverage at least 0.935 at cluster counts under 2 and in 2 to 3, and a width that does not jump at 2 | coverage 0.9463 to 0.9504, mean-SE ratio 0.9172 | pass |
| `clustered_arm_calibration` | `site__ey0__former` | control | 80 clusters of 25 treated by cluster, steep propensity, n = 2,000; the control mean: the rule the reported one replaced | control: the SE ratio is too high, and the width jumps at the count floor | coverage 0.9558 to 0.9595, mean-SE ratio 1.0928 | pass |
| `clustered_arm_calibration` | `site__ey0__plain` | control | 80 clusters of 25 treated by cluster, steep propensity, n = 2,000; the control mean: no factor, at the cluster reference and the row count | control: the SE ratio and the coverage are too low | coverage 0.9057 to 0.9109, mean-SE ratio 0.8613 | pass |
| `clustered_arm_calibration` | `site__ey0__shipped` | positive | 80 clusters of 25 treated by cluster, steep propensity, n = 2,000; the control mean: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost; coverage at least 0.935 at cluster counts under 2 and in 2 to 3, and a width that does not jump at 2 | coverage 0.9535 to 0.9572, mean-SE ratio 0.9495 | pass |
| `clustered_arm_calibration` | `site__ey1__former` | control | 80 clusters of 25 treated by cluster, steep propensity, n = 2,000; the treated mean: the rule the reported one replaced | control: the SE ratio is too high, and the width jumps at the count floor | coverage 0.9564 to 0.9601, mean-SE ratio 1.0947 | pass |
| `clustered_arm_calibration` | `site__ey1__plain` | control | 80 clusters of 25 treated by cluster, steep propensity, n = 2,000; the treated mean: no factor, at the cluster reference and the row count | control: the SE ratio and the coverage are too low | coverage 0.9067 to 0.9120, mean-SE ratio 0.8645 | pass |
| `clustered_arm_calibration` | `site__ey1__shipped` | positive | 80 clusters of 25 treated by cluster, steep propensity, n = 2,000; the treated mean: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost; coverage at least 0.935 at cluster counts under 2 and in 2 to 3, and a width that does not jump at 2 | coverage 0.9537 to 0.9575, mean-SE ratio 0.9521 | pass |
| `clustered_arm_calibration` | `siteu__ate__arms` | control | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the ATE: the smallest degrees of freedom over the arms | control: coverage is too high | coverage 0.9891 to 0.9909, mean-SE ratio 0.9483 | pass |
| `clustered_arm_calibration` | `siteu__ate__former` | control | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the ATE: the rule the reported one replaced | control: the SE ratio is too high, and the width jumps at the count floor | coverage 0.9761 to 0.9788, mean-SE ratio 1.0831 | pass |
| `clustered_arm_calibration` | `siteu__ate__half` | control | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the ATE: half the reported degrees of freedom | control: coverage is too high | coverage 0.9832 to 0.9855, mean-SE ratio 0.9483 | pass |
| `clustered_arm_calibration` | `siteu__ate__plain` | control | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the ATE: no factor, at the cluster reference and the row count | control: the SE ratio and the coverage are too low | coverage 0.8983 to 0.9037, mean-SE ratio 0.8165 | pass |
| `clustered_arm_calibration` | `siteu__ate__shipped` | positive | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the ATE: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost; coverage at least 0.935 at cluster counts under 2 and in 2 to 3, and a width that does not jump at 2 | coverage 0.9638 to 0.9671, mean-SE ratio 0.9483 | pass |
| `clustered_arm_calibration` | `siteu__att__arms` | control | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the ATT: the smallest degrees of freedom over the arms | control: coverage is too high | coverage 0.9843 to 0.9865, mean-SE ratio 0.9083 | pass |
| `clustered_arm_calibration` | `siteu__att__former` | control | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the ATT: the rule the reported one replaced | control: the SE ratio is too high, and the width jumps at the count floor | coverage 0.9636 to 0.9669, mean-SE ratio 1.0341 | pass |
| `clustered_arm_calibration` | `siteu__att__matched` | control | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the ATT: the factor, without the degrees of freedom of the deciding clusters | control: coverage is too low | coverage 0.9322 to 0.9367, mean-SE ratio 0.9083 | pass |
| `clustered_arm_calibration` | `siteu__att__plain` | control | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the ATT: no factor, at the cluster reference and the row count | control: the SE ratio and the coverage are too low | coverage 0.8814 to 0.8872, mean-SE ratio 0.7777 | pass |
| `clustered_arm_calibration` | `siteu__att__reference` | control | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the ATT: the factor, at the cluster reference and the row count | control: coverage is too low | coverage 0.9181 to 0.9231, mean-SE ratio 0.9083 | pass |
| `clustered_arm_calibration` | `siteu__att__shipped` | positive | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the ATT: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost; coverage at least 0.935 at cluster counts under 2 and in 2 to 3, and a width that does not jump at 2 | coverage 0.9444 to 0.9485, mean-SE ratio 0.9083 | pass |
| `clustered_arm_calibration` | `siteu__ey0__former` | control | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the control mean: the rule the reported one replaced | control: the SE ratio is too high, and the width jumps at the count floor | coverage 0.9620 to 0.9654, mean-SE ratio 1.0840 | pass |
| `clustered_arm_calibration` | `siteu__ey0__plain` | control | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the control mean: no factor, at the cluster reference and the row count | control: the SE ratio and the coverage are too low | coverage 0.8955 to 0.9011, mean-SE ratio 0.8189 | pass |
| `clustered_arm_calibration` | `siteu__ey0__shipped` | positive | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the control mean: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost; coverage at least 0.935 at cluster counts under 2 and in 2 to 3, and a width that does not jump at 2 | coverage 0.9605 to 0.9640, mean-SE ratio 0.9281 | pass |
| `clustered_arm_calibration` | `siteu__ey1__former` | control | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the treated mean: the rule the reported one replaced | control: the SE ratio is too high, and the width jumps at the count floor | coverage 0.9606 to 0.9641, mean-SE ratio 1.0833 | pass |
| `clustered_arm_calibration` | `siteu__ey1__plain` | control | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the treated mean: no factor, at the cluster reference and the row count | control: the SE ratio and the coverage are too low | coverage 0.8960 to 0.9015, mean-SE ratio 0.8183 | pass |
| `clustered_arm_calibration` | `siteu__ey1__reference` | control | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the treated mean: the factor, at the cluster reference and the row count | control: coverage is too low | coverage 0.9279 to 0.9326, mean-SE ratio 0.9277 | pass |
| `clustered_arm_calibration` | `siteu__ey1__shipped` | positive | 80 clusters of unequal size treated by cluster, steep propensity, a strong shared outcome term, mean n = 2,000; the treated mean: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost; coverage at least 0.935 at cluster counts under 2 and in 2 to 3, and a width that does not jump at 2 | coverage 0.9595 to 0.9630, mean-SE ratio 0.9277 | pass |
| `clustered_arm_calibration` | `thin__ate__shipped` | positive | 150 clusters of 12 treated by row, treatment probability 0.7 in 40 clusters and 0.03 in the others, n = 1,800; the ATE: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9503 to 0.9557, mean-SE ratio 1.0142 | pass |
| `clustered_arm_calibration` | `thin__att__shipped` | positive | 150 clusters of 12 treated by row, treatment probability 0.7 in 40 clusters and 0.03 in the others, n = 1,800; the ATT: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9477 to 0.9533, mean-SE ratio 0.9974 | pass |
| `clustered_arm_calibration` | `thin__ey0__shipped` | positive | 150 clusters of 12 treated by row, treatment probability 0.7 in 40 clusters and 0.03 in the others, n = 1,800; the control mean: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9447 to 0.9505, mean-SE ratio 0.9941 | pass |
| `clustered_arm_calibration` | `thin__ey1__shipped` | positive | 150 clusters of 12 treated by row, treatment probability 0.7 in 40 clusters and 0.03 in the others, n = 1,800; the treated mean: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9509 to 0.9564, mean-SE ratio 1.0147 | pass |
| `clustered_arm_calibration` | `weights__ate__shipped` | positive | 60 clusters of 20 treated by row, one lognormal weight a cluster, n = 1,200; the ATE: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9615 to 0.9663, mean-SE ratio 0.9877 | pass |
| `clustered_arm_calibration` | `weights__att__shipped` | positive | 60 clusters of 20 treated by row, one lognormal weight a cluster, n = 1,200; the ATT: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9658 to 0.9703, mean-SE ratio 0.9969 | pass |
| `clustered_arm_calibration` | `weights__ey0__shipped` | positive | 60 clusters of 20 treated by row, one lognormal weight a cluster, n = 1,200; the control mean: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9609 to 0.9657, mean-SE ratio 0.9853 | pass |
| `clustered_arm_calibration` | `weights__ey1__shipped` | positive | 60 clusters of 20 treated by row, one lognormal weight a cluster, n = 1,200; the treated mean: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9607 to 0.9655, mean-SE ratio 0.9939 | pass |
| `clustered_arm_calibration` | `within14__ate__shipped` | positive | 14 clusters of 10 to 50 treated by row; the ATE: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9493 to 0.9548, mean-SE ratio 0.9767 | pass |
| `clustered_arm_calibration` | `within14__att__shipped` | positive | 14 clusters of 10 to 50 treated by row; the ATT: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9542 to 0.9595, mean-SE ratio 0.9924 | pass |
| `clustered_arm_calibration` | `within14__ey0__shipped` | positive | 14 clusters of 10 to 50 treated by row; the control mean: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9453 to 0.9510, mean-SE ratio 0.9817 | pass |
| `clustered_arm_calibration` | `within14__ey1__shipped` | positive | 14 clusters of 10 to 50 treated by row; the treated mean: the reported interval | coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of the attempts lost | coverage 0.9466 to 0.9523, mean-SE ratio 0.9875 | pass |
<!-- /generated -->

## Result

253 of the 254 gates pass. The gated root-mean-square SE ratio is 0.974 to 1.032 on every law. The
rule that this one replaced reads 1.118 to 1.227 on the same fits of the three by-cluster laws, and
its interval widens 5.6 to 6.6 times where the cluster count crosses 2. The new interval widens 1.05
to 1.15 times there. Without the factor the SE ratio falls to 0.819 to 0.887 on `site` and `siteu`,
and coverage to 0.876 to 0.909.

**The red gate.** On `site24` the ATT covers 0.9363 at cluster counts under 2, and its 99% interval
starts at 0.9325 against a bar of 0.935. The study declared this red before the run. The whole
shortfall sits at counts under 1.3, where one cluster holds nearly the whole reference arm.

| `site24` ATT, cluster count | fits | coverage (99% interval) |
| --- | --- | --- |
| under 1.3 | 15,556 | 0.9105 (0.9045 to 0.9163) |
| 1.3 to 2 | 13,022 | 0.9671 (0.9629 to 0.9710) |
| 2 to 3 | 13,904 | 0.9692 (0.9652 to 0.9729) |

The ATE and the arm means pass on the same fits. Each of these ATT fits is `experimental`, and its
reason says that one row or cluster holds most of the arm. The status itself is
`few_cluster_estimand_plugin`, which comes first. [`X313-one-cluster-arm`](../../roadmap.md#red-cell-owners) owns the cell.

`siteu`, with 80 clusters, has the same shortfall. At counts under 1.3 its ATT covers 0.924 (0.917 to
0.930) on 11,360 fits. Its gate passes, because the gate reads all the counts under 2 together.

**Average coverage hides short intervals at high counts.** On `site` and `siteu` the ATT covers 0.948
and 0.946 over all the fits, and the arm means more. By count, both intervals are short where the count
is high, and no gate reads that part. The study declared this before the run, except for the
arm means of `siteu`. The table leaves out counts of 2 to 3, which have a gate. The replaced rule on
the same fits is in brackets.

| cluster count | `site` ATT | `siteu` ATT | `site` arm means | `siteu` arm means |
| --- | --- | --- | --- | --- |
| under 1.3 | 0.968 (1.000) | 0.924 (1.000) | 0.990 to 0.991 (1.000) | 0.990 (1.000) |
| 1.3 to 2 | 0.981 (1.000) | 0.971 (1.000) | 0.996 (1.000) | 0.995 to 0.996 (1.000) |
| 3 to 5 | 0.939 (0.930) | 0.941 (0.945) | 0.966 to 0.967 (0.963 to 0.964) | 0.966 to 0.967 (0.957 to 0.960) |
| 5 to 8 | 0.921 (0.920) | 0.924 (0.935) | 0.944 to 0.947 (0.945 to 0.948) | 0.945 (0.946 to 0.947) |
| 8 or more | 0.922 (0.926) | 0.938 (0.950) | 0.936 to 0.937 (0.942) | 0.938 to 0.940 (0.945 to 0.949) |

At counts of 3 or more the ATT covers 0.929 on `site` and 0.935 on `siteu`. The replaced rule covers
0.925 and 0.942 there. So on `site` the shortfall is older than the change, and on `siteu` about half
of it is new. At counts of 8 or more the arm means cover 0.936 to 0.940, 0.5 to 0.9 points less than
under the replaced rule. No label warns at these counts.
[F44](../../roadmap.md#f44-inverse-propensity-arm-intervals-below-the-support-floor) part (d) holds
both.

**The label is common on these laws.** It sits on 25% to 36% of the ATE and ATT fits of the three
by-cluster laws, and on 14% to 21% of their arm means. In every fit it is there exactly when the
declared rule says so. In sample, 66% to 97% of the fits carry it, because that floor is 160 rows.

`DRTMLE` with declared probabilities covers 0.948 to 0.954 on `drtmle14`, which has no gate.

## Fitting failures

No kept fit failed. On `site24` 0.7% of the samples were lost, because a fold separated the
treatment. On `weights` 0.7% were lost to a withheld interval, on `drtmle14` 0.25%, and on `siteu` 2
of 80,002.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2000 | primary replications |
| `n` | 2000 | observations per primary replication |
| `max_standardized_bias` | 0.0803 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9395 | lowest measured primary coverage |
| `independent_tests_total` | 31 | implementation-estimand tests against known truth |
| `independent_tests_passed` | 31 | of those, passing |
| `property_cells_total` | 62 | property cells with a verdict |
| `property_cells_passed` | 61 | of those, passing |
| `property_cells_reported` | 10 | property cells reported without a verdict |
| `subject_failures` | 0 | primary replications lost to a fitting failure |
| `properties[clustered_arm_calibration/site__ate__shipped]:coverage` | 0.9635 | `site`, ATE, coverage |
| `properties[clustered_arm_calibration/site__att__shipped]:coverage` | 0.9484 | `site`, ATT, coverage |
| `properties[clustered_arm_calibration/site__ey1__shipped]:coverage` | 0.9556 | `site`, treated mean, coverage |
| `properties[clustered_arm_calibration/site__ey0__shipped]:coverage` | 0.9554 | `site`, control mean, coverage |
| `properties[clustered_arm_calibration/siteu__ate__shipped]:coverage` | 0.9655 | `siteu`, ATE, coverage |
| `properties[clustered_arm_calibration/siteu__att__shipped]:coverage` | 0.9465 | `siteu`, ATT, coverage |
| `properties[clustered_arm_calibration/siteu__ey1__shipped]:coverage` | 0.9613 | `siteu`, treated mean, coverage |
| `properties[clustered_arm_calibration/siteu__ey0__shipped]:coverage` | 0.9623 | `siteu`, control mean, coverage |
| `properties[clustered_arm_calibration/site24__ate__shipped]:coverage` | 0.9738 | `site24`, ATE, coverage |
| `properties[clustered_arm_calibration/site24__att__shipped]:coverage` | 0.9578 | `site24`, ATT, coverage |
| `properties[clustered_arm_calibration/site24__ey1__shipped]:coverage` | 0.9674 | `site24`, treated mean, coverage |
| `properties[clustered_arm_calibration/site24__ey0__shipped]:coverage` | 0.9659 | `site24`, control mean, coverage |
| `properties[clustered_arm_calibration/site__att__reference]:coverage` | 0.9141 | `site`, ATT, coverage, factor at the cluster reference |
| `properties[clustered_arm_calibration/siteu__att__reference]:coverage` | 0.9206 | `siteu`, ATT, coverage, factor at the cluster reference |
| `properties[clustered_arm_calibration/siteu__ey1__reference]:coverage` | 0.9303 | `siteu`, treated mean, coverage, factor at the cluster reference |
| `properties[clustered_arm_calibration/siteu__att__matched]:coverage` | 0.9345 | `siteu`, ATT, coverage, without the deciding clusters |
| `properties[clustered_arm_calibration/site__att__plain]:coverage` | 0.8759 | `site`, ATT, coverage, without the factor |
| `properties[clustered_arm_calibration/site__ey1__plain]:coverage` | 0.9094 | `site`, treated mean, coverage, without the factor |
| `properties[clustered_arm_calibration/site__ate__arms]:coverage` | 0.9860 | `site`, ATE, coverage, smallest df over the arms |
| `properties[clustered_arm_calibration/drtmle14__ate__shipped]:coverage` | 0.9537 | `drtmle14`, ATE, coverage |
| `properties[clustered_arm_calibration/drtmle14__ey1__shipped]:coverage` | 0.9485 | `drtmle14`, treated mean, coverage |
| `properties[clustered_arm_calibration/drtmle14__ey0__shipped]:coverage` | 0.9475 | `drtmle14`, control mean, coverage |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:standardized_bias` | 0.2500 | bias margin of the generic accuracy row, in empirical standard deviations |
| `margin:alpha` | 0.0500 | nominal size of the intervals |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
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
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:subject_failure_bound` | 0 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 0 | the same bound, in primary replications |
| `margin:type_i_ceiling` | 0.1000 | the rate a size cell must bound |

## Limitations

| limit | what it means for use |
| --- | --- |
| one cluster holds nearly the whole reference arm | an ATT interval covers 0.911 there at 24 clusters and 0.924 at 80 unequal ones. The estimate is `experimental`, and its reason says that one row or cluster holds most of the arm |
| ATT with the treatment assigned by cluster, at counts of 3 or more | the interval covers about 0.92 to 0.94 on two of the three laws. No label warns of it |
| arm means with the treatment assigned by cluster, at counts of 8 or more | the interval covers 0.936 to 0.940 on two of the three laws. No label warns of it |
| over-coverage at low counts | at counts under 3, by-cluster intervals of the ATE and the arm means cover 0.972 to 0.994, so they are wider than they need to be |
| treatment model | a `GLM`, correct for its law. No other learner is measured |
| outcomes | binary, without missing values |
| splits | one split of five folds, or none. Repeated splits are not measured here |
| cluster count | 14 to 150 clusters. Fewer are measured in the [few-cluster studies](../../roadmap.md#f28-finite-sample-limits-of-clustered-intervals) |

## Scope of the checks

The ATT check at 24 sites concerns a different population from the checks of marginal arm means
and differences.

## Reproduction

`tests/canonical/clustered_arm_reference/regenerate.py` is the run. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/clustered_arm_reference/manifest.json)
records the commit, the seeds and the artifact hashes, and
[`properties.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/clustered_arm_reference/properties.csv)
holds every cell's measured row.


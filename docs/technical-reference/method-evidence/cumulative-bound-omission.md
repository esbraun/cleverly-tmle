# Intervals that a cumulative bound makes too narrow

**Recorded before** the [outcome floor](../point-treatment-tmle.md#the-outcome-floor) that targeting
resolves from the outcome (X337). A paired screen of the first five draws of each cell at both
versions moves each estimate by less than 0.0001 standard errors and a cell's average standard error
by less than 0.01 percent, and changes the coverage of no interval, so the result stands. The
[recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

This study checks when {class}`~cleverly.longitudinal.LTMLE` and
{class}`~cleverly.longitudinal.SDR` withhold an interval because their cumulative bound clips rows. An
estimate reports no interval when its bound ratio is below 0.95 and its omission reach is at least
0.65, both defined in
[finite-sample choices](../longitudinal-tmle.md#finite-sample-choices-that-are-part-of-the-algorithm).
The former rule withheld an interval when the bound clipped more than 5% of a scored row set. No
external package ships either rule, so no implementation is compared, and the zero-row equivalence
artifact records the absence.

## What was tested

Each draw is fitted twice with one seed: at the bound of its cell (`bounded`) and at `(1e-6, 1)`
(`open`), which clips no row. So each comparison is paired. In two cells the arms differ by more than the
bound, because a learner there predicts exactly 0: the `open` fit of `z1` is in sample with a tree of two
leaves, and that of `r4` is in sample. The laws are simulated, and their truths
are finite sums or integrals.

| cells | what they are | what must hold |
| --- | --- | --- |
| `c1` to `c6`, `s1`, `p1`, `z1` | the clipping makes the interval too narrow, or in `c5`, `s1` and `z1` mostly off centre | the clipped fit covers under 0.90 and at least 0.03 less than the unclipped one, and at least 0.99 of the intervals are withheld |
| `k1` to `k3` | rows are clipped at little cost | at least 0.95 of the intervals are shown, and they cover at least 0.925 and at most 0.015 less than the unclipped fit |
| `e1`, `e2` | the ratio lies near its cut | between 0.15 and 0.85 of the intervals are shown, and they cover as for `k1` to `k3` |
| `k4` | 30 clusters, a design of [few-cluster-longitudinal-designs](few-cluster-longitudinal-designs.md) where the ratio alone withholds intervals that cover | at least 0.95 are shown and cover at least 0.90, and so do the ones that the ratio alone would withhold |
| `b1` | a group of 0.1% just under the bound and one of 1.2% far under it, with a wrong outcome model | between 0.15 and 0.85 are shown and cover at least 0.90, and so do the ones that the ratio alone would withhold |
| `a1_*` | the near-violation law of the [rate-based bound study](cumulative-bound-rate.md) under `"auto"` | at least 0.90 of the intervals are withheld |
| `d1` | `result.contrast` where each mean keeps its interval | the clipped contrast misses as in `c1`, and at least 0.99 are withheld |
| `r1` to `r4` | reported only | nothing |

A line for a coverage is read against an end of its exact 99% interval, and a line for a loss against an
end of the 99% score interval of a paired difference (Tango 1998, *Statistics in Medicine*
17:891-908). The unclipped fit must cover at least 0.925 in the first three groups and 0.90 in `k4`.
In seven of the harmful cells the former rule must show at least 0.99 of the intervals, and in `k1` it must
withhold at least 0.90. In every gated cell a draw past both cuts must be withheld.

The gates, cells and draw counts were fixed after a pilot on separate draws, and
[`gates.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/cumulative_bound_omission/gates.csv) holds each verdict.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| two visits, a binary stratum of a share 0.2 of the rows treated with probability 0.7 at each visit and the rest with 0.6, n = 12,000, with no row clipped | `ey_regimen[always]` | mean outcome under the plan treat at both times | `cleverly` `LTMLE` in sample with cell-mean learners and `g_bounds=(1e-6, 1)`, a sanity row that no verdict of the cumulative-bound-omission study reads | -0.0010 to 0.000706 | 0.9450 | 1.0038 | pass |
<!-- /generated -->

## Theory properties

The coverage in this table is that of all intervals of a cell, as if none were withheld.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `cumulative_bound_omission` | `a1_32k_contrast__bounded` | positive | `LTMLE` in sample, the near-violation law of cumulative-bound-rate with five visits and dropout, n = 32,000, `g_bounds="auto"`, the contrast: the fit at that bound | at least 0.90 of the intervals are withheld, and as many ratios are below 0.95; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.5627 to 0.6198, SE ratio 0.4158, standardized bias -0.0628 | pass |
| `cumulative_bound_omission` | `a1_32k_contrast__open` | diagnostic | `LTMLE` in sample, the near-violation law of cumulative-bound-rate with five visits and dropout, n = 32,000, `g_bounds="auto"`, the contrast: the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.8157 to 0.8586, SE ratio 0.7850, standardized bias 0.0045 | reported |
| `cumulative_bound_omission` | `a1_32k_never__bounded` | positive | `LTMLE` in sample, the near-violation law of cumulative-bound-rate with five visits and dropout, n = 32,000, `g_bounds="auto"`, the never mean: the fit at that bound | at least 0.90 of the intervals are withheld, and as many ratios are below 0.95; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.5804 to 0.6371, SE ratio 0.4254, standardized bias 0.0427 | pass |
| `cumulative_bound_omission` | `a1_32k_never__open` | diagnostic | `LTMLE` in sample, the near-violation law of cumulative-bound-rate with five visits and dropout, n = 32,000, `g_bounds="auto"`, the never mean: the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.8194 to 0.8619, SE ratio 0.7781, standardized bias -0.0602 | reported |
| `cumulative_bound_omission` | `a1_8k_contrast__bounded` | positive | `LTMLE` in sample, the near-violation law of cumulative-bound-rate with five visits and dropout, n = 8,000, `g_bounds="auto"`, the contrast: the fit at that bound | at least 0.90 of the intervals are withheld, and as many ratios are below 0.95; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.3901 to 0.4473, SE ratio 0.2805, standardized bias -0.1163 | pass |
| `cumulative_bound_omission` | `a1_8k_contrast__open` | diagnostic | `LTMLE` in sample, the near-violation law of cumulative-bound-rate with five visits and dropout, n = 8,000, `g_bounds="auto"`, the contrast: the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.6775 to 0.7305, SE ratio 0.6227, standardized bias -0.0639 | reported |
| `cumulative_bound_omission` | `a1_8k_never__bounded` | positive | `LTMLE` in sample, the near-violation law of cumulative-bound-rate with five visits and dropout, n = 8,000, `g_bounds="auto"`, the never mean: the fit at that bound | at least 0.90 of the intervals are withheld, and as many ratios are below 0.95; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.3649 to 0.4216, SE ratio 0.2532, standardized bias 0.1264 | pass |
| `cumulative_bound_omission` | `a1_8k_never__open` | diagnostic | `LTMLE` in sample, the near-violation law of cumulative-bound-rate with five visits and dropout, n = 8,000, `g_bounds="auto"`, the never mean: the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.6647 to 0.7184, SE ratio 0.6032, standardized bias 0.0583 | reported |
| `cumulative_bound_omission` | `b1__bounded` | positive | `LTMLE` in sample with a constant outcome model, one visit, two small groups with a treatment probability under the bound, n = 5,000, bound 0.4, the always mean: the fit at that bound | between 0.15 and 0.85 of the intervals are shown; the shown intervals, and those whose ratio is below 0.95 and whose reach is below 0.65 alone, cover at least 0.90 (lower 99% limit); every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.8995 to 0.9083, SE ratio 0.9975, standardized bias -0.6280 | pass |
| `cumulative_bound_omission` | `b1__open` | diagnostic | `LTMLE` in sample with a constant outcome model, one visit, two small groups with a treatment probability under the bound, n = 5,000, bound 0.4, the always mean: the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.9613 to 0.9669, SE ratio 1.0599, standardized bias 0.0138 | reported |
| `cumulative_bound_omission` | `c1__bounded` | positive | `LTMLE` in sample, two visits, a binary stratum of a share 0.2 of the rows treated with probability 0.1 at each visit and the rest with 0.6, n = 96,000, bound 0.05, the always mean: the fit at that bound | control: coverage under 0.90 (upper 99% limit) and at least 0.03 below the unclipped fit on the same draws; at least 0.99 of the intervals are withheld; the former rule, more than 5% of the rows clipped, shows at least 0.99 of these intervals; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.5412 to 0.5744, SE ratio 0.3979, standardized bias 0.0111 | pass |
| `cumulative_bound_omission` | `c1__open` | positive | `LTMLE` in sample, two visits, a binary stratum of a share 0.2 of the rows treated with probability 0.1 at each visit and the rest with 0.6, n = 96,000, bound 0.05, the always mean: the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 (lower 99% limit) | coverage 0.9350 to 0.9506, SE ratio 0.9793, standardized bias 0.0111 | pass |
| `cumulative_bound_omission` | `c2__bounded` | positive | `LTMLE` with five folds, two visits, a binary stratum of a share 0.2 of the rows treated with probability 0.1 at each visit and the rest with 0.6, n = 96,000, bound 0.05, the always mean: the fit at that bound | control: coverage under 0.90 (upper 99% limit) and at least 0.03 below the unclipped fit on the same draws; at least 0.99 of the intervals are withheld; the former rule, more than 5% of the rows clipped, shows at least 0.99 of these intervals; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.5651 to 0.5981, SE ratio 0.4043, standardized bias -0.0042 | pass |
| `cumulative_bound_omission` | `c2__open` | positive | `LTMLE` with five folds, two visits, a binary stratum of a share 0.2 of the rows treated with probability 0.1 at each visit and the rest with 0.6, n = 96,000, bound 0.05, the always mean: the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 (lower 99% limit) | coverage 0.9432 to 0.9577, SE ratio 1.0107, standardized bias -0.0047 | pass |
| `cumulative_bound_omission` | `c3__bounded` | positive | `SDR` in sample, two visits, a binary stratum of a share 0.2 of the rows treated with probability 0.1 at each visit and the rest with 0.6, n = 96,000, bound 0.05, the always mean: the fit at that bound | control: coverage under 0.90 (upper 99% limit) and at least 0.03 below the unclipped fit on the same draws; at least 0.99 of the intervals are withheld; the former rule, more than 5% of the rows clipped, shows at least 0.99 of these intervals; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.5603 to 0.5933, SE ratio 0.4091, standardized bias 0.0127 | pass |
| `cumulative_bound_omission` | `c3__open` | positive | `SDR` in sample, two visits, a binary stratum of a share 0.2 of the rows treated with probability 0.1 at each visit and the rest with 0.6, n = 96,000, bound 0.05, the always mean: the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 (lower 99% limit) | coverage 0.9414 to 0.9562, SE ratio 1.0061, standardized bias 0.0127 | pass |
| `cumulative_bound_omission` | `c4__bounded` | positive | `LTMLE` in sample, two visits, a covariate on -1, 0 and 1, and a small stratum with a larger outcome, n = 4,000, bound 0.25, the contrast: the fit at that bound | control: coverage under 0.90 (upper 99% limit) and at least 0.03 below the unclipped fit on the same draws; at least 0.99 of the intervals are withheld; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.8256 to 0.8502, SE ratio 0.7132, standardized bias 0.0035 | pass |
| `cumulative_bound_omission` | `c4__open` | positive | `LTMLE` in sample, two visits, a covariate on -1, 0 and 1, and a small stratum with a larger outcome, n = 4,000, bound 0.25, the contrast: the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 (lower 99% limit) | coverage 0.9416 to 0.9564, SE ratio 1.0027, standardized bias 0.0035 | pass |
| `cumulative_bound_omission` | `c5__bounded` | positive | `LTMLE` in sample, two visits, normal covariates and `GLM` learners that leave out a squared term of the outcome, n = 16,000, bound 0.04, the never mean: the fit at that bound | control: coverage under 0.90 (upper 99% limit) and at least 0.03 below the unclipped fit on the same draws; at least 0.99 of the intervals are withheld; the former rule, more than 5% of the rows clipped, shows at least 0.99 of these intervals; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.3834 to 0.4161, SE ratio 0.8539, standardized bias -1.9361 | pass |
| `cumulative_bound_omission` | `c5__open` | positive | `LTMLE` in sample, two visits, normal covariates and `GLM` learners that leave out a squared term of the outcome, n = 16,000, bound 0.04, the never mean: the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 (lower 99% limit) | coverage 0.9329 to 0.9487, SE ratio 0.9793, standardized bias -0.0302 | pass |
| `cumulative_bound_omission` | `c6__bounded` | positive | `LTMLE` with a hazard model, two visits, a binary stratum of a share 0.2 of the rows treated with probability 0.1 at each visit and the rest with 0.6, n = 96,000, bound 0.05, the always risk at the second visit: the fit at that bound | control: coverage under 0.90 (upper 99% limit) and at least 0.03 below the unclipped fit on the same draws; at least 0.99 of the intervals are withheld; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.5829 to 0.6156, SE ratio 0.4256, standardized bias -0.0124 | pass |
| `cumulative_bound_omission` | `c6__open` | positive | `LTMLE` with a hazard model, two visits, a binary stratum of a share 0.2 of the rows treated with probability 0.1 at each visit and the rest with 0.6, n = 96,000, bound 0.05, the always risk at the second visit: the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 (lower 99% limit) | coverage 0.9423 to 0.9570, SE ratio 0.9959, standardized bias -0.0124 | pass |
| `cumulative_bound_omission` | `d1__bounded` | positive | `result.contrast` of the two means of one `LTMLE` fit, two visits, a covariate that drives both means, n = 16,000, bound 0.04: the fit at that bound | on the draws where both means have a ratio of 0.95 or more: coverage under 0.90 (upper 99% limit) and at least 0.03 below the unclipped fit, and at least 0.99 of the intervals are withheld; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.7710 to 0.7985, SE ratio 0.5746, standardized bias -0.0217 | pass |
| `cumulative_bound_omission` | `d1__open` | diagnostic | `result.contrast` of the two means of one `LTMLE` fit, two visits, a covariate that drives both means, n = 16,000, bound 0.04: the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.9308 to 0.9468, SE ratio 0.8488, standardized bias -0.0217 | reported |
| `cumulative_bound_omission` | `e1__bounded` | positive | `LTMLE` in sample, two visits, a covariate on -1, 0 and 1, and a small stratum with a larger outcome, n = 4,000, bound 0.12, the never mean: the fit at that bound | between 0.15 and 0.85 of the intervals are shown; the shown intervals cover at least 0.925 (lower 99% limit) and at most 0.015 less than the unclipped fit on the same draws; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.9305 to 0.9379, SE ratio 0.9347, standardized bias 0.0027 | pass |
| `cumulative_bound_omission` | `e1__open` | positive | `LTMLE` in sample, two visits, a covariate on -1, 0 and 1, and a small stratum with a larger outcome, n = 4,000, bound 0.12, the never mean: the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 (lower 99% limit) | coverage 0.9462 to 0.9527, SE ratio 0.9935, standardized bias 0.0027 | pass |
| `cumulative_bound_omission` | `e2__bounded` | positive | `LTMLE` in sample, two visits, normal covariates and `GLM` learners that leave out a squared term of the outcome, n = 8,000, bound 0.10, the always mean: the fit at that bound | between 0.15 and 0.85 of the intervals are shown; the shown intervals cover at least 0.925 (lower 99% limit) and at most 0.015 less than the unclipped fit on the same draws; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.9361 to 0.9432, SE ratio 0.9736, standardized bias -0.1281 | pass |
| `cumulative_bound_omission` | `e2__open` | positive | `LTMLE` in sample, two visits, normal covariates and `GLM` learners that leave out a squared term of the outcome, n = 8,000, bound 0.10, the always mean: the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 (lower 99% limit) | coverage 0.9443 to 0.9510, SE ratio 0.9989, standardized bias -0.0018 | pass |
| `cumulative_bound_omission` | `k1__bounded` | positive | `LTMLE` in sample, two visits, a binary stratum of a share 0.2 of the rows treated with probability 0.7 at each visit and the rest with 0.6, n = 12,000, bound 0.37, the always mean: the fit at that bound | at least 0.95 of the intervals are shown; the shown intervals cover at least 0.925 (lower 99% limit) and at most 0.015 less than the unclipped fit on the same draws; the former rule, more than 5% of the rows clipped, withholds at least 0.90 of these intervals; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.9392 to 0.9516, SE ratio 0.9793, standardized bias 0.0045 | pass |
| `cumulative_bound_omission` | `k1__open` | positive | `LTMLE` in sample, two visits, a binary stratum of a share 0.2 of the rows treated with probability 0.7 at each visit and the rest with 0.6, n = 12,000, bound 0.37, the always mean: the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 (lower 99% limit) | coverage 0.9455 to 0.9573, SE ratio 1.0029, standardized bias 0.0045 | pass |
| `cumulative_bound_omission` | `k2__bounded` | positive | `LTMLE` in sample, two visits, a covariate on -1, 0 and 1, and a small stratum with a larger outcome, n = 4,000, bound 0.08, the contrast: the fit at that bound | at least 0.95 of the intervals are shown; the shown intervals cover at least 0.925 (lower 99% limit) and at most 0.015 less than the unclipped fit on the same draws; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.9410 to 0.9532, SE ratio 0.9886, standardized bias -0.0044 | pass |
| `cumulative_bound_omission` | `k2__open` | positive | `LTMLE` in sample, two visits, a covariate on -1, 0 and 1, and a small stratum with a larger outcome, n = 4,000, bound 0.08, the contrast: the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 (lower 99% limit) | coverage 0.9424 to 0.9545, SE ratio 0.9918, standardized bias -0.0044 | pass |
| `cumulative_bound_omission` | `k3__bounded` | positive | `LTMLE` with a hazard model, two visits, a binary stratum of a share 0.2 of the rows treated with probability 0.7 at each visit and the rest with 0.6, n = 12,000, bound 0.37, the always risk at the second visit: the fit at that bound | at least 0.95 of the intervals are shown; the shown intervals cover at least 0.925 (lower 99% limit) and at most 0.015 less than the unclipped fit on the same draws; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.9370 to 0.9496, SE ratio 0.9717, standardized bias -0.0132 | pass |
| `cumulative_bound_omission` | `k3__open` | positive | `LTMLE` with a hazard model, two visits, a binary stratum of a share 0.2 of the rows treated with probability 0.7 at each visit and the rest with 0.6, n = 12,000, bound 0.37, the always risk at the second visit: the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 (lower 99% limit) | coverage 0.9417 to 0.9538, SE ratio 0.9930, standardized bias -0.0132 | pass |
| `cumulative_bound_omission` | `k4__bounded` | positive | `LTMLE` with five folds, a design of few-cluster-longitudinal-designs with 30 clusters of 40 rows, two visits and dropout, `g_bounds="auto"`, the contrast: the fit at that bound | at least 0.95 of the intervals are shown; the shown intervals, and those whose ratio is below 0.95 and whose reach is below 0.65 alone, cover at least 0.90 (lower 99% limit); the shown intervals cover at most 0.015 less than the unclipped fit on the same draws; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.9306 to 0.9438, SE ratio 0.9859, standardized bias 0.0126 | pass |
| `cumulative_bound_omission` | `k4__open` | positive | `LTMLE` with five folds, a design of few-cluster-longitudinal-designs with 30 clusters of 40 rows, two visits and dropout, `g_bounds="auto"`, the contrast: the same draws at the bound 1e-6, which clips no row | coverage at least 0.90 (lower 99% limit) | coverage 0.9314 to 0.9446, SE ratio 0.9901, standardized bias 0.0105 | pass |
| `cumulative_bound_omission` | `p1__bounded` | positive | `LTMLE` in sample, one visit, 2% of the rows treated and a fifth of those not lost, n = 40,000, bound 0.018, the mean under a plan that treats with probability 0.2: the fit at that bound | control: coverage under 0.90 (upper 99% limit) and at least 0.03 below the unclipped fit on the same draws; at least 0.99 of the intervals are withheld; the former rule, more than 5% of the rows clipped, shows at least 0.99 of these intervals; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.4625 to 0.4959, SE ratio 0.3302, standardized bias -0.0064 | pass |
| `cumulative_bound_omission` | `p1__open` | positive | `LTMLE` in sample, one visit, 2% of the rows treated and a fifth of those not lost, n = 40,000, bound 0.018, the mean under a plan that treats with probability 0.2: the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 (lower 99% limit) | coverage 0.9443 to 0.9587, SE ratio 1.0075, standardized bias -0.0064 | pass |
| `cumulative_bound_omission` | `r1__bounded` | diagnostic | `LTMLE` in sample, two visits, a covariate on -1, 0 and 1, and a small stratum with a larger outcome, n = 4,000, bound 0.15, the never mean: the fit at that bound | none. The row is a diagnostic and states no verdict | coverage 0.8966 to 0.9294, SE ratio 0.8632, standardized bias -0.0020 | reported |
| `cumulative_bound_omission` | `r1__open` | diagnostic | `LTMLE` in sample, two visits, a covariate on -1, 0 and 1, and a small stratum with a larger outcome, n = 4,000, bound 0.15, the never mean: the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.9294 to 0.9564, SE ratio 0.9766, standardized bias -0.0020 | reported |
| `cumulative_bound_omission` | `r2__bounded` | diagnostic | `LTMLE` in sample, two visits, a binary stratum of a share 0.05 of the rows treated with probability 0.1 at each visit and the rest with 0.6, n = 16,000, bound 0.05, the always mean: the fit at that bound | none. The row is a diagnostic and states no verdict | coverage 0.7734 to 0.8202, SE ratio 0.6455, standardized bias -0.0144 | reported |
| `cumulative_bound_omission` | `r2__open` | diagnostic | `LTMLE` in sample, two visits, a binary stratum of a share 0.05 of the rows treated with probability 0.1 at each visit and the rest with 0.6, n = 16,000, bound 0.05, the always mean: the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.8660 to 0.9032, SE ratio 0.8690, standardized bias -0.0137 | reported |
| `cumulative_bound_omission` | `r3__bounded` | diagnostic | `LTMLE` in sample, two visits, normal covariates and `GLM` learners that hold the model, n = 16,000, bound 0.04, the never mean: the fit at that bound | none. The row is a diagnostic and states no verdict | coverage 0.9036 to 0.9353, SE ratio 0.8838, standardized bias 0.0059 | reported |
| `cumulative_bound_omission` | `r3__open` | diagnostic | `LTMLE` in sample, two visits, normal covariates and `GLM` learners that hold the model, n = 16,000, bound 0.04, the never mean: the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.9333 to 0.9595, SE ratio 0.9786, standardized bias 0.0185 | reported |
| `cumulative_bound_omission` | `r4__bounded` | diagnostic | `LTMLE` with five folds, two visits, a binary stratum of a share 0.05 of the rows treated with probability 0.1 at each visit and the rest with 0.6, n = 2,000, bound 0.01, the always mean: the fit at that bound | none. The row is a diagnostic and states no verdict | coverage 0.9113 to 0.9417, SE ratio 0.8296, standardized bias -0.0182 | reported |
| `cumulative_bound_omission` | `r4__open` | diagnostic | `LTMLE` with five folds, two visits, a binary stratum of a share 0.05 of the rows treated with probability 0.1 at each visit and the rest with 0.6, n = 2,000, bound 0.01, the always mean: the same draws at the bound 1e-6, which clips no row, in sample | none. The row is a diagnostic and states no verdict | coverage 0.8863 to 0.9207, SE ratio 0.8604, standardized bias -0.1466 | reported |
| `cumulative_bound_omission` | `s1__bounded` | positive | `LTMLE` in sample with a constant outcome model, two visits, a stratum of 3.5% that starts treatment with probability 0.01 and then stays on it, n = 32,000, bound 0.2, the always mean: the fit at that bound | control: coverage under 0.90 (upper 99% limit) and at least 0.03 below the unclipped fit on the same draws; at least 0.99 of the intervals are withheld; the former rule, more than 5% of the rows clipped, shows at least 0.99 of these intervals; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.0283 to 0.0405, SE ratio 0.9747, standardized bias -3.7415 | pass |
| `cumulative_bound_omission` | `s1__open` | positive | `LTMLE` in sample with a constant outcome model, two visits, a stratum of 3.5% that starts treatment with probability 0.01 and then stays on it, n = 32,000, bound 0.2, the always mean: the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 (lower 99% limit) | coverage 0.9765 to 0.9857, SE ratio 1.2287, standardized bias 0.0068 | pass |
| `cumulative_bound_omission` | `z1__bounded` | positive | `LTMLE` with five folds and a deep treatment tree that predicts exactly 0 for some followers, one visit, 15% of the rows treated with probability 0.02, n = 4,000, bound 0.05, the always mean: the fit at that bound | control: coverage under 0.90 (upper 99% limit) and at least 0.03 below the unclipped fit on the same draws; at least 0.99 of the intervals are withheld; the former rule, more than 5% of the rows clipped, shows at least 0.99 of these intervals; every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a contrast takes the status of a level | coverage 0.8202 to 0.8452, SE ratio 1.3760, standardized bias -1.7615 | pass |
| `cumulative_bound_omission` | `z1__open` | positive | `LTMLE` with five folds and a deep treatment tree that predicts exactly 0 for some followers, one visit, 15% of the rows treated with probability 0.02, n = 4,000, bound 0.05, the always mean: the same draws at the bound 1e-6, which clips no row, in sample with a tree of two leaves | coverage at least 0.925 (lower 99% limit) | coverage 0.9519 to 0.9653, SE ratio 1.0670, standardized bias -0.0433 | pass |
<!-- /generated -->

## Result

All 84 gates pass. In the nine harmful cells the interval at the bound covers between 0.0340 (`s1`)
and 0.8382 (`c4`) in place of 0.95, and the rule withholds every one. It also withholds every interval of
`a1_*`, where the unclipped fit covers only 0.69 to 0.84 itself, and every one of `d1` whose two means
are both shown. The former rule shows at least
0.999 of them in the seven cells that test it, because the bound clips under 5% of the rows. In `k1` the
former rule withholds 0.993 of the intervals, which the new one shows.

The intervals that the rule shows cover as follows. "Small reach only" are those with a ratio below 0.95,
which the reach alone keeps.

| cell | intervals | share of the draws | coverage | lower 99% limit | line | the unclipped fit on the same draws |
| --- | --- | --- | --- | --- | --- | --- |
| `k1` | 8,932 | 0.992 | 0.9457 | 0.9392 | 0.925 | 0.9517 |
| `k2` | 8,966 | 0.996 | 0.9476 | 0.9412 | 0.925 | 0.9487 |
| `k3` | 8,969 | 0.997 | 0.9436 | 0.9370 | 0.925 | 0.9479 |
| `e1` | 12,315 | 0.410 | 0.9389 | 0.9331 | 0.925 | 0.9470 |
| `e2` | 23,998 | 0.800 | 0.9384 | 0.9343 | 0.925 | 0.9462 |
| `k4` | 8,999 | 1.000 | 0.9374 | 0.9306 | 0.90 | 0.9382 |
| `k4`, small reach only | 1,753 | 0.195 | 0.9601 | 0.9464 | 0.90 | 0.9629 |
| `b1` | 11,207 | 0.374 | 0.9191 | 0.9122 | 0.90 | 0.9591 |
| `b1`, small reach only | 10,485 | 0.349 | 0.9169 | 0.9097 | 0.90 | 0.9584 |

So an interval with a ratio of at least 0.95 covers about as the unclipped fit does, and one that a
small reach keeps can cover about 0.92 where the unclipped fit covers 0.96. In `b1` the outcome model is
wrong for the clipped rows, and the reach is small because they are few.

The reported cells show what the rule costs and what it cannot see:

- `r1` is a law on which the rule withholds 0.994 of the intervals although they cover 0.914, against 0.944 without clipping.
- `r2` has few followers in its clipped stratum. In 0.23 of the draws the interval is shown and covers
  0.688. The unclipped fit covers 0.690 on the same draws. The saturated outcome model fits the few
  followers there almost exactly, so their residuals show no error to the rule or to either fit.
- `r3` is a law on which the working models hold. The rule withholds every interval. They cover 0.920, against 0.948 without clipping.
- `r4` has 2,000 rows and learners that predict a probability of exactly 0 for some followers, in 0.47 of the
  draws. The rule withholds 0.26 of those. They cover 0.918, and the unclipped fit in sample covers
  0.875.

[`readings.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/cumulative_bound_omission/readings.csv) holds these numbers for each cell, on all draws and on those with and without an interval.

## Fitting failures

No fit failed in any cell or in the primary scenario.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 400 | primary replications |
| `n` | 12000 | observations per primary replication |
| `max_standardized_bias` | 0.0243 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9450 | lowest measured primary coverage |
| `independent_tests_total` | 1 | implementation-estimand tests against known truth |
| `independent_tests_passed` | 1 | of those, passing |
| `property_cells_total` | 36 | property cells with a verdict |
| `property_cells_passed` | 36 | of those, passing |
| `property_cells_reported` | 14 | property cells reported without a verdict |
| `subject_failures` | 0 | primary replications lost to a fitting failure |
| `properties[cumulative_bound_omission/c1__bounded]:coverage` | 0.5578 | `c1`, clipped, coverage |
| `properties[cumulative_bound_omission/c1__open]:coverage` | 0.9432 | `c1`, not clipped, coverage |
| `properties[cumulative_bound_omission/c4__bounded]:coverage` | 0.8382 | `c4`, clipped, coverage |
| `properties[cumulative_bound_omission/c5__bounded]:coverage` | 0.3997 | `c5`, clipped, coverage |
| `properties[cumulative_bound_omission/s1__bounded]:coverage` | 0.0340 | `s1`, clipped, coverage |
| `properties[cumulative_bound_omission/z1__bounded]:coverage` | 0.8330 | `z1`, clipped, coverage |
| `properties[cumulative_bound_omission/d1__bounded]:coverage` | 0.7850 | `d1`, clipped, coverage |
| `properties[cumulative_bound_omission/d1__open]:coverage` | 0.9392 | `d1`, not clipped, coverage, reported |
| `properties[cumulative_bound_omission/b1__open]:coverage` | 0.9642 | `b1`, not clipped, coverage, reported |
| `properties[cumulative_bound_omission/r1__bounded]:coverage` | 0.9140 | `r1`, clipped, coverage, reported |
| `properties[cumulative_bound_omission/r2__open]:coverage` | 0.8855 | `r2`, not clipped, coverage, reported |
| `properties[cumulative_bound_omission/r3__bounded]:coverage` | 0.9205 | `r3`, clipped, coverage, reported |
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
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 4 | the same bound, in primary replications |
| `margin:type_i_ceiling` | 0.1000 | the rate a size cell must bound |

## Limitations

| limit | what it means for use |
| --- | --- |
| the shown intervals are not all nominal | an interval with a ratio below 0.95 and a small reach is held to 0.90, not to 0.95 |
| a wrong outcome model with a dozen or fewer clipped followers or clusters | not in this study. In the simulations behind the rule such intervals covered 0.80 to 0.87 |
| a clipped cell with hardly any follower | the ratio reads the residuals of followers, and an outcome model that fits a handful of them exactly leaves none, so the rule can show an interval that misses (`r2`). The unclipped fit misses there too |
| one or two visits | only `a1_*` has more, five visits, and there the rule withholds every interval |
| few kinds of plan | static plans and one random plan. Rule plans, modified treatment policies and continuous doses are not in this study. Only `k4` has three treatment levels |
| plain fits only | no observation weights, repeated splits, jackknife or replicate variance, ratios or restricted means. Only `k4` has clusters, and only `d1` a contrast built after the fit |
| simple learners | cell means, `GLM`, constant models and one tree. No flexible learner beyond that tree is read |
| `SDR` in one cell | `c3` alone, in sample |
| no comparator | no canonical implementation is compared, because no external package ships this rule. The evidence is known truth and paired arms, never agreement with another implementation |

## Reproduction

`tests/canonical/cumulative_bound_omission/regenerate.py` is the run, made in three shards and merged. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/cumulative_bound_omission/manifest.json) records the commit, the
seeds and the artifact hashes, and
[`properties.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/cumulative_bound_omission/properties.csv)
holds every cell's measured row.

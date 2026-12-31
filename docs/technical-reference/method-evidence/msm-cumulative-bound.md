# Coefficient intervals that a cumulative bound makes too narrow

This study checks when {class}`~cleverly.longitudinal.LTMLE` and
{class}`~cleverly.longitudinal.SDR` withhold the interval of a working-model or blip coefficient because
their cumulative bound clips rows. A coefficient reports no interval when its bound ratio is below 0.95 and
its omission reach is at least 0.65, both defined in [cumulative clipping](../msm-projections.md#cumulative-clipping).
At the bounds of this study every interval was shown before the rule. No external package ships the rule, so no
implementation is compared, and the zero-row equivalence artifact records the absence.

## What was tested

Each draw is fitted twice with one seed: at the bound of its cell (`bounded`) and at `(1e-6, 1)` (`open`),
which clips no row. The laws are simulated, their rows are independent and carry no weights, and their
truths are finite sums or integrals. Each cell reads one coefficient of its fit.

| cells | what they are | what must hold |
| --- | --- | --- |
| `C1` to `C9`, `I8` | the clipping makes the interval too narrow, or in `C8` and `I8` off centre | at least 0.99 of the intervals are withheld, and more than 0.105 of the withheld ones miss, while the unclipped fit covers at least 0.925 on the same draws |
| `S1` to `S4` | another coefficient of the models of `C1` to `C4`, on fresh draws, on which the bound costs little | at least 0.99 of the intervals are shown, and they cover at least 0.925 |
| `N1`, `N2` | the models of `C1` and `C6` under `g_bounds="auto"`, which clips no row there. `N2` treats more people at the second visit | as for `S1` to `S4` |
| `O` | an ordinary design under `"auto"` | as for `S1` to `S4`, and at most 0.015 of the shown intervals miss where the unclipped fit covers. Over all its coefficients at most 0.01 of the intervals are lost while every plan and contrast that they read is shown |
| `E1`, `E2` | the readings lie near a cut | at least 12,000 of 30,000 intervals are shown and 4,500 withheld. The shown ones cover at least 0.90, and the unclipped fit covers at least 0.925 on the same draws |
| `Mix` | a law built against the reach: two small groups under the bound, of about 5 and 60 of 5,000 people, and a constant outcome model | at least 29,000 of 80,000 intervals are shown, 27,000 of them by the reach alone, and 12,000 withheld. The shown ones cover at least 0.90, and so do those that the reach alone keeps |
| `Rare` | the model of `O` with rare treatment | nothing. It is reported only |

Each share is held to its line by an exact one-sided 99.5% limit, read on the first draws of its group in a fixed number. The
numbers of intervals and the 0.01 of `O` are read as counts. No gate reads the few intervals that are shown in the
harmful cells or in `Rare`. `C1`, `C2` and `C3` are one model fitted in
sample, with five folds and by `SDR`. `I8` reads the law of `C8` in the inner model of the treated mean
at the second visit, where it is the difference of the slopes of W between the treated and the reference plan.

The gates, cells and draw counts were fixed before a pilot on separate draws. The pilot met its own rule for a start
only after that rule was limited to the cells with a gate on shown intervals, because the few intervals shown in `C1`
and `I8` covered 3 of 6 and 8 of 13 times. No gate changed.
[`gates.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/msm_cumulative_bound/gates.csv)
holds each verdict.

The coverage of the unclipped fit reads its diagnostic interval on every draw. In 2,111 fits of `C8`, `I8`, `C9`, `O` and `Rare` that
fit reports no interval of its own, because
[few rows decide the coefficient](../msm-projections.md#coefficients-that-few-rows-decide).

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| two visits, four plans, a covariate on -1, 0 and 1, n = 6,000, with no row clipped | `msm_regimen[never]` | the coefficient of the plan never | `cleverly` `LTMLE(msm=)` in sample with cell-mean learners and `g_bounds=(1e-6, 1)`, a sanity row that no verdict of the msm-cumulative-bound study reads | -0.0019 to 0.0027 | 0.9775 | 1.0960 | pass |
<!-- /generated -->

## Theory properties

The coverage in this table is that of all intervals of a cell, as if none were withheld.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `msm_cumulative_bound` | `C1__bounded` | positive | `LTMLE(msm=)` in sample, a model with a stratum S, treated more often, and its products with `always`, n = 16,000, bound 0.08: the mean of `never` in S; the fit at that bound | control: at least 0.99 of the intervals are withheld, and more than 0.105 of those miss (lower 99.5% limits) | coverage 0.8212 to 0.8366, SE ratio 0.7000, standardized bias -0.0014 | pass |
| `msm_cumulative_bound` | `C1__open` | positive | `LTMLE(msm=)` in sample, a model with a stratum S, treated more often, and its products with `always`, n = 16,000, bound 0.08: the mean of `never` in S; the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 on the withheld draws (lower 99.5% limit) | coverage 0.9386 to 0.9481, SE ratio 0.9855, standardized bias -0.0014 | pass |
| `msm_cumulative_bound` | `C2__bounded` | positive | `LTMLE(msm=)` with five folds, a model with a stratum S, treated more often, and its products with `always`, n = 16,000, bound 0.08: the mean of `never` in S; the fit at that bound | control: at least 0.99 of the intervals are withheld, and more than 0.105 of those miss (lower 99.5% limits) | coverage 0.8301 to 0.8452, SE ratio 0.7141, standardized bias -0.0087 | pass |
| `msm_cumulative_bound` | `C2__open` | positive | `LTMLE(msm=)` with five folds, a model with a stratum S, treated more often, and its products with `always`, n = 16,000, bound 0.08: the mean of `never` in S; the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 on the withheld draws (lower 99.5% limit) | coverage 0.9507 to 0.9592, SE ratio 1.0342, standardized bias -0.0097 | pass |
| `msm_cumulative_bound` | `C3__bounded` | positive | `SDR(msm=)` with five folds, a model with a stratum S, treated more often, and its products with `always`, n = 16,000, bound 0.08: the mean of `never` in S; the fit at that bound | control: at least 0.99 of the intervals are withheld, and more than 0.105 of those miss (lower 99.5% limits) | coverage 0.8354 to 0.8503, SE ratio 0.7206, standardized bias -0.0035 | pass |
| `msm_cumulative_bound` | `C3__open` | positive | `SDR(msm=)` with five folds, a model with a stratum S, treated more often, and its products with `always`, n = 16,000, bound 0.08: the mean of `never` in S; the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 on the withheld draws (lower 99.5% limit) | coverage 0.9488 to 0.9574, SE ratio 1.0458, standardized bias -0.0032 | pass |
| `msm_cumulative_bound` | `C4__bounded` | positive | `LTMLE(msm=)` in sample, a model with one mean for each of four plans, n = 6,000, bound 0.12: the mean of `never`; the fit at that bound | control: at least 0.99 of the intervals are withheld, and more than 0.105 of those miss (lower 99.5% limits) | coverage 0.8188 to 0.8343, SE ratio 0.6941, standardized bias 0.0018 | pass |
| `msm_cumulative_bound` | `C4__open` | positive | `LTMLE(msm=)` in sample, a model with one mean for each of four plans, n = 6,000, bound 0.12: the mean of `never`; the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 on the withheld draws (lower 99.5% limit) | coverage 0.9434 to 0.9525, SE ratio 0.9916, standardized bias 0.0019 | pass |
| `msm_cumulative_bound` | `C5__bounded` | positive | `LTMLE(msm=)` in sample, a model in the number of treated visits, n = 6,000, bound 0.12: the slope; the fit at that bound | control: at least 0.99 of the intervals are withheld, and more than 0.105 of those miss (lower 99.5% limits) | coverage 0.8587 to 0.8727, SE ratio 0.7643, standardized bias 0.0050 | pass |
| `msm_cumulative_bound` | `C5__open` | positive | `LTMLE(msm=)` in sample, a model in the number of treated visits, n = 6,000, bound 0.12: the slope; the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 on the withheld draws (lower 99.5% limit) | coverage 0.9429 to 0.9521, SE ratio 0.9912, standardized bias 0.0049 | pass |
| `msm_cumulative_bound` | `C6__bounded` | positive | `BlipProjection` with two folds and dropout, a covariate W on -1, 0 and 1, n = 12,000, bound 0.35: the second visit's coefficient of W; the fit at that bound | control: at least 0.99 of the intervals are withheld, and more than 0.105 of those miss (lower 99.5% limits) | coverage 0.7926 to 0.8089, SE ratio 0.6558, standardized bias 0.0112 | pass |
| `msm_cumulative_bound` | `C6__open` | positive | `BlipProjection` with two folds and dropout, a covariate W on -1, 0 and 1, n = 12,000, bound 0.35: the second visit's coefficient of W; the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 on the withheld draws (lower 99.5% limit) | coverage 0.9423 to 0.9515, SE ratio 0.9937, standardized bias 0.0070 | pass |
| `msm_cumulative_bound` | `C7__bounded` | positive | `BlipProjection` with two folds and dropout, a covariate W on -1, 0 and 1, n = 12,000, most rows lost, bound 0.35: the second visit's coefficient of W; the fit at that bound | control: at least 0.99 of the intervals are withheld, and more than 0.105 of those miss (lower 99.5% limits) | coverage 0.6745 to 0.6935, SE ratio 0.5134, standardized bias -0.0050 | pass |
| `msm_cumulative_bound` | `C7__open` | positive | `BlipProjection` with two folds and dropout, a covariate W on -1, 0 and 1, n = 12,000, most rows lost, bound 0.35: the second visit's coefficient of W; the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 on the withheld draws (lower 99.5% limit) | coverage 0.9443 to 0.9533, SE ratio 0.9939, standardized bias -0.0045 | pass |
| `msm_cumulative_bound` | `C8__bounded` | positive | `BlipProjection` with two folds and dropout, a normal W and `GLM` learners that leave out a squared term, n = 8,000, bound 0.30: the second visit's coefficient of W; the fit at that bound | control: at least 0.99 of the intervals are withheld, and more than 0.105 of those miss (lower 99.5% limits) | coverage 0.1675 to 0.1831, SE ratio 0.9734, standardized bias 2.8603 | pass |
| `msm_cumulative_bound` | `C8__open` | positive | `BlipProjection` with two folds and dropout, a normal W and `GLM` learners that leave out a squared term, n = 8,000, bound 0.30: the second visit's coefficient of W; the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 on the withheld draws (lower 99.5% limit) | coverage 0.9472 to 0.9560, SE ratio 0.9834, standardized bias -0.0078 | pass |
| `msm_cumulative_bound` | `C9__bounded` | positive | `LTMLE(msm=)` in sample, a model with a normal modifier V and its product with `always`, `GLM` learners, n = 4,000, bound 0.07: the coefficient of that product; the fit at that bound | control: at least 0.99 of the intervals are withheld, and more than 0.105 of those miss (lower 99.5% limits) | coverage 0.8336 to 0.8486, SE ratio 0.7259, standardized bias -0.0022 | pass |
| `msm_cumulative_bound` | `C9__open` | positive | `LTMLE(msm=)` in sample, a model with a normal modifier V and its product with `always`, `GLM` learners, n = 4,000, bound 0.07: the coefficient of that product; the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 on the withheld draws (lower 99.5% limit) | coverage 0.9481 to 0.9568, SE ratio 1.0075, standardized bias -0.0110 | pass |
| `msm_cumulative_bound` | `E1__bounded` | positive | `LTMLE(msm=)` in sample, a model in the number of treated visits, n = 6,000, bound 0.055: the slope; the fit at that bound | at least 12,000 intervals are shown and 4,500 withheld; the shown intervals cover at least 0.90 (lower 99.5% limit) | coverage 0.9247 to 0.9324, SE ratio 0.9289, standardized bias 0.0057 | pass |
| `msm_cumulative_bound` | `E1__open` | positive | `LTMLE(msm=)` in sample, a model in the number of treated visits, n = 6,000, bound 0.055: the slope; the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 on the shown draws (lower 99.5% limit) | coverage 0.9421 to 0.9489, SE ratio 0.9892, standardized bias 0.0057 | pass |
| `msm_cumulative_bound` | `E2__bounded` | positive | `BlipProjection` with two folds and dropout, a covariate W on -1, 0 and 1, n = 12,000, most rows lost, bound 0.125: the second visit's intercept; the fit at that bound | at least 12,000 intervals are shown and 4,500 withheld; the shown intervals cover at least 0.90 (lower 99.5% limit) | coverage 0.9384 to 0.9454, SE ratio 0.9601, standardized bias 0.0032 | pass |
| `msm_cumulative_bound` | `E2__open` | positive | `BlipProjection` with two folds and dropout, a covariate W on -1, 0 and 1, n = 12,000, most rows lost, bound 0.125: the second visit's intercept; the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 on the shown draws (lower 99.5% limit) | coverage 0.9470 to 0.9535, SE ratio 0.9924, standardized bias 0.0038 | pass |
| `msm_cumulative_bound` | `I8__bounded` | positive | `BlipProjection` with two folds and dropout, a normal W and `GLM` learners that leave out a squared term, n = 8,000, bound 0.30: the coefficient of W in the second visit's inner model, as treated minus reference; the fit at that bound | control: at least 0.99 of the intervals are withheld, and more than 0.105 of those miss (lower 99.5% limits) | coverage 0.5584 to 0.5787, SE ratio 1.0058, standardized bias 1.7972 | pass |
| `msm_cumulative_bound` | `I8__open` | positive | `BlipProjection` with two folds and dropout, a normal W and `GLM` learners that leave out a squared term, n = 8,000, bound 0.30: the coefficient of W in the second visit's inner model, as treated minus reference; the same draws at the bound 1e-6, which clips no row | coverage at least 0.925 on the withheld draws (lower 99.5% limit) | coverage 0.9429 to 0.9521, SE ratio 0.9611, standardized bias 0.0123 | pass |
| `msm_cumulative_bound` | `Mix__bounded` | positive | `LTMLE(msm=)` in sample with a constant outcome model, one visit, two small groups with a treatment probability under the bound, n = 5,000, bound 0.4: the mean of `always`; the fit at that bound | at least 29,000 intervals are shown, 27,000 of them by the reach alone, and 12,000 withheld; the shown intervals cover at least 0.90 (lower 99.5% limit), and so do those that the reach alone keeps | coverage 0.8984 to 0.9038, SE ratio 0.9947, standardized bias -0.6384 | pass |
| `msm_cumulative_bound` | `Mix__open` | diagnostic | `LTMLE(msm=)` in sample with a constant outcome model, one visit, two small groups with a treatment probability under the bound, n = 5,000, bound 0.4: the mean of `always`; the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.9614 to 0.9648, SE ratio 1.0563, standardized bias 0.000327 | reported |
| `msm_cumulative_bound` | `N1__bounded` | positive | `LTMLE(msm=)` in sample, a model with a stratum S, treated more often, and its products with `always`, n = 16,000, `g_bounds="auto"`: the effect of `always` in S; the fit at that bound | at least 0.99 of the intervals are shown, and they cover at least 0.925 (lower 99.5% limits) | coverage 0.9369 to 0.9465, SE ratio 0.9851, standardized bias -0.000139 | pass |
| `msm_cumulative_bound` | `N1__open` | diagnostic | `LTMLE(msm=)` in sample, a model with a stratum S, treated more often, and its products with `always`, n = 16,000, `g_bounds="auto"`: the effect of `always` in S; the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.9369 to 0.9465, SE ratio 0.9851, standardized bias -0.000139 | reported |
| `msm_cumulative_bound` | `N2__bounded` | positive | `BlipProjection` with two folds and dropout, a covariate W on -1, 0 and 1, n = 12,000, `g_bounds="auto"`: the second visit's coefficient of W; the fit at that bound | at least 0.99 of the intervals are shown, and they cover at least 0.925 (lower 99.5% limits) | coverage 0.9442 to 0.9533, SE ratio 0.9938, standardized bias 0.0074 | pass |
| `msm_cumulative_bound` | `N2__open` | diagnostic | `BlipProjection` with two folds and dropout, a covariate W on -1, 0 and 1, n = 12,000, `g_bounds="auto"`: the second visit's coefficient of W; the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.9442 to 0.9533, SE ratio 0.9938, standardized bias 0.0074 | reported |
| `msm_cumulative_bound` | `O__bounded` | positive | `LTMLE(msm=)` in sample, four plans and a normal W, a third of the rows treated, `GLM` learners, n = 4,000, `g_bounds="auto"`: the effect of `always`; the fit at that bound | at least 0.99 of the intervals are shown, they cover at least 0.925, and at most 0.015 of them miss where the small-bound interval covers (99.5% limits); at most 0.01 of the intervals are lost while each plan and contrast that they read is shown | coverage 0.9410 to 0.9503, SE ratio 0.9903, standardized bias 0.000047 | pass |
| `msm_cumulative_bound` | `O__open` | diagnostic | `LTMLE(msm=)` in sample, four plans and a normal W, a third of the rows treated, `GLM` learners, n = 4,000, `g_bounds="auto"`: the effect of `always`; the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.9429 to 0.9520, SE ratio 0.9938, standardized bias -0.000433 | reported |
| `msm_cumulative_bound` | `Rare__bounded` | diagnostic | `LTMLE(msm=)` in sample, four plans and a normal W, treatment rare, `GLM` learners, n = 4,000, `g_bounds="auto"`: the effect of `always`; the fit at that bound | none. The row is a diagnostic and states no verdict | coverage 0.7917 to 0.8241, SE ratio 0.6463, standardized bias 0.0361 | reported |
| `msm_cumulative_bound` | `Rare__open` | diagnostic | `LTMLE(msm=)` in sample, four plans and a normal W, treatment rare, `GLM` learners, n = 4,000, `g_bounds="auto"`: the effect of `always`; the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.8866 to 0.9114, SE ratio 0.9424, standardized bias 0.0257 | reported |
| `msm_cumulative_bound` | `S1__bounded` | positive | `LTMLE(msm=)` in sample, a model with a stratum S, treated more often, and its products with `always`, n = 16,000, bound 0.08: the effect of `always` outside S; the fit at that bound | at least 0.99 of the intervals are shown, and they cover at least 0.925 (lower 99.5% limits) | coverage 0.9429 to 0.9521, SE ratio 0.9896, standardized bias 0.0063 | pass |
| `msm_cumulative_bound` | `S1__open` | diagnostic | `LTMLE(msm=)` in sample, a model with a stratum S, treated more often, and its products with `always`, n = 16,000, bound 0.08: the effect of `always` outside S; the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.9429 to 0.9521, SE ratio 0.9896, standardized bias 0.0063 | reported |
| `msm_cumulative_bound` | `S2__bounded` | positive | `LTMLE(msm=)` with five folds, a model with a stratum S, treated more often, and its products with `always`, n = 16,000, bound 0.08: the effect of `always` outside S; the fit at that bound | at least 0.99 of the intervals are shown, and they cover at least 0.925 (lower 99.5% limits) | coverage 0.9461 to 0.9550, SE ratio 1.0037, standardized bias 0.0078 | pass |
| `msm_cumulative_bound` | `S2__open` | diagnostic | `LTMLE(msm=)` with five folds, a model with a stratum S, treated more often, and its products with `always`, n = 16,000, bound 0.08: the effect of `always` outside S; the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.9461 to 0.9550, SE ratio 1.0037, standardized bias 0.0078 | reported |
| `msm_cumulative_bound` | `S3__bounded` | positive | `SDR(msm=)` with five folds, a model with a stratum S, treated more often, and its products with `always`, n = 16,000, bound 0.08: the effect of `always` outside S; the fit at that bound | at least 0.99 of the intervals are shown, and they cover at least 0.925 (lower 99.5% limits) | coverage 0.9462 to 0.9551, SE ratio 1.0000, standardized bias -0.0065 | pass |
| `msm_cumulative_bound` | `S3__open` | diagnostic | `SDR(msm=)` with five folds, a model with a stratum S, treated more often, and its products with `always`, n = 16,000, bound 0.08: the effect of `always` outside S; the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.9462 to 0.9551, SE ratio 1.0000, standardized bias -0.0065 | reported |
| `msm_cumulative_bound` | `S4__bounded` | positive | `LTMLE(msm=)` in sample, a model with one mean for each of four plans, n = 6,000, bound 0.12: the mean outcome under treatment at the second visit only; the fit at that bound | at least 0.99 of the intervals are shown, and they cover at least 0.925 (lower 99.5% limits) | coverage 0.9487 to 0.9574, SE ratio 1.0081, standardized bias 0.0103 | pass |
| `msm_cumulative_bound` | `S4__open` | diagnostic | `LTMLE(msm=)` in sample, a model with one mean for each of four plans, n = 6,000, bound 0.12: the mean outcome under treatment at the second visit only; the same draws at the bound 1e-6, which clips no row | none. The row is a diagnostic and states no verdict | coverage 0.9487 to 0.9574, SE ratio 1.0081, standardized bias 0.0103 | reported |
<!-- /generated -->

## Result

All 58 gates pass, and the stop on losses in `O` is clear.

In the ten harmful cells the interval at the bound covers between 0.175 (`C8`) and 0.866 (`C5`) in place of
0.95, and the unclipped fit covers 0.944 to 0.955 on the same draws. In eight of them the interval is too narrow, with a
standard error of 0.51 to 0.76 of the spread of the estimates. In `C8` and `I8` it is off centre, by 2.9 and 1.8
standard deviations, because the bound leaves the misspecified outcome model uncorrected. The
rule withholds all 16,000 intervals in seven of the ten, all but four and one in `C1` and `C2`, and all but 26 in `I8`.

The rule withholds no interval of `S1` to `S4`, `N1`, `N2` or `O`. These cover 0.942 to 0.953. Over the
five coefficients of `O` it withholds one interval of 80,000.

Near the cuts the rule shows part of the intervals. "Small reach only" are those with a ratio below 0.95, which
the reach alone keeps.

| cell | intervals | share of the draws | coverage | lower 99.5% limit | line | the unclipped fit on the same draws |
| --- | --- | --- | --- | --- | --- | --- |
| `E1` | 12,642 | 0.421 | 0.9321 | 0.9262 | 0.90 | 0.9404 |
| `E2` | 18,509 | 0.617 | 0.9449 | 0.9404 | 0.90 | 0.9512 |
| `Mix` | 29,996 | 0.375 | 0.9170 | 0.9128 | 0.90 | 0.9586 |
| `Mix`, small reach only | 27,997 | 0.350 | 0.9156 | 0.9112 | 0.90 | 0.9593 |

The gates read the first draws of each group in a fixed number, and this table reads all of them. In `E1`, 2,968 of
the shown intervals have a large reach and a ratio of 0.95 or more. They cover 0.909, against 0.921
without clipping.

The intervals of `Mix` that a small reach keeps depend on how many treated people the bound clips. No gate reads this split.

| clipped treated people in `Mix`, small reach only | intervals | coverage | the unclipped fit on the same draws |
| --- | --- | --- | --- |
| at most 12 | 8,493 | 0.8873 | 0.9569 |
| more than 12 | 19,504 | 0.9279 | 0.9603 |

### When to doubt an interval that is shown

- **The bound clips a dozen or fewer people on the plan.** A small reach can then keep an interval that covers below 0.90, as in
  the table above. Count the clipped followers. A smaller bound helps here.
- **The reach is large and the ratio is just above 0.95.** The rule shows such an interval. In the harmful cells 31 of 160,000
  intervals were shown, all of this kind, and 12 of them miss: three of four in `C1`, the one in `C2` and eight of 26
  in `I8`. The unclipped fit misses in ten of the same 31 draws, so a smaller bound helped little.
- **Treatment is rare.** `Rare` shows the interval of `always` in 85 of 3,979 fits, all with a reach of 0.88 or more, and it
  covers 0.412 there. The unclipped fit covers 0.400 on these draws and 0.899 on all. The standard error is about
  a third of the spread of the estimates with and without the bound, so the comparison of the two sees
  nothing. Its slope of W covers 0.568 in the 236 fits that show it.

### What the rule costs

The rule withholds intervals that cover. In `E1` the 17,358 withheld intervals cover 0.926, against 0.949 without
clipping, and in `E2` the 11,491 withheld ones cover 0.937, against 0.949. In `Mix` the loss is larger: the 50,004 withheld ones cover
0.892, against 0.966.

It can also withhold intervals at the default bound. In `loss_confounded` of
[working-model-few-events](working-model-few-events.md) it withholds 633, 578 and 580 of 2,000 intervals of its three
coefficients. [Limits of the clipping decision](../msm-projections.md#limits-of-the-clipping-decision) has more. No interval here carried a
supported label before the rule, so the study can't read whether the rule loses one.

[`readings.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/msm_cumulative_bound/readings.csv)
holds these numbers for each cell, on all draws and on those with and without an interval.

## Fitting failures

No fit failed in any cell with a gate or in the primary scenario. In `Rare`, 21 of 4,000 draws gave no fit.
In each of them a line in the covariates separates the two outcomes among the few people on one plan, so the unpenalized logistic regression of an
outcome model has no finite solution. Nineteen fits stopped at a singular information matrix and two did not
converge. A draw that fails in one arm is lost in both.

The run began under a rule that ended it at any failed fit, and it stopped at two such draws of `Rare`. A first exception allowed up to 15 singular
fits of `Rare` in each of the eight shards. The next failure was one that did not converge, so a rule on the message was
too narrow and a rule on a count too loose. The final exception names 21 draws. A linear program on the data alone finds them, as the
draws whose outcomes can be separated.

All of this was written during the run, after three failures and before any result was
read. The 21 named draws are the 21 that failed. Any other failure would have ended the run. No draw was repeated or replaced in
the analysis.

The missing draws depend on the data, so the coverage of `Rare` describes the draws that could be fitted. It
is 0.808 at the bound on those draws. Over all 4,000 it lies between 0.804, with every failed draw counted
as a miss, and 0.809, with every one counted as a hit. Without clipping it is 0.899, between 0.895 and 0.900. `Rare` carries no gate, so no verdict rests on it. Its rows in the tables on this page read the fitted draws.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 400 | primary replications |
| `n` | 6000 | observations per primary replication |
| `max_standardized_bias` | 0.0250 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9775 | lowest measured primary coverage |
| `independent_tests_total` | 1 | implementation-estimand tests against known truth |
| `independent_tests_passed` | 1 | of those, passing |
| `property_cells_total` | 32 | property cells with a verdict |
| `property_cells_passed` | 32 | of those, passing |
| `property_cells_reported` | 10 | property cells reported without a verdict |
| `subject_failures` | 0 | primary replications lost to a fitting failure |
| `properties[msm_cumulative_bound/C1__bounded]:coverage` | 0.8290 | `C1`, clipped, coverage |
| `properties[msm_cumulative_bound/C2__bounded]:coverage` | 0.8377 | `C2`, clipped, coverage |
| `properties[msm_cumulative_bound/C3__bounded]:coverage` | 0.8429 | `C3`, clipped, coverage |
| `properties[msm_cumulative_bound/C4__bounded]:coverage` | 0.8266 | `C4`, clipped, coverage |
| `properties[msm_cumulative_bound/C5__bounded]:coverage` | 0.8658 | `C5`, clipped, coverage |
| `properties[msm_cumulative_bound/C6__bounded]:coverage` | 0.8008 | `C6`, clipped, coverage |
| `properties[msm_cumulative_bound/C7__bounded]:coverage` | 0.6841 | `C7`, clipped, coverage |
| `properties[msm_cumulative_bound/C8__bounded]:coverage` | 0.1752 | `C8`, clipped, coverage |
| `properties[msm_cumulative_bound/I8__bounded]:coverage` | 0.5686 | `I8`, clipped, coverage |
| `properties[msm_cumulative_bound/C9__bounded]:coverage` | 0.8412 | `C9`, clipped, coverage |
| `properties[msm_cumulative_bound/C1__open]:coverage` | 0.9435 | `C1`, not clipped, coverage |
| `properties[msm_cumulative_bound/C8__open]:coverage` | 0.9517 | `C8`, not clipped, coverage |
| `properties[msm_cumulative_bound/O__bounded]:coverage` | 0.9458 | `O`, at its bound, coverage |
| `properties[msm_cumulative_bound/N1__bounded]:coverage` | 0.9418 | `N1`, at its bound, coverage |
| `properties[msm_cumulative_bound/E1__bounded]:coverage` | 0.9286 | `E1`, clipped, coverage |
| `properties[msm_cumulative_bound/E2__bounded]:coverage` | 0.9420 | `E2`, clipped, coverage |
| `properties[msm_cumulative_bound/Mix__bounded]:coverage` | 0.9011 | `Mix`, clipped, coverage |
| `properties[msm_cumulative_bound/Mix__open]:coverage` | 0.9631 | `Mix`, not clipped, coverage, reported |
| `properties[msm_cumulative_bound/Rare__bounded]:coverage` | 0.8082 | `Rare`, clipped, coverage on the 3,979 fitted draws, reported |
| `properties[msm_cumulative_bound/Rare__open]:coverage` | 0.8995 | `Rare`, not clipped, coverage on the 3,979 fitted draws, reported |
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
| independent, unweighted rows only | the ratio also has a form for clusters and observation weights. This study does not check its coverage, and no supported label rests on this study |
| the shown intervals are not all nominal | the gates hold the shown intervals of `E1`, `E2` and `Mix` to 0.90 on average, and those of the ordinary cells to 0.925. No floor holds for every shown interval. [When to doubt an interval that is shown](#when-to-doubt-an-interval-that-is-shown) lists the weak spots |
| the rule withholds intervals that cover | [what the rule costs](#what-the-rule-costs). The point estimate and the diagnostic limits stay |
| rare treatment | few followers can hide the error from the residuals, and an interval that is shown can miss often (`Rare`, 0.412). The unclipped fit misses there too |
| a wrong outcome model with few clipped followers | with at most 12 the shown intervals of `Mix` that a small reach keeps cover 0.887 |
| a coefficient that few rows decide | [a different rule](../msm-projections.md#coefficients-that-few-rows-decide) judges it, and clipping is not its cause |
| one or two visits | no design here has more |
| few models and simple learners | saturated and linear terms in the plan, the dose, a stratum and one modifier, with cell means, `GLM` and constant models. No flexible learner |
| `SDR` in two cells | `C3` and `S3` |
| no comparator | no canonical implementation is compared, because no external package ships this rule. The evidence is known truth and paired arms, never agreement with another implementation |

## Reproduction

`tests/canonical/msm_cumulative_bound/regenerate.py` is the run, made in eight shards and merged. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/msm_cumulative_bound/manifest.json)
records the commit, the seeds and the artifact hashes, and
[`properties.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/msm_cumulative_bound/properties.csv)
holds every cell's measured row.

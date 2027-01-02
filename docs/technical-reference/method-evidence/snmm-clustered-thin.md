# Structural nested mean model with few deciding clusters

**Recorded before** the row-block [`GLM`](../nuisance-learners.md) and the closed form of the hazard
walk's score scale (X137), which move numbers by rounding. Ten replicates on both versions agree
within 1e-13 relative, so the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The run also predates the exact [leverage
correction](../structural-dynamic-effects.md#the-leverage-correction) of clusters with unequal weights
(X327). A paired probe of 200 committed fits of each cell moves the root-mean-square standard error of a
gated estimate by at most 4e-4 relative and changes no coverage flag of a gated cell, so the result
stands. In the reported cell `weighted` the standard error of the two thin estimates rises by 1.4%.

This study checks the 95% intervals of {class}`~cleverly.longitudinal.StructuralNestedMean` with
`id=` where a few clusters decide an estimate. A fit can hold 250 clusters while a blip coefficient
rests on six of them. Each estimate reads a Student $t$ sized by
[the clusters that decide it](../structural-dynamic-effects.md#deciding-rows-and-clusters),
where fewer than 40 do. The study gates coverage tightly enough that the reference of all the fit's
clusters fails on the same fits.

No canonical implementation is compared. EconML `DynamicDML` reads the normal reference, which is
close to the control here, and the zero-row equivalence artifact records the absence.

## What was tested

Each cell fits its declared number of *kept fits*: samples are redrawn until a fit returns every
interval. Coverage is conditional on such a fit. Every law has two binary treatment nodes and a
shared outcome term in each cluster. In a thin cell, one level of A2 is rare where A1 = 1.

| cell | clusters | rows at the rare level | kept fits | gated |
| --- | --- | --- | --- | --- |
| `spread0` | 250 of 8 | A2 = 0, six or more, scattered | 60,000 | the blip of A1, and the coefficient of A1 in the blip of A2 (the modifier) |
| `spread1` | 250 of 8 | A2 = 1, six or more, scattered | 60,000 | the modifier, always against never, and the mean under always |
| `sizes` | 50 of 24 and 100 of 8 | as `spread0` | 60,000 | as `spread0` |
| `packed` | 200 of 10, with a stronger shared term | A2 = 0, ten rows in four clusters (4, 2, 2, 2) | 60,000 | as `spread0` |
| `dense` | 50 of 24 and 100 of 8 | none | 20,000 | the three blip coefficients and the contrast |
| `dense40` | 40 of 50 | none | 160,000 | as `dense` |
| `uneven` | 200 of 10, with a stronger shared term | A2 = 0, 13 rows in five clusters (6, 2, 2, 2, 1) | 10,000 | none |
| `mid` | 250 of 8 | A2 = 0, 20 scattered rows | 10,000 | none |
| `few` | 30 of 40 | A2 = 0, ten scattered rows | 10,000 | none |
| `weighted` | 250 of 8, lognormal weights | as `spread0` | 10,000 | none |
| `skewed` | 250 of 8, centred exponential noise | as `spread0` | 10,000 | none |

An estimate with no coverage gate reads the first 10,000 kept fits. Every sample has 2,000
rows, except `few`, which has 1,200. Every fit uses `GLM` learners, five
folds and one split.

| gate | rule |
| --- | --- |
| coverage | the exact 99% interval lies inside [0.94, 0.97] for the thin cells and [0.935, 0.965] for `dense` and `dense40` |
| SE ratio | the 99% bootstrap interval of the root-mean-square SE over the SD of the estimate lies inside [0.93, 1.07] |
| control | at the reference of all the fit's clusters, the coverage interval leaves [0.94, 0.97] and lies wholly below 0.95, with a value below that of the reported interval |
| moment control | on `packed`, the same holds for a $t$ at the moment-matched degrees of freedom of the cluster totals, floored at 5 |
| width | two targets of each thin cell that rest on all the clusters (the intercept of the blip of A2 with the contrast, or with the blip of A1 in `spread1`), and each target of `dense`, are on average less than 0.5% wider than at the reference of all the clusters |
| withheld | at most 1% of the attempts are withheld or refused for a reason the study does not name |

The verdicts are in
[`gates.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/snmm_clustered_thin/gates.csv).
[`attempts.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/snmm_clustered_thin/attempts.csv)
holds what the kept fits leave out, by reason.
[`references.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/snmm_clustered_thin/references.csv)
holds the count of deciding clusters of each estimate and the share of fits that read a $t$.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 50 clusters of 24 and 100 of 8, A2 balanced everywhere, n = 2,000 | `ate_regimen[a vs n]` | difference in counterfactual means, treat at both nodes against treat at neither | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0043 to 0.0055 | 0.9395 | 0.9812 | pass |
| 50 clusters of 24 and 100 of 8, A2 balanced everywhere, n = 2,000 | `blip[A1:1:intercept]` | blip of treatment A1 at level 1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0025 to 0.0072 | 0.9415 | 0.9990 | pass |
| 50 clusters of 24 and 100 of 8, A2 balanced everywhere, n = 2,000 | `blip[A2:1:A1]` | blip of treatment A2 at level 1, coefficient of A1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0115 to 0.000093 | 0.9455 | 0.9892 | pass |
| 50 clusters of 24 and 100 of 8, A2 balanced everywhere, n = 2,000 | `blip[A2:1:intercept]` | blip of treatment A2 at level 1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.000050 to 0.0081 | 0.9475 | 1.0021 | pass |
| 40 clusters of 50, A2 balanced everywhere, n = 2,000 | `ate_regimen[a vs n]` | difference in counterfactual means, treat at both nodes against treat at neither | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0072 to 0.0026 | 0.9525 | 0.9830 | pass |
| 40 clusters of 50, A2 balanced everywhere, n = 2,000 | `blip[A1:1:intercept]` | blip of treatment A1 at level 1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0032 to 0.0067 | 0.9470 | 0.9701 | pass |
| 40 clusters of 50, A2 balanced everywhere, n = 2,000 | `blip[A2:1:A1]` | blip of treatment A2 at level 1, coefficient of A1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0096 to 0.0025 | 0.9385 | 0.9538 | pass |
| 40 clusters of 50, A2 balanced everywhere, n = 2,000 | `blip[A2:1:intercept]` | blip of treatment A2 at level 1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0047 to 0.0038 | 0.9425 | 0.9610 | pass |
| 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on ten rows in four clusters, n = 2,000 | `ate_regimen[a vs n]` | difference in counterfactual means, treat at both nodes against treat at neither | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0040 to 0.0065 | 0.9510 | 0.9999 | pass |
| 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on ten rows in four clusters, n = 2,000 | `blip[A1:1:intercept]` | blip of treatment A1 at level 1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0407 to 0.0306 | 0.9560 | 0.9042 | pass |
| 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on ten rows in four clusters, n = 2,000 | `blip[A2:1:A1]` | blip of treatment A2 at level 1, coefficient of A1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0302 to 0.0421 | 0.9535 | 0.9034 | pass |
| 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on ten rows in four clusters, n = 2,000 | `blip[A2:1:intercept]` | blip of treatment A2 at level 1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0047 to 0.0056 | 0.9500 | 1.0063 | pass |
| 50 clusters of 24 and 100 of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000 | `ate_regimen[a vs n]` | difference in counterfactual means, treat at both nodes against treat at neither | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0072 to 0.0017 | 0.9415 | 0.9832 | pass |
| 50 clusters of 24 and 100 of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000 | `blip[A1:1:intercept]` | blip of treatment A1 at level 1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0404 to 0.0138 | 0.9450 | 0.9243 | pass |
| 50 clusters of 24 and 100 of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000 | `blip[A2:1:A1]` | blip of treatment A2 at level 1, coefficient of A1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0149 to 0.0399 | 0.9465 | 0.9199 | pass |
| 50 clusters of 24 and 100 of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000 | `blip[A2:1:intercept]` | blip of treatment A2 at level 1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0061 to 0.0022 | 0.9450 | 0.9874 | pass |
| 250 clusters of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000 | `ate_regimen[a vs n]` | difference in counterfactual means, treat at both nodes against treat at neither | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0028 to 0.0060 | 0.9445 | 0.9943 | pass |
| 250 clusters of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000 | `blip[A1:1:intercept]` | blip of treatment A1 at level 1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0278 to 0.0252 | 0.9490 | 0.9451 | pass |
| 250 clusters of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000 | `blip[A2:1:A1]` | blip of treatment A2 at level 1, coefficient of A1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0231 to 0.0303 | 0.9520 | 0.9450 | pass |
| 250 clusters of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000 | `blip[A2:1:intercept]` | blip of treatment A2 at level 1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0048 to 0.0034 | 0.9480 | 0.9984 | pass |
| 250 clusters of 8, A2 = 1 on six or more scattered rows where A1 = 1, n = 2,000 | `ate_regimen[a vs n]` | difference in counterfactual means, treat at both nodes against treat at neither | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0333 to 0.0204 | 0.9470 | 0.9290 | pass |
| 250 clusters of 8, A2 = 1 on six or more scattered rows where A1 = 1, n = 2,000 | `blip[A1:1:intercept]` | blip of treatment A1 at level 1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0071 to 0.0015 | 0.9490 | 1.0107 | pass |
| 250 clusters of 8, A2 = 1 on six or more scattered rows where A1 = 1, n = 2,000 | `blip[A2:1:A1]` | blip of treatment A2 at level 1, coefficient of A1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0296 to 0.0246 | 0.9540 | 0.9234 | pass |
| 250 clusters of 8, A2 = 1 on six or more scattered rows where A1 = 1, n = 2,000 | `blip[A2:1:intercept]` | blip of treatment A2 at level 1 | `cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split | -0.0052 to 0.0029 | 0.9490 | 1.0038 | pass |
<!-- /generated -->

## Theory properties

The SE ratio printed here divides the mean SE by the SD. On a few degrees of freedom it reads below
the gated root-mean-square ratio, because the mean of a square root is below the root of the mean.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `clustered_thin_calibration` | `dense40__contrast__deciding` | positive | 40 clusters of 50, A2 balanced everywhere, n = 2,000; the always against never contrast: the reported interval | coverage inside 0.935 to 0.965; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9462 to 0.9490, mean-SE ratio 0.9823 | pass |
| `clustered_thin_calibration` | `dense40__contrast__fit_wide` | diagnostic | 40 clusters of 50, A2 balanced everywhere, n = 2,000; the always against never contrast: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9388 to 0.9419, mean-SE ratio 0.9823 | reported |
| `clustered_thin_calibration` | `dense40__first__deciding` | positive | 40 clusters of 50, A2 balanced everywhere, n = 2,000; the blip of A1: the reported interval | coverage inside 0.935 to 0.965; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9473 to 0.9501, mean-SE ratio 0.9868 | pass |
| `clustered_thin_calibration` | `dense40__first__fit_wide` | diagnostic | 40 clusters of 50, A2 balanced everywhere, n = 2,000; the blip of A1: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9403 to 0.9433, mean-SE ratio 0.9868 | reported |
| `clustered_thin_calibration` | `dense40__level_a__deciding` | diagnostic | 40 clusters of 50, A2 balanced everywhere, n = 2,000; the mean under always treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9477 to 0.9587, mean-SE ratio 1.0030 | reported |
| `clustered_thin_calibration` | `dense40__level_n__deciding` | diagnostic | 40 clusters of 50, A2 balanced everywhere, n = 2,000; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9453 to 0.9565, mean-SE ratio 1.0057 | reported |
| `clustered_thin_calibration` | `dense40__modifier__deciding` | positive | 40 clusters of 50, A2 balanced everywhere, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | coverage inside 0.935 to 0.965; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9402 to 0.9432, mean-SE ratio 0.9861 | pass |
| `clustered_thin_calibration` | `dense40__modifier__fit_wide` | diagnostic | 40 clusters of 50, A2 balanced everywhere, n = 2,000; the coefficient of A1 in the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9402 to 0.9432, mean-SE ratio 0.9861 | reported |
| `clustered_thin_calibration` | `dense40__second__deciding` | positive | 40 clusters of 50, A2 balanced everywhere, n = 2,000; the intercept of the blip of A2: the reported interval | coverage inside 0.935 to 0.965; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9469 to 0.9497, mean-SE ratio 0.9837 | pass |
| `clustered_thin_calibration` | `dense40__second__fit_wide` | diagnostic | 40 clusters of 50, A2 balanced everywhere, n = 2,000; the intercept of the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9390 to 0.9421, mean-SE ratio 0.9837 | reported |
| `clustered_thin_calibration` | `dense__contrast__deciding` | positive | 50 clusters of 24 and 100 of 8, A2 balanced everywhere, n = 2,000; the always against never contrast: the reported interval | coverage inside 0.935 to 0.965; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name; the interval on average less than 0.5% wider than at the reference of all the clusters | coverage 0.9428 to 0.9510, mean-SE ratio 0.9981 | pass |
| `clustered_thin_calibration` | `dense__contrast__fit_wide` | diagnostic | 50 clusters of 24 and 100 of 8, A2 balanced everywhere, n = 2,000; the always against never contrast: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9428 to 0.9510, mean-SE ratio 0.9981 | reported |
| `clustered_thin_calibration` | `dense__first__deciding` | positive | 50 clusters of 24 and 100 of 8, A2 balanced everywhere, n = 2,000; the blip of A1: the reported interval | coverage inside 0.935 to 0.965; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name; the interval on average less than 0.5% wider than at the reference of all the clusters | coverage 0.9418 to 0.9500, mean-SE ratio 0.9929 | pass |
| `clustered_thin_calibration` | `dense__first__fit_wide` | diagnostic | 50 clusters of 24 and 100 of 8, A2 balanced everywhere, n = 2,000; the blip of A1: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9418 to 0.9500, mean-SE ratio 0.9929 | reported |
| `clustered_thin_calibration` | `dense__level_a__deciding` | diagnostic | 50 clusters of 24 and 100 of 8, A2 balanced everywhere, n = 2,000; the mean under always treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9424 to 0.9539, mean-SE ratio 1.0028 | reported |
| `clustered_thin_calibration` | `dense__level_n__deciding` | diagnostic | 50 clusters of 24 and 100 of 8, A2 balanced everywhere, n = 2,000; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9442 to 0.9555, mean-SE ratio 0.9962 | reported |
| `clustered_thin_calibration` | `dense__modifier__deciding` | positive | 50 clusters of 24 and 100 of 8, A2 balanced everywhere, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | coverage inside 0.935 to 0.965; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name; the interval on average less than 0.5% wider than at the reference of all the clusters | coverage 0.9393 to 0.9478, mean-SE ratio 0.9872 | pass |
| `clustered_thin_calibration` | `dense__modifier__fit_wide` | diagnostic | 50 clusters of 24 and 100 of 8, A2 balanced everywhere, n = 2,000; the coefficient of A1 in the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9393 to 0.9478, mean-SE ratio 0.9872 | reported |
| `clustered_thin_calibration` | `dense__second__deciding` | positive | 50 clusters of 24 and 100 of 8, A2 balanced everywhere, n = 2,000; the intercept of the blip of A2: the reported interval | coverage inside 0.935 to 0.965; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name; the interval on average less than 0.5% wider than at the reference of all the clusters | coverage 0.9425 to 0.9507, mean-SE ratio 0.9932 | pass |
| `clustered_thin_calibration` | `dense__second__fit_wide` | diagnostic | 50 clusters of 24 and 100 of 8, A2 balanced everywhere, n = 2,000; the intercept of the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9425 to 0.9507, mean-SE ratio 0.9932 | reported |
| `clustered_thin_calibration` | `few__contrast__deciding` | diagnostic | 30 clusters of 40, A2 = 0 on ten scattered rows where A1 = 1, n = 1,200; the always against never contrast: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9455 to 0.9567, mean-SE ratio 0.9862 | reported |
| `clustered_thin_calibration` | `few__contrast__fit_wide` | diagnostic | 30 clusters of 40, A2 = 0 on ten scattered rows where A1 = 1, n = 1,200; the always against never contrast: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9455 to 0.9567, mean-SE ratio 0.9862 | reported |
| `clustered_thin_calibration` | `few__first__deciding` | diagnostic | 30 clusters of 40, A2 = 0 on ten scattered rows where A1 = 1, n = 1,200; the blip of A1: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9485 to 0.9594, mean-SE ratio 0.9646 | reported |
| `clustered_thin_calibration` | `few__first__fit_wide` | diagnostic | 30 clusters of 40, A2 = 0 on ten scattered rows where A1 = 1, n = 1,200; the blip of A1: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9191 to 0.9327, mean-SE ratio 0.9646 | reported |
| `clustered_thin_calibration` | `few__level_a__deciding` | diagnostic | 30 clusters of 40, A2 = 0 on ten scattered rows where A1 = 1, n = 1,200; the mean under always treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9447 to 0.9560, mean-SE ratio 0.9923 | reported |
| `clustered_thin_calibration` | `few__level_n__deciding` | diagnostic | 30 clusters of 40, A2 = 0 on ten scattered rows where A1 = 1, n = 1,200; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9409 to 0.9525, mean-SE ratio 0.9824 | reported |
| `clustered_thin_calibration` | `few__modifier__deciding` | diagnostic | 30 clusters of 40, A2 = 0 on ten scattered rows where A1 = 1, n = 1,200; the coefficient of A1 in the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9491 to 0.9599, mean-SE ratio 0.9632 | reported |
| `clustered_thin_calibration` | `few__modifier__fit_wide` | diagnostic | 30 clusters of 40, A2 = 0 on ten scattered rows where A1 = 1, n = 1,200; the coefficient of A1 in the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9191 to 0.9327, mean-SE ratio 0.9632 | reported |
| `clustered_thin_calibration` | `few__second__deciding` | diagnostic | 30 clusters of 40, A2 = 0 on ten scattered rows where A1 = 1, n = 1,200; the intercept of the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9414 to 0.9530, mean-SE ratio 0.9764 | reported |
| `clustered_thin_calibration` | `few__second__fit_wide` | diagnostic | 30 clusters of 40, A2 = 0 on ten scattered rows where A1 = 1, n = 1,200; the intercept of the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9414 to 0.9530, mean-SE ratio 0.9764 | reported |
| `clustered_thin_calibration` | `mid__contrast__deciding` | diagnostic | 250 clusters of 8, A2 = 0 on 20 scattered rows where A1 = 1, n = 2,000; the always against never contrast: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9468 to 0.9578, mean-SE ratio 1.0100 | reported |
| `clustered_thin_calibration` | `mid__contrast__fit_wide` | diagnostic | 250 clusters of 8, A2 = 0 on 20 scattered rows where A1 = 1, n = 2,000; the always against never contrast: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9468 to 0.9578, mean-SE ratio 1.0100 | reported |
| `clustered_thin_calibration` | `mid__first__deciding` | diagnostic | 250 clusters of 8, A2 = 0 on 20 scattered rows where A1 = 1, n = 2,000; the blip of A1: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9459 to 0.9571, mean-SE ratio 0.9910 | reported |
| `clustered_thin_calibration` | `mid__first__fit_wide` | diagnostic | 250 clusters of 8, A2 = 0 on 20 scattered rows where A1 = 1, n = 2,000; the blip of A1: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9316 to 0.9441, mean-SE ratio 0.9910 | reported |
| `clustered_thin_calibration` | `mid__level_a__deciding` | diagnostic | 250 clusters of 8, A2 = 0 on 20 scattered rows where A1 = 1, n = 2,000; the mean under always treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9421 to 0.9536, mean-SE ratio 0.9994 | reported |
| `clustered_thin_calibration` | `mid__level_n__deciding` | diagnostic | 250 clusters of 8, A2 = 0 on 20 scattered rows where A1 = 1, n = 2,000; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9421 to 0.9536, mean-SE ratio 1.0019 | reported |
| `clustered_thin_calibration` | `mid__modifier__deciding` | diagnostic | 250 clusters of 8, A2 = 0 on 20 scattered rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9440 to 0.9554, mean-SE ratio 0.9905 | reported |
| `clustered_thin_calibration` | `mid__modifier__fit_wide` | diagnostic | 250 clusters of 8, A2 = 0 on 20 scattered rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9297 to 0.9424, mean-SE ratio 0.9905 | reported |
| `clustered_thin_calibration` | `mid__second__deciding` | diagnostic | 250 clusters of 8, A2 = 0 on 20 scattered rows where A1 = 1, n = 2,000; the intercept of the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9402 to 0.9519, mean-SE ratio 0.9868 | reported |
| `clustered_thin_calibration` | `mid__second__fit_wide` | diagnostic | 250 clusters of 8, A2 = 0 on 20 scattered rows where A1 = 1, n = 2,000; the intercept of the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9402 to 0.9519, mean-SE ratio 0.9868 | reported |
| `clustered_thin_calibration` | `packed__contrast__deciding` | positive | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on ten rows in four clusters, n = 2,000; the always against never contrast: the reported interval | the interval on average less than 0.5% wider than at the reference of all the clusters | coverage 0.9435 to 0.9549, mean-SE ratio 0.9958 | pass |
| `clustered_thin_calibration` | `packed__contrast__fit_wide` | diagnostic | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on ten rows in four clusters, n = 2,000; the always against never contrast: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9435 to 0.9549, mean-SE ratio 0.9958 | reported |
| `clustered_thin_calibration` | `packed__first__deciding` | positive | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on ten rows in four clusters, n = 2,000; the blip of A1: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9533 to 0.9576, mean-SE ratio 0.8907 | pass |
| `clustered_thin_calibration` | `packed__first__fit_wide` | control | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on ten rows in four clusters, n = 2,000; the blip of A1: the same fits at the reference of all the fit's clusters | control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value below that of the reported interval | coverage 0.8469 to 0.8544, mean-SE ratio 0.8907 | pass |
| `clustered_thin_calibration` | `packed__first__moment` | control | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on ten rows in four clusters, n = 2,000; the blip of A1: the same fits at a t with the moment-matched degrees of freedom of the cluster totals | control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value below that of the reported interval | coverage 0.9046 to 0.9107, mean-SE ratio 0.8907 | pass |
| `clustered_thin_calibration` | `packed__level_a__deciding` | diagnostic | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on ten rows in four clusters, n = 2,000; the mean under always treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9441 to 0.9554, mean-SE ratio 1.0035 | reported |
| `clustered_thin_calibration` | `packed__level_n__deciding` | diagnostic | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on ten rows in four clusters, n = 2,000; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9402 to 0.9519, mean-SE ratio 0.9958 | reported |
| `clustered_thin_calibration` | `packed__modifier__deciding` | positive | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on ten rows in four clusters, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9518 to 0.9562, mean-SE ratio 0.8911 | pass |
| `clustered_thin_calibration` | `packed__modifier__fit_wide` | control | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on ten rows in four clusters, n = 2,000; the coefficient of A1 in the blip of A2: the same fits at the reference of all the fit's clusters | control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value below that of the reported interval | coverage 0.8484 to 0.8559, mean-SE ratio 0.8911 | pass |
| `clustered_thin_calibration` | `packed__modifier__moment` | control | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on ten rows in four clusters, n = 2,000; the coefficient of A1 in the blip of A2: the same fits at a t with the moment-matched degrees of freedom of the cluster totals | control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value below that of the reported interval | coverage 0.9043 to 0.9104, mean-SE ratio 0.8911 | pass |
| `clustered_thin_calibration` | `packed__second__deciding` | positive | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on ten rows in four clusters, n = 2,000; the intercept of the blip of A2: the reported interval | the interval on average less than 0.5% wider than at the reference of all the clusters | coverage 0.9393 to 0.9511, mean-SE ratio 0.9805 | pass |
| `clustered_thin_calibration` | `packed__second__fit_wide` | diagnostic | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on ten rows in four clusters, n = 2,000; the intercept of the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9393 to 0.9511, mean-SE ratio 0.9805 | reported |
| `clustered_thin_calibration` | `sizes__contrast__deciding` | positive | 50 clusters of 24 and 100 of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the always against never contrast: the reported interval | the interval on average less than 0.5% wider than at the reference of all the clusters | coverage 0.9364 to 0.9485, mean-SE ratio 0.9771 | pass |
| `clustered_thin_calibration` | `sizes__contrast__fit_wide` | diagnostic | 50 clusters of 24 and 100 of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the always against never contrast: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9364 to 0.9485, mean-SE ratio 0.9771 | reported |
| `clustered_thin_calibration` | `sizes__first__deciding` | positive | 50 clusters of 24 and 100 of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the blip of A1: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9498 to 0.9543, mean-SE ratio 0.9510 | pass |
| `clustered_thin_calibration` | `sizes__first__fit_wide` | control | 50 clusters of 24 and 100 of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the blip of A1: the same fits at the reference of all the fit's clusters | control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value below that of the reported interval | coverage 0.8916 to 0.8981, mean-SE ratio 0.9510 | pass |
| `clustered_thin_calibration` | `sizes__level_a__deciding` | diagnostic | 50 clusters of 24 and 100 of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the mean under always treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9385 to 0.9504, mean-SE ratio 0.9833 | reported |
| `clustered_thin_calibration` | `sizes__level_n__deciding` | diagnostic | 50 clusters of 24 and 100 of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9396 to 0.9514, mean-SE ratio 0.9856 | reported |
| `clustered_thin_calibration` | `sizes__modifier__deciding` | positive | 50 clusters of 24 and 100 of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9505 to 0.9550, mean-SE ratio 0.9518 | pass |
| `clustered_thin_calibration` | `sizes__modifier__fit_wide` | control | 50 clusters of 24 and 100 of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the same fits at the reference of all the fit's clusters | control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value below that of the reported interval | coverage 0.8927 to 0.8991, mean-SE ratio 0.9518 | pass |
| `clustered_thin_calibration` | `sizes__second__deciding` | positive | 50 clusters of 24 and 100 of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the intercept of the blip of A2: the reported interval | the interval on average less than 0.5% wider than at the reference of all the clusters | coverage 0.9426 to 0.9541, mean-SE ratio 0.9981 | pass |
| `clustered_thin_calibration` | `sizes__second__fit_wide` | diagnostic | 50 clusters of 24 and 100 of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the intercept of the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9426 to 0.9541, mean-SE ratio 0.9981 | reported |
| `clustered_thin_calibration` | `skewed__contrast__deciding` | diagnostic | `spread0` with centred exponential noise; the always against never contrast: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9443 to 0.9556, mean-SE ratio 1.0026 | reported |
| `clustered_thin_calibration` | `skewed__contrast__fit_wide` | diagnostic | `spread0` with centred exponential noise; the always against never contrast: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9443 to 0.9556, mean-SE ratio 1.0026 | reported |
| `clustered_thin_calibration` | `skewed__first__deciding` | diagnostic | `spread0` with centred exponential noise; the blip of A1: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9263 to 0.9393, mean-SE ratio 0.9182 | reported |
| `clustered_thin_calibration` | `skewed__first__fit_wide` | diagnostic | `spread0` with centred exponential noise; the blip of A1: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.8674 to 0.8845, mean-SE ratio 0.9182 | reported |
| `clustered_thin_calibration` | `skewed__level_a__deciding` | diagnostic | `spread0` with centred exponential noise; the mean under always treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9426 to 0.9541, mean-SE ratio 0.9898 | reported |
| `clustered_thin_calibration` | `skewed__level_n__deciding` | diagnostic | `spread0` with centred exponential noise; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9422 to 0.9537, mean-SE ratio 1.0074 | reported |
| `clustered_thin_calibration` | `skewed__modifier__deciding` | diagnostic | `spread0` with centred exponential noise; the coefficient of A1 in the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9285 to 0.9413, mean-SE ratio 0.9211 | reported |
| `clustered_thin_calibration` | `skewed__modifier__fit_wide` | diagnostic | `spread0` with centred exponential noise; the coefficient of A1 in the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.8726 to 0.8894, mean-SE ratio 0.9211 | reported |
| `clustered_thin_calibration` | `skewed__second__deciding` | diagnostic | `spread0` with centred exponential noise; the intercept of the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9434 to 0.9548, mean-SE ratio 1.0111 | reported |
| `clustered_thin_calibration` | `skewed__second__fit_wide` | diagnostic | `spread0` with centred exponential noise; the intercept of the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9434 to 0.9548, mean-SE ratio 1.0111 | reported |
| `clustered_thin_calibration` | `spread0__contrast__deciding` | positive | 250 clusters of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the always against never contrast: the reported interval | the interval on average less than 0.5% wider than at the reference of all the clusters | coverage 0.9426 to 0.9541, mean-SE ratio 0.9999 | pass |
| `clustered_thin_calibration` | `spread0__contrast__fit_wide` | diagnostic | 250 clusters of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the always against never contrast: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9426 to 0.9541, mean-SE ratio 0.9999 | reported |
| `clustered_thin_calibration` | `spread0__first__deciding` | positive | 250 clusters of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the blip of A1: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9486 to 0.9532, mean-SE ratio 0.9513 | pass |
| `clustered_thin_calibration` | `spread0__first__fit_wide` | control | 250 clusters of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the blip of A1: the same fits at the reference of all the fit's clusters | control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value below that of the reported interval | coverage 0.8941 to 0.9005, mean-SE ratio 0.9513 | pass |
| `clustered_thin_calibration` | `spread0__level_a__deciding` | diagnostic | 250 clusters of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the mean under always treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9425 to 0.9540, mean-SE ratio 0.9940 | reported |
| `clustered_thin_calibration` | `spread0__level_n__deciding` | diagnostic | 250 clusters of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9397 to 0.9515, mean-SE ratio 0.9898 | reported |
| `clustered_thin_calibration` | `spread0__modifier__deciding` | positive | 250 clusters of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9498 to 0.9543, mean-SE ratio 0.9536 | pass |
| `clustered_thin_calibration` | `spread0__modifier__fit_wide` | control | 250 clusters of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the same fits at the reference of all the fit's clusters | control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value below that of the reported interval | coverage 0.8960 to 0.9023, mean-SE ratio 0.9536 | pass |
| `clustered_thin_calibration` | `spread0__second__deciding` | positive | 250 clusters of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the intercept of the blip of A2: the reported interval | the interval on average less than 0.5% wider than at the reference of all the clusters | coverage 0.9401 to 0.9518, mean-SE ratio 0.9944 | pass |
| `clustered_thin_calibration` | `spread0__second__fit_wide` | diagnostic | 250 clusters of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000; the intercept of the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9401 to 0.9518, mean-SE ratio 0.9944 | reported |
| `clustered_thin_calibration` | `spread1__contrast__deciding` | positive | 250 clusters of 8, A2 = 1 on six or more scattered rows where A1 = 1, n = 2,000; the always against never contrast: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9489 to 0.9535, mean-SE ratio 0.9537 | pass |
| `clustered_thin_calibration` | `spread1__contrast__fit_wide` | control | 250 clusters of 8, A2 = 1 on six or more scattered rows where A1 = 1, n = 2,000; the always against never contrast: the same fits at the reference of all the fit's clusters | control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value below that of the reported interval | coverage 0.8938 to 0.9002, mean-SE ratio 0.9537 | pass |
| `clustered_thin_calibration` | `spread1__first__deciding` | positive | 250 clusters of 8, A2 = 1 on six or more scattered rows where A1 = 1, n = 2,000; the blip of A1: the reported interval | the interval on average less than 0.5% wider than at the reference of all the clusters | coverage 0.9428 to 0.9542, mean-SE ratio 0.9906 | pass |
| `clustered_thin_calibration` | `spread1__first__fit_wide` | diagnostic | 250 clusters of 8, A2 = 1 on six or more scattered rows where A1 = 1, n = 2,000; the blip of A1: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9428 to 0.9542, mean-SE ratio 0.9906 | reported |
| `clustered_thin_calibration` | `spread1__level_a__deciding` | positive | 250 clusters of 8, A2 = 1 on six or more scattered rows where A1 = 1, n = 2,000; the mean under always treat: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9482 to 0.9528, mean-SE ratio 0.9509 | pass |
| `clustered_thin_calibration` | `spread1__level_a__fit_wide` | control | 250 clusters of 8, A2 = 1 on six or more scattered rows where A1 = 1, n = 2,000; the mean under always treat: the same fits at the reference of all the fit's clusters | control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value below that of the reported interval | coverage 0.8910 to 0.8975, mean-SE ratio 0.9509 | pass |
| `clustered_thin_calibration` | `spread1__level_n__deciding` | diagnostic | 250 clusters of 8, A2 = 1 on six or more scattered rows where A1 = 1, n = 2,000; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9352 to 0.9474, mean-SE ratio 0.9779 | reported |
| `clustered_thin_calibration` | `spread1__modifier__deciding` | positive | 250 clusters of 8, A2 = 1 on six or more scattered rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9488 to 0.9534, mean-SE ratio 0.9537 | pass |
| `clustered_thin_calibration` | `spread1__modifier__fit_wide` | control | 250 clusters of 8, A2 = 1 on six or more scattered rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the same fits at the reference of all the fit's clusters | control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value below that of the reported interval | coverage 0.8940 to 0.9004, mean-SE ratio 0.9537 | pass |
| `clustered_thin_calibration` | `spread1__second__deciding` | positive | 250 clusters of 8, A2 = 1 on six or more scattered rows where A1 = 1, n = 2,000; the intercept of the blip of A2: the reported interval | the interval on average less than 0.5% wider than at the reference of all the clusters | coverage 0.9419 to 0.9535, mean-SE ratio 0.9948 | pass |
| `clustered_thin_calibration` | `spread1__second__fit_wide` | diagnostic | 250 clusters of 8, A2 = 1 on six or more scattered rows where A1 = 1, n = 2,000; the intercept of the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9419 to 0.9535, mean-SE ratio 0.9948 | reported |
| `clustered_thin_calibration` | `uneven__contrast__deciding` | diagnostic | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on 13 rows in five clusters, six of them in one, n = 2,000; the always against never contrast: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9419 to 0.9535, mean-SE ratio 0.9890 | reported |
| `clustered_thin_calibration` | `uneven__contrast__fit_wide` | diagnostic | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on 13 rows in five clusters, six of them in one, n = 2,000; the always against never contrast: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9419 to 0.9535, mean-SE ratio 0.9890 | reported |
| `clustered_thin_calibration` | `uneven__first__deciding` | diagnostic | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on 13 rows in five clusters, six of them in one, n = 2,000; the blip of A1: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9463 to 0.9574, mean-SE ratio 0.8302 | reported |
| `clustered_thin_calibration` | `uneven__first__fit_wide` | diagnostic | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on 13 rows in five clusters, six of them in one, n = 2,000; the blip of A1: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.8273 to 0.8464, mean-SE ratio 0.8302 | reported |
| `clustered_thin_calibration` | `uneven__level_a__deciding` | diagnostic | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on 13 rows in five clusters, six of them in one, n = 2,000; the mean under always treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9410 to 0.9526, mean-SE ratio 0.9964 | reported |
| `clustered_thin_calibration` | `uneven__level_n__deciding` | diagnostic | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on 13 rows in five clusters, six of them in one, n = 2,000; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9400 to 0.9518, mean-SE ratio 0.9970 | reported |
| `clustered_thin_calibration` | `uneven__modifier__deciding` | diagnostic | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on 13 rows in five clusters, six of them in one, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9436 to 0.9550, mean-SE ratio 0.8329 | reported |
| `clustered_thin_calibration` | `uneven__modifier__fit_wide` | diagnostic | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on 13 rows in five clusters, six of them in one, n = 2,000; the coefficient of A1 in the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.8301 to 0.8491, mean-SE ratio 0.8329 | reported |
| `clustered_thin_calibration` | `uneven__second__deciding` | diagnostic | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on 13 rows in five clusters, six of them in one, n = 2,000; the intercept of the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9379 to 0.9499, mean-SE ratio 0.9851 | reported |
| `clustered_thin_calibration` | `uneven__second__fit_wide` | diagnostic | 200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on 13 rows in five clusters, six of them in one, n = 2,000; the intercept of the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9379 to 0.9499, mean-SE ratio 0.9851 | reported |
| `clustered_thin_calibration` | `weighted__contrast__deciding` | diagnostic | `spread0` with lognormal weights; the always against never contrast: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9394 to 0.9512, mean-SE ratio 0.9930 | reported |
| `clustered_thin_calibration` | `weighted__contrast__fit_wide` | diagnostic | `spread0` with lognormal weights; the always against never contrast: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9394 to 0.9512, mean-SE ratio 0.9930 | reported |
| `clustered_thin_calibration` | `weighted__first__deciding` | diagnostic | `spread0` with lognormal weights; the blip of A1: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9595 to 0.9691, mean-SE ratio 0.9203 | reported |
| `clustered_thin_calibration` | `weighted__first__fit_wide` | diagnostic | `spread0` with lognormal weights; the blip of A1: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.8774 to 0.8939, mean-SE ratio 0.9203 | reported |
| `clustered_thin_calibration` | `weighted__level_a__deciding` | diagnostic | `spread0` with lognormal weights; the mean under always treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9367 to 0.9487, mean-SE ratio 0.9890 | reported |
| `clustered_thin_calibration` | `weighted__level_n__deciding` | diagnostic | `spread0` with lognormal weights; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9390 to 0.9508, mean-SE ratio 0.9875 | reported |
| `clustered_thin_calibration` | `weighted__modifier__deciding` | diagnostic | `spread0` with lognormal weights; the coefficient of A1 in the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9590 to 0.9687, mean-SE ratio 0.9212 | reported |
| `clustered_thin_calibration` | `weighted__modifier__fit_wide` | diagnostic | `spread0` with lognormal weights; the coefficient of A1 in the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.8771 to 0.8936, mean-SE ratio 0.9212 | reported |
| `clustered_thin_calibration` | `weighted__second__deciding` | diagnostic | `spread0` with lognormal weights; the intercept of the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9422 to 0.9537, mean-SE ratio 0.9883 | reported |
| `clustered_thin_calibration` | `weighted__second__fit_wide` | diagnostic | `spread0` with lognormal weights; the intercept of the blip of A2: the same fits at the reference of all the fit's clusters | none. The row is a diagnostic and states no verdict | coverage 0.9422 to 0.9537, mean-SE ratio 0.9883 | reported |
<!-- /generated -->

## Result

All 74 gates pass. The nine thin targets cover 0.9505 to 0.9555. At the reference of all the
clusters the same fits cover 0.8507 to 0.8992, and each fails its band as declared. On `packed` the
moment-matched $t$ covers 0.9074 and 0.9077. The width gates all read a ratio of 1, so the rule left
those estimates unchanged.

A thin estimate of a gated cell has a median of 3.9 to 6.4 deciding clusters. Fewer than 0.4% of the
fits in any gated cell have fewer than 3.8, so the range from 3 to 3.8 is shown and not measured on
its own. The least count is 3.15, in `sizes`.

**Where the estimate meets the switch.** On `dense40` the modifier covers 0.9417 and the other three
targets 0.9476 to 0.9487. The modifier has 39.99 deciding clusters. They round to 40, where a
clustered estimate moves to the normal reference. The study module declared this reading before the
run. The rule does not change it, because every clustered estimate has the switch, except a
fold-evaluated one ([few clusters](../inference.md#few-clusters)).

The other three targets of `dense40` have 38 to 39 deciding clusters, and
94% to 100% of their fits read a $t$. Their intervals are on average about
3% wider than at the reference of all the clusters. No gate reads that width.

Five cells carry no gate:

- **Uneven packing.** On `uneven`, one cluster holds 6 of the 13 rare rows. Coverage is 0.9521 and
  0.9495, but the root-mean-square SE is about 0.91 of the SD. A short standard error and a wide $t$
  offset each other here, and no argument says they must elsewhere.
- **Skewed noise.** Coverage is 0.9330 and 0.9351 on `skewed`, with the right root-mean-square SE.
  The $t$ assumes noise that is roughly normal when few clusters decide.
- **Weights.** Coverage is 0.9645 and 0.9641 on `weighted`, on the 62% of attempts that the cell
  floor let through.
- **More rows, or fewer clusters.** The thin estimates cover 0.9499 to 0.9547 on `mid` and `few`.

`spread1` kept 49% of its attempts. The rest were refused because a training fold separated the rare
level, so its coverage describes the samples on which the default `GLM` returns.

Every kept fit outside `dense` has at least one estimate on a $t$, so a simultaneous band over all
its estimates is refused (`share_band_lost` in `attempts.csv`). The default band holds the means and
their contrast alone. It is left out in `spread1`, `dense40` and `few`, and in 0.03% of the
`weighted` fits.

## Fitting failures

No fit failed for a reason outside the declared refusals.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2000 | primary replications |
| `n` | 2000 | observations per primary replication |
| `max_standardized_bias` | 0.0569 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9385 | lowest measured primary coverage |
| `independent_tests_total` | 24 | implementation-estimand tests against known truth |
| `independent_tests_passed` | 24 | of those, passing |
| `property_cells_total` | 36 | property cells with a verdict |
| `property_cells_passed` | 36 | of those, passing |
| `property_cells_reported` | 77 | property cells reported without a verdict |
| `subject_failures` | 0 | primary replications lost to a fitting failure |
| `properties[clustered_thin_calibration/spread0__first__deciding]:coverage` | 0.9509 | `spread0`, blip of A1, coverage |
| `properties[clustered_thin_calibration/spread0__modifier__deciding]:coverage` | 0.9521 | `spread0`, modifier, coverage |
| `properties[clustered_thin_calibration/spread1__modifier__deciding]:coverage` | 0.9511 | `spread1`, modifier, coverage |
| `properties[clustered_thin_calibration/spread1__contrast__deciding]:coverage` | 0.9512 | `spread1`, always against never, coverage |
| `properties[clustered_thin_calibration/spread1__level_a__deciding]:coverage` | 0.9505 | `spread1`, mean under always, coverage |
| `properties[clustered_thin_calibration/sizes__first__deciding]:coverage` | 0.9521 | `sizes`, blip of A1, coverage |
| `properties[clustered_thin_calibration/sizes__modifier__deciding]:coverage` | 0.9528 | `sizes`, modifier, coverage |
| `properties[clustered_thin_calibration/packed__first__deciding]:coverage` | 0.9555 | `packed`, blip of A1, coverage |
| `properties[clustered_thin_calibration/packed__modifier__deciding]:coverage` | 0.9540 | `packed`, modifier, coverage |
| `properties[clustered_thin_calibration/spread0__first__fit_wide]:coverage` | 0.8973 | `spread0`, blip of A1, coverage at the reference of all the clusters |
| `properties[clustered_thin_calibration/spread0__modifier__fit_wide]:coverage` | 0.8992 | `spread0`, modifier, coverage at the reference of all the clusters |
| `properties[clustered_thin_calibration/spread1__modifier__fit_wide]:coverage` | 0.8973 | `spread1`, modifier, coverage at the reference of all the clusters |
| `properties[clustered_thin_calibration/spread1__contrast__fit_wide]:coverage` | 0.8970 | `spread1`, always against never, coverage at the reference of all the clusters |
| `properties[clustered_thin_calibration/spread1__level_a__fit_wide]:coverage` | 0.8943 | `spread1`, mean under always, coverage at the reference of all the clusters |
| `properties[clustered_thin_calibration/sizes__first__fit_wide]:coverage` | 0.8949 | `sizes`, blip of A1, coverage at the reference of all the clusters |
| `properties[clustered_thin_calibration/sizes__modifier__fit_wide]:coverage` | 0.8960 | `sizes`, modifier, coverage at the reference of all the clusters |
| `properties[clustered_thin_calibration/packed__first__fit_wide]:coverage` | 0.8507 | `packed`, blip of A1, coverage at the reference of all the clusters |
| `properties[clustered_thin_calibration/packed__modifier__fit_wide]:coverage` | 0.8522 | `packed`, modifier, coverage at the reference of all the clusters |
| `properties[clustered_thin_calibration/packed__first__moment]:coverage` | 0.9077 | `packed`, blip of A1, coverage at the moment-matched $t$ |
| `properties[clustered_thin_calibration/packed__modifier__moment]:coverage` | 0.9074 | `packed`, modifier, coverage at the moment-matched $t$ |
| `properties[clustered_thin_calibration/dense40__first__deciding]:coverage` | 0.9487 | `dense40`, blip of A1, coverage |
| `properties[clustered_thin_calibration/dense40__second__deciding]:coverage` | 0.9483 | `dense40`, intercept of the blip of A2, coverage |
| `properties[clustered_thin_calibration/dense40__modifier__deciding]:coverage` | 0.9417 | `dense40`, modifier, coverage |
| `properties[clustered_thin_calibration/dense40__contrast__deciding]:coverage` | 0.9476 | `dense40`, always against never, coverage |
| `properties[clustered_thin_calibration/uneven__first__deciding]:coverage` | 0.9521 | `uneven`, blip of A1, coverage, reported |
| `properties[clustered_thin_calibration/uneven__modifier__deciding]:coverage` | 0.9495 | `uneven`, modifier, coverage, reported |
| `properties[clustered_thin_calibration/skewed__first__deciding]:coverage` | 0.9330 | `skewed`, blip of A1, coverage, reported |
| `properties[clustered_thin_calibration/skewed__modifier__deciding]:coverage` | 0.9351 | `skewed`, modifier, coverage, reported |
| `properties[clustered_thin_calibration/weighted__first__deciding]:coverage` | 0.9645 | `weighted`, blip of A1, coverage, reported |
| `properties[clustered_thin_calibration/weighted__modifier__deciding]:coverage` | 0.9641 | `weighted`, modifier, coverage, reported |
| `properties[clustered_thin_calibration/mid__first__deciding]:coverage` | 0.9517 | `mid`, blip of A1, coverage, reported |
| `properties[clustered_thin_calibration/mid__modifier__deciding]:coverage` | 0.9499 | `mid`, modifier, coverage, reported |
| `properties[clustered_thin_calibration/few__first__deciding]:coverage` | 0.9542 | `few`, blip of A1, coverage, reported |
| `properties[clustered_thin_calibration/few__modifier__deciding]:coverage` | 0.9547 | `few`, modifier, coverage, reported |
| `properties[clustered_thin_calibration/uneven__first__deciding]:se_ratio` | 0.8302 | `uneven`, blip of A1, mean-SE ratio, reported |
| `properties[clustered_thin_calibration/uneven__modifier__deciding]:se_ratio` | 0.8329 | `uneven`, modifier, mean-SE ratio, reported |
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
| skewed outcomes | with strongly skewed noise such an interval covers about 0.93 |
| very uneven packing | where one cluster holds about half of the rows that decide an estimate, the standard error is about 9% short at root mean square |
| 40 deciding clusters | an estimate at the switch reads the normal reference and covers about 0.94 |
| 3 to 3.8 deciding clusters | such an estimate shows an interval, and too few gated fits fell there to gate it. The estimates that did covered about 0.97. Below 3 the interval is withheld |
| several decisive directions | the count is approximate where more than one thin cell decides an estimate |
| treatment of individuals | every law treats rows, and not whole clusters |
| continuous outcomes | every law has a continuous outcome. A yes/no outcome near the floor is not measured |
| conditional on a fit that returns | samples with fewer than five rows' worth of information are refused, and many near the floor are refused by a learner |
| learners | the `GLM` of each node is correct for its law. No other learner is measured |
| one split of five folds, two nodes | other fold counts, repeated splits, and longer histories are not measured here |

## Scope of the checks

An estimate that fewer than 40 clusters decide reads a Student t. In three laws with 200 or 250
clusters, such estimates covered 0.951 to 0.955 (snmm-clustered-thin), given a fit that returned.
A median of about four to six clusters decided them. At most 0.08% of those fits had fewer than
3.8 deciding clusters, and the least count was 3.3. An estimate with a count from 3 to 3.8 shows
an interval that was not measured on its own. At about 21 deciding clusters coverage was 0.950 to
0.952, reported and not gated. Treatment assigned by cluster was not measured. The gated checks of
the reference mean read the normal interval. Its Student t rests on the cells of the other
estimates.

## Reproduction

`tests/canonical/snmm_clustered_thin/regenerate.py` is the run. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/snmm_clustered_thin/manifest.json)
records the commit, the seeds and the artifact hashes, and
[`properties.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/snmm_clustered_thin/properties.csv)
holds every cell's measured row.

# Structural nested mean model near the information floor

**Recorded before** X318, the Student $t$ reference sized by the clusters that decide each estimate,
listed in the [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md) that
identifies the recorded run. The change moves only the two clustered cells, which state no verdict.
Their coverage near 0.89 is that of the earlier normal reference. The [study of few deciding
clusters](snmm-clustered-thin.md) measures the shipped interval. Every gated cell is unclustered, so
the result stands.

The run also predates the row-block [`GLM`](../nuisance-learners.md) and the closed form of the hazard
walk's score scale (X137), which move numbers by rounding. Ten replicates on both versions give the
same estimates and standard errors within 1e-13, and the same coverage indicators. The interval
limits move by up to 5e-5 relative, because the count of rows behind the Student $t$ degrees of
freedom reads rounding noise in both versions. The result stands.

The run also predates the Student $t$ sized by the [rows that decide each
estimate](../structural-dynamic-effects.md#deciding-rows-and-clusters) and the exact form of the leverage
correction (X327). Both widen the intervals of the thin estimates. A paired probe of 2,000 committed fits
of each of the three rare laws raises the coverage of the six gated estimates by 0.008 to 0.014. Each
committed 99% interval stays below 0.97 when it is moved by that shift with the error of the probe, so
the result stands. The [study of few deciding rows](snmm-few-rows.md) measures the shipped interval on
the same laws, and it is the current evidence for thin estimates.

This study checks the 95% intervals of {class}`~cleverly.longitudinal.StructuralNestedMean` where a
coefficient rests on a few rows. The first-order variance is too small there, because each row pulls
the fit toward itself. The reported curves carry
[the leverage correction](../structural-dynamic-effects.md#the-leverage-correction). On three laws
with a rare treatment level, the study gates coverage tightly enough that the same fits without the
correction fail.

No canonical implementation is compared. EconML `DynamicDML` ships the first-order variance, which is
the control here, and the zero-row equivalence artifact records the absence.

## What was tested

Each cell fits its declared number of *kept fits*: samples are redrawn until a fit returns an interval.
Coverage is conditional on a fit that returns.

| cell | law | n | kept fits | gated |
| --- | --- | --- | --- | --- |
| `rare0` | two binary nodes, with A2 = 0 rare where A1 = 1 | 2,000 | 60,000 | the blip of A1, and the coefficient of A1 in the blip of A2 (the modifier) |
| `rare1` | the mirror, with A2 = 1 rare where A1 = 1 | 2,000 | 60,000 | the modifier, and always against never |
| `r04b` | normal baseline covariate, logistic treatments, A2 = 0 rare where A1 = 1 | 2,000 | 60,000 | as `rare0` |
| `dense` | the law of `rare0` with A2 balanced | 2,000 | 20,000 | the three blip coefficients and the contrast |
| `band_*_glm` | six laws whose least informed contrast holds 5 to 10 rows' worth of information | 500 and 2,000 | 10,000 each, and 40,000 for `balanced` | the coefficient that rests on that contrast |
| `band_*_spline` | the same samples with additive spline learners | 500 and 2,000 | 2,400 each | none |
| `weighted` | `rare0` with lognormal weights | 2,000 | 10,000 | none |
| `clustered_equal`, `clustered_unequal` | `rare0` in 200 clusters with a shared outcome intercept | 2,000 | 10,000 each | none |

The three rare laws condition on at least six rows at the rare level. Every fit uses five folds and
one split, and `GLM` learners outside the spline cells.

| gate | rule |
| --- | --- |
| coverage | the exact 99% interval lies inside [0.94, 0.97] for the rare laws, [0.935, 0.965] for `dense` and [0.92, 0.98] for the bands |
| SE ratio | the 99% bootstrap interval of the root-mean-square SE over the SD of the estimate lies inside [0.93, 1.07] |
| control | without the correction, the coverage interval leaves [0.94, 0.97] and lies wholly below 0.95 |
| dense guard | the correction widens the interval by less than 0.5% on average, and no fit warns of a thin cell |
| refusals | at most 1% of the attempts are refused for a reason the study does not name |

The verdicts are in [`gates.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/snmm_near_floor/gates.csv). What the kept fits leave out, by reason, is in
[`attempts.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/snmm_near_floor/attempts.csv).

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the law of `rare0` with A2 balanced everywhere, n = 2,000 | `ate_regimen[a vs n]` | difference in counterfactual means, treat at both nodes against treat at neither | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0046 to 0.0051 | 0.9545 | 1.0247 | pass |
| the law of `rare0` with A2 balanced everywhere, n = 2,000 | `blip[A1:1:intercept]` | blip of treatment A1 at level 1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0018 to 0.0078 | 0.9540 | 1.0294 | pass |
| the law of `rare0` with A2 balanced everywhere, n = 2,000 | `blip[A2:1:A1]` | blip of treatment A2 at level 1, coefficient of A1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0104 to -0.000106 | 0.9495 | 1.0024 | pass |
| the law of `rare0` with A2 balanced everywhere, n = 2,000 | `blip[A2:1:intercept]` | blip of treatment A2 at level 1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0011 to 0.0061 | 0.9495 | 1.0145 | pass |
| normal W and logistic treatments, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000 | `ate_regimen[a vs n]` | difference in counterfactual means, treat at both nodes against treat at neither | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0065 to 0.0028 | 0.9375 | 0.9609 | pass |
| normal W and logistic treatments, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000 | `blip[A1:1:intercept]` | blip of treatment A1 at level 1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0277 to 0.0195 | 0.9470 | 0.9678 | pass |
| normal W and logistic treatments, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000 | `blip[A2:1:A1]` | blip of treatment A2 at level 1, coefficient of A1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0213 to 0.0258 | 0.9450 | 0.9721 | pass |
| normal W and logistic treatments, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000 | `blip[A2:1:intercept]` | blip of treatment A2 at level 1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0038 to 0.0038 | 0.9560 | 1.0121 | pass |
| two binary nodes, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000 | `ate_regimen[a vs n]` | difference in counterfactual means, treat at both nodes against treat at neither | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0038 to 0.0056 | 0.9395 | 0.9830 | pass |
| two binary nodes, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000 | `blip[A1:1:intercept]` | blip of treatment A1 at level 1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0220 to 0.0260 | 0.9500 | 0.9419 | pass |
| two binary nodes, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000 | `blip[A2:1:A1]` | blip of treatment A2 at level 1, coefficient of A1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0242 to 0.0240 | 0.9520 | 0.9378 | pass |
| two binary nodes, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000 | `blip[A2:1:intercept]` | blip of treatment A2 at level 1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0046 to 0.0027 | 0.9470 | 1.0001 | pass |
| two binary nodes, A2 = 1 rare where A1 = 1, drawn given six or more such rows, n = 2,000 | `ate_regimen[a vs n]` | difference in counterfactual means, treat at both nodes against treat at neither | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0308 to 0.0164 | 0.9495 | 0.9637 | pass |
| two binary nodes, A2 = 1 rare where A1 = 1, drawn given six or more such rows, n = 2,000 | `blip[A1:1:intercept]` | blip of treatment A1 at level 1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0022 to 0.0067 | 0.9570 | 1.0291 | pass |
| two binary nodes, A2 = 1 rare where A1 = 1, drawn given six or more such rows, n = 2,000 | `blip[A2:1:A1]` | blip of treatment A2 at level 1, coefficient of A1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0317 to 0.0156 | 0.9455 | 0.9614 | pass |
| two binary nodes, A2 = 1 rare where A1 = 1, drawn given six or more such rows, n = 2,000 | `blip[A2:1:intercept]` | blip of treatment A2 at level 1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0051 to 0.0023 | 0.9460 | 0.9905 | pass |
<!-- /generated -->

## Theory properties

The SE ratio printed here divides the mean SE by the SD. On a few degrees of freedom it reads below the
gated root-mean-square ratio, because the mean of a square root is below the root of the mean.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `near_floor_calibration` | `band_additive_n2000_glm__target__corrected` | positive | additive blip features, A2 = 1 rare where V = 1, 5 to 10 rows' worth of information, n = 2,000, `GLM` learners; the coefficient that rests on the cell: the reported interval | coverage inside 0.92 to 0.98; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9501 to 0.9608, mean-SE ratio 0.9671 | pass |
| `near_floor_calibration` | `band_additive_n2000_glm__target__uncorrected` | diagnostic | additive blip features, A2 = 1 rare where V = 1, 5 to 10 rows' worth of information, n = 2,000, `GLM` learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9352 to 0.9474, mean-SE ratio 0.9073 | reported |
| `near_floor_calibration` | `band_additive_n2000_spline__target__corrected` | diagnostic | additive blip features, A2 = 1 rare where V = 1, 5 to 10 rows' worth of information, n = 2,000, additive spline learners; the coefficient that rests on the cell: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9476 to 0.9689, mean-SE ratio 0.9797 | reported |
| `near_floor_calibration` | `band_additive_n2000_spline__target__uncorrected` | diagnostic | additive blip features, A2 = 1 rare where V = 1, 5 to 10 rows' worth of information, n = 2,000, additive spline learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9369 to 0.9604, mean-SE ratio 0.9199 | reported |
| `near_floor_calibration` | `band_additive_n500_glm__target__corrected` | positive | additive blip features, A2 = 1 rare where V = 1, 5 to 10 rows' worth of information, n = 500, `GLM` learners; the coefficient that rests on the cell: the reported interval | coverage inside 0.92 to 0.98; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9411 to 0.9527, mean-SE ratio 0.9623 | pass |
| `near_floor_calibration` | `band_additive_n500_glm__target__uncorrected` | diagnostic | additive blip features, A2 = 1 rare where V = 1, 5 to 10 rows' worth of information, n = 500, `GLM` learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9305 to 0.9431, mean-SE ratio 0.9206 | reported |
| `near_floor_calibration` | `band_additive_n500_spline__target__corrected` | diagnostic | additive blip features, A2 = 1 rare where V = 1, 5 to 10 rows' worth of information, n = 500, additive spline learners; the coefficient that rests on the cell: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9360 to 0.9597, mean-SE ratio 0.9450 | reported |
| `near_floor_calibration` | `band_additive_n500_spline__target__uncorrected` | diagnostic | additive blip features, A2 = 1 rare where V = 1, 5 to 10 rows' worth of information, n = 500, additive spline learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9223 to 0.9484, mean-SE ratio 0.9049 | reported |
| `near_floor_calibration` | `band_balanced_n2000_glm__target__corrected` | positive | a small cell A1 V = 1 with both levels of A2 thin, 5 to 10 rows' worth of information, n = 2,000, `GLM` learners; the coefficient that rests on the cell: the reported interval | coverage inside 0.92 to 0.98; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9465 to 0.9522, mean-SE ratio 0.9479 | pass |
| `near_floor_calibration` | `band_balanced_n2000_glm__target__uncorrected` | diagnostic | a small cell A1 V = 1 with both levels of A2 thin, 5 to 10 rows' worth of information, n = 2,000, `GLM` learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9406 to 0.9466, mean-SE ratio 0.9241 | reported |
| `near_floor_calibration` | `band_balanced_n2000_spline__target__corrected` | diagnostic | a small cell A1 V = 1 with both levels of A2 thin, 5 to 10 rows' worth of information, n = 2,000, additive spline learners; the coefficient that rests on the cell: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9287 to 0.9537, mean-SE ratio 0.9373 | reported |
| `near_floor_calibration` | `band_balanced_n2000_spline__target__uncorrected` | diagnostic | a small cell A1 V = 1 with both levels of A2 thin, 5 to 10 rows' worth of information, n = 2,000, additive spline learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9214 to 0.9477, mean-SE ratio 0.9137 | reported |
| `near_floor_calibration` | `band_balanced_n500_glm__target__corrected` | positive | a small cell A1 V = 1 with both levels of A2 thin, 5 to 10 rows' worth of information, n = 500, `GLM` learners; the coefficient that rests on the cell: the reported interval | coverage inside 0.92 to 0.98; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9455 to 0.9512, mean-SE ratio 0.9504 | pass |
| `near_floor_calibration` | `band_balanced_n500_glm__target__uncorrected` | diagnostic | a small cell A1 V = 1 with both levels of A2 thin, 5 to 10 rows' worth of information, n = 500, `GLM` learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9400 to 0.9460, mean-SE ratio 0.9273 | reported |
| `near_floor_calibration` | `band_balanced_n500_spline__target__corrected` | diagnostic | a small cell A1 V = 1 with both levels of A2 thin, 5 to 10 rows' worth of information, n = 500, additive spline learners; the coefficient that rests on the cell: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9324 to 0.9567, mean-SE ratio 0.9338 | reported |
| `near_floor_calibration` | `band_balanced_n500_spline__target__uncorrected` | diagnostic | a small cell A1 V = 1 with both levels of A2 thin, 5 to 10 rows' worth of information, n = 500, additive spline learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9255 to 0.9511, mean-SE ratio 0.9093 | reported |
| `near_floor_calibration` | `band_complement_n2000_glm__target__corrected` | positive | A2 = 0 rare where A1 = 0, 5 to 10 rows' worth of information, n = 2,000, `GLM` learners; the coefficient that rests on the cell: the reported interval | coverage inside 0.92 to 0.98; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9519 to 0.9624, mean-SE ratio 0.9704 | pass |
| `near_floor_calibration` | `band_complement_n2000_glm__target__uncorrected` | diagnostic | A2 = 0 rare where A1 = 0, 5 to 10 rows' worth of information, n = 2,000, `GLM` learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9382 to 0.9501, mean-SE ratio 0.9033 | reported |
| `near_floor_calibration` | `band_complement_n2000_spline__target__corrected` | diagnostic | A2 = 0 rare where A1 = 0, 5 to 10 rows' worth of information, n = 2,000, additive spline learners; the coefficient that rests on the cell: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9448 to 0.9667, mean-SE ratio 0.9590 | reported |
| `near_floor_calibration` | `band_complement_n2000_spline__target__uncorrected` | diagnostic | A2 = 0 rare where A1 = 0, 5 to 10 rows' worth of information, n = 2,000, additive spline learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9360 to 0.9597, mean-SE ratio 0.8942 | reported |
| `near_floor_calibration` | `band_complement_n500_glm__target__corrected` | positive | A2 = 0 rare where A1 = 0, 5 to 10 rows' worth of information, n = 500, `GLM` learners; the coefficient that rests on the cell: the reported interval | coverage inside 0.92 to 0.98; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9487 to 0.9595, mean-SE ratio 0.9601 | pass |
| `near_floor_calibration` | `band_complement_n500_glm__target__uncorrected` | diagnostic | A2 = 0 rare where A1 = 0, 5 to 10 rows' worth of information, n = 500, `GLM` learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9338 to 0.9461, mean-SE ratio 0.9000 | reported |
| `near_floor_calibration` | `band_complement_n500_spline__target__corrected` | diagnostic | A2 = 0 rare where A1 = 0, 5 to 10 rows' worth of information, n = 500, additive spline learners; the coefficient that rests on the cell: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9282 to 0.9533, mean-SE ratio 0.8646 | reported |
| `near_floor_calibration` | `band_complement_n500_spline__target__uncorrected` | diagnostic | A2 = 0 rare where A1 = 0, 5 to 10 rows' worth of information, n = 500, additive spline learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9169 to 0.9439, mean-SE ratio 0.8143 | reported |
| `near_floor_calibration` | `band_product_n2000_glm__target__corrected` | positive | A2 = 1 rare where A1 V = 1, 5 to 10 rows' worth of information, n = 2,000, `GLM` learners; the coefficient that rests on the cell: the reported interval | coverage inside 0.92 to 0.98; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9483 to 0.9592, mean-SE ratio 0.9661 | pass |
| `near_floor_calibration` | `band_product_n2000_glm__target__uncorrected` | diagnostic | A2 = 1 rare where A1 V = 1, 5 to 10 rows' worth of information, n = 2,000, `GLM` learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9347 to 0.9469, mean-SE ratio 0.9027 | reported |
| `near_floor_calibration` | `band_product_n2000_spline__target__corrected` | diagnostic | A2 = 1 rare where A1 V = 1, 5 to 10 rows' worth of information, n = 2,000, additive spline learners; the coefficient that rests on the cell: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9337 to 0.9578, mean-SE ratio 0.9698 | reported |
| `near_floor_calibration` | `band_product_n2000_spline__target__uncorrected` | diagnostic | A2 = 1 rare where A1 V = 1, 5 to 10 rows' worth of information, n = 2,000, additive spline learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9214 to 0.9477, mean-SE ratio 0.9077 | reported |
| `near_floor_calibration` | `band_product_n500_glm__target__corrected` | positive | A2 = 1 rare where A1 V = 1, 5 to 10 rows' worth of information, n = 500, `GLM` learners; the coefficient that rests on the cell: the reported interval | coverage inside 0.92 to 0.98; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9442 to 0.9555, mean-SE ratio 0.9606 | pass |
| `near_floor_calibration` | `band_product_n500_glm__target__uncorrected` | diagnostic | A2 = 1 rare where A1 V = 1, 5 to 10 rows' worth of information, n = 500, `GLM` learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9334 to 0.9458, mean-SE ratio 0.9112 | reported |
| `near_floor_calibration` | `band_product_n500_spline__target__corrected` | diagnostic | A2 = 1 rare where A1 V = 1, 5 to 10 rows' worth of information, n = 500, additive spline learners; the coefficient that rests on the cell: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9397 to 0.9626, mean-SE ratio 0.9408 | reported |
| `near_floor_calibration` | `band_product_n500_spline__target__uncorrected` | diagnostic | A2 = 1 rare where A1 V = 1, 5 to 10 rows' worth of information, n = 500, additive spline learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9328 to 0.9570, mean-SE ratio 0.8946 | reported |
| `near_floor_calibration` | `band_r04_n2000_glm__target__corrected` | positive | A2 = 1 rare where A1 = 1, 5 to 10 rows' worth of information, n = 2,000, `GLM` learners; the coefficient that rests on the cell: the reported interval | coverage inside 0.92 to 0.98; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9471 to 0.9581, mean-SE ratio 0.9620 | pass |
| `near_floor_calibration` | `band_r04_n2000_glm__target__uncorrected` | diagnostic | A2 = 1 rare where A1 = 1, 5 to 10 rows' worth of information, n = 2,000, `GLM` learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9336 to 0.9460, mean-SE ratio 0.8996 | reported |
| `near_floor_calibration` | `band_r04_n2000_spline__target__corrected` | diagnostic | A2 = 1 rare where A1 = 1, 5 to 10 rows' worth of information, n = 2,000, additive spline learners; the coefficient that rests on the cell: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9453 to 0.9670, mean-SE ratio 0.9573 | reported |
| `near_floor_calibration` | `band_r04_n2000_spline__target__uncorrected` | diagnostic | A2 = 1 rare where A1 = 1, 5 to 10 rows' worth of information, n = 2,000, additive spline learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9319 to 0.9563, mean-SE ratio 0.8967 | reported |
| `near_floor_calibration` | `band_r04_n500_glm__target__corrected` | positive | A2 = 1 rare where A1 = 1, 5 to 10 rows' worth of information, n = 500, `GLM` learners; the coefficient that rests on the cell: the reported interval | coverage inside 0.92 to 0.98; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9471 to 0.9581, mean-SE ratio 0.9689 | pass |
| `near_floor_calibration` | `band_r04_n500_glm__target__uncorrected` | diagnostic | A2 = 1 rare where A1 = 1, 5 to 10 rows' worth of information, n = 500, `GLM` learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9339 to 0.9462, mean-SE ratio 0.9142 | reported |
| `near_floor_calibration` | `band_r04_n500_spline__target__corrected` | diagnostic | A2 = 1 rare where A1 = 1, 5 to 10 rows' worth of information, n = 500, additive spline learners; the coefficient that rests on the cell: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9342 to 0.9582, mean-SE ratio 0.9074 | reported |
| `near_floor_calibration` | `band_r04_n500_spline__target__uncorrected` | diagnostic | A2 = 1 rare where A1 = 1, 5 to 10 rows' worth of information, n = 500, additive spline learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9232 to 0.9492, mean-SE ratio 0.8591 | reported |
| `near_floor_calibration` | `band_three_level_n2000_glm__target__corrected` | positive | a three-level A2 with a rare reference level, 5 to 10 rows' worth of information, n = 2,000, `GLM` learners; the coefficient that rests on the cell: the reported interval | coverage inside 0.92 to 0.98; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9491 to 0.9599, mean-SE ratio 0.9653 | pass |
| `near_floor_calibration` | `band_three_level_n2000_glm__target__uncorrected` | diagnostic | a three-level A2 with a rare reference level, 5 to 10 rows' worth of information, n = 2,000, `GLM` learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9359 to 0.9480, mean-SE ratio 0.8959 | reported |
| `near_floor_calibration` | `band_three_level_n2000_spline__target__corrected` | diagnostic | a three-level A2 with a rare reference level, 5 to 10 rows' worth of information, n = 2,000, additive spline learners; the coefficient that rests on the cell: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9393 to 0.9622, mean-SE ratio 0.9629 | reported |
| `near_floor_calibration` | `band_three_level_n2000_spline__target__uncorrected` | diagnostic | a three-level A2 with a rare reference level, 5 to 10 rows' worth of information, n = 2,000, additive spline learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9273 to 0.9526, mean-SE ratio 0.8973 | reported |
| `near_floor_calibration` | `band_three_level_n500_glm__target__corrected` | positive | a three-level A2 with a rare reference level, 5 to 10 rows' worth of information, n = 500, `GLM` learners; the coefficient that rests on the cell: the reported interval | coverage inside 0.92 to 0.98; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9455 to 0.9567, mean-SE ratio 0.9548 | pass |
| `near_floor_calibration` | `band_three_level_n500_glm__target__uncorrected` | diagnostic | a three-level A2 with a rare reference level, 5 to 10 rows' worth of information, n = 500, `GLM` learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9335 to 0.9459, mean-SE ratio 0.8944 | reported |
| `near_floor_calibration` | `band_three_level_n500_spline__target__corrected` | diagnostic | a three-level A2 with a rare reference level, 5 to 10 rows' worth of information, n = 500, additive spline learners; the coefficient that rests on the cell: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9324 to 0.9567, mean-SE ratio 0.9041 | reported |
| `near_floor_calibration` | `band_three_level_n500_spline__target__uncorrected` | diagnostic | a three-level A2 with a rare reference level, 5 to 10 rows' worth of information, n = 500, additive spline learners; the coefficient that rests on the cell: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9141 to 0.9416, mean-SE ratio 0.8520 | reported |
| `near_floor_calibration` | `clustered_equal__contrast__corrected` | diagnostic | `rare0` in 200 clusters of 10 with a shared outcome intercept, n = 2,000; the always against never contrast: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9436 to 0.9550, mean-SE ratio 1.0045 | reported |
| `near_floor_calibration` | `clustered_equal__first__corrected` | diagnostic | `rare0` in 200 clusters of 10 with a shared outcome intercept, n = 2,000; the blip of A1: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.8848 to 0.9008, mean-SE ratio 0.9469 | reported |
| `near_floor_calibration` | `clustered_equal__first__uncorrected` | diagnostic | `rare0` in 200 clusters of 10 with a shared outcome intercept, n = 2,000; the blip of A1: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.8618 to 0.8792, mean-SE ratio 0.8705 | reported |
| `near_floor_calibration` | `clustered_equal__level_a__corrected` | diagnostic | `rare0` in 200 clusters of 10 with a shared outcome intercept, n = 2,000; the mean under always treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9402 to 0.9519, mean-SE ratio 0.9932 | reported |
| `near_floor_calibration` | `clustered_equal__level_n__corrected` | diagnostic | `rare0` in 200 clusters of 10 with a shared outcome intercept, n = 2,000; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9388 to 0.9506, mean-SE ratio 0.9936 | reported |
| `near_floor_calibration` | `clustered_equal__modifier__corrected` | diagnostic | `rare0` in 200 clusters of 10 with a shared outcome intercept, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.8862 to 0.9022, mean-SE ratio 0.9463 | reported |
| `near_floor_calibration` | `clustered_equal__modifier__uncorrected` | diagnostic | `rare0` in 200 clusters of 10 with a shared outcome intercept, n = 2,000; the coefficient of A1 in the blip of A2: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.8627 to 0.8800, mean-SE ratio 0.8701 | reported |
| `near_floor_calibration` | `clustered_equal__second__corrected` | diagnostic | `rare0` in 200 clusters of 10 with a shared outcome intercept, n = 2,000; the intercept of the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9428 to 0.9542, mean-SE ratio 0.9975 | reported |
| `near_floor_calibration` | `clustered_unequal__contrast__corrected` | diagnostic | `rare0` in 40 clusters of 30 and 160 of 5 with a shared outcome intercept, n = 2,000; the always against never contrast: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9417 to 0.9533, mean-SE ratio 1.0027 | reported |
| `near_floor_calibration` | `clustered_unequal__first__corrected` | diagnostic | `rare0` in 40 clusters of 30 and 160 of 5 with a shared outcome intercept, n = 2,000; the blip of A1: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.8873 to 0.9031, mean-SE ratio 0.9534 | reported |
| `near_floor_calibration` | `clustered_unequal__first__uncorrected` | diagnostic | `rare0` in 40 clusters of 30 and 160 of 5 with a shared outcome intercept, n = 2,000; the blip of A1: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.8672 to 0.8843, mean-SE ratio 0.8790 | reported |
| `near_floor_calibration` | `clustered_unequal__level_a__corrected` | diagnostic | `rare0` in 40 clusters of 30 and 160 of 5 with a shared outcome intercept, n = 2,000; the mean under always treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9416 to 0.9532, mean-SE ratio 1.0030 | reported |
| `near_floor_calibration` | `clustered_unequal__level_n__corrected` | diagnostic | `rare0` in 40 clusters of 30 and 160 of 5 with a shared outcome intercept, n = 2,000; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9380 to 0.9499, mean-SE ratio 0.9892 | reported |
| `near_floor_calibration` | `clustered_unequal__modifier__corrected` | diagnostic | `rare0` in 40 clusters of 30 and 160 of 5 with a shared outcome intercept, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.8889 to 0.9047, mean-SE ratio 0.9517 | reported |
| `near_floor_calibration` | `clustered_unequal__modifier__uncorrected` | diagnostic | `rare0` in 40 clusters of 30 and 160 of 5 with a shared outcome intercept, n = 2,000; the coefficient of A1 in the blip of A2: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.8642 to 0.8814, mean-SE ratio 0.8776 | reported |
| `near_floor_calibration` | `clustered_unequal__second__corrected` | diagnostic | `rare0` in 40 clusters of 30 and 160 of 5 with a shared outcome intercept, n = 2,000; the intercept of the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9377 to 0.9497, mean-SE ratio 0.9889 | reported |
| `near_floor_calibration` | `dense__contrast__corrected` | positive | the law of `rare0` with A2 balanced everywhere, n = 2,000; the always against never contrast: the reported interval | coverage inside 0.935 to 0.965; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name; the interval on average less than 0.5% wider than without the correction; no fit warns of a thin cell | coverage 0.9445 to 0.9526, mean-SE ratio 0.9960 | pass |
| `near_floor_calibration` | `dense__contrast__uncorrected` | diagnostic | the law of `rare0` with A2 balanced everywhere, n = 2,000; the always against never contrast: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9445 to 0.9526, mean-SE ratio 0.9953 | reported |
| `near_floor_calibration` | `dense__first__corrected` | positive | the law of `rare0` with A2 balanced everywhere, n = 2,000; the blip of A1: the reported interval | coverage inside 0.935 to 0.965; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name; the interval on average less than 0.5% wider than without the correction; no fit warns of a thin cell | coverage 0.9494 to 0.9571, mean-SE ratio 1.0074 | pass |
| `near_floor_calibration` | `dense__first__uncorrected` | diagnostic | the law of `rare0` with A2 balanced everywhere, n = 2,000; the blip of A1: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9493 to 0.9570, mean-SE ratio 1.0067 | reported |
| `near_floor_calibration` | `dense__level_a__corrected` | diagnostic | the law of `rare0` with A2 balanced everywhere, n = 2,000; the mean under always treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9431 to 0.9545, mean-SE ratio 0.9880 | reported |
| `near_floor_calibration` | `dense__level_n__corrected` | diagnostic | the law of `rare0` with A2 balanced everywhere, n = 2,000; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9471 to 0.9581, mean-SE ratio 1.0031 | reported |
| `near_floor_calibration` | `dense__modifier__corrected` | positive | the law of `rare0` with A2 balanced everywhere, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | coverage inside 0.935 to 0.965; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name; the interval on average less than 0.5% wider than without the correction; no fit warns of a thin cell | coverage 0.9472 to 0.9551, mean-SE ratio 1.0071 | pass |
| `near_floor_calibration` | `dense__modifier__uncorrected` | diagnostic | the law of `rare0` with A2 balanced everywhere, n = 2,000; the coefficient of A1 in the blip of A2: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9471 to 0.9550, mean-SE ratio 1.0066 | reported |
| `near_floor_calibration` | `dense__second__corrected` | positive | the law of `rare0` with A2 balanced everywhere, n = 2,000; the intercept of the blip of A2: the reported interval | coverage inside 0.935 to 0.965; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name; the interval on average less than 0.5% wider than without the correction; no fit warns of a thin cell | coverage 0.9451 to 0.9532, mean-SE ratio 1.0004 | pass |
| `near_floor_calibration` | `dense__second__uncorrected` | diagnostic | the law of `rare0` with A2 balanced everywhere, n = 2,000; the intercept of the blip of A2: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9451 to 0.9531, mean-SE ratio 0.9999 | reported |
| `near_floor_calibration` | `r04b__contrast__corrected` | diagnostic | normal W and logistic treatments, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the always against never contrast: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9488 to 0.9596, mean-SE ratio 1.0162 | reported |
| `near_floor_calibration` | `r04b__first__corrected` | positive | normal W and logistic treatments, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the blip of A1: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9458 to 0.9505, mean-SE ratio 0.9497 | pass |
| `near_floor_calibration` | `r04b__first__uncorrected` | control | normal W and logistic treatments, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the blip of A1: the same fits on the first-order curve, without the leverage correction | control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value below that of the reported interval | coverage 0.9292 to 0.9345, mean-SE ratio 0.8727 | pass |
| `near_floor_calibration` | `r04b__level_a__corrected` | diagnostic | normal W and logistic treatments, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the mean under always treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9451 to 0.9563, mean-SE ratio 1.0010 | reported |
| `near_floor_calibration` | `r04b__level_n__corrected` | diagnostic | normal W and logistic treatments, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9453 to 0.9565, mean-SE ratio 1.0017 | reported |
| `near_floor_calibration` | `r04b__modifier__corrected` | positive | normal W and logistic treatments, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9450 to 0.9498, mean-SE ratio 0.9511 | pass |
| `near_floor_calibration` | `r04b__modifier__uncorrected` | control | normal W and logistic treatments, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the coefficient of A1 in the blip of A2: the same fits on the first-order curve, without the leverage correction | control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value below that of the reported interval | coverage 0.9293 to 0.9346, mean-SE ratio 0.8745 | pass |
| `near_floor_calibration` | `r04b__second__corrected` | diagnostic | normal W and logistic treatments, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the intercept of the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9492 to 0.9600, mean-SE ratio 1.0162 | reported |
| `near_floor_calibration` | `rare0__contrast__corrected` | diagnostic | two binary nodes, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the always against never contrast: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9441 to 0.9554, mean-SE ratio 0.9856 | reported |
| `near_floor_calibration` | `rare0__first__corrected` | positive | two binary nodes, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the blip of A1: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9472 to 0.9518, mean-SE ratio 0.9595 | pass |
| `near_floor_calibration` | `rare0__first__uncorrected` | control | two binary nodes, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the blip of A1: the same fits on the first-order curve, without the leverage correction | control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value below that of the reported interval | coverage 0.9319 to 0.9371, mean-SE ratio 0.8816 | pass |
| `near_floor_calibration` | `rare0__level_a__corrected` | diagnostic | two binary nodes, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the mean under always treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9430 to 0.9544, mean-SE ratio 1.0057 | reported |
| `near_floor_calibration` | `rare0__level_n__corrected` | diagnostic | two binary nodes, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9413 to 0.9529, mean-SE ratio 0.9849 | reported |
| `near_floor_calibration` | `rare0__modifier__corrected` | positive | two binary nodes, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9472 to 0.9518, mean-SE ratio 0.9599 | pass |
| `near_floor_calibration` | `rare0__modifier__uncorrected` | control | two binary nodes, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the coefficient of A1 in the blip of A2: the same fits on the first-order curve, without the leverage correction | control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value below that of the reported interval | coverage 0.9313 to 0.9365, mean-SE ratio 0.8818 | pass |
| `near_floor_calibration` | `rare0__second__corrected` | diagnostic | two binary nodes, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the intercept of the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9401 to 0.9518, mean-SE ratio 0.9903 | reported |
| `near_floor_calibration` | `rare1__contrast__corrected` | positive | two binary nodes, A2 = 1 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the always against never contrast: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9460 to 0.9507, mean-SE ratio 0.9507 | pass |
| `near_floor_calibration` | `rare1__contrast__uncorrected` | control | two binary nodes, A2 = 1 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the always against never contrast: the same fits on the first-order curve, without the leverage correction | control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value below that of the reported interval | coverage 0.9307 to 0.9360, mean-SE ratio 0.8739 | pass |
| `near_floor_calibration` | `rare1__first__corrected` | diagnostic | two binary nodes, A2 = 1 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the blip of A1: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9415 to 0.9531, mean-SE ratio 0.9862 | reported |
| `near_floor_calibration` | `rare1__level_a__corrected` | diagnostic | two binary nodes, A2 = 1 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the mean under always treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9445 to 0.9558, mean-SE ratio 0.9504 | reported |
| `near_floor_calibration` | `rare1__level_n__corrected` | diagnostic | two binary nodes, A2 = 1 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9455 to 0.9567, mean-SE ratio 0.9924 | reported |
| `near_floor_calibration` | `rare1__modifier__corrected` | positive | two binary nodes, A2 = 1 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9458 to 0.9505, mean-SE ratio 0.9500 | pass |
| `near_floor_calibration` | `rare1__modifier__uncorrected` | control | two binary nodes, A2 = 1 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the coefficient of A1 in the blip of A2: the same fits on the first-order curve, without the leverage correction | control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value below that of the reported interval | coverage 0.9305 to 0.9357, mean-SE ratio 0.8731 | pass |
| `near_floor_calibration` | `rare1__second__corrected` | diagnostic | two binary nodes, A2 = 1 rare where A1 = 1, drawn given six or more such rows, n = 2,000; the intercept of the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9452 to 0.9564, mean-SE ratio 0.9958 | reported |
| `near_floor_calibration` | `weighted__contrast__corrected` | diagnostic | `rare0` with lognormal weights, n = 2,000; the always against never contrast: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9454 to 0.9566, mean-SE ratio 0.9984 | reported |
| `near_floor_calibration` | `weighted__first__corrected` | diagnostic | `rare0` with lognormal weights, n = 2,000; the blip of A1: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9350 to 0.9472, mean-SE ratio 0.9394 | reported |
| `near_floor_calibration` | `weighted__first__uncorrected` | diagnostic | `rare0` with lognormal weights, n = 2,000; the blip of A1: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9169 to 0.9307, mean-SE ratio 0.8499 | reported |
| `near_floor_calibration` | `weighted__level_a__corrected` | diagnostic | `rare0` with lognormal weights, n = 2,000; the mean under always treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9441 to 0.9554, mean-SE ratio 0.9950 | reported |
| `near_floor_calibration` | `weighted__level_n__corrected` | diagnostic | `rare0` with lognormal weights, n = 2,000; the mean under never treat: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9445 to 0.9558, mean-SE ratio 0.9989 | reported |
| `near_floor_calibration` | `weighted__modifier__corrected` | diagnostic | `rare0` with lognormal weights, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9333 to 0.9457, mean-SE ratio 0.9380 | reported |
| `near_floor_calibration` | `weighted__modifier__uncorrected` | diagnostic | `rare0` with lognormal weights, n = 2,000; the coefficient of A1 in the blip of A2: the same fits on the first-order curve, without the leverage correction | none. The row is a diagnostic and states no verdict | coverage 0.9168 to 0.9306, mean-SE ratio 0.8484 | reported |
| `near_floor_calibration` | `weighted__second__corrected` | diagnostic | `rare0` with lognormal weights, n = 2,000; the intercept of the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9428 to 0.9542, mean-SE ratio 0.9916 | reported |
<!-- /generated -->

## Result

Every gate passes. The six rare targets cover 0.9474 to 0.9495. The same fits without the
correction cover 0.9319 to 0.9346, and each fails its coverage band as declared. The `GLM` bands cover
0.9471 to 0.9574. On `dense` the correction widens the intervals by less than 0.1%.

Three readings carry no gate:

- **Clusters.** The coefficients that rest on the thin cell cover 0.8930 to 0.8970. In this run a
  fit with 200 clusters read the normal reference, although about six clusters decided those
  coefficients. The standard errors are the right size: their root-mean-square ratio to the spread
  is 0.992 to 0.998. Without clusters the same coefficients read a $t$ on about five degrees of
  freedom.
- **Weights.** They cover 0.9397 and 0.9413. On the gated root-mean-square scale their standard
  errors match the spread (0.994 and 0.996), so the shortfall is not in the average variance. The
  variance estimate itself varies more than without weights.
- **Splines.** Coverage is 0.9417 or more in every spline band, but the mean-SE ratio falls to
  0.8646. Five of the twelve spline bands would fail the SE-ratio gate. The error of the treatment
  probabilities is larger there than with the `GLM` on the same samples (`treatment_rmse` in
  `attempts.csv`).

`rare1` kept 40% of its attempts. The rest were refused because a training fold separated the rare
level, so its coverage describes the samples on which the default `GLM` returns. The cell floor refused
38% of the `weighted` attempts.

## Fitting failures

No fit failed for a reason outside the declared refusals.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2000 | primary replications |
| `n` | 2000 | observations per primary replication |
| `max_standardized_bias` | 0.0588 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9375 | lowest measured primary coverage |
| `independent_tests_total` | 16 | implementation-estimand tests against known truth |
| `independent_tests_passed` | 16 | of those, passing |
| `property_cells_total` | 28 | property cells with a verdict |
| `property_cells_passed` | 28 | of those, passing |
| `property_cells_reported` | 78 | property cells reported without a verdict |
| `subject_failures` | 0 | primary replications lost to a fitting failure |
| `properties[near_floor_calibration/rare0__first__corrected]:coverage` | 0.9495 | `rare0`, blip of A1, coverage |
| `properties[near_floor_calibration/rare0__modifier__corrected]:coverage` | 0.9495 | `rare0`, modifier, coverage |
| `properties[near_floor_calibration/rare1__modifier__corrected]:coverage` | 0.9482 | `rare1`, modifier, coverage |
| `properties[near_floor_calibration/rare1__contrast__corrected]:coverage` | 0.9484 | `rare1`, always against never, coverage |
| `properties[near_floor_calibration/r04b__first__corrected]:coverage` | 0.9482 | `r04b`, blip of A1, coverage |
| `properties[near_floor_calibration/r04b__modifier__corrected]:coverage` | 0.9474 | `r04b`, modifier, coverage |
| `properties[near_floor_calibration/r04b__first__uncorrected]:coverage` | 0.9319 | `r04b`, blip of A1 without the correction, the lowest control |
| `properties[near_floor_calibration/rare0__first__uncorrected]:coverage` | 0.9346 | `rare0`, blip of A1 without the correction, the highest control |
| `properties[near_floor_calibration/band_additive_n500_glm__target__corrected]:coverage` | 0.9471 | lowest coverage of the `GLM` bands |
| `properties[near_floor_calibration/band_complement_n2000_glm__target__corrected]:coverage` | 0.9574 | highest coverage of the `GLM` bands |
| `properties[near_floor_calibration/weighted__first__corrected]:coverage` | 0.9413 | `weighted`, blip of A1, reported |
| `properties[near_floor_calibration/weighted__modifier__corrected]:coverage` | 0.9397 | `weighted`, modifier, reported |
| `properties[near_floor_calibration/clustered_equal__first__corrected]:coverage` | 0.8930 | `clustered_equal`, blip of A1, reported |
| `properties[near_floor_calibration/clustered_equal__modifier__corrected]:coverage` | 0.8944 | `clustered_equal`, modifier, reported |
| `properties[near_floor_calibration/clustered_unequal__first__corrected]:coverage` | 0.8954 | `clustered_unequal`, blip of A1, reported |
| `properties[near_floor_calibration/clustered_unequal__modifier__corrected]:coverage` | 0.8970 | `clustered_unequal`, modifier, reported |
| `properties[near_floor_calibration/band_complement_n500_spline__target__corrected]:coverage` | 0.9417 | `complement` at n = 500 with splines, reported |
| `properties[near_floor_calibration/band_complement_n500_spline__target__corrected]:se_ratio` | 0.8646 | the same cell, mean-SE ratio, the lowest of the spline bands |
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
| continuous outcomes | every law has a Gaussian outcome with constant variance. A binary outcome near the floor is not measured |
| clusters | the clustered cells ran on the earlier reference, where a coefficient that rests on a few clusters covers about 0.89. The [study of few deciding clusters](snmm-clustered-thin.md) measures the shipped interval |
| weights | with lognormal weights such a coefficient covers about 0.94, on the samples the floor lets through |
| conditional on a fit that returns | samples with fewer than five rows' worth of information are refused, and many near the floor are refused by a learner |
| learners | the treatment `GLM` of a gated cell is correct for its law. The outcome `GLM` is linear, which is only approximate on `r04b` and the six band laws. The spline cells are reported |
| wide band gates | on the bands, the coverage gate also passes without the correction. On `balanced` both gates do. The evidence for the correction is the three rare laws and the SE ratio of the other ten bands |
| truths under conditioning | the rare laws keep only samples with six or more rows at the rare level. On `r04b` this moves the first blip by less than 1% of its standard deviation and the ungated contrast by about 4%. The level rows also read a slightly shifted truth, and state no verdict |
| one split of five folds | other fold counts and repeated splits near the floor are not measured here |
| two nodes | every law has two treatment nodes, and three levels at most |

## Reproduction

`tests/canonical/snmm_near_floor/regenerate.py` is the run. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/snmm_near_floor/manifest.json) records the commit, the seeds and the artifact hashes, and
[`properties.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/snmm_near_floor/properties.csv) holds every cell's measured row.

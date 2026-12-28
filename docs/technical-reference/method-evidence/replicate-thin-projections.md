# Projection coefficients with few deciding sampling units

This study checks the 95% intervals of projection coefficients on a survey design with replicate
weights, where a few primary sampling units (PSUs) decide them. A survey can hold 80 PSUs while the
coefficient of a rare feature rests on 7 of them. The influence curve of each estimate carries a
[correction matched to the replicate design](../inference.md#leverage-of-a-projection-coefficient),
and an estimate that fewer than 40 PSUs decide reads a Student $t$ at the degrees of freedom of its
own variance. The control reads the same fits without the correction, at the degrees of freedom of
the design.

No canonical implementation is compared. No package known to the project gives a leverage-corrected
replicate-weight interval for a targeted projection.

## What was tested

A sample has 80 PSUs of 25 rows. They form 40 strata of two under JKn and BRR and 20 strata of four
under the bootstrap, and no strata in the two reported cells. A replicate design has 64 to 200
columns. A *thin* feature V is 1 in six to nine of the PSUs, on 54 to 90 rows. Treatment is assigned
at random and declared to the fit. The effect of treatment varies by PSU, and with a covariate that
the projection leaves out.

Each cell fits its declared number of *kept fits*: samples are redrawn until a fit returns every
interval. Coverage is conditional on such a fit.

| cell | design | estimator | thin PSUs | kept fits | gated |
| --- | --- | --- | --- | --- | --- |
| `proj_jkn` | JKn, lognormal weights | difference projection | 7 | 60,000 | V |
| `proj_fill` | JKn, lognormal weights | difference projection on V and X | 6, which fill three strata | 60,000 | V, the joint test of V and X |
| `proj_brr` | balanced repeated replication (BRR) | difference projection | 7 | 60,000 | V |
| `msm_boot` | bootstrap, 200 replicates | working model of the arm means on A, V and A V | 7 | 60,000 | V, A V |
| `ltmle_jkn` | JKn | `LTMLE(msm=)` on duration and V | 9 | 160,000 | V, duration times V |
| `score_brr` | BRR | score assessment of V | 7 | 240,000 | the calibration coefficient of V, the risk difference |
| `dense_jkn` | JKn, lognormal weights | difference projection | none: V is 1 on 12 of the 25 rows of every PSU | 60,000 | every coefficient |
| `jack_msm` | cluster jackknife, no replicate weights | as `msm_boot` | 7 | 2,000 | none, reported |
| `refit_msm` | JK1, each replicate refitted | as `msm_boot` | 7 | 2,000 | none, reported |

A pilot of 20,000 fits for each cell, on draws of its own, set the two larger sizes. Every fit is one
split of five folds that keeps a PSU whole, except `refit_msm`, which fits in sample. The outcome
regressions hold the terms of the law.

| gate | rule |
| --- | --- |
| coverage | the exact 99% interval lies inside [0.94, 0.97] for a thin coefficient, and [0.935, 0.965] for a dense one and for the risk difference, which rests on every PSU |
| SE ratio | the 99% bootstrap interval of the root-mean-square SE over the SD of the estimate lies inside [0.93, 1.07] |
| joint test | the exact 99% interval of the rejection rate of the true coefficients at 0.05 lies inside [0.03, 0.06] |
| control | the coverage interval of each thin coefficient without the correction fails its band and lies wholly below 0.95 |
| SE control | in `proj_fill`, the SE of V under the correction of a clustered fit, which ignores the strata, fails its band and lies wholly above 1 |
| joint control | in `proj_fill`, the joint test without the correction fails its band and rejects more than 5% |
| width | each dense coefficient, the intercept of each thin cell and the risk difference is on average less than 0.5% wider than without the correction |
| withheld | at most 1% of the attempts are withheld or refused for a reason the study does not name |

The verdicts are in
[`gates.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/replicate_thin_projections/gates.csv).
[`attempts.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/replicate_thin_projections/attempts.csv)
holds what the kept fits leave out, by reason.
[`references.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/replicate_thin_projections/references.csv)
holds the median degrees of freedom of each interval, the median rows behind it, and its width
relative to the interval without the correction.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `LTMLE(msm=)` on duration and V, JKn with 40 pairs, 90 thin rows in nine units, 80 sampling units of 25 rows | `V` | the coefficient of V | `cleverly` projections of `TMLE` and `LTMLE` and a score assessment, on replicate weights, one five-fold split | -0.0192 to 0.0086 | 0.9505 | 0.9570 | pass |
| `LTMLE(msm=)` on duration and V, JKn with 40 pairs, 90 thin rows in nine units, 80 sampling units of 25 rows | `d_V` | the coefficient of duration times V | `cleverly` projections of `TMLE` and `LTMLE` and a score assessment, on replicate weights, one five-fold split | -0.0129 to 0.0311 | 0.9465 | 0.9405 | pass |
| working model of the arm means on A, V and A V, bootstrap with 200 replicates, 55 thin rows in seven units, 80 sampling units of 25 rows | `V` | the coefficient of V | `cleverly` projections of `TMLE` and `LTMLE` and a score assessment, on replicate weights, one five-fold split | -0.0089 to 0.0131 | 0.9515 | 0.9650 | pass |
| working model of the arm means on A, V and A V, bootstrap with 200 replicates, 55 thin rows in seven units, 80 sampling units of 25 rows | `a_V` | the coefficient of A V | `cleverly` projections of `TMLE` and `LTMLE` and a score assessment, on replicate weights, one five-fold split | -0.0217 to 0.0297 | 0.9505 | 0.9772 | pass |
| difference projection, balanced repeated replication, 55 thin rows in seven units, 80 sampling units of 25 rows | `V` | the coefficient of V | `cleverly` projections of `TMLE` and `LTMLE` and a score assessment, on replicate weights, one five-fold split | -0.0305 to 0.0231 | 0.9455 | 0.9332 | pass |
| difference projection on V and X, JKn with 40 pairs and lognormal weights, 54 thin rows in six units that fill three pairs, 80 sampling units of 25 rows | `V` | the coefficient of V | `cleverly` projections of `TMLE` and `LTMLE` and a score assessment, on replicate weights, one five-fold split | -0.0316 to 0.0256 | 0.9490 | 0.9161 | pass |
| difference projection, JKn with 40 pairs and lognormal weights, 55 thin rows in seven units, 80 sampling units of 25 rows | `V` | the coefficient of V | `cleverly` projections of `TMLE` and `LTMLE` and a score assessment, on replicate weights, one five-fold split | -0.0428 to 0.0124 | 0.9550 | 0.9693 | pass |
| score assessment of V, balanced repeated replication, 55 thin rows in seven units, 80 sampling units of 25 rows | `V` | the coefficient of V | `cleverly` projections of `TMLE` and `LTMLE` and a score assessment, on replicate weights, one five-fold split | -0.0351 to 0.0168 | 0.9530 | 0.9639 | pass |
| score assessment of V, balanced repeated replication, 55 thin rows in seven units, 80 sampling units of 25 rows | `risk` | the risk difference of the score against the best constant | `cleverly` projections of `TMLE` and `LTMLE` and a score assessment, on replicate weights, one five-fold split | 0.0060 to 0.0141 | 0.9500 | 1.0081 | pass |
<!-- /generated -->

## Theory properties

The SE ratio printed here divides the mean SE by the SD. On a few degrees of freedom it reads below
the gated root-mean-square ratio, because the mean of a square root is below the root of the mean.
The row of a joint test prints its rejection rate.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `replicate_projection_calibration` | `dense_jkn__V__corrected` | positive | difference projection, JKn with 40 pairs and lognormal weights, V on 12 rows of every unit, 80 sampling units of 25 rows; the coefficient of V: the reported interval | coverage inside 0.935 to 0.965; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name; the interval on average less than 0.5% wider than without the correction | coverage 0.9461 to 0.9507, mean-SE ratio 0.9931 | pass |
| `replicate_projection_calibration` | `dense_jkn__V__first_order` | diagnostic | difference projection, JKn with 40 pairs and lognormal weights, V on 12 rows of every unit, 80 sampling units of 25 rows; the coefficient of V: the same fits without the leverage correction, at the design's degrees of freedom | none. The row is a diagnostic and states no verdict | coverage 0.9459 to 0.9506, mean-SE ratio 0.9926 | reported |
| `replicate_projection_calibration` | `dense_jkn__one__corrected` | positive | difference projection, JKn with 40 pairs and lognormal weights, V on 12 rows of every unit, 80 sampling units of 25 rows; the intercept: the reported interval | coverage inside 0.935 to 0.965; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name; the interval on average less than 0.5% wider than without the correction | coverage 0.9477 to 0.9523, mean-SE ratio 0.9920 | pass |
| `replicate_projection_calibration` | `dense_jkn__one__first_order` | diagnostic | difference projection, JKn with 40 pairs and lognormal weights, V on 12 rows of every unit, 80 sampling units of 25 rows; the intercept: the same fits without the leverage correction, at the design's degrees of freedom | none. The row is a diagnostic and states no verdict | coverage 0.9475 to 0.9521, mean-SE ratio 0.9916 | reported |
| `replicate_projection_calibration` | `jack_msm__V__corrected` | diagnostic | working model of the arm means on A, V and A V, cluster jackknife, 55 thin rows in seven clusters, 80 sampling units of 25 rows; the coefficient of V: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9519 to 0.9739, mean-SE ratio 1.0622 | reported |
| `replicate_projection_calibration` | `jack_msm__V__first_order` | diagnostic | working model of the arm means on A, V and A V, cluster jackknife, 55 thin rows in seven clusters, 80 sampling units of 25 rows; the coefficient of V: the same interval at the reference of the whole fit | none. The row is a diagnostic and states no verdict | coverage 0.9058 to 0.9371, mean-SE ratio 1.0622 | reported |
| `replicate_projection_calibration` | `jack_msm__a_V__corrected` | diagnostic | working model of the arm means on A, V and A V, cluster jackknife, 55 thin rows in seven clusters, 80 sampling units of 25 rows; the coefficient of A V: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9536 to 0.9751, mean-SE ratio 1.0311 | reported |
| `replicate_projection_calibration` | `jack_msm__a_V__first_order` | diagnostic | working model of the arm means on A, V and A V, cluster jackknife, 55 thin rows in seven clusters, 80 sampling units of 25 rows; the coefficient of A V: the same interval at the reference of the whole fit | none. The row is a diagnostic and states no verdict | coverage 0.9053 to 0.9367, mean-SE ratio 1.0311 | reported |
| `replicate_projection_calibration` | `ltmle_jkn__V__corrected` | positive | `LTMLE(msm=)` on duration and V, JKn with 40 pairs, 90 thin rows in nine units, 80 sampling units of 25 rows; the coefficient of V: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9457 to 0.9486, mean-SE ratio 0.9652 | pass |
| `replicate_projection_calibration` | `ltmle_jkn__V__first_order` | control | `LTMLE(msm=)` on duration and V, JKn with 40 pairs, 90 thin rows in nine units, 80 sampling units of 25 rows; the coefficient of V: the same fits without the leverage correction, at the design's degrees of freedom | control: coverage not inside 0.94 to 0.97, its upper limit below 0.95 | coverage 0.8920 to 0.8960, mean-SE ratio 0.9015 | pass |
| `replicate_projection_calibration` | `ltmle_jkn__d_V__corrected` | positive | `LTMLE(msm=)` on duration and V, JKn with 40 pairs, 90 thin rows in nine units, 80 sampling units of 25 rows; the coefficient of duration times V: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9484 to 0.9512, mean-SE ratio 0.9728 | pass |
| `replicate_projection_calibration` | `ltmle_jkn__d_V__first_order` | control | `LTMLE(msm=)` on duration and V, JKn with 40 pairs, 90 thin rows in nine units, 80 sampling units of 25 rows; the coefficient of duration times V: the same fits without the leverage correction, at the design's degrees of freedom | control: coverage not inside 0.94 to 0.97, its upper limit below 0.95 | coverage 0.8993 to 0.9032, mean-SE ratio 0.9058 | pass |
| `replicate_projection_calibration` | `ltmle_jkn__one__corrected` | positive | `LTMLE(msm=)` on duration and V, JKn with 40 pairs, 90 thin rows in nine units, 80 sampling units of 25 rows; the intercept: the reported interval | the interval on average less than 0.5% wider than without the correction | coverage 0.9481 to 0.9510, mean-SE ratio 0.9941 | pass |
| `replicate_projection_calibration` | `ltmle_jkn__one__first_order` | diagnostic | `LTMLE(msm=)` on duration and V, JKn with 40 pairs, 90 thin rows in nine units, 80 sampling units of 25 rows; the intercept: the same fits without the leverage correction, at the design's degrees of freedom | none. The row is a diagnostic and states no verdict | coverage 0.9475 to 0.9503, mean-SE ratio 0.9933 | reported |
| `replicate_projection_calibration` | `msm_boot__V__corrected` | positive | working model of the arm means on A, V and A V, bootstrap with 200 replicates, 55 thin rows in seven units, 80 sampling units of 25 rows; the coefficient of V: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9481 to 0.9526, mean-SE ratio 0.9548 | pass |
| `replicate_projection_calibration` | `msm_boot__V__first_order` | control | working model of the arm means on A, V and A V, bootstrap with 200 replicates, 55 thin rows in seven units, 80 sampling units of 25 rows; the coefficient of V: the same fits without the leverage correction, at the design's degrees of freedom | control: coverage not inside 0.94 to 0.97, its upper limit below 0.95 | coverage 0.8788 to 0.8856, mean-SE ratio 0.8819 | pass |
| `replicate_projection_calibration` | `msm_boot__a_V__corrected` | positive | working model of the arm means on A, V and A V, bootstrap with 200 replicates, 55 thin rows in seven units, 80 sampling units of 25 rows; the coefficient of A V: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9515 to 0.9559, mean-SE ratio 0.9652 | pass |
| `replicate_projection_calibration` | `msm_boot__a_V__first_order` | control | working model of the arm means on A, V and A V, bootstrap with 200 replicates, 55 thin rows in seven units, 80 sampling units of 25 rows; the coefficient of A V: the same fits without the leverage correction, at the design's degrees of freedom | control: coverage not inside 0.94 to 0.97, its upper limit below 0.95 | coverage 0.8835 to 0.8901, mean-SE ratio 0.8867 | pass |
| `replicate_projection_calibration` | `msm_boot__one__corrected` | positive | working model of the arm means on A, V and A V, bootstrap with 200 replicates, 55 thin rows in seven units, 80 sampling units of 25 rows; the intercept: the reported interval | the interval on average less than 0.5% wider than without the correction | coverage 0.9472 to 0.9518, mean-SE ratio 0.9932 | pass |
| `replicate_projection_calibration` | `msm_boot__one__first_order` | diagnostic | working model of the arm means on A, V and A V, bootstrap with 200 replicates, 55 thin rows in seven units, 80 sampling units of 25 rows; the intercept: the same fits without the leverage correction, at the design's degrees of freedom | none. The row is a diagnostic and states no verdict | coverage 0.9472 to 0.9518, mean-SE ratio 0.9930 | reported |
| `replicate_projection_calibration` | `proj_brr__V__corrected` | positive | difference projection, balanced repeated replication, 55 thin rows in seven units, 80 sampling units of 25 rows; the coefficient of V: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9480 to 0.9526, mean-SE ratio 0.9496 | pass |
| `replicate_projection_calibration` | `proj_brr__V__first_order` | control | difference projection, balanced repeated replication, 55 thin rows in seven units, 80 sampling units of 25 rows; the coefficient of V: the same fits without the leverage correction, at the design's degrees of freedom | control: coverage not inside 0.94 to 0.97, its upper limit below 0.95 | coverage 0.8836 to 0.8903, mean-SE ratio 0.8807 | pass |
| `replicate_projection_calibration` | `proj_brr__one__corrected` | positive | difference projection, balanced repeated replication, 55 thin rows in seven units, 80 sampling units of 25 rows; the intercept: the reported interval | the interval on average less than 0.5% wider than without the correction | coverage 0.9464 to 0.9510, mean-SE ratio 0.9864 | pass |
| `replicate_projection_calibration` | `proj_brr__one__first_order` | diagnostic | difference projection, balanced repeated replication, 55 thin rows in seven units, 80 sampling units of 25 rows; the intercept: the same fits without the leverage correction, at the design's degrees of freedom | none. The row is a diagnostic and states no verdict | coverage 0.9463 to 0.9510, mean-SE ratio 0.9862 | reported |
| `replicate_projection_calibration` | `proj_fill__V__corrected` | positive | difference projection on V and X, JKn with 40 pairs and lognormal weights, 54 thin rows in six units that fill three pairs, 80 sampling units of 25 rows; the coefficient of V: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9555 to 0.9598, mean-SE ratio 0.9225 | pass |
| `replicate_projection_calibration` | `proj_fill__V__first_order` | control | difference projection on V and X, JKn with 40 pairs and lognormal weights, 54 thin rows in six units that fill three pairs, 80 sampling units of 25 rows; the coefficient of V: the same fits without the leverage correction, at the design's degrees of freedom | control: coverage not inside 0.94 to 0.97, its upper limit below 0.95 | coverage 0.8628 to 0.8700, mean-SE ratio 0.9147 | pass |
| `replicate_projection_calibration` | `proj_fill__V__unmatched` | control | difference projection on V and X, JKn with 40 pairs and lognormal weights, 54 thin rows in six units that fill three pairs, 80 sampling units of 25 rows; the coefficient of V: the same fits with the correction of a clustered fit, which ignores the strata | control: the 99% interval of the root-mean-square SE ratio not inside 0.93 to 1.07, its lower limit above 1 | coverage 0.9371 to 0.9421, mean-SE ratio 1.0008 | pass |
| `replicate_projection_calibration` | `proj_fill__joint__corrected` | positive | difference projection on V and X, JKn with 40 pairs and lognormal weights, 54 thin rows in six units that fill three pairs, 80 sampling units of 25 rows; the joint test of V and X: the reported interval | the rejection rate of the true coefficients inside 0.03 to 0.06; at most 1% of the attempts withheld or refused for a reason the study does not name | rejection rate 0.0472 to 0.0518 at 0.0500 | pass |
| `replicate_projection_calibration` | `proj_fill__joint__first_order` | control | difference projection on V and X, JKn with 40 pairs and lognormal weights, 54 thin rows in six units that fill three pairs, 80 sampling units of 25 rows; the joint test of V and X: the same fits without the leverage correction, at the design's degrees of freedom | control: the rejection rate fails the band 0.03 to 0.06, its lower limit above 0.05 | rejection rate 0.1155 to 0.1223 at 0.0500 | pass |
| `replicate_projection_calibration` | `proj_fill__joint__unmatched` | diagnostic | difference projection on V and X, JKn with 40 pairs and lognormal weights, 54 thin rows in six units that fill three pairs, 80 sampling units of 25 rows; the joint test of V and X: the same fits with the correction of a clustered fit, which ignores the strata | none. The row is a diagnostic and states no verdict | rejection rate 0.0639 to 0.0691 at 0.0500 | reported |
| `replicate_projection_calibration` | `proj_fill__one__corrected` | positive | difference projection on V and X, JKn with 40 pairs and lognormal weights, 54 thin rows in six units that fill three pairs, 80 sampling units of 25 rows; the intercept: the reported interval | the interval on average less than 0.5% wider than without the correction | coverage 0.9468 to 0.9514, mean-SE ratio 0.9929 | pass |
| `replicate_projection_calibration` | `proj_fill__one__first_order` | diagnostic | difference projection on V and X, JKn with 40 pairs and lognormal weights, 54 thin rows in six units that fill three pairs, 80 sampling units of 25 rows; the intercept: the same fits without the leverage correction, at the design's degrees of freedom | none. The row is a diagnostic and states no verdict | coverage 0.9465 to 0.9512, mean-SE ratio 0.9921 | reported |
| `replicate_projection_calibration` | `proj_fill__one__unmatched` | diagnostic | difference projection on V and X, JKn with 40 pairs and lognormal weights, 54 thin rows in six units that fill three pairs, 80 sampling units of 25 rows; the intercept: the same fits with the correction of a clustered fit, which ignores the strata | none. The row is a diagnostic and states no verdict | coverage 0.9468 to 0.9514, mean-SE ratio 0.9927 | reported |
| `replicate_projection_calibration` | `proj_jkn__V__corrected` | positive | difference projection, JKn with 40 pairs and lognormal weights, 55 thin rows in seven units, 80 sampling units of 25 rows; the coefficient of V: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9526 to 0.9570, mean-SE ratio 0.9551 | pass |
| `replicate_projection_calibration` | `proj_jkn__V__first_order` | control | difference projection, JKn with 40 pairs and lognormal weights, 55 thin rows in seven units, 80 sampling units of 25 rows; the coefficient of V: the same fits without the leverage correction, at the design's degrees of freedom | control: coverage not inside 0.94 to 0.97, its upper limit below 0.95 | coverage 0.8823 to 0.8890, mean-SE ratio 0.8817 | pass |
| `replicate_projection_calibration` | `proj_jkn__one__corrected` | positive | difference projection, JKn with 40 pairs and lognormal weights, 55 thin rows in seven units, 80 sampling units of 25 rows; the intercept: the reported interval | the interval on average less than 0.5% wider than without the correction | coverage 0.9478 to 0.9524, mean-SE ratio 0.9968 | pass |
| `replicate_projection_calibration` | `proj_jkn__one__first_order` | diagnostic | difference projection, JKn with 40 pairs and lognormal weights, 55 thin rows in seven units, 80 sampling units of 25 rows; the intercept: the same fits without the leverage correction, at the design's degrees of freedom | none. The row is a diagnostic and states no verdict | coverage 0.9477 to 0.9523, mean-SE ratio 0.9964 | reported |
| `replicate_projection_calibration` | `refit_msm__V__corrected` | diagnostic | working model of the arm means on A, V and A V, JK1 replicates refitted in sample, 55 thin rows in seven units, 80 sampling units of 25 rows; the coefficient of V: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9530 to 0.9747, mean-SE ratio 1.0697 | reported |
| `replicate_projection_calibration` | `refit_msm__V__first_order` | diagnostic | working model of the arm means on A, V and A V, JK1 replicates refitted in sample, 55 thin rows in seven units, 80 sampling units of 25 rows; the coefficient of V: the same interval at the reference of the whole fit | none. The row is a diagnostic and states no verdict | coverage 0.9206 to 0.9493, mean-SE ratio 1.0697 | reported |
| `replicate_projection_calibration` | `refit_msm__a_V__corrected` | diagnostic | working model of the arm means on A, V and A V, JK1 replicates refitted in sample, 55 thin rows in seven units, 80 sampling units of 25 rows; the coefficient of A V: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9451 to 0.9687, mean-SE ratio 1.0253 | reported |
| `replicate_projection_calibration` | `refit_msm__a_V__first_order` | diagnostic | working model of the arm means on A, V and A V, JK1 replicates refitted in sample, 55 thin rows in seven units, 80 sampling units of 25 rows; the coefficient of A V: the same interval at the reference of the whole fit | none. The row is a diagnostic and states no verdict | coverage 0.8988 to 0.9312, mean-SE ratio 1.0253 | reported |
| `replicate_projection_calibration` | `score_brr__V__corrected` | positive | score assessment of V, balanced repeated replication, 55 thin rows in seven units, 80 sampling units of 25 rows; the coefficient of V in the calibration: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9500 to 0.9523, mean-SE ratio 0.9539 | pass |
| `replicate_projection_calibration` | `score_brr__V__first_order` | control | score assessment of V, balanced repeated replication, 55 thin rows in seven units, 80 sampling units of 25 rows; the coefficient of V in the calibration: the same fits without the leverage correction, at the design's degrees of freedom | control: coverage not inside 0.94 to 0.97, its upper limit below 0.95 | coverage 0.8868 to 0.8901, mean-SE ratio 0.8848 | pass |
| `replicate_projection_calibration` | `score_brr__one__corrected` | positive | score assessment of V, balanced repeated replication, 55 thin rows in seven units, 80 sampling units of 25 rows; the intercept in the calibration: the reported interval | the interval on average less than 0.5% wider than without the correction | coverage 0.9482 to 0.9505, mean-SE ratio 0.9929 | pass |
| `replicate_projection_calibration` | `score_brr__one__first_order` | diagnostic | score assessment of V, balanced repeated replication, 55 thin rows in seven units, 80 sampling units of 25 rows; the intercept in the calibration: the same fits without the leverage correction, at the design's degrees of freedom | none. The row is a diagnostic and states no verdict | coverage 0.9481 to 0.9504, mean-SE ratio 0.9927 | reported |
| `replicate_projection_calibration` | `score_brr__risk__corrected` | positive | score assessment of V, balanced repeated replication, 55 thin rows in seven units, 80 sampling units of 25 rows; the risk difference of the score against the best constant: the reported interval | coverage inside 0.935 to 0.965; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name; the interval on average less than 0.5% wider than without the correction | coverage 0.9393 to 0.9417, mean-SE ratio 0.9862 | pass |
| `replicate_projection_calibration` | `score_brr__risk__first_order` | diagnostic | score assessment of V, balanced repeated replication, 55 thin rows in seven units, 80 sampling units of 25 rows; the risk difference of the score against the best constant: the same fits without the leverage correction, at the design's degrees of freedom | none. The row is a diagnostic and states no verdict | coverage 0.9383 to 0.9408, mean-SE ratio 0.9843 | reported |
<!-- /generated -->

## Result

All 54 gates pass. The gated thin coefficients cover 0.9472 to 0.9577 and the dense ones 0.9485 and
0.9501. Without the correction, and at the degrees of freedom of the design, the same thin
coefficients cover 0.8664 to 0.9013, so every control fails as declared. No dense coefficient,
intercept or risk difference is on average more than 0.3% wider than before.

**What decides a thin estimate.** Its variance has a median of 3.1 to 7.7 degrees of freedom, where
the design has 40 to 46. The interval of a thin coefficient is on average 24% to 58% wider than
before.

**Thin PSUs that fill their strata.** In `proj_fill` the standard error without the correction has the
right size, with an SE ratio of 0.991, because the design's variance already subtracts each stratum's mean.
The interval still covers 0.866, because it reads 40 degrees of freedom where about 3 decide it. The
correction of a clustered fit counts the leverage twice there: its SE ratio is 1.087.

**The joint test.** It rejects the true coefficients 4.9% of the time at 5%, where the test without the
correction rejects 11.9%.

**The risk difference** of the score covers 0.9405. It covers 0.9396 without the correction, which
barely changes an estimate that every PSU decides.

**Reported cells.** Under the cluster jackknife and under refitted replicates, the coefficients of V
and A V cover 0.958 to 0.966 on 2,000 fits each, with SE ratios of 1.07 to 1.12. At the reference of
the whole fit they cover 0.916 to 0.936.

## Fitting failures

No fit failed for a reason outside the declared refusals. `proj_fill` lost 5 of 60,005 attempts, where
the library withheld the coefficient. No other cell lost an attempt.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2000 | primary replications |
| `n` | 2000 | observations per primary replication |
| `max_standardized_bias` | 0.1426 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9455 | lowest measured primary coverage |
| `independent_tests_total` | 9 | implementation-estimand tests against known truth |
| `independent_tests_passed` | 9 | of those, passing |
| `property_cells_total` | 28 | property cells with a verdict |
| `property_cells_passed` | 28 | of those, passing |
| `property_cells_reported` | 19 | property cells reported without a verdict |
| `subject_failures` | 0 | primary replications lost to a fitting failure |
| `properties[replicate_projection_calibration/proj_jkn__V__corrected]:coverage` | 0.9548 | `proj_jkn`, the coefficient of V, coverage |
| `properties[replicate_projection_calibration/proj_fill__V__corrected]:coverage` | 0.9577 | `proj_fill`, the coefficient of V, coverage |
| `properties[replicate_projection_calibration/proj_fill__joint__corrected]:rejection_rate` | 0.0494 | `proj_fill`, the joint test of V and X, rejection rate |
| `properties[replicate_projection_calibration/proj_brr__V__corrected]:coverage` | 0.9504 | `proj_brr`, the coefficient of V, coverage |
| `properties[replicate_projection_calibration/msm_boot__V__corrected]:coverage` | 0.9504 | `msm_boot`, the coefficient of V, coverage |
| `properties[replicate_projection_calibration/msm_boot__a_V__corrected]:coverage` | 0.9537 | `msm_boot`, the coefficient of A V, coverage |
| `properties[replicate_projection_calibration/ltmle_jkn__V__corrected]:coverage` | 0.9472 | `ltmle_jkn`, the coefficient of V, coverage |
| `properties[replicate_projection_calibration/ltmle_jkn__d_V__corrected]:coverage` | 0.9498 | `ltmle_jkn`, the coefficient of duration times V, coverage |
| `properties[replicate_projection_calibration/score_brr__V__corrected]:coverage` | 0.9511 | `score_brr`, the coefficient of V in the calibration, coverage |
| `properties[replicate_projection_calibration/score_brr__risk__corrected]:coverage` | 0.9405 | `score_brr`, the risk difference of the score against the best constant, coverage |
| `properties[replicate_projection_calibration/dense_jkn__V__corrected]:coverage` | 0.9485 | `dense_jkn`, the coefficient of V, coverage |
| `properties[replicate_projection_calibration/jack_msm__V__corrected]:coverage` | 0.9640 | `jack_msm`, the coefficient of V, coverage, reported |
| `properties[replicate_projection_calibration/jack_msm__a_V__corrected]:coverage` | 0.9655 | `jack_msm`, the coefficient of A V, coverage, reported |
| `properties[replicate_projection_calibration/refit_msm__V__corrected]:coverage` | 0.9650 | `refit_msm`, the coefficient of V, coverage, reported |
| `properties[replicate_projection_calibration/refit_msm__a_V__corrected]:coverage` | 0.9580 | `refit_msm`, the coefficient of A V, coverage, reported |
| `properties[replicate_projection_calibration/proj_jkn__V__first_order]:coverage` | 0.8857 | `proj_jkn`, the coefficient of V, coverage without the correction |
| `properties[replicate_projection_calibration/proj_fill__V__first_order]:coverage` | 0.8664 | `proj_fill`, the coefficient of V, coverage without the correction |
| `properties[replicate_projection_calibration/proj_fill__joint__first_order]:rejection_rate` | 0.1188 | `proj_fill`, the joint test of V and X, rejection rate without the correction |
| `properties[replicate_projection_calibration/proj_brr__V__first_order]:coverage` | 0.8870 | `proj_brr`, the coefficient of V, coverage without the correction |
| `properties[replicate_projection_calibration/msm_boot__V__first_order]:coverage` | 0.8822 | `msm_boot`, the coefficient of V, coverage without the correction |
| `properties[replicate_projection_calibration/msm_boot__a_V__first_order]:coverage` | 0.8868 | `msm_boot`, the coefficient of A V, coverage without the correction |
| `properties[replicate_projection_calibration/ltmle_jkn__V__first_order]:coverage` | 0.8940 | `ltmle_jkn`, the coefficient of V, coverage without the correction |
| `properties[replicate_projection_calibration/ltmle_jkn__d_V__first_order]:coverage` | 0.9013 | `ltmle_jkn`, the coefficient of duration times V, coverage without the correction |
| `properties[replicate_projection_calibration/score_brr__V__first_order]:coverage` | 0.8884 | `score_brr`, the coefficient of V in the calibration, coverage without the correction |
| `properties[replicate_projection_calibration/score_brr__risk__first_order]:coverage` | 0.9396 | `score_brr`, the risk difference of the score against the best constant, coverage without the correction |
| `properties[replicate_projection_calibration/dense_jkn__V__first_order]:coverage` | 0.9483 | `dense_jkn`, the coefficient of V, coverage without the correction |
| `properties[replicate_projection_calibration/jack_msm__V__first_order]:coverage` | 0.9225 | `jack_msm`, the coefficient of V, coverage at the reference of the whole fit, reported |
| `properties[replicate_projection_calibration/jack_msm__a_V__first_order]:coverage` | 0.9220 | `jack_msm`, the coefficient of A V, coverage at the reference of the whole fit, reported |
| `properties[replicate_projection_calibration/refit_msm__V__first_order]:coverage` | 0.9360 | `refit_msm`, the coefficient of V, coverage at the reference of the whole fit, reported |
| `properties[replicate_projection_calibration/refit_msm__a_V__first_order]:coverage` | 0.9160 | `refit_msm`, the coefficient of A V, coverage at the reference of the whole fit, reported |
| `properties[replicate_projection_calibration/proj_fill__V__unmatched]:coverage` | 0.9396 | `proj_fill`, the coefficient of V, coverage with the correction of a clustered fit |
| `properties[replicate_projection_calibration/proj_fill__joint__unmatched]:rejection_rate` | 0.0665 | `proj_fill`, the joint test of V and X, rejection rate with the correction of a clustered fit |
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
| one sample shape | every sample has 80 PSUs of 25 rows, with 40 design degrees of freedom or more. Smaller designs, and PSUs of very different sizes, are not measured |
| six to nine thin PSUs of similar size | fewer PSUs, or one that holds most of the thin rows, are not measured. Below 3 deciding PSUs the library withholds the estimate |
| four designs | JKn, BRR and the bootstrap are gated, and JK1 is only reported. JK2, Fay's method, successive differences and calibrated weights are not run |
| refitted variances | `jack_msm` and `refit_msm` keep 2,000 fits each and carry no gate |
| the support label | a pass here does not change the label. A projection under replicate weights reads `experimental` |
| the risk difference | it squares the average effect, which leaves a small bias. Its band is the dense one |
| learners | each outcome regression is correct for its law, and the treatment mechanism is declared. No other learner is measured |
| conditional on a fit that returns | samples that the library refuses or withholds are left out, and `attempts.csv` counts them |

## Reproduction

`tests/canonical/replicate_thin_projections/regenerate.py` is the run, in four shards. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/replicate_thin_projections/manifest.json)
records the commit, the seeds and the artifact hashes, and
[`properties.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/replicate_thin_projections/properties.csv)
holds every cell's measured row.

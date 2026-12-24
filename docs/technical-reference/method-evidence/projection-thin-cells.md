# Projection coefficients with few deciding rows

This study checks the 95% intervals of projection coefficients, and of the curve and joint test they
give, where a few rows or clusters decide them. A fit can hold 2,000 rows while the coefficient of a
rare feature rests on 30. The influence curve of each estimate carries a
[leverage correction](../inference.md#leverage-of-a-projection-coefficient), and an estimate that
fewer than 40 rows or clusters decide reads a Student $t$. The control reads the same fits without
the correction and at the reference of the whole fit.

No canonical implementation is compared. No package known to the project gives a leverage-corrected
interval for a targeted projection.

## What was tested

Each cell fits its declared number of *kept fits*: samples are redrawn until a fit returns every
interval. Coverage is conditional on such a fit. A *thin* feature V is 1 on a few rows, set at random
and never from the outcome's noise. Treatment is assigned at random to 40% of the rows and declared
to the fit. Every effect also varies with a covariate that the projection leaves out, so the
projection is not the true effect at each row.

| cell | estimator | units | thin rows | kept fits | gated |
| --- | --- | --- | --- | --- | --- |
| `rows_binary` | difference projection, binary outcome, one outcome regression for each arm | rows | 30 | 60,000 | V |
| `rows_difference` | difference projection | rows | 30 | 60,000 | V, the curve at V = 1, the joint test |
| `rows_msm` | working model of the arm means on A, V and A V | rows | 40 | 60,000 | V, A V |
| `rows_ltmle` | `LTMLE(msm=)` on duration and V | rows | 60 | 60,000 | V, duration times V |
| `rows_hazard` | hazard `LTMLE(msm=)`, fitted in sample | rows | 60 | 160,000 | V, A V |
| `rows_competing` | the same with two causes | rows | 60 | 60,000 | V, A V for each cause |
| `rows_blip` | `BlipProjection`, two nodes | rows | 40 for each feature | 60,000 | the thin feature of each node |
| `blip_censored` | the same with 15% censored | rows | 48 for each feature | 60,000 | the same |
| `packed` | difference projection | 200 clusters of 10 | 44 in five clusters | 60,000 | as `rows_difference` |
| `packed_joint` | difference projection, six features | 200 clusters of 10 | 44 in five clusters, two features | 60,000 | the joint test |
| `packed_weighted` | difference projection, lognormal weights | 200 clusters of 10 | eight clusters | 60,000 | V |
| `packed_ratio` | log-ratio projection, binary outcome | 200 clusters of 10 | six clusters | 60,000 | V |
| `packed_msm` | as `rows_msm` | 200 clusters of 10 | 44 in five clusters | 60,000 | V, A V |
| `packed_ltmle` | as `rows_ltmle` | 200 clusters of 10 | eight clusters | 200,000 | V, duration times V |
| `packed_blip` | as `rows_blip` | 200 clusters of 10 | 44 for each feature | 60,000 | as `rows_blip` |
| `dense_joint` | difference projection, six features | 60 clusters of 20 | none | 60,000 | the joint test |
| `dense50_*` | difference, working model, `LTMLE(msm=)`, blip | 50 clusters of 24 | none | 60,000, and 160,000 for `LTMLE(msm=)` | every coefficient |
| `dense100_*` | the same four | 100 clusters of 8 | none | 20,000 to 60,000 | every coefficient |
| `dense_hazard` | hazard `LTMLE(msm=)` | rows | none | 20,000 | every coefficient |

A pilot of 20,000 fits for each cell, on draws of its own, set the sizes above 60,000 and those of the
dense cells. Seventeen more cells keep 10,000 fits each and carry no gate. They read 12 thin rows,
nuisance models fitted in sample with 24 to 200 thin rows, an estimated propensity, thin log ratios,
`SDR(msm=)`, a logit working model, and `regimen_gap`, where a regimen can have no thin follower.

Every fit is one split of five folds, except the hazard and the in-sample cells. The outcome
regressions hold the terms of the law.

| gate | rule |
| --- | --- |
| coverage | the exact 99% interval lies inside [0.94, 0.97] for a thin estimate and [0.935, 0.965] for a dense one. `packed_ratio` reads the lower limit alone, because a thin log ratio is known to run wide |
| SE ratio | the 99% bootstrap interval of the root-mean-square SE over the SD of the estimate lies inside [0.93, 1.07] |
| joint test | the exact 99% interval of the rejection rate of the true coefficients at 0.05 lies inside [0.03, 0.06] |
| control | in each packed cell, the coverage interval without the correction fails its band and lies wholly below 0.95 |
| joint control | in `packed`, `packed_joint` and `dense_joint`, the first-order chi-square test fails its band and rejects more than 5% |
| width | each dense coefficient, and the intercept of each thin cell, is on average less than 0.5% wider than without the correction |
| withheld | at most 1% of the attempts are withheld or refused for a reason the study does not name |

The verdicts are in
[`gates.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/projection_thin_cells/gates.csv).
[`attempts.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/projection_thin_cells/attempts.csv)
holds what the kept fits leave out, by reason.
[`counts.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/projection_thin_cells/counts.csv)
holds the rows or clusters that decide each estimate, and its coverage below and from 24 deciding
rows.

## Accuracy against known truth

<!-- generated: accuracy -->
<!-- /generated -->

## Theory properties

The SE ratio printed here divides the mean SE by the SD. On a few degrees of freedom it reads below
the gated root-mean-square ratio, because the mean of a square root is below the root of the mean.
The row of a joint test prints its rejection rate.

<!-- generated: properties -->
<!-- /generated -->

## Result

RESULT-PENDING

## Fitting failures

RESULT-PENDING

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

RESULT-PENDING

## Limitations

| limit | what it means for use |
| --- | --- |
| fewer than 24 deciding rows | the estimate keeps its interval and reads `experimental` |
| binary outcomes with few events | a coefficient that only cells without an event set is withheld. Where an event is merely rare, the $t$ is approximate |
| thin log ratios | the interval runs wide, so the gate reads it from below |
| nuisance models fitted in sample | the reported cells measure them. The correction does not reach the nuisance fit's own error |
| one packing for each family | the packed cells hold five to eight thin clusters of nearly equal size. One cluster that holds most of the thin rows is not measured |
| conditional on a fit that returns | samples that the library refuses or withholds are left out, and `attempts.csv` counts them |
| learners | each outcome regression is correct for its law. No other learner is measured |
| one split of five folds | other fold counts and repeated splits are not measured here |

## Reproduction

`tests/canonical/projection_thin_cells/regenerate.py` is the run, in four shards. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/projection_thin_cells/manifest.json)
records the commit, the seeds and the artifact hashes, and
[`properties.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/projection_thin_cells/properties.csv)
holds every cell's measured row.

# The clustered interval floors of the other point estimates

**Rerun pending.** Its over-wide cells rest on a larger sparse-arm leverage correction than the
package now applies. Its `stratum_*` cells also centred each stratum's variance on every row and
counted the clusters outside the stratum. The package now reads the stratum's own rows and clusters
([unequal cluster sizes](../inference.md#unequal-cluster-sizes)). In a paired probe of the in-sample
fits this raised the mean standard error by 1% to 4% where strata hold whole clusters, and left it
within 0.1% where strata divide clusters.
The [rerun ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/reruns-pending.md)
identifies the recorded run.

The recorded `msm_*` and `projection_*` cells also predate the
[few-row correction](../inference.md#leverage-of-a-projection-coefficient) (X319). In a paired probe
of 10 draws a cell, the median standard error rose by 1% to 10% at 6 clusters and by 0.5% to 1.4%
at 39. The package now also withholds 2% to 12% of these intervals at 6 clusters. The recorded
`package_kind` of these cells predates the
[conditions on the model](../inference.md#few-clusters) (X339), which leave the kind empty on up to
about 9% of draws, most at the lowest counts. No verdict reads that column.

This study sets the clustered interval floor of every other estimate a point-treatment fit
reports: the ATT and ATC, the risk ratio and odds ratio, the observed-treatment mean and the
attributable risk and fraction, working-model and projection coefficients, regime, shift, tilt
and incremental-propensity means and contrasts, learned-rule means and contrasts, three-arm means
and contrasts, and the stratum versions of the binary-treatment estimates. A floor is the
smallest positive-mass cluster count from which an estimate's interval on $t_{J-2}$ carries no
experimental label ([few clusters](../inference.md#few-clusters)). Each estimate kind of each
point floor family is read by the rule declared before the run, and the ATE and arm means are
measured again on the study's laws. It is part (l) of X54, study S-l1.

No other implementation computes these intervals at these counts, so the study has no comparator.
The publication policy is `reporting`. The floors it ships are the entries of
`POINT_ESTIMAND_FLOORS`, raised to the family's ATE floor where a kind measured lower, and the
ATE floors of `CLUSTER_INTERVAL_FLOORS`. They are the pre-X151 record's measurement (commit
`fda49c30`), kept under `X313-few-cluster-width` after the X151 regeneration, whose own floor table reads
differently ([the X151 regeneration](#the-x151-regeneration)):

| kind | in-sample `TMLE` | stacked `TMLE` | fold-evaluated `TMLE` | `DRTMLE`, declared mechanism |
| --- | --- | --- | --- | --- |
| `ate` (the family floor) | 9 | 9 | 8 | 9 |
| `arm_mean` | 15 | 15 | 8 | 15 |
| `arms3_contrast` | 15 | 10 | 8 | 10 |
| `arms3_mean` | 20 | 15 | 10 | 10 |
| `arms3_or` | 9 | 9 | none (40) | 10 |
| `arms3_rr` | 9 | 9 | none (40) | 10 |
| `atc` | 15 | 15 | 8 | none (40) |
| `att` | 15 | 15 | 8 | none (40) |
| `cate_projection` | 30 | 30 | none (40) | 20 |
| `ey_obs` | 9 | 9 | 8 | 9 |
| `ipsi_contrast` | 9 | 9 | 8 | none (40) |
| `ipsi_mean` | 40 | 40 | 40 | none (40) |
| `known_regime_mean` | 15 | 9 | 9 | none (40) |
| `learned_rule_contrast_natural` | 40 | 40 | 40 | none (40) |
| `learned_rule_contrast_static` | 40 | 39 | 30 | none (40) |
| `learned_rule_mean` | 40 | 40 | 39 | none (40) |
| `log_crr_projection` | 9 | 10 | none (40) | none (40) |
| `msm_identity` | 40 | 40 | none (40) | none (40) |
| `msm_log` | 30 | 20 | none (40) | none (40) |
| `msm_logit` | 30 | 15 | none (40) | none (40) |
| `natural_course_mean` | 9 | 9 | 8 | none (40) |
| `or` | 9 | 10 | none (40) | 15 |
| `paf` | 9 | 10 | 40 | 10 |
| `par` | 9 | 10 | 8 | 9 |
| `regime_contrast` | 15 | 9 | 8 | none (40) |
| `regime_mean` | 30 | 30 | 20 | none (40) |
| `rr` | 9 | 9 | none (40) | 9 |
| `shift_contrast` | 20 | 9 | 8 | none (40) |
| `shift_mean` | 9 | 9 | 8 | none (40) |
| `stratum_arm_mean` | 30 | 30 | none (40) | 15 |
| `stratum_atc` | 30 | 20 | none (40) | none (40) |
| `stratum_ate` | 15 | 10 | none (40) | 15 |
| `stratum_att` | 30 | 20 | none (40) | none (40) |
| `stratum_ey_obs` | 9 | 10 | none (40) | 10 |
| `stratum_or` | 9 | 9 | none (40) | 15 |
| `stratum_paf` | 9 | 9 | none (40) | 15 |
| `stratum_par` | 15 | 15 | none (40) | 15 |
| `stratum_rr` | 9 | 9 | none (40) | 15 |
| `tilt_contrast` | 15 | 15 | 10 | none (40) |
| `tilt_mean` | 40 | 40 | 40 | none (40) |

"none (40)" marks a kind the family's fits do not report on any measured law; it reads
`unmeasured_estimand_plugin` below 40 clusters. A magnitude outside the measured range (a regime
or learned rule whose follow share is below the declared bound, a shift beyond the declared
ratio) also reads 40.

| part | what it is | status |
| --- | --- | --- |
| primary | stacked `TMLE` with an estimated mechanism at 10 clusters of `unequal_share`, 3,000 replications: the ATT | the accuracy table below |
| property family `few_cluster_reference` | 736 draw keys and 22,680 estimate cells at 8,000 draws each: each estimate's shipped interval, its IID control and the reported references | the key table below; the cells are in `properties.csv` |
| comparator runs | none | no other implementation computes these intervals |

## What raised the shipped floors

These are the readings of the pre-X151 record (commit `fda49c30`), which set the shipped floors.
The X151 regeneration no longer shows this under-coverage (the in-sample ATE on `unequal_share`
covers 0.955 to 0.968 at 6 to 8 clusters). Its intervals are too wide, so this is no sign that the
shipped floors are conservative.

Three ATE floors and two arm-mean floors rise. The in-sample and stacked ATE floors were 6 from
[`few-cluster-floor-tmle`](few-cluster-floor-tmle.md) and
[`few-cluster-floor-stacked`](few-cluster-floor-stacked.md). On this study's `unequal_share` law
the in-sample ATE covers 0.886 to 0.904 over every draw at 6 to 8 clusters, so its floor rises to
9. The stacked ATE covers 0.897 to 0.907 there at 6 clusters, and at 7 and 8 the IID control of
the five-covariate stacked fit on `unequal_arms` reads a paired-ratio upper end just above 0.80,
so its floor rises to 9 too. The `DRTMLE` ATE floor was 8: at 8 clusters of `equal10_share` the
positive's SE-ratio upper end is 4.93, far above the 1.20 ceiling, on heavy-tailed standard
errors, so it rises to 9. The in-sample and stacked arm means were 10 from
[`few-cluster-arm-means`](few-cluster-arm-means.md) and rise to 15 on the same laws. The label
keys on the fit, not the law, so each raise applies to every fit of the family.

## The X151 regeneration

The record was regenerated after the effective-cluster $t$ reference and the arm leverage
correction ([few clusters](../inference.md#few-clusters),
[arm leverage correction](../inference.md#arm-leverage-correction)). The property shards ran at
`9029c60e`, and all 736 keys' audit blocks replayed equal at `08a5e5ac`. The combine and the
declared primary ran on `08a5e5ac` with the combined record committed (its `manifest.json`
names the property commit). Positive reds fall from 2,749 to 1,149 cells, but the leverage
widening pushes many positive intervals past the second control clause's SE-ratio ceiling of
1.20. Under the declared route those IID controls read red, and the record's floor table raises
62 keys above the package's tables: its ATE floors read 30 (in-sample `TMLE` and `DRTMLE`) and
40 (stacked and fold-evaluated `TMLE`).

Every red at or above a package entry is such an IID control. Its positive passes, and it fails
only the second clause on a positive whose SE-ratio interval lies wholly above 1, or the first
clause on a law that does not license it, as before the regeneration. No positive reads red at
or above its package entry. Where the positive is over-wide, the IID control cannot show its
failure, so at those counts the floor rests on the positives alone: the control is
uninformative there, not passed.

The intervals are wider than they need to be, not too narrow, so
the package keeps the floors above. The over-width and the raised keys are owned by
`X313-few-cluster-width`. Fifteen keys read
lower floors than the pre-X151 record, for example in-sample `known_regime_mean` (15 to 6) and
stacked `msm_log` (20 to 15). Their wider intervals pass sooner, so they are not lowered either,
pending the same study. The primary's 10-cluster ATT over-covers the same way (0.981, SE ratio
1.78) with its bias unchanged.

## What was fitted

The laws are binary-outcome laws with an equal-size and an unequal-size version of each role:
the ATE and arm-mean laws of part (k), share laws for the regime, learned-rule and three-arm
kinds, strata laws, cluster-randomized laws, and dose laws for the shift kinds. Each kind is
fitted on the laws its role needs. The fits are in-sample, stacked and fold-evaluated `TMLE`
with the mechanism declared or a main-terms GLM, and cross-fitted `DRTMLE` with a declared
mechanism. The fold-evaluated family refuses every estimand at unequal total mass, so it runs on
the equal laws only. The laws, ladders, cells and seeds are in
`tests/studies/few_cluster_point_estimands.py` and `tests/studies/few_cluster_point_laws.py`,
and `tests/unit/test_few_cluster_point_estimands_design.py` recomputes them. A learned-rule
estimand's truth is the value of the rule the fit learned, computed per draw.

**`DRTMLE` positivity.** `DRTMLE` truncates the propensity at 0.01 and 0.99, and that bound also
truncates its reduced regressions. A draw whose exact propensity of any arm lies outside the
bound is replaced, for the `DRTMLE` fits only, by a draw from a declared sub-stream, at most 50
times. 726 draws were replaced, each recorded in `property-replacements.csv`. The `DRTMLE` floors
therefore hold for data whose propensities lie inside the bound; outside it the interval is not
measured.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 clusters of size uniform on 2 to 18, the size in the outcome, on the share law, whose cluster latent moves the treated arm's outcome against the untreated arm's, a stacked TMLE with the propensity estimated and grouped folds, the shipped report (a withheld interval counts as a miss) | `att` | average effect on the treated | `cleverly` | 0.0131 to 0.0419 | 0.9807 | 1.7795 | **fail** |
<!-- /generated -->

## Agreement with the canonical implementation

None claimed. No canonical implementation is compared, because no other implementation computes
these intervals at these counts. [0/0 external comparisons; the row rests on the other two columns]

## Theory properties

One row per floor key: the key's floor, its route and its red cells. Every cell is in the
committed `properties.csv`.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `few_cluster_reference` | `drtmle_known/arm_mean` | key | every `arm_mean` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30, shipped 15); 59 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/arms3_contrast` | key | every `arms3_contrast` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 20 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/arms3_mean` | key | every `arms3_mean` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 34 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/arms3_or` | key | every `arms3_or` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 20 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/arms3_rr` | key | every `arms3_rr` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 20 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/ate` | key | every `ate` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30, shipped 8); 29 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/cate_projection` | key | every `cate_projection` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 20 (raised: 20); 61 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/ey_obs` | key | every `ey_obs` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); 17 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/or` | key | every `or` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 29 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/paf` | key | every `paf` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 29 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/par` | key | every `par` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 29 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/rr` | key | every `rr` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 29 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/stratum_arm_mean` | key | every `stratum_arm_mean` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 80 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/stratum_ate` | key | every `stratum_ate` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 39 (raised: 39); 42 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/stratum_ey_obs` | key | every `stratum_ey_obs` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 10 (raised: 10); 24 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/stratum_or` | key | every `stratum_or` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 39 (raised: 39); 40 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/stratum_paf` | key | every `stratum_paf` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 39 (raised: 39); 37 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/stratum_par` | key | every `stratum_par` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 39 (raised: 39); 37 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/stratum_rr` | key | every `stratum_rr` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 39 (raised: 39); 41 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/arm_mean` | key | every `arm_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 39 (raised: 39, shipped 8); 62 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/arms3_contrast` | key | every `arms3_contrast` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 23 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/arms3_mean` | key | every `arms3_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 31 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/atc` | key | every `atc` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 4 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/ate` | key | every `ate` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40, shipped 8); 31 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/att` | key | every `att` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 4 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/ey_obs` | key | every `ey_obs` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); 28 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/ipsi_contrast` | key | every `ipsi_contrast` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/ipsi_mean` | key | every `ipsi_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 106 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/known_regime_mean` | key | every `known_regime_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 9 (raised: 9); 5 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/learned_rule_contrast_natural` | key | every `learned_rule_contrast_natural` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 39 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/learned_rule_contrast_static` | key | every `learned_rule_contrast_static` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 30 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/learned_rule_mean` | key | every `learned_rule_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 39 (raised: 39); 47 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/natural_course_mean` | key | every `natural_course_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/paf` | key | every `paf` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 52 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/par` | key | every `par` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 39 (raised: 39); 28 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/regime_contrast` | key | every `regime_contrast` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); 64 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/regime_mean` | key | every `regime_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 20 (raised: 20); 199 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/shift_contrast` | key | every `shift_contrast` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); 10 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/shift_mean` | key | every `shift_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/tilt_contrast` | key | every `tilt_contrast` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 10 (raised: 10); 7 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/tilt_mean` | key | every `tilt_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 41 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/arm_mean` | key | every `arm_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30, shipped 10); 151 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/arms3_contrast` | key | every `arms3_contrast` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 53 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/arms3_mean` | key | every `arms3_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 67 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/arms3_or` | key | every `arms3_or` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 51 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/arms3_rr` | key | every `arms3_rr` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 48 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/atc` | key | every `atc` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 94 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/ate` | key | every `ate` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30, shipped 6); 79 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/att` | key | every `att` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 95 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/cate_projection` | key | every `cate_projection` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 20 (raised: 20); 140 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/ey_obs` | key | every `ey_obs` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); 46 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/ipsi_contrast` | key | every `ipsi_contrast` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/ipsi_mean` | key | every `ipsi_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 156 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/known_regime_mean` | key | every `known_regime_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/learned_rule_contrast_natural` | key | every `learned_rule_contrast_natural` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 146 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/learned_rule_contrast_static` | key | every `learned_rule_contrast_static` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 126 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/learned_rule_mean` | key | every `learned_rule_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 123 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/log_crr_projection` | key | every `log_crr_projection` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 7 (raised: 7); 132 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/msm_identity` | key | every `msm_identity` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 351 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/msm_log` | key | every `msm_log` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 20 (raised: 20); 325 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/msm_logit` | key | every `msm_logit` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 283 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/natural_course_mean` | key | every `natural_course_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); 10 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/or` | key | every `or` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 74 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/paf` | key | every `paf` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 68 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/par` | key | every `par` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 73 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/regime_contrast` | key | every `regime_contrast` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 168 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/regime_mean` | key | every `regime_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 20 (raised: 20); 495 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/rr` | key | every `rr` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 72 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/shift_contrast` | key | every `shift_contrast` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 20 (raised: 20); 28 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/shift_mean` | key | every `shift_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_arm_mean` | key | every `stratum_arm_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 182 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_atc` | key | every `stratum_atc` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 130 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_ate` | key | every `stratum_ate` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 39 (raised: 39); 107 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_att` | key | every `stratum_att` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 130 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_ey_obs` | key | every `stratum_ey_obs` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 7 (raised: 7); 70 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_or` | key | every `stratum_or` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 39 (raised: 39); 101 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_paf` | key | every `stratum_paf` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 78 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_par` | key | every `stratum_par` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 87 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_rr` | key | every `stratum_rr` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 39 (raised: 39); 101 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/tilt_contrast` | key | every `tilt_contrast` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 10 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/tilt_mean` | key | every `tilt_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 76 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/arm_mean` | key | every `arm_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40, shipped 10); 266 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/arms3_contrast` | key | every `arms3_contrast` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 65 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/arms3_mean` | key | every `arms3_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 92 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/arms3_or` | key | every `arms3_or` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 65 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/arms3_rr` | key | every `arms3_rr` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 65 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/atc` | key | every `atc` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 156 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/ate` | key | every `ate` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40, shipped 6); 140 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/att` | key | every `att` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 193 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/cate_projection` | key | every `cate_projection` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 20 (raised: 20); 128 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/ey_obs` | key | every `ey_obs` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 9 (raised: 9); 62 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/ipsi_contrast` | key | every `ipsi_contrast` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_stacked/ipsi_mean` | key | every `ipsi_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 158 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/known_regime_mean` | key | every `known_regime_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 7 (raised: 7); 3 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/learned_rule_contrast_natural` | key | every `learned_rule_contrast_natural` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 94 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/learned_rule_contrast_static` | key | every `learned_rule_contrast_static` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 40 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/learned_rule_mean` | key | every `learned_rule_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 39 (raised: 39); 84 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/log_crr_projection` | key | every `log_crr_projection` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 10 (raised: 10); 140 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/msm_identity` | key | every `msm_identity` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 306 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/msm_log` | key | every `msm_log` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 330 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/msm_logit` | key | every `msm_logit` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 279 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/natural_course_mean` | key | every `natural_course_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (raised: 8); 10 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/or` | key | every `or` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 140 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/paf` | key | every `paf` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 129 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/par` | key | every `par` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 131 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/regime_contrast` | key | every `regime_contrast` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (raised: 8); 165 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/regime_mean` | key | every `regime_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 20 (raised: 20); 456 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/rr` | key | every `rr` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 138 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/shift_contrast` | key | every `shift_contrast` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 9 (raised: 9); 20 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/shift_mean` | key | every `shift_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 7 (raised: 7); 1 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_arm_mean` | key | every `stratum_arm_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 226 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_atc` | key | every `stratum_atc` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 137 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_ate` | key | every `stratum_ate` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 125 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_att` | key | every `stratum_att` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 137 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_ey_obs` | key | every `stratum_ey_obs` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 10 (raised: 10); 72 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_or` | key | every `stratum_or` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 123 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_paf` | key | every `stratum_paf` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 109 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_par` | key | every `stratum_par` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 112 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_rr` | key | every `stratum_rr` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 122 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/tilt_contrast` | key | every `tilt_contrast` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 12 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/tilt_mean` | key | every `tilt_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 76 red cells, each below the floor or an unpowered control | reported |
<!-- /generated -->

| clause | rows | what it reads |
| --- | --- | --- |
| coverage floor | `t_reference` | the exact 99% lower end of coverage over every requested draw, a withheld or lost draw a miss, at least 0.90 |
| bias equivalent | `t_reference` | the 99% interval of the bias inside 0.25 empirical SDs |
| paired iid/cluster se ratio under its ceiling | `iid_t_control` | the exact 99% upper end of the paired IID-to-cluster SE ratio below 0.80, gated on the laws that license it for the estimate |
| paired positive se ratio at most the sanity ceiling | `iid_t_control` | the upper end of the positive's shown-only SE ratio at most 1.20 |

## The declared route

`tests/unit/test_few_cluster_point_estimands_record.py` recomputes each key's floor from the
committed summary and failure accounting and checks the package tables against it, a strict
expected failure since [the X151 regeneration](#the-x151-regeneration). A new key's
floor is the smallest ladder count, at least its family's contrast floor, from which every count
passes on every law of the key. A key the package shipped before (the ATE and the arm means) keeps
its shipped floor unless a cell at or above it is red, and then rises to the next count from which
every cell passes. A cell whose lost fits exceed 1% of its draws is red in every role. A red IID
control whose only failing condition is the first clause, on a law that does not license that
clause for the estimate, reads `control unpowered by law` and moves no floor.

**Licensing of the first clause.** The first control clause can only fail where the IID SE
understates the cluster SE, which needs cluster dependence in the estimate. Before the run, the
pilot read each estimate's paired ratio on each law, and a law licenses the clause for an estimate
when the ratio is at most 0.70 at every pilot count.

Every key needs a licensed law of each size
type. Six keys reached one by raising the law's cluster latent one or two declared steps, and
those step-law cells join the run for that key only. For 13 keys no step licensed one size type
(`terminal`): `DRTMLE` `stratum_ate`, `stratum_paf`, `stratum_par` and `stratum_ey_obs`;
`shift_contrast` and `learned_rule_contrast_natural` in each `TMLE` family; and `stratum_ey_obs`
in the in-sample and stacked families. On those keys the first clause is reported on that size
type, and the floor rests on the positives and the second clause. Working-model and projection
slopes and the three-arm middle arm license no law at all, structurally: they carry almost no
cluster dependence, so their IID control has nothing to detect.

## Heavy-tailed standard errors

In 1,638 cells the positive arm's standard error has a sample kurtosis above 20: near-singular
fits at 6 to 10 clusters give rare SEs far above the mean. There neither the bootstrap nor the
delta method holds the level of the SE-ratio intervals, so the control-clause readings of those
cells are unreliable. The rule is unchanged for them, and every such cell that is red lies below
its key's recorded floor.

## Reported readings

These readings carry no verdict.

- 4,829 fits were lost: a GLM with a singular information matrix or a fitted probability at
  separation (2,739), a fit that did not report the estimate (1,966, every one a fold-evaluated
  attributable fraction), and cross-fitted folds with one outcome class or one treated cluster. 851 cells
  failed their failure accounting (134 over the bound, the rest on their complete-case or
  worst-case verdict) and read red in every role, each below its key's recorded floor.
- The fits took 901 CPU-hours across 96 shards.
- In the primary, one of the 3,000 draws (replicate 1241) has an arm with one outcome value, so
  the package withholds its interval. That draw is published as the interval at the point and
  counts as a miss in the primary's coverage of 0.981. No primary fit was lost.
- The committed record holds the summary of every cell, the additive moments of each cell's
  errors and standard errors, and the per-draw rows of replicates 0 to 99 only. The fast suite
  recomputes coverage and bias from the moments and checks the bootstrap ratio ends against the
  delta method. On 146 working-model and projection slopes at 6 to 10 clusters, two in-sample
  attributable fractions at 8 clusters, and one `DRTMLE` arm-mean control, the two ends differ by
  more than 0.005; each lies below its key's floor and reads the same verdict both ways.

## Red-cell route

The study is registered under `reporting`. The red-cell readings and the route were declared
before the run. The [red-cell ledger](red-cells.md) holds the study by key: each key with a red
cell, with its count. A key whose recorded floor is at or below its package entry is owned by
`X54-estimand-floor`; the 62 keys the X151 regeneration raises above it, and the primary's
over-wide ATT, are owned by `X313-few-cluster-width`.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 3000 | primary replications |
| `n` | 100 | rows per primary replication |
| `independent_tests_passed` | 0 | truth tests passing |
| `independent_tests_total` | 1 | truth tests reported |
| `property_cells_passed` | 34239 | gated property cells passing |
| `property_cells_total` | 45360 | gated property cells reported |
| `max_standardized_bias` | 0.0896 | largest primary standardized bias |
| `min_coverage` | 0.9807 | lowest primary coverage |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | test size |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:standardized_bias` | 0.2500 | standardized-bias margin |
| `margin:coverage_floor` | 0.9000 | primary coverage floor |
| `margin:se_ratio_sanity_lower` | 0.8000 | primary SE-ratio lower screen |
| `margin:se_ratio_sanity_upper` | 1.2000 | primary SE-ratio upper screen |
| `margin:bootstrap_replicates` | 10000 | bootstrap replications of each cell's interval for a mean difference or gain. No cell of this study reads it |
| `margin:over_coverage_ceiling` | 0.9900 | descriptive overcoverage threshold |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration SE-ratio lower bound. No cell of this study reads it |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration SE-ratio upper bound. No cell of this study reads it |
| `margin:calibration_coverage_lower` | 0.9200 | calibration coverage lower bound. No cell of this study reads it |
| `margin:calibration_coverage_upper` | 0.9800 | calibration coverage upper bound. No cell of this study reads it |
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
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 30 | the same bound, in primary replications |

## Limitations

- **Measured magnitudes.** A regime, learned rule or shift outside the measured range, a fourth arm
  or a policy tuned on the data reads 40 clusters.
- **Two working models.** The study ran the working model $(1, a, W_1, a W_1)$ and the projection on
  $(1, W_1)$, on two arms, with equal projection weights, a normal covariate drawn by row and a
  binary outcome. A coefficient reads an entry only under the
  [conditions on its model](../inference.md#few-clusters): the number of terms, the arms, the weights,
  terms that vary within clusters and enough clusters behind the coefficient. Any other model of four
  or two terms that meets them reads the entry as an extrapolation. The condition on the clusters is
  a screen, and no study shows coverage for every law that passes it.
- **Parametric learners.** Every nuisance is a main-terms GLM or the law's own mechanism.
- **Binary outcomes, no weights.** The laws have binary outcomes, two size types and no sampling
  weights.
- **`DRTMLE` inside its bound.** The `DRTMLE` floors were measured on draws whose propensities lie
  inside 0.01 and 0.99.
- **No comparator.** No other implementation computes these intervals at these counts.
- **Over-width.** Under the arm leverage correction many intervals below 40 clusters are wider
  than the cluster SE needs, so they over-cover. The record's own floor table reads higher floors
  from that over-width alone; the package keeps the floors above, and `X313-few-cluster-width` owns the width
  ([the X151 regeneration](#the-x151-regeneration)).

# The clustered interval floors of the other point estimates

**Recorded before** later changes, except the log-ratio projections. The
[recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run, and names one change that no verdict reads (X339). The
[log-ratio projections](#the-replaced-log-ratio-projections) ran again on 2026-12-31, because X392 changed
the interval of the fits with known assignment probabilities. The notes below describe the other estimates.

A working-model or projection coefficient reads the clusters
that decide it (X319, X336): its interval is wider on average, and is [withheld where fewer than three
clusters decide](../inference.md#leverage-of-a-projection-coefficient), which this study counts as a
miss. The log-ratio projection runs to a tighter solution (X333), which moves a few estimates at 9 and
10 clusters. A learned rule's variance adds the [covariance between the
folds](../point-treatment-tmle.md#the-covariance-between-the-folds) (X332).

The [outcome
floor](../point-treatment-tmle.md#the-outcome-floor) that targeting resolves from the outcome (X337)
moves many `DRTMLE` fits, and a `TMLE` fit by about 0.0001 standard errors on average, with more in a
log-ratio projection at 9 and 10 clusters and in a nearly degenerate stratum at 6 and 7. A coefficient
also loses its interval where [rows of one outcome value](../inference.md#rows-of-one-outcome-value)
decide it (X343). A `DRTMLE` projection with declared probabilities [subtracts one
correction](../conditional-effects.md#the-dr-tmle-projection) instead of alternating (X359), which moves
every `projection_difference` estimate of that fit.

The result stands, because a [screen of these estimates on the
later code](#screened-on-the-later-code) gives no reason to believe that a pass at or above a floor is
now false. Below a floor some recorded passes may fail.

The run predates the [bound across contrasts](../inference.md#leverage-of-a-projection-coefficient)
(X380). In 2,618 paired fits, 23 of 8,091 supplied standard errors moved. No interval was
lost or relabelled. The screen gave no indication of a failing floor.

The run also predates the orthonormal weighting of reduced projection targets (X356).
The map cancels for the linear regressions used here. On 20 paired draws per
`drtmle_known` configuration, estimates, standard errors and interval limits moved by less
than $10^{-12}$ standard errors. Interval status, labels and exits agreed.

This study sets the clustered interval floor of every other estimate a point-treatment fit
reports: the ATT and ATC, the risk ratio and odds ratio, the observed-treatment mean and the
attributable risk and fraction, working-model and projection coefficients, regime, shift, tilt
and incremental-propensity means and contrasts, learned-rule means and contrasts, three-arm means
and contrasts, and the stratum versions of the binary-treatment estimates. A floor is the
smallest positive-mass cluster count from which an estimate's interval carries no
experimental label ([few clusters](../inference.md#few-clusters)). Each estimate kind of each
point floor family is read by the rule declared before the run, and the ATE and arm means are
measured again on the study's laws. It is part (l) of X54, study S-l1.

No other implementation computes these intervals at these counts, so the study has no comparator.
The publication policy is `reporting`. The floors it ships are the entries of
`POINT_ESTIMAND_FLOORS`, raised to the family's ATE floor where a kind measured lower, and the
ATE floors of `CLUSTER_INTERVAL_FLOORS`. Each is the larger of two readings: the first run's, and
that of [the rerun](#the-rerun-under-the-clustered-arm-rule) whose record is committed. A rerun raises a
floor and does not lower one:

| kind | in-sample `TMLE` | stacked `TMLE` | fold-evaluated `TMLE` | `DRTMLE`, declared mechanism |
| --- | --- | --- | --- | --- |
| `ate` (the family floor) | 9 | 9 | 8 | 9 |
| `arm_mean` | 15 | 15 | 8 | 15 |
| `arms3_contrast` | 15 | 10 | 8 | 10 |
| `arms3_mean` | 20 | 15 | 10 | 15 |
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
| `learned_rule_contrast_static` | 40 | 40 | 40 | none (40) |
| `learned_rule_mean` | 40 | 40 | 40 | none (40) |
| `log_crr_projection` | 9 | 10 | none (40) | none (40) |
| `msm_identity` | 40 | 40 | none (40) | none (40) |
| `msm_log` | 30 | 20 | none (40) | none (40) |
| `msm_logit` | 30 | 15 | none (40) | none (40) |
| `natural_course_mean` | 9 | 9 | 8 | none (40) |
| `or` | 9 | 10 | none (40) | 15 |
| `paf` | 9 | 10 | 40 | 10 |
| `par` | 9 | 10 | 8 | 10 |
| `regime_contrast` | 40 | 40 | 40 | none (40) |
| `regime_mean` | 40 | 40 | 40 | none (40) |
| `rr` | 9 | 9 | none (40) | 10 |
| `shift_contrast` | 20 | 9 | 8 | none (40) |
| `shift_mean` | 9 | 9 | 8 | none (40) |
| `stratum_arm_mean` | 30 | 30 | none (40) | 20 |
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

## Floors awaiting verification

An interval withheld because a treatment level has a constant outcome counts
as a miss in this study. Until a complete eligible run replaces each affected
entry, the package uses 40 clusters and records “floor not verified for this
version”. This changes the support label below the floor. It does not change
the estimate or shorten an interval. A measured failure at 40 has no such mark.

For these entries the table gives the floor the package uses. The `floor` column in
`tests/canonical/few_cluster_point_estimands/point-floors.csv` keeps the values
the run measured.

The planned runs reuse earlier draws. Earlier results and stopping times
influenced the queue. The fits, pilot decisions and stopping times may change.
Freezing the queue limits discretion. It gives no independent confirmation
and the original error rates do not carry over.

| Family | Kind | Previous | Default | Reason |
| --- | --- | ---: | ---: | --- |
| `tmle_fold_evaluated` | `learned_rule_contrast_static` | 30 | 40 | floor not verified for this version |
| `tmle_fold_evaluated` | `learned_rule_mean` | 39 | 40 | floor not verified for this version |
| `tmle_fold_evaluated` | `regime_contrast` | 8 | 40 | floor not verified for this version |
| `tmle_fold_evaluated` | `regime_mean` | 20 | 40 | floor not verified for this version |
| `tmle_in_sample` | `regime_contrast` | 15 | 40 | floor not verified for this version |
| `tmle_in_sample` | `regime_mean` | 30 | 40 | floor not verified for this version |
| `tmle_stacked` | `learned_rule_contrast_static` | 39 | 40 | floor not verified for this version |
| `tmle_stacked` | `regime_contrast` | 9 | 40 | floor not verified for this version |
| `tmle_stacked` | `regime_mean` | 30 | 40 | floor not verified for this version |

Only a complete new run can lower a default. No point study is queued.

## What raised the shipped floors

These are the readings of the first run (commit `fda49c30`), which set most of the shipped floors.
The rerun no longer shows this under-coverage: the in-sample ATE on `unequal_share` covers 0.922 to
0.936 at 6 to 8 clusters, and passes there.

Three ATE floors and two arm-mean floors rise. The in-sample and stacked ATE floors were 6 from
[`few-cluster-floor-tmle`](few-cluster-floor-tmle.md) and
[`few-cluster-floor-stacked`](few-cluster-floor-stacked.md). On this study's `unequal_share` law
the in-sample ATE covers 0.886 to 0.904 over every draw at 6 to 8 clusters, so its floor rises to
9. The stacked ATE covers 0.897 to 0.912 there at 6 clusters, where two of its four fits fail, and
at 7 and 8 the IID control of
the five-covariate stacked fit on `unequal_arms` reads a paired-ratio upper end just above 0.80,
so its floor rises to 9 too. The `DRTMLE` ATE floor was 8: at 8 clusters of `equal10_share` the
positive's SE-ratio upper end is 4.93, far above the 1.20 ceiling, on heavy-tailed standard
errors, so it rises to 9. The in-sample and stacked arm means were 10 from
[`few-cluster-arm-means`](few-cluster-arm-means.md) and rise to 15 on the same laws. The label
keys on the fit, not the law, so each raise applies to every fit of the family.

## The rerun under the clustered arm rule

The record ran again, on the same seeds, after the package gave each clustered arm its own
correction ([clustered arm estimates](../inference.md#clustered-arm-estimates)). The run before it used
the leverage factor of independent rows on clusters. That factor made the intervals too wide: 62
keys read a floor above the package's entry, because an IID control cannot show its failure beside
an over-wide positive. The numbers of this section were read before the log-ratio projections were
[replaced](#the-replaced-log-ratio-projections).

| reading | run before | this run |
| --- | --- | --- |
| red cells, of 45,360 gated | 11,121 | 6,381 |
| red positives, of 22,680 | 1,149 | 1,323 |
| keys whose floor lies above the package's entry at the time | 62 | 4 |
| the primary's 10-cluster ATT: coverage | 0.981 | 0.959 |
| the primary's 10-cluster ATT: SE ratio | 1.78 | 1.02 |

The narrower interval turns some positives red at the lowest counts. All of them lie below their
key's entry. From the entry up, every one of the 9,294 positives passes. Their coverage is 0.910 to
0.986, with 0.948 the median, and the lowest values are fold-evaluated learned-rule means and
contrasts at 30 and 39 clusters. For the ATE it is 0.923 to 0.966 up to 10 clusters.

**Four entries rise.** All are of `DRTMLE` with a declared mechanism: `par` and `rr` from 9 to 10, `arms3_mean`
from 10 to 15 and `stratum_arm_mean` from 15 to 20. Their positives pass at the old entries, with
coverage 0.931 to 0.980. There the SE-ratio upper end of a positive on an unequal law is 1.20 to
1.24, just above the ceiling of 1.20, so the IID control beside it cannot be read, and the declared
rule moves the floor to the next count.

**Many keys read lower.** For example, the in-sample ATE reads 6 and the in-sample and stacked arm means
read 10. The package keeps the higher entries of the first run. So some estimates that carry the
experimental label pass here.

At and above the entries, the only red cells are IID controls on a law that does not license the
first control clause for the estimate ([the declared route](#the-declared-route)).

## The replaced log-ratio projections

X392 changed the [interval derivative of a log-ratio
projection](../conditional-effects.md#known-assignment-probabilities-for-log-ratios) when the assignment
probabilities are known. That variance decides a floor of this study, so all 63 draw keys of the
projection ran again at commit `42b7b1aa`, on the same seeds and 8,000 draws. They hold the in-sample and
stacked fits, with the mechanism declared and estimated. Every other row is the earlier run's, and the
manifest records both sources. In the earlier run no positive of the projection was red.

<!-- generated: replacement -->
| log-ratio projections in the partial rerun | in-sample fit | stacked fit |
| --- | --- | --- |
| cells whose interval fails | 17 of 252 | 31 of 252 |
| of these, at 6 clusters | 11 | 16 |
| of these, at 7 clusters | 4 | 9 |
| of these, at 8 clusters | 2 | 4 |
| of these, at 9 clusters | 0 | 2 |
| of these, for the slope | 16 | 26 |
| coverage of the failing cells, over all draws | 0.777 to 0.907 | 0.648 to 0.906 |
| coverage of the failing cells, over shown intervals | 0.951 to 0.988 | 0.956 to 0.995 |
| share of draws they withhold | 0.053 to 0.196 | 0.053 to 0.335 |
| clusters from which the interval is not experimental | 9 | 10 |
| lowest 99% coverage limit from there up | 0.905 | 0.918 |
| largest share withheld from there up | 0.040 | 0.056 |
| mean coverage of the slope, known probabilities, 9 clusters | 0.943 | 0.943 |
| mean coverage of the slope, known probabilities, 10 clusters | 0.950 | 0.950 |
| mean coverage of the slope, known probabilities, 15 clusters | 0.952 | 0.953 |

| 400 fresh draws of each design with a failing cell | known probabilities | estimated |
| --- | --- | --- |
| estimates shared before and after X392 | 25,600 | 25,594 |
| intervals shown, code of the earlier run | 25,476 | 25,470 |
| intervals shown, before X392 | 24,290 | 23,726 |
| intervals shown, with X392 | 24,271 | 23,726 |
| withheld by X392 | 84 | 0 |
| shown again by X392 | 65 | 0 |
| intervals that cover, code of the earlier run | 24,542 | 24,651 |
| intervals that cover, before X392 | 23,680 | 23,240 |
| intervals that cover, with X392 | 23,586 | 23,240 |

The entries are 9 in sample and 10 for the stacked fit.
Every positive from its entry up passes.
<!-- /generated -->

**Why cells fail.** All fail coverage over all draws. Withheld intervals and failed fits count
as misses. Shown-only coverage omits both.

**Fresh comparisons.** On each design we paired versions by draw. All three lost the same
three stacked fits with estimated probabilities (six coefficients). Before and after X392 the
remaining estimates with estimated probabilities matched exactly in point, SE, status and
both endpoints where shown. With known probabilities X392 lost 84 intervals and regained 65.

All intervals lost since the earlier run carry the same status. It cannot distinguish
[few deciding clusters](../inference.md#leverage-of-a-projection-coefficient) from
[one outcome value](../inference.md#rows-of-one-outcome-value). See
[`reading.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/diagnostics/x392_withheld_intervals/reading.csv)
for the counts by design.

One more fit was lost, at 6 clusters: no unit of the untreated arm has an event, and the fit cannot form
the variance.

## Screened on the later code

Six later changes move the coefficients, the learned rules and the `DRTMLE` fits of this study. Every
such fit with a cell at or above its floor was therefore fitted again on the later code, on the first
200 committed draws or more: 487 fits with 1,719 cells. The log-ratio projections were part of the screen.
They [ran again](#the-replaced-log-ratio-projections) later, and the other 1,411 cells still rest on it. The `TMLE` fits ran before X337, which
moves them by about 0.0001 standard errors on average, and the `DRTMLE` fits ran after it. The
largest such move is in the log-ratio projections at 9 and 10 clusters: up to 0.006 standard errors in
the estimate, and up to 1.6 percent in the standard error. Apart from that shift, the other estimates
give the recorded numbers.

This is a screen, and not a new run of the study's gates. It asks whether the later code gives a reason
to believe that a recorded pass is false:

- **Coverage.** The recorded lower limit, less the net share of paired draws that lose their hit, is
  at least 0.90, or the lower limit of the new draws alone is. A withheld interval is a miss.
- **Width.** The recorded SE-ratio limit, scaled by the change of the mean standard error and of the
  spread of the estimates, stays within 1.20, or the limit of the new draws alone does.
- **The last change.** X343 withholds intervals and moves no estimate, so it was read apart: 385
  coefficient fits ran again with it, on their first 200 draws. 38 of 215,600 draws lose their
  hit, at most three of 200 in a cell. Without the replaced log-ratio projections it is 8 of 154,000. That share comes off the coverage limit on which the cell stands.
- **First control clause.** The IID control of a licensed law still fails where it has to.

A fit with a cell that did not pass on a few hundred draws was read on more. 92 cells have all 8,000
draws, and each of them passes the study's own coverage, bias and width rules. The lowest coverage among
them is 0.921. All 1,719 cells pass the screen, and the largest withheld share is 0.047.

Most `DRTMLE` cells have 200 draws, because one fit costs one to two seconds. That many cannot
show a small change in the coverage of one cell. The counts over all cells describe the change, and
decide no cell, because the cells share draws:

| estimates | cells | paired draws | hits lost | hits gained |
| --- | --- | --- | --- | --- |
| coefficients of a `TMLE` | 1,036 | 103,600 | 124 | 739 |
| learned rules | 32 | 3,200 | 0 | 98 |
| `DRTMLE` | 651 | 84,100 | 113 | 132 |

The table of the screen is
[`reading.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/diagnostics/x313_later_code/reading.csv),
and `tests/diagnostics/x313_later_code/run.py` writes it.

No cell below its floor was screened. More intervals are withheld at lower counts, so a recorded
pass there describes the earlier interval. Those counts carry the experimental label.

### The corrected DR-TMLE projection

X359 replaced the alternation of a `DRTMLE` projection with declared probabilities. The study fits it
on seven laws, with two coefficients each. A second screen fitted the code before and after the change
on the same committed draws, 400 at 20 clusters and 200 at 30 and 39, and added the paired change to
the reading above. Here every estimate moves, so the screen also reads the bias rule at each size.

One of the 42 cells missed the width rule on 200 draws, with a limit of 1.28 against 1.20. As
declared before the screen, its law and count were extended to 2,000 draws on both versions, where the
limit reads 1.10. All 42 cells then pass. The smallest coverage limit is 0.901 against 0.90, on 200
draws, the largest bias limit 0.183 standard deviations against 0.25, and the largest width limit 1.18
against 1.20. Two hundred draws cannot show a small change in the coverage of one cell. The table is
[`reading.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/diagnostics/x359_projection/reading.csv),
and `tests/diagnostics/x359_projection/run.py` writes it.

## What was fitted

The laws are binary-outcome laws with an equal-size and an unequal-size version of each role:
the ATE and arm-mean laws of part (k), share laws for the regime, learned-rule and three-arm
kinds, strata laws, laws that randomize half of the rows within each cluster, and dose laws for the shift kinds. Each kind is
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
They are also measured for one setup alone: the default guard, foldwise linear and logistic reduced
regressions, and the fold count of the study. Of these the label checks only that the reductions are foldwise.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 clusters of size uniform on 2 to 18, the size in the outcome, on the share law, whose cluster latent moves the treated arm's outcome against the untreated arm's, a stacked TMLE with the propensity estimated and grouped folds, the shipped report (a withheld interval counts as a miss) | `att` | average effect on the treated | `cleverly` | 0.0131 to 0.0419 | 0.9593 | 1.0183 | pass |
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
| `few_cluster_reference` | `drtmle_known/arm_mean` | key | every `arm_mean` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (kept, shipped 15); 16 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/arms3_contrast` | key | every `arms3_contrast` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 10 (raised: 10); 8 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/arms3_mean` | key | every `arms3_mean` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 15 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/arms3_or` | key | every `arms3_or` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 10 (raised: 10); 9 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/arms3_rr` | key | every `arms3_rr` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 10 (raised: 10); 9 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/ate` | key | every `ate` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 9 (raised: 9, shipped 8); 2 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/cate_projection` | key | every `cate_projection` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 20 (raised: 20); 61 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/ey_obs` | key | every `ey_obs` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); 17 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/or` | key | every `or` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 3 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/paf` | key | every `paf` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 10 (raised: 10); 7 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/par` | key | every `par` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 10 (raised: 10); 6 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/rr` | key | every `rr` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 10 (raised: 10); 7 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/stratum_arm_mean` | key | every `stratum_arm_mean` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 20 (raised: 20); 31 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/stratum_ate` | key | every `stratum_ate` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 15 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/stratum_ey_obs` | key | every `stratum_ey_obs` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 10 (raised: 10); 21 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/stratum_or` | key | every `stratum_or` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 15 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/stratum_paf` | key | every `stratum_paf` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 15 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/stratum_par` | key | every `stratum_par` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 15 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `drtmle_known/stratum_rr` | key | every `stratum_rr` cell of the `drtmle_cross_fitted_known_mechanism` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 14 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/arm_mean` | key | every `arm_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept, shipped 8); 14 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/arms3_contrast` | key | every `arms3_contrast` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/arms3_mean` | key | every `arms3_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); 14 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/atc` | key | every `atc` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/ate` | key | every `ate` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept, shipped 8); no red cell | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/att` | key | every `att` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/ey_obs` | key | every `ey_obs` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); 28 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/ipsi_contrast` | key | every `ipsi_contrast` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/ipsi_mean` | key | every `ipsi_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 106 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/known_regime_mean` | key | every `known_regime_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 9 (raised: 9); 5 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/learned_rule_contrast_natural` | key | every `learned_rule_contrast_natural` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 39 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/learned_rule_contrast_static` | key | every `learned_rule_contrast_static` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 30 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/learned_rule_mean` | key | every `learned_rule_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 39 (raised: 39); 47 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/natural_course_mean` | key | every `natural_course_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/paf` | key | every `paf` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 30 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/par` | key | every `par` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); 3 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/regime_contrast` | key | every `regime_contrast` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); 64 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/regime_mean` | key | every `regime_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 20 (raised: 20); 199 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/shift_contrast` | key | every `shift_contrast` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); 10 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/shift_mean` | key | every `shift_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/tilt_contrast` | key | every `tilt_contrast` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 10 (raised: 10); 7 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_fold_evaluated/tilt_mean` | key | every `tilt_mean` cell of the `tmle_fold_evaluated` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 41 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/arm_mean` | key | every `arm_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 10 (kept, shipped 10); 18 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/arms3_contrast` | key | every `arms3_contrast` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 7 (raised: 7); 2 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/arms3_mean` | key | every `arms3_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 9 (raised: 9); 30 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/arms3_or` | key | every `arms3_or` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/arms3_rr` | key | every `arms3_rr` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/atc` | key | every `atc` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 7 (raised: 7); 1 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/ate` | key | every `ate` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept, shipped 6); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/att` | key | every `att` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/cate_projection` | key | every `cate_projection` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 20 (raised: 20); 140 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/ey_obs` | key | every `ey_obs` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); 46 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/ipsi_contrast` | key | every `ipsi_contrast` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/ipsi_mean` | key | every `ipsi_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 156 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/known_regime_mean` | key | every `known_regime_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/learned_rule_contrast_natural` | key | every `learned_rule_contrast_natural` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 146 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/learned_rule_contrast_static` | key | every `learned_rule_contrast_static` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 126 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/learned_rule_mean` | key | every `learned_rule_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 123 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/log_crr_projection` | key | every `log_crr_projection` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 9 (raised: 9); 151 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/msm_identity` | key | every `msm_identity` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 351 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/msm_log` | key | every `msm_log` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 20 (raised: 20); 325 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/msm_logit` | key | every `msm_logit` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 283 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/natural_course_mean` | key | every `natural_course_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); 10 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/or` | key | every `or` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/paf` | key | every `paf` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/par` | key | every `par` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/regime_contrast` | key | every `regime_contrast` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 168 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/regime_mean` | key | every `regime_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 20 (raised: 20); 495 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/rr` | key | every `rr` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/shift_contrast` | key | every `shift_contrast` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 20 (raised: 20); 28 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/shift_mean` | key | every `shift_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_arm_mean` | key | every `stratum_arm_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 46 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_atc` | key | every `stratum_atc` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (raised: 8); 12 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_ate` | key | every `stratum_ate` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (raised: 8); 6 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_att` | key | every `stratum_att` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 9 (raised: 9); 13 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_ey_obs` | key | every `stratum_ey_obs` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 7 (raised: 7); 56 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_or` | key | every `stratum_or` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_paf` | key | every `stratum_paf` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_par` | key | every `stratum_par` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/stratum_rr` | key | every `stratum_rr` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_in_sample/tilt_contrast` | key | every `tilt_contrast` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 10 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_in_sample/tilt_mean` | key | every `tilt_mean` cell of the `tmle_in_sample` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 76 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/arm_mean` | key | every `arm_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 10 (kept, shipped 10); 32 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/arms3_contrast` | key | every `arms3_contrast` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 7 (raised: 7); 4 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/arms3_mean` | key | every `arms3_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 10 (raised: 10); 39 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/arms3_or` | key | every `arms3_or` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 7 (raised: 7); 4 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/arms3_rr` | key | every `arms3_rr` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 7 (raised: 7); 4 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/atc` | key | every `atc` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (raised: 8); 9 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/ate` | key | every `ate` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (raised: 8, shipped 6); 6 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/att` | key | every `att` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (raised: 8); 13 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/cate_projection` | key | every `cate_projection` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 20 (raised: 20); 128 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/ey_obs` | key | every `ey_obs` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 9 (raised: 9); 62 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/ipsi_contrast` | key | every `ipsi_contrast` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 6 (kept); no red cell | reported |
| `few_cluster_reference` | `tmle_stacked/ipsi_mean` | key | every `ipsi_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 158 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/known_regime_mean` | key | every `known_regime_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 7 (raised: 7); 3 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/learned_rule_contrast_natural` | key | every `learned_rule_contrast_natural` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 94 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/learned_rule_contrast_static` | key | every `learned_rule_contrast_static` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 40 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/learned_rule_mean` | key | every `learned_rule_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 39 (raised: 39); 84 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/log_crr_projection` | key | every `log_crr_projection` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 10 (raised: 10); 172 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/msm_identity` | key | every `msm_identity` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 30 (raised: 30); 306 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/msm_log` | key | every `msm_log` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 330 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/msm_logit` | key | every `msm_logit` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 279 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/natural_course_mean` | key | every `natural_course_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (raised: 8); 10 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/or` | key | every `or` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (raised: 8); 7 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/paf` | key | every `paf` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (raised: 8); 6 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/par` | key | every `par` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (raised: 8); 6 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/regime_contrast` | key | every `regime_contrast` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (raised: 8); 165 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/regime_mean` | key | every `regime_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 20 (raised: 20); 456 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/rr` | key | every `rr` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (raised: 8); 7 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/shift_contrast` | key | every `shift_contrast` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 9 (raised: 9); 20 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/shift_mean` | key | every `shift_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 7 (raised: 7); 1 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_arm_mean` | key | every `stratum_arm_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 50 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_atc` | key | every `stratum_atc` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 8 (raised: 8); 14 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_ate` | key | every `stratum_ate` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 7 (raised: 7); 6 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_att` | key | every `stratum_att` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 9 (raised: 9); 14 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_ey_obs` | key | every `stratum_ey_obs` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 10 (raised: 10); 58 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_or` | key | every `stratum_or` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 7 (raised: 7); 4 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_paf` | key | every `stratum_paf` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 7 (raised: 7); 4 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_par` | key | every `stratum_par` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 7 (raised: 7); 4 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/stratum_rr` | key | every `stratum_rr` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 7 (raised: 7); 4 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/tilt_contrast` | key | every `tilt_contrast` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 15 (raised: 15); 12 red cells, each below the floor or an unpowered control | reported |
| `few_cluster_reference` | `tmle_stacked/tilt_mean` | key | every `tilt_mean` cell of the `tmle_stacked` fits on the family's ladder: the shipped interval and its IID control | the key's floor: the smallest count from which every cell at or above it passes G1, G2 and both control clauses | floor 40 (raised: 40); 76 red cells, each below the floor or an unpowered control | reported |
<!-- /generated -->

| clause | rows | what it reads |
| --- | --- | --- |
| coverage floor | `t_reference` | the exact 99% lower end of coverage over every requested draw, a withheld or lost draw a miss, at least 0.90 |
| bias equivalent | `t_reference` | the 99% interval of the bias inside 0.25 empirical SDs |
| paired iid/cluster se ratio under its ceiling | `iid_t_control` | the bootstrap 99% upper end of the paired IID-to-cluster SE ratio below 0.80, gated on the laws that license it for the estimate |
| paired positive se ratio at most the sanity ceiling | `iid_t_control` | the upper end of the positive's shown-only SE ratio at most 1.20 |

## The declared route

`tests/unit/test_few_cluster_point_estimands_record.py` recomputes each key's floor from the
committed summary and failure accounting, and checks that each package entry is the larger of this
floor and the first run's. A new key's
floor is the smallest ladder count, at least its family's contrast floor, from which every count
passes on every law of the key. A key the package shipped before (the ATE and the arm means) keeps
its shipped floor unless a cell at or above it is red, and then rises to the next count from which
every cell passes. A cell whose lost fits exceed 1% of its draws is red in every role. A red IID
control whose only failing condition is the first clause, on a law that does not license that
clause for the estimate, reads `control unpowered by law` and moves no floor.

**The reference.** Each estimate uses its own degrees of freedom. When either rounded
[effective count](../inference.md#clusters) is below 40, use $\max(K_{df}-2,1)$, otherwise infinity
(normal). Fold-evaluated fits cap this at $J-V$ for $J$ contributing clusters and $V$ folds.
Thus ten equal masses give eight degrees of freedom, or five with five-fold evaluation, before
a further cap at $d$ if the estimate's deciding count $d+1$ rounds below 40.

**Licensing of the first clause.** The bootstrap 99% upper bound on the paired IID-to-cluster
SE ratio must be below 0.80. A law licenses this clause for an estimate when the pilot ratio
is at most 0.70 at every pilot count.

Every key needs a licensed law of each size
type. Six keys reached one by raising the law's cluster latent one or two declared steps, and
those step-law cells join the run for that key only. For 12 keys no step licensed one size type
(`terminal`): `DRTMLE` `stratum_ate`, `stratum_paf`, `stratum_par` and `stratum_ey_obs`;
`shift_contrast` and `learned_rule_contrast_natural` in each `TMLE` family; and `stratum_ey_obs`
in the in-sample and stacked families. On those keys the first clause is reported on that size
type, and the floor rests on the positives and the second clause. Working-model and projection
slopes and the three-arm middle arm license no law at all, structurally: they carry almost no
cluster dependence, so their IID control has nothing to detect.

## Heavy-tailed standard errors

In 1,446 cells the positive arm's standard error has a sample kurtosis above 20: near-singular
fits, most of them at 6 to 10 clusters, give rare SEs far above the mean. There neither the bootstrap nor the
delta method holds the level of the SE-ratio intervals, so the control-clause readings of those
cells are unreliable. The rule is unchanged for them. Every such cell that is red lies below its
key's shipped floor, or is an IID control that its law cannot make fail.

## Reported readings

These readings carry no verdict.

- 4,830 failure records: 2,864 lost fits, and 1,966 fits that did not report one estimate. They are a GLM with a singular information matrix or a fitted probability at
  separation (2,739), a fit without the attributable fraction (1,966, every one fold-evaluated), a GLM that did not converge (21), and folds with one outcome class or too
  few clusters of an arm (103), and one [log-ratio projection](#the-replaced-log-ratio-projections)
  without a variance (1). Of
  the fits that were not replaced, the run before lost the same number in each draw key. 525 arm cells of 429 estimates failed their failure
  accounting (134 over the bound, the rest on their complete-case or worst-case verdict). Each reads red
  and lies below its key's shipped floor.
- The fits took 1,228 CPU-hours across 120 shards, and the replacement another 26.
- In the primary, one of the 3,000 draws (replicate 1241) has an arm with one outcome value, so
  the package withholds its interval. That draw is published as the interval at the point and
  counts as a miss in the primary's coverage of 0.959. No primary fit was lost.
- The committed record holds the summary of every cell, the additive moments of each cell's
  errors and standard errors, and the per-draw rows of replicates 0 to 99 only. The fast suite
  recomputes coverage and bias from the moments and checks the bootstrap ratio ends against the
  delta method. On 144 log and logit working-model coefficients at 6 to 10 clusters and one `DRTMLE`
  arm-mean control, the two ends differ by more than 0.005; each lies below its key's floor and
  reads the same verdict both ways.

## Red-cell route

The study is registered under `reporting`. The red-cell readings and the route were declared
before the run. The [red-cell ledger](red-cells.md) holds the study by key: each key with a red
cell, with its count, and `X54-estimand-floor` owns every one.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 3000 | primary replications |
| `n` | 100 | nominal rows per primary replication, 10 clusters of 2 to 18 rows |
| `independent_tests_passed` | 1 | truth tests passing |
| `independent_tests_total` | 1 | truth tests reported |
| `property_cells_passed` | 38928 | gated property cells passing |
| `property_cells_total` | 45360 | gated property cells reported |
| `max_standardized_bias` | 0.0896 | largest primary standardized bias |
| `min_coverage` | 0.9593 | lowest primary coverage |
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
- **Kept floors.** Many entries are the first run's and lie above this record's reading. They are
  conservative ([the rerun](#the-rerun-under-the-clustered-arm-rule)).

## Scope of the checks

The study declared the mechanism and used pooled targeting with up to five folds, 100 iterations
and tolerance 1e-10. It did not use strata or simultaneous bands.

# The clustered interval floors of the longitudinal working models

**Recorded before** the leverage correction (X319) and the outcome floor (X337).
The [recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the run. The leverage correction changes standard errors and degrees of freedom.
That change moves no estimate. An interval that [fewer than three clusters
decide](../inference.md#leverage-of-a-projection-coefficient) is now withheld, which this study
counts as a miss, so some low counts no longer pass. 65 entries are therefore [raised above their
measured floor](#entries-raised-after-the-run). Those raises come from refits on the shipped code,
separately from the declared run. The verdicts describe the original calculation. Every other
figure here is the declared run's.

The run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor) that
targeting resolves from the outcome (X337), which moves estimates. The first 10 committed draws of
each design at 8 clusters, and of the two continuous designs at 6, 8, 12, 20 and 39 clusters, were
fitted at both versions. At or above the shipped entries 5 percent of 13,700 estimates move, by at
most 0.002 standard errors, and no sampled interval changes whether it covers. Below them the moves
are larger, up to 2.4 standard errors.

This study sets the clustered interval floor of the coefficients that a longitudinal `LTMLE` fit
reports under `msm=`, on each of 30 panel designs and for the identity, log and logit links. A floor
is the smallest cluster count from which an estimate's interval carries no few-cluster label. This
is part (l) of X54, study S-l3.

The laws, the mechanisms, the cluster counts and the pass rule are those of S-l2, [the clustered
interval floors of the longitudinal designs](few-cluster-longitudinal-designs.md), which measures
the plan means and contrasts. This page says what differs and what was read.

The study counts clusters. A fit compares its rounded effective number of clusters with the floor.
The run's reference was $t$ on $\max(K_{df}-2, 1)$ degrees of freedom, which is $J-2$ for equal
clusters, and normal when both rounded effective counts reach 40. With unequal clusters the
effective number is smaller, so a fit can need more clusters than the floor ([few
clusters](../inference.md#few-clusters)).

No comparator has been run. R `ltmle` evidence for these designs is pending, so nothing on this page
is comparator-backed. The publication policy is `reporting`. The floors are the working-model
entries of `LONGITUDINAL_ESTIMAND_FLOORS`, and
`tests/unit/test_few_cluster_longitudinal_committed_record.py` recomputes them from the committed
record.

| part | what it is | status |
| --- | --- | --- |
| primary | cross-fitted `LTMLE` with the declared mechanism and the identity link at 10 clusters of 40 rows on `k2_l2_censored_end`, 8,000 replications: the coefficient of the treated share of the nodes | the [accuracy table](#accuracy-against-known-truth) |
| property family `few_cluster_reference` | 180 keys (fit family, design, link), read at 1,000 to 8,000 draws per configuration: each coefficient's shipped interval and its IID control | the [key table](#theory-properties); the cells are in `properties.csv` |
| comparator runs | none | pending |

## Floors awaiting verification

An interval withheld because a treatment level has a constant outcome counts
as a miss in this study. Until a complete eligible run replaces each affected
entry, the package uses 40 clusters and records “floor not verified for this
version”. This changes the support label below the floor. It does not change
the estimate or shorten an interval. A measured failure at 40 has no such mark.

For these entries the table gives the floor the package uses. The `floor` column in
`tests/canonical/few_cluster_longitudinal_msm/point-floors.csv` keeps the values
the run measured.

The planned runs reuse earlier draws. Earlier results and stopping times
influenced the queue. The fits, pilot decisions and stopping times may change.
Freezing the queue limits discretion. It gives no independent confirmation
and the original error rates do not carry over.

## The floors

A design's name gives its nodes, levels, censoring and outcome: `k2_l3_censored_end` has two nodes
of three levels, realized censoring and an end-of-study outcome, and `lc` marks a continuous dose.
One entry covers every coefficient of a model with that link. An entry of 40 means that no count
below 40 passed from there on, or that the entry has a direct or [inherited](#entries-above-the-measured-floor)
default awaiting verification. The coefficients then read `experimental` below 40 clusters. 65 of the entries
are [raised above the measured floor](#entries-raised-after-the-run), 14 of them to 40.

[Floors of `LTMLE` estimates](../inference.md#floors-of-ltmle-estimates) says which models, plans
and weights the entries cover. A floor decides only the few-cluster label. The estimate's support
label also needs a study of that kind of fit, and most of these fits have none.

### In-sample `LTMLE`

| design | `msm_identity` | `msm_log` | `msm_logit` |
| --- | --- | --- | --- |
| `k1_l2_none_end` | 40 | 40 | 40 |
| `k1_l2_censored_end` | 40 | 40 | 40 |
| `k1_l3_none_end` | 40 | 40 | 40 |
| `k1_l3_censored_end` | 40 | 40 | 40 |
| `k2_l2_none_end` | 40 | 40 | 40 |
| `k2_l2_censored_end` | 40 | 40 | 40 |
| `k2_l3_none_end` | 40 | 40 | 40 |
| `k2_l3_censored_end` | 40 | 40 | 40 |
| `k3_l2_none_end` | 40 | 40 | 40 |
| `k3_l2_censored_end` | 40 | 40 | 40 |
| `k3_l3_none_end` | 40 | 40 | 40 |
| `k3_l3_censored_end` | 40 | 40 | 40 |
| `k2_l2_none_survival` | 40 | 40 | 40 |
| `k2_l2_censored_survival` | 40 | 40 | 40 |
| `k2_l3_none_survival` | 40 | 40 | 40 |
| `k2_l3_censored_survival` | 40 | 40 | 40 |
| `k3_l2_none_survival` | 40 | 40 | 40 |
| `k3_l2_censored_survival` | 40 | 40 | 40 |
| `k3_l3_none_survival` | 40 | 40 | 40 |
| `k3_l3_censored_survival` | 40 | 40 | 40 |
| `k2_l2_none_competing` | 40 | 40 | 40 |
| `k2_l2_censored_competing` | 40 | 40 | 40 |
| `k2_l3_none_competing` | 40 | 40 | 40 |
| `k2_l3_censored_competing` | 40 | 40 | 40 |
| `k3_l2_none_competing` | 40 | 40 | 40 |
| `k3_l2_censored_competing` | 40 | 40 | 40 |
| `k3_l3_none_competing` | 40 | 40 | 40 |
| `k3_l3_censored_competing` | 40 | 40 | 40 |
| `k1_lc_none_end` | 40 | 7 | 7 |
| `k2_lc_censored_end` | 40 | 8 | 8 |

### Cross-fitted `LTMLE`

| design | `msm_identity` | `msm_log` | `msm_logit` |
| --- | --- | --- | --- |
| `k1_l2_none_end` | 40 | 40 | 40 |
| `k1_l2_censored_end` | 40 | 40 | 40 |
| `k1_l3_none_end` | 40 | 40 | 40 |
| `k1_l3_censored_end` | 40 | 40 | 40 |
| `k2_l2_none_end` | 40 | 40 | 40 |
| `k2_l2_censored_end` | 40 | 40 | 40 |
| `k2_l3_none_end` | 40 | 40 | 40 |
| `k2_l3_censored_end` | 40 | 40 | 40 |
| `k3_l2_none_end` | 40 | 40 | 40 |
| `k3_l2_censored_end` | 40 | 40 | 40 |
| `k3_l3_none_end` | 40 | 40 | 40 |
| `k3_l3_censored_end` | 40 | 40 | 40 |
| `k2_l2_none_survival` | 40 | 40 | 40 |
| `k2_l2_censored_survival` | 40 | 40 | 40 |
| `k2_l3_none_survival` | 40 | 40 | 40 |
| `k2_l3_censored_survival` | 40 | 40 | 40 |
| `k3_l2_none_survival` | 40 | 40 | 40 |
| `k3_l2_censored_survival` | 40 | 40 | 40 |
| `k3_l3_none_survival` | 40 | 40 | 40 |
| `k3_l3_censored_survival` | 40 | 40 | 40 |
| `k2_l2_none_competing` | 40 | 40 | 40 |
| `k2_l2_censored_competing` | 40 | 40 | 40 |
| `k2_l3_none_competing` | 40 | 40 | 40 |
| `k2_l3_censored_competing` | 40 | 40 | 40 |
| `k3_l2_none_competing` | 40 | 40 | 40 |
| `k3_l2_censored_competing` | 40 | 40 | 40 |
| `k3_l3_none_competing` | 40 | 40 | 40 |
| `k3_l3_censored_competing` | 40 | 40 | 40 |
| `k1_lc_none_end` | 40 | 8 | 7 |
| `k2_lc_censored_end` | 40 | 15 | 12 |

### Entries above the measured floor

Of the 94 categorical working-model entries previously below 40, 34 already
inherited an unverified floor. The other 60 receive the same mark directly.
An identity link inherits the largest final mean or contrast floor. On one
binary node, each link also inherits the never-mean minimum.


The study read one working model. Under the identity link, a
model with one coefficient per plan reports the plan means and their differences themselves, with
nearly the same standard errors. An identity entry is therefore at least the largest entry of the
design's plan means and contrasts. Most of those entries ship at 40, [not verified for this
version](few-cluster-longitudinal-designs.md#entries-not-verified-for-this-version), and the identity
entry of their designs is then 40 too. So are the other two links of `k1_l2_none_end`
cross-fitted, by the rule for one binary node below. These coefficients take
`"unmeasured_estimand_plugin"` below 40 clusters. The table at the end of this section shows what the
measured entries raise by themselves. On one binary node the intercept of
the measured model is the mean under never on the link's scale. In sample
[`few-cluster-arm-means`](few-cluster-arm-means.md) read that mean red at 11 clusters, on a law that
this study did not run, so all three links read at least its entry of 12.

With one coefficient per plan, the intervals also agree when the clusters follow the plans alike.
When few clusters follow a plan, the plan's own interval counts those clusters. The coefficient's
counts the [clusters that decide it](../inference.md#leverage-of-a-projection-coefficient), which
can be more, so its interval is narrower. The coefficient then takes a few-cluster label ([what the
entries cover](#what-was-fitted)).

| fit | design | kind | measured here | raised to at least |
| --- | --- | --- | --- | --- |
| in-sample | `k1_l2_none_end` | `msm_identity` | 6 | 12 |
| in-sample | `k1_l2_none_end` | `msm_log` | 6 | 12 |
| in-sample | `k1_l2_none_end` | `msm_logit` | 6 | 12 |
| in-sample | `k2_l3_censored_end` | `msm_identity` | 30 | 39 |
| cross-fitted | `k2_l3_none_end` | `msm_identity` | 19 | 20 |
| cross-fitted | `k2_l3_censored_end` | `msm_identity` | 20 | 30 |
| cross-fitted | `k3_l2_censored_end` | `msm_identity` | 15 | 17 |

### Entries raised after the run

The shipped code withholds the interval of a coefficient that fewer than three clusters decide. The
run counted that interval by its coverage. The other changes are small: on the refitted draws the
standard error grows by 0.4% at the median.

The rule was fixed before the refits were read. At each key's floor and the counts just above it, 15
to 30 committed draws of every cell were refitted on the shipped code. A count where no interval was
newly withheld keeps the run's verdict. A count with one was refitted on 100 draws of every cell,
and passes only when each cell passes both tests:

- The run's lower coverage bound, plus the mean change in coverage, less 2.33 of that change's
  standard errors, is at least 0.90. A withheld interval counts as a miss.
- The run's upper bound of the standard-error ratio, times the median change in the standard error,
  is at most 1.20, for a cell that met that limit in the run.

When the last count read failed, two more were read. The entry is the smallest count from which
every later count that was read passes. A cell near its limit fails, so a raise can be larger than a
full run would give. These are entries of the package, and not verdicts of the study. The record and
its measured floors do not change. Each cell reads "measured to entry":

| fit | design | `msm_identity` | `msm_log` | `msm_logit` |
| --- | --- | --- | --- | --- |
| in-sample | `k1_l3_none_end` | 6 to 8 | 6 to 8 | 6 to 8 |
| in-sample | `k1_l3_censored_end` | 6 to 9 | 6 to 9 | 6 to 9 |
| in-sample | `k2_l2_none_end` | 6 to 8 | 6 to 8 | 6 to 8 |
| in-sample | `k2_l2_censored_end` | 6 to 14 | 6 to 13 | 6 to 14 |
| in-sample | `k2_l3_none_end` | 30 to 40 | 30 to 40 | 11 to 40 |
| in-sample | `k2_l3_censored_end` | 30 to 39 | 30 to 39 | 20 to 40 |
| in-sample | `k3_l2_none_end` |  |  | 9 to 17 |
| in-sample | `k3_l2_censored_end` |  | 19 to 20 | 14 to 39 |
| in-sample | `k1_lc_none_end` | 6 to 7 |  | 6 to 7 |
| in-sample | `k2_lc_censored_end` | 6 to 8 | 6 to 8 | 6 to 8 |
| cross-fitted | `k1_l2_none_end` | 5 to 8 | 5 to 8 | 6 to 8 |
| cross-fitted | `k1_l2_censored_end` | 5 to 10 | 5 to 7 | 6 to 8 |
| cross-fitted | `k1_l3_none_end` | 5 to 11 | 5 to 11 | 5 to 11 |
| cross-fitted | `k1_l3_censored_end` | 5 to 14 | 5 to 16 | 5 to 9 |
| cross-fitted | `k2_l2_none_end` | 5 to 14 | 5 to 14 | 5 to 9 |
| cross-fitted | `k2_l2_censored_end` | 5 to 19 | 6 to 15 | 6 to 12 |
| cross-fitted | `k2_l3_none_end` | 19 to 40 | 15 to 40 | 8 to 40 |
| cross-fitted | `k2_l3_censored_end` | 20 to 40 | 16 to 40 | 8 to 40 |
| cross-fitted | `k3_l2_none_end` | 15 to 40 | 10 to 40 | 10 to 40 |
| cross-fitted | `k3_l2_censored_end` | 15 to 39 | 8 to 40 | 13 to 39 |
| cross-fitted | `k2_l2_censored_survival` | 12 to 13 | 12 to 13 | 12 to 13 |
| cross-fitted | `k1_lc_none_end` | 5 to 7 | 6 to 8 | 5 to 7 |
| cross-fitted | `k2_lc_censored_end` | 5 to 13 | 5 to 15 | 5 to 12 |

## Floors set by refused fits

`LTMLE` refuses a `msm=` fit when, for one plan at one horizon, every follower at risk has the same
outcome, for example no event yet. The coefficients are defined over all the plans together, so the
study could not drop the plan and refit the rest. That would estimate other coefficients. The whole
draw is lost, a lost draw counts as a miss, and a cell with more than 1% of its draws lost is red.
The run lost 187,912 fits, 187,492 of them this way. In the others a training fold held no follower
of a plan, or a GLM did not converge.

On 90 of the 96 keys of the survival and competing-risks designs, every red cell that decides the
floor has more than 1% of its fits refused, and no cell with fewer refusals is red at any count that
was decided. **These floors say where the fit starts to run reliably. They do not say that a fit
that runs has a poor interval below them.** The other six keys have a red cell at the deciding count
that lost at most 1%, with a coverage of 0.901 to 0.908 that is not shown to be at least 0.90:

| design | in-sample kinds | cross-fitted kinds |
| --- | --- | --- |
| `k2_l2_none_survival` | `msm_identity`, `msm_log` | `msm_log` |
| `k2_l2_censored_competing` | `msm_identity` | `msm_identity` |
| `k2_l3_none_survival` | `msm_identity` | none |

At the count that decides each of the 90 floors, coverage among the fits that ran is clearly below
0.90 (upper 99% limit) in some cell on only five keys, all in sample at 39 clusters: the three links
of `k3_l3_censored_competing`, `msm_logit` of `k3_l3_censored_survival` and `msm_identity` of
`k3_l3_none_competing`. That reading is descriptive, because the draws that ran are a selected set.
The refused share at 39 clusters goes up to 77% on `k3_l3_censored_competing`, 59% on
`k3_l3_none_competing` and 15% on `k3_l3_censored_survival`. It is 2% to 8.4% on the other designs
that read 40.

No end-of-study floor rests on refusals alone. The closest is the cross-fitted `msm_identity` of
`k2_l2_censored_end`, whose floor of 5 is the family's smallest count. At 4 clusters it has 14 red
coefficients, all with unequal clusters and all read at 3,000 draws. Eight lost 32 fits, fewer than
the 50 that make a cell red there, and are red for their coverage, 0.861 to 0.879. It is short
because the fits with fewer than 3 effective clusters show no interval. The other six lost 54 fits.

**Where the floors reach 40.** 60 of the 180 keys have a measured floor of 40, on ten designs: the
six with three nodes of three levels, and the competing-risks designs `k2_l3_none`,
`k2_l3_censored`, `k3_l2_none` and `k3_l2_censored`. The two end-of-study designs among them,
`k3_l3_none_end` and `k3_l3_censored_end`, almost never refuse a fit. There the interval itself
fails: coverage at 39 clusters is 0.76 to 0.89 in the red cells.

**Bias of a log or logit coefficient.** On 10 keys the cell that decides the floor fails the bias
test and not coverage, which is 0.937 to 0.976 there. All are end-of-study designs, eight with the
logit link and two the log link of `k1_lc_none_end`. Two more, the cross-fitted `msm_log` of
`k2_l2_censored_end` and `msm_logit` of `k2_l3_none_end`, have only a standard error that is too
wide or, on the first, too close to the IID one. The estimator targets the working model through a
nonlinear link, so its error on the coefficient's scale has a mean of order $1/J$.

## What was fitted

The laws are in `tests/studies/clustered_panel_laws.py`, on this study's own seeds. The clusters,
size laws, cluster counts, folds, learners and truncation settings are
[S-l2's](few-cluster-longitudinal-designs.md#what-was-fitted). Each draw is fitted once per family,
mechanism and link, in sample from 6 clusters and cross-fitted from 4, at every count to 20 and at
30 and 39. A floor passes only when both mechanisms and both size laws pass, for every coefficient.

**Working models.** On a categorical design the terms are

$$
m\{E(Y^d_t \mid W)\} = \beta_0 + \beta_1 s_d + \beta_2 r_d + \beta_3 q_d + \beta_4 W_1 s_d \; (+\, \beta_5 t),
$$

where $m$ is the link, $s_d$ is the mean treatment level of a static plan over its nodes as a share
of the top level, $r_d$ marks the rule, $q_d$ marks the stochastic plan, and the horizon term is on
the curve designs only. The plans are never, always, the static plan between them where one exists,
the known rule that works with the treatment mechanism, and one stochastic plan. The continuous
designs read the natural course and shifts of 0.5 and -0.5, with the terms $1, \delta, \delta^2,
W_1, W_1\delta$. A competing-risks design reports the coefficients of each cause.

**Truth.** The population coefficients solve the working model's normal equations with $E(Y^d_t \mid
W)$ from the exact truths of S-l2, in closed form for the identity link and by Newton steps for the
others.

**What the entries cover.** Every plan and row had the same projection weight, so a model with
unequal weights reads 40. So does a model with another number of terms, or with a plan outside the
measured range. A known rule or stochastic plan must be followed at least as often as the bound of
its design in `MEASURED_MODEL_PLANS`, and the bounds come from this study's own pilot, or from
S-l2's where that is stricter. At each count the bound's reading is the 5th percentile of the follow
share, and the bound is the largest over the counts. So the study's own model can read 40 on a draw
whose follow share is low. In 12 further draws of each design, in sample with the identity link and
estimated mechanisms, that happened on about two fits in five at 6 to 12 clusters and on fewer than
one in ten at 39.

The study's covariates vary within clusters. A term that varies only between clusters, such as the
size of a site, has a coefficient learned from one point per cluster, so a model with such a term
reads 40. In a diagnostic of 1,200 draws of `k2_l2_none_end` at 6 clusters, in sample, the two
coefficients of an independent cluster-level covariate showed an interval on 53% and 57% of draws,
and the shown intervals covered 0.91 and 0.94. With a covariate drawn by row they showed one on 95%
and 98% of 800 draws, and covered 0.95 on both.

**Coefficients that few clusters decide.** A cluster's part in a coefficient is the sum of its rows'
squared weights in the least-squares projection. The effective number of parts must be at least 0.75
of the fit's effective clusters. The study's own coefficients stay above that on about 99% of draws.
With fewer than 3 effective parts the interval is withheld. In 800 fits of `k2_l2_none_end` at 10
clusters, cross-fitted, with a subgroup that two clusters hold, that happened to the subgroup's two
coefficients on 96% and 99% of draws. With the subgroup in all ten clusters it happened on 1% of 500
fits, and the shown intervals covered 0.98 and 0.97.

**Plans that few clusters follow.** The study assigned treatment by row. When whole clusters are
treated at the first node, few clusters may follow a plan. On an end-of-study design a coefficient
therefore compares with its entry the effective number of clusters that follow the plans it reads,
as a plan's mean does, and shows no interval below 3. In a diagnostic without that rule, with 3 of 6
clusters treated at the first node, in sample, the interval of an intercept covered 0.78 on 500
fits. On a curve the followers fall with the events, in the study's draws too, so there a
coefficient reads 40 only when they are fewer than 0.4 of the fit's effective clusters.

A coefficient that reads two rules or stochastic plans and no static plan is their contrast. That
contrast has no entry among the [means and contrasts](few-cluster-longitudinal-designs.md), so the
coefficient has none.

## How a cell passes

The four tests, their thresholds, the bound on lost fits, the looks and their exact operating
figures are [S-l2's](few-cluster-longitudinal-designs.md#how-a-cell-passes). Coverage counts a lost
draw and a withheld interval as misses. The table of [pass
probabilities](few-cluster-longitudinal-designs.md#how-a-cell-passes) applies here unchanged,
because both studies read the same critical counts.

The bias test can pass at a bias of exactly 0.25 SD with probability about 0.0054 for normal errors,
not 0.005, because its margin uses the estimated SD. In a replay of the looks with each cell's own
corrected variance, 3 of 32,066 cells turn from fail to pass. Each lies below a higher red of its
key, so no floor moves. 93 cells pass at a neighbouring look, and 6 need a later look than their fit
reached and pass there. With the variance that normal errors give, one cell turns from pass to fail,
the cross-fitted `msm_logit` of `k3_l2_none_end` at 6 clusters, below that key's floor of 10. The
replay left out 420 cells that a second run decided, and each of those fails another test.

A verdict comes from the first look that decides the cell and its figures come from the
configuration's last look, as in [S-l2](few-cluster-longitudinal-designs.md#two-replicate-counts).
Only the verdicts gate.

## Cells without a verdict

A key's floor is the count above its highest red, so a cell at or below a clear red of its key
cannot move the floor. The study did not hold a configuration open for such cells. Of the 91,218
cells, 32,385 have a verdict and 58,833 have none: 58,732 were never read, and 101 were read short
of a verdict. They belong to 135 keys. Lost fits take out every coefficient of a draw at once, so
most counts below a floor on the curve designs were settled in the pilot.

These cells are *not decided*: they are neither a pass nor a red. `property-not-decided.csv` lists
each one with its draws and the red that decided its key, and the [key table](#theory-properties)
counts them.

On `k2_l2_none_survival` the pilot's red at 10 clusters came from refused fits, and passed in the
run. That left 420 cells at 4 to 10 clusters with neither a verdict nor a standing red. A second run
on the same declaration and seeds decided all of them, all red, and the floors of that design are 11
or 12.

## The first control clause

The first clause can pass only where the IID standard error is well below the cluster one
([S-l2](few-cluster-longitudinal-designs.md#the-first-control-clause)). In the pilot, 91 of the 360
combinations of key and size law licensed no coefficient for it. A stronger cluster latent supplied
12 of these. The other 79, on 45 keys, take the terminal rule: on that size law the clause is
reported and moves no floor, and the floor rests on the shipped interval's coverage and bias and on
the second clause.

| design | in-sample kinds | cross-fitted kinds |
| --- | --- | --- |
| `k2_l3_none_end` | `msm_identity` (equal sizes only), `msm_log` (equal sizes only), `msm_logit` (equal sizes only) | `msm_identity`, `msm_log`, `msm_logit` |
| `k2_l3_censored_end` | `msm_identity`, `msm_log`, `msm_logit` | `msm_identity`, `msm_log`, `msm_logit` |
| `k3_l2_none_end` | `msm_identity` (equal sizes only), `msm_log` (equal sizes only), `msm_logit` | `msm_identity`, `msm_log`, `msm_logit` |
| `k3_l2_censored_end` | `msm_identity`, `msm_log`, `msm_logit` | `msm_identity`, `msm_log`, `msm_logit` |
| `k3_l3_none_end` | `msm_identity`, `msm_log`, `msm_logit` | `msm_identity`, `msm_log`, `msm_logit` |
| `k3_l3_censored_end` | `msm_identity`, `msm_log`, `msm_logit` | `msm_identity`, `msm_log`, `msm_logit` |
| `k3_l3_none_survival` | none | `msm_identity` (equal sizes only), `msm_logit` (equal sizes only) |
| `k3_l3_censored_survival` | none | `msm_identity`, `msm_log`, `msm_logit` |
| `k2_l3_censored_competing` | none | `msm_identity` (equal sizes only), `msm_log` (equal sizes only), `msm_logit` (equal sizes only) |
| `k3_l3_none_competing` | none | `msm_identity` (equal sizes only) |

## Heavy-tailed standard errors and withheld intervals

`properties.csv` marks 6,074 of the 32,385 decided cells `heavy`, by [S-l2's
rule](few-cluster-longitudinal-designs.md#heavy-tailed-standard-errors). Such a cell could pass only
at 8,000 draws, and the readings of its two control clauses are unreliable. 1,096 of the marked
cells are red, each below its key's floor.

**Clipping in the recorded run.** The run predates the coefficient decision added in December 2026.
It withheld no interval for truncation. The measured floor exclusion still applies. In a diagnostic of 400 draws of
`k3_l2_censored_end` at 30 clusters with `g_bounds=(0.1, 1)`, in sample, the intervals of two plan
coefficients held the coefficient's own average on 0.81 and 0.85 of draws. The withheld intervals
here come from unequal clusters whose effective number is below 3, at 4 or 5 clusters
(`"no_cluster_variance_plugin"`).

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 clusters of 40, two binary treatment nodes with censoring and an end-of-study outcome, whose cluster latent moves the outcome of the units treated first against the others, a cross-fitted LTMLE of a five-term identity-link working model over five treatment plans, with learners that return the true treatment and censoring probabilities, the shipped report (a withheld interval counts as a miss) | `msm_regimen[s]` | slope of the mean outcome in the share of nodes a fixed plan treats, at a covariate of zero | `cleverly` | -0.0036 to 0.0044 | 0.9400 | 0.9646 | pass |
<!-- /generated -->

## Agreement with the canonical implementation

None claimed. No canonical implementation is compared, because the comparator runs are pending. [0/0
external comparisons; the row rests on the other two columns]

## Theory properties

One row per floor key: the key's measured floor, its route, its red cells and its cells without a
verdict. Every decided cell is in the committed `properties.csv` as two rows, the shipped interval
and its IID control, and the red counts here are rows.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_censored_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 74 red rows, 18 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_censored_end/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 88 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_censored_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (raised: 6); 90 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_none_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 74 red rows, 18 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_none_end/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 87 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_none_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (raised: 6); 90 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_censored_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 84 red rows, 10 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_censored_end/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 78 red rows, 15 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_censored_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 90 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_none_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 78 red rows, 15 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_none_end/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 84 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_none_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 83 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_lc_none_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k1_lc_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 116 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_lc_none_end/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k1_lc_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (raised: 6); 119 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_lc_none_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k1_lc_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 115 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_competing/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 39 (raised: 39); 66 red rows, 792 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_competing/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 64 red rows, 792 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_competing/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 64 red rows, 792 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 127 red rows, 18 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_end/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (raised: 6); 120 red rows, 16 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (raised: 6); 112 red rows, 20 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_survival/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 188 red rows, 120 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_survival/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 188 red rows, 120 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_survival/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 188 red rows, 120 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_competing/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 112 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_competing/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 112 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_competing/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 112 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 85 red rows, 19 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_end/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 75 red rows, 19 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 98 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_survival/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 362 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_survival/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 51 red rows, 156 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_survival/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 362 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_competing/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 864 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_competing/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 864 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_competing/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 864 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 20 (raised: 20); 107 red rows, 215 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_end/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 16 (raised: 16); 318 red rows, 30 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 296 red rows, 30 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_survival/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 64 red rows, 384 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_survival/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 56 red rows, 384 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_survival/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 80 red rows, 512 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_competing/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 192 red rows, 816 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_competing/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 192 red rows, 816 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_competing/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 192 red rows, 816 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 19 (raised: 19); 98 red rows, 135 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_end/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 15 (raised: 15); 100 red rows, 135 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 261 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_survival/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 20 (raised: 20); 95 red rows, 348 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_survival/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 20 (raised: 20); 84 red rows, 348 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_survival/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 20 (raised: 20); 96 red rows, 348 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_lc_censored_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k2_lc_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 145 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_lc_censored_end/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k2_lc_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 123 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_lc_censored_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k2_lc_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 147 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_competing/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 864 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_competing/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 864 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_competing/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 864 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 15 (raised: 15); 346 red rows, 50 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_end/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 329 red rows, 50 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 360 red rows, 50 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_survival/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 56 red rows, 384 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_survival/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 56 red rows, 384 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_survival/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 56 red rows, 384 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_competing/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 864 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_competing/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 864 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_competing/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 864 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 15 (raised: 15); 254 red rows, 55 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_end/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 306 red rows, 20 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 289 red rows, 20 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_survival/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 80 red rows, 372 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_survival/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 80 red rows, 372 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_survival/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 80 red rows, 372 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_competing/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 864 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_competing/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 864 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_competing/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 864 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 24 red rows, 368 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_end/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 28 red rows, 366 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 20 red rows, 370 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_survival/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 48 red rows, 432 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_survival/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 48 red rows, 432 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_survival/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 48 red rows, 432 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_competing/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 864 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_competing/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 864 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_competing/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 864 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 24 red rows, 368 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_end/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 24 red rows, 368 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 12 red rows, 373 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_survival/msm_identity` | key | every `msm_identity` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 48 red rows, 432 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_survival/msm_log` | key | every `msm_log` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 48 red rows, 432 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_survival/msm_logit` | key | every `msm_logit` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 48 red rows, 432 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_censored_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 68 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_censored_end/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 68 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_censored_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 70 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_none_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 68 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_none_end/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 68 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_none_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 68 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_censored_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 68 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_censored_end/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 68 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_censored_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 68 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_none_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 68 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_none_end/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 68 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_none_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 68 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_lc_none_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k1_lc_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 102 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_lc_none_end/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k1_lc_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 103 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_lc_none_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k1_lc_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 102 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_competing/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 39 (raised: 39); 66 red rows, 696 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_competing/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 64 red rows, 696 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_competing/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 64 red rows, 696 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 81 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_end/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 70 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 76 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_survival/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 188 red rows, 72 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_survival/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 188 red rows, 72 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_survival/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 188 red rows, 72 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_competing/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 112 red rows, 672 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_competing/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 112 red rows, 672 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_competing/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 112 red rows, 672 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 68 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_end/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 63 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 68 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_survival/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 52 red rows, 108 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_survival/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 52 red rows, 108 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_survival/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 266 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_competing/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_competing/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_competing/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 105 red rows, 169 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_end/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 46 red rows, 235 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 20 (raised: 20); 210 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_survival/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 64 red rows, 336 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_survival/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 56 red rows, 336 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_survival/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 64 red rows, 336 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_competing/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 192 red rows, 720 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_competing/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 192 red rows, 720 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_competing/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 192 red rows, 720 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 24 red rows, 281 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_end/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 113 red rows, 100 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 109 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_survival/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 94 red rows, 300 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_survival/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 20 (raised: 20); 84 red rows, 300 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_survival/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 20 (raised: 20); 92 red rows, 300 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_lc_censored_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k2_lc_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 121 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_lc_censored_end/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k2_lc_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 103 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_lc_censored_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k2_lc_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 123 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_competing/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_competing/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_competing/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 104 red rows, 230 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_end/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 19 (raised: 19); 88 red rows, 236 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 14 (raised: 14); 369 red rows, 5 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_survival/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 56 red rows, 336 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_survival/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 56 red rows, 336 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_survival/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 56 red rows, 336 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_competing/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_competing/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_competing/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 20 (raised: 20); 131 red rows, 149 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_end/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 17 (raised: 17); 147 red rows, 122 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 9 (raised: 9); 191 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_survival/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 80 red rows, 324 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_survival/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 80 red rows, 324 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_survival/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 80 red rows, 324 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_competing/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_competing/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_competing/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 40 red rows, 320 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_end/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 38 red rows, 321 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 32 red rows, 324 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_survival/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 48 red rows, 384 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_survival/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 48 red rows, 384 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_survival/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 48 red rows, 384 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_competing/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_competing/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_competing/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 96 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_end/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 32 red rows, 324 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_end/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 34 red rows, 323 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_end/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 26 red rows, 327 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_survival/msm_identity` | key | every `msm_identity` cell of the `ltmle_in_sample` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 48 red rows, 384 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_survival/msm_log` | key | every `msm_log` cell of the `ltmle_in_sample` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 48 red rows, 384 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_survival/msm_logit` | key | every `msm_logit` cell of the `ltmle_in_sample` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 48 red rows, 384 cells not decided | reported |
<!-- /generated -->

## Red-cell route

The study is registered under `reporting`, and the route was declared before the run. The [red-cell
ledger](red-cells.md) holds the study by key, and `X54-estimand-floor` owns every red row.

A red interval below the floor reads as availability or as a finite-sample miss, and a red IID
control as control power. A red control that fails only an unlicensed first clause reads as `control
unpowered by law`. Any other red at or above a floor would be a suspected defect, and there is none.

Of the 32,385 decided cells, 27,129 pass and 5,256 are red, each red below its key's floor. In 8,717
of the passing cells the control alone reads red, because its law cannot power it. The owner holds
19,001 red rows. 5,233 are rows of the shipped interval. 13,768 are rows of its IID control, and
8,993 of these fail only an unlicensed first clause. In 184 of the other rows, the row showed no
failure of its own when the cell's other row decided it.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 8000 | primary replications |
| `n` | 400 | rows per primary replication |
| `independent_tests_passed` | 1 | truth tests passing |
| `independent_tests_total` | 1 | truth tests reported |
| `property_cells_passed` | 45769 | gated property cells passing |
| `property_cells_total` | 64770 | gated property cells reported |
| `max_standardized_bias` | 0.0030 | largest primary standardized bias |
| `min_coverage` | 0.9400 | lowest primary coverage |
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
| `margin:subject_failures_allowed` | 80 | the same bound, in primary replications |

## Limitations

- **One working model per design.** The entries cover five terms, or six on a curve. A model with
  another number of terms reads 40 clusters. One with the same number but other terms takes the
  entry, and only the measured terms were run.
- **Constant projection weights.** A model whose `weights=` differ across plans or rows reads 40.
- **Measured plans.** Every plan of the model must be static, a known rule or density inside the
  measured range, or a shift of at most 0.478 of the dose's standard deviation. A panel of four
  nodes, a node of four levels, or mixed level counts reads 40.
- **A floor from refused fits depends on the event rate.** Rarer events refuse more fits, and
  commoner events fewer, at the same cluster count. A refused fit gives an error and no interval.
- **Recorded run before December 2026.** From 40 clusters up, a heavily truncated coefficient could
  show its interval without a label. Read the fit's truncation diagnostics beside it.
- **Covariates that vary within clusters.** A covariate that varies mostly, but not only, between
  clusters was not measured, and can take the entry. With half of the variance between clusters, at
  6 clusters, the shown intervals of its two coefficients covered 0.93 on 800 fits, and 10% and 3%
  of them were withheld.
- **Small subgroups.** A subgroup of few rows that is spread over all clusters can take the entry.
  With a tenth of the rows, at 6 clusters, the intervals of its two coefficients were withheld on
  43% and 38% of 800 fits, and with a fifth on 12% and 7%. The shown intervals covered 0.96 to 0.98.
- **Known probabilities through learners.** The study gave the true mechanism as learners under a
  bound of `1e-8`, and such a fit reads 40. The same probabilities declared give the same estimates
  and intervals and read the entry.
- **Two truncation settings.** An estimated mechanism was fitted under `g_bounds="auto"` alone. A
  smaller fixed bound reads 40 unless every mechanism factor is declared known.
- **Curves by iterated means.** `LTMLE` refuses `msm=` with `isotonic=True`, and with
  `survival_model="hazard"` on these designs.
- **Parametric learners.** Every nuisance is a main-terms GLM, a correctly specified parametric
  model or the law's own mechanism.
- **Binary outcomes and events, no sampling weights.** Cluster size does not depend on the outcome.
- **No comparator yet.** The comparator runs are pending.

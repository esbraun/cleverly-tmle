# The clustered interval floors of the longitudinal designs

**Recorded before** the [bound ratio and the omission
reach](../longitudinal-tmle.md#finite-sample-choices-that-are-part-of-the-algorithm) (X340), which
decide when the cumulative bound withholds an interval. That change moves no estimate. A replay of
the run's draws at 12, 20 and 39 clusters changes three of the 448 entries, and they are [raised
above their measured floor](#entries-raised-after-the-run). Every other figure here is the declared
run's. The run also predates the rule that withholds an interval where a policy uses [treatment
histories that no unit has](../longitudinal-tmle.md#histories-that-no-unit-has) (X355). It can only
hide intervals of the stochastic plan. Every committed draw of the panels with two or three visits
was drawn again, and those with such a history were fitted. Counted as misses, the lost intervals
move no floor. One passing cell would now fail: the stochastic mean of `k3_l3_none_end` with an
estimated mechanism at 8 unequal clusters loses 4 of 8,000 intervals, and its lower coverage limit
goes from .9004 to .8999. That mean ships above its measured floor of 10, so the result stands.
The run also predates the reach of [a node with no event](../longitudinal-tmle.md#a-node-with-no-event)
(X353), which widens an interval whose fit has a visit without an event. In 40 replayed draws of each of
six designs with 7 to 40 clusters, 2% to 14% of the estimates have one, and their standard error grows
by a factor of 1.1 to 1.4 in the median and at most 3.8. No estimate moves and no interval narrows. A
cell that passed can now fail the second control clause, which bounds the SE ratio from above. After the new level check, 360 of
the 364 entries below 40 ship at 40, [not verified for this
version](#entries-not-verified-for-this-version). The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337), which does move estimates. The first 10 committed
draws of each design were fitted at both versions, at 6, 8, 12, 20 and 39 clusters. At or above the
floors that shipped then, 14 percent of 180,528 estimates move, by at most 1.11 standard errors, 17 intervals
change whether they cover, no interval is newly withheld, and the mean standard error of an entry
moves by at most 0.15 percent. Below the floors the moves are larger: one estimate moves by 11.8
standard errors. The reading gives no floor that a rerun would raise. Ten draws cannot settle a count
that passed close to its limit, so this is a second reason why those earlier 358 entries are not verified.

This study sets the clustered interval floor of the estimates that a longitudinal `LTMLE` fit reports,
on each of 30 panel designs. A floor is the smallest cluster count from which an estimate's interval
carries no few-cluster label. This is part (l) of X54, study S-l2.

The study counts clusters. A fit compares its rounded effective number of clusters with the floor. Its
reference is $t$ on $\max(K_{df}-2, 1)$ degrees of freedom, which is $J-2$ for equal clusters, and normal
when both rounded effective counts reach 40. With unequal clusters the effective number is smaller, so a
fit can need more clusters than the floor ([few clusters](../inference.md#few-clusters)).

The estimates are the static, rule, stochastic and shift means and their contrasts. The designs have 1
to 3 treatment nodes, two or three treatment levels or a continuous dose, no censoring or monotone
censoring, and an end-of-study, survival or competing-risks outcome. [`few-cluster-longitudinal-msm`](few-cluster-longitudinal-msm.md) measures the working-model
coefficients.

No comparator has been run. R `ltmle` or `lmtp` evidence for these designs is pending, so nothing on
this page is comparator-backed. The publication policy is `reporting`. The floors are the entries of
`LONGITUDINAL_ESTIMAND_FLOORS`, and
`tests/unit/test_few_cluster_longitudinal_committed_record.py` recomputes them from the committed record.

| part | what it is | status |
| --- | --- | --- |
| primary | cross-fitted `LTMLE` with the declared mechanism at 10 clusters of 40 rows on `k2_l2_censored_end`, 8,000 replications: the known rule against never | the [accuracy table](#accuracy-against-known-truth) |
| property family `few_cluster_reference` | 448 keys (fit family, design, kind), read at 1,000 to 8,000 draws per configuration: each estimate's shipped interval and its IID control | the [key table](#theory-properties); the cells are in `properties.csv` |
| comparator runs | none | pending |

## Floors awaiting verification

An interval withheld because a treatment level has a constant outcome counts
as a miss in this study. Until a complete eligible run replaces each affected
entry, the package uses 40 clusters and records “floor not verified for this
version”. This changes the support label below the floor. It does not change
the estimate or shorten an interval. A measured failure at 40 has no such mark.

For these entries the table gives the floor the package uses. The `floor` column in
`tests/canonical/few_cluster_longitudinal_designs/point-floors.csv` keeps the values
the run measured.

The planned runs reuse earlier draws. Earlier results and stopping times
influenced the queue. The fits, pilot decisions and stopping times may change.
Freezing the queue limits discretion. It gives no independent confirmation
and the original error rates do not carry over.

## The floors

A design's name gives its nodes, levels, censoring and outcome: `k2_l3_censored_end` has two nodes of
three levels, realized censoring and an end-of-study outcome, and `lc` marks a continuous dose. "none"
marks a kind that the design does not have. An entry of 40 means that no count below 40 passed from
there on, or that the entry is [not verified for
this version](#entries-not-verified-for-this-version). The estimate then reads `experimental` below 40 clusters.

[Floors of `LTMLE` estimates](../inference.md#floors-of-ltmle-estimates) says what each kind covers and
which rules, stochastic plans and shifts are inside the measured range. A floor decides only the
few-cluster label. The estimate's support label also needs a study of that kind of fit, and most of
these fits have none.

### In-sample `LTMLE`

| design | `contrast_always_never` | `arm_mean_always_never` | `contrast_static` | `arm_mean_static` | `rule_contrast` | `rule_mean` | `stochastic_contrast` | `stochastic_mean` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `k1_l2_none_end` | 6 | 12 | none | none | 40 | 40 | 40 | 40 |
| `k1_l2_censored_end` | 40 | 40 | none | none | 40 | 40 | 40 | 40 |
| `k1_l3_none_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k1_l3_censored_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l2_none_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l2_censored_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l3_none_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l3_censored_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l2_none_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l2_censored_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l3_none_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l3_censored_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l2_none_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l2_censored_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l3_none_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l3_censored_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l2_none_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l2_censored_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l3_none_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l3_censored_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l2_none_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l2_censored_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l3_none_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l3_censored_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l2_none_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l2_censored_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l3_none_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l3_censored_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |

| design | `policy_contrast` | `policy_mean` |
| --- | --- | --- |
| `k1_lc_none_end` | 40 | 40 |
| `k2_lc_censored_end` | 40 | 40 |

### Cross-fitted `LTMLE`

| design | `contrast_always_never` | `arm_mean_always_never` | `contrast_static` | `arm_mean_static` | `rule_contrast` | `rule_mean` | `stochastic_contrast` | `stochastic_mean` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `k1_l2_none_end` | 40 | 40 | none | none | 40 | 40 | 40 | 40 |
| `k1_l2_censored_end` | 40 | 40 | none | none | 40 | 40 | 40 | 40 |
| `k1_l3_none_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k1_l3_censored_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l2_none_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l2_censored_end` | 5 | 5 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l3_none_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l3_censored_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l2_none_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l2_censored_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l3_none_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l3_censored_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l2_none_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l2_censored_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l3_none_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l3_censored_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l2_none_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l2_censored_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l3_none_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l3_censored_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l2_none_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l2_censored_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l3_none_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l3_censored_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l2_none_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l2_censored_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l3_none_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k3_l3_censored_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |

| design | `policy_contrast` | `policy_mean` |
| --- | --- | --- |
| `k1_lc_none_end` | 40 | 40 |
| `k2_lc_censored_end` | 40 | 40 |

**The floors shipped before.** Four of the entries were measured by earlier studies on other laws, and this
study read them again: always against never and the two plan means, on `k1_l2_none_end` in sample
([`few-cluster-floor-tmle`](few-cluster-floor-tmle.md), [`few-cluster-arm-means`](few-cluster-arm-means.md)) and on
`k2_l2_censored_end` cross-fitted
([`few-cluster-floor-cross-fitted-ltmle`](few-cluster-floor-cross-fitted-ltmle.md),
[`few-cluster-arm-means-cross-fitted-ltmle`](few-cluster-arm-means-cross-fitted-ltmle.md)). None had a red cell at or
above its entry, so all four stayed: 6 and 12 in sample, 5 and 5 cross-fitted. For the in-sample plan means
this study alone read 6. The entry keeps the 12 of the earlier study, which measured another law.

**Where the floors reach 40.** The run read 81 of the 448 keys at 40, all on the six designs with three nodes of three
levels. In each, a shipped interval fails coverage at 39 clusters. With both mechanisms estimated, half of those
failing cells withhold the interval on more than 18% of draws. On 50 of the 81 keys the interval also fails with the
mechanisms declared, where almost nothing is withheld, because its standard error is too small.

### Entries not verified for this version

The run measured 364 entries below 40, on an earlier version. Later changes affect these intervals:

- The [cluster count](../longitudinal-tmle.md#clusters) now includes fixed plans compared with a stochastic plan and the followers of a policy that excludes the middle arm (X444). The 15,684 decided stochastic contrasts and 3,105 such means all used fewer than 40 clusters. Their intervals can widen or disappear. Their recorded coverage describes the earlier rule.

- A constant outcome within a scored treatment level can withhold the interval.
- Targeting now takes its outcome limits from the sample. This moves an estimate where a predicted risk
  is small.
- The variance now includes a bound on the error that [a node with no
  event](../longitudinal-tmle.md#a-node-with-no-event) can hide. This widens the interval, and the second
  control clause can then fail at a count that passed.

The earlier check of six entries passed all 912 gated cells. Four static
entries keep their measurements. These are the always-versus-never contrast
and the arm means on `k1_l2_none_end` in sample and `k2_l2_censored_end`
cross-fitted. The two cross-fitted rule entries now need a new run.

All 187 rule and stochastic entries and 173 other entries carry the unverified
floor. Below it the estimate takes `unmeasured_estimand_plugin`. The nine
queued mean designs also cover 44 unverified static entries.

### Entries raised after the run

Three entries of `stochastic_mean` are 40 in the tables above and lower in `point-floors.csv`.

| design | fit | measured | shipped | newly withheld | coverage with a withheld interval as a miss | its upper end at $z = 3.29$ |
| --- | --- | --- | --- | --- | --- | --- |
| `k3_l3_censored_end` | in sample | 39 | 40 | 0.231 | 0.710 | 0.737 |
| `k3_l3_none_end` | in sample | 10 | 40 | 0.063 | 0.879 | 0.898 |
| `k3_l3_none_end` | cross-fitted | 14 | 40 | 0.104 | 0.851 | 0.871 |

The replay read 100 of the run's draws per configuration at 12, 20 and 39 clusters, and 1,000 where
the new rule withheld more than 1%. The three entries were chosen from that replay, after the run.
Each was then read at the run's first 3,000 draws, the first look at which a cell can fail
([looks](#how-a-cell-passes)). The last three columns are those readings, at 39 clusters
of equal size with the mechanisms estimated. All three cells fail: the upper end is below 0.90. A
floor needs every later count to pass, so no lower count can be one. On these designs the cumulative
bound clips part of the population that the stochastic plan reaches, and the study counts a withheld
interval as a miss. The bound withholds these intervals, not the number of clusters: the same mean
can lose its interval above 40 clusters too.

### Floors set by a wide interval

On 26 keys the measured floor sits above the family's smallest count only because the
shipped interval is too wide below it. At the red that decides each key, coverage is 0.910 to 0.983, and the upper
bound of the SE ratio is above 1.20. All 26 are competing-risks keys on five of the eight competing-risks designs, and
below these floors the interval errs on the safe side. For example, the cross-fitted `contrast_static` of
`k3_l2_censored_competing` was measured at 19 because at 18 clusters the SE ratio is just over the bound, at a coverage of 0.966.

| design | in-sample kinds | cross-fitted kinds |
| --- | --- | --- |
| `k2_l2_censored_competing` | `contrast_static`, `stochastic_contrast` | `contrast_static`, `rule_contrast`, `stochastic_contrast` |
| `k2_l2_none_competing` | `contrast_static`, `rule_contrast` | `contrast_static`, `rule_contrast`, `stochastic_contrast` |
| `k2_l3_none_competing` | `stochastic_contrast` | `contrast_static` |
| `k3_l2_censored_competing` | `contrast_static`, `rule_contrast`, `stochastic_contrast` | `contrast_static`, `rule_contrast`, `rule_mean`, `stochastic_contrast` |
| `k3_l2_none_competing` | `contrast_static`, `rule_contrast`, `stochastic_contrast` | `contrast_static`, `rule_contrast`, `rule_mean`, `stochastic_contrast` |

## What was fitted

The laws are in `tests/studies/clustered_panel_laws.py`, with the exact truth of every regimen. Clusters
hold 40 rows each, or 10 to 70 rows drawn independently of the data. A latent per cluster and first
treatment level moves the outcome, and on the curve designs a further latent moves each node's hazard.
Truths come from enumeration and quadrature, and a Monte Carlo test checks them.

Each draw is fitted once per family and mechanism, in sample from 6 clusters and with whole-cluster folds
($V = \min(5, J)$) from 4, at every count to 20 and at 30 and 39. The categorical designs run with the
treatment and censoring mechanisms declared, and again with both estimated. The continuous designs run
with the classifier ratio route only. A floor passes only when both mechanisms and both size laws pass.

**Truncation.** An estimated mechanism ran under the default `g_bounds="auto"`, which is a lower bound of 0.01 on the
cumulative probability at these sizes. The law's own mechanism ran under `g_bounds=(1e-8, 1.0)`, which clips
nothing. A fit with a smaller fixed bound on an estimated mechanism was not measured and reads 40.

**Regimens.** The categorical designs read the top level and the bottom level at every node, a static plan
between them where one exists, a known rule that works with the treatment mechanism, a known rule that
works against it, and one stochastic plan. The continuous designs read the natural course and shifts of
0.5 and -0.5 at every node. On the six designs with three nodes of three levels, the rule that works
against the mechanism lost or withheld too many intervals at 39 clusters in the pilot, so it left the
study before the run. There the rule floors cover only rules followed at least as often as the measured
one.

**Learners.** The outcome learner is a main-terms quasibinomial GLM that tolerates separation. The
treatment and censoring mechanisms are the law's own or correctly specified parametric models, and the
continuous designs use a GLM classifier. These are study choices that isolate the estimator. A user picks
and validates their own learners, with the [validation tools](../../user-guide/methods-learners.md).

## How a cell passes

A cell is one estimate at one count, size law and mechanism. Its shipped interval must pass four tests:

| test | threshold |
| --- | --- |
| coverage over every draw, a withheld interval counted as a miss | the exact lower bound at least 0.90 |
| bias | equivalent to zero within 0.25 empirical SD |
| first control clause: the row-level SE is too small where rows are treated as independent | the upper bound of the paired SE ratio at most 0.80 |
| second control clause: the shipped SE is not far above the empirical SD | the upper bound of the SE ratio at most 1.20 |

A cell also fails when more than 1% of its draws lose the fit. The replication count resolves a true
coverage of 0.925 from the 0.90 threshold: a cell at 0.925 passes with high probability, and one between
0.90 and 0.925 may read red. A floor can therefore sit above the smallest count at which coverage is 0.90.

**Looks.** Each fit configuration was read at 1,000, 2,000, 3,000, 5,000 and 8,000 draws and stopped
when its cells were decided. A pass before 8,000 needs every bound at $z = 3.89$, a fail needs one bound
at $z = 3.29$ from 3,000 draws on, and the last look uses $z = 2.584$. At a coverage of exactly 0.90 the
chance that the coverage test passes is 0.0045, against 0.0049 for a run of fixed length. These are exact
binomial probabilities:

| true coverage | pass probability, 8,000 fixed draws | pass probability, five looks |
| --- | --- | --- |
| 0.895 | 0.000028 | 0.000030 |
| 0.900 | 0.004920 | 0.004492 |
| 0.905 | 0.1384 | 0.1305 |
| 0.910 | 0.6749 | 0.6613 |
| 0.915 | 0.9797 | 0.9777 |

The looks cost at most 1.5 percentage points of pass probability, at a coverage near 0.9085, because the last
look allows 730 misses where a fixed run allows 731. The bias test can pass at a bias of exactly 0.25 SD with
probability about 0.0054 for normal errors, not 0.005, because its margin uses the estimated SD. A replay
of the looks with the corrected variance changes no verdict and no floor.

## Two replicate counts

A verdict comes from the first look that decides the cell (`decision_look` in `properties.csv`). Its figures
come from the configuration's last look (`replicates`), because a figure read at the deciding look is
pulled away from the threshold it crossed:

| true coverage | mean error of the figure when the coverage test clears its bound at 1,000 draws, the cell's other tests aside |
| --- | --- |
| 0.925 | +0.0142, 1.7 Monte Carlo standard errors |
| 0.95 | +0.0004 |

Only the verdicts gate. The figures are descriptive.

## Cells without a verdict

A key's floor is the count above its highest red. A cell at or below that red cannot move the floor, so
cells whose key already had a clear red in the pilot did not hold a configuration open, and many of them
were never read or stopped short of a verdict.
Of the 142,954 cells, 111,488 have a verdict and 31,466 have none: 29,179 were
never read, and 2,287 were read short of a verdict. They belong to 255 keys.

These cells are *not decided*: they are neither a pass nor a red. `property-not-decided.csv` lists each one
with its draws and the red that decided its key, and the [key table](#theory-properties) counts them. For those keys a
reader learns the floor, and does not learn which size law or mechanism fails below it. Figures of such
cells come from a stop that depended on the data.

## The first control clause

The first clause can pass only where the IID standard error is well below the cluster one. The pilot read
that ratio for every estimate and size law, and licensed the clause where it was at most 0.70 at every
count. For 100 keys at least one size law licensed no estimate. A stronger cluster latent supplied some of
these. The rest take the terminal rule: on that size law the clause is reported and moves no floor, and
the floor rests on the shipped interval's coverage and bias and on the second clause. 84 keys
have at least one such size law, all on end-of-study designs:

| design | in-sample kinds | cross-fitted kinds |
| --- | --- | --- |
| `k2_l2_censored_end` | none | `stochastic_contrast` (equal sizes only) |
| `k2_l3_none_end` | `contrast_always_never`, `stochastic_contrast`, `arm_mean_always_never` (equal sizes only), `contrast_static` (equal sizes only), `rule_contrast` (equal sizes only) | `arm_mean_always_never`, `arm_mean_static`, `contrast_always_never`, `contrast_static`, `rule_contrast`, `rule_mean`, `stochastic_contrast` |
| `k2_l3_censored_end` | `arm_mean_always_never`, `contrast_always_never`, `contrast_static`, `rule_contrast`, `rule_mean`, `stochastic_contrast`, `arm_mean_static` (equal sizes only) | `arm_mean_always_never`, `arm_mean_static`, `contrast_always_never`, `contrast_static`, `rule_contrast`, `rule_mean`, `stochastic_contrast` |
| `k3_l2_none_end` | `stochastic_contrast`, `contrast_always_never` (equal sizes only) | `arm_mean_always_never`, `arm_mean_static`, `contrast_always_never`, `contrast_static`, `rule_contrast`, `rule_mean`, `stochastic_contrast` |
| `k3_l2_censored_end` | `arm_mean_always_never`, `arm_mean_static`, `contrast_always_never`, `contrast_static`, `rule_contrast`, `rule_mean`, `stochastic_contrast` | `arm_mean_always_never`, `arm_mean_static`, `contrast_always_never`, `contrast_static`, `rule_contrast`, `rule_mean`, `stochastic_contrast` |
| `k3_l3_none_end` | `arm_mean_always_never`, `arm_mean_static`, `contrast_always_never`, `contrast_static`, `rule_contrast`, `rule_mean`, `stochastic_contrast`, `stochastic_mean` (equal sizes only) | `arm_mean_always_never`, `arm_mean_static`, `contrast_always_never`, `contrast_static`, `rule_contrast`, `rule_mean`, `stochastic_contrast`, `stochastic_mean` |
| `k3_l3_censored_end` | `arm_mean_always_never`, `arm_mean_static`, `contrast_always_never`, `contrast_static`, `rule_contrast`, `rule_mean`, `stochastic_contrast`, `stochastic_mean` | `arm_mean_always_never`, `arm_mean_static`, `contrast_always_never`, `contrast_static`, `rule_contrast`, `rule_mean`, `stochastic_contrast`, `stochastic_mean` |
| `k2_lc_censored_end` | `policy_contrast` | `policy_contrast` |

The stronger latent was tried on every design and size law that needed it. It licensed 31 of the 192 missing
combinations of family, design, kind and size law, and those cells joined the run under both mechanisms.

## Heavy-tailed standard errors

A near-singular fit at few clusters can report a standard error many times the usual one. A cell whose
standard errors have a kurtosis above 20, or that the pilot flagged, could pass only at 8,000 draws. The pilot
flagged a cell on that kurtosis or on a largest standard error above 10 times the mean. `properties.csv` marks these
cells `heavy`, on 21,175 of the 111,488 decided cells. The mark means that the readings of the two control clauses
are unreliable there. 8,008 of the marked cells are red, each below its key's floor.

## Withheld and lost intervals

**Withheld by truncation (positivity).** With an estimated mechanism, a fit whose cumulative probabilities
are truncated on more than 5% of a node's rows withholds the interval under
`"truncated_cumulative_plugin"`. A withheld interval counts as a miss in coverage. On 28 of the 81 keys that read
40, withholding alone sets the floor: at 39 clusters, among the draws that show an interval, the lower confidence limit
of coverage is at least 0.90 in every failing cell.

**Lost fits.** When a regimen has no follower in a fold or at a node, `LTMLE` refuses the fit. The study
refits the draw without that regimen, so only the estimates that read it lose the draw.
395,750 estimates of single draws were lost this way or, rarely, because a GLM did not converge. In
1,328 cells the lost share exceeded the bound of 1%, and each such cell lies below its key's floor.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 clusters of 40, two binary treatment nodes with censoring and an end-of-study outcome, whose cluster latent moves the outcome of the units treated first against the others, a cross-fitted LTMLE with the treatment and censoring mechanisms declared, the shipped report (a withheld interval counts as a miss) | `ate_regimen[rule vs never]` | difference in mean outcome between a plan that follows the covariates and "never treat" | `cleverly` | -0.0046 to 0.0034 | 0.9433 | 0.9798 | pass |
<!-- /generated -->

## Agreement with the canonical implementation

None claimed. No canonical implementation is compared, because the comparator runs are pending.
[0/0 external comparisons; the row rests on the other two columns]

## Theory properties

One row per floor key: the key's floor, its route, its red cells and its cells without a verdict.
Every decided cell is in the committed `properties.csv` as two rows, the shipped interval and its IID control, and the
red counts here are rows.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_censored_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 5 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_censored_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_censored_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 8 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_censored_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 4 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_censored_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 4 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_censored_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_none_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 4 red rows, 4 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_none_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_none_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 8 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_none_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 4 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_none_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 4 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l2_none_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_censored_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 4 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_censored_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_censored_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_censored_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 4 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_censored_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 8 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_censored_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 8 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_censored_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 4 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_censored_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_none_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 4 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_none_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_none_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_none_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 4 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_none_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 16 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_none_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 8 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_none_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 4 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_l3_none_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_lc_none_end/policy_contrast` | key | every `policy_contrast` cell of the `ltmle_cross_fitted` fits on `k1_lc_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 2 red rows, 2 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k1_lc_none_end/policy_mean` | key | every `policy_mean` cell of the `ltmle_cross_fitted` fits on `k1_lc_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 3 red rows, 3 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_competing/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 145 red rows, 19 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_competing/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 71 red rows, 10 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_competing/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 31 red rows, 8 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_competing/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 203 red rows, 14 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_competing/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 326 red rows, 34 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_competing/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 100 red rows, 18 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_competing/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 9 (raised: 9); 50 red rows, 20 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_competing/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (raised: 6); 8 red rows, 9 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept, shipped 5); 4 red rows, 4 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 2 red rows, 1 cell not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept, shipped 5); 2 red rows, 2 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 80 red rows, 2 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 200 red rows, 4 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 15 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 8 red rows, 1 cell not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_survival/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 30 red rows, 10 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_survival/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 12 red rows, 4 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_survival/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 12 red rows, 6 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_survival/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 97 red rows, 7 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_survival/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 120 red rows, 18 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_survival/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 18 red rows, 10 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_survival/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (raised: 6); 10 red rows, 11 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_censored_survival/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 1 red row, 6 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_competing/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 140 red rows, 16 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_competing/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 56 red rows, 8 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_competing/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 31 red rows, 8 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_competing/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 202 red rows, 12 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_competing/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 300 red rows, 28 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_competing/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 84 red rows, 16 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_competing/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 34 red rows, 16 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_competing/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 8 red rows, 8 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 4 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 80 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 157 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 8 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 8 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_survival/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 28 red rows, 4 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_survival/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (raised: 6); 5 red rows, 4 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_survival/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 14 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_survival/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 101 red rows, 2 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_survival/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 134 red rows, 2 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_survival/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 18 red rows, 2 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_survival/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 10 red rows, 2 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l2_none_survival/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 4 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_competing/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 14 (raised: 14); 94 red rows, 124 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_competing/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 14 (raised: 14); 50 red rows, 61 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_competing/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 38 red rows, 62 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_competing/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 61 red rows, 124 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_competing/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 39 (raised: 39); 546 red rows, 212 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_competing/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 160 red rows, 122 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_competing/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 61 red rows, 122 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_competing/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 9 (raised: 9); 6 red rows, 61 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 202 red rows, 2 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 24 red rows, 1 cell not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 76 red rows, 1 cell not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 9 (raised: 9); 69 red rows, 2 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 17 (raised: 17); 332 red rows, 4 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 18 (raised: 18); 140 red rows, 3 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 20 (raised: 20); 196 red rows, 3 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 4 red rows, 6 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_survival/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 16 (raised: 16); 31 red rows, 70 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_survival/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 5 red rows, 36 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_survival/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 14 (raised: 14); 19 red rows, 36 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_survival/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 14 (raised: 14); 26 red rows, 71 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_survival/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 258 red rows, 126 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_survival/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 88 red rows, 70 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_survival/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 14 (raised: 14); 26 red rows, 69 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_censored_survival/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 1 red row, 30 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_competing/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 15 (raised: 15); 159 red rows, 72 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_competing/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 95 red rows, 31 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_competing/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 64 red rows, 26 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_competing/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 155 red rows, 57 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_competing/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 642 red rows, 82 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_competing/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 16 (raised: 16); 208 red rows, 63 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_competing/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 112 red rows, 51 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_competing/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 22 red rows, 4 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 20 (raised: 20); 122 red rows, 7 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 6 red rows, 2 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 30 red rows, 3 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 29 red rows, 5 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 265 red rows, 13 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 110 red rows, 5 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 17 (raised: 17); 156 red rows, 8 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 1 red row, 5 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_survival/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 51 red rows, 38 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_survival/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 23 red rows, 12 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_survival/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 25 red rows, 14 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_survival/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 61 red rows, 34 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_survival/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 17 (raised: 17); 300 red rows, 63 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_survival/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 18 (raised: 18); 118 red rows, 40 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_survival/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 43 red rows, 36 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_l3_none_survival/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 6 red rows, 5 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_lc_censored_end/policy_contrast` | key | every `policy_contrast` cell of the `ltmle_cross_fitted` fits on `k2_lc_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 75 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k2_lc_censored_end/policy_mean` | key | every `policy_mean` cell of the `ltmle_cross_fitted` fits on `k2_lc_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 3 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_competing/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 49 red rows, 277 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_competing/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 34 red rows, 144 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_competing/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 20 red rows, 127 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_competing/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 19 (raised: 19); 252 red rows, 236 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_competing/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 20 (raised: 20); 408 red rows, 504 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_competing/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 17 (raised: 17); 70 red rows, 273 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_competing/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 14 (raised: 14); 44 red rows, 268 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_competing/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 9 (raised: 9); 2 red rows, 114 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 17 (raised: 17); 158 red rows, 25 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 43 red rows, 5 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 66 red rows, 5 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 9 (raised: 9); 125 red rows, 12 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 9 (raised: 9); 279 red rows, 20 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 105 red rows, 10 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 15 (raised: 15); 159 red rows, 23 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 4 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_survival/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 17 (raised: 17); 23 red rows, 130 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_survival/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 9 red rows, 70 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_survival/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 9 red rows, 66 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_survival/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 15 (raised: 15); 127 red rows, 120 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_survival/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 17 (raised: 17); 241 red rows, 272 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_survival/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 17 (raised: 17); 70 red rows, 139 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_survival/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 14 (raised: 14); 18 red rows, 128 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_censored_survival/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 9 (raised: 9); 1 red row, 57 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_competing/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 267 red rows, 25 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_competing/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 166 red rows, 12 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_competing/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 9 (raised: 9); 122 red rows, 12 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_competing/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 16 (raised: 16); 533 red rows, 20 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_competing/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 17 (raised: 17); 950 red rows, 44 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_competing/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 14 (raised: 14); 287 red rows, 25 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_competing/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 211 red rows, 26 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_competing/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (raised: 6); 10 red rows, 14 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 14 (raised: 14); 87 red rows, 3 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 8 red rows, 2 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 23 red rows, 1 cell not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (raised: 6); 98 red rows, 1 cell not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (raised: 6); 249 red rows, 5 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 85 red rows, 4 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 154 red rows, 3 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 5 (kept); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_survival/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 64 red rows, 31 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_survival/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 9 (raised: 9); 38 red rows, 15 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_survival/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 42 red rows, 15 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_survival/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 218 red rows, 25 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_survival/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 432 red rows, 55 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_survival/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 121 red rows, 30 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_survival/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 46 red rows, 32 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l2_none_survival/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (raised: 6); 5 red rows, 7 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_competing/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 16 red rows, 890 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_competing/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 4 red rows, 444 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_competing/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 8 red rows, 446 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_competing/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 16 red rows, 890 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_competing/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 19 red rows, 743 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_competing/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 2 red rows, 446 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_competing/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 16 red rows, 890 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_competing/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 8 red rows, 444 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 40 red rows, 132 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 16 red rows, 66 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 20 red rows, 66 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 36 red rows, 132 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 34 red rows, 132 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 12 red rows, 66 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 40 red rows, 132 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 10 red rows, 66 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_survival/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 18 red rows, 428 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_survival/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 9 red rows, 213 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_survival/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 9 red rows, 214 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_survival/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 18 red rows, 428 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_survival/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 21 red rows, 358 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_survival/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 10 red rows, 210 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_survival/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 19 red rows, 428 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_censored_survival/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 8 red rows, 211 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_competing/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 46 red rows, 762 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_competing/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 20 red rows, 382 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_competing/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 28 red rows, 381 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_competing/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 57 red rows, 766 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_competing/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 84 red rows, 642 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_competing/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 9 red rows, 378 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_competing/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 51 red rows, 768 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_competing/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 12 red rows, 378 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 164 red rows, 70 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 74 red rows, 35 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 82 red rows, 35 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 145 red rows, 70 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 143 red rows, 70 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 20 (raised: 20); 64 red rows, 35 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 164 red rows, 70 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 14 (raised: 14); 2 red rows, 35 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_survival/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 28 red rows, 400 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_survival/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 12 red rows, 200 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_survival/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 15 red rows, 200 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_survival/contrast_static` | key | every `contrast_static` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 28 red rows, 402 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_survival/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 38 red rows, 334 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_survival/rule_mean` | key | every `rule_mean` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 4 red rows, 200 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_survival/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 36 red rows, 400 cells not decided | reported |
| `few_cluster_reference` | `ltmle_cross_fitted/k3_l3_none_survival/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_cross_fitted` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 4 red rows, 198 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_censored_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_censored_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_censored_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_censored_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_censored_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_censored_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k1_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_none_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (kept, shipped 12); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_none_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept, shipped 6); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_none_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_none_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_none_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l2_none_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k1_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_censored_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_censored_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_censored_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_censored_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_censored_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_censored_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_censored_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_censored_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k1_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_none_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_none_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_none_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_none_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_none_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_none_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_none_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_l3_none_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k1_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_lc_none_end/policy_contrast` | key | every `policy_contrast` cell of the `ltmle_in_sample` fits on `k1_lc_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k1_lc_none_end/policy_mean` | key | every `policy_mean` cell of the `ltmle_in_sample` fits on `k1_lc_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_competing/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 84 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_competing/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 40 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_competing/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 4 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_competing/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 151 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_competing/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 203 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_competing/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 44 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_competing/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_competing/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k2_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 68 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 149 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k2_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_survival/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 8 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_survival/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 1 red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_survival/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_survival/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 72 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_survival/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 72 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_survival/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_survival/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_censored_survival/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k2_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_competing/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 68 red rows, 17 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_competing/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 35 red rows, 3 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_competing/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 4 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_competing/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 152 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_competing/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 168 red rows, 5 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_competing/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 39 red rows, 8 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_competing/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_competing/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k2_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 68 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 105 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k2_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_survival/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 6 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_survival/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_survival/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_survival/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 72 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_survival/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 74 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_survival/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 2 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_survival/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l2_none_survival/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k2_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_competing/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 14 (raised: 14); 113 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_competing/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 14 (raised: 14); 47 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_competing/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 9 (raised: 9); 15 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_competing/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 4 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_competing/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 39 (raised: 39); 473 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_competing/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 153 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_competing/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 16 (raised: 16); 30 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_competing/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k2_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 39 (raised: 39); 193 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 15 (raised: 15); 40 red rows, 3 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 19 (raised: 19); 56 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 16 (raised: 16); 41 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 347 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 151 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 39 (raised: 39); 181 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k2_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_survival/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 19 (raised: 19); 52 red rows, 10 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_survival/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 13 red rows, 2 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_survival/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 11 red rows, 1 cell not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_survival/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 13 red rows, 4 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_survival/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 233 red rows, 12 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_survival/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 89 red rows, 4 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_survival/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 16 (raised: 16); 19 red rows, 5 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_censored_survival/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k2_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_competing/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 15 (raised: 15); 99 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_competing/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 41 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_competing/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 5 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_competing/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 7 (raised: 7); 1 red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_competing/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 39 (raised: 39); 346 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_competing/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 17 (raised: 17); 83 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_competing/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 11 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_competing/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k2_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 164 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 27 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 15 (raised: 15); 22 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 12 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 16 (raised: 16); 286 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 20 (raised: 20); 160 red rows, 1 cell not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 148 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k2_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_survival/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 34 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_survival/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 8 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_survival/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 9 (raised: 9); 7 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_survival/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 9 (raised: 9); 9 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_survival/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 17 (raised: 17); 174 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_survival/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 20 (raised: 20); 81 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_survival/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 5 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_l3_none_survival/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k2_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_lc_censored_end/policy_contrast` | key | every `policy_contrast` cell of the `ltmle_in_sample` fits on `k2_lc_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); 61 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k2_lc_censored_end/policy_mean` | key | every `policy_mean` cell of the `ltmle_in_sample` fits on `k2_lc_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_competing/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 97 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_competing/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 41 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_competing/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 25 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_competing/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 274 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_competing/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 14 (raised: 14); 465 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_competing/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 14 (raised: 14); 57 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_competing/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 34 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_competing/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k3_l2_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 117 red rows, 30 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 20 (raised: 20); 31 red rows, 15 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 16 (raised: 16); 27 red rows, 15 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 16 (raised: 16); 78 red rows, 30 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 16 (raised: 16); 204 red rows, 58 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 103 red rows, 30 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 149 red rows, 30 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k3_l2_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_survival/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 19 (raised: 19); 41 red rows, 49 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_survival/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 35 red rows, 22 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_survival/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 9 (raised: 9); 1 red row, 25 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_survival/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 123 red rows, 42 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_survival/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 18 (raised: 18); 166 red rows, 104 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_survival/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 52 red rows, 44 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_survival/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 18 (raised: 18); 20 red rows, 38 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_censored_survival/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k3_l2_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_competing/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 99 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_competing/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 40 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_competing/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 21 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_competing/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 284 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_competing/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 420 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_competing/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 13 (raised: 13); 50 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_competing/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 9 (raised: 9); 18 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_competing/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k3_l2_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 20 (raised: 20); 124 red rows, 1 cell not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 16 (raised: 16); 55 red rows, 1 cell not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 23 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 86 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 218 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 14 (raised: 14); 117 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 16 (raised: 16); 150 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k3_l2_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_survival/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 11 (raised: 11); 29 red rows, 4 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_survival/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 12 (raised: 12); 22 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_survival/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 8 (raised: 8); 8 red rows, 1 cell not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_survival/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 9 (raised: 9); 147 red rows, 4 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_survival/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 9 (raised: 9); 199 red rows, 10 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_survival/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 17 (raised: 17); 44 red rows, 4 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_survival/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l2_none_survival/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k3_l2_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 6 (kept); no red row | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_competing/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 67 red rows, 706 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_competing/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 20 red rows, 348 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_competing/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 32 red rows, 356 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_competing/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 57 red rows, 700 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_competing/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 94 red rows, 591 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_competing/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 19 red rows, 349 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_competing/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 72 red rows, 704 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_competing/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k3_l3_censored_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 23 red rows, 348 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 48 red rows, 112 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 24 red rows, 56 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 24 red rows, 56 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 48 red rows, 112 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 48 red rows, 112 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 22 red rows, 56 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 48 red rows, 112 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k3_l3_censored_end` | every cell from the floor up passes, or is a control its law cannot power | floor 39 (raised: 39); 6 red rows, 58 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_survival/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 20 red rows, 376 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_survival/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 6 red rows, 186 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_survival/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 12 red rows, 186 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_survival/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 22 red rows, 374 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_survival/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 28 red rows, 312 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_survival/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 4 red rows, 186 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_survival/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 24 red rows, 374 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_censored_survival/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k3_l3_censored_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 7 red rows, 186 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_competing/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 255 red rows, 282 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_competing/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 88 red rows, 142 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_competing/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 95 red rows, 139 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_competing/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 185 red rows, 284 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_competing/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 440 red rows, 231 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_competing/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 72 red rows, 140 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_competing/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 282 red rows, 280 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_competing/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k3_l3_none_competing` | every cell from the floor up passes, or is a control its law cannot power | floor 16 (raised: 16); 19 red rows, 138 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_end/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 272 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_end/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 136 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_end/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 136 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_end/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 270 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_end/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 269 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_end/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 39 (raised: 39); 132 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_end/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 272 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_end/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k3_l3_none_end` | every cell from the floor up passes, or is a control its law cannot power | floor 10 (raised: 10); 12 red rows | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_survival/arm_mean_always_never` | key | every `arm_mean_always_never` cell of the `ltmle_in_sample` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 181 red rows, 116 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_survival/arm_mean_static` | key | every `arm_mean_static` cell of the `ltmle_in_sample` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 56 red rows, 62 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_survival/contrast_always_never` | key | every `contrast_always_never` cell of the `ltmle_in_sample` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 87 red rows, 55 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_survival/contrast_static` | key | every `contrast_static` cell of the `ltmle_in_sample` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 168 red rows, 122 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_survival/rule_contrast` | key | every `rule_contrast` cell of the `ltmle_in_sample` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 251 red rows, 96 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_survival/rule_mean` | key | every `rule_mean` cell of the `ltmle_in_sample` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 30 (raised: 30); 74 red rows, 54 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_survival/stochastic_contrast` | key | every `stochastic_contrast` cell of the `ltmle_in_sample` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 40 (raised: 40); 193 red rows, 116 cells not decided | reported |
| `few_cluster_reference` | `ltmle_in_sample/k3_l3_none_survival/stochastic_mean` | key | every `stochastic_mean` cell of the `ltmle_in_sample` fits on `k3_l3_none_survival` | every cell from the floor up passes, or is a control its law cannot power | floor 16 (raised: 16); 15 red rows, 54 cells not decided | reported |
<!-- /generated -->

## Red-cell route

The study is registered under `reporting`, and the route was declared before the run. The
[red-cell ledger](red-cells.md) holds the study by key. `X54-cluster-floor` owns the red rows of the two
measured always-against-never contrasts, and `X54-estimand-floor` owns the others.

A red interval below the floor reads as availability or as a finite-sample miss, and a red IID control as control
power. A red control that fails only an unlicensed first clause reads as `control unpowered by law`. Any other red at or
above a floor would be a suspected defect, and there is none.

Of the 111,488 decided cells, 97,092 pass and 14,396 are red, each red below its key's floor. In 8,599 of the
passing cells the control alone reads red, because its law cannot power it. The owners hold 31,540 red rows. 13,396 are
rows of the shipped interval. 18,144 are rows of its IID control, and 10,085 of these fail only an unlicensed first
clause. In 5,257 of the other rows, the row showed no failure of its own when the cell's other row decided it.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 8000 | primary replications |
| `n` | 400 | rows per primary replication |
| `independent_tests_passed` | 1 | truth tests passing |
| `independent_tests_total` | 1 | truth tests reported |
| `property_cells_passed` | 191436 | gated property cells passing |
| `property_cells_total` | 222976 | gated property cells reported |
| `max_standardized_bias` | 0.0043 | largest primary standardized bias |
| `min_coverage` | 0.9433 | lowest primary coverage |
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

- **30 designs.** A panel of four nodes, a node of four levels, or mixed level counts reads 40 clusters.
- **Measured plans.** A rule or stochastic plan followed less often than the measured ones, and a shift
  above 0.478 of the dose's standard deviation, reads 40.
- **Two truncation settings.** An estimated mechanism was fitted under `g_bounds="auto"` alone. A smaller fixed bound
  reads 40 unless every mechanism factor is declared known.
- **One stochastic plan.** The study ran one density. A density that assigns any probability above its largest
  ($\mathrm{expit}(1.2) \approx 0.7685$), or that rows follow less often, reads 40. Within those two conditions
  the variance of the weights can still exceed the measured one. A plan that gives everyone 0.768 is the clearest case.
- **Rules and static plans have separate floors.** A rule's floor can lie below a static plan's on the same
  design, such as 20 against 40 for the cross-fitted `k3_l3_none_end` means. A rule that is nearly constant is
  then closer to the static plan than its floor says.
- **Curves by iterated means.** `survival_model="hazard"` and `isotonic=True` were not fitted and read 40.
- **Parametric learners.** Every nuisance is a main-terms GLM, a correctly specified parametric model or the
  law's own mechanism.
- **Binary outcomes and events, no weights.** The laws carry no sampling weights, and cluster size does not
  depend on the outcome.
- **No comparator yet.** The comparator runs are pending.

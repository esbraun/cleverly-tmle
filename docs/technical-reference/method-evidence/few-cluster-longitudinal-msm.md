# The clustered interval floors of longitudinal working models

This study sets the clustered interval floor of the coefficients that a longitudinal `LTMLE` fit reports under
`msm=`, on each of 30 panel designs and for the identity, log and logit links. A floor is the smallest cluster count
from which an estimate's interval carries no few-cluster label. This is part (l) of X54, study S-l3.

The laws, the mechanisms, the cluster counts and the pass rule are those of S-l2,
[the clustered interval floors of the longitudinal designs](few-cluster-longitudinal-designs.md), which measures the
plan means and contrasts. This page says what differs and what was read.

The study counts clusters. A fit compares its rounded effective number of clusters with the floor. Its
reference is $t$ on $\max(K_{df}-2, 1)$ degrees of freedom, which is $J-2$ for equal clusters, and normal
when both rounded effective counts reach 40. With unequal clusters the effective number is smaller, so a
fit can need more clusters than the floor ([few clusters](../inference.md#few-clusters)).

No comparator has been run. R `ltmle` evidence for these designs is pending, so nothing on
this page is comparator-backed. The publication policy is `reporting`. The floors are the working-model entries of
`LONGITUDINAL_ESTIMAND_FLOORS`, and
`tests/unit/test_few_cluster_longitudinal_committed_record.py` recomputes them from the committed record.

| part | what it is | status |
| --- | --- | --- |
| primary | cross-fitted `LTMLE` with the declared mechanism and the identity link at 10 clusters of 40 rows on `k2_l2_censored_end`, 8,000 replications: the coefficient of the treated share of the nodes | the [accuracy table](#accuracy-against-known-truth) |
| property family `few_cluster_reference` | 180 keys (fit family, design, link), read at 1,000 to 8,000 draws per configuration: each coefficient's shipped interval and its IID control | the [key table](#theory-properties); the cells are in `properties.csv` |
| comparator runs | none | pending |

## The floors

A design's name gives its nodes, levels, censoring and outcome: `k2_l3_censored_end` has two nodes of
three levels, realized censoring and an end-of-study outcome, and `lc` marks a continuous dose. One entry covers
every coefficient of a model with that link. An entry of 40 means that no count below 40 passed from
there on, so the coefficients read `experimental` below 40 clusters.

[Floors of `LTMLE` estimates](../inference.md#floors-of-ltmle-estimates) says which models, plans and weights the
entries cover. A floor decides only the few-cluster label. The estimate's support label also needs a study of that kind
of fit, and most of these fits have none.

### In-sample `LTMLE`

| design | `msm_identity` | `msm_log` | `msm_logit` |
| --- | --- | --- | --- |
| `k1_l2_none_end` | 12 | 12 | 12 |
| `k1_l2_censored_end` | 6 | 6 | 7 |
| `k1_l3_none_end` | 6 | 6 | 6 |
| `k1_l3_censored_end` | 6 | 6 | 6 |
| `k2_l2_none_end` | 6 | 6 | 6 |
| `k2_l2_censored_end` | 6 | 6 | 6 |
| `k2_l3_none_end` | 30 | 30 | 11 |
| `k2_l3_censored_end` | 39 | 30 | 20 |
| `k3_l2_none_end` | 20 | 17 | 9 |
| `k3_l2_censored_end` | 30 | 19 | 14 |
| `k3_l3_none_end` | 40 | 40 | 40 |
| `k3_l3_censored_end` | 40 | 40 | 40 |
| `k2_l2_none_survival` | 12 | 12 | 11 |
| `k2_l2_censored_survival` | 12 | 12 | 12 |
| `k2_l3_none_survival` | 30 | 20 | 20 |
| `k2_l3_censored_survival` | 30 | 30 | 30 |
| `k3_l2_none_survival` | 30 | 30 | 30 |
| `k3_l2_censored_survival` | 30 | 30 | 30 |
| `k3_l3_none_survival` | 40 | 40 | 40 |
| `k3_l3_censored_survival` | 40 | 40 | 40 |
| `k2_l2_none_competing` | 30 | 30 | 30 |
| `k2_l2_censored_competing` | 39 | 30 | 30 |
| `k2_l3_none_competing` | 40 | 40 | 40 |
| `k2_l3_censored_competing` | 40 | 40 | 40 |
| `k3_l2_none_competing` | 40 | 40 | 40 |
| `k3_l2_censored_competing` | 40 | 40 | 40 |
| `k3_l3_none_competing` | 40 | 40 | 40 |
| `k3_l3_censored_competing` | 40 | 40 | 40 |
| `k1_lc_none_end` | 6 | 7 | 6 |
| `k2_lc_censored_end` | 6 | 6 | 6 |

### Cross-fitted `LTMLE`

| design | `msm_identity` | `msm_log` | `msm_logit` |
| --- | --- | --- | --- |
| `k1_l2_none_end` | 5 | 5 | 6 |
| `k1_l2_censored_end` | 5 | 5 | 6 |
| `k1_l3_none_end` | 5 | 5 | 5 |
| `k1_l3_censored_end` | 5 | 5 | 5 |
| `k2_l2_none_end` | 5 | 5 | 5 |
| `k2_l2_censored_end` | 5 | 6 | 6 |
| `k2_l3_none_end` | 20 | 15 | 8 |
| `k2_l3_censored_end` | 30 | 16 | 8 |
| `k3_l2_none_end` | 15 | 10 | 10 |
| `k3_l2_censored_end` | 17 | 8 | 13 |
| `k3_l3_none_end` | 40 | 40 | 40 |
| `k3_l3_censored_end` | 40 | 40 | 40 |
| `k2_l2_none_survival` | 11 | 12 | 11 |
| `k2_l2_censored_survival` | 12 | 12 | 12 |
| `k2_l3_none_survival` | 20 | 20 | 20 |
| `k2_l3_censored_survival` | 30 | 30 | 30 |
| `k3_l2_none_survival` | 30 | 30 | 30 |
| `k3_l2_censored_survival` | 30 | 30 | 30 |
| `k3_l3_none_survival` | 40 | 40 | 40 |
| `k3_l3_censored_survival` | 40 | 40 | 40 |
| `k2_l2_none_competing` | 30 | 30 | 30 |
| `k2_l2_censored_competing` | 39 | 30 | 30 |
| `k2_l3_none_competing` | 40 | 40 | 40 |
| `k2_l3_censored_competing` | 40 | 40 | 40 |
| `k3_l2_none_competing` | 40 | 40 | 40 |
| `k3_l2_censored_competing` | 40 | 40 | 40 |
| `k3_l3_none_competing` | 40 | 40 | 40 |
| `k3_l3_censored_competing` | 40 | 40 | 40 |
| `k1_lc_none_end` | 5 | 6 | 5 |
| `k2_lc_censored_end` | 5 | 5 | 5 |

**Entries above the measured floor.** The study read one working model. Under the identity link, a model with one
coefficient per plan reports the plan means and their differences themselves, with the same intervals. An identity
entry is therefore at least the largest entry of the design's plan means and contrasts, and that raises five entries.
On one binary node the intercept of the measured model is the mean under never on the link's scale. In sample
[`few-cluster-arm-means`](few-cluster-arm-means.md) read that mean red at 11 clusters, on a law that this study did not
run, so all three links take its entry of 12.

| fit | design | kind | measured here | entry |
| --- | --- | --- | --- | --- |
| in-sample | `k1_l2_none_end` | `msm_identity` | 6 | 12 |
| in-sample | `k1_l2_none_end` | `msm_log` | 6 | 12 |
| in-sample | `k1_l2_none_end` | `msm_logit` | 6 | 12 |
| in-sample | `k2_l3_censored_end` | `msm_identity` | 30 | 39 |
| cross-fitted | `k2_l3_none_end` | `msm_identity` | 19 | 20 |
| cross-fitted | `k2_l3_censored_end` | `msm_identity` | 20 | 30 |
| cross-fitted | `k3_l2_censored_end` | `msm_identity` | 15 | 17 |

## Floors set by refused fits

`LTMLE` refuses a `msm=` fit when, for one plan at one horizon, every follower at risk has the same outcome, for example
no event yet. The coefficients are defined over all the plans together, so the study could not drop the plan and refit
the rest. That would estimate other coefficients. The whole draw is lost, a lost draw counts as a miss, and a cell with
more than 1% of its draws lost is red. 187,912 estimates of single draws were lost this way.

On 90 of the 96 keys of the survival and competing-risks designs, every red cell that decides the floor has more than
1% of its fits refused, and no cell with fewer refusals is red at any count that was decided. **These floors say
where the fit starts to run reliably. They do not say that a fit that runs has a poor interval below them.** The other
six keys have a red cell at the deciding count that lost at most 1%, with a coverage of 0.901 to 0.908 that is not shown
to be at least 0.90:

| design | in-sample kinds | cross-fitted kinds |
| --- | --- | --- |
| `k2_l2_none_survival` | `msm_identity`, `msm_log` | `msm_log` |
| `k2_l2_censored_competing` | `msm_identity` | `msm_identity` |
| `k2_l3_none_survival` | `msm_identity` | none |

At the count that decides each of the 90 floors, coverage among the fits that ran is clearly below 0.90 (upper 99%
limit) in some cell on only five keys, all in sample at 39 clusters: the three links of `k3_l3_censored_competing`,
`msm_logit` of `k3_l3_censored_survival` and `msm_identity` of `k3_l3_none_competing`. That reading is
descriptive, because the draws that ran are a selected set. The refused share at 39 clusters goes up to 77% on
`k3_l3_censored_competing`, 59% on `k3_l3_none_competing` and 15% on `k3_l3_censored_survival`. It is 2% to 8.4% on
the other designs that read 40.

On the end-of-study designs one floor rests on refusals alone, the cross-fitted `msm_identity` of `k2_l2_censored_end`,
and it is the family's smallest count, 5.

**Where the floors reach 40.** 60 of the 180 keys read 40, on ten designs: the six with three nodes of three levels,
and the competing-risks designs `k2_l3_none`, `k2_l3_censored`, `k3_l2_none` and `k3_l2_censored`. The two
end-of-study designs among them, `k3_l3_none_end` and `k3_l3_censored_end`, almost never refuse a fit. There the
interval itself fails: coverage at 39 clusters is 0.76 to 0.89 in the red cells.

**Bias of a log or logit coefficient.** On 10 keys the cell that decides the floor fails the bias test and not coverage,
which is 0.937 to 0.979 there. All are end-of-study designs, eight with the logit link and two the log link of
`k1_lc_none_end`. Two more, the cross-fitted `msm_log` of `k2_l2_censored_end` and `msm_logit` of `k2_l3_none_end`, have
only a standard error that is too wide or, on the first, too close to the IID one. The estimator targets the working model through a nonlinear link, so its error on the coefficient's
scale has a mean of order $1/J$.

## What was fitted

The laws are in `tests/studies/clustered_panel_laws.py`, on this study's own seeds. The clusters, size laws, cluster
counts, folds, learners and truncation settings are
[S-l2's](few-cluster-longitudinal-designs.md#what-was-fitted). Each draw is fitted once per family, mechanism and link,
in sample from 6 clusters and cross-fitted from 4, at every count to 20 and at 30 and 39. A floor passes only when
both mechanisms and both size laws pass, for every coefficient.

**Working models.** On a categorical design the terms are

$$
m\{E(Y^d_t \mid W)\} = \beta_0 + \beta_1 s_d + \beta_2 r_d + \beta_3 q_d + \beta_4 W_1 s_d \; (+\, \beta_5 t),
$$

where $m$ is the link, $s_d$ is the mean treatment level of a static plan over its nodes as a share of the top level,
$r_d$ marks the rule, $q_d$ marks the stochastic plan, and the horizon term is on the curve designs only. The plans are never, always,
the static plan between them where one exists, the known rule that works with the treatment mechanism, and one
stochastic plan. The continuous designs read the natural course and shifts of 0.5 and -0.5, with the terms
$1, \delta, \delta^2, W_1, W_1\delta$. A competing-risks design reports the coefficients of each cause.

**Truth.** The population coefficients solve the working model's normal equations with
$E(Y^d_t \mid W)$ from the exact truths of S-l2, in closed form for the identity link and by Newton steps for the others.

**What the entries cover.** Every plan and row had the same projection weight, so a model with unequal weights reads
40. So does a model with another number of terms, or with a plan outside the measured range. A known rule or stochastic plan
must be followed at least as often as the bound of its design in `MEASURED_MODEL_PLANS`, and the bounds come from this
study's own pilot, which ran the rule that works with the mechanism and not the one that works against it. At each
count the bound's reading is the 5th percentile of the follow share, and the bound is the largest over the counts. So
some draws of the study's own rule and stochastic plan fall below it and read 40, most often at the smallest counts.

## How a cell passes

The four tests, their thresholds, the bound on lost fits, the looks and their exact operating figures are
[S-l2's](few-cluster-longitudinal-designs.md#how-a-cell-passes). Coverage counts a lost draw and a withheld interval as
misses. The table of
[pass probabilities](few-cluster-longitudinal-designs.md#how-a-cell-passes) applies here unchanged, because both studies
read the same critical counts.

The bias test can pass at a bias of exactly 0.25 SD with probability about 0.0054 for normal errors, not 0.005, because
its margin uses the estimated SD. In a replay of the looks with each cell's own corrected variance, 3 of 32,066 cells turn from
fail to pass. Each lies below a higher red of its key, so no floor moves. 93 cells pass at a neighbouring look, and 6
need a later look than their fit reached and pass there. With the variance that normal errors give, one cell turns from
pass to fail, the cross-fitted `msm_logit` of `k3_l2_none_end` at 6 clusters, below that key's floor of 10. The replay
left out 420 cells that a second run decided, and each of those fails another test.

A verdict comes from the first look that decides the cell and its figures come from the configuration's last look, as in
[S-l2](few-cluster-longitudinal-designs.md#two-replicate-counts). Only the verdicts gate.

## Cells without a verdict

A key's floor is the count above its highest red, so a cell at or below a clear red of its key cannot move the floor. The
study did not hold a configuration open for such cells.
Of the 91,218 cells, 32,385 have a verdict and 58,833 have none: 58,732 were never read, and 101 were read short of a
verdict. They belong to 135 keys. Lost fits take out every coefficient of a draw at once, so most counts below a floor
on the curve designs were settled in the pilot.

These cells are *not decided*: they are neither a pass nor a red. `property-not-decided.csv` lists each one
with its draws and the red that decided its key, and the [key table](#theory-properties) counts them.

On `k2_l2_none_survival` the pilot's red at 10 clusters came from refused fits, and passed in the run. That left 420
cells at 4 to 10 clusters with neither a verdict nor a standing red. A second run on the same declaration and seeds decided all of
them, all red, and the floors of that design are 11 or 12.

## The first control clause

The first clause can pass only where the IID standard error is well below the cluster one
([S-l2](few-cluster-longitudinal-designs.md#the-first-control-clause)). In the pilot, 91 of the 360 combinations of key
and size law licensed no coefficient for it. A stronger cluster latent supplied 12 of these. The other 79, on 45 keys, take the
terminal rule: on that size law the clause is reported and moves no floor, and the floor rests on the shipped interval's
coverage and bias and on the second clause.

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

`properties.csv` marks 6,074 of the 32,385 decided cells `heavy`, by
[S-l2's rule](few-cluster-longitudinal-designs.md#heavy-tailed-standard-errors). Such a cell could pass only at 8,000 draws, and
the readings of its two control clauses are unreliable. 1,096 of the marked cells are red, each below its key's floor.

**No truncation label.** A `msm=` coefficient carries no `"truncated_cumulative_plugin"` status: the fit's truncation is
not traced to a coefficient, so no interval was withheld for it and the entries say nothing about it. The withheld
intervals here come from unequal clusters whose effective number is below 3, at 4 or 5 clusters
(`"no_cluster_variance_plugin"`).

## Accuracy against known truth

<!-- generated: accuracy -->
<!-- /generated -->

## Agreement with the canonical implementation

None claimed. No canonical implementation is compared, because the comparator runs are pending.
[0/0 external comparisons; the row rests on the other two columns]

## Theory properties

One row per floor key: the key's measured floor, its route, its red cells and its cells without a verdict.
Every decided cell is in the committed `properties.csv` as two rows, the shipped interval and its IID control, and the
red counts here are rows.

<!-- generated: properties -->
<!-- /generated -->

## Red-cell route

The study is registered under `reporting`, and the route was declared before the run. The
[red-cell ledger](red-cells.md) holds the study by key, and `X54-estimand-floor` owns every red row.

A red interval below the floor reads as availability or as a finite-sample miss, and a red IID control as control
power. A red control that fails only an unlicensed first clause reads as `control unpowered by law`. Any other red at or
above a floor would be a suspected defect, and there is none.

Of the 32,385 decided cells, 27,129 pass and 5,256 are red, each red below its key's floor. In 8,717 of the
passing cells the control alone reads red, because its law cannot power it. The owner holds 19,001 red rows. 5,233 are
rows of the shipped interval. 13,768 are rows of its IID control, and 8,993 of these fail only an unlicensed first
clause. In 184 of the other rows, the row showed no failure of its own when the cell's other row decided it.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 8000 | primary replications |
| `n` | 400 | rows per primary replication |
| `independent_tests_passed` | 1 | truth tests passing |
| `independent_tests_total` | 1 | truth tests reported |
| `property_cells_passed` | 45769 | gated property cells passing |
| `property_cells_total` | 64770 | gated property cells reported |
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

- **One working model per design.** The entries cover five terms, or six on a curve. A model with another number of terms
  reads 40 clusters. One with the same number but other terms takes the entry, and only the measured terms were run.
- **Constant projection weights.** A model whose `weights=` differ across plans or rows reads 40.
- **Measured plans.** Every plan of the model must be static, a known rule or density inside the measured range, or a shift of at most
  0.478 of the dose's standard deviation. A panel of four nodes, a node of four levels, or mixed level counts reads 40.
- **A floor from refused fits depends on the event rate.** Rarer events refuse more fits, and commoner events fewer, at the same cluster
  count. A refused fit gives an error and no interval.
- **No truncation label**, as [above](#heavy-tailed-standard-errors-and-withheld-intervals). Read the fit's truncation
  diagnostics beside a coefficient.
- **Two truncation settings.** An estimated mechanism was fitted under `g_bounds="auto"` alone. A smaller fixed bound
  reads 40 unless every mechanism factor is declared known.
- **Curves by iterated means.** `survival_model="hazard"` and `isotonic=True` were not fitted and read 40.
- **Parametric learners.** Every nuisance is a main-terms GLM, a correctly specified parametric model or the
  law's own mechanism.
- **Binary outcomes and events, no sampling weights.** Cluster size does not depend on the outcome.
- **No comparator yet.** The comparator runs are pending.

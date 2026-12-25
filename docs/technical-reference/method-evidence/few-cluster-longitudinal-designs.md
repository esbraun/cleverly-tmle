# The clustered interval floors of the longitudinal designs

This study sets the clustered interval floor of the estimates that a longitudinal `LTMLE` fit reports,
on each of 30 panel designs. A floor is the smallest positive-mass cluster count from which an
estimate's interval on $t_{J-2}$ carries no few-cluster label ([few
clusters](../inference.md#few-clusters)). It is part (l) of X54, study S-l2.

The estimates are the static, rule, stochastic and shift means and their contrasts. The designs have 1
to 3 treatment nodes, two or three treatment levels or a continuous dose, no censoring or monotone
censoring, and an end-of-study, survival or competing-risks outcome. Working-model coefficients are
not measured here.

No comparator has been run. R `ltmle` or `lmtp` evidence for these designs is pending, so nothing on
this page is comparator-backed. The publication policy is `reporting`. The floors are the entries of
`LONGITUDINAL_ESTIMAND_FLOORS`, and
`tests/unit/test_few_cluster_longitudinal_committed_record.py` recomputes them from the committed record.

| part | what it is | status |
| --- | --- | --- |
| primary | cross-fitted `LTMLE` with the declared mechanism at 10 clusters of 40 rows on `k2_l2_censored_end`, 8,000 replications: the known rule against never | the accuracy table below |
| property family `few_cluster_reference` | 448 keys (fit family, design, kind), read at 1,000 to 8,000 draws per configuration: each estimate's shipped interval and its IID control | the key table below; the cells are in `properties.csv` |
| comparator runs | none | pending |

## The floors

A design's name gives its nodes, levels, censoring and outcome: `k2_l3_censored_end` has two nodes of
three levels, realized censoring and an end-of-study outcome, and `lc` marks a continuous dose. "none"
marks a kind that the design does not have. An entry of 40 means that no count below 40 passed from
there on, so the estimate reads `experimental` below 40 clusters.

[Floors of `LTMLE` estimates](../inference.md#floors-of-ltmle-estimates) says what each kind covers and
which rules, stochastic plans and shifts are inside the measured range. A floor decides only the
few-cluster label. The estimate's support label also needs a study of that kind of fit, and most of
these fits have none.

### In-sample `LTMLE`

| design | `contrast_always_never` | `arm_mean_always_never` | `contrast_static` | `arm_mean_static` | `rule_contrast` | `rule_mean` | `stochastic_contrast` | `stochastic_mean` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `k1_l2_none_end` | 6 | 12 | none | none | 6 | 6 | 6 | 6 |
| `k1_l2_censored_end` | 6 | 6 | none | none | 6 | 6 | 6 | 6 |
| `k1_l3_none_end` | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 |
| `k1_l3_censored_end` | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 |
| `k2_l2_none_end` | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 |
| `k2_l2_censored_end` | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 |
| `k2_l3_none_end` | 15 | 30 | 12 | 12 | 16 | 20 | 30 | 6 |
| `k2_l3_censored_end` | 19 | 39 | 16 | 15 | 30 | 30 | 39 | 6 |
| `k3_l2_none_end` | 11 | 20 | 11 | 16 | 10 | 14 | 16 | 6 |
| `k3_l2_censored_end` | 16 | 30 | 16 | 20 | 16 | 30 | 30 | 6 |
| `k3_l3_none_end` | 40 | 40 | 40 | 40 | 40 | 39 | 40 | 10 |
| `k3_l3_censored_end` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 39 |
| `k2_l2_none_survival` | 7 | 8 | 7 | 6 | 7 | 7 | 6 | 6 |
| `k2_l2_censored_survival` | 7 | 8 | 7 | 7 | 7 | 7 | 6 | 6 |
| `k2_l3_none_survival` | 9 | 13 | 9 | 8 | 17 | 20 | 13 | 6 |
| `k2_l3_censored_survival` | 12 | 19 | 12 | 11 | 30 | 30 | 16 | 6 |
| `k3_l2_none_survival` | 8 | 11 | 9 | 12 | 9 | 17 | 6 | 6 |
| `k3_l2_censored_survival` | 9 | 19 | 10 | 30 | 18 | 30 | 18 | 6 |
| `k3_l3_none_survival` | 40 | 40 | 40 | 40 | 40 | 30 | 40 | 16 |
| `k3_l3_censored_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l2_none_competing` | 7 | 12 | 10 | 12 | 11 | 12 | 6 | 6 |
| `k2_l2_censored_competing` | 7 | 13 | 10 | 13 | 13 | 13 | 7 | 6 |
| `k2_l3_none_competing` | 7 | 15 | 7 | 13 | 39 | 17 | 8 | 6 |
| `k2_l3_censored_competing` | 9 | 14 | 7 | 14 | 39 | 30 | 16 | 6 |
| `k3_l2_none_competing` | 8 | 13 | 11 | 13 | 13 | 13 | 9 | 6 |
| `k3_l2_censored_competing` | 8 | 13 | 12 | 13 | 14 | 14 | 10 | 6 |
| `k3_l3_none_competing` | 40 | 40 | 40 | 40 | 40 | 30 | 40 | 16 |
| `k3_l3_censored_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |

| design | `policy_contrast` | `policy_mean` |
| --- | --- | --- |
| `k1_lc_none_end` | 6 | 6 |
| `k2_lc_censored_end` | 6 | 6 |

### Cross-fitted `LTMLE`

| design | `contrast_always_never` | `arm_mean_always_never` | `contrast_static` | `arm_mean_static` | `rule_contrast` | `rule_mean` | `stochastic_contrast` | `stochastic_mean` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `k1_l2_none_end` | 5 | 5 | none | none | 5 | 5 | 5 | 5 |
| `k1_l2_censored_end` | 5 | 5 | none | none | 5 | 5 | 5 | 5 |
| `k1_l3_none_end` | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| `k1_l3_censored_end` | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| `k2_l2_none_end` | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| `k2_l2_censored_end` | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| `k2_l3_none_end` | 7 | 20 | 7 | 5 | 11 | 12 | 17 | 5 |
| `k2_l3_censored_end` | 11 | 30 | 9 | 8 | 17 | 18 | 20 | 5 |
| `k3_l2_none_end` | 5 | 14 | 6 | 5 | 6 | 7 | 10 | 5 |
| `k3_l2_censored_end` | 8 | 17 | 9 | 10 | 9 | 11 | 15 | 5 |
| `k3_l3_none_end` | 40 | 40 | 40 | 30 | 40 | 20 | 40 | 14 |
| `k3_l3_censored_end` | 40 | 40 | 40 | 40 | 40 | 30 | 40 | 40 |
| `k2_l2_none_survival` | 7 | 7 | 7 | 6 | 7 | 7 | 5 | 5 |
| `k2_l2_censored_survival` | 8 | 8 | 8 | 7 | 8 | 7 | 6 | 5 |
| `k2_l3_none_survival` | 11 | 13 | 11 | 8 | 17 | 18 | 11 | 7 |
| `k2_l3_censored_survival` | 14 | 16 | 14 | 10 | 30 | 30 | 14 | 8 |
| `k3_l2_none_survival` | 10 | 10 | 10 | 9 | 10 | 10 | 8 | 6 |
| `k3_l2_censored_survival` | 13 | 17 | 15 | 13 | 17 | 17 | 14 | 9 |
| `k3_l3_none_survival` | 40 | 40 | 40 | 40 | 40 | 30 | 40 | 30 |
| `k3_l3_censored_survival` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `k2_l2_none_competing` | 7 | 12 | 10 | 12 | 11 | 12 | 7 | 5 |
| `k2_l2_censored_competing` | 8 | 13 | 12 | 13 | 13 | 13 | 9 | 6 |
| `k2_l3_none_competing` | 10 | 15 | 11 | 12 | 30 | 16 | 10 | 7 |
| `k2_l3_censored_competing` | 13 | 14 | 13 | 14 | 39 | 30 | 13 | 9 |
| `k3_l2_none_competing` | 9 | 13 | 16 | 13 | 17 | 14 | 12 | 6 |
| `k3_l2_censored_competing` | 13 | 13 | 19 | 13 | 20 | 17 | 14 | 9 |
| `k3_l3_none_competing` | 40 | 40 | 40 | 40 | 40 | 30 | 40 | 30 |
| `k3_l3_censored_competing` | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |

| design | `policy_contrast` | `policy_mean` |
| --- | --- | --- |
| `k1_lc_none_end` | 5 | 5 |
| `k2_lc_censored_end` | 5 | 5 |

**The floors shipped before.** Four entries were measured by earlier studies on other laws, and this
study read them again: always against never and the two plan means, on `k1_l2_none_end` in sample
([`few-cluster-floor-tmle`](few-cluster-floor-tmle.md), [`few-cluster-arm-means`](few-cluster-arm-means.md)) and on
`k2_l2_censored_end` cross-fitted
([`few-cluster-floor-cross-fitted-ltmle`](few-cluster-floor-cross-fitted-ltmle.md),
[`few-cluster-arm-means-cross-fitted-ltmle`](few-cluster-arm-means-cross-fitted-ltmle.md)). None has a red cell at or
above its entry, so all four stay: 6 and 12 in sample, 5 and 5 cross-fitted.

**Where the floors reach 40.** 81 of the 448 keys read 40, all on the six designs with three nodes of three
levels. In each, a shipped interval fails coverage at 39 clusters. With both mechanisms estimated, half of those
failing cells withhold the interval on more than 19% of draws. On 50 of the 81 keys the interval also fails with the
mechanisms declared, where almost nothing is withheld, because its standard error is too small.

## What was fitted

The laws are in `tests/studies/clustered_panel_laws.py`, with the exact truth of every regimen. Clusters
hold 40 rows each, or 10 to 70 rows drawn independently of the data. A latent per cluster and first
treatment level moves the outcome, and on the curve designs a further latent moves each node's hazard.
Truths come from enumeration and quadrature, and a Monte Carlo test checks them.

Each draw is fitted once per family and mechanism, in sample from 6 clusters and with whole-cluster folds
($V = \min(5, J)$) from 4, at every count to 20 and at 30 and 39. The categorical designs run with the
treatment and censoring mechanisms declared, and again with both estimated. The continuous designs run
with the classifier ratio route only. A floor passes only when both mechanisms and both size laws pass.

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
at $z = 3.29$ from 3,000 draws on, and the last look uses $z = 2.584$. The chance of passing at a coverage
of exactly 0.90 stays 0.005, as in a run of fixed length:

| true coverage | pass probability, 8,000 fixed draws | pass probability, five looks |
| --- | --- | --- |
| 0.895 | 0.000027 | 0.000034 |
| 0.900 | 0.004998 | 0.005003 |
| 0.905 | 0.1467 | 0.1456 |
| 0.910 | 0.7086 | 0.7067 |
| 0.915 | 0.9873 | 0.9871 |

## Two replicate counts

A verdict comes from the first look that decides the cell (`decision_look` in `properties.csv`). Its figures
come from the configuration's last look (`replicates`), because a figure read at the deciding look is
pulled away from the threshold it crossed:

| true coverage | mean error of the figure at a deciding look of 1,000 draws |
| --- | --- |
| 0.925 | +0.010, 1.2 Monte Carlo standard errors |
| 0.95 | +0.0001 |

Only the verdicts gate. The figures are descriptive.

## Cells without a verdict

A key's floor is the count above its highest red. A cell at or below that red cannot move the floor, so
cells whose key already had a clear red in the pilot did not hold a configuration open, and many of them
were never read or stopped short of a verdict.
Of the 142,954 cells, 111,488 have a verdict and 31,466 have none: 29,179 were
never read, and 2,287 were read short of a verdict. They belong to 255 keys.

These cells are *not decided*: they are neither a pass nor a red. `property-not-decided.csv` lists each one
with its draws and the red that decided its key, and the key table below counts them. For those keys a
reader learns the floor, and does not learn which size law or mechanism fails below it. Figures of such
cells come from a stop that depended on the data.

## The first control clause

The first clause can fail only where the IID standard error understates the cluster one. The pilot read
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
standard errors have a kurtosis above 20, or that the pilot flagged for the same reason, could pass only at
8,000 draws. `properties.csv` marks it. It marks 21,175 of the 111,488 decided cells. 7,539 of them are red,
each below its key's floor.

## Withheld and lost intervals

**Withheld by truncation (positivity).** With an estimated mechanism, a fit whose cumulative probabilities
are truncated on more than 5% of a node's rows withholds the interval under
`"truncated_cumulative_plugin"`. A withheld interval counts as a miss in coverage. On the designs with
three nodes of three levels, about 0.05 of rows follow the top level at every node, so this reading and
not a wide or narrow interval sets many of the floors of 40 there.

**Lost fits.** When a regimen has no follower in a fold or at a node, `LTMLE` refuses the fit. The study
refits the draw without that regimen, so only the estimates that read it lose the draw.
395,750 estimates of single draws were lost this way or, rarely, because a GLM did not converge. In
1,328 cells the lost share exceeded the bound of 1%, and each such cell lies below its key's floor.

## Accuracy against known truth

<!-- generated: accuracy -->
<!-- /generated -->

## Agreement with the canonical implementation

None claimed. The comparator runs are pending. [0/0 external comparisons; the row rests on the other two columns]

## Theory properties

One row per floor key: the key's floor, its route, its red cells and its cells without a verdict.
Every decided cell is in the committed `properties.csv`.

<!-- generated: properties -->
<!-- /generated -->

## Red-cell route

The study is registered under `reporting`, and the route was declared before the run. The
[red-cell ledger](red-cells.md) holds the study by key. `X54-cluster-floor` owns the red cells of the two
measured always-against-never contrasts, and `X54-estimand-floor` owns the others.

A red reads as
availability or as a finite-sample miss below the floor, a red IID control as control power, and a red
control that fails only an unlicensed first clause as `control unpowered by law`. Any other red at or
above a floor would be a suspected defect. There is no such cell. The owners hold 31,540 red rows: 13,396 of the shipped interval, and
18,144 of its IID control, 10,085 of which fail only an unlicensed first clause. In 5,257 of the others the row
showed no failure of its own when the cell's other row decided it.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

The declared primary has not run yet.

## Limitations

- **30 designs.** A panel of four nodes, a node of four levels, or mixed level counts reads 40 clusters.
- **Measured plans.** A rule or stochastic plan followed less often than the measured ones, and a shift
  above 0.478 of the dose's standard deviation, reads 40.
- **One stochastic plan.** Its entries cover plans near the measured density.
- **Curves by iterated means.** `survival_model="hazard"` and `isotonic=True` were not fitted and read 40.
- **Parametric learners.** Every nuisance is a main-terms GLM, a correctly specified parametric model or the
  law's own mechanism.
- **Binary outcomes and events, no weights.** The laws carry no sampling weights, and cluster size does not
  depend on the outcome.
- **No comparator yet.** The comparator runs are pending.

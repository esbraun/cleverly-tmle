# Survey replicate-weight variances of LTMLE

**Recorded before** the row-block [`GLM`](../nuisance-learners.md) and the closed form of the hazard
walk's score scale (X137), which move numbers by rounding. Ten replicates on both versions are
bit-identical, so the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

This study validates the interval of `LTMLE` on a survey design declared with `replicates=`
([replicate weights](../replicate-weights.md#longitudinal-and-survival-fits)). It reads both
variance routes. The linearized route (L), the default, applies each replicate's weight
multipliers to the sum of the node influence curves. The refitted route (R),
`replicate_variance="refit"`, refits the in-sample `LTMLE` once per replicate, every node
regression and mechanism included. Each route's interval takes t on the design's degrees of
freedom.

No other implementation computes an LTMLE replicate variance, so the study has no comparator. An
R comparison of the variance arithmetic is a later, non-blocking run, and until it lands this is
Python property evidence with comparator runs pending. The publication policy is `gated`. Every
gated row passes, and every control fails its paired positive as declared.

| part | what it is | status |
| --- | --- | --- |
| primary | (L) BRR in sample on 31 strata of two PSUs, 1,000 replications: the always-treat and never-treat means and their difference | the accuracy table below. Every row passes |
| property family `replicate_variance` | 7 rows on one cell, at 5,600 draws: 4 positive arms and 3 controls | the tables below give the verdicts. Every row passes |
| comparator runs | none | an R comparison of the variance arithmetic follows in a later run. No implementation computes the LTMLE replicate interval |

## What was fitted

The law is a two-stage survey sample with a known truth, `S2Law` in
`tests/studies/replicate_weight_laws.py`. There are 31 strata of two PSUs, and each PSU samples
40 rows with replacement, with probability rising in a baseline covariate $W$, so
$n = 2{,}480$ and the design has 31 degrees of freedom. A PSU-level variable $V$ enters every
node, a stratum-level variable $S$ every node but the second treatment, and the treatment effects
vary with them, so the
PSUs carry dependence that an IID variance misses. The treatment is binary at two nodes. A binary
covariate is measured between them, and the outcome at the end is binary. Nothing is censored.

| configuration | fit | cell |
| --- | --- | --- |
| L31 | in sample (`n_folds=1`): logistic node regressions and mechanisms on each node's cells, all correctly specified | L31 |

The (L) arms read BRR and JKn off one fit per draw. The (R) arms refit on BRR and JKn. At two PSUs
per stratum, (L) JKn equals (L) BRR exactly by the linear identity, so the (L) JKn row checks that
identity and is not a second sample. No row certifies a learner, and the rows key the
configuration alone (X129). The law, cell, seeds and the declared reading are in
`tests/studies/replicate_weight_ltmle.py`, and `tests/unit/test_replicate_weight_ltmle_design.py`
recomputes them.

**Sizing.** A pilot of 4,000 (L) and 400 (R) draws on its own seed stream read `extend`: the (L)
centre was not yet known well enough to support a G0 pass of 0.90. Its declared extension, to
8,000 and 800 draws, read `declare`, with every positive arm's predictive G0 pass at least 0.99.
The property phase then ran at the declared 5,600 draws. The pilot files are committed under
`tests/canonical/replicate_weight_ltmle/pilot/`, and the manifest records their hashes.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a two-stage survey law with two binary treatment nodes, a binary time-varying covariate and a binary end-of-study outcome, 31 strata of two PSUs of 40 rows (n = 2,480); in-sample LTMLE with correctly specified logistic node regressions and mechanisms, the linearized BRR variance on t with the design df | `ate_regimen[always vs never]` | difference in mean outcome between the plans "treat at both times" against "treat at neither time" | `cleverly` | -0.0039 to 0.0027 | 0.9600 | 1.0254 | pass |
| a two-stage survey law with two binary treatment nodes, a binary time-varying covariate and a binary end-of-study outcome, 31 strata of two PSUs of 40 rows (n = 2,480); in-sample LTMLE with correctly specified logistic node regressions and mechanisms, the linearized BRR variance on t with the design df | `ey_regimen[always]` | mean outcome under the plan treat at both times | `cleverly` | -0.0043 to 0.0015 | 0.9500 | 1.0235 | pass |
| a two-stage survey law with two binary treatment nodes, a binary time-varying covariate and a binary end-of-study outcome, 31 strata of two PSUs of 40 rows (n = 2,480); in-sample LTMLE with correctly specified logistic node regressions and mechanisms, the linearized BRR variance on t with the design df | `ey_regimen[never]` | mean outcome under the plan treat at neither time | `cleverly` | -0.0028 to 0.0011 | 0.9640 | 1.0543 | pass |
<!-- /generated -->

## Agreement with the canonical implementation

None claimed. No canonical implementation is compared, because no other implementation computes
the LTMLE replicate-weight interval. The R comparison of the variance arithmetic is pending.
[0/0 external comparisons; the row rests on the other two columns]

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `replicate_variance` | `L31__cluster_ic_witness` | control | a two-stage survey law with two binary treatment nodes, a binary time-varying covariate and a binary end-of-study outcome, 31 strata of two PSUs of 40 rows (n = 2,480); in-sample LTMLE with correctly specified logistic node regressions and mechanisms: the PSU-clustered influence variance with no strata, paired with (L) BRR | the 99% lower end of the paired SE ratio at least 1.10 | SE ratio 1.1855 to 1.2457 | pass |
| `replicate_variance` | `L31__iid_control` | control | a two-stage survey law with two binary treatment nodes, a binary time-varying covariate and a binary end-of-study outcome, 31 strata of two PSUs of 40 rows (n = 2,480); in-sample LTMLE with correctly specified logistic node regressions and mechanisms: the influence variance with no clustering, paired with (L) BRR | the 99% upper end of the paired SE ratio below 0.80 | SE ratio 0.6512 to 0.6844 | pass |
| `replicate_variance` | `L31__jkn_with_jk1_constants` | control | a two-stage survey law with two binary treatment nodes, a binary time-varying covariate and a binary end-of-study outcome, 31 strata of two PSUs of 40 rows (n = 2,480); in-sample LTMLE with correctly specified logistic node regressions and mechanisms: the JKn replicates read with JK1's constants, paired with (L) JKn | the 99% lower end of the paired SE ratio above 1.20 | SE ratio 1.3410 to 1.4100 | pass |
| `replicate_variance` | `L31__linearized_brr` | positive | a two-stage survey law with two binary treatment nodes, a binary time-varying covariate and a binary end-of-study outcome, 31 strata of two PSUs of 40 rows (n = 2,480); in-sample LTMLE with correctly specified logistic node regressions and mechanisms: (L) on BRR | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9566 to 1.0056 | pass |
| `replicate_variance` | `L31__linearized_jkn` | positive | a two-stage survey law with two binary treatment nodes, a binary time-varying covariate and a binary end-of-study outcome, 31 strata of two PSUs of 40 rows (n = 2,480); in-sample LTMLE with correctly specified logistic node regressions and mechanisms: (L) on JKn | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9574 to 1.0054 | pass |
| `replicate_variance` | `L31__refit_brr` | positive | a two-stage survey law with two binary treatment nodes, a binary time-varying covariate and a binary end-of-study outcome, 31 strata of two PSUs of 40 rows (n = 2,480); in-sample LTMLE with correctly specified logistic node regressions and mechanisms: (R) on BRR | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9655 to 1.0165 | pass |
| `replicate_variance` | `L31__refit_jkn` | positive | a two-stage survey law with two binary treatment nodes, a binary time-varying covariate and a binary end-of-study outcome, 31 strata of two PSUs of 40 rows (n = 2,480); in-sample LTMLE with correctly specified logistic node regressions and mechanisms: (R) on JKn | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9588 to 1.0066 | pass |
<!-- /generated -->

| gate | rows | what it reads |
| --- | --- | --- |
| G0 | every positive | the 99% percentile-bootstrap interval of the SE ratio over the draws that show an interval, inside [0.93, 1.07] |
| G1 | every positive | the exact 99% lower end of coverage on t over every requested draw, a withheld refit or a lost draw a miss, at least 0.90 |
| G2 | every positive | the bias inside 0.25 empirical SD |
| paired control | the controls | the 99% interval of the paired SE ratio against its positive, on the side its rule names |

The JKn mutation reads the JKn replicates with JK1's constants. On two PSUs per stratum its ratio
to (L) JKn is exactly $\sqrt{2 \cdot 61/62}$ on every draw, so it is an arithmetic witness that
the constants are read, not a sampling property. The package's replicate-weight tests check the
constants themselves.

A refit can fail on a replicate. A BRR half-sample can separate a node's logistic regression, and
the fit then withholds that draw's interval. Such a draw counts as a miss in G1.

The (R) BRR arm
withheld 95 of 5,600 draws, inside the allowance of 106 that S1's rule gives at its 1.5% rate.
`RED_READING` names the 1.25% share the review stream measured, but the allowance the study
computes is S1's. The observed share, 1.70%, is above both rates, so (R) BRR fails on this law
somewhat more often than planned, and G1 counts every such draw as a miss. The (R) JKn arm
withheld none. No code checks the allowance; the declared reading does.

## The declared red-cell reading

The reading was declared before the run, in `RED_READING` in
`tests/studies/replicate_weight_ltmle.py`, and the manifest records it:

- **Finite-sample red.** A red G0 row is finite-sample only when its interval meets
  $[c_4(31)(1 - a), c_4(31)(1 + a)] = [0.967, 1.017]$ with $a = 0.025$, its coverage interval
  reaches 0.95, and no defect is found.
- **Withdrawn (R) row.** A red (R) arm with a green (L) BRR row, and no defect found, withdraws
  that type's (R) row.
- **Identity.** (L) JKn's verdict is (L) BRR's. A difference between them is a defect.
- **Withheld.** An (R) arm whose withheld draws exceed its allowance is a defect suspect.
- **Defect suspect.** A red control, or any other red, is a defect suspect.

No row is red, so none of these outcomes arises.

## Reported readings

These readings carry no verdict.

- **Simultaneous band.** The t-referenced band over the two means and their difference covers at
  about the nominal rate on each positive arm. A replicate fit reports no default band, so no
  row licenses one.
- **Normal reference.** Coverage on the normal reference instead of t on the design df runs about
  one point lower on each positive arm.
- **Refit against linearized.** The paired ratio of the (R) SE over the (L) SE is 1.008 on BRR
  and 1.001 on JKn. With correctly specified parametric node models the two routes nearly agree,
  so this study does not show that the refit refits the nuisances. The exact check of that is
  `test_t24_jk1_refits_are_the_delete_one_psu_refits` in
  `tests/unit/test_replicate_weights_longitudinal.py`, which matches each JK1 refit to the fit
  with that PSU deleted.

## Red-cell route

The study is registered under `gated`. The red-cell readings and every outcome's route were
declared before the run in `tests/studies/replicate_weight_ltmle.py` and
`tests/canonical/replicate_weight_ltmle/regenerate.py`.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | primary replications |
| `n` | 2480 | observations per replication |
| `independent_tests_passed` | 3 | truth tests passing |
| `independent_tests_total` | 3 | truth tests reported |
| `property_cells_passed` | 7 | gated property cells passing |
| `property_cells_total` | 7 | gated property cells reported |
| `max_standardized_bias` | 0.0404 | largest primary standardized bias |
| `min_coverage` | 0.9500 | lowest primary coverage |
| `properties[replicate_variance/L31__linearized_brr]:se_ratio` | 0.9807 | SE ratio of (L) BRR |
| `properties[replicate_variance/L31__refit_brr]:se_ratio` | 0.9908 | SE ratio of (R) BRR |
| `properties[replicate_variance/L31__refit_brr]:coverage` | 0.9273 | all-draw coverage of (R) BRR, withheld draws counted as misses |
| `properties[replicate_variance/L31__refit_jkn]:se_ratio` | 0.9819 | SE ratio of (R) JKn |
| `properties[replicate_variance/L31__refit_brr]:paired_se_ratio` | 1.0080 | (R) BRR over (L) BRR |
| `properties[replicate_variance/L31__refit_jkn]:paired_se_ratio` | 1.0012 | (R) JKn over (L) BRR |
| `properties[replicate_variance/L31__linearized_brr]:band_coverage` | 0.9409 | band coverage of (L) BRR, reported |
| `properties[replicate_variance/L31__linearized_brr]:coverage_normal` | 0.9348 | normal-reference coverage of (L) BRR, reported |
| `properties[replicate_variance/L31__iid_control]:paired_se_ratio` | 0.6809 | the IID control over (L) BRR |
| `properties[replicate_variance/L31__cluster_ic_witness]:paired_se_ratio` | 1.2386 | the cluster witness over (L) BRR |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | test size |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:bootstrap_replicates` | 10000 | bootstrap replications |
| `margin:standardized_bias` | 0.2500 | standardized-bias margin, G2's |
| `margin:coverage_floor` | 0.9000 | primary coverage floor and G1's floor |
| `margin:over_coverage_ceiling` | 0.9900 | descriptive overcoverage threshold |
| `margin:se_ratio_sanity_lower` | 0.8000 | primary SE-ratio lower screen |
| `margin:se_ratio_sanity_upper` | 1.2000 | primary SE-ratio upper screen |
| `margin:calibration_se_ratio_lower` | 0.9300 | G0's lower bound |
| `margin:calibration_se_ratio_upper` | 1.0700 | G0's upper bound |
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
| `margin:subject_failures_allowed` | 10 | the same bound, in primary replications |

## Limitations

- **One law and one layout.** Two binary treatment nodes, a binary covariate between them and a
  binary end-of-study outcome, static regimens, on 31 strata of two PSUs of 40 rows. More nodes,
  other outcomes, dynamic or stochastic regimens, censoring, survival and repeated outcomes read
  experimental. The rows also cover design df from 15 to 30, which the study did not measure:
  the replicate tier starts at `REPLICATE_DF_FLOOR`, set by the point study, and the `LTMLE`
  refit has no floor of its own.
- **Two replicate types.** BRR and JKn were measured, and at two PSUs per stratum (L) JKn equals
  (L) BRR. JKn with three or more PSUs per stratum, Fay, the bootstrap and JK1 on `LTMLE` read
  experimental.
- **In sample only.** Both routes were measured in sample with correctly specified parametric
  node regressions and mechanisms. A cross-fitted fit, and a fit with a flexible learner, read
  experimental.
- **LTMLE only.** `SDR` and incremental interventions read the linearized route on a replicate
  design, but no study measured them, so they read experimental.
- **Fixed weights.** A fit with `weights_estimated=True` reads experimental.
- **No comparator.** The R comparison of the variance arithmetic is pending.

## Scope of the checks

One two-stage survey law with two binary treatment nodes, a binary time-varying covariate and a
binary end-of-study outcome, 31 strata of two PSUs of 40 rows (n = 2,480, design df 31), no
censoring, in sample, correctly specified logistic node regressions and mechanisms, the
always-treat and never-treat means and their difference. Every gated cell passed over 5,600 draws:
the SE ratio's 99% interval inside [0.93, 1.07], the all-draw coverage's lower end above 0.90 at t
on the design df, and bias equivalence. The refit BRR arm withheld 95 of 5,600 draws
(quasi-separation of a half-sample), inside its allowance of 106. At two PSUs per stratum
linearized JKn equals linearized BRR exactly, so JKn with three or more PSUs per stratum, Fay, the
bootstrap, JK1, cross-fitting, censoring, survival and repeated outcomes, more nodes, SDR and IPSI
rest on the exact-law tests alone. The rows read design df from REPLICATE_DF_FLOOR (15) up, set by
the point study. S2 measured df 31 only, and the LTMLE refit has no floor of its own. Every row
has fixed weights. The R comparison is pending.

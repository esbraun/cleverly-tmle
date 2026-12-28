# Longitudinal blip projection: the learned cell's size ladder

**Recorded before** the [few-row correction](../inference.md#leverage-of-a-projection-coefficient)
of the blip coefficients (X319). A paired probe of the committed draws at both versions (545
intervals) moves the median standard error of a cell by at most 0.7 percent, moves no point
estimate and changes whether 2 intervals cover. Rescaling the committed standard error ratios by
that shift leaves every verdict as it is, so the result stands. Some of these fits now carry the
`sparse_arm_plugin` label.
The [recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). A paired screen of the first 17 draws of each cell
at both versions moves each estimate by less than 0.0001 standard errors and a cell's average
standard error by less than 0.01 percent, and changes the coverage of no interval, so the result
stands.

The run also predates the row-block [`GLM`](../nuisance-learners.md) and the closed form of the hazard
walk's score scale (X137), which move numbers by rounding. Ten replicates on both versions agree
within 3e-13 relative, so the result stands.

The run also predates a count of the rows behind a Student $t$ that skips curve values of
rounding size ([small-sample scale](../inference.md#small-sample-scale), X327). One replicate of every
phase on both versions moves the multiplier of an interval by at most 6e-4 relative, and ten
replicates of the primary phase change no coverage flag, so the result stands.

This reporting study places the learned cell N-sl of the
[blip projection study](blip-projection.md) on a size ladder. It refits N-sl's configuration, the
study Super Learner for every nuisance with five outer folds on law N, at $n$ = 1,000 and 2,000,
so the bias and the SE ratio can be read beside N-sl at $n$ = 4,000. It gates nothing: at 1,000
replications a 0.10 SD bias verdict would pass an exact estimator with probability 0.44, so the
rows are read for their numbers.
No canonical implementation is compared, because none targets the projection.

## What was fitted

| setting | value |
| --- | --- |
| primary | L-1000: 1,000 samples of 1,000 rows from law N, the five coefficients of nodes 1 and 2 |
| property cell | L-2000: 1,000 samples of 2,000 rows |
| fit | N-sl's `BlipProjection` fit with known weights $1 + 0.5 W_2$ |
| intervals | pointwise 95% Wald from the influence curve |

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law N, N-sl's fit at n = 1,000 | `blip_projection[A1:1.0:W2]` | node-1 blip projection at level 1, coefficient of W2 | `cleverly` | -0.0040 to 0.0185 | 0.9400 | 0.9746 | pass |
| law N, N-sl's fit at n = 1,000 | `blip_projection[A1:1.0:intercept]` | node-1 blip projection at level 1, intercept | `cleverly` | -0.0091 to 0.0064 | 0.9450 | 0.9786 | pass |
| law N, N-sl's fit at n = 1,000 | `blip_projection[A2:1.0:A1]` | node-2 blip projection at level 1, coefficient of A1 | `cleverly` | -0.0144 to -0.000915 | 0.9520 | 1.0255 | pass |
| law N, N-sl's fit at n = 1,000 | `blip_projection[A2:1.0:L2]` | node-2 blip projection at level 1, coefficient of L2 | `cleverly` | -0.0099 to 0.0036 | 0.9560 | 1.0290 | pass |
| law N, N-sl's fit at n = 1,000 | `blip_projection[A2:1.0:intercept]` | node-2 blip projection at level 1, intercept | `cleverly` | 0.0035 to 0.0159 | 0.9430 | 0.9962 | pass |
<!-- /generated -->

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `interval_calibration` | `a1_1_intercept__l_2000` | diagnostic | node-1 blip projection at level 1, intercept: law N, N-sl's fit at n = 2,000 | reported only | coverage 0.9191 to 0.9586, SE ratio 0.9312 to 1.0505 | reported |
| `interval_calibration` | `a1_1_w2__l_2000` | diagnostic | node-1 blip projection at level 1, coefficient of W2: law N, N-sl's fit at n = 2,000 | reported only | coverage 0.9400 to 0.9734, SE ratio 0.9582 to 1.0833 | reported |
| `interval_calibration` | `a2_1_a1__l_2000` | diagnostic | node-2 blip projection at level 1, coefficient of A1: law N, N-sl's fit at n = 2,000 | reported only | coverage 0.9365 to 0.9710, SE ratio 0.9707 to 1.0869 | reported |
| `interval_calibration` | `a2_1_intercept__l_2000` | diagnostic | node-2 blip projection at level 1, intercept: law N, N-sl's fit at n = 2,000 | reported only | coverage 0.9214 to 0.9602, SE ratio 0.9129 to 1.0244 | reported |
| `interval_calibration` | `a2_1_l2__l_2000` | diagnostic | node-2 blip projection at level 1, coefficient of L2: law N, N-sl's fit at n = 2,000 | reported only | coverage 0.9330 to 0.9685, SE ratio 0.9488 to 1.0666 | reported |
<!-- /generated -->

## Fitting failures

No fit failed at either size.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | primary replications |
| `n` | 1000 | observations per primary replication |
| `max_standardized_bias` | 0.1272 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9400 | lowest measured primary coverage |
| `properties[interval_calibration/a2_1_intercept__l_2000]:se_ratio` | 0.9656 | the SE ratio of node 2's intercept at n = 2,000, reported |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:standardized_bias` | 0.1000 | bias margin the reported rows are read against, in empirical standard deviations |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals, and the family level of the rule |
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
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 10 | the same bound, in primary replications |
| `margin:type_i_ceiling` | 0.1000 | the rate a size cell must bound |

## Limitations

| limit | what it means for use |
| --- | --- |
| a reporting record | no row gates. The ladder shows how N-sl's bias and SE ratio move with $n$; G66 rests on `blip-projection` |
| one law and one learner | law N and the study Super Learner only |

## Reproduction

`tests/canonical/blip_projection_ladder/regenerate.py` is the run; `--shard i/2` and `--merge`
split it. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/blip_projection_ladder/manifest.json)
records the commit, the seeds and the artifact hashes.

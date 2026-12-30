# The events of in-sample outcome regressions

**Recorded before** the row-block [`GLM`](../nuisance-learners.md) and the closed form of the hazard
walk's score scale (X137), which move numbers by rounding. Ten replicates on both versions are
bit-identical, so the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). A paired probe of 300 committed draws of each cell
that the screen marked, at both versions, moves each estimate by less than 0.0001 standard errors
and a cell's average standard error by less than 0.01 percent, and changes the coverage of no
interval; the committed rows, shifted by the probe's changes, keep every verdict, so the result
stands.

This study measures how many columns a logistic outcome regression of an in-sample point TMLE
(`cross_fit=False`) may hold when the outcome is rare. It checks the limit that the support label
reads: one column per 12.5 effective events or non-events, whichever are fewer. The limit comes from
the formula for the loss, not from this study. [Width of an in-sample outcome
model](../inference.md#width-of-an-in-sample-outcome-model) states the rule and its derivation. The
[study of rows and clusters](in-sample-design-width.md) covers common outcomes.

**No canonical implementation is compared.** The interval is the package's own, and each cell is read
against an exact truth. A zero-row equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| fit | `TMLE(cross_fit=False)` with one unpenalized logistic outcome regression, every other option at its default |
| laws | independent standard normal covariates that enter the logit through their scaled sum. `uneven` designs: about 6% of rows have the event, and few rows hold most of the residual variance. `rare` designs: about 2% of rows have the event |
| outcome regressions | correctly specified |
| mechanism | the treated share, with treatment randomized to half the rows |
| designs at the limit | 4, on 4,000 or 8,000 rows with 5 to 16 columns in a regression, R = 20,000 each |
| designs past the limit | 2 controls with 80 columns on 4,000 rows, which is exactly one column per 50 rows, R = 20,000 each |
| truth | Gauss-Hermite quadrature |
| primary budget | 2,800 replications of `uneven_4k` for the ATE and both arm means, on their own stream |
| calibration budget | the pooled rule of `tests/studies/repeated_sizing.py` on a pilot of 4,000 or 8,000 draws a design (`tests/studies/in_sample_design_width_events_pilot.csv`) |
| seeds | `seed=20267772` and `resampling_seed=20267773` |
| policy | gated: no red result was predicted |

The laws, designs, budgets, controls and seeds were fixed before the run.
`tests/unit/test_in_sample_design_width_events_design.py` recomputes the truths, the counted columns,
the events and the pass probabilities. The reading of a red cell was declared in
`tests/canonical/in_sample_design_width_events/regenerate.py`.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a correct logistic regression of an outcome with very uneven risks, 16 columns on 4,000 rows with about 239 events, treatment randomized to half the rows | `ate` | average treatment effect | `cleverly` | -0.000381 to 0.000227 | 0.9471 | 0.9780 | pass |
| a correct logistic regression of an outcome with very uneven risks, 16 columns on 4,000 rows with about 239 events, treatment randomized to half the rows | `ey0` | counterfactual mean under no treatment | `cleverly` | -0.000259 to 0.000186 | 0.9496 | 0.9951 | pass |
| a correct logistic regression of an outcome with very uneven risks, 16 columns on 4,000 rows with about 239 events, treatment randomized to half the rows | `ey1` | counterfactual mean under treatment | `cleverly` | -0.000360 to 0.000131 | 0.9525 | 1.0089 | pass |
<!-- /generated -->

## Theory properties

| family | what it asks | how it fails |
| --- | --- | --- |
| `interval_calibration` | at the limit, are the SE-ratio interval inside 0.93 to 1.07, the coverage interval inside 0.92 to 0.98 and the standardized bias inside $\pm 0.25$ | `narrow_past_limit`: the two designs past the limit must read an SE ratio below 0.98 |
| `inside_limit`, `label_supported` | does the label find the width inside its limit, and read `supported`, on at least 99% of the draws | the designs of `names_width` |
| `names_width` | does the label name the width on every completed fit past the limit | the designs of `inside_limit` |
| `arm_means` | readings with no verdict: the arm means at the limit | none |

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `arm_means` | `by_arm_8k__ey0` | diagnostic | a correct logistic regression of an outcome with very uneven risks within each arm, 13 columns on 8,000 rows with about 209 events in the arm that has fewer: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9451 to 0.9531, SE ratio 0.9982 | reported |
| `arm_means` | `by_arm_8k__ey1` | diagnostic | a correct logistic regression of an outcome with very uneven risks within each arm, 13 columns on 8,000 rows with about 209 events in the arm that has fewer: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9467 to 0.9546, SE ratio 0.9948 | reported |
| `arm_means` | `rare_4k__ey0` | diagnostic | a correct logistic regression of a rare outcome, 5 columns on 4,000 rows with about 86 events: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9466 to 0.9546, SE ratio 0.9983 | reported |
| `arm_means` | `rare_4k__ey1` | diagnostic | a correct logistic regression of a rare outcome, 5 columns on 4,000 rows with about 86 events: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9478 to 0.9556, SE ratio 1.0024 | reported |
| `arm_means` | `uneven_4k__ey0` | diagnostic | a correct logistic regression of an outcome with very uneven risks, 16 columns on 4,000 rows with about 239 events: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9475 to 0.9553, SE ratio 0.9975 | reported |
| `arm_means` | `uneven_4k__ey1` | diagnostic | a correct logistic regression of an outcome with very uneven risks, 16 columns on 4,000 rows with about 239 events: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9461 to 0.9540, SE ratio 0.9941 | reported |
| `arm_means` | `weighted_4k__ey0` | diagnostic | a correct logistic regression of an outcome with very uneven risks with sampling weights, 12 columns on 4,000 rows with about 192 effective events: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9438 to 0.9520, SE ratio 0.9923 | reported |
| `arm_means` | `weighted_4k__ey1` | diagnostic | a correct logistic regression of an outcome with very uneven risks with sampling weights, 12 columns on 4,000 rows with about 192 effective events: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9407 to 0.9490, SE ratio 0.9802 | reported |
| `inside_limit` | `by_arm_8k` | positive | a correct logistic regression of an outcome with very uneven risks within each arm, 13 columns on 8,000 rows with about 209 events in the arm that has fewer: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9989 to 0.9998 | pass |
| `inside_limit` | `rare_4k` | positive | a correct logistic regression of a rare outcome, 5 columns on 4,000 rows with about 86 events: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9954 to 0.9976 | pass |
| `inside_limit` | `uneven_4k` | positive | a correct logistic regression of an outcome with very uneven risks, 16 columns on 4,000 rows with about 239 events: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9949 to 0.9972 | pass |
| `inside_limit` | `weighted_4k` | positive | a correct logistic regression of an outcome with very uneven risks with sampling weights, 12 columns on 4,000 rows with about 192 effective events: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9989 to 0.9998 | pass |
| `interval_calibration` | `by_arm_8k__correctly_specified` | positive | a correct logistic regression of an outcome with very uneven risks within each arm, 13 columns on 8,000 rows with about 209 events in the arm that has fewer: the ATE interval | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9444 to 0.9525, SE ratio 0.9811 to 1.0066 | pass |
| `interval_calibration` | `rare_4k__correctly_specified` | positive | a correct logistic regression of a rare outcome, 5 columns on 4,000 rows with about 86 events: the ATE interval | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9498 to 0.9575, SE ratio 0.9909 to 1.0168 | pass |
| `interval_calibration` | `uneven_4k__correctly_specified` | positive | a correct logistic regression of an outcome with very uneven risks, 16 columns on 4,000 rows with about 239 events: the ATE interval | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9451 to 0.9532, SE ratio 0.9772 to 1.0027 | pass |
| `interval_calibration` | `weighted_4k__correctly_specified` | positive | a correct logistic regression of an outcome with very uneven risks with sampling weights, 12 columns on 4,000 rows with about 192 effective events: the ATE interval | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9400 to 0.9484, SE ratio 0.9640 to 0.9894 | pass |
| `label_supported` | `by_arm_8k` | positive | a correct logistic regression of an outcome with very uneven risks within each arm, 13 columns on 8,000 rows with about 209 events in the arm that has fewer: the share of draws whose ATE interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9989 to 0.9998 | pass |
| `label_supported` | `rare_4k` | positive | a correct logistic regression of a rare outcome, 5 columns on 4,000 rows with about 86 events: the share of draws whose ATE interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9954 to 0.9976 | pass |
| `label_supported` | `uneven_4k` | positive | a correct logistic regression of an outcome with very uneven risks, 16 columns on 4,000 rows with about 239 events: the share of draws whose ATE interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9949 to 0.9972 | pass |
| `label_supported` | `weighted_4k` | positive | a correct logistic regression of an outcome with very uneven risks with sampling weights, 12 columns on 4,000 rows with about 192 effective events: the share of draws whose ATE interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9989 to 0.9998 | pass |
| `names_width` | `rare_wide` | positive | a correct logistic regression of a rare outcome, 80 columns on 4,000 rows with about 86 events: the share of draws whose label names the width | every completed fit, and the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `names_width` | `uneven_wide` | positive | a correct logistic regression of an outcome with very uneven risks, 80 columns on 4,000 rows with about 239 events: the share of draws whose label names the width | every completed fit, and the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `narrow_past_limit` | `rare_wide` | control | a correct logistic regression of a rare outcome, 80 columns on 4,000 rows with about 86 events: the ATE interval | the SE-ratio interval must end below 0.98 | coverage 0.9342 to 0.9430, SE ratio 0.9270 to 0.9510 | pass |
| `narrow_past_limit` | `uneven_wide` | control | a correct logistic regression of an outcome with very uneven risks, 80 columns on 4,000 rows with about 239 events: the ATE interval | the SE-ratio interval must end below 0.98 | coverage 0.9247 to 0.9340, SE ratio 0.9094 to 0.9324 | pass |
<!-- /generated -->

## Result

Every gated cell passes, and no fit failed. At the limit the SE over the sampling SD lies between
0.9763 and 1.0036, and the ATE intervals cover between 0.9443 and 0.9538. The label keeps
`supported` on at least 99.62% of the draws. The arm means read ratios of 0.9802 to 1.0024.

The lowest ratio is `weighted_4k`, at 0.9763 with a 99% interval of 0.9640 to 0.9894. That interval
holds 0.98, the ratio that the limit allows, so the study neither confirms nor rules out a loss a
little above two percent there. The interval of `uneven_4k`, the design that the formula expects to
lose the most, runs from 0.9772 to 1.0027.

With 80 columns on 4,000 rows, which the limit on rows allows, the ratios fall to 0.9210 and 0.9386
and the intervals cover 0.9294 and 0.9387. The label names the width on every draw. So the count of
rows alone does not protect a fit of a rare outcome. Part of that loss, up to about 0.02, comes from
the rows and not from the events.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2800 | primary replications |
| `n` | 4000 | rows per primary replication |
| `independent_tests_passed` | 3 | truth tests passing |
| `independent_tests_total` | 3 | truth tests reported |
| `property_cells_passed` | 16 | gated property cells passing |
| `property_cells_total` | 16 | gated property cells reported |
| `max_standardized_bias` | 0.0226 | largest primary standardized bias |
| `min_coverage` | 0.9471 | lowest primary coverage |
| `properties[interval_calibration/weighted_4k__correctly_specified]:se_ratio` | 0.9763 | lowest SE ratio at the limit, sampling weights |
| `properties[interval_calibration/uneven_4k__correctly_specified]:se_ratio` | 0.9898 | the hard case at the limit |
| `properties[interval_calibration/by_arm_8k__correctly_specified]:se_ratio` | 0.9938 | a regression in each arm at the limit |
| `properties[interval_calibration/rare_4k__correctly_specified]:se_ratio` | 1.0036 | highest SE ratio at the limit |
| `properties[interval_calibration/weighted_4k__correctly_specified]:coverage` | 0.9443 | lowest coverage at the limit |
| `properties[interval_calibration/rare_4k__correctly_specified]:coverage` | 0.9538 | highest coverage at the limit |
| `properties[narrow_past_limit/uneven_wide]:se_ratio` | 0.9210 | 80 columns on 4,000 rows, uneven risks |
| `properties[narrow_past_limit/uneven_wide]:coverage` | 0.9294 | the same design |
| `properties[narrow_past_limit/rare_wide]:se_ratio` | 0.9386 | 80 columns on 4,000 rows, rare outcome |
| `properties[narrow_past_limit/rare_wide]:coverage` | 0.9387 | the same design |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | test size |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:bootstrap_replicates` | 10000 | bootstrap replications |
| `margin:standardized_bias` | 0.2500 | standardized-bias margin |
| `margin:coverage_floor` | 0.9000 | primary coverage floor |
| `margin:over_coverage_ceiling` | 0.9900 | descriptive overcoverage threshold |
| `margin:se_ratio_sanity_lower` | 0.8000 | primary SE-ratio lower screen |
| `margin:se_ratio_sanity_upper` | 1.2000 | primary SE-ratio upper screen |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration SE-ratio lower bound |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration SE-ratio upper bound |
| `margin:calibration_coverage_lower` | 0.9200 | calibration coverage lower bound |
| `margin:calibration_coverage_upper` | 0.9800 | calibration coverage upper bound |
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
| `margin:subject_failures_allowed` | 28 | the same bound, in primary replications |

## Limitations

- **The size of the loss.** The gate passes a design whose true SE ratio is .94, so it does not bound
  the loss at the two percent of the limit.
- **A few rows with uncertain outcomes.** The count of events does not bound the loss when most
  outcomes are almost settled and a small group of rows holds the variance.
- **Randomized treatment and a correct regression.** No cell pairs a rare outcome with confounding,
  with a wrong regression or with clusters.
- **Unpenalized logistic regression.** A penalized regression should lose less, and its columns are counted
  in full.
- **The ATE.** The arm means are reported. Ratios of rare risks take the same limit, unmeasured here.
- **At most 8,000 rows.** The limit is a fixed ratio, and theory gives no guarantee at a fixed ratio
  as the sample grows.
- **No comparator.**

## Reproduction

`tests/canonical/in_sample_design_width_events/regenerate.py` regenerates the study and states the run
form. It runs no reference process, because the study has no comparator. The manifest records the
seeds, the margins, the estimator configuration and the source and result hashes, and the run log
records the commit, the clean tree and the wall time.

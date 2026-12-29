# Correlated contrast interval

This study checks the 95% [interval for a difference of bounded means](../inference.md#small-sample-scale)
whose two means share rows. That interval is the skew-widened $t$ of the difference's own influence
curve, with a [supplement for variance that the sample does not
show](../inference.md#small-sample-scale). All 15 property cells and the four gates of the primary
law pass. Without the supplement the interval fails its coverage floor in each of the seven cells
built to hide variance.

**No canonical implementation is compared.** No known package computes this interval for a TMLE
curve. A zero-row equivalence artifact records the absence.

## What was tested

| setting | declaration |
| --- | --- |
| primary law | a treatment with probability 0.5 and risks 0.045 with treatment and 0.0045 without; the estimate is the mean when the odds of treatment double minus the mean under the natural course |
| fit | in-sample `TMLE` for a single decision and `LTMLE` for two decisions, unclustered and unweighted, with outcome and treatment models that hold the law, and known treatment probabilities for the changes of odds |
| truth | analytic, except for the dynamic rule of `policy_pair`, which is integrated numerically |
| draws | 4,000 for the primary and for each cell, with 1,000 to 20,000 rows |
| seeds | `seed=3341026` and `resampling_seed=3341027` |
| policy | `gated` |

The design and its gates were fixed before the run, in
`tests/studies/correlated_contrast_interval.py`. `tests/unit/test_correlated_contrast_interval_design.py`
checks them.

A lost or withheld fit counts as a miss. A lost fit also counts against each tail and cannot help a
control fail. More than 1% lost fits fails a cell. Every kept fit in a cell with a control must
report the skew-widened $t$, and every one did.

## Accuracy against known truth

The primary's gates are those of a two-sided cell below: the 99% coverage interval inside 0.92 to
0.98 and the 99% lower limit of each tail at most 0.040. They are in
`primary-gates.csv`. The bias and SE ratio in the table are reported and gate nothing.

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a coin-flip treatment with risks 0.045 under treatment and 0.0045 without, n = 4,000 | `difference` | the mean outcome when the odds of treatment double minus the mean under the natural course | `cleverly` | -0.000033 to 0.000033 | 0.9560 | 1.0052 | pass |
<!-- /generated -->

## Theory properties

Eight cells are two-sided: the coverage interval lies inside 0.92 to 0.98 and neither tail is heavy.
The other seven hide variance on purpose. They require only the coverage floor, because the
supplement is conservative there by design, and the interval without it must fall below the same
floor on the same draws.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `contrast_interval` | `empty_side` | positive | treat everyone against treat all but 0.8% of the rows, n = 6,000 | the 99% lower limit of coverage at least 0.92, and below 0.92 for the interval without the supplement | coverage 0.9936 to 0.9986, without the supplement at least 0.4655 | pass |
| `contrast_interval` | `graded_pair` | positive | the law of `hidden_side`, with a rule that treats the other rows with probability 0.99 | the 99% lower limit of coverage at least 0.92, and below 0.92 for the interval without the supplement | coverage 0.9947 to 0.9991, without the supplement at least 0.8318 | pass |
| `contrast_interval` | `hidden_side` | positive | treat everyone against treat all but a tenth of the rows, with few treated there and a rare outcome, n = 6,000 | the 99% lower limit of coverage at least 0.92, and below 0.92 for the interval without the supplement; the mean of the per-fit length ratios between the two at most 1.5 | coverage 0.9954 to 0.9994, without the supplement at least 0.8212, length ratio 1.4388 | pass |
| `contrast_interval` | `low_correlation` | positive | a rule against a course that treats 5% of the rows, whose two means share rows at a low correlation, n = 4,000 | the 99% lower limit of coverage at least 0.92, and below 0.92 for the interval without the supplement and for MOVER | coverage 0.9933 to 0.9984, without the supplement at least 0.9054, MOVER at least 0.8636 | pass |
| `contrast_interval` | `policy_pair` | positive | always treat against a rule that reads a time-varying covariate, two decisions, n = 3,000 | the 99% coverage interval inside 0.92 to 0.98, and each tail's 99% lower limit at most 0.040 | coverage 0.9543 to 0.9700, misses below at least 0.0105, misses above at least 0.0167 | pass |
| `contrast_interval` | `rare_tilt` | positive | a doubling of the treatment odds under rare outcomes, n = 4,000, on its own draws | the 99% coverage interval inside 0.92 to 0.98, and each tail's 99% lower limit at most 0.040; the truth lies below MOVER's interval at a rate with a 99% lower limit above 0.040 | coverage 0.9456 to 0.9628, misses below at least 0.0132, misses above at least 0.0204, MOVER's heavy tail at least 0.1238 | pass |
| `contrast_interval` | `rare_tilt_down` | positive | a halving of the treatment odds under rarer outcomes, n = 20,000 | the 99% coverage interval inside 0.92 to 0.98, and each tail's 99% lower limit at most 0.040; the truth lies above MOVER's interval at a rate with a 99% lower limit above 0.040 | coverage 0.9527 to 0.9687, misses below at least 0.0165, misses above at least 0.0120, MOVER's heavy tail at least 0.0771 | pass |
| `contrast_interval` | `small_tilt` | positive | a change of the treatment odds by 1.05 under common outcomes, n = 1,000 | the 99% coverage interval inside 0.92 to 0.98, and each tail's 99% lower limit at most 0.040; MOVER's mean length above 1.5 times the reported one | coverage 0.9421 to 0.9598, misses below at least 0.0189, misses above at least 0.0180, length ratio 1.8692 | pass |
| `contrast_interval` | `static_pair` | positive | treat everyone against treat no one with treatment effects in one stratum, n = 2,000 | the 99% coverage interval inside 0.92 to 0.98, and each tail's 99% lower limit at most 0.040 | coverage 0.9445 to 0.9619, misses below at least 0.0135, misses above at least 0.0215 | pass |
| `contrast_interval` | `subset_pair` | positive | treat everyone against treat all but a tenth of the rows, n = 1,000 | the 99% coverage interval inside 0.92 to 0.98, and each tail's 99% lower limit at most 0.040 | coverage 0.9546 to 0.9703, misses below at least 0.0182, misses above at least 0.0088 | pass |
| `contrast_interval` | `thin_tilt` | positive | a change of the treatment odds by 1.25 with 5% treated, n = 4,000 | the 99% coverage interval inside 0.92 to 0.98, and each tail's 99% lower limit at most 0.040; the paired excess of misses with the truth above the interval has a 99% lower limit above 0.015 for the normal interval and above 0.010 for the skew widening with its sign reversed | coverage 0.9621 to 0.9763, misses below at least 0.0058, misses above at least 0.0156, gain over the normal interval at least 0.0267, gain over the reversed skew at least 0.0195 | pass |
| `contrast_interval` | `tied_parts` | positive | the policies differ on two small parts that share one treatment probability, n = 6,000 | the 99% lower limit of coverage at least 0.92, and below 0.92 for the interval without the supplement | coverage 0.9965 to 0.9997, without the supplement at least 0.7371 | pass |
| `contrast_interval` | `two_parts` | positive | the policies differ on two small parts with different risks and treatment probabilities, n = 6,000 | the 99% lower limit of coverage at least 0.92, and below 0.92 for the interval without the supplement | coverage 0.9913 to 0.9974, without the supplement at least 0.8339 | pass |
| `contrast_interval` | `two_stochastic` | positive | two stochastic plans that treat with different probabilities at two decisions, n = 3,000 | the 99% lower limit of coverage at least 0.92, and below 0.92 for the interval without the supplement and for the supplement that sums plain residual squares | coverage 0.9987 to 1, without the supplement at least 0.6690, plain sum at least 0.6802 | pass |
| `contrast_interval` | `two_ways` | positive | two rules that differ in both directions on 42% of the rows, n = 2,000 | the 99% coverage interval inside 0.92 to 0.98, and each tail's 99% lower limit at most 0.040; the mean of the per-fit length ratios to the interval without the supplement at most 1.03 | coverage 0.9440 to 0.9614, misses below at least 0.0165, misses above at least 0.0189, length ratio 1.0188 | pass |
<!-- /generated -->

The length cells bound the price. The supplement lengthens the interval by about 2% where the
policies differ in both directions on many rows, and by under a half in `hidden_side`.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 4000 | primary replications |
| `n` | 4000 | observations per replication |
| `independent_tests_total` | 1 | parameter tests against the truth |
| `independent_tests_passed` | 1 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 15 | gated repeated-sampling property cells |
| `property_cells_passed` | 15 | cells whose own and family verdicts pass |
| `subject_failures` | 0 | failed primary fits |
| `max_standardized_bias` | 0.000121 | absolute primary bias in error SDs |
| `min_coverage` | 0.9560 | primary coverage |
| `min_coverage_ci_lower` | 0.9470 | its lower 99% limit, against 0.92 |
| `properties[contrast_interval/rare_tilt]:coverage` | 0.9547 | doubled odds under rare outcomes, coverage |
| `properties[contrast_interval/rare_tilt_down]:coverage` | 0.9613 | halved odds under rarer outcomes, coverage |
| `properties[contrast_interval/small_tilt]:coverage` | 0.9515 | odds times 1.05, coverage |
| `properties[contrast_interval/thin_tilt]:coverage` | 0.9698 | odds times 1.25, 5% treated, coverage |
| `properties[contrast_interval/subset_pair]:coverage` | 0.9630 | policies that differ on a tenth of the rows, coverage |
| `properties[contrast_interval/static_pair]:coverage` | 0.9537 | treat everyone against no one, coverage |
| `properties[contrast_interval/policy_pair]:coverage` | 0.9627 | a dynamic rule at the second of two decisions, coverage |
| `properties[contrast_interval/two_ways]:coverage` | 0.9533 | policies that differ in both directions, coverage |
| `properties[contrast_interval/hidden_side]:coverage` | 0.9980 | few treated where the policies differ, rare outcome, coverage |
| `properties[contrast_interval/graded_pair]:coverage` | 0.9975 | the same law, a graded rule, coverage |
| `properties[contrast_interval/empty_side]:coverage` | 0.9968 | policies that differ on 0.8% of the rows, coverage |
| `properties[contrast_interval/two_parts]:coverage` | 0.9950 | two unlike parts, coverage |
| `properties[contrast_interval/tied_parts]:coverage` | 0.9988 | two parts with one treatment probability, coverage |
| `properties[contrast_interval/low_correlation]:coverage` | 0.9965 | shared rows at a low correlation, coverage |
| `properties[contrast_interval/two_stochastic]:coverage` | 1 | stochastic plans at two decisions, coverage |
| `properties[contrast_interval/empty_side]:none` | 0.4655 | `empty_side` without the supplement, lower coverage limit, which must lie below 0.92 |
| `properties[contrast_interval/graded_pair]:none` | 0.8318 | `graded_pair` without the supplement, lower coverage limit, which must lie below 0.92 |
| `properties[contrast_interval/hidden_side]:none` | 0.8212 | `hidden_side` without the supplement, lower coverage limit, which must lie below 0.92 |
| `properties[contrast_interval/low_correlation]:none` | 0.9054 | `low_correlation` without the supplement, lower coverage limit, which must lie below 0.92 |
| `properties[contrast_interval/tied_parts]:none` | 0.7371 | `tied_parts` without the supplement, lower coverage limit, which must lie below 0.92 |
| `properties[contrast_interval/two_parts]:none` | 0.8339 | `two_parts` without the supplement, lower coverage limit, which must lie below 0.92 |
| `properties[contrast_interval/two_stochastic]:none` | 0.6690 | `two_stochastic` without the supplement, lower coverage limit, which must lie below 0.92 |
| `properties[contrast_interval/low_correlation]:mover` | 0.8636 | MOVER on `low_correlation`, lower coverage limit, which must lie below 0.92 |
| `properties[contrast_interval/two_stochastic]:plain` | 0.6802 | plain residual squares on `two_stochastic`, lower coverage limit, which must lie below 0.92 |
| `properties[contrast_interval/rare_tilt]:mover` | 0.1238 | rate at which the truth lies below MOVER's interval, lower limit, which must lie above 0.040 |
| `properties[contrast_interval/rare_tilt_down]:mover` | 0.0771 | rate at which the truth lies above MOVER's interval, lower limit, which must lie above 0.040 |
| `properties[contrast_interval/thin_tilt]:wald_above` | 0.0267 | paired excess of misses of the normal interval, lower limit, against 0.015 |
| `properties[contrast_interval/thin_tilt]:reverse_above` | 0.0195 | the same with the skew sign reversed, against 0.010 |
| `properties[contrast_interval/small_tilt]:length` | 1.8692 | MOVER's mean length over the reported one, which must exceed 1.5 |
| `properties[contrast_interval/hidden_side]:length` | 1.4388 | mean length ratio to the interval without the supplement, against 1.5 |
| `properties[contrast_interval/two_ways]:length` | 1.0188 | the same, against 1.03 |
| `properties[contrast_interval/two_stochastic]:se_ratio` | 3.2864 | SE ratio of `two_stochastic`, the widest cell |
| `properties[contrast_interval/tied_parts]:se_ratio` | 1.7163 | SE ratio of `tied_parts` |
| `properties[contrast_interval/two_parts]:se_ratio` | 1.5001 | SE ratio of `two_parts` |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:type_i_ceiling` | 0.1000 | type-I ceiling of the shared rules. No cell of this study reads it |
| `margin:minimum_power` | 0.8000 | power floor of the shared rules. No cell of this study reads it |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin of the reported primary bias, in empirical standard deviations |
| `margin:coverage_floor` | 0.9000 | shared coverage floor of a primary row. The primary gate here asks for 0.92 |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit. No cell of this study reads it |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit. No cell of this study reads it |
| `margin:calibration_coverage_lower` | 0.9200 | coverage band, lower limit, the floor of every cell |
| `margin:calibration_coverage_upper` | 0.9800 | coverage band, upper limit, the ceiling of a two-sided cell |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:subject_failure_bound` | 0.0100 | share of `cleverly` fits a cell may lose |
| `margin:subject_failures_allowed` | 40 | `cleverly` fits a cell may lose |

## Limitations

| limitation | what it means for use |
| --- | --- |
| Conservative where variance can hide | The floor-only cells cover 0.995 to 1.000. The widest, two stochastic plans at two decisions, reports a standard error more than three times the empirical one, so a real difference there can go undetected |
| Correct or known nuisance models | No cell fits a wrong or a flexible model, or cross-fits. Unit tests, not this study, check that the supplement reads each fold's own policy |
| Compositions with no cell | Learned and fold-averaged policies, repeated splits, modified treatment policies, continuous treatments, missing outcomes, observation weights, separable effects, direct Riesz fits and baseline strata use the same rule with no cell here |
| Two parts of the rule are not isolated | Ordering by the probability before bounding, and the second set of cuts by full path weight, rest on unit tests and design pilots |
| Support labels | Every fit of `policy_pair` and `two_stochastic` reads `experimental`, as do about 22% of `rare_tilt_down` and 23% of `low_correlation`. A pass on those laws does not establish support for the route |
| Pairs with a low correlation and no shared row | They keep MOVER, which this study reads only as a control. [Asymmetric Wald intervals](asymmetric-wald-intervals.md) measures it |
| Clustered estimates and joint bands | They keep their own constructions and were not run |

## Reproduction

The declared run is `python tests/canonical/correlated_contrast_interval/regenerate.py --output
<empty directory>` from the repository root. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/correlated_contrast_interval/manifest.json)
records the seeds, the margins, the configuration and the source and result hashes. The
[run log](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/correlated_contrast_interval/run.log)
records the commit and the wall time. The
[property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/correlated_contrast_interval/properties.csv)
and the [primary gates](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/correlated_contrast_interval/primary-gates.csv)
carry every published verdict.

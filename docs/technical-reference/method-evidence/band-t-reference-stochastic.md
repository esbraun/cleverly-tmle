# Per-estimate t reference band over stochastic plans

This study measures the simultaneous band built with `band_reference="t"` on a longitudinal fit
that holds known stochastic plans beside static ones. The
[per-estimate t reference band](band-t-reference.md) study defines the band, and its longitudinal
cells fit static plans alone. Row `G08.in_sample` covers both kinds of plan, so its `t` band needs a
cell that fits both. The [simultaneous bands](../inference.md#simultaneous-bands) section of the
inference reference lists the rows that the `t` band supports.

**No canonical implementation is compared.** No pinned comparator publishes a multiplier band
with a per-estimate t reference. The zero-row equivalence artifact records the absence of a
comparator.

## What was tested

| setting | declaration |
| --- | --- |
| fit | one in-sample `LTMLE` (`n_folds=1`) of the five static plans of the [categorical study](ordinary-categorical-longitudinal-tmle.md) and of the known stochastic plans `mix` and `taper` of the [stochastic categorical study](stochastic-categorical-longitudinal-tmle.md). Its band covers 13 estimates: seven plan means and six contrasts with the plan `low` |
| law | the two-visit law with three treatment levels that both source studies use, $n = 2000$ |
| `t` band cell | `static_and_stochastic_ltmle__t_band`. The 99% exact interval of the joint coverage must lie inside $[0.92, 0.98]$ |
| controls | `static_and_stochastic_ltmle__pointwise_joint_control` (99% upper endpoint below 0.95) and `static_and_stochastic_ltmle__normal_reference_control`, the default band of the same fits, whose row reports the paired gain of the `t` band and gates nothing |
| diagnostic arms | the four df arms of the main study. No arm states a verdict |
| budget | 5,600 replications, the declared count of the main study, checked against this study's own pilot of 2,000 draws |
| declared reading | green: row `G08.in_sample` keeps the band for static and known stochastic plans. Red in the `t` band or in the pointwise control: the row keeps the band for static plans alone |
| primary scenario | the same fit at $n = 2000$, 2,800 replications on its own seeds, read one estimate at a time |
| Monte Carlo inference | exact 99% intervals around every coverage rate, percentile-bootstrap 99% intervals around every paired gain, and 99% intervals around every primary endpoint |

The cell, the budget, the reading and the seeds were fixed before the run.
`tests/unit/test_band_t_reference_stochastic_design.py` recomputes the truths, the plans of the fit
and the pass probability from the committed pilot. `tests/canonical/band_t_reference_stochastic/regenerate.py`
states the reading of a red cell.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| two-visit law with three treatment levels, five static and two known stochastic plans in one fit | `ate_regimen[high vs low]` | difference in mean outcome between the plans "assign the high arm at both times" against "assign the low arm at both times" | `cleverly` in-sample LTMLE | -0.0043 to 0.000784 | 0.9450 | 1.0017 | pass |
| two-visit law with three treatment levels, five static and two known stochastic plans in one fit | `ate_regimen[mix vs low]` | difference in mean outcome between the plans "draw each arm from a known policy at both times" against "assign the low arm at both times" | `cleverly` in-sample LTMLE | -0.0021 to 0.0012 | 0.9539 | 1.0076 | pass |
| two-visit law with three treatment levels, five static and two known stochastic plans in one fit | `ate_regimen[respond vs low]` | difference in mean outcome between the plans "assign standard first, then high if L2 equals one and low otherwise" against "assign the low arm at both times" | `cleverly` in-sample LTMLE | -0.0031 to 0.0013 | 0.9532 | 1.0006 | pass |
| two-visit law with three treatment levels, five static and two known stochastic plans in one fit | `ate_regimen[standard vs low]` | difference in mean outcome between the plans "assign the standard arm at both times" against "assign the low arm at both times" | `cleverly` in-sample LTMLE | -0.0014 to 0.0031 | 0.9432 | 0.9912 | pass |
| two-visit law with three treatment levels, five static and two known stochastic plans in one fit | `ate_regimen[step_down vs low]` | difference in mean outcome between the plans "assign high first, then standard" against "assign the low arm at both times" | `cleverly` in-sample LTMLE | -0.0025 to 0.0024 | 0.9493 | 0.9985 | pass |
| two-visit law with three treatment levels, five static and two known stochastic plans in one fit | `ate_regimen[taper vs low]` | difference in mean outcome between the plans "assign the high arm first, then draw from a known policy" against "assign the low arm at both times" | `cleverly` in-sample LTMLE | -0.0033 to 0.000692 | 0.9493 | 0.9998 | pass |
| two-visit law with three treatment levels, five static and two known stochastic plans in one fit | `ey_regimen[high]` | mean outcome under the plan assign the high arm at both times | `cleverly` in-sample LTMLE | -0.0035 to 0.000487 | 0.9454 | 0.9915 | pass |
| two-visit law with three treatment levels, five static and two known stochastic plans in one fit | `ey_regimen[low]` | mean outcome under the plan assign the low arm at both times | `cleverly` in-sample LTMLE | -0.0014 to 0.0019 | 0.9500 | 1.0057 | pass |
| two-visit law with three treatment levels, five static and two known stochastic plans in one fit | `ey_regimen[mix]` | mean outcome under the plan draw each arm from a known policy at both times | `cleverly` in-sample LTMLE | -0.000927 to 0.000453 | 0.9514 | 1.0035 | pass |
| two-visit law with three treatment levels, five static and two known stochastic plans in one fit | `ey_regimen[respond]` | mean outcome under the plan assign standard first, then high if L2 equals one and low otherwise | `cleverly` in-sample LTMLE | -0.0022 to 0.000867 | 0.9457 | 0.9836 | pass |
| two-visit law with three treatment levels, five static and two known stochastic plans in one fit | `ey_regimen[standard]` | mean outcome under the plan assign the standard arm at both times | `cleverly` in-sample LTMLE | -0.000425 to 0.0026 | 0.9457 | 0.9995 | pass |
| two-visit law with three treatment levels, five static and two known stochastic plans in one fit | `ey_regimen[step_down]` | mean outcome under the plan assign high first, then standard | `cleverly` in-sample LTMLE | -0.0016 to 0.0021 | 0.9507 | 0.9923 | pass |
| two-visit law with three treatment levels, five static and two known stochastic plans in one fit | `ey_regimen[taper]` | mean outcome under the plan assign the high arm first, then draw from a known policy | `cleverly` in-sample LTMLE | -0.0022 to 0.000110 | 0.9482 | 0.9981 | pass |
<!-- /generated -->

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `simultaneous_coverage` | `static_and_stochastic_ltmle__common_df_copula_diagnostic` | diagnostic | the means of five static and two known stochastic categorical plans and their six contrasts: the t band with one df, the floored smallest Kish count, for every estimate | none. The row is a diagnostic and states no verdict | joint coverage 0.9437 to 0.9587 | reported |
| `simultaneous_coverage` | `static_and_stochastic_ltmle__common_df_mvt_diagnostic` | diagnostic | the means of five static and two known stochastic categorical plans and their six contrasts: the band from the multivariate t with one shared df, the floored smallest Kish count | none. The row is a diagnostic and states no verdict | joint coverage 0.9443 to 0.9592 | reported |
| `simultaneous_coverage` | `static_and_stochastic_ltmle__model_df_diagnostic` | diagnostic | the means of five static and two known stochastic categorical plans and their six contrasts: the t band with the Kish count of the covariate-cell means of the squared curve | none. The row is a diagnostic and states no verdict | joint coverage 0.9344 to 0.9506 | reported |
| `simultaneous_coverage` | `static_and_stochastic_ltmle__moment_df_diagnostic` | diagnostic | the means of five static and two known stochastic categorical plans and their six contrasts: the t band with the moment-matched df 2K / (1 - K/m) in place of the Kish count | none. The row is a diagnostic and states no verdict | joint coverage 0.9331 to 0.9494 | reported |
| `simultaneous_coverage` | `static_and_stochastic_ltmle__normal_reference_control` | reference_control | the means of five static and two known stochastic categorical plans and their six contrasts: the default band, on the normal reference, from the same fits, draws and critical value | none. The paired gain of the t band over it is reported and gates nothing | joint coverage 0.9298 to 0.9465, paired gain of the t band 0.0041 to 0.0098 | pass |
| `simultaneous_coverage` | `static_and_stochastic_ltmle__pointwise_joint_control` | control | the means of five static and two known stochastic categorical plans and their six contrasts: the pointwise 95% intervals of the same fits, read jointly | joint coverage upper endpoint must fall below the nominal rate | joint coverage 0.6507 to 0.6833 | pass |
| `simultaneous_coverage` | `static_and_stochastic_ltmle__t_band` | positive | the means of five static and two known stochastic categorical plans and their six contrasts: the default multiplier band with band_reference='t', which reads each estimate's critical value on a Student t reference with max(Kish, 5) degrees of freedom | joint coverage interval inside the calibration coverage band | joint coverage 0.9371 to 0.9529 | pass |
<!-- /generated -->

## Result

Every gated cell passes, every primary test passes and no fit failed. The `t` band covers 0.9454,
with a 99% interval of 0.9371 to 0.9529. The default band of the same fits covers 0.9386, and the
paired gain of the `t` band over it is 0.0041 to 0.0098. The pointwise intervals cover jointly on
0.6671 of the draws.

The two references are close here. The smallest degrees of freedom of a fit have a median of 63.5,
as in the static cell `categorical_ltmle` of the main study, and the floor of 5 binds on no draw.
The gate reads the `t` band alone, and the default band would also have met it. Only the reported
gain shows that the `t` reference widens the band.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2800 | primary replications |
| `n` | 2000 | observations per replication |
| `independent_tests_total` | 13 | primary tests against truth |
| `independent_tests_passed` | 13 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 3 | repeated-sampling property cells |
| `property_cells_passed` | 3 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0440 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9432 | lowest measured primary-study coverage |
| `min_se_ratio_ci_lower` | 0.9529 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.0454 | highest bootstrap primary SE-ratio endpoint |
| `properties[simultaneous_coverage/static_and_stochastic_ltmle__t_band]:coverage` | 0.9454 | joint coverage of the `t` band |
| `properties[simultaneous_coverage/static_and_stochastic_ltmle__t_band]:coverage_ci_lower` | 0.9371 | its 99% lower endpoint |
| `properties[simultaneous_coverage/static_and_stochastic_ltmle__t_band]:coverage_ci_upper` | 0.9529 | its 99% upper endpoint |
| `properties[simultaneous_coverage/static_and_stochastic_ltmle__pointwise_joint_control]:coverage` | 0.6671 | joint coverage of the pointwise intervals |
| `properties[simultaneous_coverage/static_and_stochastic_ltmle__normal_reference_control]:coverage` | 0.9386 | joint coverage of the default band of the same fits |
| `properties[simultaneous_coverage/static_and_stochastic_ltmle__normal_reference_control]:coverage_gain_ci_lower` | 0.0041 | 99% lower endpoint of the paired gain, reported only |
| `properties[simultaneous_coverage/static_and_stochastic_ltmle__normal_reference_control]:coverage_gain_ci_upper` | 0.0098 | its 99% upper endpoint |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:calibration_coverage_lower` | 0.9200 | calibration and joint-coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration and joint-coverage band, upper limit |
| `margin:type_i_ceiling` | 0.1000 | largest supported type-I rate. No cell of this study reads it |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear. No cell of this study reads it |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict. No cell of this study reads it |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:subject_failure_bound` | 0.0100 | share of `cleverly` fits a cell may lose |
| `margin:subject_failures_allowed` | 28 | `cleverly` fits a cell may lose |

## Limitations

| limitation | what it means for use |
| --- | --- |
| One law, one size and two stochastic plans | Another known policy takes the same label on the theory alone |
| In-sample fits only | A cross-fitted fit keeps the `t` band for static plans. A `t` band over a stochastic plan reads `experimental` there |
| Known policies only | A policy that is estimated from the data is not measured |
| Joint coverage only | Each estimate covers at least as often as the band. The gate does not show how the misses divide between estimates, so the limits of one can be too narrow for its share of the misses while those of another are wider than needed |
| No comparator | No pinned implementation publishes a band with a per-estimate t reference |

## Reproduction

The [fixture](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/band_t_reference_stochastic/regenerate.py)
gives the regeneration command. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/band_t_reference_stochastic/manifest.json)
records the seeds, margins, cell, source hashes and result hashes. The run used commit
`2a4b6a21`.

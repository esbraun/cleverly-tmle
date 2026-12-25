# Omitted-variable bound limits of a plain fit

`omitted_variable_bounds` reports one-sided confidence limits for each end of its range. This study
measures them on the fit that most users run: two arms, complete data, an estimated treatment model
and no added feature. [The study of the featured fits](ovb-limit-default-level.md) covers the
others.

A cross-fitted end is biased toward the estimate by order $p/\sqrt{n}$ standard errors, with $p$
adjustment columns: each out-of-fold nuisance error adds to $\hat\sigma^2$ and $\hat\nu^2$. So the
study runs at the largest $p^2/n$ that its registry rows cover, 0.05, at two sizes.

**No canonical implementation is compared.** No maintained implementation computes these limits.
The zero-row equivalence artifact records the absence of a comparator.

## What was tested

The covariates are $W \sim N(0, I_p)$, and
$\operatorname{logit} g(W) = -0.4 + 0.4 W_1 - 0.3 W_2 + 0.2 W_3$. With the index
$\eta = 0.5 W_1 - 0.4 W_2 + 0.3 W_4$, the continuous outcome is $1 + A + \eta + N(0, 1)$ and the
binary one has $\operatorname{logit} \bar Q = -0.5 + 0.8 A + \eta$. The other covariates are noise that
the nuisance models still fit. The adaptive law has three covariates,
$\operatorname{logit} g = -0.4 + 0.5 \sin(1.5 W_1) - 0.3 W_2$ and
$\eta = 0.6 \cos(1.5 W_1) + 0.4 W_2$.

| cell | outcome | fit | $n$ | $p$ | strengths | property draws |
| --- | --- | --- | --- | --- | --- | --- |
| C5, C10 | continuous | linear and logistic nuisances, five and ten folds | 2,000 | 10 | default, measured | 60,000 and 24,000 |
| B5, B10 | binary | logistic nuisances, five and ten folds | 2,000 | 10 | default, measured | 24,000 each |
| B0 | binary | logistic nuisances, in sample | 2,000 | 10 | default, measured, strong | 20,000 |
| LC10, LB10 | both | as C10 and B10 | 8,000 | 20 | default, measured | 20,000 each |
| LB0 | binary | as B0 | 8,000 | 20 | default, strong | 20,000 |
| AC10, AB10 | both, on the adaptive law | splines with a cross-validated ridge or logistic penalty, ten folds | 2,000 | 3 | default, measured | 24,000 each |

| setting | declaration |
| --- | --- |
| estimands | the ATE, the ATT, the ATC and both arm means, each with a lower and an upper end |
| strengths | default, $c_Y = c_D = 0.03$; measured, $c_Y = 0.3$, $c_D = 0.2$; strong, $c_Y = c_D = 0.5$. All at $\rho = 1$, so the bias multiplier is 0.030, 0.274 or 0.707 |
| level | the package's own limit at 95% and 97.5%, and at 85% and 99.5% as controls |
| size | the property draws above and 4,000 primary draws per cell |
| target | the end $\psi \mp S \sigma \nu$ of the law, by quadrature. It can lie outside the range of a binary outcome |
| primary row | one end at the default strengths. Its interval holds both 97.5% limits about that end. Only one of the two is a limit the package reports for that end; the pair is what the shared tests read |
| Monte Carlo inference | 99% intervals around every declared endpoint |

The cells, sizes, seeds, gates and the reading of a red cell were fixed before the run. A pilot of
4,000 draws per cell, on seeds outside the declared streams, sized it for a joint pass probability of
at least @JOINT@ under its own estimates.

The adaptive cells license no row. They show the estimator where the nuisance learners must
converge, so the study publishes the errors of both nuisances beside their coverage.

## Accuracy against known truth

<!-- generated: accuracy -->
<!-- /generated -->

## Theory properties

One fit per draw gives every row of its cell, so the five families read the same draws.

| family | role | rule |
| --- | --- | --- |
| `default_level_coverage` | positive | the coverage interval of the 95% limit lies inside 0.92 to 0.98. The refusal rate's upper end is below 0.015. The share of draws inside the scope of the registry row has a lower end of at least 0.90. The 97.5% limit covers on some draws that the 95% limit misses, which fails when a harness reads one level twice |
| `upper_level_coverage` | positive | the coverage interval of the 97.5% limit has a lower end of at least 0.955 |
| `level_control` | control | the limit read at 85% must fall wholly below 0.92 |
| `wide_level_control` | control | the limit read at 99.5% must lie wholly above 0.98 |
| `moved_logit_control` | control | the 95% limit of the rule before #1310, a logit interval at the moved end, must fall wholly below 0.92. It is read on the lower end of the arm-1 mean at the strong confounder in B5 and B10. The shipped limit at the same place is reported with no verdict, because no row covers it |

<!-- generated: properties -->
<!-- /generated -->

## Result

@RESULT@

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 4000 | primary replications |
| `n` | 2000 | observations per primary replication |
| `independent_tests_total` | 40 | bound-end tests against truth |
| `independent_tests_passed` | 40 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 264 | repeated-sampling property cells |
| `property_cells_passed` | 264 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0777 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9413 | lowest measured primary-study coverage |
| `min_coverage_ci_lower` | 0.9310 | lowest exact 99% primary coverage endpoint |
| `min_se_ratio_ci_lower` | 0.9505 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.0521 | highest bootstrap primary SE-ratio endpoint |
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
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit. A control must rise above it |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:type_i_ceiling` | 0.1000 | largest size a one-sided type-I bound may establish |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power control must clear |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 40 | the same bound, in primary replications |

## Limitations

| limitation | what it means for use |
| --- | --- |
| There is no cross-implementation evidence | No maintained implementation computes these limits |
| Two levels | A limit at 90% or 99% reads descriptive |
| Two or three strengths | A strength between them, or below the first, rests on the pointwise theory. A stronger confounder is outside every row |
| The coverage band is 0.92 to 0.98 | A licensed 95% limit may cover as little as the result above says |
| $p^2/n$ at most 0.05 and $n$ at least 2,000 | A cross-fitted fit with more covariates for its rows has a larger bias toward the estimate, and reads descriptive |
| Main-terms nuisances, and splines of 3 covariates | The cap counts covariates, not the columns that a learner builds. One with many product terms can be biased more |
| No in-sample fit of a continuous outcome | The estimate's own interval is `experimental` there, so its limits read descriptive |
| Two laws | The rows do not check the law of the data |

## Reproduction

The [fixture README](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/ovb_limit_plain/README.md)
gives the regeneration command. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/ovb_limit_plain/manifest.json)
records the seeds, margins, exact estimator configuration, source hashes, and result hashes.

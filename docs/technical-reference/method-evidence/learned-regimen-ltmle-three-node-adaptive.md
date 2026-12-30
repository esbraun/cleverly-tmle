# Learned three-node regimens with adaptive nuisances

**Recorded before** the [outcome floor](../point-treatment-tmle.md#the-outcome-floor) that targeting
resolves from the outcome (X337). A paired probe of 300 committed draws of each cell that the screen
marked, at both versions, moves a cell's mean estimate by at most 0.001 standard errors, one
estimate by 0.01, and a cell's average standard error by less than 0.01 percent, and changes the
coverage of no interval; the committed rows, shifted by the probe's changes, keep every verdict, so
the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The run also predates X335, which adds the estimated covariance between folds. This study
measured the curve interval on a law where the rules settle. The estimate and curve are unchanged.
**Two verdicts would not hold for the interval that ships now.** A refit of 276 committed primary
draws lengthens the standard error by 10%, and a refit of 40 committed draws of the calibration cell
agrees. The [forecast](https://github.com/esbraun/cleverly-tmle/blob/main/tests/diagnostics/x335_fold_covariance/forecast.csv)
puts the primary standard-error ratio at about 1.13, up from 1.03, with coverage near 0.97, and the
calibration ratio at about 1.07, up from 0.97. Both would fail as too long. The verdicts on this
page therefore describe the curve interval, which `LearnedRegimen(fold_covariance=False)` still
gives. The [study of that covariance](learned-regimen-fold-covariance.md)
measures the interval that ships now with the same law and learners on 4,000 new draws. It reads an
SE ratio of 1.047 (99% interval 1.016 to 1.079) and coverage of 0.958, so the interval is about 5%
longer than it needs to be.

This study measures the interval of `LTMLE(LearnedRegimen(), n_folds=10)` at three decision nodes
when every nuisance is fitted by a data-adaptive sieve. The fit, the law, the size, the folds, the
estimand and the truth harness are those of the
[three-node study](learned-regimen-ltmle-three-node.md), whose treatment and censoring models are
correct parametric fits. Coverage of the learned regimen rests on those two models: the reported
curve omits their estimation term, which is conservative when they are correct maximum-likelihood
fits (Corollary 3 of van der Laan and Luedtke 2015). This study asks whether the interval still
holds when they are learned at a slower, data-adaptive rate.
[Learned regimens](../longitudinal-tmle.md#learned-regimens) gives the construction and its
conditions.

The target is data-adaptive: $\tilde\psi_{0n} = \sum_v (n_v / n)\, \Psi_{d_{nv}}(P_0)$, the
stacked value of the rule sequences the folds learned. Each replication carries its own truth, and
every statistic reads the error, the estimate minus that truth.
[A truth that varies by replication](../../development/method-benchmarking.md#a-truth-that-varies-by-replication)
gives the rule.

**No canonical implementation is compared.** No maintained package fits a learned multi-node
regimen by cross-validated TMLE. A zero-row equivalence artifact records the absence of a
comparator.

## What was tested

| setting | declaration |
| --- | --- |
| law | the [three-node study's](learned-regimen-ltmle-three-node.md#what-was-tested) law, n = 3,200 |
| fit | `LTMLE(LearnedRegimen(), n_folds=10, random_state=<fold seed>)` with the sieve learners below and every other setting at its default, `repeats=1` |
| sieve basis | each continuous column ($W_1$) enters as a cubic regression spline in the truncated-power basis, with $\lfloor m^{1/5} \rfloor$ interior knots at the quantiles of the $m$ fitting rows, so the basis grows with the rows; columns are standardized |
| treatment, censoring and node-3 learners | a logistic sieve with `C=1e3`: the spline in $W_1$, the binary columns' main terms and their pairwise products. Its class contains the law's treatment and censoring mechanisms at every node. In the Q-learning it is fitted per arm stratum; the estimator's own node-3 regression pools the followers' strata, so there it is an approximation |
| node-1 and node-2 learners | a ridge sieve with `alpha=1e-3`: the spline in $W_1$ crossed with every product of the binary columns. The estimator's own outcome regressions are approximations, since their targets jump where the fold rules switch in $W_1$ |
| nuisance error | each row records, at each node $k$, the root mean square over the rows that follow the rule of $\log(\hat w_k / w_k)$, with $w_k$ the cumulative product of the treatment and censoring probabilities through node $k$ and $\hat w_k$ the fit's. It is information, read by no verdict |
| original support key | that of the three-node study: regimen kind `learned`, splitting `("cross_fitted",)`, missing `("censoring",)`, three binary nodes, an end-of-study binary outcome and every option at its default. No learner is in the key |
| truth | per replication, as in the three-node study: refit each fold's Q-learning on the fit's training rows with the same sieves, require all three rules to equal the stored ones on every row, and integrate each fold's sequence exactly |
| primary budget | 1,200 replications at n = 3,200 |
| primary verdicts | the framework defaults: the 99% Student bias interval inside 0.25 SD, the lower end of the 99% Clopper-Pearson coverage interval at or above 0.90, and the SE-ratio interval inside 0.80 to 1.20 |
| seeds | `seed=20272021` and `resampling_seed=20272022` |
| policy | `gated` |

The learners, the budgets, the seeds, the support-row conditions and the reading of a red cell
were fixed before any run, on a 4,000-draw pilot. `tests/unit/test_learned_regimen_three_node_adaptive_design.py`
pins the sieves against scikit-learn, the weight-error reading and its mutation, the sizing on the
pilot and the seeds, and checks that a harness refit with a different sieve rate stops the run.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| censored three-node panel with binary treatments and an end-of-study binary outcome, every nuisance a data-adaptive sieve, ten folds | `ey_regimen[learned regimen]` | the fold-size-weighted average of the values of the rule sequences learned on each training fold, sum_v (n_v / n) Psi_{d_nv}(P_0) | `cleverly` cross-validated longitudinal TMLE of a learned three-node regimen, as in `learned-regimen-ltmle-three-node`, with every nuisance fitted by a data-adaptive sieve | -0.0022 to 0.000693 | 0.9525 | 1.0264 | pass |
<!-- /generated -->

## Theory properties

Every property cell fits n = 3,200 on the one law.

| family | what it asks | how it fails |
| --- | --- | --- |
| `interval_calibration` | does the SE ratio of the adaptive fit (8,400 replications) lie inside 0.93 to 1.07, and its coverage inside 0.92 to 0.98 | a shrunken-SE control multiplies each SE by 0.80, and a noise control adds noise of one asymptotic SD over $\sqrt{n}$ to each estimate. Each control's SE-ratio interval must fall below the band |

The noise scale is the three-node study's, the SD of $\sqrt{n}$ times the estimate at its
declared learners' limit sequence, 1.015554. No verdict reads it as an efficiency bound.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `interval_calibration` | `adaptive_three_node__adaptive` | positive | the censored three-node learned-regimen law with every nuisance a sieve whose basis grows with the fitting rows: an additive spline-and-binary logistic sieve for the node-3 regression and the treatment and censoring models, a tensor spline-by-binary ridge sieve at nodes 1 and 2, n = 3,200: the declared fit with the sieve learners | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9389 to 0.9518, SE ratio 0.9472 to 0.9861 | pass |
| `interval_calibration` | `adaptive_three_node__noise_control` | control | the censored three-node learned-regimen law with every nuisance a sieve whose basis grows with the fitting rows: an additive spline-and-binary logistic sieve for the node-3 regression and the treatment and censoring models, a tensor spline-by-binary ridge sieve at nodes 1 and 2, n = 3,200: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8351 to 0.8555, SE ratio 0.7194 to 0.7488 | pass |
| `interval_calibration` | `adaptive_three_node__shrunken_se_control` | control | the censored three-node learned-regimen law with every nuisance a sieve whose basis grows with the fitting rows: an additive spline-and-binary logistic sieve for the node-3 regression and the treatment and censoring models, a tensor spline-by-binary ridge sieve at nodes 1 and 2, n = 3,200: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8570 to 0.8762, SE ratio 0.7579 to 0.7895 | pass |
<!-- /generated -->

## Result

Every primary test and every gated property cell passed, and no fit failed. The primary test reads
coverage of 0.953 and an SE ratio of 1.026 over 1,200 draws. The calibration positive reads an SE
ratio of 0.966, with a 99% interval of 0.947 to 0.986, and coverage of 0.946 over 8,400 draws.
Each control fails as declared.

| reading | value | source |
| --- | --- | --- |
| primary tests passed | 1 of 1 | `performance-tests.csv` |
| gated property cells passed | 3 of 3 | `properties.csv` |
| failed fits | 0 | `manifest.json`, `properties.csv` and the run log |
| calibration SE-ratio interval | 0.9472 to 0.9861 | `properties.csv`, `adaptive_three_node__adaptive` |
| calibration coverage interval | 0.9389 to 0.9518 | `properties.csv`, `adaptive_three_node__adaptive` |

The support row was declared before the run. It needed the primary bias leg, coverage floor and SE
sanity and every `interval_calibration` verdict to pass. They passed. The learned regimen now reads experimental at every fit because
small effects can lead to undercoverage and the data cannot rule them out.

### The calibration positive

The SE ratio reads 0.966, inside the band and below 1, as the pilot predicted (0.975 at 4,000
draws). The reported SE is smaller than the spread of the estimates because the curve omits the
estimation term of the treatment and censoring fits. With correct parametric fits that omission is
conservative; with the sieves it costs about 3% of the SE here. The mean oracle SE at the fold rule
sequences is 0.0185, against a mean reported SE of 0.0200 and an error SD of 0.0207.

The reported interval is range-logit on the outcome's range. In the calibration positive it covers
0.946: the truth lies above it on 3.3% of draws and below it on 2.1%. An identity-scale Wald
interval with the same SE would cover 0.940, with the truth above it on 2.1% and below it on 3.9%.
The validated interval is the reported one.

### Nuisance error

The sieve's weight error is near-parametric with a larger constant. Its medians over the primary
replications are 0.040, 0.089 and 0.142 at nodes 1 to 3 (`harness.csv.gz`), against 0.024, 0.052
and 0.077 for the three-node study's correct parametric models over a 200-fit reference on the same
law. The sieve's error is 1.6 to 1.9 times the parametric one.

### The controls

The shrunken-SE and noise controls read SE ratios of 0.773 and 0.734, and coverage of 0.867 and
0.845. No primary or property draw raised a solver warning, and the rule refit found the fit's rules
on every row of every draw.

## Measured values

Names beginning `margin:` are thresholds declared before the run. The name beginning `bound:` is
the three-node study's SD of $\sqrt{n}$ times the estimate at its declared learners' limit sequence
over $\sqrt{3200}$. It sizes the noise control only, and no verdict reads it as an efficiency bound.
Everything else is measured from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1200 | primary replications |
| `n` | 3200 | observations per replication |
| `independent_tests_total` | 1 | parameter tests against the truth |
| `independent_tests_passed` | 1 | of those, passing |
| `property_cells_total` | 3 | gated repeated-sampling property cells |
| `property_cells_passed` | 3 | cells whose own and family verdicts pass |
| `subject_failures` | 0 | failed primary fits |
| `max_standardized_bias` | 0.0389 | largest absolute primary bias in error SDs |
| `min_coverage` | 0.9525 | lowest measured primary coverage |
| `min_coverage_ci_lower` | 0.9344 | lowest exact 99% primary coverage endpoint, against 0.90 |
| `min_se_ratio_ci_lower` | 0.9725 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.0860 | highest bootstrap primary SE-ratio endpoint |
| `performance[cleverly-learned-regimen-ltmle-three-node-adaptive/adaptive_three_node/ey_regimen[learned regimen]]:coverage` | 0.9525 | primary coverage |
| `performance[cleverly-learned-regimen-ltmle-three-node-adaptive/adaptive_three_node/ey_regimen[learned regimen]]:se_ratio` | 1.0264 | primary SE ratio |
| `mean_oracle_se_adaptive_three_node` | 0.0185 | mean oracle SE at the primary fits' fold rule sequences |
| `properties[interval_calibration/adaptive_three_node__adaptive]:se_ratio` | 0.9664 | calibration SE ratio |
| `properties[interval_calibration/adaptive_three_node__adaptive]:se_ratio_ci_lower` | 0.9472 | its interval, lower end |
| `properties[interval_calibration/adaptive_three_node__adaptive]:se_ratio_ci_upper` | 0.9861 | its interval, upper end |
| `properties[interval_calibration/adaptive_three_node__adaptive]:coverage` | 0.9456 | calibration coverage |
| `properties[interval_calibration/adaptive_three_node__adaptive]:coverage_ci_lower` | 0.9389 | its interval, lower end |
| `properties[interval_calibration/adaptive_three_node__shrunken_se_control]:se_ratio` | 0.7731 | shrunken-SE control SE ratio |
| `properties[interval_calibration/adaptive_three_node__noise_control]:se_ratio` | 0.7339 | noise control SE ratio |
| `bound:adaptive_three_node_standard_error` | 0.0180 | the SD at the three-node study's limit sequence over the root of n |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in error SDs |
| `margin:coverage_floor` | 0.9000 | validity floor the primary coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:shrunken_se_factor` | 0.8000 | factor the shrunken-SE control applies to each SE |
| `margin:type_i_ceiling` | 0.1000 | largest size a one-sided type-I bound may establish |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical SDs |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power control must clear |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:subject_failure_bound` | 0.0100 | the failed-fit bound of the committed run |
| `margin:subject_failures_allowed` | 12 | failed primary fits that bound allows |

## Limitations

| limitation | what it means for use |
| --- | --- |
| The learners the pass was measured with | The sieves are the learners this pass was measured with, not validated learners: the study does not show the interval calibrated for adaptive learners in general. Users pick and assess their own learners |
| A likelihood sieve over a class holding the truth | The logistic sieve's class contains the law's treatment and censoring mechanisms, so its error is near-parametric. A treatment or censoring learner outside that regime, such as a forest or a booster, whose error is slower and whose omitted term is not a projection, was not measured |
| The SE runs below the spread | The calibration SE ratio is 0.966, inside the band. The curve omits the treatment and censoring estimation term, which with adaptive fits makes the SE a little small rather than conservative |
| The outcome regressions are approximations | The estimator's own outcome regressions have targets that jump where the fold rules switch, and the sieves approximate them. The interval's validity rests on the treatment and censoring fits |
| The interval targets the learned sequences | The interval covers $\sum_v (n_v / n)\, \Psi_{d_{nv}}(P_0)$, the stacked value of the fit's own learned rule sequences, not the value of the optimal sequence |
| One law, one size, ten folds, three nodes | The study fits n = 3,200 on the three-node study's one law with ten folds. The evidence is limited to that design. Every learned regimen now reads experimental |
| The reported interval | The validated interval is the reported range-logit interval. The identity-scale Wald interval would cover 0.940, with its misses on the low side twice as common |

## Reproduction

The [fixture README](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_regimen_ltmle_three_node_adaptive/README.md)
gives the run command and the run form. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_regimen_ltmle_three_node_adaptive/manifest.json)
records the seeds, the margins, the estimator configuration, the source hashes and the result
hashes. The [run log](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_regimen_ltmle_three_node_adaptive/run.log)
records the commit, the clean tree, the runtime and the wall time. The
[replications](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_regimen_ltmle_three_node_adaptive/replicates.parquet),
the [truth harness](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_regimen_ltmle_three_node_adaptive/harness.csv.gz)
and the [property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_regimen_ltmle_three_node_adaptive/properties.csv)
carry every published row.

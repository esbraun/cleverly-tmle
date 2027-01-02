# Repeated point-treatment cross-fitted TMLE

**Recorded before** X151's F5 and F18, the smaller sparse-arm leverage correction and the
calibrated variance propensity. A paired probe of 20 draws of both versions moves the standard
errors by factors of 0.986 to 1.022, and no passing verdict turns red when the committed rows are
rescaled by them, so the result stands.
The [recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.
The run also predates the interval for attributable risk or fraction that accounts for shared observations. Point estimates stand. Wider limits preserve coverage floors on the same fits. Other interval checks describe the recorded run.
This run also predates the [binary PAF correction](../policy-ratio-interval.md) in X424.
The change leaves bias fixed. No evidence suggests a shift as large as the acceptance margin.

This run predates X433. The [independent interval](../inference.md#independent-attributable-intervals)
can widen for binary attributable effects when a group has no observed
followers. Points and curves stay fixed, with no evidence of a change in verdict.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). A paired screen of the first seven draws of each
cell at both versions moves each estimate by less than 0.0001 standard errors and a cell's average
standard error by less than 0.01 percent, and changes the coverage of no interval, so the result
stands.

This study validates `cleverly`'s repeated stacked CV-TMLE report: five-fold nuisance fitting,
one pooled targeting update per draw, whole-sample plug-in evaluation, median aggregation over
three independent fold draws, and the split-adjusted median variance. Risk ratios and odds ratios
are aggregated on their log inference scale.

For draw-specific points $\hat\psi_r$ and variances $\hat\sigma_r^2$, the report is

$$
\widetilde\psi = \operatorname{median}_r(\hat\psi_r), \qquad
\widetilde\sigma^2 = \operatorname{median}_r\left\{
\hat\sigma_r^2 + (\hat\psi_r - \widetilde\psi)^2
\right\}.
$$

[Chernozhukov et al. (2018), Definition 3.3 and equation
(3.14)](https://academic.oup.com/ectj/article/21/1/C1/5056401) supply this fixed-repeat rule.
[zEpid at `16a0f96`](https://github.com/pzivich/zEpid/blob/16a0f96f8b2c65df8715085801f21757d1478e1e/zepid/causal/doublyrobust/crossfit.py#L1602-L1641)
independently implements the same point and variance calculation for repeated cross-fit TMLE.
**No canonical implementation is compared.** zEpid is an aggregation-level comparator, not a
canonical implementation of the complete estimator. It trains each nuisance on one partition and
targets separately inside validation partitions. `cleverly` trains on the complement and makes one
stacked pooled targeting update. The zero-row equivalence artifact records the absence of a
full-method comparator.

## What was tested

| setting | declaration |
| --- | --- |
| primary construction | five folds, three complete fold draws, pooled targeting and whole-sample evaluation |
| primary folds | unstratified, drawn from the estimator's own seed |
| primary outcome scale | declared `q_bounds` of 0 to 1 on the continuous law, identity and no declaration on the binary law |
| primary variance | median within-draw variance plus squared split displacement |
| primary estimands | arm means, ATE, ATT, ATC, observed mean, PAR, PAF, RR, and OR where defined by the law |
| primary laws | binary and bounded-continuous point-treatment laws with exact truth |
| Monte Carlo inference | 99% intervals around all declared endpoints |

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| binary-outcome law | `atc` | average effect on the untreated | `cleverly` repeated stacked CV-TMLE | -0.0017 to 0.0039 | 0.9525 | 1.0230 | pass |
| binary-outcome law | `ate` | average treatment effect | `cleverly` repeated stacked CV-TMLE | -0.0015 to 0.0040 | 0.9563 | 1.0151 | pass |
| binary-outcome law | `att` | average effect on the treated | `cleverly` repeated stacked CV-TMLE | -0.0014 to 0.0043 | 0.9600 | 1.0224 | pass |
| binary-outcome law | `ey0` | counterfactual mean under no treatment | `cleverly` repeated stacked CV-TMLE | -0.0027 to 0.0014 | 0.9537 | 0.9962 | pass |
| binary-outcome law | `ey1` | counterfactual mean under treatment | `cleverly` repeated stacked CV-TMLE | -0.0013 to 0.0026 | 0.9525 | 1.0273 | pass |
| binary-outcome law | `ey_obs` | observed outcome mean under the natural course | `cleverly` repeated stacked CV-TMLE | -0.0014 to 0.0016 | 0.9387 | 0.9705 | pass |
| binary-outcome law | `or` | marginal odds ratio, reported on the log scale | `cleverly` repeated stacked CV-TMLE | -0.0045 to 0.0183 | 0.9563 | 1.0150 | pass |
| binary-outcome law | `paf` | population attributable fraction | `cleverly` repeated stacked CV-TMLE | -0.0014 to 0.0048 | 0.9537 | 1.0138 | pass |
| binary-outcome law | `par` | population attributable risk | `cleverly` repeated stacked CV-TMLE | -0.000726 to 0.0022 | 0.9587 | 1.0156 | pass |
| binary-outcome law | `rr` | marginal risk ratio, reported on the log scale | `cleverly` repeated stacked CV-TMLE | -0.0024 to 0.0101 | 0.9563 | 1.0079 | pass |
| bounded continuous-outcome law with effect modification | `atc` | average effect on the untreated | `cleverly` repeated stacked CV-TMLE | -0.000375 to 0.000887 | 0.9613 | 1.0337 | pass |
| bounded continuous-outcome law with effect modification | `ate` | average treatment effect | `cleverly` repeated stacked CV-TMLE | -0.000364 to 0.000816 | 0.9663 | 1.0397 | pass |
| bounded continuous-outcome law with effect modification | `att` | average effect on the treated | `cleverly` repeated stacked CV-TMLE | -0.000340 to 0.000925 | 0.9550 | 1.0242 | pass |
| bounded continuous-outcome law with effect modification | `ey0` | counterfactual mean under no treatment | `cleverly` repeated stacked CV-TMLE | -0.000855 to 0.000482 | 0.9375 | 0.9637 | pass |
| bounded continuous-outcome law with effect modification | `ey1` | counterfactual mean under treatment | `cleverly` repeated stacked CV-TMLE | -0.000701 to 0.000783 | 0.9600 | 1.0214 | pass |
| bounded continuous-outcome law with effect modification | `ey_obs` | observed outcome mean under the natural course | `cleverly` repeated stacked CV-TMLE | -0.000874 to 0.000607 | 0.9350 | 0.9607 | pass |
| bounded continuous-outcome law with effect modification | `par` | population attributable risk | `cleverly` repeated stacked CV-TMLE | -0.000356 to 0.000462 | 0.9563 | 1.0034 | pass |
<!-- /generated -->

## Theory properties

Every inherited cell samples an outcome in the open interval 0 to 1, drawn as a beta variate
around the law's conditional mean. A proportion has a known support, so each cell declares
`q_bounds` of 0 to 1 and the outcome scaler is the identity. Each law is a bounded twin of the
Gaussian law the ordinary point-treatment row samples, and it keeps that law's treatment
mechanism unchanged. `tests/studies/bounded_cv_laws.py` records the pilot measurement behind
every declared constant.

The double-robustness cells use a bounded nonlinear confounded law with exact ATE 0.2368749. Its
treatment mechanism stays between 0.076 and 0.924, so the configured bounds do not clip it. Its
conditional mean stays between 0.088 and 0.924 on the quadrature grid, so both beta shapes stay
away from zero.

The wrong main-effects outcome regression imposes a constant contrast, while the true contrast
varies with `W1` and `I(W2 > 0)`. The treatment-correct cell uses n = 2,000. The other three
cells use n = 700. Each cell uses 1,200 replications and the existing predeclared margin.

The root-n ladder and the calibration cell sample a bounded linear law with exact ATE 0.1072047.
A quasibinomial solver recovers that law's six coefficients to 1.4e-15 on a quadrature grid, so
both nuisances are correctly specified there.

The repeat-stability cells stay on the binary law, because they vary the fold seed rather than
the sample. They hold one binary-law sample of 1,000 rows fixed across 400 fold-seed trials. Each
trial fits the three-draw median, and it fits draws 0 and 1 alone at the two seeds that the
three-draw plan derives. The two positive rows share one ratio: the three-repeat ATE spread over
the spread of draw 0. Their 99% paired-bootstrap upper endpoint must fall below 1.

The control row reads the spread of draw 1 over the spread of draw 0. Draws 0 and 1 are
independent fold draws of one sample, so the true ratio is 1. The control passes when its 99%
upper endpoint reaches 1, which happens with probability about 0.995 at a true ratio of 1. A
control with its endpoint below 1 shows a defect in the ratio, the bootstrap or the draw seeds.
The control resamples with a stream of its own. The three rows share one verdict.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `double_robustness` | `both_correct` | positive | both the outcome regression and the treatment mechanism are correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.000589 to 0.0011, margin 0.0029, SE ratio 0.9787 | pass |
| `double_robustness` | `both_wrong` | control | both nuisances are misspecified | bias interval must fall entirely outside the margin, with the reported standard error still on the scale of the empirical spread | bias -0.0359 to -0.0335, margin 0.0040, SE ratio 1.0224 | pass |
| `double_robustness` | `outcome_correct` | positive | only the outcome regression is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.000840 to 0.000728, margin 0.0026, SE ratio 1.0596 | pass |
| `double_robustness` | `treatment_correct` | positive | only the treatment mechanism is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.000818 to 0.000668, margin 0.0025, SE ratio 0.9740 | pass |
| `interval_calibration` | `correctly_specified` | positive | both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9360 to 0.9597, SE ratio 0.9690 to 1.0444 | pass |
| `power` | `alternative` | positive | the same test applied to a law with a real effect | rejection lower bound clears the minimum power | rejection 1, 0.9868 to 1 | pass |
| `repeat_stability` | `one_repeat` | positive | the ATE from each repeated fit's first actual fold draw, alone on the same fixed sample; the base of both spread ratios | the pair's verdict: the spread of the median over this spread stays under the declared boundary | spread ratio 0.6349, 0.5643 to 0.7150, boundary 1 | pass |
| `repeat_stability` | `second_draw_control` | control | the ATE from each repeated fit's second actual fold draw, alone | the spread of an independent single draw over the first draw's spread must not fall below the declared boundary (no reduction exists to read) | spread ratio 0.9910, 0.8605 to 1.1366, boundary 1, reached by the upper endpoint | pass |
| `repeat_stability` | `three_repeats` | positive | the median ATE over three fold draws across labelled base seeds | the paired spread-ratio upper endpoint must fall below the declared boundary | spread ratio 0.6349, 0.5643 to 0.7150, boundary 1 | pass |
| `root_n_and_efficiency` | `n_2000` | positive | bias, coverage and SE calibration at n = 2,000 | bias inside the margin, coverage clears the floor, SE ratio inside the sanity band | bias 0.000054, coverage 0.9136 to 0.9585, SE ratio 0.9704 | pass |
| `root_n_and_efficiency` | `n_500` | positive | bias, coverage and SE calibration at n = 500 | bias inside the margin, coverage clears the floor, SE ratio inside the band | bias -0.000305, coverage 0.9447 to 0.9796, SE ratio 1.0273 | pass |
| `root_n_and_efficiency` | `n_8000` | positive | bias, coverage and SE calibration at n = 8,000 | bias inside the margin, coverage clears the floor, SE ratio inside the sanity band | bias 0.000055, coverage 0.9223 to 0.9647, SE ratio 1.0004 | pass |
| `root_n_rate` | `empirical_sd` | positive | log empirical spread of the estimates regressed on log n across three sizes | slope interval inside the root-n band and excluding -1/4 | slope -0.5356 to -0.4707 | pass |
| `root_n_rate` | `reported_se` | positive | the same regression applied to the mean reported standard error | slope interval inside the root-n band and excluding -1/4 | slope -0.5134 to -0.5109 | pass |
| `type_i_error` | `sharp_null` | positive | a confounded law whose true contrast is exactly zero | one-sided rejection bound stays under the declared type-I ceiling | rejection 0.0425, 0.0208 to 0.0757 | pass |
<!-- /generated -->

## Result

The median repeated estimator and every declared repeated-sampling property passed. The
repeat-stability ratio was 0.6349, with a 99% interval from 0.5643 to 0.7150. The control ratio of
the second draw over the first draw was 0.9910, with a 99% interval from 0.8605 to 1.1366. Its
upper endpoint reaches 1, so the rule reads no reduction where none exists. Mean aggregation is
not a public option. This record tests the method that the library ships.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 800 | primary replications per law |
| `n` | 1000 | observations per primary replication |
| `independent_tests_total` | 17 | estimand-law tests against truth |
| `independent_tests_passed` | 17 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 15 | repeated-sampling property cells |
| `property_cells_passed` | 15 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0557 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9350 | lowest measured primary-study coverage |
| `min_coverage_ci_lower` | 0.9092 | lowest exact 99% primary coverage endpoint |
| `min_se_ratio_ci_lower` | 0.9003 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.1090 | highest bootstrap primary SE-ratio endpoint |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the estimator's own intervals |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:type_i_ceiling` | 0.1000 | largest size the one-sided type-I bound may establish |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:minimum_power` | 0.8000 | rejection lower bound the power control must clear |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate the root-n interval must exclude |
| `margin:union_model_se_lower` | 0.1000 | union-model SE-ratio screen, lower limit |
| `margin:union_model_se_upper` | 10 | union-model SE-ratio screen, upper limit |
| `margin:repeat_spread_ratio` | 1 | largest accepted upper endpoint for the paired repeat-stability spread ratio |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 8 | the same bound, in primary replications |

## Limitations

| limitation | what it means for use |
| --- | --- |
| The row publishes under the reporting policy, not gated | Every declared cell is green. The `reporting` policy does not assert that, so the fast tier recomputes each verdict and does not fail on a red one |
| There is no full-method cross-implementation evidence | zEpid corroborates the aggregation formula, not the complement-trained stacked pooled estimator |
| The study does not claim median superiority | Median is the source-backed reporting standard, not an option chosen because this law makes it beat a mean alternative |
| The second-draw control tests the rule, not the repeat layer | Draws 0 and 1 are exchangeable, so the true ratio is 1. The control checks that the `U < 1` rule and its bootstrap read no reduction where none exists. The positive rows carry the evidence of the reduction |
| The stability law and repeat budget are fixed | Spread reduction is measured on one fixed binary-law sample at one versus three fold draws. It does not establish behavior for other samples, laws, or arbitrary repeat counts |
| The continuous evidence needs a known outcome support | The continuous primary law and every inherited property cell draw a proportion and declare `q_bounds` of 0 to 1. The row says nothing about a continuous outcome whose support the analyst does not know, because the package refuses that composition under cross-fitting |
| Each draw uses one unstratified split | The outer split reads neither the treatment nor the outcome, and the fit asserts the realized scheme. The row does not establish a stratified or grouped split, or a supplied plan |
| Inference is marginal | Coordinatewise medians do not supply joint covariance or post-fit contrasts; the central-draw curve does not support simultaneous bands for the split-adjusted estimator |
| The scientific scope is point treatment | The row does not validate clustering, observation weights, missing outcomes, longitudinal data, bootstrap inference, or severe positivity violations outside the declared law |

The study used the median of 3 splits of 5 folds.

## Reproduction

The [fixture README](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/repeated_crossfit/README.md)
gives the regeneration command. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/repeated_crossfit/manifest.json)
records the seeds, margins, exact estimator configuration, source hashes, and result hashes. The
[replications](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/repeated_crossfit/replicates.parquet)
and [property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/repeated_crossfit/properties.csv)
carry every published row.

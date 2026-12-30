# Learned three-node regimens

**Recorded before** the [outcome floor](../point-treatment-tmle.md#the-outcome-floor) that targeting
resolves from the outcome (X337). A paired probe of 234 committed draws of each cell that the screen
marked, at both versions, moves a cell's mean estimate by at most 0.001 standard errors, one
estimate by 0.01, and a cell's average standard error by less than 0.01 percent, and changes the
coverage of no interval; the committed rows, shifted by the probe's changes, keep every verdict, so
the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The run also predates X335, which adds the estimated covariance between folds. This study
measured the curve interval on a law where the rules settle. The estimate and curve are unchanged.
A refit of 40 committed draws of each cell lengthens the primary standard error by 4% and gives the
[forecast](https://github.com/esbraun/cleverly-tmle/blob/main/tests/diagnostics/x335_fold_covariance/forecast.csv).
Every verdict holds: the calibration ratio goes from 1.000 to about 1.03, and the shrunken-error
control stays below the band. The
[study of that covariance](learned-regimen-fold-covariance.md) measures the interval that ships now on this
law, with an SE ratio of 1.038 and coverage of 0.959, and at small effects.

This study validates the interval of the cross-validated longitudinal TMLE of a learned regimen
at three decision nodes, `LTMLE(LearnedRegimen(), n_folds=10)`, on a censored panel with a binary
treatment at each node and an end-of-study binary outcome. Each training fold $v$ learns its rule
sequence $d_{nv} = (d_{nv,1}, d_{nv,2}, d_{nv,3})$ by backward plug-in Q-learning, stratified by
the arms before each node, inside its own untargeted recursion. Each validation row is evaluated
under its own fold's sequence, and one pooled logistic fluctuation targets each node.
[Learned regimens](../longitudinal-tmle.md#learned-regimens) gives the construction and its
conditions. The [two-node study](learned-regimen-ltmle.md) measures the same estimator at two
nodes.

The target is data-adaptive: $\tilde\psi_{0n} = \sum_v (n_v / n)\, \Psi_{d_{nv}}(P_0)$, the
stacked value of the rule sequences the folds learned. That is not the value of the optimal
sequence. Each replication carries its own truth, and every statistic reads the error, the
estimate minus that truth.
[A truth that varies by replication](../../development/method-benchmarking.md#a-truth-that-varies-by-replication)
gives the rule.

**No canonical implementation is compared.** No maintained package fits a learned multi-node
regimen by cross-validated TMLE. A zero-row equivalence artifact records the absence of a
comparator.

## What was tested

| setting | declaration |
| --- | --- |
| law | $W_1 \sim U(-1, 1)$, $W_2 \sim \operatorname{Bernoulli}(0.5)$; $\operatorname{logit} g_1 = 1.4 W_1 - 0.3 W_2$; $\operatorname{logit} P(C_1 = 1) = 2.5 + 0.3 W_1$; $L_2 \sim \operatorname{Bernoulli}(\operatorname{expit}(0.4 W_1 + 0.3 W_2 - 0.6 A_1))$; $\operatorname{logit} g_2 = -0.2 + 0.5 L_2 + 0.4 A_1$; $\operatorname{logit} P(C_2 = 1) = 2.5 - 0.3 L_2$; $L_3 \sim \operatorname{Bernoulli}(\operatorname{expit}(-0.2 + 0.5 W_1 + 0.6 L_2 + 0.3 A_1 - 0.5 A_2))$; $\operatorname{logit} g_3 = -0.1 + 0.4 L_3 + 0.4 A_2$; $\operatorname{logit} P(C_3 = 1) = 2.5 - 0.2 L_3$; $\operatorname{logit} \bar Q_0 = (-0.3 - 0.3 W_1 - 0.2 W_2 + 0.3 L_2 + 0.3 L_3) + a_3 (-0.6 + 1.2 L_3 + 1.9 W_1 - 1.5 a_2 + 1.5 a_1) + a_2 (0.3 + 1.2 L_2 - 2.5 W_1 - 0.9 a_1) + a_1 (-1.4 + 2.2 W_1 + 1.7 W_2)$ |
| optimal sequence | each node's rule is a threshold in $W_1$ for each history, and each earlier rule reads the later ones. The optimal value is 0.877980 and the best static regimen's 0.6298. At the declared learners' limit, the nodes treat 48%, 50% and 49% of the rows that reach them, and 1.4%, 0.7% and 0% of rows lie within the near-tie margin of each node's boundary |
| fit | `LTMLE(LearnedRegimen(), n_folds=10, random_state=<fold seed>)` with the learners below and every other setting at its default, `repeats=1` |
| node-3 learner | `LogisticRegression(C=1e6)` on $(W_1, W_2, L_2, L_3)$, which predicts the observed share when a fit sees one class. In the Q-learning that learns the rules it is fitted per arm stratum, where it is a correct model. The estimator's own node-3 regression pools the followers' strata with no treatment column, so there it is an approximation |
| node-1 and node-2 learners | `declared`: least squares on the cubic basis of the history, each binary column entering once, an approximation. `squared_w1_three_node`: the same basis after squaring $W_1$, which keeps the confounder $W_1$ of $A_1$ only through its square at both nodes |
| treatment and censoring learners | main-terms logistic models, correct at every node, fitted in every cell |
| original support key | regimen kind `learned`, splitting `("cross_fitted",)`, missing `("censoring",)`, three binary nodes, an end-of-study binary outcome and every option at its default, pinned by `tests/unit/test_learned_regimen_three_node_harness.py` |
| truth | per replication: refit each fold's Q-learning on the fit's training rows with scikit-learn alone, require all three rules to equal the stored ones on every row, and integrate each fold's sequence exactly over $(W_2, L_2, L_3)$ and by 24-point Gauss-Legendre in $W_1$ between every point where some node's rule changes |
| stored variance | $\frac{1}{n(n-1)}\sum_i (Z_i - \hat\psi)^2$ of the stacked curve centred at the pooled estimate. The harness rebuilds the curve from the stored node steps and stops the run if its variance differs from the reported one by more than a relative $10^{-8}$ |
| primary budget | 1,200 replications at n = 3,200 |
| primary verdicts | the framework defaults: the 99% Student bias interval inside 0.25 SD, the lower end of the 99% Clopper-Pearson coverage interval at or above 0.90, and the SE-ratio interval inside 0.80 to 1.20 |
| seeds | `seed=20271989` and `resampling_seed=20271990` |
| policy | `gated` |

The law, the learners, the budgets, the seeds and the support-row conditions were fixed before any
run. `tests/unit/test_learned_regimen_three_node_design.py` pins the law's limit readings, the
declared n, the sizing on the pilot and the seeds. `tests/unit/test_learned_regimen_three_node_harness.py`
checks the integrator against Monte Carlo and adaptive quadrature, the rule refit, the exactness
gate, the validation-row control and the key. `tests/unit/test_longitudinal_learned_regimen_k.py`
holds the unit witnesses of the K-node construction.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| censored three-node panel with binary treatments and an end-of-study binary outcome, the declared learners, correct treatment and censoring models, ten folds | `ey_regimen[learned regimen]` | the fold-size-weighted average of the values of the rule sequences learned on each training fold, sum_v (n_v / n) Psi_{d_nv}(P_0) | `cleverly` cross-validated longitudinal TMLE of a learned three-node regimen: each fold's rule sequence learned by backward plug-in Q-learning, stratified by the arms before each node, on its training rows, each validation row evaluated under its own fold's sequence, one pooled fluctuation per node | -0.000690 to 0.0022 | 0.9433 | 0.9965 | pass |
<!-- /generated -->

## Theory properties

Every property cell fits n = 3,200 on the one law.

| family | what it asks | how it fails |
| --- | --- | --- |
| `interval_calibration` | does the SE ratio of the declared fit (7,200 replications) lie inside 0.93 to 1.07, and its coverage inside 0.92 to 0.98 | a shrunken-SE control multiplies each SE by 0.80, and a noise control adds noise of one asymptotic SD over $\sqrt{n}$ to each estimate. Each control's SE-ratio interval must fall below the band |
| `conservative_coverage` | with the misspecified `squared_w1_three_node` learner at nodes 1 and 2 and correct treatment and censoring models, is the bias interval inside the margin and the coverage interval's lower end at or above 0.92, with 4,800 replications | the control multiplies each SE by 0.80, and its coverage interval must lie wholly below 0.92. No verdict reads the SE ratio |
| `targeting_necessity` | does the fluctuation remove the plug-in's bias, for `squared_w1_three_node` and for the declared learners, with 1,200 replications each | the control is the same fit's untargeted plug-in, the mean of its stitched node-1 initial values. The positive's bias interval must lie inside the margin, the control's outside it, and the smaller displacement over the two labels must be at least 0.5 positive-arm SDs |
| `fold_locality` | is the fit, with each fold's sequence learned on its training rows, unbiased for the value of its own sequences, with 1,200 replications | the control fits the same sample and folds with each fold's sequence learned on its own validation rows, read against those sequences' value. Its bias interval must lie outside the margin, and the displacement must be at least 0.5 |

The noise scale is the SD of $\sqrt{n}$ times the estimate at the declared learners' limit
sequence, 1.015554 by the exact-mean limit, and no verdict reads it as an efficiency bound. The
`squared_w1_three_node` limit sequence is worth 0.6776, 0.20 below the optimum, and its
Q-learning plug-in is biased at its limit by 3.5 SEs at n = 3,200. The declared learners'
plug-in bias at n = 3,200 is a finite-sample bias. The design test
(`tests/unit/test_learned_regimen_three_node_design.py`) recomputes the sizing from the pinned
pilot readings.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `conservative_coverage` | `squared_w1_three_node__declared` | positive | the censored three-node learned-regimen law with misspecified node-1 and node-2 regressions that read W1 only through W1^2, correct logistic treatment and censoring models, n = 3,200: the declared fit with that pseudo-outcome learner and the correct treatment and censoring models | bias interval inside the margin, and the coverage interval's lower end at or above 0.92; the SE ratio is read by no verdict | bias -0.0027 to 0.000030, margin 0.0090, coverage 0.9340 to 0.9514, SE ratio 0.9807 | pass |
| `conservative_coverage` | `squared_w1_three_node__shrunken_coverage_control` | control | the censored three-node learned-regimen law with misspecified node-1 and node-2 regressions that read W1 only through W1^2, correct logistic treatment and censoring models, n = 3,200: the declared fit's standard errors multiplied by 0.80 | the coverage interval must lie wholly below 0.92 | coverage 0.8581 to 0.8832, SE ratio 0.7846 | pass |
| `fold_locality` | `three_node__fold_local` | positive | the censored three-node learned-regimen law with the declared learners: a logistic node-3 regression on (W1, W2, L2, L3) and cubic regressions at nodes 2 and 1, correct logistic treatment and censoring models, n = 3,200: the declared fit, each fold's rule sequence learned on the fold's training rows | bias interval inside the equivalence margin | bias -0.0011 to 0.0017, margin 0.0047 | pass |
| `fold_locality` | `three_node__validation_rows` | control | the censored three-node learned-regimen law with the declared learners: a logistic node-3 regression on (W1, W2, L2, L3) and cubic regressions at nodes 2 and 1, correct logistic treatment and censoring models, n = 3,200: the same sample and folds, with each fold's rule sequence learned on the fold's own validation rows, read against the value of those sequences | bias interval must fall entirely outside the margin | bias 0.1185 to 0.1221, margin 0.0060 | pass |
| `interval_calibration` | `three_node__declared` | positive | the censored three-node learned-regimen law with the declared learners: a logistic node-3 regression on (W1, W2, L2, L3) and cubic regressions at nodes 2 and 1, correct logistic treatment and censoring models, n = 3,200: the declared fit with the study's learners | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9471 to 0.9600, SE ratio 0.9784 to 1.0221 | pass |
| `interval_calibration` | `three_node__noise_control` | control | the censored three-node learned-regimen law with the declared learners: a logistic node-3 regression on (W1, W2, L2, L3) and cubic regressions at nodes 2 and 1, correct logistic treatment and censoring models, n = 3,200: a declared scale of independent noise is added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8357 to 0.8577, SE ratio 0.7194 to 0.7498 | pass |
| `interval_calibration` | `three_node__shrunken_se_control` | control | the censored three-node learned-regimen law with the declared learners: a logistic node-3 regression on (W1, W2, L2, L3) and cubic regressions at nodes 2 and 1, correct logistic treatment and censoring models, n = 3,200: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8717 to 0.8914, SE ratio 0.7833 to 0.8180 | pass |
| `targeting_necessity` | `squared_w1_three_node__targeted` | positive | the censored three-node learned-regimen law with misspecified node-1 and node-2 regressions that read W1 only through W1^2, correct logistic treatment and censoring models, n = 3,200: the declared fit with those learners, so targeting does the adjusting | bias interval inside the equivalence margin | bias -0.0047 to 0.000436, margin 0.0087 | pass |
| `targeting_necessity` | `squared_w1_three_node__untargeted` | control | the censored three-node learned-regimen law with misspecified node-1 and node-2 regressions that read W1 only through W1^2, correct logistic treatment and censoring models, n = 3,200: the same fit's untargeted plug-in, the mean of its stitched node-1 initial values, with no fluctuation | bias interval must fall entirely outside the margin | bias 0.1124 to 0.1161, margin 0.0062 | pass |
| `targeting_necessity` | `three_node__targeted` | positive | the censored three-node learned-regimen law with the declared learners: a logistic node-3 regression on (W1, W2, L2, L3) and cubic regressions at nodes 2 and 1, correct logistic treatment and censoring models, n = 3,200: the declared fit with those learners, so targeting does the adjusting | bias interval inside the equivalence margin | bias -0.000605 to 0.0023, margin 0.0049 | pass |
| `targeting_necessity` | `three_node__untargeted` | control | the censored three-node learned-regimen law with the declared learners: a logistic node-3 regression on (W1, W2, L2, L3) and cubic regressions at nodes 2 and 1, correct logistic treatment and censoring models, n = 3,200: the same fit's untargeted plug-in, the mean of its stitched node-1 initial values, with no fluctuation | bias interval must fall entirely outside the margin | bias 0.0160 to 0.0185, margin 0.0042 | pass |
<!-- /generated -->

## Result

Every primary test and every gated property cell passed, and no fit failed. The primary test
reads coverage of 0.943 and an SE ratio of 0.997 over 1,200 draws. The calibration positive reads
an SE ratio of 1.000, with a 99% interval of 0.978 to 1.022, and coverage of 0.954 over 7,200
draws. Each control fails as declared.

| reading | value | source |
| --- | --- | --- |
| primary tests passed | 1 of 1 | `performance-tests.csv` |
| gated property cells passed | 11 of 11 | `properties.csv` |
| failed fits | 0 | `manifest.json`, `properties.csv` and the run log |
| calibration SE-ratio interval | 0.9784 to 1.0221 | `properties.csv`, `three_node__declared` |
| calibration coverage interval | 0.9471 to 0.9600 | `properties.csv`, `three_node__declared` |

The support row was declared before the run. It needed the primary bias leg, coverage floor and
SE sanity, every `interval_calibration`, `conservative_coverage`, `targeting_necessity` and
`fold_locality` verdict to pass. They passed. The learned regimen now reads experimental at every fit because
small effects can lead to undercoverage and the data cannot rule them out.

### The calibration positive

The SE ratio reads 1.000, and its interval is centred on 1 inside the band. Coverage reads 0.954.
The primary cell reads an SE ratio of 0.997 and coverage of 0.943 at 1,200 draws. Coverage of
the learned regimen rests on the correct treatment and censoring models: the reported curve omits
the $D_g$ term, which makes it conservative when those models are correct.

Every fit raised `SparseInfluenceWarning`: the pilot read a Kish size of about 25 to 60 of the
3,200 rows, and an influence curve with kurtosis near 90 and skewness near $-8$. The reported
interval is range-logit on the outcome's range, and its tails balance: the calibration positive
misses below on 2.6% of draws and above on 2.0%. An identity-scale Wald interval with the same SE
would miss on 1.4% and 4.0%. The validated interval is the reported one; a one-sided or
identity-scale use of the SE is not covered by this study.

### The controls

The shrunken-SE and noise controls read SE ratios of 0.800 and 0.734. With
`squared_w1_three_node`, the targeted fit covers at 0.943 and its control at 0.871. Both SE x 0.80
controls read the symmetric Wald interval at the shrunken SE, as in the two-node study. The
untargeted plug-in is biased by 0.114 with `squared_w1_three_node` and by 0.0172 with the
declared learners, 4.58 and 1.03 of their own SDs, and the targeted fits' bias intervals sit
inside the margin. With each fold's sequence learned on its validation rows, the fit is biased by
0.120 against the value of those sequences, 5.00 of its own SDs, so the instrument resolves rules
learned on the rows that evaluate them.

No primary or property draw raised a solver warning, and the rule refit found the fit's rules on
every row of every draw.

## Measured values

Names beginning `margin:` are thresholds declared before the run. The name beginning `bound:` is
the SD of $\sqrt{n}$ times the estimate at the declared learners' limit sequence over
$\sqrt{3200}$. It sizes the noise control only, and no verdict reads it as an efficiency bound.
Everything else is measured from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1200 | primary replications |
| `n` | 3200 | observations per replication |
| `independent_tests_total` | 1 | parameter tests against the truth |
| `independent_tests_passed` | 1 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 11 | gated repeated-sampling property cells |
| `property_cells_passed` | 11 | cells whose own and family verdicts pass |
| `subject_failures` | 0 | failed primary fits |
| `max_standardized_bias` | 0.0391 | largest absolute primary bias in error SDs |
| `min_coverage` | 0.9433 | lowest measured primary coverage |
| `min_coverage_ci_lower` | 0.9239 | lowest exact 99% primary coverage endpoint, against 0.90 |
| `min_se_ratio_ci_lower` | 0.9435 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.0532 | highest bootstrap primary SE-ratio endpoint |
| `performance[cleverly-learned-regimen-ltmle-three-node/three_node/ey_regimen[learned regimen]]:coverage` | 0.9433 | primary coverage |
| `performance[cleverly-learned-regimen-ltmle-three-node/three_node/ey_regimen[learned regimen]]:se_ratio` | 0.9965 | primary SE ratio |
| `mean_oracle_se_three_node` | 0.0182 | mean oracle SE at the primary fits' fold rule sequences |
| `properties[interval_calibration/three_node__declared]:se_ratio` | 0.9997 | calibration SE ratio |
| `properties[interval_calibration/three_node__declared]:se_ratio_ci_lower` | 0.9784 | its interval, lower end |
| `properties[interval_calibration/three_node__declared]:se_ratio_ci_upper` | 1.0221 | its interval, upper end |
| `properties[interval_calibration/three_node__declared]:coverage` | 0.9539 | calibration coverage |
| `properties[interval_calibration/three_node__shrunken_se_control]:se_ratio` | 0.7998 | shrunken-SE control SE ratio |
| `properties[interval_calibration/three_node__noise_control]:se_ratio` | 0.7340 | noise control SE ratio |
| `properties[conservative_coverage/squared_w1_three_node__declared]:coverage` | 0.9431 | `squared_w1_three_node` coverage |
| `properties[conservative_coverage/squared_w1_three_node__declared]:coverage_ci_lower` | 0.9340 | its interval, lower end, against 0.92 |
| `properties[conservative_coverage/squared_w1_three_node__shrunken_coverage_control]:coverage` | 0.8710 | coverage control |
| `properties[conservative_coverage/squared_w1_three_node__shrunken_coverage_control]:coverage_ci_upper` | 0.8832 | its interval, upper end, against 0.92 |
| `properties[targeting_necessity/squared_w1_three_node__untargeted]:bias` | 0.1143 | untargeted plug-in bias, `squared_w1_three_node` |
| `properties[targeting_necessity/squared_w1_three_node__untargeted]:standardized_bias` | 4.5822 | in its own SDs |
| `properties[targeting_necessity/three_node__untargeted]:bias` | 0.0172 | untargeted plug-in bias, declared learners |
| `properties[targeting_necessity/three_node__untargeted]:standardized_bias` | 1.0250 | in its own SDs |
| `properties[targeting_necessity/squared_w1_three_node__targeted]:standardized_bias` | -0.0619 | targeted standardized bias, `squared_w1_three_node` |
| `properties[targeting_necessity/three_node__targeted]:standardized_bias` | 0.0433 | targeted standardized bias, declared learners |
| `properties[targeting_necessity/three_node__targeted]:targeting_displacement` | 0.8446 | the smaller displacement over the two labels, in positive-arm SDs |
| `properties[fold_locality/three_node__validation_rows]:bias` | 0.1203 | validation-row control bias |
| `properties[fold_locality/three_node__validation_rows]:standardized_bias` | 4.9952 | in its own SDs |
| `properties[fold_locality/three_node__fold_local]:standardized_bias` | 0.0149 | fold-local standardized bias |
| `properties[fold_locality/three_node__fold_local]:fold_locality_displacement` | 6.3408 | the fold-locality displacement |
| `bound:three_node_standard_error` | 0.0180 | the SD at the limit sequence over the root of n |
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
| `margin:targeting_displacement` | 0.5000 | smallest displacement the necessity pair must show |
| `margin:fold_locality_displacement` | 0.5000 | smallest displacement the fold-locality pair must show |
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
| There is no cross-implementation evidence | No maintained package fits a learned multi-node regimen by cross-validated TMLE. The row rests on accuracy against the truth and on the theory properties |
| The interval targets the learned sequences | The interval covers $\sum_v (n_v / n)\, \Psi_{d_{nv}}(P_0)$, the stacked value of the fit's own learned rule sequences, not the value of the optimal sequence |
| One law, one size, ten folds, three nodes | The study fits n = 3,200 on one law with three binary nodes, censoring at each node, an end-of-study binary outcome and ten folds. The evidence is limited to that design. Every learned regimen now reads experimental |
| Coverage rests on the treatment and censoring models | Those models are correct in every cell. The reported curve omits the $D_g$ term, so it is conservative when they are correct maximum-likelihood fits (Corollary 3 of van der Laan and Luedtke 2015). A misspecified treatment or censoring model was not measured |
| The learners the pass was measured with | The rules were learned with a cubic basis at nodes 1 and 2 and a logistic regression at node 3. This is information about the measurement, not a claim about other learners. The [adaptive three-node study](learned-regimen-ltmle-three-node-adaptive.md) measures the same fit with every nuisance a data-adaptive sieve. Users pick and validate their own learners. The estimator's own outcome regressions pool the followers' strata with no treatment column, so the declared learners are approximations there. `squared_w1_three_node` adds a misspecified learner at nodes 1 and 2 with $g$ correct, and claims coverage only |
| A sparse influence curve | Every fit raises `SparseInfluenceWarning`, with a Kish size of about 25 to 60 at n = 3,200. The validated interval is the reported range-logit interval, whose tails balance. A one-sided or identity-scale use of the SE was not measured, and the identity-scale Wald interval misses above about twice as often as below |
| Targeting necessity | Targeting removes the plug-in's bias for `squared_w1_three_node`, a limit bias, and for the declared learners, a finite-sample bias at n = 3,200 |
| A margin at every node | The law's limit rules have a margin. A learner whose limit rule has no margin gives a nonregular target whose interval under-covers, and no cell measures that regime |
| Compositions outside the row | The compositions that read experimental or refuse at two nodes (node bounds, `ratio_trim=`, a stopping rule, `treatment_probabilities=`, an uncensored panel, a continuous outcome, `repeats` above 1, `n_folds=1`, weights, clusters, a selecting learner and the refit surfaces) do so at three nodes |

## Reproduction

The [fixture README](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_regimen_ltmle_three_node/README.md)
gives the run command and the run form. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_regimen_ltmle_three_node/manifest.json)
records the seeds, the margins, the estimator configuration, the source hashes and the result
hashes. The [run log](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_regimen_ltmle_three_node/run.log)
records the commit, the clean tree, the runtime and the wall time of the resumed leg of the run;
the run resumed once after a machine restart from its checkpoints. The
[replications](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_regimen_ltmle_three_node/replicates.parquet),
the [truth harness](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_regimen_ltmle_three_node/harness.csv.gz)
and the [property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_regimen_ltmle_three_node/properties.csv)
carry every published row.

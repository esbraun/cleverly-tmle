# Covariance between folds of a learned regimen

**Recorded before** the [check for a constant treatment
level](../inference.md#a-difference-with-a-constant-treatment-level) (X385). In the recorded
samples, it withholds the interval in 178 of the 8,000 samples of `U8`, which has 500 rows. That is
2.2%, over the study's limit of 2% for missing intervals, so a new run with the check would show
`U8` red. Of the 178 intervals 169 had covered. The shown intervals of `U8` still cover 0.966. All
samples of `U1`, `U2`, `U3`, `O2`, `O3` and `N2` were fitted as well: each loses 0.7% to 1.2% of its
intervals, and all their gates hold, also with these counted as misses in the coverage. The other
settings were screened, 400 samples each: 5 lose the interval in `U6`, 8 in `R1`, which was already
red for withheld intervals, and at most 1 in any other setting with a gate. Of the settings without
a gate `S5` loses 15 and `S7` 13. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

This study checks the 95% interval of a [learned
regimen](../longitudinal-tmle.md#learned-regimens), whose variance is the variance of the influence
curve plus $\max(0, C)$. $C$ estimates the covariance between the folds, because each fold helps to
train the rules that the other folds evaluate. Without that term the interval covers 0.873 when the
treatment has no effect. With it the interval covers 0.943.

A pass here does not change the support label. Every learned regimen reads `experimental`.

Two of the 19 cells with a verdict are red, and both were forecast before the run:

- With treatment rare at both nodes (R1), the package withholds the interval of 11% of the fits.
- On the three-node law with adaptive learners (U10), the standard error is about 5% too long.

**No canonical implementation is compared.** No maintained package computes this variance. A
zero-row equivalence artifact records the absence.

## What was tested

| setting | declaration |
| --- | --- |
| law | the censored panels of the [two-node](learned-regimen-ltmle.md) and [three-node](learned-regimen-ltmle-three-node.md) studies, unchanged in P1, P2 and U10. The other cells change the treatment effects, and there the earlier treatment does not move the later covariate. With no effect every rule has the same value (`tests/studies/_learned_regimen_fold_covariance_law.py`) |
| fit | `LTMLE(LearnedRegimen(), n_folds=10)` with the learners of those studies and estimated treatment and censoring probabilities, except where a cell says otherwise. U8 and S6 use five folds because they have fewer rows |
| truth | the average value of the fit's own fold rules, weighted by fold size. Each draw learns every fold's rules again, requires them to equal the fit's, and integrates their value. In O1 and S6 all rules have one value, so nothing is integrated |
| draws | 2,000 for the primary and 310,000 for the properties, 1,000 to 64,000 to a cell. A pilot with its own seeds sized them |
| seeds | `seed=335`, with a stream for each cell |
| policy | `reporting`, because the pilot forecast the two red cells |

The cells, their limits and what each miss would have meant were fixed before the run, in
[the declaration](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/learned_regimen_fold_covariance.py).
`tests/unit/test_learned_regimen_fold_covariance_design.py` checks them. The fits ran at version 0.2.12. After later
changes to the package, two draws of each of six cells were fitted again and every
estimate and standard error was equal.

## Accuracy against known truth

The primary has two nodes and no effect. Its gate is a 99% lower coverage end of at least 0.90, a
bias inside 0.25 error SDs and an SE ratio inside 0.80 to 1.20.

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| censored two-node panel where neither decision has an effect, n = 2,000, ten folds | `ey_regimen[learned regimen]` | the fold-size-weighted average of the values of the rule sequences learned on each training fold, sum_v (n_v / n) Psi_{d_nv}(P_0) | `cleverly` cross-validated longitudinal TMLE of a learned regimen, its variance with the covariance between the folds | -0.0013 to 0.0024 | 0.9465 | 1.0055 | pass |
<!-- /generated -->

## Theory properties

| family | what must hold |
| --- | --- |
| `primary` | the primary gate on the same draws, with the count of their intervals |
| `calibration` | where the rules settle, the 99% coverage interval inside 0.92 to 0.98 and the 99% SE-ratio interval inside 0.93 to 1.07 |
| `coverage` | the lower end of the coverage interval at or above 0.92, and the same SE-ratio gate. U8 only reports its SE ratio |
| `controls` | without the term the coverage interval lies below 0.92. With the squares $(w_v T_{vu})^2$ in place of the products the SE ratio lies above 1.07 |
| `limits` | nothing. The cells are reported |

Coverage and the SE ratio read the intervals that the package shows. Every cell with a verdict also
turns red when more than 2% of its attempts show no interval, or more than 2% of its intervals leave
the term out because a pair of folds failed.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `calibration` | `P1` | positive | the law and learners of `learned-regimen-ltmle`, where the rules settle | the 99% coverage interval inside 0.92 to 0.98; the 99% SE-ratio interval inside 0.93 to 1.07; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9502 to 0.9587, SE ratio 1.0202 to 1.0507, 0 of 16,000 attempts without an interval | pass |
| `calibration` | `P2` | positive | the law and learners of `learned-regimen-ltmle-three-node`, where the rules settle | the 99% coverage interval inside 0.92 to 0.98; the 99% SE-ratio interval inside 0.93 to 1.07; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9564 to 0.9621, SE ratio 1.0275 to 1.0486, 0 of 32,000 attempts without an interval | pass |
| `controls` | `N1` | control | two nodes, no effect, the interval without the term | control: the 99% coverage interval below 0.92; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.8634 to 0.8827, SE ratio 0.7629 to 0.7943, 0 of 8,000 attempts without an interval | pass |
| `controls` | `N2` | control | two nodes, no effect, squares in place of the products of the term | control: the 99% SE-ratio interval above 1.07; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9873 to 0.9972, SE ratio 1.5424 to 1.6737, 0 of 2,000 attempts without an interval | pass |
| `coverage` | `O1` | positive | two nodes, no effect, a continuous outcome between 0 and 10 | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9396 to 0.9527, SE ratio 0.9874 to 1.0300, 0 of 8,000 attempts without an interval | pass |
| `coverage` | `O2` | positive | two nodes, no effect, known treatment and retention probabilities | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9321 to 0.9435, SE ratio 0.9696 to 1.0012, 0 of 12,000 attempts without an interval | pass |
| `coverage` | `O3` | positive | two nodes, no effect, no censoring | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9369 to 0.9484, SE ratio 0.9907 to 1.0265, 0 of 11,000 attempts without an interval | pass |
| `coverage` | `R1` | positive | two nodes, no effect, treatment rare at both nodes | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9377 to 0.9428, SE ratio 0.9639 to 0.9825, 7,259 of 64,000 attempts without an interval | **fail** |
| `coverage` | `U1` | positive | two nodes, no effect | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9356 to 0.9491, SE ratio 0.9835 to 1.0244, 0 of 8,000 attempts without an interval | pass |
| `coverage` | `U10` | positive | the law and the sieve learners of `learned-regimen-ltmle-three-node-adaptive` | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9491 to 0.9657, SE ratio 1.0163 to 1.0790, 0 of 4,000 attempts without an interval | **fail** |
| `coverage` | `U2` | positive | two nodes, an effect of 0.15 W1 on the logit at node 1 and of 0.15 L2 at node 2 | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9438 to 0.9564, SE ratio 1.0042 to 1.0474, 0 of 8,000 attempts without an interval | pass |
| `coverage` | `U3` | positive | two nodes, a constant effect of 0.05 on the logit at each node | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9393 to 0.9524, SE ratio 0.9918 to 1.0329, 0 of 8,000 attempts without an interval | pass |
| `coverage` | `U4` | positive | two nodes, an effect at node 1 alone | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9468 to 0.9556, SE ratio 1.0025 to 1.0326, 0 of 16,000 attempts without an interval | pass |
| `coverage` | `U5` | positive | two nodes, an effect at node 2 alone | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9457 to 0.9546, SE ratio 1.0035 to 1.0331, 0 of 16,000 attempts without an interval | pass |
| `coverage` | `U6` | positive | three nodes, no effect, n = 3,200 | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9459 to 0.9539, SE ratio 1.0067 to 1.0336, 0 of 20,000 attempts without an interval | pass |
| `coverage` | `U7` | positive | two nodes, no effect, 5 folds | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9467 to 0.9555, SE ratio 1.0122 to 1.0406, 0 of 16,000 attempts without an interval | pass |
| `coverage` | `U8` | positive | two nodes, no effect, 500 rows, 5 folds | the 99% coverage interval at or above 0.92; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9600 to 0.9707, SE ratio 1.0764 to 1.1209, 0 of 8,000 attempts without an interval | pass |
| `coverage` | `U9` | positive | three nodes, a constant effect of 0.05 on the logit at each node, n = 3,200 | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9463 to 0.9533, SE ratio 1.0178 to 1.0411, 0 of 26,000 attempts without an interval | pass |
| `limits` | `S1` | diagnostic | two nodes, a constant effect of 0.05, intercept-only outcome learners | none. The row is a diagnostic and states no verdict | coverage 0.9128 to 0.9346, SE ratio 0.9831 to 1.0484, 0 of 4,000 attempts without an interval | reported |
| `limits` | `S2` | diagnostic | two nodes, a constant effect of 0.05, intercept-only outcome learners, 5 folds | none. The row is a diagnostic and states no verdict | coverage 0.9214 to 0.9421, SE ratio 0.9987 to 1.0616, 0 of 4,000 attempts without an interval | reported |
| `limits` | `S3` | diagnostic | two nodes, no effect, outcome learners restricted to a few terms | none. The row is a diagnostic and states no verdict | coverage 0.9147 to 0.9363, SE ratio 0.9522 to 1.0092, 0 of 4,000 attempts without an interval | reported |
| `limits` | `S4` | diagnostic | two nodes, no effect, outcome terms chosen by BIC | none. The row is a diagnostic and states no verdict | coverage 0.9380 to 0.9564, SE ratio 0.9795 to 1.0376, 0 of 4,000 attempts without an interval | reported |
| `limits` | `S5` | diagnostic | two nodes, a constant effect of 0.2, outcome terms chosen by BIC | none. The row is a diagnostic and states no verdict | coverage 0.9426 to 0.9603, SE ratio 1.0102 to 1.0685, 0 of 4,000 attempts without an interval | reported |
| `limits` | `S6` | diagnostic | two nodes, no effect, boosted trees, 1,000 rows, 5 folds | none. The row is a diagnostic and states no verdict | coverage 0.9400 to 0.9734, SE ratio 1.1056 to 1.2413, 0 of 1,000 attempts without an interval | reported |
| `limits` | `S7` | diagnostic | two nodes, no effect, treatment rare at both nodes, known probabilities | none. The row is a diagnostic and states no verdict | coverage 0.9216 to 0.9423, SE ratio 0.9326 to 0.9994, 0 of 4,000 attempts without an interval | reported |
| `primary` | `primary` | positive | two nodes, no effect, the seeds of the primary rows | the 99% coverage interval at or above 0.90; the 99% bias interval inside a quarter of the standard deviation; the 99% SE-ratio interval inside 0.80 to 1.20; at most 2% of attempts without an interval and of intervals with a fallback pair | coverage 0.9322 to 0.9586, SE ratio 0.9669 to 1.0490, 0 of 2,000 attempts without an interval | pass |
<!-- /generated -->

## Result

The primary and 17 of the 19 cells with a verdict pass, both controls included. No fit failed and no
pair of folds failed.

**Where the rules do not settle**, the interval covers 0.938 to 0.951 in the `coverage` cells at 2,000
and 3,200 rows. At 500 rows it covers 0.966 and its standard error is about 10% too long.

**Where the rules settle**, it covers 0.955 at two nodes and 0.959 at three. The standard error is
about 4% too long, inside the band.

### R1: withheld intervals

The package shows 56,741 of 64,000 intervals. Each of the other 7,259 has the status
`truncated_cumulative_plugin`: the
[cumulative bound](../longitudinal-tmle.md#finite-sample-choices-that-are-part-of-the-algorithm)
clips too much of the weight for a safe interval. The intervals that the package shows cover 0.940.
The withheld ones would have covered 0.870, so the rule withholds the worse fits. The covariance term
does not enter that rule, so it does not change which intervals are withheld. The red cell records how
often a user with a rare treatment gets no interval.

### U10: a standard error that is too long

The SE ratio is 1.047, with a 99% interval of 1.016 to 1.079 against a limit of 1.07. Coverage is
0.958. The pilot read 1.101 on 832 draws. On committed draws of the [adaptive three-node
study](learned-regimen-ltmle-three-node-adaptive.md) the term makes the standard error 11% longer,
and without it that study read a ratio of 0.966. No check has established why the term adds more than
the estimate needs. One possibility is that the term is not centred where the rules settle.

### Other learners and a rarer arm

| cell | coverage | SE ratio |
| --- | --- | --- |
| S1, intercept-only outcome learners, a constant effect of 0.05 | 0.924 | 1.015 |
| S2, the same with five folds | 0.932 | 1.029 |
| S3, outcome learners restricted to a few terms, no effect | 0.926 | 0.980 |
| S4, outcome terms chosen by BIC, no effect | 0.948 | 1.008 |
| S5, outcome terms chosen by BIC, a constant effect of 0.2 | 0.952 | 1.039 |
| S6, boosted trees, no effect, 1,000 rows, five folds | 0.959 | 1.168 |
| S7, treatment rare at both nodes with known probabilities | 0.932 | 0.964 |

Learners that give everyone the same rule cover less than 0.95 when the effect is small, although
the mean standard error matches the spread.

## Fitting failures

No fit failed, in the primary or in any property cell.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2000 | primary replications |
| `n` | 2000 | observations per primary replication |
| `independent_tests_total` | 1 | implementation-estimand tests against known truth |
| `independent_tests_passed` | 1 | of those, passing |
| `property_cells_total` | 19 | property cells with a verdict |
| `property_cells_passed` | 17 | of those, passing |
| `property_cells_reported` | 7 | property cells reported without a verdict |
| `subject_failures` | 0 | primary replications lost to a fitting failure |
| `max_standardized_bias` | 0.0170 | absolute primary bias in error SDs |
| `performance[cleverly-learned-regimen-fold-covariance/primary/ey_regimen[learned regimen]]:coverage` | 0.9465 | primary coverage |
| `min_coverage_ci_lower` | 0.9322 | its exact 99% lower endpoint, against 0.90 |
| `performance[cleverly-learned-regimen-fold-covariance/primary/ey_regimen[learned regimen]]:se_ratio` | 1.0055 | primary SE ratio |
| `properties[calibration/P1]:coverage` | 0.9546 | P1, coverage of the shown intervals |
| `properties[calibration/P1]:se_ratio` | 1.0354 | P1, SE ratio |
| `properties[calibration/P2]:coverage` | 0.9593 | P2, coverage of the shown intervals |
| `properties[calibration/P2]:se_ratio` | 1.0380 | P2, SE ratio |
| `properties[coverage/U1]:coverage` | 0.9426 | U1, coverage of the shown intervals |
| `properties[coverage/U1]:se_ratio` | 1.0032 | U1, SE ratio |
| `properties[coverage/U2]:coverage` | 0.9504 | U2, coverage of the shown intervals |
| `properties[coverage/U2]:se_ratio` | 1.0252 | U2, SE ratio |
| `properties[coverage/U3]:coverage` | 0.9461 | U3, coverage of the shown intervals |
| `properties[coverage/U3]:se_ratio` | 1.0115 | U3, SE ratio |
| `properties[coverage/U4]:coverage` | 0.9513 | U4, coverage of the shown intervals |
| `properties[coverage/U4]:se_ratio` | 1.0174 | U4, SE ratio |
| `properties[coverage/U5]:coverage` | 0.9503 | U5, coverage of the shown intervals |
| `properties[coverage/U5]:se_ratio` | 1.0183 | U5, SE ratio |
| `properties[coverage/U6]:coverage` | 0.9500 | U6, coverage of the shown intervals |
| `properties[coverage/U6]:se_ratio` | 1.0200 | U6, SE ratio |
| `properties[coverage/U7]:coverage` | 0.9513 | U7, coverage of the shown intervals |
| `properties[coverage/U7]:se_ratio` | 1.0263 | U7, SE ratio |
| `properties[coverage/U8]:coverage` | 0.9656 | U8, coverage of the shown intervals |
| `properties[coverage/U8]:se_ratio` | 1.0975 | U8, SE ratio |
| `properties[coverage/U9]:coverage` | 0.9499 | U9, coverage of the shown intervals |
| `properties[coverage/U9]:se_ratio` | 1.0292 | U9, SE ratio |
| `properties[coverage/U10]:coverage` | 0.9580 | U10, coverage of the shown intervals |
| `properties[coverage/U10]:se_ratio` | 1.0471 | U10, SE ratio |
| `properties[coverage/R1]:coverage` | 0.9403 | R1, coverage of the shown intervals |
| `properties[coverage/R1]:se_ratio` | 0.9732 | R1, SE ratio |
| `properties[coverage/O1]:coverage` | 0.9464 | O1, coverage of the shown intervals |
| `properties[coverage/O1]:se_ratio` | 1.0086 | O1, SE ratio |
| `properties[coverage/O2]:coverage` | 0.9380 | O2, coverage of the shown intervals |
| `properties[coverage/O2]:se_ratio` | 0.9854 | O2, SE ratio |
| `properties[coverage/O3]:coverage` | 0.9428 | O3, coverage of the shown intervals |
| `properties[coverage/O3]:se_ratio` | 1.0080 | O3, SE ratio |
| `properties[coverage/R1]:coverage_ci_lower` | 0.9377 | R1, lower coverage endpoint, against 0.92 |
| `properties[coverage/U10]:se_ratio_ci_upper` | 1.0790 | U10, upper SE-ratio endpoint, which must lie at or below 1.07 |
| `properties[calibration/P2]:se_ratio_ci_upper` | 1.0486 | P2, upper SE-ratio endpoint, which must lie at or below 1.07 |
| `properties[controls/N1]:coverage` | 0.8732 | without the term, coverage |
| `properties[controls/N1]:coverage_ci_upper` | 0.8827 | without the term, upper coverage endpoint, which must lie below 0.92 |
| `properties[controls/N1]:se_ratio` | 0.7784 | without the term, SE ratio |
| `properties[controls/N2]:se_ratio_ci_lower` | 1.5424 | with squares in place of the products, lower SE-ratio endpoint, which must lie above 1.07 |
| `properties[limits/S1]:coverage` | 0.9243 | S1, coverage, reported |
| `properties[limits/S1]:se_ratio` | 1.0150 | S1, SE ratio, reported |
| `properties[limits/S2]:coverage` | 0.9323 | S2, coverage, reported |
| `properties[limits/S2]:se_ratio` | 1.0289 | S2, SE ratio, reported |
| `properties[limits/S3]:coverage` | 0.9260 | S3, coverage, reported |
| `properties[limits/S3]:se_ratio` | 0.9796 | S3, SE ratio, reported |
| `properties[limits/S4]:coverage` | 0.9477 | S4, coverage, reported |
| `properties[limits/S4]:se_ratio` | 1.0078 | S4, SE ratio, reported |
| `properties[limits/S5]:coverage` | 0.9520 | S5, coverage, reported |
| `properties[limits/S5]:se_ratio` | 1.0387 | S5, SE ratio, reported |
| `properties[limits/S6]:coverage` | 0.9590 | S6, coverage, reported |
| `properties[limits/S6]:se_ratio` | 1.1683 | S6, SE ratio, reported |
| `properties[limits/S7]:coverage` | 0.9325 | S7, coverage, reported |
| `properties[limits/S7]:se_ratio` | 0.9643 | S7, SE ratio, reported |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in error SDs |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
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

## Limitations

| limit | what it means for use |
| --- | --- |
| the label does not change | some learners still cover too little when effects are small, and no number of a fit shows whether that is so. Every learned regimen reads `experimental` |
| rare treatment | one fit in nine shows no interval at the rarity of R1 |
| adaptive learners | the interval of U10 is about 5% longer than it needs to be. One adaptive library on one law was measured |
| correct treatment and censoring models | every cell uses known probabilities or a model that holds the truth. A wrong model is not measured |
| two and three nodes | the [identity tests](https://github.com/esbraun/cleverly-tmle/blob/main/tests/unit/test_learned_regimen_fold_covariance.py) reach four nodes, but no coverage is measured there |
| rows are independent | clusters and observation weights are not measured |
| no comparator | the study rests on the truth of each draw and on the controls |

## Reproduction

`tests/canonical/learned_regimen_fold_covariance/regenerate.py` is the run, in eight shards that one command merges. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_regimen_fold_covariance/manifest.json) records the commit, the seeds and the artifact
hashes, and the [run log](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_regimen_fold_covariance/run.log) the environment. The
[property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_regimen_fold_covariance/properties.csv) hold every cell's row, with the coverage
over all fits, withheld intervals included, in `plugin_coverage`.

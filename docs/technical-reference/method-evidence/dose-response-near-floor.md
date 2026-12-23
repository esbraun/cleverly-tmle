# Dose-response pair interval near the support floor

This study checks the 95% interval that each pair of
{class}`~cleverly.estimators.DoseResponseTMLE` reports when the pair sits just above
[the support floor](../dose-response.md#support). A few rows carry such a pair, so its variance is
noisy and its curve is skewed. The interval is
[the skew-widened $t$](../dose-response.md#intervals-near-the-floor). It replaced the normal Wald
interval, which covers about 0.934 to 0.939 at the binary pairs of this study.

No canonical implementation is compared. No other package ships this interval for a smoothed
dose-response pair, and the zero-row equivalence artifact records the absence.

## What was tested

Each fit declares a grid of doses by bandwidths, and the study reads the pairs named below. The law is
that of the [dose-response study](dose-response.md#what-was-tested), on $D = [0, 5]$. The four pairs
$(h, a_0)$ are (1, 0.1), (1, 4.9), (0.5, 0.25) and (0.5, 4.75). Their expected Kish size is 73 to 74,
against the floor of 60.

| arm | fits | n | what it fits | gated |
| --- | --- | --- | --- | --- |
| `binary` | 32,000 | 2,000 | the four pairs on the binary outcome, with the true nuisances | yes |
| `gaussian` | 8,000 | 2,000 | the four pairs on the Gaussian outcome, linear fluctuation, `q_bounds=(-15, 15)`, with the true nuisances | yes |
| `sieve` | 4,000 | 2,000 | the first 4,000 samples of `binary` with the learners of the dose-response study | no |
| `strata` | 4,000 | 8,000 | the pair (1, 0.25) in $V = 1$, the pair of the dose-response study with the lowest coverage, with its learners | no |
| `heavy` | 8,000 | 2,000 | the pairs (0.8, 3.8) and (1.2, 3.8) of a second law on $D = [0.5, 4.5]$, whose $1/g_0$ has a heavy tail, with the true nuisances | no |

The true nuisances are the law's outcome regression and its bin probabilities on the fit's own bins. A
miss of a gated arm is therefore the interval's and not a learner's.

| gate | rule |
| --- | --- |
| coverage | at each of the eight gated pairs, the exact 99% interval of the coverage has its lower limit at or above 0.940 |
| Wald control | the normal Wald interval of the same fits, at the two binary pairs of bandwidth 1, has its upper limit below 0.945. If it does not, the arm cannot see the defect |
| quarter-width control | the shipped interval at a quarter of its width, at each gated pair, has its upper limit below 0.945 |
| lost fits | at most 1% of the fits of a cell, and each lost fit counts as a miss |

The study also reports whether a pair's upper limit lies below 0.948, the alarm of the audit that
found the defect. A pair that passes the gate with that alarm would read as improved and still below
nominal. The sizes come from an exploratory pilot: before the run, all gates and controls passed
together with probability 0.985.

## Accuracy against known truth

The primary scenario is 4,000 further fits of the `binary` arm, under the framework's default gates.

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a dose with a normal location model nonlinear in three normal covariates, and an outcome whose logit is nonlinear in the dose with a dose-varying covariate slope, binary outcome, four (bandwidth, dose) pairs whose expected Kish size is 73 to 74 against the floor of 60, true nuisances, n = 2,000 | `dose_response[h=0.5,a=0.25]` | the counterfactual outcome mean averaged over doses near 0.25 by the local-linear kernel weight of bandwidth 0.5 | `cleverly` DoseResponseTMLE, with the skew-widened t interval of each pair | -0.0033 to 0.0010 | 0.9487 | 0.9768 | pass |
| a dose with a normal location model nonlinear in three normal covariates, and an outcome whose logit is nonlinear in the dose with a dose-varying covariate slope, binary outcome, four (bandwidth, dose) pairs whose expected Kish size is 73 to 74 against the floor of 60, true nuisances, n = 2,000 | `dose_response[h=0.5,a=4.75]` | the counterfactual outcome mean averaged over doses near 4.75 by the local-linear kernel weight of bandwidth 0.5 | `cleverly` DoseResponseTMLE, with the skew-widened t interval of each pair | -0.0024 to 0.0015 | 0.9487 | 0.9819 | pass |
| a dose with a normal location model nonlinear in three normal covariates, and an outcome whose logit is nonlinear in the dose with a dose-varying covariate slope, binary outcome, four (bandwidth, dose) pairs whose expected Kish size is 73 to 74 against the floor of 60, true nuisances, n = 2,000 | `dose_response[h=1,a=0.1]` | the counterfactual outcome mean averaged over doses near 0.1 by the local-linear kernel weight of bandwidth 1 | `cleverly` DoseResponseTMLE, with the skew-widened t interval of each pair | -0.0047 to 0.000878 | 0.9483 | 0.9754 | pass |
| a dose with a normal location model nonlinear in three normal covariates, and an outcome whose logit is nonlinear in the dose with a dose-varying covariate slope, binary outcome, four (bandwidth, dose) pairs whose expected Kish size is 73 to 74 against the floor of 60, true nuisances, n = 2,000 | `dose_response[h=1,a=4.9]` | the counterfactual outcome mean averaged over doses near 4.9 by the local-linear kernel weight of bandwidth 1 | `cleverly` DoseResponseTMLE, with the skew-widened t interval of each pair | -0.0030 to 0.0019 | 0.9470 | 0.9789 | pass |
<!-- /generated -->

## Agreement with the canonical implementation

There is none. The study declares no comparator, so `equivalence.csv` has a header and no rows.

## Theory properties

A row of a reported arm states no verdict.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `near_floor_binary` | `binary__h0_5_a0_25` | positive | bandwidth 0.5, dose 0.25; binary outcome, true nuisances, n = 2,000: the shipped interval | coverage interval's lower limit at least 0.940 | coverage 0.9487 to 0.9549, SE ratio 0.9882 | pass |
| `near_floor_binary` | `binary__h0_5_a0_25__quarter_width_control` | control | bandwidth 0.5, dose 0.25; binary outcome, true nuisances, n = 2,000: the shipped interval at a quarter of its width | control: coverage interval's upper limit below 0.945 | coverage 0.3840 to 0.3981, SE ratio 0.9882 | pass |
| `near_floor_binary` | `binary__h0_5_a4_75` | positive | bandwidth 0.5, dose 4.75; binary outcome, true nuisances, n = 2,000: the shipped interval | coverage interval's lower limit at least 0.940 | coverage 0.9465 to 0.9528, SE ratio 0.9853 | pass |
| `near_floor_binary` | `binary__h0_5_a4_75__quarter_width_control` | control | bandwidth 0.5, dose 4.75; binary outcome, true nuisances, n = 2,000: the shipped interval at a quarter of its width | control: coverage interval's upper limit below 0.945 | coverage 0.3931 to 0.4072, SE ratio 0.9853 | pass |
| `near_floor_binary` | `binary__h1_a0_1` | positive | bandwidth 1, dose 0.1; binary outcome, true nuisances, n = 2,000: the shipped interval | coverage interval's lower limit at least 0.940 | coverage 0.9476 to 0.9538, SE ratio 0.9854 | pass |
| `near_floor_binary` | `binary__h1_a0_1__quarter_width_control` | control | bandwidth 1, dose 0.1; binary outcome, true nuisances, n = 2,000: the shipped interval at a quarter of its width | control: coverage interval's upper limit below 0.945 | coverage 0.3898 to 0.4039, SE ratio 0.9854 | pass |
| `near_floor_binary` | `binary__h1_a0_1__wald_control` | control | bandwidth 1, dose 0.1; binary outcome, true nuisances, n = 2,000: the normal Wald interval of the same fits | control: coverage interval's upper limit below 0.945 | coverage 0.9308 to 0.9379, SE ratio 0.9854 | pass |
| `near_floor_binary` | `binary__h1_a4_9` | positive | bandwidth 1, dose 4.9; binary outcome, true nuisances, n = 2,000: the shipped interval | coverage interval's lower limit at least 0.940 | coverage 0.9427 to 0.9492, SE ratio 0.9790 | pass |
| `near_floor_binary` | `binary__h1_a4_9__quarter_width_control` | control | bandwidth 1, dose 4.9; binary outcome, true nuisances, n = 2,000: the shipped interval at a quarter of its width | control: coverage interval's upper limit below 0.945 | coverage 0.3924 to 0.4065, SE ratio 0.9790 | pass |
| `near_floor_binary` | `binary__h1_a4_9__wald_control` | control | bandwidth 1, dose 4.9; binary outcome, true nuisances, n = 2,000: the normal Wald interval of the same fits | control: coverage interval's upper limit below 0.945 | coverage 0.9306 to 0.9378, SE ratio 0.9790 | pass |
| `near_floor_gaussian` | `gaussian__h0_5_a0_25` | positive | bandwidth 0.5, dose 0.25; Gaussian outcome, true nuisances, n = 2,000: the shipped interval | coverage interval's lower limit at least 0.940 | coverage 0.9504 to 0.9623, SE ratio 0.9822 | pass |
| `near_floor_gaussian` | `gaussian__h0_5_a0_25__quarter_width_control` | control | bandwidth 0.5, dose 0.25; Gaussian outcome, true nuisances, n = 2,000: the shipped interval at a quarter of its width | control: coverage interval's upper limit below 0.945 | coverage 0.3806 to 0.4088, SE ratio 0.9822 | pass |
| `near_floor_gaussian` | `gaussian__h0_5_a4_75` | positive | bandwidth 0.5, dose 4.75; Gaussian outcome, true nuisances, n = 2,000: the shipped interval | coverage interval's lower limit at least 0.940 | coverage 0.9556 to 0.9668, SE ratio 0.9896 | pass |
| `near_floor_gaussian` | `gaussian__h0_5_a4_75__quarter_width_control` | control | bandwidth 0.5, dose 4.75; Gaussian outcome, true nuisances, n = 2,000: the shipped interval at a quarter of its width | control: coverage interval's upper limit below 0.945 | coverage 0.3689 to 0.3970, SE ratio 0.9896 | pass |
| `near_floor_gaussian` | `gaussian__h1_a0_1` | positive | bandwidth 1, dose 0.1; Gaussian outcome, true nuisances, n = 2,000: the shipped interval | coverage interval's lower limit at least 0.940 | coverage 0.9533 to 0.9648, SE ratio 0.9777 | pass |
| `near_floor_gaussian` | `gaussian__h1_a0_1__quarter_width_control` | control | bandwidth 1, dose 0.1; Gaussian outcome, true nuisances, n = 2,000: the shipped interval at a quarter of its width | control: coverage interval's upper limit below 0.945 | coverage 0.3801 to 0.4083, SE ratio 0.9777 | pass |
| `near_floor_gaussian` | `gaussian__h1_a4_9` | positive | bandwidth 1, dose 4.9; Gaussian outcome, true nuisances, n = 2,000: the shipped interval | coverage interval's lower limit at least 0.940 | coverage 0.9541 to 0.9655, SE ratio 0.9795 | pass |
| `near_floor_gaussian` | `gaussian__h1_a4_9__quarter_width_control` | control | bandwidth 1, dose 4.9; Gaussian outcome, true nuisances, n = 2,000: the shipped interval at a quarter of its width | control: coverage interval's upper limit below 0.945 | coverage 0.3731 to 0.4013, SE ratio 0.9795 | pass |
| `near_floor_reported` | `heavy__h0_8_a3_8` | diagnostic | bandwidth 0.8, dose 3.8; a law with a heavy-tailed inverse dose density, true nuisances, n = 2,000: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9381 to 0.9514, SE ratio 0.9536 | reported |
| `near_floor_reported` | `heavy__h1_2_a3_8` | diagnostic | bandwidth 1.2, dose 3.8; a law with a heavy-tailed inverse dose density, true nuisances, n = 2,000: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9344 to 0.9481, SE ratio 0.9503 | reported |
| `near_floor_reported` | `sieve__h0_5_a0_25` | diagnostic | bandwidth 0.5, dose 0.25; binary outcome, learned nuisances, n = 2,000: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9434 to 0.9610, SE ratio 1.0032 | reported |
| `near_floor_reported` | `sieve__h0_5_a4_75` | diagnostic | bandwidth 0.5, dose 4.75; binary outcome, learned nuisances, n = 2,000: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9574 to 0.9725, SE ratio 1.0355 | reported |
| `near_floor_reported` | `sieve__h1_a0_1` | diagnostic | bandwidth 1, dose 0.1; binary outcome, learned nuisances, n = 2,000: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9423 to 0.9601, SE ratio 0.9980 | reported |
| `near_floor_reported` | `sieve__h1_a4_9` | diagnostic | bandwidth 1, dose 4.9; binary outcome, learned nuisances, n = 2,000: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9516 to 0.9678, SE ratio 1.0341 | reported |
| `near_floor_reported` | `strata__h1_a0_25` | diagnostic | bandwidth 1, dose 0.25; binary outcome, stratum V = 1, learned nuisances, n = 8,000: the shipped interval | none. The row is a diagnostic and states no verdict | coverage 0.9299 to 0.9495, SE ratio 0.9553 | reported |
<!-- /generated -->

## Result

Every gate and control passes, no gated pair raises the alarm, and no fit was lost. The Wald column reads
the same fits as the shipped one. The two miss columns split the shipped interval's misses by side: the truth
above the interval, and the truth below it.

| arm | $(h, a_0)$ | coverage (99% interval) | Wald coverage | truth above | truth below | reading |
| --- | --- | --- | --- | --- | --- | --- |
| `binary` | (1, 0.1) | 0.951 (0.948 to 0.954) | 0.934 | 0.034 | 0.015 | repaired |
| `binary` | (1, 4.9) | 0.946 (0.943 to 0.949) | 0.934 | 0.043 | 0.011 | repaired |
| `binary` | (0.5, 0.25) | 0.952 (0.949 to 0.955) | 0.939 | 0.032 | 0.016 | repaired |
| `binary` | (0.5, 4.75) | 0.950 (0.947 to 0.953) | 0.939 | 0.039 | 0.011 | repaired |
| `gaussian` | (1, 0.1) | 0.959 (0.953 to 0.965) | 0.944 | 0.021 | 0.020 | above the floor |
| `gaussian` | (1, 4.9) | 0.960 (0.954 to 0.966) | 0.948 | 0.021 | 0.019 | above the floor |
| `gaussian` | (0.5, 0.25) | 0.957 (0.950 to 0.962) | 0.944 | 0.022 | 0.021 | above the floor |
| `gaussian` | (0.5, 4.75) | 0.962 (0.956 to 0.967) | 0.950 | 0.018 | 0.020 | above the floor |
| `sieve` | (1, 0.1) | 0.952 (0.942 to 0.960) | 0.935 | 0.029 | 0.019 | reported |
| `sieve` | (1, 4.9) | 0.960 (0.952 to 0.968) | 0.947 | 0.033 | 0.007 | reported |
| `sieve` | (0.5, 0.25) | 0.953 (0.943 to 0.961) | 0.938 | 0.026 | 0.021 | reported |
| `sieve` | (0.5, 4.75) | 0.966 (0.957 to 0.973) | 0.952 | 0.028 | 0.007 | reported |
| `strata` | (1, 0.25) | 0.940 (0.930 to 0.949) | 0.930 | 0.033 | 0.027 | reported |
| `heavy` | (0.8, 3.8) | 0.945 (0.938 to 0.951) | 0.930 | 0.048 | 0.007 | reported |
| `heavy` | (1.2, 3.8) | 0.942 (0.934 to 0.948) | 0.925 | 0.053 | 0.006 | reported |

- **Binary pairs.** The shipped interval covers 0.946 to 0.952, where the Wald interval covers 0.934 to
  0.939. Without the skew part, the same $t$ would cover 0.943 to 0.950. The misses stay lopsided: at
  every pair the truth lies above the interval more often than below it.
- **Gaussian pairs.** The shipped interval covers 0.957 to 0.962, and the Wald interval 0.944 to 0.950.
  The interval is a little wide here. The $t$ gives nearly all of the extra coverage. The skew part
  still widens one side of each interval, by the sampling noise of the acceleration, and accounts for
  about 40% of the extra width.
- **Learned nuisances.** On the same samples, the learned fits cover about 0.015 more than the
  true-nuisance fits at the two upper doses. At the two lower doses the difference is within its Monte
  Carlo error.
- **A stratum.** The pair (1, 0.25) in $V = 1$ covers 0.940 at n = 8,000. Its reported standard error is
  about 4% too small, which the interval does not repair.
- **A heavy tail.** The two pairs cover 0.945 and 0.942 over all fits. About nine in ten misses have the
  truth above the interval, which is consistent with samples that lack the rows that would show the skew.

Every gated fit and every stratified fit is above the support floor. Some `sieve` and `heavy` fits are
below it. The library labels those `experimental`, and the table above counts them. Among the fits
above the floor, which a user would see as `supported`:

| arm | $(h, a_0)$ | fits below the floor | coverage above the floor (99% interval) |
| --- | --- | --- | --- |
| `sieve` | (1, 0.1) | 3.9% | 0.951 (0.942 to 0.960) |
| `sieve` | (1, 4.9) | 32.9% | 0.963 (0.953 to 0.972) |
| `sieve` | (0.5, 0.25) | 5.1% | 0.953 (0.943 to 0.961) |
| `sieve` | (0.5, 4.75) | 35.6% | 0.966 (0.956 to 0.975) |
| `heavy` | (0.8, 3.8) | 7.8% | 0.944 (0.937 to 0.951) |
| `heavy` | (1.2, 3.8) | 34.1% | 0.939 (0.930 to 0.947) |

At the last pair the whole interval lies below 0.948, the study's alarm line, so the interval
under-covers there even in fits that read `supported`.

A pair's own interval reaches past the fit's simultaneous band on at least one side in 10% to 25% of the
gated fits, and in more than 90% of the fits of the heavy law.
[Intervals near the floor](../dose-response.md#intervals-near-the-floor) says how to read the two
together.

## Claim boundary

The gate shows that the shipped interval covers at these pairs, not why. In exploratory draws an
interval that widens the wrong side would also pass it. `tests/unit/test_skew_interval.py` holds the
direction of the correction against its formula.

## Measured values and declared margins

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from the
committed results. The table under [Result](#result) reads
[`near-floor-intervals.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/dose_response_near_floor/near-floor-intervals.csv).

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 4000 | primary replications |
| `n` | 2000 | observations per primary replication |
| `independent_tests_passed` | 4 | truth tests passing |
| `independent_tests_total` | 4 | truth tests reported |
| `property_cells_passed` | 18 | property cells passing |
| `property_cells_total` | 18 | property cells reported |
| `max_standardized_bias` | 0.0280 | largest primary standardized bias |
| `min_coverage` | 0.9470 | lowest primary coverage |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | test size |
| `margin:standardized_bias` | 0.2500 | standardized-bias margin |
| `margin:coverage_floor` | 0.9000 | primary coverage floor |
| `margin:se_ratio_sanity_lower` | 0.8000 | primary SE-ratio lower screen |
| `margin:se_ratio_sanity_upper` | 1.2000 | primary SE-ratio upper screen |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration SE-ratio lower bound. No cell of this study reads it |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration SE-ratio upper bound. No cell of this study reads it |
| `margin:calibration_coverage_lower` | 0.9200 | calibration coverage lower bound. No cell of this study reads it |
| `margin:calibration_coverage_upper` | 0.9800 | calibration coverage upper bound. No cell of this study reads it |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 40 | the same bound, in primary replications |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:bootstrap_replicates` | 10000 | bootstrap replications |
| `margin:over_coverage_ceiling` | 0.9900 | descriptive overcoverage threshold |
| `margin:type_i_ceiling` | 0.1000 | type-I upper bound. No cell of this study reads it |
| `margin:minimum_power` | 0.8000 | minimum power lower bound. No cell of this study reads it |
| `margin:root_n_slope` | -0.5000 | expected root-n slope. No cell of this study reads it |
| `margin:root_n_slope_lower` | -0.6250 | root-n slope lower bound. No cell of this study reads it |
| `margin:root_n_slope_upper` | -0.3750 | root-n slope upper bound. No cell of this study reads it |
| `margin:excluded_slope` | -0.2500 | slower rate the interval must exclude. No cell of this study reads it |
| `margin:paired_difference` | 0.1500 | paired similarity margin in pooled SDs. No cell of this study reads it, because it has no comparator |
| `margin:rmse_noninferiority` | 1.1000 | RMSE-ratio noninferiority bound. No cell of this study reads it, because it has no comparator |
| `margin:coverage_noninferiority` | -0.0250 | coverage-difference noninferiority bound. No cell of this study reads it, because it has no comparator |
| `margin:calibration_noninferiority` | 0.0500 | calibration-excess noninferiority bound. No cell of this study reads it, because it has no comparator |
| `properties[near_floor_binary/binary__h1_a0_1]:coverage` | 0.9508 | `binary` pair (1, 0.1), shipped interval |
| `properties[near_floor_binary/binary__h1_a4_9]:coverage` | 0.9460 | `binary` pair (1, 4.9), shipped interval |
| `properties[near_floor_binary/binary__h0_5_a0_25]:coverage` | 0.9519 | `binary` pair (0.5, 0.25), shipped interval |
| `properties[near_floor_binary/binary__h0_5_a4_75]:coverage` | 0.9497 | `binary` pair (0.5, 4.75), shipped interval |
| `properties[near_floor_gaussian/gaussian__h1_a0_1]:coverage` | 0.9594 | `gaussian` pair (1, 0.1), shipped interval |
| `properties[near_floor_gaussian/gaussian__h1_a4_9]:coverage` | 0.9601 | `gaussian` pair (1, 4.9), shipped interval |
| `properties[near_floor_gaussian/gaussian__h0_5_a0_25]:coverage` | 0.9566 | `gaussian` pair (0.5, 0.25), shipped interval |
| `properties[near_floor_gaussian/gaussian__h0_5_a4_75]:coverage` | 0.9615 | `gaussian` pair (0.5, 4.75), shipped interval |
| `properties[near_floor_binary/binary__h1_a0_1__wald_control]:coverage` | 0.9344 | `binary` pair (1, 0.1), normal Wald interval of the same fits |
| `properties[near_floor_binary/binary__h1_a4_9__wald_control]:coverage` | 0.9343 | `binary` pair (1, 4.9), normal Wald interval of the same fits |

## Limitations

| limit | what it means for use |
| --- | --- |
| true nuisances under the gate | the gates license nothing about learned nuisances. The `sieve` arm is reported without a verdict |
| four pairs of one law | another dose, bandwidth or law extrapolates. On the heavy-tailed law the interval covers 0.942 to 0.945, and 0.939 to 0.944 among fits above the floor |
| n = 2,000 | other sizes near the floor are not measured under a gate |
| strata | one stratified pair is reported and none is gated. It covers 0.940 |
| the band | its joint coverage is not measured here, and it has no small-sample correction ([X95](../../roadmap.md#x95-dose-response-intervals-below-the-support-floor) part (f)) |
| no comparator, weights or clusters | the study measures none of them |
| the Epanechnikov kernel only | other kernels read `experimental` |

## Reproduction

The declared run is `python tests/canonical/dose_response_near_floor/regenerate.py --output <empty
directory> --jobs <workers>`, about 50 core-hours. Its docstring gives the readings and the red-cell
routes, which were fixed before the run. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/dose_response_near_floor/manifest.json)
records the commit, the seeds and the artifact hashes. `python -m
tests.canonical.dose_response_near_floor.smoke --output <scratch>` smokes the property phase.

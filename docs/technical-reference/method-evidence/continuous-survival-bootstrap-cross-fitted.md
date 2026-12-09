# Continuous-time survival full-refit bootstrap, cross-fitted

**Rerun pending.** The committed run predates the change that fits the continuous-time hazards only
up to the last target time. Before it, every hazard was fitted on all follow-up, so the tables and
verdicts below describe that earlier fit.
[`reruns-pending.md`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/reruns-pending.md)
names the results that move and the fix that owns the regeneration.

This study reports the full-refit bootstrap of the default, cross-fitted `ContinuousSurvivalTMLE`
fit (`n_bootstrap=500`, ten outer folds) with no verdict. It is the companion of the gated
[in-sample study](continuous-survival-bootstrap.md), built from the same law, engine, draws and
readings. [The full-refit bootstrap](../continuous-time-survival.md#the-full-refit-bootstrap)
states the construction, its failure rule and its support labels. No external implementation
bootstraps this estimator, so no canonical implementation is compared.

The declared run at commit 9a480a64 kept 998 of 1,000 fits, and a targeted rerun added one more and
refitted 18 it had kept ([Failed fits](#failed-fits)). On every one of the 18 rows the percentile
interval covers 0.927 to 0.960 of the time, with an SE ratio of 0.965 to 1.044, and every row meets
the in-sample study's primary rule as a reading. Nothing here is gated, and the interval still
reads `experimental`: no theorem covers a bootstrap of a cross-fitted fit with a selected library,
so no study can set its label ([labels](#what-the-result-does-not-set)).

## The estimand and the laws

The targets are each arm's risk of each cause, $F_j(t \mid a) = E\,F_j(t \mid a, X)$, and each
risk difference, at the first quartile, median and upper quartile of the observed event times,
$t = 0.46$, $1.12$ and $2.32$: 18 rows. Identification needs no unmeasured confounding of the
treatment given $X$, censoring independent of the event times given $(A, X)$, and positivity of
the treatment and of remaining uncensored through the last time.

The law is the base law of the [continuous-time survival study](continuous-time-survival.md) at
n = 1,000, with two causes and a binary treatment (`tests/studies/continuous_survival_law.py`).
Its truths are quadratures, so every row reads an exact target.

## The fit

Each replicate is one bootstrap fit of a fresh draw: the default cross-fitted fit with the default
libraries, then 500 refits on resamples of its units. Every fold of a refit, the outer
cross-fitting folds and the learner-selection folds alike, is drawn on its resample's distinct
units, so the copies of a unit share their folds. A row's interval is the percentile interval of
its 500 refits, and its standard error is their SD. Each fit also records the BCa interval on the
same refits and the shipped Wald interval of the same fit.

Every reading is reported. The primary rule of the in-sample study is read on each row: the lower
99% limit of its coverage at least 0.90, the 99% interval of its SE ratio inside (0.80, 1.20), and
its bias within 0.2 empirical SDs. So is the calibration rule, the SE-ratio interval inside
(0.93, 1.07) and the coverage interval inside (0.92, 0.98), with its control that multiplies each
bootstrap SE by 0.85.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `ate_regimen[treated vs control, cause1 @ t=0.46]` | difference in the risk of cause 1 by t = 0.46 between treatment and no treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.000229 to 0.0041 | 0.9600 | 1.0400 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `ate_regimen[treated vs control, cause1 @ t=1.12]` | difference in the risk of cause 1 by t = 1.12 between treatment and no treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.0026 to 0.0028 | 0.9459 | 1.0013 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `ate_regimen[treated vs control, cause1 @ t=2.32]` | difference in the risk of cause 1 by t = 2.32 between treatment and no treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.0032 to 0.0022 | 0.9499 | 1.0325 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `ate_regimen[treated vs control, cause2 @ t=0.46]` | difference in the risk of cause 2 by t = 0.46 between treatment and no treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.000781 to 0.0027 | 0.9510 | 0.9836 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `ate_regimen[treated vs control, cause2 @ t=1.12]` | difference in the risk of cause 2 by t = 1.12 between treatment and no treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.0023 to 0.0024 | 0.9399 | 0.9706 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `ate_regimen[treated vs control, cause2 @ t=2.32]` | difference in the risk of cause 2 by t = 2.32 between treatment and no treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.0024 to 0.0030 | 0.9550 | 0.9999 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[control, cause1 @ t=0.46]` | risk of cause 1 by t = 0.46 under no treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.0036 to 0.000172 | 0.9530 | 1.0439 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[control, cause1 @ t=1.12]` | risk of cause 1 by t = 1.12 under no treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.0023 to 0.0021 | 0.9510 | 1.0161 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[control, cause1 @ t=2.32]` | risk of cause 1 by t = 2.32 under no treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.0013 to 0.0030 | 0.9479 | 1.0258 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[control, cause2 @ t=0.46]` | risk of cause 2 by t = 0.46 under no treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.0014 to 0.000601 | 0.9269 | 0.9650 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[control, cause2 @ t=1.12]` | risk of cause 2 by t = 1.12 under no treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.0019 to 0.000840 | 0.9409 | 0.9812 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[control, cause2 @ t=2.32]` | risk of cause 2 by t = 2.32 under no treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.0018 to 0.0015 | 0.9359 | 1.0125 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[treated, cause1 @ t=0.46]` | risk of cause 1 by t = 0.46 under treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.000925 to 0.0014 | 0.9429 | 0.9936 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[treated, cause1 @ t=1.12]` | risk of cause 1 by t = 1.12 under treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.0016 to 0.0016 | 0.9479 | 1.0144 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[treated, cause1 @ t=2.32]` | risk of cause 1 by t = 2.32 under treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.0016 to 0.0023 | 0.9469 | 1.0042 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[treated, cause2 @ t=0.46]` | risk of cause 2 by t = 0.46 under treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.000862 to 0.0019 | 0.9319 | 0.9871 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[treated, cause2 @ t=1.12]` | risk of cause 2 by t = 1.12 under treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.0024 to 0.0014 | 0.9439 | 0.9875 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[treated, cause2 @ t=2.32]` | risk of cause 2 by t = 2.32 under treatment | `cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.0020 to 0.0023 | 0.9530 | 1.0119 | pass |
<!-- /generated -->

All 18 rows meet the primary rule on 999 fits. Coverage runs from 0.927 to 0.960, the SE ratio
from 0.965 to 1.044, and the largest standardized bias is 0.074 SD, at the control arm's risk of
cause 1 at $t = 0.46$. Each interval below is a 99% interval, read from the per-fit intervals of
the declared run's 998 fits (`calibration.csv`); the added fit is not in them, and the 18 kept
fits the rerun refitted keep the declared run's readings there.

| reading | result |
| --- | --- |
| calibration rule, percentile | 5 of 18 rows meet it; 13 have an SE-ratio interval that reaches outside the band, and 5 a coverage interval that reaches below 0.92 |
| calibration rule, BCa | 5 of 18 rows meet it; coverage 0.927 to 0.953, on the same SE |
| calibration rule, Wald | 5 of 18 rows meet it; coverage 0.923 to 0.956, SE ratio 0.971 to 1.035 |
| shrunk-SE control | below the band on 15 of 18 rows: SE ratios 0.820 to 0.889, upper ends 0.875 to 0.944 |

At 1,000 fits the 99% interval of an SE ratio is about 0.12 wide, against a band 0.14 wide, so a
row meets the SE half of the calibration rule only when its SE ratio lies within about 0.01 of 1.
An exactly calibrated interval would meet the whole rule on about 6 of 18 rows at this size, so
the 13 SE-ratio misses measure the record's size; the in-sample study sized the rule at 3,200
fits. The coverage half is a reading: an exactly calibrated interval would put about 2 rows' lower
limits below 0.92, and 5 fall there. All five are risks of cause 2, the rarer cause, whose mean
coverage is 0.942 against 0.949 for cause 1, and the Wald interval of the same fits misses the
coverage band on 7 rows, three of them among these five. So cause 2 is mildly undercovered by
both intervals. The point readings show no systematic narrowing of the kind Cai and van der Laan
(2020) warn of on this law: the SE ratio straddles 1, and on every row the percentile interval's
coverage is within 0.02 of the Wald interval's on the same fits (a mean of 0.946 against 0.943).

### The jump bound in the refits

The [jump bound](../continuous-time-survival.md#the-jump-bound) acted in at least one refit of 339
of the 999 fits, a mean of 1.68 refits per fit of 500, and in no original fit
(`targeting-readings.csv`).

## Failed fits

The declared run lost two fits of 1,000, both to the failure rule: replicate 171 had 6 of its 500
refits fail and replicate 543 had 7, above the 1% at which the fit withholds every bootstrap
interval. The study records a withheld bootstrap as a lost fit (`failures.csv`). Replicate 543's
seven refits refused on survival underflow; under the narrowed refusal ([Survivals that
underflow](../continuous-time-survival.md#survivals-that-underflow)) it loses no refit of 500, and
a targeted rerun put its rows in the record (`tests/studies/continuous_survival_underflow_rerun.py`,
`manifest.json`). One fit is lost now, inside the declared bound of 1%, 10 fits
(`failure-accounting.csv`). The bound is published and gates nothing.

A fit the record kept could also have lost up to 5 of its 500 refits to the same refusal. The
screen of every bootstrap fit (`tests/studies/continuous_survival_bootstrap_screen.py`) found 18
such fits, each with 1 to 5 such refits, and the rerun refits them with every refit and replaces
their rows, so the record's accounting covers every fit the change moved. None of the 19 refitted
fits lost a refit, and no verdict moved.

`calibration.csv` reads per-fit intervals that the committed rows do not hold, so for those 18 fits
it keeps the declared run's readings, and the added fit is not in it; it carries no verdict.

In `targeting-readings.csv` a kept fit keeps its run time. Its jump-bound counts are corrected by
the bounded refits among those it had lost (the rerun record's `bootstrap_readings` mode is
`corrected`). The correction assumes that the fit's other refits are unchanged, which nothing
committed can show; the rerun checked only that no corrected count fell below zero and that
replicate 543 here and replicate 2,894 of the in-sample study count as many bounded refits as the
earlier rerun did.

Records fit before the held-pair retry fix (#996) may contain rare stalled bootstrap refits. Slice
checks found none in about 2,500 refits per bootstrap study, and the inherited fits are not claimed
to match the current code exactly.

## What the result does not set

No bootstrap interval of `ContinuousSurvivalTMLE` reads `supported`
([labels](../continuous-time-survival.md#the-full-refit-bootstrap)). No theorem covers a bootstrap
of a cross-fitted fit with a selected library, and Cai and van der Laan (2020) warn that a
cross-validation selector rerun on each resample makes the nonparametric bootstrap generally
inconsistent. This record measures the interval on one law at one size, and no reading of it can
move that label. The nuisance learners are the user's choice; the record reads the default
libraries and sets no condition on them.

## Red-cell route

The record is `reporting`, so it publishes no red cell. Its one scenario, `b2_cross_fitted`, is
reported, and `calibration()` in `tests/studies/continuous_survival_bootstrap_cross_fitted.py`
gives none of its rows a verdict.

## Sizing

The count, 1,000, is the plan's for a reported record: enough to read coverage to about
$\pm 0.018$ at the 99% level and the failure rate against its 1% bound. It is too few for the
calibration rule, which the in-sample study sized at 3,200. The pilot of 50 cross-fitted fits
(`tests/studies/continuous_survival_bootstrap_pilot.py`) read the failures and timed the run.

## Measured values and declared margins

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | primary replications |
| `n` | 1000 | observations per replication of the record's reference size |
| `independent_tests_passed` | 18 | truth tests passing |
| `independent_tests_total` | 18 | truth tests reported |
| `property_cells_total` | 0 | repeated-sampling property cells, none declared |
| `property_cells_passed` | 0 | of those, passing |
| `subject_failures` | 1 | primary fits lost to a recordable data failure |
| `max_standardized_bias` | 0.0741 | largest primary standardized bias |
| `min_coverage` | 0.9269 | lowest primary coverage |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | test size |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:bootstrap_replicates` | 10000 | bootstrap replications |
| `margin:standardized_bias` | 0.2000 | standardized-bias margin |
| `margin:coverage_floor` | 0.9000 | primary coverage floor |
| `margin:over_coverage_ceiling` | 0.9900 | descriptive overcoverage threshold |
| `margin:se_ratio_sanity_lower` | 0.8000 | primary SE-ratio lower screen |
| `margin:se_ratio_sanity_upper` | 1.2000 | primary SE-ratio upper screen |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration SE-ratio lower bound, read with no verdict |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration SE-ratio upper bound, read with no verdict |
| `margin:calibration_coverage_lower` | 0.9200 | calibration coverage lower bound, read with no verdict |
| `margin:calibration_coverage_upper` | 0.9800 | calibration coverage upper bound, read with no verdict |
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
| `margin:subject_failures_allowed` | 10 | the same bound, in primary replications |

## Limitations

| limit | what it means for use |
| --- | --- |
| one law | the base law at n = 1,000, two causes and a binary treatment |
| reported only | no reading gates anything, and the SE half of the calibration rule is not powered at 1,000 fits |
| 500 refits per fit | fewer refits add Monte Carlo noise to each interval's limits |
| the label stays experimental | no theorem covers a bootstrap of a cross-fitted fit with a selected library |
| the studentized band | no study measures it |
| no comparator | no external implementation bootstraps this estimator |

## Reproduction

Run
`python -m tests.canonical.continuous_survival_bootstrap_cross_fitted.regenerate --output DIR --jobs N`
with an empty scratch directory outside the repository. The declared run took 219,237 s on 16
cores, a mean of 3,471 s per fit. The run can also split by replicate into eight shards, each
about 16 hours on 4 cores at the pilot's mean seconds per fit. Run `--shard i/8 --output Di` for
each `i` from 1 to 8, then `--merge D1 ... D8 --output DIR` at the same commit. A replicate's seed
is a function of its key, so the merged record equals an unsplit run's.

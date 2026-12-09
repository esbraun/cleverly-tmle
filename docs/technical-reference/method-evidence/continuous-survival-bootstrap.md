# Continuous-time survival full-refit bootstrap

**Rerun pending.** The committed run predates the change that fits the continuous-time hazards only
up to the last target time. Before it, every hazard was fitted on all follow-up, so the tables and
verdicts below describe that earlier fit.
[`reruns-pending.md`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/reruns-pending.md)
names the results that move and the fix that owns the regeneration.

This study validates the percentile interval of the full-refit bootstrap of an in-sample
`ContinuousSurvivalTMLE` fit (`n_bootstrap=500`, `cross_fit=False`).
[The full-refit bootstrap](../continuous-time-survival.md#the-full-refit-bootstrap) states the
construction, its failure rule and its support labels. No external implementation bootstraps
this estimator, so no canonical implementation is compared. The study rests on exact truths and on
repeated sampling.

The declared run at commit f43bf6af passes all 12 gated rows at 3,200 fits. Every percentile row
also meets the stricter calibration rule, which is reported, and the shrunk-SE control falls
below that rule's band on every row. The interval still reads `experimental`: its label waits on a
first-hand reading of the bootstrap delta method's conditions, which no study can replace
([labels](#what-the-result-does-not-set)).

## The estimand and the laws

The targets are each arm's risk of each cause, $F_j(t \mid a) = E\,F_j(t \mid a, X)$, and each
risk difference, at the median and upper quartile of the observed event times, $t = 1.12$ and
$t = 2.32$: 12 rows. Identification needs no unmeasured confounding of the treatment given $X$,
censoring independent of the event times given $(A, X)$, and positivity of the treatment and of
remaining uncensored through the last time.

The law is the base law of the [continuous-time survival study](continuous-time-survival.md) at
n = 1,000, with two causes and a binary treatment (`tests/studies/continuous_survival_law.py`).
Its truths are quadratures, so every row reads an exact target.

## The fit

Each replicate is one bootstrap fit of a fresh draw: the in-sample fit with the default libraries,
then 500 refits on resamples of its units. Every fold of a refit is drawn on its resample's
distinct units, so the copies of a unit share their folds. A row's gated interval is the
percentile interval of its 500 refits, and its standard error is their SD. Each fit also records
the BCa interval on the same refits and the shipped Wald interval of the same fit, so the three
intervals are read on the same fits.

The primary rule gates each row: the lower 99% limit of its coverage at least 0.90, the 99%
interval of its SE ratio inside (0.80, 1.20), and its bias within 0.2 empirical SDs. The
calibration rule is reported with no verdict: the SE-ratio interval inside (0.93, 1.07) and the
coverage interval inside (0.92, 0.98). Its control multiplies each bootstrap SE by 0.85, and with
it each percentile limit's distance from the estimate, and should fall below the band.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, fitted in sample, n = 1,000, 500 bootstrap refits per fit | `ate_regimen[treated vs control, cause1 @ t=1.12]` | difference in the risk of cause 1 by t = 1.12 between treatment and no treatment | `cleverly` ContinuousSurvivalTMLE fitted in sample with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.0018 to 0.0011 | 0.9475 | 1.0061 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, fitted in sample, n = 1,000, 500 bootstrap refits per fit | `ate_regimen[treated vs control, cause1 @ t=2.32]` | difference in the risk of cause 1 by t = 2.32 between treatment and no treatment | `cleverly` ContinuousSurvivalTMLE fitted in sample with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.0019 to 0.0012 | 0.9475 | 1.0010 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, fitted in sample, n = 1,000, 500 bootstrap refits per fit | `ate_regimen[treated vs control, cause2 @ t=1.12]` | difference in the risk of cause 2 by t = 1.12 between treatment and no treatment | `cleverly` ContinuousSurvivalTMLE fitted in sample with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.000851 to 0.0017 | 0.9456 | 1.0021 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, fitted in sample, n = 1,000, 500 bootstrap refits per fit | `ate_regimen[treated vs control, cause2 @ t=2.32]` | difference in the risk of cause 2 by t = 2.32 between treatment and no treatment | `cleverly` ContinuousSurvivalTMLE fitted in sample with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.0015 to 0.0014 | 0.9522 | 1.0012 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, fitted in sample, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[control, cause1 @ t=1.12]` | risk of cause 1 by t = 1.12 under no treatment | `cleverly` ContinuousSurvivalTMLE fitted in sample with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.000668 to 0.0018 | 0.9484 | 0.9899 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, fitted in sample, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[control, cause1 @ t=2.32]` | risk of cause 1 by t = 2.32 under no treatment | `cleverly` ContinuousSurvivalTMLE fitted in sample with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.000473 to 0.0020 | 0.9422 | 0.9750 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, fitted in sample, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[control, cause2 @ t=1.12]` | risk of cause 2 by t = 1.12 under no treatment | `cleverly` ContinuousSurvivalTMLE fitted in sample with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.000593 to 0.000917 | 0.9500 | 0.9958 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, fitted in sample, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[control, cause2 @ t=2.32]` | risk of cause 2 by t = 2.32 under no treatment | `cleverly` ContinuousSurvivalTMLE fitted in sample with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.000657 to 0.0012 | 0.9459 | 0.9937 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, fitted in sample, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[treated, cause1 @ t=1.12]` | risk of cause 1 by t = 1.12 under treatment | `cleverly` ContinuousSurvivalTMLE fitted in sample with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.000674 to 0.0011 | 0.9456 | 0.9816 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, fitted in sample, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[treated, cause1 @ t=2.32]` | risk of cause 1 by t = 2.32 under treatment | `cleverly` ContinuousSurvivalTMLE fitted in sample with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.000712 to 0.0015 | 0.9415 | 0.9960 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, fitted in sample, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[treated, cause2 @ t=1.12]` | risk of cause 2 by t = 1.12 under treatment | `cleverly` ContinuousSurvivalTMLE fitted in sample with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.000481 to 0.0016 | 0.9469 | 0.9792 | pass |
| the base continuous-time competing-risks law; the default Cox libraries and treatment learner, fitted in sample, n = 1,000, 500 bootstrap refits per fit | `cif_regimen[treated, cause2 @ t=2.32]` | risk of cause 2 by t = 2.32 under treatment | `cleverly` ContinuousSurvivalTMLE fitted in sample with n_bootstrap=500: the percentile interval of 500 full refits on resamples of the units, every fold of a refit drawn on its resample's distinct units, with the bootstrap standard error (the SD of the refits) | -0.000925 to 0.0014 | 0.9500 | 0.9966 | pass |
<!-- /generated -->

All 12 gated rows pass on 3,199 fits. Coverage runs from 0.942 to 0.952, the SE ratio from
0.975 to 1.006, and the largest standardized bias is 0.028 SD, at the control arm's risk of
cause 1 at $t = 2.32$. Each interval below is a 99% interval. The readings below come from
per-fit intervals of the 3,198 fits of the declared run. The fit a targeted rerun later added is
not in them, and the 32 kept fits it refitted keep the declared run's readings there (see
[Failed fits](#failed-fits)).

| reading | result |
| --- | --- |
| calibration rule, percentile | all 12 rows meet it: SE-ratio intervals from 0.943 to 1.040, coverage intervals from 0.930 to 0.961 |
| calibration rule, BCa | all 12 rows meet it, on the same SE as the percentile interval; coverage 0.943 to 0.951 |
| calibration rule, Wald | 11 of 12 rows meet it; the control arm's risk of cause 1 at $t = 2.32$ reads an SE ratio of 0.957 (0.927 to 0.990) |
| shrunk-SE control | below the band on all 12 rows: SE ratios 0.829 to 0.855, upper ends 0.857 to 0.885 |
| paired SE ratio | mean bootstrap SE over mean Wald SE on the same fits, 0.985 to 1.030; every interval inside the margin (0.95, 1.05) |
| paired coverage difference | percentile minus Wald, -0.0034 to +0.0091; every lower limit above the margin of -0.025, the lowest at -0.0095 |

The pilot predicted that 1.2 to 3.1 of the 12 rows would miss the calibration rule's coverage
band, from the in-sample fit's own Wald coverage of 0.937 to 0.951
(`tests/canonical/continuous_survival_bootstrap/pilot-diagnosis.md`). None did. The percentile
interval covers at least as often as the Wald interval of the same fit on every row within the
margin, and more often on the three rows whose coverage-difference interval lies above zero.
`calibration.csv` and `paired-wald.csv` hold the readings.

### The first quartile

The six targets at the first quartile, $t = 0.46$, come from the same fits and are reported with
no verdict in `early-time.csv`, as in the registered study.

| reading | range over the six targets |
| --- | --- |
| percentile coverage | 0.926 to 0.951 |
| BCa coverage | 0.931 to 0.950 |
| Wald coverage | 0.928 to 0.964 |
| bootstrap SE ratio | 0.964 to 1.010 |

The lowest coverage is the treated arm's risk of cause 2: the percentile interval covers 0.926 and
the Wald interval 0.928, while the BCa interval covers 0.950. This is the sparse first-quartile
cell that X6 (a2) owns.

### The jump bound in the refits

The [jump bound](../continuous-time-survival.md#the-jump-bound) acted in at least one refit of 576
of the 3,199 fits, a mean of 0.75 refits per fit of 500, and in no original fit
(`targeting-readings.csv`).

## Failed fits

The declared run lost two fits of 3,200, both to the failure rule: replicate 27 had 9 of its 500
refits fail and replicate 2,894 had 34, above the 1% at which the fit withholds every bootstrap
interval. The study records a withheld bootstrap as a lost fit (`failures.csv`). One fit is lost
now, inside the declared bound of 1%, 32 fits, and every row passes with it imputed at its worst
case (`failure-accounting.csv`).

Both refusals are the engine's own, on data the resample drew. Refitted on Linux, replicate 27's
nine failed refits each drew no treated cause-2 event by the first quartile, $t = 0.46$, so that
risk's influence curve is zero and the engine refuses the refit. Replicate 2,894's 34 each
refused because the initial survival of some unit and arm fell below $10^{-250}$ before the last
target time, the underflow refusal of an extrapolated hazard
([the jump bound](../continuous-time-survival.md#the-jump-bound)). Both refits reproduce the
committed failure counts. The engine has since narrowed that refusal to a unit whose survival at
the arm it received underflows by its own observed time ([Survivals that
underflow](../continuous-time-survival.md#survivals-that-underflow)).

Refitted under the narrowed refusal, replicate 2,894 loses no refit of 500, and a targeted rerun
put its rows in the record (`tests/studies/continuous_survival_underflow_rerun.py`,
`manifest.json`). A fit the record kept could also have lost up to 5 of its 500 refits to the same
refusal. The screen of every bootstrap fit
(`tests/studies/continuous_survival_bootstrap_screen.py`) found 32 such fits, each with 1 to 5 such
refits, and the rerun refits them with every refit and replaces their rows, so the record's
accounting covers every fit the change moved. None of the 33 refitted fits lost a refit, and no
verdict moved.

The calibration, early-time and paired tables read per-fit intervals that the committed rows do not
hold, so for those 32 fits they keep the declared run's readings, and the added fit is not in them;
none of the three carries a verdict.

In `targeting-readings.csv` a kept fit keeps its run time. Its jump-bound counts are corrected by
the bounded refits among those it had lost (the rerun record's `bootstrap_readings` mode is
`corrected`). The correction assumes that the fit's other refits are unchanged, which nothing
committed can show; the rerun checked only that no corrected count fell below zero and that
replicate 2,894 here and replicate 543 of the cross-fitted study count as many bounded refits as
the earlier rerun did.

Records fit before the held-pair retry fix (#996) may contain rare stalled bootstrap refits. Slice
checks found none in about 2,500 refits per bootstrap study, and the inherited fits are not claimed
to match the current code exactly.

The run's driver exited on a red accounting row, which named no reading. Its gate on the
calibration rule was removed before the run (#744), and the study's failure-accounting hook went
with it. Without that hook, a study that publishes extra tables reads any lost fit as "failures
not accountable". None of the four extra tables carries a verdict, so the hook now counts a lost
fit against the failure bound only, as the cross-fitted record's does. The accounting was
recomputed from the committed failure records with that hook, and no fit was rerun
(`tests/canonical/provenance-revisions.md`).

## What the result does not set

No bootstrap interval of `ContinuousSurvivalTMLE` reads `supported`
([labels](../continuous-time-survival.md#the-full-refit-bootstrap)). The in-sample percentile and
BCa intervals rest on the bootstrap delta method for a Hadamard-differentiable map, whose
conditions are not yet read first-hand. This study measures the interval on one law and leaves the
label to that reading. The cross-fitted fit is measured by the reported record
[`continuous-survival-bootstrap-cross-fitted`](continuous-survival-bootstrap-cross-fitted.md),
which gates nothing. No theorem covers it.

## Red-cell route

The study is gated, and no gated row is red. The declared readings are in
`tests/canonical/continuous_survival_bootstrap/regenerate.py`: a red primary row, or a calibration row that misses the rule, is
read against `paired-wald.csv`, where a bootstrap interval that tracks the Wald interval of the
same fits points at the fit and not at the bootstrap.

## Sizing

The count, 3,200, is the calibration rule's at-target count: the smallest multiple of 400 at
which all 12 calibration rows would pass together with probability at least 0.95 at SE ratio 1
and coverage 0.95. The primary rule needs far fewer fits. The pilot of 400 fits under the jump
bound lost no fit, read 3 failed refits in 80,000, and timed the run.

## Measured values and declared margins

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 3200 | primary replications |
| `n` | 1000 | observations per replication of the record's reference size |
| `independent_tests_passed` | 12 | truth tests passing |
| `independent_tests_total` | 12 | truth tests reported |
| `property_cells_total` | 0 | repeated-sampling property cells, none declared |
| `property_cells_passed` | 0 | of those, passing |
| `subject_failures` | 1 | primary fits lost to a recordable data failure |
| `max_standardized_bias` | 0.0278 | largest primary standardized bias |
| `min_coverage` | 0.9415 | lowest primary coverage |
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
| `margin:subject_failures_allowed` | 32 | the same bound, in primary replications |

## Limitations

| limit | what it means for use |
| --- | --- |
| one law | the base law at n = 1,000, two causes and a binary treatment |
| in-sample fits only | the default cross-fitted fit is a [separate, reported record](continuous-survival-bootstrap-cross-fitted.md) |
| 500 refits per fit | fewer refits add Monte Carlo noise to each interval's limits |
| the label stays experimental | the bootstrap delta method's conditions are not yet read first-hand |
| the studentized band | no study measures it |
| no comparator | no external implementation bootstraps this estimator |

## Reproduction

Run `python -m tests.canonical.continuous_survival_bootstrap.regenerate --output DIR --jobs N`
with an empty scratch directory outside the repository. The driver refuses to run unless the
committed pilot (`python -m tests.studies.continuous_survival_bootstrap_pilot`) clears its checks.
The run can also split by replicate into ten shards, each about 15 hours on 4 cores at the pilot's
mean seconds per fit. Run `--shard i/10 --output Di` for each `i` from 1 to 10, then
`--merge D1 ... D10 --output DIR` at the same commit. A replicate's seed is a function of its key,
so the merged record equals an unsplit run's.
The declared run took 384,382 s on 16 cores.

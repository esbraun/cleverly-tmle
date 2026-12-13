# Continuous-time survival TMLE

This study validates `ContinuousSurvivalTMLE` in `cleverly.survival`, the one-step TMLE of
Rytgaard and van der Laan (2024) for the absolute risks of competing causes in continuous time.
The parameters are the risk $F_j(t)$ of each cause $j \in \{1, 2\}$ under each arm of a binary
baseline treatment, and the difference between the arms, at the median and upper quartile of the
observed event times. [Continuous-time survival and competing risks](../continuous-time-survival.md) states the
estimator, its path and its stopping rule.

No maintained package implements this construction, so no canonical implementation is compared:
the study's verdicts rest on exact truths and on repeated-sampling properties. R `concrete` 1.0.5, archived, implements an earlier form that
tilts only each unit's received arm. A [comparator phase](#the-concrete-comparator-phase) pairs it
with `cleverly` on the same draws and gates nothing in the study's grid.

The record was regenerated at commit cd52739c, in three shards joined into one record, under the
default switched variance, which raises the influence-curve variance to the predictable variation
where the curve is sparse ([the switched variance](../continuous-time-survival.md#the-switched-variance)),
and the window fit, which fits every hazard only up to the last target time
([initial fits](../continuous-time-survival.md#initial-fits)).

## What was fitted

| scenario | law, nuisances and estimands | folds |
| --- | --- | --- |
| `both_cf_1k` | the base law below. The default libraries: three Cox models for each cause hazard and for the censoring hazard (on the treatment alone, on main terms, and with treatment interactions), chosen by cross-validated partial likelihood, and a main-terms and L1 logistic selection for the treatment. The risk of each cause under each arm and the two risk differences at $t = 1.12$ and $t = 2.32$, n = 1,000 | ten |

The base law is van Hage et al. (2025), scenario 1, with one stated departure. $X_1, X_2$ indicate
the levels of a three-level factor, $X_3 \sim N(0, 1)$, and $X_4 = 1\{X_3 < 1\}$. The treatment is
$Z \sim \operatorname{Bern}\{\operatorname{expit}(X_1 - X_2 + X_3)\}$. Given $(Z, X)$ the two causes
have constant hazards
$h_1 = \exp(-1.5 + X_1 - X_2 + 0.5 X_3 - Z + Z X_4)$ and
$h_2 = \exp(-2 - X_1 + X_2 - 0.5 X_3 - 0.5 Z)$, and censoring is exponential with rate 0.15.

The departure is the arm-specific term $Z X_4$, which only the interaction member of the default
library contains, so the library holds the truth through that member alone. The target times
$0.46, 1.12, 2.32$ are the quartiles of the observed event times. The law and its truths are in
`tests/studies/continuous_survival_law.py`; the truths come from quadrature over $X_3$ for each
factor level, and the efficient spreads from the same rule over the efficient influence curve.
`tests/unit/test_continuous_survival_design.py` checks both against Monte Carlo on the law.

The record gates the two later times. The first time's six targets come from the same fits and
are published without a verdict in [the early time](#the-early-time), because the pilot found
their standard error low before the run was declared.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a three-level factor and a normal covariate, a binary treatment, two competing causes with constant hazards and independent censoring (van Hage et al. 2025, scenario 1, with an arm-specific term); the default Cox libraries and treatment learner, ten outer folds, n = 1,000 | `ate_regimen[treated vs control, cause1 @ t=1.12]` | difference in the risk of cause 1 by t = 1.12 between treatment and no treatment | `cleverly` ContinuousSurvivalTMLE: one-step TMLE on the multinomial-logistic universal least favourable path of every cause hazard, both arms tilted, with the default switched standard error (Rytgaard and van der Laan 2024) | -0.0017 to 0.000245 | 0.9451 | 1.0054 | pass |
| a three-level factor and a normal covariate, a binary treatment, two competing causes with constant hazards and independent censoring (van Hage et al. 2025, scenario 1, with an arm-specific term); the default Cox libraries and treatment learner, ten outer folds, n = 1,000 | `ate_regimen[treated vs control, cause1 @ t=2.32]` | difference in the risk of cause 1 by t = 2.32 between treatment and no treatment | `cleverly` ContinuousSurvivalTMLE: one-step TMLE on the multinomial-logistic universal least favourable path of every cause hazard, both arms tilted, with the default switched standard error (Rytgaard and van der Laan 2024) | -0.0021 to -0.000162 | 0.9512 | 1.0144 | pass |
| a three-level factor and a normal covariate, a binary treatment, two competing causes with constant hazards and independent censoring (van Hage et al. 2025, scenario 1, with an arm-specific term); the default Cox libraries and treatment learner, ten outer folds, n = 1,000 | `ate_regimen[treated vs control, cause2 @ t=1.12]` | difference in the risk of cause 2 by t = 1.12 between treatment and no treatment | `cleverly` ContinuousSurvivalTMLE: one-step TMLE on the multinomial-logistic universal least favourable path of every cause hazard, both arms tilted, with the default switched standard error (Rytgaard and van der Laan 2024) | -0.000312 to 0.0013 | 0.9424 | 1.0123 | pass |
| a three-level factor and a normal covariate, a binary treatment, two competing causes with constant hazards and independent censoring (van Hage et al. 2025, scenario 1, with an arm-specific term); the default Cox libraries and treatment learner, ten outer folds, n = 1,000 | `ate_regimen[treated vs control, cause2 @ t=2.32]` | difference in the risk of cause 2 by t = 2.32 between treatment and no treatment | `cleverly` ContinuousSurvivalTMLE: one-step TMLE on the multinomial-logistic universal least favourable path of every cause hazard, both arms tilted, with the default switched standard error (Rytgaard and van der Laan 2024) | 0.000247 to 0.0021 | 0.9461 | 1.0090 | pass |
| a three-level factor and a normal covariate, a binary treatment, two competing causes with constant hazards and independent censoring (van Hage et al. 2025, scenario 1, with an arm-specific term); the default Cox libraries and treatment learner, ten outer folds, n = 1,000 | `cif_regimen[control, cause1 @ t=1.12]` | risk of cause 1 by t = 1.12 under no treatment | `cleverly` ContinuousSurvivalTMLE: one-step TMLE on the multinomial-logistic universal least favourable path of every cause hazard, both arms tilted, with the default switched standard error (Rytgaard and van der Laan 2024) | -0.000469 to 0.0011 | 0.9429 | 0.9996 | pass |
| a three-level factor and a normal covariate, a binary treatment, two competing causes with constant hazards and independent censoring (van Hage et al. 2025, scenario 1, with an arm-specific term); the default Cox libraries and treatment learner, ten outer folds, n = 1,000 | `cif_regimen[control, cause1 @ t=2.32]` | risk of cause 1 by t = 2.32 under no treatment | `cleverly` ContinuousSurvivalTMLE: one-step TMLE on the multinomial-logistic universal least favourable path of every cause hazard, both arms tilted, with the default switched standard error (Rytgaard and van der Laan 2024) | -0.000239 to 0.0013 | 0.9464 | 0.9928 | pass |
| a three-level factor and a normal covariate, a binary treatment, two competing causes with constant hazards and independent censoring (van Hage et al. 2025, scenario 1, with an arm-specific term); the default Cox libraries and treatment learner, ten outer folds, n = 1,000 | `cif_regimen[control, cause2 @ t=1.12]` | risk of cause 2 by t = 1.12 under no treatment | `cleverly` ContinuousSurvivalTMLE: one-step TMLE on the multinomial-logistic universal least favourable path of every cause hazard, both arms tilted, with the default switched standard error (Rytgaard and van der Laan 2024) | -0.000519 to 0.000462 | 0.9507 | 1.0097 | pass |
| a three-level factor and a normal covariate, a binary treatment, two competing causes with constant hazards and independent censoring (van Hage et al. 2025, scenario 1, with an arm-specific term); the default Cox libraries and treatment learner, ten outer folds, n = 1,000 | `cif_regimen[control, cause2 @ t=2.32]` | risk of cause 2 by t = 2.32 under no treatment | `cleverly` ContinuousSurvivalTMLE: one-step TMLE on the multinomial-logistic universal least favourable path of every cause hazard, both arms tilted, with the default switched standard error (Rytgaard and van der Laan 2024) | -0.000923 to 0.000276 | 0.9500 | 1.0082 | pass |
| a three-level factor and a normal covariate, a binary treatment, two competing causes with constant hazards and independent censoring (van Hage et al. 2025, scenario 1, with an arm-specific term); the default Cox libraries and treatment learner, ten outer folds, n = 1,000 | `cif_regimen[treated, cause1 @ t=1.12]` | risk of cause 1 by t = 1.12 under treatment | `cleverly` ContinuousSurvivalTMLE: one-step TMLE on the multinomial-logistic universal least favourable path of every cause hazard, both arms tilted, with the default switched standard error (Rytgaard and van der Laan 2024) | -0.000957 to 0.000200 | 0.9533 | 1.0084 | pass |
| a three-level factor and a normal covariate, a binary treatment, two competing causes with constant hazards and independent censoring (van Hage et al. 2025, scenario 1, with an arm-specific term); the default Cox libraries and treatment learner, ten outer folds, n = 1,000 | `cif_regimen[treated, cause1 @ t=2.32]` | risk of cause 1 by t = 2.32 under treatment | `cleverly` ContinuousSurvivalTMLE: one-step TMLE on the multinomial-logistic universal least favourable path of every cause hazard, both arms tilted, with the default switched standard error (Rytgaard and van der Laan 2024) | -0.0013 to 0.000105 | 0.9520 | 1.0045 | pass |
| a three-level factor and a normal covariate, a binary treatment, two competing causes with constant hazards and independent censoring (van Hage et al. 2025, scenario 1, with an arm-specific term); the default Cox libraries and treatment learner, ten outer folds, n = 1,000 | `cif_regimen[treated, cause2 @ t=1.12]` | risk of cause 2 by t = 1.12 under treatment | `cleverly` ContinuousSurvivalTMLE: one-step TMLE on the multinomial-logistic universal least favourable path of every cause hazard, both arms tilted, with the default switched standard error (Rytgaard and van der Laan 2024) | -0.000194 to 0.0011 | 0.9447 | 1.0218 | pass |
| a three-level factor and a normal covariate, a binary treatment, two competing causes with constant hazards and independent censoring (van Hage et al. 2025, scenario 1, with an arm-specific term); the default Cox libraries and treatment learner, ten outer folds, n = 1,000 | `cif_regimen[treated, cause2 @ t=2.32]` | risk of cause 2 by t = 2.32 under treatment | `cleverly` ContinuousSurvivalTMLE: one-step TMLE on the multinomial-logistic universal least favourable path of every cause hazard, both arms tilted, with the default switched standard error (Rytgaard and van der Laan 2024) | 0.000098 to 0.0016 | 0.9509 | 1.0316 | pass |
<!-- /generated -->

Every primary row passes. Coverage is 0.942 to 0.953 and the SE ratio 0.993 to 1.032 over
7,600 fits; no draw failed, against a declared bound of 76.

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `double_robustness` | `treated_c1__both_wrong` | control | the continuous-time competing-risks law with covariate-dependent censoring, the treated arm's risk of cause 1 by t = 1.12, ten outer folds, n = 1,000: the event hazards, the treatment model and the censoring hazard all wrong: no sufficient condition holds | bias interval must fall entirely outside the margin | bias 0.0158 to 0.0173, margin 0.0040, SE ratio 1.0299 | pass |
| `double_robustness` | `treated_c1__mechanism_correct` | positive | the continuous-time competing-risks law with covariate-dependent censoring, the treated arm's risk of cause 1 by t = 1.12, ten outer folds, n = 1,000: the event hazards wrong (a Cox model on the treatment alone), with the default treatment learner and censoring library | bias interval inside the equivalence margin | bias 0.000090 to 0.0016, margin 0.0041, SE ratio 1.0546 | pass |
| `double_robustness` | `treated_c1__outcome_correct` | positive | the continuous-time competing-risks law with covariate-dependent censoring, the treated arm's risk of cause 1 by t = 1.12, ten outer folds, n = 1,000: the default event-hazard library, with the treatment model wrong (it omits the normal covariate) and the censoring hazard wrong (a Cox model on the treatment alone) | bias interval inside the equivalence margin | bias -0.0015 to -0.000027, margin 0.0039, SE ratio 1.0368 | pass |
| `interval_calibration` | `both_rd__correctly_specified` | positive | the continuous-time competing-risks law, the difference in the risk of cause 1 by t = 1.12 between treatment and no treatment, ten outer folds, n = 1,000: the default libraries, each of which holds the true model, read against the exact efficient influence-curve spread with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands, with both efficiency-ratio intervals inside their bands | coverage 0.9304 to 0.9520, SE ratio 0.9589 to 1.0260, empirical efficiency ratio 0.9938 to 1.0624, reported efficiency ratio 1.0144 to 1.0234 | pass |
| `interval_calibration` | `both_rd__noise_control` | control | the continuous-time competing-risks law, the difference in the risk of cause 1 by t = 1.12 between treatment and no treatment, ten outer folds, n = 1,000: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8145 to 0.8489, SE ratio 0.6879 to 0.7364, empirical efficiency ratio 1.3837 to 1.4812, reported efficiency ratio 1.0145 to 1.0237 | pass |
| `interval_calibration` | `both_rd__shrunken_se_control` | control | the continuous-time competing-risks law, the difference in the risk of cause 1 by t = 1.12 between treatment and no treatment, ten outer folds, n = 1,000: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8084 to 0.8432, SE ratio 0.6717 to 0.7174, empirical efficiency ratio 0.9946 to 1.0612, reported efficiency ratio 0.7101 to 0.7165 | pass |
<!-- /generated -->

The robustness cells read the treated arm's risk of cause 1 at $t = 1.12$, the risk that the
arm-specific term moves, on the base law with censoring hazard $0.15 \exp(0.5 X_3 + 0.5 Z)$, so
that a wrong censoring model is wrong. `mechanism_correct` replaces each cause hazard by the Cox
model on the treatment alone. `outcome_correct` keeps the default hazard library and fits the
treatment on $X_1, X_2$ only and the censoring hazard on the treatment alone. With all three wrong
the standardized bias is 0.82, outside the margin, so the cells can fail.

The calibration cell reads cause 1's risk difference at $t = 1.12$ against the exact efficient
spread and the efficiency band 0.90 to 1.10. The two shared controls are derived from its rows.
`tests/studies/continuous_survival_properties.py` declares every cell.

## Reported readings

These readings carry no verdict.

### The early time

`early-time.csv` holds the six targets at $t = 0.46$ from the primary fits. Every estimate is
unbiased (standardized bias within 0.035), and its spread is within 2.7% of the efficient one
(`efficiency_sd` in `tests/studies/continuous_survival_law.py`). Under the switched variance the
six read SE ratios 0.990 to 1.036 and coverage 0.933 to 0.960. The treated arm's risk of cause 2,
the sparsest cell, reads SE ratio 0.997 and coverage 0.933; the record written under the
influence-curve variance read 0.924 and 0.881 there. The fit's support label still reads
experimental at a time this early, because the share floor is set by the first-quartile rows of
the [switched-variance study](continuous-survival-variance.md), not all of which pass (see
[limits](#limits)), and the
[roadmap](../../roadmap.md#x6-continuous-time-survival-and-competing-risks) carries the finding.

### Reported cells

`reported-cells.csv` holds four cells fitted outside the gated configuration. On the two later
times:

| cell | fits | coverage | SE ratio |
| --- | --- | --- | --- |
| `both_cf_4k`, cross-fitted at n = 4,000 | 400 | 0.938 to 0.960 | 0.933 to 1.027 |
| `both_fs_1k`, in sample at n = 1,000 | 1,000 | 0.928 to 0.950 | 0.936 to 1.009 |
| `both_fs_4k`, in sample at n = 4,000 | 400 | 0.932 to 0.975 | 0.925 to 1.077 |
| `positivity_4k`, Hage's treatment law S2 at n = 4,000 | 400 | 0.455 to 0.955 | 0.302 to 1.029 |

At the early time the in-sample fit at n = 1,000 covers 0.921 to 0.964. `positivity_4k` draws the
treatment with coefficients $(6, -1, 1)$, which puts a third of the units below 0.025 or above
0.975; every one of its 400 draws fits, and they under-cover badly, as expected. Two draws (283
and 292) refused on survival underflow in an earlier run, until the refusal was narrowed
([Survivals that underflow](../continuous-time-survival.md#survivals-that-underflow)); the
regenerated record fits them with the rest.

### The walk

`targeting-readings.csv` gives, per scenario, the steps, the share of fits that met the stopping
rule, and the floor shares. All but one of the 7,600 primary fits met the rule, in 3.2 steps on
average and 13 at most. The share of (unit, arm) pairs held still for a step because the step would have taken
their survival below the floor averaged 0.14%.

## The `concrete` comparator phase

`tests/studies/continuous_survival_concrete.py` pairs `cleverly` with `concrete` 1.0.5, installed
from the CRAN archive tarball checked against its SHA-256 (`tests/canonical/concrete/Dockerfile`),
on the base law at n = 1,000, 500 draws per cell. `concrete` builds every hazard's baseline from the
treatment-only Cox model at $Z = 0$ (`getHazEstimate.R`) whatever model it selects, so its initial
hazards are not those of the selected model. The parity cell mirrors that construction on the
`cleverly` side (`ConcreteCoxHazard`); the other two cells use `cleverly`'s own Breslow hazards
(`CoxHazard`). Its three
readings are its own and never enter the grid above. The `cleverly` rows were regenerated at
commit cd52739c under the window fit; the `concrete` rows, which no `cleverly` change can move, are
carried from the declared run at commit 9e9f99b9 (the manifest's `carried_from`). Both are in
`tests/canonical/continuous_survival_concrete/`.

| cell | `cleverly` | `concrete` | reading |
| --- | --- | --- | --- |
| `p1_parity` | `tilt="factual"`, in sample, Euclidean norm, `concrete`'s stopping rule and hazards | Cox with treatment interactions, main-terms censoring, `SL.glm` | gated: each target's untargeted plug-in in `concrete`'s form agrees with `concrete`'s own within 1e-5 on every paired draw. Largest difference 8.3e-6 on 495 draws: pass |
| `p2_correct` | the registered default fit | a library that holds the truth (its fitted hazards do not, from the treatment-only baselines) | reported only |
| `p3_hazard_wrong` | the default (`tilt="all"`) and the factual tilt, both with the event hazards on the treatment alone | the same wrong hazards | gated: `concrete`'s standardized bias on the treated arm's cause-1 risk at $t = 1.12$ lies above 0.2 (one-sided 95% bound 1.82: pass), and the default fit's within it (bound 0.088: pass) |

The targeted estimates of the parity cell are reported, not gated, because the two walks differ in
form: survival as $\exp(-\Lambda)$ against the product limit, the risk accumulated after the jump
against before, an exponential tilt against the multinomial-logistic one, and a step that halves
and never regrows.

A further difference now dominates: `cleverly` fits every hazard only up to the
last target time, counting later events as censored there, while `concrete` fits them on the whole
follow-up. The treatment-only baseline is a misspecified marginal model, so its coefficient, and
with it every plug-in, moves with the window; on the first three parity draws, refitting the
mirrored hazards in `concrete`'s form on the windowed data moves each draw's largest plug-in by
0.059, 0.047 and 0.022. The plug-ins in each side's own form differ by a median of 0.051 in each draw's largest
difference across the 18 targets, and by at most 0.25 (before the window fit, 1.9e-3 and 6.0e-3).

Over the 495 draws where both walks converged, the targeted estimates differ by a median of 0.032
and at most 0.17; 2.2% of draws agree within 1e-2 (`agreement.csv`). The targeting walks narrow
the gap the initial fits leave rather than open it. The gated parity is untouched: it compares
`concrete`'s plug-in with the mirrored hazards fitted on every row, as `concrete` fits them. The
mean standard errors agree within 2.5% on every target (`parity.csv`).

With the event hazards wrong and the treatment model right, the default fit covered 0.904 to 0.966
with standardized bias at most 0.086 across the 18 targets, while `concrete` and `cleverly`'s
factual tilt kept the same bias, standardized up to 4.7 and 4.6, and covered as little as 0.008.
This is the factual-tilt mutation control of `tests/unit/test_continuous_survival.py` seen from
outside, and consistent with the theory: the factual tilt is not doubly robust, and the all-unit tilt
removed the bias of a wrong hazard. On the correct law the default fit covered 0.934
to 0.966; `concrete`, from its treatment-only baselines, covered 0.261 to 0.986 with standardized
bias up to 1.81 (`performance.csv`, `paired.csv`). Nine of 1,500 `concrete` fits stopped on its own
"IC overflow" refusal (five in `p1_parity`, two in each other cell; `failures.csv`), leaving at
least 495 paired draws per cell against the declared minimum of 450. `cleverly` lost no fit.

## Sizing

Every size was fixed before the run from the pilot in `tests/studies/continuous_survival_pilot.py`,
on seed streams no declared cell reads. The primary count, 7,600, follows the shared rule of
`tests/studies/repeated_sizing.py` with one implementation. The calibration count, 3,200, is the
smallest multiple of 400 whose family-wise pass probability reaches the shared share, read from
8,000 pilot draws. The robustness count, 4,800, is the smallest multiple of 400 at which each
positive cell passes with probability above 0.98 at its pilot's upper bias bound; `mechanism_correct`
sets it. The design test recomputes all three.

## Red-cell route

The study is gated, and no cell is red. The declared readings are in
`tests/canonical/continuous_survival/regenerate.py`.

## Measured values and declared margins

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 7600 | primary replications |
| `n` | 1000 | observations per replication of the record's reference size |
| `independent_tests_passed` | 12 | truth tests passing |
| `independent_tests_total` | 12 | truth tests reported |
| `property_cells_passed` | 6 | property cells passing |
| `property_cells_total` | 6 | property cells reported |
| `max_standardized_bias` | 0.0373 | largest primary standardized bias |
| `min_coverage` | 0.9424 | lowest primary coverage |
| `properties[double_robustness/treated_c1__both_wrong]:standardized_bias` | 0.8204 | standardized bias of the all-wrong control |
| `properties[interval_calibration/both_rd__correctly_specified]:se_ratio` | 0.9914 | SE ratio of the calibration cell |
| `properties[interval_calibration/both_rd__correctly_specified]:coverage` | 0.9419 | coverage of the calibration cell |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | test size |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:bootstrap_replicates` | 10000 | bootstrap replications |
| `margin:standardized_bias` | 0.2000 | standardized-bias margin |
| `margin:coverage_floor` | 0.9000 | primary coverage floor |
| `margin:over_coverage_ceiling` | 0.9900 | descriptive overcoverage threshold |
| `margin:se_ratio_sanity_lower` | 0.8000 | primary SE-ratio lower screen |
| `margin:se_ratio_sanity_upper` | 1.2000 | primary SE-ratio upper screen |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration SE-ratio lower bound |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration SE-ratio upper bound |
| `margin:calibration_coverage_lower` | 0.9200 | calibration coverage lower bound |
| `margin:calibration_coverage_upper` | 0.9800 | calibration coverage upper bound |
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
| `margin:union_model_se_lower` | 0.1000 | union-model SE-ratio screen, lower limit |
| `margin:union_model_se_upper` | 10 | union-model SE-ratio screen, upper limit |
| `margin:shrunken_se_factor` | 0.7000 | negative-control SE multiplier |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 76 | the same bound, in primary replications |
| `margin:efficiency_ratio_lower` | 0.9000 | exact-EIF ratio lower bound |
| `margin:efficiency_ratio_upper` | 1.1000 | exact-EIF ratio upper bound |

## Limits

| limit | what it means for use |
| --- | --- |
| one law, the default libraries, n = 1,000 | the evidence covers the default Cox libraries and treatment learner and the default settings, cross-fitted, on one law, with three target times fitted jointly; a replaced library, learner or setting, or a fit below 1,000 units, reads experimental |
| times by which 40% to 85% of the observed events have happened | the gated times sit at 50% and 75%. At 25% this law's six targets covered 0.933 to 0.960, but 9 of the 30 first-quartile rows of the [switched-variance study](continuous-survival-variance.md) fail its calibration rule, so an estimate at an earlier time reads experimental, as does one beyond 85%. The band reaches past the measured shares (about 44% to 80%), is calibrated on this law, and does not read how many events each arm and cause has: at the early time the cell with the fewest events, about 16 per fit, covered least |
| two causes | the [one- and three-cause study](continuous-survival-causes.md) measures a single event type and three causes from 1,000 units; four or more causes read experimental |
| risks and risk differences | risk ratios and the simultaneous band are not measured and read experimental |
| in-sample fits | coverage was 0.928 to 0.950 at the gated times and 0.921 to 0.964 at the early time (reported, not gated). The label of an in-sample fit rests on the [switched-variance study](continuous-survival-variance.md)'s gated in-sample cell instead, which passed at 0.937 to 0.951: two causes, no restricted horizon, from 1,000 units |
| near-violations of positivity | `positivity_4k` covered as little as 0.37; check the treatment probabilities before trusting an interval |
| a binary baseline treatment and baseline covariates | other treatments and time-varying covariates are refused |
| no maintained comparator | the archived `concrete` 1.0.5 is paired in a [phase](#the-concrete-comparator-phase) that gates nothing in the grid; no maintained implementation of this construction was located |

## Reproduction

`tests/canonical/continuous_survival/regenerate.py` regenerates the study and states the run
form. It runs no reference process. Run it with `--output DIR` and an empty scratch directory
outside the repository, or split it by replicate into two shards with `--shard i/2 --output Di`
and then `--merge D1 D2 --output DIR` at the same commit. Each shard fits its replicates of the
primary, property and reported cells, which hold four fifths of the run's cost, so each is under
12 hours on 4 cores. The `concrete` phase runs separately, in R, with
`python -m tests.canonical.continuous_survival_concrete.run_phase`, whose docstring gives the
commands. The manifest records the
seeds, the margins, the estimator configuration and the source and result hashes, and the run log
records the commit, the clean tree and the wall time.

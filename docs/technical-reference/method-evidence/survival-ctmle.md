# Collaborative TMLE of a risk curve

**Recorded before** the row-block [`GLM`](../nuisance-learners.md) and the closed form of the hazard
walk's score scale (X137), which move numbers by rounding. Ten replicates on both versions agree
within 7e-11 relative, so the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The run also predates the [bound ratio and the omission
reach](../longitudinal-tmle.md#finite-sample-choices-that-are-part-of-the-algorithm) (X340). They
withhold intervals of the hazard `LTMLE` arms beside the subject in 2 to 6 of 15 or 16 replayed
draws of six scenarios. The gates compare the bias and the root mean squared error of the arms,
which the change leaves alone, and `SurvivalCTMLE` takes no such status, so the result stands.

This study reads the point estimates of `SurvivalCTMLE` at the simulation laws of Stitelman and
van der Laan (2010), Sections 12 to 14. For each arm of a binary baseline treatment, the
estimator selects a main-term logistic treatment model and a pooled main-term logistic censoring
model greedily, by the penalized loss of the source's equation (24), and targets the risk at
each horizon through the hazard fluctuation.

The study publishes under the `reporting` policy, and it declares no property cell. A study with
no property cells is not a validation row, as
[adding a method row](../../development/method-benchmarking.md#adding-a-method-row) states. The
[validation grid](validation-grid.md) therefore does not list it. The claim is points only
([uncertainty from model selection](../../roadmap.md#f18-selector-path-c-tmle-inference)): the study
gates bias and an RMSE comparison, and it reports the coverage and the SE ratio of the plug-in
diagnostic `plugin_std_error` without a verdict.

**No canonical implementation is compared.** No maintained package fits collaborative TMLE of a
risk curve with right censoring. Two hazard `LTMLE` arms of this library, one with the full
treatment model and one without $W_4$, are fitted on every replicate as references. A zero-row
equivalence artifact records the absence of an external comparator.

## What was tested

| setting | declaration |
| --- | --- |
| covariates | $W_1, \dots, W_5$ multivariate normal, mean 0, variance 1, covariance 0.2, each clipped to $[-2, 2]$ |
| treatment | $P(A = 1 \mid W) = \operatorname{expit}(0.4 + 0.4 W_1 + 0.4 W_2 - 0.5 W_3 + \log(\mathrm{OR}) W_4)$, with $\mathrm{OR} \in \{1, 10, 15\}$. Scenario 2 sets the $W_1$ coefficient to $\log 15$ |
| event and censoring | event hazard $\operatorname{expit}(0.25 - 0.6 (W_1 + W_2 + W_3) - A)$; censoring hazard $\operatorname{expit}(-3 - 0.1 (W_1 + W_2 + W_3 + A))$, both constant on the grid $\{1, 2\}$ |
| truth | $F_1(2) = 0.538510$ and $F_0(2) = 0.741434$, by quadrature over the clipped law, accurate to about $10^{-8}$ |
| outcome model | correct in every gated cell: `GLM` on $W$, $A$ and the grid time, `hazard_pooling="pooled"` |
| gated cells | OR 1, 10 and 15 and scenario 2 at OR 10 and 15, at n = 1,000; OR 15 at n = 2,000; OR 10 with two outer folds |
| gated estimands | the risk of arm 1 at $t = 2$ and the risk difference at $t = 2$ |
| primary budget | 1,600 replicates per cell, from the committed pilot of 1,000 per cell by the shared sizing rule |
| reported cells | 400 replicates each: the misspecified outcome model ($A$ and $W_5$ only) at every primary and scenario-2 cell, n = 500 at each OR, OR 15 with tertile-binarized covariates, and OR 15 with the lower `g_bounds` at $10^{-8}$ |
| policy | `reporting` |

The source's Table 1 prints 0.462 for the survival of arm 1, which the unclipped law gives. The
clipped law gives 0.461490, so the risk is $F_1(2) = 0.538510$.

| gate | rule | artifact |
| --- | --- | --- |
| (a) bias | the standardized bias inside the 0.25 margin at the 99% bound, for both gated estimands in every gated cell | `performance-tests.csv` |
| (b) RMSE | the one-sided 99% upper bound of the RMSE ratio of `SurvivalCTMLE` over the full-$g$ hazard `LTMLE`, for $F_1(2)$ at OR 15, at most 1 | `rmse-comparison.csv` |
| (c) failures | the subject's fit-failure share under 0.01 | `run.log` |

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| five clipped correlated normal covariates, a binary baseline treatment whose odds rise with W4, which does not affect the event, an event hazard and a censoring hazard at two time points; the outcome model correct, W4 odds ratio 10, n = 1,000 | `ate_regimen[a1 vs a0 @ t=2]` | difference in the risk of the event by t = 2 between treatment and no treatment | `cleverly` SurvivalCTMLE: per arm, the greedy collaborative selection of main-term treatment and censoring models, with the hazard fluctuation and the printed penalty | -0.0016 to 0.0030 | 0.8287 | 0.6978 | pass |
| five clipped correlated normal covariates, a binary baseline treatment whose odds rise with W4, which does not affect the event, an event hazard and a censoring hazard at two time points; the outcome model correct, W4 odds ratio 10, n = 1,000 | `risk_regimen[a1 @ t=2]` | risk of the event by t = 2 under treatment | `cleverly` SurvivalCTMLE: per arm, the greedy collaborative selection of main-term treatment and censoring models, with the hazard fluctuation and the printed penalty | -0.000750 to 0.0022 | 0.9281 | 0.8813 | pass |
| five clipped correlated normal covariates, a binary baseline treatment whose odds rise with W4, which does not affect the event, an event hazard and a censoring hazard at two time points; the outcome model correct, W4 odds ratio 10, two outer folds, n = 1,000 | `ate_regimen[a1 vs a0 @ t=2]` | difference in the risk of the event by t = 2 between treatment and no treatment | `cleverly` SurvivalCTMLE: per arm, the greedy collaborative selection of main-term treatment and censoring models, with the hazard fluctuation and the printed penalty | -0.0026 to 0.0020 | 0.8369 | 0.7108 | pass |
| five clipped correlated normal covariates, a binary baseline treatment whose odds rise with W4, which does not affect the event, an event hazard and a censoring hazard at two time points; the outcome model correct, W4 odds ratio 10, two outer folds, n = 1,000 | `risk_regimen[a1 @ t=2]` | risk of the event by t = 2 under treatment | `cleverly` SurvivalCTMLE: per arm, the greedy collaborative selection of main-term treatment and censoring models, with the hazard fluctuation and the printed penalty | -0.000388 to 0.0025 | 0.9231 | 0.8990 | pass |
| five clipped correlated normal covariates, a binary baseline treatment whose odds rise with W4, which does not affect the event, an event hazard and a censoring hazard at two time points; the outcome model correct, W4 odds ratio 15, n = 1,000 | `ate_regimen[a1 vs a0 @ t=2]` | difference in the risk of the event by t = 2 between treatment and no treatment | `cleverly` SurvivalCTMLE: per arm, the greedy collaborative selection of main-term treatment and censoring models, with the hazard fluctuation and the printed penalty | -0.0029 to 0.0017 | 0.8300 | 0.6983 | pass |
| five clipped correlated normal covariates, a binary baseline treatment whose odds rise with W4, which does not affect the event, an event hazard and a censoring hazard at two time points; the outcome model correct, W4 odds ratio 15, n = 1,000 | `risk_regimen[a1 @ t=2]` | risk of the event by t = 2 under treatment | `cleverly` SurvivalCTMLE: per arm, the greedy collaborative selection of main-term treatment and censoring models, with the hazard fluctuation and the printed penalty | -0.0019 to 0.0010 | 0.9281 | 0.9041 | pass |
| five clipped correlated normal covariates, a binary baseline treatment whose odds rise with W4, which does not affect the event, an event hazard and a censoring hazard at two time points; the outcome model correct, W4 odds ratio 15, n = 2,000 | `ate_regimen[a1 vs a0 @ t=2]` | difference in the risk of the event by t = 2 between treatment and no treatment | `cleverly` SurvivalCTMLE: per arm, the greedy collaborative selection of main-term treatment and censoring models, with the hazard fluctuation and the printed penalty | -0.0023 to 0.000968 | 0.8263 | 0.6958 | pass |
| five clipped correlated normal covariates, a binary baseline treatment whose odds rise with W4, which does not affect the event, an event hazard and a censoring hazard at two time points; the outcome model correct, W4 odds ratio 15, n = 2,000 | `risk_regimen[a1 @ t=2]` | risk of the event by t = 2 under treatment | `cleverly` SurvivalCTMLE: per arm, the greedy collaborative selection of main-term treatment and censoring models, with the hazard fluctuation and the printed penalty | -0.0016 to 0.000513 | 0.9181 | 0.8836 | pass |
| five clipped correlated normal covariates, a binary baseline treatment whose odds rise with W4, which does not affect the event, an event hazard and a censoring hazard at two time points; the outcome model correct, W4 odds ratio 1, n = 1,000 | `ate_regimen[a1 vs a0 @ t=2]` | difference in the risk of the event by t = 2 between treatment and no treatment | `cleverly` SurvivalCTMLE: per arm, the greedy collaborative selection of main-term treatment and censoring models, with the hazard fluctuation and the printed penalty | -0.000788 to 0.0029 | 0.9119 | 0.8940 | pass |
| five clipped correlated normal covariates, a binary baseline treatment whose odds rise with W4, which does not affect the event, an event hazard and a censoring hazard at two time points; the outcome model correct, W4 odds ratio 1, n = 1,000 | `risk_regimen[a1 @ t=2]` | risk of the event by t = 2 under treatment | `cleverly` SurvivalCTMLE: per arm, the greedy collaborative selection of main-term treatment and censoring models, with the hazard fluctuation and the printed penalty | -0.000889 to 0.0017 | 0.9431 | 0.9741 | pass |
| five clipped correlated normal covariates, a binary baseline treatment whose odds rise with W4, which does not affect the event, an event hazard and a censoring hazard at two time points; the outcome model correct, W4 odds ratio 10 and the W1 coefficient of the treatment model log 15, n = 1,000 | `ate_regimen[a1 vs a0 @ t=2]` | difference in the risk of the event by t = 2 between treatment and no treatment | `cleverly` SurvivalCTMLE: per arm, the greedy collaborative selection of main-term treatment and censoring models, with the hazard fluctuation and the printed penalty | -0.0051 to -0.000120 | 0.7788 | 0.6263 | pass |
| five clipped correlated normal covariates, a binary baseline treatment whose odds rise with W4, which does not affect the event, an event hazard and a censoring hazard at two time points; the outcome model correct, W4 odds ratio 10 and the W1 coefficient of the treatment model log 15, n = 1,000 | `risk_regimen[a1 @ t=2]` | risk of the event by t = 2 under treatment | `cleverly` SurvivalCTMLE: per arm, the greedy collaborative selection of main-term treatment and censoring models, with the hazard fluctuation and the printed penalty | -0.0034 to -0.000259 | 0.9094 | 0.8608 | pass |
| five clipped correlated normal covariates, a binary baseline treatment whose odds rise with W4, which does not affect the event, an event hazard and a censoring hazard at two time points; the outcome model correct, W4 odds ratio 15 and the W1 coefficient of the treatment model log 15, n = 1,000 | `ate_regimen[a1 vs a0 @ t=2]` | difference in the risk of the event by t = 2 between treatment and no treatment | `cleverly` SurvivalCTMLE: per arm, the greedy collaborative selection of main-term treatment and censoring models, with the hazard fluctuation and the printed penalty | -0.0046 to 0.000588 | 0.7606 | 0.6051 | pass |
| five clipped correlated normal covariates, a binary baseline treatment whose odds rise with W4, which does not affect the event, an event hazard and a censoring hazard at two time points; the outcome model correct, W4 odds ratio 15 and the W1 coefficient of the treatment model log 15, n = 1,000 | `risk_regimen[a1 @ t=2]` | risk of the event by t = 2 under treatment | `cleverly` SurvivalCTMLE: per arm, the greedy collaborative selection of main-term treatment and censoring models, with the hazard fluctuation and the printed penalty | -0.0027 to 0.000489 | 0.9075 | 0.8371 | pass |
<!-- /generated -->

Every gated row passes the bias verdict. The largest absolute standardized bias is 0.075, in the
risk of arm 1 in scenario 2 at OR 10, against the margin of 0.25. No subject fit failed.

## RMSE against the full treatment model

At OR 15 the RMSE ratio of $F_1(2)$ over the full-$g$ hazard `LTMLE` is 0.539, with the upper
bound 0.565, so gate (b) passes. The ratio is between 0.39 and 0.64 in every gated cell with
OR 10 or 15, and near 0.98 at OR 1, where $W_4$ does not predict treatment. Against the hazard
`LTMLE` without $W_4$ the ratio is between 0.98 and 1.01 in the scenario-1 cells and between
0.78 and 0.87 in scenario 2. `rmse-comparison.csv` holds every ratio.

The selection rarely admits $W_4$ into the treatment model at OR 10 or 15: at most 0.2% of arm-1
fits. At OR 1 it admits $W_4$ in 9.8% of arm-1 fits. Censoring is about 4.7% per interval, so
the selection adds $A$ to the censoring model in only 5% to 9% of fits.
`selection-readings.csv` holds the shares, the step counts and the run times.

## Reported readings

The fitted result refuses `std_error` and `ci`, so the study reads `plugin_std_error` and
`plugin_interval`, the ordinary curve at the selected candidate. Coverage of that interval reads
0.76 to 0.94 in the gated rows, and the SE ratio 0.61 to 0.97. Both are lowest for the risk
difference at OR 10 and 15, where the curve ignores the selection. These readings are the working-mechanism diagnostic the
design states, and they carry no verdict
([uncertainty from model selection](../../roadmap.md#f18-selector-path-c-tmle-inference)).

The risk of arm 0 has no gate. Its bias is below 0.0015 in every gated cell, and its coverage
reads 0.79 to 0.92 (`arm0-risk.csv`).

With the outcome model misspecified, the standardized biases of `SurvivalCTMLE` stay within 0.29
in scenario 1. In scenario 2 its standardized bias for the risk difference reads -0.98 at OR 10
and -0.57 at OR 15, larger in size than either hazard `LTMLE` arm. `reported-cells.csv` holds every reported
cell, and `reported-replicates.csv` every replicate.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `independent_tests_total` | 14 | law tests against the truth |
| `independent_tests_passed` | 14 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `property_cells_total` | 0 | repeated-sampling property cells, none declared |
| `max_standardized_bias` | 0.0752 | largest absolute primary bias in error SDs |
| `min_coverage` | 0.7606 | lowest measured primary coverage, reported only |
| `performance[cleverly-survival-ctmle/or15_qcorrect/risk_regimen[a1 @ t=2]]:standardized_bias` | -0.0187 | standardized bias of $F_1(2)$ at OR 15 |
| `performance[cleverly-survival-ctmle/or15_qcorrect/ate_regimen[a1 vs a0 @ t=2]]:standardized_bias` | -0.0169 | standardized bias of the risk difference at OR 15 |
| `summary[cleverly-survival-ctmle/or15_qcorrect/risk_regimen[a1 @ t=2]]:rmse` | 0.0224 | RMSE of $F_1(2)$ at OR 15 |
| `summary[cleverly-survival-ctmle/or15_qcorrect/risk_regimen[a1 @ t=2]]:coverage` | 0.9281 | plug-in coverage of $F_1(2)$ at OR 15, reported only |
| `margin:subject_failure_bound` | 0.0100 | largest share of subject fits a cell may lose, gate (c) |
| `margin:subject_failures_allowed` | 16 | lost subject fits that share allows at 1,600 replicates |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in error SDs |
| `margin:coverage_floor` | 0.9000 | coverage floor, not applied: every gated cell is point-only |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit. The study declares no calibration cell |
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

| limitation | what it means for use |
| --- | --- |
| Points only | The plug-in standard error ignores the selection and under-covers at OR 10 and 15. The fit withholds the interval ([uncertainty from model selection](../../roadmap.md#f18-selector-path-c-tmle-inference)) |
| No property cell | The study is not a validation row, and the validation grid does not list it |
| No cross-implementation evidence | No maintained package fits this construction. The references are this library's hazard `LTMLE` |
| The outcome model is correct in every gated cell | Under a misspecified outcome model the reported scenario-2 cells show a large bias |
| One law family, two time points | The readings hold for the declared laws, the main-term logistic candidates and the grid $\{1, 2\}$ |
| Light censoring | About 4.7% per interval, so the censoring selection is rarely exercised here. `tests/unit/test_survival_ctmle.py` holds its witness |

The plug-in standard error ignores treatment-model selection, so the fit withholds intervals.
The six in-sample cells included odds ratios of 1, 10 and 15, a second scenario and a
sample-size check at n = 2,000. The standardized bias of the risk of arm 1 and of the risk
difference reaches about 0.075 in absolute value over 1,600 draws each, and the RMSE of the
risk of arm 1 at OR 15 is 0.54 times that of hazard LTMLE with the full treatment model.

The laws of Stitelman and van der Laan (2010), Sections 12 to 14: five clipped correlated
normal covariates, a binary baseline treatment, light censoring (about 4.7% per interval), two
grid times and the risk at t = 2. The outcome model is a correct main-term GLM with
`hazard_pooling='pooled'` in every cell, and the candidates are the paper's main-term logistic
models. A misspecified outcome model is reported only: in scenario 2 the risk difference then
reads a standardized bias of -0.98 at OR 10. Another law, learner or n rests on the paper
alone. No maintained package fits this construction.

The cross-fitted check used two outer folds for the initial outcome fit at OR 10. The
standardized bias reads 0.047 for the risk of arm 1 and -0.009 for the risk difference over
1,600 draws.

## Reproduction

The [regeneration script](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/survival_ctmle/regenerate.py)
gives the run command, the run form and the red-cell readings declared before the run. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/survival_ctmle/manifest.json)
records the seeds, the margins, the estimator configuration, the source hashes and the result
hashes. The [run log](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/survival_ctmle/run.log)
records the commit, the clean tree and the wall time. The
[replicates](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/survival_ctmle/replicates.parquet)
carry every gated row, with both hazard `LTMLE` arms on each. The
[pilot](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/survival_ctmle_pilot.csv.gz)
holds the draws that set the budget.

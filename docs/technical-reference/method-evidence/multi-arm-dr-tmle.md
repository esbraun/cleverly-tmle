# Multi-arm point-treatment DR-TMLE

**Recorded before** X151's F5, the smaller sparse-arm leverage correction. A paired probe of two
draws of both versions moves the standard errors by less than 0.15 percent, and no passing verdict
turns red when the committed rows are rescaled by them, so the result stands.
The [recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). A paired probe of 300 committed draws of each cell
that the screen marked, at both versions, moves a cell's mean estimate by at most 0.001 standard
errors, one estimate by 0.03, and a cell's average standard error by at most 0.07 percent, and
changes the coverage of no interval; the committed rows, shifted by the probe's changes, keep every
verdict, so the result stands.

This study exercises the armwise multi-treatment extension implemented by `cleverly` and R
[`drtmle`](https://github.com/benkeser/drtmle) 1.1.2 at pinned commit `538a3a2`. The two
implementations receive identical samples, one exact five-fold assignment, and the same Python
out-of-fold initial outcome and treatment predictions. That isolates the reduced regressions,
corrections, targeting, and inference from nuisance-fit differences. `random_partition` draws that
assignment from the row count and the sample's seed, so it reads neither the arm labels nor the
outcome.

The binary-outcome law reports three arm means and ATE, risk-ratio, and odds-ratio contrasts
against the `high` reference arm. A separate fit-diagnostics artifact audits empirical scores
and solver status for every replication.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| three-arm binary-outcome law with shared cross-fitted nuisances | `ate[low vs high]` | difference in counterfactual means, low versus high | `cleverly` multi-arm DR-TMLE | -0.0026 to 0.0020 | 0.9563 | 1.0656 | pass |
| three-arm binary-outcome law with shared cross-fitted nuisances | `ate[low vs high]` | difference in counterfactual means, low versus high | R `drtmle` multi-arm extension | -0.0026 to 0.0020 | 0.9550 | 1.0636 | pass |
| three-arm binary-outcome law with shared cross-fitted nuisances | `ate[medium vs high]` | difference in counterfactual means, medium versus high | `cleverly` multi-arm DR-TMLE | -0.0030 to 0.0019 | 0.9550 | 1.0062 | pass |
| three-arm binary-outcome law with shared cross-fitted nuisances | `ate[medium vs high]` | difference in counterfactual means, medium versus high | R `drtmle` multi-arm extension | -0.0030 to 0.0018 | 0.9537 | 1.0038 | pass |
| three-arm binary-outcome law with shared cross-fitted nuisances | `ey[high]` | counterfactual mean under treatment arm 'high' | `cleverly` multi-arm DR-TMLE | -0.000878 to 0.0027 | 0.9537 | 1.0013 | pass |
| three-arm binary-outcome law with shared cross-fitted nuisances | `ey[high]` | counterfactual mean under treatment arm 'high' | R `drtmle` multi-arm extension | -0.000876 to 0.0027 | 0.9525 | 0.9989 | pass |
| three-arm binary-outcome law with shared cross-fitted nuisances | `ey[low]` | counterfactual mean under treatment arm 'low' | `cleverly` multi-arm DR-TMLE | -0.0011 to 0.0023 | 0.9613 | 1.0429 | pass |
| three-arm binary-outcome law with shared cross-fitted nuisances | `ey[low]` | counterfactual mean under treatment arm 'low' | R `drtmle` multi-arm extension | -0.0011 to 0.0023 | 0.9600 | 1.0421 | pass |
| three-arm binary-outcome law with shared cross-fitted nuisances | `ey[medium]` | counterfactual mean under treatment arm 'medium' | `cleverly` multi-arm DR-TMLE | -0.0014 to 0.0020 | 0.9625 | 1.0390 | pass |
| three-arm binary-outcome law with shared cross-fitted nuisances | `ey[medium]` | counterfactual mean under treatment arm 'medium' | R `drtmle` multi-arm extension | -0.0014 to 0.0020 | 0.9637 | 1.0367 | pass |
| three-arm binary-outcome law with shared cross-fitted nuisances | `or[low vs high]` | marginal odds ratio, low versus high, reported on the log scale | `cleverly` multi-arm DR-TMLE | -0.0099 to 0.0090 | 0.9550 | 1.0635 | pass |
| three-arm binary-outcome law with shared cross-fitted nuisances | `or[low vs high]` | marginal odds ratio, low versus high, reported on the log scale | R `drtmle` multi-arm extension | -0.0099 to 0.0090 | 0.9550 | 1.0615 | pass |
| three-arm binary-outcome law with shared cross-fitted nuisances | `or[medium vs high]` | marginal odds ratio, medium versus high, reported on the log scale | `cleverly` multi-arm DR-TMLE | -0.0111 to 0.0099 | 0.9550 | 1.0056 | pass |
| three-arm binary-outcome law with shared cross-fitted nuisances | `or[medium vs high]` | marginal odds ratio, medium versus high, reported on the log scale | R `drtmle` multi-arm extension | -0.0112 to 0.0099 | 0.9550 | 1.0032 | pass |
| three-arm binary-outcome law with shared cross-fitted nuisances | `rr[low vs high]` | marginal risk ratio, low versus high, reported on the log scale | `cleverly` multi-arm DR-TMLE | -0.0058 to 0.0048 | 0.9550 | 1.0533 | pass |
| three-arm binary-outcome law with shared cross-fitted nuisances | `rr[low vs high]` | marginal risk ratio, low versus high, reported on the log scale | R `drtmle` multi-arm extension | -0.0058 to 0.0048 | 0.9537 | 1.0512 | pass |
| three-arm binary-outcome law with shared cross-fitted nuisances | `rr[medium vs high]` | marginal risk ratio, medium versus high, reported on the log scale | `cleverly` multi-arm DR-TMLE | -0.0062 to 0.0042 | 0.9537 | 0.9983 | pass |
| three-arm binary-outcome law with shared cross-fitted nuisances | `rr[medium vs high]` | marginal risk ratio, medium versus high, reported on the log scale | R `drtmle` multi-arm extension | -0.0062 to 0.0042 | 0.9513 | 0.9959 | pass |
<!-- /generated -->

## Agreement with the canonical implementation

<!-- generated: agreement -->
Comparator-backed: a paired comparison with `drtmle-r-multi-arm` on the same samples. Each row reports estimate equivalence within the declared margin, the RMSE ratio and the coverage difference, and names its comparison kind.

| law | estimand | what was compared | paired difference | share of margin used | RMSE ratio bound | coverage difference | comparison kind | calibration resolution | result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| three-arm binary-outcome law with shared cross-fitted nuisances | `ate[low vs high]` | difference in counterfactual means, low versus high | 0.000004 | 0.0011 | 1.0005 | 0.0013 | matching implementation | 0.000526 vs 0.0500 | equivalent |
| three-arm binary-outcome law with shared cross-fitted nuisances | `ate[medium vs high]` | difference in counterfactual means, medium versus high | 0.000003 | 0.000783 | 1.0004 | 0.0012 | matching implementation | 0.000429 vs 0.0500 | equivalent |
| three-arm binary-outcome law with shared cross-fitted nuisances | `ey[high]` | counterfactual mean under treatment arm 'high' | -0.000002 | 0.000684 | 1.0001 | 0.0012 | matching implementation | 0.0024 vs 0.0500 | equivalent |
| three-arm binary-outcome law with shared cross-fitted nuisances | `ey[low]` | counterfactual mean under treatment arm 'low' | 0.000002 | 0.000761 | 1.0010 | 0.0013 | matching implementation | 0.000872 vs 0.0500 | equivalent |
| three-arm binary-outcome law with shared cross-fitted nuisances | `ey[medium]` | counterfactual mean under treatment arm 'medium' | 0.000001 | 0.000416 | 1.0007 | -0.0012 | matching implementation | 0.000511 vs 0.0500 | equivalent |
| three-arm binary-outcome law with shared cross-fitted nuisances | `or[low vs high]` | marginal odds ratio, low versus high, reported on the log scale | 0.000031 | 0.0012 | 1.0005 | 0 | matching implementation | 0.000515 vs 0.0500 | equivalent |
| three-arm binary-outcome law with shared cross-fitted nuisances | `or[medium vs high]` | marginal odds ratio, medium versus high, reported on the log scale | 0.000046 | 0.000879 | 1.0005 | 0 | matching implementation | 0.000424 vs 0.0500 | equivalent |
| three-arm binary-outcome law with shared cross-fitted nuisances | `rr[low vs high]` | marginal risk ratio, low versus high, reported on the log scale | 0.000012 | 0.0010 | 1.0004 | 0.0012 | matching implementation | 0.000420 vs 0.0500 | equivalent |
| three-arm binary-outcome law with shared cross-fitted nuisances | `rr[medium vs high]` | marginal risk ratio, medium versus high, reported on the log scale | 0.000012 | 0.000795 | 1.0004 | 0.0025 | matching implementation | 0.0052 vs 0.0500 | equivalent |
<!-- /generated -->

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `double_robust_contraction` | `both_wrong_n2000` | control | both nuisances are misspecified, at n = 2,000 | the exact coverage interval must fall below the floor, over the replications this rung declares its own verdict at | coverage 0.4833 to 0.5895, bias 0.0503 | pass |
| `double_robust_contraction` | `both_wrong_n4000` | control | both nuisances are misspecified, at n = 4,000 | the exact coverage interval must fall below the floor, over the replications this rung declares its own verdict at | coverage 0.2182 to 0.3123, bias 0.0487 | pass |
| `double_robust_contraction` | `both_wrong_n8000` | control | both nuisances are misspecified, at n = 8,000 | the exact coverage interval must fall below the floor, over the replications this rung declares its own verdict at | coverage 0.0260 to 0.0715, bias 0.0490 | pass |
| `double_robust_contraction` | `outcome_correct_n2000` | positive | only the outcome regression is correctly specified, at n = 2,000 | the exact coverage interval clears the declared floor, over the replications this rung declares its own verdict at | coverage 0.9224 to 0.9701, bias 0.0011 | pass |
| `double_robust_contraction` | `outcome_correct_n4000` | positive | only the outcome regression is correctly specified, at n = 4,000 | the exact coverage interval clears the declared floor, over the replications this rung declares its own verdict at | coverage 0.8988 to 0.9542, bias 0.000900 | **fail** |
| `double_robust_contraction` | `outcome_correct_n8000` | positive | only the outcome regression is correctly specified, at n = 8,000 | the exact coverage interval clears the declared floor, over the replications this rung declares its own verdict at | coverage 0.9184 to 0.9675, bias 0.0017 | pass |
| `double_robust_contraction` | `rate_both_wrong` | control | the same regression with both nuisances misspecified | slope interval must not establish contraction | slope -0.0022 to 0.0060 | pass |
| `double_robust_contraction` | `rate_outcome_correct` | positive | log absolute bias regressed on log n across three sizes, outcome regression correct, over every replication each rung ran | slope interval entirely below zero, so the bias contracts | slope -1.0718 to -0.6666 | pass |
| `double_robust_contraction` | `rate_treatment_correct` | positive | the same regression with only the treatment mechanism correct | slope interval entirely below zero, so the bias contracts | slope -1.0240 to -0.7408 | pass |
| `double_robust_contraction` | `treatment_correct_n2000` | positive | only the treatment mechanism is correctly specified, at n = 2,000 | the exact coverage interval clears the declared floor, over the replications this rung declares its own verdict at | coverage 0.9165 to 0.9662, bias 0.000585 | pass |
| `double_robust_contraction` | `treatment_correct_n4000` | positive | only the treatment mechanism is correctly specified, at n = 4,000 | the exact coverage interval clears the declared floor, over the replications this rung declares its own verdict at | coverage 0.9224 to 0.9701, bias -0.000437 | pass |
| `double_robust_contraction` | `treatment_correct_n8000` | positive | only the treatment mechanism is correctly specified, at n = 8,000 | the exact coverage interval clears the declared floor, over the replications this rung declares its own verdict at | coverage 0.9305 to 0.9752, bias 0.000830 | pass |
| `double_robustness` | `both_correct` | positive | both the outcome regression and the treatment mechanism are correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0052 to 0.0024, margin 0.0090, SE ratio 1.0684 | pass |
| `double_robustness` | `both_wrong` | control | both nuisances are misspecified | bias interval must fall entirely outside the margin, with the reported standard error still on the scale of the empirical spread | bias 0.0466 to 0.0544, margin 0.0092, SE ratio 1.0305 | pass |
| `double_robustness` | `outcome_correct` | positive | only the outcome regression is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.000511 to 0.0076, margin 0.0096, SE ratio 1.0019 | pass |
| `double_robustness` | `treatment_correct` | positive | only the treatment mechanism is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias 0.0015 to 0.0072, margin 0.0068, SE ratio 1.0022 | **fail** |
| `fold_policy` | `treatment_stratified` | diagnostic | each split is balanced on the treatment, which the package refuses | reported, not gated: the coverage interval and its paired difference from the unstratified arm are published and no margin is applied | coverage 0.9540 to 0.9654, paired coverage difference -0.0049 to 0.0041 | reported |
| `fold_policy` | `unstratified` | diagnostic | each split is drawn without reading the treatment or the outcome | reported, not gated: the coverage interval is published and no margin is applied | coverage 0.9544 to 0.9658 | reported |
| `interval_calibration` | `correctly_specified` | positive | both nuisances are correctly specified | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9321 to 0.9614, SE ratio 0.9281 to 1.0148 | **fail** |
| `root_n_and_efficiency` | `n_2000` | positive | bias, coverage and SE calibration at n = 2,000 | bias inside the margin, coverage clears the floor, SE ratio inside the sanity band | bias -0.000290, coverage 0.9340 to 0.9843, SE ratio 1.0034 | pass |
| `root_n_and_efficiency` | `n_500` | positive | bias, coverage and SE calibration at n = 500 | bias inside the margin, coverage clears the floor, SE ratio inside the band | bias -0.000902, coverage 0.8965 to 0.9627, SE ratio 1.0021 | **fail** |
| `root_n_and_efficiency` | `n_8000` | positive | bias, coverage and SE calibration at n = 8,000 | bias inside the margin, coverage clears the floor, SE ratio inside the sanity band | bias -0.000534, coverage 0.9212 to 0.9774, SE ratio 1.0460 | pass |
| `root_n_rate` | `empirical_sd` | positive | log empirical spread of the estimates regressed on log n across three sizes | slope interval inside the root-n band and excluding -1/4 | slope -0.5835 to -0.4823 | pass |
| `root_n_rate` | `reported_se` | positive | the same regression applied to the mean reported standard error | slope interval inside the root-n band and excluding -1/4 | slope -0.5218 to -0.5134 | pass |
<!-- /generated -->

## Measured values

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 800 | primary replications |
| `n` | 2000 | observations per primary replication |
| `independent_tests_total` | 18 | implementation-estimand truth tests |
| `independent_tests_passed` | 18 | truth tests passing |
| `paired_tests_total` | 9 | paired comparison tests |
| `paired_tests_passed` | 9 | paired tests passing |
| `property_cells_total` | 22 | repeated-sampling property cells |
| `property_cells_passed` | 18 | property cells passing |
| `property_cells_reported` | 2 | fold-policy rows reported rather than gated, and excluded from the two counts above |
| `score_audited_fits` | 800 | fits each side audits against the shared score bar |
| `subject_score_failures` | 2 | Cleverly fits that miss that bar |
| `reference_score_failures` | 4 | R `drtmle` fits that miss that bar |
| `properties[fold_policy/unstratified]:coverage` | 0.9604 | reported coverage of the split this row declares |
| `properties[fold_policy/treatment_stratified]:coverage` | 0.9600 | reported coverage of the treatment-stratified split |
| `properties[fold_policy/treatment_stratified]:coverage_gain_ci_lower` | -0.0049 | its paired 99% lower bound against the unstratified arm |
| `properties[fold_policy/treatment_stratified]:coverage_gain_ci_upper` | 0.0041 | its paired 99% upper bound against the unstratified arm |
| `properties[fold_policy/treatment_stratified]:replicates` | 8000 | paired replications behind that difference |
| `properties[root_n_and_efficiency/n_500]:replicates` | 400 | replications behind the gated n = 500 cell |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | nominal estimator size |
| `margin:nominal_coverage` | 0.9500 | nominal estimator coverage |
| `margin:bootstrap_replicates` | 10000 | resamples for bootstrap intervals |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin in empirical SDs |
| `margin:coverage_floor` | 0.9000 | lower coverage gate |
| `margin:over_coverage_ceiling` | 0.9900 | reported conservative-coverage ceiling |
| `margin:se_ratio_sanity_lower` | 0.8000 | lower SE-ratio screen |
| `margin:se_ratio_sanity_upper` | 1.2000 | upper SE-ratio screen |
| `margin:calibration_se_ratio_lower` | 0.9300 | lower calibration band |
| `margin:calibration_se_ratio_upper` | 1.0700 | upper calibration band |
| `margin:calibration_coverage_lower` | 0.9200 | lower calibration-coverage band |
| `margin:calibration_coverage_upper` | 0.9800 | upper calibration-coverage band |
| `margin:type_i_ceiling` | 0.1000 | largest supported type-I rate |
| `margin:paired_difference` | 0.1500 | paired similarity margin in empirical SDs |
| `margin:rmse_noninferiority` | 1.1000 | RMSE-ratio non-inferiority margin |
| `margin:coverage_noninferiority` | -0.0250 | coverage-difference non-inferiority margin |
| `margin:calibration_noninferiority` | 0.0500 | SE-calibration non-inferiority margin |
| `margin:minimum_power` | 0.8000 | lower power gate |
| `margin:root_n_slope` | -0.5000 | root-n contraction target |
| `margin:root_n_slope_lower` | -0.6250 | lower contraction band |
| `margin:root_n_slope_upper` | -0.3750 | upper contraction band |
| `margin:excluded_slope` | -0.2500 | slower rate the interval must exclude |
| `margin:union_model_se_lower` | 0.1000 | union-model SE-ratio screen, lower limit |
| `margin:union_model_se_upper` | 10 | union-model SE-ratio screen, upper limit |
| `margin:reference_failure_bound` | 0.0100 | the reference failed-fit bound of the committed run |
| `margin:reference_failures_allowed` | 8 | failed reference primary fits per cell that bound allows |
| `margin:subject_failure_bound` | 0.0100 | the `cleverly` failed-fit bound of the committed run |
| `margin:subject_failures_allowed` | 8 | failed `cleverly` primary fits per cell that bound allows |

## Limitations

This is a reporting study. A red scientific verdict publishes rather than prevents the record
from existing. The source theorem and the original R study are binary-treatment results. Both
packages expose a vector intervention API, and this row measures their armwise extension. It does
not claim a new multi-arm theorem. The [red-cell ledger](red-cells.md) lists each red cell of this
study with the roadmap ask that owns it.

<!-- generated: result -->
18 of 18 primary checks passed. 18 of 22 scored property checks passed both individually and within their family. 13 of 17 positive checks passed. 5 of 5 control checks passed. The other 2 rows are diagnostics without a verdict.

With only the treatment model correct, the pooled fit fails the bias check at n = 2,000.
The upper bias bound is 0.0072 (0.000413 above 0.0068).
Calibration fails. The lower SE-ratio bound is 0.9281 (0.0019 below 0.9300).
The check with only the outcome model correct at n = 4,000 fails with a lower coverage bound of 0.8988 (0.0012 below 0.9000).
The size check at n = 500 fails with a lower coverage bound of 0.8965 (0.0035 below 0.9000).
<!-- /generated -->

For the treatment-correct setting, compare the pooled fit with the shipped foldwise default
([`drtmle-foldwise`](dr-tmle-foldwise.md#theory-properties)), and its primary rows are in
[multi-arm DR-TMLE with fold-wise reduced regressions](multi-arm-dr-tmle-foldwise.md).

In this regime the outcome regression is misspecified and the treatment mechanism is correct.
RM18 read the level cell against the fully specified primary rows at the same size, under a rule
declared before the computation. That Welch interval runs 0.001160 to 0.008650 and excludes zero,
so the fixed-size reading is `finite-sample excess detected`. This comparison does not establish
asymptotic inconsistency or identify the cause of the difference.

The ladder's n = 2,000 rung is the other sample of the same regime, and it does not reproduce the
excess. Its difference from the primary rows runs -0.002581 to 0.004917, and the pooled comparison
covers zero. The overall evidence is inconclusive. These rows establish neither an added bias nor
its absence.
[What the one-sided reading found](https://github.com/esbraun/cleverly-tmle/blob/4ce96cda2bda93ba9233026977e3ff63ea3e0003/docs/roadmap.md#what-the-one-sided-reading-found) gives each interval.

No test pins this law as H1. In the `treatment_correct` regime the consistent nuisance is a correctly
specified multinomial GLM. Where the law is not H1, [the theorem](../dr-tmle/theorem.md#the-conditioning-terms-are-linear-in-one-error) predicts a conservative interval. The
measured SE ratios of 1.00 to 1.04 do not contradict it. No magnitude was computed for this
law. The coverage rule is a floor and the SE screen is wide, so no verdict here can detect a
conservative interval.

RM18 design SL ran the two outer rungs of each regime at 73,000 replications.
A declaration before the run fixed that budget and the reading rule.
[RM33](https://github.com/esbraun/cleverly-tmle/blob/4ce96cda2bda93ba9233026977e3ff63ea3e0003/docs/roadmap.md#rm33-reused-simulation-seeds) replaces collided sample seeds through audited targeted reruns.
The current artifacts retain every unaffected row and recompute the complete analysis.

The 99% interval of each fitted slope lies below zero, and both slope rows pass.
Over the 73,000 replications of each outer
rung, the bias interval of each one-correct regime excludes zero at n = 2,000 and at n = 8,000.
The declared reading of both slopes is therefore `contracts`.

The declaration did not name the budget of the n = 2,000 bias interval. RM18 first read it at the
600 replications of each rung's coverage verdict, and after review at the slope's own 73,000
rows. Over the first 600 rows, both intervals cover zero, and the reading would be `contracts at
the noise floor`. Both labels take the same route in the ledger.

The both-wrong control's slope interval covers zero, and the control passes. Each rung's coverage
verdict stays at 600 replications. A slope below zero shows the direction of the change, and it
does not identify the exponent. [What design SL found](https://github.com/esbraun/cleverly-tmle/blob/4ce96cda2bda93ba9233026977e3ff63ea3e0003/docs/roadmap.md#what-design-sl-found) gives each
original interval and what the readings do not show.
`tests/unit/test_rm18_slopes_reading.py` independently computes the current full-rung bias intervals and checks each reading.
The composite manifests separate inherited evidence from the replacement fits and complete analysis.

RM18 design BD re-read three of the four failures on fresh draws, under a declaration written
before its run: calibration, the n = 4,000 check with only the outcome model correct, and the
n = 500 check. The registered budgets of 400 to 1,600 draws leave each interval just across its
limit. Each re-read cell reads `resolved: truth satisfies the gate`. The re-read does not move a
verdict. Over 17,000 fresh replicates, the calibration cell's SE-ratio interval runs 0.9932 to 1.0217. Over
6,000 each, the n = 4,000 rung covers 0.9464 to 0.9605, and the `n_500` cell covers 0.9439 to
0.9584. The roadmap record,
[What design BD found](https://github.com/esbraun/cleverly-tmle/blob/985849c668a18cf800094714ddae3fea0675cb91/docs/roadmap.md#what-design-bd-found) at commit `985849c6`, gives every leg and what the re-read does not
show.
[`tests/diagnostics/rm18_boundary/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/rm18_boundary) holds the rows.

The `fold_policy` family compares two ways to draw folds: with and without balancing on the
treatment. It runs both on one binary law and on one set of draws. It reports and it does not
gate. Neither cell declares a margin, so the pass counts above leave both out.

The measured table above gives the paired coverage difference and its two endpoints. That
interval covers zero. The upper endpoint stays below the threshold the declared rule names. The
comparison detects no effect of the fold policy on coverage on this law at this size.

This reading has less room than its design asked for. The declaration budgeted 8,000 draws for a
99% half-width of 0.0046, which would resolve the 0.005 the rule names. The realized half-width
is 0.0051, because the two policies disagreed on more draws than the pilot predicted. The upper
endpoint clears 0.005 only because the point estimate fell below zero. So this reading rests on
where the difference landed, and not on the resolution the instrument achieved.
RM18 at commit `dea3297e` records the declared and realized numbers, in "What the two
readings found".

The diagnostic reads its own coverage over 8,000 draws. That coverage does not re-read the
`n_500` cell. The gated cell keeps its own 400-replication budget. RM18 at commit `dea3297e`
declares the rule this reading applies, in "The two readings, declared before they run".

Each side audits `score_audited_fits` fits against the shared empirical-score bar. Cleverly misses
it on `subject_score_failures` fits, and R `drtmle` misses it on `reference_score_failures`. The
propensity bound stays inactive throughout, and the subject fit is refused if it does not.

The row covers one binary-outcome law, one fold count, pooled reduced cross-fitting, univariate
reduction, ordinary GLM nuisance fits, and pointwise intervals. It excludes flexible learners,
practical-positivity stress, missing outcomes, weights, clusters, fold repeats, simultaneous
bands, and longitudinal treatment. The [default-band study](default-simultaneous-bands.md) measures the default band of this study's subject fit.

For the DR-TMLE medium-versus-high ATE the outcome-correct contraction check at n = 4,000 gave
a coverage interval of 0.8988 to 0.9542 and bias of 0.000900. With pooled reductions and a
correct treatment model the SE ratio was 1.0022.

With both nuisances correct the medium-versus-high ATE calibration intervals were 0.9321 to
0.9614 for coverage and 0.9281 to 1.0148 for the SE ratio. The separate `n_500` check gave an
SE ratio of 1.0021.

The red `treatment_correct` cell fits the pooled reduced regressions. The foldwise default
passes on its draws at n = 2,000 (drtmle-foldwise) and on the primary law and the
`outcome_correct` cell (multi-arm-drtmle-foldwise).

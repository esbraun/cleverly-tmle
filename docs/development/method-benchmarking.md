# Method benchmarking strategy

Method benchmarking has two complementary parts: bounded comparisons with an external R
implementation and independent statistical studies against properties implied by the derivation.
Neither replaces the package's exact-law, Gateaux, remainder, identity, and deliberate-mutation
checks. Use this strategy when adding or changing a method-level row in the
[implementation validation grid](../technical-reference/method-evidence/validation-grid.md).

## Begin with the scientific claim

Record the identified parameter, estimator construction, governing source, planned
compositions, and inference rule before choosing a comparator. Agreement with an R package is
acceptance evidence for the claims the comparison covers, as
[Theory and comparators](../architecture-invariants.md#theory-and-comparators) states.
A study that names a reference is comparator-backed: its page and its grid row carry that label,
and its `StudyRecord` declares a `comparison` kind. Agreement does not prove that the parameter, influence curve, or
theorem is correct.

Give materially different estimators separate evidence rows. Ordinary TMLE, stacked CV-TMLE,
fold-evaluated CV-TMLE, and fold-specific extensions may share a limit while differing in finite
samples; one method does not inherit another's parity or coverage claims.

## Reference implementation comparisons

- Pin the runtime base image and packages immutably. Record hashes for the Dockerfile, runner, and
  reference sources in the study manifest.
- Give both implementations the same realized datasets, covariates, contrasts, nuisance-model
  families, bounds, targeting controls, and interval scale. Declare any setting that cannot be
  matched and exclude only the affected comparison.
- Supply and assert the exact row-to-fold assignment for cross-fitted methods. A common seed or
  fold count is not enough when splitters or dependency versions differ.
- Preserve native inference scales, including log-scale risk-ratio and odds-ratio intervals.
- Record each fitting failure of either implementation, and account for it as
  [Comparator fitting failures](#comparator-fitting-failures) states. The run fails on a
  missing replication that has no record. Do not replace samples or summarize a shorter run
  than the one declared.
- Resume a reference phase that a killed worker or container stopped. The phase refits only the
  groups without a checkpoint, as the [testing strategy](testing-strategy.md#resume-a-study-run) describes.
- Retain paired replication-level estimates, standard errors, interval endpoints, truth,
  coverage, initial estimates where exposed, and pairing keys. Require a nonzero targeting
  witness so parity cannot be explained by both implementations returning their initial fits.

Test each implementation against known truth before comparing them. Use predeclared equivalence
and non-inferiority margins for the paired comparison rather than a null test of exact equality.

### Comparator fitting failures

The R harness (`tests/canonical/study_harness.R`) runs each comparator call inside
`study_stage`. An error in that call becomes a failure record, and the run continues. The
Python phase fits each `cleverly` replicate through `fit_replicates`
(`tests/studies/evidence/replication.py`), and a recordable error there also becomes a record.
The driver publishes both sides' records as `failures.csv` and the accounting as
`failure-accounting.csv`. Both files exist only when a fit failed.

| rule | statement |
| --- | --- |
| bound | `StudyRecord.failure_bound` declares a bound `b` in [0, 0.05] per implementation. A cell may lose `floor(b * R)` replicates. An undeclared implementation has bound 0. Every registered study declares 0.01 for each implementation, except the studies in `ZERO_BOUND_STUDIES` of `tests/unit/test_failure_accounting.py`, whose runs applied 0 and lost nothing. The value governs the study's next run |
| bound 0 | One failure makes the cell red. Diagnose the red cell, fix a genuine defect, and re-run under a fresh declaration. Otherwise report it |
| raising a bound | Declare a bound before the study runs under it. A study whose run has shown failures may not raise its bound. The driver refuses such a run before any fit (`failures.raised_after_failures`) |
| manifest and claims | A run writes `configuration.failure_bound`. The fast tier fails a stated key that differs from the record, and committed failures without the key. The claims quote `margin:<side>_failure_bound` from the manifest, so a page quotes the bound only after a run applied it |
| fallback fit | Do not replace a failed replicate by a fallback fit or a new sample |
| invalid result | A comparator row with a non-finite value, a non-positive standard error, an inverted interval, or a `covered` flag that disagrees with its interval becomes an `invalid_result` record |
| worst case | Each verdict leg must pass under its least favourable candidate fill of the lost values. The bias, coverage, and similarity candidates lie inside the surviving range. The RMSE and coverage-difference legs fill the reference at its best case: the estimate at the truth and the interval covering it. They fill the subject at its worst case: each lost estimate at the surviving estimate farthest from the truth, and each lost interval missing the truth. The calibration leg tries every pair of the two sides' candidate fills. The range is an assumption, and the accounting records it |
| enumeration | The SE-ratio and calibration candidates are a finite set: edge, mean, and root fills. They are not a proof that no other fill is less favourable |
| routes | A paired cell passes by equivalence or by superiority. A route survives when each of its legs passes its worst case. A `superior` cell that keeps only equivalence reads `equivalent`. A cell that keeps no route reads `unaccounted` |
| pairing | A paired cell drops the replicates that either side lost |
| witness | The accounting reports the subject's mean error on the replicates only the reference lost and on the shared ones. It reports the reference's mean error on the replicates only the subject lost and on the shared ones. The witness is descriptive. No gate reads it |
| hooks | A study hook must define `account_failures`, or its accounting row reads `failures not accountable`, which is red. A probe that refits a replication outside `study_stage` stops the run when that refit fails |
| calibration | A group that fails during memory calibration is skipped, and calibration takes the next group of its scenario. When 20 groups of one scenario fail, the run stops as systematic |
| recording off | `CLEVERLY_R_NO_RECORD=1` turns recording off. Every error in a stage then stops the run, as it did before this rule |
| subject failures | The Python phase records a `DataError`, a `LongitudinalError`, a `numpy.linalg.LinAlgError`, a `FloatingPointError`, a `ZeroDivisionError`, an `OverflowError`, and a plain `ValueError` or `RuntimeError` that `numpy`, `scipy`, `sklearn` or `statsmodels` raised (`cleverly.validation._failures`). Any other error stops the run. An error in the draw stops the run |
| subject rows | A subject row that breaks a row rule of the `invalid result` rule becomes an `invalid_result` record |
| side bounds | Each implementation's failures count against its own bound. A paired cell is red when either side exceeds its bound |
| paired input | A study whose reference input does not need the subject's fit still writes the sample of a replicate that the subject lost, so the reference fits it. A study whose reference input comes from the subject's fit writes no such sample. The driver then writes a `paired_input_missing` reference record, which counts against the subject's bound |
| Python checkpoints | Under the driver, each Python replicate runs in a worker and leaves a checkpoint. A killed worker costs the replicates in flight. Each one runs once more alone, and a second kill stops the run. A `MemoryError` in a worker's fit is a kill. A `MemoryError` elsewhere in the worker stops the run |
| zEpid | The zEpid runner records failures with a copy of the Python rule that adds `zepid` to the libraries. It runs in one container, so the driver's stored reference result is its resume |
| property phase | A recordable error in a property fit costs the cells that the fit writes one replicate each. See [Property fitting failures](#property-fitting-failures) |

The stage covers the comparator call only. These conditions stay fatal and stop the run:

- an error outside a stage, such as a data read or an output write,
- a `study_fatal_error`, such as a promoted warning,
- a C stack overflow,
- the first 20 groups, or Python replicates, of one cell all fail (a cell is one scenario, or the set of scenarios one key spans), and
- every group, or every Python replicate, of the run fails.

A memory-exhaustion error ends the worker as a kill. The same run then refits that group with
half the workers.
A failure message can carry a container path. The record keeps it as written.

### Property fitting failures

A property loop fits through `fit_properties` (`tests/studies/evidence/replication.py`). A loop
whose keys return row dictionaries can call `fit_property_rows` instead, which keeps the rows as
columns while the keys finish and returns the published frame. Use it for a study of millions of
rows, whose dictionaries would not fit in the driver's memory.

A recordable error in one fit costs the cells that the fit writes one replicate each. The run
continues. The driver opens `replication.recording()` around the property phase and publishes the
records. These files exist only when a property fit failed. A study with no failure publishes the
bytes it published before.

| file | content |
| --- | --- |
| `property-failures.csv` | one record for each failed fit, with the columns of `failures.csv`. The `scenarios` field lists the `property/cell` names that the fit writes |
| `property-failure-accounting.csv` | for each summary row that read a lost replicate: the bound, then one row for each declared clause. Each clause row gives the complete-case slack, the worst-case slack, the label, and the gate |
| `property-failure-witnesses.parquet` | the witness of each draw in each cell that lost a replicate |

`property_accounting` pickles its rows into each worker's payload. Rows larger than
`PARALLEL_ROW_BYTES` reach the workers by `fork` instead and share the driver's copy. Without
`fork`, the driver accounts them itself.

#### Record and stamp rules

| rule | statement |
| --- | --- |
| multi-cell key | One fit can write several cells. A lost fit costs every cell it writes one replicate. `cells_of` lists those cells. A fit whose rows differ from `cells_of` stops the run |
| `SUMMARY_ROWS` | A module whose `summarize_properties` first rescales its rows declares that function as `SUMMARY_ROWS`. The accounting's candidates then read the same scale, so a `k = 0` candidate equals the complete case. `ctmle_oat_per_arm_strata_missing_properties` puts a ratio cell's standard error on the scale of `psi` |
| `DERIVED_CELLS` | A module declares each base cell's derived controls (`shrunken_se_control`, `noise_control`). A record of the base names its controls, because they lose the same replicate |
| stamp | The driver is the only writer of `failed_replicates`. It sets each cell's count from the records. `reconcile` refuses a cell whose missing ids differ from its recorded ids |
| `require_accounted` | A cell may be short by exactly its stamped failures and must keep two replicates. Any other gap stops the summary |
| pairing | A paired statistic reads the replicates that both arms kept (`paired`). It refuses a misalignment that no stamp explains. The rule covers cross-key pairs, the selector arms, and `projection_sd_ratio` |
| derived noise | `calibration_controls` draws `noise_control` over the requested range and indexes the noise by replicate. A lost base replicate changes no other control row |
| verdict budget | `_at_verdict_budget` keeps the ids below the verdict budget. It never refills a lost id from a later one. It sets `failed_replicates` to the ids lost below the budget. A loss at a higher id shows on the slope row only |
| rate rows | `fitted_rate_row` stamps the sum of its rungs' failures |
| draw split | Each property loop draws its sample in `draw=`, outside the classifier. An error in the draw stops the run. `WORKER_EXCEPTIONS` in `tests/canonical/python_phase_identity.py` lists the modules whose worker source changed with the split |
| byte identity | `tests/canonical/python_phase_identity.py` runs the base and the head in one environment and compares their rows. It does not compare a rerun with the committed rows. Those carry float noise of 1e-16 to 3e-12 from the environment that wrote them, and a rerun of the base shows the same noise |
| no-draw loop | `repeated_crossfit_properties` passes no `draw=`. Its stability trial draws one sample before the loop, and each key only varies the fold seed. An error in that draw stops the run before any fit. `UNSPLIT_LOOPS` in `tests/unit/test_property_loops.py` pins this list |
| `known_mechanism` | A bootstrap that lost draws writes the side column `bootstrap_failed_draws`. The row check records that row as an `invalid_result`, and the published row writes 0. This extends the row rules of the `invalid result` rule |
| memory cap | `longitudinal_mtp` caps its workers for each size. The pool keeps at least two workers, so a size with a cap of 1 can run two fits. The driver retries a worker killed for memory alone |
| classifier | The classes and the stop conditions of the `subject failures` rule apply to the property phase |
| no collector | Outside the driver, a recorded property failure raises `RuntimeError`. Tests and diagnostics keep the all-fatal behavior |
| checkpoints | The property phase checkpoints each fit under `checkpoints/<implementation>/properties[/<name>]/`. A rerun refits only the unfinished fits |

#### The bound

| item | rule |
| --- | --- |
| declaration | Every property module declares `FAILURE_BOUND`. The value is 0.01 in every module except `snmm_near_floor_properties.py`, `snmm_clustered_thin_properties.py`, `clustered_arm_reference_properties.py`, `projection_thin_cells_properties.py`, `replicate_thin_projections_properties.py`, `cumulative_bound_omission_properties.py` and `msm_cumulative_bound_properties.py`, whose runs applied 0. The range is 0 to 0.05 |
| allowance | A cell may lose `floor(b * R)` replicates. The smallest committed cell (`R` = 400) allows 4. A contraction rung of 73,000 replicates allows 730 |
| gate | A cell above its allowance reads `bound exceeded` before any clause runs. A cell inside it reads `within bound` or `worst case fails`, by its clauses |
| declared before the run | The value governs a study's next property run. One committed property run lost replicates: `msm-cumulative-bound` lost 21 in two cells without a verdict, under a bound of 0. So the value rescues no committed result |
| raising | Raise the bound only while no committed run of the study shows a property failure. The driver refuses a property run whose `FAILURE_BOUND` exceeds the bound of a committed run that recorded failures (`property_failures.raised_after_failures`) |
| lowering | Lowering is allowed. It changes the `bound` and `allowed` columns, so the property phase reruns in the same change |
| manifest | A property run writes `configuration.property_failure_bound`. A `--skip-properties` run copies the committed manifest's key, or its absence. The fast tier fails a manifest whose key differs from the module, and failure files without the key |
| primary phase | Each implementation of each registered study declares 0.01 for its next run, except the studies in `ZERO_BOUND_STUDIES` of `tests/unit/test_failure_accounting.py`. No committed primary run lost a replicate, so the value moves no committed verdict. The primary bound has the same facts as the property bound (see the next table) |

The value 0.01 follows from these facts.

| fact | consequence |
| --- | --- |
| Seeds are deterministic, so a pathological replicate fails again on every rerun | At bound 0 the cell stays red. At 0.01 the worst case of the claim decides |
| At bound 0 the gate returns `bound exceeded` before it reads a clause | At 0.01 every declared clause can act in a real run |
| A lost fit is plausibly an extreme draw, so its estimate is the least likely to lie in the survivor range | For an unbounded statistic, the worst-case mean shift is about `b * sqrt(R) * range / sd` standard errors. This is about 1 at `R` = 400 and about 3 at `R` = 2,400. Large cells turn red through their clauses before they reach the allowance |
| A bounded statistic fills its full support | The range assumption does not apply to it |

The primary bound has two more facts.

| fact | consequence |
| --- | --- |
| The accounting only turns a cell red. A paired leg fills the reference at its best case and the subject at its worst case | A lost replicate on either side never rescues a verdict. At 0.01 the reference side's losses are judged by the same legs |
| No committed run has a `failures.csv` | No manifest needs the key, no claim artifact changes, and no study reruns for this declaration |

#### Accounting statistics

Each clause reads one statistic. Each statistic has a candidate set for the `k` lost values. A
cell is red when a clause that holds on the complete cases fails under one candidate. A
`support` clause fills a bounded variable over its full support and needs no assumption. A `range`
clause assumes that a lost value lies inside the survivor range and that the scale of the margin
stays at its complete-case value. Every bootstrap in a candidate uses the verdict's own seed, so
the case `k = 0` reproduces the complete case.

| statistic | verdicts it judges | candidate fills | tier | label |
| --- | --- | --- | --- | --- |
| S1 bias interval | equivalence, discrimination, and a fixed floor on the bias interval | errors at every vertex split between the survivor minimum and maximum, with the scale held. A sided clause holds on its declared side | exact | `range` |
| S2 coverage rate | coverage floors, bands, and ceilings | `covered = 1` for `j` of `k` lost values, for every `j` | exact | `support` |
| S3 rejection rate | type-I error, power, warning rate | `rejected = 1` for `j` of `k`, for every `j` | exact | `support` |
| S4 SE ratio, point | the SE sanity band | the SEs at the survivor extremes against the estimates at the survivor mean and at each vertex split | exact | `range` |
| S5 SE and efficiency ratio intervals | calibration bands and controls | the S4 set, through `ratio_intervals` | enumerated | `range` |
| S6 rate slope | root-n rate, contraction slopes | for each lost rung, every vertex split and one fill at the survivor mean, with exact pruning. For a bias slope, the fill nearest a zero mean replaces the survivor-mean fill | point exact, interval enumerated | `range` |
| S7 coverage gain | paired overfitting and clustered gain | a lost positive arm at `covered = 0`, a lost control arm at `covered = 1`, the surviving arms at their real values | exact | `support` |
| S9 paired spread ratio | randomizer projection, repeat stability | the numerator at each vertex split and the denominator at the survivor mean, or the reverse for a ratio that must stay at or above its boundary | point exact, interval enumerated | `range` |
| S10 extra column mean | a cap or a floor on a published column | the lost rows at the adverse support bound for a share, otherwise at the survivor maximum or minimum | exact | `support` for a share, else `range` |
| S10m, S10x median and largest gap | `ic_gap` caps at 2,000 (median) and 20,000 (every draw) in `mtp-density-tails` | lost gaps at the survivor maximum for a positive, at the survivor minimum for a control | exact | `range` |
| S10r ratio of median gaps | the `ic_gap` fall from 2,000 to 20,000 in `mtp-density-tails` | lost 20,000 gaps at the survivor maximum and lost 2,000 gaps at the survivor minimum for a positive, the reverse for a control | exact | `range` |
| S3c warned-draw count | the `cluster_warning` counts in `mtp-density-tails` | lost draws at the indicator that turns the verdict red: unwarned for a floor, warned for a ceiling, and the reverse for a control | exact | `support` |
| S12 paired displacement | the 16 necessity families | the attainable difference of the arm means, with `sd` of the left arm held | exact under the held scale | `range` |
| S13 RMSE ratio, point | selector necessity | the numerator errors at the farther survivor end, the denominator estimates at the truth | exact when the truth lies in the survivor range | `range` |
| S14 two-size absolute-bias bound | single robustness, sequential robustness | the larger size at every vertex split, the smaller size at equal fills | exact | `range` |
| S15 standardized-bias growth | `one_wrong_inference` rule G | every vertex split, the equal fills that maximize and minimize the ratio, and the fill nearest a zero mean | point exact, interval enumerated | `range` |

"Exact" means that the candidate set reaches the worst value over every completion that the
label allows. "Enumerated" means that the set is a finite list. The verdict's own bootstrap
evaluates it. The list does not prove that no other fill is worse.

#### Rule per family

A module declares its rules in `PROPERTY_RULES`, beside `summarize_properties`. A module rule
takes precedence over the shared `FAMILY_RULES` entry. The fast tier fails a verdict family that
resolves to no rule. The `group` of a rule names the cells that share a joint verdict: `row`,
`pair`, `label`, or `family`. A module declares its pairs and labels in `PROPERTY_GROUPS`. The
rule never infers a pair from a cell name.

| families | clauses | group |
| --- | --- | --- |
| `double_robustness`, `cde_robustness`, `mar_robustness`, `robustness_contract` | positive: S1 equivalent, S4 in the union band. control: S1 discriminated, S4 | `row` |
| `root_n_and_efficiency` | positive: S2 floor, S4 sanity, S1 equivalent. control: S2 resolve rule | `row` |
| `root_n_rate`, `double_robust_contraction` slopes | S6 slope inside the band, or the sign of the bias slope | `row` |
| `type_i_error`, `power`, `warning_rate` | S3, with the S2 floor for `type_i_error` | `row` |
| `interval_calibration` and its controls | S5 in the band, S2 in the band, S5 efficiency where a band is declared | `row` |
| `simultaneous_coverage` | S2 in the band, or at the ceiling for the control | `row` |
| `crossfit_overfitting`, `clustered_inference` | S5 and S2 on each cell, S7 gain on the pair | `pair` |
| `few_cluster_reference` | S1 equivalent, S2 floor, S5 ceiling | `row` |
| `few_cluster_candidate`, `few_cluster_candidate_pooled` | S7 gain on the candidate and reference pair. The pooled row recomputes its gain over the configuration's pairs it names, with the same S7 fill | `pair`, and `row` for the pooled row |
| the 16 displacement families | S1 on each cell, S12 minimum over the labels | `family` |
| `selector_necessity` | S1 on each arm, S13 maximum over the paths | `family` |
| `generated_design` | S5 and S2 on each cell, then every cell passes | `family`, or `label` in `ctmle_oat_per_arm` |
| `treatment_score_necessity`, `mechanism_term_necessity` | S5 on each cell, then every cell passes | `family` |
| `mechanism_requirement` | S1 on each cell, then every cell passes | `family` |
| `estimand_weighting` | S2 on each cell, then every cell passes | `family` |
| `known_mechanism_accuracy`, `ordinary_targeting`, `treatment_complete_case` | S1, S2, S4 as the verdict applies them | `row` |
| `bootstrap_coverage` | S2 floor | `row` |
| `randomizer_projection` | S1 on each arm, S9 on the pair of projections | `family` |
| `repeat_stability` | S9 on the three-draw ratio (positive rows) and on the second-draw ratio (control, upper endpoint at or above the boundary); the longitudinal study adds the one-draw spread-share floor (`STABILITY_SPREAD_FLOOR`) | `family`, or `label` in `longitudinal-repeated-crossfit` |
| `single_robustness` | S14 over the two sizes | `family` |
| `sequential_double_robustness` | S14 over the two sizes, with S1, S2, S4 on the both-correct pattern | `pair`, `row` |
| `clustered_calibration`, `weighted_calibration` | S5 and S2 in the band | `row` |
| `one_wrong_inference` | rules C, V and F with S1, S2, S4, S5, and rule G with S15 | `row` |
| `corrected_mar_inference`, `correction_necessity` initial score | S1 equivalent or beyond a floor, S2, S4 | `row` |

Three clauses are not accountable, because no sound candidate set exists. A lost replicate in
one of them turns the cell red at any bound, and the reason reads `failures not accountable`.
Diagnose the cell, fix the cause, and rerun.

| clause | reason |
| --- | --- |
| `natural_course_identity` and `static_reduction` | The clause is a supremum of a difference with a fixed tolerance. One lost value moves a supremum by an order-one amount. A range fill leaves it unchanged, so the leg would pass whenever the complete case passes. A wider fill fails every time |
| the closed-score clause of `correction_necessity` | The claim is that the fit's score closes. A recorded fit failure is a counterexample, and a range fill assumes it away. No range completion fails the clause, so the leg is vacuous |

Rows with no verdict (`fold_policy`, `cluster_aggregation_rule`, `in_sample_agreement`,
`variance_direction`, `one_wrong_reported`, `construction_diagnostic`, `sdr_tmle_agreement`,
`censoring_complete_case`, `in_sample_fit`, and the diagnostic rows of `few_cluster_reference` and
`single_robustness`) get no accounting row. The stamp is their record.

#### The informative-failure witness

Each module declares `PROPERTY_WITNESS`, a statistic of the draw that needs no fit. A lost
replicate's draw is regenerated from its deterministic seed. The accounting reports the statistic
and its quantile among the cell's survivors. The report is not a gate, because no validated
threshold exists. A draw that does not separate from the fit reports `nan` with the reason
`draw not separable`.

#### The property differential

A rule restates a verdict that the study's own `summarize_properties` computes. A rule that drops
a conjunct would let a lost replicate turn a cell green. Two checks guard the rules.

| check | where | content |
| --- | --- | --- |
| differential | the `property-differential` job of `.github/workflows/ci.yml`, from `tests/canonical/property_differential.py` | The job perturbs the property rows of every committed study. It also perturbs synthetic rows of the uncommitted modules and of `longitudinal_sdr_properties`. The committed `longitudinal-sdr` rows give no witness for one clause. It summarizes them with the study's own code. The declared rules must give the same `passed` and `property_passed` on every verdict row. The perturbations scale `std_error`, shift `estimate`, flip indicators, push a slope across zero, collapse one arm of a pair, apply a seeded affine map, and scale, shift or floor each extra column |
| clause binding | the same job | Each clause that a subject uses must decide a verdict alone under a perturbation of that subject. Many clauses read a threshold of their own module, so a witness in another study does not bind them. `tests/canonical/clause-bindings.csv` names one perturbation for each subject and clause. The search adds a two-point grid for a module's own band, and role-restricted and composed kinds, where the shared kinds bind nothing |
| binding reasons | the same job | A pair that its subject cannot decide alone has a row in `tests/canonical/clause-binding-reasons.csv`. The job verifies each reason. The reasons follow this table |
| no-loss candidates | the same job | At `k = 0`, each candidate of each clause of each subject must give the complete-case value and verdict (F18). This covers every statistic type |
| fast tier | `tests/unit/test_method_evidence.py` | The job's parametrization lists every committed study. Every verdict family resolves to a rule. A module that writes `passed` outside a shared function declares `PROPERTY_RULES`. Each shared rule reproduces the committed verdicts. The bound and the manifest key agree |

| reason | check | where it applies |
| --- | --- | --- |
| `fixed at size` | The S2 or S3 clause gives one verdict at every success count from 0 to `R` on each of its rows. No perturbation changes `R` | the root-n control's `coverage resolves` at `R` of 800 or more: the 99 per cent interval is narrower than the gap between the floor and nominal |
| `same module as: <subject>` | The other subject runs the same module and record, and its witness decides the pair | the committed and the synthetic rows of `longitudinal_sdr_properties` |
| `implied by: <clause>` | On every row, the other clause fails wherever this one fails. The check sweeps each role's mean error from -3 to 3 times, scales its spread, and reads every shared perturbation | `bias discriminated` under `alternative bias equivalent` in the two weighted studies and in `repeated_outcome_necessity` |
| `unmoved and bound by: <clause>` | No kind of the binding search changes the estimates of the cells the clause reads, and the named clause of the same family and threshold has a witness of the subject that decides it | the pooled G and T draws of `mtp-density-tails`: none warns, so every kind leaves them at the truth, and the eager-helper control binds the ceiling |
| `unperturbed input: <module>:<function>` | No kind of the job's differential (the shared, binding and extra-column kinds of the subject) changes the clause's reading on any row it applies to; the targeted and composed kinds stay with the binding search, and a witness it finds replaces the reason. The named function's rows make the clause pass on one and alone decide a failure on another, with the rule agreeing with the study on each | the refusal gate of `learned-rule-ovb-limits`: it reads the share of rows whose `refusal` text is set, over a row count, and no kind changes either |

A study with thousands of cells would cost more than the job's time limit, because every
extra-column kind of every cell summarizes every row. Its property module declares a subset
instead: `DIFFERENTIAL_BUDGET` caps each cell's replicates, and `differential_cells()` names the
`family/cell` cells to read, in whole groups of the module's rule.
`property_differential.declared_subset` applies it to committed and synthetic rows alike, and the
module's clause bindings are found on that subset. The two few-cluster floor modules declare 200
replicates on six groups and four groups. Measured on one core, the whole differential of each
takes 300 and 190 CPU-seconds.

The timed groups of the whole differential took about 81,000 CPU-seconds in December 2026, so it
does not run in the fast tier. The job splits it into parts of about 40 minutes on separate runners.

A pull request runs the subjects of the studies it changes, and a pull request that changes the
differential itself runs every subject. The daily `full` run on `main` runs every subject
([CI profiles](testing-strategy.md#ci-profiles-and-the-runner-budget)). To see what a branch would
run, use `python -m tests.canonical.property_differential --scope <merge base>`. Make the job a
required check. It always reports, and it fails when the selection fails.

### Choose the comparator before you write the runner

Search for every maintained implementation of the parameter. Record what you found. Record why
you rejected each candidate you did not use. A study that reports no comparator makes a claim
about the field, and a reader cannot check that claim unless the study names what it examined.
A study with no comparator is still eligible to register. It records the independent evidence
that replaces the comparison, as [Theory and comparators](../architecture-invariants.md#theory-and-comparators)
requires.

A comparator phase can finish after the method merges. The method merges when its Python phases
pass with their expected properties. Until the comparator results are registered, the evidence
page labels the evidence "comparator runs pending". A later change
registers the comparator results and fixes each defect that they show.

Prefer the implementation that the governing source publishes. That implementation reports the
influence curve the source derives. A separate package that reproduces the point estimate does
not have to report the same influence curve, and one such package does not.

Match the comparator's nuisance specification. Give both implementations the same regression
family over the same design. An asymmetric pair measures two model choices instead of two
targeting steps. The asymmetry then fails a calibration comparison for a reason that belongs to
neither estimator.

This survey covers the intervention family. Each verdict names the evidence behind it.

| candidate | parameter it reaches | verdict |
| --- | --- | --- |
| R `lmtp` 1.5.4 with R `ife` 0.2.3 | clustered point-treatment effects, clustered cross-fitted longitudinal regimen effects at equal cluster sizes, deterministic regimes, categorical longitudinal regimes, known stochastic regimes, modified treatment policies | Used by point and longitudinal studies. The adapters supply analytic density ratios and exact rowwise folds. The clustered study also supplies identifiers and forms contrasts from joint influence curves. Its longitudinal TMLE fits each fold's fluctuation on training rows, and `cleverly` fits one pooled fluctuation per node, so each cross-fitted longitudinal paired verdict compares two constructions under the registered margin. |
| R `npcausal` at `56a5ac1` | point-treatment effects, counterfactual densities, continuous-treatment curves, and incremental propensity-score interventions | Used by the incremental study, and `ctseff` by `dose-response-npcausal` on a linear curve, where its density-weighted target equals the Lebesgue one. Its public estimator list has no deterministic categorical longitudinal regimen. |
| R `stremr` | static, dynamic, and stochastic longitudinal regimes with categorical exposures | Not used for categorical parity. Its required long-form data introduces a second representation, while pinned `lmtp` accepts the study's node columns directly. |
| Poulos `multi-ltmle` companion | simulation code for longitudinal multi-valued treatment | Retained as supporting source provenance. It is a simulation repository, not a versioned package entry point for rowwise paired studies. |
| R `imtp` 0.1.0 at `d4b5204` | incremental odds curve | Rejected. Its influence curve omits that derivative, so it witnesses the point curve and cannot gate inference. |
| R `ltmle` 1.3-0 | deterministic point-treatment regimes | Available and not used. `abar` accepts a single treatment node, which `ltmle_regimen_adapter.R` already reaches at `horizon = 1`. One comparator per study is the framework limit today. |
| R `txshift` 0.4.0 | continuous shift interventions, two-phase sampling | Paired on `two-phase-tmle` (X7 study S3), reference-only, 1,200 draws per arm. Its own density routes are HAL or `sl3`, so the runner supplies the law's density, the sampling probability and the phase-one basis through its external routes and reads the first pass of its loop, whose later passes rescale the outcome fit by its own range. Per-draw agreement is the verdict. |
| R `tmle3` at `ed72f8a` | static and dynamic point-treatment regimes | Rejected for stochastic regimes. `Param_TSM` evaluates a counterfactual at one treatment value and does not integrate over a declared density. |

The point-treatment survival survey covers one baseline treatment and an event over visits.
It also covers the hazard-based and monotone curves of
[hazard-based survival targeting](../technical-reference/longitudinal-tmle.md#hazard-based-survival-targeting).
The study `point-survival-hazard` is registered and paired with `survtmle`.
The study `point-survival-curve-crossfit` is registered and has no comparator, because no
maintained package ships hazard targeting with cross-fitted nuisances.
The study `point-survival-curve` is registered and paired with `tmle3`.

| candidate | parameter it reaches | verdict |
| --- | --- | --- |
| R `survtmle` 1.1.1 | `method="mean"`: the iterated-mean TMLE of the cumulative incidence of Benkeser, Carone and Gilbert (2018), for two arms and competing causes | Used by `point-treatment-survival`. It is the governing source's own implementation. It refuses more than two arms and has no RMST, so those are property cells. The runner calls it once per arm (`trtOfInterest`), because its mean method weights every arm of a both-arm call by the first arm's censoring survival (`makeWideDataList.R`); the both-arm call is kept as a witness in `reference-witness.csv`. Its fluctuation fits one logistic coefficient on the clever covariate, and this package fluctuates each node's intercept |
| R `lmtp` 1.5.4 | survival with a baseline treatment, a known policy or a modified treatment policy | Used by `point-treatment-survival-policies` with K copied treatment columns and the identity policy after node 1. With `trt` of length one it evaluates every node's regression at the shifted treatment, which applies a policy that is not idempotent once per node, a different estimand |
| R `survtmle` 1.1.1, `method = "hazard"` | the per-horizon hazard TMLE of Moore and van der Laan (2009), for two arms and competing causes, one `t0` per call | Used by `point-survival-hazard`, on the image and runner of `point-treatment-survival` with `method=`. The runner passes `tol = 1/n` and `maxIter = 100`, with `gtol = 1e-3`. At the exported default `tol = 1/sqrt(n)`, the targeting loop does not run on these laws. A second call with `tol = Inf` gives the initial plug-in, because the targeting loop does not run. The runner counts each "Fluctuation convergence failure" warning, and it reads convergence as `all(abs(meanIC) <= tol)`. The declared unmatched settings are the cause-at-a-time fluctuation, `gtol`, the bound machinery and the stopping rule |
| R `tmle3` at `ed72f8a` | `tmle_survival`: a one-step whole-curve hazard fluctuation on `k_grid <- 1:max(T_tilde)`, binary treatment, one arm per spec | Used by `point-survival-curve`, in a new image that pins glmnet by version. The existing `tmle3` image stays unchanged, because another study gates its hash. A runner-side subclass repairs two R defects of the l2 updater and changes nothing else. `if (fit_lambda == 1)` tests a vector of length 100, and the retry assigns `lambda_min_ratio` but passes `lambda.min.ratio`. `tmle3` itself is not patched. A replicate with an unsolved score and no nonzero step fails the run. The runner asserts that the grid is the `cleverly` grid |
| MOSS 1.2.0 at `1e7793ac` | `MOSS_hazard`: one-step whole-curve hazard targeting | Not paired. `R/survival_curve.R` stores $P(T \ge t)$, and `one_t(k)` in `R/eic.R` divides `S[,k]` by `S[,t]` for `t in 1:k`. That covariate is off by the factor $1 - \lambda_t$ and adds a nonzero $t = k$ term. Mutation M2 of `tests/unit/test_hazard_survival_mutations.py` divides by the survival one node early, and it breaks the estimate and the influence curve |
| R `lmtp` 1.5.4 | `lmtp_survival` with `isotonic_projection`: `isotone::gpava` with unit weights over every grid time, and each influence function kept | Transcribed, not paired. `test_e9_the_projection_is_pava_and_lmtps_transcription` applies the same arithmetic over all grid times. `cleverly` projects over the reported horizons |
| `concrete` | continuous-time survival | Not used. It belongs to [X6](../roadmap.md#x6-continuous-time-survival-and-competing-risks) |
| R `ltmle` 1.3-0 | a point treatment with survival nodes | Not used. It adds no witness that `survtmle` does not, for one comparator per study |

The cluster survey records how each pinned comparator aggregates a clustered curve. At unequal
cluster sizes the cluster sum is the delta-method variance of the row mean, and the cluster mean
is a different variance ([references](../references.md#grouped-folds-and-clustered-cross-fitting)
gives the source locators).

| candidate | aggregation | verdict |
| --- | --- | --- |
| R `ltmle` 1.3-0 | the cluster sum, $t$ with $J-1$ degrees of freedom below 100 clusters | Used by `clustered-few-cluster-tmle` in sample. Its point and standard error pair with this package. Its interval uses $J-1$ degrees of freedom and this package uses $J-2$, a declared difference |
| R `tmle` 2.1.1 | the cluster mean, normal reference | Not used at unequal sizes. Its variance is a different quantity there |
| R `tmle3` at `ed72f8a` | the cluster mean, normal reference | Not used at unequal sizes, for the same reason |
| R `lmtp` 1.5.4 with R `ife` 0.2.3 | the cluster mean, normal reference | Used by `clustered-tmle` at equal sizes only, where the two aggregations agree |
| R `drtmle` 1.1.2 at `538a3a2` | no cluster argument | Not applicable |

The missing-outcome survey is separate because the response mechanism changes the observed-data
likelihood and the comparator boundary.

| candidate | parameter it reaches | verdict |
| --- | --- | --- |
| R `tmle` 2.1.1 | ordinary point-treatment TMLE with MAR outcomes | Used for the observational arm-indexed row. It accepts separate treatment and response nuisance predictions and reports arm means and their contrast. |
| R `tmle` 2.1.1 population-mean path | missing-outcome natural-course mean | Used for the stacked natural-course row, conditional on supplied stitched outcome and response predictions. Used for both laws of the ordinary natural-course row, conditional on the supplied in-sample predictions. A continuous fit plants the two `q_bounds` on two `Delta = 0` rows, and a committed probe checks that workaround on every continuous replication. Neither row compares nuisance training, and the stacked row does not compare fold generation. |
| R `tmle` 2.1.1 two-arm and population-mean paths | stacked arm-indexed missing-outcome means and contrasts | Used for the stacked arm-indexed row, conditional on supplied stitched outcome, treatment, and response predictions. L1 and L2 use the two-arm path. L3 and L4 run the population-mean path once for each arm, and the runner builds the joint covariance from the per-arm curves. A continuous fit plants the two `q_bounds` on two `Delta = 0` rows, because R takes the scale from every non-`NA` outcome, and a committed probe checks that workaround. |
| R `drtmle` 1.1.2 at `538a3a2` | corrected randomized point-treatment means with missing outcomes | Used only in the both-correct limit. Its `gn` is the joint treatment-response mechanism, so it cannot witness `cleverly`'s separate five-reduction cycle or either component-specific drift direction. |

The fixed-weight survey is separate because observation weights change the target law and every
estimation stage.

| candidate | weighted construction it reaches | verdict |
| --- | --- | --- |
| R `tmle` 2.1.1 | ordinary point-treatment TMLE through `obsWeights=` | Used by both weighted point-treatment rows. The fixed-nuisance runner supplies the same weights and exact predictions to both implementations. The learned-nuisance runner fits matching weighted main-effects Gaussian and binomial GLMs. In the fixed-nuisance row, R `tmle` reports a marginal log-odds-ratio standard error below the exact bound. That comparison therefore witnesses the point estimate rather than the inference. The learned-nuisance row reports two arm means and their difference, and no ratio. |
| R `ltmle` 1.3-0 | ordinary weighted longitudinal TMLE through `observation.weights=` | Used by the registered ordinary weighted longitudinal reporting study. Its sequential data layout adds no witness to the point-treatment row. |
| R `lmtp` 1.5.4 | cross-fitted weighted longitudinal TMLE through `weights` | Used by the registered cross-fitted weighted longitudinal reporting study. It is not ordinary point-treatment TMLE. |

The cross-fitting survey is separate because the question is how an implementation aggregates over
folds, not which parameter it reaches. Every candidate below describes itself as cross-fitted or
cross-validated, and the candidates do not agree on what that means. Read the aggregation line in
the source before you accept one.

| candidate | how it aggregates over folds | verdict |
| --- | --- | --- |
| R `tmle3` at `ed72f8a` | stacks the validation rows, targets once, and evaluates on the whole sample | Used by the stacked CV-TMLE row. It is not the fold-evaluated construction. |
| R `tmle` 2.1.1 population-mean path | accepts stitched out-of-fold outcome and response predictions, targets once, and evaluates on the whole sample | Used by the stacked missing-outcome natural-course row and, once for each arm, by the stacked arm-indexed row. Each comparison is conditional on the supplied predictions. |
| R `drtmle` 1.1.2 | pools the out-of-fold predictions and forms one estimate on the whole sample | Rejected for the fold-evaluated row. |
| R `lmtp` 1.5.4 | takes `weighted.mean` of the pooled shifted regression column. Its TMLE fits each fold's fluctuation on that fold's training rows. After upstream commit `9996b04`, it fits the fluctuation on validation rows. Neither version fits the pooled fluctuation of Section 5.2 of Díaz, Williams, Hoffman and Schenck (2023) | Rejected for the fold-evaluated row. Used elsewhere for its intervention family. |
| R `medoutcon` at `307b576` | binds the per-fold results, then targets over the pooled validation rows. Each contrast $(a', a^*)$ is a separate call with its own folds (`R/medoutcon.R:202-260`) | Rejected for the fold-evaluated row: its estimand is a mediation effect, and its aggregation is pooled. It is the comparator of the [`mediation-static` study](../technical-reference/method-evidence/mediation-effects.md). [Mediation effects](../technical-reference/mediation.md#differences-from-medoutcon-and-medshift) lists its documented differences |
| R `medshift` at `0ae0572` | its one-step estimator stacks each fold's out-of-fold influence-function values and takes their mean over all rows (`R/estim_onestep.R:83-94`); its `"tmle"` option runs through `tmle3` | Rejected for the fold-evaluated row: its estimand is an incremental mediation effect without an intermediate confounder, and its aggregation is pooled. It is the declared comparator of the [`mediation-incremental` study](../technical-reference/method-evidence/incremental-mediation-effects.md) for that effect, whose runs are pending. Its sign, natural course minus intervention, is the negative of `cleverly`'s |
| R `npcausal` at `56a5ac1` | averages the influence-function values over all rows | Rejected. It is a one-step AIPW estimator, and its aggregation is pooled. |
| Julia `TMLE.jl` v0.20.4 | takes the mean of the counterfactual aggregate over all rows, after one fluctuation | Rejected for the fold-evaluated row. The multi-arm selector survey below also rejects it as a canonical comparator. |
| Python `zEpid` 0.9.1 at [`16a0f96`](https://github.com/pzivich/zEpid/blob/16a0f96f8b2c65df8715085801f21757d1478e1e/zepid/causal/doublyrobust/crossfit.py#L976-L1048) | `SingleCrossfitTMLE` targets separately by validation split, then takes the mean over the stacked targeted rows, which size-weights the folds. It uses a within-fold sample variance with `ddof=1`; `cleverly` uses an equal $1/V$ fold average and the raw influence-curve second moment instead | Used by the fold-targeted CV-TMLE row at two equal folds and one partition. The two point-estimate weightings coincide only at these equal sizes. At two folds, each nuisance training split is the complete validation-fold complement. It also corroborates repeated-report aggregation, but it does not compare with the stacked pooled update. |
| R `Crossfit` at `momenulhaque/Crossfit` | takes the median of the split estimates under a double cross-fit | Rejected. Double cross-fitting fits each nuisance on a separate split, which is a different estimator. |
| Chernozhukov et al. (2018), Definition 3.3 and equation (3.14) | explicitly define median aggregation for fixed repeated partitions with within-partition variance plus squared split displacement | Governing source for the median reporting rule and fixed-repeat first-order validity. It does not make the DML score a TMLE or establish full-method numerical parity. |
| current R and Python `DoubleML` | uses median aggregation with a between-partition dispersion adjustment | Further corroboration for the reporting rule, but rejected as a comparator because it is DML rather than a targeted estimator and does not expose `cleverly`'s stacked update. |

The multi-arm collaborative survey is separate because the selector, not the parameter, is what a
comparator has to reach.

| candidate | selector it reaches | verdict |
| --- | --- | --- |
| R `ctmle` 0.1.2 | greedy and pre-ordered selectors for a binary treatment | Rejected. `ctmleDiscrete` and `ctmleGeneral` both document the treatment as a binary indicator. |
| R `ctmle` 0.1.2 through `ctmleGeneral`, one arm against the rest | greedy and pre-ordered selectors on `1{A = a}` | Rejected, and not because the parameter differs. An arm mean under the indicator is the same parameter. Per-arm selection is a different mechanism from this package's joint multiclass selection, and the return value carries no influence curve, so a contrast would have no covariance. |
| archived R `ctmle3` at `a4ea77b` | the outcome-adaptive treatment model | Used by the outcome-adaptive rows. It ships no greedy, ordered, or discrete selector. |
| R `ctmle` 0.1.2 through `ctmleGlmnet` and `build_gn_seq` with `ctmleGeneral` | the binary lasso path and the declared candidate sequence | Used by the replay gates and the descriptive paired rows of the binary `canonical-ctmle-sequences` study, and by the fixture in `tests/canonical/ctmle_sequence_witness/`. The multinomial lasso has no comparator. `ctmletype = 3` is the C-TMLE0 comparator of the `ctmle-derivative` study and of the fixture in `tests/canonical/ctmle_derivative_witness/`. |
| Julia [`TMLE.jl` v0.20.4](https://doi.org/10.21105/joss.08446) | componentwise `GreedyStrategy` and dynamic `AdaptiveCorrelationStrategy` paths | Rejected as a canonical comparator and not planned as a roadmap priority. Its [`JointEstimand` method](https://github.com/TARGENE/TMLE.jl/blob/dacc908df9addb174e24d4a7ec61a9a26ad46914/src/estimators.jl#L294-L306) fits each requested component separately. The [adaptive strategy](https://github.com/TARGENE/TMLE.jl/blob/dacc908df9addb174e24d4a7ec61a9a26ad46914/src/counterfactual_mean_based/covariate_based_strategies.jl#L46-L92) reorders covariates from the latest targeted residual. That differs from the fixed published preorder that `cleverly` uses. It has no native ratio target, so ratios require composition across separately selected components. The survey found no published multi-arm selector-aware theorem for either construction. The v0.20.4 [candidate fluctuation](https://github.com/TARGENE/TMLE.jl/blob/dacc908df9addb174e24d4a7ec61a9a26ad46914/src/counterfactual_mean_based/collaborative_template.jl#L195-L220) receives the complete data. Its [held-out loss](https://github.com/TARGENE/TMLE.jl/blob/dacc908df9addb174e24d4a7ec61a9a26ad46914/src/counterfactual_mean_based/collaborative_template.jl#L290-L314) is evaluated afterward, so the implementation is not suitable for a numerical comparison without a fold audit. |

The EP learner survey covers the debiased sieve learner of the CATE and of the log CRR. No
candidate computes the same estimator from the same nuisances, so the comparison it supports is a
comparison artifact, `tests/studies/ep_hte3.py`, and not a registered comparator.

| candidate | parameter it reaches | verdict |
| --- | --- | --- |
| R `hte3` at `eac64673` | `Lrnr_cate_EP` and `Lrnr_crr_EP`: the EP learner of the CATE and of the log CRR, by the authors of the governing source | Used by the comparison artifact, with this package's outcome regressions and propensity as known nuisances. The run at 100 replicates per cell reads non-inferior and similar in all 14 cells at $\log 1.25$, and both mutation controls fail ([CATE](../technical-reference/method-evidence/ep-cate.md#comparison-with-hte3), [log CRR](../technical-reference/method-evidence/ep-crr.md#comparison-with-hte3)). hte3 truncates the propensity again by its adaptive rule and debiases by a ridge fit of its own, so it is a different estimator of the same curve. A runner-local final stage fits the pseudo-outcome on hte3's cosine sieve without patching hte3 |
| Python `econml` `DRLearner` | the DR-learner CATE: a regression of the AIPW pseudo-outcome | Rejected. It has no sieve debiasing step and no log-CRR learner, so it reaches neither EP estimator |
| R `grf` `causal_forest` | the CATE by a local moment equation in a forest | Rejected. It is a different estimator with forest nuisances, and it has no log-CRR target |

### Multi-arm selector recommendation

Keep the shipped joint selector. Do not replace it with the componentwise `TMLE.jl` path.
The library review records the alternative and its limitations; implementing it is not a current
priority and it is not tracked on the roadmap.

[van der Laan and Gruber (2010)](https://doi.org/10.2202/1557-4679.1181) derive greedy
collaborative selection for one target parameter. [Ju et al.
(2019)](https://doi.org/10.1177/0962280217729845) develop the scalable pre-ordered approach.
Neither paper supplies a theorem for separately selected multi-arm components and their contrast
covariance. The [`TMLE.jl` JOSS paper](https://doi.org/10.21105/joss.08446) documents the software,
but it does not add that theorem.

Two limits of the framework shape these tables. A study record names one `reference`, so a second
comparator needs a second registered study. A comparator that fits its own nuisances also fixes
the specification the subject must match.

## Independent statistical evidence

Each property cell declares an exact-truth law, fixed estimator configuration, replication budget,
margin, and seed rule before the full run. Size the budget against the binding confidence bound,
not the most favorable point estimate.

Primary replications use the study record's `replicate_seed`; property cells use fixed shared
seeds so methods see identical draws and paired controls merge by replication index. Resampling
uses independently labelled `stream_seed` streams rather than adjacent integer offsets.

Use interval-shaped verdicts: bias intervals must fit inside a practical equivalence margin,
coverage lower bounds must clear a validity floor, and one-sided type-I bounds must rule out
material over-rejection. Positive claims need a control that makes the same instrument fail:

- double robustness includes a both-wrong nuisance control;
- type-I error includes a nonzero-effect power control;
- coverage or standard-error calibration includes deliberately invalid inference; and
- convergence uses at least three sample sizes and excludes a predeclared slower rate.

Repeated-sampling, large-sample, and flexible-learner claims belong in a registered study and its
committed artifacts. Documentation examples never count as statistical evidence.

### A truth that varies by replication

Set `truth_varies_by_replicate=True` on a `StudyRecord` when the target is a data-adaptive
parameter. The value of the rules that each training fold learns is an example: each replication
has its own truth. The spread of the estimate then differs from the spread of the error, so every
statistic must read the error. The flag defaults to `False`. Every other record keeps its
arithmetic byte for byte, because subtracting a constant truth moves the last bits.

| statistic | a record with one truth | a record that sets the flag |
| --- | --- | --- |
| schema check of the truth | constant within `TRUTH_TOLERANCE` | finite on every row. `covered` is checked against the row's own truth |
| inference scale | any declared scale | the level scale only |
| bias, its interval, and the standardized bias | the mean estimate minus the truth, over the SD of the estimate | the mean error, over the SD of the error |
| empirical SE, RMSE, SE ratio and its bootstrap | from the estimates | from the errors. The bootstrap resamples the error and the SE together |
| the empirical efficiency ratio and the root-n `spread` slope | the SD of the estimate | the SD of the error |
| paired displacement | on the estimates | on the errors. Each arm subtracts its own truth |
| `summary.csv` and `properties.csv` | `truth` | `truth` holds the mean truth, beside `truth_min` and `truth_max` |

Such a record cannot declare a reference, because the paired comparison reads one truth per cell.
`tests/unit/test_per_replicate_truth.py` holds the witnesses. The learned-rule studies set the
flag.

## Registration and acceptance

Register the scenarios, estimands, sample size, replication count, margins, runner and property
modules, expected cells, artifact directory, document anchor, and every result-determining module.
A study without an external comparator records a valid empty equivalence artifact rather than a
surrogate reference.

The manifest must record a hash under `study_module_sha256` for every study-specific module. List
each one in the `StudyRecord` `modules` field, which supplies that list.
`tests/unit/test_study_provenance.py` checks the manifest against the rule below.

| rule | detail |
| --- | --- |
| which modules count | every `tests` module that the runner module or the properties module imports, directly or transitively within `tests/` |
| which imports count | every import in a file, including an import inside a function and a relative import. The test reads imports with `ast` and imports no study module |
| what is excluded | the shared framework under `tests/studies/evidence/` and `tests/parallel.py`. The walk does not follow imports inside them. Some framework modules feed results, for example `pairing.py`, but the rule still excludes them. A package `__init__.py` is never required |
| older gaps | `KNOWN_GAPS` in the test file lists them. The test fails when a listed gap is repaired but still listed, so the list can only shrink |
| gaps from a result-neutral refactor | the table with the `study`, `source`, and `judgement` columns in `provenance-revisions.md` declares them. The test fails when a declared module is no longer a gap |

The test names both routes when it finds a new gap. Choose the route by the kind of change.

| change | action |
| --- | --- |
| result-determining, with a [reason to rerun](#when-a-study-reruns) | Add the module to the `StudyRecord` `modules` field and regenerate the study. The manifest list must equal the `modules` field, so name the module in both |
| result-determining, but the study stands | Declare the study slug and the module path in `provenance-revisions.md`, with a judgement that names the study's row in [`tests/canonical/recorded-before.md`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md). Do not add a hash, because the new bytes never ran |
| result-neutral, for example a helper moved into a new module | Declare the study slug and the module path in [`tests/canonical/provenance-revisions.md`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/provenance-revisions.md). Do not add a hash, because the new bytes never ran |

A gap leaves `KNOWN_GAPS` in one of two ways. Regenerate the study, or record the hash of a file
that git shows unchanged since the run and declare it in the same ledger. A declared gap leaves
the ledger when you regenerate the study.

Set `publication_policy="reporting"` when a red scientific result is part of the declared
evidence. This policy writes failed statistical verdicts. It does not permit an unrecorded missing
replication, invalid schemas, non-finite estimates, or incomplete provenance. Existing studies use
`publication_policy="gated"` unless they declare otherwise.

Published studies retain `replicates.parquet`, `property-replicates.parquet`, `summary.csv`,
`performance-tests.csv`, `equivalence.csv`, `properties.csv`, and a provenance- and hash-complete
`manifest.json`. A run with a recorded comparator failure also retains `failures.csv` and
`failure-accounting.csv`. A run with a recorded property failure also retains
`property-failures.csv`, `property-failure-accounting.csv`, and `property-failure-witnesses.parquet`.
Run a disposable smoke study first, then the declared study without permitting
failed replications. The [red cells](#red-cells) section states what may change after a result.

The three row files are Parquet files. Write them with `write_rows` and read them with
`read_rows`, both in `tests/studies/evidence/manifest.py`. The function `csv_text` returns the
canonical CSV text of a row file.

A frame of more than `SPOOL_CELLS` cells is written through its CSV text on disk, with the same
bytes. The driver spools the property rows before their summary and writes the Parquet file after
it, so the frame and the table are never in memory together.

A compact file still larger than `PART_BYTES` is published as numbered parts instead, such as
`property-replicates.part-001.parquet`. Each part holds whole `(property, cell)` runs in the
published order, and the manifest hashes each part. `read_rows` reads the parts as one file.
Code that opens a row file without `read_rows` goes through `row_parts`, `row_file_exists`,
`row_schema` or `row_count`. A fast-tier check that reads a few columns of a large study calls
`read_row_columns`, which holds each text column as codes.

The footer of a Parquet file names the `pyarrow` version that wrote it. Write row files with the `pyarrow` version that `uv.lock` pins. To tell whether a row file moved, compare its `csv_text` and not its bytes.

A regeneration owns its declared core budget. Do not run the Python and R full-core phases concurrently. Do not run the fast tests
beside a study regeneration. Documentation quotes measured values through
`tests/studies/evidence/claims.py` so tests can check them against the artifacts.

Every evidence row states what it does not cover, including relevant outcome and treatment types,
missingness, weights, clusters, fold repeats, learner class, truncation, interval type, and
unsupported estimands. Validate changes with the complete fast suite, and rerun the registered
studies the change gives a reason to rerun ([When a study reruns](#when-a-study-reruns)). Record each
rerun study, its reason and its regeneration command in the pull request.

### Run and read a study

For a new study, freeze the ordered fit keys and their outputs in
`tests.studies.evidence.shards.Plan` before drawing. Derive both shard selectors from
`keys` and `checkpoints`. Use the same runner for a pilot, audit or replay with one shard.
Keep the registered regeneration driver, run guard, retries, witnesses, references and
publication checks. Move an existing study at its next substantive edit and compare its
rows and decisions byte for byte.

List the allowed machine types in the declaration's `machines` field. They stay outside
the plan digest. Different shards can use different types. Give each shard one writer
and private scratch. For a declared run, set `CLEVERLY_MACHINE_TYPE` to the provisioned
type. Each shard keeps the type recorded on its first run.

Call `run` with time left for admitted work to finish, checks, export and shutdown.
The deadline stops admissions. A paused shard can resume under the same declaration.

For periodic exports, run for part of the available time. Wait for `run` to return,
call `snapshot`, then run again. After a crash,
stop any surviving workers first. The snapshot takes the shard lock and counts interrupted
fits before copying the verified files.

After a machine loss, stop the old workers and use `restore` on the shard's original
machine type in an absent directory. Resume any partial shard. Calling `run` on a sealed
shard verifies it without adding an attempt. Keep the attempt history private.

Only `merge` of a complete set of sealed shards can supply results, in the original
order. It can run on another machine type and still checks the commit, versions and
inputs. It checks each failure's attempt against the recorded kill count. The reader
accepts any positive integer attempt unless the fit request declares an exact one.

Use `reading.read` before summarizing. Check every expected output against the original
rows and expanded failure records. A missing key or an invalid observation stops the
reading. With `refuse`, any recorded loss stops publication. With `account`, declare
how every statistic treats losses and retain the original failure bounds and witnesses.
Neither choice permits a failed cell to disappear.

Declare the population, event, status, withholding sentinel, decision and thresholds
for each gate. Coverage and rejection indicators must be booleans or real numeric zeros
and ones. Validate the applicable limits and comparison on the declared scale. Record
a hidden interval's reference limits and `would_cover` separately from delivered coverage.

Of $N$ successful fits, $W$ withhold and $S=N-W$ show an interval. Let $H$ count shown
events and $k$ count recorded losses, so $T=N+k$. Report all five counts and both rates.
The shown rate is undefined at zero shown.

Require a positive observed minimum for each shown leg. A shown-only claim needs
a binding availability gate on the same population. A ban on withholding fails on any
withheld result or recorded loss.

| Marginal test | Observed | Adverse completion |
| --- | --- | --- |
| Delivered floor | $H/N$ | $H/T$ |
| Shown floor | $H/S$ | $H/(S+k)$ |
| Shown ceiling | $H/S$ | $(H+k)/(S+k)$ |
| Unconditional worst ceiling | $(H+W)/N$ | $(H+W+k)/T$ |
| Maximum withheld | $W/N$ | $(W+k)/T$ |
| Minimum shown share | $S/N$ | $S/T$ |
| Minimum withheld share | $W/N$ | $W/T$ |

Apply the original raw or confidence test at full precision to observed fits and every
allowed completion. The adverse column suffices only for monotone marginal decisions.
Enumerate feasible joint assignments for paired, subgroup or coupled decisions, preserving
common draws. Never write hypothetical events into the observations.

### Comparator runs pending

A method merges when its Python studies pass. The comparator study does not block the merge or a
dependent row, and a later change registers it. This is the owner's rule, and it applies
[Theory and comparators](../architecture-invariants.md#theory-and-comparators).

| step | what to do |
| --- | --- |
| register | Set `pending_reference` to the declared comparator name and leave `reference=None`. Set `pending_reason` to the reason and the item that owns the runs. Keep passing the `Reference` to `regenerate.main` |
| regenerate | `regenerate.main` runs no reference process for a pending record. The Python phase, the independent tests, the failure accounting, the property families and every subject gate run as for any study. `equivalence.csv` has no rows |
| manifest | `generated_with.reference` is `null` and `reference_sha256` is empty. The `comparator` block has `status: pending`, the comparator name, the reason, the reference metadata, and `declared_sources_sha256`. No test compares those digests with the tree |
| document | The grid's canonical-implementation cell names the pending comparator. That cell, the paired cell and the study section carry the label "Python property evidence, with comparator runs pending". The paired cell reads 0/0. `python -m tests.studies.evidence.document` adds the study's row to the generated pending-comparator table of the method-evidence reading guide. A comparator that no record declares goes in that page's typed table by hand |
| add the comparator | Move the name from `pending_reference` to `reference`, clear `pending_reason`, and regenerate the study with its reference |

`tests/unit/test_method_evidence.py` asserts the pending state for every registered study through
`manifest.comparator_findings`. It is a check, not a skip. A pending study that publishes a
comparator row or a paired row fails, because an empty paired table would otherwise read as passed.
`tests/unit/test_comparator_pending.py` holds the controls for each part.

To rerun the property families against the committed Python rows, pass `--reuse-subject`. The
driver offers the flag only when no reference process runs. It checks the committed rows against
their manifest hash and the declared budget, and then it fits no subject model.

### Run the comparator on committed subject rows

A comparator can be added to a study without refitting the subject. Pass `--reference-only` to
the study's `regenerate.py`. The driver keeps the committed subject rows and property files,
re-draws each paired replicate from its seed, runs only the reference, and writes a manifest that
carries the committed subject provenance forward. The study module supplies the comparator's
inputs through a `reference_sample(scenario, n, replicate)` hook, which returns the sample, the
truths and the subject's untargeted values (`tests.studies.evidence.parity.ReferenceSample`). No
`cleverly` fit runs in this mode.

| field or flag | what it does |
| --- | --- |
| `reference_replicates` | `StudyRecord` field. Maps a paired scenario to the number of leading replicates the reference fits. Each count is at least 2 and at most `replicates`. A declared `--reference-only` run refuses a paired scenario without a count, so a record that pairs every replicate says so |
| `COMPARATOR_DECLARATION` | Study-module mapping of the record fields the comparator run declares, such as `reference_replicates`, `reference_scenarios` and `paired_role`. A `--reference-only` run of a pending record promotes the record with them. The registration commit then moves them into the `StudyRecord` |
| `--reference-prefix N` | Pairs the first `N` replicates of every paired scenario, for a smoke run. The driver refuses it into the committed directory, so pass `--output` |
| `REFERENCE_ENVIRONMENT` | Study-module mapping of an environment variable to its default, for an input that changes what the comparator fits, such as the long-horizon studies' declared mutation and `lmtp` learner. The value in force enters the resume key and the input stamp, reaches the container, and is recorded under `generated_with.reference.environment` |
| `--reference-jobs J` | Cores of each reference container (`docker run --cpus`), which is also the number of R workers. The inputs are written by `--jobs` processes |
| `CLEVERLY_DOCKER_MEMORY` | Environment variable. When set, each reference container runs under `docker run --memory` with its value, and the harness sizes its workers to that limit |

The subject keeps all `replicates` rows. Equivalence, failure accounting and the paired tables read
each cell on its paired prefix only. A study that defines `PARITY` (a
`tests.studies.evidence.parity.ParityDeclaration`) also gets `parity.csv` and
`parity-replicates.csv`. Those tables hold the per-replicate exact gates, and
`tests/unit/test_x59_parity.py` recomputes them from the committed rows.

G1 is fixed at `1e-6`. The G-P and G-C tolerances stay `None` until the declaration commit sets
them from the smoke maxima, and a declared run with one still at `None` is refused before it draws
anything. A smoke maximum that would declare a tolerance above `1e-5` fails the smoke.

The driver runs the comparator once per paired scenario, each on its own archive of that
scenario's replicates. The R harness fits one replicate per worker, and each forked worker
copies the replicates the parent holds. So the driver calibrates on a read of two replicates and
then sizes the read chunk to the most replicates that keep a worker busy each, scaling the
parent's share of the measured cost with the chunk (`regenerate.stream_plan`). The manifest records the hashes of the modules that drew the inputs under
`generated_with.reference.input_module_sha256`, because the subject's module hashes are those of
the committed run. `tests/canonical/x59_smoke.py` runs the smoke steps of the long-horizon
studies, one command each.

## Red cells

Diagnose every red cell before you route it. The table gives the route for each diagnosis.

| diagnosis | route |
| --- | --- |
| a genuine problem: an algorithm defect, an inconsistent estimator, or a test or design bug that makes the cell measure the wrong thing | fix the code or the test. Then re-run under a fresh declaration commit that states what changed and why. This is allowed after a verdict |
| no defect, such as a finite-sample limit | publish the cell red under `reporting`, with an owner row. Declare the route before the repeat run |

A run in shards needs no repeat for that route. Commit the change of policy after the shards end, and
merge them there. `tests/canonical/primary_shards.py` accepts the later commit only if the runner module
differs in its policy word alone, from `gated` to `reporting`. Elsewhere it accepts changes under `docs/`, unit
tests, diagnostics, the CI tiers, itself and the data files of other studies. It refuses the rest, the study's
own modules and its own guards. The study page then says that the shards ran under `gated`. To read the
verdicts before that commit, merge the shards at their own commit into a scratch directory.

Never game a test. A change whose effect is to make a test less meaningful or easier to pass is
refused, before or after a verdict. Examples are moving a margin, adding replications to cross a
bound, weakening the law, dropping or relabelling a cell, and substituting an oracle.

## What makes a study stale

A study's artifacts are evidence about one run. The `manifest.json` records three groups of
hashes, and each group answers a different question.

| hash group | what it covers | what the fast tier does | what a difference means |
| --- | --- | --- | --- |
| `sha256` | every published artifact | refuses every difference | an artifact differs from the bytes its manifest records |
| `reference_sha256` | Dockerfiles, R runners, shared R harnesses | refuses an undeclared difference | the comparator's source moved after the run |
| `study_module_sha256` | the Python modules the record names | checks that the list is complete, and gates no hash | a Python source moved after the run |

Ask one question of any change to a hashed source. Does it change what the study computes?

A **result-determining** change can move the affected evidence. Laws, margins, cells, seeds,
learners, estimator arguments, the published schema, and package pins are all result-determining.
That alone does not rerun the study: [When a study reruns](#when-a-study-reruns) gives the two
reasons that do. A study the change moves without such a reason keeps its result and gets a row
in [`tests/canonical/recorded-before.md`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md).

A **result-neutral** change does not. A rename, a comment, a type annotation, an extracted helper,
and a script moved from an image into a mount are all result-neutral. A regeneration would spend
hours to write identical bytes.

No tool separates the two, so each hash group takes its own position.

The published artifacts are the evidence itself. A difference from their recorded hashes fails.
An approved regeneration records the hashes of its new artifacts. A targeted record also retains every baseline hash.

Python module hashes are not gated. A hash gate would mean regenerating twenty studies for a
docstring. Refactor the shared machinery in `tests/studies/evidence/` freely. A wrong result-neutral
judgment appears as a changed artifact at the next regeneration.

Reference sources sit between the two. They are gated, because a pinned container is the one input
a reader cannot re-derive from this repository. Declare a result-neutral difference in
[`tests/canonical/provenance-revisions.md`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/provenance-revisions.md).

Do not rewrite a recorded hash. The manifest keeps the hash of the bytes that ran. A rewritten
hash makes the manifest claim that bytes which did not exist produced the result.

The Python stack of a run is recorded, not gated. `generated_with.subject` records the Python,
NumPy, SciPy, pandas, scikit-learn and joblib versions, and `dependency_lock_sha256`, the digest
of `uv.lock`. A study may declare the stack its committed run used, as rule L7 of
`tests/canonical/learned_rule_run.py` does for the learned-rule studies. A declared run on
another stack still runs: it warns, notes each difference in `run.log`, and records the declared
stack and the differences under `generated_with.declared_stack`. Read a regenerated artifact
against any stack difference as well as against the code change.

### When a change needs a study

Register a study for a new estimator, a new term in an influence curve, variance or critical
value, or a changed default. Check each term independently. For a new caution threshold,
declare a reanalysis of committed rows if they answer the question. Otherwise run a study.

For a new quantity or a combination that changes which rows decide it, check the exact law
and run a screen. Examples include a ratio, a policy contrast and a median over splits.
Name one ordinary law and one thin law in advance. Commit the screen without registering it.
Use 1,000 draws per law.

- On the ordinary law require coverage of at least 0.925 and a standard error within 7% of
  the true spread.
- On the thin law require coverage of at least 0.90 among samples without a caution.
  If too few qualify or either result is near the line, draw more. Repair a clear miss or
  investigate it in a study.

When only the number of arms, folds, repeats, visits or clusters changes and the deciding
rows and dependence stay the same, test that the fit runs and agrees with its parts.
Do the same for two options that do not interact.

Treat coverage below 0.90 without a caution in plausible data as urgent. Try an existing
caution first. A known missing variance term always needs a repair at ordinary priority.
Record other shortfalls between 0.90 and 0.95 on the evidence page.

### When a study reruns

A registered study keeps its result until there is a reason to rerun it. There are two:

| reason | what it takes |
| --- | --- |
| fix | the change targets a red cell, an entry in the red-cell owners table or a failed comparator agreement |
| invalidated | strong reason to believe a passing verdict is false for the code that ships now: a defect in what the study measured that its verdict could depend on (a truth wrong beyond its Monte Carlo error, a wrong comparator, a seed collision, a cell that measured the wrong thing, a variance or influence-curve error on the gated path); a change whose effect on the gated statistic at the study's n is comparable to the verdict's margin, argued from theory; or a probe that projects a failed verdict |

That a change *can* move a study's numbers is not a reason. None of these reruns a study on its
own:

- seeding or solver order, a refactor, or float drift from a library version;
- a new warning or status column, or a performance change;
- an interval shape asymptotically equivalent to the one measured, such as range-logit, MOVER or
  skew-t in place of Wald, on a verdict that passed with margin;
- a truth recomputed within its Monte Carlo error;
- a change in how a `reporting` study is presented.

When the library now refuses a fit or withholds an interval that a study measured, the claim
follows the code. Describe what changed on the evidence page. The study does not rerun
to measure a route that no longer exists.

**The probe.** When theory does not settle a case, fit the gated cell paired at the base and at the
head, on the study's own law, n and seeds, for a few hundred replicates (about 2 core-hours at most).
Add the paired shift to the committed statistic. Rerun when the projected value fails the study's
declared reading. Otherwise the result stands.

**Who decides.** The pull request that makes the change classifies each registered study on the
changed path as *rerun* (with its reason), *stands* (with the reason from theory, a probe or the
scope of the change), or *unaffected*, and the implementation review checks each one. With no evidence either
way, the result stands. A study that stands gets a row in
[`tests/canonical/recorded-before.md`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
and a **Recorded before** note in its method-evidence section; its verdicts and grid row
do not change. `tests/unit/test_recorded_before.py` holds the row, the note and the pinned manifest
together.

A rerun's declaration commit and its registration pull request name the reason. The
method-evidence page says in one sentence why the study was rerun.

### A rerun that follows the code

A change with a reason to rerun normally lands with the regeneration of every study it reruns.
When the owner lets the code merge first, list each study it reruns in
[`tests/canonical/reruns-pending.md`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/reruns-pending.md),
with the sha256 of its committed `manifest.json`, what the change moves, and the fix in the
[roadmap's Fixes table](../roadmap.md#fixes) that owns the regeneration. Open the study's section
on its method-evidence page with a **Rerun pending.** note that links the ledger, say so in the
limitations of its grid row, and add a note to every page that cites the study. List the study in
`cleverly._reruns_pending.RERUNS_PENDING`, so its labels and verdicts state the pending rerun in
their limits.

`tests/unit/test_reruns_pending.py` holds these together. A regeneration writes a new manifest,
which fails the row until the registering change removes it, its notes and its runtime entry. A
note with no row fails as well. By convention, a test that refits a committed row of a listed
study marks the refit as an expected `AssertionError` while the row stands, strictly, so a refit
that passes fails too.

### Targeted regeneration record

A targeted rerun combines inherited replications with new fits under one unchanged study design.
Its manifest must identify both sources. It cannot describe every row as a new execution.

| record | required contents |
| --- | --- |
| baseline | immutable artifact commit, original manifest and its hash, artifact hashes, source identification, runtime, and original clean-state flag |
| selection | declared reason, complete affected replication keys, and old and new seeds for a seed repair |
| replacement fits | source commit, clean-state flag, result-determining module hashes, runtime, command, and fit failures |
| inherited evidence | preserved files and rows, their baseline attribution, and exact comparison results |
| combined analysis | complete replication counts, analysis source and runtime, unchanged design, recomputed summaries, bootstrap intervals, controls, and verdicts |
| final artifacts | hashes of every data artifact and replacement record; the completed run log records the manifest hash |

Preserve the original manifest metadata, including an original dirty-worktree flag.
Record replacement and analysis provenance separately. Do not overwrite historical module hashes with current hashes.
The record must expose a runtime difference even when the published verdict stays unchanged.

Derive the selection before fitting. Validate the complete combined key set and all dependent comparisons.
Require an independent review of the reuse boundary and final artifacts.
If verification fails, investigate the difference or use a complete rerun.
Verify the committed run log against the completed execution record.

A committed notebook follows the same rule under a different name. `scripts/execute_notebook.py`
stamps it, and `tests/notebooks.py` splits the stamp in two.

| stamp half | holds | behaves like |
| --- | --- | --- |
| gated | the notebook's code cells and stored outputs | the published artifacts. Any difference fails |
| recorded | the package source, the dependency lock, and the generator | the module hashes. Nothing is asserted equal |

The recorded half needs no declared exception, because no edit to your tree can fail it. Carry it
forward when you restamp a notebook you did not re-execute. Recomputing it would name a checkout
that never produced those outputs, which is the error the paragraph above describes.

Carry a value forward only while the digest that produced it is unchanged. A carried value that
predates a change to `tests/notebooks.py` matches no checkout at all, because no commit ever
computed it that way. Re-execute the notebook instead when a digest definition moves.

The recorded half names its generator file set. `generator_files` lists the files the generator
digest folded, and the fast tier compares that list against the current `GENERATOR_MODULES`. A
file-set change therefore fails with an instruction. A semantic digest change still needs a
schema-version change and review.

`cleverly_commit` and `cleverly_version` place the run in repository history. A digest reports
that two trees differ and never reports where. Read `cleverly_worktree_clean` before you interpret
the commit. A notebook runs before the commit that lands it, so the recorded commit is the parent.
A `false` value means that the commit does not reconstruct the executed tree.

## Adding a method row

A row is not written, it is earned by registering a study. The machinery in
`tests/studies/evidence/` is method-agnostic, so a new method supplies only what is genuinely its
own and inherits every gate, every negative control and the checks over the validation grid.
Follow the rest of this guide rather than designing new margins, fold-matching rules,
artifacts, or provenance conventions for each comparison.

1. **Declare it.** Add a `StudyRecord` to `tests/studies/evidence/registry.py`'s register: the
   name the validation grid's method cell must carry, the artefact directory, the document and
   section anchor, the scenarios and their estimands, the replication count and sample size, and a
   `Margins`. The `Margins` carries every acceptance margin, declared before the run rather
   than chosen after it. The study page's level-one heading is the record's `name` in sentence
   case, and `anchor` is that heading's slug; `test_each_study_page_is_titled_by_its_record_name`
   checks the heading.
2. **Write only the method-specific half.** A law to sample from with an exact parameter oracle,
   a fit function, and a reference implementation pinned by digest where one exists. Seeds
   come from `replicate_seed` *applied to this study's own record*, so a replication is a fixed
   sample whatever the study's size and a short probe redraws the published one. Reusing another
   study's ready-made sampler inherits its seed silently while publishing your own, which a test
   now refuses: two registered studies may share a law but not a set of datasets.
3. **Say what a failure would look like.** Property cells are only evidence if a claim can fail:
   pair each positive cell with a control that must fail the same instrument in the opposite
   direction, and pair any rejection-rate cell with a power cell so an inert test cannot pass.
4. **Quote nothing by hand.** Numbers in the section go in its measured-values table by quantity
   name; the gate resolves each against the artefacts and checks it at the precision printed.
   The per-test tables are generated between sentinel comments by
   `python -m tests.studies.evidence.document`, so the section carries three empty
   `<!-- generated: ... -->` blocks and nothing typed into them.
5. **Name every key in plain English.** Add each new scenario, estimand, property family and
   cell to `tests/studies/evidence/descriptions.py`. A key the module does not describe fails
   the gate, so a study cannot publish a row whose meaning a reader cannot recover.
6. **Declare the blind spots.** State which laws, sample sizes, learners and combinations the
   study measured, and where it missed. A passing cell licenses no other claim and never
   removes a [caution](../user-guide/reading-output.md#cautions). Apply the
   [evidence rule](#when-a-change-needs-a-study) to combinations the study did not measure.
7. **Link it from the matrix.** Add the page to its family's row of the implementation matrix in
   `docs/technical-reference/index.md`, after the word for its publication policy.
   `test_the_matrix_links_every_registered_study` fails while a registered page has no link.
8. **Place it in its family.** Add the page to one captioned toctree of
   `docs/technical-reference/method-evidence/index.md`, and give its grid row that caption as its
   `family` cell. Insert each in alphabetical order, so two branches that each add a study insert
   at different lines. `TestTheStudyPagesArePlacedByFamily` checks the placement, not the order
   or the choice of family. Choose it by the first rule that applies:
   1. A study whose subject is a cross-cutting option goes to that option's family: clustered
      data, cross-fitting and CV-TMLE, targeting and fitting options, intervals, bands and the
      bootstrap, or sensitivity, refutation and diagnostics.
   2. A time-to-event outcome goes to survival and competing risks, whatever the estimator.
   3. A conditional effect, a projection of a conditional contrast, a learned rule or regimen, an
      EP curve, or a score target goes to learned rules, conditional effects and scores, whatever
      the estimator. A marginal structural model projects counterfactual means across treatment
      levels or regimes onto a working model. It is not a projection of a conditional contrast, so
      an MSM study goes by the rules below.
   4. An estimator family goes to its own: collaborative TMLE, DR-TMLE, adaptive IPTW and
      adaptive TMLE with external data, or Riesz-representer TMLE (`riesz_tmle`), point and over
      time.
   5. A stochastic regime, a modified treatment policy, an incremental propensity score
      intervention or a dose-response curve goes to policies, incremental interventions and
      dose-response, at one node or over time. A deterministic regime does not.
   6. Treatment over time goes to longitudinal TMLE, SDR and comparison estimators.
   7. Anything else goes to point-treatment TMLE.

If a registered study has no canonical comparator, its cross-implementation cell says so and its
row rests on the other two columns. A comparison is acceptance evidence for the claims it covers.
A comparator-backed study starts that cell with "comparator-backed".

The grid lists a study that declares property cells or a reference. A comparator-backed study with no property cells reads
"0/0 cells; the row rests on the comparison and the truth tests" in its theory-properties cell.
Each such study declares `comparison` and, where one equivalence row differs, `comparison_overrides`
with the key `scenario:estimand` or `scenario:*`. The kind is one of three: matching implementation,
different estimator, or related target. The agreement block of the page prints the kind of each row.

A study with no property cells and no reference can still register as a reporting study. It
declares `publication_policy="reporting"` and an empty `property_cells`. It keeps its own page,
with no properties block, and the red-cell ledger reads its verdicts. The validation grid does not
list it. The off-grid list on the method-evidence index is a generated block that
`python -m tests.studies.evidence.document` fills from the registry through
`tests/studies/evidence/navigation.py`, so registering such a study adds its line with no hand
edit. `tests/unit/test_method_evidence.py` checks each of these facts. The learned-rule boundary
study is the example.

A gated study off the grid validates no method, because no grid row carries its verdicts. Declare
a property cell for each claim the study gates, before the run, so that its method earns a row.
`GATED_OFF_GRID` in that test names each exception with its reason. `adaptive-tmle-trial` is an
entry: it gated its controls through its own hook and declared no property cell. The manifest
records the policy of the run, so an entry leaves only at a regeneration or when a
comparator-backed record puts the method on the grid.

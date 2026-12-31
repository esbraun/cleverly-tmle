# Provenance revisions

Each `manifest.json` records a sha256 over every source that produced that study's committed
artifacts. `tests/unit/test_method_evidence.py` checks the reference sources against the working
tree, so an edit to a Dockerfile, an R runner, or a shared R harness fails the fast tier.

That check cannot tell two different edits apart. An edit to a container's package set, or to a
runner's model call, is **result-determining**: it can move the committed artifacts. The study
reruns only when the edit gives a
[reason to rerun](../../docs/development/method-benchmarking.md#when-a-study-reruns); otherwise
record the judgement here and give the study a row in [`recorded-before.md`](recorded-before.md).
An edit that moves a script between the image and a mount, or renames a local, is
**result-neutral**: a regeneration would spend hours to write identical bytes.

Rewriting the recorded hash in place clears the failure and makes the manifest say something
false. The manifest would then claim that bytes which did not exist at generation time produced
the result. Record the judgement here instead. The manifest keeps the hash of what ran, and the
row below carries the reason the difference does not change it.

Read the rule for the other two hash groups in
[method benchmarking strategy](../../docs/development/method-benchmarking.md#what-makes-a-study-stale).

**This table is a gate.** An unrecorded difference fails. A row whose `recorded` hash no longer
appears in any manifest also fails, on the terms `StudyRecord.accepted_reference_failure` already
sets: remove a declaration rather than carry a stale exception. A row whose `current` hash no
longer matches the file fails too, because the file moved again after the judgement was made.

Each `judgement` is a falsifiable claim, not a waiver. The next result-determining regeneration
exposes a wrong result-neutral reason as a changed artifact.

| source | recorded | current | judgement |
| --- | --- | --- | --- |
| `tests/canonical/lmtp_crossfit_adapter.R` | `9ec0c76f9ed1ee41276b73071d51baaacae8537662e2f61994ac49cc4493b71f` | `2298699d254e09b342ce071213d9fb020d4776a30ccc5b1cbc29ffa778de289d` | result-neutral: the categorical studies pass no identifier and no weights, and they have a binary outcome. The identifier, weight, cluster-integrity, and continuous-initial branches do not run for those recorded studies. The later edit replaces a cumulative-mean validation screen with a first-node screen before assigning the same supplied matrix; it can refuse a future invalid input but cannot alter a successful fit's input or numeric result. RM39a2: the comparator call now runs inside `study_stage`, an exiting error handler that returns the call's value unchanged. A successful fit writes the same row, and only an error that escapes the call takes a different path. Every argument is evaluated before the first stage, so an error in an argument stays fatal, and each lmtp internal is looked up before its stage rather than at the call. Neither step draws a random number. Witness: the `a2` rows of `tests/canonical/harness_fixture/determinism.csv`, which run the file at `f1840adc` and as committed on 3 replicates under one seeds file and compare the two outputs byte for byte. |
| `tests/canonical/lmtp_crossfit_adapter.R` | `7f5d2b663e4dca986ade973a8d263ea132a666ff8d59444ecaa407f607b0f8dc` | `2298699d254e09b342ce071213d9fb020d4776a30ccc5b1cbc29ffa778de289d` | result-neutral: the supplied-ratio guard now tests the expectation-one property at the first node, where it holds, instead of on a cumulative product that can be structurally zero after an event. The guard runs before assigning the supplied matrix; it changes refusal behavior only and leaves every successful fit's numeric input unchanged. The ordinary, weighted, clustered, and competing mutation smokes pass the shared guard. RM39a2: the comparator call now runs inside `study_stage`, an exiting error handler that returns the call's value unchanged. A successful fit writes the same row, and only an error that escapes the call takes a different path. Every argument is evaluated before the first stage, so an error in an argument stays fatal, and each lmtp internal is looked up before its stage rather than at the call. Neither step draws a random number. Witness: the `a2` rows of `tests/canonical/harness_fixture/determinism.csv`, which run the file at `f1840adc` and as committed on 3 replicates under one seeds file and compare the two outputs byte for byte. |
| `tests/canonical/lmtp_competing_adapter.R` | `c4f5d807b1810a77baf408ff65322958f8dcbae68620ec64bd7cbe98f4a30f01` | `da2215c307efd3fe3b72ddbb5aa9d9caea48994a829e2de6970cf0fc9bc5c47d` | result-neutral: the competing adapter deletes its local supplied-ratio guard and uses the shared guard sourced immediately before it. The moved logic retains the competing adapter's first-node five-standard-error screen and every structural and correlation check. It validates before assigning the same ratio matrix and cannot change a successful fit's numeric input or result; the competing mutation smoke passes both valid fold configurations and rejects opposite-arm and dropped-censoring inputs. RM39a2: the comparator call now runs inside `study_stage`, an exiting error handler that returns the call's value unchanged. A successful fit writes the same row, and only an error that escapes the call takes a different path. Every argument is evaluated before the first stage, so an error in an argument stays fatal, and each lmtp internal is looked up before its stage rather than at the call. Neither step draws a random number. The two configuration checks in `lmtp_direct_learner` raise `study_fatal_error`, so a stage passes them through. They act only on a configuration the study never declares. Witness: the `a2` rows of `tests/canonical/harness_fixture/determinism.csv`, which run the file at `f1840adc` and as committed on 3 replicates under one seeds file and compare the two outputs byte for byte. |
| `tests/canonical/lmtp_crossfit/Dockerfile` | `ab293b84b4336a5fb8abd3f414aa58835b153a76df252949720eb150c0a57a5d` | `a083e24a15a8a80bd28b491edfb425d791be3f39f10ffd6b1430c6f4ff1db9b1` | result-neutral: for the existing studies, the image now downloads and digest-pins `ife` 0.2.3 instead of asking `install2.r` for the current release. The recorded image also resolved `ife` 0.2.3, and the dependency additions `collapse` and `S7` are the packages that pinned tarball requires. The R base digest, `lmtp` commit and tarball, and every fitted package version stay unchanged |
| `tests/canonical/ltmle_regimen_adapter.R` | `03f1b3d2ae35ae8f63096b42c1e00875845e916a9c74b5ffb947ac2a1f28baab` | `cf332486a8349cf9f978e5a136ec0343db8e281b888e05abfb417c1c1247e765` | result-neutral: every older recorded caller omits `observation.weights`. The weighted-mean branch stays inactive for those fits. The adapter also returns the native summary standard error as a new list element. Those callers ignore the element, so their estimates and exported rows are unchanged. RM39a2: the comparator call now runs inside `study_stage`, an exiting error handler that returns the call's value unchanged. A successful fit writes the same row, and only an error that escapes the call takes a different path. A promoted warning now raises `study_fatal_error`, which stops the run as the plain `stop` did. Witness: the `a2` rows of `tests/canonical/harness_fixture/determinism.csv`, which run the file at `f1840adc` and as committed on 3 replicates under one seeds file and compare the two outputs byte for byte. |
| `tests/canonical/tmle_mar_natural_course/probe_scale_workaround.R` | `a91e13a077e164482a84bc54980eb1fcbc071fc3c0361078d9ae14daaf19f488` | `af8685fe61524d0a86e5894df714963d5a040b355996fe976333cd7f534c0b47` | result-neutral: only the header comment on check 5 changed. The former comment said the comparison would see a wrong scale, and the evidence page shows it would not. R ignores comments, so every fit call, check, and exported column is unchanged. The probe now builds its per-index function in the parent before a prescheduled `mclapply`. The probe records no failure: every error in it stays fatal, so each probe call and exported column is unchanged. |
| `tests/canonical/sdr_repeated/run_study.R` | `d31f588a598c093d84b74df50027c741dde1d215a9c339947b63f7284e8c414e` | `bcebf47ec6b4a7eb630ee91e7e354f337c7ed506e4f8b1a61faec45c15a4baf7` | result-neutral: the warning handler now raises `study_fatal_error` in place of a plain error, and `check_cells` runs before the handler and outside the stage. The change acts only on a warning or an unseen-cell refusal in an lmtp fit. The committed rows hold 2,400 lmtp replicates in each of the 26 cells, so neither occurred and no failure was recorded. A rerun that hits one stops the run instead of recording a failure |
| `tests/canonical/study_harness.R` | `63defdd896ff1c5535bb7ebfccc8599c8dd24b6658896945931299613e9a9878` | `ef78795459f0d41a7e112435bee900b1a982b39044a6d44b66be0fb599664b51` | result-neutral: RM39 runs each group in a forked child that leaves a checkpoint, retries a killed group, and resumes a rerun from the checkpoints. With no kill and no resume, `study_collect` assembles the checkpoints in group order and writes the same table with the same `write.csv` call. Each fit now runs after `set.seed` with the driver's seed. `tests/canonical/harness_fixture/determinism.csv` records for each harness runner that its fits leave `.Random.seed` untouched, or that its old and new code wrote identical bytes on 3 replicates. The fixture smoke records identical bytes from the old and the new harness (`tests/canonical/harness_fixture/smoke/results.json`, `old_new`). RM39a2 adds the failure functions to the shared block (`study_stage`, `study_fatal_error`, `study_invalid`, the failure records, the systematic stop, `study_finish`). They act only on an error that escapes a stage or on a row that breaks a rule, so a run without either writes the bytes of the `f1840adc` harness, and writes no failures file. A `std::bad_alloc` message is a memory kill, and an error that the stage expression raises itself records the call `none`. Both act only on a failed fit. Witness: the `a2` rows of `tests/canonical/harness_fixture/determinism.csv`, which run the file at `f1840adc` and as committed on 3 replicates under one seeds file and compare the two outputs byte for byte. |
| `tests/canonical/known_node_mechanisms/run_study.R` | `04862d6ca7b4489763dbd4cbbea89bd32e9c15f030baeef807f5abb6a8b4cd19` | `803dff1afad4da94de2b128a2d880f36091637f6032d9871c3fc180523647fc0` | result-neutral: RM39a2: the comparator call now runs inside `study_stage`, an exiting error handler that returns the call's value unchanged. A successful fit writes the same row, and only an error that escapes the call takes a different path. Witness: the `a2` rows of `tests/canonical/harness_fixture/determinism.csv`, which run the file at `f1840adc` and as committed on 3 replicates under one seeds file and compare the two outputs byte for byte. |
| `tests/canonical/lmtp_competing_adapter.R` | `4dc2ae000afdf45bc1bc3511a08e0f02fe3f9969cf7bc948cefbe3c35f80d417` | `da2215c307efd3fe3b72ddbb5aa9d9caea48994a829e2de6970cf0fc9bc5c47d` | result-neutral: RM39a2: the comparator call now runs inside `study_stage`, an exiting error handler that returns the call's value unchanged. A successful fit writes the same row, and only an error that escapes the call takes a different path. Every argument is evaluated before the first stage, so an error in an argument stays fatal, and each lmtp internal is looked up before its stage rather than at the call. Neither step draws a random number. The two configuration checks in `lmtp_direct_learner` raise `study_fatal_error`, so a stage passes them through. They act only on a configuration the study never declares. Witness: the `a2` rows of `tests/canonical/harness_fixture/determinism.csv`, which run the file at `f1840adc` and as committed on 3 replicates under one seeds file and compare the two outputs byte for byte. |
| `tests/canonical/lmtp_crossfit_adapter.R` | `6ea0d48d3143222f0342ea49fde84affa0740ba668fbdb874f5f0919d31e97b6` | `2298699d254e09b342ce071213d9fb020d4776a30ccc5b1cbc29ffa778de289d` | result-neutral: RM39a2: the comparator call now runs inside `study_stage`, an exiting error handler that returns the call's value unchanged. A successful fit writes the same row, and only an error that escapes the call takes a different path. Every argument is evaluated before the first stage, so an error in an argument stays fatal, and each lmtp internal is looked up before its stage rather than at the call. Neither step draws a random number. Witness: the `a2` rows of `tests/canonical/harness_fixture/determinism.csv`, which run the file at `f1840adc` and as committed on 3 replicates under one seeds file and compare the two outputs byte for byte. |
| `tests/canonical/lmtp_held_survival_adapter.R` | `c990f58bf514e3c8aaf2d7acbac8a997a7821f02e6544abd89ba3f61d8054e51` | `7db5edbde3f72e6071cc7dbaea915c7e7854d9ecbfe2b78af86e6b338f3f6b90` | result-neutral: RM39a2: the comparator call now runs inside `study_stage`, an exiting error handler that returns the call's value unchanged. A successful fit writes the same row, and only an error that escapes the call takes a different path. Every argument is evaluated before the first stage, so an error in an argument stays fatal, and each lmtp internal is looked up before its stage rather than at the call. Neither step draws a random number. Witness: the `a2` rows of `tests/canonical/harness_fixture/determinism.csv`, which run the file at `f1840adc` and as committed on 3 replicates under one seeds file and compare the two outputs byte for byte. |
| `tests/canonical/lmtp_point_adapter.R` | `ff07cc833a682c5a748ea67e226b672dd3cb690dd33f23b771bb2b0798aac2c5` | `45df3958124d92932dfdbf1837da47859edac203900855b33812bece38d7f666` | result-neutral: RM39a2: the comparator call now runs inside `study_stage`, an exiting error handler that returns the call's value unchanged. A successful fit writes the same row, and only an error that escapes the call takes a different path. Every argument is evaluated before the first stage, so an error in an argument stays fatal, and each lmtp internal is looked up before its stage rather than at the call. Neither step draws a random number. Witness: the `a2` rows of `tests/canonical/harness_fixture/determinism.csv`, which run the file at `f1840adc` and as committed on 3 replicates under one seeds file and compare the two outputs byte for byte. |
| `tests/canonical/lmtp_policy_adapter.R` | `3af33ae0bb1c1731779d84714651f8b4679889d1bf3cfcfbe8e94a5f20f358e0` | `d98ec147eacf700a84c399aa2bcb0a16248d8b7141bc827879488c0b5c0f9d45` | result-neutral: RM39a2: the comparator call now runs inside `study_stage`, an exiting error handler that returns the call's value unchanged. A successful fit writes the same row, and only an error that escapes the call takes a different path. Every argument is evaluated before the first stage, so an error in an argument stays fatal, and each lmtp internal is looked up before its stage rather than at the call. Neither step draws a random number. Witness: the `a2` rows of `tests/canonical/harness_fixture/determinism.csv`, which run the file at `f1840adc` and as committed on 3 replicates under one seeds file and compare the two outputs byte for byte. The X40 comparator follow-up adds the argument `refuse_bound = TRUE`. Every recorded caller omits it, so the prediction-bound check runs as before; only the `mtp-boundaries` and `mtp-pricing` runners pass `FALSE`, and their own exactness gate reads each pair. |
| `tests/canonical/ltmle_regimen_adapter.R` | `d0edd452d315cb6b3c19e4c1ef4794a618031d6f2a9a3f13ec5a7b08b45362c6` | `cf332486a8349cf9f978e5a136ec0343db8e281b888e05abfb417c1c1247e765` | result-neutral: RM39a2: the comparator call now runs inside `study_stage`, an exiting error handler that returns the call's value unchanged. A successful fit writes the same row, and only an error that escapes the call takes a different path. A promoted warning now raises `study_fatal_error`, which stops the run as the plain `stop` did. Witness: the `a2` rows of `tests/canonical/harness_fixture/determinism.csv`, which run the file at `f1840adc` and as committed on 3 replicates under one seeds file and compare the two outputs byte for byte. |
| `tests/canonical/npcausal_incremental/run_study.R` | `eb57449bc3273d2b700b87a0559e777c5498c7cc8af8d99c7991323665b3af7d` | `b464539b3aab4f18e95eba42895495ed24d78ef66d2ab48665af43cd52c91921` | result-neutral: RM39a2: the comparator call now runs inside `study_stage`, an exiting error handler that returns the call's value unchanged. A successful fit writes the same row, and only an error that escapes the call takes a different path. Witness: the `a2` rows of `tests/canonical/harness_fixture/determinism.csv`, which run the file at `f1840adc` and as committed on 3 replicates under one seeds file and compare the two outputs byte for byte. |
| `tests/canonical/tmle3_msm/run_study.R` | `91a3efabdff959e616afbc5573bea0e8873aae607c53982a5a10bc9b7e7907b4` | `87321b523376ba0cfb05b7d1c50afe3e5eae76d1d43d070a4ffe165651cd8ab7` | result-neutral: RM39a2: the comparator call now runs inside `study_stage`, an exiting error handler that returns the call's value unchanged. A successful fit writes the same row, and only an error that escapes the call takes a different path. The runner's local `stage` wrapper is gone. Its re-signalled message was fatal and named the stage; the failure record now carries the stage label instead. No committed run raised one. Witness: the `a2` rows of `tests/canonical/harness_fixture/determinism.csv`, which run the file at `f1840adc` and as committed on 3 replicates under one seeds file and compare the two outputs byte for byte. |
| `tests/canonical/tmle3_stratified_msm/run_study.R` | `6ccf7dee53bf2b87261ec4c5fe344a9b8aff14ee09bbb55ef6d81927942a2ad3` | `32ad920963528bf94a67b302f1df0e6efecef2f75271c2630a3c2e2cd36bf305` | result-neutral: RM39a2: the comparator call now runs inside `study_stage`, an exiting error handler that returns the call's value unchanged. A successful fit writes the same row, and only an error that escapes the call takes a different path. The runner's local `stage` wrapper is gone. Its re-signalled message was fatal and named the stage; the failure record now carries the stage label instead. No committed run raised one. Witness: the `a2` rows of `tests/canonical/harness_fixture/determinism.csv`, which run the file at `f1840adc` and as committed on 3 replicates under one seeds file and compare the two outputs byte for byte. |
| `tests/canonical/tmle_mar_natural_course/run_study.R` | `89f338d78f0733308fd29bdaedd939c2b6d4f144da484d3b1b55595bf0345167` | `4cb36a1a24871b9fe5a0fb013d8beb60d8f1dc172033c954565e41c6069298fc` | result-neutral: RM39a2: the comparator call now runs inside `study_stage`, an exiting error handler that returns the call's value unchanged. A successful fit writes the same row, and only an error that escapes the call takes a different path. The fitter is now built in the parent before a prescheduled `mclapply`, so `study_collect` retries and assembles the registered groups; a successful run writes the same rows in the same group order. Witness: the `a2` rows of `tests/canonical/harness_fixture/determinism.csv`, which run the file at `f1840adc` and as committed on 3 replicates under one seeds file and compare the two outputs byte for byte. |
| `tests/canonical/tmle_mar_natural_course_cvtmle/run_study.R` | `8c7faf98f5b028a85a8832f250def5f21fd79268d342e495379fc3547c618795` | `1dc64f0c2c176eac99d0763aba4bbb8f575c7254d219e2b2e4dc819cbe01d9cc` | result-neutral: RM39a2: the comparator call now runs inside `study_stage`, an exiting error handler that returns the call's value unchanged. A successful fit writes the same row, and only an error that escapes the call takes a different path. The fitter is now built in the parent before a prescheduled `mclapply`, so `study_collect` retries and assembles the registered groups; a successful run writes the same rows in the same group order. Witness: the `a2` rows of `tests/canonical/harness_fixture/determinism.csv`, which run the file at `f1840adc` and as committed on 3 replicates under one seeds file and compare the two outputs byte for byte. |
| `tests/canonical/medoutcon/medoutcon_runner.R` | `1ea7518a1854a23a98cbb8374af11f3fbcac05e465c3898afa407a0ca3cc3363` | `4c74430e64508e50cdccec3c2fbd79e9e27e6c5e26bf958a4b7f37a9afb1eea9` | result-neutral: after the `mediation-static` reference-only run (X135, at `a58e1610`), the `medoutcon::medoutcon` call now runs inside `study_stage`, an exiting error handler that returns the call's value unchanged. A successful fit writes the same row, and only an error that escapes the call takes a different path. The handler draws no random number. The committed run recorded no reference failure: every one of its 2,400 replicates fitted all three contrasts, so no group took the error path, and a rerun at the edited bytes writes the same `medoutcon` rows. Nothing else in the runner moved. |

## Study modules a manifest omits

`tests/unit/test_study_provenance.py` requires a manifest to record every study-specific Python
module that the study's runner and properties modules import. A result-neutral refactor can open
a gap. For example, a helper moves out of a study module into a new module. The manifest cannot
record a hash for the new module, because those bytes did not run.

Declare each such module in the table below. The `study` cell holds the registered study slug and
the `source` cell holds the repository-relative module path. The judgement starts with
`result-neutral:`. The gate fails on a row whose module the manifest records, or that the study
no longer imports. Remove the row when you regenerate the study.

| study | source | judgement |
| --- | --- | --- |
| `weighted-ltmle` | `tests/studies/fractional_glm.py` | result-neutral: `QuasiBinomialGLM` moved out of `tests/studies/canonical_ltmle.py` into `tests/studies/fractional_glm.py`, which re-exports it to that module. The class source is byte-identical, and so are the `math`, `numpy`, `scipy.special.expit` and `sklearn.base.BaseEstimator` names it resolves. The study fits the same coefficients from the same rows. The new module never ran, so the manifest can record no hash for it |
| `canonical-categorical-ltmle` | `tests/studies/fractional_glm.py` | result-neutral: `QuasiBinomialGLM` moved out of `tests/studies/canonical_ltmle.py` into `tests/studies/fractional_glm.py`, which re-exports it to that module. The class source is byte-identical, and so are the `math`, `numpy`, `scipy.special.expit` and `sklearn.base.BaseEstimator` names it resolves. The study fits the same coefficients from the same rows. The new module never ran, so the manifest can record no hash for it |
| `longitudinal-msm` | `tests/studies/fractional_glm.py` | result-neutral: `QuasiBinomialGLM` moved out of `tests/studies/canonical_ltmle.py` into `tests/studies/fractional_glm.py`, which re-exports it to that module. The class source is byte-identical, and so are the `math`, `numpy`, `scipy.special.expit` and `sklearn.base.BaseEstimator` names it resolves. The study fits the same coefficients from the same rows. The new module never ran, so the manifest can record no hash for it |
| `full-refit-bootstrap-and-derived-contrasts` | `tests/studies/fractional_glm.py` | result-neutral: the study imports `G_BOUNDS` and `declared_regimens` from `tests/studies/canonical_ltmle.py`, which imports `QuasiBinomialGLM` from this module. No fit of the study constructs or calls `QuasiBinomialGLM`: every learner is a cell-mean learner from `tests/discrete_law_longitudinal.py` or `tests/studies/full_refit_bootstrap_properties.py`. The module list omitted it, so the manifest records no hash for it |
| `point-survival-hazard` | `tests/studies/fractional_glm.py` | result-neutral: the study imports its constants and law from `tests/studies/canonical_point_survival.py`, which imports `QuasiBinomialGLM` from this module. No fit of the study constructs or calls `QuasiBinomialGLM`: the learners are `LogisticRegression`, the saturated cell fits and the additive logistic learner of `tests/studies/point_survival_hazard_properties.py`. The module list omitted it, so the manifest records no hash for it |
| `option-markov-order` | `tests/studies/fractional_glm.py` | result-neutral: the study imports `regimen_initials` and `regimen_rows` from `tests/studies/canonical_ltmle.py`, which imports `QuasiBinomialGLM` from this module. Neither function constructs or calls `QuasiBinomialGLM`, and no fit of the study does: its learners are `LinearRegression` and the logistic mechanisms of `tests/studies/_option_markov_law.py`. The module list omitted it, so the manifest records no hash for it |
| `point-survival-curve-crossfit` | `tests/studies/fractional_glm.py` | result-neutral: the study imports its constants and law from `tests/studies/canonical_point_survival.py` and `tests/studies/canonical_ltmle.py`, which import `QuasiBinomialGLM` from this module. No fit of the study constructs or calls `QuasiBinomialGLM`: the learners are the additive logistic learner of `tests/studies/point_survival_hazard_properties.py` and the saturated cell fits of `tests/studies/point_survival_common.py`. The module list omitted it, so the manifest records no hash for it |
| `point-survival-curve-crossfit` | `tests/studies/point_study_helpers.py` | result-neutral: the study imports only the constants `STEP_SIZE` and `TOL` from `tests/studies/canonical_point_survival_curve.py`, which imports constants from `tests/studies/canonical_tmle.py`, and that module imports `primary_rows` from this module for its own fits. No function of this module runs in the study, so no result reads it |
| `point-survival-curve-crossfit` | `tests/discrete_law_longitudinal.py` | result-neutral: `tests/discrete_law_survival.py` imports `CellMeans` from this module. The study reads that module through `tests/studies/point_survival_curve_properties.py`, which uses `CellMeans` only in the fit of the `isotonic_t2` label. No fit set of the study has that label, so no result reads this module |
| `point-survival-curve-crossfit` | `tests/studies/canonical_ltmle_survival.py` | result-neutral: `tests/studies/ltmle_survival_properties.py` imports `PROPERTY_LABELS` and `STUDY` from this module. The study reads `sample` from that module only to draw the `isotonic_t2` label, which no fit set of the study has. No result reads this module |
| `point-survival-curve` | `tests/studies/fractional_glm.py` | result-neutral: the study imports its constants and law from `tests/studies/canonical_point_survival.py` and `tests/studies/canonical_ltmle.py`, which import `QuasiBinomialGLM` from this module. No fit of the study constructs or calls `QuasiBinomialGLM`: the primary learners are `LogisticRegression`, and the property learners are the additive logistic learner of `tests/studies/point_survival_hazard_properties.py`, the saturated cell fits of `tests/studies/point_survival_common.py` and `CellMeans` of `tests/discrete_law_longitudinal.py`. The module list omitted it, so the manifest records no hash for it |
| `point-survival-curve` | `tests/studies/point_study_helpers.py` | result-neutral: the study imports only the constants `R_BASE_IMAGE`, `SL3_COMMIT` and `TMLE3_COMMIT` from `tests/studies/canonical_tmle.py`, and that module imports `primary_rows` from this module for its own fits. No function of this module runs in the study, so no result reads it |
| `point-survival-curve` | `tests/discrete_law_longitudinal.py` | result-neutral: `tests/discrete_law_survival.py` imports `CellMeans` from this module, and the `isotonic_t2` fit set of the study fits with it, so the run read this source. Git shows the file unchanged since commit `a0d5465d`, which the manifest records as the run commit. The module list omitted it, so the manifest records no hash for it |
| `point-survival-curve` | `tests/studies/canonical_ltmle_survival.py` | result-neutral: `tests/studies/ltmle_survival_properties.py` imports `PROPERTY_LABELS` and `STUDY` from this module. The study reads only `sample` from that module, to draw the `isotonic_t2` label, and `sample` reads neither name. Git shows only the `failure_bound` and `comparison` fields of its own record added since commit `a0d5465d`. The module list omitted it, so the manifest records no hash for it |
| `clustered-unequal-cvtmle` | `tests/studies/canonical_tmle.py` | result-neutral: the study imports `fitted_rows` from `tests/studies/canonical_cvtmle.py`, which imports `SCENARIO_ESTIMANDS` and `draw_from_seed` from this module. The study passes its own `draw_scenario` and `cleverly_rows` to `fitted_rows`, so no fit of the study calls a function of this module. The module list omitted it, so the manifest records no hash for it |
| `clustered-few-cluster-tmle` | `tests/studies/canonical_tmle.py` | result-neutral: the study imports `tmle_settings` from `tests/studies/clustered_unequal_cvtmle.py`, which imports `tests/studies/canonical_cvtmle.py`, which imports `SCENARIO_ESTIMANDS` and `draw_from_seed` from this module. The study draws with its own `draw_scenario` and calls no function of this module. The module list omitted it, so the manifest records no hash for it |
| `clustered-cross-fitted-ltmle` | `tests/conftest.py` | result-neutral: the study imports only the constants `IFE_VERSION` and `IFE_SHA256` from `tests/studies/canonical_clustered_tmle.py`, which imports this module for its own fits. No function of this module runs in the study, so no result reads it |
| `clustered-cross-fitted-ltmle` | `tests/studies/point_study_helpers.py` | result-neutral: the study imports only the constants `IFE_VERSION` and `IFE_SHA256` from `tests/studies/canonical_clustered_tmle.py`, which imports this module for its own fits. No function of this module runs in the study, so no result reads it |
| `clustered-cross-fitted-ltmle` | `tests/studies/canonical_ltmle_survival.py` | result-neutral: the survival pair reads `REGIMENS` and `REFERENCE` from `tests/studies/canonical_ltmle_survival_crossfit.py`, which imports `dynamic_survival_truth` and `horizon_initials` from this module for its own rows. The pair reads its truth from `tests/studies/clustered_longitudinal_laws.py`, so no result reads this module |
| `few-cluster-cross-fitted-ltmle` | `tests/conftest.py` | result-neutral: the study imports `tests/studies/clustered_crossfit_ltmle.py`, and that module imports only the constants `IFE_VERSION` and `IFE_SHA256` from `tests/studies/canonical_clustered_tmle.py`, which imports this module for its own fits. No function of this module runs in the study, so no result reads it |
| `few-cluster-cross-fitted-ltmle` | `tests/studies/point_study_helpers.py` | result-neutral: the study imports `tests/studies/clustered_crossfit_ltmle.py`, and that module imports only the constants `IFE_VERSION` and `IFE_SHA256` from `tests/studies/canonical_clustered_tmle.py`, which imports this module for its own fits. No function of this module runs in the study, so no result reads it |
| `longitudinal-repeated-outcome` | `tests/studies/repeated_sizing.py` | result-neutral: the sizing rules of `tests/studies/ltmle_repeated_properties.py` (`primary_replicates`, `calibration_replicates`, `property_bias_replicates`, the pooled reading and the cell probabilities) moved into the new module, which takes the study's `Margins` and label-correlation function and keeps X32a's 0.95 target as its default. The rules are called only from design tests and pilot hooks. No replication, estimate or verdict of the committed artifacts reads them. Witness: `test_the_primary_budget_is_the_declared_rule_applied_to_the_pilot`, `test_the_calibration_budget_is_the_declared_rule_applied_to_the_pilot` and `test_the_property_replications_are_the_declared_rule_applied_to_the_pilot` of `tests/unit/test_ltmle_repeated_method_study.py` pass unchanged. They pin 2,400, 8,000 and 1,400 / 1,200 / 1,200 / 2,800 / 2,000 / 1,600. |
| `longitudinal-repeated-ipsi` | `tests/studies/canonical_cvtmle.py` | result-neutral: the study imports `fitted_rows`, the replication loop, and passes its own `draw_scenario` and `cleverly_rows` to it. The run read this source. Git shows the file unchanged between the run commit `f890c417` and the registering change. The module list omitted it, so the manifest records no hash for it |
| `longitudinal-repeated-ipsi` | `tests/studies/canonical_tmle.py` | result-neutral: `tests/studies/canonical_cvtmle.py` imports `SCENARIO_ESTIMANDS` and `draw_from_seed` from this module. `fitted_rows` calls neither, because the study passes its own sampler. Git shows the file unchanged since the run commit `f890c417`. The module list omitted it, so the manifest records no hash for it |
| `longitudinal-repeated-ipsi` | `tests/studies/point_study_helpers.py` | result-neutral: `tests/studies/canonical_tmle.py` imports `primary_rows` from this module for its own fits. No function of this module runs in the study. Git shows the file unchanged since the run commit `f890c417`. The module list omitted it, so the manifest records no hash for it |
| `longitudinal-repeated-crossfit` | `tests/discrete_law_competing.py` | result-neutral: the competing-risks law draws the samples of the study, so the run read this source, but the first module list omitted it. This branch leaves the file unchanged from main. Two replicates of each primary fit, refitted after the merge, agree with the committed replicates to a maximum relative difference of 4.2e-14 on the estimate, standard error and interval ends |
| `longitudinal-repeated-crossfit` | `tests/discrete_law_longitudinal_ipsi.py` | result-neutral: the longitudinal IPSI law draws the samples of the study, so the run read this source, but the first module list omitted it. This branch leaves the file unchanged from main. Two replicates of each primary fit, refitted after the merge, agree with the committed replicates to a maximum relative difference of 4.2e-14 on the estimate, standard error and interval ends |
| `longitudinal-repeated-crossfit` | `tests/discrete_law_survival.py` | result-neutral: the survival law draws the samples of the study, so the run read this source, but the first module list omitted it. This branch leaves the file unchanged from main. Two replicates of each primary fit, refitted after the merge, agree with the committed replicates to a maximum relative difference of 4.2e-14 on the estimate, standard error and interval ends |
| `long-horizon-ltmle` | `tests/studies/long_horizon_reference.py` | result-neutral: the X59 comparator-input builder. The study module imports it only for `reference_sample`, `REFERENCE_SCENARIOS`, `PARITY`, `REFERENCE_ENVIRONMENT` and `REFERENCE_METADATA`, which a reference-only run reads to write R's inputs and the manifest's reference provenance. No subject fit calls it, so the committed rows never read it, and the manifest can record no hash for it |
| `long-horizon-categorical-ltmle` | `tests/studies/long_horizon_reference.py` | result-neutral: the X59 comparator-input builder. The study module imports it only for `reference_sample`, `REFERENCE_SCENARIOS`, `PARITY`, `REFERENCE_ENVIRONMENT` and `REFERENCE_METADATA`, which a reference-only run reads to write R's inputs and the manifest's reference provenance. No subject fit calls it, so the committed rows never read it, and the manifest can record no hash for it |
| `long-horizon-sdr` | `tests/studies/long_horizon_reference.py` | result-neutral: the X59 comparator-input builder. The study module imports it only for `reference_sample`, `REFERENCE_SCENARIOS`, `PARITY`, `REFERENCE_ENVIRONMENT` and `REFERENCE_METADATA`, which a reference-only run reads to write R's inputs and the manifest's reference provenance. No subject fit calls it, so the committed rows never read it, and the manifest can record no hash for it |
| `ep-assessment` | `tests/studies/ep_cate_properties.py` | result-neutral: `tests/studies/ep_assessment_properties.py` imports `_oracle_read` from this module to read its calibration and risk rows, and the module list omitted it. The manifest records the run at commit `2172efe5`, whose copy of the module has the sha256 `ab1a07ab7d82284015fd99086499cf126f9c222a3557ebed861d03f487658b02` of the file on disk and of the copy the `ep-cate` and `ep-crr` manifests record, so the bytes that read the committed rows are the bytes on disk. The manifest records no hash for it |
| `option-stopping-point` | `tests/studies/canonical_ltmle.py` | result-neutral: `tests/studies/_option_stopping_laws.py` reaches this module only through the function-local imports of its L3 and L4 helpers, which only `option-stopping-ltmle` calls. Every fit of this study draws L1, L2 or LN from `tests/studies/canonical_tmle.py` with that module's GLM learners, so no result reads this module. The module list omitted it, so the manifest records no hash for it |
| `option-stopping-point` | `tests/studies/canonical_point_survival.py` | result-neutral: `tests/studies/_option_stopping_laws.py` reaches this module only through the function-local imports of its L3 and L4 helpers, which only `option-stopping-ltmle` calls. Every fit of this study draws L1, L2 or LN from `tests/studies/canonical_tmle.py` with that module's GLM learners, so no result reads this module. The module list omitted it, so the manifest records no hash for it |
| `option-stopping-point` | `tests/studies/canonical_point_survival_curve.py` | result-neutral: `tests/studies/_option_stopping_laws.py` reaches this module only through the function-local imports of its L3 and L4 helpers, which only `option-stopping-ltmle` calls. Every fit of this study draws L1, L2 or LN from `tests/studies/canonical_tmle.py` with that module's GLM learners, so no result reads this module. The module list omitted it, so the manifest records no hash for it |
| `option-stopping-point` | `tests/studies/canonical_point_survival_hazard.py` | result-neutral: `tests/studies/_option_stopping_laws.py` reaches this module only through the function-local imports of its L3 and L4 helpers, which only `option-stopping-ltmle` calls. Every fit of this study draws L1, L2 or LN from `tests/studies/canonical_tmle.py` with that module's GLM learners, so no result reads this module. The module list omitted it, so the manifest records no hash for it |
| `option-stopping-point` | `tests/studies/fractional_glm.py` | result-neutral: `tests/studies/_option_stopping_laws.py` reaches this module only through the function-local imports of its L3 and L4 helpers, which only `option-stopping-ltmle` calls. Every fit of this study draws L1, L2 or LN from `tests/studies/canonical_tmle.py` with that module's GLM learners, so no result reads this module. The module list omitted it, so the manifest records no hash for it |
| `option-stopping-point` | `tests/studies/point_survival_common.py` | result-neutral: `tests/studies/_option_stopping_laws.py` reaches this module only through the function-local imports of its L3 and L4 helpers, which only `option-stopping-ltmle` calls. Every fit of this study draws L1, L2 or LN from `tests/studies/canonical_tmle.py` with that module's GLM learners, so no result reads this module. The module list omitted it, so the manifest records no hash for it |
| `option-stopping-point` | `tests/studies/point_survival_hazard_properties.py` | result-neutral: `tests/studies/_option_stopping_laws.py` reaches this module only through the function-local imports of its L3 and L4 helpers, which only `option-stopping-ltmle` calls. Every fit of this study draws L1, L2 or LN from `tests/studies/canonical_tmle.py` with that module's GLM learners, so no result reads this module. The module list omitted it, so the manifest records no hash for it |
| `option-stopping-point` | `tests/studies/point_survival_properties.py` | result-neutral: `tests/studies/_option_stopping_laws.py` reaches this module only through the function-local imports of its L3 and L4 helpers, which only `option-stopping-ltmle` calls. Every fit of this study draws L1, L2 or LN from `tests/studies/canonical_tmle.py` with that module's GLM learners, so no result reads this module. The module list omitted it, so the manifest records no hash for it |
| `option-stopping-point` | `tests/studies/point_study_helpers.py` | result-neutral: `tests/studies/canonical_tmle.py` imports `primary_rows` from this module for its own fits. This study reads only that module's law, truths and `G_BOUNDS` and writes its rows with its own `primary_rows`, so no function of this module runs. The module list omitted it, so the manifest records no hash for it |
| `option-stopping-ltmle` | `tests/studies/canonical_point_survival.py` | result-neutral: `tests/studies/canonical_point_survival_curve.py` imports the L4 law, its regimens and its reference arm from this module, so the L4 draws read it, and the module list omitted it. The manifest records the run at commit `51c8758` on a clean worktree, whose copy of the module has the sha256 `dedd35c5ee735ee4ebf8a93acb090bf921d5890ae568ad838dc8892146f077ee` of the file on disk and of the copy the `point-treatment-survival` manifest records, so the bytes that read the committed rows are the bytes on disk. The manifest records no hash for it |
| `option-stopping-ltmle` | `tests/studies/point_survival_properties.py` | result-neutral: `tests/studies/point_survival_hazard_properties.py` imports `InterceptOnly` and `MarginalProbabilities` from this module, the L4 necessity fits use `InterceptOnly` hazards, and the module list omitted it. The manifest records the run at commit `51c8758` on a clean worktree, whose copy of the module has the sha256 `fe1988fbdb87a39c4d91174fd1474ff62bff677e504502dee46dba36649c711f` of the file on disk and of the copy the `point-treatment-survival` manifest records, so the bytes that read the committed rows are the bytes on disk. The manifest records no hash for it |
| `option-stopping-ltmle` | `tests/studies/canonical_tmle.py` | result-neutral: `tests/studies/_option_stopping_laws.py` imports this module for its L1, L2 and LN helpers, which only `option-stopping-point` calls, and `tests/studies/canonical_point_survival_curve.py` imports only the constants `R_BASE_IMAGE`, `SL3_COMMIT` and `TMLE3_COMMIT`, which name a comparator image this study does not run. No result reads this module. The module list omitted it, so the manifest records no hash for it |
| `option-stopping-ltmle` | `tests/studies/point_study_helpers.py` | result-neutral: `tests/studies/canonical_tmle.py` imports `primary_rows` from this module for its own fits, and this study calls no function of that module, so no function of this module runs. The module list omitted it, so the manifest records no hash for it |
| `option-patience` | `tests/studies/ctmle_sequence_replay.py` | result-neutral: `tests/studies/canonical_ctmle_sequences.py` imports `tests/studies/ctmle_sequence_replay.py` only inside the function that builds that study's own replay artefacts, and the replay module imports `tests/canonical/ctmle_sequence_witness/harness.py`. This study reads only that module's laws, lambda grid, propensity arrays, covariates and `G_BOUNDS`, so no function of this module runs. The module list omitted it, so the manifest records no hash for it |
| `option-patience` | `tests/canonical/ctmle_sequence_witness/harness.py` | result-neutral: `tests/studies/canonical_ctmle_sequences.py` imports `tests/studies/ctmle_sequence_replay.py` only inside the function that builds that study's own replay artefacts, and the replay module imports `tests/canonical/ctmle_sequence_witness/harness.py`. This study reads only that module's laws, lambda grid, propensity arrays, covariates and `G_BOUNDS`, so no function of this module runs. The module list omitted it, so the manifest records no hash for it |
| `mtp-policy-variance` | `tests/studies/canonical_mtp_tuning.py` | result-neutral: the study imports it only through `tests/studies/mtp_pricing_properties.py`, and no fit, draw, truth or verdict of the study reads it: that module reads its `CALIBRATION_LABELS` for the pooled sizing rule of `mtp-pricing`, and this study reads only the pricing laws, `classifier()` and `NOISE_SD` from it.. The module list omitted it, so the manifest records no hash for it |
| `mtp-policy-variance` | `tests/law_q_tuned.py` | result-neutral: the study imports it only through `tests/studies/canonical_mtp_tuning.py`, and no fit, draw, truth or verdict of the study reads it: it holds law Q of `mtp-tuning`, which this study never draws.. The module list omitted it, so the manifest records no hash for it |
| `mtp-policy-variance` | `tests/studies/canonical_ltmle.py` | result-neutral: the study imports it only through `tests/studies/categorical_longitudinal_common.py`, and no fit, draw, truth or verdict of the study reads it: it re-exports `QuasiBinomialGLM` from `tests/studies/fractional_glm.py`, which the manifest hashes, and its own law is not drawn here.. The module list omitted it, so the manifest records no hash for it |
| `mtp-policy-variance` | `tests/studies/categorical_longitudinal_common.py` | result-neutral: the study imports it only through `tests/studies/canonical_categorical_ltmle.py`, and no fit, draw, truth or verdict of the study reads it: it holds the categorical laws of `canonical-categorical-ltmle`, which this study never draws.. The module list omitted it, so the manifest records no hash for it |
| `mtp-policy-variance` | `tests/studies/canonical_categorical_ltmle.py` | result-neutral: the study imports it only through `tests/studies/canonical_mtp_pricing.py` and `tests/studies/canonical_mtp_boundaries.py`, and no fit, draw, truth or verdict of the study reads it: those modules read its R `lmtp` pins, and this study runs no comparator.. The module list omitted it, so the manifest records no hash for it |
| `mtp-policy-variance` | `tests/discrete_law_longitudinal.py` | result-neutral: the study imports it only through `tests/studies/categorical_longitudinal_common.py`, and no fit, draw, truth or verdict of the study reads it: it holds a binary discrete law this study never draws.. The module list omitted it, so the manifest records no hash for it |
| `mtp-policy-variance` | `tests/discrete_law_longitudinal_multivalue.py` | result-neutral: the study imports it only through `tests/studies/categorical_longitudinal_common.py`, and no fit, draw, truth or verdict of the study reads it: it holds a categorical discrete law this study never draws.. The module list omitted it, so the manifest records no hash for it |
| `score-assessment-compositions` | `tests/studies/targeting_curves.py` | result-neutral: the study imports `tests/studies/score_assessment.py`, whose module scope imports `targeting_curves` for the `score-assessment` laws; the compositions law, scores, learners and fits read none of its names. The module is byte-identical between the run at `0635530b` and this registration, so the bytes that ran are the bytes here, and only the module list missed it |
| `few-cluster-floor-tmle` | `tests/studies/canonical_tmle.py` | result-neutral: the study imports `fitted_rows` from `tests/studies/canonical_cvtmle.py`, which imports `SCENARIO_ESTIMANDS` and `draw_from_seed` from this module. The study passes its own `draw_scenario` and `cleverly_rows` to `fitted_rows`, so no fit of the study calls a function of this module. The module list omitted it, so the manifest records no hash for it |
| `few-cluster-floor-tmle` | `tests/studies/point_study_helpers.py` | result-neutral: `tests/studies/canonical_tmle.py` and `tests/studies/clustered_unequal_cvtmle.py` import `primary_rows` and `initial_estimates` from this module for their own fits. The study calls no function of either module, so no function of this module runs in the study and no result reads it |
| `few-cluster-floor-tmle` | `tests/studies/clustered_unequal_cvtmle.py` | result-neutral: the study imports `size_law_parameters` from `tests/studies/clustered_few_cluster_properties.py`, which imports `tmle_settings` from this module. `size_law_parameters` reads only constants of `tests/studies/clustered_unequal_laws.py`, and no fit of the study calls `tmle_settings` or any other function of this module. The module list omitted it, so the manifest records no hash for it |
| `few-cluster-floor-tmle` | `tests/conftest.py` | result-neutral: `tests/studies/clustered_unequal_cvtmle.py` imports `OracleTreatment` from this module for its own fits. No fit of the study calls a function of that module or constructs `OracleTreatment`, so no result reads this module |
| `few-cluster-floor-cross-fitted-ltmle` | `tests/studies/canonical_tmle.py` | result-neutral: the study imports `fitted_rows` from `tests/studies/canonical_cvtmle.py`, which imports `SCENARIO_ESTIMANDS` and `draw_from_seed` from this module. The study passes its own `draw_scenario` and `cleverly_rows` to `fitted_rows`, so no fit of the study calls a function of this module. The module list omitted it, so the manifest records no hash for it |
| `few-cluster-floor-cross-fitted-ltmle` | `tests/studies/canonical_clustered_tmle.py` | result-neutral: the study imports `tests/studies/clustered_crossfit_ltmle.py`, and that module imports only the constants `IFE_VERSION` and `IFE_SHA256` from this module. No function of this module runs in the study, so no result reads it |
| `few-cluster-floor-cross-fitted-ltmle` | `tests/conftest.py` | result-neutral: the study imports `tests/studies/clustered_crossfit_ltmle.py`, and that module imports only the constants `IFE_VERSION` and `IFE_SHA256` from `tests/studies/canonical_clustered_tmle.py`, which imports this module for its own fits. No function of this module runs in the study, so no result reads it |
| `few-cluster-floor-cross-fitted-ltmle` | `tests/studies/point_study_helpers.py` | result-neutral: `tests/studies/canonical_clustered_tmle.py` and `tests/studies/canonical_tmle.py` import this module for their own fits, and the study reaches them only through the constants of `tests/studies/clustered_crossfit_ltmle.py` and through `fitted_rows`, which runs the study's own sampler and fit. No function of this module runs in the study, so no result reads it |
| `few-cluster-floor-cross-fitted-ltmle` | `tests/studies/clustered_unequal_laws.py` | result-neutral: `tests/studies/few_cluster_floor.py` imports `ExactLongitudinalPropensity` from `tests/studies/clustered_few_cluster_tmle.py`, which imports this module, and that class reads `informative_propensity` from it. No fit of the study constructs `ExactLongitudinalPropensity` or its subclass `ParametricExactPropensity`; only `few-cluster-floor-tmle` does. No result of this study reads this module |
| `few-cluster-floor-stacked` | `tests/studies/canonical_tmle.py` | result-neutral: the study imports `fitted_rows` from `tests/studies/canonical_cvtmle.py`, which imports `SCENARIO_ESTIMANDS` and `draw_from_seed` from this module. The study passes its own `draw_scenario` and `cleverly_rows` to `fitted_rows`, so no fit of the study calls a function of this module. The module list omitted it, so the manifest records no hash for it |
| `few-cluster-floor-stacked` | `tests/studies/point_study_helpers.py` | result-neutral: `tests/studies/canonical_tmle.py` and `tests/studies/clustered_unequal_cvtmle.py` import `primary_rows` and `initial_estimates` from this module for their own fits. The study calls no function of either module, so no function of this module runs in the study and no result reads it |
| `few-cluster-floor-stacked` | `tests/studies/clustered_unequal_cvtmle.py` | result-neutral: the study imports `size_law_parameters` from `tests/studies/clustered_few_cluster_properties.py`, which imports `tmle_settings` from this module. `size_law_parameters` reads only constants of `tests/studies/clustered_unequal_laws.py`, and no fit of the study calls `tmle_settings` or any other function of this module. The module list omitted it, so the manifest records no hash for it |
| `few-cluster-floor-stacked` | `tests/conftest.py` | result-neutral: `tests/studies/clustered_unequal_cvtmle.py` imports `OracleTreatment` from this module for its own fits. No fit of the study calls a function of that module or constructs `OracleTreatment`, so no result reads this module |
| `few-cluster-arm-means` | `tests/studies/canonical_tmle.py` | result-neutral: the study imports `fitted_rows` from `tests/studies/canonical_cvtmle.py`, which imports `SCENARIO_ESTIMANDS` and `draw_from_seed` from this module. The study passes its own `draw_scenario` and `cleverly_rows` to `fitted_rows`, so no fit of the study calls a function of this module. The module list omitted it, so the manifest records no hash for it |
| `few-cluster-arm-means` | `tests/studies/point_study_helpers.py` | result-neutral: `tests/studies/canonical_tmle.py` and `tests/studies/clustered_unequal_cvtmle.py` import `primary_rows` and `initial_estimates` from this module for their own fits. The study calls no function of either module, so no function of this module runs in the study and no result reads it |
| `few-cluster-arm-means` | `tests/studies/clustered_unequal_cvtmle.py` | result-neutral: the study imports `size_law_parameters` from `tests/studies/clustered_few_cluster_properties.py`, which imports `tmle_settings` from this module. `size_law_parameters` reads only constants of `tests/studies/clustered_unequal_laws.py`, and no fit of the study calls `tmle_settings` or any other function of this module. The module list omitted it, so the manifest records no hash for it |
| `few-cluster-arm-means` | `tests/conftest.py` | result-neutral: `tests/studies/clustered_unequal_cvtmle.py` imports `OracleTreatment` from this module for its own fits. No fit of the study calls a function of that module or constructs `OracleTreatment`, so no result reads this module |
| `few-cluster-arm-means-cross-fitted-ltmle` | `tests/conftest.py` | result-neutral: the study imports `tests/studies/few_cluster_arm_means.py` and `tests/studies/few_cluster_arm_means_properties.py`, which its module list hashes, only for the constants `TAGS` and `RED_OWNER` and the pilot sizing functions `expected_floor`, `positive_pass` and `predicted_floor`, which read only `tests/studies/few_cluster_floor.py`. Those modules import this one for the point fits of `few-cluster-arm-means`. Every fit of the study is `tests/studies/few_cluster_floor_ltmle.py`'s, so no function of this module runs in the study and no result reads it |
| `few-cluster-arm-means-cross-fitted-ltmle` | `tests/studies/canonical_clustered_tmle.py` | result-neutral: the study imports `tests/studies/few_cluster_arm_means.py` and `tests/studies/few_cluster_arm_means_properties.py`, which its module list hashes, only for the constants `TAGS` and `RED_OWNER` and the pilot sizing functions `expected_floor`, `positive_pass` and `predicted_floor`, which read only `tests/studies/few_cluster_floor.py`. Those modules import this one for the point fits of `few-cluster-arm-means`. Every fit of the study is `tests/studies/few_cluster_floor_ltmle.py`'s, so no function of this module runs in the study and no result reads it |
| `few-cluster-arm-means-cross-fitted-ltmle` | `tests/studies/canonical_drtmle.py` | result-neutral: the study imports `tests/studies/few_cluster_arm_means.py` and `tests/studies/few_cluster_arm_means_properties.py`, which its module list hashes, only for the constants `TAGS` and `RED_OWNER` and the pilot sizing functions `expected_floor`, `positive_pass` and `predicted_floor`, which read only `tests/studies/few_cluster_floor.py`. Those modules import this one for the point fits of `few-cluster-arm-means`. Every fit of the study is `tests/studies/few_cluster_floor_ltmle.py`'s, so no function of this module runs in the study and no result reads it |
| `few-cluster-arm-means-cross-fitted-ltmle` | `tests/studies/canonical_tmle.py` | result-neutral: the study imports `tests/studies/few_cluster_arm_means.py` and `tests/studies/few_cluster_arm_means_properties.py`, which its module list hashes, only for the constants `TAGS` and `RED_OWNER` and the pilot sizing functions `expected_floor`, `positive_pass` and `predicted_floor`, which read only `tests/studies/few_cluster_floor.py`. Those modules import this one for the point fits of `few-cluster-arm-means`. Every fit of the study is `tests/studies/few_cluster_floor_ltmle.py`'s, so no function of this module runs in the study and no result reads it |
| `few-cluster-arm-means-cross-fitted-ltmle` | `tests/studies/clustered_few_cluster_properties.py` | result-neutral: the study imports `tests/studies/few_cluster_arm_means.py` and `tests/studies/few_cluster_arm_means_properties.py`, which its module list hashes, only for the constants `TAGS` and `RED_OWNER` and the pilot sizing functions `expected_floor`, `positive_pass` and `predicted_floor`, which read only `tests/studies/few_cluster_floor.py`. Those modules import this one for the point fits of `few-cluster-arm-means`. Every fit of the study is `tests/studies/few_cluster_floor_ltmle.py`'s, so no function of this module runs in the study and no result reads it |
| `few-cluster-arm-means-cross-fitted-ltmle` | `tests/studies/clustered_few_cluster_tmle.py` | result-neutral: the study imports `tests/studies/few_cluster_arm_means.py` and `tests/studies/few_cluster_arm_means_properties.py`, which its module list hashes, only for the constants `TAGS` and `RED_OWNER` and the pilot sizing functions `expected_floor`, `positive_pass` and `predicted_floor`, which read only `tests/studies/few_cluster_floor.py`. Those modules import this one for the point fits of `few-cluster-arm-means`. Every fit of the study is `tests/studies/few_cluster_floor_ltmle.py`'s, so no function of this module runs in the study and no result reads it |
| `few-cluster-arm-means-cross-fitted-ltmle` | `tests/studies/clustered_unequal_cvtmle.py` | result-neutral: the study imports `tests/studies/few_cluster_arm_means.py` and `tests/studies/few_cluster_arm_means_properties.py`, which its module list hashes, only for the constants `TAGS` and `RED_OWNER` and the pilot sizing functions `expected_floor`, `positive_pass` and `predicted_floor`, which read only `tests/studies/few_cluster_floor.py`. Those modules import this one for the point fits of `few-cluster-arm-means`. Every fit of the study is `tests/studies/few_cluster_floor_ltmle.py`'s, so no function of this module runs in the study and no result reads it |
| `few-cluster-arm-means-cross-fitted-ltmle` | `tests/studies/clustered_unequal_laws.py` | result-neutral: the study imports `tests/studies/few_cluster_arm_means.py` and `tests/studies/few_cluster_arm_means_properties.py`, which its module list hashes, only for the constants `TAGS` and `RED_OWNER` and the pilot sizing functions `expected_floor`, `positive_pass` and `predicted_floor`, which read only `tests/studies/few_cluster_floor.py`. Those modules import this one for the point fits of `few-cluster-arm-means`. Every fit of the study is `tests/studies/few_cluster_floor_ltmle.py`'s, so no function of this module runs in the study and no result reads it |
| `few-cluster-arm-means-cross-fitted-ltmle` | `tests/studies/few_cluster_floor_stacked.py` | result-neutral: the study imports `tests/studies/few_cluster_arm_means.py` and `tests/studies/few_cluster_arm_means_properties.py`, which its module list hashes, only for the constants `TAGS` and `RED_OWNER` and the pilot sizing functions `expected_floor`, `positive_pass` and `predicted_floor`, which read only `tests/studies/few_cluster_floor.py`. Those modules import this one for the point fits of `few-cluster-arm-means`. Every fit of the study is `tests/studies/few_cluster_floor_ltmle.py`'s, so no function of this module runs in the study and no result reads it |
| `few-cluster-arm-means-cross-fitted-ltmle` | `tests/studies/few_cluster_floor_tmle.py` | result-neutral: the study imports `tests/studies/few_cluster_arm_means.py` and `tests/studies/few_cluster_arm_means_properties.py`, which its module list hashes, only for the constants `TAGS` and `RED_OWNER` and the pilot sizing functions `expected_floor`, `positive_pass` and `predicted_floor`, which read only `tests/studies/few_cluster_floor.py`. Those modules import this one for the point fits of `few-cluster-arm-means`. Every fit of the study is `tests/studies/few_cluster_floor_ltmle.py`'s, so no function of this module runs in the study and no result reads it |
| `few-cluster-arm-means-cross-fitted-ltmle` | `tests/studies/point_study_helpers.py` | result-neutral: the study imports `tests/studies/few_cluster_arm_means.py` and `tests/studies/few_cluster_arm_means_properties.py`, which its module list hashes, only for the constants `TAGS` and `RED_OWNER` and the pilot sizing functions `expected_floor`, `positive_pass` and `predicted_floor`, which read only `tests/studies/few_cluster_floor.py`. Those modules import this one for the point fits of `few-cluster-arm-means`. Every fit of the study is `tests/studies/few_cluster_floor_ltmle.py`'s, so no function of this module runs in the study and no result reads it |
| `projection-methods` | `tests/studies/point_study_helpers.py` | result-neutral: the study imports `tests/studies/drtmle_one_wrong.py` for law L's learners and quadrature (`OffsetLogistic`, `DeclaredOnly`, `CubicLeastSquares`, `CubicLogistic`, `newton_logistic`, `gauss_hermite`, `slow`, `g` and `G_BOUNDS`), and that module imports `primary_rows` and `initial_estimates` from this module for its own `cleverly_rows`. No fit of the study calls either function: the study writes its primary rows itself. The module list omitted it, so the manifest records no hash for it |
| `mtp-tuning-extensions` | `tests/studies/canonical_mtp_pricing.py` | result-neutral: the study imports it only through `tests/studies/mtp_pricing_properties.py`, and no fit, draw, truth or verdict of the study reads it: this study reads only `NOISE_FACTOR` from that module, which the module defines itself, and it never draws a pricing law. The module list omitted it, so the manifest records no hash for it |
| `mtp-tuning-extensions` | `tests/studies/canonical_categorical_ltmle.py` | result-neutral: the study imports it only through `tests/studies/canonical_mtp_pricing.py`, and no fit, draw, truth or verdict of the study reads it: that module reads its R `lmtp` pins, and this study runs no comparator. The module list omitted it, so the manifest records no hash for it |
| `mtp-tuning-extensions` | `tests/studies/categorical_longitudinal_common.py` | result-neutral: the study imports it only through `tests/studies/canonical_categorical_ltmle.py`, and no fit, draw, truth or verdict of the study reads it: it holds the categorical laws of `canonical-categorical-ltmle`, which this study never draws. The module list omitted it, so the manifest records no hash for it |
| `mtp-tuning-extensions` | `tests/studies/canonical_ltmle.py` | result-neutral: the study imports it only through `tests/studies/categorical_longitudinal_common.py`, and no fit, draw, truth or verdict of the study reads it: it re-exports `QuasiBinomialGLM` from `tests/studies/fractional_glm.py`, which the manifest hashes, and its own law is not drawn here. The module list omitted it, so the manifest records no hash for it |
| `mtp-tuning-extensions` | `tests/discrete_law_longitudinal.py` | result-neutral: the study imports it only through `tests/studies/categorical_longitudinal_common.py`, and no fit, draw, truth or verdict of the study reads it: it holds a binary discrete law this study never draws. The module list omitted it, so the manifest records no hash for it |
| `mtp-tuning-extensions` | `tests/discrete_law_longitudinal_multivalue.py` | result-neutral: the study imports it only through `tests/studies/categorical_longitudinal_common.py`, and no fit, draw, truth or verdict of the study reads it: it holds a categorical discrete law this study never draws. The module list omitted it, so the manifest records no hash for it |
| `mtp-pricing-censored` | `tests/studies/mtp_pricing_censored_reference.py` | result-neutral: for the subject run. It builds the R `lmtp` comparator's inputs (X77, TRACKER Study queue item 68) and states the `lmtp` arithmetic in NumPy, and only `reference_sample` calls it. No subject fit, draw, truth or verdict reads it: a declared run of the Python record and the property phase never call `reference_sample`. The module did not exist at the subject run, so the manifest records no hash for it. It does decide the `lmtp` rows, and the reference-only run's `generated_with.reference.input_module_sha256` omits it; the X77 section below states the bytes that drew those inputs |
| `mediation-static` | `tests/studies/mediation_static_reference.py` | result-neutral: for the subject run. It builds the R `medoutcon` comparator's inputs (X135, TRACKER Study queue item 70): the Z-sorted rows, the matched learners' features and the mutation controls, and states `medoutcon`'s TMLE in NumPy; only `reference_sample` calls it. No subject fit, draw, truth or verdict reads it: a declared run of the Python record and the property phase never call `reference_sample`. The module did not exist at the subject run, so the manifest records no hash for it. It does decide the `medoutcon` rows, and the reference-only run's `generated_with.reference.input_module_sha256` omits it; the `medoutcon` section below states the bytes that drew those inputs |
| `eliminated-competing-events` | `tests/studies/eliminated_competing_reference.py` | result-neutral: for the subject run. It builds the R `lmtp` comparator's inputs (X91), and only `reference_sample` calls it. No subject fit, draw, truth or verdict reads it: a declared run of the Python record and the property phase never call `reference_sample`. The module did not exist at the subject run, so the manifest records no hash for it. It does decide the `lmtp` rows, and the reference-only run's `generated_with.reference.input_module_sha256` omits it; the X91 section below states the bytes that drew those inputs |
| `eliminated-competing-events` | `tests/studies/canonical_ltmle_crossfit.py` | result-neutral: the study imports only the four `lmtp` pin constants (`LMTP_VERSION`, `LMTP_SOURCE_COMMIT`, `LMTP_TARBALL_SHA256`, `R_BASE_IMAGE`) for the comparator's `REFERENCE_METADATA`. No subject fit, draw, truth or verdict reads them. The module list omitted it at the run, so the manifest records no hash for it |
| `two-phase-tmle` | `tests/studies/two_phase_txshift_reference.py` | result-neutral: for the subject run. It builds the R `txshift` comparator's inputs (X7 study S3), and only `reference_sample` calls it. No subject fit, draw, truth or verdict of the committed run reads it: a declared run of the Python record and the property phase never call `reference_sample`. The module did not exist at the subject run, so the manifest records no hash for it. It does decide the `txshift` rows, and the reference-only run's `generated_with.reference.input_module_sha256` omits it; the X7 S3 section below states the bytes that drew those inputs |
| `two-phase-tmle-small` | `tests/studies/two_phase_txshift_reference.py` | result-neutral: for the subject run. It builds the R `txshift` comparator's inputs (X7 study S3), and only `reference_sample` calls it. No subject fit, draw, truth or verdict of the committed run reads it: a declared run of this reporting record (which imports it only through `tests/studies/two_phase_tmle.py`) and the property phase never call `reference_sample`. The module did not exist at the subject run, so the manifest records no hash for it. It does decide the `txshift` rows, and the reference-only run's `generated_with.reference.input_module_sha256` omits it; the X7 S3 section below states the bytes that drew those inputs |
| `learner-assessment-families` | `tests/studies/_learner_assessment_dose_laws.py` | result-neutral: the study imports it only inside `small_super_learner` and `lm_hazard_learner` of `tests/studies/_learner_assessment_longitudinal_laws.py`, which the manifest hashes. Neither function runs in this study: its only call into that module is `mechanism_super_learner`, which builds its library from scikit-learn and `cleverly` alone. No fit, draw, truth or verdict of the study reads it. The module list omitted it, so the manifest records no hash for it |
| `learner-assessment-longitudinal` | `tests/studies/_learner_assessment_cells.py` | result-neutral: the declared run at `b31ed819` imported this module (`_rung_readings`, through `_learner_assessment_longitudinal_cells`), and its bytes are unchanged since that commit (`git diff b31ed819 -- tests/studies/_learner_assessment_cells.py` is empty). The `StudyRecord`'s `modules` list omitted it, so the manifest records no hash for bytes that did run. Add it to the list when the study is next regenerated |
| `learner-assessment-longitudinal` | `tests/studies/_learner_assessment_dose_laws.py` | result-neutral: the declared run at `b31ed819` imported this module (`super_learner` and `hazard_learner`, through `_learner_assessment_longitudinal_laws`), and its bytes are unchanged since that commit (`git diff b31ed819 -- tests/studies/_learner_assessment_dose_laws.py` is empty). The `StudyRecord`'s `modules` list omitted it, so the manifest records no hash for bytes that did run. Add it to the list when the study is next regenerated |
| `learner-assessment-longitudinal` | `tests/studies/_learner_assessment_dose_rules.py` | result-neutral: the declared run at `b31ed819` imported this module (the shared rule helpers, through `_learner_assessment_longitudinal_rules`), and its bytes are unchanged since that commit (`git diff b31ed819 -- tests/studies/_learner_assessment_dose_rules.py` is empty). The `StudyRecord`'s `modules` list omitted it, so the manifest records no hash for bytes that did run. Add it to the list when the study is next regenerated |
| `learner-assessment-longitudinal` | `tests/studies/_learner_assessment_laws.py` | result-neutral: the declared run at `b31ed819` imported this module (through `_learner_assessment_cells` and `_learner_assessment_dose_laws`), and its bytes are unchanged since that commit (`git diff b31ed819 -- tests/studies/_learner_assessment_laws.py` is empty). The `StudyRecord`'s `modules` list omitted it, so the manifest records no hash for bytes that did run. Add it to the list when the study is next regenerated |

## Descriptive manifest text

A manifest's `configuration` block can also carry a descriptive string that no computation reads.
When the study module corrects such a string, the manifest keeps the text written at generation
time, for the same reason it keeps a recorded hash. Add a row to the table below for each such
correction. The row states the correction and why it leaves every artifact unchanged. Remove the
row when you regenerate the study. No test parses this table. The gated table above keeps its own
header.

| study | manifest field | correction | judgement |
| --- | --- | --- | --- |
| `adaptive-tmle-selective` | `configuration.learners` | The [manifest](adaptive_tmle_selective/manifest.json) says NNLS for the outcome. In both S6 forms at `65a9ed7f`, `flexible_learners` left regression weights on `auto`, which resolved to `cc_ls`. | Result-neutral description change. No computation reads this string. The study module now describes the solver that ran. All recorded artifacts remain unchanged. |
| `blip-projection-ladder` | [`configuration.learners`](blip_projection_ladder/manifest.json) | `thread_count=1` describes training. Prediction omitted the argument and used the backend default. | result-neutral. Only the learner description changed. See [module edits](#study-module-edits-after-a-run). |
| `blip-projection` | [`configuration.learners.learned`](blip_projection/manifest.json) | `thread_count=1` describes training. Prediction omitted the argument and used the backend default. | result-neutral. Only the learner description changed. See [module edits](#study-module-edits-after-a-run). |
| `canonical-drtmle` | `configuration.source_law` | the manifest says `Benkeser et al. (2017), Section 4`. The study module now says `Section 5.1`, the section of the published article that states the simulation law. Section 4 of that article is doubly robust inference by one-step estimation | result-neutral: a descriptive string that no computation reads. The law is `draw_from_seed`, which did not change, so every artifact is unchanged. The manifest keeps the text written at generation time |
| `ovb-limit-coverage` | `configuration.primary_row` | the manifest says `std_error = (lower - ci_lower) / z_0.95 for a lower end and (ci_upper - upper) / z_0.95 for an upper end`. The study module now says the influence standard error of the end's curve, which reproduces the reported one-sided limit under the estimate's interval rule | result-neutral: the two are the same number for the run, whose limit was the end minus or plus `z_0.95` standard errors. "Study module edits after a run" above records the refit evidence |
| `omitted-variable-bound-se` | `configuration.primary_row` | the manifest says `std_error = (lower - ci_lower) / z_0.95 for a lower bound and (ci_upper - upper) / z_0.95 for an upper bound`. The study module now says the influence standard error of the bound's curve, which reproduces the reported one-sided limit under the estimate's interval rule | result-neutral: the two are the same number for the run, whose limit was the bound minus or plus `z_0.95` standard errors. "Study module edits after a run" above records the refit evidence |
| `default-simultaneous-bands` | `configuration.primary_fit`, `configuration.band_cells` | the manifest of the band-finite-sample complete rerun says `1000 rademacher draws` and `the engine's default draws (1000 point, 2000 sequential), rademacher multipliers`, the text the study module carried when the rerun ran. The band that ran is the default band: the Mammen multiplier at 10,000 draws on the logit scale, which `tests/canonical/default_bands/band_rerun/complete-rerun.json` records through the plan it hashes (`default_band` in `tests/canonical/band-rerun-plan.json`). The study module now says so | result-neutral: descriptive strings that no computation reads. The draws, the kind and the scale came from the engine defaults the rerun used, and every artifact is the rerun's. The manifest keeps the text written at generation time |
| `multi-arm-mar-drtmle` | `configuration.n_multiplier` | the manifest of the band-finite-sample complete rerun records `n_multiplier: 1000` and names no multiplier kind. The band that ran is the Mammen multiplier at the study's pinned 1,000 draws on the logit scale, which `tests/canonical/drtmle_mar_multi_arm/band_rerun/complete-rerun.json` records through the plan it hashes (`default_band` in `tests/canonical/band-rerun-plan.json`; the pinned draw count is the study's own). The study's properties docstring now says so | result-neutral: the draw count is the one that ran, and the kind and scale are the engine defaults the rerun used, so every artifact is the rerun's. The manifest keeps the text written at generation time |
| `composite-missing-drtmle` | `configuration.n_multiplier` | the manifest of the band-finite-sample complete rerun records `n_multiplier: 1000` and names no multiplier kind. The band that ran is the Mammen multiplier at the study's pinned 1,000 draws on the logit scale, which `tests/canonical/drtmle_composite/band_rerun/complete-rerun.json` records through the plan it hashes (`default_band` in `tests/canonical/band-rerun-plan.json`; the pinned draw count is the study's own) | result-neutral: the draw count is the one that ran, and the kind and scale are the engine defaults the rerun used, so every artifact is the rerun's. The manifest keeps the text written at generation time |
| `drtmle-foldwise-n1500` | `study` | the manifest says "DR-TMLE fold-wise default on the RM18 binary draws". The record's `name` now says "DR-TMLE fold-wise default on the binary complete-data law at 1,500 observations", which drops an internal label | result-neutral: `tests/studies/evidence/manifest.py` writes the record's `name` as `study`, and no computation reads it. The manifest keeps the text written at generation time |

## Study module edits after a run

A manifest's `study_module_sha256` block records the Python modules that ran. No test gates those
hashes against the working tree. A result-neutral edit to such a module therefore fails nothing.
Record the edit in the table below, so that a reader who compares the hashes finds the reason.
Remove the row when you regenerate the study. No test parses this table.

| study | source | recorded | current | judgement |
| --- | --- | --- | --- | --- |
| `adaptive-iptw` | `tests/studies/adaptive_iptw_properties.py` | `5ba6bad06c720e2b00cf143cad998fe84dc404f12f77032b9eab53c541308719` | `8f59d26d2e5de120a7c50ec5ed4cc5abfc3ae9d8fc708881f4da0a0bdc8b6aab` | X385 readers. The declared diagnostic explicitly reads the same plug-in quantities. No recorded draw is rewritten. |
| `adaptive-iptw-regime-missing-crossfit` | `tests/studies/adaptive_iptw_properties.py` | `5ba6bad06c720e2b00cf143cad998fe84dc404f12f77032b9eab53c541308719` | `8f59d26d2e5de120a7c50ec5ed4cc5abfc3ae9d8fc708881f4da0a0bdc8b6aab` | X385 readers. The declared diagnostic explicitly reads the same plug-in quantities. No recorded draw is rewritten. |
| `adaptive-iptw-repeats` | `tests/studies/adaptive_iptw_properties.py` | `5ba6bad06c720e2b00cf143cad998fe84dc404f12f77032b9eab53c541308719` | `8f59d26d2e5de120a7c50ec5ed4cc5abfc3ae9d8fc708881f4da0a0bdc8b6aab` | X385 readers. The declared diagnostic explicitly reads the same plug-in quantities. No recorded draw is rewritten. |
| `band-t-reference` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `band-t-reference-held-out` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `band-t-reference-stochastic` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `boundary-node-ltmle` | `tests/studies/canonical_ltmle.py` | `a62ab3cbba09d59968723362a060e1d846ea51240ed8a71819ac7d7a11254d10` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `canonical-categorical-ltmle-crossfit` | `tests/studies/canonical_ltmle.py` | `d1adf8f5df9fdaca29eb3d21367e0e479ed669bd572d7b824acf459d4b8b0bbd` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `canonical-ltmle` | `tests/studies/canonical_ltmle.py` | `db44a0fabb57fc19f37e94b9229f1f425de28745d6b109d4d1600eb60d0678f1` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `canonical-ltmle-competing` | `tests/studies/canonical_ltmle.py` | `db44a0fabb57fc19f37e94b9229f1f425de28745d6b109d4d1600eb60d0678f1` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `canonical-ltmle-competing-crossfit` | `tests/studies/canonical_ltmle.py` | `d1adf8f5df9fdaca29eb3d21367e0e479ed669bd572d7b824acf459d4b8b0bbd` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `canonical-ltmle-crossfit` | `tests/studies/canonical_ltmle.py` | `d1adf8f5df9fdaca29eb3d21367e0e479ed669bd572d7b824acf459d4b8b0bbd` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `canonical-ltmle-survival` | `tests/studies/canonical_ltmle.py` | `db44a0fabb57fc19f37e94b9229f1f425de28745d6b109d4d1600eb60d0678f1` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `canonical-ltmle-survival-crossfit` | `tests/studies/canonical_ltmle.py` | `d1adf8f5df9fdaca29eb3d21367e0e479ed669bd572d7b824acf459d4b8b0bbd` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `clustered-cross-fitted-ltmle` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `clustered-few-cluster-tmle` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `cross-fitted-longitudinal-msm` | `tests/studies/canonical_ltmle.py` | `fa6fb1791c08f2ab67ed672b5d225d9fe213b705e7cd23e683fec7a3d3c147f9` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `cumulative-bound-omission` | `tests/studies/canonical_ltmle.py` | `504fe67fb090a1ff4ecc826d7af0f6f169d39a6dc32678d0fdb2ca79d9bd5cd6` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `deep-ltmle-stack` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `default-simultaneous-bands` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `eliminated-competing-events` | `tests/studies/canonical_ltmle.py` | `fa6fb1791c08f2ab67ed672b5d225d9fe213b705e7cd23e683fec7a3d3c147f9` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `evalue-limit-coverage` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `few-cluster-adaptive-learners` | `tests/studies/canonical_ltmle.py` | `4ecd6073268f685845e439284aa4aab7fc8a1036e72ca38c631e0fc6ebd316c9` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `few-cluster-arm-means` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `few-cluster-arm-means-cross-fitted-ltmle` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `few-cluster-cross-fitted-ltmle` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `few-cluster-floor-cross-fitted-ltmle` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `few-cluster-floor-stacked` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `few-cluster-floor-tmle` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `few-cluster-longitudinal-designs` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `few-cluster-longitudinal-msm` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `few-cluster-point-estimands` | `tests/studies/_learned_rule_law.py` | `e2db2a8cf5db1850c1d484f41fe2fd081a2ccf83c464abfcad0f093da840d7ab` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `few-cluster-point-estimands` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `fold-evaluated-strata` | `tests/studies/_learned_rule_law.py` | `e2db2a8cf5db1850c1d484f41fe2fd081a2ccf83c464abfcad0f093da840d7ab` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `fold-evaluated-strata` | `tests/studies/fold_evaluated_strata_properties.py` | `e0f319a5fa8efe7911a1be54c98058499d96b0714c3435b2606087438ede7e91` | `8794fe27ba582677214df83983303f8871be1b804ad5562a21f86a68c1523545` | X385 readers. The declared diagnostic explicitly reads the same plug-in quantities. No recorded draw is rewritten. |
| `full-refit-bootstrap-and-derived-contrasts` | `tests/studies/canonical_ltmle.py` | `db44a0fabb57fc19f37e94b9229f1f425de28745d6b109d4d1600eb60d0678f1` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `in-sample-design-width-longitudinal` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `known-node-mechanisms` | `tests/studies/canonical_ltmle.py` | `db44a0fabb57fc19f37e94b9229f1f425de28745d6b109d4d1600eb60d0678f1` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `learned-regimen-fold-covariance` | `tests/studies/_learned_rule_law.py` | `6b80c9d430eee835e06358e594a2d3942526888d72346a9910dc1a0fcb46b7ac` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-regimen-ltmle` | `tests/studies/_learned_rule_law.py` | `c1d481a71a7eb36730712ddb1e7016ddc2e95e48b5e88aff5e119518f3151ef0` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-regimen-ltmle-three-node` | `tests/studies/_learned_rule_law.py` | `e2db2a8cf5db1850c1d484f41fe2fd081a2ccf83c464abfcad0f093da840d7ab` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-regimen-ltmle-three-node-adaptive` | `tests/studies/_learned_rule_law.py` | `e2db2a8cf5db1850c1d484f41fe2fd081a2ccf83c464abfcad0f093da840d7ab` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-arms` | `tests/studies/_learned_rule_law.py` | `b5ac84993710a463f4f118b8a4adb61e3895b7d749925a04802f75b4ebfa5225` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-compositions` | `tests/studies/_learned_rule_law.py` | `b5ac84993710a463f4f118b8a4adb61e3895b7d749925a04802f75b4ebfa5225` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-contrast` | `tests/studies/_learned_rule_law.py` | `c1d481a71a7eb36730712ddb1e7016ddc2e95e48b5e88aff5e119518f3151ef0` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-contrast-comparators` | `tests/studies/_learned_rule_law.py` | `e2db2a8cf5db1850c1d484f41fe2fd081a2ccf83c464abfcad0f093da840d7ab` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-cvtmle` | `tests/studies/_learned_rule_law.py` | `37d69cfb37bf08e4ced0f5b40e052ebdcbd674c7c852ebeae10c537dfa884957` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-cvtmle-boundary` | `tests/studies/_learned_rule_law.py` | `37d69cfb37bf08e4ced0f5b40e052ebdcbd674c7c852ebeae10c537dfa884957` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-ep` | `tests/studies/_learned_rule_law.py` | `b5ac84993710a463f4f118b8a4adb61e3895b7d749925a04802f75b4ebfa5225` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-ep` | `tests/studies/_learned_rule_optimal_law.py` | `c3f19cd0f97834cf3a04ae69c5f3b7aa1e5679b98d6fc5759fefc82fcf2cb711` | `f0e5e4d8e6b7076054c69eb860b7d49c2d057332c929193f5d20d4b41cf58571` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-ep-declared` | `tests/studies/_learned_rule_law.py` | `e2db2a8cf5db1850c1d484f41fe2fd081a2ccf83c464abfcad0f093da840d7ab` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-ep-declared` | `tests/studies/_learned_rule_optimal_law.py` | `c3f19cd0f97834cf3a04ae69c5f3b7aa1e5679b98d6fc5759fefc82fcf2cb711` | `f0e5e4d8e6b7076054c69eb860b7d49c2d057332c929193f5d20d4b41cf58571` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-fold-covariance` | `tests/studies/_learned_rule_law.py` | `6b80c9d430eee835e06358e594a2d3942526888d72346a9910dc1a0fcb46b7ac` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-fold-covariance` | `tests/studies/_learned_rule_optimal_law.py` | `c3f19cd0f97834cf3a04ae69c5f3b7aa1e5679b98d6fc5759fefc82fcf2cb711` | `f0e5e4d8e6b7076054c69eb860b7d49c2d057332c929193f5d20d4b41cf58571` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-in-sample` | `tests/studies/_learned_rule_in_sample_law.py` | `b2998600710014186b29498fd6da9ce01666ed02d58467166b2ea5172a7557fa` | `f630a80f7fd9a92a35c4fff8e785a69c71c5fa723b4958ed4ec5d1215fc219b0` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-in-sample` | `tests/studies/_learned_rule_law.py` | `c1d481a71a7eb36730712ddb1e7016ddc2e95e48b5e88aff5e119518f3151ef0` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-in-sample` | `tests/studies/learned_rule_in_sample.py` | `af872fb4ad7f80f0227fb0790cb40084faf7488e29d48a77012392b83b36078d` | `8ce5a6cd2c5116ed87cff182b7ac48a2f0e98a76d8522a4856dcfe0370cc24ca` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-in-sample` | `tests/studies/learned_rule_in_sample_properties.py` | `9ae46c7a6c07fafff55609a5d59347da034debce44f7e48221cd51350719dd8f` | `7233174ad49879ae52ca02d05870e9d6d17450304d4876a582b2ca3b5818c239` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-intermediate` | `tests/studies/_learned_rule_law.py` | `c1d481a71a7eb36730712ddb1e7016ddc2e95e48b5e88aff5e119518f3151ef0` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-learners` | `tests/studies/_learned_rule_law.py` | `190f9827d9787081034a2ae067a9998891ea8cfdfb108d3337a25ed36b4af5cb` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-optimal-compositions` | `tests/studies/_learned_rule_in_sample_law.py` | `b2998600710014186b29498fd6da9ce01666ed02d58467166b2ea5172a7557fa` | `f630a80f7fd9a92a35c4fff8e785a69c71c5fa723b4958ed4ec5d1215fc219b0` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-optimal-compositions` | `tests/studies/_learned_rule_law.py` | `e2db2a8cf5db1850c1d484f41fe2fd081a2ccf83c464abfcad0f093da840d7ab` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-optimal-compositions` | `tests/studies/_learned_rule_optimal_law.py` | `c3f19cd0f97834cf3a04ae69c5f3b7aa1e5679b98d6fc5759fefc82fcf2cb711` | `f0e5e4d8e6b7076054c69eb860b7d49c2d057332c929193f5d20d4b41cf58571` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-optimal-regret` | `tests/studies/_learned_rule_law.py` | `6b80c9d430eee835e06358e594a2d3942526888d72346a9910dc1a0fcb46b7ac` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-optimal-regret` | `tests/studies/_learned_rule_optimal_law.py` | `c3f19cd0f97834cf3a04ae69c5f3b7aa1e5679b98d6fc5759fefc82fcf2cb711` | `f0e5e4d8e6b7076054c69eb860b7d49c2d057332c929193f5d20d4b41cf58571` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-optimal-value` | `tests/studies/_learned_rule_law.py` | `c1d481a71a7eb36730712ddb1e7016ddc2e95e48b5e88aff5e119518f3151ef0` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-optimal-value` | `tests/studies/_learned_rule_optimal_law.py` | `c3f19cd0f97834cf3a04ae69c5f3b7aa1e5679b98d6fc5759fefc82fcf2cb711` | `f0e5e4d8e6b7076054c69eb860b7d49c2d057332c929193f5d20d4b41cf58571` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-optimal-value` | `tests/studies/learned_rule_optimal_value.py` | `0a5741fbc47e0c5bcbd1c6beb0e09b35777556c28711c0d7e12d251561a02668` | `9aade0d0b8b627ddc5a8c94911646f1293fce10499e3e1ef5437f368a51bd0a1` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-optimal-value` | `tests/studies/learned_rule_optimal_value_properties.py` | `3152686f64986d798581073a6b161c2eb6dbbbb3bf2f92f4df8a7fee29359ea0` | `5496f06a43a3f568d79bdc7d415bd2448603cb2f8462284bc5351259162baa79` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-ovb-limits` | `tests/studies/_learned_rule_law.py` | `e2db2a8cf5db1850c1d484f41fe2fd081a2ccf83c464abfcad0f093da840d7ab` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-ovb-limits` | `tests/studies/_learned_rule_optimal_law.py` | `c3f19cd0f97834cf3a04ae69c5f3b7aa1e5679b98d6fc5759fefc82fcf2cb711` | `f0e5e4d8e6b7076054c69eb860b7d49c2d057332c929193f5d20d4b41cf58571` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-ovb-limits` | `tests/studies/_learned_rule_ovb_limits_law.py` | `29e868161635b451585290041c78b070f5cbd17999c10535a5aa9c1137d02ecb` | `52718992917352babe4ebb30dfa7c5e997b46332cc92bb71f71f0b1ca07f0f9d` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-ovb-limits` | `tests/studies/_learned_rule_strata_law.py` | `44a19286809afe234f89adb0a68dc638eba0b097f58c28233f82fe11f13c4073` | `9c26f7d2425350887d130751247e1cd4106cda091413e79e4059c5d16cc691ae` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-ovb-limits` | `tests/studies/learned_rule_ovb_limits.py` | `fbc230111bf57b9c2d9411d775d8cb25525848045a1fecfd778de48d8c210ac0` | `383f651677600038857c128499018d9ddf44deb275ef0dce8a9d7c3b77e44b1b` | result-neutral for the X385 reading of the committed rows only. The primary reader keeps the point and spread when a constant level withholds limits. It preserves every published truth-test verdict. |
| `learned-rule-ovb-limits` | `tests/studies/learned_rule_ovb_limits_properties.py` | `a54fe1a8329c5569c3209d88cc95a90768542ba95dd4475fce94c1dfd9fc6c66` | `d94fb502fab7ede6738acd3c235cdfc37557e2f110edd760eb306e18d2ae09ee` | result-neutral for the X385 reading of the committed rows only. The count and diagnostic readings use new draw flags. Recomputing the committed cells preserves both verdict columns. |
| `learned-rule-split-mean` | `tests/studies/_learned_rule_law.py` | `c8afd96bc3bc930ba06cb0148c0b8c8c02f745b3c015ecee3b3c75c7d61924df` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-stacked` | `tests/studies/_learned_rule_law.py` | `e2db2a8cf5db1850c1d484f41fe2fd081a2ccf83c464abfcad0f093da840d7ab` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-strata` | `tests/studies/_learned_rule_law.py` | `190f9827d9787081034a2ae067a9998891ea8cfdfb108d3337a25ed36b4af5cb` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-strata` | `tests/studies/_learned_rule_strata_law.py` | `44a19286809afe234f89adb0a68dc638eba0b097f58c28233f82fe11f13c4073` | `9c26f7d2425350887d130751247e1cd4106cda091413e79e4059c5d16cc691ae` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-strata` | `tests/studies/learned_rule_strata.py` | `825145621c7a5907cbfb42f34a13789ff3a80a13f63e2c0faf024704c1c1dfd3` | `d58ac394f94103283e3edf8927d09e67ff48f50c0af5eb882b0a493686138147` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `learned-rule-strata` | `tests/studies/learned_rule_strata_properties.py` | `5dddb0c8db5c748d7d17839815d6305929cefab396e765790423198cbaf4927f` | `2a3ab685287598e00f481028243987c4ff6196671e7a17d8bd75b44d6d6b982b` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `longitudinal-mtp` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `longitudinal-repeated-crossfit` | `tests/studies/canonical_ltmle.py` | `fa6fb1791c08f2ab67ed672b5d225d9fe213b705e7cd23e683fec7a3d3c147f9` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `longitudinal-repeated-ipsi` | `tests/studies/canonical_ltmle.py` | `fa6fb1791c08f2ab67ed672b5d225d9fe213b705e7cd23e683fec7a3d3c147f9` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `longitudinal-repeated-outcome` | `tests/studies/canonical_ltmle.py` | `fa6fb1791c08f2ab67ed672b5d225d9fe213b705e7cd23e683fec7a3d3c147f9` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `longitudinal-repeated-sdr` | `tests/studies/canonical_ltmle.py` | `fa6fb1791c08f2ab67ed672b5d225d9fe213b705e7cd23e683fec7a3d3c147f9` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `longitudinal-repeated-sdr` | `tests/studies/canonical_sdr_repeated.py` | `39447bf9ff3e19e94ef42e602282c0130081cca76b3843dabc2079eb7f5c6d84` | `e0c0a161a11481da82c928e16b555d41eef795acc013802b421d96c55d95bcb4` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `longitudinal-repeated-sdr` | `tests/studies/sdr_repeated_properties.py` | `ba30049415b469555128432630a6183b0fe4e4193eba4b78c633d1df5e3f1a3d` | `1522a8ddc0fbd3e5e71a3469430058b2b17c1b53b1d9cdc163c2e71c2fd7111b` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `longitudinal-sdr` | `tests/studies/canonical_ltmle.py` | `a62ab3cbba09d59968723362a060e1d846ea51240ed8a71819ac7d7a11254d10` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `mtp-boundaries` | `tests/studies/canonical_ltmle.py` | `a62ab3cbba09d59968723362a060e1d846ea51240ed8a71819ac7d7a11254d10` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `mtp-density-tails` | `tests/studies/canonical_ltmle.py` | `a62ab3cbba09d59968723362a060e1d846ea51240ed8a71819ac7d7a11254d10` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `mtp-pricing` | `tests/studies/canonical_ltmle.py` | `a62ab3cbba09d59968723362a060e1d846ea51240ed8a71819ac7d7a11254d10` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `mtp-pricing-censored` | `tests/studies/canonical_ltmle.py` | `a62ab3cbba09d59968723362a060e1d846ea51240ed8a71819ac7d7a11254d10` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `mtp-tuning` | `tests/studies/canonical_ltmle.py` | `a62ab3cbba09d59968723362a060e1d846ea51240ed8a71819ac7d7a11254d10` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `option-markov-order` | `tests/studies/canonical_ltmle.py` | `a62ab3cbba09d59968723362a060e1d846ea51240ed8a71819ac7d7a11254d10` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `option-stopping-ltmle` | `tests/studies/canonical_ltmle.py` | `a62ab3cbba09d59968723362a060e1d846ea51240ed8a71819ac7d7a11254d10` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `outcome-floor-targeting` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `ovb-limit-default-level` | `tests/studies/_learned_rule_law.py` | `e2db2a8cf5db1850c1d484f41fe2fd081a2ccf83c464abfcad0f093da840d7ab` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `ovb-limit-default-level` | `tests/studies/_learned_rule_optimal_law.py` | `c3f19cd0f97834cf3a04ae69c5f3b7aa1e5679b98d6fc5759fefc82fcf2cb711` | `f0e5e4d8e6b7076054c69eb860b7d49c2d057332c929193f5d20d4b41cf58571` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `ovb-limit-default-level` | `tests/studies/_learned_rule_ovb_limits_law.py` | `29e868161635b451585290041c78b070f5cbd17999c10535a5aa9c1137d02ecb` | `52718992917352babe4ebb30dfa7c5e997b46332cc92bb71f71f0b1ca07f0f9d` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `ovb-limit-default-level` | `tests/studies/_learned_rule_strata_law.py` | `44a19286809afe234f89adb0a68dc638eba0b097f58c28233f82fe11f13c4073` | `9c26f7d2425350887d130751247e1cd4106cda091413e79e4059c5d16cc691ae` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `ovb-limit-plain` | `tests/studies/_learned_rule_law.py` | `e2db2a8cf5db1850c1d484f41fe2fd081a2ccf83c464abfcad0f093da840d7ab` | `47020071a0bb5eaeed162f9aff242feae1ea66d30253fcddc973a250da67e6d9` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `ovb-limit-plain` | `tests/studies/_learned_rule_optimal_law.py` | `c3f19cd0f97834cf3a04ae69c5f3b7aa1e5679b98d6fc5759fefc82fcf2cb711` | `f0e5e4d8e6b7076054c69eb860b7d49c2d057332c929193f5d20d4b41cf58571` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `ovb-limit-plain` | `tests/studies/_learned_rule_ovb_limits_law.py` | `5f66cdb7a0dbab6b00a10e17008d2689992b672f56558be58e9b993543e94a38` | `52718992917352babe4ebb30dfa7c5e997b46332cc92bb71f71f0b1ca07f0f9d` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `ovb-limit-plain` | `tests/studies/_learned_rule_strata_law.py` | `44a19286809afe234f89adb0a68dc638eba0b097f58c28233f82fe11f13c4073` | `9c26f7d2425350887d130751247e1cd4106cda091413e79e4059c5d16cc691ae` | X385 readers. The shared reader keeps constant levels as misses with their spread. New fits can change counts or coverage. No recorded draw is rewritten. |
| `point-survival-curve` | `tests/studies/canonical_ltmle.py` | `fa6fb1791c08f2ab67ed672b5d225d9fe213b705e7cd23e683fec7a3d3c147f9` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `point-survival-curve-crossfit` | `tests/studies/canonical_ltmle.py` | `3f15ff47823c8ff791fca05d12511f53786e4d89ad7bac4f954e5d735656ad6c` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `point-survival-hazard` | `tests/studies/canonical_ltmle.py` | `fa6fb1791c08f2ab67ed672b5d225d9fe213b705e7cd23e683fec7a3d3c147f9` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `point-treatment-survival` | `tests/studies/canonical_ltmle.py` | `fa6fb1791c08f2ab67ed672b5d225d9fe213b705e7cd23e683fec7a3d3c147f9` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `point-treatment-survival-crossfit` | `tests/studies/canonical_ltmle.py` | `db44a0fabb57fc19f37e94b9229f1f425de28745d6b109d4d1600eb60d0678f1` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `point-treatment-survival-policies` | `tests/studies/canonical_ltmle.py` | `db44a0fabb57fc19f37e94b9229f1f425de28745d6b109d4d1600eb60d0678f1` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `policy-point-mtp` | `tests/studies/canonical_ltmle.py` | `a62ab3cbba09d59968723362a060e1d846ea51240ed8a71819ac7d7a11254d10` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `separable-effects` | `tests/studies/canonical_ltmle.py` | `fa6fb1791c08f2ab67ed672b5d225d9fe213b705e7cd23e683fec7a3d3c147f9` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `stochastic-categorical-ltmle` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `survival-node-bounds` | `tests/studies/canonical_ltmle.py` | `fa6fb1791c08f2ab67ed672b5d225d9fe213b705e7cd23e683fec7a3d3c147f9` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `thin-node-supplement` | `tests/studies/canonical_ltmle.py` | `504fe67fb090a1ff4ecc826d7af0f6f169d39a6dc32678d0fdb2ca79d9bd5cd6` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `thin-node-supplement` | `tests/studies/canonical_thin_node_supplement.py` | `cb24929de0b75b7203c49ec8a9c429315d53c476abd75fdc3c77d18828b06026` | `3aab9c8343c12d15ae6baeee30126c27f77089cb0f97cf79c6b3a5b19d2654c7` | X385 readers. Constant levels retain arm-specific spreads and miss coverage. A new draw can change width or coverage. No recorded draw is rewritten. |
| `thin-node-supplement` | `tests/studies/thin_node_supplement.py` | `1448d9ef78ad7e307287ab11e553a420b518446585c8a9eed88f74c40dc9d1cd` | `20819eb92de9f183e19c4ad67c0cdd4710f62f0571f4a4dafc558ae5fbd085de` | X385 readers. Constant levels retain arm-specific spreads and miss coverage. A new draw can change width or coverage. No recorded draw is rewritten. |
| `thin-node-supplement` | `tests/studies/thin_node_supplement_properties.py` | `318d3d01099b41c0e26b0977998586d2eb28333a56341e8d4bc1dd6b056dde50` | `e3575ab9523e198a297c4a41f79410afd702f9ef8b24a9cf50c58b5ef1a83fbe` | result-neutral for the X385 reading of the committed rows only. The count and diagnostic readings use new draw flags. Recomputing the committed cells preserves both verdict columns. |
| `vector-mtp` | `tests/studies/canonical_ltmle.py` | `a62ab3cbba09d59968723362a060e1d846ea51240ed8a71819ac7d7a11254d10` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `weighted-ltmle` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `weighted-ltmle-crossfit` | `tests/studies/canonical_ltmle.py` | `38549ae22bb68f170bd78174fbd9e04ad663dd67c6da0c95e06df32ff2903a74` | `a2df893c56b222776ee6bc96a8507890a1a4654f9312582aae3f259acd34e59f` | X385 readers. Regimen rows now use the shared limits. Constant levels can change coverage on a new fit. No recorded draw is rewritten. |
| `blip-projection-ladder` | `tests/studies/blip_projection.py` | `cf63a6695671e4fb144567f2d39fa47ed230bb60e6f00a49c217fe35d47eec5b` | `43461e760c5e23e1f3f4c30e199dc5bc91f6332c4b791935a74c8cf99beabe48` | result-neutral for the last edit, which takes `4190c923` to `43461e76`: only the adapter docstring and [learner description](#descriptive-manifest-text) changed, and no call changed. The recorded hash is older than four earlier edits, which this row does not judge: `c7defe05ecc` (registration, names and the law of paired rows), `91e81833804` (paired rows read against zero), `a4e33092aa4` (the method that the features-only control patches) and `c28c9754392` (a control follows the leverage correction). |
| `blip-projection` | `tests/studies/blip_projection.py` | `cf63a6695671e4fb144567f2d39fa47ed230bb60e6f00a49c217fe35d47eec5b` | `43461e760c5e23e1f3f4c30e199dc5bc91f6332c4b791935a74c8cf99beabe48` | result-neutral for the last edit, which takes `4190c923` to `43461e76`: only the adapter docstring and [learner description](#descriptive-manifest-text) changed, and no call changed. The recorded hash is older than four earlier edits, which this row does not judge: `c7defe05ecc` (registration, names and the law of paired rows), `91e81833804` (paired rows read against zero), `a4e33092aa4` (the method that the features-only control patches) and `c28c9754392` (a control follows the leverage correction). |
| `survival-node-bounds` | `tests/studies/canonical_survival_node_bounds.py` | `ea093f275f5f00b8877edcec97c0d18924b6606380d823014e5f9716a54babfd` | `f3b0ec41c2fecc1ea5a228c07e1a6ee32d3d3a8a1f33da6c2b941fd4c43d1127` | result-neutral: the module docstring now says that the run has finished and the study is registered with its comparator pending. The record drops `comparison_overrides`, and a comment keeps the override for the change that runs the comparator. Only a paired comparison reads the override, and no comparator ran, so no row of this study reads it. Python does not read a docstring or a comment for any value the study computes |
| `survival-node-bounds` | `tests/studies/survival_node_bounds_properties.py` | `e48974690bb7d28589faa739214f2bec0ad5df83d83bd42150b083076e91f770` | `10cbfb7cb59cdc11efa182557ff17dc05c04108fb84fbc41c2797ab58c6e4254` | result-neutral: `convergence_verdicts` keeps its 1% limit on the unconverged share, and each gated family rule now declares that limit as the clause `unconverged share` through `extra_mean_clause`. The run path, the cells, the seeds and the fits are unchanged. A re-summary of the committed `property-replicates.csv.gz` with the edited module gives the same `passed` and `property_passed` value on every row, and the bias moves by at most about 1e-16 |
| `survival-node-bounds` | `tests/studies/evidence/properties.py` | `30b4a310d318cc5f5a57c407fb6854fef0a2a9665ea57dcc41a1518a871d0577` | `a800fadfd065dec524bc75f758252b4e0d41b81c52237e4a84fb08e845f69ef5` | result-neutral: the merge of main brought commit `2260c9aa`. `summarize_cells` reads the six fields that it uses in place of whole rows, in the same order and with the same casts. Its commit reports exactly equal summaries on five differential cases |
| `survival-node-bounds` | `src/cleverly/longitudinal/sequential.py` | `9572da1c9c8e3616dfd0e239a7c1b77094b5017131215bcf376fd3f51bd1d506` | `dbb98a43ec90de6c37976daa67aa629761dd1ef8d9720321efb4c76be4e93c40` | result-neutral: X11 PR K0 adds per-row arm assignments and horizon per-arm predictions to the fold recursions, behind defaults that run the lines that ran. `FoldRecursionCell` gains `fold_assignments=()` and `arm_nodes=frozenset()` after its existing fields, `untargeted_recursion` gains `arm_nodes=frozenset()`, `_fit_node_regression` gains `both_arms=False`, and a fold's output gains a seventh entry that is `None` unless a node was asked for every arm. With those defaults `_untargeted_recursion_in_fold` passes the cell's plan and masks as before, `_fit_node_regression` skips the new branches, and the new `_check_cell` only reads the cell before the folds run. The new `_check_arm_node`, `_single_arm_predictions` and `stitch_fold_assignments` run only when a caller asks for them, and no shipped caller does. Every fit of this study is in sample, so of the changed functions it reaches only `_fit_node_regression` with `both_arms=False`. Witness: a refit of eight configurations (static, survival and stochastic policy, each cross-fitted and in sample; a cross-fitted categorical rule; cross-fitted competing risks) under `git archive 8e7c4076` and under this file gives one SHA-256, `cc4c5c5e087cac12dae3389f0c370aebc044c600c26949eb53245781b22f4d56`, over every `psi_scaled`, influence curve, step `initial`, `targeted` and `clever`, and every reported `psi` and `std_error` |
| `longitudinal-repeated-ipsi` | `tests/studies/evidence/comparison.py` | `cda1befd03a8b7509c8e1310bd911501dc2fd11c91b64451ba2b19476b689d6b` | `cda024d78d150d0295bd4328bf1bfce5093a0231f9425063ea7b42909779d486` | result-neutral: the merge of #308 (X16) adds `DESCRIPTIVE_CONCLUSION`, `DESCRIPTIVE_COLUMNS`, `is_descriptive` and `describe_only` for a record with `paired_role="descriptive"`. This study declares no reference and no such role, so no paired row is computed |
| `longitudinal-repeated-ipsi` | `tests/studies/evidence/simultaneous.py` | `7e48abff2bed12a031533271754509a59ae714aa893adfa4ec42e1cfad380e15` | `7162dbce520449fbb29623932caf0de0571295f0881457fab0fc1e3dfcb194f9` | result-neutral: `joint_coverage_rows` reads `plugin_std_error` and `plugin_interval` in place of `std_error` and `ci`. On an inferential estimate they are equal. A refit of the study's `fit()` on its three configurations at n = 600 with `simultaneous=True` gives equal values for all 15 reported estimates, bitwise for the standard error and the interval. The merge also leaves the estimates and influence curves of those fits bitwise equal to those of `f890c417` |
| `longitudinal-repeated-ipsi` | `tests/studies/ipsi_repeated_properties.py` | `43c1177f2f402983ef02cbff5640b10a08df9bd66fe789b159fcf37481a31ca8` | `57fc1df65ca670354dc5ea1753418df5ea8ed08da5bba5516c480ce9c161bbe9` | result-neutral: `declared_cells()` now lists the derived calibration controls with the role `control`, and the unused constant `SYNTHETIC_CENTRES` is removed. Neither is on the run path. `generate_property_rows`, `_payloads`, `_fit_drawn` and `_cells_of` do not call `declared_cells()`, and nothing reads `SYNTHETIC_CENTRES` once the study has committed rows. Only the failure differential and the truth read-back test read the declared cells. The run draws, fits and summarizes the same rows |
| `longitudinal-repeated-sdr` | `tests/studies/evidence/properties.py` | `30b4a310d318cc5f5a57c407fb6854fef0a2a9665ea57dcc41a1518a871d0577` | `a800fadfd065dec524bc75f758252b4e0d41b81c52237e4a84fb08e845f69ef5` | result-neutral: `summarize_cells` builds each `ReplicationRecord` from a tuple of the six numeric columns in place of the attributes of a full row. The record order, the conversions and the fields are the same. The fast tier recomputes the verdicts of `properties.csv` from the committed rows with this function and fails if one value moves |
| `vector-mtp` | `tests/studies/evidence/comparison.py` | `cda1befd03a8b7509c8e1310bd911501dc2fd11c91b64451ba2b19476b689d6b` | `cda024d78d150d0295bd4328bf1bfce5093a0231f9425063ea7b42909779d486` | result-neutral: the merge of #308 (X16) adds `DESCRIPTIVE_CONCLUSION`, `DESCRIPTIVE_COLUMNS`, `is_descriptive` and `describe_only` for a record with `paired_role="descriptive"`. This study does not declare that role, and its comparator is pending, so no paired row is computed |
| `canonical-ltmle-crossfit` | `tests/studies/canonical_ltmle_crossfit.py` | `dd078bd6927a522b08157b7ba2bb9ca4388a8d221bf3d8520ebeef089310ef4d` | `d2ba645600b5aa9d77e12ab16737b9145e99d7d5d90960ba79a25fca0d4fc7b9` | result-neutral: only the two comments above `quoted_decimals` and `publication_policy` changed. They described the SE-ratio breach that the pooled update removed. Python ignores comments, so every law, cell, margin, seed, and registry value is unchanged. Then this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `canonical-drtmle` | `tests/studies/canonical_drtmle.py` | `b57a22979cee022c56f47a67ac3040224f891b7fcc1d991e8c4f27e312ff2543` | `94be60bd719b23c86ab81b9ff71ed8889ad72f6a9816379c2e7e9be824f2869d` | result-neutral: only the `source_law` string of `CONFIGURATION` changed, from Section 4 to Section 5.1. No computation reads it, and "Descriptive manifest text" above records the correction. Then this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `weighted-ltmle-crossfit` | `tests/studies/canonical_ltmle_crossfit.py` | `dd078bd6927a522b08157b7ba2bb9ca4388a8d221bf3d8520ebeef089310ef4d` | `d2ba645600b5aa9d77e12ab16737b9145e99d7d5d90960ba79a25fca0d4fc7b9` | result-neutral: only the two comments above `quoted_decimals` and `publication_policy` changed. Python ignores comments, so every name this study imports from the module is unchanged. Then this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `canonical-ltmle-survival-crossfit` | `tests/studies/canonical_ltmle_crossfit.py` | `dd078bd6927a522b08157b7ba2bb9ca4388a8d221bf3d8520ebeef089310ef4d` | `d2ba645600b5aa9d77e12ab16737b9145e99d7d5d90960ba79a25fca0d4fc7b9` | result-neutral: only the two comments above `quoted_decimals` and `publication_policy` changed. Python ignores comments, so every name this study imports from the module is unchanged. Then this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `canonical-ltmle-competing-crossfit` | `tests/studies/canonical_ltmle_crossfit.py` | `dd078bd6927a522b08157b7ba2bb9ca4388a8d221bf3d8520ebeef089310ef4d` | `d2ba645600b5aa9d77e12ab16737b9145e99d7d5d90960ba79a25fca0d4fc7b9` | result-neutral: only the two comments above `quoted_decimals` and `publication_policy` changed. Python ignores comments, so every name this study imports from the module is unchanged. Then this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `omitted-variable-bound-se` | `tests/studies/omitted_variable_bound.py` | `8184e8e1aba9445ba5943adb15840bb29de5649b7fab644f0d3a7f6f5c33d862` | `26e3e8766b490ef48d6f09a50680b59843b4f36bde4a310818d29994815dc30a` | result-neutral: commit f0de42f added assertions that the rebuilt bias curve plus the share term equals the package's `psi_max_bias` and reported standard errors within 1e-10, and that the ATE control curve equals the package's curve. It also removed a blanket warning filter from `fit()`. The assertions raise or pass and change no value, and the declared fit raises no warning. With warnings raised as errors, the first five primary and five property replications refit to a maximum difference of 0.0 in every estimate, standard error and interval endpoint against the committed artifacts, and every rebuild assertion passes. Then Fix-3 PR 3 replaced the read-back. The run read each end's standard error back off the reported limit as `(lower - ci_lower) / z_0.95`, which was the end's influence standard error because the limit was then the end minus `z_0.95` standard errors. PR 3 forms the limit under the estimate's own interval rule, so the back-out no longer returns that standard error. The module now reports the influence standard error of the end's own curve, the estimate's curve plus the signed strength times `psi_max_bias`, and raises unless the rule read at that standard error reproduces the reported limit to 1e-12. The quantity, the row interval and every other column are those the run wrote. Replicate 0 refitted at the Fix-3 sensitivity-harness commit reproduces the committed rows: the 6 primary rows to a largest relative difference of 4.4e-16 in `estimate`, `std_error`, `ci_lower` and `ci_upper`, and the 8 property rows to 2.2e-16 in every numeric column, with `covered` identical. Before the change the module raised on every key at the PR 3 head |
| `ovb-limit-coverage` | `tests/studies/ovb_limit_coverage.py` | `c221b0c82a5fe055a9abf19ebfe3c81fc2a11d1cd6a3ededa86f9ec1b19192a0` | `7f9fffccbc1de1dede5d332d3ffb6f41d8ef27987ad416ab982327f462daec95` | result-neutral: The run read each end's standard error back off the reported limit as `(lower - ci_lower) / z_0.95`, which was the end's influence standard error because the limit was then the end minus `z_0.95` standard errors. PR 3 forms the limit under the estimate's own interval rule, so the back-out no longer returns that standard error. The module now reports the influence standard error of the end's own curve, the estimate's curve plus the signed strength times `psi_max_bias`, and raises unless the rule read at that standard error reproduces the reported limit to 1e-12. The quantity, the row interval and every other column are those the run wrote. Replicate 0 refitted at the Fix-3 sensitivity-harness commit reproduces the committed rows: the 20 primary rows of the five cells to a largest relative difference of 2.1e-16 in `estimate`, `std_error`, `ci_lower` and `ci_upper`, and the 48 property rows to 4.2e-17 in every numeric column, with `covered` identical. The unused `ONE_SIDED` constant is removed. A later edit changes only the comment on `SEED` ("Shared seed roots recorded in study docstrings" below) |
| `omitted-variable-bound-se` | `tests/studies/omitted_variable_bound_properties.py` | `9f900e4bc9f86137810912b86d6d60c0a5d2d8ea5f643b1b49a5a8ceac04eb7b` | `f566666078903718711c65b0fcd093c7a13c00dd0ec2353569843979479f1cb2` | result-neutral: the run read a CRLF working copy of this file, although `.gitattributes` sets `eol=lf`. The recorded hash is the sha256 of the committed LF blob with each line feed written as a carriage return and a line feed, byte for byte. The content is otherwise identical, and Python reads both files as the same source |
| `omitted-variable-bound-se` | `tests/studies/evidence/property_verdicts.py` | `335c61d3bed687eb74a4d2d3e37c8c5dea1d78f67bdf5cc84c8cdfb57ce35822` | `c8a60ed7a10a9f151586da5e112235c2b844312d3e888f2f4304a104bb0aa437` | result-neutral: the same cause. The run read a CRLF working copy, and the recorded hash is the sha256 of the committed LF blob written with CRLF line endings. The content is otherwise identical |
| `canonical-tmle` | `tests/studies/canonical_tmle.py` | `6f97ea926151ce8b36abfa364e539636787abce34c6677a3cb5a618c44999536` | `87a130965521938ec19b339bb4b2ac6d2bdef3a9732b91aa98296bbe107550f5` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `weighted-tmle` | `tests/studies/canonical_weighted_tmle.py` | `c46a5b0e45564a2675652e5e118b583936082c93695338fce0ff48fb048861e4` | `5b03796b702e2864c9dc54d78bfc2e56f3f12382843f692bf2cff45944776b11` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `learned-weighted-tmle` | `tests/studies/canonical_learned_weighted_tmle.py` | `2388dd3a4fa44cddfba08750b759edbf26b25c781f3915e641872f9b81791194` | `07d4ecde7851e4ca1a7828b3b0772948d42069836f8388159c8832202c75c0b8` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `canonical-cvtmle` | `tests/studies/canonical_cvtmle.py` | `156ad2e10eeaa407f10ab4f75d524edd07f2076b9bf41cdb63c6e1b1201e3aa0` | `129d7117649cb48df0babf5e8a1e1a3d676a4317e770c4f3eb2f2f8be2e1e8dc` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `cv_fit` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `canonical-cvtmle` | `tests/studies/canonical_tmle.py` | `6f97ea926151ce8b36abfa364e539636787abce34c6677a3cb5a618c44999536` | `87a130965521938ec19b339bb4b2ac6d2bdef3a9732b91aa98296bbe107550f5` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `clustered-tmle` | `tests/studies/canonical_clustered_tmle.py` | `b845409b4fb22e0a13e8a00e53b5efcb80f66b9391865b6bd38ca49c66f83c9b` | `752594589f74bbdf3667a80d6eb88ea3eb6f22f1af0e3e2ccfd1e5305771c9a0` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `fold-evaluated-cvtmle` | `tests/studies/fold_evaluated_cvtmle.py` | `968b6ffa210dfd8fb59a9d56ace2c592dd19ada6bfb345b18b16c5194489bbe3` | `c5371f4e5aee5d2a2a24c1f7eeefca977fbf931a5dc40640657f4fe86a2fd922` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly`, which forwards it to the shared fit. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `fold-evaluated-cvtmle` | `tests/studies/canonical_tmle.py` | `6f97ea926151ce8b36abfa364e539636787abce34c6677a3cb5a618c44999536` | `87a130965521938ec19b339bb4b2ac6d2bdef3a9732b91aa98296bbe107550f5` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `fold-evaluated-cvtmle` | `tests/studies/canonical_cvtmle.py` | `156ad2e10eeaa407f10ab4f75d524edd07f2076b9bf41cdb63c6e1b1201e3aa0` | `129d7117649cb48df0babf5e8a1e1a3d676a4317e770c4f3eb2f2f8be2e1e8dc` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `cv_fit` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `fold-targeted-cvtmle` | `tests/studies/canonical_cvtmle.py` | `156ad2e10eeaa407f10ab4f75d524edd07f2076b9bf41cdb63c6e1b1201e3aa0` | `129d7117649cb48df0babf5e8a1e1a3d676a4317e770c4f3eb2f2f8be2e1e8dc` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `cv_fit` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `fold-targeted-cvtmle` | `tests/studies/canonical_tmle.py` | `6f97ea926151ce8b36abfa364e539636787abce34c6677a3cb5a618c44999536` | `87a130965521938ec19b339bb4b2ac6d2bdef3a9732b91aa98296bbe107550f5` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `repeated-crossfit-tmle` | `tests/studies/canonical_cvtmle.py` | `156ad2e10eeaa407f10ab4f75d524edd07f2076b9bf41cdb63c6e1b1201e3aa0` | `129d7117649cb48df0babf5e8a1e1a3d676a4317e770c4f3eb2f2f8be2e1e8dc` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `cv_fit` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `repeated-crossfit-tmle` | `tests/studies/canonical_tmle.py` | `6f97ea926151ce8b36abfa364e539636787abce34c6677a3cb5a618c44999536` | `87a130965521938ec19b339bb4b2ac6d2bdef3a9732b91aa98296bbe107550f5` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `canonical-ctmle-selector` | `tests/studies/canonical_cvtmle.py` | `156ad2e10eeaa407f10ab4f75d524edd07f2076b9bf41cdb63c6e1b1201e3aa0` | `129d7117649cb48df0babf5e8a1e1a3d676a4317e770c4f3eb2f2f8be2e1e8dc` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `cv_fit` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `canonical-ctmle-selector` | `tests/studies/canonical_tmle.py` | `6f97ea926151ce8b36abfa364e539636787abce34c6677a3cb5a618c44999536` | `87a130965521938ec19b339bb4b2ac6d2bdef3a9732b91aa98296bbe107550f5` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `canonical-ctmle-oat` | `tests/studies/canonical_cvtmle.py` | `156ad2e10eeaa407f10ab4f75d524edd07f2076b9bf41cdb63c6e1b1201e3aa0` | `129d7117649cb48df0babf5e8a1e1a3d676a4317e770c4f3eb2f2f8be2e1e8dc` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `cv_fit` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `canonical-ctmle-oat` | `tests/studies/canonical_tmle.py` | `6f97ea926151ce8b36abfa364e539636787abce34c6677a3cb5a618c44999536` | `87a130965521938ec19b339bb4b2ac6d2bdef3a9732b91aa98296bbe107550f5` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `canonical-multi-arm-drtmle` | `tests/studies/canonical_multi_arm_drtmle.py` | `eb8d3d170aae5c78762844b18f382872ecea94185bb8a252af594765037da4e6` | `06ea8be89c2a447834b9083f176d55a1a5151dcc0c6e962836b156bb4564f572` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. Fix-6 then adds the keyword-only argument `reduced_crossfit: str = str(CONFIGURATION["reduced_crossfit"])`, whose value is `"pooled"`, passes it where the literal `reduced_crossfit="pooled"` stood, and adds a docstring. Every caller in this study omits it, so each fit is the one that ran. Only `multi-arm-drtmle-foldwise` passes `"foldwise"` |
| `default-simultaneous-bands` | `tests/studies/canonical_multi_arm_drtmle.py` | `9165dca87b24f754adeda2c3ca6b25522b12fe04d781a7bb7cbc7d49ae3be4ab` | `06ea8be89c2a447834b9083f176d55a1a5151dcc0c6e962836b156bb4564f572` | result-neutral: Fix-6 adds the keyword-only argument `reduced_crossfit` to `fit_cleverly`, with the default `"pooled"`, passes it where the literal `reduced_crossfit="pooled"` stood, and adds a docstring. No fit of this study passes the keyword, so each fit is the one that ran |
| `drtmle-foldwise` | `tests/studies/canonical_multi_arm_drtmle.py` | `9165dca87b24f754adeda2c3ca6b25522b12fe04d781a7bb7cbc7d49ae3be4ab` | `06ea8be89c2a447834b9083f176d55a1a5151dcc0c6e962836b156bb4564f572` | result-neutral: Fix-6 adds the keyword-only argument `reduced_crossfit` to `fit_cleverly`, with the default `"pooled"`, passes it where the literal `reduced_crossfit="pooled"` stood, and adds a docstring. No fit of this study passes the keyword, so each fit is the one that ran |
| `mar-tmle` | `tests/studies/canonical_mar_tmle.py` | `e9cb12e21c6473f17bb010f4d032eb9f3bac022578a104e9ffdae204f57b84ad` | `b221370ac4b0798424c31572d89d8d133f23460effeaefa3a937f18326fe0190` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `stacked-mar-arm-indexed-cvtmle` | `tests/studies/mar_arm_indexed_cvtmle_properties.py` | `fd96e28273a0ec735249cc7ea4b97833c5d1a919f391d20c0a811a93f66e85b1` | `a627d38814f9fa2cdd19661ab4c4cdf7cabdd51db6153346ceb326bdc82be864` | result-neutral: `_joint_rows` and `simultaneous_coverage_verdicts` moved into `tests/studies/evidence/simultaneous.py` and `property_verdicts.py`. The moved row builder reads a ratio's scale off the estimate rather than off the stem, which selects the same estimands. A replay of the first five replications of every property cell, the joint rows included, matched the committed rows exactly |
| `cde-tmle` | `tests/studies/canonical_cde_tmle.py` | `6fa3b83e92cf0df18e94af06fed06fd2865443e63339f4c87a7842c481c1d7f0` | `a6f768e918d9489d97d96b3b272a0772dcd619f738b8c6585ce456c284845e0e` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `mar-drtmle` | `tests/studies/canonical_mar_drtmle.py` | `47fa60faf165815347051f27aaa87879c762bd92315552ed639dc75520b8aee7` | `36e3d2f3e74845ed8a1fae94a740a237b9f2406bb67ec95208ccbb0208361d64` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `point-msm` | `tests/studies/canonical_point_msm.py` | `4004a32a0d655d77a751b3e76871cf763d2dce79ba8ae3c9e99fda7d6ee576a6` | `01e2e1e2963f570f4e70b42340c4ab7155a36fd0e0652c6a13dc0df363bae398` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `deterministic-regimes` | `tests/studies/canonical_deterministic_regimes.py` | `a621992c571325b7764e1b9c3f3a200e673e4e564b77abe1ec782feb291178af` | `0a3de935b5d48e9901a2e737d74908f3fe90cb8b3596a59d9dbf35db414faa6f` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `stochastic-regimes` | `tests/studies/canonical_stochastic_regimes.py` | `d7df4eca2047abd0d85f69887be150e8dbe5851ab1896d994a054e4ae7b69594` | `151a4a7d45e657059344e4a53470cbef808fab117ac0f3d772ad6c14888d6548` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `shift-policies` | `tests/studies/canonical_shift_policies.py` | `7b1e9cd64eb974fb85b62b80e91aa8c9ba8a3ecb18de3235ed272140d889fc70` | `afa9fd3d8b0dd4ad83e676611b7534277a2b09a5e5fe18234dbe151da56954bf` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `incremental-interventions` | `tests/studies/canonical_incremental_interventions.py` | `99ff5f0233a13ed45c783c930832da7209c40c3a94795665dc084349b79cde29` | `ee2f01b2929a9236fc8ab835a4e9680333896f1223d5d0e4c076139f39521bd6` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `weighted-ltmle` | `tests/studies/canonical_weighted_ltmle.py` | `e35ee69cdac6f0925dad2dbc27a5d33df13d917367a00dfd558484cbebb68fa0` | `bf1b0042ced062bfec5c6c50e55b3689e650b27c7a60b3e6b5aff2c50e403895` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly`, which forwards it to the shared fit. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `weighted-ltmle` | `tests/studies/weighted_longitudinal_common.py` | `fa0484ea3827c1892211811b330daab60ba9603d6a05efe55063877bdded8213` | `dc2793a4e1f0937a098682ce585ac6fa60da3993ad9048b99f728454f5ee6fc7` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `weighted-ltmle` | `tests/studies/canonical_ltmle.py` | `d0d88097ead628afc7087070825c377dfbaab34b711ff8efc0275483b76b1868` | `db44a0fabb57fc19f37e94b9229f1f425de28745d6b109d4d1600eb60d0678f1` | result-neutral: this PR edits only the `canonical-ltmle` record in this module: its `property_cells`, `modules` and `CONFIGURATION` gain the joint cells. Every name this study imports from the module, such as `G_BOUNDS`, `declared_regimens` and `KnownLongitudinalMechanism`, is unchanged. The file had already moved since the run, before this PR, in edits this table does not record |
| `weighted-ltmle` | `tests/studies/ltmle_properties.py` | `a24bd7bb06dd2c48adbed9c16ce91c05cee13a42d330bfdd5ae7b08d1183a91b` | `7972ef77042837eb5939bd9e7ff0526e1c5c909732cfd17c27e4748fc81ddcca` | result-neutral: this PR adds `simultaneous: bool = False` to `fit` and the joint rows of `canonical-ltmle`'s calibration fits. `sample`, `NULL_OUTCOME`, `NULL_PROBS` and `untargeted`, which this study imports, are unchanged. The file had already moved since the run, before this PR, in edits this table does not record |
| `canonical-categorical-ltmle` | `tests/studies/canonical_categorical_ltmle.py` | `6355411c81a65fab61019ee6e0466c5dc8e6367957781e3055f2a55f85aa2513` | `d1ca52f08002e45c6cf1cef0f1774536fdd884c6678eeea223bd4f8dcc189c19` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly`, which forwards it to the shared fit. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `canonical-categorical-ltmle` | `tests/studies/categorical_longitudinal_common.py` | `72251ef40221a1852dcfcd94356c30e3f69dc4ddf922b8d43035714ccd6a35c3` | `b0af1c6a12476e7c73d1a8c0776b635d7a2799c7e8d4ed5796ef75e869f1ec23` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `longitudinal-msm` | `tests/studies/canonical_longitudinal_msm.py` | `34821d9e0f8af8614c02fcfea9009259c0a3c454b596ede0cdc2a3e0776bf781` | `7095c9ef579e723bc5d878519442bf53707c2a2a22158c135bf8c6499b117290` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `canonical-ltmle-crossfit` | `tests/studies/canonical_ltmle.py` | `d1adf8f5df9fdaca29eb3d21367e0e479ed669bd572d7b824acf459d4b8b0bbd` | `db44a0fabb57fc19f37e94b9229f1f425de28745d6b109d4d1600eb60d0678f1` | result-neutral: this PR edits only the `canonical-ltmle` record in this module: its `property_cells`, `modules` and `CONFIGURATION` gain the joint cells. Every name this study imports from the module, such as `G_BOUNDS`, `declared_regimens` and `KnownLongitudinalMechanism`, is unchanged. The file had already moved since the run, before this PR, in edits this table does not record |
| `weighted-ltmle-crossfit` | `tests/studies/canonical_weighted_ltmle_crossfit.py` | `8fb86536f0c5b76869036b94b2a84e1f7bda1a5d057353b95677d3ba4558a09e` | `9139b85809f3a85710da07c61ee40eb8b333b2985bfc6166c79c8fd39dc2b6a7` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly`, which forwards it to the shared fit. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `weighted-ltmle-crossfit` | `tests/studies/weighted_longitudinal_common.py` | `fa0484ea3827c1892211811b330daab60ba9603d6a05efe55063877bdded8213` | `dc2793a4e1f0937a098682ce585ac6fa60da3993ad9048b99f728454f5ee6fc7` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `weighted-ltmle-crossfit` | `tests/studies/canonical_ltmle.py` | `d1adf8f5df9fdaca29eb3d21367e0e479ed669bd572d7b824acf459d4b8b0bbd` | `db44a0fabb57fc19f37e94b9229f1f425de28745d6b109d4d1600eb60d0678f1` | result-neutral: this PR edits only the `canonical-ltmle` record in this module: its `property_cells`, `modules` and `CONFIGURATION` gain the joint cells. Every name this study imports from the module, such as `G_BOUNDS`, `declared_regimens` and `KnownLongitudinalMechanism`, is unchanged. The file had already moved since the run, before this PR, in edits this table does not record |
| `weighted-ltmle-crossfit` | `tests/studies/ltmle_properties.py` | `a24bd7bb06dd2c48adbed9c16ce91c05cee13a42d330bfdd5ae7b08d1183a91b` | `7972ef77042837eb5939bd9e7ff0526e1c5c909732cfd17c27e4748fc81ddcca` | result-neutral: this PR adds `simultaneous: bool = False` to `fit` and the joint rows of `canonical-ltmle`'s calibration fits. `sample`, `NULL_OUTCOME`, `NULL_PROBS` and `untargeted`, which this study imports, are unchanged. The file had already moved since the run, before this PR, in edits this table does not record |
| `canonical-categorical-ltmle-crossfit` | `tests/studies/canonical_categorical_ltmle_crossfit.py` | `158308524b2152127ac6f6224e0df0d2950c6042cfe67e7e4c66f9cace2e4578` | `c861210df27abc2c8cb839f72e6ceff6cac53264936237f63ab214fbf89ba449` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly`, which forwards it to the shared fit. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `canonical-categorical-ltmle-crossfit` | `tests/studies/categorical_longitudinal_common.py` | `8ad80a669ee30576ef0aa2d8f80dcd72b62efea699e9ad1935238191ca301913` | `b0af1c6a12476e7c73d1a8c0776b635d7a2799c7e8d4ed5796ef75e869f1ec23` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `canonical-categorical-ltmle-crossfit` | `tests/studies/canonical_ltmle.py` | `d1adf8f5df9fdaca29eb3d21367e0e479ed669bd572d7b824acf459d4b8b0bbd` | `db44a0fabb57fc19f37e94b9229f1f425de28745d6b109d4d1600eb60d0678f1` | result-neutral: this PR edits only the `canonical-ltmle` record in this module: its `property_cells`, `modules` and `CONFIGURATION` gain the joint cells. Every name this study imports from the module, such as `G_BOUNDS`, `declared_regimens` and `KnownLongitudinalMechanism`, is unchanged. The file had already moved since the run, before this PR, in edits this table does not record |
| `canonical-ltmle-survival-crossfit` | `tests/studies/canonical_ltmle_survival_crossfit.py` | `895dc6cf912cd305a8e7b9ea3ed3860e5bb6c8fbe467e312065fc66222f9a45c` | `7a22299721d552d007b424fc27ab16ae9b463b2d90d9552ba738b38f533738bc` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly` and passes it where the literal `simultaneous=False` stood. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True`. The file had already moved since the run, before this PR, in edits this table does not record |
| `canonical-ltmle-survival-crossfit` | `tests/studies/canonical_ltmle.py` | `d1adf8f5df9fdaca29eb3d21367e0e479ed669bd572d7b824acf459d4b8b0bbd` | `db44a0fabb57fc19f37e94b9229f1f425de28745d6b109d4d1600eb60d0678f1` | result-neutral: this PR edits only the `canonical-ltmle` record in this module: its `property_cells`, `modules` and `CONFIGURATION` gain the joint cells. Every name this study imports from the module, such as `G_BOUNDS`, `declared_regimens` and `KnownLongitudinalMechanism`, is unchanged. The file had already moved since the run, before this PR, in edits this table does not record |
| `canonical-ltmle-survival-crossfit` | `tests/studies/canonical_ltmle_survival.py` | `6cb38965635bbfb5c1ca71e47d40050b001dd12c9bca7dd5016534c0501db7e3` | `f387c57e811c5c1ff5e13cc2ee3d196c86229f1b84c5f87e8b68c41f4c209049` | result-neutral: this PR edits only the `canonical-ltmle-survival` record in this module. `dynamic_survival_truth` and `horizon_initials`, which this study imports, are unchanged. The file had already moved since the run, before this PR, in edits this table does not record. A later edit changed only the module docstring's owner name and one phrase |
| `canonical-ltmle-competing-crossfit` | `tests/studies/canonical_ltmle_competing_crossfit.py` | `b7b602b535d2923f11291ec83e0f6eccf6312b92842a4dbf6b4c5a174ccaf48d` | `08734a6109818f00451716c89e281d927e695ef99103d18644dc3ab05ec8d694` | result-neutral: this PR adds the keyword-only argument `simultaneous: bool = False` to `fit_cleverly`, which forwards it to the shared fit. Every caller in this study omits it, so each fit is the one that ran. Only `default-simultaneous-bands` passes `True` |
| `canonical-ltmle-competing-crossfit` | `tests/studies/canonical_ltmle_competing.py` | `377ea65d076a2ffd5887219b852766dac37d64e43fd77e97efb7927e6c42f9f0` | `0b7f7749e31ae1cc7c7c65cd5be1e061ab44a3271de3a2af7b045e34ba2ac2dc` | result-neutral: this PR adds `simultaneous: bool = False` to `fit_cleverly`, and adds the joint cells and their configuration text to `property_cells` and `manifest_configuration` only when `crossfit=False`. This study calls both with `crossfit=True` and omits the keyword. The file had already moved since the run, before this PR, in edits this table does not record |
| `canonical-ltmle-competing-crossfit` | `tests/studies/ltmle_competing_properties.py` | `fd5e0b93779140c186c635d68036d8e00996431638476f016f0811dfbe8ea363` | `45a7b8f5bb116b383c02da814f9f6ff814b3addd8289b7df50a8205d4f20f86e` | result-neutral: this PR adds `joint_cells: bool = False` to `generate_for` and the keywords `simultaneous`, `regimens` and `horizons` to `fit`, each defaulting to the old behavior. This study passes none of them. A replay of the first five replications of every property cell matched the committed rows exactly. The file had already moved since the run, before this PR, in edits this table does not record |
| `canonical-ltmle-competing-crossfit` | `tests/studies/canonical_ltmle.py` | `d1adf8f5df9fdaca29eb3d21367e0e479ed669bd572d7b824acf459d4b8b0bbd` | `db44a0fabb57fc19f37e94b9229f1f425de28745d6b109d4d1600eb60d0678f1` | result-neutral: this PR edits only the `canonical-ltmle` record in this module: its `property_cells`, `modules` and `CONFIGURATION` gain the joint cells. Every name this study imports from the module, such as `G_BOUNDS`, `declared_regimens` and `KnownLongitudinalMechanism`, is unchanged. The file had already moved since the run, before this PR, in edits this table does not record |
| `canonical-ltmle-survival` | `tests/studies/canonical_ltmle_survival.py` | `5f8e2c2faabd846c39b9ef07d6d80f28f4b88a193d9cacf449cebcbf400143c4` | `f387c57e811c5c1ff5e13cc2ee3d196c86229f1b84c5f87e8b68c41f4c209049` | result-neutral: only the module docstring changed after the run. It now names the red cell's owner `band-finite-sample` and says the multiplier is not the main cause. Python does not read a docstring for any value the study computes |
| `canonical-stratified-tmle` | `tests/studies/canonical_stratified_tmle.py` | `4415492621576525c176516d477d9bc158690c5c2853db641f0a1abdfe8f2ccd` | `a17cdc28569c469c4012c5bd3ef846735c247501a3731a60bd993b6bf9cec26a` | result-neutral: only the module docstring changed after the run, to say the multiplier is not the main cause. Python does not read a docstring for any value the study computes |
| `structural-nested-mean` | `tests/studies/canonical_structural_nested_mean.py` | `db38363fdea27d1340b4191ef8f6aaa7bc3e518f936fbe46b918629500713851` | `fa975bcb47131d1d5054a5c96e1a67d8518bdb302bf79b9c256af500fc15b89b` | result-neutral, two edits. (1) Commit `107cea92dc`, which committed the regenerated artifacts, also added the post-run docstring note on the measured SE ratios ("r21 SE ratio read 1.031 ...") after the run had recorded the module; Python reads no docstring for any value the study computes. (2) `fit` gains the keyword `repeats=1` and passes it to `StructuralNestedMean`, whose own default is `repeats=1` ("the one-split fit, bit for bit"), and no base runner passes the keyword, so every fit of this study calls the estimator as it ran. The repeated-split supplement `structural-nested-mean-repeated` passes `repeats=11` through it, and the docstring says so |
| `structural-nested-mean` | `tests/studies/evidence/properties.py` | `38ed24d900fce298ac6b0356e6bce62b3f255727dfdd4d363d81275467cd5ebb` | `30b4a310d318cc5f5a57c407fb6854fef0a2a9665ea57dcc41a1518a871d0577` | result-neutral: `bootstrap_draw_blocks` gathers rows with `np.take` in place of fancy indexing. The comment at the line states that the draws are bit-identical. The merge of main brought the edit |
| `structural-nested-mean` | `tests/studies/evidence/property_verdicts.py` | `1083dc4f6773c7293637216170a4f4d5debc7ff4c4327ee1ecc0e35c04f027d6` | `e53eeb443f12199ab95d81f818b8f00f17b8a6d355be84f5072b07d2f562d0db` | result-neutral: the merge of main adds two X40 SE controls to `SE_CONTROL_SIDES` and a clause-name helper. This study declares neither control, and the two generic controls keep their clause names |
| `structural-nested-mean` | `tests/studies/evidence/schema.py` | `0bd947501cc19c2abbbc78826079faf42043806a283889d6e2abe6e325b09c1e` | `86ec2e270376350ecd4c43e07c248e11a4a4c87157d8015384b453356e343865` | result-neutral: the merge of main makes `validate_replicates` read the sample size per scenario. This study draws one size in every primary scenario, so the check accepts the same rows |
| `refuter-calibration-point` | `tests/studies/refuter_calibration_point.py` | `2b9d19c15267fbdd96761bcb7e807cece086e799a89b834c2e18a6c551843d0a` | `1b67afa2be220344d57fd29a1c540ac5e82c2993c6d63d3acbe2ddf6b96c6880` | result-neutral: two edits. The registration commit `1678a657` dropped `n` from `CONFIGURATION`, because the manifest record owns that key. X82 part J adds the constant `PLACEBO_DRAW = "permute"`, which names the draw that `refute` ran by default. The registry test reads it to record the placebo-draw axis of each placebo cell. No fit, seed or reading reads either value |
| `refuter-calibration-longitudinal` | `tests/studies/refuter_calibration_longitudinal.py` | `66e50415ba88b080eac1e935aa88065575a46f315b728a2bfce5ff32a9fcf8f8` | `d3a77332a381745720edbe48a2c90b4ede96381ffd1c6d67b07c842fd399f8c2` | result-neutral: X82 part J adds the constant `PLACEBO_DRAW = "markov"`, which names the draw that `refute` ran by default. The registry test reads it to record the placebo-draw axis of each placebo cell. No fit, seed or reading reads it |
| `learned-rule-strata` | `tests/canonical/learned_rule_run.py` | not in the manifest, which lists no driver module; `5603b0c910554baf0bb3bfbb79804bb84883dab30ee1ae8cf788d4fa45831559` at the run commit `c2286cfc` that `run.log` records | `719afdeb3d640a8b0c921988ce35a7a2560a85d5f52f53b0721cbeb84abc2790` | result-neutral: the registration commit adds this study's declared seeds to `declared_sample_seeds()` and names it in that function's docstring (design record, D2). A declared run never reads that function: only a smoke run calls it, to refuse a sample seed that a declared run draws. The declared run form, the runtime rule, the driver call and every argument a declared run passes are unchanged, so the committed rows are the rows this file would write. The same holds for every earlier X11 study that this file drove. X11 PR F1 adds `learned-rule-stacked`'s seeds to `declared_sample_seeds()` and makes the smoke-only `_property_harness_check` read a `rows` column when present; no earlier study's rows carry one, so its check is unchanged. X11 PR F2 adds `learned-rule-in-sample`'s seeds to `declared_sample_seeds()` and names it in the docstring; nothing a declared run reads changes. X11 PR G adds `learned-rule-contrast`'s seeds to `declared_sample_seeds()` and names it in the docstring; nothing a declared run reads changes. X11 PR H adds `learned-rule-arms`'s seeds to `declared_sample_seeds()` and names it in the docstring; nothing a declared run reads changes. X11 PR I adds `learned-rule-optimal-value`'s seeds to `declared_sample_seeds()` and names it in the docstring; nothing a declared run reads changes. X11 PR J adds `learned-rule-intermediate`'s seeds to `declared_sample_seeds()` and names it in the docstring; nothing a declared run reads changes. X11 PR K adds `learned-regimen-ltmle`'s seeds to `declared_sample_seeds()` and names it in the docstring; nothing a declared run reads changes |
| `learned-rule-arms` | `src/cleverly/estimators/tmle.py` | `11730b76938c03e081774cc1549e25fe8c09304237735bc30467e3e732f05089` | `eb6044e0421ad715224ff3c848476762103df0cb09c91990400422e1e38362c6` | result-neutral: Fix-3 PR 2 round 2 (R2-M1) adds the per-cell check of a working-model or projection coefficient on a model saturated over the arm-by-modifier cells. Only an `msm` or `contrast` estimate reaches it, and this study reports the learned-rule value alone, which keeps the whole-rows check. Witness: `draw_and_fit(replicates=2, n=500, n_jobs=1)` of `learned-rule-arms`, run under `git archive cb534e66` (the run commit `manifest.json` records) and under this file, gives one SHA-256, `5fcbd0446fafc86f12a230c74dfc4f598d608d4ffa9b687b50d1f8a8cbb502b2`, over every replicate row written with 17 significant digits |
| `learned-rule-arms` | `src/cleverly/targets/builtin.py` | `9066f510dd6dc2a8e184944b5dcea7327c2f1be1243f70c61d03394ff8dcf093` | `d3149b2977719d4b8231bec152e15dd8dc78f77a582dfd64f77d0b44e2229935` | result-neutral: Fix-3 PR 2 round 2 (R2-M1) makes each `_msm` and `_projection` coefficient record its own code in `reads`. This study builds neither target. Witness: `draw_and_fit(replicates=2, n=500, n_jobs=1)` of `learned-rule-arms`, run under `git archive cb534e66` (the run commit `manifest.json` records) and under this file, gives one SHA-256, `5fcbd0446fafc86f12a230c74dfc4f598d608d4ffa9b687b50d1f8a8cbb502b2`, over every replicate row written with 17 significant digits |
| `learned-rule-arms` | `tests/studies/learned_rule_arms_properties.py` | `7cc14ebd9318e5f739d8303bc63e5df2c1d20131080c7459964db6cedb2a8e68` | `a3676e73ba1f7d05ee94a612b478b3cfb06d67c5f74ac5268518b6f7ebff327c` | result-neutral: the registration commit of the rerun adds the constant `NULL = 0.0` and an assertion in `shipped_interval_columns` that it is 0, the condition under which a shown logit interval always rejects (review nit n3). No value is computed from it. Witness: `shipped_interval_columns` on the committed positive and shipped-control rows reproduces every committed `covered` and `rejected` (13,200 rows), and `summarize_properties` on the committed `property-replicates.parquet` writes `properties.csv` byte for byte |
| `learned-rule-contrast` | `src/cleverly/interventions/base.py` | `3b9db3199ad83dc5297396648e0c41acc755dcde5a675cf291da5de59692aa2b` | `9655e2bf2519f313fc13ae1085d080888e480d32e4a799344c95f7af987c7d9d` | result-neutral: X11 PR K (b) rewrites the text of `_ESTIMATED_RULE`. Its last sentence now names `DynamicRegimen(rule_kind='estimated')`, and its alternative names `LTMLE(regimens=LearnedRegimen())`. The refusal still raises on the same declaration, and no fit of this study declares `rule_kind='estimated'`, so no computed value reads the text. Witness: `draw_and_fit(replicates=2, n=500, n_jobs=1)` of `learned-rule-arms`, `learned-rule-contrast` and `learned-rule-optimal-value`, run under `git archive e6e2c8e6` and under this file, gives one SHA-256, `8c3c925c578af29f983c211a998aa92fa83161ba38b516ecff515dd607332c5f`, over every replicate row written with 17 significant digits |
| `learned-rule-optimal-value` | `src/cleverly/interventions/base.py` | `3b9db3199ad83dc5297396648e0c41acc755dcde5a675cf291da5de59692aa2b` | `9655e2bf2519f313fc13ae1085d080888e480d32e4a799344c95f7af987c7d9d` | result-neutral: X11 PR K (b) rewrites the text of `_ESTIMATED_RULE`. Its last sentence now names `DynamicRegimen(rule_kind='estimated')`, and its alternative names `LTMLE(regimens=LearnedRegimen())`. The refusal still raises on the same declaration, and no fit of this study declares `rule_kind='estimated'`, so no computed value reads the text. Witness: `draw_and_fit(replicates=2, n=500, n_jobs=1)` of `learned-rule-arms`, `learned-rule-contrast` and `learned-rule-optimal-value`, run under `git archive e6e2c8e6` and under this file, gives one SHA-256, `8c3c925c578af29f983c211a998aa92fa83161ba38b516ecff515dd607332c5f`, over every replicate row written with 17 significant digits |
| `learned-rule-optimal-value` | `src/cleverly/_support.py` | `36aa77eeee4a8fecebf0ba7d2a42ef3b6d2cd4b22dcac1ea313aeb36d30e94db` | `a4cb8582a5283a48f0b80cfede48d450a18b754ed4bf41283857a8321c2becb4` | result-neutral: X11 PR K (b) adds `"learned"` to `REGIMEN_KINDS`, and `regimen_kinds` adds it only for a plan whose regimen carries `learned = True`, which only `LearnedRegimen` does. A point-treatment fit has no longitudinal plan, so its support key and label are unchanged. Witness: `draw_and_fit(replicates=2, n=500, n_jobs=1)` of `learned-rule-arms`, `learned-rule-contrast` and `learned-rule-optimal-value`, run under `git archive e6e2c8e6` and under this file, gives one SHA-256, `8c3c925c578af29f983c211a998aa92fa83161ba38b516ecff515dd607332c5f`, over every replicate row written with 17 significant digits |
| `learned-rule-intermediate` | `src/cleverly/interventions/base.py` | `3b9db3199ad83dc5297396648e0c41acc755dcde5a675cf291da5de59692aa2b` | `9655e2bf2519f313fc13ae1085d080888e480d32e4a799344c95f7af987c7d9d` | result-neutral: X11 PR K (b) rewrites the text of `_ESTIMATED_RULE`, as in the `learned-rule-arms` row. The refusal still raises on the same declaration, and no fit of this study declares `rule_kind='estimated'`, so no computed value reads the text. Witness: `draw_and_fit(replicates=2, n=500, n_jobs=1)` of `learned-rule-intermediate`, run under `git archive 2d42be6a` (main with K0) and under the merge of that commit into X11 PR K, gives one SHA-256, `62d6b63b4d47b01ecb1626e4ce8cce1136cafda9431d20bad95516680fd3eb06`, over every replicate row written with 17 significant digits |
| `learned-rule-intermediate` | `src/cleverly/_support.py` | `36aa77eeee4a8fecebf0ba7d2a42ef3b6d2cd4b22dcac1ea313aeb36d30e94db` | `a4cb8582a5283a48f0b80cfede48d450a18b754ed4bf41283857a8321c2becb4` | result-neutral: X11 PR K (b) adds `"learned"` to `REGIMEN_KINDS`, and `regimen_kinds` adds it only for a plan whose regimen carries `learned = True`, which only `LearnedRegimen` does. A point-treatment fit has no longitudinal plan, so its support key and label are unchanged. Witness: `draw_and_fit(replicates=2, n=500, n_jobs=1)` of `learned-rule-intermediate`, run under `git archive 2d42be6a` (main with K0) and under the merge of that commit into X11 PR K, gives one SHA-256, `62d6b63b4d47b01ecb1626e4ce8cce1136cafda9431d20bad95516680fd3eb06`, over every replicate row written with 17 significant digits |
| `band-t-reference` | `tests/studies/band_t_reference.py` | `fd231cc575d9bff9b44438b907201c229ad535e0b69fd32da78b63f4dd2eaccd` | `1eb9dea7d6888e478945df47191e8e51df9cdcbe6faf18251da1d5d17eeba079` | result-neutral: at registration the module docstring says that the declared run is committed and the study registered, and the record's `anchor` names the heading of its page, `per-estimate-t-reference-band`. The anchor locates the study's section for the page generator and the documentation tests; no draw, fit, seed, cell or verdict reads it or the docstring. The current hash also carries X117's anchor edit, recorded in "Title, anchor and docstring edits of X117" below |
| `band-t-reference` | `tests/studies/evidence/properties.py` | `878ae87721b9512fa60dcba3d039858c7761c3d9a7d8a3b2f3c98ef338f99b85` | `1167356fe67ff14c53c62266c6140c880e0f14af90eaf3914571c6f85dfc1505` | result-neutral: the merge of main brought commit `a7803256`, which adds `paired_se_ratio_interval` for the few-cluster IID control and widens a docstring. No function this study calls changed; the `simultaneous_coverage` rows read neither addition. `tests/unit/test_method_evidence.py` recomputes this study's verdicts from its committed rows with the current module |
| `band-t-reference` | `tests/studies/evidence/property_verdicts.py` | `aebf0f79fee3aabcfef4588a191e9aaa6c36f04ff6934c9c6f748c8a9b6ac135` | `aa91820d7d192593efd340f2809280824705e6ae4816f75814f23c91f7640dae` | result-neutral: the merge of main brought commit `a7803256`, which reads the `few_cluster_reference` IID control as a paired two-clause verdict and adds the `S9m` clause. The `simultaneous_coverage` rule and the reference-gain reading this study applies did not change. `tests/unit/test_method_evidence.py` recomputes this study's verdicts from its committed rows with the current module |
| `band-t-reference-held-out` | `tests/studies/band_t_reference.py` | `fd231cc575d9bff9b44438b907201c229ad535e0b69fd32da78b63f4dd2eaccd` | `1eb9dea7d6888e478945df47191e8e51df9cdcbe6faf18251da1d5d17eeba079` | result-neutral: this file is the main study's record, which the held-out study imports as an engine for its draws, fits and cells. At registration its docstring says that the declared run is committed and the study registered, and the record's `anchor` names the heading of its page, `per-estimate-t-reference-band`. The anchor locates the study's section for the page generator and the documentation tests; no draw, fit, seed, cell or verdict reads it or the docstring. The current hash also carries X117's anchor edit, recorded in "Title, anchor and docstring edits of X117" below |
| `band-t-reference-held-out` | `tests/studies/band_t_reference_held_out.py` | `effdc1576e49caeb0e83391543f54eac805c85157109d63345f8e01f02a3cc3f` | `2d4301e675da9c5538cc786325f6547cf414b469c073e744e387996c7fe4cdce` | result-neutral: at registration the module docstring says that the declared run is committed and the study registered, and the record's `document` and `anchor` name the study's own page, `band-t-reference-held-out.md`, under the heading `held-out-t-reference-band`. No draw, fit, seed, cell or verdict reads the docstring, the document path or the anchor. The current hash also carries X117's anchor edit, recorded in "Title, anchor and docstring edits of X117" below |
| `band-t-reference-held-out` | `tests/studies/evidence/properties.py` | `878ae87721b9512fa60dcba3d039858c7761c3d9a7d8a3b2f3c98ef338f99b85` | `1167356fe67ff14c53c62266c6140c880e0f14af90eaf3914571c6f85dfc1505` | result-neutral: the merge of main brought commit `a7803256`, which adds `paired_se_ratio_interval` for the few-cluster IID control and widens a docstring. No function this study calls changed; the `simultaneous_coverage` rows read neither addition. `tests/unit/test_method_evidence.py` recomputes this study's verdicts from its committed rows with the current module |
| `band-t-reference-held-out` | `tests/studies/evidence/property_verdicts.py` | `aebf0f79fee3aabcfef4588a191e9aaa6c36f04ff6934c9c6f748c8a9b6ac135` | `aa91820d7d192593efd340f2809280824705e6ae4816f75814f23c91f7640dae` | result-neutral: the merge of main brought commit `a7803256`, which reads the `few_cluster_reference` IID control as a paired two-clause verdict and adds the `S9m` clause. The `simultaneous_coverage` rule and the reference-gain reading this study applies did not change. `tests/unit/test_method_evidence.py` recomputes this study's verdicts from its committed rows with the current module |
| `hazard-mtp` | `tests/studies/canonical_hazard_mtp.py` | `261b796587a6fb82c977e597d417ebd5e36e156f1c878564bcadb48e22db5fe9` | `ecd6c26af4bfccd33b23608255003e3bd1f83d7aaa92d014e4682cefabc81d13` | result-neutral: registration sets the record's `anchor` to the level-one heading of its evidence page, which the document generator fills. No fit, draw, seed or summary reads `anchor`. Every fit set of this study (`hazard_mtp_properties.FIT_SETS`) and every primary draw declares a wrong treatment or censoring model on `levels` only, so no fit reached the classifier route's `DoseOnlyRatio` or the density route's `marginal=True` Gaussian. That classifier read the stacked design's last column, `W2`, not the dose. It is removed, and `learners` now refuses a wrong mechanism off `levels`. The `levels` branches and every learner a fit set builds are unchanged |
| `hazard-mtp` | `tests/studies/hazard_mtp_law.py` | `c94d9ac745c7e60101ce23b67f2dc7a77e7e36d870e97540ff793361e7be77e2` | `2efdd0502d02d0c412d6841518d079b4256cbd482b99daa266cfd0ed38197a4d` | result-neutral: the unused `DoseOnlyRatio` learner is deleted. Every fit set of this study (`hazard_mtp_properties.FIT_SETS`) and every primary draw declares a wrong treatment or censoring model on `levels` only, so no fit reached the classifier route's `DoseOnlyRatio` or the density route's `marginal=True` Gaussian. That classifier read the stacked design's last column, `W2`, not the dose. It is removed, and `learners` now refuses a wrong mechanism off `levels`. The `levels` branches and every learner a fit set builds are unchanged |
| `hazard-mtp` | `tests/studies/hazard_mtp_properties.py` | `64d17bbe6f72ceb2fbb9926ba160c85c6975dc5b4db7d2a3effab54688260a6c` | `caadabf51f9b5be21c5f7cfd4745ef1c3f92a7de6a6f96c57d959ce953048961` | result-neutral: only the module docstring's description of the wrong mechanism changed. Every fit set of this study (`hazard_mtp_properties.FIT_SETS`) and every primary draw declares a wrong treatment or censoring model on `levels` only, so no fit reached the classifier route's `DoseOnlyRatio` or the density route's `marginal=True` Gaussian. That classifier read the stacked design's last column, `W2`, not the dose. It is removed, and `learners` now refuses a wrong mechanism off `levels`. The `levels` branches and every learner a fit set builds are unchanged |
| `hazard-mtp` | `src/cleverly/longitudinal/hazard.py` | `dea4d9e78ce9aa2aa7a3913bf7fe0e0ec7a6a2741265d387af3a1f4880c3ec61` | `ff6cadd9809c34ce4f1f5867dd24710b57a47f33b906f84ea1f7a3d67b44d877` | result-neutral: the port of X70 part (c) onto main brings Fix-10 (#640 `efe0ca59`, #641 `e7803113`). A searched bounded step (`step_bound=` under `targeting="iterative"`) now takes the root of the exact slope and stops at a revisited state, and no fit of this study declares `step_bound=`. The walk loss now reads its weights from `_walk_weights`, which returns `HazardInputs.node_weights()`: the loss weight of a policy walk, as the run's inline branch of `walk_loss` read it, and the broadcast observation weight otherwise. Witness: on one machine, 118 property rows (two or three replicates of every fit set: each calibration label including `gaussian_crossfit` and `untruncated_density`, every robustness, necessity, rate, power and iterated-mean fit set) and the first three primary draws of each of the four scenarios were refit at the run commit `7c81ba65` and at this tree. Every estimate, standard error, `covered`, `rejected`, `converged` and final score is bitwise equal, except the ungated `simultaneous_coverage/*__pointwise_joint_control` rows and the primary interval ends, which move with the shipped logit interval of a bounded mean (#637) and are screened in `tests/canonical/interval-audit-screen.csv` (neutral, no flip). Both sides lie within 1.9e-7 standard errors of the committed rows, which another platform wrote |
| `hazard-mtp` | `tests/studies/evidence/properties.py` | `1167356fe67ff14c53c62266c6140c880e0f14af90eaf3914571c6f85dfc1505` | `c290ba1046338aeed9f5c44ba307ab0a495afa0592496c906c4bbbd09c148cea` | result-neutral: the merge of main brings Fix-3 `8a94b611`, which adds the small-sample degrees of freedom and their row columns for a study that declares them. This study declares none, so its rows and summaries take the branches that ran. `tests/unit/test_method_evidence.py` re-summarizes the committed `property-replicates.parquet` with this module and reads the committed `passed` and `property_passed` on every row of `properties.csv`. Witness: on one machine, 118 property rows (two or three replicates of every fit set: each calibration label including `gaussian_crossfit` and `untruncated_density`, every robustness, necessity, rate, power and iterated-mean fit set) and the first three primary draws of each of the four scenarios were refit at the run commit `7c81ba65` and at this tree. Every estimate, standard error, `covered`, `rejected`, `converged` and final score is bitwise equal, except the ungated `simultaneous_coverage/*__pointwise_joint_control` rows and the primary interval ends, which move with the shipped logit interval of a bounded mean (#637) and are screened in `tests/canonical/interval-audit-screen.csv` (neutral, no flip). Both sides lie within 1.9e-7 standard errors of the committed rows, which another platform wrote |
| `hazard-mtp` | `tests/studies/evidence/property_verdicts.py` | `80dd5aa45bdb65f5b8526861035d1012c389d0e6e492eb46febc40fa65a2316e` | `7328e6f3799ffef9128afab0fc2be147bfc7e6907b93230cacaa4a92c8c81cfa` | result-neutral: the merge of main brings `1b495c44`, `a11bcf62` (band-t-reference) and `4c313cda` (the stopping-rule studies), which add rules for families this study does not declare. `tests/unit/test_method_evidence.py` re-summarizes the committed `property-replicates.parquet` with this module and reads the committed `passed` and `property_passed` on every row of `properties.csv`. Witness: on one machine, 118 property rows (two or three replicates of every fit set: each calibration label including `gaussian_crossfit` and `untruncated_density`, every robustness, necessity, rate, power and iterated-mean fit set) and the first three primary draws of each of the four scenarios were refit at the run commit `7c81ba65` and at this tree. Every estimate, standard error, `covered`, `rejected`, `converged` and final score is bitwise equal, except the ungated `simultaneous_coverage/*__pointwise_joint_control` rows and the primary interval ends, which move with the shipped logit interval of a bounded mean (#637) and are screened in `tests/canonical/interval-audit-screen.csv` (neutral, no flip). Both sides lie within 1.9e-7 standard errors of the committed rows, which another platform wrote |
| `hazard-mtp` | `tests/studies/evidence/simultaneous.py` | `0407058d966ab0c455baeab27608b8090015271c512b779e966165e79a97ffc5` | `38c1817a29aef9d6e39b4a45649bc4a3bad226d9aa7182a5f91ef720b398906f` | result-neutral: the merge of main brings Fix-3 `8a94b611`, `5171b3d3` and the band-t-reference commits `1b495c44` and `f36b2ca6`, which add the small-sample and t-band readings behind options this study does not set. Its band cells are refit bitwise equal (witness below). `tests/unit/test_method_evidence.py` re-summarizes the committed `property-replicates.parquet` with this module and reads the committed `passed` and `property_passed` on every row of `properties.csv`. Witness: on one machine, 118 property rows (two or three replicates of every fit set: each calibration label including `gaussian_crossfit` and `untruncated_density`, every robustness, necessity, rate, power and iterated-mean fit set) and the first three primary draws of each of the four scenarios were refit at the run commit `7c81ba65` and at this tree. Every estimate, standard error, `covered`, `rejected`, `converged` and final score is bitwise equal, except the ungated `simultaneous_coverage/*__pointwise_joint_control` rows and the primary interval ends, which move with the shipped logit interval of a bounded mean (#637) and are screened in `tests/canonical/interval-audit-screen.csv` (neutral, no flip). Both sides lie within 1.9e-7 standard errors of the committed rows, which another platform wrote |
| `learned-rule-optimal-compositions` | `src/cleverly/estimators/tmle.py` | `4386b228d5af7ef3a385cc8d0ae6e0cfff3e15da38e8e49618f718b84b31925e` | `fc10d1aa0814ada3a4eb0798856d8636abb6274482519535f5ad0148b0f6ddc8` | result-neutral: registration rewrites only the `learned_rule` paragraph of the `TMLE` class docstring, to say that a known-g fold-evaluated fit under one of the X11 (f3) compositions reads supported (rows `T55`). No code line moved; no fit, draw, seed or verdict reads a docstring |
| `known-mechanism-sample-weights` | `tests/studies/canonical_known_sample_weights.py` | `d4f82619fefcb124b606b777d43d0d729d1d5469f7b6aae68b27001b5a92ec29` | `23cd3bb033f8d8197877a96d99873c8f76dc86a3d1e8450be42029a9349e3631` | result-neutral: at registration the module docstring says the declared run is committed and names the support rows (`T56`, `G64`). No draw, fit, seed, cell or verdict reads the docstring |
| `known-mechanism-sample-weights` | `src/cleverly/longitudinal/estimator.py` | `edd2f147a081bfa456be75478a02e3a886ff1a7196b70a6e044802cc11d0700d` | `30912a1ede53067972b32268496d134a85f232c294481bc6c3bb1734deec1d6e` | result-neutral: the merge of main brings X100 part 1 (#655), which moves the H25 refusal of a truncation replay of a hazard policy walk into `_hazard_mtp_walk` and adds `hazard_mtp_replay` for the capability row. Neither runs in a fit. Witness: on one machine, the three LW fits (`ltmle_sample`, `ltmle_target_flat`, `ltmle_sample_flat`) on three draws at n = 4,000 give bitwise equal estimates and variances for every estimand at the run commit `26b53828` and at this tree |
| `hazard-time-varying` | `tests/studies/canonical_hazard_time_varying.py` | `0a7f1e345847cd10bc468be49e7e453e4e27455df42b1bcb3697392e477e8527` | `3031c0f8020d954c9de2d1ec489b4ee8d25798a60aa30a20b636d38d1affaf28` | result-neutral: registration sets the record's `anchor` to the level-one heading of its evidence page, which the document generator fills, and replaces the declared `G63.held` row specifications with `support_rows()`, which reads the registered rows. No fit, draw, seed or summary reads `anchor` or the support rows |
| `hazard-time-varying` | `src/cleverly/longitudinal/hazard.py` | `587b5017ea7cd364d1d4313af92a79e2ce5f96555c92b0e84f8e76cb5aaee263` | `e85419289ce4b7fed9225cd34918d55328f4c5f83381f4b94ed9ec6b2bc4f9a3` | result-neutral: the port of X70 part (b1) onto main brings Fix-10 (#640 `efe0ca59`, #641 `e7803113`). A searched bounded step (`step_bound=` under `targeting="iterative"`) now takes the root of the exact slope and stops at a revisited state, and no fit of this study declares `step_bound=`. The walk loss now reads its weights from `_walk_weights`, which returns `HazardInputs.node_weights()`: the loss weight of a policy walk, as the run's inline branch of `walk_loss` read it, and the broadcast observation weight otherwise. The port also drops the `markov_order=` refusal (H32) from `refuse_hazard_design`, and no fit of this study declares a Markov order. Witness: on one machine, 113 property rows (three replicates of each calibration fit label `one_cause`, `competing`, `three_arm` and `crossfit`, two of each of the seven robustness arms, whose `one_cause` `mechanism_correct` fits also carry the necessity rows, two or one of each rung of the rate ladder, and two of each iterated-mean fit set; power reads the calibration fits) and the first three primary draws of each of the three scenarios were refit at the run commit `5aeef069` and at this tree. Every estimate, standard error, `converged` and final score is bitwise equal, except the ungated `simultaneous_coverage/*__pointwise_joint_control` rows, one `covered` of an `interval_calibration` risk row at an equal estimate and standard error, and the primary interval ends, which move with the shipped logit interval of a bounded mean (#637) and are screened in `tests/canonical/interval-audit-screen.csv` (neutral, no flip). Both sides lie within 8.2e-9 standard errors of the committed rows, which another platform wrote |
| `hazard-time-varying` | `src/cleverly/longitudinal/hazard_backward.py` | `86ac15b7951aadf48629510e6a3a4d277b41dd5a6e01a875e0f33cd9c204f020` | `b68c40fc2cffbe73b8f3468842498d70ec93844f3dc7052b433ffebc353418b1` | result-neutral: the port removes the `markov_order=` refusal (H32), which no fit of this study reaches, and the X70 classification condition, which only set the support label. No fit, node walk or influence curve reads either. Witness: on one machine, 113 property rows (three replicates of each calibration fit label `one_cause`, `competing`, `three_arm` and `crossfit`, two of each of the seven robustness arms, whose `one_cause` `mechanism_correct` fits also carry the necessity rows, two or one of each rung of the rate ladder, and two of each iterated-mean fit set; power reads the calibration fits) and the first three primary draws of each of the three scenarios were refit at the run commit `5aeef069` and at this tree. Every estimate, standard error, `converged` and final score is bitwise equal, except the ungated `simultaneous_coverage/*__pointwise_joint_control` rows, one `covered` of an `interval_calibration` risk row at an equal estimate and standard error, and the primary interval ends, which move with the shipped logit interval of a bounded mean (#637) and are screened in `tests/canonical/interval-audit-screen.csv` (neutral, no flip). Both sides lie within 8.2e-9 standard errors of the committed rows, which another platform wrote |
| `hazard-time-varying` | `tests/studies/evidence/properties.py` | `1167356fe67ff14c53c62266c6140c880e0f14af90eaf3914571c6f85dfc1505` | `c290ba1046338aeed9f5c44ba307ab0a495afa0592496c906c4bbbd09c148cea` | result-neutral: the merge of main brings Fix-3 `8a94b611`, which adds the small-sample degrees of freedom and their row columns for a study that declares them. This study declares none, so its rows and summaries take the branches that ran. `tests/unit/test_method_evidence.py` re-summarizes the committed `property-replicates.parquet` with this module and reads the committed `passed` and `property_passed` on every row of `properties.csv`. Witness: on one machine, 113 property rows (three replicates of each calibration fit label `one_cause`, `competing`, `three_arm` and `crossfit`, two of each of the seven robustness arms, whose `one_cause` `mechanism_correct` fits also carry the necessity rows, two or one of each rung of the rate ladder, and two of each iterated-mean fit set; power reads the calibration fits) and the first three primary draws of each of the three scenarios were refit at the run commit `5aeef069` and at this tree. Every estimate, standard error, `converged` and final score is bitwise equal, except the ungated `simultaneous_coverage/*__pointwise_joint_control` rows, one `covered` of an `interval_calibration` risk row at an equal estimate and standard error, and the primary interval ends, which move with the shipped logit interval of a bounded mean (#637) and are screened in `tests/canonical/interval-audit-screen.csv` (neutral, no flip). Both sides lie within 8.2e-9 standard errors of the committed rows, which another platform wrote |
| `hazard-time-varying` | `tests/studies/evidence/property_verdicts.py` | `80dd5aa45bdb65f5b8526861035d1012c389d0e6e492eb46febc40fa65a2316e` | `7328e6f3799ffef9128afab0fc2be147bfc7e6907b93230cacaa4a92c8c81cfa` | result-neutral: the merge of main brings `1b495c44`, `a11bcf62` (band-t-reference) and `4c313cda` (the stopping-rule studies), which add rules for families this study does not declare. `tests/unit/test_method_evidence.py` re-summarizes the committed `property-replicates.parquet` with this module and reads the committed `passed` and `property_passed` on every row of `properties.csv`. Witness: on one machine, 113 property rows (three replicates of each calibration fit label `one_cause`, `competing`, `three_arm` and `crossfit`, two of each of the seven robustness arms, whose `one_cause` `mechanism_correct` fits also carry the necessity rows, two or one of each rung of the rate ladder, and two of each iterated-mean fit set; power reads the calibration fits) and the first three primary draws of each of the three scenarios were refit at the run commit `5aeef069` and at this tree. Every estimate, standard error, `converged` and final score is bitwise equal, except the ungated `simultaneous_coverage/*__pointwise_joint_control` rows, one `covered` of an `interval_calibration` risk row at an equal estimate and standard error, and the primary interval ends, which move with the shipped logit interval of a bounded mean (#637) and are screened in `tests/canonical/interval-audit-screen.csv` (neutral, no flip). Both sides lie within 8.2e-9 standard errors of the committed rows, which another platform wrote |
| `hazard-time-varying` | `tests/studies/evidence/simultaneous.py` | `0407058d966ab0c455baeab27608b8090015271c512b779e966165e79a97ffc5` | `38c1817a29aef9d6e39b4a45649bc4a3bad226d9aa7182a5f91ef720b398906f` | result-neutral: the merge of main brings Fix-3 `8a94b611`, `5171b3d3` and the band-t-reference commits `1b495c44` and `f36b2ca6`, which add the small-sample and t-band readings behind options this study does not set. Its band cells are refit bitwise equal in estimate and standard error (witness below). `tests/unit/test_method_evidence.py` re-summarizes the committed `property-replicates.parquet` with this module and reads the committed `passed` and `property_passed` on every row of `properties.csv`. Witness: on one machine, 113 property rows (three replicates of each calibration fit label `one_cause`, `competing`, `three_arm` and `crossfit`, two of each of the seven robustness arms, whose `one_cause` `mechanism_correct` fits also carry the necessity rows, two or one of each rung of the rate ladder, and two of each iterated-mean fit set; power reads the calibration fits) and the first three primary draws of each of the three scenarios were refit at the run commit `5aeef069` and at this tree. Every estimate, standard error, `converged` and final score is bitwise equal, except the ungated `simultaneous_coverage/*__pointwise_joint_control` rows, one `covered` of an `interval_calibration` risk row at an equal estimate and standard error, and the primary interval ends, which move with the shipped logit interval of a bounded mean (#637) and are screened in `tests/canonical/interval-audit-screen.csv` (neutral, no flip). Both sides lie within 8.2e-9 standard errors of the committed rows, which another platform wrote |
| `hazard-multinode` | `tests/studies/canonical_hazard_multinode.py` | `db75eac89b37590502c49ebb02609dd8664b08a824e22f6f46de70292d284d3b` | `4c6c093147c5a7d32804369e02d4c3a2bee0756f15c56de246139cd6c4a86254` | result-neutral: registration sets the record's `anchor` to the level-one heading of its evidence page, which the document generator fills, and adds `support_rows()`, which reads the registered `G62` rows, with the fit and cell names they cover. No fit, draw, seed or summary reads `anchor` or the support rows |
| `hazard-multinode` | `src/cleverly/longitudinal/hazard.py` | `6931c7903adfafbbd187df95dc58acc23c9cdcbf161622df7f0ce7cb09d8b073` | `31da4754fa424bc50cb6ff7a42273f7f6716a52da3fbc1b3387296d1692d970c` | result-neutral: the port of X70 part (a) onto the (b1) branch brings Fix-10 (#640 `efe0ca59`, #641 `e7803113`). A searched bounded step (`step_bound=` under `targeting="iterative"`) now takes the root of the exact slope and stops at a revisited state; its line search reads the observed slot through `HazardInputs.at_observed`, as the walk loss does, and no fit of this study declares `step_bound=`. The walk loss reads its weights from `_walk_weights`, which returns `HazardInputs.node_weights()`, the weights the run's inline branch read. The (b1) port adds the fields and the backward pass of a held design with covariates after baseline, which a design with a treatment at several nodes never reaches, narrows H2 to a design with several nodes and a covariate after baseline, which no fit of this study declares, and drops the `markov_order=` refusal (H32), which no fit of this study reaches. Witness: on one machine, 154 property rows (four replicates of each of the three calibration fit labels `base`, `four` and `msm`, two of each of the four robustness configurations, of the route `mechanism_correct` fit and of the node-only hazard learner, two, two and one of the rungs of the rate ladder, two of each iterated-mean fit set, and one one-step walk; power and targeting necessity read the shared fits) and the first four primary draws of each of the three scenarios (204 rows) were refit at the run commit `5ba870d8` and at this tree. The run commit reproduces the committed rows bitwise. Every estimate, standard error, `rejected`, `converged`, final score and iteration count is bitwise equal at this tree, except the ungated `simultaneous_coverage/*__pointwise_joint_control` rows (at most 0.060 standard errors) and the primary interval ends of 108 bounded-mean risk rows, which move with the shipped logit interval of a bounded mean (#637). One primary `covered` flips at an equal estimate and standard error, and `tests/canonical/interval-audit-screen.csv` screens the study neutral The H2 message was later reworded (a node-1 block is named as a time-varying covariate, not one measured after baseline); no fit of this study reaches H2 |
| `hazard-multinode` | `src/cleverly/msm.py` | `2846a29655dd80c6850917229c84afe4d6195094d5b07511e4a4dfc5fba08721` | `937097541742f4ccd5799b729bf0dbb0abd0423c5c7b0374a2c5275c4a74c7e2` | result-neutral: the merge of main brings `d58cccd0`, which widens the interval of `working_model_means` by the score margin under a declared stopping rule. The study declares no stopping rule and reads no `working_model_means` interval; its working-model rows read the coefficients. Witness: on one machine, 154 property rows (four replicates of each of the three calibration fit labels `base`, `four` and `msm`, two of each of the four robustness configurations, of the route `mechanism_correct` fit and of the node-only hazard learner, two, two and one of the rungs of the rate ladder, two of each iterated-mean fit set, and one one-step walk; power and targeting necessity read the shared fits) and the first four primary draws of each of the three scenarios (204 rows) were refit at the run commit `5ba870d8` and at this tree. The run commit reproduces the committed rows bitwise. Every estimate, standard error, `rejected`, `converged`, final score and iteration count is bitwise equal at this tree, except the ungated `simultaneous_coverage/*__pointwise_joint_control` rows (at most 0.060 standard errors) and the primary interval ends of 108 bounded-mean risk rows, which move with the shipped logit interval of a bounded mean (#637). One primary `covered` flips at an equal estimate and standard error, and `tests/canonical/interval-audit-screen.csv` screens the study neutral |
| `hazard-multinode` | `tests/studies/evidence/properties.py` | `1167356fe67ff14c53c62266c6140c880e0f14af90eaf3914571c6f85dfc1505` | `c290ba1046338aeed9f5c44ba307ab0a495afa0592496c906c4bbbd09c148cea` | result-neutral: the merge of main brings Fix-3 `8a94b611`, which adds the small-sample degrees of freedom and their row columns for a study that declares them. This study declares none, so its rows and summaries take the branches that ran. `tests/unit/test_method_evidence.py` re-summarizes the committed `property-replicates.parquet` with this module and reads the committed `passed` and `property_passed` on every row of `properties.csv`. Witness: on one machine, 154 property rows (four replicates of each of the three calibration fit labels `base`, `four` and `msm`, two of each of the four robustness configurations, of the route `mechanism_correct` fit and of the node-only hazard learner, two, two and one of the rungs of the rate ladder, two of each iterated-mean fit set, and one one-step walk; power and targeting necessity read the shared fits) and the first four primary draws of each of the three scenarios (204 rows) were refit at the run commit `5ba870d8` and at this tree. The run commit reproduces the committed rows bitwise. Every estimate, standard error, `rejected`, `converged`, final score and iteration count is bitwise equal at this tree, except the ungated `simultaneous_coverage/*__pointwise_joint_control` rows (at most 0.060 standard errors) and the primary interval ends of 108 bounded-mean risk rows, which move with the shipped logit interval of a bounded mean (#637). One primary `covered` flips at an equal estimate and standard error, and `tests/canonical/interval-audit-screen.csv` screens the study neutral |
| `hazard-multinode` | `tests/studies/evidence/property_verdicts.py` | `80dd5aa45bdb65f5b8526861035d1012c389d0e6e492eb46febc40fa65a2316e` | `7328e6f3799ffef9128afab0fc2be147bfc7e6907b93230cacaa4a92c8c81cfa` | result-neutral: the merge of main brings `1b495c44`, `a11bcf62` (band-t-reference) and `4c313cda` (the stopping-rule studies), which add rules for families this study does not declare. `tests/unit/test_method_evidence.py` re-summarizes the committed `property-replicates.parquet` with this module and reads the committed `passed` and `property_passed` on every row of `properties.csv`. Witness: on one machine, 154 property rows (four replicates of each of the three calibration fit labels `base`, `four` and `msm`, two of each of the four robustness configurations, of the route `mechanism_correct` fit and of the node-only hazard learner, two, two and one of the rungs of the rate ladder, two of each iterated-mean fit set, and one one-step walk; power and targeting necessity read the shared fits) and the first four primary draws of each of the three scenarios (204 rows) were refit at the run commit `5ba870d8` and at this tree. The run commit reproduces the committed rows bitwise. Every estimate, standard error, `rejected`, `converged`, final score and iteration count is bitwise equal at this tree, except the ungated `simultaneous_coverage/*__pointwise_joint_control` rows (at most 0.060 standard errors) and the primary interval ends of 108 bounded-mean risk rows, which move with the shipped logit interval of a bounded mean (#637). One primary `covered` flips at an equal estimate and standard error, and `tests/canonical/interval-audit-screen.csv` screens the study neutral |
| `hazard-multinode` | `tests/studies/evidence/simultaneous.py` | `0407058d966ab0c455baeab27608b8090015271c512b779e966165e79a97ffc5` | `38c1817a29aef9d6e39b4a45649bc4a3bad226d9aa7182a5f91ef720b398906f` | result-neutral: the merge of main brings Fix-3 `8a94b611`, `5171b3d3` and the band-t-reference commits `1b495c44` and `f36b2ca6`, which add the small-sample and t-band readings behind options this study does not set. Its band cells are refit bitwise equal, apart from the ungated pointwise-joint controls (witness below). `tests/unit/test_method_evidence.py` re-summarizes the committed `property-replicates.parquet` with this module and reads the committed `passed` and `property_passed` on every row of `properties.csv`. Witness: on one machine, 154 property rows (four replicates of each of the three calibration fit labels `base`, `four` and `msm`, two of each of the four robustness configurations, of the route `mechanism_correct` fit and of the node-only hazard learner, two, two and one of the rungs of the rate ladder, two of each iterated-mean fit set, and one one-step walk; power and targeting necessity read the shared fits) and the first four primary draws of each of the three scenarios (204 rows) were refit at the run commit `5ba870d8` and at this tree. The run commit reproduces the committed rows bitwise. Every estimate, standard error, `rejected`, `converged`, final score and iteration count is bitwise equal at this tree, except the ungated `simultaneous_coverage/*__pointwise_joint_control` rows (at most 0.060 standard errors) and the primary interval ends of 108 bounded-mean risk rows, which move with the shipped logit interval of a bounded mean (#637). One primary `covered` flips at an equal estimate and standard error, and `tests/canonical/interval-audit-screen.csv` screens the study neutral |
| `hazard-multinode` | `tests/studies/canonical_hazard_multinode.py` | `db75eac89b37590502c49ebb02609dd8664b08a824e22f6f46de70292d284d3b` | `c39a692104a5b1d38d8b1ffb83f22e0f6d77c10bd9b2b7ecee205e5fc623fafa` | result-neutral: after X54 part (i) an estimate that reads a held prefix cell keeps the `influence_curve` status and carries `node`, the boundary-node supplement, where the run saw `constant_node_plugin`. `refuse_held_cells` now also raises `HeldCellError` when an estimate carries `node`, so a held draw stays the lost replicate it was when the study ran, as `canonical_survival_node_bounds.refuse_constant_nodes` does. An estimate carries `node` exactly when a regimen it reads holds a cell with followers, the case that gave `constant_node_plugin` before, so the same draws are lost. Witness: `TestTheHeldCells.test_the_held_fit_is_a_recorded_lost_replicate` |
| `hazard-time-varying` | `tests/studies/canonical_hazard_time_varying.py` | `0a7f1e345847cd10bc468be49e7e453e4e27455df42b1bcb3697392e477e8527` | `1a38e66d989547d2fd2bd2fdaec1dac952ef1075ae443f26358cf379e4b1c165` | result-neutral: `refuse_held_cells` also raises `HeldCellError` when an estimate carries `node`, the boundary-node supplement of X54 part (i). The study's fits have covariates after baseline, which the supplement's reach leaves out (`hazard_later_covariates`), so a held cell gives `constant_node_plugin` as when the study ran and the new branch never fires there. It keeps a held draw a lost replicate if that reach changes. Witness: `TestTheHeldCells.test_the_held_fit_is_a_recorded_lost_replicate`. The current hash also carries X117's anchor edit, recorded in "Title, anchor and docstring edits of X117" below |
| `hazard-time-varying-multinode` | `tests/studies/canonical_hazard_time_varying_multinode.py` | `76817c19b8f1c61a4e32574ff8b0cf2a0f0ee425c50d204a245aec8ec321fdf1` | `7565d2819dc6e09282804f6e8f531dec846a54d3c56a7112d2675574c4a7bba3` | result-neutral: registration sets the record's `anchor` to the level-one heading of its evidence page, which the document generator fills, adds `G63_MULTINODE_FITS`, `G63_MULTINODE_BANDED` and `support_rows()`, which reads the registered rows, adds `multinode_rule` to the cells of `G63.multinode.in_sample`, and rewrites the module docstring and the comments on the support rows. No fit, draw, seed or summary reads `anchor`, the docstring or the support rows. Every other module the manifest hashes, `src/cleverly/longitudinal/hazard.py` and `src/cleverly/longitudinal/hazard_backward.py` among them, is byte-identical to the run at `10d19ab9` on this tree. Witness: on one machine, two replicates of each of the 12 property fit sets (78 committed property rows: both calibration fit labels, every robustness configuration and the untargeted arm, each rate rung and the iterated-mean fit set; the necessity and power cells read these fits) and the first three primary draws (63 rows) were refit at this tree, and every truth, estimate, standard error, final score, `covered`, `rejected` and `converged` is bitwise equal to the committed rows, as is every primary interval end and initial estimate. The lost replicate 14,254 of the `crossfit` calibration fit set refits to the same stalled walk, final relative score 0.008868 |
| `point-shift-learned-density` | `tests/studies/point_shift_learned_density.py` | `52538065a7f3e53a92e81f411e48395127a1dcccce2b3d8fc20f5a9654c729fa` | `00611cf39b481a6768a9bdb76a192487b187f83dd65d7a08e9d8698ff51fee81` | result-neutral: registration narrowed `support_row()` (its options gain `density_learner`, the measured booster's signature, and `density_bins`), rewrote `ROW_LIMITS` and its docstring. Only the support-row registry and the design tests read them; no draw, fit, seed, cell or verdict does, so a regeneration would write the same rows |
| `point-shift-learned-density` | `src/cleverly/_support.py` | `f84bfe58fa1d438dd85d3a14a674078ddfcf1ff264c831fc3e4fea7b9bb66722` | `91b04ab069814ae57f08db8672404cc99de5ea2125b56af8f997661ecf219996` | result-neutral: `point_key` adds the options `density_learner` and `density_bins` to a cross-fitted continuous density-route policy fit, from the new `density_learner_signature`. The key decides only the support label; no estimate, standard error, interval or study verdict reads it |
| `point-mtp-tuning` | `tests/studies/point_mtp_tuning_properties.py` | `11e2b72baa1844e689d8b2e5f25bd0860e04c13676531eb3d3a0a283c6be2224` | `e84dce1e33852c0fe681e696afc78af601190d816c2565fc580d87d5cac3d6a2` | result-neutral: registration gives `DeclaredLaw` a truth-substitution control, so `declared_cells()` reports the substituted truth of the `pooled_tuner_truth_control` and `respondent_truth_control` rows. Only `tests/unit/test_method_evidence.py` reads `declared_cells()`; the run path scores those rows through `substituted_truth` in `_fit_rows`, which did not change |
| `continuous-survival-bootstrap` | `tests/studies/continuous_survival_bootstrap.py` | `f5918886c0e965176bda4d4687c9887a6249ac1836fd0a2613f0df9b4989f428` | `c5b6d99d3a1bd697712d3e1564a8bf6ced7fb2f30e82aa791214ff5cab8a734e` | result-neutral: the registration adds `account_failures`, which returns an empty audit frame, and two docstring sentences. No draw, fit, seed or published table reads it; only the accounting of a lost fit does, and "The recounted hook accounting of `continuous-survival-bootstrap`" records what it changed |
| `continuous-survival-bootstrap` | `tests/studies/canonical_stratified_incremental_msm.py` | `c53a6365f91e03ab6876c36624e6034390a0510288f4eac0c5a186bf96b98f04` | `1f01201cc69d136589dc721ebdec747a50349db537aafdc9d7eb190a14818afd` | result-neutral: the merge of main renames the record's `anchor` string. The study imports the module only through `tests/studies/continuous_survival.py` and calls nothing in it |
| `continuous-survival-bootstrap` | `tests/discrete_law.py` | `71a2e5d3c64d0018c2615e4f5b26568edc70ce6d9cce5f1495484f55a80675af` | `60f51afac1ae331d4243795d81360440232bcd11c9502403f320e09097c5e48e` | result-neutral: the merge of main adds the natural course beside the learned rule (`NATURAL_COURSE_LABEL` and its truth branch). The study imports the module only through `tests/studies/continuous_survival.py` and draws from its own continuous-time law |
| `continuous-survival-bootstrap-cross-fitted` | `tests/studies/continuous_survival_bootstrap_cross_fitted.py` | `cc308fd42a1292bc3de4d381a1ff1394d5c65fb78b578f8e8606185c4e0ab9a6` | `bdc3a51152a2050f9f0968c0019904ce4bffa223d3d7be388badf2178e089ad1` | result-neutral: the registration points the record's `document` at its own evidence page, and removes the `scientific_failures` hook, which returned no audit, with a docstring line saying so. No draw, fit, seed or table reads `document`, and with `extra_artifacts` and `account_failures` still defined, `failures.hook_accounting` reads the lost fits as before |
| `continuous-survival-bootstrap-cross-fitted` | `tests/studies/continuous_survival_bootstrap.py` | `f5918886c0e965176bda4d4687c9887a6249ac1836fd0a2613f0df9b4989f428` | `c5b6d99d3a1bd697712d3e1564a8bf6ced7fb2f30e82aa791214ff5cab8a734e` | result-neutral: the edit recorded above for `continuous-survival-bootstrap`, which adds `account_failures` with its docstring and import, and one module-docstring sentence, to the gated module. This record's fits call the module's other functions, which are unchanged, and its own `account_failures` does not call the new one |
| `continuous-survival-bootstrap-cross-fitted` | `tests/studies/evidence/inference.py` | `a7218e074c494502f360a31e68a0f64f0f447fd6f70967a559270b177b2df18d` | `ab9243949aae0afa06f847e19ef016f1ed0ce222d1dc50a0fdb30ce9c1b8da27` | result-neutral: the merge of main adds `bootstrap_each` and its import and leaves every existing function byte-identical. The record's tables call none of the new code |
| `continuous-survival-bootstrap-cross-fitted` | `tests/studies/canonical_stratified_incremental_msm.py` | `c53a6365f91e03ab6876c36624e6034390a0510288f4eac0c5a186bf96b98f04` | `b6ec6c2745bd75be81c0058a3741c85a5d9f8b286a5e3a0a89a4168f750c0d33` | result-neutral: the merge of main renames the record's `anchor` string and marks the study's `CellFrequency` learner `cleverly_learner_family = "donsker"` (X129). The study imports the module only through `tests/studies/continuous_survival.py` and calls nothing in it |
| `continuous-survival-bootstrap-cross-fitted` | `tests/studies/stratified_incremental_msm_properties.py` | `628403ef4caf95d465f20c8d44e510a405eaa95ab66db9a8478aa6bba42482d6` | `1e3890eea046c2f2013ef8706e5893c76a5af9c6bce177dff3c15570faeffaea` | result-neutral: the merge of main marks `DoseInteraction` `cleverly_learner_family = "donsker"` (X129). The study imports the module only through `tests/studies/continuous_survival.py` and fits none of its learners |
| `continuous-survival-bootstrap-cross-fitted` | `tests/discrete_law.py` | `71a2e5d3c64d0018c2615e4f5b26568edc70ce6d9cce5f1495484f55a80675af` | `60f51afac1ae331d4243795d81360440232bcd11c9502403f320e09097c5e48e` | result-neutral: the merge of main adds the natural course beside the learned rule, as recorded for `continuous-survival-bootstrap`. The study draws from its own continuous-time law |
| `learner-assessment-point` | `tests/studies/learner_assessment_point.py` | `2653d989d8a51e207f3e0ca6e158ab8f31ce040c34aa08ca0fb685c9ca753fd0` | `9c8739aaf5530af5518271f6d2b9e458c8b40a82638be4383e6dc5e404366a3f` | result-neutral: #963 adds `property_sample`, and `ladder_set`, `drift_set`, `study_set` and `status_draw` take the drawn `frame=`, so the property loop draws outside the fit (F5). The frame is `draw_law(LAW, n, sample_seed(...))`, the same call with the same seed the helpers made inside; a status key's estimate and SE are equal on both paths |
| `learner-assessment-point` | `tests/studies/learner_assessment_point_properties.py` | `c5f598692ace4c0cd5cc7486154815d2520ed142cfe5f56569f95c0f2e58d318` | `5df96a778865411f3805807cbd5e0a52ac1a22d8924a8ac46d7d31ec7618a8ff` | result-neutral: #963 passes `draw=_draw` to `fit_properties`, and each row builder takes the drawn frame; the keys, cells, seeds and fits are unchanged |
| `learner-assessment-point` | `tests/studies/_learner_assessment_cells.py` | `44cca57c1edc0f5050c9416b56254387a1e41c632601ef9fb601d7645ab14637` | `ab95aa10b25a8680d12fdfd5f3e111ee20cd5325433353679dc7eedcad485427` | result-neutral: #963 gives `subsample_sample`, `drift_sample`, `study_delta` and `direct_sample` an optional `frame=`; without it they draw exactly as before |
| `learner-assessment-point` | `tests/studies/_learner_assessment_laws.py` | `b2d97a870295e5b8a3bfaa4bbec1f61f58dc1caa4c2783ada40e383bd491d9b8` | `987d6e0bc850b1149c3dc451de8cbfb289a6b0de864864e404d1b8ee5fff1b83` | result-neutral: #963 gives `direct_row` an optional `frame=`; without it it draws exactly as before |
| `learner-assessment-point` | `tests/studies/evidence/property_verdicts.py` | `63b518d7ce679a9c11159b428eef036c277e6733ac341f1590ec76ba5cf2b376` | `2dae02fc93085d20e20f954b148f1e4c0f5dd4d173f56c7e958ec89b13950490` | result-neutral for this study: the X5 commits on main move the `interval_calibration` SE-ratio columns into `ratio_columns` and add the mediation families' verdicts. This study has no `interval_calibration` or mediation cell, and the fast tier's recomputation of its summary from the committed rows reproduces `properties.csv` |
| `learner-assessment-families` | `tests/studies/learner_assessment_families.py` | `9316b87188b7bfacd427cbdb7111decfaca5e8e87e8cbc09eb4497c404dd8526` | `3d1778484343ccab4e920c9c9a2272ac94e0cdce24bcd2bf380270f9463aaf9d` | result-neutral: the registration rewrites the module docstring's status paragraph (registered, the screen and pilot ran). No code line changes |
| `learner-assessment-longitudinal` | `tests/studies/learner_assessment_longitudinal.py` | `8362fc27d1464fc6bab31877cff032de64af7d08fbd6b6b6e29293d231ccd37b` | `b8587ed426289dbadd8c152123374b81e39a89e000eb433f68344ed7b0f485fb` | result-neutral: after the run at `b31ed819`, the module docstring says the study is registered; `CONFIGURATION` drops `"n"`, which the record owns and `write_manifest` refuses, and the merge read the same `N` from the record. No value the study computes reads a docstring |
| `learner-assessment-longitudinal` | `tests/studies/_learner_assessment_longitudinal_laws.py` | `281a93e981380384665022c6fd483116ac20688971a8b3e0e292d88ab70665b2` | `444eb5e3f0a5a81d5d8fecccabfb8126927f963581797637566f807c7dc301be` | result-neutral: after the run at `b31ed819`, the module docstring names the bounds `LC_Q_BOUNDS` and `LM_Q_BOUNDS` in place of their literal values. The constants are unchanged, and Python reads no docstring for a value the study computes |
| `inverse-weight-calibration` | `tests/studies/inverse_weight_calibration.py` | `36bf85007e97caa789327a4657a1d1fdfab617b38e8ac510ad445ac381d50119` | `786a6bd4622c91d18681c6f3d21f8cb245e6b8db9f1e90a85b4f0bd6ce714e81` | result-neutral, two edits after the run at `9ae9e6bc`. (1) The module's own `_beta_quantile` moved to `cleverly.utils.quantiles.beta_quantile`, which checks each quantile against `beta.cdf` at a tighter tolerance (1e-9) and re-solves by Brent's method where it misses; the gates' Clopper-Pearson bounds read it, and their verdicts recompute unchanged from the committed rows. (2) X177-F4: `_large_call` patches the point cap under its new name, `_POINT_WORK_CAP`, to 1, so B2N still reaches `normal_large`, which the change does not touch; its `RuntimeError` guard stops the run if the patch reaches nothing. The point balance cells at n = 2,000 stay under the new cap at their default draws, and a regeneration would move the drawn and observed SMDs (`w1_smd` of bal2) in the last bit only, through the new summation order |

## The learner-assessment-point checkpoint reuse

`learner-assessment-point` fitted every primary and property key at commit `5a646ef0`. That run
stopped at `write_manifest`, because its configuration block carried the key `n`, which the
record also owns. `27b00fcb` renamed the key to `property_n` and changes nothing else:
`git diff 5a646ef0 27b00fcb` is that one line of `tests/studies/learner_assessment_point.py`, and
only `write_manifest` reads `CONFIGURATION`. The resume key covers the code, so the rerun at
`27b00fcb` started in a new scratch directory. The runner copied the 1,000 primary and 5,350
property checkpoints of the `5a646ef0` scratch into it, and the rerun reused all of them
(`run.log`: "reused the Python phase") and refit nothing. The manifest records `27b00fcb`. The
draws and fits are those of `5a646ef0`, whose modules have the same bytes as `27b00fcb`'s except
that line.

## The two band-t-reference runs

`band-t-reference` ran at commit `a11bcf62` and `band-t-reference-held-out` at commit
`71076110`, each from a clean worktree, as `generated_with.subject.cleverly_commit` of each
manifest records. The held-out run at `a11bcf62` stopped after its fits, because its
configuration block carried the key `replicates`, which the record also owns, and
`write_manifest` refuses such a key. `71076110` renamed the key to `declared_replicates_source`,
and the held-out study ran again whole at that commit. `git diff a11bcf62 71076110` touches two files:
`tests/studies/band_t_reference_held_out.py`, in that one configuration key, a descriptive string
no computation reads, and `tests/unit/test_band_t_reference_design.py`, which gained a check that
no configuration key names a record field. No module the main study's manifest lists changed
between the two commits, and every other module the held-out manifest lists has the same bytes at
both, so the two runs drew and fitted with the same code.

## The constant-arm skip in `joint_coverage_rows` (Fix-9)

Fix-9 changed `tests/studies/evidence/simultaneous.py` from
`f5963ad424b9c2372bfa48c08927b3db012c07d7e9ffce553802fc9a43b0661b` to
`e127a51b6de3e6b502755d649f9b1047643bd7692a8f2b858b6c014f4ce03f85`. Since Fix-3 the package builds
no band over a family that holds a `constant_arm_cell_plugin` estimate. `joint_coverage_rows` then
raised `AssertionError`, which is not a recordable failure, so the property phase stopped. The
`canonical-stratified-incremental-msm` run at `58538bfa` stopped this way at the ipsi calibration
replicate 398, whose treated arm of stratum `V=2` has one observed outcome value. The row builder
now counts such a skipped band as not covered, with the refused-band sentinel, as
`band-t-reference` already does. It also raises if a fit builds a band over a constant arm cell.
The edit is result-neutral for every committed record: the new branch runs only
where the old code raised, and a run that raised wrote no record.

## The plain-form `longitudinal-mtp` regeneration (X337)

`longitudinal-mtp` is a planned study of the band wave, so `band_rerun.REGENERATED` holds its
regeneration to a full run at the listed commit `e699880e`. Its driver has only the plain form,
which writes the artifacts into the study directory before `write_manifest` reads `git status`. Its
manifest therefore records `cleverly_worktree_clean: false`, as every plain-form manifest does.
`band_rerun.PLAIN_FORM` accepts that flag for this study alone, and only while every hash in its
`study_module_sha256` and `reference_sha256` equals the file at `e699880e`. All 28 do.
Witness: replicates 0 and 1 of each fit set and of the band (76 rows, the calibration controls
included) were refit at `e699880e` and compared with the committed `property-replicates.parquet`.
All agree within 1e-12 standard errors in estimate and standard error, and every `covered` is
equal. A code change on a path these fits run would have moved those rows; a change on a path they
do not reach would not show here. The hash check reads git history, so it runs locally; CI's
shallow checkout skips it, as it skips the ancestry check. This run replaces the Fix-9 run at
`58538bfa`.

## Completed manifest provenance

The stacked missing-outcome natural-course manifest initially omitted two Python helpers that
produced its rows. The manifest now records their SHA-256 values. No fitted row or verdict changed.

The manifest names commit `f899841` for the run. It also records `cleverly_worktree_clean=false`,
so that commit does not reconstruct the executed tree. The other recorded module hashes match
commit `df0b3cf`. The study runner hash matches `df0b3cf` and not `f899841`.

Both added files have the same bytes at `f899841` and at `df0b3cf`. The git blobs at both commits
hash to the recorded values. Each file therefore matches the run under either commit.

The study also loads `tests/studies/evidence/pairing.py` through the shared evidence framework.
The manifest does not record that file. `tests/unit/test_study_provenance.py` excludes the
framework from the required module list, so this is not a gap.

| study | added source | recorded SHA-256 | judgement |
| --- | --- | --- | --- |
| stacked missing-outcome natural-course CV-TMLE | `tests/studies/point_study_helpers.py` | `f7fa94d4116739718c78000f7d51d506a7907af9c8c0a02bf5354eeab4738d5a` | result-neutral: the helper serialized the existing initial estimate and primary rows. Its bytes are identical at `f899841` and `df0b3cf` |
| stacked missing-outcome natural-course CV-TMLE | `tests/conftest.py` | `6e991807afeae6a901f953040ab9080b86baed5e7a9a7ed043f7d6f4f6fb45ea` | result-neutral: the property study used its oracle outcome and response learners. Its bytes are identical at `f899841` and `df0b3cf` |

## Property phases fitted outside the driver

The `vector-mtp` property rows were not fitted by `tests.canonical.vector_mtp.regenerate`. Its
manifest names the commit that wrote the primary rows and the manifest. The property phase ran
earlier, at commit `8b0e5b9b`, and that commit does not appear in the manifest.

A chunk driver fitted each fit set of `FIT_SETS` in replicate chunks of 1,200 (1,000 for a
necessity pair) and wrote the `REPLICATE_COLUMNS` of each chunk to a file. Two machines ran the
driver at `8b0e5b9b`: a Linux container and a Windows host. The head's own property contract
assembled the 98 chunk files. That contract is `generate_property_rows` with its `fit_properties`
replaced by a read of the chunk rows, then `tests.canonical.regenerate._property_artifacts`.
The committed `properties.csv` and `property-replicates.csv.gz` are that assembly. The fitted rows come from `8b0e5b9b`. The derived controls, the summary and the verdicts come from the head's code. No property
fit raised, so no property failure file is committed. The run then used
`regenerate --skip-properties`, which copies the committed property files unchanged. That run
writes no `property_failure_bound` key.

The evidence that the head reproduces the `8b0e5b9b` rows is a run at a budget of two
replications per fit set. The head's own property phase (`generate_property_rows(budget=2)`
through `_property_artifacts`, one job) wrote the same `properties.csv` and
`property-replicates.csv.gz` bytes as the chunk assembly of `8b0e5b9b` parts at that budget.
The check ran again after the merges of `1dd77126` (X41) and `5a8b31c7` (X16, #308), and gave the same bytes each time.

Thirteen chunks ran on both machines. In those 14,400 rows, every key column, `truth`, `n`,
`requested_replicates`, `failed_replicates`, `covered` and `rejected` agree exactly. The largest
absolute difference is 2.2e-15 in `estimate` and 9.7e-17 in `std_error`. Where both machines
wrote a chunk, the committed rows use the Linux file.

| fit set | chunks | machine |
| --- | --- | --- |
| `interval_calibration` `point_vector_density` | 20 | Linux |
| `interval_calibration` `point_vector_classifier` | 9 | Linux |
| `interval_calibration` `longitudinal_vector_density` | 8 | Linux |
| `interval_calibration` `longitudinal_vector_classifier` | 9 | Linux |
| `interval_calibration` `longitudinal_vector_ordered_density` | 16 | Linux. Replicates 16,800 to 19,200 also ran on Windows |
| `interval_calibration` `longitudinal_vector_ordered_classifier` | 9 | Linux. Every chunk also ran on Windows |
| `double_robustness` `point_vector_ordered_density__both_correct` | 2 | Linux. Both chunks also ran on Windows |
| `double_robustness`, the other eleven cells | 22 | Windows |
| `preimage_necessity`, `jacobian_necessity`, `image_necessity` | 3 | Windows |

The manifest's `study_module_sha256` records the head's modules. Six of them differ from the
bytes that fitted the property rows, and the package source under `src/` also changed. The budget-two check above covers each difference.

| study | source | SHA-256 at `8b0e5b9b` | judgement |
| --- | --- | --- | --- |
| `vector-mtp` | `tests/studies/canonical_vector_mtp.py` | `c8e5d17447e167c58d1279e32b316702404807c275adfac47afbdbfcde7112b4` | result-neutral for the property rows: the budget-two output is byte-identical |
| `vector-mtp` | `tests/studies/vector_mtp_properties.py` | `d5382fb5579133e43203a63b1f0fbf7018f89c592a2d1a584c0f64cf4621b431` | result-neutral for the property rows: the budget-two output is byte-identical |
| `vector-mtp` | `tests/studies/canonical_categorical_ltmle.py` | `e41665c8b3337381f1077d5a036b9ba7f02e3527914c3ea6ac0816088af55331` | result-neutral for the property rows: the budget-two output is byte-identical |
| `vector-mtp` | `tests/studies/canonical_ltmle.py` | `3f15ff47823c8ff791fca05d12511f53786e4d89ad7bac4f954e5d735656ad6c` | result-neutral for the property rows: the budget-two output is byte-identical |
| `vector-mtp` | `tests/studies/evidence/properties.py` | `47031348a18c7f610dd2e47441ed50d6a05bf120bceace63bfe93e6c7c7611ab` | result-neutral for the property rows: the budget-two output is byte-identical |
| `vector-mtp` | `tests/studies/evidence/property_verdicts.py` | `5e65c9ecce2c7d4e34d5d9bdd825ef7d41cf550c2138fa3d9621c4dd0028a4ef` | result-neutral for the property rows: the budget-two output is byte-identical |

## Property fit sets inherited by the repeated cross-fit rerun

The first declared run of `longitudinal-repeated-crossfit` read the `simultaneous_coverage` band
and the `repeat_increment` pair off the calibration fits, so those families shared sample
streams with `interval_calibration`. The rerun draws each of the two families its own samples:
the fit sets `band_d`, `band_i`, `band_s`, `band_c`, `band_m` (2,400 replications each) and
`increment_s` (2,800). Every other fit set keeps its law, size, replication count, seed label and
fit. The rerun fits the new fit sets and the primary phase. It does not refit the rest.

`tests.canonical.longitudinal_repeated_crossfit.inherit` writes the committed rows of each
unchanged fit set (the five `calibration_*` sets, the three `rate_*` sets, `ipsi_primary`,
`stability_d` and `stability_i`) into the declared run's checkpoints. It refuses a file that the
source manifest does not hash, a missing replicate and a recorded loss. The derived controls
(`shrunken_se_control`) are not inherited. The head derives them from the inherited base rows.
The rows of the two redrawn families are not inherited either, because their cells changed.

| item | value |
| --- | --- |
| commit that fitted the inherited rows | `e1b27e0f572921e7749604db0566d55d8179744d` |
| source artifact commit | `07092dd43980ea626c7fc435bd71e1ff9e8dcbfe` |
| SHA-256 of the source `property-replicates.csv.gz` | `6b7ea59dd3f6579e20fa83160e36e66293ea71c4502fad9b8b2d70774f91b78b` |
| rerun commit, which the rerun's manifest records | `38ad7d052e5a477250bb629d1a7d27bb88a7f90b` |
| rerun artifact commit | `8da46231` |

`inherit.py` prints the source SHA-256 before it writes a checkpoint. The summary, the controls
and the verdicts come from the head's code.

The evidence that the head writes the committed rows is a comparison on one machine. The module
at `6235b741` (before the rerun) and the head each fitted replicates 0 and 1 of `calibration_d`,
`calibration_s`, `calibration_c`, `calibration_m`, `rate_2000` and `rate_8000`, and replicate 0 of
`calibration_i`, `ipsi_primary`, `stability_d` and `stability_i`. Every row outside the two redrawn
families was equal in all columns, bit for bit. The head's rows differ from the committed Windows
rows by at most 7.4e-15 in a numeric column, a machine difference of the kind that the vector-mtp
section above reports. No fit of `rate_32000` ran in the check. Its code path is that of
`rate_8000`. After the run,
`python -m tests.canonical.longitudinal_repeated_crossfit.inherit --check <baseline commit>`
compares the new `property-replicates.csv.gz` outside the two redrawn families with the
baseline commit, bit for bit. It also compares `replicates.csv.gz` at a relative tolerance of
1e-12 and an absolute tolerance of 1e-14. It exits non-zero on a difference.

The tolerance applies to the primary rows only, because the declared run refits the primary
phase. The main merges between `e1b27e0f` and the rerun commit `38ad7d05` changed `src/`. The
rerun on the same Windows machine moved the primary rows by at most 1.8e-15 in a numeric column.
The keys, the discrete columns, the verdicts and the inherited property rows were identical. The
rerun's manifest records `38ad7d05` and hashes the artifacts that the rerun wrote.

| fit set | replicates | source of the rows |
| --- | --- | --- |
| `calibration_d`, `calibration_s`, `calibration_c`, `calibration_m` | 24,000 | committed rows |
| `calibration_i` | 24,000 | committed rows |
| `rate_2000`, `rate_8000`, `rate_32000` | 800 | committed rows |
| `ipsi_primary` | 1,600 | committed rows |
| `stability_d`, `stability_i` | 400 | committed rows |
| `band_d`, `band_i`, `band_s`, `band_c`, `band_m` | 2,400 | the rerun |
| `increment_s` | 2,800 | the rerun |

The table describes the rerun at `38ad7d05`. The X79 rerun below changes which fit sets
`inherit.py` fits and which it inherits.

## Repeat-stability control rows (X79)

Both `repeat_stability` families had a control that was the denominator arm of the positive
comparison. It published the positive row's interval and verdict, so it could not fail unless the
positive failed. X79 renames that arm `one_repeat_control` to `one_repeat` (a positive row that
shares the pair's verdict) and adds the control `second_draw_control`: draw 1 of the three-draw
fit, read as `SD(second_draw_control) / SD(one_repeat)` against a rule of `U >= 1`. Draws 0 and 1
are exchangeable on one fixed sample, so the true ratio is exactly 1. The repeat layer, the
estimators, the samples, the fold seeds, the trial counts and the positive rule are unchanged.

The clause-binding table `tests/canonical/clause-bindings.csv` has no `repeat_stability` row for
either study while the committed rows hold the old cells. After the run, search the two subjects
with `python -m tests.canonical.property_differential --bindings DIR --subjects
repeated-crossfit-tmle longitudinal-repeated-crossfit`. Merge the `found` rows of the two search
files into the table in its sort order. `--write` does not apply here, because it needs a search
file for every subject and rewrites the whole table.

Both declared runs ran at `b545a579` in a cloud container, with every thread variable set to 1. The
artifacts were committed in `f4e259a4` as gzipped CSV. Main then stored every row file as Parquet
(`ac93764f`). The merge converted the four X79 row files with `write_rows`, and
`csv_text(read_rows(file))` equals the committed CSV text byte for byte for each of them. Only the
`sha256` keys of the two manifests changed.

### Point study: `repeated-crossfit-tmle`

The study has no `inherit.py`. The declared run is the whole study, and it replaces the
seed-repair composite manifest with a plain manifest. The drift reading is declared before the
run. Discrete columns and every verdict outside `repeat_stability` must be equal. A float column
outside `repeat_stability` must agree within 1e-9, the `REPLAY_TOLERANCE` of
`tests/studies/evidence/seed_repair.py`, and the run reports the maximum difference. A difference
beyond 1e-9 is a defect suspect. The positive rows (`three_repeats` and `one_repeat`, named
`one_repeat_control` in the baseline) must keep their ratio, interval and verdict within the same
tolerance. `test_targeted_composites_attribute_carried_and_replaced_evidence` must pass on the
plain manifest.

The run read a largest float difference of 3.2e-15 outside `repeat_stability`, on a primary
row 4.9e-15, and 2.2e-16 on a kept stability arm. No verdict changed.

### Longitudinal study: `longitudinal-repeated-crossfit`

`inherit.py` now fits `stability_d` and `stability_i` and inherits every other fit set,
including `band_*` and `increment_s`, which the committed rows of the earlier rerun supply. The
primary phase is refitted. `stability_rows` is the only row builder that changed. It reads draw 1
of each three-draw fit, and the code paths of every inherited fit set (`fit_set_rows`, `draw`,
`sample_seed`, `plan`) are untouched. `inherit.py --check <baseline commit>` compares after the
run. Every property row outside `repeat_stability` must be equal bit for bit. The primary rows,
the kept stability arms (`three_repeats` and `one_repeat`, read as `one_repeat_control` in the
baseline), their summary ratios, intervals and verdicts, and the summary rows outside
`repeat_stability` must agree within a relative tolerance of 1e-12 and an absolute tolerance of
1e-14. Only `second_draw_control` is new and is not compared. No container or R-runner hash is
involved, so the rerun needs no gated revision.

| item | value |
| --- | --- |
| base commit of X79 | `fb4461a8` |
| commit that the base manifest names for the inherited rows | `38ad7d05` |
| SHA-256 of the source `property-replicates.csv.gz` | `ef1c414c099734bebcbe5ff4247c4fcb9fc927f7d1c0769823d7803c1d4809b4` |
| declared run commit, which the rerun's manifest records | `b545a579` |
| rerun artifact commit | `f4e259a4` (gzipped CSV, converted to Parquet in the merge of main) |
| largest primary or kept-arm difference from the baseline | 4.3e-14 on a primary row, 2.8e-16 on a kept stability arm; `inherit.py --check fb4461a8` printed `matches fb4461a8 outside ('repeat_stability',)` |

| fit set | replicates | source of the rows |
| --- | --- | --- |
| `calibration_d`, `calibration_s`, `calibration_c`, `calibration_m` | 24,000 | committed rows |
| `calibration_i` | 24,000 | committed rows |
| `rate_2000`, `rate_8000`, `rate_32000` | 800 | committed rows |
| `ipsi_primary` | 1,600 | committed rows |
| `band_d`, `band_i`, `band_s`, `band_c`, `band_m` | 2,400 | committed rows |
| `increment_s` | 2,800 | committed rows |
| `stability_d`, `stability_i` | 400 | the rerun |

## Runners that a pending study names

The study `longitudinal-repeated-sdr` declares a pending lmtp comparator. Its `Reference` names
`longitudinal_sdr_runner.R`, `lmtp_sdr_adapter.R` and the `lmtp_crossfit` Dockerfile, because the
`Reference` type requires a runner path and plan X32b section K12 reuses the adapter and the
Dockerfile unchanged. An edit to that runner for `longitudinal-sdr` is result-neutral for the
pending study until PR C replaces it with the per-horizon runner. The pending study runs no
reference process, so the recorded hash describes no committed result.

The runner also sources `study_harness.R`. The pending manifest now lists that file among its
declared sources, with the hash of its bytes at the run commit `77a31636`. The file has not changed
since `182b6438`, which precedes the run. No reference ran, so the added entry changes no result.

The three long-horizon studies (`long-horizon-ltmle`, `long-horizon-categorical-ltmle` and
`long-horizon-sdr`) declare pending comparators that X59 runs reference-only. X59 replaced each
declared stub `run_study.R` with its K-node runner, and pointed the two `lmtp` studies at the
`lmtp_9996b04` image context. The new runners source `ltmle_horizon_adapter.R` (S1) and the
`lmtp` adapters and learners of S2 and S3, so the three pending manifests now list those files
among their declared sources, each with the hash of its bytes at the X59 commit. No reference
process ran for the committed rows, so the declared digests describe no committed result, and
the subject rows, the property files and every recorded artifact hash are unchanged. The
reference-only run writes the manifest's reference provenance from the bytes it runs.

The first X59 review changed the declared sources again. The runners read their read-chunk size
from the driver and time each replicate's fit. The adapters check the Q bound on followers only
and record a failed check as the replicate's failure. The policy screen reads a support built
from the draws, and the learner counts its followers and can log them for G0. The `lmtp_9996b04`
image is now built `FROM` the shipped `lmtp_crossfit` image, whose Dockerfile the two `lmtp`
studies now declare. Each commit that changed a declared source refreshed the declaration digests
with `python -m tests.canonical.x59_smoke declared-sources`. No reference process has run, so the
refreshed digests describe no committed result.

The smoke of queue row 50 found that the two-node ratio screen's Pearson correlation misreads the
heavy-tailed five-node products, so `lmtp_9996b04_crossfit_adapter.R` now screens them by rank
correlation (`check_horizon_density_ratios`). The commit refreshed the declaration digests of
`long-horizon-categorical-ltmle` and `long-horizon-sdr` the same way. No reference process has run.

The next smoke round showed that the rank screen failed too, at 0.0090: lmtp's own main-effects
GLM estimate of the ratios cannot represent a dynamic plan's ratio past the first node, so no
correlation with it can screen a correct input. The screen now holds every node's supplied
ratio to its exact mean of one over the units still on the path (`horizon_ratio_moments`), and
the policy adapter applies the same check. The declaration digests were refreshed again, and no
reference process has run.

The smoke's memory readings showed a worker costing up to 4.7 GB, most of it its copy of the
parent's read and the garbage of earlier plans. The adapters now collect garbage after each
plan's fit and fit a one-scenario replicate without a split copy (`long_horizon_lmtp_adapter.R`
and the S1 `run_study.R`), and the chunk comments of both horizon adapters name the driver's new
rule. A collection draws no random number and moves no fitted value, so the edit is
result-neutral. The declaration digests were refreshed again, and no reference process has run.

The repaired smoke stopped at the calibration of `categorical_k5_static`: lmtp 9996b04's node-K
fluctuation diverges at R's default `glm` start under large cumulative ratios. Six descriptive
plans of `long-horizon-categorical-ltmle` are now unpaired (`UNPAIRED_PLANS`, with the scan
behind it under `tests/canonical/lmtp_9996b04/`). `lmtp_9996b04_crossfit_adapter.R` now wraps
lmtp's `fluc` with an observe-only guard that records a replicate as failed when its epsilon is
non-finite or above 1e3, and returns lmtp's own fit otherwise. A fit that passes the guard is
unchanged, so the edit moves no paired value. The declaration digests were refreshed again, and
no reference process has run.

The declaration commit fixes the comparator runs before any of them starts. Every paired
scenario of S1, S2 and S3 pairs its first 100 replicates, the section 6 rule's output on the
attempt-5 smoke's timings and memory plans at contention 1.3 (tier 2 and tier 4 at 100, 14.8
of 21 wall hours). Those inputs, their digests and the rule's output are committed under
`tests/canonical/x59_sizing`, and `tests/unit/test_x59_parity.py` recomputes the counts from
them. Every paired S3 cell is promoted to G1 (plan rev 2.1) on the smoke's agreement of at
most 1.44e-15. The S3 tiers stay as measured: on the promoted tiers the rule would give tier 2
at 50, and `sizing.json` records that output beside the applied one. The S1 and
`long-horizon-ltmle-parity` G-P and G-C tolerances are declared at the 1e-6 floor. The driver
gained the 24-hour cap (`--reference-deadline`), which pairs the prefix each scenario's
committed timing predicts will finish and grades no exact cell under 50 paired replicates.
No R file or Dockerfile moved, so no declaration digest changed, and no reference process has
run.

`ltmle_horizon_adapter.R` now raises `study_fatal_error` for an unexpected `ltmle` warning,
the way `ltmle_regimen_adapter.R` already did, instead of a plain `stop` that `study_stage`
would have recorded as that replicate's failure. Only the failure path changed: a fit that
raises no such warning writes the same row, and the muffled censoring notice is unchanged.
Before, an unexpected warning would have cost one replicate. Now it stops the run. The
attempt-5 smoke logs contain no such warning, so the smoke's identity and run results at
11967f8f stand. The declaration digest of `long-horizon-ltmle` was refreshed with
`python -m tests.canonical.x59_smoke declared-sources`. `long-horizon-ltmle-parity` has no
manifest yet and declares its sources at its run. No reference process has run.

The X59 reference-only runs are committed (`9de2da30`), and the registration commit flips the
five records from pending to compared. The runs' manifests recorded the comparator's
environment and input-module digests but no package pins, because the study modules declared no
`REFERENCE_METADATA` while the comparator was pending. The registration adds that constant
(`tests/studies/long_horizon_reference.py`, `LTMLE_METADATA` and `LMTP_METADATA`) and writes the
same keys into each manifest's `generated_with.reference` block. The values are the ones the
recorded build contexts install: `tests/canonical/ltmle/Dockerfile` downloads `ltmle` 1.3-0 and
checks its tarball digest, and `tests/canonical/lmtp_9996b04/Dockerfile` downloads `lmtp` at
commit `9996b04dcbb3ae0b1ef8862097c36d95e9f2fcf9`, checks its tarball digest and asserts
`packageVersion("lmtp") == "1.5.5"`. Both Dockerfiles' recorded `reference_sha256` entries match
the working tree, so the added keys restate what those hashed bytes pinned and change no row.
The other registration edits to the five study modules (the record's `reference`,
`reference_scenarios`, `reference_replicates` and `paired_role`, their docstrings and comments)
change what the fast tier checks, not what a fit computes: no seed, draw, learner or plan moved,
and the reference-only runs already read the same scenarios and prefixes from
`REFERENCE_SCENARIOS` and the declared sizes.

The registration also declares `accepted_reference_failure` on the three registered records
(`PREFIX_REFERENCE_FAILURE` in `tests/studies/long_horizon_reference.py`) and writes the same
string into each manifest's `configuration` block, where a regeneration would record it. Every
reference truth row is read on the 100-replicate prefix, so none can pass a bias margin sized
for 3,000, 2,000 or 1,200 replicates (0 of 23, 38 and 72 rows pass). The records publish under
the `reporting` policy, so the run published these rows either way. The declaration moves no
row and no verdict: it keeps the reference's own truth rows out of the red-cell ledger, as it
does for every study that carries one, and the exact parity gates stay the comparator's claim.

## Registration edits after the `mtp-pricing-censored` run (X77)

The declared run of `mtp-pricing-censored` ran at `f860021c`. Its Python modules then took
result-neutral edits: the record's `name` became "censored continuous-treatment modified policies"
and its `anchor` followed, the module docstrings gained the cell-to-claim reading, the descriptions
and clause bindings were added, and the interval audit screens the study. The manifest keeps the
name the run recorded, "censored boundary-binding price plans". No seed, size, learner, margin, law
or verdict input moved, so a regeneration would write the same rows.

## Zero-spread resamples in `boundary-node-ltmle`'s firing SE ratio

After its declared run at `8169c609`, `firing_se_ratio` in `tests/studies/boundary_node_properties.py`
took a result-neutral edit. A bootstrap resample whose errors all share one value has zero spread,
and its ratio of mean reported SE to that spread divided by zero. The ratio is now `+inf` there,
and a quantile between two infinite resamples reads `+inf`; a finite resample computes the same
value as before. No draw of the committed run reaches the branch: its firing groups hold hundreds of
distinct errors. Only a perturbed law of the property differential, such as `two_point`, does. No
seed, size, margin or verdict input moved, so a regeneration would write the same rows.

## The primary failure bound of `boundary-node-ltmle`

The declared run at `8169c609` used a primary `failure_bound` of 0.05, against the 0.01 per side
that every registered study declares (RM39b2, `tests/unit/test_failure_accounting.py`). The record
and the manifest's `configuration.failure_bound` now state 0.01. The run lost no primary
replicate: `replicates.parquet` holds all 3,000 rows (1,000 replicates of three estimands) with no
missing estimate or standard error, and the study commits no primary `failures.csv`. So no bound
decided any primary verdict, and a run at 0.01 would write the same rows. The property phase's
own bound, `property_failure_bound` 0.05, is a separate key and is unchanged.

## The primary failure bound of `few-cluster-fold-variance`

The declared run at `76d8b965` (artifacts `de658a44`) used a primary `failure_bound` of 0.05,
against the 0.01 per side that every registered study declares (RM39b2,
`tests/unit/test_failure_accounting.py`). The record and the manifest's
`configuration.failure_bound` now state 0.01. The run lost no primary replicate:
`replicates.parquet` holds all 3,000 rows (1,000 replicates of three estimands) with no missing
estimate or standard error, the run log records no failed replicate, and the study commits no
primary `failures.csv`. So no bound decided any primary verdict, and a run at 0.01 would write the
same rows. The property phase's own bound, `property_failure_bound` 0.05, is a separate key and is
unchanged.

## The pending comparator's failure bound of `two-phase-tmle`

The declared run at `40dab1b5` stated a primary `failure_bound` for `cleverly-two-phase-tmle`
alone. RM39b2 (`tests/unit/test_failure_accounting.py`) has every registered study declare 0.01
for each side, its pending comparator included, before that side's first run. The record and the
manifest's `configuration.failure_bound` now also state 0.01 for `txshift`. The `txshift` side has
not run, so the bound decides no committed verdict, and the run lost no primary replicate: the
study commits no primary `failures.csv`. A run at the new configuration would write the same rows.

## The compact encoding of `few-cluster-floor-tmle`'s property rows

The declared run at `a28732b7` wrote `property-replicates.parquet` as 105.4 MB (sha256
`317f4d4a…7e5a1`, recorded in `run.log`), over GitHub's 100 MB file limit. `write_rows` in
`tests/studies/evidence/manifest.py` now rewrites a row file above `COMPACT_BYTES` (90 MB) with
the float columns byte-stream split, one row group and zstd level 19. The committed file is that
encoding of the run's own file: 93.4 MB, sha256 `01c78004…71b49ed0`, which is what the manifest
now records. The decoded table equals the run's table (`pyarrow.Table.equals` with metadata),
and the CSV text of the rows has the same digest before and after (`cedd3489…01800560`). No row,
verdict or seed changed; only the bytes of the encoding did.

## Unit weights dropped from the EP final learner

`final_stage` in `src/cleverly/estimators/ep.py` now passes no `sample_weight` to a declared
final learner when every observation weight is 1. With a weight vector, scikit-learn's
histogram gradient booster bins through its weighted percentile; without one, it bins through
`np.percentile` with the `averaged_inverted_cdf` method, which gives the same bin edges at unit
weights, and its gradients and hessians are the same sums of ones. The edit therefore changes
no fit of `ep-cate`'s greedy learner or of `learned-rule-ep`, whose manifests record `ep.py`.
The evidence: `tests/unit/test_learned_rule_ep_declared_design.py` checks equal predictions
of the declared booster with unit weights and with none, and a probe of the declared `L`
curve at n = 4,000 and n = 16,000 found the estimate, the standard error, every fold rule and
every fold value equal under both, while the fit took 14 s against 32 s and 32 s against
52 s. Weighted fits pass their weights as before.

## Main merged into `projection-compositions` after its run

The declared run of `projection-compositions` ran at `07943c57`. Merging main afterwards changed
seven modules its manifest records: `src/cleverly/effect_curves.py`,
`src/cleverly/estimators/tmle.py`, `src/cleverly/estimators/_strata.py`,
`src/cleverly/estimators/base.py`, `src/cleverly/inference/influence.py`,
`src/cleverly/inference/results.py` and `src/cleverly/inference/multiplier.py`. Main's edits add
the known-mechanism declaration check, the constant-outcome and few-cluster paths, the external
known score, the boundary-node bootstrap and multiplier refusals, the conditional forms and the
range interval; each defaults off or is unreachable from a projection fit. The evidence: at
seed 0 every one of the study's 13 groups, fitted through `fit_group` at `07943c57` and at the
merge, gives the same point, standard error, bootstrap interval, control value and heterogeneity
statistic to 12 significant digits.

Two later edits touched recorded modules, and main was merged again before the pull request
merged. In `tmle.py` the stratified pass renames only the stratified log-ratio group, so the
natural-course group keeps its own name; no projection fit has a natural-course group. In
`results.py` the bootstrap of an estimate that is itself experimental keeps its own reason before
the cross-fitted one, which changes support text only. The second merge of main changed no other
recorded module. The same seed-0 fits of all 13 groups after both edits and the second merge match
the first merge's output line for line.

## Registration edits after the `projection-compositions` run (P1)

Registration added `SHRUNKEN_SE_FACTOR` to `tests/studies/projection_compositions_properties.py`,
a constant equal to the study's `SHRUNKEN_FACTOR` that `claims.thresholds` reads for the measured-values
table. It is read by no verdict, seed or fit, so a regeneration would write the same rows.

## Registration edit after the `mtp-density-tails` run (Fix-9)

Registration set `calibration_efficiency_ratio=False` on the `StudyRecord` in
`tests/studies/canonical_mtp_density_tails.py`. The study uses its efficiency bound only to scale
the noise controls and the influence-curve gap, and no calibration cell publishes an efficiency
ratio. The field is read by the documentation gate and the measured-values table, and by no
verdict, seed or fit, so a regeneration would write the same rows.

## Registration edits after the `projection-evidence` and `score-assessment-compositions` runs (P1)

The declared runs ran at `f60abdf7` (`projection-evidence`, recorded at `0635530b`) and at
`0635530b` (`score-assessment-compositions`, recorded at `30a15543`). Registration then edited
modules their manifests record, and none of the edits reaches a seed, a fit or a verdict:

- `tests/studies/projection_evidence_properties.py` and
  `tests/studies/score_assessment_compositions_properties.py` gain `SHRUNKEN_SE_FACTOR`, a
  constant equal to the study's `SHRUNKEN_FACTOR` that `claims.thresholds` reads for the
  measured-values table.
- `tests/studies/projection_evidence.py` renames the study record's `name` from "Projection
  evidence" to "Projection evidence (CDE, pooled regression, band)", which the validation grid
  needs at 20 characters or more; the manifest's `study` field keeps the name the run wrote.
  Both study modules' docstrings now name their declared runs.
- `src/cleverly/_support_rows.py` adds the `T49.intermediate`, `T50.intermediate`, `T49.pooled`
  and `T50.pooled` rows and the band table `PROJECTION_BAND_CELLS`, and
  `src/cleverly/effect_curves.py` fills `SCORE_COMPOSITIONS_MEASURED`, keeps two measured
  compositions together experimental, and extends `SCORE_LIMITS`. These set support labels,
  which neither study's rows record.

The seed-0 witness of the next section covers these edits too.

## Main merged into `projection-evidence` and `score-assessment-compositions` after their runs

Merging main at `7b4d0f08` after the runs changed one module both manifests record,
`src/cleverly/effect_curves.py`: main adds the curve's sensitivity facade, `replayability`,
`validate()` and `assess()`, and rewords the diagnostics docstring. None of it is called by a
fit. The evidence: at seed 0 every one of the 15 groups of the two studies (10 and 5), fitted
through `fit_group` at `30a15543` and again at the merge with the registration edits of the
previous section, gives the same point, standard error and band or control values, 375 numbers
equal bit for bit. Only the five score groups' support labels moved, from experimental to
supported, which is the registration and enters no recorded row.

## Main merged into `projection-evidence` and `score-assessment-compositions` with X54 part (d)

Merging main at `d5d0d80c` (X54 part (d), the per-estimand few-cluster floors) changed modules
both manifests record: `src/cleverly/_inference_status.py`, `src/cleverly/_support_rows.py`,
`src/cleverly/estimators/base.py`, `src/cleverly/estimators/tmle.py`,
`src/cleverly/inference/influence.py`, `src/cleverly/inference/multiplier.py`,
`src/cleverly/inference/results.py`, `tests/studies/evidence/properties.py` and
`tests/studies/evidence/property_verdicts.py`. The floors act on fits with few clusters, and the
two studies' clustered groups (`band_clustered_4k`, `assess_clustered_4k`) have 800 clusters of
5 rows. The evidence: at seed 0 every one of the 15 groups, fitted through `fit_group` at
`9956b496` and at the merge `55573892`, gives the same 375 points, standard errors, band values
(critical value, limits) and control values, bit for bit, with the same support labels. The
same 375 numbers equal those of `30a15543`, the commit before registration, so the earlier
merge at `9956b496`, which changed no recorded module, moved nothing either.

## Main merged into `projection-evidence` and `score-assessment-compositions` with X106 G1 and G2

Merging main at `c5ed4083` (X106 parts G1 and G2: one placebo draw at a time in `refute()`, and
`planned_refits()`) changed one module both manifests record, `src/cleverly/estimators/tmle.py`.
Its edits are to the planned-fit counts (a `nominal` flag and the counted label), which no fit
reads. The evidence: at seed 0 every one of the 15 groups, fitted through `fit_group` at
`85ac45e0` and at the merge `4e73ebf5`, gives the same 375 points, standard errors, band values and
control values, bit for bit.

## Main merged into `hazard-mtp` after its gated run (Fix-9)

The declared run ran at `336bac14`. Landing it merges main through `cb17f08f`, which changes four
modules the manifest records: `src/cleverly/longitudinal/hazard.py`,
`tests/studies/evidence/properties.py`, `tests/studies/evidence/property_verdicts.py` and
`tests/studies/fractional_glm.py`. Each is identical at `1231ef9c`, `58538bfa` and `336bac14`, so
main's edits since `1231ef9c` are the whole difference. The hazard edits (X106 J2c, J2e, J2g)
free each horizon's state, share one read-only clever weight per regimen and count held cells
by key, and the counts are the same cells. The evidence modules gather bootstrap indices from the
same stream and add the `shown_only` few-cluster readings, which this study does not declare.
`fractional_glm.py` changes only its docstring. The evidence: two primary replicates of each
scenario and one replicate of every property fit set (96 primary and 57 property rows, the
untruncated density fit included), refit at `58538bfa` and at the merged tree, are bitwise
equal in every column. `tests/unit/test_method_evidence.py` re-summarizes the committed
`property-replicates.parquet` with the merged modules and reads the committed `passed` and
`property_passed` on every row of `properties.csv`.

## Main merged into `vector-mtp` after its Fix-9 run

The run ran at `58538bfa`. Landing it on a branch that merged main through `cb17f08f` changes
three modules the manifest records: `tests/studies/evidence/properties.py`,
`tests/studies/evidence/property_verdicts.py` and `tests/studies/fractional_glm.py`. Each is
identical at `1231ef9c` and `58538bfa`, so main's edits since `1231ef9c` are the whole difference,
the same edits the `hazard-mtp` section above describes: bootstrap indices gathered from the same
stream, the `shown_only` few-cluster readings this study does not declare, and a docstring. The
evidence: two primary samples of each scenario and one replicate of every property fit set (40
primary and 36 property rows), refit at `58538bfa` and at the merged tree, are bitwise equal in
every column. `tests/unit/test_method_evidence.py` re-summarizes the committed rows with the
merged modules and reads the committed verdicts.

## Main merged into the last six Fix-9 regenerations

`mtp-boundaries`, `longitudinal-sdr`, `longitudinal-mtp`, `policy-point-mtp` and
`dose-response-npcausal` ran at `58538bfa`, and `canonical-stratified-incremental-msm` at
`9bb2e749`. Landing them on a branch that merged main through `cb17f08f` changes recorded
modules of five of them: `tests/studies/evidence/properties.py` and
`tests/studies/evidence/property_verdicts.py` for all five, and `tests/studies/fractional_glm.py`
for all but `canonical-stratified-incremental-msm`, which does not record it.
`dose-response-npcausal` records none of the three. Each module is identical at `1231ef9c`,
`58538bfa` and `9bb2e749`, so main's edits since `1231ef9c` are the whole difference, the edits the
`hazard-mtp` and `vector-mtp` sections above describe: `ratio_draws` gathers the bootstrap indices
from the same stream column by column, `property_verdicts` adds the `shown_only` few-cluster
readings and reads an empty property table from the declaration, and `fractional_glm.py` changes
only its docstring. None of the six studies declares a few-cluster family, and no fit calls these
functions: they summarize committed replicate rows. The evidence:
`tests/unit/test_method_evidence.py`, run with `-k` on each slug, re-summarizes the committed
replicate rows with the merged modules and reads the committed `passed` and `property_passed` on
every row; the same edits refit bitwise equal for `hazard-mtp` and `vector-mtp`. The
`longitudinal-sdr` and `longitudinal-mtp` manifests also record
`tests/studies/evidence/simultaneous.py`, whose Fix-9 edit the constant-arm section above covers.
Merging main again at `a5d13ce6` (#743 to #747: sampled refutation, the 0.2.8 release and the
band-less bootstrap replicate of the continuous-time TMLE) changes no module that any Fix-9
study's manifest records, and neither does merging main at `d30703e6` (#750, the
`learned-rule-ep-declared` registration). Merging main at `f14f1a02` (#749 and #751) adds one
class attribute, `cleverly_learner_family = "parametric"`, to `KnownLongitudinalMechanism` in
`tests/studies/canonical_ltmle.py` and to `QuasiBinomialGLM` in `tests/studies/fractional_glm.py`.
Only `cleverly._support.learner_family` reads it, to set support labels and keys, and no Fix-9
study row records one, so no seed, fit or verdict moves.

## The `CONFIGURATION` publish step of `learned-rule-ep-declared`

The declared run of `learned-rule-ep-declared` ran at `9bd7aa90` on a clean tree, fitted every
primary and property replication, and stopped in `write_manifest` because
`tests/studies/learned_rule_ep_declared.py` defined no `CONFIGURATION`. The publish step was
finished by a wrapper kept with the plans (`rows/P1/ep-declared-publish/publish.py` in the
plans repository), which set `CONFIGURATION` on the imported module in memory, from the
dictionary in `configuration.py` beside it, and then ran the declared entry point
`tests.canonical.learned_rule_ep_declared.regenerate` unchanged. HEAD stayed `9bd7aa90` and the
tree stayed clean, so the resume key was the run's own, and the log records
`resumed from ... reused the Python phase`. No replication was refitted. The wrapper rewrites
`sys.argv` before it runs the module, so `run.log` records the entry point's command line with
the wrapper's arguments. `CONFIGURATION` is descriptive text that no seed, fit or verdict reads.
Registration commits that dictionary verbatim to the study module, and
`tests/unit/test_learned_rule_ep_declared_design.py` checks it against the manifest's
`configuration`. The module's recorded hash is the hash of the file without it.

## Registration edits after the `learned-rule-ep-declared` run (P1)

The declared run ran at `9bd7aa90` (artifacts `6ee7121f`). Registration then edited modules its
manifest records, and none of the edits reaches a seed, a fit or a verdict:

- `tests/studies/learned_rule_ep_declared.py` gains `CONFIGURATION` (previous section), and its
  docstring now names the declared `R` and the registered run.
- `tests/studies/learned_rule_ep_declared_properties.py` gains `SHRUNKEN_SE_FACTOR`, equal to the
  study's own factor, which `claims.thresholds` reads for the measured-values table.
- `src/cleverly/interventions/learned.py` narrows `ep_rule_condition` to the optimal value with a
  declared final learner, and `src/cleverly/estimators/tmle.py` rewords the comment at its call.
  The condition sets a support label, which no recorded row holds.

The seed-0 witness of the next section, rerun on the tree with these edits, gives the same
numbers bit for bit.

## Main merged into `learned-rule-ep-declared` after its run

Merging main at `05487679` after the run changed six modules the manifest records:
`src/cleverly/effect_modification.py`, `src/cleverly/estimators/ep.py`,
`src/cleverly/estimators/tmle.py`, `src/cleverly/inference/influence.py`,
`tests/studies/evidence/properties.py` and `tests/studies/evidence/property_verdicts.py`. Main
adds the projection of a controlled direct effect and the declared log-ratio final learner of the
EP curve (P1 PR 2), the per-estimand few-cluster floors (X54 part (d)), the planned-fit counts
(X106 G2), the continuous-time survival switched standard error and the published verdict
families (X6 part (a)). None of these is reachable from a cross-fitted difference-scale EP rule
fit on unclustered rows. The evidence: at seed 0 (sample and fold seed 0, the verified harness
path) one replication of every cell, the four primaries and the six calibration cells at
n = 4,000, the shrunken-SE control and the fold-locality control at n = 2,000, fitted through the
study's own `primary_rows` and property `_replicate` at `537d9c53`, again at the merge and
again with the registration edits, gives the same 12 rows: 176 numbers (estimates, standard errors, truths, oracle SEs, regrets and
the paired limit fits) equal bit for bit. The committed verdicts recomputed under main's
`property_verdicts.py` are unchanged, which `tests/unit/test_method_evidence.py` checks.

## Registration edits after the `projection-methods` run (P1)

The second declared run ran at `d2e5a0e5` and was recorded at `32ac8489`. Registration then
edited two modules its manifest records, and neither edit reaches a seed, a fit or a verdict:

- `tests/studies/projection_methods.py`: the docstring now names the declared run and the
  registration.
- `src/cleverly/_support_rows.py` adds the `T49.drtmle.known`, `T49.drtmle` and `T49.ctmle_oat`
  rows. They set support labels, which the study's rows do not record.

The seed-0 witness of the next section covers these edits too.

## Main merged into `projection-methods` after its run

Merging main at `95b494c8` after the run changed three modules the manifest records:
`src/cleverly/_inference_status.py` and `src/cleverly/_support_rows.py` gain the measured
cluster counts of `few-cluster-adaptive-learners` and its support rows, and
`src/cleverly/estimators/tmle.py` rewords the comment at the EP rule condition. These set notes
and support labels; no fit reads them. The evidence: at seed 0 (sample seed 0,
`random_state=0`, n = 2,000) every one of the seven groups, fitted through `fit_group` at
`32ac8489` and again at the merge `d1fa0fac` with the registration edits of the previous section,
gives the same 39 numbers bit for bit: 14 points, 14 plug-in standard errors, the two Wald
standard errors of `dr_known_4k`, three control values and six readings. The other 12 standard
errors are withheld on both trees. Only the support labels moved, from experimental to the
`T49.drtmle.known`, `T49.drtmle` and `T49.ctmle_oat` rows, which is the registration and enters
no recorded row.

## Title, anchor and docstring edits of X117

X117 retitled 47 study pages to their record names and edited the 48 Python modules below, which
study manifests record in `study_module_sha256`, after those studies ran. Each edit is
result-neutral, and no recorded hash is rewritten. `tests/studies/evidence/manifest.py` writes the
record's `name` to the manifest as `study` and never writes `anchor`. `comparator_findings` reads
neither, and no draw, fit, seed, cell or verdict reads either one, a docstring, or a deleted
function that nothing calls, so a regeneration would write the same rows. Four rows of "Study
module edits after a run" whose `current` hash is one of these modules now carry its post-edit
hash, and "Descriptive manifest text" records the renamed `drtmle-foldwise-n1500` record. Remove a
module's row when every study that records it is regenerated. No test parses this table.

| module | edit |
| --- | --- |
| `tests/studies/band_t_reference.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/band_t_reference_held_out.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_adaptive_iptw.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_composite_drtmle.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_ctmle_oat_per_arm_parametric.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_ctmle_oat_per_arm_parametric_crossfit.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_ctmle_oat_per_arm_parametric_extensions.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_ctmle_oat_per_arm_strata_missing.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_deterministic_regimes.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_drtmle.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_hazard_msm.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_hazard_mtp.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_hazard_time_varying.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_hazard_time_varying_multinode.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_incremental_interventions.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_learned_weighted_tmle.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_longitudinal_incremental.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_longitudinal_sdr.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_ltmle.py` | deletes `untargeted` and `untargeted_estimands`, which nothing calls (their docstring cited a test module that does not exist), and the `regimen_initials` docstring states the contrast-name rule in place of naming the deleted function |
| `tests/studies/canonical_mar_tmle.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_mtp_boundaries.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_mtp_density_tails.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_mtp_policy_variance.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_mtp_pricing.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_mtp_tuning.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_multi_arm_drtmle.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_multi_arm_tmle.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_point_msm.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_point_survival_curve.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_point_survival_curve_crossfit.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_point_survival_hazard.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_point_survival_policies.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_policy_point_mtp.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_shift_policies.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_stochastic_categorical_ltmle.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_stochastic_regimes.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_stratified_drtmle.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_stratified_incremental_msm.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_stratified_msm_identity.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_stratified_tmle.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_survival_node_bounds.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_tmle.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/canonical_weighted_tmle.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/default_bands.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/drtmle_foldwise_n1500.py` | the record's `name` drops the internal label "RM18" and reads "DR-TMLE fold-wise default on the binary complete-data law at 1,500 observations"; `anchor` follows the retitled page heading |
| `tests/studies/projection_evidence.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/projection_methods.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |
| `tests/studies/targeting_curves.py` | the record's `anchor` follows the page heading, retitled to the record's `name` |

## The recounted hook accounting of `continuous-time-longitudinal`

The declared run at `9a45ef35` wrote `failure-accounting.csv` with sha256 `236b3864…5dc7f1`
(recorded in `run.log`). Its two hook rows, the calibration rule and the shrunk-SE control,
counted the one lost fit (`cont_cf` replicate 936) once per estimand of that scenario, 18 times.
`account_failures` in `tests/studies/continuous_time_longitudinal.py` now counts lost fits, and
the committed file is the accounting recomputed from the committed rows and `failures.csv` by
`failures.hook_accounting`: sha256 `cecc96fe…edaf21`, which the manifest now records. Each of
the two rows reads one failing fit in place of 18 and stays red ("worst case fails"); every
other row is unchanged. No fit was rerun, and no replicate, verdict or seed changed.

## The recounted hook accounting of `continuous-survival-bootstrap`

The declared run at `f43bf6af` wrote `failure-accounting.csv` with sha256 `d4a785b1…e8e3995d9`
(recorded in `run.log`). Its last row, a hook row with the reason "failures not accountable",
read the two lost fits (replicates 27 and 2,894, each a bootstrap withheld by the failure rule)
against no audit. The module had lost `account_failures` with its calibration gate before the
run (#744), and `failures.hook_accounting` reads a module with extra artifacts and no
`account_failures` as not accountable. None of the record's four extra tables carries a verdict, so
`account_failures` in `tests/studies/continuous_survival_bootstrap.py` now returns no audit, as the
cross-fitted record's does, and a lost fit counts against the failure bound only. The committed
file is the accounting recomputed by `failures.hook_accounting` from the committed `failures.csv`
and extra artifacts: the hook row is gone, sha256 `45b6c03b…7d043dde2`, which the manifest now
records. Every other row is byte for byte the run's. No fit was rerun, and no replicate, verdict
or seed changed.

The module edit is recorded in "Study module edits after a run".

## Main merged into `continuous-survival-bootstrap` after its run

The declared run of `continuous-survival-bootstrap` ran at `f43bf6af`. Main was merged into its
registration branch afterwards (`0b8a6d05`), and among other changes it edited the continuous-time
engine (`src/cleverly/survival/`), which the manifest does not record. The edits add the
continuous-time longitudinal TMLE beside the engine and leave the point-treatment fit's path in
place. The evidence: replicates 0 and 27 of `b1_in_sample`, refitted on Linux through the study's
own draw, engine and `registered.fit_with` at `f43bf6af` and at the merge, give identical bootstrap
draws (one SHA-256 over every refit's estimates), identical refit failure records, and
bit-identical published rows. Replicate 0's rows also equal the committed Windows rows to within
3e-16. Replicate 27 withholds its bootstrap at both commits, with the same 9 failed refits of 500.

## Main merged into `continuous-survival-bootstrap-cross-fitted` after its run

The declared run of `continuous-survival-bootstrap-cross-fitted` ran at `9a480a64`. Its
registration branch is main at `1dce53c1`, which among other changes edited the continuous-time
engine (`src/cleverly/survival/`, including X129's learner-family reading) and
`src/cleverly/inference/sparse.py`, which the manifest does not record. The evidence: replicates 0
and 171 of `b2_cross_fitted`, refitted on Linux through the study's own `_draw` and `_replicate`
at `9a480a64` and at `1dce53c1`, give bit-identical published rows (every estimate, standard
error, percentile, BCa and Wald limit, coverage flag and targeting reading; only the recorded
seconds differ). Replicate 0's rows also equal the committed Windows rows to within 2e-16.
Replicate 171 withholds its bootstrap at both commits, with the same 6 failed refits of 500 as
the committed `failures.csv`.

## Shared seed roots recorded in study docstrings

`tests/unit/test_study_seed_roots.py` lists every seed root that two studies, pilots or helpers
hold. Three study modules that manifests record in `study_module_sha256` claimed a root no other
study used, and the claim was false, so their comments now name the other holder. Each edit
changes a docstring or a comment only. No seed, draw, fit, cell or verdict reads either one, so a
regeneration would write the same rows. The `ovb-limit-coverage` row of "Study module edits after
a run" now carries the post-edit hash of its module.

| source | edit |
| --- | --- |
| `tests/studies/small_sample_wald.py` | the "Seeds" paragraph says `SEED` is also `drtmle-foldwise-n1500`'s seed, and that this study re-seeds at its next run |
| `tests/studies/drtmle_foldwise_n1500.py` | the comment on `SEED` says the root was fresh when declared, and that `small-sample-wald` declared it later the same day |
| `tests/studies/ovb_limit_coverage.py` | the comment on `SEED` says `marginal-bound-limit-coverage` holds the same seed, and that this study re-seeds at its next run |

## Registration edits of `option-ratio-trim-hazard` (X80)

The X80 registration edited three Python modules that the study's manifest records in
`study_module_sha256`, or that its pilot ran, after the declared run. Each edit is
result-neutral, and no recorded hash is rewritten. The run read each share cell's truth from its
own setting, so the committed truths are the law's; only the declared-truth map of the property
module keyed the 0.95 and 0.99 shares by one name. No artifact holds an estimand name, and no
draw, fit, seed, cell or verdict reads a docstring.

| source | edit |
| --- | --- |
| `tests/studies/option_ratio_trim_hazard_properties.py` | `share_name` carries the trim quantile, so the declared truths of the 0.95 and 0.99 share cells no longer overwrite one another |
| `tests/studies/canonical_option_ratio_trim_hazard.py` | the module docstring says the study is registered |
| `tests/studies/option_ratio_trim_hazard_pilot.py` | the module docstring says the pilot ran |

## Registration edits of `replicate-weight-tmle` (X2 S1)

The X2 S1 registration edited one Python module that the study's manifest records in
`study_module_sha256`, after the declared run. The edit is result-neutral, and no recorded hash
is rewritten. The run computed every verdict from the committed replicate rows against
`study.TRUTHS`, and no draw, fit, seed, cell or verdict reads the declared cell's law object.

| source | edit |
| --- | --- |
| `tests/studies/replicate_weight_tmle_properties.py` | `declared_cells` passes `dgp=CellLaw(cell.name)`, whose `truth()` returns `study.TRUTHS`, in place of `dgp=None`, so the shared truth and law-reuse checks can read each cell's truth |

## The K-node port of `learned-regimen-ltmle`'s study code (X11 (b2)(1))

X11 (b2)(1) generalised the learned regimen's Q-learning to K nodes, and two Python modules that
`learned-regimen-ltmle`'s manifest records in `study_module_sha256` changed with it. Each edit is
result-neutral, and no recorded hash is rewritten. The `fold_locality` control keeps the same
rules: `_learn_in_fold` returns the same assignments and blips at two nodes, array for array
(`tests/unit/test_longitudinal_learned_regimen_k.py`, W-K2), and the control never read the
second-node blips it used to store.

| source | edit |
| --- | --- |
| `tests/studies/_learned_regimen_law.py` | `_validation_fold_rules` builds `LearnedRules(branch_blips=())` in place of the removed `second_node_blips` field |
| `tests/studies/learned_regimen_ltmle.py` | the `SUPPORT_ROWS` comment says more than two nodes is keyed apart under `learned-regimen-ltmle-three-node`, not refused |

## The classifier route's dose candidates and `mtp-density-tails` (Fix-18)

Fix-18 gives the package default `SuperLearner` on the classifier ratio route two dose
second-order candidates and a unit-grouped lasso. That move applies only to an ensemble whose
`library` is `None`. `mtp-density-tails` ran its classifier cells on that default, so the study
now names the library it ran with explicitly. The edit is result-neutral: on one frame, the
classifier ratio, a point `TMLE` fit and a longitudinal `LTMLE` fit at this change equal those at
`main` before it, digit for digit. No recorded hash is rewritten.

| source | edit |
| --- | --- |
| `tests/studies/mtp_density_tails_fits.py` | `default_stack` names `default_library("classification", random_state=0)`; the point and longitudinal default-route estimators pass `registered_treatment_learner`, the package default as resolved before the change, in place of `treatment_learner=None` |

## The adaptive arm of `learned-regimen-ltmle-three-node` (X11 (b2)(1))

The adaptive study `learned-regimen-ltmle-three-node-adaptive` shares the law module of
`learned-regimen-ltmle-three-node`, whose manifest records it in `study_module_sha256`. The edit
only adds: the sieve learners, the `adaptive` cell's learner lookup and the nuisance-error
columns. Every cell of the committed run resolves to the same learners and calls, so it is
result-neutral, and no recorded hash is rewritten.

| source | edit |
| --- | --- |
| `tests/studies/_learned_regimen_k3_law.py` | adds `SieveLogistic`, `SieveRegression`, `ADAPTIVE`, `outcome_factory`, `nuisance_factory`, `true_follow_probability`, `weight_errors` and `WEIGHT_ERROR_COLUMNS`; `estimator` and `q_learning` read the node-3, treatment and censoring learners through the two factories, which return the committed learners for every cell outside `ADAPTIVE` |

## The property run of `few-cluster-point-estimands` across two commits (X54 (l) S-l1)

The sharded property run of `few-cluster-point-estimands` started at `79783ca64` and moved to
`566d898a0` on 12-04, when runner restarts were killing keys that take hours. The manifest records
the module hashes of the declared primary run, a later commit, and the property record carries no
hashes of its own, so this section records which code wrote it. The move is result-neutral: it
writes each key's completed blocks of 200 replicates to scratch and resumes from the last one, and
each draw is seeded by its replicate alone (`test_a_key_resumes_from_its_completed_blocks` checks
that a resumed key writes the rows of an unbroken one). Keys finished at `79783ca64` were kept, and
a key in flight at the switch restarted from draw 0 on the same seeds. The combine step and the
registration edits after the run (`write_record`, `registered_floors`, the primary's `n`, the
floors read before S-l1 in `few_cluster_point_estimands_pilot.shipped_floor`) read the committed
record and change no draw, fit, seed, cell or verdict.

| source | edit |
| --- | --- |
| `tests/studies/few_cluster_point_estimands.py` | `key_rows` checkpoints every `ROW_CHUNK` replicates (`566d898a0`); `write_record`, `--combine`, the primary functions, `CONFIGURATION` and `registered_floors` added after the run |
| `tests/studies/few_cluster_point_estimands_pilot.py` | `shipped_floor` and `contrast_floor` read the floors registered before S-l1 (`few_cluster_floor.POINT_CONTRAST_FLOORS_BEFORE_L`), the values the live tables held when the run was declared |

## CI edits after the S-l1 primary run (X54 (l))

After the primary rerun at `fda49c30c`, three modules that the few-cluster study manifests record
were edited for the shared checks, and no edit reaches a seed, a draw, a fit or a verdict. Each
beta quantile now goes through `cleverly.utils.quantiles.beta_quantile`, which returns
`scipy.stats.beta.ppf` exactly wherever its cdf check holds; the floors and readings recompute
unchanged (`test_few_cluster_point_estimands_record.py`, `test_few_cluster_floor_design.py`).

| source | edit |
| --- | --- |
| `tests/studies/few_cluster_floor.py` | the Jeffreys upper end reads `beta_quantile` in place of `stats.beta.ppf` |
| `tests/studies/few_cluster_point_estimands_pilot.py` | the same, for the pilot's Jeffreys end |
| `tests/studies/few_cluster_point_estimands.py` | `draw_and_fit` declares its `replication.PhaseResult` return type |

## The property run of `few-cluster-point-estimands` at `ffde0a0dd2e9` (X313)

The rerun under the clustered arm rule ran the property stream at `ffde0a0dd2e9`, in 120 shards,
and the combine at the same commit. The declared primary ran at `871dbf76fbf`, which
adds to `ffde0a0dd2e9` the combined property record and the value of `PROPERTY_RUN_COMMIT`. The manifest records the
module hashes of that commit, and its `configuration` names the property commit
(`property_run_commit`). The registering change then edited the study module:

| source | edit |
| --- | --- |
| `tests/studies/few_cluster_point_estimands.py` | comments and docstrings that described the earlier record; no draw, fit, seed or verdict reads them |

## The registration of the incremental mediation studies (X5)

Registering `mediation-incremental` and `mediation-incremental-slow-g` changed three Python
modules that the manifests record in `study_module_sha256` (the slow-g manifest all three, the
`mediation-incremental` manifest two of them). Each edit is result-neutral, and no
recorded hash is rewritten: no fit, draw, seed, cell or verdict reads the edited lines.

| source | edit |
| --- | --- |
| `tests/studies/mediation_incremental.py` | the record's `document` names the study's own page, `incremental-mediation-effects.md`, in place of the static study's page; the section anchor is unchanged |
| `tests/studies/mediation_incremental_slow_g.py` | the record's `document` names `incremental-mediation-effects-slow-g.md`; the section anchor is unchanged |
| `src/cleverly/estimators/mediation.py` | `MEDIATION_MEASURED` and `MEDIATION_MEASURED_SCALES` gain the incremental entries, so `mediation_support` reads `supported` for a cross-fitted, two-arm incremental fit of a binary outcome, and the support reason and in-sample note name Theorem 4.1 of Hejazi et al. (2023) for an incremental fit; the support label and its reason are metadata on each estimate, and the estimates, standard errors and influence curves do not read it |

## The comparator declarations removed from `ep-cate` and `ep-crr` (P1, PR 4b)

The hte3 comparison of the EP curve moved to `tests/studies/ep_hte3.py`, a comparison artifact
that no study record names. Two modules that the `ep-cate`, `ep-crr` and `ep-assessment`
manifests record were edited, and neither edit reaches a seed, a fit or a verdict:

- `tests/studies/ep_cate.py` drops the `Comparator` dataclass and the pending `COMPARATOR`
  declaration, and its docstring points to `tests/studies/ep_hte3.py`. No fit, draw, record or
  reading read them; the record's `reference` was `None` before and after.
- `tests/studies/ep_crr.py` drops its import of `Comparator` and its `COMPARATOR`, with the same
  docstring change.

The two unhashed runners `tests/canonical/ep_cate/hte3_ep_runner.R` and
`tests/canonical/ep_crr/hte3_crr_runner.R` were deleted with them. No manifest recorded either
file, and `tests/canonical/hte3_ep/hte3_ep_runner.R` replaces both.

## The S2 law beside the S1 law in `replicate_weight_laws.py` (X2 PR 2)

`replicate-weight-tmle` (S1) records `tests/studies/replicate_weight_laws.py` in its manifest.
X2 PR 2 adds the law of study S2 (`replicate-weight-ltmle`) to the same module. The edit only
adds: S1's constants, law class and draw are unchanged, and every S1 cell resolves to the same
code. It is result-neutral, and no recorded hash is rewritten.

| source | edit |
| --- | --- |
| `tests/studies/replicate_weight_laws.py` | adds `S2_C_V`, `S2_C_S`, `S2_STRATA`, `S2_PER_STRATUM`, `S2_SAMPLED`, `S2_BASELINE`, the `S2Law` dataclass and `S2_LAW` |

## The paired interval after withheld draws in `replicate_weight_tmle_properties.py` (X2 PR 2)

S2's pre-run review (round 3, B1) found that the paired SE-ratio summary raised once an arm had
withheld draws: it kept the stamped requested and failed counts on rows from which those draws
were already dropped. S1's committed run withheld no draws, so the summary took the same path it
takes now, and its verdicts do not move. The edit is result-neutral, and no recorded hash is
rewritten.

| source | edit |
| --- | --- |
| `tests/studies/replicate_weight_tmle_properties.py` | `summarize_properties`'s `paired` drops `requested_replicates` and `failed_replicates` from the shared, shown draws before `paired_se_ratio_interval` |

## Registration edits to the replicate-weight study modules (X2 PR 2)

After the declared run of `replicate-weight-ltmle` (S2) at `5a7d6609`, three modules that the S1
or S2 manifest records were edited, and no edit reaches a seed, a draw, a fit or a verdict:

| source | edit |
| --- | --- |
| `tests/studies/replicate_weight_ltmle.py` | the module docstring's status line reads registered |
| `tests/studies/replicate_weight_ltmle_properties.py` | adds `SE_RATIO_SHOWN_FAMILIES`, which only `tests/unit/test_method_evidence.py` reads |
| `tests/studies/replicate_weight_tmle_properties.py` | adds the same `SE_RATIO_SHOWN_FAMILIES` |

## Wald quantiles reused across summaries (CI time, 2026-12-02)

The property differential summarizes every cell once per perturbation, and the two Wald studies
spent about 40% of each summary in `scipy.stats.t.ppf` on degrees-of-freedom arrays that most
perturbations leave unchanged. Three modules that study manifests record were edited, and no edit
reaches a seed, a fit or a verdict:

| source | edit |
| --- | --- |
| `tests/studies/evidence/inference.py` | adds `wald_quantiles`, which keeps the quantiles of each `(level, degrees-of-freedom array)` it computed and returns a copy of them for an equal array. The quantile is elementwise and the kept array is the same call's output on equal input, so every value is the direct computation's bit for bit (`tests/unit/test_evidence_property_helpers.py::test_a_reused_wald_quantile_is_the_direct_computation_bit_for_bit`) |
| `tests/studies/asymmetric_wald_properties.py` | `_quantile` returns `wald_quantiles(df, alpha=alpha)`, the expression it evaluated before |
| `tests/studies/small_sample_wald.py` | `vector_interval` reads its quantile from `wald_quantiles`, the same expression |

The fast tier recomputed both studies' published verdicts from their committed rows after the
edit and matched them.

## The pending `lmtp` comparator of `eliminated-competing-events` (X91)

The record was registered with no comparator. X91 then declared R `lmtp` 1.5.4 as a pending
comparator that runs reference-only on the committed subject rows (TRACKER Study queue item 66).
The manifest gained the `comparator` block a pending record carries (status, implementation,
reason, metadata, and the digests of the declared sources: `lmtp_crossfit/Dockerfile`,
`lmtp_crossfit_adapter.R`, `lmtp_competing_adapter.R`, `lmtp_saturated_learner.R`,
`study_harness.R` and `eliminated_competing_events/run_study.R`). No reference process ran, so the
block describes no committed result; the subject rows, the property files and every recorded
artifact hash are unchanged. The reference-only run writes the manifest's reference provenance
from the bytes it runs.

The reference-only run then ran at `259ef1f6` on the local queue: all 2,800 replications of
`ltmle_time_varying` paired, no reference failure, every G1 row within $10^{-6}$. It wrote the
manifest's reference provenance and the reference rows, and the registration change moved the
declaration into the record (`reference="lmtp"`). The reference inputs were drawn by
`tests/studies/eliminated_competing_reference.py` at sha256
`e5a655126290723ecbb9be294df51ecac4c1715d59f62764e26fe85cf271c5e5`, the bytes at `259ef1f6`, which
the run's input hashes do not list. The subject rows of `replicates.parquet` and the property
files are unchanged; the subject rows of `performance-tests.csv` differ only in the last digit
of float rounding.

## The pending `lmtp` comparator of `mtp-pricing-censored` (X77)

The record was registered with `lmtp` 1.5.4 as a pending comparator whose runner was a
placeholder (`mtp_pricing_runner.R`, which knows no censoring column). The comparator change
replaced it: `mtp_pricing_censored/run_study.R` and the new `lmtp_mtp_censored_adapter.R` run
`lmtp`'s own `cf_tmle`, `cf_sdr` and `theta_dr` with the censoring columns on the subject's
joint ratios, reference-only (TRACKER Study queue item 68). The study module gained
`COMPARATOR_DECLARATION`, `REFERENCE_ENVIRONMENT`, `REFERENCE_METADATA`, `PARITY` and the
`reference_sample` hook, and its pending reason names the queue item. The manifest's pending
`comparator` block took the new reason, metadata and digests of the declared sources. No reference
process ran, so the block describes no committed result; the subject rows, the property files and
every recorded artifact hash are unchanged.

The reference-only run then ran at `01efdac5` on the local queue: all 12 G1 parity rows matched,
the largest difference 2.3e-9, with no reference failure. It wrote the manifest's reference
provenance and the `lmtp` rows, and the registration change moved the declaration into the record
(`reference="lmtp"`; `COMPARATOR_DECLARATION` is gone). The reference inputs were drawn by
`tests/studies/mtp_pricing_censored_reference.py` at sha256
`601b9e2e43240dab8a82aa75e431b3199bcceff48fd860da1263f970339642db`, the bytes at `01efdac5` and
still current, which the run's input hashes do not list. The subject rows and the property files
are unchanged.

## The reference-only `npcausal` run of `longitudinal-incremental` (X135)

At this change the record kept `npcausal` 0.1.0 pending. Its paired run moved from a full
regeneration (TRACKER item 9a) to a reference-only run on the committed subject rows (TRACKER Study queue item 69): the
study module gained `COMPARATOR_DECLARATION`, `REFERENCE_ENVIRONMENT`, `PARITY`, two declared
mutation controls and the `reference_sample` hook, and its pending reason names the new queue item.
The runner now reads its read chunk from `CLEVERLY_R_CHUNK_LINES`, the size the driver
passes for its calibration and its run, instead of a fixed 3,072,000 lines (16 replicates of the
two-scenario archive the full regeneration wrote); a chunk sets only how many replicates one read
holds, never a fit. The manifest's pending `comparator` block took the new reason and the runner's
new digest. The adapter and the image are unchanged. No reference process ran; the subject
rows, the property files and every recorded artifact hash are unchanged.

The reference-only run then paired all 1,000 draws of each scenario on the local queue: all 20 G1
parity rows matched, the largest difference 1.9e-14. It wrote the manifest's reference provenance
and the `npcausal` rows, and the registration change moved the declaration into the record
(`reference="npcausal"`; `COMPARATOR_DECLARATION` is gone). The record is a band-rerun composite;
the driver carried its `generation_mode` and `composite` keys forward, and
`tests/studies/evidence/band_rerun.py` admits the reference side as an overlay while
`OVERLAY_SUBJECT_ROWS` pins the subject rows of each file it restamped. The subject rows and the
property files are unchanged.

## The pending `medoutcon` comparator of `mediation-static` (X135)

The record was registered with `medoutcon` (commit 307b5767) as a pending comparator whose runner
and image were placeholders that refused to run. The comparator change replaced them:
`medoutcon/medoutcon_runner.R` fits `medoutcon`'s TMLE once per contrast with the matched learners
of the new `medoutcon/medoutcon_learners.R`, and the Dockerfile installs `sl3` 1.4.5 (commit
4bb008e6) and `medoutcon` from their pinned commits, reference-only (TRACKER Study queue item 70).
`regenerate.py` mounts `tests/canonical` with the learners and the shared harness and routes
`--reference-only` to the shared driver. The study module gained `COMPARATOR_DECLARATION`,
`REFERENCE_ENVIRONMENT`, `REFERENCE_METADATA` and the `reference_sample` hook, its docstring the
comparator paragraph, and its pending reason names the queue item. The manifest's pending
`comparator` block took the new reason, metadata and digests of the declared sources. No reference
process ran; the subject rows, the property files and every recorded artifact hash are unchanged.

The reference-only run stopped at its own gate on the pre-declared trigger: `medoutcon`'s law-S
interventional indirect coverage was 0.9175 (99% interval 0.8949 to 0.9367), failing its test
against the 0.90 floor, and every paired row passed. The record declared `accepted_reference_failure` for that row at `a58e1610`, and the
finalizing run with a fresh cache at that commit reproduced the refused run's `medoutcon` rows
exactly. It wrote the manifest's reference provenance and the `medoutcon` rows, and the
registration change moved the declaration into the record (`reference="medoutcon"`;
`COMPARATOR_DECLARATION` is gone). `tests/unit/test_mediation_static_reference.py` pins the
accepted failure to that one row and check. The reference inputs were drawn by
`tests/studies/mediation_static_reference.py` at sha256
`df5e91a3ec18078e5265df7054237577339967b8ecc3b813a05a5faff633195f`, the bytes at `a58e1610` and
still current, which the run's input hashes do not list. The subject rows and the property files
are unchanged.

## The pending `txshift` comparator of `two-phase-tmle` (X7 study S3)

The record was registered with `txshift` 0.3.8 as a pending comparator whose image and runner
were placeholders. X7 study S3 replaced them: `txshift/Dockerfile` now installs `txshift` 0.4.0
from its hashed CRAN tarball, and `txshift/run_txshift.R` pairs the shift family's
`augmented_declared` and `augmented_parametric` arms through `txshift`'s external routes. The
manifest's pending `comparator` block took the new reason, metadata and digests of the declared
sources. No reference process ran, so the block describes no committed result; the subject rows,
the property files and every recorded artifact hash are unchanged.

The reference-only run then ran at `e5df358b` on the local queue: all 1,200 shift draws paired in
both arms, no reference failure, every draw within the declared per-draw agreement. It wrote the
manifest's reference provenance and the `txshift` rows, and the registration change moved the
declaration into the record (`reference="txshift"`). The reference inputs were drawn by
`tests/studies/two_phase_txshift_reference.py` at sha256
`7afe12057c91936e1391333211892464c3f8750c128380bd03cae34158274537`, the bytes at `e5df358b`, which
the run's input hashes do not list. The registration change then added `plug_in` and moved the
mirror's outcome fit into a helper; `sample` and `reference_sample` are unchanged. The subject
rows, the harness readings and the property files are unchanged.

## Registration edit of `continuous-survival-early-interval` (X6 (a2))

The X6 (a2) registration edited one Python module that the study's manifest records in
`study_module_sha256`, after the declared run at `646e7bc4`. The edit is result-neutral, and no
recorded hash is rewritten. The run fitted with `CURVE_T_RISKS` true, the library's value at
`646e7bc4`; the no-ship verdict set it false, so `fit` now patches it on for the subject's fit and
a rerun fits what ran. No draw, seed, cell or reading changes.

| source | recorded | current | edit |
| --- | --- | --- | --- |
| `tests/studies/continuous_survival_early_interval.py` | `0f72c78530119939250d0ca8cd1000c1d1c85b72423aff5f604e06b3b6caf640` | `b649f69692ddf04682d8cf43eda8a4a2696c8bad274b2e8d0b378cdb2dc70a74` | `fit` patches `cleverly.survival.result.CURVE_T_RISKS` on for the fit |

## The survival-calibration-continuous property rules (X131, 2026-12-02)

This entry records the void first run, kept as history. The first declared run's merge
(`claude/x131-declared`, recorded at `412be1d2d`) read every row of `censored_pit` with
`property_passed` false, because
`tests/studies/survival_calibration_continuous_properties.py` declared no `PROPERTY_RULES`: one
cell over its failure bound (D4, 36 of 1,000 fits lost) left a family with no rule, and
`correct_properties` reads such a family red as a whole. The module now declares one `row` rule
whose S3 clauses read the declared 95% Wilson size and power gates. The edit reads verdicts only:
no cell, seed, law, count, threshold or fit moved, and nothing was refitted. `properties.csv` and
`property-failure-accounting.csv` were recomputed from the committed `property-replicates.parquet`,
`property-failures.csv` and `property-failure-witnesses.parquet` through the driver's own steps
(`stamp`, `reconcile`, `summarize_properties`, `property_accounting`, `correct_properties`), and
`gates.csv` recomputed byte for byte. `properties.csv` changed in `property_passed` alone, on the
38 rows other than `D4__survival`; the accounting's `D4__survival` row replaces its
`failures not accountable` leg by the power clause's leg. The manifest's `sha256` of those two
files named the recomputed bytes, and its `study_module_sha256` kept the module that ran the fits.
Its `run.log` was the record of the merge as it ran.

That run is void: D4's lost fits were an engine defect, fixed in esbraun/cleverly-tmle#986. The
study was rerun in full at `3e63b5b1`, with the module that declares the rules, and recorded at
`41daf54b`. Its artifacts, `run.log` and manifest replace the void run's, and the manifest hashes
the modules that ran, so this entry declares no current gap. Every key outside D4's 36 lost fits
reproduced the void run's per-fit record exactly, and only D4's gate rows moved.

## The survival-calibration-continuous summary edit (X131 registration, 2026-12-03)

The registration edited two modules after the rerun, and the edits are result-neutral.
`summarize_properties` counted each reading's rejections from the run's p-value in the per-fit
record; it now counts the replication rows' `rejected`, which the fit sets from that p-value by
the same rule (`rejects`), and applies the same gates, now `reading_verdict` in
`tests/studies/survival_calibration_continuous.py`, which `gate_verdicts` calls. On the committed
rows every `passed` equals `properties.csv` and `gates.csv`. The two counts part only under the
property differential's perturbations, which move `rejected` and leave the record alone; reading
the rows keeps the study's verdict on what the differential perturbs, as its rule reads it. No
cell, seed, fit or published byte moved, so the manifest's `study_module_sha256` keeps the bytes
that ran.

## The joint-coverage control statistic and the CV-variance preflight (X151 F1+F5 regen, 2026-12-11)

Two study-harness edits followed the arm leverage correction (X151 F5), which gives a sparse
arm's pointwise interval a Student t reference at the capped df and scales its variance.

- `tests/studies/evidence/simultaneous.py`: a `<label>__pointwise_joint_control` row recorded
  the raw standardized deviation against the normal critical value, while `covered` reads the
  interval, which now reads `t_df`. A statistic between `z` and `t_df` tripped the row's
  consistency assertion. The statistic of a symmetric t-reference interval is now mapped through
  its own t tail to the normal scale (`_normal_equivalent`), as the `mover` and `skew_t` rows
  already were. `covered`, and with it every control verdict, is unchanged. The recorded
  statistic (the row's `estimate` column) moves on t-reference estimates only: records written
  at cleverly-tmle 9029c60e carry the raw value, later ones the mapped value.
- `tests/studies/cvtmle_properties.py`: the fold-evaluated preflight compared the reported
  variance with the bare cross-validated variance. Under a leverage correction that scales the
  variance, the expected value is now that variance times the correction's multiplier. The check
  runs before any replicate and writes nothing.
- `tests/studies/stratified_tmle_properties.py`: the `stratum_targeting_necessity` control read
  `result[name].std_error`, which raises on a replicate whose stratum holds a constant arm
  (`constant_arm_cell_plugin`; replicate 829 in stratum 2). It now takes the paired positive row's
  reported standard error (`reported_inference`), which is the same number whenever inference is
  shown and the plug-in diagnostic on the withheld row. The family gates on targeting displacement
  alone, so no verdict reads the value it changes.

## The t-band reading of a band skipped over a constant arm cell (X151 F1+F5 regen, 2026-12-12)

`tests/studies/evidence/simultaneous.py`, `t_band_rows`: the band-t-reference study already gives
every band row the not-covered sentinel when the row module finds a constant arm cell in the
replicate (plan 2.5), whatever band the fit shows. When the package instead skips its band over
that cell (an estimate with status `constant_arm_cell_plugin`, `skipped_band_members`), the
function raised "reported no simultaneous band" (crossfit_strata replicates 1395 and 5506,
`V=2|A=1`, runner S2R at cleverly-tmle aba633e7cc). It now writes the same sentinel rows, as
`joint_coverage_rows` already did, and still raises when the package skips a band the row
module's copy does not find. No row's `covered` changes from what the study's rule assigns; no
cell, seed or fit moved.

## The pointwise control's statistic when an interval is not reported (X151 F1+F5 regen, 2026-12-12)

`tests/studies/evidence/simultaneous.py`, `_pointwise_reading`: when an estimate in the family
reports no plug-in interval (a constant arm cell under F5's `constant_arm_cell_plugin`, or an
estimate on its bound), the pointwise joint control was already a miss, but its statistic was
`inf`. The replication harness drops a row with a non-finite estimate as a lost replicate, so
runner S2R2 (cleverly-tmle 2198ab0f6d) lost crossfit_strata replicates 1395 and 5506 instead of
counting them as the misses the study's rule (plan 2.5) assigns. The statistic is now the
refused-band sentinel `pointwise critical + REFUSED_MARGIN`, finite and above the critical value,
in all three readers (`joint_coverage_rows`, `scale_coverage_rows`, `t_band_rows`). No row's
`covered` changes; only a replicate that was lost becomes a counted miss. Records committed
before this change that lost a replicate this way (npcausal_stratified_incremental replicate 398,
within its failure bound) keep their recorded accounting until their next regeneration.

## The few-cluster harnesses' reference_df check reads the effective-cluster rule (X151 F1+F5 regen, 2026-12-12)

Seven study harnesses (`few_cluster_floor_ltmle`, `few_cluster_arm_means_ltmle`,
`few_cluster_floor_tmle`, `few_cluster_fold_variance`, `few_cluster_crossfit_properties`,
`clustered_unequal_properties`, `clustered_few_cluster_properties`) asserted that every clustered
estimate reports exactly `J - 2` (or `J - V`) degrees of freedom. X151 F1 made the reference read
`max(K_df - 2, 1)` from the estimate's own effective cluster count, which lies below `J - 2` at
unequal cluster sizes, so runner F stopped on `reference_df 1.2144, not J - 2`
(few_cluster_floor_ltmle, unequal40, J = 4). The check is now `tests.studies.evidence.properties.within_cluster_df`:
the df lies in `[1, J - 2]` (or `[1, J - V]`), and the normal reference still stops the run. It
changes no row a completed run wrote; it only lets the runs complete. Records regenerated before
this change ran harnesses where every checked draw passed the old equality.

## A full run pairs re-drawn reference inputs when its fit hands over no samples (X151 F1+F5 regen, 2026-12-13)

`tests/canonical/regenerate.py`: a declared full run of a compared study whose `draw_and_fit`
returns only rows (`two_phase_tmle`, whose `txshift` reference was registered by a separate
reference-only run) took the single-sample reference path and stopped on a missing
`samples.csv.gz` after its Python phase (local queue, two_phase_tmle-r4 at daf64b25). Such a run now
re-draws the paired prefix with the study's `reference_sample` hook, exactly as `--reference-only`
does, and runs the reference per scenario. A study whose fit hands over samples keeps its
single-sample path. A run below the declared count (a smoke) also cuts each declared paired
prefix to its replicate count, which the record's validation refused before
(`a reference prefix must be an integer in [2, 2]`). No committed row changes: both cases
stopped before writing anything.

## The two-phase harness writer leaves out the comparator (X151 registration, 2026-12-23)

`tests/studies/two_phase_tmle.py`: the re-run at `4940e26b` was the first full run of
`two_phase_tmle` that paired `txshift` in the same command, so `extra_artifacts` also received the
comparator's rows. `harness.csv.gz` therefore holds 2,400 rows whose harness columns are all blank,
beside the 9,600 rows of the subject. The writer now keeps the subject's rows alone. The committed
file stays as the run wrote it, with its recorded hash. The subject's rows and every other artifact
are what the edited writer would write again.

## Three property harnesses accept F5-labelled and F1-withheld draws (X151 F1+F5 regen, 2026-12-13)

Runner S3R stopped three property runs at 7b31d2e0b3 on harness checks that predate X151:

- `tests/studies/refuter_sampled_properties.py`: `cell_configurations` required every trial of a
  cell to report one fit configuration. X151 F5 labels a draw with a sparse treatment arm
  `sparse_arm_plugin` (2 of 1,000 I1-F trials), so the cell reported two
  (`I1-F fitted 2 configurations`). A labelled trial is now checked against the unlabelled
  trials' other axes and set aside from the one-configuration check; a cell whose every trial is
  labelled still stops the run.
- `tests/studies/few_cluster_fold_variance.py`: a draw with fewer than three effective clusters is
  withheld (X151 F1, `no_cluster_variance_plugin`) and reports no df. The df check now applies
  only when the estimate supplies inference, and the withheld row records `reference_df` 0
  (`equal10__v2_j4` replicate 4760).
- `tests/studies/_fold_evaluated_strata_law.py` and `fold_evaluated_strata_properties.py`: the
  finiteness check, the necessity control and the sparse diagnostic read `std_error`, which raises
  when a constant stratum arm withholds inference (`binary_sparse` diagnostic replicate 437). They
  now read `plugin_std_error`, the same number whenever inference is shown.

No committed row changes: all three runs stopped before writing a record.

## The continuous-time-longitudinal carried calibration row (Fix-21 L registration, 2026-12-09)

The Fix-21 rerun ran at 7f92b9e2 and its merge exited 1 on one red gated row, the `cont_cf`
calibration row (SE ratio 1.0468, 99% interval 1.0151 to 1.0802 against 1.07). The project owner
registered the row red under the roadmap owner `Fix-21-censoring-variance`. The registration
then edited two modules: `tests/studies/continuous_time_longitudinal.py` adds
`CALIBRATION_OWNER`, `CALIBRATION_CARRIED` and `CALIBRATION_DECISION` and extends
`EXCLUDED_HOOK`, and `tests/studies/continuous_time_longitudinal_readings.py` lets the
calibration gate carry a row only at the SE ratio `CALIBRATION_CARRIED` pins. Neither edit
touches a law, seed, fit, cell or written artifact: the committed files are the bytes the merge
wrote, and `run.log` keeps its exit code. So the manifest's `study_module_sha256`
(`a5188a9e…`) and the readings module's hash (`3766265b…`) keep the bytes that ran.

## The carried calibration row removed after the F7 regeneration (X171, 2026-12-11)

The X171-F7 regeneration ran at 627986d3, with the carry above still in both modules, and its
merge exited 0: the `cont_cf` calibration row reads an SE ratio of 1.0367 (99% interval 1.0056
to 1.0694) and passes the calibration rule, so the carry pinned nothing. The registration then
removed `CALIBRATION_OWNER`, `CALIBRATION_CARRIED`, `CALIBRATION_DECISION` and the carried clause
of `EXCLUDED_HOOK` from `tests/studies/continuous_time_longitudinal.py`, and the carry from the
calibration gate of `tests/studies/continuous_time_longitudinal_readings.py`, which returns that
module to the bytes `3766265b…` had before the carry. With no red row the carried and uncarried
gates read the same rows, so no reading, verdict, cell, seed, fit or written artifact moves. The
manifest's `study_module_sha256` (`ff92c650…` and `a8bbec2d…`) keeps the bytes that ran.

## The dose-curve quadrature helper (X158-F2, 2026-12-07)

`DoseResponse.quadrature` in `src/cleverly/dose_response.py` now builds its composite
Gauss-Legendre rule through `composite_rule`, shared with the continuous-dose working model,
and `DoseResponseTMLE._quadrature` reads its density breaks through `density_breaks`. The nodes
and weights are bit-identical to the inline code they replace
(`tests/unit/test_continuous_msm_integral.py::test_the_dose_curve_rule_is_unchanged_by_the_shared_helper`,
with and without density breaks, at `refine` 1 and 2), so no dose-response study moves and the
manifests keep the module bytes that ran.

## The spooled-rows map release (X158-F2 assembly, 2026-12-10)

`write_spooled_rows` in `tests/studies/evidence/manifest.py` read each spooled column back
through a memory map and left the last map open, so on Windows the scratch directory's cleanup
failed (WinError 32) after the study had written its rows. It now closes every map, and drops
every array that views one, before the directory is cleaned. The parquet it writes is
byte-identical. The X158-F2 run of `canonical-stratified-incremental-msm` at `bdd6024e` ran the
old module bytes with this release patched in memory (cleverly-beta-plans
`rows/X158/fixes/F2/windows_map_release.py`), so its run key kept the tree it hashed; the
manifest's module hashes record the bytes at `bdd6024e`, and the edit, merged afterwards, moves
no cell, seed or published byte.

## The diagnostic-row verdict helper (X158-F2 assembly, 2026-12-10)

`stratified_incremental_msm_properties.summarise` marked its diagnostic rows (the n = 2,000
dose cells and the intercepts) as stating no verdict with two inline assignments. They now call
`property_verdicts.diagnostic_rows_state_no_verdict`, which makes the same two assignments in the
shared package, so `survival_ctmle_properties`, which imports `Columns` from that module, no
longer counts it as an undeclared verdict writer. The rows it writes are identical; no cell,
seed, fit or published byte moved, so the manifest keeps the module bytes that ran at `bdd6024e`.

## The ep-outcome-types docstring edit (X159 registration, 2026-12-09)

After the run, the module docstring of `tests/studies/ep_outcome_types.py` renamed the support
table it cites from `EP_MEASURED_OUTCOME` to `EP_MEASURED`, the name the registration gave it.
The edit is a docstring only: no cell, seed, fit or published byte moved, so the manifest's
module hash keeps the bytes that ran.

## The learner-assessment-reassignment bands edit (X173-F1, 2026-12-09)

`EquivalenceBands` lost its `minimum_draws` field, and a reassignment verdict now needs the
default bands and `DEFAULT_BAND_REPLICATES` (400) draws. The study module passed the default
bands through `dataclasses.replace(..., minimum_draws=...)`; it now passes `outcome_bands=BANDS`,
the same default bands. Every arm ran at R = 400 with the default bands, in both the `selected`
and `main` modes, so each arm read the default bands at the calibrated count before and after the
edit, and the readings, verdicts and draws are unchanged. Only the smoke stream (`smoke(draws=10)`),
which has no committed artifact, now reads at `L1` instead of through `minimum_draws=10`. No cell, seed or fit moved, so the manifest's `study_module_sha256` keeps the bytes
that ran.

## The scikit-learn 1.10 keyword edit (2026-12-10)

scikit-learn 1.10 removes `LogisticRegression`'s `penalty` keyword, so `penalty=None` raises a
`TypeError` there. The study modules that built an unpenalized fit with `penalty=None` now pass
`C=numpy.inf`: `boundary_node_ltmle`, `canonical_known_mechanism`, `canonical_point_survival`,
`conditional_projection`, `known_node_mechanisms_properties`, `known_score_att_law`,
`long_horizon_properties`, `longitudinal_mtp_common` and `policy_point_mtp_properties`, all under
`tests/studies/`. The edit is result-neutral: scikit-learn 1.8 and 1.9, which wrote every
committed record, map `penalty=None` to `C=inf` before the solver runs, so both spellings fit the
same objective by the same path (`test_c_infinity_is_the_penalty_none_fit` in
`tests/unit/test_learned_rule_arms_harness.py` compares the coefficients at `atol=1e-12`). The
library's own logistic fits pass `alpha=1/C` on 1.10 through
`cleverly.learners._sklearn_logistic`, which fits the objective `C` fits there (coefficients
equal to the last bit on the binary, L1 and multinomial checks of the port). No cell, seed or
published byte moved, so each manifest's `study_module_sha256` keeps the bytes that ran.

## The SNMM cell-floor pilot's fold-floor hook (2026-12-10)

`StructuralNestedMean` now refuses a single split with two to four realized folds. The 2-fold
pilot arms of `tests/studies/snmm_cell_floor.py` measure that setting, so the module's private
`_pilot_fold_floor` context manager lowers `_MIN_SINGLE_SPLIT_FOLDS` to the arm's fold count
while one pilot fit runs and restores it on exit. The edit is result-neutral: the refusal stops
a fit before any computation, so a fit the hook lets through draws the same folds and seeds,
fits the same cells and runs the same arithmetic it ran before the refusal existed. No cell,
seed or published byte moved, so a manifest's `study_module_sha256` keeps the bytes that ran.

## The longitudinal calibration driver's `regimens=` keyword (2026-12-15)

`ContinuousLongitudinalTMLE` renamed its `regimes=` keyword to `regimens=` with no alias (X171-F2,
#1144). `tests/studies/longitudinal_calibration.py` now passes `regimens={"always": 1, "never": 0}`
where it passed the same mapping as `regimes=`. The same commit makes two more edits. The driver's
unpenalized logistic learner now passes `C=numpy.inf` in place of `penalty=None`, as the
scikit-learn 1.10 port did for the other study modules. Law CT's study learners in
`tests/studies/_longitudinal_calibration_laws.py` also refuse a window whose width is not 8. The edits are result-neutral: the keyword carries the
same mapping to the same attribute, so a continuous-time cell draws the same folds and seeds and
fits the same models. No cell, seed or published byte moved, so the manifest's
`study_module_sha256` keeps the bytes that ran.

## The inverse-weight calibration families' unpenalized learners (2026-12-21)

`tests/studies/inverse_weight_calibration_families.py` joined after the scikit-learn 1.10 keyword
edit and still passed `penalty=None` to the two unpenalized logistic learners, `TermsLogistic` and
`VisitTerms`, which scikit-learn 1.10 refuses with a `TypeError`. Both now pass `C=numpy.inf`. The
edit is result-neutral: the study ran on scikit-learn 1.9.1 (its manifest's
`generated_with.subject.scikit_learn`), which maps `penalty=None` to `C=inf` before the solver runs.
Both spellings take the default lbfgs path with zero L2 strength, and
`test_c_infinity_is_the_penalty_none_fit` in `tests/unit/test_learned_rule_arms_harness.py` compares
their coefficients at `atol=1e-12`. No cell, seed or published byte moved, so the manifest's
`study_module_sha256` keeps the bytes that ran.

## The property run of `few-cluster-longitudinal-designs` at `3d1c9e1f` (X54 (l) S-l2)

The sharded property run of `few-cluster-longitudinal-designs` and its resolution run
ran at `3d1c9e1f`, and the record was combined at `e5c227d3`, before main was merged into the registration branch.
`property-run.json` names the run commit, and the `configuration` of the manifest repeats it
(`property_run_commit`). The declared primary ran on the registration branch at `348b2cd9`, so the
manifest records the module hashes of that commit. Library code differs between the two.

After the merge, draws 0 and 1 of every property key were fitted again at the registration branch
and compared with the committed audit rows. 1,228 of the 1,379 keys hold audit rows for those draws,
240,509 rows in all, and the estimate, standard error, IID standard error, degrees of freedom, truth,
trigger and kind are equal with no tolerance. The other 151 keys held only deferred cells, so they
never ran. The replay is evidence for the sampled draws, not a proof for the others.

| source | edit |
| --- | --- |
| `tests/studies/few_cluster_longitudinal_designs.py` | the study record, the primary's `draw_from_seed`, `draw_scenario`, `cleverly_rows` and `draw_and_fit`, and imports moved to the module head; no property draw, fit, seed or cell changes |
| `tests/studies/few_cluster_longitudinal_record.py` | `MOMENT_FILES` names the record's files without `properties.csv` |
| `tests/studies/few_cluster_longitudinal_msm.py` | reads `MOMENT_FILES` and lists three more modules |
| `tests/studies/clustered_panel_laws.py` | `PanelDesign.package` names a design's package key |
| `tests/studies/few_cluster_floor.py` | edits merged from main. The fits are covered by the replay above, and the floor rule by `tests/unit/test_few_cluster_longitudinal_committed_record.py`, which recomputes every floor |
| `tests/studies/fractional_glm.py` | edits merged from main, covered by the replay above |
| `tests/studies/evidence/property_verdicts.py` | a docstring and the `untargeted_control` entry of a study merged from main; no rule this study reads changes |

The registration of S-l3 later factored the primary's row out of `cleverly_rows` in
`tests/studies/few_cluster_longitudinal_designs.py` as `primary_row`, renamed `_PublishedCells` to
`PublishedCells` and gave it the study's declaration, so that both studies share them. No draw, fit,
seed or cell changes, and `test_the_primary_reads_the_property_fit` in
`tests/unit/test_few_cluster_longitudinal_committed_record.py` holds the row to the property fit.

## The property run of `few-cluster-longitudinal-msm` at `e5c227d3` (X54 (l) S-l3)

The sharded property run of `few-cluster-longitudinal-msm` and its resolution run ran at `e5c227d3`,
which `property-run.json` and the manifest's `property_run_commit` name. The declared primary ran on
the registration branch at `066eec45`, so the manifest records the module hashes of that commit.
Library code differs between the two.

Draws 0 and 1 of every property key with audit rows were fitted again at `066eec45` and compared with
those rows. 640 of the 1,231 keys hold audit rows for the two draws, 65,740 rows in all, and the
estimate, standard error, IID standard error, degrees of freedom, truth, trigger and kind are equal
with no tolerance. One more key lost both draws to refused fits. The other 590 keys held only
deferred cells, so they never ran. The replay is evidence for the sampled draws, not a proof for the others.

The branch merged X319 after that replay. X319 is not result-neutral here: it moves no estimate, but
it changes standard errors and degrees of freedom and withholds more intervals. So the study has a
row in [`reruns-pending.md`](reruns-pending.md), and `MODEL_ENTRY_RAISES` in
`src/cleverly/_longitudinal_floors.py` holds the entries that refits of committed draws raised.

| source | edit |
| --- | --- |
| `tests/studies/few_cluster_longitudinal_msm.py` | the study record, the primary's `fit_draw`, `draw_from_seed`, `draw_scenario`, `cleverly_rows` and `draw_and_fit`; no property draw, fit, seed or cell changes |
| `tests/studies/few_cluster_longitudinal_designs.py` | the edits of the two S-l2 paragraphs above |
| `tests/studies/few_cluster_longitudinal_record.py`, `clustered_panel_laws.py`, `few_cluster_floor.py`, `fractional_glm.py` and `evidence/property_verdicts.py` | the edits of S-l2's table above |

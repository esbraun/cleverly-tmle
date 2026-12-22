# Reruns pending

A change that gives a study a
[reason to rerun](../../docs/development/method-benchmarking.md#when-a-study-reruns) normally lands
with that study's regeneration. When the owner allows the code to merge first, this ledger names
each such study until its regeneration lands. A study that a change only moves, with no reason to
rerun, goes in [`recorded-before.md`](recorded-before.md) instead.

Each row pins the `manifest.json` of the run that predates the change, by its sha256. The row
is a gate, checked by `tests/unit/test_reruns_pending.py`:

- The manifest must still have that digest. A regeneration writes a new manifest, so the row
  then fails until the regeneration's change removes it.
- The row's section of its method-evidence page, a heading of its own, opens with a
  **Rerun pending.** note that links here. The study's row of the validation grid, where it has
  one, says so in its limitations. Every other page under `docs/` that links the study's page says
  "Rerun pending" too, unless the test exempts it with a reason. A page that says it with no row
  to cite fails.
- `cleverly._reruns_pending.RERUNS_PENDING` lists each registered study with a row, so a label
  or verdict the study licenses states in its limits that its rerun is pending.
- A test that refits a committed row of a listed study expects the refit to fail, strictly, while
  the row stands. `tests/unit/test_continuous_survival_concrete.py` does this with
  `is_pending`; a new refit test follows the same convention.

The `moved` column says which results the change moves. The `owner` column names the fix in the
[roadmap's Fixes table](../../docs/roadmap.md#fixes) that owns the regeneration, as `fix <order>`.

| manifest | sha256 | section | moved | owner |
| --- | --- | --- | --- | --- |
| `two_phase_tmle` | `08766a88457cb9cf27ed2852f3dc633a2d87f44873e0c2baeb914665f710655b` | `two-phase-tmle.md#the-augmented-two-phase-tmle` | standard errors and interval coverage | fix 6 |
| `ltmle_few_cluster` | `e98bea752ac6eb2a651ef5a7b328eaafdae147712cb017137033e2bb93f8ce50` | `clustered-few-cluster-tmle.md#clustered-tmle-intervals-on-a-t-reference-at-few-clusters` | clustered interval coverage and standard errors | fix 6 |
| `adaptive_iptw_pairing` | `06fe89652042340f8c80cdba2246c6694f6aef12f80a4678c663244a22df613e` | `adaptive-iptw-pairing.md#adaptive-propensity-iptw-against-drtmle` | agreement with R on unscaled standard errors | fix 6 |
| `few_cluster_adaptive_learners` | `4632f6605b768b70156ae5e3caeef2c156e611b6c482c9b20f9cfc88c7d5b3cc` | `few-cluster-adaptive-learners.md#few-cluster-intervals-with-the-default-learner-library` | clustered interval coverage and standard errors | fix 6 |
| `few_cluster_point_estimands` | `69a613b358ce236080dcd5e3ac6b58ea74ed22984497a7e291e5a7aa91f0a07a` | `few-cluster-point-estimands.md#the-clustered-interval-floors-of-the-other-point-estimates` | clustered interval coverage and standard errors | fix 6 |
| `few_cluster_arm_means` | `98819d3b69bef95d324b37d22d1bd4820c147be979a6ac5d6fb2bb7c3dc142bf` | `few-cluster-arm-means.md#the-clustered-interval-floor-of-the-arm-means` | clustered interval coverage and standard errors | fix 6 |
| `few_cluster_floor_tmle` | `91e5b413b7d785623b26ec7507dbbea2325c62b595258f03b616241b1f2e1ff1` | `few-cluster-floor-tmle.md#the-clustered-interval-floor-of-point-tmle-and-in-sample-ltmle` | clustered interval coverage and standard errors | fix 6 |
| `few_cluster_floor_stacked` | `caab60104ffdbe09bb06a9473f114823e85675fa26cf861535c8f6553a0d7e88` | `few-cluster-floor-stacked.md#the-clustered-interval-floor-of-stacked-cross-fitted-tmle` | clustered interval coverage and standard errors | fix 6 |
| `few_cluster_fold_variance` | `9a5c2ff2e7e1d05b00860c1166adcf45a68e80411952d97f50c5aa18eccf133c` | `few-cluster-fold-variance.md#the-centred-fold-cluster-variance-at-few-clusters-per-fold` | clustered interval coverage and standard errors | fix 6 |
| `drtmle_stratified` | `dc4711fd2b5fdb420c5077480f2a2329f97f86927b0f34ab26cc17d103916f01` | `stratified-dr-tmle.md#dr-tmle-with-baseline-strata` | interval coverage and standard errors | fix 6 |
| `case_control_known_prevalence` | `181bebaa6b4b75d6a89654df33aae267dd67df5710e20be2a9d21ac22c5ddf29` | `case-control-known-prevalence.md#the-case-control-tmle-with-a-known-prevalence` | interval coverage and standard errors | fix 6 |
| `case_control_known_prevalence_small` | `048e513b4aa41459b93d474cca277392638fc3102aceb1dc7e258faa936556fa` | `case-control-known-prevalence-small.md#the-case-control-tmle-with-a-known-prevalence-at-500-cases` | interval coverage and standard errors | fix 6 |
| `clustered_unequal_cvtmle` | `f7790302aa3c5fae970b709960599b4bb3db43cb92a9f4d8e18de9fa0b3d6bcb` | `clustered-unequal-cv-tmle.md#clustered-point-treatment-cv-tmle-at-unequal-cluster-sizes` | clustered interval coverage and standard errors | fix 6 |
| `ctmle_oat_per_arm_parametric` | `3dde6ae1a5e7aeb64e771f429918b25fa26897dd8822e6d22944c21a5df0de33` | `outcome-adaptive-per-arm-c-tmle-parametric.md#outcome-adaptive-per-arm-c-tmle-with-a-parametric-outcome` | interval coverage and standard errors | fix 6 |
| `learner_assessment_point` | `646daef09700dcb0939a417482160cf77df6d769b66ff141ae95bb7293c738df` | `learner-assessment-point.md#learner-assessment-readings` | standard errors and the readings built on them | fix 6 |
| `learner_assessment_reassignment` | `f7315484f968ab09a400cc678c75bb11b7795a600629c42e6e813dfbbca6f2c9` | `learner-assessment-reassignment.md#reassignment-plasmode-readings` | standard errors and the readings built on them | fix 6 |
| `tmle_mar_arm_indexed_cvtmle` | `e541cb088579e73c55ede97016af3b0bed20eca1cbd9a0c1f26b271d8fbdb8a2` | `stacked-arm-indexed-missing-outcome-cvtmle.md#stacked-arm-indexed-missing-outcome-cv-tmle` | interval coverage and standard errors | fix 6 |
| `multi_arm_tmle3` | `ed156d27499f5eca30285a0a930d58c79698bd9cad964aeb84f2accdb001dd7b` | `ordinary-multi-arm-tmle.md#ordinary-multi-arm-point-treatment-tmle` | interval coverage and standard errors | fix 6 |
| `omitted_variable_bound_plugin` | `9092499309b6b8860dd754a686a7c8455b3cf9d4e3b82e40c266dd74ebda1799` | `omitted-variable-bound-plugin-standard-error.md#omitted-variable-bound-plug-in-standard-error` | standard errors and coverage of the bounds | fix 6 |

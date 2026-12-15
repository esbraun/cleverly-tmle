# Reruns pending

A result-determining change normally lands with the regeneration of every study it moves. When
the owner allows the code to merge first, the moved studies' committed artifacts describe a fit
the library no longer runs. This ledger names each of them until its regeneration lands.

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
| `few_cluster_floor_tmle` | `0e4673e785c1f081d132fd9f8a7a6169ce5fffaf4601ca49cea059af354de13b` | `few-cluster-floor-tmle.md#the-clustered-interval-floor-of-point-tmle-and-in-sample-ltmle` | clustered interval coverage and standard errors | fix 6 |
| `few_cluster_point_estimands` | `29df7b1efbc3010967268b2d0473e16f5fe1e063a285103974bc5e5a1fc852b0` | `few-cluster-point-estimands.md#the-clustered-interval-floors-of-the-other-point-estimates` | clustered interval coverage and standard errors | fix 6 |
| `ctmle_oat_per_arm_parametric` | `a0bbdbc6e4565fa906acc9945ef45b513d328fb9f4836e7a6d70f4aa46021cbc` | `outcome-adaptive-per-arm-c-tmle-parametric.md#outcome-adaptive-per-arm-c-tmle-with-a-parametric-outcome` | standard errors and interval coverage | fix 6 |
| `ctmle_oat_per_arm_parametric_crossfit` | `52ab8696c0eb19fbaa9ed450eae31fefa1d8fbc6ba40fa6aa372812943f2574d` | `outcome-adaptive-per-arm-c-tmle-parametric-crossfit.md#cross-fitted-outcome-adaptive-per-arm-c-tmle-with-a-parametric-outcome` | standard errors and interval coverage | fix 6 |
| `ctmle_oat_per_arm_parametric_extensions` | `9aae6fc96226c7fa49f2f3420b4e348594549c71744cfbab86abc743a066513e` | `outcome-adaptive-per-arm-c-tmle-parametric-extensions.md#k-arm-weighted-and-population-target-outcome-adaptive-per-arm-c-tmle-with-a-parametric-outcome` | standard errors and interval coverage | fix 6 |
| `learner_assessment_point` | `ea131d14f182e52659c1b09b99d08c37bb0c813e0a1cd943e2eaa7ab16c8ca90` | `learner-assessment-point.md#learner-assessment-readings` | learner assessment and interval calibration | fix 6 |
| `two_phase_tmle` | `08766a88457cb9cf27ed2852f3dc633a2d87f44873e0c2baeb914665f710655b` | `two-phase-tmle.md#the-augmented-two-phase-tmle` | standard errors and interval coverage | fix 6 |
| `ltmle_few_cluster` | `e98bea752ac6eb2a651ef5a7b328eaafdae147712cb017137033e2bb93f8ce50` | `clustered-few-cluster-tmle.md#clustered-tmle-intervals-on-a-t-reference-at-few-clusters` | clustered interval coverage and standard errors | fix 6 |
| `adaptive_iptw_pairing` | `06fe89652042340f8c80cdba2246c6694f6aef12f80a4678c663244a22df613e` | `adaptive-iptw-pairing.md#adaptive-propensity-iptw-against-drtmle` | agreement with R on unscaled standard errors | fix 6 |
| `few_cluster_adaptive_learners` | `4632f6605b768b70156ae5e3caeef2c156e611b6c482c9b20f9cfc88c7d5b3cc` | `few-cluster-adaptive-learners.md#few-cluster-intervals-with-the-default-learner-library` | clustered interval coverage and standard errors | fix 6 |
| `inverse_weight_calibration` | `434ca14458975b31651b11edac94de063feda66127361e4914d8c32290ede50c` | `inverse-weight-calibration.md#inverse-weight-calibration` | inverse-weight calibration and balance diagnostics | fix 6 |
| `clustered_in_sample_tmle` | `ba0ab8e00e33bccce654311cad9ee869348d69d8aeafd97f1c8ac38b5b4fd355` | `clustered-in-sample-tmle.md#clustered-in-sample-tmle-on-the-normal-reference-at-40-to-100-clusters` | clustered interval coverage and standard errors | fix 6 |

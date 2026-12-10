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
| `continuous_survival` | `3d9fbac20afd008148d0ab3acba5bc506698e9cc4d287f654a61850995fa5c80` | `continuous-time-survival.md#continuous-time-survival-tmle` | every fit: the hazards were fitted on all follow-up rather than up to the last target time (Fix-21) | fix 5 |
| `continuous_survival_concrete` | `00847e64d03ce17f1d9bb9f3bd559380008ca51c1593dfc47416c94b63915233` | `continuous-time-survival.md#the-concrete-comparator-phase` | the `cleverly` rows of the `concrete` phase (P1b, P2, P3); the gated P1a parity reads the study's own Cox fit and does not move (Fix-21) | fix 5 |
| `continuous_survival_bootstrap` | `9eeee39ea58839b802f04d58dc4d71580f3c9bb7ec38f79fde2130b045de0e6b` | `continuous-survival-bootstrap.md#continuous-time-survival-full-refit-bootstrap` | every fit and every bootstrap refit (Fix-21) | fix 5 |
| `continuous_survival_bootstrap_cross_fitted` | `9042de45eca972207a81e97c2169bd8b22fd2dcdeb07b88e65b1933175fb99bf` | `continuous-survival-bootstrap-cross-fitted.md#continuous-time-survival-full-refit-bootstrap-cross-fitted` | every fit and every bootstrap refit (Fix-21) | fix 5 |
| `continuous_survival_causes` | `17442efc3a3e73313f2f625272daa83e8e8d12c7bfdfa10e9a3fe2e026dd47b2` | `continuous-survival-causes.md#continuous-time-survival-with-one-and-three-causes` | every fit (Fix-21) | fix 5 |
| `continuous_survival_early_interval` | `61f2f02e9b5250bb951086e0c390ca99408f2c8f4ea14e45a4cb582d56e022ef` | `continuous-survival-early-interval.md#continuous-time-survival-early-interval` | every fit, and with them the ship rule's readings (Fix-21) | fix 5 |
| `continuous_survival_functionals` | `d7eda8bd2e1b8ff83643b5db4e469f847c23ba02e665d3d23e4f3f6fa0f1cb79` | `continuous-survival-functionals.md#continuous-time-survival-restricted-means-and-risk-ratios` | every fit (Fix-21) | fix 5 |
| `continuous_survival_variance` | `086d29f6d206018d1dab4c13374a919c433d763d475da0ef88b83537758e929b` | `continuous-survival-variance.md#continuous-time-survival-switched-variance` | every fit, and with them the ship rule's readings (Fix-21) | fix 5 |
| `continuous_time_longitudinal` | `9ff081a54d01a48dbd02d89fcd06d8fc27d638f5860d0de31bd319d597b6b911` | `continuous-time-longitudinal.md#continuous-time-longitudinal-tmle` | every continuous-time fit: the censoring fit counted the end of follow-up at day 30, the last target time, as censorings (Fix-21) | fix 5 |
| `refuter_calibration_continuous_survival` | `087d80136bca2682ca0c9867de27467edb169ae2e9b58044906a8979777e56d7` | `refuter-calibration-continuous-survival.md#continuous-time-survival-refutation-verdict-rules` | every fit and refit (Fix-21) | fix 5 |
| `learner_assessment_families` | `00dc9d3238c9d6273e14ed35e630f801c515c38931fca8d1dd928762b43677f4` | `learner-assessment-families.md#learner-assessment-readings-on-the-remaining-families` | the law CS cells only, and the gates that read them; laws S and L1 fit no continuous-time engine (Fix-21) | fix 5 |

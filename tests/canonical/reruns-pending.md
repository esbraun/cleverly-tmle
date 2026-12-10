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
| `continuous_survival_bootstrap_cross_fitted` | `9042de45eca972207a81e97c2169bd8b22fd2dcdeb07b88e65b1933175fb99bf` | `continuous-survival-bootstrap-cross-fitted.md#continuous-time-survival-full-refit-bootstrap-cross-fitted` | every fit and every bootstrap refit (Fix-21) | fix 5 |
| `learner_assessment_families` | `00dc9d3238c9d6273e14ed35e630f801c515c38931fca8d1dd928762b43677f4` | `learner-assessment-families.md#learner-assessment-readings-on-the-remaining-families` | the law CS cells only, and the gates that read them; laws S and L1 fit no continuous-time engine (Fix-21) | fix 5 |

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
| `few_cluster_longitudinal_msm` | `45c489a4c83972742492c6bc2ce41db9bb308b2f3dfec46dbe0b54038155c7ee` | `few-cluster-longitudinal-msm.md#the-clustered-interval-floors-of-the-longitudinal-working-models` | the standard errors, degrees of freedom and shown intervals of every coefficient (X319). No estimate moves. An interval that fewer than three clusters decide is now hidden, which the study counts as a miss, so some low counts no longer pass. The entries they set are raised from refits of committed draws until the rerun of those counts lands | fix 7 |
| `few_cluster_point_estimands` | `69a613b358ce236080dcd5e3ac6b58ea74ed22984497a7e291e5a7aa91f0a07a` | `few-cluster-point-estimands.md#the-clustered-interval-floors-of-the-other-point-estimates` | clustered interval coverage and standard errors; its `stratum_*` cells also predate the stratum's own centring mass and cluster count, which raises their mean standard error by 1% to 4% where strata hold whole clusters. Its `msm_*` and `projection_*` cells also predate X319, which widens their intervals and withholds some at 6 clusters, and X339, which moves the recorded `package_kind` on up to about 9% of their draws and no verdict | fix 6 |

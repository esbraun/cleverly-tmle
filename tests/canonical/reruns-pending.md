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
| `few_cluster_longitudinal_msm` | `45c489a4c83972742492c6bc2ce41db9bb308b2f3dfec46dbe0b54038155c7ee` | `few-cluster-longitudinal-msm.md#the-clustered-interval-floors-of-the-longitudinal-working-models` | the standard errors, degrees of freedom and shown intervals of every coefficient (X319), which moves no estimate. An interval that fewer than three clusters decide is now hidden, which the study counts as a miss, so some low counts no longer pass. The entries they set are raised from refits of committed draws until the rerun of those counts lands. The run also predates the outcome floor that targeting resolves from the outcome (X337), which moves estimates. At both versions, the first 10 committed draws of each design at 8 clusters, and of the two continuous designs at 6, 8, 12, 20 and 39 clusters, move 45 percent of the estimates, but at or above the shipped entries 5 percent, by at most 0.002 standard errors, with no change of coverage. A count that the rerun does not read keeps its draws from before X337 | fix 7 |

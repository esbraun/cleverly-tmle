# Reassignment plasmode readings

This directory holds the registered study of the `reassignment` refutation
(`refute(tests=("reassignment",))`, and `result.diagnostics.learners(checks=("reassignment",))`
through it). The test refits a user's whole pipeline on the user's own rows, with the treatment
redrawn from a selected propensity and the outcomes imputed from a reference effect, and reads
the bias, the standard-error ratio and the coverage against their bands. Its verdict is
fail-only: a reading wholly outside its band is a confident fail, and nothing else carries a
verdict.

`run/` is the declared run of `tests/studies/learner_assessment_reassignment.py`, at commit
`59462249`, in three shards whose checkpoints are on the branches
`claude/project-thread-vt4nh2-a3-run-0` to `-run-2`. `combine` merged them into one row file
per arm and entry simulation, the combined `manifest.json` (the run's provenance and each
shard's sessions) and `verdicts.json` (every rule's counts and outcome). No checkpoint is
committed.

The framework artifacts beside `run/` follow from it. `property-replicates.parquet` and
`properties.csv` map the committed rows onto the framework's property rows without refitting
(`tests/studies/learner_assessment_reassignment_properties.py`). The primary phase, the
pipeline each family's claim centres on fitted on 1,000 draws of its law against the exact ATE,
is declared in `tests/studies/learner_assessment_reassignment_record.py`. Its declared run at
`d8ec2236` wrote `replicates.parquet`, `summary.csv`, `equivalence.csv` (header only, no
comparator), `performance-tests.csv`, `manifest.json` and `run.log`; both rows held their
margins.

The record declared the expected primary readings and the route of a red row before the run:

- **L1, P-ok2 at n = 1000:** coverage about 0.94 and SE ratio about 0.97. The row is expected
  to hold every margin.
- **L2, P-ok3 at n = 4000:** coverage about 0.926 and SE ratio about 0.91, so the coverage row
  is red with probability about 0.4 to 0.6. A red L2 coverage row is the measured finite-sample
  standard-error shortfall of the fixed-capacity booster propensity, not a defect. It publishes
  under `reporting`, with the owner row `X130-reassignment-booster-se` in the roadmap's red-cell
  owners.
- **Any other red row is a defect suspect.** That covers a red L1 row, and a red L2 bias or
  SE-ratio row. It is diagnosed before the study registers.

P-ok3 stays the L2 pipeline, because the binary family's size claim rests on it.

`tests/unit/test_learner_assessment_reassignment_run.py` recomputes every rule from the
committed rows, both with the study's own `summarize` and from the property rows, and checks the
registry rows the run licenses.

No canonical implementation is compared. No maintained package computes these readings.

Regenerate the framework artifacts from the repository root, into an empty scratch directory
outside the repository:

```powershell
uv run --extra dev python -m tests.canonical.learner_assessment_reassignment.regenerate --output <scratch>
```

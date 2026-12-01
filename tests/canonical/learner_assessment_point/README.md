# Learner-assessment readings

This directory holds a repeated-sampling study of two readings `cleverly` prints about a user's
own nuisance learners: the subsample ladder of `refute` (`tests=("subset",)` at
`subset_fraction=(0.7, 0.2)`) and the training-size drift of `result.diagnostics.learners()`. It
validates the readings, not the learners.

Every data set is drawn from law L1 at `n = 1000`, whose ATE is exactly 1.25, and fitted by one of
five pipelines of known status: P-ok and P-par work, P-mis is biased, P-ins is an in-sample fit
whose standard error falls short, and P-slow is consistent but slow.

The property study holds four families. `learner_ladder` asks whether the ladder separates P-ins
from P-ok at the 0.7 rung and checks the reading's arithmetic under a rescaled SE.
`learner_drift_tuning` asks whether the drift check's `Delta(1/2)` agrees, data set by data set,
with the study code's own. `learner_drift` and `learner_slow_status` report the drift readings and
P-slow's direct simulation with no verdict. The primary phase is P-ok's ATE on 1,000 draws, a
sanity row that no verdict reads.

No canonical implementation is compared. No maintained package computes these readings.
`equivalence.csv` is empty and schema-valid.

Regenerate from the repository root, into an empty scratch directory outside the repository:

```powershell
uv run --extra dev python -m tests.canonical.learner_assessment_point.regenerate --output <scratch>
```

The declarations are in `tests/studies/learner_assessment_point.py` and
`tests/studies/learner_assessment_point_properties.py`. The X130 plan (rev 32) fixed them before
the run. The reader-facing scope, measurements and limitations are in
[`docs/technical-reference/method-evidence/learner-assessment-point.md`](../../../docs/technical-reference/method-evidence/learner-assessment-point.md).

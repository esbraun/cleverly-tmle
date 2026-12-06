# Learner-assessment readings on a dose

This directory holds a repeated-sampling study of the readings `cleverly` prints about a user's
own learners on a point `TMLE` fit of a continuous dose: the coverage test of the out-of-fold dose
density and the balance check of the policy ratio (`result.diagnostics.learners()`), and the
subsample ladder of `refute` and the training-size drift on a dose. It validates the readings,
not the learners.

Every data set is drawn at `n = 1000` from law D1 (a Gaussian dose, `Shift(0.5, cap=None)` with
mean outcome exactly 1.60025), D1-M (D1 with outcomes missing at random) or D1-C (200 clusters of
5, target 1.53875), and fitted by a pipeline of known status. The oracle cells read the true
density and ratio directly.

The property study holds six families. `dose_oracle` checks the level of both tests and that
three deliberately broken nulls exceed it. `dose_coverage` and `dose_balance` ask whether each
check detects a mechanism fitted without a confounder, and whether the weaker tests (a PIT
uniformity test, functions of the declared covariates alone) fail to. `dose_ladder` asks whether
the ladder separates an in-sample pipeline from a cross-fitted one on each law and checks the
reading's arithmetic under a rescaled SE. `dose_drift` and `dose_status` report the drift
readings and each pipeline's direct simulation with no verdict. The primary phase is Q-ok's shift
on 1,000 draws, a sanity row that no verdict reads.

No canonical implementation is compared. No maintained package computes these readings.
`equivalence.csv` is empty and schema-valid.

Regenerate from the repository root, into an empty scratch directory outside the repository
(about 34 CPU-hours):

```powershell
uv run --extra dev python -m tests.canonical.learner_assessment_dose.regenerate --output <scratch> --jobs 4
```

A declared supplement (`supplement.py`, design in
`tests/studies/learner_assessment_dose_supplement.py`) replays the 1,000 coverage and balance keys
on their committed seeds. It publishes nothing unless every committed row reproduces. It then
records the readings the declared run dropped: the tail-index warning on each fitted ratio, the
local coverage tests and the PIT histogram. It also fits Q-ok's coverage cell at `n = 4000` on its
own seed stream. Its record is in `supplement/`, from a run at `a91d4f5a` that reproduced all
2,000 committed rows (459 s of wall time on 4 cores, about 0.5 CPU-hours):

```powershell
uv run --extra dev python -m tests.canonical.learner_assessment_dose.supplement --output <scratch> --jobs 4
```

The declarations are in `tests/studies/learner_assessment_dose.py`,
`tests/studies/learner_assessment_dose_properties.py` and
`tests/studies/_learner_assessment_dose_rules.py`. The X130 Part B plan (rev B4) fixed them before
the run. The reader-facing scope, measurements and limitations are in
[`docs/technical-reference/method-evidence/learner-assessment-dose.md`](../../../docs/technical-reference/method-evidence/learner-assessment-dose.md).

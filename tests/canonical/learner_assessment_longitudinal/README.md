# Learner-assessment readings on longitudinal fits

This directory holds a repeated-sampling study of the readings `cleverly` prints about a user's
own learners on a longitudinal `LTMLE`, `SDR` or `IPSI` fit: the history test of each binary node
mechanism, the sequential-regression slopes, the coverage test and the balance check of a
continuous node (`result.diagnostics.learners()`), and the subsample ladder of `refute` and the
training-size drift over time. It validates the readings, not the learners.

Every data set is drawn at `n = 1000` from law LC (three time points, a binary treatment and
monotone censoring, exact static truths 2.18 and 0.20) or LM (two continuous nodes under
`Shift(0.5, cap=None)`, exact truth 1.54), and fitted by a pipeline of known status. The oracle
cells read the true mechanisms, densities and ratios.

The property study holds eleven families. `longitudinal_history_oracle`,
`longitudinal_coverage_oracle` and `longitudinal_balance_oracle` check each test's level, and
the last also that a deliberately broken identity exceeds it. `longitudinal_history`,
`longitudinal_slope`, `longitudinal_density` and `longitudinal_balance` ask whether each check
detects a nuisance fitted without a variable it depends on, or an overfitted regression, and
whether the weaker readings fail to. `longitudinal_ladder` asks whether the ladder separates an
in-sample pipeline from a cross-fitted one and checks the reading's arithmetic under a rescaled
SE. `longitudinal_drift`, `longitudinal_direct` and `longitudinal_witness` report the drift
readings, each pipeline's direct simulation and the unit witnesses at their declared seed counts
with no verdict. The primary phase is P-ok's always-against-never contrast on 1,000 draws, a
sanity row that no verdict reads. `printed.csv` holds every rule's verdict and counts.

No canonical implementation is compared. No maintained package computes these readings.
`equivalence.csv` is empty and schema-valid.

The pilot's record is in `pilot/`. The declared run ran in four shards at `b31ed819` (about 50
CPU-hours on 4-core cloud runners) and was merged into these artifacts. Regenerate from the
repository root, into an empty scratch directory outside the repository, on a clean tree whose
`HEAD` equals its pushed upstream:

```powershell
uv run --extra dev python -m tests.canonical.learner_assessment_longitudinal.regenerate --output <scratch> --jobs 4
```

Pass `--shard i/4` to run one shard, and `--merge <shard directories>` to join them. A stopped
run resumes from its checkpoints.

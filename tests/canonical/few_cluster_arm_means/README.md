# The clustered interval floor of the arm means (`few-cluster-arm-means`)

This study measures the two arm means, $E[Y^1]$ and $E[Y^0]$, of every point floor family and of in-sample `LTMLE` at every cluster count of a ladder that runs from the family's contrast floor past the default, so that a floor for the arm means can be set below the default or above it. On the ATE laws it also gates the estimated configurations' contrasts at `g_bounds="auto"` as the transfer check of the shipped contrast floors. It has no comparator.

| file | role |
| --- | --- |
| `tests/studies/few_cluster_arm_means.py` | The record, the fits, the arms, the primary phase and the declaration. |
| `tests/studies/few_cluster_arm_means_properties.py` | The property loop, the summary, the floors and the sizing. |
| `tests/studies/few_cluster_floor.py` | What the floor studies share: rows, the floor rule, the sizing. |
| `tests/studies/few_cluster_floor_pilot.py` | The pilot, on its own seed stream. |
| `tests/unit/test_few_cluster_arm_means_design.py` | The design test: every declared number recomputed, a mutation control per rule. |

## State of this directory

Registered. The declared run (artifacts committed in `de20af20a`) took 16 hours on 4 cores. It
sets the arm-mean entries of `POINT_ESTIMAND_FLOORS` and `LONGITUDINAL_ESTIMAND_FLOORS` for fold-evaluated `TMLE` (8), declared-mechanism `DRTMLE` (15)
and in-sample `LTMLE` (12); in-sample and stacked `TMLE` kept 10 in that run and now ship 15 from `few-cluster-point-estimands`. The
0.2.12 rerun reads no floor above the shipped one, and its 246 red cells are owned by
`X54-estimand-floor` in `docs/roadmap.md`. The row file is split into six whole-cell
parts. The pilot's tables stay here as the declaration's record. `pilot-source-cells.csv` copies
the `few-cluster-floor-tmle` cells the pilot's transfer checks read, from that study's record
before its X151 F1+F5 regeneration, so the design test reads the declared forecast as it was made.

## Run

The pilot has run. To refit it (it writes `pilot.csv.gz` and six `pilot-*.csv` tables here,
listed in `tests/studies/few_cluster_floor_pilot.py`), or, with `--resize`, to rewrite only
`pilot-sizing.csv` from the committed `pilot-summary.csv`:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m tests.studies.few_cluster_floor_pilot arm_means --jobs "$(nproc --all)"
```

Run a disposable smoke of the primary phase:

```bash
python -m tests.canonical.few_cluster_arm_means.regenerate --replicates 2 --output /tmp/few-cluster-arm-means-smoke
```

Run the declared study:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  python -m tests.canonical.few_cluster_arm_means.regenerate --output <empty scratch directory> --jobs "$(nproc --all)"
```

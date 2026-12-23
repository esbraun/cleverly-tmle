# The clustered interval floor of stacked cross-fitted TMLE (`few-cluster-floor-stacked`)

This study re-measures the clustered interval of stacked cross-fitted `TMLE` with the propensity bounds that ship (`g_bounds="auto"` for an estimated mechanism), after `few-cluster-floor-tmle` fitted every estimated mechanism with the exact-propensity bounds. It runs the known and estimated configurations, and the five-covariate ones on the informative unequal-size law, at every cluster count of its ladder, so that the family's floor can be set. It has no comparator.

| file | role |
| --- | --- |
| `tests/studies/few_cluster_floor_stacked.py` | The record, the fits, the arms, the primary phase and the declaration. |
| `tests/studies/few_cluster_floor_stacked_properties.py` | The property loop, the summary, the floors and the sizing. |
| `tests/studies/few_cluster_floor.py` | What the floor studies share: rows, the floor rule, the sizing. |
| `tests/studies/few_cluster_floor_pilot.py` | The pilot, on its own seed stream. |
| `tests/unit/test_few_cluster_floor_stacked_design.py` | The design test: every declared number recomputed, a mutation control per rule. |

## State of this directory

Registered. The declared run (artifacts committed in `7216f03ab`, resumed once from its
checkpoints) ran on 4 cores. Every count from 6 passes in every configuration, so
`CLUSTER_INTERVAL_FLOORS["tmle_stacked"]` is 6, for a declared mechanism and for an estimated one at
`g_bounds="auto"` or a fixed bound at least as wide as `(0.01, 0.99)`. The jackknife is admissible
from 10 clusters and ships as an option from there. Its 12 red cells, at 4 and 5 clusters, are owned
by `X54-cluster-floor` in `docs/roadmap.md`. That was the first run. The shipped floor was later
raised to 9, and the committed artifacts are a rerun at release 0.2.12 on the same draws: every
interval passes from 6 clusters, 44 property cells and one primary row are red, and the evidence
page reads them. The pilot's tables stay here as the declaration's record.

## Run

The pilot has run. To refit it (it writes `pilot.csv.gz` and six `pilot-*.csv` tables here,
listed in `tests/studies/few_cluster_floor_pilot.py`), or, with `--resize`, to rewrite only
`pilot-sizing.csv` from the committed `pilot-summary.csv`:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m tests.studies.few_cluster_floor_pilot stacked --jobs "$(nproc --all)"
```

Run a disposable smoke of the primary phase:

```bash
python -m tests.canonical.few_cluster_floor_stacked.regenerate --replicates 2 --output /tmp/few-cluster-floor-stacked-smoke
```

Run the declared study:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  python -m tests.canonical.few_cluster_floor_stacked.regenerate --output <empty scratch directory> --jobs "$(nproc --all)"
```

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

Declared after the pilot, not yet run. The pilot's tables are committed here (`pilot.csv.gz`,
the raw rows and the six `pilot-*.csv` tables), and the study module holds the R, predicted reds
and shortfalls they give. No run artifact is committed, so the record is not in `registered()`.
The declaration is owned by `X54-cluster-floor` in `docs/roadmap.md`.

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

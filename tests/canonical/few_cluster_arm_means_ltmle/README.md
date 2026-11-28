# The clustered interval floor of the cross-fitted LTMLE regimen means (`few-cluster-arm-means-cross-fitted-ltmle`)

This study measures the two static regimen means of cross-fitted `LTMLE`, `ey_regimen[always]` and `ey_regimen[never]`, at every cluster count of its ladder, on the law and fit of `few-cluster-floor-cross-fitted-ltmle`, so that their floor can be set below the longitudinal default of 20 or above it. It has no comparator.

| file | role |
| --- | --- |
| `tests/studies/few_cluster_arm_means_ltmle.py` | The record, the fits, the arms, the primary phase and the declaration. |
| `tests/studies/few_cluster_arm_means_ltmle_properties.py` | The property loop, the summary, the floors and the sizing. |
| `tests/studies/few_cluster_floor.py` | What the floor studies share: rows, the floor rule, the sizing. |
| `tests/studies/few_cluster_floor_pilot.py` | The pilot, on its own seed stream. |
| `tests/unit/test_few_cluster_arm_means_ltmle_design.py` | The design test: every declared number recomputed, a mutation control per rule. |

## State of this directory

Declared after the pilot, not yet run. The pilot's tables are committed here (`pilot.csv.gz`,
the raw rows and the six `pilot-*.csv` tables), and the study module holds the R, predicted reds
and shortfalls they give. No run artifact is committed, so the record is not in `registered()`.
Its red cells are owned by `X54-estimand-floor`, an item the registration adds to
`docs/roadmap.md`.

## Run

The pilot has run. To refit it (it writes `pilot.csv.gz` and six `pilot-*.csv` tables here,
listed in `tests/studies/few_cluster_floor_pilot.py`), or, with `--resize`, to rewrite only
`pilot-sizing.csv` from the committed `pilot-summary.csv`:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m tests.studies.few_cluster_floor_pilot arm_means_ltmle --jobs "$(nproc --all)"
```

Run a disposable smoke of the primary phase:

```bash
python -m tests.canonical.few_cluster_arm_means_ltmle.regenerate --replicates 2 --output /tmp/few-cluster-arm-means-cross-fitted-ltmle-smoke
```

Run the declared study:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  python -m tests.canonical.few_cluster_arm_means_ltmle.regenerate --output <empty scratch directory> --jobs "$(nproc --all)"
```

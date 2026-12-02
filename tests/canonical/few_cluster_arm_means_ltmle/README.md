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

Registered. The declared run (artifacts committed in `dd125708b`) took 1.2 hours on 4 cores.
Every count from 9 passes on both laws, so the cross-fitted `arm_mean_always_never` entry of `LONGITUDINAL_ESTIMAND_FLOORS` is 9.
Its 7 red cells, below 9, are owned by `X54-estimand-floor` in `docs/roadmap.md`. The pilot's
tables stay here as the declaration's record.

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

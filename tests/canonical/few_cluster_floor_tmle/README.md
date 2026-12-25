# The clustered interval floor of point TMLE and in-sample LTMLE (`few-cluster-floor-tmle`)

This study measures the clustered interval of point `TMLE`, `DRTMLE` and in-sample `LTMLE` at
every cluster count of a ladder below each family's current floor (4 to 10 clusters for point
fits, 4 to 20 for `LTMLE`, with 15, 20, 30 and 39 above), on an equal-size and an
informative unequal-size law. It sets each family's floor, and it compares the shipped
$t_{J-2}$ reference with Wang et al.'s inflated variance and the delete-one-cluster jackknife
(`cluster_variance="jackknife"`) on the same draws. It has no comparator.

| file | role |
| --- | --- |
| `tests/studies/few_cluster_floor_tmle.py` | The record, the fits, the arms and the primary phase. |
| `tests/studies/few_cluster_floor_tmle_properties.py` | The property loop, the summary, the floors and the part (c) readings. |
| `tests/studies/few_cluster_floor.py` | What both floor studies share: rows, the floor rule, the part (c) rule and decision, the sizing. |
| `tests/studies/few_cluster_floor_pilot.py` | The pilot, on its own seed stream. |
| `tests/unit/test_few_cluster_floor_design.py` | The design test: every declared number recomputed, a mutation control per rule. |

## State of this directory

Registered. The declared run (artifacts `d4fbd52e`) took 15.3 hours on 4 cores. The floors it
reads shipped first in `CLUSTER_INTERVAL_FLOORS` for the ATE: in-sample TMLE 6, fold-evaluated TMLE 8,
cross-fitted DR-TMLE with a declared mechanism 8 and in-sample LTMLE 6 (for the always-treat
versus never-treat contrast). Every other estimate keeps the default floor of its kind. The
stacked family kept 10. `few-cluster-point-estimands` later raised the in-sample and DR-TMLE floors to 9. In the first run the d5 IID
control was red at 10 clusters, a study defect (the exact-propensity bounds on a fitted mechanism), so
`few-cluster-floor-stacked` re-measures the family. The property differential reads the committed rows.
The committed record is the rerun with the variance of clustered arm estimates. It reads 5 for in-sample
and stacked TMLE, 7 for fold-evaluated TMLE, 8 for DR-TMLE and 6 for in-sample LTMLE, each at or below
the shipped floor. `X54-cluster-floor` holds every red cell: each lies below its shipped floor or is a
part (c) comparison.
`regenerate.py` holds the declaration: the gates,
the floor rule, the part (c) decision, the measured budget and the red-cell readings, owned by
`X54-cluster-floor` in `docs/roadmap.md`.

## Run

The pilot has run. To refit it (it writes `pilot.csv.gz` and six `pilot-*.csv` tables here,
listed in `tests/studies/few_cluster_floor_pilot.py`), or, with `--resize`, to rewrite only
`pilot-sizing.csv` from the committed `pilot-summary.csv`:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m tests.studies.few_cluster_floor_pilot tmle --jobs "$(nproc --all)"
```

Run a disposable smoke of the primary phase:

```bash
python -m tests.canonical.few_cluster_floor_tmle.regenerate --replicates 2 --output /tmp/few-cluster-floor-tmle-smoke
```

Run the declared study:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  python -m tests.canonical.few_cluster_floor_tmle.regenerate --output <empty scratch directory> --jobs "$(nproc --all)"
```

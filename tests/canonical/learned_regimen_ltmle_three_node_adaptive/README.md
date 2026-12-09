# Learned three-node regimens with adaptive nuisances

This directory holds the gated repeated-sampling study of the adaptive arm of X11 part (b2)(1).
The subject, the law, the estimand and the truth harness are those of
`learned-regimen-ltmle-three-node` (`tests/studies/_learned_regimen_k3_law.py`). Every nuisance is
learned by a spline sieve whose basis is read off the data: `SieveLogistic` for the node-3
outcome, treatment and censoring models, and `SieveRegression` for the node-1 and node-2
regressions. Each row reports `weight_log_rmse_1` to `_3`, the fit's own error in the cumulative
probability of following its rules and staying observed, as information.

The cells, counts and seeds are in `tests/studies/learned_regimen_ltmle_three_node_adaptive.py`
and `tests/studies/learned_regimen_ltmle_three_node_adaptive_properties.py`, and
`tests/unit/test_learned_regimen_three_node_adaptive_design.py` recomputes every count from the
pinned pilot readings. The design record is cleverly-beta-plans `rows/X11/plan-b2.md`, section
5b, with its study design review `rows/X11/study-review-b2-adaptive.md`.

| cell | draws |
| --- | --- |
| primary `adaptive_three_node` | 1,200 |
| `interval_calibration` (positive, SE x 0.80 control, one-bound-unit noise control) | 8,400 |

Every cell is at n = 3,200 with ten folds: 9,600 fits.

## The support row

The study joins row `G47.three_node` (`SUPPORT_ROWS` in the study module) if every declared verdict passes.
A low-side calibration red with no defect found withdraws `wald` from G47.three_node, which keeps `point`.

## Run

A declared run takes `--output`, `--jobs` and `--fresh` only, with one thread per numerical
library, `cleverly` imported from the tree's `src`, a clean tree and `HEAD` equal to its
upstream:

```bash
export PYTHONPATH=$PWD/src:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -u -m tests.canonical.learned_regimen_ltmle_three_node_adaptive.regenerate \
    --replicates 2 --jobs 4 --allow-failures --output /tmp/k3a-smoke --property-harness-check 2
mkdir /tmp/k3a-out   # empty, outside the repository
python -u -m tests.canonical.learned_regimen_ltmle_three_node_adaptive.regenerate --jobs 4 --output /tmp/k3a-out
```

The pilot ran about 5.3 CPU-seconds per fit, harness included, so the run is about 14 CPU-hours.

# Learned three-node regimens

This directory holds the gated repeated-sampling study of X11 part (b2)(1). The subject is
`LTMLE(LearnedRegimen(), n_folds=10)` on a censored three-node panel with a binary treatment at
each node and an end-of-study binary outcome. Each training fold `v` learns the rule sequence
`d_nv = (d_nv1, d_nv2, d_nv3)` by backward plug-in Q-learning stratified by the arms before each
node, and each validation row is evaluated under its own fold's sequence. The fit reports
`ey_regimen[learned regimen]`, whose target is the data-adaptive
`psi~_0n = sum_v (n_v / n) Psi_{d_nv}(P_0)`.

The law, the learners, the truth and the harness are in `tests/studies/_learned_regimen_k3_law.py`.
The cells, counts and seeds are in `tests/studies/learned_regimen_ltmle_three_node.py` and
`tests/studies/learned_regimen_ltmle_three_node_properties.py`, and
`tests/unit/test_learned_regimen_three_node_design.py` recomputes every count from the pinned
pilot readings. The design record is cleverly-beta-plans `rows/X11/plan-b2.md`, section 5, with
its two study design reviews.

| cell | draws |
| --- | --- |
| primary `three_node` | 1,200 |
| `interval_calibration` (positive, SE x 0.80 control, one-bound-unit noise control) | 7,200 |
| `conservative_coverage` (`squared_w1_three_node`, positive and SE x 0.80 control) | 4,800 |
| `targeting_necessity` (`three_node` and `squared_w1_three_node`) | 1,200 each |
| `fold_locality` (fold-local fit and validation-row control) | 1,200 (2,400 fits) |

Every cell is at n = 3,200 with ten folds: 18,000 fits.

## The support row

Row `G47.three_node` (`SUPPORT_ROWS` in `tests/studies/learned_regimen_ltmle_three_node.py`) keys
the regimen kind `learned`, cross-fitted, censoring, three binary nodes and every option at its
default, and licenses `point` and `wald`. It was declared before the run and added because every
declared verdict passed.

## Run

A declared run takes `--output`, `--jobs` and `--fresh` only, with one thread per numerical
library, `cleverly` imported from the tree's `src`, a clean tree and `HEAD` equal to its
upstream:

```bash
export PYTHONPATH=$PWD/src:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -u -m tests.canonical.learned_regimen_ltmle_three_node.regenerate \
    --replicates 2 --jobs 4 --allow-failures --output /tmp/k3-smoke --property-harness-check 2
mkdir /tmp/k3-out   # empty, outside the repository
python -u -m tests.canonical.learned_regimen_ltmle_three_node.regenerate --jobs 4 --output /tmp/k3-out
```

The committed run took about 4.3 CPU-seconds per fit on 4 cores, about 21 CPU-hours. It resumed
once from its checkpoints after a machine restart, so `run.log` records the wall time of the
resumed leg only.

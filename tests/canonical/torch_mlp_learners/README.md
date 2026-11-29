# Cross-fitted TMLE with PyTorch perceptrons (`torch-mlp-learners`)

This directory will hold the gated study `torch-mlp-learners` (X94 part (a), S-a):
`TMLE(n_folds=5, q_bounds=(-5, 6.5))` with `TorchMLPRegressor()` and `TorchMLPClassifier()` at
their defaults, at n = 2,000 on the law of `tests/studies/_torch_mlp_law.py`. It has no
comparator: every cell is read against the exact truth 0.5.

| part | declaration |
| --- | --- |
| record and primary | `tests/studies/torch_mlp_learners.py`: the `mlp` arm on the complete law, 1,200 draws, under the primary gates |
| properties | `tests/studies/torch_mlp_learners_properties.py`: the `mlp` calibration rows on both laws with their shrunken-SE and noise controls, 2,800 draws per law; the gated main-terms controls; the `oracle` precondition, 4,800 draws per law |
| pilot | `tests/studies/torch_mlp_learners_pilot.py` and its committed summary |
| design test | `tests/unit/test_torch_mlp_learners_design.py` |

## State of this directory

Declared, not run and not registered. The record is not in `registered()`, and no run has written
into this directory. The reading declared before the run is `oracle_precondition`, then
`red_cell_readings` and `primary_reading`, in `tests/studies/torch_mlp_learners_properties.py`.

## Running

The run needs the `torch` extra and every BLAS thread variable at 1.

Run a disposable smoke of the primary phase through the shared driver (it skips the properties):

    python -m tests.canonical.torch_mlp_learners.regenerate --replicates 2 \
        --output <empty scratch dir> --jobs 1

Run the declared study (the primary, then the properties; resumable):

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    python -m tests.canonical.torch_mlp_learners.regenerate --output <empty scratch dir> \
        --jobs <cores>

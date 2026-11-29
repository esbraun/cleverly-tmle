# Cross-fitted hazard LTMLE with a PyTorch hazard network (`torch-hazard-network`)

This directory will hold the gated study `torch-hazard-network` (X94 part (b), S-b):
`LTMLE(survival_model="hazard", targeting="one_step", n_folds=5)` with `HazardNetwork()` for the
hazards and `TorchMLPClassifier()` for the treatment and the censoring, at their defaults, at
n = 2,000 on the two-cause competing-risks law of `tests/studies/_torch_hazard_network_law.py`
at four nodes. It has no comparator: every cell is read against the exact truths.

| part | declaration |
| --- | --- |
| record and primary | `tests/studies/torch_hazard_network.py`: the `network` arm, the cause-1 risk difference at `t = 4`, 2,400 draws, under the primary gates |
| properties | `tests/studies/torch_hazard_network_properties.py`: the six `network` calibration rows with their shrunken-SE and noise controls, 2,800 draws; the main-terms controls on the same draws, gated where predicted; the reported Super Learner comparison on the first 200 draws; the `oracle` precondition, 6,400 draws on its own seeds |
| pilot | `tests/studies/torch_hazard_network_pilot.py` and its committed summaries and diagnosis |
| design test | `tests/unit/test_torch_hazard_network_design.py` |

## State of this directory

Declared, not run and not registered. The record is not in `registered()`, and no run has written
into this directory. The reading declared before the run is `oracle_precondition`, then
`red_cell_readings` and `primary_reading`, in `tests/studies/torch_hazard_network_properties.py`.

## Running

The run needs the `torch` extra and every BLAS thread variable at 1.

Run a disposable smoke of the primary phase through the shared driver (it skips the properties):

    python -m tests.canonical.torch_hazard_network.regenerate --replicates 2 \
        --output <empty scratch dir> --jobs 1

Run the declared study (the primary, then the properties; resumable):

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    python -m tests.canonical.torch_hazard_network.regenerate --output <empty scratch dir> \
        --jobs <cores>

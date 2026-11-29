# The augmented two-phase TMLE at n = 1,000

This directory will hold the reporting-only record `two-phase-tmle-small` (X7 study S1): the
laws and the four gated arms of `two-phase-tmle` at a cohort of n = 1,000, 1,200 draws per
family, on its own seeds. It declares no property cell and adds no support row. It is declared
and not yet run or registered; the record is `tests/studies/two_phase_tmle_small.py`.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m tests.canonical.two_phase_tmle_small.regenerate --output <empty scratch dir>

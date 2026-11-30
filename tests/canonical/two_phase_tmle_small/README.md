# The augmented two-phase TMLE at n = 1,000

This directory holds the reporting-only record `two-phase-tmle-small` (X7 study S1): the
laws and the four gated arms of `two-phase-tmle` at a cohort of n = 1,000, 1,200 draws per
family, on its own seeds. It declares no property cell, adds no support row and names no
comparator: the `txshift` comparison is its own pairing study (X7 study S3). It is registered,
its 8 primary rows pass, and
`docs/technical-reference/method-evidence/two-phase-tmle-small.md` publishes it; the record is `tests/studies/two_phase_tmle_small.py`.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    python -m tests.canonical.two_phase_tmle_small.regenerate --output <empty scratch dir>

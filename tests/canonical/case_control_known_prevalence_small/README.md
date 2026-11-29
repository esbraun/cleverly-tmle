# The case-control TMLE with a known prevalence at 500 cases

This directory will hold the reporting-only record `case-control-known-prevalence-small` (X7
study S2): the law, the three designs and the primary arm of `case-control-known-prevalence` at
500 cases, 1,200 samples per design, on its own seeds. It declares no property cell and adds no
support row. It is declared and not yet run or registered; the record is
`tests/studies/case_control_known_prevalence_small.py`.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    python -m tests.canonical.case_control_known_prevalence_small.regenerate --output <empty scratch dir>

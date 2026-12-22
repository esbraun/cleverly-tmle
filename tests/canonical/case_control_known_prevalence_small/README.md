# The case-control TMLE with a known prevalence at 500 cases

This directory holds the reporting-only record `case-control-known-prevalence-small` (X7
study S2): the law, the three designs and the primary arm of `case-control-known-prevalence` at
500 cases, 1,200 samples per design, on its own seeds. It declares no property cell and adds no
support row. Eleven of 12 primary checks passed. The matched log risk ratio failed the
SE-ratio screen because its 99% upper confidence bound was 1.2149, above 1.20 (`X151-F5`).

**Rerun pending.** See the [study report](../../../docs/technical-reference/method-evidence/case-control-known-prevalence-small.md)
for the recorded results and `tests/studies/case_control_known_prevalence_small.py` for the declaration.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    python -m tests.canonical.case_control_known_prevalence_small.regenerate --output <empty scratch dir>

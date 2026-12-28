# The case-control TMLE with a known prevalence

The registered study `case-control-known-prevalence` (X7 study S2) uses the `reporting`
policy. In the 0.2.12 rerun all 12 primary checks and 49 of 52 gated property cells passed. Eight diagnostics
have no verdict. In design I the untreated mean at one and three controls per case and
the log risk ratio at one failed calibration on the high side (an accepted limit under X315).
Neither design measured the odds ratio interval.

The [study report](../../../docs/technical-reference/method-evidence/case-control-known-prevalence.md)
describes the recorded results and support limits. The design, sizing rule and original
decision rule are in `tests/studies/case_control_known_prevalence.py`. The law and exact-law
constants are in `tests/studies/_case_control_known_prevalence_law.py`.

| part | declaration |
| --- | --- |
| law | a logistic population with prevalence 0.10 and outcome coefficients 1.2, 1.2, 0.6 on `A`, `W1`, `W2`; `M` a three-level band of `W1` |
| designs | design I at 1 and 3 controls per case, design II at 2 controls matched on `M`; 2,000 cases |
| targets | `ey1`, `ey0`, `ate`, `rr` (log scale) |
| primary | 1,200 samples per design: bias leg, coverage floor 0.90, SE sanity [0.8, 1.2] |
| `interval_calibration` | twelve gated cells with the shrunken-SE (0.70) and noise controls; the i.i.d.-row arm as an inflated-SE control on `ey1` and `ey0` of design I; design II at its own weights read as independent rows, reported on every target; count sized at target from the pilot, at most 6,000; a departure confirmed on the 2,000-draw pilot (Bonferroni over 24 legs) is diagnosed before the declaration |
| `design_bias` | the unweighted arm of design I; design II weighted as design I, on all four targets |
| comparator | none |

## Running

Stage 1, the sizing pilot: 2,000 samples per design, unconditionally (the declared 400 and their
one extension on the same stream). Set every thread variable to 1:

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    python -m tests.studies.case_control_known_prevalence_pilot --raw <scratch>/pilot \
        --design <design_i_j1 | design_i_j3 | design_ii_j2> --jobs <cores>
    python -m tests.studies.case_control_known_prevalence_pilot --raw <scratch>/pilot --summarize

Stage 2, the declared run:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    python -m tests.canonical.case_control_known_prevalence.regenerate --output <empty scratch dir>

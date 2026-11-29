# The case-control TMLE with a known prevalence

This directory will hold the gated study `case-control-known-prevalence` (X7 study S2). It is
declared and not yet run or registered. The design, the sizing rule and the reading declared in
advance are in `tests/studies/case_control_known_prevalence.py`; the law and the exact-law
constants are in `tests/studies/_case_control_known_prevalence_law.py`.

| part | declaration |
| --- | --- |
| law | a logistic population with prevalence 0.10; `M` a three-level band of `W1` |
| designs | design I at 1 and 3 controls per case, design II at 2 controls matched on `M`; 2,000 cases |
| targets | `ey1`, `ey0`, `ate`, `rr` (log scale) |
| primary | 1,200 samples per design: bias leg, coverage floor 0.90, SE sanity [0.8, 1.2] |
| `interval_calibration` | twelve gated cells with the shrunken-SE (0.70) and noise controls; the i.i.d.-row arm as an inflated-SE control on `ey1` and `ey0` of design I; count sized at target from the pilot, at most 6,000 |
| `design_bias` | the unweighted arm of design I; design II weighted as design I where its bias is powered |
| comparator | none |

## Running

Stage 1, the sizing pilot (400 samples per design):

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m tests.studies.case_control_known_prevalence_pilot --raw <scratch>/pilot \
        --design <design_i_j1 | design_i_j3 | design_ii_j2> --jobs <cores>
    python -m tests.studies.case_control_known_prevalence_pilot --raw <scratch>/pilot --summarize

Stage 2, the declared run:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m tests.canonical.case_control_known_prevalence.regenerate --output <empty scratch dir>

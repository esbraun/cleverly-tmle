# The augmented two-phase TMLE

This directory will hold the gated study `two-phase-tmle` (X7 study S1). It is declared and not
yet run or registered. The design, the sizing rule and the reading declared in advance are in
`tests/studies/two_phase_tmle.py`; the laws and the exact-law constants are in
`tests/studies/_two_phase_tmle_law.py`.

| part | declaration |
| --- | --- |
| laws | a shift family (Hejazi et al. 2021's covariates, normal dose and logistic outcome; cases oversampled to a phase-two share of 0.30) and a case-cohort family (prevalence 0.15, every case sampled, controls at a mean rate of 0.25), cohort n = 4,000 |
| targets | the mean under an additive shift of +0.5; the ATE |
| arms | the augmented TMLE with the sampling probability declared, fitted by a logistic regression, or fitted by a regularized booster; the reweighted TMLE (pass 1 alone) in the same three routes; the complete-case TMLE |
| primary | 1,200 draws per family, the augmented arms and the declared reweighted arm: bias leg, coverage floor 0.90, SE sanity [0.8, 1.2] |
| `interval_calibration` | the eight gated cells with the shrunken-SE (0.70) and noise controls; the parametric reweighted arm as an inflated-SE control on the shift family; count sized at target from the pilot, at most 6,000 |
| `design_bias` | the complete-case arm of each family, a bias control |
| comparator | `txshift` on the shift family, pending (study S3) |

## Running

Stage 1, the sizing pilot (400 draws per family, splittable by range):

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m tests.studies.two_phase_tmle_pilot --raw <scratch>/pilot --family shift \
        --jobs <cores> --first <r0> --last <r1>
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m tests.studies.two_phase_tmle_pilot --raw <scratch>/pilot --family case_cohort \
        --jobs <cores>
    python -m tests.studies.two_phase_tmle_pilot --raw <scratch>/pilot --summarize

The summary writes `tests/studies/two_phase_tmle_pilot.csv`. The design test then names the
calibration count and the booster controls, which are set before stage 2.

Stage 2, the declared run (primaries, then the property families; resumable):

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m tests.canonical.two_phase_tmle.regenerate --output <empty scratch dir>

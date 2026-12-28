# The augmented two-phase TMLE

This directory holds the gated study `two-phase-tmle` (X7 study S1). It is registered: the
declared run is committed here, every primary row and property cell passes except three case-cohort
calibration cells whose intervals are slightly too wide (an accepted limit under X315), and the study backs
the support rows `T-two-phase-tmle`;
`docs/technical-reference/method-evidence/two-phase-tmle.md` publishes it. The design, the sizing rule and the reading declared in advance are in
`tests/studies/two_phase_tmle.py`; the laws and the exact-law constants are in
`tests/studies/_two_phase_tmle_law.py`.

| part | declaration |
| --- | --- |
| laws | a shift family (Hejazi et al. 2021's covariates, normal dose and logistic outcome; cases oversampled to a phase-two share of 0.30) and a case-cohort family (prevalence 0.15, every case sampled, controls at a mean rate of 0.25), cohort n = 4,000 |
| targets | the mean under an additive shift of +0.5; the ATE |
| arms | the augmented TMLE with the sampling probability declared, fitted by a logistic regression, or fitted by a regularized booster; the reweighted TMLE (pass 1 alone) in the same three routes; the complete-case TMLE |
| primary | 1,200 draws per family, the augmented arms and the declared reweighted arm: bias leg, coverage floor 0.90, SE sanity [0.8, 1.2] |
| `interval_calibration` | the eight gated cells with the shrunken-SE (0.70) and noise controls; the parametric reweighted arm as an inflated-SE control on the shift family; count sized at target from the pilot, at most 6,000; a departure confirmed on the 2,000-draw pilot (Bonferroni over 16 legs) is diagnosed before the declaration |
| `design_bias` | the complete-case arm of each family, a bias control |
| harness | per fit: `pi_min`, and on the augmented arms the tilt's `bound_share`, `sampled_at_bound` (sampled rows at the bound), `tilt_steps` and `tilt_score` (its largest score over its tolerance); on the fitted-route arms (parametric and booster), the sampling fit's error against the law's `pi`: `pi_rmse`, `pi_ratio_min` and `pi_ratio_max`, reported and ungated |
| support rows | four: one per family and sampling route, declared or fitted, with no learner class named (X129); the fitted row lists the parametric and booster cells. The booster arm exercises the estimator with an adaptive learner and certifies no learner class or settings |
| comparator | `txshift` 0.3.8 on the shift family, pending: its own pairing study (S3) at n = 1,000 with GLM nuisances. `tests/canonical/txshift/` holds the declared image and runner, placeholders until S3 |

## Running

Stage 1, the sizing pilot: 2,000 draws per family, unconditionally (the declared 400 and their
one extension on the same stream), splittable by range. Set every thread variable to 1:

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    python -m tests.studies.two_phase_tmle_pilot --raw <scratch>/pilot --family shift \
        --jobs <cores> --first <r0> --last <r1>
    python -m tests.studies.two_phase_tmle_pilot --raw <scratch>/pilot --family case_cohort \
        --jobs <cores>
    python -m tests.studies.two_phase_tmle_pilot --raw <scratch>/pilot --summarize

The summary writes `tests/studies/two_phase_tmle_pilot.csv`. The design test then names the
calibration count and the booster controls, which are set before stage 2, and fails on a
confirmed departure, a confirmed bias-leg shortfall or an arm whose failure rate reaches the
bound; each of those is diagnosed before the declaration.

Stage 2, the declared run (primaries, then the property families; resumable):

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    python -m tests.canonical.two_phase_tmle.regenerate --output <empty scratch dir>

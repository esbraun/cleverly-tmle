# Censored PIT of continuous-time survival curves

This directory holds a repeated-sampling study of the censored PIT that
`result.diagnostics.nuisance_models().calibration` prints about a `ContinuousSurvivalTMLE` fit's
all-cause survival curve and censoring curve. It validates the test, not any learner.

Every fit is ten-fold cross-fitted at `n = 2000` with `CoxHazard("main")` hazard and censoring
models and a main-terms logistic treatment model. The correct laws C, Cc (a competing cause) and
Ch (heavy censoring) measure the test's size on the fitted curves (F1 to F3) and on the true
curves (O1 to O3). The wrong laws measure its power against a covariate effect that changes sign
over time in the event hazard (D1, D4) or in the censoring hazard (D3, D6), and read the omitted
interaction the global test is expected to miss (D2, D5). M1 drops the censored rows' spreading
and must reject. `gates.csv` holds each reading's count, rate, Wilson interval and verdict. The
primary phase is the risk difference at `t80` of law C on 1,000 fits, a sanity row that no
verdict reads.

No canonical implementation is compared. No maintained package computes a censored PIT Wald test.
`equivalence.csv` is empty and schema-valid.

Regenerate from the repository root, into an empty scratch directory outside the repository:

```powershell
uv run --extra dev python -m tests.canonical.survival_calibration_continuous.regenerate --output <scratch>
```

The declarations are in `tests/studies/survival_calibration_continuous.py` and
`tests/studies/survival_calibration_continuous_properties.py`. The X131 plan (rev 8) fixed them
before the run; the committed run is the second rerun, on the windowed fits (`8e4cda89`). The
reader-facing scope, measurements and limitations are in
[`docs/technical-reference/method-evidence/survival-calibration-continuous.md`](../../../docs/technical-reference/method-evidence/survival-calibration-continuous.md).

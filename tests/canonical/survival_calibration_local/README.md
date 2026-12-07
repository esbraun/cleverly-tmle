# Local calibration of continuous-time survival curves

This directory holds a repeated-sampling study of the local calibration test that
`cleverly.survival.diagnostics.local_calibration(result)` prints about a `ContinuousSurvivalTMLE`
fit's all-cause survival curve and censoring curve. It validates the test, not any learner.

Every fit is ten-fold cross-fitted at `n = 2000` with `CoxHazard("main")` hazard and censoring
models and a main-terms logistic treatment model, and each fit is read by the shipped path with
the default regressor and by the global censored PIT. The correct laws C, Cc (a competing cause)
and Ch (heavy censoring) measure the test's size on the fitted curves (F1 to F3) and on the true
curves (O1 to O3). The interaction laws measure its power against an omitted interaction between
covariates in the event hazard (D1, D2) or in the censoring hazard (D3, D4). D5 to D7 and L1
(law C at `n = 8000`) are readings. M1 fits the regression on the rows it tests and must reject;
M2 reads D1's fits with the covariates' rows permuted and must not. `gates.csv` holds each
reading's count, rate, Wilson interval and verdict. The primary phase is the risk difference at
`t80` of law C on 1,000 fits, a sanity row that no verdict reads.

No canonical implementation is compared. No maintained package computes a censored local
calibration test. `equivalence.csv` is empty and schema-valid.

Regenerate from the repository root, into an empty scratch directory outside the repository:

```powershell
uv run --extra dev python -m tests.canonical.survival_calibration_local.regenerate --output <scratch>
```

The declarations are in `tests/studies/survival_calibration_local.py` and
`tests/studies/survival_calibration_local_properties.py`. The X131 plan-B (rev 4) and pilot P0
fixed them before the run; the committed run is the rerun on the windowed fits (`ef741538`). The
reader-facing scope, measurements and limitations are in
[`docs/technical-reference/method-evidence/survival-calibration-local.md`](../../../docs/technical-reference/method-evidence/survival-calibration-local.md).

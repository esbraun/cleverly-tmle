# Path calibration of longitudinal hazards

This directory holds a repeated-sampling study of the path calibration readings that
`cleverly.survival.diagnostics.censored_pit(result)` and `local_calibration(result)` print about a
longitudinal or continuous-time longitudinal fit's event, censoring and visit hazards. It
validates the readings, not any learner.

The longitudinal cells fit `LTMLE` with a hazard model (laws LD and LT), `SurvivalCTMLE` (LT1) or
iterated-mean `LTMLE` (LDe) with main-terms logistic learners. The continuous-time cells fit
`ContinuousLongitudinalTMLE` with `CoxHazard("main")` for every intensity on the registered
continuous-time law (CT). All are ten-fold cross-fitted at `n = 2000` unless the cell says
otherwise.

- LF1, LF5 to LF7 and CF1 measure the readings' size on the fitted hazards.
- LO1, CO1, CO2 and LC measure it on the true hazards.
- LF2 to LF4 and CF2 to CF5 measure power against an omitted covariate, a quadratic term or a
  change of effect over time.
- M1 to M3 are mutations that must reject.
- M4 restricts or permutes the per-step regressor and must not reject.
- L1LD and L1CT are readings at `n = 8000`.

`gates.csv` holds each reading's count, rate, Wilson interval and verdict. The primary phase is
the risk by node six under the regimen that always treats, on 1,000 fits of law LD: a sanity row
that no verdict reads.

No canonical implementation is compared. No maintained package computes these readings.
`equivalence.csv` is empty and schema-valid.

Regenerate from the repository root into an empty scratch directory outside the repository:

```powershell
uv run --extra dev python -m tests.canonical.longitudinal_calibration.regenerate --output <scratch>
```

The declared run took three shards and a merge (`--shard K/3`, then `--merge`). Its declaration is
in `tests/studies/longitudinal_calibration.py` and
`tests/studies/longitudinal_calibration_properties.py`. The X131 plan-C (rev 4), the study design
review and pilot P0 fixed it before the run. The first declared run was at `b07f56f7`. X171-F7 then changed the `ContinuousLongitudinalTMLE`
window (baseline previous treatment 0.5 and a `1{k=0}` column), which moves every fitted CT cell.
The committed run is the full rerun at `041cd884`, which pins the window and a plain-likelihood
`LogisticRegression` mechanism; a design review chose the full rerun over a pilot.

The reader-facing scope, measurements and limitations are in
[`docs/technical-reference/method-evidence/longitudinal-calibration.md`](../../../docs/technical-reference/method-evidence/longitudinal-calibration.md).

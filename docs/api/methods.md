# Estimation methods

Use a method object to configure nuisance learning, cross-fitting, targeting, inference, and
runtime behavior. Pass the configured object to `IdentifiedEffect.estimate()`.

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.EstimationMethod
   cleverly.TMLEMethod
   cleverly.EPMethod
   cleverly.AdaptiveIPTWMethod
   cleverly.AdaptiveTMLEMethod
   cleverly.WorkingBasis
   cleverly.CollaborativeTMLEMethod
   cleverly.DRTMLEMethod
   cleverly.SDRMethod
   cleverly.IPSIMethod
   cleverly.GComputationMethod
   cleverly.IPWMethod
   cleverly.ParametricGFormulaMethod
   cleverly.RieszTMLEMethod
   cleverly.RieszTargeting
   cleverly.ModelSpec
   cleverly.CrossFitting
   cleverly.SplitPlan
   cleverly.Targeting
   cleverly.Inference
   cleverly.Runtime
   cleverly.MethodAvailability
   cleverly.MethodAvailabilities
```

## Riesz-representer TMLE

`RieszTMLEMethod` (`method="riesz_tmle"`) targets each stage of a nested linear functional with a
Riesz representer, the weight that turns a residual into the functional's correction. The
representer is learned without a treatment model (`DirectRiesz`, the default), built from the
fitted mechanisms (`AnalyticRepresenter`), or supplied (`ProvidedRepresenter`, whose fit is not
built yet and refuses). A custom linear
functional is a `NestedFunctional` of `FunctionalStage` objects, stored innermost first.
`effect.available_methods()` says which questions the method fits and why it refuses the rest.

For the correction step, pass [`RieszTargeting`](../user-guide/settings.md#riesz-tmle)
to `RieszTMLEMethod`. Passing `Targeting` raises `MethodConfigurationError` at construction.

A point fit returns a `RieszResult`, the point-treatment result with one `RieszStageFit` per
member and stage: the representer at the observed and the intervention state, the regression
before and after the fluctuation, and the solver's record. A fit over several time points returns
the longitudinal result, and each regimen's fit there holds one `RieszStageFit` per node in
`stages`, innermost first. Each stage's `components` holds its factors as `Component` records:
on an analytic fit the treatment, observation and censoring factors, whose product is the
representer, and on a direct fit the one learned factor.
[Riesz-representer TMLE](../technical-reference/riesz-tmle.md) states the estimator.

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.riesz.AnalyticRepresenter
   cleverly.riesz.DirectRiesz
   cleverly.riesz.ProvidedRepresenter
   cleverly.riesz.NestedFunctional
   cleverly.riesz.FunctionalStage
   cleverly.riesz.Evaluation
   cleverly.riesz.StageRows
   cleverly.riesz.RieszResult
   cleverly.riesz.RieszStageFit
   cleverly.riesz.Component
```

## Longitudinal estimator classes

A study fit on a longitudinal design builds one of these classes from its method object. You can
also construct one directly with the regimens and learners and call `fit()` on a wide frame with
the column roles, as the [longitudinal guide](../user-guide/longitudinal.md) does.

| method object | class it builds |
| --- | --- |
| `TMLEMethod` | `LTMLE` |
| `SDRMethod` | `SDR` |
| `IPSIMethod` | `IPSI` |
| `GComputationMethod` | `SequentialGComputation` |
| `IPWMethod` | `SequentialIPW` |
| `ParametricGFormulaMethod` | `ParametricGFormula` |
| `CollaborativeTMLEMethod` on a time-to-event design | `SurvivalCTMLE` |

`StructuralNestedMean` has no method object, so you construct it directly or call `snmm()`. Its
`fit()` and `snmm()` return a `StructuralNestedMeanResult`, whose `check_model()` returns a
`StructuralModelCheck`. `BlipProjection` has no method object either: construct it directly or
call `blip_projection()`, and both return a `BlipProjectionResult`.

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.longitudinal.LTMLE
   cleverly.longitudinal.SDR
   cleverly.longitudinal.IPSI
   cleverly.longitudinal.SequentialGComputation
   cleverly.longitudinal.SequentialIPW
   cleverly.longitudinal.ParametricGFormula
   cleverly.longitudinal.SurvivalCTMLE
   cleverly.longitudinal.SurvivalSelection
   cleverly.longitudinal.StructuralNestedMean
   cleverly.longitudinal.StructuralNestedMeanResult
   cleverly.longitudinal.StructuralModelCheck
   cleverly.longitudinal.snmm
   cleverly.longitudinal.BlipProjection
   cleverly.longitudinal.BlipProjectionResult
   cleverly.longitudinal.blip_projection
```

## Continuous-time survival

On `TimeToEvent(grid="continuous")`, `TMLEMethod` builds `ContinuousSurvivalTMLE`, the one-step
TMLE of each cause's risk under each arm with no time grid. You can also construct it directly
with the target times and call `fit()` on one row per unit. Its result is a
`ContinuousSurvivalResult`, whose `record` is a `ContinuousSurvivalRecord`. `CoxHazard` is the
hazard learner of its default libraries. `censored_pit(result)` checks the fitted all-cause
survival and censoring curves against the observed times and returns a dict of one `CensoredPIT`
per curve, keyed `"survival"` and `"censoring"`;
`result.diagnostics.nuisance_models()` holds those readings and a `RiskCalibration` table of
predicted against observed risk at each target time and cause. `local_calibration(result)`
tests the same curves given the arm and the baseline covariates and returns a dict of one
`LocalCalibration` per curve. On a longitudinal or continuous-time longitudinal fit both read
the fitted hazards along each unit's observed path, one reading per clock
([calibration of the fitted hazards](../technical-reference/longitudinal-tmle.md#calibration-of-the-fitted-hazards)).

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.survival.ContinuousSurvivalTMLE
   cleverly.survival.ContinuousSurvivalResult
   cleverly.survival.ContinuousSurvivalRecord
   cleverly.survival.CoxHazard
   cleverly.survival.CensoredPIT
   cleverly.survival.RiskCalibration
   cleverly.survival.LocalCalibration
   cleverly.survival.diagnostics.censored_pit
   cleverly.survival.diagnostics.local_calibration
   cleverly.survival.diagnostics.default_regressor
```

## Continuous-time longitudinal

`ContinuousLongitudinalTMLE` estimates each cause's risk at declared times under a
treatment regime when the treatment and the covariates change at visits that fall at irregular
times. It reads one row per interval between visits, through `fit()` or a
`ContinuousLongitudinalData` container, and returns a `ContinuousLongitudinalResult`, whose
`record` is a `ContinuousLongitudinalRecord`. The
[technical reference](../technical-reference/continuous-time-longitudinal.md) states the estimand,
the restrictions and what is refused.

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.survival.ContinuousLongitudinalTMLE
   cleverly.survival.ContinuousLongitudinalData
   cleverly.survival.ContinuousLongitudinalResult
   cleverly.survival.ContinuousLongitudinalRecord
```

Check `available_methods()` for gaps in theory and read the [cautions](../user-guide/reading-output.md#cautions) after fitting.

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
   cleverly.CollaborativeTMLEMethod
   cleverly.DRTMLEMethod
   cleverly.SDRMethod
   cleverly.IPSIMethod
   cleverly.GComputationMethod
   cleverly.IPWMethod
   cleverly.ParametricGFormulaMethod
   cleverly.ModelSpec
   cleverly.CrossFitting
   cleverly.SplitPlan
   cleverly.Targeting
   cleverly.Inference
   cleverly.Runtime
   cleverly.MethodAvailability
   cleverly.MethodAvailabilities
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
hazard learner of its default libraries.

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.survival.ContinuousSurvivalTMLE
   cleverly.survival.ContinuousSurvivalResult
   cleverly.survival.ContinuousSurvivalRecord
   cleverly.survival.CoxHazard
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

# Sensitivity and validation

For a risk ratio of two fixed treatment levels, the E-value uses the reported
limit nearest 1 when the interval excludes 1. Marginal bounds and targeted
missingness analyses use the [interval rule](../technical-reference/inference.md#risk-ratios-of-static-arms)
at their own estimates. Omitted-variable bounds require a linear target.

Use these objects after estimation. `result.sensitivity` is a `SensitivityFacade`. Its methods vary
assumptions that the data cannot check, such as no unmeasured confounding, and report how the
estimate moves. `result.diagnostics` is a `DiagnosticsFacade`, whose methods check the fit itself.
Each facade's `run_all()` runs the analyses that need no further arguments, and skips operations
classified as refits or moderate retargets unless you ask for them. Each facade's `capabilities`
lists every analysis, whether the fit supports it, and why not.

`result.diagnostics.run_all()` can still run simulations to check inverse weights or fit
augmentation models for a two-phase sample. On a point-treatment `TMLEResult`, the
[redraw option](../user-guide/assessment.md#budget-for-the-model-checks) applies to
`result.assess()` alone.

The functions listed below take the result as their first argument. [Sensitivity
analysis](../user-guide/sensitivity.md) and [Refutation](../user-guide/refutation.md)
show the common calls, and [validation
methods](../technical-reference/validation-methods.md) states the conditions of each.

## Interval check

`check_interval(result, estimand)` runs the [interval check](../user-guide/inference.md#check-the-interval-on-data-like-yours).
`interval_check_refusal(result, estimand)` gives the first refusal or `None` without refitting.
`interval_check_call(result, name)` formats the method call for that estimate.

## Sensitivity

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.assessment.SensitivityFacade
   cleverly.sensitivity.PositivityReport
   cleverly.sensitivity.SensitivityBounds
   cleverly.sensitivity.SensitivityElements
   cleverly.sensitivity.RobustnessValue
   cleverly.sensitivity.SensitivityContour
   cleverly.sensitivity.MissingnessTilt
   cleverly.sensitivity.BenchmarkResult
   cleverly.sensitivity.ConfounderStrengthGrid
   cleverly.sensitivity.ObservedConfounderCalibration
   cleverly.sensitivity.SimulatedConfoundingCell
   cleverly.sensitivity.SimulatedConfoundingResult
   cleverly.sensitivity.EValue
   cleverly.sensitivity.MarginalSensitivityBounds
   cleverly.sensitivity.MarginalSensitivityRow
   cleverly.sensitivity.positivity_report
   cleverly.sensitivity.truncation_curve
   cleverly.sensitivity.covariate_balance
   cleverly.sensitivity.CovariateBalance
   cleverly.sensitivity.BalanceRow
   cleverly.sensitivity.BalanceOverTime
   cleverly.sensitivity.TimeBalanceRow
   cleverly.longitudinal.node_weights
   cleverly.longitudinal.NodeWeights
   cleverly.sensitivity.omitted_variable_bounds
   cleverly.sensitivity.robustness_value
   cleverly.sensitivity.benchmark
   cleverly.sensitivity.evalue.evalue
   cleverly.sensitivity.missingness_tilt
   cleverly.sensitivity.tipping_gamma
   cleverly.sensitivity.marginal_sensitivity_bounds
   cleverly.sensitivity.simulated_confounding
```

For `par` and `paf`, `missingness_tilt` can show a point without limits at a
particular shift. The status `few_responders` means the exact change allowed by the
observed responses raises the standard error by more than 10% over the slope
calculation. See [Targeted missingness tilt](../technical-reference/validation-methods.md#targeted-missingness-tilt).

## Validation

`refute()` reads the outcome laws below (`GaussianAdjustmentOutcome` and the rest) for its
generated-outcome tests, and judges each reading against its `EquivalenceBands`.
`planned_refits()` counts the refits and model fits a `refute()` call would make, before it runs.
`RefutationCheckpoint` keeps each finished draw of the default and long tests, so a stopped call
resumes.
A `progress=` callback receives a `RefutationProgress` after each draw.
`ReassignmentLaw` configures the `reassignment` test, whose fitted law is a
`FrozenReassignment` with its `PropensitySelection`; that test reports a confident fail or
nothing, never a pass.
`result.diagnostics.learners()` returns a `LearnerAssessment` of `LearnerCheck`s; on a dose fit
its `density_points=`, `coverage_basis=` and `balance_functions=` set the coverage tests' local
points and basis and add balance functions. `CoverageStudy`
measures bias and coverage over repeated draws from a law you declare.

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.assessment.DiagnosticsFacade
   cleverly.validation.ScoreCheck
   cleverly.validation.ScoreCheckRow
   cleverly.validation.NuisanceDiagnostics
   cleverly.validation.NuisanceModelReport
   cleverly.validation.inverse_weight_calibration
   cleverly.validation.InverseWeightCalibration
   cleverly.validation.InverseWeightTest
   cleverly.validation.WeightGroup
   cleverly.validation.RepeatSpreadRow
   cleverly.validation.GaussianNoise
   cleverly.validation.GaussianIndependentOutcome
   cleverly.validation.GaussianAdjustmentOutcome
   cleverly.validation.BernoulliAdjustmentOutcome
   cleverly.validation.BoundedAdjustmentOutcome
   cleverly.validation.LogisticHazardOutcome
   cleverly.validation.MultinomialHazardOutcome
   cleverly.validation.RelativeGaussianNoise
   cleverly.validation.BootstrapMeasurementError
   cleverly.validation.BandReading
   cleverly.validation.EmpiricalInclusionRule
   cleverly.validation.EquivalenceBands
   cleverly.validation.EmpiricalRefitRecord
   cleverly.validation.RefutationTest
   cleverly.validation.RefutationResult
   cleverly.validation.PlannedRefits
   cleverly.validation.PlannedRefitTest
   cleverly.validation.RefutationCheckpoint
   cleverly.validation.RefutationProgress
   cleverly.validation.ReassignmentLaw
   cleverly.validation.FrozenReassignment
   cleverly.validation.PropensitySelection
   cleverly.validation.LearnerAssessment
   cleverly.validation.LearnerCheck
   cleverly.validation.CoverageStudy
   cleverly.validation.interval_check.check_interval
   cleverly.validation.interval_check.interval_check_refusal
   cleverly.validation.interval_check.interval_check_call
   cleverly.validation.StudyResult
   cleverly.validation.ReplicationRecord
   cleverly.validation.ReplicationFailure
   cleverly.validation.ReplicationCheckpoint
   cleverly.validation.DirectoryCheckpoint
   cleverly.validation.summarize_replications
   cleverly.validation.score_check
   cleverly.validation.correction_check
   cleverly.validation.CorrectionCheck
   cleverly.validation.nuisance_diagnostics
   cleverly.validation.refute
   cleverly.validation.planned_refits
```

## Inference primitives

These functions compute influence-curve variances and covariances, delta-method influence curves,
simultaneous bands, and full-refit bootstrap replicates.
`Transform` is a monotone map on whose scale a contrast's interval and test are computed.

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.inference.BootstrapResult
   cleverly.inference.SimultaneousBands
   cleverly.inference.Transform
   cleverly.inference.delta_method
   cleverly.inference.influence_covariance
   cleverly.inference.influence_variance
   cleverly.inference.multiplier_critical_value
   cleverly.inference.simultaneous_bands
   cleverly.inference.run_bootstrap
```

Keep the [cautions](../user-guide/reading-output.md#cautions) from each interval you use.

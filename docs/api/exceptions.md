# Exceptions and warnings

Catch `CleverlyError` subclasses when an application can recover from invalid data, configuration,
or lifecycle use. Treat warnings as requests to inspect convergence, overlap, weighting, or the
cost of the default learners.

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.CleverlyError
   cleverly.CapabilityError
   cleverly.DataError
   cleverly.MethodConfigurationError
   cleverly.NotFittedError
   cleverly.ConvergenceWarning
   cleverly.CostWarning
   cleverly.InSampleLearnerWarning
   cleverly.MonteCarloWarning
   cleverly.ParameterSpaceWarning
   cleverly.PositivityWarning
   cleverly.SparseInfluenceWarning
   cleverly.TuningEdgeWarning
   cleverly.UngroupedResamplingWarning
   cleverly.VersionMismatchWarning
   cleverly.WeightingWarning
   cleverly.exceptions.RefusalReason
   cleverly.exceptions.Refusal
```

Each `CleverlyError` carries its refusal in `error.refusal`. A `Refusal` holds a `RefusalReason` code,
the failed condition, an alternative, and a roadmap id.

## Outcome assumptions

Read `estimate.assumptions` alongside the [cautions](../user-guide/reading-output.md#cautions).
For continuous outcomes without declared bounds, check for
[rare outcomes](../user-guide/inference.md#when-rare-outcomes-are-missing).

A clustered interval's condition on [the population of
clusters](../user-guide/inference.md#kinds-of-clusters-the-sample-can-miss) raises no warning. It is
in `estimate.assumptions` and in the summary.

## Package version

The installed version is available as `cleverly.__version__`.

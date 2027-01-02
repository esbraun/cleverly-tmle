# Results and assessment

Use result objects to read estimates, uncertainty, influence curves, diagnostics, and provenance.
Each result and report prints a readable summary with `summary()`, and `to_frame()` returns its
rows as a dataframe.

For an estimate, `to_dict()` returns lists of codes in `cautions`, records in
`caution_counts` and sentences in `assumptions`. In `result.to_frame()` the codes
form one comma-separated string. The records and sentences are separate JSON
strings. The [export guide](../user-guide/results-assessment.md) explains the
prefixes for each set of intervals.

`result.check_interval()` returns an `IntervalCheck` with the selected groups and one row per
[simulated population](../technical-reference/validation-methods.md#interval-check). Supply
the estimate name when there is more than one.

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.CausalResult
   cleverly.validation.interval_check.IntervalCheck
   cleverly.validation.interval_check.IntervalCheckRow
   cleverly.validation.interval_check.ThinGroup
   cleverly.estimators.TMLEResult
   cleverly.estimators.DoseResponseResult
   cleverly.estimators.MediationResult
   cleverly.estimators.PairSupport
   cleverly.estimators.dose_response.DoseResponseSupportReport
   cleverly.estimators.dose_response.DoseResponseScoreReport
   cleverly.longitudinal.LongitudinalResult
   cleverly.AdaptiveTMLEResult
   cleverly.estimators.atmle_result.AdaptiveTMLESupport
   cleverly.estimators.atmle_result.AdaptiveTMLEScoreReport
   cleverly.estimators.atmle_result.AdaptiveTMLENuisanceReport
   cleverly.estimators.atmle_result.WorkingModelFold
   cleverly.estimators.atmle_result.AdaptiveTMLECorrections
   cleverly.longitudinal.LongitudinalRepeat
   cleverly.fluctuation.Fluctuation
   cleverly.fluctuation.FoldFluctuation
   cleverly.ParameterEstimate
   cleverly.ParameterKey
   cleverly.AssessmentCapability
   cleverly.AssessmentReport
   cleverly.AssessmentStatus
   cleverly.assessment.AssessmentCache
   cleverly.assessment.CacheEntry
   cleverly.DiagnosticReport
   cleverly.ValidationReport
   cleverly.Replayability
   cleverly.TruncationCurve
   cleverly.ExposureRankingEntry
   cleverly.ExposureRankingResult
   cleverly.ExposureRankingFacts
   cleverly.assessment.CandidateReports
   cleverly.rank_exposures
   cleverly.rank_exposures_plan
   cleverly.load
   cleverly.effect_curves.EffectCurveResult
   cleverly.effect_curves.CurveBand
   cleverly.effect_curves.HeterogeneityTest
   cleverly.effect_curves.ScoreAssessment
   cleverly.targeting_curves.TargetingCurve
```

`CausalResult` is the protocol shared by the results that report a set of scalar estimates. Four
classes satisfy it: `TMLEResult` for a point-treatment fit, `LongitudinalResult` for a sequential
one, `MediationResult` for a mediation fit, and `AdaptiveTMLEResult` for a randomized trial pooled
with external data (`TrialWithExternalData`). The adaptive fit's diagnostics return the four
`cleverly.estimators.atmle_result` reports listed above. Each of the four is a read-only mapping
from parameter name to `ParameterEstimate`, as `DoseResponseResult` is.

`estimate()` also returns three results that do not satisfy the protocol. A `DoseResponseResult`
holds a curve and its band: it has `estimates`, `summary()`, `to_frame()`, `save()` and the
assessment namespaces, and no `psi()`, `covariance()` or `plot()`. An `EffectCurveResult` (an EP
fit, or `TMLEResult.effect_curve()`) holds a conditional curve and has no `estimates` mapping. A
`cleverly.survival.ContinuousSurvivalResult` (a `TimeToEvent` design in continuous time) holds
survival curves and has no `identified_effect`, `psi()` or `covariance()`.

A direct `TMLE(...).fit(...)` returns a `TMLEResultSet`, one `TMLEResult` for each level of an
intermediate variable. The set has no `save()`: save each level's result, or take the only one
with `single()`.

When a fit combines splits, `result.repeats[r].estimates[name]` describes one split.
Read `psi` in the units of `scale` and `plugin_spread` in the units of `spread_scale`.
Use `result[name]` for inference. This applies to Riesz fits too.

Every result has `fitted_learners`: under `keep_learners=True` a
`cleverly.learners.kept.FittedLearners` of the reported draw's fold learners, and `None`
otherwise or on a result that keeps none. A `LongitudinalResult` holds its first draw's there,
and each draw's in `result.repeats[r].fitted_learners`
([fitted learners on the result](../technical-reference/nuisance-learners.md#fitted-learners-on-the-result)).
`cleverly.load()` raises `ImportError` naming a module the saved result needs and this
environment cannot import.

A `RefutationResult` that holds a fail-only test, such as `reassignment`, and no failed test has
no truth value: `bool(report)` raises, because the test never reports a pass. Read
`report.passed is False` for a confident fail. A `LearnerCheck` of that test sets `flagged` to `True` after a confident fail and
leaves it `None` otherwise
([refutation operations](../technical-reference/validation-methods.md#refutation-operations), "The reassignment plasmode").

`TMLEResult.fluctuations` returns one `Fluctuation` for each target group. A fold-targeted
cross-validated fit fills that record's `folds` field with one `FoldFluctuation` for each
validation fold.

`DoseResponseResult.diagnostics.support()` returns a `DoseResponseSupportReport`, and
`score_equations()` returns a `DoseResponseScoreReport`. On an `ExposureRankingResult`, each
`diagnostics` and `sensitivity` call runs on every candidate's fit and returns a
`CandidateReports`, which maps each candidate to its own report.

`TMLEResult.effect_curve()` returns an `EffectCurveResult` for a fit of a `ConditionalContrast`,
and `TMLEResult.heterogeneity_test()` returns a `HeterogeneityTest`. Its `reference` names the law
the p-value reads, `deciding_units` the smallest number of rows or clusters that decide a tested
coefficient, and `p_value_is_bound` whether the p-value is an upper bound
([joint test](../technical-reference/inference.md#joint-test-of-projection-coefficients)). An effect
curve without a band gives the reason in `band_reason`. Check how many observations determine each interval.

`ParameterEstimate.stamped_df` holds the degrees of freedom that an estimate's interval reads
because few clusters, or few deciding rows, stand behind it, and `None` otherwise
([the counts](../technical-reference/inference.md#leverage-of-a-projection-coefficient)).

`IdentifiedEffect.assess_score()` returns a `ScoreAssessment` for a score fitted on other data:
its risk difference against the best constant and its calibration intercept and slope. With
`compare=` it also holds the second score's three parameters in `compared` and the paired risk
difference of the two. Read the [cautions](../user-guide/reading-output.md#cautions)
for each Wald interval. The `span` records the fluctuation's span.
`IdentifiedEffect.targeting_curve()` and `EffectCurveResult.diagnostics.targeting_curve()` return
a `TargetingCurve`: how much treating by a score first gains over treating at random.

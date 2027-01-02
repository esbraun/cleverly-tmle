# Estimands

Choose one estimand for the causal question before you select an estimation method. Each class
defines its target population, contrast scale, intervention axis, and reference value.
An `Interpretation` names one causal reading of an identified functional and the assumptions
that reading adds.

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.ATE
   cleverly.ATT
   cleverly.ATC
   cleverly.TrialATE
   cleverly.BackdoorMeanContrast
   cleverly.CounterfactualMean
   cleverly.NaturalCourseMean
   cleverly.PopulationAttributableRisk
   cleverly.PopulationAttributableFraction
   cleverly.RiskRatio
   cleverly.OddsRatio
   cleverly.RegimeMean
   cleverly.RegimeContrast
   cleverly.LearnedRuleValue
   cleverly.OptimalRuleValue
   cleverly.LearnedRuleContrast
   cleverly.OptimalRuleContrast
   cleverly.ModifiedTreatmentPolicy
   cleverly.ModifiedTreatmentPolicyEffect
   cleverly.targets.Interpretation
   cleverly.IncrementalMean
   cleverly.IncrementalEffect
   cleverly.MSMProjection
   cleverly.msm.MSM
   cleverly.msm.working_model_means
   cleverly.msm.continuous_msm_memory
   cleverly.DoseResponseCurve
   cleverly.dose_response.DoseResponse
   cleverly.estimators.DoseResponseTMLE
   cleverly.InterventionalMediation
   cleverly.NaturalMediation
   cleverly.IncrementalMediation
   cleverly.estimators.MediationTMLE
   cleverly.ConditionalContrast
   cleverly.ControlledDirectEffect
```

For a contrast, read the [cautions](../user-guide/reading-output.md#cautions) from both inputs.

# Learners

Use these objects to configure nuisance models, cross-fitting folds, conditional densities, and
thread limits. Learners follow the relevant scikit-learn fit and predict contracts.

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.SuperLearner
   cleverly.learners.default_library
   cleverly.learners.SuperLearnerDiagnostics
   cleverly.learners.screen_by_outcome
   cleverly.learners.GLM
   cleverly.learners.ParametricOutcome
   cleverly.learners.ParametricMechanism
   cleverly.learners.ParametricFitDiagnostics
   cleverly.learners.CrossFitPlan
   cleverly.learners.Folds
   cleverly.learners.FoldOrigin
   cleverly.learners.ConditionalDensity
   cleverly.learners.DensityDiagnostics
   cleverly.learners.make_folds
   cleverly.learners.random_partition
   cleverly.learners.thread_limit
   cleverly.learners.set_thread_limit
   cleverly.learners.get_thread_limit
```

## Neural-network learners

`cleverly.learners.torch` holds learners backed by PyTorch, in the optional extra
`cleverly[torch]`. The package imports without PyTorch; a learner needs it only when it is
fitted. [Neural-network learners](../technical-reference/nuisance-learners.md#neural-network-learners)
states what they fit and what their evidence covers. `HazardNetwork` is the hazard learner of
`survival_model="hazard"` only
([the hazard network](../technical-reference/longitudinal-tmle.md#the-hazard-network)).

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.learners.torch.TorchMLPRegressor
   cleverly.learners.torch.TorchMLPClassifier
   cleverly.learners.torch.HazardNetwork
   cleverly.learners.torch.NetworkDiagnostics
```

## Bases of effect modifiers

`cleverly.bases` declares the modifiers of a `ConditionalContrast`, with their domains and
levels, and the fixed functions of them that the working model is built from.

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.bases.Modifiers
   cleverly.bases.Constant
   cleverly.bases.Linear
   cleverly.bases.Indicators
   cleverly.bases.Cosine
   cleverly.bases.BSpline
   cleverly.bases.Additive
   cleverly.bases.Tensor
   cleverly.bases.Interactions
   cleverly.bases.Sieve
   cleverly.bases.UserBasis
   cleverly.bases.Basis
```

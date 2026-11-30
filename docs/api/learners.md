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
   cleverly.learners.kept.FittedLearners
   cleverly.learners.kept.FoldFits
   cleverly.learners.kept.LearnerKey
   cleverly.learners.thread_limit
   cleverly.learners.set_thread_limit
   cleverly.learners.get_thread_limit
```

## Neural-network learners

`cleverly.learners.torch` holds learners backed by PyTorch, in the optional extra
`cleverly[torch]`. The package imports without PyTorch; a learner needs it only when it is
fitted. [Neural-network learners](../technical-reference/nuisance-learners.md#neural-network-learners)
states what they fit and what their evidence covers.

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.learners.torch.TorchMLPRegressor
   cleverly.learners.torch.TorchMLPClassifier
   cleverly.learners.torch.ModuleSpec
   cleverly.learners.torch.TrainingData
   cleverly.learners.torch.TrainStep
   cleverly.learners.torch.TrainingRecord
```

`ModuleSpec`, `TrainingData`, `TrainStep` and `TrainingRecord` are what the learners' access
hooks receive and return; [reaching the network](../technical-reference/nuisance-learners.md#reaching-the-network)
states the contract.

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

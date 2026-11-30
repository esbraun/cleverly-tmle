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

## PyTorch training core

`cleverly.learners.torch` holds the training core in the optional extra `cleverly[torch]`. It
ships no learner: [neural-network learners](../technical-reference/nuisance-learners.md#neural-network-learners)
says how to bring your own. The types below describe the access hooks of a learner built on the
core, which the Deep LTMLE joint learner is to use once it ships. The package imports without
PyTorch.

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.learners.torch.ModuleSpec
   cleverly.learners.torch.TrainingData
   cleverly.learners.torch.TrainStep
   cleverly.learners.torch.TrainingRecord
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

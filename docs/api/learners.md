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
   cleverly.learners.PooledHazardLogistic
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

`cleverly.learners.torch` holds the training core and the Deep LTMLE joint learner in the
optional extra `cleverly[torch]`. It ships no nuisance learner:
[neural-network learners](../technical-reference/nuisance-learners.md#neural-network-learners)
says how to bring your own. `TDTransformer` is the joint learner of `LTMLE(joint_learner=...)`
([the Deep LTMLE joint learner](../technical-reference/longitudinal-tmle.md#the-deep-ltmle-joint-learner)).
The other types describe its access hooks and those of the core. The package imports without
PyTorch.

```{eval-rst}
.. autosummary::
   :nosignatures:

   cleverly.learners.torch.TDTransformer
   cleverly.learners.torch.JointSpec
   cleverly.learners.torch.TokenBatch
   cleverly.learners.torch.JointHeads
   cleverly.learners.torch.PanelTokens
   cleverly.learners.torch.JointPredictions
   cleverly.learners.torch.ModuleSpec
   cleverly.learners.torch.TrainingData
   cleverly.learners.torch.TrainStep
   cleverly.learners.torch.TrainingRecord
```

`cleverly.learners.torch.TDTransformerModule(spec, generator, *, encoder=None)` is the default
network, a `torch.nn.Module` that maps a `TokenBatch` to `JointHeads`: a linear embedding of each
token plus learned type and node embeddings, a causal encoder, and the sequential-mean, treatment
and censoring heads at every token. `encoder=` swaps the body, called as
`encoder(x, mask=mask, is_causal=True)` like `torch.nn.TransformerEncoder` with
`batch_first=True`; `None` builds `cleverly.learners.torch.CausalEncoder(spec, generator)`, pre-norm
blocks under the additive attention mask. Both subclass `torch.nn.Module`, so the reference lists
them here rather than importing PyTorch to build the page.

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

If a model predicts its training rows, check the [cautions](../user-guide/reading-output.md#cautions) after fitting.

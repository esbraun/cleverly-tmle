"""The PyTorch training core and the Deep LTMLE joint learner (roadmap X94).

Install the optional extra with ``pip install cleverly[torch]``.  This package imports without
PyTorch; a fit imports it when it starts.  The package ships no neural-network nuisance
learner: a user who wants one brings their own scikit-learn-compatible estimator, which may wrap
a PyTorch model.  The one learner here, :class:`TDTransformer`, is estimator code: the joint
learner of ``LTMLE(joint_learner=...)``, which fits every node's sequential mean and mechanism
with one network per outer fold.

The public types describe its access hooks: :class:`JointSpec` is what a ``module=`` factory
builds, :class:`TokenBatch` what the module receives and :class:`JointHeads` what it returns,
:class:`TrainStep` what a ``train_step=`` function receives, :class:`TrainingData` what a
``train_fn=`` loop receives, and :class:`TrainingRecord` what a training run did.
:class:`ModuleSpec` is the core's description of a single-output network.
:class:`TDTransformerModule`, the default network, subclasses ``torch.nn.Module``, so it is
imported from a private module on first access and needs PyTorch, as is its body
:class:`CausalEncoder`.  Neither is in ``__all__``, so ``from cleverly.learners.torch import *``
works without PyTorch.
"""

from __future__ import annotations

from typing import Any

from ._core import ModuleSpec, TrainingData, TrainingRecord, TrainStep
from .transformer import (
    JointHeads,
    JointPredictions,
    JointSpec,
    PanelTokens,
    TDTransformer,
    TokenBatch,
)

__all__ = [
    "JointHeads",
    "JointPredictions",
    "JointSpec",
    "ModuleSpec",
    "PanelTokens",
    "TDTransformer",
    "TokenBatch",
    "TrainStep",
    "TrainingData",
    "TrainingRecord",
]


def __getattr__(name: str) -> Any:
    """Import the torch-backed public names on first access."""
    if name in ("TDTransformerModule", "CausalEncoder"):
        from . import _transformer_module

        return getattr(_transformer_module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

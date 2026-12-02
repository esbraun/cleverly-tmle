"""The PyTorch training core (roadmap X94 part (a)).

Install the optional extra with ``pip install cleverly[torch]``.  This package imports without
PyTorch; the core imports it when a fit starts.  The package ships no neural-network nuisance
learner: a user who wants one brings their own scikit-learn-compatible estimator, which may wrap
a PyTorch model.  The core holds the seeding, thread, early-stopping and access-hook machinery
that the Deep LTMLE joint learner (roadmap X94 part (c)) is to train with.

The public types describe the access hooks that a learner built on the core offers:
:class:`ModuleSpec` is what a ``module=`` factory builds, :class:`TrainStep` what a
``train_step=`` function receives, :class:`TrainingData` what a ``train_fn=`` loop receives, and
:class:`TrainingRecord` what a training run did.
"""

from __future__ import annotations

from ._core import ModuleSpec, TrainingData, TrainingRecord, TrainStep

__all__ = [
    "ModuleSpec",
    "TrainStep",
    "TrainingData",
    "TrainingRecord",
]

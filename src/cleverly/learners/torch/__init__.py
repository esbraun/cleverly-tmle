"""Neural-network nuisance learners backed by PyTorch (roadmap X94).

Install the optional extra with ``pip install cleverly[torch]``.  This package imports without
PyTorch; a learner imports it when it is fitted.  The estimators stay TMLE: a network supplies an
initial fit, and the estimator's own targeting step makes the estimate.

Each learner offers two levels of access to its network.  Constructor parameters set the
architecture, the training and the prediction; factories (``module=``, ``param_groups=``,
``optimizer=``, ``lr_scheduler=``, ``train_step=``, ``train_fn=``) hand the torch objects to the
user, and after the fit ``build_module()``, ``to_tensor`` and ``from_outputs`` give the trained
``torch.nn.Module`` back with the maps that turn it into the learner's prediction.
"""

from __future__ import annotations

from ._core import ModuleSpec, TrainingData, TrainingRecord, TrainStep
from .mlp import TorchMLPClassifier, TorchMLPRegressor

__all__ = [
    "ModuleSpec",
    "TorchMLPClassifier",
    "TorchMLPRegressor",
    "TrainStep",
    "TrainingData",
    "TrainingRecord",
]

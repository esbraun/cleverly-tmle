"""Neural-network nuisance learners backed by PyTorch (roadmap X94).

Install the optional extra with ``pip install cleverly[torch]``.  This package imports without
PyTorch; a learner imports it when it is fitted.  The estimators stay TMLE: a network supplies an
initial fit, and the estimator's own targeting step makes the estimate.
"""

from __future__ import annotations

from .mlp import TorchMLPClassifier, TorchMLPRegressor

__all__ = ["TorchMLPClassifier", "TorchMLPRegressor"]

"""Longitudinal TMLE: time-varying treatment, time-varying confounding, censoring.

>>> from cleverly.longitudinal import LTMLE
>>> from cleverly.datasets import make_longitudinal
>>> from sklearn.linear_model import LinearRegression, LogisticRegression
>>> frame, _ = make_longitudinal(n=200, seed=0)
>>> result = LTMLE(
...     {"always": 1, "never": 0},
...     n_folds=2,
...     random_state=0,
...     outcome_learner=LinearRegression(),
...     treatment_learner=LogisticRegression(max_iter=1000),
...     censoring_learner=LogisticRegression(max_iter=1000),
... ).fit(
...     frame,
...     outcome="Y",
...     treatment=["A1", "A2"],
...     baseline=["W1", "W2"],
...     time_varying=[[], ["L2"]],
...     censoring=["C1", "C2"],
... )
>>> sorted(result.estimates)
['ate_regimen[never vs always]', 'ey_regimen[always]', 'ey_regimen[never]']

See :mod:`cleverly.longitudinal.sequential` for the recursion and the influence
function, and :mod:`cleverly.longitudinal.estimator` for the assumptions it identifies
the parameter under.
"""

from __future__ import annotations

from ..exceptions import LongitudinalError
from .blip import BlipProjection, BlipProjectionResult, blip_projection
from .collaborative import SurvivalCTMLE, SurvivalSelection
from .data import LongitudinalData, Repeated
from .drift import DriftRecord, SurvivalDRTMLE
from .estimator import (
    IPSI,
    LTMLE,
    SDR,
    LongitudinalConfig,
    LongitudinalRepeat,
    LongitudinalResult,
    ParametricGFormula,
    SequentialGComputation,
    SequentialIPW,
    gcomp,
    gformula,
    ipsi,
    ipw,
    ltmle,
    sdr,
)
from .learned import LearnedRegimen, LearnedRegimenNode, LearnedRegimenRecord
from .panel import NodeRule, PanelLayout, each_node
from .regimen import (
    DynamicRegimen,
    Plan,
    Regimen,
    RegimenSpec,
    Separable,
    resolve_plans,
    resolve_regimens,
)
from .sequential import (
    Mechanism,
    RegimenFit,
    SequentialStep,
    fit_mechanism,
    fit_regimen,
)
from .structural import (
    StructuralModelCheck,
    StructuralNestedMean,
    StructuralNestedMeanResult,
    snmm,
)
from .weights import NodeWeights, node_weights

__all__ = [
    "IPSI",
    "LTMLE",
    "SDR",
    "BlipProjection",
    "BlipProjectionResult",
    "DriftRecord",
    "DynamicRegimen",
    "LearnedRegimen",
    "LearnedRegimenNode",
    "LearnedRegimenRecord",
    "LongitudinalConfig",
    "LongitudinalData",
    "LongitudinalError",
    "LongitudinalRepeat",
    "LongitudinalResult",
    "Mechanism",
    "NodeRule",
    "NodeWeights",
    "PanelLayout",
    "ParametricGFormula",
    "Plan",
    "Regimen",
    "RegimenFit",
    "RegimenSpec",
    "Repeated",
    "Separable",
    "SequentialGComputation",
    "SequentialIPW",
    "SequentialStep",
    "StructuralModelCheck",
    "StructuralNestedMean",
    "StructuralNestedMeanResult",
    "SurvivalCTMLE",
    "SurvivalDRTMLE",
    "SurvivalSelection",
    "blip_projection",
    "each_node",
    "fit_mechanism",
    "fit_regimen",
    "gcomp",
    "gformula",
    "ipsi",
    "ipw",
    "ltmle",
    "node_weights",
    "resolve_plans",
    "resolve_regimens",
    "sdr",
    "snmm",
]

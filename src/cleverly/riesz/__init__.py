"""The Riesz-representer TMLE: contracts and representer strategies (advanced).

``method="riesz_tmle"`` fits a TMLE whose stages carry a Riesz representer that is built from
the fitted mechanisms (:class:`AnalyticRepresenter`), learned by minimum distance without a
mechanism (:class:`DirectRiesz`, the default), or supplied (:class:`ProvidedRepresenter`).
:class:`cleverly.RieszTMLEMethod` configures the fit. A custom linear functional is declared as
a :class:`NestedFunctional` of :class:`FunctionalStage` objects, stored innermost first. A fit
returns a :class:`RieszResult`, which keeps one :class:`RieszStageFit` per member and stage,
with the :class:`Component` factors whose product is its representer.
"""

from __future__ import annotations

from .contracts import Evaluation, FunctionalStage, NestedFunctional, StageRows
from .representers import AnalyticRepresenter, Component, DirectRiesz, ProvidedRepresenter
from .result import RieszResult, RieszStageFit

__all__ = [
    "AnalyticRepresenter",
    "Component",
    "DirectRiesz",
    "Evaluation",
    "FunctionalStage",
    "NestedFunctional",
    "ProvidedRepresenter",
    "RieszResult",
    "RieszStageFit",
    "StageRows",
]

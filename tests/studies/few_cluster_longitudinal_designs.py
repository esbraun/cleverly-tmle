r"""X54 (l) S-l2, ``few-cluster-longitudinal-designs``: the fit of one draw (work in progress).

Plan 5.2 (plans repo ``rows/X54/plan.md``). This module holds the pieces of step 6 written so
far: the regimens of a design as ``LTMLE`` plans, and the subject of each family and mechanism.
The cells, the sequential driver (5.8), the pilot runner and the ``StudyRecord`` follow.

**One fit per draw.** Every declared regimen of a design is fitted in one ``LTMLE`` with
``reference="never"`` (the continuous designs: ``"natural"``); the contrasts against
``always`` are composed from that fit's levels (test 14).

**Families.** In-sample (``n_folds=1``) and cross-fitted (:math:`V = \min(5, J)` whole-cluster
folds), the study quasibinomial GLM for every node regression with
``numerical_separation=True``, as S-b. **Mechanisms.** ``"known"``:
:class:`~tests.studies.clustered_panel_laws.PanelKnownMechanism`; ``"estimated"``: the package
``GLM`` for treatment and censoring.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Final

import numpy as np

from cleverly.exceptions import LongitudinalError
from cleverly.interventions import Stochastic
from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE, DynamicRegimen
from tests.studies import clustered_panel_laws as law
from tests.studies import few_cluster_floor as floor

FAMILIES: Final[tuple[str, ...]] = ("ltmle_in_sample", "ltmle_cross_fitted")
MECHANISMS: Final[tuple[str, ...]] = ("known", "estimated")
LADDERS: Final[dict[str, tuple[int, ...]]] = {
    "ltmle_in_sample": (*range(6, 21), 30, 39),
    "ltmle_cross_fitted": (*range(4, 21), 30, 39),
}
G_BOUNDS: Final[tuple[float, float]] = (1e-8, 1.0)
RANDOM_STATE: Final[int] = 0


def _rule(regimen: law.Regimen, design: law.PanelDesign, node: int) -> Any:
    def level(history: Any) -> np.ndarray:
        l_k = history[f"L{node}"].to_numpy() if node >= 2 else 0.0
        return law.rule_level(
            regimen, design, node, history["W1"].to_numpy(), history["W2"].to_numpy(), l_k
        )

    return level


def _stochastic(design: law.PanelDesign, node: int) -> Stochastic:
    def density(history: Any) -> np.ndarray:
        l_k = history[f"L{node}"].to_numpy() if node >= 2 else np.zeros(len(history))
        q = law.stochastic_top(l_k)
        out = np.zeros((len(history), int(design.levels)))
        out[:, design.top] = q
        out[:, 0] = 1.0 - q
        return out

    return Stochastic(density, "q", density_kind="known")


def plan(design: law.PanelDesign, regimen: law.Regimen) -> Any:
    """``regimen`` as an ``LTMLE`` plan on ``design``."""
    if regimen.kind == "static":
        levels = set(regimen.level)
        if len(levels) == 1:
            return regimen.level[0]
        return DynamicRegimen(regimen.name, tuple(regimen.level), rule_kind="known")
    if regimen.kind in ("rule", "adverse"):
        nodes = tuple(_rule(regimen, design, node) for node in range(1, design.nodes + 1))
        return DynamicRegimen(regimen.name, nodes, rule_kind="known")
    if regimen.kind == "stochastic":
        nodes = tuple(_stochastic(design, node) for node in range(1, design.nodes + 1))
        return DynamicRegimen(regimen.name, nodes)
    raise NotImplementedError("the continuous designs' shifts are written with the S-l2 cells")


def subject(design: law.PanelDesign, clusters: int, family: str, mechanism: str) -> LTMLE:
    """The ``LTMLE`` of one fit configuration (categorical designs)."""
    plans = {regimen.name: plan(design, regimen) for regimen in law.regimens(design)}
    if mechanism == "known":
        treatment: Any = law.PanelKnownMechanism("treatment", design.name)
        censoring: Any = law.PanelKnownMechanism("censoring", design.name)
    else:
        treatment, censoring = GLM(), GLM()
    return LTMLE(
        plans,
        reference="never",
        n_folds=1 if family == "ltmle_in_sample" else min(5, clusters),
        outcome_learner=floor.ParametricQuasiBinomialGLM(numerical_separation=True),
        pseudo_learner=floor.ParametricQuasiBinomialGLM(numerical_separation=True),
        treatment_learner=treatment,
        censoring_learner=censoring,
        g_bounds=G_BOUNDS,
        simultaneous=False,
        max_iter=100,
        tol=1e-10,
        random_state=RANDOM_STATE,
    )


_UNFOLLOWED = re.compile(r"no unit followed regimen '([^']+)'")


def fit_draw(
    design: law.PanelDesign, frame: Any, clusters: int, family: str, mechanism: str
) -> tuple[Any, tuple[str, ...]]:
    """One draw's fit, and the regimens it had to drop.

    ``LTMLE`` refuses the whole fit when one regimen has no follower in a fold or at a node
    ("no unit followed regimen ..."). Each regimen's estimate does not depend on the other
    regimens of the fit (checked exactly by the design test), so the draw is refitted without
    the named regimen, whose cells record a lost draw, and the other regimens keep theirs.
    ``never`` is the reference: if it is the one refused, the refusal propagates.
    """
    nodes = law.columns(design)
    outcome = nodes.pop("outcome")
    estimator = subject(design, clusters, family, mechanism)
    dropped: list[str] = []
    while True:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return estimator.fit(frame, outcome=outcome, id=law.ID, **nodes), tuple(dropped)
        except LongitudinalError as error:
            match = _UNFOLLOWED.search(str(error))
            if match is None or match.group(1) in ("never", *dropped):
                raise
            dropped.append(match.group(1))
            estimator.regimens = {
                name: plan for name, plan in estimator.regimens.items() if name not in dropped
            }

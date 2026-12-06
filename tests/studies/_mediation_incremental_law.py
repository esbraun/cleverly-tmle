r"""The incremental (IPSI) blocks of law S, and the learners of ``mediation-incremental``.

Plan X5 2.2, 2.3 (IPSI) and 5.4.  The laws are those of
:mod:`tests.studies._mediation_static_law`; this module adds what the incremental functional
needs on them:

- :func:`truth`, each block :math:`\theta_{1,0}`, :math:`\theta_{1,\delta}` and
  :math:`\theta_{2,\delta}` of Hejazi et al. (2023) by quadrature, independently of the engine;
- :func:`w_features`, the law's true W-only pseudo-regressions :math:`\Delta s(0, W)`,
  :math:`\Delta s(1, W)` and :math:`q_2(W)`, computed with the true ``g``;
- :class:`IncrementalPseudoRegression`, the correctly specified class of every pseudo-regression
  (plan 5.4): on an ``(A, W)`` design, the per-arm least squares of the static study on the
  static true pseudo-regressions, which span :math:`\bar u(a, W) = v_a(a, W)` and
  :math:`\Delta v(a, W) = u_a(a, W)`; on a W-only design, pooled least squares on the features of
  :func:`w_features`, which span :math:`\Delta s(a, W)` and :math:`q_2(W)`.  A per-arm fit of a
  W-only target would estimate :math:`E[\cdot \mid A, W]`, a different function wherever ``M``
  depends on ``A``;
- :func:`engine`, :func:`fit` and :func:`one_step`: the declared estimator of a cell and the
  one-step estimator on the same folds and initial fits;
- :func:`slow_g_cell` and :class:`SlowG`, the ``g_slow`` ladder's cells (plan 5.4): ``g`` at
  :math:`\operatorname{expit}(\operatorname{logit} g - t \cdot 2 W_1 W_2)` with every other
  nuisance correctly specified, fitted at the rung's n with the bound
  :math:`5 / (\sqrt n \log n)` of that n (:func:`bound_at`).

With :math:`u(m, a, w) = \sum_z b(a, z, m, w)\, q(z \mid a, w)`,
:math:`\bar u(a, w) = E[u(M, a, W) \mid A = a, W = w]` and
:math:`g_\delta(1 \mid w) = \delta g(1 \mid w) / \{\delta g(1 \mid w) + 1 - g(1 \mid w)\}`:

.. math::

    \theta_{1,\delta} = E \sum_a g_\delta(a \mid W)\, \bar u(a, W), \qquad
    \theta_{2,\delta} = E \sum_a g_\delta(a \mid W)\, E[u(M, a, W) \mid W],

and :math:`\theta_{1,0} = \theta_{1,1}`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from sklearn.base import BaseEstimator, RegressorMixin

from cleverly.estimators import _mediation_targeting
from cleverly.estimators._mediation_nuisance import (
    draw_folds,
    fit_incremental_pseudo,
    fit_nuisances,
)
from cleverly.estimators.mediation import (
    MediationResult,
    MediationTMLE,
    incremental_block_names,
    incremental_effect_names,
)
from cleverly.interventions import Incremental
from cleverly.utils.bounds import resolve_g_bounds
from tests.studies import _mediation_static_law as static
from tests.studies._mediation_static_law import BOUND, LAWS, N_FOLDS, Law, N

__all__ = [
    "BOUND",
    "DELTAS",
    "LAWS",
    "IncrementalPseudoRegression",
    "Initial",
    "N",
    "SlowG",
    "block_names",
    "bound_at",
    "contrasts",
    "effect_names",
    "effects",
    "engine",
    "fit",
    "initial",
    "interventions",
    "learners",
    "one_step",
    "slow_g_cell",
    "slow_g_t",
    "truth",
    "w_features",
]

#: The odds multipliers of plan 5.4, in one fit.
DELTAS = (0.5, 2.0)


def interventions(deltas: Sequence[float] = DELTAS) -> tuple[Incremental, ...]:
    """The engine's interventions, one per ``delta``."""
    return tuple(Incremental(delta) for delta in deltas)


def block_names(deltas: Sequence[float] = DELTAS) -> tuple[str, ...]:
    """The engine's block names, in the order of :func:`truth`."""
    return incremental_block_names([item.name for item in interventions(deltas)])


def effect_names(deltas: Sequence[float] = DELTAS) -> tuple[str, ...]:
    """The engine's effect names: per ``delta``, ``de_ipsi``, ``ie_ipsi`` and ``te_ipsi``."""
    out: list[str] = []
    for item in interventions(deltas):
        out += incremental_effect_names(item.name)
    return tuple(out)


def contrasts(deltas: Sequence[float] = DELTAS) -> tuple[tuple[int, int], ...]:
    """Each effect of :func:`effect_names` as ``(minuend, subtrahend)`` block indices."""
    out: list[tuple[int, int]] = []
    for j in range(len(deltas)):
        natural, shifted, mediator = 0, 1 + 2 * j, 2 + 2 * j
        out += [(mediator, natural), (shifted, mediator), (shifted, natural)]
    return tuple(out)


def effects(blocks: np.ndarray, deltas: Sequence[float] = DELTAS) -> np.ndarray:
    r"""Per ``delta``: :math:`\theta_{2,\delta} - \theta_{1,0}` (direct),
    :math:`\theta_{1,\delta} - \theta_{2,\delta}` (indirect) and
    :math:`\theta_{1,\delta} - \theta_{1,0}` (total), from the blocks of :func:`truth`."""
    return np.array([blocks[i] - blocks[k] for i, k in contrasts(deltas)])


# ---------------------------------------------------------------------- the quadrature


def _shift(g1: Any, delta: float) -> Any:
    return delta * g1 / (delta * g1 + 1.0 - g1)


def _u(law: Law, a: float, m1: Any, m2: Any, w1: Any, w2: Any, w3: Any) -> Any:
    """:math:`u(m, a, w) = \\sum_z b(a, z, m, w) q(z | a, w)`."""
    if not law.has_z:
        return law.b(a, 0.0, m1, m2, w1, w2, w3)
    q = law.q1(a, w1, w3)
    return q * law.b(a, 1.0, m1, m2, w1, w2, w3) + (1.0 - q) * law.b(a, 0.0, m1, m2, w1, w2, w3)


def _given_a(law: Law, arm: float, w1: Any, w2: Any, w3: Any, f: Any, km: int = 20) -> Any:
    """:math:`E[f(M_1, M_2) \\mid A = arm, W]` by exact sums over ``Z`` and ``M1`` and
    ``km``-node Gauss-Hermite over ``M2``."""
    nodes, weights = static._gauss_hermite(km)
    zs = (0.0, 1.0) if law.has_z else (0.0,)
    total: Any = 0.0
    for z in zs:
        qz = law.q1(arm, w1, w3)
        pz = (qz if z == 1.0 else 1.0 - qz) if law.has_z else 1.0
        for m1 in (0.0, 1.0):
            p1 = law.m1_one(arm, z, w2)
            pm = p1 if m1 == 1.0 else 1.0 - p1
            for node, weight in zip(nodes, weights, strict=True):
                m2 = law.m2_mean(arm, z, m1, w1) + node
                total = total + pz * pm * weight * f(m1, m2)
    return total


def _given_w(law: Law, w1: Any, w2: Any, w3: Any, f: Any, km: int = 20) -> Any:
    """:math:`E[f(M_1, M_2) \\mid W]` under the law's own ``g``."""
    g = law.g1(w1, w2, w3)
    return g * _given_a(law, 1.0, w1, w2, w3, f, km) + (1.0 - g) * _given_a(
        law, 0.0, w1, w2, w3, f, km
    )


def w_features(law: Law, X: Any, km: int = 20) -> np.ndarray:
    r"""The true W-only pseudo-regressions at each row of a design ``(W1, W2, W3)``.

    Columns :math:`\Delta s(0, W)`, :math:`\Delta s(1, W)` and :math:`q_2(W)`, with
    :math:`\Delta s(a, w) = E[b(a, 1, M, W) - b(a, 0, M, W) \mid W = w]` and
    :math:`q_2(w) = E[u(M, 1, W) - u(M, 0, W) \mid W = w]`.  A law without ``Z`` has only
    :math:`q_2`.
    """
    x = np.asarray(X, dtype=float)
    w1, w2, w3 = x[:, 0], x[:, 1], x[:, 2]
    columns = []
    if law.has_z:
        for a in (0.0, 1.0):
            columns.append(
                _given_w(
                    law,
                    w1,
                    w2,
                    w3,
                    lambda m1, m2, a=a: (
                        law.b(a, 1.0, m1, m2, w1, w2, w3) - law.b(a, 0.0, m1, m2, w1, w2, w3)
                    ),
                    km,
                )
            )
    columns.append(
        _given_w(
            law,
            w1,
            w2,
            w3,
            lambda m1, m2: _u(law, 1.0, m1, m2, w1, w2, w3) - _u(law, 0.0, m1, m2, w1, w2, w3),
            km,
        )
    )
    return np.column_stack(columns)


def truth(law: Law, deltas: Sequence[float] = DELTAS, kw: int = 16, km: int = 20) -> np.ndarray:
    """Each block of :func:`block_names` by quadrature, independently of the engine."""
    xg, wg = leggauss(kw)
    wg = wg / 2.0
    w1, w2, w3 = (a.ravel() for a in np.meshgrid(xg, xg, [0.0, 1.0], indexing="ij"))
    pw = np.einsum("i,j,k->ijk", wg, wg, [0.5, 0.5]).ravel()
    g1 = law.g1(w1, w2, w3)
    ubar = {
        a: _given_a(law, a, w1, w2, w3, lambda m1, m2, a=a: _u(law, a, m1, m2, w1, w2, w3), km)
        for a in (0.0, 1.0)
    }
    marginal = {
        a: _given_w(law, w1, w2, w3, lambda m1, m2, a=a: _u(law, a, m1, m2, w1, w2, w3), km)
        for a in (0.0, 1.0)
    }
    out = [float(np.sum(pw * (g1 * ubar[1.0] + (1.0 - g1) * ubar[0.0])))]
    for delta in deltas:
        gd = _shift(g1, float(delta))
        out.append(float(np.sum(pw * (gd * ubar[1.0] + (1.0 - gd) * ubar[0.0]))))
        out.append(float(np.sum(pw * (gd * marginal[1.0] + (1.0 - gd) * marginal[0.0]))))
    return np.array(out)


# ---------------------------------------------------------------------- learners


class IncrementalPseudoRegression(RegressorMixin, BaseEstimator):
    """The correctly specified class of every incremental pseudo-regression (plan 5.4).

    An ``(A, W)`` design (four columns) takes the static class
    :class:`~tests.studies._mediation_static_law.TruePseudoRegression`: per-arm weighted least
    squares on the static true pseudo-regressions, which contain :math:`\\bar u` and
    :math:`\\Delta v`.  A W-only design (three columns) takes pooled weighted least squares,
    with an intercept, on :func:`w_features`, which contain :math:`\\Delta s(0, W)`,
    :math:`\\Delta s(1, W)` and :math:`q_2(W)`.  Both have fixed dimension, so with ``g``,
    ``q`` and ``b`` consistent at a parametric rate the fit is consistent at that rate.

    Parameters
    ----------
    law : str
        A key of :data:`LAWS`.
    """

    def __init__(self, law: str = "S") -> None:
        self.law = law

    def _w_design(self, x: np.ndarray) -> np.ndarray:
        name = self.law
        features = static._cached(("ipsi-w", name), lambda rows: w_features(LAWS[name], rows), x)
        return np.column_stack([np.ones(len(x)), features])

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> IncrementalPseudoRegression:
        """Fit the class the design's width names."""
        x = np.asarray(X, dtype=float)
        if x.shape[1] == len(static.COVARIATES) + 1:
            self.arm_ = static.TruePseudoRegression(self.law).fit(x, y, sample_weight)
            return self
        if x.shape[1] != len(static.COVARIATES):
            raise ValueError(f"no incremental pseudo-regression on {x.shape[1]} columns")
        target = np.asarray(y, dtype=float)
        weight = np.ones(len(target)) if sample_weight is None else np.asarray(sample_weight)
        root = np.sqrt(weight)[:, None]
        self.arm_ = None
        self.coef_ = np.linalg.lstsq(self._w_design(x) * root, target * root[:, 0], rcond=None)[0]
        return self

    def predict(self, X: Any) -> np.ndarray:
        """The fitted class at each row."""
        x = np.asarray(X, dtype=float)
        if self.arm_ is not None:
            return np.asarray(self.arm_.predict(x))
        return np.asarray(self._w_design(x) @ self.coef_)


#: The ``b``-tilt check's cell: the study's learners with oracle ``h`` and ``r`` (plan 2.3).
ORACLE_HR = static.WITNESS_CELL


class SlowG(static.Oracle):
    r"""The ``g_slow`` ladder's treatment model: :math:`\operatorname{logit} g - t \cdot 2 W_1 W_2`.

    At ``t = 1`` this is the ``g1`` perturbation of plan 5.3.

    Parameters
    ----------
    law : str
        A key of :data:`LAWS`.
    t : float
        The scale of the declared direction.
    """

    def __init__(self, law: str = "S", t: float = 1.0) -> None:
        super().__init__(law, "g", "")
        self.t = t

    def probability(self, X: Any) -> np.ndarray:
        """``P(A = 1 | W)`` at each row of ``X``."""
        x = np.asarray(X, dtype=float)
        p = np.asarray(super().probability(X), dtype=float)
        return 1.0 / (1.0 + np.exp(-(np.log(p / (1.0 - p)) - 2.0 * self.t * x[:, -3] * x[:, -2])))


#: The prefix of a ``g_slow`` cell, followed by ``t`` to three decimals.
SLOW_G_PREFIX = "gt"


def slow_g_t(n: int, rate: float) -> float:
    """The ladder's ``t_n = 0.84 (n / 500)^(-r)`` (plan 5.4), to three decimals."""
    return round(0.84 * (n / 500.0) ** (-rate), 3)


def slow_g_cell(n: int, rate: float) -> str:
    """The cell name of the rung at ``n`` and rate ``r``, such as ``"gt0.529"``."""
    return f"{SLOW_G_PREFIX}{slow_g_t(n, rate):.3f}"


def bound_at(n: int) -> float:
    """The static bound ``5 / (sqrt(n) log(n))`` on ``h`` and ``r`` at ``n`` (:data:`BOUND` at N)."""
    return float(resolve_g_bounds("auto", n)[0])


def learners(law: Law, cell: str, *, population: bool = False) -> dict[str, Any]:
    """The engine keywords of ``cell`` on ``law``: the static study's, with the incremental
    pseudo-regression class of :class:`IncrementalPseudoRegression` in place of the static one.
    A ``g_slow`` cell (:func:`slow_g_cell`) is the truth cell with :class:`SlowG` for ``g``.
    """
    if cell.startswith(SLOW_G_PREFIX):
        out = learners(law, "truth", population=population)
        out["treatment_learner"] = SlowG(law.name, float(cell.removeprefix(SLOW_G_PREFIX)))
        return out
    out = static.learners(law, cell, population=population)
    if isinstance(out["pseudo_learner"], static.TruePseudoRegression):
        out["pseudo_learner"] = IncrementalPseudoRegression(law.name)
    return out


def engine(
    law: Law,
    cell: str,
    *,
    seed: int,
    population: bool = False,
    deltas: Sequence[float] = DELTAS,
    bound: float = BOUND,
) -> MediationTMLE:
    """The declared incremental estimator of ``cell``: cross-fitted on a sample, in sample
    on the grid.  It clears the feature cache, as the static :func:`~static.engine` does.
    ``bound`` is :data:`BOUND`, the bound at N, except on a ``g_slow`` rung's sample."""
    static._PSEUDO_CACHE.clear()
    return MediationTMLE(
        functional="incremental",
        interventions=interventions(deltas),
        cross_fit=not population,
        n_folds=N_FOLDS,
        g_bounds=bound,
        q_bounds=(0.0, 1.0) if law.continuous else None,
        random_state=seed,
        **learners(law, cell, population=population),
    )


def fit(
    law: Law,
    frame: pd.DataFrame,
    cell: str,
    *,
    seed: int,
    population: bool = False,
    deltas: Sequence[float] = DELTAS,
) -> tuple[MediationResult, MediationTMLE]:
    """Fit ``cell`` on ``frame``; the result and the estimator that made it."""
    estimator = engine(law, cell, seed=seed, population=population, deltas=deltas)
    return estimator.fit(static.mediation_data(law, frame)), estimator


def one_step(result: MediationResult, estimator: MediationTMLE) -> tuple[np.ndarray, np.ndarray]:
    """The one-step estimator of every block on the fit's own folds and initial fits.

    The plug-in at the initial nuisances plus the mean of the efficient influence curve
    there, and that curve centred at the one-step estimate; on the ``[0, 1]`` outcome scale,
    as :class:`~cleverly.estimators._mediation_targeting.IncrementalTargeting` reports.

    Returns
    -------
    tuple of ndarray
        ``(B,)`` estimates and ``(n, B)`` influence curves.
    """
    data = result.data
    pseudo = fit_incremental_pseudo(data, result.nuisance)
    initial = _mediation_targeting.target_incremental(
        data,
        estimator._outcome(data),
        result.nuisance,
        pseudo.oof,
        estimator._deltas(data),
        bound=result.targeting.bound,
        alpha=estimator.submodel_alpha,
        tol=estimator.tol,
        targeted=False,
    )
    weights = np.asarray(data.weights, dtype=float)
    correction = np.average(initial.influence, axis=0, weights=weights)
    psi = np.asarray(initial.psi) + correction
    return psi, np.asarray(initial.influence) - correction


def retarget(
    result: MediationResult, estimator: MediationTMLE, *, targeted: bool = True, mutation: str = ""
) -> Any:
    """A second estimator on a fit's own folds, initial fits and pseudo-regressions.

    :func:`~cleverly.estimators._mediation_targeting.target_incremental` with the engine's
    settings: the untargeted plug-in (``targeted=False``) or a mutation arm such as M12's
    ``"no_g_tilt"``.  Its ``psi`` and ``influence`` are on the ``[0, 1]`` outcome scale, as the
    fit's own targeting reports them.
    """
    data = result.data
    pseudo = fit_incremental_pseudo(data, result.nuisance)
    return _mediation_targeting.target_incremental(
        data,
        estimator._outcome(data),
        result.nuisance,
        pseudo.oof,
        estimator._deltas(data),
        bound=result.targeting.bound,
        alpha=estimator.submodel_alpha,
        tol=estimator.tol,
        max_passes=estimator.resolved_max_iter,
        targeted=targeted,
        mutation=mutation,
    )


def readings(targeting: Any) -> tuple[np.ndarray, np.ndarray]:
    """Every block's and effect's estimate and SE from a targeting outcome, in the order of
    :func:`block_names` then :func:`effect_names`; the SE is the engine's,
    ``sqrt(var(curve, ddof=1) / n)`` on unit-weight draws (NaN without a curve)."""
    psi = np.asarray(targeting.psi, dtype=float)
    estimates = np.array([*psi, *(psi[i] - psi[k] for i, k in contrasts())])
    if targeting.influence is None:
        return estimates, np.full(estimates.shape, np.nan)
    influence = np.asarray(targeting.influence, dtype=float)
    curves = np.column_stack(
        [influence, *(influence[:, i] - influence[:, k] for i, k in contrasts())]
    )
    return estimates, curves.std(axis=0, ddof=1) / np.sqrt(curves.shape[0])


@dataclass(frozen=True)
class Initial:
    """The initial fits of one draw, before any targeting: what both arms of the ``b``-tilt
    check read, so the one-step arm exists even when the targeting loop refuses."""

    estimator: MediationTMLE
    data: Any
    outcome: np.ndarray
    nuisance: Any
    pseudo: Any

    def target(
        self,
        *,
        targeted: bool = True,
        mutation: str = "",
        submodel: str = "weighted",
        max_passes: int | None = None,
    ) -> Any:
        """:func:`~cleverly.estimators._mediation_targeting.target_incremental` on these fits,
        with the engine's own settings; ``max_passes`` replaces the engine's cap (a replay)."""
        estimator = self.estimator
        return _mediation_targeting.target_incremental(
            self.data,
            self.outcome,
            self.nuisance,
            self.pseudo.oof,
            estimator._deltas(self.data),
            bound=resolve_g_bounds(estimator.g_bounds, self.data.n)[0],
            alpha=estimator.submodel_alpha,
            tol=estimator.tol,
            max_passes=estimator.resolved_max_iter if max_passes is None else max_passes,
            targeted=targeted,
            mutation=mutation,
            submodel=submodel,
        )

    def one_step(self) -> tuple[np.ndarray, np.ndarray]:
        """The one-step estimates ``(B,)`` and their centred influence curves ``(n, B)``."""
        initial = self.target(targeted=False)
        weights = np.asarray(self.data.weights, dtype=float)
        correction = np.average(initial.influence, axis=0, weights=weights)
        return np.asarray(initial.psi) + correction, np.asarray(initial.influence) - correction


def initial(
    law: Law, frame: pd.DataFrame, cell: str, *, seed: int, population: bool = False
) -> Initial:
    """The engine's initial fits of ``cell`` on ``frame``, as its ``fit`` makes them.

    A sample fit takes the bound at the frame's size (:func:`bound_at`), :data:`BOUND` at N.
    """
    bound = BOUND if population else bound_at(len(frame))
    estimator = engine(law, cell, seed=seed, population=population, bound=bound)
    data = static.mediation_data(law, frame)
    outcome = estimator._outcome(data)
    folds = draw_folds(data, estimator.n_folds, estimator.cross_fit, estimator.random_state)
    nuisance = fit_nuisances(data, outcome, estimator._learners(data), folds, ())
    return Initial(estimator, data, outcome, nuisance, fit_incremental_pseudo(data, nuisance))

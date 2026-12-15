r"""Cross-fitted nuisances of a mediation fit, under the fold rule of plan X5 2.3.

Five nuisances are fitted on each training fold ``T_j``: the propensity ``g(a | W)``, the
confounder mechanism ``q(1 | a, W)``, the mediated propensity ``h(a | M, W)``, the mediated
confounder mechanism ``r(1 | a, M, W)`` and the outcome regression ``b(a, z, M, W)``.  Each fold's
models are kept and predicted on every row, so that a fold's pseudo-outcomes can be built from
that fold's own models on its own training rows.  That is the fold rule: the pseudo-regression
``u_j`` of fold ``j`` regresses ``b_j(a', 1, M, W) - b_j(a', 0, M, W)``, built from fold ``j``'s
initial models on ``T_j``, on ``(A, W)``, and so never reads a validation row of fold ``j``.
:mod:`cleverly.estimators._mediation_targeting` applies the same rule to the pseudo-regression
``v``.  Building the pseudo-outcome from each row's own out-of-fold models instead would let
``u_j`` read ``V_j`` through the other folds' models (mutation M10).

An incremental fit (plan X5 2.3, IPSI) adds four pseudo-regressions under the same rule, in
:func:`fit_incremental_pseudo`: fold ``j`` regresses its own models' pseudo-outcomes on its own
training rows, :math:`\hat u_j(M, A, W) = \sum_z \hat b_j(A, z, M, W) \hat q_j(z \mid A, W)`
on ``(A, W)`` for :math:`\bar u_j`, :math:`\hat b_j(A, 1, M, W) - \hat b_j(A, 0, M, W)` on
``(A, W)`` for :math:`\Delta v_j`, :math:`\hat b_j(a, 1, M, W) - \hat b_j(a, 0, M, W)` on ``W``
for :math:`\Delta s_j(a)`, and :math:`\hat u_j(M, 1, W) - \hat u_j(M, 0, W)` on ``W`` for
:math:`q_{2,j}`, each predicted on every row.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._typing import FloatArray, IntArray
from ..data.mediation_data import MediationData
from ..learners._fitting import fit_learner, predict_mean, predict_probabilities
from ..learners.crossfit import Folds, make_folds

__all__ = [
    "IncrementalPseudo",
    "Learners",
    "MediationNuisance",
    "NuisanceView",
    "fit_incremental_pseudo",
    "fit_nuisances",
]


@dataclass(frozen=True)
class Learners:
    """The resolved learners of one fit.

    Parameters
    ----------
    treatment : estimator
        ``g(a | W)``.
    intermediate : estimator
        ``q(1 | a, W)``.
    mediated_treatment : estimator
        ``h(a | M, W)``.
    mediated_intermediate : estimator
        ``r(1 | a, M, W)``.
    outcome : estimator
        ``b(a, z, M, W)``.
    pseudo : estimator
        The pseudo-regressions ``u`` and ``v`` on ``(A, W)``.
    outcome_task : {"classification", "regression"}
        The outcome regression's task.
    """

    treatment: Any
    intermediate: Any
    mediated_treatment: Any
    mediated_intermediate: Any
    outcome: Any
    pseudo: Any
    outcome_task: Any


@dataclass(frozen=True)
class NuisanceView:
    """The predictions of one set of fitted models on every row.

    Parameters
    ----------
    g : ndarray
        ``(n, K)`` ``P(A = a | W)``.
    q : ndarray
        ``(n, K)`` ``P(Z = 1 | A = a, W)``; ones without a confounder.
    h : ndarray
        ``(n, K)`` ``P(A = a | M, W)``.
    r : ndarray
        ``(n, K)`` ``P(Z = 1 | A = a, M, W)``; ones without a confounder.
    b : ndarray
        ``(n, K, Z)`` ``b(a, z, M, W)`` on the ``[0, 1]`` scale; ``Z`` is 2 with a confounder
        and 1 without.
    """

    g: FloatArray
    q: FloatArray
    h: FloatArray
    r: FloatArray
    b: FloatArray

    def rows(self, index: IntArray) -> NuisanceView:
        """The view restricted to ``index``."""
        return NuisanceView(
            self.g[index], self.q[index], self.h[index], self.r[index], self.b[index]
        )


@dataclass(frozen=True)
class FoldModels:
    """The fitted models of one fold.

    Parameters
    ----------
    g : estimator
        The propensity model.
    q : estimator or None
        The confounder mechanism, or ``None`` without a confounder.
    h : estimator
        The mediated propensity.
    r : estimator or None
        The mediated confounder mechanism, or ``None`` without a confounder.
    b : estimator
        The outcome regression.
    u : dict
        The pseudo-regression ``u_j`` of each treated level ``a'``, keyed by its code;
        empty without a confounder.
    """

    g: Any
    q: Any
    h: Any
    r: Any
    b: Any
    u: dict[int, Any]


@dataclass(frozen=True)
class MediationNuisance:
    """Every fold's models and predictions, and each row's out-of-fold view.

    Parameters
    ----------
    folds : Folds
        The split; one fold holding every row for an in-sample fit.
    models : tuple of FoldModels
        Each fold's fitted models.
    views : tuple of NuisanceView
        Each fold's models predicted on every row.
    oof : NuisanceView
        Each row's prediction from the models of its own validation fold.
    du : tuple of ndarray
        Each fold's ``(n, B)`` difference ``u_j(1, W) - u_j(0, W)`` at the control level of
        each block, predicted on every row; zeros without a confounder.
    oof_du : ndarray
        ``(n, B)`` each row's ``du`` from its own fold.
    learners : Learners
        The learners the models were fitted with.
    """

    folds: Folds
    models: tuple[FoldModels, ...]
    views: tuple[NuisanceView, ...]
    oof: NuisanceView
    du: tuple[FloatArray, ...]
    oof_du: FloatArray
    learners: Learners

    def train_rows(self, fold: int) -> IntArray:
        """The training rows of ``fold``: every row for an in-sample fit."""
        if self.folds.n_folds == 1:
            return np.arange(self.folds.n)
        return np.flatnonzero(self.folds.assignment != fold)

    def validation_rows(self, fold: int) -> IntArray:
        """The validation rows of ``fold``."""
        return np.flatnonzero(self.folds.assignment == fold)


def arm_design(data: MediationData, codes: FloatArray, *blocks: FloatArray) -> FloatArray:
    """``[treatment indicators of codes, *blocks]``, the design every nuisance reads."""
    return np.column_stack([data.treatment_block(codes), *blocks])


class _ArmDesign:
    """One design ``[treatment indicators | *blocks]``, rewritten in place for each arm.

    Every design a mediation nuisance reads over the same blocks differs from the others
    only in its leading treatment-indicator columns. This holds one buffer, built once by
    :func:`arm_design` (so with its dtype and memory order), and :meth:`at` writes every
    column of the design at ``codes`` into it, so it equals ``arm_design(data, codes,
    *blocks)`` value for value and layout for layout while one design is held instead of one
    per arm (X136 B2a, X162-F2). Rewriting the blocks too, not only the indicators, means a
    learner that scales its prediction input in place (``StandardScaler(copy=False)``)
    cannot leak into the next design.

    The returned array is the buffer itself: a caller reads it, or trains on a gather of its
    rows (a copy), and copies out what it keeps before the next :meth:`at` call. The buffer
    is not safe to share across threads; a mediation fit runs its folds serially (it refuses
    ``n_jobs``).
    """

    def __init__(self, data: MediationData, *blocks: FloatArray) -> None:
        self._data = data
        self._blocks = [np.asarray(block).reshape(data.n, -1) for block in blocks]
        # Built by the same ``np.column_stack`` as :func:`arm_design`, so the buffer has its
        # dtype and its memory order too: Fortran-ordered covariates give a Fortran-ordered
        # design, and a learner's last bits can depend on the order.
        self._buffer = arm_design(data, np.zeros(data.n), *blocks)
        self._width = data.treatment_block(np.zeros(1)).shape[1]

    def at(self, codes: FloatArray, lead: FloatArray | None = None) -> FloatArray:
        """The design at treatment ``codes``: the shared buffer, rewritten.

        ``lead``, when given, takes the place of the first block (the confounder level of an
        outcome design evaluated at ``Z = z``).
        """
        n = self._data.n
        if not self._buffer.flags.writeable:
            # A learner may mark its prediction input read-only (CatBoost's ``predict`` does)
            # and keeps no hold on it once it returns, so the buffer, which owns its memory,
            # is made writable again; a view that cannot be is replaced by a copy.
            try:
                self._buffer.setflags(write=True)
            except ValueError:
                self._buffer = self._buffer.copy(order="K")
        self._buffer[:, : self._width] = self._data.treatment_block(codes).reshape(n, self._width)
        start = self._width
        for position, block in enumerate(self._blocks):
            stop = start + block.shape[1]
            source = block if lead is None or position else np.asarray(lead).reshape(n, -1)
            self._buffer[:, start:stop] = source
            start = stop
        return self._buffer


def _arms(data: MediationData, n: int) -> list[FloatArray]:
    return [np.full(n, float(code)) for code in data.arm_codes]


def draw_folds(data: MediationData, n_folds: int, cross_fit: bool, seed: int | None) -> Folds:
    """The split of a fit: stratified by treatment, or one fold holding every row."""
    if not cross_fit:
        return Folds(np.zeros(data.n, dtype=np.int64), 1)
    return make_folds(data.n, n_folds, stratify=data.treatment, random_state=seed)


def _fit(
    learner: Any, design: FloatArray, target: FloatArray, weights: FloatArray, rows: IntArray
) -> Any:
    # ``units`` names each training record's row, so a learner check's share wrapper keeps
    # one global set of rows across every role and fold (X130 Part D plan, sec. 2.4); every
    # other learner drops it.
    return fit_learner(
        learner,
        design[rows],
        target[rows],
        weights[rows],
        units=np.asarray(rows, dtype=np.int64),
        warn_unweighted=False,
    )


def _classes(target: FloatArray, task_classification: bool) -> FloatArray:
    if task_classification:
        return np.asarray(target).astype(int)
    return np.asarray(target, dtype=float)


def fit_fold(
    data: MediationData,
    outcome: FloatArray,
    learners: Learners,
    train: IntArray,
    treated_levels: Sequence[int],
) -> tuple[FoldModels, NuisanceView]:
    """Fit one fold's models on ``train`` and predict them on every row.

    Parameters
    ----------
    data : MediationData
        The data.
    outcome : ndarray
        The outcome on the ``[0, 1]`` scale.
    learners : Learners
        The resolved learners.
    train : ndarray
        The training rows.
    treated_levels : sequence of int
        The treated arm codes ``a'`` of the blocks, each of which gets a ``u`` regression.

    Returns
    -------
    tuple
        The fold's models and their predictions on every row.
    """
    n = data.n
    weights = np.asarray(data.weights, dtype=float)
    covariates = np.asarray(data.covariates, dtype=float)
    mediators = np.asarray(data.mediators, dtype=float)
    treatment = np.asarray(data.treatment, dtype=float)
    arms = _arms(data, n)
    classes = list(data.arm_codes)
    g_model = _fit(learners.treatment, covariates, treatment.astype(int), weights, train)
    g = predict_probabilities(g_model, covariates, classes)
    mw = np.column_stack([mediators, covariates])
    h_model = _fit(learners.mediated_treatment, mw, treatment.astype(int), weights, train)
    h = predict_probabilities(h_model, mw, classes)
    # One design per block set, rewritten for each arm, and released before the next set
    # is built: at most one design of the fold is held beside a training gather (X136 B2a).
    del mw
    z_obs = data.confounder
    if z_obs is not None:
        zt = np.asarray(z_obs, dtype=float)
        aw = _ArmDesign(data, covariates)
        q_model = _fit(learners.intermediate, aw.at(treatment), zt.astype(int), weights, train)
        q = np.column_stack([predict_mean(q_model, aw.at(a), "classification") for a in arms])
        del aw
        amw = _ArmDesign(data, mediators, covariates)
        r_model = _fit(
            learners.mediated_intermediate, amw.at(treatment), zt.astype(int), weights, train
        )
        r = np.column_stack([predict_mean(r_model, amw.at(a), "classification") for a in arms])
        del amw
        levels = [np.zeros(n), np.ones(n)]
        outcome_design = _ArmDesign(data, zt[:, None], mediators, covariates)
        observed_design = outcome_design.at(treatment, lead=zt)
    else:
        q_model = r_model = None
        q = r = np.ones((n, len(arms)))
        levels = [np.zeros(n)]
        outcome_design = _ArmDesign(data, mediators, covariates)
        observed_design = outcome_design.at(treatment)
    classification = learners.outcome_task == "classification"
    b_model = _fit(
        learners.outcome, observed_design, _classes(outcome, classification), weights, train
    )
    b = np.empty((n, len(arms), len(levels)))
    for k, a in enumerate(arms):
        for z, level in enumerate(levels):
            at_arm = outcome_design.at(a, lead=level) if z_obs is not None else outcome_design.at(a)
            b[:, k, z] = np.clip(predict_mean(b_model, at_arm, learners.outcome_task), 0.0, 1.0)
    del outcome_design, observed_design, at_arm
    view = NuisanceView(g=g, q=q, h=h, r=r, b=b)
    u_models: dict[int, Any] = {}
    if z_obs is not None:
        design = _ArmDesign(data, covariates).at(treatment)
        for treated_level in sorted(set(treated_levels)):
            target = b[:, treated_level, 1] - b[:, treated_level, 0]
            u_models[treated_level] = _fit(learners.pseudo, design, target, weights, train)
    return FoldModels(g_model, q_model, h_model, r_model, b_model, u_models), view


def predict_u(
    data: MediationData, model: FoldModels, blocks: Sequence[tuple[int, int]]
) -> FloatArray:
    """``(n, B)`` a fold's ``u(1, W) - u(0, W)`` at each block's control level, on every row."""
    n = data.n
    out = np.zeros((n, len(blocks)))
    if not model.u:
        return out
    design = _ArmDesign(data, np.asarray(data.covariates, dtype=float))
    for k, (treated, control) in enumerate(blocks):
        at = design.at(np.full(n, float(control)))
        out[:, k] = predict_mean(model.u[treated], at, "regression")
    return out


def out_of_fold(folds: Folds, arrays: Sequence[FloatArray]) -> FloatArray:
    """Each row's value from the array of its own validation fold."""
    out = np.array(arrays[0], dtype=float, copy=True)
    for fold in range(1, folds.n_folds):
        rows = folds.assignment == fold
        out[rows] = arrays[fold][rows]
    return out


def fit_nuisances(
    data: MediationData,
    outcome: FloatArray,
    learners: Learners,
    folds: Folds,
    blocks: Sequence[tuple[int, int]],
) -> MediationNuisance:
    """Fit every fold's models and ``u`` regressions, and assemble the out-of-fold view.

    Parameters
    ----------
    data : MediationData
        The data.
    outcome : ndarray
        The outcome on the ``[0, 1]`` scale.
    learners : Learners
        The resolved learners.
    folds : Folds
        The split.
    blocks : sequence of tuple of int
        The ``(a', a*)`` arm codes of each building block.

    Returns
    -------
    MediationNuisance
        The fitted nuisances.
    """
    models, views, du = [], [], []
    for fold in range(folds.n_folds):
        train = (
            np.arange(folds.n) if folds.n_folds == 1 else np.flatnonzero(folds.assignment != fold)
        )
        model, view = fit_fold(data, outcome, learners, train, [t for t, _ in blocks])
        models.append(model)
        views.append(view)
        du.append(predict_u(data, model, blocks))
    oof = NuisanceView(
        *(out_of_fold(folds, [getattr(view, name) for view in views]) for name in "gqhrb")
    )
    return MediationNuisance(
        folds=folds,
        models=tuple(models),
        views=tuple(views),
        oof=oof,
        du=tuple(du),
        oof_du=out_of_fold(folds, du),
        learners=learners,
    )


@dataclass(frozen=True)
class IncrementalPseudo:
    r"""The incremental pseudo-regressions of every fold, and each row's out-of-fold value.

    Parameters
    ----------
    ubar : tuple of ndarray
        Each fold's ``(n, 2)`` :math:`\bar u_j(a, W) = E[\hat u_j(M, a, W) \mid A = a, W]`,
        on ``[0, 1]``.
    dv : tuple of ndarray
        Each fold's ``(n, 2)`` :math:`\Delta v_j(a, W)`; zeros without a confounder.
    ds : tuple of ndarray
        Each fold's ``(n, 2)`` :math:`\Delta s_j(a, W)`, given ``W`` alone; zeros without a
        confounder.
    q2 : tuple of ndarray
        Each fold's ``(n,)`` :math:`q_{2,j}(W) = E[\hat u_j(M, 1, W) - \hat u_j(M, 0, W) \mid W]`.
    oof : dict
        Each row's value of ``ubar``, ``dv``, ``ds`` and ``q2`` from its own fold.
    """

    ubar: tuple[FloatArray, ...]
    dv: tuple[FloatArray, ...]
    ds: tuple[FloatArray, ...]
    q2: tuple[FloatArray, ...]
    oof: dict[str, FloatArray]


def plug_in_u(view: NuisanceView) -> FloatArray:
    r"""``(n, 2)`` :math:`u(M, a, W) = \sum_z b(a, z, M, W) q(z \mid a, W)` of a view."""
    if view.b.shape[2] == 1:
        return np.asarray(view.b[:, :, 0])
    return np.asarray(view.b[:, :, 1] * view.q + view.b[:, :, 0] * (1.0 - view.q))


def fit_incremental_pseudo(data: MediationData, nuisance: MediationNuisance) -> IncrementalPseudo:
    """Fit every fold's incremental pseudo-regressions by the fold rule of the module docstring.

    Parameters
    ----------
    data : MediationData
        The data, with a binary treatment.
    nuisance : MediationNuisance
        The fitted nuisances.

    Returns
    -------
    IncrementalPseudo
        The pseudo-regressions of every fold and each row's out-of-fold value.
    """
    n = data.n
    weights = np.asarray(data.weights, dtype=float)
    covariates = np.asarray(data.covariates, dtype=float)
    treatment = np.asarray(data.treatment, dtype=float)
    index = treatment.astype(int)
    rows = np.arange(n)
    learner = nuisance.learners.pseudo
    design = _ArmDesign(data, covariates)
    arms = _arms(data, n)
    has_z = data.confounder is not None
    out: dict[str, list[FloatArray]] = {"ubar": [], "dv": [], "ds": [], "q2": []}

    def fitted(design: FloatArray, target: FloatArray, train: IntArray) -> Any:
        return _fit(learner, design, target, weights, train)

    def at_arms(model: Any, low: float) -> FloatArray:
        return np.column_stack(
            [np.clip(predict_mean(model, design.at(a), "regression"), low, 1.0) for a in arms]
        )

    for fold in range(nuisance.folds.n_folds):
        train = nuisance.train_rows(fold)
        view = nuisance.views[fold]
        u = plug_in_u(view)
        out["ubar"].append(at_arms(fitted(design.at(treatment), u[rows, index], train), 0.0))
        q2_model = fitted(covariates, u[:, 1] - u[:, 0], train)
        out["q2"].append(np.clip(predict_mean(q2_model, covariates, "regression"), -1.0, 1.0))
        if has_z:
            diff = view.b[:, :, 1] - view.b[:, :, 0]
            out["dv"].append(at_arms(fitted(design.at(treatment), diff[rows, index], train), -1.0))
            out["ds"].append(
                np.column_stack(
                    [
                        np.clip(
                            predict_mean(
                                fitted(covariates, diff[:, a], train), covariates, "regression"
                            ),
                            -1.0,
                            1.0,
                        )
                        for a in range(len(arms))
                    ]
                )
            )
        else:
            out["dv"].append(np.zeros((n, len(arms))))
            out["ds"].append(np.zeros((n, len(arms))))
    return IncrementalPseudo(
        ubar=tuple(out["ubar"]),
        dv=tuple(out["dv"]),
        ds=tuple(out["ds"]),
        q2=tuple(out["q2"]),
        oof={name: out_of_fold(nuisance.folds, arrays) for name, arrays in out.items()},
    )

r"""The static mediation targeting step: the ``q``, ``b`` and ``v`` tilts of plan X5 2.3.

Every block :math:`\theta(a', a^*)` shares one fold draw and one set of initial nuisances.  The
tilts run in the order ``q`` then ``b`` then ``v``:

1. ``q``: a logistic submodel for :math:`q(1 \mid A, W)`, offset :math:`\operatorname{logit}
   \hat q`, no intercept, one column per block, :math:`H_Z^{(k)} = 1\{A = a'_k\} \Delta\hat
   u_k(W) / g(a'_k \mid W)`.  ``H_Z`` reads ``g`` and ``u`` only, which do not move, so one
   converged solve solves every ``q`` score.
2. ``b``: a logistic submodel for ``b``, one column per block,
   :math:`H_Y^{(k)} = 1\{A = a'_k\} \tilde q(Z \mid a'_k, W) h(a^*_k \mid M, W) / \{g(a^*_k
   \mid W) r(Z \mid a'_k, M, W) h(a'_k \mid M, W)\}`, read at the tilted :math:`\tilde q`.
   ``H_Y`` does not read ``b``, so one converged solve solves every ``b`` score, and in this
   order no iteration is needed.  The order ``b`` then ``q`` leaves the ``b`` score unsolved
   once ``q`` moves (mutation M8).
3. ``v``: each fold ``j`` regresses :math:`\tilde Y_{j} = \sum_z \tilde b_j(a'_k, z, M, W)
   \tilde q_j(z \mid a'_k, W)`, built from fold ``j``'s initial models and the pooled tilt
   coefficients on its training rows, on ``(A, W)``, and predicts it on its validation rows.
   Each block's ``v`` is then tilted along :math:`1\{A = a^*_k\} / g(a^*_k \mid W)` on its own
   pseudo-outcome, and :math:`\theta_k` is the mean of the tilted :math:`\tilde v(a^*_k, W)`.

``u`` is not recomputed after ``b`` moves; the influence curve reads the same ``u`` as ``H_Z``
(mutation M7 changes that).  Every multi-column tilt is solved in a rank-revealed basis
(:func:`rank_revealed_basis`), by the backtracking Newton of
:func:`~cleverly.fluctuation.iterative._newton_logistic`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .._typing import FloatArray
from ..data.mediation_data import MediationData
from ..fluctuation._score import relative_score, score_columns, score_scale
from ..fluctuation.iterative import _newton_logistic
from ..learners._fitting import fit_learner, predict_mean
from ..utils.bounds import expit, logit, shrink_probabilities
from ._mediation_nuisance import MediationNuisance, NuisanceView, arm_design, out_of_fold

__all__ = ["StaticTargeting", "TiltSolve", "rank_revealed_basis", "solve_tilt", "target_static"]

#: The inner Newton cap of every tilt.
INNER_MAX_ITER = 50


def rank_revealed_basis(columns: FloatArray) -> tuple[FloatArray, FloatArray]:
    """An orthonormal basis of the column span, at the rounding-level tolerance.

    The SVD of the ``(n, k)`` columns keeps the directions whose singular value exceeds
    ``max(n, k) * eps * s_max``, numpy's ``matrix_rank`` default: exactly zero and exactly
    coincident columns are dropped, and near-collinear directions that are not dependent are
    kept, so their scores are solved too.

    Parameters
    ----------
    columns : ndarray
        ``(n, k)`` tilt columns.

    Returns
    -------
    tuple of ndarray
        The ``(k, r)`` basis ``V`` (the tilt solves on ``columns @ V``), and the singular
        values over the largest.
    """
    if not np.any(columns):
        return np.zeros((columns.shape[1], 0)), np.zeros(columns.shape[1])
    _, singular, vt = np.linalg.svd(columns, full_matrices=False)
    keep = singular > max(columns.shape) * np.finfo(float).eps * singular[0]
    return vt[keep].T, singular / singular[0]


@dataclass(frozen=True)
class TiltSolve:
    """One solved tilt.

    Parameters
    ----------
    coefficients : ndarray
        ``(k,)`` the coefficients on the original columns.
    converged : bool
        Whether the inner solve met its tolerance.
    failure : str or None
        The inner solve's last code (``singular_hessian``, ``line_search_exhausted``,
        ``max_iter_reached``, ``nonfinite_step``), or ``None``.
    kept : int
        The directions the rank-revealed basis kept.
    score : ndarray
        ``(k,)`` the score of each original column at the solution, ``mean(w h (y - p))``.
    relative : float
        The largest score over its column's ``mean(|w h|)``, the package's relative rule.
    """

    coefficients: FloatArray
    converged: bool
    failure: str | None
    kept: int
    score: FloatArray
    relative: float


def solve_tilt(
    offset: FloatArray,
    columns: FloatArray,
    y: FloatArray,
    weights: FloatArray,
    *,
    tol: float,
    basis: FloatArray | None = None,
) -> TiltSolve:
    """Solve a logistic tilt with no intercept in the rank-revealed basis of its columns.

    Parameters
    ----------
    offset : ndarray
        ``(n,)`` the logit offset.
    columns : ndarray
        ``(n, k)`` the tilt columns.
    y : ndarray
        ``(n,)`` the outcome on ``[0, 1]``.
    weights : ndarray
        ``(n,)`` observation weights.
    tol : float
        The relative score the solve must reach: each column's score over its
        ``mean(|w h|)``, the rule the fit refuses by.
    basis : ndarray or None
        A ``(k, r)`` basis to solve in; ``None`` takes :func:`rank_revealed_basis`.

    Returns
    -------
    TiltSolve
        The solution and its scores on the original columns.
    """
    if basis is None:
        basis, _ = rank_revealed_basis(columns)
    reduced = columns @ basis
    mask = np.ones(y.shape[0], dtype=bool)
    # The Newton stop reads the reduced scores over the total weight.  An original column's
    # score is at most sqrt(r) times the largest reduced score, so on its gradient exit this
    # absolute stop meets the relative rule on the column with the smallest scale.  The
    # step-size exit does not; the fit's relative check refuses that case.
    scales = score_scale(columns, weights, mask)
    positive = scales[scales > 0.0]
    floor = float(positive.min()) if positive.size else 1.0
    inner = tol * floor * y.shape[0] / (float(np.sum(weights)) * np.sqrt(max(basis.shape[1], 1)))
    eps, converged, detail = _newton_logistic(
        reduced, y, offset, weights, max_iter=INNER_MAX_ITER, tol=inner
    )
    coefficients = basis @ eps
    fitted = expit(offset + columns @ coefficients)
    score = score_columns(y, fitted, columns, weights, mask)
    return TiltSolve(
        coefficients=coefficients,
        converged=bool(converged),
        failure=detail.failure,
        kept=int(basis.shape[1]),
        score=score,
        relative=relative_score(score, score_scale(columns, weights, mask)),
    )


@dataclass(frozen=True)
class StaticTargeting:
    """The targeted fit of every block.

    Parameters
    ----------
    psi : ndarray
        ``(B,)`` each block's estimate on the ``[0, 1]`` outcome scale.
    influence : ndarray
        ``(n, B)`` each block's influence curve at the targeted nuisances, same scale.
    tilts : dict
        Each solved tilt by name: ``"q"``, ``"b"`` and ``"v[k]"`` per block.
    bound : float
        The lower bound applied to ``g``, ``h`` and ``r``.
    final : dict
        The largest relative ``q`` and ``b`` score, recomputed after every tilt at the final
        ``q`` and ``b`` from the observed-data columns; each is solved only when the tilts
        are applied as they were solved and in the order ``q`` then ``b`` (mutations M5, M6
        and M8).
    folds_v : tuple
        Each fold's fitted ``v`` regression of each block, for the fold-dependency check.
    """

    psi: FloatArray
    influence: FloatArray
    tilts: dict[str, TiltSolve]
    bound: float
    final: dict[str, float]
    folds_v: tuple[tuple[object, ...], ...] = field(repr=False)


def _level(prob_one: FloatArray, z: FloatArray | int) -> FloatArray:
    """``P(Z = z)`` from ``P(Z = 1)``."""
    return np.where(np.asarray(z) == 1, prob_one, 1.0 - prob_one)


@dataclass(frozen=True)
class _Tilted:
    """A view's ``q`` and ``b`` after the pooled tilts, at every arm and level."""

    q: FloatArray
    b: FloatArray


class _Columns:
    """The clever covariates of every block on one view, at a fixed bound."""

    def __init__(
        self,
        view: NuisanceView,
        du: FloatArray,
        blocks: Sequence[tuple[int, int]],
        bound: float,
        has_z: bool,
    ) -> None:
        self.view = view
        self.du = du
        self.blocks = blocks
        self.bound = bound
        self.has_z = has_z
        self.g = np.maximum(view.g, bound)
        self.h = np.maximum(view.h, bound)

    def z_columns(self, arm: FloatArray) -> FloatArray:
        """``(n, B)`` :math:`H_Z` at treatment ``arm`` (per row)."""
        cols = [
            (arm == treated) / self.g[:, treated] * self.du[:, k]
            for k, (treated, _) in enumerate(self.blocks)
        ]
        return np.column_stack(cols)

    def outcome_columns(self, arm: FloatArray, z: FloatArray, q_tilde: FloatArray) -> FloatArray:
        """``(n, B)`` :math:`H_Y` at treatment ``arm`` and level ``z`` (per row)."""
        cols = []
        for treated, control in self.blocks:
            ratio: FloatArray | float
            if self.has_z:
                r = np.maximum(_level(self.view.r[:, treated], z), self.bound)
                ratio = _level(q_tilde[:, treated], z) / r
            else:
                ratio = 1.0
            cols.append(
                (arm == treated)
                * ratio
                * self.view.h[:, control]
                / (self.h[:, treated] * self.g[:, control])
            )
        return np.column_stack(cols)

    def observed_outcome_columns(
        self, treatment: FloatArray, z: FloatArray, q_tilde: FloatArray
    ) -> FloatArray:
        """``(n, B)`` :math:`H_Y` at the observed treatment and confounder of each row."""
        rows = np.arange(treatment.shape[0])
        index = treatment.astype(int)
        cols = []
        for treated, control in self.blocks:
            ratio: FloatArray | float = 1.0
            if self.has_z:
                r = np.maximum(_level(self.view.r[rows, index], z), self.bound)
                ratio = _level(q_tilde[rows, index], z) / r
            cols.append(
                (index == treated)
                * ratio
                * self.view.h[:, control]
                / (self.h[rows, index] * self.g[:, control])
            )
        return np.column_stack(cols)


def _final_relative(
    y: FloatArray, fitted: FloatArray, columns: FloatArray, weights: FloatArray
) -> float:
    mask = np.ones(y.shape[0], dtype=bool)
    score = score_columns(y, fitted, columns, weights, mask)
    return relative_score(score, score_scale(columns, weights, mask))


def _apply(
    columns: _Columns, beta_q: FloatArray, beta_b: FloatArray, alpha: float, n_arms: int
) -> _Tilted:
    """The tilted ``q`` and ``b`` of a view at every arm and level."""
    view = columns.view
    n = view.g.shape[0]
    q = np.array(view.q, copy=True)
    if columns.has_z:
        for a in range(n_arms):
            arm = np.full(n, float(a))
            offset = logit(shrink_probabilities(view.q[:, a], alpha))
            q[:, a] = expit(offset + columns.z_columns(arm) @ beta_q)
    b = np.empty_like(view.b)
    for a in range(n_arms):
        arm = np.full(n, float(a))
        for z in range(view.b.shape[2]):
            level = np.full(n, float(z))
            offset = logit(shrink_probabilities(view.b[:, a, z], alpha))
            b[:, a, z] = expit(offset + columns.outcome_columns(arm, level, q) @ beta_b)
    return _Tilted(q=q, b=b)


def _untilted(
    offset: FloatArray, columns: FloatArray, y: FloatArray, weights: FloatArray, *, tol: float
) -> TiltSolve:
    """A tilt held at zero, with its score at the offset."""
    del tol
    mask = np.ones(y.shape[0], dtype=bool)
    score = score_columns(y, expit(offset), columns, weights, mask)
    return TiltSolve(
        coefficients=np.zeros(columns.shape[1]),
        converged=False,
        failure=None,
        kept=0,
        score=score,
        relative=relative_score(score, score_scale(columns, weights, mask)),
    )


def _pseudo_outcome(tilted: _Tilted, treated: int, has_z: bool) -> FloatArray:
    r""":math:`\tilde Y = \sum_z \tilde b(a', z, M, W) \tilde q(z \mid a', W)`."""
    if not has_z:
        return np.asarray(tilted.b[:, treated, 0])
    return np.asarray(
        tilted.b[:, treated, 1] * tilted.q[:, treated]
        + tilted.b[:, treated, 0] * (1.0 - tilted.q[:, treated])
    )


def target_static(
    data: MediationData,
    outcome: FloatArray,
    nuisance: MediationNuisance,
    blocks: Sequence[tuple[int, int]],
    *,
    bound: float,
    alpha: float,
    tol: float,
    targeted: bool = True,
) -> StaticTargeting:
    """Target every block and return the estimates and influence curves.

    Parameters
    ----------
    data : MediationData
        The data.
    outcome : ndarray
        The outcome on the ``[0, 1]`` scale.
    nuisance : MediationNuisance
        The cross-fitted nuisances.
    blocks : sequence of tuple of int
        The ``(a', a*)`` arm codes of each block.
    bound : float
        The lower bound of ``g``, ``h`` and ``r``.
    alpha : float
        The shrink bound of every offset (``Targeting.submodel_alpha``).
    tol : float
        The tolerance of every inner solve.
    targeted : bool
        ``False`` holds every tilt at zero, which gives the untargeted plug-in on the same
        folds and initial models; the validation study's plug-in arm reads it.

    Returns
    -------
    StaticTargeting
        The estimates, influence curves and solved tilts.
    """
    solve = solve_tilt if targeted else _untilted
    n, n_arms = data.n, data.n_arms
    weights = np.asarray(data.weights, dtype=float)
    treatment = np.asarray(data.treatment, dtype=float)
    has_z = data.confounder is not None
    z_obs = np.asarray(data.confounder, dtype=float) if has_z else np.zeros(n)
    covariates = np.asarray(data.covariates, dtype=float)
    view = nuisance.oof
    pooled = _Columns(view, nuisance.oof_du, blocks, bound, has_z)
    tilts: dict[str, TiltSolve] = {}
    beta_q = np.zeros(len(blocks))
    if has_z:
        offset = logit(shrink_probabilities(view.q[np.arange(n), treatment.astype(int)], alpha))
        tilts["q"] = solve(offset, pooled.z_columns(treatment), z_obs, weights, tol=tol)
        beta_q = tilts["q"].coefficients
    q_tilde = _apply(pooled, beta_q, np.zeros(len(blocks)), alpha, n_arms).q
    index = treatment.astype(int)
    level = z_obs.astype(int)
    b_obs = view.b[np.arange(n), index, level]
    offset = logit(shrink_probabilities(b_obs, alpha))
    observed_columns = pooled.observed_outcome_columns(treatment, z_obs, q_tilde)
    tilts["b"] = solve(offset, observed_columns, outcome, weights, tol=tol)
    beta_b = tilts["b"].coefficients
    tilted = _apply(pooled, beta_q, beta_b, alpha, n_arms)
    # Each fold's pseudo-outcome is built from that fold's initial models and the pooled
    # coefficients, on its own training rows (plan 2.3 step 6).
    fold_tilted = [
        _apply(_Columns(fold_view, fold_du, blocks, bound, has_z), beta_q, beta_b, alpha, n_arms)
        for fold_view, fold_du in zip(nuisance.views, nuisance.du, strict=True)
    ]
    psi = np.empty(len(blocks))
    influence = np.empty((n, len(blocks)))
    v_fits: list[list[object]] = [[] for _ in range(nuisance.folds.n_folds)]
    b_tilde_obs = tilted.b[np.arange(n), index, level]
    final = {
        "b": _final_relative(
            outcome,
            b_tilde_obs,
            pooled.observed_outcome_columns(treatment, z_obs, tilted.q),
            weights,
        )
    }
    if has_z:
        final["q"] = _final_relative(
            z_obs, tilted.q[np.arange(n), index], pooled.z_columns(treatment), weights
        )
    for k, (treated, control) in enumerate(blocks):
        pseudo = _pseudo_outcome(tilted, treated, has_z)
        at_control = arm_design(data, np.full(n, float(control)), covariates)
        observed_design = arm_design(data, treatment, covariates)
        predictions = []
        for fold in range(nuisance.folds.n_folds):
            train = nuisance.train_rows(fold)
            target = _pseudo_outcome(fold_tilted[fold], treated, has_z)
            model = fit_learner(
                nuisance.learners.pseudo,
                observed_design[train],
                target[train],
                weights[train],
                warn_unweighted=False,
            )
            v_fits[fold].append(model)
            predictions.append(np.clip(predict_mean(model, at_control, "regression"), 0.0, 1.0))
        v_initial = shrink_probabilities(out_of_fold(nuisance.folds, predictions), alpha)
        column = ((treatment == control) / pooled.g[:, control])[:, None]
        tilts[f"v[{k}]"] = solve(logit(v_initial), column, pseudo, weights, tol=tol)
        e = tilts[f"v[{k}]"].coefficients[0]
        v_star = expit(logit(v_initial) + e / pooled.g[:, control])
        theta = float(np.average(v_star, weights=weights))
        h_y = observed_columns[:, k]
        z_term = (
            (treatment == treated)
            / pooled.g[:, treated]
            * nuisance.oof_du[:, k]
            * (z_obs - tilted.q[:, treated])
            if has_z
            else 0.0
        )
        influence[:, k] = (
            h_y * (outcome - b_tilde_obs)
            + z_term
            + column[:, 0] * (pseudo - v_star)
            + v_star
            - theta
        )
        psi[k] = theta
    return StaticTargeting(
        psi=psi,
        influence=influence,
        tilts=tilts,
        bound=bound,
        final=final,
        folds_v=tuple(tuple(fits) for fits in v_fits),
    )

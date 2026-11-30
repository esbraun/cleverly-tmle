r"""The static mediation targeting step: the ``q``, ``b`` and ``v`` tilts of plan X5 2.3.

Every block :math:`\theta(a', a^*)` shares one fold draw and one set of initial nuisances, and
has its own three tilts, each a single-column logistic submodel with no intercept, run in the
order ``q`` then ``b`` then ``v``:

1. ``q``: offset :math:`\operatorname{logit} \hat q` at the observed ``A``, the column
   :math:`1\{A = a'_k\} \operatorname{sign}(\Delta\hat u_k(W))` and the regression weight
   :math:`|H_Z^{(k)}|`, with :math:`H_Z^{(k)} = 1\{A = a'_k\} \Delta\hat u_k(W) / g(a'_k \mid
   W)`.  The weighted score equals the clever-covariate score :math:`\sum_i H_Z^{(k)} (Z_i -
   \tilde q_k)`, so the submodel solves the same equation as a tilt along :math:`H_Z^{(k)}`, but
   the column is bounded by one and the covariate's magnitude enters as a weight.  The weight
   reads ``g`` and ``u`` only, which do not move, so one converged solve solves the score.
2. ``b``: offset :math:`\operatorname{logit} \hat b`, the column :math:`1\{A = a'_k\}` and the
   weight :math:`H_Y^{(k)} = 1\{A = a'_k\} \tilde q_k(Z \mid a'_k, W) h(a^*_k \mid M, W) /
   \{g(a^*_k \mid W) r(Z \mid a'_k, M, W) h(a'_k \mid M, W)\} \ge 0`, read at the block's own
   :math:`\tilde q_k` and the observed ``Z``; :math:`\tilde b_k = \operatorname{expit}
   (\operatorname{logit} \hat b + \beta_{b,k})` at :math:`a'_k`, for both levels of ``z``.
   ``H_Y`` does not read ``b``, so one converged solve solves the score, and in this order no
   iteration is needed.  The order ``b`` then ``q`` leaves the ``b`` score unsolved once ``q``
   moves (mutation M8).
3. ``v``: each fold ``j`` regresses :math:`\tilde Y_{j} = \sum_z \tilde b_j(a'_k, z, M, W)
   \tilde q_j(z \mid a'_k, W)`, built from fold ``j``'s initial models and block ``k``'s pooled
   coefficients, on its training rows, on ``(A, W)``, and predicts it on its validation rows.
   The tilt has the column :math:`1\{A = a^*_k\}` and the weight :math:`1 / g(a^*_k \mid W)`,
   and :math:`\theta_k` is the mean of :math:`\operatorname{expit}(\operatorname{logit} \tilde
   v_k + \varepsilon_k)` at :math:`a^*_k`.

``u`` is not recomputed after ``b`` moves; the influence curve reads the same ``u`` as ``H_Z``
(mutation M7 changes that).  A tilt whose weighted column is zero on every row is skipped, with
coefficient and score zero.  Every tilt is solved by the backtracking Newton of
:func:`~cleverly.fluctuation.iterative._newton_logistic`; :func:`solve_tilt` and
:func:`rank_revealed_basis` also solve the multi-column tilts that share one basis.

``submodel="pooled"`` keeps the earlier submodel, one multi-column ``q`` tilt and one
multi-column ``b`` tilt over every block with the clever covariates as columns and no weight,
and a ``v`` tilt along :math:`1\{A = a^*_k\} / g(a^*_k \mid W)`.  It solves the same scores along
another path, and lets the rows with the largest density ratios absorb the tilt.  The fit never
selects it; it is the mutation arm M20 of the validation study's ``submodel_witness`` cell.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .._typing import FloatArray, IntArray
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
        Each solved tilt by name: ``"q[k]"``, ``"b[k]"`` and ``"v[k]"`` per block (``"q"`` and
        ``"b"`` for the pooled submodel's shared tilts).
    bound : float
        The lower bound applied to ``g``, ``h`` and ``r``.
    final : dict
        Each block's relative clever-covariate ``q`` and ``b`` score (``"q[k]"``, ``"b[k]"``),
        recomputed after every tilt at the block's final ``q`` and ``b``; each is solved only
        when the tilts are applied as they were solved and in the order ``q`` then ``b``
        (mutations M5, M6 and M8).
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
    """A view's ``q`` and ``b`` after one block's tilts, at every arm and level."""

    q: FloatArray
    b: FloatArray


class _Clever:
    """The clever covariates on one view, at a fixed bound."""

    def __init__(self, view: NuisanceView, du: FloatArray, bound: float, has_z: bool) -> None:
        self.view = view
        self.du = du
        self.bound = bound
        self.has_z = has_z
        self.g = np.maximum(view.g, bound)
        self.h = np.maximum(view.h, bound)

    def z(self, k: int, treated: int, arm: FloatArray) -> FloatArray:
        """``(n,)`` :math:`H_Z^{(k)}` at treatment ``arm`` (per row)."""
        return np.asarray((arm == treated) / self.g[:, treated] * self.du[:, k])

    def y(
        self, treated: int, control: int, arm: FloatArray, z: FloatArray, q: FloatArray
    ) -> FloatArray:
        """``(n,)`` :math:`H_Y` of block ``(treated, control)`` at ``arm`` and level ``z``."""
        rows = np.arange(arm.shape[0])
        index = arm.astype(int)
        ratio: FloatArray | float = 1.0
        if self.has_z:
            r = np.maximum(_level(self.view.r[rows, index], z), self.bound)
            ratio = _level(q[rows, index], z) / r
        return np.asarray(
            (index == treated)
            * ratio
            * self.view.h[:, control]
            / (self.h[rows, index] * self.g[:, control])
        )


def _q_direction(du: FloatArray) -> FloatArray:
    r"""The ``q`` column's sign, :math:`\operatorname{sign}(\Delta\hat u_k)` (mutation M6)."""
    return np.sign(du)


def _shrunk_logit(p: FloatArray, alpha: float) -> FloatArray:
    return logit(shrink_probabilities(p, alpha))


def _weighted_apply(
    view: NuisanceView,
    du: FloatArray,
    k: int,
    treated: int,
    beta: tuple[float, float],
    alpha: float,
    has_z: bool,
) -> _Tilted:
    """Block ``k``'s tilted ``q`` and ``b`` of a view: its two coefficients at arm ``a'_k``."""
    beta_q, beta_b = beta
    q = np.array(view.q, copy=True)
    if has_z:
        shift = np.zeros_like(q)
        shift[:, treated] = beta_q * _q_direction(du[:, k])
        q = expit(_shrunk_logit(view.q, alpha) + shift)
    shift_b = np.zeros_like(view.b)
    shift_b[:, treated, :] = beta_b
    return _Tilted(q=q, b=expit(_shrunk_logit(view.b, alpha) + shift_b))


def _pooled_apply(
    clever: _Clever,
    blocks: Sequence[tuple[int, int]],
    beta_q: FloatArray,
    beta_b: FloatArray,
    alpha: float,
) -> _Tilted:
    """The pooled submodel's tilted ``q`` and ``b`` of a view, shared by every block."""
    view = clever.view
    n, n_arms = view.g.shape
    q = np.array(view.q, copy=True)
    if clever.has_z:
        for a in range(n_arms):
            arm = np.full(n, float(a))
            columns = np.column_stack([clever.z(k, t, arm) for k, (t, _) in enumerate(blocks)])
            q[:, a] = expit(_shrunk_logit(view.q[:, a], alpha) + columns @ beta_q)
    b = np.empty_like(view.b)
    for a in range(n_arms):
        arm = np.full(n, float(a))
        for z in range(view.b.shape[2]):
            level = np.full(n, float(z))
            columns = np.column_stack([clever.y(t, c, arm, level, q) for t, c in blocks])
            b[:, a, z] = expit(_shrunk_logit(view.b[:, a, z], alpha) + columns @ beta_b)
    return _Tilted(q=q, b=b)


def _held(
    offset: FloatArray, columns: FloatArray, y: FloatArray, weights: FloatArray, at: FloatArray
) -> TiltSolve:
    """A tilt held at the coefficients ``at``, with its score there."""
    mask = np.ones(y.shape[0], dtype=bool)
    score = score_columns(y, expit(offset + columns @ at), columns, weights, mask)
    return TiltSolve(
        coefficients=np.asarray(at, dtype=float),
        converged=False,
        failure=None,
        kept=0,
        score=score,
        relative=relative_score(score, score_scale(columns, weights, mask)),
    )


def _final_relative(
    y: FloatArray, fitted: FloatArray, column: FloatArray, weights: FloatArray
) -> float:
    """The relative clever-covariate score of one column at the final fit."""
    mask = np.ones(y.shape[0], dtype=bool)
    score = score_columns(y, fitted, column[:, None], weights, mask)
    return relative_score(score, score_scale(column[:, None], weights, mask))


def _pseudo_outcome(tilted: _Tilted, treated: int, has_z: bool) -> FloatArray:
    r""":math:`\tilde Y = \sum_z \tilde b(a', z, M, W) \tilde q(z \mid a', W)`."""
    if not has_z:
        return np.asarray(tilted.b[:, treated, 0])
    return np.asarray(
        tilted.b[:, treated, 1] * tilted.q[:, treated]
        + tilted.b[:, treated, 0] * (1.0 - tilted.q[:, treated])
    )


#: A tilt solver: ``(name, offset, columns, y, weights) -> TiltSolve``.
_Solver = Callable[[str, FloatArray, FloatArray, FloatArray, FloatArray], TiltSolve]

#: Block ``k``'s tilted ``q`` and ``b`` on a view: ``(k, view, du) -> _Tilted``.
_Applier = Callable[[int, NuisanceView, FloatArray], _Tilted]


@dataclass(frozen=True)
class _Observed:
    """The observed rows every tilt reads."""

    outcome: FloatArray
    weights: FloatArray
    treatment: FloatArray
    z: FloatArray
    has_z: bool

    @property
    def index(self) -> IntArray:
        """Each row's treatment code."""
        return self.treatment.astype(int)


def _weighted_tilts(
    obs: _Observed,
    clever: _Clever,
    blocks: Sequence[tuple[int, int]],
    alpha: float,
    run: _Solver,
) -> tuple[dict[str, TiltSolve], _Applier]:
    """The per-block single-column weighted ``q`` and ``b`` tilts (plan 2.3 steps 3 and 4)."""
    view = clever.view
    rows = np.arange(obs.treatment.shape[0])
    at_treated = obs.index
    tilts: dict[str, TiltSolve] = {}
    beta: list[tuple[float, float]] = []
    for k, (treated, control) in enumerate(blocks):
        indicator = (at_treated == treated).astype(float)
        beta_q = 0.0
        if obs.has_z:
            h_z = clever.z(k, treated, obs.treatment)
            column = indicator * _q_direction(clever.du[:, k])
            offset = _shrunk_logit(view.q[rows, at_treated], alpha)
            tilts[f"q[{k}]"] = run(
                f"q[{k}]", offset, column[:, None], obs.z, obs.weights * np.abs(h_z)
            )
            beta_q = float(tilts[f"q[{k}]"].coefficients[0])
        q_k = _weighted_apply(view, clever.du, k, treated, (beta_q, 0.0), alpha, obs.has_z).q
        h_y = clever.y(treated, control, obs.treatment, obs.z, q_k)
        offset = _shrunk_logit(view.b[rows, at_treated, obs.z.astype(int)], alpha)
        weight = obs.weights * h_y
        tilts[f"b[{k}]"] = run(f"b[{k}]", offset, indicator[:, None], obs.outcome, weight)
        beta.append((beta_q, float(tilts[f"b[{k}]"].coefficients[0])))

    def apply(k: int, fold_view: NuisanceView, du: FloatArray) -> _Tilted:
        return _weighted_apply(fold_view, du, k, blocks[k][0], beta[k], alpha, obs.has_z)

    return tilts, apply


def _pooled_tilts(
    obs: _Observed,
    clever: _Clever,
    blocks: Sequence[tuple[int, int]],
    alpha: float,
    run: _Solver,
) -> tuple[dict[str, TiltSolve], _Applier]:
    """The pooled multi-column ``q`` and ``b`` tilts, unweighted (mutation M20)."""
    view = clever.view
    rows = np.arange(obs.treatment.shape[0])
    tilts: dict[str, TiltSolve] = {}
    beta_q = np.zeros(len(blocks))
    if obs.has_z:
        columns = np.column_stack(
            [clever.z(k, t, obs.treatment) for k, (t, _) in enumerate(blocks)]
        )
        offset = _shrunk_logit(view.q[rows, obs.index], alpha)
        tilts["q"] = run("q", offset, columns, obs.z, obs.weights)
        beta_q = tilts["q"].coefficients
    q_tilde = _pooled_apply(clever, blocks, beta_q, np.zeros(len(blocks)), alpha).q
    columns = np.column_stack([clever.y(t, c, obs.treatment, obs.z, q_tilde) for t, c in blocks])
    offset = _shrunk_logit(view.b[rows, obs.index, obs.z.astype(int)], alpha)
    tilts["b"] = run("b", offset, columns, obs.outcome, obs.weights)
    beta_b = tilts["b"].coefficients
    bound, has_z = clever.bound, clever.has_z

    def apply(k: int, fold_view: NuisanceView, du: FloatArray) -> _Tilted:
        del k
        return _pooled_apply(_Clever(fold_view, du, bound, has_z), blocks, beta_q, beta_b, alpha)

    return tilts, apply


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
    submodel: Literal["weighted", "pooled"] = "weighted",
    pinned: Mapping[str, FloatArray] | None = None,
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
    submodel : {"weighted", "pooled"}
        ``"weighted"``, the fit's submodel, or the pooled one of the module docstring, which
        only the mutation control M20 reads.
    pinned : mapping or None
        Tilts held at the given coefficients by name, instead of solved; for the
        fold-dependency test of plan 4.1, which pins every ``q[k]`` and ``b[k]``.

    Returns
    -------
    StaticTargeting
        The estimates, influence curves and solved tilts.
    """
    n = data.n
    weights = np.asarray(data.weights, dtype=float)
    treatment = np.asarray(data.treatment, dtype=float)
    has_z = data.confounder is not None
    z_obs = np.asarray(data.confounder, dtype=float) if has_z else np.zeros(n)
    covariates = np.asarray(data.covariates, dtype=float)
    obs = _Observed(outcome=outcome, weights=weights, treatment=treatment, z=z_obs, has_z=has_z)
    view = nuisance.oof
    clever = _Clever(view, nuisance.oof_du, bound, has_z)

    def run(
        name: str, offset: FloatArray, columns: FloatArray, y: FloatArray, w: FloatArray
    ) -> TiltSolve:
        if pinned is not None and name in pinned:
            return _held(offset, columns, y, w, np.atleast_1d(pinned[name]))
        if not targeted:
            return _held(offset, columns, y, w, np.zeros(columns.shape[1]))
        if not np.any(columns * w[:, None]):
            # A zero weighted column: nothing to solve, and the score is identically zero.
            zeros = np.zeros(columns.shape[1])
            return TiltSolve(zeros, True, None, 0, zeros, 0.0)
        return solve_tilt(offset, columns, y, w, tol=tol)

    qb_tilts = _pooled_tilts if submodel == "pooled" else _weighted_tilts
    tilts, applied = qb_tilts(obs, clever, blocks, alpha, run)
    index = treatment.astype(int)
    level = z_obs.astype(int)
    rows = np.arange(n)
    psi = np.empty(len(blocks))
    influence = np.empty((n, len(blocks)))
    final: dict[str, float] = {}
    v_fits: list[list[object]] = [[] for _ in range(nuisance.folds.n_folds)]
    observed_design = arm_design(data, treatment, covariates)
    for k, (treated, control) in enumerate(blocks):
        tilted = applied(k, view, nuisance.oof_du)
        pseudo = _pseudo_outcome(tilted, treated, has_z)
        at_control = arm_design(data, np.full(n, float(control)), covariates)
        predictions = []
        for fold in range(nuisance.folds.n_folds):
            # Fold j's pseudo-outcome: its own initial models and block k's pooled
            # coefficients, on its own training rows (plan 2.3 step 6).
            train = nuisance.train_rows(fold)
            fold_tilted = applied(k, nuisance.views[fold], nuisance.du[fold])
            target = _pseudo_outcome(fold_tilted, treated, has_z)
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
        clever_v = (treatment == control) / clever.g[:, control]
        if submodel == "pooled":
            tilts[f"v[{k}]"] = run(f"v[{k}]", logit(v_initial), clever_v[:, None], pseudo, weights)
            e = tilts[f"v[{k}]"].coefficients[0]
            v_star = expit(logit(v_initial) + e / clever.g[:, control])
        else:
            indicator = (treatment == control).astype(float)[:, None]
            tilts[f"v[{k}]"] = run(
                f"v[{k}]", logit(v_initial), indicator, pseudo, weights / clever.g[:, control]
            )
            v_star = expit(logit(v_initial) + tilts[f"v[{k}]"].coefficients[0])
        theta = float(np.average(v_star, weights=weights))
        b_tilde_obs = tilted.b[rows, index, level]
        h_y = clever.y(treated, control, treatment, z_obs, tilted.q)
        final[f"b[{k}]"] = _final_relative(outcome, b_tilde_obs, h_y, weights)
        z_term: FloatArray | float = 0.0
        if has_z:
            h_z = clever.z(k, treated, treatment)
            final[f"q[{k}]"] = _final_relative(z_obs, tilted.q[rows, index], h_z, weights)
            z_term = (
                (treatment == treated)
                / clever.g[:, treated]
                * nuisance.oof_du[:, k]
                * (z_obs - tilted.q[:, treated])
            )
        influence[:, k] = (
            h_y * (outcome - b_tilde_obs) + z_term + clever_v * (pseudo - v_star) + v_star - theta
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

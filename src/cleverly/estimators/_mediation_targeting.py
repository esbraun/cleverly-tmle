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

The incremental loop (:func:`target_incremental`) shares one multi-column ``g`` tilt over every
block, whose columns are bounded, and gives each block its own :math:`\bar u`, ``q`` and ``b``
tilt, the ``b`` tilt weighted by its clever covariate as the static ``b`` tilts are.  Its
``submodel="pooled"`` keeps one multi-column :math:`\bar u`, ``q`` and ``b`` tilt over every
block (mutation M21), the form the declared ``b``-tilt check found under-covering.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from .._typing import FloatArray, IntArray
from ..data.mediation_data import MediationData
from ..exceptions import DataError
from ..fluctuation._score import finite_root, relative_score, score_columns, score_scale
from ..fluctuation.iterative import _newton_logistic
from ..inference._hidden import Node, PolicyRecord, Population
from ..learners._fitting import fit_learner, predict_mean
from ..utils.bounds import OUTCOME_FLOOR_CAP, OutcomeFloor, expit, logit, resolve_outcome_floor
from ._mediation_nuisance import MediationNuisance, NuisanceView, _ArmDesign, out_of_fold

__all__ = [
    "IncrementalTargeting",
    "StaticTargeting",
    "TiltSolve",
    "incremental_blocks",
    "rank_revealed_basis",
    "record_codes",
    "solve_tilt",
    "target_incremental",
    "target_static",
]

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
        ``max_iter_reached``, ``nonfinite_step``, ``separation_suspected``), or ``None``.
    kept : int
        The directions the rank-revealed basis kept.
    score : ndarray
        ``(k,)`` the score of each original column at the solution, ``mean(w h (y - p))``.
    relative : float
        The largest score over its column's ``mean(|w h|)``, the package's relative rule.
    iterations : int
        The inner Newton steps taken, at most :data:`INNER_MAX_ITER`.
    """

    coefficients: FloatArray
    converged: bool
    failure: str | None
    kept: int
    score: FloatArray
    relative: float
    iterations: int = 0


def solve_tilt(
    offset: FloatArray,
    columns: FloatArray,
    y: FloatArray,
    weights: FloatArray,
    *,
    tol: float,
    basis: FloatArray | None = None,
    check_root: bool = False,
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
    check_root : bool
        Whether a solve must also have a finite solution
        (:func:`~cleverly.fluctuation._score.finite_root`).  The logits carry no clip after
        the start, so a score can fall below any tolerance on the way to infinity.  A failed
        check sets ``converged`` to ``False`` and ``failure`` to ``"separation_suspected"``.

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
    rooted = not check_root or finite_root(reduced, y, weights, expit(offset), fitted)
    return TiltSolve(
        coefficients=coefficients,
        converged=bool(converged) and rooted,
        failure=detail.failure if rooted else "separation_suspected",
        kept=int(basis.shape[1]),
        score=score,
        relative=relative_score(score, score_scale(columns, weights, mask)),
        iterations=int(detail.iterations),
    )


def no_solution(names: Sequence[str]) -> str:
    """The refusal of tilts whose score equation has no finite solution."""
    return (
        f"the {', '.join(names)} score equation(s) have no finite solution on this sample: the "
        "clever covariate separates the outcomes, usually because an arm has too few events. "
        "Collapse rare levels, or use a sample with more events in each arm"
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
    floors : MediationFloors
        The interval each tilt's offsets started in.
    folds_v : tuple
        Each fold's fitted ``v`` regression of each block, for the fold-dependency check.
    v_target : ndarray or None
        ``(n, B)`` each row's ``v`` pseudo-outcome of block ``k`` from its own validation
        fold's models (the target the fold's ``v`` regression was trained against on the other
        rows), which the learner checks' tested slope reads (X130 Part D plan, sec. 2.3).
    v_observed : ndarray or None
        ``(n, B)`` each row's out-of-fold ``v`` prediction at its own ``(A, W)``, before any
        bound.
    """

    psi: FloatArray
    influence: FloatArray
    tilts: dict[str, TiltSolve]
    bound: float
    final: dict[str, float]
    floors: MediationFloors
    folds_v: tuple[tuple[object, ...], ...] = field(repr=False)
    v_target: FloatArray | None = field(default=None, repr=False)
    _records: tuple[PolicyRecord, ...] = field(default=(), repr=False, compare=False)
    v_observed: FloatArray | None = field(default=None, repr=False)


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


def _shrunk_logit(p: FloatArray, floor: OutcomeFloor) -> FloatArray:
    return logit(floor.start(p))


@dataclass(frozen=True)
class MediationFloors:
    """The interval each tilt's offsets start in.  No tilt is clipped after a step.

    Parameters
    ----------
    q : OutcomeFloor
        The interval of the confounder probability, from the confounder.
    b : OutcomeFloor
        The interval of the outcome regression, from the outcome.
    v : tuple of OutcomeFloor
        The interval of each regression of a pseudo-outcome, from that pseudo-outcome: one
        per block, or the one of ``ubar`` for incremental effects.
    """

    q: OutcomeFloor
    b: OutcomeFloor
    v: tuple[OutcomeFloor, ...] = ()

    @property
    def few_events(self) -> bool:
        """Whether a clipped fit rests on fewer than ten effective events or residuals."""
        return any(floor.few_events for floor in (self.q, self.b, *self.v))


def _arm_floor(
    alpha: float | str,
    y: FloatArray,
    initial: FloatArray,
    weights: FloatArray,
    treatment: FloatArray,
) -> OutcomeFloor:
    """The interval of one regression, with each observed arm as a group."""
    return resolve_outcome_floor(
        alpha, y, initial, weights, groups=[treatment == arm for arm in np.unique(treatment)]
    )


def mechanism_margin(alpha: float | str) -> OutcomeFloor:
    """The interval of ``g`` in the incremental loop, which no outcome bears on."""
    return OutcomeFloor.fixed(1.0 - OUTCOME_FLOOR_CAP if alpha == "auto" else float(alpha))


def _weighted_apply(
    view: NuisanceView,
    du: FloatArray,
    k: int,
    treated: int,
    beta: tuple[float, float],
    floors: MediationFloors,
    has_z: bool,
) -> _Tilted:
    """Block ``k``'s tilted ``q`` and ``b`` of a view: its two coefficients at arm ``a'_k``."""
    beta_q, beta_b = beta
    q = np.array(view.q, copy=True)
    if has_z:
        shift = np.zeros_like(q)
        shift[:, treated] = beta_q * _q_direction(du[:, k])
        q = expit(_shrunk_logit(view.q, floors.q) + shift)
    shift_b = np.zeros_like(view.b)
    shift_b[:, treated, :] = beta_b
    return _Tilted(q=q, b=expit(_shrunk_logit(view.b, floors.b) + shift_b))


def _pooled_apply(
    clever: _Clever,
    blocks: Sequence[tuple[int, int]],
    beta_q: FloatArray,
    beta_b: FloatArray,
    floors: MediationFloors,
) -> _Tilted:
    """The pooled submodel's tilted ``q`` and ``b`` of a view, shared by every block."""
    view = clever.view
    n, n_arms = view.g.shape
    q = np.array(view.q, copy=True)
    if clever.has_z:
        for a in range(n_arms):
            arm = np.full(n, float(a))
            columns = np.column_stack([clever.z(k, t, arm) for k, (t, _) in enumerate(blocks)])
            q[:, a] = expit(_shrunk_logit(view.q[:, a], floors.q) + columns @ beta_q)
    b = np.empty_like(view.b)
    for a in range(n_arms):
        arm = np.full(n, float(a))
        for z in range(view.b.shape[2]):
            level = np.full(n, float(z))
            columns = np.column_stack([clever.y(t, c, arm, level, q) for t, c in blocks])
            b[:, a, z] = expit(_shrunk_logit(view.b[:, a, z], floors.b) + columns @ beta_b)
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
    floors: MediationFloors,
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
            offset = _shrunk_logit(view.q[rows, at_treated], floors.q)
            tilts[f"q[{k}]"] = run(
                f"q[{k}]", offset, column[:, None], obs.z, obs.weights * np.abs(h_z)
            )
            beta_q = float(tilts[f"q[{k}]"].coefficients[0])
        q_k = _weighted_apply(view, clever.du, k, treated, (beta_q, 0.0), floors, obs.has_z).q
        h_y = clever.y(treated, control, obs.treatment, obs.z, q_k)
        offset = _shrunk_logit(view.b[rows, at_treated, obs.z.astype(int)], floors.b)
        weight = obs.weights * h_y
        tilts[f"b[{k}]"] = run(f"b[{k}]", offset, indicator[:, None], obs.outcome, weight)
        beta.append((beta_q, float(tilts[f"b[{k}]"].coefficients[0])))

    def apply(k: int, fold_view: NuisanceView, du: FloatArray) -> _Tilted:
        return _weighted_apply(fold_view, du, k, blocks[k][0], beta[k], floors, obs.has_z)

    return tilts, apply


def _pooled_tilts(
    obs: _Observed,
    clever: _Clever,
    blocks: Sequence[tuple[int, int]],
    floors: MediationFloors,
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
        offset = _shrunk_logit(view.q[rows, obs.index], floors.q)
        tilts["q"] = run("q", offset, columns, obs.z, obs.weights)
        beta_q = tilts["q"].coefficients
    q_tilde = _pooled_apply(clever, blocks, beta_q, np.zeros(len(blocks)), floors).q
    columns = np.column_stack([clever.y(t, c, obs.treatment, obs.z, q_tilde) for t, c in blocks])
    offset = _shrunk_logit(view.b[rows, obs.index, obs.z.astype(int)], floors.b)
    tilts["b"] = run("b", offset, columns, obs.outcome, obs.weights)
    beta_b = tilts["b"].coefficients
    bound, has_z = clever.bound, clever.has_z

    def apply(k: int, fold_view: NuisanceView, du: FloatArray) -> _Tilted:
        del k
        return _pooled_apply(_Clever(fold_view, du, bound, has_z), blocks, beta_q, beta_b, floors)

    return tilts, apply


def _block_record(
    weights: FloatArray,
    outcome: FloatArray,
    h: FloatArray,
    prediction: FloatArray,
    targeted: FloatArray,
) -> PolicyRecord:
    """Only the observed outcome contributes to a hidden cut."""
    n = len(weights)
    unit = np.ones((n, 1))
    node = Node(np.zeros(n, dtype=np.int64), unit, unit, weights > 0, continuous=True)
    population = Population(np.arange(n), weights, outcome, (1, "mediation"), (node,))
    return PolicyRecord(population, (h[:, None],), (prediction[:, None],), (outcome - targeted,))


def target_static(
    data: MediationData,
    outcome: FloatArray,
    nuisance: MediationNuisance,
    blocks: Sequence[tuple[int, int]],
    *,
    bound: float,
    alpha: float | str,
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
    alpha : float or "auto"
        The bound of every offset (``Targeting.submodel_alpha``).  ``"auto"`` resolves an
        interval for ``q``, for ``b`` and for each ``v`` from its own outcome.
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
        return solve_tilt(offset, columns, y, w, tol=tol, check_root=alpha == "auto")

    qb_tilts = _pooled_tilts if submodel == "pooled" else _weighted_tilts
    index = treatment.astype(int)
    level = z_obs.astype(int)
    rows = np.arange(n)
    # Resolved once, on the out-of-fold rows, and used for every fold's view too.
    floors = MediationFloors(
        q=_arm_floor(alpha, z_obs, view.q[rows, index], weights, treatment),
        b=_arm_floor(alpha, outcome, view.b[rows, index, level], weights, treatment),
    )
    records = []
    v_floors: list[OutcomeFloor] = []
    tilts, applied = qb_tilts(obs, clever, blocks, floors, run)
    psi = np.empty(len(blocks))
    influence = np.empty((n, len(blocks)))
    final: dict[str, float] = {}
    v_fits: list[list[object]] = [[] for _ in range(nuisance.folds.n_folds)]
    # One design, rewritten between the observed and the control arm: the observed
    # design and each block's control design differ only in the treatment columns (X136 B2a).
    design = _ArmDesign(data, covariates)
    v_target = np.empty((n, len(blocks)))
    v_observed = np.empty((n, len(blocks)))
    for k, (treated, control) in enumerate(blocks):
        tilted = applied(k, view, nuisance.oof_du)
        pseudo = _pseudo_outcome(tilted, treated, has_z)
        control_codes = np.full(n, float(control))
        predictions = []
        targets: list[FloatArray] = []
        observed_predictions: list[FloatArray] = []
        for fold in range(nuisance.folds.n_folds):
            # Fold j's pseudo-outcome: its own initial models and block k's pooled
            # coefficients, on its own training rows (plan 2.3 step 6).
            train = nuisance.train_rows(fold)
            fold_tilted = applied(k, nuisance.views[fold], nuisance.du[fold])
            target = _pseudo_outcome(fold_tilted, treated, has_z)
            model = fit_learner(
                nuisance.learners.pseudo,
                design.at(treatment)[train],
                target[train],
                weights[train],
                units=np.asarray(train, dtype=np.int64),
                warn_unweighted=False,
            )
            v_fits[fold].append(model)
            predictions.append(
                np.clip(predict_mean(model, design.at(control_codes), "regression"), 0.0, 1.0)
            )
            targets.append(target)
            # A copy: a learner may return a view of its input, and the next ``at`` call
            # rewrites the buffer (``np.clip`` above already copies).
            observed_predictions.append(
                np.array(predict_mean(model, design.at(treatment), "regression"), copy=True)
            )
        v_target[:, k] = out_of_fold(nuisance.folds, targets)
        v_observed[:, k] = out_of_fold(nuisance.folds, observed_predictions)
        v_raw = out_of_fold(nuisance.folds, predictions)
        v_floors.append(
            resolve_outcome_floor(alpha, pseudo, v_raw, weights, groups=[treatment == control])
        )
        v_initial = v_floors[k].start(v_raw)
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
        records.append(
            _block_record(weights, outcome, h_y, view.b[rows, index, level], b_tilde_obs)
        )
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
        floors=replace(floors, v=tuple(v_floors)),
        folds_v=tuple(tuple(fits) for fits in v_fits),
        _records=tuple(records),
        v_target=v_target,
        v_observed=v_observed,
    )


# --------------------------------------------------------------------------- IPSI

#: The passes of the incremental loop when ``Targeting.max_iter`` is left at its default.
INCREMENTAL_MAX_PASSES = 2000

#: The tilts of one incremental pass, in order.
INCREMENTAL_TILTS = ("g", "u", "q", "b")


@dataclass(frozen=True)
class IncrementalTargeting:
    r"""The targeted fit of every incremental block.

    Parameters
    ----------
    psi : ndarray
        ``(B,)`` each block's estimate on the ``[0, 1]`` outcome scale, in the order of
        :func:`incremental_blocks`.
    influence : ndarray
        ``(n, B)`` each block's influence curve at the targeted nuisances, same scale.
    tilts : dict
        The last pass's solve of each tilt, by name (``"g"``, ``"u"``, ``"q"``, ``"b"``).
    final : dict
        Each tilt's largest relative score at the final nuisances, the loop's stopping rule.
    passes : int
        The passes run.
    codes : dict
        Each tilt's inner-solve codes over every pass, counted per code.
    bound : float
        The lower bound applied to ``h`` and ``r``; ``g`` is not truncated.
    floors : MediationFloors
        The interval the offsets of ``ubar`` (its ``v``), ``q`` and ``b`` started in.
    state : object or None
        The final logits of ``g`` and each slot's :math:`\bar u`, ``q`` and ``b``, kept for
        the tests of the submodel's form.
    inner : dict
        Each tilt's largest count of inner Newton steps over every pass; a count of
        :data:`INNER_MAX_ITER` means a solve reached the inner cap.
    """

    psi: FloatArray
    influence: FloatArray
    tilts: dict[str, TiltSolve]
    final: dict[str, float]
    passes: int
    codes: dict[str, dict[str, int]]
    bound: float
    floors: MediationFloors
    state: object | None = field(default=None, repr=False, compare=False)
    _records: tuple[PolicyRecord, ...] = field(default=(), repr=False, compare=False)
    inner: dict[str, int] = field(default_factory=dict, compare=False)


def incremental_blocks(deltas: Sequence[float]) -> tuple[tuple[float, int], ...]:
    r"""The blocks ``(delta, which)``: :math:`\theta_{1,0}`, then per ``delta``
    :math:`\theta_{1,\delta}` (``which=1``) and :math:`\theta_{2,\delta}` (``which=2``).
    """
    return ((1.0, 1), *((float(delta), which) for delta in deltas for which in (1, 2)))


def record_codes(codes: dict[str, dict[str, int]], name: str, solve: TiltSolve) -> None:
    """Count an inner solve's code under its tilt; a code never ends the fit.

    Only a non-finite step refuses, and the loop checks that itself; ``singular_hessian``
    on a converged, ill-conditioned solve, ``max_iter_reached`` and
    ``line_search_exhausted`` are recorded here and the next pass resumes.

    Parameters
    ----------
    codes : dict
        The counts, updated in place.
    name : str
        The tilt.
    solve : TiltSolve
        The inner solve.
    """
    if solve.failure is not None:
        tally = codes.setdefault(name, {})
        tally[solve.failure] = tally.get(solve.failure, 0) + 1


def _shifted(g1: FloatArray, delta: float) -> tuple[FloatArray, FloatArray]:
    r""":math:`g_\delta(1 \mid W)` and :math:`D_\delta(W)^2`."""
    denominator = delta * g1 + 1.0 - g1
    return delta * g1 / denominator, denominator**2


def _jd(g1: FloatArray, delta: float) -> FloatArray:
    r"""``(n, 2)`` :math:`J_\delta(a, W) = g_\delta(a \mid W) / g(a \mid W)`."""
    gd1, _ = _shifted(g1, delta)
    return np.column_stack([(1.0 - gd1) / (1.0 - g1), gd1 / g1])


def _g_column(
    block: tuple[float, int], first: bool, g1: FloatArray, ubar: FloatArray, q2: FloatArray
) -> FloatArray:
    r"""``(n,)`` one block's ``g`` column: :math:`q_1` for :math:`\theta_{1,0}` (the column
    the supplement's typeset covariates leave out, mutation M13), :math:`\delta q_1 / D^2` for
    :math:`\theta_{1,\delta}` and :math:`\delta q_2 / D^2` for :math:`\theta_{2,\delta}`, with
    :math:`q_1 = \bar u(1) - \bar u(0)` from the block's own :math:`\bar u`."""
    delta, which = block
    if which == 2:
        return delta * q2 / _shifted(g1, delta)[1]
    q1 = ubar[:, 1] - ubar[:, 0]
    return q1 if first else delta * q1 / _shifted(g1, delta)[1]


def _g_columns(
    g1: FloatArray, ubar: FloatArray, q2: FloatArray, deltas: Sequence[float]
) -> FloatArray:
    """``(n, K)`` every block's ``g`` column at one shared :math:`\bar u`."""
    blocks = incremental_blocks(deltas)
    return np.column_stack(
        [_g_column(block, k == 0, g1, ubar, q2) for k, block in enumerate(blocks)]
    )


def _u_column(block: tuple[float, int], first: bool, g1: FloatArray) -> FloatArray:
    r"""``(n, 2)`` a :math:`\theta_{1,\cdot}` block's :math:`\bar u` column at each arm: the
    intercept for :math:`\theta_{1,0}` (mutation M14 drops it), else :math:`J_\delta`."""
    return np.ones((g1.shape[0], 2)) if first else _jd(g1, block[0])


def _q_column(
    block: tuple[float, int], first: bool, g1: FloatArray, dv: FloatArray, ds: FloatArray
) -> FloatArray:
    r"""``(n, 2)`` one block's ``q`` column: :math:`\Delta v`, :math:`J \Delta v` or
    :math:`J \Delta s`."""
    delta, which = block
    if first:
        return dv
    return _jd(g1, delta) * (dv if which == 1 else ds)


def _b_column(
    block: tuple[float, int], first: bool, g1: FloatArray, ratio: FloatArray, h: FloatArray
) -> FloatArray:
    r"""``(n, 2, Z)`` one block's ``b`` clever covariate from ``ratio = q / r``: the ratio,
    :math:`J q / r` or :math:`g_\delta / h \cdot q / r`; non-negative."""
    delta, which = block
    if first:
        return ratio
    if which == 1:
        return _jd(g1, delta)[:, :, None] * ratio
    gd1, _ = _shifted(g1, delta)
    return (np.column_stack([1.0 - gd1, gd1]) / h)[:, :, None] * ratio


@dataclass
class _IncrementalState:
    r"""The moving logits of one incremental fit.

    ``g`` is shared by every block.  :math:`\bar u`, ``q`` and ``b`` carry a leading slot axis:
    one slot shared by every block under the pooled submodel, one slot per block under the
    weighted one, where each block has its own :math:`\tilde b_k`, :math:`\tilde q_k` and
    :math:`\tilde{\bar u}_k` (plan X5 2.3 (IPSI)); a :math:`\theta_{2,\delta}` block's
    :math:`\bar u` slot is carried but never read.
    """

    g: FloatArray
    ubar: FloatArray
    q: FloatArray
    b: FloatArray


def _u_tilde(q: FloatArray, b: FloatArray) -> FloatArray:
    r"""``(n, 2)`` :math:`\tilde u(M, a, W) = \sum_z \tilde b(a, z) \tilde q(z \mid a)`."""
    if b.shape[2] == 1:
        return np.asarray(b[:, :, 0])
    return np.asarray(b[:, :, 1] * q + b[:, :, 0] * (1.0 - q))


INCREMENTAL_SUBMODELS = ("weighted", "pooled")
INCREMENTAL_MUTATIONS = ("", "no_g_tilt", "s4_g", "no_u_intercept", "u_initial")


def target_incremental(
    data: MediationData,
    outcome: FloatArray,
    nuisance: MediationNuisance,
    pseudo: Mapping[str, FloatArray],
    deltas: Sequence[float],
    *,
    bound: float,
    alpha: float | str,
    tol: float,
    max_passes: int = INCREMENTAL_MAX_PASSES,
    targeted: bool = True,
    submodel: Literal["weighted", "pooled"] = "weighted",
    mutation: str = "",
) -> IncrementalTargeting:
    r"""Run the incremental targeting loop of plan X5 2.3 (IPSI) and return the estimates.

    Each pass tilts ``g`` (offset :math:`\operatorname{logit} g(1 \mid W)`, outcome ``A``, one
    column per block, solved in the rank-revealed basis of :func:`solve_tilt`), then, per
    block, :math:`\bar u_k` (offset :math:`\operatorname{logit} \bar u_k(A, W)`,
    pseudo-outcome :math:`\tilde u_k(M, A, W)` at the block's current ``b`` and ``q``; the
    :math:`\theta_{1,\cdot}` blocks only), ``q_k`` (its clever covariate as the column) and
    ``b_k``: the column 1 on every row with the clever covariate :math:`H_{b,k} \ge 0` as the
    weight, :math:`\tilde b_k = \operatorname{expit}(\operatorname{logit} \hat b + \beta_k)`,
    whose weighted score is the clever-covariate score.  The ``b`` columns carry the density
    ratios ``q / r`` and :math:`g_\delta / h`, and the plan's declared check found the pooled
    multi-column ``b`` tilt under-covering (``tests/studies/mediation_incremental_btilt.py``),
    so the weighted form ships.  ``submodel="pooled"`` keeps one shared ``u``, ``q`` and ``b``
    tilt over every block, with the clever covariates as columns: the check's mutation arm.

    ``h``, ``r``, :math:`\Delta v`, :math:`\Delta s` and :math:`q_2` stay at their initial
    out-of-fold fits, and the influence curve reads the same fits, so the solved scores are
    the scores of the EIF.  The loop stops when every relative score is at most ``tol``.

    The estimates are the substitution of Hejazi et al. (2023, eq. (4.21)), each block at its
    own nuisances: :math:`\theta_{1,0}` and :math:`\theta_{1,\delta}` average
    :math:`\sum_a \tilde{\bar u}_k(a, W) \tilde g_\delta(a \mid W)`, and
    :math:`\theta_{2,\delta}` averages :math:`\sum_a \tilde u_k(M, a, W) \tilde g_\delta(a
    \mid W)` at the observed ``M``.

    Parameters
    ----------
    data : MediationData
        The data, with a binary treatment.
    outcome : ndarray
        The outcome on the ``[0, 1]`` scale.
    nuisance : MediationNuisance
        The cross-fitted nuisances.
    pseudo : mapping
        The out-of-fold ``ubar``, ``dv``, ``ds`` and ``q2`` of
        :func:`~cleverly.estimators._mediation_nuisance.fit_incremental_pseudo`.
    deltas : sequence of float
        The odds multipliers, one :math:`\theta_{1,\delta}` and one :math:`\theta_{2,\delta}`
        block each.
    bound : float
        The lower bound of ``h`` and ``r``.
    alpha : float or "auto"
        The bound of the initial offsets (``Targeting.submodel_alpha``).  ``"auto"`` resolves
        an interval for ``ubar``, ``q`` and ``b`` from each one's own outcome.  ``g`` then
        keeps a margin of 0.0005.
    tol : float
        The relative score bar of every column.
    max_passes : int
        The passes the loop may run.
    targeted : bool
        ``False`` runs no pass: the estimates are the plug-in at the initial fits, and each
        influence curve is the EIF there, uncentred, whose mean is the one-step correction.
    submodel : {"weighted", "pooled"}
        The per-block weighted tilts, or the pooled multi-column ones.
    mutation : str
        A test-only deliberate defect of plan X5 4.2, ``""`` for none: ``"no_g_tilt"`` (M12,
        ``g`` held at its initial fit, its score left out of the stopping rule), ``"s4_g"``
        (M13, the supplement's typeset ``g`` covariates, without the :math:`\theta_{1,0}`
        column), ``"no_u_intercept"`` (M14, no intercept in the :math:`\theta_{1,0}`
        :math:`\bar u` tilt) and ``"u_initial"`` (M18, :math:`\tilde u` held at the initial
        :math:`\hat u`).

    Returns
    -------
    IncrementalTargeting
        The estimates, influence curves, last solves, scores and inner codes.

    Raises
    ------
    DataError
        On a non-finite inner step, or a loop that has not solved every score after
        ``max_passes`` passes.
    """
    if submodel not in INCREMENTAL_SUBMODELS:
        raise ValueError(f"no incremental submodel {submodel!r}")
    if mutation not in INCREMENTAL_MUTATIONS:
        raise ValueError(f"no incremental mutation {mutation!r}")
    n = data.n
    deltas = tuple(float(delta) for delta in deltas)
    blocks = incremental_blocks(deltas)
    weighted = submodel == "weighted"
    slots = len(blocks) if weighted else 1

    def slot(k: int) -> int:
        return k if weighted else 0

    weights = np.asarray(data.weights, dtype=float)
    treatment = np.asarray(data.treatment, dtype=float)
    a_obs = treatment.astype(int)
    has_z = data.confounder is not None
    z_obs = np.asarray(data.confounder, dtype=float) if has_z else np.zeros(n)
    level = z_obs.astype(int)
    rows = np.arange(n)
    view = nuisance.oof
    h = np.maximum(view.h, bound)
    dv, ds, q2 = (np.asarray(pseudo[key], dtype=float) for key in ("dv", "ds", "q2"))
    r_level = (
        np.stack([np.maximum(1.0 - view.r, bound), np.maximum(view.r, bound)], axis=2)
        if has_z
        else np.ones((n, 2, 1))
    )

    def stacked(value: FloatArray) -> FloatArray:
        return np.repeat(value[None], slots, axis=0)

    ubar = np.asarray(pseudo["ubar"], dtype=float)
    floors = MediationFloors(
        q=_arm_floor(alpha, z_obs, view.q[rows, a_obs], weights, treatment),
        b=_arm_floor(alpha, outcome, view.b[rows, a_obs, level], weights, treatment),
    )
    q_start, b_start = _shrunk_logit(view.q, floors.q), _shrunk_logit(view.b, floors.b)
    initial_u = _u_tilde(expit(q_start), expit(b_start))
    u_floor = _arm_floor(alpha, initial_u[rows, a_obs], ubar[rows, a_obs], weights, treatment)
    floors = replace(floors, v=(u_floor,))
    state = _IncrementalState(
        g=_shrunk_logit(view.g[:, 1], mechanism_margin(alpha)),
        ubar=stacked(_shrunk_logit(ubar, u_floor)),
        q=stacked(q_start),
        b=stacked(b_start),
    )
    codes: dict[str, dict[str, int]] = {}
    inner: dict[str, int] = {}
    tilts: dict[str, TiltSolve] = {}

    def q_level(q: FloatArray) -> FloatArray:
        return np.stack([1.0 - q, q], axis=2) if has_z else np.ones((n, 2, 1))

    # ---------------------------------------------------------------- per-block columns

    def g_column(k: int, g1: FloatArray, st: _IncrementalState) -> FloatArray:
        return _g_column(blocks[k], k == 0, g1, expit(st.ubar[slot(k)]), q2)

    def u_column(k: int, g1: FloatArray) -> FloatArray:
        return _u_column(blocks[k], k == 0, g1)

    def q_column(k: int, g1: FloatArray) -> FloatArray:
        return _q_column(blocks[k], k == 0, g1, dv, ds)

    def b_column(k: int, g1: FloatArray, st: _IncrementalState) -> FloatArray:
        ratio = q_level(expit(st.q[slot(k)])) / r_level
        return _b_column(blocks[k], k == 0, g1, ratio, h)

    u_blocks = [
        k
        for k, (_, which) in enumerate(blocks)
        if which == 1 and not (k == 0 and mutation == "no_u_intercept")
    ]
    g_blocks = [k for k in range(len(blocks)) if not (k == 0 and mutation == "s4_g")]

    def pseudo_u(st: _IncrementalState, s: int) -> FloatArray:
        if mutation == "u_initial":
            return initial_u
        return _u_tilde(expit(st.q[s]), expit(st.b[s]))

    # ---------------------------------------------------------------- the tilt problems
    # Each problem is (offset, columns, outcome, weights, update), where update(st, beta)
    # moves the state along the solved coefficients.

    Problem = tuple[FloatArray, FloatArray, FloatArray, FloatArray, Callable[..., None]]

    def g_problem(st: _IncrementalState) -> Problem:
        g1 = expit(st.g)

        columns = np.column_stack([g_column(k, g1, st) for k in g_blocks])

        def update(st: _IncrementalState, beta: FloatArray) -> None:
            st.g = st.g + columns @ beta

        return st.g, columns, treatment, weights, update

    def pooled_problems(st: _IncrementalState, stages: frozenset[str]) -> dict[str, Problem]:
        g1 = expit(st.g)
        out: dict[str, Problem] = {}
        if "u" in stages:
            out.update(pooled_u(st, g1))
        if "q" in stages and has_z:
            out.update(pooled_q(st, g1))
        if "b" in stages:
            out.update(pooled_b(st, g1))
        return out

    def pooled_u(st: _IncrementalState, g1: FloatArray) -> dict[str, Problem]:
        out: dict[str, Problem] = {}
        u_cols = np.stack([u_column(k, g1) for k in u_blocks], axis=2)

        def u_update(st: _IncrementalState, beta: FloatArray) -> None:
            st.ubar[0] = st.ubar[0] + u_cols @ beta

        out["u"] = (
            st.ubar[0][rows, a_obs],
            u_cols[rows, a_obs],
            pseudo_u(st, 0)[rows, a_obs],
            weights,
            u_update,
        )
        return out

    def pooled_q(st: _IncrementalState, g1: FloatArray) -> dict[str, Problem]:
        q_cols = np.stack([q_column(k, g1) for k in range(len(blocks))], axis=2)

        def q_update(st: _IncrementalState, beta: FloatArray) -> None:
            st.q[0] = st.q[0] + q_cols @ beta

        return {"q": (st.q[0][rows, a_obs], q_cols[rows, a_obs], z_obs, weights, q_update)}

    def pooled_b(st: _IncrementalState, g1: FloatArray) -> dict[str, Problem]:
        out: dict[str, Problem] = {}
        b_cols = np.stack([b_column(k, g1, st) for k in range(len(blocks))], axis=3)

        def b_update(st: _IncrementalState, beta: FloatArray) -> None:
            st.b[0] = st.b[0] + b_cols @ beta

        out["b"] = (
            st.b[0][rows, a_obs, level],
            b_cols[rows, a_obs, level],
            outcome,
            weights,
            b_update,
        )
        return out

    def weighted_problems(st: _IncrementalState, stages: frozenset[str]) -> dict[str, Problem]:
        g1 = expit(st.g)
        out: dict[str, Problem] = {}
        ones = np.ones((n, 1))
        for k in range(len(blocks)):
            if "u" in stages and k in u_blocks:
                u_col = u_column(k, g1)

                def u_update(
                    st: _IncrementalState, beta: FloatArray, k: int = k, c: FloatArray = u_col
                ) -> None:
                    st.ubar[k] = st.ubar[k] + c * beta[0]

                out[f"u[{k}]"] = (
                    st.ubar[k][rows, a_obs],
                    u_col[rows, a_obs][:, None],
                    pseudo_u(st, k)[rows, a_obs],
                    weights,
                    u_update,
                )
            if "q" in stages and has_z:
                q_col = q_column(k, g1)

                def q_update(
                    st: _IncrementalState, beta: FloatArray, k: int = k, c: FloatArray = q_col
                ) -> None:
                    st.q[k] = st.q[k] + c * beta[0]

                out[f"q[{k}]"] = (
                    st.q[k][rows, a_obs],
                    q_col[rows, a_obs][:, None],
                    z_obs,
                    weights,
                    q_update,
                )
            if "b" not in stages:
                continue
            weight = b_column(k, g1, st)[rows, a_obs, level]

            def b_update(st: _IncrementalState, beta: FloatArray, k: int = k) -> None:
                st.b[k] = st.b[k] + beta[0]

            out[f"b[{k}]"] = (
                st.b[k][rows, a_obs, level],
                ones,
                outcome,
                weights * weight,
                b_update,
            )
        return out

    block_problems = weighted_problems if weighted else pooled_problems

    every_stage = frozenset(("g", "u", "q", "b"))

    def every_problem(
        st: _IncrementalState, stages: frozenset[str] = every_stage
    ) -> dict[str, Problem]:
        out = {"g": g_problem(st)} if "g" in stages and mutation != "no_g_tilt" else {}
        out.update(block_problems(st, stages))
        return out

    def solve(name: str, problem: Problem, st: _IncrementalState) -> None:
        offset, columns, y, w, update = problem
        if not np.any(columns * w[:, None]):
            return
        solved = solve_tilt(offset, columns, y, w, tol=tol)
        tilts[name] = solved
        record_codes(codes, name, solved)
        inner[name] = max(inner.get(name, 0), solved.iterations)
        if solved.failure == "nonfinite_step" or not np.all(np.isfinite(solved.coefficients)):
            raise DataError(
                f"the incremental mediation {name} tilt took a non-finite step; a fitted "
                "probability reached 0 or 1, so check positivity of g(1 | W)"
            )
        update(st, solved.coefficients)

    def relative_scores(st: _IncrementalState) -> dict[str, float]:
        mask = np.ones(n, dtype=bool)
        out = {}
        for name, (offset, columns, y, w, _) in every_problem(st).items():
            score = score_columns(y, expit(offset), columns, w, mask)
            out[name] = relative_score(score, score_scale(columns, w, mask))
        return out

    # The order of a pass: g, then u, q and b, each over its blocks in order.
    order = ("g", "u", "q", "b")
    passes = 0
    final = relative_scores(state)
    while targeted and passes < max_passes:
        passes += 1
        for stage in order:
            # One build serves a stage: its tilts write disjoint parts of the state, and none
            # reads what another writes (u[k] reads ubar[k], q[k] and b[k] and writes
            # ubar[k]; q[k] reads and writes q[k]; b[k] reads q[k] and b[k] and writes b[k];
            # every column reads g, which only the g stage writes).
            for name, problem in every_problem(state, frozenset((stage,))).items():
                solve(name, problem, state)
        final = relative_scores(state)
        if not all(np.isfinite(value) for value in final.values()):
            raise DataError(
                "the incremental mediation loop reached a non-finite score; a fitted "
                "probability reached 0 or 1, so check positivity of g(1 | W)"
            )
        if max(final.values()) <= tol:
            break
    if targeted and not max(final.values()) <= tol:
        unsolved = sorted(name for name, value in final.items() if not value <= tol)
        worst = max(unsolved, key=lambda name: final[name])
        raise DataError(
            f"the incremental mediation targeting loop left the {', '.join(unsolved)} "
            f"score(s) unsolved after {passes} passes (largest relative score "
            f"{final[worst]:.3g} in {worst}, bar {tol:g}); raise Targeting(max_iter=...)"
        )
    if targeted and alpha == "auto":
        # The last pass's solves met the bar; each must also have a finite solution.
        rootless = [
            name
            for name, (offset, columns, y, w, _) in every_problem(state).items()
            if np.any(columns * w[:, None])
            and not finite_root(columns @ rank_revealed_basis(columns)[0], y, w, expit(offset))
        ]
        if rootless:
            raise DataError(no_solution(rootless))
    psi, influence = _incremental_estimates(
        state, slot, outcome, treatment, z_obs, h, r_level, dv, ds, q2, deltas, weights, has_z
    )
    return IncrementalTargeting(
        _records=tuple(
            _block_record(
                weights,
                outcome,
                b_column(k, expit(state.g), state)[rows, a_obs, level],
                view.b[rows, a_obs, level],
                expit(state.b[slot(k)][rows, a_obs, level]),
            )
            for k in range(len(blocks))
        ),
        psi=psi,
        influence=influence,
        tilts=tilts,
        final=final,
        passes=passes,
        codes=codes,
        bound=bound,
        floors=floors,
        state=state,
        inner=inner,
    )


def _incremental_estimates(
    state: _IncrementalState,
    slot: Callable[[int], int],
    outcome: FloatArray,
    treatment: FloatArray,
    z_obs: FloatArray,
    h: FloatArray,
    r_level: FloatArray,
    dv: FloatArray,
    ds: FloatArray,
    q2: FloatArray,
    deltas: Sequence[float],
    weights: FloatArray,
    has_z: bool,
) -> tuple[FloatArray, FloatArray]:
    """The substitution estimates and the EIF of plan X5 2.2, each block at its own targeted
    nuisances."""
    n = treatment.shape[0]
    rows = np.arange(n)
    a_obs = treatment.astype(int)
    level = z_obs.astype(int)
    g1 = expit(state.g)
    blocks = incremental_blocks(deltas)
    psi = np.empty(len(blocks))
    influence = np.empty((n, len(blocks)))
    for k, (delta, which) in enumerate(blocks):
        s = slot(k)
        ubar, q, b = expit(state.ubar[s]), expit(state.q[s]), expit(state.b[s])
        u = _u_tilde(q, b)
        q_obs = np.where(level == 1, q[rows, a_obs], 1.0 - q[rows, a_obs]) if has_z else 1.0
        ratio = q_obs / r_level[rows, a_obs, level]
        residual = outcome - b[rows, a_obs, level]
        z_residual = z_obs - q[rows, a_obs] if has_z else np.zeros(n)
        q1 = ubar[:, 1] - ubar[:, 0]
        gd1, d2 = _shifted(g1, delta)
        gd = np.column_stack([1.0 - gd1, gd1])
        jd = _jd(g1, delta)[rows, a_obs]
        if which == 1:
            plug_in = ubar[:, 1] * gd1 + ubar[:, 0] * (1.0 - gd1)
            correction = (
                jd * ratio * residual
                + jd * dv[rows, a_obs] * z_residual
                + jd * (u[rows, a_obs] - ubar[rows, a_obs])
                + delta * q1 * (treatment - g1) / d2
            )
        else:
            plug_in = u[:, 1] * gd1 + u[:, 0] * (1.0 - gd1)
            correction = (
                gd[rows, a_obs] / h[rows, a_obs] * ratio * residual
                + jd * ds[rows, a_obs] * z_residual
                + delta * q2 * (treatment - g1) / d2
            )
        psi[k] = float(np.average(plug_in, weights=weights))
        influence[:, k] = correction + plug_in - psi[k]
    return psi, influence

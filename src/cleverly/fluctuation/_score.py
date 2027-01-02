"""The score of the fluctuation submodel, and the scale it is judged against.

These four helpers are shared by every solver and by the estimator that stitches
fold-specific fluctuations back together.  They live in their own module because
they had previously been written out three times -- once in
:mod:`cleverly.fluctuation.iterative`, once again in
:mod:`cleverly.fluctuation.one_step` (which imported the private names from its
sibling), and a third near-verbatim copy in :mod:`cleverly.estimators.tmle`.  Three
implementations of one quantity is three chances for them to drift, and the score is
precisely the quantity the whole method is defined by: TMLE is the estimator that
solves ``P_n D*(hat P) = 0``, and :func:`cleverly.validation.score_check` audits how
close to zero it got.

Everything here takes and returns plain arrays, so this module imports nothing from
its siblings and no import cycle is possible.

The second half holds the stopping rules of ``Targeting(stopping=)``.  A rule judges the
score against a threshold that is computed from the data, once, in :func:`rule_ratio_at`,
which every solver and every outer loop that judges a score calls.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy.optimize import linprog

from .._refusal import Refusal, RefusalReason
from .._typing import BoolArray, FloatArray, FluctuationKind, IntArray
from ..exceptions import CapabilityError, MethodConfigurationError
from ..inference.delta import reference_quantile
from ..utils.bounds import expit, logit

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..inference.influence import ParameterEstimate

__all__ = [
    "ITERATES",
    "LINEAR_RULE_REFUSAL",
    "RESIDUAL_LINE",
    "RULE_BOOTSTRAP_REFUSAL",
    "RULE_FAILURE_LINE",
    "STEP_BOUND_ONE_STEP_REFUSAL",
    "STEP_SEARCH_REFUSAL",
    "STOPPING_RULES",
    "STOP_CONTEXT_MISSING",
    "TARGETING_STEP_BOUND_ONE_STEP_REFUSAL",
    "BestIterate",
    "Separation",
    "StopContext",
    "absolute_score_weights",
    "check_iterate",
    "check_rule_bootstrap",
    "check_step_bound",
    "check_stopping_rule",
    "iterate_norm",
    "joint_rule_ratio",
    "quasi_loglik",
    "relative_score",
    "residual_line",
    "residual_se",
    "rule_contributions",
    "rule_coverage_floor",
    "rule_failure_line",
    "rule_ratio_at",
    "rule_thresholds",
    "ruled_warning",
    "score_columns",
    "score_scale",
    "separated_columns",
    "separated_rows",
    "unit_influence",
]

#: The values of ``Targeting(stopping=)``, shipped rule first.
STOPPING_RULES = ("relative", "scaled_var", "sample_size")

#: The values of ``Targeting(iterate=)``, shipped choice first.
ITERATES = ("last", "best")

#: The refusal of a stopping rule, an iterate or a step bound beside
#: ``fluctuation="linear"``, which solves the score equation in one closed-form step.
LINEAR_RULE_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "fluctuation='linear' solves the score equation in one closed-form step, so it has no "
    "iterate, stopping rule or step bound to choose. Remove iterate=, stopping= and "
    "step_bound=, or use fluctuation='logistic'",
)

#: The refusal of the full-refit bootstrap beside a declared stopping rule.  Each refit stops
#: under the rule with its own residual score, and no derivation bounds what those residuals do
#: to the bootstrap law, so no margin can be added to a bootstrap interval the way one is added
#: to the Wald interval.
RULE_BOOTSTRAP_REFUSAL = Refusal(
    RefusalReason.INFERENCE_GAP,
    "a declared stopping rule leaves a residual score in every bootstrap refit, and no "
    "derivation bounds what those residuals do to the bootstrap law, so a bootstrap interval "
    "under the rule could miss the margin the Wald interval adds.",
    "Fit with n_bootstrap=0 and read the Wald interval, which adds the residual, or keep "
    "stopping='relative' for the bootstrap.",
)

#: Raised by a solver that is asked to judge a declared rule and holds no
#: :class:`StopContext`.  A call site that misses the context fails here, loudly, rather than
#: judging the score on a threshold it had to invent.
STOP_CONTEXT_MISSING = (
    "a declared stopping rule needs a StopContext (the unit of each row and the outcome "
    "range) to compute its threshold, and this call passed none. Pass stop= to the solver"
)


#: Rows per block when a score's weights are built from a wide covariate (X159-F5).
_SCORE_BLOCK = 4096


def absolute_score_weights(h: FloatArray, weights: FloatArray, mask: BoolArray) -> FloatArray:
    """Return ``abs(w_i * h_ij)`` on exactly the rows an outcome score uses.

    Unlike :func:`score_scale`, this keeps the row axis.  A fitted fluctuation retains
    the result so post-fit diagnostics can inspect the score that was actually solved,
    including estimator-specific submodels and validation-risk weights that cannot be
    reconstructed from the initial nuisance estimates alone.
    """
    selected = np.flatnonzero(np.asarray(mask, dtype=bool))
    w = np.abs(np.asarray(weights, dtype=float).reshape(-1))
    covariate = np.asarray(h, dtype=float)
    out = np.empty((selected.size, *covariate.shape[1:]))
    # A block at a time, so a wide covariate is not copied three times over (X159-F5).
    for start in range(0, selected.size, _SCORE_BLOCK):
        rows = selected[start : start + _SCORE_BLOCK]
        out[start : start + rows.size] = w[rows][:, None] * np.abs(covariate[rows])
    return out


def score_columns(
    y: FloatArray,
    q_star: FloatArray,
    h: FloatArray,
    weights: FloatArray,
    mask: BoolArray,
) -> FloatArray:
    """``mean(w * h * (Y - Q*))`` over observed rows, scaled by the full sample.

    The mean is taken over *all* ``n`` rows, not just the observed ones, because the
    estimating equation carries a ``Delta`` factor: unobserved rows contribute a
    genuine zero rather than being excluded from the average.

    ``h`` is always the *unweighted* clever covariate, even when the fluctuation was
    fit in its weighted form (R's ``target.gwt``).  The weighted form is a
    reparameterisation that solves the same equation, so the score has to be reported
    on the one canonical scale or two fits of the same model would not be comparable.
    """
    residual = np.zeros_like(y)
    residual[mask] = y[mask] - q_star[mask]
    contribution = (weights * residual)[:, None] * h
    return np.asarray(contribution.mean(axis=0), dtype=float)


def score_scale(h: FloatArray, weights: FloatArray, mask: BoolArray) -> FloatArray:
    """Per-column ``mean(|w * h|)``: the largest the score could be.

    The residual ``Y - Q*`` is bounded by one on the ``[0, 1]`` outcome scale, so this
    bounds ``|score|`` and makes the ratio dimensionless.
    """
    contribution = np.zeros_like(h)
    w = np.abs(np.asarray(weights, dtype=float).reshape(-1))
    selected = np.flatnonzero(np.asarray(mask, dtype=bool))
    # Filled a block at a time: the zero rows stay in the mean, and a wide covariate is not
    # copied four times over (X159-F5).
    for start in range(0, selected.size, _SCORE_BLOCK):
        rows = selected[start : start + _SCORE_BLOCK]
        contribution[rows] = w[rows][:, None] * np.abs(h[rows])
    return np.asarray(contribution.mean(axis=0), dtype=float)


def relative_score(score: FloatArray, scale: FloatArray) -> float:
    """Largest score component relative to its maximum possible magnitude."""
    if score.size == 0:
        return 0.0
    return float(np.max(np.abs(score) / np.maximum(scale, 1e-300)))


def quasi_loglik(y: FloatArray, p: FloatArray, weights: FloatArray) -> float:
    """Weighted binomial quasi-log-likelihood, valid for ``y`` in ``[0, 1]``."""
    q = np.clip(p, 1e-15, 1.0 - 1e-15)
    return float(np.sum(weights * (y * np.log(q) + (1.0 - y) * np.log(1.0 - q))))


def _root_step(
    x: FloatArray, y: FloatArray, w: FloatArray, eta: FloatArray
) -> tuple[FloatArray, bool] | None:
    """The Newton step in the linear predictor at ``eta``, and whether it certifies a root."""
    p, q = expit(eta), expit(-eta)
    # ``q`` rather than ``1 - p``, which rounds to zero for a prediction near one.
    s = x.T @ (w * np.where(y > 0.5, (y - 1.0) + q, y - p))
    info = x.T @ (x * (w * p * q)[:, None])
    d = np.sqrt(np.diag(info))
    if not np.all(d > 0.0):
        return None
    step, _, rank, _ = np.linalg.lstsq(info / np.outer(d, d), s / d, rcond=1e-13)
    step = step / d
    u = np.asarray(x @ step, dtype=float)
    solved = bool(np.all(np.abs(info @ step - s) / d <= 1e-10 * float(np.max(np.abs(s / d)))))
    # Rounding hides a separation among rows whose variance is negligible beside the others.
    even = float(np.min(p * q)) >= 1e-7 * float(np.max(p * q))
    # A direction that the solve drops may be one that separates, unless it moves no row at all.
    whole = rank == x.shape[1] or rank == _span(x).shape[1]
    return u, solved and even and whole and float(np.max(np.abs(u))) <= _ROOT_MARGIN


#: How far below one the certificate of :func:`finite_root` must stay.
_ROOT_MARGIN = 0.99


def certified_root(
    x: FloatArray,
    y: FloatArray,
    w: FloatArray,
    start: FloatArray,
    solved: FloatArray | None = None,
    steps: int = 40,
) -> bool:
    r"""Whether a short Newton path proves that the logistic score equation has a finite root.

    A finite root exists if and only if some :math:`p` strictly inside :math:`(0, 1)` solves
    :math:`H^\top W (y - p) = 0`.  At a current prediction :math:`p` with
    :math:`v = p(1 - p)`, one Newton step gives :math:`u`, and :math:`p + v u` solves the
    equation.  It lies inside :math:`(0, 1)` when :math:`\max |u| < 1`.  So a fit without a
    root never passes, and a fit with one passes once Newton is near it.  When Newton does
    not get there, :func:`separated_rows` decides (:func:`finite_root`).

    Predictions at the boundary and an outcome column of zeros are no evidence by
    themselves: a column of mixed sign has a root when every outcome is zero.

    Parameters
    ----------
    x, y, w : ndarray
        The fitting columns, outcomes and fitting weights of the scored rows.
    start : ndarray
        The predictions the solve started from.
    solved : ndarray, optional
        The predictions it ended at, where one check usually settles the question.
    steps : int
        The most Newton steps taken from ``start``.

    Returns
    -------
    bool
        ``True`` when a root is certified.
    """
    keep = (w > 0.0) & np.any(x != 0.0, axis=1)
    if not keep.any():
        return True
    # A column that is zero on every fitting row poses no equation.
    x = x[keep][:, np.any(x[keep] != 0.0, axis=0)]
    y, w = y[keep], w[keep] / float(np.sum(w[keep]))
    if solved is not None:
        found = _root_step(x, y, w, logit(solved[keep]))
        if found is not None and found[1]:
            return True
    eta = logit(start[keep])

    def loss(e: FloatArray) -> float:
        return float(np.sum(w * (np.logaddexp(0.0, e) - y * e)))

    level = loss(eta)
    for _ in range(steps):
        found = _root_step(x, y, w, eta)
        if found is None:
            return False
        u, certified = found
        if certified:
            return True
        largest = float(np.max(np.abs(u)))
        if not largest > 0.0:
            return False  # a zero step that does not certify a root cannot make progress
        length = min(1.0, 20.0 / largest)
        while length > 1e-10 and not loss(eta + length * u) <= level + 1e-13 * abs(level):
            length /= 2.0
        eta = eta + length * u
        level = loss(eta)
    return False


def finite_root(
    x: FloatArray,
    y: FloatArray,
    w: FloatArray,
    start: FloatArray,
    solved: FloatArray | None = None,
) -> bool:
    """Whether the logistic score equation has a solution at a finite ``epsilon``.

    Parameters
    ----------
    x, y, w, start, solved : ndarray
        As in :func:`certified_root`, which usually settles the question.

    Returns
    -------
    bool
        ``True`` when a root exists.
    """
    return certified_root(x, y, w, start, solved) or not np.any(separated_rows(x, y, w))


#: The least move, on columns and rows scaled to a largest entry of one, that counts as
#: separation in :func:`separated_rows`.  Ten times the tolerance of the linear program.
_LEAST_MARGIN = 1e-6


def _span(x: FloatArray) -> FloatArray:
    """An orthonormal basis of the column space of ``x``, whose columns and rows are not zero.

    Columns that nearly repeat each other leave no direction a visible move at coefficients of
    order one, so a search for a separation runs in this basis.
    """
    x = x / np.max(np.abs(x), axis=0)
    x = x / np.max(np.abs(x), axis=1, keepdims=True)
    span, sizes, _ = np.linalg.svd(x, full_matrices=False)
    return np.asarray(span[:, sizes > max(x.shape) * np.finfo(float).eps * sizes[0]], dtype=float)


def separated_rows(x: FloatArray, y: FloatArray, w: FloatArray) -> BoolArray:
    r"""The rows whose fitted values run to an end of the range, because the columns separate them.

    A direction :math:`d` separates when no row moves away from its outcome along it:
    :math:`x_i^\top d \le 0` where :math:`y_i = 0`, :math:`\ge 0` where :math:`y_i = 1`, and
    :math:`= 0` where the outcome lies between.  The score equation has a finite solution if
    and only if every such direction leaves every row in place (Albert and Anderson, 1984).
    Otherwise the fit runs along the direction that moves the most rows, and the rows it moves
    end at their outcomes.  Linear programs find them.

    Parameters
    ----------
    x, y, w : ndarray
        The fitting columns, outcomes and fitting weights.

    Returns
    -------
    ndarray of bool, shape (n,)
        The separated rows.  Empty of ``True`` exactly when a root exists.
    """
    out = np.zeros(len(y), dtype=bool)
    keep = np.flatnonzero((w > 0.0) & np.any(x != 0.0, axis=1))
    if keep.size == 0:
        return out
    columns, outcome = x[keep], y[keep]
    if np.all(np.count_nonzero(columns, axis=1) == 1):
        # Disjoint columns, as for treatment arms: each is separated by itself or not at all.
        pull = np.where(outcome == 0.0, -1.0, 1.0)[:, None] * columns
        held = np.any(columns[(outcome > 0.0) & (outcome < 1.0)] != 0.0, axis=0)
        alone = ~held & (np.all(pull >= 0.0, axis=0) | np.all(pull <= 0.0, axis=0))
        out[keep] = np.any((columns != 0.0) & alone, axis=1)
        return out
    columns = _span(columns[:, np.any(columns != 0.0, axis=0)])
    columns = columns / np.max(np.abs(columns), axis=1, keepdims=True)
    inside = (outcome > 0.0) & (outcome < 1.0)
    # A row with an outcome inside the range holds every direction that moves it.
    basis = _null_space(columns[inside]) if np.any(inside) else np.eye(columns.shape[1])
    if basis.shape[1] == 0:
        return out
    signed = np.where(outcome == 0.0, -1.0, 1.0)[~inside, None] * (columns[~inside] @ basis)
    signed[np.abs(signed) < 1e-12] = 0.0
    if signed.size == 0:
        return out
    # The direction that moves the rows most, among those that move none away from its outcome.
    # Rows it leaves in place may move along another one, so the search repeats on them.
    moved = np.zeros(len(signed), dtype=bool)
    while not np.all(moved):
        found = linprog(
            -np.sum(signed[~moved], axis=0) / len(signed),
            A_ub=-signed,
            b_ub=np.zeros(len(signed)),
            bounds=[(-1.0, 1.0)] * signed.shape[1],
            method="highs",
        )
        if found.x is None:
            # Unresolved: every row counts, so that no interval rests on an unchecked fit.
            moved[:] = True
            break
        further = ~moved & (signed @ found.x > _LEAST_MARGIN)
        if not np.any(further):
            break
        moved |= further
    out[keep[~inside]] = moved
    return out


def _null_space(x: FloatArray) -> FloatArray:
    """An orthonormal basis of the directions that leave every row of ``x`` in place."""
    values, vectors = np.linalg.eigh(x.T @ x)
    return np.asarray(vectors[:, values <= 1e-12 * max(float(values[-1]), 1e-300)], dtype=float)


@dataclass(frozen=True)
class Separation:
    """Where a score equation without a finite solution drives its fit.

    Parameters
    ----------
    rows : ndarray of bool, shape (n,)
        The rows whose fitted values ran to an end of the range (:func:`separated_rows`).
    columns : ndarray of bool, shape (k,)
        The columns whose own coefficient has no finite solution (:func:`separated_columns`).
    """

    rows: BoolArray
    columns: BoolArray


def separated_columns(x: FloatArray, rows: BoolArray, separated: BoolArray) -> BoolArray:
    """The score columns whose coefficient the rows that are not separated leave open.

    The rows outside the separation fix the coefficient of a column when its unit vector lies
    in their row space.  An estimate reads the column of its own score, so an estimate whose
    column is fixed has a finite solution of its own even where another column has none.

    Parameters
    ----------
    x : ndarray of shape (n, k)
        The score columns.
    rows : ndarray of bool, shape (n,)
        The rows the score reads.
    separated : ndarray of bool, shape (n,)
        The rows of :func:`separated_rows`.

    Returns
    -------
    ndarray of bool, shape (k,)
        Whether each column is left open.  All ``False`` when no scored row is separated, and
        ``False`` for a column that is zero on every scored row, as for an arm that a fold
        does not hold.
    """
    used = rows & np.any(x != 0.0, axis=1)
    if not np.any(used & separated):
        return np.zeros(x.shape[1], dtype=bool)
    fixed = x[used & ~separated]
    # A column without a nonzero entry on these rows is no part of this score.
    present = np.any(x[used] != 0.0, axis=0)
    if fixed.shape[0] == 0:
        return np.asarray(present, dtype=bool)
    scale = np.sqrt(np.sum(fixed**2, axis=0))
    open_ = scale == 0.0
    unit = fixed / np.where(open_, 1.0, scale)
    return np.asarray(present & (open_ | (np.sum(_null_space(unit) ** 2, axis=1) > 1e-8)))


def check_iterate(iterate: object, fluctuation: FluctuationKind | str) -> None:
    """Refuse an iterate that does not exist, or that its fluctuation cannot take.

    Raises
    ------
    ValueError
        If ``iterate`` is not one of :data:`ITERATES`.
    MethodConfigurationError
        If ``iterate="best"`` meets ``fluctuation="linear"``, which solves the score equation
        in one closed-form step and so has no iterates to choose between.
    """
    if iterate not in ITERATES:
        raise ValueError(f"iterate must be 'last' or 'best'; got {iterate!r}")
    if iterate != "last" and fluctuation == "linear":
        raise MethodConfigurationError.from_refusal(LINEAR_RULE_REFUSAL)


def iterate_norm(score: FloatArray) -> float:
    """The statistic a best iterate is ranked by: the 2-norm of the raw score vector.

    The score is on the reported scale, ``P_n S`` per column.  The outcome range that turns it
    into the outcome's units is one positive constant for the whole walk, so it moves no
    ranking and is not applied.  The relative statistic of the default stopping test is not
    used here: it divides each column by its own scale, which ``tmle3`` does not.  Columns that
    are a basis the user codes are ranked by
    :attr:`~cleverly.fluctuation._basis.WalkState.norm` instead.
    """
    return float(np.linalg.norm(score))


class BestIterate:
    """The best-so-far snapshot of one targeting walk (``Targeting(iterate="best")``).

    A walk offers each iterate ``k >= 1`` with its norm (:func:`iterate_norm`) and the state
    to report if it wins.  The initial fit is not offered, so it is never reported while a
    step exists.  An offer replaces the snapshot when its norm is strictly smaller, so the
    first of tied iterates wins, as in ``tmle3``.  The one-step walk never raises its norm, so
    there ``last_on_ties=True`` makes a tie take the later iterate, and the reported iterate is
    the last one. A bounded free-basis walk uses the snapshot only when no step meets
    its stopping rule. Its snapshot ranks steps by the whitened score norm.

    Parameters
    ----------
    last_on_ties : bool
        Whether an iterate with a norm equal to the snapshot's replaces it.
    """

    def __init__(self, last_on_ties: bool = False) -> None:
        self.last_on_ties = last_on_ties
        self.k: int | None = None
        self.norm = math.inf
        self.state: tuple[Any, ...] | None = None

    def offer(self, k: int, norm: float, state: tuple[Any, ...]) -> None:
        """Keep iterate ``k`` when its norm beats the snapshot's."""
        better = norm <= self.norm if self.last_on_ties else norm < self.norm
        if better:
            self.k = k
            self.norm = norm
            self.state = state


def check_stopping_rule(stopping: object, fluctuation: FluctuationKind | str) -> None:
    """Refuse a stopping rule that does not exist, or that its fluctuation cannot take.

    Raises
    ------
    ValueError
        If ``stopping`` is not one of :data:`STOPPING_RULES`.
    MethodConfigurationError
        If a declared rule meets ``fluctuation="linear"``.
    """
    if stopping not in STOPPING_RULES:
        raise ValueError(
            f"stopping must be 'relative', 'scaled_var' or 'sample_size'; got {stopping!r}"
        )
    if stopping != "relative" and fluctuation == "linear":
        raise MethodConfigurationError.from_refusal(LINEAR_RULE_REFUSAL)


def check_rule_bootstrap(stopping: object, n_bootstrap: int) -> None:
    """Refuse the full-refit bootstrap beside a declared stopping rule.

    Raises
    ------
    CapabilityError
        If ``stopping`` is a declared rule and ``n_bootstrap`` asks for replicates.
    """
    if stopping != "relative" and n_bootstrap:
        raise CapabilityError.from_refusal(RULE_BOOTSTRAP_REFUSAL)


#: The refusal of a step bound beside ``Targeting(algorithm="one_step")``, which already walks
#: the universal least-favorable submodel in steps of ``step_size``.
STEP_BOUND_ONE_STEP_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "algorithm='one_step' already walks the universal least-favorable submodel in steps of "
    "step_size.",
    "step_bound= bounds the steps of algorithm='iterative'.",
)

#: The same refusal in the ``targeting=`` keyword of ``TMLE``, ``TargetingSpec`` and
#: ``CausalStudy.estimate``.
TARGETING_STEP_BOUND_ONE_STEP_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "targeting='one_step' already walks the universal least-favorable submodel in steps of "
    "step_size.",
    "step_bound= bounds the steps of targeting='iterative'.",
)

#: The refusal of ``step_search=False`` without a step bound, which has no step to choose.
STEP_SEARCH_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "step_search= chooses how a bounded step is taken, so it needs step_bound=",
)


def check_step_bound(
    step_bound: object,
    step_search: object,
    fluctuation: FluctuationKind | str,
    targeting: str = "iterative",
    keyword: Literal["targeting", "algorithm"] = "targeting",
) -> None:
    """Refuse a step bound that is malformed, or that its algorithm or fluctuation cannot take.

    The checks run in this order, so each setting meets the most specific refusal first.

    Parameters
    ----------
    step_bound : float or None
        The longest step of one outer iteration, in ``epsilon`` units, or in the design's own
        scale for a :attr:`~cleverly.fluctuation.submodel.Submodel.free_basis`.  ``None`` takes
        the full Newton step.
    step_search : bool
        Whether a bounded step minimises the quasi-loss along its direction (``True``) or takes
        the whole bound (``False``).
    fluctuation : {"logistic", "linear"}
        The fluctuation the step belongs to.
    targeting : {"iterative", "one_step"}
        The algorithm the step belongs to.
    keyword : {"targeting", "algorithm"}
        The keyword the caller declares the algorithm by, which the one-step refusal names:
        ``"algorithm"`` for :class:`cleverly.Targeting`, ``"targeting"`` everywhere else.

    Raises
    ------
    ValueError
        If ``step_bound`` is not ``None`` or a positive finite number, or ``step_search`` is
        not a bool.
    MethodConfigurationError
        If ``step_search=False`` has no ``step_bound``, if the bound meets ``targeting=
        "one_step"``, or if it meets ``fluctuation="linear"``.
    """
    if step_bound is not None and not (
        isinstance(step_bound, (int, float, np.integer, np.floating))
        and not isinstance(step_bound, (bool, np.bool_))
        and bool(np.isfinite(step_bound))
        and step_bound > 0
    ):
        raise ValueError(
            f"step_bound must be a positive finite number; got {step_bound!r}. "
            "step_bound=None takes the full Newton step"
        )
    if not isinstance(step_search, (bool, np.bool_)):
        raise ValueError(f"step_search must be True or False; got {step_search!r}")
    if step_bound is None:
        if not step_search:
            raise MethodConfigurationError.from_refusal(STEP_SEARCH_REFUSAL)
        return
    if targeting == "one_step":
        raise MethodConfigurationError.from_refusal(
            STEP_BOUND_ONE_STEP_REFUSAL
            if keyword == "algorithm"
            else TARGETING_STEP_BOUND_ONE_STEP_REFUSAL
        )
    if fluctuation == "linear":
        raise MethodConfigurationError.from_refusal(LINEAR_RULE_REFUSAL)


@dataclass(frozen=True)
class StopContext:
    """What a declared stopping rule needs besides the score itself.

    Parameters
    ----------
    units : ndarray of int or None
        The unit code of each row the solver receives.  Rows that share a code are one
        unit, a cluster.  ``None`` means every row is its own unit.
    span : float
        The outcome range, :attr:`cleverly.utils.bounds.OutcomeScaler.range`.  The solver
        works on the ``[0, 1]`` scale and a rule judges the score in the outcome's units.
    positive : ndarray of bool or None
        Rows with positive observation weight, or None when all rows contribute.
    share : float or None
        The share of positive rows in the full sample, over which the weights have mean one.
        Read from ``positive`` by default; :meth:`restrict` keeps the full sample's.
    """

    units: IntArray | None
    span: float
    positive: BoolArray | None = None
    share: float | None = None

    def __post_init__(self) -> None:
        if self.positive is not None and self.share is None:
            object.__setattr__(self, "share", float(np.mean(self.positive)))
        if not (np.isfinite(self.span) and self.span > 0.0):
            raise ValueError(f"span must be a positive finite number; got {self.span!r}")
        if self.units is not None and np.asarray(self.units).ndim != 1:
            raise ValueError("units must be a one-dimensional array with one code per row")

    def restrict(self, rows: IntArray | BoolArray) -> StopContext:
        """The context of a subset of the rows, as a fold or a candidate solves them.

        Parameters
        ----------
        rows : ndarray
            Row indices, or a boolean mask, into the rows this context describes.

        Returns
        -------
        StopContext
            The same ``span``, with the unit codes of those rows.  The unit count of the
            subset counts distinct codes on rows with positive weight.
        """
        if self.units is None and self.positive is None:
            return self
        units = None if self.units is None else np.asarray(self.units)[rows]
        positive = None if self.positive is None else self.positive[rows]
        return StopContext(units, self.span, positive, self.share)

    @property
    def score_factor(self) -> float:
        """What a mean over the rows of this solve is multiplied by when they leave it.

        Without the rows of weight zero the weights would be ``share`` times as large and the
        divisor would count the positive rows.  The two cancel on the full sample, and not on a
        fold whose own share differs.
        """
        if self.positive is None or self.share is None:
            return 1.0
        return self.share * self.positive.size / int(np.count_nonzero(self.positive))

    def active(self, contributions: FloatArray) -> tuple[FloatArray, StopContext]:
        """The contributions and units that remain when the rows of weight zero leave.

        Parameters
        ----------
        contributions : ndarray
            Score contributions on all rows of this solve.

        Returns
        -------
        tuple of ndarray and StopContext
            Contributions and units on the positive rows, in weights that have mean one over the
            positive rows of the full sample.  A score on all rows compares with them after it
            is multiplied by :attr:`score_factor`.
        """
        keep = self.positive
        if keep is None or self.share is None:
            return contributions, self
        units = None if self.units is None else self.units[keep]
        return contributions[keep] * self.share, StopContext(units, self.span)


def unit_influence(contributions: FloatArray, units: IntArray | None) -> tuple[FloatArray, int]:
    """Per-unit influence ``IC_uj = (n_u / n) * sum_{i in u} c_ij``, and the unit count.

    Without ``units`` every row is a unit and the contributions are returned as they are.
    """
    c = np.asarray(contributions, dtype=float)
    n = c.shape[0]
    if units is None:
        return c, n
    codes = np.asarray(units)
    if codes.shape[0] != n:
        raise ValueError(
            f"the stop context holds {codes.shape[0]} unit code(s) for {n} row(s); a "
            "solver's context must describe exactly the rows it receives"
        )
    _, inverse = np.unique(codes, return_inverse=True)
    n_units = int(inverse.max()) + 1 if n else 0
    sums = np.column_stack(
        [np.bincount(inverse, weights=c[:, j], minlength=n_units) for j in range(c.shape[1])]
    )
    return (n_units / n) * sums, n_units


def rule_contributions(
    y: FloatArray,
    q_star: FloatArray,
    h: FloatArray,
    weights: FloatArray,
    mask: BoolArray,
    span: float,
    arm_curves: Mapping[int, FloatArray] | None = None,
) -> FloatArray:
    """Per-row contribution of each score column, in the outcome's units.

    The default column is the score column ``span * w * h * (Y - Q*)``, zero where the
    outcome is unobserved.  A column listed in ``arm_curves`` targets one arm mean and takes
    the full curve ``span * (w * h * (Y - Q*) + Q*_a(W) - P_n Q*_a)``, whose sample SD is the
    arm mean's standard error times ``sqrt(n)``.

    Parameters
    ----------
    y, q_star, h, weights, mask
        As :func:`score_columns` reads them.
    span : float
        The outcome range.
    arm_curves : mapping of int to ndarray, optional
        Column index to the targeted counterfactual prediction ``Q*_a(W)`` of the arm that
        column targets.
    """
    residual = np.zeros_like(y)
    residual[mask] = y[mask] - q_star[mask]
    score_part = (weights * residual)[:, None] * h
    out = span * score_part
    for column, q_arm in (arm_curves or {}).items():
        out[:, column] = span * (score_part[:, column] + q_arm - q_arm.mean())
    return np.asarray(out, dtype=float)


def rule_thresholds(contributions: FloatArray, stop: StopContext, stopping: str) -> FloatArray:
    """The threshold of each score column under a declared rule, in the outcome's units.

    ``sample_size`` is ``1 / n_u``.  ``scaled_var`` is ``sd_j / (sqrt(n_u) * min(log n_u,
    10))`` with ``sd_j`` the sample SD (``ddof=1``) of the per-unit influence of column ``j``,
    which is the ``tmle3`` ``check_convergence`` formula.
    """
    if stopping not in ("scaled_var", "sample_size"):
        raise ValueError(f"no threshold is defined for stopping={stopping!r}")
    factor = stop.score_factor
    contributions, stop = stop.active(contributions)
    influence, n_units = unit_influence(contributions, stop.units)
    columns = influence.shape[1]
    if stopping == "sample_size":
        return np.full(columns, 1.0 / n_units / factor)
    if n_units < 2:
        raise ValueError(
            "stopping='scaled_var' needs at least two units to estimate a standard deviation; "
            f"got {n_units}"
        )
    sd = np.std(influence, axis=0, ddof=1) / factor
    return np.asarray(sd / (np.sqrt(n_units) * min(np.log(n_units), 10.0)), dtype=float)


def rule_ratio_at(
    score: FloatArray, contributions: FloatArray, stop: StopContext, stopping: str
) -> tuple[FloatArray, float]:
    """Thresholds, and the largest score over its threshold, at one pair of score and fit.

    This is the single place thresholds are computed.  A ratio is valid only at the pair it
    was computed at: a caller that moves the fit after a solve calls this again on the
    score and the contributions of the moved fit.

    Parameters
    ----------
    score : ndarray
        ``P_n S_j`` per column, on the ``[0, 1]`` scale, as :func:`score_columns` returns it.
    contributions : ndarray
        :func:`rule_contributions` at the same fit, one column per score column.
    stop : StopContext
        The units of the rows and the outcome range.
    stopping : {"scaled_var", "sample_size"}
        The declared rule.

    Returns
    -------
    thresholds : ndarray
        One per column, in the outcome's units.
    ratio : float
        ``max_j |P_n S_j| * span / threshold_j``.  The rule is met when it is at most one.
    """
    thresholds = rule_thresholds(contributions, stop, stopping)
    if score.size == 0:
        return thresholds, 0.0
    statistic = np.abs(score) * stop.span
    return thresholds, float(np.max(statistic / np.maximum(thresholds, 1e-300)))


def joint_rule_ratio(
    score: FloatArray, contributions: FloatArray, stop: StopContext, stopping: str
) -> float:
    r"""The largest score over its threshold, over every combination of the columns.

    A basis that the user codes has no columns of its own, so a declared rule is asked of every
    combination :math:`Ha` at once, and the answer is the same at every coding.

    ``scaled_var`` gives :math:`\sqrt{s^\top C^{-1} s}\,\sqrt{n_u}\,\min(\log n_u, 10)` with
    :math:`C` the sample covariance of the per-unit influence: the largest value over ``a`` of the
    ratio :func:`rule_ratio_at` computes for the column :math:`Ha`.  Eigenvalues of :math:`C` below
    1e-10 of the largest are dropped, and the ratio is infinite when more than 1e-10 of the score
    lies outside the directions kept.  ``sample_size`` gives :math:`n_u \lVert s \rVert`: the bar
    :math:`1/n_u` asked of every combination whose covariate has unit weighted mean square.

    Parameters
    ----------
    score : ndarray
        The score in the outcome's units, in a basis whitened by the design's Gram matrix under
        ``sample_size``, and by any whitening of the design under ``scaled_var``.
    contributions : ndarray
        ``(n, p)`` the contribution of each row in the same basis and units.
    stop : StopContext
        The units of the rows.
    stopping : {"scaled_var", "sample_size"}
        The declared rule.

    Returns
    -------
    float
        The ratio.  The rule is met when it is at most one.
    """
    if not np.any(score):
        return 0.0
    factor = stop.score_factor
    contributions, stop = stop.active(contributions)
    influence, n_units = unit_influence(contributions, stop.units)
    if stopping == "sample_size":
        # The Gram matrix that whitens the score carries the same factor.
        return float(n_units * np.linalg.norm(score) * math.sqrt(factor))
    score = score * factor
    centred = influence - influence.mean(axis=0)
    values, vectors = np.linalg.eigh(centred.T @ centred / (n_units - 1))
    kept = values > 1e-10 * max(float(values[-1]), 1e-300)
    along = vectors[:, kept].T @ score
    if np.linalg.norm(score - vectors[:, kept] @ along) > 1e-10 * np.linalg.norm(score):
        return math.inf
    return float(
        np.linalg.norm(along / np.sqrt(values[kept]))
        * np.sqrt(n_units)
        * min(np.log(n_units), 10.0)
    )


#: The warning of a targeting step whose score equation has no finite solution.  No option of the
#: solver changes that, so it names none.
NO_ROOT_WARNING = (
    "the targeting step has no finite solution: a combination of its columns separates the "
    "outcomes, so {rows} fitted value(s) run to an end of the outcome range"
)


def ruled_warning(
    stopping: str, steps: int, ratio: float, cause: str, *, joint: bool = False
) -> str:
    """The warning of a targeting step that did not meet its declared rule.

    ``joint`` says that the ratio was taken over every combination of the columns
    (:func:`joint_rule_ratio`).
    """
    over = ", over every combination of the terms" if joint else ""
    return (
        f"targeting step did not meet the {stopping} stopping rule after {steps} "
        f"iteration(s) (largest score over its threshold{over} = {ratio:.3g}): {cause}"
    )


#: The line a result prints under a declared stopping rule: the largest score residual in
#: standard errors, and that the interval adds the residual to its half-width.
RESIDUAL_LINE = (
    "stopping rule {rule}: the largest score residual is {b:.3g} standard errors, on {name}. "
    "Each Wald interval and band adds the residual of its own quantity to its half-width."
)

#: The line a result prints when the targeting did not meet its declared stopping rule.
RULE_FAILURE_LINE = "the targeting did not meet the {rule} stopping rule; {detail}"


def rule_coverage_floor(cap: float, alpha: float) -> float:
    r"""The asymptotic coverage floor of the plain Wald interval under a residual cap.

    :math:`2\Phi(z - c) - 1` with :math:`z = \Phi^{-1}(1 - \alpha/2)`, floored at zero.
    When the estimate's error is :math:`\widehat{se}\,(Z - B)` with :math:`Z` asymptotically
    standard normal and :math:`|B| \le c` on every draw, for a cap :math:`c` fixed before
    the data are read, the plain interval :math:`\hat\psi \pm z\,\widehat{se}` covers
    whenever :math:`|Z| \le z - c`, and that event has this probability. The floor is
    sharp: :math:`B = -c\,\mathrm{sign}(Z)` attains it. A residual measured on the fit is
    not such a cap, so this is computed only from the a priori cap of a declared rule
    (``rule_bound_se`` of :func:`cleverly.validation.score.score_check`). The interval
    the package reports under a declared rule adds the residual to its half-width and does
    not need the floor.

    Parameters
    ----------
    cap : float
        The cap :math:`c` on the residual, in standard errors. The sign does not matter.
    alpha : float
        The significance level of the interval.

    Returns
    -------
    float
        The floor, ``nan`` for a non-finite cap.

    Examples
    --------
    >>> from cleverly.fluctuation._score import rule_coverage_floor
    >>> f"{rule_coverage_floor(0.0, 0.05):.4f}"
    '0.9500'
    >>> f"{rule_coverage_floor(0.1316, 0.05):.4f}"
    '0.9325'
    """
    if not np.isfinite(cap):
        return float("nan")
    c = abs(float(cap))
    z = reference_quantile(alpha)
    return float(max(0.0, 2.0 * _normal_cdf(z - c) - 1.0))


def _normal_cdf(x: float) -> float:
    """The standard normal distribution function, from the complementary error function."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def residual_se(estimate: ParameterEstimate) -> float:
    """The mean of an estimate's influence curve, in its own standard errors.

    ``|P_n IC| / se`` on the scale the estimate is inferred on.  It is the bias that an
    unsolved score equation leaves, expressed so that it compares with an interval's half
    width.  The standard error is the curve's own
    (:attr:`~cleverly.ParameterEstimate.curve_std_error`), so neither the covariance between
    folds of a learned rule nor the boundary-node supplement makes a residual look smaller.
    ``nan`` when the standard error is zero or not finite.
    """
    error = estimate.curve_std_error
    if not (np.isfinite(error) and error > 0.0):
        return float("nan")
    return float(abs(estimate.score) / error)


def residual_line(estimates: Mapping[str, ParameterEstimate], rule: str) -> str:
    """The pinned line of a result under a declared stopping rule.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The result's estimates.
    rule : str
        The declared rule, ``"scaled_var"`` or ``"sample_size"``.

    Returns
    -------
    str
        :data:`RESIDUAL_LINE` filled at the estimand with the largest residual, or the empty
        string when no estimate has a finite residual.
    """
    residuals = {name: residual_se(estimate) for name, estimate in estimates.items()}
    finite = {name: value for name, value in residuals.items() if np.isfinite(value)}
    if not finite:
        return ""
    name = max(finite, key=lambda key: finite[key])
    return RESIDUAL_LINE.format(rule=rule, b=finite[name], name=name)


def rule_failure_line(rule: str, detail: str) -> str:
    """The pinned line of a result whose targeting did not meet its declared rule."""
    return RULE_FAILURE_LINE.format(rule=rule, detail=detail)

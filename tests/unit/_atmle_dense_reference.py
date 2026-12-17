"""The adaptive TMLE working-model lasso as it was computed at cleverly-tmle ``bcf54f01``.

The dense reference that X141 (wide dictionaries) checks its streamed, moment-based selection
against: the R-loss problem built on a dense ``z``, the warm-started feature-sign path with its
coordinate-descent fallback, and the cross-validated selection. Copied verbatim from
``src/cleverly/estimators/atmle.py`` at that commit, with only the imports adapted.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from typing import Any

import numpy as np
import scipy.linalg

from cleverly._typing import FloatArray, IntArray
from cleverly.estimators.atmle import LassoSolution, Selection
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.utils.memos import without_memos

# The bcf54f01 constants, pinned here so that a change to the shipped ones cannot move the
# reference with them (X141 C1 design review, minor 6).
KKT_TOLERANCE = 1e-8
_N_LAMBDA = 100
_RANK_TOLERANCE = 1e-10


class _RLoss:
    r"""The R-loss lasso on one set of rows, with its leading columns unpenalized.

    The objective in ``b`` is

    .. math::

        \frac{1}{2N} \sum_i \{r_i - m_i \phi(W_i)^\top b\}^2
        + \lambda \sum_{j \ge k} s_j |b_j|, \qquad N = \sum_i m_i^2,

    with ``m`` the multiplier (``A - g`` or ``S - Pi``), ``r`` the response and ``s_j`` the
    standard deviation of column ``j`` under the weights ``m^2``. It is ``cv.glmnet``'s
    weighted least squares of ``r / m`` on ``phi`` with weights ``m^2`` and standardized
    columns, written without the division. The ``k`` unpenalized columns are partialled out
    exactly (Frisch-Waugh) after the scaling, so the penalty scales do not change.
    """

    def __init__(
        self, basis: FloatArray, multiplier: FloatArray, response: FloatArray, n_unpenalized: int
    ) -> None:
        self.basis = np.asarray(basis, dtype=float)
        self.multiplier = np.asarray(multiplier, dtype=float)
        self.response = np.asarray(response, dtype=float)
        self.k = int(n_unpenalized)
        self.x = self.multiplier[:, None] * self.basis
        weights = self.multiplier**2
        self.total = float(np.sum(weights))
        if not self.total > 0.0:
            raise ValueError("the R-loss lasso needs a nonzero multiplier on some row")
        penalized = self.basis[:, self.k :]
        center = (weights @ penalized) / self.total
        scale = np.sqrt((weights @ (penalized - center) ** 2) / self.total)
        informative = weights > 0.0
        constant = np.ptp(penalized[informative], axis=0) == 0.0
        scale = np.where(constant | ~(scale > 0.0), 0.0, scale)
        self.usable = np.flatnonzero(scale > 0.0) + self.k
        self.scale = scale[self.usable - self.k]
        q, r = np.linalg.qr(self.x[:, : self.k])
        diagonal = np.abs(np.diag(r))
        if self.k and diagonal.min() <= _RANK_TOLERANCE * max(diagonal.max(), 1e-300):
            raise ValueError("the unpenalized working-model columns are collinear on these rows")
        self.q, self.r = q, r
        self.y = self.response - q @ (q.T @ self.response)
        z = self.x[:, self.usable]
        self.z = (z - q @ (q.T @ z)) / self.scale
        self.lambda_max = (
            float(np.max(np.abs(self.z.T @ self.y))) / self.total if self.usable.size else 0.0
        )

    @cached_property
    def xu(self) -> FloatArray:
        """The penalized columns of ``x``, copied once, when coefficients() first needs them.

        Built lazily so that the full-row problem holds no copy while the fold problems are
        solved, and a problem with no unpenalized column never builds it. It is the same copy,
        values and layout, that each call used to make.
        """
        return self.x[:, self.usable]

    def __getstate__(self) -> dict[str, Any]:
        """Pickle the problem without the column copy that :attr:`xu` memoized.

        Returns
        -------
        dict of str to Any
            The instance state, without the entries a ``cached_property`` owns.
        """
        return without_memos(type(self), self.__dict__)

    def grid(self) -> FloatArray:
        n, p = self.basis.shape
        if self.lambda_max == 0.0:
            return np.array([0.0])
        ratio = 1e-4 if n >= p else 1e-2
        grid = self.lambda_max * np.exp(np.linspace(0.0, np.log(ratio), _N_LAMBDA))
        grid[0] = self.lambda_max
        return np.asarray(grid, dtype=float)

    def coefficients(self, standardized: FloatArray) -> FloatArray:
        """Original-scale coefficients from the penalized standardized ones."""
        coef = np.zeros(self.basis.shape[1])
        coef[self.usable] = standardized / self.scale
        if self.k:
            rest = self.response - self.xu @ coef[self.usable]
            coef[: self.k] = scipy.linalg.solve_triangular(self.r, self.q.T @ rest)
        return coef

    def kkt(self, coef: FloatArray, penalty: float) -> float:
        gradient = self.x.T @ (self.x @ coef - self.response) / self.total
        values = [float(np.max(np.abs(gradient[: self.k]))) if self.k else 0.0]
        if self.usable.size:
            standardized = gradient[self.usable] / self.scale
            beta = coef[self.usable]
            nonzero = beta != 0.0
            if np.any(nonzero):
                values.append(
                    float(np.max(np.abs(standardized[nonzero] + penalty * np.sign(beta[nonzero]))))
                )
            if np.any(~nonzero):
                values.append(
                    float(np.max(np.maximum(np.abs(standardized[~nonzero]) - penalty, 0)))
                )
        return max(values)

    def tolerance(self) -> float:
        return KKT_TOLERANCE * (self.lambda_max if self.lambda_max > 0.0 else 1.0)

    def path(self, grid: FloatArray) -> list[FloatArray]:
        """The original-scale coefficients at each penalty, warm-started down the grid."""
        values = np.asarray(grid, dtype=float)
        if values.size > 1 and np.any(np.diff(values) >= 0.0):
            raise ValueError("the penalty grid must be strictly decreasing")
        if np.any(values < 0.0):
            raise ValueError("penalties must be non-negative")
        out: list[FloatArray] = []
        gram = self.z.T @ self.z / self.total
        linear = self.z.T @ self.y / self.total
        standardized = np.zeros(self.usable.size)
        for lam in values:
            if self.usable.size and lam > 0.0:
                standardized = _lasso(gram, linear, float(lam), standardized)
            elif self.usable.size:
                standardized = np.linalg.lstsq(self.z, self.y, rcond=None)[0]
            out.append(self.coefficients(standardized))
        return out

    def solve(self, grid: FloatArray) -> list[LassoSolution]:
        values = np.asarray(grid, dtype=float)
        return [
            LassoSolution(float(lam), coef, self.kkt(coef, float(lam)))
            for lam, coef in zip(values, self.path(values), strict=True)
        ]


def _lasso_objective(gram: FloatArray, linear: FloatArray, penalty: float, c: FloatArray) -> float:
    return float(0.5 * c @ gram @ c - linear @ c + penalty * np.sum(np.abs(c)))


def _slack(linear: FloatArray, penalty: float) -> float:
    """The optimality slack of the inner solvers, ``1e-12`` of the problem's scale."""
    return 1e-12 * max(penalty, float(np.max(np.abs(linear))), 1e-300)


def _optimality(gram: FloatArray, linear: FloatArray, penalty: float, c: FloatArray) -> float:
    """The Karush-Kuhn-Tucker residual of ``c'Gc / 2 - b'c + lambda |c|_1`` at ``c``."""
    gradient = gram @ c - linear
    nonzero = c != 0.0
    residual = np.where(
        nonzero,
        np.abs(gradient + penalty * np.sign(c)),
        np.maximum(np.abs(gradient) - penalty, 0.0),
    )
    return float(np.max(residual)) if residual.size else 0.0


def _lasso(gram: FloatArray, linear: FloatArray, penalty: float, start: FloatArray) -> FloatArray:
    """Minimize ``c'Gc / 2 - b'c + lambda |c|_1`` to the slack of :func:`_slack`.

    Feature-sign search (:func:`_feature_sign`) runs first. In floating point it can stop
    short of the optimality conditions, for example when it can no longer lower the
    objective. The problem is convex and always has a solution for ``lambda > 0``, so a
    stall is a solver failure: the search then continues by coordinate descent with an
    exact solve on its support and signs (:func:`_coordinate_descent`), and returns the
    point with the smaller optimality residual.
    """
    c = _feature_sign(gram, linear, penalty, start)
    slack = _slack(linear, penalty)
    residual = _optimality(gram, linear, penalty, c)
    if residual <= slack:
        return c
    fallback = _coordinate_descent(gram, linear, penalty, c)
    return fallback if _optimality(gram, linear, penalty, fallback) < residual else c


def _feature_sign(
    gram: FloatArray, linear: FloatArray, penalty: float, start: FloatArray
) -> FloatArray:
    """Minimize ``c'Gc / 2 - b'c + lambda |c|_1`` exactly by feature-sign search.

    The active-set method of Lee, Battle, Raina and Ng (2007, Algorithm 1), started from
    ``start``, the solution at the previous penalty of the grid. Each step solves the
    quadratic on the active set with its signs fixed and moves to the lowest objective among
    that solution and the points where an active coefficient crosses zero. A zero
    coefficient whose gradient exceeds the penalty joins the active set, with the sign that
    lowers the objective, only once the active coefficients meet their optimality
    conditions, as the algorithm's step 4 requires. Entering a coefficient while the active
    set is still off its optimum lets two near-collinear columns trade places forever, each
    step lowering the objective by less than the last. When the entering coefficient's sign
    flips in the active-set solution and no point of the segment descends, an exact
    coordinate step on the entering coefficient is taken instead, and when a coefficient
    crosses zero too early in the segment to lower the objective in floating point, the
    search moves to that crossing and drops it. The search ends when the optimality
    conditions hold to the slack of :func:`_slack`, or when it can make no progress; the
    caller checks them again.
    """
    c = np.array(start, dtype=float)
    slack = _slack(linear, penalty)
    for _ in range(20 * c.size + 100):
        gradient = gram @ c - linear
        signs = np.sign(c)
        active = np.flatnonzero(signs)
        settled = active.size == 0 or bool(
            np.max(np.abs(gradient[active] + penalty * signs[active])) <= slack
        )
        entering = -1
        zero = c == 0.0
        if settled and np.any(zero):
            candidates = np.where(zero, np.abs(gradient), -np.inf)
            j = int(np.argmax(candidates))
            if candidates[j] > penalty + slack:
                signs[j] = -np.sign(gradient[j])
                entering = j
        if settled and entering < 0:
            return c
        active = np.flatnonzero(signs)
        sub = gram[np.ix_(active, active)]
        rhs = linear[active] - penalty * signs[active]
        try:
            target = np.linalg.solve(sub, rhs)
        except np.linalg.LinAlgError:
            target = np.linalg.lstsq(sub, rhs, rcond=None)[0]
        current = c[active]
        direction = target - current
        moving = (current != 0.0) & (direction != 0.0)
        crossing = np.full(current.size, np.inf)
        crossing[moving] = -current[moving] / direction[moving]
        steps = np.unique(np.append(crossing[(crossing > 0.0) & (crossing < 1.0)], 1.0))
        best, best_value = c, _lasso_objective(gram, linear, penalty, c)
        for step in steps:
            point = current + step * direction
            point[crossing == step] = 0.0
            trial = np.zeros_like(c)
            trial[active] = point
            value = _lasso_objective(gram, linear, penalty, trial)
            if value < best_value:
                best, best_value = trial, value
        if best is c and entering < 0:
            if steps[0] >= 1.0:
                return c
            # A coefficient crosses zero at a step too short to lower the objective in
            # floating point. Moving to that crossing drops it from the active set.
            best = np.zeros_like(c)
            point = current + steps[0] * direction
            point[crossing == steps[0]] = 0.0
            best[active] = point
        elif best is c:
            # The entering coefficient's sign flipped in the active-set solution, so the
            # segment holds no descent. An exact coordinate step on it always descends,
            # because its gradient exceeds the penalty.
            best = c.copy()
            excess = abs(gradient[entering]) - penalty
            best[entering] = -np.sign(gradient[entering]) * excess / gram[entering, entering]
        c = best
    return c


#: The most sweeps of the coordinate-descent fallback of the lasso.
_MAX_SWEEPS = 100_000

#: The ratio of the smallest to the largest singular value of a support's Gram block at
#: or below which its columns count as dependent (the square root of machine epsilon).
_DEPENDENT = float(np.sqrt(np.finfo(float).eps))

#: The smallest share of a null direction, relative to its largest entry, that marks a
#: column of a dependent support as one of the dependent columns.
_DEPENDENT_SHARE = 1e-6


def _coordinate_descent(
    gram: FloatArray, linear: FloatArray, penalty: float, start: FloatArray
) -> FloatArray:
    """Minimize ``c'Gc / 2 - b'c + lambda |c|_1`` by cyclic coordinate descent.

    Coordinate descent converges to a minimizer of this convex objective from any start
    when every diagonal entry of ``G`` is positive (Tseng 2001), which holds for the
    standardized columns. Every ten sweeps the quadratic is solved exactly on the current
    support with its signs fixed; that point is returned once it meets the optimality
    conditions to the slack of :func:`_slack`, so the result is the exact solution and not
    an approximation to the descent's own tolerance (:func:`_support_solution`, which also
    handles nearly dependent supports). Without such a point the last iterate is returned.
    """
    c = np.array(start, dtype=float)
    slack = _slack(linear, penalty)
    diagonal = np.diag(gram).copy()
    gradient = gram @ c - linear
    searched: set[bytes] = set()
    for sweep in range(_MAX_SWEEPS):
        for j in range(c.size):
            rho = diagonal[j] * c[j] - gradient[j]
            new = np.sign(rho) * max(abs(rho) - penalty, 0.0) / diagonal[j]
            change = new - c[j]
            if change != 0.0:
                gradient += change * gram[:, j]
                c[j] = new
        if sweep % 10 == 9:
            polished = _support_solution(
                gram, linear, penalty, np.sign(c), np.flatnonzero(c), slack, searched
            )
            if polished is not None:
                return polished
            gradient = gram @ c - linear
    return c


def _support_solution(
    gram: FloatArray,
    linear: FloatArray,
    penalty: float,
    signs: FloatArray,
    active: IntArray,
    slack: float,
    searched: set[bytes] | None = None,
) -> FloatArray | None:
    """The exact lasso solution with support ``active`` and these signs, if there is one.

    The quadratic is solved on ``active`` with the signs fixed, and the point is returned
    when its signs agree and it meets the optimality conditions to the slack of
    :func:`_slack`; otherwise the result is ``None``.

    When the columns of ``active`` are nearly dependent, as two near-duplicate dictionary
    columns are, the restricted quadratic is nearly flat along the null direction of its
    Gram block while its linear term generally is not. Its minimizer then lies far along
    that direction, past the point where a coefficient reaches zero, or does not exist in
    floating point, so the solution lies on a support without one of the dependent columns.
    With exactly one such direction, each support without one of its columns is solved, the
    columns with the largest share of the direction first, and a point is returned only once
    it meets the conditions; that costs at most one solve per column, and a support and signs
    already searched in ``searched`` are not searched again. A support with several
    near-null directions, as in a design with more columns than rows, is left to the descent,
    since searching its subsets grows factorially with their number. Coordinate descent
    cannot get there by itself: along a direction of curvature near zero it moves by steps
    the size of the optimality residual, so it would need far more than :data:`_MAX_SWEEPS`
    sweeps. Whether the lasso meets such a support at all depends on rounding: on an AMD
    EPYC runner a near-collinear dictionary sent feature-sign search to the fallback, which
    then ran all :data:`_MAX_SWEEPS` sweeps, about a second each time, where on an Intel one
    feature-sign search met the slack.
    """
    polished = np.zeros_like(signs)
    if not active.size:
        return polished if _optimality(gram, linear, penalty, polished) <= slack else None
    sub = gram[np.ix_(active, active)]
    rhs = linear[active] - penalty * signs[active]
    polished[active], _, _, singular = np.linalg.lstsq(sub, rhs, rcond=None)
    consistent = np.all(np.sign(polished[active]) == signs[active])
    if consistent and _optimality(gram, linear, penalty, polished) <= slack:
        return polished
    if searched is None or np.count_nonzero(singular <= _DEPENDENT * singular[0]) != 1:
        return None
    key = active.tobytes() + signs[active].tobytes()
    if key in searched:
        return None
    searched.add(key)
    null = np.linalg.svd(sub)[2][-1]
    share = np.abs(null)
    for k in np.argsort(-share, kind="stable"):
        if share[k] <= _DEPENDENT_SHARE * share.max():
            break
        found = _support_solution(gram, linear, penalty, signs, np.delete(active, k), slack)
        if found is not None:
            return found
    return None


def penalty_grid(
    basis: FloatArray, multiplier: FloatArray, response: FloatArray, n_unpenalized: int
) -> FloatArray:
    """``cv.glmnet``'s default penalty grid for the R-loss lasso.

    ``lambda_max`` is the smallest penalty at which every penalized coefficient is zero.
    The grid holds 100 log-spaced values from ``lambda_max`` down to ``lambda_max * ratio``,
    with ``ratio = 1e-4`` when the rows are at least as many as the columns and ``1e-2``
    otherwise. With no penalized column that varies, or a response orthogonal to every
    penalized column, the grid is ``[0]``.

    Parameters
    ----------
    basis : ndarray of float
        The ``(n, J)`` dictionary columns.
    multiplier : ndarray of float
        ``A - g`` or ``S - Pi`` on each row.
    response : ndarray of float
        The pseudo-response on each row, such as ``Y - theta``.
    n_unpenalized : int
        The number of leading columns that carry no penalty.

    Returns
    -------
    ndarray of float
        The penalties, strictly decreasing.
    """
    return _RLoss(basis, multiplier, response, n_unpenalized).grid()


def lasso_solutions(
    basis: FloatArray,
    multiplier: FloatArray,
    response: FloatArray,
    n_unpenalized: int,
    grid: Sequence[float] | FloatArray,
) -> list[LassoSolution]:
    r"""Solve the R-loss lasso at each penalty of a grid.

    The objective at penalty ``lambda`` is

    .. math::

        \frac{1}{2N} \sum_i \{r_i - m_i \phi_i^\top b\}^2 + \lambda \sum_{j \ge k} s_j |b_j|,
        \qquad N = \sum_i m_i^2,

    with ``s_j`` the standard deviation of column ``j`` under the weights ``m^2``. A penalized
    column that is constant on the rows takes no coefficient. The leading ``k`` columns are
    partialled out exactly, the rest are solved by feature-sign search, an
    active-set method that solves exactly on the active columns and their signs, along the
    penalty grid. Where the search stalls short of the optimality conditions, coordinate
    descent with an exact solve on its support continues from it, and the solution is
    checked against the optimality conditions. A penalty of 0 gives least squares.

    Parameters
    ----------
    basis : ndarray of float
        The ``(n, J)`` dictionary columns.
    multiplier : ndarray of float
        ``A - g`` or ``S - Pi`` on each row.
    response : ndarray of float
        The pseudo-response on each row.
    n_unpenalized : int
        The number of leading columns that carry no penalty.
    grid : sequence of float
        The penalties, strictly decreasing.

    Returns
    -------
    list of LassoSolution
        One solution per penalty, with its Karush-Kuhn-Tucker residual.
    """
    return _RLoss(basis, multiplier, response, n_unpenalized).solve(np.asarray(grid, float))


def kkt_residual(
    basis: FloatArray,
    multiplier: FloatArray,
    response: FloatArray,
    n_unpenalized: int,
    solution: LassoSolution,
) -> float:
    """The Karush-Kuhn-Tucker residual of a solution of the R-loss lasso.

    The largest of: the absolute gradient in an unpenalized coefficient; for a nonzero
    penalized coefficient on the standardized scale, ``|gradient + lambda sign(b)|``; for a
    zero one, ``max(0, |gradient| - lambda)``.

    Parameters
    ----------
    basis : ndarray of float
        The ``(n, J)`` dictionary columns.
    multiplier : ndarray of float
        ``A - g`` or ``S - Pi`` on each row.
    response : ndarray of float
        The pseudo-response on each row.
    n_unpenalized : int
        The number of leading columns that carry no penalty.
    solution : LassoSolution
        The solution to check, on the original scale of ``basis``.

    Returns
    -------
    float
        The residual.
    """
    problem = _RLoss(basis, multiplier, response, n_unpenalized)
    return problem.kkt(np.asarray(solution.coef, dtype=float), solution.penalty)


def select_working_model(
    basis: FloatArray,
    multiplier: FloatArray,
    response: FloatArray,
    n_unpenalized: int,
    inner: IntArray,
) -> Selection:
    """Choose a working model by the cross-validated R-loss lasso.

    The grid comes from :func:`penalty_grid` on every row. Inner fold ``k`` solves the
    lasso of :func:`lasso_solutions` on the rows outside it and scores the rows inside it by
    ``sum (r - m phi'b)^2``. The risk at a penalty is that sum over the folds divided by
    ``sum m^2``, and the chosen penalty is the largest that attains the smallest risk, as
    ``cv.glmnet``'s ``lambda.min``.

    Parameters
    ----------
    basis : ndarray of float
        The ``(n, J)`` dictionary columns on the selection rows.
    multiplier : ndarray of float
        ``A - g`` or ``S - Pi`` on each selection row.
    response : ndarray of float
        The pseudo-response on each selection row.
    n_unpenalized : int
        The number of leading columns that carry no penalty.
    inner : ndarray of int
        The inner fold of each selection row.

    Returns
    -------
    Selection
        The chosen penalty, the selected columns and the cross-validated risk.

    Raises
    ------
    CapabilityError
        When the solution at the chosen penalty misses the Karush-Kuhn-Tucker tolerance.
    """
    problem = _RLoss(basis, multiplier, response, n_unpenalized)
    grid = problem.grid()
    assignment = np.asarray(inner, dtype=np.int64)
    loss = np.zeros(grid.size)
    if grid.size > 1:
        for fold in np.unique(assignment):
            held = assignment == fold
            sub = _RLoss(basis[~held], multiplier[~held], response[~held], n_unpenalized)
            # The held rows are sliced once per fold, not once per penalty. The fold paths
            # compute no KKT residual: only the final solution's is read.
            basis_held, multiplier_held = basis[held], multiplier[held]
            response_held = response[held]
            for k, coef in enumerate(sub.path(grid)):
                fitted = multiplier_held * (basis_held @ coef)
                loss[k] += float(np.sum((response_held - fitted) ** 2))
            # Released before the next fold's problem is built, which keeps the peak below the
            # replaced code's.
            del sub, basis_held, multiplier_held, response_held
    risk = loss / problem.total
    index = int(np.flatnonzero(risk == risk.min())[0])
    penalty = float(grid[index])
    coef = problem.path(grid[: index + 1])[-1]
    solution = LassoSolution(penalty, coef, problem.kkt(coef, penalty))
    if not solution.kkt <= problem.tolerance():
        raise CapabilityError(
            f"The working-model lasso did not reach its optimality tolerance at penalty "
            f"{solution.penalty:.3g}: the Karush-Kuhn-Tucker residual is {solution.kkt:.3g}, "
            f"above {problem.tolerance():.3g}. The declared dictionary is too collinear or too "
            "large for these rows.",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative=(
                "Pass a smaller or less collinear basis=, for example a transformer with fewer "
                "knots and no pairwise products."
            ),
        )
    selected = np.union1d(
        np.arange(problem.k, dtype=np.int64),
        np.flatnonzero(solution.coef[problem.k :] != 0.0).astype(np.int64) + problem.k,
    )
    return Selection(solution.penalty, selected, solution.coef, grid, risk, solution.kkt)

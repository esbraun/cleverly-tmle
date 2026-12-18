"""The minimum-distance Lasso of a direct Riesz representer, and its two tunings.

On the moment rows of an outer training fold, with mean-one weights ``w`` and the dictionary
columns ``b`` at the observed state and ``b*`` at the intervention state (plan 2.4):

.. code-block:: text

    s_k   = sqrt( sum w b_k^2 / sum w )                      columns scaled, not centered (D18)
    G     = sum w bt bt' / sum w,    M = sum w bt* / sum w    bt = b / s, bt* = b* / s
    rho   = argmin  1/2 rho' G rho - M' rho + sum_k r_k |rho_k|
    r     = l(n) c1 Phi^{-1}(1 - c2 / (2p)) / sqrt(n)
    l(n)  = max(1, ln ln n / ln ln 1000)

which is Chernozhukov, Newey and Singh (2022, arXiv:1809.05224v5, equation (3.7)) halved, so the
first-order condition is ``|(G rho - M)_k| <= r_k`` with equality where ``rho_k != 0``. The
printed Appendix A.1.1 scale is multiplied by ``l(n)``, which diverges more slowly than any
power of ``n``, so the penalty meets Assumption 5's ``epsilon_n = o(r)`` (D21).

The **theorem** tuning (the default, D22) penalizes every column alike with the one scalar ``r``
the rate theorems analyse. ``c1`` comes from :data:`GRID` by the held-out Riesz loss
``sum w [(bt' rho)^2 - 2 bt*' rho]`` over inner folds drawn inside the outer training fold over
its cluster units (D12); each inner fit computes its own scales and ``r`` at its own size. The
fits along the grid are warm started from the largest penalty (D23). The experimental
**appendix** tuning adds the data-driven loadings of Appendix A.1.1: ``r_k = r (D_k + 0.2)``,
``D_k`` the root mean square of ``bt_k alpha - bt*_k`` at the current fit, the cell column's
penalty times ``c3``, at most ``max_iter`` passes from the start ``b^low`` (D13), with
Appendix A.1.2's grid :data:`APPENDIX_GRID`.

The problem has a minimizer only when it is bounded below: along a direction ``v`` with
``G v = 0`` the objective falls without bound when ``M' v > sum_k r_k |v_k|``. By linear
programming duality that holds for no ``v`` exactly when some ``u`` gives
``|(M - G u)_k| <= r_k`` for every ``k``, which :func:`bounded` tests before every solve. Such
a direction is a column the training rows of the cell never span: a covariate level the
intervention state reads and the cell never holds (a positivity violation), or, with more
columns than cell rows, a combination of columns the rows cannot pin down. The test depends on
the penalty, so a small ``c1`` of the grid can be unbounded where a larger one is not. A grid
value unbounded on an inner fold takes an infinite held-out loss; a fit whose chosen penalty is
unbounded, or whose every grid value is, is refused. On a bounded
problem the solver is the coordinate descent with soft thresholding of Appendix A.2, finished
by an exact solve on its active set once the active set and its signs hold across a sweep. The
finish is accepted only when the first-order condition holds on every column with a nonzero
second moment; on a bounded problem the others meet it at zero, so an accepted finish is the
minimizer.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm

from .._typing import FloatArray, IntArray
from ..exceptions import CleverlyError, DataError
from ._moments import ArraySource, Blocks, FoldMoments, TrainingMoments

__all__ = [
    "APPENDIX_GRID",
    "APPENDIX_OFFSET",
    "GRID",
    "Boundedness",
    "DirectFit",
    "Solve",
    "bounded",
    "column_scales",
    "coordinate_descent",
    "fit_direct",
    "fit_members",
    "fit_streamed",
    "inflation",
    "inner_assignment",
    "low_size",
    "moments",
    "penalty_level",
    "riesz_loss",
    "unbounded_error",
]

#: The default grid of ``c1``, searched from its largest value (D20).
GRID: Final[tuple[float, ...]] = (1.25, 1.0, 0.75, 0.5, 0.375, 0.25)

#: Appendix A.1.2's printed grid, read by ``tuning="appendix"``.
APPENDIX_GRID: Final[tuple[float, ...]] = (1.25, 1.0, 0.75, 0.5)

#: The offset Appendix A.1.1 adds to each data-driven loading.
APPENDIX_OFFSET: Final[float] = 0.2

#: The coordinate-descent stopping rule: the largest coordinate change relative to the size of
#: the solution.
SOLVER_TOL: Final[float] = 1e-12

#: The most coordinate-descent sweeps of one solve. With the active-set finish the solves of
#: the default dictionary take tens to about a thousand sweeps; a solve that reaches this
#: warns and withholds the interval (``riesz_score_unsolved``).
MAX_SWEEPS: Final[int] = 10_000

#: The relative size of the part of ``M`` outside the range of ``G`` below which the problem
#: is bounded at any penalty, so the linear program of :func:`bounded` is skipped.
RANGE_TOL: Final[float] = 1e-8

#: The slack of :func:`bounded`'s ratio over one, for the linear program's tolerances.
BOUND_TOL: Final[float] = 1e-7

#: The appendix tuning's stopping rule between loading passes.
PASS_TOL: Final[float] = 1e-6


def inflation(n: int) -> float:
    """``l(n) = max(1, ln ln n / ln ln 1000)``, the penalty's slowly diverging factor (D21).

    Parameters
    ----------
    n : int
        The training size.

    Returns
    -------
    float
        1 up to ``n = 1000``.
    """
    if n <= 1000:
        return 1.0
    return max(1.0, math.log(math.log(n)) / math.log(math.log(1000)))


def penalty_level(n: int, p: int, c1: float, c2: float) -> float:
    """``r = l(n) c1 Phi^{-1}(1 - c2 / (2p)) / sqrt(n)``, the printed scale times ``l(n)``.

    Parameters
    ----------
    n : int
        The training size.
    p : int
        The dictionary's columns.
    c1 : float
        The penalty scale.
    c2 : float
        The level of the normal quantile.

    Returns
    -------
    float
        The penalty of every column under the theorem tuning.
    """
    return inflation(n) * c1 * float(norm.ppf(1.0 - c2 / (2.0 * p))) / math.sqrt(n)


def low_size(p: int) -> int:
    """The columns of ``b^low``: ``max(1, ceil(p/4))`` up to ``p = 60``, ``ceil(p/40)`` above.

    The replication code's rule (D13), not the printed ``dim(b)/40``.

    Parameters
    ----------
    p : int
        The dictionary's columns.

    Returns
    -------
    int
        The number of start columns.
    """
    return max(1, math.ceil(p / 4)) if p <= 60 else math.ceil(p / 40)


def column_scales(columns: FloatArray, weights: FloatArray) -> FloatArray:
    """``s_k``, each column's weighted root mean square; 1 for a column that is zero (D18).

    Parameters
    ----------
    columns : ndarray of shape (n, p)
        The dictionary at the observed state on the moment rows.
    weights : ndarray of shape (n,)
        The mean-one weights of those rows.

    Returns
    -------
    ndarray of shape (p,)
        The scales. A column is divided by its scale and never centered, so it stays zero off
        its cell.
    """
    w = np.asarray(weights, dtype=float)
    second = (w @ np.asarray(columns, dtype=float) ** 2) / float(np.sum(w))
    scales = np.sqrt(second)
    return np.where(scales > 0.0, scales, 1.0)


def moments(
    observed: FloatArray, intervened: FloatArray, weights: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """``G`` and ``M`` of the scaled columns, weighted means over the moment rows.

    Parameters
    ----------
    observed : ndarray of shape (n, p)
        The scaled dictionary at the observed state.
    intervened : ndarray of shape (n, p)
        The scaled dictionary at the intervention state, ``m(W, bt)``.
    weights : ndarray of shape (n,)
        The mean-one weights.

    Returns
    -------
    tuple of ndarray
        ``G`` of shape ``(p, p)`` and ``M`` of shape ``(p,)``.
    """
    w = np.asarray(weights, dtype=float)
    total = float(np.sum(w))
    b = np.asarray(observed, dtype=float)
    gram = (b * w[:, None]).T @ b / total
    return gram, (w @ np.asarray(intervened, dtype=float)) / total


@dataclass(frozen=True)
class Solve:
    """One coordinate-descent solve.

    Parameters
    ----------
    rho : ndarray of float
        The coefficients of the scaled columns.
    sweeps : int
        The sweeps run.
    converged : bool
        Whether the stopping rule held before :data:`MAX_SWEEPS`.
    """

    rho: FloatArray
    sweeps: int
    converged: bool


class Boundedness:
    """Whether ``1/2 rho' G rho - M' rho + sum_k r_k |rho_k|`` is bounded below, at any ``r``.

    The problem is bounded exactly when no direction ``v`` with ``G v = 0`` has
    ``M' v > sum_k r_k |v_k|``; by duality, when ``t = min_u max_k |(M - G u)_k| / r_k <= 1``.
    ``M - G u`` runs over ``M_N + range(G)``, with ``M_N`` the part of ``M`` outside the range,
    so the program is solved over the ``rank(G)`` coordinates of an orthonormal basis of the
    range rather than over all ``p`` columns. One eigendecomposition of ``G`` serves every
    penalty of a path, and three exact checks come first:

    - ``M_N = 0``: bounded at any penalty (the ordinary case, with fewer columns than rows);
    - ``|M_N|_k <= r_k`` for every ``k``: bounded, with ``u`` the least-squares solution;
    - ``|M_N|^2 > sum_k r_k |M_N|_k``: unbounded along ``v = M_N``, which lies in the null space.

    Only a penalty between the two certificates reaches the linear program. A uniform
    penalty, the theorem tuning's, reads ``t = t_1 / r`` from one program at ``r = 1``.

    Parameters
    ----------
    gram : ndarray of shape (p, p)
        ``G``, positive semidefinite.
    moment : ndarray of shape (p,)
        ``M``.

    Notes
    -----
    The cost is one ``p x p`` eigendecomposition per training set, about a second at
    ``p = 2,048``, and a program of ``rank(G) + 1`` variables and ``2 p`` constraints only for
    a penalty no certificate decides: about 8 s at ``p = 2,048`` with a rank of 600, and at
    most one per training set under the theorem tuning.
    """

    def __init__(self, gram: FloatArray, moment: FloatArray) -> None:
        g = np.asarray(gram, dtype=float)
        m = np.asarray(moment, dtype=float)
        values, vectors = np.linalg.eigh(g)
        floor = float(np.max(np.abs(values), initial=0.0)) * g.shape[0] * np.finfo(float).eps
        self._basis = vectors[:, values > floor]
        self._outside = m - self._basis @ (self._basis.T @ m)
        scale = 1.0 + float(np.max(np.abs(m), initial=0.0))
        self._in_range = float(np.max(np.abs(self._outside), initial=0.0)) <= RANGE_TOL * scale
        self._uniform: float | None = None

    def __call__(self, penalties: FloatArray) -> bool:
        """Whether the problem at ``penalties`` has a minimizer.

        Parameters
        ----------
        penalties : ndarray of shape (p,)
            ``r_k``, nonnegative.

        Returns
        -------
        bool
            Whether a minimizer exists.

        Raises
        ------
        CleverlyError
            When the linear program fails, which decides nothing.
        """
        if self._in_range:
            return True
        r = np.asarray(penalties, dtype=float)
        outside = np.abs(self._outside)
        if np.all(outside <= r * (1.0 + BOUND_TOL)):
            return True
        if float(outside @ outside) > float(r @ outside) * (1.0 + BOUND_TOL):
            return False
        if np.all(r == r[0]) and r[0] > 0.0:
            if self._uniform is None:
                self._uniform = self._ratio(np.ones_like(r))
            return self._uniform <= r[0] * (1.0 + BOUND_TOL)
        return self._ratio(r) <= 1.0 + BOUND_TOL

    def _ratio(self, r: FloatArray) -> float:
        """``min_y max_k |(M_N + Q y)_k| / r_k``, with ``Q`` the range basis."""
        q = self._basis
        k = q.shape[1]
        # Variables (y, t): minimize t subject to -t r <= M_N + Q y <= t r.
        program = linprog(
            np.r_[np.zeros(k), 1.0],
            A_ub=np.block([[q, -r[:, None]], [-q, -r[:, None]]]),
            b_ub=np.r_[-self._outside, self._outside],
            bounds=[(None, None)] * k + [(0.0, None)],
            # The interior-point method with its crossover to a basic solution is several
            # times faster than simplex on these dense programs and as exact.
            method="highs-ipm",
        )
        if program.status != 0:
            raise CleverlyError(
                "the test of whether the direct representer's minimum-distance problem has a "
                f"minimizer did not finish (HiGHS status {program.status}: {program.message}), "
                "so the fit cannot tell whether the Riesz loss is bounded.",
                alternative=(
                    "Use a smaller dictionary or representer=AnalyticRepresenter(), or report "
                    "the data that produced this."
                ),
            )
        return float(program.x[-1])


def bounded(gram: FloatArray, moment: FloatArray, penalties: FloatArray) -> bool:
    """Whether ``1/2 rho' G rho - M' rho + sum_k r_k |rho_k|`` is bounded below.

    One-penalty form of :class:`Boundedness`.

    Parameters
    ----------
    gram : ndarray of shape (p, p)
        ``G``.
    moment : ndarray of shape (p,)
        ``M``.
    penalties : ndarray of shape (p,)
        ``r_k``, nonnegative.

    Returns
    -------
    bool
        Whether a minimizer exists.

    Raises
    ------
    CleverlyError
        When the linear program fails.
    """
    return Boundedness(gram, moment)(penalties)


def unbounded_error(where: str, scope: str) -> DataError:
    """The refusal of a minimum-distance problem with no minimizer.

    Parameters
    ----------
    where : str
        The member, stage and fold.
    scope : str
        Which penalties were unbounded, for the message.

    Returns
    -------
    DataError
        The error to raise: the cell's rows do not span the moment.
    """
    return DataError(
        f"the direct representer of {where} has no minimum-distance solution {scope}: a "
        "direction of the dictionary that the training rows of the member's cell do not span "
        "has a larger moment at the intervention state than its penalty, so the Riesz loss is "
        "unbounded below. A covariate level the intervention state reads and the cell never "
        "holds in these rows (a positivity violation) does this, and so does a dictionary with "
        "more columns than the cell has rows.",
        alternative=(
            "Check overlap of the treatment arms or policies across the covariates, merge rare "
            "levels, use fewer folds or a smaller dictionary, or use "
            "representer=AnalyticRepresenter()."
        ),
    )


def coordinate_descent(
    gram: FloatArray,
    moment: FloatArray,
    penalties: FloatArray,
    start: FloatArray | None = None,
    *,
    tol: float = SOLVER_TOL,
    max_sweeps: int = MAX_SWEEPS,
) -> Solve:
    """Minimize ``1/2 rho' G rho - M' rho + sum_k r_k |rho_k|`` by coordinate descent (A.2).

    Each update is ``rho_k = S(M_k - sum_{j != k} G_kj rho_j, r_k) / G_kk`` with ``S`` the soft
    threshold. A column with ``G_kk = 0`` is zero on every moment row and keeps ``rho_k = 0``.
    The problem is convex, so the limit does not depend on ``start``. When a sweep leaves the
    active set and its signs unchanged, ``G_AA rho_A = M_A - r_A sign(rho_A)`` is solved on the
    active set ``A``; the solve is the answer when its signs agree and every other column meets
    ``|(G rho - M)_k| <= r_k``, which is the first-order condition of the minimum.

    Parameters
    ----------
    gram : ndarray of shape (p, p)
        ``G``.
    moment : ndarray of shape (p,)
        ``M``.
    penalties : ndarray of shape (p,)
        ``r_k``, nonnegative.
    start : ndarray of shape (p,) or None
        The warm start; zeros when ``None``.
    tol : float
        The stopping rule: the largest change of a sweep below ``tol (1 + max |rho|)``.
    max_sweeps : int
        The most sweeps.

    Returns
    -------
    Solve
        The coefficients and the solver's record.
    """
    g = np.asarray(gram, dtype=float)
    m = np.asarray(moment, dtype=float)
    r = np.asarray(penalties, dtype=float)
    p = m.shape[0]
    rho = np.zeros(p) if start is None else np.array(start, dtype=float)
    diagonal = np.diag(g).copy()
    # The gradient G rho - M, updated column by column.
    gradient = g @ rho - m
    pattern = np.sign(rho)
    for sweep in range(1, max_sweeps + 1):
        largest = 0.0
        for k in range(p):
            if diagonal[k] <= 0.0:
                if rho[k] != 0.0:
                    gradient -= g[:, k] * rho[k]
                    rho[k] = 0.0
                continue
            z = diagonal[k] * rho[k] - gradient[k]
            new = math.copysign(max(abs(z) - r[k], 0.0), z) / diagonal[k]
            change = new - rho[k]
            if change != 0.0:
                gradient += g[:, k] * change
                rho[k] = new
                largest = max(largest, abs(change))
        if largest <= tol * (1.0 + float(np.max(np.abs(rho)))):
            return Solve(rho, sweep, True)
        signs = np.sign(rho)
        if np.array_equal(signs, pattern):
            finished = _finish(g, m, r, diagonal, signs)
            if finished is not None:
                return Solve(finished, sweep, True)
        pattern = signs
    return Solve(rho, max_sweeps, False)


def _finish(
    gram: FloatArray,
    moment: FloatArray,
    penalties: FloatArray,
    diagonal: FloatArray,
    signs: FloatArray,
) -> FloatArray | None:
    """The exact minimizer on the active set ``signs != 0``, or ``None`` when it is not one.

    The default dictionary repeats a column (the cell beside the tensor's constant times the
    cell), so ``G_AA`` can be singular: the least-squares solve then splits the coefficient
    between the copies, which leaves ``alpha`` unchanged, and the system must hold exactly.
    """
    active = signs != 0.0
    if not np.any(active):
        return None
    block = gram[np.ix_(active, active)]
    target = moment[active] - penalties[active] * signs[active]
    values = np.linalg.lstsq(block, target, rcond=None)[0]
    if (
        not np.all(np.isfinite(values))
        or not np.array_equal(np.sign(values), signs[active])
        or np.max(np.abs(block @ values - target)) > SOLVER_TOL * (1.0 + np.max(np.abs(target)))
    ):
        return None
    rho = np.zeros(moment.shape[0])
    rho[active] = values
    gradient = gram @ rho - moment
    # Columns that are zero on every moment row keep rho_k = 0 and are not tested.
    rest = ~active & (diagonal > 0.0)
    slack = SOLVER_TOL * (1.0 + penalties[rest] + np.abs(moment[rest]))
    if np.any(np.abs(gradient[rest]) > penalties[rest] + slack):
        return None
    return rho


def riesz_loss(
    observed: FloatArray, intervened: FloatArray, weights: FloatArray, rho: FloatArray
) -> float:
    """The Riesz loss ``sum w [(bt' rho)^2 - 2 bt*' rho]`` of the rows given (A.1.2).

    Parameters
    ----------
    observed : ndarray of shape (n, p)
        The scaled dictionary at the observed state.
    intervened : ndarray of shape (n, p)
        The scaled dictionary at the intervention state.
    weights : ndarray of shape (n,)
        The weights.
    rho : ndarray of shape (p,)
        The coefficients.

    Returns
    -------
    float
        The summed loss.
    """
    alpha = np.asarray(observed, dtype=float) @ rho
    star = np.asarray(intervened, dtype=float) @ rho
    return float(np.sum(np.asarray(weights, dtype=float) * (alpha**2 - 2.0 * star)))


def inner_assignment(units: IntArray, folds: int, rng: np.random.Generator) -> IntArray:
    """The inner fold of each training row: units shuffled and dealt in turn (D12).

    Parameters
    ----------
    units : ndarray of int
        The cluster unit of each training row, or the row itself without clusters.
    folds : int
        The inner folds.
    rng : numpy.random.Generator
        The draw's generator.

    Returns
    -------
    ndarray of int
        The inner fold of each row; every unit lies in one fold.

    Raises
    ------
    CleverlyError
        When the training fold holds fewer units than inner folds.
    """
    labels, inverse = np.unique(np.asarray(units), return_inverse=True)
    if labels.size < folds:
        raise CleverlyError(
            f"the direct representer's penalty is cross-validated over {folds} inner folds of "
            f"each outer training fold, and a training fold holds {labels.size} units.",
            alternative="Use fewer inner folds, DirectRiesz(inner_folds=...), or more data.",
        )
    order = rng.permutation(labels.size)
    fold_of_unit = np.empty(labels.size, dtype=int)
    fold_of_unit[order] = np.arange(labels.size) % folds
    return fold_of_unit[inverse]


@dataclass(frozen=True)
class DirectFit:
    """The minimum-distance fit of one stage on one outer training fold.

    Parameters
    ----------
    scales : ndarray of float
        ``s_k``, the column scales of the training rows.
    rho : ndarray of float
        The coefficients of the scaled columns: ``alpha(x) = (b(x) / s)' rho``.
    c1 : float
        The penalty scale chosen or fixed.
    level : float
        ``r``, the scalar penalty at ``c1`` (before the appendix loadings).
    inflation : float
        ``l(n)`` at the training size.
    n_train : int
        The training size ``n``.
    tuning : {"theorem", "appendix"}
        The tuning.
    sweeps : int
        The coordinate-descent sweeps of the final solve.
    converged : bool
        Whether the final solve, at the chosen penalty on the whole training fold, met the
        stopping rule before :data:`MAX_SWEEPS`. Only this solve gives ``rho``.
    selection_converged : bool
        Whether every inner-fold solve of the penalty search met it; ``True`` when the
        penalty is fixed. A solve that did not still ranks its grid value by a held-out loss,
        and the chosen value is refitted on the whole fold, so this does not move ``rho``.
    passes : int
        The appendix tuning's loading passes; 1 for the theorem tuning.
    grid : tuple of float
        The ``c1`` values searched, largest first; one value when the penalty is fixed.
    losses : tuple of float
        The summed held-out inner-fold loss of each grid value, infinite where an inner
        fold's problem is unbounded; empty when the penalty is fixed.
    inner_folds : ndarray of int or None
        The inner fold of each training row; ``None`` when the penalty is fixed.
    inner_sizes : tuple of int
        The training size of each inner fit, which its own ``r`` reads.
    """

    scales: FloatArray
    rho: FloatArray
    c1: float
    level: float
    inflation: float
    n_train: int
    tuning: Literal["theorem", "appendix"]
    sweeps: int
    converged: bool
    selection_converged: bool
    passes: int
    grid: tuple[float, ...]
    losses: tuple[float, ...]
    inner_folds: IntArray | None
    inner_sizes: tuple[int, ...]

    @property
    def active(self) -> int:
        """The number of nonzero coefficients.

        The default dictionary repeats the cell column (the tensor's constant times the
        cell), and the solve can split that coefficient between the copies, so the count can
        differ by one between equal representers.
        """
        return int(np.count_nonzero(self.rho))

    def predict(self, columns: FloatArray) -> FloatArray:
        """``alpha = (b / s)' rho`` at the rows of ``columns``.

        Parameters
        ----------
        columns : ndarray of shape (n, p)
            The dictionary, cell indicator included, at the state of interest.

        Returns
        -------
        ndarray of shape (n,)
            The representer there.
        """
        return (np.asarray(columns, dtype=float) / self.scales) @ self.rho


def _path(
    problem: TrainingMoments,
    grid: Sequence[float],
    *,
    c2: float,
) -> dict[float, tuple[Solve, int, float]]:
    """The theorem tuning's fits along ``grid`` on one training set, from the largest penalty.

    Returns, per ``c1`` at which the problem is bounded (:func:`bounded`), the solve, one pass
    and ``r``. At the first unbounded ``c1`` the path stops: every smaller one has a smaller
    penalty in every column.
    """
    p = problem.moment.shape[0]
    holds = Boundedness(problem.gram, problem.moment)
    start = np.zeros(p)
    fits: dict[float, tuple[Solve, int, float]] = {}
    for c1 in sorted(grid, reverse=True):
        level = penalty_level(problem.count, p, c1, c2)
        if not holds(np.full(p, level)):
            break
        solve = coordinate_descent(problem.gram, problem.moment, np.full(p, level), start)
        fits[c1] = (solve, 1, level)
        start = solve.rho
    return fits


@dataclass
class _Appendix:
    """One training set's state along the appendix tuning's grid."""

    problem: TrainingMoments
    member: int
    holds: Boundedness
    low: FloatArray
    start: FloatArray
    fits: dict[float, tuple[Solve, int, float]]
    rho: FloatArray | None = None
    current: FloatArray | None = None
    solve: Solve | None = None
    level: float = 0.0
    passes: int = 0
    converged: bool = True
    done: bool = False
    unbounded: bool = False


def _appendix_paths(
    blocks: Blocks,
    weights: FloatArray,
    problems: Sequence[tuple[int, TrainingMoments]],
    grid: Sequence[float],
    *,
    c2: float,
    c3: float,
    max_iter: int,
) -> list[dict[float, tuple[Solve, int, float]]]:
    """The appendix tuning's fits along ``grid`` on several training sets, in lockstep.

    Each set keeps its own warm start, ``Boundedness`` and passes, as one path would. A loading
    pass of every set still iterating reads each block once: a block of inner fold ``f``
    serves every set that holds fold ``f``.
    """
    p = blocks.p
    states = []
    for member, problem in problems:
        assert problem.low is not None
        states.append(
            _Appendix(
                problem=problem,
                member=member,
                holds=Boundedness(problem.gram, problem.moment),
                low=np.linalg.lstsq(problem.low[0], problem.low[1], rcond=None)[0],
                start=np.zeros(p),
                fits={},
            )
        )
    for c1 in sorted(grid, reverse=True):
        for state in states:
            state.level = penalty_level(state.problem.count, p, c1, c2)
            state.rho = state.start
            state.current = None
            state.solve = Solve(state.start, 0, True)
            state.passes = 0
            state.converged = True
            state.done = False
            state.unbounded = False
        for passes in range(1, max_iter + 1):
            active = [state for state in states if not state.done]
            if not active:
                break
            spread = _loadings(blocks, weights, active)
            for state, loading in zip(active, spread, strict=True):
                state.passes = passes
                penalties = state.level * (loading + APPENDIX_OFFSET)
                penalties[0] *= c3
                if not state.holds(penalties):
                    state.unbounded = True
                    state.done = True
                    continue
                assert state.rho is not None
                solve = coordinate_descent(
                    state.problem.gram, state.problem.moment, penalties, state.rho
                )
                state.solve = solve
                state.converged = state.converged and solve.converged
                moved = float(np.max(np.abs(solve.rho - state.rho))) if passes > 1 else math.inf
                state.rho = solve.rho
                state.current = solve.rho
                if moved <= PASS_TOL * (1.0 + float(np.max(np.abs(state.rho)))):
                    state.done = True
        for state in states:
            if state.unbounded:
                continue
            assert state.rho is not None and state.solve is not None
            state.fits[c1] = (
                Solve(state.rho, state.solve.sweeps, state.converged),
                state.passes,
                state.level,
            )
            state.start = state.rho
    return [state.fits for state in states]


def _loadings(blocks: Blocks, weights: FloatArray, states: Sequence[_Appendix]) -> list[FloatArray]:
    """Appendix A.1.1's ``D_k`` of each set: the weighted root mean square of ``bt_k alpha -
    bt*_k`` over its training rows, at its current fit or, on the first pass, at its start."""
    w = np.asarray(weights, dtype=float)
    p = blocks.p
    sums = [np.zeros(p) for _ in states]
    first = any(state.current is None for state in states)
    for index, (fold, rows) in enumerate(blocks.parts):
        readers = [k for k, state in enumerate(states) if state.problem.held != fold]
        if not readers:
            continue
        columns = blocks.columns(index)
        starts = blocks.low_columns(index) if first else None
        wb = w[rows]
        for k in readers:
            state = states[k]
            b, bs = columns[state.member]
            scales = state.problem.scales
            bt = b / scales
            if state.current is None:
                assert starts is not None
                alpha = starts[state.member][0] @ state.low
            else:
                alpha = bt @ state.current
            bt *= alpha[:, None]
            bt -= bs / scales
            bt **= 2
            sums[k] += wb @ bt
    return [np.sqrt(total / state.problem.total) for total, state in zip(sums, states, strict=True)]


def _held_out_losses(
    blocks: Blocks,
    weights: FloatArray,
    scales: Sequence[Sequence[FloatArray]],
    paths: Sequence[Sequence[dict[float, tuple[Solve, int, float]]]],
    grid: Sequence[float],
) -> list[list[dict[float, float]]]:
    """``sum w [(bt' rho)^2 - 2 bt*' rho]`` of each inner fold's held-out rows, per ``c1``.

    One pass over the blocks for every member: a block of fold ``f`` is scored against the
    coefficients that each member's set ``f`` fitted at every grid value at once.
    ``scales[k][f]`` and ``paths[k][f]`` are member ``k``'s set ``f``.
    """
    w = np.asarray(weights, dtype=float)
    losses: list[list[dict[float, float]]] = []
    values: list[list[tuple[list[float], FloatArray | None]]] = []
    for member_paths in paths:
        losses.append([])
        values.append([])
        for fits in member_paths:
            kept = [c1 for c1 in grid if c1 in fits]
            losses[-1].append(dict.fromkeys(kept, 0.0))
            values[-1].append(
                (kept, np.column_stack([fits[c1][0].rho for c1 in kept]) if kept else None)
            )
    for index, (fold, rows) in enumerate(blocks.parts):
        if all(member[fold][1] is None for member in values):
            continue
        wb = w[rows]
        for k, (b, bs) in enumerate(blocks.columns(index)):
            kept, rho = values[k][fold]
            if rho is None:
                continue
            alpha = (b / scales[k][fold]) @ rho
            star = (bs / scales[k][fold]) @ rho
            alpha **= 2
            alpha -= 2.0 * star
            parts = wb @ alpha
            for j, c1 in enumerate(kept):
                losses[k][fold][c1] += float(parts[j])
    return losses


def fit_direct(
    observed: FloatArray,
    intervened: FloatArray,
    weights: FloatArray,
    units: IntArray,
    *,
    penalty: Literal["cv"] | float,
    tuning: Literal["theorem", "appendix"],
    c2: float,
    c3: float,
    max_iter: int,
    inner_folds: int,
    rng: np.random.Generator,
    low: tuple[FloatArray, FloatArray] | None = None,
    where: str = "this stage",
) -> DirectFit:
    """The direct representer of one stage on one outer training fold, from its columns.

    :func:`fit_streamed` on the evaluated columns.

    Parameters
    ----------
    observed : ndarray of shape (n, p)
        The dictionary at the observed state on the training moment rows, cell included.
    intervened : ndarray of shape (n, p)
        The dictionary at the intervention state on those rows.
    weights : ndarray of shape (n,)
        The rows' mean-one weights.
    units : ndarray of int
        The cluster unit of each row, which the inner folds keep whole.
    penalty : "cv" or float
        ``"cv"`` chooses ``c1`` by the inner folds; a number fixes it.
    tuning : {"theorem", "appendix"}
        The tuning.
    c2 : float
        The level of the penalty's normal quantile.
    c3 : float
        The appendix tuning's multiplier on the cell column.
    max_iter : int
        The appendix tuning's most loading passes.
    inner_folds : int
        The inner folds of the penalty's cross-validation.
    rng : numpy.random.Generator
        The generator of the inner folds.
    low : tuple of ndarray or None
        The appendix tuning's start columns ``b^low`` at the observed and the intervention
        states; ``None`` under the theorem tuning.
    where : str
        The member, stage and fold, for the messages.

    Returns
    -------
    DirectFit
        The scales, the coefficients and the tuning record.
    """
    source = ArraySource(
        np.asarray(observed, dtype=float), np.asarray(intervened, dtype=float), low
    )
    return fit_streamed(
        source,
        weights,
        units,
        penalty=penalty,
        tuning=tuning,
        c2=c2,
        c3=c3,
        max_iter=max_iter,
        inner_folds=inner_folds,
        rng=rng,
        where=where,
    )


def fit_streamed(
    source: object,
    weights: FloatArray,
    units: IntArray,
    *,
    penalty: Literal["cv"] | float,
    tuning: Literal["theorem", "appendix"],
    c2: float,
    c3: float,
    max_iter: int,
    inner_folds: int,
    rng: np.random.Generator,
    where: str = "this stage",
) -> DirectFit:
    """The direct representer of a one-member source: :func:`fit_members` of one member.

    Parameters
    ----------
    source : object
        The training rows' dictionary, as :func:`fit_members` reads it, with one member.
    weights : ndarray of shape (n,)
        The rows' mean-one weights.
    units : ndarray of int
        The cluster unit of each row, which the inner folds keep whole.
    penalty : "cv" or float
        ``"cv"`` chooses ``c1`` by the inner folds; a number fixes it.
    tuning : {"theorem", "appendix"}
        The tuning.
    c2 : float
        The level of the penalty's normal quantile.
    c3 : float
        The appendix tuning's multiplier on the cell column.
    max_iter : int
        The appendix tuning's most loading passes.
    inner_folds : int
        The inner folds of the penalty's cross-validation.
    rng : numpy.random.Generator
        The generator of the inner folds.
    where : str
        The member, stage and fold, for the messages.

    Returns
    -------
    DirectFit
        The scales, the coefficients and the tuning record.
    """
    (fit,) = fit_members(
        source,
        weights,
        units,
        penalty=penalty,
        tuning=tuning,
        c2=c2,
        c3=c3,
        max_iter=max_iter,
        inner_folds=inner_folds,
        rng=rng,
        where=(where,),
    )
    return fit


def fit_members(
    source: object,
    weights: FloatArray,
    units: IntArray,
    *,
    penalty: Literal["cv"] | float,
    tuning: Literal["theorem", "appendix"],
    c2: float,
    c3: float,
    max_iter: int,
    inner_folds: int,
    rng: np.random.Generator,
    where: Sequence[str],
) -> list[DirectFit]:
    """The direct representer of every member of a stage on one outer training fold.

    The rows are read through ``source`` in blocks (:mod:`cleverly.riesz._moments`): one pass
    sums each member's inner-fold moments, from which every training set's ``G``, ``M``,
    scales and ``N`` follow; one pass scores the held-out losses; under the appendix tuning
    each loading pass reads the rows once for every training set still iterating. Each block
    is evaluated once for every member, and no ``n x p`` array is formed. The members share
    the rows, the weights and the inner folds, and each is fitted as it would be alone.

    Parameters
    ----------
    source : object
        The training rows' dictionary: ``n``, ``p``, ``members``, ``columns(rows)`` (each
        member's columns at the observed and the intervention state, cell included) and under
        the appendix tuning ``low_columns(rows)``, the start columns ``b^low`` at both states.
    weights : ndarray of shape (n,)
        The rows' mean-one weights.
    units : ndarray of int
        The cluster unit of each row, which the inner folds keep whole.
    penalty : "cv" or float
        ``"cv"`` chooses ``c1`` by the inner folds; a number fixes it.
    tuning : {"theorem", "appendix"}
        The tuning.
    c2 : float
        The level of the penalty's normal quantile.
    c3 : float
        The appendix tuning's multiplier on the cell column.
    max_iter : int
        The appendix tuning's most loading passes.
    inner_folds : int
        The inner folds of the penalty's cross-validation.
    rng : numpy.random.Generator
        The generator of the inner folds.
    where : sequence of str
        Each member's stage and fold, for the messages.

    Returns
    -------
    list of DirectFit
        Each member's scales, coefficients and tuning record, in the source's member order.

    Raises
    ------
    DataError
        When a member's problem on the training rows has no minimizer at the chosen or fixed
        penalty, or every grid value is unbounded on an inner fold (:func:`bounded`).
    """
    w = np.asarray(weights, dtype=float)
    n = int(source.n)  # type: ignore[attr-defined]
    members = int(getattr(source, "members", 1))
    grid = APPENDIX_GRID if tuning == "appendix" else GRID
    appendix = tuning == "appendix"
    cv = penalty == "cv"
    assignment: IntArray | None = None
    if cv:
        assignment = inner_assignment(units, inner_folds, rng)
        blocks = Blocks(source, assignment, inner_folds, cache=appendix)
        searched: tuple[float, ...] = grid
        sets: list[int | None] = [*range(inner_folds), None]
    else:
        blocks = Blocks(source, np.zeros(n, dtype=np.int64), 1, cache=appendix)
        searched = (float(penalty),)
        sets = [None]
    sums = FoldMoments.accumulate_members(blocks, w, low=appendix)
    # paths[k][j] is member k's path on set sets[j]; scales and sizes likewise.
    paths: list[list[dict[float, tuple[Solve, int, float]]]] = []
    scales: list[list[FloatArray]] = []
    sizes: list[list[int]] = []
    if appendix:
        # Every member's sets run in lockstep, so a loading pass reads each block once.
        problems = [(k, sums[k].training(held)) for k in range(members) for held in sets]
        fitted = _appendix_paths(blocks, w, problems, searched, c2=c2, c3=c3, max_iter=max_iter)
        for k in range(members):
            mine = range(k * len(sets), (k + 1) * len(sets))
            paths.append([fitted[j] for j in mine])
            scales.append([problems[j][1].scales for j in mine])
            sizes.append([problems[j][1].count for j in mine])
        del problems
    else:
        # One set's G at a time: a path reads only its own moments.
        for k in range(members):
            paths.append([])
            scales.append([])
            sizes.append([])
            for held in sets:
                problem = sums[k].training(held)
                paths[-1].append(_path(problem, searched, c2=c2))
                scales[-1].append(problem.scales)
                sizes[-1].append(problem.count)
                del problem
    del sums
    held_losses = (
        _held_out_losses(blocks, w, [s[:-1] for s in scales], [p[:-1] for p in paths], grid)
        if cv
        else None
    )
    fits = []
    for k in range(members):
        outer_fits = paths[k][-1]
        losses: tuple[float, ...] = ()
        inner_converged = True
        if held_losses is not None:
            totals = dict.fromkeys(grid, 0.0)
            for fold_fits, fold_losses in zip(paths[k][:-1], held_losses[k], strict=True):
                for c1 in grid:
                    if c1 not in fold_fits:
                        totals[c1] = math.inf
                        continue
                    inner_converged = inner_converged and fold_fits[c1][0].converged
                    totals[c1] += fold_losses[c1]
            losses = tuple(totals[c1] for c1 in grid)
            if all(math.isinf(loss) for loss in losses):
                raise unbounded_error(where[k], "at any penalty of the grid on some inner fold")
            # The first grid value of least loss, so a tie keeps the larger penalty.
            chosen = grid[int(np.argmin(losses))]
        else:
            chosen = searched[0]
        if chosen not in outer_fits:
            raise unbounded_error(where[k], f"at the chosen penalty c1={chosen:g}")
        solve, passes, level = outer_fits[chosen]
        fits.append(
            DirectFit(
                scales=scales[k][-1],
                rho=solve.rho,
                c1=float(chosen),
                level=level,
                inflation=inflation(n),
                n_train=n,
                tuning=tuning,
                sweeps=solve.sweeps,
                converged=solve.converged,
                selection_converged=inner_converged,
                passes=passes,
                grid=tuple(float(c) for c in searched),
                losses=losses,
                inner_folds=assignment,
                inner_sizes=tuple(sizes[k][:-1]),
            )
        )
    return fits

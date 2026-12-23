"""The dense direct-representer solver of cleverly-tmle main ``f1be1d38``, kept as a baseline.

X141 part 2 streams the minimum-distance Lasso's training rows a block at a time
(:func:`cleverly.riesz.min_distance.fit_streamed`). This module is the solver it replaced,
copied unchanged apart from the name of its entry point, so the unit tests and the
equivalence study (C1) compare the streamed fit with the dense one on live inputs.
``test_riesz_streamed.py`` compares the fit with main's ``_riesz_dense_golden.npz`` records
within rounding bounds. It checks the policy-theorem sweep count against the live first
eligible stop.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np

from cleverly._typing import FloatArray, IntArray
from cleverly.riesz.min_distance import (
    APPENDIX_GRID,
    APPENDIX_OFFSET,
    GRID,
    PASS_TOL,
    Boundedness,
    DirectFit,
    Solve,
    coordinate_descent,
    inflation,
    inner_assignment,
    penalty_level,
    unbounded_error,
)

__all__ = [
    "column_scales",
    "direct_diagnostics_dense",
    "fit_direct_dense",
    "moments",
    "riesz_loss",
]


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


def _loadings(
    observed: FloatArray, intervened: FloatArray, weights: FloatArray, alpha: FloatArray
) -> FloatArray:
    """Appendix A.1.1's ``D_k``: the weighted root mean square of ``bt_k alpha - bt*_k``."""
    w = np.asarray(weights, dtype=float)
    term = observed * alpha[:, None] - intervened
    return np.sqrt((w @ term**2) / float(np.sum(w)))


def _path(
    observed: FloatArray,
    intervened: FloatArray,
    weights: FloatArray,
    grid: Sequence[float],
    *,
    c2: float,
    tuning: Literal["theorem", "appendix"],
    c3: float,
    max_iter: int,
    low: tuple[FloatArray, FloatArray] | None,
) -> tuple[FloatArray, dict[float, tuple[Solve, int, float]]]:
    """The fits along ``grid`` on one training set, warm started from the largest penalty.

    Returns the scales and, per ``c1`` at which the problem is bounded (:func:`bounded`),
    the final solve, the loading passes and ``r``. A ``c1`` with no minimizer is left out, and
    under the theorem tuning so is every smaller one, whose penalty is smaller in every column.
    """
    n, p = observed.shape
    scales = column_scales(observed, weights)
    bt, bst = observed / scales, intervened / scales
    gram, moment = moments(bt, bst, weights)
    holds = Boundedness(gram, moment)
    start = np.zeros(p)
    fits: dict[float, tuple[Solve, int, float]] = {}
    for c1 in sorted(grid, reverse=True):
        level = penalty_level(n, p, c1, c2)
        if tuning == "theorem":
            if not holds(np.full(p, level)):
                break
            solve = coordinate_descent(gram, moment, np.full(p, level), start)
            fits[c1] = (solve, 1, level)
            start = solve.rho
            continue
        assert low is not None
        alpha = _low_start(low, weights)
        rho = start
        converged = True
        passes = 0
        unbounded = False
        solve = Solve(rho, 0, True)
        for passes in range(1, max_iter + 1):
            penalties = level * (_loadings(bt, bst, weights, alpha) + APPENDIX_OFFSET)
            penalties[0] *= c3
            if not holds(penalties):
                unbounded = True
                break
            solve = coordinate_descent(gram, moment, penalties, rho)
            converged = converged and solve.converged
            moved = float(np.max(np.abs(solve.rho - rho))) if passes > 1 else math.inf
            rho = solve.rho
            alpha = bt @ rho
            if moved <= PASS_TOL * (1.0 + float(np.max(np.abs(rho)))):
                break
        if unbounded:
            continue
        fits[c1] = (Solve(rho, solve.sweeps, converged), passes, level)
        start = rho
    return scales, fits


def _low_start(low: tuple[FloatArray, FloatArray], weights: FloatArray) -> FloatArray:
    """The unpenalized start ``alpha = b^low' rho^low`` of the appendix tuning (D13).

    The least-squares solve keeps a start whose Gram is singular (a start column that repeats
    another on the cell rows). It sets only the first loadings, and the penalized problem of
    each pass is tested for a minimizer (:func:`bounded`) before it is solved.
    """
    observed, intervened = low
    gram, moment = moments(observed, intervened, weights)
    rho = np.linalg.lstsq(gram, moment, rcond=None)[0]
    return observed @ rho


def fit_direct_dense(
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
    """The direct representer of one stage on one outer training fold.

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

    Raises
    ------
    DataError
        When the problem of the training rows has no minimizer at the chosen or fixed
        penalty, or every grid value is unbounded on an inner fold (:func:`bounded`).
    """
    b = np.asarray(observed, dtype=float)
    bs = np.asarray(intervened, dtype=float)
    w = np.asarray(weights, dtype=float)
    grid = APPENDIX_GRID if tuning == "appendix" else GRID
    options: Mapping[str, object] = {"c2": c2, "tuning": tuning, "c3": c3, "max_iter": max_iter}
    losses: tuple[float, ...] = ()
    assignment: IntArray | None = None
    sizes: tuple[int, ...] = ()
    inner_converged = True
    if penalty == "cv":
        assignment = inner_assignment(units, inner_folds, rng)
        totals = dict.fromkeys(grid, 0.0)
        sizes_list = []
        for fold in range(inner_folds):
            train, held = assignment != fold, assignment == fold
            sizes_list.append(int(np.count_nonzero(train)))
            scales, fits = _path(
                b[train],
                bs[train],
                w[train],
                grid,
                low=None if low is None else (low[0][train], low[1][train]),
                **options,  # type: ignore[arg-type]
            )
            for c1 in grid:
                if c1 not in fits:
                    totals[c1] = math.inf
                    continue
                solve = fits[c1][0]
                inner_converged = inner_converged and solve.converged
                totals[c1] += riesz_loss(b[held] / scales, bs[held] / scales, w[held], solve.rho)
        sizes = tuple(sizes_list)
        losses = tuple(totals[c1] for c1 in grid)
        if all(math.isinf(loss) for loss in losses):
            raise unbounded_error(where, "at any penalty of the grid on some inner fold")
        # The first grid value of least loss, so a tie keeps the larger penalty.
        chosen = grid[int(np.argmin(losses))]
        searched = grid
    else:
        chosen = float(penalty)
        searched = (chosen,)
    scales, fits = _path(b, bs, w, searched, low=low, **options)  # type: ignore[arg-type]
    if chosen not in fits:
        raise unbounded_error(where, f"at the chosen penalty c1={chosen:g}")
    solve, passes, level = fits[chosen]
    converged = solve.converged
    n = b.shape[0]
    return DirectFit(
        scales=scales,
        rho=solve.rho,
        c1=float(chosen),
        level=level,
        inflation=inflation(n),
        n_train=n,
        tuning=tuning,
        sweeps=solve.sweeps,
        converged=converged,
        selection_converged=inner_converged,
        passes=passes,
        grid=tuple(float(c) for c in searched),
        losses=losses,
        inner_folds=assignment,
        inner_sizes=sizes,
    )


def direct_diagnostics_dense(representer: Any, level: float, weights: FloatArray) -> tuple:
    """Main's held-out checks of one member: the cell baseline's fits and the largest balance.

    The loop of main's ``direct_diagnostics`` (``riesz/diagnostics.py``), on the whole rows.
    Returns the cell fit at the observed and the intervention state and the balance.
    """
    from cleverly.riesz.diagnostics import held_out_balance

    w = np.asarray(weights, dtype=float)
    member = representer.member(level)
    n = w.shape[0]
    every = np.arange(n)
    cell, cell_star = np.zeros(n), np.zeros(n)
    balance = 0.0
    for fold, fit in enumerate(member.fits):
        test = representer.folds == fold
        train = np.zeros(n, dtype=bool)
        train[representer.train_rows[fold]] = True
        observed = representer.columns(fold, level, None, every)
        star = representer.columns(fold, level, level, every)
        gram = float(np.sum(w[train] * observed[train, 0] ** 2))
        moment = float(np.sum(w[train] * star[train, 0]))
        coefficient = moment / gram if gram > 0.0 else 0.0
        cell[test] = coefficient * observed[test, 0]
        cell_star[test] = coefficient * star[test, 0]
        balance = max(
            balance,
            held_out_balance(
                observed[test] / fit.scales,
                star[test] / fit.scales,
                member.alpha[test],
                w[test],
            ),
        )
    return cell, cell_star, balance

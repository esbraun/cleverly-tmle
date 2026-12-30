r"""The cells of a score assessment that no outcome informs (X336).

A cell is one arm at one pattern of the scores' values.  It is empty when no row received the arm
there, and constant when its rows show one value of a binary outcome.  The arm's predictions on such
a cell come from the other rows, and no residual shows how far off they are.

A calibration coefficient of a score with two values reads each cell at a weight that does not
shrink with the cell, so any weight withholds it.  A risk row reads a cell at a weight that is the
cell's share of the rows.  :func:`risk_move` bounds how far the row moves when the outcome means of
the cells are wrong by as much as the outcome allows, and the row is withheld when that is more than
:data:`BIAS_SHARE` of its standard error.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import product
from typing import Final, NamedTuple

import numpy as np
from scipy.special import xlogy

from ._typing import BoolArray, FloatArray
from .inference._projection_leverage import distinct_rows

__all__ = [
    "BIAS_SHARE",
    "SCORE_CELL_LIMIT",
    "SilentCells",
    "constant_gap",
    "outcome_room",
    "risk_move",
    "silent_cells",
]

#: The most patterns of a score whose cells are read.  A continuous score has a pattern a row, and
#: a cell without a row of one arm says nothing there.
SCORE_CELL_LIMIT: Final = 10

#: The bias, in standard errors, above which a risk row is withheld.  At .25 a 95% interval
#: covers .943.
BIAS_SHARE: Final = 0.25


class SilentCells(NamedTuple):
    """The rows whose prediction under each arm rests on a cell without information.

    Parameters
    ----------
    empty : ndarray
        ``(n, 2)`` booleans, by arm: no row received the arm at the row's pattern.
    constant : ndarray
        ``(n, 2)`` booleans, by arm: the rows that did show one value of a binary outcome.
    """

    empty: BoolArray
    constant: BoolArray

    @property
    def silent(self) -> BoolArray:
        """``(n, 2)`` booleans, by arm: either of the two."""
        return np.asarray(self.empty | self.constant, dtype=bool)


def silent_cells(
    patterns: Sequence[FloatArray],
    arm: FloatArray,
    positive: BoolArray,
    outcome: FloatArray,
    *,
    binary: bool,
) -> SilentCells:
    """The silent cells of any of several sets of patterns.

    Parameters
    ----------
    patterns : sequence of ndarray
        The ``(n, k)`` values that define the patterns of each set.  A set with more than
        :data:`SCORE_CELL_LIMIT` patterns is not read.
    arm : ndarray
        ``(n,)``: 1 on an observed row of the first arm, 0 on one of the second, and ``nan`` on a
        row that informs neither.
    positive : ndarray
        ``(n,)`` booleans, the rows of positive weight, which define the patterns.
    outcome : ndarray
        The ``(n,)`` outcomes, read on the rows that inform an arm.
    binary : bool
        Whether the outcome has two values, so that a cell of one value is constant.
    """
    rows = np.flatnonzero(positive)
    empty = np.zeros((arm.size, 2), dtype=bool)
    constant = np.zeros((arm.size, 2), dtype=bool)
    for values in patterns:
        found = distinct_rows(values, None, rows, limit=SCORE_CELL_LIMIT)
        if found is None:
            continue
        label = found[1]
        for column, code in enumerate((1.0, 0.0)):
            for pattern in range(found[0].size):
                members = rows[label == pattern]
                seen = outcome[members[arm[members] == code]]
                if not seen.size:
                    empty[members, column] = True
                elif binary and np.all(seen == seen[0]):
                    constant[members, column] = True
    return SilentCells(empty, constant)


def outcome_room(
    predictions: FloatArray, reach: float, low: float, high: float
) -> tuple[FloatArray, FloatArray]:
    """How far each prediction can move down and up, by ``reach`` and inside the outcome's range.

    Parameters
    ----------
    predictions : ndarray
        The ``(n, 2)`` predictions, by arm.
    reach : float
        The outcome's range, or its standard deviation when it has none.
    low, high : float
        The ends of the range, or infinite ones.

    Returns
    -------
    tuple of ndarray
        The ``(n, 2)`` lowest and highest moves.
    """
    down = np.maximum(predictions - reach, low) - predictions
    up = np.minimum(predictions + reach, high) - predictions
    return np.minimum(down, 0.0), np.maximum(up, 0.0)


def _constant_risk(first: float, second: float, scale: str) -> float:
    """The risk of the best constant score at two arm means, less the terms it does not set."""
    if scale == "difference":
        return -((first - second) ** 2)
    total = first + second
    return float(xlogy(total, total) - xlogy(first, first) - xlogy(second, second))


def constant_gap(
    weights: FloatArray,
    silent: BoolArray,
    room: tuple[FloatArray, FloatArray],
    predictions: FloatArray,
    slopes: tuple[float, float],
    *,
    scale: str,
    low: float,
    high: float,
) -> float:
    r"""The part :math:`D` of the bound that is not linear in the outcome means.

    A risk difference subtracts the risk of the best constant score.  That risk is a concave
    function of the two arm means alone, so its tangent less its value is largest at a corner of
    the box in which the silent cells can move the means.

    Parameters
    ----------
    weights : ndarray
        ``(n,)`` weights of mean 1.
    silent : ndarray
        ``(n, 2)`` booleans, by arm.
    room : tuple of ndarray
        The moves of :func:`outcome_room`.
    predictions : ndarray
        The ``(n, 2)`` predictions, by arm.
    slopes : tuple of float
        The derivative of the constant's risk in each arm mean.
    scale : {"difference", "log_ratio"}
        The scale of the scores.
    low, high : float
        The ends of the outcome's range, which rounding must not cross.
    """
    means = np.mean(weights[:, None] * predictions, axis=0)
    ends = [np.mean(weights[:, None] * np.where(silent, move, 0.0), axis=0) for move in room]
    here = _constant_risk(float(means[0]), float(means[1]), scale)
    gaps = []
    for corner in product((0, 1), repeat=2):
        moved = [float(np.clip(means[a] + ends[corner[a]][a], low, high)) for a in (0, 1)]
        tangent = here + sum(slopes[a] * (moved[a] - float(means[a])) for a in (0, 1))
        gaps.append(tangent - _constant_risk(moved[0], moved[1], scale))
    return max(gaps) if all(map(math.isfinite, gaps)) else math.inf


def risk_move(
    weights: FloatArray,
    silent: BoolArray,
    loading: FloatArray,
    room: tuple[FloatArray, FloatArray],
    gap: Callable[[], float] | None = None,
) -> float:
    r"""The bound :math:`B` on how far a risk row moves when silent cells are wrong.

    .. math::

        B = \sum_a P_n[w\,1_{\text{silent}, a}\,|\omega_a|\,r_a] + D ,

    with :math:`\omega_a` the derivative of the row in the arm's outcome mean and :math:`r_a` the
    largest move of the row's own prediction.

    Parameters
    ----------
    weights : ndarray
        ``(n,)`` weights of mean 1.
    silent : ndarray
        ``(n, 2)`` booleans, by arm.
    loading : ndarray
        The ``(n, 2)`` derivatives :math:`\omega`, by arm.
    room : tuple of ndarray
        The moves of :func:`outcome_room`.
    gap : callable or None, default None
        Gives :math:`D` (:func:`constant_gap`).  ``None`` for a row that is linear in the means,
        as the difference of two scores' risks is.
    """
    if not silent.any():
        return 0.0
    reach = np.maximum(-room[0], room[1])
    moves = np.where(silent, np.abs(loading) * reach, 0.0).sum(axis=1)
    linear = float(np.mean(weights * moves))
    total = linear + (0.0 if gap is None else max(gap(), 0.0))
    return total if math.isfinite(total) else math.inf

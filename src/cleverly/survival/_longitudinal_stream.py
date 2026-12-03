"""Blocks of rows for the continuous-time longitudinal engine (X139 PR B).

The engine's node arrays have one cell per row and grid time, and the grid grows with the units,
so it builds and reads them a block of rows at a time.  A row's hazards on the grid depend only
on its own design row and its fold's fitted model, but a learner's prediction for a row can
depend in its last bits on the other rows of the call (a matrix-vector product), so a block's
hazards are not rebuilt by predicting the block alone.  :class:`GridHazards` keeps what the
shipped hazard learners need from one call over every row a caller would have predicted at
once: a :class:`~.cox.CoxHazard`'s scale per row and baseline per fold, a
:class:`~.cox.StratifiedNelsonAalen`'s cell per row and curve per cell.  Any block's cumulative
hazards are then those of the one call, bit for bit.  Any other learner predicts a block's rows
when the block is built.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

from .._typing import FloatArray, IntArray
from .cox import CoxHazard, StratifiedNelsonAalen

#: The (row, grid time) cells of one block of a row-wise reduction over the grid (a block of
#: ``(rows, M)`` floats is ``8 * REDUCE_CELLS`` bytes, 16 MiB).
REDUCE_CELLS: Final = 2**21


def reduce_rows(rows: int, times: int) -> int:
    """Rows per block of a reduction over ``times`` grid times: depends on the sizes only.

    Parameters
    ----------
    rows : int
        Rows in all.
    times : int
        Grid times.

    Returns
    -------
    int
        At least one, at most ``rows`` (or one when there are none).
    """
    return int(min(max(REDUCE_CELLS // max(int(times), 1), 1), max(int(rows), 1)))


class GridHazards:
    """The cumulative hazards of some rows on the grid, from each row's fold model.

    Parameters
    ----------
    models : sequence
        The fitted model of each fold group.
    index : ndarray
        ``(c,)`` each row's group.
    X : ndarray
        ``(c, d)`` the rows' design.
    grid : ndarray
        ``(M,)`` the grid.
    """

    def __init__(self, models: Any, index: IntArray, X: FloatArray, grid: FloatArray) -> None:
        self._models = models
        self._index = np.asarray(index)
        self._X = X
        self._grid = grid
        c = self._index.size
        self._scale = np.zeros(c)
        self._cell = np.zeros(c, dtype=np.intp)
        self._base: dict[int, FloatArray] = {}
        self._curves: dict[int, FloatArray] = {}
        for m in np.unique(self._index):
            rows = np.flatnonzero(self._index == m)
            model = models[m]
            if isinstance(model, CoxHazard):
                scale, base = model.hazard_factors(X[rows], grid)
                self._scale[rows] = scale
                self._base[int(m)] = base
            elif isinstance(model, StratifiedNelsonAalen):
                cell, curves = model.hazard_cells(X[rows], grid)
                self._cell[rows] = cell
                self._curves[int(m)] = curves

    def cumulative(self, lo: int, hi: int) -> FloatArray:
        """``(hi - lo, M)`` the cumulative hazards of rows ``lo`` to ``hi``.

        Parameters
        ----------
        lo : int
            First row.
        hi : int
            One past the last row.

        Returns
        -------
        ndarray
            Bit for bit the rows of today's one call per group.
        """
        index = self._index[lo:hi]
        out = np.zeros((hi - lo, self._grid.size))
        for m in np.unique(index):
            rows = np.flatnonzero(index == m)
            key = int(m)
            if key in self._base:
                out[rows] = self._scale[lo + rows, None] * self._base[key][None, :]
            elif key in self._curves:
                out[rows] = self._curves[key][self._cell[lo + rows]]
            else:
                out[rows] = self._models[m].cumulative_hazard(self._X[lo + rows], self._grid)
        return out


def jumps(cumulative: FloatArray, grid: FloatArray, entry: FloatArray, closed: bool) -> FloatArray:
    """Each row's hazard jumps on the grid, zero at or before its entry.

    Parameters
    ----------
    cumulative : ndarray
        ``(c, M)`` cumulative hazards.
    grid : ndarray
        ``(M,)`` the grid.
    entry : ndarray
        ``(c,)`` entry times.
    closed : bool
        ``True`` keeps the jump at the entry time itself (a jump strictly before it is zeroed).

    Returns
    -------
    ndarray
        ``(c, M)`` jumps.
    """
    out = np.diff(np.concatenate([np.zeros((cumulative.shape[0], 1)), cumulative], 1), axis=1)
    if closed:
        out[grid[None, :] < entry[:, None]] = 0.0
    else:
        out[grid[None, :] <= entry[:, None]] = 0.0
    return out


def retained(
    models: Any,
    index: IntArray,
    X: FloatArray,
    grid: FloatArray,
    entry: FloatArray,
    end: FloatArray,
) -> FloatArray:
    """``(c,)`` each row's censoring survival over the grid times before ``end``, by blocks.

    :math:`\\prod_{t_m < \\mathrm{end}_i} (1 - \\mathrm{clip}(dC_{im}, 0, 1))`, with the jumps
    from ``entry`` on (closed).  A row's product runs over its own grid row only, so the blocks
    do not change it.

    Parameters
    ----------
    models : sequence
        The censoring model of each fold group.
    index : ndarray
        ``(c,)`` each row's group.
    X : ndarray
        ``(c, d)`` the rows' design.
    grid : ndarray
        ``(M,)`` the grid.
    entry : ndarray
        ``(c,)`` entry times.
    end : ndarray
        ``(c,)`` the time before which the product runs (``inf`` for the whole grid).

    Returns
    -------
    ndarray
        ``(c,)`` products.
    """
    c = np.asarray(index).size
    hazards = GridHazards(models, index, X, grid)
    out = np.empty(c)
    step = reduce_rows(c, grid.size)
    for lo in range(0, c, step):
        hi = min(c, lo + step)
        dC = jumps(hazards.cumulative(lo, hi), grid, entry[lo:hi], closed=True)
        inside = grid[None, :] < end[lo:hi, None]
        out[lo:hi] = np.prod(np.where(inside, 1.0 - np.clip(dC, 0.0, 1.0), 1.0), axis=1)
    return out

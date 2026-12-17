"""The priced cost of a continuous-time longitudinal fit's targeting walk (X171-F5).

The walk visits every node row at every grid time, once per pass: its work is the walked
cells, ``sum over nodes of rows x M`` per regime.  A cell costs :data:`KEPT_SECONDS` of one
core over the whole fit (the initial pass, the targeted steps and the node bases, calibrated
together per walked cell, since the targeted steps the walk takes vary little), plus
:data:`STREAMED_SECONDS` when its block is rebuilt between passes rather than kept (the share
the memory budget leaves streamed).  The walk runs on ``n_jobs`` threads at the measured
speedup :data:`SPEEDUP`.  The range is the calibration's spread around the point,
:data:`SPREAD`, and the price is marked extrapolated past :data:`CALIBRATED_CELLS`.

Calibration: plans commit 6be4b1c ``rows/X171/fixes/F5/calibration`` (probe
``p09_scale_cell.py`` on law CT, one BLAS thread, median of three warm runs per cell):
:data:`KEPT_SECONDS` is the mean per-cell cost of the whole walks at n = 500, 1,000 and 2,000,
:data:`STREAMED_SECONDS` the mean extra of the zero-kept walks at n = 1,000 and 2,000.  The
held-out cells ran 1.15 times the point at n = 4,000 (a quarter streamed) and 1.8 times at
n = 3,000 zero-kept: a streamed cell costs more as the grid grows, so a price past the calibrated
cells is a low estimate.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable
from dataclasses import dataclass

#: Single-core seconds per walked cell of a kept block, over the whole fit.
KEPT_SECONDS = 9.1e-6
#: Extra single-core seconds per walked cell of a block rebuilt between passes.
STREAMED_SECONDS = 6.4e-6
#: ``(low, high)`` factors on the point price: the calibration cells' spread.
SPREAD = (0.7, 1.5)
#: The walked cells per regime of the largest calibration cell (n = 2,000), past which a price is
#: extrapolated.
CALIBRATED_CELLS = 17_700_000
#: The measured walk speedup by ``n_jobs``; between the points it is interpolated, past the
#: last it stays at the last one's.
SPEEDUP: tuple[tuple[int, float], ...] = ((1, 1.0), (2, 1.3), (4, 1.5))
#: The resolutions a warning offers, finest first.
RESOLUTIONS = (0.25, 0.5, 1.0)
#: The tolerance of the grid map ``ceil(t / h - TOLERANCE) * h``.
TOLERANCE = 1e-9


def speedup(jobs: int) -> float:
    """The measured walk speedup on ``jobs`` threads.

    Parameters
    ----------
    jobs : int
        The fit's ``n_jobs``.

    Returns
    -------
    float
        Wall time on one thread over wall time on ``jobs``.
    """
    k = max(1, int(jobs))
    points = SPEEDUP
    if k >= points[-1][0]:
        return points[-1][1]
    for (lo, s_lo), (hi, s_hi) in itertools.pairwise(points):
        if lo <= k <= hi:
            return s_lo + (s_hi - s_lo) * (k - lo) / (hi - lo)
    return 1.0


def walk_core_seconds(cells: int, kept_share: float) -> tuple[float, float, float]:
    """``(point, low, high)`` single-core seconds of a walk over ``cells`` walked cells.

    Parameters
    ----------
    cells : int
        Walked cells, ``rows x M`` summed over the nodes.
    kept_share : float
        The share of each node's blocks kept between passes, ``1`` for a whole walk.

    Returns
    -------
    tuple of float
        Seconds.
    """
    share = min(max(float(kept_share), 0.0), 1.0)
    point = float(cells) * (KEPT_SECONDS + STREAMED_SECONDS * (1.0 - share))
    return point, SPREAD[0] * point, SPREAD[1] * point


def grid_on(times: Iterable[float], resolution: float) -> int:
    """The grid size of ``times`` mapped to the grid of width ``resolution``.

    Parameters
    ----------
    times : iterable of float
        The fit's grid times.
    resolution : float
        The width ``h``.

    Returns
    -------
    int
        The unique ``ceil(t / h - TOLERANCE)`` count.
    """
    h = float(resolution)
    return len({math.ceil(float(t) / h - TOLERANCE) for t in times})


def on_grid(horizons: Iterable[float], resolution: float) -> bool:
    """Whether every target time lies on the grid of width ``resolution``.

    Parameters
    ----------
    horizons : iterable of float
        The target times.
    resolution : float
        The grid width ``h``.

    Returns
    -------
    bool
        ``True`` when each ``t / h`` is a whole number to the tolerance, so a fit on the
        coarsened data accepts the target times.
    """
    h = float(resolution)
    return all(
        abs(t / h - round(t / h)) <= TOLERANCE * max(1.0, t / h) for t in map(float, horizons)
    )


@dataclass(frozen=True)
class WalkRow:
    """The priced walk of one regime's node, a row of :attr:`PlannedFits.walk`.

    Parameters
    ----------
    regime : str
        The regime's label.
    node : int
        The visit count ``k`` of the node.
    rows : int
        The node's rows: the units with a ``k``-th visit.
    times : int
        The grid size ``M`` the node is walked on.
    cells : int
        ``rows x times``.
    kept_share : float
        The share of the node's blocks kept between passes, ``1`` for a whole walk.
    core_seconds : tuple of float
        ``(point, low, high)`` single-core seconds over the whole fit.
    """

    regime: str
    node: int
    rows: int
    times: int
    cells: int
    kept_share: float
    core_seconds: tuple[float, float, float]


# ----------------------------------------------------------- the point engine's walk (X170-F3)

#: Single-core seconds of a :class:`~cleverly.survival.ContinuousSurvivalTMLE` walk per unit,
#: walk-grid time and cause, over the whole fit: the initial pass, the trials, the off-grid
#: diagnostic and the switched variance's final pass.  Calibrated on the default library, one
#: BLAS thread, two causes at n = 2,000 to 12,000 and one cause at 4,000 (plans commit 6be4b1c
#: ``rows/X170/scale/calibration-c1/``): the cells read 0.98e-6 to 1.78e-6, mean 1.3e-6, as
#: the steps and halvings a fit takes vary.
POINT_SECONDS = 1.3e-6
#: ``(low, high)`` factors on the point price: the calibration cells' spread, widened.
POINT_SPREAD = (0.7, 1.5)
#: The largest calibration cell's units times walk-grid times times causes, past which a
#: price is extrapolated.
POINT_CALIBRATED_CELLS = 107_500_000


def point_walk_seconds(cells: int) -> tuple[float, float, float]:
    """``(point, low, high)`` single-core seconds of a point walk over ``cells`` cells.

    Parameters
    ----------
    cells : int
        Units times walk-grid times times causes.

    Returns
    -------
    tuple of float
        Seconds.

    Notes
    -----
    The walk gains little on ``n_jobs`` threads (at n = 8,000 with two causes, 70.0 s on two
    threads and 69.5 s on four against 73.0 s on one), so the price is one core's.
    """
    point = float(cells) * POINT_SECONDS
    return point, POINT_SPREAD[0] * point, POINT_SPREAD[1] * point

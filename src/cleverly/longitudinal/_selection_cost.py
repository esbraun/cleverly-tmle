"""The priced cost of ``SurvivalCTMLE``'s collaborative selection (X169-F1).

The selection fits no learner.  Its work is three kinds of call, each priced on one core by a
power law in the sizes it reads:

- a targeting solve and its score, :data:`SOLVE`: ``c (n T)^a`` seconds, with ``n`` the units
  and ``T`` the time nodes.  It works on whole ``(n, T)`` arrays, whatever the horizon, the
  branch or the candidate's terms;
- a candidate build from the cached mechanism fits, :data:`BUILD`:
  ``c (n T L)^a (1 + beta k2)`` seconds, with ``L`` the treatment levels and ``k2`` the
  censoring terms of the candidate.  One build precedes each solve;
- a Newton fit of a treatment or censoring model, :data:`NEWTON`: ``c rows^a k^b`` seconds,
  with ``rows`` the rows it fits (the stacked node rows for censoring) and ``k`` its columns.

The point price takes the exact pair count for the solves and builds, and the geometric middle
of the fewest Newton fits (the paths of a branch share every model they can) and the most (they
share only the single terms).  The range runs from the fewest solves and Newton fits at each
term's low :data:`SPREAD` to the most of both at its high one.  A price past the calibrated
cells (:func:`extrapolates`) is marked extrapolated.

Calibration: plans commit 472e6b0 ``rows/X169/fixes/F1/probes/p05_calibrate.py`` and
``p05_fit.py``, timings in ``rows/X169/fixes/F1/calibration``, on the
audit harness's discrete-survival law, one BLAS thread, n in {2,000, 8,000, 32,000} by w in
{7, 20, 50} at T = 20, w = 100 at n = 2,000, and T in {10, 40} at n = 8,000, w = 20.  Each
term is a least-squares fit of log seconds; the held-out cell (n = 8,000, w = 50) ran 1.31,
0.87 and 0.86 times the solve, build and Newton prices.  :data:`SPREAD` is each term's 5th to
95th percentile of measured over priced seconds.  A check at n = 100,000, w = 100 ran 0.79, 0.83
and 1.17 times.

Two caveats.  The terms were timed on one BLAS thread, so a fit whose Newton fits use more
threads runs that part faster than priced.  The build's cost per cell rose sharply between
n = 8,000 and 32,000 (a cache effect), and its fitted exponent carries that rise on, so a price
far past n = 100,000 is likely high.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

#: ``(c, a)``: a solve and its score take ``c (n T)^a`` single-core seconds.
SOLVE = (5.356e-7, 1.0304)
#: ``(c, a, beta)``: a candidate build takes ``c (n T L)^a (1 + beta k2)`` single-core seconds.
BUILD = (5.713e-10, 1.4367, 0.06954)
#: ``(c, a, b)``: a Newton fit takes ``c rows^a k^b`` single-core seconds.
NEWTON = (8.567e-9, 1.2031, 1.1641)
#: ``(low, high)`` factors on each term's price: the calibration's 5th and 95th percentiles of
#: measured over priced seconds.
SPREAD = {"solve": (0.77, 1.44), "build": (0.67, 1.54), "newton": (0.64, 1.57)}
#: The largest ``n T`` of the calibration cells, past which a price is extrapolated.
CALIBRATED_CELLS = 640_000
#: The most baseline covariates calibrated, past which a price is extrapolated.
CALIBRATED_WIDTH = 100
#: ``(n T, w)``: past ``w`` = 50 the calibration reaches only ``n T`` = 40,000.
CALIBRATED_JOINT = (40_000, 50)


@dataclass(frozen=True)
class SplitShape:
    """The rows one split of a branch fits each mechanism on.

    Parameters
    ----------
    treatment_rows : int
        The rows of the treatment model's Newton fit, ``0`` when the split fits none.
    censoring_rows : int
        The stacked node rows of the censoring model's Newton fit, ``0`` when it fits none.
    nodes : int
        The fitted censoring nodes: the model has one indicator per node after the first.
    """

    treatment_rows: int
    censoring_rows: int
    nodes: int


def solve_seconds(n: int, n_times: int) -> float:
    """Single-core seconds of one targeting solve and its score."""
    c, a = SOLVE
    return float(c * (n * n_times) ** a)


def build_seconds(cells: int, censoring_terms: float) -> float:
    """Single-core seconds of one candidate build over ``cells = n T L``."""
    c, a, beta = BUILD
    return float(c * cells**a * (1.0 + beta * censoring_terms))


def newton_seconds(rows: int, columns: int) -> float:
    """Single-core seconds of one Newton fit on ``rows`` rows and ``columns`` columns."""
    if rows <= 0:
        return 0.0
    c, a, b = NEWTON
    return float(c * rows**a * max(1, columns) ** b)


def censoring_terms(w: int) -> tuple[int, int]:
    """``(fewest, most)`` censoring terms summed over one path's candidate pairs.

    A path over ``M = 2w + 1`` moves scores the start (no terms), then at each step every
    remaining move added to the accepted ones.  The censoring pool has ``w + 1`` moves.  Its
    accepted count after ``s`` steps is at least ``max(0, s - w)`` (treatment moves first)
    and at most ``min(s, w + 1)`` (censoring moves first); the sum is linear in it.
    """
    v = w + 1
    m = w + v

    def total(accepted: int, s: int) -> int:
        # (M - s) candidates each keep the accepted terms; v - accepted of them add one.
        return (m - s) * accepted + (v - accepted)

    low = sum(total(max(0, s - w), s) for s in range(m))
    high = sum(total(min(s, v), s) for s in range(m))
    return low, high


def _sets(pool: int, size: int, paths: int, *, most: bool) -> int:
    """Distinct sets of ``size`` terms from a pool of ``pool`` one branch fits.

    One path reaches ``pool - size + 1`` sets of each size from 1 to ``pool``.  Every path of
    a branch reaches the same single terms (and the same empty set), so those are shared; a
    larger set is shared at best (the fewest) and at worst reached by each of the branch's
    ``paths`` paths on its own, capped at every subset of that size (the most).
    """
    if size == 0:
        return 1
    one = pool - size + 1
    if not most or size == 1:
        return one
    return min(math.comb(pool, size), paths * one)


def newton_core_seconds(
    w: int, splits: Sequence[SplitShape], paths: int, *, most: bool
) -> tuple[float, float]:
    """``(treatment, censoring)`` single-core seconds of the distinct Newton fits.

    Each split of a branch fits each distinct set once.  The treatment model fits sets of
    ``j`` terms from 1 to ``w`` (the empty set is a share, no fit) on ``j + 1`` columns with
    the intercept; the censoring model fits sets of ``j`` terms from 0 to ``w + 1`` on
    ``nodes + j`` columns: the intercept, one indicator per fitted node after the first and
    the terms.  ``paths`` is the paths of one branch, which share their cached fits.

    Parameters
    ----------
    w : int
        The baseline covariates.
    splits : sequence of SplitShape
        Every split of every branch.
    paths : int
        The paths of one branch: the distinct arm levels times the horizons.
    most : bool
        Price the most distinct sets the paths can reach, rather than the fewest.

    Returns
    -------
    tuple of float
        The treatment and the censoring seconds.
    """
    v = w + 1
    treatment = censoring = 0.0
    for split in splits:
        treatment += sum(
            _sets(w, j, paths, most=most) * newton_seconds(split.treatment_rows, j + 1)
            for j in range(1, w + 1)
        )
        if split.censoring_rows:
            censoring += sum(
                _sets(v, j, paths, most=most)
                * newton_seconds(split.censoring_rows, j + split.nodes)
                for j in range(0, v + 1)
            )
    return treatment, censoring


def selection_core_seconds(
    *,
    n: int,
    n_times: int,
    levels: int,
    w: int,
    pairs: int,
    solves: tuple[int, int],
    paths: int,
    branch_paths: int,
    splits: Sequence[SplitShape],
) -> tuple[tuple[float, float, float], bool]:
    """``((point, low, high), extrapolated)``: the selection's single-core seconds.

    Parameters
    ----------
    n : int
        The units.
    n_times : int
        The time nodes.
    levels : int
        The treatment levels.
    w : int
        The baseline covariates.
    pairs : int
        The exact candidate pairs, summed over the paths.
    solves : tuple of int
        ``(fewest, most)`` targeting solves.
    paths : int
        The paths of the whole selection.
    branch_paths : int
        The paths of one branch, which share their cached Newton fits.
    splits : sequence of SplitShape
        Every split of every branch, the full branch's outer folds and each selection fold's
        training rows.

    Returns
    -------
    tuple
        The ``(point, low, high)`` seconds, and whether the price is extrapolated.
    """
    one_solve = solve_seconds(n, n_times)
    per_pair = pairs / max(1, paths)
    low_terms, high_terms = censoring_terms(w)
    # The mean censoring terms of a pair on the cheapest and the dearest order.
    terms = (low_terms / per_pair, high_terms / per_pair)
    cells = n * n_times * levels
    build = (build_seconds(cells, terms[0]), build_seconds(cells, terms[1]))
    newton_low = sum(newton_core_seconds(w, splits, branch_paths, most=False))
    newton_high = sum(newton_core_seconds(w, splits, branch_paths, most=True))
    # How far the paths share their models is known only as they run: the point takes the
    # geometric middle of full and least sharing.
    newton_point = math.sqrt(newton_low * newton_high)
    point = pairs * (one_solve + 0.5 * (build[0] + build[1])) + newton_point
    low = (
        solves[0] * (one_solve * SPREAD["solve"][0] + build[0] * SPREAD["build"][0])
        + newton_low * SPREAD["newton"][0]
    )
    high = (
        solves[1] * (one_solve * SPREAD["solve"][1] + build[1] * SPREAD["build"][1])
        + newton_high * SPREAD["newton"][1]
    )
    extrapolated = extrapolates(n * n_times, w)
    return (point, low, high), extrapolated


def extrapolates(cells: int, w: int) -> bool:
    """Whether ``n T = cells`` and ``w`` covariates lie past the calibrated cells.

    The calibration reaches ``n T`` = 640,000 at ``w`` up to 50, and ``w`` = 100 only at
    ``n T`` = 40,000.
    """
    if w > CALIBRATED_WIDTH or cells > CALIBRATED_CELLS:
        return True
    return w > CALIBRATED_JOINT[1] and cells > CALIBRATED_JOINT[0]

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

The point price takes the exact pair count for the solves and builds and the fewest Newton
fits.  The range runs from the fewest solves and Newton fits at each term's low
:data:`SPREAD` to the most of both at its high one.  A price whose ``n T`` passes
:data:`CALIBRATED_CELLS`, or whose covariate count passes :data:`CALIBRATED_WIDTH`, is marked
extrapolated.

Calibration: plans ``rows/X169/fixes/F1/probes/p05_calibrate.py`` and ``p05_fit.py`` on the
audit harness's discrete-survival law, one BLAS thread, n in {2,000, 8,000, 32,000} by w in
{7, 20, 50} at T = 20, w = 100 at n = 2,000, and T in {10, 40} at n = 8,000, w = 20.  Each
term is a least-squares fit of log seconds; the held-out cell (n = 8,000, w = 50) ran 1.31,
0.87 and 0.86 times the solve, build and Newton prices.  :data:`SPREAD` is each term's 5th to
95th percentile of measured over priced seconds.
"""

from __future__ import annotations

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


def path_newton_seconds(w: int, split: SplitShape) -> tuple[float, float]:
    """``(treatment, censoring)`` single-core seconds of one path's distinct Newton fits.

    Along a path the treatment model fits ``w - j + 1`` distinct sets of ``j`` terms, ``j``
    from 1 to ``w`` (the empty set is a share, no fit), and the censoring model ``w + 2 - j``
    sets of ``j`` terms, ``j`` from 1 to ``w + 1``, plus the empty set.
    """
    treatment = sum(
        (w - j + 1) * newton_seconds(split.treatment_rows, j + 1) for j in range(1, w + 1)
    )
    censoring = 0.0
    if split.censoring_rows:
        censoring = sum(
            (w + 2 - j) * newton_seconds(split.censoring_rows, j + split.nodes)
            for j in range(1, w + 2)
        ) + newton_seconds(split.censoring_rows, split.nodes)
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
    splits: Sequence[SplitShape],
    fits_per_set: tuple[tuple[float, float], tuple[float, float]],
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
    splits : sequence of SplitShape
        Every split of every branch, the full branch's outer folds and each selection fold's
        training rows.
    fits_per_set : tuple
        ``((fewest, most) treatment, (fewest, most) censoring)``: how many times one path's
        distinct sets are fitted on each split of a branch, from the fewest (paths of a branch
        share every set) to the most (they share only those every path reaches).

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
    newton_low = newton_high = 0.0
    for split in splits:
        treatment, censoring = path_newton_seconds(w, split)
        newton_low += treatment * fits_per_set[0][0] + censoring * fits_per_set[1][0]
        newton_high += treatment * fits_per_set[0][1] + censoring * fits_per_set[1][1]
    middle = 0.5 * (build[0] + build[1])
    point = pairs * (one_solve + middle) + newton_low
    low = (
        solves[0] * (one_solve * SPREAD["solve"][0] + build[0] * SPREAD["build"][0])
        + newton_low * SPREAD["newton"][0]
    )
    high = (
        solves[1] * (one_solve * SPREAD["solve"][1] + build[1] * SPREAD["build"][1])
        + newton_high * SPREAD["newton"][1]
    )
    extrapolated = n * n_times > CALIBRATED_CELLS or w > CALIBRATED_WIDTH
    return (point, low, high), extrapolated

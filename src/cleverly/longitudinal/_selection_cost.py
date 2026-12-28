"""The priced cost of ``SurvivalCTMLE``'s collaborative selection (X169-F1).

The selection fits no learner.  Its work is six kinds of call, each priced on one core by a
power law in the sizes it reads.  A pass of the search scores every remaining move as a trial,
then builds and solves its best move's position:

- a trial, :data:`TRIAL`: ``c n^a h^b`` seconds, with ``n`` the units and ``h`` the horizon.  It
  works on one arm and the nodes up to the horizon;
- the censoring predictions of a trial that adds a censoring term, :data:`RETENTION`:
  ``c n^a h^b (1 + beta k)`` seconds, with ``k`` the columns of the censoring fit.  The other
  trials of a pass share theirs;
- a position's targeting solve and its score, with the start of a pass, :data:`SOLVE`:
  ``c (n T)^a`` seconds, with ``T`` the time nodes.  It works on whole ``(n, T)`` arrays,
  whatever the horizon, the branch or the candidate's terms;
- a position's candidate build from the cached mechanism fits, :data:`BUILD`:
  ``c (n T L)^a (1 + beta k2)`` seconds, with ``L`` the treatment levels and ``k2`` the
  censoring terms of the candidate;
- a Newton fit of a treatment model, :data:`TREATMENT_NEWTON`, or of a stacked censoring
  model, :data:`CENSORING_NEWTON`: ``c rows^a k^b`` seconds, with ``rows`` the rows it fits
  (the stacked node rows for censoring) and ``k`` its columns.

The point price takes the exact count of trials with no pass repeated, the middle of the orders
of moves, and the geometric middle of the fewest Newton fits (the paths of a branch share every
model they can) and the most (they share only the single terms).  The range runs from the
fewest calls at each term's low :data:`SPREAD` to every pass run twice, with the most Newton
fits, at its high one.  A price past the calibrated cells (:func:`extrapolates`) is marked
extrapolated.

The price leaves out three kinds of work.  A trial that needs the maximum-likelihood
fluctuation is scored by a whole build and solve; the calibration met none, and the range has
no term for them.  The shared censoring predictions of a pass are formed again after a censoring
term is accepted (up to ``w + 1`` more calls a path), and cross-validation scores each accepted
position once more.  The last two are small beside the trials.

Calibration (X140, by the method of X169-F1): plans ``rows/X140/price/calibrate.py`` and
``fit.py``, timings in ``rows/X140/price/calibration``, on the audit harness's
discrete-survival law, one BLAS thread, n in {2,000, 8,000, 32,000} by w in {7, 20, 50} at T =
20, w = 100 at n = 2,000, and T in {10, 40} at n = 8,000, w = 20.  Trials and positions were
timed at horizons T/4 and T.  Each term is a least-squares fit of log seconds; the held-out
cell (n = 8,000, w = 50) ran 1.07, 1.01, 1.16, 0.80, 0.85 and 0.88 times the prices of the
terms above at the median, in their order.  :data:`SPREAD` is each term's 5th to 95th
percentile of measured over priced seconds.  A check at n = 100,000, w = 100 ran 1.31, 0.89,
0.98, 0.86, 1.29 and 1.14 times. The law of the treatment fits is fitted to both kinds of
Newton fit together, because one fitted to them alone ran 2.76 times its price at the check.

Two caveats.  The terms were timed on one BLAS thread, so a fit whose Newton fits use more
threads runs that part faster than priced.  The cost per cell of a build and of the censoring
predictions rose sharply between n = 8,000 and 32,000 (a cache effect), and their fitted
exponents carry that rise on, so those parts are likely priced high far past n = 100,000.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

#: ``(c, a, b)``: a trial takes ``c n^a h^b`` single-core seconds, without its censoring
#: predictions.
TRIAL = (2.440e-6, 0.9199, 0.6174)
#: ``(c, a, b, beta)``: a trial's censoring predictions take ``c n^a h^b (1 + beta k)``
#: single-core seconds.
RETENTION = (5.132e-10, 1.206, 0.5201, 1.848)
#: ``(c, a)``: a position's solve and score take ``c (n T)^a`` single-core seconds.
SOLVE = (9.539e-7, 0.9897)
#: ``(c, a, beta)``: a candidate build takes ``c (n T L)^a (1 + beta k2)`` single-core seconds.
BUILD = (1.603e-9, 1.358, 0.08216)
#: ``(c, a, b)``: a treatment model's Newton fit takes ``c rows^a k^b`` single-core seconds.
TREATMENT_NEWTON = (9.237e-8, 1.025, 0.9592)
#: The same for a censoring model's Newton fit on its stacked node rows.
CENSORING_NEWTON = (1.287e-8, 1.082, 1.363)
#: ``(low, high)`` factors on each term's price: the calibration's 5th and 95th percentiles of
#: measured over priced seconds.
SPREAD = {
    "trial": (0.74, 1.48),
    "retention": (0.72, 1.38),
    "solve": (0.78, 1.43),
    "build": (0.61, 1.40),
    "treatment_newton": (0.58, 2.36),
    "censoring_newton": (0.75, 1.37),
}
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
    """Single-core seconds of one position's targeting solve and its score."""
    c, a = SOLVE
    return float(c * (n * n_times) ** a)


def build_seconds(cells: int, censoring_terms: float) -> float:
    """Single-core seconds of one candidate build over ``cells = n T L``."""
    c, a, beta = BUILD
    return float(c * cells**a * (1.0 + beta * censoring_terms))


def newton_seconds(rows: int, columns: int, *, stacked: bool) -> float:
    """Single-core seconds of one Newton fit on ``rows`` rows and ``columns`` columns.

    ``stacked`` marks a censoring model's fit on its stacked node rows.
    """
    if rows <= 0:
        return 0.0
    c, a, b = CENSORING_NEWTON if stacked else TREATMENT_NEWTON
    return float(c * rows**a * max(1, columns) ** b)


def trial_seconds(n: int, horizon: int) -> float:
    """Single-core seconds of one trial, without its censoring predictions."""
    c, a, b = TRIAL
    return float(c * n**a * horizon**b)


def retention_seconds(n: int, horizon: int, columns: float) -> float:
    """Single-core seconds of a trial's censoring predictions from a fit of ``columns`` columns."""
    c, a, b, beta = RETENTION
    return float(c * n**a * horizon**b * (1.0 + beta * columns))


def censoring_moves(w: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """``((fewest, terms), (most, terms))``: the trials of one path that add a censoring term.

    ``terms`` sums the censoring terms of those trials.  A path has ``M = 2w + 1`` passes, and
    a pass tries every remaining move beside the accepted ones.  The censoring pool has
    ``v = w + 1`` moves.  While ``j`` of them are accepted a pass tries the ``v - j`` others,
    each with ``j + 1`` terms.  Both counts are least when every censoring move goes first, so
    that each ``j < v`` lasts one pass.  The ``w`` passes that accept a treatment move add the
    most trials at ``j = 0``, and the most terms at the middle ``j``.
    """
    v = w + 1
    count = v * (v + 1) // 2
    terms = sum((v - j) * (j + 1) for j in range(v))
    return (count, terms), (count + w * v, terms + w * max((v - j) * (j + 1) for j in range(v)))


def winner_terms(w: int) -> tuple[int, int]:
    """``(fewest, most)`` censoring terms summed over the best positions of one path's passes.

    The best position of pass ``s`` holds the terms accepted after it: every treatment move
    first gives the fewest, every censoring move first the most.
    """
    v = w + 1
    return v * (v + 1) // 2, v * (v + 1) // 2 + w * v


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
            _sets(w, j, paths, most=most)
            * newton_seconds(split.treatment_rows, j + 1, stacked=False)
            for j in range(1, w + 1)
        )
        if split.censoring_rows:
            censoring += sum(
                _sets(v, j, paths, most=most)
                * newton_seconds(split.censoring_rows, j + split.nodes, stacked=True)
                for j in range(0, v + 1)
            )
    return treatment, censoring


def _path_seconds(
    n: int, n_times: int, levels: int, w: int, horizon: int, nodes: int
) -> tuple[dict[str, float], dict[str, float]]:
    """The seconds of one path by term, each at its least and at its most over the move orders.

    No pass is repeated.  Every pass scores its trials and builds and solves its best position.
    """
    m = 2 * w + 1
    whole = solve_seconds(n, n_times)
    out = []
    for (moves, terms), kept in zip(censoring_moves(w), winner_terms(w), strict=True):
        # Each prediction reads the fit's node columns and its terms; the price is linear in both.
        columns = nodes + terms / moves
        out.append(
            {
                "trial": (m * (m + 1) // 2) * trial_seconds(n, horizon),
                "retention": moves * retention_seconds(n, horizon, columns) if nodes else 0.0,
                "solve": (1 + m) * whole,
                "build": (1 + m) * build_seconds(n * n_times * levels, kept / (1 + m)),
            }
        )
    return out[0], out[1]


def selection_core_seconds(
    *,
    n: int,
    n_times: int,
    levels: int,
    w: int,
    horizons: Sequence[int],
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
    horizons : sequence of int
        The reported horizons, each with an equal share of the paths.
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
    nodes = max((split.nodes for split in splits), default=0)
    point = low = high = 0.0
    for horizon in horizons:
        cheap, dear = _path_seconds(n, n_times, levels, w, int(horizon), nodes)
        share = paths / len(horizons)
        point += share * 0.5 * (sum(cheap.values()) + sum(dear.values()))
        low += share * sum(value * SPREAD[term][0] for term, value in cheap.items())
        # A restart scores a pass again, so the dearest path runs every pass twice.
        high += 2.0 * share * sum(value * SPREAD[term][1] for term, value in dear.items())
    fewest = newton_core_seconds(w, splits, branch_paths, most=False)
    most = newton_core_seconds(w, splits, branch_paths, most=True)
    # How far the paths share their models is known only as they run: the point takes the
    # geometric middle of full and least sharing.
    point += math.sqrt(sum(fewest) * sum(most))
    for term, least, dearest in zip(
        ("treatment_newton", "censoring_newton"), fewest, most, strict=True
    ):
        low += least * SPREAD[term][0]
        high += dearest * SPREAD[term][1]
    return (point, low, high), extrapolates(n * n_times, w)


def extrapolates(cells: int, w: int) -> bool:
    """Whether ``n T = cells`` and ``w`` covariates lie past the calibrated cells.

    The calibration reaches ``n T`` = 640,000 at ``w`` up to 50, and ``w`` = 100 only at
    ``n T`` = 40,000.
    """
    if w > CALIBRATED_WIDTH or cells > CALIBRATED_CELLS:
        return True
    return w > CALIBRATED_JOINT[1] and cells > CALIBRATED_JOINT[0]

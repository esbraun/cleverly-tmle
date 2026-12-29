r"""The variance of a working-model estimate that rows of one outcome value leave out (X343).

An estimate :math:`a^\top\hat\beta` reads the outcome residual of row :math:`i` at node :math:`t`
with a loading :math:`\eta_{it}`.  When the rows with the largest loadings all have one outcome
value, the fit follows them, their residuals are near 0, and the variance estimate holds almost
nothing for them, whatever the noise there is.  The data give no size for the missing part, so no
factor on the standard error repairs it.  This module sizes the part, and
:meth:`~cleverly.inference._projection_leverage.DecidingDesign.withheld` compares it with the
reported variance.

A *block* holds the rows that show one node their outcome (:class:`OutcomeRows`).  Rows that push
the estimate up and rows that push it down are two samples, so each *side* of a block is read
apart.  On a side the rows of one value are found in three ways:

* the *leading set*, which holds the rows with the largest loadings, has one value;
* the leading set varies, but a *top group*, set off from the rest by a factor of two, has one;
* some direction of the design is read by rows of one value alone (:func:`one_value_directions`),
  as in an average over many cells of which some have no event.  Only the part of a loading along
  such a direction counts.

The loadings of the first two are read without the inverse-probability and the observation
weights: an event shows that the outcome varies whatever its weight is.
``docs/technical-reference/inference.md``, "Rows of one outcome value", states the rule, its
constants and its known misses.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray

__all__ = [
    "LABELLED_SHARE",
    "WITHHELD_SHARE",
    "OneValueDirections",
    "OutcomeRows",
    "one_value_directions",
    "one_value_parts",
    "outcome_block",
    "received_block",
    "silent_variances",
]

#: The share of an estimate's variance in rows whose outcome never varies above which its interval
#: is withheld, and the share above which it is labelled.  A missing share ``s`` shortens the
#: standard error by ``sqrt(1 - s)``, so a nominal 95% interval covers .937 at .10.
WITHHELD_SHARE = 0.10
LABELLED_SHARE = 0.01

#: The leading set of a side starts from the fewest largest loadings that hold this share of the
#: side's sum of squares.
_LEADING_SHARE = 0.9

#: The leading set takes in every loading of at least this part of the smallest one in that share,
#: so that rows which look alike are read together.
_NEAR_LEADING = 0.8

#: A top group ends where the next loading is at most this part of the last one, and holds at least
#: this share of the side's sum of squares.
_TOP_GAP = 0.5
_TOP_SHARE = 0.5

#: The rows that a leading set or a top group needs before one value among them says anything.  A
#: smaller leading set counts when at least :data:`_COMMON_VALUE` of the block holds its value.
_SET_ROWS = 3
_COMMON_VALUE = 0.05

#: The relative error that a comparison of two loadings, or of two sums of squares, allows, so that
#: an exact tie does not turn on the row order or on the units.
_TIE = 1e-12

#: The loading, relative to the largest one before the coefficients of an estimate cancel, below
#: which a row is not read.
_NO_LOADING = 1e-9

#: The distance, relative to the largest outcome, within which two outcomes are one value.
_ONE_VALUE = 1e-14

#: An eigenvalue above one minus this says that the rows of one outcome value alone read a
#: direction of the design.
_ALONE = 1e-10


class OneValueDirections(NamedTuple):
    """The directions of a design that only the rows of one outcome value read.

    Parameters
    ----------
    kept : ndarray of int
        The rows of positive weight.
    whiten : ndarray
        The ``(p, r)`` map from a design row to the orthonormal columns :math:`Q`.
    lift : ndarray
        The ``(r, p)`` product :math:`Q^\\top` times the design, which takes a coefficient vector
        to the orthonormal columns.
    groups : tuple of (ndarray of int, ndarray)
        For each outcome value with such directions its rows, as positions in ``kept``, and the
        ``(r, k)`` orthonormal directions :math:`U_y`.
    """

    kept: IntArray
    whiten: FloatArray
    lift: FloatArray
    groups: tuple[tuple[IntArray, FloatArray], ...]


def one_value_directions(
    design: FloatArray, weights: FloatArray, values: FloatArray
) -> OneValueDirections | None:
    """The directions of ``design`` which only rows of one outcome value read.

    The residuals in such a direction are 0, or nearly 0, whatever the noise there is.  The scan
    covers each value that two or more rows share, so a continuous outcome with no ties has none.

    Parameters
    ----------
    design : ndarray
        The ``(n, p)`` design.
    weights : ndarray
        The ``(n,)`` weights.  Rows of weight 0 are left out.
    values : ndarray
        The ``(n,)`` observed outcome.

    Returns
    -------
    OneValueDirections or None
        ``None`` when no direction is read by the rows of one value alone.
    """
    kept = np.flatnonzero(weights > 0.0)
    codes = np.unique(np.asarray(values)[kept], return_inverse=True)[1].reshape(-1)
    shared = np.flatnonzero(np.bincount(codes) > 1)
    if not shared.size:
        return None
    held_rows = design if kept.size == design.shape[0] else design[kept]
    length = np.linalg.norm(held_rows, axis=0)
    length = np.where(length > 0.0, length, 1.0)
    # The map to orthonormal columns, from the triangular factor alone to save a copy.
    _, singular, right = np.linalg.svd(
        np.linalg.qr(held_rows / length, mode="r"), full_matrices=False
    )
    full = singular > _ALONE * singular[0]
    whiten = right[full].T / singular[full] / length[:, None]
    order = np.argsort(codes, kind="stable")
    ends = np.cumsum(np.bincount(codes))
    groups = []
    for value in shared.tolist():
        rows = order[(ends[value - 1] if value else 0) : ends[value]]
        own = held_rows[rows] @ whiten
        # The trace bounds the largest eigenvalue.
        if np.vdot(own, own) <= 1.0 - _ALONE:
            continue
        held, vectors = np.linalg.eigh(own.T @ own)
        alone = vectors[:, held > 1.0 - _ALONE]
        if alone.shape[1]:
            groups.append((rows, alone))
    if not groups:
        return None
    lift = singular[full][:, None] * right[full] * length
    return OneValueDirections(kept, whiten, np.asarray(lift, dtype=float), tuple(groups))


def one_value_parts(design: FloatArray, values: FloatArray) -> FloatArray | None:
    r"""The part of each design row along the directions that its outcome value alone reads.

    With :math:`Q` an orthonormal basis of the columns of the design :math:`\Phi` and :math:`U_y`
    the directions of :math:`Q` that only rows of value :math:`y` read, row :math:`i` of value
    :math:`y` has the part :math:`Q_i U_y U_y^\top Q^\top \Phi`.

    Parameters
    ----------
    design : ndarray
        The ``(n, p)`` design.
    values : ndarray
        The ``(n,)`` outcomes.

    Returns
    -------
    ndarray or None
        The ``(n, p)`` parts, 0 on every other row, or ``None`` when no row has one.
    """
    found = one_value_directions(design, np.ones(design.shape[0]), _codes(values)[0].astype(float))
    if found is None:
        return None
    out = np.zeros(design.shape)
    for rows, alone in found.groups:
        read = design[rows] @ (found.whiten @ alone)
        # A row outside the direction reads it by a rounding error alone.
        size = np.linalg.norm(read, axis=1)
        read[size <= _NO_LOADING * np.max(size)] = 0.0
        out[rows] = read @ (alone.T @ found.lift)
    return out


def _codes(values: FloatArray) -> tuple[IntArray, FloatArray]:
    """A code for each outcome, and the value of each code."""
    seen = np.asarray(values, dtype=float).reshape(-1)
    known, inverse = np.unique(seen, return_inverse=True)
    if not known.size:
        return np.zeros(0, dtype=np.int64), known
    step = np.diff(known) > _ONE_VALUE * float(np.max(np.abs(known)))
    merged = np.concatenate([[0], np.cumsum(step)])
    return merged[inverse.reshape(-1)], known[np.concatenate([[True], step])]


@dataclass(frozen=True)
class OutcomeRows:
    """The rows that show one node their outcome, and how a coefficient vector reads them.

    Parameters
    ----------
    loadings : ndarray
        ``(m, p)``: the loading of each row's outcome residual in each coefficient, both weights
        included.
    scale : ndarray
        ``(m,)``: the weights in the loading, the observation weight times the largest inverse
        weight of the row's cells.
    codes : ndarray of int
        ``(m,)``: the code of each row's outcome.
    values : ndarray
        The outcome of each code.
    squares : ndarray
        ``(m,)``: the squared outcome residual of each row, the mean over the cells that read it.
    variance : float
        The mean squared outcome residual over the block.
    silent : ndarray of int
        The ``(k,)`` rows whose loading has a part along a direction that their value alone reads.
    parts : ndarray
        ``(k, p)``: that part, in the units of ``loadings``.
    cause : int, default 0
        The competing cause.  The blocks of one cause are netted together.
    """

    loadings: FloatArray = field(repr=False)
    scale: FloatArray = field(repr=False)
    codes: IntArray = field(repr=False)
    values: FloatArray = field(repr=False)
    squares: FloatArray = field(repr=False)
    variance: float
    silent: IntArray = field(repr=False)
    parts: FloatArray = field(repr=False)
    cause: int = 0

    def mapped(self, matrix: FloatArray) -> OutcomeRows:
        """The rows as the coefficients ``matrix @ beta`` read them."""
        return replace(
            self,
            loadings=np.asarray(self.loadings @ matrix.T, dtype=float),
            parts=np.asarray(self.parts @ matrix.T, dtype=float),
        )

    @property
    def repeats(self) -> bool:
        """Whether two rows share an outcome value.  Without one no set is silent."""
        return self.values.size < self.codes.size


def outcome_block(
    loadings: FloatArray,
    scale: FloatArray,
    outcome: FloatArray,
    squares: FloatArray,
    variance: float,
    parts: FloatArray | None,
    rows: BoolArray,
    *,
    cause: int = 0,
) -> OutcomeRows:
    """The block of the entries ``rows`` of arrays over every row of a fit.

    Parameters
    ----------
    loadings, scale, outcome, squares : ndarray
        ``(n, p)`` and three of ``(n,)``, read where ``rows``.  ``squares`` holds the squared
        outcome residuals.
    variance : float
        The mean squared outcome residual over the block.
    parts : ndarray or None
        The ``(n, p)`` silent parts of the loadings, or ``None`` when no row has one.
    rows : ndarray of bool
        The ``(n,)`` entries: the rows with an observed outcome and a nonzero loading weight.
    cause : int, default 0
        The competing cause.
    """
    at = np.flatnonzero(rows)
    codes, values = _codes(np.asarray(outcome)[at])
    held = np.zeros((0, loadings.shape[1])) if parts is None else parts[at]
    silent = np.flatnonzero(np.any(held != 0.0, axis=1))
    return OutcomeRows(
        np.asarray(loadings[at], dtype=float),
        np.asarray(scale[at], dtype=float),
        codes,
        values,
        np.asarray(squares[at], dtype=float),
        float(variance),
        silent,
        np.asarray(held[silent], dtype=float),
        cause,
    )


def received_block(
    covariate: FloatArray,
    design: FloatArray,
    factor: FloatArray,
    weights: FloatArray,
    outcome: FloatArray,
    residual: FloatArray,
    observed: BoolArray | None,
    *,
    arms: Sequence[BoolArray] = (),
) -> OutcomeRows:
    r"""The block of a point fit, whose rows show their outcome at the treatment they received.

    Parameters
    ----------
    covariate : ndarray
        The ``(n, p)`` clever covariate at the received treatment, which is the row's inverse
        weight times ``factor`` times ``design``.
    design : ndarray
        The ``(n, p)`` design at the received treatment.
    factor : ndarray
        ``(n,)``: what multiplies the design in the covariate beside the inverse weight, such as
        the projection weight, or the sign of the arm in a contrast.
    weights : ndarray
        The ``(n,)`` observation weights.
    outcome, residual : ndarray
        The ``(n,)`` outcomes and their residuals, in one unit.
    observed : ndarray or None
        The outcome-observation mask.
    arms : sequence of ndarray of bool, default ()
        For a projection of a contrast the rows of each arm.  The outcome regression can follow
        each arm apart, so the silent directions are those of the design times each arm's
        indicator.  Empty for a model of the arms' means, which holds the arm in its design.
    """
    w = np.asarray(weights, dtype=float).reshape(-1)
    rows = (w > 0.0) & np.any(covariate != 0.0, axis=1)
    if observed is not None:
        rows &= np.asarray(observed, dtype=bool)
    numerator = factor[:, None] * design
    square = np.sum(numerator**2, axis=1)
    rows &= square > 0.0
    inverse = np.divide(
        np.sum(covariate * numerator, axis=1), square, out=np.zeros(w.size), where=rows
    )
    y = np.asarray(outcome, dtype=float).reshape(-1)
    parts = None
    for arm in arms or (rows,):
        at = rows & arm
        found = one_value_parts(design[at], y[at]) if at.any() else None
        if found is not None:
            parts = np.zeros(design.shape) if parts is None else parts
            parts[at] = (w * inverse * factor)[at, None] * found
    squares = np.asarray(residual, dtype=float).reshape(-1) ** 2
    return outcome_block(
        w[:, None] * covariate,
        w * np.abs(inverse),
        y,
        squares,
        float(np.mean(squares[rows])) if rows.any() else 0.0,
        parts,
        rows,
    )


def silent_variances(blocks: Sequence[OutcomeRows], coefficients: FloatArray) -> FloatArray:
    r"""The variance that rows of one outcome value could add to each combination.

    A silent set :math:`G` of rows adds :math:`\sigma_G^2\sum_G \eta_i^2`.  Its variance
    :math:`\sigma_G^2` is the rule-of-three rate of other values among :math:`m_G` equal rows,
    :math:`3 / m_G`, times their mean squared distance in the block, and at most the variance of
    the block.  On each side the sum :math:`S` over the blocks of a cause is netted against the
    sets that vary: their squared deviations exceed the variance over the block by :math:`E` in sum,
    with noise :math:`D`, and chance can explain :math:`\max(0, \min(E, D) + D)` of :math:`S`.
    That is read three times, and the smallest one counts.  The outcomes about their mean hold a
    fitted difference between two cells, which is no noise, and the residuals leave it out.  At a
    node with later horizons the residuals of a thin group can exceed those of the block with no
    event more than its share, and the outcomes do not.  The third time the outcomes are read
    without the part of each loading along a silent direction, which shows a level and no variation.

    Parameters
    ----------
    blocks : sequence of OutcomeRows
        The blocks of one fit.
    coefficients : ndarray
        ``(m, p)``: a combination of the coefficients in each row.

    Returns
    -------
    ndarray
        ``(m,)`` sums over rows.  Divided by the squared number of rows they are on the scale of
        the variance of the combination.
    """
    combinations = np.atleast_2d(np.asarray(coefficients, dtype=float))
    out = np.zeros(combinations.shape[0])
    if not blocks:
        return out
    causes = sorted({block.cause for block in blocks})
    for at, combination in enumerate(combinations):
        whole = [np.abs(block.loadings) @ np.abs(combination) for block in blocks]
        floor = _NO_LOADING * max(float(np.max(size, initial=0.0)) for size in whole)
        if floor == 0.0 or not any(_may_be_silent(block, combination, floor) for block in blocks):
            continue
        sums = {cause: np.zeros((2, 7)) for cause in causes}
        for block in blocks:
            sums[block.cause] += _block_sums(block, combination, floor)
        for held in sums.values():
            for missing, *readings in held:
                explained = np.inf
                for excess, noise in zip(readings[::2], readings[1::2], strict=True):
                    bound = float(np.sqrt(noise))
                    explained = min(explained, max(0.0, min(excess, bound) + bound))
                out[at] += max(0.0, missing - explained)
    return out


def _may_be_silent(block: OutcomeRows, combination: FloatArray, floor: float) -> bool:
    """Whether a side of the block can hold a silent set, read without a sort.

    A leading set and a top group both hold every row within :data:`_NEAR_LEADING` of the largest
    loading.  When those rows vary on each side and no direction is silent, nothing is missing.
    """
    if block.silent.size:
        return True
    if block.codes.size == 0:
        return False
    eta = block.loadings @ combination
    for signed in (eta, -eta):
        rows = np.flatnonzero(signed > floor)
        if not rows.size:
            continue
        size = signed[rows] / block.scale[rows]
        codes = block.codes[rows[size >= _NEAR_LEADING * float(np.max(size))]]
        if np.all(codes == codes[0]):
            return True
    return False


def _block_sums(block: OutcomeRows, combination: FloatArray, floor: float) -> FloatArray:
    """For each side the silent variance, and the excess and the noise of the set that varies.

    The excess and the noise stand three times: of the outcomes about their mean, of the residuals,
    and of the outcomes without the part of a loading along a silent direction.
    """
    out = np.zeros((2, 7))
    if block.codes.size == 0:
        return out
    eta = block.loadings @ combination
    counts = np.bincount(block.codes, minlength=block.values.size)
    mean = float(counts @ block.values) / block.codes.size
    spread = float(counts @ (block.values - mean) ** 2) / block.codes.size
    used = np.zeros(block.codes.size, dtype=bool)
    part = block.parts @ combination
    alone = np.zeros(block.codes.size)
    alone[block.silent] = part
    for side, sign in enumerate((1.0, -1.0)):
        rows = np.flatnonzero(sign * eta > floor)
        if not rows.size:
            continue
        size = np.abs(eta[rows]) / block.scale[rows]
        silent, varying = _leading(size, block.codes[rows], counts)
        if silent.size:
            at = rows[silent]
            used[at] = True
            share = _set_variance(block, counts, int(block.codes[at[0]]), size[silent])
            out[side, 0] += share * float(np.sum(eta[at] ** 2))
        at = rows[varying]
        own = block.values[block.codes[at]]
        if own.size and np.any(own != own[0]):
            whole = eta[at]
            left = whole - alone[at]
            left[np.abs(left) <= floor] = 0.0
            shown = own[left != 0.0]
            readings = (
                (whole, (own - own.mean()) ** 2, spread),
                (whole, block.squares[at], float(np.mean(block.squares))),
                (left, (own - (shown.mean() if shown.size else 0.0)) ** 2, spread),
            )
            for column, (loading, far, level) in enumerate(readings):
                square = loading**2
                out[side, 2 * column + 1] = float(np.sum(square * (far - level)))
                out[side, 2 * column + 2] = float(np.sum((square * far) ** 2))
    if not block.silent.size:
        return out
    free = ~used[block.silent]
    codes = block.codes[block.silent]
    for side, sign in enumerate((1.0, -1.0)):
        rows = np.flatnonzero(free & (sign * part > floor))
        for code in np.unique(codes[rows]).tolist():
            own = part[rows[codes[rows] == code]]
            share = _set_variance(block, counts, code, own)
            out[side, 0] += share * float(np.sum(own**2))
    return out


def _leading(size: FloatArray, codes: IntArray, counts: IntArray) -> tuple[IntArray, IntArray]:
    """The silent set at the top of one side, and the leading rows that vary.

    Parameters
    ----------
    size : ndarray
        The positive loadings of the side's rows, without the weights.
    codes : ndarray of int
        Their outcome codes.
    counts : ndarray of int
        The rows of the block by code.
    """
    none = np.zeros(0, dtype=np.int64)
    order = np.argsort(-size, kind="stable")
    sizes = size[order] / size[order[0]]
    held = np.cumsum(sizes**2)
    last = min(int(np.searchsorted(held, _LEADING_SHARE * held[-1] * (1.0 - _TIE))), size.size - 1)
    leading = order[sizes >= _NEAR_LEADING * sizes[last] * (1.0 - _TIE)]
    if np.all(codes[leading] == codes[leading[0]]):
        common = int(counts[codes[leading[0]]])
        # One row always has one value, so a value that no other row holds says nothing.
        known = common > 1 and common >= _COMMON_VALUE * counts.sum()
        return (leading if leading.size >= _SET_ROWS or known else none), none
    gaps = np.flatnonzero(sizes[1:] <= _TOP_GAP * sizes[:-1] * (1.0 + _TIE))
    ends = gaps[(gaps + 1 >= _SET_ROWS) & (held[gaps] >= _TOP_SHARE * held[-1] * (1.0 - _TIE))]
    if ends.size:
        top = order[: ends[0] + 1]
        if np.all(codes[top] == codes[top[0]]):
            return top, np.setdiff1d(leading, top)
    return none, leading


def _set_variance(block: OutcomeRows, counts: IntArray, code: int, size: FloatArray) -> float:
    """The outcome variance that a set of rows of one value could hide."""
    others = int(counts.sum() - counts[code])
    if not others:
        return block.variance
    away = float(counts @ (block.values - block.values[code]) ** 2) / others
    square = (size / np.max(np.abs(size))) ** 2
    rows = float(np.sum(square)) ** 2 / float(np.sum(square**2))
    return min(block.variance, 3.0 / rows * away)

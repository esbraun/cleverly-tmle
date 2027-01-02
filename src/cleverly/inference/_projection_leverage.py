r"""The leverage correction and the deciding units of a projection's coefficients (X319).

With the nuisances held fixed, the influence curve of a coefficient vector is a sum over pieces,

.. math::

    \mathrm{IC}_i = J^{-1} \sum_k K_k s_{ki}, \qquad s_{ki} = U_{ki}^\top r_{ki}.

Piece :math:`k` is one residual vector :math:`r_{ki}` with the score equations
:math:`\sum_i s_{ki} = 0` that a fluctuation or a projection solved.  Solving them moves the
residuals along the pull design :math:`D_{ki}`:

.. math::

    \hat r_{ki} = r_{ki} - D_{ki} B_k^{-1} \sum_j s_{kj},
    \qquad B_k = \sum_i U_{ki}^\top D_{ki}.

So the rows that decide a coefficient have fitted residuals that are too small.  Let a unit
:math:`g` be a row or a cluster, :math:`V_g = \sum_{i \in g} U_i^\top \Sigma_i U_i` the variance of
its true score under the working covariance, :math:`V = \sum_g V_g`, and
:math:`L_g = \sum_{i \in g} U_i^\top D_i B^{-1}` its pull.  Its fitted score has the variance

.. math::

    W_g = V_g - L_g V_g - V_g L_g^\top + L_g V L_g^\top,

and the corrected score is :math:`A_g \hat s_g` with :math:`A_g = (V_g W_g^{-1})^{1/2}`, the
principal root.  :math:`V_g W_g^{-1} W_g` is symmetric, so :math:`A_g W_g A_g^\top = V_g`: the sum
of squares of the linearly corrected scores on the full-rank range is unbiased for the variance
of every linear combination under the working covariance, even with unequal weights. The root is
equivariant, so recoding the basis moves the corrected curve as it moves the coefficients.

The working covariance sets the correction and the degrees of freedom only.  The reported
variance stays the robust one. A shared weight limits excess variance over all contrasts
after the linear step. Its dependence on the residuals costs the exact working moment.

A replicate-weight design reads the same curve through a form of its own, and a form that
subtracts stratum means prices part of the leverage already.  :class:`ReplicateForm` matches the
correction and the degrees of freedom to that form (X336).

Where the rows with the largest loadings show one outcome value there is no residual to correct.
:mod:`cleverly.inference._silent_outcomes` finds those estimates, and
:meth:`DecidingDesign.withheld` withholds their intervals.

``docs/technical-reference/inference.md``, "Leverage of a projection coefficient", states the
rule, its limits and the study that measured it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from typing import Any, NamedTuple, Protocol

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linprog
from scipy.sparse import csr_array, eye_array, hstack

from .._inference_status import (
    ATT_ARM_FLOOR,
    CONSTANT_OUTCOME_REASON,
    FEW_CLUSTER_THRESHOLD,
    SPARSE_ROWS_REASON,
)
from .._typing import BoolArray, FloatArray, IntArray
from ..data.replicates import ReplicateWeights
from ..fluctuation import node_arms
from ..utils.memos import without_memos
from ..utils.text import distinct_texts
from ._silent_outcomes import LABELLED_SHARE, WITHHELD_SHARE, OutcomeRows, silent_variances
from .cluster import (
    _centring_shares,
    deciding_clusters_df,
    influence_covariance,
    rounded_clusters,
)

__all__ = [
    "UNESTIMABLE_SHARE",
    "ZERO_VARIANCE",
    "Corrected",
    "DecidingCombination",
    "DecidingDesign",
    "EventCovariance",
    "PointLeverage",
    "PooledCovariance",
    "ReplicateForm",
    "ScorePiece",
    "UnitVariances",
    "Unread",
    "combination_df",
    "combine",
    "constant_cells",
    "correct",
    "correct_working_model",
    "distinct_rows",
    "empty_cells",
    "first_order_curve",
    "in_block",
    "pooled_covariance",
    "sparse_rows_note",
    "working_model_piece",
]

#: The share of a unit's own variance below which its fitted score has no variance in a
#: direction: the unit alone sets that direction, and its fitted score is 0 there whatever its
#: outcome is.  It is read against the unit's own true-score variance and not against the fitted
#: one, whose largest entry can itself be rounding error.
ZERO_VARIANCE = 1e-10

#: The singular value, relative to the largest, below which the scored rows have no direction.
#: Rows without the direction leave about ``1e-15``.  One row in a million that has it, on terms at
#: the limit of the rank check, leaves about ``1e-8``.
_NO_ROW = 1e-11

#: The largest share of an estimate's working variance that may lie in directions its data cannot
#: show.  Such an estimate is shown without them, which costs at most 0.5% of its standard error.
UNESTIMABLE_SHARE = 0.01

#: The error that the slopes of a combination may carry, relative to its size.  A contrast takes its
#: gradient by central differences, which can leave about ``1e-10`` in a slope that is 0.
_SLOPE_ERROR = 1e-8

#: The largest error of a solve that excuses a loading.  A design that is worse conditioned cannot
#: show that an estimate reads no direction without data, so the estimate is withheld.
_ROUNDING_CAP = 1e-4

#: The share of its working variance below which a design gives a combination no variance.  Units
#: that no replicate deletes have weight 0 in the form.  Replicate weights rounded to 2 decimals
#: leave them about ``1e-5`` under ``mse=True``.
_NO_DESIGN_VARIANCE = 1e-4

#: The eigenvalue, relative to the largest, below which a design gives a direction no variance.  It
#: is read after each coefficient is scaled to a working variance of 1.
_OFF_RANGE = 1e-12

#: The share of a direction's variance under the form below which the fitted scores show none of it,
#: as when one unit of the design alone sets the direction.
_UNSEEN = 1e-6

#: An array over the rows, or a function that builds it for a block of row numbers.
RowArray = FloatArray | Callable[[IntArray], FloatArray]


def _take(value: RowArray, rows: IntArray) -> FloatArray:
    """``value`` on ``rows``."""
    if callable(value):
        return np.asarray(value(rows), dtype=float)
    return np.asarray(value[rows], dtype=float)


class RowCovariance(Protocol):
    """The working covariance of a piece's residual vector, row by row."""

    def root(self, rows: IntArray, design: FloatArray) -> FloatArray:
        r"""``y`` with :math:`y^\top y = x^\top \Sigma_i x` for each row's ``(R, q)`` design."""


@dataclass(frozen=True)
class PooledCovariance:
    r"""The working covariance :math:`\operatorname{diag}(c_i) S \operatorname{diag}(c_i)`.

    Parameters
    ----------
    matrix : ndarray
        The ``(R, R)`` covariance :math:`S`, positive semidefinite.
    spread : ndarray or None, default None
        The ``(n, R)`` standard deviations :math:`c_i`, or ``None`` for 1 in every row.
    """

    matrix: FloatArray
    spread: FloatArray | None = None

    def __getstate__(self) -> dict[str, Any]:
        """The state without its memos, which a loaded record computes again."""
        return without_memos(type(self), self.__dict__)

    def root(self, rows: IntArray, design: FloatArray) -> FloatArray:
        """See :meth:`RowCovariance.root`."""
        scaled = design if self.spread is None else design * self.spread[rows][:, :, None]
        return np.asarray(self._factor @ scaled, dtype=float)

    @cached_property
    def _factor(self) -> FloatArray:
        """``(k, R)`` ``f`` with ``f' f`` the covariance, for the ``k`` directions it has.

        The nodes of a dose rule are many and their residuals smooth in the dose, so ``k`` is
        often far below ``R``.
        """
        values, vectors = np.linalg.eigh(self.matrix)
        rounding = np.finfo(float).eps * values.size * max(float(values[-1]), 0.0)
        keep = values > rounding
        # One row of zeros stands for a covariance of 0.
        keep[-1] = True
        return np.asarray(
            (vectors[:, keep] * np.sqrt(np.clip(values[keep], 0.0, None))).T, dtype=float
        )


@dataclass(frozen=True)
class EventCovariance:
    r"""The covariance of the events of a hazard walk, given the history of each visit.

    The residuals of one visit are the event indicators less their hazards, with the
    multinomial covariance :math:`\operatorname{diag}(\lambda) - \lambda\lambda^\top` over the
    causes.  Two visits are uncorrelated.

    Parameters
    ----------
    hazards : ndarray
        The ``(n, T, J)`` fitted hazards at the received history, and 0 where the row is not at
        risk.  A residual vector lists the visits, and the causes within a visit.
    """

    hazards: FloatArray

    def root(self, rows: IntArray, design: FloatArray) -> FloatArray:
        """See :meth:`RowCovariance.root`."""
        hazards = np.clip(self.hazards[rows], 0.0, 1.0)
        m, times, causes = hazards.shape
        s = np.sqrt(hazards)
        scaled = design.reshape(m, times, causes, -1) * s[:, :, :, None]
        total = np.minimum(np.sum(hazards, axis=2), 1.0)
        # The root of I - s s' is I - (1 - sqrt(1 - s's)) / (s's) s s'.
        safe = np.where(total > 0.0, total, 1.0)
        shrink = np.where(total > 0.0, (1.0 - np.sqrt(1.0 - total)) / safe, 0.5)
        along = np.einsum("itj,itjq->itq", s, scaled)
        out = scaled - (shrink[:, :, None] * s)[:, :, :, None] * along[:, :, None, :]
        return np.asarray(out.reshape(m, times * causes, -1), dtype=float)


def pooled_covariance(
    residual: RowArray,
    active: RowArray,
    weights: FloatArray,
    *,
    spread: FloatArray | None = None,
    unit: bool | BoolArray = False,
    block: int = 65536,
) -> PooledCovariance:
    r"""The working covariance read from the fitted residuals.

    Parameters
    ----------
    residual : ndarray or callable
        The ``(n, R)`` fitted residuals.
    active : ndarray or callable
        The ``(n, R)`` indicator of the entries whose score is not zero.  Entry ``(r, s)`` of the
        covariance is the weighted mean product over the rows where both are active.
    weights : ndarray
        The ``(n,)`` observation weights.
    spread : ndarray or None, default None
        The ``(n, R)`` model standard deviations that the residuals are divided by, or ``None``.
    unit : bool or ndarray, default False
        Whether to scale the diagonal to 1: the variance of a binary outcome is its model
        variance and needs no scale.  An ``(R,)`` array says so residual by residual.
    block : int, default 65536
        The rows read at once.

    Returns
    -------
    PooledCovariance
        The covariance, projected on the positive semidefinite cone.
    """
    n = weights.shape[0]
    total: FloatArray | None = None
    mass: FloatArray | None = None
    for start in range(0, n, block):
        rows = np.arange(start, min(start + block, n))
        on = _take(active, rows)
        r = np.where(on > 0.0, _take(residual, rows), 0.0)
        if spread is not None:
            r = r / spread[rows]
        w = weights[rows][:, None]
        if total is None or mass is None:
            total = np.zeros((r.shape[1], r.shape[1]))
            mass = np.zeros_like(total)
        total += (w * r).T @ r
        mass += (w * on).T @ on
    assert total is not None and mass is not None
    # A dose rule has many nodes, so this holds the arrays of one eigendecomposition and no more
    # (:func:`cleverly.msm.continuous_msm_memory` counts them).  It reads the lower triangle.
    np.divide(total, mass, out=total, where=mass > 0.0)
    del mass
    values, vectors = np.linalg.eigh(total)
    del total
    matrix = (vectors * np.clip(values, 0.0, None)) @ vectors.T
    whole = np.broadcast_to(np.asarray(unit, dtype=bool), (matrix.shape[0],))
    if whole.any():
        scale = np.sqrt(np.diag(matrix))
        safe = np.where(whole & (scale > 0.0), scale, 1.0)
        matrix = matrix / np.outer(safe, safe)
        # An entry with no residual at all still has its model variance.
        matrix[whole, whole] = 1.0
    return PooledCovariance(np.asarray(matrix, dtype=float), spread)


@dataclass(frozen=True)
class ScorePiece:
    r"""One residual vector and the score equations it solved.

    The score of row ``i`` is :math:`U_i^\top r_i` with
    :math:`U_i = \operatorname{diag}(\mathtt{score}_i)\,\mathtt{design}_i`.  Its pull design is
    :math:`D_i = \operatorname{diag}(\mathtt{pull}_i)\,\mathtt{design}_i`.  The two share a design
    in every fluctuation and projection, so a fit keeps its own array and no copy.

    Parameters
    ----------
    design : ndarray or callable
        The ``(m, R, q)`` design.
    score : ndarray or callable
        The ``(m, R)`` factor of the score, with every weight inside.
    pull : ndarray, callable or None
        The ``(m, R)`` factor of the pull, on any scale.  ``None`` is the canonical case
        :math:`D_i = \Sigma_i\,\mathtt{design}_i`, which needs one factor a row in ``score``.
    residual : ndarray or callable
        The ``(m, R)`` fitted residuals.
    covariance : RowCovariance
        The working covariance of the residuals.
    loading : ndarray
        The ``(p, q)`` map :math:`K` from the solved scores to the coefficients' equations.
    metric : ndarray or None, default None
        A ``(q, q)`` Gram matrix of the terms on every row, whether or not the piece's score
        reaches the row.  It tells a direction that no scored row can set.  ``None`` takes the Gram
        matrix of ``design``.
    rows : ndarray or None, default None
        The row numbers of the fit that the ``m`` rows are, or ``None`` for all of them.
    fold : ndarray or None, default None
        The ``(m,)`` codes of the blocks of rows that a piece solves its equations within, such
        as folds or strata, or ``None`` when all rows solve them together.  A cluster can have
        rows in several blocks, and is then corrected block by block: the scores of two blocks
        share no fitted equation, so they stay independent.
    solves : bool, default True
        Whether anything solved the piece's score equations at ``residual``.  A piece that solves
        nothing has no pull: its scores enter as they stand, and its working variance counts.
    offset : ndarray or None, default None
        An ``(m, q)`` part of the scores that ``residual`` does not give.  It takes the unit's
        correction with the rest of the score, and the working variance does not read it.
    """

    design: RowArray
    score: RowArray
    pull: RowArray | None
    residual: RowArray
    covariance: RowCovariance
    loading: FloatArray
    metric: FloatArray | None = None
    rows: IntArray | None = None
    fold: IntArray | None = None
    solves: bool = True
    offset: FloatArray | None = None


class UnitVariances:
    r"""The working variance :math:`\Gamma_g` of the coefficients' curve in each unit.

    A ``(p, p)`` matrix a unit, held as its upper triangle or, where that is smaller, as factors
    :math:`Z_g` with :math:`\Gamma_g = Z_g^\top Z_g`.

    Parameters
    ----------
    count : int
        The number of units.
    size : int
        The number ``p`` of coefficients.
    ranks : int or None, default None
        The number of factor rows a unit needs, or ``None`` to hold the triangle.
    """

    def __init__(self, count: int, size: int, ranks: int | None = None) -> None:
        self.count = count
        self.size = size
        self._upper = np.triu_indices(size)
        triangle = self._upper[0].size
        self._factors: FloatArray | None = None
        self._packed: FloatArray | None = None
        self._used = 0
        if ranks is not None and ranks * size <= triangle:
            self._factors = np.zeros((count, ranks, size))
        else:
            self._packed = np.zeros((count, triangle))

    def __eq__(self, other: object) -> bool:
        """Whether both hold the same numbers, which a replay of a fit compares."""
        if not isinstance(other, UnitVariances):
            return NotImplemented
        held = ((self._factors, other._factors), (self._packed, other._packed))
        return (self.count, self.size, self._used) == (
            other.count,
            other.size,
            other._used,
        ) and all(
            left is right
            or (left is not None and right is not None and np.array_equal(left, right))
            for left, right in held
        )

    __hash__ = None  # type: ignore[assignment]

    def next_piece(self, ranks: int) -> int:
        """The first factor row of a new piece that needs ``ranks`` of them."""
        first = self._used
        self._used += ranks
        return first

    def add_factors(self, units: IntArray, factors: FloatArray, first: int) -> None:
        """Add :math:`z^\\top z` of the ``(m, k, p)`` ``factors`` to distinct ``units``."""
        if self._factors is not None:
            self._factors[units, first : first + factors.shape[1]] = factors
            return
        self.add(units, np.swapaxes(factors, 1, 2) @ factors)

    def add(self, units: IntArray, matrices: FloatArray) -> None:
        """Add the ``(m, p, p)`` ``matrices`` to ``units``, which can repeat."""
        assert self._packed is not None
        np.add.at(self._packed, units, matrices[:, self._upper[0], self._upper[1]])

    def quadratic(self, coefficients: FloatArray) -> FloatArray:
        r"""``(units, m)`` values :math:`a^\top \Gamma_g a` for the rows of an ``(m, p)`` array."""
        a = np.atleast_2d(np.asarray(coefficients, dtype=float))
        if self._factors is not None:
            return np.asarray(np.sum((self._factors @ a.T) ** 2, axis=1), dtype=float)
        assert self._packed is not None
        first, second = self._upper
        products = a[:, first] * a[:, second] * np.where(first == second, 1.0, 2.0)
        return np.asarray(np.clip(self._packed @ products.T, 0.0, None), dtype=float)

    def total(self, weights: FloatArray | None = None) -> FloatArray:
        """The ``(p, p)`` sum of the matrices of every unit, each times its weight if given."""
        if self._factors is not None:
            factors = self._factors
            if weights is not None:
                factors = factors * np.sqrt(weights)[:, None, None]
            flat = factors.reshape(-1, self.size)
            return np.asarray(flat.T @ flat, dtype=float)
        assert self._packed is not None
        out = np.empty((self.size, self.size))
        summed = self._packed.sum(axis=0) if weights is None else weights @ self._packed
        out[self._upper] = summed
        out[self._upper[1], self._upper[0]] = summed
        return out

    def matrices(self, units: IntArray) -> FloatArray:
        """The ``(m, p, p)`` matrices of ``units``."""
        if self._factors is not None:
            z = self._factors[units]
            return np.asarray(np.swapaxes(z, 1, 2) @ z, dtype=float)
        assert self._packed is not None
        out = np.empty((len(units), self.size, self.size))
        out[:, self._upper[0], self._upper[1]] = self._packed[units]
        out[:, self._upper[1], self._upper[0]] = self._packed[units]
        return out


class Unread(NamedTuple):
    r"""The directions of a coefficient vector that no informative row sets.

    A combination :math:`a` reads them with the loadings :math:`a^\top R`, and its variance at
    equal cell variances is :math:`\lVert a^\top W\rVert^2`.  The error of a direction is a bias of
    unknown size, so any loading counts (:meth:`loads`).  The loadings are kept and not their
    squares: the terms of a shifted modifier cancel, and squared terms leave a rounding error that
    looks like a loading.

    Parameters
    ----------
    read : ndarray
        The ``(p, k)`` factor :math:`R`.
    whole : ndarray
        The ``(p, m)`` factor :math:`W`.
    rounding : float, default 0.0
        The error of a solve behind a row of ``read``, relative to the length of the row of
        ``whole``.
    """

    read: FloatArray
    whole: FloatArray
    rounding: float = 0.0

    def loads(self, coefficients: FloatArray) -> BoolArray:
        """Whether each ``(m, p)`` combination loads on a direction by more than rounding error."""
        size = np.abs(coefficients) @ np.linalg.norm(self.whole, axis=1)
        error = (_SLOPE_ERROR + min(self.rounding, _ROUNDING_CAP)) * size
        return np.asarray(np.any(np.abs(coefficients @ self.read) > error[:, None], axis=1))


def _rounding(size: int, condition: float) -> float:
    """The relative rounding error of a solve of ``size`` terms at a condition number."""
    return 2.0 * size * float(np.finfo(float).eps) * condition


class FormBlock(NamedTuple):
    r"""The working law of the unit totals that one set of solved equations gives.

    With true scores :math:`u_g \sim N(0, V_g)` in the block's own basis, the corrected total of
    unit :math:`g` is :math:`X_g (u_g - P_g \sum_h u_h)`.

    Parameters
    ----------
    units : ndarray
        The ``(m,)`` codes of the units.
    maps, variance, pull : ndarray
        The ``(m, p, r)`` maps :math:`X_g` and the ``(m, r, r)`` matrices :math:`V_g` and
        :math:`P_g`.
    """

    units: IntArray
    maps: FloatArray
    variance: FloatArray
    pull: FloatArray


class ReplicateForm:
    r"""The leverage correction and the degrees of freedom of a replicate variance (X336).

    With :math:`m_{gr}` the multiplier of sampling unit :math:`g` in replicate :math:`r` and
    :math:`L_{gr} = \sqrt{\text{scale}\cdot\text{rscale}_r}(m_{gr} - c_g)`, the linearized
    replicate variance of a curve with unit totals :math:`T_g` is
    :math:`n^{-2}\sum_{gh} A_{gh} T_g T_h`, where :math:`A = LL^\top`.  On independent true
    scores it has the expectation :math:`V_A = \sum_g A_{gg} V_g`, which is what the design reports
    without a fit.  On the corrected totals it has the expectation :math:`E_1`, and

    .. math::

        C = V_A^{1/2} (V_A^{-1/2} E_1 V_A^{-1/2})^{-1/2} V_A^{-1/2}
        \quad\text{gives}\quad C E_1 C^\top = V_A .

    This match holds before the shared weight in :func:`correct`. The final curve uses the
    actual row multipliers and is never matched again.

    The variance of a combination :math:`c` of the curve times :math:`C` is
    :math:`\operatorname{tr} S_c` with :math:`S_c = L^\top \Sigma_c L`, and
    :math:`\Sigma_c` the covariance of the units' totals.  Its degrees of freedom are
    :math:`(\operatorname{tr} S_c)^2 / \operatorname{tr} S_c^2`.

    Parameters
    ----------
    columns : ndarray
        The ``(G, R)`` matrix :math:`L`, or another with the same :math:`LL^\top`.
    blocks : sequence of FormBlock
        The law of the units' totals, a block for each piece and fold.  Two blocks are independent.
    working : UnitVariances
        The working variances of the units' true scores.
    """

    def __init__(
        self, columns: FloatArray, blocks: Sequence[FormBlock], working: UnitVariances
    ) -> None:
        self.columns = columns
        self.weight = np.asarray(np.sum(columns**2, axis=1), dtype=float)
        # Unit working variances, so that no rank decision reads the units of a coefficient.
        spread = np.sqrt(np.clip(np.diag(working.total()), 0.0, None))
        scale = np.where(spread > 0.0, spread, 1.0)
        scaled = [block._replace(maps=block.maps / scale[:, None]) for block in blocks]
        target = _symmetric(working.total(self.weight) / np.outer(scale, scale))
        values, vectors = np.linalg.eigh(target)
        kept = values > _OFF_RANGE * max(float(values[-1]), 0.0)
        half, white = (_power(values, vectors, kept, power) for power in (0.5, -0.5))
        shares, turned = np.linalg.eigh(_symmetric(white @ self._expected(scaled) @ white))
        seen = shares > _UNSEEN
        lift = _power(shares, turned, seen, -0.5) @ white
        change = half @ lift
        # A coefficient that shares no unit with another takes nothing from its curve.
        change[np.abs(change) < 1e-13] = 0.0
        #: The ``(p, p)`` matrix that the vector curve is multiplied by.
        self.change = np.asarray(change * scale[:, None] / scale, dtype=float)
        #: The ``(p, p)`` map of a combination to the basis where :math:`V_A` is the identity.
        self.whole = np.asarray(scale[:, None] * half, dtype=float)
        gone = self.whole @ (turned * ~seen)
        #: The part of :math:`V_A` in directions that the corrected totals do not show.
        self.unseen = np.asarray(gone @ gone.T, dtype=float)
        #: The blocks, with the maps of the corrected totals to that basis.
        self.blocks = tuple(block._replace(maps=lift @ block.maps) for block in scaled)

    def __eq__(self, other: object) -> bool:
        """Whether both hold the same numbers, which a replay of a fit compares."""
        if not isinstance(other, ReplicateForm):
            return NotImplemented
        mine, theirs = (
            (
                form.columns,
                form.change,
                form.whole,
                form.unseen,
                *(x for b in form.blocks for x in b),
            )
            for form in (self, other)
        )
        return len(mine) == len(theirs) and all(map(np.array_equal, mine, theirs))

    __hash__ = None  # type: ignore[assignment]

    def __getstate__(self) -> dict[str, Any]:
        """The state without :attr:`_pairs`, which a loaded record computes again."""
        return without_memos(type(self), self.__dict__)

    @staticmethod
    def factor(replicates: ReplicateWeights, codes: IntArray) -> FloatArray:
        r"""The matrix :math:`L` of a design, with as few columns as :math:`LL^\top` needs.

        A unit whose rows have different multipliers, as calibrated replicate weights give, takes
        their mean.

        Parameters
        ----------
        replicates : ReplicateWeights
            The design.
        codes : ndarray
            The ``(n,)`` contiguous codes of the sampling units.
        """
        count = int(codes.max()) + 1
        rows = np.flatnonzero(replicates.positive)
        rows = rows[np.argsort(codes[rows], kind="stable")]
        held, first, sizes = np.unique(codes[rows], return_index=True, return_counts=True)
        sums = np.add.reduceat(replicates.multipliers[rows], first, axis=0)
        mean = sums / sizes[:, None]
        live = replicates.rscales > 0.0
        centre = 1.0 if replicates.mse else mean[:, live].mean(axis=1, keepdims=True)
        out = np.zeros((count, mean.shape[1]))
        out[held] = (mean - centre) * np.sqrt(replicates.scale * replicates.rscales)
        if out.shape[1] > count:
            out = np.linalg.qr(out.T, mode="r").T
        return np.asarray(out, dtype=float)

    def _expected(self, blocks: Sequence[FormBlock]) -> FloatArray:
        """The expectation :math:`E_1` of the form on the corrected totals."""
        size = blocks[0].maps.shape[1] if blocks else 0
        out = np.zeros((size, size))
        for units, maps, variance, pull in blocks:
            columns = self.columns[units]
            spread = maps @ variance
            own = np.einsum("g,gpr,gqr->pq", self.weight[units], spread, maps, optimize=True)
            pulled = np.tensordot(columns, maps @ pull, axes=(0, 0))
            along = np.tensordot(columns, spread, axes=(0, 0))
            cross = np.tensordot(pulled, along, axes=([0, 2], [0, 2]))
            shared = np.tensordot(pulled @ variance.sum(axis=0), pulled, axes=([0, 2], [0, 2]))
            out += own - cross - cross.T + shared
        return out

    def _moments(self, combination: FloatArray, part: slice = slice(None)) -> FloatArray:
        """The columns ``part`` of :math:`S_c`, for a combination in the basis of :attr:`whole`."""
        width = self.columns.shape[1]
        out = np.zeros((width, len(range(*part.indices(width)))))
        for units, maps, variance, pull in self.blocks:
            columns = self.columns[units]
            read = np.einsum("p,gpr->gr", combination, maps)
            spread = np.einsum("grs,gs->gr", variance, read)
            along = columns.T @ spread
            pulled = columns.T @ np.einsum("gsr,gs->gr", pull, read)
            cross = pulled @ along[part].T + along @ pulled[part].T
            own = np.sum(read * spread, axis=1)
            out += (columns * own[:, None]).T @ columns[:, part] - cross
            out += pulled @ variance.sum(axis=0) @ pulled[part].T
        return out

    @cached_property
    def _pairs(self) -> tuple[FloatArray, FloatArray]:
        """The traces, and the inner products, of the matrices of each pair of directions.

        :math:`S_c` is quadratic in the combination, so these numbers give the degrees of freedom of
        any one.  The matrices are read a few columns at a time.
        """
        size, width = self.whole.shape[1], self.columns.shape[1]
        first, second = np.triu_indices(size)
        unit = np.eye(size)
        traces, gram = np.zeros(first.size), np.zeros((first.size, first.size))
        for part in _tiles(width, first.size * width):
            own = [self._moments(row, part) for row in unit]
            table = np.stack(
                [
                    own[i] if i == j else self._moments(unit[i] + unit[j], part) - own[i] - own[j]
                    for i, j in zip(first.tolist(), second.tolist(), strict=True)
                ]
            )
            traces += np.trace(table, offset=-part.start, axis1=1, axis2=2)
            flat = table.reshape(first.size, -1)
            gram += flat @ flat.T
        return traces, gram

    def dfs(self, coefficients: FloatArray, working: UnitVariances) -> FloatArray:
        """The degrees of freedom of each combination.

        They are 0 where the design gives the combination no variance
        (:data:`_NO_DESIGN_VARIANCE`) or its corrected totals do not show it (:data:`_UNSEEN`), and
        ``inf`` where it has no working variance either.

        Parameters
        ----------
        coefficients : ndarray
            ``(m, p)``: a combination of the coefficients in each row.
        working : UnitVariances
            The working variances of the units' true scores.

        Returns
        -------
        ndarray
            ``(m,)`` degrees of freedom.
        """
        a = np.atleast_2d(np.asarray(coefficients, dtype=float))
        out = np.full(a.shape[0], math.inf)
        whole, shown = np.zeros(a.shape[0]), np.zeros(a.shape[0])
        for at in _tiles(a.shape[0], working.count):
            # Each unit's own variance is read before the sum.  A matrix summed first leaves a
            # rounding error in a combination whose large terms cancel.
            held = working.quadratic(a[at])
            whole[at], shown[at] = held.sum(axis=0), self.weight @ held
        none = shown <= _NO_DESIGN_VARIANCE * float(self.weight.max(initial=0.0)) * whole
        out[none & (whole > 0.0)] = 0.0
        read = np.flatnonzero(~none)
        if not read.size:
            return out
        turned = a[read] @ self.whole
        turned /= np.linalg.norm(turned, axis=1, keepdims=True)
        first, second = np.triu_indices(a.shape[1])
        if read.size <= first.size and "_pairs" not in self.__dict__:
            found = [self._moments(row) for row in turned]
            traces = np.array([np.trace(s) for s in found])
            squares = np.array([np.sum(s**2) for s in found])
        else:
            of_pairs, gram = self._pairs
            products = turned[:, first] * turned[:, second]
            traces = products @ of_pairs
            squares = np.sum((products @ gram) * products, axis=1)
        # The trace is the share of the design's variance that the corrected totals show.
        shows = traces > _UNSEEN
        out[read] = np.where(shows, traces**2 / np.where(shows, squares, 1.0), 0.0)
        return out

    def unseen_shares(self, coefficients: FloatArray, working: UnitVariances) -> FloatArray:
        """The share of each combination's variance under the design that the totals do not show.

        It holds :attr:`unseen`, and the part of the variance that is outside :attr:`whole`: a
        direction below :data:`_OFF_RANGE` can be all that is left of a combination whose large
        terms cancel, such as the paired row of two scores that nearly agree.
        """
        a = np.atleast_2d(np.asarray(coefficients, dtype=float))
        total = np.concatenate(
            [self.weight @ working.quadratic(a[at]) for at in _tiles(a.shape[0], working.count)]
        )
        held = np.einsum("mp,pq,mq->m", a, self.unseen, a)
        held += np.clip(total - np.sum((a @ self.whole) ** 2, axis=1), 0.0, None)
        return np.asarray(np.divide(held, total, out=np.zeros_like(held), where=total > 0.0))


def _tiles(rows: int, width: int) -> Iterator[slice]:
    """Slices of ``rows`` rows whose arrays of ``width`` columns fit in a tile."""
    step = max(1, node_arms.TILE_BYTES // (8 * max(width, 1)))
    for start in range(0, rows, step):
        yield slice(start, start + step)


@dataclass(frozen=True)
class DecidingDesign:
    """What sizes the reference of each coefficient of one split, and of their combinations.

    Parameters
    ----------
    units : UnitVariances
        The working variances of the rows, or of the clusters of a clustered fit.
    rows : UnitVariances
        The working variances of the rows.  The same object as ``units`` on independent rows.
    lost : tuple of ndarray, default ()
        ``(p, p)`` quadratic forms of the working variance in directions that one unit alone
        sets.
    unread : tuple of Unread, default ()
        For each piece whose equations no row sets in some direction, what a combination reads
        there.  :func:`empty_cells` adds the cells of a projection that no row of an arm is in, and
        :func:`constant_cells` the cells of a longitudinal working model whose outcomes are all
        equal.
    cross_fitted : bool, default True
        Whether the outcome regression is out of fold, which sets the floor of the row count.
    form : ReplicateForm or None, default None
        On a replicate-weight design, the law of its variance, which then gives the degrees of
        freedom.
    linearized : ndarray or None, default None
        On a fit whose estimates keep the first-order curve because it refits every replicate, the
        ``(p, p)`` linearized replicate covariance of the corrected curves.
    outcomes : tuple of OutcomeRows, default ()
        The rows that show each node their outcome, which :meth:`silent_shares` reads.  Empty
        where no two rows of a node share an outcome value.
    variance : ndarray or None, default None
        With ``outcomes``, the ``(p, p)`` covariance that the corrected curves report: over rows,
        over clusters with their centring mass, or the replicate covariance.  A fit whose variance
        reads refitted estimates has it only later, so this linearized form stands in for it.
    """

    units: UnitVariances = field(repr=False)
    rows: UnitVariances = field(repr=False)
    lost: tuple[FloatArray, ...] = field(default=(), repr=False)
    unread: tuple[Unread, ...] = field(default=(), repr=False)
    cross_fitted: bool = True
    form: ReplicateForm | None = field(default=None, repr=False, compare=False)
    linearized: FloatArray | None = field(default=None, repr=False, compare=False)
    outcomes: tuple[OutcomeRows, ...] = field(default=(), repr=False, compare=False)
    variance: FloatArray | None = field(default=None, repr=False, compare=False)

    @property
    def row_floor(self) -> float:
        """The row count below which an estimate is labelled sparse.

        A coefficient's covariate is one contrast column that pools the arms, as an ATT's does,
        so a cross-fitted fit reads the ATT's floor. In sample the outcome regression also
        absorbs the thin rows, so every estimate that few rows decide is labelled.
        """
        return ATT_ARM_FLOOR if self.cross_fitted else float(FEW_CLUSTER_THRESHOLD)

    def sparse(self, coefficients: FloatArray) -> BoolArray:
        """Whether each combination's :meth:`row_counts` is under :attr:`row_floor`.

        The in-sample count is rounded, as the switch to a t reference is.
        """
        counts = self.row_counts(coefficients)
        if self.cross_fitted:
            return np.asarray(counts < self.row_floor, dtype=bool)
        rounded = np.array([rounded_clusters(count) for count in counts])
        return np.asarray((rounded >= 0) & (rounded < self.row_floor), dtype=bool)

    def deciding_dfs(self, coefficients: FloatArray) -> FloatArray:
        """The degrees of freedom of the units that decide each combination.

        They are :func:`~cleverly.inference.cluster.deciding_clusters_df`, or
        :meth:`ReplicateForm.dfs` on a replicate-weight design.

        Parameters
        ----------
        coefficients : ndarray
            ``(m, p)``: a combination of the coefficients in each row.

        Returns
        -------
        ndarray
            ``(m,)`` degrees of freedom.
        """
        if self.form is not None:
            return self.form.dfs(coefficients, self.units)
        return _dfs(self.units, coefficients)

    def row_counts(self, coefficients: FloatArray) -> FloatArray:
        """One plus the same degrees of freedom with rows as the units, on a clustered fit too."""
        return _dfs(self.rows, coefficients) + 1.0

    def unestimable_shares(self, coefficients: FloatArray) -> FloatArray:
        """The share of each combination's variance that its data cannot show.

        It is the working variance in directions that one unit alone sets, whose fitted score is 0
        there whatever its outcome is.  Under a replicate-weight design it is also the design's
        variance in directions that the form does not show.  It is 1 for a combination that reads
        a direction which no informative row sets (:attr:`unread`): the error there is a bias of
        unknown size, and a share of the variance does not bound it.
        """
        a = np.atleast_2d(np.asarray(coefficients, dtype=float))
        out = np.zeros(a.shape[0])
        if self.lost:
            total = self.units.quadratic(a).sum(axis=0)
            safe = np.where(total > 0.0, total, 1.0)
            for form in self.lost:
                out = np.maximum(out, np.einsum("mp,pq,mq->m", a, form, a) / safe)
        if self.form is not None:
            out = np.maximum(out, self.form.unseen_shares(a, self.units))
        for entry in self.unread:
            out = np.where(entry.loads(a), 1.0, out)
        return np.asarray(out, dtype=float)

    def silent_shares(self, coefficients: FloatArray) -> FloatArray:
        r"""The share of each combination's variance that rows of one outcome value may leave out.

        It is :math:`\hat V^s / (\hat V^s + \hat V)`, with :math:`\hat V` the reported variance
        (:attr:`variance`) and :math:`\hat V^s` the bound of
        :func:`~cleverly.inference._silent_outcomes.silent_variances`.
        """
        a = np.atleast_2d(np.asarray(coefficients, dtype=float))
        if not self.outcomes or self.variance is None:
            return np.zeros(a.shape[0])
        missing = silent_variances(self.outcomes, a) / self.rows.count**2
        total = missing + np.maximum(np.einsum("mp,pq,mq->m", a, self.variance, a), 0.0)
        return np.asarray(missing / np.where(total > 0.0, total, 1.0), dtype=float)

    def withheld(self, coefficients: FloatArray, silent: FloatArray) -> BoolArray:
        """Whether the data cannot show each combination's variance.

        More than :data:`UNESTIMABLE_SHARE` of it lies where the fitted score is 0 by
        construction, or more than :data:`~cleverly.inference._silent_outcomes.WITHHELD_SHARE`
        may lie in rows whose outcome never varies.

        Parameters
        ----------
        coefficients : ndarray
            ``(m, p)``: a combination of the coefficients in each row.
        silent : ndarray
            Their :meth:`silent_shares`.
        """
        gone = self.unestimable_shares(coefficients) > UNESTIMABLE_SHARE
        return np.asarray(gone | (silent > WITHHELD_SHARE), dtype=bool)


@dataclass(frozen=True)
class DecidingCombination:
    """One linear combination of the coefficients of one :class:`DecidingDesign`.

    A coefficient carries its own, and a contrast carries the combination its gradient gives, so
    a derived estimate reads the units that decide *it* and not the fewest of its inputs.

    Parameters
    ----------
    design : DecidingDesign
        The split's record.
    coefficients : ndarray
        The ``(p,)`` combination.
    """

    design: DecidingDesign = field(repr=False)
    coefficients: FloatArray

    def __getstate__(self) -> dict[str, Any]:
        """The state without its memos, which a loaded record computes again."""
        return without_memos(type(self), self.__dict__)

    @cached_property
    def deciding_df(self) -> float:
        """The degrees of freedom of the units that decide it, and 0 when it is not estimable.

        It is not when :meth:`DecidingDesign.withheld` says that the data cannot show its
        variance.
        """
        silent = np.array([self.silent_share])
        if bool(self.design.withheld(self.coefficients, silent)[0]):
            return 0.0
        return float(self.design.deciding_dfs(self.coefficients)[0])

    @cached_property
    def extrapolates(self) -> bool:
        """Whether it reads a direction that no informative row sets.

        That is an entry of :attr:`DecidingDesign.unread`.  Its value there is the model's and
        not the data's.
        """
        a = self.coefficients[None, :]
        return any(bool(entry.loads(a)[0]) for entry in self.design.unread)

    @cached_property
    def row_count(self) -> float:
        """The number of rows that decide it, on a clustered fit too."""
        return float(self.design.row_counts(self.coefficients)[0])

    @cached_property
    def sparse(self) -> bool:
        """Whether :attr:`row_count` is under the floor (:meth:`DecidingDesign.sparse`)."""
        return bool(self.design.sparse(self.coefficients)[0])

    @cached_property
    def silent_share(self) -> float:
        """The share of its variance that rows of one outcome value may leave out."""
        return float(self.design.silent_shares(self.coefficients)[0])

    @property
    def silent(self) -> bool:
        """Whether rows of one outcome value withhold it."""
        return self.silent_share > WITHHELD_SHARE

    @property
    def silent_label(self) -> bool:
        """Whether such rows label it and withhold nothing."""
        return LABELLED_SHARE < self.silent_share <= WITHHELD_SHARE


def combine(
    parts: Sequence[tuple[float, DecidingCombination | None]],
) -> DecidingCombination | None:
    """The combination of several, or ``None`` when they do not share one design.

    Parameters
    ----------
    parts : sequence of (float, DecidingCombination or None)
        The slope of each input and what it carries.  An input with slope 0 is not read.
    """
    read = [(slope, part) for slope, part in parts if slope != 0.0]
    if not read:
        return None
    first = read[0][1]
    if first is None:
        return None
    total = np.zeros_like(first.coefficients)
    for slope, part in read:
        if part is None or part.design is not first.design:
            return None
        total = total + slope * part.coefficients
    return DecidingCombination(first.design, total)


def sparse_rows_note(parts: Sequence[DecidingCombination]) -> str | None:
    """Why the rows behind an estimate make it experimental, or ``None`` when they do not.

    Few rows decide it, or a small part of its variance may lie in rows whose outcome never
    varies.  Each has its own sentence, and only the first names a row count.

    Parameters
    ----------
    parts : sequence of DecidingCombination
        What decides the estimate, one record a split.  The smallest count is read.
    """
    notes = []
    sparse = [part for part in parts if part.sparse]
    if sparse:
        fewest = min(sparse, key=lambda part: part.row_count)
        held, floor = distinct_texts(fewest.row_count, fewest.design.row_floor, spec=".0f")
        notes.append(f"{SPARSE_ROWS_REASON} About {held} rows decide it (floor {floor}).")
    if any(part.silent_label for part in parts):
        notes.append(CONSTANT_OUTCOME_REASON)
    return " ".join(notes) or None


def _dfs(units: UnitVariances, coefficients: FloatArray) -> FloatArray:
    a = np.atleast_2d(np.asarray(coefficients, dtype=float))
    out = [
        deciding_clusters_df(column)
        for at in _tiles(a.shape[0], units.count)
        for column in units.quadratic(a[at]).T
    ]
    return np.asarray(out, dtype=float)


def combination_df(design: FloatArray, matrix: FloatArray, cluster: IntArray) -> float:
    r"""The degrees of freedom of the units that decide one curve :math:`H_i^\top x_i`.

    The working variance of unit :math:`g` is :math:`\sum_{i \in g} H_i^\top \Sigma H_i`.

    Parameters
    ----------
    design : ndarray
        The ``(n, R)`` rows :math:`H_i`.
    matrix : ndarray
        The ``(R, R)`` covariance :math:`\Sigma` of :math:`x_i`, one for all rows.
    cluster : ndarray
        The ``(n,)`` dense cluster codes.

    Returns
    -------
    float
        :meth:`DecidingDesign.deciding_dfs` of the curve.
    """
    units = UnitVariances(int(cluster.max()) + 1, 1)
    covariance = PooledCovariance(matrix)
    for rows, starts, codes in _unit_blocks(
        cluster.size, cluster, _block_rows(design.shape[1], 1, 1)
    ):
        factors = covariance.root(rows, design[rows][:, :, None])
        squares = np.sum(factors**2, axis=(1, 2))
        units.add(codes, np.add.reduceat(squares, starts)[:, None, None])
    return float(DecidingDesign(units, units).deciding_dfs(np.ones((1, 1)))[0])


@dataclass(frozen=True)
class PointLeverage:
    """How a point fit solved its fluctuation, which the pull of its residual reads.

    Parameters
    ----------
    binary : bool
        Whether the outcome is binary, so that its residual has the model variance.
    linear : bool
        Whether the fluctuation is the linear one, whose mean moves by its covariate alone.
    target_weights : bool
        Whether it was fitted along the sign of its covariate, with the size in the weights.
    cluster : ndarray or None, default None
        The ``(n,)`` cluster labels.
    centring : ndarray or None, default None
        The centring mass the clustered variance reads.
    block : ndarray or None, default None
        The ``(n,)`` codes of the folds or strata the fluctuation was solved within.
    stratum : ndarray or None, default None
        The ``(n,)`` codes of the strata alone, in which :func:`empty_cells` looks.
    cross_fitted : bool, default True
        Whether the outcome regression is out of fold (:attr:`DecidingDesign.cross_fitted`).
    replicates : ReplicateWeights or None, default None
        The replicate-weight design, whose variance form the correction is matched to.
    keeps_curve : bool, default False
        Whether the variance reads refitted estimates, which hold the leverage already.  The
        estimates then keep the first-order curve and take only what decides them.
    """

    binary: bool
    linear: bool
    target_weights: bool
    cluster: IntArray | None = None
    centring: FloatArray | None = None
    block: IntArray | None = None
    stratum: IntArray | None = None
    cross_fitted: bool = True
    replicates: ReplicateWeights | None = None
    keeps_curve: bool = False

    def subset(self, rows: IntArray) -> PointLeverage:
        """This record on the rows of one stratum, which solved its own equations."""
        block = None
        if self.block is not None:
            # Coded again from 0: a block with no row here solved nothing for these rows.
            block = np.unique(self.block[rows], return_inverse=True)[1].reshape(-1)
        return replace(
            self,
            cluster=None if self.cluster is None else self.cluster[rows],
            centring=None if self.centring is None else self.centring[rows],
            block=block,
            stratum=None,
            replicates=None if self.replicates is None else self.replicates.subset(rows),
        )

    def fluctuation(
        self,
        covariate: FloatArray,
        weights: FloatArray,
        targeted: FloatArray,
        residual: FloatArray,
        observed: BoolArray | None,
        *,
        loading: FloatArray,
        metric: FloatArray,
        solves: bool = True,
    ) -> ScorePiece:
        """The piece of the outcome residual.

        Parameters
        ----------
        covariate : ndarray
            The ``(n, q)`` clever covariate at the received treatment.
        weights : ndarray
            The ``(n,)`` observation weights.
        targeted : ndarray
            The ``(n,)`` fitted mean on the scaled outcome.
        residual : ndarray
            The ``(n,)`` residual on the outcome's own scale, 0 where the outcome is missing.
        observed : ndarray or None
            The outcome-observation mask.
        loading, metric, solves
            As in :class:`ScorePiece`.
        """
        mean = np.asarray(targeted, dtype=float).reshape(-1)
        seen = np.ones(mean.size) if observed is None else np.asarray(observed, dtype=float)
        score = np.asarray(weights, dtype=float).reshape(-1) * seen
        variance = np.clip(mean * (1.0 - mean), 1e-12, None)
        pull = np.ones(mean.size) if self.linear else variance
        size = np.abs(covariate).sum(axis=1)
        if self.target_weights:
            pull = np.divide(pull, size, out=np.zeros_like(size), where=size > 0.0)
        spread = np.sqrt(variance)[:, None] if self.binary else None
        r = np.asarray(residual, dtype=float).reshape(-1, 1)
        active = ((size > 0.0) & (score > 0.0)).astype(float)[:, None]
        return ScorePiece(
            covariate[:, None, :],
            score[:, None],
            pull[:, None],
            r,
            pooled_covariance(r, active, score, spread=spread, unit=self.binary),
            loading,
            metric=metric,
            fold=self.block,
            solves=solves,
        )


def working_model_piece(
    design: FloatArray,
    projection_weights: FloatArray,
    weights: FloatArray,
    slope: Callable[[IntArray], FloatArray],
    residual: RowArray,
    *,
    causes: int = 1,
    block: int = 65536,
) -> ScorePiece:
    r"""The projection residual of a working model over arms, regimens or doses.

    Parameters
    ----------
    design : ndarray
        The ``(n, C, p)`` design :math:`\varphi`.
    projection_weights : ndarray
        The ``(n, C)`` weights :math:`h` of the projection.
    weights : ndarray
        The ``(n,)`` observation weights.
    slope : callable
        :math:`dm/d\eta` on a block of rows.
    residual : ndarray or callable
        The ``(n, C)`` targeted means less the fitted ones, on the outcome's own scale.
    causes : int, default 1
        The competing causes, which share the design.  Their projections are one piece, because
        their residuals are functions of the same covariates and correlate.  ``slope`` and
        ``residual`` then hold ``J C`` columns, cause by cause, and the piece ``J p`` terms.
    block : int, default 65536
        The rows read at once for the working covariance.
    """

    def score(rows: IntArray) -> FloatArray:
        own = weights[rows, None] * projection_weights[rows]
        return np.asarray(np.tile(own, (1, causes)) if causes > 1 else own, dtype=float)

    def by_cause(rows: IntArray) -> FloatArray:
        out = np.zeros((rows.size, causes, cells, causes, terms))
        for cause in range(causes):
            out[:, cause, :, cause] = design[rows]
        return out.reshape(rows.size, causes * cells, causes * terms)

    cells, terms = design.shape[1:]
    return ScorePiece(
        by_cause if causes > 1 else design,
        score,
        lambda rows: np.broadcast_to(
            np.asarray(slope(rows), dtype=float), (rows.size, causes * cells)
        ),
        residual,
        pooled_covariance(
            residual, lambda rows: (score(rows) > 0.0).astype(float), weights, block=block
        ),
        np.eye(causes * terms),
        rows=np.arange(weights.size),
    )


def correct_working_model(
    pieces: Sequence[ScorePiece],
    jacobian: FloatArray,
    data: Any,
    *,
    fixed: FloatArray | None = None,
    unread: tuple[Unread, ...] = (),
    outcomes: Sequence[OutcomeRows] = (),
    cross_fitted: bool,
) -> Corrected:
    """:func:`correct` on the rows, clusters and weights of a longitudinal container.

    Parameters
    ----------
    pieces, jacobian, fixed, unread, outcomes, cross_fitted
        As in :func:`correct`.
    data : LongitudinalData
        The fitted container.
    """
    return correct(
        pieces,
        jacobian,
        data.n,
        cluster=data.cluster,
        centring=np.asarray(data.weights, dtype=float) if data.is_weighted else None,
        fixed=fixed,
        unread=unread,
        outcomes=outcomes,
        cross_fitted=cross_fitted,
        replicates=data.replicates,
    )


@dataclass(frozen=True)
class Corrected:
    """The corrected curve of a coefficient vector, and what sizes its references.

    Parameters
    ----------
    curve : ndarray
        The ``(n, p)`` corrected influence curve.
    design : DecidingDesign
        The working variances of its units.
    rows : ndarray or None
        Coefficients of the reported rows in the design's coordinates, or None for the identity.
    design_curve : ndarray or None
        Before a refit, the corrected curve in the original coordinates if the rows were mapped.
    """

    curve: FloatArray
    design: DecidingDesign
    rows: FloatArray | None = None
    design_curve: FloatArray | None = field(default=None, repr=False, compare=False)

    def mapped(self, rows: FloatArray) -> Corrected:
        """Express the curves and deciding combinations in the requested coordinates.

        Parameters
        ----------
        rows : ndarray
            One linear combination of the current coefficients per output row.

        Returns
        -------
        Corrected
            The mapped curve and coefficient rows on the original deciding design.
        """
        return replace(
            self,
            curve=self.curve @ rows.T,
            rows=rows if self.rows is None else rows @ self.rows,
            design_curve=self.curve if self.rows is None else self.design_curve,
        )

    def keeping(self, first_order: FloatArray, replicates: ReplicateWeights | None) -> Corrected:
        """The record of a fit whose variance reads refitted estimates.

        A refit holds the leverage, so the estimates keep the first-order curve and take only what
        decides them.  Under a replicate-weight design the record also holds the linearized
        covariance of the corrected curves (:attr:`DecidingDesign.linearized`).

        Parameters
        ----------
        first_order : ndarray
            The ``(n, p)`` curve without the correction.
        replicates : ReplicateWeights or None
            The design.
        """
        design = self.design
        if replicates is not None:
            from .replicate import replicate_covariance

            # The deciding combination applies the row map when reading this covariance.
            curve = self.curve if self.design_curve is None else self.design_curve
            design = replace(design, linearized=replicate_covariance(curve, replicates))
        return replace(self, curve=first_order, design=design, design_curve=None)

    def coefficient(self, column: int, first_order: FloatArray) -> dict[str, Any]:
        """What the estimate of one coefficient records beside its corrected curve.

        The correction adds to a curve's mean, which joins the score offset, so the score of the
        estimate is still the equation the fit solved.

        Parameters
        ----------
        column : int
            The coefficient's position.
        first_order : ndarray
            The ``(n,)`` curve without the correction.
        """
        unit = np.eye(self.curve.shape[1])[column] if self.rows is None else self.rows[column]
        return {
            "deciding": (DecidingCombination(self.design, unit),),
            "score_offset": float(np.mean(self.curve[:, column]) - np.mean(first_order)),
        }


@dataclass(frozen=True)
class _Solved:
    """The solved equations of one piece in one fold, in the basis where the pull is the identity.

    ``white`` takes a score to that basis, ``back`` takes it back, and ``total`` is the summed
    working variance there.
    """

    white: FloatArray
    back: FloatArray
    total: FloatArray


def _root(matrix: FloatArray) -> FloatArray:
    """A factor :math:`F` with :math:`F F^\\top` a positive semidefinite matrix."""
    values, vectors = np.linalg.eigh(_symmetric(matrix))
    return np.asarray(vectors * np.sqrt(np.clip(values, 0.0, None)), dtype=float)


def _symmetric(matrix: FloatArray) -> FloatArray:
    return np.asarray((matrix + np.swapaxes(matrix, -1, -2)) / 2.0, dtype=float)


def _power(values: FloatArray, vectors: FloatArray, keep: BoolArray, exponent: float) -> FloatArray:
    powered = np.where(keep, np.where(keep, values, 1.0) ** exponent, 0.0)
    return np.asarray((vectors * powered[..., None, :]) @ np.swapaxes(vectors, -1, -2), dtype=float)


def _piece_block(
    piece: ScorePiece, rows: IntArray
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """The scores, the variance factors, the pull and the design of a block of a piece's rows."""
    design = _take(piece.design, rows)
    factor = _take(piece.score, rows)
    scored = design * factor[:, :, None]
    score = np.einsum("irq,ir->iq", scored, _take(piece.residual, rows))
    if piece.offset is not None:
        score = score + piece.offset[rows]
    root = piece.covariance.root(rows, scored)
    if piece.pull is None:
        # U = w X and D = Sigma X, so U'D is X' Sigma X times the row's one factor.
        plain = piece.covariance.root(rows, design)
        pull = (np.swapaxes(plain, 1, 2) @ plain) * factor[:, 0][:, None, None]
    else:
        pull = np.swapaxes(scored * _take(piece.pull, rows)[:, :, None], 1, 2) @ design
    return score, root, np.asarray(pull, dtype=float), design


def _shape(piece: ScorePiece) -> tuple[int, int, int]:
    """The rows, residuals and terms of a piece."""
    residual_count = _take(piece.score, np.zeros(1, dtype=np.int64)).shape[1]
    design = _take(piece.design, np.zeros(1, dtype=np.int64))
    if piece.rows is not None:
        n = int(piece.rows.size)
    elif not callable(piece.design):
        n = int(piece.design.shape[0])
    elif not callable(piece.score):
        n = int(piece.score.shape[0])
    else:
        raise ValueError("a piece needs its row numbers or one array over its rows")
    return n, max(residual_count, design.shape[1]), design.shape[2]


def _block_rows(residuals: int, terms: int, size: int) -> int:
    """The rows whose per-row matrices fit in a quarter of a tile (``node_arms.TILE_BYTES``).

    The pieces and the fit's curves are live beside a block, so a whole tile would set the peak
    of a fit with fewer than about 100,000 rows.  One cluster larger than that is a block of its
    own.
    """
    held = 5 * residuals * terms + 6 * terms**2 + residuals * size + size**2
    return max(1, node_arms.TILE_BYTES // (4 * 8 * held))


def _solve(
    pull: FloatArray,
    variance: FloatArray,
    metric: FloatArray,
    count: int,
    triangle: Callable[[], FloatArray],
) -> tuple[_Solved, FloatArray, float]:
    """The basis of one set of equations, the directions no row sets, and their rounding error.

    The second value holds the directions as columns, orthonormal in ``metric``.  It has no
    column where the equations have full rank.  The sums over ``count`` rows in ``pull`` cannot tell
    a direction without a row when the terms are nearly collinear, as those of a modifier far from
    0 are.  So a direction that looks weak in them is read from ``triangle``, the triangular factor
    of the scored rows themselves.
    """
    pull = _symmetric(pull)
    size = pull.shape[0]
    # Each term is taken to unit length first, so its units do not decide what is kept.
    length = np.sqrt(np.clip(np.diag(metric), 0.0, None))
    length = np.where(length > 0.0, length, 1.0)
    values, vectors = np.linalg.eigh(_symmetric(metric) / np.outer(length, length))
    keep = values > ZERO_VARIANCE * max(float(values[-1]), 0.0)
    # In the basis where the metric is the identity, a direction with no pull is one that no
    # scored row reads, whatever the terms' scales are.
    basis = vectors[:, keep] / np.sqrt(values[keep]) / length[:, None]
    inner = _symmetric(basis.T @ pull @ basis)
    strength, turned = np.linalg.eigh(inner)
    top = max(float(strength[-1]), 0.0) if strength.size else 0.0
    rounding = _rounding(size, float(values[-1] / values[keep][0])) if keep.any() else 0.0
    empty = np.zeros((size, 0))
    if strength.size and strength[0] <= max(ZERO_VARIANCE, count * rounding) * top:
        _, singular, right = np.linalg.svd(triangle() / length)
        rank = int(np.sum(singular > _NO_ROW * singular[0]))
        directions = right[rank:].T / length[:, None]
        # A direction without length in the metric moves no coefficient.
        inside, sizes, mix = np.linalg.svd(basis.T @ metric @ directions)
        held = int(np.sum(sizes > math.sqrt(ZERO_VARIANCE * float(values[-1]))))
        empty = directions @ (mix[:held].T / sizes[:held])
        others = inside[:, held:]
        strength, turned = np.linalg.eigh(_symmetric(others.T @ inner @ others))
        turned = others @ turned
    read = strength > ZERO_VARIANCE * top
    if int(read.sum()) == size:
        back = np.linalg.cholesky(pull)
        white = np.linalg.inv(back)
    else:
        white = (basis @ (turned[:, read] / np.sqrt(strength[read]))).T
        back = pull @ white.T
    solved = _Solved(white, back, _symmetric(white @ variance @ white.T))
    unread = np.hstack([empty, basis @ turned[:, ~read]])
    return solved, np.asarray(unread, dtype=float), rounding


def _scored_triangle(piece: ScorePiece, fold: int, step: int) -> FloatArray:
    """The triangular factor of the designs of the rows that one fold of a piece scores.

    It has the singular values of those rows without the rounding error of a sum of their squares.
    """
    n, _, terms = _shape(piece)
    out = np.zeros((terms, terms))
    for start in range(0, n, step):
        rows = np.arange(start, min(start + step, n))
        if piece.fold is not None:
            rows = rows[piece.fold[rows] == fold]
        scored = _take(piece.design, rows)[_take(piece.score, rows) != 0.0]
        out = np.linalg.qr(np.vstack([out, scored]), mode="r")
    return np.asarray(out, dtype=float)


def _totals(
    piece: ScorePiece, size: int
) -> tuple[list[_Solved], list[tuple[FloatArray, float]], FloatArray]:
    """Solve a piece's equations in each fold.

    Returns the solved equations by fold, the unread directions by fold, and the metric.
    """
    n, residuals, terms = _shape(piece)
    folds = 1 if piece.fold is None else int(piece.fold.max()) + 1
    pull = np.zeros((folds, terms, terms))
    variance = np.zeros((folds, terms, terms))
    metric = np.zeros((terms, terms))
    step = _block_rows(residuals, terms, size)
    for start in range(0, n, step):
        rows = np.arange(start, min(start + step, n))
        _, root, own, design = _piece_block(piece, rows)
        spread = np.swapaxes(root, 1, 2) @ root
        code = np.zeros(rows.size, dtype=np.int64) if piece.fold is None else piece.fold[rows]
        for fold in np.unique(code).tolist():
            chosen = code == fold
            pull[fold] += own[chosen].sum(axis=0)
            variance[fold] += spread[chosen].sum(axis=0)
        if piece.metric is None:
            flat = design.reshape(-1, terms)
            metric += flat.T @ flat
    if piece.metric is not None:
        metric = np.asarray(piece.metric, dtype=float)
    solved, unread = [], []
    for fold in range(folds):
        one, missing, rounding = _solve(
            pull[fold], variance[fold], metric, n, partial(_scored_triangle, piece, fold, step)
        )
        solved.append(one)
        unread.append((missing, rounding))
    return solved, unread, metric


def _unit_blocks(
    n: int, cluster: IntArray | None, step: int
) -> Iterator[tuple[IntArray, IntArray, IntArray]]:
    """Blocks of whole units: the row numbers, the first row of each unit, and its code."""
    if cluster is None:
        for start in range(0, n, step):
            rows = np.arange(start, min(start + step, n))
            yield rows, np.arange(rows.size), rows
        return
    order = np.argsort(cluster, kind="stable")
    codes, first = np.unique(cluster[order], return_index=True)
    ends = np.append(first[1:], n)
    begin = 0
    while begin < codes.size:
        stop = int(np.searchsorted(ends, first[begin] + step, side="right"))
        stop = max(stop, begin + 1)
        yield (
            order[first[begin] : ends[stop - 1]],
            first[begin:stop] - first[begin],
            codes[begin:stop],
        )
        begin = stop


def _unit_roots(
    variance: FloatArray, pull: FloatArray, total: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    r"""The corrections :math:`A_g` of a batch of units in the basis where the pull is the identity.

    Returns ``(units, r, r)`` matrices, the summed variance of the directions each unit alone
    sets, and the summed variance that dropping them takes from the corrected scores.
    """
    cross = pull @ variance
    fitted = _symmetric(
        variance - cross - np.swapaxes(cross, 1, 2) + pull @ total @ np.swapaxes(pull, 1, 2)
    )
    top = np.linalg.eigvalsh(variance)[:, -1:]
    values, vectors = np.linalg.eigh(fitted)
    keep = values > ZERO_VARIANCE * np.maximum(top, np.finfo(float).tiny)
    half = _power(values, vectors, keep, 0.5)
    inverse = _power(values, vectors, keep, -0.5)
    inner = _symmetric(inverse @ variance @ inverse)
    inner_values, inner_vectors = np.linalg.eigh(inner)
    root = half @ _power(inner_values, inner_vectors, inner_values > 0.0, 0.5) @ inverse
    own = np.zeros_like(total)
    taken = np.zeros_like(total)
    # A unit with no variance at all, such as one of weight zero, loses nothing.
    dropped = np.flatnonzero(np.any(~keep, axis=1) & (top[:, 0] > 0.0))
    if dropped.size:
        basis = vectors[dropped]
        out = (basis * (~keep[dropped])[:, None, :]) @ np.swapaxes(basis, 1, 2)
        kept = np.eye(total.shape[0]) - out
        shown = variance[dropped]
        own = np.sum(out @ shown @ out, axis=0)
        taken = np.sum(shown - kept @ shown @ kept, axis=0)
    return root, own, taken


def _centring_factor(cluster: IntArray, centring: FloatArray | None) -> FloatArray:
    r"""The factor :math:`(1 - s_g)\sqrt{m / (m - 1)}` of each row's cluster.

    The clustered variance divides the sum of cluster :math:`g` by one minus its share
    :math:`s_g` of the centring mass.  The corrected curve already holds the cluster's whole
    leverage, so this factor cancels the divisor.  :math:`m` counts the clusters with any mass.
    """
    shares = _centring_shares(cluster, centring, int(cluster.max()) + 1)
    count = int(np.count_nonzero(shares > 0.0))
    scale = math.sqrt(count / (count - 1)) if count > 1 else 1.0
    return np.asarray(((1.0 - shares) * scale)[cluster], dtype=float)


def _row_ranks(pieces: Sequence[ScorePiece], fixed: FloatArray | None) -> int:
    return sum(_shape(piece)[1] for piece in pieces) + (0 if fixed is None else 1)


def correct(
    pieces: Sequence[ScorePiece],
    jacobian: FloatArray,
    n: int,
    *,
    cluster: IntArray | None = None,
    centring: FloatArray | None = None,
    fixed: FloatArray | None = None,
    unread: tuple[Unread, ...] = (),
    outcomes: Sequence[OutcomeRows] = (),
    cross_fitted: bool = True,
    replicates: ReplicateWeights | None = None,
) -> Corrected:
    """The corrected influence curve of a coefficient vector, and its deciding units.

    After the linear correction, mix the entire system toward a scaled first-order
    curve if any contrast exceeds the benchmark by more than its working variance.
    The estimating equation stays fixed. Silent shares read the resulting covariance.

    Parameters
    ----------
    pieces : sequence of ScorePiece
        The pieces of the first-order curve.  Two pieces are uncorrelated at the truth, so each is
        corrected on its own.
    jacobian : ndarray
        The ``(p, p)`` Jacobian of the projection, a mean over the rows.
    n : int
        The rows of the fit.
    cluster : ndarray or None, default None
        The ``(n,)`` cluster labels, or ``None`` when the unit is the row.
    centring : ndarray or None, default None
        The centring mass the clustered variance reads, ``None`` for one a row.
    fixed : ndarray or None, default None
        An ``(n, p)`` curve that solves no equation and is added as it stands.
    unread : tuple of Unread, default ()
        Entries of :attr:`DecidingDesign.unread` that the pieces cannot show.
    outcomes : sequence of OutcomeRows, default ()
        The rows that show each node their outcome, with loadings in the scores of the
        projection: the outcome's part of the curve before the inverse Jacobian.
    cross_fitted : bool, default True
        Whether the outcome regression is out of fold (:attr:`DecidingDesign.cross_fitted`).
    replicates : ReplicateWeights or None, default None
        The replicate-weight design whose variance reads the curve (:class:`ReplicateForm`), with
        its sampling units in ``cluster``.

    Returns
    -------
    Corrected
        The curve and the working variances.
    """
    linear = _linear_correct(
        pieces,
        jacobian,
        n,
        cluster=cluster,
        centring=centring,
        fixed=fixed,
        unread=unread,
        outcomes=outcomes,
        cross_fitted=cross_fitted,
        replicates=replicates,
    )
    raw = first_order_curve(pieces, jacobian, n, fixed)
    return _guard_curve(linear, raw, cluster, centring, replicates)


# Largest scalar variance factor at a deciding share of at most 1 / sqrt(2).
_BENCHMARK = 1 / (1 - 1 / math.sqrt(2))


def _guard_fraction(b: FloatArray, f: FloatArray, t: FloatArray) -> float:
    """Largest fraction in [0, 1] with a (B - K F) bounded by T on their common range."""
    h = b + f + t
    scale = np.sqrt(np.maximum(np.diag(h), 0))
    scale[scale == 0] = 1
    values, vectors = eigh(_symmetric(h / np.outer(scale, scale)))
    keep = values > 1e-12 * max(0, values[-1])
    if not keep.any():
        return 1.0
    u = vectors[:, keep] / np.sqrt(values[keep]) / scale[:, None]
    allowance = _symmetric(u.T @ t @ u)
    excess = _symmetric(u.T @ (b - _BENCHMARK * f) @ u)
    if np.linalg.eigvalsh(excess)[-1] <= 1e-12:
        return 1.0
    try:
        largest = eigh(excess, allowance, eigvals_only=True)[-1]
    except np.linalg.LinAlgError:
        # A singular allowance can still constrain a direction of positive excess.
        low, high = 0.0, 1.0
        for _ in range(52):
            mid = (low + high) * 0.5
            if np.linalg.eigvalsh(mid * excess - allowance)[-1] > 1e-12:
                high = mid
            else:
                low = mid
        return low
    return 1 / max(1.0, float(largest))


def _guard_curve(
    linear: Corrected,
    raw: FloatArray,
    cluster: IntArray | None,
    centring: FloatArray | None,
    replicates: ReplicateWeights | None,
) -> Corrected:
    """Mix the whole matched curve once, including fixed and free contributions."""
    design = linear.design
    b = design.variance
    if b is None:
        b = _reported(linear.curve, cluster, centring, replicates)
    f = _reported(raw, cluster, centring, replicates)
    weight = None if design.form is None else design.form.weight
    t = design.units.total(weight) / len(raw) ** 2
    if not all(np.isfinite(matrix).all() for matrix in (b, f, t)):
        return linear
    fraction = _guard_fraction(b, f, t)
    if fraction == 1:
        return linear
    curve = fraction * linear.curve
    curve += ((1 - fraction) * math.sqrt(_BENCHMARK)) * raw
    if design.variance is not None:
        design = replace(design, variance=_reported(curve, cluster, centring, replicates))
    return Corrected(curve, design)


def _linear_correct(
    pieces: Sequence[ScorePiece],
    jacobian: FloatArray,
    n: int,
    *,
    cluster: IntArray | None = None,
    centring: FloatArray | None = None,
    fixed: FloatArray | None = None,
    unread: tuple[Unread, ...] = (),
    outcomes: Sequence[OutcomeRows] = (),
    cross_fitted: bool = True,
    replicates: ReplicateWeights | None = None,
) -> Corrected:
    """The corrected influence curve of a coefficient vector, and its deciding units.

    Parameters
    ----------
    pieces : sequence of ScorePiece
        The pieces of the first-order curve.  Two pieces are uncorrelated at the truth, so each is
        corrected on its own.
    jacobian : ndarray
        The ``(p, p)`` Jacobian of the projection, a mean over the rows.
    n : int
        The rows of the fit.
    cluster : ndarray or None, default None
        The ``(n,)`` cluster labels, or ``None`` when the unit is the row.
    centring : ndarray or None, default None
        The centring mass the clustered variance reads, ``None`` for one a row.
    fixed : ndarray or None, default None
        An ``(n, p)`` curve that solves no equation and is added as it stands.
    unread : tuple of Unread, default ()
        Entries of :attr:`DecidingDesign.unread` that the pieces cannot show.
    outcomes : sequence of OutcomeRows, default ()
        The rows that show each node their outcome, with loadings in the scores of the
        projection: the outcome's part of the curve before the inverse Jacobian.
    cross_fitted : bool, default True
        Whether the outcome regression is out of fold (:attr:`DecidingDesign.cross_fitted`).
    replicates : ReplicateWeights or None, default None
        The replicate-weight design whose variance reads the curve (:class:`ReplicateForm`), with
        its sampling units in ``cluster``.

    Returns
    -------
    Corrected
        The curve and the working variances.
    """
    inverse = np.linalg.inv(np.asarray(jacobian, dtype=float))
    size = inverse.shape[0]
    codes = None
    if cluster is not None:
        codes = np.unique(np.asarray(cluster).reshape(-1), return_inverse=True)[1].reshape(-1)
    by_row = UnitVariances(n, size, _row_ranks(pieces, fixed))
    by_unit = by_row if codes is None else UnitVariances(int(codes.max()) + 1, size)
    curve = np.zeros((n, size))
    # What no equation pulled keeps the clustered variance's own divisor.
    free = np.zeros((n, size))
    own_lost, taken_lost = np.zeros((size, size)), np.zeros((size, size))
    missed = list(unread)
    if replicates is not None and codes is None:
        raise ValueError("a replicate-weight design needs its sampling units in cluster=")
    laws: list[FormBlock] = []

    def record_free(units: IntArray, square: FloatArray) -> None:
        # A total that no equation pulled is its own basis.
        if replicates is not None:
            maps = np.broadcast_to(np.eye(size), square.shape)
            laws.append(FormBlock(units, maps, square, np.zeros_like(square)))

    for piece in pieces:
        count, residuals, terms = _shape(piece)
        loading = inverse @ np.asarray(piece.loading, dtype=float)
        solved: list[_Solved] = []
        if piece.solves:
            solved, missing, metric = _totals(piece, size)
            # A fluctuation on the projection's own Gram matrix moves the coefficients along the
            # directions themselves, and no solve adds an error.  The map must be a multiple of the
            # identity, or it does not cancel the matrix.
            scalar = piece.loading[0, 0] * np.eye(terms)
            direct = np.array_equal(metric, jacobian) and np.array_equal(piece.loading, scalar)
            for directions, rounding in missing:
                if directions.shape[1]:
                    moved = piece.loading @ directions if direct else loading @ metric @ directions
                    whole = loading @ _root(metric)
                    missed.append(Unread(moved, whole, 0.0 if direct else rounding))
        place = np.arange(count) if piece.rows is None else np.asarray(piece.rows)
        own_codes = None if codes is None else codes[place]
        # The unit of the correction is the part of a cluster inside one block.
        blocks = 1 if piece.fold is None else int(piece.fold.max()) + 1
        parts = own_codes
        if own_codes is not None and piece.fold is not None:
            parts = own_codes * blocks + piece.fold
        first = by_row.next_piece(residuals)
        scalar = codes is None and residuals == 1 and piece.pull is not None
        step = _block_rows(residuals, terms, size)
        solved_laws: list[list[FormBlock]] = [[] for _ in range(blocks)]
        for rows, starts, units in _unit_blocks(count, parts, step):
            if parts is not None:
                units = units // blocks
            score, root, pull, design = _piece_block(piece, rows)
            factors = root @ loading.T
            by_row.add_factors(place[rows], factors, first)
            if not piece.solves:
                free[place[rows]] += score @ loading.T
                if own_codes is not None:
                    held = np.add.reduceat(np.swapaxes(factors, 1, 2) @ factors, starts, axis=0)
                    by_unit.add(units, held)
                    record_free(units, held)
                continue
            fold = np.zeros(starts.size, dtype=np.int64)
            if piece.fold is not None:
                fold = piece.fold[rows[starts]]
            if scalar:
                assert piece.pull is not None
                spread = np.sum(root[:, 0] ** 2, axis=1)
                along = design[:, 0] * _take(piece.pull, rows)
                scored = design[:, 0] * _take(piece.score, rows)
                factor = np.ones(rows.size)
                for code in np.unique(fold).tolist():
                    at = np.flatnonzero(fold == code)
                    one = solved[code]
                    d = along[at] @ one.white.T
                    u = scored[at] @ one.white.T
                    # The row's variance per unit of u u'.  A row with no score needs no factor.
                    norm = np.sum(scored[at] ** 2, axis=1)
                    has = (norm > 0.0) & (spread[at] > 0.0)
                    variance = np.where(has, spread[at] / np.where(has, norm, 1.0), 1.0)
                    fitted = (
                        1.0
                        - 2.0 * np.sum(d * u, axis=1)
                        + np.einsum("ip,pq,iq->i", d, one.total, d) / variance
                    )
                    alone = has & (fitted < ZERO_VARIANCE)
                    factor[at] = np.where(
                        has & ~alone, 1.0 / np.sqrt(np.where(alone, 1.0, fitted)), 0.0
                    )
                    if np.any(alone):
                        z = factors[at[alone], 0]
                        own_lost += z.T @ z
                        taken_lost += z.T @ z
                curve[place[rows]] += (factor[:, None] * score) @ loading.T
                continue
            spread_g = np.add.reduceat(np.swapaxes(root, 1, 2) @ root, starts, axis=0)
            pull_g = np.add.reduceat(pull, starts, axis=0)
            if own_codes is not None:
                by_unit.add(units, loading @ spread_g @ loading.T)
            member = np.repeat(np.arange(starts.size), np.diff(np.append(starts, rows.size)))
            for code in np.unique(fold).tolist():
                at = np.flatnonzero(fold == code)
                one = solved[code]
                if not one.white.size:
                    # No row of the block is scored, so its scores are 0.
                    continue
                law = (
                    _symmetric(one.white @ spread_g[at] @ one.white.T),
                    _symmetric(one.white @ pull_g[at] @ one.white.T),
                )
                matrices, own, taken = _unit_roots(*law, one.total)
                back = loading @ one.back
                if replicates is not None:
                    solved_laws[code].append(FormBlock(units[at], back @ matrices, *law))
                own_lost += back @ own @ back.T
                taken_lost += back @ taken @ back.T
                maps = back @ matrices @ one.white
                position = np.full(starts.size, -1)
                position[at] = np.arange(at.size)
                inside = position[member] >= 0
                curve[place[rows[inside]]] += np.einsum(
                    "ipq,iq->ip", maps[position[member[inside]]], score[inside]
                )
        laws.extend(
            FormBlock(*(np.concatenate(part) for part in zip(*held, strict=True)))
            for held in solved_laws
            if held
        )
    if codes is not None and replicates is None:
        curve *= _centring_factor(codes, centring)[:, None]
    curve += free
    if fixed is not None:
        added = np.asarray(fixed, dtype=float)
        curve = curve + added
        everyone = np.arange(n)
        by_row.add_factors(everyone, added[:, None, :], by_row.next_piece(1))
        if codes is not None:
            sums = np.zeros((by_unit.count, size))
            np.add.at(sums, codes, added)
            squares = sums[:, :, None] * sums[:, None, :]
            by_unit.add(np.arange(by_unit.count), squares)
            record_free(np.arange(by_unit.count), squares)
    lost = tuple(form for form in (own_lost, taken_lost) if np.any(form))
    form = None
    if replicates is not None:
        assert codes is not None
        form = ReplicateForm(ReplicateForm.factor(replicates, codes), laws, by_unit)
        curve = curve @ form.change.T
    record = DecidingDesign(by_unit, by_row, lost, tuple(missed), cross_fitted, form)
    # A cause of which no two rows of a node share a value has no silent row in any combination.
    repeated = {block.cause for block in outcomes if block.repeats}
    kept = tuple(block.mapped(inverse) for block in outcomes if block.cause in repeated)
    if kept:
        record = replace(
            record, outcomes=kept, variance=_reported(curve, cluster, centring, replicates)
        )
    return Corrected(curve, record)


def _reported(
    curve: FloatArray,
    cluster: IntArray | None,
    centring: FloatArray | None,
    replicates: ReplicateWeights | None,
) -> FloatArray:
    """The covariance that the corrected curves report under the fit's own variance rule."""
    if replicates is None:
        return influence_covariance(
            curve,
            cluster,
            centring,
            positive_count=None if centring is None else int(np.count_nonzero(centring)),
        )
    from .replicate import replicate_covariance

    return replicate_covariance(curve, replicates)


#: Rows per block of the pattern scan: a block's signature copy stays a few MiB.
_PATTERN_BLOCK = 4096


def distinct_rows(
    design: FloatArray,
    weights: FloatArray | None,
    source: IntArray,
    *,
    limit: int | None,
) -> tuple[IntArray, IntArray] | None:
    """The distinct modifier patterns of the rows ``source``, scanned a block at a time.

    A row's pattern is its row of ``design`` (flattened over the arms) and, for a working
    model, its row of ``weights``. The values are finite (both designs are validated so)
    and compared as numbers, so ``-0.0`` equals ``0.0``, as :func:`numpy.unique` compares
    them. The scan never copies the whole design
    (X159-F5): it holds one block and one key per pattern.

    Parameters
    ----------
    design : ndarray
        ``(n, p)`` projection basis or ``(n, K, p)`` working-model design.
    weights : ndarray or None
        ``(n, K)`` working-model weights, or ``None`` for a projection.
    source : ndarray
        ``(m,)`` the design rows to scan, in order.
    limit : int or None
        Return ``None`` as soon as more than ``limit`` patterns are found.

    Returns
    -------
    tuple of ndarray, or None
        ``first``, the position in ``source`` of each pattern's first row in the order found,
        and ``label``, the pattern of each position; ``None`` past ``limit``.
    """
    seen: dict[bytes, int] = {}
    first: list[int] = []
    label = np.empty(source.size, dtype=np.intp)
    for start in range(0, source.size, _PATTERN_BLOCK):
        at = source[start : start + _PATTERN_BLOCK]
        block = design[at].reshape(at.size, -1)
        if weights is not None:
            block = np.concatenate([block, weights[at]], axis=1)
        # Adding 0.0 turns -0.0 into 0.0, so equal numbers give equal bytes.
        block = np.ascontiguousarray(block + 0.0)
        for offset, row in enumerate(block):
            code = seen.setdefault(row.tobytes(), len(seen))
            if code == len(first):
                if limit is not None and code >= limit:
                    return None
                first.append(start + offset)
            label[start + offset] = code
    return np.asarray(first, dtype=np.intp), label


def empty_cells(
    basis: FloatArray,
    positive: BoolArray,
    received: FloatArray,
    pair: tuple[float, float],
    *,
    block: IntArray | None = None,
) -> tuple[Unread, ...]:
    r"""What a combination of a saturated projection's coefficients reads from an empty cell.

    A saturated basis has one modifier pattern a term, so with :math:`\Phi` its patterns the
    coefficients are :math:`\Phi^{-1}` times one contrast a pattern.  The fluctuation pools the
    two arms of a pattern in one equation.  Without a row of one arm it moves that arm's
    predictions there by the other arm's residuals, and the curve holds no residual that shows
    how far off they are.  A fluctuation that solves its equations in each stratum does so in
    each of them, so a cell that is empty in one stratum is unread.  A targeting fold is not such
    a block: its rows are a random part of the sample, so an arm that one fold lacks is missing by
    chance and the other folds show its residuals.  A basis with fewer terms than patterns pools
    them and is not checked.

    Parameters
    ----------
    basis : ndarray
        The ``(n, p)`` basis.
    positive : ndarray
        ``(n,)`` booleans, the rows of positive weight, which define the patterns.
    received : ndarray
        ``(n,)`` treatment codes, ``nan`` on a row that does not inform the fluctuation.
    pair : tuple of float
        The codes of the two contrasted arms.
    block : ndarray or None, default None
        The ``(n,)`` codes of the strata that solved their own equations.

    Returns
    -------
    tuple of Unread
        One entry of :attr:`DecidingDesign.unread`, or none when every cell has a row.
    """
    rows = np.flatnonzero(positive)
    found = distinct_rows(basis, None, rows, limit=basis.shape[1])
    if found is None or found[0].size != basis.shape[1]:
        return ()
    first, pattern = found
    blocks = np.zeros(rows.size, dtype=np.int64) if block is None else np.asarray(block)[rows]
    shape = (int(blocks.max()) + 1, first.size)
    held, *seen = (
        np.bincount(
            np.ravel_multi_index((blocks[chosen], pattern[chosen]), shape),
            minlength=shape[0] * shape[1],
        ).reshape(shape)
        > 0
        for chosen in (np.ones(rows.size, dtype=bool), *(received[rows] == arm for arm in pair))
    )
    empty = np.any(held & ~np.logical_and(*seen), axis=0)
    if not empty.any():
        return ()
    patterns = basis[rows[first]]
    try:
        inverse = np.linalg.inv(patterns)
    except np.linalg.LinAlgError:
        return ()
    # The inverse solves each pattern to rounding error, whatever its condition number is.
    return (Unread(inverse[:, empty], inverse),)


#: The rows that :func:`constant_cells` reads first.  Most fits need no more.
_SCREEN_ROWS = 512


def constant_cells(
    design: FloatArray,
    weights: FloatArray,
    observed: BoolArray,
    values: FloatArray,
    limits: tuple[float, ...] = (),
) -> tuple[Unread, ...]:
    r"""What a combination of a working model's coefficients reads from silent cells alone.

    A cell is one row of the design: the regimens, horizons and modifiers that the model fits with
    one mean.  It is silent when every outcome observed in it is the same, such as a cell with no
    event.  A silent cell leaves its residuals at 0, and the curve without its variance, when the
    model can follow it freely:

    * no other cell reads some direction that it reads, so the model fits its mean exactly, or
    * the outcome has two values, and one direction moves the means of a set of silent cells
      towards their own value and no other mean.  The set is separated, and a coefficient under a
      logit link then has no finite solution (Albert and Anderson 1984), or
    * the outcome has more values, and the same holds for the silent cells whose value is an end
      of the link's range, such as cells of zeros under a log link.

    Silent cells at both values that no direction separates pull against each other.  Their
    residuals stay, so they count as any other cell.

    With :math:`\Phi` the designs of every cell and :math:`N` a basis of the directions that only
    such cells read, a combination :math:`a` has the variance :math:`a^\top(\Phi^\top\Phi)^{-1}a`
    at equal cell variances, and :math:`a^\top N(N^\top\Phi^\top\Phi N)^{-1}N^\top a` of it lies in
    those directions.  On a saturated model, with one cell a term, that is the share of the silent
    cells in :math:`\Phi^{-1}`.

    Parameters
    ----------
    design : ndarray
        The ``(n, C, p)`` designs of the regimen and horizon cells, of full rank over the rows of
        positive weight.
    weights : ndarray
        ``(n, C)`` projection weights, zero on every row that the fit gives no weight.
    observed : ndarray
        ``(n, C)`` booleans, the rows whose outcome the cell observed.
    values : ndarray
        The ``(n, C)`` outcomes, read where ``observed``.
    limits : tuple of float, default=()
        The finite ends of the range of the model's link: 0 for the log, 0 and 1 for the logit.

    Returns
    -------
    tuple of Unread
        One entry of :attr:`DecidingDesign.unread`, or none when the other cells set every
        coefficient.
    """
    rows = np.flatnonzero(np.any(weights > 0.0, axis=1))
    # A direction that only silent cells of the whole sample read is one of any part of it too, so
    # a part that shows none ends the search.
    if rows.size > _SCREEN_ROWS:
        part = rows[np.linspace(0, rows.size - 1, _SCREEN_ROWS).astype(int)]
        if not _silent_directions(design, weights, observed, values, part, limits):
            return ()
    return _silent_directions(design, weights, observed, values, rows, limits)


def _silent_directions(
    design: FloatArray,
    weights: FloatArray,
    observed: BoolArray,
    values: FloatArray,
    rows: IntArray,
    limits: tuple[float, ...] = (),
) -> tuple[Unread, ...]:
    """:func:`constant_cells` on the rows ``rows`` alone."""
    cells, low, high = _distinct_cells(design, weights, observed, values, rows)
    # Unit columns, so that the rank does not depend on the units of a term.
    scale = np.linalg.norm(cells, axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    cells = cells / scale
    seen, silent = high >= low, high == low
    if not _null_space(cells[seen & ~silent]).shape[1]:
        return ()
    alone = silent & (_leverages(cells, seen) > 1.0 - 1e-8)
    known = np.unique(np.concatenate([low[seen], high[seen]]))
    if known.size <= 2:
        sign = np.where(low == known[-1], 1.0, -1.0) if known.size else low
        alone |= _separated(cells, silent, seen & ~silent, sign)
    elif limits:
        # A mean at an end of the link's range is reached only without bound.
        ends = silent & np.isin(low, limits)
        alone |= _separated(cells, ends, seen & ~ends, np.where(low > 0.0, 1.0, -1.0))
    null = _null_space(cells[seen & ~alone])
    if not null.shape[1]:
        return ()
    solved = np.linalg.pinv(np.linalg.qr(cells, mode="r"))
    read = null @ np.linalg.pinv(np.linalg.qr(cells @ null, mode="r"))
    rounding = _rounding(scale.size, float(np.linalg.cond(solved)))
    return (Unread(read / scale[:, None], solved / scale[:, None], rounding),)


def _distinct_cells(
    design: FloatArray,
    weights: FloatArray,
    observed: BoolArray,
    values: FloatArray,
    rows: IntArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The distinct designs, with the lowest and highest outcome seen in each.

    A design with no outcome has ``inf`` and ``-inf``.
    """
    found = []
    for column in range(design.shape[1]):
        chosen = rows[weights[rows, column] > 0.0]
        # Adding 0.0 turns -0.0 into 0.0.
        cells, code = np.unique(design[chosen, column] + 0.0, axis=0, return_inverse=True)
        ends = _shown(observed, values, chosen, column)
        found.append((cells, *_extremes(code, cells.shape[0], *ends)))
    stacked = np.concatenate([item[0] for item in found])
    low, high = (np.concatenate([item[k] for item in found]) for k in (1, 2))
    cells, code = np.unique(stacked, axis=0, return_inverse=True)
    return (cells, *_extremes(code, cells.shape[0], low, high))


def _shown(
    observed: BoolArray, values: FloatArray, rows: IntArray, column: int
) -> tuple[FloatArray, FloatArray]:
    """The outcomes of one column, as a low and a high end that no unseen outcome moves."""
    seen, value = observed[rows, column], values[rows, column]
    return np.where(seen, value, np.inf), np.where(seen, value, -np.inf)


def _extremes(
    code: IntArray, count: int, low: FloatArray, high: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """The lowest ``low`` and the highest ``high`` of each code."""
    least, most = np.full(count, np.inf), np.full(count, -np.inf)
    np.minimum.at(least, code.reshape(-1), low)
    np.maximum.at(most, code.reshape(-1), high)
    return least, most


def _null_space(cells: FloatArray) -> FloatArray:
    """An orthonormal basis of the directions that no row of ``cells`` reads."""
    if not cells.shape[0]:
        return np.eye(cells.shape[1])
    _, singular, right = np.linalg.svd(np.linalg.qr(cells, mode="r"))
    return np.asarray(right[int(np.sum(singular > 1e-6 * max(singular[0], 1e-300))) :].T)


def _leverages(cells: FloatArray, chosen: BoolArray) -> FloatArray:
    """The leverage of each chosen cell among them, 0 elsewhere."""
    held = cells[chosen]
    out = np.zeros(cells.shape[0])
    if held.shape[0]:
        left, singular, _ = np.linalg.svd(held, full_matrices=False)
        out[chosen] = np.sum(left[:, singular > 1e-6 * singular[0]] ** 2, axis=1)
    return out


def _separated(
    cells: FloatArray, silent: BoolArray, varying: BoolArray, sign: FloatArray
) -> BoolArray:
    r"""The silent cells that some direction moves towards their own value and moves no other.

    The directions form a cone: :math:`s_c\Phi_c d \ge 0` on the silent cells, with :math:`s_c` the
    side of the cell's value, and :math:`\Phi_c d = 0` on the varying ones.  Maximising
    :math:`\sum_c \min(s_c\Phi_c d, 1)` finds a direction inside the cone, which moves every cell
    that any of them moves.  The cone spans what the cells outside that set do not read.

    A continuous modifier makes every row a cell, so the program holds a few cells and takes in
    those that its direction does not move.
    """
    out = np.zeros(cells.shape[0], dtype=bool)
    sides = cells[silent] * sign[silent, None]
    free = _null_space(cells[varying])
    held = np.zeros(sides.shape[0], dtype=bool)
    held[np.linspace(0, held.size - 1, min(held.size, _WORKING_CELLS)).astype(int)] = True
    while free.shape[1]:
        moved = sides @ free
        size = np.linalg.norm(moved, axis=1)
        reads = size > 1e-8
        if not reads.any():
            break
        moved /= np.where(reads, size, 1.0)[:, None]
        used = np.flatnonzero(held & reads)
        if used.size:
            direction, steps = _inside(moved[used])
            if direction is None:
                # No answer from the solver: say that the cells are separated, which withholds.
                out[np.flatnonzero(silent)[reads]] = True
                break
            still = used[steps <= _MOVED]
            if still.size:
                # A cell that stays in the cone of some cells stays in the cone of all of them.
                free = free @ _null_space(moved[still])
                continue
            reached = moved @ direction
        else:
            reached = np.zeros(held.size)
        short = np.flatnonzero(reads & ~held & (reached <= _MOVED))
        if not short.size:
            out[np.flatnonzero(silent)[reads]] = True
            break
        held[short[np.argsort(reached[short], kind="stable")[:_WORKING_CELLS]]] = True
    return out


#: The silent cells that :func:`_separated` adds to its linear program at a time.
_WORKING_CELLS = 256
#: The length of a separating direction, and how far it must move a cell of unit length to count.
#: Two groups closer than about their ratio are not told apart, which is near the solver's error.
_FARTHEST, _MOVED = 1e4, 1e-3


def _inside(moved: FloatArray) -> tuple[FloatArray | None, FloatArray]:
    """A direction inside the cone ``moved @ d >= 0``, and how far it moves each row, up to 1.

    Where two groups lie close together, the longest direction can move one group fully and leave
    a cell of the other at 0.  A second program moves the cells left behind.
    """
    direction = _farthest(moved, np.ones(moved.shape[0]))
    if direction is None:
        return None, np.zeros(moved.shape[0])
    behind = moved @ direction <= _MOVED
    while behind.any() and not behind.all():
        further = _farthest(moved, behind.astype(float))
        if further is None:
            return None, np.zeros(moved.shape[0])
        if not np.any(moved[behind] @ further > _MOVED):
            break
        direction = direction + further
        behind = moved @ direction <= _MOVED
    return direction, np.clip(moved @ direction, 0.0, 1.0)


def _farthest(moved: FloatArray, wanted: FloatArray) -> FloatArray | None:
    """The direction inside the cone that moves the ``wanted`` rows most, or no answer."""
    count, width = moved.shape
    solved = linprog(
        np.concatenate([np.zeros(width), -wanted]),
        A_ub=hstack([csr_array(-moved), eye_array(count)], format="csr"),
        b_ub=np.zeros(count),
        bounds=[(-_FARTHEST, _FARTHEST)] * width + [(0.0, 1.0)] * count,
        method="highs",
    )
    return None if solved.status != 0 else np.asarray(solved.x[:width], dtype=float)


def in_block(entries: Sequence[Unread], block: int, blocks: int) -> tuple[Unread, ...]:
    """Entries of one coefficient vector as entries of ``blocks`` stacked ones, at ``block``."""
    place = np.zeros((blocks, 1))
    place[block] = 1.0
    return tuple(
        entry._replace(
            read=np.asarray(np.kron(place, entry.read), dtype=float),
            whole=np.asarray(np.kron(place, entry.whole), dtype=float),
        )
        for entry in entries
    )


def first_order_curve(
    pieces: Sequence[ScorePiece],
    jacobian: FloatArray,
    n: int,
    fixed: FloatArray | None = None,
) -> FloatArray:
    """The ``(n, p)`` curve the pieces sum to with no correction: the first-order curve."""
    inverse = np.linalg.inv(np.asarray(jacobian, dtype=float))
    curve = np.zeros((n, inverse.shape[0]))
    for piece in pieces:
        count, residuals, terms = _shape(piece)
        loading = inverse @ np.asarray(piece.loading, dtype=float)
        place = np.arange(count) if piece.rows is None else np.asarray(piece.rows)
        step = _block_rows(residuals, terms, inverse.shape[0])
        for start in range(0, count, step):
            rows = np.arange(start, min(start + step, count))
            curve[place[rows]] += _piece_block(piece, rows)[0] @ loading.T
    return curve if fixed is None else curve + np.asarray(fixed, dtype=float)

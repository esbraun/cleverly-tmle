r"""The covariance between folds of a value whose treatment rule was learned in each fold.

A cross-fitted learned rule is learned :math:`V` times, once without each fold, and fold
:math:`v` evaluates the rule :math:`d_v` that never read it. The variance of the curve sums the
variances of the fold errors :math:`F_v` as if they were uncorrelated. They are not when a rule
moves with the sample: :math:`d_v` reads fold :math:`u` and :math:`d_u` reads fold :math:`v`.
With :math:`d_{uv}` the rule learned without both folds and :math:`P_v` the weighted mean over
fold :math:`v`,

.. math::

    T_{vu} = P_v\{D_v(d_v) - D_v(d_{uv})\}, \qquad
    C = \sum_{u \ne v} \omega_v \omega_u T_{vu} T_{uv},

where :math:`D_v(d) = H_d (Y - \bar Q_v) + \bar Q_v(d, W)` is uncentred and :math:`\omega_v` is
the weight of fold :math:`v` in the report. :math:`C` estimates the covariance that the curve
leaves out, and the reported variance is the curve's plus :math:`\max(0, C)`.
:doc:`/technical-reference/inference` states the identity behind it.

:class:`FoldTransfer` stores :math:`\omega_v T_{vu}`, which is linear in the estimate as its
influence curve is. A contrast, a stratum mixture and a transform therefore combine the stored
matrices and form :math:`C` afterwards.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .._typing import FloatArray, IntArray
from ..exceptions import CapabilityError, LongitudinalError, RefusalReason

__all__ = [
    "ZERO_CURVE_RATIO",
    "FoldTransfer",
    "PairFitError",
    "combine_folds",
    "fold_covariance_matrix",
    "fold_transfer",
    "mean_folds",
    "pair_errors",
    "shared_folds",
    "transfer_from_moves",
]

#: A contrast whose curve variance is at most this share of its inputs' is 0 up to rounding: the
#: learned rule equals the comparator on every row the estimate reads. One row that differs gives
#: a share near ``1 / n``, and the central differences of the delta method leave ``1e-23`` at most.
ZERO_CURVE_RATIO = 1e-12


@dataclass(frozen=True, eq=False)
class FoldTransfer:
    r"""What each fold's report moves by when another fold leaves the learning of its rule.

    Parameters
    ----------
    transfers : tuple of ndarray
        One ``(V, V)`` matrix per cross-fitting split. Entry ``[v, u]`` is
        :math:`\omega_v T_{vu}` on the estimate's inference scale, and the diagonal is 0.
    assignments : tuple of ndarray
        The ``(n,)`` fold of every row in each split. Two estimates combine only when these are
        equal.
    influence_variance : float, default=nan
        The variance of the estimate's influence curve, under its own rule.
    reference_variance : float, default=0.0
        The curve variances of the estimates that this one is a contrast of, each times its
        squared slope. It is the scale on which :attr:`dropped` reads a curve variance as 0.
        It is 0 on a learned value alone, which has no comparator to equal.

    Attributes
    ----------
    covariance : float
    dropped : bool
    added : float
    variance : float
    """

    transfers: tuple[FloatArray, ...]
    assignments: tuple[IntArray, ...]
    influence_variance: float = float("nan")
    reference_variance: float = 0.0

    @property
    def covariance(self) -> float:
        r"""The estimated covariance between folds :math:`C`, the splits' mean, of either sign."""
        return float(np.mean([np.sum(matrix * matrix.T) for matrix in self.transfers]))

    @property
    def dropped(self) -> bool:
        """Whether the estimate is a contrast that is 0 in every row, which takes no term.

        The learned rule and the comparator then give every row one arm, the estimated
        difference is 0, and the interval stays the curve's.
        """
        return self.reference_variance > 0.0 and (
            self.influence_variance <= ZERO_CURVE_RATIO * self.reference_variance
        )

    @property
    def added(self) -> float:
        """What the reported variance adds to the curve's, never negative."""
        return 0.0 if self.dropped else max(0.0, self.covariance)

    @property
    def variance(self) -> float:
        """The reported variance: the curve's plus :attr:`added`."""
        return float(self.influence_variance + self.added)

    def scaled(self, slope: float) -> FoldTransfer:
        """The record of ``slope`` times the estimate.

        Parameters
        ----------
        slope : float
            The factor of the curve.

        Returns
        -------
        FoldTransfer
            The record, with both variances scaled by the squared factor.
        """
        return replace(
            self,
            transfers=tuple(slope * matrix for matrix in self.transfers),
            influence_variance=slope**2 * self.influence_variance,
            reference_variance=slope**2 * self.reference_variance,
        )

    def at(self, influence_variance: float) -> FoldTransfer:
        """The record beside another variance of the curve.

        Parameters
        ----------
        influence_variance : float
            The variance of the estimate's influence curve.

        Returns
        -------
        FoldTransfer
            The record with that variance.
        """
        return replace(self, influence_variance=float(influence_variance))

    def reweighted(self, factors: FloatArray) -> FoldTransfer:
        """The record of a report that weighs the folds of one split differently.

        Parameters
        ----------
        factors : ndarray
            ``(V,)`` the new weight of each fold over the stored one.

        Returns
        -------
        FoldTransfer
            The record under the new fold weights.
        """
        (matrix,) = self.transfers
        return replace(self, transfers=(np.asarray(factors, dtype=float)[:, None] * matrix,))

    def same_folds(self, other: FoldTransfer) -> bool:
        """Whether the two records come from the same folds.

        Parameters
        ----------
        other : FoldTransfer
            The other record.

        Returns
        -------
        bool
            Whether every split assigns every row to the same fold.
        """
        return len(self.assignments) == len(other.assignments) and all(
            mine is theirs or np.array_equal(mine, theirs)
            for mine, theirs in zip(self.assignments, other.assignments, strict=True)
        )


class PairFitError(Exception):
    """A rule that cannot be fitted without a pair of folds, with the pair and the cause.

    The learned-rule fit catches it: the fit keeps its estimate and drops the covariance
    between folds.
    """


@contextmanager
def pair_errors(fold: int, others: Sequence[int], *, longitudinal: bool = False) -> Iterator[None]:
    """Turn a ``ValueError`` of a pair's fit into a :class:`PairFitError`.

    :class:`~cleverly.exceptions.DataError` and :class:`~cleverly.exceptions.CapabilityError`
    are both one, and so is what a split, a Super Learner or a scikit-learn estimator raises on
    too few rows, clusters or cases. A pair leaves fewer of them than a fold does, so the fit
    can hold where its pair fails. Any other exception is a defect and propagates.

    Parameters
    ----------
    fold : int
        The first fold of the pair, counted from 0.
    others : sequence of int
        The second fold, or the second folds of the pairs fitted together.

    longitudinal : bool, default=False
        Include a longitudinal regression without followers.

    Yields
    ------
    None
        Nothing.
    """
    try:
        yield
    except (ValueError, LongitudinalError) as error:
        if isinstance(error, LongitudinalError) and not longitudinal:
            raise
        second = f"fold {others[0]}" if len(others) == 1 else f"one of folds {list(others)}"
        raise PairFitError(f"without fold {fold} and {second}: {error}") from error


def fold_transfer(
    blocks: FloatArray,
    rule: IntArray,
    pairs: IntArray,
    weights: FloatArray,
    assignment: IntArray,
    *,
    rows: IntArray | None = None,
) -> FoldTransfer:
    r"""The record of a learned rule's value in one split, each fold weighed by its mass.

    Parameters
    ----------
    blocks : ndarray
        ``(n, K)`` the uncentred curve :math:`D_v(k)` of the regime that gives every row arm
        ``k``, at the nuisances of the row's own fold, on the outcome's own scale.
    rule : ndarray
        ``(n,)`` arm codes of each row's own fold rule :math:`d_v`.
    pairs : ndarray
        ``(n, V)`` arm codes. Entry ``[i, u]`` is the rule learned without fold ``u`` and the
        fold of row ``i``, and the entry at the row's own fold is not read.
    weights : ndarray
        ``(n,)`` observation weights.
    assignment : ndarray
        ``(n,)`` fold of each row.
    rows : ndarray or None, default=None
        The rows the estimate reads, or ``None`` for every row.

    Returns
    -------
    FoldTransfer
        The record of the value, whose fold weights are the folds' shares of the weight of the
        rows read.
    """
    index = np.arange(pairs.shape[0]) if rows is None else np.asarray(rows)
    fold = np.asarray(assignment)[index]
    block = np.asarray(blocks, dtype=float)[index]
    mine = np.take_along_axis(block, np.asarray(rule)[index, None].astype(np.intp), axis=1)
    codes = np.asarray(pairs)[index].astype(np.intp)
    codes[np.arange(index.size), fold] = np.asarray(rule)[index]
    moved = mine - np.take_along_axis(block, codes, axis=1)
    return transfer_from_moves(moved, weights, assignment, rows)


def transfer_from_moves(
    moves: FloatArray | dict[tuple[int, int], float],
    weights: FloatArray,
    assignment: IntArray,
    rows: IntArray | None = None,
) -> FoldTransfer:
    """Weight row moves by mass, or use the weighted fold sums returned by pair jobs.

    Parameters
    ----------
    moves : ndarray or mapping
        Row differences on the selected rows, or weighted sums keyed by ordered fold pair.
    weights : ndarray
        Observation weights.
    assignment : ndarray
        Fold of each row.
    rows : ndarray or None, default=None
        Selected rows for row differences.

    Returns
    -------
    FoldTransfer
        One split's matrix of weighted moves.
    """
    if isinstance(moves, dict):
        size = int(np.max(assignment)) + 1
        matrix = np.zeros((size, size))
        for pair, value in moves.items():
            matrix[pair] = value
        return FoldTransfer((matrix,), (np.asarray(assignment),))
    index = slice(None) if rows is None else np.asarray(rows)
    n_folds = moves.shape[1]
    fold = np.asarray(assignment)[index]
    mass = np.asarray(weights, dtype=float)[index]
    matrix = np.zeros((n_folds, n_folds))
    np.add.at(matrix, fold, (mass / mass.sum())[:, None] * moves)
    np.fill_diagonal(matrix, 0.0)
    return FoldTransfer((matrix,), (np.asarray(assignment),))


def shared_folds(records: Sequence[FoldTransfer | None], names: Sequence[str]) -> bool:
    """Whether any of the estimates carries a record, after checking that all read one split.

    Parameters
    ----------
    records : sequence of FoldTransfer or None
        The record of each estimate, ``None`` for one that reads no learned rule.
    names : sequence of str
        The names of the estimates, for the message.

    Returns
    -------
    bool
        Whether at least one record is present.

    Raises
    ------
    CapabilityError
        When two records come from different folds.
    """
    held = [record for record in records if record is not None]
    if any(not held[0].same_folds(record) for record in held[1:]):
        raise CapabilityError(
            f"the selected estimates {list(names)} read rules learned in different folds, so "
            "their covariance between folds is not defined.",
            reason=RefusalReason.INFERENCE_GAP,
            alternative="Select estimates of one fit.",
        )
    return bool(held)


def combine_folds(parts: Sequence[tuple[float, Any]], names: Sequence[str]) -> FoldTransfer | None:
    r"""The record of :math:`\sum_k c_k \hat\psi_k`, before its own curve variance is known.

    Parameters
    ----------
    parts : sequence of tuple
        ``(slope, estimate)`` of each input. An estimate without a record enters with a matrix
        of zeros: it reads no learned rule.
    names : sequence of str
        The names of the inputs, for the message.

    Returns
    -------
    FoldTransfer or None
        The record, whose ``influence_variance`` the caller sets with :meth:`FoldTransfer.at`,
        or ``None`` when no input carries one.

    Raises
    ------
    CapabilityError
        When two inputs come from different folds.
    """
    records = [estimate.folds for _, estimate in parts]
    if not shared_folds(records, names):
        return None
    held = [(slope, item.folds) for slope, item in parts if item.folds is not None]
    reference = sum(
        slope**2
        * (
            float(item.variance)
            if item.folds is None
            else max(item.folds.influence_variance, item.folds.reference_variance)
        )
        for slope, item in parts
    )
    first = held[0][1]
    return FoldTransfer(
        tuple(
            np.sum([slope * record.transfers[split] for slope, record in held], axis=0)
            for split in range(len(first.transfers))
        ),
        first.assignments,
        reference_variance=float(reference),
    )


def mean_folds(records: Sequence[FoldTransfer | None]) -> FoldTransfer | None:
    """The record of the mean over cross-fitting splits, which keeps every split's matrix.

    Parameters
    ----------
    records : sequence of FoldTransfer or None
        One record per split.

    Returns
    -------
    FoldTransfer or None
        The record, whose ``influence_variance`` the caller sets, or ``None`` when no split
        carries one.

    Raises
    ------
    RuntimeError
        When some splits carry a record and others do not.
    """
    held = [record for record in records if record is not None]
    if not held:
        return None
    if len(held) != len(records):
        raise RuntimeError(
            "some splits of a learned-rule fit carry the covariance between folds and others do "
            "not. This is a defect in cleverly, not in the data."
        )
    return FoldTransfer(
        tuple(matrix for record in held for matrix in record.transfers),
        tuple(folds for record in held for folds in record.assignments),
        reference_variance=float(np.mean([record.reference_variance for record in held])),
    )


def fold_covariance_matrix(records: Sequence[FoldTransfer | None]) -> FloatArray:
    r"""The covariance between folds of several estimates, with its negative part removed.

    Entry ``[k, l]`` is :math:`\sum_{u \ne v} T^k_{vu} T^l_{uv}` of the stored matrices, averaged
    over the splits. Eigenvalues below 0 are then set to 0, so the joint covariance matrix that
    adds it stays a covariance matrix. For one estimate that is :attr:`FoldTransfer.added`. For
    several, a variance read from the matrix is never below the one a contrast reports, unless
    one of them is a :attr:`~FoldTransfer.dropped` difference, for which the matrix holds 0. The
    sum of that difference and its comparator is the learned value again, and a contrast of the
    two reports that value's own variance.

    Parameters
    ----------
    records : sequence of FoldTransfer or None
        The record of each estimate. One without a record, or whose record is
        :attr:`~FoldTransfer.dropped`, has a row and a column of zeros.

    Returns
    -------
    ndarray
        The ``(k, k)`` matrix to add to the covariance of the curves.
    """
    size = len(records)
    live = [k for k, record in enumerate(records) if record is not None and not record.dropped]
    total = np.zeros((size, size))
    if not live:
        return total
    matrices = [records[k].transfers for k in live]  # type: ignore[union-attr]
    raw = np.array(
        [
            [
                np.mean([np.sum(mine * theirs.T) for mine, theirs in zip(one, two, strict=True)])
                for two in matrices
            ]
            for one in matrices
        ]
    )
    values, vectors = np.linalg.eigh((raw + raw.T) / 2.0)
    if len(live) == 1:
        positive = np.maximum(raw, 0.0)
    else:
        positive = (vectors * np.maximum(values, 0.0)) @ vectors.T
    total[np.ix_(live, live)] = positive
    return total

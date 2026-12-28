r"""The leverage correction of the structural nested mean influence curves (X231, X327).

The g-estimating equations are linear in the blip coefficients :math:`\psi`, so each unit
pulls the fit toward itself and its fitted residual is too small by its own leverage.  Row
:math:`i` has the node residuals :math:`r_i` (length :math:`T`).  Row ``t`` of :math:`U_i` holds
:math:`w_i \tilde Z_{t,t}` in block ``t``, and row ``t`` of :math:`D_i` holds
:math:`\tilde Z_{j,t}` in every block :math:`j \ge t`.  With the Jacobian :math:`G`, the fitted
residual is :math:`r_i - E_i \sum_j U_j^\top r_j` with :math:`E_i = D_i G^{-1} / n`.

**The working model.**  Every row has one covariance :math:`\Sigma` of its node residuals and no
correlation with another row.  With :math:`V = \sum_j U_j^\top \Sigma U_j`, the covariance of the
fitted residual is

.. math::

    \Omega_i = \Sigma - E_i U_i^\top \Sigma - \Sigma U_i E_i^\top + E_i V E_i^\top .

**The correction.**  The corrected score is :math:`U_i^\top R_i r_i` with the principal root
:math:`R_i = (\Sigma \Omega_i^{-1})^{1/2}`.  Since :math:`R_i \Omega_i R_i^\top = \Sigma`, the
expected sum of squares of the corrected scores is :math:`V` exactly under the working model, at
any weights and between nodes.  At one node with equal weights :math:`R_i` is
:math:`(1 - h_i)^{-1/2}`, the HC2 factor.

A cluster :math:`g` takes its root in the space of the scores.  With its score's working
covariance :math:`V_g`, its pull :math:`P_g = \sum_{i \in g} U_i^\top D_i G^{-1} / n` and
:math:`F_g = V_g - P_g V_g - V_g P_g^\top + P_g V P_g^\top`, the corrected score is
:math:`(V_g F_g^{-1})^{1/2}` times the fitted one, and its covariance is :math:`V_g` exactly
(:func:`~cleverly.inference._projection_leverage._unit_roots`).  With one row a cluster it equals
the :math:`T \times T` form above, which a row uses because it is smaller.

**The basis.**  Each node's own residual design is scaled to orthonormal columns
(:attr:`Leverage.bases`), and every score here is in that basis, so features on very different
scales, such as a calendar year beside an intercept, lose no digits.

The functions return corrected *scores* and not corrected curves.  The caller solves with the
same Jacobian as for the plain curve, so a score that is exactly zero gives a curve that is
exactly zero.

Every per-unit matrix is built in blocks of units of at most :data:`BLOCK_BYTES`, so the peak
of the correction does not grow with the number of units.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from ..inference._projection_leverage import ZERO_VARIANCE, _unit_roots

__all__ = [
    "BLOCK_BYTES",
    "Leverage",
    "cluster_bytes",
    "corrected_scores",
    "events_behind",
    "largest_shares",
    "node_bases",
    "one_value_rows",
    "row_bytes",
]

#: The most bytes of per-unit matrices held at once.  A single unit larger than this, such as
#: one cluster with most of the rows, is a block of its own.
BLOCK_BYTES = 16 * 2**20

#: The eigenvalue of the working covariance, relative to its largest, at or below which a
#: direction of the node residuals holds no variance.
_NO_VARIANCE = 1e-12

#: An eigenvalue above one minus this says that the rows of one outcome value alone read a
#: direction of the design.
_ALONE = 1e-10

#: The part of a row's design, relative to its length, above which the row reads a direction.
_READS = 1e-6

_Blocks = dict[tuple[int, int], FloatArray]


def row_bytes(times: int, pairs: int, size: int) -> int:
    """The bytes one row's matrices take, over ``times`` nodes and ``size`` coefficients.

    ``pairs`` counts the columns of the residual designs over the node pairs.
    """
    return 8 * (8 * times**2 + 3 * pairs + 2 * times * size + 4 * times)


def cluster_bytes(rows: int, size: int, times: int) -> int:
    """The bytes the matrices of one cluster of ``rows`` rows take, over ``size`` coefficients."""
    return 8 * (10 * size**2 + 4 * rows * size * times)


@dataclass(frozen=True)
class Leverage:
    """What the shares of the Jacobian are read from.

    Parameters
    ----------
    z_res : mapping of (int, int) to ndarray
        ``z_res[(t, j)]`` is the ``(n, P_j)`` residual of the design of node ``j`` given the
        history of node ``t``, for ``j >= t``, counted from one.
    weights : ndarray
        The ``(n,)`` weights the Jacobian was computed with.
    bases : sequence of ndarray
        For each node the ``(P_t, P_t)`` map to the basis in which the node's own residual
        design is orthonormal under the weights (:func:`node_bases`).
    gram : ndarray
        The ``(P, P)`` Jacobian in that basis, block upper triangular with identity blocks on
        the diagonal.
    offsets : sequence of int
        The first column of each node, and ``P``.
    cluster : ndarray or None, default None
        The cluster of each row, or ``None`` when the unit is the row.
    """

    z_res: Mapping[tuple[int, int], FloatArray]
    weights: FloatArray
    bases: Sequence[FloatArray]
    gram: FloatArray
    offsets: Sequence[int]
    cluster: IntArray | None = None

    @property
    def n_times(self) -> int:
        """The number of treatment nodes."""
        return len(self.offsets) - 1

    def block(self, t: int) -> slice:
        """The columns of node ``t``, counted from one."""
        return slice(self.offsets[t - 1], self.offsets[t])

    def units(self) -> Iterator[IntArray]:
        """Blocks of units of one size, each a ``(units, rows per unit)`` array of row numbers."""
        n = self.weights.shape[0]
        size, times = self.offsets[-1], self.n_times
        if self.cluster is None:
            # The entries of H_i and of its root, and the residuals of the design by node pair.
            pairs = sum(t * (self.offsets[t] - self.offsets[t - 1]) for t in range(1, times + 1))
            step = max(1, BLOCK_BYTES // row_bytes(times, pairs, size))
            for start in range(0, n, step):
                yield np.arange(start, min(start + step, n))[:, None]
            return
        codes = np.unique(np.asarray(self.cluster).reshape(-1), return_inverse=True)[1].reshape(-1)
        order = np.argsort(codes, kind="stable")
        counts = np.bincount(codes)
        first = np.concatenate([[0], np.cumsum(counts)[:-1]])
        for rows in np.unique(counts).tolist():
            members = np.flatnonzero(counts == rows)
            step = max(1, BLOCK_BYTES // cluster_bytes(rows, size, times))
            for start in range(0, members.size, step):
                chosen = members[start : start + step]
                yield order[first[chosen][:, None] + np.arange(rows)[None, :]]


def node_bases(
    z_res: Mapping[tuple[int, int], FloatArray], weights: FloatArray, n_times: int
) -> list[FloatArray]:
    r"""For each node the matrix :math:`B_t` that makes :math:`\tilde Z_{t,t} B_t` orthonormal.

    Parameters
    ----------
    z_res : mapping of (int, int) to ndarray
        The residual designs (:attr:`Leverage.z_res`).
    weights : ndarray
        The ``(n,)`` weights of mean one.
    n_times : int
        The number of treatment nodes.

    Returns
    -------
    list of ndarray
        Upper triangular ``(P_t, P_t)`` matrices with
        :math:`E_n[w B_t^\top \tilde Z_{t,t} \tilde Z_{t,t}^\top B_t] = I`.
    """
    root = np.sqrt(weights / weights.shape[0])[:, None]
    out = []
    for t in range(1, n_times + 1):
        scaled = z_res[(t, t)] * root
        length = np.linalg.norm(scaled, axis=0)
        length = np.where(length > 0.0, length, 1.0)
        upper = np.linalg.qr(scaled / length, mode="r")
        out.append(np.asarray(np.linalg.inv(upper) / length[:, None], dtype=float))
    return out


def _whitened(
    leverage: Leverage, rows: IntArray, own_only: bool = False
) -> tuple[list[FloatArray], _Blocks]:
    r"""The two factors of the pull of the units on ``rows``, in the basis of the nodes.

    The first is :math:`\tilde Z_{t,t} B_t` and the second, for ``s <= t``, is
    :math:`\sum_{j=s}^{t} \tilde Z_{j,s} B_j (\tilde G^{-1})_{jt}` with the Jacobian
    :math:`\tilde G` of the basis.  They are equal at ``s = t``.  Each has the shape of ``rows``
    with the node's columns added.
    """
    times = leverage.n_times
    own = [leverage.z_res[(t, t)][rows] @ leverage.bases[t - 1] for t in range(1, times + 1)]
    cross: _Blocks = {}
    if own_only:
        return own, cross
    inverse = np.linalg.inv(leverage.gram)
    for t in range(1, times + 1):
        for s in range(1, t):
            total = np.zeros_like(own[t - 1])
            for j in range(s, t + 1):
                step = leverage.bases[j - 1] @ inverse[leverage.block(j), leverage.block(t)]
                total += leverage.z_res[(s, j)][rows] @ step
            cross[(s, t)] = total
    return own, cross


def _summed_variance(leverage: Leverage, sigma: FloatArray) -> FloatArray:
    r"""The working variance :math:`V = \sum_i U_i^\top \Sigma U_i` of the summed scores."""
    size = leverage.offsets[-1]
    node = np.repeat(np.arange(leverage.n_times), np.diff(leverage.offsets))
    total = np.zeros((size, size))
    for rows in leverage.units():
        own, _ = _whitened(leverage, rows, own_only=True)
        scores = np.concatenate(own, axis=2) * leverage.weights[rows][:, :, None]
        flat = scores.reshape(-1, size)
        total += flat.T @ flat
    return np.asarray(total * sigma[np.ix_(node, node)], dtype=float)


def _row_roots(sigma: FloatArray, fitted: FloatArray) -> FloatArray:
    r"""The principal roots :math:`(\Sigma \Omega_i^{-1})^{1/2}` of a batch of rows.

    With :math:`\Sigma = L L^\top` on the directions that hold variance, the root is
    :math:`L (L^{-1} \Omega_i L^{-\top})^{-1/2} L^{-1}`, so only symmetric matrices are rooted.
    A direction with no variance, and one that the row alone sets, keep a zero score.
    """
    values, vectors = np.linalg.eigh(sigma)
    held = values > _NO_VARIANCE * max(float(values[-1]), 0.0)
    if not held.any():
        return np.zeros_like(fitted)
    scale = np.sqrt(values[held])
    left, right = vectors[:, held] * scale, vectors[:, held] / scale
    inner = right.T @ fitted @ right
    inner_values, inner_vectors = np.linalg.eigh((inner + np.swapaxes(inner, 1, 2)) / 2.0)
    kept = inner_values > ZERO_VARIANCE
    power = np.where(kept, 1.0 / np.sqrt(np.where(kept, inner_values, 1.0)), 0.0)
    half = (inner_vectors * power[:, None, :]) @ np.swapaxes(inner_vectors, 1, 2)
    return np.asarray(left @ half @ right.T, dtype=float)


def corrected_scores(
    leverage: Leverage, residuals: Sequence[FloatArray], sigma: FloatArray
) -> FloatArray:
    r"""The scores whose solve against the Jacobian gives the corrected curve.

    A row's scores are :math:`U_i^\top R_i r_i` (the module's text).  A row of a cluster has its
    own score times the root of the cluster, so the scores of the cluster sum to the corrected
    score of the cluster.

    Parameters
    ----------
    leverage : Leverage
        The design.  Every share must have its eigenvalues below 1 (:func:`largest_shares`).
    residuals : sequence of ndarray
        The fitted residual of each node, ``(n,)``.
    sigma : ndarray
        The ``(T, T)`` working covariance of one row's node residuals.  Its scale does not
        matter.

    Returns
    -------
    ndarray
        The ``(n, P)`` corrected scores, in the basis of :attr:`Leverage.bases`.
    """
    n, times, size = leverage.weights.shape[0], leverage.n_times, leverage.offsets[-1]
    out = np.zeros((n, size))
    # The root is equivariant in the scale of each node, so the nodes are put on one scale.
    scale = np.sqrt(np.diag(sigma))
    scale = np.where(scale > 0.0, scale, 1.0)
    unit = sigma / np.outer(scale, scale)
    total = _summed_variance(leverage, sigma)
    node = np.repeat(np.arange(times), np.diff(leverage.offsets))
    column = scale[node]
    spread = unit[np.ix_(node, node)]
    for rows in leverage.units():
        own, cross = _whitened(leverage, rows)
        w = leverage.weights[rows]
        if leverage.cluster is None:
            # E_i, with the residual of each node over its scale: rows is (units, 1).
            pulled = np.zeros((rows.shape[0], times, size))
            for t in range(1, times + 1):
                pulled[:, t - 1, leverage.block(t)] = own[t - 1][:, 0] / (n * scale[t - 1])
                for s in range(1, t):
                    pulled[:, s - 1, leverage.block(t)] = cross[(s, t)][:, 0] / (n * scale[s - 1])
            share = np.stack(
                [
                    np.einsum("isp,ip->is", pulled[:, :, leverage.block(t)], own[t - 1][:, 0])
                    * (w * scale[t - 1])
                    for t in range(1, times + 1)
                ],
                axis=2,
            )
            crossed = share @ unit
            fitted = (
                unit
                - crossed
                - np.swapaxes(crossed, 1, 2)
                + pulled @ total @ np.swapaxes(pulled, 1, 2)
            )
            scaled = np.stack([r[rows[:, 0]] / scale[t] for t, r in enumerate(residuals)], axis=1)
            solved = (_row_roots(unit, fitted) @ scaled[:, :, None])[:, :, 0]
            for t in range(1, times + 1):
                out[rows[:, 0], leverage.block(t)] = (
                    own[t - 1][:, 0] * (w[:, 0] * scale[t - 1] * solved[:, t - 1])[:, None]
                )
            continue
        design = np.concatenate(own, axis=2) * w[:, :, None]
        reach = np.zeros((rows.shape[0], size, size))
        for t in range(1, times + 1):
            for s in range(1, t + 1):
                block = own[t - 1] if s == t else cross[(s, t)]
                left = design[:, :, leverage.block(s)]
                reach[:, leverage.block(s), leverage.block(t)] = np.swapaxes(left, 1, 2) @ block / n
        variance = (np.swapaxes(design, 1, 2) @ design) * spread
        root = _unit_roots(
            variance, reach * (column / column[:, None]), total / np.outer(column, column)
        )[0]
        scores = design * (np.stack([r[rows] for r in residuals], axis=2)[:, :, node] / column)
        # A node whose rows of the cluster hold no treatment variation keeps an exact zero.
        read = np.diagonal(variance, axis1=1, axis2=2) > 0.0
        out[rows] = (scores @ np.swapaxes(root, 1, 2)) * (read[:, None, :] * column)
    return out


def largest_shares(leverage: Leverage) -> tuple[float, ...]:
    """The largest eigenvalue of any unit's share of the Jacobian, for each node.

    A share is block upper triangular, so its eigenvalues are those of its diagonal blocks,
    each between 0 and 1.  At 1 the unit alone identifies a direction of the node's blip.

    Parameters
    ----------
    leverage : Leverage
        The design.

    Returns
    -------
    tuple of float
        One value per node.
    """
    n = leverage.weights.shape[0]
    largest = [0.0] * leverage.n_times
    for rows in leverage.units():
        own, _ = _whitened(leverage, rows, own_only=True)
        w = leverage.weights[rows]
        for t, block in enumerate(own):
            if leverage.cluster is None:
                values = np.sum(w[:, :, None] * block * block, axis=2) / n
            else:
                share = np.swapaxes(block * w[:, :, None], 1, 2) @ block / n
                values = np.linalg.eigvalsh(share)
            largest[t] = max(largest[t], float(np.max(values)))
    return tuple(largest)


def one_value_rows(design: FloatArray, weights: FloatArray, values: FloatArray) -> BoolArray:
    """The rows that read a direction of ``design`` which only rows of their outcome value read.

    The residuals in such a direction are 0, or nearly 0, whatever the noise there is, so the
    fit cannot show the variance of an estimate that reads it.  A cell with no event is the
    usual case.  The scan covers each value that two or more rows share, so a continuous outcome
    with no ties has no such row.  Rows of weight 0 are left out.

    Parameters
    ----------
    design : ndarray
        The ``(n, k)`` design of one node: its features, and its features times the coding of
        the treatment.
    weights : ndarray
        The ``(n,)`` weights.
    values : ndarray
        The ``(n,)`` observed outcome.

    Returns
    -------
    ndarray of bool
        The ``(n,)`` flags.
    """
    out = np.zeros(weights.shape[0], dtype=bool)
    kept = np.flatnonzero(weights > 0.0)
    codes = np.unique(np.asarray(values)[kept], return_inverse=True)[1].reshape(-1)
    shared = np.flatnonzero(np.bincount(codes) > 1)
    if not shared.size:
        return out
    held_rows = design if kept.size == design.shape[0] else design[kept]
    length = np.linalg.norm(held_rows, axis=0)
    length = np.where(length > 0.0, length, 1.0)
    # The map to orthonormal columns, from the triangular factor alone to save a copy.
    _, singular, right = np.linalg.svd(np.linalg.qr(held_rows / length, mode="r"))
    full = singular > _ALONE * singular[0]
    whiten = right[full].T / singular[full] / length[:, None]
    order = np.argsort(codes, kind="stable")
    ends = np.cumsum(np.bincount(codes))
    for value in shared.tolist():
        rows = order[(ends[value - 1] if value else 0) : ends[value]]
        own = held_rows[rows] @ whiten
        # The trace bounds the largest eigenvalue.
        if np.vdot(own, own) <= 1.0 - _ALONE:
            continue
        held, vectors = np.linalg.eigh(own.T @ own)
        alone = vectors[:, held > 1.0 - _ALONE]
        if alone.shape[1]:
            out[kept[rows]] = np.linalg.norm(own @ alone, axis=1) > (
                _READS * np.linalg.norm(own, axis=1)
            )
    return out


def events_behind(shares: FloatArray, values: IntArray) -> float:
    r"""The events behind an estimate: how much of its variance rows of another value hold.

    With :math:`v_i` the share of row :math:`i` in the working variance, :math:`1 / \sum_i v_i^2`
    is the number of equal rows that would carry it.  The count is that number times the share
    of the rows whose outcome differs from the value ``y``, at the ``y`` where it is smallest.
    One row of another value among equal rows gives 1, whatever their number.

    Parameters
    ----------
    shares : ndarray
        The ``(n,)`` working variances of the rows, at least 0 and on any scale.
    values : ndarray
        The ``(n,)`` outcome codes, integers from 0.

    Returns
    -------
    float
        The count, and ``inf`` when no row holds a share.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.longitudinal._structural_leverage import events_behind
    >>> round(events_behind(np.ones(12), np.array([1] + [0] * 11)), 6)
    1.0
    """
    total = float(np.sum(shares))
    if not total > 0.0:
        return float("inf")
    v = np.asarray(shares, dtype=float) / total
    by_value = np.bincount(values, weights=v)
    # The value with the largest share leaves the least to the others.  Summing the others
    # keeps an exact 0 when there are none.
    by_value[int(np.argmax(by_value))] = 0.0
    return float(np.sum(by_value)) / float(np.sum(v**2))

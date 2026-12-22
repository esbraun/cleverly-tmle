r"""The leverage correction of the structural nested mean influence curves (X231).

The g-estimating equations are linear in the blip coefficients :math:`\psi`, so each unit
pulls the fit toward itself and its fitted residual is too small by its own leverage.  With
the Jacobian :math:`G`, the scores :math:`S_i = A_i^\top r_i` and the derivative :math:`D_i`,
the share of unit :math:`i` in the Jacobian is :math:`M_i = G^{-1} A_i^\top D_i / n`, and
:math:`\sum_i M_i = I`.  The corrected curve is

.. math::

    \mathrm{IC}^*_i = (I - M_i)^{-1/2} \, G^{-1} S_i .

Row ``t`` of :math:`A_i` holds :math:`w_i \tilde Z_{t,t}` in block ``t``, and row ``t`` of
:math:`D_i` holds :math:`\tilde Z_{j,t}` in every block :math:`j \ge t`.  The unit is the row,
or the cluster, whose share sums the shares of its rows.

The functions return corrected *scores* and not corrected curves.  The caller solves with the
same Jacobian as for the plain curve, so a score that is exactly zero gives a curve that is
exactly zero, and the degrees of freedom, which count the non-zero rows, do not move by
rounding noise.

**The root.**  :math:`M_i` is close to defective near 0, so its eigenvectors are not used.  It
is block upper triangular, and each diagonal block is similar to a symmetric positive
semidefinite matrix through the Cholesky factor of the diagonal block of :math:`G`.  Symmetric
eigenvectors of those blocks give a well-conditioned block-diagonal change of basis in which
the whole matrix is upper triangular, and the triangular square-root recurrence
(:func:`_root_solve`) then has only positive divisors.  A row uses the equal and smaller form
:math:`A_i^\top (I - H_i)^{-1/2} r_i` with :math:`H_i = D_i G^{-1} A_i^\top / n`, one
entry per node, which is already upper triangular.

Every per-unit matrix is built in blocks of units of at most :data:`BLOCK_BYTES`, so the peak
of the correction does not grow with the number of units.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .._typing import FloatArray, IntArray

__all__ = [
    "BLOCK_BYTES",
    "Leverage",
    "cluster_bytes",
    "corrected_scores",
    "largest_shares",
    "row_bytes",
]

#: The most bytes of per-unit matrices held at once.  A single unit larger than this, such as
#: one cluster with most of the rows, is a block of its own.
BLOCK_BYTES = 64 * 2**20

_Blocks = dict[tuple[int, int], FloatArray]


def row_bytes(times: int, pairs: int) -> int:
    """The bytes one row's matrices take, over ``times`` nodes.

    ``pairs`` counts the columns of the residual designs over the node pairs.
    """
    return 8 * (2 * times**2 + 3 * pairs + 4 * times)


def cluster_bytes(rows: int, size: int, times: int) -> int:
    """The bytes the matrices of one cluster of ``rows`` rows take, over ``size`` coefficients."""
    return 8 * (4 * size**2 + 4 * rows * size * times)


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
    gram : ndarray
        The ``(P, P)`` Jacobian, block upper triangular.
    offsets : sequence of int
        The first column of each node, and ``P``.
    cluster : ndarray or None, default None
        The cluster of each row, or ``None`` when the unit is the row.
    """

    z_res: Mapping[tuple[int, int], FloatArray]
    weights: FloatArray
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

    def factors(self) -> list[FloatArray]:
        """The lower Cholesky factor of each diagonal block of the Jacobian."""
        out = []
        for t in range(1, self.n_times + 1):
            own = self.gram[self.block(t), self.block(t)]
            out.append(np.asarray(np.linalg.cholesky((own + own.T) / 2.0), dtype=float))
        return out

    def units(self) -> Iterator[IntArray]:
        """Blocks of units of one size, each a ``(units, rows per unit)`` array of row numbers."""
        n = self.weights.shape[0]
        size, times = self.offsets[-1], self.n_times
        if self.cluster is None:
            # The entries of H_i and of its root, and the residuals of the design by node pair.
            pairs = sum(t * (self.offsets[t] - self.offsets[t - 1]) for t in range(1, times + 1))
            step = max(1, BLOCK_BYTES // row_bytes(times, pairs))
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


def _whitened(
    leverage: Leverage, rows: IntArray, own_only: bool = False
) -> tuple[list[FloatArray], _Blocks]:
    r"""The two factors of the share matrix on ``rows``, in the basis of the Cholesky factors.

    With :math:`G_{tt} = C_t C_t^\top`, the first is :math:`\tilde Z_{t,t} C_t^{-\top}` and the
    second, for ``s <= t``, is :math:`\sum_{j=s}^{t} \tilde Z_{j,s} (G^{-1})_{jt} C_t`.  They
    are equal at ``s = t``.  Each has the shape of ``rows`` with the node's columns added.
    """
    factors = leverage.factors()
    own = [
        leverage.z_res[(t, t)][rows] @ np.linalg.inv(factors[t - 1]).T
        for t in range(1, leverage.n_times + 1)
    ]
    cross: _Blocks = {}
    if own_only:
        return own, cross
    inverse = np.linalg.inv(leverage.gram)
    for t in range(1, leverage.n_times + 1):
        for s in range(1, t):
            total = np.zeros_like(own[t - 1])
            for j in range(s, t + 1):
                step = inverse[leverage.block(j), leverage.block(t)] @ factors[t - 1]
                total += leverage.z_res[(s, j)][rows] @ step
            cross[(s, t)] = total
    return own, cross


def _root_solve(
    diagonal: Sequence[FloatArray], upper: _Blocks, right: Sequence[FloatArray]
) -> list[FloatArray]:
    r"""Solve :math:`R x = b` for the principal root :math:`R` of a batch of matrices.

    The matrix :math:`U = R^2` has positive diagonal blocks and blocks above them, and nothing
    below.  Its root is upper triangular too, with the roots of the diagonal and, from the
    diagonal outward,

    .. math::

        R_{st} = \Bigl(U_{st} - \sum_{s < k < t} R_{sk} R_{kt}\Bigr)
        \oslash (\sigma_s 1^\top + 1 \sigma_t^\top) .

    Parameters
    ----------
    diagonal : sequence of ndarray
        The diagonal of each diagonal block, ``(units, p_t)``.
    upper : dict
        The blocks above the diagonal, ``(units, p_s, p_t)``, keyed from one.
    right : sequence of ndarray
        The right-hand sides, ``(units, p_t, m)``.

    Returns
    -------
    list of ndarray
        The solution, in the layout of ``right``.
    """
    sigma = [np.sqrt(block) for block in diagonal]
    count = len(sigma)
    root: _Blocks = {}
    for gap in range(1, count):
        for s in range(1, count - gap + 1):
            t = s + gap
            block = upper[(s, t)]
            for k in range(s + 1, t):
                block = block - root[(s, k)] @ root[(k, t)]
            root[(s, t)] = block / (sigma[s - 1][:, :, None] + sigma[t - 1][:, None, :])
    solved: list[FloatArray] = [np.empty(0)] * count
    for t in range(count, 0, -1):
        value = right[t - 1]
        for k in range(t + 1, count + 1):
            value = value - root[(t, k)] @ solved[k - 1]
        solved[t - 1] = value / sigma[t - 1][:, :, None]
    return solved


def corrected_scores(leverage: Leverage, residuals: Sequence[FloatArray]) -> FloatArray:
    r"""The scores whose solve against the Jacobian gives the corrected curve.

    A row's scores are :math:`A_i^\top (I - H_i)^{-1/2} r_i`.  A row of cluster ``g`` has
    :math:`(I - N_g)^{-1/2} S_i`, with :math:`N_g = G M_g G^{-1}`, so the scores of the
    cluster sum to the corrected score of the cluster.

    Parameters
    ----------
    leverage : Leverage
        The design.  Every share must have its eigenvalues below 1 (:func:`largest_shares`).
    residuals : sequence of ndarray
        The fitted residual of each node, ``(n,)``.

    Returns
    -------
    ndarray
        The ``(n, P)`` corrected scores.
    """
    n, times = leverage.weights.shape[0], leverage.n_times
    out = np.empty((n, leverage.offsets[-1]))
    factors = leverage.factors()
    for rows in leverage.units():
        own, cross = _whitened(leverage, rows)
        w = leverage.weights[rows]
        if leverage.cluster is None:
            # H_i, one entry per node pair: rows is (units, 1).
            scaled = [w[:, :, None] * block / n for block in own]
            diagonal = [
                1.0 - np.sum(scaled[t] * own[t], axis=2)  # (units, 1)
                for t in range(times)
            ]
            upper = {
                (s, t): -np.sum(block * scaled[t - 1], axis=2)[:, :, None]
                for (s, t), block in cross.items()
            }
            solved = _root_solve(diagonal, upper, [r[rows][:, :, None] for r in residuals])
            for t in range(1, times + 1):
                design = leverage.z_res[(t, t)][rows[:, 0]]
                out[rows[:, 0], leverage.block(t)] = w * design * solved[t - 1][:, :, 0]
            continue
        diagonal, bases = [], []
        for block in own:
            share = np.swapaxes(block * w[:, :, None], 1, 2) @ block / n
            values, vectors = np.linalg.eigh(share)
            diagonal.append(1.0 - values)
            bases.append(vectors)
        upper = {
            (s, t): -(
                np.swapaxes(bases[s - 1], 1, 2)
                @ (np.swapaxes(own[s - 1] * w[:, :, None], 1, 2) @ block / n)
                @ bases[t - 1]
            )
            for (s, t), block in cross.items()
        }
        right = [
            np.swapaxes((block * (w * residual[rows])[:, :, None]) @ basis, 1, 2)
            for block, basis, residual in zip(own, bases, residuals, strict=True)
        ]
        solved = _root_solve(diagonal, upper, right)
        for t in range(1, times + 1):
            value = np.swapaxes(bases[t - 1] @ solved[t - 1], 1, 2) @ factors[t - 1].T
            out[rows, leverage.block(t)] = value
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

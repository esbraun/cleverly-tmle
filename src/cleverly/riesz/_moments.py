"""Streamed moments of a direct representer's dictionary, a block of rows at a time.

The minimum-distance Lasso (:mod:`cleverly.riesz.min_distance`) reads its training rows only
through sums over them: ``S = sum w b b'``, ``m = sum w b*``, ``W = sum w`` and the row count
``N`` (the scales are the root of ``diag(S) / W``). Kept per inner fold ``f``, the sums of every
inner training set and of the whole outer training fold are sums over folds, so one pass over
the rows, ordered by inner fold and read a block at a time, gives every training set's ``G``,
``M``, scales and ``N`` without an ``n x p`` copy. What is not a moment sum (the held-out Riesz
loss, the appendix tuning's loadings) is streamed row-wise by the solver over the same blocks.

The block size is a number of rows fixed by ``p`` alone, never by the memory available, so a fit
gives the same numbers on any machine with the same BLAS. The dictionary maps are row-wise
(Tensor's ``einsum``, the empirical-CDF ``searchsorted``, level codes), so a block's columns
equal those rows of a whole evaluation bit for bit.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy.linalg.blas import dsyrk

from .._typing import FloatArray, IntArray

__all__ = [
    "BLOCK_BYTES",
    "CACHE_BYTES",
    "ArraySource",
    "Blocks",
    "FoldMoments",
    "TrainingMoments",
    "block_rows",
    "cache_limit",
    "cache_threshold",
    "cached",
    "row_blocks",
]

#: The bytes one block of both states holds: rows per block are ``BLOCK_BYTES / (16 p)``.
BLOCK_BYTES: Final[int] = 64 * 2**20

#: The most bytes the appendix tuning keeps of evaluated blocks between its loading passes,
#: whatever the budget (the continuous-time guard's cap on its reusable blocks).
CACHE_BYTES: Final[int] = 2 * 2**30

#: The cache threshold of the fit running in this context: ``min(budget / 4, CACHE_BYTES)``,
#: which the estimator sets from its memory guard's budget (:func:`cache_limit`).
_CACHE_LIMIT: ContextVar[int] = ContextVar("riesz_cache_limit", default=CACHE_BYTES)

#: A private override of the rows per block, for tests and the equivalence study only; a block
#: size changes no value beyond rounding.
_BLOCK_ROWS: int | None = None

#: A private switch that forbids the block cache, for tests and the equivalence study only.
_NO_CACHE: bool = False


def cache_threshold(budget: int | None) -> int:
    """The block cache's threshold under a memory budget: ``min(budget / 4, CACHE_BYTES)``.

    Parameters
    ----------
    budget : int or None
        The memory guard's budget: ``max_memory_bytes``, or the memory available when the
        guard read it; ``None`` where the platform reports none.

    Returns
    -------
    int
        The most bytes the cache may keep.
    """
    if budget is None:
        return CACHE_BYTES
    return max(0, min(int(budget) // 4, CACHE_BYTES))


@contextmanager
def cache_limit(threshold: int) -> Iterator[None]:
    """Apply a cache threshold to every :class:`Blocks` built inside the context.

    The estimator stores the threshold, not the decision, so a refit with another ``p``
    decides afresh. The cache changes no value.

    Parameters
    ----------
    threshold : int
        The most bytes a cache may keep (:func:`cache_threshold`).

    Yields
    ------
    None
        Nothing.
    """
    token = _CACHE_LIMIT.set(int(threshold))
    try:
        yield
    finally:
        _CACHE_LIMIT.reset(token)


def cached(n: int, p: int, members: int, threshold: int) -> bool:
    """Whether :class:`Blocks` keeps its cache: ``16 m n p`` bytes within ``threshold``.

    Parameters
    ----------
    n : int
        The training rows.
    p : int
        The columns.
    members : int
        The members whose columns each block holds.
    threshold : int
        The cache threshold.

    Returns
    -------
    bool
        Whether the evaluated blocks are kept.
    """
    return 2 * int(members) * int(n) * int(p) * 8 <= int(threshold)


def block_rows(p: int) -> int:
    """The rows of one block of a ``p``-column dictionary at both states.

    Parameters
    ----------
    p : int
        The dictionary's columns.

    Returns
    -------
    int
        At least 1; about ``BLOCK_BYTES / (16 p)``.
    """
    if _BLOCK_ROWS is not None:
        return max(1, int(_BLOCK_ROWS))
    return max(1, BLOCK_BYTES // (16 * max(1, int(p))))


def row_blocks(rows: IntArray, size: int) -> Iterator[IntArray]:
    """``rows`` in consecutive blocks of at most ``size``.

    Parameters
    ----------
    rows : ndarray of int
        The rows, in the order they are read.
    size : int
        The rows per block.

    Yields
    ------
    ndarray of int
        Each block.
    """
    for start in range(0, rows.shape[0], size):
        yield rows[start : start + size]


@dataclass(frozen=True)
class ArraySource:
    """A dictionary already evaluated on the training rows, read a block at a time.

    Parameters
    ----------
    observed : ndarray of shape (n, p)
        The columns at the observed state, cell included.
    intervened : ndarray of shape (n, p)
        The columns at the intervention state.
    low : tuple of ndarray or None
        The appendix tuning's start columns at both states, or ``None``.
    """

    observed: FloatArray
    intervened: FloatArray
    low: tuple[FloatArray, FloatArray] | None = None

    @property
    def n(self) -> int:
        """The training rows."""
        return int(self.observed.shape[0])

    @property
    def p(self) -> int:
        """The dictionary's columns."""
        return int(self.observed.shape[1])

    #: One member.
    members = 1

    def columns(self, rows: IntArray) -> list[tuple[FloatArray, FloatArray]]:
        """The columns at ``rows`` at both states.

        Parameters
        ----------
        rows : ndarray of int
            Training-row positions.

        Returns
        -------
        list of tuple of ndarray
            The one member's observed and intervention columns there.
        """
        return [(self.observed[rows], self.intervened[rows])]

    def low_columns(self, rows: IntArray) -> list[tuple[FloatArray, FloatArray]]:
        """The start columns at ``rows`` at both states.

        Parameters
        ----------
        rows : ndarray of int
            Training-row positions.

        Returns
        -------
        list of tuple of ndarray
            The one member's observed and intervention start columns there.
        """
        assert self.low is not None
        return [(self.low[0][rows], self.low[1][rows])]


class Blocks:
    """The training rows of one fit, ordered by inner fold and cut into blocks.

    Each block lies in one inner fold. Rows keep their order within a fold. When the
    appendix tuning will read the rows again and all the blocks together fit in
    :data:`CACHE_BYTES`, the evaluated blocks are kept between passes; they are the same
    arrays, so the cache changes no value.

    Parameters
    ----------
    source : object
        ``n``, ``p``, ``members`` and ``columns(rows)`` (one pair of states per member) and,
        for the appendix tuning, ``low_columns(rows)``.
    fold_of_row : ndarray of int
        The inner fold of each training row; zeros for one fold.
    n_folds : int
        The inner folds.
    cache : bool
        Whether the rows will be read more than twice, so a cache is worth its memory.
    """

    def __init__(self, source: object, fold_of_row: IntArray, n_folds: int, *, cache: bool) -> None:
        self.source = source
        self.n = int(source.n)  # type: ignore[attr-defined]
        self.p = int(source.p)  # type: ignore[attr-defined]
        self.members = int(getattr(source, "members", 1))
        self.n_folds = int(n_folds)
        size = block_rows(self.p)
        order = np.argsort(np.asarray(fold_of_row), kind="stable")
        bounds = np.searchsorted(np.asarray(fold_of_row)[order], np.arange(n_folds + 1))
        self.parts: list[tuple[int, IntArray]] = [
            (fold, block)
            for fold in range(n_folds)
            for block in row_blocks(order[bounds[fold] : bounds[fold + 1]], size)
        ]
        keep = cache and not _NO_CACHE
        keep = keep and cached(self.n, self.p, self.members, _CACHE_LIMIT.get())
        self._cache: list[list[tuple[FloatArray, FloatArray]] | None] | None = (
            [None] * len(self.parts) if keep else None
        )

    @property
    def cached(self) -> bool:
        """Whether evaluated blocks are kept between passes."""
        return self._cache is not None

    def columns(self, index: int) -> list[tuple[FloatArray, FloatArray]]:
        """Block ``index`` at both states, for each member.

        Parameters
        ----------
        index : int
            The block's position in :attr:`parts`.

        Returns
        -------
        list of tuple of ndarray
            Each member's observed and intervention columns of its rows.
        """
        if self._cache is not None:
            kept = self._cache[index]
            if kept is None:
                kept = self.source.columns(self.parts[index][1])  # type: ignore[attr-defined]
                self._cache[index] = kept
            return kept
        return self.source.columns(self.parts[index][1])  # type: ignore[attr-defined]

    def low_columns(self, index: int) -> list[tuple[FloatArray, FloatArray]]:
        """Block ``index``'s appendix start columns at both states, for each member.

        Parameters
        ----------
        index : int
            The block's position in :attr:`parts`.

        Returns
        -------
        list of tuple of ndarray
            Each member's observed and intervention start columns of its rows.
        """
        return self.source.low_columns(self.parts[index][1])  # type: ignore[attr-defined]


def _pack(upper: FloatArray) -> FloatArray:
    """The upper triangle of a Fortran-ordered square matrix, column by column."""
    p = upper.shape[0]
    packed = np.empty(p * (p + 1) // 2)
    start = 0
    for j in range(p):
        packed[start : start + j + 1] = upper[: j + 1, j]
        start += j + 1
    return packed


def _unpack(packed: FloatArray, p: int) -> FloatArray:
    """The symmetric ``p x p`` matrix whose packed upper triangle is ``packed``."""
    full = np.empty((p, p))
    start = 0
    for j in range(p):
        column = packed[start : start + j + 1]
        full[: j + 1, j] = column
        full[j, : j + 1] = column
        start += j + 1
    return full


@dataclass(frozen=True)
class FoldMoments:
    """The moment sums of each inner fold's rows.

    Parameters
    ----------
    gram : tuple of ndarray
        ``S_f = sum w b b'`` of each fold, its upper triangle packed column by column.
    moment : tuple of ndarray
        ``m_f = sum w b*`` of each fold.
    weight : tuple of float
        ``W_f = sum w`` of each fold.
    count : tuple of int
        ``N_f``, each fold's rows.
    low_gram : tuple of ndarray or None
        The appendix start's ``sum w b^low b^low'`` of each fold, unpacked.
    low_moment : tuple of ndarray or None
        The appendix start's ``sum w b^low*`` of each fold.
    p : int
        The dictionary's columns.
    """

    gram: tuple[FloatArray, ...]
    moment: tuple[FloatArray, ...]
    weight: tuple[float, ...]
    count: tuple[int, ...]
    low_gram: tuple[FloatArray, ...] | None
    low_moment: tuple[FloatArray, ...] | None
    p: int

    @classmethod
    def accumulate(cls, blocks: Blocks, weights: FloatArray, *, low: bool) -> FoldMoments:
        """One pass over the blocks of a one-member source.

        Parameters
        ----------
        blocks : Blocks
            The training rows.
        weights : ndarray of shape (n,)
            The training rows' weights.
        low : bool
            Whether to sum the appendix start's columns too.

        Returns
        -------
        FoldMoments
            Each fold's sums.
        """
        (only,) = cls.accumulate_members(blocks, weights, low=low)
        return only

    @classmethod
    def accumulate_members(
        cls, blocks: Blocks, weights: FloatArray, *, low: bool
    ) -> list[FoldMoments]:
        """One pass over the blocks for every member of the source.

        Each block is evaluated once for all members. Members that declare one observed
        state (``source.shared_observed``, the policies) share one Gram. A member's rows whose
        columns are all zero at the observed state (rows off an arm's cell) add exactly zero
        to its Gram, so its ``dsyrk`` reads only its other rows: the arms' Grams cost one
        Gram of the rows between them.

        Parameters
        ----------
        blocks : Blocks
            The training rows.
        weights : ndarray of shape (n,)
            The training rows' weights.
        low : bool
            Whether to sum the appendix start's columns too.

        Returns
        -------
        list of FoldMoments
            Each member's per-fold sums, in the source's member order.
        """
        p, folds, members = blocks.p, blocks.n_folds, blocks.members
        w = np.asarray(weights, dtype=float)
        grams: list[list[FloatArray]] = [[] for _ in range(members)]
        moment = [[np.zeros(p) for _ in range(folds)] for _ in range(members)]
        weight = [0.0] * folds
        count = [0] * folds
        low_gram: list[list[FloatArray]] = [[] for _ in range(members)]
        low_moment: list[list[FloatArray]] = [[] for _ in range(members)]
        low_work: list[FloatArray | None] = [None] * members
        low_sum: list[FloatArray | None] = [None] * members
        # Policies read one observed state, so their Grams are one Gram.
        shared = bool(getattr(blocks.source, "shared_observed", False))
        works = [np.zeros((p, p), order="F") for _ in range(1 if shared else members)]
        current = 0

        def close() -> None:
            packed = [_pack(work) for work in works]
            for work in works:
                work[...] = 0.0
            for k in range(members):
                grams[k].append(packed[0 if shared else k])
                if low:
                    held_gram, held_sum = low_work[k], low_sum[k]
                    # ``inner_assignment`` deals every inner fold at least one unit.
                    assert held_gram is not None and held_sum is not None
                    low_gram[k].append(held_gram)
                    low_moment[k].append(held_sum)
                    low_work[k], low_sum[k] = None, None

        for index, (fold, rows) in enumerate(blocks.parts):
            while current < fold:
                close()
                current += 1
            wb = w[rows]
            weight[fold] += float(np.sum(wb))
            count[fold] += int(rows.shape[0])
            positive = bool(np.all(wb >= 0.0))
            starts = blocks.low_columns(index) if low else None
            for k, (b, bs) in enumerate(blocks.columns(index)):
                moment[k][fold] += wb @ bs
                if starts is not None:
                    lo, los = starts[k]
                    gram, total = (lo * wb[:, None]).T @ lo, wb @ los
                    before, summed = low_work[k], low_sum[k]
                    low_work[k] = gram if before is None else before + gram
                    low_sum[k] = total if summed is None else summed + total
                if shared and k > 0:
                    continue
                held = np.flatnonzero(np.any(b != 0.0, axis=1))
                part, part_w = (b, wb) if held.size == b.shape[0] else (b[held], wb[held])
                if positive:
                    a = (part * np.sqrt(part_w)[:, None]).T
                    works[k] = dsyrk(1.0, a, beta=1.0, c=works[k], overwrite_c=1)
                else:
                    works[k] += np.triu((part * part_w[:, None]).T @ part)
        while current < folds:
            close()
            current += 1
        return [
            cls(
                gram=tuple(grams[k]),
                moment=tuple(moment[k]),
                weight=tuple(weight),
                count=tuple(count),
                low_gram=tuple(low_gram[k]) if low else None,
                low_moment=tuple(low_moment[k]) if low else None,
                p=p,
            )
            for k in range(members)
        ]

    def training(self, held: int | None) -> TrainingMoments:
        """The moments of the rows outside fold ``held``, or of every row.

        Parameters
        ----------
        held : int or None
            The inner fold held out, or ``None`` for the whole training fold.

        Returns
        -------
        TrainingMoments
            The scales, ``G``, ``M`` and row count of that training set.
        """
        keep = [f for f in range(len(self.gram)) if f != held]
        packed = np.zeros_like(self.gram[0])
        moment = np.zeros(self.p)
        total = 0.0
        count = 0
        for f in keep:
            packed += self.gram[f]
            moment += self.moment[f]
            total += self.weight[f]
            count += self.count[f]
        gram = _unpack(packed, self.p)
        del packed
        scales = np.sqrt(np.diag(gram) / total)
        scales = np.where(scales > 0.0, scales, 1.0)
        gram /= total
        gram /= scales[:, None]
        gram /= scales[None, :]
        low: tuple[FloatArray, FloatArray] | None = None
        if self.low_gram is not None and self.low_moment is not None:
            low_gram = sum((self.low_gram[f] for f in keep[1:]), start=self.low_gram[keep[0]])
            low_moment = sum((self.low_moment[f] for f in keep[1:]), start=self.low_moment[keep[0]])
            low = (np.asarray(low_gram) / total, np.asarray(low_moment) / total)
        return TrainingMoments(
            scales=scales,
            gram=gram,
            moment=moment / total / scales,
            total=total,
            count=count,
            held=held,
            low=low,
        )


@dataclass(frozen=True)
class TrainingMoments:
    """``G``, ``M`` and the scales of one training set (an inner one or the outer fold).

    Parameters
    ----------
    scales : ndarray of shape (p,)
        ``s_k``; 1 for a column that is zero on the set.
    gram : ndarray of shape (p, p)
        ``G`` of the scaled columns.
    moment : ndarray of shape (p,)
        ``M`` of the scaled columns.
    total : float
        ``W = sum w`` over the set.
    count : int
        ``N``, the set's rows, which the penalty reads.
    held : int or None
        The inner fold the set leaves out; ``None`` for the outer fold.
    low : tuple of ndarray or None
        The appendix start's unscaled ``G`` and ``M``, or ``None``.
    """

    scales: FloatArray
    gram: FloatArray
    moment: FloatArray
    total: float
    count: int
    held: int | None
    low: tuple[FloatArray, FloatArray] | None

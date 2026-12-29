"""Counterfactual arms held per fold and formed a row tile at a time (X142 9z Part B).

A continuous-dose working model (``TMLE(msm=MSM.linear(doses=...))``) reads the outcome
regression at every quadrature node of its projection: ``K`` arms, several hundred at the
default rule.  Held as ``K`` vectors of ``n`` rows, every fluctuation step, every row
restriction and every reader built another ``(n, K)`` copy (cause 3 of the plan's section 1).
Here the arms of that fit are two read-only mappings:

- :class:`NodeArms`, the outcome regression at every node: the initial predictions per
  fold, as the outcome fit returned them, and a list of *pending* operations
  (:meth:`NodeArms.shrink`, :meth:`NodeArms.stepped`, :meth:`NodeArms.restrict`, and
  :func:`stitch_lazy`).  An operation returns a new object that shares the earlier ones,
  so a rejected candidate step or a best iterate keeps exactly the steps it was formed by;
- :class:`NodeCovariates`, the clever covariate at every node, ``(n, K, p)``, formed from
  a source a tile at a time.

Reads go through ``tile(rows)``: the ``(len(rows), K)`` (or ``(len(rows), K, p)``) values of
a row tile, formed by applying the pending operations in order to the stored values of those
rows.  :meth:`NodeArms.materialize` runs one tile pass after the solve and stores the
targeted values once.  Indexing an arm or iterating the values raises ``TypeError``, so a
reader that would build the ``(n, K)`` matrix silently fails loudly instead.

Every operation computes each value from the same inputs as the eager path, so a node value
is the eager value up to the last bit of a matrix-vector product, whose kernel can depend on
the tile's height; reductions over rows summed tile by tile move in the last digits.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

from .._typing import FloatArray, IntArray
from ..utils.bounds import bound, expit, logit

__all__ = [
    "TILE_BYTES",
    "NodeArms",
    "NodeCovariates",
    "is_lazy",
    "stitch_lazy",
    "tile_rows",
]

#: The bytes one tile's working set may hold.  The same budget the dose-response curve's
#: node pass tiles to (:data:`cleverly.estimators.dose_response.TILE_BYTES`).
TILE_BYTES = 64 * 1024**2

#: Arrays of one row and node that a tiled pass holds at once besides the ``width`` it is
#: sized for.  The widest pass reads the fitted density at every node: the binned density's
#: reading (:meth:`cleverly.learners.density.ConditionalDensity._density_on`) holds about 17
#: arrays of a row and node (the flattened row and dose indices and the knot fields it
#: takes), and the targeting chain holds the values, the step's product and its logit
#: beside it.  The traced pilot of X142 9z (``rows/X142/9z-measurements``, n = 3,000,
#: ``K`` = 1,176, one tile) measured 16.6 for the density and 9.0 for the whole targeting
#: chain, so a tile sized with 20 stays within :data:`TILE_BYTES`.  Read by
#: :func:`tile_rows`; the count (:func:`cleverly.msm.continuous_msm_memory`) reads it too.
TILE_ARRAYS = 20


def tile_rows(n_nodes: int, width: int = 1, *, budget: int | None = None) -> int:
    """Rows per tile for ``n_nodes`` nodes of ``width`` values each.

    Parameters
    ----------
    n_nodes : int
        ``K``.
    width : int
        Values per node and row: 1 for predictions, ``p`` for a covariate.
    budget : int or None
        Bytes; :data:`TILE_BYTES` when ``None``.

    Returns
    -------
    int
        At least one.
    """
    limit = TILE_BYTES if budget is None else int(budget)
    per_row = 8 * max(int(n_nodes), 1) * (max(int(width), 1) + TILE_ARRAYS)
    return max(1, limit // per_row)


class _Source(Protocol):
    """What a lazy mapping reads: values of rows of its index space."""

    def read(self, rows: IntArray) -> FloatArray: ...


def is_lazy(arms: object) -> bool:
    """Whether ``arms`` is a :class:`NodeArms` or a :class:`NodeCovariates`."""
    return isinstance(arms, _Lazy)


def _refusal(kind: str, reader: str) -> TypeError:
    return TypeError(
        f"{reader} of a continuous MSM's {kind}: they are held per fold and read a row tile "
        "at a time (tile(rows)); building every node's full-length vector is the (n, K) "
        "copy this layout removes (X142 9z)"
    )


@dataclass(frozen=True, eq=False)
class _Lazy(Mapping[float, Any]):
    """Shared behaviour of the two lazy mappings: keys, rows, restriction, tiles."""

    codes: tuple[float, ...]
    source: Any
    rows: IntArray | None
    n_space: int

    _kind = "node arms"

    # -------------------------------------------------------------- the mapping

    def __getitem__(self, key: float) -> Any:
        raise _refusal(self._kind, f"indexing arm {key!r}")

    def __iter__(self) -> Iterator[float]:
        return iter(self.codes)

    def __len__(self) -> int:
        return len(self.codes)

    def __contains__(self, key: object) -> bool:
        return key in self.codes

    def values(self) -> Any:
        raise _refusal(self._kind, "iterating the values")

    def items(self) -> Any:
        raise _refusal(self._kind, "iterating the items")

    # -------------------------------------------------------------- rows

    @property
    def n(self) -> int:
        """Rows of this mapping."""
        return self.n_space if self.rows is None else int(self.rows.size)

    @property
    def n_nodes(self) -> int:
        """``K``."""
        return len(self.codes)

    def space_rows(self, positions: IntArray | None = None) -> IntArray:
        """The rows of the index space that ``positions`` of this mapping read."""
        if positions is None:
            return (
                np.arange(self.n_space, dtype=np.int64)
                if self.rows is None
                else np.asarray(self.rows, dtype=np.int64)
            )
        index = np.asarray(positions, dtype=np.int64)
        return index if self.rows is None else np.asarray(self.rows[index], dtype=np.int64)

    def _restricted_rows(self, index: Any) -> IntArray:
        chosen = np.asarray(index)
        if chosen.dtype == bool:
            if chosen.shape != (self.n,):
                raise ValueError(f"a row mask of shape {chosen.shape} does not fit {self.n} row(s)")
            chosen = np.flatnonzero(chosen)
        return self.space_rows(chosen.astype(np.int64, copy=False))

    def tile(self, positions: IntArray | None = None) -> FloatArray:
        """The values of ``positions`` (every row when ``None``), formed now."""
        return np.asarray(self.source.read(self.space_rows(positions)), dtype=float)

    def tiles(self, width: int = 1) -> Iterator[tuple[slice, FloatArray]]:
        """``(positions, values)`` of consecutive row tiles covering every row."""
        step = tile_rows(self.n_nodes, width)
        for start in range(0, self.n, step):
            stop = min(start + step, self.n)
            yield slice(start, stop), self.tile(np.arange(start, stop, dtype=np.int64))

    def same_rows(self, other: _Lazy) -> bool:
        """Whether ``other`` reads the same rows of the same-sized space."""
        if self.n_space != other.n_space or self.n != other.n:
            return False
        if self.rows is None or other.rows is None:
            return self.rows is None and other.rows is None
        return bool(np.array_equal(self.rows, other.rows))


@dataclass(frozen=True, eq=False)
class NodeArms(_Lazy):
    """The outcome regression at every quadrature node, read a row tile at a time.

    Parameters
    ----------
    codes : tuple of float
        The arm codes, in column order.
    source : object
        What :meth:`tile` reads: a chain of pending operations over the stored values.
    rows : ndarray or None
        The rows of the index space this mapping covers, in order; ``None`` for all.
    n_space : int
        Rows of the index space.
    """

    _kind = "node predictions"

    @classmethod
    def from_folds(cls, codes: Sequence[float], predictions: Any) -> NodeArms:
        """Arms over per-fold ``(n_f, K)`` predictions (``NodePredictions``)."""
        n = int(sum(int(test.size) for test in predictions.tests))
        return cls(tuple(float(code) for code in codes), _Folded(predictions), None, n)

    @classmethod
    def from_matrix(cls, codes: Sequence[float], matrix: FloatArray) -> NodeArms:
        """Arms over one ``(n, K)`` matrix, column ``k`` at code ``codes[k]``."""
        values = np.ascontiguousarray(matrix, dtype=float)
        return cls(tuple(float(code) for code in codes), _Dense(values), None, values.shape[0])

    def check_shape(self, observed: FloatArray, what: str) -> None:
        """Refuse a mapping whose rows do not match ``observed``."""
        _check_codes(self.codes, what)
        if np.shape(observed) != (self.n,):
            raise ValueError(
                f"{what} node arms cover {self.n} row(s), but the observed array has shape "
                f"{np.shape(observed)}"
            )

    def restrict(self, index: Any) -> NodeArms:
        """The same arms on a row subset (positions or a mask): a pending operation."""
        return NodeArms(self.codes, self.source, self._restricted_rows(index), self.n_space)

    def shrink(self, lower: float, upper: float) -> NodeArms:
        """Pull every value into ``[lower, upper]``, as ``InitialFit.started`` does."""
        return NodeArms(
            self.codes,
            _Step(self.source, "shrink", None, None, (lower, upper)),
            self.rows,
            self.n_space,
        )

    def stepped(
        self,
        kind: Literal["logistic", "linear"],
        covariates: NodeCovariates,
        epsilon: FloatArray,
    ) -> NodeArms:
        """Move every value along ``covariates`` by ``epsilon``: a pending operation.

        ``logistic`` is ``expit(logit(q) + H epsilon)`` and ``linear`` is
        ``q + H epsilon``, node by node, the eager solvers' update
        (:func:`~cleverly.fluctuation.iterative.apply_logistic`).
        """
        if not isinstance(covariates, NodeCovariates):
            raise TypeError("node arms move along node covariates only")
        if covariates.codes != self.codes or not self.same_rows(covariates):
            raise ValueError("node arms and their covariates must cover the same nodes and rows")
        coefficients = np.array(epsilon, dtype=float).reshape(-1)
        return NodeArms(
            self.codes,
            _Step(self.source, kind, covariates.source, coefficients, None),
            self.rows,
            self.n_space,
        )

    @property
    def width(self) -> int:
        """The widest covariate a pending step reads (1 with none): what a tile is sized for."""
        widest, source = 1, self.source
        while isinstance(source, _Step):
            if source.epsilon is not None:
                widest = max(widest, int(np.size(source.epsilon)))
            source = source.parent
        return widest

    @property
    def pending(self) -> int:
        """Pending operations between the stored values and this mapping's values."""
        return _depth(self.source)

    def materialize(self) -> tuple[NodeArms, float, float]:
        """Form every value once, in row tiles, and keep them as one ``(n, K)`` matrix.

        Returns
        -------
        tuple of (NodeArms, float, float)
            The arms over the formed values, with no pending operation, and the smallest
            and largest value (the linear fluctuation's range check reads them).
        """
        if isinstance(self.source, _Dense) and self.rows is None:
            values = self.source.matrix
            return self, float(values.min()), float(values.max())
        out = np.empty((self.n, self.n_nodes), dtype=float)
        low, high = np.inf, -np.inf
        for positions, values in self.tiles(self.width):
            out[positions] = values
            low = min(low, float(values.min()))
            high = max(high, float(values.max()))
        return NodeArms(self.codes, _Dense(out), None, self.n), low, high


@dataclass(frozen=True, eq=False)
class NodeCovariates(_Lazy):
    """The clever covariate at every quadrature node, ``(n, K, p)``, read a row tile at a time.

    Parameters
    ----------
    codes : tuple of float
        The arm codes, in column order.
    source : object
        What :meth:`tile` reads, ``(m, K, p)`` per tile of ``m`` rows.
    rows : ndarray or None
        The rows of the index space this mapping covers; ``None`` for all.
    n_space : int
        Rows of the index space.
    dim : int
        ``p``.
    """

    dim: int = 0

    _kind = "node covariates"

    def check_shape(self, observed: FloatArray, what: str) -> None:
        """Refuse a mapping whose rows or columns do not match ``observed``."""
        _check_codes(self.codes, what)
        if np.shape(observed) != (self.n, self.dim):
            raise ValueError(
                f"{what} node covariates are ({self.n}, K, {self.dim}), but the observed "
                f"covariate has shape {np.shape(observed)}"
            )

    def restrict(self, index: Any) -> NodeCovariates:
        """The same covariates on a row subset: a pending operation."""
        return NodeCovariates(
            self.codes, self.source, self._restricted_rows(index), self.n_space, self.dim
        )

    def scaled(self, multiplier: FloatArray) -> NodeCovariates:
        """Every row's covariate times its own ``multiplier`` (an ``(n,)`` array)."""
        values = np.asarray(multiplier, dtype=float).reshape(-1)
        if values.shape != (self.n,):
            raise ValueError("a row multiplier needs one value per row")
        full = np.zeros(self.n_space, dtype=float)
        full[self.space_rows()] = values
        return NodeCovariates(
            self.codes, _Scaled(self.source, full), self.rows, self.n_space, self.dim
        )

    def columns(self, columns: slice, factor: float) -> NodeCovariates:
        """Columns ``columns`` of the covariate times ``factor``: a pending operation.

        One stratum's block of a stratified covariate with its ``1 / P_n(S = s)`` scale
        undone (:func:`~cleverly.estimators._strata.unscale_block`).
        """
        return _block_of(self, columns, factor)

    def block(self, multipliers: Sequence[FloatArray], width: int) -> NodeCovariates:
        """The stratified covariate: one ``p``-wide block per multiplier, side by side."""
        fulls = []
        for multiplier in multipliers:
            values = np.asarray(multiplier, dtype=float).reshape(-1)
            if values.shape != (self.n,):
                raise ValueError("a stratum multiplier needs one value per row")
            full = np.zeros(self.n_space, dtype=float)
            full[self.space_rows()] = values
            fulls.append(full)
        if width != self.dim * len(fulls):
            raise ValueError("a block covariate's width is the blocks times their columns")
        return NodeCovariates(
            self.codes, _Blocks(self.source, tuple(fulls)), self.rows, self.n_space, width
        )


def _block_of(covariates: NodeCovariates, columns: slice, factor: float) -> NodeCovariates:
    """``covariates``' columns ``columns`` times ``factor``: one stratum's block, unscaled."""
    width = len(range(*columns.indices(covariates.dim)))
    return NodeCovariates(
        covariates.codes,
        _Columns(covariates.source, columns, float(factor)),
        covariates.rows,
        covariates.n_space,
        width,
    )


def _check_codes(codes: tuple[float, ...], what: str) -> None:
    if not codes:
        raise ValueError(f"a {what} needs at least one counterfactual arm")
    for code in codes:
        if not isinstance(code, float):
            raise TypeError(
                f"{what} arm keys must be floats (the treatment level the arm sets), "
                f"but got {code!r} of type {type(code).__name__}"
            )


def stitch_lazy(pieces: Sequence[tuple[IntArray, _Lazy]], n: int) -> Any:
    """One lazy mapping from per-fold ones, each covering its own rows of ``n``.

    ``pieces[f] = (index, piece)``: row ``index[j]`` of the result reads row ``j`` of
    ``piece``.  The folds partition the sample, so each row is read from exactly one piece.
    """
    if not pieces:
        raise ValueError("stitching needs at least one piece")
    first = pieces[0][1]
    owner = np.full(n, -1, dtype=np.int64)
    local = np.empty(n, dtype=np.int64)
    for f, (index, piece) in enumerate(pieces):
        rows = np.asarray(index, dtype=np.int64)
        if type(piece) is not type(first) or piece.codes != first.codes:
            raise ValueError("stitching lazy arms that describe different nodes")
        if rows.size != piece.n:
            raise ValueError("a stitched piece must cover its own rows")
        owner[rows] = f
        local[rows] = np.arange(rows.size, dtype=np.int64)
    if bool(np.any(owner < 0)):
        raise ValueError(
            f"the pieces cover {int(np.sum(owner >= 0))} of {n} rows; a stitched mapping "
            "needs a partition of the sample, which is what the validation folds are"
        )
    source = _Stitched(tuple(piece for _, piece in pieces), owner, local)
    if isinstance(first, NodeCovariates):
        return NodeCovariates(first.codes, source, None, n, first.dim)
    return NodeArms(first.codes, source, None, n)


# ------------------------------------------------------------------ sources


@dataclass(frozen=True, eq=False)
class _Folded:
    """The initial predictions, per fold, as the outcome fit returned them."""

    predictions: Any

    def read(self, rows: IntArray) -> FloatArray:
        return np.asarray(
            self.predictions.block(rows, 0, int(self.predictions.n_nodes)), dtype=float
        )


@dataclass(frozen=True, eq=False)
class _Dense:
    """Values formed once, ``(n, K)``."""

    matrix: FloatArray

    def read(self, rows: IntArray) -> FloatArray:
        return np.asarray(self.matrix[rows], dtype=float)


@dataclass(frozen=True, eq=False)
class _Step:
    """One pending operation on the values of ``parent``."""

    parent: Any
    kind: str
    covariates: Any
    epsilon: FloatArray | None
    pair: tuple[float, float] | None

    def read(self, rows: IntArray) -> FloatArray:
        # Walk to the stored values without recursion: one-step targeting can take
        # thousands of steps.  Each covariate source is read once per tile.
        chain: list[_Step] = []
        node: Any = self
        while isinstance(node, _Step):
            chain.append(node)
            node = node.parent
        values = np.asarray(node.read(rows), dtype=float)
        covariates: dict[int, FloatArray] = {}
        for step in reversed(chain):
            if step.kind == "shrink":
                assert step.pair is not None
                values = bound(values, *step.pair)
                continue
            key = id(step.covariates)
            if key not in covariates:
                covariates[key] = np.asarray(step.covariates.read(rows), dtype=float)
            assert step.epsilon is not None
            shift = covariates[key] @ step.epsilon
            values = expit(logit(values) + shift) if step.kind == "logistic" else values + shift
        return values


def _depth(source: Any) -> int:
    depth = 0
    while isinstance(source, _Step):
        depth += 1
        source = source.parent
    return depth


@dataclass(frozen=True, eq=False)
class _Stitched:
    """Rows read from the piece that owns them."""

    pieces: tuple[_Lazy, ...]
    owner: IntArray
    local: IntArray

    def read(self, rows: IntArray) -> FloatArray:
        index = np.asarray(rows, dtype=np.int64)
        at = self.owner[index]
        first = self.pieces[0]
        trailing = (
            (first.n_nodes, first.dim) if isinstance(first, NodeCovariates) else (first.n_nodes,)
        )
        out = np.empty((index.size, *trailing), dtype=float)
        for f in np.unique(at):
            chosen = at == f
            out[chosen] = self.pieces[int(f)].tile(self.local[index[chosen]])
        return out


@dataclass(frozen=True, eq=False)
class _Scaled:
    """A covariate times a per-row multiplier (stored over the index space)."""

    parent: Any
    multiplier: FloatArray

    def read(self, rows: IntArray) -> FloatArray:
        values = np.asarray(self.parent.read(rows), dtype=float)
        return values * self.multiplier[rows][:, None, None]


@dataclass(frozen=True, eq=False)
class _Blocks:
    """One block per multiplier, concatenated along the covariate axis."""

    parent: Any
    multipliers: tuple[FloatArray, ...]

    def read(self, rows: IntArray) -> FloatArray:
        values = np.asarray(self.parent.read(rows), dtype=float)
        width = values.shape[2]
        # Each block is written into its columns: concatenating a list of scaled copies held
        # the tile twice (X142 9z review).
        out = np.empty((*values.shape[:2], width * len(self.multipliers)), dtype=float)
        for s, multiplier in enumerate(self.multipliers):
            np.multiply(
                values,
                multiplier[rows][:, None, None],
                out=out[:, :, s * width : (s + 1) * width],
            )
        return out


@dataclass(frozen=True, eq=False)
class _Columns:
    """Some columns of a covariate, times a constant."""

    parent: Any
    columns: slice
    factor: float

    def read(self, rows: IntArray) -> FloatArray:
        values = np.asarray(self.parent.read(rows), dtype=float)
        return values[:, :, self.columns] * self.factor

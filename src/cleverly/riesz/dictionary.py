"""The dictionary of a direct Riesz representer: the default sieve, its schedule and its kind.

A direct representer of stage ``j`` is a linear combination of the columns
``b_j(x) = cell_j(x) * q_j(h)``: the stage's intervention-cell indicator (``1(A = a)`` for an
arm mean, 1 for a modified treatment policy) times functions of the stage history ``h``.

The **default** ``q_j`` is the column 1 followed by the full tensor product of cosine bases
``{1, sqrt(2) cos(pi u), ..., sqrt(2) cos(pi (J - 1) u)}``, one per continuous history column
after its empirical-CDF transform ``u`` to ``[0, 1]``, fully crossed with the indicators of the
joint levels of the categorical history columns. The fit classifies a column as categorical
when it has at most two distinct values across the whole point sample or the rows at risk at
a longitudinal node. The dose of a modified treatment policy is always continuous. Each fold
uses only its eligible training rows for the empirical CDFs and categorical levels.
With ``d_c`` continuous columns and ``L`` joint levels the
dictionary has ``p = 1 + L J^{d_c}`` columns, and ``J(n) = max(4, floor(n^{1/5}))`` grows with
the training size ``n`` without bound, so the span becomes dense in ``L2`` of the history while
every column stays bounded by ``2^{d_c/2}`` (Chernozhukov, Newey and Singh 2022,
arXiv:1809.05224v5, Assumptions 1, 4 and 8). Above
:data:`~cleverly.riesz._refusals.DICTIONARY_LIMIT` columns the fit refuses (R-D4) before any
learner.

The default is declared as a :class:`cleverly.bases.Sieve` over a :class:`cleverly.bases.Tensor`
of :class:`cleverly.bases.Cosine` factors, built per fit with each factor's size equal to the
schedule's value at the fit's largest training size, so the cap of :meth:`Sieve.at` never binds.

:func:`dictionary_kind` classifies a user dictionary by what the rate theorems need of it
(plan 2.4): ``"sieve"`` (dense, bounded), ``"sieve_unbounded"`` (dense, unbounded after
scaling), ``"saturated"`` (the full cell-indicator design of an all-categorical history) or
``"fixed"`` (anything else, whose interval is withheld).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import reduce
from hashlib import sha256
from typing import Any, Final, Literal, overload

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from ..bases import BSpline, Constant, Cosine, Indicators, Sieve, Tensor
from ..exceptions import MethodConfigurationError

__all__ = [
    "CELLS",
    "TERM_FLOOR",
    "DictionaryKind",
    "StageDictionary",
    "check_dictionary",
    "default_columns",
    "default_sieve",
    "dictionary_kind",
    "fit_dictionary",
    "history_kinds",
    "terms_per_column",
]

#: The fewest cosine terms per continuous column: the size that did best in the prototype at
#: n <= 4,000 (plan 2.4).
TERM_FLOOR: Final[int] = 4

#: The name of the joint categorical level column inside the default tensor.
CELLS: Final[str] = "(cells)"

#: Where a dictionary stands against CNS Assumption 1 (plan 2.4).
DictionaryKind = Literal["sieve", "sieve_unbounded", "saturated", "fixed"]

#: The sample sizes at which a callable user schedule is read to decide whether it grows.
_GROWTH_PROBES: Final[tuple[int, int]] = (1_000, 1_000_000_000)


def _fifth_root(n: int) -> int:
    """``floor(n ** (1/5))`` in integers, so an exact fifth power never loses a term."""
    root = round(float(n) ** 0.2)
    while root**5 > n:
        root -= 1
    while (root + 1) ** 5 <= n:
        root += 1
    return root


def terms_per_column(n_train: int) -> int:
    """The default schedule ``J(n) = max(4, floor(n^{1/5}))`` of cosine terms per column.

    Parameters
    ----------
    n_train : int
        The training size: the moment rows of the outer training fold.

    Returns
    -------
    int
        The number of terms, the constant included.
    """
    return max(TERM_FLOOR, _fifth_root(int(n_train)))


def _cosines(n_train: int) -> int:
    """The schedule in :class:`cleverly.bases.Cosine` units: cosines beside the constant."""
    return terms_per_column(n_train) - 1


def default_columns(n_continuous: int, n_levels: int, terms: int) -> int:
    """The column count ``p = 1 + L J^{d_c}`` of the default dictionary.

    Parameters
    ----------
    n_continuous : int
        ``d_c``, the continuous history columns.
    n_levels : int
        ``L``, the joint categorical levels.
    terms : int
        ``J``, the terms per continuous column.

    Returns
    -------
    int
        The cell column plus the crossed tensor.
    """
    return 1 + int(n_levels) * int(terms) ** int(n_continuous)


def default_sieve(continuous: Sequence[str], n_levels: int, n_max: int) -> Sieve:
    """The default sieve over named continuous columns and ``n_levels`` joint levels.

    Parameters
    ----------
    continuous : sequence of str
        The continuous history columns, read on their empirical-CDF scale ``[0, 1]``.
    n_levels : int
        The joint categorical levels, coded ``0 .. L - 1`` in the column :data:`CELLS`. A
        single level adds no factor.
    n_max : int
        The largest training size of the fit: each factor carries the schedule's size there.

    Returns
    -------
    Sieve
        The tensor of cosine factors crossed with the level indicators, with the schedule.
    """
    size = _cosines(n_max)
    factors: list[Any] = [Cosine([name], size, domains={name: (0.0, 1.0)}) for name in continuous]
    if n_levels > 1:
        factors.append(Indicators(CELLS, tuple(range(int(n_levels))), intercept=False))
    return Sieve(reduce(Tensor, factors) if factors else Constant(), _cosines)


def history_kinds(
    history: FloatArray, rows: BoolArray, *, continuous: Sequence[bool] | None = None
) -> tuple[bool, ...]:
    """Which history columns are continuous on the training rows.

    Parameters
    ----------
    history : ndarray of shape (n, d)
        The stage history.
    rows : ndarray of bool
        The training rows the classification reads.
    continuous : sequence of bool or None
        Columns declared continuous whatever their values, such as a dose.

    Returns
    -------
    tuple of bool
        ``True`` for a column with more than two distinct training values or declared
        continuous.
    """
    values = np.asarray(history, dtype=float)
    mask = np.asarray(rows, dtype=bool)
    declared = (False,) * values.shape[1] if continuous is None else tuple(continuous)
    return tuple(
        bool(declared[c]) or np.unique(values[mask, c]).size > 2 for c in range(values.shape[1])
    )


def _factors(basis: Any) -> list[Any] | None:
    """The factors of a nested :class:`~cleverly.bases.Tensor`, or ``None`` for another shape."""
    if isinstance(basis, Tensor):
        left, right = _factors(basis.left), _factors(basis.right)
        return None if left is None or right is None else [*left, *right]
    if isinstance(basis, (Cosine, BSpline, Indicators)):
        return [basis]
    return None


def _covers(factors: Sequence[Any], names: Sequence[str], continuous: Sequence[bool]) -> bool:
    """Whether the factors read every history column once, each continuous one by a series."""
    seen: list[str] = []
    for factor in factors:
        columns = tuple(factor.columns)
        if len(columns) != 1:
            return False
        seen.append(columns[0])
    if sorted(seen) != sorted(names):
        return False
    kind = dict(zip(names, continuous, strict=True))
    return all(
        not (kind[factor.columns[0]] and isinstance(factor, Indicators)) for factor in factors
    )


def _grows(size: Any) -> bool:
    """Whether a sieve's size is a callable schedule that grows between the probes.

    A mapping schedule holds a last entry, so it is bounded. A callable cannot be inspected, so
    it is read at :data:`_GROWTH_PROBES`; a schedule that is equal there is read as bounded.
    """
    if not callable(size):
        return False
    small, large = (int(size(n)) for n in _GROWTH_PROBES)
    return large > small


def dictionary_kind(
    dictionary: Any, names: Sequence[str], continuous: Sequence[bool]
) -> DictionaryKind:
    """Classify a direct representer's dictionary against CNS Assumption 1 (plan 2.4).

    Parameters
    ----------
    dictionary : Sieve, basis or None
        ``None`` is the default sieve.
    names : sequence of str
        The stage history columns.
    continuous : sequence of bool
        Which history columns are continuous.

    Returns
    -------
    {"sieve", "sieve_unbounded", "saturated", "fixed"}
        ``"sieve"`` for the default, and for a user sieve whose largest member is a full
        tensor of single-column :class:`~cleverly.bases.Cosine` factors over the continuous
        history columns crossed with :class:`~cleverly.bases.Indicators` of the categorical
        ones, with a callable schedule that grows; ``"sieve_unbounded"`` for the same shape
        with a :class:`~cleverly.bases.BSpline` factor; ``"saturated"`` for a fixed tensor of
        indicators with declared levels over an all-categorical history; ``"fixed"`` for
        every other dictionary (an additive, interaction or user basis, a partial tensor, or a
        sieve of fixed size).
    """
    if dictionary is None:
        return "sieve"
    if isinstance(dictionary, Sieve):
        factors = _factors(dictionary.basis)
        if (
            factors is None
            or not _grows(dictionary.size)
            or not _covers(factors, names, continuous)
        ):
            return "fixed"
        if any(isinstance(factor, BSpline) for factor in factors):
            return "sieve_unbounded"
        return "sieve"
    factors = _factors(dictionary)
    if (
        factors is not None
        and not any(continuous)
        and all(isinstance(factor, Indicators) and factor.levels for factor in factors)
        and _covers(factors, names, continuous)
    ):
        return "saturated"
    return "fixed"


def _grown(basis: Any, size: int) -> Any:
    """``basis`` with every series factor at ``size``, as :meth:`Sieve.at` would without a cap."""
    if isinstance(basis, Tensor):
        return Tensor(_grown(basis.left, size), _grown(basis.right, size))
    if isinstance(basis, Cosine):
        return replace(basis, size=size)
    if isinstance(basis, BSpline):
        return replace(basis, n_interior_knots=size)
    return basis


def _ecdf(knots: FloatArray, values: FloatArray) -> FloatArray:
    """The training empirical CDF of one column at ``values``."""
    return np.searchsorted(knots, values, side="right") / float(knots.size)


DIGEST_ROWS: Final = 4096
_CHANGED: Final = "Riesz dictionary training data changed after fitting."


def _column_digest(observed: FloatArray, column: int) -> bytes:
    """Hash one logical column in row order, even for a strided history."""
    digest = sha256()
    for start in range(0, len(observed), DIGEST_ROWS):
        digest.update(
            memoryview(np.ascontiguousarray(observed[start : start + DIGEST_ROWS, column]))
        )
    return digest.digest()


def _rows_digest(rows: IntArray) -> bytes:
    return sha256(memoryview(rows)).digest()


def _sorted_column(observed: FloatArray, rows: IntArray | BoolArray, column: int) -> FloatArray:
    values = observed[rows, column]
    values.sort()
    return values


@dataclass(frozen=True)
class _Support:
    """The observed history and its fingerprints, shared by all folds of a stage.

    Parameters
    ----------
    observed : ndarray
        The stage's observed history by reference.
    shape : tuple of int
        Its fitted dimensions.
    dtype : str
        Its fitted NumPy dtype string.
    positions : tuple of int
        The continuous columns in history order.
    digests : tuple of bytes
        One SHA-256 digest per continuous column in that order.
    """

    observed: FloatArray
    shape: tuple[int, ...]
    dtype: str
    positions: tuple[int, ...]
    digests: tuple[bytes, ...]


@dataclass(frozen=True)
class _Knots(Sequence[FloatArray]):
    """Uncached, detached sorted training columns in continuous-column order.

    Parameters
    ----------
    source : _Support
        The shared stage history and fingerprints.
    rows : ndarray
        The representer's private training indices for this fold.
    n_train : int
        The original number of training indices.
    digest : bytes
        The SHA-256 digest of the fitted index vector.
    """

    source: _Support
    rows: IntArray
    n_train: int
    digest: bytes

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.rows.flags.writeable = False

    def __len__(self) -> int:
        return len(self.source.positions)

    def _check_rows(self) -> None:
        if (
            self.source.observed.shape != self.source.shape
            or self.source.observed.dtype.str != self.source.dtype
            or self.rows.shape != (self.n_train,)
            or self.rows.dtype != np.int64
            or not self.rows.flags.c_contiguous
            or _rows_digest(self.rows) != self.digest
        ):
            raise ValueError(_CHANGED)

    def _column(self, index: int) -> FloatArray:
        source = self.source
        column = source.positions[index]
        if _column_digest(source.observed, column) != source.digests[index]:
            raise ValueError(_CHANGED)
        return _sorted_column(source.observed, self.rows, column)

    @overload
    def __getitem__(self, index: int) -> FloatArray: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[FloatArray, ...]: ...

    def __getitem__(self, index: int | slice) -> FloatArray | tuple[FloatArray, ...]:
        self._check_rows()
        if isinstance(index, slice):
            return tuple(self._column(i) for i in range(*index.indices(len(self))))
        return self._column(index)


@dataclass(frozen=True)
class StageDictionary:
    """One stage's dictionary as fitted on one outer training fold.

    Parameters
    ----------
    names : tuple of str
        The history columns, in the order of the history array.
    continuous : tuple of bool
        Which columns are continuous across the whole point sample or the node's at-risk
        rows. These flags are shared across folds even if a training fold has fewer levels.
    kind : {"sieve", "sieve_unbounded", "saturated", "fixed"}
        The dictionary's kind.
    basis : Basis
        The member evaluated on the history: the default tensor on the empirical-CDF scale,
        or the user's basis on the raw columns.
    knots : sequence of ndarray
        The sorted training values of each continuous column, the support of its
        empirical-CDF transform. A fitted representer reconstructs each requested vector
        by sorting the observed training values after checking the column and row indices
        against their saved fingerprints. Each read returns a detached array and costs
        one training-column sort. Standalone dictionaries store an eager tuple.
    levels : ndarray of shape (L, k)
        The default dictionary's joint categorical levels of the training rows, one row per
        level in code (lexicographic) order over the ``k`` categorical columns; one empty row
        when there are none. A declared dictionary never codes the joint levels, so it holds
        none (shape ``(0, k)``).
    column_values : tuple of ndarray
        The sorted training values of each categorical column, which the appendix start reads.
    terms : int or None
        ``J``, the cosine terms per continuous column of the default dictionary; ``None`` for
        a user dictionary.
    n_train : int
        The training size the member was chosen at.
    _metadata_only : bool
        Whether this is an unevaluable sizing record awaiting its observed support.
    _low_limit : int or None
        The prefix needed by a temporary appendix solve. Fitted results keep the full helper.
    """

    names: tuple[str, ...]
    continuous: tuple[bool, ...]
    kind: DictionaryKind
    basis: Any
    knots: Sequence[FloatArray]
    levels: FloatArray
    column_values: tuple[FloatArray, ...]
    terms: int | None
    n_train: int
    _metadata_only: bool = False
    _low_limit: int | None = None

    def support_count(self, tuning: str | None) -> int:
        """Count the sorted columns needed for a solve or replay.

        Parameters
        ----------
        tuning : {"theorem", "appendix"} or None
            The solver tuning, or ``None`` for prediction and diagnostics.

        Returns
        -------
        int
            All continuous columns for the default dictionary. A declared dictionary
            needs only the continuous terms in the appendix start, if any.
        """
        from .min_distance import low_size

        if self.default:
            return sum(self.continuous)
        if tuning == "appendix":
            return min(sum(self.continuous), low_size(self.n_columns) - 1)
        return 0

    def _working(self, tuning: str | None = None) -> StageDictionary:
        """One traversal's support, shared across blocks and members."""
        from .min_distance import low_size

        count = self.support_count(tuning)
        return replace(
            self,
            knots=self.knots[:count] if count else (),
            _low_limit=low_size(self.n_columns) if tuning == "appendix" else None,
        )

    @property
    def default(self) -> bool:
        """Whether this is the default sieve."""
        return self.terms is not None

    @property
    def low_width(self) -> int:
        """Full appendix width before truncation, including the constant."""
        indicators = sum(max(0, len(values) - 1) for values in self.column_values)
        return 1 + sum(self.continuous) + indicators

    @property
    def n_columns(self) -> int:
        """``p``, the dictionary's columns, the cell column included."""
        return 1 + int(self.basis.n_terms)

    def evaluate(self, history: FloatArray) -> FloatArray:
        """``q(h)``: the column 1 followed by the member's columns, at each history row.

        The caller multiplies by the stage's cell indicator. A row whose categorical levels
        the training rows never held gets zero on every crossed column.

        Parameters
        ----------
        history : ndarray of shape (n, d)
            The history at the state the representer is evaluated at.

        Returns
        -------
        ndarray of shape (n, p)
            The dictionary columns, before the cell indicator and the scaling.
        """
        if self._metadata_only:
            raise ValueError("Riesz dictionary metadata cannot be evaluated before binding.")
        h = np.asarray(history, dtype=float)
        n = h.shape[0]
        frame: dict[str, FloatArray]
        if not self.default:
            frame = {name: h[:, c] for c, name in enumerate(self.names)}
            block = np.asarray(self.basis.evaluate(frame), dtype=float).reshape(n, -1)
            return np.column_stack([np.ones(n), block])
        frame = {}
        positions = [c for c, flag in enumerate(self.continuous) if flag]
        for c, knots in zip(positions, self.knots, strict=True):
            frame[self.names[c]] = _ecdf(knots, h[:, c])
        codes, known = self._codes(h)
        frame[CELLS] = codes
        block = np.asarray(self.basis.evaluate(frame), dtype=float).reshape(n, -1)
        block[~known] = 0.0
        return np.column_stack([np.ones(n), block])

    def low_columns(self, history: FloatArray) -> FloatArray:
        """The candidate columns of the appendix tuning's start ``b^low`` (plan 2.4, D13).

        The column 1, then the empirical-CDF main term of each continuous history column,
        then the indicator of each categorical column's training levels after its first. The
        caller multiplies by the cell indicator and keeps the first
        :func:`~cleverly.riesz.min_distance.low_size` of them.

        Parameters
        ----------
        history : ndarray of shape (n, d)
            The history at the state the start is evaluated at.

        Returns
        -------
        ndarray of shape (n, k)
            The candidate columns, in that order.
        """
        if self._metadata_only:
            raise ValueError("Riesz dictionary metadata cannot be evaluated before binding.")
        h = np.asarray(history, dtype=float)
        columns = [np.ones(h.shape[0])]
        positions = [c for c, flag in enumerate(self.continuous) if flag]
        knots_used = self.knots
        if self._low_limit is not None:
            positions = positions[: self._low_limit - 1]
            knots_used = knots_used[: len(positions)]
        for c, knots in zip(positions, knots_used, strict=True):
            columns.append(_ecdf(knots, h[:, c]))
        categorical = [c for c, flag in enumerate(self.continuous) if not flag]
        for c, values in zip(categorical, self.column_values, strict=True):
            for value in values[1:]:
                if len(columns) == self._low_limit:
                    return np.column_stack(columns)
                columns.append((h[:, c] == value).astype(float))
        return np.column_stack(columns)

    def _codes(self, history: FloatArray) -> tuple[FloatArray, BoolArray]:
        """The joint level code of each row, and whether the training rows held it."""
        categorical = [c for c, flag in enumerate(self.continuous) if not flag]
        n = history.shape[0]
        if not categorical:
            return np.zeros(n), np.ones(n, dtype=bool)
        n_levels = self.levels.shape[0]
        stacked = np.vstack([self.levels, history[:, categorical] + 0.0])
        _, inverse = np.unique(stacked, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        code_of = np.full(int(inverse.max()) + 1, -1, dtype=np.int64)
        code_of[inverse[:n_levels]] = np.arange(n_levels)
        found = code_of[inverse[n_levels:]]
        known = found >= 0
        return np.where(known, found, 0).astype(float), known


def fit_dictionary(
    dictionary: Any,
    history: FloatArray,
    rows: BoolArray,
    *,
    names: Sequence[str],
    declared_continuous: Sequence[bool],
    n_max: int,
    metadata_only: bool = False,
) -> StageDictionary:
    """One stage's dictionary on one outer training fold, before any learner.

    Parameters
    ----------
    dictionary : Sieve, basis or None
        The declared dictionary; ``None`` for the default sieve.
    history : ndarray of shape (n, d)
        The stage history at the observed state.
    rows : ndarray of bool
        The fold's training moment rows.
    names : sequence of str
        The history column names.
    declared_continuous : sequence of bool
        Columns continuous by declaration, such as a dose.
    n_max : int
        The fit's largest training size, which sizes the default sieve's factors.
    metadata_only : bool
        Skip continuous support for internal planning. Bind before evaluation.

    Returns
    -------
    StageDictionary
        The member at this fold's training size, with its transform and levels.
    """
    mask = np.asarray(rows, dtype=bool)
    n_train = int(np.count_nonzero(mask))
    h = np.asarray(history, dtype=float)
    continuous = history_kinds(h, mask, continuous=declared_continuous)
    positions = [c for c, flag in enumerate(continuous) if flag]
    categorical = [c for c, flag in enumerate(continuous) if not flag]
    knots = () if metadata_only else tuple(_sorted_column(h, mask, c) for c in positions)
    column_values = tuple(np.unique(h[mask, c] + 0.0) for c in categorical)
    if dictionary is not None:
        kind = dictionary_kind(dictionary, names, continuous)
        if isinstance(dictionary, Sieve):
            member = (
                _grown(dictionary.basis, dictionary.size_at(n_train))
                if kind in ("sieve", "sieve_unbounded")
                else dictionary.at(n_train)
            )
        else:
            member = dictionary
        levels = np.zeros((0, len(categorical)))
        return StageDictionary(
            tuple(names),
            continuous,
            kind,
            member,
            knots,
            levels,
            column_values,
            None,
            n_train,
            _metadata_only=metadata_only,
        )
    levels = (
        np.unique(h[np.ix_(mask, categorical)] + 0.0, axis=0) if categorical else np.zeros((1, 0))
    )
    sieve = default_sieve([names[c] for c in positions], len(levels), n_max)
    member = sieve.at(n_train)
    return StageDictionary(
        tuple(names),
        continuous,
        "sieve",
        member,
        knots,
        levels,
        column_values,
        terms_per_column(n_train),
        n_train,
        _metadata_only=metadata_only,
    )


def check_dictionary(dictionary: Any) -> None:
    """Refuse a declared dictionary the direct learner cannot size.

    Parameters
    ----------
    dictionary : Any
        The ``DirectRiesz(dictionary=)`` value.

    Raises
    ------
    MethodConfigurationError
        For a :class:`~cleverly.bases.Sieve` whose size is chosen by cross-validation: the
        direct learner tunes its penalty, never the dictionary's size, so the size must be an
        integer or a declared schedule.
    """
    if isinstance(dictionary, Sieve) and dictionary.chosen_by_cv:
        raise MethodConfigurationError(
            "DirectRiesz(dictionary=Sieve(..., size='cv')) has no rule for choosing the "
            "dictionary's size: the direct learner cross-validates its penalty, not the "
            "dictionary. Declare an integer size or a schedule n -> size, or pass "
            "dictionary=None for the default sieve"
        )

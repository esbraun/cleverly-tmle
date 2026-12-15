r"""Hazard learners for the continuous-time survival engine.

A hazard learner fits one cause-specific hazard from ``(X, time, event)``, where ``event`` is a
0/1 indicator of the modelled cause and every other unit is censored for it, and returns
cumulative hazards :math:`\Lambda(t \mid x)` at requested times.  The first column of ``X`` is
the treatment by contract: the engine builds ``X = [A, L]``.

:class:`CoxHazard` is the proportional-hazards model fitted by Newton's method on the Breslow
partial likelihood, with the Breslow baseline hazard (Breslow 1972; Cox 1972).
:class:`StratifiedNelsonAalen` is the Nelson-Aalen estimator within each cell of discrete
columns, which is saturated on discrete covariates.  :func:`select_hazard` chooses among a
library of Cox models by the cross-validated partial likelihood of Verweij and van Houwelingen
(1993), as ``concrete`` selects its hazards, and refits the winner on every row.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .._refusal import NO_ALTERNATIVE, RefusalReason
from .._typing import FloatArray, IntArray
from .._warnings import warn as _warn
from ..exceptions import CapabilityError, ConvergenceWarning, DataError

__all__ = [
    "CoxHazard",
    "HazardSelection",
    "StratifiedNelsonAalen",
    "partial_log_likelihood",
    "select_hazard",
]


def _gap(text: str) -> CapabilityError:
    """A refusal of a composition the continuous-time engine has no source or study for."""
    return CapabilityError(
        text, reason=RefusalReason.IMPLEMENTATION_GAP, alternative=NO_ALTERNATIVE, roadmap="X6"
    )


CoxTerms = Literal["treatment", "main", "interaction"]

#: Newton stops when the largest absolute score entry, on the standardized scale, is below
#: this value (or, after all :data:`_MAX_NEWTON` steps, below :data:`_SCORE_TOL_PER_EVENT` per
#: event).
_SCORE_TOL: Final = 1e-10
_MAX_NEWTON: Final = 100
#: A fit that takes all :data:`_MAX_NEWTON` steps is converged when its largest absolute score
#: entry is below this value times the number of events: the score is a sum over the events,
#: and its rounding floor grows with their count.
_SCORE_TOL_PER_EVENT: Final = 1e-10
#: A Newton step below this share of the coefficients' size is below rounding: converged.
_STEP_TOL: Final = 1e-12
#: The relative rounding level of the log partial likelihood: a sum over thousands of events
#: (and with delayed entry, of risk sets that are differences of two running sums) carries noise
#: near ``1e-14 |l|``.  A Newton step whose predicted gain is below
#: ``_GAIN_ROUNDING * max(1, |l|)`` cannot be checked by the likelihood, so it is taken whole.
_GAIN_ROUNDING: Final = 1e-13
#: The largest Newton step, as a share of ``1 + max |beta|``, taken whole under that rule.
_WHOLE_STEP: Final = 1e-6
#: The widest spread (largest minus smallest) the standardized linear predictor may reach on
#: the fitting rows.  Within it every shifted risk in a risk set is at least
#: ``exp(-_SPREAD_MAX)``, a normal double, so the Breslow sums keep full relative precision.  The
#: design is centred, so the predictor spans zero and the unshifted risks of the baseline stay
#: within ``exp(+-_SPREAD_MAX)``, and a fitting row's cumulative hazard stays finite.  Fits
#: running to a monotone-likelihood boundary end at it; a regular maximum reaches it only with
#: hazard ratios of about ``exp(568)`` between two fitting rows.
_SPREAD_MAX: Final = 0.8 * float(np.log(np.finfo(float).max))
#: The infinite-coefficient test of ``survival::coxph.fit`` (Therneau): coefficient ``j`` runs
#: to infinity when the Newton step at the final fit exceeds ``_INF_EPS`` and
#: ``sqrt(_INF_EPS) * |beta_j|``.
_INF_EPS: Final = 1e-9


def _newton_step(info: FloatArray, grad: FloatArray) -> FloatArray:
    """The Newton step ``info^{-1} grad``, by least squares where ``info`` is singular."""
    try:
        return np.asarray(cho_solve(cho_factor(info), grad))
    except np.linalg.LinAlgError:
        return np.asarray(np.linalg.lstsq(info, grad, rcond=None)[0])


def _column_names(terms: CoxTerms, p: int) -> list[str]:
    """The design columns in words: the treatment, covariates by their ``X`` column."""
    names = ["the treatment"]
    if terms != "treatment":
        names += [f"covariate {k}" for k in range(1, p)]
    if terms == "interaction":
        names += [f"treatment x covariate {k}" for k in range(1, p)]
    return names


class _DesignRows:
    """A design whose rows are built when they are read, for :func:`select_hazard` with
    ``rows=``: no ``(n, p)`` array is held while the members fit (X171-F8).

    ``X[rows]`` and ``X[rows, :1]`` for integer ``rows`` return new arrays equal to those of the
    built design; a subclass sets ``shape`` and defines :meth:`_rows` and :meth:`_first`.
    """

    ndim = 2
    shape: tuple[int, int]

    def _rows(self, rows: IntArray) -> FloatArray:
        raise NotImplementedError

    def _first(self, rows: IntArray) -> FloatArray:
        raise NotImplementedError

    def __getitem__(self, key: Any) -> FloatArray:
        if isinstance(key, tuple):
            rows, columns = key
            if columns != slice(None, 1):
                raise TypeError("a design read by rows gives whole rows or the first column")
            return self._first(self._integer_rows(rows))
        return self._rows(self._integer_rows(key))

    @staticmethod
    def _integer_rows(key: Any) -> IntArray:
        rows = np.asarray(key)
        if rows.ndim != 1 or rows.dtype.kind not in "iu":
            raise TypeError("a design read by rows is read with a 1-D array of integer rows")
        return rows


def _design_array(X: Any) -> Any:
    """``X`` as a float array, or as it is when its rows are built on read."""
    return X if isinstance(X, _DesignRows) else np.asarray(X, dtype=float)


def _design(X: FloatArray, terms: CoxTerms) -> FloatArray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] < 1:
        raise ValueError("a hazard learner reads X as a 2-D array whose first column is A")
    if terms == "treatment":
        return X[:, :1]
    if terms == "main":
        return X
    return np.hstack([X, X[:, :1] * X[:, 1:]])


def _gathered_design(X: FloatArray, rows: IntArray, terms: CoxTerms) -> FloatArray:
    """``_design(X[rows], terms)`` as a new C-ordered array, without a copy of ``X[rows]``
    beside it: the interaction design is filled a block of rows at a time."""
    if terms == "treatment":
        return X[rows, :1]
    if terms == "main":
        return X[rows]
    p = X.shape[1]
    Z = np.empty((rows.size, 2 * p - 1))
    step = _block_rows(2 * p - 1)
    for lo in range(0, rows.size, step):
        block = Z[lo : lo + step]
        block[:, :p] = X[rows[lo : lo + step]]
        np.multiply(block[:, :1], block[:, 1:p], out=block[:, p:])
    return Z


def _column_std(Z: FloatArray, center: FloatArray) -> FloatArray:
    """``Z.std(axis=0)`` given ``center = Z.mean(axis=0)``, summed a block of rows at a time.

    NumPy reduces a C-ordered ``(n, q)`` array over its rows in row order when ``q > 1``, so
    carrying the running column sums from block to block adds the same numbers in the same
    order: the result is bit-equal, without NumPy's ``(n, q)`` temporary ``Z - mean``.  Any
    other layout falls back to NumPy.
    """
    n = Z.shape[0]
    if Z.ndim != 2 or Z.shape[1] < 2 or n == 0 or not Z.flags.c_contiguous:
        return Z.std(axis=0)
    step = _block_rows(Z.shape[1])
    total = None
    for lo in range(0, n, step):
        square = Z[lo : lo + step] - center
        square *= square
        total = (
            square.sum(axis=0)
            if total is None
            else np.concatenate([total[None, :], square]).sum(axis=0)
        )
    return np.sqrt(total / n)


@dataclass(frozen=True)
class _RiskSets:
    """Event times and the rows at risk at each, for the Breslow partial likelihood."""

    times: FloatArray  # distinct event times, ascending
    start: IntArray  # first row (in time order) still at risk at each event time
    deaths: FloatArray  # number of events at each event time
    order: IntArray  # rows sorted by time ascending
    event_sum_rows: IntArray  # rows with an event
    #: With delayed entry, the rows sorted by entry time, and per event time the first of them
    #: whose entry is at or after it: those rows are not yet at risk.  ``None`` without entry.
    entry_order: IntArray | None = None
    entry_start: IntArray | None = None


def _entries(time: FloatArray, entry: Any) -> FloatArray | None:
    """The entry times as floats, refusing a row that enters after its follow-up time."""
    if entry is None:
        return None
    entry = np.asarray(entry, dtype=float)
    late = entry > time
    if late.any():
        # Such a row would be taken out of risk sets it never entered.
        raise DataError(
            f"{int(late.sum())} row(s) enter after their follow-up time (first at row "
            f"{int(np.flatnonzero(late)[0])}: entry {entry[late][0]:g} > time "
            f"{time[late][0]:g}). A row is at risk on (entry, time]: correct the entry or "
            "follow-up times."
        )
    return entry


def _risk_sets(time: FloatArray, event: FloatArray, entry: FloatArray | None = None) -> _RiskSets:
    order = np.argsort(time, kind="stable")
    sorted_time = time[order]
    events = event > 0
    times, counts = np.unique(time[events], return_counts=True)
    start = np.searchsorted(sorted_time, times, side="left")
    # Breslow tie counts, one grouped count instead of a scan of every row per event time.
    # A NaN time counts no deaths, as an equality test would find none.
    deaths = np.where(np.isnan(times), 0, counts).astype(float)
    if entry is None:
        return _RiskSets(times, start, deaths, order, np.flatnonzero(events))
    # The risk set at t is {i : entry_i < t <= time_i}: the rows whose time reaches t, less
    # those whose entry is at or after t.
    entry_order = np.argsort(entry, kind="stable")
    entry_start = np.searchsorted(entry[entry_order], times, side="left")
    return _RiskSets(times, start, deaths, order, np.flatnonzero(events), entry_order, entry_start)


def _tail(values: FloatArray, start: IntArray) -> FloatArray:
    """Sums of ``values[start:]`` along axis 0, for each start index."""
    cum = np.concatenate([np.cumsum(values[::-1], axis=0)[::-1], np.zeros((1, *values.shape[1:]))])
    return cum[start]


def _at_risk(values: FloatArray, sorted_values: FloatArray, sets: _RiskSets) -> FloatArray:
    """Sums of ``values`` (in row order) over each event time's risk set.

    ``sorted_values`` is ``values[sets.order]``.  Without delayed entry this is ``_tail`` of
    the sorted values, unchanged; with it, the sum over the rows not yet entered is taken off.
    """
    total = _tail(sorted_values, sets.start)
    if sets.entry_order is None:
        return total
    assert sets.entry_start is not None
    return total - _tail(values[sets.entry_order], sets.entry_start)


#: Bytes of one block of design rows the information reads at a time: the block's weighted
#: copy and its running sums.  A block holds at least one row.  The size is fixed, never read
#: from a memory budget, so no budget changes a result.
_BLOCK_BYTES: Final = 32 * 2**20


def _block_rows(q: int) -> int:
    """Rows of a ``q``-column design per block of :data:`_BLOCK_BYTES`."""
    return max(1, _BLOCK_BYTES // (8 * max(1, q)))


def _reverse_running_sums(block: FloatArray) -> None:
    """Replace each row of ``block`` by its running sum from the right, in place."""
    for row in block:
        backward = row[::-1]
        np.cumsum(backward, out=backward)


def _tail_rows(
    weights: FloatArray,
    Z: FloatArray,
    rows: IntArray,
    start: IntArray,
    subtract_from: FloatArray | None = None,
) -> FloatArray:
    """``sum_{k >= start_e} weights[k] * Z[rows[k]]`` for each start index, a block at a time.

    The rows are scanned from the last block to the first.  The running sum carried from the
    later blocks is added to a block's last row before the block's own running sum, so every
    addition is the one a single reversed running sum makes: the result is the same for any
    block size.  No ``(n, q)`` product exists; ``start`` at or past the end sums nothing.

    With ``subtract_from``, each sum is subtracted from its row of that ``(starts, q)`` array in
    place, which is returned: the numbers of ``subtract_from - _tail_rows(...)``, without the
    second array.
    """
    n, q = rows.size, Z.shape[1]
    out = np.zeros((start.size, q)) if subtract_from is None else subtract_from
    carry = np.zeros(q)
    step = _block_rows(q)
    for hi in range(n, 0, -step):
        lo = max(0, hi - step)
        taken = Z[rows[lo:hi]]
        # Each covariate's products lie contiguous (q, m), so each running sum is a 1-D pass:
        # NumPy releases the interpreter lock for those, not for a running sum down axis 0.
        product = np.multiply(taken.T, weights[lo:hi], order="C")
        del taken  # two blocks at most: the rows taken, then the product
        product[:, -1] += carry
        _reverse_running_sums(product)
        picked = np.flatnonzero((start >= lo) & (start < hi))
        if subtract_from is None:
            out[picked] = product[:, start[picked] - lo].T
        else:
            out[picked] -= product[:, start[picked] - lo].T
        carry = product[:, 0].copy()  # not a view, so the block is freed here
        del product
    return out


def _tail_pieces(
    weights: FloatArray, Z: FloatArray, rows: IntArray, start: IntArray
) -> Iterator[FloatArray]:
    """:func:`_tail_rows` in the order of ``start``, a piece of consecutive start indices at a
    time, without the ``(starts, q)`` array.

    ``start`` must be ascending.  A first pass runs the blocks from the last to the first as
    :func:`_tail_rows` does and keeps only the running sum each block hands on; a second pass
    remakes each block's product from its own rows and the kept running sum, in the same
    operations, so every value is the one :func:`_tail_rows` computes.  The pieces together
    cover ``start`` in order; a block that holds no start index yields nothing.
    """
    n, q = rows.size, Z.shape[1]
    step = _block_rows(q)
    blocks = [(max(0, hi - step), hi) for hi in range(n, 0, -step)]
    carries = []
    carry = np.zeros(q)
    for lo, hi in blocks:
        carries.append(carry)
        product = np.multiply(Z[rows[lo:hi]].T, weights[lo:hi], order="C")
        product[:, -1] += carry
        _reverse_running_sums(product)
        carry = product[:, 0].copy()
        del product
    # Start indices at or past the end sum nothing.
    first = np.searchsorted(start, 0, side="left")
    if first:
        yield np.zeros((first, q))
    for (lo, hi), carry in zip(reversed(blocks), reversed(carries), strict=True):
        a, b = np.searchsorted(start, [lo, hi], side="left")
        if a == b:
            continue
        product = np.multiply(Z[rows[lo:hi]].T, weights[lo:hi], order="C")
        product[:, -1] += carry
        _reverse_running_sums(product)
        # C order is what keeps the readers' row sums those of the whole array; NumPy's fancy
        # index already gives it, so this makes no copy unless a release changes that.
        piece = np.ascontiguousarray(product[:, start[a:b] - lo].T)
        # Freed before the reader holds the piece, so a suspended reader keeps one block.
        del product
        yield piece
        del piece
    beyond = start.size - np.searchsorted(start, n, side="left")
    if beyond:
        yield np.zeros((beyond, q))


def _zbar_blocks(
    risk: FloatArray, Z: FloatArray, sets: _RiskSets, s0: FloatArray, step: int
) -> Iterator[FloatArray]:
    """The event times' mean covariates ``s1 / s0`` of :func:`_loglik_parts`, ``step`` event
    times at a time in time order, the same floats without the ``(events, q)`` array."""
    q = Z.shape[1]
    events = sets.start.size

    def chunks(pieces: Iterator[FloatArray]) -> Iterator[FloatArray]:
        size = min(step, events)
        buffer: FloatArray | None = None
        filled = 0
        for piece in pieces:
            rows, used = piece.shape[0], 0
            while used < rows:
                if not filled and rows - used >= size:
                    # A whole chunk inside one piece is read in place, without a copy.
                    yield piece[used : used + size]
                    used += size
                    continue
                if buffer is None:
                    buffer = np.empty((size, q))
                take = min(rows - used, size - filled)
                buffer[filled : filled + take] = piece[used : used + take]
                filled, used = filled + take, used + take
                if used == rows:
                    del piece  # not held while the reader works
                if filled == size:
                    # The reader is done with a chunk before it asks for the next, so the
                    # buffer is filled again in place.
                    yield buffer
                    filled = 0
        if filled:
            assert buffer is not None
            yield buffer[:filled]

    order = sets.order
    main = chunks(_tail_pieces(risk[order], Z, order, sets.start))
    if sets.entry_order is not None:
        assert sets.entry_start is not None
        entered = chunks(
            _tail_pieces(risk[sets.entry_order], Z, sets.entry_order, sets.entry_start)
        )
    lo = 0
    for block in main:
        if sets.entry_order is not None:
            block -= next(entered)
        block /= s0[lo : lo + block.shape[0], None]
        lo += block.shape[0]
        yield block


def _prefix_rows(weights: FloatArray, start: IntArray, n: int) -> tuple[FloatArray, FloatArray]:
    """Per position ``k``, the sum of ``weights[e]`` over the ``e`` with ``start_e <= k``.

    Returned as a compensated pair ``(high, low)``: ``high`` is the running sum and ``low`` the
    running sum of each addition's exact rounding error (Knuth's two-sum), so ``high + low``
    carries about twice the precision.  A difference of two such sums (delayed entry) then keeps
    its relative precision even when both are large.
    """
    step = np.bincount(start, weights=weights, minlength=n + 1)[:n]
    high = np.cumsum(step)
    before = np.concatenate([[0.0], high[:-1]])
    virtual = high - before
    error = (before - (high - virtual)) + (step - virtual)
    return high, np.cumsum(error)


def _syrk_into(info: FloatArray, block: FloatArray) -> None:
    """Add ``block.T @ block`` to ``info``; callers read its upper triangle.

    NumPy's matmul sees the transposed pair and runs a rank-k update on the block as it lies.
    SciPy's ``dsyrk`` wrapper copies a C-ordered block first and holds the interpreter lock
    meanwhile, so threaded fits (the nuisance jobs) barely ran side by side.
    """
    info += block.T @ block


def _loglik_terms(
    beta: FloatArray, Z: FloatArray, sets: _RiskSets
) -> tuple[float, FloatArray, FloatArray]:
    """The log partial likelihood, the risks in row order, and their sums ``s0``."""
    eta = Z @ beta
    shift = float(np.max(eta)) if eta.size else 0.0
    risk = np.exp(eta - shift)
    s0 = _at_risk(risk, risk[sets.order], sets)
    loglik = float(np.sum(eta[sets.event_sum_rows]) - np.sum(sets.deaths * (np.log(s0) + shift)))
    return loglik, risk, s0


def _loglik(beta: FloatArray, Z: FloatArray, sets: _RiskSets) -> float:
    """Breslow log partial likelihood alone, which is all a step-halving trial reads."""
    return _loglik_terms(beta, Z, sets)[0]


def _loglik_parts(
    beta: FloatArray, Z: FloatArray, sets: _RiskSets
) -> tuple[float, FloatArray, FloatArray]:
    r"""Breslow log partial likelihood, its gradient and its negative Hessian.

    The information :math:`\sum_e d_e \{S_2(t_e)/S_0(t_e) - \bar z_e \bar z_e^\top\}` is
    taken as two matrix products.  Swapping the sums over event times and rows,
    :math:`\sum_e d_e S_2(t_e)/S_0(t_e) = \sum_i r_i H_i z_i z_i^\top` with
    :math:`H_i = \sum_{e:\, i \in R(t_e)} d_e / S_0(t_e)`, a running sum over the event times
    in row ``i``'s risk window, so

    .. math:: I = Z^\top \operatorname{diag}(r H) Z - \bar Z^\top \operatorname{diag}(d) \bar Z.

    This is the same Breslow information as the per-event-time sum, in another summation order;
    it needs ``O(n q)`` memory (one block of rows at a time) and ``O(n q^2)`` work in BLAS.
    """
    loglik, risk, s0 = _loglik_terms(beta, Z, sets)
    n, q = Z.shape
    order = sets.order
    step = _block_rows(q)
    if q == 1:
        s1 = _tail_rows(risk[order], Z, order, sets.start)
        if sets.entry_order is not None:
            assert sets.entry_start is not None
            _tail_rows(risk[sets.entry_order], Z, sets.entry_order, sets.entry_start, s1)
        s1 /= s0[:, None]
        zbar_blocks: Iterator[FloatArray] = iter([s1])
    else:
        # The mean covariates are made ``step`` event times at a time and read once, by the
        # weighted sum and the information below: no ``(events, q)`` array (X171-F8).
        zbar_blocks = _zbar_blocks(risk, Z, sets, s0, step)
    # The events' design sum, with the carry folded into each block's first row so the
    # additions are those of one sum over every event row.  NumPy adds the rows of a wider
    # array one after another, but sums a single column pairwise, which no block split repeats;
    # a single column is one ``(events,)`` vector, so it is summed in one call.
    if q == 1:
        event_sum = Z[sets.event_sum_rows].sum(axis=0)
    else:
        event_sum = np.zeros(q)
        for lo in range(0, sets.event_sum_rows.size, step):
            block = Z[sets.event_sum_rows[lo : lo + step]]
            block[0] += event_sum
            event_sum = block.sum(axis=0)
            del block
    # The weighted event-time sum, a block of event times at a time with the carry folded in
    # as above, and the information's event-time term on the same blocks.
    gain = np.zeros((q, q), order="F")
    root_deaths = np.sqrt(sets.deaths)
    if q == 1:
        zbar = next(zbar_blocks)
        weighted_sum = (sets.deaths[:, None] * zbar).sum(axis=0)
        for lo in range(0, zbar.shape[0], step):
            _syrk_into(gain, zbar[lo : lo + step] * root_deaths[lo : lo + step, None])
    else:
        weighted_sum = np.zeros(q)
        lo = 0
        for zbar in zbar_blocks:
            hi = lo + zbar.shape[0]
            block = sets.deaths[lo:hi, None] * zbar
            block[0] += weighted_sum
            weighted_sum = block.sum(axis=0)
            del block
            zbar *= root_deaths[lo:hi, None]
            _syrk_into(gain, zbar)
            lo = hi
    grad = event_sum - weighted_sum
    # H in row order: the event times whose risk set holds the row, less (with delayed entry)
    # those at or before its entry; a sum of positive terms, so a rounding-negative value is 0.
    jump = sets.deaths / s0
    high, low = _prefix_rows(jump, sets.start, n)
    if sets.entry_order is None:
        H = np.empty(n)
        H[order] = high + low
    else:
        assert sets.entry_start is not None
        entry_high, entry_low = _prefix_rows(jump, sets.entry_start, n)
        H_high, H_low = np.empty(n), np.empty(n)
        H_high[order], H_low[order] = high, low
        H_high[sets.entry_order] -= entry_high
        H_low[sets.entry_order] -= entry_low
        H = np.maximum(H_high + H_low, 0.0)
    root = np.sqrt(risk * H)
    info = np.zeros((q, q), order="F")
    for lo in range(0, n, step):
        _syrk_into(info, Z[lo : lo + step] * root[lo : lo + step, None])
    info -= gain
    upper = np.triu(info)
    info = upper + np.triu(upper, 1).T
    return loglik, grad, info


class CoxHazard:
    r"""A Cox proportional-hazards model of one cause-specific hazard.

    Parameters
    ----------
    terms : {"treatment", "main", "interaction"}
        The linear predictor: the treatment alone, the treatment and the covariates, or those
        and every treatment-by-covariate product.
    penalty : float
        A ridge penalty :math:`\tfrac{1}{2}\,\text{penalty}\,\lVert\beta\rVert^2` on the
        standardized coefficients.  Zero fits the maximum partial-likelihood estimate.

    Notes
    -----
    Ties use the Breslow partial likelihood, and the baseline is the Breslow estimate
    :math:`d\Lambda_0(u) = d(u) / \sum_{i:\, T_i \ge u} e^{x_i^\top\beta}`, so
    ``CoxHazard("treatment")`` at :math:`\beta = 0` is the Nelson-Aalen estimator.

    Newton steps are halved until the likelihood does not fall and the standardized linear
    predictor's spread over the fitting rows stays within :math:`0.8 \log(\text{max double})`,
    about 568, where the Breslow sums keep full precision. A regular fit ends inside that range.
    On separated data (a cause with no events in one arm, or a covariate that orders the event
    times) the partial likelihood keeps rising along one direction toward a limit it never
    reaches, so no maximum exists. The fit then either ends pinned at the range's edge, or meets
    the score tolerance with the coefficients still running, which the infinite-coefficient test
    of R's ``survival::coxph`` usually detects (a heuristic: a small separated sample can pass
    it). A detected case sets ``monotone_likelihood_`` and warns with a
    :class:`~cleverly.exceptions.ConvergenceWarning` naming the coefficients that may be
    infinite. That fit is not a maximum-likelihood estimate: it is the point its Newton path
    reached, where the hazards the separating direction sends toward zero or infinity are
    effectively at their limit. A positive ``penalty`` gives the likelihood a finite maximum.
    ``converged_`` says whether the score met its tolerance (absolute, or per event after the
    last Newton step) or the step fell below rounding. A regular maximum with hazard ratios
    of about :math:`e^{568}` between two fitting rows is beyond the range and is not reached.
    """

    #: A Cox fit with a Breslow baseline, or a Nelson-Aalen estimator in finitely many strata,
    #: lies in a Donsker class under bounded coefficients and a bounded cumulative hazard
    #: (:func:`cleverly._support.nuisance_class`).  The Nelson-Aalen strata are finite only
    #: when the ``by`` columns are discrete; on a continuous one the class is not Donsker.
    cleverly_learner_family = "donsker"

    def __init__(self, terms: CoxTerms = "main", penalty: float = 0.0) -> None:
        if terms not in ("treatment", "main", "interaction"):
            raise ValueError("CoxHazard(terms=) is 'treatment', 'main' or 'interaction'")
        if not np.isfinite(penalty) or penalty < 0:
            raise ValueError("CoxHazard(penalty=) is a finite number at or above zero")
        self.terms: CoxTerms = terms
        self.penalty = float(penalty)

    def __repr__(self) -> str:
        extra = f", penalty={self.penalty:g}" if self.penalty else ""
        return f"CoxHazard({self.terms!r}{extra})"

    @property
    def label(self) -> str:
        """The model in words, as a summary prints it."""
        terms = {"treatment": "treatment only", "main": "main terms", "interaction": "interactions"}
        extra = f", penalty {self.penalty:g}" if self.penalty else ""
        return f"Cox, {terms[self.terms]}{extra}"

    def _standardize(self, Z: FloatArray) -> FloatArray:
        out = Z - self.center_
        out /= self.scale_
        return out

    def _standardized_eta(self, X: FloatArray, rows: IntArray | None = None) -> FloatArray:
        """``standardize(design(X[rows])) @ beta`` a block of rows at a time, so no ``(n, q)``
        design and no copy of ``X[rows]``; ``rows=None`` reads every row."""
        X = _design_array(X)
        q = int(self.center_.size)
        n = X.shape[0] if rows is None else rows.size
        out = np.empty(n)
        step = _block_rows(q)
        for lo in range(0, n, step):
            block = X[lo : lo + step] if rows is None else X[rows[lo : lo + step]]
            out[lo : lo + step] = self._standardize(_design(block, self.terms)) @ self._zs_beta
        return out

    def fit(self, X: Any, time: Any, event: Any, entry: Any = None) -> CoxHazard:
        """Fit the coefficients and the Breslow baseline.

        Parameters
        ----------
        X : array-like
            ``(n, p)`` with the treatment in the first column.
        time : array-like
            ``(n,)`` follow-up times.
        event : array-like
            ``(n,)`` 0/1 indicators of the modelled cause.
        entry : array-like or None
            ``(n,)`` delayed-entry times: a row is at risk at :math:`t` when
            :math:`\\text{entry} < t \\le \\text{time}`.  ``None`` enters every row at zero.

        Returns
        -------
        CoxHazard
            This learner, fitted.

        Raises
        ------
        DataError
            If a row's entry time is after its follow-up time.
        """
        time = np.asarray(time, dtype=float)
        event = np.asarray(event, dtype=float)
        entry = _entries(time, entry)
        Z = _design(X, self.terms)
        self.center_ = Z.mean(axis=0)
        scale = Z.std(axis=0)
        self.scale_ = np.where(scale > 0, scale, 1.0)
        if self.terms != "interaction":
            # "treatment" is a view of X and "main" may be the caller's own array.
            Zs = self._standardize(Z)
        else:  # the interaction design is this fit's own copy: standardize it in place
            Zs = Z
            Zs -= self.center_
            Zs /= self.scale_
        del Z
        return self._fit_standardized(Zs, time, event, entry, np.asarray(X).shape[1])

    def _fit_rows(
        self, X: FloatArray, rows: IntArray, time: Any, event: Any, entry: Any
    ) -> CoxHazard:
        """:meth:`fit` on ``X[rows]``, without the copy of ``X[rows]`` or a temporary the size of
        the design.

        The design is this fit's own array, gathered from ``rows`` a block at a time and
        standardized in place; its column spreads are summed a block of rows at a time.  Every
        number is the one :meth:`fit` on ``X[rows]`` computes (``tests/unit/test_cox_rows.py``).
        ``time``, ``event`` and ``entry`` are those of the rows.
        """
        X = _design_array(X)
        if X.ndim != 2 or X.shape[1] < 1:
            raise ValueError("a hazard learner reads X as a 2-D array whose first column is A")
        rows = np.asarray(rows)
        time = np.asarray(time, dtype=float)
        event = np.asarray(event, dtype=float)
        entry = _entries(time, entry)
        Zs = _gathered_design(X, rows, self.terms)
        self.center_ = Zs.mean(axis=0)
        scale = _column_std(Zs, self.center_)
        self.scale_ = np.where(scale > 0, scale, 1.0)
        Zs -= self.center_
        Zs /= self.scale_
        return self._fit_standardized(Zs, time, event, entry, X.shape[1])

    def _fit_standardized(
        self, Zs: FloatArray, time: FloatArray, event: FloatArray, entry: FloatArray, p: int
    ) -> CoxHazard:
        """The Newton fit and the Breslow baseline on the standardized design ``Zs``."""
        sets = _risk_sets(time, event, entry)
        beta = np.zeros(Zs.shape[1])
        converged = sets.times.size == 0
        # The last full Newton step left the resolved range (or read a non-finite value).
        unresolved_step = False
        info = np.zeros((beta.size, beta.size))
        grad = np.zeros(beta.size)
        for _ in range(_MAX_NEWTON):
            if converged:
                break
            loglik, grad, info = _loglik_parts(beta, Zs, sets)
            grad = grad - self.penalty * beta
            info = info + self.penalty * np.eye(beta.size)
            if not (np.all(np.isfinite(grad)) and np.all(np.isfinite(info))):
                # Inside the resolved range only a non-finite input reaches this.
                break
            if np.max(np.abs(grad)) < _SCORE_TOL:
                converged = True
                break
            step = _newton_step(info, grad)
            # At n in the thousands the summed score can stall just above its tolerance while
            # the Newton step is already below rounding; that is convergence, not a boundary,
            # where the step grows instead.
            if np.max(np.abs(step)) <= _STEP_TOL * (1.0 + np.max(np.abs(beta))):
                converged = True
                break
            # Halve until the penalized likelihood is resolved and does not fall.  A trial whose
            # linear predictor leaves the resolved range is halved without being evaluated: its
            # Breslow sums would lose precision or underflow, and an underflowed risk set reads
            # as +inf.  A regular fit's Newton step can leave the range too (one heavy-tailed
            # covariate), so leaving it is halved like a fall, never taken as a boundary.
            target = loglik - 0.5 * self.penalty * beta @ beta
            # Near the maximum a Newton step gains less than the likelihood's rounding, so the
            # halving test below reads noise and would stall the fit short of its score
            # tolerance, taking halved steps to the iteration cap with a ConvergenceWarning (seen
            # with delayed entry and, at about a thousand events, without).  Such a step is taken
            # whole when it is small against the coefficients (a separating direction's step
            # stays large) and its likelihood is resolved; the score and step tolerances then end
            # the fit.
            gain = 0.5 * float(grad @ step)
            small = float(np.max(np.abs(step))) <= _WHOLE_STEP * (1.0 + float(np.max(np.abs(beta))))
            if small and gain <= _GAIN_ROUNDING * max(1.0, abs(float(target))):
                trial = beta + step
                if bool(np.ptp(Zs @ trial) <= _SPREAD_MAX):
                    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                        resolved_value = _loglik(trial, Zs, sets)
                    if np.isfinite(resolved_value):
                        beta = trial
                        unresolved_step = False
                        continue
            accepted = False
            for halving in range(30):
                trial = beta + step
                resolved = bool(np.ptp(Zs @ trial) <= _SPREAD_MAX)
                value = (
                    _loglik(trial, Zs, sets) - 0.5 * self.penalty * trial @ trial
                    if resolved
                    else np.nan
                )
                if halving == 0:
                    unresolved_step = not np.isfinite(value)
                if np.isfinite(value) and value >= target - 1e-12:
                    accepted = True
                    break
                step = step / 2
            if not accepted:
                # No step keeps the likelihood resolved and not lower: the fit stays here.
                break
            beta = beta + step
        else:
            # Every step was taken and none met the tolerances.  The score is a sum over the
            # events, so its rounding floor grows with their count (near 1e-8 at about 5,000
            # events) and can sit above the absolute _SCORE_TOL while each Newton step stays
            # just above _STEP_TOL; the halving loop then takes zero-gain steps to the cap at
            # the maximum.  A score below _SCORE_TOL_PER_EVENT per event is that floor:
            # converged.  The coefficients are those of the full run, so only the flag changes.
            converged = bool(
                np.all(np.isfinite(grad))
                and np.max(np.abs(grad)) < _SCORE_TOL_PER_EVENT * max(1.0, float(sets.deaths.sum()))
            )
        reach = float(np.ptp(Zs @ beta)) if beta.size else 0.0
        if converged and beta.size:
            # coxph's infinite-coefficient test, on the standardized scale where its relative
            # criterion is scale-free: at a finite maximum the Newton step is at rounding; along
            # a separating direction the score and the information decay together and the step
            # stays near the inverse of the separation's gap.
            final_step = np.abs(np.linalg.pinv(info) @ grad)
            runaway = (final_step > _INF_EPS) & (final_step > np.sqrt(_INF_EPS) * np.abs(beta))
            # Columns coupled to the run through the inverse information can pass the test with a
            # step orders of magnitude below the run's own; they are not named.
            runaway &= final_step >= 0.1 * np.max(final_step)
            boundary = bool(np.any(runaway))
        else:
            # Pinned at the edge of the resolved range by steps that keep leaving it.
            boundary = unresolved_step and reach > 0.5 * _SPREAD_MAX and not self.penalty
            runaway = (
                np.abs(beta) >= 0.5 * np.max(np.abs(beta))
                if boundary
                else np.zeros(beta.size, bool)
            )
        if boundary:
            names = _column_names(self.terms, p)
            diverging = ", ".join(n for n, r in zip(names, runaway, strict=True) if r)
            _warn(
                f"{self!r} has a monotone partial likelihood: the coefficients of {diverging} may "
                "be infinite. The fit stops along its Newton path where the likelihood is still "
                "resolved in double precision, so the hazards it sends toward zero or infinity "
                "are effectively at their limit; it is not a maximum-likelihood estimate. A ridge "
                "penalty, such as CoxHazard(..., penalty=1.0), has a finite maximum; a "
                "StratifiedNelsonAalen on a separating discrete column fits the limit exactly.",
                ConvergenceWarning,
            )
        elif not converged:
            _warn(
                f"{self!r} did not reach a score below {_SCORE_TOL:g}, or "
                f"{_SCORE_TOL_PER_EVENT:g} per event, in {_MAX_NEWTON} Newton steps; the "
                "coefficients are the last fit whose likelihood was resolved.",
                ConvergenceWarning,
            )
        self.monotone_likelihood_ = boundary
        self.converged_ = converged
        self.coef_ = beta / self.scale_
        self.intercept_shift_ = float(self.center_ / self.scale_ @ beta)
        risk = np.exp(Zs @ beta)
        order = sets.order
        s0 = _at_risk(risk, risk[order], sets)
        self.baseline_times_ = sets.times
        self.baseline_jumps_ = sets.deaths / s0
        self._zs_beta = beta
        return self

    def linear_predictor(self, X: Any) -> FloatArray:
        """The fitted :math:`x^\\top\\beta` on the standardized scale the baseline reads.

        Parameters
        ----------
        X : array-like
            ``(n, p)`` with the treatment in the first column.

        Returns
        -------
        ndarray
            ``(n,)`` linear predictors.
        """
        return self._standardize(_design(X, self.terms)) @ self._zs_beta

    def cumulative_hazard(self, X: Any, times: Any) -> FloatArray:
        """:math:`\\Lambda(t \\mid x)` at each requested time, right-continuous.

        Parameters
        ----------
        X : array-like
            ``(n, p)`` with the treatment in the first column.
        times : array-like
            ``(m,)`` times.

        Returns
        -------
        ndarray
            ``(n, m)`` cumulative hazards.
        """
        scale, base = self.hazard_factors(X, times)
        return scale[:, None] * base[None, :]

    def hazard_factors(self, X: Any, times: Any) -> tuple[FloatArray, FloatArray]:
        """The two factors of :meth:`cumulative_hazard`: one scale per row, one baseline per time.

        ``cumulative_hazard(X, times)`` is ``scale[:, None] * base[None, :]`` bit for bit.  The
        scale :math:`e^{x^\\top\\beta}` of a row depends on the rows it is computed with in its
        last bits (a matrix-vector product), so a caller that rebuilds the hazards of some rows
        later keeps the scales of one call rather than recomputing them on a subset.

        Parameters
        ----------
        X : array-like
            ``(n, p)`` with the treatment in the first column.
        times : array-like
            ``(m,)`` times.

        Returns
        -------
        scale : ndarray
            ``(n,)`` :math:`e^{x_i^\\top\\beta}`.
        base : ndarray
            ``(m,)`` the Breslow cumulative baseline hazard at each time, right-continuous.
        """
        times = np.asarray(times, dtype=float)
        cum = np.concatenate([[0.0], np.cumsum(self.baseline_jumps_)])
        base = cum[np.searchsorted(self.baseline_times_, times, side="right")]
        return np.exp(self.linear_predictor(X)), base


def partial_log_likelihood(
    model: CoxHazard, X: Any, time: Any, event: Any, entry: Any = None, rows: Any = None
) -> float:
    """The Breslow log partial likelihood of fitted coefficients on a data set.

    Parameters
    ----------
    model : CoxHazard
        A fitted model.
    X : array-like
        ``(n, p)`` with the treatment in the first column.
    time : array-like
        ``(n,)`` follow-up times.
    event : array-like
        ``(n,)`` 0/1 indicators.
    entry : array-like or None
        ``(n,)`` delayed-entry times, as :meth:`CoxHazard.fit` takes them.
    rows : ndarray or None
        Integer rows of ``X`` the data set is, read without copying them; ``time``, ``event``
        and ``entry`` are then those of the rows.  ``None`` reads every row of ``X``.

    Returns
    -------
    float
        The log partial likelihood at the model's coefficients.
    """
    sets = _risk_sets(
        np.asarray(time, dtype=float),
        np.asarray(event, dtype=float),
        None if entry is None else np.asarray(entry, dtype=float),
    )
    if sets.times.size == 0:
        return 0.0
    eta = model._standardized_eta(X) if rows is None else model._standardized_eta(X, rows)
    shift = float(np.max(eta)) if eta.size else 0.0
    risk = np.exp(eta - shift)
    s0 = _at_risk(risk, risk[sets.order], sets)
    return float(np.sum(eta[sets.event_sum_rows]) - np.sum(sets.deaths * (np.log(s0) + shift)))


class StratifiedNelsonAalen:
    """The Nelson-Aalen cumulative hazard within each cell of discrete columns.

    Parameters
    ----------
    by : sequence of int
        The columns of ``X`` that define the cells (``0`` is the treatment).

    Notes
    -----
    Saturated on discrete covariates, so with every column in ``by`` the fit is the
    nonparametric maximum-likelihood hazard.  A cell absent from the fitting rows is refused
    at prediction.
    """

    #: A Cox fit with a Breslow baseline, or a Nelson-Aalen estimator in finitely many strata,
    #: lies in a Donsker class under bounded coefficients and a bounded cumulative hazard
    #: (:func:`cleverly._support.nuisance_class`).  The Nelson-Aalen strata are finite only
    #: when the ``by`` columns are discrete; on a continuous one the class is not Donsker.
    cleverly_learner_family = "donsker"

    def __init__(self, by: Sequence[int] = (0,)) -> None:
        self.by = tuple(int(c) for c in by)

    def __repr__(self) -> str:
        return f"StratifiedNelsonAalen(by={self.by})"

    @property
    def label(self) -> str:
        """The model in words, as a summary prints it."""
        return "Nelson-Aalen by treatment" if self.by == (0,) else "Nelson-Aalen by stratum"

    def _keys(self, X: Any) -> list[tuple[float, ...]]:
        X = np.asarray(X, dtype=float)
        return [tuple(row) for row in X[:, list(self.by)]]

    def fit(self, X: Any, time: Any, event: Any, entry: Any = None) -> StratifiedNelsonAalen:
        """Fit the cell hazards.

        Parameters
        ----------
        X : array-like
            ``(n, p)``.
        time : array-like
            ``(n,)`` follow-up times.
        event : array-like
            ``(n,)`` 0/1 indicators.
        entry : array-like or None
            ``(n,)`` delayed-entry times: a row is at risk at :math:`t` when
            :math:`\\text{entry} < t \\le \\text{time}`.  ``None`` enters every row at zero.

        Returns
        -------
        StratifiedNelsonAalen
            This learner, fitted.

        Raises
        ------
        DataError
            If a row's entry time is after its follow-up time.
        """
        time = np.asarray(time, dtype=float)
        event = np.asarray(event, dtype=float)
        start = _entries(time, entry)
        columns = np.asarray(X, dtype=float)[:, list(self.by)]
        cells, inverse = np.unique(columns, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        self.cells_: dict[tuple[float, ...], tuple[FloatArray, FloatArray]] = {}
        for index, cell in enumerate(cells):
            rows = inverse == index
            t, e = time[rows], event[rows]
            jump_times = np.unique(t[e > 0])
            # Counts of integers, so the jumps do not depend on how the rows are grouped.
            sorted_t = np.sort(t)
            at_risk = (sorted_t.size - np.searchsorted(sorted_t, jump_times, side="left")).astype(
                float
            )
            if start is not None:
                sorted_entry = np.sort(start[rows])
                at_risk -= sorted_entry.size - np.searchsorted(
                    sorted_entry, jump_times, side="left"
                )
            event_times = np.sort(t[e > 0])
            deaths = (
                np.searchsorted(event_times, jump_times, side="right")
                - np.searchsorted(event_times, jump_times, side="left")
            ).astype(float)
            key = tuple(float(v) for v in cell)
            self.cells_[key] = (jump_times, deaths / at_risk if jump_times.size else deaths)
        return self

    def cumulative_hazard(self, X: Any, times: Any) -> FloatArray:
        """:math:`\\Lambda(t \\mid x)` at each requested time, right-continuous.

        Parameters
        ----------
        X : array-like
            ``(n, p)``.
        times : array-like
            ``(m,)`` times.

        Returns
        -------
        ndarray
            ``(n, m)`` cumulative hazards.
        """
        index, curves = self.hazard_cells(X, times)
        return curves[index]

    def hazard_cells(self, X: Any, times: Any) -> tuple[IntArray, FloatArray]:
        """The cell of each row and each cell's cumulative hazard.

        These are the parts of :meth:`cumulative_hazard`: ``cumulative_hazard(X, times)`` is
        ``curves[index]`` bit for bit.

        Parameters
        ----------
        X : array-like
            ``(n, p)``.
        times : array-like
            ``(m,)`` times.

        Returns
        -------
        index : ndarray
            ``(n,)`` the row of ``curves`` that holds each row's cell.
        curves : ndarray
            ``(cells, m)`` the cumulative hazard of each cell the rows fall in, in order of
            first appearance.
        """
        times = np.asarray(times, dtype=float)
        columns = np.asarray(X, dtype=float)[:, list(self.by)]
        if columns.shape[0] == 0:
            return np.empty(0, dtype=int), np.empty((0, times.size))
        cells, first, inverse = np.unique(columns, axis=0, return_index=True, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        # Cells in order of first appearance, as a scan of the rows would number them.
        appearance = np.argsort(first, kind="stable")
        position = np.empty(appearance.size, dtype=int)
        position[appearance] = np.arange(appearance.size)
        index = position[inverse]
        rows: list[FloatArray] = []
        for cell in cells[appearance]:
            key = tuple(float(v) for v in cell)
            if key not in self.cells_:
                raise _gap(
                    f"{self!r} has no fitted cell {key}; a saturated hazard predicts only "
                    "the cells it saw."
                )
            jump_times, jumps = self.cells_[key]
            cum = np.concatenate([[0.0], np.cumsum(jumps)])
            rows.append(cum[np.searchsorted(jump_times, times, side="right")])
        curves = np.vstack(rows) if rows else np.empty((0, times.size))
        return index, curves


@dataclass(frozen=True)
class HazardSelection:
    """The cross-validated choice among a hazard library.

    Parameters
    ----------
    names : tuple of str
        The library members.
    losses : tuple of float
        Each member's cross-validated negative log partial likelihood.
    chosen : int
        The index of the selected member.
    model : object
        The selected member refitted on every row.
    """

    names: tuple[str, ...]
    losses: tuple[float, ...]
    chosen: int
    model: Any

    @property
    def chosen_name(self) -> str:
        """The selected member's name."""
        return self.names[self.chosen]


def _clone(learner: Any) -> Any:
    """An unfitted copy of ``learner`` of the same type.

    A :class:`CoxHazard` or :class:`StratifiedNelsonAalen`, or a subclass of either, is rebuilt
    by the scikit-learn convention: its own class is called with each ``__init__`` argument read
    from the attribute of the same name.  The class's ``__init__`` runs again, so state it derives
    is recomputed and a subclass's overrides run.  Any other learner goes through
    :func:`sklearn.base.clone`.

    Parameters
    ----------
    learner : object
        A hazard learner.

    Returns
    -------
    object
        The unfitted copy.

    Raises
    ------
    TypeError
        If the class's ``__init__`` takes ``*args`` or ``**kwargs``, or does not store one of its
        arguments under the argument's own name.
    """
    if isinstance(learner, (CoxHazard, StratifiedNelsonAalen)):
        kind = type(learner)
        positional: list[Any] = []
        named: dict[str, Any] = {}
        for name, parameter in list(inspect.signature(kind.__init__).parameters.items())[1:]:
            if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                raise TypeError(
                    f"{kind.__name__}.__init__ takes *args or **kwargs, so the hazard selection "
                    "cannot rebuild it. Name each argument of a subclass's __init__."
                )
            if not hasattr(learner, name):
                raise TypeError(
                    f"{kind.__name__}.__init__ takes {name!r} but the learner has no attribute "
                    f"{name!r}, so the hazard selection cannot rebuild it. Store each argument "
                    "of a subclass's __init__ under its own name, as scikit-learn requires."
                )
            if parameter.kind is parameter.POSITIONAL_ONLY:
                positional.append(getattr(learner, name))
            else:
                named[name] = getattr(learner, name)
        return kind(*positional, **named)
    from sklearn.base import clone

    return clone(learner)


def select_hazard(
    library: Sequence[Any],
    X: Any,
    time: Any,
    event: Any,
    folds: IntArray | None,
    entry: Any = None,
    rows: IntArray | None = None,
) -> HazardSelection:
    """Select one hazard learner by cross-validated partial likelihood and refit it.

    Parameters
    ----------
    library : sequence
        Hazard learners.  More than one member must be a :class:`CoxHazard`, whose partial
        likelihoods compare over the same risk sets.
    X : array-like
        ``(n, p)`` with the treatment in the first column.
    time : array-like
        ``(n,)`` follow-up times.
    event : array-like
        ``(n,)`` 0/1 indicators of the modelled cause.
    folds : ndarray or None
        ``(n,)`` fold labels for the cross-validation, or ``None`` with a one-member library.
    entry : array-like or None
        ``(n,)`` delayed-entry times, as :meth:`CoxHazard.fit` takes them; every member then
        reads them, so a user member's ``fit`` must accept ``entry=``.  ``None`` enters every
        row at zero and calls each member as before.
    rows : ndarray or None
        Integer rows of ``X`` to fit on; ``time``, ``event``, ``folds`` and ``entry`` are then
        those of the rows.  A :class:`CoxHazard` member reads the rows without a copy of
        ``X[rows]`` (:meth:`CoxHazard._fit_rows`), to the same numbers; any other member is
        fitted on the copy.  ``None`` fits on every row of ``X``.  A design whose rows are
        built on read (the longitudinal estimator's segment design) is fitted with ``rows``.

    Returns
    -------
    HazardSelection
        The losses, the choice and the refitted model.

    Notes
    -----
    The loss of a member on fold :math:`v` is
    :math:`-\\{\\ell(\\hat\\beta_{-v}) - \\ell_{-v}(\\hat\\beta_{-v})\\}`, the log partial
    likelihood of all rows at the coefficients fitted without fold :math:`v` minus that of the
    training rows (Verweij and van Houwelingen 1993).  It compares members over the same risk
    sets, which a stratified model or a nonparametric learner would not.
    """
    library = list(library)
    names = tuple(repr(member) for member in library)
    X = _design_array(X)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=float)
    start = None if entry is None else np.asarray(entry, dtype=float)

    base = None if rows is None else np.asarray(rows)
    if base is None and isinstance(X, _DesignRows):
        raise ValueError("a design read by rows is fitted with rows=")

    def fitted(member: Any, rows: Any) -> Any:
        if base is not None and type(member).fit is CoxHazard.fit:
            # A subclass that overrides fit is called as it is, on the copy.
            entries = None if start is None else start[rows]
            return _clone(member)._fit_rows(X, base[rows], time[rows], event[rows], entries)
        Xr = X[rows] if base is None else X[base[rows]]
        if start is None:
            return _clone(member).fit(Xr, time[rows], event[rows])
        return _clone(member).fit(Xr, time[rows], event[rows], entry=start[rows])

    def likelihood(model: Any, rows: Any) -> float:
        entries = None if start is None else start[rows]
        if base is None:
            return partial_log_likelihood(model, X[rows], time[rows], event[rows], entries)
        if type(model)._standardized_eta is not CoxHazard._standardized_eta:
            return partial_log_likelihood(model, X[base[rows]], time[rows], event[rows], entries)
        return partial_log_likelihood(model, X, time[rows], event[rows], entries, base[rows])

    every = slice(None)
    if len(library) == 1:
        return HazardSelection(names, (float("nan"),), 0, fitted(library[0], every))
    if not all(isinstance(member, CoxHazard) for member in library):
        raise _gap(
            "A hazard library of more than one member holds CoxHazard models only: the "
            "cross-validated partial likelihood compares members over the same risk sets, which "
            "a stratified or nonparametric learner does not share. A comparable loss for mixed "
            "libraries is planned (roadmap X6)."
        )
    if folds is None:
        raise ValueError("select_hazard needs fold labels for a library of several members")
    losses = []
    for member in library:
        total = 0.0
        for fold in np.unique(folds):
            train = folds != fold
            model = fitted(member, train)
            total -= likelihood(model, every) - likelihood(model, train)
        losses.append(total)
    # A member whose held-out likelihood is not finite (coefficients at a monotone-likelihood
    # boundary) cannot win; np.argmin would pick a nan.
    ranked = np.where(np.isfinite(losses), losses, np.inf)
    if not np.isfinite(ranked).any():
        raise DataError(
            "Every member of the hazard library has a non-finite cross-validated loss: each one's "
            "coefficients run to a monotone-likelihood boundary on some training fold. Add a "
            "penalized member, such as CoxHazard('main', penalty=1.0)."
        )
    chosen = int(np.argmin(ranked))
    model = fitted(library[chosen], every)
    return HazardSelection(names, tuple(float(v) for v in losses), chosen, model)


def default_library() -> tuple[CoxHazard, ...]:
    """The default hazard library: three unstratified Cox models.

    Returns
    -------
    tuple of CoxHazard
        ``CoxHazard("treatment")``, ``CoxHazard("main")`` and ``CoxHazard("interaction")``.
    """
    return (CoxHazard("treatment"), CoxHazard("main"), CoxHazard("interaction"))

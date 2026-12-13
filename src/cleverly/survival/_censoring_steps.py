r"""The streamed censoring steps of a continuous-time fit (X132 plan C 2.2).

The engine divides each unit's score by :math:`1/\max\{\pi(a \mid L) S_c(u^- \mid a, L),
\text{floor}\}` on its grid of observed times. The cumulative inverse-weight member of each arm
reads that weight as a product of steps: the treatment step, label :math:`1\{A = a\}` with law
:math:`\pi(a \mid L)`, then one censoring step per grid time the unit is followed at its
received arm, label "not censored at :math:`u_k`" with law :math:`1 - \lambda_k`, where
:math:`\lambda_k` is the clipped censoring jump. With :math:`\Omega_k = 1/\{\pi
S_c(u_k)\}`, the weight a step reaches, the member's increment at step ``k`` is
:math:`D_k \Omega_k - \Omega_{k-1}` and its null variance :math:`\Omega_{k-1} (\Omega_k -
\Omega_{k-1})`.

An event and a censoring at one time are ordered event first, and the censoring hazard leaves
that event out of its risk set, so an event row's steps are the grid times strictly before its
time, and a censored row's steps run through its own time, where its label is 0. Only the grid
times strictly before the last target time (``stop``) carry a step: a weight at a target time
:math:`t` divides by :math:`S_c(t^-)`, so a censoring step at or after the last target time
enters no weight. Such a step is often an administrative end of follow-up, whose hazard is
near one and tests nothing.

The pairs number about :math:`n^2/2`, so the engine keeps per row only what the member reads:
in its first pass a histogram of :math:`\log \Omega` over the pairs, from which the equal-count
bin edges are taken beside the treatment steps; in a second loop over the blocks, per row and
bin, the summed increments, the summed null variance, the run's entry and exit :math:`\Omega`
and the pair counts; and, when the pairs number at most :data:`PAIR_CAP`, each pair's
:math:`\Omega_k`, from which the exact redraw follows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray

__all__ = ["PAIR_CAP", "STEP_BINS", "CensoringSteps", "StepRecorder", "censoring_steps_bytes"]

#: The most censoring pairs whose :math:`\Omega_k` the record keeps for the exact redraw: one
#: ``float64`` each, 80 MB at the cap.
PAIR_CAP: Final = 10**7

#: The equal-count bins of :math:`\log \Omega` before the expected-count merge.
STEP_BINS: Final = 10

#: The histogram of :math:`\log \Omega` the edges are read from: bins of width
#: :data:`_HIST_WIDTH` from 0; larger values fall in the last bin.
_HIST_WIDTH: Final = 1e-3
_HIST_BINS: Final = 60_000

#: The grid cells (rows times grid times) each pass works on at once, so its working arrays
#: stay a fixed size beside the engine's block.
_CHUNK_CELLS: Final = 2**13

#: The ``float64``-sized working arrays a pass holds per cell: the second pass's traced peak
#: is about 15 per cell.
_WORK_ARRAYS: Final = 16


def censoring_steps_work_bytes(n: int, times: int, folds: int = 1) -> tuple[int, int]:
    """The bytes the recorder holds through the engine's passes, beside the record's steps.

    Parameters
    ----------
    n : int
        Units.
    times : int
        Grid size ``M``.
    folds : int
        Cross-fitting folds, one histogram each.

    Returns
    -------
    tuple of int
        The recorder's own vectors and histogram, held through the initial phase, and its
        working arrays over one chunk (:data:`_WORK_ARRAYS` arrays over the chunk's rows times
        ``M``, at most :data:`_CHUNK_CELLS` cells or one row), held while a pass reads a block.
    """
    M = max(int(times), 1)
    vectors = 8 * (4 * int(n) + 2 * max(int(folds), 1) * _HIST_BINS)
    chunk = 8 * _WORK_ARRAYS * min(int(n), _chunk_rows(M)) * M
    return vectors, chunk


def _chunk_rows(times: int) -> int:
    """The rows a pass works on at once on a grid of ``times``."""
    return max(1, _CHUNK_CELLS // max(int(times), 1))


def censoring_steps_bytes(n: int, times: int, pairs: int | None = None) -> int:
    """The bytes the record's censoring steps hold for ``n`` units on ``times`` grid times.

    Parameters
    ----------
    n : int
        Units.
    times : int
        Grid size ``M``.
    pairs : int or None
        The rows' censoring steps (:func:`censoring_pairs`); ``None`` bounds them by ``n M``.

    Returns
    -------
    int
        Seven ``(n, STEP_BINS)`` arrays, the per-row step counts, folds, labels and contradictions,
        and with the pairs' :math:`\\Omega` (when at most :data:`PAIR_CAP` of them) their
        offsets.
    """
    n, M = int(n), int(times)
    # Unknown pairs are bounded by n M, and up to the cap any count may be stored.
    bound = min(n * M, PAIR_CAP)
    stored = bound if pairs is None else (int(pairs) if int(pairs) <= PAIR_CAP else 0)
    offsets = n + 1 if pairs is None or int(pairs) <= PAIR_CAP else 0
    return 8 * (7 * n * STEP_BINS + 3 * n + offsets + stored) + n


def censoring_omega_bytes(n: int, times: int, pairs: int | None = None) -> int:
    """The part of :func:`censoring_steps_bytes` the pairs' :math:`\\Omega` hold.

    Parameters
    ----------
    n : int
        Units.
    times : int
        Grid size ``M``.
    pairs : int or None
        The rows' censoring steps; ``None`` bounds them by ``n M``.

    Returns
    -------
    int
        One ``float64`` per pair at most :data:`PAIR_CAP`, and none above it.
    """
    if pairs is None:
        return 8 * min(int(n) * int(times), PAIR_CAP)
    return 8 * int(pairs) if int(pairs) <= PAIR_CAP else 0


def _last_index(T: FloatArray, D: IntArray, grid: FloatArray, stop: float) -> IntArray:
    """Each row's last censoring step: strictly before an event, through a censoring, and
    strictly before ``stop``."""
    T = np.asarray(T, dtype=float)
    event = np.asarray(D) > 0
    strictly = np.searchsorted(grid, T, side="left") - 1
    through = np.searchsorted(grid, T, side="right") - 1
    inside = int(np.searchsorted(grid, stop, side="left"))
    return np.minimum(np.where(event, strictly, through), inside - 1)


def censoring_pairs(T: FloatArray, D: IntArray, grid: FloatArray, stop: float) -> int:
    """The censoring steps over every row before any fit, an upper bound on the kept ones.

    Parameters
    ----------
    T : ndarray
        ``(n,)`` observed times.
    D : ndarray
        ``(n,)`` status: 0 censored, a cause code otherwise.
    grid : ndarray
        ``(M,)`` the grid of observed times.
    stop : float
        The last target time; steps lie strictly before it.

    Returns
    -------
    int
        :math:`\\sum_i` the grid times row ``i`` is followed through, by the tie rule.
    """
    return int(np.sum(_last_index(T, D, np.asarray(grid, dtype=float), stop) + 1))


@dataclass(frozen=True)
class CensoringSteps:
    r"""What the cumulative member of each arm reads, per row at the arm it received.

    Parameters
    ----------
    edges : ndarray
        ``(2, F, STEP_BINS - 1)`` each arm's right-closed bin edges on :math:`\log \Omega`
        within each of the ``F`` cross-fitting folds (``F = 1`` for a full-sample fit), padded
        with ``inf`` where fewer distinct edges exist. Bin ``b`` of every fold forms one group:
        each fold's scores come from its own models, so edges cut across folds would split a
        covariate cell's near-tied scores by fold, against each fold's own labels.
    fold : ndarray
        ``(n,)`` each row's fold code into ``edges``, all zero for a full-sample fit.
    moment : ndarray
        ``(n, STEP_BINS)`` each row's summed increments :math:`D_k \Omega_k - \Omega_{k-1}`
        over its censoring steps in each bin.
    variance : ndarray
        ``(n, STEP_BINS)`` the summed null variance :math:`\Omega_{k-1} (\Omega_k -
        \Omega_{k-1})`.
    weight : ndarray
        ``(n, STEP_BINS)`` the summed step weights :math:`\Omega_{k-1}`.
    entry : ndarray
        ``(n, STEP_BINS)`` the :math:`\Omega` before the row's first step in each bin, ``nan``
        where the row has none.
    exit : ndarray
        ``(n, STEP_BINS)`` the :math:`\Omega` its last step in each bin reaches.
    count : ndarray
        ``(n, STEP_BINS)`` the row's steps in each bin.
    floored : ndarray
        ``(n, STEP_BINS)`` its steps whose :math:`\pi S_c` is below the fit's floor.
    expected : ndarray
        ``(2, STEP_BINS, 2)`` per arm and bin, :math:`\sum w c` and :math:`\sum w^2 c` over
        the steps, with :math:`w = \Omega_{k-1}` and :math:`c = \min(\lambda_k, 1 -
        \lambda_k)`, which the expected-count merge reads.
    last : ndarray
        ``(n,)`` each row's step count, the steps before a jump of one included.
    censored : ndarray
        ``(n,)`` whether the row's last step carries the label 0 (censored on the grid).
    contradictions : ndarray
        ``(n,)`` steps where the clipped jump is one and the row was not censored there; such
        a step and the row's later steps are left out of every sum.
    omega : ndarray or None
        Each kept step's :math:`\Omega_k`, rows in order and steps in time order, when the
        pairs number at most :data:`PAIR_CAP`; ``None`` otherwise.
    offsets : ndarray or None
        ``(n + 1,)`` each row's slice of ``omega``.
    max_hazard : float
        The largest :math:`\lambda_k` over the kept steps.
    floor : float
        The floor ``floored`` was counted at.
    """

    edges: FloatArray
    fold: IntArray
    moment: FloatArray
    variance: FloatArray
    weight: FloatArray
    entry: FloatArray
    exit: FloatArray
    count: IntArray
    floored: IntArray
    expected: FloatArray
    last: IntArray
    censored: BoolArray
    contradictions: IntArray
    omega: FloatArray | None
    offsets: IntArray | None
    max_hazard: float
    floor: float

    @property
    def pairs(self) -> int:
        """The kept censoring steps over every row."""
        return int(self.count.sum())


class StepRecorder:
    """Collects :class:`CensoringSteps` over the engine's two loops over the blocks.

    Parameters
    ----------
    A : ndarray
        ``(n,)`` received arm codes.
    T : ndarray
        ``(n,)`` observed times.
    D : ndarray
        ``(n,)`` status: 0 censored, a cause code otherwise.
    grid : ndarray
        ``(M,)`` the grid of observed times.
    p1 : ndarray
        ``(n,)`` the propensity of arm 1, unbounded.
    floor : float
        The fit's floor on :math:`\\pi S_c`.
    stop : float
        The last target time: the steps lie at grid times strictly before it.
    fold : ndarray or None
        ``(n,)`` the cross-fitting fold of each row, whose bins are cut within it; ``None``
        for a full-sample fit.
    """

    def __init__(
        self,
        A: IntArray,
        T: FloatArray,
        D: IntArray,
        grid: FloatArray,
        p1: FloatArray,
        floor: float,
        stop: float,
        fold: IntArray | None = None,
    ) -> None:
        self.A = np.asarray(A, dtype=np.int64)
        n = self.A.size
        if fold is None:
            self.fold = np.zeros(n, dtype=np.int64)
        else:
            self.fold = np.unique(np.asarray(fold), return_inverse=True)[1].astype(np.int64)
        self.F = int(self.fold.max()) + 1 if n else 1
        self.n = n
        self.M = int(grid.size)
        T = np.asarray(T, dtype=float)
        event = np.asarray(D) > 0
        through = np.searchsorted(grid, T, side="right") - 1
        # The last step index each row is followed at: strictly before an event, through a
        # censoring, and strictly before the last target time; a row followed past it has
        # every grid time before it, all labelled 1.
        self.last_index = _last_index(T, D, grid, stop)
        self.censored = ~event & (grid[-1] >= T) & (float(stop) > T) & (through >= 0)
        self.own_pi = np.where(self.A == 1, p1, 1.0 - p1)
        self.p1 = np.asarray(p1, dtype=float)
        self.floor = float(floor)
        self.hist = np.zeros((2, self.F, _HIST_BINS), dtype=np.int64)
        self.kept_steps = np.zeros(n, dtype=np.int64)
        self.edges: FloatArray | None = None
        G = STEP_BINS
        self.moment = np.zeros((n, G))
        self.variance = np.zeros((n, G))
        self.weight = np.zeros((n, G))
        self.entry = np.full((n, G), np.nan)
        self.exit = np.full((n, G), np.nan)
        self.count = np.zeros((n, G), dtype=np.int64)
        self.floored = np.zeros((n, G), dtype=np.int64)
        self.expected = np.zeros((2, G, 2))
        self.contradictions = np.zeros(n, dtype=np.int64)
        self.max_hazard = 0.0
        self.omega: FloatArray | None = None
        self.offsets: IntArray | None = None

    def _steps(
        self, lo: int, hi: int, retention: FloatArray
    ) -> tuple[FloatArray, FloatArray, BoolArray, IntArray]:
        """``(omega, before, kept, contradicted)`` of rows ``lo:hi`` at their own arm.

        ``retention`` is ``(2, hi - lo, M)``, the inclusive censoring retention per arm.
        """
        rows = np.arange(hi - lo)
        own = retention[self.A[lo:hi], rows]
        pi = self.own_pi[lo:hi, None]
        with np.errstate(divide="ignore"):
            omega = 1.0 / (pi * own)
        before = np.concatenate([1.0 / pi, omega[:, :-1]], axis=1)
        index = np.arange(self.M)[None, :]
        followed = index <= self.last_index[lo:hi, None]
        finite = np.isfinite(omega) & np.isfinite(before)
        # A step whose jump is one (retention reaches 0) and its later steps are left out; it
        # contradicts the law unless the row was censored there.
        broken = followed & ~finite
        first_broken = np.where(broken.any(axis=1), np.argmax(broken, axis=1), self.M)
        kept = followed & (index < first_broken[:, None])
        at_last = first_broken == self.last_index[lo:hi]
        contradicted = (first_broken < self.M) & ~(at_last & self.censored[lo:hi])
        return omega, before, kept, contradicted.astype(np.int64)

    def _chunks(self, lo: int, hi: int) -> list[tuple[int, int]]:
        """Row slices of ``lo:hi`` of at most :data:`_CHUNK_CELLS` grid cells each."""
        rows = _chunk_rows(self.M)
        return [(start, min(start + rows, hi)) for start in range(lo, hi, rows)]

    def first(self, lo: int, hi: int, retention: FloatArray) -> None:
        """The first pass: the histogram of :math:`\\log \\Omega` and each row's step count."""
        for start, stop in self._chunks(lo, hi):
            self._first(start, stop, retention[:, start - lo : stop - lo])

    def second(self, lo: int, hi: int, retention: FloatArray) -> None:
        """The second loop: each row's sums per bin, and under the cap each step's Omega."""
        for start, stop in self._chunks(lo, hi):
            self._second(start, stop, retention[:, start - lo : stop - lo])

    def _first(self, lo: int, hi: int, retention: FloatArray) -> None:
        omega, _, kept, _ = self._steps(lo, hi, retention)
        self.kept_steps[lo:hi] = kept.sum(axis=1)
        arm = np.broadcast_to(self.A[lo:hi, None], kept.shape)[kept]
        fold = np.broadcast_to(self.fold[lo:hi, None], kept.shape)[kept]
        index = _hist_index(np.log(omega[kept]))
        np.add.at(self.hist, (arm, fold, index), 1)

    def set_edges(self) -> None:
        """Each arm's equal-count edges per fold over its censoring steps and treatment steps.

        Called between the two loops. The treatment step of arm ``a`` reaches
        :math:`1/\\pi(a \\mid L)` on every row.
        """
        edges = np.full((2, self.F, STEP_BINS - 1), np.inf)
        for a in (0, 1):
            pi = self.p1 if a == 1 else 1.0 - self.p1
            positive = pi > 0.0
            for f in range(self.F):
                treatment = np.zeros(_HIST_BINS, dtype=np.int64)
                here = positive & (self.fold == f)
                np.add.at(treatment, _hist_index(-np.log(pi[here])), 1)
                edges[a, f] = _equal_count_edges(self.hist[a, f] + treatment)
        self.edges = edges
        total = int(self.kept_steps.sum())
        if total <= PAIR_CAP:
            self.offsets = np.concatenate([[0], np.cumsum(self.kept_steps)]).astype(np.int64)
            self.omega = np.empty(total)

    def _second(self, lo: int, hi: int, retention: FloatArray) -> None:
        assert self.edges is not None
        omega, before, kept, contradicted = self._steps(lo, hi, retention)
        self.contradictions[lo:hi] = contradicted
        b = hi - lo
        G = STEP_BINS
        arm = np.broadcast_to(self.A[lo:hi, None], kept.shape)
        safe_omega = np.where(kept, omega, 1.0)
        safe_before = np.where(kept, before, 1.0)
        logs = np.log(safe_omega)
        fold = np.broadcast_to(self.fold[lo:hi, None], kept.shape)
        bins = np.empty(kept.shape, dtype=np.int64)
        for a in (0, 1):
            mask = arm == a
            bins[mask] = fold_bins(self.edges[a], fold[mask], logs[mask])
        label = np.ones(kept.shape)
        rows = np.arange(b)
        censored = self.censored[lo:hi] & (self.last_index[lo:hi] >= 0)
        label[rows[censored], self.last_index[lo:hi][censored]] = 0.0
        increment = label * safe_omega - safe_before
        variance = safe_before * (safe_omega - safe_before)
        flat = (rows[:, None] * G + bins)[kept]
        size = b * G
        self.moment[lo:hi] = np.bincount(flat, weights=increment[kept], minlength=size).reshape(
            b, G
        )
        self.variance[lo:hi] = np.bincount(flat, weights=variance[kept], minlength=size).reshape(
            b, G
        )
        self.weight[lo:hi] = np.bincount(flat, weights=safe_before[kept], minlength=size).reshape(
            b, G
        )
        self.count[lo:hi] = np.bincount(flat, minlength=size).reshape(b, G)
        floored = kept & (1.0 / safe_omega < self.floor)
        self.floored[lo:hi] = np.bincount(
            (rows[:, None] * G + bins)[floored], minlength=size
        ).reshape(b, G)
        entry = np.full(size, np.inf)
        np.minimum.at(entry, flat, safe_before[kept])
        exit_ = np.full(size, -np.inf)
        np.maximum.at(exit_, flat, safe_omega[kept])
        has = self.count[lo:hi].reshape(-1) > 0
        self.entry[lo:hi] = np.where(has, entry, np.nan).reshape(b, G)
        self.exit[lo:hi] = np.where(has, exit_, np.nan).reshape(b, G)
        hazard = 1.0 - safe_before / safe_omega
        c = np.minimum(hazard, 1.0 - hazard)
        for a in (0, 1):
            mask = kept & (arm == a)
            self.expected[a, :, 0] += np.bincount(
                bins[mask], weights=(safe_before * c)[mask], minlength=G
            )
            self.expected[a, :, 1] += np.bincount(
                bins[mask], weights=(safe_before**2 * c)[mask], minlength=G
            )
        if kept.any():
            self.max_hazard = max(self.max_hazard, float(hazard[kept].max()))
        if self.omega is not None:
            assert self.offsets is not None
            # Row-major order keeps each row's steps contiguous and in time order.
            self.omega[self.offsets[lo] : self.offsets[hi]] = omega[kept]

    def build(self) -> CensoringSteps:
        """The record's steps once both loops have run."""
        assert self.edges is not None
        return CensoringSteps(
            edges=self.edges,
            fold=self.fold,
            moment=self.moment,
            variance=self.variance,
            weight=self.weight,
            entry=self.entry,
            exit=self.exit,
            count=self.count,
            floored=self.floored,
            expected=self.expected,
            last=self.kept_steps,
            censored=self.censored,
            contradictions=self.contradictions,
            omega=self.omega,
            offsets=self.offsets,
            max_hazard=self.max_hazard,
            floor=self.floor,
        )


def fold_bins(edges: FloatArray, fold: IntArray, logs: FloatArray) -> IntArray:
    """Each value's right-closed bin on its own fold's row of ``edges``.

    Parameters
    ----------
    edges : ndarray
        ``(F, STEP_BINS - 1)`` one fold's edges per row.
    fold : ndarray
        Each value's fold code, ``0`` to ``F - 1``.
    logs : ndarray
        The values, :math:`\\log \\Omega`.

    Returns
    -------
    ndarray
        Each value's bin.
    """
    bins = np.empty(np.shape(logs), dtype=np.int64)
    for f in range(edges.shape[0]):
        here = fold == f
        bins[here] = np.searchsorted(edges[f], logs[here], side="left")
    return bins


def _hist_index(values: FloatArray) -> IntArray:
    index = np.floor(np.asarray(values, dtype=float) / _HIST_WIDTH).astype(np.int64)
    return np.clip(index, 0, _HIST_BINS - 1)


def _equal_count_edges(counts: IntArray) -> FloatArray:
    r"""Right-closed edges at the distinct deciles of a histogram, ``inf``-padded.

    An edge is the upper end of the histogram bin where the cumulative count first reaches
    each tenth of the total; ties within a histogram bin never split.
    """
    total = int(counts.sum())
    out = np.full(STEP_BINS - 1, np.inf)
    if total == 0:
        return out
    cumulative = np.cumsum(counts)
    found: list[float] = []
    for j in range(1, STEP_BINS):
        index = int(np.searchsorted(cumulative, j * total / STEP_BINS, side="left"))
        if index >= _HIST_BINS - 1 or cumulative[index] >= total:
            continue
        edge = (index + 1) * _HIST_WIDTH
        if not found or edge > found[-1]:
            found.append(edge)
    out[: len(found)] = found
    return out

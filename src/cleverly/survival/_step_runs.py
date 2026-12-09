r"""Each unit's inverse-weight steps under one regime of a continuous-time longitudinal fit.

Roadmap X132, Part C (plan section 2.4). A unit that follows regime :math:`r` is weighted at
grid time :math:`u` of its segment :math:`k` by one over :math:`\prod_{m<k} \pi_m S_{c,m}
\cdot \pi_k(d_r) \cdot S_c(u^-)`. The weight before the floor, :math:`\Omega`, rises along the
unit's path by two kinds of step:

- a **decision step** at each decision visit :math:`k`, from :math:`\Omega = 1/\prod_{m<k}
  \pi_m S_{c,m}` to :math:`\Omega / \pi_k(d_r)`, whose label is whether the unit follows the
  regime there;
- a **censoring step** at each grid time of the segment the unit is under observation at,
  from :math:`1/(f S_c(u^-))` to :math:`1/(f S_c(u))` with :math:`f` the segment's factor,
  whose label is 0 at the unit's own censoring and 1 otherwise. A visit or a death at
  :math:`u` comes before censoring at :math:`u`: a segment that ends in a visit or a death
  holds the grid times before its stop, and the censoring jump at a visit time belongs to the
  segment the visit opens (the hazard jumps are closed at the entry). Only grid times strictly
  before the last target time carry a censoring step: a weight at a target time :math:`t`
  divides by :math:`S_c(t^-)`, so a step at or after the last target time, such as an
  administrative end of follow-up there, enters no weight.

Each step's increment :math:`D \Omega_k - \Omega_{k-1}` has mean zero given the history under a
correct treatment model and a correct crude censoring hazard, with variance :math:`\Omega_{k-1}
(\Omega_k - \Omega_{k-1})`. The recorder streams, per unit and bin of :math:`\log \Omega`, the
sums the cumulative member reads, keeps every decision step, and keeps each censoring step's
:math:`\Omega` when they number at most :data:`~._censoring_steps.PAIR_CAP`. The bins are equal
counts of every step from a first pass over the nodes; the second pass fills them.

Memory: ``9`` ``(n, STEP_BINS)`` arrays, the decision steps (five numbers each), and below the
cap one ``float64`` per censoring step and two per segment that holds one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from ._censoring_steps import _HIST_BINS, PAIR_CAP, STEP_BINS, _equal_count_edges, _hist_index

__all__ = ["RunRecorder", "StepRuns", "step_runs_bytes"]

#: The ``(n, STEP_BINS)`` arrays a regime's runs hold.
_UNIT_ARRAYS: Final = 9


def step_runs_bytes(n: int, decisions: int, pairs: int | None, segments: int) -> int:
    """The bytes one regime's :class:`StepRuns` hold.

    Parameters
    ----------
    n : int
        Units.
    decisions : int
        Decision steps, at most the decision visits.
    pairs : int or None
        Censoring steps; ``None`` stores none (above the cap or unknown).
    segments : int
        Segments that hold a censoring step, at most the node rows.

    Returns
    -------
    int
        The per-unit arrays, the decision steps and, under the cap, the steps' :math:`\\Omega`
        with each segment's head.
    """
    # ``pairs`` bounds every regime's steps; a regime's own may be under the cap when the bound
    # is not, so the worst case counts a full cap.
    stored = 0 if pairs is None else min(int(pairs), PAIR_CAP) + 2 * int(segments) + n + 1
    return 8 * (_UNIT_ARRAYS * int(n) * STEP_BINS + 4 * int(n) + 6 * int(decisions) + stored)


@dataclass(frozen=True)
class StepRuns:
    r"""What one regime's cumulative member reads.

    Parameters
    ----------
    edges : ndarray
        ``(F, STEP_BINS - 1)`` right-closed bin edges on :math:`\log \Omega` within each of
        the ``F`` cross-fitting folds (``F = 1`` in sample), ``inf``-padded. Bin ``b`` of every
        fold forms one group, so a covariate cell's near-tied scores from different folds'
        models never split by fold.
    fold : ndarray
        ``(n,)`` each unit's fold code into ``edges``.
    moment : ndarray
        ``(n, STEP_BINS)`` each unit's summed censoring increments :math:`D_k \Omega_k -
        \Omega_{k-1}` in each bin.
    variance : ndarray
        ``(n, STEP_BINS)`` the summed null variance :math:`\Omega_{k-1} (\Omega_k -
        \Omega_{k-1})`.
    weight : ndarray
        ``(n, STEP_BINS)`` the summed step weights :math:`\Omega_{k-1}`.
    span : ndarray
        ``(n, STEP_BINS)`` the summed :math:`\Omega_k - \Omega_{k-1}`: the run's moment when
        every label is one.
    hazard : ndarray
        ``(n, STEP_BINS)`` the summed :math:`\log(\Omega_k / \Omega_{k-1})`, the run's
        cumulative hazard.
    entry : ndarray
        ``(n, STEP_BINS)`` the smallest :math:`\Omega_{k-1}` of the unit's censoring steps in
        the bin, ``nan`` where it has none.
    exit : ndarray
        ``(n, STEP_BINS)`` the largest :math:`\Omega_k`.
    count : ndarray
        ``(n, STEP_BINS)`` the unit's censoring steps in each bin.
    floored : ndarray
        ``(n, STEP_BINS)`` its censoring steps whose :math:`1 / \Omega_k` is below the floor.
    expected : ndarray
        ``(STEP_BINS, 2)`` per bin, :math:`\sum w c` and :math:`\sum w^2 c` over every step,
        with :math:`w = \Omega_{k-1}` and :math:`c = \min(\lambda_k, 1 - \lambda_k)`, which the
        expected-count merge reads.
    decision_unit : ndarray
        ``(D,)`` each decision step's unit.
    decision_visit : ndarray
        ``(D,)`` its visit index :math:`k`.
    decision_before : ndarray
        ``(D,)`` :math:`\Omega` before the step.
    decision_pi : ndarray
        ``(D,)`` the probability of the regime's level, unbounded.
    decision_follow : ndarray
        ``(D,)`` whether the unit followed the regime there.
    contradictions : ndarray
        ``(n,)`` steps the fitted law gives probability zero that happened: a departure at a
        visit with no decision, a followed level of probability zero, or a censoring jump of
        one the unit was not censored at; the unit's later steps are left out.
    omega : ndarray or None
        Each kept censoring step's :math:`\Omega_k`, units in order and steps in time order,
        when they number at most :data:`~._censoring_steps.PAIR_CAP`.
    offsets : ndarray or None
        ``(n + 1,)`` each unit's slice of ``omega``.
    heads : ndarray or None
        Positions in ``omega`` of each segment's first censoring step.
    head_before : ndarray or None
        :math:`\Omega` before each such step: one over the segment's factor.
    max_hazard : float
        The largest censoring :math:`\lambda_k` over the kept steps.
    floor : float
        The floor ``floored`` was counted at.
    """

    edges: FloatArray
    fold: IntArray
    moment: FloatArray
    variance: FloatArray
    weight: FloatArray
    span: FloatArray
    hazard: FloatArray
    entry: FloatArray
    exit: FloatArray
    count: IntArray
    floored: IntArray
    expected: FloatArray
    decision_unit: IntArray
    decision_visit: IntArray
    decision_before: FloatArray
    decision_pi: FloatArray
    decision_follow: BoolArray
    contradictions: IntArray
    omega: FloatArray | None
    offsets: IntArray | None
    heads: IntArray | None
    head_before: FloatArray | None
    max_hazard: float
    floor: float

    @property
    def pairs(self) -> int:
        """The kept censoring steps over every unit."""
        return int(self.count.sum())


class RunRecorder:
    """Collects one regime's :class:`StepRuns` over two passes of its nodes and blocks.

    Each pass visits the nodes in visit order and, within a node, its blocks. The first pass
    calls :meth:`decisions` before a node's :meth:`censoring` blocks and keeps the mask it
    returns, which the second pass hands :meth:`censoring` again after :meth:`set_edges`.

    Parameters
    ----------
    n : int
        Units.
    grid : ndarray
        ``(M,)`` the fit's grid.
    floor : float
        The fit's weight floor.
    end : float
        The last target time: the censoring steps lie at grid times strictly before it.
    fold : ndarray or None
        ``(n,)`` each unit's cross-fitting fold, whose bins are cut within it; ``None`` in
        sample.
    """

    def __init__(
        self,
        n: int,
        grid: FloatArray,
        floor: float,
        end: float,
        fold: IntArray | None = None,
    ) -> None:
        G = STEP_BINS
        self.n = int(n)
        if fold is None:
            self.fold = np.zeros(self.n, dtype=np.int64)
        else:
            self.fold = np.unique(np.asarray(fold), return_inverse=True)[1].astype(np.int64)
        self.F = int(self.fold.max()) + 1 if self.n else 1
        self.grid = np.asarray(grid, dtype=float)
        self.M = int(self.grid.size)
        self.end = float(end)
        self.inside = int(np.searchsorted(self.grid, self.end, side="left"))
        self.floor = float(floor)
        self.hist = np.zeros((self.F, _HIST_BINS), dtype=np.int64)
        self.steps = np.zeros(self.n, dtype=np.int64)
        self.segments = 0
        self.stopped = np.zeros(self.n, dtype=bool)
        self.contradictions = np.zeros(self.n, dtype=np.int64)
        self.second_pass = False
        self.edges: FloatArray | None = None
        self.moment = np.zeros((self.n, G))
        self.variance = np.zeros((self.n, G))
        self.weight = np.zeros((self.n, G))
        self.span = np.zeros((self.n, G))
        self.hazard = np.zeros((self.n, G))
        self.entry = np.full((self.n, G), np.inf)
        self.exit = np.full((self.n, G), -np.inf)
        self.count = np.zeros((self.n, G), dtype=np.int64)
        self.floored = np.zeros((self.n, G), dtype=np.int64)
        self.expected = np.zeros((G, 2))
        self.max_hazard = 0.0
        self._decisions: list[tuple[IntArray, IntArray, FloatArray, FloatArray, BoolArray]] = []
        self.omega: FloatArray | None = None
        self.offsets: IntArray | None = None
        self.cursor: IntArray | None = None
        self._heads: list[IntArray] = []
        self._head_before: list[FloatArray] = []

    def decisions(
        self,
        units: IntArray,
        visit: int,
        before: FloatArray,
        pi: FloatArray,
        follow: BoolArray,
        decision: BoolArray,
    ) -> BoolArray:
        """Record node ``visit``'s decision steps in the first pass.

        Parameters
        ----------
        units : ndarray
            ``(c,)`` the node's units.
        visit : int
            The visit index :math:`k`.
        before : ndarray
            ``(c,)`` :math:`\\Omega` before the visit, one over the prefix product.
        pi : ndarray
            ``(c,)`` the probability of the regime's level at the visit.
        follow : ndarray
            ``(c,)`` whether each unit followed the regime at the visit.
        decision : ndarray
            ``(c,)`` whether the visit is a decision.

        Returns
        -------
        ndarray
            ``(c,)`` whether each unit goes on to the segment's censoring steps.
        """
        units = np.asarray(units, dtype=np.int64)
        before = np.asarray(before, dtype=float)
        live = ~self.stopped[units] & np.isfinite(before) & (before > 0.0)
        follow = np.asarray(follow, dtype=bool)
        decision = np.asarray(decision, dtype=bool)
        pi = np.asarray(pi, dtype=float)
        # A departure where the law keeps the level, or a followed level of probability zero.
        impossible = live & ((~decision & ~follow) | (decision & (pi <= 0.0) & follow))
        np.add.at(self.contradictions, units[impossible], 1)
        self.stopped[units[impossible]] = True
        step = live & decision & (pi > 0.0)
        if step.any():
            self._decisions.append(
                (
                    units[step],
                    np.full(int(step.sum()), int(visit), dtype=np.int64),
                    np.asarray(before, dtype=float)[step],
                    pi[step],
                    follow[step],
                )
            )
            np.add.at(
                self.hist,
                (self.fold[units[step]], _hist_index(np.log(before[step] / pi[step]))),
                1,
            )
        ended = live & ~follow
        self.stopped[units[ended & ~impossible]] = True
        return live & follow & ~impossible

    def _steps(
        self,
        units: IntArray,
        entry: FloatArray,
        stop: FloatArray,
        code: IntArray,
        factor: FloatArray,
        go: BoolArray,
        jumps: FloatArray,
    ) -> tuple[FloatArray, FloatArray, BoolArray, BoolArray, BoolArray]:
        """``(omega, before, kept, censored_at, contradicted)`` of a block's censoring steps."""
        grid, M = self.grid, self.M
        with np.errstate(divide="ignore"):
            survival = np.cumprod(1.0 - np.clip(jumps, 0.0, 1.0), axis=1)
            omega = 1.0 / (factor[:, None] * survival)
        before = np.concatenate([1.0 / factor[:, None], omega[:, :-1]], axis=1)
        first = np.searchsorted(grid, entry, side="left")
        on_grid = stop <= grid[-1]
        left = np.searchsorted(grid, stop, side="left")
        through = np.searchsorted(grid, stop, side="right") - 1
        censored = (code == 0) & on_grid & (stop < self.end)
        last = np.where(~on_grid, M - 1, np.where(code == 0, through, left - 1))
        last = np.minimum(last, self.inside - 1)
        index = np.arange(M)[None, :]
        followed = go[:, None] & (index >= first[:, None]) & (index <= last[:, None])
        broken = followed & ~(np.isfinite(omega) & np.isfinite(before))
        first_broken = np.where(broken.any(axis=1), np.argmax(broken, axis=1), M)
        kept = followed & (index < first_broken[:, None])
        at_last = first_broken == last
        contradicted = (first_broken < M) & ~(at_last & censored)
        label_zero = np.zeros_like(kept)
        rows = np.flatnonzero(censored & go & (last >= first) & (first_broken > last))
        label_zero[rows, last[rows]] = True
        return omega, before, kept, label_zero, contradicted

    def censoring(
        self,
        units: IntArray,
        entry: FloatArray,
        stop: FloatArray,
        code: IntArray,
        factor: FloatArray,
        go: BoolArray,
        jumps: FloatArray,
    ) -> None:
        """One block's censoring steps, in either pass.

        Parameters
        ----------
        units : ndarray
            ``(c,)`` the block's units.
        entry : ndarray
            ``(c,)`` the segment's entry time.
        stop : ndarray
            ``(c,)`` its stop.
        code : ndarray
            ``(c,)`` its exit: ``-1`` a visit, a cause code a death, ``0`` censoring.
        factor : ndarray
            ``(c,)`` the segment's factor :math:`\\prod_{m<k} \\pi_m S_{c,m} \\cdot \\pi_k`.
        go : ndarray
            ``(c,)`` whether the unit reaches the segment's censoring steps
            (:meth:`decisions`' mask in the first pass, kept for the second).
        jumps : ndarray
            ``(c, M)`` the censoring hazard jumps, closed at the entry and zero before it.
        """
        units = np.asarray(units, dtype=np.int64)
        go = np.asarray(go, dtype=bool) & ~self.stopped[units]
        omega, before, kept, zero, contradicted = self._steps(
            units, entry, stop, code, factor, go, jumps
        )
        self.stopped[units[contradicted]] = True
        if not self.second_pass:
            np.add.at(self.contradictions, units[contradicted], 1)
            counts = kept.sum(axis=1)
            self.steps[units] += counts
            self.segments += int(np.count_nonzero(counts))
            rows = np.nonzero(kept)[0]
            np.add.at(self.hist, (self.fold[units[rows]], _hist_index(np.log(omega[kept]))), 1)
            return
        self._fill(units, omega, before, kept, zero, factor)

    def set_edges(self) -> None:
        """Each fold's bin edges, between the passes, and the storage of the steps under the cap."""
        self.edges = np.stack([_equal_count_edges(self.hist[f]) for f in range(self.F)])
        self.second_pass = True
        self.stopped[:] = False
        total = int(self.steps.sum())
        if total <= PAIR_CAP:
            self.offsets = np.concatenate([[0], np.cumsum(self.steps)]).astype(np.int64)
            self.omega = np.empty(total)
            self.cursor = self.offsets[:-1].copy()

    def _fill(
        self,
        units: IntArray,
        omega: FloatArray,
        before: FloatArray,
        kept: BoolArray,
        zero: BoolArray,
        factor: FloatArray,
    ) -> None:
        assert self.edges is not None
        G = STEP_BINS
        if not kept.any():
            return
        rows, cols = np.nonzero(kept)
        value = omega[rows, cols]
        prior = before[rows, cols]
        label = np.where(zero[rows, cols], 0.0, 1.0)
        bins = _fold_bins(self.edges, self.fold[units[rows]], np.log(value))
        flat = units[rows] * G + bins
        keys, inverse = np.unique(flat, return_inverse=True)

        def add(target: np.ndarray, weights: FloatArray | None) -> None:
            sums = np.bincount(inverse, weights=weights, minlength=keys.size)
            target.reshape(-1)[keys] += sums.astype(target.dtype)

        add(self.moment, label * value - prior)
        add(self.variance, prior * (value - prior))
        add(self.weight, prior)
        add(self.span, value - prior)
        add(self.hazard, np.log(value / prior))
        add(self.count, None)
        floored = 1.0 / value < self.floor
        self.floored.reshape(-1)[keys] += np.bincount(
            inverse, weights=floored.astype(float), minlength=keys.size
        ).astype(np.int64)
        np.minimum.at(self.entry.reshape(-1), flat, prior)
        np.maximum.at(self.exit.reshape(-1), flat, value)
        hazard = 1.0 - prior / value
        c = np.minimum(hazard, 1.0 - hazard)
        self.expected[:, 0] += np.bincount(bins, weights=prior * c, minlength=G)
        self.expected[:, 1] += np.bincount(bins, weights=prior**2 * c, minlength=G)
        self.max_hazard = max(self.max_hazard, float(hazard.max()))
        if self.omega is not None:
            assert self.cursor is not None
            counts = kept.sum(axis=1)
            has = counts > 0
            start = self.cursor[units]
            within = np.arange(value.size) - np.repeat(np.cumsum(counts) - counts, counts)
            self.omega[np.repeat(start, counts) + within] = value
            self._heads.append(start[has])
            self._head_before.append(1.0 / factor[has])
            self.cursor[units] += counts

    def build(self) -> StepRuns:
        """The regime's runs once both passes have run."""
        assert self.edges is not None
        G = STEP_BINS
        if self._decisions:
            unit, visit, before, pi, follow = (
                np.concatenate([part[i] for part in self._decisions]) for i in range(5)
            )
        else:
            unit = visit = np.empty(0, dtype=np.int64)
            before = pi = np.empty(0)
            follow = np.empty(0, dtype=bool)
        if unit.size:
            reached = before / pi
            bins = _fold_bins(self.edges, self.fold[unit], np.log(reached))
            c = np.minimum(pi, 1.0 - pi)
            self.expected[:, 0] += np.bincount(bins, weights=before * c, minlength=G)
            self.expected[:, 1] += np.bincount(bins, weights=before**2 * c, minlength=G)
        has = self.count > 0
        entry = np.where(has, self.entry, np.nan)
        exit_ = np.where(has, self.exit, np.nan)
        heads = head_before = None
        if self.omega is not None:
            heads = (
                np.concatenate(self._heads).astype(np.int64)
                if self._heads
                else np.empty(0, dtype=np.int64)
            )
            head_before = np.concatenate(self._head_before) if self._head_before else np.empty(0)
        return StepRuns(
            edges=self.edges,
            fold=self.fold,
            moment=self.moment,
            variance=self.variance,
            weight=self.weight,
            span=self.span,
            hazard=self.hazard,
            entry=entry,
            exit=exit_,
            count=self.count,
            floored=self.floored,
            expected=self.expected,
            decision_unit=unit.astype(np.int64),
            decision_visit=visit.astype(np.int64),
            decision_before=before,
            decision_pi=pi,
            decision_follow=follow.astype(bool),
            contradictions=self.contradictions,
            omega=self.omega,
            offsets=self.offsets,
            heads=heads,
            head_before=head_before,
            max_hazard=self.max_hazard,
            floor=self.floor,
        )


def _fold_bins(edges: FloatArray, fold: IntArray, logs: FloatArray) -> IntArray:
    """Each value's bin on its own fold's ``edges`` row (right-closed)."""
    bins = np.empty(np.shape(logs), dtype=np.int64)
    for f in range(edges.shape[0]):
        here = fold == f
        bins[here] = np.searchsorted(edges[f], logs[here], side="left")
    return bins

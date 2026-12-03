"""Blocks of rows for the continuous-time longitudinal engine (X139 PR B).

The engine's node arrays have one cell per row and grid time, and the grid grows with the units,
so it builds and reads them a block of rows at a time.  A row's hazards on the grid depend only
on its own design row and its fold's fitted model, but a learner's prediction for a row can
depend in its last bits on the other rows of the call (a matrix-vector product), so a block's
hazards are not rebuilt by predicting the block alone.  :class:`GridHazards` keeps what the
shipped hazard learners need from one call over every row a caller would have predicted at
once: a :class:`~.cox.CoxHazard`'s scale per row and baseline per fold, a
:class:`~.cox.StratifiedNelsonAalen`'s cell per row and curve per cell.  Any block's cumulative
hazards are then those of the one call, bit for bit.  Any other learner predicts a block's rows
when the block is built.

:func:`walk_blocks` walks one node over its blocks (:func:`._longitudinal_targeting.node_bounds`).
When every block is kept it assembles the node and runs
:func:`~._longitudinal_targeting.walk_node`, the dense walk.  Otherwise it keeps the first
``resident`` blocks, rebuilds the others whenever a pass needs them and replays the accepted
steps on them one at a time with the dense walk's calls, and evaluates a ladder of
:data:`~._chunked.LADDER` trial steps per pass, which :func:`~._chunked.ladder_decision` consumes
as the dense loop takes its trials.  Every number is the dense walk's bit for bit: the blocks
are the ones the dense walk evaluates on, the direction and the tilt act on each row alone, and
the parts are committed in row order.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from .._typing import FloatArray, IntArray
from . import _longitudinal_targeting as T
from ._chunked import _LEARNER_LOCK, LADDER, Outcome, for_blocks, ladder_decision
from ._targeting import MIN_STEP, _metric
from .cox import CoxHazard, StratifiedNelsonAalen

#: The (row, grid time) cells of one block of a row-wise reduction over the grid (a block of
#: ``(rows, M)`` floats is ``8 * REDUCE_CELLS`` bytes, 16 MiB).
REDUCE_CELLS: Final = 2**21


def reduce_rows(rows: int, times: int) -> int:
    """Rows per block of a reduction over ``times`` grid times: depends on the sizes only.

    Parameters
    ----------
    rows : int
        Rows in all.
    times : int
        Grid times.

    Returns
    -------
    int
        At least one, at most ``rows`` (or one when there are none).
    """
    return int(min(max(REDUCE_CELLS // max(int(times), 1), 1), max(int(rows), 1)))


class GridHazards:
    """The cumulative hazards of some rows on the grid, from each row's fold model.

    Parameters
    ----------
    models : sequence
        The fitted model of each fold group.
    index : ndarray
        ``(c,)`` each row's group.
    X : ndarray
        ``(c, d)`` the rows' design.
    grid : ndarray
        ``(M,)`` the grid.
    """

    def __init__(self, models: Any, index: IntArray, X: FloatArray, grid: FloatArray) -> None:
        self._models = models
        self._index = np.asarray(index)
        self._X = X
        self._grid = grid
        c = self._index.size
        self._scale = np.zeros(c)
        self._cell = np.zeros(c, dtype=np.intp)
        self._base: dict[int, FloatArray] = {}
        self._curves: dict[int, FloatArray] = {}
        for m in np.unique(self._index):
            rows = np.flatnonzero(self._index == m)
            model = models[m]
            if isinstance(model, CoxHazard):
                scale, base = model.hazard_factors(X[rows], grid)
                self._scale[rows] = scale
                self._base[int(m)] = base
            elif isinstance(model, StratifiedNelsonAalen):
                cell, curves = model.hazard_cells(X[rows], grid)
                self._cell[rows] = cell
                self._curves[int(m)] = curves

    def cumulative(self, lo: int, hi: int) -> FloatArray:
        """``(hi - lo, M)`` the cumulative hazards of rows ``lo`` to ``hi``.

        Parameters
        ----------
        lo : int
            First row.
        hi : int
            One past the last row.

        Returns
        -------
        ndarray
            Bit for bit the rows of today's one call per group.
        """
        index = self._index[lo:hi]
        out = np.zeros((hi - lo, self._grid.size))
        for m in np.unique(index):
            rows = np.flatnonzero(index == m)
            key = int(m)
            if key in self._base:
                out[rows] = self._scale[lo + rows, None] * self._base[key][None, :]
            elif key in self._curves:
                out[rows] = self._curves[key][self._cell[lo + rows]]
            else:
                # A user learner is called on a block thread; it runs one at a time.
                with _LEARNER_LOCK:
                    out[rows] = self._models[m].cumulative_hazard(self._X[lo + rows], self._grid)
        return out


def jumps(cumulative: FloatArray, grid: FloatArray, entry: FloatArray, closed: bool) -> FloatArray:
    """Each row's hazard jumps on the grid, zero at or before its entry.

    Parameters
    ----------
    cumulative : ndarray
        ``(c, M)`` cumulative hazards.
    grid : ndarray
        ``(M,)`` the grid.
    entry : ndarray
        ``(c,)`` entry times.
    closed : bool
        ``True`` keeps the jump at the entry time itself (a jump strictly before it is zeroed).

    Returns
    -------
    ndarray
        ``(c, M)`` jumps.
    """
    out = np.diff(np.concatenate([np.zeros((cumulative.shape[0], 1)), cumulative], 1), axis=1)
    if closed:
        out[grid[None, :] < entry[:, None]] = 0.0
    else:
        out[grid[None, :] <= entry[:, None]] = 0.0
    return out


def retained(
    models: Any,
    index: IntArray,
    X: FloatArray,
    grid: FloatArray,
    entry: FloatArray,
    end: FloatArray,
) -> FloatArray:
    """``(c,)`` each row's censoring survival over the grid times before ``end``, by blocks.

    :math:`\\prod_{t_m < \\mathrm{end}_i} (1 - \\mathrm{clip}(dC_{im}, 0, 1))`, with the jumps
    from ``entry`` on (closed).  A row's product runs over its own grid row only, so the blocks
    do not change it.

    Parameters
    ----------
    models : sequence
        The censoring model of each fold group.
    index : ndarray
        ``(c,)`` each row's group.
    X : ndarray
        ``(c, d)`` the rows' design.
    grid : ndarray
        ``(M,)`` the grid.
    entry : ndarray
        ``(c,)`` entry times.
    end : ndarray
        ``(c,)`` the time before which the product runs (``inf`` for the whole grid).

    Returns
    -------
    ndarray
        ``(c,)`` products.
    """
    c = np.asarray(index).size
    hazards = GridHazards(models, index, X, grid)
    out = np.empty(c)
    step = reduce_rows(c, grid.size)
    for lo in range(0, c, step):
        hi = min(c, lo + step)
        dC = jumps(hazards.cumulative(lo, hi), grid, entry[lo:hi], closed=True)
        inside = grid[None, :] < end[lo:hi, None]
        out[lo:hi] = np.prod(np.where(inside, 1.0 - np.clip(dC, 0.0, 1.0), 1.0), axis=1)
    return out


@dataclass(frozen=True)
class NodeBlocks:
    """One node's blocks and how to build each one.

    Parameters
    ----------
    bounds : list of tuple of int
        The ``[lo, hi)`` row range of each block.
    build : callable
        ``build(b)`` the fixed inputs and the initial fit of block ``b``, built afresh.
    unit_weight : ndarray
        ``(c,)`` each row's unit weight.
    total_weight : float
        The sum of every unit's weight.
    n_targets : int
        Targets ``P``.
    n_bins : int
        Bins ``B``.
    causes : int
        Causes ``J``.
    """

    bounds: list[tuple[int, int]]
    build: Callable[[int], tuple[T.NodeProblem, T.NodeState]]
    unit_weight: FloatArray
    total_weight: float
    n_targets: int
    n_bins: int
    causes: int

    @property
    def size(self) -> int:
        """The node's rows."""
        return self.bounds[-1][1] if self.bounds else 0

    def score(self, parts: FloatArray) -> FloatArray:
        """``(P,)`` the node's part of :math:`P_n D^p`, as ``score_of`` takes it.

        Parameters
        ----------
        parts : ndarray
            ``(c, P)`` the rows' parts.

        Returns
        -------
        ndarray
            The weighted sum over the rows divided by the total weight of every unit.
        """
        return (self.unit_weight @ parts) / self.total_weight


@dataclass(frozen=True)
class BlockWalk:
    """A node's walk over its blocks.

    Parameters
    ----------
    walk : NodeWalk
        The record, without the final state.
    soft : ndarray
        ``(c, B, J)`` each row's soft outcome at the final fit.
    passes : int
        Passes over the blocks (one per dense evaluation when every block is kept).
    replayed : int
        Accepted steps replayed on rebuilt blocks, summed over blocks.
    """

    walk: T.NodeWalk
    soft: FloatArray
    passes: int
    replayed: int


def _assemble(blocks: NodeBlocks, n_jobs: int) -> tuple[T.NodeProblem, T.NodeState]:
    """Every block built and copied into whole-node arrays, one block alive per thread."""
    c = blocks.size
    whole: dict[str, Any] = {}

    def work(b: int) -> tuple[T.NodeProblem, T.NodeState]:
        return blocks.build(b)

    def commit(b: int, found: tuple[T.NodeProblem, T.NodeState]) -> None:
        problem, state = found
        lo, hi = blocks.bounds[b]
        if not whole:
            E, _, M = state.exits.shape
            whole["exits"] = np.empty((E, c, M))
            whole["at_risk"] = np.empty((c, M), dtype=bool)
            whole["events"] = np.empty((problem.events.shape[0], c, M), dtype=bool)
            whole["slot_weight"] = np.empty((c, M))
            whole["follow"] = np.empty(c, dtype=bool)
            whole["visit_at"] = np.empty(c, dtype=int)
            whole["rows"] = np.empty(c, dtype=problem.rows.dtype)
            whole["next_value"] = np.empty((c, problem.next_value.shape[1]))
            lam = state.continuation
            whole["lam"] = None if lam is None else np.empty((lam.shape[0], c, *lam.shape[2:]))
            whole["template"] = problem
        whole["exits"][:, lo:hi] = state.exits
        whole["at_risk"][lo:hi] = problem.at_risk
        whole["events"][:, lo:hi] = problem.events
        whole["slot_weight"][lo:hi] = problem.slot_weight
        whole["follow"][lo:hi] = problem.follow
        whole["visit_at"][lo:hi] = problem.visit_at
        whole["rows"][lo:hi] = problem.rows
        whole["next_value"][lo:hi] = problem.next_value
        if whole["lam"] is not None:
            assert state.continuation is not None
            whole["lam"][:, lo:hi] = state.continuation

    for_blocks(len(blocks.bounds), work, commit, n_jobs)
    t = whole["template"]
    problem = T.NodeProblem(
        rows=whole["rows"],
        unit_weight=blocks.unit_weight,
        total_weight=blocks.total_weight,
        at_risk=whole["at_risk"],
        events=whole["events"],
        follow=whole["follow"],
        slot_weight=whole["slot_weight"],
        cause=t.cause,
        tau=t.tau,
        tau_bin=t.tau_bin,
        bin_of=t.bin_of,
        n_bins=t.n_bins,
        visit_grid=t.visit_grid,
        visit_at=whole["visit_at"],
        next_value=whole["next_value"],
    )
    return problem, T.NodeState(whole["exits"], whole["lam"])


def _has_nan(state: T.NodeState) -> bool:
    lam = state.continuation
    return bool(np.isnan(state.exits).any() or (lam is not None and np.isnan(lam).any()))


def _soft(
    blocks: NodeBlocks, current: Callable[[int], tuple[T.NodeProblem, T.NodeState]], n_jobs: int
) -> FloatArray:
    soft = np.empty((blocks.size, blocks.n_bins, blocks.causes))

    def work(b: int) -> FloatArray:
        problem, state = current(b)
        return T.soft_outcome(problem, state)

    def commit(b: int, found: FloatArray) -> None:
        lo, hi = blocks.bounds[b]
        soft[lo:hi] = found

    for_blocks(len(blocks.bounds), work, commit, n_jobs)
    return soft


def walk_blocks(
    blocks: NodeBlocks,
    *,
    resident: int | None,
    sigma: FloatArray,
    covariance: FloatArray,
    cutoff: float,
    norm: str,
    step: float,
    max_steps: int,
    walk: bool,
    n_jobs: int,
) -> BlockWalk:
    """Walk one node over its blocks, keeping the first ``resident`` (``None``: all).

    Parameters
    ----------
    blocks : NodeBlocks
        The node.
    resident : int or None
        The blocks kept between passes; ``None`` keeps the whole node and runs the dense walk.
        A count streams the node even when every block fits in it: the dense walk holds four
        node states, a kept block one, so a node with fewer blocks than the count would cost
        more than the budget priced (X139 B6).
    sigma : ndarray
        ``(P,)`` the initial whole-curve standard deviations.
    covariance : ndarray
        ``(P, P)`` the initial whole-curve covariance, which fixes the metric.
    cutoff : float
        The node's cutoff.
    norm : str
        The metric.
    step : float
        The first step size.
    max_steps : int
        The cap on accepted steps.
    walk : bool
        ``False`` records the initial fit without a step.
    n_jobs : int
        Threads.

    Returns
    -------
    BlockWalk
        The record, the soft outcomes and the pass counts.
    """
    if resident is None:
        problem, state = _assemble(blocks, n_jobs)
        nan_input = _has_nan(state)
        # The walk owns the initial fit, so it can free it after the first accepted step. A
        # one-element list hands it over, so a wrapper of ``walk_node`` (a test spy, a timing
        # harness) that holds its arguments does not keep the fit alive.
        handed = [state]
        del state
        record = T.walk_node(
            problem,
            handed,
            sigma=sigma,
            covariance=covariance,
            cutoff=cutoff,
            norm=norm,
            step=step,
            max_steps=max_steps,
            walk=walk,
            n_jobs=n_jobs,
        )
        final = record.state
        assert final is not None

        def kept(b: int) -> tuple[T.NodeProblem, T.NodeState]:
            lo, hi = blocks.bounds[b]
            return problem.take(lo, hi), T._block_state(final, lo, hi)

        soft = _soft(blocks, kept, n_jobs)
        passes = 1 + record.steps + record.halvings
        out = T.NodeWalk(
            None,
            record.parts,
            record.start,
            record.steps,
            record.halvings,
            record.converged,
            record.standardized,
            record.history,
            nan_input,
        )
        return BlockWalk(out, soft, passes, 0)
    return _streamed(
        blocks,
        resident=max(int(resident), 0),
        sigma=sigma,
        covariance=covariance,
        cutoff=cutoff,
        norm=norm,
        step=step,
        max_steps=max_steps,
        walk=walk,
        n_jobs=n_jobs,
    )


def _streamed(
    blocks: NodeBlocks,
    *,
    resident: int,
    sigma: FloatArray,
    covariance: FloatArray,
    cutoff: float,
    norm: str,
    step: float,
    max_steps: int,
    walk: bool,
    n_jobs: int,
) -> BlockWalk:
    count = len(blocks.bounds)
    c, P = blocks.size, blocks.n_targets
    slots: list[tuple[T.NodeProblem, T.NodeState] | None] = [None] * count
    accepted: list[tuple[FloatArray, float]] = []
    counter = {"replayed": 0, "passes": 0}
    lock = threading.Lock()

    def current(b: int) -> tuple[T.NodeProblem, T.NodeState]:
        slot = slots[b]
        if slot is not None:
            return slot
        problem, state = blocks.build(b)
        if accepted:
            with lock:
                counter["replayed"] += len(accepted)
        for v, size in accepted:
            exits_dir, lam_dir = T.node_direction(problem, state, v)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                state = T.tilt(state, exits_dir, lam_dir, size)
        if b < resident:
            slots[b] = (problem, state)
        return problem, state

    nan_input = [False]

    def evaluate() -> tuple[FloatArray, FloatArray]:
        parts, start = np.empty((c, P)), np.empty((c, P))

        def work(b: int) -> tuple[FloatArray, FloatArray, bool]:
            problem, state = current(b)
            return (*T.node_rows(problem, state), _has_nan(state))

        def commit(b: int, found: tuple[FloatArray, FloatArray, bool]) -> None:
            lo, hi = blocks.bounds[b]
            parts[lo:hi], start[lo:hi] = found[:2]
            nan_input[0] |= found[2]

        for_blocks(count, work, commit, n_jobs)
        counter["passes"] += 1
        return parts, start

    def ladder(v: FloatArray, sizes: list[float]) -> list[tuple[FloatArray, FloatArray]]:
        out = [(np.empty((c, P)), np.empty((c, P))) for _ in sizes]

        def work(b: int) -> list[tuple[FloatArray, FloatArray]]:
            problem, state = current(b)
            exits_dir, lam_dir = T.node_direction(problem, state, v)
            found = []
            for size in sizes:
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    candidate = T.tilt(state, exits_dir, lam_dir, size)
                    found.append(T.node_rows(problem, candidate))
            return found

        def commit(b: int, found: list[tuple[FloatArray, FloatArray]]) -> None:
            lo, hi = blocks.bounds[b]
            for (parts, start), (p, s) in zip(out, found, strict=True):
                parts[lo:hi], start[lo:hi] = p, s

        for_blocks(count, work, commit, n_jobs)
        counter["passes"] += 1
        return out

    def advance(v: FloatArray, size: float) -> None:
        def work(b: int) -> None:
            slot = slots[b]
            if slot is None:
                return
            problem, state = slot
            exits_dir, lam_dir = T.node_direction(problem, state, v)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                slots[b] = (problem, T.tilt(state, exits_dir, lam_dir, size))

        for_blocks(min(resident, count), work, lambda b, found: None, n_jobs)

    sigma = np.where(sigma > 0, sigma, 1.0)
    metric = _metric(covariance, norm)  # type: ignore[arg-type]
    if not walk:
        # No step: the soft outcome comes from the same build as the score parts.
        parts, start = np.empty((c, P)), np.empty((c, P))
        soft = np.empty((c, blocks.n_bins, blocks.causes))

        nan = [False]

        def once(b: int) -> tuple[FloatArray, FloatArray, FloatArray, bool]:
            problem, state = current(b)
            return (*T.node_rows(problem, state), T.soft_outcome(problem, state), _has_nan(state))

        def keep(b: int, found: tuple[FloatArray, FloatArray, FloatArray, bool]) -> None:
            lo, hi = blocks.bounds[b]
            parts[lo:hi], start[lo:hi], soft[lo:hi] = found[:3]
            nan[0] |= found[3]

        for_blocks(count, once, keep, n_jobs)
        counter["passes"] += 1
        score = blocks.score(parts)
        statistic = float(np.max(np.abs(score) / sigma)) if score.size else 0.0
        record = T.NodeWalk(
            None,
            parts,
            start,
            0,
            0,
            statistic <= cutoff,
            np.abs(score) / sigma,
            [statistic],
            nan[0],
        )
        return BlockWalk(record, soft, counter["passes"], counter["replayed"])
    parts, start = evaluate()
    score = blocks.score(parts)
    statistic = float(np.max(np.abs(score) / sigma)) if score.size else 0.0
    history = [statistic]
    converged = statistic <= cutoff
    steps = halvings = 0
    initial_step = step
    while not converged and steps < max_steps and halvings < 2 * max_steps and step >= MIN_STEP:
        weighted = metric @ score
        length = float(np.sqrt(score @ weighted))
        if length == 0.0:
            converged = True
            break
        v = weighted / length
        ended = False
        while True:
            # The rungs the dense loop could still reach: each rejection halves the step and
            # counts a halving, and the loop stops below MIN_STEP or at the halving cap.
            reach = min(LADDER, 2 * max_steps - halvings)
            sizes = [step / 2.0**e for e in range(reach) if step / 2.0**e >= MIN_STEP]
            if not sizes:
                ended = True  # the dense loop's condition fails before a trial: it stops
                break
            trials = ladder(v, sizes)
            outcomes = []
            for trial_parts, _ in trials:
                trial = blocks.score(trial_parts)
                outcomes.append(Outcome(None, False, float(np.sqrt(trial @ metric @ trial))))
            decision = ladder_decision(
                outcomes,
                length=length,
                steps=steps,
                halvings=halvings,
                step=step,
                initial_step=initial_step,
                max_steps=max_steps,
                halving_cap=2 * max_steps,
                min_step=MIN_STEP,
            )
            steps, halvings, step = decision.steps, decision.halvings, decision.step
            if decision.accepted is not None:
                size = sizes[decision.accepted]
                parts, start = trials[decision.accepted]
                score = blocks.score(parts)
                advance(v, size)
                accepted.append((v, size))
                break
            if decision.consumed < len(sizes):
                ended = True  # the dense loop's condition failed before a trial: it stops
                break
        if ended:
            break
        statistic = float(np.max(np.abs(score) / sigma))
        history.append(statistic)
        converged = statistic <= cutoff
    soft = _soft(blocks, current, n_jobs)
    record = T.NodeWalk(
        None,
        parts,
        start,
        steps,
        halvings,
        converged,
        np.abs(score) / sigma,
        history,
        nan_input[0],
    )
    return BlockWalk(record, soft, counter["passes"], counter["replayed"])

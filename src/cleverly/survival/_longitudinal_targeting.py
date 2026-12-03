r"""One node of the continuous-time longitudinal TMLE: its curves, scores and walk (X6 part (e)).

Fix a regime and a node :math:`k`: the rows are the units that reached visit :math:`k`
following the regime through visit :math:`k - 1`.  Every array is on the pooled grid of
observed times :math:`u_1 < \dots < u_M` up to the last target time, and a row's segment runs
on the times after its visit :math:`s_k` (its jumps are zero before).

**Exits.**  At :math:`u` a row exits by a death of cause :math:`l` or by its next visit, one
multinomial cell: :math:`dE_{d_l}(u) = d\Lambda^{d_l}(u)` and
:math:`dE_v(u) = (1 - \sum_l d\Lambda^{d_l}(u))\, d\Lambda^v(u)`, all evaluated with
:math:`A(s_k)` at the regime's value (the slot).  Segment survival is
:math:`S_k(u) = \prod (1 - \sum_e dE_e)`.

**Values.**  Target :math:`p = (j, \tau)` gives each exit a value,
:math:`v^p_{d_l}(u) = 1\{l = j\} 1\{u \le \tau\}` and :math:`v^p_v(u) = 1\{u \le \tau\}
F^\nu_j(\tau \mid u)`, the cause-:math:`j` incidence by :math:`\tau` of the continuation started
at :math:`u`.  The value after :math:`t` with no exit yet is

.. math::

    Z^p_k(t) = \sum_{t < u \le \tau} \frac{S_k(u^-)}{S_k(t)} \sum_e v^p_e(u)\, dE_e(u),

summed without cancellation as :func:`~cleverly.survival._targeting.conditional_risk` sums it.
Where :math:`S_k(u) = 0` because of a certain exit (a scheduled visit) the "none" outcome has
probability zero and the engine sets :math:`Z_k(u) = v^p_v(u)` (the guard), so the visit term is
zero there.  The clever covariate of exit :math:`e` is :math:`c^p_e(u) = v^p_e(u) - Z^p_k(u)`.

**Survivals that underflow.**  The quotient also reads zero over zero where :math:`S_k`
underflows without a certain exit: a fitted hazard that drives a segment's survival below
:math:`10^{-308}` with every factor positive.  The guard would then substitute the visit value
for a conditional risk it has nothing to do with, and a subnormal :math:`S_k` keeps the quotient
finite with few digits.  On such a *deep* cell, one whose survival is below
:data:`~cleverly.survival._targeting.SURVIVAL_UNDERFLOW` with no certain exit at or before it
(:func:`underflow_cells`), the value comes from the backward recurrence

.. math::

    Z^p_k(u_m) = g_{m+1} + f_{m+1}\, Z^p_k(u_{m+1}), \qquad
    g = \sum_e v^p_e\, dE_e, \quad f = 1 - \sum_e dE_e,

the same sum, since :math:`S_k(w^-) / S_k(u_m) = f_{m+1}\, S_k(w^-) / S_k(u_{m+1})`, with no
survival in it (:func:`~cleverly.survival._targeting.tail_ratio`).  The bins' quotient in the
continuation's direction takes the same recurrence over the bins.  A cell is *certain* when an
exit factor at or before it is at most :data:`CERTAIN_EXIT`; every other cell keeps the
expression above, bit for bit.  No consumer divides by :math:`S_k`: the score weights the
clever covariate by the floored slot weight, not by the survival, so no fit is refused on
underflow.

**Scores.**  A row's part of :math:`P_n D^p` at node :math:`k` is

.. math::

    \sum_u h_k(u) \sum_e c^p_e(u) \{dN_e(u) - Y_k(u)\, dE_e(u)\}
    + 1\{\text{visit } k + 1 \text{ at } u\}\, h_k(u)\, \{Z^p_{k+1}(u) - F^\nu_j(\tau \mid u)\},

with :math:`h_k = 1\{A(s_k) = d_r\} \tilde h_k` the score weight and :math:`\tilde h_k` the slot
weight (Rytgaard, Gerds and van der Laan 2022, display (19), with one marked visit process and
the death terms split by cause).

**The walk** tilts the exits of every row with direction :math:`\sum_p \omega_p \tilde h_k(u)
c^p_e(u)` (:func:`~cleverly.survival._targeting.tilt_jumps`), and the continuation's bin hazards
at every visit-grid time of every row with :math:`\sum_p \omega_p \tilde h_k(u) \kappa^p(b, l
\mid u)`, the bins' clever covariate.  The slot weight, free of the observed :math:`A(s_k)`,
makes the tilted slot curve a function of the slot design for every row (rev 7, B1).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Final

import numpy as np

from .._typing import FloatArray, IntArray
from ._chunked import for_blocks
from ._targeting import (
    MIN_STEP,
    SURVIVAL_UNDERFLOW,
    _after,
    _before,
    _metric,
    tail_ratio,
    tilt_jumps,
)

__all__ = ["NodeProblem", "NodeWalk", "node_rows", "soft_outcome", "walk_node"]

_LOG = logging.getLogger(__name__)

#: The (target, row, time) cells of one block's temporaries.
NODE_CELLS: Final = 2**21
#: An exit factor :math:`1 - \sum_e dE_e` at or below this marks a certain exit, after which
#: the guard :math:`Z = v_v` stands and the underflow recurrence does not apply.  A scheduled
#: visit's factor is exactly zero at the initial fit, but each step of the walk's tilt leaves a
#: rounding residue of either sign: about 4e-16 at most after one step, 2e-15 after 10, 8e-15
#: after 100 and 6e-14 after 500 (in 1e5 cells of three causes; the share above this bound is 0
#: after 10 steps, 0.7% after 100 and 13% after 500).  A misread residue moves the estimate by
#: the residue's order, since every cell after a certain exit is unreachable.  The bound is far
#: below the death bound's factor of about ``JUMP_BOUND`` (1e-8), so a bounded cell is not
#: certain.
CERTAIN_EXIT: Final = 2.0**-48


@dataclass(frozen=True)
class NodeProblem:
    """The fixed inputs of one node of one regime.

    Parameters
    ----------
    rows : ndarray
        ``(c,)`` the unit of each row.
    unit_weight : ndarray
        ``(c,)`` each row's unit weight (one, or the private seam's).
    total_weight : float
        The sum of every unit's weight, the divisor of :math:`P_n`.
    at_risk : ndarray
        ``(c, M)`` :math:`Y_k(u)`.
    events : ndarray
        ``(E, c, M)`` the observed exit of each row: deaths by cause, then the visit.
    follow : ndarray
        ``(c,)`` whether the row follows the regime at visit :math:`k`.
    slot_weight : ndarray
        ``(c, M)`` the bounded :math:`\\tilde h_k(u)`, zero before the row's visit.
    cause : ndarray
        ``(P,)`` each target's cause, as an index.
    tau : ndarray
        ``(P,)`` each target's time, as a grid index.
    tau_bin : ndarray
        ``(P,)`` the bin each target's time ends.
    bin_of : ndarray
        ``(M,)`` the bin of each grid time.
    n_bins : int
        The number of bins, one per target time.
    visit_grid : ndarray
        ``(U,)`` the grid positions where a visit can fall; empty at a node with no visit exit.
    visit_at : ndarray
        ``(c,)`` the position in ``visit_grid`` of the row's observed next visit, ``-1`` without.
    next_value : ndarray
        ``(c, P)`` :math:`Z^p_{k+1}` at the observed next visit, from the next node's final fit.
    """

    rows: IntArray
    unit_weight: FloatArray
    total_weight: float
    at_risk: np.ndarray
    events: np.ndarray
    follow: np.ndarray
    slot_weight: FloatArray
    cause: IntArray
    tau: IntArray
    tau_bin: IntArray
    bin_of: IntArray
    n_bins: int
    visit_grid: IntArray
    visit_at: IntArray
    next_value: FloatArray

    @property
    def size(self) -> int:
        """The number of rows."""
        return int(self.rows.size)

    @property
    def has_visit(self) -> bool:
        """Whether the visit is an exit of this node."""
        return bool(self.visit_grid.size)

    @property
    def n_targets(self) -> int:
        """The number of targets."""
        return int(self.cause.size)

    def take(self, lo: int, hi: int) -> NodeProblem:
        """The rows ``lo:hi``.

        Parameters
        ----------
        lo : int
            First row.
        hi : int
            One past the last row.

        Returns
        -------
        NodeProblem
            The block.
        """
        rows = slice(lo, hi)
        return NodeProblem(
            self.rows[rows],
            self.unit_weight[rows],
            self.total_weight,
            self.at_risk[rows],
            self.events[:, rows],
            self.follow[rows],
            self.slot_weight[rows],
            self.cause,
            self.tau,
            self.tau_bin,
            self.bin_of,
            self.n_bins,
            self.visit_grid,
            self.visit_at[rows],
            self.next_value[rows],
        )


@dataclass
class NodeState:
    """A node's current fit: the exit cells and the continuation's bin hazards.

    Parameters
    ----------
    exits : ndarray
        ``(E, c, M)`` the multinomial exit cells.
    continuation : ndarray or None
        ``(J, c, U, B)`` the bin hazards after a visit at each visit-grid time, ``None`` at a
        node with no visit exit.
    """

    exits: FloatArray
    continuation: FloatArray | None


def continuation_curves(lam: FloatArray) -> tuple[FloatArray, FloatArray]:
    """The survival after each bin and the bin probabilities of the binned law.

    Parameters
    ----------
    lam : ndarray
        ``(J, ..., B)`` bin hazards.

    Returns
    -------
    survival : ndarray
        ``(..., B)`` the probability of no event through each bin.
    nu : ndarray
        ``(J, ..., B)`` :math:`\\nu(b, l)`.
    """
    survival = np.cumprod(1.0 - lam.sum(axis=0), axis=-1)
    return survival, _before(survival)[None] * lam


def _incidence(nu: FloatArray, cause: IntArray, tau_bin: IntArray) -> FloatArray:
    """``(P, ...)`` each target's incidence by its time: the bins up to its bin, of its cause."""
    cumulative = np.cumsum(nu, axis=-1)
    return np.stack([cumulative[cause[p], ..., tau_bin[p]] for p in range(cause.size)])


@dataclass
class _Parts:
    """One block's curves at one state, what the score, the direction and the outcome read."""

    survival: FloatArray  # (c, M)
    values: FloatArray  # (P, c, M) Z^p_k(u): the guard after a certain exit, recurrence if deep
    visit_value: FloatArray  # (P, c, M) v^p_v(u)
    start: FloatArray  # (c, P) Z^p_k(s_k)
    incidence: FloatArray | None  # (P, c, U) F^nu_p(u)
    nu: FloatArray | None  # (J, c, U, B)
    bin_survival: FloatArray | None  # (c, U, B)


def underflow_cells(
    survival: FloatArray, jumps: FloatArray
) -> tuple[tuple[IntArray, ...], np.ndarray]:
    """The rows with a deep cell, and their deep cells.

    A cell is deep when its survival is below :data:`SURVIVAL_UNDERFLOW` and no exit factor at
    or before it is at most :data:`CERTAIN_EXIT` (module docstring).  Only rows whose survival
    at the last time is below the threshold can hold one, so only their factors are formed.

    Parameters
    ----------
    survival : ndarray
        ``(..., M)`` the product-limit survival of ``jumps``.
    jumps : ndarray
        ``(K, ..., M)`` the jumps whose sum each factor takes, summed in order as the survival
        sums them.

    Returns
    -------
    rows : tuple of ndarray
        The rows with a deep cell, as :func:`numpy.nonzero` gives them over the leading axes.
    deep : ndarray
        ``(d, M)`` booleans, the deep cells of those rows.
    """
    M = survival.shape[-1]
    # A NaN survival compares False, so a NaN row is never deep.
    index = np.nonzero(survival[..., -1] < SURVIVAL_UNDERFLOW)
    if not index[0].size:
        return index, np.zeros((0, M), dtype=bool)
    factor = jumps[0][index]
    for k in range(1, jumps.shape[0]):
        factor += jumps[k][index]
    np.subtract(1.0, factor, out=factor)
    certain = np.maximum.accumulate(factor <= CERTAIN_EXIT, axis=-1)
    deep = (survival[index] < SURVIVAL_UNDERFLOW) & ~certain
    keep = deep.any(axis=-1)
    return tuple(i[keep] for i in index), deep[keep]


def underflow_rows(exits: FloatArray) -> int:
    """The number of rows whose exits hold a deep cell (:func:`underflow_cells`).

    Parameters
    ----------
    exits : ndarray
        ``(E, c, M)`` the multinomial exit cells.

    Returns
    -------
    int
        The rows.
    """
    survival = np.cumprod(1.0 - exits.sum(axis=0), axis=-1)
    return int(underflow_cells(survival, exits)[0][0].size)


def _recurrence(
    stacked: FloatArray, jumps: FloatArray, rows: tuple[IntArray, ...], targets: int
) -> FloatArray:
    """``(targets * d, M)`` the quotients :math:`G(u_{m+1})` of stacked numerators.

    ``stacked`` holds each target's ``(d, M)`` numerator terms one under the other; the rows'
    factors are gathered once per target, tiled.  Written over ``stacked``.
    """
    tiled = tuple(np.tile(i, targets) for i in rows)
    out = tail_ratio(stacked, jumps, tiled)
    # Z(u_m) = G(u_{m+1}), and nothing follows the last time.
    out[:, :-1] = out[:, 1:]
    out[:, -1] = 0.0
    return out


def _mask(problem: NodeProblem, M: int) -> FloatArray:
    """``(P, M)`` the indicator :math:`1\\{u \\le \\tau_p\\}`."""
    return (np.arange(M)[None, :] <= problem.tau[:, None]).astype(float)


def node_curves(problem: NodeProblem, state: NodeState) -> _Parts:
    """The values of every target on the block's rows at ``state``.

    Parameters
    ----------
    problem : NodeProblem
        The block.
    state : NodeState
        Its fit.

    Returns
    -------
    _Parts
        The curves.
    """
    exits = state.exits
    _E, c, M = exits.shape
    P = problem.n_targets
    mask = _mask(problem, M)
    survival = np.cumprod(1.0 - exits.sum(axis=0), axis=-1)
    before = _before(survival)
    visit_value = np.zeros((P, c, M))
    incidence = nu = bin_survival = None
    if problem.has_visit:
        assert state.continuation is not None
        bin_survival, nu = continuation_curves(state.continuation)
        incidence = _incidence(nu, problem.cause, problem.tau_bin)  # (P, c, U)
        visit_value[:, :, problem.visit_grid] = incidence * mask[:, None, problem.visit_grid]
    values = np.empty((P, c, M))
    start = np.empty((c, P))
    with np.errstate(divide="ignore", invalid="ignore"):
        for p in range(P):
            gain = exits[problem.cause[p]] * mask[p][None, :]
            if problem.has_visit:
                gain = gain + visit_value[p] * exits[-1]
            weighted = before * gain
            start[:, p] = weighted.sum(axis=1)
            z = _after(weighted) / survival
            # The guard: where the segment's survival is zero, Z = v_v.
            values[p] = np.where(survival > 0, z, visit_value[p])
    rows, deep = underflow_cells(survival, exits)
    d = deep.shape[0]
    if d:
        # Deep cells take the recurrence; every other cell keeps the value above.
        (index,) = rows
        stacked = np.empty((P * d, M))
        for p in range(P):
            gain = exits[problem.cause[p]][index] * mask[p][None, :]
            if problem.has_visit:
                gain = gain + visit_value[p][index] * exits[-1][index]
            stacked[p * d : (p + 1) * d] = gain
        quotient = _recurrence(stacked, exits, rows, P)
        for p in range(P):
            values[p][index] = np.where(deep, quotient[p * d : (p + 1) * d], values[p][index])
    return _Parts(survival, values, visit_value, start, incidence, nu, bin_survival)


def node_scores(problem: NodeProblem, state: NodeState, parts: _Parts | None = None) -> FloatArray:
    """``(c, P)`` each row's part of :math:`P_n D^p` at node :math:`k`, unweighted.

    Parameters
    ----------
    problem : NodeProblem
        The block.
    state : NodeState
        Its fit.
    parts : _Parts or None
        Its curves, when already computed.

    Returns
    -------
    ndarray
        The exit term plus the covariate term.
    """
    parts = node_curves(problem, state) if parts is None else parts
    exits = state.exits
    _E, c, M = exits.shape
    P = problem.n_targets
    mask = _mask(problem, M)
    Y = problem.at_risk
    dN = problem.events.astype(float)
    residual = dN - Y[None] * exits  # (E, c, M)
    total_residual = residual.sum(axis=0)
    h = problem.slot_weight * problem.follow[:, None]
    out = np.empty((c, P))
    for p in range(P):
        own = residual[problem.cause[p]] * mask[p][None, :]
        if problem.has_visit:
            own = own + parts.visit_value[p] * residual[-1]
        out[:, p] = (h * (own - parts.values[p] * total_residual)).sum(axis=1)
    if problem.has_visit:
        assert parts.incidence is not None
        seen = np.flatnonzero(problem.visit_at >= 0)
        if seen.size:
            at = problem.visit_at[seen]
            weight = h[seen, problem.visit_grid[at]]
            predicted = parts.incidence[:, seen, at].T  # (s, P)
            out[seen] += weight[:, None] * (problem.next_value[seen] - predicted)
    return out


def node_direction(
    problem: NodeProblem, state: NodeState, v: FloatArray, parts: _Parts | None = None
) -> tuple[FloatArray, FloatArray | None]:
    """The walk's direction in the exits and in the continuation at ``state``.

    Parameters
    ----------
    problem : NodeProblem
        The block.
    state : NodeState
        Its fit.
    v : ndarray
        ``(P,)`` the direction over targets.
    parts : _Parts or None
        Its curves, when already computed.

    Returns
    -------
    exits : ndarray
        ``(E, c, M)`` :math:`\\sum_p v_p \\tilde h_k c^p_e`.
    continuation : ndarray or None
        ``(J, c, U, B)`` :math:`\\sum_p v_p \\tilde h_k \\kappa^p`.
    """
    parts = node_curves(problem, state) if parts is None else parts
    exits = state.exits
    E, c, M = exits.shape
    P = problem.n_targets
    mask = _mask(problem, M)
    weight = problem.slot_weight
    shared = np.tensordot(v, parts.values, axes=1)  # (c, M)
    out = np.empty_like(exits)
    for e in range(E):
        own = np.zeros((c, M))
        if problem.has_visit and e == E - 1:
            own = np.tensordot(v, parts.visit_value, axes=1)
        else:
            for p in range(P):
                if problem.cause[p] == e:
                    own = own + v[p] * mask[p][None, :]
        out[e] = weight * (own - shared)
    if not problem.has_visit:
        return out, None
    assert state.continuation is not None and parts.nu is not None
    assert parts.bin_survival is not None
    lam = state.continuation
    _J, _, _U, B = lam.shape
    h = weight[:, problem.visit_grid][:, :, None]  # (c, U, 1)
    before = _before(parts.bin_survival)
    direction = np.zeros_like(lam)
    bins = np.arange(B)
    # The bins' deep cells (module docstring) take the recurrence over the bins.
    cells, deep = underflow_cells(parts.bin_survival, lam)
    d = deep.shape[0]
    quotient = None
    if d:
        stacked = np.empty((P * d, B))
        for p in range(P):
            inside = (bins <= problem.tau_bin[p]).astype(float)
            stacked[p * d : (p + 1) * d] = lam[problem.cause[p]][cells] * inside[None, :]
        quotient = _recurrence(stacked, lam, cells, P)
    with np.errstate(divide="ignore", invalid="ignore"):
        for p in range(P):
            inside = (bins <= problem.tau_bin[p]).astype(float)
            later = _after(before * lam[problem.cause[p]] * inside[None, None, :])
            rest = np.where(parts.bin_survival > 0, later / parts.bin_survival, 0.0)
            if quotient is not None:
                rest[cells] = np.where(deep, quotient[p * d : (p + 1) * d], rest[cells])
            direction -= v[p] * (h * rest)[None]
            direction[problem.cause[p]] += v[p] * h * inside[None, None, :]
    return out, direction


def tilt(
    state: NodeState, exits: FloatArray, continuation: FloatArray | None, step: float
) -> NodeState:
    """The state one step along a direction.

    Parameters
    ----------
    state : NodeState
        The current fit.
    exits : ndarray
        The exits' direction.
    continuation : ndarray or None
        The continuation's direction.
    step : float
        The step size.

    Returns
    -------
    NodeState
        The tilted fit.
    """
    tilted = tilt_jumps(state.exits[None], step * exits[None])[0]
    lam = state.continuation
    if lam is not None:
        assert continuation is not None
        lam = tilt_jumps(lam[None], step * continuation[None])[0]
    return NodeState(tilted, lam)


def soft_outcome(problem: NodeProblem, state: NodeState) -> FloatArray:
    """``(c, B, J)`` the binned sub-distribution of the event time after the row's visit.

    The death of cause :math:`l` in bin :math:`b` directly, or a visit at :math:`u` followed by
    the continuation's bin :math:`b`: the analogue of X70's ``pseudo_distribution``.

    Parameters
    ----------
    problem : NodeProblem
        The node.
    state : NodeState
        Its final fit.

    Returns
    -------
    ndarray
        Each row's soft outcome, for the previous node's continuation.
    """
    exits = state.exits
    E, _c, M = exits.shape
    B = problem.n_bins
    J = E - 1 if problem.has_visit else E
    survival = np.cumprod(1.0 - exits.sum(axis=0), axis=-1)
    before = _before(survival)
    onehot = np.zeros((M, B))
    inside = problem.bin_of < B
    onehot[np.flatnonzero(inside), problem.bin_of[inside]] = 1.0
    out = np.einsum("lcm,mb->cbl", before[None] * exits[:J], onehot)
    if problem.has_visit:
        assert state.continuation is not None
        _, nu = continuation_curves(state.continuation)
        mass = (before * exits[-1])[:, problem.visit_grid]  # (c, U)
        out += np.einsum("cu,lcub->cbl", mass, nu)
    return out


def node_rows(problem: NodeProblem, state: NodeState) -> tuple[FloatArray, FloatArray]:
    """``(c, P)`` each row's score part and its value at its visit, :math:`Z^p_k(s_k)`.

    Parameters
    ----------
    problem : NodeProblem
        The node.
    state : NodeState
        Its fit.

    Returns
    -------
    tuple of ndarray
        The parts and the values.
    """
    parts = node_curves(problem, state)
    return node_scores(problem, state, parts), parts.start


def node_bounds(
    c: int, targets: int, exits: int, times: int, continuation: tuple[int, int, int] | None
) -> list[tuple[int, int]]:
    """The row blocks of a node: they depend on the node's sizes only.

    A block holds ``NODE_CELLS // width`` rows, ``width`` the larger of a row's (target, exit,
    time) cells and its (target, cause, visit time, bin) cells.  The engine builds, walks and
    commits a node's rows on these blocks whether it keeps them or rebuilds them, so a row's
    numbers never depend on the memory budget, the kept blocks or ``n_jobs`` (X139 B2).

    Parameters
    ----------
    c : int
        Rows.
    targets : int
        Targets ``P``.
    exits : int
        Exits ``E``.
    times : int
        Grid times ``M``.
    continuation : tuple of int or None
        ``(J, U, B)`` at a node with a visit exit.

    Returns
    -------
    list of tuple of int
        The ``[lo, hi)`` ranges in row order.
    """
    width = targets * times * max(exits, 1)
    if continuation is not None:
        J, U, B = continuation
        width = max(width, targets * U * B * J)
    size = max(1, NODE_CELLS // max(width, 1))
    return [(lo, min(lo + size, c)) for lo in range(0, c, size)]


def _blocks(problem: NodeProblem, state: NodeState) -> list[tuple[int, int]]:
    E, c, M = state.exits.shape
    shape = None
    if state.continuation is not None:
        J, _, U, B = state.continuation.shape
        shape = (J, U, B)
    return node_bounds(c, problem.n_targets, E, M, shape)


def _block_state(state: NodeState, lo: int, hi: int) -> NodeState:
    lam = None if state.continuation is None else state.continuation[:, lo:hi]
    return NodeState(state.exits[:, lo:hi], lam)


@dataclass
class NodeWalk:
    """The record of one node's walk.

    Parameters
    ----------
    state : NodeState or None
        The final fit; ``None`` once the engine has read it (its arrays are the size of the
        node's grid, and nothing after the node's soft outcome reads them).
    parts : ndarray
        ``(c, P)`` each row's score part at the final fit.
    start : ndarray
        ``(c, P)`` each row's :math:`Z^p_k(s_k)` at the final fit.
    steps : int
        Accepted steps.
    halvings : int
        Rejected steps.
    converged : bool
        Whether every target's standardized node score reached the cutoff.
    standardized : ndarray
        ``(P,)`` each target's final :math:`|P_n D^p_k| / \\hat\\sigma_p`.
    history : list of float
        The largest standardized node score after each accepted step.
    nan_input : bool
        Whether the initial fit's exits or continuation held a NaN (a NaN hazard jump is
        walked, not refused; ``longitudinal._check_finite`` reads this).
    """

    state: NodeState | None
    parts: FloatArray
    start: FloatArray
    steps: int = 0
    halvings: int = 0
    converged: bool = True
    standardized: FloatArray = field(default_factory=lambda: np.zeros(0))
    history: list[float] = field(default_factory=list)
    nan_input: bool = False


def _evaluate(problem: NodeProblem, state: NodeState, n_jobs: int) -> tuple[FloatArray, FloatArray]:
    c, P = problem.size, problem.n_targets
    parts = np.empty((c, P))
    start = np.empty((c, P))
    bounds = _blocks(problem, state)

    def work(b: int) -> tuple[FloatArray, FloatArray]:
        lo, hi = bounds[b]
        return node_rows(problem.take(lo, hi), _block_state(state, lo, hi))

    def commit(b: int, found: tuple[FloatArray, FloatArray]) -> None:
        lo, hi = bounds[b]
        parts[lo:hi], start[lo:hi] = found

    for_blocks(len(bounds), work, commit, n_jobs)
    return parts, start


def _direction(
    problem: NodeProblem, state: NodeState, v: FloatArray, n_jobs: int
) -> tuple[FloatArray, FloatArray | None]:
    exits = np.empty_like(state.exits)
    lam = None if state.continuation is None else np.empty_like(state.continuation)
    bounds = _blocks(problem, state)

    def work(b: int) -> tuple[FloatArray, FloatArray | None]:
        lo, hi = bounds[b]
        return node_direction(problem.take(lo, hi), _block_state(state, lo, hi), v)

    def commit(b: int, found: tuple[FloatArray, FloatArray | None]) -> None:
        lo, hi = bounds[b]
        exits[:, lo:hi] = found[0]
        if lam is not None:
            assert found[1] is not None
            lam[:, lo:hi] = found[1]

    for_blocks(len(bounds), work, commit, n_jobs)
    return exits, lam


def score_of(problem: NodeProblem, parts: FloatArray) -> FloatArray:
    """``(P,)`` the node's part of :math:`P_n D^p`.

    Parameters
    ----------
    problem : NodeProblem
        The node.
    parts : ndarray
        ``(c, P)`` its rows' parts.

    Returns
    -------
    ndarray
        The weighted sum over the rows divided by the total weight of every unit.
    """
    return (problem.unit_weight @ parts) / problem.total_weight


def walk_node(
    problem: NodeProblem,
    initial: NodeState | list[NodeState],
    *,
    sigma: FloatArray,
    covariance: FloatArray,
    cutoff: float,
    norm: str = "covariance",
    step: float = 0.1,
    max_steps: int = 500,
    walk: bool = True,
    n_jobs: int = 1,
) -> NodeWalk:
    """Walk one node's universal submodel until each target's node score is below the cutoff.

    The stopping statistic is :math:`\\max_p |P_n D^p_k| / \\hat\\sigma_p`, with
    :math:`\\hat\\sigma_p` held at the initial pass's whole-curve value, so the cutoffs of the
    nodes add up to one bound on :math:`P_n D^p`.  Steps follow the baseline walk: a trial is
    accepted when its score is shorter in the metric held at the initial fit, the step halves
    on a rejection and doubles, up to its first value, after an acceptance.

    Parameters
    ----------
    problem : NodeProblem
        The node.
    initial : NodeState or list of NodeState
        The initial fit.  A one-element list hands it over: the walk empties the list and can
        free the fit after its first accepted step, which a bare argument would keep alive
        until the call returns.
    sigma : ndarray
        ``(P,)`` the initial whole-curve standard deviations.
    covariance : ndarray
        ``(P, P)`` the initial whole-curve covariance, which fixes the metric.
    cutoff : float
        The node's cutoff, :math:`s_n / N`.
    norm : {"covariance", "variance", "euclidean"}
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
    NodeWalk
        The final fit and the record.
    """
    sigma = np.where(sigma > 0, sigma, 1.0)
    metric = _metric(covariance, norm)  # type: ignore[arg-type]
    # Hold no more node-sized arrays than the walk needs (X139 B6): the caller hands over the
    # initial fit (in a list, since the caller's frame holds a bare argument until the call
    # returns), a rejected candidate goes before the next is tilted, and the last direction
    # before the next is found, so at most four are alive (the fit, the direction, the tilt's
    # increment and the candidate).
    state = initial.pop() if isinstance(initial, list) else initial
    del initial
    parts, start = _evaluate(problem, state, n_jobs)
    score = score_of(problem, parts)
    statistic = float(np.max(np.abs(score) / sigma)) if score.size else 0.0
    history = [statistic]
    converged = statistic <= cutoff
    if not walk:
        return NodeWalk(state, parts, start, 0, 0, converged, np.abs(score) / sigma, history)
    steps = halvings = 0
    initial_step = step
    while not converged and steps < max_steps and halvings < 2 * max_steps and step >= MIN_STEP:
        weighted = metric @ score
        length = float(np.sqrt(score @ weighted))
        if length == 0.0:
            converged = True
            break
        v = weighted / length
        exits_dir = lam_dir = candidate = None
        exits_dir, lam_dir = _direction(problem, state, v, n_jobs)
        while step >= MIN_STEP and halvings < 2 * max_steps:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                candidate = tilt(state, exits_dir, lam_dir, step)
                trial_parts, trial_start = _evaluate(problem, candidate, n_jobs)
            trial = score_of(problem, trial_parts)
            trial_length = float(np.sqrt(trial @ metric @ trial))
            if np.isfinite(trial_length) and trial_length < length:
                state, parts, start, score = candidate, trial_parts, trial_start, trial
                steps += 1
                step = min(2.0 * step, initial_step)
                break
            del candidate, trial_parts, trial_start
            step /= 2.0
            halvings += 1
        else:
            break
        statistic = float(np.max(np.abs(score) / sigma))
        history.append(statistic)
        converged = statistic <= cutoff
    return NodeWalk(state, parts, start, steps, halvings, converged, np.abs(score) / sigma, history)

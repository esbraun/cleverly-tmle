"""The memory guard of :class:`~cleverly.longitudinal.BlipProjection` (X141 part 3).

A blip projection fits its declared nodes one after another. Node :math:`t` runs stage A (the
pooled working-model TMLE on its sub-panel), then, where a unit was censored before it, the
pre-node stage (:func:`~cleverly.longitudinal._prefix.target_prefix`), and keeps a slim record
of both while the later nodes fit. The fit's peak is the largest phase plus what is resident
when it runs:

- **entry**: each node's features and weights, and the retention factors (:func:`entry_terms`);
- **resident before node** :math:`t` (:func:`resident_terms`): the slim stage-A fits, the
  pre-node fits and the node pieces of every earlier node;
- **stage A of node** :math:`t` (:func:`stage_terms`): the shipped ``ltmle`` draw of the stage-A
  fit, :math:`D_t`, read as a count, its fold-first arrays and its working-model design;
- **the pre-node stage of node** :math:`t` (:func:`prefix_terms`): the current stage-A result
  and the slot values beside the arrays ``target_prefix`` builds;
- **the retention** (:func:`retention_terms`) before node 1, and **the end**
  (:func:`final_terms`): the estimates' curves and the simultaneous band.

Each term is a count read before any learner times a constant fitted by
``tests/diagnostics/x141_p3_memory/blip_fit.py`` to measured fits with GLM learners. The
prediction is :data:`BLIP_MARGIN` times the largest phase, plus the fold workers at
``n_jobs > 1``. A learner's own working memory beyond its design and predictions is not counted.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..estimators import _memory as _shared
from ..estimators._memory import HELPER_BYTES, WORKER_BYTES
from ..exceptions import RefusalReason
from ._memory_guard import LongitudinalMemoryError, _counted, _size, panel_bytes

__all__ = [
    "BLIP",
    "BLIP_FACTOR",
    "BLIP_MARGIN",
    "BLIP_RANGE",
    "BlipCounts",
    "BlipPrediction",
    "NodeCounts",
    "blip_note",
    "blip_prediction",
    "check_blip",
]


@dataclass(frozen=True)
class NodeCounts:
    """What one declared node holds, read before any learner.

    Parameters
    ----------
    time : int
        The node, counted from one.
    rows : int
        The units in the study at the node, :math:`n_t`.
    levels : int
        Treatment levels, :math:`L_t`.
    slots : int
        Reported ``(cause, horizon)`` slots, :math:`H_t`.
    contrasts : int
        Non-reference levels, :math:`C_t`.
    features : int
        Blip features, :math:`k_t`.
    components : int
        Components of the pre-node stage, :math:`q_t`.
    draw : float
        The shipped ``ltmle`` draw of the node's stage-A fit
        (:func:`~cleverly.longitudinal._memory_guard.draw_bytes`), in bytes.
    prefixed : bool
        Whether the node runs the pre-node stage.
    """

    time: int
    rows: int
    levels: int
    slots: int
    contrasts: int
    features: int
    components: int
    draw: float
    prefixed: bool


@dataclass(frozen=True)
class BlipCounts:
    """What a blip projection holds, read before any learner.

    Parameters
    ----------
    n : int
        Units.
    n_times : int
        Panel nodes.
    width : int
        Columns of the widest history design.
    folds : int
        Outer folds.
    jobs : int
        Workers (``n_jobs``).
    causes : int
        Outcome causes; 1 on an end-of-study or survival outcome.
    panel : int
        Bytes of the prepared panel's arrays.
    simultaneous : bool
        Whether the fit builds a simultaneous band.
    n_multiplier : int
        The band's multiplier draws.
    nodes : tuple of NodeCounts
        The declared nodes, in time order.
    replicate_columns : int
        Replicate multipliers per row, zero without a replicate design.
    eliminated : bool
        Whether the panel eliminates competing causes, which adds a competing factor to the
        retention.
    """

    n: int
    n_times: int
    width: int
    folds: int
    jobs: int
    causes: int
    panel: int
    simultaneous: bool
    n_multiplier: int
    nodes: tuple[NodeCounts, ...] = field(default_factory=tuple)
    eliminated: bool = False
    replicate_columns: int = 0

    @property
    def retention_nodes(self) -> int:
        """The nodes the retention is fitted at: the last prefixed node minus one, else 0."""
        prefixed = [node.time for node in self.nodes if node.prefixed]
        return max(prefixed) - 1 if prefixed else 0


def blip_counts(
    data: Any,
    nodes: Sequence[NodeCounts],
    *,
    folds: int,
    jobs: int,
    simultaneous: bool,
    n_multiplier: int,
) -> BlipCounts:
    """The counts of a blip projection on a prepared panel.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    nodes : sequence of NodeCounts
        The declared nodes' counts.
    folds : int
        Outer folds.
    jobs : int
        ``n_jobs``.
    simultaneous : bool
        Whether the fit builds a simultaneous band.
    n_multiplier : int
        The band's multiplier draws.

    Returns
    -------
    BlipCounts
        The counts.
    """
    return BlipCounts(
        n=int(data.n),
        n_times=int(data.n_times),
        width=max(max(int(data.history_width(t)), 1) for t in range(1, int(data.n_times) + 1)),
        folds=int(folds),
        jobs=int(jobs),
        causes=max(len(data.cause_labels or ()), 1),
        panel=panel_bytes(data),
        simultaneous=bool(simultaneous),
        n_multiplier=int(n_multiplier),
        nodes=tuple(nodes),
        eliminated=bool(data.eliminated),
        replicate_columns=0 if data.replicates is None else data.replicates.n_replicates,
    )


def _share(counts: BlipCounts, node: NodeCounts) -> float:
    return node.rows / counts.n


def entry_terms(counts: BlipCounts) -> dict[str, float]:
    """The arrays resident through the fit, in bytes, before their constants."""
    vector = 8.0 * counts.n
    retained = counts.retention_nodes
    return {
        "fixed": 1.0,
        "panel": float(counts.panel),
        "rows": vector,
        "E_phi": vector * sum(_share(counts, node) * (node.features + 1) for node in counts.nodes),
        "E_ret": vector * retained * (2 + counts.eliminated),
    }


def resident_terms(counts: BlipCounts, time: int) -> dict[str, float]:
    """What every node before ``time`` keeps while node ``time`` fits, in bytes."""
    vector = 8.0 * counts.n
    k = counts.folds
    earlier = [node for node in counts.nodes if node.time < time]
    return {
        "R_slim": sum(node.draw for node in earlier),
        "R_pref": vector
        * sum(
            ((k + 2) * (node.time - 1) + 2) * node.components + (node.time - 1) * node.components
            for node in earlier
            if node.prefixed
        ),
        "R_piece": vector
        * sum(
            _share(counts, node) * (2 + node.slots * node.contrasts * node.features)
            for node in earlier
        ),
        "R_cell": vector * sum(_share(counts, node) * node.levels * node.slots for node in earlier),
    }


def _horizons(counts: BlipCounts, node: NodeCounts) -> int:
    """The node's horizons: its slots for one cause, as each cause's working model fits alone."""
    return max(node.slots // counts.causes, 1)


def stage_terms(counts: BlipCounts, node: NodeCounts) -> dict[str, float]:
    """Stage A of ``node`` above what is resident, in bytes.

    ``A_msm`` is the working model's stacked design, one row per unit and cell (level and
    horizon) and one column per level, feature and horizon, which the projection solve copies.
    """
    vector = 8.0 * counts.n
    share = _share(counts, node)
    horizons = _horizons(counts, node)
    return {
        "A_draw": node.draw,
        "A_ff": vector * share * counts.folds * node.levels * horizons,
        "A_msm": vector * share * node.levels**2 * node.features * horizons**2,
    }


def prefix_terms(counts: BlipCounts, node: NodeCounts) -> dict[str, float]:
    """The pre-node stage of ``node`` above what is resident, in bytes; empty when the node
    runs none."""
    if not node.prefixed:
        return {}
    vector = 8.0 * counts.n
    share = _share(counts, node)
    k, q, earlier = counts.folds, node.components, node.time - 1
    return {
        "P_cur": node.draw,
        "P_w": vector * share * counts.width,
        "P_slot": vector * share * (k + 2) * node.levels * node.slots,
        "P_tgt": vector * share * (k + 1) * q,
        "P_q": vector * q,
        "P_kq": vector * k * q,
        "P_tq": vector * earlier * q,
        "P_ktq": vector * k * earlier * q,
    }


def retention_terms(counts: BlipCounts) -> dict[str, float]:
    """The retention's fits before node 1, in bytes; empty without a prefixed node."""
    retained = counts.retention_nodes
    if not retained:
        return {}
    vector = 8.0 * counts.n
    return {
        "T_ret": vector * retained * counts.folds * (1 + counts.eliminated),
        "T_w": vector * counts.width,
    }


def final_terms(counts: BlipCounts) -> dict[str, float]:
    """The estimates' curves and the band, in bytes."""
    vector = 8.0 * counts.n
    return {
        "F_curve": vector
        * sum(node.slots * node.contrasts * node.features for node in counts.nodes),
        "F_band": _shared.band_bytes(counts.n, counts.n_multiplier) if counts.simultaneous else 0.0,
    }


def phases(counts: BlipCounts) -> dict[str, dict[str, float]]:
    """Each phase's terms, with what is resident when it runs, in bytes before their constants.

    Parameters
    ----------
    counts : BlipCounts
        The fit's counts.

    Returns
    -------
    dict of str to dict
        ``"retention"``, ``"A<t>"`` and ``"P<t>"`` per node, and ``"final"``.
    """
    entry = entry_terms(counts)
    out: dict[str, dict[str, float]] = {}
    if counts.retention_nodes:
        out["retention"] = {**entry, **retention_terms(counts)}
    for node in counts.nodes:
        resident = {**entry, **resident_terms(counts, node.time)}
        out[f"A{node.time}"] = {**resident, **stage_terms(counts, node)}
        if node.prefixed:
            out[f"P{node.time}"] = {**resident, **prefix_terms(counts, node)}
    last = max(node.time for node in counts.nodes) + 1
    out["final"] = {**entry, **resident_terms(counts, last), **final_terms(counts)}
    return out


#: Each term's constant, fitted by ``blip_fit.py`` to the records in ``blip.jsonl``.  The records
#: precede the leverage correction, which keeps ``q (q + 1) / 2`` doubles a row for the ``q``
#: coefficients of a node and cause, and ``2 q + 2`` for each node that shows an outcome.  No phase
#: needs a term for them: ``A_msm`` with its constant is larger in the node's own stage A, for up
#: to 16 features and 10 nodes at any number of levels.
BLIP: dict[str, float] = {
    "fixed": 14560225.78,
    "panel": 0.0,
    "rows": 0.0,
    "E_phi": 0.68,
    "E_ret": 3.17,
    "R_slim": 0.02,
    "R_pref": 1.1,
    "R_piece": 22.29,
    "R_cell": 37.04,
    "A_draw": 1.0,
    "A_ff": 0.0,
    "A_msm": 8.46,
    "P_cur": 0.92,
    "P_w": 0.0,
    "P_slot": 6.28,
    "P_tgt": 0.0,
    "P_q": 11.05,
    "P_kq": 3.41,
    "P_tq": 0.0,
    "P_ktq": 2.12,
    "T_ret": 0.0,
    "T_w": 2.92,
    "F_curve": 6.74,
    "F_band": 0.27,
}

#: Each started fold worker's share of the largest phase, beside the shared baseline
#: (:data:`~cleverly.estimators._memory.WORKER_BYTES`, ``HELPER_BYTES``).
WORKER_SHARE = 0.1

#: The margin over the largest phase.
BLIP_MARGIN = 1.35

#: How far the margined prediction may exceed a measured peak.
BLIP_FACTOR = 2.0

#: The bounds of each count over the records the constants were fitted to.
BLIP_RANGE: dict[str, tuple[int, int]] = {
    "n": (5000, 300000),
    "nodes": (1, 8),
    "time": (2, 8),
    "width": (11, 102),
    "folds": (2, 10),
    "jobs": (1, 4),
    "levels": (2, 3),
    "slots": (1, 6),
    "features": (2, 8),
    "causes": (1, 2),
}


@dataclass(frozen=True)
class BlipPrediction:
    """The predicted peak of one ``BlipProjection`` call.

    Parameters
    ----------
    counts : BlipCounts
        The counts it was predicted from.
    phases : dict of str to float
        Each phase's bytes with what is resident, before :data:`BLIP_MARGIN`.
    workers : float
        The fold workers' bytes at ``n_jobs > 1``; 0 otherwise.
    predicted : int
        :data:`BLIP_MARGIN` times the largest phase, plus ``workers``, in whole bytes.
    """

    counts: BlipCounts
    phases: dict[str, float]
    workers: float
    predicted: int

    def largest(self) -> str:
        """The phase that sets the peak, in words."""
        name = max(self.phases, key=lambda key: self.phases[key])
        if name == "retention":
            return "the pre-node retention fits"
        if name == "final":
            return "the estimates and the simultaneous band"
        if name.startswith("G"):
            return f"the coefficient correction of node {name[1:]}"
        what = "stage A" if name.startswith("A") else "the pre-node stage"
        return f"{what} of node {name[1:]}"


def started_workers(counts: BlipCounts) -> int:
    """The worker processes ``n_jobs`` starts: all of them once a cross-fit has two or more
    folds (loky starts its whole pool), and none otherwise."""
    return counts.jobs if counts.jobs > 1 and counts.folds > 1 else 1


def busy_workers(counts: BlipCounts) -> int:
    """The workers that hold a fold at once: at most one per fold; 0 without workers."""
    started = started_workers(counts)
    return min(started, counts.folds) if started > 1 else 0


def _phase_bytes(terms: Mapping[str, float]) -> float:
    return math.fsum(BLIP[name] * value for name, value in terms.items())


def blip_prediction(counts: BlipCounts) -> BlipPrediction:
    """The predicted peak of a blip projection.

    Parameters
    ----------
    counts : BlipCounts
        The fit's counts.

    Returns
    -------
    BlipPrediction
        The prediction and its phases.
    """
    sizes = {name: _phase_bytes(terms) for name, terms in phases(counts).items()}
    for node in counts.nodes:
        # One cause at a time. A prefix can add fixed contributions on the full panel.
        p = node.features * node.contrasts * _horizons(counts, node)
        work = _shared.guard_workspace(counts.n, p, counts.n, counts.replicate_columns)
        resident = {**entry_terms(counts), **resident_terms(counts, node.time + 1)}
        sizes[f"G{node.time}"] = _phase_bytes(resident) + 8 * work
    largest = max(sizes.values())
    workers = 0.0
    started = started_workers(counts)
    if started > 1:
        workers = (
            started * WORKER_BYTES + HELPER_BYTES + busy_workers(counts) * WORKER_SHARE * largest
        )
    predicted = math.ceil(BLIP_MARGIN * largest + workers)
    return BlipPrediction(counts=counts, phases=sizes, workers=workers, predicted=int(predicted))


def outside_range(counts: BlipCounts) -> str | None:
    """The counts outside :data:`BLIP_RANGE`, or ``None``.

    Parameters
    ----------
    counts : BlipCounts
        The fit's counts.

    Returns
    -------
    str or None
        One clause per count outside its measured bounds.
    """
    values = {
        "n": counts.n,
        "nodes": len(counts.nodes),
        "time": max(node.time for node in counts.nodes),
        "width": counts.width,
        "folds": counts.folds,
        "jobs": started_workers(counts),
        "levels": max(node.levels for node in counts.nodes),
        "slots": max(node.slots for node in counts.nodes),
        "features": max(node.features for node in counts.nodes),
        "causes": counts.causes,
    }
    names = {
        "n": "units",
        "nodes": "declared nodes",
        "time": "(the last declared node)",
        "width": "history columns",
        "folds": "outer folds",
        "jobs": "workers",
        "levels": "treatment levels",
        "slots": "slots a node",
        "features": "features a node",
        "causes": "causes",
    }
    reasons = [
        f"{values[name]:,} {names[name]}, measured {low:,} to {high:,}"
        for name, (low, high) in BLIP_RANGE.items()
        if not low <= values[name] <= high
    ]
    return "; ".join(reasons) or None


def _described(counts: BlipCounts) -> str:
    parts = [
        f"{counts.n:,} units",
        _counted(len(counts.nodes), "declared node"),
        _counted(counts.width, "history column"),
        _counted(max(node.features for node in counts.nodes), "feature") + " a node",
        _counted(counts.folds, "fold"),
    ]
    if counts.retention_nodes:
        parts.append("censoring before a node")
    if counts.jobs > 1:
        parts.append(f"n_jobs {counts.jobs}")
    return ", ".join(parts)


def _tail(counts: BlipCounts) -> str:
    outside = outside_range(counts)
    extrapolated = (
        ""
        if outside is None
        else f" This fit lies outside the calibrated range of the model ({outside}), so the "
        "prediction is an extrapolation."
    )
    return (
        "The prediction counts the arrays the estimator holds, calibrated with GLM learners; a "
        "learner's own working memory beyond its design and predictions is not counted. It can "
        f"exceed the measured peak by up to {BLIP_FACTOR:g} times.{extrapolated}"
    )


def blip_refusal(
    prediction: BlipPrediction, budget: int, *, explicit: bool
) -> LongitudinalMemoryError:
    """The error of a blip projection whose prediction exceeds its budget.

    Parameters
    ----------
    prediction : BlipPrediction
        The prediction.
    budget : int
        The budget in bytes.
    explicit : bool
        Whether ``max_memory_bytes`` set the budget, rather than the memory available now.

    Returns
    -------
    LongitudinalMemoryError
        The error, with ``predicted`` and ``budget`` set.
    """
    counts = prediction.counts
    predicted = prediction.predicted
    source = "which max_memory_bytes sets" if explicit else "the memory available now"
    condition = (
        f"BlipProjection's fit ({_described(counts)}) is predicted to need about "
        f"{_size(predicted)} ({predicted:,} bytes) at its peak, in {prediction.largest()}; the "
        f"budget is {_size(budget)} ({budget:,} bytes), {source}. {_tail(counts)} No learner "
        "was fitted."
    )
    remedies = [
        f"Pass max_memory_bytes= a value above {predicted:,} (an argument of BlipProjection)",
        "fewer features or declared nodes",
    ]
    if prediction.workers:
        remedies.append("n_jobs=1")
    error = LongitudinalMemoryError(
        condition,
        reason=RefusalReason.INVALID_DECLARATION,
        alternative=", or ".join(remedies) + ".",
    )
    error.predicted, error.budget = predicted, int(budget)
    return error


def check_blip(budget: int | None, counts: BlipCounts) -> BlipPrediction:
    """Refuse a blip projection whose predicted peak exceeds the budget, before any learner.

    Parameters
    ----------
    budget : int or None
        ``max_memory_bytes``; ``None`` reads the memory available now, and nothing is checked
        where the platform does not report it.
    counts : BlipCounts
        The fit's counts.

    Returns
    -------
    BlipPrediction
        The prediction the call was admitted with.

    Raises
    ------
    LongitudinalMemoryError
        When the prediction exceeds the budget.
    """
    from ..utils.memory import available_memory

    prediction = blip_prediction(counts)
    explicit = budget is not None
    limit = budget if explicit else available_memory()
    if limit is not None and prediction.predicted > limit:
        raise blip_refusal(prediction, int(limit), explicit=explicit)
    return prediction


def blip_note(prediction: BlipPrediction) -> str:
    """The planned-fit preview's note on the prediction the guard checks.

    Parameters
    ----------
    prediction : BlipPrediction
        The prediction.

    Returns
    -------
    str
        One note.
    """
    return (
        f"The fit is predicted to need about {_size(prediction.predicted)} "
        f"({prediction.predicted:,} bytes) at its peak ({_described(prediction.counts)}), "
        "which the memory guard checks against max_memory_bytes or the memory available when "
        f"the fit starts. {_tail(prediction.counts)}"
    )

"""The memory guard of :class:`~cleverly.longitudinal.StructuralNestedMean` (X141 part 3).

A structural fit runs two phases one after the other, and its peak is the larger of them:

- **a draw** (one cross-fitting split): the out-of-fold nuisances of every node, the
  residuals the g-estimating equations read, the solve and the estimates, beside the kept
  record of every earlier draw;
- **the band**: the simultaneous band's multiplier buffer, beside the kept record of every
  draw and the combined estimates.

Each phase is a sum of terms, each an array count the fit fixes before any learner, times a
measured constant (:data:`DRAW`, :data:`BAND`). The prepared panel and a fixed allowance are
resident in both. The prediction is :data:`STRUCTURAL_MARGIN` times the larger phase, plus the
fold workers at ``n_jobs > 1`` (:func:`worker_bytes`): each nuisance regression with two or more
folds starts all ``n_jobs`` loky processes, each an idle baseline
(:data:`~cleverly.estimators._memory.WORKER_BYTES`, with ``HELPER_BYTES`` once), and the at most
one busy worker per fold holds its fold's history design and learner, :data:`WORKER_SHARE` times
the widest history design's ``8 n w`` bytes.

The constants were fitted by ``tests/diagnostics/x141_p3_memory/structural_fit.py`` from the
records in ``tests/diagnostics/x141_p3_memory/structural.jsonl``, fitted with GLM learners.
A learner's own working memory beyond the history design it is handed and its predictions is
not counted; neither are the fold learners ``keep_learners=True`` keeps.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..estimators import _memory as _shared
from ..estimators._memory import HELPER_BYTES, WORKER_BYTES
from ..exceptions import RefusalReason
from ..learners.glm import _block_rows
from ._memory_guard import LongitudinalMemoryError, _counted, _size, panel_bytes
from ._structural_leverage import BLOCK_BYTES, cluster_bytes, row_bytes

__all__ = [
    "BAND",
    "DRAW",
    "STRUCTURAL_FACTOR",
    "STRUCTURAL_MARGIN",
    "STRUCTURAL_RANGE",
    "WORKER_SHARE",
    "StructuralCounts",
    "StructuralPrediction",
    "busy_workers",
    "check_structural",
    "started_workers",
    "structural_counts",
    "structural_note",
    "structural_prediction",
    "worker_bytes",
]


@dataclass(frozen=True)
class StructuralCounts:
    """What a structural fit holds, read before any learner.

    Parameters
    ----------
    n : int
        Units.
    n_times : int
        Treatment nodes.
    width : int
        Columns of the widest history design a nuisance learner is handed.
    blips : int
        Blip coefficients over every node, :math:`P = \\sum_t p_t d_t`.
    pairs : int
        Columns of the treatment means and their residuals over the node pairs
        :math:`t \\le j`, :math:`\\sum_{t \\le j} p_j d_j`.
    codings : int
        Columns of the treatment codings over every node, :math:`\\sum_t d_t`.
    folds : int
        Outer folds of a draw.
    repeats : int
        Cross-fitting draws.
    regimens : int
        Declared static regimens.
    features : int
        Blip features over every node, :math:`\\sum_t p_t`: one regimen's feature rows.
    levels : int
        The most treatment levels at a node; 0 when every node holds a dose.
    panel : int
        Bytes of the prepared panel's arrays.
    simultaneous : bool
        Whether the fit builds a simultaneous band.
    n_multiplier : int
        The band's multiplier draws.
    jobs : int
        ``n_jobs``.
    clusters : int, default=0
        Clusters; 0 on an unclustered fit.
    largest_cluster : int, default=1
        Rows of the largest cluster; 1 on an unclustered fit.
    """

    n: int
    n_times: int
    width: int
    blips: int
    pairs: int
    codings: int
    folds: int
    repeats: int
    regimens: int
    features: int
    levels: int
    panel: int
    simultaneous: bool
    n_multiplier: int
    jobs: int = 1
    clusters: int = 0
    largest_cluster: int = 1


def structural_counts(
    data: Any,
    nodes: Sequence[Any],
    *,
    folds: int,
    repeats: int,
    regimens: int,
    simultaneous: bool,
    n_multiplier: int,
    jobs: int = 1,
) -> StructuralCounts:
    """The counts of a structural fit on a prepared panel.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    nodes : sequence of _Node
        The blip layout of each node.
    folds : int
        Outer folds of a draw.
    repeats : int
        Cross-fitting draws.
    regimens : int
        Declared static regimens.
    simultaneous : bool
        Whether the fit builds a simultaneous band.
    n_multiplier : int
        The band's multiplier draws.
    jobs : int, default=1
        ``n_jobs``.

    Returns
    -------
    StructuralCounts
        The counts.
    """
    sizes = [int(node.size) for node in nodes]
    members = (
        None if data.cluster is None else np.unique(np.asarray(data.cluster), return_counts=True)[1]
    )
    return StructuralCounts(
        n=int(data.n),
        n_times=len(nodes),
        width=max(max(int(data.history_width(t)), 1) for t in range(1, len(nodes) + 1)),
        blips=sum(sizes),
        pairs=sum(j * size for j, size in enumerate(sizes, start=1)),
        codings=sum(int(node.d) for node in nodes),
        folds=int(folds),
        repeats=int(repeats),
        regimens=int(regimens),
        features=sum(int(node.p) for node in nodes),
        levels=max((int(node.n_levels) for node in nodes), default=0),
        panel=panel_bytes(data),
        simultaneous=bool(simultaneous),
        n_multiplier=int(n_multiplier),
        jobs=int(jobs),
        clusters=0 if members is None else int(members.size),
        largest_cluster=1 if members is None else int(members.max()),
    )


def root_bytes(counts: StructuralCounts) -> float:
    """The per-unit matrices of the leverage correction that a draw holds at once.

    One block of units (:data:`._structural_leverage.BLOCK_BYTES`), or all of them when they
    take less, or the largest cluster when it takes more.
    """
    c = counts
    if not c.clusters:
        return float(min(BLOCK_BYTES, c.n * row_bytes(c.n_times, c.pairs, c.blips)))
    every = c.clusters * cluster_bytes(0, c.blips, c.n_times) + c.n * (
        cluster_bytes(1, c.blips, c.n_times) - cluster_bytes(0, c.blips, c.n_times)
    )
    largest = cluster_bytes(c.largest_cluster, c.blips, c.n_times)
    return float(min(max(BLOCK_BYTES, largest), every))


def _kept_columns(counts: StructuralCounts) -> float:
    """The ``n``-vectors one draw's record keeps.

    The first-order and the corrected curve of each coefficient and of each contrast, the
    corrected curves of the reference mean and of each level, and the class probabilities. A
    draw also keeps what sizes the reference of each estimate: the residual design, the node
    residuals, the weights, the own term of the reference mean and of each level, the outcome
    codes (four bytes a row), one flag a node (one byte a row) and, on a clustered fit, the
    cluster codes.
    """
    c = counts
    reference = c.blips + c.n_times * 1.125 + c.regimens + 2.5 + (1 if c.clusters else 0)
    return 2 * c.blips + c.codings + 3 * c.regimens + 1 + reference


def draw_terms(counts: StructuralCounts) -> dict[str, float]:
    """The draw phase's terms in bytes, before their constants.

    ``rows`` is one ``n``-vector; ``width`` the widest history design; ``stored`` the out-of-fold
    nuisances and their residuals, one vector per node and per column of the treatment means
    and codings; ``blips`` the observed blip design, its scores and their curves; ``folds`` the
    per-fold state of a cross-fit; ``regimens`` each regimen's level curves and the feature rows
    of the one being evaluated; ``buffers`` one row block of a GLM's design on the widest history,
    and its information matrix; ``root`` one block of the leverage correction's per-unit
    matrices (:func:`root_bytes`); ``kept`` the record each earlier draw keeps
    (:func:`_kept_columns`).
    """
    c = counts
    vector = 8.0 * c.n
    columns = c.width + 1
    return {
        "fixed": 1.0,
        "panel": float(c.panel),
        "rows": vector,
        "width": vector * c.width,
        "stored": vector * (c.n_times + c.pairs + c.codings),
        "blips": vector * c.blips,
        "folds": vector * c.folds,
        "regimens": vector * (c.regimens + c.features),
        "buffers": 8.0 * (min(c.n, _block_rows(columns)) * columns + columns**2),
        "root": root_bytes(c),
        "kept": vector * (c.repeats - 1) * _kept_columns(c),
    }


def band_terms(counts: StructuralCounts) -> dict[str, float]:
    """The band phase's terms in bytes, before their constants.

    ``band`` is the multiplier buffer (:func:`cleverly.estimators._memory.band_bytes`) over the
    rows, or the clusters of a clustered fit, 0 with
    the band off; ``curves`` the influence curves the band covers, one per regimen mean, contrast
    and blip coefficient; ``kept`` the record of every draw; the rest as :func:`draw_terms`.
    """
    c = counts
    vector = 8.0 * c.n
    return {
        "fixed": 1.0,
        "panel": float(c.panel),
        "rows": vector,
        "band": _shared.band_bytes(c.clusters or c.n, c.n_multiplier) if c.simultaneous else 0.0,
        "curves": vector * (2 * c.regimens + c.blips) if c.simultaneous else 0.0,
        "kept": vector * c.repeats * _kept_columns(c),
    }


#: The draw phase's constants, one per :func:`draw_terms` term, fitted by
#: ``tests/diagnostics/x141_p3_memory/structural_fit.py`` on ``structural.jsonl``.
DRAW: dict[str, float] = {
    "fixed": 3866914.61,
    "panel": 0.41,
    "rows": 0.0,
    "width": 1.88,
    "stored": 2.54,
    "blips": 0.0,
    "folds": 0.0,
    "regimens": 3.73,
    "buffers": 3.45,
    "root": 0.28,
    "kept": 1.01,
}

#: The band phase's constants, one per :func:`band_terms` term, fitted as :data:`DRAW` is.
BAND: dict[str, float] = {
    "fixed": 2920335.61,
    "panel": 0.97,
    "rows": 0.0,
    "band": 0.84,
    "curves": 1.23,
    "kept": 1.42,
}

#: The bounds the constants were measured over (86 records: 59 traced, 16 resident-set, 11 with
#: fold workers, from 5,000 to 300,000 units); a fit outside them is an extrapolation, which
#: the refusal states.
STRUCTURAL_RANGE: dict[str, tuple[int, int]] = {
    "n": (5000, 300000),
    "n_times": (3, 8),
    "width": (12, 102),
    "blips": (3, 90),
    "folds": (1, 10),
    "repeats": (1, 3),
    "regimens": (0, 64),
    "levels": (2, 3),
    "jobs": (1, 6),
}

#: Each busy fold worker's bytes over the widest history design's ``8 n w``, beside the idle
#: baseline of every started process: the least multiple of 0.05 that covers every ``--tree``
#: record's workers. A worker holds its fold's design, the copies its learner makes and its
#: predictions.
WORKER_SHARE = 3.15

#: The margin over the larger phase: the least multiple of 0.05, at least the longitudinal
#: guards' 1.35, that lifts every resident-set peak of the records to its prediction. The
#: records' largest resident peak over its unmargined prediction is 1.47.
STRUCTURAL_MARGIN = 1.5

#: How far the margined prediction may exceed a measured peak over the records (the largest
#: reading, 2.22, rounded up to a quarter).
STRUCTURAL_FACTOR = 2.25


@dataclass(frozen=True)
class StructuralPrediction:
    """The predicted peak of one ``StructuralNestedMean`` call and its phases.

    Parameters
    ----------
    counts : StructuralCounts
        The counts it was predicted from.
    draw : float
        The draw phase's bytes, before :data:`STRUCTURAL_MARGIN`.
    band : float
        The band phase's bytes, before the margin.
    workers : float
        The fold workers' bytes at ``n_jobs > 1``; 0 otherwise.
    predicted : int
        The margin times the larger phase, plus ``workers``, in whole bytes.
    """

    counts: StructuralCounts
    draw: float
    band: float
    workers: float
    predicted: int

    def largest(self) -> str:
        """The phase that sets the peak, as the refusal names it."""
        if self.workers > STRUCTURAL_MARGIN * max(self.draw, self.band):
            return "the n_jobs fold workers"
        if self.band > self.draw:
            return "the simultaneous band's multiplier draws"
        return "one cross-fitting draw's nuisances and residuals"


def _phase(terms: Mapping[str, float], constants: Mapping[str, float]) -> float:
    return sum(constants[name] * value for name, value in terms.items())


def started_workers(counts: StructuralCounts) -> int:
    """The worker processes a nuisance regression starts: all ``n_jobs`` of them once it has
    two or more folds (loky starts its whole pool), and none in this process otherwise.

    Parameters
    ----------
    counts : StructuralCounts
        The fit's counts, with ``jobs`` resolved (:func:`~._memory_guard.effective_jobs`).

    Returns
    -------
    int
        The processes; 1 when the regressions run in this process.
    """
    return counts.jobs if counts.jobs > 1 and counts.folds > 1 else 1


def busy_workers(counts: StructuralCounts) -> int:
    """The workers that hold a fold at once: at most one per fold.

    Parameters
    ----------
    counts : StructuralCounts
        The fit's counts.

    Returns
    -------
    int
        The busy workers; 0 when the regressions run in this process.
    """
    started = started_workers(counts)
    return min(started, counts.folds) if started > 1 else 0


def worker_bytes(counts: StructuralCounts) -> float:
    """The fold workers' bytes: every started process's idle baseline and the helpers, and
    :data:`WORKER_SHARE` times the widest history design for each busy one.

    Parameters
    ----------
    counts : StructuralCounts
        The fit's counts.

    Returns
    -------
    float
        Bytes; 0 when the regressions run in this process.
    """
    started = started_workers(counts)
    if started <= 1:
        return 0.0
    design = 8.0 * counts.n * counts.width
    return started * WORKER_BYTES + HELPER_BYTES + busy_workers(counts) * WORKER_SHARE * design


def structural_prediction(counts: StructuralCounts) -> StructuralPrediction:
    """The predicted peak of a structural fit, with the margin.

    Parameters
    ----------
    counts : StructuralCounts
        The fit's counts.

    Returns
    -------
    StructuralPrediction
        The prediction and its phases.
    """
    draw = _phase(draw_terms(counts), DRAW)
    band = _phase(band_terms(counts), BAND)
    workers = worker_bytes(counts)
    predicted = math.ceil(STRUCTURAL_MARGIN * max(draw, band) + workers)
    return StructuralPrediction(
        counts=counts, draw=draw, band=band, workers=workers, predicted=int(predicted)
    )


_RANGE_NAMES = {
    "n": "units",
    "n_times": "nodes",
    "width": "history columns",
    "blips": "blip coefficients",
    "folds": "outer folds",
    "repeats": "repeats",
    "regimens": "regimens",
    "levels": "treatment levels",
    "jobs": "workers",
}


def outside_range(counts: StructuralCounts) -> str | None:
    """The counts outside :data:`STRUCTURAL_RANGE`, or ``None``.

    Parameters
    ----------
    counts : StructuralCounts
        The fit's counts.

    Returns
    -------
    str or None
        One clause per count outside its measured bounds.
    """
    reasons = []
    for name, (low, high) in STRUCTURAL_RANGE.items():
        value = started_workers(counts) if name == "jobs" else getattr(counts, name)
        if not low <= value <= high:
            reasons.append(f"{value:,} {_RANGE_NAMES[name]}, measured {low:,} to {high:,}")
    return "; ".join(reasons) or None


def _described(counts: StructuralCounts) -> str:
    parts = [
        f"{counts.n:,} units",
        _counted(counts.n_times, "node"),
        _counted(counts.width, "history column"),
        _counted(counts.blips, "blip coefficient"),
        _counted(counts.folds, "fold"),
    ]
    if counts.repeats > 1:
        parts.append(_counted(counts.repeats, "repeat"))
    if counts.regimens:
        parts.append(_counted(counts.regimens, "regimen"))
    if counts.jobs > 1:
        parts.append(f"n_jobs {counts.jobs}")
    return ", ".join(parts)


def _tail(counts: StructuralCounts) -> str:
    outside = outside_range(counts)
    extrapolated = (
        ""
        if outside is None
        else f" This fit lies outside the calibrated range of the model ({outside}), so the "
        "prediction is an extrapolation."
    )
    return (
        "The prediction counts the arrays the estimator holds, calibrated with GLM learners; a "
        "learner's own working memory beyond its design and predictions is not counted, nor "
        "are the fold learners keep_learners=True keeps. It can exceed the measured peak by up "
        f"to {STRUCTURAL_FACTOR:g} times.{extrapolated}"
    )


def structural_refusal(
    prediction: StructuralPrediction, budget: int, *, explicit: bool
) -> LongitudinalMemoryError:
    """The error of a structural fit whose prediction exceeds its budget.

    Parameters
    ----------
    prediction : StructuralPrediction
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
        f"StructuralNestedMean's fit ({_described(counts)}) is predicted to need about "
        f"{_size(predicted)} ({predicted:,} bytes) at its peak, most of it in "
        f"{prediction.largest()}; the budget is {_size(budget)} ({budget:,} bytes), {source}. "
        f"{_tail(counts)} No learner was fitted."
    )
    remedies = [
        f"Pass max_memory_bytes= a value above {predicted:,} (an argument of StructuralNestedMean)"
    ]
    if prediction.workers:
        remedies.append("n_jobs=1")
    if prediction.band > prediction.draw:
        remedies.append("simultaneous=False (no band)")
    else:
        remedies.append("fewer history columns or blip features")
    if counts.repeats > 1:
        remedies.append("fewer repeats=")
    error = LongitudinalMemoryError(
        condition,
        reason=RefusalReason.INVALID_DECLARATION,
        alternative=", or ".join(remedies) + ".",
    )
    error.predicted, error.budget = predicted, int(budget)
    return error


def check_structural(budget: int | None, counts: StructuralCounts) -> StructuralPrediction:
    """Refuse a structural fit whose predicted peak exceeds the budget, before any learner.

    Parameters
    ----------
    budget : int or None
        ``max_memory_bytes``; ``None`` reads the memory available now
        (:func:`~cleverly.utils.memory.available_memory`), and nothing is checked where the
        platform does not report it.
    counts : StructuralCounts
        The fit's counts.

    Returns
    -------
    StructuralPrediction
        The prediction the call was admitted with.

    Raises
    ------
    LongitudinalMemoryError
        When the prediction exceeds the budget.
    """
    from ..utils.memory import available_memory

    prediction = structural_prediction(counts)
    explicit = budget is not None
    limit = budget if explicit else available_memory()
    if limit is not None and prediction.predicted > limit:
        raise structural_refusal(prediction, int(limit), explicit=explicit)
    return prediction


def structural_note(prediction: StructuralPrediction) -> str:
    """The planned-fit preview's note on the prediction the guard checks.

    Parameters
    ----------
    prediction : StructuralPrediction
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

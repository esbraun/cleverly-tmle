"""The memory guard of the three longitudinal baselines (X137 part D2).

:class:`~cleverly.longitudinal.SequentialGComputation`,
:class:`~cleverly.longitudinal.SequentialIPW` and
:class:`~cleverly.longitudinal.ParametricGFormula` run these phases one after another, and the
peak of a fit is the largest of them:

- **the models**: the mechanism's regressions, and every conditional model of the g-formula;
- **the simulation** (g-formula only): one regimen's simulated histories, chunk by chunk;
- **the cells**: one regimen, cause and horizon at a time, its regressions (g-computation), its
  curve and its node records, beside the records of the earlier cells;
- **the band**: the simultaneous band's multiplier buffer, beside the records of every cell;
- **the bootstrap**: a replicate's own largest phase, beside the records of every cell.

Each phase is a sum of terms, each an array count the fit fixes before any learner, times a
measured constant (:data:`CONSTANTS`). The prediction is :data:`BASELINE_MARGIN` times the
largest phase. At ``n_jobs > 1`` the bootstrap runs in loky processes
(:func:`worker_bytes`): every started one an idle baseline
(:data:`~cleverly.estimators._memory.WORKER_BYTES`, with ``HELPER_BYTES`` once), and each busy one
:data:`WORKER_SHARE` times a replicate's largest phase.

The constants were fitted by ``tests/diagnostics/x137_baseline_memory/fit.py`` from the records in
``tests/diagnostics/x137_baseline_memory/records.jsonl``, fitted with GLM learners. Another
learner's own working memory, beyond the design it is handed and its predictions, is not counted;
neither are the learners ``keep_learners=True`` keeps.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..estimators import _memory as _shared
from ..estimators._memory import HELPER_BYTES, WORKER_BYTES
from ..exceptions import RefusalReason
from ..learners.glm import GLM, _block_rows
from ._memory_guard import LongitudinalMemoryError, _counted, _size, effective_jobs, panel_bytes

__all__ = [
    "BASELINE_FACTOR",
    "BASELINE_MARGIN",
    "BASELINE_RANGE",
    "CONSTANTS",
    "WORKER_SHARE",
    "BaselineCounts",
    "BaselinePrediction",
    "baseline_counts",
    "baseline_note",
    "baseline_prediction",
    "baseline_refusal",
    "check_baseline",
    "phase_terms",
    "worker_bytes",
]


@dataclass(frozen=True)
class BaselineCounts:
    """What a baseline fit holds, read before any learner.

    Parameters
    ----------
    estimator : str
        ``"gcomp"``, ``"ipw"`` or ``"parametric_gformula"``.
    n : int
        Units.
    n_times : int
        Nodes.
    width : int
        Columns of the widest design a learner is handed.
    parameters : int
        Coefficients of the largest GLM: the columns of the widest design after
        ``interactions=``, times its non-reference classes.
    columns : int
        The columns of that GLM's design, after ``interactions=``.
    regimens : int
        Regimens.
    causes : int
        Absorbing causes; 1 without competing risks.
    horizons : tuple of int
        The reported horizons.
    mechanism : int
        The ``n``-vectors of the fitted mechanism: each treatment node's class probabilities,
        each retention probability, and both at each regimen.
    policies : int
        The ``n``-vectors of the regimens' policy densities.
    models : int
        The fitted models: the mechanism's, and the g-formula's conditional models.
    density : int
        Bytes of the density ratio's fit at a continuous treatment node; 0 without one.
    panel : int
        Bytes of the prepared panel's arrays.
    simultaneous : bool
        Whether the fit builds a simultaneous band.
    n_multiplier : int
        The band's multiplier draws.
    clusters : int
        Clusters; 0 on an unclustered fit.
    bootstrap : int
        Bootstrap replicates.
    jobs : int
        ``n_jobs``, resolved.
    n_draws : int
        The g-formula's copies of each unit behind the estimate; 0 on the other two.
    n_derivative_draws : int
        Its copies behind the derivatives; 0 on the other two.
    mixed : bool
        Whether a node holds a treatment vector with a dose, whose density is not counted.
    """

    estimator: str
    n: int
    n_times: int
    width: int
    parameters: int
    columns: int
    regimens: int
    causes: int
    horizons: tuple[int, ...]
    mechanism: int
    policies: int
    models: int
    density: int
    panel: int
    simultaneous: bool
    n_multiplier: int
    clusters: int = 0
    bootstrap: int = 0
    jobs: int = 1
    n_draws: int = 0
    n_derivative_draws: int = 0
    mixed: bool = False

    @property
    def cells(self) -> int:
        """The cells of one regimen: a cause at a horizon."""
        return self.causes * len(self.horizons)


def _density_bytes(estimator: Any, data: Any) -> int:
    """The density ratio's largest node fit, beside what every node's fit keeps."""
    from ..learners.density import density_fit_memory
    from ..learners.density_ratio import classifier_fit_memory
    from .sequential import Folds

    folds = Folds.single(int(data.n))
    largest = kept = 0
    for time in range(1, int(data.n_decisions) + 1):
        if data.node_kind(time) != "continuous" or data.is_held_node(time):
            continue
        dose = np.asarray(data.treatment[:, time - 1], dtype=float)
        rows = np.isfinite(dose)
        width = int(data.history_width(time))
        if estimator._route == "classifier":
            fit, ratios = classifier_fit_memory(
                estimator.treatment_learner,
                int(data.n),
                width,
                [folds],
                [0],
                atoms=len(data.node_atoms(time)),
                fit_mask=rows,
            )
            largest, kept = max(largest, fit), kept + ratios
            continue
        fit, reading, density = density_fit_memory(
            estimator.treatment_learner,
            dose,
            [folds],
            width,
            n_bins=estimator.density_bins,
            mask=rows,
        )
        largest, kept = max(largest, fit, reading), kept + density
    return largest + kept


def _glm_columns(learners: Sequence[Any], width: int) -> int:
    """The columns of the widest GLM design, or of a main-terms one without a GLM."""
    glms = [learner for learner in learners if isinstance(learner, GLM)]
    return max([1 + width, *(learner._n_columns(width) for learner in glms)])


def baseline_counts(
    estimator: Any,
    data: Any,
    *,
    plans: Sequence[Any] | None,
    regimens: int,
    horizons: Sequence[int],
) -> BaselineCounts:
    """The counts of a baseline fit on a prepared panel.

    Parameters
    ----------
    estimator : _Baseline
        The estimator, with ``ratio`` resolved.
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan or None
        The resolved plans; ``None`` when a fitted tuner sets them, which counts every node as a
        policy node of every regimen.
    regimens : int
        The number of regimens.
    horizons : sequence of int
        The reported horizons.

    Returns
    -------
    BaselineCounts
        The counts.
    """
    kind = str(estimator._estimator)
    n_times = int(data.n_times)
    nodes = range(1, n_times + 1)
    levels = {
        t: 2 if data.node_kind(t) in ("continuous", "mixed") else len(data.treatment_levels[t - 1])
        for t in nodes
        if not data.is_held_node(t)
    }
    causes = max(len(data.cause_labels), 1)
    reported = tuple(int(h) for h in horizons)
    if plans is None:
        policy = [dict(levels) for _ in range(regimens)]
    else:
        policy = [
            {t: int(plan.policy_at(t).shape[1]) for t in nodes if plan.is_policy_node(t)}
            for plan in plans
        ]
    factors = len(levels) + n_times * (len(data.censoring_names) > 0)
    factors += n_times * bool(data.eliminated)
    width = max(int(data.history_width(t, include_current=True)) for t in nodes)
    classes = max([2, *levels.values()])
    learners = [estimator.treatment_learner, estimator.censoring_learner]
    learners.append(estimator.competing_learner)
    models, draws, derivative_draws = factors, 0, 0
    if kind != "ipw":
        learners += [estimator.outcome_learner, estimator.pseudo_learner]
    if kind == "parametric_gformula":
        from .gformula import natural_nodes, resolve_covariates

        blocks = resolve_covariates(data, estimator.covariate_types)
        modelled = [v for block in blocks for v in block if v.modelled]
        classes = max([classes, *(len(v.levels) for v in modelled if v.kind == "categorical")])
        if data.is_survival:
            classes = max(classes, causes + 1)
        natural = len(levels) if plans is None else len(natural_nodes(data, plans))
        models += len(modelled) + natural + (n_times if data.is_survival else 1)
        learners += [estimator.covariate_learner, estimator.hazard_learner]
        draws, derivative_draws = estimator.n_draws, estimator.n_derivative_draws
    columns = _glm_columns(learners, width)
    return BaselineCounts(
        estimator=kind,
        n=int(data.n),
        n_times=n_times,
        width=width,
        parameters=columns * (classes - 1),
        columns=columns,
        regimens=int(regimens),
        causes=causes,
        horizons=reported,
        mechanism=sum(levels.values()) + n_times + 2 * regimens * n_times,
        policies=sum(k for p in policy for k in p.values()),
        models=models,
        density=_density_bytes(estimator, data),
        panel=panel_bytes(data),
        simultaneous=bool(estimator.simultaneous),
        n_multiplier=int(estimator.n_multiplier),
        clusters=0 if data.cluster is None else int(np.unique(data.cluster).size),
        bootstrap=int(estimator.n_bootstrap),
        jobs=effective_jobs(estimator.n_jobs),
        n_draws=draws,
        n_derivative_draws=derivative_draws,
        mixed=any(data.node_kind(t) == "mixed" for t in nodes),
    )


def _buffer_bytes(counts: BaselineCounts) -> float:
    """One design block of the largest GLM, and its information matrix."""
    c = counts
    return 8.0 * (min(c.n, _block_rows(c.columns)) * c.columns + c.parameters**2)


def _record_terms(counts: BaselineCounts) -> dict[str, float]:
    """What the cells keep: one vector per node of each regimen, cause and horizon."""
    c = counts
    return {"steps": 8.0 * c.n * c.regimens * c.causes * sum(c.horizons)}


def _resident_terms(counts: BaselineCounts) -> dict[str, float]:
    """What every phase holds: a fixed allowance, the panel, one vector of the units, the
    mechanism's vectors (:attr:`BaselineCounts.mechanism`) and the policy densities."""
    c = counts
    vector = 8.0 * c.n
    return {
        "fixed": 1.0,
        "panel": float(c.panel),
        "rows": vector,
        "mechanism": vector * c.mechanism,
        "policies": vector * c.policies,
    }


def _simulation_terms(counts: BaselineCounts) -> dict[str, float]:
    """The simulation's own terms: one chunk of simulated histories, whose rows
    :func:`~.gformula._chunk_units` bounds, and its derivatives by cell."""
    from .gformula import _chunk_units

    c = counts
    estimate, derivative = (
        8.0 * m * _chunk_units(c.n, m, c.width) for m in (c.n_draws, c.n_derivative_draws)
    )
    chunk = max(estimate, derivative)
    return {
        "chunk_table": chunk * c.width,
        "chunk_cells": derivative * c.cells * (c.causes + 1),
    }


def phase_terms(counts: BaselineCounts, phase: str) -> dict[str, float]:
    """The terms of one phase in bytes, before their constants.

    ``design`` is the widest history design; ``buffers`` one row block of the largest GLM's design
    and its information; ``models`` one vector per fitted model; ``density`` a continuous node's
    density ratio fit; ``band`` the multiplier buffer
    (:func:`cleverly.estimators._memory.band_bytes`) over the rows or the clusters; the rest as
    :func:`_resident_terms`, :func:`_record_terms` and :func:`_simulation_terms`.

    Parameters
    ----------
    counts : BaselineCounts
        The fit's counts.
    phase : {"models", "simulation", "cells", "band"}
        The phase.

    Returns
    -------
    dict of str to float
        Bytes by term.
    """
    c = counts
    vector = 8.0 * c.n
    design = {"design": vector * c.width, "models": vector * c.models}
    terms = _resident_terms(c)
    if phase == "models":
        return {**terms, **design, "buffers": _buffer_bytes(c), "density": float(c.density)}
    if phase == "simulation":
        return {**terms, **design, "buffers": _buffer_bytes(c), **_simulation_terms(c)}
    if phase == "cells":
        return {**terms, **design, "buffers": _buffer_bytes(c), **_record_terms(c)}
    if phase == "band":
        rows = c.clusters or c.n
        band = _shared.band_bytes(rows, c.n_multiplier) if c.simultaneous else 0.0
        kept = {"models": design["models"], "design": design["design"]}
        return {**terms, **kept, **_record_terms(c), "band": band}
    raise ValueError(f"{phase!r} is not a phase of a baseline fit")


#: The phases of a fit without a bootstrap, by estimator.
PHASES: dict[str, tuple[str, ...]] = {
    "gcomp": ("models", "cells", "band"),
    "ipw": ("models", "cells", "band"),
    "parametric_gformula": ("models", "simulation", "cells", "band"),
}

#: Each term's constant, by estimator and phase: the linear program's fit of the traced peaks of
#: the fit cells, rounded up. A term that carries less than 1% of every fit cell's
#: prediction is absent.
CONSTANTS: dict[str, dict[str, dict[str, float]]] = {
    "gcomp": {
        "models": {
            "fixed": 1693703.09,
            "rows": 6.74,
            "mechanism": 1.21,
            "policies": 3.12,
            "design": 2.09,
            "buffers": 4.51,
        },
        "cells": {
            "panel": 2.61,
            "mechanism": 1.71,
            "policies": 10.38,
            "buffers": 2.83,
            "steps": 3.04,
        },
        "band": {"panel": 0.98, "mechanism": 2.13, "policies": 4.48, "steps": 4.54, "band": 0.86},
    },
    "ipw": {
        "models": {
            "fixed": 1762881.17,
            "rows": 6.34,
            "mechanism": 1.21,
            "policies": 3.12,
            "design": 2.09,
            "buffers": 4.51,
        },
        "cells": {
            "fixed": 280181.02,
            "panel": 2.03,
            "mechanism": 2.74,
            "policies": 3.62,
            "design": 0.04,
            "buffers": 2.02,
            "steps": 3.92,
        },
        "band": {
            "fixed": 259158.98,
            "panel": 1.1,
            "mechanism": 1.98,
            "policies": 3.26,
            "steps": 5.51,
            "band": 0.85,
        },
    },
    "parametric_gformula": {
        "models": {
            "fixed": 1877928.3,
            "panel": 0.56,
            "rows": 8.7,
            "mechanism": 1.5,
            "policies": 3.12,
            "design": 2.52,
            "buffers": 4.89,
        },
        "simulation": {
            "fixed": 2552943.14,
            "panel": 3.75,
            "mechanism": 1.53,
            "design": 1.05,
            "buffers": 0.24,
            "chunk_table": 4.34,
            "chunk_cells": 3.49,
        },
        "cells": {
            "panel": 1.79,
            "rows": 31.99,
            "mechanism": 1.05,
            "policies": 3.77,
            "models": 0.99,
            "buffers": 1.5,
            "steps": 7.35,
        },
        "band": {
            "fixed": 256262.43,
            "panel": 1.09,
            "mechanism": 1.91,
            "policies": 3.28,
            "steps": 6.06,
            "band": 0.85,
        },
    },
}

#: The counts of the fit cells, by estimator. A count outside them makes the refusal say that the
#: prediction is an extrapolation.
BASELINE_RANGE: dict[str, dict[str, tuple[int, int]]] = {
    "gcomp": {
        "n": (5000, 60000),
        "n_times": (2, 5),
        "width": (33, 113),
        "parameters": (34, 562),
        "regimens": (2, 6),
        "causes": (1, 2),
        "n_horizons": (1, 5),
        "jobs": (1, 4),
    },
    "ipw": {
        "n": (5000, 60000),
        "n_times": (2, 5),
        "width": (33, 113),
        "parameters": (34, 562),
        "regimens": (2, 6),
        "causes": (1, 2),
        "n_horizons": (1, 5),
        "jobs": (1, 4),
    },
    "parametric_gformula": {
        "n": (5000, 60000),
        "n_times": (2, 5),
        "width": (33, 113),
        "parameters": (34, 562),
        "regimens": (2, 6),
        "causes": (1, 2),
        "n_horizons": (1, 5),
        "jobs": (1, 4),
        "n_draws": (5, 40),
        "n_derivative_draws": (5, 20),
    },
}

#: The share of a replicate's largest phase that a bootstrap in this process adds to the records
#: the fit keeps.
BOOTSTRAP_SHARE = 1.0

#: The share of a replicate's largest phase that a busy bootstrap worker holds.
WORKER_SHARE = 1.05

#: The margin on the largest phase: it lifts every resident peak of the fit cells.
BASELINE_MARGIN = 1.4

#: The refusal's bound on how far the prediction can exceed the measured peak: the largest ratio
#: over a resident peak of at least 64 MiB, over every cell, rounded up to a quarter.
BASELINE_FACTOR = 2.0


@dataclass(frozen=True)
class BaselinePrediction:
    """The predicted peak of one baseline fit and its phases.

    Parameters
    ----------
    counts : BaselineCounts
        The counts it was predicted from.
    phases : dict of str to float
        Each phase's bytes in this process, before :data:`BASELINE_MARGIN`, the bootstrap's
        included.
    workers : float
        The bootstrap workers' bytes at ``n_jobs > 1``; 0 otherwise.
    predicted : int
        The margin times the largest phase, plus ``workers``, in whole bytes.
    """

    counts: BaselineCounts
    phases: dict[str, float]
    workers: float
    predicted: int

    @property
    def largest(self) -> str:
        """The phase of this process that sets the peak."""
        return max(self.phases, key=lambda name: self.phases[name])


def _phase(terms: Mapping[str, float], constants: Mapping[str, float]) -> float:
    """The phase's bytes. No fit cell has a dose, so ``density``, already in bytes, counts once."""
    fitted = sum(constants.get(name, 0.0) * value for name, value in terms.items())
    return fitted + terms.get("density", 0.0)


def _records(counts: BaselineCounts) -> float:
    """What a finished fit keeps while its bootstrap runs: the band phase without its buffer."""
    terms = phase_terms(counts, "band")
    return _phase({**terms, "band": 0.0}, CONSTANTS[counts.estimator]["band"])


def _fit_phases(counts: BaselineCounts) -> dict[str, float]:
    return {
        phase: _phase(phase_terms(counts, phase), CONSTANTS[counts.estimator][phase])
        for phase in PHASES[counts.estimator]
    }


def replicate_bytes(counts: BaselineCounts) -> float:
    """The largest phase of one bootstrap replicate, which builds no band.

    Parameters
    ----------
    counts : BaselineCounts
        The fit's counts.

    Returns
    -------
    float
        Bytes.
    """
    return max(_fit_phases(replace(counts, simultaneous=False)).values())


def started_workers(counts: BaselineCounts) -> int:
    """The worker processes the bootstrap starts: all ``n_jobs`` of them, and 1 (this process)
    without a bootstrap or at ``n_jobs=1``.

    Parameters
    ----------
    counts : BaselineCounts
        The fit's counts.

    Returns
    -------
    int
        The processes.
    """
    return counts.jobs if counts.bootstrap > 1 else 1


def worker_bytes(counts: BaselineCounts) -> float:
    """The bootstrap workers' bytes: every started process's idle baseline and the helpers, and
    :data:`WORKER_SHARE` times a replicate for each busy one.

    Parameters
    ----------
    counts : BaselineCounts
        The fit's counts.

    Returns
    -------
    float
        Bytes; 0 when the replicates run in this process.
    """
    started = started_workers(counts)
    if started <= 1:
        return 0.0
    busy = min(started, counts.bootstrap)
    return started * WORKER_BYTES + HELPER_BYTES + busy * WORKER_SHARE * replicate_bytes(counts)


def baseline_prediction(counts: BaselineCounts) -> BaselinePrediction:
    """The predicted peak of a baseline fit, with the margin.

    Parameters
    ----------
    counts : BaselineCounts
        The fit's counts.

    Returns
    -------
    BaselinePrediction
        The prediction and its phases.
    """
    phases = _fit_phases(counts)
    if counts.bootstrap and started_workers(counts) == 1:
        phases["bootstrap"] = _records(counts) + BOOTSTRAP_SHARE * replicate_bytes(counts)
    workers = worker_bytes(counts)
    predicted = math.ceil(BASELINE_MARGIN * max(phases.values()) + workers)
    return BaselinePrediction(
        counts=counts, phases=phases, workers=workers, predicted=int(predicted)
    )


_ENGINES = {
    "gcomp": "SequentialGComputation",
    "ipw": "SequentialIPW",
    "parametric_gformula": "ParametricGFormula",
}

_PHASE_NAMES = {
    "models": "the model fits",
    "simulation": "the simulated histories",
    "cells": "the regimens' regressions, curves and node records",
    "band": "the simultaneous band's multiplier draws",
    "bootstrap": "a bootstrap replicate",
}

_RANGE_NAMES = {
    "n": "units",
    "n_times": "nodes",
    "width": "history columns",
    "parameters": "coefficients of one model",
    "regimens": "regimens",
    "causes": "causes",
    "n_horizons": "horizons",
    "jobs": "workers",
    "n_draws": "draws",
    "n_derivative_draws": "derivative draws",
}


def range_value(counts: BaselineCounts, name: str) -> int:
    """The value of one :data:`BASELINE_RANGE` entry.

    Parameters
    ----------
    counts : BaselineCounts
        The fit's counts.
    name : str
        The entry.

    Returns
    -------
    int
        The count.
    """
    if name == "jobs":
        return started_workers(counts)
    if name == "n_horizons":
        return len(counts.horizons)
    return int(getattr(counts, name))


def outside_range(counts: BaselineCounts) -> str | None:
    """The counts outside :data:`BASELINE_RANGE`, or ``None``.

    Parameters
    ----------
    counts : BaselineCounts
        The fit's counts.

    Returns
    -------
    str or None
        One clause per count outside its measured bounds.
    """
    reasons = []
    for name, (low, high) in BASELINE_RANGE[counts.estimator].items():
        value = range_value(counts, name)
        if not low <= value <= high:
            reasons.append(f"{value:,} {_RANGE_NAMES[name]}, measured {low:,} to {high:,}")
    if counts.density:
        reasons.append("a continuous treatment node, whose ratio fit is counted, not measured")
    if counts.mixed:
        reasons.append("a treatment vector with a dose, whose density fit is not counted")
    return "; ".join(reasons) or None


def _described(counts: BaselineCounts) -> str:
    parts = [
        f"{counts.n:,} units",
        _counted(counts.n_times, "node"),
        _counted(counts.width, "history column"),
        _counted(counts.regimens, "regimen"),
    ]
    if counts.causes > 1:
        parts.append(f"{counts.causes} causes")
    if len(counts.horizons) > 1:
        parts.append(f"{len(counts.horizons)} horizons")
    if counts.n_draws:
        parts.append(f"n_draws {counts.n_draws} and n_derivative_draws {counts.n_derivative_draws}")
    if counts.bootstrap:
        parts.append(f"n_bootstrap {counts.bootstrap}")
    if counts.jobs > 1:
        parts.append(f"n_jobs {counts.jobs}")
    return ", ".join(parts)


def _tail(counts: BaselineCounts) -> str:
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
        "are the learners keep_learners=True keeps. It can exceed the measured peak by up "
        f"to {BASELINE_FACTOR:g} times.{extrapolated}"
    )


def baseline_refusal(
    prediction: BaselinePrediction, budget: int, *, explicit: bool
) -> LongitudinalMemoryError:
    """The error of a baseline fit whose prediction exceeds its budget.

    Parameters
    ----------
    prediction : BaselinePrediction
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
    largest = prediction.largest
    engine = _ENGINES[counts.estimator]
    source = "which max_memory_bytes sets" if explicit else "the memory available now"
    parallel = prediction.workers > BASELINE_MARGIN * max(prediction.phases.values())
    most = "the n_jobs bootstrap workers" if parallel else _PHASE_NAMES[largest]
    condition = (
        f"{engine}'s fit ({_described(counts)}) is predicted to need about "
        f"{_size(predicted)} ({predicted:,} bytes) at its peak, most of it in {most}; the "
        f"budget is {_size(budget)} ({budget:,} bytes), {source}. "
        f"{_tail(counts)} No learner was fitted."
    )
    remedies = [f"Pass max_memory_bytes= a value above {predicted:,} (an argument of {engine})"]
    if prediction.workers:
        remedies.append("n_jobs=1")
    if largest == "band":
        remedies.append("simultaneous=False (no band)")
    elif largest == "simulation":
        remedies.append("a smaller n_derivative_draws=")
    remedies.append("fewer covariate columns, regimens or horizons")
    error = LongitudinalMemoryError(
        condition,
        reason=RefusalReason.INVALID_DECLARATION,
        alternative=", or ".join(remedies) + ".",
    )
    error.predicted, error.budget = predicted, int(budget)
    return error


def check_baseline(budget: int | None, counts: BaselineCounts) -> BaselinePrediction:
    """Refuse a baseline fit whose predicted peak exceeds the budget, before any learner.

    Parameters
    ----------
    budget : int or None
        ``max_memory_bytes``; ``None`` reads the memory available now
        (:func:`~cleverly.utils.memory.available_memory`), and nothing is checked where the
        platform does not report it.
    counts : BaselineCounts
        The fit's counts.

    Returns
    -------
    BaselinePrediction
        The prediction the call was admitted with.

    Raises
    ------
    LongitudinalMemoryError
        When the prediction exceeds the budget.
    """
    from ..utils.memory import available_memory

    prediction = baseline_prediction(counts)
    explicit = budget is not None
    limit = budget if explicit else available_memory()
    if limit is not None and prediction.predicted > limit:
        raise baseline_refusal(prediction, int(limit), explicit=explicit)
    return prediction


def baseline_note(prediction: BaselinePrediction) -> str:
    """The planned-fit preview's note on the prediction the guard checks.

    Parameters
    ----------
    prediction : BaselinePrediction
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

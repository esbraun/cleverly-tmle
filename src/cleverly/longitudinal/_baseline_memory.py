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
:data:`WORKER_SHARE` times a replicate's largest phase and :data:`BUSY_WORKER_BYTES`.

The constants were fitted by ``tests/diagnostics/x137_baseline_memory/fit.py`` from the records in
``tests/diagnostics/x137_baseline_memory/records.jsonl``, nearly all fitted with GLM learners.
Another learner's own working memory, beyond the design it is handed and its predictions, is not
counted; neither are the learners ``keep_learners=True`` keeps.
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
    "BUSY_WORKER_BYTES",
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
        Columns of the widest design a learner is handed; on the g-formula, of its table, where a
        categorical covariate takes one column per class but the first.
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
    levels : int
        The most levels of a treatment node; 2 at a dose, whose branches are two.
    policies : int
        The ``n``-vectors of the regimens' policy densities.
    arms : int
        The ``n``-vectors the g-computation cells keep: the predictions at each level of each
        policy node up to the cell's horizon.
    models : int
        The fitted models: the mechanism's, and the g-formula's conditional models.
    density : int
        Bytes of the density ratio's fit at a continuous treatment node; 0 without one.
    density_kept : int
        The bytes of it that every later phase holds: each node's fitted density or ratios.
    panel : int
        Bytes of the prepared panel's arrays.
    simultaneous : bool
        Whether the fit can build a simultaneous band (:func:`baseline_counts`).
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
    labels : int
        The most non-reference classes of a model it draws from; 1 on the other two.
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
    levels: int
    policies: int
    arms: int
    models: int
    density: int
    density_kept: int
    panel: int
    simultaneous: bool
    n_multiplier: int
    clusters: int = 0
    bootstrap: int = 0
    jobs: int = 1
    n_draws: int = 0
    n_derivative_draws: int = 0
    labels: int = 1
    mixed: bool = False

    @property
    def cells(self) -> int:
        """The cells of one regimen: a cause at a horizon."""
        return self.causes * len(self.horizons)


def _density_bytes(estimator: Any, data: Any) -> tuple[int, int]:
    """The density ratio's largest node fit beside what every node's fit keeps, and the latter."""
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
        if np.any(data.weights == 0):
            rows &= (
                (data.weights > 0)
                & data.uncensored_through(time - 1)
                & data.event_free_through(time - 1)
            )
            rows &= ~np.isin(dose, data.node_atoms(time))
            if not rows.any():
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
    return largest + kept, kept


def _glm_columns(learners: Sequence[Any], width: int) -> int:
    """The columns of the widest GLM design, or of a main-terms one without a GLM."""
    glms = [learner for learner in learners if isinstance(learner, GLM)]
    return max([1 + width, *(learner._n_columns(width) for learner in glms)])


def _other_learner(learner: Any) -> bool:
    """Whether a declared learner is not a GLM; ``None`` is the default one."""
    return learner is not None and not isinstance(learner, GLM)


def _varies(data: Any, target: Any, rows: Any) -> bool:
    """Whether ``target`` takes two values on the ``rows`` of positive weight.

    A model whose target takes one value there fits no learner: the estimate reads a constant,
    which licenses an interval whatever the learner.
    """
    values = np.asarray(target, dtype=float)[np.asarray(rows, dtype=bool) & (data.weights > 0.0)]
    return bool(np.unique(values[np.isfinite(values)]).size > 1)


def _ipw_reads_other(estimator: Any, data: Any) -> bool:
    """Whether an IPW weight surely reads a learner other than a GLM."""
    known = data.known_mechanisms
    treatment = _other_learner(estimator.treatment_learner)
    censoring = estimator.censoring_learner
    censored = bool(data.censoring_names) and _other_learner(
        estimator.treatment_learner if censoring is None else censoring
    )
    for time in range(1, int(data.n_times) + 1):
        at_risk = data.uncensored_through(time - 1) & data.event_free_through(time - 1)
        if (
            treatment
            and data.node_kind(time) == "categorical"
            and not data.is_held_node(time)
            and (known is None or known.treatment_at(time) is None)
            and _varies(data, data.node_codes(time), at_risk)
        ):
            return True
        if (
            censored
            and (known is None or known.censoring_at(time) is None)
            and _varies(data, data.censoring_target[:, time - 1], at_risk)
        ):
            return True
    return False


def _gcomp_reads_other(
    estimator: Any, data: Any, plans: Sequence[Any] | None, horizons: Sequence[int]
) -> bool:
    """Whether a g-computation recursion surely reads a learner other than a GLM."""
    outcome = _other_learner(estimator.outcome_learner)
    pseudo = estimator.pseudo_learner
    later = outcome if pseudo is None else _other_learner(pseudo)
    if plans is None or not (outcome or later):
        return False
    for plan in plans:
        masks = plan.masks(data)
        for horizon in horizons:
            if not (outcome or (later and horizon > 1)):
                continue
            rows = masks.following(horizon)
            if data.cause_event is not None:
                events = data.cause_event[:, horizon - 1, :]
                targets = [events[:, cause] for cause in range(events.shape[1])]
            else:
                targets = [data.event[:, horizon - 1] if data.is_survival else data.outcome]
            if any(_varies(data, target, rows) for target in targets):
                return True
    return False


def _gformula_reads_other(estimator: Any, data: Any, blocks: Sequence[Sequence[Any]]) -> bool:
    """Whether the g-formula surely simulates from a learner other than a GLM."""
    if _other_learner(estimator.covariate_learner):
        for time in range(2, int(data.n_times) + 1):
            rows = data.uncensored_through(time - 1) & data.event_free_through(time - 1)
            block = data.time_varying[time - 1]
            for variable in blocks[time - 1]:
                # A Gaussian covariate takes a GLM only.
                if not variable.modelled or variable.kind not in ("binary", "categorical"):
                    continue
                coded = variable.kind == "categorical"
                read = variable.observed_codes if coded else variable.observed_values
                if _varies(data, read(block), rows):
                    return True
    if not data.is_survival:
        rows = data.uncensored_through(data.n_times)
        return _other_learner(estimator.outcome_learner) and _varies(data, data.outcome, rows)
    if not _other_learner(estimator.hazard_learner):
        return False
    for time in range(1, int(data.n_times) + 1):
        rows = data.uncensored_through(time) & data.event_free_through(time - 1)
        events = data.event if data.cause_event is None else data.cause_event.any(axis=2)
        if _varies(data, events[:, time - 1], rows):
            return True
    return False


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
    arms = causes * sum(k for p in policy for h in reported for t, k in p.items() if t <= h)
    density, density_kept = _density_bytes(estimator, data)
    factors = len(levels) + n_times * (len(data.censoring_names) > 0)
    factors += n_times * bool(data.eliminated)
    width = max(int(data.history_width(t, include_current=True)) for t in nodes)
    classes = max([2, *levels.values()])
    learners = [estimator.treatment_learner, estimator.censoring_learner]
    learners.append(estimator.competing_learner)
    models, draws, derivative_draws, labels = factors, 0, 0, 1
    if kind != "ipw":
        learners += [estimator.outcome_learner, estimator.pseudo_learner]
    if kind == "parametric_gformula":
        from .gformula import Layout, natural_nodes, resolve_covariates

        blocks = resolve_covariates(data, estimator.covariate_types)
        modelled = [v for block in blocks for v in block if v.modelled]
        natural = tuple(levels) if plans is None else tuple(natural_nodes(data, plans))
        drawn = [2, *(len(v.levels) for v in modelled if v.kind == "categorical")]
        drawn += [levels[t] for t in natural]
        if data.is_survival:
            drawn.append(causes + 1)
        labels = max(drawn) - 1
        classes = max(classes, *drawn)
        width = max(width, Layout.build(data, blocks).width)
        models += len(modelled) + len(natural) + (n_times if data.is_survival else 1)
        learners += [estimator.covariate_learner, estimator.hazard_learner]
        draws, derivative_draws = estimator.n_draws, estimator.n_derivative_draws
    # One estimate has no band, and neither has a fit whose estimate reads a learner other than a
    # GLM, which licenses no interval. A learner counts only where the estimate surely reads it.
    band = bool(estimator.simultaneous) and regimens * causes * len(reported) > 1
    if band and kind == "ipw":
        band = not _ipw_reads_other(estimator, data)
    elif band and kind == "gcomp":
        band = not _gcomp_reads_other(estimator, data, plans, reported)
    elif band:
        band = not _gformula_reads_other(estimator, data, blocks)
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
        levels=max([2, *levels.values()]),
        policies=sum(k for p in policy for k in p.values()),
        arms=arms if kind == "gcomp" else 0,
        models=models,
        density=density,
        density_kept=density_kept,
        panel=panel_bytes(data),
        simultaneous=band,
        n_multiplier=int(estimator.n_multiplier),
        clusters=0 if data.cluster is None else int(np.unique(data.cluster).size),
        bootstrap=int(estimator.n_bootstrap),
        jobs=effective_jobs(estimator.n_jobs),
        n_draws=draws,
        n_derivative_draws=derivative_draws,
        labels=labels,
        mixed=any(data.node_kind(t) == "mixed" for t in nodes),
    )


def _buffer_bytes(counts: BaselineCounts) -> float:
    """One design block of the largest GLM, and its information matrix."""
    c = counts
    return 8.0 * (min(c.n, _block_rows(c.columns)) * c.columns + c.parameters**2)


def _record_terms(counts: BaselineCounts) -> dict[str, float]:
    """What the cells keep: ``steps`` one vector per node of each regimen, cause and horizon, and
    ``arms`` the predictions at each level of a policy node."""
    c = counts
    vector = 8.0 * c.n
    return {"steps": vector * c.regimens * c.causes * sum(c.horizons), "arms": vector * c.arms}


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
    :func:`~.gformula._chunk_units` bounds, with a policy's density at each node
    (``chunk_policies``) and a drawn model's score by cell and class (``chunk_cells``);
    ``copies`` (:func:`_copies`); and ``curves``, the curves and simulation variances of the
    regimens simulated before it, one vector per cell."""
    from .gformula import _chunk_units

    c = counts
    estimate, derivative = (
        8.0 * m * _chunk_units(c.n, m, c.width) for m in (c.n_draws, c.n_derivative_draws)
    )
    chunk = max(estimate, derivative)
    return {
        "chunk_table": chunk * c.width,
        "chunk_policies": chunk * c.policies / c.regimens,
        "chunk_cells": derivative * c.cells * c.labels,
        "copies": _copies(c),
        "curves": 8.0 * c.n * c.regimens * c.cells,
    }


def _copies(counts: BaselineCounts) -> float:
    """The derivative draws of every unit by cell, which the reference regimen keeps for the
    others and the cells phase reads its simulation variances from."""
    return 8.0 * counts.n * counts.n_derivative_draws * counts.cells


def phase_terms(counts: BaselineCounts, phase: str) -> dict[str, float]:
    """The terms of one phase in bytes, before their constants.

    ``design`` is the widest history design; ``buffers`` one row block of the largest GLM's design
    and its information; ``models`` one vector per fitted model; ``density`` a continuous node's
    density ratio fit, and in the later phases what it keeps; ``band`` the multiplier buffer
    (:func:`cleverly.estimators._memory.band_bytes`) over the rows or the clusters;
    ``arm_design`` the second design that a g-computation policy node predicts at, one level at a
    time, beside the observed one; the rest as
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
    terms["density"] = float(c.density_kept)
    if phase == "simulation":
        return {**terms, **design, "buffers": _buffer_bytes(c), **_simulation_terms(c)}
    if phase == "cells":
        terms.update({**design, "buffers": _buffer_bytes(c), **_record_terms(c)})
        if c.arms:
            terms["arm_design"] = design["design"]
        return {**terms, "copies": _copies(c)} if c.n_draws else terms
    if phase == "band":
        rows = c.clusters or c.n
        band = _shared.band_bytes(rows, c.n_multiplier) if c.simultaneous else 0.0
        kept = {"models": design["models"], "design": design["design"]}
        return {**terms, **kept, **_record_terms(c), "band": band}
    raise ValueError(f"{phase!r} is not a phase of a baseline fit")


#: The terms that count once, at their own bytes, and take no constant: no fit cell has a dose, and
#: the program would trade a policy node's design against the policies' densities, which number
#: more in a fit with a policy at every node than in one with a policy at a single node.
COUNTED = ("density", "arm_design")

#: The phases of a fit without a bootstrap, by estimator.
PHASES: dict[str, tuple[str, ...]] = {
    "gcomp": ("models", "cells", "band"),
    "ipw": ("models", "cells", "band"),
    "parametric_gformula": ("models", "simulation", "cells", "band"),
}

#: Each term's constant, by estimator and phase: the linear program's fit of the traced peaks of
#: the fit cells, and of their resident peaks over the margin, rounded up. A term that
#: carries less than 1% of every fit cell's prediction is absent.
CONSTANTS: dict[str, dict[str, dict[str, float]]] = {
    "gcomp": {
        "models": {
            "fixed": 2370356.2,
            "mechanism": 1.45,
            "policies": 0.94,
            "design": 2.08,
            "buffers": 4.72,
        },
        "cells": {"panel": 3.65, "rows": 47.44, "policies": 11.23, "buffers": 4.12, "steps": 0.85},
        "band": {
            "fixed": 999777.18,
            "panel": 0.42,
            "mechanism": 1.8,
            "policies": 3.26,
            "design": 0.77,
            "steps": 4.72,
            "arms": 0.8,
            "band": 0.84,
        },
    },
    "ipw": {
        "models": {
            "fixed": 483652.41,
            "panel": 1.89,
            "rows": 16.28,
            "mechanism": 0.96,
            "policies": 2.11,
            "buffers": 4.97,
        },
        "cells": {
            "fixed": 5209734.27,
            "mechanism": 0.7,
            "policies": 2.0,
            "design": 2.14,
            "buffers": 2.58,
            "steps": 7.43,
        },
        "band": {
            "fixed": 493000.86,
            "panel": 1.14,
            "mechanism": 2.19,
            "policies": 2.56,
            "steps": 4.71,
            "band": 0.86,
        },
    },
    "parametric_gformula": {
        "models": {
            "panel": 2.64,
            "rows": 65.82,
            "mechanism": 1.51,
            "policies": 2.59,
            "buffers": 3.87,
        },
        "simulation": {
            "fixed": 2984043.75,
            "panel": 3.16,
            "buffers": 1.38,
            "chunk_table": 3.26,
            "chunk_policies": 0.63,
            "chunk_cells": 1.35,
            "copies": 5.06,
            "curves": 6.71,
        },
        "cells": {
            "panel": 1.82,
            "mechanism": 2.75,
            "policies": 1.73,
            "buffers": 1.75,
            "steps": 3.35,
            "copies": 3.19,
        },
        "band": {
            "fixed": 1607442.97,
            "panel": 1.2,
            "rows": 11.36,
            "mechanism": 1.4,
            "policies": 1.88,
            "steps": 6.2,
            "band": 0.86,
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
        "levels": (2, 6),
        "policies": (0, 60),
        "causes": (1, 2),
        "n_horizons": (1, 5),
        "cells": (1, 10),
        "jobs": (1, 4),
    },
    "ipw": {
        "n": (5000, 60000),
        "n_times": (2, 5),
        "width": (33, 113),
        "parameters": (34, 562),
        "regimens": (2, 6),
        "levels": (2, 6),
        "policies": (0, 60),
        "causes": (1, 2),
        "n_horizons": (1, 5),
        "cells": (1, 10),
        "jobs": (1, 4),
    },
    "parametric_gformula": {
        "n": (5000, 60000),
        "n_times": (2, 5),
        "width": (33, 113),
        "parameters": (34, 800),
        "regimens": (2, 6),
        "levels": (2, 6),
        "policies": (0, 60),
        "causes": (1, 2),
        "n_horizons": (1, 5),
        "cells": (1, 10),
        "jobs": (1, 4),
        "n_draws": (5, 40),
        "n_derivative_draws": (5, 20),
        "labels": (1, 16),
    },
}

#: The share of a replicate's largest phase that a bootstrap in this process adds to the records
#: the fit keeps.
BOOTSTRAP_SHARE = 0.95

#: The share of a replicate's largest phase that a busy bootstrap worker holds, the margin
#: included.
WORKER_SHARE = 1.35

#: What a busy worker holds whatever the size of its replicate, most of it the import of the
#: installed dataframe libraries that the history frame of a policy or a rule checks for. A worker
#: under a rule or a policy held 28 to 32 MiB more than one under static regimens. This process
#: pays the import before the guard reads the memory available.
BUSY_WORKER_BYTES = 33554432

#: The margin on the largest phase, the longitudinal guards' own.
BASELINE_MARGIN = 1.35

#: How far the prediction exceeded a resident peak of at least 64 MiB, at most over every cell,
#: rounded up to a quarter. The refusal states it.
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
    """The phase's bytes: the fitted terms, and those of :data:`COUNTED`."""
    fitted = sum(constants.get(name, 0.0) * value for name, value in terms.items())
    return fitted + sum(terms.get(name, 0.0) for name in COUNTED)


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
    :data:`WORKER_SHARE` times a replicate and :data:`BUSY_WORKER_BYTES` for each busy one.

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
    each = WORKER_SHARE * replicate_bytes(counts) + BUSY_WORKER_BYTES
    return started * WORKER_BYTES + HELPER_BYTES + busy * each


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
    "levels": "treatment levels",
    "policies": "policy density columns",
    "cells": "causes by horizons",
    "n_horizons": "horizons",
    "jobs": "workers",
    "n_draws": "draws",
    "n_derivative_draws": "derivative draws",
    "labels": "classes beyond the reference of a simulated model",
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
        "The prediction counts the arrays the estimator holds, calibrated mostly with GLM "
        "learners; a learner's own working memory beyond its design and predictions is not "
        "counted, nor are the learners keep_learners=True keeps. Over the calibration fits of at "
        f"least 64 MiB it exceeded the measured peak by up to "
        f"{BASELINE_FACTOR:g} times.{extrapolated}"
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

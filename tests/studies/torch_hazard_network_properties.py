"""Repeated-sampling properties of cross-fitted hazard ``LTMLE`` with the hazard network (S-b).

**Status: declared, not run** (:mod:`tests.studies.torch_hazard_network`). Every number below is
fixed before any run, and ``tests/unit/test_torch_hazard_network_design.py`` recomputes each one
that a rule produces.

Every cell fits n = 2,000 (:data:`CALIBRATION_N`) on the law of
:mod:`tests.studies._torch_hazard_network_law`. Each fit reports the six targets of
:data:`~tests.studies._torch_hazard_network_law.TARGETS` (the cause-1 risk under each arm and
their difference at ``t = 2`` and ``t = 4``), so each draw writes one row per target and arm.

``interval_calibration``
    ``<target>__network`` (gated, role ``positive``), for each of the six targets: the
    ``network`` arm, ``HazardNetwork()`` for the hazards and ``TorchMLPClassifier()`` for the
    treatment and the censoring, at their defaults. Its 99% SE-ratio interval must lie inside
    0.93 to 1.07 and its exact 99% coverage interval inside 0.92 to 0.98.
    ``<target>__shrunken_se_control`` and ``<target>__noise_control``: the two derived
    controls of :func:`~tests.studies.evidence.property_verdicts.calibration_controls` on the
    ``network`` rows, the SE times 0.70 and noise of one efficiency-bound unit; each must leave
    the band below. They check the instrument, not the learner.
    ``<target>__super_learner`` (reported, role ``diagnostic``): the plan's comparison arm S,
    the shipped hazard fit with the default Super Learner in every slot, on the first
    :data:`SUPER_LEARNER_REPLICATES` draws of the ``network`` arm's stream. Its intervals are
    published and no verdict reads them.
    ``<target>__oracle`` (precondition, role ``diagnostic``): the ``oracle`` arm (logistic
    learners on the law's own basis terms, both mechanisms correctly specified) on its own
    sample, fold and draw streams, :data:`ORACLE_REPLICATES` draws. It is the precondition of
    every ``network`` reading (plan 5.2), not a gated cell: the gates read no verdict from it
    and the sizing does not count it. :func:`oracle_precondition` reads each oracle row by the
    same band rule, and :func:`red_cell_readings` reads it before any ``network`` row.

``main_terms_control`` (gated where predicted)
    ``<target>__main_terms``: the ``main_terms`` arm on the same draws, folds and seeds as the
    ``network`` cells. The plan's common control rule gates a target when the predicted limit
    bias of the main-terms fit is at least :data:`CONTROL_GATE_SD` SDs at n = 2,000; such a cell
    has the role ``control`` and passes when the upper limit of its exact 99% coverage interval
    is below :data:`CONTROL_COVERAGE_CEILING`. A target below the threshold carries the role
    ``diagnostic`` and is reported. The design test computes every limit bias from a fit at
    n = 200,000 and gates :data:`GATED_CONTROLS`.

**Seeds.** A ``learners`` draw (the ``network``, ``main_terms`` and ``super_learner`` arms) of
replicate ``r`` draws its sample from ``stream_seed(record, "property_sample", "learners", r)``,
its folds from ``stream_seed(record, "fold_partition", "learners", r)`` and each network's
``random_state`` from ``stream_seed(record, "learner_seed", "learners", slot, r)``. An
``oracle`` draw uses the label ``"oracle"`` in place of ``"learners"``, so its samples are its
own.

**Red-cell reading (declared before the run).** The six oracle rows are read first
(:func:`oracle_precondition`). A red oracle row says the law, a truth or the harness is wrong:
every ``network`` row is then unreadable, whatever its colour, and the study goes to diagnosis;
the oracle by itself fails no gate. With every oracle row green, a red ``<target>__network`` row
is a finite-sample red only when (i) the 99% interval of its SE ratio contains 1, (ii) its
coverage interval contains 0.95, and (iii) the diagnosis finds no defect: the oracle on fresh
seeds, then the networks' out-of-fold error against the true hazards, ``g0`` and the censoring
on the same draws. It then registers a learner-named shortfall row for the measured
configuration and an owner in the roadmap's Red-cell owners table (plan Q2). Any other red
``network`` row is a defect suspect and the row does not merge. A red derived control or
main-terms control is a design or harness defect: diagnose, fix and redeclare. The Super Learner
rows have no reading. :func:`red_cell_readings` applies the oracle precondition and the first
two clauses to a summary, so the reading is code, not prose. The primary of
:mod:`tests.studies.torch_hazard_network` is read after the oracle, and a red primary is a
defect suspect (:func:`primary_reading`).

**Status of the sizing: held.** The pilot, at the current defaults of both learners, leaves
four of the six ``network`` cells below the plug-in floor (:data:`PLUG_IN_DEPARTURES`), so this
declaration is held, not queued.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any, Final

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _torch_hazard_network_law as law
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import (
    REPLICATE_COLUMNS,
    payload_cell,
    payload_replicate,
    replicate_row,
)
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    calibration_controls,
    calibration_derived,
    calibration_verdicts,
    coverage_limit_rule,
    coverage_limit_verdicts,
    finish,
)
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed
from tests.studies.torch_hazard_network import (
    CONTROL_FAMILY,
    EFFICIENCY_BOUNDS,
    MAIN_TERMS,
    NETWORK,
    ORACLE,
    PROPERTY_CELLS,
    STUDY,
    SUPER_LEARNER,
    learner_seeds,
)

#: The size of every property draw.
CALIBRATION_N = law.N

#: The replications of the ``learners`` draw stream (``test_the_property_replicates_follow_the_
#: rule``). On the pilot (:mod:`tests.studies.torch_hazard_network_pilot`, 400 draws at the
#: current defaults) the arm-pooled predictive rule of ``guide/studies.md`` "Sizing" cannot
#: size the six ``network`` cells at any count up to 50,000: the spread bound of their ratios
#: is 0.035 and the predictive SD 0.041, more than half the band's half-width, and the family
#: pass probability is 0.20 at the cap. The guide's fallback sizes at target: 2,800 is the smallest multiple of 400 at
#: which the family passes with probability 0.95 at an SE ratio of 1 and no bias.
PROPERTY_REPLICATES = 2_800

#: The ``oracle`` stream's replications (``test_the_oracle_replicates_follow_the_rule``): the
#: smallest multiple of 400 at which the precondition holds on all six targets with probability
#: at least 0.995, half the failure bound, at the oracle pilot's SE ratios and standardized
#: biases (2,000 draws): 0.997 at 6,400, against 0.995 at 6,000 (just below) and 0.69 at the
#: 2,800 of the ``learners`` stream. A red oracle makes every ``network`` row unreadable with no
#: finite-sample exit, so the count holds that state's designed chance to 0.003 rather than
#: adding a branch. The oracle rows are diagnostic and outside the gated family, so this count
#: buys only the readability of the ``network`` rows; an oracle fit costs about 2.8 CPU-s, so
#: the 3,600 draws past 2,800 add about 2.8 CPU-h.
ORACLE_REPLICATES = 6_400

#: The ``learners`` draws that also fit the Super Learner comparison: the first this many. A
#: reported arm sized for its cost (about 353 CPU seconds a fit on one thread), not for a verdict.
SUPER_LEARNER_REPLICATES = 400

#: The gated cells whose plug-in pass probability at :data:`PROPERTY_REPLICATES`, at their pilot
#: SE ratio and standardized bias, is below the guide's 0.90
#: (``test_the_plug_in_departures_are_declared``): four of six. The pilot ran at the current
#: defaults of both learners (``HazardNetwork``: four SiLU layers of 64, ``lr=1e-3``,
#: ``patience=20``; ``TorchMLPClassifier``: two SiLU layers of 64, ``lr=3e-3``,
#: ``patience=40``). Its ``network`` arm now carries a bias of +0.09 to +0.17 of its SD on the
#: four targets that read ``arm1`` (1.9 to 3.5 of its own SEs from zero; at the earlier
#: defaults it was +0.45 to +0.61), so the bias no longer moves a pass probability; what holds
#: these cells below the floor is an SE ratio above 1: ``risk1_t2`` 1.069 +- 0.037 (pass
#: probability 0.006), ``risk1_t4`` 1.084 +- 0.041 (0.000), ``risk0_t2`` 1.044 +- 0.038 (0.23)
#: and ``rd_t2`` 1.039 +- 0.036 (0.38), with pilot coverage 0.96 to 0.97. ``risk0_t4`` (1.004)
#: and ``rd_t4`` (1.009) pass with probability 0.99 and 0.97. **The declaration is held, not
#: queued, while this is not empty**: the pilot shows a gated cell outside its band, and the
#: design waits on a decision recorded in the X94 row.
PLUG_IN_DEPARTURES: tuple[str, ...] = (
    "risk1_t2__network",
    "risk0_t2__network",
    "rd_t2__network",
    "risk1_t4__network",
)

#: The shrunken-SE control's factor.
SHRUNKEN_SE_FACTOR = 0.70

#: The two-sided normal quantile the derived controls rebuild their intervals with.
CRITICAL = 1.959963984540054

#: The common control rule of the plan: gate a main-terms target whose predicted limit bias is
#: at least this many SDs at n = 2,000, on the upper coverage limit below the ceiling.
CONTROL_GATE_SD = 2.5
CONTROL_COVERAGE_CEILING = 0.85

#: The main-terms targets the design test predicts at or above :data:`CONTROL_GATE_SD`.
GATED_CONTROLS = ("risk1_t2", "rd_t2", "risk1_t4", "rd_t4")

#: The gated calibration positive.
POSITIVES = (NETWORK,)

#: The draw groups: the learner arms share a draw, the oracle has its own.
GROUPS: dict[str, tuple[law.Arm, ...]] = {
    "learners": ("network", "main_terms", "super_learner"),
    "oracle": ("oracle",),
}

#: The replications of each draw group.
GROUP_REPLICATES: Mapping[str, int] = {
    "learners": PROPERTY_REPLICATES,
    "oracle": ORACLE_REPLICATES,
}

#: The calibration labels the derived controls come from: the six targets.
CALIBRATION_LABELS = tuple(law.TARGETS)

#: The ``network`` positives to the controls derived from their rows.
DERIVED_CELLS = calibration_derived(CALIBRATION_LABELS, positive_suffix=NETWORK)

FAILURE_BOUND = 0.01
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

#: The smoke of the declaration: CPU seconds per fit of each arm, measured on one thread
#: (``cleverly.learners`` thread limit 1, every BLAS variable 1) at n = 2,000 by :func:`smoke`,
#: three replicates per group (seeds 50,000 to 50,002 of every stream, outside the declared
#: range), by ``time.process_time``, on the ``src/`` of commit 3e2046010, at the current
#: defaults of both learners (``HazardNetwork``: four SiLU layers of 64; ``TorchMLPClassifier``:
#: two SiLU layers of 64 at ``lr=3e-3`` and ``patience=40``). :func:`smoke_gate` passed. The
#: largest fit took 22.4 s (``network``), 2.5 s (``main_terms``), 363 s (``super_learner``) and
#: 3.7 s (``oracle``). The pilot's 400 ``network`` fits averaged 21.2 s (16.9 s at the earlier
#: defaults) and its 2,000 ``oracle`` fits 2.5 s.
SMOKE_REPLICATES = 3
SMOKE_START = 50_000
SMOKE_SECONDS: Mapping[str, float] = {
    "network": 22.06,
    "main_terms": 2.31,
    "super_learner": 353.28,
    "oracle": 2.85,
}

_Key = tuple[tuple[str, str, int, int, int, int, int, str]]


def control_role(target: str) -> str:
    """``control`` for a gated main-terms target, ``diagnostic`` for a reported one."""
    return "control" if target in GATED_CONTROLS else DIAGNOSTIC_ROLE


def _draw(key: _Key) -> pd.DataFrame:
    _, _, _, n, _, sample_seed, _, _ = key[0]
    return law.draw(n, sample_seed)


def _fits_super_learner(replicate: int) -> bool:
    return replicate < SUPER_LEARNER_REPLICATES


def _cells_of(key: _Key) -> list[str]:
    family, _, replicate, _, _, _, _, group = key[0]
    if group == "oracle":
        return [f"{family}/{target}__{ORACLE}" for target in law.TARGETS]
    out: list[str] = []
    for target in law.TARGETS:
        name = f"{family}/{target}__{NETWORK}"
        out += [name, *DERIVED_CELLS.get(name, ())]
        out.append(f"{CONTROL_FAMILY}/{target}__{MAIN_TERMS}")
        if _fits_super_learner(replicate):
            out.append(f"{family}/{target}__{SUPER_LEARNER}")
    return out


def _row(
    family: str,
    cell: str,
    role: str,
    where: tuple[int, int, int],
    target: str,
    estimate: Any,
) -> dict[str, Any]:
    replicate, n, requested = where
    return replicate_row(
        property_name=family,
        cell=cell,
        role=role,
        replicate=replicate,
        n=n,
        requested=requested,
        truth=law.truths()[target],
        estimate=estimate,
        alpha=STUDY.margins.alpha,
    )


def _replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    family, _, replicate, n, requested, _, fold_seed, group = key[0]
    where = (replicate, n, requested)
    if group == "oracle":
        fitted = law.estimates(law.fit(frame, "oracle", fold_seed))
        return [
            _row(family, f"{target}__{ORACLE}", DIAGNOSTIC_ROLE, where, target, estimate)
            for target, estimate in fitted.items()
        ]
    if group != "learners":
        raise ValueError(f"unknown draw group {group!r}")
    seeds = learner_seeds(STUDY, "learners", replicate)
    network = law.estimates(law.fit(frame, "network", fold_seed, seeds))
    main = law.estimates(law.fit(frame, "main_terms", fold_seed))
    rows: list[dict[str, Any]] = []
    for target in law.TARGETS:
        rows.append(
            _row(family, f"{target}__{NETWORK}", "positive", where, target, network[target])
        )
        rows.append(
            _row(
                CONTROL_FAMILY,
                f"{target}__{MAIN_TERMS}",
                control_role(target),
                where,
                target,
                main[target],
            )
        )
    if _fits_super_learner(replicate):
        compared = law.estimates(law.fit(frame, "super_learner", fold_seed))
        reported = (replicate, n, SUPER_LEARNER_REPLICATES)
        rows += [
            _row(family, f"{t}__{SUPER_LEARNER}", DIAGNOSTIC_ROLE, reported, t, compared[t])
            for t in law.TARGETS
        ]
    return rows


def _payloads(record: StudyRecord, cap: int | None, start: int = 0) -> list[_Key]:
    out: list[_Key] = []
    for group, arms in GROUPS.items():
        declared = GROUP_REPLICATES[group]
        replicates = declared if cap is None else min(cap, declared)
        for replicate in range(start, start + replicates):
            out.append(
                (
                    (
                        "interval_calibration",
                        f"{group}__{arms[0]}",
                        replicate,
                        CALIBRATION_N,
                        declared,
                        stream_seed(record, "property_sample", group, replicate),
                        stream_seed(record, "fold_partition", group, replicate),
                        group,
                    ),
                )
            )
    return out


def generate_property_rows(
    *, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY, cap: int | None = None
) -> pd.DataFrame:
    """Fit every property replication and return one row per cell and replication."""
    outcomes = fit_properties(
        _payloads(record, cap),
        _replication,
        cells_of=_cells_of,
        cell_of=payload_cell,
        replicate_of=payload_replicate,
        n_jobs=n_jobs,
        draw=_draw,
        derived=DERIVED_CELLS,
    )
    rows = pd.DataFrame([row for records in outcomes for row in records])
    controls = calibration_controls(
        rows,
        record,
        labels=CALIBRATION_LABELS,
        efficiency_bounds=EFFICIENCY_BOUNDS,
        calibration_n=CALIBRATION_N,
        shrunken_se_factor=SHRUNKEN_SE_FACTOR,
        critical=CRITICAL,
        positive_suffix=NETWORK,
    )
    rows = pd.concat([rows, controls], ignore_index=True)
    for family, declared in PROPERTY_CELLS.items():
        cells = set(rows.loc[rows["property"] == family, "cell"])
        if cells != set(declared):
            raise RuntimeError(f"{family} cells {sorted(cells ^ set(declared))} differ")
    return rows.loc[:, list(REPLICATE_COLUMNS)]


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The verdict of each cell; the study has one size, so no rate rows."""
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    calibration_verdicts(summary, margins=STUDY.margins, positive_suffix=POSITIVES)
    coverage_limit_verdicts(summary, family=CONTROL_FAMILY, ceiling=CONTROL_COVERAGE_CEILING)
    return finish(summary, rates)


#: The declared rules of the failure accounting.
PROPERTY_RULES = (
    property_verdicts.calibration_rule(efficiency_band=None),
    coverage_limit_rule(CONTROL_FAMILY, floor=None, ceiling=CONTROL_COVERAGE_CEILING),
)


def oracle_precondition(summary: pd.DataFrame) -> dict[str, bool]:
    """Whether each target's ``oracle`` row of a summary is green under the calibration band rule.

    The rows carry the role ``diagnostic``, so :func:`summarize_properties` writes no verdict
    for them; this reads their intervals against the same band as a ``network`` row: the 99%
    SE-ratio interval inside ``margins.calibration_se_ratio`` and the exact 99% coverage
    interval inside ``margins.calibration_coverage``.
    """
    low, high = STUDY.margins.calibration_se_ratio
    floor, ceiling = STUDY.margins.calibration_coverage
    out: dict[str, bool] = {}
    for target in law.TARGETS:
        cell = f"{target}__{ORACLE}"
        rows = summary.loc[summary["cell"] == cell]
        if len(rows) != 1:
            raise ValueError(f"the summary has {len(rows)} rows of {cell!r}, not one")
        row = rows.iloc[0]
        if str(row["role"]) != DIAGNOSTIC_ROLE:
            raise ValueError(f"{cell!r} carries the role {row['role']!r}, not the precondition's")
        out[target] = bool(
            low <= float(row["se_ratio_ci_lower"])
            and float(row["se_ratio_ci_upper"]) <= high
            and floor <= float(row["coverage_ci_lower"])
            and float(row["coverage_ci_upper"]) <= ceiling
        )
    return out


def network_reading(row: pd.Series) -> str:
    """The reading of one ``network`` calibration row once the oracle precondition holds.

    ``"green"`` for a passed row. For a red row, ``"finite-sample candidate"`` when the SE-ratio
    interval contains 1 and the coverage interval contains 0.95, which then still needs the
    oracle-on-fresh-seeds and nuisance-error diagnosis; otherwise ``"defect suspect"``.
    """
    if not str(row["cell"]).endswith(f"__{NETWORK}"):
        raise ValueError(f"the red-cell reading applies to the network rows, not {row['cell']!r}")
    if bool(row["passed"]):
        return "green"
    ratio = float(row["se_ratio_ci_lower"]) <= 1.0 <= float(row["se_ratio_ci_upper"])
    nominal = 1.0 - STUDY.margins.alpha
    coverage = float(row["coverage_ci_lower"]) <= nominal <= float(row["coverage_ci_upper"])
    return "finite-sample candidate" if ratio and coverage else "defect suspect"


#: The reading of every ``network`` row when an oracle row is red.
UNREADABLE: Final = "unreadable: oracle red, diagnose"


def red_cell_readings(summary: pd.DataFrame) -> dict[str, str]:
    """The declared reading of each ``network`` calibration row of a summary, oracle first.

    A red oracle row on any target makes every ``network`` row :data:`UNREADABLE`; otherwise
    each row reads :func:`network_reading`.
    """
    ready = all(oracle_precondition(summary).values())
    out: dict[str, str] = {}
    for target in law.TARGETS:
        cell = f"{target}__{NETWORK}"
        row = summary.loc[summary["cell"] == cell].iloc[0]
        out[cell] = network_reading(row) if ready else UNREADABLE
    return out


def primary_reading(passed: bool, precondition: Mapping[str, bool]) -> str:
    """The declared reading of the primary row (``rd_t4`` of the ``network`` arm).

    The primary is a ``network`` fit, so it is read after the oracle precondition: with a red
    oracle row it is :data:`UNREADABLE`. Otherwise a passed primary reads ``"green"`` and a red
    one, on any of its clauses (bias equivalence, coverage floor, SE sanity), reads
    ``"defect suspect"`` and goes to diagnosis under ``guide/studies.md`` "Red cells": the
    plan's finite-sample reading covers calibration rows only. The design test computes the
    primary's designed chance of a red at the pilot's bias.
    """
    if not all(precondition.values()):
        return UNREADABLE
    return "green" if passed else "defect suspect"


# ------------------------------------------------------------------------------------ the smoke


def smoke(
    replicates: int, *, start: int = SMOKE_START, record: StudyRecord = STUDY
) -> pd.DataFrame:
    """Fit ``replicates`` draws of every group in this process, timing each arm.

    The declaration's smoke: it runs the declared worker's fits one by one on seeds
    ``start .. start + replicates - 1`` of every stream, which a declared run that starts at 0
    never reads while ``start`` is at least every count of :data:`GROUP_REPLICATES`. Every arm of a group
    is fitted on every smoke draw, the Super Learner included. Each row carries the arm, the
    replicate, the CPU seconds of the fit, and per target the estimate, the SE and whether the
    interval covers the truth. :func:`smoke_gate` reads it.
    """
    from cleverly.learners import get_thread_limit

    if get_thread_limit() != 1:
        raise RuntimeError("the smoke times one thread; set cleverly's thread limit to 1")
    truths = law.truths()
    out: list[dict[str, Any]] = []
    for key in _payloads(record, replicates, start):
        _, _, replicate, _, _, _, fold_seed, group = key[0]
        frame = _draw(key)
        for arm in GROUPS[group]:
            seeds = learner_seeds(record, "learners", replicate) if arm == NETWORK else None
            began = time.process_time()
            fitted = law.estimates(law.fit(frame, arm, fold_seed, seeds))
            seconds = time.process_time() - began
            for target, estimate in fitted.items():
                low, high = estimate.ci
                out.append(
                    {
                        "arm": arm,
                        "target": target,
                        "replicate": replicate,
                        "cpu_seconds": seconds,
                        "estimate": float(estimate.psi),
                        "std_error": float(estimate.std_error),
                        "covered": int(low <= truths[target] <= high),
                    }
                )
    return pd.DataFrame(out)


def smoke_gate(rows: pd.DataFrame, replicates: int) -> list[str]:
    """The declared smoke gate: every arm fitted ``replicates`` finite draws of every target.

    Returns the list of failures, empty when the smoke passes.
    """
    failures = []
    for arm in law.ARMS:
        for target in law.TARGETS:
            group = rows.loc[(rows["arm"] == arm) & (rows["target"] == target)]
            if len(group) != replicates:
                failures.append(f"{arm}/{target}: {len(group)} of {replicates} fits")
                continue
            values = group[["estimate", "std_error", "cpu_seconds"]].to_numpy(float)
            if not np.all(np.isfinite(values)) or np.any(group["std_error"] <= 0):
                failures.append(f"{arm}/{target}: a non-finite estimate or SE")
    return failures


def projected_cpu_hours(seconds: Mapping[str, float]) -> float:
    """The CPU-hours of the property phase at the declared replications, from the smoke."""
    total = (
        (seconds[NETWORK] + seconds[MAIN_TERMS]) * PROPERTY_REPLICATES
        + seconds[SUPER_LEARNER] * SUPER_LEARNER_REPLICATES
        + seconds[ORACLE] * ORACLE_REPLICATES
    )
    return total / 3_600.0


__all__ = [
    "DERIVED_CELLS",
    "FAILURE_BOUND",
    "PROPERTY_WITNESS",
    "generate_property_rows",
    "summarize_properties",
]

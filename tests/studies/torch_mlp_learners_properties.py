"""Repeated-sampling properties of cross-fitted ``TMLE`` with the PyTorch perceptrons (S-a).

**Status: declared, not run** (:mod:`tests.studies.torch_mlp_learners`). Every number below is
fixed before any run, and ``tests/unit/test_torch_mlp_learners_design.py`` recomputes each one
that a rule produces.

Every cell fits n = 2,000 (:data:`CALIBRATION_N`) on the law of
:mod:`tests.studies._torch_mlp_law`, :data:`PROPERTY_REPLICATES` replications per draw stream.

``interval_calibration`` (gated)
    ``<law>__mlp``, for ``<law>`` in ``complete`` and ``missing``: the ``mlp`` arm, every
    nuisance a perceptron at its defaults. Its 99% SE-ratio interval must lie inside
    0.93 to 1.07 and its exact 99% coverage interval inside 0.92 to 0.98.
    ``<law>__shrunken_se_control`` and ``<law>__noise_control``: the two derived controls of
    :func:`~tests.studies.evidence.property_verdicts.calibration_controls` on the ``mlp`` rows,
    the SE times 0.70 and noise of one efficiency-bound unit; each must leave the band below.
    They check the instrument, not the learner.
    ``<law>__oracle``: the ``oracle`` arm (correctly specified parametric learners on the law's
    own basis terms) on its own sample, fold and draw streams, under the same band rule. It
    gates because it is the precondition of every ``mlp`` reading: a red oracle says the law,
    the truth or the harness is wrong, and no ``mlp`` row is read until it is diagnosed.

``main_terms_control`` (gated where predicted)
    ``<law>__main_terms``: the ``main_terms`` arm on the same draws, folds and seeds as
    ``<law>__mlp``. The common control rule of the plan gates a target when the predicted
    limit bias of the main-terms fit is at least :data:`CONTROL_GATE_SD` SDs at n = 2,000; such
    a cell has the role ``control`` and passes when the upper limit of its exact 99% coverage
    interval is below :data:`CONTROL_COVERAGE_CEILING`
    (:func:`~tests.studies.evidence.property_verdicts.coverage_limit_verdicts`). A target below
    the threshold would carry the role ``diagnostic`` and be reported. The design test computes
    both biases from a fit at n = 1,000,000 (about +4.6 SD on each law), so both are gated
    (:data:`GATED_CONTROLS`). The control shows that the calibration instrument sees a
    misspecified learner on this law, so a green ``mlp`` row is not a property of the law alone.

**Seeds.** A ``learners`` draw (the ``mlp`` and ``main_terms`` arms) of law ``L`` and
replicate ``r`` draws its sample from ``stream_seed(record, "property_sample", L, "learners",
r)``, its folds from ``stream_seed(record, "fold_partition", L, "learners", r)`` and each
network's ``random_state`` from ``stream_seed(record, "learner_seed", L, slot, r)``. An
``oracle`` draw uses the label ``"oracle"`` in place of ``"learners"``, so its samples are its
own.

**Red-cell reading (declared before the run).** A red ``<law>__mlp`` row is a finite-sample
red only when (i) the 99% interval of its SE ratio contains 1, (ii) its coverage interval
contains 0.95, and (iii) the diagnosis finds no defect: first the oracle cell of the same law,
which must be green on its own seeds, then the networks' out-of-fold L2 error against ``Q0``
and ``g0`` on the same draws. It then registers a learner-named shortfall row for the measured
configuration and an owner in the roadmap's Red-cell owners table. Any other red ``mlp`` row is
a defect suspect and the row does not merge. A red oracle, derived control or main-terms
control is a design or harness defect: diagnose, fix and redeclare. :func:`red_cell_reading`
applies the first two clauses to a summary row, so the reading is code, not prose.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any, Final

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _torch_mlp_law as law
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
from tests.studies.torch_mlp_learners import (
    CONTROL_FAMILY,
    EFFICIENCY_BOUNDS,
    PROPERTY_CELLS,
    STUDY,
    learner_seeds,
)

#: The size of every property draw.
CALIBRATION_N = law.N

#: The replications of every draw stream: the arm-pooled rule at target over the gated family
#: (``test_the_property_replicates_follow_the_arm_pooled_rule``).
PROPERTY_REPLICATES = 2_800

#: The shrunken-SE control's factor.
SHRUNKEN_SE_FACTOR = 0.70

#: The two-sided normal quantile the derived controls rebuild their intervals with.
CRITICAL = 1.959963984540054

#: The common control rule of the plan: gate a main-terms target whose predicted limit bias is
#: at least this many SDs at n = 2,000, on the upper coverage limit below the ceiling.
CONTROL_GATE_SD = 2.5
CONTROL_COVERAGE_CEILING = 0.85

#: The main-terms targets the design test predicts at or above :data:`CONTROL_GATE_SD`.
GATED_CONTROLS = ("complete", "missing")

#: The positive suffixes of the calibration family.
MLP: Final = "mlp"
ORACLE: Final = "oracle"
MAIN_TERMS: Final = "main_terms"
POSITIVES = (MLP, ORACLE)

#: The draw groups: the learner arms share a draw, the oracle has its own.
GROUPS: dict[str, tuple[law.Arm, ...]] = {"learners": ("mlp", "main_terms"), "oracle": ("oracle",)}

#: The calibration labels the derived controls come from.
CALIBRATION_LABELS = law.LAWS

#: The ``mlp`` positives to the controls derived from their rows.
DERIVED_CELLS = calibration_derived(CALIBRATION_LABELS, positive_suffix=MLP)

FAILURE_BOUND = 0.01
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

#: The smoke of the declaration: seconds per replicate of each draw group and law, measured on
#: one thread (``cleverly.learners`` thread limit 1, every BLAS variable 1) at n = 2,000 by
#: :func:`smoke`, three replicates per group (seeds 2,800 to 2,802 of every stream, outside the
#: declared range), CPU seconds by ``time.process_time``. A ``learners`` replicate fits both
#: the ``mlp`` and the ``main_terms`` arm, each timed alone. The largest ``mlp`` fit took 8.7 s
#: on the complete law and 9.7 s on the missing law. :func:`smoke_gate` passed.
SMOKE_REPLICATES = 3
SMOKE_SECONDS: Mapping[str, Mapping[str, float]] = {
    "complete": {"mlp": 6.60, "main_terms": 0.04, "oracle": 0.04},
    "missing": {"mlp": 8.44, "main_terms": 0.05, "oracle": 0.06},
}

_Key = tuple[tuple[str, str, int, int, int, int, int, Any, str]]


def control_role(target: str) -> str:
    """``control`` for a gated main-terms target, ``diagnostic`` for a reported one."""
    return "control" if target in GATED_CONTROLS else DIAGNOSTIC_ROLE


def _draw(key: _Key) -> pd.DataFrame:
    _, _, _, n, _, sample_seed, _, target, _ = key[0]
    return law.draw(target, n, sample_seed)


def _cells_of(key: _Key) -> list[str]:
    family, label, _, _, _, _, _, target, group = key[0]
    if group == "oracle":
        return [f"{family}/{label}"]
    name = f"{family}/{label}"
    return [name, f"{CONTROL_FAMILY}/{target}__{MAIN_TERMS}", *DERIVED_CELLS.get(name, ())]


def _row(
    family: str, cell: str, role: str, where: tuple[int, int, int], estimate: Any
) -> dict[str, Any]:
    replicate, n, requested = where
    return replicate_row(
        property_name=family,
        cell=cell,
        role=role,
        replicate=replicate,
        n=n,
        requested=requested,
        truth=law.TRUTH,
        estimate=estimate,
        alpha=STUDY.margins.alpha,
    )


def _replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    family, label, replicate, n, requested, _, fold_seed, target, group = key[0]
    where = (replicate, n, requested)
    if group == "oracle":
        result = law.fit(frame, "oracle", target, fold_seed)
        return [_row(family, label, "positive", where, result[law.ESTIMAND])]
    if group != "learners":
        raise ValueError(f"unknown draw group {group!r}")
    seeds = learner_seeds(STUDY, target, replicate)
    mlp = law.fit(frame, "mlp", target, fold_seed, seeds)
    main = law.fit(frame, "main_terms", target, fold_seed)
    return [
        _row(family, label, "positive", where, mlp[law.ESTIMAND]),
        _row(
            CONTROL_FAMILY,
            f"{target}__{MAIN_TERMS}",
            control_role(target),
            where,
            main[law.ESTIMAND],
        ),
    ]


def _payloads(record: StudyRecord, cap: int | None, start: int = 0) -> list[_Key]:
    replicates = PROPERTY_REPLICATES if cap is None else min(cap, PROPERTY_REPLICATES)
    out: list[_Key] = []
    for group, arms in GROUPS.items():
        for target in law.LAWS:
            label = f"{target}__{arms[0]}"
            for replicate in range(start, start + replicates):
                out.append(
                    (
                        (
                            "interval_calibration",
                            label,
                            replicate,
                            CALIBRATION_N,
                            PROPERTY_REPLICATES,
                            stream_seed(record, "property_sample", target, group, replicate),
                            stream_seed(record, "fold_partition", target, group, replicate),
                            target,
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
        positive_suffix=MLP,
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


def red_cell_reading(row: pd.Series) -> str:
    """The declared reading of a red ``mlp`` calibration row of a summary.

    ``"finite-sample candidate"`` when the SE-ratio interval contains 1 and the coverage
    interval contains 0.95, which then still needs the oracle and L2 diagnosis; otherwise
    ``"defect suspect"``. A green row reads ``"green"``.
    """
    if not str(row["cell"]).endswith(f"__{MLP}"):
        raise ValueError(f"the red-cell reading applies to the mlp rows, not {row['cell']!r}")
    if bool(row["passed"]):
        return "green"
    ratio = float(row["se_ratio_ci_lower"]) <= 1.0 <= float(row["se_ratio_ci_upper"])
    nominal = 1.0 - STUDY.margins.alpha
    coverage = float(row["coverage_ci_lower"]) <= nominal <= float(row["coverage_ci_upper"])
    return "finite-sample candidate" if ratio and coverage else "defect suspect"


# ------------------------------------------------------------------------------------ the smoke


def smoke(replicates: int, *, start: int = 0, record: StudyRecord = STUDY) -> pd.DataFrame:
    """Fit ``replicates`` draws of every group and law in this process, timing each arm.

    The declaration's smoke: it runs the declared worker's fits one by one on seeds
    ``start .. start + replicates - 1`` of every stream, so it shares no seed with a declared
    run that starts at 0 only if ``start`` is at least :data:`PROPERTY_REPLICATES`. Each row
    carries the arm, the law, the seconds of the fit, the estimate, the SE and whether the
    interval covers the truth. :func:`smoke_gate` reads it.
    """
    from cleverly.learners import get_thread_limit

    if get_thread_limit() != 1:
        raise RuntimeError("the smoke times one thread; set cleverly's thread limit to 1")
    out: list[dict[str, Any]] = []
    for key in _payloads(record, replicates, start):
        _, _, replicate, _, _, _, fold_seed, target, group = key[0]
        frame = _draw(key)
        arms = GROUPS[group]
        for arm in arms:
            seeds = learner_seeds(record, target, replicate) if arm == MLP else None
            began = time.process_time()
            estimate = law.fit(frame, arm, target, fold_seed, seeds)[law.ESTIMAND]
            seconds = time.process_time() - began
            low, high = estimate.ci
            out.append(
                {
                    "law": target,
                    "arm": arm,
                    "replicate": replicate,
                    "cpu_seconds": seconds,
                    "estimate": float(estimate.psi),
                    "std_error": float(estimate.std_error),
                    "covered": int(low <= law.TRUTH <= high),
                }
            )
    return pd.DataFrame(out)


def smoke_gate(rows: pd.DataFrame, replicates: int) -> list[str]:
    """The declared smoke gate: every arm of every law fitted ``replicates`` finite draws.

    Returns the list of failures, empty when the smoke passes.
    """
    failures = []
    for target in law.LAWS:
        for arm in law.ARMS:
            group = rows.loc[(rows["law"] == target) & (rows["arm"] == arm)]
            if len(group) != replicates:
                failures.append(f"{target}/{arm}: {len(group)} of {replicates} fits")
                continue
            values = group[["estimate", "std_error", "cpu_seconds"]].to_numpy(float)
            if not np.all(np.isfinite(values)) or np.any(group["std_error"] <= 0):
                failures.append(f"{target}/{arm}: a non-finite estimate or SE")
    return failures


def projected_cpu_hours(seconds: Mapping[str, Mapping[str, float]], replicates: int) -> float:
    """The CPU-hours of the property phase at ``replicates`` per stream, from the smoke rates."""
    per_stream = sum(
        seconds[target][MLP] + seconds[target][MAIN_TERMS] + seconds[target][ORACLE]
        for target in law.LAWS
    )
    return per_stream * replicates / 3_600.0


__all__ = [
    "DERIVED_CELLS",
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "generate_property_rows",
    "summarize_properties",
]

"""Repeated-sampling properties of cross-fitted ``TMLE`` with the PyTorch perceptrons (S-a).

**Status: declared, not run; queueable after design review 3**
(:mod:`tests.studies.torch_mlp_learners`). Every number below is
fixed before any run, and ``tests/unit/test_torch_mlp_learners_design.py`` recomputes each one
that a rule produces.

Every cell fits n = 2,000 (:data:`CALIBRATION_N`) on the law of
:mod:`tests.studies._torch_mlp_law`, :data:`PROPERTY_REPLICATES` replications per ``learners``
stream and :data:`ORACLE_REPLICATES` per ``oracle`` stream.

``interval_calibration`` (gated)
    ``<law>__mlp``, for ``<law>`` in ``complete`` and ``missing``: the ``mlp`` arm, every
    nuisance a perceptron at its defaults. Its 99% SE-ratio interval must lie inside
    0.93 to 1.07 and its exact 99% coverage interval inside 0.92 to 0.98.
    ``<law>__shrunken_se_control`` and ``<law>__noise_control``: the two derived controls of
    :func:`~tests.studies.evidence.property_verdicts.calibration_controls` on the ``mlp`` rows,
    the SE times 0.70 and noise of one efficiency-bound unit; each must leave the band below.
    They check the instrument, not the learner.
    ``<law>__oracle``: the ``oracle`` arm (correctly specified parametric learners on the law's
    own basis terms) on its own sample, fold and draw streams. It is the precondition of
    every ``mlp`` reading (plan 5.1), not a gated cell: its rows carry the role
    ``diagnostic``, so the gates read no verdict from them and the sizing does not count
    them. :func:`oracle_precondition` reads each oracle row by the same band rule, and
    :func:`red_cell_readings` reads it before any ``mlp`` row: a red oracle makes every
    ``mlp`` row unreadable and sends the study to diagnosis. That state has no finite-sample
    exit, so :data:`ORACLE_REPLICATES` holds its designed chance to 0.003.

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

**Red-cell reading (declared before the run).** The declaration follows the reading of
``guide/studies.md`` "Red cells" as adopted on 2026-11-29, conservative reading included, and
applies it to both calibration cells of the ``mlp`` arm alike. The oracle rows are read first
(:func:`oracle_precondition`). A red oracle, on either law, says the law, the truth or the
harness is wrong: every ``mlp`` row is then unreadable, whatever its colour, and the study
goes to diagnosis; the oracle by itself fails no gate. With both oracles green, a red
``<law>__mlp`` row (either law alike) reads by its 99% SE-ratio interval ``[low, high]`` and
its exact 99% coverage interval (:func:`mlp_reading`):

- *finite-sample red* when (i) ``low <= 1 <= high``, (ii) the coverage interval's upper end is
  at or above 0.95, and (iii) the diagnosis finds no defect: the oracle on fresh seeds, then
  the networks' out-of-fold L2 error against ``Q0`` and ``g0`` on the same draws and the
  nuisance swaps of :func:`~tests.studies.torch_mlp_learners_pilot.ic_diagnostics`. It then
  registers a learner-named shortfall row for the measured configuration and an owner in the
  roadmap's Red-cell owners table. Clause (ii) is one-sided, so over-coverage alone does not
  make a row a defect suspect.
- *conservative* when ``1 < low <= 1.07`` (:data:`CONSERVATIVE_CEILING`) and the coverage
  interval's lower end is at or above 0.92 (:data:`CONSERVATIVE_COVERAGE_FLOOR`). The rule
  fails to reject only: at :data:`PROPERTY_REPLICATES` and the pilot's dispersion it reads a
  true ratio of 1.10 as conservative 75% of the time on ``missing__mlp`` and 76% on
  ``complete__mlp`` (``test_the_conservative_reading_still_sees_a_gross_or_an_anti_conservative_se``).
  So it is published as "conservative, by up to about 10%", never as calibrated: a learner-named
  conservative-SE shortfall row with the owner row X94 (:data:`CONSERVATIVE_OWNER`), and no
  green calibration row in the grid.
- *defect suspect* otherwise: a whole interval above 1.07, an interval wholly below 1 (the
  anti-conservative side keeps the full band test), a conservative interval whose coverage is
  below the floor, or a candidate interval that under-covers. The row does not merge.

The guide allows the conservative branch only when a pilot diagnosis places a departure on the
conservative side with no defect found; the diagnosis of ``missing__mlp``
(:data:`PLUG_IN_DEPARTURES`) does. A red derived control or main-terms control is a design or harness
defect: diagnose, fix and redeclare. :func:`red_cell_readings` applies the oracle precondition
and the interval clauses to a summary, so the reading is code, not prose. The primary of
:mod:`tests.studies.torch_mlp_learners` is read the same way after the oracle, and a red
primary is a defect suspect (:func:`primary_reading`).

**Status of the sizing.** The pilot, re-run at the perceptrons' current defaults (SiLU,
``lr=3e-3``, ``patience=40``), leaves ``missing__mlp`` below the plug-in floor
(:data:`PLUG_IN_DEPARTURES`) with its departure diagnosed: a conservative SE carried by the
error of the fitted nuisances, with no defect found. Under the reading above its designed
readings at :data:`PROPERTY_REPLICATES`, the pilot's ratio and its dispersion are ``green``
0.49, ``finite-sample candidate`` 0.17, ``conservative`` 0.35 and ``defect suspect`` below
1e-5; ``complete__mlp`` reads ``green`` 0.973, ``finite-sample candidate`` 0.016,
``conservative`` 0.006 and ``defect suspect`` 0.004
(``test_the_designed_readings_at_the_pilot_ratio``).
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

#: The replications of each ``learners`` stream (``test_the_property_replicates_follow_the_rule``).
#: The gated family is the two ``mlp`` cells, their derived controls and the two main-terms
#: gates; the oracle is not in it. On the pilot (:mod:`tests.studies.torch_mlp_learners_pilot`,
#: 1,600 draws per law at the current defaults) the arm-pooled predictive rule of
#: ``guide/studies.md`` "Sizing" still cannot size the family at any count up to 50,000: the
#: two ``mlp`` ratios (1.001 and 1.032, each +- 0.020) put the 80% bound of their spread at
#: 0.085, so the predictive SD (0.086) is wider than the band's half-width of 0.07. The
#: guide's fallback sizes at target, at an SE ratio of 1. The house approximation
#: (``repeated_sizing.calibration_pass``) gives each ratio a relative SD of
#: ``1 / sqrt(2 (R - 1))``, but the pilot's delta-method SEs measure the ``mlp`` ratios'
#: spread 1.091 and 1.074 times wider (the estimates' kurtosis and the SE's own spread, which
#: the harness's joint bootstrap carries). At that spread 2,800 is the smallest multiple of
#: 400 at which the family passes with probability 0.95: the designed family pass probability
#: is 0.953 (0.889 at 2,400, which the house approximation would have taken at 0.954).
PROPERTY_REPLICATES = 2_800

#: The replications of each ``oracle`` stream (``test_the_oracle_replicates_follow_the_rule``):
#: the smallest multiple of 400 at which the precondition holds on both laws with probability
#: at least 0.995, half the failure bound, at the oracle pilot's SE ratios (1.004 and 1.015,
#: 4,000 draws each) and dispersions: 0.997 at 4,800, against 0.994 at 4,400 and 0.955 at
#: 3,200. A red oracle makes every ``mlp`` row unreadable with no finite-sample exit, so the
#: count holds that state's designed chance to 0.003 rather than adding a branch. The oracle
#: rows are diagnostic and outside the gated family, so this count buys only the readability
#: of the ``mlp`` rows; an oracle fit costs about 0.05 CPU-s, so it adds 0.13 CPU-h.
ORACLE_REPLICATES = 4_800

#: The gated cells whose plug-in pass probability at :data:`PROPERTY_REPLICATES`, at their pilot
#: SE ratio, is below the guide's 0.90 (``test_the_plug_in_departures_are_declared``):
#: ``missing__mlp`` at 0.56 (ratio 1.032 +- 0.020; ``complete__mlp`` reads 0.99 at 1.001). The
#: guide's two steps are done before this declaration. The pilot has 1,600 draws per law, the
#: size to which the pilot at the earlier defaults was extended when its first 400 draws read
#: below 0.90. The ratio sits 1.6 of its SEs above 1, inside the band, and its 99% pilot
#: interval (0.982 to 1.083) contains 1, so no departure outside the band is confirmed. The
#: diagnosis on the same draws (:func:`~tests.studies.torch_mlp_learners_pilot.ic_diagnostics`,
#: all 1,600 per law) finds no defect. The influence curve rebuilt from the fit's own nuisances
#: reproduces the reported SE (ratio 1.039; per draw 0.6% above it, the targeting step, of
#: which one extreme-weight draw carries about a quarter: its missingness network predicts
#: pi0 = 0.036 where the truth is at least 0.52, a clever covariate of -550 on one observation
#: that the fluctuation absorbs, a property of the default networks and not a defect), and
#: the fitted mechanisms raise the mean inverse weight by 1.5% (6.12, against 6.03 at the
#: truth). Against the all-truth curve (0.931), replacing the outcome network by ``Q0`` closes
#: 61% of the gap (0.973), the treatment network 44% (0.992) and the missingness network 7%
#: (1.031); the swaps do not add. The reported SE is the curve's SD at nuisance fits whose
#: outcome RMSE against ``Q0`` is 0.21: a finite-sample property of the default networks at
#: n = 2,000, not of the variance formula, its weights or its truncation. The listed cells keep
#: the count of the at-target rule (``guide/studies.md`` "Sizing" sizes the family at target),
#: and this diagnosis is the one the guide requires before a declaration may give its
#: calibration cells the conservative reading (:func:`mlp_reading`). Under it the designed
#: readings at this ratio and the pilot's dispersion
#: (``test_the_designed_readings_at_the_pilot_ratio``) are ``green`` 0.49,
#: ``finite-sample candidate`` 0.17, ``conservative`` 0.35 and ``defect suspect`` below 1e-5.
#: The pilot is not extended further: the conservative reading routes every outcome in the
#: pilot's 99% range of the ratio (``defect suspect`` is 0.04 even at its upper end, 1.083),
#: so a longer pilot, about 4,000 draws per law to confirm a 0.032 departure, would change no
#: declared decision.
PLUG_IN_DEPARTURES = ("missing__mlp",)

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

#: The arm suffixes. The gated calibration positive is ``mlp`` alone; the ``oracle`` rows are
#: the precondition, with the role ``diagnostic``.
MLP: Final = "mlp"
ORACLE: Final = "oracle"
MAIN_TERMS: Final = "main_terms"
POSITIVES = (MLP,)

#: The draw groups: the learner arms share a draw, the oracle has its own.
GROUPS: dict[str, tuple[law.Arm, ...]] = {"learners": ("mlp", "main_terms"), "oracle": ("oracle",)}

#: The replications of each draw group.
GROUP_REPLICATES: Mapping[str, int] = {
    "learners": PROPERTY_REPLICATES,
    "oracle": ORACLE_REPLICATES,
}

#: The calibration labels the derived controls come from.
CALIBRATION_LABELS = law.LAWS

#: The ``mlp`` positives to the controls derived from their rows.
DERIVED_CELLS = calibration_derived(CALIBRATION_LABELS, positive_suffix=MLP)

FAILURE_BOUND = 0.01
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

#: The smoke of the declaration: seconds per replicate of each draw group and law, measured on
#: one thread (``cleverly.learners`` thread limit 1, every BLAS variable 1) at n = 2,000 by
#: :func:`smoke`, three replicates per group (:data:`SMOKE_START` to 4,802 of every stream,
#: outside the declared range of both groups and disjoint from every declared and pilot seed,
#: ``test_the_smoke_ran_on_seeds_outside_every_declared_stream``), CPU seconds by
#: ``time.process_time``, in one process while one other single-threaded job held a core. A
#: ``learners`` replicate fits both the ``mlp`` and the ``main_terms`` arm, each timed alone.
#: The smoke ran at the current defaults on the ``src/`` of commit 230e07b67, the last to
#: change ``src/``; the commit that pins these numbers changes ``tests/`` only. The largest
#: ``mlp`` fit took 10.6 s on the complete law and 14.8 s on the missing law. :func:`smoke_gate`
#: passed. The pilot's 1,600 ``mlp`` fits per law at the same defaults averaged 9.12 s and
#: 12.08 s.
SMOKE_REPLICATES = 3
SMOKE_START = 4_800
SMOKE_SECONDS: Mapping[str, Mapping[str, float]] = {
    "complete": {"mlp": 9.79, "main_terms": 0.04, "oracle": 0.04},
    "missing": {"mlp": 12.84, "main_terms": 0.05, "oracle": 0.06},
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
        return [_row(family, label, DIAGNOSTIC_ROLE, where, result[law.ESTIMAND])]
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
    out: list[_Key] = []
    for group, arms in GROUPS.items():
        declared = GROUP_REPLICATES[group]
        replicates = declared if cap is None else min(cap, declared)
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
                            declared,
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


def oracle_precondition(summary: pd.DataFrame) -> dict[str, bool]:
    """Whether each law's ``oracle`` row of a summary is green under the calibration band rule.

    The rows carry the role ``diagnostic``, so :func:`summarize_properties` writes no verdict
    for them; this reads their intervals against the same band as an ``mlp`` row: the 99%
    SE-ratio interval inside ``margins.calibration_se_ratio`` and the exact 99% coverage
    interval inside ``margins.calibration_coverage``.
    """
    low, high = STUDY.margins.calibration_se_ratio
    floor, ceiling = STUDY.margins.calibration_coverage
    out: dict[str, bool] = {}
    for target in law.LAWS:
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


#: The conservative reading's ceiling: the lower end of a red row's SE-ratio interval must be at
#: or below the calibration band's upper edge, 1.07. A whole interval above it says the SE is
#: more than 7% too large, outside the band, and stays a defect suspect.
CONSERVATIVE_CEILING: Final = STUDY.margins.calibration_se_ratio[1]

#: The conservative reading's coverage floor: the lower end of the exact 99% coverage interval
#: must be at or above the calibration band's own floor, 0.92. A conservative SE is expected to
#: over-cover, so the clause is a floor only; it is the floor a green row reads, so a row the
#: reading calls conservative is never one whose coverage the band itself would call low. A
#: conservative ratio with coverage below it is not what a too-large SE produces (a bias or a
#: broken interval is), so that row stays a defect suspect.
CONSERVATIVE_COVERAGE_FLOOR: Final = STUDY.margins.calibration_coverage[0]

#: The reading of a red row whose SE is conservative by up to about 10%: a shortfall reading,
#: not a calibration. It registers a learner-named conservative-SE shortfall row with the owner
#: row :data:`CONSERVATIVE_OWNER` in the roadmap's Red-cell owners table, and the grid claims no
#: calibration from it.
CONSERVATIVE: Final = "conservative"
CONSERVATIVE_OWNER: Final = "X94"


def mlp_reading(row: pd.Series) -> str:
    """The reading of one ``mlp`` calibration row once the oracle precondition holds.

    The reading of ``guide/studies.md`` "Red cells" as adopted on 2026-11-29, applied to both
    ``mlp`` cells alike. ``"green"`` for a passed row. A red row reads, by its 99% SE-ratio
    interval ``[low, high]`` and its exact 99% coverage interval:

    - ``"finite-sample candidate"`` when ``low <= 1 <= high`` and the coverage interval's upper
      end is at or above 0.95. The coverage clause is one-sided, so over-coverage alone does
      not make a row a defect suspect. The row then still needs the oracle-on-fresh-seeds and
      L2 diagnosis.
    - :data:`CONSERVATIVE` when ``1 < low <= CONSERVATIVE_CEILING`` and the coverage interval's
      lower end is at or above :data:`CONSERVATIVE_COVERAGE_FLOOR`. It is published as
      "conservative, by up to about 10%", never as calibrated, with an owner row of
      :data:`CONSERVATIVE_OWNER`.
    - ``"defect suspect"`` otherwise: a whole interval above the ceiling, an interval wholly
      below 1 (the anti-conservative side keeps the full band test), a conservative interval
      whose coverage is below the floor, and a candidate interval that under-covers.
    """
    if not str(row["cell"]).endswith(f"__{MLP}"):
        raise ValueError(f"the red-cell reading applies to the mlp rows, not {row['cell']!r}")
    if bool(row["passed"]):
        return "green"
    low, high = float(row["se_ratio_ci_lower"]), float(row["se_ratio_ci_upper"])
    nominal = 1.0 - STUDY.margins.alpha
    if low <= 1.0 <= high and float(row["coverage_ci_upper"]) >= nominal:
        return "finite-sample candidate"
    if (
        1.0 < low <= CONSERVATIVE_CEILING
        and float(row["coverage_ci_lower"]) >= CONSERVATIVE_COVERAGE_FLOOR
    ):
        return CONSERVATIVE
    return "defect suspect"


#: The reading of every ``mlp`` row when an oracle row is red.
UNREADABLE: Final = "unreadable: oracle red, diagnose"


def red_cell_readings(summary: pd.DataFrame) -> dict[str, str]:
    """The declared reading of each ``mlp`` calibration row of a summary, oracle first.

    A red oracle on either law makes every ``mlp`` row :data:`UNREADABLE`; otherwise each
    row reads :func:`mlp_reading`.
    """
    ready = all(oracle_precondition(summary).values())
    out: dict[str, str] = {}
    for target in law.LAWS:
        cell = f"{target}__{MLP}"
        row = summary.loc[summary["cell"] == cell].iloc[0]
        out[cell] = mlp_reading(row) if ready else UNREADABLE
    return out


def primary_reading(passed: bool, precondition: Mapping[str, bool]) -> str:
    """The declared reading of the primary row (``complete__mlp``, the framework's primary gates).

    The primary is an ``mlp`` fit, so it is read after the oracle precondition: with a red
    oracle it is :data:`UNREADABLE`. Otherwise a passed primary reads ``"green"`` and a red
    one, on any of its clauses (bias equivalence, coverage floor, SE sanity), reads
    ``"defect suspect"`` and goes to diagnosis under ``guide/studies.md`` "Red cells": the
    plan's finite-sample reading covers calibration rows only, and the design test puts the
    primary's designed chance of a red below 1e-4 at the pilot's bias of 0.003 SD and at that
    bias's 80% bound of 0.024 SD.
    """
    if not all(precondition.values()):
        return UNREADABLE
    return "green" if passed else "defect suspect"


# ------------------------------------------------------------------------------------ the smoke


def smoke(replicates: int, *, start: int = 0, record: StudyRecord = STUDY) -> pd.DataFrame:
    """Fit ``replicates`` draws of every group and law in this process, timing each arm.

    The declaration's smoke: it runs the declared worker's fits one by one on seeds
    ``start .. start + replicates - 1`` of every stream, so it shares no seed with a declared
    run that starts at 0 only if ``start`` is at least the largest of :data:`GROUP_REPLICATES`.
    Each row carries the arm, the law, the seconds of the fit, the estimate, the SE and whether
    the interval covers the truth. :func:`smoke_gate` reads it.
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


def projected_cpu_hours(
    seconds: Mapping[str, Mapping[str, float]], replicates: Mapping[str, int]
) -> float:
    """The CPU-hours of the property phase at ``replicates`` per draw group, from the smoke."""
    total = sum(
        seconds[target][arm] * replicates[group]
        for group, arms in GROUPS.items()
        for arm in arms
        for target in law.LAWS
    )
    return total / 3_600.0


__all__ = [
    "DERIVED_CELLS",
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "generate_property_rows",
    "summarize_properties",
]

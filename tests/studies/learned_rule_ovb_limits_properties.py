r"""Repeated-sampling properties of the learned-rule omitted-variable bound limits.

One fit per draw gives every row of its cell (plan ``rows/X11/plan-n2.md`` rev 5, section 5.2
and 5.4). Every cell draws :data:`PROPERTY_REPLICATES` samples from its own seed stream, and
each gap law :data:`GAP_REPLICATES`.

``interval_calibration``
    Each end of each bound at the calibration strengths, read as the primary rows read it: the
    end's center with the SD of its curve, and the shipped interval about that center (both
    one-sided limits at :data:`~tests.studies._learned_rule_ovb_limits_law.LIMIT_LEVEL` under
    the estimate's interval rule, the end's own side clamped at its point end), against the
    per-draw target. A positive (``__declared``) passes the SE-ratio band, the coverage
    band and the standardized-bias equivalence (:func:`summarize_properties` adds the bias
    conjunct to :func:`~tests.studies.evidence.property_verdicts.calibration_verdicts`).
    The ``__inflated_se_control`` arm is the same center with its SE times
    :data:`INFLATED_SE_FACTOR`, and the shipped interval at that SE; it must rise above the
    SE-ratio band. Each positive also publishes its clamp rate (``clamp_rate``) and the
    one-sided coverage of its reported limit against the same target
    (``one_sided_coverage``), which the two-sided band cannot see. The reporting cells'
    rows (S8 to S10) carry the diagnostic role and no verdict.
``rule_bound_necessity``
    At the necessity strengths, each gated control's center against its positive end on the
    same draw, with the positive's SE and target: ``stratum_share`` (S4), ``level_mask`` (S5),
    ``difference_known`` and ``difference_natural_course`` (S6), ``upper_scale`` (S7)
    (:func:`~tests.studies._learned_rule_ovb_limits_law.control_centers`). The shipped
    :func:`~tests.studies.evidence.property_verdicts.necessity_verdicts` rule applies, with the
    threshold :data:`NECESSITY_DISPLACEMENT`.
``reporting_necessity``
    ``upper_scale`` at S9's law, the same pair; diagnostic, its displacement published.
``exact_endpoint_coverage``
    Every row's one-sided limit against the exact endpoint :math:`\theta_n \pm S\sigma_0\nu_n`
    (and :math:`\theta_s + S\sigma_0\nu_{\sup}` on an optimal upper side) at the level
    :data:`~tests.studies._learned_rule_ovb_limits_law.LIMIT_LEVEL`; diagnostic.
``fold_norm_gap``
    The ``weak_blip`` and ``exceptional`` laws with S1's fit: each end's one-sided limit
    against the fold-norm target and against the exact endpoint, and the gap
    :math:`\bar\nu_n/\nu_n - 1`; diagnostic.

Each row carries ``rule_rows_checked`` (``n``: every row's refit fold rule equals the stored
one in every fold, split and level, rule L4), ``solver_warnings``, ``fold_norm_gap``, the
reported ``one_sided_limit``, whether the clamp moved it (``clamped``), and whether it covers
the row's target on its own side (``limit_covers``).

A draw on which any bound of its cell refuses its limits raises
:class:`~tests.studies._learned_rule_ovb_limits_law.LimitRefused`, which the shared failure
accounting records as a lost replicate of every cell the draw writes, with the refusal key in
its message (``property-failures.csv``). The verdicts read the surviving draws, and the
accounting (:data:`PROPERTY_RULES`) reads them again with the lost draws counted against
:data:`FAILURE_BOUND`. A property draw's sample seed is
``stream_seed(record, "property_sample", family, label, replicate, *suffix)`` and its fold seed
the same tuple with ``"fold_partition"`` first; rule L3 of the RM30 studies sets each suffix.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _learned_rule_ovb_limits_law as law
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import (
    REPLICATE_COLUMNS,
    control_row,
    paired_displacement,
    payload_cell,
    payload_replicate,
)
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    calibration_verdicts,
    finish,
    necessity_verdicts,
)
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed
from tests.studies.learned_rule_ovb_limits import (
    CALIBRATION_FAMILY,
    CONTROL,
    DIAGNOSTIC_FAMILIES,
    EXACT_FAMILY,
    GAP_FAMILY,
    INFLATED,
    NECESSITY_FAMILY,
    NECESSITY_LABELS,
    POSITIVE,
    PRIMARY_REPLICATES,
    PROPERTY_CELLS,
    REPORTING_NECESSITY_FAMILY,
    REPORTING_NECESSITY_LABELS,
    STUDY,
    check_support,
)

base = law.base

#: The draws of every cell, gated and reporting (plan section 5.3): the smallest multiple of
#: 400 at which the 26-row gated calibration family passes with probability at least 0.95
#: under both fits of the SE ratio's spread (``test_learned_rule_ovb_limits_design``).
PROPERTY_REPLICATES = 4_000
#: The draws of each gap law (plan section 5.4).
GAP_REPLICATES = 1_000

#: The standard-error factor of the ``inflated_se_control`` arm.
INFLATED_SE_FACTOR = law.INFLATED_SE_FACTOR

#: The declared least displacement of a necessity control, in positive-arm empirical SDs.
NECESSITY_DISPLACEMENT = 0.25

NECESSITY = property_verdicts.Necessity(
    family=NECESSITY_FAMILY,
    labels=NECESSITY_LABELS,
    arms=(POSITIVE, CONTROL),
    column="rule_bound_displacement",
    threshold=NECESSITY_DISPLACEMENT,
    truth_varies=STUDY.truth_varies_by_replicate,
)

#: The reporting pair's published displacement column.
REPORTING_DISPLACEMENT = "upper_scale_displacement"

#: The mean gap published on every cell.
MEAN_GAP = "mean_fold_norm_gap"
#: The share of a cell's draws whose reported limit the clamp moved (plan review B1).
CLAMP_RATE = "clamp_rate"
#: The one-sided coverage of a cell's reported limit against its row's target (review M1).
ONE_SIDED_COVERAGE = "one_sided_coverage"
#: Each published per-cell mean and the row column it averages.
CELL_MEANS = {MEAN_GAP: "fold_norm_gap", CLAMP_RATE: "clamped", ONE_SIDED_COVERAGE: "limit_covers"}

PROPERTY_DRAWS: tuple[base.PropertyDraw, ...] = (
    *(
        base.PropertyDraw(CALIBRATION_FAMILY, scenario, PROPERTY_REPLICATES, scenario)
        for scenario in law.SCENARIOS
    ),
    *(base.PropertyDraw(GAP_FAMILY, gap, GAP_REPLICATES, gap) for gap in law.GAP_LAWS),
)

#: Every fold-rule check a row counts is one per row: ``rule_rows_checked`` is ``n`` when
#: every split and level agreed on every row (S3's five splits and S5's two levels included).
RULE_CHECKS_PER_ROW = 1

#: The columns every property row carries beside the shared schema.
ROW_COLUMNS = (
    "rule_rows_checked",
    "solver_warnings",
    "fold_norm_gap",
    "one_sided_limit",
    "clamped",
    "limit_covers",
)


def suffixes(record: StudyRecord) -> dict[tuple[str, str], tuple[Any, ...]]:
    """The rule-L3 suffix of every property draw of ``record``."""
    return base.seed_labels(record, PRIMARY_REPLICATES, PROPERTY_DRAWS)


_Key = tuple[tuple[str, str, int, int, int, int, int, str]]


def _draw(key: _Key) -> pd.DataFrame:
    _, _, _, n, _, sample_seed, _, scenario = key[0]
    return law.draw(scenario, n, sample_seed)


def cells_for(label: str) -> list[str]:
    """Every ``property/cell`` one draw of ``label`` (a cell or a gap law) writes."""
    prefix = f"{label}_"
    return [
        f"{family}/{cell}"
        for family, cells in PROPERTY_CELLS.items()
        for cell in cells
        if cell.startswith(prefix)
    ]


def _cells_of(key: _Key) -> list[str]:
    return cells_for(key[0][1])


def _one_sided(end: str, limit: float, truth: float) -> int:
    """Whether the one-sided limit of ``end`` covers ``truth``."""
    return int(limit <= truth) if end == "lower" else int(limit >= truth)


def _row(
    family: str,
    cell: str,
    role: str,
    where: tuple[int, int, int],
    truth: float,
    reading: law.EndReading,
    end: str,
    *,
    estimate: float | None = None,
    se_factor: float = 1.0,
    interval: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """One property row; ``interval`` (the shipped one) sets ``covered`` when given."""
    replicate, n, requested = where
    row = control_row(
        property_name=family,
        cell=cell,
        role=role,
        replicate=replicate,
        n=n,
        requested=requested,
        truth=float(truth),
        estimate=float(reading.center if estimate is None else estimate),
        standard_error=float(se_factor * reading.std_error),
        critical=base.CRITICAL,
    )
    if interval is not None:
        row["covered"] = int(interval[0] <= truth <= interval[1])
    row["one_sided_limit"] = reading.limit
    row["clamped"] = int(reading.clamped)
    row["limit_covers"] = _one_sided(end, reading.limit, truth)
    return row


def _scenario_rows(
    scenario: str, where: tuple[int, int, int], measured: law.Measured
) -> list[dict[str, Any]]:
    gated = scenario in law.GATED
    calibration = law.strength_of(*law.CALIBRATION_STRENGTH)
    necessity = law.strength_of(*law.NECESSITY_STRENGTH)
    controls = law.CONTROLS if gated else law.REPORTING_CONTROLS
    necessity_family = NECESSITY_FAMILY if gated else REPORTING_NECESSITY_FAMILY
    rows: list[dict[str, Any]] = []
    for parameter in law.PARAMETERS[scenario]:
        reading = measured.readings[parameter.label]
        gap = reading.truth.gap
        for end in law.ENDS:
            row = f"{scenario}_{parameter.label}_{end}"
            positive = reading.calibration[end]
            target = reading.truth.target(end, calibration)
            built = [
                _row(
                    CALIBRATION_FAMILY,
                    f"{row}__{POSITIVE}",
                    "positive" if gated else DIAGNOSTIC_ROLE,
                    where,
                    target,
                    positive,
                    end,
                    interval=positive.interval,
                ),
                _row(
                    CALIBRATION_FAMILY,
                    f"{row}__{INFLATED}",
                    "control" if gated else DIAGNOSTIC_ROLE,
                    where,
                    target,
                    positive,
                    end,
                    se_factor=INFLATED_SE_FACTOR,
                    interval=positive.inflated,
                ),
            ]
            exact = reading.truth.exact(end, calibration)
            exact_row = _row(
                EXACT_FAMILY, f"{row}__exact", DIAGNOSTIC_ROLE, where, exact, positive, end
            )
            exact_row["covered"] = exact_row["limit_covers"]
            built.append(exact_row)
            for (control, end_of), center in reading.controls.items():
                if end_of != end or control not in controls:
                    continue
                label = f"{row}_{control}"
                paired = reading.necessity[end]
                necessity_target = reading.truth.target(end, necessity)
                role = ("positive", "control") if gated else (DIAGNOSTIC_ROLE, DIAGNOSTIC_ROLE)
                for arm, arm_role, estimate in (
                    (POSITIVE, role[0], paired.center),
                    (CONTROL, role[1], center),
                ):
                    pair_row = _row(
                        necessity_family,
                        f"{label}__{arm}",
                        arm_role,
                        where,
                        necessity_target,
                        paired,
                        end,
                        estimate=estimate,
                        interval=paired.interval if arm == POSITIVE else None,
                    )
                    if arm == CONTROL:
                        # The control is a center, with no limit of its own.
                        pair_row["one_sided_limit"] = np.nan
                        pair_row["clamped"] = 0
                        pair_row["limit_covers"] = 0
                    built.append(pair_row)
            for item in built:
                item["fold_norm_gap"] = gap
            rows.extend(built)
    return rows


def _gap_rows(
    gap_law: str, where: tuple[int, int, int], measured: law.Measured
) -> list[dict[str, Any]]:
    calibration = law.strength_of(*law.CALIBRATION_STRENGTH)
    reading = measured.readings["value"]
    rows = []
    for end in law.ENDS:
        positive = reading.calibration[end]
        for kind, truth in (
            ("fold_norm", reading.truth.target(end, calibration)),
            ("exact", reading.truth.exact(end, calibration)),
        ):
            row = _row(
                GAP_FAMILY,
                f"{gap_law}_value_{end}__{kind}",
                DIAGNOSTIC_ROLE,
                where,
                truth,
                positive,
                end,
            )
            row["covered"] = row["limit_covers"]
            row["fold_norm_gap"] = reading.truth.gap
            rows.append(row)
    return rows


def _replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    family, label, replicate, n, requested, _, fold_seed, scenario = key[0]
    if (family, label) not in {(draw.family, draw.label) for draw in PROPERTY_DRAWS}:
        raise ValueError(f"unknown property draw {family}/{label}")
    if label != scenario or n != law.N:
        raise ValueError(f"{family}/{label} draws {label} at n = {law.N}, not {scenario}, {n}")
    measured = law.measured(scenario, frame, fold_seed)
    measured.raise_refusals(scenario)
    check_support(scenario, measured)
    where = (replicate, n, requested)
    built = (
        _gap_rows(scenario, where, measured)
        if family == GAP_FAMILY
        else _scenario_rows(scenario, where, measured)
    )
    for row in built:
        row["rule_rows_checked"] = measured.rows_checked
        row["solver_warnings"] = measured.solver_warnings
    return built


def _payloads(record: StudyRecord, cap: int | None) -> list[_Key]:
    resolved = suffixes(record)
    out = []
    for draw in PROPERTY_DRAWS:
        suffix = resolved[draw.family, draw.label]
        replicates = draw.replicates if cap is None else min(cap, draw.replicates)
        for replicate in range(replicates):
            sample_seed, fold_seed = (
                stream_seed(record, stream, draw.family, draw.label, replicate, *suffix)
                for stream in ("property_sample", "fold_partition")
            )
            out.append(
                (
                    (
                        draw.family,
                        draw.label,
                        replicate,
                        law.N,
                        replicates,
                        sample_seed,
                        fold_seed,
                        draw.law,
                    ),
                )
            )
    return out


FAILURE_BOUND = 0.01
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS


def generate_property_rows(
    *, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY, cap: int | None = None
) -> pd.DataFrame:
    """Fit every property replication and return one row per cell and replication.

    ``record`` and ``cap`` exist for a harness check on the throwaway record of rule L9 alone.
    The declared run passes neither.
    """
    outcomes = fit_properties(
        _payloads(record, cap),
        _replication,
        cells_of=_cells_of,
        cell_of=payload_cell,
        replicate_of=payload_replicate,
        n_jobs=n_jobs,
        draw=_draw,
    )
    rows = pd.DataFrame([row for records in outcomes for row in records])
    for column in ("rule_rows_checked", "solver_warnings", "clamped", "limit_covers"):
        rows[column] = rows[column].astype(int)
    for family, declared in PROPERTY_CELLS.items():
        cells = set(rows.loc[rows["property"] == family, "cell"])
        if cells != set(declared):
            raise RuntimeError(f"{family} cells {sorted(cells ^ set(declared))} differ")
    return rows.loc[:, [*REPLICATE_COLUMNS, *ROW_COLUMNS]]


def bias_verdicts(summary: pd.DataFrame) -> None:
    """Add the standardized-bias equivalence to each gated calibration positive (plan 5.2).

    :func:`~tests.studies.evidence.property_verdicts.calibration_verdicts` reads the SE-ratio
    and coverage bands. The plan's calibration rule also needs the 99% Student interval of the
    standardized bias inside the margin: only that leg ties the estimated fold-norm scale to
    its target, since a scale error moves the center and not the spread.
    """
    positive = (summary["property"] == CALIBRATION_FAMILY) & (summary["role"] == "positive")
    summary.loc[positive, "passed"] = summary.loc[positive, "passed"].astype(bool) & summary.loc[
        positive, "bias_equivalent"
    ].astype(bool)


def report_diagnostics(summary: pd.DataFrame, rows: pd.DataFrame) -> None:
    """Publish each cell's mean gap, clamp rate and one-sided coverage, the reporting pair's
    displacement, and mark the diagnostic families as computed.

    A diagnostic row's ``passed`` and ``property_passed`` read ``True``, meaning the numbers
    were computed and are published; its role says that no margin was read.
    """
    for (family, cell), group in rows.groupby(["property", "cell"]):
        mask = (summary["property"] == family) & (summary["cell"] == cell)
        for published, column in CELL_MEANS.items():
            summary.loc[mask, published] = float(group[column].astype(float).mean())
    reporting = summary["property"] == REPORTING_NECESSITY_FAMILY
    if reporting.any():
        summary.loc[reporting, REPORTING_DISPLACEMENT] = min(
            paired_displacement(
                rows,
                REPORTING_NECESSITY_FAMILY,
                f"{label}__{POSITIVE}",
                f"{label}__{CONTROL}",
                truth_varies=True,
            )
            for label in REPORTING_NECESSITY_LABELS
        )
    for family in DIAGNOSTIC_FAMILIES:
        selected = summary["property"] == family
        roles = set(summary.loc[selected, "role"].astype(str))
        if selected.any() and roles != {DIAGNOSTIC_ROLE}:
            raise ValueError(f"{family} publishes roles {sorted(roles)}, not diagnostic")
        summary.loc[selected, "passed"] = True
        summary.loc[selected, "property_passed"] = True


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The verdict of each cell, and the report of the diagnostic families.

    The study publishes no rate rows (``rate_labels=()``).
    """
    summary, rates = apply_shared_verdicts(
        rows,
        STUDY,
        rate_labels=(),
        extra_columns=(NECESSITY.column, REPORTING_DISPLACEMENT, *CELL_MEANS),
    )
    calibration_verdicts(
        summary, margins=STUDY.margins, efficiency_band=None, positive_suffix=POSITIVE
    )
    bias_verdicts(summary)
    necessity_verdicts(summary, rows, NECESSITY)
    report_diagnostics(summary, rows)
    return finish(summary, rates)


def _calibration_rule() -> pf.FamilyRule:
    """The shared calibration rule with the bias-equivalence clause of :func:`bias_verdicts`."""
    shared = property_verdicts.calibration_rule(efficiency_band=None)
    clause = pf.bias_clause("bias equivalent", kind="equivalent", applies=pf.roles("positive"))
    return replace(shared, clauses=(*shared.clauses, clause))


#: The failure accounting's declared rules. The diagnostic families write their verdict
#: columns without reading a margin, so they have none.
PROPERTY_RULES = (_calibration_rule(), *property_verdicts.necessity_rules(NECESSITY))

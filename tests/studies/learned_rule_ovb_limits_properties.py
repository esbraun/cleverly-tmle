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

An end whose bound refuses its limits on a draw (``SensitivityBounds.limit_refusal``) writes
every one of its rows as a withheld row: its center the point bound's end, its truth, a NaN
standard error, ``withheld = 1`` and the refusal key in ``refusal``. The verdicts read the
reported rows (:func:`reported_rows`), and :func:`refusal_verdicts` gates each gated positive's
refusal rate against its cell's bound. Each row also carries its draw's smallest fold t-ratio
(``min_fold_t``), by which :func:`conditional_coverage` publishes each positive's coverage.
A property draw's sample seed is
``stream_seed(record, "property_sample", family, label, replicate, *suffix)`` and its fold seed
the same tuple with ``"fold_partition"`` first; rule L3 of the RM30 studies sets each suffix.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from tests.parallel import STUDY_JOBS
from tests.studies import _learned_rule_ovb_limits_law as law
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.properties import (
    REPLICATE_COLUMNS,
    control_row,
    count_withheld,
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
#: The published refusal rate of each calibration positive and its 99% upper bound.
REFUSAL_RATE = "refusal_rate"
REFUSAL_UPPER = "refusal_rate_ci_upper"
REFUSAL_BOUND = "refusal_bound"
#: The draws the refusal rate is read over: every surviving draw, reported or withheld.
REFUSAL_DRAWS = "refusal_draws"


def t_columns(low: float, high: float) -> tuple[str, ...]:
    """The published columns of the fold t-ratio bin ``(low, high]``.

    In order: its draws, two-sided coverage with its 99% Clopper-Pearson interval, and
    one-sided coverage of the reported limit with its 99% upper bound.
    """
    name = f"t{low:g}_{'inf' if np.isinf(high) else f'{high:g}'}"
    return (
        f"draws_{name}",
        f"coverage_{name}",
        f"coverage_{name}_ci_lower",
        f"coverage_{name}_ci_upper",
        f"one_sided_coverage_{name}",
        f"one_sided_coverage_{name}_ci_upper",
    )


#: The reading of the bin just past the refusal cutoff (r2 review M1, r3 m1, r4 M1). A gated
#: positive whose ``(2, 3]`` bin holds at least :data:`NEAR_CUTOFF_DRAWS` draws is a suspect
#: when the upper end of the bin's 95% Clopper-Pearson interval (published in
#: :data:`NEAR_CUTOFF_UPPERS`) lies below :data:`NEAR_CUTOFF_COVERAGE` (two-sided coverage) or
#: :data:`NEAR_CUTOFF_ONE_SIDED` (one-sided coverage of the reported limit).
#:
#: Each threshold sits under the main gate's edge. Through the bias margin of 0.25 SD the gate
#: accepts an end with two-sided coverage about 0.943 and one-sided about 0.956. At those edges
#: a bin of 300 draws fires with probability 0.004 on either criterion, and of 800 (S5
#: ``z0``'s expected count) with 0.001 two-sided and 0.003 one-sided. At 800 draws a bin with
#: two-sided coverage 0.90 fires with probability 0.95, and one with one-sided coverage 0.92
#: with 0.94.
#:
#: A suspect is specific to the bin when the 95% Newcombe interval of the bin's coverage minus
#: that of the cell's draws above 3, on the statistic that fired, lies below 0
#: (:data:`NEAR_CUTOFF_SPECIFIC`); otherwise it is not shown specific to the bin, which a small
#: bin defect can also be through low power. No property verdict reads either flag;
#: ``RED_CELL_READINGS`` declares both outcomes.
NEAR_CUTOFF_BIN = (2.0, 3.0)
NEAR_CUTOFF_DRAWS = 300
NEAR_CUTOFF_LEVEL = 0.95
NEAR_CUTOFF_COVERAGE = 0.935
NEAR_CUTOFF_ONE_SIDED = 0.95
NEAR_CUTOFF_SUSPECT = "near_cutoff_suspect"
NEAR_CUTOFF_SPECIFIC = "near_cutoff_specific"
#: The two 95% upper bounds of the bin that the trigger reads: two-sided, then one-sided.
NEAR_CUTOFF_UPPERS = ("near_cutoff_coverage_upper95", "near_cutoff_one_sided_upper95")
#: The bin's two-sided and one-sided coverage minus the draws' above 3, with 95% intervals.
NEAR_CUTOFF_DIFFERENCES = tuple(
    f"near_cutoff_{statistic}_difference{suffix}"
    for statistic in ("coverage", "one_sided")
    for suffix in ("", "_ci_lower", "_ci_upper")
)


def _wilson(successes: int, trials: int, z: float) -> tuple[float, float]:
    share = successes / trials
    centre = (share + z * z / (2 * trials)) / (1 + z * z / trials)
    half = z * math.sqrt(share * (1 - share) / trials + z * z / (4 * trials * trials))
    return centre - half / (1 + z * z / trials), centre + half / (1 + z * z / trials)


def newcombe(
    first: tuple[int, int], second: tuple[int, int], *, confidence_level: float
) -> tuple[float, float, float]:
    """The difference of two shares and its Newcombe hybrid-score interval (method 10).

    Parameters
    ----------
    first : tuple of int
        Successes and trials of the first share.
    second : tuple of int
        Successes and trials of the second.
    confidence_level : float
        The two-sided level.

    Returns
    -------
    tuple of float
        The difference, and its lower and upper ends; NaN when either share has no trial.
    """
    # A perturbed indicator can leave {0, 1}, so a count can leave 0..trials: no interval.
    if not all(0 <= hits <= trials and trials for hits, trials in (first, second)):
        return math.nan, math.nan, math.nan
    z = float(norm.ppf(0.5 + confidence_level / 2))
    p1, p2 = first[0] / first[1], second[0] / second[1]
    (l1, u1), (l2, u2) = _wilson(*first, z), _wilson(*second, z)
    difference = p1 - p2
    return (
        difference,
        difference - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2),
        difference + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2),
    )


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
    "min_fold_t",
    "refusal",
    "withheld",
)

#: The bins of the smallest fold t-ratio that the conditional coverage is published in
#: (fourth code review): just past the refusal cutoff ``FOLD_T_MIN = 2``, the next unit, and
#: the rest.
T_BINS = ((2.0, 3.0), (3.0, 4.0), (4.0, np.inf))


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
            for control, (owner, labels, ends) in controls.items():
                if owner != scenario or parameter.label not in labels or end not in ends:
                    continue
                # A control whose own scale refused has no center: both arms of its pair are
                # withheld, under the control's refusal, and the parameter's rows are kept.
                missing = (control, end) not in reading.controls
                center = reading.controls.get((control, end), paired_center(reading, end))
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
                    if missing and reading.refusal is None:
                        pair_row["refusal"] = f"{control}_scale"
                    built.append(pair_row)
            for item in built:
                item["fold_norm_gap"] = gap
                _mark(item, reading)
            rows.extend(built)
    return rows


def paired_center(reading: law.ParameterReading, end: str) -> float:
    """The positive arm's center at the necessity strength."""
    return reading.necessity[end].center


def _mark(row: dict[str, Any], reading: law.ParameterReading) -> None:
    """Stamp a row with its refusal and its smallest fold t-ratio; withhold a refused one.

    A withheld row keeps its finite center (the point bound's end) and its truth, with a NaN
    standard error and nothing covered, the form ``invalid_rows`` admits; the verdicts read
    only the rows whose limits were reported (:func:`reported_rows`).
    """
    row["min_fold_t"] = reading.min_fold_t
    row["refusal"] = reading.refusal or row.get("refusal", "")
    row["withheld"] = int(row["refusal"] != "")
    # A constant level loses coverage but stays in the calibration population.
    # A separate limit refusal still follows the registered refusal rule.
    if row["withheld"]:
        row["std_error"] = np.nan
    if row["withheld"] or reading.constant_level:
        row["withheld"] = 1
        row["covered"] = 0
        row["rejected"] = 0
        row["limit_covers"] = 0
        row["clamped"] = 0


def withheld(rows: pd.DataFrame) -> pd.Series:
    """Whether each row's limit refused: keyed on the ``refusal`` text, never on a number.

    A text key survives the property differential's numeric perturbations, which scale and
    shift every numeric column outside the shared schema.
    """
    return rows["refusal"].fillna("").astype(str) != ""


def reported_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows whose limits were reported, as the cells of a smaller requested count.

    A refusal is not a lost replicate: the draw ran and the package withheld its limit. So
    each cell's withheld rows leave it, its ``requested_replicates`` falls by their number,
    and its kept replicate ids are renumbered ``0..`` in order, which keeps every pair aligned
    because both arms of a pair, and every row of a parameter, are withheld together.
    ``failed_replicates`` keeps counting recorded failures only, which the failure accounting
    reads against the failure bound. Declared as :data:`SUMMARY_ROWS`, so the accounting's
    candidates read these rows too.

    Two shared readers still see the raw rows (r3 review n1, n2, left as they are). The
    accounting's allowance of a cell it reads but does not own is ``allowed(bound, R)`` at the
    raw count, about two lost draws more than the reported count allows on S5's ``level_mask``
    cells. And ``exhausted`` counts raw rows, so a cell with nearly every draw withheld would
    raise in ``require_accounted`` instead of reading ``bound exceeded``; no cell comes close.
    """
    if "refusal" not in rows.columns:
        return rows
    out = rows.loc[~withheld(rows)].copy()
    if len(out) == len(rows):
        return out
    refused = rows.loc[withheld(rows)].groupby(["property", "cell"]).size()
    keys = pd.MultiIndex.from_frame(out[["property", "cell"]])
    out["requested_replicates"] = (
        out["requested_replicates"].astype(int) - refused.reindex(keys, fill_value=0).to_numpy()
    )
    # The kept ids of a cell are ranked, so a recorded loss in the cell becomes one of its top
    # ids. Both arms of a pair keep and lose the same draws, so they stay aligned by id.
    out["replicate"] = out.groupby(["property", "cell"])["replicate"].rank(method="first")
    out["replicate"] = out["replicate"].astype(int) - 1
    return out


#: The failure accounting reads the rows on the scale :func:`summarize_properties` reads.
SUMMARY_ROWS = reported_rows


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
            _mark(row, reading)
            rows.append(row)
    return rows


def _replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    family, label, replicate, n, requested, _, fold_seed, scenario = key[0]
    if (family, label) not in {(draw.family, draw.label) for draw in PROPERTY_DRAWS}:
        raise ValueError(f"unknown property draw {family}/{label}")
    if label != scenario or n != law.N:
        raise ValueError(f"{family}/{label} draws {label} at n = {law.N}, not {scenario}, {n}")
    measured = law.measured(scenario, frame, fold_seed)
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
    for column in ("rule_rows_checked", "solver_warnings", "clamped", "limit_covers", "withheld"):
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


def refusal_verdicts(summary: pd.DataFrame, rows: pd.DataFrame) -> None:
    """Publish each calibration positive's refusal rate, and gate a gated cell's on its bound.

    A gated positive passes only when the 99% Clopper-Pearson upper bound of the share of its
    draws whose limit refused lies below its cell's declared bound
    (:data:`~tests.studies._learned_rule_ovb_limits_law.REFUSAL_BOUNDS`). The bands read the
    reported limits only, so their coverage is coverage where the package reports a limit.
    """
    level = STUDY.margins.confidence_level
    selected = rows["property"] == CALIBRATION_FAMILY
    for cell, group in rows.loc[selected].groupby("cell"):
        mask = (summary["property"] == CALIBRATION_FAMILY) & (summary["cell"] == cell)
        refused = int(withheld(group).sum())
        upper = clopper_pearson(refused, len(group), confidence_level=level).high
        summary.loc[mask, REFUSAL_DRAWS] = len(group)
        summary.loc[mask, REFUSAL_RATE] = refused / len(group)
        summary.loc[mask, REFUSAL_UPPER] = upper
        scenario = str(cell).split("_", 1)[0]
        if scenario in law.REFUSAL_BOUNDS:
            bound = law.REFUSAL_BOUNDS[scenario]
            summary.loc[mask, REFUSAL_BOUND] = bound
            gated = mask & (summary["role"] == "positive")
            summary.loc[gated, "passed"] = summary.loc[gated, "passed"].astype(bool) & (
                upper < bound
            )


def conditional_coverage(summary: pd.DataFrame, rows: pd.DataFrame) -> None:
    """Publish each calibration positive's coverage by its draw's smallest fold t-ratio.

    Each bin publishes two-sided coverage with its 99% Clopper-Pearson interval and one-sided
    coverage of the reported limit (``limit_covers``) with its 99% upper bound: whether the
    reported limits cover as well just past the refusal cutoff ``FOLD_T_MIN = 2`` as far from
    it. A gated positive's :data:`NEAR_CUTOFF_SUSPECT` and :data:`NEAR_CUTOFF_SPECIFIC` flags,
    and the bin's differences from the draws above 3, give the declared reading of the
    ``(2, 3]`` bin; no verdict reads them.
    """
    level = STUDY.margins.confidence_level
    selected = (rows["property"] == CALIBRATION_FAMILY) & rows["cell"].str.endswith(POSITIVE)
    for cell, group in rows.loc[selected].groupby("cell"):
        mask = (summary["property"] == CALIBRATION_FAMILY) & (summary["cell"] == cell)
        ratio = group["min_fold_t"].astype(float)
        for low, high in T_BINS:
            draws, coverage, lower, upper, one_sided, one_upper = t_columns(low, high)
            inside = group.loc[(ratio > low) & (ratio <= high)]
            count = len(inside)
            summary.loc[mask, draws] = count
            if not count:
                for column in (coverage, lower, upper, one_sided, one_upper):
                    summary.loc[mask, column] = np.nan
                continue
            covered = int(inside["covered"].astype(int).sum())
            limit = int(inside["limit_covers"].astype(int).sum())
            two = clopper_pearson(covered, count, confidence_level=level)
            summary.loc[mask, coverage] = covered / count
            summary.loc[mask, lower] = two.low
            summary.loc[mask, upper] = two.high
            summary.loc[mask, one_sided] = limit / count
            summary.loc[mask, one_upper] = clopper_pearson(
                limit, count, confidence_level=level
            ).high
        if not (mask & (summary["role"] == "positive")).any():
            continue
        low, high = NEAR_CUTOFF_BIN
        near = group.loc[(ratio > low) & (ratio <= high)]
        above = group.loc[ratio > high]
        suspect = specific = False
        for statistic, column, threshold, published in (
            ("coverage", "covered", NEAR_CUTOFF_COVERAGE, NEAR_CUTOFF_UPPERS[0]),
            ("one_sided", "limit_covers", NEAR_CUTOFF_ONE_SIDED, NEAR_CUTOFF_UPPERS[1]),
        ):
            hits = int(near[column].astype(int).sum())
            difference = newcombe(
                (hits, len(near)),
                (int(above[column].astype(int).sum()), len(above)),
                confidence_level=NEAR_CUTOFF_LEVEL,
            )
            names = (
                NEAR_CUTOFF_DIFFERENCES[:3]
                if statistic == "coverage"
                else NEAR_CUTOFF_DIFFERENCES[3:]
            )
            for name, value in zip(names, difference, strict=True):
                summary.loc[mask, name] = value
            top = (
                clopper_pearson(hits, len(near), confidence_level=NEAR_CUTOFF_LEVEL).high
                if len(near)
                else math.nan
            )
            summary.loc[mask, published] = top
            # A NaN bound (a perturbed count) compares false, so it raises no flag.
            if len(near) >= NEAR_CUTOFF_DRAWS and top < threshold:
                suspect = True
                specific |= bool(difference[2] < 0.0)
        gated = mask & (summary["role"] == "positive")
        # Published as 1.0 or 0.0, in the float column every extra column starts as.
        summary.loc[gated, NEAR_CUTOFF_SUSPECT] = float(suspect)
        summary.loc[gated, NEAR_CUTOFF_SPECIFIC] = float(specific)


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The verdict of each cell, and the report of the diagnostic families.

    The verdicts read the reported rows (:func:`reported_rows`); the refusal gate and the
    published refusal rates read every row. The study publishes no rate rows
    (``rate_labels=()``).
    """
    reported = reported_rows(rows)
    bins = [column for low, high in T_BINS for column in t_columns(low, high)]
    summary, rates = apply_shared_verdicts(
        reported,
        STUDY,
        rate_labels=(),
        extra_columns=(
            NECESSITY.column,
            REPORTING_DISPLACEMENT,
            *CELL_MEANS,
            REFUSAL_DRAWS,
            REFUSAL_RATE,
            REFUSAL_UPPER,
            REFUSAL_BOUND,
            *bins,
            NEAR_CUTOFF_SUSPECT,
            NEAR_CUTOFF_SPECIFIC,
            *NEAR_CUTOFF_UPPERS,
            *NEAR_CUTOFF_DIFFERENCES,
        ),
    )
    calibration_verdicts(
        summary, margins=STUDY.margins, efficiency_band=None, positive_suffix=POSITIVE
    )
    bias_verdicts(summary)
    refusal_verdicts(summary, rows)
    necessity_verdicts(summary, reported, NECESSITY)
    report_diagnostics(summary, reported)
    conditional_coverage(summary, reported)
    if "withheld" in rows and (rows["withheld"].eq(1) & ~withheld(rows)).any():
        count_withheld(summary, rows)
    return finish(summary, rates)


def refusal_clause() -> pf.Clause:
    """The refusal gate of :func:`refusal_verdicts`, as a declared S3-type proportion clause.

    The complete case reads the published 99% Clopper-Pearson upper bound against the cell's
    bound. A lost replicate may have refused or not, so the candidates add ``j`` of the ``k``
    lost draws to the refusals, for every ``j`` in ``0..k``, over ``refusal_draws + k``
    draws. An indicator's support is ``{0, 1}`` and the upper endpoint is monotone in the
    count, so the set needs no range assumption.
    """

    def applies(ctx: pf.Context, row: pd.Series) -> bool:
        return (
            str(row["property"]) == CALIBRATION_FAMILY
            and str(row["role"]) == "positive"
            and math.isfinite(float(row.get(REFUSAL_BOUND, math.nan)))
        )

    def judge(row: pd.Series, upper: float) -> pf.Judged:
        bound = float(row[REFUSAL_BOUND])
        return pf.Judged(bound - upper, bool(upper < bound))

    def read(ctx: pf.Context, row: pd.Series) -> pf.Judged:
        return judge(row, float(row[REFUSAL_UPPER]))

    def candidates(ctx: pf.Context, row: pd.Series) -> list[tuple[str, pf.Judged]]:
        draws = int(row[REFUSAL_DRAWS])
        refused = round(float(row[REFUSAL_RATE]) * draws)
        k = ctx.k(row)
        level = ctx.margins.confidence_level
        return [
            (
                f"j={j} refused",
                judge(row, clopper_pearson(refused + j, draws + k, confidence_level=level).high),
            )
            for j in range(k + 1)
        ]

    return pf.Clause(
        "refusal rate below bound", "S3", applies, read, candidates, imputation=pf.SUPPORT
    )


def _calibration_rule() -> pf.FamilyRule:
    """The shared calibration rule with the clauses of :func:`bias_verdicts` and
    :func:`refusal_verdicts`."""
    shared = property_verdicts.calibration_rule(efficiency_band=None)
    clause = pf.bias_clause("bias equivalent", kind="equivalent", applies=pf.roles("positive"))
    return replace(shared, clauses=(*shared.clauses, clause, refusal_clause()))


#: The failure accounting's declared rules. The diagnostic families write their verdict
#: columns without reading a margin, so they have none.
PROPERTY_RULES = (_calibration_rule(), *property_verdicts.necessity_rules(NECESSITY))

"""Property families of ``in-sample-design-width-longitudinal``, and their verdicts.

Every design is fitted once a replicate.  Its row in the family that reads its interval, its rows
in the label families and the row of its level come from that one fit.  A design at the limit runs
:data:`REPLICATES`, one of the ten that are read beside a twin :data:`PAIRED_REPLICATES` with its
twin, and a control :data:`CONTROL_REPLICATES`.  The two controls of :data:`EVENT_CONTROLS`, whose
pilot ratios are the nearest to the ceiling, run :data:`REPLICATES`.

==========================  ==========  =========================================================
family                      role        rule
==========================  ==========  =========================================================
``interval_calibration``    positive    the 99% interval of SE / SD in .93 to 1.07, the exact 99%
                                        coverage interval in .92 to .98, and bias inside .25 SD
``narrow_past_limit``       control     the upper end of the SE / SD interval below
                                        :data:`NARROW_CEILING`
``inside_limit``            positive    the lower exact limit of the share at least .99
``label_supported``         positive    the same
``names_width``             positive    every completed fit holds the event, and the lower limit is
                                        at least .99 with every lost fit counted as a miss
``early_horizon``           positive    the same
``twin_ratio``              diagnostic  none; :func:`tolerance_reading` reads the pairs
``levels``                  diagnostic  none
==========================  ==========  =========================================================

In the label families a row's ``covered`` column holds the event, and the published coverage is
its share.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
from scipy.stats import norm

from tests.parallel import STUDY_JOBS
from tests.studies import _design_width_longitudinal_law as law
from tests.studies import canonical_in_sample_design_width_longitudinal as study
from tests.studies._design_width_law import is_inside, is_supported, names_width
from tests.studies.evidence import property_failures, property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS, PropertyCell, replicate_row
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    calibration_rule,
    calibration_verdicts,
    cell_groups,
    coverage_limit_rule,
    coverage_limit_verdicts,
    finish,
    ratio_columns,
    reported_verdicts,
)
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
FAILURE_BOUND = study.FAILURE_BOUND
CALIBRATION = "interval_calibration"

#: The replications of a design at the limit, of a design that has a twin, and of a control.
REPLICATES = 20_000
PAIRED_REPLICATES = 40_000
CONTROL_REPLICATES = 8_000
#: The controls past the limit on events.
EVENT_CONTROLS = ("rare_hazard_wide", "uneven_wide")

#: What the upper end of each control's SE-ratio interval must fall below.
NARROW_CEILING = {name: 0.80 if name == "ltmle_audit" else 0.95 for name in law.PAST_LIMIT}
#: The least lower limit of a supported share and of a share inside the limit.
SHARE_FLOOR = 0.99
#: The families in which every completed fit must hold the event.
EVERY_FIT = ("names_width", "early_horizon")
#: What the upper end of a pair's ratio must reach, or the design reads past the tolerance.
TOLERANCE = 0.98
#: The designs whose claim is the size of their loss, with the ratio that each claim allows.
NAMED_TOLERANCE = {"steep_2k": 0.96, "stratum_16k": 0.96}
#: The joint level of the ten intervals of :func:`tolerance_reading`.
TOLERANCE_LEVEL = 0.99

#: The draw-level statistic the accounting reports for each lost replicate.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS


def replicates_of(name: str) -> int:
    """The declared replications of a design."""
    if name in law.PAIRED or name in {f"{pair}_twin" for pair in law.PAIRED}:
        return PAIRED_REPLICATES
    if name in {*law.PAST_LIMIT, *law.EARLY} - {*EVENT_CONTROLS}:
        return CONTROL_REPLICATES
    return REPLICATES


def interval_cell(name: str) -> tuple[str, str, str] | None:
    """The family, cell and role that read a design's interval."""
    if name in law.AT_LIMIT:
        return CALIBRATION, f"{name}__correctly_specified", "positive"
    if name in law.PAST_LIMIT:
        return "narrow_past_limit", name, "control"
    if name in law.EARLY:
        return None
    return "twin_ratio", name, DIAGNOSTIC_ROLE


def label_cells(name: str) -> tuple[str, ...]:
    """The families that read a design's label."""
    if name in law.PAST_LIMIT:
        return ("names_width",)
    if name in law.EARLY:
        return ("early_horizon",)
    if name not in law.AT_LIMIT:
        return ()
    return ("inside_limit", "label_supported") if name in study.SUPPORTED else ("inside_limit",)


class DeclaredLaw:
    """The law a declared cell reads, with its exact truth.

    Parameters
    ----------
    name : str
        A key of :data:`tests.studies._design_width_longitudinal_law.DESIGNS`.
    """

    def __init__(self, name: str) -> None:
        self.design = law.DESIGNS[name]
        self.name = f"in_sample_design_width_longitudinal__{name}"

    def truth(self) -> dict[str, float]:
        """The truths of the design's contrast and of the mean under its plan of interest."""
        return {"contrast": law.truth(self.design), "level": law.levels(self.design)[0]}


def sample_seed(name: str, replicate: int) -> int:
    """The seed of one replication of one design."""
    return stream_seed(STUDY, "property_sample", name, replicate)


def _members(name: str) -> tuple[tuple[str, str, str], ...]:
    """The family, cell and role of every row that one fit of a design writes."""
    interval = interval_cell(name)
    return (
        *(() if interval is None else (interval,)),
        *((family, name, "positive") for family in label_cells(name)),
        *((("levels", name, DIAGNOSTIC_ROLE),) if name in law.AT_LIMIT else ()),
    )


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every cell, the label cells beside the interval cell of the same fits."""
    return tuple(
        PropertyCell(
            property=family,
            cell=cell,
            dgp=DeclaredLaw(name),
            outcome_learner=lambda: None,
            treatment_learner=lambda: None,
            n=design.rows,
            replicates=replicates_of(name),
            seed=sample_seed(name, 0),
            role=role,
            estimand="level" if family == "levels" else "contrast",
            fit_kwargs={"design": name},
        )
        for name, design in law.DESIGNS.items()
        for family, cell, role in _members(name)
    )


#: One key per fit: ``(design, replicate, requested)``.
_Key = tuple[str, int, int]


def _draw(key: _Key) -> pd.DataFrame:
    name, replicate, _ = key
    return law.draw(law.DESIGNS[name], sample_seed(name, replicate))


def _cells_of(key: _Key) -> list[str]:
    return [f"{family}/{cell}" for family, cell, _ in _members(key[0])]


def _cell_of(key: _Key) -> str:
    return _cells_of(key)[0]


def _replicate_of(key: _Key) -> int:
    return key[1]


def _fit_replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Every row that one fit writes."""
    name, replicate, requested = key
    design = law.DESIGNS[name]
    result = law.fit(design, frame)
    estimate = law.target(design, result)
    events = {
        "inside_limit": lambda: is_inside(estimate),
        "label_supported": lambda: is_supported(estimate),
        "names_width": lambda: names_width(estimate),
        "early_horizon": lambda: is_inside(estimate) and names_width(law.last(design, result)),
    }
    rows = []
    for family, cell, role in _members(name):
        level = family == "levels"
        row = replicate_row(
            property_name=family,
            cell=cell,
            role=role,
            replicate=replicate,
            n=design.rows,
            requested=requested,
            truth=law.levels(design)[0] if level else law.truth(design),
            estimate=law.level(design, result) if level else estimate,
            alpha=STUDY.margins.alpha,
        )
        if family in events:
            row["covered"] = int(events[family]())
        rows.append(row)
    return rows


def payloads(budget: int | None = None) -> list[_Key]:
    """Every replication key; ``budget`` caps each cell for a smoke run."""
    keys: list[_Key] = []
    for name in law.DESIGNS:
        declared = replicates_of(name)
        requested = declared if budget is None else min(budget, declared)
        keys += [(name, replicate, requested) for replicate in range(requested)]
    return keys


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every property replication; ``budget`` caps each cell for a smoke run."""
    outcomes = fit_properties(
        payloads(budget),
        _fit_replication,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
        draw=_draw,
    )
    rows = pd.DataFrame([row for result in outcomes for row in result])
    return rows.loc[:, list(REPLICATE_COLUMNS)].sort_values(
        ["property", "cell", "replicate"], ignore_index=True
    )


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The verdicts of every family; the twins and the levels are reported."""
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    calibration_verdicts(summary, margins=STUDY.margins, efficiency_band=None)
    calibrated = summary["property"] == CALIBRATION
    summary.loc[calibrated, "passed"] = summary.loc[calibrated, "passed"].astype(
        bool
    ) & summary.loc[calibrated, "bias_equivalent"].astype(bool)
    for family in ("narrow_past_limit", "twin_ratio", "levels"):
        groups = cell_groups(rows, family)
        for cell in sorted(groups):
            ratio = ratio_columns(summary, groups[cell], STUDY, family, cell, None)
            if family == "narrow_past_limit":
                mask = (summary["property"] == family) & (summary["cell"] == cell)
                summary.loc[mask, "passed"] = bool(ratio.high < NARROW_CEILING[cell])
    for family in ("inside_limit", "label_supported", *EVERY_FIT):
        coverage_limit_verdicts(summary, family=family, floor=SHARE_FLOOR)
    for family in EVERY_FIT:
        mask = summary["property"] == family
        passed = summary.loc[mask, "passed"].astype(bool) & (summary.loc[mask, "coverage"] == 1.0)
        summary.loc[mask, "passed"] = passed
        summary.loc[mask, "property_passed"] = bool(passed.all())
    reported_verdicts(summary, families=("twin_ratio", "levels"))
    return finish(summary, rates)


def tolerance_reading(summary: pd.DataFrame) -> pd.DataFrame:
    """The SE ratio of each paired design over that of its twin, with a joint 99% interval.

    Each standard error is read off the published 99% interval of the SE ratio, so the reading
    follows from the committed summary.  The design and its twin are drawn on different streams.
    The state that persists is read with the same multiplier and states no claim.

    Parameters
    ----------
    summary : pandas.DataFrame
        The output of :func:`summarize_properties`.

    Returns
    -------
    pandas.DataFrame
        One row a pair: ``ratio``, ``low``, ``high``, ``tolerance`` and ``past_tolerance``.  The
        tolerance of a reported pair is missing.
    """
    table = summary.set_index(["property", "cell"])
    level = STUDY.margins.confidence_level
    single = float(norm.ppf(0.5 + level / 2.0))
    joint = float(norm.ppf(1.0 - (1.0 - TOLERANCE_LEVEL) / (2.0 * len(law.PAIRED))))

    def read(family: str, cell: str) -> tuple[float, float]:
        row = table.loc[(family, cell)]
        ratio = float(row["se_ratio"])
        width = float(row["se_ratio_ci_upper"]) - float(row["se_ratio_ci_lower"])
        return ratio, width / (2.0 * single * ratio)

    out = []
    for name in (*law.PAIRED, *law.REPORTED):
        gated = name in law.PAIRED
        family, cell = (
            (CALIBRATION, f"{name}__correctly_specified")
            if gated
            else (
                "twin_ratio",
                name,
            )
        )
        wide, wide_error = read(family, cell)
        narrow, narrow_error = read("twin_ratio", f"{name}_twin")
        reach = joint * math.hypot(wide_error, narrow_error)
        ratio = wide / narrow
        tolerance = NAMED_TOLERANCE.get(name, TOLERANCE) if gated else math.nan
        high = ratio * math.exp(reach)
        out.append(
            {
                "design": name,
                "ratio": ratio,
                "low": ratio * math.exp(-reach),
                "high": high,
                "tolerance": tolerance,
                "past_tolerance": bool(high < tolerance),
            }
        )
    return pd.DataFrame(out)


def _calibration_rule() -> property_failures.FamilyRule:
    """The shared calibration rule with the bias clause."""
    rule = calibration_rule(efficiency_band=None)
    return property_failures.FamilyRule(
        families=rule.families,
        shared=rule.shared,
        clauses=(
            *rule.clauses,
            property_failures.bias_clause(
                "bias equivalent",
                kind="equivalent",
                applies=property_failures.roles("positive"),
            ),
        ),
    )


def _narrow_rule() -> property_failures.FamilyRule:
    """The upper end of a control's SE-ratio interval below its own ceiling."""

    def judge(ctx: Any, row: pd.Series, iv: Any) -> property_failures.Judged:
        ceiling = NARROW_CEILING[str(row["cell"])]
        return property_failures.Judged(ceiling - iv.high, bool(iv.high < ceiling))

    return property_failures.FamilyRule(
        families=frozenset({"narrow_past_limit"}),
        shared="summarize_properties",
        clauses=(
            property_failures.se_interval_clause(
                "se ratio below ceiling",
                which="se_ratio",
                judge=judge,
                seed=lambda ctx, row: stream_seed(
                    ctx.record, "narrow_past_limit", str(row["cell"])
                ),
                applies=property_failures.roles("control"),
            ),
        ),
    )


def _every_fit_rule(family: str) -> property_failures.FamilyRule:
    """The share floor, and the event on every completed fit.

    A lost fit gives no label.  It counts as a miss against the floor and does not read as a
    completed fit without the event.
    """
    rule = coverage_limit_rule(family, floor=SHARE_FLOOR, ceiling=None)

    def read(ctx: Any, row: pd.Series) -> property_failures.Judged:
        share = float(row["coverage"])
        return property_failures.Judged(share - 1.0, share == 1.0)

    return property_failures.FamilyRule(
        families=rule.families,
        shared="summarize_properties",
        clauses=(
            *rule.clauses,
            property_failures.Clause(
                "every completed fit",
                "S2",
                property_failures.roles("positive"),
                read,
                lambda ctx, row: [("completed fits", read(ctx, row))],
                imputation=property_failures.SUPPORT,
            ),
        ),
        group=rule.group,
    )


#: The failure accounting's declared rules.
PROPERTY_RULES = (
    _calibration_rule(),
    _narrow_rule(),
    coverage_limit_rule("inside_limit", floor=SHARE_FLOOR, ceiling=None),
    coverage_limit_rule("label_supported", floor=SHARE_FLOOR, ceiling=None),
    *(_every_fit_rule(family) for family in EVERY_FIT),
)

__all__ = [
    "CONTROL_REPLICATES",
    "EVENT_CONTROLS",
    "FAILURE_BOUND",
    "PAIRED_REPLICATES",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "REPLICATES",
    "declared_cells",
    "generate_property_rows",
    "summarize_properties",
    "tolerance_reading",
]

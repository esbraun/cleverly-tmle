"""Property families of ``in-sample-design-width-events``, and their verdicts.

Every design is fitted once a replicate, and every row of the design comes from that one fit.  Each
design runs :data:`REPLICATES`.

==========================  ==========  =========================================================
family                      role        rule
==========================  ==========  =========================================================
``interval_calibration``    positive    the 99% interval of SE / SD in .93 to 1.07, the exact 99%
                                        coverage interval in .92 to .98, and bias inside .25 SD
``narrow_past_limit``       control     the upper end of the SE / SD interval below
                                        :data:`NARROW_CEILING`
``label_supported``         positive    the lower exact limit of the share at least .99
``inside_limit``            positive    the same
``names_width``             positive    every completed fit holds the event, and the lower limit is
                                        at least .99 with every lost fit counted as a miss
``arm_means``               diagnostic  none
==========================  ==========  =========================================================

In the label families a row's ``covered`` column holds the event, and the published coverage is
its share.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _design_width_events_law as law
from tests.studies import canonical_in_sample_design_width_events as study
from tests.studies._design_width_law import fit, is_inside, is_supported, names_width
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

#: The replications of every design.
REPLICATES = 20_000
#: The families in which every completed fit must hold the event.
EVERY_FIT = ("names_width",)
#: What the upper end of each control's SE-ratio interval must fall below: the ratio that the limit
#: allows by its formula, ``1 - .02``.
NARROW_CEILING = dict.fromkeys(law.PAST_LIMIT, 0.98)
#: The least lower limit of a supported share and of a share inside the limit.
SHARE_FLOOR = 0.99

#: The draw-level statistic the accounting reports for each lost replicate.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS


def _members(name: str) -> tuple[tuple[str, str, str, str], ...]:
    """The family, cell, role and estimand of every row that one fit of a design writes."""
    if name in law.PAST_LIMIT:
        return (
            ("narrow_past_limit", name, "control", "ate"),
            ("names_width", name, "positive", "ate"),
        )
    return (
        (CALIBRATION, f"{name}__correctly_specified", "positive", "ate"),
        ("label_supported", name, "positive", "ate"),
        ("inside_limit", name, "positive", "ate"),
        *(("arm_means", f"{name}__{mean}", DIAGNOSTIC_ROLE, mean) for mean in ("ey1", "ey0")),
    )


class DeclaredLaw:
    """The law a declared cell reads, with its exact truth.

    Parameters
    ----------
    name : str
        A key of :data:`tests.studies._design_width_events_law.DESIGNS`.
    """

    def __init__(self, name: str) -> None:
        self.design = law.DESIGNS[name]
        self.name = f"in_sample_design_width_events__{name}"

    def truth(self) -> dict[str, float]:
        """The truth of the effect and of the two arm means."""
        zero, one = law.arm_means(self.design)
        return {"ate": one - zero, "ey1": one, "ey0": zero}


def sample_seed(name: str, replicate: int) -> int:
    """The seed of one replication of one design."""
    return stream_seed(STUDY, "property_sample", name, replicate)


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
            replicates=REPLICATES,
            seed=sample_seed(name, 0),
            role=role,
            estimand=estimand,
            fit_kwargs={"design": name},
        )
        for name, design in law.DESIGNS.items()
        for family, cell, role, estimand in _members(name)
    )


#: One key per fit: ``(design, replicate, requested)``.
_Key = tuple[str, int, int]


def _draw(key: _Key) -> pd.DataFrame:
    name, replicate, _ = key
    return law.draw(law.DESIGNS[name], sample_seed(name, replicate))


def _cells_of(key: _Key) -> list[str]:
    return [f"{family}/{cell}" for family, cell, _, _ in _members(key[0])]


def _cell_of(key: _Key) -> str:
    return _cells_of(key)[0]


def _replicate_of(key: _Key) -> int:
    return key[1]


def _fit_replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Every row that one fit writes."""
    name, replicate, requested = key
    result = fit(law.DESIGNS[name], frame)
    truth = DeclaredLaw(name).truth()
    events = {
        "label_supported": is_supported,
        "inside_limit": is_inside,
        "names_width": names_width,
    }
    rows = []
    for family, cell, role, estimand in _members(name):
        row = replicate_row(
            property_name=family,
            cell=cell,
            role=role,
            replicate=replicate,
            n=law.DESIGNS[name].rows,
            requested=requested,
            truth=truth[estimand],
            estimate=result[estimand],
            alpha=STUDY.margins.alpha,
        )
        if family in events:
            row["covered"] = int(events[family](result[estimand]))
        rows.append(row)
    return rows


def payloads(budget: int | None = None) -> list[_Key]:
    """Every replication key; ``budget`` caps each cell for a smoke run."""
    requested = REPLICATES if budget is None else min(budget, REPLICATES)
    return [(name, replicate, requested) for name in law.DESIGNS for replicate in range(requested)]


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
    """The verdicts of every family; the arm means are reported."""
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    calibration_verdicts(summary, margins=STUDY.margins, efficiency_band=None)
    calibrated = summary["property"] == CALIBRATION
    summary.loc[calibrated, "passed"] = summary.loc[calibrated, "passed"].astype(
        bool
    ) & summary.loc[calibrated, "bias_equivalent"].astype(bool)
    groups = cell_groups(rows, "narrow_past_limit")
    for cell in sorted(groups):
        ratio = ratio_columns(summary, groups[cell], STUDY, "narrow_past_limit", cell, None)
        mask = (summary["property"] == "narrow_past_limit") & (summary["cell"] == cell)
        summary.loc[mask, "passed"] = bool(ratio.high < NARROW_CEILING[cell])
    for family in ("label_supported", "inside_limit", *EVERY_FIT):
        coverage_limit_verdicts(summary, family=family, floor=SHARE_FLOOR)
    for family in EVERY_FIT:
        mask = summary["property"] == family
        passed = summary.loc[mask, "passed"].astype(bool) & (summary.loc[mask, "coverage"] == 1.0)
        summary.loc[mask, "passed"] = passed
        summary.loc[mask, "property_passed"] = bool(passed.all())
    reported_verdicts(summary, families=("arm_means",))
    return finish(summary, rates)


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
    """The upper end of a control's SE-ratio interval below :data:`NARROW_CEILING`."""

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
    coverage_limit_rule("label_supported", floor=SHARE_FLOOR, ceiling=None),
    coverage_limit_rule("inside_limit", floor=SHARE_FLOOR, ceiling=None),
    *(_every_fit_rule(family) for family in EVERY_FIT),
)

__all__ = [
    "EVERY_FIT",
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "REPLICATES",
    "declared_cells",
    "generate_property_rows",
    "summarize_properties",
]

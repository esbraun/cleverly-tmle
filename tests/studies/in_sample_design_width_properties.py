"""Property families of ``in-sample-design-width``, and their verdicts.

Every design is fitted once a replicate.  Its row in the family that reads its interval and its
rows in the label families come from that one fit.  A design at the limit runs
:data:`REPLICATES`, and a control or a reported design :data:`CONTROL_REPLICATES`.

==========================  ==========  =========================================================
family                      role        rule
==========================  ==========  =========================================================
``interval_calibration``    positive    the 99% interval of SE / SD in .93 to 1.07, the exact 99%
                                        coverage interval in .92 to .98, and bias inside .25 SD
``narrow_past_limit``       control     the upper end of the SE / SD interval below
                                        :data:`NARROW_CEILING`
``learned_rule_bias``       control     the lower end of the bias interval above .25 SD
``label_supported``         positive    the lower exact limit of the share at least .99
``inside_limit``            positive    the same
``names_width``             positive    the share is one: the lower limit at least
                                        :data:`EVERY_DRAW`
``arm_means``               diagnostic  none
``penalty_contrast``        diagnostic  none
==========================  ==========  =========================================================

In the three label families a row's ``covered`` column holds the event, and the published
coverage is its share.  ``site_100`` reads draws on which the library's test of the treatment
shares is silent, so its label can answer for the cluster cap.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _design_width_law as law
from tests.studies import canonical_in_sample_design_width as study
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
    signed_bias_rule,
    signed_bias_verdicts,
)
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
FAILURE_BOUND = study.FAILURE_BOUND
CALIBRATION = "interval_calibration"

#: The replications of each design at the limit.  At this size the pooled predictive rule of
#: :mod:`tests.studies.repeated_sizing` gives the 22 calibration cells a joint pass probability of
#: at least .98 on the pilot, and the product of each cell's own predictive chance is .99.  The
#: design test recomputes both.
REPLICATES = 20_000
#: The replications of every other design, whose ceilings lie far from their pilot reading.
CONTROL_REPLICATES = 8_000

#: What the upper end of each control's SE-ratio interval must fall below.
NARROW_CEILING = {
    "ols_tenth": 0.95,
    "logistic_tenth": 0.95,
    "ols_quarter": 0.93,
    "logistic_quarter": 0.93,
    "rare_products": 0.93,
    "whole_60": 0.95,
}
#: The least lower limit of a supported share and of a share inside the limit.
SHARE_FLOOR = 0.99
#: A floor that a share of one reaches at :data:`CONTROL_REPLICATES` and any miss does not.
EVERY_DRAW = 0.9993

#: The draw-level statistic the accounting reports for each lost replicate.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS


def replicates_of(name: str) -> int:
    """The declared replications of a design."""
    return REPLICATES if name in law.AT_LIMIT else CONTROL_REPLICATES


def interval_cell(name: str) -> tuple[str, str, str]:
    """The family, cell and role that read a design's interval."""
    if name in law.AT_LIMIT:
        return CALIBRATION, f"{name}__correctly_specified", "positive"
    if name in law.PENALTY:
        return "penalty_contrast", name, DIAGNOSTIC_ROLE
    if name == "learned_rule":
        return "learned_rule_bias", name, "control"
    return "narrow_past_limit", name, "control"


def label_cells(name: str) -> tuple[tuple[str, str], ...]:
    """The label families that read a design's label, each with the design's role in it."""
    if name in law.PENALTY:
        return ()
    if name in law.PAST_LIMIT:
        return (("names_width", "positive"),)
    if name in study.SUPPORTED:
        return (("label_supported", "positive"), ("inside_limit", "positive"))
    if name in study.SHARE_REPORTED:
        return (("label_supported", DIAGNOSTIC_ROLE), ("inside_limit", "positive"))
    return (("inside_limit", "positive"),)


#: The arm means that ``arm_means`` reports, with the arm each one reads.
ARM_MEANS = {"ey1": 1, "ey0": 0}


def arm_mean_cells(name: str) -> tuple[str, ...]:
    """The reported arm-mean cells of a design at the limit."""
    return tuple(f"{name}__{mean}" for mean in ARM_MEANS) if name in law.AT_LIMIT else ()


class DeclaredLaw:
    """The law a declared cell reads, with its exact truth.

    Parameters
    ----------
    name : str
        A key of :data:`tests.studies._design_width_law.DESIGNS`.
    """

    def __init__(self, name: str) -> None:
        self.design = law.DESIGNS[name]
        self.name = f"in_sample_design_width__{name}"

    def truth(self) -> dict[str, float]:
        """The truth of the design's estimand; a learned rule's varies by replicate."""
        if self.design.law == "blip":
            return {}
        zero, one = law.arm_means(self.design.law)
        return {"ate": one - zero, "ey1": one, "ey0": zero}


def sample_seed(name: str, replicate: int) -> int:
    """The seed of one replication of one design."""
    return stream_seed(STUDY, "property_sample", name, replicate)


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every cell, the label cells beside the interval cell of the same fits."""
    cells = []
    for name, design in law.DESIGNS.items():
        family, cell, role = interval_cell(name)
        members = [
            (family, cell, role),
            *((kind, name, r) for kind, r in label_cells(name)),
            *(("arm_means", mean, DIAGNOSTIC_ROLE) for mean in arm_mean_cells(name)),
        ]
        cells += [
            PropertyCell(
                property=kind,
                cell=label,
                dgp=DeclaredLaw(name),
                outcome_learner=lambda: None,
                treatment_learner=lambda: None,
                n=design.rows,
                replicates=replicates_of(name),
                seed=sample_seed(name, 0),
                role=its_role,
                estimand=(label.rsplit("__", 1)[1] if kind == "arm_means" else law.target(design)),
                fit_kwargs={"design": name},
            )
            for kind, label, its_role in members
        ]
    return tuple(cells)


#: One key per fit: ``(design, replicate, requested)``.
_Key = tuple[str, int, int]


def _draw(key: _Key) -> pd.DataFrame:
    name, replicate, _ = key
    return law.draw(law.DESIGNS[name], sample_seed(name, replicate))


#: The cells whose truth is a quantity of each replicate: the value of the rule it learned.
REPLICATE_TRUTH_CELLS = frozenset({"learned_rule"})


def replicate_truth(cell: str, replicate: int) -> float:
    """The exact value of the rule that one replicate of ``cell`` learned, redrawn and refitted."""
    if cell not in REPLICATE_TRUTH_CELLS:
        raise ValueError(f"{cell} has a truth that does not vary by replication")
    return law.replicate_truth(law.DESIGNS[cell], _draw((cell, replicate, CONTROL_REPLICATES)))


def _cell_of(key: _Key) -> str:
    family, cell, _ = interval_cell(key[0])
    return f"{family}/{cell}"


def _cells_of(key: _Key) -> list[str]:
    return [
        _cell_of(key),
        *(f"{family}/{key[0]}" for family, _ in label_cells(key[0])),
        *(f"arm_means/{cell}" for cell in arm_mean_cells(key[0])),
    ]


def _replicate_of(key: _Key) -> int:
    return key[1]


def _fit_replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    """The interval row and the label rows of one fit."""
    name, replicate, requested = key
    design = law.DESIGNS[name]
    result = law.fit(design, frame)
    estimate = result[law.target(design)]
    family, cell, role = interval_cell(name)
    row = replicate_row(
        property_name=family,
        cell=cell,
        role=role,
        replicate=replicate,
        n=design.rows,
        requested=requested,
        truth=law.replicate_truth(design, frame),
        estimate=estimate,
        alpha=STUDY.margins.alpha,
    )
    events = {
        "label_supported": law.is_supported(estimate),
        "inside_limit": law.is_inside(estimate),
        "names_width": law.names_width(estimate),
    }
    return [
        row,
        *(
            {**row, "property": kind, "cell": name, "role": its_role, "covered": int(events[kind])}
            for kind, its_role in label_cells(name)
        ),
        *(
            replicate_row(
                property_name="arm_means",
                cell=its_cell,
                role=DIAGNOSTIC_ROLE,
                replicate=replicate,
                n=design.rows,
                requested=requested,
                truth=law.arm_means(design.law)[arm],
                estimate=result[mean],
                alpha=STUDY.margins.alpha,
            )
            for its_cell, (mean, arm) in zip(arm_mean_cells(name), ARM_MEANS.items(), strict=False)
        ),
    ]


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
    """The verdicts of every family; the arm means and the penalty contrast are reported."""
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    calibration_verdicts(summary, margins=STUDY.margins, efficiency_band=None)
    calibrated = summary["property"] == CALIBRATION
    summary.loc[calibrated, "passed"] = summary.loc[calibrated, "passed"].astype(
        bool
    ) & summary.loc[calibrated, "bias_equivalent"].astype(bool)
    for family in ("narrow_past_limit", "penalty_contrast"):
        groups = cell_groups(rows, family)
        for cell in sorted(groups):
            ratio = ratio_columns(summary, groups[cell], STUDY, family, cell, None)
            if family == "narrow_past_limit":
                mask = (summary["property"] == family) & (summary["cell"] == cell)
                summary.loc[mask, "passed"] = bool(ratio.high < NARROW_CEILING[cell])
    signed_bias_verdicts(summary, families=("learned_rule_bias",), side=_upwards)
    coverage_limit_verdicts(summary, family="label_supported", floor=SHARE_FLOOR)
    coverage_limit_verdicts(summary, family="inside_limit", floor=SHARE_FLOOR)
    coverage_limit_verdicts(summary, family="names_width", floor=EVERY_DRAW)
    reported_verdicts(summary, families=("arm_means", "penalty_contrast"))
    return finish(summary, rates)


def _upwards(family: str, cell: str) -> int:
    """The declared side of the learned rule's bias: its value is read too high."""
    return 1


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


#: The failure accounting's declared rules.
PROPERTY_RULES = (
    _calibration_rule(),
    _narrow_rule(),
    signed_bias_rule("learned_rule_bias", _upwards),
    coverage_limit_rule("label_supported", floor=SHARE_FLOOR, ceiling=None),
    coverage_limit_rule("inside_limit", floor=SHARE_FLOOR, ceiling=None),
    coverage_limit_rule("names_width", floor=EVERY_DRAW, ceiling=None),
)

__all__ = [
    "CONTROL_REPLICATES",
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "REPLICATES",
    "declared_cells",
    "generate_property_rows",
    "summarize_properties",
]

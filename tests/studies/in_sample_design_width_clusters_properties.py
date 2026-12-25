"""Property families of ``in-sample-design-width-clusters``, and their verdicts.

Every design is fitted once a replicate, and all of its rows come from that fit.  A risk ratio and
an odds ratio are recorded on the log scale, where their standard error and interval are built.

========================  ===========  ==========================================================
family                    role         rule
========================  ===========  ==========================================================
``interval_calibration``  positive     the 99% interval of SE / SD in .93 to 1.07, the exact 99%
                                       coverage interval in .92 to .98, and bias inside .25 SD
``interval_calibration``  control      the shrunken-SE arm of each ATE: the SE / SD interval below
                                       .93
``narrow_past_limit``     control      the upper end of the SE / SD interval below
                                       :data:`NARROW_CEILING`
``label_supported``       diagnostic   none: ``covered`` holds the event that all five targets
                                       read supported under ``T12``
========================  ===========  ==========================================================
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from tests.parallel import STUDY_JOBS
from tests.studies import _design_width_clusters_law as law
from tests.studies import canonical_in_sample_design_width_clusters as study
from tests.studies.evidence import property_failures, property_verdicts
from tests.studies.evidence.properties import (
    REPLICATE_COLUMNS,
    PropertyCell,
    replicate_row,
)
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    calibration_rule,
    calibration_verdicts,
    cell_groups,
    finish,
    ratio_columns,
    reported_verdicts,
)
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
FAILURE_BOUND = study.FAILURE_BOUND
CALIBRATION = "interval_calibration"
NARROW = "narrow_past_limit"
LABEL = "label_supported"

#: The replications of each design at the edge.  The design test recomputes from the committed
#: pilot that the misses of every gated reading of the study sum to at most .10.
REPLICATES = 28_000
#: The replications of the wide control, whose ceiling lies far from its pilot reading.
CONTROL_REPLICATES = 8_000
#: What the upper end of the wide control's SE-ratio interval must fall below, by cell.
NARROW_CEILING = {"j68_wide": 0.95}
#: The factor of the shrunken-SE control of each ATE.
SHRUNKEN_SE_FACTOR = 0.70
CRITICAL = float(norm.ppf(1.0 - STUDY.margins.alpha / 2.0))

#: The draw-level statistic the accounting reports for each lost replicate.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS


def replicates_of(name: str) -> int:
    """The declared replications of a design."""
    return REPLICATES if name in law.EDGE else CONTROL_REPLICATES


def members(name: str) -> tuple[tuple[str, str, str, str], ...]:
    """The family, cell, role and target of every row that one fit of a design fills."""
    if name in law.WIDE:
        return ((NARROW, name, "control", "ate"),)
    return (
        *(
            (CALIBRATION, f"{name}__{target}__correctly_specified", "positive", target)
            for target in law.TARGETS
        ),
        (CALIBRATION, f"{name}__ate__shrunken_se_control", "control", "ate"),
        (LABEL, name, DIAGNOSTIC_ROLE, "ate"),
    )


class DeclaredLaw:
    """The law a declared cell reads, with its exact truth.

    Parameters
    ----------
    name : str
        A key of :data:`tests.studies._design_width_clusters_law.DESIGNS`.
    """

    def __init__(self, name: str) -> None:
        self.design = law.DESIGNS[name]
        self.name = f"in_sample_design_width_clusters__{name}"

    def truth(self) -> dict[str, float]:
        """The truth of each target on the scale of its rows: the log scale of a ratio."""
        return {target: law.scaled_truth(target) for target in law.TARGETS}


def sample_seed(name: str, replicate: int) -> int:
    """The seed of one replication of one design."""
    return stream_seed(STUDY, "property_sample", name, replicate)


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every cell; the cells of one design read the same fits."""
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
            estimand=target,
            fit_kwargs={"design": name},
        )
        for name, design in law.DESIGNS.items()
        for family, cell, role, target in members(name)
    )


#: One key per fit: ``(design, replicate, requested)``.
_Key = tuple[str, int, int]


def _draw(key: _Key) -> pd.DataFrame:
    name, replicate, _ = key
    return law.draw(law.DESIGNS[name], sample_seed(name, replicate))


def _cells_of(key: _Key) -> list[str]:
    return [f"{family}/{cell}" for family, cell, _, _ in members(key[0])]


def _cell_of(key: _Key) -> str:
    return _cells_of(key)[0]


def _replicate_of(key: _Key) -> int:
    return key[1]


def shrunken(row: dict[str, Any]) -> dict[str, Any]:
    """An interval row with its standard error multiplied by :data:`SHRUNKEN_SE_FACTOR`."""
    std_error = SHRUNKEN_SE_FACTOR * row["std_error"]
    return {
        **row,
        "std_error": std_error,
        "covered": int(abs(row["estimate"] - row["truth"]) <= CRITICAL * std_error),
        "rejected": int(abs(row["estimate"]) > CRITICAL * std_error),
    }


def _fit_replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Every row of one fit."""
    name, replicate, requested = key
    design = law.DESIGNS[name]
    result = law.fit(design, frame)
    rows = []
    for family, cell, role, target in members(name):
        row = replicate_row(
            property_name=family,
            cell=cell,
            role=role,
            replicate=replicate,
            n=design.rows,
            requested=requested,
            truth=law.TRUTH[target],
            estimate=result[target],
            alpha=STUDY.margins.alpha,
        )
        row["estimate"], row["truth"] = law.reading(result[target], target)
        if cell.endswith("shrunken_se_control"):
            row = shrunken(row)
        elif family == LABEL:
            row["covered"] = int(law.is_supported(result))
        rows.append(row)
    return rows


def payloads(budget: int | None = None) -> list[_Key]:
    """Every replication key; ``budget`` caps each design for a smoke run."""
    keys: list[_Key] = []
    for name in law.DESIGNS:
        declared = replicates_of(name)
        requested = declared if budget is None else min(budget, declared)
        keys += [(name, replicate, requested) for replicate in range(requested)]
    return keys


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every property replication; ``budget`` caps each design for a smoke run."""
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
    """The verdicts of the two gated families; the supported share is reported."""
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    calibration_verdicts(summary, margins=STUDY.margins, efficiency_band=None)
    positive = (summary["property"] == CALIBRATION) & (summary["role"] == "positive")
    summary.loc[positive, "passed"] = summary.loc[positive, "passed"].astype(bool) & summary.loc[
        positive, "bias_equivalent"
    ].astype(bool)
    groups = cell_groups(rows, NARROW)
    for cell in sorted(groups):
        ratio = ratio_columns(summary, groups[cell], STUDY, NARROW, cell, None)
        mask = (summary["property"] == NARROW) & (summary["cell"] == cell)
        summary.loc[mask, "passed"] = bool(ratio.high < NARROW_CEILING[cell])
    reported_verdicts(summary, families=(LABEL,))
    return finish(summary, rates)


def design_verdicts(summary: pd.DataFrame) -> dict[str, bool]:
    """Whether every gated cell of each design passed, as ``studied_clusters`` reads it.

    ``summary`` is the published ``properties.csv``, whose verdicts already count lost replicates.
    The output of :func:`summarize_properties` does not.
    """
    passed = {
        (str(row["property"]), str(row["cell"])): bool(row["passed"])
        for _, row in summary.iterrows()
    }
    return {
        name: all(
            passed[family, cell]
            for family, cell, role, _ in members(name)
            if role != DIAGNOSTIC_ROLE
        )
        for name in law.DESIGNS
    }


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
    """The upper end of the wide control's SE-ratio interval below its ceiling."""

    def judge(ctx: Any, row: pd.Series, iv: Any) -> property_failures.Judged:
        ceiling = NARROW_CEILING[str(row["cell"])]
        return property_failures.Judged(ceiling - iv.high, bool(iv.high < ceiling))

    return property_failures.FamilyRule(
        families=frozenset({NARROW}),
        shared="summarize_properties",
        clauses=(
            property_failures.se_interval_clause(
                "se ratio below ceiling",
                which="se_ratio",
                judge=judge,
                seed=lambda ctx, row: stream_seed(ctx.record, NARROW, str(row["cell"])),
                applies=property_failures.roles("control"),
            ),
        ),
    )


#: The failure accounting's declared rules.
PROPERTY_RULES = (_calibration_rule(), _narrow_rule())


def ratio_spread(errors: np.ndarray, std_errors: np.ndarray) -> float:
    """The per-draw relative SD of the ratio of the mean standard error to the SD of the errors.

    The ratio over ``R`` draws has relative standard error ``ratio_spread / sqrt(R)``, from the
    influence of one draw on the log ratio.
    """
    centred = errors - errors.mean()
    variance = float(np.mean(centred**2))
    influence = std_errors / std_errors.mean() - 1.0 - (centred**2 / variance - 1.0) / 2.0
    return float(influence.std())


__all__ = [
    "CONTROL_REPLICATES",
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "REPLICATES",
    "declared_cells",
    "design_verdicts",
    "generate_property_rows",
    "summarize_properties",
]

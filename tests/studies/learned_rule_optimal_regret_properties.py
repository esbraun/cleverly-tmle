"""Repeated-sampling properties of the optimal rule's interval with its regret allowance.

One draw of a setting fits once and writes a row for each reported parameter, and on
``covariates_20`` the two controls of ``allowance_necessity``, which read the same estimate and
standard error with another interval
(:mod:`tests.studies.learned_rule_optimal_regret` declares the families and their red readings).

Every coverage reads the reported interval, whose ends are not symmetric about the estimate. A
draw's sample seed is ``stream_seed(record, "property_sample", "fit", setting, replicate,
*suffix)`` and its fold seed the same with ``"fold_partition"``. Rule L3 sets the suffix, which
moves a setting whose own sample seeds collide.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _learned_rule_optimal_regret_law as law
from tests.studies import learned_rule_optimal_regret as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS, cell_groups, control_row
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    diagnostic_rows_state_no_verdict,
    finish,
)
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed

base = law.base
STUDY = study.STUDY

#: The setting's draws, for rule L3: seeds need only differ within a setting, because two settings
#: are never read jointly.
PROPERTY_DRAWS = tuple(
    base.PropertyDraw("fit", setting, replicates, setting)
    for setting, replicates in study.CELL_REPLICATES.items()
)

#: The columns every property row carries beside the shared schema. ``ci_upper`` is the upper end of
#: the reported interval, on a control's row too.
ROW_COLUMNS = (*study.HARNESS_COLUMNS, "ci_upper")

#: The descriptive columns of the summary. No verdict reads them.
#:
#: - ``coverage_without``: the coverage of the interval without the allowance;
#: - ``learned_coverage``, ``learned_se_ratio``: the coverage of that interval and the SE ratio,
#:   both for the value of the fit's own fold rules;
#: - ``missed_above``, ``missed_below``: the shares of draws whose target lies above and below the
#:   interval that the row's coverage reads, which always holds the estimate;
#: - ``regret_in_se``, ``allowance_in_se``: the mean true regret and the mean allowance over the
#:   mean standard error;
#: - ``copied_share``: the share of draws whose standard error is 0, because every fold's rule gives
#:   every row the comparator's arm;
#: - ``mean_unsettled``: the mean share of unsettled rows;
#: - ``settled_share``, ``settled_coverage``: the share of draws with at most
#:   :data:`SETTLED_ROWS` of their rows unsettled and an allowance of at most
#:   :data:`SETTLED_ALLOWANCE` standard errors, and the coverage in those draws.
SUMMARY_COLUMNS = (
    "coverage_without",
    "learned_coverage",
    "learned_se_ratio",
    "missed_above",
    "missed_below",
    "regret_in_se",
    "allowance_in_se",
    "copied_share",
    "mean_unsettled",
    "settled_share",
    "settled_coverage",
)
SETTLED_ROWS = 0.35
SETTLED_ALLOWANCE = 0.8

#: ``(setting, replicate, requested, sample seed, fold seed)``.
Key = tuple[str, int, int, int, int]


def suffixes(record: StudyRecord) -> dict[tuple[str, str], tuple[Any, ...]]:
    """The rule-L3 suffix of every setting of ``record``."""
    return base.seed_labels(record, study.PRIMARY_REPLICATES, PROPERTY_DRAWS)


def payloads(
    budget: int | None = None, *, record: StudyRecord = STUDY, settings: tuple[str, ...] = ()
) -> list[Key]:
    """Every key of the run, or at most ``budget`` draws of each setting."""
    resolved = suffixes(record)
    out = []
    for spec in PROPERTY_DRAWS:
        if settings and spec.label not in settings:
            continue
        requested = spec.replicates if budget is None else min(budget, spec.replicates)
        for replicate in range(requested):
            sample, fold = (
                stream_seed(
                    record, stream, "fit", spec.label, replicate, *resolved["fit", spec.label]
                )
                for stream in ("property_sample", "fold_partition")
            )
            out.append((spec.label, replicate, requested, sample, fold))
    return out


def shard_payloads(shard: tuple[int, int], budget: int | None = None) -> list[Key]:
    """Shard ``(index, total)``: the ``index``-th contiguous replicate block of every setting."""
    index, total = shard
    if not 1 <= index <= total:
        raise ValueError(f"shard {index}/{total} is not one of 1/{total} to {total}/{total}")
    return [key for key in payloads(budget) if key[1] * total // key[2] == index - 1]


def _cell_of(key: Key) -> str:
    return key[0]


def _replicate_of(key: Key) -> int:
    return key[1]


def shard_checkpoints(
    shard: tuple[int, int] | None, budget: int | None = None
) -> list[tuple[str, str, int]]:
    """The ``(label, cell, replicate)`` of every property checkpoint of one shard, or the run."""
    keys = payloads(budget) if shard is None else shard_payloads(shard, budget)
    return [("properties", _cell_of(key), _replicate_of(key)) for key in keys]


def cells_of(setting: str) -> list[str]:
    """Every ``property/cell`` one draw of ``setting`` writes."""
    out = [
        f"{study.FAMILY_OF[setting]}/{setting}__{tag}"
        for tag in law.reading_tags(law.CELLS[setting])
    ]
    if setting == study.CONTROL_SETTING:
        out += [f"{study.NECESSITY}/{cell}" for cell in study.NECESSITY_CELLS]
    return out


def draw_rows(setting: str, fitted: law.Measured, where: tuple[int, int]) -> list[dict[str, Any]]:
    """The rows one draw of ``setting`` writes."""
    replicate, requested = where
    family = study.FAMILY_OF[setting]

    def row(name: str, role: str, item: law.Reading, covered: bool, shown: str) -> dict[str, Any]:
        out = control_row(
            property_name=shown,
            cell=name,
            replicate=replicate,
            n=law.CELLS[setting].sample.n,
            requested=requested,
            truth=item.truth,
            estimate=item.estimate,
            standard_error=item.std_error,
            critical=base.CRITICAL,
            role=role,
        )
        # ``control_row`` reads a symmetric interval, and the reported one is not.
        out["covered"] = int(covered)
        if item.withheld:
            out.update(covered=0, rejected=0)
        return out | study.harness_columns(fitted, item) | {"ci_upper": item.high}

    role = DIAGNOSTIC_ROLE if family in study.REPORTED else "positive"
    rows = [
        row(f"{setting}__{tag}", role, item, item.covered, family)
        for tag, item in fitted.readings.items()
    ]
    if setting == study.CONTROL_SETTING:
        item = fitted.readings["value"]
        for name in study.NECESSITY_CELLS:
            without = name.endswith(study.NO_ALLOWANCE)
            covered = item.covered_without if without else item.covered_wrong_side
            rows.append(row(name, "control", item, covered, study.NECESSITY))
    return rows


def _draw(key: Key) -> pd.DataFrame:
    return law.draw(law.CELLS[key[0]], key[3])


def _replication(key: Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    setting, replicate, requested, _, fold_seed = key
    return draw_rows(
        setting, law.measured(law.CELLS[setting], frame, fold_seed), (replicate, requested)
    )


FAILURE_BOUND = 0.01
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS


def _validate(rows: pd.DataFrame) -> str | None:
    return law.shared.invalid_delivery(rows, ROW_COLUMNS)


def _fit(keys: list[Key], n_jobs: int) -> pd.DataFrame:
    outcomes = fit_properties(
        keys,
        _replication,
        cells_of=lambda key: cells_of(key[0]),
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
        draw=_draw,
        seed_of=lambda key: key[3],
        extra=_validate,
    )
    for batch in outcomes:
        law.shared.require_delivery(batch, ROW_COLUMNS)
    rows = pd.DataFrame([row for records in outcomes for row in records])
    return rows.loc[:, [*REPLICATE_COLUMNS, *ROW_COLUMNS]]


def generate_property_rows(
    *, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY, cap: int | None = None
) -> pd.DataFrame:
    """Fit every property draw and return one row per cell and replication.

    ``record`` and ``cap`` exist for a check on a throwaway record. The declared run passes
    neither.
    """
    return _fit(payloads(cap, record=record), n_jobs)


def generate_shard_rows(
    shard: tuple[int, int], *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> pd.DataFrame:
    """Fit one shard's draws (:func:`shard_payloads`), for a run split across machines."""
    return _fit(shard_payloads(shard, budget), n_jobs)


# ------------------------------------------------------------------------- the verdicts


def coverage_floor() -> float:
    """The floor of every coverage gate, and the ceiling of the coverage control."""
    return STUDY.margins.calibration_coverage[0]


def row_passes(family: str, row: pd.Series) -> bool:
    """The verdict of one gated summary row, by the rule its family declares."""
    floor, ceiling = STUDY.margins.calibration_coverage
    if family == study.NECESSITY:
        return bool(law.shared.coverage_upper(row) < floor)
    passed = row["coverage_ci_lower"] >= floor
    if family == study.COVERAGE:
        passed = passed and law.shared.coverage_upper(row) <= ceiling
    return bool(passed)


def describe(group: pd.DataFrame) -> dict[str, float]:
    """The :data:`SUMMARY_COLUMNS` of one cell's rows."""
    numbers = {
        name: group[name].to_numpy(dtype=float)
        for name in (
            "truth",
            "learned_truth",
            "estimate",
            "std_error",
            "allowance",
            "unsettled",
            "covered",
            "covered_without",
            "learned_covered",
            "ci_upper",
        )
    }
    std_error, allowance = numbers["std_error"], numbers["allowance"]
    error = numbers["estimate"] - numbers["learned_truth"]
    missed = (numbers["covered"] < 0.5) & (group.get("withheld", 0) == 0)
    above = missed & (numbers["truth"] > numbers["estimate"])
    settled = (numbers["unsettled"] <= SETTLED_ROWS) & (allowance <= SETTLED_ALLOWANCE * std_error)
    return law.shared.shown_statistics(group, STUDY) | {
        "coverage_without": float(numbers["covered_without"].mean()),
        "learned_coverage": float(numbers["learned_covered"].mean()),
        "learned_se_ratio": (
            float(std_error.mean() / np.std(error, ddof=1)) if len(error) > 1 else np.nan
        ),
        "missed_above": float(np.mean(above)),
        "missed_below": float(np.mean(missed & ~above)),
        "regret_in_se": float(
            np.mean(np.abs(numbers["truth"] - numbers["learned_truth"])) / std_error.mean()
        ),
        "allowance_in_se": float(allowance.mean() / std_error.mean()),
        "copied_share": float(np.mean(std_error <= law.shared.COPIED_SE)),
        "mean_unsettled": float(numbers["unsettled"].mean()),
        "settled_share": float(settled.mean()),
        "settled_coverage": (
            float(numbers["covered"][settled].mean()) if settled.any() else np.nan
        ),
    }


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The verdict of each gated cell, and the reading of each reported one."""
    columns = SUMMARY_COLUMNS
    if "withheld" in rows:
        error = _validate(rows)
        if error:
            raise ValueError(error)
        columns = (*columns, *law.shared.SHOWN_COLUMNS)
    summary, rates = apply_shared_verdicts(rows, STUDY, extra_columns=columns, rate_labels=())
    for family in study.PROPERTY_CELLS:
        for cell, group in cell_groups(rows, family).items():
            mask = (summary["property"] == family) & (summary["cell"] == cell)
            for column, value in describe(group).items():
                summary.loc[mask, column] = value
            if family not in study.REPORTED:
                summary.loc[mask, "passed"] = row_passes(family, summary.loc[mask].iloc[0])
    diagnostic_rows_state_no_verdict(summary)
    return finish(summary, rates)


# --------------------------------------------------------------- the failure accounting


def _positive(ctx: pf.Context, row: pd.Series) -> bool:
    return row["role"] == "positive"


#: The declared rules of the failure accounting. The reported families read no margin.
PROPERTY_RULES = (
    pf.FamilyRule(
        families=frozenset({study.COVERAGE}),
        shared="row_passes",
        clauses=(
            law.shared.delivery_clause(
                "coverage in calibration band",
                statistic="S2",
                judge=pf.band_judge(lambda ctx: ctx.margins.calibration_coverage),
                applies=_positive,
            ),
        ),
    ),
    pf.FamilyRule(
        families=frozenset({study.LARGE_SAMPLE}),
        shared="row_passes",
        clauses=(
            pf.proportion_clause(
                "coverage at or above the floor",
                statistic="S2",
                judge=pf.floor_judge(lambda ctx: ctx.margins.calibration_coverage[0]),
                applies=_positive,
            ),
        ),
    ),
    pf.FamilyRule(
        families=frozenset({study.NECESSITY}),
        shared="row_passes",
        clauses=(
            law.shared.delivery_clause(
                "coverage of the altered interval below the floor",
                statistic="S2",
                judge=pf.below_judge(lambda ctx: ctx.margins.calibration_coverage[0]),
                applies=lambda ctx, row: True,
            ),
        ),
    ),
)

#: The size of the property differential. Every extra column of every cell is one perturbation and
#: each summarizes every row, so it reads one cell of each kind of gate at a capped size.
DIFFERENTIAL_BUDGET = 1_000


def differential_cells() -> frozenset[str]:
    """The replication cells the property differential reads: each kind of gate of each family."""
    return frozenset(
        {
            f"{study.COVERAGE}/covariates_20__value",
            f"{study.COVERAGE}/covariates_10_500_rows__value",
            f"{study.LARGE_SAMPLE}/covariates_40_10000_rows__value",
            f"{study.COMPOSITIONS}/contrasts_reversed__none",
            f"{study.LIMITS}/bic_learner__none",
            *(f"{study.NECESSITY}/{cell}" for cell in study.NECESSITY_CELLS),
        }
    )

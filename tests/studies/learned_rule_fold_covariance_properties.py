"""Repeated-sampling properties of a learned rule's interval with the covariance between folds.

One draw of a setting fits once and writes a row for each reading it feeds: the reported value and
contrasts, ``result.contrast()`` where the study reads it, and, on ``no_effect``, the controls of
``term_necessity`` with another standard error beside the same estimate
(:mod:`tests.studies.learned_rule_fold_covariance` declares the families and their red readings).

Every statistic reads the error ``estimate - truth`` of each row, because the target is the value
of the fit's own rules. A draw's sample seed is
``stream_seed(record, "property_sample", "fit", setting, replicate, *suffix)`` and its fold seed
the same with ``"fold_partition"``. Rule L3 sets the suffix, which moves a setting whose own
sample seeds collide.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cleverly.inference.multiplier import sidak_critical_value
from tests.parallel import STUDY_JOBS
from tests.studies import _learned_rule_fold_covariance_law as law
from tests.studies import learned_rule_fold_covariance as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS, cell_groups, control_row
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    diagnostic_rows_state_no_verdict,
    finish,
    ratio_columns,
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

#: The columns every property row carries beside the shared schema. ``jointly_covered`` is whether
#: the simultaneous band of the strata's or the levels' values holds every target of the draw, on
#: those settings' value rows.
ROW_COLUMNS = (*study.HARNESS_COLUMNS, "jointly_covered")

#: The descriptive columns of the summary: the coverage of the curve's interval alone, the share of
#: copied rows, the SE ratio of the other rows, and the band's coverage. No verdict reads them.
SUMMARY_COLUMNS = ("curve_coverage", "copied_share", "se_ratio_not_copied", "joint_coverage")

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
        f"{study.family_of(setting, tag)}/{setting}__{tag}"
        for tag in law.reading_tags(law.CELLS[setting])
    ]
    if setting in study.CALLED:
        out += [f"{study.CALLS}/{setting}__{tag}" for tag in law.KNOWN]
    if setting == "no_effect":
        out += [f"{study.NECESSITY}/{cell}" for cell in study.NECESSITY_CELLS]
    return out


def draw_rows(setting: str, fitted: law.Measured, where: tuple[int, int]) -> list[dict[str, Any]]:
    """The rows one draw of ``setting`` writes."""
    replicate, requested = where
    cell = law.CELLS[setting]
    joint = np.nan
    if cell.composition in ("strata", "levels"):
        size = sum(tag.startswith("value") for tag in fitted.readings)
        joint = float(fitted.jointly_covered(sidak_critical_value(size, STUDY.margins.alpha)))

    def row(
        family: str, name: str, role: str, item: law.Reading, std_error: float, covered: Any = None
    ) -> dict[str, Any]:
        out = control_row(
            property_name=family,
            cell=name,
            replicate=replicate,
            n=cell.n,
            requested=requested,
            truth=item.truth,
            estimate=item.estimate,
            standard_error=std_error,
            critical=base.CRITICAL,
            role=role,
        )
        if covered is not None:
            out["covered"] = int(covered)
        if item.withheld:
            out.update(covered=0, rejected=0)
        value = name.split("__")[1].startswith("value")
        return (
            out
            | study.harness_columns(fitted, item)
            | {"jointly_covered": joint if value else np.nan}
        )

    rows = []
    for tag, item in fitted.readings.items():
        family = study.family_of(setting, tag)
        role = DIAGNOSTIC_ROLE if family in study.REPORTED else "positive"
        rows.append(row(family, f"{setting}__{tag}", role, item, item.std_error, item.covered))
    if setting in study.CALLED:
        for tag, item in fitted.calls.items():
            rows.append(
                row(
                    study.CALLS,
                    f"{setting}__{tag}",
                    "positive",
                    item,
                    item.std_error,
                    item.covered,
                )
            )
    if setting == "no_effect":
        for name in study.NECESSITY_CELLS:
            _, tag, kind = name.split("__")
            item = fitted.readings[tag]
            alternative = (
                item.curve_std_error if kind == study.CURVE_ALONE else item.squared_std_error
            )
            rows.append(
                row(
                    study.NECESSITY,
                    name,
                    "control",
                    item,
                    alternative,
                    # A copied contrast has the interval [0, 0] under either variance.
                    item.covered if item.copied else None,
                )
            )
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
    return law.invalid_delivery(rows, ROW_COLUMNS)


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
        law.require_delivery(batch, ROW_COLUMNS)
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


def row_passes(family: str, cell: str, row: pd.Series) -> bool:
    """The verdict of one gated summary row, by the rule its family declares."""
    floor, ceiling = STUDY.margins.calibration_coverage
    low, high = STUDY.margins.calibration_se_ratio
    if family == study.NECESSITY:
        if study.reads_se_ratio(family, cell):
            return bool(row["se_ratio_ci_lower"] > high)
        return bool(law.coverage_upper(row) < floor)
    passed = row["coverage_ci_lower"] >= floor
    if family == study.SETTLED:
        passed = passed and law.coverage_upper(row) <= ceiling
    if study.reads_se_ratio(family, cell):
        passed = passed and low <= row["se_ratio_ci_lower"] and row["se_ratio_ci_upper"] <= high
    return bool(passed)


def describe(group: pd.DataFrame) -> dict[str, float]:
    """The :data:`SUMMARY_COLUMNS` of one cell's rows."""
    error = (group["estimate"] - group["truth"]).to_numpy(dtype=float)
    copied = group["copied"].to_numpy(dtype=float) > 0.5
    half = base.CRITICAL * group["curve_std_error"].to_numpy(dtype=float)
    kept = group.loc[~copied]
    spread = float(np.std(error[~copied], ddof=1)) if len(kept) > 1 else np.nan
    return law.shown_statistics(group, STUDY) | {
        "curve_coverage": float(
            np.mean(
                (np.abs(error) <= half + law.COPIED_TOLERANCE) & (group.get("withheld", 0) == 0)
            )
        ),
        "copied_share": float(np.mean(copied)),
        "se_ratio_not_copied": float(kept["std_error"].mean()) / spread if spread else np.nan,
        "joint_coverage": float(group["jointly_covered"].mean()),
    }


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The verdict of each gated cell, and the reading of each reported one."""
    columns = SUMMARY_COLUMNS
    if "withheld" in rows:
        error = _validate(rows)
        if error:
            raise ValueError(error)
        columns = (*columns, *law.SHOWN_COLUMNS)
    summary, rates = apply_shared_verdicts(rows, STUDY, extra_columns=columns, rate_labels=())
    for family in study.PROPERTY_CELLS:
        for cell, group in cell_groups(rows, family).items():
            ratio_columns(summary, group, STUDY, family, cell, None)
            mask = (summary["property"] == family) & (summary["cell"] == cell)
            for column, value in describe(group).items():
                summary.loc[mask, column] = value
            if family not in study.REPORTED:
                summary.loc[mask, "passed"] = row_passes(family, cell, summary.loc[mask].iloc[0])
    diagnostic_rows_state_no_verdict(summary)
    return finish(summary, rates)


def losing_contrasts(summary: pd.DataFrame) -> tuple[str, ...]:
    """The composition contrasts whose coverage interval lies wholly below the floor.

    This diagnostic uses delivered coverage and sets no support label.
    """
    mask = summary["property"] == study.COMPOSITION_CONTRASTS
    below = summary["coverage_ci_upper"] < coverage_floor()
    return tuple(summary.loc[mask & below, "cell"])


# --------------------------------------------------------------- the failure accounting


def _seed(ctx: pf.Context, row: pd.Series) -> int:
    return stream_seed(ctx.record, str(row["property"]), str(row["cell"]))


def _gated(ctx: pf.Context, row: pd.Series) -> bool:
    return row["role"] == "positive"


def _ratio(ctx: pf.Context, row: pd.Series) -> bool:
    return study.reads_se_ratio(str(row["property"]), str(row["cell"]))


def _positive_ratio(ctx: pf.Context, row: pd.Series) -> bool:
    return _gated(ctx, row) and _ratio(ctx, row)


FLOOR_CLAUSE = pf.proportion_clause(
    "coverage at or above the floor",
    statistic="S2",
    judge=pf.floor_judge(lambda ctx: ctx.margins.calibration_coverage[0]),
    applies=_gated,
)
RATIO_CLAUSE = pf.se_interval_clause(
    "se ratio in calibration band",
    which="se_ratio",
    judge=pf.band_judge(lambda ctx: ctx.margins.calibration_se_ratio),
    seed=_seed,
    applies=_positive_ratio,
)

#: The declared rules of the failure accounting. The reported families read no margin.
PROPERTY_RULES = (
    pf.FamilyRule(
        families=frozenset({study.SETTLED}),
        shared="row_passes",
        clauses=(
            law.delivery_clause(
                "coverage in calibration band",
                statistic="S2",
                judge=pf.band_judge(lambda ctx: ctx.margins.calibration_coverage),
                applies=_gated,
            ),
            RATIO_CLAUSE,
        ),
    ),
    pf.FamilyRule(
        families=frozenset({study.UNSETTLED, study.CALLS, study.RULE_LEARNERS, study.COMPOSITIONS}),
        shared="row_passes",
        clauses=(FLOOR_CLAUSE, RATIO_CLAUSE),
    ),
    pf.FamilyRule(
        families=frozenset({study.NECESSITY}),
        shared="row_passes",
        clauses=(
            law.delivery_clause(
                "curve-alone coverage below the floor",
                statistic="S2",
                judge=pf.below_judge(lambda ctx: ctx.margins.calibration_coverage[0]),
                applies=lambda ctx, row: not _ratio(ctx, row),
            ),
            pf.se_interval_clause(
                "squared-transfer se ratio above the band",
                which="se_ratio",
                judge=pf.above_judge(lambda ctx: ctx.margins.calibration_se_ratio[1]),
                seed=_seed,
                applies=_ratio,
            ),
        ),
    ),
)

#: The size of the property differential. Every extra column of every cell is one perturbation and
#: each summarizes every row, so it reads a few cells of each family at a capped size.
DIFFERENTIAL_BUDGET = 1_000


def differential_cells() -> frozenset[str]:
    """The replication cells the property differential reads: each kind of gate of each family."""
    return frozenset(
        {
            f"{study.SETTLED}/settled__value",
            f"{study.SETTLED}/settled_20_covariates__none",
            f"{study.UNSETTLED}/no_effect__none",
            f"{study.UNSETTLED}/no_effect_500_rows__all",
            f"{study.CALLS}/no_effect__none",
            f"{study.RULE_LEARNERS}/ep_learner__value",
            f"{study.COMPOSITIONS}/strata__value",
            f"{study.COMPOSITION_CONTRASTS}/strata__none_w2_0",
            f"{study.LIMITS}/bic_10_folds__none",
            f"{study.NECESSITY}/no_effect__value__{study.CURVE_ALONE}",
            f"{study.NECESSITY}/no_effect__value__{study.SQUARED_TRANSFERS}",
        }
    )

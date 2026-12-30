"""Attempt-level properties, including the primary's shown-interval reading."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _learned_regimen_fold_covariance_law as law
from tests.studies import learned_regimen_fold_covariance as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import replication
from tests.studies.evidence.inference import standardized_bias_verdict
from tests.studies.evidence.properties import REPLICATE_COLUMNS, require_accounted
from tests.studies.evidence.property_verdicts import SAMPLE_WITNESS, finish
from tests.studies.evidence.registry import StudyRecord

Key = tuple[str, int, int, StudyRecord]
STUDY = study.STUDY
PROPERTY_WITNESS = SAMPLE_WITNESS
# A refusal is an observed attempt. No allowance for losing a row.
FAILURE_BOUND = 0.0
FAMILY = {name: family for family, names in STUDY.property_cells.items() for name in names}
COLUMNS = (
    *REPLICATE_COLUMNS,
    "status",
    "cause",
    "shown",
    "corrected",
    "fallback",
    "plugin",
    "low",
    "high",
    "oracle_se",
    "bound_ratio",
    "omission_reach",
    *law.three.WEIGHT_ERROR_COLUMNS,
    "sample_seed",
    "fold_seed",
    "continuous_seed",
)


def _payloads(
    record: StudyRecord = STUDY, cap: int | None = None, shard: tuple[int, int] | None = None
) -> list[Key]:
    keys = []
    for name, cell in study.CELLS.items():
        count = cell.draws if cap is None else min(cap, cell.draws)
        for i in range(count):
            if replication.in_shard(i, shard):
                keys.append((name, i, count, record))
    return keys


def _seeds(key: Key) -> list[int]:
    name, i, _, record = key
    if name == study.PRIMARY_SCENARIO:
        return study.primary_seeds(record, i)
    return law.seeds_for(name, "study", i, record)


def _draw(key: Key) -> pd.DataFrame:
    return law.sample(key[0], _seeds(key)[0])


def _cells_of(key: Key) -> list[str]:
    return [f"{FAMILY[key[0]]}/{key[0]}"]


def _replication(key: Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    name, i, count, _ = key
    seeds = _seeds(key)
    row = law.draw(name, "study", i, frame=frame, seeds=seeds)
    family = FAMILY[name]
    row.update(
        property=family,
        role={"limits": "diagnostic", "controls": "control"}.get(family, "positive"),
        n=study.CELLS[name].n,
        requested_replicates=count,
        failed_replicates=0,
        sample_seed=seeds[0],
        fold_seed=seeds[1],
        continuous_seed=seeds[2],
    )
    if row["status"] != "refused":
        row["std_error"] = row.pop("se")
    row["rejected"] = int(not (row["low"] <= 0 <= row["high"])) if row["shown"] else np.nan
    for field in ("covered", "plugin"):
        row[field] = int(row[field]) if row[field] is not None else np.nan
    return [{k: row[k] for k in COLUMNS if k in row}]


def shard_payloads(shard: tuple[int, int] | None, budget: int | None = None) -> list[Key]:
    """Keep the whole-run requested count on each interleaved replicate block."""
    return _payloads(cap=budget, shard=shard)


def shard_checkpoints(
    shard: tuple[int, int] | None, budget: int | None = None
) -> list[tuple[str, str, int]]:
    return [("properties", name, i) for name, i, _, _ in shard_payloads(shard, budget)]


def _fit(keys: list[Key], n_jobs: int) -> pd.DataFrame:
    if not keys:
        return pd.DataFrame(columns=COLUMNS)
    return replication.fit_property_rows(
        keys,
        _replication,
        draw=_draw,
        cells_of=_cells_of,
        cell_of=lambda key: key[0],
        replicate_of=lambda key: key[1],
        seed_of=lambda key: _seeds(key)[0],
        columns=COLUMNS,
        sort_by=("property", "cell", "replicate"),
        n_jobs=n_jobs,
    )


def generate_property_rows(
    *, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY, cap: int | None = None
) -> pd.DataFrame:
    return _fit(_payloads(record, cap), n_jobs)


def generate_shard_rows(
    shard: tuple[int, int] | None, *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> pd.DataFrame:
    return _fit(shard_payloads(shard, budget), n_jobs)


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    require_accounted(rows)
    summaries = []
    for (family, name), group in rows.groupby(["property", "cell"], sort=True):
        result = study.summarize(name, group.rename(columns={"std_error": "se"}))
        passed = not result["red"]
        for field in ("red", "causes"):
            result[field] = json.dumps(result[field], sort_keys=True)
        for field, prefix in (("coverage_interval", "coverage"), ("ratio_interval", "se_ratio")):
            result[prefix + "_ci_lower"], result[prefix + "_ci_upper"] = result.pop(
                field, (np.nan, np.nan)
            )
        summaries.append(
            dict(
                result,
                property=family,
                cell=name,
                role=group.role.iloc[0],
                n=group.n.iloc[0],
                replicates=len(group),
                requested_replicates=group.requested_replicates.iloc[0],
                failed_replicates=group.failed_replicates.iloc[0],
                se_ratio=result.pop("ratio", np.nan),
                passed=passed,
                property_passed=passed,
            )
        )
    return finish(pd.DataFrame(summaries), [])


# --------------------------------------------------------------- the failure accounting


def _missing(ctx: pf.Context, row: pd.Series) -> pf.Judged:
    share = float(row["withheld"] + row["refused"]) / float(row["attempts"])
    return pf.Judged(0.02 - share, share <= 0.02)


def _fallback(ctx: pf.Context, row: pd.Series) -> pf.Judged:
    if not row["intervals"]:
        return pf.Judged(-1.0, False)
    share = float(row["shown_fallbacks"]) / float(row["intervals"])
    return pf.Judged(0.02 - share, share <= 0.02)


def _published(prefix: str, judge: pf.Judge) -> Any:
    """A judge on the interval that the summary publishes."""

    def read(ctx: pf.Context, row: pd.Series) -> pf.Judged:
        low, high = float(row[f"{prefix}_ci_lower"]), float(row[f"{prefix}_ci_upper"])
        return judge(ctx, row, pf.Interval(low, high))

    return read


def _bias(ctx: pf.Context, row: pd.Series) -> pf.Judged:
    group = ctx.cell(row["property"], row["cell"])
    shown = group.loc[group["shown"].astype(bool)]
    verdict = standardized_bias_verdict(
        (shown["estimate"] - shown["truth"]).to_numpy(dtype=float),
        margin=ctx.margins.standardized_bias,
        confidence_level=ctx.margins.confidence_level,
    )
    return pf.Judged(0.0 if verdict.equivalent else -1.0, bool(verdict.equivalent))


def _leg(name: str, statistic: str, read: Any, applies: pf.Applies = pf.every) -> pf.Clause:
    return pf.unaccountable_clause(name, statistic=statistic, read=read, applies=applies)


MISSING_CLAUSE = _leg(
    "attempts without an interval at most 2%", "a share of the attempts", _missing
)
FALLBACK_CLAUSE = _leg(
    "intervals with a fallback pair at most 2%", "a share of the shown intervals", _fallback
)


def _coverage(judge: pf.Judge, applies: pf.Applies = pf.every, name: str = "") -> pf.Clause:
    return _leg(name, "exact limits of a coverage", _published("coverage", judge), applies)


def _se_ratio(judge: pf.Judge, applies: pf.Applies = pf.every, name: str = "") -> pf.Clause:
    return _leg(name, "bootstrap limits of an SE ratio", _published("se_ratio", judge), applies)


#: The declared rules of the failure accounting. A lost attempt has no candidate value: whether it
#: shows an interval is lost with its estimate, and that decides which rows every gate reads. The
#: reported cells (``limits``) read no limit.
PROPERTY_RULES = (
    pf.FamilyRule(
        families=frozenset({"primary"}),
        shared="summarize_properties",
        clauses=(
            _coverage(pf.floor_judge(lambda ctx: 0.90), name="coverage at or above 0.90"),
            _leg("bias inside a quarter of the spread", "limits of a bias", _bias),
            _se_ratio(
                pf.band_judge(lambda ctx: ctx.margins.se_ratio_sanity),
                name="se ratio in the sanity band",
            ),
            MISSING_CLAUSE,
            FALLBACK_CLAUSE,
        ),
    ),
    pf.FamilyRule(
        families=frozenset({"calibration"}),
        shared="summarize_properties",
        clauses=(
            _coverage(
                pf.band_judge(lambda ctx: ctx.margins.calibration_coverage),
                name="coverage in calibration band",
            ),
            _se_ratio(
                pf.band_judge(lambda ctx: ctx.margins.calibration_se_ratio),
                name="se ratio in calibration band",
            ),
            MISSING_CLAUSE,
            FALLBACK_CLAUSE,
        ),
    ),
    pf.FamilyRule(
        families=frozenset({"coverage"}),
        shared="summarize_properties",
        clauses=(
            _coverage(
                pf.floor_judge(lambda ctx: ctx.margins.calibration_coverage[0]),
                name="coverage at or above the floor",
            ),
            _se_ratio(
                pf.band_judge(lambda ctx: ctx.margins.calibration_se_ratio),
                lambda ctx, row: str(row["cell"]) != "U8",
                "se ratio in calibration band",
            ),
            MISSING_CLAUSE,
            FALLBACK_CLAUSE,
        ),
    ),
    pf.FamilyRule(
        families=frozenset({"controls"}),
        shared="summarize_properties",
        clauses=(
            _coverage(
                pf.below_judge(lambda ctx: ctx.margins.calibration_coverage[0]),
                pf.cells("N1"),
                "coverage without the covariance below the floor",
            ),
            _se_ratio(
                pf.above_judge(lambda ctx: ctx.margins.calibration_se_ratio[1]),
                pf.cells("N2"),
                "se ratio of the control above the band",
            ),
            MISSING_CLAUSE,
            FALLBACK_CLAUSE,
        ),
    ),
)

#: The size of the property differential, which summarizes every row once per perturbation.
DIFFERENTIAL_BUDGET = 1_000


def differential_cells() -> frozenset[str]:
    """The cells the property differential reads: each kind of gate of each family."""
    names = (study.PRIMARY_SCENARIO, "P1", "U1", "U8", "R1", "S1", "N1", "N2")
    return frozenset(f"{FAMILY[name]}/{name}" for name in names)


def summary_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows with ``withheld``, the flag that the accounting's shown-only readings use."""
    if not pd.api.types.is_bool_dtype(rows["shown"]):
        raise ValueError("an attempt does not say whether its interval is shown")
    return rows.assign(withheld=(~rows["shown"]).astype(int))


SUMMARY_ROWS = summary_rows
#: Every family reads its SE ratio on the intervals that the package shows.
SE_RATIO_SHOWN_FAMILIES = frozenset(FAMILY.values())

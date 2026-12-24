"""One-sided coverage of the omitted-variable limits at the level the package reports.

One fit per draw gives every row of its cell. Each row is one bound end at one strength, and it
holds whether the package's own limit covered the end at each level read
(:data:`~tests.studies.ovb_limit_default_level.READS`). So the replication rows carry the one
family ``default_level_coverage``, whose ``covered`` reads the limit at 0.95, and the other three
families are summaries of further columns of the same rows (:data:`FLAGS`).

``default_level_coverage``
    Positive. The 99% exact interval of the coverage of the 0.95 limit lies inside the band
    :data:`DEFAULT_BAND`. Four more clauses read the same rows: the refusal rate's upper end is
    below the cell's bound, the in-scope share's lower end is at least :data:`IN_SCOPE_FLOOR`,
    and the paired share of draws that the 0.975 limit covers and the 0.95 limit does not has a
    lower end above zero. The last one fails when a harness reads one level twice.
``upper_level_coverage``
    Positive. The lower end for the 0.975 limit is at least :data:`UPPER_FLOOR`.
``level_control``
    The limit read at 0.85: its upper end is below 0.92, so it fails both gates above.
``wide_level_control``
    The limit read at 0.995: its lower end is above 0.98, so it fails the band.

The two controls are other levels of the same limits, so they share draws with the positive cells
rather than taking seeds of their own. Each verdict reads its own column, and each control fails
its gate with a probability that the shared draws do not change.

Coverage reads the reported limits. A draw whose limits refuse writes withheld rows, which leave
the coverage and the in-scope share and count in the refusal rate alone. Each row also holds the
inference status of its estimate, which separates the causes of a draw outside the row's scope. The coverage of the
draws inside the row's scope and, in the learned-rule cells, of the exact end are published beside
the verdict, with no gate.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _learned_rule_ovb_limits_law as rules
from tests.studies import ovb_limit_default_level as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.inference import Interval, clopper_pearson
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    finish,
)
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed
from tests.studies.learned_rule_ovb_limits_properties import reported_rows, withheld
from tests.studies.ovb_limit_default_level import (
    CELLS,
    DEFAULT_FAMILY,
    DEFAULT_LEVEL,
    ENDS,
    HIGH_FAMILY,
    HIGH_LEVEL,
    LOW_FAMILY,
    LOW_LEVEL,
    MEASURED_LEVEL,
    PRIMARY_N,
    PROPERTY_CELLS,
    STRENGTHS,
    STUDY,
    UPPER_FAMILY,
)

#: The draws of each cell.
PROPERTY_REPLICATES = dict.fromkeys(CELLS, 20_000)

#: Where the 99% interval of the default level's coverage must lie: the registered band of a
#: nominal 0.95.
DEFAULT_BAND = STUDY.margins.calibration_coverage
#: The least lower end of the 0.975 limit's coverage.
UPPER_FLOOR = 0.955
#: The least lower end of the share of draws inside the cell's registry row.
IN_SCOPE_FLOOR = 0.90
#: The largest refusal rate of a cell outside S5, whose own bound its study declared.
REFUSAL_BOUND = 0.015

#: The replication column each family's coverage reads.
FLAGS = {
    DEFAULT_FAMILY: "covered",
    UPPER_FAMILY: "covered_975",
    LOW_FAMILY: "covered_850",
    HIGH_FAMILY: "covered_995",
}
#: The level of each family.
LEVELS = {
    DEFAULT_FAMILY: DEFAULT_LEVEL,
    UPPER_FAMILY: MEASURED_LEVEL,
    LOW_FAMILY: LOW_LEVEL,
    HIGH_FAMILY: HIGH_LEVEL,
}

#: The columns every row carries beside the shared schema.
ROW_COLUMNS = (
    "covered_975",
    "covered_850",
    "covered_995",
    "exact_950",
    "exact_975",
    "in_scope",
    "scope_fault",
    "status",
    "refusal",
    "withheld",
)

#: The share columns that a summary row publishes: each share, the draws it is over and the
#: 99% exact interval.
SHARES = ("refusal_rate", "in_scope_share", "level_gain")
SHARE_COLUMNS = tuple(
    f"{name}{suffix}" for name in SHARES for suffix in ("", "_draws", "_ci_lower", "_ci_upper")
)
#: The readings without a gate.
IN_SCOPE_COVERAGE = "in_scope_coverage"
EXACT_COVERAGE = "exact_end_coverage"
REFUSAL_LIMIT = "refusal_bound"
NOMINAL = "nominal_coverage"
EXTRA_COLUMNS = (NOMINAL, *SHARE_COLUMNS, REFUSAL_LIMIT, IN_SCOPE_COVERAGE, EXACT_COVERAGE)

#: The share of a cell's draws that the accounting lets a run lose.
FAILURE_BOUND = 0.01
#: The draw-level statistic the accounting reports for each lost draw.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

_Key = tuple[str, int, int]


def cell_of(cell: str) -> str:
    """The study cell, such as ``S5``, of a property cell or a bound end."""
    return cell.split("_", 1)[0]


def refusal_bound(cell: str) -> float:
    """The bound that the upper end of the refusal rate of ``cell`` must stay below."""
    return rules.REFUSAL_BOUNDS.get(cell_of(cell), REFUSAL_BOUND)


# -------------------------------------------------------------------------------- the rows


def _covers(end: str, limit: float, truth: float) -> int:
    return int(limit <= truth) if ENDS[end] < 0 else int(limit >= truth)


def rows_of(
    cell: str, replicate: int, requested: int, readings: dict[str, study.Reading]
) -> list[dict[str, Any]]:
    """The replication rows of one draw: one per bound end and strength.

    Raises
    ------
    HarnessMismatch
        When a higher level covers an end that a lower one does not miss: the limits of one end
        are nested.
    """
    rows = []
    for label, reading in readings.items():
        role = "positive" if study.gated(cell, label) else DIAGNOSTIC_ROLE
        refused = reading.refusal is not None
        for (strength, end), read in reading.ends.items():
            flags = {
                level: _covers(end, limit, read.target) for level, limit in read.limits.items()
            }
            ordered = [flags[level] for level in sorted(flags)]
            if ordered != sorted(ordered):
                raise rules.HarnessMismatch(f"{cell} {label} {end}: the limits are not nested")
            exact = {level: _covers(end, limit, read.exact) for level, limit in read.limits.items()}
            rows.append(
                {
                    "property": DEFAULT_FAMILY,
                    "cell": f"{cell}_{label}_{end}__{strength}",
                    "role": role,
                    "replicate": replicate,
                    "n": PRIMARY_N,
                    "requested_replicates": requested,
                    "failed_replicates": 0,
                    "truth": read.target,
                    "estimate": read.center,
                    "std_error": read.std_error,
                    "covered": flags.get(DEFAULT_LEVEL, 0),
                    "rejected": 0,
                    "covered_975": flags.get(MEASURED_LEVEL, 0),
                    "covered_850": flags.get(LOW_LEVEL, math.nan),
                    "covered_995": flags.get(HIGH_LEVEL, math.nan),
                    "exact_950": exact.get(DEFAULT_LEVEL, 0),
                    "exact_975": exact.get(MEASURED_LEVEL, 0),
                    "in_scope": int(not refused and not reading.scope_fault),
                    "scope_fault": reading.scope_fault,
                    "status": reading.status,
                    "refusal": reading.refusal or "",
                    "withheld": int(refused),
                }
            )
    return rows


def _draw(key: _Key) -> pd.DataFrame:
    cell, replicate, _ = key
    return study.draw(cell, PRIMARY_N, sample_seed(cell, replicate))


def sample_seed(cell: str, replicate: int) -> int:
    """The seed of one property draw."""
    return stream_seed(STUDY, "property_sample", cell, replicate)


def _replicate(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    cell, replicate, requested = key
    fold_seed = stream_seed(STUDY, "fold_partition", "property", cell, replicate)
    return rows_of(cell, replicate, requested, study.measured(cell, frame, fold_seed))


def _cells_of(key: _Key) -> list[str]:
    prefix = f"{key[0]}_"
    return [f"{DEFAULT_FAMILY}/{c}" for c in PROPERTY_CELLS[DEFAULT_FAMILY] if c.startswith(prefix)]


def _cell_of(key: _Key) -> str:
    return f"{DEFAULT_FAMILY}/{key[0]}"


def _replicate_of(key: _Key) -> int:
    return key[1]


def shard_payloads(shard: tuple[int, int] | None, budget: int | None = None) -> list[_Key]:
    """The keys of shard ``(index, total)``: one contiguous block of the draws of every cell.

    Every shard then carries the same share of each cell's cost. ``None`` is the whole run, and
    ``budget`` caps the draws of a smoke.
    """
    counts = {
        cell: draws if budget is None else min(budget, draws)
        for cell, draws in PROPERTY_REPLICATES.items()
    }
    index, total = (1, 1) if shard is None else shard
    if not 1 <= index <= total:
        raise ValueError(f"shard {index}/{total} is not one of 1/{total} to {total}/{total}")
    return [
        (cell, replicate, count)
        for cell, count in counts.items()
        for replicate in range(count)
        if replicate * total // count == index - 1
    ]


def shard_checkpoints(
    shard: tuple[int, int] | None, budget: int | None = None
) -> list[tuple[str, str, int]]:
    """The ``(label, cell, replicate)`` of every property checkpoint of a shard, or the run."""
    return [("properties", _cell_of(key), key[1]) for key in shard_payloads(shard, budget)]


#: Keys fitted between two conversions to a frame, so a run never holds millions of rows as
#: dictionaries.
_BLOCK = 4_000


def _fit(keys: Sequence[_Key], n_jobs: int) -> pd.DataFrame:
    outcomes = fit_properties(
        keys,
        _replicate,
        draw=_draw,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
    )
    blocks = []
    for start in range(0, len(outcomes), _BLOCK):
        blocks.append(pd.DataFrame([r for rows in outcomes[start : start + _BLOCK] for r in rows]))
        outcomes[start : start + _BLOCK] = [None] * len(outcomes[start : start + _BLOCK])
    return pd.concat(blocks, ignore_index=True).loc[:, [*REPLICATE_COLUMNS, *ROW_COLUMNS]]


def generate_shard_rows(
    shard: tuple[int, int], *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> pd.DataFrame:
    """Fit the property draws of one shard."""
    return _fit(shard_payloads(shard, budget), n_jobs)


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every property draw. ``budget`` caps the draws per cell, for a smoke alone."""
    rows = _fit(shard_payloads(None, budget), n_jobs)
    if set(rows["cell"]) != set(PROPERTY_CELLS[DEFAULT_FAMILY]):
        raise RuntimeError("the rows' cells are not the declared ones")
    return rows


#: The accounting reads the rows on the scale :func:`summarize_properties` reads.
SUMMARY_ROWS = reported_rows


# ----------------------------------------------------------------------------- the verdicts


def _count(values: pd.Series, trials: int) -> int:
    """The successes of a 0/1 column, held to ``0..trials`` for the perturbed rows of the
    property differential."""
    return int(np.clip(round(float(values.astype(float).sum())), 0, trials))


def _share(hits: int, draws: int) -> tuple[float, float, float]:
    if not draws:
        return math.nan, math.nan, math.nan
    interval = clopper_pearson(hits, draws, confidence_level=STUDY.margins.confidence_level)
    return hits / draws, interval.low, interval.high


def _write_share(summary: pd.DataFrame, index: Any, name: str, hits: int, draws: int) -> None:
    share, low, high = _share(hits, draws)
    summary.loc[index, name] = share
    summary.loc[index, f"{name}_draws"] = draws
    summary.loc[index, f"{name}_ci_lower"] = low
    summary.loc[index, f"{name}_ci_upper"] = high


def _family(base: pd.DataFrame, family: str, groups: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The summary rows of a family that reads another flag of the same replication rows.

    Raises
    ------
    HarnessMismatch
        When a row holds no reading of the family's level. A missing flag would count as a miss,
        which is what the low control asks for.
    """
    out = base.loc[base["cell"].isin(PROPERTY_CELLS[family])].copy()
    out["property"] = family
    if family in (LOW_FAMILY, HIGH_FAMILY):
        out["role"] = "control"
    for index in out.index:
        group = groups[str(out.loc[index, "cell"])]
        if group[FLAGS[family]].isna().any():
            raise rules.HarnessMismatch(f"{out.loc[index, 'cell']} lacks a {FLAGS[family]} flag")
        share, low, high = _share(_count(group[FLAGS[family]], len(group)), len(group))
        out.loc[index, ["coverage", "coverage_ci_lower", "coverage_ci_upper"]] = share, low, high
    return out


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Every family's summary rows and verdicts, from the replication rows.

    A diagnostic row reads ``True`` in both verdict columns, which means that its numbers were
    computed and published.
    """
    reported = reported_rows(rows)
    base, rates = apply_shared_verdicts(
        reported, STUDY, rate_labels=(), extra_columns=EXTRA_COLUMNS
    )
    groups = {str(cell): group for cell, group in reported.groupby("cell")}
    raw = {str(cell): group for cell, group in rows.groupby("cell")}
    summary = pd.concat(
        [
            base,
            *(_family(base, family, groups) for family in (UPPER_FAMILY, LOW_FAMILY, HIGH_FAMILY)),
        ],
        ignore_index=True,
    )
    for index in summary.index:
        family, cell = str(summary.loc[index, "property"]), str(summary.loc[index, "cell"])
        group = groups[cell]
        flag = group[FLAGS[family]].astype(float)
        inside = group["in_scope"].astype(float) > 0.5
        summary.loc[index, NOMINAL] = LEVELS[family]
        if inside.any():
            summary.loc[index, IN_SCOPE_COVERAGE] = float(flag[inside].mean())
        if family in (DEFAULT_FAMILY, UPPER_FAMILY):
            column = "exact_950" if family == DEFAULT_FAMILY else "exact_975"
            summary.loc[index, EXACT_COVERAGE] = float(group[column].astype(float).mean())
        if family == DEFAULT_FAMILY:
            every = raw[cell]
            _write_share(summary, index, "refusal_rate", int(withheld(every).sum()), len(every))
            summary.loc[index, REFUSAL_LIMIT] = refusal_bound(cell)
            _write_share(
                summary, index, "in_scope_share", _count(group["in_scope"], len(group)), len(group)
            )
            gain = group["covered_975"].astype(float) - group["covered"].astype(float)
            _write_share(summary, index, "level_gain", _count(gain, len(group)), len(group))
        summary.loc[index, "passed"] = str(summary.loc[index, "role"]) == DIAGNOSTIC_ROLE or all(
            check(summary.loc[index]) for check in CHECKS[family].values()
        )
    return finish(summary, rates)


_Check = Callable[[pd.Series], bool]

#: Every family's clauses on a published row.
CHECKS: dict[str, dict[str, _Check]] = {
    DEFAULT_FAMILY: {
        "coverage band": lambda row: bool(
            row["coverage_ci_lower"] >= DEFAULT_BAND[0]
            and row["coverage_ci_upper"] <= DEFAULT_BAND[1]
        ),
        "refusal rate": lambda row: bool(row["refusal_rate_ci_upper"] < row[REFUSAL_LIMIT]),
        "in-scope share": lambda row: bool(row["in_scope_share_ci_lower"] >= IN_SCOPE_FLOOR),
        "paired levels": lambda row: bool(row["level_gain_ci_lower"] > 0.0),
    },
    UPPER_FAMILY: {
        "coverage floor": lambda row: bool(row["coverage_ci_lower"] >= UPPER_FLOOR),
    },
    LOW_FAMILY: {
        "coverage below the band": lambda row: bool(row["coverage_ci_upper"] < DEFAULT_BAND[0]),
    },
    HIGH_FAMILY: {
        "coverage above the band": lambda row: bool(row["coverage_ci_lower"] > DEFAULT_BAND[1]),
    },
}


# ------------------------------------------------------------------ the accounting's rules


def _share_clause(
    name: str, column: str, judge: Callable[[pd.Series, Interval], pf.Judged]
) -> pf.Clause:
    """A clause on one of :data:`SHARES`, over every split of the lost draws.

    A lost draw may have refused, been in scope or been covered by one level alone, or not, so
    the candidates add ``j`` of the ``k`` lost draws to the successes for every ``j``. The
    support of an indicator is ``{0, 1}``, so the set needs no range assumption.
    """

    def read(ctx: pf.Context, row: pd.Series) -> pf.Judged:
        return judge(
            row, Interval(float(row[f"{column}_ci_lower"]), float(row[f"{column}_ci_upper"]))
        )

    def candidates(ctx: pf.Context, row: pd.Series) -> list[tuple[str, pf.Judged]]:
        draws = int(row[f"{column}_draws"])
        hits = round(float(row[column]) * draws)
        k = ctx.k(row)
        level = ctx.margins.confidence_level
        return [
            (
                f"j={j} counted",
                judge(row, clopper_pearson(hits + j, draws + k, confidence_level=level)),
            )
            for j in range(k + 1)
        ]

    return pf.Clause(name, "S3", pf.roles("positive"), read, candidates, imputation=pf.SUPPORT)


def _sources(row: pd.Series, rows: pd.DataFrame) -> list[tuple[str, str]]:
    """Every family reads the one replication cell of its bound end and strength."""
    return [(DEFAULT_FAMILY, str(row["cell"]))]


def _rule(family: str, *clauses: pf.Clause) -> pf.FamilyRule:
    return pf.FamilyRule(
        families=frozenset({family}),
        shared="summarize_properties",
        clauses=clauses,
        sources=_sources,
    )


PROPERTY_RULES = (
    _rule(
        DEFAULT_FAMILY,
        pf.proportion_clause(
            "coverage band",
            statistic="S2",
            judge=pf.band_judge(lambda ctx: DEFAULT_BAND),
            applies=pf.roles("positive"),
        ),
        _share_clause(
            "refusal rate",
            "refusal_rate",
            lambda row, iv: pf.Judged(
                float(row[REFUSAL_LIMIT]) - iv.high, bool(iv.high < row[REFUSAL_LIMIT])
            ),
        ),
        _share_clause(
            "in-scope share",
            "in_scope_share",
            lambda row, iv: pf.Judged(iv.low - IN_SCOPE_FLOOR, bool(iv.low >= IN_SCOPE_FLOOR)),
        ),
        _share_clause(
            "paired levels",
            "level_gain",
            lambda row, iv: pf.Judged(iv.low, bool(iv.low > 0.0)),
        ),
    ),
    _rule(
        UPPER_FAMILY,
        pf.proportion_clause(
            "coverage floor",
            statistic="S2",
            judge=pf.floor_judge(lambda ctx: UPPER_FLOOR),
            applies=pf.roles("positive"),
        ),
    ),
    _rule(
        LOW_FAMILY,
        pf.proportion_clause(
            "coverage below the band",
            statistic="S2",
            judge=pf.below_judge(lambda ctx: DEFAULT_BAND[0]),
            applies=pf.roles("control"),
        ),
    ),
    _rule(
        HIGH_FAMILY,
        pf.proportion_clause(
            "coverage above the band",
            statistic="S2",
            judge=pf.above_judge(lambda ctx: DEFAULT_BAND[1]),
            applies=pf.roles("control"),
        ),
    ),
)

#: The size of the property differential: every extra column of every cell is one perturbation,
#: and each summarizes every row, so it reads one O cell and the cell with refusals.
DIFFERENTIAL_BUDGET = 1_000


def differential_cells() -> frozenset[str]:
    """The replication cells the property differential reads."""
    return frozenset(
        f"{DEFAULT_FAMILY}/{end}__{strength}"
        for end in ("O1_ate_lower", "S5_z0_upper")
        for strength in STRENGTHS
    )

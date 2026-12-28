"""One-sided coverage of the omitted-variable limits of a plain fit.

One fit per draw gives every row of its cell. Each row is one bound end at one strength, and it
holds whether the package's own limit covered the end at each level read
(:func:`~tests.studies.ovb_limit_plain.reads`). The first four families, their gates and the
rules that the failure accounting reads are those of
:mod:`tests.studies.ovb_limit_default_level_properties`:

``default_level_coverage``
    Positive. The 99% exact interval of the coverage of the 0.95 limit lies inside 0.92 to 0.98.
    On the same rows the refusal rate's upper end is below 0.015, the in-scope share's lower end
    is at least 0.90, and the share of draws that the 0.975 limit covers and the 0.95 limit does
    not has a lower end above zero.
``upper_level_coverage``
    Positive. The lower end for the 0.975 limit is at least 0.955.
``level_control``
    The limit read at 0.85: its upper end is below 0.92.
``wide_level_control``
    The limit read at 0.995: its lower end is above 0.98.
``moved_logit_control``
    The 0.95 limit of the rule before X326, on the lower end of the arm-1 mean at the strong
    confounder: its upper end is below 0.92. The limit that ships is read at the same place and
    published without a verdict, because no registry row covers a cross-fitted bound there.

Every control reads other columns of the rows of the positive cells. Each control fails its gate
with a probability that the shared draws do not change.

The first row of a draw also holds what the draw has once: the two nuisance errors and the event
count. Each summary row publishes the mean errors of its cell, and ``sqrt(n)`` times the mean of
their product, with no gate.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import ovb_limit_default_level_properties as shared
from tests.studies import ovb_limit_plain as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    finish,
)
from tests.studies.evidence.replication import fit_property_rows
from tests.studies.evidence.seeds import stream_seed
from tests.studies.learned_rule_ovb_limits_properties import reported_rows, withheld
from tests.studies.ovb_limit_plain import (
    CELLS,
    DEFAULT_FAMILY,
    DEFAULT_LEVEL,
    ENDS,
    HIGH_FAMILY,
    HIGH_LEVEL,
    LOW_FAMILY,
    LOW_LEVEL,
    OLD_FAMILY,
    PROPERTY_CELLS,
    STUDY,
    UPPER_FAMILY,
    UPPER_LEVEL,
)

#: The draws of each cell. C5 takes more: the pilot puts one of its ends nearest to its gate.
PROPERTY_REPLICATES = {
    "C5": 60_000,
    "C10": 24_000,
    "B5": 24_000,
    "B10": 24_000,
    "B0": 20_000,
    "LC10": 20_000,
    "LB10": 20_000,
    "LB0": 20_000,
    "AC10": 24_000,
    "AB10": 24_000,
}

DEFAULT_BAND = shared.DEFAULT_BAND
UPPER_FLOOR = shared.UPPER_FLOOR
IN_SCOPE_FLOOR = shared.IN_SCOPE_FLOOR
REFUSAL_BOUND = shared.REFUSAL_BOUND
#: The summary column that publishes the bound.
REFUSAL_LIMIT = shared.REFUSAL_LIMIT

#: The replication column that each family's coverage reads, and the level it holds.
FLAGS = {**shared.FLAGS, OLD_FAMILY: "covered_old"}
LEVELS = {**shared.LEVELS, OLD_FAMILY: DEFAULT_LEVEL}

#: What a draw has once, held on its first row and missing on the others.
DRAW_COLUMNS = ("error_alpha", "error_q", "events")
#: The columns every row carries beside the shared schema.
ROW_COLUMNS = (
    "covered_975",
    "covered_850",
    "covered_995",
    "covered_old",
    "in_scope",
    "scope_fault",
    "status",
    "refusal",
    "withheld",
    *DRAW_COLUMNS,
)

NUISANCE_COLUMNS = ("mean_error_alpha", "mean_error_q", "root_n_error_product")
EXTRA_COLUMNS = (
    shared.NOMINAL,
    *shared.SHARE_COLUMNS,
    REFUSAL_LIMIT,
    shared.IN_SCOPE_COVERAGE,
    *NUISANCE_COLUMNS,
)

#: The share of a cell's draws that the accounting lets a run lose.
FAILURE_BOUND = 0.01
#: The draw-level statistic the accounting reports for each lost draw.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

_Key = tuple[str, int, int]


def cell_of(cell: str) -> str:
    """The study cell, such as ``B10``, of a property cell or a bound end."""
    return cell.split("_", 1)[0]


# -------------------------------------------------------------------------------- the rows


def _covers(end: str, limit: float, truth: float) -> int:
    return int(ENDS[end] * (limit - truth) >= 0.0)


def rows_of(
    cell: str, replicate: int, requested: int, reading: study.Reading
) -> list[dict[str, Any]]:
    """The replication rows of one draw: one per bound end and strength."""
    rows = []
    for (estimand, end, strength), read in reading.ends.items():
        refusal = reading.refusals[estimand]
        label = reading.labels[estimand]
        fault = study.scope_fault(cell, label, reading.events)
        flags = {level: _covers(end, limit, read.target) for level, limit in read.limits.items()}
        old = math.nan if math.isnan(read.old) else _covers(end, read.old, read.target)
        first = not rows
        events = math.nan if reading.events is None else reading.events
        rows.append(
            {
                "property": DEFAULT_FAMILY,
                "cell": f"{cell}_{estimand}_{end}__{strength}",
                "role": "positive" if study.gated(cell, strength) else DIAGNOSTIC_ROLE,
                "replicate": replicate,
                "n": CELLS[cell].n,
                "requested_replicates": requested,
                "failed_replicates": 0,
                "truth": read.target,
                "estimate": read.center,
                "std_error": read.std_error,
                "covered": flags.get(DEFAULT_LEVEL, 0),
                "rejected": 0,
                "covered_975": flags.get(UPPER_LEVEL, 0),
                "covered_850": flags.get(LOW_LEVEL, math.nan),
                "covered_995": flags.get(HIGH_LEVEL, math.nan),
                "covered_old": old,
                "in_scope": int(refusal is None and not fault),
                "scope_fault": fault,
                "status": label,
                "refusal": refusal or "",
                "withheld": int(refusal is not None),
                "error_alpha": reading.errors[0] if first else math.nan,
                "error_q": reading.errors[1] if first else math.nan,
                "events": events if first else math.nan,
            }
        )
    return rows


def sample_seed(cell: str, replicate: int, stream: str = "property_sample") -> int:
    """The seed of one draw: the seed of its cell's stream, then the replicate.

    The replicate fills the low 20 bits, so no two draws of a stream share a seed. The seeds of
    the primary phase are below 2**32, and these are above it.
    """
    return (stream_seed(STUDY, stream, cell) << 20) + replicate


def _draw(key: _Key) -> pd.DataFrame:
    cell, replicate, _ = key
    return study.draw(cell, CELLS[cell].n, sample_seed(cell, replicate))


def _replicate(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    cell, replicate, requested = key
    fold_seed = stream_seed(STUDY, "fold_partition", "property", cell, replicate)
    return rows_of(cell, replicate, requested, study.measured(cell, frame, fold_seed))


def _diagnose(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    cell, replicate, requested = key
    fold_seed = stream_seed(STUDY, "fold_partition", "property", cell, replicate)
    reading = study.measured(cell, frame, fold_seed, diagnosis=True)
    return rows_of(cell, replicate, requested, reading)


def _cells_of(key: _Key) -> list[str]:
    return [f"{DEFAULT_FAMILY}/{name}" for name in study.property_cells(key[0])]


def _cell_of(key: _Key) -> str:
    return f"{DEFAULT_FAMILY}/{key[0]}"


def _replicate_of(key: _Key) -> int:
    return key[1]


def shard_payloads(shard: tuple[int, int] | None, budget: int | None = None) -> list[_Key]:
    """The keys of shard ``(index, total)``: one contiguous block of the draws of every cell.

    Every shard then carries the same share of each cell's cost. ``None`` is the whole run, and
    ``budget`` caps the draws of a smoke.
    """
    index, total = (1, 1) if shard is None else shard
    if not 1 <= index <= total:
        raise ValueError(f"shard {index}/{total} is not one of 1/{total} to {total}/{total}")
    counts = {
        cell: draws if budget is None else min(budget, draws)
        for cell, draws in PROPERTY_REPLICATES.items()
    }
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


def _fit(
    keys: Sequence[_Key],
    n_jobs: int,
    work: Callable[[_Key, pd.DataFrame], list[dict[str, Any]]] = _replicate,
) -> pd.DataFrame:
    return fit_property_rows(
        keys,
        work,
        columns=[*REPLICATE_COLUMNS, *ROW_COLUMNS],
        sort_by=None,
        draw=_draw,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        seed_of=lambda key: sample_seed(key[0], key[1]),
        n_jobs=n_jobs,
    )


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


def diagnose(
    cell: str, *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The declared diagnosis of a red adaptive cell: its draws again, with correct nuisances.

    Parameters
    ----------
    cell : str
        An adaptive cell of the study.
    n_jobs : int
        The worker processes.
    budget : int, optional
        A cap on the draws, for a smoke alone.

    Returns
    -------
    rows, summary : pandas.DataFrame
        The replication rows of the same samples and folds, and their verdicts under the gates
        of :func:`summarize_properties`.
    """
    if not CELLS[cell].adaptive:
        raise ValueError(f"{cell} already takes the correct parametric nuisances")
    keys = [key for key in shard_payloads(None, budget) if key[0] == cell]
    rows = _fit(keys, n_jobs, _diagnose)
    return rows, summarize_properties(rows)


#: The accounting reads the rows on the scale :func:`summarize_properties` reads.
SUMMARY_ROWS = reported_rows


# ----------------------------------------------------------------------------- the verdicts


def _family(base: pd.DataFrame, family: str, groups: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The summary rows of a family that reads another flag of the same replication rows.

    Raises
    ------
    HarnessMismatch
        When a row holds no reading of the family's limit. A missing flag would count as a miss,
        which is what the low controls ask for.
    """
    out = base.loc[base["cell"].isin(PROPERTY_CELLS[family])].copy()
    out["property"] = family
    if family != UPPER_FAMILY:
        out["role"] = "control"
    for index in out.index:
        group = groups[str(out.loc[index, "cell"])]
        flag = group[FLAGS[family]]
        if flag.isna().any():
            raise study.rules.HarnessMismatch(
                f"{out.loc[index, 'cell']} lacks a {FLAGS[family]} flag"
            )
        read = shared._share(shared._count(flag, len(group)), len(group))
        out.loc[index, ["coverage", "coverage_ci_lower", "coverage_ci_upper"]] = read
    return out


def _nuisance_errors(rows: pd.DataFrame) -> dict[str, tuple[float, float, float]]:
    """Each study cell's mean nuisance errors, and ``sqrt(n)`` times their mean product."""
    held = rows.loc[rows["error_alpha"].notna()]
    return {
        str(cell): (
            float(group["error_alpha"].mean()),
            float(group["error_q"].mean()),
            math.sqrt(CELLS[str(cell)].n) * float((group["error_alpha"] * group["error_q"]).mean()),
        )
        for cell, group in held.groupby(held["cell"].str.split("_").str[0])
    }


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Every family's summary rows and verdicts, from the replication rows.

    A diagnostic row reads ``True`` in both verdict columns, which means that its numbers were
    computed and published.
    """
    reported = reported_rows(rows)
    base, rates = apply_shared_verdicts(
        reported, STUDY, rate_labels=(), extra_columns=EXTRA_COLUMNS
    )
    # Only the columns read below: a copy of every column of every cell takes gigabytes.
    flags = reported[[*FLAGS.values(), "in_scope"]]
    groups = {str(cell): group for cell, group in flags.groupby(reported["cell"])}
    refused = withheld(rows).groupby(rows["cell"]).agg(["sum", "size"])
    errors = _nuisance_errors(rows)
    others = (UPPER_FAMILY, LOW_FAMILY, HIGH_FAMILY, OLD_FAMILY)
    summary = pd.concat(
        [base, *(_family(base, family, groups) for family in others)], ignore_index=True
    )
    for index in summary.index:
        family, cell = str(summary.loc[index, "property"]), str(summary.loc[index, "cell"])
        group = groups[cell]
        inside = group["in_scope"].astype(float) > 0.5
        summary.loc[index, shared.NOMINAL] = LEVELS[family]
        if inside.any():
            share = float(group[FLAGS[family]].astype(float)[inside].mean())
            summary.loc[index, shared.IN_SCOPE_COVERAGE] = share
        if cell_of(cell) in errors:
            summary.loc[index, list(NUISANCE_COLUMNS)] = errors[cell_of(cell)]
        if family == DEFAULT_FAMILY:
            hits, draws = refused.loc[cell]
            shared._write_share(summary, index, "refusal_rate", int(hits), int(draws))
            summary.loc[index, REFUSAL_LIMIT] = REFUSAL_BOUND
            shared._write_share(
                summary,
                index,
                "in_scope_share",
                shared._count(group["in_scope"], len(group)),
                len(group),
            )
            gain = group["covered_975"].astype(float) - group["covered"].astype(float)
            shared._write_share(
                summary, index, "level_gain", shared._count(gain, len(group)), len(group)
            )
        summary.loc[index, "passed"] = str(summary.loc[index, "role"]) == DIAGNOSTIC_ROLE or all(
            check(summary.loc[index]) for check in CHECKS[family].values()
        )
    return finish(summary, rates)


#: Every family's clauses on a published row.
CHECKS = {**shared.CHECKS, OLD_FAMILY: shared.CHECKS[LOW_FAMILY]}

#: The failure accounting's rules.
PROPERTY_RULES = (
    *shared.PROPERTY_RULES,
    shared._rule(
        OLD_FAMILY,
        pf.proportion_clause(
            "coverage below the band",
            statistic="S2",
            judge=pf.below_judge(lambda ctx: DEFAULT_BAND[0]),
            applies=pf.roles("control"),
        ),
    ),
)

#: The size of the property differential: every extra column of every cell is one perturbation,
#: and each summarizes every row, so it reads two ends of one cell, the control of the old rule
#: among them.
DIFFERENTIAL_BUDGET = 1_000


def differential_cells() -> frozenset[str]:
    """The replication cells the property differential reads."""
    return frozenset(
        f"{DEFAULT_FAMILY}/{name}"
        for name in study.property_cells("B5")
        if name.startswith(("B5_ate_lower__", "B5_ey1_lower__"))
    )

"""The property cells of ``calibration-columns`` (X344 plan rev 5, section 5).

One family, :data:`~tests.studies.calibration_columns.FAMILY`. A key is ``(cell, index, requested,
stream)``. A smoke passes a ``budget``, which caps every cell at that count and reads the smoke
stream, so it never draws a declared key. Each key draws its own sample outside the fit, so its rows
are a function of the key alone, and a shard fits what the whole run fits.

Each key writes one row per clock, ``<cell>__<clock>``, with ``estimate`` the p-value of the global
test and ``rejected`` its rejection (:func:`~tests.studies.calibration_columns.rejects`). The rows
carry the record of the key as side columns. :func:`summarize_properties` applies the declared
Wilson gates to ``rejected``, and :func:`generate_property_artifacts` publishes the same gates as
:data:`~tests.studies.calibration_columns.GATES_ARTIFACT`.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import calibration_columns as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.studies.evidence.property_verdicts import apply_shared_verdicts, finish
from tests.studies.evidence.replication import fit_properties

#: A lost fit is read by the accounting at this bound (the value every module declares).
FAILURE_BOUND = 0.01
#: The draw-level statistic the accounting reports for each lost key.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

FAMILY = study.FAMILY

Key = tuple[str, int, int, str]


def payloads(budget: int | None = None) -> list[Key]:
    """Every property key, cell-major: the declared run, or a smoke capped at ``budget`` per
    cell on the smoke stream."""
    keys: list[Key] = []
    for name, cell in study.CELLS.items():
        if budget:
            count, chosen = min(budget, cell.replicates), study.SMOKE_STREAM
        else:
            count, chosen = cell.replicates, study.STREAMS[name]
        keys += [(name, index, count, chosen) for index in range(count)]
    return keys


def shard_payloads(shard: tuple[int, int], budget: int | None = None) -> list[Key]:
    """Shard ``(index, total)`` of the run: the ``index``-th contiguous replicate block of every
    cell, so each shard carries its share of every cost.

    Raises
    ------
    ValueError
        When ``shard`` is not one of ``1/k`` to ``k/k``.
    """
    index, total = shard
    if not 1 <= index <= total:
        raise ValueError(f"shard {index}/{total} is not one of 1/{total} to {total}/{total}")
    return [key for key in payloads(budget) if key[1] * total // key[2] == index - 1]


def _draw(key: Key) -> Any:
    """A key's sample, drawn outside the fit so that a draw error stops the run."""
    cell, index, _requested, stream = key
    return study.draw(study.CELLS[cell], study.sample_seed(stream, cell, index))


def _fit_key(key: Key, drawn: Any) -> list[dict[str, Any]]:
    name, index, requested, stream = key
    cell = study.CELLS[name]
    record = study.key_record(cell, index, stream, frame=drawn)
    rows = []
    for clock in cell.clocks:
        p = float(record[f"{clock}_p"])
        rejected = study.rejects(p, cell, clock)
        rows.append(
            {
                "property": FAMILY,
                "cell": f"{name}__{clock}",
                "role": "diagnostic" if cell.role(clock) == study.READING else "positive",
                "replicate": index,
                "n": cell.n,
                "requested_replicates": requested,
                "failed_replicates": 0,
                "truth": study.LEVEL,
                "estimate": 1.0 if math.isnan(p) else p,
                "std_error": 1.0,
                "covered": int(not rejected),
                "rejected": int(rejected),
                **{f"record_{column}": record[column] for column in study.RECORD_COLUMNS},
            }
        )
    return rows


def _cells_of(key: Key) -> list[str]:
    return [f"{FAMILY}/{key[0]}__{clock}" for clock in study.CELLS[key[0]].clocks]


def _cell_of(key: Key) -> str:
    return _cells_of(key)[0]


def _replicate_of(key: Key) -> int:
    return int(key[1])


def _fit(keys: list[Key], n_jobs: int) -> pd.DataFrame:
    outcomes = fit_properties(
        keys,
        _fit_key,
        draw=_draw,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
    )
    return pd.DataFrame([row for records in outcomes for row in records])


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every key; one row per cell reading and key, with the per-fit record as side columns.

    Parameters
    ----------
    n_jobs : int
        Worker processes.
    budget : int or None
        ``None`` for the declared run; a smoke's cap on every cell, on the smoke stream.

    Returns
    -------
    pandas.DataFrame
        The property rows.
    """
    rows = _fit(payloads(budget), n_jobs)
    cells = set(rows["cell"])
    declared = set(study.PROPERTY_CELLS[FAMILY])
    if cells != declared:
        raise RuntimeError(f"{FAMILY} cells {sorted(cells ^ declared)} differ")
    return rows


def generate_property_artifacts(
    *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The property rows and, from the same fits, the published table of the declared gates."""
    rows = generate_property_rows(n_jobs=n_jobs, budget=budget)
    return rows, {study.GATES_ARTIFACT: study.gate_verdicts(fit_records(rows))}


def generate_shard_rows(
    shard: tuple[int, int], *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> pd.DataFrame:
    """Fit one shard's keys (:func:`shard_payloads`), for a run split across machines
    (:mod:`tests.canonical.sharded_run`)."""
    return _fit(shard_payloads(shard, budget), n_jobs)


def shard_checkpoints(
    shard: tuple[int, int] | None, budget: int | None = None
) -> list[tuple[str, str, int]]:
    """The ``(label, cell, replicate)`` of every property checkpoint of one shard, or the run."""
    keys = payloads(budget) if shard is None else shard_payloads(shard, budget)
    return [("properties", _cell_of(key), _replicate_of(key)) for key in keys]


def fit_records(rows: pd.DataFrame) -> pd.DataFrame:
    """The per-key table: one record per key, from the side columns of its rows."""
    columns = [f"record_{name}" for name in study.RECORD_COLUMNS]
    out = rows.loc[:, columns].rename(columns=lambda c: c.removeprefix("record_"))
    out = out.drop_duplicates(["group", "replicate"])
    return out.sort_values(["group", "replicate"], ignore_index=True)


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Each cell's verdict: the declared Wilson gates on the gated readings.

    An ungated reading of a correct model whose Wilson lower limit is above the ceiling is a defect
    suspect and fails, outside the controls. The count is each row's ``rejected``, so the verdict
    stays on what the property differential perturbs.
    """
    summary, rates = apply_shared_verdicts(
        rows.loc[:, list(REPLICATE_COLUMNS)], study.STUDY, rate_labels=()
    )
    summary["passed"] = True
    for cell in study.CELLS.values():
        for clock in cell.clocks:
            name = f"{cell.name}__{clock}"
            selected = rows.loc[(rows["property"] == FAMILY) & (rows["cell"] == name), "rejected"]
            if selected.empty:
                continue
            k = int(selected.astype(int).sum())
            verdict = study.reading_verdict(cell, clock, k, len(selected))["verdict"]
            where = (summary["property"] == FAMILY) & (summary["cell"] == name)
            summary.loc[where, "passed"] = verdict in ("pass", "reading")
    return finish(summary, rates)


#: The part of an ungated reading of a correct model (:func:`~tests.studies.calibration_columns.suspect`).
_SUSPECT = "suspect"


def _role(row: pd.Series) -> str:
    """The role of a summary row's reading, with the defect suspects apart."""
    name, clock = str(row["cell"]).split("__", 1)
    cell = study.CELLS[name]
    return _SUSPECT if study.suspect(cell, clock) else cell.role(clock)


def _wilson_clause(name: str, role: str) -> pf.Clause:
    """An S3 clause on the declared 95% Wilson interval of the readings of one role.

    The candidates add ``j`` of the ``k`` lost fits to the rejections over ``replicates + k``, for
    every ``j``. A Wilson endpoint is monotone in the count and a rejection is ``{0, 1}``, so the
    set is exact (``support``).
    """

    def judge(rejections: int, replicates: int) -> pf.Judged:
        low, high = (float(value) for value in study.wilson(rejections, replicates))
        slack = {
            study.SIZE: study.SIZE_CEILING - high,
            study.POWER: low - study.POWER_FLOOR,
            study.CONTROL: low - study.SIZE_CEILING,
            _SUSPECT: study.SIZE_CEILING - low,
            study.READING: 0.0,
        }[role]
        passed = study.gate(role, low, high)
        return pf.Judged(slack, slack >= 0.0 if passed is None else passed)

    def hits(row: pd.Series) -> int:
        return round(float(row["rejection_rate"]) * int(row["replicates"]))

    def read(ctx: pf.Context, row: pd.Series) -> pf.Judged:
        return judge(hits(row), int(row["replicates"]))

    def candidates(ctx: pf.Context, row: pd.Series) -> list[tuple[str, pf.Judged]]:
        k, survivors = ctx.k(row), int(row["replicates"])
        return [(f"j={j} rejected", judge(hits(row) + j, survivors + k)) for j in range(k + 1)]

    return pf.Clause(
        name, "S3", lambda ctx, row: _role(row) == role, read, candidates, imputation=pf.SUPPORT
    )


#: The failure accounting's declared rules: each row is its own gate (``row``), and every
#: clause reads the declared Wilson interval of ``gates.csv``. Without them a lost fit in one
#: cell has no rule, and :func:`~tests.studies.evidence.property_failures.correct_properties`
#: reads the whole family's ``property_passed`` false.
PROPERTY_RULES = (
    pf.FamilyRule(
        families=frozenset({FAMILY}),
        shared="summarize_properties",
        clauses=(
            _wilson_clause("size: Wilson upper at most 0.075", study.SIZE),
            _wilson_clause("power: Wilson lower at least 0.75", study.POWER),
            _wilson_clause("control: Wilson lower above 0.075", study.CONTROL),
            _wilson_clause("defect suspect: Wilson lower at most 0.075", _SUSPECT),
            # Without a clause one lost fit would turn an ungated reading red.
            _wilson_clause("no gate", study.READING),
        ),
    ),
)


__all__ = [
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "fit_records",
    "generate_property_artifacts",
    "generate_property_rows",
    "generate_shard_rows",
    "payloads",
    "shard_checkpoints",
    "shard_payloads",
    "summarize_properties",
]

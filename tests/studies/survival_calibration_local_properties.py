"""The property cells of ``survival-calibration-local`` (X131 plan-B rev 4, section 5).

One family, :data:`~tests.studies.survival_calibration_local.FAMILY`. A key is ``(cell,
index, requested, stream)``: replicate ``index`` of a declared cell, ``requested`` the cell's
count and ``stream`` the seed stream. A smoke passes a ``budget``, which caps every cell at
that count and reads the smoke stream
(:data:`~tests.studies.survival_calibration_local.SMOKE_STREAM`), so a smoke never draws a
declared key. Each key
draws its own sample from :func:`~tests.studies.survival_calibration_local.sample_seed`,
outside the fit, so a key's rows are a function of the key alone: the run checkpoints each key
in the shared driver's scratch and resumes from it, and a shard (:func:`shard_payloads`) fits
what the unsharded run fits.

Each key writes one row per reading of its cell (:meth:`~tests.studies.survival_calibration_local.Cell.readings`):
``<cell>__survival`` and ``<cell>__censoring``, with ``estimate`` the run's p-value and
``rejected`` the reading's rejection (a withheld test counts on the unfavourable side of its
gate, :func:`~tests.studies.survival_calibration_local.rejects`), and ``<cell>__either``. A D1
key also writes M2's row, ``M2__survival``, from its survival run read with the rows of ``X``
permuted. The rows carry the per-fit record of
:data:`~tests.studies.survival_calibration_local.RECORD_COLUMNS` as side columns, which
:func:`fit_records` keeps for the published per-fit table. :func:`summarize_properties` applies
the gates of :func:`~tests.studies.survival_calibration_local.reading_verdict` to the rows'
``rejected``; :func:`generate_property_artifacts` publishes the same gates, read from the per-fit
record, as :data:`~tests.studies.survival_calibration_local.GATES_ARTIFACT`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import survival_calibration_local as study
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
    for cell in study.drawing_cells():
        name = cell.name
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


def _draw(key: Key) -> pd.DataFrame:
    """A key's sample, drawn outside the fit so that a draw error stops the run."""
    cell, index, _requested, stream = key
    return study.draw(study.CELLS[cell].law, index, stream, cell)


def _readers(cell: str) -> tuple[study.Cell, ...]:
    """The cells a key of ``cell`` writes rows for: its own, and M2 for D1."""
    return (study.CELLS[cell], *(c for c in study.CELLS.values() if c.source == cell))


def _fit_key(key: Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    cell, index, requested, stream = key
    record = study.cell_record(cell, index, stream, frame=frame)
    rows = []
    for spec in _readers(cell):
        for reading in spec.readings():
            if reading == "either":
                role, p = study.READING, math.nan
                rejected = bool(record["either_rejects"])
            else:
                role = spec.role(reading)
                p = study.reading_p(record, spec, reading)
                rejected = study.rejects(p, role, spec.null(reading))
            positive = role in (study.SIZE, study.POWER, study.CONTROL)
            rows.append(
                {
                    "property": FAMILY,
                    "cell": f"{spec.name}__{reading}",
                    "role": "positive" if positive else "diagnostic",
                    "replicate": index,
                    "n": spec.n,
                    "requested_replicates": requested,
                    "failed_replicates": 0,
                    "truth": study.LEVEL,
                    "estimate": 1.0 if math.isnan(p) else p,
                    "std_error": 1.0,
                    "covered": int(not rejected),
                    "rejected": int(rejected),
                    **{f"record_{name}": record[name] for name in study.RECORD_COLUMNS},
                }
            )
    return rows


def _cells_of(key: Key) -> list[str]:
    return [
        f"{FAMILY}/{spec.name}__{reading}"
        for spec in _readers(key[0])
        for reading in spec.readings()
    ]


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
    """The per-fit table: one record per key, from the side columns of its survival row."""
    first = rows.loc[rows["cell"].str.endswith("__survival") & ~rows["cell"].str.startswith("M2__")]
    columns = [f"record_{name}" for name in study.RECORD_COLUMNS]
    out = first.loc[:, columns].rename(columns=lambda c: c.removeprefix("record_"))
    return out.sort_values(["group", "replicate"], ignore_index=True)


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Each cell's verdict: the declared Wilson gates on the gated readings, recorded readings
    elsewhere; a D cell's size reading above its ceiling is a defect suspect and fails.

    The count is each row's ``rejected``, which :func:`_fit_key` sets from the run's p-value
    as :func:`~tests.studies.survival_calibration_local.gate_verdicts` counts it, so on the
    run's rows the verdicts are ``gates.csv``'s. Reading the rows, not the per-fit record, keeps
    the verdict on what the property differential perturbs.
    """
    summary, rates = apply_shared_verdicts(
        rows.loc[:, list(REPLICATE_COLUMNS)], study.STUDY, rate_labels=()
    )
    summary["passed"] = True
    for cell in study.CELLS.values():
        for reading in cell.readings():
            name = f"{cell.name}__{reading}"
            selected = rows.loc[(rows["property"] == FAMILY) & (rows["cell"] == name), "rejected"]
            if selected.empty:
                continue
            k = int(selected.astype(int).sum())
            verdict = study.reading_verdict(cell, reading, k, len(selected))["verdict"]
            where = (summary["property"] == FAMILY) & (summary["cell"] == name)
            summary.loc[where, "passed"] = verdict in ("pass", "reading")
    return finish(summary, rates)


def _reading(row: pd.Series) -> tuple[study.Cell, str, str]:
    """A summary row's declared cell, its reading and the reading's role."""
    cell, reading = str(row["cell"]).split("__", 1)
    spec = study.CELLS[cell]
    return spec, reading, study.READING if reading == "either" else spec.role(reading)


def _wilson_clause(
    name: str,
    applies: pf.Applies,
    judge: Callable[[study.Cell, float, float], pf.Judged],
) -> pf.Clause:
    """An S3 clause on the declared 95% Wilson interval (:func:`~tests.studies.survival_calibration_local.wilson`).

    The shared :func:`~tests.studies.evidence.property_failures.proportion_clause` reads the
    summary's Clopper-Pearson interval, which is not the declared gate. Here the complete case
    is the Wilson interval of the surviving rejections, and the candidates add ``j`` of the
    ``k`` lost fits to the rejections over ``replicates + k``, for every ``j``: a Wilson endpoint
    is monotone in the count and a rejection is ``{0, 1}``, so the set is exact (``support``).
    """

    def interval(rejections: int, replicates: int) -> tuple[float, float]:
        low, high = study.wilson(rejections, replicates)
        return float(low), float(high)

    def hits(row: pd.Series) -> int:
        return round(float(row["rejection_rate"]) * int(row["replicates"]))

    def read(ctx: pf.Context, row: pd.Series) -> pf.Judged:
        return judge(_reading(row)[0], *interval(hits(row), int(row["replicates"])))

    def candidates(ctx: pf.Context, row: pd.Series) -> list[tuple[str, pf.Judged]]:
        k, survivors, spec = ctx.k(row), int(row["replicates"]), _reading(row)[0]
        return [
            (f"j={j} rejected", judge(spec, *interval(hits(row) + j, survivors + k)))
            for j in range(k + 1)
        ]

    return pf.Clause(name, "S3", applies, read, candidates, imputation=pf.SUPPORT)


def _rules() -> tuple[pf.FamilyRule, ...]:
    """The size and power gates of :func:`~tests.studies.survival_calibration_local.gate_verdicts`, by row.

    A D cell's size reading, whose Wilson lower limit above the ceiling is a defect suspect,
    sits on a diagnostic row, which the accounting does not read: no clause declares it, and a
    lost fit there is recorded by the stamp alone.
    """

    def role_is(role: str) -> pf.Applies:
        return lambda ctx, row: _reading(row)[2] == role

    def size(spec: study.Cell, low: float, high: float) -> pf.Judged:
        return pf.Judged(study.SIZE_CEILING - high, bool(high <= study.SIZE_CEILING))

    def control(spec: study.Cell, low: float, high: float) -> pf.Judged:
        return pf.Judged(study.CONTROL_CEILING - high, bool(high <= study.CONTROL_CEILING))

    def power(spec: study.Cell, low: float, high: float) -> pf.Judged:
        floor = study.MUTATION_FLOOR if spec.mutation is not None else study.POWER_FLOOR
        return pf.Judged(low - floor, bool(low >= floor))

    return (
        pf.FamilyRule(
            families=frozenset({FAMILY}),
            shared="summarize_properties",
            clauses=(
                _wilson_clause("size: Wilson upper at most 0.075", role_is(study.SIZE), size),
                _wilson_clause(
                    "power: Wilson lower at least its floor", role_is(study.POWER), power
                ),
                _wilson_clause(
                    "control: Wilson upper at most 0.20", role_is(study.CONTROL), control
                ),
            ),
        ),
    )


#: The failure accounting's declared rules: each row is its own gate (``row``), and every
#: clause reads the declared Wilson interval of ``gates.csv``. Without them a lost fit in one
#: cell has no rule, and :func:`~tests.studies.evidence.property_failures.correct_properties`
#: reads the whole family's ``property_passed`` false.
PROPERTY_RULES = _rules()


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

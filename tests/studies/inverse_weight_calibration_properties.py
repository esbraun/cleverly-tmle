"""The property cells of ``inverse-weight-calibration`` (X132 plan rev 13, section 5.3).

Two families, :data:`~tests.studies.inverse_weight_calibration.INVERSE_WEIGHT` and
:data:`~tests.studies.inverse_weight_calibration.BALANCE`. A key is ``(group, index, requested,
stream)``: replicate ``index`` of a declared fit group, ``requested`` the group's count and
``stream`` the seed stream. A smoke passes a ``budget``, which caps every group at that count
and reads the smoke stream, so a smoke never draws a declared key. Each key draws its own sample
from :func:`~tests.studies.inverse_weight_calibration.sample_seed`, outside the fit, so its rows
are a function of the key alone: the run checkpoints each key in the shared driver's scratch and
resumes from it, and a shard (:func:`shard_payloads`) fits what the unsharded run fits.

Each key writes one row per cell that reads its group, with ``rejected`` the cell's reading (an
unreadable fit counts on the unfavourable side of its gate,
:func:`~tests.studies.inverse_weight_calibration.counts`) and, for B1, ``estimate`` the SMD of
``W1`` and ``std_error`` its null-form SE. The rows carry the per-fit record of
:data:`~tests.studies.inverse_weight_calibration.RECORD_COLUMNS` as side columns, which
:func:`fit_records` keeps; :func:`summarize_properties` reads the gates of
:func:`~tests.studies.inverse_weight_calibration.gate_verdicts`, which
:func:`generate_property_artifacts` also publishes as
:data:`~tests.studies.inverse_weight_calibration.GATES_ARTIFACT`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import inverse_weight_calibration as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.studies.evidence.property_verdicts import apply_shared_verdicts, finish
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed

#: A lost fit is read by the accounting at this bound (the value every module declares).
FAILURE_BOUND = 0.01
#: The draw-level statistic the accounting reports for each lost key.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

#: The two-sided 95% multiplier B1's row reads as its own ``rejected`` (a reading only).
_Z95 = 1.959963984540054

Key = tuple[str, int, int, str]


def payloads(budget: int | None = None) -> list[Key]:
    """Every property key, group-major: the declared run, or a smoke capped at ``budget`` per
    group on the smoke stream."""
    keys: list[Key] = []
    for name, group in study.GROUPS.items():
        if budget:
            count, chosen = min(budget, group.replicates), study.SMOKE_STREAM
        else:
            count, chosen = group.replicates, study.STREAMS[name]
        keys += [(name, index, count, chosen) for index in range(count)]
    return keys


def shard_payloads(shard: tuple[int, int], budget: int | None = None) -> list[Key]:
    """Shard ``(index, total)``: the ``index``-th contiguous replicate block of every group.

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
    group, index, _requested, stream = key
    return study.draw(study.GROUPS[group], index, stream)


def _row(cell: study.Cell, record: dict[str, Any], requested: int) -> dict[str, Any]:
    if cell.rule == study.RATIO:
        estimate, se = float(record["w1_smd"]), float(record["w1_se"])
        rejected = bool(math.isfinite(estimate) and math.isfinite(se) and abs(estimate) > _Z95 * se)
        truth = 0.0
    else:
        k, _ = study.counts(cell, np.array([record[cell.column]], dtype=float))
        rejected = bool(k)
        value = float(record[cell.column])
        estimate, se, truth = (value if math.isfinite(value) else -1.0), 1.0, study.LEVEL
    return {
        "property": cell.family,
        "cell": cell.name,
        "role": "positive" if cell.gated else "diagnostic",
        "replicate": int(record["replicate"]),
        "n": int(record["n"]),
        "requested_replicates": requested,
        "failed_replicates": 0,
        "truth": truth,
        "estimate": estimate,
        "std_error": se,
        "covered": int(not rejected),
        "rejected": int(rejected),
        **{f"record_{name}": record[name] for name in study.RECORD_COLUMNS},
    }


def _fit_key(key: Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    group, index, requested, stream = key
    record = study.key_record(study.GROUPS[group], index, stream, frame=frame)
    return [_row(cell, record, requested) for cell in study.cells_of(group)]


def _cells_of(key: Key) -> list[str]:
    return [f"{cell.family}/{cell.name}" for cell in study.cells_of(key[0])]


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
        ``None`` for the declared run; a smoke's cap on every group, on the smoke stream.

    Returns
    -------
    pandas.DataFrame
        The property rows.
    """
    rows = _fit(payloads(budget), n_jobs)
    for family, declared in study.PROPERTY_CELLS.items():
        cells = set(rows.loc[rows["property"] == family, "cell"])
        if cells != set(declared):
            raise RuntimeError(f"{family} cells {sorted(cells ^ set(declared))} differ")
    return rows


def generate_property_artifacts(
    *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The property rows and, from the same fits, the published table of the declared gates."""
    rows = generate_property_rows(n_jobs=n_jobs, budget=budget)
    return rows, {study.GATES_ARTIFACT: row_verdicts(rows)}


def generate_shard_rows(
    shard: tuple[int, int], *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> pd.DataFrame:
    """Fit one shard's keys (:func:`shard_payloads`), for a run split across machines."""
    return _fit(shard_payloads(shard, budget), n_jobs)


def shard_checkpoints(
    shard: tuple[int, int] | None, budget: int | None = None
) -> list[tuple[str, str, int]]:
    """The ``(label, cell, replicate)`` of every property checkpoint of one shard, or the run."""
    keys = payloads(budget) if shard is None else shard_payloads(shard, budget)
    return [("properties", _cell_of(key), _replicate_of(key)) for key in keys]


def fit_records(rows: pd.DataFrame) -> pd.DataFrame:
    """The per-fit table: one record per key, from the side columns of its group's first cell."""
    first = {study.cells_of(group)[0].name for group in study.GROUPS}
    chosen = rows.loc[rows["cell"].isin(first)]
    columns = [f"record_{name}" for name in study.RECORD_COLUMNS]
    out = chosen.loc[:, columns].rename(columns=lambda c: c.removeprefix("record_"))
    return out.sort_values(["group", "replicate"], ignore_index=True)


def row_verdicts(rows: pd.DataFrame) -> pd.DataFrame:
    """Each cell's count, rate, bound and verdict, read off the published rows alone.

    A rate cell counts ``rejected``, which :func:`_row` already sets on the unfavourable side
    of the gate for an unreadable fit, so this equals
    :func:`~tests.studies.inverse_weight_calibration.gate_verdicts` on the per-fit records;
    B1 reads ``estimate`` (the SMD of ``W1``) and ``std_error``. Reading the rows rather than
    the side columns lets the property differential judge the module on synthetic rows.
    """
    out = []
    for cell in study.CELLS.values():
        group = rows.loc[rows["cell"] == cell.name]
        if group.empty:
            continue
        entry: dict[str, Any] = {"cell": cell.name, "group": cell.group, "rule": cell.rule}
        if cell.rule == study.RATIO:
            smd = group["estimate"].to_numpy(dtype=float)
            se = group["std_error"].to_numpy(dtype=float)
            finite = np.isfinite(smd) & np.isfinite(se)
            ratio, low, high = study.ratio_interval(
                smd[finite], se[finite], stream_seed(study.STUDY, "B1", "bootstrap")
            )
            ok = bool(finite.all()) and study.RATIO_BAND[0] <= low and high <= study.RATIO_BAND[1]
            entry.update(
                replicates=len(group),
                rejections=int((~finite).sum()),
                rate=ratio,
                low=low,
                high=high,
                verdict="pass" if ok else "red",
            )
        else:
            k, r = int(group["rejected"].sum()), len(group)
            gated = cell.rule != study.READING
            entry.update(
                replicates=r,
                rejections=k,
                rate=k / r,
                low=float(study.lower_bound(k, r)),
                high=float(study.upper_bound(k, r)),
                verdict=("pass" if study.passes(cell, k, r) else "red") if gated else "reading",
            )
        out.append(entry)
    return pd.DataFrame(out)


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Each cell's verdict: the declared gates on the gated cells, recorded readings elsewhere."""
    summary, rates = apply_shared_verdicts(
        rows.loc[:, list(REPLICATE_COLUMNS)], study.STUDY, rate_labels=()
    )
    summary["passed"] = True
    for verdict in row_verdicts(rows).itertuples(index=False):
        where = summary["cell"] == verdict.cell
        summary.loc[where, "passed"] = verdict.verdict in ("pass", "reading")
    return finish(summary, rates)


@dataclass(frozen=True)
class DeclaredCell:
    """A declared cell as the property differential reads it (``property``, ``cell``, ``role``,
    ``n``)."""

    property: str
    cell: str
    role: str
    n: int


def declared_cells() -> tuple[DeclaredCell, ...]:
    """Every declared cell, for the property differential's synthetic rows."""
    return tuple(
        DeclaredCell(
            cell.family,
            name,
            "positive" if cell.gated else "diagnostic",
            study.GROUPS[cell.group].n,
        )
        for name, cell in study.CELLS.items()
    )


#: The differential's replicate cap: every cell keeps its shape at this size.
DIFFERENTIAL_BUDGET = 200


def differential_cells() -> tuple[str, ...]:
    """The cells the differential reads: all of them (each row is its own group)."""
    return tuple(f"{cell.family}/{name}" for name, cell in study.CELLS.items())


def _cell(row: pd.Series) -> study.Cell:
    return study.CELLS[str(row["cell"])]


def _bound_clause(
    name: str, applies: pf.Applies, judge: Callable[[study.Cell, int, int], pf.Judged]
) -> pf.Clause:
    """An S3 clause on the declared one-sided 99% Clopper-Pearson bound.

    The shared :func:`~tests.studies.evidence.property_failures.proportion_clause` reads the
    summary's two-sided interval, which is not the declared gate. The complete case is the
    surviving count; the candidates add ``j`` of the ``k`` lost fits to the rejections over
    ``replicates + k``, for every ``j``: a bound is monotone in the count and a rejection is
    ``{0, 1}``, so the set is exact (``support``).
    """

    def hits(row: pd.Series) -> int:
        return round(float(row["rejection_rate"]) * int(row["replicates"]))

    def read(ctx: pf.Context, row: pd.Series) -> pf.Judged:
        return judge(_cell(row), hits(row), int(row["replicates"]))

    def candidates(ctx: pf.Context, row: pd.Series) -> list[tuple[str, pf.Judged]]:
        k, survivors = ctx.k(row), int(row["replicates"])
        return [
            (f"j={j} rejected", judge(_cell(row), hits(row) + j, survivors + k))
            for j in range(k + 1)
        ]

    return pf.Clause(name, "S3", applies, read, candidates, imputation=pf.SUPPORT)


def _ratio_judged(frame: pd.DataFrame) -> pf.Judged:
    """B1's verdict on one frame of SMDs and SEs: its 99% bootstrap interval in the band."""
    seed = stream_seed(study.STUDY, "B1", "bootstrap")
    _, low, high = study.ratio_interval(
        frame["estimate"].to_numpy(dtype=float), frame["std_error"].to_numpy(dtype=float), seed
    )
    lower, upper = study.RATIO_BAND
    return pf.Judged(min(low - lower, upper - high), bool(lower <= low and high <= upper))


def _ratio_read(ctx: pf.Context, row: pd.Series) -> pf.Judged:
    return _ratio_judged(ctx.cell(row["property"], row["cell"]))


def _ratio_candidates(ctx: pf.Context, row: pd.Series) -> list[tuple[str, pf.Judged]]:
    """B1's lost fits, filled by the shared SE-ratio set (RM39a2,
    :func:`~tests.studies.evidence.property_failures.se_ratio_sets`): the SEs at the survivor
    maximum with the SMDs at their mean, then the SEs at the survivor minimum with the SMDs at
    each vertex split. The set holds both extremes of the point ratio; each candidate's interval
    is B1's own bootstrap with its seed, so a lost fit passes only if every fill passes."""
    group = ctx.cell(row["property"], row["cell"])
    return [
        (label, _ratio_judged(frame))
        for label, frame in pf.se_ratio_sets(group, ctx.k(row), truth_varies=False)
    ]


def _rules() -> tuple[pf.FamilyRule, ...]:
    """The gates of :func:`~tests.studies.inverse_weight_calibration.gate_verdicts`, by row.

    The readings sit on diagnostic rows, which the accounting does not read. B1's bootstrap
    ratio reads the shared SE-ratio candidate set (:func:`_ratio_candidates`): a lost fit is
    filled at the extremes of the ratio, and B1 passes only if every fill passes.
    """

    def rule_is(*rules: str) -> pf.Applies:
        return lambda ctx, row: _cell(row).rule in rules

    def gate(cell: study.Cell) -> float:
        if cell.bound is None:
            raise ValueError(f"{cell.name}: a bound clause needs the cell's bound")
        return float(cell.bound)

    def ceiling(cell: study.Cell, k: int, r: int) -> pf.Judged:
        high = float(study.upper_bound(k, r))
        return pf.Judged(gate(cell) - high, bool(high <= gate(cell)))

    def floor(cell: study.Cell, k: int, r: int) -> pf.Judged:
        low = float(study.lower_bound(k, r))
        ok = low > gate(cell) if cell.rule == study.ABOVE else low >= gate(cell)
        return pf.Judged(low - gate(cell), bool(ok))

    bounds = (
        _bound_clause(
            "ceiling: 99% upper bound at most its ceiling", rule_is(study.CEILING), ceiling
        ),
        _bound_clause(
            "floor: 99% lower bound at least (S3c: above) its floor",
            rule_is(study.FLOOR, study.ABOVE),
            floor,
        ),
    )
    ratio = pf.Clause(
        "B1: 99% bootstrap interval of the SE ratio in [0.93, 1.07]",
        "S5",
        rule_is(study.RATIO),
        _ratio_read,
        _ratio_candidates,
    )
    return (
        pf.FamilyRule(
            families=frozenset({study.INVERSE_WEIGHT}),
            shared="summarize_properties",
            clauses=bounds,
        ),
        pf.FamilyRule(
            families=frozenset({study.BALANCE}),
            shared="summarize_properties",
            clauses=(*bounds, ratio),
        ),
    )


#: The study this module reads, for the property differential.
STUDY = study.STUDY

#: The failure accounting's declared rules: each row is its own gate.
PROPERTY_RULES = _rules()


__all__ = [
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "declared_cells",
    "fit_records",
    "generate_property_artifacts",
    "generate_property_rows",
    "generate_shard_rows",
    "payloads",
    "row_verdicts",
    "shard_checkpoints",
    "shard_payloads",
    "summarize_properties",
]

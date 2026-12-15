"""The property cells of ``cumulative-bound-rate`` (X164-F5 plan section 4).

One family, :data:`~tests.studies.cumulative_bound_rate.FAMILY`, one cell per group, estimator,
estimand and arm (:func:`~tests.studies.cumulative_bound_rate.cells_of`). A key is ``(group,
index, requested, stream)``: replicate ``index`` of a declared fit group, ``requested`` the
group's count and ``stream`` its cell's seed stream. A smoke passes a ``budget``, which caps every
group at that count and reads the smoke stream, so a smoke never draws a declared key. Each key
draws its sample from :func:`~tests.studies.cumulative_bound_rate.sample_seed` outside the fit, so
its rows are a function of the key alone: the run checkpoints each key in the shared driver's
scratch and resumes from it, and a shard (:func:`shard_payloads`) fits what the unsharded run
fits.

Each key writes one row per cell of its group: the estimate, the plug-in SE, ``covered`` by the
plug-in interval, and the per-fit record of
:data:`~tests.studies.cumulative_bound_rate.RECORD_COLUMNS` as side columns. A cell some gate of
:func:`~tests.studies.cumulative_bound_rate.gate_table` reads is a ``positive`` row; every other
cell is ``diagnostic``, a reading the accounting does not read. :func:`summarize_properties`
passes a positive cell when every gate that reads it passes; :func:`generate_property_artifacts`
publishes the gates and the readings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from cleverly.utils.bounds import resolve_cumulative_g_bounds
from tests.parallel import STUDY_JOBS
from tests.studies import cumulative_bound_rate as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.studies.evidence.property_verdicts import apply_shared_verdicts, finish
from tests.studies.evidence.replication import fit_properties

#: A gate reads paired metrics across cells, controls and an exact identity; a lost fit has no candidate
#: value the study can defend, so a positive row that lost one is red (``unaccountable_clause``).
FAILURE_BOUND = 0.0
#: The draw-level statistic the accounting reports for each lost key.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

Key = tuple[str, int, int, str]


def payloads(budget: int | None = None) -> list[Key]:
    """Every property key, group-major: the declared run, or a smoke capped at ``budget`` per
    group on the smoke stream."""
    keys: list[Key] = []
    for name, group in study.GROUPS.items():
        if budget:
            count, chosen = min(budget, group.replicates), study.SMOKE_STREAM
        else:
            count, chosen = group.replicates, study.STREAMS[group.cell]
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
    return study.draw(study.GROUPS[group].cell, index, stream)


_GATED = frozenset(study.gated_cells())


def row(record: dict[str, Any], requested: int) -> dict[str, Any]:
    tag = next(t for t, name in study.ESTIMANDS.items() if name == record["estimand"])
    cell = study.cell_name(record["group"], record["estimator"], tag, record["arm"])
    truth = float(record["truth"])
    covered = bool(record["low"] <= truth <= record["high"])
    return {
        "property": study.FAMILY,
        "cell": cell,
        "role": "positive" if cell in _GATED else "diagnostic",
        "replicate": int(record["replicate"]),
        "n": int(record["n"]),
        "requested_replicates": requested,
        "failed_replicates": 0,
        "truth": truth,
        "estimate": float(record["psi"]),
        "std_error": float(record["se_plugin"]),
        "covered": int(covered),
        "rejected": int(not covered),
        **{f"record_{name}": record[name] for name in study.RECORD_COLUMNS},
    }


def _fit_key(key: Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    group, index, requested, stream = key
    records = study.key_rows(study.GROUPS[group], index, stream, frame)
    written = {r["cell"]: r for r in (row(record, requested) for record in records)}
    return [written[cell] for cell in study.cells_of(group)]


def _cells_of(key: Key) -> list[str]:
    return [f"{study.FAMILY}/{cell}" for cell in study.cells_of(key[0])]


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
    """Fit every key; one row per cell and key, with the per-fit record as side columns.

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
    """The property rows and, from the same fits, the gates and the readings."""
    rows = generate_property_rows(n_jobs=n_jobs, budget=budget)
    return rows, {
        study.GATES_ARTIFACT: study.gate_table(rows),
        study.READINGS_ARTIFACT: study.reading_table(rows),
    }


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
    """The per-fit table: one record per fit and estimand, from the side columns."""
    columns = ["replicate", "estimate", "std_error", "truth", "covered"]
    columns += [f"record_{name}" for name in study.RECORD_COLUMNS]
    out = rows.loc[:, columns].rename(columns=lambda c: c.removeprefix("record_"))
    return out.sort_values(
        ["group", "estimator", "estimand", "arm", "replicate"], ignore_index=True
    )


def cell_verdicts(rows: pd.DataFrame) -> dict[str, bool]:
    """Each gated cell's verdict: every gate that reads it passes."""
    gates = study.gate_table(rows)
    passed = dict.fromkeys(_GATED, True)
    if gates.empty:
        return passed
    for gate in gates.loc[gates["verdict"].isin(("pass", "red"))].itertuples(index=False):
        for cell in str(gate.cells).split(";"):
            passed[cell] = passed.get(cell, True) and gate.verdict == "pass"
    return passed


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Each cell's verdict: the declared gates on the gated cells, recorded readings elsewhere."""
    summary, rates = apply_shared_verdicts(
        rows.loc[:, list(REPLICATE_COLUMNS)], study.STUDY, rate_labels=()
    )
    summary["passed"] = True
    for cell, passed in cell_verdicts(rows).items():
        summary.loc[summary["cell"] == cell, "passed"] = passed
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
            study.FAMILY,
            cell,
            "positive" if cell in _GATED else "diagnostic",
            study.GROUPS[group].n,
        )
        for group in study.GROUPS
        for cell in study.cells_of(group)
    )


#: The differential's replicate cap: every cell keeps its shape at this size.
DIFFERENTIAL_BUDGET = 50

#: The differential's per-row cost relative to ``SHARD_COST``'s two-minute group: each kind's
#: summary reads 6,400 rows split over many small cells and takes about 0.48 s on one core, six
#: times the rate that sizing assumes.  Without it three groups of about 2,600 kinds each run
#: about 21 minutes, close to the per-unit CI budget; with it each group runs about 5 minutes (measured 275-315 s).
DIFFERENTIAL_COST_FACTOR = 6


def differential_cells() -> tuple[str, ...]:
    """The cells the differential reads: every cell, since a gate pairs a gated cell with its
    comparator arm and :func:`generate_property_rows` refuses a partial family."""
    return tuple(f"{study.FAMILY}/{cell}" for cell in study.PROPERTY_CELLS[study.FAMILY])


def synthetic_columns(spec: DeclaredCell, rng: Any) -> dict[str, Any]:
    """The per-fit side columns of a synthetic row of ``spec``: every fit shows its interval,
    nothing clips, nothing is withheld, and ten fits per key meet the identity and keep it, so
    the gates read only the estimates."""
    group, estimator, tag, arm = spec.cell.split("__")
    bound = resolve_cumulative_g_bounds(study.ARMS[arm], spec.n)[0]
    record: dict[str, Any] = {
        "group": group,
        "estimator": estimator,
        "arm": arm,
        "estimand": study.ESTIMANDS[tag],
        "seed": 0,
        "seconds": 0.0,
        "low": float("nan"),
        "high": float("nan"),
        "se_shown": float("nan"),
        "status": "influence_curve",
        "shown": 1,
        "trigger": "",
        "vrs": float(rng.uniform(0.0, 0.1)),
        "kish": float(spec.n),
        "bound": bound,
        "max_weight": 1.0 / 0.05,
        "identity_fits": 10.0,
        "identity_broken": 0.0,
    }
    for name in study.RECORD_COLUMNS:
        record.setdefault(name, 0.05 if name.startswith("min_g") else 0.0)
    return {f"record_{name}": record[name] for name in study.RECORD_COLUMNS}


def _verdict_read(ctx: Any, row: pd.Series) -> pf.Judged:
    passed = bool(row["passed"])
    return pf.Judged(0.0 if passed else -1.0, passed)


def _reads(ctx: Any, row: pd.Series) -> list[tuple[str, str]]:
    return [(study.FAMILY, cell) for cell in study.gated_cells()[str(row["cell"])]]


def _rules() -> tuple[pf.FamilyRule, ...]:
    # Not accountable: each gate reads a paired metric across arms, a control's metric, a floor
    # over the fits that show an interval, an exact identity or a trigger count, and a lost fit
    # has no candidate value the study can defend, so a positive row whose cells lost one is red
    # at any bound.
    return (
        pf.FamilyRule(
            families=frozenset({study.FAMILY}),
            shared="summarize_properties",
            clauses=(
                pf.unaccountable_clause(
                    "the declared gates of cumulative-bound-rate on the cell",
                    statistic="absolute and paired-relative metric lines, the declared "
                    "controls, the near-violation floor, an exact identity and the trigger "
                    "reconstruction",
                    read=_verdict_read,
                    applies=pf.roles("positive"),
                    reads=_reads,
                ),
            ),
        ),
    )


#: The study this module reads, for the property differential.
STUDY = study.STUDY

#: The failure accounting's declared rules.
PROPERTY_RULES = _rules()


__all__ = [
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "cell_verdicts",
    "declared_cells",
    "fit_records",
    "generate_property_artifacts",
    "generate_property_rows",
    "generate_shard_rows",
    "payloads",
    "row",
    "shard_checkpoints",
    "shard_payloads",
    "summarize_properties",
]

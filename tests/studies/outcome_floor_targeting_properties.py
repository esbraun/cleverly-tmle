"""The property cells of ``outcome-floor-targeting``: one sample per key, fitted once for each floor.

A key is ``(cell, replicate, kept, root)``: sample ``replicate`` of a cell of
:data:`tests.studies.outcome_floor_targeting.CELLS`, ``kept`` the cell's count and ``root`` the entropy of
its draws. A smoke passes a ``budget``, which caps every cell and reads the smoke's own root, so a smoke
never draws a declared sample. The key alone decides its sample, so the run checkpoints each key and
resumes from any subset of them, in any order.

Each key writes one row per target and reading. A tree hazard cell also has the target ``fit``, whose
estimate is the largest risk of the fit; that row, and every row of the ``start`` reading, carries a
standard error of 1 and no coverage. A row whose interval the library withholds has no standard error
and counts as a miss. The side columns are :data:`~tests.studies.outcome_floor_targeting.SIDE_COLUMNS`.
``gates.csv`` and ``readings.csv`` are computed from these rows alone.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import outcome_floor_targeting as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts, replication
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.studies.evidence.property_verdicts import apply_shared_verdicts, finish
from tests.studies.evidence.replication import fit_property_rows

STUDY = study.STUDY
#: The checkpoint label of the property loop.
PROPERTIES_LABEL: Final[str] = "properties"

#: A fit that raises is a runaway in a tree hazard cell, and its key returns. Elsewhere no failure is
#: expected. The gates pair readings of one sample, for which no candidate value can be defended, so a
#: gated row that lost a sample is red (``unaccountable_clause``).
FAILURE_BOUND: Final[float] = 0.0
#: The draw-level statistic the accounting reports for each lost key.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

Key = tuple[str, int, int, int]

COLUMNS: Final[tuple[str, ...]] = (*REPLICATE_COLUMNS, *study.SIDE_COLUMNS)


def payloads(budget: int | None = None) -> list[Key]:
    """Every key, one cell after another: the declared run, or a smoke capped at ``budget``."""
    root = study.SMOKE_SEED if budget else study.PROPERTY_SEED
    keys: list[Key] = []
    for cell in study.CELLS.values():
        kept = min(budget, cell.kept) if budget else cell.kept
        keys += [(cell.name, index, kept, root) for index in range(kept)]
    return keys


def _readings(key: Key) -> tuple[str, ...]:
    """The readings the key writes: a control can stop at its own count."""
    cell = study.CELLS[key[0]]
    return tuple(name for name in cell.readings if key[1] < cell.samples(name))


def _draw(key: Key) -> pd.DataFrame:
    """The sample, drawn outside the fit so that a defect of the law stops the run."""
    name, index, _, root = key
    cell = study.CELLS[name]
    return cell.law.draw(cell.n, study.sample_rng(name, index, root))


def _fit(key: Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    name, index, requested, _ = key
    cell = study.CELLS[name]
    found = study.fit_sample(cell, frame, _readings(key))
    return [
        {
            "property": study.FAMILY,
            "cell": study.property_cell(name, target, reading),
            "role": study.role_of(cell, target, reading),
            "replicate": index,
            "n": cell.n,
            "requested_replicates": min(requested, cell.samples(reading)),
            "failed_replicates": 0,
            "truth": cell.truths[target],
            **found[target, reading],
        }
        for reading in _readings(key)
        for target in cell.targets
    ]


def _cells_of(key: Key) -> list[str]:
    cell = study.CELLS[key[0]]
    return [
        f"{study.FAMILY}/{study.property_cell(cell.name, target, reading)}"
        for reading in _readings(key)
        for target in cell.targets
    ]


def _cell_of(key: Key) -> str:
    return f"{study.FAMILY}/{key[0]}"


def _replicate_of(key: Key) -> int:
    return key[1]


def _rows(keys: list[Key], n_jobs: int) -> pd.DataFrame:
    return fit_property_rows(
        keys,
        _fit,
        columns=COLUMNS,
        sort_by=None,
        draw=_draw,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
    )


def shard_checkpoints(shard: tuple[int, int] | None, *, budget: int | None = None) -> list[Path]:
    """The checkpoint of every property key of the run, or of one shard of it.

    Shard ``i`` of ``k`` holds every replicate ``r`` with ``r % k == i - 1`` of every cell
    (:func:`~tests.studies.evidence.replication.in_shard`), so the shards take the same time.
    """
    return [
        replication.checkpoint_file(
            STUDY.implementation, PROPERTIES_LABEL, _cell_of(key), _replicate_of(key)
        )
        for key in payloads(budget)
        if replication.in_shard(_replicate_of(key), shard)
    ]


def fit_shard(shard: tuple[int, int], *, n_jobs: int, budget: int | None = None) -> None:
    """Fit one shard's property keys into the run's checkpoints (``tests/canonical/primary_shards.py``)."""
    _rows(
        [key for key in payloads(budget) if replication.in_shard(_replicate_of(key), shard)], n_jobs
    )


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every key and return one row per target and reading.

    Parameters
    ----------
    n_jobs : int
        Worker processes.
    budget : int or None
        ``None`` for the declared run; a smoke's cap on every cell.

    Returns
    -------
    pandas.DataFrame
        The property rows, with the side columns.
    """
    rows = _rows(payloads(budget), n_jobs)
    undeclared = set(rows["cell"].unique()) - set(study.PROPERTY_CELLS[study.FAMILY])
    if undeclared:
        raise RuntimeError(f"cells {sorted(undeclared)} are not declared")
    return rows


def generate_property_artifacts(
    *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The property rows and, from the same fits, the gates and the readings."""
    rows = generate_property_rows(n_jobs=n_jobs, budget=budget)
    return rows, {
        study.GATES_FILE: study.gate_table(rows),
        study.READINGS_FILE: study.reading_table(rows),
    }


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Each cell's verdict: every gate that decides it on a gated or control row, none elsewhere."""
    summary, rates = apply_shared_verdicts(
        rows.loc[:, list(REPLICATE_COLUMNS)], STUDY, rate_labels=()
    )
    passed = study.gate_table(rows).groupby("cell")["passed"].all()
    summary["passed"] = [
        True if role == "diagnostic" else bool(passed[cell])
        for cell, role in zip(summary["cell"], summary["role"], strict=True)
    ]
    return finish(summary, rates)


def _paired(cell: study.Cell) -> bool:
    """Whether a verdict of the cell reads more than its own row."""
    return cell.kind in ("stability", "spread")


def _groups() -> tuple[tuple[str, ...], ...]:
    """The rows a verdict pairs: a whole tree hazard or neighbour cell, and else one row."""
    out: list[tuple[str, ...]] = []
    for cell in study.CELLS.values():
        names = [study.property_cell(cell.name, *pair) for pair in study.readings_of(cell)]
        out += [tuple(names)] if _paired(cell) else [(name,) for name in names]
    return tuple(out)


PROPERTY_GROUPS: Final[Mapping[str, tuple[tuple[str, ...], ...]]] = {study.FAMILY: _groups()}


def _verdict_read(ctx: Any, row: pd.Series) -> pf.Judged:
    passed = bool(row["passed"])
    return pf.Judged(0.0 if passed else -1.0, passed)


def _reads(ctx: Any, row: pd.Series) -> list[tuple[str, str]]:
    """A gated or control row reads its own cell, and in a paired cell every row of the sample."""
    cell, _, _ = study.split_name(str(row["cell"]))
    if not _paired(cell):
        return [(study.FAMILY, str(row["cell"]))]
    return [
        (study.FAMILY, study.property_cell(cell.name, *pair)) for pair in study.readings_of(cell)
    ]


#: The failure accounting's declared rule.
PROPERTY_RULES = (
    pf.FamilyRule(
        families=frozenset({study.FAMILY}),
        shared="summarize_properties",
        clauses=(
            pf.unaccountable_clause(
                "the declared gates of outcome-floor-targeting on the cell",
                statistic="standardized bias, exact coverage and runaway rates, bootstrap SE and "
                "spread ratios, and differences paired with the fixed pair",
                read=_verdict_read,
                applies=pf.roles("positive", "control"),
                reads=_reads,
            ),
        ),
    ),
)


@dataclass(frozen=True)
class DeclaredCell:
    """A declared cell as the property differential reads it."""

    property: str
    cell: str
    role: str
    n: int


@functools.cache
def declared_cells() -> tuple[DeclaredCell, ...]:
    """Every declared cell, for the property differential's synthetic rows."""
    return tuple(
        DeclaredCell(
            study.FAMILY,
            study.property_cell(cell.name, *pair),
            study.role_of(cell, *pair),
            cell.n,
        )
        for cell in study.CELLS.values()
        for pair in study.readings_of(cell)
    )


#: The differential's replicate cap: a cell keeps its shape at this size.
DIFFERENTIAL_BUDGET = 50


#: The cells the differential reads, whole, because a verdict of a paired cell reads each of its
#: rows. One clause judges every cell, so these five reach each of the 19 gates and the rest add
#: only time.
DIFFERENTIAL_STUDY_CELLS: Final[tuple[str, ...]] = (
    "cost",
    "cost_fitted",
    "tree_1000",
    "near_4000",
    "pricing_5",
)


def differential_cells() -> tuple[str, ...]:
    """Every row of :data:`DIFFERENTIAL_STUDY_CELLS`."""
    return tuple(
        f"{study.FAMILY}/{study.property_cell(name, *pair)}"
        for name in DIFFERENTIAL_STUDY_CELLS
        for pair in study.readings_of(study.CELLS[name])
    )


def synthetic_columns(spec: DeclaredCell, rng: Any) -> dict[str, Any]:
    """The side columns of a synthetic row: a fit that converged and did not run away."""
    return {
        "withheld": 0,
        "raised": 0,
        "converged": 1,
        "limited": 0,
        "runaway": 0,
        "steps": 3,
        "lower": 1e-5,
        "upper": 0.9995,
        "few_events": 0,
    }


__all__ = [
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "declared_cells",
    "generate_property_artifacts",
    "generate_property_rows",
    "payloads",
    "summarize_properties",
]

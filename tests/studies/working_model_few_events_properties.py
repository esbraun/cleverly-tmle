"""The property cells of ``working-model-few-events``: one replicate per key, read on each target.

A key is ``(cell, replicate, kept, root)``: replicate ``replicate`` of a fit set of
:data:`tests.studies.working_model_few_events.CELLS` or ``THIN_CELLS``, ``kept`` the set's count and ``root``
the entropy of its draws. A smoke passes a ``budget``, which caps every set and reads the smoke's own root,
so a smoke never draws a declared sample. The key alone decides its attempts, so the run checkpoints
each key and resumes from any subset of them, in any order.

Each key writes one row per target and reading. The side columns :data:`SIDE_COLUMNS` carry the interval's
width, its p-value, its degrees of freedom, the deciding rows, and what the replicate counted on the way.
``gates.csv``, ``attempts.csv`` and ``decisions.csv`` are computed from these rows alone.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import projection_thin_cells as thin
from tests.studies import working_model_few_events as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts, replication
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.studies.evidence.property_verdicts import apply_shared_verdicts, finish
from tests.studies.evidence.replication import fit_property_rows

STUDY = study.STUDY
#: The checkpoint label of the property loop.
PROPERTIES_LABEL: Final[str] = "properties"

#: The refusals this study expects are part of a kept fit, so a recorded failure is an error no one
#: declared. No candidate value can be defended for the gates' statistics, so a gated row that lost a
#: fit is red (``unaccountable_clause``) under any bound.
FAILURE_BOUND: Final[float] = 0.01
#: The draw-level statistic the accounting reports for each lost key: read on the first attempt.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

Key = tuple[str, int, int, int]

SIDE_COLUMNS: Final[tuple[str, ...]] = (
    "width",
    "pvalue",
    "reference_df",
    "units",
    "deciding_rows",
    "fit_attempts",
    "silent_share",
    "withheld",
    "case",
    "bystander_today",
    *(f"withheld_{case}" for case in study.CLASSES),
    *(f"lost_{reason}" for reason in dict.fromkeys((*thin.LOST, *study.LOST))),
)
COLUMNS: Final[tuple[str, ...]] = (*REPLICATE_COLUMNS, *SIDE_COLUMNS)


def payloads(budget: int | None = None) -> list[Key]:
    """Every key, one fit set after another: the declared run, or a smoke capped at ``budget``."""
    root = study.SMOKE_SEED if budget else study.PROPERTY_SEED
    sizes = {name: cell.replicates for name, cell in study.CELLS.items()}
    sizes |= {name: cell.kept for name, cell in study.THIN_CELLS.items()}
    keys: list[Key] = []
    for name, size in sizes.items():
        kept = min(budget, size) if budget else size
        keys += [(name, index, kept, root) for index in range(kept)]
    return keys


def _law(name: str) -> tuple[Any, Any]:
    """The laws module and the law of a cell."""
    if name in study.CELLS:
        return study.laws, study.CELLS[name].law
    return study.thin_laws, study.THIN_CELLS[name].law


def _family(name: str) -> str:
    return study.FAMILY if name in study.CELLS else study.THIN_FAMILY


def _cell(name: str) -> Any:
    return study.CELLS[name] if name in study.CELLS else study.THIN_CELLS[name]


def _draw(key: Key) -> pd.DataFrame:
    """The first attempt's sample, drawn outside the fit so that a defect of the law stops the run."""
    name, index, _, root = key
    module, law = _law(name)
    return module.draw(law, study.sample_rng(name, index, 0, root))


def _row(key: Key, target: str, reading: str, truth: float, value: Any) -> dict[str, Any]:
    """The columns that both families fill alike. A side column that does not apply reads 0."""
    name, index, requested, _ = key
    cell = _cell(name)
    return dict.fromkeys(SIDE_COLUMNS, 0) | {
        "property": _family(name),
        "cell": thin.property_cell(name, target, reading),
        "role": cell.role(target, reading),
        "replicate": index,
        "n": cell.n,
        "requested_replicates": requested,
        "failed_replicates": 0,
        "truth": truth,
        "estimate": value["estimate"],
        "std_error": value["std_error"],
        "covered": int(value["low"] <= truth <= value["high"]),
        "rejected": int(value["pvalue"] < STUDY.margins.alpha),
        "width": value["high"] - value["low"],
        "pvalue": value["pvalue"],
        "reference_df": value["df"],
        "units": math.nan,
    }


def _fit(key: Key, drawn: Any) -> list[dict[str, Any]]:
    name, index, _, root = key

    def rngs(attempt: int) -> Any:
        return study.sample_rng(name, index, attempt, root)

    return _thin_fit(key, rngs) if name in study.THIN_CELLS else _rule_fit(key, rngs)


def _thin_fit(key: Key, rngs: Any) -> list[dict[str, Any]]:
    cell = study.THIN_CELLS[key[0]]
    kept = thin.kept_fit(cell, rngs)
    return [
        _row(key, target, reading, thin.truth_of(cell, target), kept.readings[target, reading])
        | {
            "units": kept.units[target],
            "deciding_rows": kept.rows[target],
            "fit_attempts": kept.attempts,
            **{f"lost_{reason}": count for reason, count in kept.lost.items()},
        }
        for target, reading in cell.pairs
    ]


def _rule_fit(key: Key, rngs: Any) -> list[dict[str, Any]]:
    cell = study.CELLS[key[0]]
    truths = study.laws.truths(cell.law)
    found = study.replicate_of(cell, rngs)
    rows = []
    for target, reading in cell.pairs:
        item = found[target]
        value = item.kept if reading == study.KEPT else item.today
        assert value is not None
        row = _row(key, target, reading, truths[target], value)
        row |= {"deciding_rows": value["rows"], "silent_share": value["share"]}
        if reading == study.TODAY:
            row["withheld"] = int(item.withheld_today)
        else:
            row |= {
                "fit_attempts": item.attempts,
                "case": study.CLASSES.index(item.case),
                "bystander_today": int(item.bystander_today),
                **{f"withheld_{case}": count for case, count in item.withheld.items()},
                **{f"lost_{reason}": count for reason, count in item.lost.items()},
            }
        rows.append(row)
    return rows


def _cells_of(key: Key) -> list[str]:
    name = key[0]
    return [f"{_family(name)}/{thin.property_cell(name, *pair)}" for pair in _cell(name).pairs]


def _cell_of(key: Key) -> str:
    return f"{_family(key[0])}/{key[0]}"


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

    Shard ``i`` of ``k`` holds every replicate ``r`` with ``r % k == i - 1`` of every fit set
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
    """Fit every key and return one row per reading.

    Parameters
    ----------
    n_jobs : int
        Worker processes.
    budget : int or None
        ``None`` for the declared run; a smoke's cap on every fit set.

    Returns
    -------
    pandas.DataFrame
        The property rows, with :data:`SIDE_COLUMNS`.
    """
    rows = _rows(payloads(budget), n_jobs)
    declared = {name for cells in study.PROPERTY_CELLS.values() for name in cells}
    undeclared = set(rows["cell"].unique()) - declared
    if undeclared:
        raise RuntimeError(f"cells {sorted(undeclared)} are not declared")
    return rows


def generate_property_artifacts(
    *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The property rows and, from the same fits, the gates, the attempts and the decisions."""
    rows = generate_property_rows(n_jobs=n_jobs, budget=budget)
    return rows, {
        study.GATES_FILE: study.gate_table(rows),
        study.ATTEMPTS_FILE: study.attempt_table(rows),
        study.DECISIONS_FILE: study.decision_table(rows),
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


def _groups(cells: Mapping[str, Any]) -> tuple[tuple[str, ...], ...]:
    """The readings of each target."""
    return tuple(
        tuple(thin.property_cell(cell.name, *pair) for pair in cell.pairs if pair[0] == target)
        for cell in cells.values()
        for target in cell.targets
    )


#: The readings a verdict pairs.
PROPERTY_GROUPS: Final[Mapping[str, tuple[tuple[str, ...], ...]]] = {
    study.FAMILY: _groups(study.CELLS),
    study.THIN_FAMILY: _groups(study.THIN_CELLS),
}


def _verdict_read(ctx: Any, row: pd.Series) -> pf.Judged:
    passed = bool(row["passed"])
    return pf.Judged(0.0 if passed else -1.0, passed)


def _reads(ctx: Any, row: pd.Series) -> list[tuple[str, str]]:
    """A gated or control row reads its own cell and the other readings of its target."""
    name, target, _ = str(row["cell"]).split("__")
    pairs = [pair for pair in _cell(name).pairs if pair[0] == target]
    return [(_family(name), thin.property_cell(name, *pair)) for pair in pairs]


#: The failure accounting's declared rule.
PROPERTY_RULES = (
    pf.FamilyRule(
        families=frozenset({study.FAMILY, study.THIN_FAMILY}),
        shared="summarize_properties",
        clauses=(
            pf.unaccountable_clause(
                "the declared gates of working-model-few-events on the cell",
                statistic="exact limits of a coverage and of withheld shares, a bootstrap of the "
                "root-mean-square SE ratio, a control and a paired width",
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
    cells: tuple[Any, ...] = (*study.CELLS.values(), *study.THIN_CELLS.values())
    return tuple(
        DeclaredCell(
            _family(cell.name),
            thin.property_cell(cell.name, *reading),
            cell.role(*reading),
            cell.n,
        )
        for cell in cells
        for reading in cell.pairs
    )


#: The differential's replicate cap: a cell keeps its shape at this size.
DIFFERENTIAL_BUDGET = 50
#: Each kind judges the 142 gates again, 0.23 s for 4,000 rows, so the 4,800 kinds share four groups.
DIFFERENTIAL_COST_FACTOR = 4


def differential_cells() -> tuple[str, ...]:
    """Every cell."""
    return tuple(
        f"{family}/{cell}" for family, cells in study.PROPERTY_CELLS.items() for cell in cells
    )


def synthetic_columns(spec: DeclaredCell, rng: Any) -> dict[str, Any]:
    """The side columns of a synthetic row: a first attempt kept, a unit width."""
    return dict.fromkeys(SIDE_COLUMNS, 0) | {
        "width": 1.0,
        "pvalue": 0.5,
        "reference_df": 5.0,
        "units": 6.0,
        "deciding_rows": 44.0,
        "fit_attempts": 1,
        "case": study.CLASSES.index(study.VARIES),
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

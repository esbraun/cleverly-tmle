"""The property cells of ``projection-thin-cells``: one kept fit per key, read on each target.

A key is ``(cell, replicate, kept, root)``: kept fit ``replicate`` of a fit set of
:data:`tests.studies.projection_thin_cells.CELLS`, ``kept`` the set's count and ``root`` the entropy of
its draws. A smoke passes a ``budget``, which caps every set and reads the smoke's own root, so a
smoke never draws a declared sample. The key alone decides its attempts, so the run checkpoints each
key and resumes from any subset of them, in any order.

Each key writes one row per reading: ``corrected`` for the shipped interval and ``first_order`` for the
paired control. A joint test carries its statistic as the estimate, its tested terms as the truth and a
standard error of 1, and only its rejections are read. The side columns :data:`SIDE_COLUMNS` carry the
interval's width, its p-value, its degrees of freedom (NaN at the reference of a dense fit), the units
and the rows that decide the target, the fewest thin rows on one regimen, and what the fit cost.
``gates.csv``, ``attempts.csv`` and ``counts.csv`` are computed from these rows alone.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import projection_thin_cells as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts, replication
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.studies.evidence.property_verdicts import apply_shared_verdicts, finish
from tests.studies.evidence.replication import fit_property_rows

STUDY = study.STUDY
#: The checkpoint label of the property loop.
PROPERTIES_LABEL: Final[str] = "properties"

#: The refusals this study expects are part of a kept fit, so a recorded failure is an error no one
#: declared. The gates pair arms and read a bootstrap of a root mean square, for which no candidate
#: value can be defended, so a gated row that lost a fit is red (``unaccountable_clause``).
FAILURE_BOUND: Final[float] = 0.0
#: The draw-level statistic the accounting reports for each lost key: read on the first attempt.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

Key = tuple[str, int, int, int]

SIDE_COLUMNS: Final[tuple[str, ...]] = (
    "width",
    "pvalue",
    "reference_df",
    "units",
    "deciding_rows",
    "followers",
    "fit_attempts",
    *(f"lost_{reason}" for reason in study.LOST),
)
COLUMNS: Final[tuple[str, ...]] = (*REPLICATE_COLUMNS, *SIDE_COLUMNS)


def payloads(budget: int | None = None, cells: Sequence[str] = tuple(study.CELLS)) -> list[Key]:
    """The keys of ``cells``, one fit set after another: the declared run, or a smoke capped at ``budget``."""
    root = study.SMOKE_SEED if budget else study.PROPERTY_SEED
    keys: list[Key] = []
    for cell in (study.CELLS[name] for name in cells):
        kept = min(budget, cell.kept) if budget else cell.kept
        keys += [(cell.name, index, kept, root) for index in range(kept)]
    return keys


def _readings(key: Key) -> list[tuple[str, str]]:
    """The readings the key writes: an ungated one stops at its own count."""
    cell = study.CELLS[key[0]]
    return [reading for reading in cell.pairs if key[1] < cell.replicates(reading[0])]


def _draw(key: Key) -> pd.DataFrame:
    """The first attempt's sample, drawn outside the fit so that a defect of the law stops the run."""
    name, index, _, root = key
    return study.laws.draw(study.CELLS[name].law, study.sample_rng(name, index, 0, root))


def _fit(key: Key, drawn: Any) -> list[dict[str, Any]]:
    name, index, requested, root = key
    cell = study.CELLS[name]
    kept = study.kept_fit(cell, lambda attempt: study.sample_rng(name, index, attempt, root))
    rows = []
    for target, reading in _readings(key):
        value, truth = kept.readings[target, reading], study.truth_of(cell, target)
        rows.append(
            {
                "property": study.FAMILY,
                "cell": study.property_cell(name, target, reading),
                "role": cell.role(target, reading),
                "replicate": index,
                "n": cell.n,
                "requested_replicates": min(requested, cell.replicates(target)),
                "failed_replicates": 0,
                "truth": truth,
                "estimate": value["estimate"],
                "std_error": value["std_error"],
                "covered": int(value["low"] <= truth <= value["high"]),
                "rejected": int(value["pvalue"] < STUDY.margins.alpha),
                "width": value["high"] - value["low"],
                "pvalue": value["pvalue"],
                "reference_df": value["df"],
                "units": kept.units[target],
                "deciding_rows": kept.rows[target],
                "followers": kept.followers,
                "fit_attempts": kept.attempts,
                **{f"lost_{reason}": count for reason, count in kept.lost.items()},
            }
        )
    return rows


def _cells_of(key: Key) -> list[str]:
    return [f"{study.FAMILY}/{study.property_cell(key[0], *reading)}" for reading in _readings(key)]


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


def shard_checkpoints(
    shard: tuple[int, int] | None,
    *,
    budget: int | None = None,
    cells: Sequence[str] = tuple(study.CELLS),
) -> list[Path]:
    """The checkpoint of every property key of ``cells`` in the run, or in one shard of it.

    Shard ``i`` of ``k`` holds every replicate ``r`` with ``r % k == i - 1`` of every fit set
    (:func:`~tests.studies.evidence.replication.in_shard`), so the shards take the same time.
    """
    return [
        replication.checkpoint_file(
            STUDY.implementation, PROPERTIES_LABEL, _cell_of(key), _replicate_of(key)
        )
        for key in payloads(budget, cells)
        if replication.in_shard(_replicate_of(key), shard)
    ]


def fit_shard(
    shard: tuple[int, int],
    *,
    n_jobs: int,
    budget: int | None = None,
    cells: Sequence[str] = tuple(study.CELLS),
) -> None:
    """Fit one shard's property keys into the run's checkpoints (``tests/canonical/primary_shards.py``)."""
    _rows(
        [key for key in payloads(budget, cells) if replication.in_shard(_replicate_of(key), shard)],
        n_jobs,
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
    undeclared = set(rows["cell"].unique()) - set(study.PROPERTY_CELLS[study.FAMILY])
    if undeclared:
        raise RuntimeError(f"cells {sorted(undeclared)} are not declared")
    return rows


def tables(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The gates, the attempts and the counts of the property rows."""
    return {
        study.GATES_FILE: study.gate_table(rows),
        study.ATTEMPTS_FILE: study.attempt_table(rows),
        study.COUNTS_FILE: study.count_table(rows),
    }


def generate_property_artifacts(
    *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The property rows and, from the same fits, the gates, the attempts and the counts."""
    rows = generate_property_rows(n_jobs=n_jobs, budget=budget)
    return rows, tables(rows)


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


def _groups() -> tuple[tuple[str, ...], ...]:
    """The two readings of each target, by layout, family and kind of the fit set."""
    targets = [(cell, target) for cell in study.CELLS.values() for target in cell.targets]
    targets.sort(key=lambda x: (x[0].law.clusters is not None, x[0].law.family, x[0].kind))
    return tuple(
        tuple(study.property_cell(cell.name, target, reading) for reading in study.READINGS)
        for cell, target in targets
    )


#: The readings a verdict pairs. The order serves the verification budget: a stride through it
#: reaches every family, layout and kind (``tests/studies/evidence/verification.py``).
PROPERTY_GROUPS: Final[Mapping[str, tuple[tuple[str, ...], ...]]] = {study.FAMILY: _groups()}


def _verdict_read(ctx: Any, row: pd.Series) -> pf.Judged:
    passed = bool(row["passed"])
    return pf.Judged(0.0 if passed else -1.0, passed)


def _reads(ctx: Any, row: pd.Series) -> list[tuple[str, str]]:
    """A gated or control row reads its own cell and the other reading of its target."""
    name, target, _ = str(row["cell"]).split("__")
    cell = study.CELLS[name]
    arms = [reading for reading in cell.pairs if reading[0] == target]
    return [(study.FAMILY, study.property_cell(name, *reading)) for reading in arms]


#: The failure accounting's declared rule.
PROPERTY_RULES = (
    pf.FamilyRule(
        families=frozenset({study.FAMILY}),
        shared="summarize_properties",
        clauses=(
            pf.unaccountable_clause(
                "the declared gates of projection-thin-cells on the cell",
                statistic="exact coverage and rejection bands, a bootstrap of the root-mean-square SE ratio, a "
                "paired control, a paired width and a share of withheld fits",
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
            study.property_cell(cell.name, *reading),
            cell.role(*reading),
            cell.n,
        )
        for cell in study.CELLS.values()
        for reading in cell.pairs
    )


#: The differential's replicate cap: a cell keeps its shape at this size.
DIFFERENTIAL_BUDGET = 50


def differential_cells() -> tuple[str, ...]:
    """One pair of readings in four: one clause judges every cell, so the rest add only time.

    The stride reaches every family, layout, kind and gate, as the verification budget's does. The
    verdict recomputation reads every cell in the ``verification`` job, and the design tests build
    synthetic rows of every cell.
    """
    pairs = PROPERTY_GROUPS[study.FAMILY][::4]
    return tuple(f"{study.FAMILY}/{cell}" for pair in pairs for cell in pair)


def synthetic_columns(spec: DeclaredCell, rng: Any) -> dict[str, Any]:
    """The side columns of a synthetic row: a first attempt kept, a unit width."""
    return {
        "width": 1.0,
        "pvalue": 0.5,
        "reference_df": 5.0,
        "units": 6.0,
        "deciding_rows": 44.0,
        "followers": 4,
        "fit_attempts": 1,
        **{f"lost_{reason}": 0 for reason in study.LOST},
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
    "tables",
]

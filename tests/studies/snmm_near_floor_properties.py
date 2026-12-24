"""The property cells of ``snmm-near-floor``: one kept fit per key, read on every declared estimate.

A key is ``(cell, replicate, kept, root)``: kept fit ``replicate`` of a fit set of
:data:`tests.studies.snmm_near_floor.CELLS`, ``kept`` the set's count and ``root`` the entropy of its
draws. A smoke passes a ``budget``, which caps every set and reads the smoke's own root, so a smoke
never draws a declared sample. The key alone decides its attempts, so the run checkpoints each key
and resumes from any subset of them, in any order.

Each key writes one row per reading: ``corrected`` for each estimate the cell reports and
``uncorrected`` for the paired mutation. ``covered`` and ``std_error`` are the reported interval's. The
side columns :data:`SIDE_COLUMNS` carry the interval's width and what the fit cost: its attempts, what
each lost attempt was lost to, whether it warned, the rare rows or
the information it rests on, and in a band the error of its treatment probabilities.
``gates.csv`` and ``attempts.csv`` are computed from these rows alone.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Final

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import snmm_near_floor as study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.studies.evidence.property_verdicts import apply_shared_verdicts, finish
from tests.studies.evidence.replication import fit_property_rows

STUDY = study.STUDY

#: The refusals this study expects are part of a kept fit, so a recorded failure is an error no one
#: declared. The gates pair arms and read a bootstrap of a root mean square, for which no candidate
#: value can be defended, so a gated row that lost a fit is red (``unaccountable_clause``).
FAILURE_BOUND: Final[float] = 0.0
#: The draw-level statistic the accounting reports for each lost key: read on the first attempt.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

#: The property differential's cost per row and perturbation, relative to a study with few kinds:
#: 3,817 kinds read 5,300 rows, so the fixed cost of a kind sets the time. One group took 1,689 s
#: on CI, where a group of its estimated size should take about two minutes.
DIFFERENTIAL_COST_FACTOR: Final = 12

Key = tuple[str, int, int, int]

SIDE_COLUMNS: Final[tuple[str, ...]] = (
    "width",
    "information",
    "warned",
    "fit_attempts",
    "treatment_rmse",
    "thin_rmse",
    *(f"lost_{reason}" for reason in study.LOST),
)
COLUMNS: Final[tuple[str, ...]] = (*REPLICATE_COLUMNS, *SIDE_COLUMNS)


def payloads(budget: int | None = None) -> list[Key]:
    """Every key, one fit set after another: the declared run, or a smoke capped at ``budget``."""
    root = study.SMOKE_SEED if budget else study.PROPERTY_SEED
    keys: list[Key] = []
    for cell in study.CELLS.values():
        kept = min(budget, cell.kept) if budget else cell.kept
        keys += [(cell.name, index, kept, root) for index in range(kept)]
    return keys


def _readings(key: Key) -> list[tuple[str, str]]:
    """The readings the key writes: an ungated one stops at its own count."""
    cell = study.CELLS[key[0]]
    return [reading for reading in study.readings_of(cell) if key[1] < cell.replicates(reading[0])]


def _draw(key: Key) -> pd.DataFrame:
    """The first attempt's sample, drawn outside the fit so that a defect of the law stops the run."""
    name, index, _, root = key
    return study.draw(study.CELLS[name], study.sample_rng(name, index, 0, root))


def _fit(key: Key, drawn: Any) -> list[dict[str, Any]]:
    name, index, requested, root = key
    cell = study.CELLS[name]
    kept = study.kept_fit(cell, lambda attempt: study.sample_rng(name, index, attempt, root))
    truths = study.truths(cell)
    rows = []
    for estimate, reading in _readings(key):
        value, truth = kept.readings[estimate, reading], truths[estimate]
        rows.append(
            {
                "property": study.FAMILY,
                "cell": study.property_cell(name, estimate, reading),
                "role": study.role_of(cell, estimate, reading),
                "replicate": index,
                "n": cell.n,
                "requested_replicates": min(requested, cell.replicates(estimate)),
                "failed_replicates": 0,
                "truth": truth,
                "estimate": value["estimate"],
                "std_error": value["std_error"],
                "covered": int(value["low"] <= truth <= value["high"]),
                "rejected": int(value["pvalue"] < STUDY.margins.alpha),
                "width": value["high"] - value["low"],
                "information": kept.k,
                "warned": int(kept.warned),
                "fit_attempts": kept.attempts,
                "treatment_rmse": kept.treatment_rmse,
                "thin_rmse": kept.thin_rmse,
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
    rows = fit_property_rows(
        payloads(budget),
        _fit,
        columns=COLUMNS,
        sort_by=None,
        draw=_draw,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
    )
    differing = set(rows["cell"].unique()) ^ set(study.PROPERTY_CELLS[study.FAMILY])
    if differing:
        raise RuntimeError(f"cells {sorted(differing)} differ from the declaration")
    return rows


def generate_property_artifacts(
    *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The property rows and, from the same fits, the gates and the attempts."""
    rows = generate_property_rows(n_jobs=n_jobs, budget=budget)
    return rows, {
        study.GATES_FILE: study.gate_table(rows),
        study.ATTEMPTS_FILE: study.attempt_table(rows),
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


def _verdict_read(ctx: Any, row: pd.Series) -> pf.Judged:
    passed = bool(row["passed"])
    return pf.Judged(0.0 if passed else -1.0, passed)


def _reads(ctx: Any, row: pd.Series) -> list[tuple[str, str]]:
    """A gated or control row reads its own cell and the other arm of its pair, where it has one."""
    name, estimate, _ = str(row["cell"]).split("__")
    cell = study.CELLS[name]
    arms = [reading for reading in study.readings_of(cell) if reading[0] == estimate]
    return [(study.FAMILY, study.property_cell(name, *reading)) for reading in arms]


#: The failure accounting's declared rule.
PROPERTY_RULES = (
    pf.FamilyRule(
        families=frozenset({study.FAMILY}),
        shared="summarize_properties",
        clauses=(
            pf.unaccountable_clause(
                "the declared gates of snmm-near-floor on the cell",
                statistic="exact coverage bands, a bootstrap of the root-mean-square SE ratio, a "
                "paired mutation, a paired width and warning and refusal shares",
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
            study.role_of(cell, *reading),
            cell.n,
        )
        for cell in study.CELLS.values()
        for reading in study.readings_of(cell)
    )


#: The differential's replicate cap: every cell keeps its shape at this size.
DIFFERENTIAL_BUDGET = 50


def differential_cells() -> tuple[str, ...]:
    """Every cell, because a gate pairs a cell with the other arm of its fits."""
    return tuple(f"{study.FAMILY}/{cell}" for cell in study.PROPERTY_CELLS[study.FAMILY])


def synthetic_columns(spec: DeclaredCell, rng: Any) -> dict[str, Any]:
    """The side columns of a synthetic row: a first attempt kept, a unit width and no warning."""
    return {
        "width": 1.0,
        "information": 7.0,
        "warned": 0,
        "fit_attempts": 1,
        "treatment_rmse": 0.05,
        "thin_rmse": 0.05,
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
]

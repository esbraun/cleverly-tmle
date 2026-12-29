"""The property cells of ``cumulative-bound-omission``, and their verdicts.

One family with one cell for each cell and arm of :mod:`tests.studies.cumulative_bound_omission`.  A
key is ``(cell, index, requested, stream)``, and both arms fit its one draw.  Its rows are a function
of the key alone, so a run resumes from its checkpoints and a shard fits what the whole run fits.  A
smoke passes a ``budget``, which caps every cell and reads the smoke stream, so it never draws a
declared key.

A row holds the estimate, the plug-in standard error and whether the plug-in interval covers.  What
the gates read besides is in the side columns ``record_*``.  A cell that carries a gate is
``positive`` and passes when each of its gates passes: ``reference`` belongs to the open arm and every
other gate to the bounded arm.  The other cells are ``diagnostic``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import canonical_cumulative_bound_omission as study
from tests.studies import cumulative_bound_omission as design
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.studies.evidence.property_verdicts import apply_shared_verdicts, finish
from tests.studies.evidence.replication import fit_properties

STUDY = study.STUDY
#: A gate pairs the two fits of a draw, and a lost pair has no value that the study can defend.
FAILURE_BOUND: Final = 0.0
#: The draw-level statistic that the accounting reports for each lost key.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

#: What a record holds beside the estimate, its error and its coverage.
RECORD_COLUMNS: Final = (
    "low",
    "high",
    "ratio",
    "reach",
    "level_ratio",
    "withheld",
    "status",
    "clipped",
    "zero",
    "seconds",
)

Key = tuple[str, int, int, str]


def _gated() -> frozenset[str]:
    """The property cells that carry a gate."""
    out = set()
    for name, cell in design.CELLS.items():
        if cell.role != "reported":
            out.add(study.cell_name(name, "bounded"))
        if cell.role in ("clipped", "kept", "edge"):
            out.add(study.cell_name(name, "open"))
    return frozenset(out)


GATED: Final = _gated()


def _role(cell: str) -> str:
    return "positive" if cell in GATED else "diagnostic"


def payloads(budget: int | None = None) -> list[Key]:
    """Every key, cell by cell: the declared run, or a smoke of at most ``budget`` draws a cell."""
    stream = study.SMOKE_STREAM if budget else study.STREAM
    counts = {
        name: min(budget, cell.replicates) if budget else cell.replicates
        for name, cell in design.CELLS.items()
    }
    return [
        (name, index, count, stream) for name, count in counts.items() for index in range(count)
    ]


def shard_payloads(shard: tuple[int, int], budget: int | None = None) -> list[Key]:
    """Shard ``(index, total)``: the ``index``-th contiguous block of the draws of every cell.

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
    """A key's sample, drawn outside the fit so that an error in the draw stops the run."""
    cell, index, _, stream = key
    return design.draw(design.CELLS[cell], index, stream)


def _fit_key(key: Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    cell, index, requested, stream = key
    rows = []
    for record in design.key_records(design.CELLS[cell], index, stream, frame):
        name = study.cell_name(cell, record["arm"])
        rows.append(
            {
                "property": study.FAMILY,
                "cell": name,
                "role": _role(name),
                "replicate": index,
                "n": record["n"],
                "requested_replicates": requested,
                "failed_replicates": 0,
                "truth": record["truth"],
                "estimate": record["psi"],
                "std_error": record["se"],
                "covered": record["covered"],
                "rejected": 1 - record["covered"],
                **{f"record_{column}": record[column] for column in RECORD_COLUMNS},
            }
        )
    return rows


def _cells_of(key: Key) -> list[str]:
    return [f"{study.FAMILY}/{study.cell_name(key[0], arm)}" for arm in design.ARMS]


def _cell_of(key: Key) -> str:
    return _cells_of(key)[0]


def _replicate_of(key: Key) -> int:
    return key[1]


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
    """Fit every key: one row per draw and arm, with the record of the fit as side columns."""
    return _fit(payloads(budget), n_jobs)


def generate_property_artifacts(
    *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The property rows and, from the same fits, the gates and the readings."""
    rows = generate_property_rows(n_jobs=n_jobs, budget=budget)
    records = fit_records(rows)
    return rows, {
        study.GATES_ARTIFACT: design.gate_table(records),
        study.READINGS_ARTIFACT: design.reading_table(records),
    }


def generate_shard_rows(
    shard: tuple[int, int], *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> pd.DataFrame:
    """Fit the keys of one shard, for a run split across machines."""
    return _fit(shard_payloads(shard, budget), n_jobs)


def shard_checkpoints(
    shard: tuple[int, int] | None, budget: int | None = None
) -> list[tuple[str, str, int]]:
    """The ``(label, cell, replicate)`` of every property checkpoint of one shard, or of the run."""
    keys = payloads(budget) if shard is None else shard_payloads(shard, budget)
    return [("properties", _cell_of(key), _replicate_of(key)) for key in keys]


def fit_records(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows as the gates of :mod:`tests.studies.cumulative_bound_omission` read them."""
    names = rows["cell"].astype(str).str.rsplit("__", n=1, expand=True)
    columns = {f"record_{column}": column for column in RECORD_COLUMNS}
    out = rows.rename(columns={"estimate": "psi", "std_error": "se", **columns})
    kept = ["replicate", "n", "truth", "psi", "se", "covered", *RECORD_COLUMNS]
    return out.loc[:, kept].assign(cell=names[0], arm=names[1])


def cell_verdicts(rows: pd.DataFrame) -> dict[str, bool]:
    """Whether every gate of each gated property cell in ``rows`` passes."""
    present = set(rows["cell"].astype(str))
    out = {cell: True for cell in GATED if cell in present}
    for gate in design.gate_table(fit_records(rows)).itertuples(index=False):
        arm = "open" if gate.gate == "reference" else "bounded"
        out[study.cell_name(str(gate.cell), arm)] &= gate.verdict == "pass"
    return out


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Each cell's verdict: its declared gates, or a recorded reading."""
    summary, rates = apply_shared_verdicts(
        rows.loc[:, list(REPLICATE_COLUMNS)], STUDY, rate_labels=()
    )
    summary["passed"] = True
    for cell, passed in cell_verdicts(rows).items():
        summary.loc[summary["cell"] == cell, "passed"] = passed
    return finish(summary, rates)


@dataclass(frozen=True)
class DeclaredCell:
    """A declared cell as the property differential reads it."""

    property: str
    cell: str
    role: str
    n: int


def declared_cells() -> tuple[DeclaredCell, ...]:
    """Every declared property cell."""
    return tuple(
        DeclaredCell(study.FAMILY, name, _role(name), cell.n)
        for cell in design.CELLS.values()
        for name in (study.cell_name(cell.name, arm) for arm in design.ARMS)
    )


#: The differential's cap on the draws of a cell.
DIFFERENTIAL_BUDGET = 50


def differential_cells() -> tuple[str, ...]:
    """The cells that the differential reads: all, since a gate pairs the two arms of a cell."""
    return tuple(f"{study.FAMILY}/{cell}" for cell in study.PROPERTY_CELLS[study.FAMILY])


def synthetic_columns(spec: DeclaredCell, rng: Any) -> dict[str, Any]:
    """The side columns of a synthetic row, whose fit clipped nothing and shows its interval."""
    record = {
        **dict.fromkeys(RECORD_COLUMNS, 0.0),
        "ratio": 1.0,
        "level_ratio": 1.0,
        "status": "influence_curve",
        "withheld": 0,
        "zero": 0,
    }
    return {f"record_{column}": record[column] for column in RECORD_COLUMNS}


def _verdict_read(ctx: Any, row: pd.Series) -> pf.Judged:
    passed = bool(row["passed"])
    return pf.Judged(0.0 if passed else -1.0, passed)


def _reads(ctx: Any, row: pd.Series) -> list[tuple[str, str]]:
    """A bounded cell reads its open arm too, and an open cell only itself."""
    name, arm = str(row["cell"]).rsplit("__", 1)
    arms = ("open",) if arm == "open" else design.ARMS
    return [(study.FAMILY, study.cell_name(name, each)) for each in arms]


#: The failure accounting's declared rules.  A lost pair has no candidate value: its ratio, reach and
#: status are lost with its estimate, and they decide which draws a gate reads.
PROPERTY_RULES = (
    pf.FamilyRule(
        families=frozenset({study.FAMILY}),
        shared="summarize_properties",
        clauses=(
            pf.unaccountable_clause(
                "the declared gates of cumulative-bound-omission on the cell",
                statistic="exact limits of a coverage, score limits of a paired difference, and "
                "shares of the draws that the rule withholds",
                read=_verdict_read,
                applies=pf.roles("positive"),
                reads=_reads,
            ),
        ),
    ),
)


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
    "shard_checkpoints",
    "shard_payloads",
    "summarize_properties",
]

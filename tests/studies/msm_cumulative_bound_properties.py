"""The property cells of ``msm-cumulative-bound``, and their verdicts.

One family with one cell for each stream and arm of :mod:`tests.studies.msm_cumulative_bound`.  A key
is ``(stream, index, requested, phase)``, and both arms fit its one draw.  Its rows are a function of
the key alone, so a run resumes from its checkpoints and a shard fits what the whole run fits.  A
smoke passes a ``budget``, which caps every stream and draws in the smoke's phase, so it never draws
a declared key.

A row holds the estimate, the plug-in standard error and whether its interval covers.  What the gates
read besides is in the side columns ``record_*``.  A cell that carries a gate is ``positive`` and
passes when each of its gates passes.  The other cells are ``diagnostic``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _msm_cumulative_bound_law as law
from tests.studies import canonical_msm_cumulative_bound as study
from tests.studies import msm_cumulative_bound as design
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.studies.evidence.property_verdicts import apply_shared_verdicts, finish
from tests.studies.evidence.replication import fit_property_rows

STUDY = study.STUDY
#: A gate counts the first draws of a group, and a lost draw has no value that says its group.
FAILURE_BOUND: Final = 0.0
#: The draw-level statistic that the accounting reports for each lost key.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

RECORD_COLUMNS: Final = design.RECORD_COLUMNS

Key = tuple[str, int, int, int]

GATED: Final[frozenset[str]] = frozenset(
    study.cell_name(stream, gate.arm) for stream in law.STREAMS for gate in design.gates(stream)
)


def _role(cell: str) -> str:
    return "positive" if cell in GATED else "diagnostic"


def payloads(budget: int | None = None) -> list[Key]:
    """Every key, stream by stream: the declared run, or a smoke of ``budget`` draws a stream."""
    if budget is not None and budget < 1:
        raise ValueError(f"a smoke of {budget} draws")
    phase = design.DECLARED if budget is None else design.SMOKE
    counts = {
        stream: design.draws(stream) if budget is None else min(budget, design.draws(stream))
        for stream in law.STREAMS
    }
    return [
        (stream, index, count, phase) for stream, count in counts.items() for index in range(count)
    ]


def shard_payloads(shard: tuple[int, int], budget: int | None = None) -> list[Key]:
    """Shard ``(index, total)``: the ``index``-th contiguous block of the draws of every stream.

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
    stream, index, _, phase = key
    return design.sample(stream, index, phase)


def _fit_key(key: Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    stream, index, requested, phase = key
    rows = []
    for record in design.arm_rows(design.pair(stream, index, phase, frame)):
        name = study.cell_name(stream, record["arm"])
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
                # The checkpoint keeps the full record, and the published frame leaves it out.
                "detail": record["detail"],
            }
        )
    return rows


def _cells_of(key: Key) -> list[str]:
    return [f"{study.FAMILY}/{study.cell_name(key[0], arm)}" for arm in design.ARMS]


def _cell_of(key: Key) -> str:
    return _cells_of(key)[0]


def _replicate_of(key: Key) -> int:
    return key[1]


COLUMNS: Final = (*REPLICATE_COLUMNS, *(f"record_{column}" for column in RECORD_COLUMNS))


def _fit(keys: Sequence[Key], n_jobs: int) -> pd.DataFrame:
    return fit_property_rows(
        keys,
        _fit_key,
        columns=COLUMNS,
        sort_by=None,
        draw=_draw,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
    )


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every key: one row per draw and arm, with the record of the fit as side columns."""
    return _fit(payloads(budget), n_jobs)


def generate_property_artifacts(
    *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The property rows and, from the same fits, the gates, the readings and the coefficients."""
    rows = generate_property_rows(n_jobs=n_jobs, budget=budget)
    records = fit_records(rows)
    return rows, {
        study.GATES_ARTIFACT: design.gate_table(records),
        study.READINGS_ARTIFACT: design.reading_table(records),
        study.TERMS_ARTIFACT: design.term_table(records),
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
    """The rows as the tables of :mod:`tests.studies.msm_cumulative_bound` read them.

    Raises
    ------
    ValueError
        When the rows are not all draws of the declared run, or all draws of a smoke.
    """
    if set(rows["record_phase"]) not in ({design.DECLARED}, {design.SMOKE}):
        raise ValueError("the rows are neither the declared run nor a smoke")
    names = rows["cell"].astype(str).str.rsplit("__", n=1, expand=True)
    columns = {f"record_{column}": column for column in RECORD_COLUMNS}
    out = rows.rename(columns={"estimate": "psi", "std_error": "se", **columns})
    kept = ["replicate", "n", "truth", "psi", "se", "covered", *RECORD_COLUMNS]
    return out.loc[:, kept].assign(stream=names[0], arm=names[1])


def cell_verdicts(rows: pd.DataFrame) -> dict[str, bool]:
    """Whether every gate of each gated property cell in ``rows`` passes.

    A stream is red when it misses a declared draw, when it belongs to a smoke, or when its rows break
    a rule of :func:`tests.studies.msm_cumulative_bound.pairs`.  A run never publishes such rows,
    because :func:`generate_property_artifacts` raises on them.  An ordinary stop turns the bounded
    cell of ``O`` red, and so does an ``O`` without an interval to lose.
    """
    present = [cell for cell in GATED if cell in set(rows["cell"].astype(str))]
    out = dict.fromkeys(present, False)
    try:
        records = fit_records(rows)
    except ValueError:
        return out
    if set(records["phase"]) != {design.DECLARED}:
        return out
    for stream, own in records.groupby("stream"):
        if set(own["replicate"]) != set(range(design.draws(str(stream)))):
            continue
        try:
            gates = design.gate_table(own)
            read = design.ordinary(own) if stream == "O" else {"interval": "clear"}
        except ValueError:
            continue
        clear = read["interval"] == "clear" and "stop" not in read.values()
        for arm in design.ARMS:
            if (cell := study.cell_name(str(stream), arm)) in out:
                own_gates = gates.loc[gates["arm"] == arm, "verdict"]
                out[cell] = bool((own_gates == "pass").all()) and (arm == "open" or clear)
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
        DeclaredCell(study.FAMILY, name, _role(name), law.size(stream))
        for stream in law.STREAMS
        for name in (study.cell_name(stream, arm) for arm in design.ARMS)
    )


#: The differential's cap on the draws of a cell.
DIFFERENTIAL_BUDGET = 50


def differential_cells() -> tuple[str, ...]:
    """The cells that the differential reads: all, since a gate pairs the two arms of a stream."""
    return tuple(f"{study.FAMILY}/{cell}" for cell in study.PROPERTY_CELLS[study.FAMILY])


def synthetic_columns(spec: DeclaredCell, rng: Any) -> dict[str, Any]:
    """The side columns of a synthetic row.  No synthetic row is a declared draw, so each is red."""
    stream = spec.cell.rsplit("__", 1)[0]
    record = {
        **dict.fromkeys(RECORD_COLUMNS, 0),
        "phase": design.SMOKE,
        "target": law.target(stream),
        "reads": "plug_in",
        "label": "experimental",
        "before_label": "experimental",
        "ratio": 1.0,
        "status": "influence_curve",
        "before": "influence_curve",
        "eligible": 1,
        "shown": 1,
        "converged": 1,
        "terms": "{}",
    }
    return {f"record_{column}": record[column] for column in RECORD_COLUMNS}


def _verdict_read(ctx: Any, row: pd.Series) -> pf.Judged:
    passed = bool(row["passed"])
    return pf.Judged(0.0 if passed else -1.0, passed)


def _reads(ctx: Any, row: pd.Series) -> list[tuple[str, str]]:
    """Each gate reads which draws the bounded fit shows, so a cell reads both arms."""
    stream = str(row["cell"]).rsplit("__", 1)[0]
    return [(study.FAMILY, study.cell_name(stream, arm)) for arm in design.ARMS]


#: The failure accounting's declared rules.  A lost draw has no candidate value: its ratio, reach and
#: status are lost with its estimate, and they decide which draws a gate counts.
PROPERTY_RULES = (
    pf.FamilyRule(
        families=frozenset({study.FAMILY}),
        shared="summarize_properties",
        clauses=(
            pf.unaccountable_clause(
                "the declared gates of msm-cumulative-bound on the cell",
                statistic="counts of draws that the rule withholds or shows, and of hits among the "
                "first draws of such a group",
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

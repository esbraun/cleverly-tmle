"""The property cells of ``thin-node-supplement``, and their verdicts.

One family with one cell for each cell, horizon and arm of
:mod:`tests.studies.thin_node_supplement`.  A key is ``(cell, index, requested, stream)``, and every
row of a key reads its one fit.  The rows are a function of the key alone, so a run resumes from its
checkpoints and a shard fits what the whole run fits.  A smoke passes a ``budget``, which caps every
cell and reads the smoke stream, so it never draws a declared key.

Estimates, truths and standard errors are on the logit scale.  A constant level retains its diagnostic
spread and counts as a miss.  A cell at its gated horizon is ``positive`` for the
rule and ``control`` for an arm that must fall short, and passes when each of its gates passes.  The
other cells are ``diagnostic``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import canonical_thin_node_supplement as study
from tests.studies import thin_node_supplement as design
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.studies.evidence.property_verdicts import apply_shared_verdicts, finish
from tests.studies.evidence.replication import fit_properties

STUDY = study.STUDY
#: A sample of a rare arm can hold nobody treated, and the fit is then refused.
FAILURE_BOUND: Final = 0.01
#: The draw-level statistic that the accounting reports for each lost key.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

Key = tuple[str, int, int, str]


def _parts(name: str) -> tuple[design.Cell, int, str]:
    """The cell, the horizon and the arm of a property cell."""
    cell, horizon, arm = name.split("__")
    return design.CELLS[cell], int(horizon[1:]), arm


def gates_of(name: str) -> tuple[str, ...]:
    """The gates that the property cell ``name`` carries."""
    cell, horizon, arm = _parts(name)
    if horizon != cell.horizon:
        return ()
    return tuple(gate for gate, own in design.gates_of(cell) if own == arm)


def _role(name: str) -> str:
    if not gates_of(name):
        return "diagnostic"
    return "positive" if name.endswith("__rule") else "control"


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
    rng = np.random.default_rng(design.seed_of(stream, cell, index))
    return design.draw(design.CELLS[cell], rng)


def _fit_key(key: Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    cell, index, requested, _ = key
    rows = []
    for record in design.key_records(design.CELLS[cell], frame):
        name = study.cell_name(cell, record["horizon"], record["arm"])
        rows.append(
            {
                "property": study.FAMILY,
                "cell": name,
                "role": _role(name),
                "replicate": index,
                "n": len(frame),
                "requested_replicates": requested,
                "failed_replicates": 0,
                "truth": record["truth"],
                "estimate": record["estimate"],
                "std_error": record["std_error"],
                "covered": record["covered"],
                "rejected": 1 - record["covered"],
                **{column: record[column] for column in design.RECORD_COLUMNS},
            }
        )
    return rows


def _cells_of(key: Key) -> list[str]:
    cell = design.CELLS[key[0]]
    return [
        f"{study.FAMILY}/{study.cell_name(cell.name, horizon, arm)}"
        for horizon in design.HORIZONS
        for arm in cell.arms(horizon)
    ]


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
    """Fit every key: one row per draw, horizon and arm."""
    return _fit(payloads(budget), n_jobs)


def generate_property_artifacts(
    *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The property rows and, from the same fits, the gates, the readings and the statuses."""
    rows = generate_property_rows(n_jobs=n_jobs, budget=budget)
    records = fit_records(rows)
    return rows, {
        study.GATES_ARTIFACT: design.gate_table(records),
        study.READINGS_ARTIFACT: design.reading_table(records),
        study.STATUSES_ARTIFACT: design.status_table(records),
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
    """The rows as the gates of :mod:`tests.studies.thin_node_supplement` read them."""
    codes, names = pd.factorize(rows["cell"].astype(str))
    # The names repeat over every draw, so each one is split once.
    parts = [str(name).split("__") for name in names]
    out = rows.drop(columns=["property", "role"])
    return out.assign(
        cell=np.array([cell for cell, _, _ in parts], dtype=object)[codes],
        horizon=np.array([int(horizon[1:]) for _, horizon, _ in parts], dtype=int)[codes],
        arm=np.array([arm for _, _, arm in parts], dtype=object)[codes],
    )


def cell_verdicts(rows: pd.DataFrame) -> dict[str, bool]:
    """Whether every gate of each gated property cell in ``rows`` passes."""
    records = fit_records(rows)
    out = {}
    for name in dict.fromkeys(rows["cell"].astype(str)):
        cell, _, arm = _parts(name)
        gates = gates_of(name)
        if gates:
            out[name] = all(design.read_gate(cell, gate, arm, records).passed for gate in gates)
    return out


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Each cell's verdict: its declared gates, or a recorded reading.

    Read the spread and mean standard error over the same draws, including constant levels.
    """
    summary, rates = apply_shared_verdicts(
        rows.loc[:, list(REPLICATE_COLUMNS)], STUDY, rate_labels=()
    )
    shown = rows.loc[rows["std_error"].notna()].groupby("cell")
    mean, spread = shown["std_error"].mean(), shown["estimate"].std(ddof=1)
    summary["mean_std_error"] = summary["cell"].map(mean)
    summary["se_ratio"] = summary["cell"].map(mean / spread)
    summary["passed"] = True
    for cell, passed in cell_verdicts(rows).items():
        summary.loc[summary["cell"] == cell, "passed"] = passed
    if (rows["withheld"].eq(1) & rows["std_error"].notna()).any():
        summary["withheld_replicates"] = summary["cell"].map(rows.groupby("cell")["withheld"].sum())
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
        DeclaredCell(study.FAMILY, name, _role(name), design.N)
        for name in study.PROPERTY_CELLS[study.FAMILY]
    )


#: The property differential reads every draw of its cells, because a cell's recorded failures must
#: account for each draw that it lacks.
DIFFERENTIAL_BUDGET = max(cell.replicates for cell in design.CELLS.values())

#: A kind costs about 1.4 seconds here, three times what ``SHARD_COST`` takes for as many rows.
DIFFERENTIAL_COST_FACTOR = 3


def differential_cells() -> tuple[str, ...]:
    """The cells the property differential reads: each gated cell and all that its gates read.

    A status gate reads the shipped rule at every horizon.
    """
    gated = {_parts(name)[0].name for name in study.PROPERTY_CELLS[study.FAMILY] if gates_of(name)}
    return tuple(
        f"{study.FAMILY}/{name}"
        for name in study.PROPERTY_CELLS[study.FAMILY]
        if gates_of(name) or (_parts(name)[0].name in gated and _parts(name)[2] == "rule")
    )


def synthetic_columns(spec: DeclaredCell, rng: Any) -> dict[str, Any]:
    """The side columns of a synthetic row: a flagged sample that shows its interval."""
    columns: dict[str, Any] = dict.fromkeys(design.RECORD_COLUMNS, 0.0)
    return {**columns, "flagged": 1.0, "units": 5.0, "status": "influence_curve"}


# ------------------------------------------------------------------------------ declared rules


def _judged(ctx: pf.Context, row: pd.Series, gate: str, lost: int = 0, fill: str = "worst") -> Any:
    cell, _, arm = _parts(str(row["cell"]))
    names = [
        name for name in study.PROPERTY_CELLS[study.FAMILY] if name.startswith(f"{cell.name}__")
    ]
    frames = [ctx.cell(study.FAMILY, name) for name in names]
    records = fit_records(pd.concat([frame for frame in frames if len(frame)]))
    read = design.read_gate(cell, gate, arm, records, lost, fill)
    return pf.Judged(read.slack, read.passed)


def _clause(name: str, statistic: str, gate: str, imputation: str) -> pf.Clause:
    """One gate as a clause, whose lost draws are read at their worst."""

    def applies(ctx: pf.Context, row: pd.Series) -> bool:
        return gate in gates_of(str(row["cell"]))

    def read(ctx: pf.Context, row: pd.Series) -> pf.Judged:
        return _judged(ctx, row, gate)

    def candidates(ctx: pf.Context, row: pd.Series) -> list[tuple[str, pf.Judged]]:
        lost = ctx.k(row)
        out = [
            (f"{j} lost draws at their worst", _judged(ctx, row, gate, j)) for j in range(lost + 1)
        ]
        if gate == "width":
            out = [
                ("SE at max, errors at mean", _judged(ctx, row, gate, lost)),
                ("SE at min, errors at mean", _judged(ctx, row, gate, lost, "low")),
            ]
        return out

    return pf.Clause(
        name,
        statistic,
        applies,
        read,
        candidates,
        imputation=imputation,
        reads=_reads(gate),
    )


def _reads(gate: str) -> Callable[[pf.Context, pd.Series], list[tuple[str, str]]]:
    def reads(ctx: pf.Context, row: pd.Series) -> list[tuple[str, str]]:
        cell, _, arm = _parts(str(row["cell"]))
        horizons = design.HORIZONS if gate == "status" else (cell.horizon,)
        arms = {arm, "rule"} if gate == "gain" else {arm}
        return [
            (study.FAMILY, study.cell_name(cell.name, horizon, each))
            for horizon in horizons
            for each in sorted(arms)
        ]

    return reads


#: The family's SE ratio is read on the intervals that the package shows.
SE_RATIO_SHOWN_FAMILIES = frozenset({study.FAMILY})

#: The failure accounting's declared rules: the gates of :func:`cell_verdicts`.
PROPERTY_RULES = (
    pf.FamilyRule(
        families=frozenset({study.FAMILY}),
        shared="summarize_properties",
        clauses=(
            _clause("coverage of flagged samples", "S2", "coverage", pf.SUPPORT),
            _clause("no status moves", "S2", "status", pf.SUPPORT),
            _clause("bounded width", "S5", "width", pf.RANGE),
            _clause("paired gain over the binomial part", "S7", "gain", pf.SUPPORT),
            _clause("control falls short", "S2", "control", pf.SUPPORT),
        ),
    ),
)


__all__ = [
    "DIFFERENTIAL_BUDGET",
    "DIFFERENTIAL_COST_FACTOR",
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "SE_RATIO_SHOWN_FAMILIES",
    "cell_verdicts",
    "declared_cells",
    "differential_cells",
    "fit_records",
    "generate_property_artifacts",
    "generate_property_rows",
    "generate_shard_rows",
    "payloads",
    "shard_checkpoints",
    "shard_payloads",
    "summarize_properties",
]

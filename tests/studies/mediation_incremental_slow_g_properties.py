"""Repeated-sampling properties of ``mediation-incremental-slow-g`` (plan X5 5.4).

One key is one draw of law ``S`` at one ladder size; its fits write every rung at that size,
each on the same draw (:func:`~tests.studies.mediation_incremental.slow_g_cells`).  A rung
row's role is ``positive`` (gated on the coverage floor) for r = 1/3 and ``diagnostic`` (read,
no verdict) for r = 1/5.  A draw on which any rung refuses is lost to every rung of that size,
so the failure accounting reads one key per draw.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _mediation_incremental_law as law
from tests.studies import mediation_incremental as main
from tests.studies import mediation_incremental_sizing as sizing
from tests.studies import mediation_incremental_slow_g as study
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS, PropertyCell, replicate_row
from tests.studies.evidence.property_verdicts import (
    apply_shared_verdicts,
    coverage_limit_verdicts,
    finish,
)
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.replication import fit_properties

STUDY = study.STUDY
PROPERTY_CELLS = study.PROPERTY_CELLS
FAILURE_BOUND = study.FAILURE_BOUND
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS
DIAGNOSTIC = property_verdicts.DIAGNOSTIC_ROLE
FLOOR = sizing.SLOW_G_FLOOR

#: One draw: ``(group, law, tag, replicate, n, requested, sample seed, fit seed)``.
_Key = tuple[tuple[str, str, str, int, int, int, int, int]]


def payloads(record: StudyRecord = STUDY, cap: int | None = None) -> list[_Key]:
    """Every property draw of ``record``; ``cap`` bounds each size's draws for a smoke."""
    stream = study.STREAMS["slow_g"]
    replicates = study.REPLICATES if cap is None else min(cap, study.REPLICATES)
    out: list[_Key] = []
    for n in main.SLOW_G_SIZES:
        tag = f"n{n}"
        for replicate in range(replicates):
            sample = main.stream_seed(record, stream, study.LAW, tag, replicate)
            fit = main.stream_seed(record, f"{stream}-fit", study.LAW, tag, replicate) % (2**31)
            out.append((("slow_g", study.LAW, tag, replicate, n, replicates, sample, fit),))
    return out


def role_of(n: int, cell: str) -> str:
    """``positive`` for a gated rung, ``diagnostic`` for a reading."""
    return "positive" if study.gated(n, cell) else DIAGNOSTIC


def _cells_of(key: _Key) -> list[str]:
    n = key[0][4]
    return [
        f"{study.FAMILY}/{study.rung_cell(n, cell, effect)}"
        for cell in main.slow_g_cells(n)
        for effect in main.EFFECT_LABELS
    ]


def _replicate_of(key: _Key) -> int:
    return int(key[0][3])


def _cell_of(key: _Key) -> str:
    _, name, tag, *_ = key[0]
    return f"slow_g/{name}/{tag}"


def _draw(key: _Key) -> pd.DataFrame:
    _, name, _, _, n, _, sample, _ = key[0]
    return law.LAWS[name].draw(n, sample)


def _replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    _, name, _, replicate, n, requested, _, seed = key[0]
    truths = main.truths(name)
    rows = []
    for cell in main.slow_g_cells(n):
        result = study.fit_rung(frame, n, cell, seed)
        for effect in main.EFFECT_LABELS:
            engine = main.EFFECT_ENGINE[effect]
            rows.append(
                replicate_row(
                    property_name=study.FAMILY,
                    cell=study.rung_cell(n, cell, effect),
                    role=role_of(n, cell),
                    replicate=replicate,
                    n=n,
                    requested=requested,
                    truth=truths[engine],
                    estimate=result[engine],
                    alpha=STUDY.margins.alpha,
                )
            )
    return rows


def generate_property_rows(
    *, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY, budget: int | None = None
) -> pd.DataFrame:
    """Fit every rung draw and return one row per cell and replication."""
    outcomes = fit_properties(
        payloads(record, budget),
        _replication,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
        draw=_draw,
    )
    rows = pd.DataFrame([row for records in outcomes for row in records])
    found = set(rows["cell"])
    if found != set(PROPERTY_CELLS[study.FAMILY]):
        raise RuntimeError(f"rung cells {sorted(found ^ set(PROPERTY_CELLS[study.FAMILY]))} differ")
    return rows.loc[:, list(REPLICATE_COLUMNS)]


def _parts(cell: str) -> tuple[int, str]:
    rung = cell.split("__", 1)[1]
    name, size = rung.rsplit("_n", 1)
    return int(size), name


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every rung row, with its size, declared draws and stream."""
    out = []
    for key in payloads(cap=1):
        _, name, _, _, n, _, sample, _ = key[0]
        for full in _cells_of(key):
            family, cell = full.split("/", 1)
            out.append(
                PropertyCell(
                    property=family,
                    cell=cell,
                    dgp=law.LAWS[name],
                    outcome_learner=lambda: None,
                    treatment_learner=lambda: None,
                    n=n,
                    replicates=study.REPLICATES,
                    seed=sample,
                    role=role_of(*_parts(cell)),
                    estimand=cell.split("__", 1)[0],
                )
            )
    return tuple(out)


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The gated rungs' coverage verdicts (floor 0.90), and the readings' figures."""
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    coverage_limit_verdicts(summary, family=study.FAMILY, floor=FLOOR)
    return finish(summary, rates)


#: The declared rules of the failure accounting.
PROPERTY_RULES = (property_verdicts.coverage_limit_rule(study.FAMILY, floor=FLOOR, ceiling=None),)

__all__ = [
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "declared_cells",
    "generate_property_rows",
    "summarize_properties",
]

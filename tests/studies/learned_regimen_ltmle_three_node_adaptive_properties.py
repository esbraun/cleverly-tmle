"""Repeated-sampling properties of the learned three-node regimen with adaptive nuisances.

One family, at n = 3,200 with ten folds on the law of ``learned-regimen-ltmle-three-node``.

``interval_calibration``
    The adaptive fit (``adaptive_three_node__adaptive``), with the two derived controls of
    :func:`~tests.studies.evidence.property_verdicts.calibration_controls`: the SE shrunken by
    :data:`SHRUNKEN_SE_FACTOR`, and noise of one efficiency-bound unit added to each estimate.

Every statistic reads the error ``estimate - truth`` of each row, because the record declares
``truth_varies_by_replicate``. A property draw's sample seed is ``stream_seed(record,
"property_sample", family, label, replicate, *suffix)`` and its fold seed the same tuple with
``"fold_partition"`` first; rule L3 of the RM30 studies sets each suffix.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _learned_regimen_k3_law as law
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import (
    REPLICATE_COLUMNS,
    payload_cell,
    payload_replicate,
    replicate_row,
)
from tests.studies.evidence.property_verdicts import (
    apply_shared_verdicts,
    calibration_controls,
    calibration_derived,
    calibration_verdicts,
    finish,
)
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed
from tests.studies.learned_regimen_ltmle_three_node_adaptive import (
    CALIBRATION_LABELS,
    EFFICIENCY_BOUNDS,
    HARNESS_COLUMNS,
    LEARNER,
    POSITIVE,
    PRIMARY_N,
    PRIMARY_REPLICATES,
    PRIMARY_SCENARIO,
    PROPERTY_CELLS,
    STUDY,
)

base = law.base

CALIBRATION_N = PRIMARY_N
#: The ``interval_calibration`` draws: the smallest multiple of 400, at least 1,200, whose
#: predictive probability that the positive's SE-ratio and coverage legs pass is at least 0.95 on
#: the pilot draws (guide/studies.md, Sizing).
CALIBRATION_REPLICATES = 8_400
#: The plan's shrunken-SE control: the SE times 0.8.
SHRUNKEN_SE_FACTOR = 0.80

PROPERTY_DRAWS: tuple[base.PropertyDraw, ...] = (
    base.PropertyDraw(
        "interval_calibration", CALIBRATION_LABELS[0], CALIBRATION_REPLICATES, PRIMARY_SCENARIO
    ),
)


def suffixes(record: StudyRecord) -> dict[tuple[str, str], tuple[Any, ...]]:
    """The rule-L3 suffix of every property draw of ``record``."""
    return base.seed_labels(record, PRIMARY_REPLICATES, PROPERTY_DRAWS)


#: The calibration positive arm to the controls derived from its rows.
DERIVED_CELLS = calibration_derived(CALIBRATION_LABELS, positive_suffix=POSITIVE)

#: The columns every property row carries beside the shared schema.
ROW_COLUMNS = HARNESS_COLUMNS

#: The integer harness columns, which a derived control must keep integer.
INTEGER_COLUMNS = ("rule_rows_checked", "solver_warnings")

_Key = tuple[tuple[str, str, int, int, int, int, int, str]]


def _draw(key: _Key) -> pd.DataFrame:
    _, _, _, n, _, sample_seed, _, _ = key[0]
    return law.draw(n, sample_seed)


def draw_cells(family: str, label: str) -> list[str]:
    """Every ``property/cell`` one draw of ``(family, label)`` writes, its derived controls
    included."""
    if family != "interval_calibration":
        raise ValueError(f"unknown property family {family!r}")
    positive = f"{family}/{label}__{POSITIVE}"
    return [positive, *DERIVED_CELLS[positive]]


def _cells_of(key: _Key) -> list[str]:
    return draw_cells(key[0][0], key[0][1])


def draw_rows(
    family: str, label: str, frame: pd.DataFrame, fold_seed: int, where: tuple[int, int, int]
) -> list[dict[str, Any]]:
    """The positive row one draw of ``(family, label)`` writes."""
    if family != "interval_calibration":
        raise ValueError(f"unknown property family {family!r}")
    fitted = law.measured(frame, LEARNER, fold_seed)
    replicate, n, requested = where
    row = replicate_row(
        property_name=family,
        cell=f"{label}__{POSITIVE}",
        role="positive",
        replicate=replicate,
        n=n,
        requested=requested,
        truth=fitted.truth.truth,
        estimate=fitted.estimate,
        alpha=STUDY.margins.alpha,
    )
    row.update(law.harness_columns(fitted))
    row.update(law.weight_errors(fitted.result, frame))
    return [row]


def _replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    family, label, replicate, n, requested, _, fold_seed, _ = key[0]
    return draw_rows(family, label, frame, fold_seed, (replicate, n, requested))


def _payloads(record: StudyRecord, cap: int | None) -> list[_Key]:
    """One payload per property draw."""
    resolved = suffixes(record)
    out = []
    for draw in PROPERTY_DRAWS:
        suffix = resolved[draw.family, draw.label]
        replicates = draw.replicates if cap is None else min(cap, draw.replicates)
        for replicate in range(replicates):
            sample_seed, fold_seed = (
                stream_seed(record, stream, draw.family, draw.label, replicate, *suffix)
                for stream in ("property_sample", "fold_partition")
            )
            out.append(
                (
                    (
                        draw.family,
                        draw.label,
                        replicate,
                        CALIBRATION_N,
                        replicates,
                        sample_seed,
                        fold_seed,
                        draw.law,
                    ),
                )
            )
    return out


FAILURE_BOUND = 0.01
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS


def generate_property_rows(
    *, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY, cap: int | None = None
) -> pd.DataFrame:
    """Fit every property replication and return one row per cell and replication.

    ``record`` and ``cap`` exist for a harness check on the throwaway record of rule L9 alone.
    The declared run passes neither.
    """
    outcomes = fit_properties(
        _payloads(record, cap),
        _replication,
        cells_of=_cells_of,
        cell_of=payload_cell,
        replicate_of=payload_replicate,
        n_jobs=n_jobs,
        draw=_draw,
        derived=DERIVED_CELLS,
    )
    rows = pd.DataFrame([row for records in outcomes for row in records])
    controls = calibration_controls(
        rows,
        record,
        labels=CALIBRATION_LABELS,
        efficiency_bounds=EFFICIENCY_BOUNDS,
        calibration_n=CALIBRATION_N,
        shrunken_se_factor=SHRUNKEN_SE_FACTOR,
        critical=law.CRITICAL,
        positive_suffix=POSITIVE,
    )
    for column in INTEGER_COLUMNS:
        controls[column] = controls[column].astype(int)
    rows = pd.concat([rows, controls], ignore_index=True)
    for family, declared in PROPERTY_CELLS.items():
        cells = set(rows.loc[rows["property"] == family, "cell"])
        if cells != set(declared):
            raise RuntimeError(f"{family} cells {sorted(cells ^ set(declared))} differ")
    return rows.loc[:, [*REPLICATE_COLUMNS, *ROW_COLUMNS]]


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The verdict of each cell.

    The study has one size, so it publishes no rate rows (``rate_labels=()``).
    """
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    calibration_verdicts(summary, margins=STUDY.margins, positive_suffix=POSITIVE)
    return finish(summary, rates)


#: The declared rules of the failure accounting: the shared calibration rule.
PROPERTY_RULES = (property_verdicts.calibration_rule(efficiency_band=None),)

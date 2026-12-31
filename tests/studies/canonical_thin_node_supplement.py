"""Declared evidence for the variance of a node with no event (``thin-node-supplement``, X353).

The laws, cells, fits and gates are those of :mod:`tests.studies.thin_node_supplement`, and
:mod:`tests.studies.thin_node_supplement_properties` writes one property cell per cell, horizon and
arm.  The primary phase is the risk by horizon 3 of the cell ``primary``, over all of its samples,
with the three truth tests of the harness.  A constant level keeps its point and counts as a miss.  The run
is ``tests/canonical/thin_node_supplement/regenerate.py``, whose docstring declares how a red cell is
read.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any, Final

import numpy as np
import pandas as pd

from cleverly.exceptions import DataError
from tests.parallel import STUDY_JOBS
from tests.studies import thin_node_supplement as design
from tests.studies.canonical_ltmle import CONSTANT_LEVELS, regimen_rows
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed

SLUG: Final = "thin-node-supplement"
SEED: Final = 2026353501
RESAMPLING_SEED: Final = 2026353502
FAMILY: Final = "thin_node_supplement"
GATES_ARTIFACT: Final = "gates.csv"
READINGS_ARTIFACT: Final = "readings.csv"
STATUSES_ARTIFACT: Final = "statuses.csv"

#: The names of the draws: the declared run's and a smoke's.  The pilot has its own.
STREAM: Final = "x353-run"
SMOKE_STREAM: Final = "x353-smoke"

PRIMARY_SCENARIO: Final = design.PRIMARY.name
PRIMARY_ESTIMAND: Final = design.level_name(design.PRIMARY.horizon)
PRIMARY_N: Final = design.N
PRIMARY_REPLICATES: Final = 2_400


def cell_name(cell: str, horizon: int, arm: str) -> str:
    """The property cell of one arm of a cell at a horizon."""
    return f"{cell}__t{horizon}__{arm}"


PROPERTY_CELLS: Final[dict[str, tuple[str, ...]]] = {
    FAMILY: tuple(
        cell_name(cell.name, horizon, arm)
        for cell in design.CELLS.values()
        for horizon in design.HORIZONS
        for arm in cell.arms(horizon)
    )
}

STUDY = StudyRecord(
    name="the variance of a node where few units show no event",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "thin_node_supplement",
    document="docs/technical-reference/method-evidence/thin-node-supplement.md",
    anchor="the-variance-of-a-node-where-few-units-show-no-event",
    scenarios={PRIMARY_SCENARIO: (PRIMARY_ESTIMAND,)},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly",
    reference=None,
    failure_bound={"cleverly": 0.01},
    modules=(
        "tests/studies/canonical_thin_node_supplement.py",
        "tests/studies/thin_node_supplement.py",
        "tests/studies/thin_node_supplement_properties.py",
        "tests/studies/canonical_ltmle.py",
        "tests/studies/fractional_glm.py",
        "src/cleverly/inference/node_variance.py",
        "tests/studies/evidence/inference.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.canonical_thin_node_supplement",
    properties_module="tests.studies.thin_node_supplement_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_ARTIFACT, READINGS_ARTIFACT, STATUSES_ARTIFACT),
    publication_policy="gated",
)

CONFIGURATION: Final[Mapping[str, Any]] = {
    "cells": {
        name: {**dataclasses.asdict(cell), "gates": [list(gate) for gate in design.gates_of(cell)]}
        for name, cell in design.CELLS.items()
    },
    "visits": design.VISITS,
    "dropout": design.DROPOUT,
    "switch": design.SWITCH,
    "untreated_hazard": design.UNTREATED_HAZARD,
    "g_bounds": design.G_BOUNDS,
    "learners": "unpenalized main-terms logistic regressions; the outcome model is wrong in the "
    "cells whose treated hazard differs by W",
    "scale": "the rows of the property phase are on the logit scale",
    "lines": {
        "coverage_floor": design.COVERAGE_FLOOR,
        "control_ceiling": design.CONTROL_CEILING,
        "width_ceiling": design.WIDTH_CEILING,
        "gain_level": design.GAIN_LEVEL,
        "level": design.LEVEL,
    },
    "stream": STREAM,
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed, with its exact truth."""
    if scenario not in STUDY.scenarios:
        raise KeyError(f"{SLUG} has no scenario {scenario!r}")
    frame = design.draw(design.PRIMARY, np.random.default_rng(seed), n)
    return frame, {PRIMARY_ESTIMAND: design.truth(design.PRIMARY, design.PRIMARY.horizon)}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of the primary scenario, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def cleverly_rows(
    frame: pd.DataFrame, truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    """The primary row of one draw."""
    result = design.fit(design.PRIMARY, frame)
    estimate = result.estimates[PRIMARY_ESTIMAND]
    if not estimate.supplies_inference and estimate.inference not in CONSTANT_LEVELS:
        raise DataError(f"the estimate shows no interval: {estimate.inference}")
    # The walk of each horizon holds the risks of the hazards before targeting.
    walk = result.fits[f"stay @ t={design.PRIMARY.horizon}"].hazard
    initials = dict(zip(walk.targets, walk.initial_levels, strict=True))
    initial = float(initials["stay", None, design.PRIMARY.horizon])
    return regimen_rows(
        STUDY,
        result,
        truth,
        {PRIMARY_ESTIMAND: initial},
        (PRIMARY_ESTIMAND,),
        scenario,
        replicate,
        n=len(frame),
        withhold_constant=True,
    )


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, index, n = key
    return draw_scenario(scenario, n, index)


def _fit(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    scenario, index, _ = key
    return cleverly_rows(*drawn, scenario, index)


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every primary replication."""
    outcomes = replication.fit_primary(
        [(PRIMARY_SCENARIO, index, n) for index in range(replicates)],
        _fit,
        draw=_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    built = pd.DataFrame([row for records in outcomes.kept for row in records])
    return replication.result(outcomes, built.loc[:, list(REPLICATE_COLUMNS)])


__all__ = ["PROPERTY_CELLS", "STUDY", "cell_name", "draw_and_fit", "draw_scenario"]

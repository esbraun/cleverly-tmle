"""Declared evidence for the bound ratio and its reach (``cumulative-bound-omission``, X340).

The laws, cells, fits and gates are those of :mod:`tests.studies.cumulative_bound_omission`, and
:mod:`tests.studies.cumulative_bound_omission_properties` writes one property cell per cell and arm.
The primary phase is a sanity row that no verdict reads: the mean under ``always`` of the open fits
of cell ``k1``.  The run is ``tests/canonical/cumulative_bound_omission/regenerate.py``, a
:class:`~tests.canonical.sharded_run.ShardedRun`, whose docstring declares how a red cell is read.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import cumulative_bound_omission as design
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed

SLUG: Final = "cumulative-bound-omission"
SEED: Final = 2026340501
RESAMPLING_SEED: Final = 2026340502
SUBJECT: Final = "cleverly-cumulative-bound-omission"
FAMILY: Final = "cumulative_bound_omission"
GATES_ARTIFACT: Final = "gates.csv"
READINGS_ARTIFACT: Final = "readings.csv"

#: The names of the draws: the declared run's and a smoke's.  The pilot has its own.
STREAM: Final = "x340-run"
SMOKE_STREAM: Final = "x340-smoke"

#: The primary phase: the open fits of a cell whose bound costs nothing.
PRIMARY_CELL: Final = design.CELLS["k1"]
PRIMARY_SCENARIO: Final = "k1_open"
PRIMARY_ESTIMAND: Final = "ey_regimen[always]"
PRIMARY_N: Final = PRIMARY_CELL.n
PRIMARY_REPLICATES: Final = 400


def cell_name(cell: str, arm: str) -> str:
    """The property cell of one arm of a cell."""
    return f"{cell}__{arm}"


PROPERTY_CELLS: Final[dict[str, tuple[str, ...]]] = {
    FAMILY: tuple(cell_name(cell, arm) for cell in design.CELLS for arm in design.ARMS)
}

STUDY = StudyRecord(
    name="intervals that a cumulative bound makes too narrow",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "cumulative_bound_omission",
    document="docs/technical-reference/method-evidence/cumulative-bound-omission.md",
    anchor="intervals-that-a-cumulative-bound-makes-too-narrow",
    scenarios={PRIMARY_SCENARIO: (PRIMARY_ESTIMAND,)},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=SUBJECT,
    reference=None,
    failure_bound={SUBJECT: 0.01},
    reported_scenarios=frozenset({PRIMARY_SCENARIO}),
    modules=(
        "tests/studies/canonical_cumulative_bound_omission.py",
        "tests/studies/cumulative_bound_omission.py",
        "tests/studies/cumulative_bound_omission_properties.py",
        "tests/studies/_cumulative_bound_omission_law.py",
        "tests/studies/cumulative_bound_omission_pilot.py",
        "tests/discrete_law_hazard_time_varying.py",
        "tests/discrete_law_longitudinal.py",
        "tests/discrete_law_longitudinal_multivalue.py",
        "tests/studies/_cumulative_bound_rate_law.py",
        "tests/studies/canonical_cvtmle.py",
        "tests/studies/canonical_ltmle.py",
        "tests/studies/canonical_tmle.py",
        "tests/studies/clustered_few_cluster_tmle.py",
        "tests/studies/clustered_panel_laws.py",
        "tests/studies/clustered_unequal_laws.py",
        "tests/studies/cumulative_bound_rate.py",
        "tests/studies/few_cluster_floor.py",
        "tests/studies/few_cluster_longitudinal_designs.py",
        "tests/studies/few_cluster_longitudinal_looks.py",
        "tests/studies/few_cluster_longitudinal_msm.py",
        "tests/studies/few_cluster_longitudinal_pilot.py",
        "tests/studies/few_cluster_longitudinal_record.py",
        "tests/studies/few_cluster_moments.py",
        "tests/studies/few_cluster_sequential.py",
        "tests/studies/fractional_glm.py",
        "tests/studies/point_study_helpers.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.canonical_cumulative_bound_omission",
    properties_module="tests.studies.cumulative_bound_omission_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_ARTIFACT, READINGS_ARTIFACT),
    publication_policy="gated",
)

CONFIGURATION: Final[Mapping[str, Any]] = {
    "arms": {"bounded": "the bound of the cell", "open": list(design.OPEN)},
    "open_arm_of_z1": "in sample, with a tree of two leaves",
    "cells": {
        name: {
            "role": cell.role,
            "law": cell.law,
            "parameters": dict(cell.parameters),
            "n": cell.n,
            "engine": cell.engine,
            "bound": cell.bound,
            "n_folds": cell.folds,
            "open_n_folds": cell.open_folds,
            "estimate": cell.estimate,
            "draws": cell.replicates,
            "coverage_floor": cell.floor,
            "old_line_gate": cell.old_line,
        }
        for name, cell in design.CELLS.items()
    },
    "rule": {"ratio_below": design.CUT, "reach_at_least": design.REACH_CUT},
    "lines": {
        "price_floor": design.PRICE_FLOOR,
        "control_ceiling": design.CONTROL_CEILING,
        "control_loss": design.CONTROL_LOSS,
        "shown_loss": design.SHOWN_LOSS,
        "withheld_floor": dict(design.WITHHELD_FLOOR),
        "old_line": design.OLD_LINE,
        "old_shown_floor": design.OLD_SHOWN_FLOOR,
        "old_withheld_floor": design.OLD_WITHHELD_FLOOR,
        "kept_floor": design.KEPT_FLOOR,
        "edge_band": list(design.EDGE_BAND),
        "level": design.LEVEL,
    },
    "stream": STREAM,
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed, with its exact truth."""
    if scenario not in STUDY.scenarios:
        raise KeyError(f"{SLUG} has no scenario {scenario!r}")
    cell = PRIMARY_CELL
    frame = design.law.draw(cell.law, n, np.random.default_rng(seed), **cell.parameters)
    return frame, {PRIMARY_ESTIMAND: design.truth(cell)}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of the primary scenario, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(
    frame: pd.DataFrame, truth: Mapping[str, float], scenario: str, replicate: int, seed: int
) -> list[dict[str, Any]]:
    """The mean under ``always`` of one open fit as a primary row."""
    result = design.fit(PRIMARY_CELL, frame, "open", seed)
    estimate = result.estimates[PRIMARY_ESTIMAND]
    low, high = (float(value) for value in estimate.plugin_interval)
    value = float(truth[PRIMARY_ESTIMAND])
    return [
        {
            "implementation": SUBJECT,
            "scenario": scenario,
            "replicate": replicate,
            "n": int(result.n),
            "estimand": PRIMARY_ESTIMAND,
            "truth": value,
            "estimate": float(estimate.psi),
            "inference_estimate": float(estimate.psi),
            "std_error": float(estimate.plugin_std_error),
            "ci_lower": low,
            "ci_upper": high,
            "inference_scale": "identity",
            "covered": int(low <= value <= high),
            "initial_estimate": float(np.mean(result.fits["always"].steps[0].initial)),
        }
    ]


def _primary_draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, index, n = key
    return draw_scenario(scenario, n, index)


def _primary_fit(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    scenario, index, _ = key
    seed = replicate_seed(STUDY, scenario, index) % 2**32
    return primary_rows(*drawn, scenario, index, seed)


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every primary replication of the sanity row."""
    outcomes = replication.fit_primary(
        [(PRIMARY_SCENARIO, index, n) for index in range(replicates)],
        _primary_fit,
        draw=_primary_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    built = pd.DataFrame([row for records in outcomes.kept for row in records])
    return replication.result(outcomes, built.loc[:, list(REPLICATE_COLUMNS)])


__all__ = ["PROPERTY_CELLS", "STUDY", "cell_name", "draw_and_fit", "draw_scenario"]

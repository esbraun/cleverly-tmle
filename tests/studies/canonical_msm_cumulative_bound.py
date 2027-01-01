"""Declared evidence for the joint rule on coefficients (``msm-cumulative-bound``, X338).

The laws, fits and gates are those of :mod:`tests.studies.msm_cumulative_bound`, and
:mod:`tests.studies.msm_cumulative_bound_properties` writes one property cell per stream and arm.
The primary phase is a sanity row that no verdict reads: the coefficient ``never`` of the small-bound
fit of stream ``C4``.  The run is ``tests/canonical/msm_cumulative_bound/regenerate.py``, a
:class:`~tests.canonical.sharded_run.ShardedRun`, whose docstring declares how a red cell is read.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _msm_cumulative_bound_law as law
from tests.studies import msm_cumulative_bound as design
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed

SLUG: Final = "msm-cumulative-bound"
SEED: Final = 2026338001
RESAMPLING_SEED: Final = 2026338002
SUBJECT: Final = "cleverly-msm-cumulative-bound"
FAMILY: Final = "msm_cumulative_bound"
GATES_ARTIFACT: Final = "gates.csv"
READINGS_ARTIFACT: Final = "readings.csv"
TERMS_ARTIFACT: Final = "terms.csv"

#: The primary phase: the small-bound fit of one stream.
PRIMARY_STREAM: Final = "C4"
PRIMARY_SCENARIO: Final = "c4_open"
PRIMARY_ESTIMAND: Final = "msm_regimen[never]"
PRIMARY_N: Final = law.size(PRIMARY_STREAM)
PRIMARY_REPLICATES: Final = 400


def cell_name(stream: str, arm: str) -> str:
    """The property cell of one arm of a stream."""
    return f"{stream}__{arm}"


PROPERTY_CELLS: Final[dict[str, tuple[str, ...]]] = {
    FAMILY: tuple(cell_name(stream, arm) for stream in law.STREAMS for arm in design.ARMS)
}

STUDY = StudyRecord(
    name="coefficient intervals that a cumulative bound makes too narrow",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "msm_cumulative_bound",
    document="docs/technical-reference/method-evidence/msm-cumulative-bound.md",
    anchor="coefficient-intervals-that-a-cumulative-bound-makes-too-narrow",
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
        "tests/discrete_law_hazard_time_varying.py",
        "tests/discrete_law_longitudinal.py",
        "tests/discrete_law_longitudinal_multivalue.py",
        "tests/studies/_cumulative_bound_omission_law.py",
        "tests/studies/_cumulative_bound_rate_law.py",
        "tests/studies/_msm_cumulative_bound_law.py",
        "tests/studies/canonical_cvtmle.py",
        "tests/studies/canonical_ltmle.py",
        "tests/studies/canonical_msm_cumulative_bound.py",
        "tests/studies/canonical_tmle.py",
        "tests/studies/clustered_few_cluster_tmle.py",
        "tests/studies/clustered_panel_laws.py",
        "tests/studies/clustered_unequal_laws.py",
        "tests/studies/cumulative_bound_omission.py",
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
        "tests/studies/msm_cumulative_bound.py",
        "tests/studies/msm_cumulative_bound_properties.py",
        "tests/studies/point_study_helpers.py",
    ),
    runner_module="tests.studies.canonical_msm_cumulative_bound",
    properties_module="tests.studies.msm_cumulative_bound_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_ARTIFACT, READINGS_ARTIFACT, TERMS_ARTIFACT),
    publication_policy="gated",
)

CONFIGURATION: Final[Mapping[str, Any]] = {
    "arms": {"bounded": "the bound of the stream", "open": [design.REFERENCE_BOUND, 1.0]},
    "rule": {"ratio_below": design.RATIO_CUT, "reach_at_least": design.REACH_CUT},
    "streams": {
        stream: {
            "n": law.size(stream),
            "coefficient": law.TERMS[stream],
            "bound": law.BOUNDS[stream],
            "draws": design.draws(stream),
            "gates": [
                {
                    "gate": gate.name,
                    "arm": gate.arm,
                    "group": gate.group,
                    "event": gate.event,
                    "first": gate.n,
                    "required": gate.minimum,
                    "excluded_rate": gate.null,
                }
                for gate in design.gates(stream)
            ],
        }
        for stream in law.STREAMS
    },
    "seed_root": law.ROOT,
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed, with its exact truth."""
    if scenario not in STUDY.scenarios:
        raise KeyError(f"{SLUG} has no scenario {scenario!r}")
    frame = law.draw(PRIMARY_STREAM, np.random.default_rng(seed), n)
    return frame, {PRIMARY_ESTIMAND: float(law.truth(PRIMARY_STREAM)["never"])}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of the primary scenario, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(
    frame: pd.DataFrame, truth: Mapping[str, float], scenario: str, replicate: int, seed: int
) -> list[dict[str, Any]]:
    """The coefficient ``never`` of one small-bound fit as a primary row."""
    result = law.fit(PRIMARY_STREAM, frame, design.REFERENCE_BOUND, seed, seed)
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
            "initial_estimate": float(np.mean(result.msm_fits[0].fits[0].steps[0].initial)),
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

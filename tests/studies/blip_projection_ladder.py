r"""The size ladder of ``blip-projection``'s learned cell, a ``reporting`` record (X99, plan 5.3).

Law N at n = 1,000 and 2,000, fitted as N-sl is (the study Super Learner, five folds;
:data:`~tests.studies.blip_projection.N_LEARNERS`), beside N-sl at 4,000 in
``blip-projection``.  The ladder reads the bias times :math:`\sqrt n` and the SE ratio across
the three sizes; it gates nothing and states no verdict, so it lives in its own record under
``publication_policy="reporting"`` (plan 5.3, "separate records").

One record holds both rungs.  A record's ``n`` is its primary's, and a property cell carries
its own: **L-1000 is the primary** (1,000 replicates of the five node-1 and node-2
coefficients, on this record's seed) and **L-2000 its property cell** (five
``interval_calibration`` rows, diagnostic, 1,000 replicates on the stream
``stream_seed(STUDY, "property_sample", "l_2000", r)``).  Neither rung is fitted twice.

**Status: declared, not run.**  The record joins
:func:`~tests.studies.evidence.registry.registered` only with its run
(``tests/canonical/blip_projection_ladder/regenerate.py``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import blip_projection as main
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, StudyRecord
from tests.studies.evidence.seeds import draw_replicate

SLUG = "blip-projection-ladder"
SEED = 20269902
RESAMPLING_SEED = 2026990201
IMPLEMENTATION = main.IMPLEMENTATION
FAILURE_BOUND = main.FAILURE_BOUND
PRIMARY_SCENARIO = "l_1000"
PRIMARY_REPLICATES = main.R_LADDER
PRIMARY_N = main.SCENES[PRIMARY_SCENARIO].n
READERS = main.LADDER_READERS
PROPERTY_CELLS = main.property_cells(READERS)

STUDY = StudyRecord(
    name="Longitudinal blip projection: the learned cell's size ladder",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "blip_projection_ladder",
    document="docs/technical-reference/method-evidence/blip-projection-ladder.md",
    anchor="longitudinal-blip-projection-the-learned-cells-size-ladder",
    scenarios={PRIMARY_SCENARIO: main.keys_of(PRIMARY_SCENARIO)},
    # At R = 1,000 a 0.10 SD bias verdict passes an exact estimator with 0.44: the primary is
    # read for its numbers, not judged (review minor 5).
    reported_scenarios=frozenset({PRIMARY_SCENARIO}),
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=main.STUDY.margins,
    implementation=IMPLEMENTATION,
    reference=None,
    calibration_efficiency_ratio=False,
    failure_bound={IMPLEMENTATION: FAILURE_BOUND},
    modules=tuple(
        sorted(
            {
                *main.STUDY.modules,
                "tests/studies/blip_projection_ladder.py",
                "tests/studies/blip_projection_ladder_properties.py",
            }
        )
    ),
    runner_module="tests.studies.blip_projection_ladder",
    properties_module="tests.studies.blip_projection_ladder_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="reporting",
)

#: The primary: N-sl's fit on law N at n = 1,000, on this record's seed.
PRIMARY = main.Primary(STUDY, PRIMARY_SCENARIO, PRIMARY_SCENARIO)

CONFIGURATION: dict[str, Any] = {
    "estimator": "BlipProjection",
    "law": "N",
    "rungs": {"l_1000": "primary, n = 1,000", "l_2000": "property cell, n = 2,000"},
    "rung_replicates": PRIMARY_REPLICATES,
    "learners": main.CONFIGURATION["learners"]["learned"],
    "n_folds": main.LEARNED_FOLDS,
    "weight": main.CONFIGURATION["weight"],
    "reading": "reported: bias x sqrt(n) and the SE ratio beside N-sl at n = 4,000",
    "reference": main.CONFIGURATION["reference"],
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One draw of law N with the projection's exact truths."""
    return PRIMARY.draw_from_seed(scenario, n, seed)


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of the primary scenario, from this record's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Every replication of L-1000."""
    return PRIMARY.draw_and_fit(replicates=replicates, n=n, n_jobs=n_jobs)


def truth_table() -> Mapping[str, Mapping[str, float]]:
    return {PRIMARY_SCENARIO: PRIMARY.truths()}


__all__ = ["CONFIGURATION", "PRIMARY", "STUDY", "draw_and_fit", "draw_scenario", "truth_table"]

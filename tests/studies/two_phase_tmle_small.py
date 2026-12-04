"""The reporting-only record of ``two-phase-tmle`` at a cohort of n = 1,000 (X7 study S1).

The gated record holds one n (4,000); this record publishes the same laws, the same four gated
arms and the same primary reading at n = 1,000 on its own seeds, under
``publication_policy="reporting"``, so a red cell is published and gates nothing. It declares no
property cell, adds no support row, and its draws are disjoint from the gated record's
(``test_two_phase_tmle_design``). At n = 1,000 the shift family's phase two holds about 300
rows and the complete-case bias is still 4.9 of its SDs; the record reports the primary arms only.

It names no comparator. The ``txshift`` comparison (X7 study S3) pairs with the gated record's
shift draws at n = 4,000 (:mod:`tests.studies.two_phase_txshift_reference`), so no row of this
record is its subject; the gated record's ``pending_reference`` is the one pointer to it.

**Fit failures, declared before the run.** The record inherits the failure bound of 0.01. At
n = 1,000 the default lower sampling bound :math:`5 / (\\sqrt n \\log n)` is 0.0229, above the
smallest true control :math:`\\pi` (about 0.01 to 0.02), so sampled controls reach the bound.
Rows clipped there slow the sampling tilt's iteration; they do not stop it. At the earlier
25-step cap, 7 of the first 400 case-cohort draws did not solve; at 100 steps none did, and the
cap is now 200 (design review 3, M1). At 200, 0 of those 400 draws failed, and 2.5% to 5% of
them used every step. A tilt that still does not solve raises a recorded ``DataError``, which
costs its replicate. The record is reporting-only, so a breach of the bound blocks nothing; each
arm's failure rate is reported, and the record states no finding about the default bound.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _two_phase_tmle_law as law
from tests.studies import two_phase_tmle as gated
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, StudyRecord
from tests.studies.evidence.seeds import draw_replicate

SLUG = "two-phase-tmle-small"
SEED = 20271711
RESAMPLING_SEED = 20271712
PRIMARY_REPLICATES = gated.PRIMARY_REPLICATES
PRIMARY_N = law.N_SMALL

STUDY = replace(
    gated.STUDY,
    name="The augmented two-phase TMLE at n = 1,000",
    slug=SLUG,
    document="docs/technical-reference/method-evidence/two-phase-tmle-small.md",
    artifacts=ROOT / "tests" / "canonical" / "two_phase_tmle_small",
    anchor="the-augmented-two-phase-tmle-at-n--1000",
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    implementation="cleverly-two-phase-tmle",
    modules=(
        "tests/studies/two_phase_tmle_small.py",
        "tests/studies/two_phase_tmle_small_properties.py",
        *gated.STUDY.modules,
    ),
    runner_module="tests.studies.two_phase_tmle_small",
    properties_module="tests.studies.two_phase_tmle_small_properties",
    property_cells={},
    efficiency_bounds={},
    bias_row_families=frozenset(),
    publication_policy="reporting",
    reference=None,
    reference_replicates={},
    reference_scenarios={},
    pending_reference=None,
    pending_reason="",
    comparison=None,
    # No comparator side here, so only the cleverly side keeps its bound.
    failure_bound={"cleverly-two-phase-tmle": gated.FAILURE_BOUND},
)

CONFIGURATION = dict(gated.CONFIGURATION)


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed, through the gated record's sampler."""
    return gated.draw_from_seed(scenario, n, seed)


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario``, from this record's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def draw_and_fit(
    *, replicates: int, n: int, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY
) -> replication.PhaseResult:
    """Draw and fit every primary replication of this record."""
    return gated.draw_and_fit(replicates=replicates, n=n, n_jobs=n_jobs, record=record)


def extra_artifacts(rows: pd.DataFrame) -> dict[str, Any]:
    """The harness columns of every primary replication and arm."""
    return gated.extra_artifacts(rows)

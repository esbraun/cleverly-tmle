"""The reporting-only record of ``case-control-known-prevalence`` at 500 cases (X7 study S2).

The gated record holds one n (2,000 cases); this record publishes the same law, the same three
designs and the same primary reading at 500 cases on its own seeds, under
``publication_policy="reporting"``, so a red cell is published and gates nothing. It declares no
property cell, adds no support row, and its draws are disjoint from the gated record's
(``test_case_control_known_prevalence_design``).
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _case_control_known_prevalence_law as law
from tests.studies import case_control_known_prevalence as gated
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, StudyRecord
from tests.studies.evidence.seeds import draw_replicate

SLUG = "case-control-known-prevalence-small"
SEED = 20271731
RESAMPLING_SEED = 20271732
PRIMARY_REPLICATES = gated.PRIMARY_REPLICATES
PRIMARY_N = law.N1_SMALL

STUDY = replace(
    gated.STUDY,
    name="The case-control TMLE with a known prevalence at 500 cases",
    slug=SLUG,
    document="docs/technical-reference/method-evidence/case-control-known-prevalence-small.md",
    artifacts=ROOT / "tests" / "canonical" / "case_control_known_prevalence_small",
    anchor="the-case-control-tmle-with-a-known-prevalence-at-500-cases",
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    implementation="cleverly-case-control",
    modules=(
        "tests/studies/case_control_known_prevalence_small.py",
        "tests/studies/case_control_known_prevalence_small_properties.py",
        *gated.STUDY.modules,
    ),
    runner_module="tests.studies.case_control_known_prevalence_small",
    properties_module="tests.studies.case_control_known_prevalence_small_properties",
    property_cells={},
    efficiency_bounds={},
    bias_row_families=frozenset(),
    publication_policy="reporting",
)

CONFIGURATION = {**gated.CONFIGURATION, "cases": PRIMARY_N}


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

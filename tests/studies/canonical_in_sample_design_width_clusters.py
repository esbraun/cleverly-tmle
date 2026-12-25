r"""Declared evidence for the studied width of ``T12`` (``in-sample-design-width-clusters``, X342).

An in-sample fit keeps its label up to .02 outcome-model column per cluster, or at a width that a
study measured.  ``T12`` holds such a pair, 3 columns on 40 clusters, and counts effective
clusters in the smaller arm when treatment shares differ.  ``in-sample-design-width`` measured one
point of that edge, 80 clusters treated whole, for the ATE alone.  This study measures five points
of it for the five targets that the row answers for.  Laws, designs and fits are
:mod:`tests.studies._design_width_clusters_law`; the families are
:mod:`tests.studies.in_sample_design_width_clusters_properties`:

=========================  ======================================================================
family                     cells
=========================  ======================================================================
``interval_calibration``   ``ate``, ``ey1``, ``ey0``, log ``rr`` and log ``or`` of the five designs:
                           SE ratio and coverage in the calibration bands, and bias inside the
                           margin.  Each ATE has a shrunken-SE control
``narrow_past_limit``      the clusters of ``j68`` with 21 columns, whose SE ratio must fall below
                           a ceiling
``label_supported``        reported: the share of draws whose five targets read supported
=========================  ======================================================================

The primary phase fits ``j50``.  No comparator claims this label, so the study reads each cell
against its exact truth.  The reading of a red cell is declared in
``tests/canonical/in_sample_design_width_clusters/regenerate.py`` before any run.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _design_width_clusters_law as law
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed
from tests.studies.point_study_helpers import initial_estimates, primary_rows

SLUG = "in-sample-design-width-clusters"
SEED = 20277941
RESAMPLING_SEED = 20277942
FAILURE_BOUND = 0.01
IMPLEMENTATION = "cleverly"

#: The primary phase: the design with 50 clusters.
PRIMARY_SCENARIO = "j50"
PRIMARY_N = law.EDGE[PRIMARY_SCENARIO].rows
PRIMARY_REPLICATES = 2_800

PROPERTY_CELLS: dict[str, tuple[str, ...]] = {
    "interval_calibration": tuple(
        cell
        for name in law.EDGE
        for cell in (
            *(f"{name}__{target}__correctly_specified" for target in law.TARGETS),
            f"{name}__ate__shrunken_se_control",
        )
    ),
    "narrow_past_limit": tuple(law.WIDE),
    "label_supported": tuple(law.EDGE),
}

STUDY = StudyRecord(
    name="the width of in-sample outcome regressions on few effective clusters",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "in_sample_design_width_clusters",
    document="docs/technical-reference/method-evidence/in-sample-design-width-clusters.md",
    anchor="the-width-of-in-sample-outcome-regressions-on-few-effective-clusters",
    scenarios={PRIMARY_SCENARIO: law.TARGETS},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=IMPLEMENTATION,
    reference=None,
    failure_bound={IMPLEMENTATION: FAILURE_BOUND},
    modules=(
        "tests/studies/canonical_in_sample_design_width_clusters.py",
        "tests/studies/in_sample_design_width_clusters_properties.py",
        "tests/studies/_design_width_clusters_law.py",
        "tests/studies/point_study_helpers.py",
        "src/cleverly/_design_width.py",
        "src/cleverly/estimators/_nuisance.py",
        "src/cleverly/estimators/tmle.py",
        "src/cleverly/fluctuation/iterative.py",
        "src/cleverly/inference/cluster.py",
        "src/cleverly/inference/influence.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.canonical_in_sample_design_width_clusters",
    properties_module="tests.studies.in_sample_design_width_clusters_properties",
    property_cells=PROPERTY_CELLS,
    calibration_efficiency_ratio=False,
    publication_policy="gated",
)

CONFIGURATION = {
    "construction": "in-sample point TMLE (cross_fit=False), every other option at its default",
    "designs": {name: vars(design) for name, design in law.DESIGNS.items()},
    "outcome_learner": "unpenalized logistic GLM on treatment and every covariate",
    "treatment_learners": {
        "logit": "unpenalized logistic GLM on every covariate",
        "prior": "the observed share",
    },
    "conditioning": (
        "a conditioned draw repeats its treatment until the shares differ by the library's test "
        "and at least 40 effective clusters remain"
    ),
    "estimands": list(law.TARGETS),
    "cross_fit": False,
    "simultaneous_intervals": False,
}


def studied_clusters(passed: Mapping[str, bool]) -> int | None:
    """The fewest clusters on which ``T12`` holds 3 columns, from the verdicts of this study.

    The reading was fixed before any run.  A design passes when all of its gated cells pass.  The
    pair takes the fewest clusters at which that design and every larger one passed.  It goes when
    the largest design is red, or when the wide control is, because the study then cannot see a
    width that is too large.

    Parameters
    ----------
    passed : Mapping of str to bool
        Whether every gated cell of each design of :data:`~tests.studies.
        _design_width_clusters_law.DESIGNS` passed.

    Returns
    -------
    int or None
        The cluster count of the pair, or ``None`` when the row holds no pair.
    """
    if not all(passed[name] for name in law.WIDE):
        return None
    fewest = None
    for name, design in sorted(law.EDGE.items(), key=lambda item: -item[1].clusters):
        if not passed[name]:
            break
        fewest = design.clusters
    return fewest


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one primary sample from an explicit seed for the published-seed audit."""
    if scenario not in STUDY.scenarios or n != PRIMARY_N:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r} at n = {n}")
    return law.draw(law.EDGE[scenario], seed), dict(law.TRUTH)


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one replication from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def cleverly_rows(
    result: Any, truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    """Convert one fit to the shared replication schema."""
    return primary_rows(
        result=result,
        truth=truth,
        implementation=IMPLEMENTATION,
        scenario=scenario,
        replicate=replicate,
        estimands=law.TARGETS,
        initials=initial_estimates(result, law.TARGETS),
    )


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, replicate, n = key
    return draw_scenario(scenario, n, replicate)


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    scenario, replicate, _ = key
    frame, truth = drawn
    return cleverly_rows(law.fit(law.EDGE[scenario], frame), truth, scenario, replicate)


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every declared primary replication."""
    outcomes = replication.fit_primary(
        [(PRIMARY_SCENARIO, replicate, n) for replicate in range(replicates)],
        _replicate,
        draw=_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    built = pd.DataFrame([row for rows in outcomes.kept for row in rows])
    return replication.result(outcomes, built.loc[:, list(REPLICATE_COLUMNS)])


def truth_table() -> Mapping[str, Mapping[str, float]]:
    """The exact truth of every primary estimand, by scenario."""
    return {PRIMARY_SCENARIO: dict(law.TRUTH)}


__all__ = [
    "PROPERTY_CELLS",
    "STUDY",
    "draw_and_fit",
    "draw_scenario",
    "studied_clusters",
    "truth_table",
]

r"""Declared evidence for the event limit of in-sample point fits (``in-sample-design-width-events``).

The subject is the support label of an in-sample ``TMLE`` fit of a rare binary outcome.  The
residuals of a logistic regression shrink with its columns per event, so support stops at one
column for 12.5 effective events or non-events, whichever are fewer.  The study asks whether
intervals at that limit are calibrated, and whether intervals past it, at the limit of .02 column
per row, are too narrow.  ``in-sample-design-width`` reads the limit on rows, on common outcomes.
Laws and designs are :mod:`tests.studies._design_width_events_law`; the property families are
:mod:`tests.studies.in_sample_design_width_events_properties`:

=========================  ======================================================================
family                     cells
=========================  ======================================================================
``interval_calibration``   the four designs at the limit: SE ratio and coverage in the calibration
                           bands, and bias inside the margin
``narrow_past_limit``      two designs past it, whose SE ratio must fall below a ceiling
``label_supported``        the share of draws whose interval reads supported, at the limit
``inside_limit``           the share of draws whose reason names no width, past or unread
``names_width``            past the limit, the share of draws whose reason names the width: every
                           completed fit
``arm_means``              reported: the two arm means of every design at the limit
=========================  ======================================================================

**What the cells can see.**  ``uneven_4k`` is the hard case: the formula puts its loss near .015 of
the standard error.  ``rare_4k`` loses less than .005.  The band of ``interval_calibration`` passes
a true ratio down to about .94, so a green cell bounds the loss near six percent and not at the two
percent of the limit.  Counting the events of both arms together, or without their weights, would
leave ``by_arm_8k`` and ``weighted_4k`` inside: the design test checks those counts on a draw.

**No comparator.**  No implementation claims this label.  The study reads each cell against its
exact truth.

**Publication policy** is ``gated``: no red is predicted.  The red-cell reading is declared in
``tests/canonical/in_sample_design_width_events/regenerate.py`` before any run.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _design_width_events_law as law
from tests.studies._design_width_law import fit
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed
from tests.studies.point_study_helpers import initial_estimates, primary_rows

SLUG = "in-sample-design-width-events"
SEED = 20267772
RESAMPLING_SEED = 20267773
FAILURE_BOUND = 0.01
IMPLEMENTATION = "cleverly"

#: The primary phase: the uneven risk at the limit, with its arm means.
PRIMARY_SCENARIO = "uneven_4k"
PRIMARY_N = law.AT_LIMIT[PRIMARY_SCENARIO].rows
PRIMARY_REPLICATES = 2_800
PRIMARY_ESTIMANDS = ("ate", "ey1", "ey0")

PROPERTY_CELLS: dict[str, tuple[str, ...]] = {
    "interval_calibration": tuple(f"{name}__correctly_specified" for name in law.AT_LIMIT),
    "narrow_past_limit": tuple(law.PAST_LIMIT),
    "label_supported": tuple(law.AT_LIMIT),
    "inside_limit": tuple(law.AT_LIMIT),
    "names_width": tuple(law.PAST_LIMIT),
    "arm_means": tuple(f"{name}__{mean}" for name in law.AT_LIMIT for mean in ("ey1", "ey0")),
}

STUDY = StudyRecord(
    name="the events of in-sample outcome regressions",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "in_sample_design_width_events",
    document="docs/technical-reference/method-evidence/in-sample-design-width-events.md",
    anchor="the-events-of-in-sample-outcome-regressions",
    scenarios={PRIMARY_SCENARIO: PRIMARY_ESTIMANDS},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=IMPLEMENTATION,
    reference=None,
    failure_bound={IMPLEMENTATION: FAILURE_BOUND},
    modules=(
        "tests/studies/canonical_in_sample_design_width_events.py",
        "tests/studies/in_sample_design_width_events_properties.py",
        "tests/studies/_design_width_events_law.py",
        "tests/studies/_design_width_law.py",
        "tests/studies/point_study_helpers.py",
        "src/cleverly/_design_width.py",
        "src/cleverly/estimators/_nuisance.py",
        "src/cleverly/estimators/tmle.py",
        "src/cleverly/fluctuation/iterative.py",
        "src/cleverly/inference/influence.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.canonical_in_sample_design_width_events",
    properties_module="tests.studies.in_sample_design_width_events_properties",
    property_cells=PROPERTY_CELLS,
    calibration_efficiency_ratio=False,
    publication_policy="gated",
)

CONFIGURATION = {
    "construction": "in-sample point TMLE (cross_fit=False), every other option at its default",
    "designs": {name: vars(design) for name, design in law.DESIGNS.items()},
    "log_weight_sd": law.point.LOG_WEIGHT_SD,
    "outcome_learner": "unpenalized logistic GLM",
    "treatment_learner": "the observed share",
    "estimands": list(PRIMARY_ESTIMANDS),
    "cross_fit": False,
    "simultaneous_intervals": False,
}


# ---------------------------------------------------------------------------- primary


def primary_truth() -> dict[str, float]:
    """The exact truth of each primary estimand."""
    zero, one = law.arm_means(law.AT_LIMIT[PRIMARY_SCENARIO])
    return {"ate": one - zero, "ey1": one, "ey0": zero}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one primary sample from an explicit seed for the published-seed audit."""
    if scenario not in STUDY.scenarios or n != PRIMARY_N:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r} at n = {n}")
    return law.draw(law.AT_LIMIT[scenario], seed), primary_truth()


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
        estimands=PRIMARY_ESTIMANDS,
        initials=initial_estimates(result, PRIMARY_ESTIMANDS),
    )


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, replicate, n = key
    return draw_scenario(scenario, n, replicate)


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    scenario, replicate, _ = key
    frame, truth = drawn
    return cleverly_rows(fit(law.AT_LIMIT[scenario], frame), truth, scenario, replicate)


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
    return {PRIMARY_SCENARIO: primary_truth()}


__all__ = [
    "PROPERTY_CELLS",
    "STUDY",
    "draw_and_fit",
    "draw_scenario",
    "truth_table",
]

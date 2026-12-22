r"""Declared evidence for the width limit of in-sample point fits (``in-sample-design-width``).

The subject is the support label of ``TMLE(cross_fit=False)``.  An outcome regression of ``d``
columns on ``m`` effective units reports a standard error of about ``1 - d / m`` of its sampling
SD, so support stops at ``d / m = .02``, or at .20 columns per cluster when treatment does not
vary between clusters.  The study asks whether intervals at that limit are calibrated, whether
those past it are too narrow, and whether the label tells the two apart.  Laws, designs and fits
are :mod:`tests.studies._design_width_law`; the property families are
:mod:`tests.studies.in_sample_design_width_properties`:

=========================  ======================================================================
family                     cells
=========================  ======================================================================
``interval_calibration``   the 22 designs at the limit: SE ratio and coverage in the calibration
                           bands, and bias inside the margin
``narrow_past_limit``      six designs past it, whose SE ratio must fall below a ceiling
``learned_rule_bias``      a rule learned and evaluated on the same rows with 39 columns, whose
                           bias must exceed the margin upwards
``label_supported``        the share of draws whose interval reads supported
``inside_limit``           the share of draws whose width the library read and found inside
``names_width``            past the limit, the share of draws whose reason names it: every draw
``arm_means``              reported: both arm means of every design at the limit
``penalty_contrast``       reported: ridge at a quarter of a column per row, at two penalties
=========================  ======================================================================

**No comparator.**  No implementation claims this label.  The study reads each cell against its
exact truth.

**Publication policy** is ``gated``: no red is predicted.  The red-cell reading is declared in
``tests/canonical/in_sample_design_width/regenerate.py`` before any run.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _design_width_law as law
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed
from tests.studies.point_study_helpers import initial_estimates, primary_rows

SLUG = "in-sample-design-width"
SEED = 20267752
RESAMPLING_SEED = 20267753
FAILURE_BOUND = 0.01
IMPLEMENTATION = "cleverly"

#: The primary phase: logistic regression at the limit on 1,000 rows, with its arm means.
PRIMARY_SCENARIO = "logistic_1k"
PRIMARY_N = law.AT_LIMIT[PRIMARY_SCENARIO].rows
PRIMARY_REPLICATES = 2_800
PRIMARY_ESTIMANDS = ("ate", "ey1", "ey0")

#: The designs of ``narrow_past_limit``; the learned rule has its own family.
NARROW = tuple(name for name in law.PAST_LIMIT if name != "learned_rule")
#: The designs without declared outcome bounds, whose intervals read experimental for that reason.
UNBOUNDED = tuple(
    name for name, design in law.AT_LIMIT.items() if design.outcome in {"ols", "ridge"}
)
#: The designs whose supported share is gated.
SUPPORTED = tuple(
    name for name in law.AT_LIMIT if name not in {*UNBOUNDED, "mechanism_4k", "whole_40"}
)
#: The designs whose supported share is reported.  The sparse-arm floor holds back some draws of
#: ``whole_40``, and no claim rests on the label of the mechanism-only design.
SHARE_REPORTED = ("mechanism_4k", "whole_40")

PROPERTY_CELLS: dict[str, tuple[str, ...]] = {
    "interval_calibration": tuple(f"{name}__correctly_specified" for name in law.AT_LIMIT),
    "narrow_past_limit": NARROW,
    "learned_rule_bias": ("learned_rule",),
    "label_supported": (*SUPPORTED, *SHARE_REPORTED),
    "inside_limit": tuple(law.AT_LIMIT),
    "names_width": tuple(law.PAST_LIMIT),
    "arm_means": tuple(f"{name}__{mean}" for name in law.AT_LIMIT for mean in ("ey1", "ey0")),
    "penalty_contrast": tuple(law.PENALTY),
}

STUDY = StudyRecord(
    name="the width of in-sample outcome regressions",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "in_sample_design_width",
    document="docs/technical-reference/method-evidence/in-sample-design-width.md",
    anchor="the-width-of-in-sample-outcome-regressions",
    scenarios={PRIMARY_SCENARIO: PRIMARY_ESTIMANDS},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=IMPLEMENTATION,
    reference=None,
    truth_varies_by_replicate=True,
    failure_bound={IMPLEMENTATION: FAILURE_BOUND},
    modules=(
        "tests/studies/canonical_in_sample_design_width.py",
        "tests/studies/in_sample_design_width_properties.py",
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
    runner_module="tests.studies.canonical_in_sample_design_width",
    properties_module="tests.studies.in_sample_design_width_properties",
    property_cells=PROPERTY_CELLS,
    calibration_efficiency_ratio=False,
    publication_policy="gated",
)

CONFIGURATION = {
    "construction": "in-sample point TMLE (cross_fit=False), every other option at its default",
    "designs": {name: vars(design) for name, design in law.DESIGNS.items()},
    "cluster_rows": law.CLUSTER_ROWS,
    "log_weight_sd": law.LOG_WEIGHT_SD,
    "observed_probability": law.OBSERVED,
    "outcome_learners": {
        "ols": "unpenalized least squares",
        "ridge": "ridge, penalty (n / 500) ** 0.75",
        "ridge_strong": "ridge, 50 times that penalty",
        "logistic": "unpenalized logistic GLM",
        "quadratic": "logistic GLM on every square and pairwise product",
        "products": "logistic GLM with treatment-by-covariate products",
        "constant": "the observed mean",
    },
    "treatment_learners": {
        "prior": "the observed share",
        "logit": "unpenalized logistic GLM on every covariate",
    },
    "estimands": ["ate", "ey1", "ey0", "ey_learned_rule"],
    "cross_fit": False,
    "simultaneous_intervals": False,
}


# ---------------------------------------------------------------------------- primary


def primary_truth() -> dict[str, float]:
    """The exact truth of each primary estimand."""
    zero, one = law.arm_means(law.AT_LIMIT[PRIMARY_SCENARIO].law)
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
    return cleverly_rows(law.fit(law.AT_LIMIT[scenario], frame), truth, scenario, replicate)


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

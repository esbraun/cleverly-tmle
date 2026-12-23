r"""Declared evidence for the width limit of longitudinal fits (``in-sample-design-width-longitudinal``).

The subject is the support label of an in-sample fit of ``LTMLE``, ``SDR``, ``IPSI``,
``SequentialGComputation`` and ``ParametricGFormula``.  Each regression at a visit is fitted on the
rows it can use and evaluated on the same rows.  With ``d`` columns on ``m`` effective rows its
residuals shrink, so support stops at ``d / m = .02``, at one column for 12.5 effective events of an
event target, or at .20 columns per cluster when the followers' shares do not differ between
clusters.  The study asks whether intervals at that limit are calibrated, how much of the standard
error the width costs there, and whether intervals past it are too narrow.  Laws, designs and fits
are :mod:`tests.studies._design_width_longitudinal_law`; the property families are
:mod:`tests.studies.in_sample_design_width_longitudinal_properties`:

=========================  ======================================================================
family                     cells
=========================  ======================================================================
``interval_calibration``   the 34 designs at the limit: SE ratio and coverage in the calibration
                           bands, and bias inside the margin
``narrow_past_limit``      ten designs past it, whose SE ratio must fall below a ceiling
``inside_limit``           the share of draws whose widths the library read and found inside
``label_supported``        the share of draws whose interval reads supported, for the four designs
                           that a registered row covers
``names_width``            past the limit, the share of draws whose reason names it: every
                           completed fit
``early_horizon``          one fit past the limit at its last visit: every completed fit keeps the
                           first visit inside and names the width at the last
``twin_ratio``             reported: ten designs at the limit are fitted again at one or two
                           columns, and so is a law whose risk sits in one small stratum.  The
                           ratio of the two SE ratios is the loss that the width costs
``levels``                 reported: the mean under the plan of interest of every design at the
                           limit
=========================  ======================================================================

**The second reading.**  The band of ``interval_calibration`` passes a cell whose true ratio is
.95, so it does not test the size of the loss.  ``tolerance_reading`` of the properties module
divides the SE ratio of each of the ten designs by that of its twin, with a joint 99% interval.  A
design reads past the tolerance when the upper end falls below .98, or below .96 for ``steep_2k``
and ``stratum_16k``, whose loss the theory puts above two percent.

**No comparator.**  No implementation claims this label.  The study reads each cell against its
exact truth.

**Publication policy** is ``gated``: no red is predicted.  The red-cell reading is declared in
``tests/canonical/in_sample_design_width_longitudinal/regenerate.py`` before any run.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _design_width_longitudinal_law as law
from tests.studies.canonical_ltmle import regimen_initials, regimen_rows
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed

SLUG = "in-sample-design-width-longitudinal"
SEED = 20267762
RESAMPLING_SEED = 20267763
FAILURE_BOUND = 0.01
IMPLEMENTATION = "cleverly"

#: The primary phase: the confounded two-visit design at the limit, with its two levels.
PRIMARY_SCENARIO = "confounded_4k"
PRIMARY_N = law.AT_LIMIT[PRIMARY_SCENARIO].rows
PRIMARY_REPLICATES = 2_800
PRIMARY_LEVELS = (law.TREATED, law.UNTREATED)
PRIMARY_CONTRAST = f"ate_regimen[{law.TREATED} vs {law.UNTREATED}]"
PRIMARY_ESTIMANDS = (PRIMARY_CONTRAST, *(f"ey_regimen[{name}]" for name in PRIMARY_LEVELS))

#: The designs that a registered row covers, whose label is gated.
SUPPORTED = ("censored_4k", "means_held_4k", "hazard_each_4k", "continuation_8k")

PROPERTY_CELLS: dict[str, tuple[str, ...]] = {
    "interval_calibration": tuple(f"{name}__correctly_specified" for name in law.AT_LIMIT),
    "narrow_past_limit": tuple(law.PAST_LIMIT),
    "inside_limit": tuple(law.AT_LIMIT),
    "label_supported": SUPPORTED,
    "names_width": tuple(law.PAST_LIMIT),
    "early_horizon": tuple(law.EARLY),
    "twin_ratio": (*law.REPORTED, *law.TWINS),
    "levels": tuple(law.AT_LIMIT),
}

STUDY = StudyRecord(
    name="the width of in-sample longitudinal regressions",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "in_sample_design_width_longitudinal",
    document="docs/technical-reference/method-evidence/in-sample-design-width-longitudinal.md",
    anchor="the-width-of-in-sample-longitudinal-regressions",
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
        "tests/studies/canonical_in_sample_design_width_longitudinal.py",
        "tests/studies/in_sample_design_width_longitudinal_properties.py",
        "tests/studies/_design_width_longitudinal_law.py",
        "tests/studies/_design_width_law.py",
        "tests/studies/canonical_ltmle.py",
        "tests/studies/fractional_glm.py",
        "src/cleverly/_design_width.py",
        "src/cleverly/longitudinal/_node_widths.py",
        "src/cleverly/longitudinal/estimator.py",
        "src/cleverly/longitudinal/sequential.py",
        "src/cleverly/longitudinal/hazard.py",
        "src/cleverly/longitudinal/hazard_backward.py",
        "src/cleverly/longitudinal/pooled_hazards.py",
        "src/cleverly/longitudinal/sdr.py",
        "src/cleverly/longitudinal/ipsi.py",
        "src/cleverly/longitudinal/gformula.py",
        "src/cleverly/longitudinal/baselines.py",
        "src/cleverly/longitudinal/msm.py",
        "src/cleverly/inference/influence.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.canonical_in_sample_design_width_longitudinal",
    properties_module="tests.studies.in_sample_design_width_longitudinal_properties",
    property_cells=PROPERTY_CELLS,
    calibration_efficiency_ratio=False,
    publication_policy="gated",
)

CONFIGURATION = {
    "construction": "in-sample longitudinal fits (n_folds=1), every other option at its default",
    "designs": {name: vars(design) for name, design in law.DESIGNS.items()},
    "log_weight_sd": law.LOG_WEIGHT_SD,
    "states": law.STATES,
    "outcome_learners": {
        "main": "unpenalized logistic or linear GLM",
        "products": "the same with every product of two columns",
        "quadratic": "the same with every square and product of two columns",
    },
    "treatment_learners": {
        "prior": "the observed share, where treatment is randomized",
        "logit": "unpenalized logistic GLM on the history, where it is not",
        "dose": "the observed share of each density bin",
    },
    "censoring_learner": "the observed share",
    "simultaneous_intervals": False,
}


# ---------------------------------------------------------------------------- primary


def primary_truth() -> dict[str, float]:
    """The exact truth of each primary estimand."""
    one, zero = law.levels(law.AT_LIMIT[PRIMARY_SCENARIO])
    return dict(zip(PRIMARY_ESTIMANDS, (one - zero, one, zero), strict=True))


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
    return regimen_rows(
        STUDY,
        result,
        truth,
        regimen_initials(result, PRIMARY_LEVELS, (PRIMARY_CONTRAST,)),
        PRIMARY_ESTIMANDS,
        scenario,
        replicate,
        n=PRIMARY_N,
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

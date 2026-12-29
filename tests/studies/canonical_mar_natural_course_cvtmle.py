"""Registered evidence for stacked CV-TMLE of the MAR natural-course mean."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from cleverly import (
    CausalStudy,
    CrossFitting,
    Inference,
    ModelSpec,
    NaturalCourseMean,
    PointTreatment,
    Runtime,
    Targeting,
    TMLEMethod,
)
from tests import discrete_law_mar as mar
from tests.parallel import STUDY_JOBS
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed
from tests.studies.missing_outcome_study_helpers import (
    FailTreatment,
    efficiency_sd,
    sample_discrete,
)
from tests.studies.point_study_helpers import natural_course_initial_estimate, primary_rows

PRIMARY_REPLICATES = 800
PRIMARY_N = 2_000
SEED = 20261109
SCENARIO = "binary_mar_natural_course_flexible"
ESTIMANDS = ("ey_obs",)
NUISANCE_BOUND = 0.01
TRUTH = float(mar.functional(mar.PROBS, "ey_obs"))
EFFICIENCY_SD = efficiency_sd(mar.PROBS, "ey_obs")
TMLE_VERSION = "2.1.1"
TMLE_SOURCE_SHA256 = "5e1fccaea7bf923456b8197d3eca5314db074dcbec8ca0510a15cb837883b133"
R_BASE_IMAGE = (
    "rocker/r-ver:4.5.2@sha256:fd4ccdd3a4a6f7ef805e2daeee2a0fe3bf126bc231f36351223baecf5a595a4c"
)


STUDY = StudyRecord(
    name="stacked missing-outcome natural-course CV-TMLE",
    slug="stacked-mar-natural-course-cvtmle",
    artifacts=ROOT / "tests" / "canonical" / "tmle_mar_natural_course_cvtmle",
    document=(
        "docs/technical-reference/method-evidence/stacked-missing-outcome-natural-course-cvtmle.md"
    ),
    anchor="stacked-missing-outcome-natural-course-cv-tmle",
    scenarios={SCENARIO: ESTIMANDS},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=20261110,
    margins=Margins(),
    implementation="cleverly-stacked-mar-natural-course-cvtmle",
    modules=(
        "tests/studies/canonical_mar_natural_course_cvtmle.py",
        "tests/studies/mar_natural_course_cvtmle_properties.py",
        "tests/studies/missing_outcome_study_helpers.py",
        "tests/studies/point_study_helpers.py",
        "tests/conftest.py",
        "tests/discrete_law_mar.py",
        "tests/studies/evidence/comparison.py",
        "tests/studies/evidence/inference.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.canonical_mar_natural_course_cvtmle",
    properties_module="tests.studies.mar_natural_course_cvtmle_properties",
    property_cells={
        "double_robustness": ("outcome_correct", "response_correct", "both_wrong"),
        "interval_calibration": (
            "ey_obs__flexible_learning",
            "ey_obs__shrunken_se_control",
        ),
        "crossfit_overfitting": (
            "stacked_mar_natural_course_cvtmle",
            "in_sample_control",
        ),
    },
    # The flexible learned-nuisance row does not claim efficiency-bound attainment.
    efficiency_bounds={"ey_obs": EFFICIENCY_SD},
    calibration_efficiency_ratio=False,
    reference="tmle-r-population-mean",
    failure_bound={
        "cleverly-stacked-mar-natural-course-cvtmle": 0.01,
        "tmle-r-population-mean": 0.01,
    },
    comparison="matching implementation",
)

REFERENCE_METADATA = {
    "tmle_version": TMLE_VERSION,
    "tmle_source_sha256": TMLE_SOURCE_SHA256,
    "r_base_image": R_BASE_IMAGE,
    "reference_inference": (
        "native R tmle centered sample variance and bounded binary-outcome interval"
    ),
}

CONFIGURATION = {
    "construction": "one-repeat stacked MAR natural-course CV-TMLE",
    "source": (
        "Díaz, Carone, and van der Laan (2016), Section 2, equations 1-5; Levy (2018), Section 3.1"
    ),
    "cross_fit": True,
    "n_folds": 10,
    "repeats": 1,
    "stratify_folds": "none",
    "targeting_scheme": "pooled",
    "fold_evaluation": False,
    "split_plan": None,
    "fluctuation": "logistic",
    "targeting": "iterative",
    "target_weights": False,
    "simultaneous_intervals": False,
    "missingness_bound": NUISANCE_BOUND,
    "treatment_mechanism": "deliberately unavailable and asserted unused",
    "primary_nuisance_predictions": (
        "separate depth-five classification trees with minimum leaf size 25 for the "
        "outcome regression and response mechanism"
    ),
    "comparator_search": (
        "Used R tmle 2.1.1 through its population-mean path with the same stitched "
        "out-of-fold outcome and response predictions and one pooled fluctuation. Its native "
        "var(IC)/n uses a centered n-1 sample variance, while this estimator uses the "
        "uncentered mean(IC^2)/n; rejected "
        "tmle3 at ed72f8a because its "
        "generic treatment-specific outcome fit can use the Delta = 0 pseudo-outcomes when "
        "it predicts under Delta = 1, while this estimator fits that regression on "
        "respondents only; rejected zEpid 0.9.1 because its cross-fit TMLE targets inside "
        "each fold rather than with one pooled fluctuation; rejected Newey and Robins (2018) "
        "because their construction fits the outcome and inverse response regressions on "
        "distinct subsamples, which is a different estimator."
    ),
}


def flexible_outcome_learner() -> DecisionTreeClassifier:
    """The predeclared data-adaptive outcome learner."""
    return DecisionTreeClassifier(max_depth=5, min_samples_leaf=25, random_state=0)


def flexible_response_learner() -> DecisionTreeClassifier:
    """The separately fitted, predeclared data-adaptive response learner."""
    return DecisionTreeClassifier(max_depth=5, min_samples_leaf=25, random_state=1)


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    if scenario != SCENARIO:
        raise KeyError(scenario)
    return sample_discrete(mar.PROBS, n, seed), {"ey_obs": TRUTH}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def method(
    *,
    outcome_learner: Any,
    missingness_learner: Any,
    cross_fit: bool = True,
) -> TMLEMethod:
    """Build the exact public method declaration of the natural-course contract for every arm.

    ``docs/technical-reference/cv-tmle.md`` ("Missing-outcome natural-course mean") states the
    contract.
    """
    return TMLEMethod(
        models=ModelSpec(
            outcome_learner=outcome_learner,
            treatment_learner=FailTreatment(),
            missingness_learner=missingness_learner,
        ),
        cross_fitting=CrossFitting(
            enabled=cross_fit,
            n_folds=10,
            repeats=1,
            stratify_by="none" if cross_fit else "treatment",
            targeting_scheme="pooled",
            fold_evaluation=False,
            split_plan=None,
        ),
        targeting=Targeting(
            fluctuation="logistic",
            algorithm="iterative",
            nuisance_bound=NUISANCE_BOUND,
            target_weights=False,
            max_iter=100,
            tol=1e-10,
            # R tmle clips at a fixed 0.9995, so this comparison covers that pair and not "auto".
            submodel_alpha=0.9995,
        ),
        inference=Inference(simultaneous=False),
        runtime=Runtime(random_state=0, n_jobs=1),
    )


def fit_cleverly(
    frame: pd.DataFrame,
    *,
    outcome_learner: Any | None = None,
    missingness_learner: Any | None = None,
    cross_fit: bool = True,
    adjustment: tuple[str, ...] = ("W",),
) -> Any:
    configured = method(
        outcome_learner=flexible_outcome_learner() if outcome_learner is None else outcome_learner,
        missingness_learner=flexible_response_learner()
        if missingness_learner is None
        else missingness_learner,
        cross_fit=cross_fit,
    )
    return CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=adjustment,
            missingness="Delta",
        ),
    ).estimate(NaturalCourseMean(), method=configured)


def cleverly_rows(
    frame: pd.DataFrame,
    truth: Mapping[str, float],
    scenario: str,
    replicate: int,
    result: Any | None = None,
) -> list[dict[str, Any]]:
    result = fit_cleverly(frame) if result is None else result
    return primary_rows(
        result=result,
        truth=truth,
        implementation=STUDY.implementation,
        scenario=scenario,
        replicate=replicate,
        estimands=ESTIMANDS,
        initials={"ey_obs": natural_course_initial_estimate(result)},
    )


def reference_sample(
    frame: pd.DataFrame,
    result: Any,
    *,
    scenario: str,
    replicate: int,
) -> pd.DataFrame:
    """Serialize the exact stitched predictions that the R population-mean path targets."""
    missingness = result.nuisance.missingness_at_realised_arm(result.data.treatment)
    if missingness is None:  # pragma: no cover - the registered fit declares Delta
        raise AssertionError("the reference payload needs fitted response predictions")
    outcome = result.nuisance.scaler.unscale_levels(result.nuisance.outcome.observed)
    sample = frame.copy()
    sample["qn"] = np.asarray(outcome, dtype=float)
    sample["pin"] = np.asarray(missingness, dtype=float)
    sample["fold"] = np.asarray(result.nuisance.folds.assignment, dtype=int)
    sample.insert(0, "replicate", replicate)
    sample.insert(0, "scenario", scenario)
    return sample


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, replicate, n = key
    return draw_scenario(scenario, n, replicate)


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    scenario, replicate, _ = key
    frame, truth = drawn
    result = fit_cleverly(frame)
    sample = reference_sample(frame, result, scenario=scenario, replicate=replicate)
    truth_rows = [
        {"scenario": scenario, "replicate": replicate, "estimand": name, "truth": value}
        for name, value in truth.items()
    ]
    return sample, truth_rows, cleverly_rows(frame, truth, scenario, replicate, result=result)


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    # Dependent: the reference reads the subject fit's stitched predictions and its folds.
    outcomes = replication.fit_primary(
        [(SCENARIO, replicate, n) for replicate in range(replicates)],
        _replicate,
        draw=_draw,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    samples = pd.concat([sample for sample, _, _ in outcomes.kept], ignore_index=True)
    truth_rows = pd.DataFrame([row for _, rows, _ in outcomes.kept for row in rows])
    estimates = pd.DataFrame([row for _, _, rows in outcomes.kept for row in rows])
    return replication.result(
        outcomes, estimates.loc[:, list(REPLICATE_COLUMNS)], samples=samples, truths=truth_rows
    )

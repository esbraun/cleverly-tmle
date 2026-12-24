"""Registered evidence for LTMLE on declared known node mechanisms.

The subject is ``LTMLE`` on a two-node SMART whose treatment and censoring factors the data
declares (``treatment_probabilities=`` and ``censoring_probabilities=``), so no mechanism
learner runs.  With every factor known the ICE-TMLE remainder is zero and the curve is
``D*(Qbar_inf, g0)`` (van der Laan and Gruber 2012, Theorem 2 and Section 4).  The law is the
SMART law of :mod:`tests.studies.known_mechanism_law`.

**The comparator** is R ``ltmle`` 1.3-0 with the declared factors as a numeric ``gform``,
``variance.method = "ic"`` and ``gbounds = c(1e-8, 1)``, through
``tests/canonical/known_node_mechanisms/run_study.R``.  The runner refuses a fit where a
cumulative bound binds.  Both sides fit the follower-stratified quasibinomial regressions of
the scenario's ``Qform``.

**The scenarios.**  ``smart_q_correct`` regresses ``Y`` on ``L0 + L1`` and ``L1`` on
``L0``, which is saturated for this law within each plan.  ``smart_q_wrong`` regresses ``Y``
on ``L0`` and ``L1`` on an intercept.  Each reports the means of ``always`` and ``never``
and their contrast.  The two scenarios read the same samples.

**The targeting witness.**  At ``smart_q_wrong`` each implementation's mean
``|estimate - initial|`` of the contrast must clear :data:`TARGETING_WITNESS_FLOOR`.  The
wrong regressions omit ``L1``, and a 20-replicate smoke run moved the contrast by about
0.003 on average, so the floor is 0.001.

**Rejected candidates.**  The plan named an ``ltmleMSM`` pairing with a three-dimensional
``gform``.  It was dropped: the ``msm`` case of
``test_declared_factors_equal_learners_that_return_them`` makes a known working-model fit
equal to a fit whose learners return the declared factors, which reduces it to the shipped
MSM evidence.

Publication policy is ``reporting``, with the red-cell route of
:mod:`tests.studies.canonical_known_mechanism` (owner ``X15-known-mechanism``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from cleverly.longitudinal import LTMLE
from tests.parallel import STUDY_JOBS
from tests.studies import known_mechanism_law as law
from tests.studies.canonical_ltmle import (
    LTMLE_SOURCE_COMMIT,
    LTMLE_TARBALL_SHA256,
    LTMLE_VERSION,
    R_BASE_IMAGE,
    regimen_initials,
    regimen_rows,
)
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed
from tests.studies.fractional_glm import QuasiBinomialGLM

PRIMARY_REPLICATES = 1_000
PRIMARY_N = 2_000
SEED = 20261152
RESAMPLING_SEED = 2026115201
IMPLEMENTATION = "cleverly-known-node-mechanisms"
REFERENCE = "ltmle-known-gform"
G_BOUNDS = (1e-8, 1.0)
PLANS: dict[str, tuple[int, int]] = {"always": (1, 1), "never": (0, 0)}
REGIMEN_REFERENCE = "never"
MEAN_NAMES = tuple(f"ey_regimen[{label}]" for label in PLANS)
CONTRAST_NAMES = ("ate_regimen[always vs never]",)
#: The floor of each implementation's mean ``|estimate - initial|`` of the contrast at
#: ``smart_q_wrong``.  A 20-replicate smoke run gave about 0.003.
TARGETING_WITNESS_FLOOR = 0.001
ESTIMANDS = (*MEAN_NAMES, *CONTRAST_NAMES)
Q_CORRECT = "smart_q_correct"
Q_WRONG = "smart_q_wrong"
SCENARIOS = (Q_CORRECT, Q_WRONG)
COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["L0"],
    "time_varying": [[], ["L1"]],
    "censoring": ["C1", "C2"],
}
#: The declared factors, by column.
TREATMENT = {"A1": {0.0: "g1_0", 1.0: "g1_1"}, "A2": {0.0: "g2_0", 1.0: "g2_1"}}
CENSORING = {"C1": "r1", "C2": "r2"}

PROPERTY_CELLS: dict[str, tuple[str, ...]] = {
    "known_mechanism_accuracy": (
        "ate_regimen__ltmle_known__q_wrong",
        "ate_regimen__ltmle_known_treatment__censoring_estimated",
    ),
}

STUDY = StudyRecord(
    name="LTMLE on declared known node mechanisms",
    slug="known-node-mechanisms",
    artifacts=ROOT / "tests" / "canonical" / "known_node_mechanisms",
    document="docs/technical-reference/method-evidence/known-node-mechanisms-ltmle.md",
    anchor="ltmle-on-declared-known-node-mechanisms",
    scenarios=dict.fromkeys(SCENARIOS, ESTIMANDS),
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    scenario_seed_owners={Q_WRONG: Q_CORRECT},
    margins=Margins(),
    implementation=IMPLEMENTATION,
    reference=REFERENCE,
    failure_bound={IMPLEMENTATION: 0.01, REFERENCE: 0.01},
    comparison="matching implementation",
    modules=(
        "tests/studies/canonical_known_node_mechanisms.py",
        "tests/studies/known_node_mechanisms_properties.py",
        "tests/studies/known_mechanism_law.py",
        "tests/studies/canonical_ltmle.py",
        "tests/studies/fractional_glm.py",
        "tests/studies/evidence/comparison.py",
        "tests/studies/evidence/inference.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
        "tests/canonical/ltmle/Dockerfile",
        "tests/canonical/known_node_mechanisms/run_study.R",
        "tests/canonical/study_harness.R",
    ),
    runner_module="tests.studies.canonical_known_node_mechanisms",
    properties_module="tests.studies.known_node_mechanisms_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="reporting",
)

REFERENCE_METADATA = {
    "ltmle_version": LTMLE_VERSION,
    "ltmle_source_commit": LTMLE_SOURCE_COMMIT,
    "ltmle_tarball_sha256": LTMLE_TARBALL_SHA256,
    "r_base_image": R_BASE_IMAGE,
    "reference_construction": (
        "ltmle(gform = <n x 4 declared factors>, Qform = <the scenario's>, stratify = TRUE, "
        "variance.method = 'ic', gbounds = c(1e-8, 1), SL.library = 'glm')"
    ),
    "rejected_candidates": (
        "ltmleMSM pairing with a 3-D gform: the msm case of the unit test makes the known fit "
        "equal to learners that return the declared factors"
    ),
    "targeting_witness_floor": TARGETING_WITNESS_FLOOR,
}

CONFIGURATION = {
    "construction": "ordinary LTMLE dividing by the declared node factors",
    "cross_fit": False,
    "simultaneous_intervals": False,
    "g_bounds": list(G_BOUNDS),
    "treatment_mechanism": "known at both nodes (declared by column)",
    "censoring_mechanism": "known at both nodes (declared by column)",
    "plans": {label: list(plan) for label, plan in PLANS.items()},
    "q_formulas": {
        Q_CORRECT: ["Q.kplus1 ~ L0", "Q.kplus1 ~ L0 + L1"],
        Q_WRONG: ["Q.kplus1 ~ 1", "Q.kplus1 ~ L0"],
    },
}


class ColumnQuasiBinomial(BaseEstimator):
    """:class:`QuasiBinomialGLM` on the first ``keep`` columns of each node's design.

    A node's outcome design is ``[L0]`` at node one and ``[L0, L1]`` at node two
    (:meth:`~cleverly.longitudinal.LongitudinalData.covariate_history`), so keeping one fewer
    column than the design has drops the latest covariate.
    """

    #: A fixed finite-dimensional fit, or cell means on a discrete design (X129).
    cleverly_learner_family = "donsker"

    def cleverly_design_columns(self, columns: int) -> int:
        """The columns kept."""
        return columns - int(self.drop_last)

    def __init__(self, drop_last: bool = False) -> None:
        self.drop_last = drop_last

    def _select(self, design: Any) -> np.ndarray:
        values = np.asarray(design, dtype=float)
        return values[:, :-1] if self.drop_last else values

    def fit(self, design: Any, target: Any, sample_weight: Any = None) -> ColumnQuasiBinomial:
        selected = self._select(design)
        if selected.shape[1] == 0:
            selected = np.zeros((selected.shape[0], 0))
        self.model_ = QuasiBinomialGLM().fit(selected, target, sample_weight=sample_weight)
        return self

    def predict(self, design: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(self._select(design)), dtype=float)


def fit_cleverly(
    frame: pd.DataFrame,
    *,
    outcome: str = "wrong",
    censoring: str = "known",
    treatment_learner: Any = None,
    censoring_learner: Any = None,
) -> Any:
    """Fit this study's LTMLE on one sample.

    ``censoring="known"`` declares the retention probabilities; ``"estimated"`` fits
    ``censoring_learner`` instead.
    """
    learner = ColumnQuasiBinomial(drop_last=outcome == "wrong")
    declared: dict[str, Any] = {"treatment_probabilities": TREATMENT}
    if censoring == "known":
        declared["censoring_probabilities"] = CENSORING
    return LTMLE(
        {label: tuple(plan) for label, plan in PLANS.items()},
        reference=REGIMEN_REFERENCE,
        outcome_learner=learner,
        pseudo_learner=learner,
        treatment_learner=treatment_learner,
        censoring_learner=censoring_learner,
        n_folds=1,
        g_bounds=G_BOUNDS,
        simultaneous=False,
        max_iter=100,
        tol=1e-10,
        random_state=0,
    ).fit(frame, **COLUMNS, **declared)


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    if scenario not in SCENARIOS:
        raise KeyError(scenario)
    return law.smart_sample(n, seed), truth()


def truth() -> dict[str, float]:
    """Every reported parameter, by exact enumeration."""
    means = law.smart_truth(PLANS)
    out = {f"ey_regimen[{label}]": value for label, value in means.items()}
    out["ate_regimen[always vs never]"] = means["always"] - means["never"]
    return out


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def cleverly_rows(
    frame: pd.DataFrame, reference_truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    result = fit_cleverly(frame, outcome="correct" if scenario == Q_CORRECT else "wrong")
    return regimen_rows(
        STUDY,
        result,
        reference_truth,
        regimen_initials(result, PLANS, CONTRAST_NAMES),
        ESTIMANDS,
        scenario,
        replicate,
        n=len(frame),
    )


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, replicate, n = key
    return draw_scenario(scenario, n, replicate)


def _reference_input(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    """The replicate's sample and truth rows, which need no fit, and no subject rows."""
    scenario, replicate, _ = key
    frame, reference_truth = drawn
    sample = frame.copy()
    sample.insert(0, "row", np.arange(len(sample)))
    sample.insert(0, "replicate", replicate)
    sample.insert(0, "scenario", scenario)
    truths = [
        {"scenario": scenario, "replicate": replicate, "estimand": name, "truth": value}
        for name, value in reference_truth.items()
    ]
    return sample, truths, []


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    scenario, replicate, _ = key
    frame, reference_truth = drawn
    sample, truths, _ = _reference_input(key, drawn)
    return sample, truths, cleverly_rows(frame, reference_truth, scenario, replicate)


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    outcomes = replication.fit_primary(
        [(scenario, replicate, n) for scenario in SCENARIOS for replicate in range(replicates)],
        _replicate,
        draw=_draw,
        reference_input=_reference_input,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    samples = pd.concat([sample for sample, _, _ in outcomes.kept], ignore_index=True)
    truths = pd.DataFrame([row for _, rows, _ in outcomes.kept for row in rows])
    estimates = pd.DataFrame([row for _, _, rows in outcomes.kept for row in rows])
    return replication.result(
        outcomes,
        estimates.loc[:, list(REPLICATE_COLUMNS)],
        samples=samples,
        truths=truths,
    )


def plan_names() -> Sequence[str]:
    """The plan labels, in report order."""
    return tuple(PLANS)


def targeting_displacement(rows: pd.DataFrame) -> dict[str, float]:
    """Mean ``|estimate - initial_estimate|`` of the contrast at ``smart_q_wrong``.

    The nonzero-targeting witness of ``docs/development/method-benchmarking.md``: each value
    must clear :data:`TARGETING_WITNESS_FLOOR`.
    """
    selected = rows.loc[(rows["scenario"] == Q_WRONG) & (rows["estimand"] == CONTRAST_NAMES[0])]
    return {
        str(name): float(np.mean(np.abs(group["estimate"] - group["initial_estimate"])))
        for name, group in selected.groupby("implementation")
    }

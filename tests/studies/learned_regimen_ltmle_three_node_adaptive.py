r"""Registered evidence for the learned three-node regimen of ``LTMLE`` with adaptive nuisances.

X11 (b2)(1), the adaptive arm of ``learned-regimen-ltmle-three-node``. The subject and the law are
that study's (:mod:`tests.studies._learned_regimen_k3_law`): ``LTMLE(LearnedRegimen(),
n_folds=10)`` on a censored three-node panel at n = 3,200, reporting the stacked value
``ey_regimen[learned regimen]`` of the fit's own fold rule sequences. Here every nuisance is
learned by a data-adaptive sieve whose basis grows with the fitting rows: the node-3 outcome, the
treatment and the censoring models by :class:`~tests.studies._learned_regimen_k3_law.SieveLogistic`,
the node-1 and node-2 regressions by
:class:`~tests.studies._learned_regimen_k3_law.SieveRegression`. The parent study's learners are
correct parametric models of ``g`` and ``c``, on which its coverage rests (JCI Cor 3); this study
measures the regime where ``g`` and ``c`` are estimated at a nonparametric rate instead. Each row
reports the fit's own error in the product of ``g`` and ``c`` at each node
(:func:`~tests.studies._learned_regimen_k3_law.weight_errors`), as information.

``adaptive_three_node``
    The primary scenario: one adaptive fit per replication. The primary gate reads the bias leg,
    the coverage floor and the SE sanity band.
``interval_calibration``
    ``adaptive_three_node``, with the SE x 0.8 and noise controls.

The parent study's results do not move: this is a study of its own, so its verdicts stand. The
plan ``rows/X11/plan-b2.md`` (section 5b) in the plans repository declares every quantity here
before any run.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _learned_regimen_k3_law as law
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

#: The cell's learners (:data:`~tests.studies._learned_regimen_k3_law.ADAPTIVE`).
LEARNER = "adaptive"
#: The primary replications of the adaptive fit, sized on the pilot
#: (``test_learned_regimen_three_node_adaptive_design``).
PRIMARY_REPLICATES = 1_200
PRIMARY_N = law.DECLARED_N
#: The record seeds: the first pair from 20272001 on, in steps of two, whose declared sample seeds
#: are no other X11 study's (``test_the_first_seed_candidates_were_refused``).
SEED = 20272021
RESAMPLING_SEED = 20272022
PRIMARY_SCENARIO = "adaptive_three_node"
SCENARIOS = {PRIMARY_SCENARIO: (law.ESTIMAND,)}

#: The positive arm's cell suffix.
POSITIVE = "adaptive"

#: The calibration label: the adaptive fit.
CALIBRATION_LABELS = (PRIMARY_SCENARIO,)

#: The parent study's bound (the law's, at the optimal rule sequence). It sizes the noise control
#: only, at one unit, and no verdict reads an efficiency ratio.
EFFICIENCY_BOUNDS = {PRIMARY_SCENARIO: 1.015554}

PROPERTY_CELLS = {
    "interval_calibration": tuple(
        f"{PRIMARY_SCENARIO}__{kind}" for kind in (POSITIVE, "shrunken_se_control", "noise_control")
    ),
}

#: The columns of every row beside the shared schema: the parent's harness columns and the
#: nuisance error of each node.
HARNESS_COLUMNS = (*law.HARNESS_COLUMNS, *law.WEIGHT_ERROR_COLUMNS)

#: The support row this study joins, declared before any run.
#:
#: ``learned``: row ``G47.three_node``, whose key the parent study's fits and these share. This
#: study is added to its evidence, and its cell to its cells, if, and only if, these verdicts pass
#: as declared: the primary performance tests (bias leg, coverage floor, SE sanity) and the
#: ``interval_calibration`` verdicts, the positive and both controls. A red cell is diagnosed before
#: any route is chosen. With no defect found it is published red under ``reporting`` with an owner
#: row, and G47.three_node is narrowed: its limits then say that coverage was measured only with
#: correct parametric treatment and censoring models and fails with the adaptive sieve, and ``wald``
#: is withdrawn from the row (a row may not key on a learner).
SUPPORT_ROWS = {
    "learned": {
        "row": "G47.three_node",
        "regimens": ("learned",),
        "splitting": ("cross_fitted",),
        "missing": ("censoring",),
        "kinds": ("point", "wald"),
    },
}

#: The truth-harness artifact: one row per primary replication.
HARNESS_ARTIFACT = "harness.csv.gz"

STUDY = StudyRecord(
    name="Learned three-node regimens with adaptive nuisances",
    slug="learned-regimen-ltmle-three-node-adaptive",
    artifacts=ROOT / "tests" / "canonical" / "learned_regimen_ltmle_three_node_adaptive",
    document=(
        "docs/technical-reference/method-evidence/learned-regimen-ltmle-three-node-adaptive.md"
    ),
    anchor="learned-three-node-regimens-with-adaptive-nuisances",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-learned-regimen-ltmle-three-node-adaptive",
    reference=None,
    failure_bound={"cleverly-learned-regimen-ltmle-three-node-adaptive": 0.01},
    modules=(
        "tests/studies/learned_regimen_ltmle_three_node_adaptive.py",
        "tests/studies/learned_regimen_ltmle_three_node_adaptive_properties.py",
        "tests/studies/_learned_regimen_k3_law.py",
        "tests/studies/_learned_regimen_k.py",
        "tests/studies/_learned_regimen_law.py",
        "tests/studies/_learned_rule_law.py",
        "src/cleverly/longitudinal/estimator.py",
        "src/cleverly/longitudinal/learned.py",
        "src/cleverly/longitudinal/sequential.py",
        "src/cleverly/longitudinal/regimen.py",
        "src/cleverly/interventions/base.py",
        "src/cleverly/_support.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.learned_regimen_ltmle_three_node_adaptive",
    properties_module="tests.studies.learned_regimen_ltmle_three_node_adaptive_properties",
    property_cells=PROPERTY_CELLS,
    efficiency_bounds=EFFICIENCY_BOUNDS,
    calibration_efficiency_ratio=False,
    publication_policy="gated",
    extra_artifacts=(HARNESS_ARTIFACT,),
    truth_varies_by_replicate=True,
)

CONFIGURATION = {
    "fit": (
        "LTMLE(LearnedRegimen(), n_folds=10, random_state=<fold seed>, outcome_learner="
        "SieveLogistic(), pseudo_learner=SieveRegression(), treatment_learner=SieveLogistic(), "
        "censoring_learner=SieveLogistic()).fit(panel) at n = 3200; every other setting the "
        "constructor's default; repeats=1"
    ),
    "rule": (
        "per training fold, backward plug-in Q-learning stratified by the arm prefix, as in "
        "learned-regimen-ltmle-three-node; a tie to arm 0"
    ),
    "learners": {
        "sieve": (
            "each continuous column (W1) a cubic regression spline in the truncated-power basis "
            "with floor(m ** 0.2) interior knots at the quantiles of the m fitting rows; columns "
            "standardized"
        ),
        "node_3_treatment_censoring": (
            "SieveLogistic: the spline, each binary column and each product of two binary "
            "columns, logistic with C = 1e3; a one-class fit predicts its share"
        ),
        "nodes_1_2": (
            "SieveRegression: the spline crossed with every product of the binary columns (a "
            "spline per cell of the binary history), ridge with alpha = 1e-3"
        ),
    },
    "law": "learned-regimen-ltmle-three-node's (three_node)",
    "cells": {
        "adaptive": "the primary (adaptive_three_node), interval_calibration adaptive_three_node",
    },
    "variance": "sum_i (Z_i - psi)^2 / (n (n - 1)) of the stacked curve centred at the estimate",
    "truth": (
        "per replication: refit each fold's backward Q-learning on the fit's training rows with "
        "the same sieves, require all three rules to equal the stored fold rules on every row "
        "(rule L4), and integrate each fold's sequence as learned-regimen-ltmle-three-node does"
    ),
    "exactness": (
        "the harness rebuilds the stacked curve from the stored node steps and requires its "
        "variance to equal the reported one within a relative 1e-8"
    ),
    "nuisance_error": (
        "weight_log_rmse_k: the root mean square over the rows that followed their fold's rules "
        "and stayed observed through node k of log(fitted / true) probability of doing so"
    ),
    "oracle_se": "sqrt(sum_v n_v Var D*(d_v)) / n at the fold rule sequences; descriptive",
    "fold_seed": (
        "stream_seed(record, 'fold_partition', 'primary', 'adaptive_three_node', replicate)"
    ),
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed; the truth depends on the fit, so none here."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    return law.draw(n, seed), {}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario``, from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def _primary(
    record: StudyRecord, key: tuple[str, int, int], frame: pd.DataFrame
) -> list[dict[str, Any]]:
    scenario, replicate, n = key
    fold_seed = stream_seed(record, "fold_partition", "primary", scenario, replicate)
    fitted = law.measured(frame, LEARNER, fold_seed)
    estimate = fitted.estimate
    std_error, low, high = reported_inference(estimate)
    truth = fitted.truth.truth
    return [
        {
            "implementation": record.implementation,
            "scenario": scenario,
            "replicate": replicate,
            "n": n,
            "estimand": law.ESTIMAND,
            "truth": truth,
            "estimate": float(estimate.psi),
            "inference_estimate": float(estimate.psi),
            "std_error": std_error,
            "ci_lower": low,
            "ci_upper": high,
            "inference_scale": "identity",
            "covered": int(low <= truth <= high),
            "initial_estimate": law.untargeted_estimate(fitted.result),
            **law.harness_columns(fitted),
            **law.weight_errors(fitted.result, frame),
        }
    ]


def _sample(record: StudyRecord, key: tuple[str, int, int]) -> pd.DataFrame:
    scenario, replicate, size = key
    return law.draw(size, replicate_seed(record, scenario, replicate))


def draw_and_fit(
    *, replicates: int, n: int, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY
) -> replication.PhaseResult:
    """Draw and fit every primary replication of ``record``.

    ``record`` is the declared one, or the throwaway record of a smoke run (rule L9).
    """
    outcomes = replication.fit_primary(
        [
            (scenario, replicate, n)
            for scenario in record.scenarios
            for replicate in range(replicates)
        ],
        partial(_primary, record),
        draw=partial(_sample, record),
        rows_at=None,
        n_jobs=n_jobs,
        implementation=record.implementation,
        seed_of=lambda key: replicate_seed(record, key[0], key[1]),
        cell_of=lambda key: key[0],
    )
    rows = pd.DataFrame([row for fitted in outcomes.kept for row in fitted])
    return replication.result(outcomes, rows.loc[:, [*REPLICATE_COLUMNS, *HARNESS_COLUMNS]])


def extra_artifacts(rows: pd.DataFrame) -> dict[str, Any]:
    """The harness columns of every primary replication."""
    columns = ["scenario", "replicate", "truth", *HARNESS_COLUMNS]
    return {
        HARNESS_ARTIFACT: rows.loc[:, columns].sort_values(
            ["scenario", "replicate"], ignore_index=True
        )
    }

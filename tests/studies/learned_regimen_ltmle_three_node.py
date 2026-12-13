r"""Registered evidence for the learned regimen of ``LTMLE`` at three nodes (X11 (b2)(1)).

The subject is ``LTMLE(LearnedRegimen(), n_folds=10, random_state=<fold seed>)`` with the
study's learners and every other setting at the constructor's default, on a censored three-node
panel with a binary treatment at each node and an end-of-study binary outcome. Each training
fold ``v`` learns the rule sequence :math:`d_{nv}` by backward plug-in Q-learning stratified by
the arm prefix, each validation row is evaluated under its own fold's sequence, and the fit
reports the stacked value ``ey_regimen[learned regimen]``, whose target is the data-adaptive
:math:`\tilde\psi_{0n} = \sum_v (n_v / n) \Psi_{d_{nv}}(P_0)`. The variance is the stacked curve
centred at the pooled estimate.

The study has one law (:mod:`tests.studies._learned_regimen_k3_law`). Every cell is at
n = 3,200, the smallest multiple of 400 at or above 2,000 at which some fold leaves a last-node
stratum with fewer than 150 training rows with probability at most 0.01. The truth of a row is
the value of the fit's own fold rule sequences, by refit (rule L4) and integration, so the record
declares ``truth_varies_by_replicate``. The design readings of each cell's limit (treated share,
near-tie mass, limit agreement, plug-in bias) are pinned by
``test_learned_regimen_three_node_design``.

The node-3 learner is a correct model of each stratum ``(A1, A2, A3)`` in the Q-learning. The
estimator's own outcome regressions pool the followers' strata with no treatment column, so
there the learners are approximations. The treatment and censoring models are correct in every
cell, and coverage rests on them (JCI Cor 3: the curve omits ``D_g`` and is conservative).

``three_node``
    The primary scenario: the ``declared`` learners, one fit per replication. The primary gate
    reads the bias leg, the coverage floor and the SE sanity band.
``interval_calibration``
    ``three_node``, the declared fit, with the SE x 0.8 and noise controls.
``conservative_coverage``
    ``squared_w1_three_node``: the learner of nodes 1 and 2 squares ``W1`` before the cubic
    basis, with the treatment and censoring models correct. Its limit learns its node-1 rule
    through ``W2`` with a margin. The targeted value is held to the bias leg and a coverage floor
    of 0.92, with no SE-ratio gate; the control is the same estimate with its SE x 0.8.
``targeting_necessity``
    Two labels: the targeted value against the untargeted plug-in, the mean of the estimator's
    stitched node-1 initial values. ``squared_w1_three_node``: the Q-learning plug-in's limit
    bias is 3.5 units at n = 3,200; ``three_node``: the declared learners, whose plug-in bias is
    a finite-sample bias with a limit of about 0.
``fold_locality``
    The declared learners on one sample and fold seed twice: the fit (``fold_local``) against the
    same fit with each fold's rules learned on its validation rows (``validation_rows``). The
    control's optimism must be resolved.

The plan ``rows/X11/plan-b2.md`` (section 5) in the plans repository declares every quantity here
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

#: The primary replications of the ``declared`` fit, sized on the pilot
#: (``test_learned_regimen_three_node_design``).
PRIMARY_REPLICATES = 1_200
PRIMARY_N = law.DECLARED_N
#: The record seeds: the first pair from 20271971 on, in steps of two, whose declared sample seeds
#: are no other X11 study's (``test_the_first_seed_candidates_were_refused``).
SEED = 20271989
RESAMPLING_SEED = 20271990
PRIMARY_SCENARIO = law.LAW
SCENARIOS = {PRIMARY_SCENARIO: (law.ESTIMAND,)}

#: The positive arm's cell suffix.
POSITIVE = "declared"

#: The calibration label: the declared fit.
CALIBRATION_LABELS = (law.LAW,)

#: The SD of ``sqrt(n)`` times the estimate at the optimal rule sequence, by integration
#: (:func:`~tests.studies._learned_regimen_k3_law.optimal_readings`). It sizes the noise control
#: only, at one unit, and no verdict reads an efficiency ratio.
EFFICIENCY_BOUNDS = {law.LAW: 1.015554}

#: The misspecified learner of nodes 1 and 2: ``W1`` squared before the cubic basis.
COVERAGE_FAMILY = "conservative_coverage"
COVERAGE_LABEL = "squared_w1_three_node"
COVERAGE_CONTROL = "shrunken_coverage_control"
COVERAGE_SHRINK = 0.80

NECESSITY_FAMILY = "targeting_necessity"
NECESSITY_LABELS = (COVERAGE_LABEL, law.LAW)
NECESSITY_ARMS = ("targeted", "untargeted")

LOCALITY_FAMILY = "fold_locality"
LOCALITY_LABEL = law.LAW
LOCALITY_ARMS = ("fold_local", "validation_rows")

#: Each label's learner of nodes 1 and 2 (:data:`~tests.studies._learned_regimen_k3_law.PSEUDO_LEARNERS`).
LEARNERS = {law.LAW: "declared", COVERAGE_LABEL: "squared_w1"}

PROPERTY_CELLS = {
    "interval_calibration": tuple(
        f"{law.LAW}__{kind}" for kind in (POSITIVE, "shrunken_se_control", "noise_control")
    ),
    COVERAGE_FAMILY: tuple(f"{COVERAGE_LABEL}__{kind}" for kind in (POSITIVE, COVERAGE_CONTROL)),
    NECESSITY_FAMILY: tuple(
        f"{label}__{arm}" for label in NECESSITY_LABELS for arm in NECESSITY_ARMS
    ),
    LOCALITY_FAMILY: tuple(f"{LOCALITY_LABEL}__{arm}" for arm in LOCALITY_ARMS),
}

#: The support row the registering change adds, declared before any run.
#:
#: ``learned``: row ``G47.three_node``, the key of every fit of this study: ``LTMLE``, an
#: end-of-study binary outcome at three binary nodes, censoring, cross-fitted, no weights, no
#: clusters, no known factor and every option at its default. It licenses ``point`` and ``wald``. It
#: is added if, and only if, these verdicts pass as declared: the primary performance tests (bias
#: leg, coverage floor, SE sanity); the ``interval_calibration`` verdicts, the positive and both
#: controls; the ``conservative_coverage`` verdicts, the positive and its control; the
#: ``targeting_necessity`` verdicts of both labels; and the ``fold_locality`` verdicts. Neither
#: ``n`` nor the fold count is in the key, so the limits must name ten folds and n = 3,200. The node
#: count is in the key, so the row covers three nodes and not four or more.
#:
#: The row would not cover a continuous outcome, declared node bounds, ``ratio_trim=``, an
#: uncensored panel or a known mechanism, a stopping rule, nor a misspecified treatment or
#: censoring model: no cell measures them. Every refused composition stays refused. A red cell
#: is diagnosed before any route is chosen; with no defect found it is published red under
#: ``reporting`` with an owner row, and the row is not added.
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
    name="Learned three-node regimens",
    slug="learned-regimen-ltmle-three-node",
    artifacts=ROOT / "tests" / "canonical" / "learned_regimen_ltmle_three_node",
    document="docs/technical-reference/method-evidence/learned-regimen-ltmle-three-node.md",
    anchor="learned-three-node-regimens",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-learned-regimen-ltmle-three-node",
    reference=None,
    failure_bound={"cleverly-learned-regimen-ltmle-three-node": 0.01},
    modules=(
        "tests/studies/learned_regimen_ltmle_three_node.py",
        "tests/studies/learned_regimen_ltmle_three_node_properties.py",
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
    runner_module="tests.studies.learned_regimen_ltmle_three_node",
    properties_module="tests.studies.learned_regimen_ltmle_three_node_properties",
    property_cells=PROPERTY_CELLS,
    efficiency_bounds=EFFICIENCY_BOUNDS,
    calibration_efficiency_ratio=False,
    publication_policy="gated",
    extra_artifacts=(HARNESS_ARTIFACT,),
    truth_varies_by_replicate=True,
)

CONFIGURATION = {
    "fit": (
        "LTMLE(LearnedRegimen(), n_folds=10, random_state=<fold seed>, outcome_learner=<node "
        "3>, pseudo_learner=<nodes 1 and 2>, treatment_learner=<logistic>, censoring_learner="
        "<logistic>).fit(panel) at n = 3200; every other setting the constructor's default; "
        "repeats=1"
    ),
    "rule": (
        "per training fold, backward plug-in Q-learning stratified by the arm prefix: "
        "d3(a1, a2, h) = 1{Qbar3(a1, a2, 1, h) > Qbar3(a1, a2, 0, h)} per prefix, then "
        "d2(a1, h) and d1(w) from the regressions of the next node's value at its rule of the "
        "prefix; a tie to arm 0"
    ),
    "learners": {
        "node_3": (
            "LogisticRegression(C=1e6, max_iter=1000) on (W1, W2, L2, L3): per stratum "
            "(A1, A2, A3) in the Q-learning, a correct model there; on the followers pooled over "
            "the strata, with no treatment column, in the estimator's own regression, an "
            "approximation"
        ),
        "declared_nodes_1_2": (
            "least squares on every monomial of degree 1 to 3 in the history, each binary "
            "column at power 1, per prefix and arm"
        ),
        "squared_w1_nodes_1_2": "W1 squared, then the same basis and least squares",
        "treatment_and_censoring": (
            "LogisticRegression(C=1e6, max_iter=1000), main terms, correct at every node; "
            "coverage rests on them (JCI Cor 3)"
        ),
    },
    "law": (
        "W1 ~ U(-1, 1), W2 ~ Bernoulli(0.5); logit g1 = 1.4 W1 - 0.3 W2; logit P(C1 = 1) = 2.5 "
        "+ 0.3 W1; L2 ~ Bernoulli(expit(0.4 W1 + 0.3 W2 - 0.6 A1)); logit g2 = -0.2 + 0.5 L2 + "
        "0.4 A1; logit P(C2 = 1) = 2.5 - 0.3 L2; L3 ~ Bernoulli(expit(-0.2 + 0.5 W1 + 0.6 L2 + "
        "0.3 A1 - 0.5 A2)); logit g3 = -0.1 + 0.4 L3 + 0.4 A2; logit P(C3 = 1) = 2.5 - 0.2 L3; "
        "logit Qbar0 = -0.3 - 0.3 W1 - 0.2 W2 + 0.3 L2 + 0.3 L3 + a3 (-0.6 + 1.2 L3 + 1.9 W1 - "
        "1.5 a2 + 1.5 a1) + a2 (0.3 + 1.2 L2 - 2.5 W1 - 0.9 a1) + a1 (-1.4 + 2.2 W1 + 1.7 W2)"
    ),
    "cells": {
        "declared": (
            "the primary (three_node), interval_calibration three_node (SE x 0.80 and noise "
            "controls), targeting_necessity three_node and fold_locality"
        ),
        "squared_w1": (
            "conservative_coverage (SE x 0.80 coverage control) and targeting_necessity "
            "squared_w1_three_node"
        ),
    },
    "variance": "sum_i (Z_i - psi)^2 / (n (n - 1)) of the stacked curve centred at the estimate",
    "truth": (
        "per replication: refit each fold's backward Q-learning on the fit's training rows with "
        "scikit-learn alone, require all three rules to equal the stored fold rules on every "
        "row (rule L4), and integrate each fold's sequence over W1 piecewise by 24-point "
        "Gauss-Legendre between the rules' breakpoints, summing (W2, L2, L3) exactly; weight "
        "n_v / n. The validation_rows arm's truth is the value of its own rule sequences"
    ),
    "exactness": (
        "the harness rebuilds the stacked curve from the stored node steps and requires its "
        "variance to equal the reported one within a relative 1e-8"
    ),
    "oracle_se": "sqrt(sum_v n_v Var D*(d_v)) / n at the fold rule sequences; descriptive",
    "fold_seed": "stream_seed(record, 'fold_partition', 'primary', 'three_node', replicate)",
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
    fitted = law.measured(frame, "declared", fold_seed)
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
    return replication.result(outcomes, rows.loc[:, [*REPLICATE_COLUMNS, *law.HARNESS_COLUMNS]])


def extra_artifacts(rows: pd.DataFrame) -> dict[str, Any]:
    """The harness columns of every primary replication."""
    columns = ["scenario", "replicate", "truth", *law.HARNESS_COLUMNS]
    return {
        HARNESS_ARTIFACT: rows.loc[:, columns].sort_values(
            ["scenario", "replicate"], ignore_index=True
        )
    }

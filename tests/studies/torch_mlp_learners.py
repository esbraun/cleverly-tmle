"""Declared evidence for cross-fitted ``TMLE`` with the PyTorch perceptrons (X94 part (a), S-a).

**Status: declared, not run.** This record is the declaration for design review. It is not in
:func:`tests.studies.evidence.registry.registered`, it has no committed artifacts, and no grid
row reads it. The registration change adds it to the registry with its first declared run.

The subject is ``TMLE(n_folds=5, q_bounds=(-5, 6.5))`` with ``TorchMLPRegressor()`` for the
outcome and ``TorchMLPClassifier()`` for the treatment and the observation mechanism, all at
their defaults (:mod:`cleverly.learners.torch`). The law, its exact truth 0.5, the missingness
law and the three arms are those of :mod:`tests.studies._torch_mlp_law`, declared in the X94
plan (``rows/X94/plan.md`` section 5.1 in the plans repository).

**Primary.** The ``mlp`` arm on the complete law at n = 2,000, the ATE,
:data:`PRIMARY_REPLICATES` replications under the framework's primary gates (bias equivalence,
coverage floor, SE sanity band). The plan declares no primary; the harness needs one, and a
primary is sized at 1,000 replications or more. ``tests/unit/test_torch_mlp_learners_design.py``
computes the size.

**Properties** (:mod:`tests.studies.torch_mlp_learners_properties`): the gated calibration rows
of the ``mlp`` arm on both laws with their shrunken-SE and noise controls, the gated main-terms
controls whose coverage must fall below 0.85, and the ``oracle`` arm on its own seeds: an ungated
precondition (role ``diagnostic``) read by code before any ``mlp`` row.

No comparator fits a cross-fitted TMLE with these networks, so the record declares no reference
and publishes an empty equivalence artifact. The policy is ``gated``, declared before any run.
A green record adds no support row: the point rows ``T02.continuous`` (the ``mlp`` arm on the
complete law) and ``T26.continuous`` (on the missing law) name no learner and already cover the
fits, and the study joins the validation grid as the learner evidence of ``TorchMLPRegressor``
and ``TorchMLPClassifier``.

**Driver smoke.** ``python -m tests.canonical.torch_mlp_learners.regenerate --replicates 2
--output <scratch> --jobs 1``, on 232c9fbb9 with this entry point added, ran the primary through
the shared driver in 18 s of wall time, skipped the property phase as a smoke does, and wrote
the six artifacts and the manifest (with ``configuration["torch"]``). It then stopped on the
primary gates, as a gated record must at 2 replications. With ``--allow-failures`` it exited 0,
and its replicates were bitwise those of the first smoke.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
from functools import partial
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _torch_mlp_law as law
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

#: The primary size, the smallest multiple of 400 of at least 1,000 whose at-target pass
#: probability reaches 0.95 (``test_the_primary_replicates_follow_the_rule``).
PRIMARY_REPLICATES = 1_200
PRIMARY_N = law.N
SEED = 20261129
RESAMPLING_SEED = 20261130

#: The primary scenario: the ``mlp`` arm on the complete law.
PRIMARY_SCENARIO = "complete__mlp"
SCENARIOS = {PRIMARY_SCENARIO: (law.ESTIMAND,)}

#: The SD of the efficient influence curve of the ATE on each law, by quadrature
#: (:func:`~tests.studies._torch_mlp_law.efficiency_bound`). They size the noise controls only,
#: at one unit each; no verdict reads an efficiency ratio (``calibration_efficiency_ratio=False``).
EFFICIENCY_BOUNDS = {"complete": 1.291762, "missing": 1.402642}

#: The family of the gated main-terms controls.
CONTROL_FAMILY = "main_terms_control"

#: The calibration cells, in the order the rows are written.
CALIBRATION_CELLS = (
    "complete__mlp",
    "complete__shrunken_se_control",
    "complete__noise_control",
    "missing__mlp",
    "missing__shrunken_se_control",
    "missing__noise_control",
    "complete__oracle",
    "missing__oracle",
)

PROPERTY_CELLS = {
    "interval_calibration": CALIBRATION_CELLS,
    CONTROL_FAMILY: ("complete__main_terms", "missing__main_terms"),
}

STUDY = StudyRecord(
    name="Cross-fitted TMLE with PyTorch perceptrons",
    slug="torch-mlp-learners",
    artifacts=ROOT / "tests" / "canonical" / "torch_mlp_learners",
    document="docs/technical-reference/method-evidence/torch-mlp-learners.md",
    anchor="cross-fitted-tmle-with-pytorch-perceptrons",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-torch-mlp",
    reference=None,
    failure_bound={"cleverly-torch-mlp": 0.01},
    modules=(
        "tests/studies/torch_mlp_learners.py",
        "tests/studies/torch_mlp_learners_properties.py",
        "tests/studies/_torch_mlp_law.py",
        "src/cleverly/learners/torch/mlp.py",
        "src/cleverly/learners/torch/_core.py",
        "src/cleverly/estimators/tmle.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.torch_mlp_learners",
    properties_module="tests.studies.torch_mlp_learners_properties",
    property_cells=PROPERTY_CELLS,
    efficiency_bounds=EFFICIENCY_BOUNDS,
    calibration_efficiency_ratio=False,
    publication_policy="gated",
)

CONFIGURATION = {
    "fit": (
        "TMLE(n_folds=5, q_bounds=(-5, 6.5), estimands=['ate'], random_state=<fold seed>); "
        "cross-fitted, pooled targeting, the logistic fluctuation, g_bounds='auto'; n = 2000"
    ),
    "mlp": (
        "TorchMLPRegressor(random_state=<outcome seed>) for Q; TorchMLPClassifier("
        "random_state=<treatment seed>) for g; on the missing law TorchMLPClassifier("
        "random_state=<missingness seed>) for P(Delta = 1 | A, W); every other parameter at "
        "its default (hidden=(64, 64), activation='silu', lr=3e-3, weight_decay=1e-4, "
        "batch_size=128, max_epochs=500, patience=40, validation_fraction=0.2)"
    ),
    "main_terms": (
        "LinearRegression() on (A, W1..W6); LogisticRegression(C=1e6, max_iter=2000) on W1..W6 "
        "and on (A, W1..W6)"
    ),
    "oracle": (
        "LinearRegression() on (W1 W2, cos(pi W3), A, A f, A W5 W6); LogisticRegression(C=1e6, "
        "max_iter=2000) on (W1, W2, f) and on (W1 W6, A, f)"
    ),
    "law": "X94 plan 5.1: W ~ U[-1, 1]^6, f = W4^2 - 1/3, psi0 = 0.5 exactly",
    "fold_seed": "stream_seed(record, 'fold_partition', 'primary', scenario, replicate)",
    "learner_seed": "stream_seed(record, 'learner_seed', 'primary', slot, scenario, replicate)",
    "threads": "cleverly.learners.get_thread_limit() = 1, and every BLAS thread variable 1",
    # The network fits are bitwise reproducible only within one PyTorch version, and the
    # manifest's library versions name no torch, so the configuration records it. The fast tier
    # imports this module without the ``torch`` extra.
    "torch": (
        importlib.metadata.version("torch")
        if importlib.util.find_spec("torch") is not None
        else "not installed"
    ),
}


def learner_seeds(record: StudyRecord, *labels: str | int) -> law.LearnerSeeds:
    """One ``random_state`` per learner slot, each from its own named stream."""
    return law.LearnerSeeds(
        **{
            slot: stream_seed(record, "learner_seed", *labels[:1], slot, *labels[1:])
            for slot in law.LEARNER_SLOTS
        }
    )


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed, with its exact truth."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    return law.draw("complete", n, seed), {law.ESTIMAND: law.TRUTH}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario``, from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def _primary(
    record: StudyRecord, key: tuple[str, int, int], frame: pd.DataFrame
) -> list[dict[str, Any]]:
    scenario, replicate, n = key
    fold_seed = stream_seed(record, "fold_partition", "primary", scenario, replicate)
    seeds = learner_seeds(record, "primary", scenario, replicate)
    result = law.fit(frame, "mlp", "complete", fold_seed, seeds)
    estimate = result[law.ESTIMAND]
    std_error, low, high = reported_inference(estimate)
    return [
        {
            "implementation": record.implementation,
            "scenario": scenario,
            "replicate": replicate,
            "n": n,
            "estimand": law.ESTIMAND,
            "truth": law.TRUTH,
            "estimate": float(estimate.psi),
            "inference_estimate": float(estimate.psi),
            "std_error": std_error,
            "ci_lower": low,
            "ci_upper": high,
            "inference_scale": "identity",
            "covered": int(low <= law.TRUTH <= high),
            "initial_estimate": law.untargeted_ate(result),
        }
    ]


def _sample(record: StudyRecord, key: tuple[str, int, int]) -> pd.DataFrame:
    scenario, replicate, size = key
    return law.draw("complete", size, replicate_seed(record, scenario, replicate))


def draw_and_fit(
    *, replicates: int, n: int, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY
) -> replication.PhaseResult:
    """Draw and fit every primary replication of ``record``."""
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
    )
    rows = pd.DataFrame([row for fitted in outcomes.kept for row in fitted])
    return replication.result(outcomes, rows.loc[:, list(REPLICATE_COLUMNS)])

"""Declared evidence for cross-fitted hazard ``LTMLE`` with the hazard network (X94 part (b), S-b).

**Status: declared, not run; queueable after design review.** The pilot, at the current
defaults of both learners, leaves four of the six gated ``network`` cells below the plug-in floor
(:data:`tests.studies.torch_hazard_network_properties.PLUG_IN_DEPARTURES`) on a conservative
SE, and its diagnosis finds no defect, so the declaration gives the six calibration cells the
conservative reading of ``guide/studies.md`` "Red cells"
(:func:`tests.studies.torch_hazard_network_properties.network_reading`). It is not in
:func:`tests.studies.evidence.registry.registered`, it has no committed artifacts, and no grid
row reads it. The registration change adds it to the registry with its first declared run.

The subject is ``LTMLE(survival_model="hazard", targeting="one_step", n_folds=5)`` on a
two-cause competing-risks law at four nodes, with ``HazardNetwork()`` as the hazard learner and
``TorchMLPClassifier()`` for the treatment and the censoring, all at their defaults
(:mod:`cleverly.learners.torch`). The law, its six targets and their exact truths, and the four
arms are those of :mod:`tests.studies._torch_hazard_network_law`, declared in the X94 plan
(``rows/X94/plan.md`` section 5.2 in the plans repository).

**Primary.** The ``network`` arm at n = 2,000, the cause-1 risk difference at ``t = 4``
(``rd_t4``), :data:`PRIMARY_REPLICATES` replications under the framework's primary gates (bias
equivalence, coverage floor, SE sanity band). The plan declares no primary; the harness needs
one, and a primary is sized at 1,000 replications or more.
``tests/unit/test_torch_hazard_network_design.py`` computes the size and its pass probability
at the pilot's bias.

**Properties** (:mod:`tests.studies.torch_hazard_network_properties`): the six gated
calibration rows of the ``network`` arm with their shrunken-SE and noise controls, the gated
main-terms controls whose coverage must fall below 0.85 (on the targets where the main-terms
limit bias reaches 2.5 SD), the reported Super Learner comparison, and the ``oracle`` arm on its
own seeds: an ungated precondition (role ``diagnostic``) read by code before any ``network`` row.

No comparator fits a cross-fitted hazard TMLE with this network, so the record declares no
reference and publishes an empty equivalence artifact. The policy is ``gated``, declared before
any run. A green record adds no support row: ``G32.competing`` (the cross-fitted one-step
competing-risks hazard row at four nodes) names no learner and already covers the fits, and the
study joins the validation grid as the learner evidence of ``HazardNetwork``.

**Driver smoke.** ``python -m tests.canonical.torch_hazard_network.regenerate --replicates 2
--output <scratch> --jobs 1 --allow-failures``, on c497975f7 with this entry point added, ran
the primary through the shared driver in 27 s of wall time, skipped the property phase as a
smoke does (``properties.csv`` holds its header only), wrote the six artifacts and the
manifest (with ``configuration["torch"]``) and exited 0, writing nothing into the record's
directory.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
from functools import partial
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _torch_hazard_network_law as law
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

#: The primary size by the shared rule :func:`tests.studies.repeated_sizing.primary_replicates`
#: on the pilot's ``rd_t4`` coverage, one implementation. At the pilot's one-sided 80% upper
#: bound on the bias the primary passes with probability above 0.99
#: (``test_the_primary_replicates_follow_the_rule``).
PRIMARY_REPLICATES = 2_400
PRIMARY_N = law.N
SEED = 20261471
RESAMPLING_SEED = 20261472

#: The primary scenario and its target: the ``network`` arm, the risk difference at t = 4.
PRIMARY_SCENARIO = "competing__network"
PRIMARY_TARGET = "rd_t4"
SCENARIOS = {PRIMARY_SCENARIO: (PRIMARY_TARGET,)}

#: The SD of each target's efficient influence curve, by quadrature
#: (:func:`~tests.studies._torch_hazard_network_law.efficiency_sd`). They size the noise
#: controls only, at one unit each; no verdict reads an efficiency ratio
#: (``calibration_efficiency_ratio=False``).
EFFICIENCY_BOUNDS = {
    "risk1_t2": 0.509331,
    "risk0_t2": 0.636914,
    "rd_t2": 0.791922,
    "risk1_t4": 0.644091,
    "risk0_t4": 0.735833,
    "rd_t4": 0.938361,
}

#: The family of the main-terms controls.
CONTROL_FAMILY = "main_terms_control"

#: The arm suffixes of the calibration cells.
NETWORK = "network"
SUPER_LEARNER = "super_learner"
ORACLE = "oracle"
MAIN_TERMS = "main_terms"

#: The calibration cells, in the order the rows are written: the gated ``network`` positives
#: with their derived controls, the reported Super Learner comparison and the oracle
#: precondition.
CALIBRATION_CELLS = (
    *(
        f"{target}__{suffix}"
        for target in law.TARGETS
        for suffix in (NETWORK, "shrunken_se_control", "noise_control")
    ),
    *(f"{target}__{SUPER_LEARNER}" for target in law.TARGETS),
    *(f"{target}__{ORACLE}" for target in law.TARGETS),
)

PROPERTY_CELLS = {
    "interval_calibration": CALIBRATION_CELLS,
    CONTROL_FAMILY: tuple(f"{target}__{MAIN_TERMS}" for target in law.TARGETS),
}

STUDY = StudyRecord(
    name="Cross-fitted hazard LTMLE with a PyTorch hazard network",
    slug="torch-hazard-network",
    artifacts=ROOT / "tests" / "canonical" / "torch_hazard_network",
    document="docs/technical-reference/method-evidence/torch-hazard-network.md",
    anchor="cross-fitted-hazard-ltmle-with-a-pytorch-hazard-network",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-torch-hazard",
    reference=None,
    failure_bound={"cleverly-torch-hazard": 0.01},
    modules=(
        "tests/studies/torch_hazard_network.py",
        "tests/studies/torch_hazard_network_properties.py",
        "tests/studies/_torch_hazard_network_law.py",
        "src/cleverly/learners/torch/hazard.py",
        "src/cleverly/learners/torch/mlp.py",
        "src/cleverly/learners/torch/_core.py",
        "src/cleverly/longitudinal/hazard.py",
        "src/cleverly/longitudinal/estimator.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.torch_hazard_network",
    properties_module="tests.studies.torch_hazard_network_properties",
    property_cells=PROPERTY_CELLS,
    efficiency_bounds=EFFICIENCY_BOUNDS,
    calibration_efficiency_ratio=False,
    publication_policy="gated",
)

CONFIGURATION = {
    "fit": (
        "LTMLE({'arm0': 0, 'arm1': 1}, reference='arm0', survival_model='hazard', "
        "targeting='one_step', n_folds=5, simultaneous=False, random_state=<fold seed>); "
        "hazard_pooling='node', step_size=1e-3, tol=1e-10, the default g_bounds; n = 2000"
    ),
    "network": (
        "HazardNetwork(random_state=<hazard seed>) for the hazards; TorchMLPClassifier("
        "random_state=<treatment seed>) for g; TorchMLPClassifier(random_state=<censoring "
        "seed>) for the censoring at every node; every other parameter at its default: "
        "HazardNetwork hidden=(64, 64, 64, 64), activation='silu', lr=1e-3, "
        "weight_decay=1e-4, batch_size=128, max_epochs=500, patience=20, "
        "validation_fraction=0.2; TorchMLPClassifier hidden=(64, 64), activation='silu', "
        "lr=3e-3, weight_decay=1e-4, batch_size=128, max_epochs=500, patience=40, "
        "validation_fraction=0.2"
    ),
    "super_learner": "no learner passed: the package's default Super Learner in every slot",
    "main_terms": "LogisticRegression(C=1e6, max_iter=2000) on the main terms in every slot",
    "oracle": (
        "LogisticRegression(C=1e6, max_iter=2000) on (sin(pi W1), W2^2, f, A, A f, A W3) for "
        "the pseudo-hazards, on (W1, f) for g and on (W1, A) for the censoring"
    ),
    "law": "X94 plan 5.2: W ~ U[-1, 1]^5, f = W4^2 - 1/3, two causes, four nodes",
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
    return law.draw(n, seed), {PRIMARY_TARGET: law.truths()[PRIMARY_TARGET]}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario``, from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def _primary(
    record: StudyRecord, key: tuple[str, int, int], frame: pd.DataFrame
) -> list[dict[str, Any]]:
    scenario, replicate, n = key
    fold_seed = stream_seed(record, "fold_partition", "primary", scenario, replicate)
    seeds = learner_seeds(record, "primary", scenario, replicate)
    result = law.fit(frame, "network", fold_seed, seeds)
    estimate = law.estimates(result)[PRIMARY_TARGET]
    truth = law.truths()[PRIMARY_TARGET]
    std_error, low, high = reported_inference(estimate)
    return [
        {
            "implementation": record.implementation,
            "scenario": scenario,
            "replicate": replicate,
            "n": n,
            "estimand": PRIMARY_TARGET,
            "truth": truth,
            "estimate": float(estimate.psi),
            "inference_estimate": float(estimate.psi),
            "std_error": std_error,
            "ci_lower": low,
            "ci_upper": high,
            "inference_scale": "identity",
            "covered": int(low <= truth <= high),
            "initial_estimate": law.initial_estimates(result)[PRIMARY_TARGET],
        }
    ]


def _sample(record: StudyRecord, key: tuple[str, int, int]) -> pd.DataFrame:
    scenario, replicate, size = key
    return law.draw(size, replicate_seed(record, scenario, replicate))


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

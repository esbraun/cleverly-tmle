"""Registered evidence for the X130 Part A learner-assessment tools (``learner-assessment-point``).

The subject is not an estimator but two readings that ``cleverly`` prints about a user's own
nuisance learners: the subsample ladder of :func:`cleverly.refute` (``subset`` at a tuple of
fractions) and the training-size drift of ``result.diagnostics.learners()``. The study checks
that each reading says what its documentation says: on a pipeline known to fail it moves, and on
one known to work it does not move more than the docs state. It validates the tools, not the
learners (X130 plan rev 32, section 5, plans repository).

**The law** (L1). ``W = (W1, ..., W4, B1, B2)``, four standard normal covariates and two fair
coins. ``logit P(A = 1 | W) = -0.3 + 1.1 (1.2 W1 - 1.0 W2 + 0.8 B1 + 1.2 W3 B2 - 0.6 W3)``.
``Y = 0.5 W1^2 + 0.8 W2 W3 + 0.9 W3 B2 + 1(W4 > 0.3) + 0.5 B1 + A (1 + 0.5 B2 + 0.4 W1) + e``
with ``e ~ (0.6 + 0.4 |W1|) N(0, 1)``, so the ATE is exactly 1.25. ``n = 1000``
(:mod:`tests.studies._learner_assessment_laws`).

**The pipelines.** P-ok: a cross-fitted TMLE with a degree-2 polynomial GLM and extremely
randomized trees in the outcome Super Learner and a pairwise-interaction logistic propensity.
P-par: a cross-fitted TMLE with the true outcome basis. P-mis: main-terms GLMs. P-ins: an
in-sample TMLE with a random-forest outcome, whose SE falls short of its spread. P-slow: a
cross-fitted TMLE with a ``k``-nearest-neighbour outcome (``k = round(n^b)``) and propensity
(``k = round(n^0.5)``), consistent but slow. Each pipeline's true status comes from its own
direct simulation (phase 0 for P-ok, P-par, P-mis and P-ins; this study for P-slow).

**Cell 2, the subsample ladder** (:data:`LADDER_FAMILY`). On each of 200 data sets of P-ok and
P-ins and 100 of P-par, ``refute(tests=("subset",), subset_fraction=(0.7, 0.2),
n_replicates=120)``. Each row records ``rho`` at one rung and whether its two-sided 5% test
rejects. The ladder gives no verdict, so its readings are recorded (role ``diagnostic``); two
cells carry rules:

- ``P-ins__top``: P-ins's rejection rate at the 0.7 rung is at least 0.80 and its 95%
  Clopper-Pearson interval lies above P-ok's (:func:`~tests.studies._learner_assessment_rules.separation`).
- ``P-ok__scaled_top``: the same refits read with the stored SE scaled by 0.8 move every
  ``rho`` by exactly 1.25 (the reading's arithmetic).

**Cell 3, drift** (:data:`DRIFT_FAMILY`). On each of 200 data sets of P-slow and P-ok and 50 of
P-mis, ``result.diagnostics.learners(checks=("drift",))``. Each row records ``Delta(1/2)`` in
SE and whether it lies beyond ``tau`` (:data:`~cleverly.validation._learner_assessment.DRIFT_TAU`)
with its interval. While :data:`DRIFT_SHIPS_AS` is ``"flag"`` the counts are rules (P-slow at
least 161 of 200, P-ok at most 19 of 200); as a reading they are recorded. ``P-mis__blind_spot``
records that the check stated its blind spot on every P-mis data set; the tool sets that sentence
on every path, so the row is a declaration check (role ``diagnostic``), not evidence, and a unit
test pins the sentence.

**The tuning sets** (:data:`TUNING_FAMILY`). 200 further data sets each of P-slow (at the
declared ``b``) and P-ok, disjoint from cell 3's, each read by the tool and by the study code's
own ``Delta(1/2)`` (:func:`~tests.studies._learner_assessment_cells.study_delta`, 20 share
refits through the public fitting path). Rule: over the 400 data sets pooled, the
least-squares slope of the tool's ``Delta`` on the study code's within each pipeline (both
demeaned by pipeline) has a 95% interval above 0, and the rule passes at most 10% of 200
within-pipeline permutations of the tool's ``Delta`` (its mutation control).

**P-slow's direct simulation** (:data:`STATUS_FAMILY`). 2000 fits at ``n = 1000`` and 2000 at
``n = 4000``: P-slow's true bias, SE ratio and coverage at each ``n``, its entry rule (i), and the
SE ratio cell 3 prints beside its counts. Recorded.

**The primary phase** is P-ok's ATE on 1,000 draws of L1, a sanity row on the law against its
exact truth. No verdict of this study reads it.

**Red reading** (declared before the run). A red rule is a defect suspect until diagnosed. A
defect is fixed and the study re-runs under a fresh declaration. A red with no defect goes to
``reporting`` with an owner, and the docs state the measured rates. No threshold, count, law,
pipeline or seed moves after a verdict is seen.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import pandas as pd

from cleverly.validation._learner_assessment import DRIFT_BLIND_SPOT, DRIFT_TAU
from tests.parallel import STUDY_JOBS
from tests.studies import _learner_assessment_cells as cells
from tests.studies import _learner_assessment_laws as laws
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

LAW = "L1"
N = 1_000
#: The row count of every fit, as the shared driver reads it.
PRIMARY_N = N
SEED = 20271301
RESAMPLING_SEED = 20271302

#: How the drift check ships: ``"flag"`` when P-slow qualified on its tuning set, else
#: ``"reading"`` (Eric, 2026-11-30; plan section 5, True status). Set before the run.
DRIFT_SHIPS_AS = "reading"
#: P-slow's outcome exponent ``b`` for this run (``k = round(n^b)``), from the tuning.
SLOW_B = 0.3

LADDER_FAMILY = "learner_ladder"
DRIFT_FAMILY = "learner_drift"
TUNING_FAMILY = "learner_drift_tuning"
STATUS_FAMILY = "learner_slow_status"

#: Data sets per pipeline of each family.
LADDER_SETS: Mapping[str, int] = {"P-ok": 200, "P-ins": 200, "P-par": 100}
DRIFT_SETS: Mapping[str, int] = {"P-slow": 200, "P-ok": 200, "P-mis": 50}
TUNING_SETS: Mapping[str, int] = {"P-slow": 200, "P-ok": 200}
#: P-slow's direct-simulation draws at each ``n``.
STATUS_DRAWS: Mapping[int, int] = {1_000: 2_000, 4_000: 2_000}
#: The two rungs of the ladder by name.
RUNGS: Mapping[str, float] = {"top": cells.LADDER[0], "small": cells.LADDER[1]}
#: The two-sided level of each rung's test.
LEVEL = 0.05

PROPERTY_CELLS: Mapping[str, tuple[str, ...]] = {
    LADDER_FAMILY: (
        *(f"{pipeline}__{rung}" for pipeline in LADDER_SETS for rung in RUNGS),
        "P-ok__scaled_top",
    ),
    DRIFT_FAMILY: (
        *(f"{pipeline}__delta_half" for pipeline in DRIFT_SETS),
        *(f"{pipeline}__base" for pipeline in ("P-slow", "P-ok")),
        "P-mis__blind_spot",
    ),
    TUNING_FAMILY: tuple(
        f"{pipeline}__{reader}" for pipeline in TUNING_SETS for reader in ("tool", "study")
    ),
    STATUS_FAMILY: tuple(f"P-slow__n{n}" for n in STATUS_DRAWS),
}

#: The primary phase: P-ok's ATE on L1, a sanity row no verdict reads.
SCENARIOS = {LAW: ("ate",)}
PRIMARY_REPLICATES = 1_000

STUDY = StudyRecord(
    name="learner-assessment readings",
    slug="learner-assessment-point",
    artifacts=ROOT / "tests" / "canonical" / "learner_assessment_point",
    document="docs/technical-reference/method-evidence/learner-assessment-point.md",
    anchor="learner-assessment-readings",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-learner-assessment",
    reference=None,
    failure_bound={"cleverly-learner-assessment": 0.01},
    modules=(
        "tests/studies/learner_assessment_point.py",
        "tests/studies/learner_assessment_point_properties.py",
        "tests/studies/_learner_assessment_cells.py",
        "tests/studies/_learner_assessment_laws.py",
        "tests/studies/_learner_assessment_rules.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.learner_assessment_point",
    properties_module="tests.studies.learner_assessment_point_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="reporting",
)

CONFIGURATION = {
    "law": LAW,
    "property_n": N,
    "folds": laws.N_FOLDS,
    "ladder": list(cells.LADDER),
    "ladder_refits": cells.LADDER_REFITS,
    "se_scale": cells.SE_SCALE,
    "drift_tau": DRIFT_TAU,
    "drift_ships_as": DRIFT_SHIPS_AS,
    "slow_b": SLOW_B,
    "slow_propensity_exponent": laws.PROPENSITY_EXPONENT,
    "study_delta_draws": cells.STUDY_DELTA_DRAWS,
    "ladder_sets": dict(LADDER_SETS),
    "drift_sets": dict(DRIFT_SETS),
    "tuning_sets": dict(TUNING_SETS),
    "status_draws": {str(n): count for n, count in STATUS_DRAWS.items()},
}


def configure() -> None:
    """Fix P-slow's declared ``b`` in this process (each worker calls it before a fit)."""
    laws.SLOW_EXPONENT = SLOW_B


# ---- seeds ------------------------------------------------------------------------------------


#: The declared run's seed stream; a smoke draws from :data:`SMOKE` so it never fits a declared
#: data set before the run.
DECLARED = "declared"
SMOKE = "smoke"


def sample_seed(family: str, pipeline: str, index: int, n: int = N, stream: str = DECLARED) -> int:
    """The draw and fit seed of one data set of a property family."""
    return stream_seed(STUDY, "property_sample", stream, family, pipeline, n, index)


def tool_seed(family: str, pipeline: str, index: int, stream: str = DECLARED) -> int:
    """The ``random_state`` of the tool run on one data set."""
    return stream_seed(STUDY, "tool", stream, family, pipeline, index)


def share_seeds(pipeline: str, index: int, stream: str = DECLARED) -> tuple[int, ...]:
    """The study code's own share seeds on one tuning data set."""
    return tuple(
        stream_seed(STUDY, "study_share", stream, pipeline, index, draw)
        for draw in range(cells.STUDY_DELTA_DRAWS)
    )


# ---- the primary phase ------------------------------------------------------------------------


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one primary sample from an explicit seed for the published-seed audit."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    return laws.draw_law(scenario, n, seed), {"ate": laws.truth(scenario)}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one replication from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def cleverly_rows(
    frame: pd.DataFrame, truth_map: Mapping[str, float], scenario: str, replicate: int, seed: int
) -> list[dict[str, Any]]:
    """P-ok's ATE as one primary row."""
    configure()
    result = laws.fit(scenario, "P-ok", frame, seed)
    estimate = result["ate"]
    low, high = (float(value) for value in estimate.ci)
    reference = float(truth_map["ate"])
    return [
        {
            "implementation": STUDY.implementation,
            "scenario": scenario,
            "replicate": replicate,
            "n": result.n,
            "estimand": "ate",
            "truth": reference,
            "estimate": float(estimate.psi),
            "inference_estimate": float(estimate.psi),
            "std_error": float(estimate.std_error),
            "ci_lower": low,
            "ci_upper": high,
            "inference_scale": "identity",
            "covered": int(low <= reference <= high),
            "initial_estimate": math.nan,
        }
    ]


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, index, n = key
    return draw_scenario(scenario, n, index)


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    scenario, index, _ = key
    seed = replicate_seed(STUDY, scenario, index)
    frame, truth_map = drawn
    return cleverly_rows(frame, truth_map, scenario, index, seed)


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every declared primary replication."""
    outcomes = replication.fit_primary(
        [(scenario, index, n) for scenario in STUDY.scenarios for index in range(replicates)],
        _replicate,
        draw=_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    built = pd.DataFrame([row for records in outcomes.kept for row in records])
    return replication.result(outcomes, built.loc[:, list(REPLICATE_COLUMNS)])


# ---- one data set of each property family -----------------------------------------------------


def property_sample(
    family: str, pipeline: str, index: int, n: int = N, stream: str = DECLARED
) -> pd.DataFrame:
    """The data set of one property key, drawn apart from its fit (the loop's ``draw=``)."""
    return laws.draw_law(LAW, n, sample_seed(family, pipeline, index, n, stream))


def ladder_set(
    pipeline: str, index: int, stream: str = DECLARED, *, frame: pd.DataFrame | None = None
) -> dict[str, Any]:
    """Cell 2 on one data set: ``rho`` and the test at each rung, and the scaled top rung.

    ``frame`` is the key's :func:`property_sample`, when the caller drew it already.
    """
    configure()
    seed = sample_seed(LADDER_FAMILY, pipeline, index, stream=stream)
    return cells.subsample_sample(LAW, pipeline, N, seed, frame=frame)


def drift_set(
    family: str,
    pipeline: str,
    index: int,
    stream: str = DECLARED,
    *,
    frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """The drift tool on one data set of cell 3 or of a tuning set, with the base fit."""
    configure()
    seed = sample_seed(family, pipeline, index, stream=stream)
    tool = tool_seed(family, pipeline, index, stream)
    return cells.drift_sample(LAW, pipeline, N, seed, tool_seed=tool, frame=frame)


def study_set(
    pipeline: str, index: int, stream: str = DECLARED, *, frame: pd.DataFrame | None = None
) -> dict[str, Any]:
    """The study code's own ``Delta(1/2)`` on one tuning data set."""
    configure()
    seed = sample_seed(TUNING_FAMILY, pipeline, index, stream=stream)
    return cells.study_delta(
        LAW, pipeline, N, seed, share_seeds(pipeline, index, stream), frame=frame
    )


def status_draw(
    n: int, index: int, stream: str = DECLARED, *, frame: pd.DataFrame | None = None
) -> dict[str, float]:
    """One draw of P-slow's direct simulation at ``n``."""
    configure()
    seed = sample_seed(STATUS_FAMILY, "P-slow", index, n, stream)
    return cells.direct_sample(LAW, "P-slow", n, seed, frame=frame)


def flagged(delta: float, halfwidth: float, tau: float = DRIFT_TAU) -> bool:
    """Whether a ``Delta(1/2)`` interval lies beyond ``tau``: the tool's flag rule."""
    return bool(abs(delta) - halfwidth > tau)


def blind_spot_printed(cannot_show: str) -> bool:
    """Whether the drift check's record states its declared blind spot."""
    return DRIFT_BLIND_SPOT in cannot_show


__all__ = [
    "CONFIGURATION",
    "DRIFT_FAMILY",
    "LADDER_FAMILY",
    "PROPERTY_CELLS",
    "STATUS_FAMILY",
    "STUDY",
    "TUNING_FAMILY",
    "draw_and_fit",
    "drift_set",
    "flagged",
    "ladder_set",
    "property_sample",
    "status_draw",
    "study_set",
]

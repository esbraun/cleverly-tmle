"""Declared evidence for the X130 Part B learner-assessment tools (``learner-assessment-dose``).

The subject is not an estimator but the readings ``cleverly`` prints about a user's own
nuisance learners on a continuous dose: the coverage tests of the out-of-fold dose density
(``learners(checks=("density",))``), the balance check of the policy ratio
(``checks=("ratio_balance",)``), the subsample ladder of :func:`cleverly.refute` and the drift
check, on scalar ``Shift(0.5, cap=None)`` fits. It validates the tools, not the learners
(X130 plan-B rev B3, section 5, plans repository).

**Status.** Declared, not run and not registered: the study code, its laws, pipelines, cells,
seeds and rules are fixed here, and :mod:`tests.unit.test_learner_assessment_dose_design` pins
the counts and recomputes the declared pass probabilities. The registry entry, the committed
artifacts and the evidence page follow the run.

**The laws** (:mod:`tests.studies._learner_assessment_dose_laws`). D1, a scalar Gaussian dose
whose shift has ``psi = 1.60025``; D1-M, D1 with missing outcomes (MAR); D1-C, 200 clusters of
5 rows with a cluster covariate and cluster effects on the dose and the outcome,
``psi_C = 1.53875``. ``n = 1000``.

**The pipelines** (plan-B 5.2). Q-ok: a cross-fitted TMLE with a Super Learner outcome (degree-2
polynomial GLM and extremely randomized trees) and a logistic hazard with pairwise terms on the
density route. Q-drop: Q-ok with ``treatment_covariates`` dropping ``W2`` (L11 Thm. 1's case).
Q-ratio-ok, Q-ratio-mis and Q-ratio-int: the classifier route with a logistic on ``[a, W, W3 B1]``,
the same without ``W2``, and without ``W3 B1``. Q-ins: in sample with a random-forest outcome.
Q-slow: a ``k``-nearest-neighbour outcome. Q-ok-M and Q-ins-M on D1-M, Q-ok-C and Q-ins-C on
D1-C. The oracle: the true conditional CDF and ratio fed to ``_density_checks`` directly.

**Cells and rules** (plan-B 5.3, :mod:`tests.studies._learner_assessment_dose_rules`).

- B1, coverage (:data:`COVERAGE_FAMILY`), 200 data sets each of Q-ok and Q-drop: G2, Q-drop
  detected (at least 172 of 200 and the intervals apart); C1 and C2, the intercept-only basis
  and the regression on the declared ``W_g`` on the same PITs, must fail G2's rule.
- B2, balance (:data:`BALANCE_FAMILY`), 200 each of Q-ratio-ok, Q-ratio-mis and Q-ratio-int:
  G4, Q-ratio-mis detected against Q-ratio-ok; C4, ``H`` on ``W_g`` alone, must fail it. The
  balance readings of B1's fits, Q-ratio-int's rate and the tail-index warning's rate on every
  fitted ratio are printed.
- The oracle (:data:`ORACLE_FAMILY`), 1,000 data sets per cell: G1 and G7, the coverage test's
  count in ``[33, 69]`` on D1 and (one row per cluster) on D1-C; G3 and G8, the balance test's
  count at most 69 on D1 and (cluster sandwich) on D1-C; C3 (the right side read at
  ``h(A, W)``), C5 (the all-rows coverage null on D1-C) and C6 (the row sandwich on D1-C) must
  exceed 69.
- B3 to B5, the ladder (:data:`LADDER_FAMILY`) at ``(0.7, 0.2005)``, 120 refits per rung, 200
  data sets per pipeline: G5, G6 and G9, the in-sample pipeline's ``rho > 1`` rejections at the
  0.7 rung above the valid one's (intervals apart, no floor) on D1, D1-C (top rung only) and
  D1-M; G5', the stored SE scaled by 0.8 moves every ``rho`` by exactly 1.25.
- B3, drift (:data:`DRIFT_FAMILY`), 200 each of Q-ok and Q-slow: readings only. B5 prints Q-ok-M's
  drift and the overfit gap's R-B9 reading from its ladder data sets.
- The direct simulations (:data:`STATUS_FAMILY`), 2,000 draws per pipeline at ``n = 1000`` and
  Q-slow's at ``n = 4000``: each pipeline's status. Recorded.

**The primary phase** is Q-ok's shift on 1,000 draws of D1, a sanity row no verdict reads.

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

from tests.parallel import STUDY_JOBS
from tests.studies import _learner_assessment_dose_cells as cells
from tests.studies import _learner_assessment_dose_laws as laws
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

LAW = "D1"
N = 1_000
#: The row count of every fit, as the shared driver reads it.
PRIMARY_N = N
SEED = 20271321
RESAMPLING_SEED = 20271322

COVERAGE_FAMILY = "dose_coverage"
BALANCE_FAMILY = "dose_balance"
ORACLE_FAMILY = "dose_oracle"
LADDER_FAMILY = "dose_ladder"
DRIFT_FAMILY = "dose_drift"
STATUS_FAMILY = "dose_status"

#: Data sets per pipeline of each family.
COVERAGE_SETS: Mapping[str, int] = {"Q-ok": 200, "Q-drop": 200}
BALANCE_SETS: Mapping[str, int] = {"Q-ratio-ok": 200, "Q-ratio-mis": 200, "Q-ratio-int": 200}
#: Oracle data sets per law and test.
ORACLE_SETS: Mapping[tuple[str, str], int] = {
    ("D1", "coverage"): 1_000,
    ("D1", "balance"): 1_000,
    ("D1-C", "coverage"): 1_000,
    ("D1-C", "balance"): 1_000,
}
LADDER_SETS: Mapping[str, int] = {
    "Q-ok": 200,
    "Q-ins": 200,
    "Q-ok-C": 200,
    "Q-ins-C": 200,
    "Q-ok-M": 200,
    "Q-ins-M": 200,
}
DRIFT_SETS: Mapping[str, int] = {"Q-ok": 200, "Q-slow": 200}
#: Direct-simulation draws per pipeline and ``n``.
STATUS_DRAWS: Mapping[tuple[str, int], int] = {
    **{
        (name, N): 2_000
        for name in (
            "Q-ok",
            "Q-drop",
            "Q-ratio-ok",
            "Q-ratio-mis",
            "Q-ins",
            "Q-slow",
            "Q-ok-M",
            "Q-ins-M",
            "Q-ok-C",
            "Q-ins-C",
        )
    },
    ("Q-slow", 4_000): 2_000,
}
#: The ladder's rungs by name; D1-C reads the top rung only (``G = 200 < 800``).
RUNGS: Mapping[str, float] = {"top": cells.LADDER[0], "small": cells.LADDER[1]}
CLUSTERED_RUNGS: Mapping[str, float] = {"top": cells.LADDER[0]}
#: The ladder pairs of G5, G6 and G9: (valid, in sample).
LADDER_PAIRS: Mapping[str, tuple[str, str]] = {
    "G5": ("Q-ok", "Q-ins"),
    "G6": ("Q-ok-C", "Q-ins-C"),
    "G9": ("Q-ok-M", "Q-ins-M"),
}
#: The two-sided level of each rung's test.
LEVEL = 0.05


def rungs_of(pipeline: str) -> Mapping[str, float]:
    """The rungs a pipeline's ladder reads."""
    return CLUSTERED_RUNGS if laws.PIPELINES[pipeline].law == "D1-C" else RUNGS


PROPERTY_CELLS: Mapping[str, tuple[str, ...]] = {
    COVERAGE_FAMILY: (
        "Q-ok__coverage",
        "Q-drop__coverage",
        "Q-drop__intercept",
        "Q-drop__restricted",
        "Q-ok__balance",
        "Q-drop__balance",
    ),
    BALANCE_FAMILY: (
        *(f"{pipeline}__balance" for pipeline in BALANCE_SETS),
        "Q-ratio-mis__narrow",
    ),
    ORACLE_FAMILY: (
        "D1__coverage",
        "D1__balance",
        "D1__balance_right_at_a",
        "D1-C__coverage",
        "D1-C__coverage_all_rows",
        "D1-C__balance",
        "D1-C__balance_rows",
    ),
    LADDER_FAMILY: (
        *(f"{pipeline}__{rung}" for pipeline in LADDER_SETS for rung in rungs_of(pipeline)),
        "Q-ok__scaled_top",
        "Q-ok-M__drift",
        "Q-ok-M__overfit_refused",
    ),
    DRIFT_FAMILY: tuple(
        f"{pipeline}__{reading}" for pipeline in DRIFT_SETS for reading in ("delta_half", "base")
    ),
    STATUS_FAMILY: tuple(f"{pipeline}__n{n}" for pipeline, n in STATUS_DRAWS),
}

#: The primary phase: Q-ok's shift on D1, a sanity row no verdict reads.
SCENARIOS = {LAW: ("shift",)}
PRIMARY_REPLICATES = 1_000

STUDY = StudyRecord(
    name="learner-assessment readings on a dose",
    slug="learner-assessment-dose",
    artifacts=ROOT / "tests" / "canonical" / "learner_assessment_dose",
    document="docs/technical-reference/method-evidence/learner-assessment-dose.md",
    anchor="learner-assessment-readings-on-a-dose",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-learner-assessment-dose",
    reference=None,
    failure_bound={"cleverly-learner-assessment-dose": 0.01},
    modules=(
        "tests/studies/learner_assessment_dose.py",
        "tests/studies/learner_assessment_dose_properties.py",
        "tests/studies/_learner_assessment_dose_cells.py",
        "tests/studies/_learner_assessment_dose_laws.py",
        "tests/studies/_learner_assessment_dose_rules.py",
        "tests/studies/_learner_assessment_cells.py",
        "tests/studies/_learner_assessment_laws.py",
        "tests/studies/_learner_assessment_rules.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.learner_assessment_dose",
    properties_module="tests.studies.learner_assessment_dose_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="reporting",
)

CONFIGURATION = {
    "law": LAW,
    "property_n": N,
    "folds": laws.N_FOLDS,
    "delta": laws.DELTA,
    "q_bounds": list(laws.Q_BOUNDS),
    "ladder": list(cells.LADDER),
    "ladder_refits": cells.LADDER_REFITS,
    "se_scale": cells.SE_SCALE,
    "slow_exponent": laws.SLOW_EXPONENT,
    "coverage_sets": dict(COVERAGE_SETS),
    "balance_sets": dict(BALANCE_SETS),
    "oracle_sets": {f"{law}/{test}": count for (law, test), count in ORACLE_SETS.items()},
    "ladder_sets": dict(LADDER_SETS),
    "drift_sets": dict(DRIFT_SETS),
    "status_draws": {f"{name}/n{n}": count for (name, n), count in STATUS_DRAWS.items()},
}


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


# ---- the primary phase ------------------------------------------------------------------------


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one primary sample from an explicit seed for the published-seed audit."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    return laws.draw_law(scenario, n, seed), {"shift": laws.truth(scenario)}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one replication from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def cleverly_rows(
    frame: pd.DataFrame, truth_map: Mapping[str, float], scenario: str, replicate: int, seed: int
) -> list[dict[str, Any]]:
    """Q-ok's shift as one primary row."""
    result = laws.fit("Q-ok", frame, seed)
    estimate = result.estimates[laws.estimand(result)]
    low, high = (float(value) for value in estimate.ci)
    reference = float(truth_map["shift"])
    return [
        {
            "implementation": STUDY.implementation,
            "scenario": scenario,
            "replicate": replicate,
            "n": result.n,
            "estimand": "shift",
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
    """The data set of one fitted property key, drawn apart from its fit (the loop's ``draw=``)."""
    law = laws.PIPELINES[pipeline].law
    return laws.draw_law(law, n, sample_seed(family, pipeline, index, n, stream))


def coverage_set(
    pipeline: str, index: int, stream: str = DECLARED, *, frame: pd.DataFrame | None = None
) -> dict[str, Any]:
    """Cell B1 (and B2's readings of B1's fits) on one data set."""
    seed = sample_seed(COVERAGE_FAMILY, pipeline, index, stream=stream)
    tool = tool_seed(COVERAGE_FAMILY, pipeline, index, stream)
    return cells.density_sample(pipeline, N, seed, tool_seed=tool, frame=frame)


def balance_set(
    pipeline: str, index: int, stream: str = DECLARED, *, frame: pd.DataFrame | None = None
) -> dict[str, Any]:
    """Cell B2 on one classifier-route data set."""
    seed = sample_seed(BALANCE_FAMILY, pipeline, index, stream=stream)
    tool = tool_seed(BALANCE_FAMILY, pipeline, index, stream)
    return cells.balance_sample(pipeline, N, seed, tool_seed=tool, frame=frame)


def oracle_set(law: str, test: str, index: int, stream: str = DECLARED) -> dict[str, Any]:
    """One oracle data set of ``law`` read by ``test`` (``"coverage"`` or ``"balance"``)."""
    seed = sample_seed(ORACLE_FAMILY, f"{law}/{test}", index, stream=stream)
    if test == "coverage":
        draw = tool_seed(ORACLE_FAMILY, f"{law}/{test}", index, stream)
        return cells.oracle_coverage(law, N, seed, draw)
    return cells.oracle_balance(law, N, seed)


def ladder_set(
    pipeline: str, index: int, stream: str = DECLARED, *, frame: pd.DataFrame | None = None
) -> dict[str, Any]:
    """Cells B3 to B5 on one data set; on Q-ok-M also its drift and overfit-gap readings."""
    seed = sample_seed(LADDER_FAMILY, pipeline, index, stream=stream)
    tool = tool_seed(LADDER_FAMILY, pipeline, index, stream)
    sample = cells.ladder_sample(pipeline, N, seed, tool_seed=tool, frame=frame)
    if pipeline == "Q-ok-M":
        sample["extra"] = cells.observation_readings(pipeline, N, seed, tool_seed=tool, frame=frame)
    return sample


def drift_set(
    pipeline: str, index: int, stream: str = DECLARED, *, frame: pd.DataFrame | None = None
) -> dict[str, Any]:
    """Cell B3's drift readings on one data set."""
    seed = sample_seed(DRIFT_FAMILY, pipeline, index, stream=stream)
    tool = tool_seed(DRIFT_FAMILY, pipeline, index, stream)
    return cells.drift_sample(pipeline, N, seed, tool_seed=tool, frame=frame)


def status_draw(
    pipeline: str, n: int, index: int, stream: str = DECLARED, *, frame: pd.DataFrame | None = None
) -> dict[str, float]:
    """One draw of a pipeline's direct simulation at ``n``."""
    seed = sample_seed(STATUS_FAMILY, pipeline, index, n, stream)
    return cells.direct_sample(pipeline, n, seed, frame=frame)


__all__ = [
    "BALANCE_FAMILY",
    "CONFIGURATION",
    "COVERAGE_FAMILY",
    "DRIFT_FAMILY",
    "LADDER_FAMILY",
    "ORACLE_FAMILY",
    "PROPERTY_CELLS",
    "STATUS_FAMILY",
    "STUDY",
    "balance_set",
    "coverage_set",
    "draw_and_fit",
    "drift_set",
    "ladder_set",
    "oracle_set",
    "property_sample",
    "status_draw",
]

r"""Declared evidence for ``AdaptiveIPTW`` over repeated cross-fitting splits (X81 (a)).

**Status: declared, not yet run.**  Sizing stage 1 (:mod:`tests.studies.adaptive_iptw_repeats_sizing`,
4,000 fresh frames, ``sizing-replicates.parquet``) declared the calibration family's count,
:data:`R_CAL` = 6,400: ``per_arm_replicates`` returned 6,400 and the pooled twenty-row rule
4,400, the duplicate check read 0.9936, no row or family met a diagnosis trigger, and stage 2
did not run.  Until the study registers, a repeated fit reads ``experimental``: no support row
covers it.

The subject is :class:`~cleverly.estimators.AdaptiveIPTW` with ``repeats=5``: each draw fits and
targets the whole cross-fitted construction on its own outer split, and the report is the median
of the draws with the within-plus-between variance (Chernozhukov et al. 2018, Definition 3.3
and equation 3.14).  Under a known complete-data mechanism (H2) each draw is asymptotically
linear with the same influence curve, so the median of a fixed number of draws is too, and the
interval keeps the single-draw coverage (``docs/technical-reference/adaptive-iptw.md``,
"Repeated splits").  An estimated mechanism reports points only.

========================  =====  =========  ===================================================
scene                     n      R          fits and cells
========================  =====  =========  ===================================================
``pd_repeats``            2,000  ``R_CAL``  law PD with the declared mechanism: arms and regimes,
                                            targeted and one-step, at ``repeats=5``.  Twenty
                                            positive ``interval_calibration`` cells
``p_correct_repeats``     3,000  800        law P, the correct logistic mechanism estimated:
                                            ``bias/{ey0,ey1,ate}__correct_repeated``
``vl1_repeats``           2,000  800        law VL1 (not H1): ``bias/ey1__level_set_breaking_
                                            repeated`` (**control**, must fail) and
                                            ``spread/parametric_q_ne_qr_repeated`` (diagnostic)
``repeat_stability``      2,000  400        law PD known, one fixed sample, 400 fold seeds:
                                            ``repeat_stability/{ate,ey1}__{five_draws,one_draw}``:
                                            the across-seed SD of the five-draw report over
                                            the one-draw report (diagnostic)
========================  =====  =========  ===================================================

**The control.**  ``bias/ey1__level_set_breaking_repeated`` is the linear-remainder cell.  On the
non-H1 law VL1, with a learner whose error breaks the level sets of :math:`g_0`, each draw
carries :math:`P_0[(Q_0 - Q_{r,0})(g_n - g_0)/g_0]` and the median carries it too.  The gate's
single-draw reading of the same fit is a standardized bias of about -0.69, so the control fails
at 800 replications with probability 1.000.  A control that passes is a defect suspect, never a
finite-sample red.

**No calibration-level control for the median itself.**  Under H2 the draws differ by 2 to 5% of
an SE, so a wrong aggregation rule (a mean, no displacement, the raw scale for a ratio) moves
coverage by far less than any feasible ``R`` can see.  The unit tests of
``tests/unit/test_adaptive_iptw_repeats.py`` catch those exactly, so the study declares none.

**Sizing.**  The twenty calibration cells mirror the gate's twenty single-draw known-mechanism
cells of law PD.  They form seven distinct cells (targeted with one-step, ``ey0`` with
``ey_never``, and ``ate``, ``rr`` and ``or`` read the same estimate).  The sizing stage reads, on
fresh PD frames, the gate's four single-draw fits and the four repeated fits on each frame, and
sets ``R`` by the declared rule of :mod:`tests.studies.adaptive_iptw_repeats_sizing`.

**The primary** is the known-mechanism arm fit of ``pd_repeats`` on its own seeds, at 1,000
replications (the project's floor for a primary).

**Comparator.**  None: ``drtmle`` 1.1.2 has no repeat aggregate.  The record declares
``reference=None`` and writes an empty equivalence artifact.

**Budget.**  One and a half times the work, rounded up (:func:`budget_cpu_hours`).  The sizing
stage was declared on its own before it ran: 15 CPU-hours for stage 1 (4,000 frames), 72 more
if stage 2 (20,000 frames) ran.  Before the sizing ran, the budget at the planning count was 68
CPU-hours with stage 1 alone and 140 with stage 2; at the simulated 95th percentile of ``R`` it
was 120 and 192, and the ceiling, both stages and ``R`` = 40,000, was 212.  At the declared
``R`` = 6,400 after stage 1 alone, the declared formula gives 39 CPU-hours
(:data:`FORMULA_BUDGET_CPU_HOURS`).  The plan checks the rate at the first checkpoint, and the
cloud runners of stage 1 measured 11.2 to 12.75 CPU-s per sizing frame against the 8.62 the
formula prices, about 13.4 CPU-hours for the stage against 9.6.  Priced at that measured rate,
every per-draw cost scaled by :data:`MEASURED_RATE` = 1.4, the budget is 54 CPU-hours
(:data:`MEASURED_BUDGET_CPU_HOURS`).  The declared budget is the larger of the two,
:data:`BUDGET_CPU_HOURS` = 54.

**Publication policy** is ``reporting``, as for the gate study.  :data:`RED_READING` is the
reading of a red row, declared before any run.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import canonical_adaptive_iptw as gate
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed
from tests.studies.point_study_helpers import primary_rows

IMPLEMENTATION = gate.IMPLEMENTATION
SLUG = "adaptive-iptw-repeats"
SEED = 20268101
RESAMPLING_SEED = 2026810101
FAILURE_BOUND = 0.01

#: The cross-fitting draws of every repeated fit.
REPEATS = 5

#: The sizes: the gate's scenes of the same laws.
N_PD = gate.N_PD
N_P = gate.N_P
N_VL = gate.N_VL

#: The calibration family's count, which sizing stage 1 declared
#: (``tests.studies.adaptive_iptw_repeats_sizing.declare``).
R_CAL = 6_400
#: The planning value of the design, before the sizing ran: the mean ``R`` of the simulated
#: sizing runs under the moment truth rounded up to a multiple of 400
#: (:data:`tests.studies.adaptive_iptw_repeats_sizing.OPERATING_CHARACTERISTICS`).
PLANNING_R_CAL = 16_000
#: The 95th percentile of ``R`` over those runs.
P95_R_CAL = 33_200
#: The bias, control and spread scenes, and the fold seeds of the stability scene.
R_BIAS = 800
R_STABILITY = 400
R_STEP = 400
#: The primary's count, the project's floor for a primary.
PRIMARY_REPLICATES = 1_000

#: The single-thread seconds of each fit, measured at the plan's timing (the median of three
#: or five draws, ``OMP_NUM_THREADS=1`` and its BLAS siblings, on a 4-vCPU cloud machine).  The
#: smaller scenes were timed with threads unpinned and are scaled by 1.10, the measured
#: one-thread factor of the ``pd_repeats`` fits.  A stability trial is one one-draw fit and one
#: five-draw fit.  The design test recomputes the budget from these numbers.
FIT_SECONDS: dict[str, float] = {
    "pd_repeats_arms": 1.63,
    "pd_repeats_arms_one_step": 1.44,
    "pd_repeats_regimes": 2.20,
    "pd_repeats_regimes_one_step": 1.99,
    "p_correct_repeats": 3.48,
    "vl1_lsb_repeats": 2.93,
    "vl1_glm_repeats": 2.93,
    "stability_trial": 4.18,
}
#: The gate's four single-draw ``pd_known`` fits on one frame, one thread.
GATE_FRAME_SECONDS = 1.36
#: One sizing frame: the four repeated fits and the gate's four single-draw fits.
SIZING_FRAME_SECONDS = (
    FIT_SECONDS["pd_repeats_arms"]
    + FIT_SECONDS["pd_repeats_arms_one_step"]
    + FIT_SECONDS["pd_repeats_regimes"]
    + FIT_SECONDS["pd_repeats_regimes_one_step"]
    + GATE_FRAME_SECONDS
)
#: The fresh frames of sizing stage 1 and of stage 2.
SIZING_STAGES = (4_000, 20_000)
#: The sizing stage's budget, declared on its own before it runs: 1.5 times the work of each
#: stage, rounded up.
SIZING_BUDGET_CPU_HOURS = (15, 72)


def work_cpu_hours(calibration_replicates: int) -> float:
    """The study's CPU-hours after the sizing stage, at ``calibration_replicates``."""
    seconds = calibration_replicates * sum(
        FIT_SECONDS[fit]
        for fit in (
            "pd_repeats_arms",
            "pd_repeats_arms_one_step",
            "pd_repeats_regimes",
            "pd_repeats_regimes_one_step",
        )
    )
    seconds += R_BIAS * (
        FIT_SECONDS["p_correct_repeats"]
        + FIT_SECONDS["vl1_lsb_repeats"]
        + FIT_SECONDS["vl1_glm_repeats"]
    )
    seconds += R_STABILITY * FIT_SECONDS["stability_trial"]
    seconds += PRIMARY_REPLICATES * FIT_SECONDS["pd_repeats_arms"]
    return seconds / 3600


def budget_cpu_hours(calibration_replicates: int, sizing_frames: int, rate: float = 1.0) -> int:
    """1.5 times the sizing CPU that ran plus the study's work, rounded up.

    ``rate`` scales every per-draw cost, so ``rate=1`` is the declared formula and
    :data:`MEASURED_RATE` prices it at the cloud rate measured by sizing stage 1.
    """
    sizing = sizing_frames * SIZING_FRAME_SECONDS / 3600
    return math.ceil(1.5 * rate * (sizing + work_cpu_hours(calibration_replicates)))


#: The budget at :data:`PLANNING_R_CAL` and at :data:`P95_R_CAL`, each as ``(stage 1 alone, with
#: stage 2)``, and the ceiling, both sizing stages and ``R`` = 40,000.  A 95th-percentile ``R``
#: is mostly a stage-2 outcome, so its second entry is the one to plan for.
PLANNING_BUDGET_CPU_HOURS = (68, 140)
P95_BUDGET_CPU_HOURS = (120, 192)
CEILING_BUDGET_CPU_HOURS = 212

#: The sizing frames that ran: stage 1 alone.
SIZING_FRAMES_RAN = SIZING_STAGES[0]
#: The cloud CPU-hours sizing stage 1 used on four 4-core runners, duplicate work not counted,
#: and their ratio to the formula's price of the same frames, rounded to 1.4.
SIZING_CPU_HOURS_MEASURED = 13.4
MEASURED_RATE = 1.4
#: The budget at :data:`R_CAL` and the frames that ran, by the declared formula and at the
#: measured rate.  The declared budget is the larger.
FORMULA_BUDGET_CPU_HOURS = 39
MEASURED_BUDGET_CPU_HOURS = 54
BUDGET_CPU_HOURS = max(FORMULA_BUDGET_CPU_HOURS, MEASURED_BUDGET_CPU_HOURS)

PD_ARM_KEYS = gate.PD_ARM_KEYS
PD_REGIME_KEYS = gate.PD_REGIME_KEYS
P_KEYS = gate.P_KEYS
STABILITY_KEYS = ("ate", "ey1")


# --------------------------------------------------------------------------------------- fits


def fit_pd_repeats(
    frame: pd.DataFrame,
    n: int,
    seed: int,
    *,
    form: str = "targeted",
    regimes: bool = False,
    repeats: int = REPEATS,
) -> Any:
    """Law PD with the declared known mechanism over ``repeats`` cross-fitting draws."""
    del n
    settings: dict[str, Any] = (
        {"interventions": gate.pd_regimes()} if regimes else {"estimands": list(PD_ARM_KEYS)}
    )
    return (
        gate._estimator(gate.DEGREE["pd"], form=form, seed=seed, repeats=repeats, **settings)
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=list(gate.laws.P_COLUMNS),
            treatment_probabilities=gate.known_mechanism("pd", frame),
        )
        .single()
    )


def fit_p_correct_repeats(frame: pd.DataFrame, n: int, seed: int) -> Any:
    """Law P with the correct logistic mechanism estimated, over five draws."""
    return (
        gate._estimator(
            gate.DEGREE["p"],
            treatment=gate.laws.p_mechanism("correct", n),
            seed=seed,
            repeats=REPEATS,
            estimands=list(P_KEYS),
        )
        .fit(frame, outcome="Y", treatment="A", covariates=list(gate.laws.P_COLUMNS))
        .single()
    )


def fit_vl1_repeats(frame: pd.DataFrame, n: int, seed: int, *, kind: str) -> Any:
    """Law VL1 with the logistic (``glm``) or level-set-breaking (``lsb``) mechanism, five draws."""
    return (
        gate._estimator(
            gate.DEGREE["vl"],
            treatment=gate.laws.ValidityLogistic(kind, n),
            seed=seed,
            repeats=REPEATS,
            estimands=["ey1"],
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2"])
        .single()
    )


#: Fit name -> ``fit(frame, n, seed)``.
FITS: dict[str, Callable[[pd.DataFrame, int, int], Any]] = {
    "pd_repeats_arms": lambda f, n, s: fit_pd_repeats(f, n, s),
    "pd_repeats_arms_one_step": lambda f, n, s: fit_pd_repeats(f, n, s, form="one_step"),
    "pd_repeats_regimes": lambda f, n, s: fit_pd_repeats(f, n, s, regimes=True),
    "pd_repeats_regimes_one_step": lambda f, n, s: fit_pd_repeats(
        f, n, s, form="one_step", regimes=True
    ),
    "p_correct_repeats": fit_p_correct_repeats,
    "vl1_lsb_repeats": lambda f, n, s: fit_vl1_repeats(f, n, s, kind="lsb"),
    "vl1_glm_repeats": lambda f, n, s: fit_vl1_repeats(f, n, s, kind="glm"),
}

#: The four repeated fits of ``pd_repeats`` beside the gate's single-draw fit of each, which
#: the sizing stage pairs on one frame.
PD_PAIRS: dict[str, str] = {
    "pd_repeats_arms": "pd_arms",
    "pd_repeats_arms_one_step": "pd_arms_one_step",
    "pd_repeats_regimes": "pd_regimes",
    "pd_repeats_regimes_one_step": "pd_regimes_one_step",
}


# ------------------------------------------------------------------------------------- scenes


def _scenes() -> tuple[gate.Scene, ...]:
    return (
        gate.Scene("pd_repeats", "pd", N_PD, R_CAL, tuple(PD_PAIRS)),
        gate.Scene("p_correct_repeats", "p", N_P, R_BIAS, ("p_correct_repeats",)),
        gate.Scene("vl1_repeats", "vl1", N_VL, R_BIAS, ("vl1_lsb_repeats", "vl1_glm_repeats")),
    )


#: The sampled scenes.
SCENES: dict[str, gate.Scene] = {scene.name: scene for scene in _scenes()}

#: The cell stem of each ``pd_repeats`` fit, as the gate names its single-draw sibling.
CALIBRATION_STEMS: dict[str, str] = {
    "pd_repeats_arms": "known_arms_repeated",
    "pd_repeats_arms_one_step": "one_step_known_arms_repeated",
    "pd_repeats_regimes": "known_regimes_repeated",
    "pd_repeats_regimes_one_step": "one_step_known_regimes_repeated",
}


def _calibration(fit: str, keys: tuple[str, ...]) -> list[gate.Reader]:
    return [
        gate.Reader(
            "interval_calibration",
            f"{gate.label_of(key)}__{CALIBRATION_STEMS[fit]}__correctly_specified",
            "positive",
            "pd_repeats",
            fit,
            key,
        )
        for key in keys
    ]


def _readers() -> tuple[gate.Reader, ...]:
    calibration = [
        *_calibration("pd_repeats_arms", PD_ARM_KEYS),
        *_calibration("pd_repeats_arms_one_step", PD_ARM_KEYS),
        *_calibration("pd_repeats_regimes", PD_REGIME_KEYS),
        *_calibration("pd_repeats_regimes_one_step", PD_REGIME_KEYS),
    ]
    bias = [
        gate.Reader(
            "bias",
            f"{key}__correct_repeated",
            "positive",
            "p_correct_repeats",
            "p_correct_repeats",
            key,
        )
        for key in P_KEYS
    ]
    bias.append(
        gate.Reader(
            "bias",
            "ey1__level_set_breaking_repeated",
            "control",
            "vl1_repeats",
            "vl1_lsb_repeats",
            "ey1",
        )
    )
    spread = gate.Reader(
        "spread",
        "parametric_q_ne_qr_repeated",
        "diagnostic",
        "vl1_repeats",
        "vl1_glm_repeats",
        "ey1",
        kind="spread",
    )
    return (*calibration, *bias, spread)


READERS: tuple[gate.Reader, ...] = _readers()

#: The two arms of each stability key: the five-draw report and draw 0 alone.
STABILITY_ARMS: tuple[str, str] = ("five_draws", "one_draw")
#: The diagnostic stability cells, two per key: the five-draw report and the one-draw report on
#: one fixed sample, across fold seeds.  The summary reads the SD of the first over the second.
STABILITY_CELLS: tuple[str, ...] = tuple(
    f"{key}__{arm}" for key in STABILITY_KEYS for arm in STABILITY_ARMS
)


def property_cells() -> dict[str, tuple[str, ...]]:
    """The cells the committed property summary must contain, by family."""
    cells: dict[str, list[str]] = {}
    for reader in READERS:
        names = cells.setdefault(reader.family, [])
        if reader.cell not in names:
            names.append(reader.cell)
    cells["repeat_stability"] = list(STABILITY_CELLS)
    return {family: tuple(names) for family, names in cells.items()}


PROPERTY_CELLS = property_cells()

#: The reading of a red row, declared before any run.  It is the gate's reading
#: (:data:`tests.studies.canonical_adaptive_iptw.RED_READING`), with the consequences of this
#: study's sizing stated: at any ``R`` the sizing rule returns, a red calibration row's 99%
#: interval cannot contain 1, so every red calibration row is a defect suspect.
RED_READING: dict[str, str] = {
    "primary": "a red primary row blocks the merge and gets a diagnosis",
    "calibration": (
        "a red calibration row is a finite-sample red only when the 99% interval of its SE ratio "
        "contains 1, its coverage interval contains 0.95 or lies inside [0.92, 0.98], and the "
        "diagnosis finds no defect; it then goes to reporting with an owner. At every R of 3,600 "
        "or more the 99% half-width of an SE ratio is below 0.035, and the sizing rule returns no "
        "R below that, so a red row's interval cannot contain 1: every red calibration row of "
        "this study is a defect suspect and is diagnosed as one. No declared row has a sizing "
        "paired interval wholly outside [-0.01, 0.01], because that trigger stops the sizing "
        "before any declaration"
    ),
    "readings": (
        "the cells whose single-draw gate reading is 1.017 to 1.025 (ey1, ate, rr, or and "
        "ate_s, in both forms) are expected to read about the same under the median; such a row "
        "passes at the declared R. This changes no verdict"
    ),
    "bias": (
        "a red positive bias row is a finite-sample red only when the 99% interval of its "
        "standardized bias contains the design-predicted b (about 0), the other rows of its "
        "scene are consistent with their own b, and the diagnosis finds no defect; it then goes "
        "to reporting with an owner"
    ),
    "control": (
        "a level_set_breaking_repeated row that does not fail is a defect suspect in the "
        "instrument, never a finite-sample red"
    ),
    "diagnostic": "the spread and repeat_stability rows carry no verdict",
}

# --------------------------------------------------------------------------------------- record

#: The primary scenario: the known-mechanism arm fit of ``pd_repeats``.
PRIMARY_SCENARIO = "known_arms_repeated"
PRIMARY_KEYS = P_KEYS
PRIMARY_N = N_PD

STUDY = StudyRecord(
    name="Adaptive-propensity IPTW over repeated cross-fitting splits",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "adaptive_iptw_repeats",
    document="docs/technical-reference/method-evidence/adaptive-iptw-repeats.md",
    anchor="adaptive-propensity-iptw-over-repeated-cross-fitting-splits",
    scenarios={PRIMARY_SCENARIO: PRIMARY_KEYS},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    nuisance_count=1,
    margins=Margins(),
    implementation=IMPLEMENTATION,
    reference=None,
    calibration_efficiency_ratio=False,
    failure_bound={IMPLEMENTATION: FAILURE_BOUND},
    modules=(
        "tests/studies/adaptive_iptw_repeats.py",
        "tests/studies/adaptive_iptw_repeats_properties.py",
        "tests/studies/adaptive_iptw_repeats_sizing.py",
        "tests/studies/adaptive_iptw_properties.py",
        "tests/studies/canonical_adaptive_iptw.py",
        "tests/studies/adaptive_iptw_laws.py",
        "tests/studies/multi_arm_common.py",
        "tests/studies/mar_arm_indexed_laws.py",
        "tests/studies/weighted_point_common.py",
        "tests/studies/clustered_unequal_laws.py",
        "tests/studies/stratified_law.py",
        "tests/studies/point_study_helpers.py",
        "tests/studies/mtp_study_tools.py",
        "tests/discrete_law_composite.py",
        "tests/discrete_law_mar.py",
        "tests/discrete_law_multi.py",
        "src/cleverly/estimators/iptw.py",
        "src/cleverly/estimators/tmle.py",
        "src/cleverly/estimators/reduced.py",
        "src/cleverly/estimators/_nuisance.py",
        "src/cleverly/inference/influence.py",
        "src/cleverly/fluctuation/mechanism.py",
        "src/cleverly/fluctuation/_score.py",
        "tests/studies/evidence/inference.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.adaptive_iptw_repeats",
    properties_module="tests.studies.adaptive_iptw_repeats_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="reporting",
)

CONFIGURATION = {
    "estimator": "AdaptiveIPTW",
    "repeats": REPEATS,
    "form": "targeted (the one-step form beside it on the known-mechanism cells)",
    "reduced_outcome_learner": "unpenalized logistic on a polynomial of logit(g), degree per "
    "law, capped at the number of distinct values minus one",
    "degree": {"pd": gate.DEGREE["pd"], "p": gate.DEGREE["p"], "vl": gate.DEGREE["vl"]},
    "g_bounds": list(gate.G_BOUNDS),
    "tolerance": gate.TOL,
    "max_iter": gate.MAX_ITER,
    "n_folds": gate.N_FOLDS,
    "folds": "the package's random partition, random_state from the replication seed; each "
    "draw's seed is spawned from it",
    "sizes": {"pd": N_PD, "p": N_P, "vl": N_VL},
    "replicates_by_scene": {name: scene.replicates for name, scene in SCENES.items()},
    "calibration_replicates": R_CAL,
    "stability_fold_seeds": R_STABILITY,
    "primary_replicates": PRIMARY_REPLICATES,
    "red_reading": dict(RED_READING),
    "reference": "none: drtmle 1.1.2 has no repeat aggregate",
}


# ----------------------------------------------------------------------------- primary phase


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One draw of the primary scenario with its exact truths."""
    del scenario
    every = gate.truths("pd")
    return gate.draw_frame("pd", n, seed), {name: every[name] for name in PRIMARY_KEYS}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, replicate, n = key
    return draw_scenario(scenario, n, replicate)


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    scenario, replicate, n = key
    frame, truth = drawn
    result = fit_pd_repeats(frame, n, replicate_seed(STUDY, scenario, replicate))
    return primary_rows(
        result=result,
        truth=truth,
        implementation=IMPLEMENTATION,
        scenario=scenario,
        replicate=replicate,
        estimands=PRIMARY_KEYS,
        initials={key: gate.untargeted_value(result, key) for key in PRIMARY_KEYS},
        n=n,
    )


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Every replication of the primary scenario: the known-mechanism arm fit over five draws."""
    outcomes = replication.fit_primary(
        [(PRIMARY_SCENARIO, replicate, n) for replicate in range(replicates)],
        _replicate,
        draw=_draw,
        n_jobs=n_jobs,
        implementation=IMPLEMENTATION,
        rows_at=None,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    estimates = pd.DataFrame([row for rows in outcomes.kept for row in rows])
    return replication.result(outcomes, estimates.loc[:, list(REPLICATE_COLUMNS)])


def truth_table() -> Mapping[str, Mapping[str, float]]:
    """The declared truth of every primary estimand, by scenario."""
    every = gate.truths("pd")
    return {PRIMARY_SCENARIO: {name: every[name] for name in PRIMARY_KEYS}}


__all__ = [
    "FITS",
    "PROPERTY_CELLS",
    "READERS",
    "SCENES",
    "STUDY",
    "draw_and_fit",
]

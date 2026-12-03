r"""Registered evidence for the augmented two-phase TMLE (X7 study S1).

Registered. The design, the sizing rule and the reading below were fixed before the pilot, and the
declared run is committed under ``tests/canonical/two_phase_tmle``: every primary,
``interval_calibration`` and ``design_bias`` verdict passes and every control fails as designed,
so :func:`support_rows` are the rows ``T-two-phase-tmle`` of ``cleverly._support_rows``
(``test_the_registered_rows_are_the_declared_rows``).

The question is whether the augmented two-phase TMLE's interval is calibrated when phase two is
an outcome-dependent subsample of the cohort, with the sampling probability declared, fitted by
the correct parametric model, or fitted by a shallow regularized booster, and whether the
controls beside it show the failures they target. The laws, the arms and the exact-law
constants are those of :mod:`tests.studies._two_phase_tmle_law`: a shift family (Hejazi et al.
2021's covariates, dose and outcome, cases oversampled to a phase-two share of 0.30) and a
case-cohort family (every case certain, controls sampled on ``W_1`` at a mean rate of 0.25).

**Primary.** :data:`PRIMARY_REPLICATES` draws per family at n = 4,000. Each draw fits the four
gated arms (:data:`PRIMARY_ARMS`): the augmented TMLE in the three sampling routes and the
reweighted TMLE at the declared :math:`\pi`. Each family's target (the mean under the +0.5
shift; the ATE) is held to the shared bias leg, coverage floor and SE sanity band. The harness
records, per fit, the smallest sampling probability it read (``pi_min``) and, on the augmented
arms, the sampling tilt's state (:data:`HARNESS_COLUMNS`): the share of free rows at the lower
sampling bound, the tilt's Newton steps, and its largest score over that score's tolerance. On
the fitted-route arms (parametric and booster) it also records the sampling fit's error against
the law's :math:`\pi` (:data:`~tests.studies._two_phase_tmle_law.NUISANCE`: the RMS error and
the range of :math:`\pi_n / \pi`), reported and ungated, so that a learner miss can be told
apart from an estimator defect (``guide/studies.md``, "Nuisances in estimator studies").

**``interval_calibration``.** On its own draws (:data:`~tests.studies.two_phase_tmle_properties.
CALIBRATION_REPLICATES` per family), each draw fits all seven arms. The eight gated cells
(:data:`CALIBRATION_LABELS`, the primary arms of both families) each carry the shared
shrunken-SE control (factor 0.70) and noise control (one efficient-influence-curve SD,
:data:`EFFICIENT_SD`). No efficiency band is read. On these laws the degree-2 phase-one
regression comes within 0.04% (shift) and 0.07% (case-cohort) of the efficient SD, so the
augmented arms' predicted efficiency is 1.000, but a band would gate the regression's fit to
:math:`E[D^F \mid V]`, which the support rows do not claim. Beside them:

- the reweighted arm under the parametric fit is a gated ``inflated_se_control`` where its exact
  SE ratio (:data:`PARAMETRIC_SE_RATIO`, the omitted projection on the sampling scores) lies above
  the band's upper edge :data:`PARAMETRIC_GATE`, so on the shift family (1.528), and a reported
  diagnostic on the case-cohort family (1.018);
- the reweighted arm under the booster is a reported diagnostic on the case-cohort family; the
  pilot moved it into the bias family on the shift family (:data:`BOOSTER_BIAS_GATED`, below).

**``design_bias``** (a bias family, :attr:`~tests.studies.evidence.registry.StudyRecord.
bias_row_families`). The complete-case arm of each family, read against the full-data truth: a
control whose standardized-bias interval must lie wholly outside the margin. Its bias is exact
(:data:`COMPLETE_CASE_BIAS`: the phase-two functional minus the truth, 0.145 and 0.092). Its SD
(:data:`COMPLETE_CASE_SD`) is approximate, since it leaves out the term a misspecified treatment
model adds; its standardized bias at n = 4,000 is 9.8 and 3.5, so its
power is 1 at any declared count (``test_two_phase_tmle_design``). The reweighted booster arm of
a family joins this family as a control only if the pilot measures its :math:`|\text{bias}|/SD`
at 0.5 or more and the control's power at the declared count at 0.90 or more; the booster's
settings are those of the augmented booster route and are not tuned on the pilot.

**Sizing and the pilot's exit, declared before the pilot.** A pilot of
:data:`~tests.studies.two_phase_tmle_pilot.PILOT_DRAWS` draws per family
(:mod:`tests.studies.two_phase_tmle_pilot`) fits every arm and records each cell's SE ratio,
its bootstrap SD and the spread constant it implies. With eight cells and a 400-draw pilot the
predictive SD of a cell's ratio (0.038) is about half the band's half-width, so neither
predictive rule can size the family (``guide/studies.md``, "Calibration budgets across arms").
Each cell is then sized at target: the count is the smallest multiple of 400 whose pass
probability at SE ratio 1 has a family product of at least 0.95 with every cell at 0.90, at the
larger of the shared spread constant and the pilot's (3,600 at the shared constant), never above
the ceiling of 6,000 fixed now
(:func:`~tests.studies.two_phase_tmle_properties.calibration_count`). The exit follows X99 plan
Section 5 (:mod:`tests.studies.mtp_study_tools`, "Sizing at target, and the pilot's exit"):

1. Each cell's plug-in pass probability at its 400-draw ratio is reported, never read: a
   calibrated cell falls below 0.90 with probability 0.58.
2. The pilot runs unconditionally to
   :data:`~tests.studies.mtp_study_tools.EXTENDED_PILOT_DRAWS` draws per family on the same
   stream (the SD of a pilot ratio is then 0.017). There is no second extension.
3. A departure is confirmed on the 2,000 draws, per cell, with a Bonferroni bound over the 16
   legs (an SE-ratio leg and a coverage leg per cell, each at level :math:`1 - 0.01/16`): an
   SE-ratio leg when ``se_ratio +/- 3.42 SD`` excludes 1, a coverage leg when its exact
   (Clopper-Pearson) interval excludes 0.95. A calibrated family confirms falsely with
   probability at most 0.01.
4. Unconfirmed cells run at the declared count. A confirmed cell is diagnosed before the
   declaration, and its exits are a code fix (the pilot is then rerun on a fresh stream) or a
   design change under a fresh declaration; a confirmation is never answered by raising the
   count. Dispersion is read through the pilot's spread constant, which the count takes when
   it is above the shared one.
5. A primary cell whose pilot :math:`|b|` exceeds 0.128 (the bias leg's power below 0.95 at
   1,200 draws) is read on the 2,000 draws, and confirmed when :math:`|b| - z_B / \sqrt{2000}`
   still exceeds 0.128, :math:`z_B` one-sided at :math:`1 - 0.01/8`
   (:func:`~tests.studies.mtp_study_tools.bias_departures`). A confirmed cell is diagnosed as in
   step 4; an unconfirmed one runs as declared, and a red bias leg is then routed as a red with
   no defect is.
6. The pilot records each arm's fit failures and the tilt's lower-bound hits; every arm's
   failure rate must lie below :data:`FAILURE_BOUND`.

**Reading, declared before any run.**

- If every primary verdict and every ``interval_calibration`` and ``design_bias`` verdict passes,
  the registering change adds :func:`support_rows`.
- A red primary or calibration cell of a gated arm is diagnosed for a code defect first (T-A2 on
  the failing draws). A defect keeps the rows out and is fixed before any re-run. A red with no
  defect keeps the rows out too, whatever its direction; the record is then published under
  ``publication_policy="reporting"`` with owner :data:`RED_CELL_OWNER`, the page states the
  direction, and a two-phase fit keeps reading ``experimental``. No band, law or count changes,
  and no red cell is re-run on new seeds.
- A control that does not fail is a design defect.
- The booster arm exercises the estimator with an adaptive sampling learner; it certifies no
  learner class or settings (X129). Each fitted-route arm's sampling error
  (``pi_rmse``, ``pi_ratio_min``, ``pi_ratio_max``) is reported as information beside its cells
  and gates nothing; a red booster cell is read against it. Its cells enter the fitted-route rows beside the
  parametric arm's, and those rows name no learner.
- The reweighted-declared arm's empirical SD over the augmented-declared arm's is reported
  against the exact efficiency ratio (:data:`EFFICIENCY_RATIO`, 1.663 and 1.019), and each
  augmented arm's empirical SD over :data:`EFFICIENT_SD` against its predicted 1.000; neither
  gates anything.

The comparator is R ``txshift`` 0.4.0 on the shift family, pending (X7 study S3): a reference-only
run re-draws each of the 1,200 shift draws from its seed and pairs txshift's augmented TMLE with
the ``augmented_declared`` and ``augmented_parametric`` arms, on the same sampling probability,
dose density, outcome model and phase-one basis
(:mod:`tests.studies.two_phase_txshift_reference`). The record's matching-implementation margins
are read; the per-draw agreement is the failing verdict. It runs locally and blocks nothing.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _two_phase_tmle_law as law
from tests.studies import two_phase_txshift_reference as reference_
from tests.studies.evidence import replication
from tests.studies.evidence.parity import ReferenceSample
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

SLUG = "two-phase-tmle"
#: The record's seeds, checked against every registered study's seeds by
#: ``test_two_phase_tmle_design``.
SEED = 20271701
RESAMPLING_SEED = 20271702
#: The roadmap ask that owns a red cell of this study, named before the run.
RED_CELL_OWNER = "X7-two-phase-finite-sample"

#: The primary draws per family: the study's floor of 1,000, as a multiple of 400.
PRIMARY_REPLICATES = 1_200
PRIMARY_N = law.N
#: The gated arms, which the primary fits and the calibration family gates.
PRIMARY_ARMS = (*(f"augmented_{route}" for route in law.ROUTES), "reweighted_declared")


def label(arm: str, family: str) -> str:
    """The primary estimand label of one arm on one family."""
    return f"{arm}: {law.ESTIMAND[family]}"


SCENARIOS = {family: tuple(label(arm, family) for arm in PRIMARY_ARMS) for family in law.FAMILIES}


def cell_label(arm: str, family: str) -> str:
    """The property label of one arm on one family."""
    return f"{arm}_{family}"


#: The suffix of a gated calibration cell.
POSITIVE = "gated"
CALIBRATION_LABELS = tuple(
    cell_label(arm, family) for family in law.FAMILIES for arm in PRIMARY_ARMS
)

#: The exact-law readings (:func:`~tests.studies._two_phase_tmle_law.exact_readings`), per
#: cohort row; ``test_two_phase_tmle_design`` recomputes them and checks them by Monte Carlo.
EFFICIENT_SD = {"shift": 0.564788, "case_cohort": 0.813882}
REWEIGHTED_SD = {"shift": 0.939372, "case_cohort": 0.829408}
PARAMETRIC_SD = {"shift": 0.614596, "case_cohort": 0.815002}
EFFICIENCY_RATIO = {"shift": 1.663229, "case_cohort": 1.019077}
PARAMETRIC_SE_RATIO = {"shift": 1.528436, "case_cohort": 1.017677}
#: The noise control's scale of each gated cell: the family's efficient SD.
EFFICIENCY_BOUNDS = {
    cell_label(arm, family): EFFICIENT_SD[family] for family in law.FAMILIES for arm in PRIMARY_ARMS
}

#: The parametric control is gated where its exact ratio lies above the band's upper edge.
PARAMETRIC_GATE = Margins().calibration_se_ratio[1]
PARAMETRIC_GATED = {
    family: PARAMETRIC_SE_RATIO[family] > PARAMETRIC_GATE for family in law.FAMILIES
}

#: The complete-case arm: its limit (the phase-two functional), its bias against the full-data
#: truth and its influence-curve SD per phase-two row
#: (:func:`~tests.studies._two_phase_tmle_law.complete_case_limit`, ``complete_case_sd``).
COMPLETE_CASE_LIMIT = {"shift": 0.477986, "case_cohort": 0.179929}
COMPLETE_CASE_BIAS = {"shift": 0.145142, "case_cohort": 0.092222}
COMPLETE_CASE_SD = {"shift": 0.514602, "case_cohort": 1.013705}
PHASE_TWO_SHARE = {"shift": 0.30, "case_cohort": 0.3625}

#: Whether the booster's reweighted arm of each family is a gated bias control. Declared
#: ``False`` and set before the declared run from the pilot by
#: :func:`~tests.studies.two_phase_tmle_properties.booster_bias_gated`, which
#: ``test_two_phase_tmle_design`` applies to the pilot table. The 2,000-draw pilot measured
#: ``|bias| / SD`` at 0.96 on the shift family (gated: power about 1 at 3,600) and 0.23 on the
#: case-cohort family (reported).
BOOSTER_BIAS_GATED = {"shift": True, "case_cohort": False}

CALIBRATION = "interval_calibration"
BIAS = "design_bias"


def parametric_cell(family: str) -> str:
    """The cell of the reweighted arm under the parametric fit."""
    suffix = "inflated_se_control" if PARAMETRIC_GATED[family] else "reported"
    return f"{cell_label('reweighted_parametric', family)}__{suffix}"


def booster_cell(family: str) -> tuple[str, str]:
    """The family and cell of the reweighted arm under the booster."""
    if BOOSTER_BIAS_GATED[family]:
        return BIAS, f"{cell_label('reweighted_booster', family)}__control"
    return CALIBRATION, f"{cell_label('reweighted_booster', family)}__reported"


def complete_case_cell(family: str) -> str:
    """The bias cell of the complete-case arm."""
    return f"{cell_label('complete_case', family)}__control"


def _property_cells() -> dict[str, tuple[str, ...]]:
    cells: dict[str, list[str]] = {CALIBRATION: [], BIAS: []}
    for cell in CALIBRATION_LABELS:
        cells[CALIBRATION] += [
            f"{cell}__{kind}" for kind in (POSITIVE, "shrunken_se_control", "noise_control")
        ]
    for family in law.FAMILIES:
        cells[CALIBRATION].append(parametric_cell(family))
        where, cell = booster_cell(family)
        cells[where].append(cell)
        cells[BIAS].append(complete_case_cell(family))
    return {name: tuple(values) for name, values in cells.items()}


PROPERTY_CELLS = _property_cells()

#: What each row added by a passing reading states beyond its key: the family's law, then what
#: the study measured on the route.
ROW_LIMITS = {
    "shift": (
        "Measured at a cohort of n = 4,000 on one law (Hejazi et al. 2021's covariates, normal "
        "dose and logistic outcome; cases oversampled, phase-two share 0.30, smallest sampling "
        "probability about 0.04) for the mean under an additive shift of +0.5, with a logistic "
        "outcome model correct for the law, the known dose density on 320 bins, and a "
        "phase-one regression that is a degree-2 least-squares pipeline "
        "(make_pipeline(PolynomialFeatures(2), LinearRegression())). A learned dose density is "
        "not covered."
    ),
    "case_cohort": (
        "Measured at a cohort of n = 4,000 on one case-cohort law (prevalence 0.15, every case "
        "sampled, controls sampled at a mean rate of 0.25 on a phase-one covariate, a "
        "confounder recorded on phase two only) for the ATE, with logistic outcome and "
        "treatment models correct for the law, and a phase-one regression that is a degree-2 "
        "least-squares pipeline (make_pipeline(PolynomialFeatures(2), LinearRegression()))."
    ),
}
#: The sampling routes of the support rows: a declared probability is known, a fitted one adds
#: the sampling model's score to the curve. Each route lists the augmented arms that measured it.
ROW_ROUTES: dict[str, tuple[str, ...]] = {
    "declared": ("declared",),
    "fitted": ("parametric", "booster"),
}
ROUTE_LIMITS = {
    "declared": "The sampling probability is declared (sampling_probability=).",
    "fitted": (
        "The sampling probability is fitted. The study measured two sampling learners on the "
        "phase-one variables and the outcome: an unpenalized LogisticRegression, correct for "
        "the design, and a regularized HistGradientBoostingClassifier (max_depth 2, learning "
        "rate 0.05, 200 iterations, l2 1.0). The booster arm exercises the estimator with an "
        "adaptive learner and certifies no learner class or settings. The interval assumes a "
        "sampling fit that meets the rate condition, which the analyst checks for the learner "
        "chosen."
    ),
}


def row_id(family: str, route: str) -> str:
    """The support row id of one family and sampling route."""
    return f"T-two-phase-tmle.{family.replace('_', '-')}.{route}"


def support_rows() -> tuple[Any, ...]:
    """The support rows a passing reading adds, declared before any run: one per family and route.

    Each is built from its family's augmented key: the two-phase weighting, a binary outcome,
    in-sample fitting and the sampling route (``sampling="declared"`` or ``"fitted"``); on the
    shift family the density route with the known density (``density_learner_family="known"``),
    on the case-cohort family a binary treatment. No row names a learner class (X129: no row
    certifies a nuisance learner). Each row lists the cells of its route's arms
    (:data:`ROW_ROUTES`), and its limits name what the study measured (:data:`ROW_LIMITS`,
    :data:`ROUTE_LIMITS`). ``test_two_phase_tmle_design`` checks that each augmented arm matches
    its own route's row alone and that the reweighted and complete-case arms match none.
    """
    from cleverly._support_rows import point_row

    keys: dict[str, dict[str, Any]] = {
        "shift": {
            "families": ("P7",),
            "treatment": ("continuous",),
            "options": {"ratio": "density", "density_learner_family": "known"},
        },
        "case_cohort": {"families": ("P1",), "treatment": ("binary",)},
    }
    rows = []
    for family in law.FAMILIES:
        for route, arms in ROW_ROUTES.items():
            key = keys[family]
            rows.append(
                point_row(
                    row_id(family, route),
                    [SLUG],
                    outcome=("binomial",),
                    weighting="two_phase",
                    cells=[cell_label(f"augmented_{arm}", family) for arm in arms],
                    limits=[ROW_LIMITS[family], ROUTE_LIMITS[route]],
                    **{**key, "options": {**key.get("options", {}), "sampling": route}},
                )
            )
    return tuple(rows)


#: The per-draw columns beside the shared schema.
HARNESS_COLUMNS = (*law.HARNESS, *law.NUISANCE)
HARNESS_ARTIFACT = "harness.csv.gz"

FAILURE_BOUND = 0.01

STUDY = StudyRecord(
    name="The augmented two-phase TMLE",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "two_phase_tmle",
    document="docs/technical-reference/method-evidence/two-phase-tmle.md",
    anchor="the-augmented-two-phase-tmle",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-two-phase-tmle",
    reference=None,
    pending_reference="txshift",
    pending_reason=(
        "R txshift 0.4.0 on the shift family's augmented_declared and augmented_parametric "
        "arms (X7 study S3), a reference-only run on the local queue; it blocks nothing and "
        "lands in a later change."
    ),
    comparison="matching implementation",
    # The pending txshift side takes its bound before its first run (RM39b2).
    failure_bound={"cleverly-two-phase-tmle": FAILURE_BOUND, "txshift": FAILURE_BOUND},
    modules=(
        "tests/studies/two_phase_tmle.py",
        "tests/studies/two_phase_tmle_properties.py",
        "tests/studies/two_phase_tmle_pilot.py",
        "tests/studies/_two_phase_tmle_law.py",
        "tests/studies/mtp_study_tools.py",
        "src/cleverly/estimators/two_phase.py",
        "src/cleverly/estimators/tmle.py",
        "src/cleverly/learners/density.py",
        "src/cleverly/interventions/policy.py",
        "src/cleverly/_support.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.two_phase_tmle",
    properties_module="tests.studies.two_phase_tmle_properties",
    property_cells=PROPERTY_CELLS,
    efficiency_bounds=EFFICIENCY_BOUNDS,
    calibration_efficiency_ratio=False,
    bias_row_families=frozenset({BIAS}),
    publication_policy="gated",
    extra_artifacts=(HARNESS_ARTIFACT,),
)

CONFIGURATION = {
    "laws": {
        "shift": (
            "W1 ~ N(3, 1), W2 ~ Bern(0.6), W3 ~ Bern(0.3), A | W ~ N(2 (W2 + W3), 1), "
            "Y | A, W ~ Bern(expit(s - A)), s = (W1 + W2 + W3) / 3; "
            f"C | W, Y ~ Bern(expit({law.SHIFT_ALPHA} + s + Y)); V = (W, Y)"
        ),
        "case_cohort": (
            "W1 ~ N(0, 1), W2 ~ Bern(0.5) (phase two), A | W ~ Bern(expit(-0.2 + 0.5 W1 + "
            f"0.6 W2)), Y | A, W ~ Bern(expit({law.CASE_GAMMA} + 0.8 A + 0.7 W1 + 0.8 W2)); "
            f"cases certain, controls C ~ Bern(expit({law.CASE_ALPHA} + {law.CASE_BETA} W1)); "
            "V = (W1, Y)"
        ),
    },
    "targets": dict(law.ESTIMAND),
    "truths": dict(law.TRUTH),
    "outcome_learner": "LogisticRegression(C=inf) on [A, W]",
    "treatment_learner": {
        "shift": f"OracleDoseDensity(bin_edges(A on phase two, {law.DENSITY_BINS}))",
        "case_cohort": "LogisticRegression(C=inf) on W",
    },
    "phase_one_learner": "make_pipeline(PolynomialFeatures(2), LinearRegression())",
    "sampling_routes": {
        "declared": "sampling_probability='pi' (the true pi)",
        "parametric": "LogisticRegression(C=inf) (on V; controls on W1 on the case-cohort family)",
        "booster": f"HistGradientBoostingClassifier({law.BOOSTER}, random_state=<fit seed>)",
    },
    "arms": list(law.ARMS),
    "fit_seed": "stream_seed(record, 'fit_seed', 'primary', family, replicate)",
    "exact": {
        "efficient_sd": dict(EFFICIENT_SD),
        "reweighted_sd": dict(REWEIGHTED_SD),
        "parametric_sd": dict(PARAMETRIC_SD),
        "parametric_se_ratio": dict(PARAMETRIC_SE_RATIO),
        "complete_case_limit": dict(COMPLETE_CASE_LIMIT),
        "complete_case_bias": dict(COMPLETE_CASE_BIAS),
    },
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary cohort from an explicit seed, and every label's truth."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{SLUG} has no scenario {scenario!r}")
    truths = dict.fromkeys(SCENARIOS[scenario], law.TRUTH[scenario])
    return law.draw(scenario, n, seed), truths


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario``, from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def arm_row(
    result: Any,
    readings: dict[str, float],
    arm: str,
    where: tuple[str, int, int],
    record: StudyRecord,
) -> dict[str, Any]:
    """The primary row of one arm's fit."""
    family, replicate, n = where
    estimate = result.estimates[law.ESTIMAND[family]]
    std_error, low, high = reported_inference(estimate)
    truth = law.TRUTH[family]
    return {
        "implementation": record.implementation,
        "scenario": family,
        "replicate": replicate,
        "n": n,
        "estimand": label(arm, family),
        "truth": truth,
        "estimate": float(estimate.psi),
        "inference_estimate": float(estimate.psi),
        "std_error": std_error,
        "ci_lower": low,
        "ci_upper": high,
        "inference_scale": "identity",
        "covered": int(low <= truth <= high),
        "initial_estimate": math.nan,
        **{column: readings[column] for column in HARNESS_COLUMNS},
    }


def _primary(
    record: StudyRecord, key: tuple[str, int, int], frame: pd.DataFrame
) -> list[dict[str, Any]]:
    family, replicate, _ = key
    seed = stream_seed(record, "fit_seed", "primary", family, replicate)
    rows = []
    for arm in PRIMARY_ARMS:
        result, readings = law.fit(arm, family, frame, seed)
        readings |= law.nuisance_error(arm, family, result, frame, seed)
        rows.append(arm_row(result, readings, arm, key, record))
    return rows


def _sample(record: StudyRecord, key: tuple[str, int, int]) -> pd.DataFrame:
    family, replicate, size = key
    return law.draw(family, size, replicate_seed(record, family, replicate))


def draw_and_fit(
    *, replicates: int, n: int, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY
) -> replication.PhaseResult:
    """Draw and fit every primary replication of ``record``, with its harness columns."""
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
    return replication.result(outcomes, rows.loc[:, [*REPLICATE_COLUMNS, *HARNESS_COLUMNS]])


def extra_artifacts(rows: pd.DataFrame) -> dict[str, Any]:
    """The harness columns of every primary replication and arm.

    A reference-only run (the txshift comparator, X7 study S3) reuses the committed subject
    rows, which carry no harness columns, and fits nothing of the subject: it writes the
    committed harness back unchanged.
    """
    if not set(HARNESS_COLUMNS) <= set(rows.columns):
        return {HARNESS_ARTIFACT: pd.read_csv(STUDY.artifact(HARNESS_ARTIFACT))}
    columns = ["scenario", "replicate", "estimand", *HARNESS_COLUMNS]
    return {
        HARNESS_ARTIFACT: rows.loc[:, columns].sort_values(
            ["scenario", "replicate", "estimand"], ignore_index=True
        )
    }


#: The pending txshift comparator's run (X7 study S3): every shift draw, two arms.
COMPARATOR_DECLARATION: dict[str, Any] = {
    "reference_replicates": {"shift": PRIMARY_REPLICATES},
    "reference_scenarios": {
        "shift": tuple(label(arm, reference_.FAMILY) for arm in reference_.ARMS)
    },
}
#: The comparator's declared environment: no mutation (the smoke's controls set one).
REFERENCE_ENVIRONMENT = reference_.ENVIRONMENT
#: The comparator's pins, for the manifest's ``generated_with.reference`` block.
REFERENCE_METADATA = {
    "txshift_version": "0.4.0",
    "txshift_tarball_sha256": "b7d06e0dafcc0aecfececf70a794421d76968290d061453b43f25f737d15bc90",
    "r_base_image": (
        "rocker/r-ver:4.5.2@sha256:fd4ccdd3a4a6f7ef805e2daeee2a0fe3bf126bc231f36351223baecf5a595a4c"
    ),
    "reference_construction": (
        "txshift tmle, first loop pass (.iter_res[1, ], max_iter=10), eif_reg_type='glm', "
        "ipcw_efficiency=TRUE; external sampling "
        "probability (the arm's bounded pi), external law dose density (scaled past est_Hn's "
        "floor), glm outcome Y ~ A + W1 + W2 + W3, V = the distinct degree-2 columns of "
        "(W1, W2, W3, Y)"
    ),
}


def reference_sample(scenario: str, n: int, replicate: int) -> ReferenceSample:
    """The R ``txshift`` input of one paired replicate, from this record's seed stream."""
    labels = tuple(label(arm, reference_.FAMILY) for arm in reference_.ARMS)
    return reference_.sample(STUDY, scenario, n, replicate, labels)

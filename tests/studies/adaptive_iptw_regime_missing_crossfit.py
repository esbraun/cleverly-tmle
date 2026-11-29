r"""Declared evidence for the cross-fitted ``AdaptiveIPTW`` regime with missing data (X81 (b)).

**Status: registered.**  The declared run passed every primary and property row, and the
support rows ``AI.points_regime_missing.cross_fit`` and
``AI.points_regime_missing_treatment.cross_fit`` cite its cells.

The subject is :class:`~cleverly.estimators.AdaptiveIPTW` with a known deterministic or
stochastic regime, ``delta=`` (and ``treatment_delta=``) and ``cross_fit=True``.  The key is the
composite indicator :math:`\Delta_A \Delta 1\{A = d(W)\}` (S9 and S3), or one composite arm key
per arm with the target :math:`g^*(a \mid W) Y` (S11), on the fold-wise construction of S5
(``docs/technical-reference/adaptive-iptw.md``).  Every response and recording factor is
estimated, so no key is H2.  The status is ``estimated_mechanism_plugin`` and the study reads
**points only**: bias rows, a targeted necessity row and its untargeted control.  No interval
ships, so the study has no calibration cell and needs no linear-remainder cell.

=========================  =======  ===  ======================================================
scene                      n        R    fits and cells
=========================  =======  ===  ======================================================
``rm_crossfit``            3,000    800  law C ``l1`` (missing outcome), the rule ``d`` and the
                                         tilt ``s``.  (i) saturated factor learners:
                                         ``bias/{ey_d,ey_s,ate_s_vs_d}__regime_missing_crossfit``.
                                         (ii) the rule-aligned perturbation of the in-sample
                                         ``rm`` scene: ``targeting_necessity/rm_cf_d__targeted``
                                         (positive) and ``rm_cf_d__untargeted`` (control)
``ma_regime_crossfit``     7,000    800  law MA (missing treatment and outcome), the rule ``d``,
                                         saturated factor learners:
                                         ``bias/ey_d__regime_missing_treatment_crossfit``
=========================  =======  ===  ======================================================

Each size is the gate study's sibling scene (``N_RM`` and ``N_MA_CF`` of
:mod:`tests.studies.canonical_adaptive_iptw`).  The necessity row reads the same perturbed fit as
the gate's in-sample ``rm_d`` necessity row, so those two readings are comparable.  The bias rows
read the saturated fit (i), and the gate's in-sample ``ey_d__insample_regime_missing`` row reads
the perturbed fit, so those two are not.  ``N_MA_CF`` is
the size at which the gate's identifiability item finds every leave-two-out complement of law
MA holding every class of the three factors, and the regime key reads the same factor fits.
Every fit takes the gate's construction (:func:`~tests.studies.canonical_adaptive_iptw._estimator`):
the ``DesignBasisGLM`` reduced regression, ``g_bounds=(0.01, 0.99)``, ``tol=1e-8``,
``max_iter=100`` and ten folds.

**The control.**  ``rm_cf_d__untargeted`` targets the failure "the targeting does nothing on a
cross-fitted composite regime".  The perturbation moves the fitted logit by
:math:`2 n^{-1/3} (2 d(W) - 1)` with the *declared* ``n``, so a fold's learner, trained on the
rows outside one or two folds, converges to the same perturbed mechanism as the in-sample
learner.  To first order the untargeted displacement is then the exact-law displacement of the
in-sample ``rm`` spec, 1.110 targeted SDs.  The design test
(``tests/unit/test_adaptive_iptw_regime_missing_crossfit_design.py``) computes it, the targeted
bias, the control's power and every pass probability from the law.

The first-order value is not the cross-fitted one.  On 40 paired draws (the design review of
X81 PR 2), the cross-fitted mean untargeted-minus-targeted difference is -0.0206 and the in-sample
one on the same frames and seeds is -0.0217, each within 0.0002; the gap is the Jensen term of
the held-out :math:`1/\hat g`.  Their ratio is :data:`MEASURED_RATIO` (0.9475 ± 0.0038).  Scaled
by the gate's committed in-sample reading (:data:`GATE_INSAMPLE_DISPLACEMENT`, 1.132 at
``R = 800``, SE 0.028), the expected cross-fitted displacement is :data:`MEASURED_DISPLACEMENT`
± :data:`MEASURED_DISPLACEMENT_SE`, 1.073 ± 0.027, a margin of 0.07 SD over the 1.0 floor with a
one-sided 95% lower bound of 1.03.  The uncertainty of the prediction is the size of the study's
own estimation SD.

The population model's untargeted SD (1.235 targeted SDs) and paired variance (0.473) treat
:math:`\hat g` as fixed, so they are conservative upper bounds.  The gate's committed in-sample
``rm_d`` rows give an SD ratio of 0.943 and a paired variance of 0.0042, and the cross-fitted
probe gives :data:`MEASURED_SD_RATIO` and :data:`MEASURED_PAIRED_VARIANCE`.  The declared
control ``b`` of 0.899 lies below the measured one (about 1.13); the consistent bound is 0.869.
The sizing rule reads the measured displacement beside the model's paired variance: the floor
holds with 0.978 at ``R = 800`` and 0.923 at 400, a bound because the variance is.  At the
measured paired variance the point value gives 0.997, and the predictive probability, which
carries the 0.027 SE of the displacement, gives 0.972.

**A red displacement stays a defect suspect.**  With no defect, a red has predictive probability
about 0.03 (0.028; 0.003 at the point value 1.073).  Near the floor the SD of the estimate is
0.025, so the 99% interval of any red ends below 1.065: it excludes the point prediction, but
not its lower bound 1.03, so a clause excusing a red whose interval reaches the prediction's
lower bound would fire.  It is still not declared, on merit.  Such a clause would excuse every
red reading above about 0.97, and that is where a defect that removes a tenth of the
displacement (a fold that drops the perturbation, say) reads: it would excuse such a defect's
red with probability about 0.41, some fifteen times the at most 0.028 false-suspect rate it
saves.  A defect suspect is diagnosed anyway (paired arms on fresh seeds); one with no defect
found is a design red, rerun under a fresh declaration that records the corrected prediction,
never an owner row.  The rerun changes only the law's perturbation, so that the corrected
prediction clears the floor; the floor and ``R`` stay fixed.  So the cost of the strict reading is a cheap diagnosis 3% of the time.

**The primary** is the saturated fit of ``rm_crossfit`` on its own seeds, point only, at 1,000
replications (the project's floor for a primary).

**Comparator.**  None: ``drtmle`` 1.1.2 has no regime key.  The record declares
``reference=None`` and writes an empty equivalence artifact.

**Publication policy** is ``reporting``, as for the gate study.  :data:`RED_READING` is the
reading of a red row, declared before any run.
"""

from __future__ import annotations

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
SLUG = "adaptive-iptw-regime-missing-crossfit"
SEED = 20268102
RESAMPLING_SEED = 2026810201
FAILURE_BOUND = 0.01

#: The sizes: the gate's sibling scenes.
N_RM = gate.N_RM
N_MA = gate.N_MA_CF
#: The replication count of every scene, which the design test computes: the smallest multiple
#: of :data:`R_STEP` at which every row passes with probability 0.90, the five verdict rows
#: together with probability 0.95, and the displacement reaches its floor with probability 0.95.
R_STEP = 400
R_SCENE = 800
#: The primary's count, the project's floor for a primary.
PRIMARY_REPLICATES = 1_000

#: The single-thread seconds of each fit, measured at the declaration (the median of five
#: draws on a 4-vCPU cloud machine), and the declared budget: 1.5 times the work, rounded up
#: to a tenth of a CPU-hour.  The design test recomputes the budget from these numbers.
FIT_SECONDS: dict[str, float] = {"rm_cf": 0.44, "rm_cf_perturbed": 0.51, "ma_regime_cf": 0.89}
BUDGET_CPU_HOURS = 0.8

#: The design review's paired probe of fit (ii), cross-fitted (40 draws on the declared frames
#: and seeds): the expected displacement in targeted SDs, the untargeted-to-targeted SD ratio and
#: the paired variance in targeted SD^2.  The design test reads them beside the population
#: model's first-order displacement and its upper bounds.  The displacement is the probe's
#: cross-fitted to in-sample ratio times the gate's committed in-sample reading of ``rm_d`` at
#: ``R = 800`` (the delta-method SE of each beside it), and its SE carries both.
MEASURED_RATIO = 0.9475
MEASURED_RATIO_SE = 0.0038
GATE_INSAMPLE_DISPLACEMENT = 1.132
GATE_INSAMPLE_PAIRED_VARIANCE = 0.0042
MEASURED_DISPLACEMENT = 1.073
MEASURED_DISPLACEMENT_SE = 0.027
MEASURED_SD_RATIO = 0.947
MEASURED_PAIRED_VARIANCE = 0.0037

RM_KEYS = gate.RM_KEYS
MA_KEYS = gate.MA_REGIME_KEYS


# --------------------------------------------------------------------------------------- fits


def fit_rm_crossfit(frame: pd.DataFrame, n: int, seed: int, *, perturbed: bool = False) -> Any:
    """Law C ``l1``, the regimes ``d`` and ``s``, cross-fitted with a missing outcome.

    ``perturbed`` fits the treatment factor with the rule-aligned perturbation of the gate's
    in-sample ``rm`` scene; otherwise both factors are saturated.
    """
    treatment = (
        gate.laws.CellFrequency(shift=gate._rule_shift, size=2.0, n=n)
        if perturbed
        else gate.laws.CellFrequency()
    )
    return (
        gate._estimator(
            gate.DEGREE["rm"],
            treatment=treatment,
            missingness=gate.laws.CellFrequency(),
            seed=seed,
            interventions=gate.rm_regimes(),
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["W"], delta="Delta")
        .single()
    )


def fit_ma_crossfit(frame: pd.DataFrame, n: int, seed: int) -> Any:
    """Law MA, the rule ``d``, cross-fitted with a missing treatment and a missing outcome."""
    del n
    return (
        gate._estimator(
            gate.DEGREE["ma"],
            treatment=gate.laws.CellFrequency(),
            missingness=gate.laws.CellFrequency(),
            seed=seed,
            interventions=gate.ma_regimes(),
        )
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W"],
            delta="Delta",
            treatment_delta="DeltaA",
        )
        .single()
    )


#: Fit name -> ``fit(frame, n, seed)``.
FITS: dict[str, Callable[[pd.DataFrame, int, int], Any]] = {
    "rm_cf": fit_rm_crossfit,
    "rm_cf_perturbed": lambda f, n, s: fit_rm_crossfit(f, n, s, perturbed=True),
    "ma_regime_cf": fit_ma_crossfit,
}


# ------------------------------------------------------------------------------------- scenes

SCENES: dict[str, gate.Scene] = {
    scene.name: scene
    for scene in (
        gate.Scene("rm_crossfit", "rm", N_RM, R_SCENE, ("rm_cf", "rm_cf_perturbed")),
        gate.Scene("ma_regime_crossfit", "ma", N_MA, R_SCENE, ("ma_regime_cf",)),
    )
}

#: The necessity row: the targeted rule mean of fit (ii) beside its untargeted mean.
NECESSITY_LABELS: dict[str, tuple[str, str, str, str]] = {
    # label -> (scene, fit, key, law)
    "rm_cf_d": ("rm_crossfit", "rm_cf_perturbed", "ey_regime[d]", "rm"),
}
NECESSITY_THRESHOLD = gate.NECESSITY_THRESHOLD


def _bias(cell: str, scene: str, fit: str, keys: tuple[str, ...]) -> list[gate.Reader]:
    return [
        gate.Reader("bias", f"{gate.label_of(key)}__{cell}", "positive", scene, fit, key)
        for key in keys
    ]


def _necessity() -> list[gate.Reader]:
    out = []
    for label, (scene, fit, key, _) in NECESSITY_LABELS.items():
        out.append(
            gate.Reader("targeting_necessity", f"{label}__targeted", "positive", scene, fit, key)
        )
        out.append(
            gate.Reader(
                "targeting_necessity",
                f"{label}__untargeted",
                "control",
                scene,
                fit,
                key,
                kind="untargeted",
            )
        )
    return out


READERS: tuple[gate.Reader, ...] = (
    *_bias("regime_missing_crossfit", "rm_crossfit", "rm_cf", RM_KEYS),
    *_bias("regime_missing_treatment_crossfit", "ma_regime_crossfit", "ma_regime_cf", MA_KEYS),
    *_necessity(),
)


def property_cells() -> dict[str, tuple[str, ...]]:
    """The cells the committed property summary must contain, by family."""
    cells: dict[str, list[str]] = {}
    for reader in READERS:
        names = cells.setdefault(reader.family, [])
        if reader.cell not in names:
            names.append(reader.cell)
    return {family: tuple(names) for family, names in cells.items()}


PROPERTY_CELLS = property_cells()

#: The reading of a red row, declared before any run (plan section 5.2 and the gate's reading).
RED_READING: dict[str, str] = {
    "primary": "a red primary row blocks the merge and gets a diagnosis",
    "bias": (
        "a red positive bias row is a finite-sample red only when the 99% interval of its "
        "standardized bias contains the design-predicted b (0 for the saturated factor "
        "learners, whose limit is the law), the other rows of its scene are consistent with "
        "their own b, and the diagnosis finds no defect; it then goes to reporting with an owner"
    ),
    "necessity": (
        "the targeted row reads as a bias row; a red displacement, or an untargeted control "
        "that does not fail, is a defect suspect and never a finite-sample red. The measured "
        "displacement is 1.073 +/- 0.027 (the in-sample reading at R = 800), so with no defect "
        "a red has predictive probability about 0.03 (0.003 at the point value); the 99% "
        "interval of a red excludes the point prediction but not its lower bound 1.03. The "
        "suspect is diagnosed on paired arms with fresh seeds; with no defect found it is a "
        "design red, rerun under a fresh declaration that changes only the law's perturbation, with "
        "the floor and R fixed, never an owner row"
    ),
    "control": (
        "a control that does not fail is a defect suspect in the instrument, never a "
        "finite-sample red"
    ),
}

# --------------------------------------------------------------------------------------- record

PRIMARY_SCENARIO = "regime_missing_crossfit"
PRIMARY_N = N_RM

STUDY = StudyRecord(
    name="Cross-fitted adaptive-propensity IPTW regimes with missing data",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "adaptive_iptw_regime_missing_crossfit",
    document="docs/technical-reference/method-evidence/adaptive-iptw-regime-missing-crossfit.md",
    anchor="cross-fitted-adaptive-propensity-iptw-regimes-with-missing-data",
    scenarios={PRIMARY_SCENARIO: RM_KEYS},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    nuisance_count=1,
    margins=Margins(),
    implementation=IMPLEMENTATION,
    reference=None,
    calibration_efficiency_ratio=False,
    point_only_scenarios=frozenset({PRIMARY_SCENARIO}),
    failure_bound={IMPLEMENTATION: FAILURE_BOUND},
    modules=(
        "tests/studies/adaptive_iptw_regime_missing_crossfit.py",
        "tests/studies/adaptive_iptw_regime_missing_crossfit_properties.py",
        "tests/studies/canonical_adaptive_iptw.py",
        "tests/studies/adaptive_iptw_properties.py",
        "tests/studies/adaptive_iptw_laws.py",
        "tests/studies/multi_arm_common.py",
        "tests/studies/mar_arm_indexed_laws.py",
        "tests/studies/weighted_point_common.py",
        "tests/studies/clustered_unequal_laws.py",
        "tests/studies/stratified_law.py",
        "tests/studies/point_study_helpers.py",
        "tests/discrete_law_composite.py",
        "tests/discrete_law_mar.py",
        "tests/discrete_law_multi.py",
        "src/cleverly/estimators/iptw.py",
        "src/cleverly/estimators/reduced.py",
        "src/cleverly/estimators/composite.py",
        "src/cleverly/estimators/_nuisance.py",
        "src/cleverly/fluctuation/mechanism.py",
        "src/cleverly/fluctuation/_score.py",
        "tests/studies/evidence/inference.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.adaptive_iptw_regime_missing_crossfit",
    properties_module="tests.studies.adaptive_iptw_regime_missing_crossfit_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="reporting",
)

CONFIGURATION = {
    "estimator": "AdaptiveIPTW",
    "form": "targeted",
    "reduced_outcome_learner": "unpenalized logistic (least squares for a stochastic-regime key) "
    "on a polynomial of logit(g), degree per law",
    "degree": {"rm": gate.DEGREE["rm"], "ma": gate.DEGREE["ma"]},
    "g_bounds": list(gate.G_BOUNDS),
    "tolerance": gate.TOL,
    "max_iter": gate.MAX_ITER,
    "n_folds": gate.N_FOLDS,
    "folds": "the package's random partition, random_state from the replication seed",
    "sizes": {"rm": N_RM, "ma": N_MA},
    "replicates_by_scene": {name: scene.replicates for name, scene in SCENES.items()},
    "primary_replicates": PRIMARY_REPLICATES,
    "budget_cpu_hours": BUDGET_CPU_HOURS,
    "red_reading": dict(RED_READING),
    "reference": "none: drtmle 1.1.2 has no regime key",
}


# ----------------------------------------------------------------------------- primary phase


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One draw of the primary scenario with its exact truths."""
    del scenario
    every = gate.truths("rm")
    return gate.draw_frame("rm", n, seed), {name: every[name] for name in RM_KEYS}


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
    result = fit_rm_crossfit(frame, n, replicate_seed(STUDY, scenario, replicate))
    return primary_rows(
        result=result,
        truth=truth,
        implementation=IMPLEMENTATION,
        scenario=scenario,
        replicate=replicate,
        estimands=RM_KEYS,
        initials={key: gate.untargeted_value(result, key) for key in RM_KEYS},
        n=n,
    )


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Every replication of the primary scenario: the saturated fit of law C ``l1``."""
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
    every = gate.truths("rm")
    return {PRIMARY_SCENARIO: {name: every[name] for name in RM_KEYS}}


__all__ = [
    "FITS",
    "PROPERTY_CELLS",
    "READERS",
    "SCENES",
    "STUDY",
    "draw_and_fit",
]

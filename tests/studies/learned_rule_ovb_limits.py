r"""Registered evidence for the confidence limits of the learned-rule omitted-variable bounds.

X11 part (n2) gives the omitted-variable bound of a learned-rule value, and of the value of the
optimal rule, one-sided confidence limits on the fold-norm scale
:math:`\bar\nu = \sum_v\omega_v\hat\nu_v`, and on the optimal value's upper side the exact
known scale or the majorant :math:`M` (plan ``rows/X11/plan-n2.md`` rev 5, section 5, in the
plans repository). This study measures them. Each row reads one end of one bound as an
estimate of its per-draw target, with the standard error of that end's own curve, as
``ovb-limit-coverage`` does; the limit read at that standard error reproduces the reported
one-sided limit to ``1e-10`` (:func:`~tests.studies._learned_rule_ovb_limits_law.end_reading`).

====  ==========  ==========================================================  =========
cell  role        fit (:mod:`tests.studies._learned_rule_ovb_limits_law`)    rows
====  ==========  ==========================================================  =========
S1    gated       fold-evaluated, V = 10, estimated logistic ``g``             2
S2    gated       the stacked report                                          2
S3    gated       the mean over five splits                                   2
S4    gated       ``strata=["S"]``, V = 5: three strata and the marginal      8
S5    gated       ``intermediate="Z"``: both levels                          4
S6    gated       ``interventions=[Static(0), NaturalCourse()]``              6
S7    gated       ``ey_optimal_rule``, known ``g``                            2
S8    reporting   three arms                                                  2
S9    reporting   ``ey_optimal_rule``, estimated ``g``                        2
S10   reporting   ``ey_optimal_rule``, ``cross_fit=False``                    2
====  ==========  ==========================================================  =========

A cell gates only when the estimate it bounds reads supported, because a limit's label is never
better than its estimate's. S8 to S10 bound estimates that read
experimental, so they report and add no registry row. S1 to S6 gated when the study ran; their
estimates have read experimental since X332, so their rows license no limit now. Every target varies by replication: it
is :math:`\theta_n \pm S\sigma_0\bar\nu_n` at the fit's own fold rules, refit and checked on
every row, and on the optimal value's upper side :math:`\theta_s + S\sigma_0\nu_{\sup}` (S7) or
:math:`\theta_s + S\sigma_0\sqrt M` (S9, S10).

The primary phase reads the 22 gated rows outside S5 at the calibration strengths on
:data:`PRIMARY_REPLICATES` = 4,000 draws per cell, the property phase's count, and its rows read
the shared performance tests (bias leg, coverage floor, SE sanity band). S5 has none, since a
primary row has no withheld form for its refusals; its gate is the property phase. The
property families, their sizes and their verdicts are in
:mod:`tests.studies.learned_rule_ovb_limits_properties`.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _learned_rule_ovb_limits_law as law
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

base = law.base

#: The primary draws per gated cell: the property phase's 4,000. The shared driver gates the
#: primary performance tests, whose bias leg is the calibration family's 99% Student interval
#: inside 0.25 SD; at 1,200 draws a row with a second-order bias of 0.15 SD, which the
#: property rule passes with 0.9999 at 4,000, would pass with 0.81 (design review M2). At the
#: same count the two gates tolerate the same bias, and the design test's family product
#: counts the primary legs.
PRIMARY_REPLICATES = 4_000
PRIMARY_N = law.N
#: The seed root: the first root of a scan from ``20400000`` (the resampling seed one above it)
#: whose sample seeds, primary, property, the pilot's first three blocks per cell and the smoke
#: record's, equal no sample seed of another X11 study under the run form
#: (``learned_rule_run.declared_sample_seeds``), no committed X11 pilot's seed, no other X11
#: study's smoke seed, nor one another (``test_learned_rule_ovb_limits_design``). About 82,500
#: seeds against 643,000 expect 13 coincidences at a random root, so the root was searched for,
#: on seeds alone, before any draw.
SEED = 20891284
RESAMPLING_SEED = 20891285

#: The gated cells the primary phase draws. S5 is not one: its level ``z = 0`` refuses its
#: limits on about 5% of fits, a primary row has no withheld form, and a refusal there would
#: be a recorded failure above the failure bound. Its gate is the property phase, which reads
#: refusals as withheld rows against
#: :data:`~tests.studies._learned_rule_ovb_limits_law.REFUSAL_BOUNDS`.
PRIMARY_CELLS = tuple(cell for cell in law.GATED if cell != "S5")

#: Every primary cell's rows, ``<parameter>_<end>``.
SCENARIOS = {scenario: law.row_labels(scenario) for scenario in PRIMARY_CELLS}

#: Every cell's rows, the reporting cells' too.
ROWS = {scenario: law.row_labels(scenario) for scenario in law.SCENARIOS}

#: The positive arm's cell suffix, and the inflated standard-error control's.
POSITIVE = "declared"
INFLATED = "inflated_se_control"

#: The necessity family's control arm.
CONTROL = "control"

#: The property families (plan section 5.2 and 5.4).
CALIBRATION_FAMILY = "interval_calibration"
NECESSITY_FAMILY = "rule_bound_necessity"
REPORTING_NECESSITY_FAMILY = "reporting_necessity"
EXACT_FAMILY = "exact_endpoint_coverage"
GAP_FAMILY = "fold_norm_gap"

#: The diagnostic families, which publish their readings and state no verdict.
DIAGNOSTIC_FAMILIES = (REPORTING_NECESSITY_FAMILY, EXACT_FAMILY, GAP_FAMILY)


def necessity_labels(controls: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]]) -> tuple:
    """``<scenario>_<parameter>_<end>_<control>`` of every pair ``controls`` declares."""
    return tuple(
        f"{scenario}_{label}_{end}_{control}"
        for control, (scenario, labels, ends) in controls.items()
        for label in labels
        for end in ends
    )


NECESSITY_LABELS = necessity_labels(law.CONTROLS)
REPORTING_NECESSITY_LABELS = necessity_labels(law.REPORTING_CONTROLS)

#: The gap diagnostic's two readings of each end: the limit against the fold-norm target and
#: against the exact endpoint.
GAP_READINGS = ("fold_norm", "exact")

PROPERTY_CELLS = {
    CALIBRATION_FAMILY: tuple(
        f"{scenario}_{row}__{kind}"
        for scenario, rows in ROWS.items()
        for row in rows
        for kind in (POSITIVE, INFLATED)
    ),
    NECESSITY_FAMILY: tuple(
        f"{label}__{arm}" for label in NECESSITY_LABELS for arm in (POSITIVE, CONTROL)
    ),
    REPORTING_NECESSITY_FAMILY: tuple(
        f"{label}__{arm}" for label in REPORTING_NECESSITY_LABELS for arm in (POSITIVE, CONTROL)
    ),
    EXACT_FAMILY: tuple(
        f"{scenario}_{row}__exact" for scenario, rows in ROWS.items() for row in rows
    ),
    GAP_FAMILY: tuple(
        f"{gap}_value_{end}__{reading}"
        for gap in law.GAP_LAWS
        for end in law.ENDS
        for reading in GAP_READINGS
    ),
}

#: The registry rows the registering change adds, declared before any run (plan section 4.6
#: and 5.5): one ``ovb_limit`` row per gated cell, keyed on the cell's bound features and limit
#: scale (:data:`~tests.studies._learned_rule_ovb_limits_law.FEATURES`). A cell's row is added
#: if, and only if, every verdict of its rows passes as declared: the primary performance
#: tests (S5 has none), its ``interval_calibration`` positives (SE-ratio band, coverage band
#: and bias equivalence on the reported limits, and the refusal rate below the cell's bound)
#: and inflated controls, the ``rule_bound_necessity`` family, and the failure accounting of
#: both phases. A registered row licenses the limits where the package reports them. S5's
#: sentence names the property phase (it has no primary phase), its refusal rate, and its
#: coverage conditional on a reported limit, by fold t-ratio bin. The reporting cells S8 to
#: S10 add none. A red row is read by :data:`RED_CELL_READINGS`.
LIMIT_ROWS = {
    scenario: {
        "features": tuple(sorted({f for row in law.FEATURES[scenario].values() for f in row})),
        "limit_scales": tuple(
            sorted({law.limit_scale(scenario, p) for p in law.PARAMETERS[scenario]})
        ),
    }
    for scenario in law.GATED
}

#: The red-cell readings, declared before the run (plan section 5.5). Each red row is
#: diagnosed first; a finite-sample reading moves the row to ``reporting`` with owner F27 in
#: the roadmap's Red-cell owners table and withholds its cell's registry row.
RED_CELL_READINGS = {
    "interval_calibration band": (
        "a finite-sample red only when the 99% interval of the SE ratio contains 1, the 99% "
        "Clopper-Pearson interval of the coverage contains 0.95, and the diagnosis finds no "
        "defect; any other red row is a defect suspect, diagnosed by paired arms on fresh seeds "
        "before any rerun of that cell alone"
    ),
    "interval_calibration bias": (
        "a defect suspect (a scale, share, fold-weight or centring error); a finite-sample red "
        "only when a paired diagnosis on fresh seeds at n = 8,000 shows the standardized bias "
        "falling at the rate of a second-order remainder (by about half or more) and finds no "
        "defect"
    ),
    "inflated_se_control": (
        "a harness defect, with no finite-sample reading: fix and rerun under a fresh "
        "declaration that records the change"
    ),
    "rule_bound_necessity control": (
        "a control that is not discriminated, or a least displacement below the threshold: a "
        "defect suspect in the component or the control, with no finite-sample reading"
    ),
    "rule_bound_necessity positive": (
        "a positive that is not equivalent: a defect suspect (a scale error moves the end by "
        "S sigma nu_bar times its relative size, 2.6 times as much at the necessity strength as "
        "at the calibration strength); a finite-sample red only when a paired diagnosis on "
        "fresh seeds at n = 8,000 shows the positive's standardized bias falling at the rate "
        "of a second-order remainder (by about half or more), the calibration bias leg of the "
        "same end passes, and the diagnosis finds no defect"
    ),
    "limit refusals": (
        "a refused limit is a withheld row of the property phase, and the bands read the "
        "reported limits only; a gated positive whose refusal rate's 99% upper bound reaches "
        "its cell's bound (0.12 for S5, 0.015 elsewhere) is red with no finite-sample reading: "
        "its registry row is withheld and the cell is redesigned under a fresh declaration. "
        "A refusal lowers its cell's requested count and is never a recorded failure. In the "
        "primary phase, which S5 does not have, a refusal is a recorded failure, read against "
        "the failure bound"
    ),
    "coverage just past the refusal cutoff": (
        "a gated positive whose (2, 3] fold t-ratio bin holds at least 300 draws is a suspect "
        "when the upper end of the bin's 95% Clopper-Pearson interval is below 0.935 for its "
        "two-sided coverage or below 0.95 for its one-sided coverage (near_cutoff_suspect, "
        "with the bounds in near_cutoff_coverage_upper95 and near_cutoff_one_sided_upper95). "
        "A suspect is specific to the bin when the 95% Newcombe interval of the bin's coverage "
        "minus the coverage of the cell's draws above 3, on the statistic that fired, lies "
        "below 0 (near_cutoff_specific). A specific suspect is a cutoff defect suspect: its "
        "registry row is withheld and the bin is diagnosed on fresh seeds. A diagnosis that "
        "does not reproduce the bin's shortfall restores the row; one that reproduces it, with "
        "or without a code defect, keeps the row withheld pending a redesign under a fresh "
        "declaration, as for a refusal rate over its bound. A suspect not shown specific to the "
        "bin is diagnosed by paired arms on fresh seeds at the declared count: its row is "
        "restored when the diagnosis passes the cell's coverage band and bias equivalence at "
        "the same margins (a shortfall the gate accepts), and withheld as a defect suspect "
        "when it fails either"
    ),
    "clamp": (
        "no verdict of its own: a clamped limit is read as the package reports it, and the "
        "clamp rate of every row is published; a gated row whose clamp rate exceeds 0.01 is "
        "diagnosed before the evidence page narrates it"
    ),
    "scale_ordering": "raises and stops the run: a truth defect, fixed before any rerun",
    "reporting and diagnostics": (
        "no verdict and no owner row; a reporting row whose calibration misses is diagnosed as "
        "a defect suspect before the evidence page narrates it, and an exact_endpoint_coverage "
        "row whose 99% lower bound is below 0.96 is investigated by a paired diagnosis first"
    ),
}

#: The truth-harness artifact: one row per primary replication and row.
HARNESS_ARTIFACT = "harness.csv.gz"

#: The harness columns of a primary row.
HARNESS_COLUMNS = (
    "rule_rows_checked",
    "solver_warnings",
    "fold_norm_gap",
    "exact_endpoint",
    "one_sided_limit",
    "clamped",
)

STUDY = StudyRecord(
    name="Learned-rule omitted-variable bound limits",
    slug="learned-rule-ovb-limits",
    artifacts=ROOT / "tests" / "canonical" / "learned_rule_ovb_limits",
    document="docs/technical-reference/method-evidence/learned-rule-ovb-limits.md",
    anchor="learned-rule-omitted-variable-bound-limits",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-learned-rule-ovb-limits",
    reference=None,
    failure_bound={"cleverly-learned-rule-ovb-limits": 0.01},
    modules=(
        "tests/studies/learned_rule_ovb_limits.py",
        "tests/studies/learned_rule_ovb_limits_properties.py",
        "tests/studies/_learned_rule_ovb_limits_law.py",
        "tests/studies/_learned_rule_law.py",
        "tests/studies/_learned_rule_stacked_law.py",
        "tests/studies/_learned_rule_compositions_law.py",
        "tests/studies/_learned_rule_split_mean_law.py",
        "tests/studies/_learned_rule_strata_law.py",
        "tests/studies/_fold_evaluated_strata_law.py",
        "tests/studies/_learned_rule_intermediate_law.py",
        "tests/studies/_learned_rule_optimal_law.py",
        "tests/studies/_learned_rule_arms_law.py",
        "tests/studies/fractional_glm.py",
        "src/cleverly/sensitivity/omitted_variable.py",
        "src/cleverly/sensitivity/_rule_bound.py",
        "src/cleverly/sensitivity/_limits.py",
        "src/cleverly/estimators/tmle.py",
        "src/cleverly/estimators/_nuisance.py",
        "src/cleverly/interventions/learned.py",
        "src/cleverly/inference/cluster.py",
        "src/cleverly/learners/crossfit.py",
        "src/cleverly/_support.py",
        "src/cleverly/validation/_interpretation.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.learned_rule_ovb_limits",
    properties_module="tests.studies.learned_rule_ovb_limits_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="gated",
    extra_artifacts=(HARNESS_ARTIFACT,),
    truth_varies_by_replicate=True,
)

CONFIGURATION = {
    "strengths": {
        "calibration": dict(zip(("cf_y", "cf_d", "rho"), law.CALIBRATION_STRENGTH, strict=True)),
        "necessity": dict(zip(("cf_y", "cf_d", "rho"), law.NECESSITY_STRENGTH, strict=True)),
    },
    "level": f"omitted_variable_bounds(..., level={law.LIMIT_LEVEL}): each one-sided limit is "
    "one end of the two-sided 95% interval a row writes",
    "fits": {
        "S1": "TMLE(learned_rule=LearnedRule(), n_folds=10, cv_evaluation=True, "
        "targeting_scheme='pooled', g_bounds='auto') on the RM30 non_exceptional law",
        "S2": "the same with cv_evaluation=False (_learned_rule_stacked_law, rows)",
        "S3": "the same with repeats=5 (_learned_rule_split_mean_law)",
        "S4": "_learned_rule_strata_law.fit at its unweighted bounded law: strata=['S'], V = 5",
        "S5": "_learned_rule_intermediate_law.fit: intermediate='Z', both levels",
        "S6": "the S1 fit with interventions=[Static(0), NaturalCourse()]",
        "S7": "_learned_rule_optimal_law.fit with the known g",
        "S8": "_learned_rule_arms_law.fit: three arms",
        "S9": "_learned_rule_optimal_law.fit with the estimated g",
        "S10": "the S1 fit with estimands=['ey_optimal_rule'], cross_fit=False, "
        "cv_evaluation=False",
    },
    "learners": "each law module's declared outcome and treatment learners",
    "primary_row": "estimate = one end's center, psi +/- S * (the end's bias scale); "
    "std_error = the SD of the end's curve under the cell's variance rule; interval = both "
    "one-sided limits about the center at that SE under the estimate's interval rule "
    "(bound_limits), the end's own side clamped at its point end, which reproduces the "
    "reported one-sided limit",
    "refusals": "read from SensitivityBounds.limit_refusal; a withheld property row "
    "(withheld=1, refusal=<key>) whose bands are not read, gated by each cell's refusal bound; "
    "a recorded failure (LimitRefused) in the primary phase",
    "clamp": "read from SensitivityBounds.limit_clamped, and required only where the rebuilt "
    "read lies inside the point end of a limit on a non-point scale",
    "refusal_bounds": dict(law.REFUSAL_BOUNDS),
    "truth": "per replication: refit every fold rule with the package's fit_on_rows, require "
    "the stored fold rule on every row, and integrate theta_n, sigma_0 and each fold rule's "
    "representer norm on the law module's own trapezoid grid; the upper end of the optimal "
    "value targets theta_s + S sigma_0 nu_sup (S7) or theta_s + S sigma_0 sqrt(M) (S9, S10)",
    "scale_ordering": f"nu_n <= nu_bar_n and nu2_sup <= M with the floor {law.ORDER_FLOOR}; "
    "a violation raises and stops the run",
    "fold_seed": "stream_seed(record, 'fold_partition', 'primary', scenario, replicate)",
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed; the truth depends on the fit, so none here."""
    if scenario not in ROWS:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    return law.draw(scenario, n, seed), {}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario``, from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def check_support(scenario: str, measured: law.Measured) -> None:
    """Stop the run when a cell's estimate does not read the label its role needs.

    The estimates of the cells in ``law.SUPPORTED`` read ``supported`` and every other cell's
    ``experimental`` at the declared configuration (plan section 5.1).
    """
    cell = "S1" if scenario in law.GAP_LAWS else scenario
    expected = "supported" if cell in law.SUPPORTED else "experimental"
    for label, reading in measured.readings.items():
        if reading.support_label != expected:
            raise law.HarnessMismatch(
                f"{scenario} {label}: the estimate reads {reading.support_label!r}, and the "
                f"cell's role needs {expected!r}"
            )


def _primary(
    record: StudyRecord, key: tuple[str, int, int], frame: pd.DataFrame
) -> list[dict[str, Any]]:
    scenario, replicate, n = key
    fold_seed = stream_seed(record, "fold_partition", "primary", scenario, replicate)
    measured = law.measured(scenario, frame, fold_seed)
    measured.raise_refusals(scenario)
    check_support(scenario, measured)
    strength = law.strength_of(*law.CALIBRATION_STRENGTH)
    rows = []
    for parameter in law.PARAMETERS[scenario]:
        reading = measured.readings[parameter.label]
        for end in law.ENDS:
            end_reading = reading.calibration[end]
            truth = reading.truth.target(end, strength)
            low, high = end_reading.interval
            rows.append(
                {
                    "implementation": record.implementation,
                    "scenario": scenario,
                    "replicate": replicate,
                    "n": n,
                    "estimand": f"{parameter.label}_{end}",
                    "truth": truth,
                    "estimate": end_reading.center,
                    "inference_estimate": end_reading.center,
                    "std_error": end_reading.std_error,
                    "ci_lower": low,
                    "ci_upper": high,
                    "inference_scale": "identity",
                    "covered": int(low <= truth <= high),
                    "initial_estimate": float("nan"),
                    "rule_rows_checked": measured.rows_checked,
                    "solver_warnings": measured.solver_warnings,
                    "fold_norm_gap": reading.truth.gap,
                    "exact_endpoint": reading.truth.exact(end, strength),
                    "one_sided_limit": end_reading.limit,
                    "clamped": int(end_reading.clamped),
                }
            )
    return rows


def _sample(record: StudyRecord, key: tuple[str, int, int]) -> pd.DataFrame:
    scenario, replicate, size = key
    return law.draw(scenario, size, replicate_seed(record, scenario, replicate))


def draw_and_fit(
    *, replicates: int, n: int, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY
) -> replication.PhaseResult:
    """Draw and fit every primary replication of ``record``, with its harness columns.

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
    )
    rows = pd.DataFrame([row for fitted in outcomes.kept for row in fitted])
    return replication.result(outcomes, rows.loc[:, [*REPLICATE_COLUMNS, *HARNESS_COLUMNS]])


def extra_artifacts(rows: pd.DataFrame) -> dict[str, Any]:
    """The harness columns of every primary replication and row."""
    columns = ["scenario", "replicate", "estimand", "truth", *HARNESS_COLUMNS]
    return {
        HARNESS_ARTIFACT: rows.loc[:, columns].sort_values(
            ["scenario", "replicate", "estimand"], ignore_index=True
        )
    }

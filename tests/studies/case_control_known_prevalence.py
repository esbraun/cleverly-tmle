r"""Declared evidence for the case-control TMLE with a known prevalence (X7 study S2).

The question is whether the case-control TMLE's interval is calibrated in design I (independent
case and control samples, known prevalence :math:`q_0`, the variance centred within each outcome
stratum) and design II (controls matched to each case on a discrete ``M``, known
:math:`q_0(1 \mid m)`, the matched set as the unit), and whether the controls beside it show the
failures they target. The law and the exact-law constants are those of
:mod:`tests.studies._case_control_known_prevalence_law`: a logistic population with
:math:`q_0 = 0.10`, ``M`` a three-level band of ``W_1``.

**Primary.** :data:`PRIMARY_REPLICATES` samples per design (:data:`~tests.studies.
_case_control_known_prevalence_law.DESIGNS`: design I at :math:`J = 1` and :math:`J = 3`, design II
at :math:`J = 2`) of :math:`n_1 = 2{,}000` cases each. Each sample fits the primary arm, whose four
targets (``ey1``, ``ey0``, ``ate``, and ``rr`` on the log scale) are held to the shared bias leg,
coverage floor and SE sanity band.

**``interval_calibration``.** On its own samples (:data:`~tests.studies.
case_control_known_prevalence_properties.CALIBRATION_REPLICATES` per design), each sample fits
every arm of its design. The twelve gated cells (:data:`CALIBRATION_LABELS`, the primary's four
targets on the three designs) each carry the shared shrunken-SE control (0.70) and the noise
control (one SD of the set curve, :data:`SET_SD`, exact). No efficiency band is read. Beside them,
on design I, the same fit at the same weights held as fixed probability weights (``iid_rows``):
its i.i.d.-row variance is too large by :math:`q_0^2 m_1^2 / n_1 + (1 - q_0)^2 m_0^2 / n_0`, so its
SE ratio is predicted exactly (:data:`IID_SE_RATIO`: 1.53 and 1.62 for ``ey1``, 1.19 for ``ey0``).
``ey1`` and ``ey0`` are gated ``inflated_se_control`` cells; ``ate`` (1.04) and ``rr`` (1.00) sit
inside the band and are reported diagnostics.

**``design_bias``** (a bias family). On design I, the unweighted fit (``unweighted``), whose case
share is not :math:`q_0`: its limit is the case-control law's functional, exact
(:data:`UNWEIGHTED_BIAS`), and every target is a gated bias control. On design II, the matched
sample weighted as a design-I sample (``design_i_weights``): its limit is exact too
(:data:`DESIGN_I_WEIGHTS_BIAS`), but small on this law, 0.2 to 0.5 of an SD at :math:`n_1 = 2{,}000`,
because the outcome model adjusts for ``M``, the matching variable. A target is a gated control
only where its exact bias over the pilot's SD of that arm has power at least 0.90 at the declared
count (:func:`~tests.studies.case_control_known_prevalence_properties.design_ii_bias_gated`), and
a reported diagnostic otherwise; :data:`DESIGN_II_BIAS_GATED` declares ``ey1`` diagnostic and
the other three gated, and ``test_case_control_known_prevalence_design`` checks it against the
pilot.

**Sizing, declared before the pilot.** As in ``two-phase-tmle``: a 400-draw pilot per design
cannot size twelve cells by either predictive rule, so each cell is sized at target (3,600 at
the shared spread constant), at the larger of the shared constant and the pilot's, never above
6,000; a cell whose plug-in pass probability is below 0.90 has its pilot extended.

**Reading, declared before any run.**

- If every primary, ``interval_calibration`` and ``design_bias`` verdict passes, the registering
  change adds :func:`support_rows`.
- A red primary or calibration cell is diagnosed for a code defect first (T-B1 to T-B3 on the
  failing draws). A defect keeps the rows out. A red with no defect keeps the rows out too; the
  record is then published under ``publication_policy="reporting"`` with owner
  :data:`RED_CELL_OWNER`, and a case-control fit keeps reading ``experimental``. No band, law or
  count changes, and no red cell is re-run on new seeds.
- A control that does not fail is a design defect.

There is no comparator: no package fits this estimator with this variance.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _case_control_known_prevalence_law as law
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

SLUG = "case-control-known-prevalence"
SEED = 20271721
RESAMPLING_SEED = 20271722
RED_CELL_OWNER = "X7-case-control-finite-sample"

PRIMARY_REPLICATES = 1_200
#: The record's n is the number of cases (the matched sets of design II).
PRIMARY_N = law.N1
PRIMARY_ARM = "case_control"
DESIGN_I = tuple(design for design, (kind, _) in law.DESIGNS.items() if kind == "I")
DESIGN_II = tuple(design for design, (kind, _) in law.DESIGNS.items() if kind == "II")


def label(target: str) -> str:
    """The primary estimand label of one target."""
    return f"{PRIMARY_ARM}: {target}"


SCENARIOS = {design: tuple(label(t) for t in law.TARGETS) for design in law.DESIGNS}


def cell_label(arm: str, design: str, target: str) -> str:
    """The property label of one arm's target on one design."""
    return f"{arm}_{design}_{target}"


POSITIVE = "gated"
CALIBRATION_LABELS = tuple(
    cell_label(PRIMARY_ARM, design, t) for design in law.DESIGNS for t in law.TARGETS
)

#: The SD of the primary's set curve (:func:`~tests.studies._case_control_known_prevalence_law.
#: set_sd`; ``rr`` on the log scale), which sizes the noise control at ``n = n1``.
SET_SD = {
    ("design_i_j1", "ey1"): 0.135706,
    ("design_i_j1", "ey0"): 0.137579,
    ("design_i_j1", "ate"): 0.261310,
    ("design_i_j1", "rr"): 3.053350,
    ("design_i_j3", "ey1"): 0.100979,
    ("design_i_j3", "ey0"): 0.111750,
    ("design_i_j3", "ate"): 0.203312,
    ("design_i_j3", "rr"): 2.412970,
    ("design_ii_j2", "ey1"): 0.135266,
    ("design_ii_j2", "ey0"): 0.118185,
    ("design_ii_j2", "ate"): 0.213452,
    ("design_ii_j2", "rr"): 2.453850,
}
EFFICIENCY_BOUNDS = {
    cell_label(PRIMARY_ARM, design, t): SET_SD[design, t]
    for design in law.DESIGNS
    for t in law.TARGETS
}
#: The i.i.d.-row arm's exact SE ratio on design I (:func:`~tests.studies.
#: _case_control_known_prevalence_law.iid_row_se_ratio`).
IID_SE_RATIO = {
    ("design_i_j1", "ey1"): 1.534095,
    ("design_i_j1", "ey0"): 1.185764,
    ("design_i_j1", "ate"): 1.035467,
    ("design_i_j1", "rr"): 1.000884,
    ("design_i_j3", "ey1"): 1.621608,
    ("design_i_j3", "ey0"): 1.187554,
    ("design_i_j3", "ate"): 1.038991,
    ("design_i_j3", "rr"): 1.000943,
}
IID_GATE = Margins().calibration_se_ratio[1]
IID_GATED = {key: ratio > IID_GATE for key, ratio in IID_SE_RATIO.items()}
#: The exact bias of each bias arm on the inference scale (``rr`` as a log ratio).
UNWEIGHTED_BIAS = {
    ("design_i_j1", "ey1"): 0.442402,
    ("design_i_j1", "ey0"): 0.332815,
    ("design_i_j1", "ate"): 0.109588,
    ("design_i_j1", "rr"): -0.325490,
    ("design_i_j3", "ey1"): 0.177471,
    ("design_i_j3", "ey0"): 0.111655,
    ("design_i_j3", "ate"): 0.065816,
    ("design_i_j3", "rr"): -0.136147,
}
DESIGN_I_WEIGHTS_BIAS = {"ey1": 0.000674, "ey0": -0.001238, "ate": 0.001911, "rr": 0.024499}
#: Whether each design-II bias target is a gated control: declared from the exact bias over
#: the large-sample SD of the arm, checked against the pilot before the declared run.
DESIGN_II_BIAS_GATED = {"ey1": False, "ey0": True, "ate": True, "rr": True}

CALIBRATION = "interval_calibration"
BIAS = "design_bias"


def iid_cell(design: str, target: str) -> str:
    """The cell of the i.i.d.-row arm's target on design I."""
    suffix = "inflated_se_control" if IID_GATED[design, target] else "reported"
    return f"{cell_label('iid_rows', design, target)}__{suffix}"


def unweighted_cell(design: str, target: str) -> str:
    """The bias cell of the unweighted arm's target on design I."""
    return f"{cell_label('unweighted', design, target)}__control"


def design_ii_cell(target: str) -> tuple[str, str]:
    """The family and cell of design II's design-I-weights arm on ``target``."""
    name = cell_label("design_i_weights", DESIGN_II[0], target)
    if DESIGN_II_BIAS_GATED[target]:
        return BIAS, f"{name}__control"
    return CALIBRATION, f"{name}__reported"


def _property_cells() -> dict[str, tuple[str, ...]]:
    cells: dict[str, list[str]] = {CALIBRATION: [], BIAS: []}
    for cell in CALIBRATION_LABELS:
        cells[CALIBRATION] += [
            f"{cell}__{kind}" for kind in (POSITIVE, "shrunken_se_control", "noise_control")
        ]
    for design in DESIGN_I:
        for target in law.TARGETS:
            cells[CALIBRATION].append(iid_cell(design, target))
            cells[BIAS].append(unweighted_cell(design, target))
    for target in law.TARGETS:
        where, cell = design_ii_cell(target)
        cells[where].append(cell)
    return {name: tuple(values) for name, values in cells.items()}


PROPERTY_CELLS = _property_cells()

ROW_LIMITS = (
    "Measured on one logistic population (prevalence 0.10, a binary treatment, two "
    "covariates, a three-level band of one of them as the matching variable) at 2,000 cases, "
    "for the arm means, the ATE and the risk ratio, with logistic outcome and treatment "
    "models on the covariates and the band's indicators, and a prevalence declared exactly "
    "(prevalence_se = 0). Design I at one and three controls per case, design II at two "
    "controls matched per case. An estimated prevalence (prevalence_se > 0) is not measured "
    "here."
)
ROW_ID = {"I": "T-case-control.design-i", "II": "T-case-control.design-ii"}


def support_rows() -> tuple[Any, ...]:
    """The support rows a passing reading adds, declared before any run.

    Built from the primary's keys: the case-control weighting with a binary outcome and
    treatment, independent rows in design I and clustered sets in design II
    (``test_case_control_known_prevalence_design`` checks that the primary arms match and the
    control arms do not).
    """
    from cleverly._support_rows import point_row

    def row(kind: str, dependence: str, designs: tuple[str, ...]) -> Any:
        return point_row(
            ROW_ID[kind],
            [SLUG],
            families=("P1", "P2"),
            outcome=("binomial",),
            treatment=("binary",),
            weighting="case_control",
            dependence=dependence,
            cells=[cell for cell in CALIBRATION_LABELS if any(d in cell for d in designs)],
            limits=[ROW_LIMITS],
        )

    return row("I", "iid", DESIGN_I), row("II", "clustered", DESIGN_II)


FAILURE_BOUND = 0.01

STUDY = StudyRecord(
    name="The case-control TMLE with a known prevalence",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "case_control_known_prevalence",
    document="docs/technical-reference/method-evidence/case-control-known-prevalence.md",
    anchor="the-case-control-tmle-with-a-known-prevalence",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-case-control",
    reference=None,
    failure_bound={"cleverly-case-control": FAILURE_BOUND},
    modules=(
        "tests/studies/case_control_known_prevalence.py",
        "tests/studies/case_control_known_prevalence_properties.py",
        "tests/studies/case_control_known_prevalence_pilot.py",
        "tests/studies/_case_control_known_prevalence_law.py",
        "tests/studies/two_phase_tmle_properties.py",
        "tests/studies/mtp_study_tools.py",
        "src/cleverly/estimators/two_phase.py",
        "src/cleverly/estimators/tmle.py",
        "src/cleverly/inference/cluster.py",
        "src/cleverly/_support.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.case_control_known_prevalence",
    properties_module="tests.studies.case_control_known_prevalence_properties",
    property_cells=PROPERTY_CELLS,
    efficiency_bounds=EFFICIENCY_BOUNDS,
    calibration_efficiency_ratio=False,
    bias_row_families=frozenset({BIAS}),
    publication_policy="gated",
)

CONFIGURATION = {
    "law": (
        "W1 ~ N(0, 1), W2 ~ Bern(0.4), M = 1[W1 >= -0.5] + 1[W1 >= 0.5], "
        "A | W ~ Bern(expit(-0.3 + 0.5 W1 + 0.5 W2)), "
        f"Y | A, W ~ Bern(expit({law.GAMMA} + 0.8 A + 0.7 W1 + 0.6 W2))"
    ),
    "prevalence": law.PREVALENCE,
    "prevalence_given_match": law.prevalence_given_match(),
    "designs": {
        name: {"kind": kind, "controls_per_case": j} for name, (kind, j) in law.DESIGNS.items()
    },
    "cases": law.N1,
    "targets": list(law.TARGETS),
    "truths": dict(law.TRUTH),
    "learners": "LogisticRegression(C=inf) for outcome and treatment, on W1, W2, M1, M2",
    "arms": {kind: list(arms) for kind, arms in law.ARMS.items()},
    "fit_seed": "stream_seed(record, 'fit_seed', 'primary', design, replicate)",
}


def inference_value(target: str, estimate: Any) -> float:
    """An estimate on its inference scale: the log for ``rr``."""
    return float(estimate.log_psi) if target == "rr" else float(estimate.psi)


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample of ``n`` cases from an explicit seed, and every label's truth."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{SLUG} has no scenario {scenario!r}")
    return law.draw(scenario, n, seed), {label(t): law.TRUTH[t] for t in law.TARGETS}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario``, from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(
    result: Any, where: tuple[str, int, int], record: StudyRecord
) -> list[dict[str, Any]]:
    """The primary rows of one fit."""
    design, replicate, n = where
    rows = []
    for target in law.TARGETS:
        estimate = result.estimates[target]
        std_error, low, high = reported_inference(estimate)
        truth = law.TRUTH[target]
        rows.append(
            {
                "implementation": record.implementation,
                "scenario": design,
                "replicate": replicate,
                "n": n,
                "estimand": label(target),
                "truth": truth,
                "estimate": float(estimate.psi),
                "inference_estimate": inference_value(target, estimate),
                "std_error": std_error,
                "ci_lower": low,
                "ci_upper": high,
                "inference_scale": "log" if target == "rr" else "identity",
                "covered": int(low <= truth <= high),
                "initial_estimate": np.nan,
            }
        )
    return rows


def _primary(
    record: StudyRecord, key: tuple[str, int, int], frame: pd.DataFrame
) -> list[dict[str, Any]]:
    design, replicate, _ = key
    seed = stream_seed(record, "fit_seed", "primary", design, replicate)
    return primary_rows(law.fit(PRIMARY_ARM, design, frame, seed), key, record)


def _sample(record: StudyRecord, key: tuple[str, int, int]) -> pd.DataFrame:
    design, replicate, size = key
    return law.draw(design, size, replicate_seed(record, design, replicate))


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

r"""Registered evidence for the case-control TMLE with a known prevalence (X7 study S2).

Registered. The design, the sizing rule and the reading below were fixed before the pilot, and the
declared run is committed under ``tests/canonical/case_control_known_prevalence``: every primary,
``interval_calibration`` and ``design_bias`` verdict passes and every control fails as designed,
so :func:`support_rows` are the rows ``T-case-control`` of ``cleverly._support_rows``
(``test_the_registered_rows_are_the_declared_rows``).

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
SE ratio is predicted exactly (:data:`IID_SE_RATIO`: 1.56 and 1.73 for ``ey1``, 1.14 for ``ey0``).
``ey1`` and ``ey0`` are gated ``inflated_se_control`` cells; ``ate`` (1.056 and 1.067) and ``rr``
(1.00) are reported diagnostics, the ``ate`` ratio at the band's edge, so a reported ``ate``
ratio outside the band is no finding. On design II, the primary's fit at its own weights held
as fixed probability weights (``own_weights_iid``) reads the rows of a matched set as
independent, so its SE ratio drops the within-set covariances (:data:`OWN_WEIGHTS_SE_RATIO`,
exact). Its estimate is the primary's, so its SE is a fixed multiple of the primary's, and that
multiple is the witness's reported quantity: 1.126 on ``ey1``, 1.060 on ``ey0``, 1.037 on
``ate`` and 1.005 on ``rr``. Every witness target is a reported diagnostic. Gated at 3,600, the
``ey1`` cell would have power 0.92 with 0.0017 of slack over the 0.90 line, falling with the
spread constant and with the primary's place in its band. The gated design-II ``ey1`` positive
already detects the defect it witnesses, a set variance that drops the within-set covariances,
with the same power (design review 2). Each gated inflated-SE control has power at least 0.90
at 3,600 at the shared spread constant; the weakest is design I's ``ey0`` at :math:`J = 1`
(1.135, power 0.98, a fixed multiple of its positive's ratio, so 0.89 at a primary of 0.99).

**``design_bias``** (a bias family). On design I, the unweighted fit (``unweighted``), whose case
share is not :math:`q_0`: its limit is the case-control law's functional, exact
(:data:`UNWEIGHTED_BIAS`), and every target is a gated bias control. On design II, the matched
sample weighted as a design-I sample (``design_i_weights``): its limit is exact too
(:data:`DESIGN_I_WEIGHTS_BIAS`). The bias is second order in the risk, of size
:math:`Q_1 (\bar Q - Q_1)` times a bounded factor, because the misweighting of the controls is a
function of ``M``, which both nuisance models adjust for; the law's outcome coefficients on ``A``
and ``W_1`` (1.2 and 1.2) are set so that it is still 1.47 to 1.56 of the arm's SD
(:data:`DESIGN_I_WEIGHTS_SD`, approximate) at :math:`n_1 = 2{,}000`. Every target is a gated
control (:data:`DESIGN_II_BIAS_GATED`). Before the declared run the pilot checks both the exact
bias over the pilot's SD of the arm
(:func:`~tests.studies.case_control_known_prevalence_properties.design_ii_bias_gated`) and the
measured standardized bias on the 2,000 pilot draws, which must be at least
:data:`~tests.studies.case_control_known_prevalence_properties.DESIGN_II_MEASURED_FLOOR` (0.45:
the 0.31 that power 0.90 at 3,600 needs, plus 0.14, over six MC SEs of the 2,000-draw pilot's
standardized bias, so the arm's own finite-sample bias cannot leave the control unpowered).

**Sizing and the pilot's exit, declared before the pilot.** As in ``two-phase-tmle``
(:mod:`tests.studies.mtp_study_tools`, "Sizing at target, and the pilot's exit"): a 400-draw
pilot per design cannot size twelve cells by either predictive rule, so each cell is sized at
target (3,600 at the shared spread constant), at the larger of the shared constant and the
pilot's, never above 6,000. The pilot runs unconditionally to 2,000 draws per design on its own
stream, with no second extension; each cell's plug-in pass probability is reported. A
departure is confirmed on the 2,000 draws with a Bonferroni bound over the 24 legs (an SE-ratio
leg and a coverage leg per cell, each at level :math:`1 - 0.01/24`, :math:`z = 3.53`): an
SE-ratio leg when ``se_ratio +/- z SD`` excludes 1, a coverage leg when its exact interval
excludes 0.95. Unconfirmed cells run at the declared count; a confirmed one is diagnosed before
the declaration. A primary cell whose pilot :math:`|b|` exceeds 0.128 (the bias leg's power
below 0.95 at 1,200) is read on the 2,000 draws, and diagnosed only if :math:`|b| - z_B /
\sqrt{2000}` still exceeds 0.128 (:math:`z_B` one-sided at :math:`1 - 0.01/12`); otherwise it
runs as declared and a red bias leg is routed as a red with no defect is. The pilot records each
arm's fit failures, and every arm's failure rate must lie below :data:`FAILURE_BOUND`.

**Reading, declared before any run.**

- If every primary, ``interval_calibration`` and ``design_bias`` verdict passes, the registering
  change adds :func:`support_rows`.
- A red primary or calibration cell is diagnosed for a code defect first (T-B1 to T-B3 on the
  failing draws). A defect keeps the rows out. A red with no defect keeps the rows out too; the
  record is then published under ``publication_policy="reporting"`` with owner
  :data:`RED_CELL_OWNER`, and a case-control fit keeps reading ``experimental``. No band, law or
  count changes, and no red cell is re-run on new seeds.
- A control that does not fail is a design defect.
- The designed chance of at least one false red or one non-failing control, with every cell
  calibrated, is about 6%: :math:`1 - 0.966 \times 0.976 \times 0.995`, the twelve positives'
  family pass at 3,600 times the power of the two design-I ``ey0`` inflated-SE controls; every
  other control's power is about 1.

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
    ("design_i_j1", "ey1"): 0.135096,
    ("design_i_j1", "ey0"): 0.138036,
    ("design_i_j1", "ate"): 0.258791,
    ("design_i_j1", "rr"): 3.512528,
    ("design_i_j3", "ey1"): 0.093477,
    ("design_i_j3", "ey0"): 0.108838,
    ("design_i_j3", "ate"): 0.191407,
    ("design_i_j3", "rr"): 2.680575,
    ("design_ii_j2", "ey1"): 0.187230,
    ("design_ii_j2", "ey0"): 0.122064,
    ("design_ii_j2", "ate"): 0.209664,
    ("design_ii_j2", "rr"): 2.571961,
}
EFFICIENCY_BOUNDS = {
    cell_label(PRIMARY_ARM, design, t): SET_SD[design, t]
    for design in law.DESIGNS
    for t in law.TARGETS
}
#: The i.i.d.-row arm's exact SE ratio on design I (:func:`~tests.studies.
#: _case_control_known_prevalence_law.iid_row_se_ratio`).
IID_SE_RATIO = {
    ("design_i_j1", "ey1"): 1.559009,
    ("design_i_j1", "ey0"): 1.135051,
    ("design_i_j1", "ate"): 1.055562,
    ("design_i_j1", "rr"): 1.002210,
    ("design_i_j3", "ey1"): 1.729719,
    ("design_i_j3", "ey0"): 1.144200,
    ("design_i_j3", "ate"): 1.067328,
    ("design_i_j3", "rr"): 1.002529,
}
IID_GATE = Margins().calibration_se_ratio[1]
IID_GATED = {key: ratio > IID_GATE for key, ratio in IID_SE_RATIO.items()}
#: The exact bias of each bias arm on the inference scale (``rr`` as a log ratio).
UNWEIGHTED_BIAS = {
    ("design_i_j1", "ey1"): 0.444175,
    ("design_i_j1", "ey0"): 0.307972,
    ("design_i_j1", "ate"): 0.136203,
    ("design_i_j1", "rr"): -0.481527,
    ("design_i_j3", "ey1"): 0.179412,
    ("design_i_j3", "ey0"): 0.098789,
    ("design_i_j3", "ate"): 0.080623,
    ("design_i_j3", "rr"): -0.221560,
}
DESIGN_I_WEIGHTS_BIAS = {"ey1": 0.003463, "ey0": -0.003436, "ate": 0.006899, "rr": 0.093931}
#: The design-I-weights arm's approximate SD per matched set (:func:`~tests.studies.
#: _case_control_known_prevalence_law.design_i_weights_sd`), which sizes its control's power.
DESIGN_I_WEIGHTS_SD = {"ey1": 0.104384, "ey0": 0.104257, "ate": 0.197871, "rr": 2.794055}
#: Whether each design-II bias target is a gated control: declared from the exact bias over
#: the arm's SD, at 1.48, 1.47, 1.56 and 1.50 SDs, and checked against the pilot's measured
#: bias and SD before the declared run.
DESIGN_II_BIAS_GATED = {"ey1": True, "ey0": True, "ate": True, "rr": True}
#: The design-II i.i.d.-row witness's exact SE ratio (:func:`~tests.studies.
#: _case_control_known_prevalence_law.own_weights_iid_se_ratio`): design II at its own
#: weights, read as independent rows. Reported on every target: ``ey1`` clears the band, but
#: by too thin a margin to gate (design review 2), and the design-II positive detects the same
#: defect.
OWN_WEIGHTS_SE_RATIO = {"ey1": 1.126385, "ey0": 1.059705, "ate": 1.036784, "rr": 1.004636}
OWN_WEIGHTS_GATED = dict.fromkeys(OWN_WEIGHTS_SE_RATIO, False)

CALIBRATION = "interval_calibration"
BIAS = "design_bias"


def iid_cell(design: str, target: str) -> str:
    """The cell of the i.i.d.-row arm's target on design I."""
    suffix = "inflated_se_control" if IID_GATED[design, target] else "reported"
    return f"{cell_label('iid_rows', design, target)}__{suffix}"


def own_weights_cell(target: str) -> str:
    """The cell of design II's i.i.d.-row witness on ``target``."""
    suffix = "inflated_se_control" if OWN_WEIGHTS_GATED[target] else "reported"
    return f"{cell_label('own_weights_iid', DESIGN_II[0], target)}__{suffix}"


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
        cells[CALIBRATION].append(own_weights_cell(target))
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
    treatment, a prevalence declared exactly (``prevalence="declared"``, added at registration so
    that no row claims ``prevalence_se > 0``, which no cell measured), independent rows in design
    I and clustered sets in design II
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
            options={"prevalence": "declared"},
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
    # The record has reported since the X151 F5 regeneration left design II's cells over-wide. In
    # the rerun at release 0.2.12 those pass, and three design-I cells (ey0 at J = 1 and 3, rr at
    # J = 1) remain red for excess width, an accepted limit (X315).
    publication_policy="reporting",
)

CONFIGURATION = {
    "law": (
        "W1 ~ N(0, 1), W2 ~ Bern(0.4), M = 1[W1 >= -0.5] + 1[W1 >= 0.5], "
        "A | W ~ Bern(expit(-0.3 + 0.5 W1 + 0.5 W2)), "
        f"Y | A, W ~ Bern(expit({law.GAMMA} + 1.2 A + 1.2 W1 + 0.6 W2))"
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

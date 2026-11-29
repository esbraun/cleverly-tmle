r"""Declared evidence for the static and natural mediation effects (plan X5 5.1-5.3 and 5.6).

The subject is :class:`~cleverly.estimators.mediation.MediationTMLE`: the three blocks
:math:`\theta(a', a^*)`, the interventional effects ``ide``, ``iie`` and ``ite`` with a
mediator-outcome confounder, and the natural effects ``nde``, ``nie`` and ``nte`` without one,
cross-fitted on ten folds at n = 2000.  The laws, learners and wrong versions are those of
:mod:`tests.studies._mediation_static_law`.

**Families** (:data:`PROPERTY_CELLS`, built by
:mod:`tests.studies.mediation_static_properties`):

- ``interval_calibration``, :data:`CALIBRATION_REPLICATES` draws at n = 2000: the three
  blocks and three effects on ``S``, ``Sv``, ``S0`` and ``S_cont``, and the three risk ratios
  on ``S``, 27 rows, each with the shared shrunken-SE control (factor 0.70) and noise control
  (one efficient SD), which must fail.  A risk-ratio row is read on the log scale, the
  estimate ``log psi`` against ``log`` of the truth with the log-scale SE and efficiency bound.
  The study's learners: correct GLMs for ``g``, ``q`` and ``b``, additive cubic-spline logistic
  regressions with ``M1`` interactions for ``h`` and ``r`` under the fixed ridge penalty
  :data:`~tests.studies._mediation_static_law.SPLINE_C`, and per-arm spline least squares for
  the pseudo-regressions.
- ``mediation_robustness``, n = 2000: each cell of :data:`CELLS` replaces nuisances by a
  declared wrong version (a perturbed oracle, or a GLM that leaves terms out).  A consistent
  cell's three effect rows are positives (the 99% bias interval inside 0.25 own SD); a
  must-fail cell's declared effect is a control (the interval wholly outside 0.25 on the side
  of its predicted limit, so a control biased the other way is diagnosed, not counted).  Every
  other row, and every reading cell, is filed under ``mediation_robustness_reading`` with no
  verdict and is read against its prediction.  The ``q3`` cell runs a second estimator on the
  same draws, the supplement's Lemma-1 ``u`` (``q3+L1u``), a reading: under the weighted
  submodel the ``q`` tilt absorbs its bias on ``S``, and the exact-law pin of M19 carries it.
- ``submodel_witness``, :data:`WITNESS_REPLICATES` draws at n = 2000 on its own stream: law
  ``S`` with oracle ``h`` and ``r`` (:data:`~tests.studies._mediation_static_law.WITNESS_CELL`)
  and the other learners as calibration, the nonzero witness of the weighted submodel (M20).
  Each draw is targeted twice on the same fits: the shipped submodel (``S_iie__shipped``),
  whose ``iie`` coverage interval must lie inside the calibration band (0.92, 0.98), and the
  pooled multi-column submodel (``S_iie__pooled``), whose interval must not.  The verdict is
  one two-arm claim (``coverage_witness_verdicts``), not a ``COVERAGE_CONTROLS`` entry: the
  harness's controls are directional, and a mutation arm near 0.91 clears the band floor
  wholly with probability about 0.42 at this R.  The non-directional reading holds only
  because the shipped arm passes on the same draws, which shows the study resolves the band.
- ``root_n_and_efficiency`` and ``root_n_rate``: law ``S``, the study's learners, n in
  {500, 2000, 8000}, 1,000 draws each; the reported SE against the efficient SD of 5.2.
- ``type_i_error``, 1,000 draws: ``iie`` on ``null_iie`` and ``ide`` on ``null_ide``.
- ``power``, 1,000 draws: ``ide`` and ``iie`` on ``S``, ``nde`` and ``nie`` on ``S0``.
- ``targeting_necessity``: the ``b3`` robustness cell's draws read twice, targeted and as the
  untargeted plug-in on the same folds and initial models, on the effects whose plug-in bias
  the plan predicts (``S`` ide and iie, ``S0`` nde and nie).  The targeted arm takes the role
  of its ``b3`` row: a gated positive, or a reading when that row is in :data:`PILOT_READINGS`.

**Sizing and classification, fixed before any engine pilot** (plan 5.1).  The engine pilot
(:mod:`tests.studies.mediation_static_pilot`) runs every robustness cell and the truth cell on
the same 1,000 draws per law, and the truth cells of ``Sv`` and ``S_cont``.
:mod:`tests.studies.mediation_static_sizing` applies the rules to its output: a consistent row
is flagged when the 99% interval of its own-SD bias, or of its bias minus the truth cell's on
the same draws, lies outside 0.123; a row whose 99% upper bound ``b_u`` reaches 0.25 becomes a
reading after diagnosis; a must-fail cell whose prediction or one-sided 95% pilot bound falls
below 0.377, or whose pilot mean has the wrong sign, becomes a reading.  A cell's refused share
is the union over its own fit and the estimators run on its draws (``q3`` with ``q3+L1u``,
``b3`` with its plug-in), since the property phase drops the draw when either fails.  Ties
between drivers break in declaration order (law, cell, effect).  The consistent family is
sized as one family, with the failure leg and the refusal allowance at the pilot's refused
share (at least 0.003), to the smallest multiple of 400 in [2,000, :data:`R_MAX`] with a
family pass of at least 0.95, and by the fixed path of 5.1 (drivers at share 0.005, an
extended pilot of 4,000 draws on its own stream, then readings in the drivers' order) when no
such R exists.  The thresholds, the rule,
:data:`R_MAX` and the path do not change after a pilot is seen.  Until the declaration commit
sets :data:`CONSISTENT_REPLICATES`, :data:`PILOT_READINGS` and :data:`PILOT_DEMOTED` from the
committed pilot, the property phase refuses.

**Calibration, before declaration** (the guide's "Sizing" fallback; design reviews static-2
and static-3, B1).  The calibration R is the smallest multiple of 400 at which the product of
the rows' passes at SE ratio 1, each at its own pilot ``c`` (at least the plan's 0.572),
reaches 0.95; at the plan's constant that is :data:`CALIBRATION_REPLICATES`.  The guide's
family-wise predictive pass cannot size this family: at R_p = 1,000 each row's pilot SE ratio
has SD about 0.024, which caps that pass near 0.91 at any R.  So each row is sized at target,
and the rows are re-read on an extended truth-cell pilot, which every declaration runs: the
truth cell of the four laws, 4,000 draws each, on its own stream (``x5s-calpilot``, about 3
CPU-h).  Rows are read one at a time, never pooled, since pooling averages away the row
departures that make the run red.  On that pilot, with the family-wise bound at 3.56 SD over
the 27 rows:

- a row whose family-wise interval excludes 1 (``|ratio - 1| > 0.043``), or whose coverage is
  off 0.95 beyond its family-wise band, is a confirmed departure, to diagnose;
- a row whose per-row 99% interval alone excludes 1 (0.031 to 0.043), or whose coverage lies
  between its per-row and family-wise bands (0.0089 to 0.0123 off 0.95), is neither confirmed
  nor cleared: its law's truth cell owes 12,000 more draws on the same stream, and all of the
  law's rows are re-read on the 16,000 pooled draws (SD about 0.006), where a family-wise
  departure (``|ratio - 1| > 0.021``) is to diagnose and anything else is cleared;
- every other row is cleared.

A confirmed departure stops the declaration outright: no note admits it.  Under the guide's
"Red cells" such a row is a defect suspect, not a finite-sample limit, so it cannot end as an
owner row.  It is diagnosed, and the diagnosis is recorded in the declaration commit message,
not in :data:`DIAGNOSED`.  A diagnosis that finds a code defect
fixes it and re-runs the pilots.  One that finds none means the learners' SE does not track
the spread at n = 2000: the design changes (the learners, under a fresh declaration and a
fresh pilot).  Either way the row is read again before any declaration.  A cleared row whose
plug-in pass at R is still below 0.90 carries no gate and no declared probability
(``calibration_below`` lists it).  The run reads it by the guide's "Red cells" unchanged:
a red row is a finite-sample red, published under ``reporting`` with an owner row, only
when its 99% SE-ratio interval contains 1, its coverage is consistent with 0.95 and its
diagnosis finds no defect; any other red row is a defect suspect.

``mediation_static_pilot.ready`` refuses the declaration while the calibration R exceeds the
ceiling, either calibration stage is owed or incomplete (every row of the stage's laws at
exactly its 4,000 or 16,000 draws and refusals), any confirmed calibration departure stands, a
flagged consistent row has no entry in :data:`DIAGNOSED`, an entry is empty or stale, any cell
(truth cells and extended pilots included) refuses more than 0.005 of its draws, or an extended
robustness pilot is owed.  Its pass is simulated with each row's coverage at the value its SE
ratio implies, ``2 Phi(1.96 r) - 1``, plus binomial noise, within-law correlation 0.5 and a
ratio-coverage correlation of 0.5 (:data:`CALIBRATION_READY_PASS`; the bracket over 0 to 0.7
is in parentheses): it passes 0.978 (0.978 to 0.980) of clean families, and 0.39 (0.32 to
0.43), 0.12 (0.07 to 0.15) and 0.018 (0.006 to 0.025) with ``S`` iie at a true SE ratio of
0.97, 0.96 or 0.95, where the run's family passes 0.972, 0.758, 0.461 and 0.178.  These rates
are optimistic for a bad row, since variation in the per-draw SE lowers coverage below
``2 Phi(1.96 r) - 1``.  A clean family owes at least one 12,000-draw follow-up with
probability about 0.33 (0.31 to 0.35; :data:`CALIBRATION_CLEAN_FOLLOWUP`), which the budget
carries.

The designed pass of calibration (the guide's designed chance of a red row), declared before
the run: a row passes at R =
4,000 with probability 0.999, 0.993, 0.946, 0.882, 0.779, 0.473, 0.183 and 0.041 at a true SE
ratio of 1, 0.99, 0.98, 0.975, 0.97, 0.96, 0.95 and 0.94 (or the mirror above 1).  The 27-row
family passes 0.972 at perfect calibration, and 0.723, 0.323, 0.073 and 0.001 when the rows'
true ratios spread iid with SD 0.01, 0.015, 0.02 and 0.03 (:data:`CALIBRATION_DESIGNED_PASS`).
The family is powered as the guide defines it, but fragile, and the extended truth-cell pilot
is what tells whether it is safe.

**Reading, declared before any run** (plan 5.6).  A red calibration cell blocks the shipping
interval of its family and law and is read against the remainder before anything changes; a
wider band is never the fix.  A red consistent robustness cell withdraws its claim from the
contract.  A must-fail control that passes is a design defect: it is redesigned from a
recomputed prediction.  The ``g + q`` and ``q + p`` pairs have no must-fail cell: each is carried
by the exact-law pins of :mod:`tests.unit.test_remainder_mediation` and a reading (``g1+q3``,
``q3+p1``), and the contract states each as not robust in theory and not visible at n = 2000.  A reading has no
colour.  Study cost never justifies a weaker option.

Every red cell is diagnosed before it is routed.  A defect (an algorithm or design bug, an
inconsistent estimator) is fixed and re-run under a fresh declaration commit.  A red with no
defect is published red under ``reporting`` with an owner row, and that route is declared before
the repeat run.  For each family:

- ``interval_calibration``: the cell is a finite-sample red, not a defect suspect, when its 99%
  SE-ratio interval contains 1, its coverage is consistent with 0.95 at its Monte Carlo SE, and
  the diagnosis finds no defect.  It is then published under ``reporting`` with an owner row.
  An SE-ratio interval that excludes 1 is a defect suspect in the variance estimate or the
  learners, and blocks the family's interval for that law until diagnosed.
- ``root_n_and_efficiency`` claims root-n behaviour and SE calibration, not attainment of the
  nonparametric bound.  ``S`` iie's SE over the efficient SD of 5.2 reads about 0.92 to 0.94
  at every n, an interval that excludes 1 under a green row.  That is declared, not a defect:
  ``g``, ``q`` and ``b`` are correct parametric GLMs, while the additive spline class does not
  contain the true ``h`` and ``r`` (logit RMS error about 0.04 at its limit).  The estimator's
  IC SD on the grid with ``h`` and ``r`` fitted at the fold sizes is 0.91 to 0.93 of the bound,
  and 0.95 to 0.98 at the class's limit.
  A red rung means the reported SE is not near the efficient SD at
  that n with the study's learners.  At n = 500 alone, with 2000 and 8000 green, it is read as a
  finite-sample limit of the learners; at a larger n it withdraws the efficiency claim for
  ``S`` and is diagnosed as a learner-rate or variance defect.
- ``root_n_rate``: a slope outside its band means the SE or the error does not shrink at root
  n.  It withdraws the root-n claim for ``S`` and is diagnosed against the learners' rate
  condition and the calibration rows of ``S``.
- ``type_i_error``: a rejection rate above its band on a null law makes the test
  anticonservative there.  The shipping test claim for that effect is blocked and read against
  the calibration rows of the parent law.
- ``power``: a red power row (a rejection rate below its threshold) is read against the
  calibration and robustness rows of the same law (an inflated SE or a bias).  It withdraws the
  power statement, and a larger n is not the fix.
- ``targeting_necessity``: a red targeted arm is a red robustness positive and follows that
  route.  A plug-in arm that is not biased beyond its margin in the predicted direction
  falsifies the prediction that targeting is needed there: the prediction is recomputed and the
  necessity claim withdrawn, not the cell relabelled.

The comparator, ``medoutcon``, runs in a later local phase, so the record declares it pending
and ``equivalence.csv`` has no rows.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _mediation_static_law as law
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference
from tests.studies.evidence.seeds import replicate_seed, stream_seed

SLUG = "mediation-static"
#: The record's seeds, checked against every registered study's by the design test.
SEED = 20261305
RESAMPLING_SEED = 20261306

N = law.N
FAILURE_BOUND = 0.01

# ----------------------------------------------------------------------- the cells

#: The robustness cells of law ``S`` and their kinds (plan 5.3): a must-fail cell names the
#: effect its control row reads.
MUST_FAIL = {
    "S": {"g2+b1": "iie", "g2+p1": "iie", "q1+b1": "ide", "h1+b2": "ide", "r1+b2": "iie"},
    "S0": {"g2+b4": "nie", "g2+p1": "nie", "h1+b2": "nde", "h2+b3": "nie"},
}
#: Cells read against their prediction with no verdict.  ``g1+q3`` and ``q3+p1`` read the
#: ``g+q`` and ``q+p`` pairs, which the exact-law pins carry; ``q3+L1u`` is the M19 arm.
READING = {"S": ("g1+q3", "h2+b3", "q3+L1u", "g1+b1", "q3+p1"), "S0": ("g1+b4",)}
CONSISTENT = {
    "S": [
        "g1",
        "g2",
        "q1",
        "q2",
        "q3",
        "h1",
        "h2",
        "r1",
        "b1",
        "b2",
        "b3",
        "p1",
        "p2",
        "g1+h1",
        "g1+r1",
        "q1+h1",
        "q1+r1",
        "q3+h1",
        "q3+r1",
        "h1+r1",
        "h1+p1",
        "r1+p1",
        "b1+p1",
        "b2+p2",
    ],
    "S0": [
        "g1",
        "g2",
        "h1",
        "h2",
        "b2",
        "b3",
        "b4",
        "p1",
        "p2",
        "g1+h1",
        "h1+p1",
        "b2+p2",
        "b4+p1",
    ],
}
#: Every robustness cell of each law, in declaration order.  ``q3+L1u`` reads the ``q3``
#: cell's fits with the Lemma-1 ``u`` and has no draws of its own.  Under the weighted
#: submodel the ``q`` tilt removes a constant shift of ``logit q`` in each arm wherever ``du``
#: keeps one sign, so ``q1`` and ``q2`` are re-fitted to the true ``q`` and ``q1+h1`` and
#: ``q1+r1`` repeat ``h1`` and ``r1``; they stay as stated duplicates, and ``q3+h1`` and
#: ``q3+r1``, whose ``q`` stays wrong after the tilt, carry ``q+h`` and ``q+r``.
CELLS = {name: (*CONSISTENT[name], *MUST_FAIL[name], *READING[name]) for name in ("S", "S0")}
#: The cells that share another cell's fits, and the cell they read.
SHARED_FITS = {"q3+L1u": "q3"}

#: The large-n limit of each robustness cell, ``(direct, indirect, total)`` minus the truth in
#: efficient SD at n = 2000 (plan 5.3, appendix A.2), under the weighted per-block submodel; every
#: cell not listed is 0.00.  The design test recomputes each on the law's quadrature with the
#: engine.
LIMITS = {
    "S": {
        "g2+b1": (0.33, -0.46, 0.06),
        "g2+p1": (0.01, 1.82, 1.48),
        "q1+b1": (-2.18, 0.19, -2.68),
        "h1+b2": (3.64, -5.90, -0.00),
        "r1+b2": (-0.55, 1.59, 0.56),
        "g1+q3": (0.16, -0.00, 0.20),
        "h2+b3": (-0.21, 0.35, -0.00),
        "q3+L1u": (-0.02, 0.03, -0.00),
        "g1+b1": (-0.12, 0.02, -0.14),
        "q3+p1": (0.12, 0.09, 0.22),
    },
    "S0": {
        "g2+b4": (-0.08, 1.48, 0.76),
        "g2+p1": (-0.07, 2.52, 1.36),
        "h1+b2": (4.40, -8.33, -0.00),
        "h2+b3": (-0.34, 0.65, 0.00),
        "g1+b4": (0.04, -0.57, -0.28),
    },
}
#: The untargeted plug-in's limit on the ``b3`` draws (``targeting_necessity``).
PLUG_IN_LIMITS = {"S": (2.61, -4.38, -0.11), "S0": (3.05, -5.78, -0.00)}

# ----------------------------------------------------------------------- the counts

CALIBRATION_REPLICATES = 4_000
CALIBRATION_LAWS = ("S", "Sv", "S0", "S_cont")
#: Must-fail and reading cells, and the floor of the consistent family (plan 5.1).
ROBUSTNESS_REPLICATES = 2_000
#: The consistent family's ceiling, declared before any engine pilot.
R_MAX = 4_000
#: The consistent family's count, set by the declaration commit from the committed engine
#: pilot by :func:`tests.studies.mediation_static_sizing.size_family`, within ``[2,000, R_MAX]``.
#: ``None`` until then, and the property phase refuses.
CONSISTENT_REPLICATES: int | None = None
#: Consistent rows the engine pilot moves to readings (``b_u`` at or above 0.25, or read by
#: the fixed path), as ``(law, cell, effect)``; set by the declaration commit.
PILOT_READINGS: frozenset[tuple[str, str, str]] = frozenset()
#: Must-fail cells the engine pilot moves to readings; set by the declaration commit.
PILOT_DEMOTED: frozenset[tuple[str, str]] = frozenset()
#: The diagnosis of each consistent row the engine pilot flags, as ``(law, cell, effect)`` to a
#: non-empty sentence; set by the declaration commit.  ``mediation_static_pilot.ready``
#: refuses a flag with no entry, an empty entry and an entry the pilot no longer flags.  A
#: confirmed calibration departure has no entry here: it stops the declaration outright.
DIAGNOSED: dict[tuple[str, str, str], str] = {}
#: The calibration family's designed pass at R = 4,000 and c = 0.572 when its 27 rows' true SE
#: ratios are iid ``N(1, tau^2)``, by ``tau`` (``mediation_static_sizing.tau_family_pass``).
CALIBRATION_DESIGNED_PASS = {0.0: 0.972, 0.01: 0.723, 0.015: 0.323, 0.02: 0.073, 0.03: 0.001}
#: ``mediation_static_pilot.ready``'s calibration pass by ``S`` iie's true SE ratio, the other
#: rows at 1, with coverage modelled as ``2 Phi(1.96 r) - 1`` plus binomial noise, within-law
#: correlation 0.5 and ratio-coverage correlation 0.5; the design test simulates it.
CALIBRATION_READY_PASS = {1.0: 0.978, 0.97: 0.388, 0.96: 0.120, 0.95: 0.018}
#: The chance that a clean family owes at least one 12,000-draw follow-up, on the same model.
CALIBRATION_CLEAN_FOLLOWUP = 0.33

RATE_SIZES = (500, 2_000, 8_000)
RATE_REPLICATES = 1_000
NULL_REPLICATES = 1_000
POWER_REPLICATES = 1_000
#: The ``submodel_witness`` draws (plan 5.3): each fit is targeted under both submodels.
WITNESS_REPLICATES = 4_000
WITNESS_LABEL = "S_iie"
WITNESS_ARMS = ("shipped", "pooled")
TYPE_I = {"null_iie": "iie", "null_ide": "ide"}
POWER = {"S": ("ide", "iie"), "S0": ("nde", "nie")}
#: The ``targeting_necessity`` labels: the effects whose plug-in bias on the ``b3`` draws is
#: predicted above detection.  ``ite`` (-0.11) and ``nte`` (0.00) are not.
NECESSITY = {"S": ("ide", "iie"), "S0": ("nde", "nie")}
NECESSITY_CELL = "b3"
#: The primary phase: the truth cell on ``S`` and ``S0`` (the comparator's laws).
PRIMARY_REPLICATES = 1_200
PRIMARY_LAWS = ("S", "S0")

#: The named seed streams of plan 5.3.  The plan's ``x5s-controls`` is not used: a second
#: estimator on its parent's draws (the Lemma-1 ``u``, the plug-in, the pooled submodel) draws
#: nothing, and the derived calibration controls take the harness's own noise stream
#: (``stream_seed(record, "efficiency_noise", label)``).
STREAMS = {
    "calibration": "x5s-calibration",
    "robustness": "x5s-robustness",
    "rate": "x5s-rate",
    "type_i": "x5s-typei",
    "power": "x5s-power",
    "witness": "x5s-witness",
    "pilot": "x5s-pilot",
    "extended_pilot": "x5s-extpilot",
    "calibration_pilot": "x5s-calpilot",
}

# ----------------------------------------------------------------------- labels and truths

BLOCK_LABELS = ("theta11", "theta10", "theta00")


def labels(name: str) -> tuple[str, ...]:
    """The calibration labels of law ``name``: its blocks and effects, and ``S``'s ratios."""
    model = law.LAWS[name]
    own = (*BLOCK_LABELS, *law.effect_names(model))
    extra = tuple(law.RATIOS) if name == "S" else ()
    return tuple(f"{name}_{label}" for label in (*own, *extra))


CALIBRATION_LABELS = tuple(label for name in CALIBRATION_LAWS for label in labels(name))
POSITIVE = "declared"


def truths(name: str) -> dict[str, float]:
    """Every parameter of law ``name`` by its short label, from the quadrature."""
    model = law.LAWS[name]
    blocks = law.truth(model)
    out = dict(zip(BLOCK_LABELS, blocks, strict=True))
    out.update(zip(law.effect_names(model), law.effects(blocks), strict=True))
    out.update(zip(law.RATIOS, law.ratios(blocks), strict=True))
    return {key: float(value) for key, value in out.items()}


#: The efficient SD ``sqrt(E[D^2])`` of every calibration label, from the engine's influence
#: curve at the truth on the quadrature.  A ratio's is on the log scale, the scale of its
#: reported SE and of its calibration rows: ``sqrt(E[(D_i / theta_i - D_j / theta_j)^2])``.
#: The noise control adds one of these over ``sqrt(n)``; the design test recomputes them.
EFFICIENCY_BOUNDS = {
    "S_theta11": 0.688974,
    "S_theta10": 1.149619,
    "S_theta00": 0.793264,
    "S_ide": 1.355062,
    "S_iie": 0.834967,
    "S_ite": 1.043033,
    "S_ide_rr": 2.284617,
    "S_iie_rr": 1.299923,
    "S_ite_rr": 1.807720,
    "Sv_theta11": 0.687413,
    "Sv_theta10": 0.943050,
    "Sv_theta00": 0.751413,
    "Sv_ide": 1.163557,
    "Sv_iie": 0.631575,
    "Sv_ite": 1.010413,
    "S0_theta11": 0.717509,
    "S0_theta10": 0.877320,
    "S0_theta00": 0.728603,
    "S0_nde": 1.095441,
    "S0_nie": 0.578885,
    "S0_nte": 1.015419,
    "S_cont_theta11": 0.383757,
    "S_cont_theta10": 0.566100,
    "S_cont_theta00": 0.420396,
    "S_cont_ide": 0.618468,
    "S_cont_iie": 0.465598,
    "S_cont_ite": 0.554948,
}
#: The efficient SD of the null and power rows' effects, for the design test's power and size.
NULL_BOUNDS = {"null_iie_iie": 0.346737, "null_ide_ide": 1.267989}
RATE_LABELS = tuple(f"S_{name}" for name in ("ide", "iie", "ite"))


def efficient_sd(label: str, n: int = N) -> float:
    """The efficient SD of ``label`` at ``n``."""
    return EFFICIENCY_BOUNDS[label] / float(np.sqrt(n))


# ----------------------------------------------------------------------- property cells


def _robustness_cells() -> dict[str, tuple[str, ...]]:
    gated: list[str] = []
    reading: list[str] = []
    for name in ("S", "S0"):
        effects = law.effect_names(law.LAWS[name])
        for cell in CELLS[name]:
            for effect in effects:
                label = f"{name}_{cell}__{effect}"
                if cell in CONSISTENT[name]:
                    if (name, cell, effect) in PILOT_READINGS:
                        reading.append(label)
                    else:
                        gated.append(label)
                elif cell in MUST_FAIL[name]:
                    if (name, cell) not in PILOT_DEMOTED and MUST_FAIL[name][cell] == effect:
                        gated.append(label)
                    else:
                        reading.append(label)
                else:
                    reading.append(label)
    return {"mediation_robustness": tuple(gated), "mediation_robustness_reading": tuple(reading)}


def robustness_role(name: str, cell: str, effect: str) -> str:
    """``positive``, ``control`` or ``diagnostic`` for one robustness row."""
    if cell in CONSISTENT[name]:
        return "diagnostic" if (name, cell, effect) in PILOT_READINGS else "positive"
    if cell in MUST_FAIL[name] and (name, cell) not in PILOT_DEMOTED:
        return "control" if MUST_FAIL[name][cell] == effect else "diagnostic"
    return "diagnostic"


def necessity_effects(name: str) -> tuple[str, ...]:
    """The ``targeting_necessity`` effects of ``name`` whose ``b3`` row stays gated."""
    return tuple(
        effect for effect in NECESSITY[name] if (name, NECESSITY_CELL, effect) not in PILOT_READINGS
    )


NECESSITY_LABELS = tuple(
    f"{name}_{effect}" for name in NECESSITY for effect in necessity_effects(name)
)

PROPERTY_CELLS = {
    "interval_calibration": tuple(
        f"{label}__{kind}"
        for label in CALIBRATION_LABELS
        for kind in (POSITIVE, "shrunken_se_control", "noise_control")
    ),
    **_robustness_cells(),
    "root_n_and_efficiency": tuple(
        f"{label}__n_{size}" for label in RATE_LABELS for size in RATE_SIZES
    ),
    "root_n_rate": tuple(
        f"{label}__{kind}" for label in RATE_LABELS for kind in ("empirical_sd", "reported_se")
    ),
    "type_i_error": tuple(f"{name}_{effect}__sharp_null" for name, effect in TYPE_I.items()),
    "power": tuple(
        f"{name}_{effect}__alternative" for name, effects in POWER.items() for effect in effects
    ),
    "targeting_necessity": tuple(
        f"{label}__{arm}" for label in NECESSITY_LABELS for arm in ("targeted", "untargeted")
    ),
    "submodel_witness": tuple(f"{WITNESS_LABEL}__{arm}" for arm in WITNESS_ARMS),
}

# ----------------------------------------------------------------------- the record

SCENARIOS = {name: (*BLOCK_LABELS, *law.effect_names(law.LAWS[name])) for name in PRIMARY_LAWS}

STUDY = StudyRecord(
    name="Static and natural mediation effects",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "mediation_static",
    document="docs/technical-reference/method-evidence/mediation-effects.md",
    anchor="static-and-natural-mediation-effects",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    nuisance_count=6,
    margins=Margins(),
    implementation="cleverly-mediation-static",
    reference=None,
    pending_reference="medoutcon",
    pending_reason=(
        "medoutcon runs locally in a later phase (plan X5 5.5); R package downloads are "
        "blocked on the cloud runners"
    ),
    comparison="matching implementation",
    failure_bound={"cleverly-mediation-static": FAILURE_BOUND},
    modules=(
        "tests/studies/mediation_static.py",
        "tests/studies/mediation_static_properties.py",
        "tests/studies/mediation_static_pilot.py",
        "tests/studies/mediation_static_sizing.py",
        "tests/studies/_mediation_static_law.py",
        "src/cleverly/estimators/mediation.py",
        "src/cleverly/estimators/_mediation_nuisance.py",
        "src/cleverly/estimators/_mediation_targeting.py",
        "src/cleverly/data/mediation_data.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.mediation_static",
    properties_module="tests.studies.mediation_static_properties",
    property_cells=PROPERTY_CELLS,
    efficiency_bounds={label: EFFICIENCY_BOUNDS[label] for label in RATE_LABELS},
    calibration_efficiency_ratio=False,
    publication_policy="gated",
)

CONFIGURATION = {
    "laws": {
        name: {
            "g": m.g,
            "q": m.q,
            "m1": m.m1,
            "m2": m.m2,
            "y": m.y,
            "has_z": m.has_z,
            "continuous": m.continuous,
        }
        for name, m in law.LAWS.items()
    },
    "estimator": (
        "MediationTMLE(functional='interventional' with Z, 'natural' without, cross_fit=True, "
        f"n_folds={law.N_FOLDS}, g_bounds='auto' (5 / (sqrt(n) log n)), tol=1e-10)"
    ),
    "learners": {
        "g, q": "unpenalized logistic GLM (IRLS) on the engine's design",
        "b": "unpenalized logistic GLM with the A x M2 product (quasi-binomial for S_cont)",
        "h, r": "additive cubic B-splines (5 quantile knots) with M1 interactions, logistic, C=1e4",
        "u, v": "per-arm additive cubic-spline least squares on W",
    },
    "wrong_versions": {
        **{tag: f"perturbed oracle: logit shift {tag}" for tag in law.PERTURBATIONS},
        "g2": "GLM without W1",
        "h1": "GLM of A on W only",
        "h2": "GLM without M1",
        "b2": "GLM on (A, Z, W) only",
        "b3": "GLM without M2 and A x M2",
        "p1": "intercept-only pseudo-regressions",
        "p2": "main-effects least-squares pseudo-regressions on (A, W)",
    },
    "submodel_witness": (
        "law S, oracle h and r, the other learners as calibration; each fit targeted with "
        "the weighted per-block submodel and with the pooled multi-column one"
    ),
    "fit_seed": "stream_seed(record, '<stream>-fit', law, cell, replicate) % 2**31",
}


def fit_seed(stream: str, name: str, cell: str, replicate: int) -> int:
    """The ``random_state`` of one fit: its folds and learners."""
    return stream_seed(STUDY, f"{stream}-fit", name, cell, replicate) % (2**31)


def sample_seed(stream: str, name: str, cell: str, replicate: int) -> int:
    """The sample seed of one draw of a named stream."""
    return stream_seed(STUDY, stream, name, cell, replicate)


# ----------------------------------------------------------------------- the primary phase


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample of ``scenario`` from an explicit seed, and its truths."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{SLUG} has no scenario {scenario!r}")
    reference = truths(scenario)
    return law.LAWS[scenario].draw(n, seed), {k: reference[k] for k in SCENARIOS[scenario]}


def primary_rows(
    result: Any, scenario: str, replicate: int, n: int, record: StudyRecord
) -> list[dict[str, Any]]:
    """The primary rows of one fit of the truth cell."""
    reference = truths(scenario)
    names = dict(zip(BLOCK_LABELS, law.block_names(), strict=True))
    rows = []
    for label in SCENARIOS[scenario]:
        estimate = result[names.get(label, label)]
        std_error, low, high = reported_inference(estimate)
        rows.append(
            {
                "implementation": record.implementation,
                "scenario": scenario,
                "replicate": replicate,
                "n": n,
                "estimand": label,
                "truth": reference[label],
                "estimate": float(estimate.psi),
                "inference_estimate": float(estimate.psi),
                "std_error": std_error,
                "ci_lower": low,
                "ci_upper": high,
                "inference_scale": "identity",
                "covered": int(low <= reference[label] <= high),
                "initial_estimate": float("nan"),
            }
        )
    return rows


def _primary(
    record: StudyRecord, key: tuple[str, int, int], frame: pd.DataFrame
) -> list[dict[str, Any]]:
    scenario, replicate, n = key
    seed = stream_seed(record, "fit_seed", "primary", scenario, replicate) % (2**31)
    result = law.fit(law.LAWS[scenario], frame, "truth", seed=seed)
    return primary_rows(result, scenario, replicate, n, record)


def _sample(record: StudyRecord, key: tuple[str, int, int]) -> pd.DataFrame:
    scenario, replicate, size = key
    return law.LAWS[scenario].draw(size, replicate_seed(record, scenario, replicate))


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

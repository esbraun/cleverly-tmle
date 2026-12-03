r"""Declared evidence for the static and natural mediation effects (plan X5 5.1-5.3 and 5.6).

The subject is :class:`~cleverly.estimators.mediation.MediationTMLE`: the three blocks
:math:`\theta(a', a^*)`, the interventional effects ``ide``, ``iie`` and ``ite`` with a
mediator-outcome confounder, and the natural effects ``nde``, ``nie`` and ``nte`` without one,
cross-fitted on ten folds at n = 2000.  The laws, learners and wrong versions are those of
:mod:`tests.studies._mediation_static_law`.

**Learners** (plan 5.3, the library's learner policy).  Every cell's correct nuisances are
correctly specified: the correct GLMs for ``g``, ``q`` and ``b``; for ``h`` and ``r`` a logistic
regression on the true logit (:class:`~tests.studies._mediation_static_law.TrueLogit`); and for
``u`` and ``v`` per-arm least squares on the law's true pseudo-regressions
(:class:`~tests.studies._mediation_static_law.TruePseudoRegression`).  The ``q3+L1u`` arm's ``u``
is its own class: per block ``(a', a*)`` and ``z``, least squares on 1 and the Lemma-1 target's
conditional mean at the cell's nuisance limits
(:class:`~tests.studies._mediation_static_law.Lemma1Regression`).  The truth cell, every
family and the correct versions of the robustness cells use this set; a robustness cell replaces
only its declared wrong versions.  [1] Theorem 3 covers nuisances consistent at a parametric
rate, and the study's claim does not cover adaptive nuisance fits, so it has no default-library
arm.

**Families** (:data:`PROPERTY_CELLS`, built by
:mod:`tests.studies.mediation_static_properties`):

- ``interval_calibration``, :data:`CALIBRATION_REPLICATES` draws at n = 2000: the three blocks
  and three effects on ``S``, ``Sv``, ``S0`` and ``S_cont``, and the three risk ratios on ``S``,
  27 gated rows (``__correctly_specified``), each with the shared shrunken-SE control (factor
  0.70) and noise control (one efficient SD), which must fail.  A risk-ratio row is read on the
  log scale, the estimate ``log psi`` against ``log`` of the truth with the log-scale SE and
  efficiency bound.  Each gated row reads calibrated, conservative, a finite-sample red or a
  defect suspect (``calibration_reading``, plan 5.1).
- ``calibration_reading``, no verdict: the nine ``S`` rows at n = 8000 (``__n_8000``), on the
  1,000 n = 8000 draws of ``root_n_and_efficiency``, each read against its prediction in
  :data:`READING_PREDICTIONS`.  The column ``calibration_reading`` is written on the gated rows
  only, since a reading has no colour.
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
- ``root_n_and_efficiency`` and ``root_n_rate``: law ``S``, n in {500, 2000, 8000}, 1,000
  draws each; the reported SE against the efficient SD of 5.2.  The rate rows are derived from
  that gated ladder.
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

**Calibration, before declaration** (plan 5.1, rev 8.2).  The family runs at
:data:`CALIBRATION_REPLICATES` (8,000), which keeps the 27-row pass at SE ratio 1 above 0.95 for
every row ``c`` up to about 1.21; a pilot row's ``c`` above that raises R
(:func:`~tests.studies.mediation_static_sizing.calibration_replicates_of`).  The screen
(:func:`~tests.studies.mediation_static_sizing.calibration_decision`) reads the gated arm on an
extended truth-cell pilot, which every declaration runs: the truth cell of the four laws with
the correctly specified ``h`` and ``r``, 4,000 draws each, on its own stream (``x5s-calpilot``).
Every pilot stream runs under the declared fresh seed root :data:`PILOT_SEED_ROOT`
(``"static-2"``), since static-1 drew from the same stream names.
Rows are read one at a time, never pooled.  With the family-wise bound at 3.56 SD over the 27
rows:

- a row beyond 3.56 SD of 1 (SE ratio, bootstrap SD) or of 0.95 (coverage, binomial SD) is a
  confirmed departure; a row between 2.576 and 3.56 SD on either leg sends its law to a
  12,000-draw follow-up on the same stream, where all of the law's rows are re-read on 16,000
  pooled draws, and a row beyond 3.56 SD there is confirmed and every other row cleared;
- a confirmed departure refuses the declaration only when the stage that confirmed it places
  its family-wise interval wholly in the run's defect-suspect region: an SE ratio below
  ``0.93 + 2.5758 sqrt(c / R)`` (0.952 at ``c = 0.572`` and R = 8,000), above
  ``1.07 + 2.5758 sqrt(c / R)`` (1.092), or a coverage below the point at which the run's exact
  99% lower end reaches 0.92 (0.9279).  Its exits are a code fix with the pilots re-run, or a
  learner change under a fresh declaration and pilot, never an owner row;
- every confirmed departure, refusing or not, owes a non-empty entry of :data:`DIAGNOSED`
  keyed ``(law, "truth", label)``, which the declaration commit message repeats.  A
  non-refusing departure goes to the run, which reads it by the rules below.

At the run a gated row reads, in this order: calibrated when it passes the band rules;
conservative when its 99% SE-ratio interval lies wholly above 1 with its lower end at or below
1.07 and the lower end of its exact 99% coverage interval is at or above 0.92 (published as
"conservative, by up to about 10%", never calibrated, the reading the S0 and Sv diagnosis
predicts for an SE that is too large); a finite-sample red only when its SE-ratio interval
contains 1, the upper end of its coverage interval is at or above 0.95, and the diagnosis
finds no defect; and otherwise a defect suspect.  The screen's operating characteristic for
one row (``screen_rates``) and the readings' designed chances are recomputed by the design
test.  Law ``S`` under-covers at n = 2000 (S iie about 0.936 with correct ``h`` and ``r``), a
documented finite-sample limitation read beside the gate, which is unchanged.

``mediation_static_pilot.ready`` refuses the declaration while the calibration R exceeds the
ceiling, either calibration stage is owed or incomplete, a refusing calibration departure
stands, a confirmed calibration departure or a flagged consistent row has no entry in
:data:`DIAGNOSED`, an entry is empty or stale, any cell (truth cells and extended pilots
included) refuses more than 0.005 of its draws, or an extended robustness pilot is owed.

**Reading, declared before any run** (plan 5.6).  A red calibration cell blocks the shipping
interval of its family and law and is read against the remainder before anything changes; a
wider band is never the fix.  A red consistent robustness cell withdraws its claim from the
contract.  A must-fail control that passes is a design defect: it is redesigned from a
recomputed prediction.  The ``g + q`` and ``q + p`` pairs have no must-fail cell: each is carried
by the exact-law pins of :mod:`tests.unit.test_remainder_mediation` and a reading (``g1+q3``,
``q3+p1``), and the contract states each as not robust in theory and not visible at n = 2000.
Since the static-2 engine pilot demoted ``g2+b1`` (:data:`PILOT_DEMOTED`), ``S`` has no must-fail
``g + b`` cell either: it is carried by the exact-law pin, the ``g2+b1`` reading (prediction
-0.40 on iie) and ``S0`` ``g2+b4``, and the contract states it as plan 5.3 says.  A reading has
no colour.  Study cost never justifies a weaker option.

Every red cell is diagnosed before it is routed.  A defect (an algorithm or design bug, an
inconsistent estimator) is fixed and re-run under a fresh declaration commit.  A red with no
defect is published red under ``reporting`` with an owner row, and that route is declared before
the repeat run.  For each family:

- ``interval_calibration``: each gated row is read as above.  A conservative row has no green
  calibration row and is owned by ``X5-conservative-se``, added with its claim in
  ``red_cells.CLAIMS`` in the PR that registers the result; a finite-sample red is published
  under ``reporting`` with an owner row; a defect suspect blocks the family's interval for that
  law until diagnosed.  Law ``S`` at n = 8000 is a reading.
- ``root_n_and_efficiency`` claims root-n behaviour and SE calibration, not attainment of the
  nonparametric bound (SE/eff about 0.97 to 0.99 on review 9's paired draws, drawn with
  correctly specified ``h`` and ``r`` and the static-1 per-arm spline ``u`` and ``v``; the run
  fits the class of 5.3).  A red rung means the reported SE is not near the efficient SD at
  that n.  The gated arm's paired draws exist only at n = 2000 and 8000, so the ``__n_500``
  rows' prediction is the engine pilot's n = 500 rung (``mediation_static_pilot.RUNG_CSV``),
  which the commit message of f10df7304 quotes.  The designed pass, with the static-2 readings as the
  truth: each gated rung needs a 99% coverage lower end of at least 0.90 at R = 1,000, which
  ``S`` iie at n = 2000 (coverage 0.937, the confirmed calibration row) meets with 0.949, ide
  with 0.998, ite with 0.999 and the n = 8000 rows with about 1, so the family passes with
  about 0.946, below 0.95 from the documented limitation of law ``S`` alone.  No replication is
  bought to clear it.  A red ``S`` iie rung at n = 2000 is published red and
  withdraws the efficiency claim for that effect; when its coverage interval contains 0.937
  and the effect's calibration row reads calibrated, it is read against the limitation of law
  ``S`` (5.1, :data:`DIAGNOSED`), not as a learner-rate defect.  At n = 500 alone, with 2000
  and 8000 green, a red rung is read as a finite-sample limit; any other red rung withdraws the
  efficiency claim for ``S`` and is diagnosed as a variance defect.
- the primary phase (:data:`PRIMARY_REPLICATES` draws of the truth cell on ``S`` and ``S0``) is
  gated on the same coverage floor; with ``S`` iie at 0.937 it passes with 0.983 for ``S`` iie
  and 0.998 for theta(1,0), and the primary family passes with about 0.980.  A red ``S`` iie or
  theta(1,0) primary row is read as the n = 2000 rung above, against that row's calibration
  reading.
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

**The comparator run** (X135; TRACKER Study queue item 70; plan 5.5).  ``medoutcon`` at the pinned
commit runs in a separate reference-only run of the shared driver on the committed subject rows:
:func:`reference_sample` re-draws each primary replicate of ``S`` and ``S0`` from its seed (no
subject fit), and R fits the cross-validated TMLE of each contrast with learners matched to the
truth cell (:mod:`tests.studies.mediation_static_reference`, ``medoutcon_learners.R``): the same
GLMs for ``g``, ``q`` and ``b``, the true-logit regressions for ``h`` and ``r``, and for ``u`` and
``v`` least squares on the law's true conditional means of ``medoutcon``'s own pseudo-outcomes
(its ``u`` is Lemma 1's, a different function from the subject's).  Both estimators are then
correctly specified on the same draws and differ by design in the folds (``medoutcon`` draws ten
per contrast), the targeting submodel and the variance (its initial EIF): documented
differences, not disagreements.  Every replicate of every estimand is paired
(:data:`COMPARATOR_DECLARATION`) and read under :data:`STUDY`'s margins (``equivalence.csv``: the
paired mean difference within 0.15 pooled SD, RMSE non-inferiority, and ``medoutcon``'s own bias
and coverage); no exact gate applies.  The NumPy mirror of ``medoutcon``
(:func:`~tests.studies.mediation_static_reference.mirror`) predicts the margins.  Two declared
mutations (:data:`~tests.studies.mediation_static_reference.MUTATION_ENV`, smoke only) show the
comparison sees a wrong input: ``flipped_treatment`` (every effect row's paired mean difference
beyond its margin) and ``permuted_mediators`` (the ``iie`` and ``nie`` rows beyond theirs).  On
``S`` the rows are handed sorted by ``Z``: ``medoutcon``'s ``fit_nuisance_v`` labels its two
outcome curves by first appearance, and a fold whose first training row has ``Z = 1`` swaps them
in the targeting (:func:`~tests.studies.mediation_static_reference.label_swap`; with the rows as
drawn the mirror's S coverage falls to 0.71 to 0.91).  The smoke's ``natural_order`` arm and its
fold-parity check (R's rows against the mirror refitted on ``medoutcon``'s own folds, within
``1e-6``, :func:`~tests.studies.mediation_static_reference.fold_parity`) show the swap and its
removal, and check the R learners.  The comparison speaks to the effects and blocks, not to
``medoutcon``'s ``u`` and ``v`` fits themselves.  **Declared before the run:** the mirror predicts
``medoutcon``'s own ``S`` ``iie`` coverage at 0.921 (SE ratio 0.943), whose 99% interval
narrowly misses the 0.90 floor.  If the run refuses only because ``medoutcon``'s ``S`` ``iie``
rows are red on coverage (under the independent performance, reference validity and failure
accounting gates) while every paired row passes, the registration declares
``accepted_reference_failure`` with that reason (law ``S``'s documented ``iie`` limitation,
compounded by ``medoutcon``'s initial-EIF variance) and reruns the same declared run to
finalize.  Any other refusal is a defect suspect diagnosed before registration.
Until the run is registered, ``equivalence.csv`` has no rows.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _mediation_static_law as law
from tests.studies import mediation_static_reference as reference_
from tests.studies.evidence import replication
from tests.studies.evidence.parity import ReferenceSample
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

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
#: efficient SD at n = 2000 (plan 5.3, appendix A.2), under the weighted per-block submodel and
#: the correctly specified pseudo-regression class fitted on the grid (rev 8.6): the projection
#: onto the true pseudo-regressions' span, which is the exact conditional mean whenever the
#: cell's ``b`` and ``q`` are correct (a consistent ``b`` or ``q3`` cell's limit is 0 by
#: robustness, not because the fit is exact).  The Lemma-1 arm fits its own class.  Every cell
#: not listed is 0.00.  The design test recomputes each on the law's quadrature with the engine.
LIMITS = {
    "S": {
        "g2+b1": (0.33, -0.44, 0.08),
        "g2+p1": (0.01, 1.82, 1.48),
        "q1+b1": (-2.17, 0.18, -2.68),
        "h1+b2": (3.64, -5.90, -0.00),
        "r1+b2": (-0.55, 1.59, 0.56),
        "g1+q3": (0.20, -0.09, 0.18),
        "h2+b3": (-0.21, 0.35, -0.00),
        "q3+L1u": (-0.02, 0.03, -0.00),
        "g1+b1": (-0.13, 0.14, -0.06),
        "q3+p1": (0.12, 0.09, 0.22),
    },
    "S0": {
        "g2+b4": (-0.05, 1.22, 0.64),
        "g2+p1": (-0.07, 2.52, 1.36),
        "h1+b2": (4.40, -8.33, -0.00),
        "h2+b3": (-0.34, 0.65, 0.00),
        "g1+b4": (-0.01, 0.28, 0.15),
    },
}
#: The untargeted plug-in's limit on the ``b3`` draws (``targeting_necessity``).
PLUG_IN_LIMITS = {"S": (2.61, -4.38, -0.11), "S0": (3.07, -5.79, 0.01)}

# ----------------------------------------------------------------------- the counts

#: The gated calibration family's draws per law (plan 5.1).
CALIBRATION_REPLICATES = 8_000
CALIBRATION_LAWS = ("S", "Sv", "S0", "S_cont")
#: The size of the ``S`` calibration readings, read on the ``root_n_and_efficiency`` draws.
CALIBRATION_READING_N = 8_000
#: Must-fail and reading cells, and the floor of the consistent family (plan 5.1).
ROBUSTNESS_REPLICATES = 2_000
#: The consistent family's ceiling, declared before any engine pilot by the rule of plan 5.1:
#: the larger of the plan's pilots' R at the declaration limit and the extended-pilot size.
R_MAX = 4_000
#: The consistent family's count, set by the declaration commit from the committed engine
#: pilot by :func:`tests.studies.mediation_static_sizing.size_family`, within ``[2,000, R_MAX]``.
#: ``None`` until then, and the property phase refuses.
CONSISTENT_REPLICATES: int | None = 2_000
#: Consistent rows the engine pilot moves to readings (``b_u`` at or above 0.25, or read by
#: the fixed path), as ``(law, cell, effect)``; set by the declaration commit.
PILOT_READINGS: frozenset[tuple[str, str, str]] = frozenset()
#: Must-fail cells the engine pilot moves to readings; set by the declaration commit.
#: The static-2 engine pilot demotes S g2+b1 (plan 5.1 and 5.3: retention 0.15 at its prediction
#: under the class of 5.3): its R_p = 1,000 iie mean, -0.397 own SD, does not reach 0.429.  It
#: becomes a reading; g+b is carried on S by the exact-law pin of 4.1 and that reading, and in the
#: study by S0 g2+b4.
PILOT_DEMOTED: frozenset[tuple[str, str]] = frozenset({("S", "g2+b1")})
#: The diagnosis of each flagged consistent row, as ``(law, cell, effect)``, and of each
#: confirmed calibration departure, as ``(law, "truth", label)``, to a non-empty sentence; set by
#: the declaration commit, whose message repeats them.  ``mediation_static_pilot.ready`` refuses
#: a flag or a confirmed departure with no entry, an empty entry and an entry the pilot no
#: longer flags or confirms.
_S_LIMITATION = (
    "The documented finite-sample limitation of law S (plan rev 8.9 5.1).  Law S's influence "
    "curve is heavy-tailed through theta(1,0): the mediator density ratio p(m | a*, w) / "
    "p(m | a', z, w) grows in M2, since Z shifts M2 by 0.6 on top of A's 0.5 (the grid IC D at "
    "the truth has kurtosis 1,093 for theta(1,0) and 2,751 for iie; static-1 diagnosis.md "
    "sections 4 and 6).  With correctly specified h and r the pooled 3,500 fresh draws read S "
    "iie coverage 0.936 and iie_rr 0.937 (review 9 pool_state.txt).  Static-1's low IC "
    "variance belonged to the pooled submodel (rows/X5/pilots/static-1/diagnosis-review.md "
    "sections 2 and 3) and the weighted submodel fixed it (rows/X5/pilots/static-1/remedy.md: "
    "with oracle h and r and the same fits, S iie coverage went from 0.910 to 0.948).  On the "
    "16,000 static-2 draws the RMS SE matches the empirical SD within 0.6%, so the IC variance "
    "is unbiased.  "
)


def _s_diagnosis(row: str, numbers: str, pure_ic: str, refusal: str, prediction: str) -> str:
    return (
        f"Confirmed at stage 2 (16,000 draws): {row}.  "
        + _S_LIMITATION
        + numbers
        + "  The coverage gap comes from a right-skewed SE that varies with the draw, and the "
        "draws with the smaller SE under-cover.  The pure-IC Wald interval sampling the "
        f"same tail {pure_ic} (diagnosis-review.md section 1), so the tail alone does "
        "not explain the gap; the remainder is a finite-sample effect of the targeted estimator "
        "under law S's density ratios, its mechanism not established, and no code defect is "
        "known.  " + refusal + prediction
    )


DIAGNOSED: dict[tuple[str, str, str], str] = {
    ("S", "truth", "iie"): _s_diagnosis(
        "SE ratio 0.968, coverage 0.937",
        "Here SD/eff 1.016, mean SE/eff 0.983, RMS SE/SD 1.000, the SE's CV 0.26 and its median "
        "0.928 of efficient.  Coverage with each draw's SE is 0.937, with one SE at the mean SE "
        "0.943 and with one SE at the RMS SE 0.951, so about half the gap is the low mean and "
        "half the dispersion; the half of the draws with the smaller SE covers 0.910.",
        "covers 0.948",
        "Outside the refusal region: the family-wise SE-ratio interval (0.948, 0.987) does not "
        "lie wholly below 0.952, and the coverage interval (0.931, 0.943) not wholly below "
        "0.9279, so the row goes to the run, ",
        "which reads it by 5.1 against the prediction 0.936.",
    ),
    ("S", "truth", "iie_rr"): _s_diagnosis(
        "SE ratio 0.967, coverage 0.938",
        "Here SD/eff 1.016, mean SE/eff 0.982, RMS SE/SD 0.994, the SE's CV 0.24 and its median "
        "0.935 of efficient.  Coverage with each draw's SE is 0.938, with one SE at the mean SE "
        "0.942 and with one SE at the RMS SE 0.948; the half of the draws with the smaller SE "
        "covers 0.923.",
        "is not computed for iie_rr (iie's covers 0.948)",
        "Outside the refusal region: the family-wise SE-ratio interval (0.946, 0.987) does not "
        "lie wholly below 0.952, and the coverage interval (0.932, 0.944) not wholly below "
        "0.9279, so the row goes to the run, ",
        "which reads it by 5.1 against the prediction 0.937.",
    ),
    ("S", "truth", "theta10"): _s_diagnosis(
        "SE ratio 0.979, coverage 0.942",
        "Here SD/eff 1.013, mean SE/eff 0.992, RMS SE/SD 0.997, the SE's CV 0.19 and its median "
        "0.952 of efficient.  Coverage with each draw's SE is 0.942, with one SE at the mean SE "
        "0.946 and with one SE at the RMS SE 0.949; the half of the draws with the smaller SE "
        "covers 0.918.",
        "covers 0.953",
        "Outside the refusal region: the family-wise SE-ratio interval (0.960, 0.999) does not "
        "lie wholly below 0.952, and the coverage interval (0.936, 0.948) not wholly below "
        "0.9279, so the row goes to the run, ",
        "which reads it by 5.1.",
    ),
}
#: The calibration family's designed pass at R = 8,000 and c = 0.572 when its 27 rows' true SE
#: ratios are iid ``N(1, tau^2)``, by ``tau`` (``mediation_static_sizing.tau_family_pass``).
CALIBRATION_DESIGNED_PASS = {0.0: 1.0, 0.01: 0.994, 0.015: 0.871, 0.02: 0.486, 0.03: 0.030}
#: The screen's operating characteristic for one row at c = 0.572 (plan 5.1's table), by the
#: row's true SE ratio: ``(refused, confirmed and sent to the run, read a defect suspect at
#: the run)``, recomputed by the design test through ``calibration_decision``.
CALIBRATION_SCREEN_RATES = {
    0.90: (0.79, 0.21, 1.00),
    0.92: (0.18, 0.82, 1.00),
    0.93: (0.04, 0.96, 0.995),
    0.94: (0.005, 0.99, 0.92),
    0.96: (0.000, 0.91, 0.17),
    1.00: (0.000, 0.001, 0.000),
    1.09: (0.000, 1.00, 0.41),
    1.12: (0.12, 0.88, 1.00),
}
#: The run's designed readings of one row at R = 8,000 and c = 0.572, by true SE ratio:
#: ``(calibrated, conservative)`` (plan 5.1).
CALIBRATION_READINGS = {
    1.00: (1.000, 0.000),
    1.03: (0.984, 0.016),
    1.05: (0.42, 0.58),
    1.07: (0.005, 0.990),
    1.10: (0.000, 0.17),
}
#: The chance that a clean family owes at least one 12,000-draw follow-up.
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
PRIMARY_N = N
PRIMARY_LAWS = ("S", "S0")

#: The fresh pilot's seed root (plan 5.3, "Seed streams"): design review static-1 already drew
#: from the pilot streams' names, so every pilot stream label, its ``-fit`` stream and every
#: pilot bootstrap tag is read under ``"<label>/<root>"``.  A later fresh pilot declares a new
#: root here, in its declaration commit.
PILOT_SEED_ROOT = "static-2"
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
#: The gated calibration row's suffix, as in the CDE study's calibration cell.
POSITIVE = "correctly_specified"
#: The readings of the calibration family (plan 5.1): law ``S`` at n = 8000.
CALIBRATION_READING = "calibration_reading"
S_READING_LABELS = labels("S")
S_READING = "n_8000"
#: Each ``calibration_reading`` cell's prediction, ``(SE ratio, coverage)``, declared before the
#: run (plan 5.1, 5.6): the correctly specified arm of review 9's paired draws at n = 8000
#: (``rows/X5/scripts/review9/paired_read.txt``, 600 draws, its ``param`` columns), drawn with
#: correctly specified ``h`` and ``r`` and the static-1 per-arm spline ``u`` and ``v``; the run
#: fits the class of 5.3.
READING_PREDICTIONS: dict[str, tuple[float, float]] = {
    "S_theta11__n_8000": (0.985, 0.943),
    "S_theta10__n_8000": (1.004, 0.935),
    "S_theta00__n_8000": (1.068, 0.958),
    "S_ide__n_8000": (1.067, 0.960),
    "S_iie__n_8000": (1.020, 0.953),
    "S_ite__n_8000": (1.062, 0.963),
    "S_ide_rr__n_8000": (1.080, 0.950),
    "S_iie_rr__n_8000": (1.017, 0.947),
    "S_ite_rr__n_8000": (1.074, 0.962),
}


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


def efficiency_cost(summary: pd.DataFrame) -> float:
    """The cost of a wrong ``g`` or ``r`` (plan 5.3): own SD over efficient SD, rounded down.

    The largest ratio of a row's empirical SD to its effect's efficient SD at n = 2000, over the
    gated consistent ``mediation_robustness`` rows whose cell has a wrong treatment model
    (``g``) or a wrong mediator-density model through ``r``, rounded down to 0.1.
    """
    rows = summary.loc[
        (summary["property"] == "mediation_robustness") & (summary["role"] == "positive")
    ]
    ratios = []
    for cell, empirical in zip(rows["cell"], rows["empirical_se"], strict=True):
        head, effect = str(cell).split("__")
        name, arm = head.split("_", 1)
        if arm in CONSISTENT[name] and any(part[0] in "gr" for part in arm.split("+")):
            ratios.append(float(empirical) / efficient_sd(f"{name}_{effect}"))
    if not ratios:
        raise ValueError("no consistent g or r row to read the efficiency cost from")
    return float(np.floor(max(ratios) * 10.0 + 1e-9) / 10.0)


def efficiency_cost_sentence(summary: pd.DataFrame) -> str:
    """The contract's sentence on the cost of a wrong ``g`` or ``r`` (plan 5.3)."""
    return (
        "With a wrong treatment or mediator-density model the targeted estimate stays "
        f"consistent, but its SD at n = 2000 reached {efficiency_cost(summary):.1f} times the "
        "efficient SD in the study's cells."
    )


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
    CALIBRATION_READING: tuple(f"{label}__{S_READING}" for label in S_READING_LABELS),
}

# ----------------------------------------------------------------------- the record

SCENARIOS = {name: (*BLOCK_LABELS, *law.effect_names(law.LAWS[name])) for name in PRIMARY_LAWS}

STUDY = StudyRecord(
    name="static and natural mediation effects",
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
        "medoutcon runs locally as a reference-only run (X135, TRACKER Study queue item 70); "
        "R package downloads are blocked on the cloud runners"
    ),
    comparison="matching implementation",
    failure_bound={"cleverly-mediation-static": FAILURE_BOUND, "medoutcon": FAILURE_BOUND},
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
        "h, r": "logistic regression on the true logit, expit(a + b logit truth), fitted per fold",
        "u, v": "per-arm least squares on the law's true pseudo-regressions u and v of (A, W)",
        "u of q3+L1u": (
            "per block (a', a*) and z, least squares on 1 and the Lemma-1 target's conditional "
            "mean at the cell's nuisance limits"
        ),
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


#: The record fields the comparator run declares (``regenerate.py --reference-only``); the
#: registration commit moves them into :data:`STUDY`.
COMPARATOR_DECLARATION: dict[str, Any] = {
    "reference_replicates": dict.fromkeys(SCENARIOS, PRIMARY_REPLICATES),
    "reference_scenarios": dict(SCENARIOS),
    # The trigger declared before the run (module docstring) fired: the run at 6cc330f7
    # refused only on medoutcon's own S iie coverage, with every paired row passing.
    "accepted_reference_failure": (
        "medoutcon's own S iie coverage is 0.9175 (99% interval 0.8949 to 0.9367, SE ratio "
        "0.934) against the 0.90 floor, as the NumPy mirror predicted before the run (0.921): "
        "law S's documented iie limitation at n = 2,000, compounded by medoutcon's variance "
        "from the initial rather than the targeted EIF.  Its bias is equivalent (-2.9e-4), and "
        "every paired row passes (S iie paired difference 6.9% of its margin)"
    ),
}
#: The comparator's declared environment: no mutation (the smoke's controls set one).
REFERENCE_ENVIRONMENT = reference_.ENVIRONMENT
#: The comparator's pins, for the manifest's ``generated_with.reference`` block.
REFERENCE_METADATA = {
    "medoutcon_version": "0.2.5",
    "medoutcon_source_commit": "307b576790e52c70d05fef8af00e9a88a2147e06",
    "sl3_version": "1.4.5",
    "sl3_source_commit": "4bb008e655592123e11cc0135fa1c52d19d2e37a",
    "r_base_image": (
        "rocker/r-ver:4.5.2@sha256:fd4ccdd3a4a6f7ef805e2daeee2a0fe3bf126bc231f36351223baecf5a595a4c"
    ),
    "reference_construction": (
        "medoutcon(estimator='tmle', contrast=(a', a*)) once per contrast, ten folds each, "
        "g_bounds 5 / (sqrt(n) log n); effects as contrast differences of estimates and EIFs; "
        "learners matched to the truth cell (medoutcon_learners.R); rows with Z handed sorted by "
        "Z, so no fold triggers fit_nuisance_v's label swap"
    ),
    "archive_sha256": "printed by the image build (GitHub archives); recorded in the run log",
    "reference_learners": "tests/canonical/medoutcon/medoutcon_learners.R",
}


def reference_sample(scenario: str, n: int, replicate: int) -> ReferenceSample:
    """The R ``medoutcon`` input of one paired replicate: the record's draw, as drawn."""
    frame, reference = draw_scenario(scenario, n, replicate)
    seed = stream_seed(STUDY, "x135-mutation", scenario, replicate)
    return ReferenceSample(
        frame=reference_.columns(frame, reference_.mutation(), seed), truths=reference
    )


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


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Primary replicate ``replicate`` of ``scenario``, from this study's own seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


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

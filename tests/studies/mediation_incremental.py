r"""Declared evidence for the incremental (IPSI) mediation effects (plan X5 5.1, 5.4 and 5.6).

The subject is :class:`~cleverly.estimators.mediation.MediationTMLE` with
``functional="incremental"``: the blocks :math:`\theta_{1,0}`, :math:`\theta_{1,\delta}` and
:math:`\theta_{2,\delta}` of Hejazi et al. (2023) and the effects ``de_ipsi``, ``ie_ipsi`` and
``te_ipsi`` at :math:`\delta \in \{0.5, 2\}` in one fit, cross-fitted on ten folds at n = 2000,
on laws ``S`` and ``S0``, under the weighted per-block ``b`` tilt the declared ``b``-tilt check
(:mod:`tests.studies.mediation_incremental_btilt`) selected.  The laws, learners and truths are
those of :mod:`tests.studies._mediation_incremental_law`; every fit uses the correctly specified
learners, with a robustness cell's declared wrong versions in place of their correct ones.  The
slow-g ladder is its own reporting study (:mod:`tests.studies.mediation_incremental_slow_g`).

**Kinds after the weighted recompute.**  Plan 5.1 fixes a must-fail kind before the pilot from
its prediction, the limit over own/eff at n = 2000, on the effect with the largest prediction;
the own/eff (:data:`OWN_OVER_EFFICIENT`) come from a Monte Carlo of the shipped engine (1,000
draws a cell, ``rows/X5/pilots/ipsi-weighted-limits/ownsd_engine.py`` in the plans).  Against
plan 5.4's pooled table: ``S q1+b1`` stays must-fail on ``te[2]`` (prediction -2.29); ``S r1+b1``
becomes a reading (largest prediction ``te[2]`` -0.32, carried by its exact-law pin
``test_uncovered_errors_miss_the_truth[rb]`` and the contract line "not robust in theory; the
study cannot see the failure at n = 2000"); ``S q1+p1`` becomes must-fail on ``de[2]`` (-0.96);
``h1+b2`` stays on ``de[2]`` (``ie``'s own SD collapses at fixed nuisance limits); the ``g``
cells' limits are for reference and the pilot's one-sided bound classifies them (``g1+p1``
must-fail on ``te[2]``).  Every consistent cell's limit is 0.00.

**Families** (:data:`PROPERTY_CELLS`, built by
:mod:`tests.studies.mediation_incremental_properties`), each fixed from the committed ipsi-1
pilots (:func:`~tests.studies.mediation_incremental_pilot.classify_committed`):

- ``interval_calibration``, :data:`CALIBRATION_REPLICATES` (8,000) draws a law: five blocks and
  six effects on ``S`` and ``S0``, 22 gated rows, each with the shared shrunken-SE (0.70) and
  noise controls.  Each gated row also reads calibrated, conservative, a finite-sample red or a
  defect suspect at R = 8,000 (plan 5.1).  Prediction: the ``S0`` rows and the ``S`` blocks and
  ``te`` rows read calibrated; the ``S`` ``de`` and ``ie`` rows read SE ratios of 0.953 to 0.974
  (stage 2, 16,000 draws), at the band's edge, and the chance that none of them reads a defect
  suspect is about 0.35 to 0.39 on the stage-2 readings (0.71 on the 12,000 follow-up draws
  alone, and about 1.00 halfway to nominal).  Their route is :data:`CALIBRATION_ROUTE`, an
  amendment of plan 5.1 and 5.6 declared after the ipsi-1 pilot by Eric's decision
  (2026-12-02); with it the chance that no S de or ie row reads a defect suspect is about 0.98
  to 0.996 (:data:`ROUTE_CHANCES`, :data:`ROUTE_FAMILY`).
- ``calibration_reading``, no verdict: the 11 ``S`` rows at n = 8000 on their own 4,000 draws
  (an SE-ratio SD of about 0.012), each against :data:`READING_PREDICTIONS`; they are read
  beside the ``S`` shortfall at n = 2000 and decide nothing.
- ``mediation_robustness``: the consistent family at :data:`CONSISTENT_REPLICATES` (4,400, by
  the fixed path of 5.1 within R_max 5,600; designed pass 0.951 at the rule's s = 0.003, 0.916
  at s = 0.005, 0.982 with every extended mean) and every other cell at
  :data:`ROBUSTNESS_REPLICATES` (2,000).  A consistent row is a positive (the 99% bias interval
  inside 0.25 own SD), except ``S q2 te[0.5]`` (:data:`PILOT_READINGS`, ``b_u`` 0.25 or more after
  diagnosis).  A must-fail cell's declared effect is a control read on the side of its limit;
  every control is predicted at least 0.56 own SD beyond the truth on its side, so each passes
  with about 1.  Every other row and every reading cell is filed under
  ``mediation_robustness_reading``, against :data:`LIMITS` and the pilot means
  (``tests/studies/mediation_incremental_pilot.csv``).
- ``g_targeting_necessity``, :data:`G_TARGETING_REPLICATES` draws a law on ``x5i-gtilt``: ``g1``
  fitted as shipped (a reading) and re-targeted on the same fits without the ``g`` tilt (M12),
  whose ``te[0.5]`` is the control on the side of its limit (pilot +0.71 on S, +0.81 on S0).
  The paired displacement, untilted minus tilted on ``te[0.5]``, is a reading
  (``..._te_x0.5__displacement``; pilot 0.87 and 0.91 of the tilted arm's SD, 2.9 and 2.8 of its
  own), which shows the tilt is what moves the estimate.  The displacement row is written with
  truth 0 and the tilted fit's SE, so its published ``coverage`` and ``se_ratio`` mean nothing and
  no verdict reads them; its ``standardized_bias`` is the displacement in its own SD (the 2.9 and
  2.8), and the 0.87 and 0.91 are its ``bias`` over the tilted row's own SD.
- ``targeting_necessity``: the ``b3`` cell's draws read twice, targeted (a positive) and as the
  untargeted plug-in on the same fits (a control), on ``de`` and ``ie`` at both deltas; the
  smallest predicted displacement is S0 ``de[0.5]``, about 0.33 against 0.25.  The plug-in row
  borrows the targeted fit's SE, so its published coverage and SE ratio read that SE; no verdict
  reads them.
- ``type_i_error``, 1,000 draws: ``ie`` on null-iie and ``de`` on null-ide at both deltas
  (truths exactly 0).  The reviewer's 1,000-draw probe (design review ipsi-1, m1) read rejection
  0.049 to 0.056 and SE ratios 0.95 to 1.01, so each passes with about 1.
- ``power``, 1,000 draws: ``de[0.5]`` and ``ie[2]`` on each law, against 0.80 (S ``ie[2]`` 0.912
  designed, about 0.89 at the pilot's SE; each passes with about 1).

The primary phase fits the truth cell on ``S`` and ``S0``, :data:`PRIMARY_REPLICATES` draws, and
is predicted to pass with about 0.98.  The comparator, ``medshift`` on ``S0``, runs in a later
local phase, so the record declares it pending.

**Reading, declared before the run** (plan 5.6, with the calibration route amended after the
ipsi-1 pilot).  A red calibration row follows :data:`CALIBRATION_ROUTE`; a wider band is never
the fix.  A red consistent robustness row
withdraws its claim from the contract.  A must-fail control that passes is a design defect and
is redesigned from a recomputed prediction.  A red untilted M12 control or plug-in control
falsifies the prediction that the tilt is needed there: the prediction is recomputed and the
claim withdrawn.  A red type-I row blocks the test claim for that effect; a red power row
withdraws the power statement.  The ``g``, ``g+h``, ``g+r``, ``g+q``, ``g+b`` and ``r+b`` pairs
have no must-fail cell: each is carried by its exact-law pin, a reading cell and the contract
line above.  Every red cell is diagnosed before it is routed; a defect is fixed and re-run
under a fresh declaration commit.

**Rerun, declared 2026-12-31 (X352).**  The direct and indirect effects now count the rows that
both blocks share: hidden variance is added and the interval is a skew-widened ``t``.  The reason
is *invalidated*.  Refits of the committed draws of the calibration, power and type-I families
project one failed verdict: the power of S ``ie[2]`` falls from 0.880 to 0.795, against 0.80.  The
other verdicts of those families stand.  The diagnosis is no defect: on the 8,000 calibration
draws the earlier interval missed 3.6% on the far side of the truth, and this one 2.4%.  Laws,
seeds, counts, margins and readings are unchanged, so the red power row withdraws the power
statement of that effect.
"""

from __future__ import annotations

from functools import cache, partial
from typing import Any

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _mediation_incremental_law as law
from tests.studies import _mediation_static_law as static
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

SLUG = "mediation-incremental"
N = law.N

#: The effect labels in the order of every limit tuple: per ``delta``, de, ie, te.
EFFECT_LABELS = tuple(f"{stem}[{delta:g}]" for delta in law.DELTAS for stem in ("de", "ie", "te"))

#: Must-fail cells and the effect each control row reads (plan 5.4, re-chosen after the
#: weighted recompute; see the module docstring).
MUST_FAIL = {
    "S": {
        "q1+b1": "te[2]",
        "g1+p1": "te[2]",
        "h1+b2": "de[2]",
        "q1+p1": "de[2]",
    },
    "S0": {"g1+p1": "te[2]", "h1+b2": "de[2]"},
}
#: Cells read against their prediction with no verdict: the ``g``, ``g+h``, ``g+r``, ``g+q``,
#: ``g+b`` and ``r+b`` pairs, which the exact-law pins of plan 4.1 carry.
READING = {
    "S": ("r1+b1", "g2+b3", "g1+b1", "g1+q1", "g1", "g1+h1", "g1+r1", "g2"),
    "S0": ("g1+b4", "g2+b3", "g1", "g1+h1"),
}
CONSISTENT = {
    "S": (
        "q1",
        "q2",
        "h1",
        "h2",
        "r1",
        "b1",
        "b2",
        "b3",
        "p1",
        "p2",
        "q1+h1",
        "q1+r1",
        "h1+r1",
        "h1+p1",
        "r1+p1",
        "b1+p1",
        "b2+p2",
    ),
    "S0": ("h1", "h2", "b2", "b3", "b4", "p1", "p2", "h1+p1", "b2+p2", "b4+p1"),
}
CELLS = {name: (*CONSISTENT[name], *MUST_FAIL[name], *READING[name]) for name in ("S", "S0")}

#: Each robustness cell's large-n limit under the weighted per-block ``b`` tilt, the effects of
#: :data:`EFFECT_LABELS` minus the truth in efficient SD at n = 2000: the in-sample fit on the
#: law's quadrature with the cell's nuisance limits and the correctly specified
#: pseudo-regression class fitted there (plan 5.4, appendix A.2).  Every cell not listed is
#: 0.00.  The design test recomputes each with the engine.
LIMITS = {
    "S": {
        "q1+b1": (1.45, 0.19, 2.84, -1.65, 0.23, -2.93),
        "r1+b1": (0.35, -0.21, 0.29, 0.05, -0.31, -0.43),
        "g1+p1": (-0.11, -0.91, -1.60, 0.17, 0.79, 1.67),
        "h1+b2": (-1.77, 2.01, 0.00, 2.78, -3.32, -0.00),
        "q1+p1": (-0.98, 0.95, -0.25, -0.91, 0.80, -0.47),
        "g2+b3": (-0.14, 0.02, -0.21, 0.01, 0.14, 0.26),
        "g1+b1": (-0.10, -0.03, -0.23, 0.05, 0.10, 0.28),
        "g1+q1": (-0.01, -0.01, -0.04, 0.01, 0.01, 0.03),
        "g1": (-0.03, -0.02, -0.08, 0.03, 0.02, 0.08),
        "g1+h1": (-0.03, -0.02, -0.08, 0.03, 0.02, 0.08),
        "g1+r1": (-0.03, -0.02, -0.08, 0.03, 0.02, 0.08),
        "g2": (-0.01, -0.01, -0.04, 0.01, 0.01, 0.03),
    },
    "S0": {
        "g1+p1": (-0.26, -0.94, -1.41, 0.02, 1.34, 1.55),
        "h1+b2": (-1.47, 1.94, -0.00, 4.26, -5.38, -0.00),
        "g1+b4": (-0.07, -0.10, -0.20, 0.06, 0.12, 0.23),
        "g2+b3": (-0.11, 0.05, -0.11, -0.01, 0.18, 0.19),
        "g1": (-0.03, -0.03, -0.08, 0.03, 0.03, 0.08),
        "g1+h1": (-0.03, -0.03, -0.08, 0.03, 0.03, 0.08),
    },
}
#: Each control cell's own SD over the efficient SD at n = 2000 on every effect of
#: :data:`EFFECT_LABELS`, from the engine Monte Carlo of the module docstring (1,000 draws a
#: cell); a prediction is the limit over this.  A ``g`` cell's prediction is its pilot (5.4), so
#: its entry is for reference.
OWN_OVER_EFFICIENT = {
    "S": {
        "q1+b1": (0.956, 0.954, 1.245, 1.006, 0.935, 1.281),
        "g1+p1": (1.158, 1.222, 1.006, 1.226, 1.272, 1.004),
        "h1+b2": (0.573, 0.090, 1.005, 0.505, 0.086, 1.008),
        "q1+p1": (1.169, 1.036, 1.112, 0.952, 0.905, 1.099),
        "r1+b1": (1.694, 1.748, 1.351, 1.657, 1.728, 1.363),
        "g1+no_g_tilt": (1.165, 1.248, 0.965, 1.138, 1.240, 0.987),
        "b3+plug_in": (0.532, 0.228, 0.944, 0.491, 0.129, 0.934),
    },
    "S0": {
        "g1+p1": (1.116, 1.251, 0.962, 1.210, 1.318, 0.958),
        "h1+b2": (0.697, 0.135, 0.997, 0.706, 0.118, 1.003),
        "g1+no_g_tilt": (1.153, 1.390, 0.945, 1.209, 1.396, 0.978),
        "b3+plug_in": (0.704, 0.263, 0.998, 0.721, 0.248, 0.998),
    },
}
#: The second estimators' controls and the effect each must fail on: M12, ``g1`` without the
#: ``g`` tilt (``g_targeting_necessity``), on ``te[0.5]``.
CONTROLS = {"S": {"g1+no_g_tilt": "te[0.5]"}, "S0": {"g1+no_g_tilt": "te[0.5]"}}
#: ``targeting_necessity``: the ``b3`` cell's untargeted plug-in, gated on the effects whose
#: prediction reaches 0.377 (every ``de`` and ``ie``; the ``te`` rows predict at most 0.14).
NECESSITY_CELL = "b3"
NECESSITY = dict.fromkeys(("S", "S0"), ("de[0.5]", "ie[0.5]", "de[2]", "ie[2]"))
#: The controls' large-n limits under the weighted tilt, in efficient SD, as :data:`LIMITS`:
#: M12 with ``g`` held at ``g1`` (5.4's +0.71 and +0.74 on ``te[0.5]``) and the ``b3`` plug-in.
CONTROL_LIMITS = {
    "S": {
        "g1+no_g_tilt": (0.36, 0.05, 0.71, -0.06, -0.20, -0.45),
        "b3+plug_in": (-0.64, 0.81, 0.13, 2.28, -2.77, -0.10),
    },
    "S0": {
        "g1+no_g_tilt": (0.48, 0.04, 0.74, -0.04, -0.35, -0.45),
        "b3+plug_in": (-0.39, 0.53, 0.01, 3.27, -4.11, 0.01),
    },
}
#: The ipsi-1 pilot's diagnoses (plan 5.1, 5.6; rows/X5/progress.md, 2026-12-02).
_Q_REMAINDER = (
    "Finite-n second-order remainder of the wrong q, no defect: the limit is 0.00, and the "
    "gap to the truth cell on the same draws halves with each fourfold n (S q1 te[2] -0.31,"
    " -0.14, -0.07 own SD, q2 te[2] +0.35, +0.15, +0.08 and q2 te[0.5] -0.35, -0.17, -0.08 "
    "at n = 500, 2000, 8000; rows/X5/pilots/ipsi-1/qscale.txt), so it is O(1/n) and leaves "
    "the root-n theory intact.  q1+h1 was not on the n-ladder; its te[2] row moves with "
    "q1's (q1+h1 te[2] -0.140 against q1 te[2] -0.147 on the extended pilots)."
)
_SE_FINITE = (
    "Finite-sample spread, no defect: the IC SE estimates the efficient SD (SE ratio times "
    "own/eff is 1.00 to 1.01 on the engine pilot), while the n = 2000 SD exceeds it by 3 to"
    " 5% on S de and ie (SE ratio 0.953 to 0.974 on the 16,000 pooled stage-2 draws; S0 "
    "does not), and the SE ratio rises toward 1 with n on the slow-g pilot's truth cell "
    "(0.90 to 0.94 at n = 500, 0.96 to 1.00 at n = 8000 on 1,000 draws). None refuses: "
    "no family-wise interval lies wholly in the defect-suspect region.  They are below 1, "
    "so the conservative reading does not apply; at R = 8,000 a row needs a true SE ratio "
    "above about 0.952 to clear the band, and the chance that no S row reads a defect "
    "suspect is about 0.35 to 0.39 on the stage-2 readings (design review ipsi-1, M1).  "
    "The run reads them by CALIBRATION_ROUTE."
)
#: Each row the pilots flag, confirm or demote, with its diagnosis (plan 5.1, 5.6).
DIAGNOSED: dict[tuple[str, str, str], str] = {
    ("S", "q1", "te_ipsi[odds x2]"): _Q_REMAINDER,
    ("S", "q2", "te_ipsi[odds x0.5]"): _Q_REMAINDER,
    ("S", "q1+h1", "te_ipsi[odds x2]"): _Q_REMAINDER,
    ("S", "truth", "de_ipsi[odds x0.5]"): _SE_FINITE,
    ("S", "truth", "de_ipsi[odds x2]"): _SE_FINITE,
    ("S", "truth", "ie_ipsi[odds x0.5]"): _SE_FINITE,
    ("S", "truth", "ie_ipsi[odds x2]"): _SE_FINITE,
}

# ----------------------------------------------------------------------- the slow-g ladder

#: The ``g_slow`` ladder of plan 5.4: law S, ``t_n = 0.84 (n / 500)^(-r)``.  The n = 500 rung
#: is shared by both rates; only the r = 1/3 rungs carry a coverage verdict.
SLOW_G_LAW = "S"
SLOW_G_SIZES = (500, 2_000, 8_000)
SLOW_G_GATED_RATE = 1.0 / 3.0
SLOW_G_RUNGS = (
    (500, 1.0 / 3.0),
    (2_000, 1.0 / 3.0),
    (8_000, 1.0 / 3.0),
    (2_000, 0.2),
    (8_000, 0.2),
)


def slow_g_cells(n: int) -> tuple[str, ...]:
    """The rung cells fitted at ``n``."""
    return tuple(law.slow_g_cell(size, rate) for size, rate in SLOW_G_RUNGS if size == n)


def slow_g_rate(n: int, cell: str) -> float:
    """The rate of the rung ``cell`` at ``n`` (the gated rate at the shared n = 500 rung);
    ``nan`` for the truth cell."""
    rates = [
        rate for size, rate in SLOW_G_RUNGS if size == n and law.slow_g_cell(size, rate) == cell
    ]
    return min(rates, key=lambda r: abs(r - SLOW_G_GATED_RATE)) if rates else float("nan")


#: The same limits under the pooled multi-column tilts (mutation M21), plan 5.4's table as
#: computed before the check; the design test recomputes the cells whose kind the switch moved.
POOLED_LIMITS = {
    "S": {
        "q1+b1": (1.04, 0.09, 1.98, -1.23, 0.18, -2.17),
        "r1+b1": (0.26, -0.04, 0.39, -0.10, -0.22, -0.56),
        "q1+p1": (0.00, -0.00, 0.00, -0.00, 0.00, -0.00),
    },
}


@cache
def truths(name: str) -> dict[str, float]:
    """Each block and effect of ``name`` by quadrature, keyed by the engine's names."""
    blocks = law.truth(law.LAWS[name])
    values = np.concatenate([blocks, law.effects(blocks)])
    return dict(zip((*law.block_names(), *law.effect_names()), values.tolist(), strict=True))


# ----------------------------------------------------------------------- seeds

#: The record's seeds, used by no other module (checked 2026-12-02); registering the record
#: brings them under ``tests/unit/test_study_seed_roots.py``.
SEED = 20261341
RESAMPLING_SEED = 20261342
#: The engine pilot's seed root: every pilot stream, its ``-fit`` stream and every pilot
#: bootstrap tag is read under ``"<label>/<root>"``, so a later fresh pilot declares a new root.
PILOT_SEED_ROOT = "ipsi-1"
#: The named streams of plan 5.4, and the pilots'.
STREAMS = {
    "calibration": "x5i-calibration",
    "robustness": "x5i-robustness",
    "g_targeting": "x5i-gtilt",
    "g_slow": "x5i-gslow",
    "type_i": "x5i-typei",
    "power": "x5i-power",
    "pilot": "x5i-pilot",
    "extended_pilot": "x5i-extpilot",
    "calibration_pilot": "x5i-calpilot",
    "primary": "x5i-primary",
    "calibration_reading": "x5i-calreading",
}
# Plan 5.4's ``x5i-controls`` is not used: the plug-in rides the ``b3`` draws and M12's
# untilted arm the ``x5i-gtilt`` draws, so no control draws anything of its own.


def sample_seed(stream: str, name: str, cell: str, replicate: int) -> int:
    """The sample seed of one draw of a named stream."""
    return stream_seed(STUDY, stream, name, cell, replicate)


def fit_seed(stream: str, name: str, cell: str, replicate: int) -> int:
    """The ``random_state`` of one fit: its folds."""
    return stream_seed(STUDY, f"{stream}-fit", name, cell, replicate) % (2**31)


@cache
def efficient_sds(name: str, n: int = N) -> dict[str, float]:
    """Each block's and effect's efficient SD at ``n``: the SD of its influence curve at the
    truth on the law's quadrature, over ``sqrt(n)``."""
    target = law.LAWS[name]
    fits = law.initial(target, static.grid(target), "truth", seed=0, population=True)
    targeting = fits.target()
    weights = np.asarray(fits.data.weights, dtype=float)
    weights = weights / weights.sum()
    curves = np.column_stack(
        [
            targeting.influence,
            *(targeting.influence[:, i] - targeting.influence[:, k] for i, k in law.contrasts()),
        ]
    )
    sd = np.sqrt(weights @ curves**2 / n)
    return dict(zip((*law.block_names(), *law.effect_names()), sd.tolist(), strict=True))


# ----------------------------------------------------------------------- labels

#: The short label of every block and effect, in the engine's order, for cell names.
SHORT = (
    "theta_nat",
    "theta_x0.5",
    "theta_x0.5_natm",
    "theta_x2",
    "theta_x2_natm",
    "de_x0.5",
    "ie_x0.5",
    "te_x0.5",
    "de_x2",
    "ie_x2",
    "te_x2",
)
#: Each short label's engine name, and each declared effect's (``de[0.5]``) engine name.
ENGINE = dict(zip(SHORT, (*law.block_names(), *law.effect_names()), strict=True))
EFFECT_ENGINE = dict(zip(EFFECT_LABELS, law.effect_names(), strict=True))
EFFECT_SHORT = dict(zip(EFFECT_LABELS, SHORT[5:], strict=True))
EFFECT_OF_ENGINE = {engine: label for label, engine in EFFECT_ENGINE.items()}
LAWS = ("S", "S0")


def labels(name: str) -> tuple[str, ...]:
    """The calibration labels of law ``name``: its five blocks and six effects."""
    return tuple(f"{name}_{short}" for short in SHORT)


# ----------------------------------------------------------------------- the counts

#: The ``interval_calibration`` draws per law: the joint SE and coverage need of plan 5.4 on the
#: screen's last stage (S at stage 2, S0 at stage 1), at its floor of 8,000; the coverage leg's
#: family pass there is 0.99999 (``mediation_incremental_pilot.classify_committed``).
CALIBRATION_REPLICATES = 8_000
#: The consistent family's count: 4,400 by the fixed path of plan 5.1 on the ipsi-1 engine
#: pilot and the extended pilots of its drivers (S q2 te[2], q1+h1 de[2], q1 te[2]), within
#: :data:`~tests.studies.mediation_incremental_sizing.R_MAX`.
CONSISTENT_REPLICATES = 4_400
#: Must-fail and reading cells (plan 5.4).
ROBUSTNESS_REPLICATES = 2_000
#: ``g_targeting_necessity`` draws per law: both arms on each.
G_TARGETING_REPLICATES = 2_000
NULL_REPLICATES = 1_000
POWER_REPLICATES = 1_000
#: The primary phase: the truth cell on ``S`` and ``S0`` (medshift's comparator law is S0).
PRIMARY_REPLICATES = 1_200
PRIMARY_N = N
#: The S calibration readings at n = 8000 (no verdict), on their own 4,000 draws, read beside
#: the S de and ie SE shortfall at n = 2000; they decide nothing (design reviews ipsi-1 M1 and
#: ipsi-2, finding 2).
CALIBRATION_READING = "calibration_reading"
CALIBRATION_READING_N = 8_000
CALIBRATION_READING_REPLICATES = 4_000
S_READING = "n_8000"
#: Each reading's prediction ``(SE ratio, coverage)``: the ipsi-1 slow-g pilot's truth cell at
#: n = 8000 (1,000 draws, ``mediation_incremental_pilot_gslow.csv``), effects only; a block's
#: prediction is the SE ratio 1 its n = 2000 calibration rows read.
READING_PREDICTIONS: dict[str, tuple[float, float]] = {
    **{f"S_{short}__{S_READING}": (1.0, 0.95) for short in SHORT[:5]},
    "S_de_x0.5__n_8000": (0.965, 0.932),
    "S_ie_x0.5__n_8000": (0.984, 0.946),
    "S_te_x0.5__n_8000": (0.963, 0.941),
    "S_de_x2__n_8000": (0.981, 0.945),
    "S_ie_x2__n_8000": (0.996, 0.943),
    "S_te_x2__n_8000": (0.965, 0.937),
}
#: The S rows the route can take: the de and ie calibration rows, diagnosed in DIAGNOSED.
ROUTE_LABELS = tuple(f"S_{stem}_x{d}" for d in ("0.5", "2") for stem in ("de", "ie"))
#: The value of a gated row's ``calibration_route`` column when the route takes it.
ROUTE_TAKEN = "finite_sample_shortfall"
#: The owner row of a red row the route takes.
ROUTE_OWNER = "X5-ipsi-finite-se"
#: The route of a red S de or ie calibration row at n = 2000.
CALIBRATION_ROUTE = (
    "Plan 5.1 and 5.6, amended after the ipsi-1 pilot by Eric's decision (2026-12-02, on design "
    "review ipsi-1 M1; re-reviewed in ipsi-2).  A gated S de or ie interval_calibration row at "
    "n = 2000 (ROUTE_LABELS) that is red only through its SE-ratio interval's lower end, with its "
    "coverage interval inside the band and its SE-ratio interval not wholly below the run's "
    "defect-suspect boundary (0.952 at R = 8,000, sizing.ROUTE_BOUNDARY), is the finite-sample "
    "SE shortfall diagnosed before the run (DIAGNOSED, _SE_FINITE), not a defect.  The summary "
    "marks it calibration_route = ROUTE_TAKEN (mediation_incremental_properties"
    ".calibration_route), which overrides the shared calibration_reading (defect_suspect, since "
    "its SE-ratio interval cannot contain 1) for that row; the row stays red.  It is admitted by an ACCEPTED_BY_EXCEPTION entry "
    "owned by ROUTE_OWNER, granted by that decision, whose replicates_sha256 the PR that "
    "registers the result fills in; that PR also adds the owner row and its claim in "
    "red_cells.CLAIMS.  The contract claims no calibrated interval for that effect on S at "
    "n = 2000: the evidence page states an SE short by about 3 to 5% and coverage about 0.94, "
    "with the heavy-tailed influence curve as cause, beside the n = 8000 reading.  Any other red "
    "calibration row is a defect suspect and blocks the family's interval for its law until "
    "diagnosed.  The n = 8000 readings decide nothing."
)
#: The route's designed chances at R = 8,000 on each row's stage-2 reading (SE ratio, c and
#: coverage, ``mediation_incremental_pilot_calibration_extended.csv``):
#: ``(P(red), P(the route takes it, given red))``.  The design test recomputes them through
#: :func:`~tests.studies.mediation_incremental_sizing.route_chances`.  With the route the chance
#: that no S de or ie row reads a defect suspect is :data:`ROUTE_FAMILY`, against 0.35 to 0.39
#: without.  These are at the pilot's point readings and a normal SE-ratio estimate, so they are
#: optimistic: averaged over the pilot's own error in the SE ratio (SD about 0.006) the family
#: figure is about 0.98 and ``ie[2]``'s chance of being taken once red about 0.97 (design review
#: ipsi-3, B), and the estimate's heavy left tail is left out.
ROUTE_CHANCES = {
    "S_de_x0.5": (0.004, 1.000),
    "S_ie_x0.5": (0.187, 0.999),
    "S_de_x2": (0.079, 1.000),
    "S_ie_x2": (0.474, 0.992),
}
ROUTE_FAMILY = 0.996
#: Consistent rows the ipsi-1 pilot reads (``b_u`` at or above 0.25 after diagnosis), as
#: ``(law, cell, engine effect name)`` as :data:`DIAGNOSED` keys them.
PILOT_READINGS: frozenset[tuple[str, str, str]] = frozenset({("S", "q2", "te_ipsi[odds x0.5]")})
#: Must-fail cells the pilot moves to readings: none (every control held).
PILOT_DEMOTED: frozenset[tuple[str, str]] = frozenset()
#: ``type_i_error``: ie on null-iie and de on null-ide, both deltas (plan 5.4).
TYPE_I = {"null_iie": ("ie[0.5]", "ie[2]"), "null_ide": ("de[0.5]", "de[2]")}
#: ``power``, against a floor of 0.80: de[0.5] and ie[2] on each law (plan 5.4).
POWER = {"S": ("de[0.5]", "ie[2]"), "S0": ("de[0.5]", "ie[2]")}
FAILURE_BOUND = 0.01
#: The calibration rows' suffix, as in the static study.
POSITIVE = "correctly_specified"
#: The ``g_targeting_necessity`` arms on the ``x5i-gtilt`` draws of ``g1``: the shipped fit,
#: a reading, and M12's untilted re-targeting of the same fits, the control on te[0.5].
G_TILT_CELL = "g1"
G_TILT_ARMS = ("tilted", "untilted")
G_TILT_CONTROL = "g1+no_g_tilt"

#: The efficient SD ``sqrt(E[D^2])`` of every block and effect at the truth, from the engine's
#: influence curve on the quadrature (:func:`efficient_sds` times ``sqrt(n)``); the design test
#: recomputes them.  The noise control adds one of these over ``sqrt(n)``.
EFFICIENCY_BOUNDS = {
    **{
        f"S_{short}": value
        for short, value in zip(
            SHORT,
            (
                *(0.515406, 0.561932, 0.629105, 0.513187, 0.622425),
                *(0.285632, 0.252528, 0.162042, 0.328183, 0.275469, 0.163298),
            ),
            strict=True,
        )
    },
    **{
        f"S0_{short}": value
        for short, value in zip(
            SHORT,
            (
                *(0.499575, 0.524941, 0.559894, 0.519350, 0.552584),
                *(0.228548, 0.173075, 0.157928, 0.226094, 0.179327, 0.158174),
            ),
            strict=True,
        )
    },
    "null_iie_ie_x0.5": 0.029663,
    "null_iie_ie_x2": 0.071338,
    "null_ide_de_x0.5": 0.250134,
    "null_ide_de_x2": 0.274712,
}


def efficient_sd(label: str, n: int = N) -> float:
    """The efficient SD of ``label`` (``<law>_<short>``) at ``n``."""
    return EFFICIENCY_BOUNDS[label] / float(np.sqrt(n))


# ----------------------------------------------------------------------- property cells


def robustness_role(name: str, cell: str, effect: str) -> str:
    """``positive``, ``control`` or ``diagnostic`` for one robustness row (``effect`` as
    :data:`EFFECT_LABELS`)."""
    if cell in CONSISTENT[name]:
        read = (name, cell, EFFECT_ENGINE[effect]) in PILOT_READINGS
        return "diagnostic" if read else "positive"
    if cell in MUST_FAIL[name] and (name, cell) not in PILOT_DEMOTED:
        return "control" if MUST_FAIL[name][cell] == effect else "diagnostic"
    return "diagnostic"


def robustness_cell(name: str, cell: str, effect: str) -> str:
    """The cell name of one robustness row."""
    return f"{name}_{cell}__{EFFECT_SHORT[effect]}"


def _robustness_cells() -> dict[str, tuple[str, ...]]:
    gated: list[str] = []
    reading: list[str] = []
    for name in LAWS:
        for cell in CELLS[name]:
            for effect in EFFECT_LABELS:
                role = robustness_role(name, cell, effect)
                (reading if role == "diagnostic" else gated).append(
                    robustness_cell(name, cell, effect)
                )
    return {"mediation_robustness": tuple(gated), "mediation_robustness_reading": tuple(reading)}


def g_tilt_role(name: str, arm: str, effect: str) -> str:
    """The role of one ``g_targeting_necessity`` row: the untilted arm's declared effect is the
    control; every other row (the tilted arm is the ``g1`` reading) is diagnostic."""
    if arm == "untilted" and CONTROLS[name][G_TILT_CONTROL] == effect:
        return "control"
    if arm == "displacement" and CONTROLS[name][G_TILT_CONTROL] != effect:
        raise ValueError(f"the displacement reading is on {CONTROLS[name][G_TILT_CONTROL]} only")
    return "diagnostic"


def g_tilt_cell(name: str, arm: str, effect: str) -> str:
    """The cell name of one ``g_targeting_necessity`` row."""
    return f"{name}_{EFFECT_SHORT[effect]}__{arm}"


def _g_tilt_cells() -> dict[str, tuple[str, ...]]:
    gated: list[str] = []
    reading: list[str] = []
    for name in LAWS:
        for arm in G_TILT_ARMS:
            for effect in EFFECT_LABELS:
                role = g_tilt_role(name, arm, effect)
                (reading if role == "diagnostic" else gated).append(g_tilt_cell(name, arm, effect))
    reading += [g_tilt_cell(name, "displacement", CONTROLS[name][G_TILT_CONTROL]) for name in LAWS]
    return {"g_targeting_necessity": tuple(gated), "g_targeting_necessity_reading": tuple(reading)}


def necessity_effects(name: str) -> tuple[str, ...]:
    """The ``targeting_necessity`` effects of ``name`` whose ``b3`` row stays gated."""
    return tuple(
        effect
        for effect in NECESSITY[name]
        if (name, NECESSITY_CELL, EFFECT_ENGINE[effect]) not in PILOT_READINGS
    )


NECESSITY_LABELS = tuple(
    f"{name}_{EFFECT_SHORT[effect]}" for name in LAWS for effect in necessity_effects(name)
)
CALIBRATION_LABELS = tuple(label for name in LAWS for label in labels(name))

PROPERTY_CELLS = {
    "interval_calibration": tuple(
        f"{label}__{kind}"
        for label in CALIBRATION_LABELS
        for kind in (POSITIVE, "shrunken_se_control", "noise_control")
    ),
    **_robustness_cells(),
    **_g_tilt_cells(),
    "targeting_necessity": tuple(
        f"{label}__{arm}" for label in NECESSITY_LABELS for arm in ("targeted", "untargeted")
    ),
    "type_i_error": tuple(
        f"{name}_{EFFECT_SHORT[effect]}__sharp_null"
        for name, effects in TYPE_I.items()
        for effect in effects
    ),
    "power": tuple(
        f"{name}_{EFFECT_SHORT[effect]}__alternative"
        for name, effects in POWER.items()
        for effect in effects
    ),
    CALIBRATION_READING: tuple(f"{label}__{S_READING}" for label in labels("S")),
}

# ----------------------------------------------------------------------- the record

SCENARIOS = dict.fromkeys(LAWS, SHORT)

STUDY = StudyRecord(
    name="incremental mediation effects",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "mediation_incremental",
    document="docs/technical-reference/method-evidence/incremental-mediation-effects.md",
    anchor="incremental-mediation-effects",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    nuisance_count=7,
    margins=Margins(),
    implementation="cleverly-mediation-incremental",
    reference=None,
    pending_reference="medshift",
    pending_reason=(
        "medshift runs locally in a later phase, on S0 only (plan X5 5.4, 5.5); R package "
        "downloads are blocked on the cloud runners"
    ),
    comparison="matching implementation",
    failure_bound={"cleverly-mediation-incremental": FAILURE_BOUND, "medshift": FAILURE_BOUND},
    modules=(
        "tests/studies/mediation_incremental.py",
        "tests/studies/mediation_incremental_properties.py",
        "tests/studies/mediation_incremental_pilot.py",
        "tests/studies/mediation_incremental_sizing.py",
        "tests/studies/mediation_static_sizing.py",
        "tests/studies/_mediation_incremental_law.py",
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
    runner_module="tests.studies.mediation_incremental",
    properties_module="tests.studies.mediation_incremental_properties",
    property_cells=PROPERTY_CELLS,
    calibration_efficiency_ratio=False,
    publication_policy="gated",
)

CONFIGURATION = {
    "laws": {
        name: {"g": m.g, "q": m.q, "m1": m.m1, "m2": m.m2, "y": m.y, "has_z": m.has_z}
        for name, m in law.LAWS.items()
        if name in (*LAWS, *TYPE_I)
    },
    "estimator": (
        "MediationTMLE(functional='incremental', interventions=IPSI odds x0.5 and x2 in one fit, "
        f"cross_fit=True, n_folds={law.N_FOLDS}, g_bounds={law.BOUND:.6g} (5 / (sqrt(n) log n) "
        "at n = 2000), tol=1e-10, Targeting(max_iter=20): 2,000 passes, weighted per-block b tilt)"
    ),
    "learners": {
        "g, q": "unpenalized logistic GLM (IRLS) on the engine's design",
        "b": "unpenalized logistic GLM with the A x M2 product",
        "h, r": "logistic regression on the true logit, expit(a + b logit truth), fitted per fold",
        "u, delta v": "per-arm least squares on the law's true pseudo-regressions of (A, W)",
        "delta s, q2": (
            "pooled least squares on W-only features: 1, the true delta s(0, W), delta s(1, W) "
            "and q2(W) by quadrature with the true g"
        ),
    },
    "wrong_versions": "those of mediation-static (tests/studies/_mediation_static_law.py)",
    "g_targeting_necessity": (
        "g1 on the x5i-gtilt draws; each fit targeted as shipped and re-targeted on the same "
        "fits without the g tilt (mutation M12)"
    ),
    "fit_seed": "stream_seed(record, '<stream>-fit', law, cell, replicate) % 2**31",
}


# ----------------------------------------------------------------------- the primary phase


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample of ``scenario`` from an explicit seed, and its truths."""
    if scenario not in SCENARIOS:
        raise KeyError(f"{SLUG} has no scenario {scenario!r}")
    reference = truths(scenario)
    return law.LAWS[scenario].draw(n, seed), {k: reference[ENGINE[k]] for k in SCENARIOS[scenario]}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Primary replicate ``replicate`` of ``scenario``, from this study's own seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(
    result: Any, scenario: str, replicate: int, n: int, record: StudyRecord
) -> list[dict[str, Any]]:
    """The primary rows of one fit of the truth cell."""
    reference = truths(scenario)
    rows = []
    for label in SCENARIOS[scenario]:
        estimate = result[ENGINE[label]]
        truth = reference[ENGINE[label]]
        std_error, low, high = reported_inference(estimate)
        rows.append(
            {
                "implementation": record.implementation,
                "scenario": scenario,
                "replicate": replicate,
                "n": n,
                "estimand": label,
                "truth": truth,
                "estimate": float(estimate.psi),
                "inference_estimate": float(estimate.psi),
                "std_error": std_error,
                "ci_lower": low,
                "ci_upper": high,
                "inference_scale": "identity",
                "covered": int(low <= truth <= high),
                "initial_estimate": float("nan"),
            }
        )
    return rows


def _primary(
    record: StudyRecord, key: tuple[str, int, int], frame: pd.DataFrame
) -> list[dict[str, Any]]:
    scenario, replicate, n = key
    seed = stream_seed(record, f"{STREAMS['primary']}-fit", scenario, replicate) % (2**31)
    result, _ = law.fit(law.LAWS[scenario], frame, "truth", seed=seed)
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

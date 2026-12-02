r"""Declared evidence for the incremental (IPSI) mediation effects (plan X5 5.4), in progress.

The subject is :class:`~cleverly.estimators.mediation.MediationTMLE` with
``functional="incremental"``: the blocks :math:`\theta_{1,0}`, :math:`\theta_{1,\delta}` and
:math:`\theta_{2,\delta}` of Hejazi et al. (2023) and the effects ``de_ipsi``, ``ie_ipsi`` and
``te_ipsi`` at :math:`\delta \in \{0.5, 2\}` in one fit, cross-fitted on ten folds at n = 2000,
on laws ``S`` and ``S0``.  The laws, learners and truths are those of
:mod:`tests.studies._mediation_incremental_law`.

This module holds what is fixed before the engine pilot: the robustness cells, their kinds and
their large-n limits under the shipped weighted per-block ``b`` tilt, which the declared
``b``-tilt check (:mod:`tests.studies.mediation_incremental_btilt`) selected, the controls'
limits, the ``g_slow`` ladder's rungs and the pilot's seeds.  Plan 2.3 (IPSI) fixed that a
firing check recomputes every IPSI limit under the weighted form and re-chooses the cells by
the rules of plan 5.1 before the engine pilot; the families and the record follow in later
steps of plan 8 (PR 2 step 4).

**Kinds after the recompute.**  Plan 5.1 fixes a must-fail kind before the pilot from its
prediction, the limit over own/eff at n = 2000, on the effect with the largest prediction.
The own/eff come from a Monte Carlo of the shipped engine with the study's learners at
n = 2000 (1,000 draws a cell, ``rows/X5/pilots/ipsi-weighted-limits/ownsd_engine.py`` in the
plans); :data:`OWN_OVER_EFFICIENT` records them on each cell's declared effect.  Against plan
5.4's pooled table:

- ``S q1+b1`` stays must-fail on ``te[2]``: limit -2.93, own/eff 1.28, prediction -2.29;
- ``S r1+b1`` becomes a reading (``r+b``): its largest prediction is ``te[2]``, limit -0.43,
  own/eff 1.36, prediction -0.32, below 0.377 (pooled: -0.56 and -0.66).  The pair keeps its
  exact-law pin (``test_uncovered_errors_miss_the_truth[rb]`` in
  ``tests/unit/test_mediation_incremental.py``) and the contract line "not robust in theory;
  the study cannot see the failure at n = 2000";
- ``S q1+p1`` moves from a reading (``q+p`` limit 0.00 under the pooled tilts) to a must-fail
  cell on ``de[2]``, its largest prediction: limit -0.91, own/eff 0.95, prediction -0.96
  (``ie[0.5]`` predicts +0.92).  Under the weighted form the ``q+p`` failure of plan 2.5's
  exact-law table is no longer absorbed, so the study can see it;
- ``h1+b2`` stays on ``de[2]`` on both laws (5.4: ``ie``'s own SD collapses at fixed nuisance
  limits, own/eff 0.09 on S), prediction +5.5 on S;
- the ``g`` cells' limits are for reference only, and the pilot's one-sided bound classifies
  them (5.4); ``g1+p1`` stays must-fail on ``te[2]``.

Every consistent cell's limit stays 0.00, and the ``g`` cells move by at most 0.03 efficient SD,
so they keep their kinds.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from tests.studies import _mediation_incremental_law as law
from tests.studies import _mediation_static_law as static
from tests.studies.evidence.seeds import stream_seed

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
    " -0.14, -0.07 own SD and q2 te[2] +0.35, +0.15, +0.08 at n = 500, 2000, 8000; "
    "rows/X5/pilots/ipsi-1/qscale.txt), so it is O(1/n) and leaves the root-n theory "
    "intact."
)
_SE_FINITE = (
    "Finite-sample spread, no defect: the IC SE estimates the efficient SD (SE ratio times "
    "own/eff is 1.00 to 1.01 on the engine pilot), while the n = 2000 SD exceeds it by 3 to"
    " 5% on S de and ie (SE ratio 0.953 to 0.974 on the 16,000 pooled stage-2 draws; S0 "
    "does not), and the SE ratio rises toward 1 with n on the slow-g pilot's truth cell "
    "(0.90 to 0.94 at n = 500, 0.97 to 1.00 at n = 8000). The run reads the rows by 5.1's "
    "conservative reading; none lies in the defect-suspect region."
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

#: The record's seeds, used by no other module (checked 2026-12-02); registering the record (plan 8,
#: PR 2 step 4) brings them under ``tests/unit/test_study_seed_roots.py``.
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
}


@dataclass(frozen=True)
class _Seeds:
    """The two seeds :func:`~tests.studies.evidence.seeds.stream_seed` reads, until the
    study's record is registered (plan 8, PR 2 step 4)."""

    seed: int = SEED
    resampling_seed: int | None = RESAMPLING_SEED


SEEDS = _Seeds()


def sample_seed(stream: str, name: str, cell: str, replicate: int) -> int:
    """The sample seed of one draw of a named stream."""
    return stream_seed(SEEDS, stream, name, cell, replicate)  # type: ignore[arg-type]


def fit_seed(stream: str, name: str, cell: str, replicate: int) -> int:
    """The ``random_state`` of one fit: its folds."""
    return stream_seed(SEEDS, f"{stream}-fit", name, cell, replicate) % (2**31)  # type: ignore[arg-type]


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

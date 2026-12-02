r"""Declared evidence for the incremental (IPSI) mediation effects (plan X5 5.4), in progress.

The subject is :class:`~cleverly.estimators.mediation.MediationTMLE` with
``functional="incremental"``: the blocks :math:`\theta_{1,0}`, :math:`\theta_{1,\delta}` and
:math:`\theta_{2,\delta}` of Hejazi et al. (2023) and the effects ``de_ipsi``, ``ie_ipsi`` and
``te_ipsi`` at :math:`\delta \in \{0.5, 2\}` in one fit, cross-fitted on ten folds at n = 2000,
on laws ``S`` and ``S0``.  The laws, learners and truths are those of
:mod:`tests.studies._mediation_incremental_law`.

This module holds what is fixed before the engine pilot: the robustness cells, their kinds and
their large-n limits under the shipped weighted per-block ``b`` tilt, which the declared
``b``-tilt check (:mod:`tests.studies.mediation_incremental_btilt`) selected.  Plan 2.3 (IPSI)
fixed that a firing check recomputes every IPSI limit under the weighted form and re-chooses
the cells by the rules of plan 5.1 before the engine pilot; the families, the pilot and the
record follow in later steps of plan 8 (PR 2 step 4).

**Kinds after the recompute.**  The must-fail cells of plan 5.4 keep their kind and effect,
except two:

- ``S q1+b1`` stays must-fail on ``te[2]`` (limit -2.17 pooled, -2.93 weighted);
- ``S r1+b1`` (``te[2]`` -0.56 pooled, -0.43 weighted) stays must-fail on ``te[2]``, its
  pilot deciding by the rules of 5.1 (prediction and one-sided 95% pilot bound at or above
  0.377 own SD);
- ``S q1+p1`` moves from a reading (``q+p`` limit 0.00 under the pooled tilts) to a must-fail
  cell on ``ie[0.5]`` (limit +0.95): under the weighted form the ``q+p`` failure of plan 2.5's
  exact-law table is no longer absorbed, so the study can see it.  Its pilot may demote it by
  the same rules.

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
        "r1+b1": "te[2]",
        "g1+p1": "te[2]",
        "h1+b2": "de[2]",
        "q1+p1": "ie[0.5]",
    },
    "S0": {"g1+p1": "te[2]", "h1+b2": "de[2]"},
}
#: Cells read against their prediction with no verdict: the ``g``, ``g+h``, ``g+r``, ``g+q``
#: and ``g+b`` pairs, which the exact-law pins of plan 4.1 carry.
READING = {
    "S": ("g2+b3", "g1+b1", "g1+q1", "g1", "g1+h1", "g1+r1", "g2"),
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

#: The record's seeds, unused by every registered study (the design test checks).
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
def efficient_sds(name: str) -> dict[str, float]:
    """Each block's and effect's efficient SD at n = 2000: the SD of its influence curve at
    the truth on the law's quadrature, over ``sqrt(n)``."""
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
    sd = np.sqrt(weights @ curves**2 / N)
    return dict(zip((*law.block_names(), *law.effect_names()), sd.tolist(), strict=True))

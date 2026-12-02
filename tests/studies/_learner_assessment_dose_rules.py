"""The declared rules of the X130 Part B study (``learner-assessment-dose``).

Plan-B section 5.3 (X130 rev B3, plans repository). Each rule is a pure function of pooled
per-sample counts, so the design test checks it, and recomputes its pass probability, before
any run, and the property module reads the same code.

- Level rules on the oracle: :func:`two_sided_level` (G1, G7: the count in the 99% range of
  ``Bin(1000, 0.05)``) and :func:`one_sided_level` (G3, G8: at most the range's upper end).
- Separation rules: :func:`detects` (G2, G4: the failing pipeline's count at least
  :data:`SEPARATION_MIN` of 200 and its Clopper-Pearson interval above the valid one's) and
  :func:`separates` (G5, G6, G9: intervals apart, with no floor; "Ladder rules after the pilot").
- Gated-to-fail controls: C1, C2 and C4 must fail :func:`detects`; C3, C5 and C6 must exceed the
  one-sided level.
- The arithmetic check G5': :func:`scaled_matches`.
- Pass probabilities: :func:`jeffreys_pass_probability` (the pre-study's predictive rule, plan
  5.3) and :func:`separation_probability` (fixed rates), :func:`level_probability`, and
  :func:`family_product`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy import stats

from tests.studies._learner_assessment_rules import rejection_interval

#: Oracle data sets of each level cell.
ORACLE_SETS = 1_000
#: The nominal level of every test the study reads.
LEVEL = 0.05
#: The 99% range of ``Bin(1000, 0.05)``: G1 and G7 hold inside it, G3 and G8 at most its top,
#: and C3, C5 and C6 must exceed its top.
LEVEL_RANGE = (33, 69)
#: G2 and G4: the failing pipeline's count of 200 at least this (Clopper-Pearson lower bound at
#: least 0.80).
SEPARATION_MIN = 172
#: Data sets per pipeline of each separation cell.
SEPARATION_SETS = 200
#: G5' tolerance: each scaled reading equals ``rho / 0.8`` to this relative tolerance.
SCALED_TOLERANCE = 1e-9

#: The pre-study's predictive pass-probability conventions (plan 5.3, ``passprob.py``): data
#: sets per pipeline at the run and posterior draws. The pre-study drew with seed 20261202,
#: which another study holds as its resampling seed, so the recomputation draws from a fresh
#: root; at 40,000 draws the seed moves a probability by about 1e-4.
PASSPROB_SETS = 200
PASSPROB_DRAWS = 40_000
PASSPROB_SEED = 20271323
#: The declared gate: a separation rule stays gated when its predictive pass probability is at
#: least this.
PASSPROB_GATE = 0.90

#: The declared pilots of the separation rules: (failing count, total), (valid count, total).
PILOTS: Mapping[str, tuple[tuple[int, int], tuple[int, int]]] = {
    "G5": ((33, 60), (2, 50)),
    "G6": ((38, 80), (1, 40)),
    "G9": ((14, 20), (1, 20)),
}
#: The M3 confirmation on the declared pipelines (each with its declared hazard learner; the
#: pilots above used a plain logistic hazard): upward rejections at the 0.7 rung, 120 refits,
#: stream ``m3_confirmation``, rows in the plans repository at
#: ``rows/X130/b-pilot/m3-confirm/rows.jsonl``. (failing count, total), (valid count, total).
CONFIRMATION: Mapping[str, tuple[tuple[int, int], tuple[int, int]]] = {
    "G5": ((11, 20), (0, 40)),
    "G6": ((11, 20), (1, 40)),
    "G9": ((16, 20), (1, 20)),
}
#: The pessimistic corners the plan quotes: each rate at its opposite 95% bound.
CORNERS: Mapping[str, tuple[float, float]] = {"G5": (0.42, 0.14), "G6": (0.362, 0.132)}


def two_sided_level(rejected: int) -> bool:
    """G1 and G7: the oracle's 5% rejection count lies in :data:`LEVEL_RANGE`."""
    low, high = LEVEL_RANGE
    return bool(low <= rejected <= high)


def one_sided_level(rejected: int) -> bool:
    """G3 and G8: the oracle's count is at most the range's top (the rule is conservative)."""
    return bool(rejected <= LEVEL_RANGE[1])


def exceeds_level(rejected: int) -> bool:
    """C3, C5 and C6, gated to fail: the mutated test's count exceeds the range's top."""
    return bool(rejected > LEVEL_RANGE[1])


def separates(valid: int, valid_total: int, failing: int, failing_total: int) -> bool:
    """G5, G6 and G9: the failing pipeline's 95% interval lies above the valid one's."""
    if valid_total == 0 or failing_total == 0:
        return False
    return bool(
        rejection_interval(failing, failing_total).lower
        > rejection_interval(valid, valid_total).upper
    )


def detects(valid: int, valid_total: int, failing: int, failing_total: int) -> bool:
    """G2 and G4: at least :data:`SEPARATION_MIN` of 200 and the intervals apart.

    The floor is a count of :data:`SEPARATION_SETS`; at another total it scales to the same
    share. C1, C2 and C4 must fail it.
    """
    floor = SEPARATION_MIN * failing_total / SEPARATION_SETS
    return bool(failing >= floor and separates(valid, valid_total, failing, failing_total))


def scaled_matches(rho: Sequence[float], scaled: Sequence[float], scale: float) -> bool:
    """G5': every scaled reading is ``rho / scale`` to rounding."""
    expected = np.asarray(rho, dtype=float) / scale
    return bool(np.allclose(np.asarray(scaled, dtype=float), expected, rtol=SCALED_TOLERANCE))


def tail_rate(warned: Sequence[bool]) -> float:
    """The tail-index warning's rate over fitted ratios (printed, plan 5.3 B2)."""
    values = np.asarray(warned, dtype=bool)
    return float(values.mean()) if values.size else float("nan")


# ---- pass probabilities ----------------------------------------------------------------------


def _separation_table(total: int) -> np.ndarray:
    """``table[v, f]``: whether ``f`` failing against ``v`` valid of ``total`` separates."""
    lower = np.array([rejection_interval(k, total).lower for k in range(total + 1)])
    upper = np.array([rejection_interval(k, total).upper for k in range(total + 1)])
    return np.asarray(lower[None, :] > upper[:, None])


def separation_probability(failing_rate: float, valid_rate: float, total: int) -> float:
    """``P(separates)`` at fixed true rates with ``total`` data sets each (exact)."""
    counts = np.arange(total + 1)
    failing = stats.binom.pmf(counts, total, failing_rate)
    valid = stats.binom.pmf(counts, total, valid_rate)
    return float(valid @ _separation_table(total) @ failing)


def jeffreys_pass_probability(
    failing: tuple[int, int],
    valid: tuple[int, int],
    *,
    total: int = PASSPROB_SETS,
    draws: int = PASSPROB_DRAWS,
    seed: int = PASSPROB_SEED,
) -> float:
    """The predictive probability that a separation rule passes at ``total`` data sets each.

    Each rate is drawn from its Jeffreys posterior ``Beta(x + 1/2, n - x + 1/2)``; the pass
    probability at each draw is :func:`separation_probability`'s exact sum, averaged.
    """
    rng = np.random.default_rng(seed)
    (fx, fn), (vx, vn) = failing, valid
    p_failing = rng.beta(fx + 0.5, fn - fx + 0.5, draws)
    p_valid = rng.beta(vx + 0.5, vn - vx + 0.5, draws)
    counts = np.arange(total + 1)
    table = _separation_table(total).astype(float)
    failing_pmf = stats.binom.pmf(counts[None, :], total, p_failing[:, None])
    valid_pmf = stats.binom.pmf(counts[None, :], total, p_valid[:, None])
    passes = np.einsum("dv,vf,df->d", valid_pmf, table, failing_pmf)
    return float(passes.mean())


def detection_probability(failing_rate: float, valid_rate: float) -> float:
    """``P(detects)`` at fixed rates with :data:`SEPARATION_SETS` data sets each (G2, G4)."""
    total = SEPARATION_SETS
    counts = np.arange(total + 1)
    failing = stats.binom.pmf(counts, total, failing_rate) * (counts >= SEPARATION_MIN)
    valid = stats.binom.pmf(counts, total, valid_rate)
    return float(valid @ _separation_table(total) @ failing)


def level_probability(rate: float, *, two_sided: bool, sets: int = ORACLE_SETS) -> float:
    """``P`` that a level rule passes at a true rejection rate ``rate``."""
    low, high = LEVEL_RANGE
    top = float(stats.binom.cdf(high, sets, rate))
    return top - float(stats.binom.cdf(low - 1, sets, rate)) if two_sided else top


def exceed_probability(rate: float, sets: int = ORACLE_SETS) -> float:
    """``P`` that a gated-to-fail level control exceeds the range's top at ``rate``."""
    return float(stats.binom.sf(LEVEL_RANGE[1], sets, rate))


#: The measured rates the family product reads (plan 5.3, the family table).
MEASURED: Mapping[str, float] = {
    "G3": 0.0415,
    "G8": 0.045,
    "C6": 0.091,
}


def family_probabilities() -> dict[str, float]:
    """Each gated item's probability of its required outcome, from the declared pilots."""
    probabilities = {
        "G1": level_probability(LEVEL, two_sided=True),
        "G3": level_probability(MEASURED["G3"], two_sided=False),
        "G7": level_probability(LEVEL, two_sided=True),
        "G8": level_probability(MEASURED["G8"], two_sided=False),
        "C6": exceed_probability(MEASURED["C6"]),
        "G5'": 1.0,
    }
    for rule, (failing, valid) in PILOTS.items():
        probabilities[rule] = jeffreys_pass_probability(failing, valid)
    return probabilities


def family_product(probabilities: Mapping[str, float]) -> float:
    """The family's pass probability: the product over its items (the rest about 1)."""
    return float(np.prod(list(probabilities.values())))


__all__ = [
    "CONFIRMATION",
    "CORNERS",
    "LEVEL_RANGE",
    "PILOTS",
    "SEPARATION_MIN",
    "detection_probability",
    "detects",
    "exceed_probability",
    "exceeds_level",
    "family_probabilities",
    "family_product",
    "jeffreys_pass_probability",
    "level_probability",
    "one_sided_level",
    "scaled_matches",
    "separates",
    "separation_probability",
    "tail_rate",
    "two_sided_level",
]

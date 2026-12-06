"""The declared rules of the X130 Part D study (``learner-assessment-families``).

Plan-D sections 5.2 to 5.4 (X130 rev D3, plans repository). Each rule is a pure function of
pooled counts, so the design test checks it, with a failing witness, before any run, and the
properties module reads the same code.

- Level gates G1, G5, G8 (wiring gates): the oracle's unadjusted 5% count at the declared
  mechanism in ``[31, 71]`` of 1,000 (:func:`level`, M1 of review D2).
- Detection gates G2, G6, G10: Part B's :func:`detects` (at least 172 of 200 and the
  Clopper-Pearson intervals apart) against the comparison M2's rule names
  (:func:`comparison`).
- The reproducibility guards G3a, G7a, G11a: :func:`adaptive_cap` at the 0.999 predictive
  quantile of the pilot's Jeffreys posterior; printed when the cap exceeds 100.
- The ladder separations G4 and G9: Part B's :func:`separates`, gated when the pilot's
  predictive pass probability is at least 0.99; G9 also needs the screen's candidate and its
  ``R = 1000`` SE-ratio entry (:func:`g9_entry`, m5 of review D2).
- Gated-to-fail controls K1 to K6 (K5' in place of K5 by the pilot's declared response).
- M2's labelling rule (:func:`valid_adaptive`), the P-se-CS screen (:func:`se_candidate`), the
  pilot's stop rules (:func:`pilot_stops`) and the family table (:func:`family_probabilities`,
  :func:`family_product`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from tests.studies._learner_assessment_dose_rules import (
    SEPARATION_MIN,
    detects,
    jeffreys_pass_probability,
    separates,
)
from tests.studies._learner_assessment_longitudinal_rules import detection_pass_probability

__all__ = [
    "LEVEL_RANGE",
    "adaptive_cap",
    "comparison",
    "detection_pass_probability",
    "family_probabilities",
    "family_product",
    "family_rate",
    "g9_entry",
    "jeffreys_pass_probability",
    "level",
    "level_power",
    "level_probability",
    "pilot_stops",
    "se_candidate",
    "separation",
    "valid_adaptive",
]

#: The nominal level of every test the study reads.
LEVEL = 0.05
#: Oracle data sets of G1, G5, G8, and their declared range (M1 of review D2).
ORACLE_SETS = 1_000
LEVEL_RANGE = (31, 71)
#: Data sets per pipeline of each detection, guard and ladder cell.
SEPARATION_SETS = 200
#: The adaptive caps' predictive quantile, and the cap above which a guard is printed.
CAP_QUANTILE = 0.999
CAP_PRINTED_ABOVE = 100
#: G4 and G9 are gated only at a predictive pass probability at least this.
LADDER_GATE = 0.99
#: The pilot: data sets per pipeline, oracle data sets, the failing pipelines' stop floor and the
#: controls' stop (above the 99% upper bound for 5% at 40 data sets).
PILOT_SETS = 40
PILOT_ORACLE_SETS = 400
PILOT_FLOOR = 32
PILOT_CONTROL_STOP = 5
#: The pilot's 99.9% range of the oracle's unadjusted count at 400 data sets.
PILOT_LEVEL_RANGE = (7, 36)
#: M2's rule: an adaptive pipeline is "valid adaptive" at most this multiple of the correctly
#: specified pipeline's mean error.
M2_FACTOR = 2.0
#: The P-se-CS screen: a candidate qualifies with an ``R = 200`` SE ratio below this.
SE_SCREEN = 0.90
#: G9's entry: the chosen candidate's ``R = 1000`` SE ratio's one-sided upper bound level.
G9_ENTRY_LEVEL = 0.99
#: The family pass probability below which the pilot stops (plan 5.3, the rule).
FAMILY_FLOOR = 0.95
#: The figure a detection gate enters the nominal family table at, before the pilot.
DETECTION_NOMINAL = 0.999


# ---- the gates ---------------------------------------------------------------------------------


def level(rejected: int) -> bool:
    """G1, G5, G8: the oracle's unadjusted 5% count lies in ``[31, 71]`` of 1,000."""
    low, high = LEVEL_RANGE
    return bool(low <= rejected <= high)


def level_probability(rate: float = LEVEL, sets: int = ORACLE_SETS) -> float:
    """``P`` that a level gate passes at a true rejection rate ``rate``."""
    low, high = LEVEL_RANGE
    return float(stats.binom.cdf(high, sets, rate) - stats.binom.cdf(low - 1, sets, rate))


def level_power(rate: float) -> float:
    """A level gate's power at a defect ``rate``."""
    return 1.0 - level_probability(rate)


def separation(valid: int, valid_total: int, failing: int, failing_total: int) -> bool:
    """G2, G6 and G10 (K1 to K6 must fail it): Part B's detection rule."""
    return detects(valid, valid_total, failing, failing_total)


def ladder_separation(valid: int, valid_total: int, failing: int, failing_total: int) -> bool:
    """G4 and G9: the SE-short pipeline's upward rate's interval above the valid one's."""
    return separates(valid, valid_total, failing, failing_total)


def adaptive_cap(
    pilot: int, pilot_total: int = PILOT_SETS, total: int = SEPARATION_SETS
) -> int | None:
    """``c1``, ``c2`` or ``c3``: the smallest count with predictive ``P(X <= c) >= 0.999``.

    ``X`` is beta-binomial at ``total`` data sets under the Jeffreys posterior of the pilot's
    count. ``None`` when the cap exceeds :data:`CAP_PRINTED_ABOVE`: the guard is then printed.
    """
    law = stats.betabinom(total, pilot + 0.5, pilot_total - pilot + 0.5)
    cap = int(np.searchsorted(law.cdf(np.arange(total + 1)), CAP_QUANTILE - 1e-12))
    return None if cap > CAP_PRINTED_ABOVE else cap


def adaptive_cap_probability(
    cap: int, pilot: int, pilot_total: int = PILOT_SETS, total: int = SEPARATION_SETS
) -> float:
    """The predictive pass probability of an adaptive cap (at least 0.999 by construction)."""
    return float(stats.betabinom(total, pilot + 0.5, pilot_total - pilot + 0.5).cdf(cap))


def ladder_gated(probability: float | None) -> bool:
    """G4 and G9 are gated when the pilot's predictive pass probability is at least 0.99."""
    return probability is not None and bool(probability >= LADDER_GATE)


def family_rate(models: int, draws: int, level: float = LEVEL) -> float:
    """The exact family rejection rate of a Bonferroni family of independent exact tests."""
    each = math.floor((draws + 1) * level / models + 1e-9) / (draws + 1)
    return float(1.0 - (1.0 - each) ** models)


# ---- M2's labels, the screen and G9's entry ----------------------------------------------------


def valid_adaptive(adaptive_error: float, correct_error: float) -> bool:
    """M2's rule: "valid adaptive" only if the mean error is at most twice the correct one's."""
    if not (np.isfinite(adaptive_error) and np.isfinite(correct_error)):
        return False
    return bool(adaptive_error <= M2_FACTOR * correct_error)


def comparison(adaptive: str, correct: str, labelled_valid: bool) -> str:
    """The comparison of a detection gate: the adaptive pipeline when M2's rule labels it valid,
    else the correctly specified one."""
    return adaptive if labelled_valid else correct


def se_ratio(psi: ArrayLike, se: ArrayLike) -> float:
    """A direct simulation's SE ratio: the mean reported SE over the estimates' SD."""
    values = np.asarray(psi, dtype=float)
    if values.size < 2:
        return math.nan
    spread = float(np.std(values, ddof=1))
    return float(np.mean(np.asarray(se, dtype=float)) / spread) if spread > 0 else math.nan


def se_candidate(ratios: Mapping[str, float]) -> str | None:
    """The P-se-CS candidate: the smallest ``R = 200`` SE ratio below 0.90, or ``None``."""
    qualified = {name: r for name, r in ratios.items() if np.isfinite(r) and r < SE_SCREEN}
    if not qualified:
        return None
    return min(sorted(qualified), key=lambda name: qualified[name])


def g9_entry(psi: ArrayLike, se: ArrayLike) -> tuple[bool, float]:
    """G9's entry (m5 of review D2): whether the chosen candidate's SE ratio at ``R = 1000`` has
    its one-sided 99% upper bound below 1, and that bound.

    The bound divides the mean reported SE by the lower 99% bound of the estimates' SD,
    ``sd sqrt((R - 1) / chi2_{0.99, R - 1})`` (normal estimates); the mean SE's own spread is
    left out, as it is an order smaller than the SD's at ``R = 1000``.
    """
    values = np.asarray(psi, dtype=float)
    size = values.size
    if size < 2:
        return False, math.nan
    sd = float(np.std(values, ddof=1))
    lower = sd * math.sqrt((size - 1) / float(stats.chi2.ppf(G9_ENTRY_LEVEL, size - 1)))
    bound = float(np.mean(np.asarray(se, dtype=float)) / lower)
    return bool(bound < 1.0), bound


# ---- the pilot ---------------------------------------------------------------------------------


def pilot_level_range(level: float = LEVEL, sets: int = PILOT_ORACLE_SETS) -> tuple[int, int]:
    """The 99.9% binomial range of the oracle's count at 400 data sets (the pilot's stop)."""
    return int(stats.binom.ppf(0.0005, sets, level)), int(stats.binom.ppf(0.9995, sets, level))


def pilot_stops(counts: Mapping[str, int]) -> tuple[list[str], bool]:
    """The pilot's stop rules (plan 5.4), declared before any result is read.

    ``counts`` holds each failing pipeline's flagged count of :data:`PILOT_SETS`
    (``P-hdrop``, ``P-gdrop-CS``, ``P-gdrop-L1``), each oracle's count of
    :data:`PILOT_ORACLE_SETS` (``oracle-M``, ``oracle-CS``, ``oracle-L1``) and each control's
    count of :data:`PILOT_SETS` (``K1`` to ``K6`` and ``K5'``).

    Returns the stops and whether K5 is replaced by K5' (plan 5.3, K5's declared response): K5
    above 5 of 40 replaces it; K5' also above 5 of 40 stops the pilot.
    """
    stops = []
    for pipeline in ("P-hdrop", "P-gdrop-CS", "P-gdrop-L1"):
        if counts[pipeline] < PILOT_FLOOR:
            stops.append(f"{pipeline} flagged {counts[pipeline]} of {PILOT_SETS}")
    low, high = PILOT_LEVEL_RANGE
    for oracle in ("oracle-M", "oracle-CS", "oracle-L1"):
        if not low <= counts[oracle] <= high:
            stops.append(f"{oracle} counted {counts[oracle]} of {PILOT_ORACLE_SETS}")
    for control in ("K1", "K2", "K3", "K4", "K6"):
        if counts[control] > PILOT_CONTROL_STOP:
            stops.append(f"{control} flagged {counts[control]} of {PILOT_SETS}")
    replaced = counts["K5"] > PILOT_CONTROL_STOP
    if replaced and counts["K5'"] > PILOT_CONTROL_STOP:
        k5, k5_prime = counts["K5"], counts["K5'"]
        stops.append(f"K5 flagged {k5} and K5' {k5_prime} of {PILOT_SETS}")
    return stops, replaced


# ---- the family table --------------------------------------------------------------------------

#: The items of the family table (plan 5.3). The level gates enter at their exact figure, the
#: guards at their predictive quantile, the detections at their pilot predictive figure (0.999
#: before the pilot), G4 and G9 at their pilot predictive figure when gated.
LEVEL_GATES = ("G1", "G5", "G8")
GUARDS = ("G3a", "G7a", "G11a")
DETECTIONS = ("G2", "G6", "G10")
LADDERS = ("G4", "G9")


def family_probabilities(
    separations: Mapping[str, tuple[tuple[int, int], tuple[int, int]]] | None = None,
    *,
    guards: Mapping[str, bool] | None = None,
    ladders: Mapping[str, float | None] | None = None,
) -> dict[str, float]:
    """Each gated item's pass probability.

    Parameters
    ----------
    separations : mapping or None
        Each detection gate's pilot counts, ``(failing, total), (comparison, total)``; ``None``
        before the pilot (each enters at :data:`DETECTION_NOMINAL`).
    guards : mapping or None
        Whether each guard is gated (its cap at most 100); ``None`` gates every guard.
    ladders : mapping or None
        G4's and G9's predictive figures; an item below :data:`LADDER_GATE` (or ``None``) is
        printed and left out. ``None`` puts both in at 0.99 (the plan's nominal table).

    Returns
    -------
    dict
        Item to probability.
    """
    probabilities = {gate: level_probability() for gate in LEVEL_GATES}
    for guard in GUARDS:
        if guards is None or guards.get(guard, False):
            probabilities[guard] = CAP_QUANTILE
    for gate in DETECTIONS:
        if separations is None or gate not in separations:
            probabilities[gate] = DETECTION_NOMINAL
        else:
            failing, valid = separations[gate]
            probabilities[gate] = detection_pass_probability(failing, valid)
    figures: dict[str, float | None] = (
        dict.fromkeys(LADDERS, LADDER_GATE) if ladders is None else dict(ladders)
    )
    for gate in LADDERS:
        figure = figures.get(gate)
        if figure is not None and ladder_gated(figure):
            probabilities[gate] = float(figure)
    return probabilities


def family_product(probabilities: Mapping[str, float]) -> float:
    """The family's pass probability: the product over its items (the rest about 1)."""
    return float(np.prod(list(probabilities.values())))


def uniform_predictive(count: int, total: int, sets: int = SEPARATION_SETS) -> float:
    """The uniform-prior predictive ``P(X >= 172)`` of ``sets`` data sets from a count (the
    plan's probe figures for G2, G6 and G10)."""
    return float(stats.betabinom.sf(SEPARATION_MIN - 1, sets, 1 + count, 1 + total - count))

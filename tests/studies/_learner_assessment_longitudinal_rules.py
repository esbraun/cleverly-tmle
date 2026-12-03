"""The declared rules of the X130 Part C study (``learner-assessment-longitudinal``).

Plan-C section 5.3 and 5.4 (X130 rev C4, plans repository). Each rule is a pure function of
pooled per-sample counts, so the design test checks it, with a failing witness, before any run,
and the properties module reads the same code.

- Level gates: :func:`node_level` (G1, G6: the oracle's unadjusted 5% count at one node in
  ``[33, 69]`` of 1,000) and :func:`family_cap` (G8, G4s: at most 243 of 4,000).
- Separation gates G2, G5, G7, G9 (Part B's :func:`detects`: at least 172 of 200 and the
  Clopper-Pearson intervals apart), and G10 (Part B's :func:`separates`, gated by the pilot).
- The reproducibility guards G3a and G4a: :func:`adaptive_cap` from the pilot's Jeffreys
  posterior.
- Gated-to-fail controls: K1, K2, K3, K4 and K5 must fail their separation; K6 must exceed
  G8's cap.
- The pilot's stop rules (:func:`pilot_stops`), the G4s switch (:func:`g4s_pipeline`, declined
  by :func:`g4s_decision` when it would leave the family below 0.95) and G10's gating
  (:func:`g10_gated`).
- The family table: :func:`family_probabilities` and :func:`family_product`. A detection gate
  (G2, G5, G7, G9) enters at :func:`detection_pass_probability`, which reads the 172-of-200
  floor as :func:`separation` does (pilot review C, P2).

**A P-ok-SL entry failure** (pilot review C, P1; declared before the declared run). P-ok-SL is
the valid side of G4a, G5 and G10. If its direct simulation fails entry at ``R = 2000``, the
three gates keep P-ok-SL and run unchanged: each is a separation or a reproducibility guard, and
none needs a valid comparator to be well posed. The docs then describe P-ok-SL as an adaptive
outcome regression whose reported SE falls short on most fits, with its measured coverage, and
the ladder's rate on it as the ladder reading that shortfall, never as a false-reading rate on a
valid pipeline. P-ok's ladder at the 0.7 rung (200 data sets, printed, not gated) gives the
docs a valid pipeline's ladder rate.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from scipy import stats

from tests.studies._learner_assessment_dose_rules import (
    PASSPROB_DRAWS,
    PASSPROB_SEED,
    SEPARATION_MIN,
    _separation_table,
    detection_probability,
    detects,
    jeffreys_pass_probability,
    level_probability,
    separates,
)

#: The nominal level of every test the study reads.
LEVEL = 0.05
#: The declared defect of a level gate's power (plan 5.3, the family table).
DEFECT = 0.065
#: Oracle data sets of G1 and G6, and their two-sided 99% range of ``Bin(1000, 0.05)``.
NODE_SETS = 1_000
NODE_RANGE = (33, 69)
#: Data sets of G8 and G4s, and their cap.
CAP_SETS = 4_000
CAP = 243
#: Data sets per pipeline of each separation cell.
SEPARATION_SETS = 200
#: The adaptive caps: the predictive quantile, and the cap above which the gate is printed.
CAP_QUANTILE = 0.995
CAP_PRINTED_ABOVE = 100
#: G10 is gated only at a predictive pass probability at least this.
G10_GATE = 0.99
#: The pilot: data sets per pipeline, oracle data sets, and the stop floor of a failing pipeline.
PILOT_SETS = 40
PILOT_ORACLE_SETS = 400
PILOT_FLOOR = 32
#: The pilot's 99.9% range of the per-node unadjusted count at 400 oracle draws and 0.05.
PILOT_NODE_RANGE = (7, 36)


def node_level(rejected: int) -> bool:
    """G1 and G6: the oracle's unadjusted 5% count at the declared node lies in the range."""
    low, high = NODE_RANGE
    return bool(low <= rejected <= high)


def family_cap(rejected: int) -> bool:
    """G8 and G4s: at most :data:`CAP` of :data:`CAP_SETS`."""
    return bool(rejected <= CAP)


def exceeds_cap(rejected: int) -> bool:
    """K6, gated to fail: the mutated balance test's count exceeds the cap."""
    return bool(rejected > CAP)


def separation(valid: int, valid_total: int, failing: int, failing_total: int) -> bool:
    """G2, G5, G7 and G9 (K1 to K5 must fail it): Part B's detection rule."""
    return detects(valid, valid_total, failing, failing_total)


def ladder_separation(valid: int, valid_total: int, failing: int, failing_total: int) -> bool:
    """G10: the in-sample pipeline's interval above the valid one's, with no floor."""
    return separates(valid, valid_total, failing, failing_total)


def adaptive_cap(
    pilot: int, pilot_total: int = PILOT_SETS, total: int = SEPARATION_SETS
) -> int | None:
    """``c3`` or ``c4``: the smallest count with predictive ``P(X <= c) >= 0.995``.

    ``X`` is beta-binomial at ``total`` data sets under the Jeffreys posterior
    ``Beta(x + 1/2, n - x + 1/2)`` of the pilot's count. ``None`` when the cap exceeds
    :data:`CAP_PRINTED_ABOVE`: the gate is then printed.
    """
    law = stats.betabinom(total, pilot + 0.5, pilot_total - pilot + 0.5)
    cap = int(np.searchsorted(law.cdf(np.arange(total + 1)), CAP_QUANTILE - 1e-12))
    return None if cap > CAP_PRINTED_ABOVE else cap


def adaptive_cap_probability(
    cap: int, pilot: int, pilot_total: int = PILOT_SETS, total: int = SEPARATION_SETS
) -> float:
    """The predictive pass probability of an adaptive cap (about 0.995 by construction)."""
    law = stats.betabinom(total, pilot + 0.5, pilot_total - pilot + 0.5)
    return float(law.cdf(cap))


def g4s_pipeline(sdr: int, sdr_sl: int) -> str:
    """G4s's pipeline by the declared switch: P-ok-SDR-SL when the pilot's P-ok-SDR reads 0 of
    40 and P-ok-SDR-SL at least 1 of its first 40, else P-ok-SDR."""
    return "P-ok-SDR-SL" if sdr == 0 and sdr_sl >= 1 else "P-ok-SDR"


#: The pilot's P-ok-SDR-SL data sets (impl review C1, I-m1): the switch reads the first
#: :data:`PILOT_SETS`, and the switched G4s's predictive pass probability reads all of them.
PILOT_SDR_SL_SETS = 400
#: The family pass probability below which a switched G4s is declined.
FAMILY_FLOOR = 0.95


def switched_g4s_probability(count: int, total: int = PILOT_SDR_SL_SETS) -> float:
    """The switched G4s's pass probability: ``P(X <= 243)`` of 4,000 under the Jeffreys
    posterior of the pilot's P-ok-SDR-SL count ``count`` of ``total``."""
    law = stats.betabinom(CAP_SETS, count + 0.5, total - count + 0.5)
    return float(law.cdf(CAP))


def g4s_decision(
    sdr: int, sdr_sl_first: int, sdr_sl: int, others: float, total: int = PILOT_SDR_SL_SETS
) -> tuple[str, str]:
    """G4s's pipeline after the pilot, and why (declared before any pilot result is read).

    The switch (:func:`g4s_pipeline`) reads P-ok-SDR's 40 data sets and P-ok-SDR-SL's first 40.
    A switch is taken only if the family stays at :data:`FAMILY_FLOOR`: ``others`` (the product
    of every other gated item) times :func:`switched_g4s_probability` on all ``total`` pilot
    data sets. Otherwise G4s stays a level gate on P-ok-SDR (pass 0.9989 at the nominal rate)
    and P-ok-SDR-SL's count is printed beside it: the switch would trade a level gate for a
    gate the pilot already says is likely to fail.
    """
    if g4s_pipeline(sdr, sdr_sl_first) == "P-ok-SDR":
        return "P-ok-SDR", "no switch: the declared rule keeps P-ok-SDR"
    probability = switched_g4s_probability(sdr_sl, total)
    family = others * probability
    if family >= FAMILY_FLOOR:
        return "P-ok-SDR-SL", f"switched: the family reads {family:.3f} with it"
    return (
        "P-ok-SDR",
        f"switch declined: P-ok-SDR-SL read {sdr_sl} of {total}, its pass probability at 4,000 "
        f"is {probability:.3f} and the family would read {family:.3f}, below {FAMILY_FLOOR}",
    )


def g10_gated(probability: float) -> bool:
    """G10 is gated when the pilot's predictive pass probability is at least 0.99."""
    return bool(probability >= G10_GATE)


def pilot_stops(counts: Mapping[str, int]) -> list[str]:
    """The pilot's stop rules (plan 5.4), declared before any result is read.

    ``counts`` holds each failing pipeline's flagged count of :data:`PILOT_SETS` and each
    oracle's node count of :data:`PILOT_ORACLE_SETS`: ``P-gdrop``, ``P-overfit``, ``P-ddrop``,
    ``P-rdrop``, ``oracle-history`` (node 2, treatment) and ``oracle-coverage`` (node 2).
    """
    stops = []
    for pipeline in ("P-gdrop", "P-overfit", "P-ddrop", "P-rdrop"):
        if counts[pipeline] < PILOT_FLOOR:
            stops.append(f"{pipeline} flagged {counts[pipeline]} of {PILOT_SETS}")
    low, high = PILOT_NODE_RANGE
    for oracle in ("oracle-history", "oracle-coverage"):
        if not low <= counts[oracle] <= high:
            stops.append(f"{oracle} counted {counts[oracle]} of {PILOT_ORACLE_SETS}")
    return stops


def pilot_node_range(level: float = LEVEL, sets: int = PILOT_ORACLE_SETS) -> tuple[int, int]:
    """The 99.9% binomial range of the per-node count (the pilot's stop range)."""
    return int(stats.binom.ppf(0.0005, sets, level)), int(stats.binom.ppf(0.9995, sets, level))


def family_rate(models: int, draws: int, level: float = LEVEL) -> float:
    """The exact family rejection rate of a Bonferroni family of independent exact tests.

    Each node's fixed-``M`` p-value is uniform on ``{1, ..., M + 1} / (M + 1)``, so its
    rejection rate at ``level / k`` is ``floor((M + 1) level / k) / (M + 1)``; the family
    rejects when any node does.
    """
    each = math.floor((draws + 1) * level / models + 1e-9) / (draws + 1)
    return float(1.0 - (1.0 - each) ** models)


# ---- the family table -------------------------------------------------------------------------


def cap_probability(rate: float) -> float:
    """``P(count <= 243)`` of 4,000 at ``rate``."""
    return float(stats.binom.cdf(CAP, CAP_SETS, rate))


def cap_power(rate: float = DEFECT) -> float:
    """``P(count > 243)`` of 4,000 at ``rate``: a cap's power at a defect."""
    return float(stats.binom.sf(CAP, CAP_SETS, rate))


#: The family table's items at the nominal rate of a correct tool, before the pilot (plan 5.3).
#: The separation gates enter at their predictive figures after the pilot.
NOMINAL_ITEMS = ("G1", "G6", "G8", "G4s", "G3a", "G4a", "G10")


def detection_pass_probability(
    failing: tuple[int, int],
    valid: tuple[int, int],
    *,
    draws: int = PASSPROB_DRAWS,
    seed: int = PASSPROB_SEED,
) -> float:
    """The predictive probability that a detection gate passes at :data:`SEPARATION_SETS`
    data sets each: :func:`jeffreys_pass_probability` with the failing count held to at least
    172 of 200, as :func:`separation` requires (pilot review C, P2).

    Each rate is drawn from its Jeffreys posterior ``Beta(x + 1/2, n - x + 1/2)`` on the same
    seed as :func:`jeffreys_pass_probability`, so the two differ by the floor alone.
    """
    total = SEPARATION_SETS
    rng = np.random.default_rng(seed)
    (fx, fn), (vx, vn) = failing, valid
    p_failing = rng.beta(fx + 0.5, fn - fx + 0.5, draws)
    p_valid = rng.beta(vx + 0.5, vn - vx + 0.5, draws)
    counts = np.arange(total + 1)
    table = _separation_table(total).astype(float) * (counts >= SEPARATION_MIN)[None, :]
    failing_pmf = stats.binom.pmf(counts[None, :], total, p_failing[:, None])
    valid_pmf = stats.binom.pmf(counts[None, :], total, p_valid[:, None])
    return float(np.einsum("dv,vf,df->d", valid_pmf, table, failing_pmf).mean())


def family_probabilities(
    pilot: Mapping[str, tuple[tuple[int, int], tuple[int, int]]] | None = None,
    *,
    g10: float = G10_GATE,
    g4s_switched: tuple[int, int] | None = None,
) -> dict[str, float]:
    """Each gated item's pass probability.

    Parameters
    ----------
    pilot : mapping or None
        Each detection gate's pilot counts, ``(failing count, total), (valid count, total)``;
        ``None`` before the pilot (the detection gates are then left out, about 1). Each enters
        at :func:`detection_pass_probability`, with the floor.
    g10 : float
        G10's predictive pass probability; below :data:`G10_GATE` it is printed and left out.
    g4s_switched : tuple or None
        P-ok-SDR-SL's pilot count ``(x, n)`` when G4s switched to it; its pass probability is
        then predictive at 4,000 data sets under the Jeffreys posterior (m-c3-1).

    Returns
    -------
    dict
        Item to probability.
    """
    probabilities = {
        "G1": level_probability(LEVEL, two_sided=True),
        "G6": level_probability(LEVEL, two_sided=True),
        "G8": cap_probability(LEVEL),
        "G4s": cap_probability(LEVEL),
        "G3a": CAP_QUANTILE,
        "G4a": CAP_QUANTILE,
    }
    if g4s_switched is not None:
        x, n = g4s_switched
        probabilities["G4s"] = switched_g4s_probability(x, n)
    if g10_gated(g10):
        probabilities["G10"] = g10
    for rule, (failing, valid) in (pilot or {}).items():
        probabilities[rule] = detection_pass_probability(failing, valid)
    return probabilities


def family_product(probabilities: Mapping[str, float]) -> float:
    """The family's pass probability: the product over its items (the rest about 1)."""
    return float(np.prod(list(probabilities.values())))


__all__ = [
    "CAP",
    "NODE_RANGE",
    "adaptive_cap",
    "adaptive_cap_probability",
    "cap_power",
    "cap_probability",
    "detection_pass_probability",
    "detection_probability",
    "exceeds_cap",
    "family_cap",
    "family_probabilities",
    "family_product",
    "family_rate",
    "g4s_decision",
    "g4s_pipeline",
    "g10_gated",
    "jeffreys_pass_probability",
    "ladder_separation",
    "node_level",
    "pilot_node_range",
    "pilot_stops",
    "separation",
    "switched_g4s_probability",
]

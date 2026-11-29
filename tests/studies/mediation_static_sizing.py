"""The sizing and classification rules of ``mediation-static``, fixed before any engine pilot.

Plan X5 5.1, applied to the table :func:`tests.studies.mediation_static_pilot.summarize`
writes.  Every threshold here is declared now; none moves after a pilot is read.

- **Calibration.**  The SD of an SE-ratio estimate at R draws is ``sqrt(c / R)``; a row passes
  the 99% band rule with probability ``2 Phi(0.07 / sqrt(c / R) - 2.5758) - 1``, and a family
  of ``k`` rows with that to the ``k``.  The plan's ``c`` is 0.572; the engine pilot's ``c`` is
  ``R_p`` times the bootstrap variance of each truth-cell row's SE ratio, and the larger one
  sizes the family (:func:`calibration_replicates`).
- **Robustness kinds** (:func:`classify`).  A consistent row is *flagged* when the 99% interval
  of its own-SD bias, or of its bias minus the truth cell's on the same draws, lies wholly
  outside ``FLAG`` (0.123).  A row whose ``b_u = |mean| + 2.5758 / sqrt(R_p)`` reaches 0.25
  becomes a reading after diagnosis.  A must-fail cell stays one when both its prediction
  (limit over own/eff) and its one-sided 95% pilot bound ``|mean| - 1.645 / sqrt(R_p)`` on the
  declared effect reach 0.377; otherwise it becomes a reading.
- **The consistent family** (:func:`size_family`).  Each declared row passes with
  ``P(equivalent)`` at its bias shifted by the failure leg ``ceil(s R) 3.5 / R``, taken
  predictively over ``N(mean, 1 / R_p)`` when ``|mean|`` exceeds 3 Monte Carlo SE; the family
  pass is the product times ``P(Binomial(R, s) <= floor(0.01 R))`` per cell, with ``s`` the
  larger of 0.003 and the largest per-cell refused share.  R is the smallest multiple of 400
  in ``[2,000, R_max]`` with a pass of at least 0.95, or the fixed path: drivers at share 0.005
  in order of their pass at ``R_max`` (ties by law, cell and row), an extended pilot of 4,000
  draws for each, then readings in the drivers' order until the family passes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import binom, norm

Z99 = 2.5758
Z95 = 1.645
MARGIN = 0.25
#: The failure leg: a refused fit moves a row's mean by up to this many own SD over R.
TAIL = 3.5
#: The flag half-width: the largest bias with P(equivalent) >= 0.999 at R = 2,000.
FLAG = 0.123
#: The must-fail threshold: the smallest |bias| with P(discriminated) >= 0.999 at R = 2,000.
MUST_FAIL_BOUND = 0.377
SHARE_FLOOR = 0.003
SHARE_LIMIT = 0.005
R_STEP = 400
R_FLOOR = 2_000
PILOT_DRAWS = 1_000
EXTENDED_DRAWS = 4_000
FAMILY_PASS = 0.95
#: The plan's calibration constant and the SE-ratio band's half-width.
C_PLAN = 0.572
CALIBRATION_HALF_WIDTH = 0.07

_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(60)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()


def p_equivalent(bias: float, replicates: int) -> float:
    """P(the 99% bias interval lies inside the margin) at true own-SD bias ``bias``."""
    root = math.sqrt(replicates)
    b = abs(bias)
    return float(norm.cdf(root * (MARGIN - b) - Z99) - norm.cdf(-root * (MARGIN + b) + Z99))


def p_discriminated(bias: float, replicates: int) -> float:
    """P(the 99% bias interval lies wholly outside the margin)."""
    return float(norm.cdf(math.sqrt(replicates) * (abs(bias) - MARGIN) - Z99))


def calibration_row_pass(replicates: int, c: float) -> float:
    """P(one calibration row's 99% SE-ratio interval lies inside the band) at ratio 1."""
    return float(2.0 * norm.cdf(CALIBRATION_HALF_WIDTH / math.sqrt(c / replicates) - Z99) - 1.0)


def calibration_replicates(c: float, rows: int, top: int = 40_000) -> int | None:
    """The smallest multiple of 400 whose ``rows``-row family passes with 0.95, or ``None``."""
    for replicates in range(R_STEP, top + 1, R_STEP):
        if calibration_row_pass(replicates, c) ** rows >= FAMILY_PASS:
            return replicates
    return None


def p_row(mean: float, draws: int, replicates: int, share: float) -> float:
    """One declared row's pass at R, with the failure leg and the predictive integral."""
    shift = math.ceil(share * replicates) * TAIL / replicates
    if abs(mean) > 3.0 / math.sqrt(draws):
        biases = np.abs(mean + _NODES / math.sqrt(draws)) + shift
        return float(np.sum(_WEIGHTS * np.array([p_equivalent(b, replicates) for b in biases])))
    return p_equivalent(abs(mean) + shift, replicates)


def family_pass(
    rows: Sequence[tuple[float, int]], cells: int, replicates: int, share: float
) -> float:
    """The consistent family's pass: every row, and every cell within its refusal allowance."""
    product = float(np.prod([p_row(m, d, replicates, share) for m, d in rows])) if rows else 1.0
    allowance = binom.cdf(math.floor(0.01 * replicates + 1e-9), replicates, share)
    return product * float(allowance) ** cells


def smallest_replicates(
    rows: Sequence[tuple[float, int]], cells: int, share: float, top: int
) -> int | None:
    """The smallest multiple of 400 in ``[2,000, top]`` at which the family passes."""
    for replicates in range(R_FLOOR, top + 1, R_STEP):
        if family_pass(rows, cells, replicates, share) >= FAMILY_PASS:
            return replicates
    return None


def upper_bound(mean: float, draws: int) -> float:
    """``b_u``: the 99% upper bound of a row's ``|mean|``."""
    return abs(mean) + Z99 / math.sqrt(draws)


def share_of(refused: Mapping[str, tuple[int, int]]) -> float:
    """``s``: the floor 0.003 or the largest per-pilot refused share, each read alone."""
    shares = [failed / total for failed, total in refused.values() if total]
    return max(SHARE_FLOOR, *shares) if shares else SHARE_FLOOR


@dataclass(frozen=True)
class PilotRow:
    """One consistent effect row of an engine pilot.

    Parameters
    ----------
    key : tuple of str
        ``(law, cell, effect)``.
    mean : float
        The pilot's mean error over its own SD.
    draws : int
        The draws it was read on.
    difference : tuple of float
        The 99% interval of the mean minus the truth cell's on the same draws, in own SD.
    """

    key: tuple[str, str, str]
    mean: float
    draws: int
    difference: tuple[float, float] = (0.0, 0.0)

    @property
    def interval(self) -> tuple[float, float]:
        """The 99% interval of :attr:`mean`."""
        half = Z99 / math.sqrt(self.draws)
        return (self.mean - half, self.mean + half)


def _outside(interval: tuple[float, float], half: float) -> bool:
    return interval[0] > half or interval[1] < -half


def flagged(row: PilotRow) -> bool:
    """Whether the row's interval, or its difference from the truth cell, clears ``FLAG``."""
    return _outside(row.interval, FLAG) or _outside(row.difference, FLAG)


def must_fail_holds(limit: float, own_over_efficient: float, mean: float, draws: int) -> bool:
    """Whether a must-fail cell's declared effect stays a control (plan 5.1)."""
    prediction = abs(limit) / own_over_efficient
    bound = abs(mean) - Z95 / math.sqrt(draws)
    return prediction >= MUST_FAIL_BOUND and bound >= MUST_FAIL_BOUND


@dataclass
class FamilySize:
    """The outcome of :func:`size_family`.

    Parameters
    ----------
    replicates : int or None
        The family's R, or ``None`` while extended pilots are owed.
    read_by_bound : list
        Rows read because ``b_u`` reached 0.25 (each diagnosed first).
    drivers : list
        The fixed path's drivers, in order; empty when the rule sized the family.
    read_by_path : list
        Drivers read because their reading still needs R above ``R_max``.
    extended : list
        Drivers whose extended pilot is owed (``extended_means`` did not hold them).
    """

    replicates: int | None
    read_by_bound: list[tuple[str, str, str]] = field(default_factory=list)
    drivers: list[tuple[str, str, str]] = field(default_factory=list)
    read_by_path: list[tuple[str, str, str]] = field(default_factory=list)
    extended: list[tuple[str, str, str]] = field(default_factory=list)


def size_family(
    rows: Sequence[PilotRow],
    cells: int,
    share: float,
    r_max: int,
    *,
    extended_means: Mapping[tuple[str, str, str], float] | None = None,
    extended_share: float | None = None,
) -> FamilySize:
    """Size the consistent family by plan 5.1's rule and, when it fails, its fixed path.

    ``extended_means`` holds each driver's mean read by its extended pilot (4,000 draws), and
    ``extended_share`` the share after those pilots (``share`` when omitted).  Without them a
    path that needs drivers returns them in :attr:`FamilySize.extended`, owed.
    """
    declared = [row for row in rows if upper_bound(row.mean, row.draws) < MARGIN]
    read_by_bound = [row.key for row in rows if row not in declared]
    sized = smallest_replicates([(r.mean, r.draws) for r in declared], cells, share, r_max)
    if sized is not None:
        return FamilySize(sized, read_by_bound=read_by_bound)
    drivers: list[tuple[str, str, str]] = []
    order = sorted(declared, key=lambda r: (p_row(r.mean, r.draws, r_max, SHARE_LIMIT), r.key))
    for row in order:
        rest = [(r.mean, r.draws) for r in declared if r.key not in drivers]
        if family_pass(rest, cells, r_max, SHARE_LIMIT) >= FAMILY_PASS:
            break
        drivers.append(row.key)
    if extended_means is None or not set(drivers) <= set(extended_means):
        owed = [key for key in drivers if extended_means is None or key not in extended_means]
        return FamilySize(None, read_by_bound=read_by_bound, drivers=drivers, extended=owed)
    later = share if extended_share is None else extended_share
    reread = [
        PilotRow(r.key, extended_means[r.key], EXTENDED_DRAWS) if r.key in drivers else r
        for r in declared
    ]
    still = [r for r in reread if upper_bound(r.mean, r.draws) < MARGIN]
    read_by_bound += [r.key for r in reread if r not in still]
    read_by_path: list[tuple[str, str, str]] = []
    for key in drivers:
        if key not in {r.key for r in still}:
            continue
        rest = [(r.mean, r.draws) for r in still if r.key not in read_by_path]
        if family_pass(rest, cells, r_max, later) >= FAMILY_PASS:
            break
        read_by_path.append(key)
    final = [(r.mean, r.draws) for r in still if r.key not in read_by_path]
    replicates = smallest_replicates(final, cells, later, r_max)
    if replicates is None:
        raise RuntimeError("the fixed path did not end within R_max, which 5.1 rules out")
    return FamilySize(replicates, read_by_bound, drivers, read_by_path, [])

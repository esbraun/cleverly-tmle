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

import functools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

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
    """Whether a must-fail cell's declared effect stays a control (plan 5.1).

    The pilot's bias must also lie on the side of the limit: a control beyond the threshold in
    the other direction is an engine sign or mask defect, diagnosed rather than counted.
    """
    prediction = abs(limit) / own_over_efficient
    bound = abs(mean) - Z95 / math.sqrt(draws)
    same_side = np.sign(mean) == np.sign(limit)
    return bool(same_side) and prediction >= MUST_FAIL_BOUND and bound >= MUST_FAIL_BOUND


@dataclass(frozen=True)
class CalibrationPilot:
    """One truth-cell calibration row of a pilot (plan 5.1; design reviews static-1 to -3).

    Parameters
    ----------
    law, label : str
        The row.
    se_ratio, bootstrap_sd : float
        The pilot's mean SE over empirical SD, and its bootstrap SD.
    coverage : float
        The pilot's 95% interval coverage.
    draws : int
        The pilot's fitted draws.
    c : float
        The row's dispersion constant ``draws * bootstrap_sd^2``: a run of R draws reads its SE
        ratio with SD ``sqrt(c / R)``.
    """

    law: str
    label: str
    se_ratio: float
    bootstrap_sd: float
    coverage: float
    draws: int
    c: float


def row_c(c: float) -> float:
    """A row's run constant: its own ``c``, at least the plan's :data:`C_PLAN`."""
    return max(C_PLAN, float(c)) if np.isfinite(c) else C_PLAN


def calibration_replicates_of(estimates: Sequence[float], top: int = 40_000) -> int | None:
    """The calibration R from a pilot: each row at its own ``c`` (:func:`row_c`).

    The smallest multiple of 400 at which the product of the rows' passes at SE ratio 1 reaches
    0.95.  Each row keeps its own ``c``, so a row whose dispersion is high raises R, while one
    row's noisy ``c`` moves the product, and R, far less than a maximum would.
    """
    constants = [row_c(c) for c in estimates]
    for replicates in range(R_STEP, top + 1, R_STEP):
        product = float(np.prod([calibration_row_pass(replicates, c) for c in constants]))
        if product >= FAMILY_PASS:
            return replicates
    return None


def row_pass(se_ratio: float, replicates: int, c: float) -> float:
    """One calibration row's pass at R when its true SE ratio is ``se_ratio`` (plug-in).

    The run's SE ratio reads with SD ``s = sqrt(c / R)``, and the row passes when its 99%
    interval, of half-width ``2.5758 s``, lies inside ``1 +- 0.07``.
    """
    spread = math.sqrt(c / replicates)
    low, high = 1.0 - CALIBRATION_HALF_WIDTH, 1.0 + CALIBRATION_HALF_WIDTH
    inside = norm.cdf((high - se_ratio) / spread - Z99) - norm.cdf((low - se_ratio) / spread + Z99)
    return float(np.clip(inside, 0.0, 1.0))


def tau_family_pass(tau: float, rows: int, replicates: int, c: float) -> float:
    """The calibration family's designed pass when the rows' true SE ratios are iid ``N(1, tau^2)``.

    The rows are read independently, so the pass is the mean per-row pass to the power
    ``rows``.
    """
    passes = [row_pass(1.0 + node * tau, replicates, c) for node in _NODES]
    return float(np.sum(_WEIGHTS * np.array(passes))) ** rows


#: The plug-in pass bar of the screen.  A row below it carries no gate: it is listed, and the
#: run reads it by the guide's "Red cells": a red row is a finite-sample red, published under
#: ``reporting`` with an owner row, only when its 99% SE-ratio interval contains 1, its
#: coverage is consistent with 0.95 and its diagnosis finds no defect; any other red row is a
#: defect suspect.
SCREEN_PASS = 0.90


@functools.cache
def bonferroni_z(rows: int) -> float:
    """The two-sided family-wise 99% normal quantile over ``rows`` rows (3.56 for 27)."""
    return float(norm.ppf(1.0 - 0.005 / rows))


@dataclass
class CalibrationScreen:
    """The outcome of :func:`calibration_screen`.

    Parameters
    ----------
    diagnose : list
        Rows whose SE-ratio interval excludes 1, or whose coverage is off 0.95 beyond its band,
        each family-wise 99% over the rows: confirmed departures.
    below : list
        Rows whose plug-in pass at the declared R is below :data:`SCREEN_PASS`.  No gate.
    """

    diagnose: list[str]
    below: list[str]


def departures(rows: Sequence[CalibrationPilot], family: int | None = None) -> list[str]:
    """The rows whose SE-ratio interval excludes 1, or whose coverage is off 0.95, family-wise.

    Each test is at a family-wise 99% (Bonferroni over ``family`` rows, by default
    ``len(rows)``): a confirmed departure, to diagnose.
    """
    if not rows:
        return []
    z = bonferroni_z(family or len(rows))
    out = []
    for row in rows:
        band = z * math.sqrt(0.95 * 0.05 / row.draws)
        if abs(row.se_ratio - 1.0) > z * row.bootstrap_sd or abs(row.coverage - 0.95) > band:
            out.append(f"{row.law}_{row.label}")
    return out


def calibration_screen(
    rows: Sequence[CalibrationPilot], replicates: int, family: int | None = None
) -> CalibrationScreen:
    """Screen calibration rows, each read alone, never pooled.

    ``diagnose`` is :func:`departures`; ``below`` lists the rows whose plug-in pass at
    ``replicates``, at their own ``c`` (:func:`row_c`), is under :data:`SCREEN_PASS`.
    """
    below = [
        f"{row.law}_{row.label}"
        for row in rows
        if row_pass(row.se_ratio, replicates, row_c(row.c)) < SCREEN_PASS
    ]
    return CalibrationScreen(departures(rows, family), below)


def followup_laws(rows: Sequence[CalibrationPilot], family: int | None = None) -> list[str]:
    """The laws whose truth cell owes the 12,000-draw follow-up after the extended pilot.

    A law owes it when one of its rows is neither confirmed nor cleared at 4,000 draws: its
    per-row 99% SE-ratio interval excludes 1 while its family-wise one (:func:`bonferroni_z`)
    does not, or its coverage lies likewise between its per-row and family-wise bands around
    0.95.  A row beyond a family-wise bound is already a departure to diagnose.
    """
    z = bonferroni_z(family or len(rows)) if rows else Z99

    def zone(distance: float, sd: float) -> bool:
        return Z99 * sd < distance <= z * sd

    return sorted(
        {
            row.law
            for row in rows
            if zone(abs(row.se_ratio - 1.0), row.bootstrap_sd)
            or zone(abs(row.coverage - 0.95), math.sqrt(0.95 * 0.05 / row.draws))
        }
    )


def calibration_decision(
    first: Sequence[CalibrationPilot],
    second: Callable[[list[str]], Sequence[CalibrationPilot]],
    family: int | None = None,
) -> tuple[list[str], list[str]]:
    """The two-stage calibration rule: ``(confirmed departures, followed-up laws)``.

    ``first`` is the extended pilot's 4,000-draw rows; ``second(laws)`` returns the 16,000-draw
    rows of the followed-up laws.  A stage-1 departure is confirmed, and more draws do not clear
    it.  A followed-up law's rows are all re-read at stage 2, where a departure is confirmed and
    anything else is cleared.
    """
    family = family or len(first)
    confirmed = departures(first, family)
    followup = followup_laws(first, family)
    if followup:
        again = [row for row in second(followup) if row.law in followup]
        confirmed += departures(again, family)
    return sorted(set(confirmed)), followup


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
    rank: Callable[[tuple[str, str, str]], Any] | None = None,
) -> FamilySize:
    """Size the consistent family by plan 5.1's rule and, when it fails, its fixed path.

    ``extended_means`` holds each driver's mean read by its extended pilot (4,000 draws), and
    ``extended_share`` the share after those pilots (``share`` when omitted).  Without them a
    path that needs drivers returns them in :attr:`FamilySize.extended`, owed.  ``rank`` orders
    tied drivers by declaration (law, cell, effect row); the key itself by default.
    """
    order_of = rank if rank is not None else (lambda key: key)
    declared = [row for row in rows if upper_bound(row.mean, row.draws) < MARGIN]
    read_by_bound = [row.key for row in rows if row not in declared]
    sized = smallest_replicates([(r.mean, r.draws) for r in declared], cells, share, r_max)
    if sized is not None:
        return FamilySize(sized, read_by_bound=read_by_bound)
    drivers: list[tuple[str, str, str]] = []
    order = sorted(
        declared, key=lambda r: (p_row(r.mean, r.draws, r_max, SHARE_LIMIT), order_of(r.key))
    )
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

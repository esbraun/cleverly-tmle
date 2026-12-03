"""The sizing and classification rules of ``mediation-incremental``, fixed before any engine pilot.

Plan X5 5.1 and 5.4, applied to the tables
:func:`tests.studies.mediation_incremental_pilot.summarize` writes.  The rules the two mediation
studies share live in :mod:`tests.studies.mediation_static_sizing` and are used from there
unchanged: the flag, the must-fail rule, the consistent family's pass, ``R``, fixed path and
``b_u`` bound, and the two-stage calibration screen.  What is IPSI's own is here:

- **The calibration screen's family** is the 22 rows of ``interval_calibration`` (5 blocks and 6
  effects on each of ``S`` and ``S0``), so its family-wise bound is ``z = 3.506``
  (:data:`CALIBRATION_Z`), not the static 3.56.
- **The calibration R** (:func:`calibration_replicates`) is the need over both legs: the
  smallest multiple of 400, at least 8,000, at which the 22 rows' SE-ratio legs (each at its own
  ``max(0.572, c)``) and coverage legs (each at its screened coverage, a 99% Clopper-Pearson
  interval inside ``(0.92, 0.98)``) together pass with at least 0.95.  The coverage part is
  capped at 15,600; the SE part has none.
- **The consistent family's ceiling** is ``R_max = 5,600`` (:data:`R_MAX`).
- **Cells with a wrong g** (:func:`is_g_cell`, and the M12 arm) are classified by the pilot's
  one-sided bound alone: their limit is for reference, since the pseudo-regressions' estimation
  error times the g error is a finite-n term no limit gives (5.4).
- **The slow-g rungs** (:func:`slow_g_pass`): a rung's coverage verdict passes when the 99%
  Clopper-Pearson lower end of its coverage at R = 2,000 reaches 0.90.  The contract's slow-g
  sentence is claimed only when every r = 1/3 rung's predictive pass, averaged over its pilot's
  sampling error in bias and SE ratio, is at least 0.99.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence

import numpy as np
from scipy.stats import binom, norm

from cleverly.utils.quantiles import beta_quantile
from tests.studies import mediation_static_sizing as shared

#: The interval_calibration rows: 5 blocks and 6 effects on each of two laws.
CALIBRATION_ROWS = 22
#: The family-wise two-sided 99% bound over the 22 rows.
CALIBRATION_Z = shared.bonferroni_z(CALIBRATION_ROWS)
#: The calibration R's floor and the cap on its coverage part (plan 5.4).
CALIBRATION_R = 8_000
COVERAGE_CAP = 15_600
#: The consistent family's ceiling (plan 5.1): the plan's pilots need 5,600 at s = 0.005.
R_MAX = 5_600
#: The cells other than the consistent family run at this R, and so does each slow-g rung.
ROBUSTNESS_R = 2_000
#: The slow-g rungs' coverage floor and the predictive pass the contract's sentence needs.
SLOW_G_FLOOR = 0.90
SLOW_G_PASS = 0.99

_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(40)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()


def is_g_cell(cell: str) -> bool:
    """Whether ``cell`` carries a wrong ``g`` (``g1``, ``g2``, alone or paired, or M12)."""
    return any(part.startswith("g") for part in cell.split("+"))


def must_fail_holds(
    cell: str, limit: float, own_over_efficient: float, mean: float, draws: int
) -> bool:
    """Whether a must-fail cell's declared effect stays a control (plan 5.1, 5.4).

    A cell with a correct ``g`` keeps the static rule: prediction and the one-sided 95% pilot
    bound both at least 0.377, on the limit's side.  A cell with a wrong ``g`` reads its pilot
    as the prediction, so only the bound (and the side) decides.
    """
    if not is_g_cell(cell):
        return shared.must_fail_holds(limit, own_over_efficient, mean, draws)
    bound = abs(mean) - shared.Z95 / math.sqrt(draws)
    return bool(np.sign(mean) == np.sign(limit)) and bound >= shared.MUST_FAIL_BOUND


@functools.cache
def coverage_row_pass(coverage: float, replicates: int) -> float:
    """P(a row's exact 99% coverage interval at R lies inside ``(0.92, 0.98)``)."""
    hits = np.arange(replicates + 1)
    low = np.where(hits > 0, beta_quantile(0.005, hits, replicates - hits + 1), 0.0)
    high = np.where(hits < replicates, beta_quantile(0.995, hits + 1, replicates - hits), 1.0)
    inside = (low > shared.COVERAGE_BAND[0]) & (high < shared.COVERAGE_BAND[1])
    return float(binom.pmf(hits, replicates, coverage)[inside].sum())


def calibration_replicates(
    constants: Sequence[float], coverages: Sequence[float], top: int = 80_000
) -> int | None:
    """The calibration R from the screen's last stage on each row's law (plan 5.4).

    ``constants`` are the rows' pilot ``c`` (each run at ``max(0.572, c)``) and ``coverages``
    their screened coverages.  The SE part is the smallest multiple of 400, at least 8,000, at
    which the SE legs pass with 0.95; R then rises while the joint pass is below 0.95, up to
    :data:`COVERAGE_CAP`.  The rule never refuses on coverage; ``None`` only when the SE part
    needs more than ``top``.
    """
    cs = [shared.row_c(c) for c in constants]

    def se_family(replicates: int) -> float:
        return float(np.prod([shared.calibration_row_pass(replicates, c) for c in cs]))

    def coverage_family(replicates: int) -> float:
        return float(np.prod([coverage_row_pass(round(p, 6), replicates) for p in coverages]))

    se_part = next(
        (r for r in range(CALIBRATION_R, top + 1, shared.R_STEP) if se_family(r) >= 0.95), None
    )
    if se_part is None:
        return None
    replicates = se_part
    while replicates < COVERAGE_CAP and se_family(replicates) * coverage_family(replicates) < 0.95:
        replicates += shared.R_STEP
    return max(se_part, replicates)


def coverage_at(bias: float, se_ratio: float) -> float:
    """A 95% Wald interval's coverage at own-SD bias ``bias`` and SE over own SD ``se_ratio``."""
    z = 1.959964 * se_ratio
    return float(norm.cdf(z - bias) - norm.cdf(-z - bias))


@functools.cache
def _floor_hits(replicates: int, floor: float) -> int:
    """The fewest covered draws whose exact 99% lower end at R reaches ``floor``."""
    hits = np.arange(int(floor * replicates), replicates + 1)
    lower = beta_quantile(0.005, hits, replicates - hits + 1)
    return int(hits[np.argmax(lower >= floor)])


def slow_g_pass(
    bias: float, se_ratio: float, replicates: int = ROBUSTNESS_R, floor: float = SLOW_G_FLOOR
) -> float:
    """P(a rung's coverage verdict passes) at its true bias and SE ratio (plug-in)."""
    need = _floor_hits(replicates, floor)
    return float(binom.sf(need - 1, replicates, coverage_at(bias, se_ratio)))


def slow_g_predictive_pass(
    bias: float,
    bias_draws: int,
    se_ratio: float,
    se_ratio_sd: float,
    replicates: int = ROBUSTNESS_R,
) -> float:
    """:func:`slow_g_pass` averaged over the pilot's sampling error (plan 5.4).

    The bias reads with SD ``1 / sqrt(bias_draws)`` in own SD and the SE ratio with its
    bootstrap SD; the two are taken as independent normals.
    """
    total = 0.0
    for b_node, b_weight in zip(_NODES, _WEIGHTS, strict=True):
        b = bias + b_node / math.sqrt(bias_draws)
        for r_node, r_weight in zip(_NODES, _WEIGHTS, strict=True):
            ratio = max(se_ratio + r_node * se_ratio_sd, 1e-6)
            total += b_weight * r_weight * slow_g_pass(b, ratio, replicates)
    return float(total)


#: The run's defect-suspect boundary below the SE band at R = 8,000 and ``c = 0.572`` (0.952):
#: a red S de or ie row whose SE-ratio interval lies wholly below it is not taken by the
#: calibration route (``mediation_incremental.CALIBRATION_ROUTE``).
ROUTE_BOUNDARY = shared.refusal_bounds(shared.C_PLAN, CALIBRATION_R)[0]


def route_chances(
    se_ratio: float, c: float, coverage: float, replicates: int = CALIBRATION_R
) -> tuple[float, float]:
    """``(P(red), P(the calibration route takes the row, given red))`` of one row.

    The row's SE-ratio estimate is normal about ``se_ratio`` with SD ``sqrt(max(0.572, c) / R)``.
    It is red on the SE leg when its 99% interval's lower end falls below 0.93; the route takes
    it when that interval does not lie wholly below :data:`ROUTE_BOUNDARY` and its coverage
    interval is inside the band, read as independent of the SE leg (plan 5.1 and 5.6 as amended,
    ``mediation_incremental.CALIBRATION_ROUTE``).  A red through the coverage leg alone is left
    out: at the stage-2 coverages it is below 0.001 a row.
    """
    sd = math.sqrt(shared.row_c(c) / replicates)
    half = shared.Z99 * sd
    red = float(norm.cdf((shared.SE_BAND[0] + half - se_ratio) / sd))
    taken = red - float(norm.cdf((ROUTE_BOUNDARY - half - se_ratio) / sd))
    return red, taken / red * coverage_row_pass(coverage, replicates)

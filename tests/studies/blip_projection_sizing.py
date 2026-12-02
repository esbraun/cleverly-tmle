r"""The replication sizing and the pilot path of study ``blip-projection`` (plan 5.4).

Every calibration row is sized at SE ratio :math:`r = 1` and nominal coverage
(``guide/studies.md``, "Sizing").  The SD of a row's SE-ratio estimate is modelled as
:math:`\sqrt{c/R}` with :data:`C_ANCHOR` :math:`= 0.572`, the value that reproduces the guide's
pass probability of 0.95 at R = 2,400 (as ``rows/X5/plan.md`` 5.1 does); the coverage half and
the joint Wald rows are the shipped :func:`~tests.studies.repeated_sizing.calibration_pass`
coverage half and :func:`~tests.studies.repeated_sizing.joint_band_pass_probability`.  With
:math:`c = R/(2(R - 1))` the SE half is the shipped ``calibration_pass`` SE half, which the
design test pins.

The pilot path (5.4, steps 1-5) is fixed here before any pilot: the plug-in pass probability
of a cell, the per-row confirmation over :data:`CONFIRMATION_LEGS` legs, and the two dispersion
stops on the delta-method influence of :math:`\hat r` (:func:`stop_rule`), simulated end to end
by :func:`dispersion_step`.  ``tests/unit/test_blip_projection_design.py`` recomputes every
number the plan quotes from these functions.

Ported from ``rows/X99/design_numbers.py`` (plan rev 6.3, unchanged at 6.6); nothing here reads :mod:`cleverly`.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta as beta_law
from scipy.stats import binom, chi2, norm

from tests.studies.evidence.registry import Margins
from tests.studies.repeated_sizing import (
    accepted_counts,
    joint_band_pass_probability,
    wald_coverage,
)

MARGINS = Margins(standardized_bias=0.10)

#: The calibration cells in order, and the coefficient count of each (its SE-ratio rows, and the
#: degrees of freedom of its joint Wald row): P-cf, P-is, Q-cf, K-cf, S-cf, V-cf, N-sl.
CALIBRATION_ROWS: dict[str, int] = {
    "p_cf": 5,
    "p_is": 5,
    "q_cf": 7,
    "k_cf": 8,
    "s_cf": 7,
    "v_cf": 5,
    "n_sl": 5,
}
SE_ROWS = sum(CALIBRATION_ROWS.values())
JOINT_ROWS = len(CALIBRATION_ROWS)
#: The variance of an SE-ratio estimate is ``C_ANCHOR / R``.
C_ANCHOR = 0.572
#: Every calibration cell's replications, fixed (no raise branch).
R_CAL = 4_400
#: The pooled dispersion stop: ``family_pass(R_CAL, c) = 0.95`` at this ``c`` (root 0.63873).
C_STOP = 0.6387
#: The per-row dispersion stop: the plug-in family below this.
PLUGIN_STOP = 0.92
#: The pilot sizes: the pilot of every calibration cell and its unconditional extension.
R_PILOT = 400
R_EXTENDED = 2_000
#: Step 1's threshold on a cell's plug-in pass probability.
PLUGIN_EXTEND = 0.90
#: Step 3: 42 SE-ratio rows with an SE-ratio leg and a coverage leg each, and 7 joint rows.
CONFIRMATION_LEGS = 2 * SE_ROWS + JOINT_ROWS
CONFIRMATION_LEVEL = 1.0 - 0.01 / CONFIRMATION_LEGS


def coverage_half(replicates: int, ratio: float = 1.0) -> float:
    """The shipped coverage half of a calibration row: a Wald interval at SE ratio ``ratio``."""
    coverage = float(wald_coverage(MARGINS, np.asarray(ratio)))
    return joint_band_pass_probability(MARGINS, replicates, coverage)


def joint_half(replicates: int, coverage: float = 0.95) -> float:
    """A joint Wald row: its exact coverage interval inside the calibration band."""
    return joint_band_pass_probability(MARGINS, replicates, coverage)


def se_row_pass(replicates: int, ratio: float = 1.0, c: float = C_ANCHOR) -> float:
    """The SE-ratio half: :math:`\\hat r \\sim N(r, c/R)`, its 99% interval inside the band."""
    z = float(norm.ppf(0.5 + MARGINS.confidence_level / 2.0))
    low, high = MARGINS.calibration_se_ratio
    sd = np.sqrt(c / replicates)
    return max(0.0, float(norm.cdf((high - ratio) / sd - z) - norm.cdf((low - ratio) / sd + z)))


def row_pass(replicates: int, ratio: float = 1.0, c: float = C_ANCHOR) -> float:
    """One coefficient row: its SE half times its coverage half."""
    return se_row_pass(replicates, ratio, c) * coverage_half(replicates, ratio)


def family_pass(replicates: int, c: float = C_ANCHOR) -> float:
    """The 42 SE-ratio rows at :math:`r = 1` and the 7 joint rows, rows independent."""
    return row_pass(replicates, 1.0, c) ** SE_ROWS * joint_half(replicates) ** JOINT_ROWS


def shipped_spread(replicates: int) -> float:
    """The ``c`` of the shipped normal spread :math:`r/\\sqrt{2(R-1)}` at :math:`r = 1`."""
    return replicates / (2.0 * (replicates - 1))


def plug_in_cell_pass(
    replicates: int, ratios: Sequence[float] | np.ndarray, c: float = C_ANCHOR
) -> float:
    """Step 1: a cell's plug-in pass probability, its rows at their pilot SE ratios."""
    return float(np.prod([row_pass(replicates, float(r), c) for r in ratios]))


def tolerance_limits(ks: Sequence[int] = (1, 3, 5)) -> dict[int, float]:
    """The largest ``c`` of ``k`` dispersed rows (the rest at the anchor) with family 0.95."""

    def gap(k: int, c: float) -> float:
        rows = [row_pass(R_CAL, 1.0, c)] * k + [row_pass(R_CAL, 1.0, C_ANCHOR)] * (SE_ROWS - k)
        return float(np.prod(rows)) * joint_half(R_CAL) ** JOINT_ROWS - 0.95

    return {k: float(brentq(lambda c, k=k: gap(k, c), 0.6, 1.5)) for k in ks}


def pilot_path(draws: int = 1_000, seed: int = 99) -> dict[int, tuple[float, float]]:
    """P(a cell's plug-in at ``R_CAL`` is below 0.90) on the pilot and on its extension.

    At :math:`r = 1` in every row, rows independent; by the cell's row count.
    """
    rng = np.random.default_rng(seed)
    out: dict[int, tuple[float, float]] = {}
    for k in sorted(set(CALIBRATION_ROWS.values())):
        low = [
            plug_in_cell_pass(R_CAL, 1.0 + rng.normal(0.0, np.sqrt(C_ANCHOR / R_PILOT), k))
            < PLUGIN_EXTEND
            for _ in range(draws)
        ]
        extended = [
            plug_in_cell_pass(R_CAL, 1.0 + rng.normal(0.0, np.sqrt(C_ANCHOR / R_EXTENDED), k))
            < PLUGIN_EXTEND
            for _ in range(draws)
        ]
        out[k] = (float(np.mean(low)), float(np.mean(extended)))
    return out


def ratio_influence(theta: np.ndarray, se: np.ndarray) -> np.ndarray:
    r"""``(R_x, rows)``: the delta-method influence :math:`\psi_i` of :math:`\hat r = \overline{SE}/s`.

    :math:`\psi_i = (SE_i - \overline{SE})/s - \hat r((\theta_i - \bar\theta)^2 - s^2)/(2s^2)`,
    with :math:`s` the row's empirical SD at ddof 1.  ``theta`` and ``se`` are the estimates
    and the reported SEs, rows paired by replicate index across the cells.
    """
    s = theta.std(0, ddof=1)
    mean_se = se.mean(0)
    ratio = mean_se / s
    return (se - mean_se) / s - ratio * ((theta - theta.mean(0)) ** 2 - s**2) / (2.0 * s**2)


def stop_rule(theta: np.ndarray, se: np.ndarray) -> tuple[float, float, np.ndarray, bool, bool]:
    """Step 4 on one extended pilot: ``(c, pooled lower bound, c_j, pooled stop, row stop)``.

    Pooled: :math:`q_i` is the mean of :math:`\\psi_i^2` over the rows, :math:`\\hat c = \\bar q`,
    and the stop fires when :math:`\\hat c - z_{0.99}\\,\\mathrm{sd}(q)/\\sqrt{R_x}` exceeds
    :data:`C_STOP`.  Per row: :math:`\\hat c_j` is the row's mean :math:`\\psi^2`, and the stop
    fires when the plug-in family of ``se_row_pass(R_CAL, 1, max(C_ANCHOR, c_j))`` times the
    coverage and joint halves is below :data:`PLUGIN_STOP`.
    """
    replicates, rows = theta.shape
    squared = ratio_influence(theta, se) ** 2
    q = squared.mean(1)
    c_hat = float(q.mean())
    lower = c_hat - float(norm.ppf(0.99)) * float(q.std(ddof=1)) / np.sqrt(replicates)
    per_row = squared.mean(0)
    family = (
        float(np.prod(_se_halves(np.maximum(C_ANCHOR, per_row))))
        * _at_target() ** rows
        * joint_half(R_CAL) ** JOINT_ROWS
    )
    return c_hat, lower, per_row, bool(lower > C_STOP), bool(family < PLUGIN_STOP)


def _se_halves(cs: np.ndarray) -> np.ndarray:
    """:func:`se_row_pass` at ``R_CAL`` and :math:`r = 1` over an array of ``c``."""
    z = float(norm.ppf(0.5 + MARGINS.confidence_level / 2.0))
    low, high = MARGINS.calibration_se_ratio
    sd = np.sqrt(cs / R_CAL)
    return np.maximum(0.0, norm.cdf((high - 1.0) / sd - z) - norm.cdf((low - 1.0) / sd + z))


@functools.cache
def _at_target() -> float:
    return coverage_half(R_CAL)


def _lognormal_spread(c: float) -> float:
    """The log-SD of a mean-one lognormal reported SE that adds ``c - 0.5`` to the normal 0.5."""
    return float(np.sqrt(np.log(1.0 + max(c - 0.5, 0.0))))


#: The simulated cases of step 4: ``(c per row, rows perfectly correlated, pilots)``.
DISPERSION_CASES: dict[str, tuple[tuple[float, ...], bool, int]] = {
    "c=0.572, correlated": ((C_ANCHOR,) * SE_ROWS, True, 4_000),
    "c=0.572, independent": ((C_ANCHOR,) * SE_ROWS, False, 1_000),
    "c=0.50, correlated": ((0.50,) * SE_ROWS, True, 1_000),
    "c=0.6387 (boundary), correlated": ((C_STOP,) * SE_ROWS, True, 2_000),
    "c=0.70, correlated": ((0.70,) * SE_ROWS, True, 1_000),
    "c=0.75, correlated": ((0.75,) * SE_ROWS, True, 1_000),
    "5 rows at 0.75, 37 at 0.572": ((0.75,) * 5 + (C_ANCHOR,) * 37, False, 1_000),
    "3 rows at 0.90, 39 at 0.572": ((0.90,) * 3 + (C_ANCHOR,) * 39, False, 1_000),
    "1 row at 1.20, 41 at 0.572": ((1.20,) + (C_ANCHOR,) * 41, False, 1_000),
}


def clopper_pearson_upper(count: int, total: int, level: float = 0.99) -> float:
    return 1.0 if count >= total else float(beta_law.ppf(level, count + 1, total - count))


@functools.cache
def dispersion_step(seed: int = 11) -> dict[str, dict[str, float]]:
    """Step 4 end to end on simulated extended pilots: each stop's rate and its 99% upper bound.

    A correlated case shares one draw across every row (the worst case for the pooled mean).
    Returns, per case, ``family`` (the family pass at ``R_CAL``), ``pooled``, ``per_row`` and
    ``either`` rates with ``*_upper`` Clopper-Pearson bounds, and ``pilots``.
    """
    rng = np.random.default_rng(seed)

    def draw(cs: Sequence[float], shared: bool) -> tuple[np.ndarray, np.ndarray]:
        if shared:
            v = _lognormal_spread(cs[0])
            theta = rng.normal(0.0, 1.0, (R_EXTENDED, 1))
            se = np.exp(rng.normal(0.0, v, (R_EXTENDED, 1)) - v * v / 2.0)
            return np.repeat(theta, SE_ROWS, 1), np.repeat(se, SE_ROWS, 1)
        spreads = np.array([_lognormal_spread(c) for c in cs])
        theta = rng.normal(0.0, 1.0, (R_EXTENDED, SE_ROWS))
        noise = rng.normal(0.0, 1.0, (R_EXTENDED, SE_ROWS))
        return theta, np.exp(noise * spreads - spreads * spreads / 2.0)

    out: dict[str, dict[str, float]] = {}
    for name, (cs, shared, pilots) in DISPERSION_CASES.items():
        results = [stop_rule(*draw(cs, shared)) for _ in range(pilots)]
        pooled = sum(r[3] for r in results)
        per_row = sum(r[4] for r in results)
        either = sum(r[3] or r[4] for r in results)
        family = float(np.prod([row_pass(R_CAL, 1.0, c) for c in cs])) * (
            joint_half(R_CAL) ** JOINT_ROWS
        )
        out[name] = {
            "pilots": float(pilots),
            "family": family,
            "pooled": pooled / pilots,
            "pooled_upper": clopper_pearson_upper(pooled, pilots),
            "per_row": per_row / pilots,
            "per_row_upper": clopper_pearson_upper(per_row, pilots),
            "either": either / pilots,
            "either_upper": clopper_pearson_upper(either, pilots),
        }
    return out


def confirmation_rates(
    ratios: Sequence[float] = (1.0, 0.97, 0.96, 0.95),
) -> dict[float, dict[str, float]]:
    """Step 3, per leg at :data:`CONFIRMATION_LEVEL`, at a uniform true SE ratio.

    An SE-ratio row is confirmed departed when :math:`\\hat r \\pm z\\,\\mathrm{SE}` excludes 1 or
    its exact coverage interval excludes 0.95; a joint row when its exact coverage interval of
    :math:`1\\{T \\le \\chi^2_{df,0.95}\\}` excludes 0.95.  Legs independent.
    """
    tail = (1.0 - CONFIRMATION_LEVEL) / 2.0
    z = float(norm.ppf(1.0 - tail))
    sd = np.sqrt(C_ANCHOR / R_EXTENDED)
    k = np.arange(R_EXTENDED + 1)
    low = np.where(k > 0, beta_law.ppf(tail, np.maximum(k, 1), R_EXTENDED - k + 1), 0.0)
    high = np.where(
        k < R_EXTENDED, beta_law.ppf(1.0 - tail, k + 1, np.maximum(R_EXTENDED - k, 1)), 1.0
    )
    excluded = (low > 0.95) | (high < 0.95)
    out: dict[float, dict[str, float]] = {}
    for r in ratios:
        se_leg = float(norm.cdf((1.0 - r) / sd - z) + norm.sf((1.0 - r) / sd + z))
        coverage = float(wald_coverage(MARGINS, np.asarray(r)))
        coverage_leg = float(binom.pmf(k, R_EXTENDED, coverage)[excluded].sum())
        row: dict[str, float] = {
            "se_leg": se_leg,
            "coverage_leg": coverage_leg,
            "row": 1.0 - (1.0 - se_leg) * (1.0 - coverage_leg),
        }
        for df in sorted(set(CALIBRATION_ROWS.values())):
            joint_coverage = float(1.0 - chi2.sf(r * r * chi2.ppf(0.95, df), df))
            row[f"joint_df{df}"] = float(binom.pmf(k, R_EXTENDED, joint_coverage)[excluded].sum())
        out[r] = row
    return out


def family_false_confirmation() -> float:
    """At :math:`r = 1`, the Bonferroni bound on the family's false confirmation."""
    rates = confirmation_rates((1.0,))[1.0]
    joint = [rates[f"joint_df{df}"] for df in CALIBRATION_ROWS.values()]
    return SE_ROWS * (rates["se_leg"] + rates["coverage_leg"]) + float(sum(joint))


__all__ = [
    "CALIBRATION_ROWS",
    "CONFIRMATION_LEGS",
    "C_ANCHOR",
    "C_STOP",
    "MARGINS",
    "PLUGIN_STOP",
    "R_CAL",
    "R_EXTENDED",
    "R_PILOT",
    "accepted_counts",
    "confirmation_rates",
    "dispersion_step",
    "family_pass",
    "pilot_path",
    "plug_in_cell_pass",
    "row_pass",
    "se_row_pass",
    "stop_rule",
    "tolerance_limits",
]

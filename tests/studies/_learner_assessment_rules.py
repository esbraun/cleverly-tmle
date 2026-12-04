"""The declared rules of the X130 Part A study (``learner-assessment-point``).

Plan section 5, "Cells" (X130 rev 32, plans repository). Part A's study is cells 2 and 3 on
law L1 at ``n = 1000``, plus P-slow's direct simulation at ``n = 1000`` and ``n = 4000``. Each
rule is a pure function of pooled per-sample numbers, so the design test checks it on synthetic
rows before any run and the registration reads the same code.

Cell 2 (subsample readings): :func:`ladder_readings`, :func:`rejection_interval`,
:func:`separation` and :func:`scaled_matches`.

Cell 3 (drift): :func:`drift_rules` (read only while drift ships as a flag),
:func:`slope_rule` (the tool's ``Delta(1/2)`` against the study code's within each pipeline,
read first) and its mutation control
:func:`permuted_pass_share`, and P-slow's entry rules :func:`slow_entry_bias` and :func:`slow_entry_sign`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from cleverly.utils.quantiles import beta_quantile
from cleverly.validation import EquivalenceBands
from cleverly.validation._readings import band_readings

READINGS = ("bias", "se_ratio", "coverage")
#: Cell 2: P-ins's rejection floor at the 0.7 rung.
SEPARATION_FLOOR = 0.80
#: Cell 2's arithmetic check: each scaled reading equals 1.25 times its unscaled one to this
#: relative tolerance.
SCALED_TOLERANCE = 1e-9
#: Cell 3: the declared counts out of 200 (P-slow at least, P-ok at most).
DRIFT_SLOW_MIN = 161
DRIFT_OK_MAX = 19
DRIFT_SAMPLES = 200
#: P-slow's tuning target and P-ok's ``tau`` target on the tuning sets.
TUNING_SLOW_MIN = 174
TUNING_OK_MAX = 10
#: P-slow's lever ``b`` (the outcome's ``k = round(n^b)``) and its admissible grid.
SLOW_GRID = tuple(round(0.2 + 0.03 * step, 2) for step in range(11))
#: P-slow's SE condition: the point SE ratio at ``n = 1000`` is at most the band's upper edge.
SLOW_SE_RATIO_MAX = 1.15
_Z = 1.959963984540054


@dataclass(frozen=True)
class Interval:
    """A point value with its 95% interval."""

    estimate: float
    lower: float
    upper: float

    def inside(self, low: float, high: float) -> bool:
        """Whether the interval lies inside ``[low, high]``."""
        return bool(low <= self.lower and self.upper <= high)

    def excludes(self, value: float) -> bool:
        """Whether the interval lies wholly on one side of ``value``."""
        return bool(self.lower > value or self.upper < value)


# ---- the pipelines' true status ---------------------------------------------------------------


def direct_status(psi: Sequence[float], se: Sequence[float], truth: float) -> dict[str, Interval]:
    """A pipeline's true status: the three band readings of its direct simulation."""
    bands = EquivalenceBands()
    values = np.asarray(psi, dtype=float)
    shown = band_readings(values, np.asarray(se, dtype=float), truth, bands)
    return {item.name: Interval(item.estimate, item.lower, item.upper) for item in shown}


def _mean_interval(values: np.ndarray) -> Interval:
    mean = float(values.mean())
    half = float(stats.t.ppf(0.975, values.size - 1) * values.std(ddof=1) / np.sqrt(values.size))
    return Interval(mean, mean - half, mean + half)


def slow_entry_bias(
    psi_small: Sequence[float], psi_large: Sequence[float], se_small: Sequence[float], truth: float
) -> dict[str, object]:
    """P-slow's entry (i) and its SE condition, from its direct simulation at both ``n``.

    (i) holds when the bias interval at ``n = 1000`` lies wholly outside the bias band and the
    magnitude of the effect-scale bias falls from ``n = 1000`` to ``n = 4000`` with a 95%
    interval above 0. The fall is ``|b_1000| - |b_4000|`` with the two independent simulations'
    variances added (a delta-method interval, valid away from zero bias). The SE condition is
    the point SE ratio at ``n = 1000`` at most :data:`SLOW_SE_RATIO_MAX`.
    """
    small = np.asarray(psi_small, dtype=float)
    large = np.asarray(psi_large, dtype=float)
    status = direct_status(small, se_small, truth)
    bands = EquivalenceBands()
    bias = status["bias"]
    outside = bool(bias.lower > bands.bias or bias.upper < -bands.bias)
    b_small, b_large = float(small.mean() - truth), float(large.mean() - truth)
    fall = abs(b_small) - abs(b_large)
    sd = float(np.sqrt(small.var(ddof=1) / small.size + large.var(ddof=1) / large.size))
    fall_interval = Interval(fall, fall - _Z * sd, fall + _Z * sd)
    se_ratio = status["se_ratio"].estimate
    return {
        "bias_outside": outside,
        "bias_falls": bool(fall_interval.lower > 0.0),
        "fall": fall_interval,
        "bias_small": b_small,
        "bias_large": b_large,
        "se_ratio": se_ratio,
        "se_usable": bool(se_ratio <= SLOW_SE_RATIO_MAX),
        "entry_i": bool(outside and fall_interval.lower > 0.0),
    }


def slow_entry_sign(study_delta: Sequence[float], bias_small: float, bias_large: float) -> bool:
    """P-slow's entry (ii): the study code's mean ``Delta(1/2)`` excludes 0 on the predicted side.

    Halving the training rows moves the remainder away from its limit, so the predicted sign of
    ``Delta(1/2)`` is the sign of the effect-scale bias change ``b_1000 - b_4000``.
    """
    interval = _mean_interval(np.asarray(study_delta, dtype=float))
    side = np.sign(bias_small - bias_large)
    if side > 0:
        return bool(interval.lower > 0.0)
    if side < 0:
        return bool(interval.upper < 0.0)
    return False


def tuned(flags: Mapping[float, int]) -> float | None:
    """The first ``b``, in the declared reading order, whose tuning set meets the target."""
    for b in tuning_order():
        if flags.get(b, -1) >= TUNING_SLOW_MIN:
            return b
    return None


def tuning_order() -> tuple[float, ...]:
    """``b`` from the starting value 0.3 outward: 0.29 and 0.32 first, then alternating."""
    return tuple(sorted(SLOW_GRID, key=lambda b: (abs(b - 0.3), b)))


def ok_tau(deltas: Sequence[float], halfwidths: Sequence[float]) -> float:
    """The smallest ``tau`` at which P-ok's tuning set flags at most :data:`TUNING_OK_MAX`.

    A data set flags when ``|Delta| - halfwidth > tau``, so the count at ``tau`` falls as
    ``tau`` rises; the answer is the (``TUNING_OK_MAX + 1``)-th largest margin.
    """
    margins = np.sort(np.abs(np.asarray(deltas, dtype=float)) - np.asarray(halfwidths))[::-1]
    if margins.size <= TUNING_OK_MAX:
        return 0.0
    return float(max(margins[TUNING_OK_MAX], 0.0))


# ---- cell 2 -----------------------------------------------------------------------------------


def ladder_readings(log_rho: Sequence[float], refits: int) -> dict[str, float]:
    """Centre and spread of ``log rho_hat`` over data sets, with the chi-square part removed."""
    values = np.asarray(log_rho, dtype=float)
    chi_part = 1.0 / (2.0 * (refits - 1))
    return {
        "centre": float(values.mean()),
        "geometric_mean": float(np.exp(values.mean())),
        "spread": float(max(values.var(ddof=1) - chi_part, 0.0)),
        "sd_log_rho": float(values.std(ddof=1)),
    }


def rejection_interval(rejected: int, total: int) -> Interval:
    """The rejection rate with its two-sided 95% Clopper-Pearson interval."""
    low = 0.0 if rejected == 0 else float(beta_quantile(0.025, rejected, total - rejected + 1))
    high = 1.0 if rejected == total else float(beta_quantile(0.975, rejected + 1, total - rejected))
    return Interval(rejected / total, low, high)


def separation(ok_rejected: int, ok_total: int, ins_rejected: int, ins_total: int) -> bool:
    """Cell 2's rule: P-ins's rate is at least the floor and its interval clears P-ok's.

    The counts are upward rejections only (``rho > 1`` and the test rejects): P-ins's failure is
    an SE short of the pipeline's spread, which moves ``rho`` up.
    """
    if ok_total == 0 or ins_total == 0:
        return False
    ok = rejection_interval(ok_rejected, ok_total)
    ins = rejection_interval(ins_rejected, ins_total)
    return bool(ins.estimate >= SEPARATION_FLOOR and ins.lower > ok.upper)


def scaled_matches(rho: Sequence[float], scaled: Sequence[float], scale: float) -> bool:
    """Cell 2's arithmetic check: every scaled reading is ``rho / scale`` to rounding."""
    expected = np.asarray(rho, dtype=float) / scale
    return bool(np.allclose(np.asarray(scaled, dtype=float), expected, rtol=SCALED_TOLERANCE))


# ---- cell 3 -----------------------------------------------------------------------------------


def drift_rules(slow_flagged: int | None, ok_flagged: int) -> dict[str, bool | None]:
    """Cell 3's two count rules out of :data:`DRIFT_SAMPLES` data sets each.

    ``slow_flagged`` is ``None`` when P-slow did not qualify; its rule is then not read.
    """
    return {
        "P-slow": None if slow_flagged is None else slow_flagged >= DRIFT_SLOW_MIN,
        "P-ok": ok_flagged <= DRIFT_OK_MAX,
    }


def slope_rule(
    tool: Sequence[float], study: Sequence[float], groups: Sequence[str]
) -> dict[str, float | bool]:
    """The within-pipeline least-squares slope of the tool's ``Delta(1/2)`` on the study code's.

    Both readings are demeaned within each pipeline (a pipeline fixed effect), so the slope reads
    agreement data set by data set and not the difference of the pipelines' means. The rule holds
    when the slope's 95% interval, from a heteroskedasticity-robust (HC1) standard error on
    ``N - G - 1`` degrees of freedom, lies above 0. Its mutation control is
    :func:`permuted_pass_share`.
    """
    x = np.asarray(study, dtype=float).copy()
    y = np.asarray(tool, dtype=float).copy()
    labels = np.asarray(groups)
    levels = np.unique(labels)
    for level in levels:
        where = labels == level
        x[where] -= x[where].mean()
        y[where] -= y[where].mean()
    sxx = float(np.sum(x * x))
    slope = float(np.sum(x * y) / sxx)
    df = x.size - levels.size - 1
    residual = y - slope * x
    # HC1: the pipelines' Delta spread differs several-fold, so the OLS SE would understate the
    # slope's spread and let the permutation control pass too often (re-review M1).
    scale = x.size / df
    stderr = float(np.sqrt(scale * np.sum(x * x * residual * residual)) / sxx)
    half = float(stats.t.ppf(0.975, df) * stderr)
    return {
        "slope": slope,
        "lower": slope - half,
        "upper": slope + half,
        "passed": bool(slope - half > 0.0),
    }


#: The seed of the slope rule's mutation control, its permutation count, and the largest share
#: of permutations the rule may pass for the control to hold.
PERMUTATION_SEED = 20271303
PERMUTATIONS = 200
PERMUTED_PASS_MAX = 0.10


def permuted(
    tool: Sequence[float], groups: Sequence[str], seed: int = PERMUTATION_SEED
) -> np.ndarray:
    """The tool's readings permuted within each pipeline.

    It keeps each pipeline's mean and spread and breaks the data-set pairing, so a rule that
    passed on means alone would pass it too.
    """
    values = np.asarray(tool, dtype=float).copy()
    labels = np.asarray(groups)
    rng = np.random.default_rng(seed)
    for level in np.unique(labels):
        where = np.flatnonzero(labels == level)
        values[where] = values[rng.permutation(where)]
    return values


def permuted_pass_share(
    tool: Sequence[float], study: Sequence[float], groups: Sequence[str]
) -> float:
    """The slope rule's mutation control: the share of within-pipeline permutations it passes.

    The rule must pass at most :data:`PERMUTED_PASS_MAX` of :data:`PERMUTATIONS` permutations.
    A valid rule passes one about 2.5% of the time, so the control fails a correct rule with
    negligible probability, and a rule that read the pipelines' means would pass most of them.
    """
    seeds = np.random.SeedSequence(PERMUTATION_SEED).generate_state(PERMUTATIONS)
    passed = [
        bool(slope_rule(permuted(tool, groups, int(seed)), study, groups)["passed"])
        for seed in seeds
    ]
    return float(np.mean(passed))


def clopper_pearson_bounds(count: int, total: int) -> tuple[float, float]:
    """The two-sided 95% Clopper-Pearson interval of ``count`` of ``total``."""
    interval = rejection_interval(count, total)
    return interval.lower, interval.upper


__all__ = [
    "READINGS",
    "SLOW_GRID",
    "Interval",
    "clopper_pearson_bounds",
    "direct_status",
    "drift_rules",
    "ladder_readings",
    "ok_tau",
    "permuted",
    "permuted_pass_share",
    "rejection_interval",
    "scaled_matches",
    "separation",
    "slope_rule",
    "slow_entry_bias",
    "slow_entry_sign",
    "tuned",
    "tuning_order",
]

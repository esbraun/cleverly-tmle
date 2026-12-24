"""X314 rev 2 sizing on a complete, independently verified extension summary.

Pure projections only. No fitting, resampling, pilot selection or registration.
The caller must first verify the manifests, complete records and paired audits
and establish equivalence of D and Dprimary on the original reporting scale.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
from scipy.stats import beta, betabinom, binom, chi2, norm, t

from tests.studies.drtmle_sparse_support_metrics import BOOTSTRAPS, Record
from tests.studies.evidence.inference import clopper_pearson

BANDS = {
    "detection": (0.99, None),
    "incremental": (0.50, None),
    "yield": (0.99, None),
    "coverage": (0.92, 0.98),
    "primary": (0.90, None),
    "negative": (None, 0.92),
}
PANELS = 2048


@cache
def cutoffs(n: int, kind: str) -> tuple[int, int]:
    """Inclusive integer endpoints. Invert, then check the actual CP comparisons."""
    lower, upper = BANDS[kind]

    def accepts(k: int, *, left: bool) -> bool:
        ci = clopper_pearson(k, n, confidence_level=0.99)
        if left:
            return lower is None or ci.low >= lower
        return upper is None or (ci.high < upper if kind == "negative" else ci.high <= upper)

    low = 0 if lower is None else int(binom.isf(0.005, n, lower)) + 1
    high = n if upper is None else int(binom.ppf(0.005, n, upper)) - 1
    # The discrete quantile convention can differ by one at equality.
    while low > 0 and accepts(low - 1, left=True):
        low -= 1
    while low <= n and not accepts(low, left=True):
        low += 1
    while high < n and accepts(high + 1, left=False):
        high += 1
    while high >= 0 and not accepts(high, left=False):
        high -= 1
    return low, high


def _mass(n: int, start: int, end: int, x: int, pilot_n: int) -> float:
    """Sum the requested inclusive range directly, even for a rare upper tail."""
    if end < start:
        return 0.0
    p = betabinom.pmf(np.arange(start, end + 1), n, x + 0.5, pilot_n - x + 0.5)
    return min(float(p.sum()), 1.0)


@cache
def _tails(n: int, kind: str, x: int, pilot_n: int, rate: float | None) -> tuple:
    low, high = cutoffs(n, kind)
    # Split overlapping failures into disjoint events when the set is empty.
    split = max(high, low - 1)
    if rate is None:
        left = _mass(n, 0, low - 1, x, pilot_n)
        right = _mass(n, split + 1, n, x, pilot_n)
    else:
        left = float(binom.cdf(low - 1, n, rate))
        right = float(binom.sf(split, n, rate))
    return (1.0 if low > high else min(left + right, 1.0)), left, right, low, high


def count_miss(
    first_n: int, last_n: int, kind: str, x: int, pilot_n: int, rate: float | None = None
) -> Record:
    if first_n > last_n:
        return {"miss": 1.0, "unavailable": True, "first_n": first_n, "last_n": last_n}
    if not (0 <= x <= pilot_n and pilot_n > 0 and (rate is None or 0 <= rate <= 1)):
        raise ValueError("invalid count inputs")
    candidates = ((_tails(n, kind, x, pilot_n, rate), n) for n in range(first_n, last_n + 1))
    (miss, left, right, low, high), n = max(candidates, key=lambda item: item[0][0])
    return {
        "miss": miss,
        "worst_n": n,
        "first_n": first_n,
        "last_n": last_n,
        "left": left,
        "right": right,
        "low": low,
        "high": high,
        "x": x,
        "pilot_n": pilot_n,
        "rate": rate,
    }


def count_limit(kind: str, x: int, pilot_n: int, rate: float | None = None) -> Record:
    low, high = BANDS[kind]
    if rate is None:
        shapes = (x + 0.5, pilot_n - x + 0.5)
        left = 0.0 if low is None else float(beta.cdf(low, *shapes))
        right = 0.0 if high is None else float(beta.sf(high, *shapes))
    else:
        left = 0.0 if low is None or rate > low else (0.995 if rate == low else 1.0)
        right = 0.0 if high is None or rate < high else (0.995 if rate == high else 1.0)
    return {
        "miss": min(left + right, 1.0),
        "left": left,
        "right": right,
        "low": low,
        "high": high,
        "x": x,
        "pilot_n": pilot_n,
        "rate": rate,
    }


def pair(x1: float, v1: float, x2: float, v2: float) -> Record:
    """Two logs and their floored pilot variances, in D then W order."""
    total = v1 + v2
    q20, q50 = map(float, chi2.ppf([0.2, 0.5], 1))
    h = 0.5 * max(0.0, total * (q50 / q20 - 1), (x1 - x2) ** 2 / q20 - total)
    variance = 1 / (1 / (h + v1) + 1 / (h + v2))
    m = variance * (x1 / (h + v1) + x2 / (h + v2))
    pooled = []
    for x, v in ((x1, v1), (x2, v2)):
        w = h / (h + v)
        pooled.append((w * x + (1 - w) * m, w * v + (1 - w) ** 2 * variance))
    average = (x1 + x2) / 2
    return {
        "H": h,
        "M": variance,
        "m": m,
        "pooled": pooled,
        "historical": (average, total / 4 + h),
        "logs": (x1, x2),
        "variances": (v1, v2),
        "arm_flags": (
            abs(x1) > 2.576 * math.sqrt(v1) + 0.01,
            abs(x2) > 2.576 * math.sqrt(v2) + 0.01,
        ),
        "average_flag": abs(average) >= 0.015,
    }


@cache
def _grid() -> tuple[np.ndarray, np.ndarray]:
    if BOOTSTRAPS != 10_000:
        raise ValueError("review order statistics for changed bootstrap count")
    grid = (np.arange(PANELS + 1) / PANELS) ** 2
    return norm.isf(beta.ppf(grid, 50, 9951)), np.diff(grid)


def ratio_tail(distance: float, a: float, s: float) -> tuple[float, float]:
    z, weights = _grid()
    y = norm.cdf((s * z - distance) / math.sqrt(a + s * s))
    return float(np.sum(y[:-1] * weights)), float(np.sum(y[1:] * weights))


def ratio_limit(distance: float, a: float) -> tuple[float, float]:
    if a == distance == 0:
        return 9951 / 10001, ratio_tail(0, 0, 1)[0]
    tail = float(norm.cdf(-distance / math.sqrt(a))) if a else float(distance < 0)
    return tail, tail + (1 - tail) / PANELS**2


def ratio_miss(
    first_n: int,
    last_n: int,
    b: float,
    a: float,
    c: float,
    low: float | None = 0.93,
    high: float = 1.07,
    limit: str | None = None,
) -> Record:
    result: Record = {"b": b, "a": a, "c": c, "low": low, "high": high}
    distances = {"right": math.log(high) - b}
    if low is not None:
        distances["left"] = b - math.log(low)
    if limit is not None:
        for side, distance in distances.items():
            analytic, grid = ratio_limit(distance, a)
            result[side] = analytic if limit == "analytic" else grid
        result["miss"] = min(math.fsum(result[k] for k in distances), 1.0)
        return result
    result.update(first_n=first_n, last_n=last_n)
    if first_n > last_n:
        return {**result, "miss": 1.0, "unavailable": True}
    # At the last (right-sum only) endpoint the integrand is identically zero.
    interior = min(distances.values()) >= 0 and _grid()[0][-2] >= 0
    best = -1.0
    for n in range(first_n, (first_n if interior else last_n) + 1):
        s = c / math.sqrt(n)
        tails = {key: ratio_tail(d, a, s) for key, d in distances.items()}
        miss = min(math.fsum(u for u, _ in tails.values()), 1.0)
        if miss > best:
            best = miss
            result.update(miss=miss, worst_n=n, s=s)
            result["right_sum"] = min(math.fsum(l for _, l in tails.values()), 1.0)
            for key, (upper, lower) in tails.items():
                result[key] = upper
                result[key + "_right_sum"] = lower
    return result


def bias_miss(
    delta: float, pilot_n: int, n: int, negative: bool = False, fixed: bool = False
) -> Record:
    sd = math.sqrt((1 + delta**2 / 2) * ((0 if fixed else 1 / pilot_n) + 1 / n))
    half = float(t.ppf(0.995, n - 1)) / math.sqrt(n)
    left = 0.0 if negative else float(norm.cdf((-0.25 + half - delta) / sd))
    right = float(norm.sf(((-0.25 if negative else 0.25) - half - delta) / sd))
    return {
        "miss": min(left + right, 1.0) if negative or half < 0.25 else 1.0,
        "left": left,
        "right": right,
        "delta": delta,
        "pilot_n": pilot_n,
        "n": n,
        "sd": sd,
        "half": half,
    }

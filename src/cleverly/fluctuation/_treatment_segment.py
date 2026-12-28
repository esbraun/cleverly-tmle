"""Frozen treatment odds limits and certified updates on a projected logit segment."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._typing import FloatArray
from ._treatment_certificate import _integers, _interval_available, _out
from ._treatment_certificate import _product as _interval_product
from ._treatment_certificate import _sum as _interval_sum
from ._treatment_step import (
    _SLACK,
    TreatmentBlock,
    TreatmentResult,
    _product,
    _sum,
    _tilt,
    check_probability,
)

_Bounds = tuple[float, float] | None
_Detail = dict[str, object]


@dataclass(frozen=True)
class TreatmentBox:
    """Entry and tight inclusive carrier limits, in the population's row layout."""

    entry: FloatArray
    lower: FloatArray
    upper: FloatArray

    def __getitem__(self, key: Any) -> TreatmentBox:
        return TreatmentBox(self.entry[key], self.lower[key], self.upper[key])

    def check(self, p: FloatArray) -> None:
        check_probability(p)
        if p.shape != self.entry.shape or not np.all((self.lower <= p) & (p <= self.upper)):
            raise ValueError("treatment probability outside frozen odds limits")


def _directed(b: float, lower: bool) -> float:
    """Resolve an ambiguous rational wall with a dyadic cross-product."""
    n, d = b.as_integer_ratio()
    top, bottom = (n, 3 * d - 2 * n) if lower else (3 * n, d + 2 * n)
    wall = top / bottom
    x, y = wall.as_integer_ratio()
    error = x * bottom - y * top
    if lower and error < 0:
        return math.nextafter(wall, math.inf)
    if not lower and error > 0:
        return math.nextafter(wall, -math.inf)
    return wall


def _wall(b: FloatArray, lower: bool, limit: float) -> FloatArray:
    # Outward enclosures settle explicit walls in bulk. Only endpoints that
    # might round differently need the integer test. Multiplication by 2 is exact.
    num = b if lower else 3 * b
    den = 3 - 2 * b if lower else 1 + 2 * b
    toward = np.inf if lower else -np.inf
    outside = np.nextafter(np.nextafter(num, toward) / np.nextafter(den, -toward), toward)
    uncertain = outside > limit if lower else outside < limit
    wall = np.full_like(b, limit)
    wall[uncertain] = [_directed(x, lower) for x in b[uncertain].tolist()]
    return np.maximum(wall, limit) if lower else np.minimum(wall, limit)


def _binary_wall(b: FloatArray, wall: FloatArray, lower: bool) -> None:
    # A rounded subtraction can span many ulps of a small carrier. Binary
    # search the *carrier* lattice only where the complement further binds.
    other = _wall(1 - b, not lower, float(lower))
    bad = 1 - wall > other if lower else 1 - wall < other
    if not np.any(bad):
        return
    limit = other[bad]
    fail, good = wall[bad].view(np.int64), b[bad].view(np.int64)
    while np.any(np.abs(good - fail) > 1):
        mid = fail + (good - fail) // 2
        complement = 1 - mid.view(float)
        passed = complement <= limit if lower else complement >= limit
        good, fail = np.where(passed, mid, good), np.where(passed, fail, mid)
    wall[bad] = good.view(float)


def freeze_box(entry: FloatArray, bounds: _Bounds, binary: bool) -> TreatmentBox:
    """Freeze effective entries after initial projection, before any targeting."""
    b = np.array(entry, dtype=float, copy=True)
    check_probability(b)
    lo, hi = (0.0, 1.0) if bounds is None else bounds
    if not 0 <= lo < hi <= 1 or not np.all((lo <= b) & (b <= hi)):
        raise ValueError("invalid treatment entry or explicit limits")
    lower, upper = _wall(b, True, lo), _wall(b, False, hi)
    if binary:
        _binary_wall(b, lower, True)
        _binary_wall(b, upper, False)
    for array in (b, lower, upper):
        array.flags.writeable = False
    box = TreatmentBox(b, lower, upper)
    box.check(b)
    return box


@dataclass(frozen=True)
class SegmentResult:
    prediction: FloatArray
    alpha: float
    objective: float
    diagnostics: _Detail


def _direction(p: FloatArray, q: FloatArray) -> FloatArray:
    # On this segment both odds ratios are at most nine, so neither log1p
    # approaches its singularity. Preserve tiny changes between adjacent floats.
    delta = q - p
    d = np.log1p(delta / p) - np.log1p(-delta / (1 - p))
    if not np.all(np.isfinite(d) & (np.sign(d) == np.sign(delta))):
        raise ValueError("invalid projected treatment direction")
    return d


def _interpolate(p: FloatArray, q: FloatArray, d: FloatArray, alpha: float) -> FloatArray:
    if alpha == 0:
        return p
    if alpha == 1:
        return q
    if not 0 < alpha < 1:
        raise ValueError("invalid treatment segment fraction")
    return np.clip(_tilt(p, alpha * d), np.minimum(p, q), np.maximum(p, q))


def _exact_sign(a: FloatArray, s: FloatArray, w: FloatArray, d: FloatArray, interior: bool) -> int:
    weights, _ = _integers(w)
    direction, _ = _integers(d)
    probabilities, denominator = _integers(s)
    products = [x * y for x, y in zip(weights, direction, strict=True)]
    total = sum(
        v * ((denominator if y else 0) - p)
        for v, y, p in zip(products, a, probabilities, strict=True)
    )
    num, den = _SLACK.as_integer_ratio()
    if interior and abs(total) * den <= num * denominator * sum(map(abs, products)):
        return 0
    return (total > 0) - (total < 0)


class _Derivative:
    """Compare the stored derivative to zero or to the two interior limits."""

    def __init__(self, a: FloatArray, w: FloatArray, d: FloatArray) -> None:
        self.a, self.w, self.d = a, w, d
        self.wd = _product(w, d)
        self.tolerance = _SLACK * _sum(np.abs(self.wd))
        self.available = _interval_available()
        if self.available:
            with np.errstate(under="ignore"):
                terms = _out(np.abs(self.wd), np.abs(self.wd))
                self.lo = np.nextafter(_SLACK * _interval_sum(terms.lo, -np.inf), -np.inf)
                self.hi = np.nextafter(_SLACK * _interval_sum(terms.hi, np.inf), np.inf)

    def value(self, s: FloatArray) -> float:
        return _sum(_product(self.wd, self.a - s))

    def compare(self, s: FloatArray, interior: bool = False) -> int:
        residual = self.a - s
        _product(self.wd, residual)
        if self.available:
            with np.errstate(under="ignore"):
                terms = _interval_product(
                    self.w, _interval_product(self.d, _out(residual, residual))
                )
                lo = _interval_sum(terms.lo, -np.inf)
                hi = _interval_sum(terms.hi, np.inf)
                threshold = self.hi if interior else 0.0
                if lo > threshold:
                    return 1
                if hi < -threshold:
                    return -1
                if interior and max(-lo, hi) <= self.lo:
                    return 0
        return _exact_sign(self.a, s, self.w, self.d, interior)


def _maximize(
    p: FloatArray, q: FloatArray, derivative: _Derivative, budget: int = 64
) -> tuple[float, int, str]:
    if derivative.compare(p) <= 0:
        return 0.0, 0, "nonpositive"
    if derivative.compare(q) >= 0:
        return 1.0, 0, "wall"
    lo, hi = 0.0, 1.0
    for step in range(1, budget + 1):
        mid = (lo + hi) / 2
        if not lo < mid < hi:
            break
        s = _interpolate(p, q, derivative.d, mid)
        sign = derivative.compare(s, interior=True)
        if sign == 0:
            return mid, step, "interior"
        if sign > 0:
            lo = mid
        else:
            hi = mid
    raise ValueError("treatment segment bisection exhausted")


def _recheck(derivative: _Derivative, s: FloatArray, alpha: float) -> None:
    sign = derivative.compare(s, interior=0 < alpha < 1)
    if (alpha < 1 and sign > 0) or (alpha > 0 and sign < 0):
        raise ValueError("treatment segment optimality recheck failed")


def _extrema(values: FloatArray) -> tuple[float, float] | None:
    return (float(values.min()), float(values.max())) if values.size else None


def _audit(
    p: FloatArray,
    change: FloatArray,
    raw: FloatArray,
    box: TreatmentBox,
    q: FloatArray,
    d: FloatArray,
    alpha: float,
    s: FloatArray,
) -> _Detail:
    box.check(s)
    actual = _direction(p, s)
    projected = raw != q
    return {
        "alpha": alpha,
        "identity": bool(np.array_equal(s, p)),
        "projected_rows": int(projected.sum()),
        "lower_contacts": int((s == box.lower).sum()),
        "upper_contacts": int((s == box.upper).sum()),
        "projected_lower": int((raw < box.lower).sum()),
        "projected_upper": int((raw > box.upper).sum()),
        "max_increment": float(np.max(np.abs(change), initial=0.0)),
        "max_projected_increment": float(np.max(np.abs(change[projected]), initial=0.0)),
        "max_projection": float(np.max(np.abs(change[projected] - d[projected]), initial=0.0)),
        "max_realized_increment": float(np.max(np.abs(actual), initial=0.0)),
        # These records persist across rounds, indicators and carried folds.
        "segment_rows": int(p.size),
        "raw_increment_range": _extrema(change),
        "projected_direction_range": _extrema(d),
        "realized_increment_range": _extrema(actual),
    }


def solve_segment(
    block: TreatmentBlock,
    free: TreatmentResult,
    box: TreatmentBox,
    *,
    diagnostics: _Detail | None = None,
) -> SegmentResult:
    """Accept a certified free result or optimize toward its projected destination."""
    p, raw = block.p, free.prediction
    box.check(p)
    if not np.all(np.isfinite(free.increment) & (raw >= 0) & (raw <= 1)):
        raise ValueError("invalid free treatment proposal")
    q = np.clip(raw, box.lower, box.upper)
    d = _direction(p, q)
    derivative = _Derivative(block.a, block._weights, d)
    if np.array_equal(q, p):
        alpha, steps, reason = 0.0, 0, "flat" if np.array_equal(raw, p) else "blocked"
    elif np.array_equal(q, raw):
        alpha, steps, reason = 1.0, 0, "free"
    else:
        alpha, steps, reason = _maximize(p, q, derivative)
    s = _interpolate(p, q, d, alpha)
    if alpha and np.array_equal(s, p):
        alpha, reason = 0.0, "rounded_identity"
    # Publish checks as they become available, even if the final gate vetoes.
    checks = {} if diagnostics is None else diagnostics
    checks.update(_audit(p, free.increment, raw, box, q, d, alpha, s))
    if reason != "free":
        _recheck(derivative, s, alpha)
    checks.update(
        segment_reason=reason,
        bisections=steps,
        derivative=math.ldexp(derivative.value(s), -block._shift),
        derivative_tolerance=math.ldexp(derivative.tolerance, -block._shift),
    )
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        block._check_gain(s, alpha * d, checks)
    objective = checks.get("objective")
    if not isinstance(objective, float) or not math.isfinite(objective):
        raise ValueError("treatment segment objective unavailable")
    return SegmentResult(s, alpha, objective, checks)


def carry_segment(
    p: FloatArray, change: FloatArray, box: TreatmentBox, alpha: float
) -> tuple[FloatArray, _Detail]:
    """Project locally before applying the fraction selected by production."""
    box.check(p)
    if alpha == 0:
        return p, {"alpha": alpha, "identity": True, "segment_reason": "zero_fraction"}
    raw = _tilt(p, change)
    q = np.clip(raw, box.lower, box.upper)
    d = _direction(p, q)
    s = _interpolate(p, q, d, alpha)
    return s, _audit(p, change, raw, box, q, d, alpha, s)

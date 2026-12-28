"""Certified treatment score and projection checks on one fixed positive-weight block.

The floating solve supplies proposals only. A proof uses either outward enclosures
or integer arithmetic with common binary scales and a small rational solve.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import NamedTuple

import numpy as np
from scipy.optimize import linprog

from .._typing import FloatArray
from ._treatment_design import solve_exact


class _Result(NamedTuple):
    passed: bool
    method: str
    max_correction: float = math.nan
    min_margin: float = math.nan
    correction_ok: bool = False


def _integers(values: FloatArray) -> tuple[list[int], int]:
    """Align finite binary64 significands to a shared denominator, including subnormals."""
    parts: list[tuple[int, int]] = []
    for bits in values.ravel().view(np.uint64).tolist():
        exponent = (bits >> 52) & 2047
        mantissa = bits & ((1 << 52) - 1)
        if exponent:
            mantissa |= 1 << 52
        if bits >> 63:
            mantissa = -mantissa
        parts.append((mantissa, max(1, exponent) - 1075))
    base = min((exp for m, exp in parts if m), default=0)
    shift = max(0, -base)
    return [m << (exp + shift) if m else 0 for m, exp in parts], 1 << shift


def _dot(x: list[int], y: list[int]) -> int:
    return sum(i * j for i, j in zip(x, y, strict=True))


def _exact(
    h: FloatArray, c: FloatArray, a: FloatArray, w: FloatArray, n: int, tol: float, s: FloatArray
) -> _Result:
    weights, dw = _integers(w)
    probabilities, ds = _integers(s)
    (t,), dt = _integers(np.array([tol]))
    signs = [1 if ai else -1 for ai in a]
    residual = [ds - p if y > 0 else -p for y, p in zip(signs, probabilities, strict=True)]
    weighted = [r * wi for r, wi in zip(residual, weights, strict=True)]
    threshold = t * min(n * dw, sum(weights)) * ds
    for column in h.T:
        values, dh = _integers(column)
        if abs(_dot(values, weighted)) * dt > threshold * dh:
            return _Result(False, "exact")

    # Scale each C column independently. This preserves its span. The resulting
    # projection is in residual numerator units, so W and C denominators cancel.
    columns = [_integers(column)[0] for column in c.T]
    gram = []
    for column in columns:
        wc = [wi * ci for wi, ci in zip(weights, column, strict=True)]
        gram.append([Fraction(_dot(wc, other)) for other in columns])
    rhs = [Fraction(_dot(column, weighted)) for column in columns]
    x = solve_exact(gram, rhs) if columns else []
    dx = math.lcm(*(xi.denominator for xi in x))
    correction = [0] * len(weights)
    for xi, column in zip(x, columns, strict=True):
        factor = xi.numerator * (dx // xi.denominator)
        for i, ci in enumerate(column):
            correction[i] += factor * ci
    maximum = max(map(abs, correction))
    margin = min(y * (dx * r - u) for y, r, u in zip(signs, residual, correction, strict=True))
    small = maximum * dt <= t * ds * dx
    passed = small and margin > 0
    return _Result(passed, "exact", maximum / (ds * dx), margin / (ds * dx), small)


def _interval_available() -> bool:
    """Check binary64 adjacency and gradual underflow (including subnormal inputs)."""
    with np.errstate(all="ignore"):
        tiny = np.array([2.0**-1022])
        half = tiny * 0.5
        return bool(
            np.nextafter(np.float64(0), np.inf).view(np.uint64) == 1
            and half.view(np.uint64)[0] == 1 << 51
            and (half + half)[0] == tiny[0]
            and np.nextafter(tiny, -np.inf).view(np.uint64)[0] == (1 << 52) - 1
        )


class _Bounds(NamedTuple):
    lo: FloatArray
    hi: FloatArray

    def magnitude(self) -> FloatArray:
        return np.maximum(-self.lo, self.hi)


def _out(lo: FloatArray, hi: FloatArray) -> _Bounds:
    return _Bounds(np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf))


def _product(a: FloatArray, b: _Bounds) -> _Bounds:
    x, y = a * b.lo, a * b.hi
    return _out(np.minimum(x, y), np.maximum(x, y))


def _sum(values: FloatArray, direction: float) -> FloatArray:
    """Pairwise reduction on axis zero with one outward step per addition."""
    while len(values) > 1:
        end = len(values) // 2 * 2
        pairs = np.nextafter(values[:end:2] + values[1:end:2], direction)
        values = pairs if end == len(values) else np.concatenate((pairs, values[-1:]))
    return values[0]


def _multiply(left: FloatArray, right: _Bounds) -> _Bounds:
    """Matrix times interval matrix. Bound one output column at a time."""
    columns = []
    for lo, hi in zip(right.lo.T, right.hi.T, strict=True):
        terms = _product(left.T, _Bounds(lo[:, None], hi[:, None]))
        columns.append((_sum(terms.lo, -np.inf), _sum(terms.hi, np.inf)))
    if not columns:
        raise ValueError("empty treatment product")
    lower, upper = zip(*columns, strict=True)
    return _Bounds(np.column_stack(lower), np.column_stack(upper))


class _Inverse(NamedTuple):
    gram: _Bounds
    proposal: FloatArray
    gap: float


def _inverse(c: FloatArray, w: FloatArray) -> _Inverse:
    gram = _multiply(c.T, _product(w[:, None], _Bounds(c, c)))
    proposal = np.linalg.inv(c.T @ (w[:, None] * c))
    rg = _multiply(proposal, gram)
    identity = np.eye(len(proposal))
    error = _out(identity - rg.hi, identity - rg.lo)
    rho = np.max(_sum(error.magnitude().T, np.inf))
    gap = float(np.nextafter(1.0 - rho, -np.inf))
    if not gap > 0:
        raise ArithmeticError("unproved treatment inverse")
    return _Inverse(gram, proposal, gap)


def _projection(c: FloatArray, wd: _Bounds, inverse: _Inverse) -> _Bounds:
    b = _multiply(c.T, wd)
    gram, proposal, gap = inverse
    # Any finite x suffices. Enclose R(b-Gx) and use the certified lower
    # bound on 1-||I-RG||_inf to enclose G^-1 b in a box around x.
    x = proposal @ (0.5 * b.lo + 0.5 * b.hi)
    gx = _multiply(x.T, _Bounds(gram.lo.T, gram.hi.T))
    error = _out(b.lo - gx.hi.T, b.hi - gx.lo.T)
    eta = np.max(_multiply(proposal, error).magnitude())
    radius = np.nextafter(eta / gap, np.inf)
    return _multiply(c, _out(x - radius, x + radius))


class TreatmentCertificate:
    """Check endpoints after the design's exact span check, preserving the full n."""

    def __init__(
        self, h: FloatArray, c: FloatArray, a: FloatArray, w: FloatArray, n: int, tol: float
    ) -> None:
        self._h, self._c, self._a, self._w = (
            np.array(value, dtype=float, copy=True) for value in (h, c, a, w)
        )
        self._n = int(n)
        self._tol = float(tol)
        self._inverse: _Inverse | None = None
        self._result = _Result(False, "unchecked")
        self._proof: _Result | None = None

    @property
    def method(self) -> str:
        return self._result.method

    @property
    def max_correction(self) -> float:
        """Upper bound or rounded exact maximum, NaN if projection was skipped."""
        return self._result.max_correction

    @property
    def min_margin(self) -> float:
        """Lower bound or rounded exact minimum, NaN if projection was skipped."""
        return self._result.min_margin

    def check(self, s: FloatArray) -> bool:
        """Authorize only a proved absolute score, correction and strict sign check."""
        self._result = _Result(False, "uncertified")
        h, c, a, w = self._h, self._c, self._a, self._w
        s = np.asarray(s, dtype=float)
        if not (
            a.ndim == 1
            and 0 < a.size <= self._n
            and w.shape == s.shape == a.shape
            and h.ndim == c.ndim == 2
            and len(h) == len(c) == len(a)
            and (c.shape[1] or not np.any(h.view(np.uint64) << 1))
            and all(np.all(np.isfinite(v)) for v in (h, c, a, w, s))
            and np.all((a == 0) | (a == 1))
            and np.all(w > 0)
            and math.isfinite(self._tol)
            and self._tol >= 0
        ):
            return False
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                if self._n <= 2**53 and _interval_available():
                    result = self._interval(s)
                    if result is not None:
                        self._result = result
                        return result.passed
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            pass
        try:
            self._result = _exact(h, c, a, w, self._n, self._tol, s)
        except (ArithmeticError, ValueError):
            return False
        return self._result.passed

    def check_overlap(self, s: FloatArray) -> bool:
        """Check a separate overlap witness after the ordinary certificate failed."""
        try:
            actual = _exact(self._h, self._c, self._a, self._w, self._n, self._tol, s)
            if not actual.correction_ok:
                return False
            if self._proof is None:
                self._proof = self._overlap()
            if not self._proof.passed:
                return False
            self._result = _Result(
                True, "exact_overlap", actual.max_correction, self._proof.min_margin
            )
            return True
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError):
            return False

    def _overlap(self) -> _Result:
        # Homogeneity lets us fix the minimum magnitude at one. Only rank
        # equalities and variable bounds are needed, even on large blocks.
        a, c, w = self._a, self._c, self._w
        sign = 2 * a - 1
        equal = (c * (w * sign)[:, None]).T
        found = linprog(np.ones(len(a)), A_eq=equal, b_eq=np.zeros(len(equal)), bounds=(1, None))
        if not found.success or found.x is None or not np.all(np.isfinite(found.x) & (found.x > 0)):
            return _Result(False, "no_witness")
        # The LP supplies no evidence on its own. Project the signed
        # proposal exactly and prove every sign. Its scale is arbitrary.
        witness = a - sign * (found.x / np.max(found.x))
        return _exact(c, c, a, w, self._n, 1.0, witness)

    def _interval(self, s: FloatArray) -> _Result | None:
        """Return None for an inconclusive comparison, including touching bounds."""
        h, c, a, w = self._h, self._c, self._a, self._w
        residual = (a - s)[:, None]
        d = _out(residual, residual)
        wd = _product(w[:, None], d)
        score = _multiply(h.T, wd)
        lower = np.minimum(_sum(w[:, None], -np.inf), self._n)
        upper = np.minimum(_sum(w[:, None], np.inf), self._n)
        threshold = _out(self._tol * lower, self._tol * upper)
        if np.any(score.lo > threshold.hi) or np.any(-score.hi > threshold.hi):
            return _Result(False, "interval")
        if not np.all(score.magnitude() <= threshold.lo):
            return None

        if c.shape[1]:
            if self._inverse is None:
                self._inverse = _inverse(c, w)
            u = _projection(c, wd, self._inverse)
        else:
            zero = np.zeros_like(residual)
            u = _Bounds(zero, zero)
        # W is strictly positive, so v and d-u have identical row signs.
        adjusted = _out(d.lo - u.hi, d.hi - u.lo)
        signed = _product(np.where(a[:, None] == 1, 1.0, -1.0), adjusted)
        maximum = float(np.max(u.magnitude()))
        margin = float(np.min(signed.lo))
        if not (math.isfinite(maximum) and math.isfinite(margin)):
            return None
        if maximum <= self._tol and margin > 0:
            return _Result(True, "interval", maximum, margin)
        if np.any(np.maximum(u.lo, -u.hi) > self._tol) or np.any(signed.hi <= 0):
            return _Result(False, "interval", maximum, margin)
        return None

"""Certified treatment score and projection checks on one fixed positive-weight block.

The floating solve supplies proposals only. A proof uses either outward enclosures
or integer arithmetic with common binary scales and a small rational solve.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import NamedTuple

import numpy as np

from .._typing import FloatArray
from ._treatment_design import solve_exact


class _Result(NamedTuple):
    passed: bool
    method: str
    max_correction: float = math.nan
    min_margin: float = math.nan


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
    passed = maximum * dt <= t * ds * dx and margin > 0
    return _Result(passed, "exact", maximum / (ds * dx), margin / (ds * dx))

"""Select treatment predictor coordinates and map them back in original units.

The numerical rank only proposes a basis. Exact spanning relations account for
every discarded column. The score certificate separately proves independence
through the weighted Gram matrix of the selected columns.
"""

from __future__ import annotations

from fractions import Fraction
from math import frexp, ldexp

import numpy as np
from scipy.linalg import qr

from .._typing import FloatArray, IntArray


def _gradual_underflow() -> bool:
    """Verify both subnormal production and consumption in the current environment."""
    with np.errstate(all="ignore"):
        tiny = np.array([2.0**-1022])
        half = tiny * 0.5
        return bool(half.view(np.uint64)[0] == 1 << 51 and (half + half)[0] == tiny[0])


def _bits(values: FloatArray) -> IntArray:
    """Canonicalize signed zeros and guard conversions of stored subnormals."""
    bits = values.view(np.int64)
    magnitude = bits & ((1 << 63) - 1)
    if np.any((magnitude > 0) & (magnitude < 1 << 52)) and not _gradual_underflow():
        raise ValueError("subnormal treatment values require gradual underflow")
    return np.where(magnitude == 0, 0, bits)


def _checked_round(value: float, nonzero: bool) -> float:
    """A zero from a nonzero input could itself be a flushed subnormal."""
    if nonzero and abs(value) < 2.0**-1022 and not _gradual_underflow():
        raise ValueError("subnormal treatment coefficient requires gradual underflow")
    return value


def _rounded(value: Fraction) -> float:
    return _checked_round(float(value), bool(value))


def _dot(x: list[Fraction], y: list[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(x, y, strict=True)), Fraction())


def solve_exact(matrix: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    """Solve a square rational system by elimination with row interchanges."""
    rows = [[*row, value] for row, value in zip(matrix, rhs, strict=True)]
    n = len(rows)
    for k in range(n):
        pivot = next((i for i in range(k, n) if rows[i][k]), None)
        if pivot is None:
            raise ValueError("singular exact treatment system")
        rows[k], rows[pivot] = rows[pivot], rows[k]
        for i in range(k + 1, n):
            if rows[i][k]:
                ratio = rows[i][k] / rows[k][k]
                for j in range(k + 1, n + 1):
                    rows[i][j] -= ratio * rows[k][j]
    x = [Fraction()] * n
    for k in reversed(range(n)):
        x[k] = (rows[k][n] - _dot(rows[k][k + 1 : n], x[k + 1 :])) / rows[k][k]
    return x


def _rational(values: FloatArray) -> list[Fraction]:
    return [Fraction(float(v)) for v in values]


def _propose_rank(singular_values: FloatArray, n: int, d: int) -> int:
    cutoff = np.finfo(float).eps * max(n, d) * singular_values[0]
    return int(np.count_nonzero(singular_values > cutoff))


def _groups(bits: IntArray) -> dict[int, list[int]]:
    """Group identical nonzero columns before scaling, including signed zeros."""
    groups: dict[int, list[int]] = {}
    for j, column in enumerate(bits.T):
        if np.any(column):
            representative = next((i for i in groups if np.array_equal(column, bits[:, i])), j)
            groups.setdefault(representative, []).append(j)
    return groups


def _basis(
    h: FloatArray, bits: IntArray, groups: dict[int, list[int]]
) -> tuple[FloatArray, tuple[int, ...], tuple[int, ...], float]:
    n, d = h.shape
    scales = [0] * d
    if not groups:
        return np.empty((n, 0)), (), tuple(scales), 1.0

    unique = list(groups)
    scaled = h[:, unique]
    with np.errstate(under="ignore", over="ignore"):
        for k, j in enumerate(unique):
            exponent = -frexp(float(np.max(np.abs(h[:, j]))))[1]
            scaled[:, k] = np.ldexp(h[:, j], exponent)
            _bits(scaled[:, k])
            if not np.array_equal(_bits(np.ldexp(scaled[:, k], -exponent)), bits[:, j]):
                raise ValueError("lossy treatment design scaling")
            for i in groups[j]:
                scales[i] = exponent

    singular = np.linalg.svd(scaled, compute_uv=False)
    rank = _propose_rank(singular, n, d)
    if not rank or not np.all(np.isfinite(singular)):
        raise ValueError("unresolved treatment design rank")
    _, _, order = qr(scaled, pivoting=True, mode="economic")
    pivots = tuple(unique[i] for i in order[:rank])
    c = scaled[:, order[:rank]]
    selected = np.linalg.svd(c, compute_uv=False)
    cutoff = np.finfo(float).eps * max(n, rank) * selected[0]
    if not np.all(np.isfinite(selected)) or selected[-1] <= cutoff:
        raise ValueError("ill-conditioned treatment basis")
    return c, pivots, tuple(scales), float(selected[0] / selected[-1])


def _relations(
    h: FloatArray,
    c: FloatArray,
    groups: dict[int, list[int]],
    pivots: tuple[int, ...],
    scales: tuple[int, ...],
) -> list[list[Fraction]]:
    """Return columns of B for H = C B, checking all nontrivial relations."""
    rank = len(pivots)
    columns = [[Fraction()] * rank for _ in range(h.shape[1])]
    _, _, order = qr(c.T, pivoting=True, mode="economic")
    rows = order[:rank]
    system = [_rational(row) for row in c[rows]]
    for j, copies in groups.items():
        if j in pivots:
            relation = [Fraction()] * rank
            relation[pivots.index(j)] = Fraction(2) ** (-scales[j])
        else:
            relation = solve_exact(system, _rational(h[rows, j]))
            for row, value in zip(c, h[:, j], strict=True):
                if _dot(_rational(row), relation) != Fraction(float(value)):
                    raise ValueError("treatment basis failed exact span verification")
        for i in copies:
            columns[i] = relation
    return columns


class TreatmentDesign:
    """Coordinates for one finite positive-weight block of original columns.

    Scales are binary exponents applied to the original columns. Pivots
    index those columns in the order used by the selected design C.
    """

    def __init__(self, h: FloatArray) -> None:
        h = np.asarray(h, dtype=float)
        if h.ndim != 2 or not np.all(np.isfinite(h)):
            raise ValueError("expected a finite treatment design matrix")
        self._width = h.shape[1]
        bits = _bits(h)
        self._groups = _groups(bits)
        self._columns: list[list[Fraction]] | None = None
        try:
            self.c, self.pivots, self.scales, self.condition = _basis(h, bits, self._groups)
            self.rank = len(self.pivots)
            if self.rank < len(self._groups):
                self._columns = _relations(h, self.c, self._groups, self.pivots, self.scales)
        except (np.linalg.LinAlgError, ArithmeticError) as exc:
            raise ValueError("unresolved treatment design rank") from exc

    def coefficient(self, theta: FloatArray) -> FloatArray:
        """Return the minimum-norm original coefficient for C theta."""
        return self._map(theta, project=False)

    def project(self, a: FloatArray) -> FloatArray:
        """Remove the null component of a coefficient selected in original units."""
        return self._map(a, project=True)

    def _map(self, values: FloatArray, *, project: bool) -> FloatArray:
        values = np.asarray(values, dtype=float)
        size = self._width if project else self.rank
        if values.shape != (size,) or not np.all(np.isfinite(values)):
            raise ValueError("invalid treatment coefficient")
        _bits(values)
        try:
            if self._columns is not None:
                # Solve B B.T x = theta, using theta = B a for projection.
                rows = [list(row) for row in zip(*self._columns, strict=True)]
                gram = [[_dot(row, other) for other in rows] for row in rows]
                v = _rational(values)
                theta = [_dot(row, v) for row in rows] if project else v
                x = solve_exact(gram, theta)
                return np.array([_rounded(_dot(col, x)) for col in self._columns])

            result = np.zeros(self._width)
            for k, j in enumerate(self.pivots):
                copies = self._groups[j]
                if len(copies) == 1:
                    if project:
                        result[j] = values[j]
                    else:
                        value = float(values[k])
                        result[j] = _checked_round(ldexp(value, self.scales[j]), bool(value))
                else:
                    # Divide before the sole rounding, even if the total overflows binary64.
                    if project:
                        total = sum(_rational(values[copies]), Fraction())
                    else:
                        total = Fraction(float(values[k])) * Fraction(2) ** self.scales[j]
                    result[copies] = _rounded(total / len(copies))
            return result
        except ArithmeticError as exc:
            raise ValueError("unrepresentable treatment coefficient") from exc

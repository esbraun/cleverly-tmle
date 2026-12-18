r"""The density checks of :meth:`~cleverly.assessment.DiagnosticsFacade.learners` (X130 Part B).

Pure functions on arrays. :mod:`cleverly.validation._learner_assessment` builds the arrays from a
fit and words the readings.

**Coverage tests** (Zhao, Dalmasso, Izbicki and Lee 2021, arXiv 2102.10473v6, Alg. 1 and 3).
For an out-of-fold dose density :math:`\hat g(\cdot \mid x)` the probability integral transform
:math:`u_i = \hat F(A_i \mid x_i)` is i.i.d. uniform and independent of the covariates when
:math:`\hat g` is the true conditional density (their Thm. 2 and Cor. 1). The test regresses
:math:`1\{u < \alpha\}` on a fixed basis of the full conditioning set at each
:math:`\alpha \in \{0.1, \ldots, 0.9\}`, with the global statistic

.. math:: S = \frac{1}{n} \sum_i \frac{1}{9} \sum_\alpha (\hat r_\alpha(x_i) - \alpha)^2

and the local statistic :math:`T(x_0)` at chosen points. The null redraws :math:`u` as i.i.d.
uniforms independent of :math:`x` and recomputes the statistic with the same hat matrix, so the
Monte Carlo test is exact for the true density. The p-value is the standard Monte Carlo
p-value with a random tie break, :math:`(1 + \#\{S^* > S\} + V \#\{S^* = S\}) / (M + 1)`,
which has level exactly 0.05 at :math:`M = 199` (a derivation of the X130 Part B plan, not
Zhao et al.'s form, which omits the ``+1``).

At a declared atom :math:`a` of a mixed density the transform is randomized,
:math:`u = \hat F(a^-) + V \hat p(a)`, the construction of Czado, Gneiting and Held (2007
manuscript, eqs. (1), (2) and (B.1)); it is uniform when the mixed law is the true one (plan
sec. 2.2.1, a derivation).

**History test of a node mechanism** (X130 Part C plan, sec. 2.4, a derivation of the plan's
own). For a binary or categorical node with out-of-fold probabilities :math:`\hat g` on the
rows at risk, the residual :math:`e_i = 1\{A_i = k\} - \hat g_k(H_i)` of each non-reference
level is projected on a fixed basis :math:`B(H)` of the node's history window, and

.. math:: S = \frac{1}{n} \sum_k \sum_i (P_B e_k)_i^2.

The reference redraws the labels from :math:`\hat g` itself, held fixed, and recomputes
:math:`S^*` with the same projection: a plug-in redraw null from the fitted mechanism, with no
refit. It is exact only when :math:`\hat g` is the true mechanism, fixed apart from the labels
(an oracle). On a fitted mechanism neither exactness nor a level transfers, and the level claim
rests on measured rates. The family of ``k`` node models draws ``M`` redraws with
``M + 1 = max(200, ceil(20 k / 0.05))``, so the smallest Bonferroni-adjusted p-value can reach
0.05 at any ``k``. A node stops early once 20 redraws strictly exceed :math:`S` (Besag and
Clifford's sequential rule as restated by Besag, 2004 lecture notes, Section 2.2.1, and by
Fischer and Ramdas, arXiv 2401.07365v5, eq. (8)), and then reports ``(20 + E_L) / L`` with
``E_L`` ties among its ``L`` redraws; that node's fixed-``M`` p-value is at least
``21 / (M + 1)``, above the Bonferroni threshold ``20 / (M + 1)``, so the family's flags are the
fixed-``M`` test's, ties included.

**Balance identity of a policy ratio** (plan sec. 2.3, a derivation). For a deterministic policy
component :math:`d_c` with :math:`g^{d_c} \ll g`, every bounded :math:`h` satisfies
:math:`E[r_c(A, W) h(A, W)] = E[h(d_c(A, W), W)]`. The check averages
:math:`\phi = \hat r_c h(A, W) - h(d_c(A, W), W)` over bounded functions, with a sandwich
standard error over rows or clusters and a Bonferroni critical value on Student's ``t``.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
from scipy.stats import t as student_t

__all__ = [
    "ALPHAS",
    "BALANCE_LEVEL",
    "BALANCE_MAX_COLUMNS",
    "BALANCE_TAIL_INDEX",
    "BLOCK_ROWS",
    "COVERAGE_LEVEL",
    "COVERAGE_MIN_CLUSTERS",
    "COVERAGE_NULL_DRAWS",
    "HISTORY_CHUNK",
    "HISTORY_LEVEL",
    "HISTORY_STOP_EXCEEDANCES",
    "POINT_TIE_TOLERANCE",
    "ROUNDING_FLOOR",
    "BalanceColumns",
    "BalanceTest",
    "CoverageTest",
    "HistoryTest",
    "Projection",
    "SequentialPvalue",
    "balance_columns",
    "balance_test",
    "basis_form",
    "basis_width",
    "block_bounds",
    "coverage_basis",
    "coverage_test",
    "family_draws",
    "hill_tail_index",
    "history_test",
    "mixed_pit",
    "one_row_per_cluster",
    "pit",
    "projection",
    "sequential_pvalue",
    "tie_broken_pvalue",
]

#: The levels of the coverage regressions (Zhao et al. leave the grid to the user).
ALPHAS: Final = tuple(round(0.1 * k, 1) for k in range(1, 10))

#: Null draws of the coverage tests; ``0.05 (M + 1)`` is an integer, so the tie-broken
#: Monte Carlo test has level exactly 0.05.
COVERAGE_NULL_DRAWS: Final = 199

#: The global coverage test's level.
COVERAGE_LEVEL: Final = 0.05

#: The fewest clusters a clustered coverage test reads (one row each). A declared power floor,
#: not a theorem: the null stays exact at any count.
COVERAGE_MIN_CLUSTERS: Final = 100

#: Rows per basis column below which the basis falls back to a smaller one.
ROWS_PER_COLUMN: Final = 20

#: The balance test's family level.
BALANCE_LEVEL: Final = 0.05

#: Columns of the balance functions' covariate block above which it runs over principal
#: components.
BALANCE_MAX_COLUMNS: Final = 10

#: The Hill tail index below which the balance reading warns (declared with ``q = ceil(sqrt(k))``).
BALANCE_TAIL_INDEX: Final = 2.5

#: The relative size at or below which a balance moment's SE is the rounding of an exact
#: identity rather than sampling noise: a true imbalance's SE is its SD over the square root of
#: the units, many orders of magnitude above this at any sample size the library fits.
ROUNDING_FLOOR: Final = 1e-12

#: Histogram bins of the PIT picture.
PIT_BINS: Final = 10

#: The history test's family level.
HISTORY_LEVEL: Final = 0.05

#: The strict exceedances ``S* > S`` at which a node's redraws stop (the sequential rule's
#: ``h``). Twenty keeps a stopped node's fixed-``M`` p-value above ``20 / (M + 1)``.
HISTORY_STOP_EXCEEDANCES: Final = 20

#: Redraws per projection block, which bounds the memory of an ``n_t x chunk`` block.
HISTORY_CHUNK: Final = 256


# ------------------------------------------------------------------ the PIT


def pit(density: Any, dose: Any) -> np.ndarray:
    """``(n,)`` values of :math:`\\hat F(A_i \\mid x_i)` of a :class:`ConditionalDensity`.

    Parameters
    ----------
    density : ConditionalDensity
        The out-of-fold density, one row per observation.
    dose : array_like
        ``(n,)`` observed dose.

    Returns
    -------
    ndarray
        The fitted CDF at each row's dose, the mass from the lowest edge to the dose.
    """
    a = np.asarray(dose, dtype=float).reshape(-1)
    lowest = float(np.asarray(density.edges, dtype=float)[0])
    return np.clip(np.asarray(density.mass_between(np.full(a.size, lowest), a)), 0.0, 1.0)


def mixed_pit(density: Any, dose: Any, uniforms: Any) -> np.ndarray:
    """The randomized PIT of a :class:`MixedDensity` with declared atoms.

    Off the atoms, ``F(A | x) = mass_between(e_0, A) + sum_{a_k < A} p_k(x)``. At a row whose
    dose is an atom ``a``, ``u = F(a- | x) + V p(a | x)`` with ``V`` from ``uniforms``.

    Parameters
    ----------
    density : MixedDensity
        The out-of-fold mixed law.
    dose : array_like
        ``(n,)`` observed dose.
    uniforms : array_like
        ``(n,)`` independent uniforms, read only at the rows on an atom.

    Returns
    -------
    ndarray
        ``(n,)`` randomized PIT values.
    """
    a = np.asarray(dose, dtype=float).reshape(-1)
    v = np.asarray(uniforms, dtype=float).reshape(-1)
    atoms = np.asarray(density.atoms, dtype=float)
    p = np.asarray(density.atom_probabilities, dtype=float)
    if density.continuous is None:
        continuous = np.zeros(a.size)
    else:
        lowest = float(np.asarray(density.continuous.edges, dtype=float)[0])
        continuous = np.asarray(density.mass_between(np.full(a.size, lowest), a), dtype=float)
    below = (atoms[None, :] < a[:, None]) if atoms.size else np.zeros((a.size, 0), dtype=bool)
    lower = continuous + (p * below).sum(axis=1)
    index = np.asarray(density.atom_of(a))
    at_atom = index >= 0
    mass = np.where(at_atom, p[np.arange(a.size), np.maximum(index, 0)], 0.0) if atoms.size else 0.0
    return np.clip(np.where(at_atom, lower + v * mass, lower), 0.0, 1.0)


def one_row_per_cluster(cluster: Any, rng: np.random.Generator) -> np.ndarray:
    """One row of each cluster, drawn uniformly, as sorted row indices.

    Parameters
    ----------
    cluster : array_like
        ``(n,)`` cluster codes.
    rng : numpy.random.Generator
        The check's draw.

    Returns
    -------
    ndarray
        One index per cluster.
    """
    codes = np.asarray(cluster).reshape(-1)
    order = rng.permutation(codes.size)
    _, first = np.unique(codes[order], return_index=True)
    return np.sort(order[first])


# ------------------------------------------------------------------ the basis


def _standardize(column: np.ndarray) -> np.ndarray:
    sd = float(column.std())
    return (column - column.mean()) / sd if sd > 0 else column - column.mean()


@dataclass(frozen=True)
class _Basis:
    """A fixed regression basis: the name of its form, its row map and its column count.

    ``transform`` is row-wise (its value at a row depends on that row alone), so the design is
    built block by block (:func:`projection`) and never held whole.
    """

    form: str
    transform: Callable[[np.ndarray], np.ndarray]
    columns: int


def _basis_form(matrix: np.ndarray, flags: np.ndarray) -> tuple[list[int], list[int], int, str]:
    """The continuous and binary columns used, and the default form's column count and kind."""
    n, p = matrix.shape
    limit = n / ROWS_PER_COLUMN
    # A column with more than one value: one pass of min and max, not a sort per column.
    varying = (matrix.min(axis=0) < matrix.max(axis=0)) if n else np.zeros(p, dtype=bool)
    continuous = [j for j in range(p) if not flags[j] and varying[j]]
    binary = [j for j in range(p) if flags[j] and varying[j]]
    spline = 1 + 4 * len(continuous) + len(binary)
    if spline <= limit:
        return continuous, binary, spline, "spline"
    linear = 1 + len(continuous) + len(binary)
    if linear <= limit:
        return continuous, binary, linear, "linear"
    return continuous, binary, max(math.floor(limit) - 1, 0) + 1, "pc"


def _flags(x: Any, indicator: Sequence[bool]) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(x, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    flags = np.asarray(list(indicator), dtype=bool).reshape(-1)
    if flags.size != matrix.shape[1]:
        raise ValueError(f"indicator has {flags.size} flags for {matrix.shape[1]} columns")
    return matrix, flags


def basis_width(x: Any, indicator: Sequence[bool]) -> int:
    """The columns of :func:`coverage_basis` at ``x``, before collinear ones are dropped.

    Nothing is fitted or built: the form follows from the column counts alone.

    Parameters
    ----------
    x : array_like
        ``(n, p)`` the regressor set.
    indicator : sequence of bool
        ``p`` flags, true for a binary or one-hot column.

    Returns
    -------
    int
        ``c``, an upper bound of the kept columns.
    """
    return basis_form(x, indicator)[0]


def basis_form(x: Any, indicator: Sequence[bool]) -> tuple[int, str]:
    """:func:`basis_width` and the form :func:`coverage_basis` takes at ``x``.

    Parameters
    ----------
    x : array_like
        ``(n, p)`` the regressor set.
    indicator : sequence of bool
        ``p`` flags, true for a binary or one-hot column.

    Returns
    -------
    tuple of (int, str)
        ``c`` and ``"spline"``, ``"linear"`` or ``"pc"``.
    """
    matrix, flags = _flags(x, indicator)
    _, _, columns, kind = _basis_form(matrix, flags)
    return columns, kind


def coverage_basis(x: Any, indicator: Sequence[bool]) -> _Basis:
    """The default basis ``B(x)`` of the coverage regressions, with its fallbacks.

    An intercept, a cubic B-spline of each continuous column with 4 degrees of freedom
    (``SplineTransformer(n_knots=3, degree=3)`` without its constant column), and each indicator
    column as it is. With more than ``n / 20`` columns it falls back to the intercept and the
    standardized linear terms, and above ``n / 20`` again to the intercept and the leading
    ``floor(n / 20) - 1`` principal components. The transformers and loadings are fitted on all
    rows; the design itself is not built here.

    Parameters
    ----------
    x : array_like
        ``(n, p)`` the regressor set.
    indicator : sequence of bool
        ``p`` flags, true for a binary or one-hot column.

    Returns
    -------
    _Basis
        The form's name, the row map that builds the design and its column count.
    """
    from sklearn.preprocessing import SplineTransformer

    matrix, flags = _flags(x, indicator)
    continuous, binary, columns, kind = _basis_form(matrix, flags)
    if kind == "spline":
        splines = []
        for j in continuous:
            transformer = SplineTransformer(n_knots=3, degree=3, include_bias=False)
            transformer.fit(matrix[:, [j]])
            splines.append((j, transformer))

        def spline_design(rows: np.ndarray) -> np.ndarray:
            out = np.empty((rows.shape[0], columns))
            out[:, 0] = 1.0
            at = 1
            for j, transformer in splines:
                out[:, at : at + 4] = transformer.transform(rows[:, [j]])
                at += 4
            for j in binary:
                out[:, at] = rows[:, j]
                at += 1
            return out

        return _Basis("additive cubic splines", spline_design, columns)
    centre = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    used = continuous + binary

    if kind == "linear":

        def linear_design(rows: np.ndarray) -> np.ndarray:
            return np.column_stack(
                [np.ones(rows.shape[0]), (rows[:, used] - centre[used]) / scale[used]]
            )

        return _Basis(
            "linear terms (the spline basis needs n/20 rows per column)", linear_design, columns
        )
    keep = columns - 1
    standardized = (matrix[:, used] - centre[used]) / scale[used]
    _, _, vt = np.linalg.svd(standardized - standardized.mean(axis=0), full_matrices=False)
    loadings = vt[:keep].T
    del standardized

    def pc_design(rows: np.ndarray) -> np.ndarray:
        scores = ((rows[:, used] - centre[used]) / scale[used]) @ loadings
        return np.column_stack([np.ones(rows.shape[0]), scores])

    return _Basis(
        f"the leading {keep} principal components (the linear basis needs n/20 rows per column)",
        pc_design,
        columns,
    )


#: Rows per block of the basis and its QR: ``max(4 c, BLOCK_ROWS)``.
BLOCK_ROWS: Final = 8192


def block_bounds(rows: int, columns: int) -> tuple[tuple[int, int], ...]:
    """The row blocks of :func:`projection`: ``b = max(4 c, 8192)`` rows, a short tail merged.

    A last block with fewer than ``c`` rows joins the block before it, so every block of a
    multi-block split has at least ``c`` rows.

    Parameters
    ----------
    rows : int
        ``n``.
    columns : int
        ``c``.

    Returns
    -------
    tuple of (int, int)
        ``(start, stop)`` of each block, in row order.
    """
    size = max(4 * columns, BLOCK_ROWS)
    starts = list(range(0, rows, size)) or [0]
    bounds = [[start, min(start + size, rows)] for start in starts]
    if len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] < columns:
        tail = bounds.pop()
        bounds[-1][1] = tail[1]
    return tuple((a, b) for a, b in bounds)


@dataclass(frozen=True)
class Projection:
    """The projection on a basis's column space, collinear columns dropped (X142 part 1).

    ``B = Q R`` by a blocked Householder TSQR: ``q`` stacks each row block's orthonormal factor
    ``Q_i``, and ``B``'s orthonormal factor is ``blockdiag(Q_i) Q_2`` without being formed. With
    ``R = U diag(s) V^T``, the directions kept are those with ``s > s_max max(n, c) eps``, the
    rule of a thin SVD of ``B``; ``weights[i] = Q_2,i U_keep``. The kept coefficients of ``E``
    are ``z = sum_i weights[i]^T Q_i^T E_i``, so ``||z||^2`` is the squared norm of ``E``'s
    projection and ``Q U_keep z`` the projection itself.

    The kept columns of ``Q U_keep`` are orthonormal, so the squared distance from the
    projection of a column ``e`` to a constant ``alpha`` needs no pass over the rows:
    ``||Q U_keep z - alpha 1||^2 = ||z - alpha w||^2 + alpha^2 r``, with ``w = U_keep^T Q^T 1``
    (``ones``) and ``r = ||1 - Q U_keep w||^2`` (``residual``, zero when the basis holds the
    constant), the two orthogonal parts (X142 part G2).

    Parameters
    ----------
    q : ndarray
        ``(n, r)`` the stacked block factors.
    bounds : tuple of (int, int)
        The row blocks.
    weights : tuple of ndarray
        ``(r_i, kept)`` per block.
    singular : ndarray
        ``(kept,)`` the kept singular values.
    vt : ndarray
        ``(kept, c)`` the kept right singular vectors.
    ones : ndarray
        ``(kept,)`` the coefficients ``w`` of the constant column.
    residual : float
        ``r``, the squared norm of the constant column's residual off the projection.
    """

    q: np.ndarray
    bounds: tuple[tuple[int, int], ...]
    weights: tuple[np.ndarray, ...]
    singular: np.ndarray
    vt: np.ndarray
    ones: np.ndarray
    residual: float

    @property
    def columns(self) -> int:
        """The kept directions."""
        return int(self.singular.size)

    def block_coefficients(self, block: int, values: np.ndarray) -> np.ndarray:
        """``weights[i]^T Q_i^T E_i`` of one block's ``(m_i, m)`` values."""
        start, stop = self.bounds[block]
        return self.weights[block].T @ (self.q[start:stop].T @ values)

    def coefficients(self, values: np.ndarray) -> np.ndarray:
        """``z = U_keep^T Q^T E`` of ``(n, m)`` values."""
        total = np.zeros((self.columns, values.shape[1]))
        for block, (start, stop) in enumerate(self.bounds):
            total += self.block_coefficients(block, values[start:stop])
        return total

    def block_fitted(self, block: int, coefficients: np.ndarray) -> np.ndarray:
        """``(Q U_keep z)`` on one block's rows."""
        start, stop = self.bounds[block]
        return self.q[start:stop] @ (self.weights[block] @ coefficients)

    def distance_to_levels(self, coefficients: np.ndarray, levels: np.ndarray) -> float:
        """``sum_k ||Q U_keep z_k - alpha_k 1||^2`` from ``z`` alone (the class's identity).

        Parameters
        ----------
        coefficients : ndarray
            ``(kept, m)`` the coefficients ``z`` of ``m`` columns.
        levels : ndarray
            ``(m,)`` the constants ``alpha_k``.

        Returns
        -------
        float
            The summed squared distances.
        """
        off = coefficients - self.ones[:, None] * levels[None, :]
        return float(np.sum(off**2) + self.residual * np.sum(levels**2))

    def solve(self, coefficients: np.ndarray) -> np.ndarray:
        """``B^+ E = V_keep diag(1 / s_keep) z``, the minimum-norm least-squares coefficients."""
        return self.vt.T @ (coefficients / self.singular[:, None])


def projection(rows: int, columns: int, build: Callable[[int, int], np.ndarray]) -> Projection:
    """The :class:`Projection` of a design built block by block.

    Parameters
    ----------
    rows : int
        ``n``.
    columns : int
        ``c``.
    build : callable
        ``(start, stop) -> (stop - start, c)`` the design's rows.

    Returns
    -------
    Projection
        The blocked factor, the kept directions and their singular values.
    """
    bounds = block_bounds(rows, columns)
    q = np.empty((rows, min(rows, columns)))
    heights = [min(stop - start, columns) for start, stop in bounds]
    # Each block's triangular factor goes straight into one stacked array: no list of copies.
    stacked = np.empty((sum(heights), columns))
    at = 0
    for (start, stop), height in zip(bounds, heights, strict=True):
        block = np.asarray(build(start, stop), dtype=float)
        if block.ndim == 1:
            block = block.reshape(-1, 1)
        if block.shape != (stop - start, columns):
            raise ValueError(
                f"the basis gave {block.shape[1]} columns on rows {start}:{stop}, not {columns}"
            )
        if stop > start:
            factor, upper = np.linalg.qr(block)
            q[start:stop] = factor
            stacked[at : at + height] = upper
            at += height
        del block
    if at == 0:
        # No rows or no columns: nothing is projected, and the constant's residual is all of it.
        return Projection(
            q,
            bounds,
            tuple(np.zeros((0, 0)) for _ in bounds),
            np.zeros(0),
            np.zeros((0, columns)),
            np.zeros(0),
            float(rows),
        )
    offsets = np.cumsum([0, *heights])
    if len(bounds) == 1:
        upper = stacked
        merge = [np.eye(heights[0])]
    else:
        factor, upper = np.linalg.qr(stacked)
        del stacked
        merge = [factor[offsets[i] : offsets[i + 1]] for i in range(len(bounds))]
    u, s, vt = np.linalg.svd(upper, full_matrices=False)
    keep = s > s.max() * max(rows, columns) * np.finfo(float).eps if s.size else s > 0
    u_keep = u[:, keep]
    weights = tuple(part @ u_keep for part in merge)
    del merge
    ones = np.zeros(u_keep.shape[1])
    for (start, stop), weight in zip(bounds, weights, strict=True):
        ones += weight.T @ q[start:stop].sum(axis=0)
    # The residual is summed directly, not read as n - ||w||^2, which cancels at large n.
    residual = 0.0
    for (start, stop), weight in zip(bounds, weights, strict=True):
        residual += float(np.sum((1.0 - q[start:stop] @ (weight @ ones)) ** 2))
    return Projection(q, bounds, weights, s[keep], vt[keep], ones, residual)


def _design_projection(
    matrix: np.ndarray,
    indicator: Sequence[bool],
    basis: Callable[[np.ndarray], np.ndarray] | None,
    user: str,
) -> tuple[Projection, str, Callable[[np.ndarray], np.ndarray]]:
    """The projection of the default basis, built in row blocks, or of a user basis."""
    n = matrix.shape[0]
    if basis is None:
        built = coverage_basis(matrix, indicator)
        return (
            projection(n, built.columns, lambda a, b: built.transform(matrix[a:b])),
            built.form,
            built.transform,
        )
    design = np.asarray(basis(matrix), dtype=float)
    if design.ndim == 1:
        design = design.reshape(-1, 1)
    if design.shape[0] != n:
        raise ValueError(f"the basis gave {design.shape[0]} rows for {n}")
    return projection(n, design.shape[1], lambda a, b: design[a:b]), user, basis


# ------------------------------------------------------------------ the coverage test


def tie_broken_pvalue(observed: float, null: Any, uniform: float) -> float:
    """``(1 + #{S* > S} + V #{S* = S}) / (M + 1)``, ties read to a relative 1e-10.

    Parameters
    ----------
    observed : float
        The statistic.
    null : array_like
        ``(M,)`` null draws of it.
    uniform : float
        ``V``, a uniform draw of the check.

    Returns
    -------
    float
        The p-value.
    """
    draws = np.asarray(null, dtype=float).reshape(-1)
    tie = np.isclose(draws, observed, rtol=1e-10, atol=1e-300)
    above = (draws > observed) & ~tie
    return float((1.0 + above.sum() + uniform * tie.sum()) / (draws.size + 1.0))


@dataclass(frozen=True)
class CoverageTest:
    """The global and local coverage tests of one density.

    Parameters
    ----------
    statistic : float
        The global ``S``.
    pvalue : float
        Its tie-broken Monte Carlo p-value.
    rows : int
        The rows tested.
    basis : str
        The basis form.
    columns : int
        The basis's columns after collinear ones were dropped.
    local : tuple of tuple of float
        ``(T(x0), Bonferroni-adjusted p-value)`` per evaluation point.
    histogram : tuple of int
        The PIT counts in :data:`PIT_BINS` equal bins.
    """

    statistic: float
    pvalue: float
    rows: int
    basis: str
    columns: int
    local: tuple[tuple[float, float], ...] = ()
    histogram: tuple[int, ...] = ()

    @property
    def rejected(self) -> bool:
        """Whether the global test rejects at :data:`COVERAGE_LEVEL`."""
        return bool(self.pvalue <= COVERAGE_LEVEL)


#: The relative tolerance within which :func:`default_points` counts two loadings, or two rows'
#: distances to a percentile, as tied: rounding alone decides closer than this.
POINT_TIE_TOLERANCE: Final = 1e-9


def _principal_score(matrix: np.ndarray) -> np.ndarray | None:
    """Each row's score on the first principal component of the standardized columns.

    The component is the leading eigenvector of the standardized columns' ``p x p`` Gram,
    accumulated over row blocks of :data:`BLOCK_ROWS`, and the scores are computed block by
    block, so no standardized copy of ``matrix`` is held (X142 part G1). The loading largest
    in absolute value is positive; loadings within :data:`POINT_TIE_TOLERANCE` times the
    largest absolute loading count as tied, and the earliest such column decides.

    Parameters
    ----------
    matrix : ndarray
        ``(n, p)`` finite floats, ``n >= 1``.

    Returns
    -------
    ndarray or None
        ``(n,)`` scores, or ``None`` when every column is constant.
    """
    n, p = matrix.shape
    centre = matrix.mean(axis=0)
    squares = np.zeros(p)
    bounds = [(start, min(start + BLOCK_ROWS, n)) for start in range(0, n, BLOCK_ROWS)]
    for start, stop in bounds:
        block = matrix[start:stop]
        squares += np.sum((block - centre) ** 2, axis=0)
    sd = np.sqrt(squares / n)
    varies = sd > 0
    if not np.any(varies):
        return None
    scale = np.where(varies, sd, 1.0)
    keep = (lambda block: block) if np.all(varies) else (lambda block: block[:, varies])
    centre, scale = centre[varies], scale[varies]
    gram = np.zeros((centre.size, centre.size))
    for start, stop in bounds:
        block = (keep(matrix[start:stop]) - centre) / scale
        gram += block.T @ block
    _, vectors = np.linalg.eigh(gram)
    loading = vectors[:, -1]
    size = np.abs(loading)
    lead = int(np.flatnonzero(size >= size.max() * (1.0 - POINT_TIE_TOLERANCE))[0])
    if loading[lead] < 0:
        loading = -loading
    score = np.empty(n)
    for start, stop in bounds:
        score[start:stop] = ((keep(matrix[start:stop]) - centre) / scale) @ loading
    return score


def default_points(x: Any) -> np.ndarray:
    """The rows nearest the 10th, 50th and 90th percentiles of the first principal component.

    The scores come from :func:`_principal_score`, whose sign rule makes the loading largest in
    absolute value positive, so the 10th-percentile point is the end where that column is low.
    For each percentile, the rows whose distance to it is within :data:`POINT_TIE_TOLERANCE`
    times the largest absolute score of the smallest distance are tied, and the lowest row
    index wins. Constant columns are left out of the component.

    Parameters
    ----------
    x : array_like
        ``(n, p)`` the regressor set, finite.

    Returns
    -------
    ndarray
        ``(3, p)`` rows of ``x``, repeated when ``n < 3``; the first ``min(n, 3)`` rows
        when ``n = 0`` or every column is constant.

    Raises
    ------
    ValueError
        If ``x`` holds a NaN or an infinite value.
    """
    matrix = np.asarray(x, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("default_points needs finite regressors; x holds a NaN or an infinity.")
    if matrix.shape[0] == 0:
        return matrix[:3]
    score = _principal_score(matrix)
    if score is None:
        return matrix[:3]
    tolerance = POINT_TIE_TOLERANCE * float(np.abs(score).max())
    picks = []
    for q in (0.1, 0.5, 0.9):
        distance = np.abs(score - np.quantile(score, q))
        picks.append(int(np.flatnonzero(distance <= distance.min() + tolerance)[0]))
    return matrix[picks]


def coverage_test(
    u: Any,
    x: Any,
    indicator: Sequence[bool],
    rng: np.random.Generator,
    *,
    points: Any = None,
    basis: Callable[[np.ndarray], np.ndarray] | None = None,
    draws: int = COVERAGE_NULL_DRAWS,
    sequential: bool = False,
) -> CoverageTest:
    """The global (Zhao et al. Alg. 3) and local (Alg. 1) coverage tests of one PIT vector.

    Parameters
    ----------
    u : array_like
        ``(n,)`` PIT values.
    x : array_like
        ``(n, p)`` the regressor set.
    indicator : sequence of bool
        Which columns of ``x`` are indicators.
    rng : numpy.random.Generator
        The null draws and the tie break.
    points : array_like or None
        ``(k, p)`` local evaluation points, or ``None`` for :func:`default_points`.
    basis : callable or None
        A user basis ``x -> B(x)`` in place of :func:`coverage_basis`. It must depend on ``x``
        alone and be fixed before the PITs are seen, or the null is no longer exact.
    draws : int
        Null draws ``M``.
    sequential : bool
        Stop the global test at :data:`HISTORY_STOP_EXCEEDANCES` strict exceedances (the
        sequential rule of the history test, X130 Part C plan sec. 2.5); its flags are then the
        fixed-``M`` test's at the Bonferroni threshold of a family whose ``M`` follows
        :func:`family_draws`. The local tests read the null draws drawn.

    Returns
    -------
    CoverageTest
        The statistics, p-values and the PIT histogram.
    """
    values = np.asarray(u, dtype=float).reshape(-1)
    matrix = np.asarray(x, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    projected, form, transform = _design_projection(
        matrix, indicator, basis, "user basis (coverage_basis=)"
    )
    at = default_points(matrix) if points is None else np.asarray(points, dtype=float)
    local_design = np.asarray(transform(np.atleast_2d(at)), dtype=float)
    if local_design.ndim == 1:
        local_design = local_design.reshape(-1, 1)
    alphas = np.asarray(ALPHAS)
    total = max(values.size * alphas.size, 1)

    def statistics(sample: np.ndarray) -> tuple[float, np.ndarray]:
        below = (sample[:, None] < alphas[None, :]).astype(float)
        z = projected.coefficients(below)
        squared = projected.distance_to_levels(z, alphas)
        local = np.mean((local_design @ projected.solve(z) - alphas) ** 2, axis=1)
        return squared / total, local

    observed, local = statistics(values)
    null_global = np.empty(draws)
    null_local = np.empty((draws, local.size))
    strict = 0
    drawn = draws
    for b in range(draws):
        null_global[b], null_local[b] = statistics(rng.random(values.size))
        if (
            sequential
            and null_global[b] > observed
            and not np.isclose(null_global[b], observed, rtol=1e-10, atol=1e-300)
        ):
            strict += 1
            if strict >= HISTORY_STOP_EXCEEDANCES and b + 1 < draws:
                drawn = b + 1
                break
    null_global, null_local = null_global[:drawn], null_local[:drawn]
    tie = float(rng.random())
    if drawn < draws:
        pvalue = sequential_pvalue(observed, null_global, tie, draws=draws).pvalue
    else:
        pvalue = tie_broken_pvalue(observed, null_global, tie)
    adjusted = tuple(
        (
            float(local[j]),
            min(1.0, local.size * tie_broken_pvalue(local[j], null_local[:, j], tie)),
        )
        for j in range(local.size)
    )
    counts, _ = np.histogram(np.clip(values, 0.0, 1.0), bins=PIT_BINS, range=(0.0, 1.0))
    return CoverageTest(
        statistic=observed,
        pvalue=pvalue,
        rows=int(values.size),
        basis=form,
        columns=projected.columns,
        local=adjusted,
        histogram=tuple(int(c) for c in counts),
    )


# ------------------------------------------------------------------ the balance check


@dataclass(frozen=True)
class BalanceColumns:
    """The default balance functions evaluated on both sides of the identity.

    Parameters
    ----------
    names : tuple of str
        One name per function.
    left : ndarray
        ``(n, m)`` the functions at the observed treatment.
    right : ndarray
        ``(n, m)`` the functions at the treatment the policy component assigns.
    """

    names: tuple[str, ...]
    left: np.ndarray
    right: np.ndarray


def _tanh_scaled(values: np.ndarray, centre: float, scale: float) -> np.ndarray:
    return np.tanh((values - centre) / scale) if scale > 0 else np.zeros_like(values)


def balance_columns(
    doses: Mapping[str, tuple[np.ndarray, np.ndarray]],
    covariates: np.ndarray,
    covariate_names: Sequence[str],
    indicator: Sequence[bool],
    components: Mapping[str, tuple[np.ndarray, np.ndarray, bool]] | None = None,
) -> BalanceColumns:
    """The bounded default functions ``H = {1, t(A), t(A)^2, X_j, t(A) X_j}`` on both sides.

    ``t = tanh`` of a column standardized by the observed values' mean and SD; an indicator
    column is centred by its observed mean. ``X`` is the covariates plus, on a vector, every
    treatment component other than the dose a block is built on, read on the right side at the
    value the policy component assigns. With more than :data:`BALANCE_MAX_COLUMNS` columns in
    ``X``, ``X_j`` runs over ``t`` of its leading principal components.

    Parameters
    ----------
    doses : mapping of str to tuple of ndarray
        Each continuous dose component's ``(observed, assigned)`` values.
    covariates : ndarray
        ``(n, p)`` the adjustment set, categorical columns one-hot.
    covariate_names : sequence of str
        ``p`` column names.
    indicator : sequence of bool
        ``p`` flags, true for an indicator column.
    components : mapping or None
        The treatment's categorical indicator columns, by name, as ``(observed, assigned,
        True)``; a continuous dose's own entry of ``doses`` enters the other doses' blocks.

    Returns
    -------
    BalanceColumns
        The functions on both sides.
    """
    w = np.asarray(covariates, dtype=float)
    n = w.shape[0]
    flags = list(indicator)
    shared_names: list[str] = []
    shared: list[np.ndarray] = []
    for j, name in enumerate(covariate_names):
        column = w[:, j]
        if np.unique(column).size < 2:
            continue
        shared_names.append(name)
        shared.append(
            column - column.mean()
            if flags[j]
            else _tanh_scaled(column, column.mean(), column.std())
        )
    treatment_cols: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, (observed, assigned, _) in (components or {}).items():
        observed = np.asarray(observed, dtype=float)
        assigned = np.asarray(assigned, dtype=float)
        centre = float(observed.mean())
        treatment_cols[name] = (observed - centre, assigned - centre)
    dose_t: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, (observed, assigned) in doses.items():
        observed = np.asarray(observed, dtype=float)
        assigned = np.asarray(assigned, dtype=float)
        centre, scale = float(observed.mean()), float(observed.std())
        dose_t[name] = (
            _tanh_scaled(observed, centre, scale),
            _tanh_scaled(assigned, centre, scale),
        )

    columns: dict[str, tuple[np.ndarray, np.ndarray]] = {"1": (np.ones(n), np.ones(n))}
    for dose, (t_left, t_right) in dose_t.items():
        x_names = list(shared_names) + list(treatment_cols)
        x_left = [*shared, *(left for left, _ in treatment_cols.values())]
        x_right = [*shared, *(right for _, right in treatment_cols.values())]
        for other, (o_left, o_right) in dose_t.items():
            if other != dose:
                x_names.append(f"t({other})")
                x_left.append(o_left)
                x_right.append(o_right)
        if len(x_names) > BALANCE_MAX_COLUMNS:
            left_matrix = np.column_stack(x_left)
            right_matrix = np.column_stack(x_right)
            pc_centre = left_matrix.mean(axis=0)
            _, _, vt = np.linalg.svd(left_matrix - pc_centre, full_matrices=False)
            loadings = vt[:BALANCE_MAX_COLUMNS].T
            scores_left = (left_matrix - pc_centre) @ loadings
            scores_right = (right_matrix - pc_centre) @ loadings
            sd = scores_left.std(axis=0)
            x_names = [f"t(PC{k + 1})" for k in range(loadings.shape[1])]
            x_left = [_tanh_scaled(scores_left[:, k], 0.0, sd[k]) for k in range(loadings.shape[1])]
            x_right = [
                _tanh_scaled(scores_right[:, k], 0.0, sd[k]) for k in range(loadings.shape[1])
            ]
        columns.setdefault(f"t({dose})", (t_left, t_right))
        columns.setdefault(f"t({dose})^2", (t_left**2, t_right**2))
        for name, left, right in zip(x_names, x_left, x_right, strict=True):
            columns.setdefault(name, (left, right))
            if f"{name}*t({dose})" in columns:
                # t(A1) * t(A2) is one moment, read once whichever dose lists it first.
                continue
            columns.setdefault(f"t({dose})*{name}", (t_left * left, t_right * right))
    names = tuple(columns)
    return BalanceColumns(
        names=names,
        left=np.column_stack([columns[name][0] for name in names]),
        right=np.column_stack([columns[name][1] for name in names]),
    )


def hill_tail_index(values: Any) -> float | None:
    """The Hill estimate of the tail index, ``q = ceil(sqrt(k))``, over ``k`` values.

    ``1 / mean_{i <= q} log(r_(i) / r_(q+1))`` on the order statistics ``r_(1) >= r_(2) >=
    ...`` of the positive values. ``None`` when fewer than ``q + 1`` values are positive or a
    tie at ``r_(q+1)`` leaves it undefined.

    Parameters
    ----------
    values : array_like
        ``(k,)`` the ratio over the units it reads.

    Returns
    -------
    float or None
        The estimate.
    """
    r = np.asarray(values, dtype=float).reshape(-1)
    q = math.ceil(math.sqrt(r.size))
    positive = np.sort(r[r > 0])[::-1]
    if positive.size < q + 1:
        return None
    logs = np.log(positive[:q] / positive[q])
    mean = float(logs.mean())
    if not np.isfinite(mean) or mean <= 0.0:
        return None
    return 1.0 / mean


@dataclass(frozen=True)
class BalanceTest:
    """The balance check of every policy component of a fit.

    Parameters
    ----------
    names : tuple of str
        ``component: function`` per moment.
    means : ndarray
        ``(m,)`` mean of each moment.
    std_errors : ndarray
        ``(m,)`` sandwich SE of each mean.
    critical : float
        The Bonferroni critical value on Student's ``t`` with ``k - 1`` degrees of freedom.
    units : int
        ``k``, the rows or clusters the SEs read (the smallest over the components).
    tail_index : dict of str to float or None
        The Hill estimate per component.
    """

    names: tuple[str, ...]
    means: np.ndarray
    std_errors: np.ndarray
    critical: float
    units: int
    tail_index: Mapping[str, float | None] = field(default_factory=dict)

    @property
    def z(self) -> np.ndarray:
        """``(m,)`` the studentized means."""
        se = np.where(self.std_errors > 0, self.std_errors, np.inf)
        return np.asarray(self.means / se)

    @property
    def flagged(self) -> bool:
        """Whether any moment's ``|z|`` exceeds the critical value."""
        return bool(np.abs(self.z).max(initial=0.0) > self.critical)


def moment_means(
    phi: np.ndarray, weights: np.ndarray | None, cluster: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, int]:
    """Weighted means of the moments and their sandwich SEs, over rows or clusters.

    Parameters
    ----------
    phi : ndarray
        ``(n, m)`` moments at the rows read.
    weights : ndarray or None
        ``(n,)`` observation weights.
    cluster : ndarray or None
        ``(n,)`` cluster codes; the SE sums the centred moments within each cluster.

    Returns
    -------
    tuple
        The means, the SEs (with the ``k / (k - 1)`` factor) and ``k``.
    """
    w = np.ones(phi.shape[0]) if weights is None else np.asarray(weights, dtype=float)
    total = float(w.sum())
    means = (w[:, None] * phi).sum(axis=0) / total
    centred = w[:, None] * (phi - means)
    if cluster is None:
        units = centred
    else:
        _, codes = np.unique(np.asarray(cluster), return_inverse=True)
        units = np.zeros((int(codes.max()) + 1, phi.shape[1]))
        np.add.at(units, codes, centred)
    k = int(units.shape[0])
    factor = k / (k - 1) if k > 1 else float("inf")
    se = np.sqrt((units**2).sum(axis=0) * factor) / total
    return means, se, k


def unit_ratio(ratio: np.ndarray, cluster: np.ndarray | None) -> np.ndarray:
    """The ratio per unit the tail index reads: rows, or cluster sums.

    Parameters
    ----------
    ratio : ndarray
        ``(n,)`` the ratio at the rows read.
    cluster : ndarray or None
        ``(n,)`` cluster codes.

    Returns
    -------
    ndarray
        One value per unit.
    """
    if cluster is None:
        return np.asarray(ratio, dtype=float)
    _, codes = np.unique(np.asarray(cluster), return_inverse=True)
    sums = np.zeros(int(codes.max()) + 1)
    np.add.at(sums, codes, np.asarray(ratio, dtype=float))
    return sums


def balance_test(
    components: Sequence[tuple[str, np.ndarray, BalanceColumns, np.ndarray | None]],
    *,
    weights: np.ndarray | None = None,
    cluster: np.ndarray | None = None,
    level: float = BALANCE_LEVEL,
) -> BalanceTest:
    """The Bonferroni-``t`` balance test over every component's moments.

    Parameters
    ----------
    components : sequence of tuple
        ``(name, ratio, columns, rows)`` per policy component: the ``(n,)`` ratio at the
        observed treatment, its :class:`BalanceColumns`, and the ``(n,)`` boolean rows the
        component reads (``None`` for every row).
    weights : ndarray or None
        ``(n,)`` observation weights.
    cluster : ndarray or None
        ``(n,)`` cluster codes.
    level : float
        The family level.

    Returns
    -------
    BalanceTest
        The moments, their SEs, the critical value and the tail indices.
    """
    names: list[str] = []
    means: list[np.ndarray] = []
    ses: list[np.ndarray] = []
    units: list[int] = []
    tails: dict[str, float | None] = {}
    total = 0
    for name, ratio, columns, rows in components:
        r = np.asarray(ratio, dtype=float).reshape(-1)
        keep = np.ones(r.size, dtype=bool) if rows is None else np.asarray(rows, dtype=bool)
        phi = r[keep, None] * columns.left[keep] - columns.right[keep]
        w = None if weights is None else np.asarray(weights, dtype=float)[keep]
        codes = None if cluster is None else np.asarray(cluster)[keep]
        mean, se, k = moment_means(phi, w, codes)
        # A moment the ratio balances exactly, such as the natural course's ratio of one,
        # leaves only the rounding of ``r * left - right``; its mean and SE are then both
        # rounding, and their ratio is no z. Such a moment reads as zero.
        scale = np.sqrt(np.mean((r[keep, None] * columns.left[keep]) ** 2, axis=0)) + np.sqrt(
            np.mean(columns.right[keep] ** 2, axis=0)
        )
        exact = se <= ROUNDING_FLOOR * scale
        mean = np.where(exact, 0.0, mean)
        se = np.where(exact, 0.0, se)
        means.append(mean)
        ses.append(se)
        units.append(k)
        total += phi.shape[1]
        tails[name] = hill_tail_index(unit_ratio(r[keep], codes))
        names.extend(f"{name}: {column}" for column in columns.names)
    k = min(units) if units else 0
    critical = float(student_t.ppf(1.0 - level / 2.0 / max(total, 1), max(k - 1, 1)))
    return BalanceTest(
        names=tuple(names),
        means=np.concatenate(means) if means else np.zeros(0),
        std_errors=np.concatenate(ses) if ses else np.zeros(0),
        critical=critical,
        units=k,
        tail_index=tails,
    )


# ------------------------------------------------------------------ the history test


def family_draws(models: int, level: float = HISTORY_LEVEL) -> int:
    """The redraws ``M`` of ``models`` node models, ``M + 1 = max(200, ceil(20 k / a))``.

    Parameters
    ----------
    models : int
        ``k``, the tested node models (a categorical node counts once).
    level : float
        The family level ``a``.

    Returns
    -------
    int
        ``M``. The smallest Bonferroni-adjusted p-value, ``k / (M + 1)``, is then at most
        ``a / 20``, so the family can flag at any ``k``.
    """
    return max(200, math.ceil(20 * max(models, 1) / level - 1e-9)) - 1


@dataclass(frozen=True)
class SequentialPvalue:
    """A Monte Carlo p-value read at the sequential rule's stopping time.

    Parameters
    ----------
    pvalue : float
        ``(h + E_L) / L`` at a stop, else the fixed-``M`` tie-broken p-value.
    draws : int
        ``L``, the redraws read.
    exceedances : int
        Strict exceedances ``S* > S`` among them.
    ties : int
        Ties ``S* = S`` among them.
    stopped : bool
        Whether the node stopped before ``M``.
    """

    pvalue: float
    draws: int
    exceedances: int
    ties: int
    stopped: bool


def _ties_and_exceedances(observed: float, null: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tie = np.isclose(null, observed, rtol=1e-10, atol=1e-300)
    return (null > observed) & ~tie, tie


def sequential_pvalue(
    observed: float,
    null: Any,
    uniform: float,
    *,
    draws: int,
    stop: int | None = HISTORY_STOP_EXCEEDANCES,
    stop_on_ties: bool = False,
) -> SequentialPvalue:
    """The p-value of a redraw stream, stopped at ``stop`` strict exceedances.

    The stream is read in order. Once ``stop`` redraws strictly exceed ``observed`` after
    ``L`` redraws with ``E_L`` ties, the p-value is ``(stop + E_L) / L``, which counts the ties
    as losses (Fischer and Ramdas, Remark 1). A stream that reaches ``draws`` gets the fixed
    p-value ``(1 + G + V E) / (M + 1)``. ``stop=None`` always reads the fixed p-value.

    Parameters
    ----------
    observed : float
        The statistic.
    null : array_like
        At least ``min(draws, L)`` redraws of it, in draw order.
    uniform : float
        ``V``, the tie break of the fixed p-value.
    draws : int
        ``M``.
    stop : int or None
        ``h``, or ``None`` for the fixed-``M`` test.
    stop_on_ties : bool
        Count ties toward ``h``. Only a deliberate-mutation test sets it: with ties it breaks
        the agreement of the sequential and fixed-``M`` flags.

    Returns
    -------
    SequentialPvalue
        The p-value and its counts.
    """
    stream = np.asarray(null, dtype=float).reshape(-1)[:draws]
    above, tie = _ties_and_exceedances(observed, stream)
    if stop is not None:
        counted = np.cumsum(above | tie) if stop_on_ties else np.cumsum(above)
        reached = np.flatnonzero(counted >= stop)
        if reached.size and reached[0] + 1 < draws:
            length = int(reached[0]) + 1
            ties = int(tie[:length].sum())
            wins = int(above[:length].sum())
            numerator = stop + (0 if stop_on_ties else ties)
            return SequentialPvalue(
                pvalue=float(numerator / length),
                draws=length,
                exceedances=wins,
                ties=ties,
                stopped=True,
            )
    if stream.size < draws:
        raise ValueError(f"the stream holds {stream.size} redraws; the fixed test reads {draws}")
    return SequentialPvalue(
        pvalue=float((1.0 + above.sum() + uniform * tie.sum()) / (draws + 1.0)),
        draws=int(draws),
        exceedances=int(above.sum()),
        ties=int(tie.sum()),
        stopped=False,
    )


@dataclass(frozen=True)
class HistoryTest:
    """The history test of one node mechanism.

    Parameters
    ----------
    statistic : float
        ``S``.
    pvalue : float
        Its p-value: sequential when ``stopped``, else the fixed-``M`` tie-broken one.
    rows : int
        The rows tested.
    basis : str
        The basis form.
    columns : int
        The basis's columns after collinear ones were dropped.
    levels : int
        The residual blocks summed (one at a binary node, ``K - 1`` at a categorical one).
    draws : int
        The redraws read.
    max_draws : int
        ``M``.
    stopped : bool
        Whether the node stopped before ``M`` (its p-value is then a sequential estimate).
    ties : int
        Ties ``S* = S`` among the redraws read.
    null_mean : float
        The mean of the redraws read, so ``statistic / null_mean`` is the reading of 2.4's
        conservative direction.
    """

    statistic: float
    pvalue: float
    rows: int
    basis: str
    columns: int
    levels: int
    draws: int
    max_draws: int
    stopped: bool
    ties: int
    null_mean: float


def _redraw_rows(
    cumulative: np.ndarray, rng: np.random.Generator, count: int, start: int, stop: int
) -> np.ndarray:
    """Rows ``start:stop`` of the redraws; blocks drawn in row order read one stream."""
    return _redraw_labels(cumulative[start:stop], rng, count)


def _redraw_labels(cumulative: np.ndarray, rng: np.random.Generator, count: int) -> np.ndarray:
    """``(n, count)`` level codes drawn row by row from the cumulative probabilities."""
    u = rng.random((cumulative.shape[0], count))
    codes = np.zeros(u.shape, dtype=np.int64)
    for k in range(cumulative.shape[1] - 1):
        codes += u >= cumulative[:, [k]]
    return codes


def history_test(
    labels: Any,
    probabilities: Any,
    x: Any,
    indicator: Sequence[bool],
    rng: np.random.Generator,
    *,
    draws: int,
    basis: Callable[[np.ndarray], np.ndarray] | None = None,
    sequential: bool = True,
    stop: int = HISTORY_STOP_EXCEEDANCES,
    chunk: int = HISTORY_CHUNK,
) -> HistoryTest:
    """The history test of one binary or categorical node mechanism (module docstring).

    Parameters
    ----------
    labels : array_like
        ``(n,)`` the observed level codes ``0, ..., K - 1`` on the rows at risk.
    probabilities : array_like
        ``(n, K)`` the mechanism's probabilities of each level at those rows. The redraws come
        from them, held fixed.
    x : array_like
        ``(n, p)`` the history window.
    indicator : sequence of bool
        Which columns of ``x`` are indicators.
    rng : numpy.random.Generator
        The tie break, then the redraws, in that order, so the fixed-``M`` and sequential tests
        read one stream.
    draws : int
        ``M`` (:func:`family_draws`).
    basis : callable or None
        A basis ``x -> B(x)`` fixed before the residuals are seen, in place of
        :func:`coverage_basis`.
    sequential : bool
        Stop at ``stop`` strict exceedances.
    stop : int
        ``h``.
    chunk : int
        Redraws per projection block.

    Returns
    -------
    HistoryTest
        The statistic, the p-value and its redraw counts.
    """
    codes = np.asarray(labels, dtype=np.int64).reshape(-1)
    p = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
    if p.ndim == 1:
        p = np.column_stack([1.0 - p, p])
    p = p / p.sum(axis=1, keepdims=True)
    matrix = np.asarray(x, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    projected, form, _ = _design_projection(matrix, indicator, basis, "user basis (history_basis=)")
    n, levels = codes.size, p.shape[1]

    def statistic(codes_of: Callable[[int, int], np.ndarray], width: int) -> np.ndarray:
        """``S`` of each of ``width`` columns of level codes, read one row block at a time."""
        sums = np.zeros((max(levels - 1, 0), projected.columns, width))
        for block, (start, stop) in enumerate(projected.bounds):
            sample = codes_of(start, stop)
            for k in range(1, levels):
                residual = (sample == k).astype(float) - p[start:stop, [k]]
                sums[k - 1] += projected.block_coefficients(block, residual)
        return np.sum(sums**2, axis=(0, 1)) / max(n, 1)

    observed = float(statistic(lambda a, b: codes[a:b, None], 1)[0])
    uniform = float(rng.random())
    cumulative = np.cumsum(p, axis=1)
    stream: list[np.ndarray] = []
    strict = 0
    produced = 0
    while produced < draws:
        size = min(chunk, draws - produced)
        block = statistic(functools.partial(_redraw_rows, cumulative, rng, size), size)
        stream.append(block)
        produced += size
        if sequential:
            above, _ = _ties_and_exceedances(observed, block)
            strict += int(above.sum())
            if strict >= stop:
                break
    null = np.concatenate(stream) if stream else np.zeros(0)
    found = sequential_pvalue(
        observed, null, uniform, draws=draws, stop=stop if sequential else None
    )
    read = null[: found.draws]
    return HistoryTest(
        statistic=observed,
        pvalue=found.pvalue,
        rows=int(n),
        basis=form,
        columns=projected.columns,
        levels=int(levels - 1),
        draws=found.draws,
        max_draws=int(draws),
        stopped=found.stopped,
        ties=found.ties,
        null_mean=float(read.mean()) if read.size else float("nan"),
    )

"""The blocked projection of the density checks' basis (X142 part 1, fix-table 9v).

The history and coverage tests project on their basis through :func:`_density_checks.projection`,
a blocked Householder TSQR of a design built block by block. These tests hold it to:

- the thin SVD of the whole design that it replaced (a reference copy below), to ``rtol 1e-9``
  where the kept directions are well conditioned, on every block layout;
- exact rational references near the rank cut, kept and dropped;
- the minimum-norm solve of the coverage test's local fits, which drops a direction below the
  cut where ``np.linalg.pinv`` (``rcond = 1e-15``) kept it, with a mutation control;
- the redraw stream, which the row-block redraws must read in the order one draw read it;
- the memory the history test holds and the plan reading that builds nothing.
"""

from __future__ import annotations

import tracemalloc
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from cleverly.validation import _density_checks as dc
from cleverly.validation import _learner_longitudinal as ll

EPS = np.finfo(float).eps


def reference_orthonormal(basis: np.ndarray) -> np.ndarray:
    """The code the projection replaced: a thin SVD of the whole design, the same rank cut."""
    u, s, _ = np.linalg.svd(basis, full_matrices=False)
    keep = s > s.max() * max(basis.shape) * EPS if s.size else s > 0
    return u[:, keep]


def _design(kind: str, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "spline":
        x = np.column_stack([rng.normal(size=(n, 4)), rng.integers(0, 2, size=(n, 2))])
        built = dc.coverage_basis(x, [False] * 4 + [True] * 2)
    elif kind == "linear":
        x = rng.normal(size=(n, n // 40))
        built = dc.coverage_basis(x, [False] * x.shape[1])
    else:
        x = rng.normal(size=(n, n // 15))
        built = dc.coverage_basis(x, [False] * x.shape[1])
    expected = {"spline": "additive", "linear": "linear", "pc": "the leading"}[kind]
    assert built.form.startswith(expected), built.form
    return built.transform(x)


def _of(design: np.ndarray) -> dc.Projection:
    return dc.projection(design.shape[0], design.shape[1], lambda a, b: design[a:b])


def _agree(design: np.ndarray, values: np.ndarray, rtol: float) -> dc.Projection:
    projected = _of(design)
    q = reference_orthonormal(design)
    assert projected.columns == q.shape[1]
    z = projected.coefficients(values)
    np.testing.assert_allclose(np.sum(z**2, axis=0), np.sum((q.T @ values) ** 2, axis=0), rtol=rtol)
    fitted = np.vstack([projected.block_fitted(i, z) for i in range(len(projected.bounds))])
    np.testing.assert_allclose(
        fitted, q @ (q.T @ values), rtol=rtol, atol=rtol * np.abs(values).max()
    )
    return projected


# ------------------------------------------------------------------ the blocks


def test_the_blocks_cover_the_rows_and_merge_a_short_tail() -> None:
    assert dc.block_bounds(100, 9) == ((0, 100),)
    assert dc.block_bounds(dc.BLOCK_ROWS + 5, 9) == ((0, dc.BLOCK_ROWS + 5),)
    assert dc.block_bounds(dc.BLOCK_ROWS + 9, 9) == (
        (0, dc.BLOCK_ROWS),
        (dc.BLOCK_ROWS, dc.BLOCK_ROWS + 9),
    )
    wide = dc.block_bounds(10 * 4 * 3000 + 17, 3000)
    assert wide[0] == (0, 12000) and wide[-1][1] == 10 * 12000 + 17 and len(wide) == 10
    for bounds in (wide, dc.block_bounds(30_001, 40)):
        assert all(b - a >= 40 for a, b in bounds)
        assert all(bounds[i][1] == bounds[i + 1][0] for i in range(len(bounds) - 1))


# ------------------------------------------------------------------ against the replaced SVD


@pytest.mark.parametrize(
    ("kind", "n"),
    [
        ("spline", 3000),  # one block
        ("spline", 2 * dc.BLOCK_ROWS + 1234),  # three blocks, the last short of b
        ("spline", dc.BLOCK_ROWS + 10),  # a tail shorter than c, merged
        ("linear", 1200),
        ("pc", 900),
    ],
)
def test_the_projection_equals_the_thin_svd(kind: str, n: int) -> None:
    design = _design(kind, n, seed=n)
    values = np.random.default_rng(1).normal(size=(n, 7))
    projected = _agree(design, values, rtol=1e-9)
    s = projected.singular
    assert s.max() / s.min() <= 1e6


def test_an_exactly_duplicated_column_is_dropped_as_the_svd_drops_it() -> None:
    design = _design("spline", dc.BLOCK_ROWS + 3000, seed=4)
    doubled = np.column_stack([design, design[:, 3]])
    values = np.random.default_rng(2).normal(size=(doubled.shape[0], 3))
    projected = _agree(doubled, values, rtol=1e-9)
    assert projected.columns == design.shape[1]


def test_fewer_rows_than_columns() -> None:
    rng = np.random.default_rng(3)
    design = rng.normal(size=(12, 30))
    projected = _agree(design, rng.normal(size=(12, 2)), rtol=1e-9)
    assert projected.columns == 12 and projected.q.shape == (12, 12)


def test_mutation_skipping_the_merge_of_the_blocks_fails() -> None:
    """With ``Q_2`` left out the blocks' factors are not one orthonormal basis."""
    design = _design("spline", 3 * dc.BLOCK_ROWS, seed=5)
    values = np.random.default_rng(4).normal(size=(design.shape[0], 2))
    projected = _of(design)
    c = design.shape[1]
    mutated = dc.Projection(
        projected.q,
        projected.bounds,
        tuple(np.eye(c) for _ in projected.bounds),
        projected.singular,
        projected.vt,
    )
    q = reference_orthonormal(design)
    want = np.sum((q.T @ values) ** 2, axis=0)
    good = np.sum(projected.coefficients(values) ** 2, axis=0)
    bad = np.sum(mutated.coefficients(values) ** 2, axis=0)
    np.testing.assert_allclose(good, want, rtol=1e-9)
    assert np.all(np.abs(bad - want) > 1e-3 * want)


# ------------------------------------------------------------------ exact references near the cut


def _exact_projection_norm(design: np.ndarray, values: np.ndarray) -> float:
    """``||B (B^T B)^{-1} B^T e||^2`` in rational arithmetic, for a full-rank ``B``."""
    rows, cols = design.shape
    b = [[Fraction(float(design[i, j])) for j in range(cols)] for i in range(rows)]
    e = [Fraction(float(values[i])) for i in range(rows)]
    gram = [[sum(b[i][j] * b[i][k] for i in range(rows)) for k in range(cols)] for j in range(cols)]
    right = [sum(b[i][j] * e[i] for i in range(rows)) for j in range(cols)]
    coefficients = _solve(gram, right)
    return float(sum(coefficients[j] * right[j] for j in range(cols)))


def _solve(matrix: list[list[Fraction]], right: list[Fraction]) -> list[Fraction]:
    size = len(right)
    a = [[*row, right[i]] for i, row in enumerate(matrix)]
    for col in range(size):
        pivot = next(r for r in range(col, size) if a[r][col] != 0)
        a[col], a[pivot] = a[pivot], a[col]
        for r in range(size):
            if r != col and a[r][col] != 0:
                factor = a[r][col] / a[col][col]
                a[r] = [x - factor * y for x, y in zip(a[r], a[col], strict=True)]
    return [a[i][size] / a[i][i] for i in range(size)]


def _dyadic(j: int) -> tuple[np.ndarray, np.ndarray]:
    """50 rows of small integers, and a fifth column equal to the second plus ``2^-j`` times an
    integer vector: every entry exactly representable."""
    rng = np.random.default_rng(11)
    base = rng.integers(-3, 4, size=(50, 4)).astype(float)
    base[:, 0] = 1.0
    nudge = rng.integers(-3, 4, size=50).astype(float)
    design = np.column_stack([base, base[:, 1] + np.ldexp(nudge, -j)])
    assert np.array_equal(design[:, 4] - design[:, 1], np.ldexp(nudge, -j))
    values = rng.integers(-5, 6, size=50).astype(float)
    return design, values


def test_a_near_collinear_column_above_the_cut_is_kept_and_projected_exactly() -> None:
    design, values = _dyadic(30)  # about 1e-9: well above the cut 50 eps s_max
    projected = _of(design)
    assert projected.columns == 5
    kappa = projected.singular.max() / projected.singular.min()
    assert 1e6 < kappa < 1 / (1e3 * 50 * EPS)
    exact = _exact_projection_norm(design, values)
    found = float(np.sum(projected.coefficients(values[:, None]) ** 2))
    assert abs(found - exact) <= 10 * EPS * kappa * exact


def test_a_near_collinear_column_below_the_cut_is_dropped() -> None:
    design, values = _dyadic(50)  # about 1e-15 s_max: below the cut 50 eps s_max
    projected = _of(design)
    assert projected.columns == 4
    exact = _exact_projection_norm(design[:, :4], values)
    found = float(np.sum(projected.coefficients(values[:, None]) ** 2))
    assert found == pytest.approx(exact, rel=1e-9)


# ------------------------------------------------------------------ the local fits' solve


def _one_hot_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A spline basis with an intercept and a full one-hot set: exactly collinear."""
    rng = np.random.default_rng(7)
    n = 400
    level = rng.integers(0, 3, size=n)
    x = np.column_stack([rng.normal(size=(n, 2)), np.eye(3)[level]])
    built = dc.coverage_basis(x, [False, False, True, True, True])
    design = built.transform(x)
    below = (rng.random(n)[:, None] < np.asarray(dc.ALPHAS)[None, :]).astype(float)
    return design, below, built.transform(x[:3])


def _exact_minimum_norm(design: np.ndarray, below: np.ndarray) -> np.ndarray:
    """The minimum-norm least-squares coefficients: the last one-hot column dropped to get a
    full-rank basis of the same span, solved exactly, then made orthogonal to the null vector
    ``(1, 0, ..., 0, -1, -1, -1)``."""
    full = design[:, :-1]
    rows, cols = full.shape
    b = [[Fraction(float(full[i, j])) for j in range(cols)] for i in range(rows)]
    gram = [[sum(b[i][j] * b[i][k] for i in range(rows)) for k in range(cols)] for j in range(cols)]
    null = [Fraction(0)] * design.shape[1]
    null[0] = Fraction(1)
    for j in range(design.shape[1] - 3, design.shape[1]):
        null[j] = Fraction(-1)
    out = np.empty((design.shape[1], below.shape[1]))
    for m in range(below.shape[1]):
        right = [
            sum(b[i][j] * Fraction(float(below[i, m])) for i in range(rows)) for j in range(cols)
        ]
        solution = [*_solve(gram, right), Fraction(0)]
        shift = sum(s * v for s, v in zip(solution, null, strict=True)) / sum(v * v for v in null)
        out[:, m] = [float(s - shift * v) for s, v in zip(solution, null, strict=True)]
    return out


def test_the_local_solve_drops_the_collinear_direction() -> None:
    design, below, local_design = _one_hot_fixture()
    projected = _of(design)
    assert projected.columns == design.shape[1] - 1
    exact = _exact_minimum_norm(design, below)
    found = projected.solve(projected.coefficients(below))
    np.testing.assert_allclose(local_design @ found, local_design @ exact, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(found, exact, rtol=1e-9, atol=1e-9)


def test_mutation_keeping_every_direction_misses_the_local_fit() -> None:
    """What ``np.linalg.pinv`` does when the collinear direction sits above its ``1e-15``."""
    design, below, _ = _one_hot_fixture()
    u, s, vt = np.linalg.svd(design, full_matrices=False)
    assert s.min() > 0
    every = vt.T @ ((u.T @ below) / s[:, None])
    exact = _exact_minimum_norm(design, below)
    assert np.max(np.abs(every - exact)) > 1e-3


# ------------------------------------------------------------------ the redraw stream


@pytest.mark.parametrize("size", [1, 37, dc.BLOCK_ROWS])
def test_row_block_redraws_read_the_stream_one_draw_read(size: int) -> None:
    n = dc.BLOCK_ROWS + 1000
    p = np.random.default_rng(0).dirichlet([1, 1, 1], size=n)
    cumulative = np.cumsum(p, axis=1)
    whole = dc._redraw_labels(cumulative, np.random.default_rng(9), 64)
    rng = np.random.default_rng(9)
    pieces = [dc._redraw_rows(cumulative, rng, 64, a, min(a + size, n)) for a in range(0, n, size)]
    assert np.array_equal(np.vstack(pieces), whole)


def test_mutation_redrawing_the_blocks_out_of_order_changes_the_stream() -> None:
    n = 3000
    cumulative = np.cumsum(np.full((n, 2), 0.5), axis=1)
    whole = dc._redraw_labels(cumulative, np.random.default_rng(9), 16)
    rng = np.random.default_rng(9)
    second = dc._redraw_rows(cumulative, rng, 16, 1500, 3000)
    first = dc._redraw_rows(cumulative, rng, 16, 0, 1500)
    assert not np.array_equal(np.vstack([first, second]), whole)


# ------------------------------------------------------------------ memory and the plan


def _history_inputs(n: int, p: int) -> tuple[Any, ...]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, p))
    probability = 1 / (1 + np.exp(-x[:, 0]))
    labels = (rng.random(n) < probability).astype(np.int64)
    return labels, probability, x, [False] * p


def test_the_history_test_holds_its_factor_and_little_else() -> None:
    """At 40,000 rows and 201 basis columns (a 64 MB design), the test's traced peak stays under
    four designs: the factor ``Q`` and row blocks. The SVD route held about eight."""
    labels, probability, x, flags = _history_inputs(40_000, 50)
    design_bytes = 40_000 * 201 * 8
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        test = dc.history_test(
            labels, probability, x, flags, np.random.default_rng(1), draws=300, sequential=False
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert test.columns == 201 and test.draws == 300
    assert peak < 4 * design_bytes, peak / design_bytes


def test_the_plan_reads_the_width_without_building_the_basis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def built(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the plan built a basis")

    monkeypatch.setattr(dc, "coverage_basis", built)
    monkeypatch.setattr(dc, "projection", built)
    x = np.random.default_rng(0).normal(size=(5000, 6))
    width, seconds = ll._basis_width(x, [False] * 6, None)
    assert width == 25 and seconds is None


def test_a_user_basis_is_read_on_every_row() -> None:
    """A basis fitted on its input can change width with the rows; the plan reads all of them."""
    widths: list[int] = []

    def fitted(rows: np.ndarray) -> np.ndarray:
        keep = 2 if rows.shape[0] < 100 else 5
        widths.append(rows.shape[0])
        return np.column_stack([np.ones(rows.shape[0])] + [rows[:, 0] ** k for k in range(1, keep)])

    x = np.random.default_rng(0).normal(size=(800, 3))
    width, seconds = ll._basis_width(x, [False] * 3, fitted)
    assert width == 5 and widths == [800] and seconds is not None and seconds >= 0


def test_the_bound_covers_a_call_run_to_m() -> None:
    labels, probability, x, flags = _history_inputs(20_000, 8)
    import time

    start = time.perf_counter()
    test = dc.history_test(
        labels, probability, x, flags, np.random.default_rng(1), draws=512, sequential=False
    )
    elapsed = time.perf_counter() - start
    bound = ll.history_seconds(20_000, dc.basis_width(x, flags), 512)
    # The rates are measured once on a shared machine; the slack absorbs its noise.
    assert test.draws == 512 and 2 * bound >= elapsed, (bound, elapsed)

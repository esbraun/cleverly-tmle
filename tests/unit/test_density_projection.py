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

import time
import tracemalloc
import weakref
from fractions import Fraction
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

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
        projected.ones,
        projected.residual,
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


def _band_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The dyadic design at ``j = 47``: its smallest singular value lies between ``np.linalg.pinv``'s
    default cut ``1e-15 s_max`` and the rank cut ``max(n, c) eps s_max``. The local points move
    the fifth column off the second, so a fit that keeps the near-null direction shows it."""
    design, _ = _dyadic(47)
    rng = np.random.default_rng(12)
    below = (rng.random(design.shape[0])[:, None] < np.asarray(dc.ALPHAS)[None, :]).astype(float)
    points = design[:3].copy()
    points[:, 4] = points[:, 1] + 1.0
    s = np.linalg.svd(design, compute_uv=False)
    assert 1e-15 < s.min() / s.max() <= max(design.shape) * EPS
    return design, below, points, s


def _exact_collinear_fit(design: np.ndarray, below: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The minimum-norm least-squares fit at the points of the design with its fifth column set
    exactly to its second: solved in rationals without the fifth column, then the second
    column's coefficient split equally between the two (the minimum-norm solution)."""
    full = design[:, :4]
    rows, cols = full.shape
    b = [[Fraction(float(full[i, j])) for j in range(cols)] for i in range(rows)]
    gram = [[sum(b[i][j] * b[i][k] for i in range(rows)) for k in range(cols)] for j in range(cols)]
    out = np.empty((points.shape[0], below.shape[1]))
    for m in range(below.shape[1]):
        right = [
            sum(b[i][j] * Fraction(float(below[i, m])) for i in range(rows)) for j in range(cols)
        ]
        beta = _solve(gram, right)
        coefficients = [beta[0], beta[1] / 2, beta[2], beta[3], beta[1] / 2]
        for r in range(points.shape[0]):
            out[r, m] = float(
                sum(Fraction(float(points[r, j])) * coefficients[j] for j in range(5))
            )
    return out


def test_the_local_solve_drops_a_direction_pinv_keeps() -> None:
    design, below, points, _ = _band_fixture()
    projected = _of(design)
    assert projected.columns == 4
    exact = _exact_collinear_fit(design, below, points)
    found = points @ projected.solve(projected.coefficients(below))
    np.testing.assert_allclose(found, exact, rtol=1e-9, atol=1e-9)


def test_mutation_the_replaced_pinv_operator_misses_the_local_fit() -> None:
    design, below, points, _ = _band_fixture()
    exact = _exact_collinear_fit(design, below, points)
    replaced = points @ (np.linalg.pinv(design) @ below)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(replaced, exact, rtol=1e-9, atol=1e-9)


# ------------------------------------------------------------------ the tests against the old code


def reference_history(
    labels: Any,
    probabilities: Any,
    x: Any,
    indicator: Any,
    rng: Any,
    *,
    draws: int,
    sequential: bool = True,
) -> dc.HistoryTest:
    """The old ``history_test``'s projection on the current basis map: the whole design, its thin
    SVD, whole redraws (the map's values are unchanged: t6f and the dose replay)."""
    codes = np.asarray(labels, dtype=np.int64).reshape(-1)
    p = np.asarray(probabilities, dtype=float)
    if p.ndim == 1:
        p = np.column_stack([1.0 - p, p])
    p = p / p.sum(axis=1, keepdims=True)
    built = dc.coverage_basis(x, indicator)
    q = reference_orthonormal(built.transform(np.asarray(x, dtype=float)))
    n, levels = codes.size, p.shape[1]

    def statistic(sample: np.ndarray) -> np.ndarray:
        total = np.zeros(sample.shape[1])
        for k in range(1, levels):
            residual = (sample == k).astype(float) - p[:, [k]]
            total += np.sum((q.T @ residual) ** 2, axis=0)
        return total / max(n, 1)

    observed = float(statistic(codes[:, None])[0])
    uniform = float(rng.random())
    cumulative = np.cumsum(p, axis=1)
    stream, strict, produced = [], 0, 0
    while produced < draws:
        size = min(dc.HISTORY_CHUNK, draws - produced)
        block = statistic(dc._redraw_labels(cumulative, rng, size))
        stream.append(block)
        produced += size
        if sequential:
            above, _ = dc._ties_and_exceedances(observed, block)
            strict += int(above.sum())
            if strict >= dc.HISTORY_STOP_EXCEEDANCES:
                break
    null = np.concatenate(stream)
    found = dc.sequential_pvalue(
        observed,
        null,
        uniform,
        draws=draws,
        stop=dc.HISTORY_STOP_EXCEEDANCES if sequential else None,
    )
    read = null[: found.draws]
    return dc.HistoryTest(
        statistic=observed,
        pvalue=found.pvalue,
        rows=int(n),
        basis=built.form,
        columns=int(q.shape[1]),
        levels=int(levels - 1),
        draws=found.draws,
        max_draws=int(draws),
        stopped=found.stopped,
        ties=found.ties,
        null_mean=float(read.mean()),
    )


def reference_coverage(u: Any, x: Any, indicator: Any, rng: Any, draws: int) -> dc.CoverageTest:
    """The old ``coverage_test`` (fixed ``M``) on the current basis map: thin SVD and
    ``np.linalg.pinv``."""
    values = np.asarray(u, dtype=float)
    built = dc.coverage_basis(x, indicator)
    design = built.transform(np.asarray(x, dtype=float))
    q, pinv = reference_orthonormal(design), np.linalg.pinv(design)
    local_design = built.transform(dc.default_points(x))
    alphas = np.asarray(dc.ALPHAS)

    def statistics(sample: np.ndarray) -> tuple[float, np.ndarray]:
        below = (sample[:, None] < alphas[None, :]).astype(float)
        fitted = q @ (q.T @ below)
        local = np.mean((local_design @ (pinv @ below) - alphas) ** 2, axis=1)
        return float(np.mean((fitted - alphas) ** 2)), local

    observed, local = statistics(values)
    null_global, null_local = np.empty(draws), np.empty((draws, local.size))
    for b in range(draws):
        null_global[b], null_local[b] = statistics(rng.random(values.size))
    tie = float(rng.random())
    adjusted = tuple(
        (
            float(local[j]),
            min(1.0, local.size * dc.tie_broken_pvalue(local[j], null_local[:, j], tie)),
        )
        for j in range(local.size)
    )
    return dc.CoverageTest(
        statistic=observed,
        pvalue=dc.tie_broken_pvalue(observed, null_global, tie),
        rows=int(values.size),
        basis=built.form,
        columns=int(q.shape[1]),
        local=adjusted,
    )


def _labels(
    n: int, levels: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[bool]]:
    rng = np.random.default_rng(seed)
    x = np.column_stack([rng.normal(size=(n, 4)), rng.integers(0, 2, size=(n, 2))])
    logits = np.column_stack([np.zeros(n)] + [x[:, j] * (0.5 + j) for j in range(levels - 1)])
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    labels = (rng.random(n)[:, None] > np.cumsum(p, axis=1)).sum(axis=1)
    return labels, p, x, [False] * 4 + [True] * 2


@pytest.mark.parametrize("levels", [2, 3])
@pytest.mark.parametrize("sequential", [True, False])
def test_the_history_test_reads_what_the_old_code_read(levels: int, sequential: bool) -> None:
    labels, p, x, flags = _labels(dc.BLOCK_ROWS + 3000, levels, seed=levels)
    new = dc.history_test(
        labels, p, x, flags, np.random.default_rng(5), draws=399, sequential=sequential
    )
    old = reference_history(
        labels, p, x, flags, np.random.default_rng(5), draws=399, sequential=sequential
    )
    assert len(dc.block_bounds(labels.size, new.columns)) == 2
    assert (new.columns, new.draws, new.stopped, new.ties, new.levels) == (
        old.columns,
        old.draws,
        old.stopped,
        old.ties,
        old.levels,
    )
    assert new.pvalue == old.pvalue
    assert new.statistic == pytest.approx(old.statistic, rel=1e-9)
    assert new.null_mean == pytest.approx(old.null_mean, rel=1e-9)


def test_the_coverage_test_reads_what_the_old_code_read() -> None:
    rng = np.random.default_rng(6)
    n = dc.BLOCK_ROWS + 2000
    x = np.column_stack([rng.normal(size=(n, 3)), rng.integers(0, 2, size=(n, 1))])
    u = rng.random(n) ** 1.2
    flags = [False, False, False, True]
    new = dc.coverage_test(u, x, flags, np.random.default_rng(8), draws=40)
    old = reference_coverage(u, x, flags, np.random.default_rng(8), draws=40)
    assert (new.columns, new.pvalue) == (old.columns, old.pvalue)
    assert new.statistic == pytest.approx(old.statistic, rel=1e-9)
    for (stat, pvalue), (old_stat, old_pvalue) in zip(new.local, old.local, strict=True):
        assert stat == pytest.approx(old_stat, rel=1e-9) and pvalue == old_pvalue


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
    width, seconds, form = ll._basis_width(x, [False] * 6, None)
    assert (width, seconds, form) == (25, None, "spline")


def test_a_user_basis_is_read_on_every_row() -> None:
    """A basis fitted on its input can change width with the rows; the plan reads all of them."""
    widths: list[int] = []

    def fitted(rows: np.ndarray) -> np.ndarray:
        keep = 2 if rows.shape[0] < 100 else 5
        widths.append(rows.shape[0])
        return np.column_stack([np.ones(rows.shape[0])] + [rows[:, 0] ** k for k in range(1, keep)])

    x = np.random.default_rng(0).normal(size=(800, 3))
    width, seconds, _ = ll._basis_width(x, [False] * 3, fitted)
    assert width == 5 and widths == [800] and seconds is not None and seconds >= 0


@pytest.mark.parametrize(
    ("draw_ticks", "project_ticks", "sequence"),
    [
        (1, 1, "dp" * 8),
        (2, 2, "dp" * 5),  # four reach the window, five meet the minimum
        (1, 4, "dp" * 2 + "d" * 6 + "p" * 2),
        (17, 1, "dp" + "p" * 7),
        (1, 19, "dp" + "d" * 7),
    ],
)
def test_history_rates(
    monkeypatch: pytest.MonkeyPatch, draw_ticks: int, project_ticks: int, sequence: str
) -> None:
    """One tick is 1/32 second. A slow block counts in full even past the ceiling."""
    b, m, c = dc.BLOCK_ROWS, dc.HISTORY_CHUNK, 33
    ticks = 0
    events = []
    samples: list[weakref.ReferenceType[np.ndarray]] = []
    residuals: list[weakref.ReferenceType[np.ndarray]] = []
    standalone: list[np.ndarray] = []

    def draw(
        cumulative: np.ndarray, rng: np.random.Generator, count: int, start: int, stop: int
    ) -> np.ndarray:
        nonlocal ticks
        assert cumulative.shape == (2 * b, 2) and count == m
        block = start // b
        assert (start, stop) == (block * b, (block + 1) * b)
        assert block == len(samples) % 2
        if samples:
            assert (samples[-1]() is not None) == bool(block)
        if residuals:
            assert (residuals[-1]() is not None) == bool(block and len(samples) == len(residuals))
        sample = np.full((b, m), block, dtype=np.int64)
        samples.append(weakref.ref(sample))
        events.append("d")
        ticks += draw_ticks
        return sample

    def project(self: dc.Projection, block: int, values: np.ndarray) -> np.ndarray:
        nonlocal ticks
        assert self.q.shape == (2 * b, c) and self.q.flags.c_contiguous
        assert self.weights[block].shape == (c, c) and np.all(self.weights[block])
        assert values.shape == (b, m)
        if samples[-1]() is not None:
            assert block == len(residuals) % 2
            assert np.all(values == block - 0.5)
            residuals.append(weakref.ref(values))
        else:
            assert block == len(standalone) % 2
            if len(standalone) >= 2:
                assert values is standalone[-2]
            elif standalone:
                assert not np.shares_memory(values, standalone[0])
            standalone.append(values)
        events.append("p")
        ticks += project_ticks
        return np.ones((c, m))

    monkeypatch.setattr(ll, "_RATE", {})
    monkeypatch.setattr(ll, "_time", SimpleNamespace(perf_counter=lambda: ticks / 32))
    monkeypatch.setattr(ll, "_sustained", lambda *args: pytest.fail("isolated probe"))
    monkeypatch.setattr(dc, "_redraw_rows", draw)
    monkeypatch.setattr(dc.Projection, "block_coefficients", project)
    assert ll.redraw_rate() == pytest.approx((b * c + c**2) * m * 32 / project_ticks)
    assert ll.draw_rate() == pytest.approx(b * m * 32 / draw_ticks)
    assert "".join(events) == sequence
    assert all(ref() is None for ref in samples + residuals)
    assert all(isinstance(value, float) for value in ll._RATE.values())


def test_history_cost_scales_with_node_and_redraw_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ll, "qr_rate", lambda: 1e9)
    monkeypatch.setattr(ll, "draw_rate", lambda: 1e6)
    monkeypatch.setattr(ll, "redraw_rate", lambda: 1e8)
    n, c, m, k = dc.BLOCK_ROWS + 100, 11, dc.HISTORY_CHUNK + 1, 3
    factor = (2 * n * c**2 + 14 * c**3) / 1e9
    redraw = k * m * (n / 1e6 + (n * c + 2 * c**2) / 1e8)
    expected = 1.25 * (0.1 + factor + redraw + 2 * 3 * k * 0.001)
    assert ll.history_seconds(n, c, m, k, basis_seconds=0.1) == pytest.approx(expected)


def _bound_and_call(
    monkeypatch: pytest.MonkeyPatch, n: int, p: int, form: str, *, priced: int, run: int
) -> list[tuple[float, float]]:
    """The bound of ``priced`` redraws beside the CPU time of a call that runs ``run`` of them.

    Both sides read the process's CPU time with the BLAS held to one thread. Wall time also counts
    the waits for a core that other test workers hold, and a threaded BLAS multiplies them: its
    threads wait for each other, so on a busy machine one call takes many times its idle wall time,
    and more CPU time too, because waiting threads spin. Neither says whether the bound prices the
    call's work.

    This does not check threaded speed-up or CPU-quota throttling, which only wall time shows.

    Each attempt measures the rates afresh beside its own call, up to the first that covers it.
    """
    labels, probability, x, flags = _history_inputs(n, p)
    width, _, found = ll._basis_width(x, flags, None)
    assert found == form
    monkeypatch.setattr(ll, "_time", SimpleNamespace(perf_counter=time.process_time))
    pairs = []
    with threadpool_limits(limits=1):
        for _ in range(3):
            monkeypatch.setattr(ll, "_RATE", {})
            bound = ll.history_seconds(n, width, priced, form=form, features=p)
            start = time.process_time()
            test = dc.history_test(
                labels, probability, x, flags, np.random.default_rng(1), draws=run, sequential=False
            )
            pairs.append((bound, time.process_time() - start))
            assert test.draws == run
            if bound >= pairs[-1][1]:
                break
    return pairs


@pytest.mark.parametrize(("n", "p", "form"), [(40_000, 10, "spline"), (4000, 1500, "pc")])
def test_the_bound_covers_a_call_run_to_m(
    n: int, p: int, form: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In one-thread CPU time, the bound at the rates measured here covers the call in some attempt."""
    pairs = _bound_and_call(monkeypatch, n, p, form, priced=512, run=512)
    assert any(bound >= elapsed for bound, elapsed in pairs), pairs


def test_a_call_over_the_bound_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """The control: a call of four times the priced redraws, about twice the bound, never passes."""
    pairs = _bound_and_call(monkeypatch, 40_000, 10, "spline", priced=512, run=2048)
    assert all(bound < elapsed for bound, elapsed in pairs), pairs


def test_the_warning_reads_the_whole_call_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every node under the line, their sum over it: one warning, before the first node runs."""
    import warnings

    from cleverly.validation import _learner_families as lf
    from cleverly.validation._density_checks import HistoryTest

    each = 0.4 * ll.HISTORY_WARNING_SECONDS
    monkeypatch.setattr(ll, "history_seconds", lambda *args, **kwargs: each)
    seen: list[int] = []

    def stop(*args: Any, **kwargs: Any) -> HistoryTest:
        seen.append(len(caught))
        raise RuntimeError("the first node ran")

    monkeypatch.setattr(dc, "history_test", stop)
    rng = np.random.default_rng(0)
    rows = np.ones(300, dtype=bool)
    models = [
        ll.NodeModel(
            f"A{t}",
            "treatment",
            t,
            rows,
            labels=rng.integers(0, 2, size=300),
            probabilities=np.full((300, 2), 0.5),
            x=rng.normal(size=(300, 2)),
        )
        for t in (1, 2, 3)
    ]
    with warnings.catch_warnings(record=True) as caught, pytest.raises(RuntimeError):
        warnings.simplefilter("always")
        lf.run_history(
            models,
            cluster=None,
            seed=0,
            plan_only=False,
            basis=None,
            measured="m",
            would_show="w",
            cannot_show="c",
        )
    history = [w for w in caught if "history test may take about" in str(w.message)]
    assert len(history) == 1 and seen == [len(caught)]

"""The coverage test's global statistic read from the coefficients alone (X142 part G2).

``Projection.distance_to_levels`` replaces a second pass over ``Q`` per null draw: the summed
squared distance from the projected indicators to their levels follows from ``z``, the constant
column's coefficients ``w`` and its residual ``r``.  The pass it replaced is kept here as the
reference, and the whole test is compared with it, statistic and p-values.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from cleverly.validation import _density_checks as dc

ALPHAS = np.asarray(dc.ALPHAS)


def _by_rows(projected: dc.Projection, z: np.ndarray, levels: np.ndarray) -> float:
    """The pass over the rows that part G2 removed."""
    total = 0.0
    for block in range(len(projected.bounds)):
        total += float(np.sum((projected.block_fitted(block, z) - levels) ** 2))
    return total


def _projection(design: np.ndarray) -> dc.Projection:
    return dc.projection(design.shape[0], design.shape[1], lambda a, b: design[a:b])


def _below(n: int, seed: int) -> np.ndarray:
    u = np.random.default_rng(seed).random(n)
    return (u[:, None] < ALPHAS[None, :]).astype(float)


def _x(n: int, p: int, seed: int) -> tuple[np.ndarray, list[bool]]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    flags = [False] * p
    if p > 1:
        x[:, -1] = rng.integers(0, 2, size=n)
        flags[-1] = True
    return x, flags


#: (n, p): every default basis kind (spline when 4p + 1 <= n / 20, else linear, else the
#: principal components) and one and several row blocks.
SHAPES = [(50, 1), (50, 3), (2_000, 1), (2_000, 3), (2_000, 30), (20_000, 3), (20_000, 30)]


@pytest.mark.parametrize(("n", "p"), SHAPES)
def test_the_closed_form_equals_the_pass_over_the_rows(n: int, p: int) -> None:
    x, flags = _x(n, p, seed=n + p)
    built = dc.coverage_basis(x, flags)
    projected = _projection(built.transform(x))
    z = projected.coefficients(_below(n, seed=p))
    assert projected.distance_to_levels(z, ALPHAS) == pytest.approx(
        _by_rows(projected, z, ALPHAS), rel=1e-10
    )


def _user_bases() -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    return {
        # A duplicated column: the projection drops one direction.
        "duplicated": lambda x: np.column_stack([np.ones(len(x)), x[:, 0], x[:, 0], x[:, 1]]),
        # No constant column: the residual r is nonzero.
        "no_intercept": lambda x: np.column_stack([x[:, 0], x[:, 1] ** 2]),
    }


@pytest.mark.parametrize("name", ["duplicated", "no_intercept"])
@pytest.mark.parametrize("n", [500, dc.BLOCK_ROWS + 1_000])
def test_a_rank_deficient_or_constant_free_basis_keeps_the_identity(name: str, n: int) -> None:
    x, _ = _x(n, 3, seed=7)
    design = _user_bases()[name](x)
    projected = _projection(design)
    z = projected.coefficients(_below(n, seed=8))
    if name == "duplicated":
        assert projected.columns == design.shape[1] - 1
    else:
        assert projected.residual > 0.1 * n
    assert projected.distance_to_levels(z, ALPHAS) == pytest.approx(
        _by_rows(projected, z, ALPHAS), rel=1e-10
    )


def test_mutation_dropping_either_part_of_the_identity_fails() -> None:
    """On a basis with no constant column both the cross term and ``r`` carry weight."""
    n = 2_000
    x, _ = _x(n, 3, seed=9)
    projected = _projection(_user_bases()["no_intercept"](x))
    z = projected.coefficients(_below(n, seed=10))
    want = _by_rows(projected, z, ALPHAS)
    no_cross = float(np.sum(z**2) + projected.residual * np.sum(ALPHAS**2))
    off = z - projected.ones[:, None] * ALPHAS[None, :]
    no_residual = float(np.sum(off**2))
    assert abs(no_cross - want) > 1e-3 * want
    assert abs(no_residual - want) > 1e-3 * want


def _frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        dc.Projection,
        "distance_to_levels",
        lambda self, z, levels: _by_rows(self, z, levels),
    )


def _run(u: Any, x: Any, flags: Any, **options: Any) -> dc.CoverageTest:
    return dc.coverage_test(u, x, flags, np.random.default_rng(11), draws=19, **options)


@pytest.mark.parametrize(("n", "p"), [(50, 3), (2_000, 3), (2_000, 30), (20_000, 3)])
@pytest.mark.parametrize("sequential", [False, True])
def test_the_whole_test_reads_what_the_pass_over_the_rows_read(
    n: int, p: int, sequential: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    x, flags = _x(n, p, seed=12)
    u = np.random.default_rng(13).random(n) ** 1.3
    new = _run(u, x, flags, sequential=sequential)
    _frozen(monkeypatch)
    old = _run(u, x, flags, sequential=sequential)
    assert (new.columns, new.basis, new.rows, new.histogram) == (
        old.columns,
        old.basis,
        old.rows,
        old.histogram,
    )
    assert new.statistic == pytest.approx(old.statistic, rel=1e-10)
    assert new.pvalue == old.pvalue
    for (stat, pvalue), (old_stat, old_pvalue) in zip(new.local, old.local, strict=True):
        assert stat == pytest.approx(old_stat, rel=1e-10) and pvalue == old_pvalue


@pytest.mark.parametrize("n", [50, dc.BLOCK_ROWS + 100])
def test_a_basis_without_columns_reads_the_whole_distance(
    n: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing is projected, so ``r = n`` and the statistic is the mean of ``alpha^2``."""
    x, flags = _x(n, 3, seed=16)
    u = np.random.default_rng(17).random(n)

    def empty(rows: np.ndarray) -> np.ndarray:
        return np.empty((len(rows), 0))

    new = _run(u, x, flags, basis=empty)
    assert new.statistic == pytest.approx(float(np.mean(ALPHAS**2)), rel=1e-12)
    _frozen(monkeypatch)
    old = _run(u, x, flags, basis=empty)
    assert new.statistic == pytest.approx(old.statistic, rel=1e-12)
    assert new.pvalue == old.pvalue


def test_a_user_basis_without_a_constant_reads_the_same(monkeypatch: pytest.MonkeyPatch) -> None:
    x, flags = _x(3_000, 3, seed=14)
    u = np.random.default_rng(15).random(3_000)
    basis = _user_bases()["no_intercept"]
    new = _run(u, x, flags, basis=basis)
    _frozen(monkeypatch)
    old = _run(u, x, flags, basis=basis)
    assert new.statistic == pytest.approx(old.statistic, rel=1e-10)
    assert new.pvalue == old.pvalue

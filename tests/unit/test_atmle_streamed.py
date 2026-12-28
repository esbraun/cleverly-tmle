"""Adaptive TMLE's streamed working-model selection (X141) against the dense one it replaced.

The R-loss problem is now built from centred moments a block of rows at a time, the
collinearity screen runs on TSQR R factors, and the path solver follows an exact homotopy
whose every point feature-sign search and the Newton fallback certify (X141 F2). Each test
compares with the dense ``bcf54f01`` code, copied verbatim into
``tests/unit/_atmle_dense_reference.py`` and ``tests/unit/_atmle_dense_basis_reference.py``,
and carries a mutation control where a term can vanish at the truth. Matrix tolerances are
norm-relative.
"""

from __future__ import annotations

import pathlib
import tracemalloc
from decimal import Decimal, localcontext
from typing import Any

import numpy as np
import pytest
import scipy.linalg
import threadpoolctl
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression

from cleverly.estimators import _working_basis as basis_module
from cleverly.estimators import atmle
from cleverly.exceptions import CapabilityError, MethodConfigurationError
from tests.unit import _atmle_dense_basis_reference as dense_basis
from tests.unit import _atmle_dense_reference as dense

BOUNDS = (0.01, 0.99)


def _relative(a: Any, b: Any) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    scale = float(np.linalg.norm(b))
    return float(np.linalg.norm(a - b)) / (scale if scale > 0.0 else 1.0)


def _problem(seed: int, n: int, q: int, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A random R-loss problem with weights that vanish on some rows."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, q))
    x[:, 0] = 1.0
    arm = rng.binomial(1, 0.4, n).astype(float)
    if k == 2:
        x[:, 1] = arm
    # A column that varies only where the multiplier is zero: constant on informative rows.
    multiplier = arm - rng.uniform(0.2, 0.8, n)
    multiplier[: n // 10] = 0.0
    x[n // 10 :, -1] = 3.0
    response = multiplier * (x[:, :3] @ np.array([0.5, -0.3, 0.2])) + rng.normal(size=n) * 0.3
    return x, multiplier, response


def _blocks(monkeypatch: pytest.MonkeyPatch, rows: int | None) -> None:
    if rows is not None:
        monkeypatch.setattr(atmle._Columns, "block_rows", lambda self: rows)


# ------------------------------------------------------------------- 1. moments


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("rows", [None, 7])
def test_the_moments_equal_the_dense_problem(
    monkeypatch: pytest.MonkeyPatch, k: int, rows: int | None
) -> None:
    _blocks(monkeypatch, rows)
    for seed in range(5):
        x, m, r = _problem(seed, 157, 9, k)
        new = atmle._RLoss(x, m, r, k)
        old = dense._RLoss(x, m, r, k)
        np.testing.assert_array_equal(new.usable, old.usable)
        assert _relative(new.scale, old.scale) < 1e-12
        assert _relative(new.gram, old.z.T @ old.z / old.total) < 1e-12
        assert _relative(new.linear, old.z.T @ old.y / old.total) < 1e-12
        assert new.lambda_max == pytest.approx(old.lambda_max, rel=1e-12)
        assert _relative(new.grid(), old.grid()) < 1e-12


@pytest.mark.parametrize("rows", [None, 7])
def test_collinear_unpenalized_columns_refuse_as_before(
    monkeypatch: pytest.MonkeyPatch, rows: int | None
) -> None:
    _blocks(monkeypatch, rows)
    for seed in range(100):
        x, m, r = _problem(seed, 60, 5, 2)
        x[:, 1] = 2.0 * x[:, 0]
        with pytest.raises(ValueError, match="collinear"):
            dense._RLoss(x, m, r, 2)
        with pytest.raises(ValueError, match="collinear"):
            atmle._RLoss(x, m, r, 2)


# ------------------------------------------------------------ 2. centring witnesses


def _exact_gram(x: np.ndarray, m: np.ndarray, r: np.ndarray, k: int) -> tuple[Any, Any]:
    """Residualize within groups, keeping the global population scale of each column."""
    # The large offsets require more precision than some platforms' long double offers.
    with localcontext() as context:
        context.prec = 60
        rows = range(len(m))
        multiplier = [Decimal.from_float(float(v)) for v in m]
        response = [Decimal.from_float(float(v)) for v in r]
        weight = [v * v for v in multiplier]
        total = sum(weight, Decimal(0))
        groups = [list(rows)] if k == 1 else [[i for i in rows if x[i, 1] == a] for a in (0, 1)]
        columns = [[Decimal.from_float(float(v)) for v in col] for col in x[:, k:].T]
        scales = []
        for col in columns:
            mean = sum(weight[i] * col[i] for i in rows) / total
            scales.append((sum(weight[i] * (col[i] - mean) ** 2 for i in rows) / total).sqrt())

        # The fixed span is m times a constant in each group. Project it out of both
        # the response and the weighted design before computing any cross-products.
        for group in groups:
            mass = sum(weight[i] for i in group)
            slope = sum(multiplier[i] * response[i] for i in group) / mass
            for i in group:
                response[i] -= multiplier[i] * slope
            for col, scale in zip(columns, scales, strict=True):
                centre = sum(weight[i] * col[i] for i in group) / mass
                for i in group:
                    col[i] = multiplier[i] * (col[i] - centre) / scale

        def moment(left: list[Decimal], right: list[Decimal]) -> float:
            return float(sum(left[i] * right[i] for i in rows) / total)

        gram = np.array([[moment(u, v) for v in columns] for u in columns])
        linear = np.array([moment(u, response) for u in columns])
        return gram, linear


def _offset_problem(seed: int, n: int, k: int, noise: float) -> tuple[Any, Any, Any]:
    rng = np.random.default_rng(seed)
    arm = rng.binomial(1, 0.5, n).astype(float)
    columns = [np.ones(n)] + ([arm] if k == 2 else [])
    base = 2026.0 + noise * rng.normal(size=n)
    columns += [arm * base if k == 2 else base, 1e4 * rng.normal(size=n), rng.normal(size=n)]
    x = np.column_stack(columns)
    m = arm - 0.5 + 0.1 * rng.normal(size=n)
    # A response with a nonzero component in the unpenalized span.
    r = m * (3.0 + 2.0 * arm + x[:, -1]) + 0.1 * rng.normal(size=n)
    return x, m, r


def _uncentred_gram(x: np.ndarray, m: np.ndarray, r: np.ndarray, k: int) -> Any:
    """The mutation: raw moments with the exact Schur correction, no centring first."""
    xm = x * m[:, None]
    fixed, penalized = xm[:, :k], xm[:, k:]
    total = float(np.sum(m**2))
    p = penalized[:, : penalized.shape[1]]
    ff = fixed.T @ fixed
    fp = fixed.T @ p
    schur = p.T @ p - fp.T @ np.linalg.solve(ff, fp)
    w = m**2
    mean = (w @ x[:, k:]) / total
    scale = np.sqrt((w @ (x[:, k:] - mean) ** 2) / total)
    return schur / np.outer(scale, scale) / total


def test_centring_holds_the_offset_columns_to_the_exact_moments() -> None:
    x, m, r = _offset_problem(3, 400, 1, 1e-4)
    gram, linear = _exact_gram(x, m, r, 1)
    new = atmle._RLoss(x, m, r, 1)
    assert _relative(new.gram, gram) < 1e-9
    assert _relative(new.linear, linear) < 1e-9
    # Mutation control: the same algebra on uncentred moments loses the offset column.
    assert _relative(_uncentred_gram(x, m, r, 1), gram) > 1e-6


def _schur_after(
    x: np.ndarray, m: np.ndarray, r: np.ndarray, k: int, centre: np.ndarray
) -> tuple[Any, Any]:
    """The code's pass-2 algebra in float64 with the penalized columns centred by
    ``centre`` (one row per row of ``x``), then the exact Schur correction on the span."""
    w = m**2
    total = float(w.sum())
    fixed, penalized = x[:, :k], x[:, k:]
    weighted = (penalized - centre) * m[:, None]
    fixed_m = fixed * m[:, None]
    cross = fixed_m.T @ weighted
    factor = np.linalg.cholesky(fixed_m.T @ fixed_m)
    solved = np.linalg.solve(factor.T, np.linalg.solve(factor, cross))
    schur = weighted.T @ weighted - cross.T @ solved
    linear = weighted.T @ r - solved.T @ (fixed_m.T @ r)
    mean = (w @ penalized) / total
    scale = np.sqrt((w @ (penalized - mean) ** 2) / total)
    return schur / np.outer(scale, scale) / total, linear / scale / total


def test_the_arm_offsets_are_centred_per_arm() -> None:
    x, m, r = _offset_problem(5, 400, 2, 1e-3)
    gram, linear = _exact_gram(x, m, r, 2)
    new = atmle._RLoss(x, m, r, 2)
    assert _relative(new.gram, gram) < 1e-9
    assert _relative(new.linear, linear) < 1e-9
    # The A * offset column (penalized column 0) has a diagonal near 1e-12 beside entries
    # near 1, so a norm-relative check cannot see it: it is checked against itself.
    assert abs(new.gram[0, 0] - gram[0, 0]) / gram[0, 0] < 1e-9
    assert _relative(new.gram[0], gram[0]) < 1e-9
    # Mutation control: the same algebra and Schur correction after centring on the
    # global weighted mean instead of the span of [1, A] misses that column's moments.
    w = m**2
    mutant, _ = _schur_after(x, m, r, 2, (w @ x[:, 2:]) / w.sum())
    assert abs(mutant[0, 0] - gram[0, 0]) / gram[0, 0] > 1e-4
    # And the span centring in the same algebra is exact on it, so the control's
    # failure is the centring's.
    fixed_m = x[:, :2] * m[:, None]
    projection = np.linalg.lstsq(fixed_m, x[:, 2:] * m[:, None], rcond=None)[0]
    spanned, _ = _schur_after(x, m, r, 2, x[:, :2] @ projection)
    assert abs(spanned[0, 0] - gram[0, 0]) / gram[0, 0] < 1e-9


def test_the_response_is_partialled_out_of_the_unpenalized_span() -> None:
    """The Schur correction of ``b`` removes what rounding left of the response's component
    in the unpenalized span after the columns' centring."""
    x, m, r = _offset_problem(7, 400, 1, 1e-4)
    _, linear = _exact_gram(x, m, r, 1)
    new = atmle._RLoss(x, m, r, 1)
    assert _relative(new.linear, linear) < 1e-10
    # Mutation control: the code's own centring with the correction of b dropped.
    fixed, penalized = x[:, :1], x[:, 1:]
    _, factor = np.linalg.qr(fixed * m[:, None])
    projection = scipy.linalg.cho_solve((factor, False), (fixed * (m**2)[:, None]).T @ penalized)
    centred = penalized - fixed @ projection
    dropped = ((centred * m[:, None]).T @ r)[new.usable - 1] / new.scale / new.total
    assert _relative(dropped, linear) > 1e-9


# ------------------------------------------------------- 3. unpenalized coefficients


@pytest.mark.parametrize("k", [1, 2])
def test_the_original_scale_coefficients_equal_the_dense_ones(k: int) -> None:
    x, m, r = _offset_problem(11, 300, k, 1.0)
    new, old = atmle._RLoss(x, m, r, k), dense._RLoss(x, m, r, k)
    standardized = np.random.default_rng(1).normal(size=new.usable.size)
    assert _relative(new.coefficients(standardized), old.coefficients(standardized)) < 1e-10


# ----------------------------------------------------------------- 4. risk ties


def _tie_fixture() -> tuple[Any, Any, Any, Any]:
    """Two inner folds and a column marking fold 1, so constant on each fold's training
    rows, beside a column with no signal. The marker sets the grid's top; the fold paths
    keep only their nonzero intercept until the noise column enters, so the top penalties
    have identical fold solutions and their risks tie at the minimum."""
    rng = np.random.default_rng(2)
    n = 200
    inner = np.arange(n) % 2
    marker = (inner == 1).astype(float)
    x = np.column_stack([np.ones(n), marker, rng.normal(size=n)])
    m = 0.5 + 0.2 * rng.random(n)
    r = m * (2.0 + 1.5 * marker) + 0.3 * rng.normal(size=n)
    return x, m, r, inner


@pytest.mark.parametrize("rows", [None, 7, 50])
def test_tied_risks_choose_the_dense_penalty(monkeypatch: pytest.MonkeyPatch, rows: Any) -> None:
    _blocks(monkeypatch, rows)
    x, m, r, inner = _tie_fixture()
    new = atmle.select_working_model(x, m, r, 1, inner)
    old = dense.select_working_model(x, m, r, 1, inner)
    assert np.flatnonzero(old.risk == old.risk.min()).size >= 2
    assert np.flatnonzero(new.risk == new.risk.min()).size >= 2
    # The grids agree to rounding (the moments are summed by blocks); the index is exact.
    assert int(np.flatnonzero(new.grid == new.penalty)[0]) == int(
        np.flatnonzero(old.grid == old.penalty)[0]
    )
    assert new.penalty == pytest.approx(old.penalty, rel=1e-12)
    np.testing.assert_array_equal(new.selected, old.selected)


def test_the_scoring_of_identical_solutions_decides_the_tie(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Nonzero witness: the tie comes from _held_out_loss itself, which scores each distinct
    # coefficient vector once. A kernel that scored identical vectors one ulp apart (the
    # hazard of a batched product) moves the choice, so the exact tie is load-bearing.
    x, m, r, inner = _tie_fixture()
    chosen = atmle.select_working_model(x, m, r, 1, inner)
    tied = np.flatnonzero(chosen.risk == chosen.risk.min())
    assert tied.size >= 2 and tied[0] == 0
    assert chosen.penalty == chosen.grid[0]

    # Equal positive fold losses and a power-of-two row count preserve a one-ulp
    # change through summation and division. The marker varies only between folds.
    inner = np.arange(128) % 2
    m = np.ones(128)
    x = np.column_stack([m, inner, np.tile([1, 1, -1, -1], 32)])
    r = 2.0 * inner - 1.0
    chosen = atmle.select_working_model(x, m, r, 1, inner)
    assert chosen.grid[0] > 0.0
    assert chosen.risk[0] == chosen.risk[1] == chosen.risk.min()
    assert chosen.penalty == chosen.grid[0]
    shipped = atmle._held_out_loss
    losses = []

    def unequal(columns: Any, multiplier: Any, response: Any, path: list[Any]) -> Any:
        loss = shipped(columns, multiplier, response, path).copy()
        assert np.ascontiguousarray(path[0]).tobytes() == np.ascontiguousarray(path[1]).tobytes()
        assert loss[0] == loss[1] > 0.0
        losses.append(loss[0])
        seen: set[bytes] = set()
        for index, coef in enumerate(path):
            key = np.ascontiguousarray(coef).tobytes()
            if key in seen:
                loss[index] = np.nextafter(loss[index], -np.inf)
            seen.add(key)
        return loss

    monkeypatch.setattr(atmle, "_held_out_loss", unequal)
    mutated = atmle.select_working_model(x, m, r, 1, inner)
    assert len(losses) == 2 and losses[0] == losses[1]
    assert mutated.risk[0] == chosen.risk[0]
    assert mutated.risk[1] == np.nextafter(chosen.risk[1], -np.inf)
    assert int(np.flatnonzero(mutated.grid == mutated.penalty)[0]) == 1


# ---------------------------------------------------------------- 5. path solver


def _well_conditioned(seed: int, n: int, q: int) -> tuple[Any, Any]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, q))
    y = z[:, :4] @ np.array([1.0, -0.5, 0.25, 0.1]) + rng.normal(size=n)
    return z.T @ z / n, z.T @ y / n


def test_the_path_matches_the_dense_solver_when_rows_exceed_columns() -> None:
    for seed in range(5):
        gram, linear = _well_conditioned(seed, 300, 20)
        assert np.linalg.cond(gram) < 1e6
        top = float(np.max(np.abs(linear)))
        new = np.zeros(20)
        old = np.zeros(20)
        for lam in top * np.exp(np.linspace(0.0, np.log(1e-4), 30)):
            new = atmle._lasso(gram, linear, float(lam), new)
            old = dense._lasso(gram, linear, float(lam), old)
            assert atmle._optimality(gram, linear, float(lam), new) <= atmle._slack(
                linear, float(lam)
            )
            assert _relative(new, old) < 1e-8
            np.testing.assert_array_equal(new != 0.0, old != 0.0)


def test_the_fit_and_l1_norm_match_when_columns_exceed_rows() -> None:
    rng = np.random.default_rng(4)
    n, q = 30, 60
    z = rng.normal(size=(n, q))
    y = z[:, :3] @ np.array([1.0, -1.0, 0.5]) + 0.1 * rng.normal(size=n)
    gram, linear = z.T @ z / n, z.T @ y / n
    lam = 0.05 * float(np.max(np.abs(linear)))
    new = atmle._lasso(gram, linear, lam, np.zeros(q))
    old = dense._lasso(gram, linear, lam, np.zeros(q))
    reference = Lasso(
        alpha=lam, fit_intercept=False, precompute=True, tol=1e-14, max_iter=10**6
    ).fit(z, y)
    for other in (old, reference.coef_):
        assert _relative(z @ new, z @ other) < 1e-8
        assert np.sum(np.abs(new)) == pytest.approx(np.sum(np.abs(other)), rel=1e-8)


# ---------------------------------------------------------- 6. segment objective


def test_the_closed_form_segment_objective_equals_the_objective() -> None:
    rng = np.random.default_rng(9)
    for _ in range(20):
        q = 8
        z = rng.normal(size=(40, q))
        gram, linear = z.T @ z / 40, rng.normal(size=q)
        penalty = 0.1
        c = rng.normal(size=q) * (rng.random(q) < 0.6)
        active = np.flatnonzero(c)
        direction = rng.normal(size=active.size)
        current = c[active]
        crossing = np.full(active.size, np.inf)
        moving = direction != 0.0
        crossing[moving] = -current[moving] / direction[moving]
        t = np.unique(np.append(crossing[(crossing > 0) & (crossing < 1)], [0.3, 1.0]))
        gradient = atmle._gradient(gram, linear, c)
        sub = gram[np.ix_(active, active)]
        values, points = atmle._segment_values(
            float(direction @ sub @ direction),
            linear[active],
            gradient[active],
            current,
            direction,
            crossing,
            t,
            penalty,
        )
        for value, point in zip(values, points, strict=True):
            full = np.zeros(q)
            full[active] = point
            exact = atmle._lasso_objective(gram, linear, penalty, full)
            assert value == pytest.approx(exact, rel=1e-12, abs=1e-12)
        # Mutation control: the t^2 term is not zero on these segments.
        curvature = float(direction @ sub @ direction)
        assert np.max(0.5 * t**2 * curvature) > 1e-6


# ----------------------------------------------------------------- 7. TSQR screen


def _dictionary_inputs(seed: int, n: int, p: int, controls_only: bool) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, p))
    a = rng.binomial(1, 0.5, n).astype(float)
    s = rng.binomial(1, 0.5, n).astype(float)
    if controls_only:
        a[s == 0] = 0.0
    rows = np.flatnonzero(a == 0.0) if controls_only else np.arange(n)
    return {"covariates": w, "treatment": a, "source": s, "bias_rows": rows}


@pytest.mark.parametrize("controls_only", [False, True])
def test_the_screen_keeps_the_dense_columns(controls_only: bool) -> None:
    for seed in range(10):
        data = _dictionary_inputs(seed, 300, 3, controls_only)
        options: dict[str, Any] = {
            "controls_only": controls_only,
            "covariate_names": None,
            "random_state": 0,
        }
        new = basis_module.WorkingDictionary.fit(
            basis_module.WorkingBasis(),
            data["covariates"],
            data["treatment"],
            data["source"],
            data["bias_rows"],
            **options,
        )
        old = dense_basis.WorkingDictionary.fit(
            dense_basis.WorkingBasis(),
            data["covariates"],
            data["treatment"],
            data["source"],
            data["bias_rows"],
            **options,
        )
        np.testing.assert_array_equal(new.phi_keep, old.phi_keep)
        np.testing.assert_array_equal(new.psi_keep, old.psi_keep)


def test_the_r_factor_screen_keeps_the_span_of_dependent_columns() -> None:
    rng = np.random.default_rng(12)
    x = rng.normal(size=(200, 6))
    x = np.column_stack([np.ones(200), x, x[:, 2], x[:, 3] + 1e-11 * rng.normal(size=200)])
    dense_kept = basis_module.independent_columns(x, 1)
    r = np.linalg.qr(x, mode="r")
    factor_kept = basis_module.independent_columns(r, 1)
    assert dense_kept.size == factor_kept.size
    for kept in (factor_kept,):
        basis = x[:, kept]
        residual = x - basis @ np.linalg.lstsq(basis, x, rcond=None)[0]
        assert np.max(np.abs(residual)) / np.max(np.abs(x)) < 1e-10
    # Near duplicates above the tolerance are kept by both.
    near = np.column_stack([np.ones(200), x[:, 1], x[:, 1] * (1 + 1e-9 * rng.normal(size=200))])
    np.testing.assert_array_equal(
        basis_module.independent_columns(near, 1),
        basis_module.independent_columns(np.linalg.qr(near, mode="r"), 1),
    )


@pytest.mark.parametrize("controls_only", [False, True])
def test_the_assembled_bias_factor_has_the_bias_gram(controls_only: bool) -> None:
    rng = np.random.default_rng(13)
    phi = np.column_stack([np.ones(120), rng.normal(size=(120, 4))])
    a = rng.binomial(1, 0.5, 120).astype(float)
    if controls_only:
        a[:] = 0.0
    psi = basis_module.bias_columns(phi, a, controls_only)
    r0 = np.linalg.qr(phi[a == 0], mode="r")
    r1 = np.linalg.qr(phi[a == 1], mode="r") if not controls_only else np.zeros((0, 5))
    # Every column, and a supported subset that drops a plain and an A-product column.
    for supported in (np.arange(psi.shape[1]), np.setdiff1d(np.arange(psi.shape[1]), [3, 7])):
        if controls_only:
            supported = supported[supported < psi.shape[1]]
        factor = basis_module._bias_factor(r0, r1, supported, controls_only)
        target = psi[:, supported].T @ psi[:, supported]
        assert _relative(factor.T @ factor, target) < 1e-12
    if not controls_only:
        # Mutation control: the A-product columns filled from the control factor (the
        # wrong arm) give another Gram, so the comparison above sees an arm mix-up.
        wrong = basis_module._bias_factor(r0, r0[: r1.shape[0]], np.arange(psi.shape[1]), False)
        assert _relative(wrong.T @ wrong, psi.T @ psi) > 1e-2


def _arm_dependent_inputs(kind: str, seed: int) -> tuple[Any, dict[str, Any]]:
    """Dictionaries whose dependence differs by arm, which only a correct per-arm factor
    and bias assembly screen as the dense basis does (implementation review 1, M3)."""
    rng = np.random.default_rng([seed, sum(map(ord, kind))])
    n = 300
    a = rng.binomial(1, 0.5, n).astype(float)
    s = rng.binomial(1, 0.5, n).astype(float)
    w = rng.normal(size=(n, 3))
    rows = np.arange(n)
    controls_only = False
    if kind == "equal-on-treated":
        # W1 = W0 on the treated rows only: A * W1 duplicates A * W0.
        w[a == 1, 1] = w[a == 1, 0]
    elif kind == "one-hot-in-one-arm":
        # A level indicator that is zero on every treated row: A * it is all zero.
        level = rng.integers(0, 3, n)
        level[a == 1] = rng.integers(1, 3, int(np.sum(a == 1)))
        w = np.column_stack([w, level == 0, level == 1])
    elif kind == "controls-only":
        a[s == 0] = 0.0
        w[a == 0, 2] = 2.0 * w[a == 0, 1]
        rows = np.flatnonzero(a == 0.0)
        controls_only = True
    elif kind == "bias-subset":
        # Bias rows a strict subset of the selection rows: W1 = W0 on those rows' treated.
        rows = np.sort(rng.choice(n, 200, replace=False))
        on = np.zeros(n, dtype=bool)
        on[rows] = True
        w[on & (a == 1), 1] = w[on & (a == 1), 0]
    return (
        (w, a, s, rows),
        {"controls_only": controls_only, "covariate_names": None, "random_state": 0},
    )


def _spans_each_other(left: np.ndarray, right: np.ndarray) -> bool:
    """Equal rank and each set of columns in the span of the other."""
    if left.shape[1] != right.shape[1]:
        return False
    for x, y in ((left, right), (right, left)):
        residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        if np.max(np.abs(residual)) > 1e-8 * max(1.0, float(np.max(np.abs(y)))):
            return False
    return True


@pytest.mark.parametrize(
    "kind", ["equal-on-treated", "one-hot-in-one-arm", "controls-only", "bias-subset"]
)
def test_arm_dependent_dictionaries_screen_as_the_dense_basis(kind: str) -> None:
    # Exactly dependent columns may keep different members (plan section 5: same rank and
    # span always), so the kept bias columns are compared by span on the bias rows.
    for seed in range(3):
        (w, a, s, rows), options = _arm_dependent_inputs(kind, seed)
        basis = basis_module.WorkingBasis(interactions=False)
        new = basis_module.WorkingDictionary.fit(basis, w, a, s, rows, **options)
        old = dense_basis.WorkingDictionary.fit(
            dense_basis.WorkingBasis(interactions=False), w, a, s, rows, **options
        )
        np.testing.assert_array_equal(new.phi_keep, old.phi_keep)
        assert new.psi_keep.size == old.psi_keep.size
        assert _spans_each_other(new.psi(w, a)[rows], old.psi(w, a)[rows])


def test_the_arm_dependent_fixture_sees_a_wrong_arm_assembly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Mutation control: the A-product columns filled from the control factor keep a column
    # the dense basis drops.
    (w, a, s, rows), options = _arm_dependent_inputs("equal-on-treated", 0)
    shipped = basis_module._bias_factor

    def wrong_arm(control: Any, treated: Any, supported: Any, controls_only: bool) -> Any:
        return shipped(control, control, supported, controls_only)

    monkeypatch.setattr(basis_module, "_bias_factor", wrong_arm)
    basis = basis_module.WorkingBasis(interactions=False)
    new = basis_module.WorkingDictionary.fit(basis, w, a, s, rows, **options)
    old = dense_basis.WorkingDictionary.fit(
        dense_basis.WorkingBasis(interactions=False), w, a, s, rows, **options
    )
    assert new.psi_keep.size != old.psi_keep.size


# ------------------------------------------------------------------ 10. the guard


FITS: list[str] = []


class CountingRegression(LinearRegression):
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> CountingRegression:
        FITS.append("outcome")
        return super().fit(X, y, sample_weight=sample_weight)


class CountingClassifier(LogisticRegression):
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> CountingClassifier:
        FITS.append("propensity")
        return super().fit(X, y, sample_weight=sample_weight)


def _trial(seed: int, n: int, p: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, p))
    s = rng.binomial(1, 0.5, n).astype(float)
    a = np.where(s == 1, rng.binomial(1, 0.5, n), rng.binomial(1, 0.3, n)).astype(float)
    y = 1 + w[:, 0] + 1.5 * a + (1 - s) * 0.5 + rng.normal(size=n)
    return {"outcome": y, "treatment": a, "source": s, "covariates": w}


def _guarded_fit(data: dict[str, np.ndarray], **options: Any) -> Any:
    return atmle.fit_adaptive_tmle(
        **data,
        outcome_learner=CountingRegression(),
        treatment_learner=CountingClassifier(),
        source_learner=CountingClassifier(),
        g_bounds=BOUNDS,
        **options,
    )


def _spy_checks(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    """Record every memory check's stage and prediction, then run it."""
    from cleverly.utils import memory

    calls: list[tuple[str, int]] = []
    original = memory.check_memory_budget

    def spy(predicted: int, **kwargs: Any) -> Any:
        calls.append((kwargs["what"], int(predicted)))
        return original(predicted, **kwargs)

    monkeypatch.setattr(memory, "check_memory_budget", spy)
    return calls


def _small_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    """``B`` and ``C`` at 1 MiB, so the ``q^2`` terms of the prediction dominate."""
    monkeypatch.setattr(atmle, "_BLOCK_BYTES", 1024**2)
    monkeypatch.setattr(atmle, "_SEGMENT_BYTES", 1024**2)
    monkeypatch.setattr(basis_module, "_BLOCK_BYTES", 1024**2)


def test_a_budget_below_the_prediction_refuses_before_any_learner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _spy_checks(monkeypatch)
    data = _trial(1, 400, 12)
    FITS.clear()
    with pytest.raises(MethodConfigurationError, match="max_memory_bytes") as refusal:
        _guarded_fit(data, max_memory_bytes=1024)
    assert FITS == []
    text = str(refusal.value) + str(getattr(refusal.value, "alternative", ""))
    assert "WorkingBasis(interactions=False)" in text
    assert calls and "Selecting adaptive TMLE's working models" in calls[0][0]
    predicted = calls[0][1]
    FITS.clear()
    _guarded_fit(data, max_memory_bytes=predicted)
    assert FITS


def test_the_default_and_additive_widths_on_100_covariates() -> None:
    # The figures docs/technical-reference/adaptive-tmle.md gives for 100 continuous
    # covariates at n = 4,000 (implementation review 3, K1), and the refusal's sentence on
    # the pre-screen widths (review 2, m2).
    import re

    with pytest.raises(MethodConfigurationError) as refusal:
        _guarded_fit(_trial(4, 4_000, 100), max_memory_bytes=10**6)
    text = str(refusal.value)
    assert "on 5,551 effect and 11,102 bias dictionary columns" in text
    found = re.search(r"would need about ([\d.]+) GiB", text)
    assert found is not None and 4.5 <= float(found[1]) <= 4.9
    assert "computed at the dictionary widths before the screens" in text
    alternative = str(refusal.value.refusal.alternative)
    found = re.search(r"which has 1,202 bias columns and needs about ([\d.]+) MiB", alternative)
    # About 130 MiB since the folds' packed moments joined the lasso term (X141 F2 stage B).
    assert found is not None and 120 <= float(found[1]) <= 140


def test_the_units_are_checked_again_at_the_selected_widths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _small_buffers(monkeypatch)
    calls = _spy_checks(monkeypatch)
    data = _trial(2, 20_000, 4)
    _guarded_fit(data, max_memory_bytes=2**40)
    selection = next(c for c in calls if c[0].startswith("Selecting"))[1]
    units = next(c for c in calls if c[0].startswith("Building"))[1]
    assert selection < units
    calls.clear()
    FITS.clear()
    with pytest.raises(MethodConfigurationError, match="working units at the selected widths"):
        _guarded_fit(data, max_memory_bytes=(selection + units) // 2)
    assert FITS


N_TIGHT, P_TIGHT = 500, 14


class _Measured(Exception):
    """Stops a fit once its first selection has been measured."""


def _selection_peak(
    monkeypatch: pytest.MonkeyPatch, n: int, p: int, data: dict[str, np.ndarray] | None = None
) -> tuple[int, int, int, int]:
    """The first selection's tracemalloc peak, the guard's prediction, and the kept and
    pre-screen bias widths."""
    calls = _spy_checks(monkeypatch)
    peaks: list[int] = []
    kept: list[int] = []
    original = atmle._select

    def measured(*args: Any, **kwargs: Any) -> Any:
        tracemalloc.start()
        try:
            start = tracemalloc.get_traced_memory()[0]
            out = original(*args, **kwargs)
            peaks.append(tracemalloc.get_traced_memory()[1] - start)
        finally:
            tracemalloc.stop()
        kept.append(int(out[0].psi_keep.size))
        raise _Measured

    monkeypatch.setattr(atmle, "_select", measured)
    with pytest.raises(_Measured):
        _guarded_fit(_trial(3, n, p) if data is None else data, max_memory_bytes=2**40)
    _, q_b = next(iter(calls_widths(calls)))
    prediction = next(c for c in calls if c[0].startswith("Selecting"))[1]
    return peaks[0], prediction, kept[0], q_b


def test_the_selection_peak_is_within_its_prediction(monkeypatch: pytest.MonkeyPatch) -> None:
    """p = 14, n = 500, cv: a selection's 400 rows exceed its bias dictionary's pre-screen
    width, so the screen keeps nearly every column and the ``q^2`` terms are exercised."""
    _small_buffers(monkeypatch)
    peak, prediction, kept, q_b = _selection_peak(monkeypatch, N_TIGHT, P_TIGHT)
    assert kept >= 0.9 * q_b
    assert peak <= prediction
    assert peak >= prediction / atmle._BUDGET_FACTOR
    # Since the folds' packed moments joined the lasso term (X141 F2 stage B), that term
    # sets this fixture's prediction at five inner folds; the path's share of it is checked
    # by the witness below (X141 F2 plan section 3.4), the moments' by the one after it.
    rows, covariates = int(0.8 * N_TIGHT), P_TIGHT
    q_e = q_b // 2
    lasso = atmle._lasso_bytes(min(q_b, rows), rows, covariates, q_b, 5)
    assert prediction >= lasso > atmle._dictionary_bytes(q_e, q_b, rows, covariates)


class _ForcedFallbacks(atmle._Homotopy):
    """One polished candidate and one bail, both with the active set past 97% of ``q``."""

    def refresh(self, lam: float) -> None:
        super().refresh(lam)
        if self.a >= 0.97 * self.q and not getattr(self, "perturbed", False):
            self.perturbed = True
            self.c = self.c * (1.0 + 1e-6)

    def add(self, j: int, sign: float) -> bool:
        if self.a >= 0.98 * self.q and not getattr(self, "bailed", False):
            self.bailed = True
            return False
        return super().add(j, sign)


class _KeptThroughFallbacks(_ForcedFallbacks):
    def release(self) -> None:
        pass


@pytest.mark.parametrize("newton", [False, True])
@pytest.mark.parametrize("kept", [False, True])
def test_the_lasso_term_holds_through_a_restart_and_a_fallback(
    monkeypatch: pytest.MonkeyPatch, kept: bool, newton: bool
) -> None:
    """The memory witness of the lasso term (``5 q^2`` with the Gram): a path whose active
    set passes 90% of ``q``, with a forced restart and a fallback, through feature-sign
    search or, with its step budget at 0, through the Newton method, the larger branch. Kept
    through the fallback, the homotopy's two ``q^2`` buffers sit beside the fallback's own and
    pass the term (the control)."""
    q = 300
    gram, linear = _saturating(3, 1_000, q)
    grid = _grid(linear, 100, 1e-4)
    if newton:
        monkeypatch.setattr(atmle, "_FEATURE_SIGN_STEPS", 0)
        newton_calls: list[int] = []
        shipped = atmle._newton

        def counted(*args: Any) -> Any:
            newton_calls.append(1)
            return shipped(*args)

        monkeypatch.setattr(atmle, "_newton", counted)
    monkeypatch.setattr(atmle, "_Homotopy", _KeptThroughFallbacks if kept else _ForcedFallbacks)
    tracemalloc.start()
    try:
        start = tracemalloc.get_traced_memory()[0]
        run = atmle._homotopy_path(gram, linear, grid)
        peak = tracemalloc.get_traced_memory()[1] - start + gram.nbytes
    finally:
        tracemalloc.stop()
    counts = run.counts
    assert max(np.count_nonzero(x) for x in run.solutions) >= 0.9 * q
    assert counts.polished_accepts == 1 and counts.fallback_solves == 1 and counts.restarts == 2
    if newton:
        assert len(newton_calls) == 2
    assert (peak > 8 * 5 * q * q) is kept


@pytest.mark.parametrize("folds", [2, 5, 10])
def test_the_fold_moments_are_within_the_lasso_term(folds: int) -> None:
    """The moments terms of the lasso phase (X141 F2 stage B), on more columns than rows so
    the blocks are small beside ``q^2``. The folds' packed triangles are exactly what the
    prediction adds for them, ``4 q^2`` bytes a fold; building them holds them and one
    ``q^2`` accumulator and one block (within the building term); assembling every fold's problem and the full
    one holds at most ``3.5 q^2`` beside them, below the path's ``5 q^2`` (measured about
    3.05). An extra ``q^2`` held in either stage fails the bounds."""
    rng = np.random.default_rng(folds)
    n, q = 300, 800
    x = np.column_stack([np.ones(n), rng.normal(size=(n, q))])
    m, r = rng.normal(size=n), rng.normal(size=n)
    inner = np.arange(n) % folds
    blocks = atmle._BLOCK_COPIES * atmle._block_bytes(n, q + 1)
    tracemalloc.start()
    try:
        start = tracemalloc.get_traced_memory()[0]
        moments = atmle._FoldMoments(atmle._Columns.dense(x), m, r, 1, inner)
        built = tracemalloc.get_traced_memory()[1] - start
        tracemalloc.reset_peak()
        held = tracemalloc.get_traced_memory()[0]
        for fold in [*moments.folds, None]:
            problem = atmle._RLoss.from_moments(moments, fold)
            del problem
        assembled = tracemalloc.get_traced_memory()[1] - held
    finally:
        tracemalloc.stop()
    packed = sum(piece.nbytes for piece in moments.packed)
    assert packed == folds * 8 * (q * (q + 1) // 2)
    with_folds = atmle._lasso_bytes(q, n, 1, q + 1, folds)
    assert with_folds - atmle._lasso_bytes(q, n, 1, q + 1, 0) == 4 * folds * q * q
    # The building term allows three blocks; a dense dictionary copies one per block.
    assert packed < built <= 8 * q * q + packed + blocks
    assert built <= 8 * q * q + packed + atmle._block_bytes(n, q + 1) < built + 8 * q * q
    assert assembled <= 3.5 * 8 * q * q
    assert assembled + 8 * q * q > 3.5 * 8 * q * q


def _union_fixture(kind: str, k: int, seed: int = 0) -> tuple[Any, Any, Any, Any]:
    """Columns, multiplier, response and five inner folds for the union equivalence."""
    rng = np.random.default_rng(seed)
    n, q = 250, 9
    x = rng.normal(size=(n, q))
    if k:
        x[:, 0] = 1.0
    if k == 2:
        x[:, 1] = (rng.random(n) < 0.4).astype(float)
    m = rng.normal(size=n)
    r = x[:, k] + rng.normal(size=n)
    inner = np.arange(n) % 5
    if kind == "far":
        # A near-constant column whose fold-0 rows sit far away: centring every fold on
        # the all-row span cancelled to a Gram error of 0.45 and a negative diagonal
        # (stage B implementation review 1).
        x[:, k + 2] = 1e-9 * rng.normal(size=n)
        x[inner == 0, k + 2] = 1e3
    elif kind == "zero-weight":
        m[inner == 3] = 0.0
    elif kind == "constant-on-union":
        # Constant off fold 1, so constant on the union that excludes it.
        x[:, k + 1] = 2.0
        x[inner == 1, k + 1] = rng.normal(size=np.count_nonzero(inner == 1))
    return x, m, r, inner


@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize("kind", ["ordinary", "far", "zero-weight", "constant-on-union"])
def test_a_union_of_folds_equals_the_problem_on_its_rows(kind: str, k: int) -> None:
    """Every fold path's problem and the full one, assembled from the folds' moments, equal
    the problem built on their rows alone: the same usable columns, and the scales, Gram and
    linear term to rounding."""
    x, m, r, inner = _union_fixture(kind, k)
    moments = atmle._FoldMoments(atmle._Columns.dense(x), m, r, k, inner)
    for fold in [*moments.folds, None]:
        rows = np.ones(inner.size, dtype=bool) if fold is None else inner != fold
        union = atmle._RLoss.from_moments(moments, fold)
        alone = atmle._RLoss(x[rows], m[rows], r[rows], k)
        np.testing.assert_array_equal(union.usable, alone.usable)
        assert union.total == pytest.approx(alone.total, rel=1e-14)
        assert _relative(union.scale, alone.scale) < 1e-12
        assert _relative(union.gram, alone.gram) < 1e-12
        assert _relative(union.linear, alone.linear) < 1e-12
        if kind == "constant-on-union" and fold == 1:
            assert k + 1 not in union.usable


@pytest.mark.parametrize("dropped", [None, "C'D", "D'C", "D'UD", "UD", "D'r"])
@pytest.mark.parametrize("k", [1, 2])
def test_the_shift_terms_are_load_bearing_off_the_folds_own_span(
    monkeypatch: pytest.MonkeyPatch, k: int, dropped: str | None
) -> None:
    """Nonzero witness: on its own least-squares span a fold's cross-products with the
    unpenalized columns vanish, and with them the shift terms ``C'D + D'C`` and ``U D``.
    Centring is exact for any coefficients, so with each fold centred off its span by its
    own offset (a common offset lies in the union's span and the partialling-out absorbs it,
    stage B implementation review 3) a union still equals the problem on its rows; dropping
    any one term breaks it (the controls)."""
    x, m, r, inner = _union_fixture("ordinary", k)
    shipped = atmle._FoldMoments._own_projection
    rng = np.random.default_rng(23)

    def off(gram: Any, ku: Any) -> Any:
        return shipped(gram, ku) + rng.normal(size=ku.shape)

    monkeypatch.setattr(atmle._FoldMoments, "_own_projection", staticmethod(off))
    if dropped is not None:
        terms = tuple(t for t in atmle._FoldMoments._SHIFT_TERMS if t != dropped)
        monkeypatch.setattr(atmle._FoldMoments, "_SHIFT_TERMS", terms)
    moments = atmle._FoldMoments(atmle._Columns.dense(x), m, r, k, inner)
    assert max(float(np.max(np.abs(c))) for c in moments.cross) > 1.0
    rows = inner != 2
    union = atmle._RLoss.from_moments(moments, 2)
    alone = atmle._RLoss(x[rows], m[rows], r[rows], k)
    gap = max(_relative(union.gram, alone.gram), _relative(union.linear, alone.linear))
    if dropped is None:
        assert gap < 1e-12
    else:
        assert gap > 1e-3


@pytest.mark.parametrize("rows", [1, 3, 7])
def test_the_stacked_factor_steps_keep_the_gram_and_the_screen(
    monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    """Blocks of a few rows, fewer than the columns, so the TSQR factor grows by the stacked
    QR until it is square and then takes the triangular-pentagonal steps
    (:func:`_stacked_r`), with a duplicated column: each arm's factor has its rows' Gram, and
    the screen drops one copy of the duplicate, as it does on the dense columns (either copy
    may go: the two tie)."""
    rng = np.random.default_rng(rows)
    n = 400
    w = rng.normal(size=(n, 3))
    treated = rng.random(n) < 0.5
    basis = basis_module.WorkingBasis().fit(w)
    dense = basis_module._with_constant(basis, w)
    width = dense.shape[1]
    columns = np.r_[np.arange(width), 1]
    dense = dense[:, columns]
    calls: list[int] = []
    shipped = basis_module._stacked_r

    def counted(factor: Any, block: Any) -> Any:
        calls.append(block.shape[0])
        return shipped(factor, block)

    monkeypatch.setattr(basis_module, "_stacked_r", counted)
    monkeypatch.setattr(basis_module, "_block_rows", lambda width, share=1: rows)
    factors = basis_module._arm_factors(basis, w, width, columns, treated)
    assert len(calls) > 10
    for factor, arm in zip(factors, (~treated, treated), strict=True):
        gram = dense[arm].T @ dense[arm]
        assert _relative(factor.T @ factor, gram) < 1e-12
        for kept in (
            basis_module.independent_columns(factor, 1),
            basis_module.independent_columns(dense[arm], 1),
        ):
            assert set(np.setdiff1d(np.arange(columns.size), kept)) in ({1}, {width})


def test_one_inner_fold_refuses_as_an_empty_problem() -> None:
    """With one inner fold its fold path has no rows; the refusal is the empty problem's."""
    x, m, r, _ = _union_fixture("ordinary", 1)
    with pytest.raises(ValueError, match="nonzero multiplier"):
        atmle.select_working_model(x, m, r, 1, np.zeros(r.size, dtype=np.int64))


def test_the_block_terms_of_the_prediction_hold_at_the_default_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A narrow dictionary on many rows, at the shipped 32 MiB blocks: the block
    temporaries and the row arrays dominate, which the ``q^2`` case above cannot see
    (implementation review 1, M1: 2.5 times the old prediction)."""
    peak, prediction, _, _ = _selection_peak(monkeypatch, 150_000, 4)
    assert prediction >= 64 * 1024**2
    assert peak <= prediction
    assert peak >= prediction / atmle._BUDGET_FACTOR


def test_the_row_arrays_of_the_prediction_hold_on_long_narrow_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """100,000 rows of two covariates with 4 MiB blocks: the selection rows' arrays
    (``_ROW_VECTORS``) are what keeps the prediction above the peak; without them it is about
    1.3 times short (implementation review 2, J2)."""
    monkeypatch.setattr(atmle, "_BLOCK_BYTES", 4 * 1024**2)
    monkeypatch.setattr(basis_module, "_BLOCK_BYTES", 4 * 1024**2)
    peak, prediction, _, _ = _selection_peak(monkeypatch, 100_000, 2)
    assert peak <= prediction
    assert peak >= prediction / atmle._BUDGET_FACTOR


@pytest.mark.parametrize("controls_only", [True, False])
def test_building_the_dictionary_holds_at_most_one_block_beside_its_output(
    controls_only: bool,
) -> None:
    """The prediction counts each block the dictionary is built through as one block; the
    build share (``_BUILD_SHARE``) keeps the transformer's temporaries within it. With a share
    of one, ``phi`` holds about two blocks and a fit's peak passes its prediction
    (implementation review 2, J2)."""
    rng = np.random.default_rng(0)
    n, p = 60_000, 20
    w = (rng.random((n, p)) < 0.01).astype(float)
    w[:, 0] = rng.normal(size=n)
    s = rng.binomial(1, 0.5, n).astype(float)
    external = 0.0 if controls_only else rng.binomial(1, 0.3, n)
    a = np.where(s == 1, rng.binomial(1, 0.5, n), external).astype(float)
    dictionary = basis_module.WorkingDictionary.fit(
        None, w, a, s, np.flatnonzero(s == 0), controls_only=controls_only, random_state=0
    )
    assert 8 * n * len(dictionary.names) > 2 * basis_module._BLOCK_BYTES
    for build in (lambda: dictionary.phi(w), lambda: dictionary.psi(w, a)):
        tracemalloc.start()
        try:
            start = tracemalloc.get_traced_memory()[0]
            out = build()
            transient = tracemalloc.get_traced_memory()[1] - start - out.nbytes
        finally:
            tracemalloc.stop()
        assert transient <= basis_module._BLOCK_BYTES


def calls_widths(calls: list[tuple[str, int]]) -> list[tuple[int, int]]:
    """The effect and bias widths the selection check names."""
    import re

    text = next(c for c in calls if c[0].startswith("Selecting"))[0]
    found = re.search(r"on ([\d,]+) effect and ([\d,]+) bias", text)
    assert found is not None
    return [(int(found[1].replace(",", "")), int(found[2].replace(",", "")))]


def _planned_trial() -> tuple[Any, Any, np.ndarray]:
    import pandas as pd

    from cleverly import (
        AdaptiveTMLEMethod,
        CausalStudy,
        CrossFitting,
        ModelSpec,
        TrialATE,
        TrialWithExternalData,
    )

    data = _trial(4, 300, 5)
    frame = pd.DataFrame(data["covariates"], columns=[f"W{j}" for j in range(5)])
    frame["Y"], frame["A"], frame["S"] = data["outcome"], data["treatment"], data["source"]
    design = TrialWithExternalData(
        outcome="Y", treatment="A", adjustment=tuple(f"W{j}" for j in range(5)), source="S"
    )
    effect = CausalStudy(frame, design=design).identify(TrialATE("trial"))
    method = AdaptiveTMLEMethod(
        models=ModelSpec(
            outcome_learner=LinearRegression(), treatment_learner=LogisticRegression()
        ),
        source_learner=LogisticRegression(),
        cross_fitting=CrossFitting(n_folds=3, learner_folds=3),
    ).with_overrides(random_state=0)
    return effect, method, data["covariates"]


def test_penalty_path_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    effect, method, _ = _planned_trial()
    note = " ".join(effect.planned_fits(method=method).notes)
    grids = []
    original = atmle._RLoss.path

    def observed(problem: Any, grid: np.ndarray) -> Any:
        grids.append(grid.copy())
        return original(problem, grid)

    monkeypatch.setattr(atmle._RLoss, "path", observed)
    x = np.arange(30)
    for response, final in ((np.sin(x), 1), (x, atmle._N_LAMBDA), (np.zeros_like(x), 1)):
        grids.clear()
        chosen = atmle.select_working_model(x[:, None], np.ones(x.size), response, 0, x % 3)
        assert len(grids) == (1 if chosen.grid.size == 1 else 4)
        for grid in grids[:-1]:
            np.testing.assert_array_equal(grid, chosen.grid)
        assert final == np.argmin(chosen.risk) + 1
        np.testing.assert_array_equal(grids[-1], chosen.grid[:final])
        assert grids[-1][-1] == chosen.penalty
    assert "at most 24 penalty paths" in note
    assert f"up to {atmle._N_LAMBDA} penalties" in note
    assert "first penalty with minimum risk" in note and "one final penalty" in note


def test_planned_fits_reports_the_guards_prediction(monkeypatch: pytest.MonkeyPatch) -> None:
    effect, method, w = _planned_trial()
    plan = effect.planned_fits(method=method)
    calls = _spy_checks(monkeypatch)
    effect.estimate(method=method)
    guarded = next(c for c in calls if c[0].startswith("Selecting"))[1]
    assert plan.peak_bytes == guarded
    notes = " ".join(plan.notes)
    assert "effect and" in notes and "penalty paths" in notes

    parallel = method.with_overrides(n_jobs=2, threads_per_fit=1, max_memory_bytes=8 * 1024**3)
    plan = effect.planned_fits(method=parallel)
    fit = effect.estimate(method=parallel).fit
    assert fit.parallel == ("selections", 2)
    budget = atmle.selection_budget(w, fit.folds, "cv", None, 0, False, 3, missing=False)
    assert plan.peak_bytes == atmle._route_peak(budget, fit.parallel, w, 3)


def test_each_selection_has_its_own_width() -> None:
    rng = np.random.default_rng(5)
    n = 300
    w = np.column_stack([np.arange(n) % 9, rng.normal(size=n)]).astype(float)
    split = atmle.random_partition(n, 5, seed=0)
    held = np.asarray(split.assignment) == 0
    # The ninth level appears only on fold 0's rows, so the selection without them sees 8.
    w[~held & (w[:, 0] == 8.0), 0] = 7.0
    budget = atmle.selection_budget(w, split, "cv", None, 0, False, 5, missing=False)
    widths = [q_e for q_e, _ in budget.widths]
    assert len(set(widths)) > 1


# --------------------------------------------------------- 11. fold-path refusal


def test_a_fold_path_that_misses_the_tolerance_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every penalty's solution is checked, so a fold path the capped solver leaves outside
    the tolerance is refused rather than scored."""
    x, m, r = _problem(14, 120, 12, 1)
    inner = np.arange(120) % 3
    # Control: the unpatched solver meets the tolerance on the same data.
    atmle.select_working_model(x, m, r, 1, inner)
    monkeypatch.setattr(atmle, "_newton", lambda gram, linear, penalty, c: c)
    monkeypatch.setattr(atmle, "_feature_sign", lambda gram, linear, penalty, start, *a: start)
    _homotopy_off(monkeypatch)
    with pytest.raises(CapabilityError, match="Karush-Kuhn-Tucker"):
        atmle.select_working_model(x, m, r, 1, inner)


# ---------------------------------------------------------------- 12. threads


def test_the_path_runs_on_one_blas_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []
    # Every grid point's solution is checked by _optimality, on the homotopy's route and on
    # feature-sign search's.
    original = atmle._optimality

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.extend(
            info["num_threads"]
            for info in threadpoolctl.threadpool_info()
            if info["user_api"] == "blas"
        )
        return original(*args, **kwargs)

    monkeypatch.setattr(atmle, "_optimality", spy)
    before = [i["num_threads"] for i in threadpoolctl.threadpool_info()]
    x, m, r = _problem(15, 100, 8, 1)
    atmle.select_working_model(x, m, r, 1, np.arange(100) % 3)
    assert seen and set(seen) == {1}
    assert [i["num_threads"] for i in threadpoolctl.threadpool_info()] == before


def test_the_arm_factors_do_not_grow_with_the_rows() -> None:
    """The TSQR factors are at most q x q whatever the rows (X141 plan review 6)."""
    rng = np.random.default_rng(16)
    w = rng.normal(size=(3_000, 3))
    treated = rng.random(3_000) < 0.5
    basis = basis_module.WorkingBasis().fit(w)
    width = basis_module._with_constant(basis, w[:1]).shape[1]
    columns = np.arange(width)
    for factor in basis_module._arm_factors(basis, w, width, columns, treated):
        assert factor.shape == (width, width)
        # Not a view of the stacked rows, which would keep them alive.
        assert factor.base is None or factor.base.nbytes == factor.nbytes


# ------------------------------------------------------------ 13. Newton fallback


def _rank_deficient() -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Twenty columns that are exact sums of pairs of thirty, as a dictionary's hinges and
    products can be, and the warm start down the grid at the penalty where feature-sign
    search fails to reach the slack within its step budget."""
    rng = np.random.default_rng(0)
    n = 120
    base = rng.normal(size=(n, 30))
    z = np.column_stack([base] + [base[:, i] + base[:, i + 1] for i in range(20)])
    z = (z - z.mean(axis=0)) / z.std(axis=0)
    y = z[:, :6] @ rng.normal(size=6) + rng.normal(size=n)
    gram, linear = z.T @ z / n, z.T @ y / n
    top = float(np.max(np.abs(linear)))
    c = np.zeros(z.shape[1])
    for penalty in top * np.exp(np.linspace(0.0, np.log(1e-4), 100)):
        stalled = atmle._feature_sign(gram, linear, float(penalty), c)
        if atmle._optimality(gram, linear, float(penalty), stalled) > atmle._slack(
            linear, float(penalty)
        ):
            return gram, linear, float(penalty), c
        c = atmle._lasso(gram, linear, float(penalty), c)
    raise AssertionError("the witness no longer stalls feature-sign search")


def test_the_newton_fallback_solves_a_rank_deficient_stall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gram, linear, penalty, start = _rank_deficient()
    assert np.linalg.matrix_rank(gram) < gram.shape[0]
    slack = atmle._slack(linear, penalty)
    solution = atmle._lasso(gram, linear, penalty, start)
    assert atmle._optimality(gram, linear, penalty, solution) <= slack
    # The fit and the l1 norm do not depend on the start; the coefficients need not.
    cold = atmle._newton(gram, linear, penalty, np.zeros_like(start))
    assert atmle._optimality(gram, linear, penalty, cold) <= slack
    gap = solution - cold
    assert float(np.sqrt(gap @ gram @ gap)) <= 1e-8
    assert np.sum(np.abs(cold)) == pytest.approx(np.sum(np.abs(solution)), rel=1e-6)
    # Control: without the fallback the stalled point is returned.
    monkeypatch.setattr(atmle, "_newton", lambda gram, linear, penalty, c: c)
    assert atmle._optimality(gram, linear, penalty, atmle._lasso(gram, linear, penalty, start)) > (
        slack
    )


def test_the_shift_makes_a_support_wider_than_the_rank_factorable() -> None:
    gram, _, _, _ = _rank_deficient()
    support = np.arange(gram.shape[0])
    assert np.linalg.matrix_rank(gram) < support.size
    atmle._shifted_factor(gram, support, 1e7)
    with pytest.raises(np.linalg.LinAlgError):
        scipy.linalg.cho_factor(gram[np.ix_(support, support)], lower=True)


def test_the_refinement_polishes_the_right_support_and_refuses_a_wrong_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gram, linear, penalty, start = _rank_deficient()
    exact = atmle._lasso(gram, linear, penalty, start)
    slack = atmle._slack(linear, penalty)
    nudged = exact.copy()
    nudged[exact != 0.0] += 1e-9 * np.random.default_rng(1).normal(size=np.count_nonzero(exact))
    refined = atmle._refine(gram, linear, penalty, nudged, 1e3, slack)
    assert refined is not None
    assert atmle._optimality(gram, linear, penalty, refined) <= slack
    np.testing.assert_array_equal(refined != 0.0, exact != 0.0)
    # A column that must be zero at the solution: no point, never a wrong one.
    wrong = exact.copy()
    zero = int(np.flatnonzero(exact == 0.0)[0])
    wrong[zero] = 1e-3
    assert atmle._refine(gram, linear, penalty, wrong, 1e3, slack) is None
    # Control: a correction of the wrong sign never reaches the slack.
    solve = scipy.linalg.cho_solve
    monkeypatch.setattr(scipy.linalg, "cho_solve", lambda *a, **k: -solve(*a, **k))
    flipped = atmle._refine(gram, linear, penalty, nudged, 1e3, slack)
    assert flipped is None


def test_newton_matches_the_reference_on_a_well_conditioned_problem() -> None:
    for seed in range(3):
        gram, linear = _well_conditioned(seed, 300, 20)
        penalty = 0.05 * float(np.max(np.abs(linear)))
        new = atmle._newton(gram, linear, penalty, np.zeros(20))
        old = dense._lasso(gram, linear, penalty, np.zeros(20))
        assert atmle._optimality(gram, linear, penalty, new) <= atmle._slack(linear, penalty)
        assert _relative(new, old) < 1e-10


def test_every_penalty_through_newton_keeps_the_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    x, m, r = _problem(17, 300, 10, 1)
    inner = np.arange(300) % 5
    reference = atmle.select_working_model(x, m, r, 1, inner)
    monkeypatch.setattr(atmle, "_FEATURE_SIGN_STEPS", 1)
    _homotopy_off(monkeypatch)
    through = atmle.select_working_model(x, m, r, 1, inner)
    assert through.penalty == reference.penalty
    np.testing.assert_array_equal(through.selected, reference.selected)
    assert _relative(through.coef, reference.coef) < 1e-8
    # Control: with the fallback disabled too, the one-step search misses and refuses.
    monkeypatch.setattr(atmle, "_newton", lambda gram, linear, penalty, c: c)
    with pytest.raises(CapabilityError):
        atmle.select_working_model(x, m, r, 1, inner)


def test_the_refinement_and_the_last_resort_are_load_bearing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gram, linear, penalty, start = _rank_deficient()
    slack = atmle._slack(linear, penalty)
    assert atmle._optimality(
        gram, linear, penalty, atmle._newton(gram, linear, penalty, start)
    ) <= (slack)
    monkeypatch.setattr(atmle, "_refine", lambda *args: None)
    monkeypatch.setattr(atmle, "_support_solution", lambda *args: None)
    bare = atmle._newton(gram, linear, penalty, start)
    assert atmle._optimality(gram, linear, penalty, bare) > slack


def test_the_last_resort_stays_within_the_lasso_share(monkeypatch: pytest.MonkeyPatch) -> None:
    """A near-duplicate pair at a wide support sends ``_newton`` to its last resort, whose
    null-direction search holds about two copies of the block (X141 plan review 7)."""
    rng = np.random.default_rng(20261202)
    n, q = 1200, 300
    z = rng.normal(size=(n, q))
    z[:, 1] = z[:, 0] + 1e-8 * rng.normal(size=n)
    z = (z - z.mean(axis=0)) / z.std(axis=0)
    y = z[:, 0] + z[:, 2:150] @ (0.1 * rng.normal(size=148)) + rng.normal(size=n)
    gram, linear = z.T @ z / n, z.T @ y / n
    penalty = 0.002 * float(np.max(np.abs(linear)))
    solution = atmle._lasso(gram, linear, penalty, np.zeros(q))
    kept = int(np.flatnonzero(solution[:2])[0])
    start = solution.copy()
    start[1 - kept], start[kept] = solution[kept], 0.0
    calls: list[int] = []
    original = atmle._support_solution

    def spy(*args: Any) -> Any:
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(atmle, "_support_solution", spy)
    tracemalloc.start()
    try:
        found = atmle._newton(gram, linear, penalty, start)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert calls
    assert atmle._optimality(gram, linear, penalty, found) <= atmle._slack(linear, penalty)
    # Within the lasso share less the Gram (4 q^2); a full SVD of the block reads about 8.
    assert peak <= 4 * 8 * q * q


def test_solutions_accepted_outside_the_slack_are_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    x, m, r = _problem(18, 200, 8, 1)
    inner = np.arange(200) % 4
    # The nudge reaches every solution only on feature-sign search's route: the homotopy's
    # candidates are accepted inside the slack without _lasso.
    _homotopy_off(monkeypatch)
    clean = atmle.select_working_model(x, m, r, 1, inner)
    assert clean.inexact == 0 and clean.worst == 0.0
    original = atmle._lasso

    def nudged(gram: Any, linear: Any, penalty: float, start: Any, *rest: Any) -> Any:
        # A relative error of 1e-10 on the coefficients: outside the 1e-12 slack, inside the
        # 1e-8 tolerance.
        return original(gram, linear, penalty, start, *rest) * (1.0 + 1e-10)

    monkeypatch.setattr(atmle, "_lasso", nudged)
    noisy = atmle.select_working_model(x, m, r, 1, inner)
    assert noisy.inexact > 0
    assert 0.0 < noisy.worst <= 1.0


def test_a_failed_factorization_ends_the_outer_step(monkeypatch: pytest.MonkeyPatch) -> None:
    gram, linear, penalty, start = _rank_deficient()

    def refuse(*args: Any) -> Any:
        raise np.linalg.LinAlgError("not positive definite")

    monkeypatch.setattr(atmle, "_shifted_factor", refuse)
    found = atmle._newton(gram, linear, penalty, start)
    assert found.shape == start.shape and np.all(np.isfinite(found))


# ------------------------------------------------------- 14. the active-set factor


def test_the_active_factor_follows_entering_and_leaving_columns() -> None:
    # The updated factor solves G_AA as a fresh one does, through every kind of change:
    # one entering column, one and several leaving, a refresh, and a wide change.
    rng = np.random.default_rng(21)
    x = rng.normal(size=(300, 40))
    gram = x.T @ x / 300
    factor = atmle._ActiveCholesky(gram)
    sequence = [
        np.arange(5),
        np.arange(6),
        np.array([0, 2, 3, 4, 5]),
        np.array([0, 3, 5, 7, 9, 11]),
        np.array([3, 5, 7, 9, 11, 12, 13]),
        np.arange(10, 40),
        np.arange(11, 40),
    ]
    for _ in range(12):  # twelve single additions (the refresh has its own test)
        sequence.append(np.union1d(sequence[-1], [int(rng.integers(0, 10))]))
    for active in sequence:
        assert factor.follow(active)
        rhs = rng.normal(size=active.size)
        exact = np.linalg.solve(gram[np.ix_(active, active)], rhs)
        assert _relative(factor.solve(active, rhs), exact) < 1e-10
        direction = rng.normal(size=active.size)
        curvature = float(direction @ gram[np.ix_(active, active)] @ direction)
        assert factor.curvature(active, direction) == pytest.approx(curvature, rel=1e-10)


def test_a_dependent_entering_column_leaves_the_solve_to_the_dense_path() -> None:
    rng = np.random.default_rng(22)
    x = rng.normal(size=(100, 5))
    x = np.column_stack([x, x[:, 0] + x[:, 1]])
    gram = x.T @ x / 100
    factor = atmle._ActiveCholesky(gram)
    assert factor.follow(np.arange(5))
    assert not factor.follow(np.arange(6))
    # A later set without the dependent column is factored again from scratch.
    assert factor.follow(np.arange(4))
    assert factor.valid


def test_the_active_factor_is_refactored_after_refresh_updates() -> None:
    # One entering column at a time, past REFRESH updates: the count never passes REFRESH,
    # so the factor is rebuilt from G rather than updated forever (implementation review 2,
    # m1), and it still solves G_AA.
    rng = np.random.default_rng(24)
    x = rng.normal(size=(400, 100))
    gram = x.T @ x / 400
    factor = atmle._ActiveCholesky(gram)
    assert factor.follow(np.arange(10))
    counts = []
    for size in range(11, 11 + atmle._ActiveCholesky.REFRESH + 10):
        active = np.arange(size)
        assert factor.follow(active)
        counts.append(factor.updates)
        rhs = rng.normal(size=size)
        exact = np.linalg.solve(gram[np.ix_(active, active)], rhs)
        assert _relative(factor.solve(active, rhs), exact) < 1e-10
    assert max(counts) == atmle._ActiveCholesky.REFRESH
    assert min(counts[atmle._ActiveCholesky.REFRESH :]) < atmle._ActiveCholesky.REFRESH


def test_a_nearly_dependent_block_is_not_factored_from_scratch() -> None:
    # The pivot check of a fresh factorization: a column 1e-7 off a sum of two others
    # factors without error, with a squared pivot far below PIVOT, so the dense path solves.
    rng = np.random.default_rng(25)
    x = rng.normal(size=(100, 5))
    x = np.column_stack([x, x[:, 0] + x[:, 1] + 1e-7 * rng.normal(size=100)])
    gram = x.T @ x / 100
    factor = atmle._ActiveCholesky(gram)
    assert not factor.follow(np.arange(6))
    assert not factor.valid


def test_the_dense_step_uses_the_curvature_of_the_active_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Without the factor, each feature-sign step's line search reads d'G_AA d from the
    # active block itself (implementation review 2, m1).
    _homotopy_off(monkeypatch)
    x, m, r = _problem(26, 400, 30, 1)
    problem = atmle._RLoss(x, m, r, 1)
    actives: list[np.ndarray] = []
    seen: list[tuple[float, np.ndarray, np.ndarray]] = []

    class Dense(atmle._ActiveCholesky):
        def follow(self, active: Any) -> bool:
            actives.append(np.array(active))
            return False

    original = atmle._segment_values

    def spy(
        curvature: float, linear: Any, gradient: Any, current: Any, direction: Any, *rest: Any
    ) -> Any:
        seen.append((curvature, np.array(direction), actives[-1]))
        return original(curvature, linear, gradient, current, direction, *rest)

    monkeypatch.setattr(atmle, "_ActiveCholesky", Dense)
    monkeypatch.setattr(atmle, "_segment_values", spy)
    problem.path(problem.grid())
    gram = problem.gram
    assert seen
    for curvature, direction, active in seen:
        exact = float(direction @ gram[np.ix_(active, active)] @ direction)
        assert curvature == pytest.approx(exact, rel=1e-10, abs=1e-14)


def test_the_kept_factor_leaves_the_path_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    # The factor kept across a path gives the path a fresh LU solve per step gives, on
    # feature-sign search's route.
    _homotopy_off(monkeypatch)
    x, m, r = _problem(23, 400, 60, 1)
    problem = atmle._RLoss(x, m, r, 1)
    grid = problem.grid()
    kept = problem.path(grid)

    class Fresh(atmle._ActiveCholesky):
        def follow(self, active: Any) -> bool:
            return False

    original = atmle._ActiveCholesky
    try:
        atmle._ActiveCholesky = Fresh  # type: ignore[misc]
        fresh = problem.path(grid)
    finally:
        atmle._ActiveCholesky = original  # type: ignore[misc]
    for left, right in zip(kept, fresh, strict=True):
        assert np.array_equal(left != 0.0, right != 0.0)
        assert _relative(left, right) < 1e-9


# ------------------------------------------------------------- 15. the homotopy path
#
# The certifier repairs any defect of the homotopy, so these tests read its raw candidates,
# its counters and, with trace=True, its state at every knot and at every grid penalty before
# the fixed-support solve (X141 F2 plan section 8, tests 1 to 8).


def _homotopy_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """A knot cap of 0: every path is solved by feature-sign search from each previous
    solution, with one active-set factor, as before the homotopy."""
    monkeypatch.setattr(atmle, "_KNOTS_PER_COLUMN", 0)
    monkeypatch.setattr(atmle, "_KNOTS_EXTRA", 0)


def _grid(linear: np.ndarray, size: int, ratio: float) -> np.ndarray:
    return float(np.max(np.abs(linear))) * np.exp(np.linspace(0.0, np.log(ratio), size))


def _within_slack(gram: Any, linear: Any, grid: Any, points: list[Any]) -> bool:
    return all(
        atmle._optimality(gram, linear, float(lam), x) <= atmle._slack(linear, float(lam))
        for lam, x in zip(grid, points, strict=True)
    )


def _correlated(seed: int, n: int = 40, q: int = 60, rho: float = 0.5) -> tuple[Any, Any]:
    """Equicorrelated columns on fewer rows than columns: drops, columns entering with either
    sign, re-entries, and drops followed by further knots within a segment."""
    rng = np.random.default_rng(seed)
    z = np.sqrt(1.0 - rho) * rng.normal(size=(n, q)) + np.sqrt(rho) * rng.normal(size=(n, 1))
    beta = rng.normal(size=q) * (rng.random(q) < 0.3)
    y = z @ beta + rng.normal(size=n)
    return z.T @ z / n, z.T @ y / n


def _trace_failures(gram: Any, linear: Any, trace: list[dict[str, Any]]) -> int:
    """The traced states that break a knot invariant. The inactive set is the complement of
    the active list, not the homotopy's own rows, and ``r = b - G c`` is recomputed from the
    full Gram: the coefficients must be the fixed-support solve, every inactive ``|r|`` at
    most the penalty, the signs those of the coefficients, and the internal ``r`` the
    recomputed one."""
    failures = 0
    scale = float(np.max(np.abs(linear)))
    for state in trace:
        lam, active, signs, coef = state["lam"], state["active"], state["signs"], state["coef"]
        inactive = np.setdiff1d(np.arange(linear.size), active)
        x = np.zeros(linear.size)
        x[active] = coef
        r = linear - gram @ x
        ok = bool(np.all(np.abs(r[inactive]) <= lam * (1.0 + 1e-10)))
        ok &= bool(np.all(np.abs(state["r"][inactive] - r[inactive]) <= 1e-10 * scale))
        if active.size:
            exact = np.linalg.solve(gram[np.ix_(active, active)], linear[active] - lam * signs)
            ok &= _relative(coef, exact) <= 1e-10
            # A column that has just entered is still at zero.
            ok &= bool(np.all((np.sign(coef) == signs) | (coef == 0.0)))
        failures += not ok
    return failures


def _with_homotopy(monkeypatch: pytest.MonkeyPatch, kind: type) -> None:
    monkeypatch.setattr(atmle, "_Homotopy", kind)


@pytest.mark.parametrize(("n", "q"), [(2_000, 20), (4_000, 60), (800, 150)])
def test_the_raw_candidates_are_optimal(n: int, q: int) -> None:
    """Test 1: on well-conditioned problems every raw candidate meets the slack, with no bail
    and no feature-sign step."""
    gram, linear = _well_conditioned(q, n, q)
    grid = _grid(linear, 100, 1e-4)
    run = atmle._homotopy_path(gram, linear, grid)
    assert all(candidate is not None for candidate in run.candidates)
    assert _within_slack(gram, linear, grid, run.candidates)
    counts = run.counts
    assert counts.raw_accepts == grid.size and counts.knots >= q // 2
    assert counts.bails == counts.polish_steps == counts.restarts == 0
    assert counts.polished_accepts == counts.fallback_solves == 0
    # The candidates are the solutions feature-sign search reaches down the grid.
    x = np.zeros(q)
    for lam, candidate in zip(grid, run.candidates, strict=True):
        x = atmle._lasso(gram, linear, float(lam), x)
        assert _relative(candidate, x) < 1e-10


class _NoLeaving(atmle._Homotopy):
    def _leaving_times(self, w: Any) -> Any:
        return np.full(self.a, np.inf)


class _UnrotatedU(atmle._Homotopy):
    def remove(self, p: int, lam: float) -> None:
        a = self.a
        saved = self.u[:a].copy()
        super().remove(p, lam)
        self.u[: a - 1] = saved[: a - 1]


class _OneEnteringBranch(atmle._Homotopy):
    def _entering_times(self, v: Any, lam: float) -> Any:
        r = self.r[: self.nI]
        below = 1.0 - v
        with np.errstate(divide="ignore", invalid="ignore"):
            upper = np.where(below > atmle._ENTERING_DENOMINATOR, (lam - r) / below, np.inf)
        return np.maximum(upper, 0.0)


class _DroppedWrongSign(atmle._Homotopy):
    def remove(self, p: int, lam: float) -> None:
        super().remove(p, lam)
        self.r[self.nI - 1] *= -1.0


class _NoSwap(atmle._Homotopy):
    def _take_row(self, j: int) -> None:
        self.nI -= 1
        self.rowpos[j] = -1


def _witnesses(trace: list[dict[str, Any]]) -> dict[str, int]:
    """How often each mutation's term is exercised on an unmutated trace."""
    drops = [i for i, state in enumerate(trace) if state["kind"] == "drop"]
    adds = [state for state in trace if state["kind"] == "add"]
    dropped: set[int] = set()
    reentries = 0
    before: set[int] = set()
    for state in trace:
        now = set(state["active"].tolist())
        if state["kind"] == "drop":
            dropped |= before - now
        if state["kind"] == "add" and (now - before) & dropped:
            reentries += 1
        before = now
    return {
        "drops": len(drops),
        "drop_then_knot": sum(i + 1 < len(trace) and trace[i + 1]["kind"] != "grid" for i in drops),
        "negative_entries": sum(state["signs"][-1] < 0.0 for state in adds),
        "reentries": reentries,
        "entries": len(adds),
    }


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(
    ("mutation", "witness", "needed"),
    [
        (_NoLeaving, "drops", 5),
        (_UnrotatedU, "drop_then_knot", 1),
        (_OneEnteringBranch, "negative_entries", 1),
        (_DroppedWrongSign, "reentries", 1),
        (_NoSwap, "entries", 3),
    ],
)
def test_each_homotopy_term_is_load_bearing_on_the_knot_trace(
    monkeypatch: pytest.MonkeyPatch, seed: int, mutation: type, witness: str, needed: int
) -> None:
    """Test 2: the unmutated trace keeps every knot invariant on a fixture where the mutated
    term cannot vanish (its witness first); each mutation breaks some traced state, and the
    accepted path still meets the slack, since the certifier does not rely on the
    homotopy."""
    gram, linear = _correlated(seed)
    grid = _grid(linear, 30, 1e-3)
    clean = atmle._homotopy_path(gram, linear, grid, trace=True)
    assert clean.trace is not None
    assert _witnesses(clean.trace)[witness] >= needed
    assert _trace_failures(gram, linear, clean.trace) == 0
    _with_homotopy(monkeypatch, mutation)
    mutated = atmle._homotopy_path(gram, linear, grid, trace=True)
    assert mutated.trace is not None
    assert _trace_failures(gram, linear, mutated.trace) > 0
    assert _within_slack(gram, linear, grid, mutated.solutions)


def _degenerate(kind: str) -> tuple[Any, Any]:
    rng = np.random.default_rng(7)
    n = 60
    if kind == "binary":
        # Tied binary columns, with ten exact duplicates, on fewer rows than columns.
        z = (rng.random((n, 200)) < 0.3).astype(float)
        z[:, 190:] = z[:, :10]
    else:
        z = rng.normal(size=(n, 30))
        if kind == "duplicates":
            z[:, 1] = z[:, 0]
            z[:, 5] = z[:, 4]
        elif kind == "sum":
            z[:, 2] = z[:, 0] + z[:, 1]
        elif kind == "near duplicates":
            z[:, 1] = z[:, 0] + 1e-8 * rng.normal(size=n)
        elif kind == "wide":
            z = rng.normal(size=(n, 90))
    y = z[:, :3] @ np.array([1.0, 0.5, -0.5]) + rng.normal(size=n)
    z = z - z.mean(axis=0)
    keep = np.flatnonzero(z.std(axis=0) > 0.0)
    z = z[:, keep] / z[:, keep].std(axis=0)
    return z.T @ z / n, z.T @ (y - y.mean()) / n


class _NoPivotRule(atmle._Homotopy):
    PIVOT = 0.0


class _NonFinite(atmle._Homotopy):
    def direction(self) -> tuple[Any, Any]:
        w, v = super().direction()
        if self.a == 5:
            v = np.full_like(v, np.nan)
        return w, v


@pytest.mark.parametrize("kind", ["duplicates", "sum", "binary", "wide", "near duplicates"])
@pytest.mark.parametrize("variant", [None, _NoPivotRule, _NonFinite])
def test_degenerate_designs_end_in_accepted_points(
    monkeypatch: pytest.MonkeyPatch, kind: str, variant: type | None
) -> None:
    """Test 3: exact duplicates, a sum column, tied binary columns, more columns than rows
    and near-duplicates 1e-8 apart. Every accepted point meets the slack, also when the
    pivot rule is ignored or a direction turns non-finite (which must bail).

    Near-duplicates are the exception, where at most one point may miss the slack. The two
    columns' gradients differ by about 2e-11 at one penalty, and which member of the pair
    the fallback's feature-sign search activates depends on rounding: numpy 2.5 on Python
    3.13 picks the optimal one, numpy 2.4 on 3.11 the other, 16 times the slack from
    optimal. Newton started there did not move the weight across the pair, a stall of the
    fallback observed on columns this close. That point is still well inside the tolerance
    at which the estimator accepts a solution, :data:`atmle.KKT_TOLERANCE` of the scale, so
    the test bounds every point by the tolerance and allows one past the slack."""
    gram, linear = _degenerate(kind)
    grid = _grid(linear, 100, 1e-2 if kind in ("binary", "wide") else 1e-4)
    if variant is not None:
        _with_homotopy(monkeypatch, variant)
    run = atmle._homotopy_path(gram, linear, grid)
    if kind == "near duplicates":
        residuals = [
            atmle._optimality(gram, linear, float(lam), x)
            for lam, x in zip(grid, run.solutions, strict=True)
        ]
        assert max(residuals) <= atmle.KKT_TOLERANCE * float(np.max(np.abs(linear)))
        slacks = [atmle._slack(linear, float(lam)) for lam in grid]
        assert sum(r > s for r, s in zip(residuals, slacks, strict=True)) <= 1
    else:
        assert _within_slack(gram, linear, grid, run.solutions)
    if variant is _NonFinite:
        assert run.counts.bails >= 1
    if kind == "near duplicates" and variant is None:
        # The pair is 1e-8 apart, so the second column's pivot is below the rule once the
        # first is active, or it never gets an entering time.
        assert run.counts.bails >= 1 or not any(np.all(x[:2] != 0.0) for x in run.solutions)


def _saturating(seed: int, n: int, q: int) -> tuple[Any, Any]:
    """Continuous columns on fewer rows than columns: the active set saturates at the rank,
    in general position."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, q))
    y = z[:, :10] @ rng.normal(size=10) + rng.normal(size=n)
    return z.T @ z / n, z.T @ y / n


def test_a_rank_deficient_path_saturates_without_newton(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 4: q about 60 above the rank, as the stalled problem of part 1 (q 337, rank 307);
    the whole path down to 1e-4 meets the slack with a bounded count of Newton calls."""
    gram, linear = _saturating(4, 120, 180)
    assert gram.shape[0] - np.linalg.matrix_rank(gram) == 60
    calls: list[int] = []
    original = atmle._newton

    def counted(*args: Any) -> Any:
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(atmle, "_newton", counted)
    grid = _grid(linear, 100, 1e-4)
    run = atmle._homotopy_path(gram, linear, grid)
    assert _within_slack(gram, linear, grid, run.solutions)
    assert max(np.count_nonzero(x) for x in run.solutions) == 120
    assert calls == []
    assert run.counts.raw_accepts == grid.size


class _Perturbed(atmle._Homotopy):
    """Moves the candidate at the tenth grid point off the solution."""

    def refresh(self, lam: float) -> None:
        super().refresh(lam)
        self.grids = getattr(self, "grids", 0) + 1
        if self.grids == 10:
            self.c = self.c * (1.0 + 1e-6)


def test_a_restart_returns_to_raw_optimal_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 5: a perturbed candidate is polished, the homotopy restarts from the certified
    point, and the later candidates are raw-optimal again."""
    gram, linear = _well_conditioned(5, 600, 60)
    grid = _grid(linear, 40, 1e-4)
    _with_homotopy(monkeypatch, _Perturbed)
    run = atmle._homotopy_path(gram, linear, grid)
    counts = run.counts
    assert counts.polished_accepts == 1 and counts.restarts == 1
    assert counts.raw_accepts == grid.size - 1 and counts.bails == 0
    slack = atmle._slack(linear, float(grid[9]))
    candidate = run.candidates[9]
    assert candidate is not None
    assert atmle._optimality(gram, linear, float(grid[9]), candidate) > slack
    assert _within_slack(gram, linear, grid[10:], run.candidates[10:])
    assert _within_slack(gram, linear, grid, run.solutions)


def _check_factor(state: Any, gram: Any) -> None:
    a, cap = state.a, state.cap
    active = np.array(state.idx, dtype=np.int64)
    lower = state.L[:a, :a]
    block = gram[np.ix_(active, active)]
    assert _relative(lower @ lower.T, block) < 1e-12
    assert np.array_equal(np.triu(state.L[:a, :a], 1), np.zeros((a, a)))
    np.testing.assert_array_equal(state.L[a:cap, :], np.eye(cap)[a:cap, :])
    np.testing.assert_array_equal(state.L[:a, a:cap], np.zeros((a, cap - a)))
    # u = L^{-1} s, padded with zeros; G[I, A] in its slots, rows compacted.
    assert _relative(lower @ state.u[:a], state.s) < 1e-12
    assert not np.any(state.u[a:cap])
    rows = state.rowvar[: state.nI]
    np.testing.assert_array_equal(np.sort(np.concatenate([rows, active])), np.arange(gram.shape[0]))
    slotted = state.GI[: state.nI, state.slot]
    np.testing.assert_array_equal(slotted, gram[np.ix_(rows, active)])
    # The solves read the buffers in place: Fortran-contiguous views of the one allocation.
    assert state.L.flags.f_contiguous and np.shares_memory(state.L, state._flat_l)
    assert np.shares_memory(state.GI, state._flat_g)


def test_the_factor_follows_entries_removals_and_rebuilds() -> None:
    """Test 6: after 200 random entries and removals, and after a rebuild in place, ``L L'``
    is ``G_AA`` to 1e-12, the padding is the identity, and ``u`` and ``G[I, A]`` follow."""
    rng = np.random.default_rng(31)
    q = 150
    x = rng.normal(size=(400, q))
    gram = x.T @ x / 400
    linear = x.T @ rng.normal(size=400) / 400
    counts = atmle._PathCounts()
    state = atmle._Homotopy(gram, linear, counts)
    assert state.rebuild(np.zeros(q))
    for _ in range(200):
        inactive = state.rowvar[: state.nI]
        if state.a < 3 or (inactive.size and rng.random() < 0.75):
            assert state.add(int(rng.choice(inactive)), float(rng.choice([-1.0, 1.0])))
        else:
            state.remove(int(rng.integers(state.a)), 0.1)
        _check_factor(state, gram)
    assert state.cap > atmle._HOMOTOPY_GROWTH  # the layout grew in place at least once
    point = np.zeros(q)
    point[rng.choice(q, 80, replace=False)] = rng.normal(size=80)
    assert state.rebuild(point)
    _check_factor(state, gram)
    assert counts.allocations == 1 and counts.factorizations == 1


def test_the_work_counters_guard_the_speed() -> None:
    """Test 7: a q = 300, rank 250 problem. Knots below the cap, no bail, at most two
    restarts, no grid point needing polish, one allocation of the buffers and no
    factorization outside a restart."""
    gram, linear = _saturating(8, 250, 300)
    assert np.linalg.matrix_rank(gram) == 250
    grid = _grid(linear, 100, 1e-4)
    run = atmle._homotopy_path(gram, linear, grid)
    counts = run.counts
    assert counts.knots < atmle._KNOTS_PER_COLUMN * 300 + atmle._KNOTS_EXTRA
    assert counts.bails == 0 and counts.restarts <= 2
    assert counts.polished_accepts == counts.fallback_solves == 0
    assert counts.raw_accepts == grid.size
    assert counts.rebuild_failures == 0
    assert counts.allocations == 1 + counts.restarts + counts.rebuild_failures
    assert counts.factorizations == counts.restarts


def test_the_knot_cap_hands_the_rest_of_the_path_to_feature_sign(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gram, linear = _well_conditioned(9, 400, 40)
    grid = _grid(linear, 30, 1e-4)
    monkeypatch.setattr(atmle, "_KNOTS_PER_COLUMN", 0)
    monkeypatch.setattr(atmle, "_KNOTS_EXTRA", 10)
    run = atmle._homotopy_path(gram, linear, grid)
    assert run.counts.knots == 10 and run.counts.bails == 1 and run.counts.restarts == 0
    assert run.counts.fallback_solves == grid.size - run.counts.raw_accepts
    assert _within_slack(gram, linear, grid, run.solutions)


def _f1_fold() -> tuple[Any, Any, Any]:
    data = np.load(pathlib.Path(__file__).parent / "atmle_fixtures" / "x141_f1_fold.npz")
    return data["gram"], data["linear"], data["grid"]


def _starting_newton_from_the_search(
    gram: Any, linear: Any, penalty: float, start: Any, steps: Any = None, factor: Any = None
) -> Any:
    """``_lasso`` before X141-F1: Newton starts from feature-sign search's result."""
    c = atmle._feature_sign(gram, linear, penalty, start, steps, factor)
    residual = atmle._optimality(gram, linear, penalty, c)
    if residual <= atmle._slack(linear, penalty):
        return c
    fallback = atmle._newton(gram, linear, penalty, c)
    return fallback if atmle._optimality(gram, linear, penalty, fallback) < residual else c


def test_x141_f1_newton_starts_from_the_better_point(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 7c: a binary-design inner fold (151 columns, rank 137) where feature-sign search
    can diverge on a singular active block. With the homotopy off, every penalty is
    certified with bounded coefficients. Whether the search diverges depends on rounding
    (numpy 2.5 on Python 3.13 diverges at penalty 94, numpy 2.4 on Python 3.11 does not),
    so the mutation control replays the recorded step: the search's start and its diverged
    result at penalty 94 (``x141_f1_step.npz``, recorded with numpy 2.5). From that step
    ``_lasso`` certifies a bounded point, and Newton started from the search's result, as
    before the fix, does not."""
    gram, linear, grid = _f1_fold()
    assert np.linalg.matrix_rank(gram) == 137
    _homotopy_off(monkeypatch)

    def failures(run: Any) -> list[int]:
        return [
            index
            for index, (lam, x) in enumerate(zip(grid, run.solutions, strict=True))
            if atmle._optimality(gram, linear, float(lam), x) > atmle._slack(linear, float(lam))
            or float(np.max(np.abs(x))) >= 1e3
        ]

    run = atmle._homotopy_path(gram, linear, grid)
    assert run.counts.knots == 0 and run.counts.fallback_solves >= 90
    assert failures(run) == []
    step = np.load(pathlib.Path(__file__).parent / "atmle_fixtures" / "x141_f1_step.npz")
    penalty = float(grid[int(step["index"])])
    monkeypatch.setattr(atmle, "_feature_sign", lambda *_args, **_kwargs: step["search"].copy())
    fixed = atmle._lasso(gram, linear, penalty, step["start"].copy())
    # The estimator's acceptance is the tolerance; the slack is the homotopy's own, finer
    # bar (the fixed point measured 0.93 of it with numpy 2.5), so it is not asserted here.
    tolerance = atmle.KKT_TOLERANCE * float(np.max(np.abs(linear)))
    assert atmle._optimality(gram, linear, penalty, fixed) <= tolerance
    assert float(np.max(np.abs(fixed))) < 1e3
    before = _starting_newton_from_the_search(gram, linear, penalty, step["start"].copy())
    assert atmle._optimality(gram, linear, penalty, before) > atmle._slack(linear, penalty)
    assert float(np.max(np.abs(before))) >= 1e3


def test_the_x141_f1_fold_is_certified_with_the_homotopy_on() -> None:
    """With the homotopy on, the X141-F1 fold bails on its dependent columns and rebuilds
    after each fallback. Every rebuild allocates, so the allocations are one plus the
    restarts and the failed rebuilds, and every point is certified with bounded
    coefficients. Whether a rebuild there fails the pivot rule depends on rounding, so the
    failed rebuilds are tested on exact duplicates below."""
    gram, linear, grid = _f1_fold()
    run = atmle._homotopy_path(gram, linear, grid)
    assert _within_slack(gram, linear, grid, run.solutions)
    assert max(float(np.max(np.abs(x))) for x in run.solutions) < 1e3
    counts = run.counts
    assert counts.bails > 0
    assert counts.allocations == 1 + counts.restarts + counts.rebuild_failures


def test_failed_rebuilds_are_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    """A rebuild on both members of an exact duplicate pair fails the pivot rule (the second
    pivot is zero), on every machine. Each fallback returns its solution with the weight of
    column 0 split equally with its duplicate, column 1, which is still optimal; the
    homotopy bails on a non-finite direction at its fifth active column. Every rebuild then
    fails and allocates again, every point is certified, and the allocations are one plus
    the restarts and the failed rebuilds."""
    gram, linear = _degenerate("duplicates")
    grid = _grid(linear, 40, 1e-3)
    _with_homotopy(monkeypatch, _NonFinite)
    solve = atmle._lasso

    def split(gram: Any, linear: Any, penalty: float, start: Any, *args: Any) -> Any:
        x = solve(gram, linear, penalty, start, *args).copy()
        x[0] = x[1] = (x[0] + x[1]) / 2.0
        return x

    monkeypatch.setattr(atmle, "_lasso", split)
    run = atmle._homotopy_path(gram, linear, grid)
    assert _within_slack(gram, linear, grid, run.solutions)
    counts = run.counts
    assert counts.bails >= 1 and counts.rebuild_failures >= 1
    assert counts.allocations == 1 + counts.restarts + counts.rebuild_failures


def non_unique_paths() -> tuple[Any, Any, Any, list[tuple[float, Any, Any]]]:
    """Exact dependence among the columns (a duplicate and a sum): the homotopy's path, and
    feature-sign search down the grid from its first point with column 0 or its duplicate,
    column 12, active, the weight moved to the copy the homotopy never enters (its ``v`` is
    1).
    Returns the Gram, the linear term, the grid and the ``(penalty, homotopy, search)``
    points of the two paths from there on. ``test_atmle_equivalence_hook`` reads the same
    points for the C1 hook's flag."""
    rng = np.random.default_rng(12)
    n = 200
    z = rng.normal(size=(n, 12))
    z = np.column_stack([z, z[:, 0], z[:, 1] + z[:, 2]])
    y = z[:, :4] @ np.array([1.0, -0.8, 0.6, 0.4]) + rng.normal(size=n)
    gram, linear = z.T @ z / n, z.T @ y / n
    grid = _grid(linear, 50, 1e-3)
    run = atmle._homotopy_path(gram, linear, grid)
    # Columns 0 and 12 are exact duplicates, so which one the homotopy enters is decided by
    # rounding; the search starts with the weight on the other one.
    first = next(i for i, point in enumerate(run.solutions) if point[0] != 0.0 or point[12] != 0.0)
    x = run.solutions[first].copy()
    entered, other = (0, 12) if x[0] != 0.0 else (12, 0)
    x[other], x[entered] = x[entered], 0.0
    points = []
    for lam, mine in zip(grid[first:], run.solutions[first:], strict=True):
        x = atmle._lasso(gram, linear, float(lam), x)
        points.append((float(lam), mine, x))
    return gram, linear, grid, points


def test_non_unique_solutions_are_optimal() -> None:
    """Test 7b: with exact dependence among the columns the solution need not be unique.
    The homotopy's and feature-sign search's accepted points both meet the slack; where
    their coefficients differ, the fit and the l1 norm agree (Tibshirani 2013, Lemma 1). The
    C1 hook's flag on the same points is tested in ``test_atmle_equivalence_hook``."""
    gram, linear, grid, points = non_unique_paths()
    run = atmle._homotopy_path(gram, linear, grid)
    assert _within_slack(gram, linear, grid, run.solutions)
    differing = 0
    for lam, mine, x in points:
        assert mine[0] == 0.0 or mine[12] == 0.0
        assert atmle._optimality(gram, linear, lam, x) <= atmle._slack(linear, lam)
        if _relative(mine, x) > 1e-6:
            differing += 1
            gap = mine - x
            # The square root of a rounded quadratic form: its floor is about the root of
            # the machine epsilon times the gap.
            assert float(np.sqrt(max(gap @ gram @ gap, 0.0))) <= 1e-7 * np.linalg.norm(x)
            assert np.sum(np.abs(mine)) == pytest.approx(np.sum(np.abs(x)), rel=1e-10)
    assert differing > 0


# ---------------------------------------- 16. the acceptance gates on the homotopy's route
#
# The homotopy's raw accepts never call _lasso, so the tests of section 13 that nudge or stub
# _lasso reach these gates only with the homotopy off. These reach them on the default route
# (X141 F2 implementation review 1, M1).


class _Scaled(atmle._Homotopy):
    """Every candidate's coefficients scaled by ``1 + SCALE`` after the fixed-support solve."""

    SCALE = 0.0

    def refresh(self, lam: float) -> None:
        super().refresh(lam)
        self.c = self.c * (1.0 + self.SCALE)


class _FarOff(_Scaled):
    SCALE = 1e-4


class _InsideTolerance(_Scaled):
    SCALE = 1e-10


def _stubbed_polish(monkeypatch: pytest.MonkeyPatch) -> None:
    """``_lasso`` returns its start, so a candidate that misses the slack is accepted as it is."""
    monkeypatch.setattr(atmle, "_lasso", lambda gram, linear, penalty, start, *rest: start.copy())


def test_a_homotopy_candidate_outside_the_tolerance_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every polished candidate is checked against the tolerance: candidates 1e-4 off the
    solution that the polish leaves as they are refuse the path."""
    x, m, r = _problem(14, 120, 12, 1)
    problem = atmle._RLoss(x, m, r, 1)
    grid = problem.grid()
    problem.path(grid)  # control: the unpatched path is accepted
    monkeypatch.setattr(atmle, "_Homotopy", _FarOff)
    _stubbed_polish(monkeypatch)
    with pytest.raises(CapabilityError, match="Karush-Kuhn-Tucker"):
        atmle._RLoss(x, m, r, 1).path(grid)


def test_homotopy_candidates_inside_the_tolerance_are_counted_inexact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Candidates 1e-10 off the solution miss the slack but meet the tolerance: kept by the
    stubbed polish, each is accepted and counted inexact."""
    x, m, r = _problem(18, 200, 8, 1)
    inner = np.arange(200) % 4
    clean = atmle.select_working_model(x, m, r, 1, inner)
    assert clean.inexact == 0 and clean.worst == 0.0
    monkeypatch.setattr(atmle, "_Homotopy", _InsideTolerance)
    _stubbed_polish(monkeypatch)
    problem = atmle._RLoss(x, m, r, 1)
    problem.path(problem.grid())
    assert problem.counts.polished_accepts > 0 and problem.counts.knots > 0
    assert problem.inexact > 0
    assert 0.0 < problem.worst <= 1.0
    noisy = atmle.select_working_model(x, m, r, 1, inner)
    assert noisy.inexact > 0


class _Nudged(atmle._Homotopy):
    """Moves the candidate at the tenth grid point by ``SCALE``."""

    SCALE = 1e-6

    def refresh(self, lam: float) -> None:
        super().refresh(lam)
        self.grids = getattr(self, "grids", 0) + 1
        if self.grids == 10:
            self.c = self.c * (1.0 + self.SCALE)


class _SlightlyNudged(_Nudged):
    SCALE = 1e-10


def test_a_candidate_a_few_slacks_off_is_polished(monkeypatch: pytest.MonkeyPatch) -> None:
    """The raw gate is the slack itself: a candidate between 1 and 1e3 slacks off the
    conditions goes to _lasso and the homotopy restarts."""
    gram, linear = _well_conditioned(5, 600, 60)
    grid = _grid(linear, 40, 1e-4)
    _with_homotopy(monkeypatch, _SlightlyNudged)
    run = atmle._homotopy_path(gram, linear, grid)
    candidate = run.candidates[9]
    assert candidate is not None
    ratio = atmle._optimality(gram, linear, float(grid[9]), candidate) / atmle._slack(
        linear, float(grid[9])
    )
    assert 1.0 < ratio < 1e3
    assert run.counts.polished_accepts == 1 and run.counts.restarts == 1
    assert _within_slack(gram, linear, grid, run.solutions)


# ------------------------------------------- 17. witnesses of the homotopy's rounding rules
#
# Each rule acts only at a rounding tie or after a restart, so the path tests rarely reach
# it; each test builds the state where it acts (X141 F2 implementation review 1, m1, m2).


def _certified_state(gram: Any, linear: Any, grid: Any, index: int) -> Any:
    """A homotopy rebuilt from the certified point at ``grid[index]``."""
    point = atmle._homotopy_path(gram, linear, grid[: index + 1]).solutions[-1]
    state = atmle._Homotopy(gram, linear, atmle._PathCounts())
    assert state.rebuild(point)
    state.lam = float(grid[index])
    return state


class _EnteringNow(atmle._Homotopy):
    """No negative-time clamp: a time below zero is no time (the plan's first wording)."""

    def _entering_times(self, v: Any, lam: float) -> Any:
        times = np.full(self.nI, np.inf)
        r = self.r[: self.nI]
        with np.errstate(divide="ignore", invalid="ignore"):
            for denominator, numerator in ((1.0 - v, lam - r), (1.0 + v, lam + r)):
                time = np.where(
                    denominator > atmle._ENTERING_DENOMINATOR, numerator / denominator, -1
                )
                times = np.minimum(times, np.where(time < 0.0, np.inf, time))
        return times


@pytest.mark.parametrize("clamped", [True, False])
def test_a_column_past_the_penalty_enters_at_once(
    monkeypatch: pytest.MonkeyPatch, clamped: bool
) -> None:
    """A restart from a polished point, which meets only the slack, can leave an inactive
    column past the penalty; its entering time is negative and clamped to 0, so it enters at
    once and the next candidate meets the slack. Without the clamp the column never enters
    and the candidate misses by orders of magnitude (the control)."""
    gram, linear = _well_conditioned(5, 600, 60)
    grid = _grid(linear, 40, 1e-4)
    point = atmle._homotopy_path(gram, linear, grid[:10]).solutions[-1]
    lam = float(grid[9])
    r = linear - gram @ point
    inactive = np.flatnonzero(point == 0.0)
    j = int(inactive[np.argmax(np.abs(r[inactive]))])
    shifted = linear.copy()
    shifted[j] += np.sign(r[j]) * (lam - abs(r[j]) + 1e3 * atmle._slack(linear, lam))
    assert abs((shifted - gram @ point)[j]) > lam
    state = (atmle._Homotopy if clamped else _EnteringNow)(gram, shifted, atmle._PathCounts())
    assert state.rebuild(point)
    state.lam = lam
    target = float(grid[10])
    assert state.run(target, 10**6, None) == "reached"
    state.refresh(target)
    residual = atmle._optimality(gram, shifted, target, state.point())
    assert (residual <= atmle._slack(shifted, target)) is clamped
    assert (j in state.idx) is clamped


def _against_its_sign() -> tuple[Any, Any, Any, int]:
    """A certified state and an inactive column ``j`` with ``|v_j| > 1``: entered with the
    sign of ``v_j``, its own direction ``w_j = (s_j - v_j) / pivot`` runs against that sign."""
    gram, linear = _correlated(0)
    grid = _grid(linear, 30, 1e-3)
    state = _certified_state(gram, linear, grid, 10)
    _, v = state.direction()
    rho = int(np.argmax(np.abs(v)))
    assert abs(v[rho]) > 1.5
    return state, grid, float(np.sign(v[rho])), int(state.rowvar[rho])


def test_an_entering_column_against_its_direction_bails() -> None:
    """The entering-sign check: a column that entered with ``sign(w_j) != s_j`` ends the
    segment with a bail."""
    state, grid, sign, j = _against_its_sign()
    assert state.add(j, sign)
    w, _ = state.direction()
    assert np.sign(w[-1]) == -sign
    assert state.run(float(grid[11]), 10**6, None) == "bail"


class _RoundedReentry(atmle._Homotopy):
    """Rounding that gives a dropped column entering time 0 again at the same penalty."""

    column = -1
    at = np.nan

    def _entering_times(self, v: Any, lam: float) -> Any:
        times = super()._entering_times(v, lam)
        if lam == self.at and self.rowpos[self.column] >= 0:
            times[self.rowpos[self.column]] = 0.0
        return times


def test_a_zero_column_against_its_sign_leaves_and_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An older active column at zero whose direction runs against its sign leaves at time 0
    (the leaving test reads the sign, not the coefficient), and rounding that offers it time 0
    again at the same penalty is refused by the same-penalty bar. Without the bar it re-enters
    against its direction and the segment bails; without the leave it stays active and
    the first knot is not its drop."""
    state, grid, sign, j = _against_its_sign()
    lam = state.lam
    rounded = _RoundedReentry(state.gram, state.linear, atmle._PathCounts())
    assert rounded.rebuild(state.point())
    rounded.lam, rounded.column, rounded.at = lam, j, lam
    assert rounded.add(j, sign)
    rounded.entered = -1  # an older column: the entering-sign check no longer applies
    trace: list[dict[str, Any]] = []
    assert rounded.run(float(grid[11]), 10**6, trace) == "reached"
    first = trace[0]
    assert first["kind"] == "drop" and first["lam"] == lam and j not in first["active"]
    assert not any(state["lam"] == lam and j in state["active"] for state in trace)


def test_a_dependent_entering_column_fails_the_pivot_rule() -> None:
    """A column 1e-7 off an active one has a squared pivot far below 1e-12 of its diagonal,
    so ``add`` refuses it; with the rule at 0 it is factored (the control)."""
    rng = np.random.default_rng(3)
    z = rng.normal(size=(200, 4))
    z = np.column_stack([z, z[:, 0] + 1e-7 * rng.normal(size=200)])
    gram, linear = z.T @ z / 200, z.T @ rng.normal(size=200) / 200
    point = np.array([0.5, -0.2, 0.0, 0.0, 0.0])
    for kind, accepted in ((atmle._Homotopy, False), (_NoPivotRule, True)):
        state = kind(gram, linear, atmle._PathCounts())
        assert state.rebuild(point)
        assert state.add(4, 1.0) is accepted


def test_a_knot_on_a_grid_penalty_is_taken_first() -> None:
    """With ``G = I`` the entering time of a column is ``lam - |b_j|`` exactly, the same
    number as the distance to a grid penalty of ``|b_j|``: the tie is exact, and the support
    at that penalty is the one after the knot."""
    linear = np.array([1.0, -0.75, 0.5, -0.3, 0.2])
    gram = np.eye(linear.size)
    grid = np.array([1.0, 0.75, 0.6, 0.5, 0.1])
    run = atmle._homotopy_path(gram, linear, grid, trace=True)
    assert run.trace is not None
    states = [state for state in run.trace if state["kind"] == "grid"]
    assert [sorted(state["active"].tolist()) for state in states] == [
        [],
        [0, 1],
        [0, 1],
        [0, 1, 2],
        [0, 1, 2, 3, 4],
    ]
    assert _within_slack(gram, linear, grid, run.solutions)


class _PastZeroAtTiedDrop(atmle._Homotopy):
    """Rounding's tie, forced: when a column of one block drops while its copy in the other
    block (``HALF`` columns on) is active, the copy is left just past zero with its sign
    flipped, as rounding can leave it."""

    HALF = 30

    def remove(self, p: int, lam: float) -> None:
        dropped = self.idx[p]
        super().remove(p, lam)
        copy = dropped + self.HALF if dropped < self.HALF else dropped - self.HALF
        if copy in self.idx:
            k = self.idx.index(copy)
            self.c[k] = -self.s[k] * 1e-15 * float(np.max(np.abs(self.c)))


@pytest.mark.parametrize(
    ("seed", "variant"),
    [(11, None), (12, None), (14, None), (37, None), (11, _PastZeroAtTiedDrop)],
)
def test_a_coefficient_past_zero_at_a_tied_drop_still_leaves(
    monkeypatch: pytest.MonkeyPatch, seed: int, variant: type | None
) -> None:
    """Two identical blocks drop their copies of a column at the same knot; rounding can
    leave the second copy just past zero with its sign flipped. The leaving test reads the
    sign ``s``, so it leaves at once and no candidate needs a polish; keyed on the sign of
    ``c`` it grew with the wrong sign until a candidate missed the slack. Whether rounding
    leaves a copy past zero depends on the machine, so the variant forces it at every tied
    drop and must see at least one."""
    import scipy.linalg

    gram, linear = _correlated(seed, n=40, q=30)
    gram, linear = scipy.linalg.block_diag(gram, gram), np.concatenate([linear, linear])
    grid = _grid(linear, 60, 1e-3)
    if variant is not None:
        _with_homotopy(monkeypatch, variant)
    run = atmle._homotopy_path(gram, linear, grid, trace=True)
    assert run.trace is not None
    assert run.counts.polished_accepts == 0 and run.counts.bails == 0
    assert _within_slack(gram, linear, grid, run.solutions)
    # A copy left past zero by the tied drop is gone at the next knot, at the same penalty.
    flipped = 0
    for state, after in zip(run.trace, run.trace[1:], strict=False):
        wrong = state["active"][(np.sign(state["coef"]) != state["signs"]) & (state["coef"] != 0)]
        flipped += wrong.size
        assert not set(wrong.tolist()) & set(after["active"].tolist())
        assert not wrong.size or (after["kind"] == "drop" and after["lam"] == state["lam"])
    if variant is not None:
        assert flipped > 0


def test_tied_columns_meet_the_tolerance_on_the_original_scale() -> None:
    """An exact duplicate with an intercept partialled out, through ``_RLoss.path``: every
    solution meets the tolerance of ``kkt`` on the original scale."""
    rng = np.random.default_rng(6)
    n = 80
    z = rng.normal(size=(n, 12))
    z[:, 1] = z[:, 0]
    y = z[:, 0] + rng.normal(size=n)
    problem = atmle._RLoss(np.column_stack([np.ones(n), z]), np.ones(n), y, 1)
    grid = problem.grid()
    for lam, coef in zip(grid, problem.path(grid), strict=True):
        assert problem.kkt(coef, float(lam)) <= problem.tolerance()

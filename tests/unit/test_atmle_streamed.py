"""Adaptive TMLE's streamed working-model selection (X141) against the dense one it replaced.

The R-loss problem is now built from centred moments a block of rows at a time, the
collinearity screen runs on TSQR R factors, and the path solver takes LARS starts. Each test
compares with the dense ``bcf54f01`` code, copied verbatim into
``tests/unit/_atmle_dense_reference.py`` and ``tests/unit/_atmle_dense_basis_reference.py``,
and carries a mutation control where a term can vanish at the truth. Matrix tolerances are
norm-relative.
"""

from __future__ import annotations

import tracemalloc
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
    """``G`` and ``b`` in long double: the penalized columns, residualized on the weighted
    unpenalized span and scaled by the weighted standard deviation."""
    xl, ml, rl = (np.asarray(v, dtype=np.longdouble) for v in (x, m, r))
    w = ml**2
    total = w.sum()
    fixed, penalized = xl[:, :k], xl[:, k:]
    if k == 1:
        centred = penalized - (w @ penalized) / total
    else:
        arm = fixed[:, 1] != 0.0
        centred = penalized.copy()
        for side in (arm, ~arm):
            centred[side] -= (w[side] @ penalized[side]) / w[side].sum()
    mean = (w @ penalized) / total
    scale = np.sqrt((w @ (penalized - mean) ** 2) / total)
    z = centred * ml[:, None] / scale
    y = rl
    if k == 2:
        # Remove the response's component in the span of m * [1, A].
        span = fixed * ml[:, None]
        coef = np.linalg.lstsq(span.astype(float), r, rcond=None)[0]
        y = rl - span @ np.asarray(coef, dtype=np.longdouble)
    return (z.T @ z / total).astype(float), (z.T @ y / total).astype(float)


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
    shipped = atmle._held_out_loss

    def unequal(columns: Any, multiplier: Any, response: Any, path: list[Any]) -> Any:
        loss = shipped(columns, multiplier, response, path).copy()
        seen: set[bytes] = set()
        for index, coef in enumerate(path):
            key = np.ascontiguousarray(coef).tobytes()
            if key in seen:
                loss[index] = np.nextafter(loss[index], -np.inf)
            seen.add(key)
        return loss

    monkeypatch.setattr(atmle, "_held_out_loss", unequal)
    mutated = atmle.select_working_model(x, m, r, 1, inner)
    assert int(np.flatnonzero(mutated.grid == mutated.penalty)[0]) != int(tied[0])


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


def test_tied_columns_still_meet_the_slack_through_lars_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(6)
    n = 80
    z = rng.normal(size=(n, 12))
    z[:, 1] = z[:, 0]
    y = z[:, 0] + rng.normal(size=n)
    monkeypatch.setattr(atmle, "_STALLED_STEPS", -1)
    problem = atmle._RLoss(np.column_stack([np.ones(n), z]), np.ones(n), y, 1)
    grid = problem.grid()
    for lam, coef in zip(grid, problem.path(grid), strict=True):
        assert problem.kkt(coef, float(lam)) <= problem.tolerance()


def test_an_early_stopped_lars_path_still_meets_the_slack(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(atmle, "_STALLED_STEPS", -1)
    monkeypatch.setattr(atmle, "_LARS_STEPS_PER_COLUMN", 0)
    gram, linear = _well_conditioned(8, 120, 40)
    starts = atmle._lars_starts(gram, linear, np.array([1e-3]))
    assert starts is not None
    x, m, r = _problem(8, 150, 30, 1)
    problem = atmle._RLoss(x, m, r, 1)
    grid = problem.grid()
    for lam, coef in zip(grid, problem.path(grid), strict=True):
        assert problem.kkt(coef, float(lam)) <= problem.tolerance()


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
    assert found is not None and 90 <= float(found[1]) <= 115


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
    monkeypatch.setattr(atmle, "_STALLED_STEPS", -1)
    peak, prediction, kept, q_b = _selection_peak(monkeypatch, N_TIGHT, P_TIGHT)
    assert kept >= 0.9 * q_b
    assert peak <= prediction
    assert peak >= prediction / atmle._BUDGET_FACTOR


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


def test_planned_fits_reports_the_guards_prediction(monkeypatch: pytest.MonkeyPatch) -> None:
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
    plan = effect.planned_fits(method=method)
    calls = _spy_checks(monkeypatch)
    effect.estimate(method=method)
    guarded = next(c for c in calls if c[0].startswith("Selecting"))[1]
    assert plan.peak_bytes == guarded
    notes = " ".join(plan.notes)
    assert "effect and" in notes and "penalty paths" in notes


def test_each_selection_has_its_own_width() -> None:
    rng = np.random.default_rng(5)
    n = 300
    w = np.column_stack([np.arange(n) % 9, rng.normal(size=n)]).astype(float)
    split = atmle.random_partition(n, 5, seed=0)
    held = np.asarray(split.assignment) == 0
    # The ninth level appears only on fold 0's rows, so the selection without them sees 8.
    w[~held & (w[:, 0] == 8.0), 0] = 7.0
    budget = atmle.selection_budget(w, split, "cv", None, 0, False)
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
    monkeypatch.setattr(atmle, "_STALLED_STEPS", 10**9)
    with pytest.raises(CapabilityError, match="Karush-Kuhn-Tucker"):
        atmle.select_working_model(x, m, r, 1, inner)


# ---------------------------------------------------------------- 12. threads


def test_the_path_runs_on_one_blas_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []
    original = atmle._lasso

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.extend(
            info["num_threads"]
            for info in threadpoolctl.threadpool_info()
            if info["user_api"] == "blas"
        )
        return original(*args, **kwargs)

    monkeypatch.setattr(atmle, "_lasso", spy)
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
    monkeypatch.setattr(atmle, "_STALLED_STEPS", 10**9)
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


def test_the_kept_factor_leaves_the_path_unchanged() -> None:
    # The factor kept across a path gives the path a fresh LU solve per step gives.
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

"""The leverage correction of the structural nested mean curves, and the thin-cell record (X231).

The expectations here are exact and not simulated.  With the nuisances and the design held
fixed, the fitted curve is a linear map of the outcome residual, so for an outcome of
independent unit-variance rows the expectation of any quadratic form of the curve is its sum
over the unit outcomes ``e_1, ..., e_n``.  :func:`_expected` runs the shipped solve once for
each of them.  The truth is the variance of the coefficients under the same outcomes.

The correction of X327 is exact at any weights and between nodes under one working covariance of
the node residuals.  :func:`_working_ratios` checks that on the shipped scores, and
:func:`_defined_curves` recomputes the root from its definition on dense matrices with
:func:`scipy.linalg.sqrtm`, which shares no code with the shipped one.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import linalg, stats
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly.exceptions import DataError, PositivityWarning, RefusalReason
from cleverly.inference.influence import influence_variance, satterthwaite_df
from cleverly.learners import GLM
from cleverly.longitudinal import StructuralNestedMean, StructuralNestedMeanResult
from cleverly.longitudinal import _structural_leverage as leverage_module
from cleverly.longitudinal import structural as module

from ._source_mutation import mutate

# --------------------------------------------------------------------------- the designs


def _stage(n: int = 60, seed: int = 0) -> Any:
    """Three nodes of three, two and four coefficients, with unrelated residuals."""
    rng = np.random.default_rng(seed)
    sizes = (3, 2, 4)
    z = [rng.normal(size=(n, size)) for size in sizes]
    z_res = {
        (t, j): z[j - 1] + 0.5 * rng.normal(size=(n, sizes[j - 1]))
        for t in range(1, 4)
        for j in range(t, 4)
    }
    return module._Stage(
        y=rng.normal(size=n), z=z, y_res=[rng.normal(size=n) for _ in sizes], z_res=z_res
    )


def _one_node(design: np.ndarray, y: np.ndarray) -> Any:
    return module._Stage(y=y, z=[design], y_res=[y], z_res={(1, 1): design})


def _saturated(split: tuple[int, int] = (3, 3), dense: int = 34) -> np.ndarray:
    """A centred binary treatment in a thin cell of ``sum(split)`` rows and in a dense cell."""
    design = np.zeros((sum(split) + dense, 2))
    thin = np.repeat([0.0, 1.0], split)
    design[: sum(split), 0] = thin - thin.mean()
    design[sum(split) :, 1] = np.tile([-0.5, 0.5], dense // 2)
    return design


def _two_nodes(rare: int, thin: int = 6, dense: int = 200) -> tuple[Any, Callable[..., Any]]:
    """Two binary nodes with ``phi_2 = (1, A1)`` where ``A2 = rare`` is thin at ``A1 = 1``.

    The nuisances are the cell means, so every residual design is the exact one of the sample.
    """
    a1 = np.repeat([0.0, 1.0], dense)
    a2 = np.concatenate([np.tile([0.0, 1.0], dense // 2), np.full(dense, 1.0 - rare)])
    a2[dense : dense + thin] = rare
    ones = np.ones_like(a1)
    second = np.column_stack([ones, a1]) * a2[:, None]
    mean_2 = np.array([a2[a1 == level].mean() for level in (0.0, 1.0)])[a1.astype(int)]
    z = [a1[:, None], second]
    z_res = {
        (1, 1): (a1 - 0.5)[:, None],
        (1, 2): second - second.mean(axis=0),
        (2, 2): np.column_stack([ones, a1]) * (a2 - mean_2)[:, None],
    }

    def stage(y: np.ndarray) -> Any:
        return module._Stage(y=y, z=z, y_res=[y, y], z_res=z_res)

    return len(a1), stage


def _shares(stage: Any, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each row's share ``G^-1 A' D / n``, from the definition, and the Jacobian ``G``."""
    n, times, offsets = len(weights), len(stage.y_res), stage.offsets
    w = weights / weights.mean()
    a = np.zeros((n, times, offsets[-1]))
    d = np.zeros_like(a)
    for t in range(1, times + 1):
        a[:, t - 1, offsets[t - 1] : offsets[t]] = w[:, None] * stage.z_res[(t, t)]
        for j in range(t, times + 1):
            d[:, t - 1, offsets[j - 1] : offsets[j]] = stage.z_res[(t, j)]
    products = np.einsum("itp,itq->ipq", a, d)
    gram = products.mean(axis=0)
    return np.linalg.solve(gram, products) / n, gram


def _defined_curves(
    stage: Any, weights: np.ndarray, residuals: list[np.ndarray], labels: np.ndarray
) -> np.ndarray:
    """Each unit's corrected curve, summed over its rows, from the definition of the root.

    The summed score of a unit has the working covariance ``Vg``, and the fitted one
    ``F = Vg - P Vg - Vg P' + P V P'`` with the pull ``P``.  The root is ``(Vg F^+)^(1/2)``.
    """
    n, times, offsets = len(weights), len(stage.y_res), stage.offsets
    w = weights / weights.mean()
    u = np.zeros((n, times, offsets[-1]))
    d = np.zeros_like(u)
    for t in range(1, times + 1):
        u[:, t - 1, offsets[t - 1] : offsets[t]] = w[:, None] * stage.z_res[(t, t)]
        for j in range(t, times + 1):
            d[:, t - 1, offsets[j - 1] : offsets[j]] = stage.z_res[(t, j)]
    inverse = np.linalg.inv(np.einsum("itp,itq->pq", u, d) / n)
    r = np.column_stack(residuals)
    sigma = (w[:, None] * r).T @ r / w.sum()
    total = np.einsum("itp,ts,isq->pq", u, sigma, u)
    out = []
    for label in np.unique(labels):
        rows = labels == label
        if rows.sum() == 1:
            # The root of the T residuals, whose scores have rank T.
            stacked, pulled = u[rows][0], d[rows][0] @ inverse / n
            own, cross = sigma, pulled @ stacked.T @ sigma
            fitted = own - cross - cross.T + pulled @ total @ pulled.T
            root = np.real(linalg.sqrtm(own @ np.linalg.inv(fitted)))
            out.append(inverse @ stacked.T @ root @ r[rows][0])
            continue
        own = np.einsum("itp,ts,isq->pq", u[rows], sigma, u[rows])
        pull = np.einsum("itp,itq->pq", u[rows], d[rows]) @ inverse / n
        fitted = own - pull @ own - own @ pull.T + pull @ total @ pull.T
        root = np.real(linalg.sqrtm(own @ np.linalg.inv(fitted)))
        out.append(inverse @ root @ np.einsum("itp,it->p", u[rows], r[rows]))
    return np.array(out)


CLUSTERS = np.random.default_rng(5).integers(0, 9, size=60)
WEIGHTS = np.random.default_rng(6).lognormal(size=60)


# ------------------------------------------------------------------------- the algebra


def test_the_shares_sum_to_the_identity_and_their_eigenvalues_lie_between_0_and_1() -> None:
    stage = _stage()
    shares, _ = _shares(stage, WEIGHTS)
    assert np.allclose(shares.sum(axis=0), np.eye(9), atol=1e-12)
    values = np.linalg.eigvals(shares)
    assert np.max(np.abs(values.imag)) < 1e-6
    assert values.real.min() > -1e-6 and values.real.max() < 1.0
    grouped = np.stack([shares[g == CLUSTERS].sum(axis=0) for g in range(9)])
    for cluster, units in ((None, shares), (CLUSTERS, grouped)):
        largest = module.largest_shares(module._leverage(stage, WEIGHTS, cluster))
        offsets = stage.offsets
        expected = [
            max(np.linalg.eigvals(unit[a:b, a:b]).real.max() for unit in units)
            for a, b in pairwise(offsets)
        ]
        assert np.allclose(largest, expected, atol=1e-10)


@pytest.mark.parametrize("clustered", [False, True], ids=["rows", "clusters"])
def test_the_corrected_curve_is_the_defined_root_of_the_scores(clustered: bool) -> None:
    """The definition on dense matrices, with ``scipy``'s matrix root."""
    stage = _stage()
    cluster = CLUSTERS if clustered else None
    solution = module._solve(stage, WEIGHTS, correct=True, cluster=cluster, centring=WEIGHTS)
    labels = CLUSTERS if clustered else np.arange(60)
    expected = _defined_curves(stage, WEIGHTS, solution.residuals, labels)
    reported = solution.reported_curve
    if clustered:
        mass = np.bincount(CLUSTERS, weights=WEIGHTS) / WEIGHTS.sum()
        expected = expected * ((1.0 - mass) * np.sqrt(9 / 8))[:, None]
        reported = np.stack([reported[labels == g].sum(axis=0) for g in range(9)])
    assert np.allclose(reported, expected, rtol=1e-9, atol=1e-10)
    gap = np.abs(solution.reported_curve - solution.psi_curve).max()
    assert gap > 0.05, "a correction that vanishes would pass for any implementation"


def test_the_row_form_equals_the_cluster_form_with_one_row_a_cluster() -> None:
    stage = _stage()
    solution = module._solve(stage, WEIGHTS)
    r = np.column_stack(solution.residuals)
    sigma = (solution.weights[:, None] * r).T @ r / 60
    rows, clusters = (
        leverage_module.corrected_scores(
            module._leverage(stage, WEIGHTS, cluster), solution.residuals, sigma
        )
        for cluster in (None, np.random.default_rng(0).permutation(60))
    )
    assert np.allclose(rows, clusters, rtol=1e-10, atol=1e-10)


def test_one_node_with_equal_weights_reads_the_classical_factor() -> None:
    rng = np.random.default_rng(2)
    design, y = rng.normal(size=(30, 3)), rng.normal(size=30)
    solution = module._solve(_one_node(design, y), np.ones(30), correct=True)
    share = np.einsum("ip,pq,iq->i", design, np.linalg.inv(design.T @ design), design)
    expected = solution.psi_curve / np.sqrt(1.0 - share)[:, None]
    assert np.allclose(solution.reported_curve, expected, rtol=1e-10, atol=1e-12)
    assert share.max() > 0.2


def _calendar_stage(n: int = 400) -> tuple[Any, np.ndarray]:
    """One node with a modifier M and a calendar year: the intercept is 0 by algebra at M = 1."""
    rng = np.random.default_rng(7)
    m = rng.integers(0, 2, n).astype(float)
    year = 2020.0 + rng.normal(size=n)
    a = rng.normal(size=n)
    design = a[:, None] * np.column_stack([np.ones(n), m, year, m * year])
    return _one_node(design, rng.normal(size=n)), m == 1.0


def test_a_zero_by_algebra_is_an_exact_zero_whatever_the_scale_of_the_features() -> None:
    stage, idle = _calendar_stage()
    solution = module._solve(stage, np.ones(len(idle)), correct=True)
    for curve in (solution.psi_curve, solution.reported_curve):
        for column in (0, 2):
            assert np.array_equal(curve[:, column] == 0.0, idle)


def test_without_the_clearing_the_zeros_are_rounding_noise(monkeypatch: pytest.MonkeyPatch) -> None:
    stage, idle = _calendar_stage()
    monkeypatch.setattr(module, "cleared_sum", lambda total, size: total)
    curve = module._solve(stage, np.ones(len(idle))).psi_curve[:, 0]
    assert np.count_nonzero(curve[idle]) > 0


def test_without_the_correction_the_reported_curves_are_the_first_order_curves() -> None:
    solution = module._solve(_stage(), WEIGHTS)
    assert solution.reported_curve is solution.psi_curve
    assert solution.reported_mu0_curve is solution.mu0_curve


@pytest.mark.parametrize("clustered", [False, True], ids=["rows", "clusters"])
def test_the_block_size_moves_only_rounding(
    clustered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage, cluster = _stage(), CLUSTERS if clustered else None
    whole = module._solve(stage, WEIGHTS, correct=True, cluster=cluster).reported_curve
    shares = module.largest_shares(module._leverage(stage, WEIGHTS, cluster))
    monkeypatch.setattr(leverage_module, "BLOCK_BYTES", 1)
    design = module._leverage(stage, WEIGHTS, cluster)
    assert len(list(design.units())) == (9 if clustered else 60), "one unit per block"
    split = module._solve(stage, WEIGHTS, correct=True, cluster=cluster).reported_curve
    assert np.allclose(split, whole, rtol=1e-10, atol=1e-12)
    assert np.allclose(module.largest_shares(design), shares, rtol=1e-12)


def test_a_zero_score_stays_an_exact_zero_of_the_corrected_curve() -> None:
    """The degrees of freedom count the rows whose curve is not 0."""
    rng = np.random.default_rng(1)
    design = np.where(np.arange(50) < 12, rng.normal(size=50), 0.0)[:, None]
    first = rng.normal(size=(50, 1))
    y = rng.normal(size=50)
    stage = module._Stage(
        y=y, z=[first, design], y_res=[y, y], z_res={(1, 1): first, (1, 2): design, (2, 2): design}
    )
    for cluster in (None, np.repeat(np.arange(10), 5)):
        solution = module._solve(stage, np.ones(50), correct=True, cluster=cluster)
        plain, reported = solution.psi_curve[:, 1], solution.reported_curve[:, 1]
        assert np.count_nonzero(plain) == 12
        if cluster is None:
            assert np.array_equal(plain == 0.0, reported == 0.0)
        else:
            # A cluster spreads its corrected score over its rows, and the count reads clusters.
            held = np.bincount(cluster, weights=plain != 0.0) > 0
            assert np.array_equal(np.bincount(cluster, weights=reported != 0.0) > 0, held)
    rows = module._solve(stage, np.ones(50), correct=True).reported_curve[:, 1]
    assert satterthwaite_df(rows, rows=rows != 0.0) < 12


# ------------------------------------------------------------- the expected variance


def _expected(
    n: int, solve: Callable[[np.ndarray], Any], form: Callable[[Any], np.ndarray]
) -> np.ndarray:
    """The expectation of a quadratic form of the solution under unit-variance outcomes."""
    return np.asarray(sum(form(solve(unit)) for unit in np.eye(n)))


def _truth(solve: Callable[[np.ndarray], Any], n: int) -> np.ndarray:
    """The covariance of the coefficients under the same outcomes."""
    return _expected(n, solve, lambda s: np.outer(np.concatenate(s.psi), np.concatenate(s.psi)))


def _plain_sum(curve: np.ndarray) -> np.ndarray:
    return curve.T @ curve / len(curve) ** 2


@pytest.mark.parametrize("split", [(3, 3), (1, 5)])
def test_the_corrected_sum_of_squares_is_unbiased_on_a_thin_cell(split: tuple[int, int]) -> None:
    design = _saturated(split)
    n, thin = len(design), sum(split)

    def solve(y: np.ndarray) -> Any:
        return module._solve(_one_node(design, y), np.ones(n), correct=True)

    truth = _truth(solve, n)
    corrected = _expected(n, solve, lambda s: _plain_sum(s.reported_curve))
    assert np.allclose(corrected, truth, rtol=1e-12, atol=1e-14)
    plain = _expected(n, solve, lambda s: _plain_sum(s.psi_curve))
    if split == (3, 3):
        assert plain[0, 0] / truth[0, 0] == pytest.approx(1.0 - 1.0 / thin, rel=1e-12)
    else:
        assert plain[0, 0] / truth[0, 0] < 0.75

    # The reported variance centres the curve and divides by n - 1.
    reported = _expected(n, solve, lambda s: np.array(influence_variance(s.reported_curve[:, 0])))
    centring = _expected(n, solve, lambda s: s.reported_curve.sum(axis=0) ** 2)[0] / n**3
    assert reported == pytest.approx(n / (n - 1) * (truth[0, 0] - centring), rel=1e-10)
    if split == (3, 3):
        assert reported / truth[0, 0] == pytest.approx(n / (n - 1), rel=1e-10)
    else:
        assert reported / truth[0, 0] < n / (n - 1) - 0.005


def test_one_binary_node_equals_hc2() -> None:
    """HC2 of the slope with leverage ``z^2 / z'z``, ``z`` the centred treatment."""
    rng = np.random.default_rng(4)
    n = 40
    a = (np.arange(n) < 7).astype(float)
    y = 1.0 + 0.5 * a + rng.normal(size=n)
    z = a - a.mean()
    solution = module._solve(_one_node(z[:, None], y - y.mean()), np.ones(n), correct=True)
    slope = z @ y / (z @ z)
    residual = y - y.mean() - slope * z
    share = z**2 / (z @ z)
    hc2 = np.sum(z**2 * residual**2 / (1.0 - share)) / (z @ z) ** 2
    assert float(solution.psi[0][0]) == pytest.approx(slope, rel=1e-12)
    assert influence_variance(solution.reported_curve[:, 0]) == pytest.approx(
        n / (n - 1) * hc2, rel=1e-12
    )
    full = np.sum(z**2 * residual**2 / (1.0 - share - 1.0 / n)) / (z @ z) ** 2
    assert abs(full / hc2 - 1.0) > 0.01, "the intercept's leverage is not part of the claim"


def _two_node_ratios(rare: int) -> tuple[np.ndarray, np.ndarray]:
    """The corrected and first-order expected variances over the truth: psi_1, psi_2 and the
    contrast of the two regimens."""
    n, stage = _two_nodes(rare)
    contrasts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])

    def solve(y: np.ndarray) -> Any:
        return module._solve(stage(y), np.ones(n), correct=True)

    def over(matrix: np.ndarray) -> np.ndarray:
        return np.einsum("cp,pq,cq->c", contrasts, matrix, contrasts)

    truth = over(_truth(solve, n))
    corrected = over(_expected(n, solve, lambda s: _plain_sum(s.reported_curve)))
    plain = over(_expected(n, solve, lambda s: _plain_sum(s.psi_curve)))
    return corrected / truth, plain / truth


#: Which of psi_1, psi_2 intercept, psi_2 modifier and the contrast rest on the thin cell.
RESTS_ON_THE_CELL = {0: [0, 2], 1: [2, 3]}


@pytest.mark.parametrize("rare", [0, 1])
def test_a_thin_later_cell_is_corrected_in_every_estimate_that_reaches_it(rare: int) -> None:
    corrected, plain = _two_node_ratios(rare)
    assert np.allclose(corrected, 1.0, atol=0.01), corrected
    thin = RESTS_ON_THE_CELL[rare]
    assert np.all(plain[thin] < 0.90), plain
    rest = [index for index in range(4) if index not in thin]
    assert np.all(plain[rest] > 0.97), plain


def test_dropping_the_later_nodes_leverage_fails_on_the_first_blip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The thin later cell reaches the first blip through the solve.  One node cannot see it."""
    mutate(
        monkeypatch,
        leverage_module,
        module,
        "corrected_scores",
        [
            (
                "solved = (_row_roots(unit, fitted) @ scaled[:, :, None])[:, :, 0]",
                "solved = np.column_stack([(_row_roots(unit, fitted) @ scaled[:, :, None])[:, 0, 0],"
                " scaled[:, 1:]])",
            )
        ],
    )
    corrected, _ = _two_node_ratios(0)
    assert corrected[0] < 0.90, corrected
    test_the_corrected_sum_of_squares_is_unbiased_on_a_thin_cell((3, 3))


@pytest.mark.parametrize(
    ("function", "edit"),
    [
        (
            "_whitened",
            ("inverse = np.linalg.inv(leverage.gram)", "inverse = np.linalg.inv(leverage.gram.T)"),
        ),
        ("_whitened", ("cross[(s, t)] = total", "cross[(s, t)] = 0.0 * total")),
    ],
    ids=["transposed", "no cross-node blocks"],
)
def test_a_wrong_share_fails_the_definition(
    function: str, edit: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    mutate(monkeypatch, leverage_module, leverage_module, function, [edit])
    with pytest.raises(AssertionError):
        test_the_corrected_curve_is_the_defined_root_of_the_scores(False)
    with pytest.raises(AssertionError):
        test_the_corrected_curve_is_the_defined_root_of_the_scores(True)


#: A working covariance of three nodes whose neighbours correlate at .6 and more.
SIGMA = np.array([[1.0, 1.2, 0.5], [1.2, 4.0, 1.5], [0.5, 1.5, 2.0]])


def _working_ratios(
    stage: Any, weights: np.ndarray, sigma: np.ndarray, cluster: np.ndarray | None
) -> np.ndarray:
    """The expected variance of each coefficient over the truth under the working model.

    The node residuals of a row have the covariance ``sigma``, and rows are unrelated.  The
    fitted residuals are a linear map of the true ones, so the expectation is a sum over unit
    outcomes: node ``t`` of row ``i`` reads ``L[t, k]`` with ``sigma = L L'``.
    """
    n, times = len(weights), len(stage.y_res)
    w = weights / weights.mean()
    leverage = module._leverage(stage, weights, cluster)
    back = linalg.block_diag(*leverage.bases) @ np.linalg.inv(leverage.gram)
    lower = np.linalg.cholesky(sigma)
    codes = np.arange(n) if cluster is None else cluster
    corrected, truth = np.zeros((2, stage.offsets[-1]))
    for row in range(n):
        for k in range(times):
            y_res = [np.zeros(n) for _ in range(times)]
            for t in range(times):
                y_res[t][row] = lower[t, k]
            drawn = module._Stage(y=stage.y, z=stage.z, y_res=y_res, z_res=stage.z_res)
            psi = module._g_estimation(drawn.y_res, drawn.z_res, w)
            scores = leverage_module.corrected_scores(
                leverage, module._residuals(drawn, psi), sigma
            )
            curve = scores @ back.T
            totals = np.stack([np.bincount(codes, weights=column) for column in curve.T])
            corrected += np.sum(totals**2, axis=1) / n**2
            truth += np.concatenate(psi) ** 2
    return corrected / truth


def _small_stage(times: int, n: int = 24) -> Any:
    stage = _stage(n, seed=3)
    keep = {(t, j): v for (t, j), v in stage.z_res.items() if j <= times}
    return module._Stage(y=stage.y, z=stage.z[:times], y_res=stage.y_res[:times], z_res=keep)


@pytest.mark.parametrize("clustered", [False, True], ids=["rows", "clusters"])
@pytest.mark.parametrize("times", [2, 3])
def test_the_expected_variance_is_exact_at_unequal_weights(times: int, clustered: bool) -> None:
    """Weights of log SD .75, two and three nodes whose residuals correlate."""
    weights = np.random.default_rng(1).lognormal(0.0, 0.75, 24)
    # Uneven clusters: every one leaves enough rows for the largest node.
    cluster = np.repeat(np.arange(8), 3) if clustered else None
    ratios = _working_ratios(_small_stage(times), weights, SIGMA[:times, :times], cluster)
    assert np.allclose(ratios, 1.0, rtol=1e-10)


@pytest.mark.parametrize(
    ("function", "edit"),
    [
        # The root before X327: exact at one node with equal weights only.
        (
            "corrected_scores",
            (
                "+ pulled @ total @ np.swapaxes(pulled, 1, 2)",
                "+ crossed",
            ),
        ),
        ("corrected_scores", ("crossed = share @ unit", "crossed = share * np.diag(unit)")),
    ],
    ids=["the pull of a row as its own share", "no covariance between nodes"],
)
def test_a_root_that_drops_a_term_misses_the_variance(
    function: str, edit: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    mutate(monkeypatch, leverage_module, leverage_module, function, [edit])
    weights = np.random.default_rng(1).lognormal(0.0, 0.75, 24)
    ratios = _working_ratios(_small_stage(2), weights, SIGMA[:2, :2], None)
    assert np.max(np.abs(ratios - 1.0)) > 0.01, ratios


@pytest.mark.parametrize("clustered", [False, True], ids=["rows", "clusters"])
def test_the_correction_does_not_read_the_units_of_a_node(clustered: bool) -> None:
    """Residuals 1e5 times as large at the first node as at the second."""
    weights = np.random.default_rng(1).lognormal(0.0, 0.75, 24)
    cluster = np.repeat(np.arange(8), 3) if clustered else None
    units = np.array([1e5, 1.0])
    sigma = np.array([[1.0, 0.6], [0.6, 1.0]]) * np.outer(units, units)
    ratios = _working_ratios(_small_stage(2), weights, sigma, cluster)
    assert np.allclose(ratios, 1.0, rtol=1e-8)


def test_a_cluster_with_no_variation_at_a_node_keeps_exact_zeros_there() -> None:
    """Its root mixes the nodes, so rounding could fill the scores that are 0 by algebra."""
    weights = np.random.default_rng(1).lognormal(0.0, 0.75, 24)
    cluster = np.repeat(np.arange(8), 3)
    for seed in range(8):
        stage = _stage(24, seed=seed)
        idle = cluster == 0
        for t in (1, 2):
            stage.z_res[(t, 2)][idle] = 0.0
        leverage = module._leverage(stage, weights, cluster)
        scores = leverage_module.corrected_scores(leverage, stage.y_res, SIGMA)
        assert np.all(scores[idle][:, leverage.block(2)] == 0.0)
        assert np.all(scores[idle][:, leverage.block(1)] != 0.0)


def test_unequal_weights_are_corrected_in_full() -> None:
    """With unequal weights a row's variance grows as the square of its weight."""
    design = _saturated()
    n = len(design)
    weights = np.ones(n)
    weights[:6] = [0.5, 1.0, 2.0, 0.5, 1.0, 2.0]

    def solve(y: np.ndarray) -> Any:
        return module._solve(_one_node(design, y), weights, correct=True)

    truth = _truth(solve, n)[0, 0]
    plain = _expected(n, solve, lambda s: _plain_sum(s.psi_curve))[0, 0] / truth
    corrected = _expected(n, solve, lambda s: _plain_sum(s.reported_curve))[0, 0] / truth
    assert plain == pytest.approx(0.7176870748299324, rel=1e-9)
    assert corrected == pytest.approx(1.0, rel=1e-12)


# ----------------------------------------------------------------------------- clusters

CLUSTER_SIZES = {
    "equal": [10] * 8,
    "unequal": [6] * 8 + [36] * 2,
}


def _cluster_design(sizes: list[int]) -> tuple[np.ndarray, np.ndarray]:
    labels = np.repeat(np.arange(len(sizes)), sizes)
    rng = np.random.default_rng(8)
    return labels, rng.choice([-0.5, 0.5], size=(labels.size, 1))


def _cluster_ratios(sizes: list[int]) -> tuple[float, float, float, float]:
    """The plain sum of corrected cluster totals, its closed form, the reported variance and
    the first-order reported variance, each over the truth."""
    labels, design = _cluster_design(sizes)
    n, count = labels.size, len(sizes)
    mass = np.bincount(labels) / n
    factor = (1.0 - mass) * np.sqrt(count / (count - 1))

    def solve(y: np.ndarray) -> Any:
        return module._solve(_one_node(design, y), np.ones(n), correct=True, cluster=labels)

    def totals(solution: Any) -> np.ndarray:
        return np.bincount(labels, weights=solution.reported_curve[:, 0]) / factor

    def recentred(solution: Any) -> np.ndarray:
        own = totals(solution)
        shift = mass * np.sum(own * factor) / factor
        return np.array(np.sum((own - shift) ** 2) / n**2)

    truth = _truth(solve, n)[0, 0]
    return tuple(
        float(_expected(n, solve, form)) / truth
        for form in (
            lambda s: np.array(np.sum(totals(s) ** 2) / n**2),
            recentred,
            lambda s: np.array(influence_variance(s.reported_curve[:, 0], labels)),
            lambda s: np.array(influence_variance(s.psi_curve[:, 0], labels)),
        )
    )


@pytest.mark.parametrize("name", list(CLUSTER_SIZES))
def test_the_corrected_cluster_totals_are_unbiased(name: str) -> None:
    plain_sum, closed, reported, shipped = _cluster_ratios(CLUSTER_SIZES[name])
    assert plain_sum == pytest.approx(1.0, rel=1e-12)
    assert reported == pytest.approx(closed, rel=1e-10)
    assert abs(reported - 1.0) < 0.05
    if name == "unequal":
        assert shipped > reported > 1.0


def test_a_factor_that_keeps_the_centring_divisor_over_corrects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "_centring_factor", lambda cluster, _: np.ones(len(cluster)))
    _, _, reported, _ = _cluster_ratios(CLUSTER_SIZES["unequal"])
    assert reported > 1.1


def test_a_cluster_of_weight_zero_does_not_move_the_corrected_variance() -> None:
    """The clustered variance does not count such a cluster, so the factor must not either."""
    labels, design = _cluster_design([6] * 4 + [15] * 2)
    y = np.random.default_rng(3).normal(size=labels.size)

    def reported(keep: np.ndarray) -> float:
        weights = np.where(labels[keep] == 0, 0.0, 1.0)
        solution = module._solve(
            _one_node(design[keep], y[keep]),
            weights,
            correct=True,
            cluster=labels[keep],
            centring=weights,
        )
        return influence_variance(solution.reported_curve[:, 0], labels[keep], weights)

    everyone = np.ones(labels.size, dtype=bool)
    assert reported(everyone) == pytest.approx(reported(labels != 0), rel=1e-12)


def test_a_row_share_in_place_of_the_clusters_fails() -> None:
    """A thin cell of two clusters: the row's leverage is far smaller than the cluster's."""
    labels = np.repeat(np.arange(8), 5)
    design = np.zeros((40, 2))
    design[:10, 0] = np.tile([-0.5, 0.5], 5)
    design[10:, 1] = np.tile([-0.5, 0.5], 15)

    def total(cluster: Any) -> float:
        def solve(y: np.ndarray) -> Any:
            return module._solve(_one_node(design, y), np.ones(40), correct=True, cluster=cluster)

        scale = 1.0 if cluster is None else (7 / 8) * np.sqrt(8 / 7)
        value = _expected(
            40,
            solve,
            lambda s: np.array(
                np.sum((np.bincount(labels, weights=s.reported_curve[:, 0]) / scale) ** 2)
            ),
        )
        return float(value) / 40**2 / _truth(solve, 40)[0, 0]

    assert total(labels) == pytest.approx(1.0, rel=1e-10)
    assert total(None) < 0.8


# ------------------------------------------------------------------------- whole fits

COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W"],
    "time_varying": [[], ["L2"]],
    "family": "gaussian",
}


def _frame(thin: int | None, *, rare: int = 0, n: int = 1_000, seed: int = 0) -> pd.DataFrame:
    """A two-node panel where ``thin`` rows with ``A1 = 1`` take ``A2 = rare``, or a dense one."""
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 2, n)
    a1 = rng.binomial(1, 0.25 + 0.5 * w)
    a2 = rng.binomial(1, 0.5, n)
    if thin is not None:
        exposed = np.flatnonzero(a1 == 1)
        a2[exposed] = 1 - rare
        a2[rng.choice(exposed, thin, replace=False)] = rare
    l2 = w + a1 + rng.normal(size=n)
    y = w + l2 + a1 + (0.5 + 0.7 * a1) * a2 + rng.normal(size=n)
    return pd.DataFrame({"W": w, "A1": a1, "L2": l2, "A2": a2, "Y": y})


def _fit(frame: pd.DataFrame, **settings: Any) -> StructuralNestedMeanResult:
    columns = {key: settings.pop(key) for key in ("id", "weights") if key in settings}
    options: dict[str, Any] = {
        "reference": "never",
        "blip_features": {1: [], 2: ["A1"]},
        "outcome_learner": GLM(family="gaussian"),
        "treatment_learner": GLM(family="binomial"),
        "n_folds": 5,
        "random_state": 0,
        "simultaneous": False,
        **settings,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return StructuralNestedMean({"always": [1, 1], "never": [0, 0]}, **options).fit(
            frame, **COLUMNS, **columns
        )


CONTRAST = "ate_regimen[always vs never]"
BLIPS = ("blip[A1:1:intercept]", "blip[A2:1:intercept]", "blip[A2:1:A1]")


def _weighted_clusters() -> pd.DataFrame:
    """Unequal clusters whose weights differ between clusters, so the two shares differ."""
    rng = np.random.default_rng(2)
    sizes = np.concatenate([np.full(40, 15), np.full(5, 80)])
    labels = np.repeat(np.arange(45), sizes)
    frame = _frame(None, n=labels.size, seed=3)
    level = np.exp(rng.normal(scale=0.8, size=45))[labels]
    return frame.assign(id=labels, w=level * rng.uniform(0.5, 1.5, labels.size))


def _weighted_cluster_gaps(monkeypatch: pytest.MonkeyPatch) -> dict[str, float]:
    """Each blip's reported variance over its closed form, minus 1, through a whole fit.

    The closed form reads the weights of the frame and takes each cluster's root from its
    definition with ``scipy``.  It takes only the residual stage from the fit.
    """
    frame = _weighted_clusters()
    caught: list[Any] = []
    real = module._solve

    def spy(stage: Any, *args: Any, **options: Any) -> Any:
        caught.append(stage)
        return real(stage, *args, **options)

    with monkeypatch.context() as patch:
        patch.setattr(module, "_solve", spy)
        result = _fit(frame, id="id", weights="w")
    (stage,) = caught
    weights, labels = frame["w"].to_numpy(), frame["id"].to_numpy()
    n, count = len(frame), 45
    corrected = _defined_curves(stage, weights, real(stage, weights).residuals, labels)
    mass = (np.bincount(labels, weights=weights) / weights.sum())[:, None]
    factor = (1.0 - mass) * np.sqrt(count / (count - 1))
    recentred = corrected - mass * np.sum(corrected * factor, axis=0) / factor
    closed = np.sum(recentred**2, axis=0) / n**2
    # The coefficients of node 2 are in the order of the features, and each has one level.
    return {name: result[name].variance / closed[index] - 1.0 for index, name in enumerate(BLIPS)}


def test_a_weighted_clustered_fit_cancels_the_weight_shares(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gaps = _weighted_cluster_gaps(monkeypatch)
    assert max(map(abs, gaps.values())) < 1e-9, gaps


def test_row_shares_on_a_weighted_clustered_fit_fail_the_closed_form(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The agreement of ``covariance()`` with the variance holds under either share, so only
    the closed form sees this mutation."""
    mutate(
        monkeypatch,
        module,
        StructuralNestedMean,
        "_fit_draw",
        [("centring=data.weights if data.is_weighted else None,", "centring=None,")],
    )
    gaps = _weighted_cluster_gaps(monkeypatch)
    assert min(map(abs, gaps.values())) > 0.005, gaps


@pytest.mark.parametrize("clustered", [False, True], ids=["rows", "weighted clusters"])
def test_every_reported_quantity_reads_the_corrected_curves(clustered: bool) -> None:
    frame = _weighted_clusters() if clustered else _frame(8)
    result = _fit(frame, **({"id": "id", "weights": "w"} if clustered else {}))
    names = list(result)
    variances = np.array([result[name].variance for name in names])
    assert np.allclose(np.diag(result.covariance(names)), variances, rtol=1e-9)
    derived = result.contrast(np.sum, BLIPS)
    assert derived.psi == pytest.approx(result.psi(CONTRAST), rel=1e-9)
    assert derived.std_error == pytest.approx(result[CONTRAST].std_error, rel=1e-6)
    blips = np.sum([result[name].influence_curve for name in BLIPS], axis=0)
    assert np.allclose(blips, result[CONTRAST].influence_curve, atol=1e-8)
    pure = result.repeats[0].pure_curves[CONTRAST]
    assert np.allclose(pure, np.sum(result.psi_curve, axis=1), atol=1e-8)
    assert np.max(np.abs(pure - result[CONTRAST].influence_curve)) > 1e-3


def _reference_curve(result: StructuralNestedMeanResult, frame: pd.DataFrame) -> np.ndarray:
    """The curve of ``ey_reference`` from its formula and the reported curves of the blips.

    The correction, and on clusters its centring factor, sits on the blip part only.
    """
    w = frame["w"].to_numpy() if "w" in frame else np.ones(len(frame))
    w = w / w.mean()
    z = np.column_stack([frame["A1"], frame["A2"], frame["A1"] * frame["A2"]]).astype(float)
    own = frame["Y"].to_numpy() - z @ np.array([result.psi(name) for name in BLIPS])
    blips = np.column_stack([result[name].influence_curve for name in BLIPS])
    return np.asarray(
        w * (own - np.average(own, weights=w)) - blips @ np.average(z, axis=0, weights=w)
    )


def _level_gaps(clustered: bool) -> list[float]:
    frame = _weighted_clusters() if clustered else _frame(8)
    result = _fit(frame, **({"id": "id", "weights": "w"} if clustered else {}))
    reference = _reference_curve(result, frame)
    always = reference + np.sum([result[name].influence_curve for name in BLIPS], axis=0)
    expected = {
        "ey_reference": reference,
        "ey_regimen[never]": reference,
        "ey_regimen[always]": always,
    }
    return [
        float(np.max(np.abs(result[name].influence_curve - curve)))
        for name, curve in expected.items()
    ]


@pytest.mark.parametrize("clustered", [False, True], ids=["rows", "weighted clusters"])
def test_the_reference_mean_and_the_levels_read_the_corrected_blip_curves(clustered: bool) -> None:
    assert max(_level_gaps(clustered)) < 1e-8


@pytest.mark.parametrize("clustered", [False, True], ids=["rows", "weighted clusters"])
@pytest.mark.parametrize(
    ("source", "changed", "moved"),
    [
        (
            "solution.reported_curve, solution.reported_mu0_curve",
            "solution.reported_curve, solution.mu0_curve",
            (1, 2),
        ),
        (
            "REFERENCE_NAME, solution.mu0, solution.reported_mu0_curve",
            "REFERENCE_NAME, solution.mu0, solution.mu0_curve",
            (0,),
        ),
    ],
    ids=["levels", "reference mean"],
)
def test_a_first_order_mean_curve_fails_the_formula(
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    changed: str,
    moved: tuple[int, ...],
    clustered: bool,
) -> None:
    mutate(monkeypatch, module, StructuralNestedMean, "_estimates", [(source, changed)])
    gaps = _level_gaps(clustered)
    assert min(gaps[index] for index in moved) > 1e-3, gaps


def test_the_band_reads_the_corrected_standard_errors() -> None:
    result = _fit(_frame(8), simultaneous=True, n_multiplier=500)
    bands = result.simultaneous
    assert bands is not None and CONTRAST in bands.bands
    low, high = bands.bands[CONTRAST]
    first_order = influence_variance(result.repeats[0].pure_curves[CONTRAST]) ** 0.5
    assert high - low == pytest.approx(
        2.0 * bands.critical_value * result[CONTRAST].std_error, rel=1e-9
    )
    assert result[CONTRAST].std_error > first_order


def test_an_independent_binary_outcome_reads_the_t_of_its_curve_and_keeps_its_band() -> None:
    frame = _frame(8)
    frame["Y"] = (frame["Y"] > frame["Y"].median()).astype(int)
    settings: dict[str, Any] = {
        "outcome_learner": GLM(family="binomial"),
        "simultaneous": True,
        "n_multiplier": 500,
    }
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(COLUMNS, "family", "binomial")
        result = _fit(frame, **settings)
        clustered = _fit(frame.assign(id=np.arange(len(frame)) // 5), id="id", **settings)
        single = _fit(frame.assign(id=np.arange(len(frame))), id="id", **settings)
    estimate = result["blip[A2:1:A1]"]
    df = max(satterthwaite_df(estimate.influence_curve), 5.0)
    assert df < 40
    half = stats.t.ppf(0.975, df) * estimate.std_error
    assert estimate.ci == pytest.approx((estimate.psi - half, estimate.psi + half), rel=1e-9)
    assert result.simultaneous is not None
    assert all(result[name].curve_t_reference for name in result)
    # One-row clusters move the variance by (n - 1) / n; the normal reference would move 0.07.
    assert single["blip[A2:1:A1]"].ci == pytest.approx(estimate.ci, abs=1e-3)
    assert not any(clustered[name].curve_t_reference for name in clustered)
    assert not any(_fit(_frame(8))[name].curve_t_reference for name in BLIPS)


def test_a_weight_scale_and_the_fold_labels_change_nothing_and_a_zero_weight_is_inert() -> None:
    frame = _frame(8).assign(w=1.0)
    base = _fit(frame, n_folds=1)
    scaled = _fit(frame.assign(w=7.0), n_folds=1, weights="w")
    padded = _fit(
        pd.concat([frame, frame.iloc[:3].assign(w=0.0, Y=1e3)], ignore_index=True),
        n_folds=1,
        weights="w",
    )
    n = len(frame)
    for name in BLIPS:
        assert scaled[name].std_error == pytest.approx(base[name].std_error, rel=1e-9)
        assert padded.psi(name) == pytest.approx(base.psi(name), rel=1e-7)
        assert np.all(padded[name].influence_curve[-3:] == 0.0)
        ratio = padded[name].variance / base[name].variance
        assert ratio == pytest.approx((n + 3) / (n + 2) * (n - 1) / n, rel=1e-6)
    folds = base.data.n, _fit(frame, n_folds=5).folds
    relabelled = cleverly.learners.crossfit.Folds((folds[1].assignment + 2) % 5, 5)
    first = _fit(frame, n_folds=5)
    again = first.estimator.refit(first.data, frozen_folds=(relabelled,))
    for name in first:
        assert again[name].std_error == pytest.approx(first[name].std_error, rel=1e-9)


def test_the_first_order_curves_survive_a_save(tmp_path: Any) -> None:
    result = _fit(_frame(8))
    path = tmp_path / "snmm.joblib"
    result.save(path)
    loaded = cleverly.load(path)
    assert np.array_equal(
        loaded.repeats[0].pure_curves[CONTRAST], result.repeats[0].pure_curves[CONTRAST]
    )
    assert loaded.structural_diagnostics.limiting_cell == (
        result.structural_diagnostics.limiting_cell
    )


def test_a_repeated_fit_keeps_first_order_columns_from_the_central_split() -> None:
    result = _fit(_frame(8), repeats=3)
    for index, name in enumerate(BLIPS):
        points = [part.estimates[name].psi for part in result._repeats]
        central = result._repeats[int(np.argsort(points)[1])]
        assert np.array_equal(result.psi_curve[:, index], central.psi_curve[:, index])
        assert np.array_equal(result[name].influence_curve, central.estimates[name].influence_curve)
    largest = np.max([p.structural_diagnostics.largest_share for p in result._repeats], axis=0)
    assert np.allclose(result.structural_diagnostics.largest_share, largest)
    drawn = [_limiting(part) for part in result._repeats]
    most = [max(cell.variance_shares.values()) for cell in drawn]
    assert np.argmax(most) != 0, "the first split must not hold the largest share"
    assert _limiting(result) == drawn[int(np.argmax(most))]


# ------------------------------------------------------------- the unit that stands alone


def _lone_cluster(clusters: int) -> pd.DataFrame:
    """A feature that is 1 on one cluster and about 1e-6 elsewhere."""
    rng = np.random.default_rng(1)
    frame = _frame(None, n=40 * clusters)
    labels = np.repeat(np.arange(clusters), 40)
    feature = np.where(labels == 0, 1.0, 1e-6 * rng.uniform(0.5, 1.5, labels.size))
    return frame.assign(id=labels, V=feature)


def _fit_lone(frame: pd.DataFrame, **settings: Any) -> StructuralNestedMeanResult:
    options: dict[str, Any] = {
        "outcome_learner": GLM(family="gaussian"),
        "treatment_learner": GLM(family="binomial"),
        "random_state": 0,
        "simultaneous": False,
        **settings,
    }
    columns = {key: options.pop(key) for key in ("id",) if key in options}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return StructuralNestedMean(blip_features={2: ["V"]}, **options).fit(
            frame, **{**COLUMNS, "baseline": ["W", "V"]}, **columns
        )


def test_a_cluster_that_alone_identifies_a_blip_is_refused() -> None:
    with pytest.raises(DataError, match="one cluster alone identifies a blip coefficient") as error:
        _fit_lone(_lone_cluster(30), id="id", n_folds=1)
    assert error.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    assert "at node 2" in str(error.value)


def test_a_row_that_alone_identifies_a_blip_is_refused() -> None:
    rng = np.random.default_rng(1)
    frame = _frame(None, n=400)
    feature = 1e-6 * rng.uniform(0.5, 1.5, 400)
    feature[17] = 1.0
    with pytest.raises(DataError, match="one row alone identifies a blip coefficient at node 2"):
        _fit_lone(
            frame.assign(V=feature),
            n_folds=5,
            treatment_learner=LogisticRegression(max_iter=1000),
        )


def test_a_withheld_interval_keeps_its_point_estimate_and_first_order_curve() -> None:
    result = _fit_lone(_lone_cluster(2), id="id", n_folds=1)
    assert result.inference_status == "no_cluster_variance_plugin"
    assert np.isfinite(result.psi("blip[A2:1:V]"))
    assert result.structural_diagnostics.largest_share[1] > 1.0 - 1e-8
    adaptive = _fit(_frame(8), n_folds=1, outcome_learner=LinearRegression())
    assert adaptive.inference_status == "adaptive_baseline_plugin"
    for index, name in enumerate(BLIPS):
        assert np.array_equal(adaptive[name].influence_curve, adaptive.psi_curve[:, index])


# ----------------------------------------------------------------- the limiting cell


def _limiting(result: Any, node: int = 2) -> module.LimitingCell:
    cell = result.structural_diagnostics.limiting_cell[node - 1]
    assert cell is not None
    return cell


def _warned(frame: pd.DataFrame, **settings: Any) -> list[str]:
    options: dict[str, Any] = {
        "blip_features": {1: [], 2: ["A1"]},
        "outcome_learner": GLM(family="gaussian"),
        "treatment_learner": GLM(family="binomial"),
        "n_folds": 1,
        "random_state": 0,
        "simultaneous": False,
        **settings,
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        StructuralNestedMean({"always": [1, 1], "never": [0, 0]}, reference="never", **options).fit(
            frame, **COLUMNS
        )
    return [str(w.message) for w in caught if issubclass(w.category, PositivityWarning)]


@pytest.mark.parametrize(
    ("rare", "affected", "spared"),
    [
        (0, ("blip[A1:1:intercept]", "blip[A2:1:A1]"), (CONTRAST, "blip[A2:1:intercept]")),
        (1, ("blip[A2:1:A1]", CONTRAST), ("blip[A1:1:intercept]", "blip[A2:1:intercept]")),
    ],
)
def test_the_warning_names_the_cell_and_the_estimates_that_rest_on_it(
    rare: int, affected: tuple[str, ...], spared: tuple[str, ...]
) -> None:
    (message,) = _warned(_frame(7, rare=rare))
    assert (
        "at node 2 (A2), the contrast of level 1 against level 0 where A1 = 1 holds about 6.9 "
        f"rows' worth of information. It rests on 7 rows with A1 = 1 at level {rare}."
    ) in message
    assert "carry a small-sample correction" in message
    for name in affected:
        assert name in message
    for name in spared:
        assert name not in message
    cell = _limiting(_fit(_frame(7, rare=rare), n_folds=1))
    assert (cell.node, cell.treatment, cell.cell) == (2, "A2", "A1 = 1")
    assert (cell.level, cell.reference, cell.rows) == ("1", "0", 7)
    assert cell.decided_by == (module.DecidingRows("A1 = 1", str(rare), 7),)
    assert set(affected) <= set(cell.affected)
    assert not set(spared) & set(cell.affected)


def _cell_of(low: int, high: int) -> pd.DataFrame:
    """``low`` rows at ``A2 = 0`` and ``high`` at ``A2 = 1`` where ``A1 = 1``."""
    frame = _frame(None, n=1_000)
    a1 = np.zeros(1_000, dtype=int)
    a1[: low + high] = 1
    a2 = np.tile([0, 1], 500)
    a2[: low + high] = np.repeat([0, 1], [low, high])
    order = np.random.default_rng(0).permutation(1_000)
    return frame.assign(A1=a1[order], A2=a2[order], L2=frame["W"] + a1[order])


def test_the_warning_starts_just_below_ten_rows_of_information() -> None:
    """``n0 n1 / (n0 + n1)`` is 10 exactly at 20 and 20 rows, and 9.74 at 19 and 20."""
    settings = {"treatment_learner": LogisticRegression(max_iter=1000), "n_folds": 5}
    assert not [m for m in _warned(_cell_of(20, 20), **settings) if "worth of information" in m]
    (message,) = [m for m in _warned(_cell_of(19, 20), **settings) if "worth of information" in m]
    assert "about 9.7 rows' worth of information" in message
    assert "19 rows with A1 = 1 at level 0 and 20 rows with A1 = 1 at level 1" in message


@pytest.mark.parametrize("seed", range(4))
def test_a_small_balanced_cell_names_both_levels_and_its_own_coefficient(seed: int) -> None:
    """Either level alone holds near half of the modifier's variance, so noise would decide."""
    frame = _cell_of(12, 12)
    rng = np.random.default_rng(seed)
    frame["Y"] = frame["L2"] + frame["A1"] + frame["A2"] + rng.normal(size=len(frame))
    result = _fit(frame, treatment_learner=LogisticRegression(max_iter=1000), n_folds=1)
    cell = _limiting(result)
    assert cell.decided_by == tuple(module.DecidingRows("A1 = 1", level, 12) for level in "01")
    assert "blip[A2:1:A1]" in cell.affected


def _borrowed() -> pd.DataFrame:
    """No row with ``W = A1 = 1`` takes ``A2 = 0``; 9 rows with ``W = 0, A1 = 1`` do."""
    frame = _frame(None, n=1_000, seed=4)
    w, a1 = frame["W"].to_numpy(), frame["A1"].to_numpy()
    a2 = np.where(a1 == 1, 1, frame["A2"].to_numpy())
    a2[np.flatnonzero((w == 0) & (a1 == 1))[:9]] = 0
    return frame.assign(A2=a2)


def test_an_empty_cell_names_the_rows_that_its_contrast_borrows() -> None:
    settings: dict[str, Any] = {
        "blip_features": {1: [], 2: ["W", "A1"]},
        "treatment_learner": LogisticRegression(max_iter=1000),
        "n_folds": 1,
    }
    (message,) = [m for m in _warned(_borrowed(), **settings) if "worth of information" in m]
    assert "where W = 1, A1 = 1 holds" in message
    assert "9 rows with W = 0, A1 = 1 at level 0" in message
    cell = _limiting(_fit(_borrowed(), **settings))
    assert module.DecidingRows("W = 0, A1 = 1", "0", 9) in cell.decided_by
    assert "blip[A2:1:A1]" in cell.affected


def test_the_deciding_groups_hold_the_share_their_definition_gives() -> None:
    """By count: ``n`` rows at a level hold ``1 / n`` over the sum of ``1 / n`` of both levels.

    10 against 28 names both (0.737), which weights without the count would not (0.887).  An
    exact 3 to 1 split names one group.  With three levels, the reference and the level of the
    contrast enter, and the third level does not.
    """
    cases: list[tuple[list[int], int, list[tuple[int, int]]]] = [
        ([7, 40], 1, [(0, 0)]),
        ([12, 12], 1, [(0, 0), (0, 1)]),
        ([10, 28], 1, [(0, 0), (0, 1)]),
        ([50, 40, 8], 2, [(0, 2)]),
        *(([n, 3 * n], 1, [(0, 0)]) for n in range(7, 40)),
    ]
    for counts, level, expected in cases:
        table = module._CellTable(("1",), (), np.ones((1, 1)), np.array([counts], dtype=float))
        assert module._deciding_groups(table, 0, level) == expected, counts


def test_the_variance_share_of_a_clustered_fit_sums_the_curve_by_cluster() -> None:
    frame = _frame(8).assign(id=np.repeat(np.arange(100), 10))
    result = _fit(frame, id="id")
    cell = _limiting(result)
    thin = (frame["A1"] == 1) & (frame["A2"] == 0)
    curve = pd.Series(result["blip[A2:1:A1]"].influence_curve)
    totals = curve.groupby(frame["id"]).sum()
    part = curve.where(thin.to_numpy(), 0.0).groupby(frame["id"]).sum()
    share = cell.variance_shares["blip[A2:1:A1]"]
    assert share == pytest.approx(float((part * totals).sum() / (totals**2).sum()), rel=1e-9)
    by_row = float((curve[thin.to_numpy()] ** 2).sum() / (curve**2).sum())
    assert abs(share - by_row) > 1e-3


def test_the_warning_is_silent_on_a_dense_design_and_a_dose_has_no_cell() -> None:
    assert not _warned(_frame(None))
    dense = _fit(_frame(None))
    assert min(_limiting(dense, node).information for node in (1, 2)) > 50
    assert max(dense.structural_diagnostics.largest_share) < 0.05
    frame = _frame(None).assign(A2=np.random.default_rng(0).normal(size=1_000))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dose = StructuralNestedMean(
            outcome_learner=GLM(family="gaussian"),
            treatment_learner=GLM(family="binomial"),
            regression_learner=GLM(family="gaussian"),
            n_folds=1,
            simultaneous=False,
        ).fit(frame, **COLUMNS, continuous_treatment=["A2"])
    assert dose.structural_diagnostics.limiting_cell[1] is None
    assert dose.structural_diagnostics.largest_share[1] > 0.0


def test_a_withheld_fit_warns_without_naming_a_correction() -> None:
    (message,) = _warned(_frame(7), outcome_learner=LinearRegression())
    assert "worth of information" in message
    assert "correction" not in message and "intervals" not in message


# ------------------------------------------------------------------------ the model check


def test_the_model_check_reads_the_first_order_curves(monkeypatch: pytest.MonkeyPatch) -> None:
    """A correction of the structural side alone would add variance to the difference."""
    result = _fit(_frame(None, n=400), n_folds=1)
    check = result.check_model()
    with monkeypatch.context() as patch:
        patch.setattr(
            module, "corrected_scores", lambda leverage, residuals, sigma: np.full((400, 3), np.nan)
        )
        stage_free = _fit(_frame(None, n=400), n_folds=1).check_model()
    assert np.array_equal(check.covariance, stage_free.covariance)
    assert check.reason == stage_free.reason


@pytest.mark.parametrize("rows", [1, 4], ids=["clusters of one row", "clusters of four"])
@pytest.mark.parametrize("scale", [1e-4, 1e-6, 1e-9])
def test_a_node_with_a_far_smaller_residual_keeps_its_variance(rows: int, scale: float) -> None:
    """The correction of a node does not depend on the size of another node's residual."""
    rng = np.random.default_rng(1)
    n = 400
    first, second = (np.tile([-0.5, 0.5], n // 2), np.tile([-0.5, -0.5, 0.5, 0.5], n // 4))
    noise = rng.normal(size=(n, 2))
    z_res = {(1, 1): first[:, None], (1, 2): second[:, None], (2, 2): second[:, None]}

    def solve(size: float) -> np.ndarray:
        stage = module._Stage(
            y=noise[:, 0],
            z=[first[:, None], second[:, None]],
            y_res=[noise[:, 0], size * noise[:, 1]],
            z_res=z_res,
        )
        cluster = np.arange(n) // rows
        solution = module._solve(stage, np.ones(n), correct=True, cluster=cluster)
        curve: np.ndarray = solution.reported_curve
        return curve[:, 1] / size

    # The first node's residual changes by the fitted second blip, which is of the small size.
    far, near = solve(scale), solve(1.0)
    assert np.std(far) == pytest.approx(np.std(near), rel=1e-3)

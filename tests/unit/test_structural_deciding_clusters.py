"""The Student t reference sized by the clusters that decide an estimate (X318).

:func:`cleverly.inference.cluster.deciding_clusters_df` is compared with the moments of the
quadratic form it approximates, written out as explicit matrices.  The degrees of freedom of a
fit are compared with :func:`_loop_df`, which reads the fit's record row by row and shares no
arithmetic with the shipped code.  Each term of the count can be small on a given design, so each
has a mutation on the estimate that it moves most.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import cleverly
from cleverly import _support
from cleverly._inference_status import FEW_DECIDING_UNITS_STATUS
from cleverly.exceptions import CapabilityError
from cleverly.inference import _projection_leverage
from cleverly.inference.cluster import deciding_clusters_df
from cleverly.inference.delta import Transform
from cleverly.inference.influence import ClusterReference
from cleverly.inference.results import median_derived
from cleverly.learners import GLM
from cleverly.longitudinal import StructuralNestedMean, StructuralNestedMeanResult
from cleverly.longitudinal import structural as module
from cleverly.validation import refute

from .test_structural_support import _assert_zero_plan_is_the_reference

INTERVAL = "cleverly-interval"
FIRST, SECOND, MODIFIER = "blip[A1:1:intercept]", "blip[A2:1:intercept]", "blip[A2:1:A1]"
ALWAYS, NEVER = "ey_regimen[always]", "ey_regimen[never]"
CONTRAST = "ate_regimen[always vs never]"

EQUAL = (10,) * 200
#: Two clusters hold every row with A1 = 1 and A2 = 0; the other estimates rest on all of them.
MIXED = ((50,) * 60, (4, 4))


def _panel(
    sizes: Sequence[int],
    thin: int | Sequence[int] | None = None,
    *,
    rare: int = 0,
    shared: float = 0.5,
    covariate: float = 1.0,
    seed: int = 0,
) -> pd.DataFrame:
    """A clustered two-node panel.

    ``thin`` rows with A1 = 1 take A2 = ``rare`` and every other one the other level: scattered
    for a count, or that many in each of the first clusters for a sequence.
    """
    rng = np.random.default_rng(seed)
    codes = np.repeat(np.arange(len(sizes)), sizes)
    n = codes.size
    w = rng.integers(0, 2, n)
    a1 = rng.binomial(1, 0.25 + 0.5 * w)
    a2 = rng.binomial(1, 0.5, n)
    if thin is not None:
        exposed = np.flatnonzero(a1 == 1)
        a2[exposed] = 1 - rare
        if isinstance(thin, int):
            a2[rng.choice(exposed, thin, replace=False)] = rare
        else:
            for cluster, count in enumerate(thin):
                a2[exposed[codes[exposed] == cluster][:count]] = rare
    l2 = w + a1 + rng.normal(size=n)
    y = covariate * w + l2 + a1 + (0.5 + 0.7 * a1) * a2 + rng.normal(size=n)
    y += shared * rng.normal(size=len(sizes))[codes]
    return pd.DataFrame({"W": w, "A1": a1, "L2": l2, "A2": a2, "Y": y, "id": codes})


def _fit(frame: pd.DataFrame, **settings: Any) -> StructuralNestedMeanResult:
    options: dict[str, Any] = {
        "blip_features": {1: [], 2: ["A1"]},
        "outcome_learner": GLM(family="gaussian"),
        "treatment_learner": GLM(family="binomial"),
        "n_folds": 5,
        "random_state": 0,
        "simultaneous": False,
        **settings,
    }
    columns = {"weights": options.pop("weights", None)}
    if options.pop("clustered", True):
        columns["id"] = "id"
    regimens = options.pop("regimens", {"always": [1, 1], "never": [0, 0]})
    options.setdefault("reference", "never")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return StructuralNestedMean(regimens, **options).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W"],
            time_varying=[[], ["L2"]],
            family="gaussian",
            **columns,
        )


def _warnings_of(frame: pd.DataFrame, **settings: Any) -> list[str]:
    return [warning.message for warning in _fit(frame, **settings).fit_warnings]


def _difference(values: np.ndarray) -> float:
    return float(values[0] - values[1])


# ---------------------------------------------------------------------- the closed form


def _moments_df(shares: np.ndarray) -> float:
    """``(E v)^2 / sum B^2`` of the sum of squared corrected totals, from explicit matrices."""
    p = shares / shares.sum()
    size = p.size
    corrected = (np.eye(size) - np.outer(p, np.ones(size))) / np.sqrt(1.0 - p)[:, None]
    covariance = corrected @ np.diag(p) @ corrected.T
    assert np.trace(covariance) == pytest.approx(1.0, rel=1e-9)
    return float(np.trace(covariance) ** 2 / np.sum(covariance**2))


@pytest.mark.parametrize("count", [2, 3, 5, 6, 30, 200])
def test_the_closed_form_is_the_two_moment_match(count: int) -> None:
    rng = np.random.default_rng(count)
    for power in (0.5, 1.0, 3.0):
        shares = rng.uniform(size=count) ** power
        assert deciding_clusters_df(shares) == pytest.approx(_moments_df(shares), rel=1e-10)


def test_the_match_is_close_and_not_exact_under_unequal_weights() -> None:
    """A row pulls a weighted mean by its weight and holds the variance of its squared weight."""

    def exact(weights: np.ndarray) -> float:
        pull, share = weights / weights.sum(), weights**2 / np.sum(weights**2)
        fitted = np.eye(weights.size) - pull[:, None] - pull + np.sum(pull**2)
        scaled = np.sqrt(share / np.diag(fitted))
        return float(1.0 / np.sum((scaled[:, None] * fitted * scaled) ** 2))

    few = np.array([1.0, 1.0, 1.0, 2.0])
    assert deciding_clusters_df(few**2) == pytest.approx(2.0)
    assert exact(few) == pytest.approx(1.96552, abs=1e-5)
    assert (
        exact(np.ones(6)) == pytest.approx(deciding_clusters_df(np.ones(6))) == pytest.approx(5.0)
    )
    for seed in range(20):
        weights = np.random.default_rng(seed).lognormal(0.0, 1.0, 12)
        assert deciding_clusters_df(weights**2) == pytest.approx(exact(weights), rel=0.15)


def test_equal_shares_give_one_less_than_the_clusters_at_any_scale() -> None:
    for count in (2, 3, 6, 40, 1_000):
        assert deciding_clusters_df(np.ones(count)) == count - 1
    # Three equal shares sit on the withholding line, so the value must be exactly 2.
    for scale in np.random.default_rng(0).lognormal(0.0, 20.0, 1_000):
        assert deciding_clusters_df(np.full(3, scale)) == 2.0


def test_two_clusters_give_one_at_any_split() -> None:
    for small in (0.5, 0.1, 1e-6, 1e-12, 1e-15):
        assert deciding_clusters_df(np.array([1.0 - small, small])) == 1.0


def test_one_dominant_cluster_is_finite_and_at_least_one() -> None:
    shares = np.concatenate([[1.0 - 1e-12], np.full(50, 1e-12 / 50)])
    assert 1.0 <= deciding_clusters_df(shares) < 1.0 + 1e-9


def test_the_order_and_the_empty_clusters_do_not_move_the_count() -> None:
    rng = np.random.default_rng(4)
    shares = rng.uniform(size=12)
    value = deciding_clusters_df(shares)
    assert deciding_clusters_df(rng.permutation(shares)) == value
    assert deciding_clusters_df(np.concatenate([[0.0], shares, np.zeros(9)])) == value


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_share_that_is_not_finite_is_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        deciding_clusters_df(np.array([bad, 1.0, 1.0]))


def test_no_share_reads_the_design_and_one_cluster_reads_no_freedom() -> None:
    assert deciding_clusters_df(np.zeros(5)) == np.inf
    assert deciding_clusters_df(np.array([0.0, 3.0])) == 0.0


# ------------------------------------------------------------------- the rule on a record


@pytest.mark.parametrize(
    ("clusters", "own", "expected"),
    [
        (200, np.inf, None),
        (200, 5.3, 5.3),
        (200, 38.4, 38.4),
        (200, 38.5, None),  # 39.5 clusters round to 40
        (20, 5.3, 5.3),
        (20, 30.0, 18),  # the design's J - 2 is the smaller
        (20, np.inf, 18),
        (20, 80.0, 18),
        (200, 2.0, 2),  # three equal clusters are shown
    ],
)
def test_the_reference_is_the_smaller_of_the_design_and_the_deciding_clusters(
    clusters: int, own: float, expected: float | None
) -> None:
    reference = ClusterReference(np.repeat(np.arange(clusters), 3), deciding_df={"e": own})
    assert reference.reference_df("e") == expected
    assert reference.withheld_status("e") is None
    assert reference.reference_df("other") == (None if clusters == 200 else 18)


@pytest.mark.parametrize("own", [0.0, 1.0, 1.99])
def test_fewer_than_three_deciding_clusters_supply_no_reference(own: float) -> None:
    reference = ClusterReference(np.repeat(np.arange(200), 3), deciding_df={"e": own})
    assert reference.withheld_status("e") == FEW_DECIDING_UNITS_STATUS
    with pytest.raises(ValueError, match="decide 'e'"):
        reference.reference_df("e")


# ------------------------------------------------------------------ the loadings of a fit


def _three_nodes() -> StructuralNestedMeanResult:
    """Three nodes, three levels at node 2, unequal clusters and lognormal weights."""
    rng = np.random.default_rng(11)
    codes = np.repeat(np.arange(60), rng.integers(4, 20, 60))
    n = codes.size
    w = rng.normal(size=n)
    a1 = rng.binomial(1, 1 / (1 + np.exp(-0.4 * w)))
    a2 = rng.integers(0, 3, n)
    a3 = rng.binomial(1, 0.35 + 0.3 * a1)
    y = w + a1 + 0.5 * a2 + (0.3 + 0.4 * w) * a3 + rng.normal(size=60)[codes] + rng.normal(size=n)
    frame = pd.DataFrame({"W": w, "A1": a1, "A2": a2, "A3": a3, "Y": y, "id": codes})
    frame["weight"] = rng.lognormal(0.0, 0.6, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return StructuralNestedMean(
            {"up": [1, 2, 1], "mid": [0, 1, 1], "none": [0, 0, 0]},
            reference="none",
            blip_features={1: ["W"], 2: ["A1"], 3: ["W", "A1"]},
            outcome_learner=GLM(family="gaussian"),
            treatment_learner=GLM(family="binomial"),
            regression_learner=GLM(),
            random_state=0,
            simultaneous=False,
        ).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2", "A3"],
            baseline=["W"],
            time_varying=[[], [], []],
            family="gaussian",
            id="id",
            weights="weight",
        )


@pytest.fixture(scope="module")
def three_nodes() -> StructuralNestedMeanResult:
    return _three_nodes()


@pytest.fixture(scope="module")
def thin() -> StructuralNestedMeanResult:
    return _fit(_panel(EQUAL, 6))


@pytest.fixture(scope="module")
def packed() -> StructuralNestedMeanResult:
    """Ten thin rows in four clusters, so rows and clusters count differently."""
    return _fit(_panel((20,) * 100, (4, 2, 2, 2)))


@pytest.fixture(scope="module")
def mixed() -> StructuralNestedMeanResult:
    return _fit(_panel(*MIXED))


@pytest.fixture(scope="module")
def mixed_repeated() -> StructuralNestedMeanResult:
    return _fit(_panel(*MIXED), n_folds=2, repeats=11)


def _record(result: StructuralNestedMeanResult) -> Any:
    record = result._repeats[0].reference_design
    assert record is not None
    return record


def _first_order(result: StructuralNestedMeanResult) -> dict[str, np.ndarray]:
    """The first-order curve of every estimate, from the correction-free functions."""
    data, config, part = result.data, result.config, result.repeats[0]
    record = _record(result)
    size = record.offsets[-1]
    # The stacked columns run by node, then feature, then level.
    columns = [
        module.blip_name(node, level, feature.name)
        for node in config.nodes
        for feature in node.features
        for level in node.levels
    ]
    curves = {name: part.psi_curve[:, index] for index, name in enumerate(columns)}
    w = np.asarray(data.weights, dtype=float) / np.mean(data.weights)
    psi = [matrix.reshape(-1) for matrix in part.coefficients]
    z = [module._z_observed(data, node) for node in config.nodes]
    adjusted = data.outcome - sum(block @ own for block, own in zip(z, psi, strict=True))
    mean_z = np.concatenate([np.mean(w[:, None] * block, axis=0) for block in z])
    mu0 = np.mean(w * adjusted)
    curves[module.REFERENCE_NAME] = w * (adjusted - mu0) - part.psi_curve @ mean_z
    for regimen in result.static_regimens:
        inputs = module._regimen_inputs(data, config.nodes, regimen.codes)
        curve = curves[module.REFERENCE_NAME].copy()
        start = 0
        for phi, coding, own in zip(inputs.phi, inputs.coding, psi, strict=True):
            mean = np.mean(w[:, None] * phi, axis=0)
            blip = own.reshape(phi.shape[1], coding.size)
            curve += w * ((phi - mean) @ blip @ coding)
            stop = start + own.size
            curve += part.psi_curve[:, start:stop] @ np.kron(mean, coding)
            start = stop
        assert start == size
        curves[f"ey_regimen[{regimen.label}]"] = curve
    curves.update(part.pure_curves)
    return curves


@pytest.mark.parametrize("case", ["three_nodes", "thin", "packed"])
def test_the_loadings_reproduce_every_first_order_curve(
    case: str, request: pytest.FixtureRequest
) -> None:
    """The witness of the gradient and of the own term: ``H_i' x_i`` is the curve of row i."""
    result = request.getfixturevalue(case)
    record, curves = _record(result), _first_order(result)
    assert set(curves) == set(result)
    for name, curve in curves.items():
        h, x = record._curve_parts({name: 1.0})
        scale = np.max(np.abs(curve))
        assert np.allclose(np.sum(h * x, axis=1), curve, rtol=0, atol=1e-10 * scale), name


# ----------------------------------------------------- the count, by loops, and its mutations


def _loop_df(
    result: StructuralNestedMeanResult,
    coefficients: Mapping[str, float],
    *,
    identity: bool = False,
    cross: bool = True,
    own_term: bool = True,
    by_row: bool = False,
    weighted: bool = True,
    subtract: float = 0.0,
) -> float:
    """``deciding_df`` from the definition, one row at a time. Each option breaks one part."""
    record = _record(result)
    n, times = record.residuals.shape
    size = record.offsets[-1]
    loading = sum(value * record.loadings[name] for name, value in coefficients.items())
    direction = np.linalg.inv(record.gram).T @ loading[:size]
    weights = record.weights if weighted else np.ones(n)
    h, x = np.zeros((n, times + 1)), np.zeros((n, times + 1))
    for i in range(n):
        for t in range(times):
            block = range(record.offsets[t], record.offsets[t + 1])
            h[i, t] = weights[i] * sum(record.design[i, j] * direction[j] for j in block)
            x[i, t] = record.residuals[i, t]
        h[i, times] = weights[i] if own_term else 0.0
        x[i, times] = sum(loading[size + k] * record.own[i, k] for k in range(record.own.shape[1]))
    sigma = np.zeros((times + 1, times + 1))
    for i in range(n):
        sigma += weights[i] * np.outer(x[i], x[i]) / np.sum(weights)
    if identity:
        sigma = np.eye(times + 1)
    if not cross:
        sigma = np.diag(np.diag(sigma))
    totals: dict[int, float] = {}
    for i in range(n):
        unit = i if by_row else int(record.cluster[i])
        totals[unit] = totals.get(unit, 0.0) + float(h[i] @ sigma @ h[i])
    shares = np.array([value for value in totals.values() if value > 0.0])
    return _moments_df(shares) - subtract


@pytest.mark.parametrize("case", ["three_nodes", "thin", "packed"])
def test_the_count_equals_an_independent_loop(case: str, request: pytest.FixtureRequest) -> None:
    result = request.getfixturevalue(case)
    for name in result:
        assert _record(result).deciding_df({name: 1.0}) == pytest.approx(
            _loop_df(result, {name: 1.0}), rel=1e-10
        ), name


@pytest.mark.parametrize(
    ("case", "name", "change"),
    [
        ("packed", FIRST, {"identity": True}),
        ("packed", FIRST, {"cross": False}),
        ("three_nodes", "ey_regimen[none]", {"own_term": False}),
        ("packed", MODIFIER, {"by_row": True}),
        ("three_nodes", "ey_regimen[none]", {"weighted": False}),
        ("packed", MODIFIER, {"subtract": 1.0}),
    ],
    ids=["identity", "cross", "own_term", "by_row", "weights", "minus_one"],
)
def test_each_part_of_the_count_is_seen(
    case: str, name: str, change: dict[str, Any], request: pytest.FixtureRequest
) -> None:
    """Deliberate mutations: the shipped value is far from the count with that part broken."""
    result = request.getfixturevalue(case)
    shipped = _record(result).deciding_df({name: 1.0})
    assert abs(_loop_df(result, {name: 1.0}, **change) / shipped - 1.0) > 1e-4


# --------------------------------------------------------- the exact law of the variance sum


def _quadratic(
    solve: Callable[[np.ndarray], Any], gradient: np.ndarray, cluster: np.ndarray
) -> float:
    """``2 (E Q)^2 / Var Q`` of the plain sum of squared corrected totals.

    With the nuisances and the design held fixed, the corrected totals are a linear map of the
    outcome.  Under independent unit normal outcomes ``Q = y'C'Cy`` has mean ``tr(CC')`` and
    variance ``2 tr((CC')^2)``.
    """
    n = cluster.size
    codes = np.unique(cluster, return_inverse=True)[1]
    factor = module._centring_factor(cluster, None)
    rows = np.column_stack(
        [
            np.bincount(codes, weights=(solve(unit).reported_curve @ gradient) / factor)
            for unit in np.eye(n)
        ]
    )
    covariance = rows @ rows.T
    return float(np.trace(covariance) ** 2 / np.sum(covariance**2))


def _count(stage: Any, solution: Any, gradient: np.ndarray, cluster: np.ndarray) -> float:
    ones = [np.ones((cluster.size, 1)) for _ in stage.z]
    record = module._reference_design(stage, solution, cluster, {}, {}, {}, ones)
    record.loadings["e"] = np.concatenate([gradient, np.zeros(record.own.shape[1])])
    return float(record.deciding_df({"e": 1.0}))


def test_the_count_is_exact_with_one_direction_and_one_thin_row_a_cluster() -> None:
    """One node, six thin rows in six clusters, equal weights and homoskedastic noise."""
    dense = 60
    design = np.zeros((6 + dense, 2))
    design[:6, 0] = np.tile([-0.5, 0.5], 3)
    design[6:, 1] = np.tile([-0.5, 0.5], dense // 2)
    cluster = np.concatenate([np.arange(6), 6 + np.arange(dense) // 4])

    def stage(y: np.ndarray) -> Any:
        return module._Stage(y=y, z=[design], y_res=[y], z_res={(1, 1): design})

    def solve(y: np.ndarray) -> Any:
        return module._solve(stage(y), np.ones(y.size), correct=True, cluster=cluster)

    y = np.random.default_rng(0).normal(size=len(design))
    gradient = np.array([1.0, 0.0])
    exact = _quadratic(solve, gradient, cluster)
    count = _count(stage(y), solve(y), gradient, cluster)
    assert count == pytest.approx(5.0, rel=1e-10)
    assert exact == pytest.approx(count, rel=1e-10)


@pytest.mark.parametrize("rare", [0, 1])
def test_the_count_is_within_three_percent_on_two_nodes(rare: int) -> None:
    """Two directions decide the first blip and the modifier, so the count approximates.

    The nuisances are the cell means, so the residual designs are the exact ones.  Six of 400 rows
    are thin.  The gap grows with that share: with six of 120 the count reads 5% high.
    """
    dense = 400
    a1 = np.repeat([0.0, 1.0], dense)
    a2 = np.concatenate([np.tile([0.0, 1.0], dense // 2), np.full(dense, 1.0 - rare)])
    a2[dense : dense + 6] = rare
    half = dense // 4
    cluster = np.concatenate([np.arange(dense) // 4, half + np.arange(dense) % half])
    ones = np.ones_like(a1)
    second = np.column_stack([ones, a1]) * a2[:, None]
    mean = np.array([a2[a1 == level].mean() for level in (0.0, 1.0)])[a1.astype(int)]
    z_res = {
        (1, 1): (a1 - 0.5)[:, None],
        (1, 2): second - second.mean(axis=0),
        (2, 2): np.column_stack([ones, a1]) * (a2 - mean)[:, None],
    }

    def stage(y: np.ndarray) -> Any:
        return module._Stage(y=y, z=[a1[:, None], second], y_res=[y, y], z_res=z_res)

    def solve(y: np.ndarray) -> Any:
        return module._solve(stage(y), np.ones(y.size), correct=True, cluster=cluster)

    y = np.random.default_rng(1).normal(size=2 * dense)
    solution = solve(y)
    # The exact law has unit-variance rows whose residual is the same at both nodes.
    solution = replace(solution, residuals=[np.ones_like(y), np.ones_like(y)])
    thin_rows = [np.array([0.0, 0.0, 1.0]), np.array([1.0, 0, 0] if rare == 0 else [1.0, 1, 1])]
    for gradient in thin_rows:
        exact = _quadratic(solve, gradient, cluster)
        assert _count(stage(y), solution, gradient, cluster) == pytest.approx(exact, rel=0.03)
        assert exact < 10


# --------------------------------------------------------------------- what a fit reports


def _without_the_rule(
    monkeypatch: pytest.MonkeyPatch, frame: pd.DataFrame, **settings: Any
) -> StructuralNestedMeanResult:
    """The fit with the reference it had before: the count of the whole fit alone."""
    with monkeypatch.context() as patch:
        patch.setattr(_projection_leverage, "deciding_clusters_df", lambda shares: float("inf"))
        return _fit(frame, **settings)


def test_a_thin_blip_reads_its_own_count_and_a_dense_one_is_unchanged(
    thin: StructuralNestedMeanResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _without_the_rule(monkeypatch, _panel(EQUAL, 6))
    for name in (FIRST, MODIFIER):
        df = thin[name].reference_df
        assert df is not None and 4.0 < df < 6.0
        half = stats.t.ppf(0.975, df) * thin[name].std_error
        assert thin[name].ci == pytest.approx((thin[name].psi - half, thin[name].psi + half))
        assert before[name].reference_df is None
        assert (thin[name].psi, thin[name].std_error) == (before[name].psi, before[name].std_error)
        width = np.diff(thin[name].ci) / np.diff(before[name].ci)
        assert width == pytest.approx(stats.t.ppf(0.975, df) / stats.norm.ppf(0.975), rel=1e-9)
    for name in (SECOND, "ey_reference", ALWAYS, NEVER, CONTRAST):
        assert thin[name].reference_df is None, name
        assert thin[name].ci == before[name].ci, name
        assert thin[name].pvalue == before[name].pvalue, name


def test_a_dense_fit_keeps_every_number(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _panel(EQUAL)
    result, before = _fit(frame), _without_the_rule(monkeypatch, frame)
    for name in result:
        assert result[name].reference_df is None
        assert (result[name].ci, result[name].pvalue) == (before[name].ci, before[name].pvalue)


def test_clusters_of_one_row_keep_the_reference_of_the_unclustered_fit() -> None:
    """Such a fit is an unclustered one, whose interval already reads the curve's own t."""
    frame = _panel((1,) * 1_000, 8, shared=0.0)
    result = _fit(frame)
    (cell,) = [w.message for w in result.fit_warnings if "worth of information" in w.message]
    assert "small-sample correction" in cell and "sized by the rows that decide them" in cell
    assert result._repeats[0].reference_design.cluster is None
    assert all(estimate.reference_df is None for estimate in result.values())
    plain = _fit(frame, clustered=False)
    assert {name: e.deciding_df for name, e in result.items()} == {
        name: e.deciding_df for name, e in plain.items()
    }
    assert result[MODIFIER].deciding_df == pytest.approx(7.0, abs=1.5)


def test_a_fit_of_few_clusters_takes_the_smaller_count() -> None:
    result = _fit(_panel((100,) * 20, 10))
    record = _record(result)
    for name, estimate in result.items():
        own = record.deciding_df({name: 1.0})
        assert estimate.reference_df == pytest.approx(min(18, own)), name
    assert result[FIRST].reference_df < 12 < result[SECOND].reference_df


def test_a_zero_weight_a_weight_scale_and_the_cluster_labels_change_nothing() -> None:
    frame = _panel(EQUAL, 8)
    frame["weight"] = np.random.default_rng(3).lognormal(0.0, 0.5, len(frame))
    extra = frame.iloc[:40].assign(Y=1e3, weight=0.0)
    options: dict[str, Any] = {"n_folds": 1, "weights": "weight"}
    base = _fit(frame, **options)
    renamed = frame.assign(id=1_000 - 3 * frame["id"], weight=7.0 * frame["weight"])
    other = _fit(renamed, **options)
    inert = _fit(pd.concat([frame, extra], ignore_index=True), **options)
    assert base[FIRST].reference_df is not None
    for name in base:
        for changed in (other, inert):
            if base[name].reference_df is None:
                assert changed[name].reference_df is None, name
            else:
                assert changed[name].reference_df == pytest.approx(
                    base[name].reference_df, rel=1e-8
                ), name


def test_a_repeated_fit_reads_the_smallest_count_of_its_splits_and_survives_a_save(
    tmp_path: Any,
) -> None:
    result = _fit(_panel(EQUAL, 12), n_folds=2, repeats=11)
    counts = [part.estimates[FIRST].reference_df for part in result._repeats]
    assert len(set(counts)) > 1
    assert result[FIRST].reference_df == min(counts)
    loaded = cleverly.load(result.save(tmp_path / "fit"))
    assert loaded[FIRST].reference_df == result[FIRST].reference_df
    assert _record(loaded).deciding_df({FIRST: 1.0}) == pytest.approx(
        _record(result).deciding_df({FIRST: 1.0}), rel=1e-10
    )
    first = result.contrast(_difference, [ALWAYS, NEVER])
    again = loaded.contrast(_difference, [ALWAYS, NEVER])
    assert again.ci == pytest.approx(first.ci, rel=1e-10)


def test_the_interval_the_p_value_and_the_test_agree_at_the_boundary(
    thin: StructuralNestedMeanResult,
) -> None:
    estimate = thin[FIRST]
    for limit in estimate.ci:
        assert estimate.wald_test(limit).pvalue == pytest.approx(0.05, rel=1e-6)


def test_the_band_goes_with_a_thin_member_and_stays_on_a_dense_fit() -> None:
    settings: dict[str, Any] = {"simultaneous": True, "n_multiplier": 200, "regimens": None}
    settings["reference"] = None
    band = _fit(_panel(EQUAL), **settings)
    assert band.simultaneous is not None
    none = _fit(_panel(EQUAL, 6), **settings)
    assert none.simultaneous is None
    text = " ".join(none.summary(detail="full").section("Settings").lines)
    assert "because fewer clusters or rows than that decide it" in text
    assert "its degrees of freedom are at most that number less one" in text


# --------------------------------------------------------------------- derived contrasts


@pytest.fixture(scope="module")
def strong() -> StructuralNestedMeanResult:
    """A covariate that dominates the levels' own terms, which their difference cancels."""
    return _fit(_panel(EQUAL, 8, rare=1, covariate=40.0), n_folds=1)


def _assert_same(derived: Any, reported: Any) -> None:
    assert derived.psi == pytest.approx(reported.psi, rel=1e-8)
    assert derived.std_error == pytest.approx(reported.std_error, rel=1e-6)
    assert derived.ci == pytest.approx(reported.ci, rel=1e-6)
    if reported.reference_df is None:
        assert derived.reference_df is None
    else:
        assert derived.reference_df == pytest.approx(reported.reference_df, rel=1e-6)


def test_a_contrast_of_levels_equals_the_regimen_contrast(
    strong: StructuralNestedMeanResult,
) -> None:
    derived = strong.contrast(_difference, [ALWAYS, NEVER])
    _assert_same(derived, strong[CONTRAST])
    # The smallest count of the inputs, the rule of the other results, would be far too large.
    inputs = [strong[name].reference_df or np.inf for name in (ALWAYS, NEVER)]
    assert min(inputs) > 3.0 * strong[CONTRAST].reference_df


def test_a_contrast_reads_the_within_cluster_count_of_its_own_curve() -> None:
    """110 unequal clusters with a shared effect of SD 1, which the difference cancels."""
    result = _fit(_panel((60,) * 10 + (14,) * 100, shared=1.0))
    _assert_same(result.contrast(_difference, [ALWAYS, NEVER]), result[CONTRAST])
    # The smallest df of the inputs would give the difference a t that it does not need.
    assert result[CONTRAST].reference_df is None
    assert max(result[name].reference_df for name in (ALWAYS, NEVER)) < 40
    # The mean keeps the shared effect.  Its deciding clusters alone would give it no t.
    mean = result.contrast(lambda p: 0.5 * (p[0] + p[1]), [ALWAYS, NEVER])
    assert mean.reference_df is not None and mean.reference_df < 40
    assert _record(result).deciding_df({ALWAYS: 0.5, NEVER: 0.5}) > 39.5


def test_a_ratio_and_a_transform_read_the_count_of_their_gradient(
    strong: StructuralNestedMeanResult,
) -> None:
    record = _record(strong)
    names = [ALWAYS, NEVER]
    top, bottom = strong[ALWAYS].psi, strong[NEVER].psi
    count = record.deciding_df({ALWAYS: 1.0 / bottom, NEVER: -top / bottom**2})
    ratio = strong.contrast(lambda p: p[0] / p[1], names, scale="ratio")
    assert ratio.reference_df == pytest.approx(count, rel=1e-6)
    logged = strong.contrast(lambda p: p[0] / p[1], names, transform=Transform.log())
    assert logged.reference_df == pytest.approx(count, rel=1e-6)
    twice = strong.contrast(lambda p: p[0] + p[1] - 2.0 * p[2], [ALWAYS, ALWAYS, NEVER])
    assert twice.reference_df == pytest.approx(strong[CONTRAST].reference_df, rel=1e-6)


def test_a_contrast_whose_thin_noise_cancels_keeps_the_normal_reference(
    thin: StructuralNestedMeanResult,
) -> None:
    """``first + modifier`` drops the thin cell: the effect of both nodes less the second blip."""
    assert thin[FIRST].reference_df is not None and thin[MODIFIER].reference_df is not None
    derived = thin.contrast(lambda p: p[0] + p[1], [FIRST, MODIFIER])
    assert derived.reference_df is None
    assert derived.std_error < 0.5 * thin[FIRST].std_error


def test_a_repeated_contrast_reads_each_split_at_its_own_record() -> None:
    result = _fit(_panel(EQUAL, 12), n_folds=2, repeats=11)
    derived = result.contrast(_difference, [FIRST, SECOND])
    counts = [
        part.reference_design.deciding_df({FIRST: 1.0, SECOND: -1.0}) for part in result._repeats
    ]
    assert len(set(counts)) > 1
    assert derived.reference_df == pytest.approx(min(counts), rel=1e-6)
    _assert_same(result.contrast(_difference, [ALWAYS, NEVER]), result[CONTRAST])


def test_median_derived_takes_exactly_one_callback(thin: StructuralNestedMeanResult) -> None:
    draws = [thin.estimates]
    for arguments in ({}, {"function": lambda e: e[FIRST], "indexed": lambda i, e: e[FIRST]}):
        with pytest.raises(TypeError, match="exactly one"):
            median_derived(draws, **arguments)


# --------------------------------------------------------------------------- withholding


@pytest.mark.parametrize("case", ["mixed", "mixed_repeated"])
def test_a_withheld_estimate_leaves_the_rest_of_the_result_working(
    case: str, request: pytest.FixtureRequest, tmp_path: Any
) -> None:
    result = request.getfixturevalue(case)
    assert result.inference_status == "influence_curve"
    for name in (FIRST, MODIFIER):
        estimate = result[name]
        assert estimate.inference == FEW_DECIDING_UNITS_STATUS
        assert np.isfinite(estimate.psi) and estimate.plugin_std_error > 0.0
        assert estimate.reference_df is None
        with pytest.raises(CapabilityError, match="fewer than 3 units decide"):
            _ = estimate.ci
    for name in (SECOND, "ey_reference", ALWAYS, NEVER, CONTRAST):
        assert result[name].inference == "influence_curve"
        assert np.all(np.isfinite(result[name].ci))
    text = " ".join(str(result.summary()).split())
    assert "Fewer than 3 clusters (rows, on data without clusters) decide this estimate" in text
    assert "few-deciding-units" not in str(result.summary())
    str(result.summary(detail="full"))
    assert len(result.to_frame()) == len(result)
    result.assess()
    loaded = cleverly.load(result.save(tmp_path / "fit"))
    assert loaded[FIRST].inference == FEW_DECIDING_UNITS_STATUS

    # A function of a withheld input is withheld, and one of shown inputs is shown.
    withheld = result.contrast(_difference, [FIRST, SECOND])
    assert withheld.inference == FEW_DECIDING_UNITS_STATUS and np.isfinite(withheld.psi)
    assert result.contrast(_difference, [ALWAYS, NEVER]).supplies_inference


def test_a_mixed_fit_plots_its_withheld_estimates_without_an_interval(
    mixed: StructuralNestedMeanResult,
) -> None:
    pyplot = pytest.importorskip("matplotlib.pyplot")
    from cleverly.plotting import forest

    figure = forest(mixed)
    texts = [text.get_text() for axes in figure.axes for text in axes.texts]
    assert sum(text.endswith("(no interval)") for text in texts) == 2
    assert f"{mixed[FIRST].psi:.3f} (no interval)" in texts
    segments = [c for axes in figure.axes for c in axes.collections if c.get_gid() == INTERVAL]
    assert len(segments) == len(mixed) - 2
    pyplot.close(figure)


def test_the_refuters_run_on_a_shown_and_a_withheld_estimate_of_one_fit(
    mixed: StructuralNestedMeanResult,
) -> None:
    """A withheld estimate has no interval, so its shift is read in plug-in standard errors."""
    for name, unit in ((SECOND, "standard errors"), (FIRST, "plug-in standard errors")):
        (check,) = refute(
            mixed, estimand=name, tests=("random_common_cause",), n_replicates=2
        ).tests
        assert check.statistic_name == f"paired shift in {unit}"
        assert np.isfinite(check.statistic)


def test_a_contrast_that_two_clusters_decide_is_withheld_though_its_inputs_are_shown() -> None:
    """The levels rest on every cluster through a strong covariate, and their difference on two."""
    frame = _panel((50,) * 60, (4, 4), rare=1, covariate=200.0)
    result = _fit(frame, n_folds=1)
    assert result[ALWAYS].supplies_inference and result[NEVER].supplies_inference
    assert result[CONTRAST].inference == FEW_DECIDING_UNITS_STATUS
    derived = result.contrast(_difference, [ALWAYS, NEVER])
    assert derived.inference == FEW_DECIDING_UNITS_STATUS
    assert derived.reference_df is None and derived.psi == pytest.approx(result[CONTRAST].psi)
    with pytest.raises(CapabilityError, match=r"the contrast 'ate_regimen\[always vs never\]'"):
        result.check_model(q_bounds=(-1e3, 1e3))


def test_the_model_check_runs_when_its_contrasts_are_shown(
    mixed: StructuralNestedMeanResult,
) -> None:
    bounds = (float(mixed.data.outcome.min()) - 1.0, float(mixed.data.outcome.max()) + 1.0)
    check = mixed.check_model(q_bounds=bounds, n_splits=2)
    assert check.names == (CONTRAST,)


def test_thin_rows_in_one_cluster_are_withheld() -> None:
    result = _fit(_panel((50,) * 60, (8,)), n_folds=1)
    assert _record(result).deciding_df({MODIFIER: 1.0}) == pytest.approx(1.0, abs=0.1)
    assert result[MODIFIER].inference == FEW_DECIDING_UNITS_STATUS
    assert result[SECOND].supplies_inference


def test_three_uneven_clusters_can_count_as_fewer_than_three() -> None:
    """The rule reads an effective count: a third cluster with one row adds little."""
    result = _fit(_panel((50,) * 60, (5, 5, 1)))
    assert 1.0 < _record(result).deciding_df({MODIFIER: 1.0}) < 2.0
    assert result[MODIFIER].inference == FEW_DECIDING_UNITS_STATUS
    assert result[SECOND].supplies_inference


def test_a_fit_withheld_as_a_whole_keeps_its_own_status() -> None:
    result = _fit(_panel((1_300, *(14,) * 50)))
    assert result.inference_status == "no_cluster_variance_plugin"
    assert result._repeats[0].reference_design is None
    derived = result.contrast(_difference, [ALWAYS, NEVER])
    assert derived.inference == "no_cluster_variance_plugin"
    with pytest.raises(CapabilityError, match="the fit takes the 'no_cluster_variance_plugin'"):
        result.check_model(q_bounds=(-20.0, 20.0))


# ------------------------------------------------------------------------------ warnings


def test_the_warnings_of_a_mixed_fit_name_the_withheld_estimates(
    mixed: StructuralNestedMeanResult,
) -> None:
    messages = [warning.message for warning in mixed.fit_warnings]
    (status,) = [text for text in messages if FEW_DECIDING_UNITS_STATUS in text]
    assert status.startswith(f"{FIRST}, {MODIFIER} of this StructuralNestedMean fit take")
    assert "this StructuralNestedMean fit takes" not in status
    (cell,) = [text for text in messages if "worth of information" in text]
    assert "correction" not in cell and "t distribution" not in cell


def test_the_thin_cell_warning_says_which_intervals_it_speaks_of() -> None:
    (cell,) = [t for t in _warnings_of(_panel(EQUAL, 6)) if "worth of information" in t]
    assert "carry a small-sample correction and read a t distribution sized by the clusters" in cell
    # One affected estimate shown and one withheld.
    result = _fit(_panel(*MIXED))
    limiting = result.structural_diagnostics.limiting_cell
    estimates = dict(result.estimates)
    estimates[MODIFIER] = replace(
        estimates[MODIFIER], inference="influence_curve", support=estimates[SECOND].support
    )
    with pytest.warns(match=r"No interval is reported for blip\[A1:1:intercept\]\.") as caught:
        module._warn_thin_cell(limiting, estimates, clustered=True)
    assert "carry a small-sample correction" in str(caught[0].message)


# ---------------------------------------------------------------------------- the support label


def test_a_thin_and_a_dense_estimate_of_equal_clusters_are_both_supported() -> None:
    result = _fit(_panel(EQUAL, 7), n_folds=10)
    thin, dense = result[FIRST], result[SECOND]
    assert thin.reference_df is not None and dense.reference_df is None
    row = next(row for row in _support.registered_rows() if row.id == "G42.clustered")
    assert {"wald", "wald_t"} <= row.kinds
    for estimate in (thin, dense, result[ALWAYS], result[NEVER], result[CONTRAST]):
        assert estimate.support.label == "supported"
        assert estimate.support.row == "G42.clustered"
        assert "snmm-clustered-thin" in estimate.support.evidence
    _assert_zero_plan_is_the_reference(result, "never")


@pytest.mark.parametrize(("thin", "seed"), [(7, 1), ((4, 4), 3)])
def test_cluster_restamping_distinguishes_measured_and_missed_regimens(
    thin: int | tuple[int, int], seed: int
) -> None:
    result = _fit(
        _panel(EQUAL, thin, rare=1, seed=seed),
        regimens={"always": [1, 1], "never": [0, 0], "early": [1, 0]},
        n_folds=10,
    )
    for name in (ALWAYS, CONTRAST):
        estimate = result[name]
        if isinstance(thin, int):
            assert estimate.reference_df is not None
        else:
            assert estimate.inference == FEW_DECIDING_UNITS_STATUS
            assert not estimate.supplies_inference
        assert estimate.support.label == "supported"
    _assert_zero_plan_is_the_reference(result, "never")
    assert result[NEVER].support.label == "supported"
    for name in ("ey_regimen[early]", "ate_regimen[early vs never]"):
        assert result[name].support.label == "experimental"
        assert result[name].support.row == "G42.clustered"
        assert result[name].support.row_record is not None


@pytest.mark.parametrize("scattered", [True, False])
def test_the_all_zero_mean_is_the_reference_mean_when_few_clusters_decide_it(
    scattered: bool,
) -> None:
    frame = _panel((14,) * 200)
    rng = np.random.default_rng(1)
    rare = rng.choice(len(frame), 28, replace=False) if scattered else np.arange(28)
    frame["A1"] = 1
    frame.loc[rare, "A1"] = 0
    # Both second treatments among the untreated, so the fit passes the cell floor.
    frame.loc[rare, "A2"] = np.arange(28) % 2
    result = _fit(frame, n_folds=10)
    never = result[NEVER]
    if scattered:
        assert never.reference_df is not None and never.supplies_inference
    else:
        assert never.inference == FEW_DECIDING_UNITS_STATUS
    assert never.support.label == "supported"
    assert never.support.row == "G42.clustered"
    _assert_zero_plan_is_the_reference(result, "never")


def test_a_point_only_check_covers_a_withheld_estimate_but_not_its_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = next(row for row in _support.registered_rows() if row.id == "G42.clustered")
    assert row.targets
    points = replace(row, targets=tuple(replace(t, interval="point") for t in row.targets))
    monkeypatch.setattr(_support, "registered_rows", lambda: (points,))
    withheld = _fit(_panel(EQUAL, (4, 4), rare=1, seed=3), n_folds=10)
    shown = _fit(_panel(EQUAL, 7, rare=1, seed=1), n_folds=10)
    for name in (ALWAYS, CONTRAST):
        assert not withheld[name].supplies_inference
        assert withheld[name].support.label == "supported"
        assert shown[name].supplies_inference
        assert shown[name].support.label == "experimental"
        assert shown[name].support.row_record is not None


def test_a_t_reads_experimental_without_its_licence(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = tuple(
        replace(row, kinds=row.kinds - {"wald_t"}) if row.id == "G42.clustered" else row
        for row in _support.registered_rows()
    )
    monkeypatch.setattr(_support, "registered_rows", lambda: rows)
    result = _fit(_panel(EQUAL, 7), n_folds=10)
    assert result[FIRST].support.label == "experimental"
    assert result[SECOND].support.label == "supported"


def test_uneven_clusters_stay_experimental_whatever_the_reference() -> None:
    result = _fit(_panel((24,) * 50 + (8,) * 100, 7))
    assert result[FIRST].reference_df is not None and result[SECOND].reference_df is None
    assert {result[FIRST].support.label, result[SECOND].support.label} == {"experimental"}

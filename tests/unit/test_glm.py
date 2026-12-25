"""The parametric GLM learner: its fit, its aliasing and its estimating-equation pieces."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly.exceptions import DataError
from cleverly.learners import GLM, fit_learner, predict_mean
from cleverly.learners import glm as glm_module
from cleverly.learners._fitting import predict_probabilities


def _law(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    weights = rng.uniform(0.5, 2.0, n)
    probability = 1.0 / (1.0 + np.exp(-(0.3 + x @ np.array([0.5, -0.4, 0.2]))))
    return x, (rng.uniform(size=n) < probability).astype(int), weights


def _unpenalized(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> LogisticRegression:
    return LogisticRegression(C=np.inf, tol=1e-12, max_iter=10_000).fit(x, y, weights)


def test_binomial_equals_the_unpenalized_logistic_mle() -> None:
    x, y, weights = _law()
    model = GLM().fit(x, y, weights)
    reference = _unpenalized(x, y, weights)
    assert model.family_ == "binomial"
    expected = np.r_[reference.intercept_, reference.coef_[0]]
    np.testing.assert_allclose(model.coef_, expected, atol=1e-6)
    np.testing.assert_allclose(predict_mean(model, x, "classification"), model.predict(x))


def test_multinomial_equals_the_unpenalized_softmax_mle() -> None:
    x, _, weights = _law()
    labels = np.random.default_rng(1).integers(0, 3, x.shape[0])
    model = GLM().fit(x, labels, weights)
    reference = _unpenalized(x, labels, weights)
    assert model.family_ == "multinomial"
    np.testing.assert_allclose(model.predict_proba(x), reference.predict_proba(x), atol=1e-6)
    np.testing.assert_allclose(
        predict_probabilities(model, x, [0.0, 1.0, 2.0]), model.predict_proba(x)
    )


def test_fractional_target_is_quasi_binomial_and_solves_its_score() -> None:
    x, _, weights = _law()
    target = np.random.default_rng(2).uniform(0.1, 0.9, x.shape[0])
    model = GLM().fit(x, target, weights)
    assert model.family_ == "binomial"
    score = model.score_contributions(x, target, weights).sum(axis=0)
    assert np.max(np.abs(score)) < 1e-8


def test_gaussian_is_weighted_least_squares() -> None:
    x, _, weights = _law()
    target = x @ np.array([1.0, 2.0, 3.0]) + 5.0 + np.random.default_rng(3).normal(size=x.shape[0])
    model = GLM().fit(x, target, weights)
    assert model.family_ == "gaussian"
    root = np.sqrt(weights)
    expected, *_ = np.linalg.lstsq(model.design(x) * root[:, None], target * root, rcond=None)
    np.testing.assert_allclose(model.coef_, expected, rtol=1e-10)


@pytest.mark.parametrize("labels", [False, True])
def test_jacobian_and_information_match_finite_differences(labels: bool) -> None:
    x, y, weights = _law()
    target = np.random.default_rng(1).integers(0, 3, x.shape[0]) if labels else y
    model = GLM().fit(x, target, weights)
    coef = model.coef_.copy()
    jacobian = model.mean_jacobian(x)
    information = model.information(x, weights)
    step = 1e-6
    for k in range(model.n_parameters):
        model.coef_ = coef.copy()
        base_mean = model.predict_proba(x)
        base_score = model.score_contributions(x, target, weights).sum(axis=0)
        moved = coef.copy()
        moved.flat[k] += step
        model.coef_ = moved
        slope = (model.predict_proba(x) - base_mean) / step
        score_slope = (
            model.score_contributions(x, target, weights).sum(axis=0) - base_score
        ) / step
        model.coef_ = coef
        analytic = jacobian[:, :, k] if labels else jacobian[:, k]
        numeric = slope if labels else slope[:, 1]
        np.testing.assert_allclose(numeric, analytic, atol=1e-5)
        np.testing.assert_allclose(-score_slope, information[:, k], rtol=1e-4, atol=1e-4)


def test_aliased_columns_leave_the_design() -> None:
    x, y, _ = _law()
    design = np.column_stack([x, np.ones(x.shape[0]), 2.0 * x[:, 0]])
    model = GLM().fit(design, y)
    np.testing.assert_array_equal(model.active_, [True, True, True, True, False, False])
    np.testing.assert_allclose(model.predict(design), GLM().fit(x, y).predict(x), atol=1e-10)


def test_aliasing_reads_only_rows_with_positive_weight() -> None:
    x, y, _ = _law()
    weights = np.ones(x.shape[0])
    constant = np.where(np.arange(x.shape[0]) < 50, 0.0, 1.0)
    weights[:50] = 0.0
    model = GLM().fit(np.column_stack([x, constant]), y, weights)
    assert not model.active_[-1]


def test_interactions_build_every_product_of_distinct_columns() -> None:
    x = np.arange(12.0).reshape(4, 3)
    design = GLM(interactions=3).full_design(x)
    expected = np.column_stack(
        [
            np.ones(4),
            x,
            x[:, 0] * x[:, 1],
            x[:, 0] * x[:, 2],
            x[:, 1] * x[:, 2],
            x[:, 0] * x[:, 1] * x[:, 2],
        ]
    )
    np.testing.assert_array_equal(design, expected)


def test_separation_is_refused() -> None:
    x = np.array([[0.0], [0.0], [1.0], [1.0]])
    with pytest.raises(DataError, match="separation"):
        GLM().fit(x, np.array([0, 0, 1, 1]))


def test_one_label_is_refused() -> None:
    with pytest.raises(DataError, match="every fit row holds the label"):
        GLM().fit(np.ones((3, 1)), np.array([1, 1, 1]))


def test_fit_learner_routes_weights_and_clones() -> None:
    x, y, weights = _law()
    template = GLM()
    model = fit_learner(template, x, y, weights)
    assert not hasattr(template, "coef_")
    np.testing.assert_allclose(model.coef_, GLM().fit(x, y, weights).coef_)


def test_binomial_family_refuses_more_than_two_labels() -> None:
    x, _, _ = _law()
    labels = np.arange(x.shape[0]) % 3
    with pytest.raises(ValueError, match="takes two labels"):
        GLM(family="binomial").fit(x, labels)


# ------------------------------------------------- row blocks against the whole design


def _dense_fit(
    design: np.ndarray, y: np.ndarray, weights: np.ndarray, family: str
) -> dict[str, np.ndarray]:
    """The fit on the whole ``(n, P)`` design: Gram-Schmidt, ``lstsq`` and Newton, written here."""
    positive = weights > 0
    root = np.sqrt(weights[positive])[:, None]
    weighted = design[positive] * root
    active = np.zeros(design.shape[1], dtype=bool)
    basis: list[np.ndarray] = []
    for column in range(design.shape[1]):
        vector = weighted[:, column].copy()
        norm = np.linalg.norm(vector)
        if norm == 0.0:
            continue
        for unit in basis:
            vector -= (unit @ vector) * unit
        residual = np.linalg.norm(vector)
        if residual > 1e-11 * norm:
            basis.append(vector / residual)
            active[column] = True
    x = design[:, active]
    alias = np.linalg.lstsq(weighted[:, active], weighted[:, ~active], rcond=None)[0]
    if family == "gaussian":
        scale = np.sqrt(weights)
        coef = np.linalg.lstsq(x * scale[:, None], y * scale, rcond=None)[0]
        return {"active": active, "alias": alias, "coef": coef, "steps": np.array(0)}
    labels = np.unique(y) if family == "multinomial" else np.array([0, 1])
    target = (
        (y[:, None] == labels[None, 1:]).astype(float)
        if family == "multinomial"
        else y.astype(float)[:, None]
    )
    p, k = x.shape[1], target.shape[1]
    coef = np.zeros((k, p))
    steps = 0
    while steps < 100:
        steps += 1
        odds = np.exp(x @ coef.T)
        mean = odds / (1.0 + odds.sum(axis=1, keepdims=True))
        score = ((target - mean) * weights[:, None]).T @ x
        information = np.zeros((k * p, k * p))
        for a in range(k):
            for b in range(k):
                factor = weights * mean[:, a] * (float(a == b) - mean[:, b])
                information[a * p : (a + 1) * p, b * p : (b + 1) * p] = (x * factor[:, None]).T @ x
        move = np.linalg.solve(information, score.reshape(-1)).reshape(k, p)
        coef = coef + move
        if np.max(np.abs(move)) <= 1e-10 * (1.0 + np.max(np.abs(coef))):
            break
    return {
        "active": active,
        "alias": alias,
        "coef": coef if family == "multinomial" else coef[0],
        "steps": np.array(steps),
    }


#: More rows than one block of a narrow design holds.
_BLOCK = glm_module._BLOCK_ROWS


def _blocked_case(
    n: int, family: str, shape: str, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Covariates of a given ``shape``, a target of ``family`` and weights with zeros."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    weights = np.where(rng.random(n) < 0.2, 0.0, rng.uniform(0.5, 2.0, n))
    if shape == "aliased":
        x = np.column_stack(
            [x[:, :2], np.zeros(n), x[:, 0] - 2.0 * x[:, 1], np.full(n, 3.0), x[:, 2:]]
        )
        # A column that varies only on rows of weight zero is constant on the fit rows.
        x = np.column_stack([x, np.where(weights > 0, 1.0, x[:, 0])])
    eta = 0.3 * x[:, 0] - 0.4 * x[:, 1] + 0.2 * x[:, -1]
    if family == "gaussian":
        return x, eta + rng.normal(size=n), weights
    if family == "binomial":
        return x, (rng.random(n) < 1.0 / (1.0 + np.exp(-eta))).astype(int), weights
    return x, np.digitize(eta + rng.logistic(size=n), [-0.7, 0.9]), weights


def _assert_is_the_dense_fit(
    x: np.ndarray, y: np.ndarray, weights: np.ndarray, family: str, interactions: int = 1
) -> GLM:
    model = GLM(family=family, interactions=interactions).fit(x, y, weights)  # type: ignore[arg-type]
    dense = _dense_fit(model.full_design(x), y, weights, family)
    np.testing.assert_array_equal(model.active_, dense["active"])
    assert model.n_iter_ == int(dense["steps"])
    np.testing.assert_allclose(model.coef_, dense["coef"], rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(model.alias_, dense["alias"], rtol=1e-9, atol=1e-11)
    return model


@pytest.mark.parametrize("n", [300, _BLOCK, _BLOCK + 1, 2 * _BLOCK + 500])
@pytest.mark.parametrize("shape", ["plain", "aliased"])
@pytest.mark.parametrize("family", ["binomial", "gaussian", "multinomial"])
def test_a_blocked_fit_is_the_dense_fit(family: str, shape: str, n: int) -> None:
    """X137: one block, a full block, one row over, and three blocks."""
    x, y, weights = _blocked_case(n, family, shape)
    model = _assert_is_the_dense_fit(x, y, weights, family)
    assert bool(np.all(model.active_)) == (shape == "plain")


@pytest.mark.parametrize("family", ["binomial", "gaussian", "multinomial"])
def test_a_blocked_fit_with_products_is_the_dense_fit(family: str) -> None:
    x, y, weights = _blocked_case(_BLOCK + 700, family, "aliased")
    _assert_is_the_dense_fit(x, y, weights, family, interactions=2)


@pytest.mark.parametrize("family", ["binomial", "gaussian"])
def test_a_fit_with_fewer_rows_than_columns_is_the_dense_fit(family: str) -> None:
    rng = np.random.default_rng(4)
    x = rng.normal(size=(6, 9))
    y = rng.uniform(0.3, 0.7, 6)
    model = _assert_is_the_dense_fit(x, y, np.ones(6), family)
    assert np.count_nonzero(model.active_) == 6


def _between_the_cuts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A kept column whose singular value lies under the rank cut of the design's row count.

    The column is no combination of the others, so Gram-Schmidt keeps it at any scale. Its
    relative singular value is above ``eps`` times the columns and below ``eps`` times the rows.
    """
    x, y, weights = _blocked_case(2 * _BLOCK, "gaussian", "plain")
    x[:, 3] *= 3e-13
    eps = np.finfo(float).eps
    values = np.linalg.svd(np.column_stack([np.ones(len(x)), x]), compute_uv=False)
    assert 10 * eps * x.shape[1] < values[-1] / values[0] < 0.5 * eps * len(x)
    return x, y, weights


def test_the_rank_rule_reads_the_rows_of_the_design() -> None:
    x, y, weights = _between_the_cuts()
    model = _assert_is_the_dense_fit(x, y, weights, "gaussian")
    assert np.all(model.active_)


def _mutate(monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    if mutation == "last_block_dropped":
        blocks = GLM._blocks

        def short(self: GLM, x: Any, *, full: bool = False) -> Iterator[Any]:
            held = list(blocks(self, x, full=full))
            yield from held[:-1] if len(held) > 1 else held

        monkeypatch.setattr(GLM, "_blocks", short)
    elif mutation == "default_rank_rule":
        monkeypatch.setattr(
            glm_module,
            "_least_squares",
            lambda design, target, *, n_rows: np.linalg.lstsq(design, target, rcond=None)[0],
        )
    else:
        factor = glm_module._weighted_r

        def kept(blocks: Any, n_columns: int) -> Any:
            return factor(((d, np.where(w > 0, w, 1.0)) for d, w in blocks), n_columns)

        monkeypatch.setattr(glm_module, "_weighted_r", kept)


@pytest.mark.parametrize(
    ("mutation", "family"),
    [
        ("last_block_dropped", "binomial"),
        ("last_block_dropped", "gaussian"),
        ("last_block_dropped", "multinomial"),
        ("default_rank_rule", "gaussian"),
        ("zero_weight_rows_kept", "binomial"),
        ("zero_weight_rows_kept", "gaussian"),
    ],
)
def test_the_dense_comparison_sees_each_mutation(
    mutation: str, family: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if mutation == "default_rank_rule":
        x, y, weights = _between_the_cuts()
    else:
        x, y, weights = _blocked_case(_BLOCK + 700, family, "aliased")
    _mutate(monkeypatch, mutation)
    # A column wrongly kept can also leave the information singular.
    with pytest.raises((AssertionError, DataError)):
        _assert_is_the_dense_fit(x, y, weights, family)


@pytest.mark.parametrize("family", ["binomial", "multinomial"])
@pytest.mark.parametrize("n", [600, _BLOCK + 600])
def test_separation_is_refused_at_any_block_count(family: str, n: int) -> None:
    """Rounding can decide which of the three separation errors comes first, so any passes."""
    x, _, _ = _blocked_case(n, "gaussian", "plain")
    y = (x[:, 0] > 0).astype(int)
    if family == "multinomial":
        y = y + (x[:, 0] > 1)
    with pytest.raises(DataError, match="separation"):
        GLM().fit(x, y)


@pytest.mark.parametrize("n", [300, _BLOCK + 700])
@pytest.mark.parametrize("family", ["binomial", "gaussian", "multinomial"])
def test_the_blocked_products_are_the_dense_products(family: str, n: int) -> None:
    x, y, weights = _blocked_case(n, family, "aliased")
    model = GLM().fit(x, y, weights)
    design = model.design(x)
    rng = np.random.default_rng(9)
    p = design.shape[1]
    for right in (rng.normal(size=p), rng.normal(size=(p, 3))):
        np.testing.assert_allclose(model.design_dot(x, right), design @ right, rtol=1e-10)
    for left in (rng.normal(size=n), rng.normal(size=(n, 3))):
        np.testing.assert_allclose(model.design_tdot(x, left), design.T @ left, rtol=1e-10)
    residual = model.score_residual(x, y, weights)
    assert residual.shape == ((n, 2) if family == "multinomial" else (n,))
    # The factor, one column per row of ``coef_``, times the design gives the score rows.
    columns = residual.reshape(n, -1)
    rows = np.concatenate([design * column[:, None] for column in columns.T], axis=1)
    np.testing.assert_array_equal(model.score_contributions(x, y, weights), rows)
    # The information against the dense products of the mean's Jacobian.
    mean = model.predict(x) if family != "multinomial" else model.predict_proba(x)
    jacobian = model.mean_jacobian(x)
    if family == "gaussian":
        dense = (jacobian * weights[:, None]).T @ jacobian
    elif family == "binomial":
        dense = (design * (weights * mean * (1.0 - mean))[:, None]).T @ design
    else:
        dense = np.einsum("n,nkp,nkq->pq", weights, jacobian, jacobian / mean[:, :, None])
    np.testing.assert_allclose(model.information(x, weights), dense, rtol=1e-9, atol=1e-8)
    outside = np.any(
        np.abs(model.full_design(x)[:, ~model.active_] - design @ model.alias_)
        > 1e-8 * np.maximum(1.0, np.abs(model.full_design(x)[:, ~model.active_])),
        axis=1,
    )
    np.testing.assert_array_equal(model.outside_span(x), outside)
    assert outside.any() and not outside[weights > 0].any()


def test_nearly_collinear_fits_converge_as_often_as_whole_design_newton() -> None:
    """The rounding of the score and information products decides these fits.

    A row-ordered design block stalled the step rule in 55 of the first 150 seeds, against 10 for
    Newton on the whole active design, which is the reference here.
    """

    def whole_design(x: np.ndarray, y: np.ndarray) -> bool:
        design = np.asfortranarray(np.column_stack([np.ones(len(x)), x]))
        coef = np.zeros(design.shape[1])
        for _ in range(100):
            mu = glm_module._expit(design @ coef)
            information = (design * (mu * (1.0 - mu))[:, None]).T @ design
            move = np.linalg.solve(information, design.T @ (y - mu))
            coef = coef + move
            if np.max(np.abs(move)) <= GLM().tol * (1.0 + np.max(np.abs(coef))):
                return True
        return False

    stalled = {"blocks": 0, "whole": 0}
    for seed in range(150):
        rng = np.random.default_rng(10**7 + seed)
        x = rng.normal(size=(300, 4))
        x[:, 3] = x[:, 0] + 1e-7 * rng.normal(size=300)
        y = (rng.random(300) < glm_module._expit(x[:, 0])).astype(float)
        stalled["whole"] += not whole_design(x, y)
        try:
            GLM(family="binomial").fit(x, y)
        except DataError:
            stalled["blocks"] += 1
    assert stalled["blocks"] <= 2 * stalled["whole"] + 10, stalled


def test_an_empty_design_predicts_an_empty_array() -> None:
    x, y, weights = _law()
    model = GLM().fit(x, y, weights)
    assert model.predict(x[:0]).shape == (0,)
    assert model.predict_proba(x[:0]).shape == (0, 2)


def test_a_length_mismatch_is_refused() -> None:
    """A sum over row blocks would leave the extra rows out without a word."""
    x, y, weights = _law()
    with pytest.raises(ValueError, match="the target has 400 rows"):
        GLM().fit(x[:-1], y)
    with pytest.raises(ValueError, match="sample_weight has 400 rows"):
        GLM().fit(x[:-1], y[:-1], weights)
    model = GLM().fit(x, y, weights)
    with pytest.raises(ValueError, match="values has 400 rows"):
        model.design_tdot(x[:-1], weights)

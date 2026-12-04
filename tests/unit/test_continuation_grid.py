"""X139 B1: the continuation's bin hazards on the visit grid without the ``(c U, d)`` repeat."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from cleverly.survival import _longitudinal_nuisance as N
from cleverly.survival._longitudinal_nuisance import ContinuationModel, _SoftLogistic

BINS = np.array([10.0, 20.0])


def _data(seed: int = 0, c: int = 300, p: int = 6) -> tuple[Any, ...]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(c, p)) + 3.0  # a nonzero mean, so the folded intercept matters
    u = rng.uniform(0.0, 20.0, size=c)
    labels = rng.dirichlet(np.ones(5), size=c)[:, :4].reshape(c, 2, 2)
    # Visit times past both bins and between them: the live mask has cells to drop.
    grid = np.sort(np.r_[rng.uniform(0.0, 24.0, size=90), 10.0, 20.0, 23.0])
    return x, u, labels, grid


def _stacked(model: Any, x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Today's evaluation: :meth:`hazards` on the full ``(c U)`` repeat."""
    J, c, U, B = len(model.models), x.shape[0], grid.size, model.bins.size
    pairs = model.hazards(np.repeat(x, U, axis=0), np.tile(grid, c))
    return pairs.reshape(J, c, U, B)


def _bound(model: ContinuationModel, x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Twice the rounding bound of plan 11.4 per cell, summed over the causes of the chain."""
    from scipy.special import expit

    p = x.shape[1]
    d = p + 1 + model.bins.size
    gamma = (d + 4) * np.finfo(float).eps / (1 - (d + 4) * np.finfo(float).eps)
    total = np.zeros((x.shape[0], grid.size, model.bins.size))
    for member in model.models:
        terms = N._linear_terms(member)
        if isinstance(terms, float):
            continue
        weights, intercept = terms
        source = member.model_ if hasattr(member, "model_") else member
        scaler = source.pipeline_.named_steps["scale"]
        raw = source.pipeline_.named_steps["model"]
        logit = (
            (x @ weights[:p])[:, None, None]
            + (grid * weights[p])[None, :, None]
            + weights[p + 1 :][None, None, :]
            + intercept
        )
        prob = expit(logit)
        size = (
            (np.abs(x) @ np.abs(weights[:p]))[:, None, None]
            + np.abs(grid * weights[p])[None, :, None]
            + np.abs(weights[p + 1 :])[None, None, :]
            + abs(float(scaler.mean_ @ weights))
            + abs(float(raw.intercept_[0]))
        )
        total += 2.0 * prob * (1.0 - prob) * gamma * size
    return total


@pytest.fixture(scope="module")
def fitted() -> tuple[ContinuationModel, np.ndarray, np.ndarray]:
    x, u, labels, grid = _data()
    model = ContinuationModel.fit(
        None, x, u, labels, np.ones(len(u)), BINS, np.arange(len(u)) % 5, 0
    )
    return model, x, grid


def test_the_linear_path_matches_the_stacked_evaluation(fitted: Any) -> None:
    # Mutation controls (each fails here): the scaler's mean left out of the folded intercept
    # (the features have mean 3); the weights not divided by the scale; the live mask dropped
    # (grid times past both bins); ``taken`` not carried to the second cause.
    model, x, grid = fitted
    assert all(isinstance(m, N._DefaultContinuation) for m in model.models)
    got = model.grid_hazards(x, grid)
    want = _stacked(model, x, grid)
    bound = _bound(model, x, grid)
    for j in range(len(model.models)):
        assert np.all(np.abs(got[j] - want[j]) <= bound + 1e-300)
    assert np.all(got[:, :, grid >= BINS[-1]] == 0.0)
    assert np.any(want[1] > 0)  # the chain's witness: the second cause has mass


def test_constant_and_float_members_take_the_linear_path() -> None:
    x, u, labels, grid = _data(1)
    member = _SoftLogistic(np.inf, 0).fit(
        np.c_[x, u, np.eye(2)[(u > 10).astype(int)]], labels[:, 0, 0] * 0.0, np.ones(len(u))
    )
    assert member.constant_ == 0.0
    fitted = _SoftLogistic(np.inf, 0).fit(
        np.c_[x, u, np.eye(2)[(u > 10).astype(int)]],
        labels[:, 0, 0] / labels[:, 0].sum(1).max(),
        np.ones(len(u)),
    )
    model = ContinuationModel([0.25, member, fitted, 1.0], BINS)
    got = model.grid_hazards(x, grid)
    want = _stacked(model, x, grid)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-15)
    assert np.all(got[1] == 0.0)  # the constant-zero member
    assert np.any(got[3] > 0)  # the float one takes what the earlier causes left


def test_any_other_learner_takes_the_generic_path(monkeypatch: pytest.MonkeyPatch) -> None:
    x, u, labels, grid = _data(2)

    class Clipped(LinearRegression):
        pass

    model = ContinuationModel.fit(
        Clipped(), x, u, labels, np.ones(len(u)), BINS, np.arange(len(u)) % 5, 0
    )
    assert N._linear_terms(model.models[0]) is None
    want = _stacked(model, x, grid)
    for cells in (N.CONTINUATION_CELLS, 37, 1):
        monkeypatch.setattr(N, "CONTINUATION_CELLS", cells)
        got = model.grid_hazards(x, grid)
        # The same predictions on fewer rows: equal up to the learner's rounding on row subsets.
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15)


def test_a_block_with_no_live_bin_predicts_nothing() -> None:
    x, u, labels, _ = _data(3)
    model = ContinuationModel.fit(
        LinearRegression(), x, u, labels, np.ones(len(u)), BINS, np.arange(len(u)) % 5, 0
    )
    assert np.all(model.grid_hazards(x[:3], np.array([20.0, 25.0])) == 0.0)

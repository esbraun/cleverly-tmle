"""The default treatment selection on designs built per row set is the array route's (X171-F8).

``_fit_propensity`` given a callable builds each fold's design once, standardizes it in place
with moments taken a block of rows at a time (``_standardize``), and builds a fold's held-out
design only after its candidates are fitted. Its losses and predictions must be the array
route's, so the continuous-time longitudinal results do not move.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from cleverly.survival import engine
from cleverly.survival.engine import _fit_propensity, _standardize


def _design(n: int, q: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, q)) * rng.uniform(0.1, 50.0, q) + rng.normal(size=q) * 20.0
    X[:, 0] = 3.7  # a constant column: the scaler's near-constant rule gives it scale 1
    X[:, 1] = rng.uniform(size=n) < 0.3
    return X


@pytest.mark.parametrize("block", [7, 64, 4096])
@pytest.mark.parametrize(("n", "q"), [(5, 3), (300, 2), (1000, 9)])
def test_standardize_is_the_default_scaler(n: int, q: int, block: int, monkeypatch) -> None:
    monkeypatch.setattr(engine, "_SCALING_BLOCK", block)
    X = _design(n, q, seed=n + q)
    expected = X.copy()
    scaler = StandardScaler(copy=False).fit(expected)
    scaler.transform(expected)
    mean, scale = _standardize(X)
    # The same operations in the same order: equal up to a library's last-digit rounding.
    np.testing.assert_allclose(mean, scaler.mean_, rtol=1e-12, atol=0)
    np.testing.assert_allclose(scale, scaler.scale_, rtol=1e-12, atol=0)
    np.testing.assert_allclose(X, expected, rtol=1e-11, atol=1e-12)
    assert scale[0] == 1.0


def test_standardize_reads_a_single_column_through_the_scaler() -> None:
    X = np.random.default_rng(1).normal(size=(200, 1))
    expected = StandardScaler().fit_transform(X)
    _standardize(X)
    np.testing.assert_array_equal(X, expected)


def test_rows_route_is_the_array_route(monkeypatch) -> None:
    monkeypatch.setattr(engine, "_SCALING_BLOCK", 97)
    rng = np.random.default_rng(5)
    n, q = 700, 6
    L = _design(n, q, seed=9)
    A = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-0.05 * L[:, 2] + 0.4 * L[:, 1]))).astype(int)
    train = rng.uniform(size=n) < 0.8
    predict = np.arange(0, n, 3)
    folds = np.arange(int(train.sum())) % 3
    built: list[int] = []

    def build(rows: np.ndarray) -> np.ndarray:
        built.append(rows.size)
        return L[rows]

    expected, selection = _fit_propensity(None, L, A, train, predict, folds, 11)
    got, rows_selection = _fit_propensity(None, build, A, train, predict, folds, 11)
    assert selection is not None and rows_selection is not None
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(rows_selection.losses, selection.losses, rtol=1e-9)
    assert rows_selection.chosen == selection.chosen
    # Each fold's training and held-out designs once, then the training and prediction designs.
    assert len(built) == 2 * 3 + 2

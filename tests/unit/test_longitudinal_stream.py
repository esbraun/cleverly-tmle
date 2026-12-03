"""X139 B5 and 11.2: blocked reductions over the grid, with the hazards of one call."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from sklearn.base import BaseEstimator

from cleverly.survival import _longitudinal_stream as stream
from cleverly.survival.cox import CoxHazard, StratifiedNelsonAalen


def _law(seed: int = 0, n: int = 400) -> tuple[Any, ...]:
    rng = np.random.default_rng(seed)
    X = np.c_[rng.integers(0, 2, n), rng.normal(size=(n, 3)), rng.integers(0, 3, n)]
    time = rng.exponential(5.0 / np.exp(0.3 * X[:, 1]))
    event = rng.uniform(size=n) < 0.6
    entry = time * rng.uniform(0.0, 0.5, n)
    grid = np.unique(np.r_[time, entry, 3.0])
    return X, time, event, entry, grid


@pytest.fixture(scope="module")
def models() -> dict[str, Any]:
    X, time, event, entry, grid = _law()
    half = np.arange(len(time)) % 2 == 0
    cox = [
        CoxHazard("main").fit(X[half], time[half], event[half], entry[half]),
        CoxHazard("main").fit(X[~half], time[~half], event[~half], entry[~half]),
    ]
    sna = [
        StratifiedNelsonAalen((0, 4)).fit(X[half], time[half], event[half]),
        StratifiedNelsonAalen((0, 4)).fit(X[~half], time[~half], event[~half]),
    ]
    return {"cox": cox, "sna": sna, "law": (X, time, event, entry, grid), "half": half}


def _today(
    models: Any,
    index: np.ndarray,
    X: np.ndarray,
    grid: np.ndarray,
    entry: np.ndarray,
    end: np.ndarray,
) -> np.ndarray:
    """The engine's computation before X139: one call per group, the whole ``(c, M)`` at once."""
    cum = np.zeros((X.shape[0], grid.size))
    for m in np.unique(index):
        rows = np.flatnonzero(index == m)
        cum[rows] = models[m].cumulative_hazard(X[rows], grid)
    dC = stream.jumps(cum, grid, entry, closed=True)
    inside = grid[None, :] < end[:, None]
    return np.prod(np.where(inside, 1.0 - np.clip(dC, 0.0, 1.0), 1.0), axis=1)


@pytest.mark.parametrize("kind", ["cox", "sna"])
def test_retained_is_one_calls_product_for_any_block(
    kind: str, models: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Mutation control: predicting each block's rows alone (``cumulative_hazard`` on the block)
    # moves the Cox scales' last bits, and the products then differ from today's.
    X, time, _, entry, grid = models["law"]
    index = (~models["half"]).astype(int)
    end = np.where(np.arange(len(time)) % 3 == 0, np.inf, time)
    want = _today(models[kind], index, X, grid, entry, end)
    M = grid.size
    for rows in (1, 7, len(time)):
        monkeypatch.setattr(stream, "REDUCE_CELLS", rows * M)
        got = stream.retained(models[kind], index, X, grid, entry, end)
        assert np.array_equal(got, want), rows
    assert np.any(want < 1.0) and np.any(want > 0.0)


def test_any_other_learner_predicts_each_block(
    models: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    X, time, _, entry, grid = models["law"]

    class Flat(BaseEstimator):
        def cumulative_hazard(self, X: Any, times: Any) -> np.ndarray:
            return np.outer(0.01 + 0.02 * np.abs(X[:, 1]), np.asarray(times))

    index = np.zeros(len(time), dtype=int)
    want = _today([Flat()], index, X, grid, entry, time)
    monkeypatch.setattr(stream, "REDUCE_CELLS", 7 * grid.size)
    got = stream.retained([Flat()], index, X, grid, entry, time)
    np.testing.assert_allclose(got, want, rtol=1e-14, atol=0.0)


def test_block_rows_depend_on_the_sizes_only() -> None:
    assert stream.reduce_rows(0, 10) == 1
    assert stream.reduce_rows(10, 0) == 10
    assert stream.reduce_rows(10**6, 2**20) == 2
    assert stream.reduce_rows(5, 2**30) == 1


def test_the_guard_streams_whenever_the_whole_walk_does_not_fit() -> None:
    """X139 B6, review B1 finding 1: a budget below the whole walk never picks it.

    With every block fitting as a kept block but the whole walk (four node states) not, the
    guard keeps every block and streams. Mutation control: returning ``None`` (the dense walk)
    when every block fits predicts more than the budget.
    """
    from cleverly.survival._memory import ALLOCATOR_MARGIN, LongitudinalMemory

    memory = LongitudinalMemory(streamed=10, whole=100, kept_block=5, blocks=10)
    budget = int(70 * ALLOCATOR_MARGIN)
    kept, predicted = memory.resident(budget)
    assert kept == 10
    assert predicted == 60 <= budget / ALLOCATOR_MARGIN
    assert memory.resident(int(31 * ALLOCATOR_MARGIN)) == (4, 30)
    assert memory.resident(int(101 * ALLOCATOR_MARGIN)) == (None, 100)

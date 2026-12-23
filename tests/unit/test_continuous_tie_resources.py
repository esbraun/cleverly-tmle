"""Continuous survival replay with many declared and simultaneous causes."""

from __future__ import annotations

import math
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import cleverly as cl
from cleverly.sensitivity import ConfounderStrengthGrid
from cleverly.sensitivity import _simulated_confounding_continuous as cc
from cleverly.survival._memory import ContinuousSurvivalMemoryError

_SEED = 81723
_MIB = 1 << 20


def _fit(J: int, shared: int, budget: int | None) -> Any:
    rng = np.random.default_rng(_SEED)
    code = np.r_[np.ones(200, int), 2 + np.arange(300) % (J - 1), np.zeros(100, int)]
    time = np.where(code == 0, J + 1, code)
    time[(code > 0) & (code <= shared)] = 1
    data = pd.DataFrame(
        {"a": rng.integers(2, size=600), "w": rng.normal(size=600), "t": time, "e": code}
    )
    study = cl.CausalStudy(
        data,
        design=cl.TimeToEvent(
            time="t",
            event="e",
            treatment="a",
            baseline=("w",),
            grid="continuous",
            causes={i: f"c{i}" for i in range(1, J + 1)},
        ),
    )
    target = cl.RegimeContrast({"on": 1, "off": 0}, reference="off", horizons=(J,))
    return study.estimate(
        target,
        random_state=_SEED,
        n_jobs=1,
        cross_fit=False,
        variance="influence_curve",
        **({} if budget is None else {"max_memory_bytes": budget}),
    )


def _surface(fit: Any, outcomes: tuple[float, ...]) -> Any:
    key = next(k for k in fit.estimates if k.startswith("ate_regimen[") and ", c1 " in k)
    surface = fit.sensitivity.simulated_confounding(
        estimand=key, grid=ConfounderStrengthGrid((0.0,), outcomes), random_state=_SEED
    )
    assert [cell.outcome_strength for cell in surface.cells] == list(outcomes)
    for cell in surface.cells:
        assert cell.failure is None
        assert math.isfinite(cell.estimate)
        if cell.outcome_strength == 0:
            assert cell.estimate == fit[key].psi
    return surface


class _Oversized(BaseException):
    """Pass through the ordinary exception handlers for failed cells."""


class _BoundedArrays:
    """Intercept replay's array requests before NumPy can construct a subset table."""

    def __init__(self, limit: int):
        self.limit = limit
        self.largest = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(np, name)

    def _check(self, size: int) -> None:
        if size > self.limit:
            raise _Oversized(size)
        self.largest = max(self.largest, size)

    def zeros(self, shape: Any, *args: Any, **kwargs: Any) -> Any:
        self._check(math.prod(map(int, np.atleast_1d(shape))))
        return np.zeros(shape, *args, **kwargs)

    def empty(self, shape: Any, *args: Any, **kwargs: Any) -> Any:
        self._check(math.prod(map(int, np.atleast_1d(shape))))
        return np.empty(shape, *args, **kwargs)

    def stack(self, arrays: Any, *args: Any, **kwargs: Any) -> Any:
        self._check(len(arrays) * int(np.size(arrays[0])))
        return np.stack(arrays, *args, **kwargs)

    def cumsum(self, a: Any, *args: Any, **kwargs: Any) -> Any:
        self._check(int(np.size(a)))
        return np.cumsum(a, *args, **kwargs)


def test_sentinel_stops_each_request_before_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    guard = _BoundedArrays(5)
    row = np.arange(6)
    for name, arg in (("zeros", (2, 3)), ("empty", (2, 3)), ("stack", [row, row]), ("cumsum", row)):
        allocate = Mock()
        monkeypatch.setattr(np, name, allocate)
        with pytest.raises(_Oversized):
            getattr(guard, name)(arg)
        allocate.assert_not_called()


@pytest.mark.parametrize(
    ("J", "shared", "budget"),
    [
        (4, 1, 256 * _MIB),
        (4, 2, 256 * _MIB),
        (24, 1, None),
        (24, 1, 256 * _MIB),
        (24, 24, 256 * _MIB),
    ],
)
def test_public_replay(
    monkeypatch: pytest.MonkeyPatch, J: int, shared: int, budget: int | None
) -> None:
    fit = _fit(J, shared, budget)
    assert fit.estimator.max_memory_bytes == budget
    guard = _BoundedArrays((J + 3) * 600)
    monkeypatch.setattr(cc, "np", guard)
    draw = cc._tied_sets
    members: dict[int, Any] = {}

    def inspect(h: Any, k: int, position: Any) -> Any:
        tied = draw(h, k, position)
        members[k] = (h, tied)
        return tied

    monkeypatch.setattr(cc, "_tied_sets", inspect)
    replay = cc.replay_cell
    zeros: list[Any] = []

    def capture(*args: Any) -> Any:
        result = replay(*args)
        if not args[7].any():
            zeros.append(result)
        return result

    monkeypatch.setattr(cc, "replay_cell", capture)
    _surface(fit, (0.0,) if shared == J else (0.0, 0.05))
    assert guard.largest >= J * 600
    assert len(zeros) == 1
    np.testing.assert_array_equal(zeros[0].time, fit.data.time)
    np.testing.assert_array_equal(zeros[0].cause_index, cc._observed_arrays(fit)[-1])
    assert set(members) == set(range(J))
    assert members[0][0].shape == (J, 200)
    for k, (h, tied) in members.items():
        np.testing.assert_array_equal((h > 0).sum(axis=0), shared if k < shared else 1)
        assert tied[k].all()
        assert not (tied & (h <= 0)).any()
    if shared > 1:
        assert (members[0][1].sum(axis=0) > 1).any()


def test_one_mib_refuses_the_original_fit() -> None:
    with pytest.raises(ContinuousSurvivalMemoryError) as error:
        _fit(24, 1, _MIB)
    assert error.value.budget == _MIB


def test_seeded_dense_draw_is_shared_across_cells_and_reproducible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = _fit(4, 4, None)
    levels: list[cc.Levels] = []
    draw = cc.observed_levels

    def capture(*args: Any) -> cc.Levels:
        result = draw(*args)
        levels.append(result)
        return result

    monkeypatch.setattr(cc, "observed_levels", capture)
    grid = (0.0, 0.05, -0.05)
    first = _surface(fit, grid)
    fit.estimator.max_memory_bytes = 256 * _MIB
    second = _surface(fit, grid[::-1])
    assert len(levels) == 2
    np.testing.assert_array_equal(levels[0].cause, levels[1].cause)
    np.testing.assert_array_equal(levels[0].tie, levels[1].tie)
    assert [c.estimate for c in first.cells] == [c.estimate for c in reversed(second.cells)]

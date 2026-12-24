"""Continuous survival replay with many declared and simultaneous causes."""

from __future__ import annotations

import math
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import cleverly as cl
from cleverly.exceptions import MethodConfigurationError, RefusalReason
from cleverly.sensitivity import ConfounderStrengthGrid
from cleverly.sensitivity import _simulated_confounding_continuous as cc
from cleverly.survival._memory import ContinuousSurvivalMemoryError
from cleverly.utils import memory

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


def test_preparation_refuses_before_replay_or_refit(monkeypatch: pytest.MonkeyPatch) -> None:
    fit = _fit(4, 1, None)
    predicted = cc._preparation_bytes(600, 4, 2)
    forbidden = Mock(side_effect=pytest.fail.Exception("work began before refusal"))
    monkeypatch.setattr(cc, "fit_replay_models", forbidden)
    monkeypatch.setattr(cc, "_known_state", forbidden)
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    monkeypatch.setattr(fit.estimator, "_for_estimate_refits", forbidden)
    for budget, available in ((predicted - 1, 2 * predicted), (None, predicted - 1)):
        fit.estimator.max_memory_bytes = budget
        read = Mock(return_value=available)
        monkeypatch.setattr(memory, "available_memory", read)
        with pytest.raises(MethodConfigurationError) as error:
            _surface(fit, (0.0, 0.05))
        refusal = error.value.refusal
        assert refusal.reason == RefusalReason.INVALID_DECLARATION
        assert "continuous simulated-confounding replay preparation" in refusal.condition
        assert "n=600" in refusal.condition and "J=4" in refusal.condition
        assert f"{predicted:,} bytes" in refusal.condition
        assert f"{predicted - 1:,} bytes" in refusal.condition
        assert (
            "available now" if budget is None else "budget max_memory_bytes"
        ) in refusal.condition
        assert refusal.alternative and "refit" in refusal.alternative.lower()
        assert "max_memory_bytes" in refusal.alternative
        assert str(predicted) in refusal.alternative.replace(",", "")
        assert read.call_count == int(budget is None)
    grid = ConfounderStrengthGrid((0.0,), (0.0,))
    request = cc.ContinuousRequest((0.0,), (), "estimate_difference", None)
    with pytest.raises(MethodConfigurationError, match="replay preparation"):
        cc.continuous_surface(
            fit, next(iter(fit.estimates)), grid, request, _SEED, _replay_models=Mock()
        )
    forbidden.assert_not_called()


def test_anchor_preparation_accepts_exact_or_unknown_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    predicted = cc._preparation_bytes(600, 4, 2)
    for budget, available in ((predicted, 1), (None, predicted * 2), (None, None)):
        # A second identical surface on the same fit would hit its assessment cache.
        fit = _fit(4, 1, None)
        fit.estimator.max_memory_bytes = budget
        read = Mock(return_value=available)
        replay = Mock(wraps=cc.replay_cell)
        with monkeypatch.context() as patch:
            patch.setattr(memory, "available_memory", read)
            patch.setattr(cc, "replay_cell", replay)
            _surface(fit, (0.0,))
        assert read.call_count == int(budget is None)
        replay.assert_called_once()


def test_prediction_scales_linearly_in_units_and_causes_and_quadratically_in_width() -> None:
    cost = cc._preparation_bytes
    n, J, q = 2**56, 96, 2**36
    base = cost(n, J, q)
    assert type(base) is int
    assert base > 8 * n * J > 2**63
    assert cost(n * 3, J, q) - base == 2 * (cost(n * 2, J, q) - base) > 0
    assert cost(n, J * 3, q) - base == 2 * (cost(n, J * 2, q) - base) > 0
    second = cost(n, J, 3 * q) - 2 * cost(n, J, 2 * q) + base
    assert second == cost(n, J, 4 * q) - 2 * cost(n, J, 3 * q) + cost(n, J, 2 * q)
    assert second >= 2 * 8 * q * q


@pytest.mark.parametrize("simultaneous", [1, 24])
def test_prediction_covers_live_draw_and_zero_replay_arrays(simultaneous: int) -> None:
    n, J, q = 600, 24, 2
    # Count masks and indices as doubles. Include the complete uniform matrix, design,
    # eta, levels and retained model coefficients and baseline atom times and heights.
    retained = (J + 3) * n + n * q + 2 * J * n + (J + 1) * q + 2 * n
    # h, tied, plus a winner slice with its jump copy, indicators and tie weights,
    # cumulative sums and one column's sorting, group, suffix and trial vectors.
    draw = 2 * J * n + 4 * J * 200 + 8 * simultaneous
    # Latent times and first-time mask, then source rows and stacked weights or
    # weights and cumulative sums for units with multiple jumps.
    tied_units = 500 if simultaneous > 1 else 0
    zero = 2 * J * n + 2 * J * tied_units + 8 * n
    assert cc._preparation_bytes(n, J, q) >= 8 * (retained + max(draw, zero))

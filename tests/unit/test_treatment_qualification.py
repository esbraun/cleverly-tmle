"""Candidate order and additional production checks for bounded treatment fits."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cleverly.fluctuation import mechanism
from cleverly.fluctuation._bounded_root import recover_bounded_root

_BOUNDS = (0.01, 0.99)
_TOL = 1e-10


def test_tiny_skipped_column_recovers_in_original_units() -> None:
    h = 2.0**-45
    seen = []

    def qualify(epsilon: np.ndarray) -> bool:
        increment = float(epsilon[0]) * h
        seen.append(increment)
        return abs(increment - np.log(14 / 9)) < 1e-9

    result = mechanism.solve_bounded_mechanism(
        np.arange(10) < 4,
        np.full(10, 0.3),
        np.full((10, 1), h),
        np.ones(10),
        bounds=_BOUNDS,
        tol=_TOL,
        qualify=qualify,
    )
    assert seen[0] == 0.0
    assert result.converged and result.failure is None
    np.testing.assert_allclose(result.propensity, 0.4, atol=1e-9, rtol=0)
    assert result.epsilon[0] * h == pytest.approx(np.log(14 / 9), abs=1e-9)


def test_plain_miss_preserves_gradient_requirement(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def recover(*args, require_gradient, qualify):
        calls.append(require_gradient)
        return recover_bounded_root(*args, require_gradient=require_gradient, qualify=qualify)

    monkeypatch.setattr(mechanism, "recover_bounded_root", recover)
    result = mechanism.solve_bounded_mechanism(
        np.arange(10) < 5,
        np.full(10, 0.5),
        np.ones((10, 1)),
        np.ones(10),
        bounds=_BOUNDS,
        qualify=lambda _: False,
    )
    assert calls == [True]
    assert not result.converged and result.failure is not None


def test_explicit_failure_cannot_be_qualified() -> None:
    result = mechanism.solve_bounded_mechanism(
        np.arange(10) < 5,
        np.full(10, 0.5),
        np.ones((10, 1)),
        np.ones(10),
        bounds=_BOUNDS,
        max_iter=0,
        qualify=lambda _: pytest.fail("failed proposal"),
    )
    assert not result.converged and result.failure == "max_iter_reached"


@pytest.mark.parametrize("accept", [2.0, 1.0, 0.0, None])
def test_warm_hybrid_then_recovery(monkeypatch: pytest.MonkeyPatch, accept: float | None) -> None:
    # Every nonnegative coefficient solves this equation on the upper plateau.
    args = (np.arange(10) < 5, np.full(10, 0.5), np.ones((10, 1)), np.ones(10))
    plain = replace(
        mechanism.solve_mechanism(*args),
        propensity=np.full(10, 1 / (1 + np.exp(-2))),
        epsilon=np.array([2.0]),
    )
    monkeypatch.setattr(mechanism, "solve_mechanism", lambda *a, **kw: plain)
    seen = []

    def hybrid(fun, start, method):
        assert method == "hybr" and seen == [2.0]
        np.testing.assert_array_equal(start, [2.0])
        return SimpleNamespace(x=np.array([1.0]))

    monkeypatch.setattr(mechanism.optimize, "root", hybrid)

    def qualify(epsilon: np.ndarray) -> bool:
        seen.append(float(epsilon[0]))
        return seen[-1] == accept

    result = mechanism.solve_bounded_mechanism(*args, bounds=(0.01, 0.5), qualify=qualify)
    assert list(dict.fromkeys(seen)) == (
        [2.0] if accept == 2 else [2.0, 1.0] if accept == 1 else [2.0, 1.0, 0.0]
    )
    if accept is None:
        assert not result.converged and result.failure == "bounds_pinned"
    else:
        assert result.converged and result.failure is None
        np.testing.assert_array_equal(result.epsilon, [accept])


def test_recovery_checks_only_assembled_blocks() -> None:
    design = np.repeat(np.diag([2.0, 0.25]), 10, axis=0)
    seen = []

    def qualify(epsilon: np.ndarray) -> bool:
        seen.append(epsilon.copy())
        return False

    result = recover_bounded_root(
        np.r_[np.arange(10) < 4, np.arange(10) < 6].astype(float),
        np.zeros(20),
        design,
        np.ones(20),
        _BOUNDS,
        _TOL,
        qualify=qualify,
    )
    assert result is None
    assert len(seen) == 1
    np.testing.assert_allclose(seen[0], np.log(1.5) * np.array([-0.5, 4.0]), atol=1e-8, rtol=0)

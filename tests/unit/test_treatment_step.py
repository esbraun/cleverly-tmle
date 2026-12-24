"""Deterministic production-block checks for the treatment fluctuation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cleverly.fluctuation import _treatment_step as step

_BOUNDS = (0.01, 0.99)
_TOL = 1e-10


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def _shift(p: float, change: float) -> float:
    return p / (p + (1 - p) * math.exp(-change))


def _two_group_root(c: float) -> tuple[float, float]:
    """Bisect the free scalar equation independently of the matrix solver."""
    lo, hi = _logit(0.005) - _logit(0.01), 0.0
    for _ in range(60):
        mid = (lo + hi) / 2
        left, right = _shift(0.01, mid), _shift(0.011, -c * mid / 0.011)
        if 0.005 - left - c / 0.011 * (0.005 - right) > 0:
            lo = mid
        else:
            hi = mid
    return left, right


def _group_loss(p: float) -> float:
    return -math.log(p) - 199 * math.log1p(-p)


@pytest.mark.parametrize("exponent", [0, -900, -1074])
def test_descending_root_cannot_hide_in_tiny_likelihood_terms(exponent: int) -> None:
    a = np.tile(np.arange(200) == 0, 2).astype(float)
    p = np.repeat([0.02, 0.021], 200)
    h = np.repeat([1.0, -0.75], 200)[:, None]
    bounds = (0.02, 0.99)
    e = np.array([-(_logit(0.025) - _logit(0.021)) / 0.75])
    s = step.predict(p, h, e, bounds)
    np.testing.assert_allclose(s, np.repeat([0.02, 0.025], 200), atol=1e-15, rtol=0)
    np.testing.assert_allclose(h.T @ (a - s), 0, atol=1e-12)
    assert _group_loss(0.021) - _group_loss(0.025) < -0.64
    if exponent == -1074:
        weights = np.ones(400, dtype=np.uint64).view(np.float64)
        with pytest.raises(ValueError, match="subnormal treatment weight"):
            step.TreatmentBlock(a, p, h, weights, 800, _TOL).finish(e, bounds)
        return
    weights = np.full(400, 2.0**exponent)
    block = step.TreatmentBlock(a, p, h, weights, 800, _TOL)
    assert block.qualifies(e, bounds)
    with pytest.raises(ValueError, match="negative treatment likelihood gain"):
        block.finish(e, bounds)
    assert math.ldexp(block.diagnostics["gain"], -exponent) < -0.64


def test_mixed_normal_weights_refuse_underflow_in_trial_and_endpoint() -> None:
    w = np.array([2.0**-1022, 1.0])
    a = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="underflow in treatment likelihood product"):
        step._trial_objective(a, np.array([-50.0, 0.0]), w)
    block = step.TreatmentBlock(a, np.full(2, 0.5), np.zeros((2, 1)), w, 2, _TOL)
    with pytest.raises(ValueError, match="underflow in treatment likelihood product"):
        block.finish(np.zeros(1), None)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("c", [0.00055, 0.1 / 19])
def test_two_group_clipped_root_loses_likelihood_and_free_root_gains(
    c: float, reverse: bool
) -> None:
    a = np.tile(np.arange(200) == 0, 2).astype(float)
    p = np.repeat([0.01, 0.011], 200)
    h = np.column_stack((np.zeros(400), np.repeat([1.0, -c / 0.011], 200)))
    if reverse:
        a, p, h = 1 - a, 1 - p, -h[:, ::-1]
    block = step.TreatmentBlock(a, p, h, np.ones(400), 400, _TOL)

    # The lower group stays pinned. Solve the remaining score for group two.
    right = 0.005 + 0.005 * 0.011 / c
    if c == 0.00055:
        assert right == pytest.approx(0.105)
    else:
        t = 0.011
        for k in range(1, 21):
            t = 0.005 + 0.005 * t / c
            assert t == pytest.approx(0.1 - 0.089 * 0.95**k)
        assert t > 0.068
    e = np.array([0.0, (_logit(right) - _logit(0.011)) / (-c / 0.011)])
    if reverse:
        e = e[::-1]
    s = step.predict(p, h, e, _BOUNDS)
    np.testing.assert_allclose(
        1 - s if reverse else s, np.repeat([0.01, right], 200), atol=1e-15, rtol=0
    )
    np.testing.assert_allclose(h.T @ (a - s), 0, atol=1e-12)
    gain = _group_loss(0.011) - _group_loss(right)
    assert gain < 0
    assert block.qualifies(e, _BOUNDS)
    with pytest.raises(ValueError, match="negative treatment likelihood gain"):
        block.finish(e, _BOUNDS)
    assert block.diagnostics["gain"] == pytest.approx(gain, abs=1e-12)
    assert block.diagnostics["linear_product"] == pytest.approx(0, abs=1e-11)
    assert block.diagnostics["actual_product"] < gain
    assert abs(block.diagnostics["discrepancy"]) <= block.diagnostics["identity_slack"]

    left, right = _two_group_root(c)
    assert 0.005 < left < 0.01
    result = block.finish(block.solve_free(), None)
    actual = 1 - result.prediction if reverse else result.prediction
    np.testing.assert_allclose(actual, np.repeat([left, right], 200), atol=3e-10, rtol=0)
    expected = _group_loss(0.01) + _group_loss(0.011) - _group_loss(left) - _group_loss(right)
    assert expected > 0
    assert result.diagnostics["gain"] == pytest.approx(expected, abs=1e-11)
    assert result.diagnostics["clipped"] == 0


def _constant(columns: list[float]) -> step.TreatmentBlock:
    a = (np.arange(10) < 4).astype(float)
    return step.TreatmentBlock(
        a, np.full(10, 0.3), np.tile(columns, (10, 1)), np.ones(10), 10, _TOL
    )


@pytest.mark.parametrize("scale", [1.0, 2.0**-45])
def test_constant_free_solution_and_false_shortcuts(scale: float) -> None:
    block = _constant([scale])
    for increment in (0.0, 0.1 / 0.21):
        e = np.array([increment / scale])
        for bounds in (None, _BOUNDS):
            assert not block.qualifies(e, bounds)
            with pytest.raises(ValueError, match="gradient"):
                block.finish(e, bounds)
    result = block.finish(block.solve_free(), None)
    np.testing.assert_allclose(result.prediction, 0.4, atol=_TOL, rtol=0)
    assert result.epsilon[0] * scale == pytest.approx(_logit(0.4) - _logit(0.3), abs=1e-9)


@pytest.mark.parametrize("scale", [1.0, 2.0**-60])
def test_independent_direction_retained_with_unequal_weights(scale: float) -> None:
    a = np.tile([1.0, 0.0], 10)
    weights = np.repeat([[0.8, 1.2], [1.2, 0.8]], 5, axis=0).ravel()
    z = np.repeat([-1.0, 1.0], 10)
    h = np.column_stack((np.ones(20), scale * z))
    block = step.TreatmentBlock(a, np.full(20, 0.5), h, weights, 20, _TOL)
    result = block.finish(block.solve_free(), None)
    assert result.diagnostics["rank"] == 2
    np.testing.assert_allclose(result.prediction, 0.5 + 0.1 * z, atol=_TOL, rtol=0)
    np.testing.assert_allclose(result.epsilon * [1, scale], [0, _logit(0.6)], atol=1e-9, rtol=0)
    assert result.diagnostics["objective"] == pytest.approx(8 * math.log(0.4) + 12 * math.log(0.6))


@pytest.mark.parametrize("ratio", [1.0, 2.0])
@pytest.mark.parametrize("bounds", [None, _BOUNDS])
def test_minimum_norm_carry_uses_its_own_design_and_bounds(
    ratio: float, bounds: tuple[float, float] | None
) -> None:
    block = _constant([1.0, ratio])
    delta = _logit(0.4) - _logit(0.3)
    e = block.solve_free() if bounds is None else np.array([delta, 0.0])
    result = block.finish(e, bounds)
    expected = delta * np.array([1, ratio]) / (1 + ratio**2)
    np.testing.assert_allclose(result.epsilon, expected, atol=1e-9, rtol=0)
    extreme = 100 if ratio == 1 else 200
    carried = step.predict(
        np.array([0.2, 0.2]), np.array([[2, 1], [extreme, extreme]]), result.epsilon, bounds
    )
    assert carried[0] == pytest.approx(_shift(0.2, 2 * expected[0] + expected[1]), abs=1e-9)
    if bounds is None:
        with pytest.raises(ValueError, match="numerical exclusion"):
            step.check_probability(carried)
    else:
        assert carried[1] == bounds[1]
        assert result.diagnostics["clipped"] == 0
    np.testing.assert_allclose(result.prediction, 0.4, atol=_TOL, rtol=0)


def test_clipped_overshoot_veto_even_at_unchanged_solved_endpoint() -> None:
    a = np.array([1.0, 1, 1, 1, 0, 1, 0])
    p = np.array([0.8] * 5 + [0.5, 0.5])
    h = np.array([[1.0]] * 5 + [[0.0], [0.0]])
    block = step.TreatmentBlock(a, p, h, np.ones(7), 7, _TOL)
    bounds = (0.1, 0.8)
    np.testing.assert_array_equal(block.finish(np.array([1.0]), bounds).prediction, p)
    assert block.qualifies(np.array([4.0]), bounds)
    with pytest.raises(ValueError, match="clipped treatment logit increment"):
        block.finish(np.array([4.0]), bounds)
    assert block.diagnostics["gain"] == 0
    assert block.diagnostics["max_clipped_increment"] == 4


@pytest.mark.parametrize("quasi", [False, True])
def test_separation_rejects_even_a_small_marginal_score(quasi: bool) -> None:
    a = np.array([1.0, 1, 1, 0] if quasi else [1.0, 1, 1, 1])
    p = np.full(4, 1 - 2.0**-35)
    h = np.ones((4, 1))
    if quasi:
        p[2:] = 0.5
        h = np.repeat(np.eye(2), 2, axis=0)
    block = step.TreatmentBlock(a, p, h, np.ones(4), 4, _TOL)
    assert max(abs(h.T @ (a - p))) < 4 * _TOL
    for bounds in (None, (2.0**-36, 1 - 2.0**-36)):
        with pytest.raises(ValueError, match="strict signed margin"):
            block.finish(np.zeros(h.shape[1]), bounds)
    with pytest.raises(ValueError, match="Newton"):
        block.solve_free()


def test_zero_information_preserves_interior_offsets_bitwise() -> None:
    p = np.array([0.004, 0.3, 0.97])
    block = step.TreatmentBlock(np.array([1.0, 1, 0]), p, np.zeros((3, 2)), np.ones(3), 3, _TOL)
    result = block.finish(block.solve_free(), None)
    assert result.diagnostics["rank"] == result.diagnostics["updates"] == 0
    np.testing.assert_array_equal(result.epsilon, np.zeros(2))
    np.testing.assert_array_equal(result.prediction.view(np.uint64), p.view(np.uint64))


@pytest.mark.parametrize("bad", [0, 1, 1e-13, 1e-12, 1 - 1e-12, math.nan])
def test_invalid_incoming_offset_never_reaches_tilt(bad: float) -> None:
    with pytest.raises(ValueError, match="numerical exclusion"):
        step.predict(np.array([bad]), np.ones((1, 1)), np.zeros(1), None)


@pytest.mark.parametrize("correct", [False, True])
def test_trial_likelihood_uses_unguarded_logits(correct: bool) -> None:
    a = np.array([0.0, 1.0])
    logits = np.array([-50.0, 50.0])
    if not correct:
        logits = -logits
    expected = -3 * math.log1p(math.exp(-50 if correct else 50))
    assert step._trial_objective(a, logits, np.array([1.0, 2.0])) == pytest.approx(
        expected, rel=1e-14, abs=0
    )


def test_no_finite_trial_exhausts_search(monkeypatch: pytest.MonkeyPatch) -> None:
    block = _constant([1.0])
    calls = 0

    def only_initial(a, logits, w):
        nonlocal calls
        calls += 1
        if calls == 1:
            return -10.0
        raise ValueError("unavailable trial objective")

    monkeypatch.setattr(step, "_trial_objective", only_initial)
    with pytest.raises(ValueError, match="line search exhausted"):
        block.solve_free()
    assert calls == 31
    assert block.updates == 0

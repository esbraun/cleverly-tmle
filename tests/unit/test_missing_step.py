"""Fixed-design controls for each bounded missing-data mechanism."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from cleverly.fluctuation import _missing_step as step
from cleverly.fluctuation._treatment_fit import TreatmentFailure

_OBSERVATION = (0.25, float(np.nextafter(1.0, 0.0)))
_TREATMENT = (0.25, 0.75)
_COMPOSITE = (0.0625, 0.75)
_TOL = 1e-10


def _events(rate):
    return (np.arange(32) < 32 * rate).astype(float)


def _objective(a, p, w):
    return math.fsum(w * np.where(a == 1, np.log(p), np.log1p(-p)))


def _solve(a, p, h, *, component="treatment", bounds=_TREATMENT, w=None, source=None, **kwargs):
    return step.solve_missing_step(
        a,
        p if source is None else source,
        p,
        h,
        np.ones(len(p)) if w is None else w,
        bounds=bounds,
        tol=_TOL,
        indicator=2.0,
        component=component,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("component", "bounds"),
    [("observation", _OBSERVATION), ("composite", _COMPOSITE), ("treatment", _TREATMENT)],
)
def test_clipped_roots_discriminate_gain_and_overshoot(component, bounds):
    floor = bounds[0]
    p = np.repeat([floor, 0.5], 32)
    h = np.ones((64, 1))
    w = np.ones(64)
    a = np.r_[_events(floor), _events(0.375)]
    target = np.repeat([floor, 0.375], 32)
    fit, (record,) = _solve(a, p, h, component=component, bounds=bounds)
    np.testing.assert_allclose(fit.propensity, target, rtol=0, atol=1e-9)
    assert fit.epsilon[0] == pytest.approx(math.log(0.6), abs=1e-8)
    assert fit.loglik == pytest.approx(_objective(a, target, w))
    assert record["gain"] == pytest.approx(_objective(a, target, w) - _objective(a, p, w))
    assert record["gain"] > 0
    assert record["clipped"] == record["lower_contacts"] == 32
    assert abs(record["discrepancy"]) <= record["identity_slack"]

    # Opposite signed group residuals cancel, but group two moves away
    # from its empirical rate while the pinned group supplies no gain.
    descending = np.r_[_events(floor / 2), _events(0.5)]
    target = np.repeat([floor, 0.5 - floor / 2], 32)
    assert sum(descending - target) == 0
    loss = _objective(descending, target, w) - _objective(descending, p, w)
    assert loss < 0
    with pytest.raises(TreatmentFailure, match="negative mechanism likelihood") as error:
        _solve(descending, p, h, component=component, bounds=bounds)
    detail = error.value.detail
    assert detail["gain"] == pytest.approx(loss)
    assert abs(detail["actual_product"] - detail["linear_product"]) > 1e-3
    assert abs(detail["discrepancy"]) <= detail["identity_slack"]

    h[:32] = 3
    with pytest.raises(TreatmentFailure, match="clipped mechanism") as error:
        _solve(a, p, h, component=component, bounds=bounds)
    detail = error.value.detail
    assert detail["gain"] > 0
    assert detail["max_clipped_increment"] == pytest.approx(3 * math.log(5 / 3))


def test_off_arm_prediction_uses_own_offset_and_design_but_cannot_select():
    a = np.array([1.0, 0.0, 0.0, np.nan])
    p = np.array([0.5, 0.5, 0.4, np.nan])
    w = np.array([3.0, 5.0, 0.0, 0.0])
    h = np.array([[1.0], [1.0], [2.0], [np.nan]])
    keep = np.array([True, True, True, False])

    def solve():
        return _solve(a, p, h, component="observation", bounds=_OBSERVATION, w=w, required=keep)

    fit, (detail,) = solve()
    assert detail["positive_rows"] == 2
    assert detail["required_rows"] == 3
    np.testing.assert_allclose(fit.propensity[:3], [0.375, 0.375, 0.25])
    assert np.isnan(fit.propensity[-1])
    assert fit.loglik == pytest.approx(3 * math.log(0.375) + 5 * math.log(0.625))
    assert fit.score_initial[0] == -0.25
    assert fit.score_scale[0] == 2
    assert detail["max_clipped_increment"] == pytest.approx(2 * math.log(5 / 3))
    h[2] = 3
    with pytest.raises(TreatmentFailure, match="clipped mechanism") as error:
        solve()
    assert error.value.detail["epsilon"][0] == pytest.approx(fit.epsilon[0])
    h[2] = np.nan
    with pytest.raises(TreatmentFailure, match="invalid mechanism block"):
        solve()


def test_no_information_still_prices_the_guard_at_observation_one():
    a = np.ones(4)
    p = np.ones(4)
    h = np.zeros((4, 1))
    with pytest.raises(TreatmentFailure, match="negative mechanism") as error:
        _solve(a, p, h, component="observation", bounds=_OBSERVATION)
    detail = error.value.detail
    assert detail["initial_objective"] == 0
    assert detail["direct_gain"] == detail["gain"] < -3e-12
    assert detail["guarded_rows"] == 4
    assert detail["information"] is False
    a[0] = 0
    with pytest.raises(TreatmentFailure, match="missed outcome"):
        _solve(a, p, h, component="observation", bounds=_OBSERVATION)
    # An off-arm miss at one carries no objective but receives the guarded tilt.
    w = np.array([0.0, 1.0, 1.0, 1.0])
    p[1:] = 0.5
    fit, _ = _solve(a, p, h, component="observation", bounds=_OBSERVATION, w=w)
    assert 1 - 2e-12 < fit.propensity[0] < 1
    assert fit.loglik == pytest.approx(-3 * math.log(2))


def test_raw_offset_and_effective_incoming_have_distinct_roles():
    a = _events(0.5)
    p = np.full(32, 0.25)
    raw = np.full(32, 0.125)
    h = np.ones((32, 1))
    fit, (detail,) = _solve(a, p, h, source=raw)
    assert fit.epsilon[0] == pytest.approx(math.log(7))
    assert detail["changed_mass"] == 32
    assert detail["initial_objective"] == pytest.approx(_objective(a, p, np.ones(32)))
    assert fit.score_initial[0] == 0.25
    raw[0] = -0.5
    with pytest.raises(TreatmentFailure, match="invalid mechanism block"):
        _solve(a, p, h, source=raw)


def test_original_minimum_norm_and_tiny_independent_direction():
    a = _events(0.375)
    p = np.full(32, 0.5)
    h = np.tile([1.0, -2.0], (32, 1))
    fit, (detail,) = _solve(a, p, h)
    assert detail["rank"] == 1
    np.testing.assert_allclose(fit.epsilon, math.log(0.6) * np.array([1.0, -2.0]) / 5)
    a = np.r_[a, 1 - a]
    p = np.tile(p, 2)
    h = np.column_stack([np.ones(64), np.repeat([-(2.0**-60), 2.0**-60], 32)])
    fit, (detail,) = _solve(a, p, h)
    assert detail["rank"] == 2
    np.testing.assert_allclose(fit.propensity, np.repeat([0.375, 0.625], 32))
    assert fit.epsilon[1] * 2.0**-60 == pytest.approx(math.log(5 / 3))


def test_no_stratum_can_subsidize_a_loss_and_zero_mass_has_zero_coefficient():
    a = np.r_[_events(0.625), _events(0.125), _events(0.5)]
    p = np.repeat([0.5, 0.25, 0.5], 32)
    codes = np.repeat([0, 1, 1], 32)
    h = np.eye(2)[codes]
    w = np.repeat([10.0, 1.0, 1.0], 32)
    with pytest.raises(TreatmentFailure, match="negative mechanism likelihood") as error:
        _solve(a, p, h, w=w, strata=codes, n_strata=2)
    assert error.value.detail["stratum"] == 1
    w[32:] = 0
    fit, (_, empty) = _solve(a, p, h, w=w, strata=codes, n_strata=2)
    assert empty["objective"] == fit.epsilon[1] == 0
    assert empty["information"] is False
    assert fit.loglik == pytest.approx(_objective(a, fit.propensity, w))
    assert fit.score_initial[0] == pytest.approx(40 / 96)


@pytest.mark.parametrize("fault", ["failure", "nonconvergence", "uncertified", "objective"])
def test_solver_return_cannot_bypass_final_acceptance(monkeypatch, fault):
    base = step.solve_bounded_mechanism
    calls = []

    def corrupt(*args, **kwargs):
        calls.append(True)
        fit = base(*args, **kwargs)
        assert fit.converged and fit.failure is None
        if fault == "failure":
            assert not kwargs["qualify"](np.zeros(1))
            return replace(fit, failure="bounds_pinned")
        if fault == "nonconvergence":
            return replace(fit, converged=False)
        if fault == "objective":
            return replace(fit, loglik=None)
        # The tiny original gradient passes even at zero. The span check must fail.
        assert not kwargs["qualify"](np.zeros(1))
        return replace(fit, epsilon=np.zeros(1))

    monkeypatch.setattr(step, "solve_bounded_mechanism", corrupt)
    with pytest.raises(TreatmentFailure) as error:
        _solve(_events(0.375), np.full(32, 0.5), np.full((32, 1), 2.0**-60))
    assert error.value.detail["indicator"] == 2
    assert len(calls) == 1
    if fault == "failure":
        detail = error.value.detail
        assert detail["proposal"][0] == pytest.approx(2 * math.log(0.6))
        assert detail["reason"] == "bounds_pinned"
        assert {"gradient", "max_correction", "min_margin", "method"}.isdisjoint(detail)
    if fault == "uncertified":
        assert error.value.detail["max_correction"] >= 0.125


def test_direct_gain_at_one_can_be_combined_with_interior_identity():
    a = np.array([1.0, 0.0, 1.0])
    p = np.array([1.0, 0.5, 0.5])
    w = np.array([1.0, 5.0, 3.0])
    fit, (detail,) = _solve(
        a, p, np.array([[0.0], [1.0], [1.0]]), w=w, component="observation", bounds=_OBSERVATION
    )
    assert detail["initial_objective"] == pytest.approx(-8 * math.log(2))
    assert detail["direct_gain"] == math.log(fit.propensity[0])
    assert abs(detail["discrepancy"]) <= detail["identity_slack"]
    assert detail["gain"] > 0


def test_tiny_separating_direction_is_not_dropped():
    a = np.array([0.0, 0.0, 1.0, 1.0])
    h = np.column_stack([np.ones(4), 2.0**-60 * (2 * a - 1)])
    with pytest.raises(TreatmentFailure) as error:
        _solve(a, np.full(4, 0.5), h)
    assert error.value.detail["rank"] == 2


def test_clipped_off_arm_limit_includes_equality(monkeypatch):
    base = step.solve_bounded_mechanism

    def exact(*args, **kwargs):
        fit = base(*args, **kwargs)
        # H=1 has selected basis C=1/2.
        theta = np.array([-2 * math.log(3)])
        assert kwargs["qualify"](theta)
        return replace(fit, epsilon=theta)

    monkeypatch.setattr(step, "solve_bounded_mechanism", exact)
    a = np.array([1.0, 0.0, 0.0])
    p = np.array([0.5, 0.5, 0.25])
    fit, (detail,) = _solve(
        a,
        p,
        np.ones((3, 1)),
        component="observation",
        bounds=_OBSERVATION,
        w=np.array([1.0, 3.0, 0.0]),
    )
    assert detail["max_clipped_increment"] == math.log(3)
    assert fit.propensity[2] == 0.25

"""Equation (9) dispatch, block layout and carry vetoes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cleverly.fluctuation import _treatment_fit as treatment
from cleverly.fluctuation.mechanism import MechanismFluctuation

_BINARY = (3.0, 7.0)
_TOL = 1e-10


def test_subnormal_weight_refused_before_selection() -> None:
    weights = np.ones(4)
    weights.view(np.uint64)[0] = 1
    with pytest.raises(treatment.TreatmentFailure, match="subnormal treatment weight") as error:
        treatment.solve_treatment(
            np.array([0.0, 1, 0, 1]),
            np.full(4, 0.5),
            np.zeros((4, 1)),
            weights,
            _BINARY,
            bounds=None,
            tol=_TOL,
        )
    assert error.value.detail["stage"] == "design"


@pytest.mark.parametrize("force_miss", [False, True])
def test_assembled_score_cannot_exceed_tolerance(
    monkeypatch: pytest.MonkeyPatch, force_miss: bool
) -> None:
    arms = (1.0, 2.0, 3.0)
    response = np.array([1.0, 1, 2, 2, 2, 3, 3, 3, 2, 3])
    p = np.full((10, 3), 0.5)
    h = np.zeros((10, 6))
    h[:4, 0] = [2.0**55, 2, 2.0**55, 2]
    codes = np.repeat([0, 1], [8, 2])
    weights = np.ones(10)
    # The exact score vanishes. Depending on the NumPy reduction order,
    # the reassembled score may instead retain the final -1 contribution.
    original = treatment.mechanism_score
    expected, _ = original((response == 1).astype(float), p[:, 0], h[:, ::3].copy(), weights)
    if force_miss:
        calls = 0

        def forced(a, g, design, w):
            nonlocal calls
            calls += 1
            score, scale = original(a, g, design, w)
            if calls == 2:
                score[0] = -0.1
            return score, scale

        monkeypatch.setattr(treatment, "mechanism_score", forced)
        expected[0] = -0.1

    def solve():
        return treatment.solve_treatment(
            response, p, h, weights, arms, bounds=None, tol=_TOL, strata=codes, n_strata=2
        )

    if np.any(np.abs(expected) > _TOL):
        with pytest.raises(treatment.TreatmentFailure, match="assembled treatment score") as error:
            solve()
        assert error.value.detail["stage"] == "score"
        assert error.value.detail["indicator"] == 1.0
        assert error.value.detail["stratum"] == 0
        if force_miss:
            assert calls == 2
    else:
        fit, _ = solve()
        assert np.all(np.abs(fit.score) <= _TOL)


def test_armwise_terms_and_strata_preserve_solver_order_and_carry() -> None:
    arms = (9.0, 2.0, 5.0)
    counts = np.array([[2, 3, 5], [4, 2, 4], [1, 7, 2], [3, 4, 3]])
    response = np.concatenate([np.repeat(arms, row) for row in counts])
    strata = np.repeat([0, 1], 20)
    # Two disjoint term columns per arm and stratum, interleaved by arm.
    h = np.repeat(np.repeat(np.eye(4), 10, axis=0), 3, axis=1)
    p = np.full((40, 3), 0.25)
    fit, audit = treatment.solve_treatment(
        response, p, h, np.ones(40), arms, bounds=None, tol=_TOL, strata=strata, n_strata=2
    )
    rates = counts / 10
    shifts = np.log(3 * rates / (1 - rates))
    np.testing.assert_allclose(fit.propensity, np.repeat(rates, 10, axis=0), atol=2e-10)
    np.testing.assert_allclose(fit.epsilon, shifts.T.ravel(), atol=2e-9)
    np.testing.assert_allclose(fit.score, 0, atol=_TOL)
    np.testing.assert_allclose(fit.score_initial, (rates.T.ravel() - 0.25) / 4)
    np.testing.assert_allclose(fit.score_scale, 0.25)
    expected = (counts * np.log(rates) + (10 - counts) * np.log1p(-rates)).sum()
    assert fit.loglik == pytest.approx(expected)
    assert [(d["indicator"], d["stratum"]) for d in audit] == [
        (arm, code) for arm in arms for code in (0, 1)
    ]
    carry = treatment.apply_treatment(np.full((4, 3), 0.5), h[::10], fit.epsilon, arms, bounds=None)
    np.testing.assert_allclose(carry, 1 / (1 + np.exp(-shifts)))
    assert not np.allclose(carry.sum(axis=1), 1)
    np.testing.assert_array_equal(p, 0.25)


@pytest.mark.parametrize("bounds", [None, (0.05, 0.8)])
def test_zero_mass_and_full_sample_score_divisor(bounds) -> None:
    a = np.array([1.0, 0.0, 0.0, 1.0])
    p = np.array([0.3, 0.3, 0.7, 0.2])
    h = np.array([[1.0, 0.0], [1.0, 0.0], [1e100, 0.0], [0.0, 1.0]])
    fit, audit = treatment.solve_treatment(
        a,
        p,
        h,
        np.array([4.0, 6.0, 0.0, 0.0]),
        _BINARY,
        bounds=bounds,
        tol=_TOL,
        strata=np.array([0, 0, 0, 1]),
        n_strata=2,
    )
    np.testing.assert_allclose(fit.propensity, [0.4, 0.4, 0.7, 0.2])
    np.testing.assert_allclose(fit.score_initial, [0.25, 0.0])
    assert audit[0]["threshold"] == 4 * _TOL
    assert audit[1]["objective"] == fit.epsilon[1] == 0
    assert audit[1]["information"] is False
    assert fit.loglik == pytest.approx(4 * math.log(0.4) + 6 * math.log(0.6))


def test_carry_clips_even_when_production_did_not_and_rejects_overshoot() -> None:
    bounds = (0.1, 0.6)
    fit, audit = treatment.solve_treatment(
        (np.arange(10) < 4).astype(float),
        np.full(10, 0.3),
        np.ones((10, 1)),
        np.ones(10),
        _BINARY,
        bounds=bounds,
        tol=_TOL,
    )
    assert audit[0]["clipped"] == 0
    p = np.array([0.55, 0.1])
    carried = treatment.apply_treatment(
        p, np.array([[1.0], [0.0]]), fit.epsilon, _BINARY, bounds=bounds
    )
    np.testing.assert_array_equal(carried, [0.6, 0.1])
    with pytest.raises(treatment.TreatmentFailure, match="exceeds") as error:
        treatment.apply_treatment(p, np.full((2, 1), 100.0), fit.epsilon, _BINARY, bounds=bounds)
    assert error.value.detail["indicator"] == 7.0
    assert error.value.detail["clipped"] == 2
    with pytest.raises(treatment.TreatmentFailure, match="numerical"):
        treatment.apply_treatment(p, np.full((2, 1), 100.0), fit.epsilon, _BINARY, bounds=None)
    np.testing.assert_array_equal(p, [0.55, 0.1])


@pytest.mark.parametrize("failure", ["max_iter_reached", None])
def test_no_consumption_or_reselection_after_bounded_return(monkeypatch, failure) -> None:
    calls = []

    def failed(a, p, h, w, *, bounds, tol, qualify):
        calls.append(1)
        e = np.zeros(1)
        assert not qualify(e)
        assert qualify(np.array([math.log(14 / 9) * 2**45]))
        return MechanismFluctuation(p, e, e, e, e, failure=failure, converged=True, loglik=-10.0)

    monkeypatch.setattr(treatment, "solve_bounded_mechanism", failed)
    with pytest.raises(treatment.TreatmentFailure) as error:
        treatment.solve_treatment(
            (np.arange(10) < 4).astype(float),
            np.full(10, 0.3),
            np.full((10, 1), 2.0**-45),
            np.ones(10),
            _BINARY,
            bounds=(0.01, 0.99),
            tol=_TOL,
        )
    assert calls == [1]
    detail = error.value.detail
    assert detail["stage"] == ("solve" if failure else "finish")
    assert detail["solver_failure"] == failure
    assert detail["proposal"] == (0.0,)
    assert detail["rank"] == 1
    if failure:
        assert detail["reason"] == failure
        assert {"gradient", "max_correction", "min_margin", "method"}.isdisjoint(detail)
    else:
        assert detail["max_correction"] == pytest.approx(0.1)


@pytest.mark.parametrize("c", [0.00055, 0.1 / 19])
@pytest.mark.parametrize("reverse", [False, True])
def test_selected_clipped_root_is_vetoed_before_consumption(monkeypatch, c, reverse) -> None:
    p = np.repeat([0.01, 0.011], 200)
    a = np.tile(np.arange(200) == 0, 2).astype(float)
    h = np.column_stack((np.zeros(400), np.repeat([1.0, -c / 0.011], 200)))
    right = 0.005 + 0.005 * 0.011 / c
    change = math.log(right / (1 - right)) - math.log(0.011 / 0.989)
    e = np.array([0, -change * 0.011 / c])
    if reverse:
        a, p, h, e = 1 - a, 1 - p, -h[:, ::-1], e[::-1]

    def selected(a, p, h, w, *, bounds, tol, qualify):
        assert qualify(e)
        zero = np.zeros(2)
        return MechanismFluctuation(p, e, zero, zero, zero, loglik=-1.0)

    monkeypatch.setattr(treatment, "solve_bounded_mechanism", selected)
    with pytest.raises(treatment.TreatmentFailure, match="negative treatment likelihood") as error:
        treatment.solve_treatment(a, p, h, np.ones(400), _BINARY, bounds=(0.01, 0.99), tol=_TOL)
    detail = error.value.detail
    assert detail["stage"] == "finish"
    assert detail["gain"] < 0
    assert detail["clipped"] == 200
    fit, audit = treatment.solve_treatment(a, p, h, np.ones(400), _BINARY, bounds=None, tol=_TOL)
    left = 1 - fit.propensity[0] if reverse else fit.propensity[0]
    assert 0.005 < left < 0.01
    assert audit[0]["gain"] > 0

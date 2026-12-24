"""Equation (9) dispatch, block layout and carry vetoes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cleverly.fluctuation import _treatment_fit as treatment
from cleverly.fluctuation import mechanism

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
    # Use a feasible earlier entry with room for the full free proposal.
    box = treatment.freeze_box((p + np.repeat(counts / 10, 10, axis=0)) / 2, None, False)
    fit, audit = treatment.solve_treatment(
        response, p, h, np.ones(40), arms, bounds=None, tol=_TOL, strata=strata, n_strata=2, box=box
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
    carry = treatment.apply_treatment(
        np.full((4, 3), 0.5),
        h[::10],
        fit.epsilon,
        arms,
        bounds=None,
        fractions=fit.segment_fractions,
        strata=strata[::10],
        n_strata=2,
    )
    np.testing.assert_allclose(carry, np.clip(1 / (1 + np.exp(-shifts)), 0.25, 0.75))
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


@pytest.mark.parametrize("bounds", [None, (0.1, 0.6)])
def test_carry_projects_locally_even_if_production_did_not(bounds) -> None:
    fit, audit = treatment.solve_treatment(
        (np.arange(10) < 4).astype(float),
        np.full(10, 0.3),
        np.ones((10, 2)),
        np.ones(10),
        _BINARY,
        bounds=bounds,
        tol=_TOL,
    )
    assert audit[0]["clipped"] == 0
    np.testing.assert_allclose(fit.epsilon, math.log(14 / 9) / 2)
    p = np.array([0.2, 0.55, 0.1, 0.3])
    h = np.array([[2.0, 1.0], [100.0, 100.0], [0.0, 0.0], [1e5, 1e5]])
    diagnostics = []
    former = np.empty_like(p)
    carried = treatment.apply_treatment(
        p,
        h,
        fit.epsilon,
        _BINARY,
        bounds=bounds,
        fractions=fit.segment_fractions,
        diagnostics=diagnostics,
        former=former,
    )
    upper = 3 * p / (1 + 2 * p)
    if bounds is not None:
        upper = np.minimum(upper, bounds[1])
    expected = 1 / (1 + 4 * (9 / 14) ** 1.5)
    np.testing.assert_allclose(carried, [expected, upper[1], 0.1, upper[3]])
    assert diagnostics[0]["former_increment_exceeded"] == (bounds is not None)
    assert diagnostics[0]["projected_rows"] == 2
    assert diagnostics[0]["upper_contacts"] == 2
    assert diagnostics[0]["explicit_upper_contacts"] == (None if bounds is None else 1)
    if bounds is not None:
        assert carried[1] == 0.6
        assert carried[3] == pytest.approx(0.5625, abs=2e-16)
    assert former[-1] == (1.0 if bounds is None else bounds[1])
    with pytest.raises(treatment.TreatmentFailure, match="numerical"):
        treatment.apply_treatment(
            np.zeros_like(p),
            h,
            fit.epsilon,
            _BINARY,
            bounds=bounds,
            fractions=fit.segment_fractions,
        )
    np.testing.assert_array_equal(p, [0.2, 0.55, 0.1, 0.3])


@pytest.mark.parametrize("bounds", [None, (0.01, 0.99)])
@pytest.mark.parametrize("trial", [None, 0.0, 0.1 / 0.21])
def test_no_consumption_or_reselection_after_free_miss(monkeypatch, trial, bounds) -> None:
    calls = []

    def failed(self):
        calls.append(1)
        if trial is None:
            raise ValueError("forced exhaustion")
        return np.array([trial * 2**45])

    monkeypatch.setattr(treatment.TreatmentBlock, "solve_free", failed)
    with pytest.raises(treatment.TreatmentFailure) as error:
        treatment.solve_treatment(
            (np.arange(10) < 4).astype(float),
            np.full(10, 0.3),
            np.full((10, 1), 2.0**-45),
            np.ones(10),
            _BINARY,
            bounds=bounds,
            tol=_TOL,
        )
    assert calls == [1]
    detail = error.value.detail
    assert detail["rank"] == 1
    if trial is None:
        assert detail["stage"] == "solve"
        assert detail["reason"] == "forced exhaustion"
    else:
        assert detail["stage"] == "finish"
        assert detail["proposal"] == (trial * 2**45,)
        assert detail["max_correction"] > _TOL


@pytest.mark.parametrize("c", [0.00055, 0.1 / 19])
@pytest.mark.parametrize("reverse", [False, True])
def test_two_group_clipped_root_and_projected_free_step(monkeypatch, c, reverse) -> None:
    p = np.repeat([0.01, 0.011], 200)
    a = np.tile(np.arange(200) == 0, 2).astype(float)
    h = np.column_stack((np.zeros(400), np.repeat([1.0, -c / 0.011], 200)))
    right = 0.005 + 0.005 * 0.011 / c
    clipped = np.repeat([0.01, right], 200)
    # The old clipped equation admits a root with negative gain.
    np.testing.assert_allclose(h.T @ (a - clipped), 0, atol=1e-14)

    def gain(s):
        return np.sum(a * np.log(s / p) + (1 - a) * np.log((1 - s) / (1 - p)))

    assert gain(clipped) < 0
    lo, hi = math.log(0.005 / 0.995) - math.log(0.01 / 0.99), 0.0
    for _ in range(60):
        mid = (lo + hi) / 2
        raw = 1 / (1 + (1 - p) / p * np.exp(-mid * h[:, 1]))
        if h[:, 1] @ (a - raw) > 0:
            lo = mid
        else:
            hi = mid
    if reverse:
        a, p, h, raw = 1 - a, 1 - p, -h[:, ::-1], 1 - raw

    def forbidden(*args, **kwargs):
        pytest.fail("bounded solver entered the complete Q route")

    monkeypatch.setattr(mechanism, "solve_bounded_mechanism", forbidden)
    monkeypatch.setattr(treatment, "solve_bounded_mechanism", forbidden, raising=False)
    fit, audit = treatment.solve_treatment(a, p, h, np.ones(400), _BINARY, bounds=None, tol=_TOL)
    np.testing.assert_allclose(fit.propensity, raw, atol=2e-10, rtol=0)
    assert 0.005 < (1 - fit.propensity[0] if reverse else fit.propensity[0]) < 0.01
    assert audit[0]["gain"] == pytest.approx(gain(raw))
    assert fit.segment_valid and fit.converged
    np.testing.assert_array_equal(fit.segment_fractions, [1.0])
    explicit, audit = treatment.solve_treatment(
        a, p, h, np.ones(400), _BINARY, bounds=(0.01, 0.99), tol=_TOL
    )
    assert explicit.segment_valid and not explicit.converged
    assert audit[0]["free"]["gain"] == pytest.approx(gain(raw))
    assert audit[0]["gain"] == 0
    np.testing.assert_array_equal(explicit.segment_fractions, [0.0])
    np.testing.assert_array_equal(explicit.propensity, p)
    np.testing.assert_array_equal(explicit.score, explicit.score_initial)
    assert np.max(np.abs(explicit.score)) > _TOL
    carried = treatment.apply_treatment(
        p,
        np.full_like(h, np.nan),
        explicit.epsilon,
        _BINARY,
        bounds=(0.01, 0.99),
        fractions=explicit.segment_fractions,
    )
    np.testing.assert_array_equal(carried, p)


@pytest.mark.parametrize("bounds", [None, (0.01, 0.99)])
@pytest.mark.parametrize("scale", [1.0, 2.0**-45])
@pytest.mark.parametrize("extra", ["none", "intercept", "disjoint"])
def test_diluted_free_gradient_does_not_end_search(bounds, scale, extra) -> None:
    a = (np.arange(1000) % 10 < 4).astype(float)
    p = np.full(1000, 0.4 - 2.0e-9)
    h = scale * (np.arange(1000)[:, None] < 10)
    if extra != "none":
        p[10:] = 0.4
        h = np.column_stack((h, np.ones(len(a)) if extra == "intercept" else np.arange(1000) >= 10))
    fit, audit = treatment.solve_treatment(a, p, h, np.ones(1000), _BINARY, bounds=bounds, tol=_TOL)
    assert fit.n_iter >= 1
    assert fit.converged and fit.segment_valid
    assert audit[0]["max_correction"] <= _TOL
    np.testing.assert_allclose(fit.propensity[:10], 0.4, atol=_TOL, rtol=0)
    if extra == "none":
        np.testing.assert_array_equal(fit.propensity[10:], p[10:])
    else:
        np.testing.assert_allclose(fit.propensity[10:], p[10:], atol=_TOL, rtol=0)


def test_strata_apply_distinct_fractions_after_local_projection() -> None:
    strata = np.repeat(np.arange(3), [20, 10, 10])
    a = np.concatenate([(np.arange(10) < n) for n in (8, 4, 6, 5)]).astype(float)
    p = np.repeat([0.5, 0.5, 0.25], [20, 10, 10])
    entry = np.repeat([0.29, 0.5, 0.1], [10, 20, 10])
    box = treatment.freeze_box(entry, None, True)
    # The actually formed complement can tighten this wall by several ulps.
    np.testing.assert_allclose(box.upper[-10:], 0.25, rtol=0, atol=2e-16)
    p[-10:] = box.upper[-10:]
    h = np.eye(3)[strata]
    fit, audit = treatment.solve_treatment(
        a,
        p,
        h,
        np.ones(40),
        _BINARY,
        bounds=None,
        tol=_TOL,
        strata=strata,
        n_strata=3,
        box=box,
    )
    alpha, full, zero = fit.segment_fractions
    assert 0 < alpha < 1 and full == 1 and zero == 0
    assert [row["segment_reason"] for row in audit] == ["interior", "free", "blocked"]
    assert fit.segment_valid and not fit.converged
    np.testing.assert_array_equal(fit.propensity[-10:], p[-10:])
    np.testing.assert_allclose(fit.score, h.T @ (a - fit.propensity) / 40, atol=1e-15)
    assert fit.loglik == pytest.approx(
        np.sum(a * np.log(fit.propensity) + (1 - a) * np.log1p(-fit.propensity))
    )
    # A huge extrapolation saturates the raw carry. The first block must
    # interpolate from .2 toward odds .75 with the production fraction.
    carried = treatment.apply_treatment(
        np.full(3, 0.2),
        np.eye(3) * 1e5,
        fit.epsilon,
        _BINARY,
        bounds=None,
        fractions=fit.segment_fractions,
        strata=np.arange(3),
        n_strata=3,
    )
    np.testing.assert_allclose(carried, [1 / (1 + 4 * 3**-alpha), 3 / 7, 0.2], atol=1e-14)


@pytest.mark.parametrize("available", [True, False])
def test_segment_rejection_never_reports_free_gain_as_actual(monkeypatch, available) -> None:
    original = treatment.TreatmentBlock._check_gain

    def reject(self, s, change, diagnostics=None):
        if diagnostics is None:
            return original(self, s, change)
        if available:
            original(self, s, change, diagnostics)
            diagnostics["discrepancy"] = 1.0
        raise ValueError("forced second-stage gain failure")

    monkeypatch.setattr(treatment.TreatmentBlock, "_check_gain", reject)
    with pytest.raises(treatment.TreatmentFailure, match="forced second-stage") as error:
        treatment.solve_treatment(
            (np.arange(10) < 5).astype(float),
            np.full(10, 0.1),
            np.ones((10, 1)),
            np.ones(10),
            _BINARY,
            bounds=None,
            tol=_TOL,
        )
    detail = error.value.detail
    assert detail["stage"] == "segment"
    assert detail["segment_reason"] == "wall"
    assert detail["free"]["objective"] == pytest.approx(10 * math.log(0.5))
    assert abs(detail["free"]["discrepancy"]) < 1e-12
    if available:
        assert detail["discrepancy"] == 1.0
        assert detail["objective"] == pytest.approx(5 * math.log(0.25 * 0.75))
        assert 0 < detail["gain"] < detail["free"]["gain"]
    else:
        assert {
            "gain",
            "objective",
            "kl",
            "actual_product",
            "linear_product",
            "discrepancy",
        }.isdisjoint(detail)

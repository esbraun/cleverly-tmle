"""X314. Deterministic DR arm support and invariance of the delivered inference."""

from __future__ import annotations

import warnings
from dataclasses import replace
from functools import wraps
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly._inference_status import (
    DRTMLE_SPARSE_REASON,
    DRTMLE_UNAVAILABLE_REASON,
    SPARSE_ARM_STATUS,
)
from cleverly.data.causal_data import CausalData
from cleverly.estimators import DRTMLE, drtmle
from cleverly.estimators._arm_leverage import (
    ArmCount,
    _dr_concentration,
    _dr_warning,
    _with_dr_support,
    with_arm_leverage,
)
from cleverly.estimators._nuisance import KnownPropensity, Propensity, TiltedPropensity
from cleverly.estimators.reduced import ReducedSet
from cleverly.inference.influence import ParameterEstimate
from cleverly.targets.base import stratum_alias
from cleverly.validation.drtmle import correction_check
from tests.unit.test_propensity_calibration import _frame


@pytest.mark.parametrize("scale", [1e-240, 1.0, 1e240])
@pytest.mark.parametrize(
    "x", [np.ones(20), np.array([-3.0, 2.0, 0.0, 6.0]), np.array([1.0, -1e5, 5.0])]
)
def test_excess_sensitivity_is_the_norm_of_the_log_scale_derivative(x, scale):
    count, squared = _dr_concentration(scale * x)

    def contrast(t):
        weights = np.exp(t)
        return np.log(np.linalg.norm(x * weights)) - np.log(np.linalg.norm(weights))

    steps = np.eye(len(x)) * 1e-5
    derivatives = [(contrast(step) - contrast(-step)) / 2e-5 for step in steps]
    assert squared == pytest.approx(np.dot(derivatives, derivatives), abs=2e-10)
    assert count == pytest.approx(np.sum(x**2) ** 2 / np.sum(x**4))
    if np.ptp(x) == 0:
        assert squared == 0
    elif 0 in x:
        assert count != pytest.approx(np.sum(abs(x)) ** 2 / np.sum(x**2))


def _warning(x, *, calibrated=False, floor=20):
    vectors = ({1.0: x}, {1.0: np.ones(len(x))})
    return _dr_warning(
        [vectors[::-1] if calibrated else vectors], 1.0, np.ones(len(x), bool), floor, label=1
    )


@pytest.mark.parametrize(
    "x, why",
    [
        (np.array([]), "no observed rows"),
        (np.zeros(22), "zero"),
        (np.array([np.nan]), "nonfinite"),
        (np.array([np.inf]), "nonfinite"),
    ],
)
def test_unavailable_is_never_infinite_support(x, why):
    check = _warning(x)
    assert check.reason == DRTMLE_UNAVAILABLE_REASON
    assert why in check.detail


@pytest.mark.parametrize("floor", [20, 160])
def test_floor_is_strict_and_independent_of_flat_subtraction(floor):
    assert _warning(np.ones(floor), floor=floor) is None
    assert _warning(np.ones(floor - 1), floor=floor).reason == DRTMLE_SPARSE_REASON


@pytest.mark.parametrize("calibrated", [True, False])
def test_sensitivity_only_on_either_source(calibrated):
    # One squared share p and 99 equal others give T = (p - .01) sqrt(100/99).
    for t in (0.06999999, 0.07000001):
        p = 0.01 + t * np.sqrt(0.99)
        x = np.sqrt(np.r_[p, np.full(99, (1 - p) / 99)])
        assert _dr_concentration(x)[0] > 20
        check = _warning(x, calibrated=calibrated)
        if t < 0.07:
            assert check is None
        else:
            assert check.reason == DRTMLE_SPARSE_REASON
            assert (
                "calibrated inverse propensity" if calibrated else "corrected outcome coefficient"
            ) in check.detail


def _data(a, strata=None):
    arms = tuple(map(float, np.unique(a)))
    return SimpleNamespace(
        n=len(a),
        weights=np.ones(len(a)),
        treatment=a,
        strata=strata,
        arm_codes=arms,
        is_binary_treatment=len(arms) == 2,
        arm_label=int,
        n_strata=len(np.unique(strata)) if strata is not None else 0,
        stratum_label=str,
    )


@pytest.mark.parametrize("auto", [False, True])
def test_initial_ties_shape_merge_and_opposite_arm(auto):
    # Three tied score blocks. The middle has 15 treated and lower SSE cost
    # when merged left (.2 vs .3) than right (.3 vs .75). The other arm has
    # counts 80, 35, 20 in reverse score order and never needs a merge.
    sizes = [100, 50, 80]
    a = np.concatenate([np.arange(n) < m for n, m in zip(sizes, [20, 15, 60], strict=True)]).astype(
        float
    )
    g = np.repeat([0.01, 0.4, 0.95], sizes)
    prop = Propensity(np.c_[1 - g, g], (0.0, 1.0))
    result = drtmle._dr_calibrated_weights(_data(a), prop, (0.24, 0.72), auto)
    factor = (20 / 0.24 + 15 / 0.4) / 150
    for arm, expected in enumerate(([0.8, 0.7, 0.25], [0.24 * factor, 0.4 * factor, 0.75])):
        levels = np.repeat(expected, sizes)
        if not auto:
            levels = np.clip(levels, 0.24, 0.72)
        np.testing.assert_allclose(result[arm], 1 / levels, rtol=1e-14)


def test_exact_minimum_and_equal_cost_tie_merge_toward_lower_score():
    # Both orientations have frequencies .25, .5, .75 and arm counts 20, 19, 60.
    # Equal neighbouring masses and gaps make the two pooling costs identical.
    sizes = [80, 38, 80]
    a = np.concatenate([np.arange(n) < m for n, m in zip(sizes, [20, 19, 60], strict=True)]).astype(
        float
    )
    g = np.repeat([0.125, 0.5, 0.875], sizes)
    prop = Propensity(np.c_[1 - g, g], (0.0, 1.0))
    result = drtmle._dr_calibrated_weights(_data(a), prop, (0.01, 0.99), True)
    scale = (20 / 0.125 + 19 / 0.5) / 118
    expected = 1 / np.repeat([0.125 * scale, 0.5 * scale, 0.75], sizes)
    np.testing.assert_allclose(result[1], expected)
    np.testing.assert_allclose(result[0], expected[::-1])


def test_three_arms_keep_separate_calibration_and_reduction_columns():
    counts = np.array([[20, 40, 60], [60, 20, 40], [40, 60, 20]])
    a = np.concatenate([np.repeat(np.arange(3), row) for row in counts])
    raw = np.repeat(counts / 130, 120, axis=0)
    prop = Propensity(raw, (0.0, 1.0, 2.0), simplex=False)
    result = drtmle._dr_calibrated_weights(_data(a), prop, (0.2, 0.4), True)
    for arm in range(3):
        np.testing.assert_allclose(result[arm], np.repeat(120 / counts[:, arm], 120))
    reduced = ReducedSet(raw, raw, np.zeros_like(raw), prop.arms, (0.2, 0.4))
    record = SimpleNamespace(guard=("Q",), reduced=reduced, bounds=(0.2, 0.4))
    coefficients = drtmle._dr_coefficients(
        SimpleNamespace(propensity=prop),
        SimpleNamespace(reduction=record, mechanism=SimpleNamespace(propensity=raw)),
    )
    for arm in range(3):
        np.testing.assert_array_equal(coefficients[arm], 1 / np.clip(raw[:, arm], 0.2, 0.4))


@pytest.mark.parametrize("reduction", ["univariate", "bivariate"])
@pytest.mark.parametrize("guard", [("Q",), ("g",), ("Q", "g")])
def test_solved_signed_coefficient_even_at_zero_residual(guard, reduction):
    prop = Propensity(np.array([[0.4, 0.6], [0.6, 0.4]]), (0.0, 1.0))
    initial = SimpleNamespace(propensity=prop)
    gr = np.array([[0.01, 0.9], [0.5, 0.4]])
    gr2 = np.array([[1.0, 2.0], [-3.0, -1.0]])
    if reduction == "bivariate":
        gr2.fill(np.nan)
    reduced = ReducedSet(np.zeros_like(gr), gr, gr2, prop.arms, (0.01, 0.99), reduction)
    record = SimpleNamespace(guard=guard, reduced=reduced, bounds=(0.2, 0.7))
    mean = SimpleNamespace(
        reduction=record,
        mechanism=SimpleNamespace(propensity=np.array([0.99, 0.01])),
        targeted=SimpleNamespace(observed=np.zeros(2)),
    )
    result = drtmle._dr_coefficients(initial, mean)
    for arm, g in enumerate((np.array([0.3, 0.8]), np.array([0.7, 0.2]))):
        bounded = np.clip(gr[:, arm], 0.2, 0.7)
        expected = 1 / g
        if "g" in guard:
            expected = 1 / bounded if reduction == "bivariate" else expected - gr2[:, arm] / bounded
        np.testing.assert_allclose(result[arm], expected, atol=1e-14)
    assert not np.array_equal(result[0], 1 / prop.values[:, 0])
    assert "missing final mean reduction" in drtmle._dr_coefficients(initial, None)[0]
    mean.mechanism.propensity[0] = np.inf
    assert np.isnan(drtmle._dr_coefficients(initial, mean)[0][0])
    mean.mechanism = None
    if "Q" in guard:
        assert "missing final tilted mechanism" in drtmle._dr_coefficients(initial, mean)[0]


def _estimates(names, n):
    return {name: ParameterEstimate(name, 0.3, np.ones(n), 0.2, n, n) for name in names}


def test_one_repeat_and_one_stratum_only():
    a = np.tile([0.0, 1.0], 400)
    strata = np.repeat([0, 1], [80, 720])
    data = _data(a, strata)
    flat = {arm: np.ones(len(a)) for arm in data.arm_codes}
    # A threefold coefficient in one small stratum. The marginal sees
    # the same exceptional row but with a much smaller squared share.
    affected = {**flat, 1.0: np.where(np.arange(len(a)) == 1, 3.0, 1.0)}
    draws = [(flat, flat), (affected, flat), (flat, flat)]
    names = ["ey1", "ey0", "ate", "rr", "or"]
    names += [stratum_alias(name, label) for label in ("0", "1") for name in names]
    estimates = _estimates(names, len(a))
    result = _with_dr_support(estimates, data, 0.0, draws, True, None)
    for name in names:
        if name in [stratum_alias(stem, "0") for stem in ("ey1", "ate", "rr", "or")]:
            assert result[name].inference == SPARSE_ARM_STATUS
            assert "arm 1 on draw 2" in result[name].support.reason
        else:
            assert result[name] is estimates[name]


def test_sparse_arm_does_not_spill_into_other_contrasts():
    a = np.tile([0.0, 1.0, 2.0], 80)
    data = _data(a)
    flat = {arm: np.ones(len(a)) for arm in data.arm_codes}
    affected = {**flat, 2.0: np.where(np.arange(len(a)) == 2, 30.0, 1.0)}
    names = ["ey[2]", "ey[1]", "ate[2 vs 0]", "ate[1 vs 0]", "rr[2 vs 0]", "or[2 vs 0]"]
    estimates = _estimates(names, len(a))
    result = _with_dr_support(estimates, data, 0.0, [(flat, affected)], True, None)
    assert {name for name, item in result.items() if item.inference == SPARSE_ARM_STATUS} == {
        "ey[2]",
        "ate[2 vs 0]",
        "rr[2 vs 0]",
        "or[2 vs 0]",
    }


def _fit(**options: Any):
    frame = _frame(n=300)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            DRTMLE(
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(C=0.05),
                estimands=("ate", "ey1", "ey0"),
                q_bounds=(-10.0, 10.0),
                random_state=0,
                simultaneous="repeats" not in options,
                **{"cross_fit": False, **options},
            )
            .fit(frame, outcome="Y", treatment="A", covariates=["w0", "w1", "v"])
            .single()
        )


@pytest.mark.parametrize(
    "options",
    [
        {"guard": ("g",)},
        {"guard": ("Q",), "update_order": "benkeser"},
        {"reduction": "bivariate"},
        {"cross_fit": True, "n_folds": 3, "reduced_crossfit": "pooled"},
        {"cross_fit": True, "n_folds": 3, "repeats": 2},
    ],
)
def test_the_warning_keeps_the_solved_fit_and_interval_bitwise(monkeypatch, options):
    calls = []

    def count_fits(learner):
        fit = learner.fit

        @wraps(fit)
        def counted(self, *args, **kwargs):
            calls.append(learner)
            return fit(self, *args, **kwargs)

        monkeypatch.setattr(learner, "fit", counted)

    count_fits(LinearRegression)
    count_fits(LogisticRegression)
    state = np.random.get_state()  # noqa: NPY002 - observe the global RNG itself
    checked = _fit(**options)
    after = np.random.get_state()  # noqa: NPY002
    assert state[0] == after[0] and state[2:] == after[2:]
    np.testing.assert_array_equal(state[1], after[1])
    checked_calls = calls.copy()
    calls.clear()
    monkeypatch.setattr(DRTMLE, "_leveraged", drtmle.TMLE._leveraged)
    original = _fit(**options)
    assert calls and checked_calls == calls
    if not options.get("cross_fit"):
        assert DRTMLE_SPARSE_REASON in checked["ey1"].support.reason
        assert DRTMLE_SPARSE_REASON not in original["ey1"].support.reason
    assert correction_check(checked, tolerance=1.0) == correction_check(original, tolerance=1.0)
    if "repeats" in options:
        assert checked.simultaneous is original.simultaneous is None
    else:
        assert checked.simultaneous.bands == original.simultaneous.bands
    assert checked.covariance().tobytes() == original.covariance().tobytes()
    for name, item in checked.estimates.items():
        other = original[name]
        assert item.influence_curve.tobytes() == other.influence_curve.tobytes()
        assert item.leverage == other.leverage
        assert item.reference_df == other.reference_df
        assert item.propensity_calibration is None

        def numbers(estimate):
            return np.array(
                [estimate.psi, estimate.variance, estimate.std_error, *estimate.ci]
            ).tobytes()

        assert numbers(item) == numbers(other)
    for draw, before in zip(checked.repeats, original.repeats, strict=True):
        fluctuation, old = draw.fluctuations["mean"], before.fluctuations["mean"]
        assert fluctuation.variance_mechanism is None
        for field in ("score", "epsilon"):
            for x, y in (
                (fluctuation, old),
                (fluctuation.reduction, old.reduction),
                (fluctuation.mechanism, old.mechanism),
            ):
                if x is None:
                    assert y is None
                else:
                    assert (
                        np.asarray(getattr(x, field)).tobytes()
                        == np.asarray(getattr(y, field)).tobytes()
                    )


@pytest.mark.parametrize(
    "route",
    [
        "empty_guard",
        "known",
        "tilted",
        "varying",
        "zero",
        "cluster",
        "replicates",
        "has_missing_treatment",
        "has_missing_outcome",
        "effect_modification",
        "treatment_observation",
        "msm",
        "regimes",
        "policies",
        "incremental",
        "riesz",
        "intermediate",
        "density",
    ],
)
def test_exclusions_never_read_diagnostic_vectors(monkeypatch, route):
    engine = DRTMLE(guard=() if route == "empty_guard" else ("g",), g_bounds=(0.02, 0.98))
    data = _data(np.tile([0.0, 1.0], 20))
    data.cluster = data.replicates = data.known_treatment = None
    data.has_missing_treatment = data.has_missing_outcome = data.has_intermediate = False
    data.treatment_kind = "discrete"
    data.is_continuous_treatment = False
    if route in ("cluster", "replicates", "has_missing_treatment", "has_missing_outcome"):
        setattr(data, route, True)
    elif route == "varying":
        data.weights[-1] = 1.0000000000001
    elif route == "zero":
        data.weights[:] = 0
    elif route == "density":
        data.treatment_kind = "continuous"
    kind = {"known": KnownPropensity, "tilted": TiltedPropensity}.get(route, Propensity)
    nuisance = SimpleNamespace(propensity=kind(np.full((data.n, 2), 0.5), data.arm_codes))
    for name in (
        "riesz",
        "msm",
        "regimes",
        "policies",
        "incremental",
        "effect_modification",
        "treatment_observation",
    ):
        setattr(nuisance, name, True if name == route else None)
    corrected = _estimates(["ey1"], data.n)
    monkeypatch.setattr(drtmle.TMLE, "_leveraged", lambda *args: corrected)
    monkeypatch.setattr(drtmle, "_dr_coefficients", lambda *args: pytest.fail(route))
    config = SimpleNamespace(parameter_axis="arm", g_bounds=(0.02, 0.98))
    assert (
        engine._leveraged(
            {}, data, config, [nuisance], None, 1.0 if route == "intermediate" else None
        )
        is corrected
    )


def test_old_warning_only_and_withheld_precedence():
    a = np.tile([0.0, 1.0], 50)
    data = _data(a)
    flat = {arm: np.ones(len(a)) for arm in data.arm_codes}
    bad = {arm: np.zeros(len(a)) for arm in data.arm_codes}
    estimates = _estimates(["ey1", "ey0"], len(a))
    estimates["ey1"] = replace(estimates["ey1"], inference="reduced_regression_plugin")
    estimates = with_arm_leverage(
        estimates,
        [{"ey0": ArmCount(12, 12, 12, False, ())}],
        cross_fit=True,
        classification=None,
    )
    assert estimates["ey0"].inference == SPARSE_ARM_STATUS
    assert "12 effective rows" in estimates["ey0"].support.reason
    assert (
        _with_dr_support(estimates, data, 0.0, [(flat, flat)], True, None)["ey0"]
        is estimates["ey0"]
    )
    assert (
        _with_dr_support(estimates, data, 0.0, [(bad, flat)], True, None)["ey1"] is estimates["ey1"]
    )


def test_dr_calibrates_flat_initial_scores_within_each_stratum(monkeypatch):
    # Treated h is 20 in the first stratum and 2 in the second. Each is flat
    # locally, but pooling the calibration would erase the marginal warning.
    a = np.repeat([1, 0, 1, 0], [20, 380, 400, 400])
    strata = np.repeat([0, 1], [400, 800])
    data = CausalData.from_arrays(np.arange(len(a)), a, strata, strata=strata, strata_names=["S"])
    engine = DRTMLE(guard=("Q",), g_bounds="auto", cross_fit=True)
    bounds = drtmle.resolve_g_bounds("auto", data.n, for_att=False)
    config = SimpleNamespace(parameter_axis="arm", g_bounds=bounds, cross_fit=True)
    nuisance = SimpleNamespace(
        propensity=Propensity(np.full((data.n, 2), 0.5), data.arm_codes),
        riesz=None,
        regimes=None,
        policies=None,
        incremental=None,
        msm=None,
        effect_modification=None,
        treatment_observation=None,
    )
    names = ["ey1", "ey0"]
    names += [stratum_alias(name, data.stratum_label(i)) for i in range(2) for name in names]
    estimates = _estimates(names, data.n)
    flat = dict.fromkeys(data.arm_codes, np.full(data.n, 2.0))
    monkeypatch.setattr(drtmle.TMLE, "_leveraged", lambda *args: estimates)
    monkeypatch.setattr(drtmle, "_dr_coefficients", lambda *args: flat)
    result = engine._leveraged(estimates, data, config, [nuisance], None, None)
    assert result["ey1"].inference == SPARSE_ARM_STATUS
    reason = result["ey1"].support.reason
    assert "calibrated inverse propensity, m=420" in reason
    assert "effective count of 28.74" in reason
    for name in names[1:]:
        assert result[name] is estimates[name]

"""Held DR treatment rules survive replay independently of the fitted gr1 limits."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from cleverly.estimators import DRTMLE
from cleverly.estimators.tmle import _treatment_inputs
from cleverly.exceptions import CapabilityError
from cleverly.sensitivity.positivity import positivity_report, truncation_curve
from cleverly.utils.bounds import resolve_g_bounds
from tests.conftest import linear_drtmle


@pytest.fixture(scope="module")
def balanced():
    # Each W x A cell has mean .5, so no score needs to move at entry.
    frame = pd.DataFrame(
        {
            "W": np.tile(np.repeat([0, 1], 4), 8),
            "A": np.tile([0, 0, 1, 1], 16),
            "Y": np.tile([0, 1], 32),
        }
    )
    settings = linear_drtmle(estimands=("ate",), cross_fit=False, guard=("Q",), n_jobs=1)
    return DRTMLE(**settings).fit(frame, outcome="Y", treatment="A").single()


def test_held_pair_changes_only_active_rule(balanced):
    result = balanced
    raw = result.nuisance.propensity.values.copy()
    fitted = result.nuisance.reduced.treatment_policy
    assert fitted.automatic
    assert fitted.reduced_bounds == resolve_g_bounds("auto", len(raw))
    assert result.fluctuations["mean"].reduction.treatment_policy == fitted
    for pair in (fitted.reduced_bounds, (0.1, 0.8), None):
        _, draws = result.estimator.retarget(
            result.data, result.nuisance, estimands=("ate",), g_bounds=pair
        )
        record = draws["mean"].reduction
        assert record.reduced.treatment_policy == fitted
        assert record.reduced.g_bounds == fitted.reduced_bounds
        active = record.treatment_policy
        assert active.reduced_bounds == fitted.reduced_bounds
        assert active.automatic == (pair is None)
        assert active.treatment_bounds == pair
        assert record.bounds == (pair or (0.0, 1.0))
        np.testing.assert_array_equal(result.nuisance.propensity.values, raw)


def test_held_grid_marks_free_reference_separately(balanced):
    pair = balanced.config.g_bounds
    explicit = truncation_curve(balanced, bounds=[pair])
    assert explicit.treatment_rule.tolist() == ["constrained"]
    assert explicit.fitted_treatment_rule.tolist() == ["free"]
    assert not explicit.is_fitted_bound.any()
    default = truncation_curve(balanced)
    fitted = default[default.is_fitted_bound]
    assert fitted.treatment_rule.tolist() == ["free"]
    assert fitted.truncated_fraction.tolist() == [0.0]
    assert fitted.delta_from_fitted.tolist() == [0.0]


def test_closing_weights_do_not_read_the_reduced_bound(balanced):
    fit = balanced.fluctuations["mean"]
    final = np.resize([0.004, 0.996], balanced.data.n)
    changed = replace(fit, mechanism=replace(fit.mechanism, propensity=final))
    draws = {"mean": changed}
    working, config = _treatment_inputs(balanced.nuisance, balanced.config, draws)
    np.testing.assert_array_equal(working.bounded_propensity(config.g_bounds)[:, 1], final)
    draw = replace(balanced.repeats[0], fluctuations=draws)
    report = positivity_report(replace(balanced, repeats=(draw,)))
    assert report.bounds == (0.0, 1.0)
    assert report.clever_covariate_max["mean"] == pytest.approx(250.0)


def test_direct_retarget_preserves_declaration_check(balanced):
    declared = balanced.data.with_known_mechanism(np.full(balanced.data.n, 0.5))
    fit = balanced.estimator.fit(declared).single()
    with pytest.raises(CapabilityError, match="outside the truncation bounds"):
        fit.estimator.retarget(fit.data, fit.nuisance, estimands=("ate",), g_bounds=(0.1, 0.45))


def test_evaluation_declaration_precedes_numeric_projection(balanced):
    data = balanced.data
    production = data.with_known_mechanism(np.full(data.n, 0.5))
    evaluation = data.with_known_mechanism(np.full(data.n, 0.03))
    settings = linear_drtmle(
        estimands=("ate",), cross_fit=False, guard=("Q",), n_jobs=1, evaluation=evaluation
    )
    bad = (0.1, 0.9)
    with pytest.raises(CapabilityError, match="evaluation rows"):
        DRTMLE(**settings, g_bounds=bad).fit(production)
    fit = DRTMLE(**settings).fit(production).single()
    with pytest.raises(CapabilityError, match="evaluation rows"):
        fit.estimator.retarget(fit.data, fit.nuisance, estimands=("ate",), g_bounds=bad)
    with pytest.raises(CapabilityError, match="evaluation rows"):
        truncation_curve(fit, bounds=[bad])
    grid = truncation_curve(fit)
    assert set(grid.bound[~grid.is_fitted_bound]) == {0.001, 0.005, 0.01, 0.025}
    assert grid.is_fitted_bound.sum() == 1
    for pair in (None, (0.01, 0.99)):
        _, draw = fit.estimator.retarget(fit.data, fit.nuisance, estimands=("ate",), g_bounds=pair)
        record = draw["mean"].reduction
        assert record.evaluation is not None
        assert record.treatment_policy.treatment_bounds == pair
        assert all(entry.projected == 0 for entry in record.entry_audit)


def test_free_treatment_public_readers(balanced):
    from cleverly.assessment import TruncationCurve, _truncation_item
    from cleverly.exceptions import PositivityWarning
    from cleverly.plotting._overlap import _limits

    nuisance = balanced.nuisance
    low = np.tile([0.996, 0.004], (balanced.data.n, 1))
    changed = replace(nuisance, propensity=replace(nuisance.propensity, values=low))
    with pytest.warns(PositivityWarning, match="automatic reference range") as warnings:
        balanced.estimator._warn_on_positivity(
            balanced.data, changed, balanced.config, estimands=("ate",)
        )
    assert "remain uncapped" in str(warnings[0].message)
    assert "Automatic reference" in _limits(balanced)[0].label
    numeric = truncation_curve(balanced, bounds=[balanced.config.g_bounds])
    assert "constrained updates only" in _truncation_item(numeric, balanced).detail
    explicit = str(TruncationCurve(numeric).summary("full"))
    assert "None (free)" in explicit
    assert "Free (fitted)" not in explicit
    marked = str(TruncationCurve(truncation_curve(balanced)).summary("full"))
    assert "Free (fitted)" in marked
    assert "automatic reference" in marked
    assert "the limits the fit used" not in marked


@pytest.mark.parametrize("route", ["numeric", "free", "derived", "omitted"])
def test_later_retarget_refusal_has_trial_and_repeat(balanced, monkeypatch, route):
    from cleverly.estimators._treatment_failure import TargetingSafetyError, targeting_attempt
    from cleverly.fluctuation._treatment_fit import TreatmentFailure
    from cleverly.sensitivity import _derived, omitted_variable, positivity

    draw = balanced.repeats[0]
    result = replace(balanced, repeats=(draw, replace(draw, seed=83)))
    pair = result.config.g_bounds
    calls = []

    def retarget(*args, **kwargs):
        if route == "free" and kwargs["g_bounds"] is not None:
            return balanced.estimates, draw.fluctuations
        calls.append(kwargs["g_bounds"])
        if len(calls) == 2:
            with targeting_attempt():
                raise TreatmentFailure("held rejection", "closing", equation="(8)")
        return balanced.estimates, draw.fluctuations

    def forbid(*args, **kwargs):
        pytest.fail("a failed repeat cannot enter aggregation")

    monkeypatch.setattr(result.estimator, "retarget", retarget)
    monkeypatch.setattr(_derived, "median_estimates", forbid)
    monkeypatch.setattr(omitted_variable, "fit_wide_bound_refusal", lambda *a: None)
    monkeypatch.setattr(omitted_variable, "_elements_for", lambda *a: None)
    monkeypatch.setattr(omitted_variable, "_estimate_draw", lambda *a: None)
    if route == "numeric":
        monkeypatch.setattr(positivity, "median_estimates", forbid)
    with pytest.raises(TargetingSafetyError) as caught:
        if route == "derived":
            _derived._derived_risk_ratio(result, "ate")
        elif route == "omitted":
            omitted_variable._bound_draws(result, "ate", "auto")
        else:
            truncation_curve(result, bounds=[pair] if route == "numeric" else None)
    record = caught.value.record
    assert (record.draw, record.seed, record.reason) == (1, 83, "held rejection")
    assert len(calls) == 2
    if route in ("numeric", "free"):
        assert record.detail["trial_pair"] == pair
        assert record.detail["trial_automatic"] is (route == "free")
    else:
        assert "trial_pair" not in record.detail


@pytest.mark.parametrize("missing", [False, True])
def test_declared_fixed_and_missing_production_replay(missing):
    from tests.unit.test_dr_safety_public import _fit, _frame

    counts = (16, 16) if missing else (32, 32)
    frame = _frame((32, 32), counts, (0.5, 0.5))
    fit = _fit(frame, declared=True, guard=("Q", "g") if missing else ("g",))
    kwargs = {"estimands": ("ey0", "ey1")}
    bad = (0.1, 0.45)
    with pytest.raises(CapabilityError, match="outside the truncation bounds"):
        fit.estimator.retarget(fit.data, fit.nuisance, g_bounds=bad, **kwargs)
    with pytest.raises(CapabilityError, match="outside the truncation bounds"):
        truncation_curve(fit, bounds=[bad])
    fit.estimator.retarget(fit.data, fit.nuisance, g_bounds=(0.1, 0.9), **kwargs)


def test_fixed_g_companion_declaration_on_replay_and_grid(balanced):
    data = balanced.data
    production = data.with_known_mechanism(np.full(data.n, 0.5))
    evaluation = data.with_known_mechanism(np.full(data.n, 0.03))
    settings = linear_drtmle(
        estimands=("ate",), cross_fit=False, guard=("g",), n_jobs=1, evaluation=evaluation
    )
    bad = (0.1, 0.9)
    with pytest.raises(CapabilityError, match="evaluation rows"):
        DRTMLE(**settings, g_bounds=bad).fit(production)
    fit = DRTMLE(**settings, g_bounds=(0.01, 0.99)).fit(production).single()
    with pytest.raises(CapabilityError, match="evaluation rows"):
        fit.estimator.retarget(fit.data, fit.nuisance, estimands=("ate",), g_bounds=bad)
    with pytest.raises(CapabilityError, match="evaluation rows"):
        truncation_curve(fit, bounds=[bad])
    assert set(truncation_curve(fit).bound) == {0.001, 0.005, 0.01, 0.025}
    _, draws = fit.estimator.retarget(
        fit.data, fit.nuisance, estimands=("ate",), g_bounds=(0.02, 0.98)
    )
    assert draws["mean"].reduction.evaluation is not None


@pytest.mark.parametrize("guard", [("Q",), ("g",)])
def test_retarget_retains_cached_declaration_on_original_rows(balanced, guard):
    data = balanced.data
    production = data.with_known_mechanism(np.full(data.n, 0.5))
    settings = linear_drtmle(estimands=("ate",), cross_fit=False, guard=guard, n_jobs=1)
    fit = DRTMLE(**settings).fit(production).single()
    assert data.known_treatment is None
    with pytest.raises(CapabilityError, match="outside the truncation bounds"):
        fit.estimator.retarget(data, fit.nuisance, estimands=("ate",), g_bounds=(0.1, 0.45))

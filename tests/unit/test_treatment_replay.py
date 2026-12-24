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

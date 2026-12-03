"""Test 10 (X54 (l) S-l1): the learned-rule truth harness and review 5 m1's saturation witness."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from cleverly.interventions import LearnedRule, NaturalCourse, Static
from tests.studies import few_cluster_floor_tmle as source
from tests.studies import few_cluster_learned_rule as harness
from tests.studies import few_cluster_point_laws as laws
from tests.studies._learned_rule_law import _blip


def _fitted(intercept: float, coefficients: list[float]):
    """A fitted :func:`harness.outcome_learner` with its coefficients set by hand."""
    model = harness.outcome_learner()
    rng = np.random.default_rng(0)
    design = np.column_stack([rng.integers(0, 2, 400), rng.normal(size=(400, 3))]).astype(float)
    model.fit(design, rng.integers(0, 2, 400))
    model.named_steps["model"].intercept_ = np.array([intercept])
    model.named_steps["model"].coef_ = np.array([coefficients])
    return model


@pytest.mark.parametrize("law", ["equal10_rule", "equal10_ruleweak_step1"])
def test_the_half_space_is_the_plug_in_rule_off_saturation(law):
    """With moderate coefficients the half-space and the realized rule agree everywhere, and the
    value is the exact integral, which a Monte Carlo of the realized rule reproduces (on a
    declared law and on a clause-1 step law, re-review 3)."""
    spec = laws.LAWS[law]
    model = _fitted(-0.3, [0.4, 0.5, 0.3, 0.5, 3.0, 0.2, -0.5])
    b0, b = harness.half_space(model)
    assert (b0, b.tolist()) == (0.4, [3.0, 0.2, -0.5])
    rows = harness.reference_rows()
    assert np.array_equal(b0 + rows @ b > 0, _blip(model, rows) > 0)
    value, fell_back = harness.rule_value(model, spec, rows[:100])
    assert not fell_back
    assert value == pytest.approx(harness.realized_value(model, spec), abs=5 * 0.0005)


def test_a_saturated_fit_takes_the_realized_rule():
    """Review 5 m1: where both arm logits pass about 37 both predictions are 1.0, the plug-in
    rule assigns arm 0 and the half-space may assign arm 1. The harness then values the realized
    rule by Monte Carlo; the mutation that keeps the half-space reads a value off by more than
    0.01."""
    spec = laws.LAWS["equal10_rule"]
    model = _fitted(45.0, [1.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0])
    b0, b = harness.half_space(model)
    rows = harness.reference_rows()
    assert np.any((b0 + rows @ b > 0) != (_blip(model, rows) > 0))
    value, fell_back = harness.rule_value(model, spec, rows[:100])
    assert fell_back
    assert value == pytest.approx(harness.realized_value(model, spec), abs=1e-12)
    assert abs(harness.rule_law_value(b0, b, spec) - value) > 0.01


@pytest.mark.parametrize("fit", ["tmle_in_sample_known", "tmle_stacked_estimated"])
def test_the_harness_reproduces_the_fit_rule_and_values_each_fold(fit):
    """Rule L4: each refit fold rule equals the fit's rule on its validation rows; the truth is
    the fold-mass-weighted average (one rule in sample), and a refit with another learner is
    refused."""
    spec = laws.LAWS["unequal_rule"]
    frame = laws.draw("unequal_rule", 10, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = source.point_result(
            fit,
            frame,
            10,
            covariate_columns=("W1", "W2", "V"),
            estimands=None,
            learned_rule=LearnedRule(loss="plug_in"),
            interventions=[Static(1.0, "treat"), NaturalCourse()],
            outcome_learner=harness.outcome_learner(),
        )
    truth = harness.harness(result, harness.outcome_learner(), spec, "learned rule")
    folds = 1 if fit == "tmle_in_sample_known" else len(list(result.nuisance.folds))
    assert len(truth.fold_values) == folds
    # The stacked target weights each fold by its share of the weight mass (design review
    # m2); on this unequal-size draw the folds' masses differ, so the unweighted mean misses.
    masses = [
        float(np.sum(np.asarray(result.data.weights, dtype=float)[np.asarray(test)]))
        for _, test in result.nuisance.folds
    ]
    weights = np.asarray(masses) / np.sum(masses) if folds > 1 else np.ones(1)
    assert truth.truth == pytest.approx(float(np.dot(weights, truth.fold_values)), abs=1e-12)
    if folds > 1:
        assert truth.truth != pytest.approx(np.mean(truth.fold_values), abs=1e-4)
    assert truth.rows_checked == len(frame)
    assert 0.2 < truth.truth < 0.8
    with pytest.raises(harness.HarnessMismatch):
        harness.harness(result, source.outcome_learner(), spec, "learned rule")

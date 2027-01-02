"""Exact integration of a policy beside an odds tilt in either order."""

import importlib
from itertools import product

import numpy as np
import pandas as pd
import pytest

from cleverly.exceptions import CapabilityError
from cleverly.interventions import Incremental, Shift
from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE, DynamicRegimen, ParametricGFormula

from ._unseen_history_support import drawn, share_of


def panel():
    rows = []
    for w, a, l, b in product(range(2), repeat=4):
        count = (2 - a) * (3 if l == a else 1) * (2 if b == l else 1)
        successes = 1 + 2 * a + 2 * l + 3 * b
        rows.extend((w, a, l, b, int(i < successes)) for i in range(10) for _ in range(count))
    return pd.DataFrame(rows, columns=["W", "A", "L", "B", "Y"])


def grid(seed, stream, units, copies, node, column):
    # Independent midpoint grids for A, L and B. The last must resolve fifths too.
    if node == 1:
        return (copies % 4 + 0.5) / 4
    if column == importlib.import_module("cleverly.longitudinal.gformula")._COL_TREATMENT:
        return (copies // 16 % 20 + 0.5) / 20
    return (copies // 4 % 4 + 0.5) / 4


@pytest.mark.parametrize("first", [True, False])
def test_policy_beside_tilt(monkeypatch, first):
    gf = importlib.import_module("cleverly.longitudinal.gformula")
    monkeypatch.setattr(gf, "counter_uniforms", grid)
    frame = panel()
    policy = drawn(lambda h: share_of(0.25, h), "quarter")
    tilt = Incremental(2.0)
    rules = (tilt, policy) if first else (policy, tilt)
    plans = {"q": DynamicRegimen("q", rules)}
    roles = {
        "outcome": "Y",
        "treatment": ["A", "B"],
        "baseline": ["W"],
        "time_varying": [[], ["L"]],
    }
    saturated = GLM(interactions=8, tol=1e-13)
    options = {
        "random_state": 173,
        "simultaneous": False,
        "outcome_learner": saturated,
        "treatment_learner": saturated,
    }
    result = ParametricGFormula(plans, n_draws=320, covariate_learner=saturated, **options).fit(
        frame, **roles
    )
    # E[Y] = .1 + .2 E[A] + .2 E[L] + .3 E[B].
    a = 0.5 if first else 0.25
    l = 0.25 + a / 2
    b = 0.25 if first else 0.5 + 0.3 * l
    truth = 0.1 + 0.2 * a + 0.2 * l + 0.3 * b
    assert result.psi("ey_regimen[q]") == pytest.approx(truth, abs=1e-12)
    g = np.column_stack([np.full(len(frame), 1 / 3), (1 + frame.L) / 3])
    q = np.full_like(g, 0.25)
    j = 0 if first else 1
    q[:, j] = 2 * g[:, j] / (1 + g[:, j])
    observed = frame[["A", "B"]].to_numpy()
    fit = result.fits["q"]
    for actual, p in ((fit.cumulative_numerator, q), (fit.cumulative_unbounded, g)):
        expected = np.cumprod(np.where(observed, p, 1 - p), axis=1)
        np.testing.assert_allclose(actual, expected, atol=1e-8)
    estimator = LTMLE(plans, n_folds=1, pseudo_learner=saturated, **options)
    with pytest.raises(CapabilityError):
        estimator.fit(frame, **roles)
    known = estimator.fit(frame, treatment_probabilities=g, **roles)
    assert known.psi("ey_regimen[q]") == pytest.approx(truth, abs=1e-8)


@pytest.mark.parametrize("first", [True, False])
def test_shift_ratio_beside_tilt(first):
    """A continuous policy contributes its whole ratio even next to a tilted draw."""
    frame = panel()
    dose = "B" if first else "A"
    frame[dose] += np.sin(1.17 * np.arange(len(frame)))
    frame["C"] = 1
    frame["D"] = (frame.index % 13 != 0).astype(int)
    frame.loc[frame.D == 0, "Y"] = np.nan
    shift = Shift(0.13, cap=None)
    half = drawn(lambda h: share_of(0.5, h), "half")
    plans = {
        k: DynamicRegimen(k, (rule, shift) if first else (shift, rule))
        for k, rule in (("mixed", Incremental(2.0)), ("single", half))
    }
    result = ParametricGFormula(plans, random_state=173, simultaneous=False).fit(
        frame,
        outcome="Y",
        treatment=["A", "B"],
        baseline=["W"],
        time_varying=[[], ["L"]],
        continuous_treatment=[dose],
        censoring=["C", "D"],
    )
    j = 0 if first else 1
    numerators = result.mechanism.policy_numerators
    ratio = numerators["mixed"][2 - j]
    assert not np.allclose(ratio, 1)
    np.testing.assert_allclose(ratio, numerators["single"][2 - j])
    fit = result.fits["mixed"]
    arm = frame["A" if first else "B"].to_numpy()
    p = result.mechanism.treatment_observed[j][:, 1]
    q = 2 * p / (1 + p)
    np.testing.assert_allclose(fit.cumulative_numerator[:, 1], np.where(arm, q, 1 - q) * ratio)


def test_tilt_only_overlap():
    """Both visits draw from tilted odds, with no separate policy in the plan."""
    frame = panel()
    plans = {"q": DynamicRegimen("q", (Incremental(2.0), Incremental(0.5)))}
    roles = {
        "outcome": "Y",
        "treatment": ["A", "B"],
        "baseline": ["W"],
        "time_varying": [[], ["L"]],
    }
    learner = GLM(interactions=8, tol=1e-13)
    options = {
        "random_state": 173,
        "simultaneous": False,
        "outcome_learner": learner,
        "treatment_learner": learner,
    }
    result = ParametricGFormula(plans, n_draws=12, covariate_learner=learner, **options).fit(
        frame, **roles
    )
    report = result.diagnostics.support().to_frame()
    # The counts give odds 1:2 at A and 1:2 or 2:1 at B. Double the first
    # odds and halve the second, giving 1:1 at A and 1:4 or 1:1 at B.
    g = np.column_stack([np.full(len(frame), 1 / 3), (1 + frame.L) / 3])
    q = np.column_stack([np.full(len(frame), 0.5), np.where(frame.L, 0.5, 0.2)])
    observed = frame[["A", "B"]].to_numpy()
    numerator = np.cumprod(np.where(observed, q, 1 - q), axis=1)
    denominator = np.cumprod(np.where(observed, g, 1 - g), axis=1)
    weights = numerator / denominator
    fit = result.fits["q"]
    np.testing.assert_allclose(fit.cumulative_numerator, numerator, atol=1e-8)
    np.testing.assert_allclose(fit.cumulative_unbounded, denominator, atol=1e-8)
    known = LTMLE(plans, n_folds=1, pseudo_learner=learner, **options).fit(
        frame, treatment_probabilities=g, **roles
    )
    reference = known.diagnostics.support().to_frame()
    for column, expected in (
        ("share_assigned_1", q.mean(axis=0)),
        ("max_weight", weights.max(axis=0)),
        ("effective_n", weights.sum(axis=0) ** 2 / (weights**2).sum(axis=0)),
    ):
        np.testing.assert_allclose(report[column], expected, atol=1e-8)
        np.testing.assert_allclose(report[column], reference[column], atol=1e-8)
    result.diagnostics.run_all()
    result.assess()


def test_tilt_contrast_uses_tilted_law():
    """The observed arm is not the policy at a tilted visit."""
    plans = {
        "q": DynamicRegimen("q", (Incremental(2.0), Incremental(0.5))),
        "reverse": DynamicRegimen("reverse", (Incremental(0.5), Incremental(2.0))),
        "other": DynamicRegimen("other", (drawn(lambda h: share_of(0.25, h), "quarter"),) * 2),
    }
    result = ParametricGFormula(
        plans, n_draws=12, random_state=173, simultaneous=False, treatment_learner=GLM()
    ).fit(panel(), outcome="Y", treatment=["A", "B"], baseline=["W"], time_varying=[[], ["L"]])
    result.diagnostics.support()
    record = result["ey_regimen[q]"]._record
    for chance, density in zip(record.chances, result.fits["q"].policy, strict=True):
        np.testing.assert_array_equal(chance, density)
    assert not record.identical(result["ey_regimen[reverse]"]._record)
    contrast = result["ate_regimen[other vs q]"]
    assert contrast.variance_source == "influence_curve"


def test_fixed_arm_before_tilt_counts_its_clusters():
    frame = panel()
    frame["group"] = frame.index // 30
    assert frame.groupby("group").A.max().sum() == 8
    plans = {
        "q": DynamicRegimen("q", (1, Incremental(0.5))),
        "fixed": DynamicRegimen("fixed", (0, 0)),
        "second": DynamicRegimen("second", (1, Incremental(2.0))),
    }
    result = ParametricGFormula(
        plans, n_draws=12, random_state=173, simultaneous=False, treatment_learner=GLM()
    ).fit(
        frame,
        outcome="Y",
        treatment=["A", "B"],
        baseline=["W"],
        time_varying=[[], ["L"]],
        id="group",
    )
    for name in ("ey_regimen[q]", "ate_regimen[fixed vs q]", "ate_regimen[second vs q]"):
        item = result[name]
        assert item.effective_clusters == 8
        assert item.sampled_clusters.count == 8
        assert item.sampled_clusters.group == "regimen"
        assert item.reference_df == 6
        assert item.inference == "few_cluster_estimand_plugin"
        assert item.support.label == "experimental"

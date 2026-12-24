"""Fixed public DR-TMLE witnesses for infeasible mechanism scores and a capped prime."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.dummy import DummyClassifier, DummyRegressor

import cleverly.estimators._missing_dispatch as missing
import cleverly.estimators.targeting as targeting
from cleverly.estimators import DRTMLE
from cleverly.estimators._treatment_failure import TargetingSafetyError


def _frame(sizes, counts, means):
    a = np.repeat([0.0, 1.0], sizes)
    y = np.full(len(a), np.nan)
    for arm, (count, mean) in enumerate(zip(counts, means, strict=True)):
        rows = np.flatnonzero(a == arm)[:count]
        y[rows] = (np.arange(count) % 4 < 4 * mean).astype(float)
    return pd.DataFrame({"W": 0.0, "A": a, "D": np.isfinite(y).astype(float), "Y": y})


def _constant(value):
    return DummyRegressor(strategy="constant", constant=value)


def _fit(frame, *, declared=False, guard=("Q", "g"), fixed=False, **settings):
    estimator = DRTMLE(
        cross_fit=False,
        targeting_scheme="pooled",
        target_weights=False,
        tol=1e-10,
        simultaneous=False,
        n_jobs=1,
        random_state=0,
        estimands=("ey0", "ey1"),
        guard=guard,
        g_bounds=(0.25, 0.75),
        nuisance_bound=0.25,
        outcome_learner=_constant(0.5),
        treatment_learner=DummyClassifier(strategy="uniform"),
        missingness_learner=DummyClassifier(strategy="uniform"),
        reduced_outcome_learner=_constant(0.125) if fixed else DummyRegressor(),
        reduced_mechanism_residual_learner=_constant(0.125) if fixed else DummyRegressor(),
        reduced_treatment_learner=DummyClassifier(strategy="prior"),
        **settings,
    )
    return estimator.fit(
        frame,
        outcome="Y",
        treatment="A",
        covariates=["W"],
        delta="D" if frame.Y.isna().any() else None,
        treatment_probabilities=np.full(len(frame), 0.5) if declared else None,
    ).single()


@pytest.fixture
def calls(monkeypatch):
    """Observe the real solves before any restatement, including the one that raises."""
    events = []

    def watch(owner, name):
        original = getattr(owner, name)

        def record(*args, **kwargs):
            index = len(events)
            events.append((name, args, kwargs))
            result = original(*args, **kwargs)
            events[index] = (name, args, kwargs, result)
            return result

        monkeypatch.setattr(owner, name, record)

    watch(DRTMLE, "_fit_reduced")
    watch(targeting, "solve_submodel")
    watch(missing, "solve_missing_step")
    return events


@pytest.mark.parametrize(
    "component,sizes,counts,means,upper_score",
    [
        ("composite", (512, 512), (32, 32), (0.75, 0.75), -1 / 32),
        ("observation", (512, 512), (64, 64), (0.75, 0.75), -1 / 16),
        ("treatment", (896, 128), (448, 64), (0.5, 0.75), -1 / 16),
    ],
)
def test_no_root_stops_at_first_infeasible_score(
    calls, component, sizes, counts, means, upper_score
):
    frame = _frame(sizes, counts, means)
    composite = component == "composite"
    treatment = component == "treatment"
    with pytest.raises(TargetingSafetyError) as caught:
        _fit(frame, declared=not composite)
    record = caught.value.record
    detail = record.detail
    assert record.component == component
    assert record.equation == ("(9)" if composite else component)
    assert record.stage == "solve" and record.reason == detail["solver_failure"]
    assert detail["route"] == ("composite" if composite else "randomized_missing")
    assert detail["step"] == "outer:1" and detail["stratum"] is None
    assert detail["arm"] == int(treatment)
    assert [name for name, *_ in calls] == ["_fit_reduced", "solve_submodel"] + [
        "solve_missing_step"
    ] * (3 if treatment else 1)
    outcome = calls[1][3]
    assert outcome.converged and outcome.failure is None
    for arm, mean in enumerate(means):
        assert_allclose(outcome.targeted.arms[arm], mean, atol=1e-8, rtol=0)

    a, d = frame.A.to_numpy(), frame.D.to_numpy()
    if treatment:
        # The observation score vanishes at entry, in both arms.
        for arm, (_, args, settings, fit) in enumerate(calls[2:4]):
            assert settings["component"] == "observation" and settings["indicator"] == arm
            assert_array_equal(args[0], d)
            assert_array_equal(args[3], float(arm))
            assert_array_equal(args[4], a == arm)
            assert fit.converged and fit.failure is None
            assert_allclose(fit.propensity, 0.5)
    _, (z, source, incoming, h, weights), options = calls[-1]
    assert_array_equal(source, 0.25 if composite else 0.5)
    assert_array_equal(incoming, source)
    assert_array_equal(z, (a == 0) * d if composite else a if treatment else d)
    assert_array_equal(weights, (a == 0) if component == "observation" else 1.0)
    expected = [0.0, 0.5] if treatment else [1.0]
    assert_allclose(h, np.tile(expected, (len(a), 1)), rtol=0, atol=1e-14)
    floor = options["bounds"][0]
    assert floor == (0.0625 if composite else 0.25)
    # Nonnegative column, hence replacing every allowed prediction by its floor
    # gives an upper bound for the full-sample score at every coefficient.
    assert np.mean(weights * h[:, -1] * (z - floor)) == pytest.approx(upper_score)


def test_g_only_capped_prime_cannot_be_replaced_by_a_later_success(calls):
    frame = _frame((32, 32), (32, 32), (0.5, 0.75))
    with pytest.raises(TargetingSafetyError) as caught:
        _fit(frame, guard=("g",), max_iter=1, step_bound=0.35, step_search=True)
    record = caught.value.record
    assert (record.component, record.equation, record.stage) == ("outcome", "(8)", "solve")
    assert record.reason == "max_iter_reached"
    assert record.detail["route"] == "complete_g" and record.detail["step"] == "prime"
    assert [name for name, *_ in calls] == ["_fit_reduced", "solve_submodel"]
    reduced = calls[0][3][0]
    assert_array_equal(reduced.gr1, 0.5)
    assert_array_equal(reduced.gr2, 0.0)
    _, (y, initial, design, weights, observed, spec), _, first = calls[1]
    assert_array_equal(initial.observed, 0.5)
    assert_array_equal(design.observed, 2 * np.column_stack([frame.A == 0, frame.A == 1]))
    assert not first.converged and first.failure == record.reason
    assert_allclose(first.targeted.arms[1], 1 / (1 + np.exp(-0.7)), rtol=1e-8)
    # Only after the public fit has aborted, try the forbidden continuation in isolation.
    second = targeting.solve_submodel(
        y, first.targeted, design, weights, observed, spec, warn=False
    )
    assert second.converged and second.failure is None
    assert_allclose(second.targeted.arms[1], 0.75, atol=1e-9, rtol=0)

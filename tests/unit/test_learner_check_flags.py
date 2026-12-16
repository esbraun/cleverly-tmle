"""Learner checks report a confident fail or nothing, and the default swaps fit their route.

Two contracts of ``result.diagnostics.learners()``:

- ``LearnerCheck.flagged`` is ``True`` after a check's flag rule fires and ``None`` otherwise,
  never ``False`` (decision 2026-12-02: no check prints that a learner is adequate), and the
  summary's flag column prints a flag or nothing.
- On the classifier policy-ratio route the default parametric swap uses a penalized logistic
  treatment classifier: the unpenalized ``GLM`` is at separation wherever the policy's step
  columns split the stacked observed and policy rows, so every one of its refits failed.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly import ATE, CausalStudy, ModifiedTreatmentPolicy, PointTreatment
from cleverly.interventions import Shift
from cleverly.learners import GLM
from cleverly.validation import _learner_assessment
from cleverly.validation._learner_assessment import _default_alternatives


def _expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _ate_fit() -> object:
    rng = np.random.default_rng(4)
    n = 800
    w = rng.standard_normal((n, 2))
    a = (rng.uniform(size=n) < _expit(0.4 * w[:, 0])).astype(int)
    y = (rng.uniform(size=n) < _expit(-0.2 + 0.5 * a + 0.5 * w[:, 1])).astype(float)
    frame = pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})
    study = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=["W1", "W2"])
    )
    learner = LogisticRegression(max_iter=1000)
    return study.estimate(ATE(), outcome_learner=learner, treatment_learner=learner, random_state=1)


def _shift_fit() -> object:
    # A logistic-linear outcome and a Gaussian dose: logistic regressions are correctly
    # specified for the outcome and for the classifier route's density ratio.
    rng = np.random.default_rng(21)
    n = 500
    w1, w2 = rng.standard_normal(n), rng.standard_normal(n)
    a = 0.5 * w1 - 0.3 * w2 + rng.standard_normal(n)
    y = (rng.uniform(size=n) < _expit(-0.2 + 0.4 * a + 0.5 * w1 - 0.4 * w2)).astype(float)
    frame = pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Y": y})
    design = PointTreatment(
        outcome="Y", treatment="A", adjustment=["W1", "W2"], treatment_kind="continuous"
    )
    learner = LogisticRegression(C=1e6, max_iter=2000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CausalStudy(frame, design=design).estimate(
            ModifiedTreatmentPolicy([Shift(0.5, cap=None)]),
            outcome_learner=learner,
            treatment_learner=learner,
            random_state=2,
        )


@pytest.fixture(scope="module")
def ate_fit() -> object:
    return _ate_fit()


@pytest.fixture(scope="module")
def shift_fit() -> object:
    return _shift_fit()


def test_no_default_check_reports_false(ate_fit: object, shift_fit: object) -> None:
    for fit in (ate_fit, shift_fit):
        report = fit.diagnostics.learners(alternatives={"glm": GLM()}, random_state=0)
        names = {check.name for check in report.checks}
        # The flag-rule checks that used to read False on an unflagged fit.
        assert {"calibration"} <= names
        assert names & {"history", "ratio_balance"}
        for check in report.checks:
            assert check.flagged in (True, None), (check.name, check.flagged)
        assert not any(check.flagged for check in report.checks)


def test_summary_flag_column_prints_a_flag_or_nothing(ate_fit: object) -> None:
    report = ate_fit.diagnostics.learners(checks=("calibration", "history"), random_state=0)
    lines = str(report.summary()).splitlines()
    start = next(
        i for i, line in enumerate(lines) if line.startswith("check ") and "flagged" in line
    )
    rows = [line.split() for line in lines[start + 2 : start + 4]]
    assert [row[0] for row in rows] == ["calibration", "history"]
    for row in rows:
        # check, status, refits: the flag column is empty when nothing is flagged.
        assert row[-2:] == ["ran", "0"] and "no" not in row, row


def test_the_classifier_route_takes_a_penalized_treatment_classifier(shift_fit: object) -> None:
    route = shift_fit.config.ratio_route
    assert str(route.route) == "classifier"
    chosen = _default_alternatives(shift_fit.estimator, "classifier")
    assert set(chosen) == {"default library", "GLM"}
    parametric = chosen["GLM"]
    assert isinstance(parametric["outcome"], GLM)
    assert isinstance(parametric["treatment"], LogisticRegression)
    swaps = shift_fit.diagnostics.learners(
        checks=("swaps",), alternatives={"GLM": parametric}, random_state=0
    )["swaps"]
    assert "every refit failed" not in swaps.reading, swaps.reading


def test_the_default_swaps_read_the_fit_route(
    shift_fit: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    # learners() with no alternatives= must pass the fit's route to the default set. The default
    # library swap is dropped here only to keep the test fast; the GLM set is the real default.
    routes: list[str | None] = []

    def parametric_only(estimator: object, route: str | None = None) -> dict:
        routes.append(route)
        return {"GLM": _default_alternatives(estimator, route)["GLM"]}

    monkeypatch.setattr(_learner_assessment, "_default_alternatives", parametric_only)
    swaps = shift_fit.diagnostics.learners(checks=("swaps",), random_state=0)["swaps"]
    # The plan prices the same default set before the checks run, so it is read twice.
    assert routes and set(routes) == {"classifier"}
    assert "every refit failed" not in swaps.reading, swaps.reading


def test_the_unpenalized_glm_still_fails_there(shift_fit: object) -> None:
    # Mutation control: the plain GLM set the default used to swap in cannot fit this route, so
    # the default swap reads "every refit failed" whenever it ignores the route.
    swaps = shift_fit.diagnostics.learners(
        checks=("swaps",), alternatives={"GLM": GLM()}, random_state=0
    )["swaps"]
    assert "every refit failed" in swaps.reading, swaps.reading


def test_other_routes_keep_the_glm_swap(ate_fit: object) -> None:
    chosen = _default_alternatives(ate_fit.estimator, None)
    assert isinstance(chosen["GLM"], GLM)

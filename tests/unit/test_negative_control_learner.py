"""A continuous negative control on a point fit whose outcome learner only classifies (X172-F1).

A classifier cannot regress the control: scikit-learn's raise on float labels, and a gradient
boosting classifier that accepts them fits one class per distinct value, so its refit would read a
training label as the control's mean. The request is refused before any refit unless
``negative_control_learner=`` declares a regression learner, which then fits the control.
"""

from __future__ import annotations

import warnings
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.exceptions import CapabilityError
from cleverly.validation import planned_refits, refute
from cleverly.validation.refute import refute_refusal

N = 2000
NCO = ("negative_control_outcome",)


class _FloatClasses(ClassifierMixin, BaseEstimator):
    """A classifier that, like CatBoost's, accepts float labels and treats each as a class."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        self.classes_ = np.unique(y)
        self.mean_ = float(np.mean(y))
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        proba = np.zeros((len(X), len(self.classes_)))
        proba[:, -1] = 1.0
        return proba

    def predict(self, X: Any) -> np.ndarray:
        return np.full(len(X), self.classes_[-1])


class _Spy(LinearRegression):
    """A regression learner that records what each fit sees."""

    targets: ClassVar[list[np.ndarray]] = []

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        type(self).targets.append(np.asarray(y, dtype=float).copy())
        return super().fit(X, y, sample_weight=sample_weight)


class _CountingClassifier(LogisticRegression):
    fits = 0

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        type(self).fits += 1
        return super().fit(X, y, sample_weight=sample_weight)


class _CountingTreatment(LogisticRegression):
    fits = 0

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        type(self).fits += 1
        return super().fit(X, y, sample_weight=sample_weight)


@pytest.fixture(scope="module")
def law() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """A binary-outcome point law; ``U`` is unmeasured and drives the treatment."""
    rng = np.random.default_rng(4)
    w = rng.normal(size=(N, 3))
    u = rng.normal(size=N)
    a = rng.binomial(1, 1.0 / (1.0 + np.exp(-(0.4 * w[:, 0] + u))))
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(0.5 * a + w[:, 0]))))
    frame = pd.DataFrame(w, columns=["W1", "W2", "W3"]).assign(A=a, Y=y.astype(float))
    return frame, w, u


def _fit(frame: pd.DataFrame, learner: Any, *, cross_fit: bool, treatment: Any = None) -> Any:
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CausalStudy(frame, design=design).estimate(
            ATE(),
            outcome_learner=learner,
            treatment_learner=treatment if treatment is not None else LogisticRegression(),
            cross_fit=cross_fit,
            random_state=1,
        )


def _control(w: np.ndarray, u: np.ndarray, *, hidden: float) -> np.ndarray:
    noise = np.random.default_rng(11).normal(size=len(u))
    return 0.5 * w[:, 1] + hidden * u + noise


def _run(result: Any, control: np.ndarray, **request: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = refute(
            result, tests=NCO, negative_control_outcome=control, random_state=0, **request
        )
    return report["negative_control_outcome"]


@pytest.mark.parametrize("cross_fit", [False, True])
@pytest.mark.parametrize(
    "learner",
    [_CountingClassifier(), HistGradientBoostingClassifier(max_iter=20), _FloatClasses()],
    ids=["logistic", "hist_gradient_boosting", "float_classes"],
)
def test_a_classifier_fit_refuses_a_continuous_control_before_any_refit(
    law: tuple[pd.DataFrame, np.ndarray, np.ndarray], learner: Any, cross_fit: bool
) -> None:
    frame, w, u = law
    result = _fit(frame, learner, cross_fit=cross_fit)
    control = _control(w, u, hidden=0.0)
    refusal = refute_refusal(result, estimand="ate", tests=NCO, negative_control_outcome=control)
    assert refusal is not None
    assert "negative_control_learner=" in refusal.message()
    _CountingClassifier.fits = 0
    with pytest.raises(CapabilityError) as caught:
        refute(result, tests=NCO, negative_control_outcome=control, random_state=0)
    assert caught.value.refusal.message() == refusal.message()
    assert _CountingClassifier.fits == 0
    with pytest.raises(CapabilityError) as planned:
        planned_refits(result, tests=NCO, negative_control_outcome=control, random_state=0)
    assert planned.value.refusal.message() == refusal.message()
    # The capability row agrees with the call once the learner is declared.
    assert (
        refute_refusal(
            result,
            estimand="ate",
            tests=NCO,
            negative_control_outcome=control,
            negative_control_learner=LinearRegression(),
        )
        is None
    )
    assert np.isfinite(_run(result, control, negative_control_learner=LinearRegression()).statistic)


@pytest.mark.parametrize("cross_fit", [False, True])
def test_the_declared_learner_fits_the_control_and_the_classifier_does_not(
    law: tuple[pd.DataFrame, np.ndarray, np.ndarray], cross_fit: bool
) -> None:
    frame, w, u = law
    result = _fit(frame, _CountingClassifier(), cross_fit=cross_fit, treatment=_CountingTreatment())
    control = _control(w, u, hidden=0.0)
    _Spy.targets = []
    _CountingClassifier.fits = 0
    _CountingTreatment.fits = 0
    test = _run(result, control, negative_control_learner=_Spy())
    assert _CountingClassifier.fits == 0
    folds = 1 if not cross_fit else int(result.estimator.n_folds)
    assert len(_Spy.targets) == folds
    seen = np.concatenate(_Spy.targets)
    assert seen.size == N * (1 if not cross_fit else folds - 1)
    if not cross_fit:
        # The fit regresses the control on its own bounded scale: an increasing affine image.
        slope, intercept = np.polyfit(control, _Spy.targets[0], 1)
        assert slope > 0.0
        np.testing.assert_allclose(_Spy.targets[0], slope * control + intercept, atol=1e-10)
    assert "declared control learner" in test.detail
    plan = planned_refits(
        result,
        tests=NCO,
        negative_control_outcome=control,
        negative_control_learner=_Spy(),
        random_state=0,
    )
    (row,) = plan.tests
    realized = len(_Spy.targets) + _CountingTreatment.fits + row.preparation
    assert row.min_fits <= realized <= row.candidate_fits


def test_the_control_learner_detects_a_confounded_control(
    law: tuple[pd.DataFrame, np.ndarray, np.ndarray],
) -> None:
    frame, w, u = law
    result = _fit(frame, LogisticRegression(), cross_fit=False)
    learner = LinearRegression()
    confounded = _run(result, _control(w, u, hidden=1.0), negative_control_learner=learner)
    valid = _run(result, _control(w, u, hidden=0.0), negative_control_learner=learner)
    assert abs(confounded.statistic) > 4.0
    assert abs(valid.statistic) < 3.0


def test_an_unused_control_learner_warns(
    law: tuple[pd.DataFrame, np.ndarray, np.ndarray],
) -> None:
    frame, w, u = law
    binary = (_control(w, u, hidden=0.0) > 0).astype(float)
    classifier_fit = _fit(frame, LogisticRegression(), cross_fit=False)
    with pytest.warns(UserWarning, match="negative_control_learner is ignored"):
        refute(
            classifier_fit,
            tests=NCO,
            negative_control_outcome=binary,
            negative_control_learner=LinearRegression(),
            random_state=0,
        )
    regression_fit = _fit(frame, LinearRegression(), cross_fit=False)
    with pytest.warns(UserWarning, match="negative_control_learner is ignored"):
        refute(
            regression_fit,
            tests=NCO,
            negative_control_outcome=_control(w, u, hidden=0.0),
            negative_control_learner=LinearRegression(),
            random_state=0,
        )


def test_catboost_classifier_refuses_a_continuous_control(
    law: tuple[pd.DataFrame, np.ndarray, np.ndarray],
) -> None:
    """CatBoost's classifier fits a float target as one class per value, so it refuses too."""
    catboost = pytest.importorskip("catboost")
    frame, w, u = law
    learner = catboost.CatBoostClassifier(
        iterations=10, verbose=0, random_seed=0, allow_writing_files=False
    )
    result = _fit(frame, learner, cross_fit=False)
    refusal = refute_refusal(
        result, estimand="ate", tests=NCO, negative_control_outcome=_control(w, u, hidden=0.0)
    )
    assert refusal is not None
    assert "negative_control_learner=" in refusal.message()


def test_a_classifier_as_the_control_learner_refuses(
    law: tuple[pd.DataFrame, np.ndarray, np.ndarray],
) -> None:
    frame, w, u = law
    result = _fit(frame, LogisticRegression(), cross_fit=False)
    control = _control(w, u, hidden=0.0)
    request: dict[str, Any] = {
        "tests": ("placebo", "negative_control_outcome"),
        "negative_control_outcome": control,
        "negative_control_learner": LogisticRegression(),
    }
    refusal = refute_refusal(result, estimand="ate", **request)
    assert refusal is not None
    assert "must regress the control" in refusal.message()
    _CountingClassifier.fits = 0
    with pytest.raises(CapabilityError) as caught:
        refute(result, random_state=0, **request)
    assert caught.value.refusal.message() == refusal.message()
    assert not result.diagnostics._capability_for_arguments("refute", request).available

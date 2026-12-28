"""Any scikit-learn-compatible nuisance learner works, not only scikit-learn's own classes.

A learner that implements the estimator protocol (``fit``, ``predict`` or ``predict_proba``,
``get_params`` and ``set_params``) without deriving from :class:`sklearn.base.BaseEstimator`
has no ``__sklearn_tags__``, so :func:`sklearn.base.is_classifier` raises on it. Every site
that asks whether a learner is a classifier reads :func:`cleverly.learners._fitting.estimator_type`
instead (Eric, 2026-11-30: "we should accept any sk learn compatible nuisance").
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import is_classifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators import DRTMLE, TMLE, AdaptiveIPTW
from cleverly.exceptions import CapabilityError
from cleverly.interventions import LearnedRule
from cleverly.learners import GLM, SuperLearner
from cleverly.learners._fitting import estimator_type

pytestmark = pytest.mark.xdist_group("duck_typed_learners")


class _Protocol:
    """``get_params`` and ``set_params`` by hand, with no scikit-learn base class."""

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        names = inspect.signature(type(self).__init__).parameters
        return {name: getattr(self, name) for name in names if name != "self"}

    def set_params(self, **params: Any) -> _Protocol:
        for key, value in params.items():
            setattr(self, key, value)
        return self


class DuckRegressor(_Protocol):
    def __init__(self, fit_intercept: bool = True) -> None:
        self.fit_intercept = fit_intercept

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> DuckRegressor:
        self.model_ = LinearRegression(fit_intercept=self.fit_intercept).fit(
            X, y, sample_weight=sample_weight
        )
        return self

    def predict(self, X: Any) -> Any:
        return self.model_.predict(X)


class DuckClassifier(_Protocol):
    def __init__(self, C: float = 1.0) -> None:
        self.C = C

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> DuckClassifier:
        self.model_ = LogisticRegression(C=self.C).fit(X, y, sample_weight=sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> Any:
        return self.model_.predict_proba(X)

    def predict(self, X: Any) -> Any:
        return self.model_.predict(X)


def _frame(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    w = rng.normal(size=(n, 2))
    a = rng.binomial(1, 1 / (1 + np.exp(-w[:, 0])))
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.5 * a + w[:, 1]))))
    return pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})


def _fit(estimator: Any) -> Any:
    return estimator.fit(_frame(), outcome="Y", treatment="A", covariates=["W1", "W2"]).single()


def _assert_same_estimates(duck: Any, plain: Any) -> None:
    """Every estimate of ``duck`` equals the fit on the scikit-learn learners it wraps."""
    assert duck.estimates
    assert set(duck.estimates) == set(plain.estimates)
    for name, estimate in duck.estimates.items():
        assert estimate.psi == pytest.approx(plain.estimates[name].psi, abs=1e-6), name


def test_sklearn_cannot_read_the_duck_learners_and_cleverly_can() -> None:
    """The witness: without the helper, the classifier check raises on these learners."""
    with pytest.raises(AttributeError):
        is_classifier(DuckClassifier())
    assert estimator_type(DuckClassifier()) == "classifier"
    assert estimator_type(DuckRegressor()) == "regressor"
    assert estimator_type(LogisticRegression()) == "classifier"
    assert estimator_type(LinearRegression()) == "regressor"


def test_a_learner_of_either_task_reads_neither() -> None:
    """``GLM`` and ``SuperLearner`` have ``predict_proba`` and serve either task."""
    assert estimator_type(GLM()) is None
    assert estimator_type(SuperLearner()) is None


@pytest.mark.parametrize("cross_fit", [True, False])
@pytest.mark.parametrize("outcome", [DuckRegressor, DuckClassifier])
def test_tmle_fits_with_duck_learners(cross_fit: bool, outcome: type) -> None:
    duck = _fit(
        TMLE(
            outcome_learner=outcome(),
            treatment_learner=DuckClassifier(),
            cross_fit=cross_fit,
            random_state=1,
        )
    )
    reference = LinearRegression() if outcome is DuckRegressor else LogisticRegression()
    plain = _fit(
        TMLE(
            outcome_learner=reference,
            treatment_learner=LogisticRegression(),
            cross_fit=cross_fit,
            random_state=1,
        )
    )
    assert duck.estimates["ate"].psi == pytest.approx(plain.estimates["ate"].psi, abs=1e-6)


def test_a_screened_duck_treatment_learner_fits() -> None:
    """Screening puts the learner behind a mask in a pipeline, which reads its fitted state."""
    duck = _fit(
        TMLE(
            outcome_learner=DuckRegressor(),
            treatment_learner=DuckClassifier(),
            screen_treatment=True,
            random_state=1,
        )
    )
    plain = _fit(
        TMLE(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            screen_treatment=True,
            random_state=1,
        )
    )
    assert duck.estimates["ate"].psi == pytest.approx(plain.estimates["ate"].psi, abs=1e-6)


def test_a_super_learner_of_duck_learners_fits() -> None:
    library = SuperLearner(library=[DuckClassifier(), DuckClassifier(C=0.1)])
    result = _fit(
        TMLE(
            outcome_learner=library,
            treatment_learner=SuperLearner(library=[DuckClassifier()]),
            random_state=1,
        )
    )
    assert np.isfinite(result.estimates["ate"].psi)


def test_a_learned_rule_reads_a_duck_rule_learner() -> None:
    duck = _fit(
        TMLE(
            outcome_learner=DuckClassifier(),
            treatment_learner=DuckClassifier(),
            learned_rule=LearnedRule(loss="blip", learner=DuckRegressor()),
            random_state=1,
        )
    )
    plain = _fit(
        TMLE(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            learned_rule=LearnedRule(loss="blip", learner=LinearRegression()),
            random_state=1,
        )
    )
    _assert_same_estimates(duck, plain)
    with pytest.raises(CapabilityError, match="DuckClassifier is a classifier"):
        LearnedRule(loss="blip", learner=DuckClassifier())


def test_adaptive_iptw_fits_with_duck_learners() -> None:
    duck = _fit(
        AdaptiveIPTW(
            outcome_learner=DuckRegressor(), treatment_learner=DuckClassifier(), random_state=1
        )
    )
    plain = _fit(
        AdaptiveIPTW(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            random_state=1,
        )
    )
    _assert_same_estimates(duck, plain)


def test_drtmle_reads_a_duck_classifier_as_a_classifier() -> None:
    """The reduced regression refuses a classifier, duck-typed or not."""
    with pytest.raises(CapabilityError, match="is a classifier"):
        _fit(
            DRTMLE(
                outcome_learner=DuckClassifier(),
                treatment_learner=DuckClassifier(),
                estimands=["ate"],
                random_state=1,
            )
        )
    result = _fit(
        DRTMLE(
            outcome_learner=DuckClassifier(),
            treatment_learner=DuckClassifier(),
            reduced_outcome_learner=DuckRegressor(),
            reduced_mechanism_residual_learner=DuckRegressor(),
            estimands=["ate"],
            random_state=1,
        )
    )
    assert np.isfinite(result.estimates["ate"].psi)

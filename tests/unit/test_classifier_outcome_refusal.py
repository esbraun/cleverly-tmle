"""A classifier as the outcome regression of a non-binary outcome (X156-F6).

A classifier fitted on an outcome with few distinct values learns one class per value, and the
regression read its ``predict``, a class label, as the conditional mean without a word.  The
point, dose-response, mediation and adaptive TMLE engines now refuse it before any learner and in
``planned_fits`` (adaptive TMLE's tests are in ``test_atmle_refusals.py``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from cleverly import ATE, CausalStudy, PointTreatment, SuperLearner
from cleverly.data.mediation_data import MediationData
from cleverly.datasets import make_binary_outcome
from cleverly.dose_response import DoseResponse
from cleverly.estimators import TMLE
from cleverly.estimators.dose_response import DoseResponseTMLE
from cleverly.estimators.mediation import MediationTMLE
from cleverly.exceptions import CapabilityError
from cleverly.learners import GLM
from cleverly.learners._fitting import refuse_classifier_outcome

FITS: list[str] = []


class _CountingClassifier(LogisticRegression):
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        FITS.append(type(self).__name__)
        return super().fit(X, y, sample_weight=sample_weight)


class _ProtocolClassifier:
    """A learner outside scikit-learn's class tree, read through ``_estimator_type``."""

    _estimator_type = "classifier"

    def fit(self, X: Any, y: Any) -> Any:
        return self

    def predict(self, X: Any) -> Any:
        return np.zeros(len(X))

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {}

    def set_params(self, **params: Any) -> Any:
        return self


@pytest.fixture(autouse=True)
def _reset_fits() -> None:
    FITS.clear()


def _effect(*, rescale: bool) -> Any:
    frame, _ = make_binary_outcome(n=400, seed=0)
    if rescale:
        # Two outcome values, 0.3 and 0.7: the few-valued continuous outcome a classifier
        # fits as two classes without complaint.
        frame = frame.assign(Y=0.3 + 0.4 * frame["Y"])
    covariates = tuple(column for column in frame.columns if column not in {"Y", "A"})
    return CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=covariates)
    ).identify(ATE(reference=0))


def test_a_classifier_outcome_learner_refuses_before_any_learner() -> None:
    effect = _effect(rescale=True)
    with pytest.raises(CapabilityError, match="is a classifier, but the outcome family is"):
        effect.planned_fits("tmle", q_bounds=(0.3, 0.7), outcome_learner=_CountingClassifier())
    with pytest.raises(CapabilityError, match="Pass a regressor as outcome_learner="):
        effect.estimate(
            q_bounds=(0.3, 0.7),
            outcome_learner=_CountingClassifier(),
            treatment_learner=_CountingClassifier(),
        )
    assert FITS == []


def test_a_regressor_on_the_same_outcome_fits() -> None:
    result = _effect(rescale=True).estimate(
        q_bounds=(0.3, 0.7),
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
    )
    assert np.isfinite(result.psi("ate"))


def test_a_classifier_on_a_binary_outcome_still_fits() -> None:
    # The witness: the same classifier is the right learner for a binary outcome.
    result = _effect(rescale=False).estimate(
        outcome_learner=LogisticRegression(), treatment_learner=LogisticRegression()
    )
    assert np.isfinite(result.psi("ate"))


def test_a_binary_outcome_declared_gaussian_refuses_and_names_the_family() -> None:
    # A 0/1 outcome declared gaussian is regressed; a classifier's predict() is its label.
    frame, _ = make_binary_outcome(n=200, seed=0)
    covariates = [column for column in frame.columns if column not in {"Y", "A"}]
    with pytest.raises(CapabilityError, match="outcome family is 'gaussian'") as caught:
        TMLE(
            outcome_learner=_CountingClassifier(),
            treatment_learner=_CountingClassifier(),
            family="gaussian",
            q_bounds=(0.0, 1.0),
        ).fit(frame, outcome="Y", treatment="A", covariates=covariates)
    assert "declare its family as 'binomial'" in str(caught.value.refusal.alternative)
    assert FITS == []


@pytest.mark.parametrize(
    "learner",
    [
        pytest.param(SuperLearner([LinearRegression()], task="classification"), id="task"),
        pytest.param(_ProtocolClassifier(), id="estimator_type"),
    ],
)
def test_each_way_a_learner_declares_classification_refuses(learner: Any) -> None:
    with pytest.raises(CapabilityError, match="is a classifier"):
        refuse_classifier_outcome(learner, "gaussian")


def test_an_ensemble_of_classifiers_alone_refuses_and_one_regressor_lets_it_fit() -> None:
    classifiers = SuperLearner([LogisticRegression(), ("tree", DecisionTreeClassifier())])
    with pytest.raises(CapabilityError, match="holds only classifiers") as caught:
        refuse_classifier_outcome(classifiers, "gaussian", slot="pseudo_learner")
    assert "task='regression'" in str(caught.value.refusal.alternative)
    refuse_classifier_outcome(SuperLearner([LogisticRegression(), LinearRegression()]), "gaussian")
    refuse_classifier_outcome(classifiers, "binomial")


@pytest.mark.parametrize(
    "learner",
    [
        pytest.param(SuperLearner([LinearRegression(), DecisionTreeRegressor()]), id="super"),
        pytest.param(GLM(), id="glm"),
    ],
)
def test_a_learner_that_serves_either_task_fits_a_non_binary_outcome(learner: Any) -> None:
    result = _effect(rescale=True).estimate(
        q_bounds=(0.3, 0.7), outcome_learner=learner, treatment_learner=LogisticRegression()
    )
    assert np.isfinite(result.psi("ate"))


def test_the_dose_response_curve_refuses_before_any_learner() -> None:
    rng = np.random.default_rng(0)
    w = rng.normal(size=300)
    a = rng.normal(2.5 + 0.6 * w, 1.2)
    frame = pd.DataFrame({"Y": 0.3 + 0.4 * rng.binomial(1, 0.5, size=300), "A": a, "W": w})
    curve = DoseResponse(doses=(1.0, 2.5, 4.0), bandwidths=(1.0,), support=(0.5, 4.5))
    engine = DoseResponseTMLE(
        curve,
        outcome_learner=_CountingClassifier(),
        treatment_learner=_CountingClassifier(),
        q_bounds=(0.3, 0.7),
        n_folds=3,
        random_state=0,
    )
    with pytest.raises(CapabilityError, match="is a classifier"):
        engine._planned_fits(frame, outcome="Y", treatment="A", covariates=["W"])
    with pytest.raises(CapabilityError, match="is a classifier"):
        engine.fit(frame, outcome="Y", treatment="A", covariates=["W"])
    assert FITS == []


def test_mediation_refuses_before_any_learner() -> None:
    from tests.unit import _capability_sweep_support as sweep

    frame = sweep._mediation_frame(continuous=True)
    learners = {
        **sweep._mediation_learners(),
        "outcome_learner": _CountingClassifier(),
        "treatment_learner": _CountingClassifier(),
    }
    data = MediationData.from_design(
        frame, outcome="Y", treatment="A", covariates=["W"], mediators=["M1", "M2"], confounder="Z"
    )
    with pytest.raises(CapabilityError, match="is a classifier"):
        MediationTMLE(
            functional="interventional", n_folds=2, random_state=0, q_bounds=(-3.0, 3.0), **learners
        ).fit(data)
    assert FITS == []

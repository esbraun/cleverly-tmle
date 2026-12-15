"""A classifier as the regression of a non-binary longitudinal outcome is refused (X163-F8).

The last node regresses the outcome with ``outcome_learner``.  On a continuous or count outcome
that is a conditional mean; a classifier's ``predict`` returns a class label.  scikit-learn's
classifiers failed inside scikit-learn on the scaled outcome, and a classifier that takes float
labels fitted a step function silently.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from cleverly.datasets import make_longitudinal
from cleverly.exceptions import CapabilityError
from cleverly.learners import SuperLearner
from cleverly.longitudinal import LTMLE, SDR, ParametricGFormula, SequentialGComputation

SPEC = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "censoring": ["C1", "C2"],
    "baseline": ["W1", "W2"],
    "time_varying": [[], ["L2"]],
}
PLANS = {"always": 1, "never": 0}


class FloatLabelClassifier(ClassifierMixin, BaseEstimator):
    """A classifier that, like CatBoost's, accepts float labels and predicts one of them."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> FloatLabelClassifier:
        self.classes_ = np.unique(np.asarray(y, dtype=float))
        self.mode_ = self.classes_[0]
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.full(len(X), self.mode_)

    def predict_proba(self, X: Any) -> np.ndarray:
        out = np.zeros((len(X), len(self.classes_)))
        out[:, 0] = 1.0
        return out


@pytest.fixture(scope="module")
def counts() -> pd.DataFrame:
    frame, _ = make_longitudinal(n=600, seed=2)
    rng = np.random.default_rng(0)
    frame["Y"] = np.where(
        frame["C2"] == 1, rng.integers(0, 3, len(frame)) + frame["A2"].fillna(0), np.nan
    )
    return frame


def _fit(cls: Any, frame: pd.DataFrame, outcome_learner: Any, **options: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(
            PLANS,
            reference="never",
            q_bounds=(0.0, 3.0),
            outcome_learner=outcome_learner,
            treatment_learner=LogisticRegression(max_iter=1000),
            censoring_learner=LogisticRegression(max_iter=1000),
            **options,
        ).fit(frame, **SPEC)


@pytest.mark.parametrize(
    "learner",
    [
        FloatLabelClassifier(),
        LogisticRegression(max_iter=1000),
        SuperLearner([DecisionTreeClassifier(), LogisticRegression()]),
        SuperLearner([LinearRegression()], task="classification"),
    ],
    ids=["float-labels", "sklearn", "ensemble-of-classifiers", "declared-classification"],
)
@pytest.mark.parametrize("cls", [LTMLE, SDR, SequentialGComputation])
def test_a_classifier_outcome_learner_is_refused(
    counts: pd.DataFrame, cls: Any, learner: Any
) -> None:
    with pytest.raises(CapabilityError, match="outcome family is 'gaussian'"):
        _fit(cls, counts, learner, pseudo_learner=LinearRegression())


def test_the_g_formula_refuses_it_too(counts: pd.DataFrame) -> None:
    with (
        pytest.raises(CapabilityError, match="outcome family is 'gaussian'"),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        ParametricGFormula(
            PLANS,
            reference="never",
            q_bounds=(0.0, 3.0),
            outcome_learner=FloatLabelClassifier(),
            treatment_learner=LogisticRegression(max_iter=1000),
            censoring_learner=LogisticRegression(max_iter=1000),
            covariate_types={"L2": "normal"},
        ).fit(counts, **SPEC)


def test_a_regressor_and_a_binary_outcome_still_fit(counts: pd.DataFrame) -> None:
    result = _fit(LTMLE, counts, LinearRegression(), pseudo_learner=LinearRegression())
    assert np.isfinite(result["ate_regimen[always vs never]"].psi)
    binary, _ = make_longitudinal(n=600, seed=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = LTMLE(
            PLANS,
            reference="never",
            outcome_learner=LogisticRegression(max_iter=1000),
            pseudo_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            censoring_learner=LogisticRegression(max_iter=1000),
        ).fit(binary, **SPEC)
    assert np.isfinite(fitted["ate_regimen[always vs never]"].psi)


@pytest.mark.parametrize("slot", ["outcome_learner", "regression_learner"])
def test_the_structural_nested_mean_refuses_it(slot: str) -> None:
    from cleverly.longitudinal import StructuralNestedMean

    frame, _ = make_longitudinal(n=600, seed=2)
    frame = frame[(frame["C1"] == 1) & (frame["C2"] == 1)].copy()
    frame["Y"] = np.random.default_rng(0).normal(size=len(frame)) + frame["A2"]
    learners = {"outcome_learner": LinearRegression(), slot: FloatLabelClassifier()}
    with (
        pytest.raises(CapabilityError, match=f"{slot}=FloatLabelClassifier is a classifier"),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        StructuralNestedMean(treatment_learner=LogisticRegression(), **learners).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
        )


def _dosed_binary() -> pd.DataFrame:
    """A binary outcome with a continuous second treatment: its dose is regressed."""
    frame, _ = make_longitudinal(n=600, seed=2)
    frame = frame[(frame["C1"] == 1) & (frame["C2"] == 1)].copy()
    frame["A2"] = np.random.default_rng(1).normal(size=len(frame)) + frame["L2"]
    return frame


@pytest.mark.parametrize("regression", [None, LinearRegression()])
def test_the_structural_nested_mean_refuses_a_classifier_for_a_dose(regression: Any) -> None:
    """A binary outcome passes the family check, but a dose target still needs a regressor."""
    from cleverly.longitudinal import StructuralNestedMean

    estimator = StructuralNestedMean(
        outcome_learner=FloatLabelClassifier(),
        treatment_learner=LogisticRegression(),
        regression_learner=regression,
    )
    fit_args = {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "baseline": ["W1", "W2"],
        "time_varying": [[], ["L2"]],
        "continuous_treatment": ["A2"],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if regression is None:
            with pytest.raises(
                CapabilityError, match="outcome_learner=FloatLabelClassifier only classifies"
            ):
                estimator.fit(_dosed_binary(), **fit_args)
        else:
            # The positive control: with a regressor in its slot the same fit runs.
            fitted = estimator.fit(_dosed_binary(), **fit_args)
            assert all(np.isfinite(fitted[name].psi) for name in fitted)

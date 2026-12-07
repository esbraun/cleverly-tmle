"""Learner inputs refused before a silent wrong fit or a crash inside a fold (X146-F1, X146-F3).

A learner receives the covariates as an unnamed float matrix, so a column transformer that selects
by name is refused when the method is configured. ``GLM`` and ``screen_by_outcome`` refuse
non-finite covariates, which they would otherwise read as aliased and drop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import BaggingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cleverly import SuperLearner
from cleverly.exceptions import DataError, MethodConfigurationError
from cleverly.learners import GLM, screen_by_outcome
from cleverly.methods import ModelSpec


def _pipeline(columns: object) -> Pipeline:
    prep = ColumnTransformer([("num", StandardScaler(), columns)], remainder="passthrough")
    return Pipeline([("prep", prep), ("fit", LogisticRegression())])


@pytest.mark.parametrize(
    "columns",
    [
        ["W1", "W2"],
        "W1",
        np.array(["W1"]),
        pd.Index(["W1"]),
        make_column_selector(dtype_include="number"),
    ],
    ids=["list", "str", "ndarray", "index", "selector"],
)
def test_a_column_transformer_selecting_by_name_is_refused(columns: object) -> None:
    with pytest.raises(MethodConfigurationError, match="selects columns by name"):
        ModelSpec(treatment_learner=_pipeline(columns))


@pytest.mark.parametrize(
    "wrap",
    [
        lambda inner: Pipeline(
            [("union", FeatureUnion([("named", inner.steps[0][1])])), ("fit", LogisticRegression())]
        ),
        lambda inner: VotingClassifier([("named", inner), ("logit", LogisticRegression())]),
        lambda inner: BaggingClassifier(inner),
        lambda inner: GridSearchCV(inner, {"fit__C": [0.1, 1.0]}),
    ],
    ids=["feature-union", "voting", "bagging", "grid-search"],
)
def test_a_named_selector_inside_a_wrapper_is_refused(wrap: object) -> None:
    with pytest.raises(MethodConfigurationError, match="selects columns by name"):
        ModelSpec(outcome_learner=wrap(_pipeline(["W1"])))  # type: ignore[operator]


def test_a_super_learner_refuses_a_named_candidate_when_built() -> None:
    with pytest.raises(MethodConfigurationError, match="selects columns by name"):
        SuperLearner(library=[("named", _pipeline(["W1"]))])


def test_a_learner_whose_get_params_fails_is_still_configured() -> None:
    class Opaque(LogisticRegression):
        def get_params(self, deep: bool = True) -> dict[str, object]:
            raise RuntimeError("opaque")

    ModelSpec(outcome_learner=Opaque())


def test_a_named_selector_inside_a_super_learner_is_refused() -> None:
    nested = Pipeline(
        [
            ("prep", ColumnTransformer([("cat", OneHotEncoder(), ["region"])])),
            ("fit", LogisticRegression()),
        ]
    )
    with pytest.raises(MethodConfigurationError, match="'region'"):
        ModelSpec(
            outcome_learner=SuperLearner(
                library=[("logit", LogisticRegression()), ("named", nested)]
            )
        )


def test_selecting_by_position_is_accepted() -> None:
    ModelSpec(treatment_learner=_pipeline([0, 1]), outcome_learner=_pipeline(slice(0, 2)))
    ModelSpec(outcome_learner=_pipeline(np.array([True, False, True])))
    ModelSpec(outcome_learner=_pipeline(lambda x: [0, 1]))


def _design() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 4))
    y = (rng.uniform(size=500) < 1 / (1 + np.exp(-x[:, 0]))).astype(float)
    return x, y


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_glm_refuses_a_non_finite_covariate(value: float) -> None:
    x, y = _design()
    x[5, 2] = value
    with pytest.raises(DataError, match=r"column\(s\) \[2\]"):
        GLM().fit(x, y)


def test_glm_fit_on_finite_covariates_keeps_every_column() -> None:
    x, y = _design()
    assert GLM().fit(x, y).active_.all()


def test_screen_by_outcome_refuses_a_non_finite_covariate() -> None:
    x, y = _design()
    a = (x[:, 1] > 0).astype(float)
    x[7, 3] = np.nan
    with pytest.raises(DataError, match=r"column\(s\) \[3\]"):
        screen_by_outcome(x, a, y)


@pytest.mark.parametrize("target", ["treatment", "outcome"])
def test_screen_by_outcome_refuses_a_non_finite_treatment_or_outcome(target: str) -> None:
    x, y = _design()
    a = (x[:, 1] > 0).astype(float)
    (a if target == "treatment" else y)[0] = np.inf
    with pytest.raises(DataError, match=target):
        screen_by_outcome(x, a, y)


@pytest.mark.parametrize("categorical", [["region"], [3]], ids=["by-name", "by-index"])
def test_catboost_categorical_features_are_refused(categorical: list[object]) -> None:
    catboost = pytest.importorskip("catboost")
    learner = catboost.CatBoostClassifier(iterations=5, verbose=0, cat_features=categorical)
    with pytest.raises(MethodConfigurationError, match="cat_features"):
        ModelSpec(treatment_learner=learner)


def test_catboost_without_categorical_features_is_accepted() -> None:
    catboost = pytest.importorskip("catboost")
    ModelSpec(treatment_learner=catboost.CatBoostClassifier(iterations=5, verbose=0))
    ModelSpec(treatment_learner=catboost.CatBoostClassifier(iterations=5, cat_features=[]))


def test_a_cat_features_toggle_outside_catboost_is_accepted() -> None:
    class Toggle(LogisticRegression):
        def __init__(self, cat_features: bool = False) -> None:
            super().__init__()
            self.cat_features = cat_features

    ModelSpec(treatment_learner=Toggle())

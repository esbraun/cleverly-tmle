"""Learner inputs refused before a silent wrong fit or a crash inside a fold (X146-F1, X146-F3).

A learner receives the covariates as an unnamed float matrix, so a column transformer that selects
by name is refused when the method is configured. ``GLM`` and ``screen_by_outcome`` refuse
non-finite covariates, which they would otherwise read as aliased and drop.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cleverly import SuperLearner
from cleverly.exceptions import DataError, MethodConfigurationError
from cleverly.learners import GLM, screen_by_outcome
from cleverly.methods import ModelSpec


def _pipeline(columns: object) -> Pipeline:
    prep = ColumnTransformer([("num", StandardScaler(), columns)], remainder="passthrough")
    return Pipeline([("prep", prep), ("fit", LogisticRegression())])


@pytest.mark.parametrize("columns", [["W1", "W2"], "W1"])
def test_a_column_transformer_selecting_by_name_is_refused(columns: object) -> None:
    with pytest.raises(MethodConfigurationError, match="selects columns by name"):
        ModelSpec(treatment_learner=_pipeline(columns))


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


def test_screen_by_outcome_refuses_a_non_finite_outcome() -> None:
    x, y = _design()
    a = (x[:, 1] > 0).astype(float)
    y[0] = np.nan
    with pytest.raises(DataError, match="outcome"):
        screen_by_outcome(x, a, y)

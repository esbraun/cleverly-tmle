"""A classifier outcome learner left to regress the pseudo-outcomes is refused (X163-F7).

With ``pseudo_learner=None`` every node before the horizon regresses its pseudo-outcome, a
predicted probability, with ``outcome_learner``.  A classifier there used to fail inside
scikit-learn ("Unknown label type: continuous"), naming neither argument.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.datasets import make_longitudinal
from cleverly.exceptions import MethodConfigurationError
from cleverly.learners import SuperLearner
from cleverly.longitudinal import LTMLE, SDR, SequentialGComputation

SPEC = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W1", "W2"],
    "time_varying": [[], ["L2"]],
    "censoring": ["C1", "C2"],
}


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return make_longitudinal(n=400, seed=1)[0]


def _mechanisms() -> dict[str, Any]:
    return {
        "treatment_learner": LogisticRegression(max_iter=1000),
        "censoring_learner": LogisticRegression(max_iter=1000),
    }


@pytest.mark.parametrize("estimator", [LTMLE, SDR, SequentialGComputation])
@pytest.mark.parametrize(
    "outcome",
    [
        LogisticRegression(max_iter=1000),
        RandomForestClassifier(n_estimators=5, random_state=0),
        SuperLearner(library=[LogisticRegression(max_iter=1000)], task="classification"),
    ],
    ids=["logistic", "forest", "classification-ensemble"],
)
def test_a_classifier_outcome_learner_needs_a_pseudo_learner(
    frame: pd.DataFrame, estimator: type, outcome: Any
) -> None:
    with pytest.raises(MethodConfigurationError, match="Pass a regressor as pseudo_learner="):
        estimator(
            {"always": 1, "never": 0},
            reference="never",
            n_folds=1,
            outcome_learner=outcome,
            **_mechanisms(),
        ).fit(frame, **SPEC)


def test_a_declared_pseudo_learner_is_accepted(frame: pd.DataFrame) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = LTMLE(
            {"always": 1, "never": 0},
            reference="never",
            n_folds=1,
            outcome_learner=LogisticRegression(max_iter=1000),
            pseudo_learner=LinearRegression(),
            **_mechanisms(),
        ).fit(frame, **SPEC)
    assert np.isfinite(result["ate_regimen[always vs never]"].psi)


def test_one_node_fits_no_pseudo_regression() -> None:
    rng = np.random.default_rng(0)
    w = rng.normal(size=400)
    a = rng.binomial(1, 0.5, 400).astype(float)
    one = pd.DataFrame({"W": w, "A1": a, "Y": rng.binomial(1, 0.4 + 0.1 * a).astype(float)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = LTMLE(
            {"always": 1, "never": 0},
            reference="never",
            n_folds=1,
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
        ).fit(one, outcome="Y", treatment=["A1"], baseline=["W"])
    assert np.isfinite(result["ate_regimen[always vs never]"].psi)

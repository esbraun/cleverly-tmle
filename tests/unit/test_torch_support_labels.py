"""Support labels of fits with a PyTorch learner (roadmap X94).

These tests need no PyTorch: a learner of :mod:`cleverly.learners.torch` constructs without it, and
the classifier reads the class before any learner runs.

The package labels no nuisance learner by name. A fit with a network reads the same key and row as
the same fit with scikit-learn's own perceptron, an adaptive learner of the same kind, in-sample
and cross-fitted alike.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor

from cleverly._support import classify, classify_key
from cleverly.estimators import TMLE
from cleverly.learners import SuperLearner
from cleverly.learners.torch import TorchMLPClassifier, TorchMLPRegressor
from cleverly.longitudinal import LTMLE
from tests.studies import support_cases


def _point(estimator: TMLE) -> Any:
    frame = support_cases.frame(400)
    return classify(*support_cases._build(estimator, frame, ("ate",)))


def _panel(n: int = 200, nodes: int = 3, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.uniform(-1, 1, size=(n, 2))
    frame: dict[str, Any] = {"W1": w[:, 0], "W2": w[:, 1]}
    alive = np.ones(n, dtype=bool)
    for t in range(1, nodes + 1):
        a = rng.binomial(1, 0.5, size=n).astype(float)
        kept = rng.random(n) > 0.05
        y = rng.random(n) < 0.1
        frame[f"L{t}"] = np.where(alive, rng.normal(size=n), np.nan)
        frame[f"A{t}"] = np.where(alive, a, np.nan)
        frame[f"C{t}"] = np.where(alive, kept.astype(float), np.nan)
        observed = alive & kept
        frame[f"Y{t}"] = np.where(observed, y.astype(float), np.nan)
        alive = observed & ~y
    return pd.DataFrame(frame)


def _longitudinal(estimator: LTMLE, nodes: int = 3) -> Any:
    panel = _panel(nodes=nodes)
    times = range(1, nodes + 1)
    columns = {
        "treatment": [f"A{t}" for t in times],
        "baseline": ["W1", "W2"],
        "censoring": [f"C{t}" for t in times],
        "time_varying": [[f"L{t}"] for t in times],
        "outcome": [f"Y{t}" for t in times],
    }
    observed = support_cases.capture(lambda: estimator.fit(panel, **columns))
    return classify_key(observed.key, observed.learners)


def _ltmle(n_folds: int, **learners: Any) -> LTMLE:
    plain = {
        "outcome_learner": LogisticRegression(),
        "pseudo_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(),
        "censoring_learner": LogisticRegression(),
    }
    return LTMLE({"always": 1, "never": 0}, n_folds=n_folds, **{**plain, **learners})


def _same(network: Any, generic: Any) -> None:
    assert network.key == generic.key
    assert (network.row and network.row.id) == (generic.row and generic.row.id)


class TestPointLabels:
    @pytest.mark.parametrize("cross_fit", [False, True])
    def test_a_network_outcome_learner_reads_as_a_generic_one(self, cross_fit: bool) -> None:
        network = _point(TMLE(cross_fit=cross_fit, outcome_learner=TorchMLPClassifier()))
        generic = _point(TMLE(cross_fit=cross_fit, outcome_learner=MLPClassifier()))
        _same(network, generic)

    def test_a_network_candidate_reads_as_a_generic_one(self) -> None:
        def library(candidate: Any) -> SuperLearner:
            return SuperLearner(library=[("mlp", candidate), ("logit", LogisticRegression())])

        network = _point(TMLE(cross_fit=False, treatment_learner=library(TorchMLPClassifier())))
        generic = _point(TMLE(cross_fit=False, treatment_learner=library(MLPClassifier())))
        _same(network, generic)

    def test_a_network_reduced_regression_of_dr_tmle_reads_as_a_generic_one(self) -> None:
        from cleverly.estimators import DRTMLE

        network = _point(DRTMLE(cross_fit=False, reduced_outcome_learner=TorchMLPRegressor()))
        generic = _point(DRTMLE(cross_fit=False, reduced_outcome_learner=MLPRegressor()))
        _same(network, generic)


class TestLongitudinalLabels:
    @pytest.mark.parametrize("n_folds", [1, 2])
    def test_a_network_censoring_learner_reads_as_a_generic_one(self, n_folds: int) -> None:
        network = _longitudinal(_ltmle(n_folds, censoring_learner=TorchMLPClassifier()), nodes=2)
        generic = _longitudinal(_ltmle(n_folds, censoring_learner=MLPClassifier()), nodes=2)
        _same(network, generic)

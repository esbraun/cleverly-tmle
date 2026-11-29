"""A classification role gives its task to a :class:`SuperLearner` that declares none.

``SuperLearner(task=None)`` infers its task from its target, and
:func:`~cleverly.learners._fitting.infer_task` reads only a 0/1 target as classification.  A
treatment with three arms has codes ``{0, 1, 2}``, so before
:func:`~cleverly.learners.super_learner.resolve_learner` passed the role's task, such a learner
fitted a regression ensemble, and the treatment mechanism's ``predict_proba`` raised.

* The resolver sets ``task="classification"`` on a clone for a classification role, and leaves
  a regression role, a tasked learner and the caller's template alone.
* Cross-fitted and in-sample :class:`~cleverly.estimators.AdaptiveIPTW` and cross-fitted
  :class:`~cleverly.estimators.TMLE` fit with an untasked three-arm treatment learner.  Their
  propensity rows sum to one, and every estimate and curve equals, bit for bit, the fit with
  the same learner declared ``task="classification"``.
* At a binary treatment the untasked learner already inferred classification, so the resolver
  moves nothing there: the estimates equal those of the tasked learner, as they did before.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from cleverly import SuperLearner
from cleverly.estimators import TMLE, AdaptiveIPTW
from cleverly.learners._fitting import Task
from cleverly.learners.super_learner import resolve_learner


def _super_learner(task: Task | None) -> SuperLearner:
    return SuperLearner(
        library=[
            LogisticRegression(max_iter=1000),
            DecisionTreeClassifier(max_depth=3, random_state=1),
        ],
        task=task,
        n_folds=3,
        random_state=2,
    )


def _frame(arms: int, n: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w1, w2 = rng.normal(size=n), rng.normal(size=n)
    logits = np.column_stack([np.zeros(n), 0.5 * w1, -0.4 * w2])[:, :arms]
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    a = (rng.uniform(size=n)[:, None] > np.cumsum(p, axis=1)).sum(axis=1).astype(float)
    y = w1 + 0.5 * w2 + a + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"Y": y, "A": a, "W1": w1, "W2": w2})


def _estimator(kind: str, learner: SuperLearner) -> Any:
    if kind == "tmle_cross_fit":
        return TMLE(
            treatment_learner=learner,
            outcome_learner=LinearRegression(),
            cross_fit=True,
            n_folds=3,
            random_state=0,
            q_bounds=(-10.0, 10.0),
        )
    return AdaptiveIPTW(
        treatment_learner=learner,
        reduced_outcome_learner=LinearRegression(),
        cross_fit=kind == "adaptive_iptw_cross_fit",
        n_folds=3,
        simultaneous=False,
        random_state=0,
    )


def _fit(kind: str, task: Task | None, arms: int) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            _estimator(kind, _super_learner(task))
            .fit(_frame(arms), outcome="Y", treatment="A", covariates=["W1", "W2"])
            .single()
        )


KINDS = ("adaptive_iptw_cross_fit", "adaptive_iptw_in_sample", "tmle_cross_fit")


def test_a_classification_role_gives_its_task_on_a_clone() -> None:
    untasked = _super_learner(None)
    resolved = resolve_learner(untasked, task="classification", random_state=3)
    assert isinstance(resolved, SuperLearner)
    assert resolved.task == "classification"
    assert resolved.random_state == 2
    assert untasked.task is None


def test_a_regression_role_and_a_tasked_learner_are_left_alone() -> None:
    untasked = _super_learner(None)
    assert resolve_learner(untasked, task="regression", random_state=None) is untasked
    tasked = _super_learner("regression")
    assert resolve_learner(tasked, task="classification", random_state=None) is tasked


@pytest.mark.parametrize("kind", KINDS)
def test_an_untasked_super_learner_fits_a_three_arm_treatment(kind: str) -> None:
    untasked = _fit(kind, None, arms=3)
    tasked = _fit(kind, "classification", arms=3)
    propensity = np.asarray(untasked.nuisance.propensity.values, dtype=float)
    assert propensity.shape[1] == 3
    np.testing.assert_allclose(propensity.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(propensity, tasked.nuisance.propensity.values)
    assert untasked.estimates.keys() == tasked.estimates.keys()
    for name, estimate in untasked.estimates.items():
        assert estimate.psi == tasked.estimates[name].psi
        np.testing.assert_array_equal(
            untasked.influence_curves[name], tasked.influence_curves[name]
        )


@pytest.mark.parametrize("kind", KINDS)
def test_a_binary_treatment_is_unmoved(kind: str) -> None:
    untasked = _fit(kind, None, arms=2)
    tasked = _fit(kind, "classification", arms=2)
    for name, estimate in untasked.estimates.items():
        assert estimate.psi == tasked.estimates[name].psi

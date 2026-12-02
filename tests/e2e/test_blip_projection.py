"""A blip projection end to end: two nodes, ten folds, Super Learners, the summary (X99).

``make_longitudinal`` censors before node 2, so node 2 runs the pre-node stage, with the
censoring and the stage-B regressions fitted by Super Learners. Its truth is the projection of the generator's own blips, which the numbers here
are not checked against: the exact-law modules check the estimand, and this checks that the
whole path runs with flexible learners and prints.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import SuperLearner
from cleverly.datasets import make_longitudinal
from cleverly.longitudinal import BlipProjection, BlipProjectionResult


@pytest.fixture(scope="module")
def result() -> BlipProjectionResult:
    frame, _ = make_longitudinal(n=1500, seed=7, censoring=True)
    estimator = BlipProjection(
        features={1: ["W1"], 2: ["L2", "A1"]},
        weights=lambda node, history: 1.0 + 0.5 * (history["W2"].to_numpy() > 0.0),
        weights_kind="known",
        outcome_learner=SuperLearner(
            [DummyClassifier(strategy="prior"), LogisticRegression(max_iter=1000)],
            task="classification",
            n_folds=3,
            random_state=0,
        ),
        pseudo_learner=SuperLearner(
            [DummyRegressor(strategy="mean"), LinearRegression()],
            task="regression",
            n_folds=3,
            clip=(0.0, 1.0),
            random_state=0,
        ),
        treatment_learner=SuperLearner(
            [DummyClassifier(strategy="prior"), LogisticRegression(max_iter=1000)],
            task="classification",
            n_folds=3,
            random_state=0,
        ),
        censoring_learner=SuperLearner(
            [DummyClassifier(strategy="prior"), LogisticRegression(max_iter=1000)],
            task="classification",
            n_folds=3,
            random_state=0,
        ),
        n_folds=10,
        random_state=3,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        )


def test_the_fit_reports_every_coefficient_with_an_interval(
    result: BlipProjectionResult,
) -> None:
    assert list(result) == [
        "blip_projection[A1:1.0:intercept]",
        "blip_projection[A1:1.0:W1]",
        "blip_projection[A2:1.0:intercept]",
        "blip_projection[A2:1.0:L2]",
        "blip_projection[A2:1.0:A1]",
    ]
    for estimate in result.values():
        assert np.isfinite(estimate.psi)
        assert estimate.std_error > 0.0
    covariance = result.covariance()
    assert covariance.shape == (5, 5)
    assert np.all(np.linalg.eigvalsh(covariance) > -1e-12)
    assert result.config.n_folds == 10
    assert result.simultaneous is not None
    assert result.prefix_fits[0] is None and result.prefix_fits[1] is not None
    scores = result.score_report()
    assert set(scores["stage"]) == {"A", "B"} and bool(scores["converged"].all())


def test_the_summary_prints(result: BlipProjectionResult) -> None:
    text = str(result.summary(detail="full"))
    assert "Blip projection estimates" in text
    assert "super learner (2" in text
    assert result.validate().items

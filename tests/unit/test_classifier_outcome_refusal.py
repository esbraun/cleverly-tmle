"""A classifier as the outcome regression of a non-binary outcome (X156-F6).

A classifier fitted on an outcome with few distinct values learns one class per value, and the
regression read its ``predict``, a class label, as the conditional mean without a word.  The
point engine now refuses it with the treatment and outcome settings, before any learner and in
``planned_fits``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.datasets import make_binary_outcome
from cleverly.exceptions import CapabilityError

FITS: list[str] = []


class _CountingClassifier(LogisticRegression):
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        FITS.append(type(self).__name__)
        return super().fit(X, y, sample_weight=sample_weight)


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
    with pytest.raises(CapabilityError, match="is a classifier, but the outcome is not binary"):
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

"""Intercept selection and covariance in projection Wald tests."""

from dataclasses import replace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression

from cleverly import effect_curves
from cleverly._inference_status import STACK_FAILURE_STATUS
from cleverly.bases import Linear, Modifiers
from cleverly.estimators import TMLE
from cleverly.exceptions import CapabilityError, DataError, RefusalReason
from tests.unit.test_projection_compositions import binary_frame, declared, matrix_rule, points

SLOPES = ("W2", "W1")
KEYS = [f"cate_projection[{term}]" for term in SLOPES]


@pytest.fixture(scope="module", params=[1, 3])
def projection(request: pytest.FixtureRequest) -> Any:
    with (
        patch.object(
            LogisticRegression, "fit", autospec=True, side_effect=LogisticRegression.fit
        ) as train,
        patch.object(
            LogisticRegression,
            "predict_proba",
            autospec=True,
            side_effect=LogisticRegression.predict_proba,
        ) as predict,
    ):
        estimator = TMLE(
            outcome_learner=LogisticRegression(max_iter=2000),
            treatment_learner=LogisticRegression(max_iter=2000),
            cross_fit=True,
            n_folds=3,
            repeats=request.param,
            effect_modification=declared(
                "difference", Linear(list(SLOPES)), Modifiers(list(SLOPES))
            ),
            random_state=4,
        )
        fit = estimator.fit(binary_frame(), outcome="Y", treatment="A").single()
        assert train.called and predict.called
        yield fit, train, predict


def test_wald_scans_once_per_call(projection: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    fit, train, predict = projection
    model = fit.nuisance.effect_modification
    getter = type(model).intercept_columns.fget
    reads = 0

    def counted(self: Any) -> tuple[int, ...]:
        nonlocal reads
        if self is model:
            reads += 1
        return getter(self)

    calls = train.call_count, predict.call_count
    monkeypatch.setattr(type(model), "intercept_columns", property(counted))
    if len(fit.repeats) > 1:
        draws = list(fit.repeats)
        withheld = dict(draws[1].estimates)
        withheld[KEYS[0]] = replace(withheld[KEYS[0]], inference=STACK_FAILURE_STATUS)
        draws[1] = replace(draws[1], estimates=withheld)
        with pytest.raises(CapabilityError, match=r"heterogeneity_test\(\) is not defined here"):
            replace(fit, repeats=tuple(draws)).heterogeneity_test()
        assert reads == 0
        assert calls == (train.call_count, predict.call_count)
    for count in (1, 2):
        fit.heterogeneity_test()
        assert reads == count
        assert calls == (train.call_count, predict.call_count)

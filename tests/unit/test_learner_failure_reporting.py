"""How a failing Super Learner candidate and an unusable ``learner_folds`` are reported (X146-F5, F6).

A candidate that raises is dropped with its error's type, first line and fold in the warning; a
``MemoryError`` stops the fit instead of being read as a failed candidate. ``learner_folds`` below
two is refused when the method is configured, so ``planned_fits`` refuses it too.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

import cleverly
from cleverly import SuperLearner
from cleverly.exceptions import MethodConfigurationError
from cleverly.methods import CrossFitting, ModelSpec, TMLEMethod


class _Raises(RegressorMixin, BaseEstimator):
    def __init__(self, error: str = "runtime") -> None:
        self.error = error

    def fit(self, x: np.ndarray, y: np.ndarray) -> _Raises:
        if self.error == "memory":
            raise MemoryError("deliberate: out of memory")
        raise RuntimeError("deliberate failure\nsecond line")

    def predict(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - never fitted
        return np.zeros(len(x))


def _sample() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    return x, x[:, 0] + rng.normal(size=200)


def test_a_dropped_candidate_names_its_error_and_fold() -> None:
    x, y = _sample()
    library = [("ols", LinearRegression()), ("broken", _Raises())]
    with pytest.warns(UserWarning, match=r"broken \(RuntimeError: deliberate failure, fold 0\)"):
        model = SuperLearner(library=library, n_folds=3, random_state=0).fit(x, y)
    assert model.learner_names_ == ("ols",)
    assert model.diagnostics_.failed == ("broken",)


def test_a_dropped_candidate_is_reported_under_parallel_folds() -> None:
    x, y = _sample()
    library = [("ols", LinearRegression()), ("broken", _Raises())]
    with pytest.warns(UserWarning, match=r"broken \(RuntimeError: deliberate failure, fold 0\)"):
        model = SuperLearner(library=library, n_folds=3, random_state=0, n_jobs=2).fit(x, y)
    assert model.diagnostics_.failed == ("broken",)


def test_a_candidate_out_of_memory_stops_the_fit() -> None:
    x, y = _sample()
    library = [("ols", LinearRegression()), ("big", _Raises("memory"))]
    with pytest.raises(MemoryError, match="deliberate"):
        SuperLearner(library=library, n_folds=3, random_state=0).fit(x, y)


@pytest.mark.parametrize("folds", [0, 1, 2.5, True])
def test_learner_folds_below_two_are_refused(folds: object) -> None:
    with pytest.raises(MethodConfigurationError, match="learner_folds"):
        CrossFitting(learner_folds=folds)  # type: ignore[arg-type]


def test_planned_fits_refuses_learner_folds_of_one() -> None:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(100, 2)), columns=["w1", "w2"])
    frame["a"] = rng.integers(0, 2, 100)
    frame["y"] = rng.integers(0, 2, 100)
    design = cleverly.PointTreatment(treatment="a", outcome="y", adjustment=("w1", "w2"))
    effect = cleverly.CausalStudy(frame, design=design).identify(cleverly.ATE())
    with pytest.raises(MethodConfigurationError, match="learner_folds"):
        effect.planned_fits(n_folds=2, learner_folds=1)
    with pytest.raises(MethodConfigurationError, match="learner_folds"):
        TMLEMethod(models=ModelSpec(), cross_fitting=CrossFitting(learner_folds=1))


def test_the_estimator_path_names_learner_folds_too() -> None:
    from cleverly.learners.super_learner import resolve_learner

    with pytest.raises(MethodConfigurationError, match="learner_folds"):
        resolve_learner(None, task="regression", n_folds=1)

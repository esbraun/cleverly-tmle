"""The guard on a learner that resamples internally without a clustered fit's groups (X129 3.1).

A fit that splits by unit or cluster hands the codes to a learner whose ``fit`` names
``groups``. A learner that cross-validates, searches, early-stops on a validation split or
runs its own Super Learner folds, and does not receive the codes, splits a cluster across its
inner folds. :func:`~cleverly.learners._fitting.fit_learner` warns with
:class:`~cleverly.exceptions.UngroupedResamplingWarning`.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegression, RidgeCV
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cleverly.exceptions import UngroupedResamplingWarning
from cleverly.learners import SuperLearner, _fitting
from cleverly.learners._fitting import fit_learner, ungrouped_resamplers

N = 120
RNG = np.random.default_rng(0)
X = RNG.normal(size=(N, 3))
Y = X @ np.array([1.0, -0.5, 0.25]) + RNG.normal(size=N)
LABELS = (Y > 0).astype(float)
GROUPS = np.arange(N) // 4


def _fit(learner: Any, y: np.ndarray = Y, groups: np.ndarray | None = GROUPS) -> Any:
    return fit_learner(learner, X, y, groups=groups)


def _silent(learner: Any, y: np.ndarray = Y) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", UngroupedResamplingWarning)
        _fit(learner, y)


class _Hides(BaseEstimator):
    """A wrapper whose ``fit(X, y, **kw)`` hides ``groups`` from the learner it holds."""

    def __init__(self, inner: Any = None) -> None:
        self.inner = inner

    def fit(self, X: Any, y: Any, **kw: Any) -> _Hides:
        self.inner_ = self.inner.fit(X, y)
        return self

    def predict(self, X: Any) -> Any:
        return self.inner_.predict(X)


class _Names(_Hides):
    """The same wrapper with ``groups`` named in ``fit`` (it forwards them where it can)."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None, groups: Any = None) -> _Names:  # type: ignore[override]
        self.inner_ = self.inner.fit(X, y)
        return self


class _Opaque:
    """A learner with no ``get_params``: its contents cannot be read."""

    def fit(self, X: Any, y: Any, **kw: Any) -> _Opaque:
        self.model_ = LinearRegression().fit(X, y)
        return self

    def predict(self, X: Any) -> Any:
        return self.model_.predict(X)


class _OpaqueNamed(_Opaque):
    def fit(self, X: Any, y: Any, groups: Any = None) -> _OpaqueNamed:  # type: ignore[override]
        self.model_ = LinearRegression().fit(X, y)
        return self


class TestWhatWarns:
    @pytest.mark.parametrize(
        "learner",
        [
            LassoCV(cv=3),
            RidgeCV(),
            GridSearchCV(LinearRegression(), {"fit_intercept": [True, False]}, cv=3),
            MLPRegressor(early_stopping=True, max_iter=50, random_state=0),
            Pipeline([("scale", StandardScaler()), ("lasso", LassoCV(cv=3))]),
        ],
        ids=["lasso_cv", "ridge_cv", "grid_search", "mlp_early_stopping", "pipeline"],
    )
    def test_a_learner_that_resamples_and_takes_no_groups_warns(self, learner: Any) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning, append=False)
            warnings.simplefilter("always", UngroupedResamplingWarning)
            with pytest.warns(UngroupedResamplingWarning, match=type(learner).__name__):
                _fit(learner)

    def test_a_learner_of_fixed_form_is_silent(self) -> None:
        _silent(LinearRegression())
        _silent(Pipeline([("scale", StandardScaler()), ("ols", LinearRegression())]))

    def test_without_groups_nothing_is_read(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UngroupedResamplingWarning)
            _fit(LassoCV(cv=3), groups=None)

    def test_histogram_boosting_warns_only_when_it_stops_early(self) -> None:
        stops = HistGradientBoostingClassifier(early_stopping=True, max_iter=5)
        assert ungrouped_resamplers(stops, n_rows=N)
        auto = HistGradientBoostingClassifier(max_iter=5)
        assert not ungrouped_resamplers(auto, n_rows=N)
        assert ungrouped_resamplers(auto, n_rows=20_000)
        assert not ungrouped_resamplers(HistGradientBoostingClassifier(early_stopping=False))


class TestSuperLearner:
    def test_a_cv_candidate_warns_because_the_ensemble_withholds_the_groups(self) -> None:
        ensemble = SuperLearner(
            library=[("ols", LinearRegression()), ("lasso", LassoCV(cv=3))], n_folds=2
        )
        with pytest.warns(UngroupedResamplingWarning, match="candidate 'lasso'"):
            _fit(ensemble)

    def test_an_ensemble_of_fixed_form_candidates_is_silent(self) -> None:
        _silent(SuperLearner(library=[("ols", LinearRegression())], n_folds=2))

    def test_the_package_default_library_is_not_read(self) -> None:
        assert ungrouped_resamplers(SuperLearner(task="classification")) == []

    def test_a_nested_ensemble_warns_only_behind_a_wrapper_that_drops_the_groups(self) -> None:
        inner = SuperLearner(library=[("ols", LinearRegression())], n_folds=2)
        assert ungrouped_resamplers(SuperLearner(library=[("sl", inner)], n_folds=2)) == []
        found = ungrouped_resamplers(_Hides(inner))
        assert found and "splits its own folds" in found[0]

    def test_a_fitted_ensemble_behind_a_hidden_attribute_warns_after_the_fit(self) -> None:
        class Template(_Hides):
            def __init__(self) -> None:
                super().__init__(None)
                self.template = SuperLearner(library=[("ols", LinearRegression())], n_folds=2)

            def fit(self, X: Any, y: Any, **kw: Any) -> Template:  # type: ignore[override]
                self.inner_ = self.template.fit(X, y)
                return self

        with pytest.warns(UngroupedResamplingWarning, match="fitted without the groups"):
            _fit(Template())


class TestWrappers:
    def test_a_wrapper_that_hides_the_groups_warns_and_one_that_names_them_does_not(
        self,
    ) -> None:
        with pytest.warns(UngroupedResamplingWarning, match=r"LassoCV \(inner of _Hides\)"):
            _fit(_Hides(LassoCV(cv=3)))
        _silent(_Names(LassoCV(cv=3)))

    def test_an_opaque_wrapper_warns_unless_its_fit_names_the_groups(self) -> None:
        # An object without get_params cannot be cloned, so it reaches a fit only uncopied
        # or held where cloning does not look; the walk reads it wherever it sits.
        found = ungrouped_resamplers(_Opaque())
        assert found and "cannot be read" in found[0]
        assert ungrouped_resamplers(_OpaqueNamed()) == []
        with pytest.warns(UngroupedResamplingWarning, match="cannot be read"):
            fit_learner(_Opaque(), X, Y, groups=GROUPS, copy=False)

    def test_a_classifier_wrapper_holding_a_search_warns(self) -> None:
        class Holder(ClassifierMixin, _Hides):
            pass

        search = GridSearchCV(LogisticRegression(), {"C": [0.1, 1.0]}, cv=3)
        with pytest.warns(UngroupedResamplingWarning, match="GridSearchCV"):
            _fit(Holder(search), y=LABELS)


def test_mutation_control_the_depth_search_finds_the_nested_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the walk into learner-valued parameters, the nested ``LassoCV`` goes unseen."""
    nested = _Hides(LassoCV(cv=3))
    assert ungrouped_resamplers(nested)
    monkeypatch.setattr(_fitting, "_nested", lambda params: [])
    assert not ungrouped_resamplers(nested)

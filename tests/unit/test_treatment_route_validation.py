"""Treatment preflight and weighted ensemble regression checks."""

import warnings
from typing import Any

import numpy as np
import pytest
from sklearn import config_context, get_config
from sklearn.base import clone
from sklearn.exceptions import UnsetMetadataPassedError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import get_scorer
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from cleverly.data import CausalData
from cleverly.estimators import TMLE
from cleverly.exceptions import MethodConfigurationError
from cleverly.learners._fitting import FitRoutingError
from cleverly.learners._sklearn_logistic import logistic_regression_cv
from cleverly.learners._training_share import _TrainingShare
from cleverly.learners.crossfit import Folds
from cleverly.learners.library import _LEGACY_ATTRIBUTES, default_library
from cleverly.learners.super_learner import SuperLearner, validate_weighted_fit


def _scores(model: Any) -> dict[Any, Any]:
    scores = model[-1].scores_
    return scores if isinstance(scores, dict) else {None: scores}


@pytest.mark.parametrize("create", [False, True])
@pytest.mark.parametrize("fit", [False, True])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_generated_weighted_lasso(create: bool, fit: bool, task: Any) -> None:
    rng = np.random.default_rng(7139)
    x = rng.normal(size=(180, 3))
    held = rng.normal(size=(20, 3))
    w = np.linspace(0.3, 1.7, len(x))
    y = x[:, 0] + rng.normal(size=len(x))
    binary = task == "classification"
    if binary:
        y = (y > 0).astype(float)
    with config_context(enable_metadata_routing=create):
        library = default_library(task, random_state=12)
        lasso = dict(library)["lasso"]
        if binary:
            other = dict(default_library(task, random_state=12))["lasso"]
            assert lasso[-1].scoring is not other[-1].scoring
        assert get_config()["enable_metadata_routing"] is create
    with config_context(enable_metadata_routing=False):
        direct = clone(lasso)
        if binary:
            direct.set_params(model__scoring="neg_log_loss")
            for _, val in StratifiedKFold(5).split(x, y):
                assert np.ptp(w[val]) > 0
        direct.fit(x, y, model__sample_weight=w)
    with config_context(enable_metadata_routing=fit):
        standalone = clone(lasso).fit(
            x, y, **{"sample_weight" if fit else "model__sample_weight": w}
        )
        ensemble = SuperLearner(
            library=library, task=task, n_folds=2, random_state=12, n_jobs=1
        ).fit(x, y, w)
        retained = dict(zip(ensemble.learner_names_, ensemble.fitted_learners_, strict=True))[
            "lasso"
        ]
        for model in (standalone, retained):
            np.testing.assert_allclose(model[0].mean_, x.mean(axis=0))
            predict = "predict_proba" if binary else "predict"
            np.testing.assert_allclose(
                getattr(model, predict)(held),
                getattr(direct, predict)(held),
                atol=1e-10,
                rtol=1e-10,
            )
            if binary:
                assert _scores(model).keys() == _scores(direct).keys()
                for key, scores in _scores(model).items():
                    assert np.all(np.isfinite(scores))
                    np.testing.assert_allclose(scores, _scores(direct)[key], atol=1e-10, rtol=1e-10)
        if fit and binary:
            wrong = clone(lasso)
            wrong[-1].scoring.set_score_request(sample_weight=False)
            wrong.fit(x, y, sample_weight=w)
            assert any(
                np.max(np.abs(scores - _scores(direct)[key])) > 1e-5
                for key, scores in _scores(wrong).items()
            )


class _Sink(LogisticRegression):
    def fit(self, X: Any, y: Any, **kwargs: Any) -> Any:
        pytest.fail("A variadic sink must never be fitted here")


def _data(weighted: bool = True, **options: Any) -> CausalData:
    rng = np.random.default_rng(7139)
    return CausalData.from_arrays(
        rng.integers(2, size=120),
        np.arange(120) % 2,
        rng.normal(size=(120, 1)),
        weights=np.repeat([0.6, 1.4], 60) if weighted else None,
        **options,
    )


def _engine(learner: Any, **options: Any) -> TMLE:
    return TMLE(
        treatment_learner=learner,
        outcome_learner=LogisticRegression(),
        n_folds=2,
        random_state=7139,
        simultaneous=False,
        estimands=("ate",),
        **options,
    )


@pytest.mark.parametrize("screen", [False, True])
@pytest.mark.parametrize(
    "learner",
    [
        KNeighborsClassifier(),
        _Sink(),
        Pipeline(
            [("ensemble", SuperLearner(library=[("bad", _TrainingShare(KNeighborsClassifier()))]))]
        ),
        SuperLearner(library=[Pipeline([("sink", _Sink())])]),
    ],
)
def test_refuse_before_draw(monkeypatch: pytest.MonkeyPatch, learner: Any, screen: bool) -> None:
    data = _data()
    calls = []

    def draw(*args: Any, **kwargs: Any) -> Folds:
        calls.append("draw")
        return Folds(np.repeat([0, 1], 60), 2)

    monkeypatch.setattr(TMLE, "_folds", draw)
    method = _engine(learner, screen_treatment=screen)
    with pytest.raises(MethodConfigurationError, match="weighted treatment fit"):
        method.fit(data)
    assert not calls


@pytest.mark.parametrize(
    "learner", [KNeighborsClassifier(), SuperLearner(library=[KNeighborsClassifier()], n_folds=2)]
)
def test_warn_once(learner: Any) -> None:
    method = _engine(learner, repeats=2)
    data = _data(False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        method._planned_fits(data)
        assert not any("does not accept sample_weight" in str(w.message) for w in caught)
        method.fit(data)
        assert sum("does not accept sample_weight" in str(w.message) for w in caught) == 1


def test_skipped_slots_and_shared_draw() -> None:
    method = _engine(_Sink())
    method._repeat_draws(_data(), ("ey_obs",))
    method._repeat_draws(
        _data(treatment_probabilities=np.full((120, 2), 0.5), mechanism_law="target"), ("ate",)
    )
    with pytest.raises(MethodConfigurationError, match="weighted treatment fit"):
        method._prepare_shared(_data(), (0.0, 1.0), ("ey_obs",))


def test_tilt_and_screen_precedence() -> None:
    data = _data(treatment_probabilities=np.full((120, 2), 0.5), mechanism_law="sample")
    with pytest.raises(MethodConfigurationError, match="must name sample_weight"):
        _engine(_Sink()).fit(data)
    with pytest.raises(MethodConfigurationError, match="takes no sample_weight"):
        _engine(_TrainingShare(KNeighborsClassifier())).fit(data)
    with pytest.raises(MethodConfigurationError, match="screen_treatment"):
        _engine(_Sink(), screen_treatment=True).fit(data)


class _Spy(LogisticRegression):
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        pytest.fail("Sibling fitted before validation")


@pytest.mark.parametrize("kind", ["nested", "share", "ensemble", "scorer"])
@pytest.mark.parametrize("classes", [2, 3])
def test_validate_before_siblings(kind: str, classes: int) -> None:
    with config_context(enable_metadata_routing=True):
        leaf = LogisticRegression().set_fit_request(sample_weight=False)
        bad: Any = Pipeline([("outer", Pipeline([("declines", leaf)]))])
        match = "outer__declines"
        if kind == "share":
            bad = _TrainingShare(bad)
        elif kind == "ensemble":
            nested = SuperLearner(library=[bad]).set_fit_request(sample_weight=True)
            bad = Pipeline([("ensemble", nested)])
        elif kind == "scorer":
            bad = dict(default_library("classification"))["lasso"]
            bad[-1].scoring.set_score_request(sample_weight=False)
            match = "validation log loss"
        model = SuperLearner(
            library=[("spy", _Spy()), ("bad", bad)], task="classification", n_folds=2
        )
        with pytest.raises(FitRoutingError, match=match):
            model.fit(np.ones((120, 1)), np.arange(120) % classes)


class _NumericalFailure(LogisticRegression):
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        raise ArithmeticError("singular")


def test_numerical_failure_still_drops_candidate() -> None:
    model = SuperLearner(
        library=[("valid", LogisticRegression()), ("bad", _NumericalFailure())], n_folds=2
    )
    with pytest.warns(UserWarning, match="dropping learner"):
        model.fit(np.ones((120, 1)), np.arange(120) % 2)
    assert model.learner_names_ == ("valid",)


class _RoutingFailure(LogisticRegression):
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        raise FitRoutingError("configuration in nested candidate")


def test_candidate_catch_propagates_routing_errors() -> None:
    nested = SuperLearner(library=[LogisticRegression(), _RoutingFailure()], n_folds=2)
    model = SuperLearner(library=[LogisticRegression(), nested], n_folds=2)
    with pytest.raises(FitRoutingError, match="configuration in nested candidate"):
        model.fit(np.ones((120, 1)), np.arange(120) % 2)


def test_explicit_lasso_requests_are_preserved() -> None:
    with config_context(enable_metadata_routing=True):
        explicit = get_scorer("neg_log_loss").set_score_request(sample_weight=False)
        lookalike = dict(default_library("classification"))["lasso"]
        lookalike.set_params(model__scoring=explicit)
        ensemble = SuperLearner(library=[("lasso", lookalike)])
        validate_weighted_fit(ensemble, task="classification", groups=False)
        assert lookalike[-1].scoring is explicit
        assert explicit.get_metadata_routing().score.requests["sample_weight"] is False
        lookalike[-1].set_fit_request(sample_weight=False)
        with pytest.raises(FitRoutingError, match="final fit at model"):
            validate_weighted_fit(ensemble, task="classification", groups=False)
        assert explicit.get_metadata_routing().score.requests["sample_weight"] is False


@pytest.mark.parametrize("nested", [False, True])
def test_explicit_cv_before_siblings_and_intentional_opt_out(nested: bool) -> None:
    x = np.arange(60).reshape(-1, 1)
    y = np.arange(60) % 2
    weights = np.linspace(0.4, 1.6, len(y))
    with config_context(enable_metadata_routing=True):
        cv = logistic_regression_cv(
            cv=2,
            Cs=[1.0],
            # Named scorers can request weights by default. Exercise an unset request.
            scoring=get_scorer("neg_log_loss").set_score_request(sample_weight=None),
            l1_ratios=(0.0,),
            **_LEGACY_ATTRIBUTES,
        )
        cv.set_fit_request(sample_weight=True)
        candidate = Pipeline([("outer", Pipeline([("cv", cv)]))]) if nested else cv
        ensemble = SuperLearner(
            library=[("spy", _Spy()), ("cv", candidate)],
            task="classification",
            n_folds=2,
            random_state=7139,
        )
        with pytest.raises(FitRoutingError, match="sample_weight") as error:
            ensemble.fit(x, y, weights)
        assert isinstance(error.value.__cause__, UnsetMetadataPassedError)
        with pytest.raises(FitRoutingError, match="sample_weight"):
            validate_weighted_fit(
                ensemble, task="classification", groups=False, required="ordinary"
            )

        explicit = get_scorer("neg_log_loss").set_score_request(sample_weight=False)
        cv.set_params(scoring=explicit)
        ensemble.set_params(library=[("cv", candidate)])
        ensemble.fit(x, y, weights)
        assert ensemble.learner_names_ == ("cv",)
        assert explicit.get_metadata_routing().score.requests["sample_weight"] is False


class _LateRoutingFailure(LogisticRegression):
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        raise UnsetMetadataPassedError(
            message="unset inside candidate",
            unrequested_params={"sample_weight": sample_weight},
            routed_params={},
        )


def test_native_routing_error_escapes_nested_candidate_catch() -> None:
    nested = SuperLearner(library=[LogisticRegression(), _LateRoutingFailure()], n_folds=2)
    ensemble = SuperLearner(library=[LogisticRegression(), nested], n_folds=2)
    with pytest.raises(FitRoutingError, match="unset inside candidate") as error:
        ensemble.fit(np.ones((120, 1)), np.arange(120) % 2)
    assert isinstance(error.value.__cause__, UnsetMetadataPassedError)

"""A change of worker must not change which consumers receive weights."""

import numpy as np
import pytest
from sklearn import config_context, get_config
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cleverly.learners import SuperLearner, _keeping
from cleverly.learners._fitting import FitRoutingError, fit_learner
from cleverly.utils.parallel import _with_routing, map_parallel

X = np.arange(16.0).reshape(-1, 1)
Y = np.sin(X[:, 0])
W = np.linspace(0.15, 2.3, len(Y)) ** 2
TEST = np.array([[1.5], [16.5]])


def _candidate(request=True):
    with config_context(enable_metadata_routing=True):
        return Pipeline(
            [
                ("scale", StandardScaler().set_fit_request(sample_weight=True)),
                ("model", Ridge(alpha=7).set_fit_request(sample_weight=request)),
            ]
        )


def _direct(train, test, routing):
    scale = StandardScaler().fit(X[train], sample_weight=W[train] if routing else None)
    ridge = Ridge(alpha=7).fit(scale.transform(X[train]), Y[train], sample_weight=W[train])
    return scale.mean_, scale.var_, ridge.predict(scale.transform(test))


def _task(index):
    with _keeping.kept_as(nuisance=f"model-{index}", role="outcome"), _keeping.in_sample():
        try:
            fit = fit_learner(_candidate(index == 0), X, Y, W)
        except FitRoutingError as exc:
            return get_config()["enable_metadata_routing"], str(exc)
        return get_config()["enable_metadata_routing"], (
            fit[0].mean_,
            fit[0].var_,
            fit.predict(TEST),
        )


@pytest.mark.parametrize("routing", [False, True])
@pytest.mark.parametrize("prefer", ["threads", "processes"])
@pytest.mark.parametrize("keep", [False, True])
def test_worker_fit(routing, prefer, keep):
    expected = _direct(slice(None), TEST, routing)
    assert np.max(np.abs(expected[-1] - _direct(slice(None), TEST, not routing)[-1])) > 1e-5
    for jobs in (1, 2):
        owner = object()
        with (
            config_context(enable_metadata_routing=routing),
            _keeping.keeping(owner, keep),
            _keeping.draw(None, owner) as draw,
        ):
            results = map_parallel(_task, [0, 1], n_jobs=jobs, prefer=prefer, hand_threads=keep)
            assert get_config()["enable_metadata_routing"] is routing
        assert (draw is not None and draw.learners is not None) == keep
        for index, (mode, result) in enumerate(results):
            assert mode is routing
            if routing and index == 1:
                assert "Cannot route sample_weight to the final fit at model" in result
            else:
                for actual, target in zip(result, expected, strict=True):
                    np.testing.assert_allclose(actual, target, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("routing", [False, True])
def test_candidate_fold_workers(routing):
    with config_context(enable_metadata_routing=routing):
        learner = SuperLearner(
            library=[_candidate()], task="regression", n_folds=2, random_state=7139, n_jobs=2
        )
        fitted = fit_learner(learner, X, Y, W)
        for train, test in fitted.folds_:
            expected = _direct(train, X[test], routing)[-1]
            np.testing.assert_allclose(fitted.cv_predictions_[test, 0], expected, atol=1e-10)


def _sentinel(prior):
    def inspect_mode(fail):
        assert get_config()["enable_metadata_routing"] is not prior
        if fail:
            raise RuntimeError("worker error")

    with config_context(enable_metadata_routing=prior):
        _with_routing(not prior, inspect_mode, False)
        assert get_config()["enable_metadata_routing"] is prior
        with pytest.raises(RuntimeError, match="worker error"):
            _with_routing(not prior, inspect_mode, True)
        return get_config()["enable_metadata_routing"]


@pytest.mark.parametrize("prefer", ["threads", "processes"])
def test_worker_restoration(prefer):
    assert map_parallel(_sentinel, [True, False], n_jobs=2, prefer=prefer) == [True, False]

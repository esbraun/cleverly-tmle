"""Fit arguments must survive nesting with their original values and order."""

import numpy as np
import pytest
from sklearn import config_context, get_config
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cleverly.exceptions import MethodConfigurationError
from cleverly.learners._fitting import (
    accepts_groups,
    accepts_units,
    fit_learner,
    names_sample_weight,
    supports_sample_weight,
)
from cleverly.learners.screeners import ScreenMask, _ScreenPipeline

X = np.array([[1.0], [2.0], [4.0], [7.0]])
Y = np.array([0, 1, 0, 1])
VECTORS = {
    "sample_weight": np.array([0.7, 1.8, 0.3, 2.6]),
    "groups": np.array([3, 3, 1, 2]),
    "units": np.array([8, 7, 9, 9]),
}


class _Record(BaseEstimator):
    calls = 0

    def fit(self, X, y, sample_weight=None, groups=None, units=None):
        type(self).calls += 1
        self.received_ = {"sample_weight": sample_weight, "groups": groups, "units": units}
        return self


class _Sink(BaseEstimator):
    def fit(self, X, y, **kwargs):
        self.received_ = kwargs
        return self


def _screen(model):
    return _ScreenPipeline([("screen", ScreenMask(np.array([True]))), ("model", model)])


@pytest.mark.parametrize("routing", [False, True])
def test_deep_vectors(routing):
    with config_context(enable_metadata_routing=routing):
        leaf = _Record()
        if routing:
            leaf.set_fit_request(**dict.fromkeys(VECTORS, True))
        model = _screen(Pipeline([("first", Pipeline([("last", leaf)]))]))
        assert names_sample_weight(model) and accepts_groups(model) and accepts_units(model)
        fitted = fit_learner(model, X, Y, **VECTORS)
        for key, value in VECTORS.items():
            np.testing.assert_array_equal(fitted[-1][-1][-1].received_[key], value)
        assert not hasattr(leaf, "received_")


@pytest.mark.parametrize("routing", [False, True])
def test_screen_bare(routing):
    with config_context(enable_metadata_routing=routing):
        for leaf in (_Record(), _Sink()):
            model = _screen(leaf)
            assert supports_sample_weight(model)
            explicit = isinstance(leaf, _Record)
            assert (
                names_sample_weight(model)
                == accepts_groups(model)
                == accepts_units(model)
                == explicit
            )
            fitted = fit_learner(model, X, Y, **VECTORS)
            expected = VECTORS if explicit else {"sample_weight": VECTORS["sample_weight"]}
            assert fitted[-1].received_.keys() == expected.keys()
            for key, value in expected.items():
                np.testing.assert_array_equal(fitted[-1].received_[key], value)
        assert leaf.get_metadata_routing().fit.requests == {}


class _Reverse(BaseEstimator):
    calls = 0

    def fit(self, X, y=None):
        type(self).calls += 1
        self.fitted_ = True
        return self

    def transform(self, X):
        return X[::-1] if X.ndim == 1 else X


@pytest.mark.parametrize("key", VECTORS)
@pytest.mark.parametrize("inner", [False, True])
def test_transform_input_would_reverse_metadata(key, inner):
    with config_context(enable_metadata_routing=True):
        leaf = _Record().set_fit_request(**dict.fromkeys(VECTORS, True))
        child = Pipeline(
            [("reverse", _Reverse()), ("leaf", leaf)], transform_input=[key] if inner else None
        )
        model = Pipeline(
            [("reverse", _Reverse()), ("child", child)], transform_input=None if inner else [key]
        )
        direct = model.fit(X, Y, **VECTORS)
        np.testing.assert_array_equal(direct[-1][-1].received_[key], VECTORS[key][::-1])
        _Record.calls = _Reverse.calls = 0
        step = "leaf" if inner else "child"
        with pytest.raises(MethodConfigurationError, match=f"transform {key} before step {step}"):
            fit_learner(model, X, Y, **VECTORS)
        assert _Record.calls == _Reverse.calls == 0
        (child if inner else model).transform_input = ["other"]
        fitted = fit_learner(model, X, Y, **VECTORS)
        np.testing.assert_array_equal(fitted[-1][-1].received_[key], VECTORS[key])


def test_nested_transformer_uses_aliased_argument():
    class Consumer(_Reverse):
        def fit_transform(self, X, y=None, **kwargs):
            return self.fit(X, y, **kwargs).transform(X)

        def fit(self, X, y=None, auxiliary=None):
            return super().fit(X, y)

    with config_context(enable_metadata_routing=True):
        middle = Pipeline(
            [("first", _Reverse()), ("uses", Consumer().set_fit_request(auxiliary="groups"))],
            transform_input=["auxiliary"],
        )
        model = Pipeline([("middle", middle), ("last", _Record().set_fit_request(groups=True))])
        _Reverse.calls = _Record.calls = 0
        with pytest.raises(
            MethodConfigurationError, match="middle would transform groups before step uses"
        ):
            fit_learner(model, X, Y, groups=VECTORS["groups"])
        assert _Record.calls == _Reverse.calls == 0


@pytest.mark.parametrize("request_state", [False, None, "alias"])
def test_scaler_request_does_not_suffice(request_state):
    with config_context(enable_metadata_routing=True):
        leaf = _Record().set_fit_request(sample_weight=request_state)
        scaler = StandardScaler().set_fit_request(sample_weight=True)
        model = Pipeline([("scale", scaler), ("last", leaf)])
        _Record.calls = 0
        with pytest.raises(
            MethodConfigurationError, match=r"Cannot route sample_weight .*last"
        ) as error:
            fit_learner(model, X, Y, VECTORS["sample_weight"])
        assert error.value.__cause__ is not None
        assert leaf.get_metadata_routing().fit.requests["sample_weight"] == request_state
        assert _Record.calls == 0 and get_config()["enable_metadata_routing"]
        if request_state is not None:
            with pytest.raises(
                MethodConfigurationError, match=r"Cannot route sample_weight .*model"
            ):
                fit_learner(_screen(leaf), X, Y, VECTORS["sample_weight"])


def test_leaf_failure_is_not_retried():
    class Broken(BaseEstimator):
        calls = 0

        def fit(self, X, y, sample_weight=None):
            type(self).calls += 1
            raise TypeError("failure inside fit")

    with config_context(enable_metadata_routing=True):
        with pytest.raises(TypeError, match="failure inside fit"):
            fit_learner(_screen(Broken()), X, Y, VECTORS["sample_weight"])
        assert Broken.calls == 1


def test_positional_only_and_passthrough_do_not_claim_support():
    class Positional(BaseEstimator):
        def fit(self, X, y, sample_weight=None, groups=None, units=None, /):
            return self

    for step in (Positional(), "passthrough", None):
        model = Pipeline([("invalid", step)])
        assert not supports_sample_weight(model) and not names_sample_weight(model)
        assert not accepts_groups(model) and not accepts_units(model)
    with pytest.raises(MethodConfigurationError, match="final step invalid"):
        fit_learner(model, X, Y, **VECTORS)


def test_intermediate_passthrough_is_a_valid_transformer():
    with config_context(enable_metadata_routing=False):
        child = Pipeline([("first", StandardScaler()), ("last", "passthrough")])
        model = Pipeline([("preprocess", child), ("final", _Record())])
        fitted = fit_learner(model, X, Y, **VECTORS)
        for key, value in VECTORS.items():
            np.testing.assert_array_equal(fitted[-1].received_[key], value)
        child.transform_input = ["groups"]
        with pytest.raises(MethodConfigurationError, match="transform_input"):
            fit_learner(model, X, Y, **VECTORS)


@pytest.mark.parametrize("error", [TypeError, ValueError])
def test_unavailable_fit_property_claims_no_support(error):
    class Unavailable:
        @property
        def fit(self):
            raise error("fit is unavailable")

    model = Unavailable()
    assert not supports_sample_weight(model) and not names_sample_weight(model)
    assert not accepts_groups(model) and not accepts_units(model)


@pytest.mark.parametrize("configured", [None, [], (), ("X_val",), ["X_val"], ["sample_weight"]])
def test_routing_off_matches_native_transform_input(configured):
    with config_context(enable_metadata_routing=False):
        model = Pipeline([("leaf", _Record())], transform_input=configured)
        weights = VECTORS["sample_weight"]
        try:
            model.fit(X, Y, leaf__sample_weight=weights)
        except ValueError as error:
            assert "transform_input" in str(error)
            with pytest.raises(MethodConfigurationError, match="transform_input"):
                fit_learner(model, X, Y, weights)
        else:
            fitted = fit_learner(model, X, Y, weights)
            np.testing.assert_array_equal(fitted[-1].received_["sample_weight"], weights)

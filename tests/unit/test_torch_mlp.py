"""The PyTorch perceptrons of roadmap X94 part (a): contract, seeding, weights and fit.

Each property that can hold by accident has a control that breaks it: two seeds must differ, a
weight must move the fit, and the validation rows must be drawn from the rows passed to ``fit``.
"""

from __future__ import annotations

import pickle
import sys

import cloudpickle
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression

from cleverly.learners import SuperLearner, set_thread_limit
from cleverly.learners._fitting import seed_unset, supports_sample_weight
from cleverly.learners.torch import TorchMLPClassifier, TorchMLPRegressor
from cleverly.learners.torch._core import validation_split
from tests.unit._torch_support import import_torch

pytestmark = pytest.mark.torch
torch = import_torch()

SMALL = {"hidden": (16,), "max_epochs": 30, "patience": 5}


def _regression(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(n, 3))
    y = x[:, 0] * x[:, 1] + np.cos(np.pi * x[:, 2]) + 0.2 * rng.normal(size=n)
    return x, y


def _classification(n: int = 400, seed: int = 0, classes: int = 2) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(n, 3))
    score = x[:, 0] * x[:, 1] + 0.5 * x[:, 2] + 0.3 * rng.normal(size=n)
    edges = np.quantile(score, np.linspace(0, 1, classes + 1)[1:-1])
    return x, np.digitize(score, edges)


class TestSeeding:
    def test_one_seed_gives_bitwise_equal_fits(self) -> None:
        x, y = _regression()
        first = TorchMLPRegressor(**SMALL, random_state=3).fit(x, y)
        np.random.seed(11)  # noqa: NPY002 - the global generator a fit must not read
        torch.manual_seed(99)
        second = TorchMLPRegressor(**SMALL, random_state=3).fit(x, y)
        assert np.array_equal(first.predict(x), second.predict(x))

    def test_two_seeds_differ(self) -> None:
        x, y = _regression()
        first = TorchMLPRegressor(**SMALL, random_state=3).fit(x, y)
        second = TorchMLPRegressor(**SMALL, random_state=4).fit(x, y)
        assert not np.array_equal(first.predict(x), second.predict(x))

    def test_the_caller_random_state_and_threads_are_untouched(self) -> None:
        x, y = _regression()
        torch.manual_seed(5)
        expected = torch.rand(3)
        threads = torch.get_num_threads()
        torch.manual_seed(5)
        TorchMLPRegressor(**SMALL, random_state=3).fit(x, y)
        assert torch.equal(torch.rand(3), expected)
        assert torch.get_num_threads() == threads

    def test_training_runs_at_the_thread_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from cleverly.learners.torch import _core, mlp

        seen: list[int] = []
        original = _core.train

        def spy(*args: object, **kwargs: object) -> object:
            seen.append(torch.get_num_threads())
            return original(*args, **kwargs)

        monkeypatch.setattr(mlp, "train", spy)
        x, y = _regression()
        set_thread_limit(2)
        try:
            TorchMLPRegressor(**SMALL, random_state=3).fit(x, y)
        finally:
            set_thread_limit(1)
        assert seen == [2]

    def test_unset_seed_takes_the_enclosing_seed(self) -> None:
        seeded = seed_unset(TorchMLPClassifier(), 17)
        assert seeded.random_state == 17
        assert seed_unset(TorchMLPClassifier(random_state=2), 17).random_state == 2


class TestContract:
    def test_clone_and_params_round_trip(self) -> None:
        model = TorchMLPRegressor(hidden=(8, 4), lr=0.01, random_state=1)
        copy = clone(model)
        assert copy.get_params() == model.get_params()
        copy.set_params(hidden=(5,))
        assert copy.hidden == (5,)

    @pytest.mark.parametrize("dumps", [pickle.dumps, cloudpickle.dumps])
    def test_a_fitted_learner_pickles(self, dumps: object) -> None:
        x, y = _classification()
        model = TorchMLPClassifier(**SMALL, random_state=0).fit(x, y)
        restored = pickle.loads(dumps(model))  # type: ignore[operator]
        assert np.array_equal(restored.predict_proba(x), model.predict_proba(x))

    def test_fit_names_sample_weight(self) -> None:
        assert supports_sample_weight(TorchMLPRegressor())
        assert supports_sample_weight(TorchMLPClassifier())

    def test_probabilities_follow_classes(self) -> None:
        x, y = _classification(classes=3)
        labels = np.array(["c", "a", "b"])[y]
        model = TorchMLPClassifier(**SMALL, random_state=0).fit(x, labels)
        proba = model.predict_proba(x)
        assert list(model.classes_) == ["a", "b", "c"]
        assert proba.shape == (x.shape[0], 3)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-12)
        assert set(model.predict(x)) <= {"a", "b", "c"}

    def test_one_class_predicts_that_class(self) -> None:
        x, _ = _classification()
        model = TorchMLPClassifier(**SMALL).fit(x, np.ones(x.shape[0], dtype=int))
        assert model.predict_proba(x[:4]).shape == (4, 1)
        assert list(model.predict(x[:4])) == [1, 1, 1, 1]

    def test_refuses_bad_settings(self) -> None:
        x, y = _regression()
        with pytest.raises(ValueError, match="hidden"):
            TorchMLPRegressor(hidden=()).fit(x, y)
        with pytest.raises(ValueError, match="validation_fraction"):
            TorchMLPRegressor(validation_fraction=1.0).fit(x, y)
        with pytest.raises(ValueError, match="sample_weight"):
            TorchMLPRegressor().fit(x, y, sample_weight=-np.ones(x.shape[0]))


class TestWeights:
    def test_integer_weights_equal_duplicated_rows(self) -> None:
        # Full batches and no validation: each epoch is one gradient step on the weighted mean
        # loss, which an integer weight and a duplicated row give alike.
        x, y = _regression(n=60)
        weights = np.tile([1.0, 2.0, 3.0], 20)
        settings = {
            "hidden": (8,),
            "max_epochs": 15,
            "batch_size": 1000,
            "validation_fraction": 0.0,
            "random_state": 0,
        }
        weighted = TorchMLPRegressor(**settings).fit(x, y, sample_weight=weights)
        repeat = weights.astype(int)
        duplicated = TorchMLPRegressor(**settings).fit(
            np.repeat(x, repeat, 0), np.repeat(y, repeat)
        )
        np.testing.assert_allclose(weighted.predict(x), duplicated.predict(x), rtol=1e-4, atol=1e-5)

    def test_a_weight_moves_the_fit(self) -> None:
        x, y = _regression(n=60)
        settings = {"hidden": (8,), "max_epochs": 15, "validation_fraction": 0.0, "random_state": 0}
        plain = TorchMLPRegressor(**settings).fit(x, y)
        weights = np.ones(60)
        weights[:30] = 0.0
        tilted = TorchMLPRegressor(**settings).fit(x, y, sample_weight=weights)
        assert np.max(np.abs(plain.predict(x) - tilted.predict(x))) > 1e-3


class TestEarlyStopping:
    def test_validation_rows_come_from_the_fit_rows(self) -> None:
        held = validation_split(100, 0.2, np.random.default_rng(0))[1]
        assert held.size == 20 and held.max() < 100
        assert validation_split(30, 0.2, np.random.default_rng(0))[1].size == 0

    def test_stratified_split_keeps_every_class_in_training(self) -> None:
        strata = np.array([0] * 98 + [1] * 2)
        train_rows, held = validation_split(100, 0.2, np.random.default_rng(0), strata=strata)
        assert 1 in strata[train_rows]
        assert held.size > 0

    def test_the_best_epoch_is_kept(self) -> None:
        # A pure-noise target: the validation loss is lowest early and rises as the fit memorizes.
        rng = np.random.default_rng(0)
        x, y = rng.normal(size=(120, 3)), rng.normal(size=120)
        model = TorchMLPRegressor(hidden=(128, 128), lr=0.01, patience=5, random_state=0).fit(x, y)
        record = model.training_record
        assert record.n_epochs < 500
        assert record.best_epoch == int(np.argmin(record.validation_loss)) + 1
        assert record.n_epochs - record.best_epoch == 5


class TestFit:
    def test_it_learns_an_interaction_a_linear_model_misses(self) -> None:
        x, _ = _regression(n=4000, seed=1)
        truth = x[:, 0] * x[:, 1] + np.cos(np.pi * x[:, 2])
        y = truth + 0.2 * np.random.default_rng(2).normal(size=x.shape[0])
        network = TorchMLPRegressor(random_state=0).fit(x, y)
        linear = LinearRegression().fit(x, y)
        network_error = np.mean((network.predict(x) - truth) ** 2)
        linear_error = np.mean((linear.predict(x) - truth) ** 2)
        assert network_error < 0.2 * linear_error

    def test_a_super_learner_candidate(self) -> None:
        x, y = _classification(n=600)
        library = [("mlp", TorchMLPClassifier(**SMALL, random_state=0)), ("logit", _logit())]
        ensemble = SuperLearner(library=library, random_state=0)
        ensemble.fit(x, y)
        assert "mlp" in ensemble.diagnostics_.names


def _logit() -> object:
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(max_iter=1000)


def test_fit_without_torch_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    model = TorchMLPRegressor()
    with pytest.raises(ImportError, match=r"cleverly\[torch\]"):
        model.fit(*_regression(n=20))


def test_thread_limit_disabled_leaves_torch_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    x, y = _regression()
    set_thread_limit(None)
    try:
        before = torch.get_num_threads()
        TorchMLPRegressor(**SMALL, random_state=0).fit(x, y)
        assert torch.get_num_threads() == before
    finally:
        set_thread_limit(1)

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

    @pytest.mark.parametrize("learner", [TorchMLPRegressor, TorchMLPClassifier])
    def test_the_defaults_are_the_tuned_configuration(self, learner: type) -> None:
        # The configuration chosen on the development laws and stated in the docstrings and in
        # docs/technical-reference/nuisance-learners.md, whose measured limits cite the run that checked it.
        params = learner().get_params()
        assert {key: params[key] for key in params if key != "random_state"} == {
            "hidden": (64, 64),
            "activation": "silu",
            "lr": 3e-3,
            "weight_decay": 1e-4,
            "batch_size": 128,
            "max_epochs": 500,
            "patience": 40,
            "validation_fraction": 0.2,
            # The access hooks, each at the value that keeps the shipped fit (test_torch_hooks.py).
            "module": None,
            "param_groups": None,
            "optimizer": None,
            "lr_scheduler": None,
            "lr_scheduler_interval": "epoch",
            "train_step": None,
            "train_fn": None,
            "keep_optimizer_state": False,
            "predict_batch_size": None,
        }

    @pytest.mark.parametrize("learner", [TorchMLPRegressor, TorchMLPClassifier])
    def test_predictions_use_the_fitted_activation(self, learner: type) -> None:
        # Changing the parameter after a fit must not change the fitted network's forward pass.
        x, y = _regression() if learner is TorchMLPRegressor else _classification()
        model = learner(**SMALL, activation="silu", random_state=0).fit(x, y)
        method = model.predict if learner is TorchMLPRegressor else model.predict_proba
        before = method(x)
        model.set_params(activation="relu")
        assert model.activation_ == "silu"
        assert np.array_equal(method(x), before)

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

    @pytest.mark.parametrize("setting", [{"activation": "tanh"}, {"hidden": ()}, {"patience": 0}])
    def test_one_class_checks_the_settings(self, setting: dict[str, object]) -> None:
        # The one-class return trains nothing, but it still refuses a setting a fit would.
        x, _ = _classification()
        with pytest.raises(ValueError, match=next(iter(setting))):
            TorchMLPClassifier(**setting).fit(x, np.ones(x.shape[0], dtype=int))  # type: ignore[arg-type]

    def test_refuses_bad_settings(self) -> None:
        x, y = _regression()
        with pytest.raises(ValueError, match="hidden"):
            TorchMLPRegressor(hidden=()).fit(x, y)
        with pytest.raises(ValueError, match="activation"):
            TorchMLPRegressor(activation="tanh").fit(x, y)
        with pytest.raises(ValueError, match="validation_fraction"):
            TorchMLPRegressor(validation_fraction=1.0).fit(x, y)
        with pytest.raises(ValueError, match="batch_size"):
            TorchMLPRegressor(batch_size=0).fit(x, y)
        with pytest.raises(ValueError, match="max_epochs"):
            TorchMLPRegressor(max_epochs=0).fit(x, y)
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

    @pytest.mark.parametrize("seed", [0, 1, 2])
    @pytest.mark.parametrize("kind", ["regressor", "classifier"])
    def test_zero_weights_and_a_one_row_batch_train(self, seed: int, kind: str) -> None:
        # 1,601 rows leave a one-row last batch; with 30% zero weights some batch holds only
        # zero weights. Each batch shares one normalizer, so such a batch adds nothing, where a
        # per-batch weight sum of zero gave NaN weights (review B1).
        x, y = (
            _regression(n=1601, seed=seed) if kind == "regressor" else _classification(1601, seed)
        )
        weights = np.ones(x.shape[0])
        weights[np.random.default_rng(seed).random(x.shape[0]) < 0.3] = 0.0
        learner = TorchMLPRegressor if kind == "regressor" else TorchMLPClassifier
        model = learner(hidden=(16,), max_epochs=20, patience=50, random_state=seed)
        model.fit(x, y, sample_weight=weights)
        output = model.predict(x) if kind == "regressor" else model.predict_proba(x)
        assert np.all(np.isfinite(output))
        assert np.all(np.isfinite(model.training_record.validation_loss))
        losses = model.training_record.train_loss
        assert losses[-1] < losses[0]

    def test_an_all_zero_batch_adds_no_step(self) -> None:
        # The control: rows whose weight is zero, kept in the fit, leave the weights where a fit
        # without them puts them, on full batches and no validation split.
        x, y = _regression(n=60)
        settings = {
            "hidden": (8,),
            "max_epochs": 10,
            "batch_size": 1000,
            "validation_fraction": 0.0,
            "random_state": 0,
        }
        weights = np.r_[np.ones(40), np.zeros(20)]
        kept = TorchMLPRegressor(**settings).fit(x, y, sample_weight=weights)
        dropped = TorchMLPRegressor(**settings).fit(x[:40], y[:40])
        assert not np.allclose(kept.x_centre_, 0.0)
        np.testing.assert_allclose(kept.predict(x), dropped.predict(x), rtol=1e-4, atol=1e-5)

    def test_the_batches_of_an_epoch_give_the_weighted_mean_loss(self) -> None:
        from cleverly.learners.torch._core import mini_batch_loss

        rng = np.random.default_rng(0)
        losses = torch.as_tensor(rng.exponential(size=1001))
        weights = torch.as_tensor(rng.exponential(size=1001) * (rng.random(1001) > 0.3))
        mean_weight = float(weights.sum()) / 1001
        order = torch.as_tensor(rng.permutation(1001))
        total = 0.0
        for start in range(0, 1001, 64):
            rows = order[start : start + 64]
            total += float(mini_batch_loss(losses[rows], weights[rows], mean_weight)) * rows.numel()
        expected = float((losses * weights).sum() / weights.sum())
        assert total / 1001 == pytest.approx(expected, rel=1e-12)
        # The control: each batch normalized by its own weight sum is biased on the same batches.
        own = sum(
            float((losses[rows] * weights[rows]).sum() / weights[rows].sum()) * rows.numel()
            for rows in (order[start : start + 64] for start in range(0, 1001, 64))
        )
        assert own / 1001 != pytest.approx(expected, rel=1e-6)

    def test_validation_rows_carry_weight(self) -> None:
        weights = np.r_[np.zeros(80), np.ones(120)]
        train_rows, held = validation_split(200, 0.2, np.random.default_rng(0), weights=weights)
        assert held.size == 24 and np.all(weights[held] > 0)
        assert np.all(weights[train_rows[train_rows < 80]] == 0) and train_rows.size == 176
        # The control: the unweighted split holds zero-weight rows on this seed.
        unweighted = validation_split(200, 0.2, np.random.default_rng(0))[1]
        assert np.any(weights[unweighted] == 0)

    def test_the_fit_holds_only_weighted_rows_for_validation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from cleverly.learners.torch import mlp

        held: list[np.ndarray] = []
        original = mlp.validation_split

        def spy(*args: object, **kwargs: object) -> tuple[np.ndarray, np.ndarray]:
            split = original(*args, **kwargs)  # type: ignore[arg-type]
            held.append(split[1])
            return split

        monkeypatch.setattr(mlp, "validation_split", spy)
        x, y = _regression(n=400, seed=3)
        weights = np.zeros(400)
        weights[:100] = 1.0
        model = TorchMLPRegressor(hidden=(16,), max_epochs=40, patience=5, random_state=0)
        model.fit(x, y, sample_weight=weights)
        assert held[0].size == 20 and np.all(weights[held[0]] > 0)
        losses = np.asarray(model.training_record.validation_loss)
        assert losses.size > 0 and np.all(losses > 0)
        # The control: the split that ignores the weights holds zero-weight rows on this law.
        ignored = original(400, 0.2, np.random.default_rng(0))[1]
        assert np.any(weights[ignored] == 0)


class TestHeldOutRows:
    def test_a_held_out_target_moves_no_fold_fit(self) -> None:
        from cleverly.estimators._nuisance import cross_fit_predictions
        from cleverly.learners import make_folds

        x, y = _regression(n=300)
        folds = make_folds(300, 3, random_state=0)
        held = next(iter(folds))[1]
        flipped = y.copy()
        flipped[held[0]] = flipped[held[0]] + 25.0

        def fit(target: np.ndarray) -> np.ndarray:
            predictions, _ = cross_fit_predictions(
                TorchMLPRegressor(**SMALL, random_state=0),
                x,
                target,
                np.ones(300),
                folds,
                task="regression",
                predict_designs={"x": x},
            )
            return predictions["x"]

        base, moved = fit(y), fit(flipped)
        # The fold that holds the row out predicts it, and its held-out rows, unchanged.
        assert np.array_equal(base[held], moved[held])
        # Witness: the other folds trained on the row, so their predictions move.
        others = np.setdiff1d(np.arange(300), held)
        assert not np.array_equal(base[others], moved[others])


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

    @pytest.mark.parametrize(("activation", "kind"), [("silu", "SiLU"), ("relu", "ReLU")])
    def test_the_numpy_forward_pass_is_the_trained_module(
        self, monkeypatch: pytest.MonkeyPatch, activation: str, kind: str
    ) -> None:
        from cleverly.learners.torch import mlp

        captured: list[object] = []
        original = mlp.train

        def keep(*args: object, **kwargs: object) -> object:
            captured.append(args[1])
            return original(*args, **kwargs)

        monkeypatch.setattr(mlp, "train", keep)
        x, y = _classification(classes=3)
        model = TorchMLPClassifier(**SMALL, activation=activation, random_state=0).fit(x, y)
        module = captured[0]
        assert {type(block).__name__ for block in module} == {"Linear", kind}  # type: ignore[attr-defined]
        scaled = torch.as_tensor((x - model.x_centre_) / model.x_scale_, dtype=torch.float32)
        with torch.no_grad():
            logits = module(scaled).double()  # type: ignore[operator]
        expected = torch.softmax(logits, dim=1).numpy()
        np.testing.assert_allclose(model.predict_proba(x), expected, rtol=1e-5, atol=1e-6)

    def test_ltmle_with_a_network_censoring_learner(self) -> None:
        from sklearn.linear_model import LinearRegression, LogisticRegression

        from cleverly.longitudinal import LTMLE

        frame, roles = _longitudinal_panel()
        fit = LTMLE(
            {"always": 1, "never": 0},
            n_folds=2,
            outcome_learner=LogisticRegression(),
            pseudo_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            censoring_learner=TorchMLPClassifier(**SMALL, random_state=0),
            random_state=0,
        ).fit(frame, **roles)
        assert all(np.isfinite(estimate.psi) for estimate in fit.estimates.values())

    def test_a_super_learner_candidate(self) -> None:
        x, y = _classification(n=600)
        library = [("mlp", TorchMLPClassifier(**SMALL, random_state=0)), ("logit", _logit())]
        ensemble = SuperLearner(library=library, random_state=0)
        ensemble.fit(x, y)
        assert "mlp" in ensemble.diagnostics_.names


def _longitudinal_panel(n: int = 400, nodes: int = 2) -> tuple[object, dict[str, object]]:
    import pandas as pd

    rng = np.random.default_rng(0)
    frame: dict[str, object] = {"W1": rng.uniform(-1, 1, n), "W2": rng.uniform(-1, 1, n)}
    alive = np.ones(n, dtype=bool)
    for t in range(1, nodes + 1):
        kept = rng.random(n) > 0.1
        frame[f"L{t}"] = np.where(alive, rng.normal(size=n), np.nan)
        frame[f"A{t}"] = np.where(alive, rng.binomial(1, 0.5, n), np.nan)
        frame[f"C{t}"] = np.where(alive, kept.astype(float), np.nan)
        observed = alive & kept
        event = rng.random(n) < 0.15
        frame[f"Y{t}"] = np.where(observed, event.astype(float), np.nan)
        alive = observed & ~event
    times = range(1, nodes + 1)
    roles = {
        "treatment": [f"A{t}" for t in times],
        "baseline": ["W1", "W2"],
        "censoring": [f"C{t}" for t in times],
        "time_varying": [[f"L{t}"] for t in times],
        "outcome": [f"Y{t}" for t in times],
    }
    return pd.DataFrame(frame), roles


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

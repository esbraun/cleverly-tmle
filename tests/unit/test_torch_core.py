"""The PyTorch training core of roadmap X94 part (a): seeding, hooks, refusals and pickling.

The package ships no learner on the core, so these tests drive it through the minimal regressor
of ``tests/unit/_torch_core_learner.py``.  Each property that can hold by accident has a control
that breaks it: two seeds must differ, a weight must move the fit, a hook must act, and the
seeded fork of torch's global generator must be what keeps the caller's state.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import pickle
import sys
from typing import Any

import cloudpickle
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cleverly.learners import SuperLearner, set_thread_limit
from cleverly.learners.torch import ModuleSpec, TrainingData, TrainingRecord, TrainStep
from cleverly.learners.torch._core import (
    PackedHooks,
    generator_for,
    linear_layer,
    live_torch_object,
    mini_batch_loss,
    nested_learners,
    require_torch,
    resolve_seed,
    train,
    validation_split,
)
from tests.unit import _torch_core_learner as helper
from tests.unit._torch_core_learner import WIDTH, CoreRegressor
from tests.unit._torch_support import import_torch

pytestmark = pytest.mark.torch
torch = import_torch()


def _regression(n: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(n, 3))
    y = x[:, 0] * x[:, 1] + np.cos(np.pi * x[:, 2]) + 0.2 * rng.normal(size=n)
    return x, y


def _zero_weights(n: int = 300) -> np.ndarray:
    weights = np.random.default_rng(5).uniform(0.0, 2.0, size=n)
    weights[:30] = 0.0
    return weights


def _initial(seed: int) -> tuple[list[np.ndarray], Any]:
    """The default network's initial weights at ``seed``, and the generator after drawing them."""
    generator = generator_for(torch, seed)
    layers = [linear_layer(torch, 3, WIDTH, generator), linear_layer(torch, WIDTH, 1, generator)]
    return [layer.weight.detach().numpy().copy() for layer in layers], generator


def _weights(model: CoreRegressor) -> list[np.ndarray]:
    return [model.state_["0.weight"], model.state_["2.weight"]]


class Rowwise(torch.nn.Module):
    """A user module that acts on each row separately."""

    def __init__(self, spec: ModuleSpec, generator: Any, width: int = 8) -> None:
        super().__init__()
        self.first = linear_layer(torch, spec.n_inputs, width, generator)
        self.last = linear_layer(torch, width, spec.n_outputs, generator)

    def forward(self, x: Any) -> Any:
        return self.last(torch.tanh(self.first(x)))


class Centred(Rowwise):
    """A user module that reads its batch: it centres each column on the batch mean."""

    def forward(self, x: Any) -> Any:
        return super().forward(x - x.mean(0, keepdim=True))


def rowwise(spec: ModuleSpec, generator: Any) -> Any:
    return Rowwise(spec, generator)


def _global(spec: ModuleSpec, generator: Any) -> Any:
    """A factory whose ``nn.Linear`` initialization draws from torch's global generator."""
    return torch.nn.Sequential(
        torch.nn.Linear(spec.n_inputs, 8), torch.nn.Tanh(), torch.nn.Linear(8, spec.n_outputs)
    )


class TestSeeding:
    def test_one_seed_gives_bitwise_equal_fits(self) -> None:
        x, y = _regression()
        first = CoreRegressor(random_state=3).fit(x, y)
        np.random.seed(11)  # noqa: NPY002 - the global generator a fit must not read
        torch.manual_seed(99)
        second = CoreRegressor(random_state=3).fit(x, y)
        assert np.array_equal(first.predict(x), second.predict(x))

    def test_two_seeds_differ(self) -> None:
        x, y = _regression()
        first = CoreRegressor(random_state=3).fit(x, y)
        second = CoreRegressor(random_state=4).fit(x, y)
        assert not np.array_equal(first.predict(x), second.predict(x))

    def test_the_caller_random_state_and_threads_are_untouched(self) -> None:
        torch.manual_seed(5)
        expected = torch.rand(3)
        threads = torch.get_num_threads()
        torch.manual_seed(5)
        CoreRegressor(random_state=3).fit(*_regression())
        assert torch.equal(torch.rand(3), expected)
        assert torch.get_num_threads() == threads

    def test_training_runs_at_the_thread_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[int] = []
        original = helper.train

        def spy(*args: Any, **kwargs: Any) -> Any:
            seen.append(torch.get_num_threads())
            return original(*args, **kwargs)

        monkeypatch.setattr(helper, "train", spy)
        set_thread_limit(2)
        try:
            CoreRegressor(random_state=3).fit(*_regression())
        finally:
            set_thread_limit(1)
        assert seen == [2]

    def test_a_disabled_thread_limit_leaves_torch_threads(self) -> None:
        set_thread_limit(None)
        try:
            before = torch.get_num_threads()
            CoreRegressor(random_state=0).fit(*_regression())
            assert torch.get_num_threads() == before
        finally:
            set_thread_limit(1)

    def test_the_seed_of_each_random_state(self) -> None:
        assert resolve_seed(3) == resolve_seed(np.int64(3)) == 3
        assert resolve_seed(2**31 - 1) == 0
        assert resolve_seed(np.random.RandomState(0)) == resolve_seed(np.random.RandomState(0))
        assert resolve_seed(np.random.default_rng(0)) == resolve_seed(np.random.default_rng(0))
        np.random.seed(7)  # noqa: NPY002 - an unset seed draws from the global generator
        drawn = resolve_seed(None)
        np.random.seed(7)  # noqa: NPY002
        assert resolve_seed(None) == drawn
        with pytest.raises(TypeError, match="random_state must be"):
            resolve_seed("3")

    def test_a_missing_torch_names_the_extra(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "torch", None)
        with pytest.raises(ImportError, match=r"Owner needs PyTorch.*cleverly\[torch\]"):
            require_torch("Owner")


class TestSeedingWithHooks:
    def test_a_global_generator_factory_is_a_function_of_the_seed(self) -> None:
        x, y = _regression()
        torch.manual_seed(1)
        state = torch.get_rng_state()
        first = CoreRegressor(module=_global, random_state=3).fit(x, y)
        assert torch.equal(torch.get_rng_state(), state)
        torch.manual_seed(99)
        second = CoreRegressor(module=_global, random_state=3).fit(x, y)
        other = CoreRegressor(module=_global, random_state=4).fit(x, y)
        assert np.array_equal(first.predict(x), second.predict(x))
        assert not np.array_equal(first.predict(x), other.predict(x))

    def test_the_fork_is_not_the_fit_generator(self) -> None:
        draws: dict[str, Any] = {}

        def train_fn(module: Any, data: TrainingData, *, generator: Any) -> None:
            draws["global"] = torch.rand(4)
            draws["fit"] = torch.rand(4, generator=generator_for(torch, 3))

        CoreRegressor(random_state=3, train_fn=train_fn).fit(*_regression())
        assert not torch.equal(draws["global"], draws["fit"])

    def test_mutation_without_the_fork_moves_the_caller_state(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        @contextlib.contextmanager
        def unforked(torch_: Any, seed: int, *, active: bool) -> Any:
            if active:
                torch_.manual_seed(seed)
            yield

        monkeypatch.setattr(helper, "user_random", unforked)
        state = torch.get_rng_state()
        CoreRegressor(module=_global, random_state=3).fit(*_regression())
        assert not torch.equal(torch.get_rng_state(), state)


class TestLiveObjects:
    def test_each_live_kind_is_named_and_a_class_is_a_factory(self) -> None:
        layer = torch.nn.Linear(3, 1)
        sgd = torch.optim.SGD(layer.parameters(), lr=0.1)
        assert live_torch_object(layer) == "module"
        assert live_torch_object(sgd) == "optimizer"
        assert live_torch_object(torch.optim.lr_scheduler.StepLR(sgd, 5)) == "scheduler"
        assert live_torch_object(torch.optim.lr_scheduler.ReduceLROnPlateau(sgd)) == "scheduler"
        assert live_torch_object(torch.nn.Linear) is None
        assert live_torch_object(rowwise) is None

    def test_nothing_is_live_while_torch_is_not_imported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        layer = torch.nn.Linear(3, 1)
        monkeypatch.delitem(sys.modules, "torch")
        assert live_torch_object(layer) is None

    def test_nested_learners_reach_libraries_and_pipelines(self) -> None:
        inner = CoreRegressor()
        pipeline = Pipeline([("scale", StandardScaler()), ("net", inner)])
        library = SuperLearner(library=[LinearRegression(), ("net", pipeline)])
        found = nested_learners(library)
        assert found[0] is library
        assert any(item is inner for item in found)
        assert any(item is pipeline for item in found)


class TestModuleFactory:
    def test_one_call_per_fit_in_a_library(self) -> None:
        calls: list[ModuleSpec] = []

        def factory(spec: ModuleSpec, generator: Any) -> Any:
            calls.append(spec)
            return Rowwise(spec, generator)

        library = [("net", CoreRegressor(module=factory)), LinearRegression()]
        SuperLearner(library=library, n_folds=4, random_state=0).fit(*_regression())
        assert calls == [ModuleSpec(3, 1, "regression")] * (4 + 1)

    def test_a_cached_module_is_refused_at_the_second_fit(self) -> None:
        cache: list[Any] = []

        def cached(spec: ModuleSpec, generator: Any) -> Any:
            if not cache:
                cache.append(Rowwise(spec, generator))
            return cache[0]

        template = CoreRegressor(module=cached, random_state=0)
        clone(template).fit(*_regression())
        with pytest.raises(ValueError, match="an earlier fit trained"):
            clone(template).fit(*_regression())

    def test_a_shared_batch_norm_in_train_mode_is_refused(self) -> None:
        shared = torch.nn.BatchNorm1d(3)

        def factory(spec: ModuleSpec, generator: Any) -> Any:
            return torch.nn.Sequential(shared, Rowwise(spec, generator))

        template = CoreRegressor(module=factory, random_state=0)
        # A batch norm reads the batch in train mode only; the row check runs in eval mode.
        clone(template).fit(*_regression())
        with pytest.raises(ValueError, match="an earlier fit trained"):
            clone(template).fit(*_regression())

    def test_new_modules_and_a_shared_frozen_layer_fit_every_fold(self) -> None:
        frozen = torch.nn.Linear(3, 3).requires_grad_(False)

        def with_frozen(spec: ModuleSpec, generator: Any) -> Any:
            return torch.nn.Sequential(frozen, Rowwise(spec, generator))

        before = frozen.weight.detach().clone()
        for factory in (rowwise, with_frozen):
            template = CoreRegressor(module=factory, random_state=0)
            for _ in range(5):
                clone(template).fit(*_regression())
        assert torch.equal(frozen.weight, before)


class TestRowIndependence:
    def test_a_module_that_reads_its_batch_is_refused(self) -> None:
        with pytest.raises(ValueError, match="different output when the other rows"):
            CoreRegressor(module=Centred, random_state=0).fit(*_regression())

    def test_a_rowwise_module_passes(self) -> None:
        CoreRegressor(module=Rowwise, random_state=0).fit(*_regression())

    def test_a_non_finite_output_is_refused(self) -> None:
        def poison(module: Any, data: TrainingData, *, generator: Any) -> None:
            with torch.no_grad():
                next(module.parameters())[0, 0] = float("nan")

        with pytest.raises(ValueError, match="non-finite output"):
            CoreRegressor(module=Rowwise, train_fn=poison, random_state=0).fit(*_regression())


class TestHeldOutRows:
    def test_a_held_out_target_moves_no_fold_fit(self) -> None:
        from cleverly.estimators._nuisance import cross_fit_predictions
        from cleverly.learners import make_folds

        x, y = _regression()
        folds = make_folds(300, 3, random_state=0)
        held = next(iter(folds))[1]
        flipped = y.copy()
        flipped[held[0]] = flipped[held[0]] + 25.0

        def fit(target: np.ndarray) -> np.ndarray:
            predictions, _ = cross_fit_predictions(
                CoreRegressor(module=rowwise, random_state=0),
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

    def test_a_cross_fitted_tmle_builds_one_module_per_fold(self) -> None:
        from cleverly.datasets import make_linear_ate
        from cleverly.estimators import TMLE

        def run(frame: Any) -> tuple[list[dict[str, Any]], Any]:
            modules: list[Any] = []

            def factory(spec: ModuleSpec, generator: Any) -> Any:
                modules.append(Rowwise(spec, generator))
                return modules[-1]

            result = TMLE(
                outcome_learner=CoreRegressor(module=factory),
                treatment_learner=LogisticRegression(),
                n_folds=2,
                random_state=0,
                estimands=["ate"],
                q_bounds=(-30.0, 30.0),
            ).fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2", "W3", "W4"])
            states = [{k: v.clone() for k, v in m.state_dict().items()} for m in modules]
            return states, result

        frame = make_linear_ate(n=200, seed=2)[0]
        states, result = run(frame)
        folds = np.asarray(result.single().nuisance.folds.assignment)
        assert len(states) == 2
        row = int(np.flatnonzero(folds == folds[0])[0])
        changed = frame.copy()
        changed.loc[row, "Y"] = changed.loc[row, "Y"] + 2.0
        flipped, _ = run(changed)
        # The fold that held the row out trained without it; the other fold trained on it.
        same = [
            all(torch.equal(a[k], b[k]) for k in a) for a, b in zip(states, flipped, strict=True)
        ]
        assert sorted(same) == [False, True]


class TestOptimizer:
    def test_param_groups_with_a_zero_rate_freeze_their_layer(self) -> None:
        model = CoreRegressor(
            random_state=3,
            param_groups=lambda m: [
                {"params": m[0].parameters(), "lr": 0.0, "weight_decay": 0.0},
                {"params": m[2].parameters()},
            ],
        ).fit(*_regression())
        initial, _ = _initial(3)
        assert np.array_equal(_weights(model)[0], initial[0])
        assert not np.array_equal(_weights(model)[1], initial[1])

    def test_an_sgd_spy_steps_once_per_nonempty_batch(self) -> None:
        steps: list[int] = []

        class Spy(torch.optim.SGD):  # type: ignore[misc]
            def step(self, closure: Any = None) -> Any:
                steps.append(1)
                return super().step(closure)

        x, y = _regression()
        model = CoreRegressor(random_state=3, optimizer=functools.partial(Spy, lr=0.05)).fit(x, y)
        batches = int(np.ceil(240 / 128))  # 300 rows, a fifth held for validation
        assert len(steps) == batches * model.training_record.n_epochs
        plain = CoreRegressor(random_state=3).fit(x, y)
        assert not np.allclose(model.predict(x), plain.predict(x))

    def test_adamw_through_the_hook_is_the_default_fit(self) -> None:
        x, y = _regression()
        hooked = CoreRegressor(
            random_state=3,
            optimizer=functools.partial(torch.optim.AdamW, lr=3e-3, weight_decay=1e-4),
        ).fit(x, y)
        plain = CoreRegressor(random_state=3).fit(x, y)
        assert np.array_equal(hooked.predict(x), plain.predict(x))

    def test_refusals(self) -> None:
        x, y = _regression()
        other = torch.nn.Linear(3, 1)
        with pytest.raises(ValueError, match="does not update this module's parameters"):
            CoreRegressor(optimizer=lambda params: torch.optim.SGD(other.parameters(), lr=0.1)).fit(
                x, y
            )
        with pytest.raises(ValueError, match="does not update this module's parameters"):
            CoreRegressor(param_groups=lambda m: [{"params": other.parameters()}]).fit(x, y)
        with pytest.raises(TypeError, match="non-empty list of dicts"):
            CoreRegressor(param_groups=lambda m: list(m.parameters())).fit(x, y)
        with pytest.raises(TypeError, match=r"must return a torch\.optim\.Optimizer"):
            CoreRegressor(optimizer=lambda params: None).fit(x, y)
        layer = linear_layer(torch, 3, 1, generator_for(torch, 0))
        inputs = torch.as_tensor(x, dtype=torch.float32)
        with pytest.raises(ValueError, match="training rows carry no weight"):
            train(
                torch,
                layer,
                lambda net, batch: net(batch[0]).reshape(-1) ** 2,
                lambda rows: [inputs[rows]],
                torch.as_tensor(np.r_[np.zeros(100), np.ones(200)], dtype=torch.float32),
                train_rows=np.arange(100),
                validation_rows=np.arange(100, 300),
                generator=generator_for(torch, 0),
                lr=1e-3,
                weight_decay=0.0,
                batch_size=32,
                max_epochs=1,
                patience=1,
            )


class TestScheduler:
    def test_a_zero_schedule_leaves_the_initialization(self) -> None:
        x, y = _regression()
        model = CoreRegressor(
            random_state=3,
            lr_scheduler=lambda opt: torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 0.0),
        ).fit(x, y)
        initial, _ = _initial(3)
        assert all(np.array_equal(a, b) for a, b in zip(_weights(model), initial, strict=True))
        plain = CoreRegressor(random_state=3).fit(x, y)
        assert not np.array_equal(_weights(plain)[0], initial[0])

    def test_a_plateau_scheduler_reads_the_validation_loss(self) -> None:
        seen: list[float] = []

        class Spy(torch.optim.lr_scheduler.ReduceLROnPlateau):  # type: ignore[misc]
            def step(self, metrics: Any, *args: Any, **kwargs: Any) -> None:
                seen.append(float(metrics))
                super().step(metrics, *args, **kwargs)

        x, y = _regression()
        model = CoreRegressor(random_state=3, lr_scheduler=Spy).fit(x, y)
        assert seen == list(model.training_record.validation_loss)
        with pytest.raises(ValueError, match="cannot be stepped per batch"):
            CoreRegressor(lr_scheduler=Spy, lr_scheduler_interval="step").fit(x, y)

    @pytest.mark.parametrize(
        ("interval", "fraction"), [("epoch", 0.2), ("epoch", 0.0), ("step", 0.2)]
    )
    def test_the_scheduler_steps_at_its_interval(self, interval: str, fraction: float) -> None:
        steps: list[int] = []

        class Spy(torch.optim.lr_scheduler.StepLR):  # type: ignore[misc]
            def step(self, *args: Any, **kwargs: Any) -> None:
                steps.append(1)
                super().step(*args, **kwargs)

        model = CoreRegressor(
            random_state=3,
            validation_fraction=fraction,
            lr_scheduler=lambda opt: Spy(opt, 10),
            lr_scheduler_interval=interval,
        ).fit(*_regression())
        construction = 1  # a scheduler steps once when it is built
        rows = 300 if fraction == 0.0 else 240
        per_epoch = 1 if interval == "epoch" else int(np.ceil(rows / 128))
        assert len(steps) - construction == per_epoch * model.training_record.n_epochs

    def test_a_scheduler_without_step_is_refused(self) -> None:
        with pytest.raises(TypeError, match="scheduler with a step method"):
            CoreRegressor(lr_scheduler=lambda opt: object()).fit(*_regression())


class TestTrainStep:
    def test_a_step_that_zeroes_the_gradients_trains_nothing(self) -> None:
        def zeroed(step: TrainStep) -> None:
            step.closure()
            step.optimizer.zero_grad(set_to_none=True)
            step.optimizer.step()

        model = CoreRegressor(
            random_state=3,
            optimizer=functools.partial(torch.optim.SGD, lr=0.1),
            train_step=zeroed,
        ).fit(*_regression())
        initial, _ = _initial(3)
        assert all(np.array_equal(a, b) for a, b in zip(_weights(model), initial, strict=True))

    def test_clipping_changes_the_fit_and_the_closure_step_does_not(self) -> None:
        def clipped(step: TrainStep) -> None:
            step.closure()
            torch.nn.utils.clip_grad_norm_(step.module.parameters(), max_norm=1e-8)
            step.optimizer.step()

        x, y = _regression()
        plain = CoreRegressor(random_state=3).fit(x, y)
        clip = CoreRegressor(random_state=3, train_step=clipped).fit(x, y)
        assert not np.allclose(clip.predict(x), plain.predict(x))
        closure = CoreRegressor(
            random_state=3, train_step=lambda step: step.optimizer.step(step.closure)
        ).fit(x, y)
        assert np.array_equal(closure.predict(x), plain.predict(x))

    def test_the_step_carries_the_built_scheduler(self) -> None:
        schedulers: list[Any] = []
        seen: list[Any] = []

        def build(opt: Any) -> Any:
            schedulers.append(torch.optim.lr_scheduler.StepLR(opt, 10))
            return schedulers[-1]

        def step(item: TrainStep) -> None:
            seen.append(item.scheduler)
            item.optimizer.step(item.closure)

        CoreRegressor(random_state=3, lr_scheduler=build, train_step=step).fit(*_regression())
        assert seen and all(item is schedulers[0] for item in seen)


class TestTrainFn:
    def test_it_receives_the_fit_data_and_generator(self) -> None:
        seen: dict[str, Any] = {}

        def spy(module: Any, data: TrainingData, *, generator: Any) -> None:
            seen.update(data=data, draw=torch.rand(4, generator=generator))

        x, y = _regression()
        weights = _zero_weights()
        model = CoreRegressor(random_state=3, train_fn=spy).fit(x, y, sample_weight=weights)
        data = seen["data"]
        assert torch.equal(data.weights, torch.as_tensor(weights, dtype=torch.float32))
        train_rows, validation_rows = validation_split(
            300, 0.2, np.random.default_rng(3), weights=weights
        )
        assert np.array_equal(data.train_rows.numpy(), train_rows)
        assert np.array_equal(data.validation_rows.numpy(), validation_rows)
        initial, generator = _initial(3)
        assert torch.equal(seen["draw"], torch.rand(4, generator=generator))
        # A function that trains nothing leaves the initialization.
        assert all(np.array_equal(a, b) for a, b in zip(_weights(model), initial, strict=True))
        assert model.training_record is None

    def test_a_returned_record_is_kept(self) -> None:
        record = TrainingRecord(1, 1, (0.5,), ())
        model = CoreRegressor(random_state=3, train_fn=lambda m, d, *, generator: record)
        assert model.fit(*_regression()).training_record is record

    def test_the_batch_loss_carries_the_weights(self) -> None:
        grads: dict[str, list[Any]] = {}

        def gradients(name: str) -> Any:
            def run(module: Any, data: TrainingData, *, generator: Any) -> None:
                module.zero_grad()
                data.batch_loss(torch.arange(300)).backward()
                grads[name] = [p.grad.clone() for p in module.parameters()]

            return run

        x, y = _regression()
        weights = np.ones(300)
        weights[0] = 0.0
        heavy = weights.copy()
        heavy[1] = 20.0
        for name, weight in (("base", weights), ("heavy", heavy)):
            CoreRegressor(random_state=3, train_fn=gradients(name)).fit(x, y, sample_weight=weight)
        assert not all(
            torch.allclose(a, b) for a, b in zip(grads["base"], grads["heavy"], strict=True)
        )
        # A zero-weight row adds nothing to the batch loss, whatever its loss.
        loss = mini_batch_loss(torch.tensor([1.0, 1e6]), torch.tensor([1.0, 0.0]), 0.5)
        assert float(loss) == 1.0


class TestWeights:
    def test_integer_weights_equal_duplicated_rows(self) -> None:
        # Full batches and no validation: each epoch is one gradient step on the weighted mean
        # loss, which an integer weight and a duplicated row give alike.
        x, y = _regression(n=60)
        weights = np.tile([1.0, 2.0, 3.0], 20)
        settings: dict[str, Any] = {
            "max_epochs": 15,
            "batch_size": 1000,
            "validation_fraction": 0.0,
            "random_state": 0,
        }
        weighted = CoreRegressor(**settings).fit(x, y, sample_weight=weights)
        repeat = weights.astype(int)
        duplicated = CoreRegressor(**settings).fit(np.repeat(x, repeat, 0), np.repeat(y, repeat))
        np.testing.assert_allclose(weighted.predict(x), duplicated.predict(x), rtol=1e-4, atol=1e-5)

    def test_a_weight_moves_the_fit(self) -> None:
        x, y = _regression(n=60)
        settings: dict[str, Any] = {"max_epochs": 15, "validation_fraction": 0.0, "random_state": 0}
        plain = CoreRegressor(**settings).fit(x, y)
        weights = np.ones(60)
        weights[:30] = 0.0
        tilted = CoreRegressor(**settings).fit(x, y, sample_weight=weights)
        assert np.max(np.abs(plain.predict(x) - tilted.predict(x))) > 1e-3

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_zero_weights_and_a_one_row_batch_train(self, seed: int) -> None:
        # 1,601 rows leave a one-row last batch; with 30% zero weights some batch holds only
        # zero weights. Each batch shares one normalizer, so such a batch adds nothing, where a
        # per-batch weight sum of zero gave NaN weights.
        x, y = _regression(n=1601, seed=seed)
        weights = np.ones(x.shape[0])
        weights[np.random.default_rng(seed).random(x.shape[0]) < 0.3] = 0.0
        model = CoreRegressor(max_epochs=20, patience=50, random_state=seed)
        model.fit(x, y, sample_weight=weights)
        assert np.all(np.isfinite(model.predict(x)))
        assert np.all(np.isfinite(model.training_record.validation_loss))
        losses = model.training_record.train_loss
        assert losses[-1] < losses[0]

    def test_an_all_zero_batch_adds_no_step(self) -> None:
        # The control: rows whose weight is zero, kept in the fit, leave the weights where a fit
        # without them puts them, on full batches and no validation split.
        x, y = _regression(n=60)
        settings: dict[str, Any] = {
            "max_epochs": 10,
            "batch_size": 1000,
            "validation_fraction": 0.0,
            "random_state": 0,
        }
        weights = np.r_[np.ones(40), np.zeros(20)]
        kept = CoreRegressor(**settings).fit(x, y, sample_weight=weights)
        dropped = CoreRegressor(**settings).fit(x[:40], y[:40])
        np.testing.assert_allclose(kept.predict(x), dropped.predict(x), rtol=1e-4, atol=1e-5)

    def test_the_batches_of_an_epoch_give_the_weighted_mean_loss(self) -> None:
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

    def test_validation_rows_carry_weight(self) -> None:
        weights = np.r_[np.zeros(80), np.ones(120)]
        train_rows, held = validation_split(200, 0.2, np.random.default_rng(0), weights=weights)
        assert held.size == 24 and np.all(weights[held] > 0)
        assert np.all(weights[train_rows[train_rows < 80]] == 0) and train_rows.size == 176
        # The control: the unweighted split holds zero-weight rows on this seed.
        unweighted = validation_split(200, 0.2, np.random.default_rng(0))[1]
        assert np.any(weights[unweighted] == 0)

    def test_the_best_epoch_is_kept(self) -> None:
        # A pure-noise target: the validation loss is lowest early and rises as the fit memorizes.
        rng = np.random.default_rng(0)
        x, y = rng.normal(size=(120, 3)), rng.normal(size=120)
        model = CoreRegressor(lr=0.01, max_epochs=500, random_state=0).fit(x, y)
        record = model.training_record
        assert record.n_epochs < 500
        assert record.best_epoch == int(np.argmin(record.validation_loss)) + 1
        assert record.n_epochs - record.best_epoch == 5
        assert len(record.train_loss) == record.n_epochs

    def test_the_optimizer_state_is_the_kept_epoch(self) -> None:
        rng = np.random.default_rng(0)
        x, y = rng.normal(size=(120, 3)), rng.normal(size=120)
        model = CoreRegressor(
            lr=0.01, max_epochs=500, patience=30, random_state=0, keep_optimizer_state=True
        ).fit(x, y)
        record = model.training_record
        assert record.best_epoch < record.n_epochs
        state = model.optimizer_state_
        step = float(state["state"][0]["step"])  # one step per epoch: 96 rows, batches of 128
        assert step == record.best_epoch
        torch.optim.AdamW(model.build_module().parameters()).load_state_dict(state)
        with pytest.raises(AttributeError, match="keep_optimizer_state=True"):
            _ = CoreRegressor(random_state=0).fit(x, y).optimizer_state_

    def test_keeping_the_optimizer_state_draws_nothing(self) -> None:
        x, y = _regression()
        plain = CoreRegressor(random_state=3).fit(x, y)
        kept = CoreRegressor(random_state=3, keep_optimizer_state=True).fit(x, y)
        assert np.array_equal(kept.predict(x), plain.predict(x))


class TestPickling:
    @pytest.mark.parametrize("dumps", [pickle.dumps, cloudpickle.dumps])
    def test_a_lambda_factory_round_trips(self, dumps: Any) -> None:
        x, y = _regression()
        model = CoreRegressor(random_state=0, module=lambda spec, g: Rowwise(spec, g)).fit(x, y)
        expected = model.predict(x)
        blob = dumps(model)
        # Pickling packs the hooks into a copy of the state and leaves the learner as it was.
        assert model.module is not None and "_hooks" not in model.__dict__
        assert np.array_equal(pickle.loads(blob).predict(x), expected)

    def test_a_load_without_torch_names_the_learner_and_its_hooks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class Inline(torch.nn.Module):
            """Defined in the test, so cloudpickle stores the class by value with its torch base."""

            def __init__(self, spec: ModuleSpec, generator: Any) -> None:
                super().__init__()
                self.layer = linear_layer(torch, spec.n_inputs, spec.n_outputs, generator)

            def forward(self, x: Any) -> Any:
                return self.layer(x)

        model = CoreRegressor(
            module=lambda s, g: Inline(s, g),
            optimizer=functools.partial(torch.optim.SGD, lr=0.1),
        )
        blob = cloudpickle.dumps(model)
        # Control: with torch the learner loads as saved.
        assert pickle.loads(blob).get_params().keys() == model.get_params().keys()
        for name in [name for name in sys.modules if name.split(".")[0] == "torch"]:
            monkeypatch.setitem(sys.modules, name, None)
        with pytest.raises(
            ImportError,
            match=r"CoreRegressor was saved with `module=`, `optimizer=`, which build PyTorch",
        ) as error:
            pickle.loads(blob)
        assert "pip install cleverly[torch]" in str(error.value)

    def test_another_import_error_is_not_renamed(self) -> None:
        packed = PackedHooks("Owner", {"module": rowwise})
        blob = pickle.dumps(packed)
        missing = pickle.dumps(packed).replace(b"test_torch_core", b"test_torch_gone")
        assert pickle.loads(blob) == {"module": rowwise}
        with pytest.raises(ModuleNotFoundError) as error:
            pickle.loads(missing)
        assert "saved with" not in str(error.value)

    def test_a_deep_copy_keeps_the_hook_objects(self) -> None:
        """A deep copy is no pickle: a factory, like any function, is shared, not rebuilt."""
        x, y = _regression()
        model = CoreRegressor(random_state=0, module=rowwise).fit(x, y)
        twin = copy.deepcopy(model)
        assert twin.module is rowwise
        assert copy.deepcopy(PackedHooks("Owner", {"module": rowwise})) == {"module": rowwise}
        assert np.array_equal(twin.predict(x), model.predict(x))

    def test_a_shallow_copy_keeps_the_hook_objects(self) -> None:
        x, y = _regression()
        model = CoreRegressor(random_state=0, module=rowwise).fit(x, y)
        twin = copy.copy(model)
        assert twin.module is rowwise
        assert np.array_equal(twin.predict(x), model.predict(x))


def test_native_limits(monkeypatch, tmp_path):
    import re
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import joblib

    from cleverly.learners import _threads as u
    from cleverly.learners.torch._core import fit_threads
    from tests.unit import test_threads_per_fit as t

    def train():
        g = torch.Generator().manual_seed(0)
        x = torch.randn(4000, 64, generator=g)
        y = x[:, :1] * 0.5 + torch.randn(4000, 1, generator=g)
        w = [torch.randn(64, 128, generator=g) / 8, torch.randn(128, 1, generator=g) / 8]
        [v.requires_grad_() for v in w]
        for _ in range(50):
            l = ((torch.tanh(x @ w[0]) @ w[1] - y) ** 2).mean()
            l.backward()
            with torch.no_grad():
                for v in w:
                    v -= 0.05 * v.grad
                    v.grad = None
        return (torch.tanh(x @ w[0]) @ w[1]).detach()

    def pair():
        n = torch.get_num_threads()
        match = re.search(r"mkl_get_max_threads\(\)\s*:\s*(\d+)", torch.__config__.parallel_info())
        if not match:
            assert not torch.backends.mkl.is_available(), "unrecognized MKL report"
        return n, int(match[1]) if match else None

    def check(k):
        n, hidden = pair()
        assert n == k and hidden in (None, k), (n, hidden, k)

    def fresh():
        with ThreadPoolExecutor(1) as ex:
            ex.submit(check, 4).result(30)

    def overlap(reverse):
        a, b, c = [threading.Event() for _ in range(3)]

        def worker(i):
            if i:
                assert a.wait(30)
            with u.thread_limit(i + 2), fit_threads(torch):
                check(i + 2)
                (b if i else a).set()
                assert b.wait(30)
                if i != reverse:
                    assert c.wait(30)
                check(i + 2)
            check(4)
            c.set()

        with ThreadPoolExecutor(2) as ex:
            list(ex.map(worker, (0, 1)))
        check(4)
        fresh()

    def oracle():
        seen = set()

        def note(_, step):
            check(1)
            seen.add(step)

        def run(jobs, seed):
            seen.clear()
            monkeypatch.setattr(t._Logged, "_note", note)
            monkeypatch.setattr(t, "_openmp", torch.get_num_threads if jobs == 2 else lambda: 1)
            est = t._tmle(tmp_path / "log", 0.04, threads_per_fit=1, n_jobs=jobs)
            est.n_folds = 5
            with joblib.parallel_backend("threading"):
                r = est.fit(
                    t._frame(seed=seed), outcome="Y", treatment="A", covariates=["W1", "W2"]
                ).single()
            assert seen == {"fit", "predict"}
            e = r.estimates["ate"]
            return np.r_[e.psi, e.variance, e.ci, e.influence_curve]

        for seed in range(5):
            ref = run(1, seed)
            np.testing.assert_allclose(run(2, seed), ref, rtol=1e-10, atol=1e-12)
            check(4)
            fresh()

    saved = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        with u.thread_limit(1):
            check(1)
            with u.thread_limit(2):
                check(2)
                with u.thread_limit(3):
                    check(3)
                check(2)
            check(1)
        check(4)
        fresh()
        for order in (0, 1):
            overlap(order)
        oracle()
        torch.set_num_threads(1)
        ref = train()
        torch.set_num_threads(4)
        with u.thread_limit(1), fit_threads(torch):
            check(1)
            assert torch.equal(train(), ref)
        check(4)
        fresh()
    finally:
        torch.set_num_threads(saved)

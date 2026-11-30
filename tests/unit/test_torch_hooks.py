"""The access hooks of the PyTorch perceptrons (roadmap X94): factories, checks and accessors.

Each hook has a nonzero witness that the hook acts and a control. The neutrality tests pin that a
learner with no hook set fits exactly as it shipped: against a frozen copy of the shipped fit
(``_torch_reference.py``), and with every new parameter written out at its default.
"""

from __future__ import annotations

import copy
import functools
import itertools
import pickle
import sys
from typing import Any

import cloudpickle
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.learners import SuperLearner
from cleverly.learners.library import _validate_learner
from cleverly.learners.torch import (
    ModuleSpec,
    TorchMLPClassifier,
    TorchMLPRegressor,
    TrainingData,
    TrainingRecord,
    TrainStep,
    _core,
)
from cleverly.learners.torch._core import generator_for, linear_layer, validation_split
from tests.unit._torch_reference import reference_fit
from tests.unit._torch_support import import_torch

pytestmark = pytest.mark.torch
torch = import_torch()

SMALL: dict[str, Any] = {"hidden": (16,), "max_epochs": 30, "patience": 5}

#: Every access parameter at the value that keeps the shipped fit.
HOOK_DEFAULTS: dict[str, Any] = {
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


def _regression(n: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(n, 3))
    y = x[:, 0] * x[:, 1] + np.cos(np.pi * x[:, 2]) + 0.2 * rng.normal(size=n)
    return x, y


def _classification(n: int = 300, seed: int = 0, classes: int = 2) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(n, 3))
    score = x[:, 0] * x[:, 1] + 0.5 * x[:, 2] + 0.3 * rng.normal(size=n)
    edges = np.quantile(score, np.linspace(0, 1, classes + 1)[1:-1])
    return x, np.digitize(score, edges)


def _zero_weights(n: int = 300) -> np.ndarray:
    weights = np.random.default_rng(5).uniform(0.0, 2.0, size=n)
    weights[:30] = 0.0
    return weights


#: The plumbing fixtures: (learner, fit arguments, extra settings).
FIXTURES: dict[str, tuple[type, tuple[Any, ...], dict[str, Any]]] = {
    "regressor": (TorchMLPRegressor, _regression(), {}),
    "binary": (TorchMLPClassifier, _classification(), {}),
    "three_class": (TorchMLPClassifier, _classification(classes=3), {}),
    "zero_weight": (TorchMLPRegressor, (*_regression(), _zero_weights()), {}),
    "no_validation": (TorchMLPRegressor, _regression(), {"validation_fraction": 0.0}),
    "relu": (TorchMLPClassifier, _classification(), {"activation": "relu"}),
}


def _predict(model: Any, x: np.ndarray) -> np.ndarray:
    if isinstance(model, TorchMLPClassifier):
        return np.asarray(model.predict_proba(x))
    return np.asarray(model.predict(x))


def _fit(learner: type, data: tuple[Any, ...], **settings: Any) -> Any:
    x, y, *weights = data
    return learner(**{**SMALL, "random_state": 3, **settings}).fit(
        x, y, sample_weight=weights[0] if weights else None
    )


def _default_init(dims: tuple[int, ...], seed: int) -> tuple[list[np.ndarray], Any]:
    """The default network's initial weights at ``seed``, and the generator after drawing them."""
    generator = generator_for(torch, seed)
    layers = [linear_layer(torch, a, b, generator) for a, b in itertools.pairwise(dims)]
    return [layer.weight.detach().numpy().astype(float).T for layer in layers], generator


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


class TestNeutrality:
    """With no hook set, a fit is the shipped fit, bitwise."""

    @pytest.mark.parametrize("name", list(FIXTURES))
    def test_the_default_fit_equals_the_frozen_shipped_fit(self, name: str) -> None:
        learner, data, settings = FIXTURES[name]
        x, y, *weights = data
        model = _fit(learner, data, **settings)
        weight = weights[0] if weights else np.ones(x.shape[0])
        if learner is TorchMLPRegressor:
            target = (y - model.y_centre_) / model.y_scale_
            kind, outputs, strata = "squared", 1, None
        else:
            target = np.unique(y, return_inverse=True)[1].astype(float)
            classes = model.classes_.size
            kind = "binary" if classes == 2 else "softmax"
            outputs, strata = (1 if classes == 2 else classes), target
        coefs, intercepts = reference_fit(
            torch,
            np.asarray(x, dtype=float),
            target,
            weight,
            outputs=outputs,
            loss_kind=kind,
            strata=strata,
            **{**SMALL, "random_state": 3, **settings},
        )
        assert all(np.array_equal(a, b) for a, b in zip(model.coefs_, coefs, strict=True))
        assert all(np.array_equal(a, b) for a, b in zip(model.intercepts_, intercepts, strict=True))

    def test_the_full_default_configuration_equals_the_frozen_fit(self) -> None:
        x, y = _regression(n=200)
        model = TorchMLPRegressor(random_state=0).fit(x, y)
        target = (y - model.y_centre_) / model.y_scale_
        coefs, _ = reference_fit(
            torch,
            x,
            target,
            np.ones(200),
            outputs=1,
            loss_kind="squared",
            strata=None,
            random_state=0,
        )
        assert all(np.array_equal(a, b) for a, b in zip(model.coefs_, coefs, strict=True))

    @pytest.mark.parametrize("name", list(FIXTURES))
    def test_the_defaults_written_out_equal_the_omitted_form(self, name: str) -> None:
        learner, data, settings = FIXTURES[name]
        omitted = _fit(learner, data, **settings)
        written = _fit(learner, data, **settings, **HOOK_DEFAULTS)
        assert np.array_equal(_predict(written, data[0]), _predict(omitted, data[0]))

    def test_the_repr_and_params_are_unchanged(self) -> None:
        assert repr(TorchMLPRegressor()) == "TorchMLPRegressor()"
        params = TorchMLPClassifier().get_params()
        assert {key: params[key] for key in HOOK_DEFAULTS} == HOOK_DEFAULTS

    def test_keeping_the_optimizer_state_draws_nothing(self) -> None:
        x, y = _regression()
        plain = TorchMLPRegressor(**SMALL, random_state=3).fit(x, y)
        kept = TorchMLPRegressor(**SMALL, random_state=3, keep_optimizer_state=True).fit(x, y)
        assert np.array_equal(kept.predict(x), plain.predict(x))

    def test_the_default_support_key_is_unchanged(self) -> None:
        from cleverly._support import classify
        from cleverly.estimators import TMLE
        from tests.studies import support_cases

        def _point(estimator: TMLE) -> Any:
            built = support_cases._build(estimator, support_cases.frame(400), ("ate",))
            return classify(*built)

        hooked = _point(TMLE(outcome_learner=TorchMLPRegressor(module=rowwise)))
        plain = _point(TMLE(outcome_learner=TorchMLPRegressor()))
        generic = _point(TMLE(outcome_learner=LinearRegression()))
        library = _point(
            TMLE(
                outcome_learner=SuperLearner(
                    library=[TorchMLPRegressor(module=rowwise), LinearRegression()]
                )
            )
        )
        generic_library = _point(
            TMLE(outcome_learner=SuperLearner(library=[LinearRegression(), LinearRegression()]))
        )
        for observed, expected in ((hooked, generic), (plain, generic), (library, generic_library)):
            assert observed.key == expected.key
            assert (observed.row and observed.row.id) == (expected.row and expected.row.id)


class TestModuleFactory:
    def test_one_call_per_fit_and_its_module_predicts(self) -> None:
        calls: list[ModuleSpec] = []

        def factory(spec: ModuleSpec, generator: Any) -> Any:
            calls.append(spec)
            return Rowwise(spec, generator)

        x, y = _classification(classes=3)
        model = TorchMLPClassifier(**SMALL, module=factory, random_state=0).fit(x, y)
        model.predict_proba(x)
        assert calls == [ModuleSpec(3, 3, "multiclass")]
        assert model.coefs_ is None and set(model.state_) == {
            "first.weight",
            "first.bias",
            "last.weight",
            "last.bias",
        }
        default = TorchMLPClassifier(**SMALL, random_state=0).fit(x, y)
        assert not np.allclose(model.predict_proba(x), default.predict_proba(x))

    def test_a_cross_fitted_fit_and_a_library_call_it_per_fit(self) -> None:
        from cleverly.datasets import make_linear_ate
        from cleverly.estimators import TMLE

        calls: list[int] = []

        def factory(spec: ModuleSpec, generator: Any) -> Any:
            calls.append(spec.n_inputs)
            return Rowwise(spec, generator)

        frame = make_linear_ate(n=200, seed=1)[0]
        TMLE(
            outcome_learner=TorchMLPRegressor(**SMALL, module=factory),
            treatment_learner=LogisticRegression(),
            n_folds=3,
            random_state=0,
            estimands=["ate"],
            q_bounds=(-30.0, 30.0),
        ).fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2", "W3", "W4"])
        assert len(calls) == 3
        calls.clear()
        x, y = _regression()
        library = [("net", TorchMLPRegressor(**SMALL, module=factory)), LinearRegression()]
        SuperLearner(library=library, n_folds=4, random_state=0).fit(x, y)
        assert len(calls) == 4 + 1

    def test_a_factory_of_the_default_architecture_matches_the_numpy_path(self) -> None:
        def default(spec: ModuleSpec, generator: Any) -> Any:
            return torch.nn.Sequential(
                linear_layer(torch, spec.n_inputs, 16, generator),
                torch.nn.SiLU(),
                linear_layer(torch, 16, spec.n_outputs, generator),
            )

        x, y = _regression()
        hooked = TorchMLPRegressor(**SMALL, module=default, random_state=3).fit(x, y)
        plain = TorchMLPRegressor(**SMALL, random_state=3).fit(x, y)
        assert hooked.state_ is not None and plain.state_ is None
        np.testing.assert_allclose(hooked.predict(x), plain.predict(x), rtol=1e-5, atol=1e-6)

    def test_a_wrong_output_shape_is_refused_with_both_shapes(self) -> None:
        x, y = _classification(classes=3)
        model = TorchMLPClassifier(
            **SMALL, module=lambda spec, g: linear_layer(torch, spec.n_inputs, 1, g)
        )
        with pytest.raises(ValueError, match=r"\(2, 1\).*\(2, 3\)"):
            model.fit(x, y)

    def test_a_factory_must_return_a_module(self) -> None:
        x, y = _regression()
        with pytest.raises(TypeError, match=r"must return a torch\.nn\.Module"):
            TorchMLPRegressor(**SMALL, module=lambda spec, g: None).fit(x, y)


class TestLiveObjectsRefused:
    @pytest.mark.parametrize(
        ("name", "value", "text"),
        [
            ("module", lambda: torch.nn.Linear(3, 1), "builds a new module, not a module"),
            (
                "optimizer",
                lambda: torch.optim.SGD(torch.nn.Linear(3, 1).parameters(), lr=0.1),
                "not an optimizer",
            ),
            (
                "lr_scheduler",
                lambda: torch.optim.lr_scheduler.StepLR(
                    torch.optim.SGD(torch.nn.Linear(3, 1).parameters(), lr=0.1), 5
                ),
                "not a scheduler",
            ),
        ],
    )
    def test_refused_before_any_fit(self, name: str, value: Any, text: str) -> None:
        from cleverly.estimators import TMLE
        from cleverly.utils.random import recording_marks

        learner = TorchMLPRegressor(**{name: value()})
        slots = (
            lambda: learner,
            lambda: SuperLearner(library=[LinearRegression(), ("net", learner)]),
        )
        for slot in slots:
            with recording_marks() as marks, pytest.raises(TypeError, match=text):
                frame, outcome, treatment, covariates = _tmle_frame()
                TMLE(outcome_learner=slot(), treatment_learner=LogisticRegression()).fit(
                    frame, outcome=outcome, treatment=treatment, covariates=covariates
                )
            assert "learner_fit" not in marks
        with pytest.raises(
            TypeError, match="cross-fitted estimator fits the learner once per fold"
        ):
            learner.fit(*_regression())

    def test_a_class_is_a_factory(self) -> None:
        _validate_learner(TorchMLPRegressor(module=torch.nn.Linear), "outcome_learner")
        assert _core.live_torch_object(torch.nn.Linear) is None


def _tmle_frame() -> tuple[Any, ...]:
    from cleverly.datasets import make_linear_ate

    frame = make_linear_ate(n=100, seed=0)[0]
    return (frame, "Y", "A", ["W1", "W2", "W3", "W4"])


class TestFreshModules:
    def test_a_cached_module_is_refused_at_the_second_fit(self) -> None:
        cache: list[Any] = []

        def cached(spec: ModuleSpec, generator: Any) -> Any:
            if not cache:
                cache.append(Rowwise(spec, generator))
            return cache[0]

        x, y = _regression()
        template = TorchMLPRegressor(**SMALL, module=cached, random_state=0)
        clone(template).fit(x, y)
        with pytest.raises(ValueError, match="an earlier fit trained"):
            clone(template).fit(x, y)

    def test_a_shared_batch_norm_in_train_mode_is_refused(self) -> None:
        shared = torch.nn.BatchNorm1d(3)

        def factory(spec: ModuleSpec, generator: Any) -> Any:
            return torch.nn.Sequential(shared, Rowwise(spec, generator))

        x, y = _regression()
        template = TorchMLPRegressor(**SMALL, module=factory, random_state=0)
        # A batch norm reads the batch in train mode only; prediction runs in eval mode.
        clone(template).fit(x, y)
        with pytest.raises(ValueError, match="an earlier fit trained"):
            clone(template).fit(x, y)

    def test_new_modules_and_a_shared_frozen_layer_fit_every_fold(self) -> None:
        frozen = torch.nn.Linear(3, 3).requires_grad_(False)

        def with_frozen(spec: ModuleSpec, generator: Any) -> Any:
            return torch.nn.Sequential(frozen, Rowwise(spec, generator))

        x, y = _regression()
        before = frozen.weight.detach().clone()
        for factory in (rowwise, with_frozen):
            template = TorchMLPRegressor(**SMALL, module=factory, random_state=0)
            for _ in range(5):
                clone(template).fit(x, y)
        assert torch.equal(frozen.weight, before)


class TestRowIndependence:
    def test_a_module_that_reads_its_batch_is_refused(self) -> None:
        x, y = _regression()
        model = TorchMLPRegressor(**SMALL, module=Centred, random_state=0)
        with pytest.raises(ValueError, match="different output when the other rows"):
            model.fit(x, y)

    def test_a_rowwise_module_passes(self) -> None:
        x, y = _regression()
        TorchMLPRegressor(**SMALL, module=Rowwise, random_state=0).fit(x, y)

    def test_the_default_network_skips_the_check(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from cleverly.learners.torch import mlp

        def fail(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("the default network ran the row check")

        monkeypatch.setattr(mlp, "check_row_independence", fail)
        TorchMLPRegressor(**SMALL, random_state=0).fit(*_regression())
        with pytest.raises(AssertionError):
            TorchMLPRegressor(**SMALL, module=Rowwise, random_state=0).fit(*_regression())


class TestOutOfFold:
    def test_a_held_out_row_never_reaches_its_fold_network(self) -> None:
        from cleverly.datasets import make_linear_ate
        from cleverly.estimators import TMLE

        def run(frame: Any) -> tuple[list[dict[str, Any]], Any]:
            modules: list[Any] = []

            def factory(spec: ModuleSpec, generator: Any) -> Any:
                modules.append(Rowwise(spec, generator))
                return modules[-1]

            result = TMLE(
                outcome_learner=TorchMLPRegressor(**SMALL, module=factory),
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
        x, y = _regression()
        groups = TorchMLPRegressor(
            **SMALL,
            random_state=3,
            param_groups=lambda m: [
                {"params": m[0].parameters(), "lr": 0.0, "weight_decay": 0.0},
                {"params": m[2].parameters()},
            ],
        ).fit(x, y)
        initial, _ = _default_init((3, 16, 1), 3)
        assert np.array_equal(groups.coefs_[0], initial[0])
        assert not np.array_equal(groups.coefs_[1], initial[1])

    def test_an_sgd_spy_steps_once_per_nonempty_batch(self) -> None:
        steps: list[int] = []

        class Spy(torch.optim.SGD):  # type: ignore[misc]
            def step(self, closure: Any = None) -> Any:
                steps.append(1)
                return super().step(closure)

        x, y = _regression()
        model = TorchMLPRegressor(
            **SMALL, random_state=3, optimizer=functools.partial(Spy, lr=0.05)
        ).fit(x, y)
        batches = int(np.ceil(240 / 128))  # 300 rows, a fifth held for validation
        assert len(steps) == batches * model.n_epochs_
        plain = TorchMLPRegressor(**SMALL, random_state=3).fit(x, y)
        assert not np.allclose(model.predict(x), plain.predict(x))

    def test_adamw_through_the_hook_is_the_default_fit(self) -> None:
        x, y = _regression()
        hooked = TorchMLPRegressor(
            **SMALL,
            random_state=3,
            optimizer=functools.partial(torch.optim.AdamW, lr=3e-3, weight_decay=1e-4),
        ).fit(x, y)
        plain = TorchMLPRegressor(**SMALL, random_state=3).fit(x, y)
        assert np.array_equal(hooked.predict(x), plain.predict(x))

    def test_refusals(self) -> None:
        x, y = _regression()
        sgd = functools.partial(torch.optim.SGD, lr=0.1)
        with pytest.raises(ValueError, match="would be ignored"):
            TorchMLPRegressor(**SMALL, optimizer=sgd, lr=0.1).fit(x, y)
        other = torch.nn.Linear(3, 1)
        with pytest.raises(ValueError, match="does not update this module's parameters"):
            TorchMLPRegressor(
                **SMALL, optimizer=lambda params: torch.optim.SGD(other.parameters(), lr=0.1)
            ).fit(x, y)
        with pytest.raises(ValueError, match="does not update this module's parameters"):
            TorchMLPRegressor(**SMALL, param_groups=lambda m: [{"params": other.parameters()}]).fit(
                x, y
            )
        with pytest.raises(TypeError, match="must be a callable"):
            TorchMLPRegressor(**SMALL, optimizer="sgd").fit(x, y)


class TestScheduler:
    def test_a_zero_schedule_leaves_the_initialization(self) -> None:
        x, y = _regression()
        model = TorchMLPRegressor(
            **SMALL,
            random_state=3,
            lr_scheduler=lambda opt: torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 0.0),
        ).fit(x, y)
        initial, _ = _default_init((3, 16, 1), 3)
        assert all(np.array_equal(a, b) for a, b in zip(model.coefs_, initial, strict=True))
        plain = TorchMLPRegressor(**SMALL, random_state=3).fit(x, y)
        assert not np.array_equal(plain.coefs_[0], initial[0])

    def test_a_plateau_scheduler_reads_the_validation_loss(self) -> None:
        seen: list[float] = []

        class Spy(torch.optim.lr_scheduler.ReduceLROnPlateau):  # type: ignore[misc]
            def step(self, metrics: Any, *args: Any, **kwargs: Any) -> None:
                seen.append(float(metrics))
                super().step(metrics, *args, **kwargs)

        x, y = _regression()
        model = TorchMLPRegressor(**SMALL, random_state=3, lr_scheduler=Spy).fit(x, y)
        assert seen == list(model.training_record.validation_loss)
        with pytest.raises(ValueError, match="cannot be stepped per batch"):
            TorchMLPRegressor(**SMALL, lr_scheduler=Spy, lr_scheduler_interval="step").fit(x, y)

    @pytest.mark.parametrize(
        ("interval", "fraction"), [("epoch", 0.2), ("epoch", 0.0), ("step", 0.2)]
    )
    def test_the_scheduler_steps_at_its_interval(self, interval: str, fraction: float) -> None:
        steps: list[int] = []

        class Spy(torch.optim.lr_scheduler.StepLR):  # type: ignore[misc]
            def step(self, *args: Any, **kwargs: Any) -> None:
                steps.append(1)
                super().step(*args, **kwargs)

        x, y = _regression()
        model = TorchMLPRegressor(
            **SMALL,
            random_state=3,
            validation_fraction=fraction,
            lr_scheduler=lambda opt: Spy(opt, 10),
            lr_scheduler_interval=interval,
        ).fit(x, y)
        construction = 1  # a scheduler steps once when it is built
        rows = 300 if fraction == 0.0 else 240
        per_epoch = 1 if interval == "epoch" else int(np.ceil(rows / 128))
        assert len(steps) - construction == per_epoch * model.n_epochs_


class TestTrainStep:
    def test_a_step_that_zeroes_the_gradients_trains_nothing(self) -> None:
        def zeroed(step: TrainStep) -> None:
            step.closure()
            step.optimizer.zero_grad(set_to_none=True)
            step.optimizer.step()

        x, y = _regression()
        model = TorchMLPRegressor(
            **SMALL,
            random_state=3,
            optimizer=functools.partial(torch.optim.SGD, lr=0.1),
            train_step=zeroed,
        ).fit(x, y)
        initial, _ = _default_init((3, 16, 1), 3)
        assert all(np.array_equal(a, b) for a, b in zip(model.coefs_, initial, strict=True))

    def test_clipping_changes_the_fit_and_the_closure_step_does_not(self) -> None:
        def clipped(step: TrainStep) -> None:
            step.closure()
            torch.nn.utils.clip_grad_norm_(step.module.parameters(), max_norm=1e-8)
            step.optimizer.step()

        x, y = _regression()
        plain = TorchMLPRegressor(**SMALL, random_state=3).fit(x, y)
        clip = TorchMLPRegressor(**SMALL, random_state=3, train_step=clipped).fit(x, y)
        assert not np.allclose(clip.predict(x), plain.predict(x))
        closure = TorchMLPRegressor(
            **SMALL, random_state=3, train_step=lambda step: step.optimizer.step(step.closure)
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

        TorchMLPRegressor(**SMALL, random_state=3, lr_scheduler=build, train_step=step).fit(
            *_regression()
        )
        assert seen and all(item is schedulers[0] for item in seen)


class TestTrainFn:
    def test_it_receives_the_fit_data_and_generator(self) -> None:
        seen: dict[str, Any] = {}

        def spy(module: Any, data: TrainingData, *, generator: Any) -> None:
            seen.update(data=data, draw=torch.rand(4, generator=generator))

        x, y = _regression()
        weights = _zero_weights()
        model = TorchMLPRegressor(**SMALL, random_state=3, train_fn=spy).fit(
            x, y, sample_weight=weights
        )
        data = seen["data"]
        assert torch.equal(data.weights, torch.as_tensor(weights, dtype=torch.float32))
        train_rows, validation_rows = validation_split(
            300, 0.2, np.random.default_rng(3), weights=weights
        )
        assert np.array_equal(data.train_rows.numpy(), train_rows)
        assert np.array_equal(data.validation_rows.numpy(), validation_rows)
        initial, generator = _default_init((3, 16, 1), 3)
        assert torch.equal(seen["draw"], torch.rand(4, generator=generator))
        # A function that trains nothing leaves the initialization.
        assert all(np.array_equal(a, b) for a, b in zip(model.coefs_, initial, strict=True))
        assert model.training_record is None and model.n_epochs_ is None
        assert data.settings["lr"] == 3e-3

    def test_a_returned_record_is_stored(self) -> None:
        record = TrainingRecord(1, 1, (0.5,), ())
        model = TorchMLPRegressor(
            **SMALL, random_state=3, train_fn=lambda m, d, *, generator: record
        ).fit(*_regression())
        assert model.training_record is record and model.best_epoch_ == 1
        with pytest.raises(TypeError, match="TrainingRecord or None"):
            TorchMLPRegressor(**SMALL, train_fn=lambda m, d, *, generator: 1.0).fit(*_regression())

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
        moved = y.copy()
        moved[0] += 50.0
        heavy = weights.copy()
        heavy[0] = 0.0
        heavy[1] = 20.0
        for name, target, weight in (
            ("base", y, weights),
            ("moved", moved, weights),
            ("heavy", y, heavy),
        ):
            model = TorchMLPRegressor(**SMALL, random_state=3, train_fn=gradients(name))
            # A fixed target scale, so that moving a zero-weight row changes nothing else.
            model.fit(x, target, sample_weight=weight)
        assert all(torch.equal(a, b) for a, b in zip(grads["base"], grads["moved"], strict=True))
        assert not all(
            torch.allclose(a, b) for a, b in zip(grads["base"], grads["heavy"], strict=True)
        )

    def test_refusals(self) -> None:
        x, y = _regression()

        def poison(module: Any, data: TrainingData, *, generator: Any) -> None:
            with torch.no_grad():
                next(module.parameters())[0, 0] = float("nan")

        with pytest.raises(ValueError, match="non-finite"):
            TorchMLPRegressor(**SMALL, train_fn=poison).fit(x, y)
        with pytest.raises(ValueError, match="replaces the package's training loop"):
            TorchMLPRegressor(
                **SMALL, train_fn=poison, optimizer=functools.partial(torch.optim.SGD, lr=0.1)
            ).fit(x, y)
        with pytest.raises(ValueError, match="keep_optimizer_state"):
            TorchMLPRegressor(**SMALL, train_fn=poison, keep_optimizer_state=True).fit(x, y)

    @pytest.mark.parametrize("change", ["hook", "forward"])
    def test_a_changed_default_network_is_refused(self, change: str) -> None:
        def train_fn(module: Any, data: TrainingData, *, generator: Any) -> None:
            if change == "hook":
                module.register_forward_hook(lambda mod, args, out: out + 1.0)
            else:
                module.forward = lambda x: torch.zeros(x.shape[0], 1)

        with pytest.raises(ValueError, match="changed what the network computes"):
            TorchMLPRegressor(**SMALL, random_state=3, train_fn=train_fn).fit(*_regression())

    def test_a_float64_module_is_brought_back_to_cpu_float32(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        moves: list[dict[str, Any]] = []
        original = torch.nn.Module.to

        def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
            moves.append(kwargs)
            return original(self, *args, **kwargs)

        def double(module: Any, data: TrainingData, *, generator: Any) -> None:
            module.double()

        monkeypatch.setattr(torch.nn.Module, "to", spy)
        x, y = _regression()
        model = TorchMLPRegressor(**SMALL, module=Rowwise, random_state=3, train_fn=double).fit(
            x, y
        )
        assert {"device": "cpu", "dtype": torch.float32} in moves
        assert all(value.dtype == np.float32 for value in model.state_.values())
        assert np.all(np.isfinite(model.predict(x)))


class TestSeedingWithHooks:
    @staticmethod
    def _global(spec: ModuleSpec, generator: Any) -> Any:
        # nn.Linear's own initialization draws from torch's global generator.
        return torch.nn.Sequential(
            torch.nn.Linear(spec.n_inputs, 8), torch.nn.Tanh(), torch.nn.Linear(8, spec.n_outputs)
        )

    def test_a_global_generator_factory_is_a_function_of_the_seed(self) -> None:
        x, y = _regression()
        torch.manual_seed(1)
        state = torch.get_rng_state()
        first = TorchMLPRegressor(**SMALL, module=self._global, random_state=3).fit(x, y)
        assert torch.equal(torch.get_rng_state(), state)
        torch.manual_seed(99)
        second = TorchMLPRegressor(**SMALL, module=self._global, random_state=3).fit(x, y)
        other = TorchMLPRegressor(**SMALL, module=self._global, random_state=4).fit(x, y)
        assert np.array_equal(first.predict(x), second.predict(x))
        assert not np.array_equal(first.predict(x), other.predict(x))

    def test_the_fork_is_not_the_fit_generator(self) -> None:
        draws: dict[str, Any] = {}

        def train_fn(module: Any, data: TrainingData, *, generator: Any) -> None:
            draws["global"] = torch.rand(4)
            draws["fit"] = torch.rand(4, generator=generator_for(torch, 3))

        TorchMLPRegressor(**SMALL, random_state=3, train_fn=train_fn).fit(*_regression())
        assert not torch.equal(draws["global"], draws["fit"])

    def test_mutation_without_the_fork_moves_the_caller_state(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import contextlib

        from cleverly.learners.torch import mlp

        @contextlib.contextmanager
        def unforked(torch_: Any, seed: int, *, active: bool) -> Any:
            if active:
                torch_.manual_seed(seed)
            yield

        monkeypatch.setattr(mlp, "user_random", unforked)
        state = torch.get_rng_state()
        TorchMLPRegressor(**SMALL, module=self._global, random_state=3).fit(*_regression())
        assert not torch.equal(torch.get_rng_state(), state)


class TestAccessors:
    @pytest.mark.parametrize("hooked", [False, True])
    def test_the_maps_reproduce_the_prediction(self, hooked: bool) -> None:
        x, y = _classification(classes=3)
        settings = {"module": Rowwise} if hooked else {}
        model = TorchMLPClassifier(**SMALL, random_state=0, **settings).fit(x, y)
        module = model.build_module()
        assert not module.training
        with torch.no_grad():
            outputs = module(model.to_tensor(x))
        np.testing.assert_allclose(
            model.from_outputs(outputs), model.predict_proba(x), rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            model.from_outputs(outputs.double()), model.from_outputs(outputs.numpy()), rtol=1e-12
        )
        other = model.build_module()
        assert other is not module
        before = model.predict_proba(x)
        with torch.no_grad():
            for parameter in other.parameters():
                parameter.zero_()
        assert np.array_equal(model.predict_proba(x), before)

    def test_the_regressor_maps(self) -> None:
        x, y = _regression()
        model = TorchMLPRegressor(**SMALL, random_state=0).fit(x, y)
        with torch.no_grad():
            outputs = model.build_module()(model.to_tensor(x))
        np.testing.assert_allclose(
            model.from_outputs(outputs), model.predict(x), rtol=1e-5, atol=1e-6
        )

    def test_the_optimizer_state_is_the_kept_epoch(self) -> None:
        # A wide network on a small noisy sample overfits, so the kept epoch is not the last.
        rng = np.random.default_rng(0)
        x = rng.normal(size=(120, 3))
        y = rng.normal(size=120)
        model = TorchMLPRegressor(
            hidden=(64, 64), max_epochs=200, patience=30, random_state=0, keep_optimizer_state=True
        ).fit(x, y)
        assert model.best_epoch_ < model.n_epochs_
        state = model.optimizer_state_
        steps_per_epoch = int(np.ceil(96 / 128))
        step = float(state["state"][0]["step"])
        assert step == steps_per_epoch * model.best_epoch_
        assert step != steps_per_epoch * model.n_epochs_
        optimizer = torch.optim.AdamW(model.build_module().parameters())
        optimizer.load_state_dict(state)
        with pytest.raises(AttributeError, match="keep_optimizer_state=True"):
            _ = TorchMLPRegressor(**SMALL, random_state=0).fit(x, y).optimizer_state_


class TestPickling:
    @pytest.mark.parametrize("dumps", [pickle.dumps, cloudpickle.dumps])
    def test_the_numpy_path_unpickles_and_predicts_without_torch(
        self, dumps: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        x, y = _regression()
        model = TorchMLPRegressor(**SMALL, random_state=0, keep_optimizer_state=True).fit(x, y)
        blob = dumps(model)
        expected = model.predict(x)
        monkeypatch.setitem(sys.modules, "torch", None)
        restored = pickle.loads(blob)
        assert np.array_equal(restored.predict(x), expected)

    @pytest.mark.parametrize("dumps", [pickle.dumps, cloudpickle.dumps])
    def test_the_torch_path_round_trips_with_a_lambda_factory(
        self, dumps: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        x, y = _regression()
        model = TorchMLPRegressor(
            **SMALL, random_state=0, module=lambda spec, g: Rowwise(spec, g)
        ).fit(x, y)
        expected = model.predict(x)
        blob = dumps(model)
        # Pickling packs the hooks into a copy of the state and leaves the learner as it was.
        assert model.module is not None and "_hooks" not in model.__dict__
        restored = pickle.loads(blob)
        assert "_module_cache" not in restored.__dict__ or restored._module_cache is None
        assert np.array_equal(restored.predict(x), expected)
        monkeypatch.setitem(sys.modules, "torch", None)
        hidden = pickle.loads(blob)
        with pytest.raises(ImportError, match="torch"):
            hidden.predict(x)

    def test_a_deep_copy_keeps_the_hook_objects(self) -> None:
        """A deep copy is no pickle: a factory, like any function, is shared, not rebuilt."""
        x, y = _regression()
        model = TorchMLPRegressor(**SMALL, random_state=0, module=rowwise).fit(x, y)
        twin = copy.deepcopy(model)
        assert twin.module is rowwise
        assert np.array_equal(twin.predict(x), model.predict(x))

    def test_a_saved_result_with_a_hooked_learner_needs_torch_to_load(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Plan 3.7.4: the load names torch and the hooked learner, not a bare pickle error."""
        import cleverly
        from cleverly.datasets import make_linear_ate
        from cleverly.estimators import TMLE

        class Inline(torch.nn.Module):
            """Defined in the test, so cloudpickle stores the class by value with its torch base."""

            def __init__(self, spec: ModuleSpec, generator: Any) -> None:
                super().__init__()
                self.layer = linear_layer(torch, spec.n_inputs, spec.n_outputs, generator)

            def forward(self, x: Any) -> Any:
                return self.layer(x)

        frame = make_linear_ate(n=200, seed=1)[0]
        result = (
            TMLE(
                outcome_learner=TorchMLPRegressor(**SMALL, module=lambda s, g: Inline(s, g)),
                treatment_learner=LogisticRegression(),
                n_folds=2,
                random_state=0,
                estimands=["ate"],
                q_bounds=(-30.0, 30.0),
            )
            .fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2", "W3", "W4"])
            .single()
        )
        path = result.save(tmp_path / "hooked.joblib")
        # Control: with torch the result loads as saved.
        assert cleverly.load(path)["ate"].psi == result["ate"].psi
        for name in [name for name in sys.modules if name.split(".")[0] == "torch"]:
            monkeypatch.setitem(sys.modules, name, None)
        with pytest.raises(
            ImportError, match=r"TorchMLPRegressor was saved with `module=`"
        ) as error:
            cleverly.load(path)
        assert "needs PyTorch" in str(error.value)
        assert "pip install cleverly[torch]" in str(error.value)


class TestPredictBatchSize:
    def test_a_small_batch_agrees_on_the_torch_path(self) -> None:
        x, y = _regression()
        model = TorchMLPRegressor(**SMALL, random_state=0, module=Rowwise).fit(x, y)
        whole = model.predict(x)
        # The same fitted network, so the two predictions differ only in their chunking.
        chunked = model.set_params(predict_batch_size=7).predict(x)
        # float32 rounding: BLAS may pick another kernel for another block size.
        np.testing.assert_allclose(chunked, whole, rtol=1e-5, atol=1e-6)

    def test_refusals(self) -> None:
        x, y = _regression()
        with pytest.raises(ValueError, match="predicts in NumPy in one pass"):
            TorchMLPRegressor(**SMALL, predict_batch_size=7).fit(x, y)
        with pytest.raises(ValueError, match="positive integer"):
            TorchMLPRegressor(**SMALL, module=Rowwise, predict_batch_size=0).fit(x, y)
        with pytest.raises(ValueError, match="lr_scheduler_interval"):
            TorchMLPRegressor(**SMALL, lr_scheduler_interval="batch").fit(x, y)

"""A minimal scikit-learn regressor on :mod:`cleverly.learners.torch._core`, for the core's tests.

The package ships no learner on the core, so ``test_torch_core.py`` drives it through this one.
It is the smallest wrapper that reaches every part of the core: the seeding, the thread limit,
the validation split, :func:`~cleverly.learners.torch._core.train` with each hook, a
``train_fn`` loop, the fresh-module and row-independence refusals, and :class:`PackedHooks`.
It predicts with the trained torch module, so it needs PyTorch to fit and to predict.
"""

from __future__ import annotations

import types
from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from cleverly.learners.torch._core import (
    ModuleSpec,
    PackedHooks,
    TrainingData,
    TrainingRecord,
    check_fresh_module,
    check_row_independence,
    fit_threads,
    generator_for,
    linear_layer,
    live_torch_object,
    mini_batch_loss,
    numpy_tree,
    register_trained,
    require_torch,
    resolve_seed,
    standardize,
    tensor_versions,
    torch_tree,
    train,
    user_random,
    validation_split,
)

#: The hooks, which pickling packs into :class:`PackedHooks`.
HOOKS = ("module", "param_groups", "optimizer", "lr_scheduler", "train_step", "train_fn")

#: Width of the default network's one hidden layer.
WIDTH = 16


def default_module(torch: Any, spec: ModuleSpec, generator: Any) -> Any:
    """The default network: two layers drawn from the fit's generator, with a tanh between."""
    return torch.nn.Sequential(
        linear_layer(torch, spec.n_inputs, WIDTH, generator),
        torch.nn.Tanh(),
        linear_layer(torch, WIDTH, spec.n_outputs, generator),
    )


class CoreRegressor(RegressorMixin, BaseEstimator):  # numpydoc ignore=PR01
    """Squared-error regression on the standardized target, trained by the core."""

    def __init__(
        self,
        *,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 128,
        max_epochs: int = 30,
        patience: int = 5,
        validation_fraction: float = 0.2,
        random_state: Any = None,
        module: Callable[..., Any] | None = None,
        param_groups: Callable[[Any], Any] | None = None,
        optimizer: Callable[[Any], Any] | None = None,
        lr_scheduler: Callable[[Any], Any] | None = None,
        lr_scheduler_interval: str = "epoch",
        train_step: Callable[[Any], Any] | None = None,
        train_fn: Callable[..., Any] | None = None,
        keep_optimizer_state: bool = False,
    ) -> None:
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.module = module
        self.param_groups = param_groups
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.lr_scheduler_interval = lr_scheduler_interval
        self.train_step = train_step
        self.train_fn = train_fn
        self.keep_optimizer_state = keep_optimizer_state

    def _check_hooks(self) -> None:
        for name in HOOKS:
            value = getattr(self, name)
            kind = live_torch_object(value)
            if kind is not None:
                raise TypeError(f"{name}= takes a factory, not a live {kind}")

    def _build(self, torch: Any, spec: ModuleSpec, generator: Any) -> Any:
        if self.module is None:
            return default_module(torch, spec, generator)
        built = self.module(spec, generator)
        if not isinstance(built, torch.nn.Module):
            raise TypeError("module= must return a torch.nn.Module")
        return built

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> CoreRegressor:
        torch = require_torch(type(self).__name__)
        self._check_hooks()
        x = np.asarray(X, dtype=float).reshape(np.shape(X)[0], -1)
        target = np.asarray(y, dtype=float).reshape(-1)
        weights = np.ones(x.shape[0]) if sample_weight is None else np.asarray(sample_weight, float)
        seed = resolve_seed(self.random_state)
        centre, scale = standardize(x, weights)
        y_centre, y_scale = standardize(target.reshape(-1, 1), weights)
        self.x_centre_, self.x_scale_ = centre, scale
        self.y_centre_, self.y_scale_ = float(y_centre[0]), float(y_scale[0])
        train_rows, validation_rows = validation_split(
            x.shape[0],
            float(self.validation_fraction),
            np.random.default_rng(seed),
            weights=weights,
        )
        spec = ModuleSpec(int(x.shape[1]))
        user_module = self.module is not None
        active = user_module or self.train_step is not None or self.train_fn is not None
        kept: list[Any] | None = [] if self.keep_optimizer_state else None
        with fit_threads(torch), user_random(torch, seed, active=active):
            generator = generator_for(torch, seed)
            module = self._build(torch, spec, generator)
            if user_module:
                check_fresh_module(module)
                versions = tensor_versions(module)
            inputs = torch.as_tensor((x - centre) / scale, dtype=torch.float32)
            labels = torch.as_tensor(
                (target - self.y_centre_) / self.y_scale_, dtype=torch.float32
            ).reshape(-1, 1)
            tensor_weights = torch.as_tensor(weights, dtype=torch.float32)

            def loss(net: Any, batch: Any) -> Any:
                return ((net(batch[0]) - batch[1]) ** 2).reshape(-1)

            if self.train_fn is None:
                record = train(
                    torch,
                    module,
                    loss,
                    lambda rows: [inputs[rows], labels[rows]],
                    tensor_weights,
                    train_rows=train_rows,
                    validation_rows=validation_rows,
                    generator=generator,
                    lr=float(self.lr),
                    weight_decay=float(self.weight_decay),
                    batch_size=int(self.batch_size),
                    max_epochs=int(self.max_epochs),
                    patience=int(self.patience),
                    optimizer=self.optimizer,
                    param_groups=self.param_groups,
                    lr_scheduler=self.lr_scheduler,
                    lr_scheduler_interval=self.lr_scheduler_interval,
                    train_step=self.train_step,
                    restore_changed=user_module,
                    optimizer_state=kept,
                )
            else:
                record = self._run_train_fn(
                    torch,
                    module,
                    loss,
                    (inputs, labels),
                    tensor_weights,
                    train_rows,
                    validation_rows,
                    generator,
                )
            if user_module:
                register_trained(versions)
                check_row_independence(torch, module, inputs, train_rows, generator)
        self.spec_ = spec
        self.state_ = numpy_tree(dict(module.state_dict()))
        self._module = module
        self.training_record = record
        self._fit_seed = seed
        self._optimizer_state = None if kept is None else kept[0]
        return self

    def _run_train_fn(
        self,
        torch: Any,
        module: Any,
        loss: Any,
        tensors: tuple[Any, ...],
        weights: Any,
        train_rows: np.ndarray,
        validation_rows: np.ndarray,
        generator: Any,
    ) -> TrainingRecord | None:
        index = torch.as_tensor(train_rows, dtype=torch.long)
        mean_weight = float(weights[index].sum()) / int(index.numel())

        def batch_loss(rows: Any) -> Any:
            batch = [tensor[rows] for tensor in tensors]
            return mini_batch_loss(loss(module, batch), weights[rows], mean_weight)

        data = TrainingData(
            batch=lambda rows: [tensor[rows] for tensor in tensors],
            weights=weights,
            train_rows=index,
            validation_rows=torch.as_tensor(validation_rows, dtype=torch.long),
            loss=loss,
            batch_loss=batch_loss,
            settings=types.MappingProxyType({"lr": float(self.lr)}),
        )
        assert self.train_fn is not None
        record = self.train_fn(module, data, generator=generator)
        module.eval()
        return record

    def build_module(self) -> Any:
        """A new module holding the fitted weights, in ``eval()`` mode."""
        torch = require_torch(type(self).__name__)
        with user_random(torch, self._fit_seed, active=self.module is not None):
            module = self._build(torch, self.spec_, generator_for(torch, self._fit_seed))
        module.load_state_dict(torch_tree(torch, self.state_), strict=True)
        return module.to(dtype=torch.float32).eval()

    def _fitted_module(self) -> Any:
        """The trained module, rebuilt once after an unpickle."""
        if getattr(self, "_module", None) is None:
            self._module = self.build_module()
        return self._module

    def predict(self, X: Any) -> np.ndarray:
        torch = require_torch(type(self).__name__)
        x = np.asarray(X, dtype=float).reshape(np.shape(X)[0], -1)
        inputs = torch.as_tensor((x - self.x_centre_) / self.x_scale_, dtype=torch.float32)
        with fit_threads(torch), torch.no_grad():
            raw = self._fitted_module()(inputs).double().numpy().reshape(-1)
        return np.asarray(raw * self.y_scale_ + self.y_centre_)

    @property
    def optimizer_state_(self) -> dict[str, Any]:
        """The optimizer's ``state_dict`` at the kept epoch, as tensors."""
        if self._optimizer_state is None:
            raise AttributeError("optimizer_state_ needs keep_optimizer_state=True")
        return dict(torch_tree(require_torch(type(self).__name__), self._optimizer_state))

    def __getstate__(self) -> dict[str, Any]:
        state = dict(super().__getstate__())
        state.pop("_module", None)
        hooks = {name: state.pop(name) for name in HOOKS if state.get(name) is not None}
        if hooks:
            state["_hooks"] = PackedHooks(type(self).__name__, hooks)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        hooks = state.pop("_hooks", None)
        if isinstance(hooks, PackedHooks):  # ``copy.copy`` hands the state over as it is
            hooks = hooks.values
        super().__setstate__({**state, **hooks} if hooks else state)


__all__ = ["HOOKS", "WIDTH", "CoreRegressor", "default_module"]

"""Multilayer perceptrons as scikit-learn nuisance learners (roadmap X94 part (a)).

:class:`TorchMLPRegressor` and :class:`TorchMLPClassifier` are multilayer perceptrons, SiLU by
default and ReLU on request, trained by AdamW with early stopping on a validation share of the
rows passed to ``fit``.  They follow the scikit-learn estimator contract, so every nuisance slot
that takes a learner takes them, and so does a :class:`~cleverly.learners.SuperLearner` library.

A fitted learner keeps its weights as numpy arrays and predicts with numpy, so a fitted learner
pickles, clones and predicts without PyTorch; only ``fit`` imports it
(:mod:`cleverly.learners.torch._core`).  The design and, for the regressor, the target are
standardized with the weighted moments of the rows passed to ``fit``.

The networks have no dropout and no batch normalization: either makes a prediction depend on
the composition of a batch or on the module's mode, which a nuisance prediction must not.

**The defaults** were chosen by held-out error against the truth on three development laws
that no registered study uses: Friedman's first regression function, the Kang and Schafer
(2007) transformed covariates, and a law of sines and products of normal covariates, each with a
regression and a binary target, at n = 500, 2,000 and 10,000.  A ReLU network at the earlier
defaults (``lr=1e-3``, ``patience=20``) was not stopped too soon: at n = 2,000 a patience of
100 kept the same epoch in 13 of 18 fits and lowered no error by more than 1%.  The network
reached its validation minimum with a piecewise-linear fit of smooth functions.  The SiLU
activation ``x * sigmoid(x)`` (Elfwing, Uchibe and Doya 2018) is smooth.  With a rate of
``3e-3`` and a patience of 40 it lowered the geometric mean of the paired held-out error ratios
over both targets and the three sizes by about 41% on the Friedman law and 17% on the law of
sines, and left the Kang and Schafer law about level (0.97, 2-SE interval 0.91 to 1.03).  Three
of the 18 cells are worse, by 11% to 14%: the classifier on the law of sines and the regression
on the Kang and Schafer law at n = 500, and the Kang and Schafer classifier at n = 2,000.  A
single network fit costs about 1.5 times as much as at the earlier defaults on average, and up
to about 2 times at n = 10,000; a cross-fitted TMLE fit with three networks at n = 2,000 costs
about 1.4 times as much.
"""

from __future__ import annotations

import copy
import itertools
import sys
import types
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from ..._typing import FloatArray
from ._core import (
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

__all__ = ["TorchMLPClassifier", "TorchMLPRegressor"]


#: The hidden-layer activations, by name: the torch module's attribute and the numpy forward.
_ACTIVATIONS = ("silu", "relu")

#: The AdamW settings that an ``optimizer=`` factory replaces.
_DEFAULT_LR = 3e-3
_DEFAULT_WEIGHT_DECAY = 1e-4

#: Rows per forward pass on the torch path when ``predict_batch_size`` is ``None``.
_PREDICT_BATCH_SIZE = 4096

#: The hook parameters; a learner with none of them set fits and pickles as it shipped.
_HOOKS = ("module", "param_groups", "optimizer", "lr_scheduler", "train_step", "train_fn")

#: The hooks that take a callable, and the example each refusal of a live object gives.
_FACTORY_EXAMPLES = {
    "module": "`module=lambda spec, generator: MyNet(spec.n_inputs, spec.n_outputs)`",
    "param_groups": "`param_groups=lambda module: [{'params': module.parameters()}]`",
    "optimizer": "`optimizer=functools.partial(torch.optim.SGD, lr=0.05, momentum=0.9)`",
    "lr_scheduler": (
        "`lr_scheduler=lambda optimizer: torch.optim.lr_scheduler.StepLR(optimizer, 50)`"
    ),
    "train_step": "`train_step=lambda step: step.optimizer.step(step.closure)`",
    "train_fn": "`train_fn=my_loop`, defined as `def my_loop(module, data, *, generator)`",
}

#: What each factory builds, for the refusal of a live object.
_BUILDS = {
    "module": (
        "a new module",
        "each fold needs a network initialized from that fit's seed and trained on that "
        "fold's rows only",
    ),
    "optimizer": (
        "an optimizer from the parameters it is given",
        "each fold's optimizer must update that fold's new network and start without state",
    ),
    "lr_scheduler": (
        "a scheduler from the optimizer it is given",
        "each fold's scheduler must drive that fold's new optimizer from its first step",
    ),
}


def _check_activation(activation: Any) -> str:
    if activation not in _ACTIVATIONS:
        raise ValueError(f"activation must be one of {_ACTIVATIONS}; got {activation!r}")
    return str(activation)


def _activate(hidden: FloatArray, activation: str) -> FloatArray:
    """The numpy activation the fitted module applied after each hidden layer."""
    if activation == "silu":
        return hidden * expit(hidden)
    return np.maximum(hidden, 0.0)


def _numpy_forward(
    hidden: FloatArray, coefs: list[FloatArray], intercepts: list[FloatArray], activation: str
) -> FloatArray:
    """The default network's forward pass in numpy, from standardized inputs."""
    last = len(coefs) - 1
    for index, (weight, bias) in enumerate(zip(coefs, intercepts, strict=True)):
        hidden = hidden @ weight + bias
        if index < last:
            hidden = _activate(hidden, activation)
    return hidden


def _check_hidden(hidden: Any) -> tuple[int, ...]:
    layers = tuple(int(width) for width in hidden)
    if not layers or any(width < 1 for width in layers):
        raise ValueError(f"hidden must be a non-empty sequence of positive widths; got {hidden!r}")
    return layers


def _prepare(x: Any, y: Any, sample_weight: Any) -> tuple[FloatArray, FloatArray, FloatArray]:
    matrix = np.asarray(x, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    target = np.asarray(y).reshape(-1)
    if matrix.shape[0] != target.shape[0]:
        raise ValueError(f"X has {matrix.shape[0]} rows and y has {target.shape[0]}")
    if sample_weight is None:
        weights = np.ones(matrix.shape[0])
    else:
        weights = np.asarray(sample_weight, dtype=float).reshape(-1)
        if weights.shape[0] != matrix.shape[0] or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("sample_weight must be non-negative, one per row, with a positive sum")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("X holds a non-finite value")
    return matrix, target, weights


def _check_finite_state(torch: Any, module: Any) -> None:
    for key, value in module.state_dict().items():
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(
                f"training left a non-finite value in the network's {key!r}; lower the "
                "learning rate or check the training function"
            )


class _MLPBase(BaseEstimator):  # numpydoc ignore=PR01
    """The shared training and numpy forward pass of the two perceptrons."""

    coefs_: Any
    intercepts_: Any

    def __init__(
        self,
        hidden: tuple[int, ...] = (64, 64),
        *,
        activation: str = "silu",
        lr: float = _DEFAULT_LR,
        weight_decay: float = _DEFAULT_WEIGHT_DECAY,
        batch_size: int = 128,
        max_epochs: int = 500,
        patience: int = 40,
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
        predict_batch_size: int | None = None,
    ) -> None:
        self.hidden = hidden
        self.activation = activation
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
        self.predict_batch_size = predict_batch_size

    def _checked_parameters(self) -> tuple[tuple[int, ...], str]:
        """The hidden widths and the activation, after every parameter is checked."""
        layers = _check_hidden(self.hidden)
        activation = _check_activation(self.activation)
        if not 0.0 <= float(self.validation_fraction) < 1.0:
            raise ValueError("validation_fraction must be in [0, 1)")
        for name in ("batch_size", "max_epochs", "patience"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer; got {value!r}")
        self._check_torch_hooks()
        return layers, activation

    def _check_torch_hooks(self) -> None:
        """Refuse a live torch object, a non-callable hook, or hooks that cannot combine.

        :func:`cleverly.learners.library._validate_learner` calls this on every learner nested
        in a slot's learner when torch is imported, so the refusal comes before any fit.
        """
        owner = type(self).__name__
        for name, example in _FACTORY_EXAMPLES.items():
            value = getattr(self, name)
            if value is None:
                continue
            kind = live_torch_object(value)
            if kind is not None:
                builds, why = _BUILDS.get(
                    name, ("a new object", "each fold needs objects built for that fit")
                )
                raise TypeError(
                    f"`{owner}({name}=...)` takes a function that builds {builds}, not "
                    f"{'an' if kind == 'optimizer' else 'a'} {kind}: a cross-fitted estimator "
                    "fits the learner once per fold, and "
                    f"{why}. Pass, for example, {example}."
                )
            if not callable(value):
                raise TypeError(
                    f"`{owner}({name}=...)` must be a callable or None; got "
                    f"{type(value).__name__}. Pass, for example, {example}."
                )
        if self.lr_scheduler_interval not in ("epoch", "step"):
            raise ValueError(
                "lr_scheduler_interval must be 'epoch' or 'step'; got "
                f"{self.lr_scheduler_interval!r}"
            )
        if not isinstance(self.keep_optimizer_state, (bool, np.bool_)):
            raise TypeError("keep_optimizer_state must be True or False")
        if self.train_fn is not None:
            beside = [
                name
                for name in ("param_groups", "optimizer", "lr_scheduler", "train_step")
                if getattr(self, name) is not None
            ]
            if self.keep_optimizer_state:
                beside.append("keep_optimizer_state=True")
            if self.lr_scheduler_interval != "epoch":
                beside.append("lr_scheduler_interval")
            if beside:
                raise ValueError(
                    f"train_fn= replaces the package's training loop, which {', '.join(beside)} "
                    "configure; set those inside the training function instead"
                )
        if self.optimizer is not None and (
            float(self.lr) != _DEFAULT_LR or float(self.weight_decay) != _DEFAULT_WEIGHT_DECAY
        ):
            raise ValueError(
                "lr and weight_decay configure the package's AdamW, which optimizer= "
                "replaces, so they would be ignored; set them in the optimizer factory"
            )
        if self.predict_batch_size is not None:
            size = self.predict_batch_size
            if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
                raise ValueError(f"predict_batch_size must be a positive integer; got {size!r}")
            if self.module is None:
                raise ValueError(
                    "the default network predicts in NumPy in one pass; predict_batch_size "
                    "applies to a network built by `module=`"
                )

    def _hooked(self) -> bool:
        return any(getattr(self, name) is not None for name in _HOOKS)

    def _build_default(
        self, torch: Any, dims: tuple[int, ...], activation: str, generator: Any
    ) -> Any:
        blocks: list[Any] = []
        for index, (fan_in, fan_out) in enumerate(itertools.pairwise(dims)):
            blocks.append(linear_layer(torch, fan_in, fan_out, generator))
            if index < len(dims) - 2:
                blocks.append(torch.nn.SiLU() if activation == "silu" else torch.nn.ReLU())
        return torch.nn.Sequential(*blocks)

    def _build_user(self, torch: Any, spec: ModuleSpec, generator: Any) -> Any:
        assert self.module is not None
        module = self.module(spec, generator)
        if not isinstance(module, torch.nn.Module):
            raise TypeError(
                f"`{type(self).__name__}(module=...)` must return a torch.nn.Module; got "
                f"{type(module).__name__}"
            )
        return module

    def _fit_network(
        self,
        matrix: FloatArray,
        target: FloatArray,
        weights: FloatArray,
        *,
        outputs: int,
        loss_kind: str,
        strata: FloatArray | None,
    ) -> None:
        torch = require_torch(type(self).__name__)
        layers, activation = self._checked_parameters()
        seed = resolve_seed(self.random_state)
        rng = np.random.default_rng(seed)
        centre, scale = standardize(matrix, weights)
        scaled = (matrix - centre) / scale
        train_rows, validation_rows = validation_split(
            matrix.shape[0], float(self.validation_fraction), rng, strata=strata, weights=weights
        )
        user_module = self.module is not None
        task = {"squared": "regression", "binary": "binary"}.get(loss_kind, "multiclass")
        spec = ModuleSpec(int(matrix.shape[1]), int(outputs), task)
        active = user_module or self.train_step is not None or self.train_fn is not None
        kept_state: list[Any] | None = [] if self.keep_optimizer_state else None
        with fit_threads(torch), user_random(torch, seed, active=active):
            generator = generator_for(torch, seed)
            if user_module:
                module = self._build_user(torch, spec, generator)
                check_fresh_module(module)
                versions = tensor_versions(module)
            else:
                dims = (matrix.shape[1], *layers, outputs)
                module = self._build_default(torch, dims, activation, generator)
            inputs = torch.as_tensor(scaled, dtype=torch.float32)
            if loss_kind == "squared":
                labels = torch.as_tensor(target, dtype=torch.float32).reshape(-1, 1)

                def loss(net: Any, batch: Any) -> Any:
                    return ((net(batch[0]) - batch[1]) ** 2).reshape(-1)

            elif loss_kind == "binary":
                labels = torch.as_tensor(target, dtype=torch.float32).reshape(-1, 1)

                def loss(net: Any, batch: Any) -> Any:
                    return torch.nn.functional.binary_cross_entropy_with_logits(
                        net(batch[0]), batch[1], reduction="none"
                    ).reshape(-1)

            else:
                labels = torch.as_tensor(target.astype(np.int64), dtype=torch.long)

                def loss(net: Any, batch: Any) -> Any:
                    return torch.nn.functional.cross_entropy(
                        net(batch[0]), batch[1], reduction="none"
                    )

            if user_module:
                self._check_output_shape(torch, module, inputs, spec)
            tensor_weights = torch.as_tensor(weights, dtype=torch.float32)
            record: TrainingRecord | None
            if self.train_fn is None:
                record = train(
                    torch,
                    module,
                    loss,
                    (inputs, labels),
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
                    optimizer_state=kept_state,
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
            if self._hooked():
                _check_finite_state(torch, module)
            if user_module:
                register_trained(versions)
                check_row_independence(torch, module, inputs, train_rows, generator)
                self.coefs_ = None
                self.intercepts_ = None
                self.state_ = numpy_tree(dict(module.state_dict()))
                try:
                    self._module_cache: Any = copy.deepcopy(module)
                except Exception:  # a module that cannot be copied is rebuilt on first use
                    self._module_cache = None
            else:
                linear = [block for block in module if isinstance(block, torch.nn.Linear)]
                self.coefs_ = [
                    block.weight.detach().numpy().astype(float).T.copy() for block in linear
                ]
                self.intercepts_ = [
                    block.bias.detach().numpy().astype(float).copy() for block in linear
                ]
                self.state_ = None
                self._module_cache = None
                if self.train_fn is not None:
                    self._check_numpy_forward(torch, module, inputs, train_rows, activation)
        self.spec_ = spec
        self._fit_seed = seed
        self.activation_ = activation
        self.x_centre_ = centre
        self.x_scale_ = scale
        self.n_features_in_ = matrix.shape[1]
        self.training_ = record
        self.n_epochs_ = None if record is None else record.n_epochs
        self.best_epoch_ = None if record is None else record.best_epoch
        self._optimizer_state = None if kept_state is None else kept_state[0]

    def _check_output_shape(self, torch: Any, module: Any, inputs: Any, spec: ModuleSpec) -> None:
        probe = inputs[: min(2, inputs.shape[0])]
        was_training = module.training
        module.eval()
        with torch.no_grad():
            produced = module(probe)
        module.train(was_training)
        expected = (probe.shape[0], spec.n_outputs)
        shape = tuple(getattr(produced, "shape", ()))
        if shape != expected:
            raise ValueError(
                f"the module that `module=` built returns outputs of shape {shape} for a batch of "
                f"{probe.shape[0]} rows; this learner needs {expected} "
                f"(spec.n_outputs = {spec.n_outputs}, task {spec.task!r})"
            )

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
        train_index = torch.as_tensor(train_rows, dtype=torch.long)
        total = float(weights[train_index].sum())
        if not total > 0.0:
            raise ValueError("the training rows carry no weight; pass weights with a positive sum")
        mean_weight = total / int(train_index.numel())

        def batch_loss(rows: Any) -> Any:
            batch = [tensor[rows] for tensor in tensors]
            return mini_batch_loss(loss(module, batch), weights[rows], mean_weight)

        data = TrainingData(
            tensors=tensors,
            weights=weights,
            train_rows=train_index,
            validation_rows=torch.as_tensor(validation_rows, dtype=torch.long),
            loss=loss,
            batch_loss=batch_loss,
            settings=types.MappingProxyType(
                {
                    "lr": float(self.lr),
                    "weight_decay": float(self.weight_decay),
                    "batch_size": int(self.batch_size),
                    "max_epochs": int(self.max_epochs),
                    "patience": int(self.patience),
                }
            ),
        )
        assert self.train_fn is not None
        record = self.train_fn(module, data, generator=generator)
        if record is not None and not isinstance(record, TrainingRecord):
            raise TypeError(
                f"train_fn= must return a TrainingRecord or None; got {type(record).__name__}"
            )
        module.to(device="cpu", dtype=torch.float32)
        module.eval()
        return record

    def _check_numpy_forward(
        self, torch: Any, module: Any, inputs: Any, rows: np.ndarray, activation: str
    ) -> None:
        """Refuse a ``train_fn`` that changed what the default network computes."""
        probe = inputs[torch.as_tensor(rows[:16], dtype=torch.long)]
        with torch.no_grad():
            expected = module(probe).double().numpy()
        try:
            produced = _numpy_forward(
                probe.double().numpy(), self.coefs_, self.intercepts_, activation
            )
            gap = float(np.max(np.abs(produced - expected)))
        except ValueError:
            gap = float("inf")
        scale = max(float(np.max(np.abs(expected))), 1.0)
        if not gap <= 1e-4 * scale:
            raise ValueError(
                "`train_fn` changed what the network computes (its layers, a forward hook or "
                "its `forward`), so the NumPy prediction would not be the network you trained. "
                "To train another architecture, build it with `module=`."
            )

    def __getstate__(self) -> dict[str, Any]:
        # A copy: on Python 3.11+ the inherited state is the instance's own ``__dict__``.
        state = dict(super().__getstate__())
        state.pop("_module_cache", None)
        hooks = {name: state.pop(name) for name in _HOOKS if state.get(name) is not None}
        if hooks:
            state["_hooks"] = PackedHooks(type(self).__name__, hooks)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        hooks = state.pop("_hooks", None)
        super().__setstate__({**state, **hooks} if hooks else state)

    def _torch_module(self) -> Any:
        """The fitted user module, rebuilt once per learner object, in ``eval()`` mode."""
        cached = getattr(self, "_module_cache", None)
        if cached is None:
            cached = self._rebuild()
            self._module_cache = cached
        return cached

    def _rebuild(self) -> Any:
        torch = require_torch(type(self).__name__)
        with user_random(torch, self._fit_seed, active=True):
            module = self._build_user(torch, self.spec_, generator_for(torch, self._fit_seed))
        module.load_state_dict(torch_tree(torch, self.state_), strict=True)
        module.to(dtype=torch.float32)
        module.eval()
        return module

    def _checked_matrix(self, x: Any) -> FloatArray:
        matrix = np.asarray(x, dtype=float)
        if matrix.ndim == 1:
            matrix = matrix.reshape(-1, 1)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {matrix.shape[1]} columns; the fit had {self.n_features_in_}")
        return matrix

    def _forward(self, x: Any) -> FloatArray:
        matrix = self._checked_matrix(x)
        hidden = (matrix - self.x_centre_) / self.x_scale_
        if self.state_ is None:
            return _numpy_forward(hidden, self.coefs_, self.intercepts_, self.activation_)
        torch = require_torch(type(self).__name__)
        module = self._torch_module()
        size = self.predict_batch_size or _PREDICT_BATCH_SIZE
        inputs = torch.as_tensor(hidden, dtype=torch.float32)
        chunks = []
        with fit_threads(torch), torch.no_grad():
            for start in range(0, inputs.shape[0], size):
                chunks.append(module(inputs[start : start + size]).double().numpy())
        if not chunks:
            return np.zeros((0, self.spec_.n_outputs))
        return np.concatenate(chunks, axis=0)

    def build_module(self) -> Any:
        """A new ``torch.nn.Module`` holding the fitted weights, in ``eval()`` mode.

        On the default network it is the package's ``torch.nn.Sequential`` rebuilt from
        ``coefs_`` and ``intercepts_``; with ``module=`` it is the factory's module with
        ``state_`` loaded.  It maps the output of :meth:`to_tensor` to what :meth:`from_outputs`
        reads.  Each call returns a new object, so changing it leaves the learner as fitted.

        Returns
        -------
        torch.nn.Module
            The fitted network.

        Raises
        ------
        ImportError
            When PyTorch is not installed.
        ValueError
            For a single-class classifier, which fits no network.
        """
        torch = require_torch(type(self).__name__)
        if self.state_ is not None:
            return self._rebuild()
        if not self.coefs_:
            raise ValueError("a fit on a single class builds no network")
        blocks: list[Any] = []
        last = len(self.coefs_) - 1
        for index, (weight, bias) in enumerate(zip(self.coefs_, self.intercepts_, strict=True)):
            layer = torch.nn.utils.skip_init(
                torch.nn.Linear, weight.shape[0], weight.shape[1], dtype=torch.float32
            )
            with torch.no_grad():
                layer.weight.copy_(torch.as_tensor(weight.T, dtype=torch.float32))
                layer.bias.copy_(torch.as_tensor(bias, dtype=torch.float32))
            blocks.append(layer)
            if index < last:
                blocks.append(torch.nn.SiLU() if self.activation_ == "silu" else torch.nn.ReLU())
        return torch.nn.Sequential(*blocks).eval()

    def to_tensor(self, X: Any, *, device: Any = None) -> Any:
        """The learner's input map: ``X`` standardized as the network was trained on it.

        Parameters
        ----------
        X : array-like
            ``(m, p)`` design.
        device : str, torch.device or None
            Where to put the tensor; ``None`` keeps it on CPU.

        Returns
        -------
        torch.Tensor
            ``(m, p)`` ``float32`` tensor, ``(X - x_centre_) / x_scale_``.
        """
        torch = require_torch(type(self).__name__)
        matrix = self._checked_matrix(X)
        tensor = torch.as_tensor((matrix - self.x_centre_) / self.x_scale_, dtype=torch.float32)
        return tensor if device is None else tensor.to(device)

    def from_outputs(self, outputs: Any) -> FloatArray:
        """The learner's output map: the prediction from the network's raw outputs.

        Parameters
        ----------
        outputs : torch.Tensor or array-like
            ``(m, n_outputs)`` outputs of :meth:`build_module`'s module, on any device and of
            any float dtype.

        Returns
        -------
        ndarray
            ``predict`` for the regressor and ``predict_proba`` for the classifier, in
            ``float64``.
        """
        if hasattr(outputs, "detach"):
            torch = sys.modules["torch"]
            raw = outputs.detach().to(device="cpu", dtype=torch.float64).numpy()
        else:
            raw = np.asarray(outputs, dtype=float)
        if raw.ndim == 1:
            raw = raw.reshape(-1, 1)
        return self._output_map(raw)

    def _output_map(self, raw: FloatArray) -> FloatArray:
        raise NotImplementedError

    @property
    def training_record(self) -> TrainingRecord | None:
        """The epochs and the training and validation losses of the fit.

        Returns
        -------
        TrainingRecord or None
            The record of the last ``fit``; ``None`` after a ``train_fn`` that returned none.
        """
        return self.training_

    @property
    def optimizer_state_(self) -> dict[str, Any]:
        """The optimizer's ``state_dict`` at the kept epoch, with ``keep_optimizer_state=True``.

        It is taken with the kept weights, so it matches :meth:`build_module`; with nothing held
        for validation it is the state at the last epoch.  Load it into a new optimizer over a
        built module's parameters for a warm restart.

        Returns
        -------
        dict
            The ``state_dict``, holding tensors.

        Raises
        ------
        AttributeError
            When the fit did not keep it.
        """
        kept = getattr(self, "_optimizer_state", None)
        if kept is None:
            raise AttributeError(
                "optimizer_state_ is kept only by a fit with keep_optimizer_state=True"
            )
        return torch_tree(require_torch(type(self).__name__), kept)


class TorchMLPRegressor(RegressorMixin, _MLPBase):
    """A multilayer perceptron regressor trained with PyTorch.

    Squared-error loss on the standardized target, AdamW, mini-batches, and early stopping on
    ``validation_fraction`` of the rows passed to ``fit``.  Needs ``cleverly[torch]`` to fit.

    Parameters
    ----------
    hidden : tuple of int, default (64, 64)
        Widths of the hidden layers.  On the development laws of
        :mod:`cleverly.learners.torch.mlp`, a wider (128, 128) SiLU network and a deeper
        (64, 64, 64) ReLU network did no better.
    activation : {"silu", "relu"}, default "silu"
        The hidden-layer activation.  SiLU is smooth and fit the smooth development laws with
        less error than ReLU; ``"relu"`` gives the piecewise-linear network that the rate
        theorems of Farrell, Liang and Misra (2021) study.
    lr : float, default 3e-3
        AdamW learning rate.  On the Friedman regression at n = 500, where an epoch is three or
        four steps, a SiLU network at ``1e-3`` had 3.8 times the error of one at ``3e-3`` (both
        at a patience of 20).
    weight_decay : float, default 1e-4
        AdamW decoupled weight decay.  ``1e-1`` helped two development laws and nearly doubled
        the error on the third at n = 10,000, so the light default stays.
    batch_size : int, default 128
        Rows per mini-batch.
    max_epochs : int, default 500
        Epoch cap.  Early stopping ends most fits well before it.
    patience : int, default 40
        Epochs without a lower validation loss before training stops.  At the rate of ``3e-3``
        a patience of 20 left errors up to about 40% larger at n = 500.
    validation_fraction : float, default 0.2
        Share of the rows held out for early stopping.  ``0``, or fewer than ten held rows, trains
        for ``max_epochs`` with nothing held.
    random_state : int, numpy RandomState, numpy Generator or None, default None
        Seed of the initialization, the batch order and the validation split.
    module : callable or None, default None
        ``module(spec, generator)`` builds the network in place of the package's own, as a
        new ``torch.nn.Module`` on each call: ``spec`` is a :class:`ModuleSpec` and
        ``generator`` the fit's seeded ``torch.Generator``.  A live module is refused,
        because a cross-fitted estimator fits the learner once per fold.  The fitted learner
        then predicts with that module (needs PyTorch), and ``hidden`` and ``activation`` are
        not used.
    param_groups : callable or None, default None
        ``param_groups(module)`` returns the optimizer's parameter groups, for per-layer rates
        or no decay on biases.  ``None`` gives ``list(module.parameters())``.
    optimizer : callable or None, default None
        ``optimizer(params)`` builds the optimizer in place of AdamW, for example
        ``functools.partial(torch.optim.SGD, lr=0.05, momentum=0.9)``.  ``lr`` and
        ``weight_decay`` must stay at their defaults beside it.
    lr_scheduler : callable or None, default None
        ``lr_scheduler(optimizer)`` builds a scheduler.  A ``ReduceLROnPlateau`` is stepped
        with the validation loss, or the training loss when nothing is held.
    lr_scheduler_interval : {"epoch", "step"}, default "epoch"
        Step the scheduler after each epoch or after each mini-batch update.
    train_step : callable or None, default None
        ``train_step(step)`` replaces one mini-batch update; ``step`` is a :class:`TrainStep`.
        Early stopping and the kept epoch stay the package's.
    train_fn : callable or None, default None
        ``train_fn(module, data, *, generator)`` replaces the whole training loop; ``data`` is a
        :class:`TrainingData`, and the function returns a :class:`TrainingRecord` or ``None``.
        It cannot be combined with ``param_groups``, ``optimizer``, ``lr_scheduler``,
        ``train_step`` or ``keep_optimizer_state``.
    keep_optimizer_state : bool, default False
        Keep the optimizer's ``state_dict`` at the kept epoch as ``optimizer_state_``.
    predict_batch_size : int or None, default None
        Rows per forward pass of a network built by ``module=``; ``None`` gives 4,096.  The
        default network predicts in NumPy in one pass and refuses a value.

    Attributes
    ----------
    coefs_ : list of ndarray or None
        Weight matrices of the default network, input layer first; ``None`` with ``module=``.
    intercepts_ : list of ndarray or None
        Bias vectors of the default network; ``None`` with ``module=``.
    state_ : dict or None
        With ``module=``, the trained module's ``state_dict`` as NumPy arrays; ``None`` for the
        default network.
    spec_ : ModuleSpec
        The shapes the network was built for.
    x_centre_ : ndarray
        Column means the inputs were centred by (:meth:`to_tensor` applies them).
    x_scale_ : ndarray
        Column SDs the inputs were scaled by.
    n_epochs_ : int or None
        Epochs run; ``None`` after a ``train_fn`` that returned no record.
    best_epoch_ : int or None
        The epoch whose weights were kept; ``None`` after a ``train_fn`` that returned no
        record.
    training_record : TrainingRecord or None
    optimizer_state_ : dict
    y_centre_ : float
        Mean the target was centred by (:meth:`from_outputs` undoes it).
    y_scale_ : float
        SD the target was scaled by.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.learners.torch import TorchMLPRegressor
    >>> rng = np.random.default_rng(0)
    >>> X = rng.uniform(-1, 1, size=(200, 2))
    >>> y = X[:, 0] * X[:, 1] + 0.1 * rng.normal(size=200)
    >>> model = TorchMLPRegressor(hidden=(16,), max_epochs=20, random_state=0).fit(X, y)
    >>> model.predict(X[:3]).shape
    (3,)
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> TorchMLPRegressor:
        """Fit the network.

        Parameters
        ----------
        X : array-like
            ``(n, p)`` design.
        y : array-like
            ``(n,)`` target.
        sample_weight : array-like or None
            Non-negative observation weights.

        Returns
        -------
        TorchMLPRegressor
            The fitted learner.
        """
        matrix, target, weights = _prepare(X, y, sample_weight)
        values = target.astype(float)
        if not np.all(np.isfinite(values)):
            raise ValueError("y holds a non-finite value")
        y_centre, y_scale = standardize(values.reshape(-1, 1), weights)
        self.y_centre_ = float(y_centre[0])
        self.y_scale_ = float(y_scale[0])
        self._fit_network(
            matrix,
            (values - self.y_centre_) / self.y_scale_,
            weights,
            outputs=1,
            loss_kind="squared",
            strata=None,
        )
        return self

    def predict(self, X: Any) -> FloatArray:
        """Predict the conditional mean.

        Parameters
        ----------
        X : array-like
            ``(m, p)`` design.

        Returns
        -------
        ndarray
            ``(m,)`` predictions.
        """
        return self._output_map(self._forward(X))

    def _output_map(self, raw: FloatArray) -> FloatArray:
        return raw.reshape(-1) * self.y_scale_ + self.y_centre_


class TorchMLPClassifier(ClassifierMixin, _MLPBase):
    """A multilayer perceptron classifier trained with PyTorch.

    Logistic loss for two classes (one output) and softmax cross-entropy for more, AdamW,
    mini-batches, and early stopping on a class-stratified ``validation_fraction`` of the rows
    passed to ``fit``.  A target with one class predicts that class with probability one, as a
    tree does, so a cross-fitted mechanism on a fold that saw one arm reports it rather than
    failing.  Needs ``cleverly[torch]`` to fit.

    Parameters
    ----------
    hidden : tuple of int, default (64, 64)
        Widths of the hidden layers.  On the development laws of
        :mod:`cleverly.learners.torch.mlp`, a wider (128, 128) SiLU network and a deeper
        (64, 64, 64) ReLU network did no better.
    activation : {"silu", "relu"}, default "silu"
        The hidden-layer activation.  SiLU is smooth and fit the smooth development laws with
        less error than ReLU; ``"relu"`` gives the piecewise-linear network that the rate
        theorems of Farrell, Liang and Misra (2021) study.
    lr : float, default 3e-3
        AdamW learning rate.  On the Friedman regression at n = 500, where an epoch is three or
        four steps, a SiLU network at ``1e-3`` had 3.8 times the error of one at ``3e-3`` (both
        at a patience of 20).
    weight_decay : float, default 1e-4
        AdamW decoupled weight decay.  ``1e-1`` helped two development laws and nearly doubled
        the error on the third at n = 10,000, so the light default stays.
    batch_size : int, default 128
        Rows per mini-batch.
    max_epochs : int, default 500
        Epoch cap.  Early stopping ends most fits well before it.
    patience : int, default 40
        Epochs without a lower validation loss before training stops.  At the rate of ``3e-3``
        a patience of 20 left errors up to about 40% larger at n = 500.
    validation_fraction : float, default 0.2
        Share of the rows held out for early stopping, stratified on the class.
    random_state : int, numpy RandomState, numpy Generator or None, default None
        Seed of the initialization, the batch order and the validation split.
    module : callable or None, default None
        ``module(spec, generator)`` builds the network in place of the package's own, as a
        new ``torch.nn.Module`` on each call: ``spec`` is a :class:`ModuleSpec` and
        ``generator`` the fit's seeded ``torch.Generator``.  A live module is refused,
        because a cross-fitted estimator fits the learner once per fold.  The fitted learner
        then predicts with that module (needs PyTorch), and ``hidden`` and ``activation`` are
        not used.
    param_groups : callable or None, default None
        ``param_groups(module)`` returns the optimizer's parameter groups, for per-layer rates
        or no decay on biases.  ``None`` gives ``list(module.parameters())``.
    optimizer : callable or None, default None
        ``optimizer(params)`` builds the optimizer in place of AdamW, for example
        ``functools.partial(torch.optim.SGD, lr=0.05, momentum=0.9)``.  ``lr`` and
        ``weight_decay`` must stay at their defaults beside it.
    lr_scheduler : callable or None, default None
        ``lr_scheduler(optimizer)`` builds a scheduler.  A ``ReduceLROnPlateau`` is stepped
        with the validation loss, or the training loss when nothing is held.
    lr_scheduler_interval : {"epoch", "step"}, default "epoch"
        Step the scheduler after each epoch or after each mini-batch update.
    train_step : callable or None, default None
        ``train_step(step)`` replaces one mini-batch update; ``step`` is a :class:`TrainStep`.
        Early stopping and the kept epoch stay the package's.
    train_fn : callable or None, default None
        ``train_fn(module, data, *, generator)`` replaces the whole training loop; ``data`` is a
        :class:`TrainingData`, and the function returns a :class:`TrainingRecord` or ``None``.
        It cannot be combined with ``param_groups``, ``optimizer``, ``lr_scheduler``,
        ``train_step`` or ``keep_optimizer_state``.
    keep_optimizer_state : bool, default False
        Keep the optimizer's ``state_dict`` at the kept epoch as ``optimizer_state_``.
    predict_batch_size : int or None, default None
        Rows per forward pass of a network built by ``module=``; ``None`` gives 4,096.  The
        default network predicts in NumPy in one pass and refuses a value.

    Attributes
    ----------
    classes_ : ndarray
        The class labels, sorted.
    coefs_ : list of ndarray or None
        Weight matrices of the default network, input layer first; ``None`` with ``module=``.
    intercepts_ : list of ndarray or None
        Bias vectors of the default network; ``None`` with ``module=``.
    state_ : dict or None
        With ``module=``, the trained module's ``state_dict`` as NumPy arrays; ``None`` for the
        default network.
    spec_ : ModuleSpec
        The shapes the network was built for.
    x_centre_ : ndarray
        Column means the inputs were centred by (:meth:`to_tensor` applies them).
    x_scale_ : ndarray
        Column SDs the inputs were scaled by.
    n_epochs_ : int or None
        Epochs run; ``None`` after a ``train_fn`` that returned no record.
    best_epoch_ : int or None
        The epoch whose weights were kept; ``None`` after a ``train_fn`` that returned no
        record.
    training_record : TrainingRecord or None
    optimizer_state_ : dict

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.learners.torch import TorchMLPClassifier
    >>> rng = np.random.default_rng(0)
    >>> X = rng.uniform(-1, 1, size=(200, 2))
    >>> y = (X[:, 0] * X[:, 1] + 0.2 * rng.normal(size=200) > 0).astype(int)
    >>> model = TorchMLPClassifier(hidden=(16,), max_epochs=20, random_state=0).fit(X, y)
    >>> model.predict_proba(X[:3]).shape
    (3, 2)
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> TorchMLPClassifier:
        """Fit the network.

        Parameters
        ----------
        X : array-like
            ``(n, p)`` design.
        y : array-like
            ``(n,)`` class labels.
        sample_weight : array-like or None
            Non-negative observation weights.

        Returns
        -------
        TorchMLPClassifier
            The fitted learner.
        """
        matrix, target, weights = _prepare(X, y, sample_weight)
        self.classes_, codes = np.unique(target, return_inverse=True)
        if self.classes_.size == 1:
            _, self.activation_ = self._checked_parameters()
            self.n_features_in_ = matrix.shape[1]
            self.coefs_, self.intercepts_ = [], []
            self.state_ = None
            self._module_cache = None
            self._optimizer_state = None
            self.spec_ = ModuleSpec(int(matrix.shape[1]), 1, "binary")
            self.training_ = TrainingRecord(0, 0, (), ())
            self.n_epochs_ = self.best_epoch_ = 0
            return self
        binary = self.classes_.size == 2
        self._fit_network(
            matrix,
            codes.astype(float),
            weights,
            outputs=1 if binary else int(self.classes_.size),
            loss_kind="binary" if binary else "softmax",
            strata=codes.astype(float),
        )
        return self

    def predict_proba(self, X: Any) -> FloatArray:
        """Predict the class probabilities.

        Parameters
        ----------
        X : array-like
            ``(m, p)`` design.

        Returns
        -------
        ndarray
            ``(m, K)`` probabilities, columns in ``classes_`` order.
        """
        if self.classes_.size == 1:
            rows = np.asarray(X, dtype=float).reshape(np.shape(X)[0], -1).shape[0]
            return np.ones((rows, 1))
        return self._output_map(self._forward(X))

    def _output_map(self, raw: FloatArray) -> FloatArray:
        if self.classes_.size == 1:
            return np.ones((raw.shape[0], 1))
        logits = raw
        if self.classes_.size == 2:
            positive = expit(logits.reshape(-1))
            return np.column_stack([1.0 - positive, positive])
        shifted = logits - logits.max(axis=1, keepdims=True)
        expo = np.exp(shifted)
        return expo / expo.sum(axis=1, keepdims=True)

    def predict(self, X: Any) -> np.ndarray:
        """Predict the most probable class.

        Parameters
        ----------
        X : array-like
            ``(m, p)`` design.

        Returns
        -------
        ndarray
            ``(m,)`` labels.
        """
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

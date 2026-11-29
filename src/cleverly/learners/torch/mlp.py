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

import itertools
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from ..._typing import FloatArray
from ._core import (
    TrainingRecord,
    fit_threads,
    generator_for,
    linear_layer,
    require_torch,
    resolve_seed,
    standardize,
    train,
    validation_split,
)

__all__ = ["TorchMLPClassifier", "TorchMLPRegressor"]


#: The hidden-layer activations, by name: the torch module's attribute and the numpy forward.
_ACTIVATIONS = ("silu", "relu")


def _check_activation(activation: Any) -> str:
    if activation not in _ACTIVATIONS:
        raise ValueError(f"activation must be one of {_ACTIVATIONS}; got {activation!r}")
    return str(activation)


def _activate(hidden: FloatArray, activation: str) -> FloatArray:
    """The numpy activation the fitted module applied after each hidden layer."""
    if activation == "silu":
        return hidden * expit(hidden)
    return np.maximum(hidden, 0.0)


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


class _MLPBase(BaseEstimator):  # numpydoc ignore=PR01
    """The shared training and numpy forward pass of the two perceptrons."""

    def __init__(
        self,
        hidden: tuple[int, ...] = (64, 64),
        *,
        activation: str = "silu",
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 128,
        max_epochs: int = 500,
        patience: int = 40,
        validation_fraction: float = 0.2,
        random_state: Any = None,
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
        return layers, activation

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
        with fit_threads(torch):
            generator = generator_for(torch, seed)
            dims = (matrix.shape[1], *layers, outputs)
            blocks: list[Any] = []
            for index, (fan_in, fan_out) in enumerate(itertools.pairwise(dims)):
                blocks.append(linear_layer(torch, fan_in, fan_out, generator))
                if index < len(dims) - 2:
                    blocks.append(torch.nn.SiLU() if activation == "silu" else torch.nn.ReLU())
            module = torch.nn.Sequential(*blocks)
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

            record = train(
                torch,
                module,
                loss,
                (inputs, labels),
                torch.as_tensor(weights, dtype=torch.float32),
                train_rows=train_rows,
                validation_rows=validation_rows,
                generator=generator,
                lr=float(self.lr),
                weight_decay=float(self.weight_decay),
                batch_size=int(self.batch_size),
                max_epochs=int(self.max_epochs),
                patience=int(self.patience),
            )
            linear = [block for block in module if isinstance(block, torch.nn.Linear)]
            self.coefs_ = [block.weight.detach().numpy().astype(float).T.copy() for block in linear]
            self.intercepts_ = [
                block.bias.detach().numpy().astype(float).copy() for block in linear
            ]
        self.activation_ = activation
        self.x_centre_ = centre
        self.x_scale_ = scale
        self.n_features_in_ = matrix.shape[1]
        self.training_ = record
        self.n_epochs_ = record.n_epochs
        self.best_epoch_ = record.best_epoch

    def _forward(self, x: Any) -> FloatArray:
        matrix = np.asarray(x, dtype=float)
        if matrix.ndim == 1:
            matrix = matrix.reshape(-1, 1)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {matrix.shape[1]} columns; the fit had {self.n_features_in_}")
        hidden = (matrix - self.x_centre_) / self.x_scale_
        last = len(self.coefs_) - 1
        for index, (weight, bias) in enumerate(zip(self.coefs_, self.intercepts_, strict=True)):
            hidden = hidden @ weight + bias
            if index < last:
                hidden = _activate(hidden, self.activation_)
        return hidden

    @property
    def training_record(self) -> TrainingRecord:
        """The epochs and the training and validation losses of the fit.

        Returns
        -------
        TrainingRecord
            The record of the last ``fit``.
        """
        return self.training_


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

    Attributes
    ----------
    activation_ : str
        The activation the fit used, which prediction reads.
    coefs_ : list of ndarray
        Weight matrices, input layer first.
    intercepts_ : list of ndarray
        Bias vectors.
    n_epochs_ : int
        Epochs run.
    best_epoch_ : int
        The epoch whose weights were kept.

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
        return self._forward(X).reshape(-1) * self.y_scale_ + self.y_centre_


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

    Attributes
    ----------
    classes_ : ndarray
        The class labels, sorted.
    activation_ : str
        The activation the fit used, which prediction reads.
    coefs_ : list of ndarray
        Weight matrices, input layer first.
    intercepts_ : list of ndarray
        Bias vectors.
    n_epochs_ : int
        Epochs run.
    best_epoch_ : int
        The epoch whose weights were kept.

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
        logits = self._forward(X)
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

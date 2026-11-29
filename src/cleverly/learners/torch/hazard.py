"""A discrete-time competing-risks hazard network (roadmap X94 part (b)).

:class:`HazardNetwork` maps the baseline design :math:`(W, a)` to every node's cause-specific
hazards in one fit.  A multilayer perceptron, SiLU by default and ReLU on request, gives
:math:`T (J + 1)` logits, and the softmax of the node-:math:`k` block over "no event" and the
:math:`J` causes gives :math:`\\lambda_0(k \\mid a, W), \\ldots, \\lambda_J(k \\mid a, W)`.
The loss is the discrete-time competing-risks negative log-likelihood over the at-risk
``(unit, node)`` cells,

.. math::

    -\\sum_i w_i \\sum_k R_{ik} \\Big[\\sum_{l \\ge 1} dN_{ilk} \\log \\lambda_l(k \\mid A_i, W_i)
    + \\Big(1 - \\sum_l dN_{ilk}\\Big) \\log \\lambda_0(k \\mid A_i, W_i)\\Big],

which with one cause is the Logistic-Hazard likelihood of Kvamme and Borgan (2021, eq. 7), and
at every unbounded node is the weighted multinomial likelihood whose softmax submodel the hazard
targeting fluctuates (:func:`cleverly.longitudinal.hazard.walk_loss`).  A joint multinomial
gives the same hazards in any cause order, so a separable fit's ``cause_order`` does not apply.

The network is a hazard learner only: ``LTMLE(survival_model="hazard",
outcome_learner=HazardNetwork())``, and the same in ``SurvivalDRTMLE`` and ``SurvivalCTMLE``.
:func:`~cleverly.longitudinal.hazard.fit_hazards` fits one network per outer fold on that
fold's training rows.  ``fit`` and ``predict_proba`` exist only to refuse a network passed to
another slot with the reason, rather than with a shape error.

A fitted network keeps its weights as numpy arrays and predicts with numpy, so it pickles and
predicts without PyTorch, as :mod:`cleverly.learners.torch.mlp` does.

**The defaults** were chosen by the hazard RMSE against the truth, over both arms, every node
and both causes, and by the held-out competing-risks negative log-likelihood, on three
development laws with two causes that no registered study uses, at n = 500, 2,000 and 10,000:
a law whose strongest treatment-by-covariate interaction sits where about 4% of units are
treated, a law of normal and binary covariates with node-varying effects, and a law of eight
nodes with fewer events per node (0.11 among those at risk, against 0.14 and 0.15) and three
noise covariates.  Against the earlier two-layer ReLU network, the four-layer SiLU network
lowered the geometric mean of the paired RMSE ratios over the nine
law and size cells by about 15% (0.85; 0.90, 0.88 and 0.77 by law) and of the excess held-out
negative log-likelihood by about 34% (0.66), on seeds the choice did not read.  It was no worse
in any cell; the interaction law at n = 500 and 10,000 moved least (0.97 and 0.95).  Depth and
SiLU each gave part of the gain: on the screening seeds four ReLU layers gave 0.93, two SiLU
layers 0.94 and four SiLU layers 0.86.  A single fit costs about 1.5 times as much on average,
and up to about 2 times in two of the nine cells.

The network sees the design as the caller passes it.  Adding the products of the treatment and
each covariate to it lowered the treated-arm error where treated units are scarce at n = 2,000
(ratio about 0.75), but raised the error on the eight-node law at n = 500 (1.08 to 1.11 against
the same network without the products) and left the overall ratio at 0.95 to 0.97; it would
also need the caller to say which columns are the treatment, so the defaults leave the design
alone.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator

from ..._typing import FloatArray
from .._fitting import misplaced_hazard_learner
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
from .mlp import _activate, _check_activation, _check_hidden

__all__ = ["HazardNetwork", "hazard_nll"]


def hazard_nll(torch: Any, logits: Any, at_risk: Any, events: Any, empty: Any) -> Any:
    """Each row's competing-risks negative log-likelihood over its at-risk nodes.

    Parameters
    ----------
    torch : module
        The ``torch`` module.
    logits : torch.Tensor
        ``(b, T, J + 1)`` logits, column 0 the no-event outcome.
    at_risk : torch.Tensor
        ``(b, T)`` the risk-set indicator, as numbers.
    events : torch.Tensor
        ``(b, T, J)`` the event indicators, zero off the risk set.
    empty : torch.Tensor
        ``(T, J)`` booleans: the cells whose hazard is held at zero.  Their logit is
        :math:`-\\infty` before the softmax, and an event there (on a row of zero weight, the
        only kind a caller's empty cell admits) is not scored.

    Returns
    -------
    torch.Tensor
        ``(b,)`` losses.
    """
    n_times = logits.shape[1]
    mask = torch.zeros((n_times, logits.shape[2]), dtype=torch.bool)
    mask[:, 1:] = empty
    log_p = torch.log_softmax(logits.masked_fill(mask, float("-inf")), dim=-1)
    # Zero, not -inf, at a masked cell, so a product with its zero event count stays zero.
    log_p = log_p.masked_fill(mask, 0.0)
    counted = events.masked_fill(empty, 0.0)
    none = 1.0 - counted.sum(dim=-1)
    terms = (counted * log_p[..., 1:]).sum(dim=-1) + none * log_p[..., 0]
    return -(terms * at_risk).sum(dim=-1)


def _check_panel(
    design: Any, at_risk: Any, events: Any, weights: Any, empty_cells: Any
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, np.ndarray]:
    matrix = np.asarray(design, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(f"design must be (n, p); got shape {matrix.shape}")
    risk = np.asarray(at_risk, dtype=bool)
    counts = np.asarray(events, dtype=float)
    n = matrix.shape[0]
    if risk.ndim != 2 or risk.shape[0] != n:
        raise ValueError(f"at_risk must be (n, T) with n = {n}; got shape {risk.shape}")
    if counts.ndim != 3 or counts.shape[:2] != risk.shape:
        raise ValueError(f"events must be (n, T, J) with (n, T) = {risk.shape}; got {counts.shape}")
    if not np.all((counts == 0.0) | (counts == 1.0)) or np.any(counts.sum(axis=2) > 1.0):
        raise ValueError("events must be 0/1 with at most one event per unit and node")
    if np.any(counts[~risk] > 0.0):
        raise ValueError("events must be zero off the risk set")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("design holds a non-finite value")
    if weights is None:
        w = np.ones(n)
    else:
        w = np.asarray(weights, dtype=float).reshape(-1)
        if w.shape[0] != n or np.any(w < 0) or not w.sum() > 0:
            raise ValueError("weights must be non-negative, one per row, with a positive sum")
    shape = counts.shape[1:]
    empty = (
        np.zeros(shape, dtype=bool) if empty_cells is None else np.asarray(empty_cells, dtype=bool)
    )
    if empty.shape != shape:
        raise ValueError(f"empty_cells must be (T, J) = {shape}; got {empty.shape}")
    return matrix, risk.astype(float), counts, w, empty


class HazardNetwork(BaseEstimator):
    """Every node's cause-specific hazards from one network of the baseline design.

    A softmax over "no event" and the causes at each node, trained by AdamW on the
    discrete-time competing-risks likelihood with early stopping on ``validation_fraction``
    of the units passed to :meth:`fit_hazards`.  Pass it as the hazard learner of
    ``survival_model="hazard"``: ``LTMLE(..., survival_model="hazard",
    outcome_learner=HazardNetwork())``.  Needs ``cleverly[torch]`` to fit.

    Parameters
    ----------
    hidden : tuple of int, default (64, 64, 64, 64)
        Widths of the hidden layers.  On the development laws of
        :mod:`cleverly.learners.torch.hazard`, the RMSE ratio to the earlier two-layer ReLU
        network fell from 0.94 at two SiLU layers to 0.90 at three and 0.86 at four; five did
        no better (0.86) at about 1.2 times the cost of four, and a (128, 128) network did worse
        (1.06, at a rate of ``3e-3``).
    activation : {"silu", "relu"}, default "silu"
        The hidden-layer activation, as in :class:`~cleverly.learners.torch.TorchMLPClassifier`.
        At four layers, SiLU had an RMSE ratio of 0.86 and ReLU 0.93 on the development laws.
    lr : float, default 1e-3
        AdamW learning rate.  Unlike the perceptrons of :mod:`cleverly.learners.torch.mlp`,
        the hazard network did worse at a higher rate: at two SiLU layers a rate of ``3e-3``
        with a patience of 40 gave an RMSE ratio of 1.01 against 0.96 at ``1e-3``, and at four
        layers ``2e-3`` gave 0.88 against 0.86.  Rates of ``5e-4`` and ``3e-4`` did no better
        and, at the same patience of 40, cost about 1.3 and 1.7 times as much as ``1e-3``.
    weight_decay : float, default 1e-4
        AdamW decoupled weight decay.  ``1e-1`` at four layers changed the RMSE ratio by less
        than its noise (0.85 against 0.86) and lowered the excess held-out negative
        log-likelihood by about 3%; the light default stays.
    batch_size : int, default 128
        Units per mini-batch.  256 units did no better (0.943 against 0.936 at the same patience
        of 40).
    max_epochs : int, default 500
        Epoch cap.  Early stopping ends most fits well before it.
    patience : int, default 20
        Epochs without a lower validation loss before training stops.  At a rate of ``1e-3`` a
        patience of 40 moved the RMSE ratio by less than 1% (0.936 against 0.942, two layers)
        and cost about 1.5 times as much.
    validation_fraction : float, default 0.2
        Share of the units held out for early stopping.  ``0``, or fewer than ten held units,
        trains for ``max_epochs`` with nothing held.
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
    empty_cells_ : ndarray
        ``(T, J)`` the cells held at zero hazard.
    n_epochs_ : int
        Epochs run.
    best_epoch_ : int
        The epoch whose weights were kept.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.learners.torch import HazardNetwork
    >>> rng = np.random.default_rng(0)
    >>> design = np.column_stack([rng.uniform(-1, 1, 200), rng.integers(0, 2, 200)])
    >>> events = np.zeros((200, 2, 1))
    >>> events[:, 0, 0] = rng.random(200) < 0.2
    >>> at_risk = np.column_stack([np.ones(200, bool), events[:, 0, 0] == 0])
    >>> net = HazardNetwork(hidden=(8,), max_epochs=5, random_state=0)
    >>> net.fit_hazards(design, at_risk, events, None, None).predict_hazards(design[:3]).shape
    (3, 2, 1)
    """

    def __init__(
        self,
        hidden: tuple[int, ...] = (64, 64, 64, 64),
        *,
        activation: str = "silu",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 128,
        max_epochs: int = 500,
        patience: int = 20,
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

    def fit(self, X: Any, y: Any = None, sample_weight: Any = None) -> HazardNetwork:
        """Refuse: the network is a hazard learner, fitted by :meth:`fit_hazards`.

        Parameters
        ----------
        X : array-like
            Ignored.
        y : array-like or None
            Ignored.
        sample_weight : array-like or None
            Ignored.

        Returns
        -------
        HazardNetwork
            Never returns.

        Raises
        ------
        TypeError
            Always, with the slot the network belongs in.
        """
        raise TypeError(misplaced_hazard_learner(type(self).__name__).message())

    def predict_proba(self, X: Any) -> FloatArray:
        """Refuse: the network predicts hazards, by :meth:`predict_hazards`.

        Parameters
        ----------
        X : array-like
            Ignored.

        Returns
        -------
        ndarray
            Never returns.

        Raises
        ------
        TypeError
            Always, with the slot the network belongs in.
        """
        raise TypeError(misplaced_hazard_learner(type(self).__name__).message())

    def fit_hazards(
        self,
        design: Any,
        at_risk: Any,
        events: Any,
        weights: Any = None,
        empty_cells: Any = None,
    ) -> HazardNetwork:
        """Fit the hazards of every node and cause.

        Parameters
        ----------
        design : array-like
            ``(n, p)`` the baseline covariates and the baseline treatment block.
        at_risk : array-like
            ``(n, T)`` whether each unit is at risk at each node.
        events : array-like
            ``(n, T, J)`` the event of each cause, 0/1, zero off the risk set.
        weights : array-like or None
            ``(n,)`` non-negative observation weights; ``None`` for one each.
        empty_cells : array-like or None
            ``(T, J)`` the ``(node, cause)`` cells held at zero hazard; ``None`` for none.

        Returns
        -------
        HazardNetwork
            The fitted learner.
        """
        torch = require_torch(type(self).__name__)
        matrix, risk, counts, w, empty = _check_panel(design, at_risk, events, weights, empty_cells)
        layers = _check_hidden(self.hidden)
        activation = _check_activation(self.activation)
        if not 0.0 <= float(self.validation_fraction) < 1.0:
            raise ValueError("validation_fraction must be in [0, 1)")
        for name in ("batch_size", "max_epochs", "patience"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer; got {value!r}")
        n, n_times, n_causes = counts.shape
        seed = resolve_seed(self.random_state)
        rng = np.random.default_rng(seed)
        centre, scale = standardize(matrix, w)
        scaled = (matrix - centre) / scale
        # Units, not (unit, node) cells, are split, so a unit's nodes stay on one side.
        train_rows, validation_rows = validation_split(
            n, float(self.validation_fraction), rng, weights=w
        )
        with fit_threads(torch):
            generator = generator_for(torch, seed)
            dims = (matrix.shape[1], *layers, n_times * (n_causes + 1))
            blocks: list[Any] = []
            for index, (fan_in, fan_out) in enumerate(itertools.pairwise(dims)):
                blocks.append(linear_layer(torch, fan_in, fan_out, generator))
                if index < len(dims) - 2:
                    blocks.append(torch.nn.SiLU() if activation == "silu" else torch.nn.ReLU())
            module = torch.nn.Sequential(*blocks)
            mask = torch.as_tensor(empty, dtype=torch.bool)

            def loss(net: Any, batch: Any) -> Any:
                logits = net(batch[0]).reshape(-1, n_times, n_causes + 1)
                return hazard_nll(torch, logits, batch[1], batch[2], mask)

            record = train(
                torch,
                module,
                loss,
                (
                    torch.as_tensor(scaled, dtype=torch.float32),
                    torch.as_tensor(risk, dtype=torch.float32),
                    torch.as_tensor(counts, dtype=torch.float32),
                ),
                torch.as_tensor(w, dtype=torch.float32),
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
        self.n_times_ = n_times
        self.n_causes_ = n_causes
        self.empty_cells_ = empty
        self.training_ = record
        self.n_epochs_ = record.n_epochs
        self.best_epoch_ = record.best_epoch
        return self

    def predict_hazards(self, design: Any) -> FloatArray:
        """Predict every node's cause-specific hazards.

        Parameters
        ----------
        design : array-like
            ``(m, p)`` designs, as :meth:`fit_hazards` took them.

        Returns
        -------
        ndarray
            ``(m, T, J)`` hazards :math:`\\lambda_l(k \\mid a, W)`; the no-event column is
            dropped.  A cell of ``empty_cells_`` is exactly zero.
        """
        matrix = np.asarray(design, dtype=float)
        if matrix.ndim == 1:
            matrix = matrix.reshape(-1, 1)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError(
                f"design has {matrix.shape[1]} columns; the fit had {self.n_features_in_}"
            )
        hidden = (matrix - self.x_centre_) / self.x_scale_
        last = len(self.coefs_) - 1
        for index, (weight, bias) in enumerate(zip(self.coefs_, self.intercepts_, strict=True)):
            hidden = hidden @ weight + bias
            if index < last:
                hidden = _activate(hidden, self.activation_)
        logits = hidden.reshape(matrix.shape[0], self.n_times_, self.n_causes_ + 1)
        # The no-event column is never masked, so every row has a finite maximum.
        logits[..., 1:] = np.where(self.empty_cells_[None], -np.inf, logits[..., 1:])
        shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probabilities = shifted / shifted.sum(axis=-1, keepdims=True)
        return np.asarray(probabilities[..., 1:], dtype=float)

    @property
    def training_record(self) -> TrainingRecord:
        """The epochs and the training and validation losses of the fit.

        Returns
        -------
        TrainingRecord
            The record of the last :meth:`fit_hazards`.
        """
        return self.training_

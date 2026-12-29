r"""The Deep LTMLE joint learner (roadmap X94 part (c)).

:class:`TDTransformer` is the network of ``LTMLE(joint_learner=TDTransformer())``: one
decoder-only transformer per outer fold whose heads give every node's treatment mechanism,
censoring mechanism and sequential mean :math:`Q_t` under every regimen and horizon of the
fit, trained with the temporal-difference loss of Shirakawa, Li, Wu, Qiu, Li, Zhao, Iso and van
der Laan (2024, Section 4).  It is estimator code, not a nuisance learner: the package ships no
neural-network nuisance learner, and this class takes the place of the untargeted fold
recursions of the cross-fitted iterated-mean ``LTMLE`` only.  It knows nothing of
:class:`~cleverly.longitudinal.LongitudinalData`;
:func:`cleverly.longitudinal.joint.panel_tokens` builds its input, :class:`PanelTokens`.

**Tokens.**  One baseline token ``W``, then ``L_t``, ``A_t``, ``C_t`` and ``Y_t`` for each node
``t``, so ``S = 1 + 4T`` tokens, each a row of ``token_width`` values padded with zeros.
:class:`PanelTokens` stores each block at its own width and builds the padded rows only for the
units of one chunk at a time, so no ``(n, S, token_width)`` array is held during a fit.  A
unit censored at ``t`` keeps its ``L_t``, ``A_t`` and ``C_t`` tokens, and every token from its
``Y_t`` on is masked; a unit with an event at ``t`` keeps its tokens through ``Y_t``.

**Heads**, read at the token *before* what they predict, so no head sees its own target: the
treatment head at ``L_t`` predicts :math:`P(A_t = 1 \mid H_t)`, the censoring head at ``A_t``
predicts :math:`P(C_t = 0 \mid H_t, A_t)` (the package writes ``C_t = 1`` for "still observed
after ``t``"), and the sequential-mean head of regimen ``r`` and horizon ``k`` at ``C_t``
predicts :math:`Q^{r,k}_t = E_r[Y_k \mid H_t, A_t, C_t = 1]` on the ``[0, 1]`` scale.

**The regimen pass.**  One counterfactual forward pass per regimen sets every treatment token
to the regimen's arm and every censoring token to "observed".  The sequential-mean head read in
that pass at ``C_{t+1}`` is :math:`\hat V^{r,k}_{t+1}`, the temporal-difference target of node
``t``: :math:`Z_t = Y_t + (1 - Y_t)\hat V_{t+1}` on a survival outcome and :math:`\hat V_{t+1}`
otherwise, with :math:`Z_k = Y_k` at the horizon.  The target is detached (a semi-gradient, as
the source's code).  The loss of node ``t`` reads only the units that followed the regimen
through ``t``, were still observed after ``t`` and, on a survival outcome, had no event before
``t``: on those the single regimen pass is exact, and they are the rows the shipped recursion
regresses each node on.  The treatment and censoring losses read every unit at risk.  The
total is :math:`\sum_{r,k}\sum_{t \le k} L^Q_t + \alpha \sum_t L^e_t + \beta \sum_t L^c_t`,
weighted by the observation weights.

**Access.**  The constructor's parameters set the architecture, the training and the
prediction.  ``module=``, ``param_groups=``, ``optimizer=``, ``lr_scheduler=``,
``train_step=`` and ``train_fn=`` take factories and functions that hand over the torch
module, optimizer, scheduler and training loop (:mod:`cleverly.learners.torch._core`).  After a
fit, :meth:`TDTransformer.build_module` returns the trained module, :meth:`TDTransformer.to_tensor`
its input map and :meth:`TDTransformer.predict_heads` its outputs at every token.

**The causality probe.**  Every fit, hooked or not, checks on up to 16 training units that the
outputs read at each head position do not move when any later token value or any attention
entry after that position changes, in the observed pass and in each regimen pass, and that a
unit's outputs do not depend on the other units of its batch.  A module that reads its own
target is refused.
"""

from __future__ import annotations

import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, clone

from ...utils.random import note_fresh_entropy
from ._core import (
    PackedHooks,
    TrainingData,
    TrainingRecord,
    check_fresh_module,
    fit_threads,
    generator_for,
    live_torch_object,
    mini_batch_loss,
    numpy_tree,
    register_trained,
    require_torch,
    resolve_seed,
    tensor_versions,
    torch_tree,
    train,
    user_random,
    validation_split,
)

__all__ = [
    "JointHeads",
    "JointPredictions",
    "JointSpec",
    "PanelTokens",
    "TDTransformer",
    "TokenBatch",
]

#: The hook parameters, which pickling packs into
#: :class:`~cleverly.learners.torch._core.PackedHooks`.
HOOKS = ("module", "param_groups", "optimizer", "lr_scheduler", "train_step", "train_fn")

#: Units per forward pass when ``predict_batch_size`` is ``None``.
DEFAULT_PREDICT_BATCH = 4096

#: The byte budget of one internal chunk: the padded ``float64`` rows of the scaling
#: statistics and the input builds, and the ``float32`` inputs and activations of one no-grad
#: forward pass.  Read through :func:`_chunk_bytes`.
CHUNK_BYTES = 64 * 2**20

#: Activation floats per token, per layer and per pass, in units of ``d_model``, in the
#: no-grad forward chunk's sizing (the attention block's projections and residuals).
_ACT_C1 = 8

#: Probe units drawn from a fold's training units.
PROBE_UNITS = 16

#: Largest change of an output read at a head position when a later field moves, relative to
#: the output scale (at least one).
PROBE_TOLERANCE = 1e-6

#: Largest change of a unit's outputs when the other units of its batch change.
ROW_TOLERANCE = 1e-5

#: What each token type is called in a refusal.
_KIND = ("baseline", "covariate", "treatment", "censoring", "outcome")

_LIVE = {
    "module": (
        "`TDTransformer(module=...)` takes a function that builds a new module, not a module: a "
        "cross-fitted estimator fits the learner once per fold, and each fold needs a network "
        "initialized from that fit's seed and trained on that fold's rows only. Pass, for "
        "example, `module=lambda spec, generator: TDTransformerModule(spec, generator, "
        "encoder=...)`."
    ),
    "optimizer": (
        "`TDTransformer(optimizer=...)` takes a function that builds an optimizer from the "
        "parameters it receives, not an optimizer: a cross-fitted estimator fits the learner once "
        "per fold, and each fold needs an optimizer over that fold's new network. Pass, for "
        "example, `optimizer=functools.partial(torch.optim.SGD, lr=0.05, momentum=0.9)`."
    ),
    "lr_scheduler": (
        "`TDTransformer(lr_scheduler=...)` takes a function that builds a scheduler from the "
        "optimizer it receives, not a scheduler: a cross-fitted estimator fits the learner once "
        "per fold, and each fold needs a scheduler over that fold's new optimizer. Pass, for "
        "example, `lr_scheduler=lambda optimizer: "
        "torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)`."
    ),
}


# ---------------------------------------------------------------------------- layout


def covariate_position(time: int) -> int:
    """The position of node ``time``'s covariate token ``L_t``, counted from one.

    Parameters
    ----------
    time : int
        The node, counted from one.

    Returns
    -------
    int
        The token position.
    """
    return 1 + 4 * (time - 1)


def treatment_position(time: int) -> int:
    """The position of node ``time``'s treatment token ``A_t``.

    Parameters
    ----------
    time : int
        The node, counted from one.

    Returns
    -------
    int
        The token position.
    """
    return covariate_position(time) + 1


def censoring_position(time: int) -> int:
    """The position of node ``time``'s censoring token ``C_t``.

    Parameters
    ----------
    time : int
        The node, counted from one.

    Returns
    -------
    int
        The token position.
    """
    return covariate_position(time) + 2


def outcome_position(time: int) -> int:
    """The position of node ``time``'s outcome token ``Y_t``.

    Parameters
    ----------
    time : int
        The node, counted from one.

    Returns
    -------
    int
        The token position.
    """
    return covariate_position(time) + 3


def token_layout(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """The type and node index of every token of a panel with ``n_nodes`` nodes.

    Parameters
    ----------
    n_nodes : int
        The node count ``T``.

    Returns
    -------
    tuple of numpy.ndarray
        ``(1 + 4T,)`` type indices (0 baseline, 1 covariate, 2 treatment, 3 censoring,
        4 outcome) and node indices (0 for the baseline token).
    """
    types_ = np.concatenate([[0], np.tile([1, 2, 3, 4], n_nodes)]).astype(np.int64)
    nodes = np.concatenate([[0], np.repeat(np.arange(1, n_nodes + 1), 4)]).astype(np.int64)
    return types_, nodes


# ---------------------------------------------------------------------------- public types


@dataclass(frozen=True)
class JointSpec:
    """The shapes a module built by ``TDTransformer(module=...)`` must have.

    The factory is called as ``module(spec, generator)`` and returns a new ``torch.nn.Module``
    that maps a :class:`TokenBatch` to :class:`JointHeads`.

    Parameters
    ----------
    token_width : int
        Values per token.
    n_tokens : int
        Tokens per unit, ``1 + 4 * n_nodes``.
    n_nodes : int
        The node count ``T``.
    n_regimens : int
        Regimens of the fit.
    n_horizons : int
        Horizons of the fit.
    d_model : int
        Width of the default network's representation.
    n_heads : int
        Attention heads of the default network.
    n_layers : int
        Blocks of the default network.
    d_ff : int
        Hidden width of each block's MLP.
    """

    token_width: int
    n_tokens: int
    n_nodes: int
    n_regimens: int
    n_horizons: int
    d_model: int = 32
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 64


@dataclass(frozen=True)
class TokenBatch:
    """What a module receives: token values, the fixed layout and the attention mask.

    It holds no follow, event or censoring indicator per position, because those carry later
    outcomes; the package applies them in the loss and the reading positions.

    Parameters
    ----------
    values : torch.Tensor
        ``(b, S, token_width)`` ``float32`` standardized token values, zero at a masked token.
    type_index : torch.Tensor
        ``(S,)`` ``long`` token types: 0 baseline, 1 covariate, 2 treatment, 3 censoring,
        4 outcome.
    node_index : torch.Tensor
        ``(S,)`` ``long`` node of each token, 0 for the baseline token.
    attention : torch.Tensor
        ``(b, S, S)`` ``bool``: ``attention[i, q, k]`` is whether query ``q`` of unit ``i`` may
        read key ``k``.  The package builds it causal, with each unit's masked tokens closed as
        keys, and every query keeps its own entry, so no row is empty.
    """

    values: Any
    type_index: Any
    node_index: Any
    attention: Any

    def to(self, device: Any) -> TokenBatch:
        """The same batch on ``device``.

        Parameters
        ----------
        device : str or torch.device
            Where to move the tensors.

        Returns
        -------
        TokenBatch
            A new batch.
        """
        return TokenBatch(
            self.values.to(device),
            self.type_index.to(device),
            self.node_index.to(device),
            self.attention.to(device),
        )


@dataclass(frozen=True)
class JointHeads:
    """A module's outputs at every token.

    Parameters
    ----------
    q : torch.Tensor or numpy.ndarray
        ``(b, S, n_regimens, n_horizons)`` logits of each regimen's and horizon's sequential
        mean.
    treatment : torch.Tensor or numpy.ndarray
        ``(b, S)`` treatment logits.
    censoring : torch.Tensor or numpy.ndarray
        ``(b, S)`` censoring logits: the log odds of ``C_t = 0``.
    hidden : torch.Tensor, numpy.ndarray or None
        ``(b, S, d_model)`` representation, when the module returns it.
    """

    q: Any
    treatment: Any
    censoring: Any
    hidden: Any = None


@dataclass(frozen=True)
class PanelTokens:
    """A panel as tokens, in NumPy, as :func:`cleverly.longitudinal.joint.panel_tokens` builds it.

    Each token block is stored at its own width, zero at a masked token; :meth:`padded` builds
    the ``(n, S, token_width)`` rows the network reads, for the units asked only.

    Parameters
    ----------
    baseline : numpy.ndarray
        ``(n, w_b)`` the baseline token's values.
    covariates : tuple of numpy.ndarray
        One ``(n, w_t)`` array per node: the covariate token ``L_t``'s values.
    scalars : numpy.ndarray
        ``(n, 3T)`` the treatment, censoring and outcome tokens' values, in that order for each
        node: column ``3(t - 1)`` is ``A_t``, ``3(t - 1) + 1`` is ``C_t`` and ``3(t - 1) + 2`` is
        ``Y_t``.
    visible : numpy.ndarray
        ``(n, S)`` whether each token is observed.
    treatment : numpy.ndarray
        ``(n, T)`` observed treatment codes 0 or 1, zero where not observed.
    uncensored : numpy.ndarray
        ``(n, T)`` ``C_t``: still observed after node ``t``.
    event : numpy.ndarray
        ``(n, T)`` whether the event happened at node ``t``; all false without a survival
        outcome.
    at_risk : numpy.ndarray
        ``(n, T)`` still observed and event-free entering node ``t``.
    final : numpy.ndarray
        ``(n,)`` the end-of-study outcome on the ``[0, 1]`` scale, zero where not observed and
        on a survival outcome.
    survival : bool
        Whether the outcome is an absorbing event at every node.
    has_censoring : bool
        Whether the panel declares censoring nodes.
    """

    baseline: np.ndarray
    covariates: tuple[np.ndarray, ...]
    scalars: np.ndarray
    visible: np.ndarray
    treatment: np.ndarray
    uncensored: np.ndarray
    event: np.ndarray
    at_risk: np.ndarray
    final: np.ndarray
    survival: bool
    has_censoring: bool

    @property
    def n(self) -> int:
        """Units."""
        return int(self.visible.shape[0])

    @property
    def n_nodes(self) -> int:
        """The node count ``T``."""
        return int(self.treatment.shape[1])

    @property
    def length(self) -> int:
        """The token count ``S = 1 + 4T``."""
        return 1 + 4 * self.n_nodes

    @property
    def token_width(self) -> int:
        """The widest block, at least one: the width every padded token has."""
        return max([1, self.baseline.shape[1], *(block.shape[1] for block in self.covariates)])

    @property
    def compact_width(self) -> int:
        """Values per unit as stored: ``w_b + sum_t w_t + 3T``."""
        return int(
            self.baseline.shape[1]
            + sum(block.shape[1] for block in self.covariates)
            + self.scalars.shape[1]
        )

    def compact_columns(self) -> np.ndarray:
        """``(compact_width,)`` each stored value's position in a flattened padded unit.

        The order is the baseline, the covariates node by node, then the scalars as stored, so
        ``padded(rows).reshape(m, S * W)[:, compact_columns()]`` is the stored values.

        Returns
        -------
        numpy.ndarray
            Positions in ``0 .. S * token_width - 1``.
        """
        width = self.token_width
        parts = [np.arange(self.baseline.shape[1])]
        for time, block in enumerate(self.covariates, start=1):
            parts.append(covariate_position(time) * width + np.arange(block.shape[1]))
        for time in range(1, self.n_nodes + 1):
            parts.append(
                np.array(
                    [
                        treatment_position(time) * width,
                        censoring_position(time) * width,
                        outcome_position(time) * width,
                    ]
                )
            )
        return np.concatenate(parts).astype(np.int64)

    def padded(
        self,
        rows: Any = None,
        *,
        arm: np.ndarray | None = None,
        scale: tuple[np.ndarray, np.ndarray] | None = None,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """The padded ``float64`` token values of ``rows``.

        The blocks are written at their positions over zeros; with ``arm`` every treatment
        token then takes the unit's arm and every censoring token the value 1, "still
        observed"; with ``scale`` the values are then standardized, ``(x - centre) / scale``,
        and every masked token set to zero.

        Parameters
        ----------
        rows : array-like or None
            Positions of the units, in order; ``None`` is every unit, which builds the whole
            ``(n, S, token_width)`` array.
        arm : numpy.ndarray or None
            ``(len(rows), T)`` the arms of a regimen's counterfactual pass.
        scale : tuple of numpy.ndarray or None
            ``(centre, scale)``, each ``(S, token_width)``.
        out : numpy.ndarray or None
            A ``float64`` C-ordered buffer of at least ``len(rows)`` rows and shape
            ``(·, S, token_width)`` to write into; its leading rows are returned.

        Returns
        -------
        numpy.ndarray
            ``(len(rows), S, token_width)`` values.
        """
        index: slice | np.ndarray = slice(None) if rows is None else np.asarray(rows)
        size = self.n if rows is None else len(np.asarray(rows))
        shape = (size, self.length, self.token_width)
        if out is None:
            buffer = np.zeros(shape)
        else:
            buffer = out[:size]
            if buffer.shape != shape:
                raise ValueError(f"out= must hold {shape}; got {out.shape}")
            buffer.fill(0.0)
        n_nodes = self.n_nodes
        buffer[:, 0, : self.baseline.shape[1]] = self.baseline[index]
        for time, block in enumerate(self.covariates, start=1):
            buffer[:, covariate_position(time), : block.shape[1]] = block[index]
        scalars = self.scalars[index]
        treatment_at = 2 + 4 * np.arange(n_nodes)
        censoring_at = treatment_at + 1
        buffer[:, treatment_at, 0] = scalars[:, 0::3]
        buffer[:, censoring_at, 0] = scalars[:, 1::3]
        buffer[:, censoring_at + 1, 0] = scalars[:, 2::3]
        if arm is not None:
            buffer[:, treatment_at, 0] = arm
            buffer[:, censoring_at, 0] = 1.0
        if scale is not None:
            buffer -= scale[0]
            buffer /= scale[1]
            np.copyto(buffer, 0.0, where=~self.visible[index][..., None])
        return buffer

    def subset(self, rows: Any) -> PanelTokens:
        """The tokens of ``rows`` only, as a compact copy.

        Parameters
        ----------
        rows : array-like
            Positions or a boolean mask.

        Returns
        -------
        PanelTokens
            The selected units.
        """
        return PanelTokens(
            np.ascontiguousarray(self.baseline[rows]),
            tuple(np.ascontiguousarray(block[rows]) for block in self.covariates),
            np.ascontiguousarray(self.scalars[rows]),
            self.visible[rows],
            self.treatment[rows],
            self.uncensored[rows],
            self.event[rows],
            self.at_risk[rows],
            self.final[rows],
            self.survival,
            self.has_censoring,
        )


@dataclass(frozen=True)
class JointPredictions:
    """What the joint path reads from a fitted network, as probabilities in NumPy ``float64``.

    Parameters
    ----------
    q_observed : numpy.ndarray
        ``(R, K, n, T)`` the sequential mean of regimen ``r`` and horizon ``k`` at node ``t``,
        read at ``C_t`` in the observed pass.
    q_regimen : numpy.ndarray
        ``(R, K, n, T)`` the same, read in regimen ``r``'s counterfactual pass.
    treatment : numpy.ndarray
        ``(n, T)`` :math:`P(A_t = 1 \\mid H_t)` at the observed history.
    censoring : numpy.ndarray
        ``(n, T)`` :math:`P(C_t = 0 \\mid H_t, A_t)` at the observed history.
    treatment_regimen : numpy.ndarray
        ``(R, n, T)`` the treatment head in each regimen's pass.
    censoring_regimen : numpy.ndarray
        ``(R, n, T)`` the censoring head in each regimen's pass.
    """

    q_observed: np.ndarray
    q_regimen: np.ndarray
    treatment: np.ndarray
    censoring: np.ndarray
    treatment_regimen: np.ndarray
    censoring_regimen: np.ndarray


# ---------------------------------------------------------------------------- the learner


def _check_hook_objects(learner: Any) -> None:
    """Refuse a live torch object or a non-callable value in a hook parameter."""
    for name in HOOKS:
        value = getattr(learner, name, None)
        if value is None:
            continue
        kind = live_torch_object(value)
        if kind is not None:
            raise TypeError(
                _LIVE.get(name, f"`TDTransformer({name}=...)` takes a function, not a {kind}.")
            )
        if not callable(value):
            raise TypeError(
                f"`TDTransformer({name}=...)` takes a function; got {type(value).__name__}."
            )


def check_joint_hooks(learner: Any) -> None:
    """Refuse a misused access hook of a :class:`TDTransformer`, before any fit.

    Live torch modules, optimizers and schedulers are refused, as are settings that would be
    ignored beside another hook.

    Parameters
    ----------
    learner : TDTransformer
        The learner.

    Raises
    ------
    TypeError
        For a live torch object or a hook that is not callable.
    ValueError
        For hooks that cannot be combined, or a non-positive ``predict_batch_size``.
    """
    _check_hook_objects(learner)
    if learner.train_fn is not None:
        clashing = [
            name
            for name in ("param_groups", "optimizer", "lr_scheduler", "train_step")
            if getattr(learner, name) is not None
        ]
        if learner.keep_optimizer_state:
            clashing.append("keep_optimizer_state")
        if learner.lr_scheduler_interval != "epoch":
            clashing.append("lr_scheduler_interval")
        if clashing:
            named = ", ".join(f"`{name}=`" for name in clashing)
            raise ValueError(
                f"`train_fn=` replaces the package's training loop, so {named} would be "
                "ignored. Build the optimizer, scheduler and steps inside the function instead."
            )
    if learner.optimizer is not None and (learner.lr != 1e-3 or learner.weight_decay != 1e-4):
        raise ValueError(
            "`optimizer=` builds the optimizer, so `lr=` and `weight_decay=` would be ignored. "
            "Set them in the factory, for example "
            "`functools.partial(torch.optim.AdamW, lr=..., weight_decay=...)`."
        )
    if learner.lr_scheduler_interval not in ("epoch", "step"):
        raise ValueError(
            "lr_scheduler_interval must be 'epoch' or 'step'; got "
            f"{learner.lr_scheduler_interval!r}"
        )
    size = learner.predict_batch_size
    if size is not None and (
        isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1
    ):
        raise ValueError(f"predict_batch_size must be a positive integer or None; got {size!r}")


class TDTransformer(BaseEstimator):
    """The Deep LTMLE joint learner: one transformer for every node's nuisances.

    Pass it as ``LTMLE(joint_learner=TDTransformer())``.  In each outer fold the estimator
    clones it, fits it on the fold's training units with :meth:`fit_panel` and reads its
    held-out predictions with :meth:`predict_panel`; the shipped pooled per-node fluctuation
    then targets them.  The module docstring states the tokens, the heads, the regimen pass and
    the loss.

    The learner needs PyTorch (``pip install cleverly[torch]``) to fit and to predict.  It is
    built without it, so a pickled template can be inspected.

    Parameters
    ----------
    d_model : int, default=32
        Width of the default network's representation.
    n_heads : int, default=4
        Attention heads of the default network; ``d_model`` must be a multiple.
    n_layers : int, default=2
        Transformer blocks of the default network.
    d_ff : int, default=64
        Hidden width of each block's MLP.
    alpha : float, default=1.0
        Weight of the treatment loss.  The source's ``0.1`` raised the treatment head's error
        (0.072 to 0.113 on roadmap X94's S-c law) without lowering the sequential means'.
    beta : float, default=1.0
        Weight of the censoring loss.
    td_lambda : float, default=0.0
        Weight of the unit's own later outcomes in each sequential mean's training target, in
        ``[0, 1]``.  ``0`` is the source's one-step temporal-difference target
        :math:`Y_t + (1 - Y_t) \\hat V_{t+1}`.  Above ``0`` the target is the
        :math:`\\lambda`-return :math:`Y_t + (1 - Y_t) B_{t+1}`, where
        :math:`B_{t+1} = \\lambda Z^\\lambda_{t+1} + (1 - \\lambda) \\hat V_{t+1}` on a unit that
        still follows the regimen, uncensored, at node :math:`t + 1` and
        :math:`B_{t+1} = \\hat V_{t+1}` on one that does not; ``1`` reads the unit's observed
        outcomes until it leaves the regimen or is censored.  Every value gives a target whose
        conditional mean is the sequential mean when the later heads are exact.  The default
        keeps the source's construction.
    n_networks : int, default=1
        Networks trained per fit, each from its own seed, whose head logits are averaged
        before the sigmoid.  Every member trains on the same units with the same validation
        split; member ``0`` uses the fit's seed, so ``1`` is a single network.  The cost grows
        in proportion.
    lr : float, default=1e-3
        AdamW learning rate.
    weight_decay : float, default=1e-4
        AdamW decoupled weight decay.
    batch_size : int, default=64
        Units per mini-batch.
    max_epochs : int, default=300
        Epoch cap.
    patience : int, default=20
        Epochs without a validation improvement before stopping.  The canonical code trains a
        fixed number of epochs; on roadmap X94's S-c law that overfit (treatment-head error
        0.072 to 0.182), so early stopping stays.
    validation_fraction : float, default=0.2
        Share of the training units held for early stopping; ``0`` holds none.
    random_state : int, numpy Generator or None, default=None
        Seed of the initialization, the batch order, the validation split and the probe.
        ``None`` draws a seed from fresh operating-system entropy, so an unseeded fit does not
        repeat and leaves NumPy's global generator untouched.
    module : callable or None, default=None
        ``module(spec, generator) -> torch.nn.Module`` builds the network in place of
        ``TDTransformerModule``.  ``spec`` is a :class:`JointSpec`; ``generator`` is the fit's
        seeded ``torch.Generator``.  The module maps a :class:`TokenBatch` to
        :class:`JointHeads`.  A live module is refused.
    param_groups : callable or None, default=None
        ``param_groups(module) -> list[dict]``, the optimizer's parameter groups.
    optimizer : callable or None, default=None
        ``optimizer(params) -> torch.optim.Optimizer`` in place of AdamW.  ``lr`` and
        ``weight_decay`` must then stay at their defaults.
    lr_scheduler : callable or None, default=None
        ``lr_scheduler(optimizer)`` builds a scheduler.  A ``ReduceLROnPlateau`` receives the
        validation loss, or the training loss when nothing is held.
    lr_scheduler_interval : {"epoch", "step"}, default="epoch"
        When the package steps the scheduler.
    train_step : callable or None, default=None
        ``train_step(step)`` replaces one mini-batch update
        (:class:`~cleverly.learners.torch.TrainStep`).
    train_fn : callable or None, default=None
        ``train_fn(module, data, *, generator) -> TrainingRecord | None`` replaces the whole
        training loop.  ``data`` is a :class:`~cleverly.learners.torch.TrainingData` whose
        ``loss`` is the joint loss and whose ``batch(rows)`` builds the training tensors of
        those units on demand (:meth:`joint_loss` lists them).  It cannot be combined with
        ``param_groups``, ``optimizer``, ``lr_scheduler``, ``train_step`` or
        ``keep_optimizer_state=True``.
    keep_optimizer_state : bool, default=False
        Keep the optimizer's ``state_dict`` at the kept epoch as ``optimizer_state_``.
    predict_batch_size : int or None, default=None
        The most units per forward pass when predicting; ``None`` gives 4,096.  A pass also
        stays within a fixed byte budget for its inputs and activations, which takes fewer
        units on a wide panel or a large network.

    Attributes
    ----------
    spec_ : JointSpec
        The fitted network's shapes.
    state_ : dict
        The fitted module's ``state_dict``, as NumPy arrays.
    horizons_ : tuple of int
        The horizons the heads were trained for.
    training_record : TrainingRecord or None
        What the training did; ``None`` after a ``train_fn`` that returned none.
    n_epochs_ : int or None
        Epochs run.
    best_epoch_ : int or None
        The epoch whose weights were kept.
    members_ : tuple of TDTransformer
        The networks beyond member ``0`` when ``n_networks > 1``, each fitted; empty otherwise.
        The attributes above (``state_``, ``training_record``, ...) are member ``0``'s;
        :meth:`predict_heads` and :meth:`build_module` average every member's logits.
    optimizer_state_ : dict
        Only with ``keep_optimizer_state=True``: the optimizer's ``state_dict`` at the kept
        epoch, as tensors (needs PyTorch).

    See Also
    --------
    cleverly.longitudinal.LTMLE : The estimator whose ``joint_learner=`` takes it.
    cleverly.longitudinal.joint.panel_tokens : The tokens of a panel.

    Examples
    --------
    >>> from cleverly.learners.torch import TDTransformer
    >>> TDTransformer(d_model=16, n_heads=2, max_epochs=50).get_params()["d_model"]
    16
    """

    def __init__(
        self,
        *,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 64,
        alpha: float = 1.0,
        beta: float = 1.0,
        td_lambda: float = 0.0,
        n_networks: int = 1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        max_epochs: int = 300,
        patience: int = 20,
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
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.alpha = alpha
        self.beta = beta
        self.td_lambda = td_lambda
        self.n_networks = n_networks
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

    @classmethod
    def full_path_ensemble(cls, **params: Any) -> TDTransformer:
        """The network with full-path targets and five seeded members per fold.

        ``td_lambda=1.0`` trains each node's sequential-mean head on the observed path until the
        unit leaves the regimen, and ``n_networks=5`` averages five networks' logits.  Pair it
        with ``LTMLE(joint_initial="stack")``, which combines it with a recursion on held-out
        risk.  The defaults of :class:`TDTransformer` are the canonical Deep LTMLE network.

        Parameters
        ----------
        **params : object
            Any other :class:`TDTransformer` keyword; ``td_lambda`` and ``n_networks`` may be
            overridden too.

        Returns
        -------
        TDTransformer
            The unfitted network.

        Examples
        --------
        >>> from cleverly.learners.torch import TDTransformer
        >>> network = TDTransformer.full_path_ensemble(max_epochs=50)
        >>> network.td_lambda, network.n_networks
        (1.0, 5)
        """
        return cls(**{"td_lambda": 1.0, "n_networks": 5, **params})

    # ------------------------------------------------------------------ fitting

    def _check_settings(self) -> None:
        check_joint_hooks(self)
        if self.module is None and (
            int(self.d_model) < 1 or int(self.n_heads) < 1 or int(self.d_model) % int(self.n_heads)
        ):
            raise ValueError(
                f"d_model ({self.d_model}) must be a positive multiple of n_heads ({self.n_heads})"
            )
        if not 0.0 <= float(self.validation_fraction) < 1.0:
            raise ValueError(
                f"validation_fraction must lie in [0, 1); got {self.validation_fraction}"
            )
        for name in ("batch_size", "max_epochs", "patience", "n_layers", "d_ff", "n_networks"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be at least 1; got {getattr(self, name)}")
        if float(self.alpha) < 0.0 or float(self.beta) < 0.0:
            raise ValueError("alpha and beta must be non-negative")
        if not 0.0 <= float(self.td_lambda) <= 1.0:
            raise ValueError(f"td_lambda must lie in [0, 1]; got {self.td_lambda}")

    def _build(self, torch: Any, spec: JointSpec, generator: Any) -> Any:
        if self.module is None:
            from ._transformer_module import TDTransformerModule

            return TDTransformerModule(spec, generator)
        built = self.module(spec, generator)
        if not isinstance(built, torch.nn.Module):
            raise TypeError(f"module= must return a torch.nn.Module; got {type(built).__name__}")
        return built

    def fit_panel(
        self,
        tokens: PanelTokens,
        masks: np.ndarray,
        regimens: np.ndarray,
        horizons: Sequence[int],
        weights: np.ndarray | None = None,
        *,
        rows: np.ndarray | None = None,
    ) -> TDTransformer:
        """Train the network on a panel's units.

        Every unit passed belongs to the training fold: early stopping and the probe read only
        these units.

        Parameters
        ----------
        tokens : PanelTokens
            The panel.
        masks : numpy.ndarray
            ``(R, n, T)`` boolean: unit ``i`` followed regimen ``r`` through node ``t``, was
            still observed after ``t`` and, on a survival outcome, had no event before ``t``.
            These are the units the loss of node ``t`` reads.
        regimens : numpy.ndarray
            ``(R, n, T)`` the arm, 0 or 1, each regimen assigns each unit at each node.
        horizons : sequence of int
            The horizons, each in ``1..T``; an end-of-study outcome has only ``T``.
        weights : numpy.ndarray or None
            ``(n,)`` observation weights; ``None`` weighs every unit one.
        rows : numpy.ndarray or None
            Private: the positions in ``tokens`` of the ``n`` units trained on, in the order of
            ``masks``, ``regimens`` and ``weights``; ``None`` trains on every unit.  The fit is
            the one on ``tokens.subset(rows)``, without the copy.

        Returns
        -------
        TDTransformer
            The fitted learner.

        Raises
        ------
        ImportError
            Without PyTorch.
        TypeError
            For a live torch object in a hook, or a module or ``train_fn`` that returns the
            wrong type.
        ValueError
            For shapes that do not match, a module that breaks the causality probe or the row
            independence, or non-finite trained parameters.
        """
        torch = require_torch(type(self).__name__)
        self._check_settings()
        rows = np.arange(tokens.n) if rows is None else np.asarray(rows, dtype=np.int64)
        n, n_nodes = len(rows), tokens.n_nodes
        masks = np.asarray(masks, dtype=bool)
        arms = np.nan_to_num(np.asarray(regimens, dtype=float), nan=0.0)
        if masks.ndim != 3 or masks.shape[1:] != (n, n_nodes) or arms.shape != masks.shape:
            raise ValueError(
                f"masks and regimens must have shape (R, {n}, {n_nodes}); got {masks.shape} "
                f"and {arms.shape}"
            )
        horizons = tuple(int(k) for k in horizons)
        if not horizons or any(not 1 <= k <= n_nodes for k in horizons):
            raise ValueError(f"horizons must lie in 1..{n_nodes}; got {horizons}")
        if not tokens.survival and horizons != (n_nodes,):
            raise ValueError("an end-of-study outcome has the one horizon T")
        unit_weights = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
        seed = _joint_seed(self.random_state)
        rng = np.random.default_rng(getattr(self, "_split_seed", seed))
        self.centre_, self.scale_ = _token_scale(tokens, unit_weights, rows)
        train_rows, validation_rows = validation_split(
            n, float(self.validation_fraction), rng, weights=unit_weights
        )
        spec = JointSpec(
            token_width=tokens.token_width,
            n_tokens=tokens.length,
            n_nodes=n_nodes,
            n_regimens=int(masks.shape[0]),
            n_horizons=len(horizons),
            d_model=int(self.d_model),
            n_heads=int(self.n_heads),
            n_layers=int(self.n_layers),
            d_ff=int(self.d_ff),
        )
        self.spec_ = spec
        self.horizons_ = horizons
        user_module = self.module is not None
        active = user_module or self.train_step is not None or self.train_fn is not None
        kept: list[Any] | None = [] if self.keep_optimizer_state else None
        with fit_threads(torch), user_random(torch, seed, active=active):
            generator = generator_for(torch, seed)
            module = self._build(torch, spec, generator)
            if user_module:
                check_fresh_module(module)
                versions = tensor_versions(module)
            batch = self._fit_batches(torch, tokens, rows, masks, arms)
            tensor_weights = torch.as_tensor(unit_weights, dtype=torch.float32)
            loss = self.joint_loss(torch, spec, horizons, tokens.survival, tokens.has_censoring)
            if self.train_fn is None:
                record: TrainingRecord | None = train(
                    torch,
                    module,
                    loss,
                    batch,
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
                    eval_rows=_forward_rows(spec),
                )
            else:
                record = self._run_train_fn(
                    torch,
                    module,
                    loss,
                    batch,
                    tensor_weights,
                    train_rows,
                    validation_rows,
                    generator,
                )
            module = module.to(device="cpu", dtype=torch.float32).eval()
            if user_module:
                register_trained(versions)
            for name, value in module.state_dict().items():
                if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                    raise ValueError(
                        f"the joint learner's trained {name!r} is not finite; lower the "
                        "learning rate or check the module"
                    )
            self.state_ = numpy_tree(dict(module.state_dict()))
            self._fit_seed = seed
            # Every prediction, the probe's included, reads a module rebuilt from `state_`, so
            # the numbers that enter the estimate are the ones a stored or pickled learner
            # gives: state outside `state_dict()` (a non-persistent buffer, a reference the
            # factory kept) does not reach them.
            module = self._member_module()
            del batch
            probe_units = _probe_units(torch, tokens, rows, masks, generator)
            causality_probe(torch, module, self, tokens, arms, probe_units, generator, rows=rows)
        self._module = module
        self.training_record = record
        self.n_epochs_ = None if record is None else record.n_epochs
        self.best_epoch_ = None if record is None else record.best_epoch
        self._optimizer_state = None if kept is None else kept[0]
        self.members_ = self._fit_members(seed, tokens, masks, regimens, horizons, weights, rows)
        return self

    def _fit_members(
        self,
        seed: int,
        tokens: PanelTokens,
        masks: np.ndarray,
        regimens: np.ndarray,
        horizons: Sequence[int],
        weights: np.ndarray | None,
        rows: np.ndarray,
    ) -> tuple[TDTransformer, ...]:
        """Members ``1 .. n_networks - 1``: the same settings, seeds spawned from ``seed``, and
        member ``0``'s validation split."""
        count = int(self.n_networks)
        if count == 1:
            return ()
        spawned = np.random.SeedSequence(seed).spawn(count)
        members = []
        for child in spawned[1:]:
            member = clone(self).set_params(
                n_networks=1, random_state=int(child.generate_state(1)[0]) % (2**31 - 1)
            )
            member._split_seed = seed
            members.append(member.fit_panel(tokens, masks, regimens, horizons, weights, rows=rows))
        return tuple(members)

    def _fit_batches(
        self,
        torch: Any,
        tokens: PanelTokens,
        rows: np.ndarray,
        masks: np.ndarray,
        arms: np.ndarray,
    ) -> Callable[[Any], list[Any]]:
        """``batch(positions)``: the training tensors of the fold's units at ``positions``, in
        the order :meth:`joint_loss` reads them.

        The observed pass's standardized, masked inputs are cached once as ``float32`` compact
        blocks; a batch scatters them into a zero-filled padded buffer and overwrites only the
        treatment and censoring tokens for each regimen's pass.  Standardization, masking and
        the cast are elementwise, so each batch is bit for bit the rows of the full padded
        ``float32`` arrays.
        """
        length, width = tokens.length, tokens.token_width
        n_regimens = int(arms.shape[0])
        columns = tokens.compact_columns()
        cache = np.empty((len(rows), len(columns)), dtype=np.float32)
        step = _build_rows(tokens)
        buffer = np.empty((min(step, len(rows)), length, width))
        for start in range(0, len(rows), step):
            chunk = rows[start : start + step]
            values = tokens.padded(chunk, scale=(self.centre_, self.scale_), out=buffer)
            cache[start : start + len(chunk)] = torch.as_tensor(
                values.reshape(len(chunk), length * width)[:, columns], dtype=torch.float32
            ).numpy()
        cached = torch.from_numpy(cache)
        flat = torch.as_tensor(columns)
        treatment_at = np.array([treatment_position(t) for t in range(1, tokens.n_nodes + 1)])
        censoring_at = treatment_at + 1
        centre, scale = self.centre_, self.scale_
        visible = tokens.visible[rows]
        followers = torch.as_tensor(np.transpose(masks, (1, 0, 2)), dtype=torch.bool)
        at_risk = torch.as_tensor(tokens.at_risk[rows], dtype=torch.bool)
        treatment = torch.as_tensor(tokens.treatment[rows], dtype=torch.float32)
        censored = torch.as_tensor(1.0 - tokens.uncensored[rows], dtype=torch.float32)
        event = torch.as_tensor(tokens.event[rows], dtype=torch.float32)
        final = torch.as_tensor(tokens.final[rows], dtype=torch.float32)

        def batch(positions: Any) -> list[Any]:
            index = torch.as_tensor(positions, dtype=torch.long)
            units = index.numpy()
            size = int(index.numel())
            seen = visible[units]
            observed = torch.zeros((size, length, width), dtype=torch.float32)
            observed.view(size, length * width)[:, flat] = cached[index]
            counterfactual = observed.unsqueeze(1).repeat(1, n_regimens, 1, 1)
            for r in range(n_regimens):
                arm = (arms[r][units] - centre[treatment_at, 0]) / scale[treatment_at, 0]
                kept = (1.0 - centre[censoring_at, 0]) / scale[censoring_at, 0]
                counterfactual[:, r, treatment_at, 0] = torch.as_tensor(
                    np.where(seen[:, treatment_at], arm, 0.0), dtype=torch.float32
                )
                counterfactual[:, r, censoring_at, 0] = torch.as_tensor(
                    np.where(seen[:, censoring_at], kept[None], 0.0), dtype=torch.float32
                )
            return [
                observed,
                counterfactual,
                torch.as_tensor(attention_mask(seen), dtype=torch.bool),
                followers[index],
                at_risk[index],
                treatment[index],
                censored[index],
                event[index],
                final[index],
            ]

        return batch

    def joint_loss(
        self,
        torch: Any,
        spec: JointSpec,
        horizons: Sequence[int],
        survival: bool,
        has_censoring: bool,
    ) -> Callable[[Any, Sequence[Any]], Any]:
        """The per-unit joint loss ``loss(module, batch) -> (b,)`` that training minimizes.

        ``batch`` is the training tensors of the batch's units: the observed token
        values, the regimen-pass token values ``(b, R, S, w)``, the attention mask, the
        followers ``(b, R, T)``, the units at risk ``(b, T)``, the treatment, the censoring
        indicator ``1 - C_t``, the event at each node and the end-of-study outcome.

        Parameters
        ----------
        torch : module
            The ``torch`` module.
        spec : JointSpec
            The network's shapes.
        horizons : sequence of int
            The horizons, in head order.
        survival : bool
            Whether the outcome is an absorbing event.
        has_censoring : bool
            Whether the censoring loss applies.

        Returns
        -------
        callable
            The loss.
        """
        types_, nodes = token_layout(spec.n_nodes)
        type_index = torch.as_tensor(types_)
        node_index = torch.as_tensor(nodes)
        times = range(1, spec.n_nodes + 1)
        c_at = torch.as_tensor([censoring_position(t) for t in times])
        l_at = torch.as_tensor([covariate_position(t) for t in times])
        a_at = torch.as_tensor([treatment_position(t) for t in times])
        alpha, beta = float(self.alpha), float(self.beta)
        lam = float(self.td_lambda)
        bce = torch.nn.functional.binary_cross_entropy_with_logits

        def loss(module: Any, batch: Sequence[Any]) -> Any:
            observed, counterfactual, attention, followers, at_risk = batch[:5]
            treatment, censored, event, final = batch[5:9]
            heads = module_heads(module, TokenBatch(observed, type_index, node_index, attention))
            check_heads(heads, observed.shape[0], spec)
            q_observed = heads.q[:, c_at]  # (b, T, R, K)
            total = torch.zeros(observed.shape[0], dtype=torch.float32)
            for r in range(spec.n_regimens):
                with torch.no_grad():
                    passed = module_heads(
                        module,
                        TokenBatch(counterfactual[:, r], type_index, node_index, attention),
                    )
                    later = torch.sigmoid(passed.q[:, c_at, r, :])  # (b, T, K)
                for h, horizon in enumerate(horizons):
                    targets = (
                        one_step_targets(later[:, :, h], event, final, horizon, survival)
                        if lam == 0.0
                        else lambda_targets(
                            later[:, :, h], event, final, followers[:, r], horizon, survival, lam
                        )
                    )
                    for t in range(1, horizon + 1):
                        term = bce(q_observed[:, t - 1, r, h], targets[t - 1], reduction="none")
                        total = total + torch.where(followers[:, r, t - 1], term, 0.0)
            if alpha:
                term = bce(heads.treatment[:, l_at], treatment, reduction="none")
                total = total + alpha * torch.where(at_risk, term, 0.0).sum(dim=1)
            if beta and has_censoring:
                term = bce(heads.censoring[:, a_at], censored, reduction="none")
                total = total + beta * torch.where(at_risk, term, 0.0).sum(dim=1)
            return total

        return loss

    def _run_train_fn(
        self,
        torch: Any,
        module: Any,
        loss: Any,
        batch: Callable[[Any], list[Any]],
        weights: Any,
        train_rows: np.ndarray,
        validation_rows: np.ndarray,
        generator: Any,
    ) -> TrainingRecord | None:
        index = torch.as_tensor(train_rows, dtype=torch.long)
        if not float(weights[index].sum()) > 0.0:
            raise ValueError("the training rows carry no weight; pass weights with a positive sum")
        mean_weight = float(weights[index].sum()) / int(index.numel())

        def batch_loss(rows: Any) -> Any:
            return mini_batch_loss(loss(module, batch(rows)), weights[rows], mean_weight)

        data = TrainingData(
            batch=batch,
            weights=weights,
            train_rows=index,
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
                    "alpha": float(self.alpha),
                    "beta": float(self.beta),
                }
            ),
        )
        assert self.train_fn is not None
        record = self.train_fn(module, data, generator=generator)
        if record is not None and not isinstance(record, TrainingRecord):
            raise TypeError(
                "train_fn= must return a cleverly.learners.torch.TrainingRecord or None; got "
                f"{type(record).__name__}"
            )
        return record

    # ------------------------------------------------------------------ inputs

    def _standardized(self, values: np.ndarray, visible: np.ndarray) -> np.ndarray:
        scaled = (values - self.centre_[None]) / self.scale_[None]
        return np.where(visible[..., None], scaled, 0.0)

    def to_tensor(
        self, tokens: PanelTokens, *, regimen_pass: Any = None, device: Any = None
    ) -> TokenBatch:
        """The input map: the :class:`TokenBatch` the module was trained on.

        On all units this materializes the whole padded ``(n, S, token_width)`` input and its
        ``(n, S, S)`` attention mask; the fit and the predictions build them in chunks.

        Parameters
        ----------
        tokens : PanelTokens
            The units, from :func:`cleverly.longitudinal.joint.panel_tokens`.
        regimen_pass : array-like or None
            ``(n, T)`` arms 0 or 1: build the counterfactual pass that sets every treatment
            token to them and every censoring token to "observed".  ``None`` is the observed
            pass.
        device : str, torch.device or None
            Where to put the tensors; ``None`` keeps them on CPU.

        Returns
        -------
        TokenBatch
            The module's input.
        """
        torch = require_torch(type(self).__name__)
        self._check_fitted()
        arms = None if regimen_pass is None else _pass_arms(regimen_pass)
        batch = self._chunk_input(torch, tokens, np.arange(tokens.n), arms, None)
        return batch if device is None else batch.to(device)

    def _chunk_input(
        self,
        torch: Any,
        tokens: PanelTokens,
        rows: np.ndarray,
        arms: np.ndarray | None,
        buffer: np.ndarray | None,
    ) -> TokenBatch:
        """The module's input for ``rows``, standardized in place in ``buffer``."""
        values = tokens.padded(rows, arm=arms, scale=(self.centre_, self.scale_), out=buffer)
        types_, nodes = token_layout(tokens.n_nodes)
        return TokenBatch(
            torch.as_tensor(values, dtype=torch.float32),
            torch.as_tensor(types_),
            torch.as_tensor(nodes),
            torch.as_tensor(attention_mask(tokens.visible[rows]), dtype=torch.bool),
        )

    # ------------------------------------------------------------------ prediction

    def _check_fitted(self) -> None:
        if not hasattr(self, "state_"):
            raise AttributeError("this TDTransformer is not fitted; call fit_panel first")

    def build_module(self) -> Any:
        """A new ``torch.nn.Module`` holding the fitted weights, in ``eval()`` mode.

        Each call builds a new object, so changing it does not change the learner.  On an
        ensemble (``n_networks > 1``) the module holds every member and returns the mean of
        their logits, as :meth:`predict_heads` does.

        Returns
        -------
        torch.nn.Module
            The factory's module with ``state_`` loaded, or the members' mean.
        """
        members = getattr(self, "members_", ())
        if not members:
            return self._member_module()
        torch = require_torch(type(self).__name__)
        return _mean_heads(torch, [self._member_module(), *(m._member_module() for m in members)])

    def _member_module(self) -> Any:
        """This network's own module, without its ensemble members."""
        torch = require_torch(type(self).__name__)
        self._check_fitted()
        with user_random(torch, self._fit_seed, active=self.module is not None):
            module = self._build(torch, self.spec_, generator_for(torch, self._fit_seed))
        try:
            module.load_state_dict(torch_tree(torch, self.state_), strict=True)
        except RuntimeError as error:
            raise RuntimeError(
                "`module=` must build the same architecture on every call with the same `spec` "
                "and `generator`; the module it built to hold the fitted weights does not match "
                "the one it trained."
            ) from error
        return module.to(dtype=torch.float32).eval()

    def _fitted_module(self) -> Any:
        if getattr(self, "_module", None) is None:
            self._module = self._member_module()
        return self._module

    def predict_heads(self, tokens: PanelTokens, *, regimen_pass: Any = None) -> JointHeads:
        """The module's outputs at every token, as NumPy ``float64`` logits.

        Parameters
        ----------
        tokens : PanelTokens
            The units.
        regimen_pass : array-like or None
            ``(n, T)`` arms of a counterfactual pass, as for :meth:`to_tensor`; ``None`` is the
            observed pass.

        Returns
        -------
        JointHeads
            ``q`` ``(n, S, R, K)``, ``treatment`` and ``censoring`` ``(n, S)``, and ``hidden``
            when the module returns it, at full size ``(n, S, d_model)``; an ensemble reports
            no ``hidden``.
        """
        torch = require_torch(type(self).__name__)
        self._check_fitted()
        arms = None if regimen_pass is None else _pass_arms(regimen_pass)
        rows = np.arange(tokens.n)
        size = self._predict_rows()
        buffer = np.empty((min(size, tokens.n), tokens.length, tokens.token_width))
        parts: list[tuple[Any, ...]] = []
        with fit_threads(torch), torch.no_grad():
            for start in range(0, tokens.n, size):
                chunk = rows[start : start + size]
                parts.append(
                    self._chunk_heads(
                        torch,
                        tokens,
                        chunk,
                        None if arms is None else arms[chunk],
                        buffer,
                        hidden=True,
                    )
                )
        if not parts:
            empty = np.zeros((0, self.spec_.n_tokens))
            shape = (0, self.spec_.n_tokens, self.spec_.n_regimens, self.spec_.n_horizons)
            return JointHeads(np.zeros(shape), empty, empty.copy())

        def joined(index: int) -> Any:
            pieces = [part[index] for part in parts]
            if any(piece is None for piece in pieces):
                return None
            return np.concatenate(pieces, axis=0)

        return JointHeads(joined(0), joined(1), joined(2), joined(3))

    def _predict_rows(self) -> int:
        """Units per prediction chunk: the user's cap or the byte budget, whichever is smaller."""
        cap = int(self.predict_batch_size or DEFAULT_PREDICT_BATCH)
        return max(1, min(cap, _forward_rows(self.spec_)))

    def _chunk_heads(
        self,
        torch: Any,
        tokens: PanelTokens,
        rows: np.ndarray,
        arms: np.ndarray | None,
        buffer: np.ndarray,
        *,
        hidden: bool = False,
    ) -> tuple[Any, ...]:
        """``(q, treatment, censoring, hidden)`` as ``float64`` for ``rows``.

        An ensemble's heads are its members' mean logits, accumulated member by member in the
        order of an axis-0 mean (``acc = h_0``, ``acc = acc + h_m``, one ``acc / M``); a
        member's hidden state is its own representation, so the ensemble reports none.
        """
        networks = [self, *getattr(self, "members_", ())]
        total: list[np.ndarray] = []
        kept = None
        for network in networks:
            batch = network._chunk_input(torch, tokens, rows, arms, buffer)
            heads = module_heads(network._fitted_module(), batch)
            check_heads(heads, len(rows), network.spec_)
            values = [heads.q, heads.treatment, heads.censoring]
            values = [value.double().numpy() for value in values]
            if not total:
                total = values
                if hidden and len(networks) == 1 and heads.hidden is not None:
                    kept = heads.hidden.double().numpy()
            else:
                total = [acc + value for acc, value in zip(total, values, strict=True)]
            del heads, batch
        if len(networks) > 1:
            total = [acc / len(networks) for acc in total]
        return (*total, kept)

    def predict_panel(
        self,
        tokens: PanelTokens,
        regimens: np.ndarray,
        horizons: Sequence[int],
        *,
        rows: Any = None,
    ) -> JointPredictions:
        """The heads the joint path reads, at their positions, as probabilities.

        Parameters
        ----------
        tokens : PanelTokens
            The units, usually a fold's held-out units.
        regimens : numpy.ndarray
            ``(R, n, T)`` each regimen's arms for these units, in the order of the fit.
        horizons : sequence of int
            The horizons, which must be the ones of the fit.
        rows : array-like or None
            Positions of the units to predict within ``tokens``, in order; ``None`` is every
            unit.  ``regimens`` then holds these units' arms.

        Returns
        -------
        JointPredictions
            The sequential means in the observed and each regimen's pass, and the treatment and
            censoring probabilities.
        """
        torch = require_torch(type(self).__name__)
        self._check_fitted()
        horizons = tuple(int(k) for k in horizons)
        if horizons != self.horizons_:
            raise ValueError(
                f"the network was fitted for horizons {self.horizons_}; got {horizons}"
            )
        arms = np.nan_to_num(np.asarray(regimens, dtype=float), nan=0.0)
        if arms.shape[0] != self.spec_.n_regimens:
            raise ValueError(
                f"the network was fitted for {self.spec_.n_regimens} regimens; got {arms.shape[0]}"
            )
        units = np.arange(tokens.n) if rows is None else np.asarray(rows)
        n, n_nodes, n_regimens = len(units), tokens.n_nodes, arms.shape[0]
        times = range(1, n_nodes + 1)
        c_at = [censoring_position(t) for t in times]
        l_at = [covariate_position(t) for t in times]
        a_at = [treatment_position(t) for t in times]
        n_horizons = self.spec_.n_horizons
        q_observed = np.empty((n_regimens, n_horizons, n, n_nodes))
        q_regimen = np.empty_like(q_observed)
        treatment = np.empty((n, n_nodes))
        censoring = np.empty_like(treatment)
        treatment_regimen = np.empty((n_regimens, n, n_nodes))
        censoring_regimen = np.empty_like(treatment_regimen)
        size = self._predict_rows()
        buffer = np.empty((min(size, max(n, 1)), tokens.length, tokens.token_width))
        with fit_threads(torch), torch.no_grad():
            for start in range(0, n, size):
                # Each chunk keeps only the per-unit values the estimator reads, one pass at a
                # time, so no pass's full heads outlive it.
                at = slice(start, min(start + size, n))
                chunk = units[at]
                q, observed_treatment, observed_censoring, _ = self._chunk_heads(
                    torch, tokens, chunk, None, buffer
                )
                q_observed[:, :, at] = _sigmoid(np.transpose(q[:, c_at], (2, 3, 0, 1)))
                treatment[at] = _sigmoid(observed_treatment[:, l_at])
                censoring[at] = _sigmoid(observed_censoring[:, a_at])
                del q, observed_treatment, observed_censoring
                for r in range(n_regimens):
                    q, passed_treatment, passed_censoring, _ = self._chunk_heads(
                        torch, tokens, chunk, arms[r, at], buffer
                    )
                    q_regimen[r, :, at] = _sigmoid(np.transpose(q[:, c_at, r], (2, 0, 1)))
                    treatment_regimen[r, at] = _sigmoid(passed_treatment[:, l_at])
                    censoring_regimen[r, at] = _sigmoid(passed_censoring[:, a_at])
                    del q, passed_treatment, passed_censoring
        return JointPredictions(
            q_observed=q_observed,
            q_regimen=q_regimen,
            treatment=treatment,
            censoring=censoring,
            treatment_regimen=treatment_regimen,
            censoring_regimen=censoring_regimen,
        )

    @property
    def optimizer_state_(self) -> dict[str, Any]:
        """The optimizer's ``state_dict`` at the kept epoch, as tensors.

        Raises
        ------
        AttributeError
            Without ``keep_optimizer_state=True`` or before a fit.
        """
        state = getattr(self, "_optimizer_state", None)
        if state is None:
            raise AttributeError("optimizer_state_ needs keep_optimizer_state=True and a fit")
        return dict(torch_tree(require_torch(type(self).__name__), state))

    # ------------------------------------------------------------------ pickling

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


# ---------------------------------------------------------------------------- helpers


def one_step_targets(later: Any, event: Any, final: Any, horizon: int, survival: bool) -> list[Any]:
    """The source's one-step temporal-difference targets of nodes ``1 .. horizon``.

    ``later`` is ``(b, T)``: the detached regimen-pass head of each node.  Node ``horizon``'s
    target is :math:`Y_k` (``final`` on an end-of-study outcome); node ``t < horizon``'s is
    :math:`Y_t + (1 - Y_t) \\hat V_{t+1}` on a survival outcome and :math:`\\hat V_{t+1}` otherwise.
    """
    targets = []
    for t in range(1, horizon + 1):
        if t == horizon:
            targets.append(event[:, t - 1] if survival else final)
        else:
            value = later[:, t]
            targets.append(event[:, t - 1] + (1.0 - event[:, t - 1]) * value if survival else value)
    return targets


def lambda_targets(
    later: Any,
    event: Any,
    final: Any,
    followers: Any,
    horizon: int,
    survival: bool,
    lam: float,
) -> list[Any]:
    """The :math:`\\lambda`-return targets of nodes ``1 .. horizon`` (``td_lambda``).

    ``later`` is ``(b, T)``, the detached regimen-pass heads; ``followers`` is ``(b, T)``,
    whether each unit followed the regimen through each node, was still observed after it and,
    on a survival outcome, had no event before it.  From the horizon backwards,
    :math:`B_{t+1}` is :math:`\\lambda Z_{t+1} + (1 - \\lambda) \\hat V_{t+1}` on a follower of node
    :math:`t + 1` and :math:`\\hat V_{t+1}` otherwise, and :math:`Z_t = Y_t + (1 - Y_t) B_{t+1}`
    on a survival outcome (:math:`B_{t+1}` otherwise).  Every branch is a ``where``, never a
    product with an indicator, because a position masked after an event or censoring can hold
    any value, NaN included.
    """
    targets: list[Any] = [None] * horizon
    carried = event[:, horizon - 1] if survival else final
    targets[horizon - 1] = carried
    for t in range(horizon - 1, 0, -1):
        value = later[:, t]
        follows = followers[:, t]
        blended = lam * carried + (1.0 - lam) * value
        bootstrap = blended.where(follows, value)
        if survival:
            had_event = event[:, t - 1] > 0.5
            carried = bootstrap.where(~had_event, event[:, t - 1])
        else:
            carried = bootstrap
        targets[t - 1] = carried
    # A non-follower's target is never read (the loss term is masked), but a NaN there would
    # still poison the masked term's gradient, so the unread values are made finite.  A
    # follower's target is left as computed, so a defect that reaches it is not hidden.
    return [
        target.where(followers[:, t], target.nan_to_num(nan=0.0, posinf=1.0, neginf=0.0))
        for t, target in enumerate(targets)
    ]


def _mean_heads(torch: Any, modules: list[Any]) -> Any:
    """A module that runs every member and returns the mean of their logits."""

    class MeanHeads(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.members = torch.nn.ModuleList(modules)

        def forward(self, batch: Any) -> JointHeads:
            heads = [member(batch) for member in self.members]
            return JointHeads(
                q=torch.stack([h.q for h in heads]).mean(dim=0),
                treatment=torch.stack([h.treatment for h in heads]).mean(dim=0),
                censoring=torch.stack([h.censoring for h in heads]).mean(dim=0),
            )

    return MeanHeads().eval()


def _joint_seed(random_state: Any) -> int:
    """The fit's seed; an unset one is drawn from fresh entropy, not NumPy's global generator.

    An unseeded fit therefore leaves the caller's global NumPy state as it found it, as the
    shipped recursion's learners do.
    """
    if random_state is None:
        # A recomputation would draw other entropy, so a cached assessment must not reuse it.
        note_fresh_entropy()
        entropy = np.random.SeedSequence().generate_state(1, dtype=np.uint32)[0]
        return int(entropy) % (2**31 - 1)
    return resolve_seed(random_state)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.asarray(values, dtype=np.float64))))


def _chunk_bytes() -> int:
    """The byte budget of one internal chunk, :data:`CHUNK_BYTES`, read at call time."""
    return int(CHUNK_BYTES)


def _build_rows(tokens: PanelTokens) -> int:
    """Units per padded ``float64`` chunk within the byte budget."""
    return max(1, _chunk_bytes() // (tokens.length * tokens.token_width * 8))


def _forward_rows(spec: JointSpec) -> int:
    """Units per no-grad forward chunk: the ``R + 1`` ``float32`` passes and their activations
    within the byte budget, rounded down to a power of two.

    torch's CPU kernels can give a unit's outputs that differ in the last ``float32`` bit with
    the number of rows in its batch (on one machine, batches of 7, 10 or 13 rows moved a
    censoring logit by one unit in the last place where 1, 2, 4, 8, ... 64 did not).  Full
    chunks of a power of two keep to the sizes where they agree, and at the
    :data:`DEFAULT_PREDICT_BATCH` cap a prediction's chunks are the ones before chunking was
    bounded in bytes.
    """
    passes = spec.n_regimens + 1
    activations = (
        passes * spec.n_layers * (_ACT_C1 * spec.d_model + spec.d_ff + spec.n_heads * spec.n_tokens)
    )
    per_unit = spec.n_tokens * (4 * spec.token_width * passes + 4 * activations)
    rows = max(1, _chunk_bytes() // per_unit)
    return 1 << (rows.bit_length() - 1)


def _carry(total: np.ndarray | None, work: np.ndarray, size: int) -> np.ndarray:
    """Add the ``size`` rows ``work[1 : size + 1]`` to ``total`` in the order of one axis-0 sum.

    An axis-0 sum of a C-ordered array adds its rows one by one, so summing ``total`` in front
    of the next rows continues the sum of the whole array bit for bit.
    """
    if total is None:
        return np.asarray(work[1 : size + 1].sum(axis=0))
    work[0] = total
    return np.asarray(work[: size + 1].sum(axis=0))


def _token_scale(
    tokens: PanelTokens, weights: np.ndarray, rows: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The weighted centre and scale of every token column over the units that observe it.

    The sums run over padded chunks of ``rows`` and carry from chunk to chunk in the order of
    one axis-0 sum over the whole padded array, so the result does not depend on the chunk
    size.

    Parameters
    ----------
    tokens : PanelTokens
        The panel.
    weights : numpy.ndarray
        ``(len(rows),)`` the weights of ``rows``, in their order.
    rows : numpy.ndarray or None
        The units; ``None`` is every unit.

    Returns
    -------
    tuple of numpy.ndarray
        ``(S, token_width)`` centre and scale.
    """
    rows = np.arange(tokens.n) if rows is None else np.asarray(rows)
    length, width = tokens.length, tokens.token_width
    step = _build_rows(tokens)
    count = min(step, len(rows))
    buffer = np.empty((count, length, width))
    work = np.empty((count + 1, length, width))
    present = np.empty((count + 1, length, 1))
    total: np.ndarray | None = None
    weighted: np.ndarray | None = None
    for start in range(0, len(rows), step):
        chunk = rows[start : start + step]
        size = len(chunk)
        values = tokens.padded(chunk, out=buffer)
        np.multiply(
            tokens.visible[chunk][..., None],
            weights[start : start + size, None, None],
            out=present[1 : size + 1],
        )
        total = _carry(total, present, size)
        np.multiply(values, present[1 : size + 1], out=work[1 : size + 1])
        weighted = _carry(weighted, work, size)
    if total is None or weighted is None:
        total = np.zeros((length, 1))
        weighted = np.zeros((length, width))
    safe = np.where(total > 0.0, total, 1.0)
    centre = weighted / safe
    squares: np.ndarray | None = None
    for start in range(0, len(rows), step):
        chunk = rows[start : start + step]
        size = len(chunk)
        values = tokens.padded(chunk, out=buffer)
        np.multiply(
            tokens.visible[chunk][..., None],
            weights[start : start + size, None, None],
            out=present[1 : size + 1],
        )
        np.subtract(values, centre[None], out=work[1 : size + 1])
        np.square(work[1 : size + 1], out=work[1 : size + 1])
        np.multiply(work[1 : size + 1], present[1 : size + 1], out=work[1 : size + 1])
        squares = _carry(squares, work, size)
    if squares is None:
        squares = np.zeros((length, width))
    spread = np.sqrt(squares / safe)
    scale = np.where(spread > 1e-12, spread, 1.0)
    return np.where(total > 0.0, centre, 0.0), scale


def _pass_arms(regimen_pass: Any) -> np.ndarray:
    """A counterfactual pass's arms as ``float64``, a missing arm read as 0."""
    return np.nan_to_num(np.asarray(regimen_pass, dtype=float))


def regimen_values(tokens: PanelTokens, arms: np.ndarray) -> np.ndarray:
    """Raw token values of a regimen's counterfactual pass, padded, for every unit of ``tokens``.

    Every treatment token takes the regimen's arm and every censoring token the value 1,
    "still observed", at every node.

    Parameters
    ----------
    tokens : PanelTokens
        The units.
    arms : numpy.ndarray
        ``(n, T)`` the regimen's arms.

    Returns
    -------
    numpy.ndarray
        ``(n, S, token_width)`` values.
    """
    return tokens.padded(arm=np.asarray(arms, dtype=float))


def attention_mask(visible: np.ndarray) -> np.ndarray:
    """``(n, S, S)`` the causal mask with each unit's masked tokens closed as keys.

    Every query keeps its own entry, so no row is empty.

    Parameters
    ----------
    visible : numpy.ndarray
        ``(n, S)`` observed tokens.

    Returns
    -------
    numpy.ndarray
        The boolean mask.
    """
    length = visible.shape[1]
    causal = np.tril(np.ones((length, length), dtype=bool))
    return (causal[None] & visible[:, None, :]) | np.eye(length, dtype=bool)[None]


def module_heads(module: Any, batch: TokenBatch) -> JointHeads:
    """Call ``module`` on ``batch`` and refuse anything but :class:`JointHeads`.

    Parameters
    ----------
    module : torch.nn.Module
        The network.
    batch : TokenBatch
        Its input.

    Returns
    -------
    JointHeads
        The outputs.
    """
    heads = module(batch)
    if not isinstance(heads, JointHeads):
        raise TypeError(
            "the module that `module=` built must return a "
            f"cleverly.learners.torch.JointHeads; got {type(heads).__name__}"
        )
    return heads


def check_heads(heads: JointHeads, size: int, spec: JointSpec) -> None:
    """Refuse outputs whose shapes are not the ones :class:`JointSpec` describes.

    Parameters
    ----------
    heads : JointHeads
        The outputs.
    size : int
        Units in the batch.
    spec : JointSpec
        The shapes.
    """
    expected = {
        "q": (size, spec.n_tokens, spec.n_regimens, spec.n_horizons),
        "treatment": (size, spec.n_tokens),
        "censoring": (size, spec.n_tokens),
    }
    for name, shape in expected.items():
        received = tuple(getattr(heads, name).shape)
        if received != shape:
            raise ValueError(
                f"the module that `module=` built returns `{name}` of shape {received}; "
                f"expected {shape}"
            )


def _probe_units(
    torch: Any, tokens: PanelTokens, rows: np.ndarray, masks: np.ndarray, generator: Any
) -> np.ndarray:
    """Up to 16 training units: two with an event, two censored, two with a masked token before
    the last one, and two followed to the end under each regimen when the fold has them, then
    filled at random.

    A masked token before the last is one a later read position could read, so a module that
    reads masked tokens of other units shows it only when such a unit is replaced.  The units
    are positions in ``rows``, the fold's units in ``tokens``.
    """
    strata = [
        tokens.event[rows].any(axis=1),
        (tokens.at_risk[rows] & ~tokens.uncensored[rows]).any(axis=1),
        (~tokens.visible[rows, :-1]).any(axis=1),
        *(masks[r, :, -1] for r in range(masks.shape[0])),
    ]
    chosen: list[int] = []
    for members in strata:
        candidates = [int(i) for i in np.flatnonzero(members) if int(i) not in chosen]
        if not candidates:
            continue
        order = torch.randperm(len(candidates), generator=generator)[:2].tolist()
        chosen.extend(candidates[i] for i in order)
    rest = [i for i in range(len(rows)) if i not in chosen]
    if rest and len(chosen) < PROBE_UNITS:
        order = torch.randperm(len(rest), generator=generator)[: PROBE_UNITS - len(chosen)]
        chosen.extend(rest[i] for i in order.tolist())
    return np.array(sorted(chosen[:PROBE_UNITS]), dtype=np.int64)


def _read_positions(n_nodes: int) -> list[tuple[int, int, str]]:
    """``(position, node, kind)`` of every head reading, in position order."""
    out = []
    for time in range(1, n_nodes + 1):
        out.append((covariate_position(time), time, _KIND[1]))
        out.append((treatment_position(time), time, _KIND[2]))
        out.append((censoring_position(time), time, _KIND[3]))
    return out


def _at(heads: JointHeads, position: int) -> Any:
    """Every output read at ``position``, flattened per unit."""
    size = heads.treatment.shape[0]
    return heads_flat(
        heads.q[:, position].reshape(size, -1),
        heads.treatment[:, position].reshape(size, 1),
        heads.censoring[:, position].reshape(size, 1),
    )


def heads_flat(*parts: Any) -> Any:
    """Concatenate per-unit output blocks along the last axis.

    Parameters
    ----------
    *parts : torch.Tensor
        ``(b, m)`` blocks.

    Returns
    -------
    torch.Tensor
        ``(b, sum m)`` in ``float64``.
    """
    import torch

    return torch.cat([part.double() for part in parts], dim=1)


def causality_probe(
    torch: Any,
    module: Any,
    learner: TDTransformer,
    tokens: PanelTokens,
    arms: np.ndarray,
    units: np.ndarray,
    generator: Any,
    *,
    rows: np.ndarray | None = None,
) -> None:
    """Refuse a fitted module whose head reads a later token, its mask, or another unit.

    For each head position ``s`` the probe replaces every token value after ``s`` with a draw
    from ``generator`` and flips at random every attention entry whose query or key is after
    ``s``, keeping each query's own entry, and requires the outputs at ``s`` to stay within
    ``1e-6`` of the output scale.  It runs on the observed pass and on each regimen's pass.  It
    then predicts each unit alone and in two permuted batches, each replacing the values of the
    half of the units the other keeps, and requires each unit's outputs to stay within ``1e-5``.
    A non-finite output is refused, so a ``NaN`` never reads as a pass.

    Parameters
    ----------
    torch : module
        The ``torch`` module.
    module : torch.nn.Module
        The trained module, in ``eval()`` mode.
    learner : TDTransformer
        The learner, whose standardization builds the inputs.
    tokens : PanelTokens
        The fold's training units, or the panel when ``rows`` names them.
    arms : numpy.ndarray
        ``(R, n, T)`` each regimen's arms.
    units : numpy.ndarray
        The probe units.
    generator : torch.Generator
        The fit's generator.
    rows : numpy.ndarray or None
        The fold's training units' positions in ``tokens``, when ``tokens`` is the panel;
        ``units`` and ``arms`` then index the fold.

    Raises
    ------
    ValueError
        When an output moves, or is not finite.
    """
    if units.size == 0:
        return
    probe = tokens.subset(units if rows is None else rows[units])
    types_, nodes = token_layout(probe.n_nodes)
    type_index, node_index = torch.as_tensor(types_), torch.as_tensor(nodes)
    attention = torch.as_tensor(attention_mask(probe.visible), dtype=torch.bool)
    passes = [probe.padded()] + [regimen_values(probe, arms[r][units]) for r in range(len(arms))]
    length = probe.length
    eye = torch.eye(length, dtype=torch.bool)[None]
    with torch.no_grad():
        for raw in passes:
            values = torch.as_tensor(learner._standardized(raw, probe.visible), dtype=torch.float32)
            base = module_heads(module, TokenBatch(values, type_index, node_index, attention))
            check_heads(base, probe.n, learner.spec_)
            for position, time, kind in _read_positions(probe.n_nodes):
                before = _at(base, position)
                if not bool(torch.isfinite(before).all()):
                    raise ValueError(
                        f"The joint learner's output at the {kind} token of node {time} is "
                        "not finite."
                    )
                moved_values = values.clone()
                later = moved_values[:, position + 1 :]
                moved_values[:, position + 1 :] = torch.randn(
                    later.shape, generator=generator, dtype=torch.float32
                )
                flips = torch.rand(attention.shape, generator=generator) < 0.5
                index = torch.arange(length)
                after_s = (index[None, :, None] > position) | (index[None, None, :] > position)
                moved_attention = torch.where(after_s, flips, attention) | eye
                after = _at(
                    module_heads(
                        module, TokenBatch(moved_values, type_index, node_index, moved_attention)
                    ),
                    position,
                )
                scale = max(float(before.abs().max()), 1.0)
                if (
                    not bool(torch.isfinite(after).all())
                    or float((after - before).abs().max()) > PROBE_TOLERANCE * scale
                ):
                    raise ValueError(
                        f"The joint learner's output at the {kind} token of node {time} moved "
                        "when a later token or its mask changed, so a head reads its own target. "
                        "Give the module the causal attention mask it receives "
                        "(`TDTransformerModule` uses it)."
                    )
            _row_independence(
                torch, module, values, type_index, node_index, attention, units, generator
            )


def _row_independence(
    torch: Any,
    module: Any,
    values: Any,
    type_index: Any,
    node_index: Any,
    attention: Any,
    units: np.ndarray,
    generator: Any,
) -> None:
    """Refuse a module whose output for a unit depends on the other units of its batch."""

    def flat(heads: JointHeads) -> Any:
        size = heads.treatment.shape[0]
        return heads_flat(
            heads.q.reshape(size, -1),
            heads.treatment.reshape(size, -1),
            heads.censoring.reshape(size, -1),
        )

    together = flat(module_heads(module, TokenBatch(values, type_index, node_index, attention)))
    alone = torch.cat(
        [
            flat(
                module_heads(
                    module,
                    TokenBatch(values[i : i + 1], type_index, node_index, attention[i : i + 1]),
                )
            )
            for i in range(values.shape[0])
        ]
    )
    size = values.shape[0]
    order = torch.randperm(size, generator=generator)
    others = values[order].clone()
    noise = torch.randn(others.shape, generator=generator, dtype=torch.float32)
    candidates = [(alone, torch.ones(size, dtype=torch.bool))]
    # Each unit keeps its own values at its new place in one batch and is replaced by noise in
    # the other, so every probe unit, the ones with masked tokens included, sits among the
    # replaced units of one batch whatever the permutation.
    first = torch.arange(size) < max(1, size // 2)
    for keep in (first, ~first):
        if not bool(keep.any()):
            continue
        mixed = torch.where(keep[:, None, None], others, noise)
        shuffled = flat(
            module_heads(module, TokenBatch(mixed, type_index, node_index, attention[order]))
        )
        # A unit outside ``keep`` holds its own output, so its gap is zero. Unset memory could
        # hold a NaN there, which ``argmax`` picks and no tolerance exceeds.
        permuted = together.clone()
        permuted[order[keep]] = shuffled[keep]
        marked = torch.zeros(size, dtype=torch.bool)
        marked[order[keep]] = True
        candidates.append((permuted, marked))
    if not all(bool(torch.isfinite(other[rows]).all()) for other, rows in candidates):
        raise ValueError("The module that `module=` built gives a non-finite output.")
    scale = max(float(together.abs().max()), 1.0)
    for other, rows in candidates:
        gap = ((other - together).abs().amax(dim=1)) * rows
        worst = int(torch.argmax(gap))
        if float(gap[worst]) > ROW_TOLERANCE * scale:
            raise ValueError(
                f"The module that `module=` built gives unit {int(units[worst])} a different "
                "output when the other units of its batch change, so a held-out unit's "
                "prediction would read other held-out units. Make the module act on each unit "
                "separately."
            )

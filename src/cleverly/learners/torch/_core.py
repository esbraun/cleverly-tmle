"""The training core shared by the PyTorch learners.

PyTorch is an optional dependency (``pip install cleverly[torch]``).  Nothing here imports it at
module level, so :mod:`cleverly.learners.torch` imports, documents and pickles without it; the
import happens inside :func:`require_torch`, which every ``fit`` calls first.

Three rules make a fit a function of its data and its seed.

- **One seed drives every draw.**  The weights are initialized and the mini-batches are shuffled
  from a local torch generator seeded by the learner's ``random_state``
  (:func:`generator_for`, :func:`linear_layer`), and the validation split is drawn from a numpy
  generator seeded by the same value.  No fit reads, seeds or forks torch's global generator, so
  fits on threads do not race on it and the caller's random state is left as it was.
  A ``random_state`` of ``None`` draws one integer from numpy's global generator, as
  scikit-learn's estimators do; an estimator that carries a seed gives every unset
  ``random_state`` its own (:func:`cleverly.learners._fitting.seed_unset`).
- **The thread count is fixed.**  Every fit runs with ``torch.set_num_threads`` set to
  :func:`cleverly.learners.get_thread_limit`, one by default, and the previous setting is
  restored after it (:func:`fit_threads`).  The thread count is process-wide, so the claim is:
  the same data, seed and thread count give bitwise-equal fits on one machine and one PyTorch
  build.  A different count may change the order of a reduction and with it the last bits.  With
  the limit disabled (``set_thread_limit(None)``) torch keeps its own setting and the fit is
  reproducible only on a process that keeps it.
- **Early stopping reads the training rows only.**  The validation rows are drawn from the rows
  passed to ``fit``.  A cross-fitted estimator passes a fold's training rows, so no held-out row
  enters the stopping rule.  The weights of the epoch with the lowest validation loss are kept.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..._typing import FloatArray
from .._threads import get_thread_limit

__all__ = [
    "NetworkDiagnostics",
    "TrainingRecord",
    "fit_threads",
    "generator_for",
    "linear_layer",
    "mini_batch_loss",
    "require_torch",
    "resolve_seed",
    "standardize",
    "train",
    "validation_split",
]


def require_torch(owner: str) -> Any:
    """Import PyTorch, or refuse with the install line.

    Parameters
    ----------
    owner : str
        The class name the refusal names.

    Returns
    -------
    module
        The ``torch`` module.

    Raises
    ------
    ImportError
        When PyTorch is not installed.
    """
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised by a test that hides torch
        raise ImportError(
            f"{owner} needs PyTorch. Install it with `pip install cleverly[torch]`, or install "
            "the CPU wheel first with `pip install torch --index-url "
            "https://download.pytorch.org/whl/cpu` and then `pip install cleverly[torch]`."
        ) from exc
    return torch


def resolve_seed(random_state: Any) -> int:
    """The integer seed of one fit.

    Parameters
    ----------
    random_state : int, numpy.random.RandomState, numpy.random.Generator or None
        The learner's ``random_state``.  ``None`` draws from numpy's global generator.

    Returns
    -------
    int
        A seed in ``[0, 2**31 - 1)``.
    """
    if random_state is None:
        # scikit-learn's meaning of an unset seed: a draw from numpy's global generator.
        return int(np.random.randint(0, 2**31 - 1))  # noqa: NPY002
    if isinstance(random_state, (int, np.integer)):
        return int(random_state) % (2**31 - 1)
    if isinstance(random_state, np.random.RandomState):
        return int(random_state.randint(0, 2**31 - 1))
    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(0, 2**31 - 1))
    raise TypeError(
        "random_state must be None, an integer, a numpy RandomState or a numpy Generator; "
        f"got {type(random_state).__name__}"
    )


@contextlib.contextmanager
def fit_threads(torch: Any) -> Iterator[None]:
    """Run a fit at the package's thread limit and restore torch's setting after it.

    Parameters
    ----------
    torch : module
        The ``torch`` module.

    Yields
    ------
    None
        Inside the block torch runs at :func:`cleverly.learners.get_thread_limit` threads; with
        the limit disabled (``None``) torch's own setting is left alone.
    """
    limit = get_thread_limit()
    if limit is None:
        yield
        return
    previous = torch.get_num_threads()
    torch.set_num_threads(limit)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def generator_for(torch: Any, seed: int) -> Any:
    """A CPU generator seeded with ``seed``, the only torch generator a fit reads.

    Parameters
    ----------
    torch : module
        The ``torch`` module.
    seed : int
        The fit's seed.

    Returns
    -------
    torch.Generator
        The fit's generator.
    """
    return torch.Generator().manual_seed(seed)


def linear_layer(torch: Any, fan_in: int, fan_out: int, generator: Any) -> Any:
    """A ``torch.nn.Linear`` layer initialized from ``generator``, as torch's default draws it.

    The layer is built without initialization (:func:`torch.nn.utils.skip_init`), so building it
    reads no global generator, and then drawn as ``torch.nn.Linear.reset_parameters`` draws it:
    Kaiming-uniform weights with ``a = sqrt(5)`` and a bias uniform on
    ``(-1/sqrt(fan_in), 1/sqrt(fan_in))``.

    Parameters
    ----------
    torch : module
        The ``torch`` module.
    fan_in : int
        Input width.
    fan_out : int
        Output width.
    generator : torch.Generator
        The fit's generator.

    Returns
    -------
    torch.nn.Linear
        The initialized layer, in ``float32``.
    """
    layer = torch.nn.utils.skip_init(torch.nn.Linear, fan_in, fan_out, dtype=torch.float32)
    with torch.no_grad():
        torch.nn.init.kaiming_uniform_(layer.weight, a=5**0.5, generator=generator)
        bound = 1.0 / fan_in**0.5 if fan_in > 0 else 0.0
        torch.nn.init.uniform_(layer.bias, -bound, bound, generator=generator)
    return layer


def standardize(x: FloatArray, weights: FloatArray) -> tuple[FloatArray, FloatArray]:
    """The weighted mean and SD of each column, an SD of one where a column is constant.

    Parameters
    ----------
    x : FloatArray
        ``(n, p)`` design.
    weights : FloatArray
        ``(n,)`` non-negative weights with a positive sum.

    Returns
    -------
    tuple of FloatArray
        The ``(p,)`` centre and scale.
    """
    total = float(np.sum(weights))
    centre = np.sum(x * weights[:, None], axis=0) / total
    spread = np.sqrt(np.sum(((x - centre) ** 2) * weights[:, None], axis=0) / total)
    scale = np.where(spread > 1e-12, spread, 1.0)
    return centre, scale


def validation_split(
    n: int,
    fraction: float,
    rng: np.random.Generator,
    *,
    strata: FloatArray | None = None,
    weights: FloatArray | None = None,
    minimum: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Split ``range(n)`` into training and validation positions.

    Parameters
    ----------
    n : int
        Rows passed to ``fit``.
    fraction : float
        Share held for validation.  ``0`` holds none.
    rng : numpy.random.Generator
        The fit's generator.
    strata : FloatArray or None
        Labels to stratify on (a classifier's target), or ``None``.
    weights : FloatArray or None
        Observation weights. Only rows of positive weight are held, so a validation loss always
        reads some weight and the training rows keep the rest of it; ``None`` treats every row
        as positive.
    minimum : int
        Fewest validation rows worth holding; below it nothing is held and the fit runs to
        ``max_epochs``.

    Returns
    -------
    tuple of numpy.ndarray
        Sorted training and validation positions.  The validation array is empty when nothing
        is held.
    """
    every = np.arange(n)
    positive = every if weights is None else every[np.asarray(weights) > 0]
    if fraction <= 0.0 or int(np.floor(fraction * positive.size)) < minimum:
        return every, every[:0]
    if strata is None:
        order = rng.permutation(positive)
        held = order[: int(np.floor(fraction * positive.size))]
    else:
        held_parts = []
        for label in np.unique(strata[positive]):
            members = positive[strata[positive] == label]
            count = int(np.floor(fraction * members.size))
            # A class seen once or twice stays in training, so the fit still sees every class.
            if members.size - count < 1:
                count = members.size - 1
            held_parts.append(rng.permutation(members)[:count])
        held = np.concatenate(held_parts) if held_parts else every[:0]
    mask = np.zeros(n, dtype=bool)
    mask[held] = True
    return every[~mask], every[mask]


def mini_batch_loss(losses: Any, weights: Any, mean_weight: float) -> Any:
    """The loss of one mini-batch: its weighted sum over the mean training weight and its rows.

    Every batch shares the normalizer ``mean_weight * rows``, so the batches of an epoch,
    averaged with their row counts, give the weighted mean training loss exactly, and the
    expected loss of a random batch is that mean. A batch of zero weights has loss zero.

    Parameters
    ----------
    losses : torch.Tensor
        ``(b,)`` per-row losses.
    weights : torch.Tensor
        ``(b,)`` observation weights of the batch.
    mean_weight : float
        The mean weight of the training rows, positive.

    Returns
    -------
    torch.Tensor
        The scalar batch loss.
    """
    return (losses * weights).sum() / (mean_weight * losses.numel())


@dataclass(frozen=True)
class TrainingRecord:
    """What one training run did.

    Parameters
    ----------
    n_epochs : int
        Epochs run.
    best_epoch : int
        The epoch whose weights were kept, from one.  The last epoch when nothing was held for
        validation.
    train_loss : tuple of float
        Weighted training loss after each epoch.
    validation_loss : tuple of float
        Weighted validation loss after each epoch; empty when nothing was held.
    """

    n_epochs: int
    best_epoch: int
    train_loss: tuple[float, ...]
    validation_loss: tuple[float, ...]


@dataclass(frozen=True)
class NetworkDiagnostics:
    """The training record of one outer fold's network.

    A fit whose initial hazards come from a :class:`~cleverly.learners.torch.HazardNetwork`
    keeps one per outer fold, in fold order, on
    :attr:`~cleverly.longitudinal.hazard.InitialHazards.network_diagnostics`; the nuisance
    report and :func:`cleverly.plotting.learners` read them.

    Parameters
    ----------
    fold : int
        The outer fold, from one; ``0`` is the in-sample fit of ``n_folds=1``.
    n_epochs : int
        Epochs run.
    best_epoch : int
        The epoch whose weights were kept, from one.
    train_loss : tuple of float
        Weighted training loss after each epoch, per unit.
    validation_loss : tuple of float
        Weighted validation loss after each epoch; empty when nothing was held.
    n_train : int
        Rows the network trained on, the validation rows included.
    """

    fold: int
    n_epochs: int
    best_epoch: int
    train_loss: tuple[float, ...]
    validation_loss: tuple[float, ...]
    n_train: int

    @classmethod
    def of(cls, fold: int, record: TrainingRecord, n_train: int) -> NetworkDiagnostics:
        """The diagnostics of fold ``fold`` from its :class:`TrainingRecord`.

        Parameters
        ----------
        fold : int
            The outer fold, from one, or ``0`` for an in-sample fit.
        record : TrainingRecord
            The fold network's record.
        n_train : int
            Rows the network trained on.

        Returns
        -------
        NetworkDiagnostics
            The fold's diagnostics.
        """
        return cls(
            fold,
            record.n_epochs,
            record.best_epoch,
            record.train_loss,
            record.validation_loss,
            n_train,
        )


def train(
    torch: Any,
    module: Any,
    loss: Callable[[Any, Sequence[Any]], Any],
    tensors: Sequence[Any],
    weights: Any,
    *,
    train_rows: np.ndarray,
    validation_rows: np.ndarray,
    generator: Any,
    lr: float,
    weight_decay: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
) -> TrainingRecord:
    """Fit ``module`` by AdamW with early stopping on the validation rows.

    Parameters
    ----------
    torch : module
        The ``torch`` module.
    module : torch.nn.Module
        The network, initialized.
    loss : callable
        ``loss(module, batch)`` returns the per-row losses of a batch, where ``batch`` is
        ``tensors`` indexed by the batch's rows.
    tensors : sequence of torch.Tensor
        The inputs and targets, indexed on their first axis by row.
    weights : torch.Tensor
        ``(n,)`` observation weights.
    train_rows : numpy.ndarray
        Positions trained on.
    validation_rows : numpy.ndarray
        Positions the stopping rule reads; empty for none.
    generator : torch.Generator
        Shuffles the batches.
    lr : float
        Learning rate.
    weight_decay : float
        Decoupled weight decay.
    batch_size : int
        Rows per batch.
    max_epochs : int
        Epoch cap.
    patience : int
        Epochs without a validation improvement before stopping.

    Returns
    -------
    TrainingRecord
        The epochs and losses.
    """
    optimizer = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=weight_decay)
    train_index = torch.as_tensor(train_rows, dtype=torch.long)
    validation_index = torch.as_tensor(validation_rows, dtype=torch.long)

    # One normalizer for every batch: the mean training weight times the batch's row count.
    # Each mini-batch loss is then an unbiased estimate of the weighted mean training loss, and
    # a batch whose weights are all zero contributes nothing instead of dividing by zero.
    train_weights = weights[train_index]
    if not float(train_weights.sum()) > 0.0:
        raise ValueError("the training rows carry no weight; pass weights with a positive sum")
    mean_weight = float(train_weights.sum()) / int(train_index.numel())

    def batch_loss(rows: Any) -> Any:
        batch = [tensor[rows] for tensor in tensors]
        return mini_batch_loss(loss(module, batch), weights[rows], mean_weight)

    def weighted(rows: Any) -> float:
        total = float(weights[rows].sum())
        if total <= 0.0:
            return 0.0
        batch = [tensor[rows] for tensor in tensors]
        return float((loss(module, batch) * weights[rows]).sum()) / total

    train_history: list[float] = []
    validation_history: list[float] = []
    best = float("inf")
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    stale = 0
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        module.train()
        order = train_index[torch.randperm(train_index.numel(), generator=generator)]
        for start in range(0, order.numel(), batch_size):
            rows = order[start : start + batch_size]
            if not bool((weights[rows] > 0).any()):
                continue
            optimizer.zero_grad(set_to_none=True)
            value = batch_loss(rows)
            value.backward()
            optimizer.step()
        module.eval()
        with torch.no_grad():
            train_history.append(weighted(train_index))
            if validation_index.numel() == 0:
                continue
            current = weighted(validation_index)
        validation_history.append(current)
        if current < best:
            best = current
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in module.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        module.load_state_dict(best_state)
    else:
        best_epoch = epoch
    module.eval()
    return TrainingRecord(epoch, best_epoch, tuple(train_history), tuple(validation_history))

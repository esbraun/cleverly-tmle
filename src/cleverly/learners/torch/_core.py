"""The PyTorch training core (roadmap X94 part (a)).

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
- **The thread count is the user's.**  With a thread limit set (``threads_per_fit``, or
  :func:`cleverly.learners.thread_limit`), every fit runs with ``torch.set_num_threads`` at
  that count and the previous setting is restored after it (:func:`fit_threads`).  The thread
  count is process-wide, so the claim is: the same data, seed and thread count give
  bitwise-equal fits on one machine and one PyTorch build.  A different count may change the
  order of a reduction and with it the last bits.  With no limit (the default) torch keeps its
  own setting and the fit is reproducible only on a process that keeps it.
- **Early stopping reads the training rows only.**  The validation rows are drawn from the rows
  passed to ``fit``.  A cross-fitted estimator passes a fold's training rows, so no held-out row
  enters the stopping rule.  The weights of the epoch with the lowest validation loss are kept.

The access hooks (``module=``, ``param_groups=``, ``optimizer=``, ``lr_scheduler=``,
``train_step=`` and ``train_fn=`` on a learner) take factories, because a cross-fitted estimator
fits a learner once per fold and each fold needs objects built for that fit
(:func:`live_torch_object`, :func:`check_fresh_module`).  User code that draws from torch's global
generator runs inside :func:`user_random`, which forks that generator and seeds the fork, so a
hooked fit is still a function of its data and seed and leaves the caller's state alone.  With no
hook set, :func:`train` runs plain AdamW mini-batch steps.

No estimator in the package fits a learner built on this core yet.  The Deep LTMLE joint learner
(roadmap X94 part (c)) is to be the first; until then ``tests/unit/_torch_core_learner.py`` is
the learner the tests drive it through.
"""

from __future__ import annotations

import contextlib
import copy
import pickle
import sys
import threading
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import cloudpickle
import numpy as np

from ..._typing import FloatArray
from .._threads import get_thread_limit

__all__ = [
    "ModuleSpec",
    "TrainStep",
    "TrainingData",
    "TrainingRecord",
    "check_fresh_module",
    "check_row_independence",
    "fit_threads",
    "generator_for",
    "linear_layer",
    "live_torch_object",
    "mini_batch_loss",
    "nested_learners",
    "numpy_tree",
    "register_trained",
    "require_torch",
    "resolve_seed",
    "standardize",
    "tensor_versions",
    "torch_tree",
    "train",
    "user_random",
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
        raise ImportError(f"{owner} needs PyTorch. {_INSTALL}") from exc
    return torch


_INSTALL = (
    "Install it with `pip install cleverly[torch]`, or install the CPU wheel first with "
    "`pip install torch --index-url https://download.pytorch.org/whl/cpu` and then "
    "`pip install cleverly[torch]`."
)


class PackedHooks:
    """A learner's hook values, packed into bytes while the learner is pickled.

    A hook usually builds PyTorch objects, and a factory whose ``nn.Module`` subclass is defined
    inline is stored by value with its torch base, so loading it needs PyTorch.  Packing the
    hooks into their own :mod:`cloudpickle` bytes lets the load refuse with the learner and its
    hooks named, rather than a bare ``ModuleNotFoundError`` from deep in the payload.  A deep
    copy does not pack: it returns the copied values, which ``__setstate__`` reads alike.
    A shallow copy hands this object itself to ``__setstate__``, which takes its ``values``.

    Parameters
    ----------
    owner : str
        The learner's class name, which a failed load names.
    values : dict
        The hooks that are set, by parameter name.
    """

    def __init__(self, owner: str, values: dict[str, Any]) -> None:
        self.owner = owner
        self.values = values

    def __reduce__(self) -> tuple[Any, ...]:
        return (_unpack_hooks, (self.owner, tuple(self.values), cloudpickle.dumps(self.values)))

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, Any]:
        return copy.deepcopy(self.values, memo)


def _unpack_hooks(owner: str, names: tuple[str, ...], blob: bytes) -> dict[str, Any]:
    """Load packed hook values, or refuse with the learner and its hooks named."""
    try:
        values: dict[str, Any] = pickle.loads(blob)
    except ImportError as exc:
        if (exc.name or "").split(".")[0] != "torch":
            raise
        hooks = ", ".join(f"`{name}=`" for name in names)
        verb = "builds" if len(names) == 1 else "build"
        raise ImportError(
            f"{owner} was saved with {hooks}, which {verb} PyTorch objects, so loading it needs "
            f"PyTorch. {_INSTALL}"
        ) from exc
    return values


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


#: torch's thread count is process-wide, so overlapping fits (on the threading backend) share
#: one saved value: the first to enter saves it, each applies its own count, and the last to
#: leave restores it. Restoring per fit would let one fit put back another's count mid-fit.
_TORCH_LOCK = threading.Lock()
_TORCH_OPEN = 0
_TORCH_SAVED = 0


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
    global _TORCH_OPEN, _TORCH_SAVED
    limit = get_thread_limit()
    if limit is None:
        yield
        return
    with _TORCH_LOCK:
        if _TORCH_OPEN == 0:
            _TORCH_SAVED = torch.get_num_threads()
        _TORCH_OPEN += 1
        torch.set_num_threads(limit)
    try:
        yield
    finally:
        with _TORCH_LOCK:
            _TORCH_OPEN -= 1
            if _TORCH_OPEN == 0:
                torch.set_num_threads(_TORCH_SAVED)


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
class ModuleSpec:
    """The shapes a module built by a learner's ``module=`` factory must have.

    The factory is called as ``module(spec, generator)`` and returns a new ``torch.nn.Module``
    that maps ``(b, n_inputs)`` standardized ``float32`` inputs to ``(b, n_outputs)`` outputs:
    the standardized mean for a regression, one logit for two classes, and ``K`` logits for
    ``K`` classes.

    Parameters
    ----------
    n_inputs : int
        Input columns.
    n_outputs : int
        Output columns.
    task : {"regression", "binary", "multiclass"}
        What the outputs are: the standardized mean, one logit, or one logit per class.
    """

    n_inputs: int
    n_outputs: int = 1
    task: str = "regression"


@dataclass(frozen=True)
class TrainingData:
    """What a learner's ``train_fn=`` receives, as ``train_fn(module, data, *, generator)``.

    Every row belongs to the rows passed to ``fit``; in a cross-fitted estimator those are one
    fold's training rows, so a split the function makes for itself stays inside the fold.

    Parameters
    ----------
    batch : callable
        ``batch(rows)`` returns the fit's tensors for ``rows`` (positions as a ``LongTensor``),
        in the order ``loss`` reads them.  For an ``(n, p)`` learner they are the standardized
        ``float32`` inputs and the targets indexed by row: the standardized target as a
        ``float32`` ``(b, 1)`` tensor for a regressor, the class codes 0 and 1 as a ``float32``
        ``(b, 1)`` tensor for two classes, and the class codes as a ``long`` ``(b,)`` tensor for
        more.  :class:`~cleverly.learners.torch.TDTransformer` builds its batches on demand
        from the panel's compact tokens rather than holding full-size inputs.
    weights : torch.Tensor
        ``(n,)`` ``float32`` observation weights as passed to ``fit``, not normalized.
    train_rows : torch.Tensor
        Positions of the package's seeded training split, as a ``LongTensor``.
    validation_rows : torch.Tensor
        Positions of the package's seeded validation split; empty when nothing is held.
    loss : callable
        ``loss(module, batch) -> (b,)``, the per-row loss of what the slot estimates, where
        ``batch`` is ``batch(rows)`` for the batch's rows.  The squared error for a
        regressor and the log loss for a classifier.
    batch_loss : callable
        ``batch_loss(rows)``, the weighted batch loss the package's own loop minimizes for the
        module being trained: the weighted sum of ``loss`` over the mean training weight and the
        number of rows.
    settings : Mapping
        The learner's high-level values (``lr``, ``weight_decay``, ``batch_size``,
        ``max_epochs``, ``patience``), for the function to read or ignore.
    """

    batch: Callable[[Any], Sequence[Any]]
    weights: Any
    train_rows: Any
    validation_rows: Any
    loss: Callable[[Any, Sequence[Any]], Any]
    batch_loss: Callable[[Any], Any]
    settings: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainStep:
    """What a learner's ``train_step=`` receives for one mini-batch update.

    ``closure()`` zeroes the gradients, computes the weighted batch loss, calls ``backward()``
    and returns the loss, so ``step.optimizer.step(step.closure)`` is the package's own update
    and a function can clip the gradients between ``step.closure()`` and
    ``step.optimizer.step()``.  The package still steps the scheduler at its interval.

    Parameters
    ----------
    module : torch.nn.Module
        The network being trained.
    optimizer : torch.optim.Optimizer
        The fit's optimizer.
    scheduler : object or None
        The fit's scheduler, or ``None``.
    closure : callable
        Computes the batch loss and its gradients and returns the loss.
    rows : torch.Tensor
        Positions of the batch's rows.
    epoch : int
        The epoch, from one.
    """

    module: Any
    optimizer: Any
    scheduler: Any
    closure: Callable[[], Any]
    rows: Any
    epoch: int


def live_torch_object(value: Any) -> str | None:
    """The kind of a live torch module, optimizer or scheduler, or ``None`` for anything else.

    A class is a factory and passes.  When torch has not been imported no live torch object
    can exist, so the check imports nothing.

    Parameters
    ----------
    value : object
        A hook parameter's value.

    Returns
    -------
    str or None
        ``"module"``, ``"optimizer"`` or ``"scheduler"``, or ``None``.
    """
    torch = sys.modules.get("torch")
    if torch is None or isinstance(value, type):
        return None
    if isinstance(value, torch.nn.Module):
        return "module"
    if isinstance(value, torch.optim.Optimizer):
        return "optimizer"
    schedulers = tuple(
        kind
        for kind in (
            getattr(torch.optim.lr_scheduler, "LRScheduler", None),
            getattr(torch.optim.lr_scheduler, "ReduceLROnPlateau", None),
        )
        if kind is not None
    )
    if schedulers and isinstance(value, schedulers):
        return "scheduler"
    return None


def nested_learners(learner: Any) -> list[Any]:
    """``learner`` and every learner nested in it, through parameters, libraries and steps.

    Parameters
    ----------
    learner : object
        A learner.

    Returns
    -------
    list
        The learners found, ``learner`` first.
    """
    found: list[Any] = []
    seen: set[int] = set()

    def visit(value: Any) -> None:
        if isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
            return
        if isinstance(value, type) or not hasattr(value, "get_params") or id(value) in seen:
            return
        seen.add(id(value))
        found.append(value)
        try:
            params = value.get_params(deep=False)
        except Exception:  # a learner whose parameters cannot be read has none to check
            return
        for item in params.values():
            visit(item)

    visit(learner)
    return found


@contextlib.contextmanager
def user_random(torch: Any, seed: int, *, active: bool) -> Iterator[None]:
    """Run user code with torch's global generator forked and seeded from the fit's seed.

    User code commonly draws from the global generator (``nn.Linear``'s own initialization,
    ``nn.Dropout``, ``torch.randperm`` without ``generator=``).  Inside the block that generator
    is seeded with a value derived from ``seed``, not ``seed`` itself, so it is not the stream of
    the fit's own generator; the caller's state is saved before it is moved and restored after.

    Parameters
    ----------
    torch : module
        The ``torch`` module.
    seed : int
        The fit's seed.
    active : bool
        Whether user code runs in the block.  ``False`` runs the block untouched, as the
        default fit does, so it neither reads nor moves the global generator.

    Yields
    ------
    None
        Inside the block the global generator is the seeded fork.
    """
    if not active:
        yield
        return
    derived = int(np.random.SeedSequence(seed).generate_state(1)[0])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derived)
        yield


# The tensors that a fit with a user module changed, by id, each with a weak reference that
# removes it when the tensor is freed.  Keyed by id so that membership never calls the
# elementwise ``Tensor.__eq__`` (a ``WeakSet`` compares live referents with ``==``).
_TRAINED: dict[int, Any] = {}
_TRAINED_LOCK = threading.Lock()


def _module_tensors(module: Any) -> list[tuple[str, Any]]:
    named = list(module.named_parameters(remove_duplicate=True))
    named += list(module.named_buffers(remove_duplicate=True))
    return named


def tensor_versions(module: Any) -> dict[int, tuple[Any, int]]:
    """Each parameter's and buffer's version counter, before a fit trains them.

    Parameters
    ----------
    module : torch.nn.Module
        The module about to be trained.

    Returns
    -------
    dict
        ``id(tensor)`` to the tensor and its ``_version``.
    """
    return {id(tensor): (tensor, tensor._version) for _, tensor in _module_tensors(module)}


def register_trained(versions: dict[int, tuple[Any, int]]) -> None:
    """Record every tensor whose version counter moved since :func:`tensor_versions`.

    Parameters
    ----------
    versions : dict
        What :func:`tensor_versions` returned before training.
    """
    with _TRAINED_LOCK:
        for key, (tensor, version) in versions.items():
            if tensor._version == version:
                continue

            def forget(reference: Any, key: int = key) -> None:
                with _TRAINED_LOCK:
                    if _TRAINED.get(key) is reference:
                        del _TRAINED[key]

            _TRAINED[key] = weakref.ref(tensor, forget)


def check_fresh_module(module: Any) -> None:
    """Refuse a module that holds a parameter or buffer an earlier fit trained.

    Parameters
    ----------
    module : torch.nn.Module
        What a ``module=`` factory returned.

    Raises
    ------
    ValueError
        When a tensor of ``module`` was changed by an earlier fit with a user module.
    """
    with _TRAINED_LOCK:
        for _, tensor in _module_tensors(module):
            reference = _TRAINED.get(id(tensor))
            if reference is not None and reference() is tensor:
                raise ValueError(
                    "the module that `module=` returned holds parameters or buffers that an "
                    "earlier fit trained, so this fold would start from another fold's "
                    "training. Return a new module on each call."
                )


def check_row_independence(
    torch: Any, module: Any, inputs: Any, rows: Any, generator: Any, *, tolerance: float = 1e-5
) -> None:
    """Refuse a module whose output for a row depends on the other rows of its batch.

    The rows are predicted once as one batch, once one at a time and once in a permuted order,
    in ``eval()`` mode.  Cross-fitting needs each held-out row's prediction to be a function of
    the training fold evaluated at that row alone.

    Parameters
    ----------
    torch : module
        The ``torch`` module.
    module : torch.nn.Module
        The trained module, in ``eval()`` mode.
    inputs : torch.Tensor
        The fit's inputs.
    rows : numpy.ndarray
        Training positions to draw the probe rows from.
    generator : torch.Generator
        The fit's generator, which picks up to 16 probe rows.
    tolerance : float
        Largest difference allowed, relative to the output scale (at least one).

    Raises
    ------
    ValueError
        When an output moves with the other rows of its batch, or is not finite.
    """
    positions = torch.as_tensor(rows, dtype=torch.long)
    if positions.numel() == 0:
        return
    pick = positions[torch.randperm(positions.numel(), generator=generator)[:16]]
    batch = inputs[pick]
    with torch.no_grad():
        together = module(batch).double()
        alone = torch.cat([module(batch[i : i + 1]) for i in range(batch.shape[0])]).double()
        order = torch.randperm(batch.shape[0], generator=generator)
        permuted = torch.empty_like(together)
        permuted[order] = module(batch[order]).double()
    if not (
        bool(torch.isfinite(together).all())
        and bool(torch.isfinite(alone).all())
        and bool(torch.isfinite(permuted).all())
    ):
        raise ValueError(
            "The module that `module=` built gives a non-finite output on the training rows."
        )
    scale = max(float(together.abs().max()), 1.0)
    for other in (alone, permuted):
        gap = (other - together).abs().reshape(together.shape[0], -1).amax(dim=1)
        worst = int(torch.argmax(gap))
        if float(gap[worst]) > tolerance * scale:
            raise ValueError(
                f"The module that `module=` built gives row {int(pick[worst])} a different "
                "output when the other rows of its batch change, so a held-out row's "
                "prediction would read other held-out rows. Make the module act on each row "
                "separately."
            )


def numpy_tree(value: Any) -> Any:
    """``value`` with every tensor replaced by a NumPy copy on CPU, for a picklable state.

    Parameters
    ----------
    value : object
        A ``state_dict`` or any nest of dicts, lists and tuples.

    Returns
    -------
    object
        The same nest, holding ``numpy.ndarray`` where it held tensors.
    """
    if isinstance(value, dict):
        return {key: numpy_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [numpy_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(numpy_tree(item) for item in value)
    if hasattr(value, "detach") and hasattr(value, "numpy"):
        return value.detach().cpu().numpy().copy()
    return value


def torch_tree(torch: Any, value: Any) -> Any:
    """The inverse of :func:`numpy_tree`: every array back to a tensor.

    Parameters
    ----------
    torch : module
        The ``torch`` module.
    value : object
        A nest that :func:`numpy_tree` returned.

    Returns
    -------
    object
        The same nest, holding tensors where it held arrays.
    """
    if isinstance(value, dict):
        return {key: torch_tree(torch, item) for key, item in value.items()}
    if isinstance(value, list):
        return [torch_tree(torch, item) for item in value]
    if isinstance(value, tuple):
        return tuple(torch_tree(torch, item) for item in value)
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    return value


def _identity_set(tensors: Any) -> set[int]:
    return {id(tensor) for tensor in tensors}


def _check_parameters_of(module: Any, groups: Any, owner: str) -> None:
    owned = _identity_set(module.parameters())
    given = [tensor for group in groups for tensor in group["params"]]
    if not given or not _identity_set(given) <= owned:
        raise ValueError(
            f"the optimizer {owner} does not update this module's parameters; build it from "
            "the `params` argument."
        )


def build_optimizer(
    torch: Any,
    module: Any,
    optimizer: Callable[[Any], Any] | None,
    param_groups: Callable[[Any], Any] | None,
    *,
    lr: float,
    weight_decay: float,
) -> Any:
    """The optimizer of a hooked fit: the factory's, or AdamW over the groups.

    Parameters
    ----------
    torch : module
        The ``torch`` module.
    module : torch.nn.Module
        The network.
    optimizer : callable or None
        ``optimizer(params)``; ``None`` builds AdamW at ``lr`` and ``weight_decay``.
    param_groups : callable or None
        ``param_groups(module)``, the parameter groups; ``None`` passes
        ``list(module.parameters())``.
    lr : float
        AdamW's rate when ``optimizer`` is ``None``.
    weight_decay : float
        AdamW's decay when ``optimizer`` is ``None``.

    Returns
    -------
    torch.optim.Optimizer
        The optimizer, checked to update only this module's parameters.

    Raises
    ------
    TypeError
        When ``param_groups`` returns no list of dicts with ``"params"``, or ``optimizer``
        returns no optimizer.
    ValueError
        When the groups or the optimizer hold parameters that are not the module's.
    """
    if param_groups is None:
        params: Any = list(module.parameters())
    else:
        params = list(param_groups(module))
        if not params or not all(isinstance(group, dict) and "params" in group for group in params):
            raise TypeError(
                "param_groups= must return a non-empty list of dicts, each with a 'params' entry"
            )
        params = [{**group, "params": list(group["params"])} for group in params]
        _check_parameters_of(module, params, "that `param_groups=` described")
    if optimizer is None:
        built = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    else:
        built = optimizer(params)
        if not isinstance(built, torch.optim.Optimizer):
            raise TypeError(
                "optimizer= must return a torch.optim.Optimizer built from `params`; got "
                f"{type(built).__name__}"
            )
    _check_parameters_of(module, built.param_groups, "that `optimizer=` built")
    return built


def build_scheduler(
    torch: Any, lr_scheduler: Callable[[Any], Any], optimizer: Any, interval: str
) -> tuple[Any, bool]:
    """The scheduler of a hooked fit, and whether it reads a loss.

    Parameters
    ----------
    torch : module
        The ``torch`` module.
    lr_scheduler : callable
        ``lr_scheduler(optimizer)``.
    optimizer : torch.optim.Optimizer
        The fit's optimizer.
    interval : {"epoch", "step"}
        When the package steps it.

    Returns
    -------
    tuple
        The scheduler, and ``True`` for a ``ReduceLROnPlateau``.

    Raises
    ------
    TypeError
        When the factory returns an object without ``step``.
    ValueError
        For a ``ReduceLROnPlateau`` stepped per batch.
    """
    built = lr_scheduler(optimizer)
    if not callable(getattr(built, "step", None)):
        raise TypeError(
            f"lr_scheduler= must return a scheduler with a step method; got {type(built).__name__}"
        )
    plateau = isinstance(built, torch.optim.lr_scheduler.ReduceLROnPlateau)
    if plateau and interval == "step":
        raise ValueError(
            "a ReduceLROnPlateau scheduler reads the epoch's loss, so it cannot be stepped per "
            "batch; use lr_scheduler_interval='epoch'"
        )
    return built, plateau


def train(
    torch: Any,
    module: Any,
    loss: Callable[[Any, Sequence[Any]], Any],
    batch: Callable[[Any], Sequence[Any]],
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
    optimizer: Callable[[Any], Any] | None = None,
    param_groups: Callable[[Any], Any] | None = None,
    lr_scheduler: Callable[[Any], Any] | None = None,
    lr_scheduler_interval: str = "epoch",
    train_step: Callable[[TrainStep], Any] | None = None,
    restore_changed: bool = False,
    optimizer_state: list[Any] | None = None,
    eval_rows: int | None = None,
) -> TrainingRecord:
    """Fit ``module`` by AdamW, or the optimizer a hook builds, with early stopping.

    With no hook set each epoch shuffles the training rows with ``randperm(generator=)`` and
    each mini-batch runs ``zero_grad(set_to_none=True)``, ``backward`` and an ``AdamW`` step.

    Parameters
    ----------
    torch : module
        The ``torch`` module.
    module : torch.nn.Module
        The network, initialized.
    loss : callable
        ``loss(module, batch)`` returns the per-row losses of a batch, where ``batch`` is
        ``batch(rows)`` for the batch's rows.
    batch : callable
        ``batch(rows)`` returns the inputs and targets of ``rows``, in the order ``loss``
        reads them.
    weights : torch.Tensor
        ``(n,)`` observation weights.
    train_rows : numpy.ndarray
        Positions trained on.
    validation_rows : numpy.ndarray
        Positions the stopping rule reads; empty for none.
    generator : torch.Generator
        Shuffles the batches.
    lr : float
        Learning rate of the package's AdamW.
    weight_decay : float
        Decoupled weight decay of the package's AdamW.
    batch_size : int
        Rows per batch.
    max_epochs : int
        Epoch cap.
    patience : int
        Epochs without a validation improvement before stopping.
    optimizer : callable or None
        ``optimizer(params)`` builds the optimizer in place of AdamW.
    param_groups : callable or None
        ``param_groups(module)`` builds the optimizer's parameter groups.
    lr_scheduler : callable or None
        ``lr_scheduler(optimizer)`` builds a scheduler.  A ``ReduceLROnPlateau`` is stepped
        with the validation loss, or the training loss when nothing is held.
    lr_scheduler_interval : {"epoch", "step"}
        Step the scheduler after each epoch or after each mini-batch update.
    train_step : callable or None
        ``train_step(step)`` replaces one mini-batch update (:class:`TrainStep`).
    restore_changed : bool
        Restore the best weights only into tensors whose values moved, so that a frozen tensor
        a user module shares is not written to.  The default network restores them all.
    optimizer_state : list or None
        When given, receives the optimizer's ``state_dict`` (as NumPy) at the kept epoch.
    eval_rows : int or None
        Rows per no-grad pass of each epoch's training and validation loss; the per-row losses
        are joined before the one weighted sum, so the value does not depend on it.  ``None``
        evaluates all rows in one pass.

    Returns
    -------
    TrainingRecord
        The epochs and losses.
    """
    if optimizer is None and param_groups is None:
        built = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        built = build_optimizer(
            torch, module, optimizer, param_groups, lr=lr, weight_decay=weight_decay
        )
    scheduler: Any
    scheduler, plateau = (
        (None, False)
        if lr_scheduler is None
        else build_scheduler(torch, lr_scheduler, built, lr_scheduler_interval)
    )
    per_step = scheduler is not None and lr_scheduler_interval == "step"
    per_epoch = scheduler is not None and lr_scheduler_interval == "epoch"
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
        return mini_batch_loss(loss(module, batch(rows)), weights[rows], mean_weight)

    def weighted(rows: Any) -> float:
        total = float(weights[rows].sum())
        if total <= 0.0:
            return 0.0
        size = int(rows.numel())
        if eval_rows is None or size <= eval_rows:
            losses = loss(module, batch(rows))
        else:
            losses = torch.cat(
                [
                    loss(module, batch(rows[start : start + eval_rows]))
                    for start in range(0, size, eval_rows)
                ]
            )
        return float((losses * weights[rows]).sum()) / total

    def closure_for(rows: Any) -> Callable[[], Any]:
        def closure() -> Any:
            built.zero_grad(set_to_none=True)
            value = batch_loss(rows)
            value.backward()
            return value

        return closure

    def step_scheduler(value: float) -> None:
        if plateau:
            scheduler.step(value)
        else:
            scheduler.step()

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
            if train_step is None:
                built.zero_grad(set_to_none=True)
                value = batch_loss(rows)
                value.backward()
                built.step()
            else:
                train_step(TrainStep(module, built, scheduler, closure_for(rows), rows, epoch))
            if per_step:
                scheduler.step()
        module.eval()
        with torch.no_grad():
            train_history.append(weighted(train_index))
            if validation_index.numel() == 0:
                if per_epoch:
                    step_scheduler(train_history[-1])
                continue
            current = weighted(validation_index)
        validation_history.append(current)
        if per_epoch:
            step_scheduler(current)
        if current < best:
            best = current
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in module.state_dict().items()}
            if optimizer_state is not None:
                optimizer_state[:] = [numpy_tree(built.state_dict())]
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        if restore_changed:
            current_state = module.state_dict()
            with torch.no_grad():
                for key, kept in best_state.items():
                    if not torch.equal(current_state[key], kept):
                        current_state[key].copy_(kept)
        else:
            module.load_state_dict(best_state)
    else:
        best_epoch = epoch
        if optimizer_state is not None:
            optimizer_state[:] = [numpy_tree(built.state_dict())]
    module.eval()
    return TrainingRecord(epoch, best_epoch, tuple(train_history), tuple(validation_history))

"""A frozen copy of the PyTorch perceptron fit as it shipped before the access hooks.

``test_torch_hooks.py`` fits the shipped learners with no hook set and requires weights
``np.array_equal`` to the ones this copy produces, so a change to the default loop (another torch
call, another order of calls, another optimizer) fails even when it would agree to rounding.
:func:`reference_train` is the loop body of ``cleverly.learners.torch._core.train`` at commit
3e31e7524, unchanged; :func:`reference_fit` is ``_MLPBase._fit_network`` of the same commit with
the learner's attributes passed as arguments.  The helpers it imports (``linear_layer``,
``standardize``, ``validation_split``, ``mini_batch_loss`` and the seeding) are unchanged by the
hooks, and the hook tests read them from the package.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from cleverly.learners.torch._core import (
    TrainingRecord,
    fit_threads,
    generator_for,
    linear_layer,
    mini_batch_loss,
    resolve_seed,
    standardize,
    validation_split,
)


def reference_train(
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
    """The shipped loop, verbatim."""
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


def reference_fit(
    torch: Any,
    matrix: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    *,
    outputs: int,
    loss_kind: str,
    strata: np.ndarray | None,
    hidden: tuple[int, ...] = (64, 64),
    activation: str = "silu",
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 128,
    max_epochs: int = 500,
    patience: int = 40,
    validation_fraction: float = 0.2,
    random_state: Any = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The weights and biases the shipped ``_fit_network`` stored, as ``coefs_, intercepts_``."""
    seed = resolve_seed(random_state)
    rng = np.random.default_rng(seed)
    centre, scale = standardize(matrix, weights)
    scaled = (matrix - centre) / scale
    train_rows, validation_rows = validation_split(
        matrix.shape[0], float(validation_fraction), rng, strata=strata, weights=weights
    )
    with fit_threads(torch):
        generator = generator_for(torch, seed)
        dims = (matrix.shape[1], *hidden, outputs)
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
                return torch.nn.functional.cross_entropy(net(batch[0]), batch[1], reduction="none")

        reference_train(
            torch,
            module,
            loss,
            (inputs, labels),
            torch.as_tensor(weights, dtype=torch.float32),
            train_rows=train_rows,
            validation_rows=validation_rows,
            generator=generator,
            lr=float(lr),
            weight_decay=float(weight_decay),
            batch_size=int(batch_size),
            max_epochs=int(max_epochs),
            patience=int(patience),
        )
        linear = [block for block in module if isinstance(block, torch.nn.Linear)]
        coefs = [block.weight.detach().numpy().astype(float).T.copy() for block in linear]
        intercepts = [block.bias.detach().numpy().astype(float).copy() for block in linear]
    return coefs, intercepts

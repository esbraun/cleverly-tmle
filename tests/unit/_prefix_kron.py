"""The pre-node stage's fluctuation on the kron design, as main solved it (X141 part 3).

:func:`solve_kron` takes :func:`cleverly.fluctuation._stacked.solve_stacked`'s arguments and
solves them as ``target_prefix`` did before the stacked solver: the indicator design
``kron(I_r, 1_n)`` through :func:`~cleverly.fluctuation.iterative.solve_fluctuation`. The stacked
solver's tests compare against it, and the C1 run patches ``_prefix.solve_stacked`` with it to fit
each replicate the old way. It stays out of ``src/``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from cleverly.fluctuation.iterative import Fluctuation, InitialFit, solve_fluctuation
from cleverly.fluctuation.submodel import Submodel
from cleverly.utils.bounds import OutcomeFloor

__all__ = ["solve_kron"]

_ARM = 0.0


def solve_kron(
    outcome: np.ndarray,
    initial: np.ndarray,
    loss: np.ndarray,
    observed: np.ndarray,
    names: Sequence[str],
    **options: Any,
) -> Fluctuation:
    """``solve_stacked``'s problem on the kron design, through ``solve_fluctuation``."""
    options.setdefault("floor", OutcomeFloor.fixed(0.9995))
    r, n = np.shape(outcome)
    stacked_outcome = np.asarray(outcome, dtype=float).reshape(-1).copy()
    stacked_initial = np.asarray(initial, dtype=float).reshape(-1).copy()
    design = np.kron(np.eye(r), np.ones((n, 1))).astype(np.float64)
    return solve_fluctuation(
        stacked_outcome,
        InitialFit(stacked_initial, {_ARM: stacked_initial}),
        Submodel(design, {_ARM: design}, tuple(names), "sequential"),
        np.tile(loss, r),
        np.tile(observed, r),
        **options,
    )

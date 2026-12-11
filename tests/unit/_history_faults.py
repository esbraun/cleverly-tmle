"""Inject one fault into every builder of a panel's covariate history.

The library builds ``[W, L_1, ..., L_t]`` three ways, bit for bit alike:
:meth:`~cleverly.longitudinal.data.LongitudinalData.covariate_history` holds the whole
matrix, :meth:`~cleverly.longitudinal.data.LongitudinalData.covariate_rows` builds it for the
rows a cross-fit asks for, and
:meth:`~cleverly.longitudinal.data.LongitudinalData.history_rows` builds the mechanism design,
whose leading columns are that history.  A mutation control that changes the history must
change all three, or a fit that reads one of the row builders never sees the fault.
:func:`patch_history` applies one transform to each, and gives the row sources that stand
for them (``HistoryRows``, ``CovariateHistoryRows``) the width the transform leaves.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from cleverly.longitudinal.data import CovariateHistoryRows, HistoryRows, LongitudinalData

#: ``transform(data, time, history, index)``: the faulty history at the rows ``index``
#: (``None`` for every row), from the true one at those rows.
Transform = Callable[[LongitudinalData, int, np.ndarray, Any], np.ndarray]


def _covariate_width(data: LongitudinalData, time: int) -> int:
    """The leading covariate columns of :meth:`LongitudinalData.history_rows` at ``time``."""
    blocks = (data.baseline, *data.time_varying[:time])
    return sum(block.shape[1] for block in blocks)


def patch_history(monkeypatch: pytest.MonkeyPatch, transform: Transform) -> None:
    """Apply ``transform`` to the covariate history wherever the library builds it."""
    whole = LongitudinalData.covariate_history
    rows = LongitudinalData.covariate_rows
    design_rows = LongitudinalData.history_rows

    def covariate_history(self: LongitudinalData, time: int) -> Any:
        return transform(self, time, whole(self, time), None)

    def covariate_rows(self: LongitudinalData, time: int, index: Any = None, **kwargs: Any) -> Any:
        return transform(self, time, rows(self, time, index, **kwargs), index)

    def history_rows(self: LongitudinalData, time: int, index: Any = None, **kwargs: Any) -> Any:
        design = design_rows(self, time, index, **kwargs)
        if self.markov_order is not None:
            # A windowed design reads window_covariates, not the history (as it always has).
            return design
        width = _covariate_width(self, time)
        history = transform(self, time, design[:, :width], index)
        return np.column_stack([history, design[:, width:]])

    def shape(self: Any) -> tuple[int, int]:
        return (self.data.n, self.rows(np.zeros(1, dtype=np.intp)).shape[1])

    monkeypatch.setattr(LongitudinalData, "covariate_history", covariate_history)
    monkeypatch.setattr(LongitudinalData, "covariate_rows", covariate_rows)
    monkeypatch.setattr(LongitudinalData, "history_rows", history_rows)
    monkeypatch.setattr(HistoryRows, "shape", property(shape))
    monkeypatch.setattr(CovariateHistoryRows, "shape", property(shape))


def without_the_earlier_outcome(
    data: LongitudinalData, time: int, history: np.ndarray, index: Any
) -> np.ndarray:
    """M3: the history drops the columns that hold ``Y_s``."""
    if not data.is_repeated:
        return history
    names = data.history_names(time)
    keep = [column for column, name in enumerate(names) if name not in data.repeated_names]
    return history[:, keep]


def with_the_current_outcome(
    data: LongitudinalData, time: int, history: np.ndarray, index: Any
) -> np.ndarray:
    """M8: the history at node ``t`` holds ``Y_t``, which leaks it into its own regression."""
    if not data.is_repeated:
        return history
    current = data.repeated[:, time - 1] if index is None else data.repeated[index, time - 1]
    return np.column_stack([history, np.nan_to_num(current, nan=0.0)])

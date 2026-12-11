"""The structural nested mean fit holds one node's history at a time (X137 part 3, T7).

Each cross-fit builds the history :math:`H_t` for the rows it asks for
(:class:`~cleverly.longitudinal.data.HistoryRows`).  A matrix built for node ``t`` must be
dead once node ``t + 1``'s are built, so the fit never holds two nodes' histories at once.
"""

from __future__ import annotations

import gc
import weakref
from typing import Any

import numpy as np
import pytest

from cleverly.learners import GLM
from cleverly.longitudinal import LongitudinalData, StructuralNestedMean

from .. import discrete_law_structural as laws


def _fit(law: laws.Law) -> None:
    StructuralNestedMean(
        None,
        outcome_learner=GLM(family="gaussian"),
        treatment_learner=GLM(),
        n_folds=5,
        random_state=0,
        simultaneous=False,
    ).fit(
        laws.frame(law),
        outcome="Y",
        treatment=law.treatments,
        baseline=law.baseline,
        time_varying=law.time_varying,
        weights="p",
        family="gaussian",
        continuous_treatment=list(law.doses),
    )


def test_an_earlier_nodes_history_is_dead_when_the_next_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    law = laws.LAWS["S3"]()
    built: list[tuple[int, weakref.ref[np.ndarray]]] = []
    alive_at: list[tuple[int, list[int]]] = []
    original = LongitudinalData.history_rows

    def recorded(self: LongitudinalData, time: int, *args: Any, **kwargs: Any) -> np.ndarray:
        gc.collect()
        alive_at.append((time, sorted({t for t, ref in built if t < time and ref() is not None})))
        rows = original(self, time, *args, **kwargs)
        built.append((time, weakref.ref(rows)))
        return rows

    monkeypatch.setattr(LongitudinalData, "history_rows", recorded)
    _fit(law)
    times = {time for time, _ in alive_at}
    assert len(times) >= 2, "the witness must build histories at two nodes or more"
    assert all(not earlier for _, earlier in alive_at), alive_at

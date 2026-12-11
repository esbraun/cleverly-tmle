"""``LongitudinalData.from_node``: the sub-panel a blip projection fits each node on (X99 B15).

Every field of the container has a rule; the per-node fields start at the node; the history up
to the node becomes the baseline, encoded as :meth:`LongitudinalData.full_history_design`
encodes it, unwindowed under ``markov_order``; and declared mechanisms are renumbered.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly.datasets import make_longitudinal, make_longitudinal_survival
from cleverly.exceptions import DataError
from cleverly.longitudinal import LongitudinalData, Repeated
from cleverly.longitudinal.data import (
    _FROM_NODE_FIELDS,
    _FROM_NODE_HISTORY,
    _FROM_NODE_KEPT,
    _ROW_FIELDS,
    _SHARED_FIELDS,
)

from .. import discrete_law_blip as laws

COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W1", "W2"],
    "time_varying": [[], ["L2"]],
}


def _panel(**options: Any) -> LongitudinalData:
    frame, _ = make_longitudinal(n=120, seed=1, censoring=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LongitudinalData.from_frame(frame, **COLUMNS, **options)


def test_every_field_has_a_sub_panel_rule() -> None:
    """The sliced, rebuilt and kept fields partition the container, so a new field fails."""
    names = {field.name for field in dataclasses.fields(LongitudinalData)}
    rules = [set(_FROM_NODE_FIELDS), set(_FROM_NODE_HISTORY), set(_FROM_NODE_KEPT)]
    assert set.union(*rules) == names
    assert sum(len(rule) for rule in rules) == len(names), "a field has two rules"
    assert set(_ROW_FIELDS) | set(_SHARED_FIELDS) == names


def _survival_panel() -> LongitudinalData:
    """A censored survival panel: ``event``, ``event_names`` and ``censoring_names`` are filled."""
    frame, _ = make_longitudinal_survival(n=200, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LongitudinalData.from_frame(
            frame,
            outcome=["Y1", "Y2"],
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        )


def _repeated_panel() -> LongitudinalData:
    """A repeated outcome: ``repeated`` and ``repeated_names`` are filled."""
    frame, _ = make_longitudinal(n=120, seed=1, censoring=False)
    frame = frame.assign(Y1=frame["L2"], Y2=frame["Y"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LongitudinalData.from_frame(frame, **{**COLUMNS, "outcome": Repeated(["Y1", "Y2"])})


@pytest.mark.parametrize(
    "panel", [_panel, _survival_panel, _repeated_panel], ids=["end", "survival", "repeated"]
)
def test_every_per_node_field_is_sliced(panel: Any) -> None:
    """A field whose value runs over the nodes, and has no rule here, would be stale."""
    data = panel()
    sub, _ = data.from_node(2)
    for field in dataclasses.fields(LongitudinalData):
        value = getattr(data, field.name)
        per_node = (isinstance(value, tuple) and len(value) == data.n_times) or (
            isinstance(value, np.ndarray) and value.ndim == 2 and value.shape[1] == data.n_times
        )
        if field.name in _FROM_NODE_HISTORY or not per_node:
            continue
        assert field.name in _FROM_NODE_FIELDS, field.name
        kept = getattr(sub, field.name)
        assert len(kept) == data.n_times - 1 or kept.shape[1] == data.n_times - 1, field.name


def test_the_history_becomes_the_baseline() -> None:
    data = _panel()
    sub, _ = data.from_node(2)
    assert sub.n_times == 1
    assert sub.treatment_names == ("A2",)
    assert sub.baseline_names == data.full_history_names(2)
    np.testing.assert_array_equal(sub.baseline, data.full_history_design(2))
    assert sub.baseline_names == ("W1", "W2", "L2", "A1")
    np.testing.assert_array_equal(sub.treatment[:, 0], data.treatment[:, 1])


def test_node_one_keeps_the_panel() -> None:
    data = _panel()
    sub, rows = data.from_node(1)
    assert rows.all()
    assert sub.treatment_names == data.treatment_names
    np.testing.assert_array_equal(sub.baseline, data.baseline)


@pytest.mark.parametrize("time", [0, 3])
def test_a_node_outside_the_panel_is_refused(time: int) -> None:
    with pytest.raises(DataError):
        _panel().from_node(time)


def test_declared_mechanisms_are_renumbered() -> None:
    frame, _ = make_longitudinal(n=120, seed=1, censoring=False)
    probabilities = np.full((len(frame), 2), 0.5)
    probabilities[:, 1] = np.linspace(0.2, 0.8, len(frame))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = LongitudinalData.from_frame(frame, **COLUMNS, treatment_probabilities=probabilities)
    sub, _ = data.from_node(2)
    assert data.known_mechanisms is not None and sub.known_mechanisms is not None
    assert len(sub.known_mechanisms.treatment) == 1
    np.testing.assert_array_equal(
        sub.known_mechanisms.treatment[0], data.known_mechanisms.treatment[1]
    )


def test_a_repeated_outcome_before_the_node_is_history() -> None:
    frame, _ = make_longitudinal(n=120, seed=1, censoring=False)
    frame = frame.assign(Y1=frame["L2"], Y2=frame["Y"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = LongitudinalData.from_frame(
            frame,
            outcome=Repeated(["Y1", "Y2"]),
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
        )
    sub, _ = data.from_node(2)
    assert "Y1" in sub.baseline_names
    assert sub.repeated_names == ("Y2",)


def test_a_unit_with_an_event_before_the_node_is_out() -> None:
    frame, _ = make_longitudinal_survival(n=300, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = LongitudinalData.from_frame(
            frame,
            outcome=["Y1", "Y2"],
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        )
    sub, rows = data.from_node(2)
    expected = data.uncensored_through(1) & data.event_free_through(1)
    np.testing.assert_array_equal(rows, expected)
    assert sub.n == int(expected.sum())
    assert (~expected).any(), "the witness needs a unit out of the sub-panel"


def _mk4(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """A sample of the plan's Mk4 shape: four nodes, a covariate before each."""
    rng = np.random.default_rng(seed)
    w = rng.binomial(1, 0.5, n).astype(float)
    columns: dict[str, np.ndarray] = {"W": w}
    previous = np.zeros(n)
    for s in range(1, 5):
        columns[f"L{s}"] = rng.binomial(1, 0.5, n).astype(float)
        columns[f"A{s}"] = rng.binomial(1, 0.3 + 0.4 * columns[f"L{s}"] * (1 - previous)).astype(
            float
        )
        previous = columns[f"A{s}"]
    columns["Y"] = rng.binomial(1, 0.5, n).astype(float)
    return pd.DataFrame(columns)


def test_under_markov_order_the_sub_panel_keeps_the_whole_history() -> None:
    frame = _mk4()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = LongitudinalData.from_frame(
            frame,
            outcome="Y",
            treatment=["A1", "A2", "A3", "A4"],
            baseline=["W"],
            time_varying=[["L1"], ["L2"], ["L3"], ["L4"]],
        ).with_markov_order(1)
    sub, _ = data.from_node(4)
    assert sub.baseline_names == data.full_history_names(4)
    np.testing.assert_array_equal(sub.baseline, data.full_history_design(4))
    # The order-1 window at node 4 is W, L3, L4, A2, A3; the sub-panel adds L1, L2 and A1.
    windowed = data.history_design(4)
    names = list(sub.baseline_names)
    kept = [names.index(name) for name in ("W", "L3", "L4", "A2", "A3")]
    np.testing.assert_array_equal(windowed, sub.baseline[:, kept])
    assert set(names) - {"W", "L3", "L4", "A2", "A3"} == {"L1", "L2", "A1"}


def test_an_eliminated_fit_keeps_the_declared_censoring() -> None:
    """On El the sub-panel keeps ``retained``, the declared ``C`` before the eliminated cause."""
    law = laws.law_el()
    columns = laws.fit_columns(law)
    eliminate = columns.pop("eliminate")
    frame = laws.frame(law)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = LongitudinalData.from_frame(frame, weights="p", **columns).eliminating(eliminate)
    assert data.retained is not None
    declared = frame["C1"].to_numpy() == 1.0
    np.testing.assert_array_equal(data.retained[:, 0], declared)
    # The witness: a unit whose second cause fell at node 1 passed C1 and is not uncensored.
    assert (data.retained[:, 0] & ~data.uncensored[:, 0]).any()
    sub, rows = data.from_node(2)
    assert sub.retained is not None
    np.testing.assert_array_equal(sub.retained, data.retained[rows, 1:])


def _weighted_censored_panel(markov_order: int | None) -> LongitudinalData:
    """Four nodes, weights, and censoring after node 2 (``nan`` arms and covariates after it)."""
    frame = _mk4(n=400, seed=3)
    rng = np.random.default_rng(3)
    stayed = rng.random(len(frame)) < 0.7
    frame = frame.assign(
        p=rng.uniform(0.5, 2.0, len(frame)),
        C1=1.0,
        C2=stayed.astype(float),
        C3=np.where(stayed, 1.0, np.nan),
        C4=np.where(stayed, 1.0, np.nan),
    )
    frame.loc[~stayed, ["L3", "A3", "L4", "A4", "Y"]] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = LongitudinalData.from_frame(
            frame,
            outcome="Y",
            treatment=["A1", "A2", "A3", "A4"],
            baseline=["W"],
            time_varying=[["L1"], ["L2"], ["L3"], ["L4"]],
            censoring=["C1", "C2", "C3", "C4"],
            weights="p",
        )
    return data if markov_order is None else data.with_markov_order(markov_order)


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return (
            isinstance(left, np.ndarray)
            and isinstance(right, np.ndarray)
            and left.shape == right.shape
            and left.dtype == right.dtype
            and np.array_equal(left, right, equal_nan=left.dtype.kind == "f")
        )
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(map(_same, left, right))
    return bool(left == right)


@pytest.mark.parametrize("markov_order", [None, 1])
def test_the_sub_panel_is_the_subset_with_its_history_as_baseline(
    markov_order: int | None,
) -> None:
    """Filled from the parent's rows, ``H_t`` and every field equal the subset's (X137 part 3).

    The baseline is the subset's unwindowed history design, the later covariate blocks are the
    subset's, and every field :meth:`LongitudinalData.subset` decides -- the renormalised
    weights, ``markov_order`` and the rest -- is the subset's own.
    """
    data = _weighted_censored_panel(markov_order)
    sub, rows = data.from_node(3)
    reference = data.subset(rows)
    assert (~rows).any(), "the witness needs a unit out of the sub-panel"
    assert not np.allclose(data.weights[rows], reference.weights), "renormalisation shows"
    baseline = reference.full_history_design(3)
    assert sub.baseline.tobytes() == np.ascontiguousarray(baseline).tobytes()
    assert sub.baseline.shape == baseline.shape
    assert sub.baseline_names == reference.full_history_names(3)
    assert all(map(_same, sub.time_varying[1:], reference.time_varying[3:]))
    assert sub.time_varying_names[1:] == reference.time_varying_names[3:]
    assert sub.markov_order == markov_order
    for name in _FROM_NODE_KEPT:
        assert _same(getattr(sub, name), getattr(reference, name)), name

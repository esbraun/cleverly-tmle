"""History designs filled for the rows asked for (X137 part 3, X165-F11).

:meth:`LongitudinalData.history_rows` and :meth:`LongitudinalData.covariate_rows` build
``history_design(t)[index]`` and ``covariate_history(t)[index]`` without the ``n``-row matrix
indexing would hold first; they must equal it bit for bit.  The panel here is built so a wrong
chunking shows: ``n`` is a multiple of neither the 1,024-row fill chunk nor the 8,192-row
finiteness scan, and the only non-finite covariates (NaN and inf at censored rows) sit after
row 9,000, so a scan or fill that stops after its first chunk leaves them in the design.  A
mixed node, a three-level node and a dose node with an atom give every arm encoder a block.

The finite-block flags a fill reads are memoised for one fit only (``fit_cache``): outside a
fit a block written in place is filled on the next call.  The outcome regression of a plan
without a policy node reads the covariate history as a row source, and a plan with a policy
node anywhere keeps :func:`~cleverly.longitudinal.sequential.outcome_design`, whose later
nodes carry the policy node's arm block.  A lone covariate block with nothing to fill is the
history itself, as a read-only view.
"""

from __future__ import annotations

import dataclasses
import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly.datasets import make_longitudinal
from cleverly.interventions import Stochastic
from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE, DynamicRegimen, LongitudinalData, sequential
from cleverly.longitudinal import data as data_module
from cleverly.longitudinal._fit_cache import fit_cache

N = 20_001
CENSORED_AFTER = 9_000


@cache
def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    w = rng.standard_normal((N, 2))
    stayed = np.where(np.arange(N) > CENSORED_AFTER, (rng.random(N) < 0.7).astype(float), 1.0)
    alive = stayed == 1.0
    l3 = np.where(alive[:, None], rng.standard_normal((N, 2)), np.nan)
    l3[~alive & (np.arange(N) % 2 == 0), 1] = np.inf
    return pd.DataFrame(
        {
            "W1": w[:, 0],
            "W2": w[:, 1],
            "F1": rng.integers(0, 2, N).astype(float),
            "D1": rng.choice([0.0, 1.0, 2.0], N),
            "L1": rng.standard_normal(N),
            "C1": np.ones(N),
            "L2a": rng.standard_normal(N),
            "L2b": rng.standard_normal(N),
            "A2": rng.integers(0, 3, N).astype(float),
            "C2": stayed,
            "L3a": l3[:, 0],
            "L3b": l3[:, 1],
            "D3": np.where(alive, rng.choice([0.0, 0.5, 1.5], N), np.nan),
            "C3": np.where(alive, 1.0, np.nan),
            "Y": np.where(alive, rng.standard_normal(N), np.nan),
        }
    )


def _panel(markov_order: int | None = None) -> LongitudinalData:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = LongitudinalData.from_frame(
            _frame(),
            outcome="Y",
            treatment=[["F1", "D1"], "A2", "D3"],
            baseline=["W1", "W2"],
            time_varying=[["L1"], ["L2a", "L2b"], ["L3a", "L3b"]],
            censoring=["C1", "C2", "C3"],
            continuous_treatment=["D1", "D3"],
            dose_atoms={"D3": [0.0]},
        )
    return data if markov_order is None else data.with_markov_order(markov_order)


@cache
def _panels() -> dict[int | None, LongitudinalData]:
    return {None: _panel(), 1: _panel(1)}


def _indices() -> dict[str, np.ndarray | None]:
    rng = np.random.default_rng(9)
    return {
        "all": None,
        "sorted": np.sort(rng.choice(N, 12_345, replace=False)),
        "unsorted": rng.permutation(N)[:15_000],
    }


def test_the_panel_is_a_witness() -> None:
    """Non-finite entries sit only after the first scan chunk, in one block, of every kind."""
    data = _panels()[None]
    assert data.node_kinds == ("mixed", "categorical", "continuous")
    assert N % data_module._HISTORY_CHUNK and N % data_module._FILL_ROWS
    block = data.time_varying[2]
    bad = ~np.isfinite(block).all(axis=1)
    assert np.isnan(block).any() and np.isinf(block).any()
    assert bad.any() and not bad[: data_module._HISTORY_CHUNK].any()
    assert data._finite_covariates() == (True, True, True, False)
    # Node 1's covariate is outside node 3's order-1 window, so dropping the window shows.
    assert data.time_varying[0].shape[1] == 1
    for name, index in _indices().items():
        if index is not None:
            assert bad[index].any(), name
            assert bad[index[index >= data_module._HISTORY_CHUNK]].any(), name


def _stacked_design(
    data: LongitudinalData, time: int, plan: np.ndarray | None, include_current: bool
) -> np.ndarray:
    """The history design stacked whole, as main built it: an independent reference.

    The covariate window is stacked and cleaned with ``nan_to_num``, without the row fill or
    the finite flags; the arm blocks are encoded for every row and indexed afterwards.
    """
    start = 1 if data.markov_order is None else data.window_start(time)
    covariates = np.nan_to_num(
        np.hstack([data.baseline, *data.time_varying[start - 1 : time]]),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    arms = list(data._arm_blocks(time, include_current=include_current, treatment=plan))
    return np.hstack([covariates, *arms])


@pytest.mark.parametrize("markov_order", [None, 1])
@pytest.mark.parametrize("time", [1, 2, 3])
@pytest.mark.parametrize("include_current", [False, True])
@pytest.mark.parametrize("planned", [False, True])
def test_history_rows_equal_the_indexed_design(
    markov_order: int | None, time: int, include_current: bool, planned: bool
) -> None:
    data = _panels()[markov_order]
    plan = np.column_stack([np.ones(N), np.full(N, 2.0), np.full(N, 0.5)]) if planned else None
    full = _stacked_design(data, time, plan, include_current)
    assert np.isfinite(full).all()
    assert full.shape[1] == data.history_width(time, include_current=include_current)
    design = data.history_design(time, treatment=plan, include_current=include_current)
    assert design.tobytes() == np.ascontiguousarray(full).tobytes()
    for name, index in _indices().items():
        rows = data.history_rows(time, index, include_current=include_current, treatment=plan)
        expected = full if index is None else full[index]
        assert rows.shape == expected.shape, name
        assert rows.tobytes() == np.ascontiguousarray(expected).tobytes(), name
        assert _layout(rows) == _layout(expected), name


def _layout(matrix: np.ndarray) -> tuple[bool, bool]:
    """A matrix's memory order: a learner's sums over a row run in that order, so the same
    values in another layout predict an ulp apart (the canonical LTMLE slices showed it)."""
    return bool(matrix.flags.c_contiguous), bool(matrix.flags.f_contiguous)


@pytest.mark.parametrize("time", [1, 2, 3])
def test_covariate_rows_equal_the_indexed_history(time: int) -> None:
    data = _panels()[None]
    full = np.nan_to_num(
        np.hstack([data.baseline, *data.time_varying[:time]]), nan=0.0, posinf=0.0, neginf=0.0
    )
    assert full.tobytes() == np.ascontiguousarray(data.covariate_history(time)).tobytes()
    for name, index in _indices().items():
        rows = data.covariate_rows(time, index)
        expected = full if index is None else full[index]
        assert rows.shape == expected.shape, name
        assert rows.tobytes() == np.ascontiguousarray(expected).tobytes(), name
        assert _layout(rows) == _layout(expected), name


def test_a_width_that_disagrees_with_the_blocks_raises() -> None:
    data = _panels()[None]
    blocks = (data.baseline, *data.time_varying)
    width = sum(block.shape[1] for block in blocks)
    with pytest.raises(RuntimeError, match="columns"):
        data._fill_rows(np.empty((N, width + 1)), blocks, (True,) * len(blocks), (), None)


# ------------------------------------------------------------------- the one-fit memo


def _small() -> LongitudinalData:
    frame, _ = make_longitudinal(n=200, seed=1, censoring=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LongitudinalData.from_frame(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
        )


def test_outside_a_fit_a_block_written_in_place_is_filled() -> None:
    # A loaded panel's arrays are its own and take a write; a built panel's refuse one.
    data = pickle.loads(pickle.dumps(_small()))
    block = data.time_varying[1]
    assert block.flags.writeable
    assert not np.isnan(data.history_rows(2)).any()
    block[5, 0] = np.nan
    rows = data.history_rows(2)
    assert not np.isnan(rows).any()
    assert rows.tobytes() == data.history_design(2).tobytes()


def test_inside_a_fit_the_flags_are_scanned_once() -> None:
    data = _small()
    with fit_cache():
        first = data._finite_covariates()
        assert data._finite_covariates() is first
        data.history_rows(2)
        assert data._finite_covariates() is first
    with fit_cache():
        assert data._finite_covariates() is not first
    assert data._finite_covariates() is not data._finite_covariates()


def test_the_memo_is_not_persisted() -> None:
    data = _small()
    with fit_cache():
        data._finite_covariates()
        assert data_module._FINITE_MEMO in data.__dict__
        restored = pickle.loads(pickle.dumps(data))
    assert data_module._FINITE_MEMO not in restored.__dict__


@pytest.mark.parametrize("source", ["history", "covariates"])
def test_a_row_source_carries_its_fit_flags_into_a_worker(
    source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker thread sees no fit's memo, so the source hands on the flags it was built with."""
    data = _small()

    def build() -> Any:
        if source == "history":
            return data_module.HistoryRows(data, 2)
        return data_module.CovariateHistoryRows(data, 2)

    with fit_cache():
        rows = build()
        assert rows.finite == data._finite_covariates()
    outside = build()
    assert outside.finite is None  # outside a fit each read scans afresh
    expected = outside.rows()
    scans: list[int] = []
    original = LongitudinalData._finite_covariates

    def counting(self: LongitudinalData) -> tuple[bool, ...]:
        scans.append(1)
        return original(self)

    monkeypatch.setattr(LongitudinalData, "_finite_covariates", counting)
    with ThreadPoolExecutor(1) as pool:
        got = pool.submit(rows.rows, np.arange(50)).result()
    assert scans == []
    assert got.tobytes() == expected[:50].tobytes()
    restored = pickle.loads(pickle.dumps(rows))  # a process worker gets the flags too
    assert restored.finite == rows.finite


# -------------------------------------------------------- the outcome design's routing


def _coin(history: pd.DataFrame) -> np.ndarray:
    return np.full((len(history), 2), 0.5)


@pytest.mark.parametrize(
    ("regimen", "history_nodes"),
    [
        ({"always": (1, 1)}, {1, 2}),
        (
            {
                "coin then treat": DynamicRegimen(
                    "coin then treat", (Stochastic(_coin, "coin", density_kind="known"), 1)
                )
            },
            set(),
        ),
    ],
    ids=["labels", "policy at node 1"],
)
def test_only_a_plan_without_a_policy_node_reads_the_history_rows(
    monkeypatch: pytest.MonkeyPatch, regimen: dict[str, Any], history_nodes: set[int]
) -> None:
    """A policy at node 1 puts its arm block in node 2's design, so node 2 keeps the full design.

    Routing on the node alone (``plan.is_policy_node(time)``) would hand node 2 the covariate
    history without node 1's policy block.
    """
    built: list[int] = []
    designs: dict[int, np.ndarray] = {}
    rows_class = sequential.CovariateHistoryRows
    original = sequential.outcome_design

    def recording_rows(data: LongitudinalData, time: int) -> Any:
        built.append(time)
        return rows_class(data, time)

    def recording_design(data: LongitudinalData, plan: Any, time: int, *a: Any, **k: Any) -> Any:
        design = original(data, plan, time, *a, **k)
        if not a and not k:
            designs[time] = design
        return design

    monkeypatch.setattr(sequential, "CovariateHistoryRows", recording_rows)
    monkeypatch.setattr(sequential, "outcome_design", recording_design)
    frame, _ = make_longitudinal(n=300, seed=0, censoring=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        LTMLE(
            regimens=regimen,
            outcome_learner=GLM(family="binomial"),
            treatment_learner=GLM(family="binomial"),
            n_folds=2,
            random_state=0,
        ).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
        )
    assert set(built) == history_nodes
    if not history_nodes:
        data = _small_from(frame)
        # Node 2's design is the covariate history and node 1's policy arm.
        assert designs[2].shape[1] == np.asarray(data.covariate_history(2)).shape[1] + 1


def _small_from(frame: pd.DataFrame) -> LongitudinalData:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LongitudinalData.from_frame(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
        )


# ------------------------------------------------------------ the single-block view


def _one_block(baseline: np.ndarray) -> LongitudinalData:
    data = _small()
    return dataclasses.replace(data, baseline=baseline)


@pytest.mark.parametrize("scoped", [False, True])
def test_a_lone_finite_block_is_its_own_history(scoped: bool) -> None:
    """As a node sub-panel's C-ordered ``H_t`` baseline is (:meth:`LongitudinalData.from_node`)."""
    data = _one_block(np.ascontiguousarray(_small().baseline))
    assert data.time_varying[0].shape[1] == 0
    with fit_cache() if scoped else _nothing():
        history = data.covariate_history(1)
    assert np.shares_memory(history, data.baseline)
    assert not history.flags.writeable
    assert history.tobytes() == data.baseline.tobytes()


class _nothing:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> None:
        return None


def _nan_block() -> np.ndarray:
    block = _small().baseline.copy()
    block[3, 1] = np.nan
    return block


@pytest.mark.parametrize(
    "make",
    [
        _nan_block,
        lambda: np.asfortranarray(_small().baseline),
        lambda: np.hstack([_small().baseline, np.ones((200, 1))])[:, :2],
    ],
    ids=["nan", "fortran", "column slice"],
)
def test_any_other_lone_block_is_copied_and_filled(make: Any) -> None:
    block = make()
    data = _one_block(block)
    history = np.asarray(data.covariate_history(1))
    assert not np.shares_memory(history, block)
    np.testing.assert_array_equal(history, np.nan_to_num(np.asarray(block), nan=0.0))
    assert np.isfinite(history).all()

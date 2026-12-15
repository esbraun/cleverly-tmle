"""The memory cuts of the discrete-time survival fits change no bit of any result (X137).

Three changes hold fewer arrays without changing a number:

- ``hazard_pooling="pooled"`` builds the stacked rows a fold asks for
  (:class:`~cleverly.longitudinal.pooled_hazards.StackedRows`) instead of holding one whole
  ``(n T, w + 1)`` stack per plan;
- :meth:`~cleverly.longitudinal.data.LongitudinalData.covariate_history` builds one copy and
  shares it within a fit;
- the hazard walk's states and ``direction`` reuse their buffers, and the walk releases its start
  state.

Each witness compares the shipped path with the old one, run in the same process, so that a
library version that moves a last digit moves both sides alike.  The old paths are restored by
patching (the materialised stack, the two-copy history, the old ``HazardState`` construction and
``direction``), and the fits must agree with ``==`` on every estimate and influence curve.  The
memory tests read ``tracemalloc``'s peak, which numpy reports its buffers to, and fail if a
pooled fit holds more than one stack's worth of rows beside the node-wise peak again.
"""

from __future__ import annotations

import itertools
import tracemalloc
import warnings
from collections.abc import Callable, Iterator
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.datasets import make_longitudinal, make_point_survival
from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE, LongitudinalResult, pooled_hazards
from cleverly.longitudinal import estimator as estimator_module
from cleverly.longitudinal import hazard as hazard_module
from cleverly.longitudinal import regimen as regimen_module
from cleverly.longitudinal import sequential as sequential_module
from cleverly.longitudinal._fit_cache import fit_cache
from cleverly.longitudinal.data import LongitudinalData
from cleverly.longitudinal.estimator import _frozen_plans
from cleverly.longitudinal.hazard import HazardState, _per_survivor
from cleverly.longitudinal.pooled_hazards import StackedRows
from cleverly.longitudinal.regimen import resolve_plans

from ._hazard_walk_support import held_walk

NODES = 5
REGIMENS = {"never": 0, "always": 1}


def _columns(causes: int, baseline: Any = ("W1", "W2")) -> dict[str, Any]:
    if causes == 1:
        outcome: Any = [f"Y{t}" for t in range(1, NODES + 1)]
    else:
        outcome = {
            "relapse": [f"R{t}" for t in range(1, NODES + 1)],
            "death": [f"D{t}" for t in range(1, NODES + 1)],
        }
    return {
        "outcome": outcome,
        "treatment": "A",
        "baseline": [*baseline],
        "censoring": [f"C{t}" for t in range(1, NODES + 1)],
    }


@pytest.fixture(scope="module")
def frames() -> dict[int, pd.DataFrame]:
    out = {}
    for causes in (1, 2):
        data, _ = make_point_survival(
            n=600,
            seed=11,
            layout="wide",
            causes=causes,
            n_times=NODES,
        )
        out[causes] = data
    return out


def _logistic() -> LogisticRegression:
    return LogisticRegression(C=1e6, max_iter=5000, tol=1e-12)


def _fit(frame: pd.DataFrame, causes: int, **settings: Any) -> LongitudinalResult:
    model = settings.pop("survival_model", "iterated_mean")
    baseline = ["W1", "W2", *settings.pop("baseline", ())]
    learners: dict[str, Any] = {
        "outcome_learner": GLM() if model == "hazard" else _logistic(),
        "treatment_learner": GLM(),
        "censoring_learner": GLM(),
    }
    if model != "hazard":
        learners["pseudo_learner"] = LinearRegression()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LTMLE(
            REGIMENS,
            reference="never",
            random_state=0,
            survival_model=model,
            simultaneous=False,
            **learners,
            **settings,
        ).fit(frame, **_columns(causes, baseline))


def _assert_same(left: LongitudinalResult, right: LongitudinalResult) -> None:
    assert left.fits.keys() == right.fits.keys()
    for key, fit in left.fits.items():
        other = right.fits[key]
        assert fit.psi_scaled == other.psi_scaled, key
        assert np.array_equal(fit.influence_curve_scaled, other.influence_curve_scaled), key
        assert np.array_equal(fit.cumulative, other.cumulative), key
        for step, twin in zip(fit.steps, other.steps, strict=True):
            assert np.array_equal(step.initial, twin.initial), (key, step.time)
            assert np.array_equal(step.targeted, twin.targeted), (key, step.time)


def _fit_longitudinal(frame: pd.DataFrame) -> LongitudinalResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LTMLE(
            REGIMENS,
            reference="never",
            outcome_learner=_logistic(),
            pseudo_learner=LinearRegression(),
            treatment_learner=_logistic(),
            censoring_learner=_logistic(),
            random_state=0,
            simultaneous=False,
        ).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        )


# ---------------------------------------------------------------- the stacked rows


def _materialised(stack: StackedRows) -> np.ndarray:
    """The stack the shipped code held whole before X137: one block per node, time last."""
    n = stack.design.shape[0]
    return np.vstack([np.column_stack([stack.design, np.full(n, t)]) for t in stack.times])


@pytest.mark.parametrize("shape", [(37, 4), (37, 1), (1, 4)])
@pytest.mark.parametrize("order", ["C", "F"])
def test_the_stacked_rows_are_the_materialised_stack(order: str, shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(0)
    design = np.asarray(rng.normal(size=shape), order=order)
    stack = StackedRows(design, np.array([1.0, 2.5, 4.0]))
    full = _materialised(stack)
    assert stack.shape == full.shape
    whole = stack.rows()
    assert np.array_equal(whole, full)
    assert whole.strides == full.strides
    for index in (
        rng.permutation(full.shape[0])[:50],
        np.sort(rng.choice(full.shape[0], min(70, full.shape[0]), replace=False)),
        np.arange(0),
        np.array([full.shape[0] - 1, 0, full.shape[0] // 2]),
        rng.random(full.shape[0]) < 0.4,
    ):
        rows = stack.rows(index)
        assert np.array_equal(rows, full[index])
        assert rows.flags.c_contiguous


def test_the_stacked_rows_gather_in_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    # Blocks smaller than the index, so a block boundary falls inside it.
    monkeypatch.setattr(pooled_hazards, "_GATHER_ROWS", 7)
    rng = np.random.default_rng(1)
    stack = StackedRows(rng.normal(size=(13, 3)), np.arange(1.0, 5.0))
    index = rng.permutation(52)
    assert np.array_equal(stack.rows(index), _materialised(stack)[index])


@pytest.mark.parametrize("order", ["C", "F"])
def test_a_block_of_the_stack_is_its_rows_in_its_memory_order(order: str) -> None:
    rng = np.random.default_rng(2)
    stack = StackedRows(np.asarray(rng.normal(size=(13, 3)), order=order), np.arange(1.0, 5.0))
    whole = stack.rows()
    for start, stop in ((0, 52), (0, 5), (5, 13), (12, 27), (26, 52), (51, 52)):
        block = stack.block(start, stop)
        assert np.array_equal(block, whole[start:stop])
        assert block.flags.f_contiguous if order == "F" else block.flags.c_contiguous


@pytest.mark.parametrize("model", ["iterated_mean", "hazard"])
@pytest.mark.parametrize("folds", [1, 3])
def test_a_stack_predicted_in_blocks_is_the_stack_predicted_whole(
    frames: dict[int, pd.DataFrame],
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    folds: int,
) -> None:
    # Blocks of 16 rows, so every prediction design spans many blocks and a boundary falls
    # inside each node's rows; the materialised path predicts each design in one call.
    monkeypatch.setattr(StackedRows, "predict_block", 16)
    settings = {"survival_model": model, "n_folds": folds, "hazard_pooling": "pooled"}
    blocked = _fit(frames[2], 2, **settings)
    request.getfixturevalue("materialised_stacks")
    whole = _fit(frames[2], 2, **settings)
    _assert_same(blocked, whole)


@pytest.mark.parametrize("model", ["iterated_mean", "hazard"])
@pytest.mark.parametrize("block", [16, 10**9])
def test_a_single_fold_pooled_fit_never_builds_a_whole_stack(
    frames: dict[int, pd.DataFrame], monkeypatch: pytest.MonkeyPatch, model: str, block: int
) -> None:
    # The memory witness of E1: a whole stack larger than one block is never built, so the
    # fit holds the training rows and one block of prediction rows, never ``(n T, w + 1)``.
    # The mutation control (a block past the stack's size) predicts each stack whole.
    monkeypatch.setattr(StackedRows, "predict_block", block)
    shipped = StackedRows.rows
    built: list[int] = []

    def rows(self: StackedRows, index: Any = None) -> np.ndarray:
        if index is None:
            built.append(self.shape[0])
        return shipped(self, index)

    monkeypatch.setattr(StackedRows, "rows", rows)
    _fit(frames[1], 1, survival_model=model, n_folds=1, hazard_pooling="pooled")
    if block == 16:
        assert built == []
    else:
        assert built and min(built) > 16


@pytest.fixture
def materialised_stacks(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The pre-X137 pooled path: every plan's stack built whole before the fit."""
    shipped = pooled_hazards.stacked_design

    def whole(*args: Any, **kwargs: Any) -> np.ndarray:
        return shipped(*args, **kwargs).rows()

    monkeypatch.setattr(pooled_hazards, "stacked_design", whole)
    monkeypatch.setattr(hazard_module, "stacked_design", whole)
    yield


@pytest.mark.parametrize("causes", [1, 2])
@pytest.mark.parametrize("model", ["iterated_mean", "hazard"])
@pytest.mark.parametrize("folds", [1, 3])
def test_a_pooled_fit_is_the_fit_on_the_materialised_stack(
    frames: dict[int, pd.DataFrame],
    request: pytest.FixtureRequest,
    causes: int,
    model: str,
    folds: int,
) -> None:
    settings = {"survival_model": model, "n_folds": folds, "hazard_pooling": "pooled"}
    lazy = _fit(frames[causes], causes, **settings)
    request.getfixturevalue("materialised_stacks")
    whole = _fit(frames[causes], causes, **settings)
    _assert_same(lazy, whole)


def test_a_stack_whose_nodes_differ_is_refused_inside() -> None:
    # The mutation control of the one-design claim: covariates measured after node 1 give the
    # nodes different designs.  The fit refuses such a panel (``refuse_pooled_designs``); the
    # stack refuses it too if reached, rather than repeating node 1's design.
    frame, _ = make_longitudinal(n=400, seed=0)
    result = _fit_longitudinal(frame)
    with pytest.raises(RuntimeError, match="different designs"):
        pooled_hazards.stacked_design(result.data, tuple(range(1, result.data.n_times + 1)))


# ---------------------------------------------------------------- the covariate history


def _two_copies(self: LongitudinalData, time: int) -> np.ndarray:
    """The pre-X137 ``covariate_history``: ``hstack``, then a ``nan_to_num`` copy."""
    blocks = [self.baseline, *self.time_varying[:time]]
    matrix = np.hstack([block for block in blocks if block.shape[1]])
    return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)


@pytest.mark.parametrize("model", ["iterated_mean", "hazard"])
def test_the_shared_history_fits_what_the_copied_one_fit(
    frames: dict[int, pd.DataFrame], monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    shipped = _fit(frames[1], 1, survival_model=model, n_folds=3)
    monkeypatch.setattr(LongitudinalData, "covariate_history", _two_copies)
    copied = _fit(frames[1], 1, survival_model=model, n_folds=3)
    _assert_same(shipped, copied)


def test_the_history_is_the_copied_one_with_its_memory_order(
    frames: dict[int, pd.DataFrame],
) -> None:
    data = _fit(frames[1], 1).data
    for order in ("C", "F"):
        baseline = np.asarray(data.baseline, order=order).copy(order=order)
        baseline[0, 0] = np.nan
        baseline[1, 1] = np.inf
        panel = _with_baseline(data, baseline)
        for time in range(1, NODES + 1):
            got = panel.covariate_history(time)
            want = _two_copies(panel, time)
            assert np.array_equal(got, want)
            assert got.flags.f_contiguous == want.flags.f_contiguous
            assert got.flags.c_contiguous == want.flags.c_contiguous


def _with_baseline(data: LongitudinalData, baseline: np.ndarray) -> LongitudinalData:
    import dataclasses

    return dataclasses.replace(data, baseline=baseline)


def test_the_history_is_shared_and_read_only_inside_a_fit(
    frames: dict[int, pd.DataFrame],
) -> None:
    data = _fit(frames[1], 1).data
    outside = data.covariate_history(2)
    assert outside.flags.writeable
    with fit_cache():
        first = data.covariate_history(2)
        # A baseline-only panel: every node reads the same history, so one entry serves all.
        assert data.covariate_history(NODES) is first
        with pytest.raises(ValueError, match="read-only"):
            first[0, 0] = 1.0


# ---------------------------------------------------------------- the hazard walk


def _old_state_arrays(
    logits: np.ndarray, full: Any, node_bounds: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pre-X137 ``HazardState.__post_init__``, one new array per expression."""
    eta = np.asarray(logits, dtype=float)
    expo = np.exp(eta)
    events = expo.sum(axis=-1)
    if full is None:
        denominator = 1.0 + events
        none = 1.0 / denominator
    else:
        held = hazard_module._per_unit(np.asarray(full, dtype=bool), 3)
        denominator = np.where(held, events, 1.0 + events)
        none = np.where(held, 0.0, 1.0 / denominator)
    hazards = expo / denominator[..., None]
    bounds = node_bounds
    if bounds is not None and bounds.active:
        bounded = bounds.hazards(eta)
        hazards[:, bounds.bounded] = bounded
        none = np.array(none, dtype=float)
        none[:, bounds.bounded] = 1.0 - bounded.sum(axis=-1)
    survival = np.cumprod(none, axis=1)
    before = np.concatenate([np.ones_like(survival[:, :1]), survival[:, :-1]], axis=1)
    incidence = np.cumsum(before[..., None] * hazards, axis=1)
    return hazards, survival, incidence


def _old_direction(
    state: HazardState, inputs: Any, horizons: Any, coefficients: np.ndarray
) -> np.ndarray:
    """The pre-X137 ``direction``, one new array per expression."""
    per_unit = coefficients if coefficients.ndim == 4 else coefficients[None]
    _, n_regimens, n_causes, _ = per_unit.shape
    by_node = np.zeros((per_unit.shape[0], n_regimens, n_causes, inputs.n_times))
    for h, t in enumerate(horizons):
        by_node[..., t - 1] += per_unit[..., h]
    tail = np.flip(np.cumsum(np.flip(by_node, axis=3), axis=3), axis=3)
    incidence, survival = state.incidence, state.survival
    out = np.zeros_like(state.logits)
    for r in range(n_regimens):
        inner = np.zeros_like(state.logits)
        for j in range(n_causes):
            weighted = by_node[:, r, j][:, :, None] * incidence[..., j]
            expected = np.flip(np.cumsum(np.flip(weighted, axis=1), axis=1), axis=1)
            spill = _per_survivor(
                expected - incidence[..., j] * tail[:, r, j][:, :, None], survival
            )
            inner -= spill[..., None]
            inner[..., j] += tail[:, r, j][:, :, None]
        if inputs.weighted:
            out += inner
        elif inputs.weight is not None:
            out += inputs.weight[r][..., None] * inner
        else:
            out += inputs.q[r][:, None, :, None] * inner
    if inputs.weighted or inputs.weight is not None:
        step = out
    else:
        step = np.asarray(inputs.inverse[..., None] * out, dtype=float)
    if inputs.multinode:
        step = inputs.prefix_sum(step)
    bounds = state.node_bounds
    if bounds is not None and bounds.active:
        step = step * bounds.scale[None, :, None, :]
    return step


@pytest.mark.parametrize("causes", [1, 2])
@pytest.mark.parametrize("folds", [1, 3])
def test_the_hazard_walk_is_the_old_walk(
    frames: dict[int, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    causes: int,
    folds: int,
) -> None:
    settings = {"survival_model": "hazard", "targeting": "one_step", "n_folds": folds}
    in_place = hazard_module.direction
    state_arrays = hazard_module._state_arrays

    def read_only(state: HazardState, *args: Any) -> np.ndarray:
        # The in-place direction writes only to buffers it made: with the logits and every
        # state array of every row block read-only, a write to one raises here.
        state.logits.flags.writeable = False
        return in_place(state, *args)

    def read_only_arrays(*args: Any) -> tuple[np.ndarray, ...]:
        arrays = state_arrays(*args)
        for array in arrays:
            array.flags.writeable = False
        return arrays

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hazard_module, "direction", read_only)
        patch.setattr(hazard_module, "_state_arrays", read_only_arrays)
        shipped = _fit(frames[causes], causes, **settings)
    monkeypatch.setattr(hazard_module, "_state_arrays", _old_state_arrays)
    monkeypatch.setattr(hazard_module, "direction", _old_direction)
    old = _fit(frames[causes], causes, **settings)
    _assert_same(shipped, old)
    assert shipped.fits.keys()
    for key, fit in shipped.fits.items():
        assert fit.hazard is not None and fit.hazard.n_iter > 0, key


# ---------------------------------------------------------------- memory


def _traced_peak(run: Callable[[], Any]) -> int:
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        run()
        return tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()


class _Mean(BaseEstimator):
    """A learner that predicts its training mean, so the traced peak is the library's arrays."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _Mean:
        self.mean_ = float(np.average(np.asarray(y, dtype=float), weights=sample_weight))
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.full(len(X), self.mean_)


class _MeanClassifier(ClassifierMixin, _Mean):
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _MeanClassifier:
        super().fit(X, y, sample_weight)
        self.mean_ = min(max(self.mean_, 0.05), 0.95)
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.column_stack([np.full(len(X), 1.0 - self.mean_), np.full(len(X), self.mean_)])


class _MeanRegressor(RegressorMixin, _Mean):
    pass


WIDE_NODES = 8


@pytest.fixture(scope="module")
def wide() -> pd.DataFrame:
    """A survival panel wide enough that its stack outweighs the fit's other arrays."""
    data, _ = make_point_survival(n=3000, seed=4, layout="wide", n_times=WIDE_NODES)
    noise = np.random.default_rng(4).normal(size=(len(data), 40))
    extra = pd.DataFrame(noise, columns=[f"X{k}" for k in range(40)], index=data.index)
    return pd.concat([extra, data], axis=1)


def _fit_wide(frame: pd.DataFrame, model: str, folds: int, **settings: Any) -> LongitudinalResult:
    learners: dict[str, Any] = {
        "outcome_learner": _MeanClassifier(),
        "treatment_learner": _MeanClassifier(),
        "censoring_learner": _MeanClassifier(),
    }
    if model != "hazard":
        learners["pseudo_learner"] = _MeanRegressor()
    columns = {
        "outcome": [f"Y{t}" for t in range(1, WIDE_NODES + 1)],
        "treatment": "A",
        "baseline": [column for column in frame.columns if column.startswith(("X", "W"))],
        "censoring": [f"C{t}" for t in range(1, WIDE_NODES + 1)],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LTMLE(
            REGIMENS,
            reference="never",
            random_state=0,
            survival_model=model,
            n_folds=folds,
            simultaneous=False,
            **learners,
            **settings,
        ).fit(frame, **columns)


#: The pooled excess bound in stacks, by outer folds: measured, and with the path before X137
#: (the mutation control), in the comments of the tests below.
POOLED_BOUND = {
    ("iterated_mean", 1): 0.5,
    ("iterated_mean", 3): 0.25,
    ("hazard", 1): 1.0,
    ("hazard", 3): 0.8,
}


def _pooled_excess(frame: pd.DataFrame, model: str, folds: int) -> float:
    """The pooled fit's traced peak beyond the node-wise fit's, in stacks."""
    node = _traced_peak(lambda: _fit_wide(frame, model, folds))
    pooled = _traced_peak(lambda: _fit_wide(frame, model, folds, hazard_pooling="pooled"))
    data = _fit_wide(frame, model, folds).data
    width = data.history_design(1, include_current=True).shape[1] + 1
    return (pooled - node) / (8 * data.n * WIDE_NODES * width)


@pytest.mark.parametrize("folds", [1, 3])
@pytest.mark.parametrize("model", ["iterated_mean", "hazard"])
def test_a_pooled_fit_holds_at_most_one_stack_beside_the_node_fit(
    wide: pd.DataFrame, model: str, folds: int
) -> None:
    # Cross-fitted, one gathered fold block of training rows; one fold, one whole stack,
    # predicted one plan at a time.  Measured with this learner: 0.11 and 0.88 stacks on one
    # fold (iterated mean, hazard), 0.0 and 0.63 cross-fitted.  The hazard excess grew with
    # X137 part 2c because the node-wise reference fell 0.345 stacks (the blocked walk); the
    # pooled peak itself is unchanged (2.168 against 2.167 stacks).
    assert _pooled_excess(wide, model, folds) < POOLED_BOUND[model, folds]


@pytest.mark.usefixtures("materialised_stacks")
@pytest.mark.parametrize("folds", [1, 3])
@pytest.mark.parametrize("model", ["iterated_mean", "hazard"])
def test_the_memory_test_sees_whole_stacks(wide: pd.DataFrame, model: str, folds: int) -> None:
    # The mutation control: the path before X137 held R + 1 = 3 whole stacks (the plans and
    # the observed arms) beside the training copy, which the bound above refuses.  Measured
    # 2.43 and 4.75 stacks on one fold, 2.11 and 4.67 cross-fitted.
    assert _pooled_excess(wide, model, folds) >= POOLED_BOUND[model, folds]


@pytest.mark.parametrize("model", ["iterated_mean", "hazard"])
def test_the_memory_test_sees_a_whole_stack_built_twice(
    wide: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    # The second mutation control: one fold predicts at ``rows(None)``, and building it as
    # node blocks then ``vstack`` holds the stack twice (measured 1.18 and 1.79 stacks).
    monkeypatch.setattr(StackedRows, "rows", _vstack_rows)
    assert _pooled_excess(wide, model, 1) >= POOLED_BOUND[model, 1]


def _vstack_rows(self: StackedRows, index: Any = None) -> np.ndarray:
    whole = _materialised(self)
    return whole if index is None else whole[np.asarray(index)]


def test_a_ratio_past_the_last_survivor_is_zero() -> None:
    # The mask of ``_per_survivor_into``: where the survival is zero the ratio is zero, even
    # when it writes over a numerator that is not zero there.  It vanishes wherever every cell
    # has survivors, so this witness gives the numerator a nonzero value at a dead cell.
    survival = np.array([[1.0, 0.5, 0.0], [0.8, 0.0, 0.0]])
    value = np.array([[0.2, 0.1, 0.3], [0.4, -0.2, 0.5]])
    want = _per_survivor(value, survival)
    assert np.array_equal(want, [[0.2, 0.2, 0.0], [0.5, 0.0, 0.0]])
    in_place = value.copy()
    got = hazard_module._per_survivor_into(in_place, survival, in_place)
    assert got is in_place or np.shares_memory(got, in_place)
    assert np.array_equal(got, want)


@pytest.mark.parametrize("weighting", ["q", "weight"])
def test_the_direction_past_a_full_cell_is_the_old_direction(weighting: str) -> None:
    # A full cell at node 3 leaves no survivors after it, so ``direction`` divides by a zero
    # survival at nodes 3 and 4 of level 1: the cells where ``_per_survivor_into`` zeroes its
    # output.  The walk fixtures have no such cell; this one checks them against the shipped
    # expression, with the state arrays read-only.  The numerator vanishes there as well, so
    # dropping the zeroing passes here: ``test_a_ratio_past_the_last_survivor_is_zero`` gives
    # it a nonzero numerator and is the mutation control.
    rng = np.random.default_rng(7)
    n, times, levels, causes = 40, 4, 2, 2
    full = np.zeros((times, levels), dtype=bool)
    full[2, 1] = True
    state = HazardState(rng.normal(size=(n, times, levels, causes)) - 1.0, full)
    assert np.any(state.survival == 0.0)
    for name in ("logits", "hazards", "survival", "incidence"):
        getattr(state, name).flags.writeable = False
    regimens = 2
    inputs = SimpleNamespace(
        n_times=times,
        weighted=False,
        weight=None if weighting == "q" else rng.random((regimens, n, times, levels)),
        q=rng.random((regimens, n, levels)),
        inverse=rng.random((n, times, levels)),
        multinode=False,
    )
    coefficients = rng.normal(size=(regimens, causes, 2))
    horizons = (2, 4)
    got = hazard_module.direction(state, inputs, horizons, coefficients)
    want = _old_direction(state, inputs, horizons, coefficients)
    assert np.array_equal(got, want)
    assert np.any(got[:, 2:, 1] != 0.0)


class _Centring(ClassifierMixin, BaseEstimator):
    """A logistic fit that centres its input in place, as a user learner may.

    With ``in_place=False`` it centres a copy, which gives the same numbers.
    """

    def __init__(self, in_place: bool = True) -> None:
        self.in_place = in_place

    def _centred(self, X: np.ndarray) -> np.ndarray:
        if self.in_place:
            X -= self.mu_
            return X
        return X - self.mu_

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: Any = None) -> _Centring:
        self.mu_ = X.mean(axis=0)
        self.model_ = LogisticRegression().fit(self._centred(X), y, sample_weight=sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(self._centred(X))


@pytest.mark.parametrize("folds", [1, 3])
def test_a_learner_may_write_to_the_shared_history(
    frames: dict[int, pd.DataFrame], folds: int
) -> None:
    # Inside a fit the history is shared and read-only; a learner that writes to its input
    # gets its own copy (``learners._fitting.owned``), so it fits as it did when each node
    # built a fresh history, and the shared history is not changed under the other nodes.
    def fit(in_place: bool) -> LongitudinalResult:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return LTMLE(
                REGIMENS,
                reference="never",
                random_state=0,
                n_folds=folds,
                simultaneous=False,
                outcome_learner=_Centring(in_place),
                treatment_learner=GLM(),
                censoring_learner=GLM(),
                pseudo_learner=LinearRegression(),
            ).fit(frames[1], **_columns(1, ["W1", "W2"]))

    _assert_same(fit(True), fit(False))


def test_the_history_is_built_once() -> None:
    rng = np.random.default_rng(3)
    baseline = np.asfortranarray(rng.normal(size=(4000, 50)))
    size = baseline.nbytes
    shipped = _traced_peak(lambda: LongitudinalData._covariate_history(_Blocks(baseline), 1))
    copied = _traced_peak(lambda: _two_copies(_Blocks(baseline), 1))
    # Measured 1.63 sizes (the history and nan_to_num's masks) against 2.63 for the shipped
    # hstack and its nan_to_num copy, the mutation control.
    assert shipped < 2.1 * size
    assert copied >= 2.1 * size


class _Blocks:
    """The two fields the history reads, for a panel of any size."""

    def __init__(self, baseline: np.ndarray) -> None:
        self.baseline = baseline
        self.time_varying = [np.zeros((baseline.shape[0], 0))]


def test_a_hazard_state_reads_its_logits_only() -> None:
    rng = np.random.default_rng(6)
    logits = rng.normal(size=(50, 4, 2, 2)) - 2.0
    full = np.zeros((4, 2), dtype=bool)
    full[3, 1] = True
    # C logits take the in-place quotient; F logits keep the shipped expression.
    for order, held in itertools.product("CF", (None, full)):
        source = np.array(logits, order=order)
        frozen = source.copy(order="K")
        frozen.flags.writeable = False
        state = HazardState(frozen, held)
        reference = _old_state_arrays(source.copy(order="K"), held, None)
        for name, want in zip(("hazards", "survival", "incidence"), reference, strict=True):
            got = getattr(state, name)
            assert np.array_equal(got, want) and got.strides == want.strides, name


def test_a_hazard_state_holds_one_temporary() -> None:
    rng = np.random.default_rng(5)
    logits = rng.normal(size=(20_000, 10, 2, 1)) - 2.0
    cell = logits.nbytes
    shipped = _traced_peak(lambda: HazardState(logits).incidence)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hazard_module, "_state_arrays", _old_state_arrays)
        old = _traced_peak(lambda: HazardState(logits).incidence)
    # The state keeps hazards, survival and incidence (three cell-sized arrays with one cause);
    # building them holds one more (measured 4.0 cells).  The construction before X137 held
    # 9.0, the mutation control.
    assert shipped <= 4.5 * cell, shipped / cell
    assert old >= 4.5 * cell, old / cell


def _walk_peak(walk: Any, block: int, monkeypatch: pytest.MonkeyPatch) -> float:
    """The traced peak of four steps of ``walk`` in row blocks of ``block``, in cells.

    A cell is one ``(n, T, L, J)`` float array, the size of the state's logits.
    """
    inputs = walk.inputs
    monkeypatch.setattr(hazard_module, "_WALK_BLOCK", block)
    shape = (inputs.n_regimens, inputs.n_causes, len(walk.horizons))
    targets = tuple(("r", None, h) for h in range(int(np.prod(shape))))
    seen: dict[str, Any] = {}

    def run() -> None:
        seen["fit"] = hazard_module.walk_curve(
            walk.state,
            inputs,
            walk.horizons,
            targets,  # type: ignore[arg-type]
            step_size=0.5,
            tol=1e-12,
            max_steps=4,
            warn=False,
        )[1]

    peak = _traced_peak(run)
    assert seen["fit"].n_iter == 4
    return peak / walk.state.logits.nbytes


@pytest.mark.parametrize(
    "settings",
    [{"causes": 1}, {"causes": 2}, {"causes": 2, "trimmed": True}],
    ids=["one_cause", "competing", "trimmed"],
)
def test_the_hazard_walk_holds_logits_not_state_arrays(
    monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any]
) -> None:
    # The walk holds the current and the candidate logits and a step it moves the candidate
    # into; every other array is a row block's or the size of the at-risk panel (measured
    # 3.71, 3.37 and 3.37 cells).  The mutation control is one block of every row, the walk
    # before X137 part 2c in all but its state arrays (measured 12.24, 9.45 and 10.08 cells;
    # the unblocked walk at 55f03a8b held 14.57, 11.29 and 11.91).
    walk = held_walk(3, n=20_000, times=6, regimens=2, horizons=(3, 6), **settings)
    assert walk.inputs.n_causes == settings["causes"]
    blocked = _walk_peak(walk, 1024, monkeypatch)
    whole = _walk_peak(walk, 10**6, monkeypatch)
    assert blocked <= 4.25, blocked
    assert whole >= 4.25, whole


# Keep the sequential module imported: the witnesses above patch the hazard module only, and
# the history patch reaches the recursion through ``LongitudinalData``.
assert sequential_module is not None


def _shipped_clip_logits(logits: np.ndarray, bounds: Any, bounded: Any = None) -> np.ndarray:
    """``clip_logits`` as shipped before X137 part 2b: ``np.where`` then ``np.clip``."""
    eta = np.asarray(logits, dtype=float)
    low, high = bounds
    top = np.max(eta, axis=-1)
    over = np.isfinite(top) & (top > high)
    if bounded is not None:
        node = np.asarray(bounded, dtype=bool).reshape((1, -1) + (1,) * (eta.ndim - 3))
        over = over & ~node
    with np.errstate(invalid="ignore"):
        shifted = np.where(over[..., None], (eta - top[..., None]) + high, eta)
    return np.asarray(np.clip(shifted, low, high), dtype=float)


@pytest.mark.parametrize("bounded", [None, np.array([False, True, False, False])])
def test_the_in_place_clip_is_the_shipped_clip(bounded: Any) -> None:
    rng = np.random.default_rng(3)
    logits = rng.normal(scale=8.0, size=(50, 4, 2, 3))
    logits[0, 0, 0, :] = np.nan
    logits[1, 1, 1, 0] = -np.inf
    logits[2, 2, 0, :] = [np.inf, 1.0, -2.0]
    bounds = (-6.0, 5.0)
    expected = _shipped_clip_logits(logits, bounds, bounded)
    got = hazard_module.clip_logits(logits, bounds, bounded)
    assert got.tobytes() == expected.tobytes() and got.strides == expected.strides
    held = np.clip(logits[:, :, :, :1], -6.0, 5.0)
    held[1, 1, 1, 0] = -np.inf  # a hazard held at zero stays there
    state = HazardState(held)
    delta = rng.normal(scale=4.0, size=state.logits.shape)
    old = np.where(
        np.isneginf(state.logits), -np.inf, _shipped_clip_logits(state.logits + delta, bounds)
    )
    assert state.moved(delta, bounds).logits.tobytes() == old.tobytes()


def test_a_moved_state_is_the_shipped_move_with_causes_and_bounded_nodes() -> None:
    # Three causes, steps that push whole cells over the upper bound (so the shift of every
    # cause by the cell's top decides values), a bounded node the shift skips, and logits at
    # minus infinity in cells the step also moves: a move that read the wrong logits,
    # dropped the bounded nodes or restored minus infinity before the clip differs here.
    rng = np.random.default_rng(6)
    logits = np.clip(rng.normal(scale=2.0, size=(60, 4, 2, 3)), -6.0, 5.0)
    logits[1, 1, 1, 0] = -np.inf
    logits[3, 2, 0, 2] = -np.inf
    bounded = np.array([False, True, False, False])
    node_bounds = hazard_module.HazardBounds(bounded, np.zeros((4, 3)), np.ones((4, 3)))
    state = HazardState(logits, None, node_bounds)
    delta = rng.normal(scale=6.0, size=logits.shape)
    bounds = (-6.0, 5.0)
    shifted = state.logits + delta
    top = np.max(shifted, axis=-1)
    assert np.any((top > bounds[1]) & ~bounded[None, :, None])
    assert np.any((top > bounds[1]) & bounded[None, :, None])
    expected = np.where(
        np.isneginf(state.logits), -np.inf, _shipped_clip_logits(shifted, bounds, bounded)
    )
    assert state.moved(delta, bounds).logits.tobytes() == expected.tobytes()
    step = delta.copy()
    moved = state.moved_into(step, bounds)
    assert moved.logits is step and step.tobytes() == expected.tobytes()


def test_held_factors_of_one_are_one_shared_read_only_vector(
    frames: dict[int, pd.DataFrame], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A point treatment holds every later node; each plan's factor there is one, and every
    # such factor is the same read-only vector of the fit (X137 part 2b), never a copy per
    # plan and node.
    seen: list[Any] = []
    shipped = sequential_module.fit_mechanism

    def record(*args: Any, **kwargs: Any) -> Any:
        seen.append(mechanism := shipped(*args, **kwargs))
        return mechanism

    monkeypatch.setattr(sequential_module, "fit_mechanism", record)
    monkeypatch.setattr(estimator_module, "fit_mechanism", record, raising=False)
    _fit(frames[1], 1)
    assert seen
    factors = [
        factor for mechanism in seen for node in mechanism.treatment[1:] for factor in node.values()
    ]
    assert len(factors) >= 2 * (NODES - 1)
    assert all(factor is factors[0] for factor in factors)
    assert not factors[0].flags.writeable and np.all(factors[0] == 1.0)


def _regimens(data: LongitudinalData) -> list[Any]:
    return [
        regimen_module.Regimen(label, (arm,) * data.n_decisions) for label, arm in REGIMENS.items()
    ]


def test_static_plans_are_resolved_read_only_and_kept_without_a_copy(
    frames: dict[int, pd.DataFrame],
) -> None:
    data = _fit(frames[1], 1).data
    plans = resolve_plans(_regimens(data), data)
    for plan in plans:
        assert not plan.values.flags.writeable and plan.values.flags.owndata
    kept = _frozen_plans(plans)
    assert all(new.values is old.values for new, old in zip(kept, plans, strict=True))
    writeable = np.array(plans[0].values)
    view = np.array(plans[0].values)[:, :]
    view.setflags(write=False)
    for values in (writeable, view):
        (copied,) = _frozen_plans([replace(plans[0], values=values)])
        assert copied.values is not values and not copied.values.flags.writeable
        assert np.array_equal(copied.values, values)
    assert writeable.flags.writeable


def test_a_resolved_plan_never_freezes_the_callers_array(
    frames: dict[int, pd.DataFrame], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Were encoding to hand back the assignment it was given, the freeze must not reach the
    # caller's array: resolution copies it first.
    data = _fit(frames[1], 1).data
    mine = np.zeros((data.n, data.n_times))
    monkeypatch.setattr(regimen_module.Regimen, "assignment", lambda self, data: mine)
    monkeypatch.setattr(type(data), "encode_assignment", lambda self, assignment, label: assignment)
    (plan,) = resolve_plans(_regimens(data)[:1], data)
    assert mine.flags.writeable
    assert plan.values is not mine and not plan.values.flags.writeable

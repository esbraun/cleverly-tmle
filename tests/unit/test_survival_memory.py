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

import tracemalloc
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.datasets import make_longitudinal, make_point_survival
from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE, LongitudinalResult, pooled_hazards
from cleverly.longitudinal import hazard as hazard_module
from cleverly.longitudinal import sequential as sequential_module
from cleverly.longitudinal._fit_cache import fit_cache
from cleverly.longitudinal.data import LongitudinalData
from cleverly.longitudinal.hazard import HazardState, _per_survivor
from cleverly.longitudinal.pooled_hazards import StackedRows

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
            n=600, seed=11, layout="wide", causes=causes, n_times=NODES,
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


@pytest.mark.parametrize("order", ["C", "F"])
def test_the_stacked_rows_are_the_materialised_stack(order: str) -> None:
    rng = np.random.default_rng(0)
    design = np.asarray(rng.normal(size=(37, 4)), order=order)
    stack = StackedRows(design, np.array([1.0, 2.5, 4.0]))
    full = _materialised(stack)
    assert stack.shape == full.shape
    whole = stack.rows()
    assert np.array_equal(whole, full)
    assert (whole.flags.c_contiguous, whole.flags.f_contiguous) == (
        full.flags.c_contiguous,
        full.flags.f_contiguous,
    )
    for index in (
        rng.permutation(full.shape[0])[:50],
        np.sort(rng.choice(full.shape[0], 70, replace=False)),
        np.arange(0),
        np.array([full.shape[0] - 1, 0, 36, 37]),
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


def _old_post_init(self: HazardState) -> None:
    """The pre-X137 ``HazardState.__post_init__``, one new array per expression."""
    eta = np.asarray(self.logits, dtype=float)
    expo = np.exp(eta)
    events = expo.sum(axis=-1)
    if self.full is None:
        denominator = 1.0 + events
        none = 1.0 / denominator
    else:
        held = hazard_module._per_unit(np.asarray(self.full, dtype=bool), 3)
        denominator = np.where(held, events, 1.0 + events)
        none = np.where(held, 0.0, 1.0 / denominator)
    hazards = expo / denominator[..., None]
    bounds = self.node_bounds
    if bounds is not None and bounds.active:
        bounded = bounds.hazards(eta)
        hazards[:, bounds.bounded] = bounded
        none = np.array(none, dtype=float)
        none[:, bounds.bounded] = 1.0 - bounded.sum(axis=-1)
    survival = np.cumprod(none, axis=1)
    before = np.concatenate([np.ones_like(survival[:, :1]), survival[:, :-1]], axis=1)
    incidence = np.cumsum(before[..., None] * hazards, axis=1)
    object.__setattr__(self, "hazards", hazards)
    object.__setattr__(self, "survival", survival)
    object.__setattr__(self, "incidence", incidence)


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
            spill = _per_survivor(expected - incidence[..., j] * tail[:, r, j][:, :, None], survival)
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
    shipped = _fit(frames[causes], causes, **settings)
    monkeypatch.setattr(HazardState, "__post_init__", _old_post_init)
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


@pytest.fixture(scope="module")
def wide() -> pd.DataFrame:
    """A survival panel wide enough that its stack outweighs the fit's other arrays."""
    data, _ = make_point_survival(n=3000, seed=4, layout="wide", n_times=NODES)
    noise = np.random.default_rng(4).normal(size=(len(data), 40))
    extra = pd.DataFrame(noise, columns=[f"X{k}" for k in range(40)], index=data.index)
    return pd.concat([extra, data], axis=1)


def _pooled_excess(frame: pd.DataFrame, model: str) -> float:
    """The pooled fit's traced peak beyond the node-wise fit's, in stacks."""
    settings = {"survival_model": model, "n_folds": 3}
    baseline = [column for column in frame.columns if column.startswith("X")]
    node = _traced_peak(lambda: _fit(frame, 1, baseline=baseline, **settings))
    pooled = _traced_peak(
        lambda: _fit(frame, 1, baseline=baseline, hazard_pooling="pooled", **settings)
    )
    data = _fit(frame, 1, baseline=baseline).data
    stack = 8 * data.n * NODES * (data.history_design(1, include_current=True).shape[1] + 1)
    return (pooled - node) / stack


@pytest.mark.parametrize("model", ["iterated_mean", "hazard"])
def test_a_pooled_fit_holds_at_most_one_stack_beside_the_node_fit(
    wide: pd.DataFrame, model: str
) -> None:
    # One gathered training block is at most one stack, and the GLM copies its training rows
    # as it fits (measured 1.6 stacks on iterated mean and 1.95 on hazard; the path before X137
    # measured 4.35 and 5.98).
    assert _pooled_excess(wide, model) < 2.5


@pytest.mark.usefixtures("materialised_stacks")
@pytest.mark.parametrize("model", ["iterated_mean", "hazard"])
def test_the_memory_test_sees_whole_stacks(wide: pd.DataFrame, model: str) -> None:
    # The mutation control: the path before X137 held R + 1 = 3 whole stacks (the plans and
    # the observed arms) and the training copy beside them, which the bound above refuses.
    assert _pooled_excess(wide, model) >= 2.5


# Keep the sequential module imported: the witnesses above patch the hazard module only, and
# the history patch reaches the recursion through ``LongitudinalData``.
assert sequential_module is not None

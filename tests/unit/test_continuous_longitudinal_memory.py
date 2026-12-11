"""The memory guard, kept blocks and thread settings of ``ContinuousLongitudinalTMLE``.

Split from ``test_continuous_longitudinal.py`` so each module stays inside the CI unit
budget; these fits measure peaks and refit under each kept-block setting.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

from cleverly.survival import (
    ContinuousLongitudinalTMLE,
    CoxHazard,
)
from tests.unit._continuous_longitudinal_support import CT_COLUMNS, simulate_ct

pytestmark = pytest.mark.xdist_group("continuous_longitudinal_memory")

COX = {
    "hazard_library": [CoxHazard("main")],
    "visit_library": [CoxHazard("main")],
    "censoring_library": [CoxHazard("main")],
}
REGIMES = {"always": 1, "never": 0}


def _fit(frame: pd.DataFrame, horizons: Any = (10.0, 20.0), **kwargs: Any) -> Any:
    settings: dict[str, Any] = {
        "regimens": REGIMES,
        "reference": "never",
        "cross_fit": False,
        "random_state": 0,
        **COX,
    }
    settings.update(kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ContinuousLongitudinalTMLE(list(horizons), **settings).fit(frame, **CT_COLUMNS)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return simulate_ct(300, 1)


def _traced_guard_fit(
    covariates: int, resident: int | None, monkeypatch: pytest.MonkeyPatch
) -> tuple[int, Any]:
    """Fit at ``n = 300`` with ``covariates`` columns and ``resident`` kept blocks.

    Returns the traced peak and the guard's :class:`LongitudinalMemory`.
    """
    import tracemalloc

    from cleverly.survival import longitudinal as L

    frame = simulate_ct(300, 1)
    rng = np.random.default_rng(0)
    extra = [f"V{k}" for k in range(covariates - 2)]
    ids = frame["id"].to_numpy()
    values = rng.normal(size=(ids.max() + 1, len(extra)))
    for k, name in enumerate(extra):
        frame[name] = values[ids, k]
    columns = {**CT_COLUMNS, "baseline": ["W1", "W2", *extra]}
    seen: dict[str, Any] = {}
    shape = L.longitudinal_memory
    run = L._Fit.run

    def recorded(**kwargs: Any) -> Any:
        seen["memory"] = shape(**kwargs)
        return seen["memory"]

    def forced(self: Any) -> Any:
        self.forced = (resident,)
        return run(self)

    with monkeypatch.context() as patch:
        patch.setattr(L, "longitudinal_memory", recorded)
        patch.setattr(L._Fit, "run", forced)
        settings: dict[str, Any] = {
            "regimens": REGIMES,
            "reference": "never",
            "cross_fit": False,
            "random_state": 0,
            **COX,
        }
        tracemalloc.start()
        try:
            start = tracemalloc.get_traced_memory()[0]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ContinuousLongitudinalTMLE([10.0, 20.0], **settings).fit(frame, **columns)
            peak = tracemalloc.get_traced_memory()[1] - start
        finally:
            tracemalloc.stop()
    return peak, seen["memory"]


@pytest.mark.parametrize(("terms", "upper"), [("interaction", 1.5), ("treatment", 1.8)])
def test_the_nuisance_term_bounds_the_nuisance_phase(
    terms: str, upper: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """X171-F8: the nuisance phase's traced peak is within a small factor of the guard's term.

    The fit stops at the targeting, after every hazard and treatment selection, at n 1,000 with
    50 baseline columns.  With the interaction Cox design (the default library's widest) the
    hazard selection sets the peak, and the term is within 1.5x of it.  With the narrow
    treatment design the treatment selection sets the peak; its term prices up to a quarter more
    block rows than the design while it builds, so the upper factor is wider (1.6 measured).  A
    short warm-up fit first loads the lazy imports and caches, which would otherwise add a
    run-order-dependent share to the peak.  Mutation control: pricing the cells at four bytes
    falls below the peak, so the bound is not vacuous.
    """
    import tracemalloc

    from cleverly.survival import _memory
    from cleverly.survival import longitudinal as L

    frame = simulate_ct(1000, 1)
    rng = np.random.default_rng(0)
    extra = [f"V{k}" for k in range(48)]
    ids = frame["id"].to_numpy()
    values = rng.normal(size=(ids.max() + 1, len(extra)))
    for k, name in enumerate(extra):
        frame[name] = values[ids, k]
    columns = {**CT_COLUMNS, "baseline": ["W1", "W2", *extra]}
    library = [CoxHazard(terms)]
    seen: dict[str, Any] = {}
    shape = L.longitudinal_memory

    class Stop(Exception):
        pass

    def recorded(**kwargs: Any) -> Any:
        seen.update(kwargs)
        return shape(**kwargs)

    def stop(*args: Any, **kwargs: Any) -> float:
        raise Stop

    monkeypatch.setattr(L, "longitudinal_memory", recorded)
    monkeypatch.setattr(L, "default_cutoff", stop)
    est = ContinuousLongitudinalTMLE(
        [10.0, 20.0],
        regimens=REGIMES,
        reference="never",
        random_state=0,
        hazard_library=library,
        visit_library=library,
        censoring_library=library,
    )
    with warnings.catch_warnings(), pytest.raises(Stop):  # warm lazy imports and caches
        warnings.simplefilter("ignore")
        est.fit(frame[frame["id"] < 200], **columns)
    tracemalloc.start()
    try:
        start = tracemalloc.get_traced_memory()[0]
        with warnings.catch_warnings(), pytest.raises(Stop):
            warnings.simplefilter("ignore")
            est.fit(frame, **columns)
        peak = tracemalloc.get_traced_memory()[1] - start
    finally:
        tracemalloc.stop()

    def predicted() -> int:
        counts = ("segment_rows", "visits", "covariates", "design_width")
        unit_rows = _memory.F8 * 4 * seen["units"] * seen["targets"]
        return _memory.longitudinal_nuisance_bytes(**{k: seen[k] for k in counts}) + unit_rows

    assert peak <= predicted() <= upper * peak, (peak, predicted())
    monkeypatch.setattr(_memory, "F8", 4)
    assert predicted() < peak


@pytest.mark.parametrize("covariates", [2, 50])
def test_the_memory_guard_bounds_the_measured_peak(
    covariates: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """X139 A7, B6: the prediction bounds the traced peak within 1.5x, whole and streamed.

    Every node walked whole is priced at four node states; streamed (no block kept, small
    blocks so each node has several) at one state per block in flight.  Mutation control
    (review N1): pricing the whole walk at one state per block, as the streamed walk is
    priced, falls below the whole walk's peak.
    """
    from cleverly.survival import _longitudinal_targeting as T

    if covariates == 2:  # one block of about the node's size
        peak, memory = _traced_guard_fit(covariates, None, monkeypatch)
        assert peak <= memory.whole <= 1.5 * peak, (peak, memory)
    # Small blocks, so each node has many: whole, then streamed.
    monkeypatch.setattr(T, "NODE_CELLS", 2**14)
    peak, memory = _traced_guard_fit(covariates, None, monkeypatch)
    assert memory.blocks > 4
    assert peak <= memory.whole <= 1.5 * peak, (peak, memory)
    assert memory.streamed + memory.kept_block < peak  # the N1 mutation fails the bound
    peak, memory = _traced_guard_fit(covariates, 0, monkeypatch)
    assert peak <= memory.streamed <= 1.5 * peak, (peak, memory)


def test_each_kept_block_costs_what_the_guard_prices(monkeypatch: pytest.MonkeyPatch) -> None:
    """X139 B6: keeping blocks between passes adds about ``kept_block`` each to the walk.

    The traced peak of the node walks with 100 of the largest node's blocks kept, less the
    peak with none, against 100 times the priced block (the walks' peaks: at ``n = 300`` the
    censoring products outweigh a streamed walk).  Mutation control: a kept block that also
    held its rebuilt copy would add about twice as much and fail the upper bound.
    """
    import tracemalloc

    from cleverly.survival import _longitudinal_stream as stream
    from cleverly.survival import _longitudinal_targeting as T

    monkeypatch.setattr(T, "NODE_CELLS", 2**14)
    walk_blocks = stream.walk_blocks
    peaks: list[int] = []

    def traced(*args: Any, **kwargs: Any) -> Any:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        out = walk_blocks(*args, **kwargs)
        peaks.append(tracemalloc.get_traced_memory()[1] - before)
        return out

    monkeypatch.setattr(stream, "walk_blocks", traced)
    walks = {}
    for resident in (0, 100):
        peaks.clear()
        _, memory = _traced_guard_fit(2, resident, monkeypatch)
        walks[resident] = max(peaks)
    assert memory.blocks > 100
    priced = 100 * memory.kept_block
    added = walks[100] - walks[0]
    assert 0.75 * priced <= added <= 1.5 * priced, (added, priced)


def test_a_walked_node_frees_its_grid_sized_state(
    frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """X139 B7: no node's ``(E, c, M)`` state outlives its soft outcome.

    Every pass kept each walked node's final state until the pass ended, and ``run`` kept the
    initial pass alive through the targeted pass. Mutation control: keep ``record`` in ``walks``
    unchanged and the earlier nodes' states are still alive at the next node's walk.
    """
    import gc
    import weakref

    from cleverly.survival import _longitudinal_targeting as T
    from cleverly.survival._memory import LongitudinalMemory

    # Every node walked whole (the spy reads ``walk_node``), whatever memory is free.
    monkeypatch.setattr(LongitudinalMemory, "resident", lambda self, budget: (None, self.whole))
    walk_node = T.walk_node
    states: list[weakref.ref[Any]] = []

    def watched(problem: Any, initial: Any, **kwargs: Any) -> Any:
        gc.collect()
        alive = [ref for ref in states if ref() is not None]
        assert not alive, f"{len(alive)} earlier node states still alive"
        record = walk_node(problem, initial, **kwargs)
        states.append(weakref.ref(record.state.exits))
        return record

    monkeypatch.setattr(T, "walk_node", watched)
    _fit(frame, max_iter=2)
    assert len(states) >= 4  # two regimes, an initial and a targeted pass each


def test_the_walk_frees_the_initial_fit_after_its_first_step(
    frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """X139 L4: the whole walk hands its initial fit over, and the walk lets it go.

    A wrapper of ``walk_node`` that holds its arguments (the L4 timing harness did) kept the
    initial fit alive as a fifth node state, 1.2x the guard's whole-walk price at n 2,000; the
    walk itself already freed it. This checks the handover contract wrappers rely on: the fit
    arrives in a list and is gone once a step is accepted. Mutation control: read the list
    without emptying it (``initial[0]`` in ``walk_node``) and the fit outlives the first step.
    """
    import gc
    import weakref

    from cleverly.survival import _longitudinal_targeting as T
    from cleverly.survival._memory import LongitudinalMemory

    monkeypatch.setattr(LongitudinalMemory, "resident", lambda self, budget: (None, self.whole))
    walk_node, direction = T.walk_node, T._direction
    seen: dict[str, Any] = {"directions": 0, "checked": 0}

    def watched(problem: Any, initial: Any, **kwargs: Any) -> Any:
        assert isinstance(initial, list), "the initial fit must be handed over"
        seen["initial"], seen["directions"] = weakref.ref(initial[0].exits), 0
        return walk_node(problem, initial, **kwargs)

    def directed(*args: Any, **kwargs: Any) -> Any:
        seen["directions"] += 1
        if seen["directions"] > 1:  # a step was accepted before this direction
            gc.collect()
            assert seen["initial"]() is None, "the initial fit outlived the first step"
            seen["checked"] += 1
        return direction(*args, **kwargs)

    monkeypatch.setattr(T, "walk_node", watched)
    monkeypatch.setattr(T, "_direction", directed)
    _fit(frame, max_iter=2)
    assert seen["checked"] >= 1


class _Exclusive:
    """Counts how many calls of user learners run at once (the learner lock keeps it at one)."""

    def __init__(self) -> None:
        import threading

        self.lock = threading.Lock()
        self.running = 0
        self.most = 0
        self.calls = 0

    def __enter__(self) -> None:
        with self.lock:
            self.running += 1
            self.calls += 1
            self.most = max(self.most, self.running)

    def __exit__(self, *exc: object) -> None:
        with self.lock:
            self.running -= 1


#: The concurrency counter of the user learners below; module level, as ``clone`` copies params.
_COUNTER = _Exclusive()


class _UserCox(BaseEstimator):
    """A user hazard learner (not a shipped class) that wraps a main-terms Cox model."""

    def fit(self, X: Any, time: Any, event: Any, entry: Any = None) -> Any:
        self.model_ = CoxHazard("main").fit(X, time, event, entry=entry)
        return self

    def cumulative_hazard(self, X: Any, times: Any) -> Any:
        with _COUNTER:
            return self.model_.cumulative_hazard(X, times)


class _UserContinuation(BaseEstimator):
    """A user continuation learner: a ridge regression of the soft fractions."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        from sklearn.linear_model import Ridge

        self.model_ = Ridge(alpha=1.0).fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X: Any) -> Any:
        with _COUNTER:
            return self.model_.predict(X)


@pytest.mark.parametrize("cross_fit", [False, True])
def test_kept_blocks_and_threads_do_not_change_a_bit(
    cross_fit: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """X139 B2: the whole result is the same for every count of kept blocks and ``n_jobs``.

    Small blocks (``NODE_CELLS`` lowered) give each node several, so the streamed walk rebuilds
    blocks, replays steps and takes ladders; one run takes ladders of one rung, so every
    rejection rejects the whole ladder and a second pass follows.  The cross-fitted case fits
    user learners for every hazard and the continuation (small continuation blocks, so the
    generic path makes several calls per block), and none of their calls overlaps on the block
    threads (review B1, finding 2).  Mutation controls (each fails here): replay skipping the
    last accepted step; ``ladder_decision`` replaced by taking the first rung; the sizing
    sweep's ``floor_cells`` counted on every build; the learner lock removed.
    """
    from cleverly.survival import _longitudinal_nuisance as N
    from cleverly.survival import _longitudinal_stream as stream
    from cleverly.survival import _longitudinal_targeting as T
    from cleverly.survival import longitudinal as L

    frame = simulate_ct(100 if cross_fit else 160, 5)
    monkeypatch.setattr(T, "NODE_CELLS", 2**14)
    seen: dict[str, Any] = {}
    run = L._Fit.run
    walk_blocks = stream.walk_blocks

    def counted(self: Any) -> Any:
        self.forced = (seen["resident"],)
        out = run(self)
        seen["replayed"], seen["passes"] = self.replayed, self.passes
        seen["floor"] = list(self.floor_cells)
        return out

    def walked(*args: Any, **kwargs: Any) -> Any:
        out = walk_blocks(*args, **kwargs)
        seen["halvings"] += out.walk.halvings
        return out

    monkeypatch.setattr(L._Fit, "run", counted)
    monkeypatch.setattr(stream, "walk_blocks", walked)
    counter = _COUNTER
    counter.calls = counter.most = 0
    settings: dict[str, Any] = {"cross_fit": cross_fit, "max_iter": 20}
    runs: list[tuple[int | None, int, int]] = [(None, 1, 4), (2, 1, 4), (0, 1, 4), (0, 4, 4)]
    runs += [(None, 4, 4), (0, 1, 1)]
    if cross_fit:
        monkeypatch.setattr(N, "CONTINUATION_CELLS", 2**15)
        user = _UserCox()
        settings.update(
            hazard_library=[user],
            visit_library=[user],
            censoring_library=[user],
            continuation_learner=_UserContinuation(),
        )
        runs = [(None, 1, 4), (0, 4, 4), (2, 4, 1)]
    results = {}
    for resident, jobs, ladder in runs:
        seen["resident"], seen["halvings"] = resident, 0
        monkeypatch.setattr(stream, "LADDER", ladder)
        fit = _fit(frame, n_jobs=jobs, **settings)
        results[(resident, jobs, ladder)] = (fit, seen["replayed"], seen["floor"], seen["halvings"])
    reference, _, floor, halvings = results[runs[0]]
    assert halvings > 0  # the fixture rejects steps, so the ladders' halving rule is exercised
    want = reference.to_frame()
    for key, (fit, replayed, counts, _) in results.items():
        got = fit.to_frame()
        pd.testing.assert_frame_equal(got, want, check_exact=True, obj=str(key))
        assert counts == floor, key
        if key[0] is not None:
            assert replayed > 0, key  # the replay ran: blocks were rebuilt after steps
    if cross_fit:
        assert counter.calls > 0
        assert counter.most == 1  # no two user-learner calls overlapped
    else:
        # One step per walk: the ladders are trimmed to the rungs the dense loop can reach,
        # and a walk whose step cap is spent ends without another ladder (review B2-1).
        short = {}
        for resident in (None, 0):
            seen["resident"], seen["halvings"] = resident, 0
            monkeypatch.setattr(stream, "LADDER", 4)
            short[resident] = _fit(frame, n_jobs=1, **{**settings, "max_iter": 1}).to_frame()
        pd.testing.assert_frame_equal(short[0], short[None], check_exact=True)


def test_the_memory_refusal_names_its_budget_and_the_default_ceiling(monkeypatch):
    """X171-F6: the default refusal names the cache ceiling, which bounds only the kept blocks."""
    from cleverly.survival import _memory

    monkeypatch.setattr(_memory, "available_memory", lambda: 2**20)
    with pytest.raises(_memory.ContinuousSurvivalMemoryError) as caught:
        _memory.check_longitudinal_memory(2**30, None)
    text = str(caught.value)
    assert "the memory available now" in text
    assert "the default ceiling of 2 GiB bounds only the blocks a walk keeps" in text
    assert caught.value.budget == 2**20
    with pytest.raises(_memory.ContinuousSurvivalMemoryError) as caught:
        _memory.check_longitudinal_memory(2**30, 2**20)
    assert "max_memory_bytes=1048576" in str(caught.value)
    assert "ceiling" not in str(caught.value)
    _memory.check_longitudinal_memory(2**20, 2**20)

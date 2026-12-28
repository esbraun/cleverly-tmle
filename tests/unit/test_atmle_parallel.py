"""Adaptive TMLE with ``n_jobs``: nuisance fits, selections and wide fold paths in worker
processes, bit for bit the serial fit (X141 F2 stage C)."""

from __future__ import annotations

import os
import pathlib
import tempfile
import time
from dataclasses import fields, replace
from typing import Any

import numpy as np
import pytest
from joblib import Parallel, delayed, parallel_config
from joblib.externals.loky import get_reusable_executor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly._warnings import collected
from cleverly._warnings import warn as cleverly_warn
from cleverly.estimators import atmle
from cleverly.estimators.atmle import SelectionBudget, fit_adaptive_tmle
from cleverly.learners._threads import thread_limit
from cleverly.learners.crossfit import Folds

BOUNDS = (0.01, 0.99)
GIB = 1024**3


def _draw(seed: int, n: int, p: int = 3, *, missing: bool = False) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, p))
    s = rng.binomial(1, 1 / (1 + np.exp(-w[:, 0])), n).astype(float)
    a = np.where(s == 1, rng.binomial(1, 0.5, n), rng.binomial(1, 0.3, n)).astype(float)
    y = 1 + w[:, 0] + 1.5 * a + (1 - s) * (0.5 + 0.5 * w[:, 1]) + rng.normal(size=n)
    data: dict[str, Any] = {"outcome": y, "treatment": a, "source": s, "covariates": w}
    if missing:
        observed = rng.uniform(size=n) < 0.85
        data["outcome"] = np.where(observed, y, np.nan)
        data["observed"] = observed
        data["missingness_learner"] = LogisticRegression()
    return data


def _fit(data: dict[str, Any], n_jobs: int, **options: Any) -> tuple[Any, list[Any]]:
    with thread_limit(1), collected() as records:
        fit = fit_adaptive_tmle(
            **data,
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            source_learner=LogisticRegression(),
            g_bounds=BOUNDS,
            n_jobs=n_jobs,
            max_memory_bytes=8 * GIB,
            **options,
        )
    return fit, [(r.category, r.message, r.count) for r in records]


def _assert_same(serial: Any, parallel: Any) -> None:
    for name in ("estimate", "std_error"):
        assert getattr(serial, name) == getattr(parallel, name)
    np.testing.assert_array_equal(serial.influence_curve, parallel.influence_curve)
    assert len(serial.working_models) == len(parallel.working_models)
    for one, two in zip(serial.working_models, parallel.working_models, strict=True):
        for model in ("effect", "bias"):
            first, second = getattr(one, model), getattr(two, model)
            assert first.penalty == second.penalty
            np.testing.assert_array_equal(first.selected, second.selected)
            np.testing.assert_array_equal(first.coef, second.coef)
            np.testing.assert_array_equal(first.risk, second.risk)


@pytest.mark.parametrize("missing", [False, True])
def test_selections_in_workers_are_the_serial_fit_bit_for_bit(missing: bool) -> None:
    data = _draw(3, 400, missing=missing)
    serial, serial_warnings = _fit(data, 1)
    parallel, parallel_warnings = _fit(data, 2)
    assert serial.parallel == ("serial", 1)
    # The route is recorded, so the test cannot pass on the serial route.
    assert parallel.parallel == ("selections", 2)
    _assert_same(serial, parallel)
    assert serial_warnings == parallel_warnings


def _measured_selection(*args: Any) -> Any:
    # Install the recorder in the worker, and restore it before the next job.
    grids = []
    original = atmle._RLoss.path

    def observed(problem: Any, grid: np.ndarray) -> Any:
        grids.append(grid.copy())
        return original(problem, grid)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(atmle._RLoss, "path", observed)
        result = atmle._selection_task(*args)
    return result, grids


@pytest.mark.parametrize("form", ["cv", "pooled"])
def test_parallel_penalty_paths_match_preview(monkeypatch: pytest.MonkeyPatch, form: str) -> None:
    from tests.unit.test_atmle_streamed import _planned_trial

    effect, method, _ = _planned_trial()
    method = replace(method, form=form)
    serial = effect.estimate(method=method).fit
    if form == "pooled":
        monkeypatch.setattr(atmle, "_PARALLEL_PATH_WIDTH", 1)
    method = method.with_overrides(n_jobs=2, threads_per_fit=1, max_memory_bytes=8 * GIB)
    note = " ".join(effect.planned_fits(method=method).notes)
    grids: list[np.ndarray] = []
    shipped = atmle._in_order
    original = atmle._RLoss.path

    def observed(problem: Any, grid: np.ndarray) -> Any:
        grids.append(grid.copy())
        return original(problem, grid)

    def measured(func: Any, payloads: Any, jobs: int) -> Any:
        if func is atmle._selection_task:
            results = shipped(_measured_selection, payloads, jobs)
            for _, paths in results:
                grids.extend(paths)
            return [value for value, _ in results]
        if func is atmle._fold_path:
            grids.extend(grid.copy() for _, grid in payloads)
            # A last batch of one can run locally. Count its grid only at dispatch.
            with monkeypatch.context() as patch:
                patch.setattr(atmle._RLoss, "path", original)
                return shipped(func, payloads, jobs)
        return shipped(func, payloads, jobs)

    monkeypatch.setattr(atmle, "_in_order", measured)
    monkeypatch.setattr(atmle._RLoss, "path", observed)
    fit = effect.estimate(method=method).fit
    assert fit.parallel == ("selections" if form == "cv" else "fold paths", 2)
    _assert_same(serial, fit)
    paths = iter(grids)
    for model in fit.working_models:
        for selected in (model.effect, model.bias):
            for _ in range(3):
                np.testing.assert_array_equal(next(paths), selected.grid)
            np.testing.assert_array_equal(
                next(paths), selected.grid[: np.argmin(selected.risk) + 1]
            )
    assert next(paths, None) is None
    assert f"at most {len(grids)} penalty paths" in note
    assert f"up to {max(map(len, grids))} penalties" in note


def test_kept_learners_do_not_depend_on_n_jobs() -> None:
    data = _draw(5, 300)
    serial, _ = _fit(data, 1, keep_learners=True)
    parallel, _ = _fit(data, 2, keep_learners=True)
    _assert_same(serial, parallel)
    one, two = serial.fitted_learners, parallel.fitted_learners
    assert one is not None and two is not None
    assert list(one) == list(two)
    for key in one:
        assert list(one[key]) == list(two[key])
        for label in one[key]:
            first, second = one[key][label], two[key][label]
            for name in ("coef_", "intercept_"):
                np.testing.assert_array_equal(
                    np.asarray(getattr(first, name)), np.asarray(getattr(second, name))
                )


def test_wide_fold_paths_in_workers_are_the_serial_fit_bit_for_bit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pooled form has one selection, so ``n_jobs`` runs its inner fold paths in
    workers once a problem reaches the width gate, lowered here (read in the parent)."""
    monkeypatch.setattr(atmle, "_PARALLEL_PATH_WIDTH", 20)
    data = _draw(7, 400)
    serial, serial_warnings = _fit(data, 1, form="pooled")
    rounds: list[int] = []
    shipped = atmle._in_order

    def counted(func: Any, payloads: Any, jobs: int) -> Any:
        rounds.append(len(payloads))
        return shipped(func, payloads, jobs)

    monkeypatch.setattr(atmle, "_in_order", counted)
    parallel, parallel_warnings = _fit(data, 2, form="pooled")
    assert parallel.parallel == ("fold paths", 2)
    # The fold paths did run in workers: rounds of two problems.
    assert rounds and max(rounds) == 2
    _assert_same(serial, parallel)
    assert serial_warnings == parallel_warnings


@pytest.fixture
def measured_map(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Measure task indices, returned arrays and the separate stacks of outer results."""
    totals: list[int] = []
    original = atmle.map_parallel

    def measure(func: Any, tasks: Any, **kwargs: Any) -> Any:
        results = original(func, tasks, **kwargs)
        if func is atmle._nuisance_task:
            total = 0
            for task, result in zip(tasks, results, strict=True):
                train, held, labels = task[2], task[3], task[-1]
                total += train.nbytes + held.nbytes
                for record in result:
                    for field in fields(record):
                        array = getattr(record, field.name)
                        if array is not None:
                            total += array.nbytes * (2 if len(labels) == 1 else 1)
            totals.append(total)
        return results

    monkeypatch.setattr(atmle, "map_parallel", measure)
    return totals


@pytest.mark.parametrize(("form", "folds"), [("cv", 3), ("pooled", 3), ("pooled", 1)])
@pytest.mark.parametrize("missing", [False, True])
def test_parallel_routes_count_retained_map_once(
    measured_map: list[int], form: atmle.Form, folds: int, missing: bool
) -> None:
    data = _draw(11, 301, missing=missing)
    fit, _ = _fit(data, 1, form=form, folds=Folds(np.arange(301) % folds, folds))
    (retained,) = measured_map
    w = data["covariates"]
    budget = atmle.selection_budget(w, fit.folds, form, None, 0, False, 5, missing=missing)
    isolated = replace(budget, retained_bytes=0)
    assert atmle._route_peak(budget, ("serial", 1), w, 5) == budget.peak_bytes
    for workers in (2, 3):
        for kind in ("fold paths", "selections") if form == "cv" else ("fold paths",):
            route = (kind, workers)
            standalone = atmle._route_peak(isolated, route, w, 5)
            assert atmle._route_peak(budget, route, w, 5) == standalone + retained
        dominant = replace(budget, peak_bytes=8 * GIB)
        assert atmle._route_peak(dominant, ("fold paths", workers), w, 5) == 8 * GIB + retained


def test_two_selections_fit_at_the_retained_memory_boundary(measured_map: list[int]) -> None:
    data = _draw(11, 301)
    fit, _ = _fit(data, 1)
    (retained,) = measured_map
    w = data["covariates"]
    budget = atmle.selection_budget(w, fit.folds, "cv", None, 0, False, 5, missing=False)
    payload = 8 * max(rows.size for rows in budget.rows) * (w.shape[1] + 12)
    peak = (len(budget.rows) + 4) * payload + 2 * (
        budget.peak_bytes + payload + atmle._WORKER_BYTES
    )
    limit = int(1.5 * (peak + retained))
    assert atmle._parallel_route(budget, 2, w, 5, limit) == ("selections", 2)
    assert atmle._parallel_route(budget, 2, w, 5, limit - 1) == ("serial", 1)


def _budget(rows: int, q_e: int, peak: int, count: int = 5) -> SelectionBudget:
    return SelectionBudget(
        tuple(np.arange(rows) for _ in range(count)),
        tuple(None for _ in range(count)),
        tuple((q_e, 2 * q_e) for _ in range(count)),
        peak,
        retained_bytes=0,
    )


def test_the_path_route_starts_at_the_width_gate() -> None:
    w = np.zeros((1, 3))
    gate = atmle._PARALLEL_PATH_WIDTH
    at = _budget(5_000, gate // 2, 1, count=1)
    below = _budget(5_000, gate // 2 - 1, 1, count=1)
    assert atmle._path_width(at) == gate
    assert atmle._parallel_route(at, 4, w, 5, 1 << 50) == ("fold paths", 4)
    assert atmle._parallel_route(below, 4, w, 5, 1 << 50) == ("serial", 1)


@pytest.mark.parametrize("count", [5, 1])
def test_workers_fall_with_the_budget_and_each_route_fits_it(count: int) -> None:
    """Five selections run whole in workers; one (the pooled form) runs its wide fold paths
    in workers. As the budget shrinks the worker count falls to one, never past the budget,
    and the refusal stays the serial one's."""
    w = np.zeros((1, 3))
    budget = _budget(20_000, 1_500, 600 * 1024**2, count=count)
    kind = "selections" if count > 1 else "fold paths"
    limits = [GIB * size for size in (40, 6, 4, 3, 2, 1)]
    routes = [atmle._parallel_route(budget, 4, w, 5, limit) for limit in limits]
    assert routes[0] == (kind, 4)
    assert routes[-1] == ("serial", 1)
    workers = [count for _, count in routes]
    assert workers == sorted(workers, reverse=True)
    assert len(set(workers)) >= 3
    for (route_kind, _), limit, route in zip(routes, limits, routes, strict=True):
        assert route_kind in (kind, "serial")
        if route_kind != "serial":
            assert atmle._BUDGET_FACTOR * atmle._route_peak(budget, route, w, 5) <= limit


def test_one_worker_never_starts_a_route() -> None:
    budget = _budget(20_000, 1_500, 600 * 1024**2)
    assert atmle._parallel_route(budget, 1, np.zeros((1, 3)), 5, None) == ("serial", 1)


def _slow_failure(index: int) -> int:
    cleverly_warn(f"task {index} ran", UserWarning)
    if index == 0:
        time.sleep(0.5)
        raise ValueError("first task")
    if index == 1:
        raise ValueError("second task")
    return index


def test_the_first_error_in_task_order_is_raised_with_the_warnings_before_it() -> None:
    """The second task fails first; the first task's error is raised, and only the warnings
    of the tasks up to it are recorded, as a serial loop would."""
    with collected() as records, pytest.raises(ValueError, match="first task"):
        atmle._in_order(_slow_failure, [(i,) for i in range(4)], 2)
    assert [r.message for r in records] == ["task 0 ran"]


def test_an_assembly_error_waits_for_the_earlier_folds_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In one round of three folds, fold 2's assembly fails and fold 0's path fails: the
    path error is raised, as the serial loop meets it first. Without the path failure the
    assembly error is raised. A thread backend lets the patches reach the tasks."""
    rng = np.random.default_rng(0)
    n, q = 300, 40
    columns = rng.normal(size=(n, q))
    multiplier = rng.uniform(0.2, 0.8, n)
    response = rng.normal(size=n)
    inner = np.arange(n) % 3
    monkeypatch.setattr(atmle, "_PARALLEL_PATH_WIDTH", 10)
    shipped_assemble = atmle._RLoss._assemble
    shipped_path = atmle._fold_path

    def assemble(self: Any, moments: Any, excluded: Any) -> None:
        if excluded == 2:
            raise ValueError("assembly of fold 2")
        shipped_assemble(self, moments, excluded)

    monkeypatch.setattr(atmle._RLoss, "_assemble", assemble)
    with parallel_config(backend="threading"):
        with pytest.raises(ValueError, match="assembly of fold 2"):
            atmle.select_working_model(columns, multiplier, response, 1, inner, workers=3)
        calls: list[int] = []

        def failing(problem: Any, grid: Any) -> Any:
            calls.append(1)
            if len(calls) == 1:
                time.sleep(0.2)
                raise ValueError("path of fold 0")
            return shipped_path(problem, grid)

        monkeypatch.setattr(atmle, "_fold_path", failing)
        with pytest.raises(ValueError, match="path of fold 0"):
            atmle.select_working_model(columns, multiplier, response, 1, inner, workers=3)


def _resident() -> int:
    for line in pathlib.Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise AssertionError("no VmRSS")


@pytest.mark.skipif(not pathlib.Path("/proc/self/status").exists(), reason="reads /proc")
def test_the_worker_base_is_at_least_a_fresh_worker() -> None:
    """:data:`atmle._WORKER_BYTES` covers a fresh worker's resident memory once it imports
    the package, and is not more than three times it (one-sided: a larger base only makes
    the guard cautious)."""

    with parallel_config(backend="loky"):
        pool = _pool_pids(2)
        sizes = [_status(pid, "VmRSS:") for pid in pool]
    assert max(sizes) <= atmle._WORKER_BYTES <= 3 * max(sizes)


def _pool_pids(jobs: int) -> list[int]:
    """Give loky a first task that imports the package on every fresh worker.

    Loky measures RSS growth from each worker's first completed task. With a PID-only
    task, importing the package during the fit can trigger its leak detector and retire a
    measured worker. The bound still charges the full worker peaks, including imports.
    """

    def ready(directory: str) -> int:
        import cleverly.estimators.atmle  # noqa: F401

        # Hold each task until every worker has one, even with uneven startup times.
        pid = os.getpid()
        markers = pathlib.Path(directory)
        (markers / str(pid)).touch()
        deadline = time.monotonic() + 60
        while len(list(markers.iterdir())) < jobs:
            if time.monotonic() >= deadline:
                raise AssertionError("loky workers did not all start")
            time.sleep(0.01)
        return pid

    get_reusable_executor().shutdown(wait=True)
    # Match the fit's pickle setting so its maps reuse these workers.
    with tempfile.TemporaryDirectory() as directory:
        runner = Parallel(n_jobs=jobs, max_nbytes=None, batch_size=1)
        pool = sorted(set(runner(delayed(ready)(directory) for _ in range(jobs))))
    assert len(pool) == jobs
    return pool


def _start_measurement(pool: list[int]) -> tuple[int, dict[int, int], dict[int, int]]:
    # Save transient import peaks before resetting the counters to check fit-time growth.
    startup = {pid: _peak_of(pid) for pid in pool}
    for pid in [*pool, "self"]:
        pathlib.Path(f"/proc/{pid}/clear_refs").write_text("5")
    return _resident(), startup, {pid: _peak_of(pid) for pid in pool}


def _worker_peaks(startup: dict[int, int], resting: dict[int, int]) -> dict[int, int]:
    # VmHWM retains even short-lived peaks. Require a final reading from every original PID.
    peaks = {pid: _peak_of(pid) for pid in resting}
    assert all(peaks[pid] >= resting[pid] for pid in resting)
    assert any(peaks[pid] > resting[pid] for pid in resting)
    return {pid: max(startup[pid], peaks[pid]) for pid in resting}


def _status(pid: int | str, key: str) -> int:
    """A ``/proc/<pid>/status`` field in bytes."""
    for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(key):
            return int(line.split()[1]) * 1024
    raise AssertionError(f"missing {key} for process {pid}")


def _peak_of(pid: int | str) -> int:
    return _status(pid, "VmHWM:")


def _phase_totals(
    ends: list[tuple[int, int]], start: int, peaks: dict[int, int]
) -> tuple[int, int]:
    """The two phases' bounds (:func:`_selection_end`)."""
    assert len(ends) == 1
    parent, held = ends[0]
    return parent - start + sum(peaks.values()), _peak_of("self") - start + held


def _selection_end(monkeypatch: pytest.MonkeyPatch, pool: list[int]) -> list[tuple[int, int]]:
    """Record, each time the fit's selection map returns, the parent's peak and the workers'
    summed resident sets; the list is empty until the fit runs.

    Adding the parent's peak over the whole fit to each worker's peak sums highs from phases
    that never overlap: the least-squares refit, the targeting and the inference run in the
    parent alone after the selections, when the workers are idle. So each phase is bounded on
    its own. Up to the end of the selections, the bound is the parent's peak then plus each
    worker's peak, which is what :func:`atmle._route_peak` predicts. After them, it is the
    parent's peak over the fit plus the workers' resident sets at the end of the selections,
    which no worker task raises again; this checks more than the prediction promises, the
    parent's later work beside the memory the idle workers keep.
    """
    ends: list[tuple[int, int]] = []
    shipped = atmle._in_order

    def recorded(func: Any, payloads: Any, jobs: int) -> Any:
        out = shipped(func, payloads, jobs)
        ends.append((_peak_of("self"), sum(_status(pid, "VmRSS:") for pid in pool)))
        return out

    monkeypatch.setattr(atmle, "_in_order", recorded)
    return ends


@pytest.mark.skipif(not pathlib.Path("/proc/self/clear_refs").exists(), reason="reads /proc")
def test_the_fold_path_term_covers_a_two_worker_solve() -> None:
    """At ``q = 1,200``, the fold-path route's prediction for two workers is not below the
    parent's peak above its start plus each worker's peak."""
    rng = np.random.default_rng(1)
    n, q = 1_500, 1_200
    columns = rng.normal(size=(n, q))
    multiplier = rng.uniform(0.2, 0.8, n)
    response = columns[:, :20] @ rng.normal(size=20) + rng.normal(size=n)
    inner = np.arange(n) % 5
    with parallel_config(backend="loky"):
        pool = _pool_pids(2)
        start, startup, resting = _start_measurement(pool)
        with thread_limit(1):
            atmle.select_working_model(columns, multiplier, response, 1, inner, workers=2)
        peaks = _worker_peaks(startup, resting)
    measured = _peak_of("self") - start + sum(peaks.values())
    budget = SelectionBudget((np.arange(n),), (None,), ((q, q),), 0, retained_bytes=0)
    predicted = atmle._route_peak(budget, ("fold paths", 2), np.zeros((1, 0)), 5)
    # The prediction's held rows count W; the problem here holds its columns instead.
    predicted += 8 * n * q
    assert measured <= predicted, (measured, predicted)


@pytest.mark.skipif(not pathlib.Path("/proc/self/clear_refs").exists(), reason="reads /proc")
def test_the_selection_term_covers_a_two_worker_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The selection route's prediction for two workers (:func:`atmle._route_peak`) is not
    below a two-worker CV fit's memory, the parent's growth above its start plus the workers',
    bounded in each phase as :func:`_selection_end` describes."""
    data = _draw(11, 3_000, p=6)
    with parallel_config(backend="loky"):
        pool = _pool_pids(2)
        start, startup, resting = _start_measurement(pool)
        ends = _selection_end(monkeypatch, pool)
        fit, _ = _fit(data, 2)
        peaks = _worker_peaks(startup, resting)
    assert fit.parallel == ("selections", 2)
    selection, later = _phase_totals(ends, start, peaks)
    split = fit.folds
    controls_only = not np.any((data["source"] == 0) & (data["treatment"] == 1))
    budget = atmle.selection_budget(
        data["covariates"], split, "cv", None, 0, bool(controls_only), 5, missing=False
    )
    predicted = atmle._route_peak(budget, ("selections", 2), data["covariates"], 5)
    assert max(selection, later) <= predicted, f"{selection=}, {later=}, {predicted=}"


def test_the_route_moves_from_selections_to_fold_paths_as_the_budget_shrinks() -> None:
    """On many rows the selections' payloads dominate, so a budget too small for two whole
    selections still holds wide fold paths in workers."""
    rows, p = 400_000, 20
    w = np.zeros((1, p))
    budget = SelectionBudget(
        tuple(np.arange(rows) for _ in range(5)),
        tuple(None for _ in range(5)),
        tuple((600, 1_200) for _ in range(5)),
        atmle._lasso_bytes(1_200, rows, p, 1_200, 5),
        # Five equal training sets of 400,000 imply 500,000 rows in all.
        retained_bytes=300_000_000,
    )
    routes = [atmle._parallel_route(budget, 4, w, 5, size * GIB) for size in (16, 4, 3, 1)]
    assert routes[0] == ("selections", 4)
    assert routes[1][0] == "selections"
    assert routes[2] == ("fold paths", 4)
    assert routes[3] == ("serial", 1)
    masked = replace(budget, retained_bytes=372_000_000)
    assert atmle._parallel_route(masked, 4, w, 5, 3 * GIB) == ("fold paths", 3)
    # A basis that cannot be pickled leaves only the fold paths.
    assert atmle._parallel_route(budget, 4, w, 5, 16 * GIB, shippable=False) == ("fold paths", 4)


@pytest.mark.parametrize(("width", "parallel"), [(29, False), (30, True)])
def test_the_width_gate_inside_the_selection(
    monkeypatch: pytest.MonkeyPatch, width: int, parallel: bool
) -> None:
    """A problem one column below the gate solves its fold paths here, one at the gate in
    workers, with the same selection."""
    monkeypatch.setattr(atmle, "_PARALLEL_PATH_WIDTH", 30)
    rng = np.random.default_rng(2)
    n = 300
    columns = np.column_stack([np.ones(n), rng.normal(size=(n, width - 1))])
    multiplier = rng.uniform(0.2, 0.8, n)
    response = columns[:, 1:4].sum(axis=1) * multiplier + rng.normal(size=n)
    inner = np.arange(n) % 3
    calls: list[int] = []
    shipped = atmle._in_order

    def counted(func: Any, payloads: Any, jobs: int) -> Any:
        calls.append(len(payloads))
        return shipped(func, payloads, jobs)

    with thread_limit(1):
        serial = atmle.select_working_model(columns, multiplier, response, 1, inner)
        monkeypatch.setattr(atmle, "_in_order", counted)
        chosen = atmle.select_working_model(columns, multiplier, response, 1, inner, workers=2)
    assert bool(calls) is parallel
    assert chosen.penalty == serial.penalty
    np.testing.assert_array_equal(chosen.coef, serial.coef)
    np.testing.assert_array_equal(chosen.risk, serial.risk)


class _TopRowBasis(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Squares of the covariates; its transform warns, and refuses on the rows of a
    selection that lacks the row with the largest first covariate."""

    def __init__(self, top: float = 0.0) -> None:
        self.top = top

    def fit(self, X: Any, y: Any = None) -> _TopRowBasis:
        self.has_top_ = bool(np.max(np.asarray(X)[:, 0]) >= self.top)
        return self

    def transform(self, X: Any) -> Any:
        x = np.asarray(X, dtype=float)
        if x.shape[0] > 1:
            cleverly_warn(f"a transform of {x.shape[0]} rows", UserWarning)
            if not self.has_top_:
                raise ValueError("this selection lacks the top row")
        return np.column_stack([x, x**2])


def test_a_refusing_cv_fit_fails_and_warns_as_the_serial_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End to end: the nuisance fits, then the selections up to the refusing one, warn in
    the serial order, and the same error is raised, at ``n_jobs`` 1 and 2."""
    data = _draw(13, 400)
    basis = _TopRowBasis(top=float(np.max(data["covariates"][:, 0])))
    outcomes = []
    rounds: list[int] = []
    shipped = atmle._in_order

    def counted(func: Any, payloads: Any, jobs: int) -> Any:
        rounds.append(len(payloads))
        return shipped(func, payloads, jobs)

    monkeypatch.setattr(atmle, "_in_order", counted)
    for jobs in (1, 2):
        with (
            thread_limit(1),
            collected() as records,
            pytest.raises(ValueError, match="lacks the top row"),
        ):
            fit_adaptive_tmle(
                **data,
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(),
                source_learner=LogisticRegression(),
                g_bounds=BOUNDS,
                n_jobs=jobs,
                max_memory_bytes=8 * GIB,
                basis=basis,
            )
        outcomes.append([(r.category, r.message, r.count) for r in records])
    assert outcomes[0] == outcomes[1]
    assert any("a transform of" in message for _, message, _ in outcomes[0])
    # The parallel fit sent its five selections to the workers.
    assert rounds == [5]


@pytest.mark.skipif(not pathlib.Path("/proc/self/clear_refs").exists(), reason="reads /proc")
def test_the_selection_term_covers_a_two_worker_fit_on_many_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where the rows dominate (a narrow additive basis on 60,000 rows), the selection route's
    prediction for two workers covers the parent's growth plus the workers' memory, bounded in
    each phase as :func:`_selection_end` describes."""
    from cleverly import WorkingBasis

    data = _draw(17, 60_000, p=4)
    basis = WorkingBasis(interactions=False)
    with parallel_config(backend="loky"):
        pool = _pool_pids(2)
        start, startup, resting = _start_measurement(pool)
        ends = _selection_end(monkeypatch, pool)
        fit, _ = _fit(data, 2, basis=basis)
        peaks = _worker_peaks(startup, resting)
    assert fit.parallel == ("selections", 2)
    selection, later = _phase_totals(ends, start, peaks)
    controls_only = not np.any((data["source"] == 0) & (data["treatment"] == 1))
    budget = atmle.selection_budget(
        data["covariates"], fit.folds, "cv", basis, 0, bool(controls_only), 5, missing=False
    )
    predicted = atmle._route_peak(budget, ("selections", 2), data["covariates"], 5)
    assert max(selection, later) <= predicted, f"{selection=}, {later=}, {predicted=}"

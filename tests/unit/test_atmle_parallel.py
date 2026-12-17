"""Adaptive TMLE with ``n_jobs``: nuisance fits, selections and wide fold paths in worker
processes, bit for bit the serial fit (X141 F2 stage C)."""

from __future__ import annotations

import contextlib
import os
import pathlib
import threading
import time
from typing import Any

import numpy as np
import pytest
from joblib import Parallel, delayed, parallel_config
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly._warnings import collected
from cleverly._warnings import warn as cleverly_warn
from cleverly.estimators import atmle
from cleverly.estimators.atmle import SelectionBudget, fit_adaptive_tmle
from cleverly.learners._threads import thread_limit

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
    parallel, parallel_warnings = _fit(data, 2, form="pooled")
    assert parallel.parallel == ("fold paths", 2)
    _assert_same(serial, parallel)
    assert serial_warnings == parallel_warnings


def _budget(rows: int, q_e: int, peak: int, count: int = 5) -> SelectionBudget:
    return SelectionBudget(
        tuple(np.arange(rows) for _ in range(count)),
        tuple(None for _ in range(count)),
        tuple((q_e, 2 * q_e) for _ in range(count)),
        peak,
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

    def measure() -> int:
        import cleverly.estimators.atmle  # noqa: F401

        return _resident()

    with parallel_config(backend="loky"):
        sizes = Parallel(n_jobs=2)(delayed(measure)() for _ in range(2))
    assert max(sizes) <= atmle._WORKER_BYTES <= 3 * max(sizes)


def _children() -> list[int]:
    me = str(os.getpid())
    found = []
    for status in pathlib.Path("/proc").glob("[0-9]*/status"):
        try:
            text = status.read_text()
        except OSError:
            continue
        for line in text.splitlines():
            if line.startswith("PPid:") and line.split()[1] == me:
                found.append(int(status.parent.name))
    return found


def _peak_of(pid: int | str) -> int:
    for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    return 0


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
        Parallel(n_jobs=2)(delayed(abs)(i) for i in range(2))  # start the pool
        for pid in [*_children(), "self"]:
            with contextlib.suppress(OSError):
                pathlib.Path(f"/proc/{pid}/clear_refs").write_text("5")
        start = _resident()
        peaks: dict[int, int] = {}
        done = threading.Event()

        def sample() -> None:
            while not done.is_set():
                for pid in _children():
                    with contextlib.suppress(OSError):
                        peaks[pid] = max(peaks.get(pid, 0), _peak_of(pid))
                time.sleep(0.05)

        watcher = threading.Thread(target=sample)
        watcher.start()
        try:
            with thread_limit(1):
                atmle.select_working_model(columns, multiplier, response, 1, inner, workers=2)
        finally:
            done.set()
            watcher.join()
    measured = _peak_of("self") - start + sum(peaks.values())
    budget = SelectionBudget((np.arange(n),), (None,), ((q, q),), 0)
    predicted = atmle._route_peak(budget, ("fold paths", 2), np.zeros((1, 0)), 5)
    # The prediction's held rows count W; the problem here holds its columns instead.
    predicted += 8 * n * q
    assert measured <= predicted, (measured, predicted)


@pytest.mark.skipif(not pathlib.Path("/proc/self/clear_refs").exists(), reason="reads /proc")
def test_the_selection_term_covers_a_two_worker_fit() -> None:
    """The selection route's prediction for two workers (:func:`atmle._route_peak`) is not
    below a two-worker CV fit's parent peak above its start plus each worker's peak."""
    data = _draw(11, 3_000, p=6)
    with parallel_config(backend="loky"):
        Parallel(n_jobs=2)(delayed(abs)(i) for i in range(2))  # start the pool
        for pid in [*_children(), "self"]:
            with contextlib.suppress(OSError):
                pathlib.Path(f"/proc/{pid}/clear_refs").write_text("5")
        start = _resident()
        peaks: dict[int, int] = {}
        done = threading.Event()

        def sample() -> None:
            while not done.is_set():
                for pid in _children():
                    with contextlib.suppress(OSError):
                        peaks[pid] = max(peaks.get(pid, 0), _peak_of(pid))
                time.sleep(0.05)

        watcher = threading.Thread(target=sample)
        watcher.start()
        try:
            fit, _ = _fit(data, 2)
        finally:
            done.set()
            watcher.join()
    assert fit.parallel == ("selections", 2)
    measured = _peak_of("self") - start + sum(peaks.values())
    split = fit.folds
    controls_only = not np.any((data["source"] == 0) & (data["treatment"] == 1))
    budget = atmle.selection_budget(
        data["covariates"], split, "cv", None, 0, bool(controls_only), 5
    )
    predicted = atmle._route_peak(budget, ("selections", 2), data["covariates"], 5)
    assert measured <= predicted, (measured, predicted)

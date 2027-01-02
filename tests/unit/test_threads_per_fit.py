"""Threads per fit are the user's: ``threads_per_fit`` and the thread-limit blocks (X136 A2).

The user sets two things: how many nuisance-model fits run at once (``n_jobs``) and how many
native threads each fit may use (``threads_per_fit``, a :func:`~cleverly.learners.thread_limit`
block, or the process default of :func:`~cleverly.learners.set_thread_limit`). The library
assumes neither. What is checked here:

* the setting resolves from an open block before the process default, so a block around a
  fit reaches every fit inside it, and leaves nothing behind;
* :func:`~cleverly.utils.parallel.map_parallel` hands the setting to each task, in a worker
  process and on a thread, and a task with no setting keeps joblib's per-worker share;
* an estimator's ``threads_per_fit`` reaches its fits, its workers and its refits, and its
  default ``None`` overrides neither the process default nor an enclosing block;
* every estimator that owns ``n_jobs``, and every method's runtime, carries the keyword;
* at an integer setting the results do not move with ``n_jobs``.

A spy learner logs the OpenMP thread count its calling thread sees in ``fit`` and
``predict`` to a file, so a fit in a worker process reports too. The count the tests set is
chosen at run time to differ from the machine's core count and from joblib's share at two
jobs, so a task that kept either one is seen.
"""

from __future__ import annotations

import ast
import functools
import inspect
import os
import pathlib
import threading
import time
from collections.abc import Iterator
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly import methods
from cleverly.estimators import TMLE
from cleverly.learners import _threads
from cleverly.learners._threads import (
    carries_threads,
    get_thread_limit,
    set_thread_limit,
    thread_limit,
)
from cleverly.utils.parallel import available_cpus, map_parallel

threadpoolctl = pytest.importorskip("threadpoolctl")

pytestmark = pytest.mark.filterwarnings("ignore")

SRC = pathlib.Path(cleverly.__file__).parent


def _openmp() -> int | None:
    """The OpenMP thread count of the calling thread, or ``None`` with no OpenMP loaded."""
    counts = [
        info["num_threads"]
        for info in threadpoolctl.threadpool_info()
        if info["user_api"] == "openmp"
    ]
    return counts[0] if counts else None


@functools.cache
def _count() -> int:
    """A thread count that is neither the core count nor joblib's share at two jobs."""
    cpus = available_cpus()
    return next(k for k in (3, 5, 6, 7) if k not in (cpus, max(1, cpus // 2)))


@pytest.fixture(autouse=True)
def _restore() -> Iterator[None]:
    limit = get_thread_limit()
    yield
    set_thread_limit(limit)
    assert _threads._STACK == []


@pytest.fixture(autouse=True)
def _no_inherited_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shares these tests expect divide the CPUs. An ``OMP_NUM_THREADS`` the test process
    inherits is a budget that ``thread_share`` divides instead, so it is cleared here."""
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)


@pytest.fixture(autouse=True)
def _needs_openmp() -> None:
    if _openmp() is None:  # pragma: no cover - every supported install loads scikit-learn's
        pytest.skip("no OpenMP pool visible to threadpoolctl")


# ------------------------------------------------------------------------------ spies


class _Logged:
    """Append the calling thread's OpenMP count to ``log`` at each fit and predict."""

    log: str

    def _note(self, step: str) -> None:
        with open(self.log, "a", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()} {threading.get_ident()} {step} {_openmp()}\n")


class SpyRegressor(_Logged, RegressorMixin, BaseEstimator):
    """A linear regression that logs its thread count; ``shift`` per thread moves its output."""

    def __init__(
        self, log: str = "", shift: float = 0.0, workers: pathlib.Path | None = None
    ) -> None:
        self.workers = workers
        self.log = log
        self.shift = shift

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> SpyRegressor:
        self._note("fit")
        if self.workers is not None:
            # One fast worker can otherwise finish all three folds while its peer starts.
            (self.workers / f"{os.getpid()}-{threading.get_ident()}").touch()
            deadline = time.monotonic() + 30
            while len(list(self.workers.iterdir())) < 2:
                if time.monotonic() >= deadline:
                    raise AssertionError("No second worker reached the outcome fit within 30s")
                time.sleep(0.01)
        self.model_ = LinearRegression().fit(X, y, sample_weight=sample_weight)
        self.threads_ = _openmp() or 0
        return self

    def predict(self, X: Any) -> Any:
        self._note("predict")
        return self.model_.predict(X) + self.shift * self.threads_


class SpyClassifier(_Logged, ClassifierMixin, BaseEstimator):
    """A logistic regression that logs its thread count."""

    def __init__(self, log: str = "") -> None:
        self.log = log

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> SpyClassifier:
        self._note("fit")
        self.model_ = LogisticRegression(max_iter=1000).fit(X, y, sample_weight=sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> Any:
        self._note("predict")
        return self.model_.predict_proba(X)

    def predict(self, X: Any) -> Any:
        return self.model_.predict(X)


def _seen(log: pathlib.Path) -> list[tuple[int, int, str, int]]:
    rows = [line.split() for line in log.read_text(encoding="utf-8").splitlines()]
    return [(int(pid), int(tid), step, int(count)) for pid, tid, step, count in rows]


def _counts(log: pathlib.Path) -> set[int]:
    return {count for *_, count in _seen(log)}


def _frame(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 2))
    a = rng.binomial(1, 1 / (1 + np.exp(-w[:, 0])))
    y = 0.5 * w[:, 0] - 0.3 * w[:, 1] + 0.5 * a + rng.normal(size=n)
    return pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})


def _tmle(log: pathlib.Path, shift: float = 0.0, **settings: Any) -> TMLE:
    return TMLE(
        outcome_learner=SpyRegressor(str(log), shift),
        treatment_learner=SpyClassifier(str(log)),
        n_folds=3,
        random_state=0,
        q_bounds=(-30.0, 30.0),
        **settings,
    )


def _fit(estimator: TMLE) -> Any:
    return estimator.fit(_frame(), outcome="Y", treatment="A", covariates=["W1", "W2"])


BACKENDS = [
    pytest.param(1, None, id="serial"),
    pytest.param(2, "loky", id="loky"),
    pytest.param(2, "threading", id="threading"),
]


def _backend(name: str | None) -> Any:
    return joblib.parallel_config(backend=name) if name else joblib.parallel_config()


# ------------------------------------------------------------------------------ resolution


def test_an_open_block_reaches_the_fits_inside_it() -> None:
    """Each fit enters ``thread_limit()``, which must read the block, not the default."""
    set_thread_limit(1)
    with thread_limit(_count()), thread_limit():
        assert get_thread_limit() == _count()
        assert _openmp() == _count()
    assert get_thread_limit() == 1


def test_the_process_default_reaches_a_new_thread_and_a_block_does_not() -> None:
    """``set_thread_limit`` writes the process default, a block only its own context."""
    seen: dict[str, int | None] = {}
    set_thread_limit(2)
    with thread_limit(_count()):
        worker = threading.Thread(target=lambda: seen.update(fresh=get_thread_limit()))
        worker.start()
        worker.join()
    assert seen["fresh"] == 2


def test_a_block_restores_the_setting_it_found() -> None:
    set_thread_limit(None)
    with thread_limit(_count()):
        pass
    assert get_thread_limit() is None
    with pytest.raises(RuntimeError), thread_limit(_count()):
        raise RuntimeError
    assert get_thread_limit() is None


def test_a_bad_count_is_refused() -> None:
    with pytest.raises(ValueError, match="positive integer"), thread_limit(0):
        pass
    with pytest.raises(ValueError, match="threads_per_fit"):
        TMLE(threads_per_fit=0)
    with pytest.raises(ValueError, match="threads_per_fit"):
        methods.Runtime(threads_per_fit=True)


# ------------------------------------------------------------------------------ tasks


def _task(_: int) -> tuple[int | None, int | None]:
    return get_thread_limit(), _openmp()


@pytest.mark.parametrize("require", [None, "sharedmem"], ids=["loky", "threads"])
def test_each_task_enters_the_callers_setting(require: str | None) -> None:
    set_thread_limit(1)
    with thread_limit(_count()):
        seen = map_parallel(_task, [0, 1, 2], n_jobs=2, require=require)
    assert seen == [(_count(), _count())] * 3


def test_with_no_setting_a_task_keeps_joblibs_share() -> None:
    """``None`` sets nothing of the library's own: a worker keeps joblib's cap, and a
    thread, which joblib does not cap, gets the same share."""
    set_thread_limit(None)
    share = max(1, available_cpus() // 2)
    assert {count for _, count in map_parallel(_task, [0, 1], n_jobs=2)} == {share}
    threads = map_parallel(_task, [0, 1], n_jobs=2, require="sharedmem")
    assert threads == [(share, share)] * 2


# ------------------------------------------------------------------------------ estimators


@pytest.mark.parametrize(("jobs", "backend"), BACKENDS)
def test_an_estimators_count_reaches_every_fit(
    jobs: int, backend: str | None, tmp_path: pathlib.Path
) -> None:
    log = tmp_path / "threads.log"
    set_thread_limit(1)
    estimator = _tmle(log, threads_per_fit=_count(), n_jobs=jobs)
    if jobs > 1:
        workers = tmp_path / "workers"
        workers.mkdir()
        estimator.outcome_learner.set_params(workers=workers)
    with _backend(backend):
        _fit(estimator)
    assert _counts(log) == {_count()}
    if jobs > 1:
        assert len({(pid, tid) for pid, tid, *_ in _seen(log)}) > 1, "nothing ran in parallel"


@pytest.mark.parametrize(("jobs", "backend"), BACKENDS)
def test_an_estimators_default_inherits_the_process_default(
    jobs: int, backend: str | None, tmp_path: pathlib.Path
) -> None:
    log = tmp_path / "threads.log"
    set_thread_limit(_count())
    with _backend(backend):
        _fit(_tmle(log, n_jobs=jobs))
    assert _counts(log) == {_count()}


def test_an_estimators_default_inherits_an_enclosing_block(tmp_path: pathlib.Path) -> None:
    log = tmp_path / "threads.log"
    set_thread_limit(1)
    with thread_limit(_count()):
        _fit(_tmle(log, n_jobs=2))
    assert _counts(log) == {_count()}


def test_a_refit_carries_the_count(tmp_path: pathlib.Path) -> None:
    """A refit runs after the fit returns, outside any block the fit opened."""
    set_thread_limit(1)
    result = _fit(_tmle(tmp_path / "fit.log", threads_per_fit=_count())).single()
    log = tmp_path / "refit.log"
    estimator = result.estimator
    for learner in (estimator.outcome_learner, estimator.treatment_learner):
        learner.set_params(log=str(log))
    estimator.refit(result.data, random_state=1)
    assert _counts(log) == {_count()}


@pytest.mark.parametrize(
    ("jobs", "backend"), [p for p in BACKENDS if p.id != "serial"], ids=["loky", "threading"]
)
def test_an_integer_count_gives_the_same_bits_at_any_jobs(
    jobs: int, backend: str | None, tmp_path: pathlib.Path
) -> None:
    """The spy's output moves with its thread count, so a task that ran at any other count
    than the one set would move the estimate."""

    def estimate(jobs: int, backend: str | None) -> float:
        with _backend(backend):
            fit = _fit(_tmle(tmp_path / "x.log", 1e-3, threads_per_fit=2, n_jobs=jobs))
        return float(fit.single().estimates["ate"].psi)

    set_thread_limit(None)
    assert estimate(jobs, backend) == estimate(1, None)


def test_with_no_count_the_witness_can_move(tmp_path: pathlib.Path) -> None:
    """The control of the test above: with nothing set, a worker keeps joblib's share and
    the parent its own pools, so the same thread-sensitive fit gives other bits."""
    if available_cpus() < 2:  # pragma: no cover
        pytest.skip("one core: joblib's share is the parent's count")
    set_thread_limit(None)
    serial = _fit(_tmle(tmp_path / "x.log", 1e-3, n_jobs=1)).single().estimates["ate"].psi
    loky = _fit(_tmle(tmp_path / "x.log", 1e-3, n_jobs=2)).single().estimates["ate"].psi
    assert serial != loky


# ------------------------------------------------------------------------------ coverage


def _owners() -> Iterator[tuple[str, str]]:
    """Every class under ``src/cleverly`` whose constructor takes ``n_jobs``."""
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    names = {arg.arg for arg in [*item.args.args, *item.args.kwonlyargs]}
                    if "n_jobs" in names:
                        yield path.relative_to(SRC).as_posix(), node.name


#: Classes whose ``n_jobs`` is not a fit's: the ensemble's own fan-out, and the study runner.
NOT_FITS = {"SuperLearner", "CoverageStudy"}


def test_every_estimator_that_owns_n_jobs_takes_threads_per_fit() -> None:
    owners = [(path, name) for path, name in _owners() if name not in NOT_FITS]
    assert len(owners) >= 13
    missing = []
    for path, name in owners:
        module = __import__("cleverly." + path[:-3].replace("/", "."), fromlist=[name])
        if "threads_per_fit" not in inspect.signature(getattr(module, name)).parameters:
            missing.append(f"{path}:{name}")
    assert missing == []


def _estimators() -> list[type]:
    from cleverly.estimators import DoseResponseTMLE, MediationTMLE
    from cleverly.longitudinal.blip import BlipProjection
    from cleverly.longitudinal.estimator import _SequentialEstimator
    from cleverly.longitudinal.structural import StructuralNestedMean
    from cleverly.survival import ContinuousLongitudinalTMLE, ContinuousSurvivalTMLE

    return [
        TMLE,
        DoseResponseTMLE,
        MediationTMLE,
        _SequentialEstimator,
        StructuralNestedMean,
        BlipProjection,
        ContinuousSurvivalTMLE,
        ContinuousLongitudinalTMLE,
    ]


@pytest.mark.parametrize("owner", _estimators(), ids=lambda cls: cls.__name__)
def test_every_fit_and_refit_runs_under_the_count(owner: type) -> None:
    """``fit`` and every refit entry point carry the estimator's count (the refits run after
    the fit returned, outside its block)."""
    entries = [
        name
        for name in (
            "fit",
            "refit",
            "_planned_refit",
            "_refit_estimator",
            "_replicate_refit",
            "_jackknife",
            "_fit_levels",
        )
        if name in vars(owner)
    ]
    assert "fit" in entries
    bare = [name for name in entries if not _wrapped_by_carries(vars(owner)[name])]
    assert bare == []


def _wrapped_by_carries(function: Any) -> bool:
    while function is not None:
        if getattr(function, "carries_threads", False):
            return True
        function = getattr(function, "__wrapped__", None)
    return False


def test_the_decorator_opens_no_block_for_none() -> None:
    class Owner:
        threads_per_fit: int | None = None

        @carries_threads
        def fit(self) -> int | None:
            return get_thread_limit()

    set_thread_limit(2)
    with thread_limit(_count()):
        assert Owner().fit() == _count()
    owner = Owner()
    owner.threads_per_fit = 4
    assert owner.fit() == 4


def _method_classes() -> list[type]:
    return [
        value
        for name, value in vars(methods).items()
        if inspect.isclass(value)
        and name.endswith("Method")
        and not name.startswith("_")
        and hasattr(value, "estimator_kwargs")
        and not inspect.isabstract(value)
        and value is not methods.EstimationMethod
    ]


@pytest.mark.parametrize("method", _method_classes(), ids=lambda cls: cls.__name__)
def test_every_methods_runtime_hands_on_the_count(method: type) -> None:
    configured = method().with_overrides(threads_per_fit=_count())
    handed = []
    for longitudinal in (False, True):
        try:
            handed.append(configured.estimator_kwargs(longitudinal=longitudinal))
        except cleverly.exceptions.MethodConfigurationError:
            continue
    assert handed
    assert all(kwargs["threads_per_fit"] == _count() for kwargs in handed)


# ------------------------------------------------------------------------------ the default library


def _regression(n: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    return x, x[:, 0] - 0.5 * x[:, 1] ** 2 + rng.normal(size=n)


@pytest.fixture
def forest_jobs(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The ``n_jobs`` every random forest and lasso path fit with, in this process."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LassoCV

    seen: list[Any] = []
    for cls in (RandomForestRegressor, LassoCV):
        original = cls.fit

        def fit(self: Any, *args: Any, _original: Any = original, **kwargs: Any) -> Any:
            seen.append((type(self).__name__, self.n_jobs))
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(cls, "fit", fit)
    return seen


def _ensemble(library: Any = None) -> Any:
    from cleverly.learners import SuperLearner

    return SuperLearner(library=library, task="regression", n_folds=2, random_state=0)


def test_the_default_librarys_forests_and_penalties_follow_an_integer_count(
    forest_jobs: list[Any],
) -> None:
    from cleverly.learners._fitting import fit_learner

    x, y = _regression()
    template = _ensemble()
    with thread_limit(_count()):
        fitted = fit_learner(template, x, y)
    assert forest_jobs and {jobs for _, jobs in forest_jobs} == {_count()}
    # Back to their own values before anything predicts, and the template never moved.
    fitted_forests = [
        model
        for model in fitted.fitted_learners_
        if type(model).__name__ == "RandomForestRegressor"
    ]
    assert [model.n_jobs for model in fitted_forests] == [1]
    assert template.library is None


def test_with_no_count_the_default_library_keeps_its_own(forest_jobs: list[Any]) -> None:
    from cleverly.learners._fitting import fit_learner

    x, y = _regression()
    with thread_limit(None):
        fit_learner(_ensemble(), x, y)
    assert set(forest_jobs) == {("RandomForestRegressor", 1), ("LassoCV", None)}


def test_a_library_the_user_wrote_keeps_its_own_even_equal_to_the_default(
    forest_jobs: list[Any],
) -> None:
    from cleverly.learners._fitting import fit_learner
    from cleverly.learners.library import default_library

    x, y = _regression()
    written = default_library("regression", random_state=0)
    with thread_limit(_count()):
        fit_learner(_ensemble(written), x, y)
    assert set(forest_jobs) == {("RandomForestRegressor", 1), ("LassoCV", None)}


def test_the_ratio_routes_library_is_still_the_default() -> None:
    from cleverly.learners import SuperLearner
    from cleverly.learners.library import DefaultLibrary, ratio_library

    built = ratio_library(SuperLearner(task="classification", random_state=0), ["D"], [])
    assert isinstance(built.library, DefaultLibrary)
    assert built._follows_threads()
    from sklearn.base import clone

    assert isinstance(clone(built).library, DefaultLibrary)


def test_following_the_count_moves_no_prediction() -> None:
    """A forest and a lasso path give the same model at any ``n_jobs``; the forest then
    predicts on one thread, since several sum its trees in completion order.

    Both sides run under the same native thread count, so only ``n_jobs`` differs: the
    default library follows the count, and the same library written out keeps its own
    ``n_jobs`` (``1`` for the forest, ``None`` for the lasso path).  Comparing a fit at one
    native thread with a fit at several would also read the gradient-boosting candidate's
    threaded reductions, which can move the last bit on some runners and are not what
    following the count changes.
    """
    from cleverly.learners._fitting import fit_learner
    from cleverly.learners.library import default_library

    x, y = _regression()
    written = default_library("regression", random_state=0)
    with thread_limit(_count()):
        own = fit_learner(_ensemble(written), x, y)
        followed = [fit_learner(_ensemble(), x, y) for _ in range(2)]
        one = own.predict(x)
        repeats = [fit.predict(x) for fit in followed]
    for many in repeats:
        np.testing.assert_array_equal(many, one)


def test_the_provenance_records_the_count(tmp_path: pathlib.Path) -> None:
    set_thread_limit(None)
    counted = _fit(_tmle(tmp_path / "x.log", threads_per_fit=_count())).single()
    assert counted.provenance.threads_per_fit == _count()
    assert _fit(_tmle(tmp_path / "x.log")).single().provenance.threads_per_fit is None
    assert counted.provenance.to_dict()["threads_per_fit"] == _count()


# ------------------------------------------------------------------------------ other routes


@pytest.fixture
def settings_at_fit(monkeypatch: pytest.MonkeyPatch) -> list[int | None]:
    """The thread setting in force at every learner fit in this process, whatever the learner."""
    from cleverly.learners import _fitting

    seen: list[int | None] = []
    original = _fitting.note_learner_fit

    def noted() -> None:
        seen.append(get_thread_limit())
        original()

    monkeypatch.setattr(_fitting, "note_learner_fit", noted)
    return seen


def _study_route(name: str, threads: int) -> Any:
    from . import test_planned_fits as routes

    effect, method, settings = routes.STUDY_ROUTES[name]
    values = settings()
    named = values.pop("method", method)
    if named is None or isinstance(named, str):
        return effect().estimate(named, **values, threads_per_fit=threads)
    return effect().estimate(named.with_overrides(threads_per_fit=threads), **values)


def test_a_trial_effect_and_its_refit_carry_the_count(settings_at_fit: list[Any]) -> None:
    from cleverly.estimators.atmle_result import refit_trial_effect

    set_thread_limit(1)
    result = _study_route("atmle_cv", _count())
    assert settings_at_fit and set(settings_at_fit) == {_count()}
    settings_at_fit.clear()
    refit_trial_effect(result, random_state=1)
    assert settings_at_fit and set(settings_at_fit) == {_count()}


def test_the_ep_learners_final_stage_carries_the_count(settings_at_fit: list[Any]) -> None:
    set_thread_limit(1)
    _study_route("ep_cv", _count())
    assert settings_at_fit and set(settings_at_fit) == {_count()}


def test_a_mediation_fit_and_its_refit_carry_the_count(settings_at_fit: list[Any]) -> None:
    from cleverly.estimators import MediationTMLE

    from ._mediation_support import oracle_learners
    from .test_mediation_exact import _data

    set_thread_limit(1)
    estimator = MediationTMLE(
        functional="natural",
        cross_fit=True,
        n_folds=2,
        random_state=0,
        g_bounds=1e-6,
        threads_per_fit=_count(),
        **oracle_learners(),
    )
    estimator.fit(_data("no_z"))
    assert settings_at_fit and set(settings_at_fit) == {_count()}
    settings_at_fit.clear()
    estimator.refit(_data("no_z"), random_state=1)
    assert settings_at_fit and set(settings_at_fit) == {_count()}


def _survival(log: pathlib.Path, **settings: Any) -> Any:
    from cleverly.survival import ContinuousSurvivalTMLE, CoxHazard

    from .test_continuous_survival_refute import _frame as survival_frame

    estimator = ContinuousSurvivalTMLE(
        [1.0, 2.0],
        cross_fit=True,
        n_folds=2,
        hazard_library=[CoxHazard("main")],
        censoring_library=[CoxHazard("main")],
        treatment_learner=SpyClassifier(str(log)),
        random_state=0,
        **settings,
    )
    return estimator.fit(
        survival_frame(n=300), time="time", event="event", treatment="A", baseline=["W"]
    )


def test_the_continuous_time_jobs_and_bootstrap_carry_the_count(tmp_path: pathlib.Path) -> None:
    log = tmp_path / "threads.log"
    set_thread_limit(1)
    _survival(log, n_jobs=2, n_bootstrap=2, threads_per_fit=_count())
    assert _counts(log) == {_count()}
    assert len({pid for pid, *_ in _seen(log)}) > 1, "no bootstrap worker reported"


def test_with_no_count_the_continuous_time_jobs_take_a_share(tmp_path: pathlib.Path) -> None:
    """Its jobs run on threads of the fit's process, which joblib does not cap."""
    log = tmp_path / "threads.log"
    set_thread_limit(None)
    _survival(log, n_jobs=2)
    assert _counts(log) == {max(1, available_cpus() // 2)}


def test_a_block_thread_takes_a_share_when_nothing_is_set() -> None:
    """A walk block runs in a copy of the caller's context, so the fits and predictions inside
    it read the caller's setting; with none set, each block thread takes its share."""
    from cleverly.survival._chunked import for_blocks

    seen: dict[int, Any] = {}
    set_thread_limit(None)
    for_blocks(4, lambda k: (get_thread_limit(), _openmp()), seen.__setitem__, n_jobs=2)
    share = max(1, available_cpus() // 2)
    assert set(seen.values()) == {(share, share)}
    with thread_limit(_count()):
        for_blocks(4, lambda k: get_thread_limit(), seen.__setitem__, n_jobs=2)
    assert set(seen.values()) == {_count()}


@pytest.mark.parametrize("prediction", [None, 1])
def test_catboost_prediction_example(
    monkeypatch: pytest.MonkeyPatch, prediction: int | None
) -> None:
    import sys
    from types import SimpleNamespace

    from sklearn.base import clone

    page = (SRC.parents[1] / "docs/user-guide/run-time-and-memory.md").read_text(encoding="utf8")
    example = next(
        block.split("```")[0]
        for block in page.split("```python")[1:]
        if "class BinaryCatBoost" in block
    )
    namespace: dict[str, Any] = {}
    exec(example, namespace)
    calls: list[tuple[Any, Any, Any]] = []
    models: list[Any] = []

    class Backend:
        def __init__(self, **options: Any) -> None:
            assert options["thread_count"] == 1 and options["random_seed"] == 17
            models.append(self)

        def fit(self, x: Any, y: Any, sample_weight: Any) -> None:
            self.classes_ = np.array([1, 0])
            assert get_thread_limit() == 1
            assert sample_weight is not None and len(sample_weight) == len(y)

        def predict_proba(self, x: Any, **kw: Any) -> Any:
            assert get_thread_limit() == 1
            calls.append((self, x, kw))
            return np.tile([0.4, 0.6], (len(x), 1))

    monkeypatch.setitem(sys.modules, "catboost", SimpleNamespace(CatBoostClassifier=Backend))
    adapter = namespace["BinaryCatBoost"](prediction_threads=prediction, random_state=17)
    frame = _frame()
    frame["wt"] = np.linspace(1, 2, len(frame))
    TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=clone(adapter),
        n_folds=3,
        random_state=0,
        q_bounds=(-30.0, 30.0),
        threads_per_fit=1,
        estimands=["ate"],
    ).fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2"], weights="wt")
    assert len(models) == len(calls) == 3
    assert {id(m) for m, _, _ in calls} == {id(m) for m in models}
    assert all(
        kw == ({} if prediction is None else {"thread_count": prediction}) for _, _, kw in calls
    )
    model, matrix, _ = calls[-1]
    with thread_limit(1):
        np.testing.assert_array_equal(
            model.predict_proba(matrix), model.predict_proba(matrix, thread_count=1)
        )
        fitted = clone(adapter).fit(
            matrix, np.arange(len(matrix)) % 2, sample_weight=np.ones(len(matrix))
        )
        np.testing.assert_array_equal(fitted.classes_, [1, 0])
    assert [kw for _, _, kw in calls[3:]] == [{}, {"thread_count": 1}]


def test_overlapping_torch_fits_restore_torchs_count_once(monkeypatch):
    import sys

    from cleverly.learners.torch._core import fit_threads
    from tests.unit.test_thread_limit import Torch, fresh

    torch = Torch()
    torch.set_num_threads(4)
    monkeypatch.setitem(sys.modules, "torch", torch)
    with thread_limit(2):
        with fit_threads(torch), fit_threads(torch):
            assert torch.pair() == (2, 2)
        assert torch.pair() == (2, 2)
    assert torch.pair() == fresh(torch.pair) == (4, 4)


def test_late_pool_oracle(monkeypatch, tmp_path):
    import sys
    import warnings

    from tests.unit.test_thread_limit import Pool, Torch

    early, late = Pool("libgomp", 6), Pool("libgomp", 4)
    pools = [early]

    class Controller(threadpoolctl.ThreadpoolController):
        def __init__(self):
            self.lib_controllers = pools.copy()

    monkeypatch.setattr(_threads, "_ThreadpoolController", Controller)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    _threads.refresh_thread_pools()
    _threads._controller()
    pools.append(late)

    def run(read):
        monkeypatch.setattr(sys.modules[__name__], "_openmp", read)
        est = _tmle(tmp_path / "log", 0.04, threads_per_fit=2, n_jobs=1)
        est.n_folds = 5
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = _fit(est).single()
        e = r.estimates["ate"]
        assert not caught and not r.fit_warnings and e.support.label == "supported"
        assert (early.num_threads, late.num_threads) == (6, 4)
        return np.r_[e.psi, e.variance, e.ci, e.influence_curve]

    stale = run(late.get_num_threads)
    truth = run(lambda: 2)
    assert abs(stale[0] - truth[0]) > 0.01
    monkeypatch.setitem(sys.modules, "torch", Torch())
    np.testing.assert_allclose(run(late.get_num_threads), truth, rtol=1e-10, atol=1e-12)
    _threads.refresh_thread_pools()
    np.testing.assert_allclose(run(late.get_num_threads), truth, rtol=1e-10, atol=1e-12)


def test_all_native_handles(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    def counts():
        return {
            p["filepath"]: p["num_threads"]
            for p in threadpoolctl.threadpool_info()
            if isinstance(p["num_threads"], int) and p["num_threads"] > 0
        }

    before = counts()
    seen = set()

    def note(_, step):
        assert counts() == dict.fromkeys(before, 2)
        seen.add(step)

    monkeypatch.setattr(_Logged, "_note", note)
    _threads.refresh_thread_pools()
    est = _tmle(tmp_path / "log", threads_per_fit=2, n_jobs=1)
    est.n_folds = 5
    _fit(est)
    assert seen == {"fit", "predict"} and counts() == before

    def worker(n):
        original = counts()
        with thread_limit(n):
            assert counts() == dict.fromkeys(original, n)
        assert counts() == original

    with ThreadPoolExecutor(1) as executor:
        list(executor.map(worker, [2, 3]))
    assert counts() == before


@pytest.mark.parametrize("fails", [False, True])
def test_fit_overlap(monkeypatch, tmp_path, fails):
    from concurrent.futures import ThreadPoolExecutor

    from tests.unit.test_thread_limit import Pool, StubController

    first, second, done = [threading.Event() for _ in range(3)]
    state = threading.local()
    pools = [Pool("libgomp", 6), Pool("libomp", 4)]
    monkeypatch.setattr(_threads, "_ThreadpoolController", lambda: StubController(pools))
    _threads.refresh_thread_pools()

    def fit(n):
        est = _tmle(tmp_path / "log", threads_per_fit=n, n_jobs=1)
        est.n_folds = 5
        return _fit(est).single().estimates["ate"].psi

    def note(_, step):
        assert all(p.num_threads == state.n for p in pools)
        if state.started:
            return
        state.started = True
        if state.n == 2:
            first.set()
            assert second.wait(20)
            if fails:
                raise ArithmeticError("fit failure")
            state.n = 1
            try:
                fit(1)
            finally:
                state.n = 2
            assert all(p.num_threads == 2 for p in pools)
        else:
            second.set()
            assert done.wait(20)

    monkeypatch.setattr(_Logged, "_note", note)

    def worker(n):
        if n == 3:
            assert first.wait(20)
        state.started = False
        state.n = n
        pools[0].set_num_threads(n + 5)
        pools[1].set_num_threads(n + 7)
        try:
            if fails and n == 2:
                with pytest.raises(ArithmeticError, match="fit failure"):
                    fit(n)
            else:
                assert np.isfinite(fit(n))
        finally:
            if n == 2:
                done.set()
        assert [p.num_threads for p in pools] == [n + 5, n + 7]

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(worker, [2, 3]))


@pytest.mark.parametrize("mode", ["late", "early", "writer"])
def test_torch_in_learner(monkeypatch, tmp_path, mode):
    import sys

    from tests.unit.test_thread_limit import Torch

    m = Torch()
    m.set_num_threads(4)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    if mode != "late":
        monkeypatch.setitem(sys.modules, "torch", m)
    seen = []

    def note(self, step):
        if isinstance(self, SpyRegressor):
            if step == "fit":
                monkeypatch.setitem(sys.modules, "torch", m)
                seen.append(m.pair())
                if mode == "writer":
                    m.set_num_threads(4)
            else:
                assert m.pair() == (1, 1)

    monkeypatch.setattr(_Logged, "_note", note)
    est = _tmle(tmp_path / "log", threads_per_fit=1, n_jobs=1)
    est.n_folds = 5
    for i in range(2):
        seen.clear()
        _fit(est)
        first = 4 if mode == "late" and i == 0 else 1
        assert seen == [(first, first)] + [(1, 1)] * 4
        assert m.pair() == (4, 4)

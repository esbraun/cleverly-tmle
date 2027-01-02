"""The default learner library's cost, stated before a fit runs (X138 part A).

An engine's ``fit`` that may resolve a learner to the default library is wrapped in
:func:`cost_checked`.  Before its first learner, the outermost such fit counts its own fits
with the engine's ``planned_fits`` step on the same arguments if that needs no extra
call into user code. When the default library's priced fits would take over :data:`LINE_HOURS`
of wall time with all available cores busy, a :class:`~cleverly.exceptions.CostWarning`
states the cost and names cheaper options.
The warning is not recorded on the result, and the check changes no number:
the plan step runs with warnings silenced and global random states restored. The fit
itself reports data and configuration errors.

A fit nested inside another (a bootstrap replicate, a subclass's ``super().fit``, a
candidate of :func:`~cleverly.rank_exposures`) skips the check, because the outer plan already
counts it.  A refit of a fitted result (:func:`nested`, on every engine's ``refit``: the
refutation and learner-assessment replicates) skips it too: the fit it repeats was checked.
:func:`cleverly.utils.parallel.map_parallel` carries the mark into its tasks
(:func:`carry_mark`), so a replicate in a worker process skips too.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import inspect
import os
import random
import sys
import weakref
from abc import ABCMeta
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from ._planned_fits import PlannedFits

F = TypeVar("F", bound=Callable[..., Any])

#: The best-case wall time, in hours, over which a fit warns.
LINE_HOURS = 1.0

_IN_FIT: ContextVar[bool] = ContextVar("cleverly_cost_checked_fit", default=False)


def in_fit() -> bool:
    """Whether a cost-checked fit is already running in this context."""
    return _IN_FIT.get()


@contextmanager
def marked() -> Iterator[None]:
    """Mark the block as inside a cost-checked fit, so a fit inside it skips the check."""
    token = _IN_FIT.set(True)
    try:
        yield
    finally:
        _IN_FIT.reset(token)


def _run_marked(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    with marked():
        return func(*args, **kwargs)


def carry_mark(func: Callable[..., Any]) -> Callable[..., Any]:
    """``func``, marked as inside a fit when the caller is, for a task run elsewhere.

    Parameters
    ----------
    func : callable
        A task :func:`~cleverly.utils.parallel.map_parallel` runs in a worker, which does
        not see this context.

    Returns
    -------
    callable
        ``func`` itself outside a fit; otherwise a picklable wrapper that enters
        :func:`marked` around it.
    """
    if not in_fit():
        return func
    return functools.partial(_run_marked, func)


def fit_cores(estimator: Any) -> int:
    """The cores a fit may keep busy: the machine's, capped by its thread settings.

    With ``threads_per_fit`` set, at most ``threads_per_fit x n_jobs``; without it, every
    CPU the process may use (gradient boosting already uses them all).

    Parameters
    ----------
    estimator : object
        The engine, read for ``threads_per_fit`` and ``n_jobs``.

    Returns
    -------
    int
        At least one.
    """
    from .utils.parallel import available_cpus, resolve_n_jobs

    cpus = available_cpus()
    threads = _setting(estimator, "threads_per_fit")
    if threads is None:
        return cpus
    try:
        jobs = resolve_n_jobs(_setting(estimator, "n_jobs"))
    except Exception:
        jobs = 1
    jobs = max(1, cpus + 1 + jobs) if jobs < 0 else max(1, jobs)  # joblib: -k is cores+1-k
    return max(1, min(cpus, int(threads) * jobs))


def _fields(value: Any) -> Mapping[Any, Any] | None:
    """The named parts of a settings holder: a mapping, or a dataclass (a method's spec)."""
    if type(value) is dict:
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: inspect.getattr_static(value, f.name, None) for f in dataclasses.fields(value)
        }
    return None


def _walk(mapping: Mapping[Any, Any], depth: int = 3) -> Iterator[tuple[str, Any]]:
    """Every ``(name, value)`` of ``mapping`` and of the settings holders inside it."""
    for name, value in mapping.items():
        held = _fields(value) if depth > 0 else None
        if held is not None:
            yield from _walk(held, depth - 1)
        elif isinstance(name, str):
            yield name, value


def _parts(estimator: Any) -> Mapping[Any, Any]:
    held = _fields(estimator)
    return held if held is not None else vars(estimator)


def _setting(estimator: Any, name: str) -> Any:
    """A runtime setting of ``estimator``, or of a settings holder inside it (EP's, a method's)."""
    value = getattr(estimator, name, None)
    if value is not None:
        return value
    for key, held in _walk(_parts(estimator)):
        if key == name and held is not None:
            return held
    return None


def _holds_default(value: Any) -> bool:
    """Whether a learner is, or wraps, a Super Learner on the default library."""
    from .learners.super_learner import SuperLearner

    if isinstance(value, SuperLearner):
        return bool(value._follows_threads())
    wrapped = vars(value).get("learner") if hasattr(value, "__dict__") else None
    if wrapped is not None and wrapped is not value and _holds_default(wrapped):
        return True  # a screened learner, which hides its inner learner from get_params
    get_params = getattr(value, "get_params", None)
    if isinstance(value, type) or not callable(get_params):
        return False
    try:
        params = get_params(deep=True)
    except Exception:
        return False
    return any(
        isinstance(inner, SuperLearner) and inner._follows_threads() for inner in params.values()
    )


def _jobs(estimator: Any, cpus: int) -> int:
    """The fits ``n_jobs`` runs at once, capped by ``cpus`` (joblib: ``-k`` is cores + 1 - k)."""
    from .utils.parallel import resolve_n_jobs

    try:
        jobs = resolve_n_jobs(_setting(estimator, "n_jobs"))
    except Exception:
        jobs = 1
    return max(1, cpus + 1 + jobs) if jobs < 0 else max(1, min(cpus, jobs))


def fit_threads(estimator: Any) -> dict[str, int]:
    """The native threads each default-library member's fits run on.

    With ``threads_per_fit`` set, every member fits on that many (the forest and the lasso
    as their ``n_jobs``, gradient boosting as its OpenMP threads).  At ``None``, gradient
    boosting takes its OpenMP threads, capped at the machine's share of each of the ``n_jobs``
    fits run at once (joblib's cap in a worker), and the forest and the lasso fit on one.

    Parameters
    ----------
    estimator : object
        The engine, read for ``threads_per_fit`` and ``n_jobs``.

    Returns
    -------
    dict
        ``member -> threads`` for every default-library member.
    """
    from .learners._cost import DEFAULT_MEMBERS
    from .utils.parallel import available_cpus

    threads = _setting(estimator, "threads_per_fit")
    if threads is not None:
        return dict.fromkeys(DEFAULT_MEMBERS, max(1, int(threads)))
    cpus = available_cpus()
    jobs = _jobs(estimator, cpus)
    boosting = min(_openmp_threads(cpus), max(1, cpus // jobs))
    return {
        member: boosting if member == "hist_gradient_boosting" else 1 for member in DEFAULT_MEMBERS
    }


def best_wall_hours(
    record: PlannedFits,
    estimator: Any,
    cores: int,
    *,
    end: str = "point",
    serial: bool = True,
) -> float:
    """The shortest wall time the priced fits can take on the fit's thread settings, in hours.

    Each member's fits take their modelled wall time on the threads the record priced them
    at (:attr:`~cleverly._planned_fits.PlannedFits.threads`), and as many of them run at once
    as ``n_jobs`` starts and the cores hold at that many threads each.

    Parameters
    ----------
    record : PlannedFits
        The priced record.
    estimator : object
        The engine, read for ``n_jobs``.
    cores : int
        :func:`fit_cores` of the engine.
    end : {"point", "low"}, default="point"
        Which end of the estimate: its point or, member by member, its low end.
    serial : bool, default=True
        Whether to add the record's :attr:`~cleverly._planned_fits.PlannedFits.serial_work`,
        at the same end, as its wall hours on the fit's settings
        (:attr:`~cleverly._planned_fits.PlannedFits.serial_wall_hours`).

    Returns
    -------
    float
        Hours, assuming every fit that can run at once does.
    """
    jobs = _jobs(estimator, cores)
    threads = dict(record.threads)
    total = 0.0
    for member, price in record.member_hours:
        k = max(1, threads.get(member, 1))
        concurrency = max(1, min(jobs, cores // k))
        total += (price.wall if end == "point" else price.wall_low) / concurrency
    hours = record.serial_wall_hours
    if serial and hours is not None:
        total += hours[0] if end == "point" else hours[1]
    return total


def _openmp_threads(cores: int) -> int:
    """The OpenMP threads gradient boosting may use in this process (``OMP_NUM_THREADS`` or a
    ``threadpoolctl`` limit caps them); with no OpenMP runtime loaded, ``OMP_NUM_THREADS`` or
    ``cores``."""
    from threadpoolctl import threadpool_info

    counts = [
        int(pool["num_threads"])
        for pool in threadpool_info()
        if pool.get("user_api") == "openmp" and pool.get("num_threads")
    ]
    if counts:
        return max(1, min(counts))
    import os

    try:
        return max(1, min(cores, int(os.environ["OMP_NUM_THREADS"].split(",")[0])))
    except (KeyError, ValueError):
        return cores


#: Packages whose learners a plan may read: it asks for their parameters and fits none of them.
#: The warning itself names them as cheaper choices, so one of them in one slot must not
#: silence the check of a slot left on the default library.
_BOOSTERS = {
    "catboost.core": ("CatBoost", "CatBoostClassifier", "CatBoostRegressor", "CatBoostRanker"),
    "lightgbm.sklearn": ("LGBMModel", "LGBMClassifier", "LGBMRegressor", "LGBMRanker"),
    "xgboost.sklearn": (
        "XGBClassifier",
        "XGBRegressor",
        "XGBRanker",
        "XGBRFClassifier",
        "XGBRFRegressor",
        "XGBModel",
    ),
}


#: Cells and pandas storage whose reads run no user code.
_CELLS = {str, bytes, float, int, bool, type(None)}
_ARRAYS = {
    "ArrowStringArray",
    "ArrowStringArrayNumpySemantics",
    "BooleanArray",
    "Categorical",
    "DatetimeArray",
    "FloatingArray",
    "IntegerArray",
    "StringArray",
    "StringArrayNumpySemantics",
}
_INDEXES = {"DatetimeIndex", "Float64Index", "Index", "Int64Index", "RangeIndex", "UInt64Index"}


def _from_library(kind: Any, package: str, names: set[str]) -> bool:
    """Whether ``kind`` is a named class of ``package`` and not a class that claims its name."""
    module, name = kind.__module__, kind.__name__
    if type(module) is not str or not module.startswith(package) or name not in names:
        return False
    source = sys.modules.get(module)
    return source is not None and vars(source).get(name) is kind


def _plain_column(values: Any) -> bool:
    """Whether the storage of one pandas block or index holds plain values only."""
    kind = type(values)
    if kind is np.ndarray:
        # An object array is the string column of pandas before version 3.
        return values.dtype.metadata is None and (
            not values.dtype.hasobject
            or (values.dtype == object and set(map(type, values.flat)) <= _CELLS | {type(pd.NA)})
        )
    if not _from_library(kind, "pandas", _ARRAYS):
        return False
    if kind.__name__ == "Categorical":
        return _plain_index(values.categories)
    return not kind.__name__.startswith("StringArray") or _plain_column(values._ndarray)


def _plain_index(index: Any) -> bool:
    kind = type(index)
    return (
        _from_library(kind, "pandas", _INDEXES)
        and type(index.name) in _CELLS
        and (kind is pd.RangeIndex or _plain_column(index._data))
    )


def _plain_frame(frame: Any) -> bool:
    """Whether copying and reading ``frame`` runs no user code."""
    if type(frame) is not pd.DataFrame:
        if not _from_library(type(frame), "polars", {"DataFrame"}):
            return False
        plain = ("String", "Utf8", "Boolean", "Categorical", "Enum", "Null")
        return all(
            d.is_numeric() or d.is_temporal() or str(d.base_type()) in plain for d in frame.dtypes
        )
    return (
        # An accessor or a user attribute is stored beside the library's own state.
        vars(frame).keys() <= {"_mgr", "_attrs", "_flags", "_item_cache"}
        # pandas copies the metadata deeply with every frame it derives.
        and type(frame._attrs) is dict
        and not frame._attrs
        and _plain_index(frame.index)
        and _plain_index(frame.columns)
        and all(type(k) is str for k in frame.columns)
        and all(_plain_column(b.values) for b in frame._mgr.blocks)
    )


def _safe_inputs(*inputs: Any) -> bool:
    """Can an extra preview read these settings without entering user code?

    Inspect storage only, before even asking a learner for its parameters. A callback
    can sit inside a policy, a splitter inside a pipeline, or a known mechanism inside
    prepared data. Stop at an unknown object rather than trying its interface. Arrays
    and frames hold observations, so the check need not walk the rows.
    """
    active: set[int] = set()
    remaining = 10_000

    def safe(value: Any) -> bool:
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or id(value) in active or len(active) >= 64:
            return False
        kind = type(value)
        if type(kind) is not type and type(kind) is not ABCMeta:
            return False
        if kind in (str, bytes, float, int, bool, type(None), range):
            return True
        active.add(id(value))
        try:
            return stored(value, kind)
        finally:
            active.remove(id(value))

    def stored(value: Any, kind: Any) -> bool:
        if kind in (list, tuple, set, frozenset):
            return len(value) <= remaining and all(map(safe, value))
        if kind is dict:
            return len(value) <= remaining and all(safe(k) and safe(v) for k, v in value.items())
        if kind is np.ndarray:
            return _plain_column(value) and (
                value.base is None or (type(value.base) is np.ndarray and safe(value.base))
            )
        if kind is pd.DataFrame or _from_library(kind, "polars", {"DataFrame"}):
            return _plain_frame(value)
        if kind is weakref.ReferenceType:
            # A fit leaves one in the data it has checked. Reading the data does not follow it.
            return True
        module = kind.__module__
        if type(module) is not str or not (
            module == "numpy" or module in _BOOSTERS or module.startswith(("cleverly.", "sklearn."))
        ):
            return False
        source = sys.modules.get(module)
        if (
            source is None
            or type(kind.__name__) is not str
            or vars(source).get(kind.__name__) is not kind
        ):
            return False
        if module == "numpy":
            return issubclass(kind, np.generic) and not value.dtype.hasobject
        if module in _BOOSTERS:
            if kind.__name__ not in _BOOSTERS[module]:
                return False
            # CatBoost stores a native handle alongside its Python parameters.
            native = sys.modules.get("catboost._catboost")
            return all(
                safe(k)
                and (
                    (
                        module == "catboost.core"
                        and k == "_object"
                        and native is not None
                        and type(v) is vars(native).get("_CatBoost")
                    )
                    or safe(v)
                )
                for k, v in vars(value).items()
            )
        # Read stored entries even for vector levels that refuse ordinary iteration.
        if issubclass(kind, list) and not all(map(safe, list.__iter__(value))):
            return False
        if issubclass(kind, tuple):
            return not kind.__dictoffset__ and all(map(safe, tuple.__iter__(value)))
        if issubclass(kind, (dict, set, frozenset)) or not kind.__dictoffset__:
            return False
        state = object.__getattribute__(value, "__dict__")
        if not safe(state):
            return False
        # An unset field can fall through to a descriptor. Accept only plain defaults.
        return not dataclasses.is_dataclass(kind) or all(
            f.name in state or safe(inspect.getattr_static(kind, f.name, object()))
            for f in dataclasses.fields(kind)
        )

    return all(map(safe, inputs))


def may_use_default(estimator: Any) -> bool:
    """Whether a learner slot of ``estimator`` is left to, or set to, the default library.

    A cheap screen that spares a fit its plan step when no learner slot can reach the default
    library; an engine with optional slots left at ``None`` (TMLE's missingness or sampling
    learners) can still need a plan.  It reads every
    attribute named ``*learner``, also inside a settings mapping or dataclass (EP keeps its
    nuisance learners in one, a method in its model spec), and looks inside wrappers such as a
    screened learner or a pipeline.  A slot that is
    ``None`` may mean "the default library" or "not used"; the plan step tells them apart, and a
    record with nothing priced warns of nothing.
    """
    parts = _parts(estimator)
    return _safe_inputs(parts) and any(
        value is None or _holds_default(value)
        for name, value in _walk(parts)
        if name.endswith("learner")
        # StructuralNestedMean falls back to outcome_learner for regression.
        and not (name == "regression_learner" and value is None)
    )


def _user_stacklevel() -> int:
    """The ``stacklevel`` that points :func:`cleverly._warnings.warn` at the user's line."""
    package = os.path.dirname(os.path.abspath(__file__))
    frame = sys._getframe(1)
    level = 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(
        package + os.sep
    ):
        frame = frame.f_back  # type: ignore[assignment]
        level += 1
    return level


def _plan_quietly(plan: Callable[[], PlannedFits]) -> PlannedFits | None:
    """The plan step's record, with warnings and support records silenced and global random
    states restored.

    A refusal or data error (a :class:`~cleverly.exceptions.CleverlyError`) the plan step
    raises gives ``None``: the fit runs the same checks
    and raises its own error, so the check never refuses.  Any other error is a fault in the
    count or the price and propagates.
    """
    from ._planned_fits import _preview_cv
    from ._support import records_off
    from ._warnings import suppressed
    from .exceptions import CleverlyError

    # The legacy global state, which a plan step without a seed could draw from.
    numpy_state = np.random.get_state()  # noqa: NPY002
    python_state = random.getstate()
    token = _preview_cv.set({})
    try:
        with suppressed(Warning), marked(), records_off():
            return plan()
    except CleverlyError:
        return None
    finally:
        _preview_cv.reset(token)
        np.random.set_state(numpy_state)  # noqa: NPY002
        random.setstate(python_state)


def check(estimator: Any, plan: Callable[[], PlannedFits], *inputs: Any) -> PlannedFits | None:
    """Warn when the priced fits and serial work pass :data:`LINE_HOURS` at best.

    The record's default-library fits are priced over the cores their thread settings use,
    and its :attr:`~cleverly._planned_fits.PlannedFits.serial_work` on one core.  An engine
    whose class sets ``_cost_serial_work = True`` is planned whatever its learner slots
    hold, since its serial work is priced apart from them.  An engine with a
    ``_cost_search_statement(record)`` method is planned whatever its learners are and
    whether or not any member is priced: the method returns a statement of a candidate
    search's fit count, or ``None``, and that statement leads the one warning the fit raises.

    Parameters
    ----------
    estimator : object
        The engine about to fit.
    plan : callable
        Returns the engine's ``planned_fits`` record of the same call.
    *inputs : object
        Fit arguments to screen alongside the engine before adding a preview.

    Returns
    -------
    PlannedFits or None
        The record read, or ``None`` when no slot can use the default library (and the
        engine prices no serial work), an extra plan could run user code, or the plan raised.
    """
    from .learners import _cost

    if not _safe_inputs(estimator if inputs else _parts(estimator), *inputs):
        return None
    statement = getattr(estimator, "_cost_search_statement", None)
    record = None
    search_text = None
    if callable(statement):
        # A candidate search's fit count is stated whatever the learners are and whether or
        # not they are priced (X153-F2).
        record = _plan_quietly(plan)
        search_text = None if record is None else statement(record)
    serial = bool(getattr(type(estimator), "_cost_serial_work", False))
    # Search and serial plans also run with an empty table.
    if not serial and not _cost.COSTS:
        _warn_cost(search_text)
        return record
    if not callable(statement):
        if not serial and not may_use_default(estimator):
            return None
        record = _plan_quietly(plan)
    if record is None or (record.default_core_hours is None and record.serial_core_hours is None):
        _warn_cost(search_text)
        return record
    cores = fit_cores(estimator)
    best = best_wall_hours(record, estimator, cores)
    if best > LINE_HOURS:
        shortest = best_wall_hours(record, estimator, cores, end="low", serial=False)
        together = best_wall_hours(record, estimator, cores, end="low")
        from .learners._cost import warning_text

        priced = warning_text(record, cores, shortest, together=together)
        # One warning per fit: the search statement leads the priced one.
        _warn_cost(priced if search_text is None else f"{search_text} {priced}")
    else:
        _warn_cost(search_text)
    return record


def _warn_cost(text: str | None) -> None:
    """Raise a :class:`~cleverly.exceptions.CostWarning` with ``text``, unless it is ``None``."""
    if text is None:
        return
    from . import _warnings
    from .exceptions import CostWarning

    _warnings.warn(text, CostWarning, stacklevel=_user_stacklevel(), record=False)


@contextmanager
def _optional_preview() -> Iterator[None]:
    """Only automatic previews are optional. Keep check() strict for direct tests."""
    from .exceptions import CostWarning

    try:
        yield
    except CostWarning:
        raise
    except Exception:
        return


def cost_checked(plan_method: str = "_planned_fits") -> Callable[[F], F]:
    """Wrap an engine's fit so the outermost call states the default library's cost first.

    Parameters
    ----------
    plan_method : str, default="_planned_fits"
        The engine's method that counts the fit's learner fits from the same arguments.

    Returns
    -------
    callable
        The decorator.
    """

    def decorate(fit: F) -> F:
        @functools.wraps(fit)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            if in_fit():
                return fit(self, *args, **kwargs)
            with marked():
                with _optional_preview():
                    # A plan can assign scratch state (e.g. the Riesz memory budget).
                    check(
                        self,
                        lambda: getattr(copy.copy(self), plan_method)(*args, **kwargs),
                        args,
                        kwargs,
                    )
                return fit(self, *args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate


def nested(method: F) -> F:
    """Mark a method's fits as nested, so the decorated ``fit`` calls inside it skip the check.

    For an engine's ``refit``: it repeats a fit that was already checked, and the refutation
    and learner-assessment replicates call it once per draw.

    Parameters
    ----------
    method : callable
        The method.

    Returns
    -------
    callable
        The method, run inside :func:`marked`.
    """

    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with marked():
            return method(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


class _Defaults:
    """An engine with every learner left to the default library and no thread setting."""

    def __init__(self) -> None:
        self.learner = None


def cost_checked_call(
    plan: Callable[..., PlannedFits],
    *,
    engine: str | None = None,
    drop: tuple[str, ...] = (),
) -> Callable[[F], F]:
    """Wrap a function that fits, so its outermost call states the default library's cost.

    For a driver that is not an engine's ``fit`` (:func:`~cleverly.rank_exposures`, the
    adaptive TMLE trial fit): it is checked once from its own plan, and the fits it makes run
    inside :func:`marked`.

    Parameters
    ----------
    plan : callable
        Counts the call's fits; takes the function's arguments, by name, less ``drop``.
    engine : str or None, default=None
        The argument holding the engine or method read for learners and thread settings;
        ``None``, or an argument left at ``None``, reads as every learner at its default.
    drop : tuple of str, default=()
        Arguments ``plan`` does not take.

    Returns
    -------
    callable
        The decorator.
    """

    def decorate(func: F) -> F:
        signature = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if in_fit():
                return func(*args, **kwargs)
            with marked():
                if any(type(k) is not str for k in kwargs):
                    return func(*args, **kwargs)
                with _optional_preview():
                    bound = signature.bind(*args, **kwargs)
                    bound.apply_defaults()
                    arguments = {k: v for k, v in bound.arguments.items() if k not in drop}
                    held = None if engine is None else arguments.get(engine)
                    check(
                        _Defaults() if held is None else held, lambda: plan(**arguments), arguments
                    )
                return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate

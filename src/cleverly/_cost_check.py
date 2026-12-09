"""The default learner library's cost, stated before a fit runs (X138 part A).

An engine's ``fit`` that may resolve a learner to the default library is wrapped in
:func:`cost_checked`.  Before its first learner, the outermost such fit counts its own fits
with the engine's ``planned_fits`` step on the same arguments, and when the default library's
priced fits would take over :data:`LINE_HOURS` of wall time even with every core the fit may
use busy, it raises a :class:`~cleverly.exceptions.CostWarning` that states the cost and names
cheaper options.  The warning is not recorded on the result, and the check changes no number:
the plan step runs with warnings silenced, the global random states restored, and any error it
raises left for the fit itself to raise.

A fit nested inside another (a bootstrap replicate, a refit, a refutation fit, a subclass's
``super().fit``) skips the check, because the outer plan already counts it.
:func:`cleverly.utils.parallel.map_parallel` carries the mark into its tasks
(:func:`carry_mark`), so a replicate in a worker process skips too.
"""

from __future__ import annotations

import functools
import random
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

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
    threads = getattr(estimator, "threads_per_fit", None)
    if threads is None:
        return cpus
    try:
        jobs = resolve_n_jobs(getattr(estimator, "n_jobs", None))
    except Exception:
        jobs = 1
    jobs = cpus if jobs < 0 else max(1, jobs)
    return max(1, min(cpus, int(threads) * jobs))


def may_use_default(estimator: Any) -> bool:
    """Whether a learner slot of ``estimator`` is left to, or set to, the default library.

    A cheap screen that spares fits with every learner given their plan step.  A slot named
    ``*learner`` that is ``None`` may mean "the default library" or "not used"; the plan step
    tells them apart, and a record with nothing priced warns of nothing.
    """
    from .learners.super_learner import SuperLearner

    for name, value in vars(estimator).items():
        if not name.endswith("learner"):
            continue
        if value is None:
            return True
        if isinstance(value, SuperLearner) and value._follows_threads():
            return True
    return False


def _plan_quietly(plan: Callable[[], PlannedFits]) -> PlannedFits | None:
    """The plan step's record, with warnings silenced and global random states restored."""
    from ._warnings import suppressed

    # The legacy global state, which a plan step without a seed could draw from.
    numpy_state = np.random.get_state()  # noqa: NPY002
    python_state = random.getstate()
    try:
        with suppressed(Warning), marked():
            return plan()
    except Exception:
        # The fit runs the same checks and raises its own error; the check never refuses.
        return None
    finally:
        np.random.set_state(numpy_state)  # noqa: NPY002
        random.setstate(python_state)


def check(estimator: Any, plan: Callable[[], PlannedFits]) -> PlannedFits | None:
    """Warn when the default library's priced fits pass :data:`LINE_HOURS` at best.

    Parameters
    ----------
    estimator : object
        The engine about to fit.
    plan : callable
        Returns the engine's ``planned_fits`` record of the same call.

    Returns
    -------
    PlannedFits or None
        The record read, or ``None`` when no slot can use the default library or the plan
        step raised.
    """
    if not may_use_default(estimator):
        return None
    record = _plan_quietly(plan)
    if record is None or record.default_core_hours is None:
        return record
    cores = fit_cores(estimator)
    if record.default_core_hours[0] / cores > LINE_HOURS:
        from . import _warnings
        from .exceptions import CostWarning
        from .learners._cost import warning_text

        _warnings.warn(warning_text(record, cores), CostWarning, stacklevel=3, record=False)
    return record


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
                check(self, lambda: getattr(self, plan_method)(*args, **kwargs))
                return fit(self, *args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate

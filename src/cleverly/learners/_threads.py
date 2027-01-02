"""Threads per nuisance-model fit: the user's setting, carried to every fit.

Two settings decide how a fit uses the cores, and both are the user's. ``n_jobs`` is how many
fits run at once (joblib, across folds, candidates and replicates). The thread setting here is
how many native threads each fit's numerical libraries may use: the BLAS pools of linear
models, the OpenMP pools of scikit-learn's histogram gradient boosting, and
torch's intra-op pool. A common choice is one fit at a time over every core (``n_jobs=1`` and
no limit); another is many single-threaded fits side by side (``n_jobs=k`` and a limit of 1).
CatBoost (separate ``thread_count`` settings for training and prediction) and
LightGBM (``n_jobs``, which it applies to OpenMP itself on every
call) set their own counts, which this setting does not reach: measured at a limit of one, both
used about 3.8 cores of 4 (audit finding X146-F4).

The default is ``None``: the package sets no limit, and every library keeps its own setting
(its environment variables, or its own default). In a joblib worker process that is joblib's
own cap, ``cpu_count // n_jobs`` threads per worker, and a task on one of ``n_jobs`` threads
gets the same share from :func:`cleverly.utils.parallel.map_parallel`, which keeps parallel
fits from oversubscribing the machine. An estimator's ``threads_per_fit`` opens a block for an
integer (:func:`carries_threads`) and inherits for ``None``. An integer caps every fit at that
many threads, in this process, in its threads and in the worker processes ``n_jobs`` starts.
A fixed count removes one source of rounding differences across ``n_jobs`` values.

The setting resolves as the innermost open :func:`thread_limit` block (a ``ContextVar``), else
the process default that :func:`set_thread_limit` writes, which starts from the
``CLEVERLY_THREAD_LIMIT`` environment variable (unset: no limit). Each fit and predict enters
``thread_limit()`` with no argument, which applies the resolved setting, so a user's outer
block reaches every fit inside it. :func:`cleverly.utils.parallel.map_parallel` hands the
resolved setting to each task, and the task enters a block with it, because neither a worker
process nor a joblib thread sees the caller's context or process default.

Oversubscription is the cost to know about. Several fits that each start every core's worth
of OpenMP threads spin against each other: two processes of four OpenMP threads each on four
cores ran a gradient-boosting loop more than 80 times slower than at one thread each, which is
why no task ever inherits the parent's pool sizes.

Discovery and restoration
-------------------------

A controller walk inspects every loaded shared object. Cache its ordered handles until
refresh or a change of completed torch module, and defer both until idle. The controller
lock precedes the state lock. Neither spans user code. The first block snapshots each
pool before any setter runs, including handles that alias one another. A shared pool
follows the newest surviving request across threads. Local pools follow the newest
request on the calling thread. Each scope restores its own first count at its last exit,
so a reused worker keeps its baseline even if another worker is still fitting.

OpenMP is local for libgomp, libomp and libiomp. With threadpoolctl 3.8 the MKL setter
and OpenMP OpenBLAS on Linux and macOS also act locally. Treat unknown providers as
shared. Use separate processes for conflicting limits. Close a suspended generator in
its original context on its original thread. Fork resets bookkeeping only and leaves
the applied counts as the child's baseline.

Torch can initialize OpenMP on its first read. Read before native snapshots, and
check again on every nested entry before writing native counts. A native write can
hide a change to torch while MKL retains an explicit count. A fresh worker samples
and restores the process default that new threads consume on first use. An unmanaged
thread can take the temporary default between those writes. Restoration recovers
numbers only, assuming aligned counts and no competing writes. Restart the process
if recovery fails.

threadpoolctl 3.8 hands a shared OpenBLAS pool to one Python thread
----------------------------------------------------------------------

From 3.8, a pthreads OpenBLAS pool belongs to the first Python thread that sets its limit, and
a set from any other thread is silently dropped until the owner leaves a ``with`` limiter or
dies. This module never enters one, so the first thread to fit would own OpenBLAS for the life
of the process, and a block opened in any other thread would leave BLAS unlimited.
``_claimed`` gives each apply and restore the pools for its duration, then frees them, so
threadpoolctl's own users still find no owner. ``_STATE_LOCK`` already serializes every write
this module makes, which is the fight the ownership rule exists to prevent. Before 3.8 there
is no owner and the claim does nothing.
"""

from __future__ import annotations

import contextlib
import functools
import numbers
import os
import sys
import threading
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, TypeVar

R = TypeVar("R")

__all__ = [
    "get_thread_limit",
    "refresh_thread_pools",
    "set_thread_limit",
    "thread_limit",
]

#: The environment variable that sets the process default at import: a positive integer,
#: or empty for no limit.  Child processes inherit it, so a harness can pin every process.
ENVIRONMENT = "CLEVERLY_THREAD_LIMIT"


def _from_environment() -> int | None:
    text = os.environ.get(ENVIRONMENT, "").strip()
    if not text or text.lower() == "none":
        return None
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(
            f"the environment variable {ENVIRONMENT} must be a positive integer, or empty for "
            f"no limit; got {text!r}"
        )
    return value


#: The process default, which :func:`set_thread_limit` writes: ``None`` sets no limit.
_LIMIT: int | None = _from_environment()
#: The innermost open :func:`thread_limit` block's setting, when one is open in this context.
_UNSET = object()
#: ``thread_limit()`` with no argument: apply the setting already in force.
_IN_FORCE: Any = object()
_CURRENT: ContextVar[Any] = ContextVar("cleverly_thread_limit", default=_UNSET)

try:  # pragma: no cover - threadpoolctl ships with scikit-learn
    from threadpoolctl import ThreadpoolController as _ThreadpoolController
except ImportError:  # pragma: no cover - defensive
    _ThreadpoolController = None

try:  # pragma: no cover - threadpoolctl ships with scikit-learn
    from threadpoolctl import OpenBLASController as _OpenBLASController
except ImportError:  # pragma: no cover - defensive
    _OpenBLASController = None

_CONTROLLER_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()
_CONTROLLER: Any = None
_HANDLES: tuple[Any, ...] = ()
_LOCAL: tuple[bool, ...] = ()
_STAMP: Any = None
_DIRTY = False


@dataclass(eq=False)
class _Entry:
    limit: int
    owner: threading.Thread
    torch: Any


_Key = tuple[int, threading.Thread | None]
_STACK: list[_Entry] = []
_ROOT: dict[_Key, int | None] | None = None
_TORCH_ROOTS: dict[threading.Thread, int] = {}


def _ready() -> Any:
    module = sys.modules.get("torch")
    return None if getattr(getattr(module, "__spec__", None), "_initializing", False) else module


def _local(pool: Any) -> bool:
    api = getattr(pool, "internal_api", None)
    if api == "openmp":
        return getattr(pool, "prefix", None) in ("libgomp", "libomp", "libiomp")
    return api == "mkl" or (
        api == "openblas"
        and sys.platform in ("linux", "darwin")
        and getattr(pool, "threading_layer", None) == "openmp"
    )


def _select(module: Any) -> Any:
    """Publish one complete discovery, pinned until the last exit. Both locks held."""
    global _CONTROLLER, _HANDLES, _LOCAL, _STAMP, _DIRTY
    if not _STACK and (_DIRTY or _CONTROLLER is None or module is not _STAMP):
        _DIRTY = True
        controller = _ThreadpoolController()
        handles = tuple(controller.lib_controllers)
        scopes = tuple(map(_local, handles))
        _CONTROLLER, _HANDLES, _LOCAL, _STAMP = controller, handles, scopes, module
        _DIRTY = False
    return _CONTROLLER


def _clear() -> None:
    global _CONTROLLER, _HANDLES, _LOCAL, _STAMP
    _CONTROLLER, _HANDLES, _LOCAL, _STAMP = None, (), (), None


def set_thread_limit(limit: int | None) -> None:
    """Set the process default for the native threads each nuisance-model fit may use.

    Parameters
    ----------
    limit : int or None
        Threads per fit.  ``None`` (the default) sets no limit: each library keeps its own
        setting.  An integer caps every fit's BLAS, OpenMP and torch pools at that count,
        here and in the worker processes ``n_jobs`` starts.  A :func:`thread_limit` block
        overrides it inside the block.
    """
    global _LIMIT
    _LIMIT = check_threads_per_fit(limit, name="thread limit")


def get_thread_limit() -> int | None:
    """The thread limit a fit started here would use.

    Returns
    -------
    int or None
        The innermost open :func:`thread_limit` block's setting, else the process default;
        ``None`` when no limit is set.
    """
    current = _CURRENT.get()
    return _LIMIT if current is _UNSET else current


def refresh_thread_pools() -> None:
    """Rescan native pools at the next limited entry with no blocks open.

    Call after loading another native backend. A completed torch import triggers
    discovery automatically. Active blocks keep the same handles through restoration.
    """
    global _DIRTY
    with _CONTROLLER_LOCK, _STATE_LOCK:
        _DIRTY = True
        if not _STACK:
            _clear()


def _controller() -> Any:
    """Return the current controller without applying a limit."""
    with _CONTROLLER_LOCK, _STATE_LOCK:
        return None if _ThreadpoolController is None else _select(_ready())


def _before_fork() -> None:
    """Take both locks so the child cannot inherit one held by a thread it does not have."""
    _CONTROLLER_LOCK.acquire()
    _STATE_LOCK.acquire()


def _after_fork_in_parent() -> None:
    _STATE_LOCK.release()
    _CONTROLLER_LOCK.release()


def _after_fork_in_child() -> None:
    """Start the child with no open blocks, and with the locks free.

    The child inherits the *applied* limits, so from where it stands those are the
    process's own setting and its first block should snapshot from there.  Carrying the
    parent's stack across instead would record blocks no frame in the child will ever
    exit, and the limit would never be restored.
    """
    global _STACK, _ROOT, _DIRTY
    _clear()
    _DIRTY = False
    _TORCH_ROOTS.clear()
    _STACK, _ROOT = [], None
    _STATE_LOCK.release()
    _CONTROLLER_LOCK.release()


# A forked child inherits the parent's mappings, so the cached controller's handles stay
# valid there and a refresh would only pay for the walk again.  A *spawned* child
# re-imports this module and starts with no cache at all.  Both are correct without a
# hook; this one exists for the third case -- a child that goes on to load a library the
# parent never had -- where the cache is stale in the child alone and rebuilding it is
# one walk.  The ``before``/``after_in_parent`` halves are not about the cache at all:
# a fork taken while another thread held either lock would give the child a lock nobody
# can release, and the child deadlocks on its first entry.
if hasattr(os, "register_at_fork"):  # pragma: no branch - POSIX
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_in_parent,
        after_in_child=_after_fork_in_child,
    )


@contextlib.contextmanager
def _claimed() -> Iterator[None]:
    """Let this thread set a shared OpenBLAS pool, and free the pool afterwards.

    threadpoolctl 3.8 drops a set from any thread but the pool's owner; the module docstring
    says why this module takes the pool for each write. Callers hold ``_STATE_LOCK``.
    """
    clear = getattr(_OpenBLASController, "clear_controlling_thread", None)
    if clear is None:  # threadpoolctl before 3.8 has no owner to clear
        yield
        return
    clear(force=True)
    try:
        yield
    finally:
        clear(force=True)


def _last(entries: list[_Entry], owner: threading.Thread, *, torch: bool = False) -> int | None:
    for item in reversed(entries):
        if item.owner is owner and (not torch or item.torch is not None):
            return item.limit
    return None


def _raise_errors(errors: list[BaseException]) -> None:
    if errors:
        for other in errors[1:]:
            errors[0].add_note(f"Additional thread restoration failure: {other!r}")
        raise errors[0]


def _helper(cleanup: contextlib.ExitStack, module: Any) -> Callable[[], None]:
    # parallel imports the public limit functions to wrap learner tasks.
    from ..utils.parallel import _torch_default

    return _torch_default(cleanup, module)


def _put(module: Any, target: int, helper: Callable[[], None], errors: list[BaseException]) -> None:
    try:
        module.set_num_threads(target)
    except BaseException as exc:
        errors.append(exc)
    finally:
        try:
            helper()
        except BaseException as exc:
            errors.append(exc)


def _restore_torch(
    module: Any, target: int, helper: Callable[[], None], errors: list[BaseException]
) -> None:
    before = len(errors)
    _put(module, target, helper, errors)
    if len(errors) != before:
        _put(module, target, helper, errors)


def _restore_native(targets: list[tuple[Any, int]], errors: list[BaseException]) -> None:
    retry = []
    for pool, n in targets:
        try:
            pool.set_num_threads(n)
        except BaseException as exc:
            errors.append(exc)
            retry.append((pool, n))
    for pool, n in retry:
        try:
            pool.set_num_threads(n)
        except BaseException as exc:
            errors.append(exc)


def _acquire(resolved: int) -> _Entry:
    global _ROOT, _STACK
    with _CONTROLLER_LOCK, _STATE_LOCK, contextlib.ExitStack() as cleanup:
        module = _ready()
        if _TORCH_ROOTS and any(e.torch is not None and e.torch is not module for e in _STACK):
            raise RuntimeError("torch changed during an active thread limit")
        _select(module)
        owner = threading.current_thread()
        entry = _Entry(resolved, owner, module)
        future = [*_STACK, entry]
        roots = _ROOT.copy() if _ROOT else {}
        helper = None
        errors: list[BaseException] = []
        if module is not None:
            current = module.get_num_threads()
            previous = _last(_STACK, owner, torch=True)
            rollback = previous if previous is not None else current
            if previous != resolved or current != resolved:
                helper = _helper(cleanup, module)
        with _claimed():
            saved: list[tuple[Any, int]] = []
            for i, pool in enumerate(_HANDLES):
                key = (i, owner if _LOCAL[i] else None)
                n = pool.num_threads
                valid = isinstance(n, int) and not isinstance(n, bool) and n > 0
                if roots.setdefault(key, n if valid else None) is not None and valid:
                    saved.append((pool, n))
            try:
                for pool, _ in saved:
                    pool.set_num_threads(resolved)
            except BaseException as exc:
                errors.append(exc)
            else:
                if helper is not None:
                    _put(module, resolved, helper, errors)
                    if errors:
                        _restore_torch(module, rollback, helper, errors)
            if errors:
                _restore_native(saved, errors)
                _raise_errors(errors)
        if module is not None:
            _TORCH_ROOTS.setdefault(owner, current)
        _STACK, _ROOT = future, roots
        return entry


def _release(entry: _Entry) -> None:
    global _ROOT, _STACK
    with _CONTROLLER_LOCK, _STATE_LOCK, contextlib.ExitStack() as cleanup:
        if entry not in _STACK:
            return
        owner, module = entry.owner, entry.torch
        future = [e for e in _STACK if e is not entry]
        local = _last(future, owner)
        shared = future[-1].limit if future else None
        assert _ROOT is not None
        roots = _ROOT.copy()
        targets = []
        for i, pool in enumerate(_HANDLES):
            key = (i, owner if _LOCAL[i] else None)
            target = local if _LOCAL[i] else shared
            root = roots[key]
            if target is None:
                target = roots.pop(key)
            if root is not None and target is not None:
                targets.append((pool, target))
        errors: list[BaseException] = []
        remaining = _last(future, owner, torch=True)
        try:
            if module is not None:
                previous = _last(_STACK, owner, torch=True)
                desired = remaining if remaining is not None else _TORCH_ROOTS[owner]
                change = previous != remaining
                if remaining is not None:
                    try:
                        change = module.get_num_threads() != desired or change
                    except BaseException as exc:
                        errors.append(exc)
                        change = True
                if change:
                    for _ in range(2):
                        try:
                            helper = _helper(cleanup, module)
                        except BaseException as exc:
                            errors.append(exc)
                        else:
                            _restore_torch(module, desired, helper, errors)
                            break
            with _claimed():
                _restore_native(targets, errors)
        finally:
            if remaining is None:
                _TORCH_ROOTS.pop(owner, None)
            _STACK, _ROOT = future, roots if future else None
        _raise_errors(errors)


@contextlib.contextmanager
def thread_limit(limit: Any = _IN_FORCE) -> Iterator[None]:
    """Use ``limit`` native threads per fit for the duration of the block.

    Parameters
    ----------
    limit : int or None, optional
        Threads per fit inside the block, or ``None`` for no limit.  Omitted, the block
        applies the setting already in force, which is what each fit and predict enters.

    Yields
    ------
    None
        The block runs with the setting in force; the previous one returns on exit.

    Raises
    ------
    ValueError
        If the requested count is invalid.
    RuntimeError
        If a participating torch module disappears or changes before a nested entry.

    Notes
    -----
    An explicit ``limit`` becomes the setting of every fit inside the block, including
    the fits :func:`~cleverly.utils.parallel.map_parallel` runs in other threads or
    processes. Torch joins at the next limited block after its import finishes. Use
    :func:`refresh_thread_pools` after other late native imports. The latest request wins
    for shared pools. Leave on the entering thread and in the same context.
    """
    explicit = limit is not _IN_FORCE
    if explicit:
        limit = check_threads_per_fit(limit, name="thread limit")
    token = _CURRENT.set(limit) if explicit else None
    try:
        resolved = get_thread_limit()
        if resolved is None or _ThreadpoolController is None:
            yield
            return
        entry = _acquire(resolved)
        try:
            yield
        finally:
            _release(entry)
    finally:
        if token is not None:
            _CURRENT.reset(token)


def check_threads_per_fit(value: Any, *, name: str = "threads_per_fit") -> int | None:
    """Return an estimator's ``threads_per_fit``: a positive integer, or ``None`` to inherit.

    Parameters
    ----------
    value : Any
        The value the caller passed.
    name : str
        The setting's name, for the error.

    Returns
    -------
    int or None
        The value, unchanged.

    Raises
    ------
    ValueError
        If it is neither ``None`` nor a positive integer.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer or None; got {value!r}")
    return int(value)


def carries_threads(method: Callable[..., R]) -> Callable[..., R]:
    """Run an estimator method under the estimator's ``threads_per_fit``.

    An integer opens a :func:`thread_limit` block around the call, so every fit inside it,
    including those of the jobs it starts, takes that count. ``None`` opens none and the
    setting in force applies: an estimator built with the default never overrides the
    process default or an enclosing block.

    Parameters
    ----------
    method : callable
        A method of an estimator that has a ``threads_per_fit`` attribute.

    Returns
    -------
    callable
        The method, wrapped.
    """

    @functools.wraps(method)
    def carried(self: Any, *args: Any, **kwargs: Any) -> R:
        with carried_threads(getattr(self, "threads_per_fit", None)):
            return method(self, *args, **kwargs)

    carried.carries_threads = True  # type: ignore[attr-defined]
    return carried


def carries_result_threads(function: Callable[..., R]) -> Callable[..., R]:
    """Run a function of a fitted result under its estimator's ``threads_per_fit``.

    For the fits a result's tools make after the fit returned (a sensitivity bound's extra
    regressions), whose first argument is the result.

    Parameters
    ----------
    function : callable
        Takes the result first.

    Returns
    -------
    callable
        The function, wrapped.
    """

    @functools.wraps(function)
    def carried(result: Any, *args: Any, **kwargs: Any) -> R:
        estimator = getattr(result, "estimator", None)
        with carried_threads(getattr(estimator, "threads_per_fit", None)):
            return function(result, *args, **kwargs)

    carried.carries_threads = True  # type: ignore[attr-defined]
    return carried


def carried_threads(limit: int | None) -> contextlib.AbstractContextManager[None]:
    """Open :func:`thread_limit` for an integer ``threads_per_fit``; ``None`` opens nothing.

    Parameters
    ----------
    limit : int or None
        A fit's ``threads_per_fit``.

    Returns
    -------
    contextlib.AbstractContextManager
        The block to run the fit in.
    """
    return contextlib.nullcontext() if limit is None else thread_limit(limit)

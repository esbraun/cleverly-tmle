"""The settings a fit keeps: a copy that shares nothing the caller can still change (X346).

A result keeps the estimator that made it, and reads its learners again for a license, a
summary and every refit. Each fit entry therefore runs on a copy of its estimator
(:func:`fits_a_copy`), so what the fit ran is what the result holds, by whatever path the
result reaches it. :meth:`cleverly.IdentifiedEffect.estimate` copies the declared question
together with the settings, so the two of one result hold the same objects.

What :func:`own_copy` cannot copy stays shared with the caller: a function and what it reads,
an object of a class outside the package that derives from no dataclass of it (a policy or a
method class of the user's own, a ``UserDict``, a ``SimpleNamespace``), the attributes that a
user's subclass adds to a dict, a list or a hazard learner, the keys of a dict, the objects in a
column of a frame or a series, a tuple or a set that its own class cannot rebuild from its items,
a learner that cannot be cloned, and a learner that clones to itself and cannot be deep-copied,
such as a ``FrozenEstimator`` whose model holds a lock. A data container is shared too, because it
owns its arrays and they refuse writes.
"""

from __future__ import annotations

import array
import copy
import functools
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import is_dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, TypeVar

import narwhals as nw
import numpy as np
from sklearn.base import BaseEstimator

from ..utils.frames import own_frame, own_series

__all__ = ["already_settled", "fits_a_copy", "own_copy", "settled", "settles_once"]

F = TypeVar("F", bound=Callable[..., Any])

#: The copies made so far: the id of an object to the object, which keeps that id in use, and
#: its copy. Each copy is its own image, so copying twice under one memo changes nothing.
Memo = dict[int, tuple[Any, Any]]

#: Types with nothing to change.
_PLAIN = frozenset({type(None), bool, int, float, complex, str, bytes, np.float64, np.int64})


def own_copy(value: Any, memo: Memo) -> Any:
    """``value`` with nothing in it that the caller could still change.

    Parameters
    ----------
    value : object
        A setting, a method or a declared question.
    memo : dict
        The copies made so far, extended in place. One object met twice has one copy.

    Returns
    -------
    object
        The copy, or ``value`` itself when nothing in it can change or when it is one of the
        objects the module lists as shared.
    """
    kind = type(value)
    if kind in _PLAIN:
        return value
    if id(value) in memo:
        return memo[id(value)][1]

    def keep(out: Any) -> Any:
        memo[id(value)] = (value, out)
        memo[id(out)] = (out, out)
        return out

    if _is_learner(value):
        from ..survival.cox import _clone

        try:
            return keep(_thawed(_clone(value), memo, set()))
        except Exception:  # the fit refuses this learner by name if it uses it
            return keep(value)
    if isinstance(value, np.ndarray):
        # A read-only array that owns its memory can still have a writable view elsewhere.
        out = keep(value.copy())
        if out.dtype == object and not _all_plain(out.flat):
            for place, item in np.ndenumerate(value):
                out[place] = own_copy(item, memo)
        out.flags.writeable = False
        return out
    # A list or a dict can hold itself, so its copy enters the memo before its items do.
    if isinstance(value, dict):
        out = keep(copy.copy(value))
        for key, item in value.items():
            dict.__setitem__(out, key, own_copy(item, memo))
        return out
    if isinstance(value, (list, deque)):
        out = keep(copy.copy(value))
        if not _all_plain(value):
            for index, item in enumerate(value):
                out[index] = own_copy(item, memo)
        return out
    if isinstance(value, tuple):
        if _all_plain(value):
            return value
        items = [own_copy(item, memo) for item in value]
        return value if _same(items, value) else keep(_rebuilt(value, items))
    if isinstance(value, (set, frozenset)):
        items = [own_copy(item, memo) for item in value]
        if isinstance(value, frozenset) and _same(items, value):
            return value
        return keep(_rebuilt(value, items))
    if isinstance(value, MappingProxyType):
        return keep(MappingProxyType(own_copy(dict(value), memo)))
    if isinstance(value, (np.random.RandomState, np.random.Generator)):
        return keep(copy.deepcopy(value))
    if _holds_settings(value):
        # An object can hold itself too. Its copy is dropped when nothing in it changed.
        out = keep(copy.copy(value))
        state = {name: own_copy(item, memo) for name, item in vars(value).items()}
        if _same(state.values(), vars(value).values()):
            del memo[id(value)], memo[id(out)]
            return value
        for name, item in state.items():
            object.__setattr__(out, name, item)
        return out
    if nw.dependencies.is_into_dataframe(value):
        return keep(own_frame(nw.from_native(value, eager_only=True)))
    if nw.dependencies.is_into_series(value):
        return keep(own_series(value))
    if isinstance(value, array.array):
        return keep(copy.copy(value))
    if _is_extension_array(value):
        return keep(value.copy())
    return value


def _is_learner(value: Any) -> bool:
    if isinstance(value, type):
        return False
    from ..survival.cox import CoxHazard, StratifiedNelsonAalen

    return isinstance(value, (CoxHazard, StratifiedNelsonAalen)) or (
        # ``fit_panel`` is the fit of a joint learner, which has no ``fit``.
        any(callable(getattr(value, name, None)) for name in ("fit", "fit_panel"))
        and callable(getattr(value, "get_params", None))
    )


def _is_extension_array(value: Any) -> bool:
    pandas = nw.dependencies.get_pandas()
    return pandas is not None and isinstance(value, pandas.api.extensions.ExtensionArray)


def _holds_settings(value: Any) -> bool:
    """Whether ``value`` is an object of the package whose attributes are settings to copy.

    A user's dataclass that derives from one of the package counts. A data container and a
    study do not: they own their arrays, which refuse writes.
    """
    from ..study import CausalStudy

    kind = type(value)
    if isinstance(value, (type, Enum, CausalStudy)) or hasattr(kind, "from_frame"):
        return False
    ours = [base.__module__.partition(".")[0] == "cleverly" for base in kind.__mro__]
    return (ours[0] or (is_dataclass(value) and any(ours))) and hasattr(value, "__dict__")


def _all_plain(items: Iterable[Any]) -> bool:
    return _PLAIN.issuperset(map(type, items))


def _same(new: Iterable[Any], old: Iterable[Any]) -> bool:
    return all(one is other for one, other in zip(new, old, strict=True))


def _rebuilt(value: Any, items: list[Any]) -> Any:
    """A tuple or a set of the type of ``value`` with ``items``, or ``value`` if that fails."""
    try:
        return getattr(value, "_make", type(value))(items)
    except Exception:  # a subclass whose constructor does not take its items
        return value


def _thawed(part: Any, memo: Memo, seen: set[int]) -> Any:
    """``part`` of a fresh clone, with a private copy of each learner that cloned itself.

    A ``FrozenEstimator``, or a learner with a ``__sklearn_clone__`` of its own, can answer
    ``clone`` with itself, and its caller can fit the wrapped model again. The copy keeps the
    fitted state. One that cannot be deep-copied stays as it is, and the rest of ``part`` is
    still the clone's own.
    """
    if type(part) in _PLAIN or id(part) in seen:
        return part
    hook = getattr(type(part), "__sklearn_clone__", None)
    if hook is not None and hook is not BaseEstimator.__sklearn_clone__:
        if id(part) not in memo:
            try:
                out = copy.deepcopy(part)
            except Exception:  # its fitted state holds a lock or a handle: only it stays shared
                out = part
            memo[id(part)] = (part, out)
            memo[id(out)] = (out, out)
        return memo[id(part)][1]
    seen.add(id(part))
    if isinstance(part, (list, tuple, set, frozenset)):
        items = [_thawed(item, memo, seen) for item in part]
        return part if _same(items, part) else _rebuilt(part, items)
    if isinstance(part, dict):
        # ``clone`` made this dict, so its items can be replaced in place.
        for key, item in part.items():
            dict.__setitem__(part, key, _thawed(item, memo, seen))
        return part
    if callable(getattr(part, "get_params", None)) and hasattr(part, "__dict__"):
        for name, item in list(vars(part).items()):
            out = _thawed(item, memo, seen)
            if out is not item:
                object.__setattr__(part, name, out)
    return part


#: The arguments of a ``refit`` that it installs on the estimator its result keeps.
_INSTALLED = frozenset({"frozen_folds", "frozen_seeds", "_frozen_folds", "_frozen_plan"})

#: The copies that the caller of the next fit made already.
_HELD: ContextVar[Memo | None] = ContextVar("cleverly_settled", default=None)

#: The copied estimator of the innermost running fit, and its copies as their own images.
_RUNNING: ContextVar[tuple[Any, Memo]] = ContextVar("cleverly_settled_running", default=(None, {}))


@contextmanager
def already_settled(memo: Memo) -> Iterator[None]:
    """Let a fit started inside reuse the copies in ``memo`` and copy only what it lacks.

    Parameters
    ----------
    memo : dict
        The memo of earlier :func:`own_copy` calls. A fit does not extend it, so a loop does
        not keep the fold labels of every refit.

    Yields
    ------
    None
        The context has no value.
    """
    token = _HELD.set(memo)
    try:
        yield
    finally:
        _HELD.reset(token)


def settles_once(loop: F) -> F:
    """Let the refits of ``loop`` share one copy of the settings of ``result.estimator``.

    Parameters
    ----------
    loop : callable
        A function of a result, first argument, that refits it and drops the refits. Results
        that a caller receives must not share a copy.

    Returns
    -------
    callable
        The wrapped function.
    """

    @functools.wraps(loop)
    def wrapper(result: Any, *args: Any, **kwargs: Any) -> Any:
        memo: Memo = {}
        # The estimator itself is not copied: a user's wrapper around one may not allow it.
        for item in getattr(getattr(result, "estimator", None), "__dict__", {}).values():
            own_copy(item, memo)
        with already_settled(memo):
            return loop(result, *args, **kwargs)

    return wrapper  # type: ignore[return-value]


def settled(estimator: Any, memo: Memo) -> Any:
    """A shallow copy of ``estimator`` that holds an :func:`own_copy` of each attribute.

    Parameters
    ----------
    estimator : object
        The estimator a fit was called on.
    memo : dict
        The copies made so far, extended in place.

    Returns
    -------
    object
        The copy.
    """
    out = copy.copy(estimator)
    for name, item in vars(estimator).items():
        object.__setattr__(out, name, own_copy(item, memo))
    return out


def fits_a_copy(method: F) -> F:
    """Run a fit on a :func:`settled` copy of its estimator, which its result then keeps.

    It goes outermost, so that the cost check, the kept learners and the fit see one object.
    A fit entry that the running fit calls on its own estimator (``super().fit``), or on another
    one that holds its copies (a bootstrap refit), copies them no second time. A subclass that
    keeps the result of such a call, made from a hook of its own fit, therefore has two results
    that share one copy.

    Parameters
    ----------
    method : callable
        A ``fit``, ``fit_data`` or ``refit`` method.

    Returns
    -------
    callable
        The wrapped method.
    """

    @functools.wraps(method)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        running, copies = _RUNNING.get()
        if self is running:
            return method(self, *args, **kwargs)
        memo = {**copies, **(_HELD.get() or {})}
        own = settled(self, memo)
        for name in _INSTALLED & kwargs.keys():
            kwargs[name] = own_copy(kwargs[name], memo)
        images = {key: entry for key, entry in memo.items() if entry[0] is entry[1]}
        held, outer = _HELD.set(None), _RUNNING.set((own, images))
        try:
            return method(own, *args, **kwargs)
        finally:
            _RUNNING.reset(outer)
            _HELD.reset(held)

    return wrapper  # type: ignore[return-value]

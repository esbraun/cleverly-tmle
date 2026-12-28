"""Record what a caller hands to a fit, and find what its result still shares with it (X346)."""

from __future__ import annotations

import functools
import types
from collections import deque
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

import cleverly.learners._settled as settled_module
import cleverly.study as study_module
from cleverly.study import CausalStudy, IdentifiedEffect
from tests.unit import _planned_fits_support as engines
from tests.unit._container_arrays_support import CONTAINERS

#: Values that a caller cannot change, and frames, which each container copies.
_LEAVES = (type, types.ModuleType, str, bytes, bool, int, float, complex, np.generic)


def _parts(value: Any) -> Iterator[tuple[str, Any]]:
    """What ``value`` holds: its items, its attributes and what its function closes over."""
    if isinstance(value, types.FunctionType):
        for index, cell in enumerate(value.__closure__ or ()):
            yield f"<closure {index}>", cell.cell_contents
        return
    if isinstance(value, functools.partial):
        yield "<partial>", (value.func, value.args, value.keywords)
        return
    if isinstance(value, types.MethodType):
        yield "<self>", value.__self__
        return
    if isinstance(value, (dict, types.MappingProxyType)):
        for key, item in value.items():
            yield f"[{key!r}]", item
    elif type(value) in (list, tuple, set, frozenset, deque) or hasattr(value, "_fields"):
        for index, item in enumerate(value):
            yield f"[{index}]", item
    for name, item in getattr(value, "__dict__", {}).items():
        yield f".{name}", item


def walk(root: Any) -> dict[int, tuple[str, Any]]:
    """Every object reachable from ``root`` by id, with its first path.

    A data container and a study are not entered: they own their arrays, which refuse writes
    (``test_data_ownership.py``).
    """
    import narwhals as nw

    seen: dict[int, tuple[str, Any]] = {}
    stack = [("", root)]
    while stack:
        path, value = stack.pop()
        if value is None or isinstance(value, _LEAVES) or id(value) in seen:
            continue
        if isinstance(value, (*CONTAINERS, CausalStudy)) or nw.dependencies.is_into_dataframe(
            value
        ):
            continue
        seen[id(value)] = (path, value)
        stack.extend((path + step, item) for step, item in _parts(value))
    return seen


def is_mutable(value: Any) -> bool:
    """Whether a caller could change ``value`` in place: a learner, an engine or a collection.

    What a frozen dataclass holds is judged on its own, so a fitted policy is not one.
    """
    if isinstance(value, (np.ndarray, list, dict, set, deque)):
        return True
    params = getattr(type(value), "__dataclass_params__", None)
    return callable(getattr(value, "fit", None)) and not (params is not None and params.frozen)


class HandedIn:
    """What the caller passed at each outermost entry of the library, while it is active."""

    def __init__(self) -> None:
        self.objects: dict[int, Any] = {}
        self._depth = 0

    def _record(self, *given: Any) -> None:
        for _, value in walk(given).values():
            if is_mutable(value):
                self.objects[id(value)] = value

    def _entry(self, method: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(method)
        def recorded(owner: Any, *args: Any, **kwargs: Any) -> Any:
            if not self._depth:
                # ``args`` and ``kwargs`` themselves are made by this call.
                self._record(owner, *args, *kwargs.values())
            self._depth += 1
            try:
                return method(owner, *args, **kwargs)
            finally:
                self._depth -= 1

        return recorded

    def watch(self, patch: pytest.MonkeyPatch) -> None:
        """Record at the study's entries and at each fit entry of an engine."""
        entries = [
            (CausalStudy, "__init__"),
            (CausalStudy, "identify"),
            (IdentifiedEffect, "estimate"),
            *fit_entries(),
        ]
        for owner, name in entries:
            patch.setattr(owner, name, self._entry(vars(owner)[name]))

    def reached_from(self, result: Any) -> dict[str, str]:
        """Each recorded object that ``result`` still shares, by path."""
        found = {}
        arrays = [item for item in self.objects.values() if isinstance(item, np.ndarray)]
        for path, value in walk(result).values():
            if self.objects.get(id(value)) is value:
                found[path] = type(value).__name__
            elif isinstance(value, np.ndarray) and any(
                np.may_share_memory(value, array) for array in arrays
            ):
                found[path] = "memory of an array"
        return found


def fit_entries() -> list[tuple[type, str]]:
    """Each public fit entry an engine defines in its own body, with ``_fit_levels``."""
    return [
        (owner, name)
        for owner in sorted(
            engines.engine_classes() | engines.standalone_engines(), key=lambda cls: cls.__name__
        )
        for name in ("fit", "fit_data", "refit", "_fit_levels")
        if name in vars(owner)
    ]


def share_as_before(patch: pytest.MonkeyPatch) -> None:
    """Mutation: a fit keeps the caller's own learners, settings and question."""
    patch.setattr(settled_module, "own_copy", lambda value, memo: value)
    patch.setattr(study_module, "own_copy", lambda value, memo: value)

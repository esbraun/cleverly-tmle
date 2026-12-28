"""Find every array a data container holds, and the containers a result holds (X346)."""

from __future__ import annotations

import types
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

from cleverly.data import CausalData
from cleverly.longitudinal import LongitudinalData
from cleverly.survival._longitudinal_data import ContinuousLongitudinalData
from cleverly.survival.data import ContinuousSurvivalData

#: The four containers. ``MediationData`` is a ``CausalData``.
CONTAINERS = (CausalData, LongitudinalData, ContinuousSurvivalData, ContinuousLongitudinalData)


def _children(value: Any) -> Iterator[tuple[str, Any]]:
    if isinstance(value, (type, types.FunctionType, types.MethodType)):
        return
    if type(value).__module__.startswith("cleverly"):
        # By attribute: a result is also a mapping of its estimates, and the levels of a
        # treatment without arms are a tuple that refuses a read.
        for name, item in getattr(value, "__dict__", {}).items():
            yield f".{name}", item
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield f"[{key!r}]", item
    elif isinstance(value, (list, tuple, set, frozenset)):
        for index, item in enumerate(value):
            yield f"[{index}]", item


def _walk(root: Any, *, enter_containers: bool) -> Iterator[tuple[str, Any]]:
    """Every object reachable from ``root``, once each, with its path."""
    seen: dict[int, Any] = {}
    stack = [("", root)]
    while stack:
        path, value = stack.pop()
        if id(value) in seen:
            continue
        seen[id(value)] = value
        yield path, value
        if enter_containers or not isinstance(value, CONTAINERS):
            stack.extend((path + step, item) for step, item in _children(value))


def arrays_of(container: Any) -> dict[str, np.ndarray]:
    """Each array in ``container``, its tuples and the records it holds, by path."""
    return {
        path: value
        for path, value in _walk(container, enter_containers=True)
        if isinstance(value, np.ndarray)
    }


def containers_of(result: Any) -> dict[str, Any]:
    """Each data container reachable from ``result``, by path."""
    return {
        path: value
        for path, value in _walk(result, enter_containers=False)
        if isinstance(value, CONTAINERS)
    }


def writable_arrays(result: Any) -> list[str]:
    """The path of every container array in ``result`` that an ordinary write can change."""
    return [
        where + path
        for where, container in containers_of(result).items()
        for path, array in arrays_of(container).items()
        if array.flags.writeable
    ]

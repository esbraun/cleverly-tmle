"""Leave internal keywords out of the signature that help and the reference pages show."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, TypeVar, cast

T = TypeVar("T")


def hide_parameters(*names: str) -> Callable[[type[T]], type[T]]:
    """Hide the private parameters of a result class, and the named ones.

    The initializer still takes them, because ``dataclasses.replace`` passes every field.

    Parameters
    ----------
    *names : str
        Public parameters that carry an internal record.

    Returns
    -------
    callable
        A decorator for the class.
    """

    def apply(cls: type[T]) -> type[T]:
        shown = inspect.signature(cls)
        cast(Any, cls).__signature__ = shown.replace(
            parameters=[
                p
                for p in shown.parameters.values()
                if not p.name.startswith("_") and p.name not in names
            ]
        )
        return cls

    return apply

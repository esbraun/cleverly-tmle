"""Shared argument checks for the dataset generators.

Every generator reads a bad size, cluster size or non-finite parameter the same way: a
``ValueError`` that names the argument, before any draw.
"""

from __future__ import annotations

import math
from numbers import Integral, Real

__all__ = [
    "check_cluster_size",
    "check_finite",
    "check_nodes",
    "check_probability",
    "check_size",
]


def check_size(value: object, name: str = "n") -> int:
    """Return ``value`` as an int if it is an integer of at least 1, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer; got {value!r}")
    return int(value)


def check_cluster_size(
    value: object, name: str = "cluster_size", *, optional: bool = True
) -> int | None:
    """Return an integer of at least 2, or ``None`` when ``optional``; else raise ``ValueError``."""
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 2:
        allowed = "an integer >= 2 or None" if optional else "an integer >= 2"
        raise ValueError(f"{name} must be {allowed}; got {value!r}")
    return int(value)


def check_finite(**values: object) -> None:
    """Raise ``ValueError`` naming the first argument that is not a finite real number."""
    for name, value in values.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"{name} must be a finite number; got {value!r}")


def check_probability(**values: object) -> None:
    """Raise ``ValueError`` naming the first argument that is not a number in ``[0, 1]``."""
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, Real) or not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} must be a probability in [0, 1]; got {value!r}")


def check_nodes(value: object, name: str = "nodes") -> int:
    """Return a quadrature node count of at least 1, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1; got {value!r}")
    return int(value)

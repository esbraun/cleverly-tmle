"""Read a grid argument: one real number or a sequence of them.

A sensitivity sweep takes its grid as one value or several.  Reading that by
``isinstance(value, (int, float))`` misses ``numpy.int64`` and a 0-d array, and iterating
anything else reads ``"12"`` as the grid ``("1", "2")``.  :func:`real_grid` accepts every
real scalar, refuses a string, and names the argument in each refusal.
"""

from __future__ import annotations

import numbers
from typing import Any

import numpy as np

__all__ = ["real_grid"]


def real_grid(value: Any, name: str, *, finite: bool = True) -> tuple[float, ...]:
    """The values of a grid argument, in the order given.

    Parameters
    ----------
    value : Any
        One real number (a Python or NumPy scalar, or a 0-d array), or a sequence of them.
    name : str
        The argument's name, quoted in each refusal.
    finite : bool
        Whether every value must be finite.

    Returns
    -------
    tuple of float
        The values, at least one.

    Raises
    ------
    ValueError
        For an empty grid, a value that is not a real number, or, when ``finite``, a
        value that is not finite.
    TypeError
        For a string, which is not a sequence of numbers.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.utils.grids import real_grid
    >>> real_grid(np.int64(2), "gamma")
    (2.0,)
    >>> real_grid([1, 1.5], "gamma")
    (1.0, 1.5)
    """
    if isinstance(value, (str, bytes)):
        raise TypeError(
            f"{name} must be a number or a sequence of numbers; got the string {value!r}"
        )
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, (str, bytes)):
        raise TypeError(
            f"{name} must be a number or a sequence of numbers; got the string {value!r}"
        )
    if isinstance(value, (numbers.Number, np.generic)):
        # A scalar is a grid of one; the loop below refuses one that is not real.
        items: tuple[Any, ...] = (value,)
    else:
        try:
            items = tuple(value)
        except TypeError:
            raise TypeError(
                f"{name} must be a number or a sequence of numbers; got {type(value).__name__}"
            ) from None
    if not items:
        raise ValueError(f"{name} needs at least one value")
    out = []
    for item in items:
        if isinstance(item, np.ndarray) and item.ndim == 0:
            item = item.item()
        if isinstance(item, (str, bytes, bool, np.bool_)) or not isinstance(item, numbers.Real):
            raise ValueError(f"every {name} must be a real number; got {item!r}")
        number = float(item)
        if finite and not np.isfinite(number):
            raise ValueError(f"every {name} must be finite; got {number!r}")
        out.append(number)
    return tuple(out)

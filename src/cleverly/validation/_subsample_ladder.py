"""The fractions of the subsample ladder that ``learners()`` runs (X130 plan 2.2).

The verdict rung is 0.7, the subset test's default. The small rung is ``b/n`` with
``b = max(200, ceil(n^(2/3)))``, the size Politis and Romano (1994, sec. 2.4) suggest in
regular cases with a floor of 200 units below which most learners fail. It runs only when
``b <= n/4``, so from ``n = 800`` on.
"""

from __future__ import annotations

import math
from typing import Final

__all__ = ["LADDER_DRAWS", "VERDICT_FRACTION", "ladder_fractions", "small_rung_size"]

#: The verdict rung: the subset test's default fraction.
VERDICT_FRACTION: Final = 0.7

#: Refits per rung (power 0.93 at rho = 1.25, two-sided 5%).
LADDER_DRAWS: Final = 120

#: The fewest units of the small rung.
SMALL_RUNG_FLOOR: Final = 200


def small_rung_size(n: int) -> int | None:
    """The small rung's subsample size ``b``, or ``None`` when ``b > n/4``.

    Parameters
    ----------
    n : int
        Sampling units (clusters on a clustered fit).

    Returns
    -------
    int or None
        ``max(200, ceil(n^(2/3)))``, or ``None`` below ``n = 800``.
    """
    b = max(SMALL_RUNG_FLOOR, math.ceil(n ** (2.0 / 3.0)))
    return b if 4 * b <= n else None


def ladder_fractions(n: int) -> tuple[float, ...]:
    """The ladder ``(0.7, b/n)``, or ``(0.7,)`` when the data are too small for a small rung.

    Parameters
    ----------
    n : int
        Sampling units (clusters on a clustered fit).

    Returns
    -------
    tuple of float
        The fractions, largest first. The small rung's fraction is ``(b + 0.5) / n``, so a
        subsample keeps exactly ``b`` units.

    Examples
    --------
    >>> from cleverly.validation._subsample_ladder import ladder_fractions
    >>> [int(fraction * 1000) for fraction in ladder_fractions(1000)]
    [700, 200]
    >>> ladder_fractions(500)
    (0.7,)
    """
    b = small_rung_size(n)
    if b is None:
        return (VERDICT_FRACTION,)
    # Half a unit above b/n, so the subset draw, which keeps int(fraction * n) units, keeps
    # exactly b whatever the rounding of the division.
    return (VERDICT_FRACTION, (b + 0.5) / n)

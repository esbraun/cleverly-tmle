"""The registered studies whose committed run predates a result-determining change.

A change that moves a study's results can merge before the study is regenerated, when the
owner allows it. Until the regeneration lands, a label or verdict that a listed study licenses
still reads as before, and says in its limits that the evidence describes the earlier fit.
``tests/canonical/reruns-pending.md`` is the ledger of those runs, and
``tests/unit/test_reruns_pending.py`` holds :data:`RERUNS_PENDING` to it.

A leaf module: it imports nothing from the package.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Final

__all__ = [
    "DECIDING_UNITS",
    "RERUNS_PENDING",
    "SPARSE_ARM_VARIANCE",
    "WINDOW_FIT",
    "pending_limits",
]

#: The change of Fix-21, as a clause.
WINDOW_FIT: Final[str] = (
    "the change that fits every continuous-time hazard only up to the last target time"
)

#: The change of X151's F5 and F18, as a clause.
SPARSE_ARM_VARIANCE: Final[str] = (
    "the smaller sparse-arm leverage correction and the calibrated variance propensity"
)

#: X319's leverage correction and its count of the units that decide a coefficient, as a clause.
DECIDING_UNITS: Final[str] = (
    "the leverage correction of working-model coefficients, which hides an interval that fewer "
    "than three clusters decide"
)

#: Each registered study whose rerun is pending, and the change its committed run predates.
RERUNS_PENDING: Final[Mapping[str, str]] = MappingProxyType(
    {
        "few-cluster-longitudinal-msm": DECIDING_UNITS,
        "few-cluster-point-estimands": SPARSE_ARM_VARIANCE,
    }
)


def pending_limits(studies: Iterable[str]) -> tuple[str, ...]:
    """The limit sentence for each listed study among ``studies``, in their order.

    Parameters
    ----------
    studies : iterable of str
        The registered studies a label or verdict names as its evidence.

    Returns
    -------
    tuple of str
        One sentence per listed study, empty when none is listed.

    Examples
    --------
    >>> from cleverly._reruns_pending import pending_limits
    >>> pending_limits(["canonical-tmle"])
    ()
    """
    return tuple(
        f"The committed run of the registered {study} study predates {RERUNS_PENDING[study]}, "
        "and its rerun is pending."
        for study in dict.fromkeys(studies)
        if study in RERUNS_PENDING
    )

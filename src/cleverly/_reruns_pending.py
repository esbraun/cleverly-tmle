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

__all__ = ["RERUNS_PENDING", "WINDOW_FIT", "pending_limits"]

#: The change of Fix-21, as a clause.
WINDOW_FIT: Final[str] = (
    "the change that fits every continuous-time hazard only up to the last target time"
)

#: Each registered study whose rerun is pending, and the change its committed run predates.
RERUNS_PENDING: Final[Mapping[str, str]] = MappingProxyType(
    {
        "continuous-time-survival": WINDOW_FIT,
        "continuous-survival-bootstrap": WINDOW_FIT,
        "continuous-survival-bootstrap-cross-fitted": WINDOW_FIT,
        "continuous-survival-causes": WINDOW_FIT,
        "continuous-survival-early-interval": WINDOW_FIT,
        "continuous-survival-functionals": WINDOW_FIT,
        "continuous-survival-variance": WINDOW_FIT,
        "continuous-time-longitudinal": WINDOW_FIT,
        "refuter-calibration-continuous-survival": WINDOW_FIT,
        "learner-assessment-families": WINDOW_FIT,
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
    >>> len(pending_limits(["continuous-time-survival"]))
    1
    """
    return tuple(
        f"The committed run of the registered {study} study predates {RERUNS_PENDING[study]}, "
        "so it measured the earlier fit; its rerun on the current fit is pending."
        for study in dict.fromkeys(studies)
        if study in RERUNS_PENDING
    )

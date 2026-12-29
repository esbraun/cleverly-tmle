"""Refits of recorded draws at the outcome limit that their runs used.

A run from before ``submodel_alpha="auto"`` kept every targeted prediction in
``[0.0005, 0.9995]``.  A test that compares a refit with such a run sets that limit here, so it
still finds every other change of the fit (``tests/canonical/recorded-before.md``, X337).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from typing import Any, Final
from unittest import mock

from cleverly._support import SupportKey
from cleverly.estimators import TMLE
from cleverly.longitudinal import LTMLE

RECORDED_ALPHA: Final = 0.9995

#: The studies whose runs declare a number, that of R ``tmle`` or R ``lmtp``, and support rows of
#: the default.  Each row states the number in its limits, with the check at the default.
FIXED_NUMBER_STUDIES: Final = frozenset(
    {
        "mar-attributable-tmle",
        "mar-natural-course-tmle",
        "mtp-policy-variance",
        "stacked-mar-arm-indexed-cvtmle",
        "stacked-mar-natural-course-cvtmle",
    }
)


def _engines(root: type) -> Iterator[type]:
    yield root
    for child in root.__subclasses__():
        yield from _engines(child)


@contextmanager
def recorded_limit(*fits: Callable[..., Any]) -> Iterator[None]:
    """Fit every engine that keeps its default ``alpha`` at :data:`RECORDED_ALPHA`.

    ``fits`` names the study functions that pass an ``alpha="auto"`` default of their own.
    """
    with ExitStack() as stack:
        engines = {*_engines(TMLE), *_engines(LTMLE)}
        for call in (*(engine.__dict__.get("__init__") for engine in engines), *fits):
            defaults: dict[str, Any] | None = getattr(call, "__kwdefaults__", None)
            if defaults and defaults.get("alpha") == "auto":
                stack.enter_context(mock.patch.dict(defaults, alpha=RECORDED_ALPHA))
        yield


def without_fixed_number(slug: str, key: SupportKey) -> SupportKey:
    """The key of a study's fit at the default limit, for a study that declares a number."""
    if slug not in FIXED_NUMBER_STUDIES:
        return key
    kept = tuple(item for item in key.options if item[0] != "submodel_alpha")
    return dataclasses.replace(key, options=kept)

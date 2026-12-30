"""Fits on one split of two to four folds, for the studies and tests that measured them.

The library refuses such a fit of ``TMLE``, ``LTMLE``, ``SequentialDR`` and ``LongitudinalIPSI``
(:func:`cleverly.learners.crossfit.refuse_few_folds`, X310).  Some registered studies fitted two
or three folds before that, and the two-fold study itself is the reason for the refusal.  Their
code decorates the fit with :func:`few_folds_allowed`, so that they can run again.  The unit tests
of fold mechanics that fit two to four folds are listed in ``tests/few-fold-modules.txt``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from cleverly.learners import crossfit


@contextmanager
def few_folds_allowed() -> Iterator[None]:
    """Lower the floor of one cross-fitted split to two folds, in this process."""
    held = crossfit.MIN_SINGLE_SPLIT_FOLDS
    crossfit.MIN_SINGLE_SPLIT_FOLDS = 2  # type: ignore[misc]
    try:
        yield
    finally:
        crossfit.MIN_SINGLE_SPLIT_FOLDS = held  # type: ignore[misc]

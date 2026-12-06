"""Import CatBoost for the ``study``-marked tests, or skip them where it is not installed.

The ``study`` extra holds study-only tooling: the CatBoost member of study blip-projection's
Super Learner.  It is not in ``dev``, so the ``tests`` CI job skips these tests, and the
``study-tests`` job sets ``CLEVERLY_REQUIRE_STUDY=1`` so that a missing install fails there
instead of skipping: a skipped correctness check reads like a passing one
(``docs/development/contributing.md``, "Add an optional dependency").
"""

from __future__ import annotations

import os
from typing import Any

import pytest

REQUIRE_ENV = "CLEVERLY_REQUIRE_STUDY"


def import_catboost() -> Any:
    """The ``catboost`` module, skipping the calling test when it is absent and not required."""
    if os.environ.get(REQUIRE_ENV) == "1":
        import catboost

        return catboost
    return pytest.importorskip("catboost")

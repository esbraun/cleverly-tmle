"""Import PyTorch for the ``torch``-marked tests, or skip them where it is not installed.

The tests of :mod:`cleverly.learners.torch` need the optional extra. They skip in the jobs that
do not install it, and the ``torch`` CI job sets ``CLEVERLY_REQUIRE_TORCH=1`` so that a missing
install fails there instead of skipping: a skipped correctness check reads like a passing one
(``docs/development/contributing.md``, "Add an optional dependency").
"""

from __future__ import annotations

import os
from typing import Any

import pytest

REQUIRE_ENV = "CLEVERLY_REQUIRE_TORCH"


def import_torch() -> Any:
    """The ``torch`` module, skipping the calling module when it is absent and not required."""
    if os.environ.get(REQUIRE_ENV) == "1":
        import torch

        return torch
    return pytest.importorskip("torch")

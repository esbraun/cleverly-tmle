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


#: The package modules that import PyTorch at module level: a module that subclasses
#: ``torch.nn.Module`` cannot define its classes otherwise. The package reaches each one only
#: through a lazy ``__getattr__``, so ``import cleverly.learners.torch`` works without the extra.
#: ``test_torch_core.py::test_the_torch_module_list_is_complete`` holds the list to the source.
TORCH_MODULES = frozenset({"cleverly.learners.torch._transformer_module"})


def walkable(name: str) -> bool:
    """Whether a test that imports every package module can import ``name`` here: every module
    but those of :data:`TORCH_MODULES` when PyTorch is not installed."""
    import importlib.util

    return name not in TORCH_MODULES or importlib.util.find_spec("torch") is not None

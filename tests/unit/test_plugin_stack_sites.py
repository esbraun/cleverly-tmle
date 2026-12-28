"""The plug-in stack of the sensitivity bounds reads one BLAS, numpy's.

No fitted result shows a second BLAS: the numbers are the same and only the threads oversubscribe.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import cleverly

SENSITIVITY = Path(cleverly.__file__).parent / "sensitivity"


@pytest.mark.parametrize("name", ["_second_order", "_mechanism_stack"])
def test_the_engine_reads_numpy_blas_only(name: str) -> None:
    """Neither module imports scipy: ``scipy.linalg``'s BLAS links a second OpenBLAS, and
    calls that alternate between the two oversubscribe the threads."""
    tree = ast.parse((SENSITIVITY / f"{name}.py").read_text(encoding="utf-8"))
    imported = [
        alias.name if isinstance(node, ast.Import) else str(node.module)
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    ]
    assert imported
    assert not [module for module in imported if module.startswith("scipy")], imported

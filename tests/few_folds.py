"""The test modules that fit one cross-fitted split of two to four folds.

The library refuses such a fit of ``TMLE``, ``LTMLE``, ``SequentialDR`` and ``LongitudinalIPSI``
(X310).  The modules in ``tests/few-fold-modules.txt`` check the mechanics of a fit at a small fold
count, where a fit is cheap and its numbers can be worked out by hand.  ``tests/conftest.py`` lowers
the floor to two folds for them and for the modules that import one, and for no other module.  A new
test takes five folds or more, so add a module here only when its subject needs fewer.
``tests/unit/test_few_folds.py`` checks the refusal itself, with the floor as it ships.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LISTED = Path(__file__).with_name("few-fold-modules.txt")


def modules() -> frozenset[str]:
    """The listed modules, as paths from the repository root."""
    lines = LISTED.read_text(encoding="utf-8").splitlines()
    return frozenset(line for line in lines if line and not line.startswith("#"))


def _imports(source: str) -> set[str]:
    """The last names of the modules that a source file imports, and of the names it takes."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            names |= {(node.module or "").rpartition(".")[2], *(a.name for a in node.names)}
        elif isinstance(node, ast.Import):
            names |= {alias.name.rpartition(".")[2] for alias in node.names}
    return names


def allowed(path: Path) -> bool:
    """Whether a module is listed, or takes its fits from a listed one."""
    listed = modules()
    if path.relative_to(ROOT).as_posix() in listed:
        return True
    return bool(_imports(path.read_text(encoding="utf-8")) & {Path(name).stem for name in listed})

"""The ``tests`` modules a study is computed with, read statically from its imports.

``tests/unit/test_study_provenance.py`` holds each manifest to this list, and
:mod:`~tests.studies.evidence.ci_scope` selects the studies a pull request edits with it.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
from pathlib import Path

from tests.studies.evidence.registry import ROOT

#: Shared machinery a study may import without naming it in its manifest. ``tests/ci_timings.py``,
#: ``tests/tiers.py`` and ``tests/memory_budget.py`` reach a study only through
#: ``tests/conftest.py``: they schedule CI shards, choose a tier and watch each test's memory, and
#: compute nothing a study publishes. ``tests/few_folds.py`` and ``tests/studies/fold_floor.py``
#: only lift the refusal of a split of two to four folds: a fit that runs returns the same numbers.
FRAMEWORK_PREFIXES = ("tests/studies/evidence/",)
FRAMEWORK_FILES = frozenset(
    {
        "tests/parallel.py",
        "tests/ci_timings.py",
        "tests/tiers.py",
        "tests/memory_budget.py",
        "tests/few_folds.py",
        "tests/studies/fold_floor.py",
    }
)


def is_framework(path: str) -> bool:
    return path in FRAMEWORK_FILES or path.startswith(FRAMEWORK_PREFIXES)


def module_path(dotted: str, root: Path = ROOT) -> str | None:
    """The repository-relative source file of a ``tests`` module, or ``None`` for a package."""
    parts = dotted.split(".")
    if parts[0] != "tests":
        return None
    candidate = root.joinpath(*parts).with_suffix(".py")
    if candidate.is_file():
        return candidate.relative_to(root).as_posix()
    return None


def imported_modules(path: str, root: Path = ROOT) -> set[str]:
    """Every ``tests`` module that the source file at ``path`` names in an import statement.

    Imports anywhere in the file count, including ones inside functions, because a study
    commonly defers an import to keep module import cheap.
    """
    source = root / path
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    package = Path(path).with_suffix("").parts[:-1]
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - (node.level - 1)]
                prefix = ".".join((*base, *(node.module.split(".") if node.module else ())))
            else:
                prefix = node.module or ""
            # ``from tests import discrete_law_mar`` imports a submodule, while
            # ``from tests.conftest import OracleOutcome`` imports a name from a module.
            names = [prefix, *(f"{prefix}.{alias.name}" for alias in node.names)]
        else:
            continue
        for name in names:
            resolved = module_path(name, root)
            if resolved is not None:
                found.add(resolved)
    return found


def study_specific_imports(
    entry_points: Iterable[str],
    imports: Callable[[str], Iterable[str]] = imported_modules,
) -> frozenset[str]:
    """Entry points plus every non-framework ``tests`` module they reach transitively."""
    seen: set[str] = set()
    pending = [path for path in entry_points if not is_framework(path)]
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        pending.extend(
            module for module in imports(path) if module not in seen and not is_framework(module)
        )
    return frozenset(seen)


__all__ = [
    "FRAMEWORK_FILES",
    "FRAMEWORK_PREFIXES",
    "imported_modules",
    "is_framework",
    "module_path",
    "study_specific_imports",
]

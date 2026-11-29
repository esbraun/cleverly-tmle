"""Every test module has a tier, and a study test cannot fall onto every interpreter unseen."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from tests import tiers
from tests.conftest import ROOT

UNIT = ROOT / "tests" / "unit"


def _imports_study_code(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        if any(re.match(r"tests\.(studies|canonical)(\.|$)", name) for name in names):
            return True
    return False


def test_the_tier_lists_name_existing_modules_once() -> None:
    stems = {path.stem.removeprefix("test_") for path in UNIT.glob("test_*.py")}
    assert not tiers.ONCE & tiers.EVERY_WITH_STUDY_IMPORTS
    assert sorted(tiers.ONCE - stems) == []
    assert sorted(tiers.EVERY_WITH_STUDY_IMPORTS - stems) == []


def test_a_module_that_imports_study_code_declares_its_tier() -> None:
    # Add the module to `tests.tiers.ONCE` when its subject is a committed artifact, a study's
    # declaration or a document, and to `EVERY_WITH_STUDY_IMPORTS` when it checks the library
    # and only borrows a study's law or helpers.
    listed = tiers.ONCE | tiers.EVERY_WITH_STUDY_IMPORTS
    undeclared = sorted(
        path.name
        for path in UNIT.glob("test_*.py")
        if _imports_study_code(path) and path.stem.removeprefix("test_") not in listed
    )
    assert undeclared == []


def test_the_tier_of_a_path() -> None:
    assert tiers.tier_of(UNIT / "test_method_evidence.py") == "once"
    assert tiers.tier_of(UNIT / "test_capability_row_sweep.py") == "every"
    assert tiers.tier_of(ROOT / "tests" / "e2e" / "test_ltmle.py") == "every"

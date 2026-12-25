"""Every test module has a tier, and a study test cannot fall onto every interpreter unseen."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests import conftest, tiers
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


def test_a_shard_imports_its_own_tier_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    once, every = UNIT / "test_method_evidence.py", UNIT / "test_capability_row_sweep.py"

    def ignored(tier: str, path: Path) -> bool:
        monkeypatch.setenv(tiers.TIER_ENV, tier)
        return bool(conftest.pytest_ignore_collect(path, None))

    assert [ignored("once", path) for path in (once, every)] == [False, True]
    assert [ignored("every", path) for path in (once, every)] == [True, False]
    # Unset, a run holds both tiers, and a file that is no test module is never the hook's.
    assert not any(ignored("", path) for path in (once, every))
    assert not any(ignored(tier, UNIT / "_study_support.py") for tier in tiers.TIERS)


def test_a_study_s_frames_are_freed_after_its_last_check() -> None:
    freed: list[str] = []

    def item(slug: str, name: str = "test_method_evidence.py") -> SimpleNamespace:
        return SimpleNamespace(
            path=UNIT / name,
            callspec=SimpleNamespace(params={"slug": slug}),
            module=SimpleNamespace(forget_the_study=lambda: freed.append(slug)),
        )

    conftest.pytest_runtest_teardown(item("a"), item("a"))
    assert freed == []
    conftest.pytest_runtest_teardown(item("a"), item("b"))
    conftest.pytest_runtest_teardown(item("b"), item("b", "test_other.py"))
    conftest.pytest_runtest_teardown(item("c"), None)
    conftest.pytest_runtest_teardown(item("d", "test_other.py"), None)
    assert freed == ["a", "b", "c"]

"""Every use of the refusal helper is the one that replays its request through the preview."""

from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]
HELPER = "assert_refused_before_any_call"


def _uses() -> dict[Path, int]:
    """The call sites of the helper per test module, outside the module that defines it."""
    out: dict[Path, int] = {}
    for path in sorted(TESTS.rglob("*.py")):
        if path.name == "_declaration_support.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        calls = sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and (
                (isinstance(node.func, ast.Name) and node.func.id == HELPER)
                or (isinstance(node.func, ast.Attribute) and node.func.attr == HELPER)
            )
        )
        if calls:
            out[path] = calls
    return out


def test_every_use_of_the_refusal_helper_replays_through_the_preview() -> None:
    """Each module that calls the helper imports it from the declaration support module.

    A module that defined its own helper of that name, or imported one from elsewhere, would
    check its refusals without the preview replay.
    """
    uses = _uses()
    assert uses, f"no test calls {HELPER}"
    for path in uses:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "tests.unit._declaration_support"
            and any(alias.name == HELPER and alias.asname is None for alias in node.names)
            for node in ast.walk(tree)
        )
        defined = any(
            isinstance(node, ast.FunctionDef) and node.name == HELPER for node in ast.walk(tree)
        )
        assert imported and not defined, f"{path.relative_to(TESTS)} does not use the helper"
    # The helper itself replays: its body calls the parity check.
    support_tree = ast.parse((TESTS / "unit" / "_declaration_support.py").read_text())
    (helper,) = (
        node
        for node in support_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == HELPER
    )
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "assert_preview_parity"
        for node in ast.walk(helper)
    )

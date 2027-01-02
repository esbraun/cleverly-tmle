"""Every step that writes a support record works beneath the width, or runs before the width is read."""

from __future__ import annotations

import ast
from pathlib import Path

import cleverly

#: The modules whose functions can write the record of a longitudinal estimate.
REACHED = (
    "_support.py",
    "inference/results.py",
    "estimators/_arm_leverage.py",
    "longitudinal",
    "study.py",
)


#: The steps that read a record without its width, by :func:`~cleverly._support.under_width` or by
#: :func:`~cleverly._support.without_width`, and write the width last.
BENEATH = {
    "_support.py": {
        "with_width",
        "_with_condition",
        "without_policy_tie",
        "_combined",
        "_combine",
        "experimental_for",
        "_unmeasured",
        "_qualify_point",
        "replay_support",
        "band_support",
    },
    "inference/results.py": {"derived_bootstrap"},
    "estimators/_arm_leverage.py": {"_noted"},
    "longitudinal/estimator.py": {"LongitudinalResult._qualify_restricted.qualify"},
}


#: The steps that run before any width is read, and constants.
BEFORE = {
    "longitudinal/estimator.py": {"_estimates"},
    "_support.py": {"", "_configuration_support"},
    "inference/results.py": {"_finalize_bootstrap", "attach_bootstrap.summary"},
    "estimators/_arm_leverage.py": {"_sparse_support.noted"},
    "study.py": {""},
}


#: The steps that change the record of a point estimate alone, which carries no width of its own.
POINT = {"_support.py": {"point_contrast_gap", "with_reference_advice"}}


def record_writers(tree: ast.Module) -> set[str]:
    """The functions that build a support record, or replace its label or its reason."""
    found: set[str] = set()

    def walk(node: ast.AST, scope: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            named = isinstance(child, ast.FunctionDef | ast.ClassDef)
            if isinstance(child, ast.Call):
                called = getattr(child.func, "id", getattr(child.func, "attr", ""))
                changed = {item.arg for item in child.keywords}
                if called == "Support" or (called == "replace" and "reason" in changed):
                    found.add(".".join(scope))
            walk(child, (*scope, child.name) if named else scope)

    walk(tree, ())
    return found


def test_every_step_that_writes_a_record_is_known() -> None:
    """A new step must work beneath the width, or write its record before the width is read."""
    root = Path(cleverly.__file__).parent
    found = {
        (path.relative_to(root).as_posix(), step)
        for name in REACHED
        for path in (sorted((root / name).rglob("*.py")) or [root / name])
        for step in record_writers(ast.parse(path.read_text(encoding="utf-8")))
    }
    known = [
        (path, step) for part in (BENEATH, BEFORE, POINT) for path in part for step in part[path]
    ]
    assert found == set(known)
    assert len(known) == len(set(known))

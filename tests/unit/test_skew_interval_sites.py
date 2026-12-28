"""Every copy of an outcome family carries the skew-interval flag."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

influence_module = importlib.import_module("cleverly.inference.influence")


SRC = Path(influence_module.__file__).resolve().parents[1]


#: Copies of an estimate's outcome family that do not pass the flag, with the reason.
EXEMPT = {
    ("estimators/base.py", "_unreported_ratio"): "a ratio is on the log scale",
    ("inference/results.py", "transform_estimate"): "a transform has its own scale",
    ("inference/results.py", "ratio_contrast"): "a ratio is on the log scale",
}


#: Copies that pass a constant, with the reason.
CONSTANT = {
    ("sensitivity/_limits.py", "bound_limits"): "a withheld estimate has no interval to widen",
}


def _reads_a_family(value: ast.expr) -> bool:
    """Whether ``outcome_family=`` is another estimate's, a combination of several, or cleared."""
    if isinstance(value, ast.Constant) and value.value is None:
        return True
    for node in ast.walk(value):
        if isinstance(node, ast.Attribute) and node.attr == "outcome_family":
            return True
        if isinstance(node, ast.Name) and node.id == "shared_family":
            return True
    return False


def _reads_the_flag(value: ast.expr) -> bool:
    return any(
        isinstance(node, ast.Attribute) and node.attr == "skew_interval" for node in ast.walk(value)
    )


def _copy_sites(source: str) -> list[tuple[str, str]]:
    """``(function, how it passes skew_interval)`` of each call that copies an outcome family.

    ``"dropped"`` does not pass it, ``"read"`` passes a value that reads another estimate's flag,
    and ``"constant"`` passes anything else.
    """
    found: list[tuple[str, str]] = []

    def visit(node: ast.AST, owner: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            owner = node.name
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            words = {word.arg: word.value for word in node.keywords}
            if (
                name in ("make_estimate", "ParameterEstimate", "replace")
                and "outcome_family" in words
                and _reads_a_family(words["outcome_family"])
            ):
                value = words.get("skew_interval")
                if value is None:
                    found.append((owner, "dropped"))
                else:
                    found.append((owner, "read" if _reads_the_flag(value) else "constant"))
        for child in ast.iter_child_nodes(node):
            visit(child, owner)

    visit(ast.parse(source), "")
    return found


def test_every_copy_of_an_outcome_family_carries_the_flag() -> None:
    sites = {
        (path.relative_to(SRC).as_posix(), owner, how)
        for path in sorted(SRC.rglob("*.py"))
        for owner, how in _copy_sites(path.read_text(encoding="utf-8"))
    }
    # Equality, so an exemption that no longer applies fails too.
    assert {(path, owner) for path, owner, how in sites if how == "dropped"} == set(EXEMPT)
    assert {(path, owner) for path, owner, how in sites if how == "constant"} == set(CONSTANT)
    assert {path for path, _, how in sites if how == "read"} >= {
        "estimators/_strata.py",
        "estimators/iptw.py",
        "estimators/tmle.py",
        "estimators/two_phase.py",
        "inference/influence.py",
        "inference/results.py",
        "sensitivity/_tilt_targeting.py",
        "survival/result.py",
    }


def test_the_structural_check_sees_a_copy_that_drops_the_flag() -> None:
    source = "def f(e):\n    return make_estimate(e.name, outcome_family=e.outcome_family)\n"
    assert _copy_sites(source) == [("f", "dropped")]
    fixed = source.replace("outcome_family=e", "skew_interval=False, outcome_family=e")
    assert _copy_sites(fixed) == [("f", "constant")]
    literal = "def f(e):\n    return make_estimate(e.name, outcome_family='binomial')\n"
    assert _copy_sites(literal) == []

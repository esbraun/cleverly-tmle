"""Exercise the reporting gates on invented outcomes without sampling any study stream."""

from tests.studies import caution_counts as study


def test_exact_protection_and_inconclusive_misses() -> None:
    cell = study.empty("G1")["ey1"]
    cell.update(shown=2000, silent=2000, hits=1766)
    assert study.protected(cell, 2000)
    assert not study.protected({**cell, "hits": 1765}, 2000)
    assert not study.protected({**cell, "unread": 1}, 2000)
    assert not study.protected({**cell, "shown": 0}, 2000)
    cell.update(silent=1999, misses=400)
    assert study.protected(cell, 10000)
    assert not study.protected({**cell, "misses": 401}, 10000)
    assert study.quiet({**cell, "fires": 1000}, 10000)
    assert not study.quiet({**cell, "fires": 1001}, 10000)


def test_silent_prefix_and_controls() -> None:
    table = study.empty("G1")
    cell = table["ey1"]
    cell.update(silent=1999, hits=1765)
    row = {
        "estimates": {
            "ey1": {
                "fire": True,
                "covered": True,
                "unread": False,
                "marks": [("poor_overlap", "arm 1", 4, 12)],
            }
        }
    }
    study.add(table, row)
    assert cell["silent"] == 1999 and cell["fires"] == 1
    study.add(table, row, False)
    assert cell["silent"] == 2000 and cell["hits"] == 1766
    study.add(table, row, False)
    assert cell["silent"] == 2000 and cell["hits"] == 1766
    study.add(table, row, True)
    assert cell["fires"] == 2
    assert not study.complete(table, 9999) and study.complete(table, 10000)


def test_each_control_must_discriminate(monkeypatch):
    """An invented table with one failing mean per control detects every omission."""
    import pytest

    monkeypatch.setattr(study, "truths", study.targets)
    rows = {}
    for law in study.LAWS:
        names = study.targets(law)
        bad = names[1 if law in study.CLUSTERS else 0] if law in study.OFF else None
        cells = {
            key: {"covered": key != bad, "unread": False, "marks": [], "fire": False}
            for key in names
        }
        rows[law] = [{"estimates": cells}] * study.GOAL
    study.report(rows)
    for law in study.OFF:
        with pytest.raises(RuntimeError, match=law):
            study.report({**rows, law: []})
        cells = rows[law][0]["estimates"]
        passing = {key: {**value, "covered": True} for key, value in cells.items()}
        with pytest.raises(RuntimeError, match=law):
            study.report({**rows, law: [{"estimates": passing}] * study.GOAL})


def test_study_drivers_use_the_current_reporting_fields() -> None:
    """Study constructors and table readers must use the simulation output schema."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    retired = {
        prefix + key
        for prefix in (
            "",
            "bootstrap_",
            "band_",
            "simultaneous_",
            "adjusted_",
            "pooled_",
            "fold_evaluated_",
        )
        for key in (
            "support",
            "support_reason",
            "support_evidence",
            "support_limits",
            "support_label",
        )
    }
    paths = [root / "noxfile.py"]
    for folder in ("tests/studies", "tests/diagnostics", "tests/r", "scripts"):
        paths.extend((root / folder).rglob("*.py"))
    for path in paths:
        source = path.read_text(encoding="utf-8")
        if not any(key in source for key in ("support", "OutcomeTailWarning", "Status")):
            continue
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value not in retired - {"support"}, (path.name, node.lineno)
                assert node.value not in {"OutcomeTailWarning", "Status"}, (path.name, node.lineno)
            if isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] in {
                "ReplicationRecord",
                "EstimandSummary",
            }:
                assert not retired.intersection(k.arg for k in node.keywords), (
                    path.name,
                    node.lineno,
                )
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.slice, ast.Constant)
                and node.slice.value in retired
                and isinstance(node.value, ast.Call)
            ):
                assert ast.unparse(node.value.func).split(".")[-1] not in {
                    "total",
                    "to_frame",
                    "to_dict",
                }, (path.name, node.lineno)
            if isinstance(node, ast.ImportFrom):
                assert "OutcomeTailWarning" not in {a.name for a in node.names}, path.name

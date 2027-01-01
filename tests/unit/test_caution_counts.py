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

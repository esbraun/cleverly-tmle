"""Boundary cases for the three readings, without any screen draws."""

import pytest

from tests.studies.interval_reading import compare, controls, decision, flags, rates


def test_denominators():
    def row(hit, shown):
        return {"covered": hit, "shown": shown, "requested": 400}

    assert flags([]) == (False, False)
    assert flags([row(0, 0)]) == (False, True)
    assert flags([row(324, 360)]) == (False, False)
    assert flags([row(324, 359)]) == (False, True)
    assert flags([row(400, 400), row(323, 360)]) == (True, True)


def test_second_batch():
    assert [decision("B", n, 60) for n in (41, 42, 47, 48)] == ["miss", "extend", "extend", "met"]
    assert decision("B", 95, 120) == "miss"
    assert decision("B", 96, 120) == "met"
    with pytest.raises(ValueError):
        decision("B", 96, 119)


def test_ordinary():
    assert decision("C", 6, 60) == "met"
    assert decision("C", 7, 60) == "miss"


def test_fisher():
    def row(hit, shown):
        return {"covered": hit, "shown": shown, "failed": 4000 - shown, "withheld": 0}

    for pair in ((row(0, 0), row(0, 4000)), (row(0, 4000), row(0, 0))):
        p = rates(*pair, 4000)
        assert "conditional" not in p and p["shown"] < 0.0005 and p["failed"] < 0.0005
    p = rates(row(1900, 2000), row(1900, 4000), 4000)
    assert p["covered"] == 1 and p["conditional"] < 0.0005
    assert p["withheld"] == 1


def test_grid():
    other = {"exact": 0.5, "truth": 0.0}
    row = {"failed": 0, "withheld": 0, "shown": 4000, "covered": 2000, "truth": 1e-10}
    sample = {"groups": [[1]], "rows": {"as fitted": row, "highest": dict(row, truth=0.7)}}
    expected = {"groups": [[1]], "rows": {"as fitted": other, "highest": dict(other, truth=0.7)}}
    assert compare(sample, expected, 4000) == []
    controls(sample, expected, 4000, 2)
    assert compare(dict(sample, groups=[[0]]), expected, 4000) == ["groups"]
    reversed_rows = dict(reversed(list(sample["rows"].items())))
    assert compare(dict(sample, rows=reversed_rows), expected, 4000) == ["rows"]
    row["truth"] = 1.01e-10
    assert compare(sample, expected, 4000) == ["truth"]
    row.update(truth=0, covered=2110)
    assert compare(sample, expected, 4000) == []
    row["covered"] = 2111
    assert compare(sample, expected, 4000) == ["covered"]
    row.update(covered=2000, shown=3999, withheld=1)
    assert compare(sample, expected, 4000) == ["withheld", "shown"]

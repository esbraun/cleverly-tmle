"""Census, interval and binary gate controls."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from cleverly.utils.quantiles import beta_quantile
from tests.studies.evidence import inference
from tests.studies.evidence import reading as rd
from tests.studies.evidence import shards as sh
from tests.unit.test_study_shards import fixture_plan


def test_withheld():
    pairs = inference.binary_pairs
    assert pairs(99, 0, 90, 1, 1, 0)["shown_upper"] == (91, 100)
    assert pairs(99, 0, 90, 1, 0, 0)["delivered_floor"] == (90, 100)
    assert pairs(99, 0, 90, 1, 0, 1)["maximum_withheld"] == (1, 100)
    assert pairs(100, 1, 90, 0, 0, 0)["shown_upper"] == (90, 99)
    assert pairs(100, 1, 90, 0, 0, 0)["delivered_floor"] == (90, 100)
    assert pairs(100, 1, 90, 0, 0, 0)["maximum_withheld"] == (1, 100)
    assert pairs(1, 1, 0, 0, 0, 0)["shown_upper"] is None
    for bad in ((1, 2, 0, 0, 0, 0), (1, 1, 1, 0, 0, 0), (1, 0, 1, 1, 1, 1), (True, 0, 0, 0, 0, 0)):
        with pytest.raises(ValueError):
            pairs(*bad)
    for n in range(1, 6):
        for w in range(n + 1):
            for h in range(n - w + 1):
                for k in range(4):
                    for j in range(k + 1):
                        for v in range(k - j + 1):
                            got = pairs(n, w, h, k, j, v)
                            s = n - w + k - v
                            expected = [
                                (h + j, n + k),
                                *(([(h + j, s)] * 2) if s else [None, None]),
                                (h + j + w + v, n + k),
                                (w + v, n + k),
                                (s, n + k),
                                (w + v, n + k),
                            ]
                            assert list(got.values()) == expected
                            if s:
                                x = h + j
                                ci = inference.clopper_pearson(
                                    *got["shown_upper"], confidence_level=0.99
                                )
                                assert ci.low == pytest.approx(
                                    beta_quantile(0.005, x, s - x + 1) if x else 0
                                )
                                assert ci.high == pytest.approx(
                                    beta_quantile(0.995, x + 1, s - x) if x < s else 1
                                )


def test_verdicts():
    def judge(leg, pair, limit):
        if leg == "maximum_withheld":
            return pair[0] / pair[1] <= limit
        ci = inference.clopper_pearson(*pair, confidence_level=0.99)
        return ci.low >= limit if leg == "delivered_floor" else ci.high < limit

    for n, w, h, k, rule, limit in (
        (7992, 8, 7415, 8, "delivered_floor", 0.92),
        (7992, 8, 7281, 8, "shown_upper", 0.92),
        (980, 20, 0, 20, "maximum_withheld", 0.02),
    ):
        gate = {"legs": {rule: limit}, "minimum": 1}
        assert rd.Counts(n, w, h, 0).passes(rule, gate, judge) == (rule != "maximum_withheld")
        assert not rd.Counts(n, w, h, k).passes(rule, gate, judge)
    gate = {"legs": {"shown_upper": 0.08}, "minimum": 1}
    assert judge("shown_upper", (126, 2000), 0.08)
    assert not rd.Counts(2000, 600, 126, 0).passes("shown_upper", gate, judge)
    assert not rd.Counts(1, 1, 0, 0).passes("shown_upper", gate, judge)
    assert rd.Counts(1, 1, 0, 0).rates == (0, None)
    assert rd.Counts(1, 1, 0, 0).passes("report", {}, judge) is None
    assert not rd.Counts(1000, 999, 0, 0).passes(
        "shown_upper", gate | {"minimum": 2}, lambda *args: True
    )
    assert not rd.Counts(10, 0, 0, 1).passes("forbidden", gate, judge)
    assert rd.Counts(100, 2, 0, 0).passes(
        "maximum_withheld", {"legs": {"maximum_withheld": 0.02}}, judge
    )
    with pytest.raises(ValueError):
        rd.count_row(3, 1, 1, 1, 2)
    assert rd.count_row(3, 1, 1, 1, 1) == rd.Counts(2, 1, 1, 1)


def test_size_boundary():
    from tests.studies.evidence.properties import _flags

    def upper(pair):
        return inference.clopper_pearson(*pair, confidence_level=0.99).high

    values = pd.Series([1.0] * 130 + [0.0] * 1870)
    assert upper((int(values.sum()), len(values))) > 0.08
    values[0] = np.nan
    assert upper((int(values.sum()), len(values))) < 0.08
    with pytest.raises(ValueError):
        _flags(values)
    assert upper((129, 1999)) == pytest.approx(0.080004526)
    assert not rd.Counts(1999, 0, 129, 1).passes(
        "shown_upper",
        {"legs": {"shown_upper": 0.08}, "minimum": 1},
        lambda leg, pair, line: upper(pair) <= line,
    )


def test_hits():
    row = {
        "truth": 1,
        "low": 1,
        "high": 2,
        "covered": True,
        "withheld": np.bool_(False),
        "std_error": 0.1,
    }

    def check(data):
        return rd.coverage(data, truth=1, sentinel="zero")

    assert check(row) == (0, 1)
    assert check(row | {"low": None, "high": None, "covered": 0, "withheld": 1}) == (1, 0)
    for change in (
        {"truth": 0},
        {"covered": 0},
        {"low": 3},
        {"high": None},
        {"std_error": 0},
        {"low": None, "high": None, "withheld": 1},
    ):
        with pytest.raises(ValueError):
            check(row | change)
    with pytest.raises(ValueError):
        check({})
    for value in (1 - 1e-12, "1", pd.NA, np.nan, np.inf, -np.inf, None, 2, 1j):
        with pytest.raises(ValueError):
            rd.bit(value)
    assert [rd.bit(x) for x in (True, np.bool_(True), np.int64(0), np.float64(1))] == [1, 1, 0, 1]


def test_rows():
    p = fixture_plan()
    last = p.tasks[-1]
    exact = replace(last, request=sh.canonical(sh.decode(last.request) | {"attempt": 1}))
    p = replace(p, tasks=(*p.tasks[:-1], exact))
    rows = pd.DataFrame({"family": ["test"] * 4, "replicate": range(4), "arm": [""] * 4})

    def read(frame, failures=None, validate=lambda r: [("coverage", 0, 1)]):
        return rd.read(
            p,
            frame,
            pd.DataFrame(failures),
            identify=lambda r: sh.Output(r["family"], "a", r["replicate"], r["arm"]),
            validate=validate,
        )

    assert read(rows).counts["coverage"] == rd.Counts(4, 0, 4, 0)
    for frame in (
        rows[:0],
        rows[:3],
        rows.assign(replicate=range(1, 5)),
        rows.assign(arm="extra"),
        rows.assign(family=None),
        rows.assign(replicate=0.5),
        rows.assign(replicate=1),
        pd.concat([rows, rows], axis=1),
        rows.assign(requested_replicates=5),
    ):
        with pytest.raises(ValueError):
            read(frame)
    with pytest.raises(ValueError, match=r"missing.*coverage"):
        read(rows, validate=lambda r: [])
    f = {
        "group_id": rd.group(p.tasks[-1]),
        "class": "fitting_failure",
        "implementation": "local",
        "replicates": "3",
        "scenarios": "a",
        "seed": "3",
        "attempt": 1,
        "message": "singular",
        "stage": "cleverly fit",
        "call": "test",
    }
    for attempt in (0, -1, True, 1.5, "2", None):
        with pytest.raises(ValueError, match="Invalid failure"):
            rd.check_failure(last, f | {"attempt": attempt}, "local")
    assert read(rows[:3], [f]).counts["coverage"] == rd.Counts(3, 0, 3, 1)
    for change in (
        {"attempt": 2},
        {"class": "invented"},
        {"group_id": "foreign"},
        {"scenarios": "wrong"},
        {"seed": "4"},
    ):
        with pytest.raises(ValueError):
            read(rows[:3], [f | change])
    with pytest.raises(ValueError, match="repeated"):
        read(rows, [f])
    alone = replace(exact, cell="alone")
    p = replace(p, tasks=(*p.tasks[:-1], alone))
    with pytest.raises(ValueError, match=r"No surviving fit.*alone"):
        read(rows[:3], [f | {"group_id": rd.group(alone)}])
    with pytest.raises(ValueError, match="Missing withheld rule"):
        replace(p, rules=())


def test_direct_children():
    p = fixture_plan()
    frames = [pd.DataFrame({"replicate": [t.replicate]}) for t in p.tasks]

    def check(frames):
        return rd.read_merged(
            p,
            ((t, f, None) for t, f in zip(p.tasks, frames, strict=True)),
            identify=lambda r: sh.Output("test", "a", r["replicate"]),
            validate=lambda r: [("coverage", 0, 1)],
            direct=lambda t: t.outputs,
            expand=lambda t, f: f,
        )

    assert check(frames).counts["coverage"] == rd.Counts(4, 0, 4, 0)
    with pytest.raises(ValueError, match="Row mismatch"):
        check(frames[::-1])


def test_loss_verdicts():
    def share(leg, pair, limit):
        return pair[0] / pair[1] <= limit

    gate = {"legs": {"maximum_withheld": 0.02}}
    assert rd.Counts(1000, 20, 0, 0).passes("maximum_withheld", gate, share)
    assert not rd.Counts(1000, 20, 0, 1).passes("maximum_withheld", gate, share)

    def floor(leg, pair, limit):
        return pair[0] / pair[1] >= limit

    gate = {"legs": {"delivered_floor": 0.5}}
    assert rd.Counts(10, 0, 10, 0).passes("forbidden", gate, floor)
    assert not rd.Counts(10, 0, 10, 1).passes("forbidden", gate, floor)
    # A study judge must also see the observed denominator before completion.
    assert not rd.Counts(10, 0, 10, 1).passes(
        "delivered_floor", gate, lambda leg, pair, limit: pair[1] >= 11
    )


def test_availability_population():
    p = fixture_plan()
    original = p.spec["gates"]["coverage"]
    shown = original | {"availability": "availability", "minimum": 1, "legs": {"shown_floor": 0.92}}
    availability = original | {"legs": {"maximum_withheld": 0.02}}

    def bind(population):
        gates = {"coverage": shown, "availability": availability | {"population": population}}
        return replace(
            p,
            declaration=sh.canonical(p.spec | {"gates": gates}),
            rules=(("availability", "maximum_withheld"), ("coverage", "shown_only")),
        )

    bind("all")
    with pytest.raises(ValueError, match="coverage"):
        bind("another")

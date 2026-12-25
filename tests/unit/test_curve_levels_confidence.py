"""X316 confidence decision controls. No owner fits or archived data needed."""

import math
from copy import deepcopy

import pytest

from tests.studies import curve_levels_confidence as c


def _fixture(
    d=-0.05327539737371478,
    se=0.027132002123678035,
    truth=-0.06651745003361109,
    old=(1, 1),
    limits=(-0.10594175056885223, 0.00024715433080915034),
    new=(1, 0),
    index=44,
):
    original = {
        **c.META,
        "replicate": index,
        "estimate": d,
        "std_error": se,
        "truth": truth,
        "covered": old[0],
        "rejected": old[1],
    }
    view = {
        "plans": [2, 0],
        "kind": "wald",
        "interval": "wald",
        "target": {"statistic": "difference", "regimens": ["2", "0"], "visit": 3, "cause": 0},
        "numbers": {"name": c.TARGET, "psi": d, "se": se, "interval": list(limits), "alpha": 0.05},
    }
    capture = {
        "loss": None,
        "row": {**original, "covered": new[0], "rejected": new[1]},
        "views": {stage: {c.TARGET: deepcopy(view)} for stage in ("report", "repeat")},
    }
    return capture, original


def test_id_44():
    capture, original = _fixture()
    frozen = deepcopy((capture, original))
    witness = c.check(capture, original)
    assert (capture, original) == frozen
    assert witness["archive"]["limits"][1] == pytest.approx(-0.00009765038, abs=1e-11)
    assert witness["archive"]["p"] < 0.05
    assert witness["current"]["scale"] is witness["current"]["p"] is None
    assert witness["delta"] == {"covered": 0, "rejected": -1}
    assert witness["crossings"] == {
        "rejected": {"point": 0, "endpoint": "upper", "direction": "up"}
    }


@pytest.mark.parametrize("sign", [-1, 1])
def test_changes_and_endpoints(sign):
    # Both truth and zero are included, even at current endpoints.
    limits = sorted([0, 5 * sign])
    gain = c.check(*_fixture(2.5 * sign, 1, 5 * sign, (0, 1), limits, (1, 0)))
    assert gain["delta"] == {"covered": 1, "rejected": -1}
    assert gain["crossings"]["covered"]["endpoint"] == ("upper" if sign > 0 else "lower")
    assert gain["crossings"]["rejected"]["direction"] == ("down" if sign > 0 else "up")

    # Truth at the original Wald endpoint. Both decisions reverse.
    limits = sorted([0.5 * sign, 2 * sign])
    loss = c.check(*_fixture(sign, 1, sign * (1 + c.Q), (1, 0), limits, (0, 1)))
    assert loss["delta"] == {"covered": -1, "rejected": 1}
    assert loss["crossings"]["covered"]["direction"] == ("down" if sign > 0 else "up")
    assert loss["crossings"]["rejected"]["endpoint"] == ("lower" if sign > 0 else "upper")


def test_strict_publication_tie_and_unexplained_change(monkeypatch):
    monkeypatch.setattr(c.stats.norm, "sf", lambda z: 0.025)
    capture, original = _fixture(c.Q, 1, 1, (1, 0), [0, 4], (1, 0))
    assert c.check(capture, original)["publication"]["p"] == 0.05
    original["rejected"] = 1
    with pytest.raises(ValueError, match="publication rejected"):
        c.check(capture, original)
    monkeypatch.setattr(c.stats.norm, "sf", lambda z: 0.02499)
    with pytest.raises(ValueError, match="rejected crossing"):
        c.check(capture, original)


@pytest.mark.parametrize("bit", ["covered", "rejected"])
@pytest.mark.parametrize("archive", [False, True])
def test_bad_flags(bit, archive):
    capture, original = _fixture()
    row = original if archive else capture["row"]
    row[bit] ^= 1
    with pytest.raises(ValueError, match=bit):
        c.check(capture, original)
    row[bit] = 2
    with pytest.raises(ValueError, match=bit):
        c.check(capture, original)


@pytest.mark.parametrize(
    "key,value",
    [
        ("estimate", math.inf),
        ("truth", math.nan),
        ("std_error", -1),
        ("std_error", 0),
        ("std_error", math.inf),
        ("role", "negative"),
        ("cell", "other"),
        ("replicate", 45),
        ("n", 1999),
        ("requested_replicates", 1599),
        ("failed_replicates", 1),
        ("extra", 0),
        ("truth", -0.066517452),
    ],
)
def test_bad_row(key, value):
    capture, original = _fixture()
    capture["row"][key] = value
    with pytest.raises(ValueError):
        c.check(capture, original)


@pytest.mark.parametrize("stage", ["report", "repeat"])
@pytest.mark.parametrize(
    "key,value",
    [
        ("interval", [0, -1]),
        ("interval", [math.nan, 0]),
        ("interval", [-1, math.inf]),
        ("interval", [-1, 0]),
        ("alpha", 0.1),
        ("se", 0.027),
        ("psi", 0),
        ("name", "other"),
    ],
)
def test_bad_witness(stage, key, value):
    capture, original = _fixture()
    capture["views"][stage][c.TARGET]["numbers"][key] = value
    with pytest.raises(ValueError):
        c.check(capture, original)


def test_tolerance_cannot_hide_crossing():
    capture, original = _fixture(c.Q - 1e-10, 1, 1, (1, 0), [0, 4], (1, 0))
    for stage in ("report", "repeat"):
        capture["views"][stage][c.TARGET]["numbers"]["psi"] = c.Q + 1e-10
    capture["row"]["estimate"] = c.Q + 1e-10
    with pytest.raises(ValueError, match="publication rejected"):
        c.check(capture, original)
    capture, original = _fixture(0, 1, c.Q, (1, 0), [-2, 2], (1, 0))
    capture["row"]["truth"] += 1e-10
    with pytest.raises(ValueError, match="publication covered"):
        c.check(capture, original)


def test_ledger_counts_only_census(monkeypatch):
    fixtures = [
        _fixture(index=0),  # ID 44 pattern, rejection lost
        _fixture(0, 1, 3, (0, 0), [-2, 2], (0, 0), index=1),  # unchanged
        _fixture(3, 1, 5, (0, 1), [1, 5], (1, 1), index=2),  # coverage gained
    ]
    monkeypatch.setattr(c, "R", len(fixtures))
    records = []
    for phase, cases in (("smoke", fixtures[:2]), ("shard", fixtures)):
        for i, case in enumerate(cases):
            side = c.check(*case)
            records.append(
                {
                    "phase": phase,
                    "index": i,
                    "base": side,
                    "head": deepcopy(side),
                    "base_sha256": "a" * 64,
                    "head_sha256": "b" * 64,
                }
            )
    census = c.ledger(records)["census"]
    assert census["review_ids"] == [0, 2]
    assert census["transitions_old_new"] == {
        "covered": {"00": 1, "01": 1, "10": 0, "11": 1},
        "rejected": {"00": 1, "01": 0, "10": 1, "11": 1},
    }
    assert census["joint_covered_rejected"] == {
        "00": {"00": 1, "01": 0, "10": 0, "11": 0},
        "01": {"00": 0, "01": 0, "10": 0, "11": 1},
        "10": {"00": 0, "01": 0, "10": 0, "11": 0},
        "11": {"00": 0, "01": 0, "10": 1, "11": 0},
    }
    with pytest.raises(ValueError, match="order"):
        c.ledger(records[1:])
    records[-1]["head"]["current"]["covered"] = 0
    with pytest.raises(ValueError, match="paired"):
        c.ledger(records)

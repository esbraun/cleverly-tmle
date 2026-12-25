"""Synthetic recovery files only. No worker, launcher, owner or estimator entry point."""

from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from tests.studies import curve_levels_confidence as confidence
from tests.studies import curve_levels_replay as p
from tests.studies import curve_levels_resume as v


def _original(i):
    return {
        **confidence.META,
        "replicate": i,
        "estimate": 2.5,
        "std_error": 1.0,
        "truth": 5.0,
        "covered": 0,
        "rejected": 1,
    }


def _capture(i, side):
    row = {**_original(i), "covered": 1, "rejected": 0}
    report = {}
    for name in [p.TARGET, *(str(j) for j in range(14))]:
        report[name] = {
            "target": {"statistic": "difference", "regimens": ["2", "0"], "cause": 0, "visit": 3},
            "plans": [2, 0],
            "kind": "wald",
            "interval": "wald",
            "reads": [0],
            "before": {},
            "components": [],
            "numbers": {"name": name, "psi": 2.5, "se": 1.0, "interval": [0.0, 5.0], "alpha": 0.05},
        }
    return {
        "row": row,
        "loss": None,
        "input": str(i),
        "nodes": [],
        "key": {},
        "warnings": [],
        "fit_warnings": [],
        "catalog": [{"visit": 3, "columns": 23 if side == "base" else 31}],
        "views": {"report": report, "repeat": report},
    }


def _write(r, phase, side, i, *, lost=False):
    name = p._part(phase, side, 1 if phase == "smoke" else 1 + i % v.K)
    path = r.parts / name
    stamp = v.digest(p._json(p._load(path / "part.json")))
    capture = {"loss": "ValueError"} if lost else _capture(i, side)
    dest = path / f"{i:04d}.json.gz"
    p._write(dest, {"part": stamp, "index": i, "seed": p.seed(i), "capture": capture})
    return dest


@pytest.fixture
def start(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "K", 2)
    monkeypatch.setattr(p, "R", 4)
    monkeypatch.setattr(confidence, "R", 4)
    ctx = {"environment": {"python": "fixture"}, "declaration": p._declaration(v.HEAD, 2)}
    r = v.Recovery(tmp_path / "fixture", p, confidence, ctx, [_original(i) for i in range(4)])
    for phase, side, _j, name, ids in r.layout():
        if phase == "shard" and side == "head":
            continue
        directory = r.parts / name
        directory.mkdir(parents=True)
        p._write(directory / "part.json", r.header(name, ids))
        if phase == "smoke":
            for i in ids:
                _write(r, phase, side, i)
    _write(r, "shard", "base", 0)
    raw = {str(f.relative_to(r.parts).as_posix()): f.read_bytes() for f in r.parts.glob("*/*")}
    ctx["inherited"] = {k: v.digest(data) for k, data in raw.items()}
    result = v.Recovery(tmp_path / "out", p, confidence, ctx, r.originals)
    result.initialize(raw)
    return result


def test_stale_context_and_rehashed_inherited_bytes(start):
    r = start
    r.context["schema"] = 3
    with pytest.raises(ValueError, match="context"):
        r.checkpoint()
    del r.context["schema"]
    path = r.parts / "shard-base-0001" / "0000.json.gz"
    block = p._load(path)
    path.unlink()
    block["capture"]["input"] = "different"
    p._write(path, block)
    with pytest.raises(ValueError, match="inherited"):
        r.checkpoint()


def test_prefix_loss_and_receipt_mutations(start):
    r = start
    bad = _write(r, "shard", "base", 3)
    with pytest.raises(ValueError, match="prefix"):
        r.checkpoint()
    bad.unlink()
    lost = _write(r, "shard", "base", 1, lost=True)
    with pytest.raises(ValueError, match="failure"):
        r.checkpoint()
    lost.unlink()
    _write(r, "shard", "base", 1)
    r.checkpoint()
    path = r.meta / "000001.json"
    receipt = json.loads(path.read_bytes())
    receipt["previous_sha256"] = "a" * 64
    path.write_bytes(v.encode(receipt))
    with pytest.raises(ValueError, match="chain"):
        r.checkpoint()


def test_reject_swapped_side(start):
    r = start
    path = _write(r, "shard", "base", 1)
    block = p._load(path)
    path.unlink()
    name = p._part("shard", "head", 2)
    block["part"] = v.digest(p._json(r.header(name, range(1, 4, 2))))
    p._write(path, block)
    with pytest.raises(ValueError, match="key"):
        r.checkpoint()
    path.unlink()
    _write(r, "shard", "base", 1)
    rebound = p._load(path)
    path.unlink()
    rebound["capture"]["catalog"][0]["columns"] = 31
    p._write(path, rebound)
    with pytest.raises(ValueError, match="side width"):
        r.checkpoint()


def _retype_schema(path):
    value = p._load(path)
    assert type(value["declaration"]["schema"]) is int
    value["declaration"]["schema"] = 1.0
    path.unlink()
    p._write(path, value)
    assert type(p._load(path)["declaration"]["schema"]) is float


def test_interrupted_prepare_rejects_reenveloped_header(start):
    r = start
    for i in (1, 2, 3):
        _write(r, "shard", "base", i)
    r.checkpoint()
    name = p._part("shard", "head", 1)
    directory = r.parts / name
    directory.mkdir()
    path = directory / "part.json"
    p._write(path, r.header(name, p._ids("shard", 1, v.K)))
    _retype_schema(path)
    with pytest.raises(ValueError, match="header provenance"):
        r.prepare()
    assert not (r.meta / "000002.json").exists()
    assert not (r.parts / "shard-head-0002").exists()


def test_resume_adverse_report_and_verify_all_bytes(start):
    r = start
    for i in (1, 2, 3):
        _write(r, "shard", "base", i)
    with pytest.raises(ValueError, match="unreceipted"):
        r.prepare()
    r.checkpoint()
    (r.parts / "shard-head-0001").mkdir()
    r.prepare()
    for i in range(4):
        _write(r, "shard", "head", i)
    with pytest.raises(ValueError, match="receipt"):
        r.complete()
    r.checkpoint()
    reducer = SimpleNamespace(
        N=4,
        _json=v.encode,
        audit=lambda rows: {"ledger": rows, "proposal": {"additions": []}, "blockers": ["adverse"]},
        _compare_views=lambda pair, extra, row: {"id": row["index"]},
    )
    assert r.finish(reducer, {}, verify=False) == ["adverse"]
    expected = {
        path: path.read_bytes()
        for path in (
            r.parts / "merge.json",
            r.meta / "ledger.json",
            r.meta / "report.json",
            r.meta / "final.json",
        )
    }
    for path in reversed(list(expected)[1:]):
        path.unlink()
    merge = r.parts / "merge.json"
    _retype_schema(merge)
    with pytest.raises(ValueError, match="merge drift"):
        r.finish(reducer, {}, verify=False)
    assert all(not path.exists() for path in expected if path != merge)
    merge.write_bytes(expected[merge])
    assert r.finish(reducer, {}, verify=False) == ["adverse"]
    assert r.finish(reducer, {}, verify=True) == ["adverse"]
    for path, data in expected.items():
        assert path.read_bytes() == data
        path.write_bytes(data + b" ")
        with pytest.raises(ValueError):
            r.finish(reducer, {}, verify=True)
        path.write_bytes(data)


def test_admission_distinguishes_waiting_and_active_peer(start, monkeypatch):
    """Model contention at snapshot entry, without threads, workers or real locks."""
    r = start
    a, b = (p._part("shard", "base", j) for j in (1, 2))
    ids_a, ids_b = (p._ids("shard", j, v.K) for j in (1, 2))
    held = set()
    at_snapshot = False
    exits = []
    waiting = True

    class WouldWait(Exception):
        pass

    @contextmanager
    def shard(path, *, exclusive, wait):
        assert exclusive and not wait and at_snapshot
        if path.name in held:
            raise BlockingIOError
        held.add(path.name)
        try:
            yield
        finally:
            held.remove(path.name)

    @contextmanager
    def snapshot(parts, *, exclusive):
        nonlocal at_snapshot, waiting
        assert exclusive and parts == r.parts
        if at_snapshot:
            raise WouldWait
        at_snapshot = True
        try:
            if waiting:
                waiting = False
                # A owns the snapshot. B reaches admission while A is
                # checking B's recovered suffix and cannot yet take B's lock.
                with pytest.raises(WouldWait), r.admission(b, ids_b):
                    pytest.fail("peer entered an occupied snapshot")
                assert not held
            yield
        finally:
            exits.append(held.copy())
            at_snapshot = False

    monkeypatch.setattr(v, "locked", shard)
    monkeypatch.setattr(v, "snapshot_lock", snapshot)
    _write(r, "shard", "base", 1)
    with pytest.raises(ValueError, match="recovered suffix"), r.admission(a, ids_a):
        pytest.fail("A accepted an unreceipted inactive peer")
    with pytest.raises(ValueError, match="resuming shard"), r.admission(b, ids_b):
        pytest.fail("B accepted its own unreceipted suffix")
    assert exits == [set(), set()]

    r.checkpoint()
    with r.admission(b, ids_b):
        assert held == {b}
        _write(r, "shard", "base", 3)
        with r.admission(a, ids_a) as (_, _, present):
            assert held == {a, b}
            assert present == [0]
        assert held == {b}
    assert not held
    with pytest.raises(ValueError, match="recovered suffix"), r.admission(a, ids_a):
        pytest.fail("peer is no longer active")

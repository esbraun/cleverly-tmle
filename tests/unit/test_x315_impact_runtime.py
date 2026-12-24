"""Synthetic replay, budget and parity checks. No study inputs or fits."""

import math
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

from tests.diagnostics.x315_impact import run, runtime
from tests.diagnostics.x315_impact.checkpoint import Journal, decode, encode
from tests.diagnostics.x315_impact.interface import Key

tmle = import_module("cleverly.estimators.tmle")


class Synthetic:
    spent = 0
    cost = 1
    interrupt = False
    exclude = False
    original = 123

    def __init__(self):
        self.calls = []

    def anchors(self):
        return {"original": self.original}

    def preflight(self):
        self.calls.append("preflight")
        return {"exclude": self.exclude}

    def configure(self, record):
        self.exclude = record["exclude"]

    def rounds(self):
        if not self.exclude:
            for rep in (20, 21, 22):
                yield tuple(Key(route, rep, [rep]) for route in ("x", "y"))

    def evaluate(self, key):
        native = tmle.TMLE._guard_calibration(None, None)
        if native and self.interrupt:
            raise KeyboardInterrupt
        self.spent += self.cost
        self.calls.append((key.route, key.replicate, native))
        return {"native": native, "sample": key.payload, "loss": key.replicate == 21}

    def archive(self, key, preflight):
        self.calls.append(("archive", key.route))
        assert not preflight["exclude"]
        return {"result": {"native": False, "sample": key.payload, "loss": False}, "calls": []}

    def summarize(self, pairs):
        assert all(not pair.before["native"] and pair.head["native"] for pair in pairs)
        return {"pairs": len(pairs), "losses": sum(p.head["loss"] for p in pairs)}

    def run(self, path):
        return runtime.project(
            self, self.archive, Journal(path, {"v": 1}), clock=lambda: self.spent
        )


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.setattr(tmle.TMLE, "_guard_calibration", lambda *_: True)
    return Synthetic()


def test_full_rounds_and_statistical_failures(adapter, tmp_path):
    result = adapter.run(tmp_path / "j")
    assert result["round_cpu"] == [4, 4, 4]
    assert result["summary"] == {"pairs": 6, "losses": 2}
    assert result["status"] == "complete"
    assert [v for v in adapter.calls if v[0] == "archive"] == [("archive", "x"), ("archive", "y")]
    assert adapter.calls[1:4] == [("x", 20, False), ("archive", "x"), ("x", 20, True)]


def test_only_complete_rounds_admitted(adapter, tmp_path):
    adapter.cost = 850
    result = adapter.run(tmp_path / "j")
    assert result["status"] == "budget"
    assert result["requested_pairs"] == 6
    assert result["round_cpu"] == [3400]
    assert result["summary"]["pairs"] == 2


def test_full_preflight_exclusion(adapter, tmp_path):
    adapter.exclude = True
    assert adapter.run(tmp_path / "j")["summary"]["pairs"] == 0
    assert adapter.calls == ["preflight"]


def test_never_resume_a_blocked_key(adapter, tmp_path):
    adapter.archive = lambda *_: {"result": None, "calls": []}
    result = adapter.run(tmp_path / "j")
    assert result["status"] == "blocked"
    assert result["incomplete"]["stage"] == "archive"
    assert (result["attempted"], result["paired"]) == (1, 0)
    assert adapter.calls == ["preflight", ("x", 20, False)]
    new = Synthetic()
    assert new.run(tmp_path / "j") == result
    assert not new.calls


def test_promotion_blocks_before_next_key(adapter, tmp_path):
    def stop(pair):
        raise ValueError("promotion")

    adapter.check = stop
    result = adapter.run(tmp_path / "j")
    assert result["status"] == "blocked" and "promotion" in result["error"]
    assert result["incomplete"]["stage"] == "check"
    assert (result["attempted"], result["paired"]) == (1, 1)
    assert "summary" not in result


@pytest.mark.parametrize("drift", [False, True])
def test_interrupted_partner(adapter, tmp_path, drift):
    adapter.interrupt = True
    with pytest.raises(KeyboardInterrupt):
        adapter.run(tmp_path / "j")
    new = Synthetic()
    if drift:
        new.original += 1
    result = new.run(tmp_path / "j")
    if drift:
        assert result["status"] == "blocked" and not new.calls
    else:
        assert result["summary"]["pairs"] == 6
        assert new.calls[0] == ("x", 20, True)
        assert "preflight" not in new.calls
        assert result["cpu_seconds"] >= 12
        assert result["interruptions"][0]["step"] == "0/head"


def test_journal_integrity(tmp_path):
    assert decode(encode([np.bool_(True), np.int64(7), np.float64(1.5)])) == [True, 7, 1.5]
    path = tmp_path / "j"
    Journal(path, {}).append({"loss": math.nan})
    assert math.isnan(Journal(path, {}).events[-1]["loss"])
    with pytest.raises(ValueError, match="provenance"):
        Journal(path, {"changed": True})
    file = path / "00000001.json"
    row = decode(file.read_bytes())
    row["event"]["loss"] = 0
    file.write_bytes(encode(row))
    with pytest.raises(ValueError, match="chain"):
        Journal(path, {})
    with pytest.raises(TypeError):
        encode({"key": object()})


def test_source_allowlist(monkeypatch):
    changes = sorted(run._FILES)

    def git(root, command, *args):
        return {
            "rev-parse": root,
            "status": "",
            "merge-base": "old",
            "diff": "\n".join(changes),
            "ls-tree": root,
        }[command]

    monkeypatch.setattr(run, "git", git)
    assert set(run.verify_sources("new", "old", "new", "old")) == {"new", "old"}
    changes.append("tests/studies/a.py")
    with pytest.raises(ValueError, match="unexpected"):
        run.verify_sources("new", "old", "new", "old")


def test_native_trace_counts_selected_return_not_attempted_pool(monkeypatch):
    calibration = import_module("cleverly.estimators._propensity_calibration")

    def mechanism(*args, guard):
        old = calibration._encode(1)
        pooled = calibration._encode(2)
        return pooled if guard and args[5] == 0 else old

    def encoded(x):
        return SimpleNamespace(mean=np.array([x]), conditional=np.array([0]), max_weight_ratio=1)

    def observe(key):
        for reference in (0, 1):
            tmle.variance_mechanism(*([None] * 5), reference, guard=True)
        return True

    monkeypatch.setattr(calibration, "_encode", encoded)
    monkeypatch.setattr(tmle, "variance_mechanism", mechanism)
    reading = runtime.evaluate(
        SimpleNamespace(evaluate=observe), Key("r", 0, {}), force=False, trace=False, native=True
    )
    assert reading["selections"] == ["pooled", "fallback"]
    assert tmle.variance_mechanism is mechanism


def test_setup_cpu_controls_admission(adapter, tmp_path):
    adapter.spent = runtime.CAP - 599
    result = adapter.run(tmp_path / "j")
    assert result["status"] == "budget" and result["attempted"] == 0
    assert result["cpu_seconds"] == adapter.spent


def test_clean_checkpoint_charges_restart_setup_without_idle(adapter, tmp_path, monkeypatch):
    path = tmp_path / "j"
    journal = Journal(path, {"v": 1})
    replay = runtime.Replay(journal, lambda: 11)
    replay.anchors(adapter)
    replay.step("preflight", adapter.preflight)
    monkeypatch.setattr(runtime.time, "time", lambda: 10**12)
    resumed = Synthetic()
    resumed.spent = 9
    result = resumed.run(path)
    assert result["cpu_seconds"] == 11 + 9 + 12
    assert not result["interruptions"]
    assert "preflight" not in resumed.calls


@pytest.mark.parametrize("stage", ["anchors", "revalidate"])
def test_anchor_interruption_and_restart_cost(adapter, tmp_path, monkeypatch, stage):
    path = tmp_path / "j"
    journal = Journal(path, {"v": 1})
    if stage == "revalidate":
        runtime.Replay(journal, lambda: 7).anchors(adapter)

    def interrupted():
        raise KeyboardInterrupt

    adapter.spent = 17
    adapter.anchors = interrupted
    monkeypatch.setattr(runtime.time, "time", lambda: 10)
    with pytest.raises(KeyboardInterrupt):
        adapter.run(path)
    prior = 17 + (7 if stage == "revalidate" else 0)
    assert Journal(path, {"v": 1}).events[-1] == {"step": stage, "started": 10, "cpu": prior}
    monkeypatch.setattr(runtime.time, "time", lambda: 25)
    resumed = Synthetic()
    resumed.spent = 8
    result = resumed.run(path)
    assert result["cpu_seconds"] == prior + 15 + 8 + 12
    assert result["interruptions"][0]["step"] == stage


def test_interrupted_operation_can_exhaust_cap(adapter, tmp_path, monkeypatch):
    path = tmp_path / "j"
    journal = Journal(path, {"v": 1})
    journal.append({"step": "anchors", "started": 20, "cpu": 17})
    monkeypatch.setattr(runtime.time, "time", lambda: runtime.CAP + 20)
    adapter.spent = 2
    result = adapter.run(path)
    assert result["status"] == "blocked" and result["overrun_seconds"] == 19
    assert not adapter.calls

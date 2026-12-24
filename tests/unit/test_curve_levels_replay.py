"""Pure X316 replay controls. No runner, draw, owner, worker or estimator entry point."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.studies import curve_levels_replay as replay


def test_original_indices_have_one_shard_and_serial_smoke_is_separate() -> None:
    declaration = replay._declaration("a" * 40, 7)
    keys = declaration["keys"]
    assert len(set(declaration["seeds"])) == 1600
    assert keys == [
        ["interval_calibration", "three_arm_t3", "both_correct", i, 2000, 1600, "three_arm_t3"]
        for i in range(1600)
    ]
    assert list(replay._ids("smoke", 1, 7)) == [0, 1]
    assert sorted(i for j in reversed(range(1, 8)) for i in replay._ids("shard", j, 7)) == list(
        range(1600)
    )
    assert list(replay._ids("shard", 4, 7)) == list(range(3, 1600, 7))
    with pytest.raises(ValueError, match="serial"):
        replay._ids("smoke", 2, 7)
    with pytest.raises(ValueError, match="shard"):
        replay._ids("shard", 0, 7)


def test_prefix_resume_checks_hash_key_evidence_and_failure(tmp_path: Path) -> None:
    root = tmp_path / "part"
    root.mkdir()
    ids = range(1, 10, 3)
    replay._write(root / "part.json", {"name": "part"})
    row = {"replicate": 1, "estimate": 0.3, "covered": 1, "std_error": 0.1}
    path = root / "0001.json.gz"
    block = {
        "part": "pin",
        "index": 1,
        "seed": replay.seed(1),
        "capture": {"row": row, "loss": None},
    }
    replay._write(path, block)
    assert replay._inventory(root, ids, complete=False) == [1]
    assert replay._block(root, 1, "pin", {**row, "estimate": 0.3000000001}) == block["capture"]
    with pytest.raises(FileExistsError):
        replay._write(path, block)
    with pytest.raises(ValueError, match="checkpoint"):
        replay._block(root, 1, "other", row)
    for key, changed in (
        ("estimate", 0.30001),
        ("std_error", 0.11),
        ("covered", 0),
        ("replicate", 2),
    ):
        with pytest.raises(ValueError, match=key):
            replay._block(root, 1, "pin", {**row, key: changed})
    with pytest.raises(ValueError, match="prefix"):
        replay._inventory(root, ids, complete=True)
    replay._write(
        root / "0007.json.gz",
        {**block, "index": 7, "seed": replay.seed(7), "capture": {"loss": "RuntimeError"}},
    )
    with pytest.raises(ValueError, match="prefix"):
        replay._inventory(root, ids, complete=False)
    with pytest.raises(ValueError, match="failure"):
        replay._block(root, 7, "pin", row)
    manifest = root / "part.json"
    manifest.write_bytes(manifest.read_bytes().replace(b'"part"', b'"other"'))
    with pytest.raises(ValueError, match="digest"):
        replay._load(manifest)


def test_held_mask_includes_current_event_and_fractional_target() -> None:
    frame = pd.DataFrame(
        {
            "A": [2, 2, 0, 2],
            "C1": [1, 1, 1, 1],
            "Y1": [1, 0, 0, 0],
            "C2": [np.nan, 1, 1, 0],
            "Y2": [np.nan, 0, 1, np.nan],
        }
    )
    first = SimpleNamespace(
        time=1,
        at_risk=np.ones(4, bool),
        trained_on=np.array([1, 1, 0, 1], bool),
        pseudo_outcome=np.array([1, 0.25, 0.5, 0.5]),
        regression_target=None,
        targeted=np.zeros(4),
        initial=np.zeros(4),
    )
    last = SimpleNamespace(
        time=2,
        at_risk=np.array([0, 1, 0, 1], bool),
        trained_on=np.array([0, 1, 0, 0], bool),
        pseudo_outcome=np.zeros(4),
        regression_target=None,
        targeted=np.array([0.5, 0.25, 0.5, 0.5]),
        initial=np.zeros(4),
    )
    fit = SimpleNamespace(
        regimen=SimpleNamespace(label="arm2"),
        horizon=2,
        cause=None,
        obs_weights=np.ones(4),
        assignment=np.array([[2, 0], [2, 2], [2, 0], [2, 2]]),
        steps=(last, first),
    )
    a, b = replay._nodes(frame, fit)
    assert (a["plan_rows"], a["events"], a["reason"]) == (3, 5, None)
    assert (b["plan_rows"], b["events"], b["reason"]) == (1, 0, "all zero")
    first.trained_on[0] = False
    with pytest.raises(ValueError, match="mask"):
        replay._nodes(frame, fit)
    first.trained_on[0] = True
    first.pseudo_outcome[1] = 0.2
    with pytest.raises(ValueError, match="pseudo-outcome"):
        replay._nodes(frame, fit)
    assert replay._effective(np.array([1, 2]), np.array([0.5, 1])) == pytest.approx(6.25 / 4.5)


def test_read_identity_width_and_zero_units() -> None:
    node = {"visit": 3, "horizon": 3, "plan": 2, "events": 0.0}
    ratio = SimpleNamespace(unit="events", units=0.0, limit=0.02, columns=31)
    item = SimpleNamespace(
        ratio=ratio,
        role="outcome",
        cause=None,
        plan="arm2",
        horizon=3,
        visit=3,
        lower_bound=False,
        past=True,
    )
    assert replay._ratio(item, node, "head")["excess"] == "infinite"
    with pytest.raises(ValueError, match="width"):
        replay._ratio(item, node, "base")
    for key, value in (("cause", "0"), ("horizon", 2), ("plan", "arm1"), ("lower_bound", True)):
        with pytest.raises(ValueError, match="identity"):
            replay._ratio(SimpleNamespace(**{**vars(item), key: value}), node, "head")

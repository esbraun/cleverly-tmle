"""Pure X316 replay controls. No runner, draw, owner, worker or estimator entry point."""

from __future__ import annotations

import hashlib
import warnings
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


def test_merge_checks_independent_smoke_and_exact_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only file validation. Even if the fixture is removed, _merge cannot run a fit.
    monkeypatch.setattr(replay, "R", 2)
    monkeypatch.setattr(replay, "_evidence", lambda root: [{"replicate": i} for i in range(2)])
    declaration = replay._declaration("b" * 40, 2)
    root = tmp_path / "logs"
    view = {
        "target": {"regimens": ["2", "0"], "statistic": "difference", "visit": 3, "cause": 0},
        "numbers": {},
        "kind": "wald",
        "interval": "wald",
        "plans": [2, 0],
        "reads": [0],
        "components": [],
        "before": {"label": "supported"},
    }
    views = {replay.TARGET: view, **{str(j): view for j in range(14)}}
    environment = {"threads": dict.fromkeys(replay.THREADS, "1")}
    for side in ("head", "base"):
        for phase, j in (("shard", 2), ("smoke", 1), ("shard", 1)):
            name = replay._part(phase, side, j)
            path = root / name
            path.mkdir(parents=True)
            ids = list(replay._ids(phase, j, 2))
            part = {
                "name": name,
                "ids": ids,
                "declaration": declaration,
                "environment": environment,
            }
            replay._write(path / "part.json", part)
            for i in reversed(ids):
                capture = {
                    "row": {"replicate": i},
                    "input": str(i),
                    "nodes": [],
                    "key": {},
                    "loss": None,
                    "views": {"report": views, "repeat": views},
                    "catalog": [{"units": i + 1}],
                    "warnings": [],
                    "fit_warnings": [],
                }
                block = {
                    "index": i,
                    "part": replay._digest(replay._json(part)),
                    "seed": replay.seed(i),
                    "capture": capture,
                }
                replay._write(path / f"{i:04d}.json.gz", block)
    spare = root / "unclaimed"
    spare.touch()
    with pytest.raises(ValueError, match="parts"):
        replay._merge(root, declaration, verify=False)
    spare.unlink()
    smoke = root / "smoke-base-0001" / "0000.json.gz"
    original = smoke.read_bytes()
    bad = replay._load(smoke)
    bad["capture"]["input"] = "other"
    smoke.unlink()
    replay._write(smoke, bad)
    with pytest.raises(ValueError, match="serial smoke"):
        replay._merge(root, declaration, verify=False)
    smoke.write_bytes(original)
    rows = replay._merge(root, declaration, verify=False)
    assert [r["index"] for r in rows] == [0, 1]
    observed = []
    assert replay.verified_draws(root, observe=lambda i, pair: observed.append(i)) == rows
    assert observed == [0, 1]
    with pytest.raises(ValueError, match="previous merge"):
        replay._merge(root, declaration, verify=False)


@pytest.mark.parametrize("failure", ["fit", "capture", None])
def test_warning_checkpoint_sanitizes_on_success_and_unwind(
    tmp_path: Path, failure: str | None
) -> None:
    part = tmp_path / "part"
    part.mkdir()
    path = part / "0000.json.gz"
    text = "synthetic operator-only detail"

    def record() -> None:
        with replay._checkpoint(path, {"index": 0}) as log:
            with replay._stage(log, "fit"):
                warnings.warn(text, UserWarning, stacklevel=1)
                if failure == "fit":
                    raise RuntimeError(text)
            log["fit_warnings"] = [replay._warning("fit", "UserWarning", text, 2)]
            with replay._stage(log, "capture"):
                if failure == "capture":
                    warnings.warn(text, RuntimeWarning, stacklevel=1)
                    raise RuntimeError(text)
                log["loss"] = None

    if failure:
        with pytest.raises(RuntimeError, match=text):
            record()
    else:
        record()
    value = replay._load(path)["capture"]
    assert text.encode() not in replay._json(value)
    assert value["stage"] == (failure or "capture")
    assert value["loss"] == ("RuntimeError" if failure else None)
    first = {
        "category": "UserWarning",
        "stage": "fit",
        "count": 1,
        "message_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    expected = [first]
    if failure == "capture":
        expected.append({**first, "category": "RuntimeWarning", "stage": "capture"})
    assert value["warnings"] == expected
    assert value["fit_warnings"] == ([] if failure == "fit" else [{**first, "count": 2}])

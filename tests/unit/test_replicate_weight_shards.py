"""The sharded declared run of ``replicate-weight-tmle``: its shards and their merge.

The fits are replaced by a cheap stand-in that is a function of the key alone, as a real fit is
through its seed, so the test runs the shard and merge code at a smoke count (``--replicates``)
in the fast tier (design review 3, S2).
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.canonical import regenerate as driver
from tests.canonical.replicate_weight_tmle import regenerate
from tests.studies import replicate_weight_tmle as study
from tests.studies import replicate_weight_tmle_properties as properties
from tests.studies.evidence import manifest, replication
from tests.studies.evidence.manifest import write_csv

REPLICATES = 3
#: The key whose stand-in fit raises a recordable error, so the merge joins a failure record.
FAILED = ("B15", 1, "linearized")


def _draw(key: Any) -> None:
    del key


def _fit(key: Any, frame: None) -> list[dict[str, Any]]:
    """A stand-in for one key's fit: estimates around the truth, seeded by the key."""
    del frame
    name, replicate, part, budget, stream = key
    if (name, replicate, part) == FAILED:
        raise np.linalg.LinAlgError("a singular stand-in design")
    cell = study.CELLS[name]
    rng = np.random.default_rng(study.draw_seed(name, replicate, stream))
    return [
        study._row(
            cell,
            arm,
            role,
            replicate,
            budget,
            psi=study.TRUTHS[study.TARGET] + rng.normal(0.0, 0.05),
            se=0.05,
            df=30.0,
        )
        for arm, role in study.part_arms(cell, part)
    ]


def _refuse(key: Any, frame: None) -> list[dict[str, Any]]:
    raise AssertionError(f"the merge fitted {key}")


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Stand-in fits, and the shared driver's scratch under ``tmp_path``."""
    monkeypatch.setattr(properties, "_fit_key", _fit)
    monkeypatch.setattr(properties, "_draw", _draw)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    return tmp_path


def _smoke(output: Path, *flags: str) -> None:
    regenerate.main(
        ["--replicates", str(REPLICATES), "--output", str(output), "--jobs", "2", *flags]
    )


def _shards(root: Path) -> list[Path]:
    out = []
    for index in range(1, study.SHARDS + 1):
        directory = root / f"shard-{index}"
        _smoke(directory, "--shard", f"{index}/{study.SHARDS}")
        out.append(directory)
    return out


def test_the_shards_partition_the_keys_and_their_seed_streams() -> None:
    every = properties.keys(REPLICATES, regenerate.SMOKE_STREAM)
    shards = [
        properties.keys(REPLICATES, regenerate.SMOKE_STREAM, shard=index)
        for index in range(1, study.SHARDS + 1)
    ]
    assert sorted(key for shard in shards for key in shard) == sorted(every)
    for shard in shards:
        assert shard == [key for key in every if key in set(shard)]  # the unsharded order
    # A draw's seed is ``stream_seed`` of its (stream, cell, replicate) label, so each shard's
    # declared seed stream is the labels of its own cells, and no label is in two shards.
    declared = [
        {(name, replicate) for name, replicate, *_ in properties.keys(None, shard=index)}
        for index in range(1, study.SHARDS + 1)
    ]
    for index, mine in enumerate(declared):
        assert {name for name, _ in mine} == set(study.shard_cells(index + 1))
        for other in declared[index + 1 :]:
            assert not mine & other
    assert sum(map(len, declared)) == len({(k[0], k[1]) for k in properties.keys(None)})
    with pytest.raises(ValueError, match="shard 3/2"):
        study.shard_cells(3)


def test_a_merged_smoke_is_byte_identical_to_an_unsharded_one(
    stand_in: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shards = _shards(stand_in)
    holder = study.SHARD_PLAN[FAILED[0]]
    for index, shard in enumerate(shards, start=1):
        record = json.loads((shard / regenerate.SHARD_FILE).read_text(encoding="utf-8"))
        assert record["complete"] and record["shard"] == f"{index}/{study.SHARDS}"
        assert record["cells"] == list(study.shard_cells(index))
        assert (shard / regenerate.SHARD_FAILURES).exists() == (index == holder)
    # The merge fits nothing: every key comes from a shard's checkpoint.
    monkeypatch.setattr(properties, "_fit_key", _refuse)
    merged = stand_in / "merged"
    _smoke(merged, "--merge", *map(str, shards))
    monkeypatch.setattr(properties, "_fit_key", _fit)
    with replication.recording(study.STUDY.implementation) as recorded:
        rows = properties.generate_property_rows(
            n_jobs=2, budget=REPLICATES, stream=regenerate.SMOKE_STREAM
        )
    alone = stand_in / "alone.csv.gz"
    write_csv(rows, alone, compression={"method": "gzip", "mtime": 0})
    # The gzip header names its file; the bytes it holds are the run's.
    assert gzip.decompress((merged / regenerate.MERGED_ROWS).read_bytes()) == gzip.decompress(
        alone.read_bytes()
    )
    failures = pd.read_csv(merged / regenerate.MERGED_FAILURES)
    assert recorded.failures is not None
    assert len(failures) == len(recorded.failures) == 1
    assert (merged / regenerate.MERGED_SUMMARY).exists()
    joined = json.loads((merged / regenerate.MERGED_FILE).read_text(encoding="utf-8"))
    assert [entry["shard"] for entry in joined["shards"]] == [
        f"{index}/{study.SHARDS}" for index in range(1, study.SHARDS + 1)
    ]


def test_the_merge_refuses_a_gap_an_overlap_and_an_incomplete_shard(stand_in: Path) -> None:
    shards = _shards(stand_in)
    first, last = shards[0], shards[-1]
    with pytest.raises(SystemExit, match=r"gap: shard \[2\] of 2"):
        _smoke(stand_in / "merged", "--merge", str(first))
    with pytest.raises(SystemExit, match=r"overlap: shard \[1\] of 2"):
        _smoke(stand_in / "merged", "--merge", str(first), *map(str, shards))
    stamp = last / regenerate.SHARD_FILE
    record = json.loads(stamp.read_text(encoding="utf-8"))
    missing = next((last / regenerate.SHARD_CHECKPOINTS).rglob("*.pkl.gz"))
    missing.unlink()
    with pytest.raises(SystemExit, match="misses the checkpoint"):
        _smoke(stand_in / "merged", "--merge", *map(str, shards))
    stamp.write_text(json.dumps({**record, "complete": False}), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"shard 2/2 in .* is incomplete"):
        _smoke(stand_in / "merged", "--merge", *map(str, shards))
    stamp.write_text(json.dumps({**record, "head": "0" * 40}), encoding="utf-8")
    with pytest.raises(SystemExit, match="different commits"):
        _smoke(stand_in / "merged", "--merge", *map(str, shards))


def test_the_merge_refuses_smoke_shards_for_a_declared_run(stand_in: Path) -> None:
    shards = _shards(stand_in)
    key = regenerate.shard_key(REPLICATES, regenerate.SMOKE_STREAM)
    budget, stream = REPLICATES, regenerate.SMOKE_STREAM
    assert regenerate.merge_refusals(shards, key, budget, stream, declared=False) == []
    reasons = regenerate.merge_refusals(shards, key, budget, stream, declared=True)
    assert [reason for reason in reasons if "is a smoke shard" in reason] == [
        f"shard {index}/{study.SHARDS} in {shard} is a smoke shard"
        for index, shard in enumerate(shards, 1)
    ]


def test_the_declared_merge_joins_every_checkpoint_where_the_declared_run_reads_it(
    stand_in: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Design review 4, N4: the declared path, its guards and the pilot flag stood in.

    The merge joins the declared shards' checkpoints in the scratch the shared driver keys by
    the declared run's resume key, then calls the declared run inside ``merged_shards``. The
    stand-in run opens that scratch as the driver does and reads the property phase from it,
    with fitting refused, so every property key is read and none is fitted.
    """
    small = {
        name: dataclasses.replace(cell, replicates=REPLICATES) for name, cell in study.CELLS.items()
    }
    monkeypatch.setattr(study, "CELLS", small)
    monkeypatch.setattr(study, "PILOT_READ", True)
    monkeypatch.setattr(regenerate, "_guard", lambda smoke: None)
    shards = []
    for index in range(1, study.SHARDS + 1):
        directory = stand_in / f"declared-{index}"
        regenerate.main(
            ["--shard", f"{index}/{study.SHARDS}", "--output", str(directory), "--jobs", "2"]
        )
        record = json.loads((directory / regenerate.SHARD_FILE).read_text(encoding="utf-8"))
        assert record["declared"] and record["complete"] and record["budget"] is None
        shards.append(directory)
    seen: dict[str, Any] = {}

    def declared_run(study_module: Any, properties_module: Any, *, here: Path) -> None:
        assert study_module is study and properties_module is properties
        assert here == regenerate.HERE
        key = regenerate.driver_key()
        scratch = driver.runs_root() / study.STUDY.slug / driver.digest(key)[:12]
        claimed = json.loads((scratch / "_key.json").read_text(encoding="utf-8"))
        seen["claimed"] = claimed == json.loads(json.dumps(driver.canonical(key)))
        seen["shards"] = [entry["shard"] for entry in manifest._SHARDS or []]
        seen["argv"] = list(sys.argv[1:])
        monkeypatch.setattr(properties, "_fit_key", _refuse)
        with (
            replication.checkpoints(scratch / driver.CHECKPOINTS),
            replication.recording(study.STUDY.implementation) as recorded,
        ):
            seen["rows"] = properties.generate_property_rows(n_jobs=2)
        seen["failures"] = recorded.failures

    monkeypatch.setattr(regenerate, "run", declared_run)
    output = stand_in / "declared-run"
    regenerate.main(["--merge", *map(str, shards), "--output", str(output), "--jobs", "2"])
    assert seen["claimed"]
    assert seen["shards"] == [f"{index}/{study.SHARDS}" for index in range(1, study.SHARDS + 1)]
    assert seen["argv"] == ["--output", str(output), "--jobs", "2"]
    every = properties.keys(None)
    assert len(every) == len(regenerate.checkpoint_files(None, "property", None))
    fitted = sum(len(study.part_arms(small[key[0]], key[2])) for key in every)
    failed = {key for key in every if (key[0], key[1], key[2]) == FAILED}
    lost = sum(len(study.part_arms(small[key[0]], key[2])) for key in failed)
    assert len(seen["rows"]) == fitted - lost
    assert seen["failures"] is not None and len(seen["failures"]) == len(failed) == 1


def test_a_declared_shard_refuses_before_the_pilot_is_read() -> None:
    assert not study.PILOT_READ
    with pytest.raises(RuntimeError, match="declared and not sized"):
        properties.generate_property_rows(n_jobs=1, shard=1)


def test_the_declared_run_takes_its_five_flags_only() -> None:
    assert regenerate.FLAGS == ("--output", "--jobs", "--fresh", "--shard", "--merge")
    with pytest.raises(SystemExit, match="a shard or a merge, not both"):
        regenerate.main(["--shard", "1/2", "--merge", "a", "b"])
    for text in ("0/2", "3/2", "1/5", "one/2"):
        with pytest.raises(SystemExit, match="--shard"):
            regenerate.parse_shard(text)
    assert regenerate.parse_shard("2/2") == (2, 2)
    with pytest.raises(SystemExit, match="takes --output, --jobs, --fresh, --shard, --merge"):
        regenerate.main(
            ["--shard", "1/2", "--replicates", "2", "--output", "/tmp/x", "--cache", "y"]
        )

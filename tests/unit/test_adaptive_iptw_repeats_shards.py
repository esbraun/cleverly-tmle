"""The sharded declared run of ``adaptive-iptw-repeats``: its partition and its merge refusals.

The shards fit through the shared property and primary loops, so the test pins what the
shard and the merge add: the keys of each shard, the checkpoint each key writes, and the
refusals of a merge.  A smoke of four shards and their merge runs the loops themselves
(``tests/canonical/adaptive_iptw_repeats/regenerate.py``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.canonical.adaptive_iptw_repeats import regenerate
from tests.canonical.regenerate import digest
from tests.studies import adaptive_iptw_repeats as study
from tests.studies import adaptive_iptw_repeats_properties as properties
from tests.studies.evidence import replication

#: A smoke count: two ``pd_repeats`` replicates in each of four shards.
SMOKE = 8


class TestPartition:
    def test_four_shards_hold_every_key_of_the_declared_run_once(self) -> None:
        shards = [
            regenerate.checkpoint_files(study.PRIMARY_REPLICATES, (index, regenerate.SHARDS))
            for index in range(1, regenerate.SHARDS + 1)
        ]
        every = regenerate.checkpoint_files(study.PRIMARY_REPLICATES, None)
        assert sum(len(shard) for shard in shards) == len(every) == len(set(every))
        assert set().union(*(set(shard) for shard in shards)) == set(every)
        small = 2 * study.R_BIAS + study.R_STABILITY + study.PRIMARY_REPLICATES
        assert [len(shard) for shard in shards] == [1_600, 1_600, 1_600, 1_600 + small]

    def test_each_shard_holds_a_contiguous_block_of_the_calibration_scene(self) -> None:
        for index in range(1, regenerate.SHARDS + 1):
            keys, trials = properties.shard_payloads((index, regenerate.SHARDS))
            calibration = [key[1] for key in keys if key[0] == "pd_repeats"]
            start = (index - 1) * study.R_CAL // regenerate.SHARDS
            assert calibration == list(range(start, start + 1_600))
            last = index == regenerate.SHARDS
            assert {key[0] for key in keys} - {"pd_repeats"} == (
                {"p_correct_repeats", "vl1_repeats"} if last else set()
            )
            assert len(trials) == (study.R_STABILITY if last else 0)

    def test_a_shard_outside_the_split_or_an_uneven_split_is_refused(self) -> None:
        with pytest.raises(ValueError, match="is not one of"):
            properties.shard_payloads((5, 4))
        with pytest.raises(ValueError, match="do not divide"):
            properties.shard_payloads((1, 3))
        for text in ("1", "0/4", "5/4", "1/1"):
            with pytest.raises(SystemExit, match="refused"):
                regenerate.parse_shard(text)
        assert regenerate.parse_shard("4/4") == (4, 4)

    def test_the_expected_checkpoints_are_the_ones_the_loops_write(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The shard names each checkpoint by the label and cell its loop passes."""
        written: list[Path] = []

        def record(keys: Any, fit_one: Any, **options: Any) -> list[Any]:
            label = options.get("label", "properties")
            for key in keys:
                written.append(
                    replication.checkpoint_file(
                        study.STUDY.implementation,
                        label,
                        options["cell_of"](key),
                        options["replicate_of"](key),
                    )
                )
            return []

        monkeypatch.setattr(properties, "fit_properties", record)
        properties.generate_shard_rows((regenerate.SHARDS, regenerate.SHARDS), budget=SMOKE)
        expected = regenerate.checkpoint_files(SMOKE, (regenerate.SHARDS, regenerate.SHARDS))
        primary = [path for path in expected if path.parts[1] == regenerate.PRIMARY_LABEL]
        assert written == [path for path in expected if path not in primary]
        assert len(primary) == SMOKE


def _shard(root: Path, index: int, key: dict[str, Any], *, complete: bool = True) -> Path:
    """A shard's output with its stamp and an empty file at each checkpoint it holds."""
    directory = root / f"shard-{index}"
    for path in regenerate.checkpoint_files(SMOKE, (index, regenerate.SHARDS)):
        target = directory / regenerate.SHARD_CHECKPOINTS / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")
    stamp = {
        "shard": f"{index}/{regenerate.SHARDS}",
        "index": index,
        "total": regenerate.SHARDS,
        "declared": False,
        "head": key["git"]["head"],
        "key": digest(key),
        "run_key": {},
        "complete": complete,
        "runs": [],
        "seconds": 0.0,
    }
    (directory / regenerate.SHARD_FILE).write_text(json.dumps(stamp), encoding="utf-8")
    return directory


class TestMerge:
    @pytest.fixture
    def key(self) -> dict[str, Any]:
        return regenerate.run_key(SMOKE)

    def _refusals(self, directories: list[Path], key: dict[str, Any]) -> list[str]:
        return regenerate.merge_refusals(directories, key, SMOKE, declared=False)

    def test_four_complete_shards_merge(self, tmp_path: Path, key: dict[str, Any]) -> None:
        shards = [_shard(tmp_path, index, key) for index in range(1, 5)]
        assert self._refusals(shards, key) == []

    def test_a_gap_an_overlap_or_an_incomplete_shard_is_refused(
        self, tmp_path: Path, key: dict[str, Any]
    ) -> None:
        shards = [_shard(tmp_path, index, key) for index in range(1, 4)]
        assert any("leave a gap" in reason for reason in self._refusals(shards, key))
        again = _shard(tmp_path / "again", 3, key)
        assert any("overlap" in reason for reason in self._refusals([*shards, again], key))
        last = _shard(tmp_path / "late", 4, key, complete=False)
        assert any("incomplete" in reason for reason in self._refusals([*shards, last], key))

    def test_a_missing_checkpoint_or_another_key_is_refused(
        self, tmp_path: Path, key: dict[str, Any]
    ) -> None:
        shards = [_shard(tmp_path, index, key) for index in range(1, 5)]
        lost = regenerate.checkpoint_files(SMOKE, (2, regenerate.SHARDS))[0]
        (shards[1] / regenerate.SHARD_CHECKPOINTS / lost).unlink()
        assert any("misses the checkpoint" in reason for reason in self._refusals(shards, key))
        other = {**key, "replicates": SMOKE + 1}
        stray = _shard(tmp_path / "other", 2, other)
        reasons = self._refusals([shards[0], stray, *shards[2:]], key)
        assert any("ran under another key" in reason for reason in reasons)

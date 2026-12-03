"""The sharded declared run of ``continuous-survival-early-interval``: its shards and their merge.

The fits are replaced by a cheap stand-in that is a function of the key alone, as a real fit is
through its seed, so the test runs the shard, merge and publication code of
:mod:`tests.canonical.primary_shards` at a smoke count (``--replicates``) in the fast tier.  The
stand-in writes a fixed wall time, so an unsharded and a merged run publish the same bytes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.canonical import primary_shards
from tests.canonical.continuous_survival_early_interval import regenerate
from tests.studies import continuous_survival_early_interval as study
from tests.studies import continuous_survival_early_interval_law as laws
from tests.studies.evidence.seeds import replicate_seed

REPLICATES = 8
#: The key whose stand-in fit raises a recordable error, so the merge joins a failure record.
FAILED = ("w2_weibull_admin", 1)


def _draw(key: tuple[str, int, int]) -> None:
    del key


def _readings(rng: np.random.Generator, truth: float) -> dict[str, float]:
    return {
        "ic_std_error": 0.02,
        "curve_df": float(rng.uniform(6.0, 60.0)),
        "statistic": float(rng.normal()),
        "estimate": truth + float(rng.normal(0.0, 0.02)),
    }


def _replicate(key: tuple[str, int, int], drawn: None) -> list[dict[str, Any]]:
    """A stand-in for one fit, seeded by its key: every column a real fit writes."""
    del drawn
    scenario, replicate, n = key
    if (scenario, replicate) == FAILED:
        raise np.linalg.LinAlgError("a singular stand-in design")
    rng = np.random.default_rng(replicate_seed(study.STUDY, scenario, replicate))
    law = study.CELLS[scenario][0]
    truth = laws.all_truths(law)
    extra: dict[str, Any] = {
        "seconds": 1.0,
        "interval_gap": 0.0,
        "steps": 3.0,
        "halvings": 0.0,
        "converged": 1.0,
        "bounded_share": 0.0,
        "last_time_floor_share": 0.0,
        "jump_bound_share": 0.0,
        "jump_bound_at_risk_share": 0.0,
        "frozen_share": 0.0,
        "off_grid_share": 0.0,
    }
    for index, name in enumerate(laws.first_quartile(law)):
        values = _readings(rng, truth[name])
        extra[f"early{index}_estimate"] = values.pop("estimate")
        extra[f"early{index}_std_error"] = 0.02
        extra.update({f"early{index}_{field}": value for field, value in values.items()})
    for index, name in enumerate(study.functionals(law)):
        values = _readings(rng, truth[name])
        del values["estimate"]
        extra[f"functional{index}_std_error"] = 0.02
        extra.update({f"functional{index}_{field}": value for field, value in values.items()})
    rows = []
    for name in study.ESTIMANDS[scenario]:
        values = _readings(rng, truth[name])
        estimate = values.pop("estimate")
        low, high = estimate - 1.96 * 0.02, estimate + 1.96 * 0.02
        rows.append(
            {
                "implementation": study.SUBJECT,
                "scenario": scenario,
                "replicate": replicate,
                "n": n,
                "estimand": name,
                "truth": truth[name],
                "estimate": estimate,
                "inference_estimate": estimate,
                "std_error": 0.02,
                "ci_lower": low,
                "ci_upper": high,
                "inference_scale": "identity",
                "interval_scale": "identity",
                "covered": int(low <= truth[name] <= high),
                "initial_estimate": estimate + 0.01,
                **values,
                **extra,
            }
        )
    return rows


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Stand-in fits, and the shared driver's scratch under ``tmp_path``."""
    monkeypatch.setattr(study, "_replicate", _replicate)
    monkeypatch.setattr(study, "_draw", _draw)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    return tmp_path


def _smoke(output: Path, *flags: str) -> None:
    regenerate.RUN.main(
        [
            "--replicates",
            str(REPLICATES),
            "--output",
            str(output),
            "--jobs",
            "2",
            "--allow-failures",
            *flags,
        ]
    )


def _published(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}


def test_the_shards_cover_the_run_once() -> None:
    keys = study.shard_keys(study.PRIMARY_REPLICATES)
    shards = [study.shard_keys(study.PRIMARY_REPLICATES, (i, 4)) for i in (1, 2, 3, 4)]
    assert sorted(key for shard in shards for key in shard) == sorted(keys)
    for cell in study.CELLS:
        counts = [sum(c == cell for c, _ in shard) for shard in shards]
        assert max(counts) - min(counts) <= 1
    with pytest.raises(ValueError, match="shard 5/4"):
        study.shard_keys(10, (5, 4))


def test_a_merged_run_is_byte_identical_to_an_unsharded_one(
    stand_in: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    single, merged = stand_in / "single", stand_in / "merged"
    shards = [stand_in / "shard-1", stand_in / "shard-2"]
    _smoke(single)
    for index, shard in enumerate(shards, start=1):
        _smoke(shard, "--shard", f"{index}/2")
    record = json.loads((shards[1] / primary_shards.SHARD_FILE).read_text(encoding="utf-8"))
    cells = len(study.CELLS)
    assert record["complete"] and record["keys"] == cells * REPLICATES // 2
    assert (shards[1] / primary_shards.SHARD_FAILURES).exists()  # W2 replicate 1 raised
    assert not (shards[0] / primary_shards.SHARD_FAILURES).exists()
    capsys.readouterr()
    _smoke(merged, "--merge", *map(str, shards))
    assert f"reusing {cells * REPLICATES} checkpointed replicates" in capsys.readouterr().out
    one, joined = _published(single), _published(merged)
    assert set(one) == set(joined)
    differing = [name for name in one if name != "manifest.json" and one[name] != joined[name]]
    assert differing == []
    single_manifest = json.loads(one["manifest.json"])
    merged_manifest = json.loads(joined["manifest.json"])
    recorded = merged_manifest["generated_with"].pop("shards")
    assert merged_manifest == single_manifest
    assert [entry["shard"] for entry in recorded] == ["1/2", "2/2"]


def test_the_merge_refuses_a_gap_an_overlap_and_an_incomplete_shard(stand_in: Path) -> None:
    first, second = stand_in / "shard-1", stand_in / "shard-2"
    _smoke(first, "--shard", "1/2")
    _smoke(second, "--shard", "2/2")
    with pytest.raises(SystemExit, match="gap: shard \\[2\\] of 2"):
        _smoke(stand_in / "merged", "--merge", str(first))
    with pytest.raises(SystemExit, match="overlap: shard \\[1\\] of 2"):
        _smoke(stand_in / "merged", "--merge", str(first), str(first), str(second))
    stamp = second / primary_shards.SHARD_FILE
    record = json.loads(stamp.read_text(encoding="utf-8"))
    stamp.write_text(json.dumps({**record, "complete": False}), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"shard 2/2 in .* is incomplete"):
        _smoke(stand_in / "merged", "--merge", str(first), str(second))
    stamp.write_text(json.dumps({**record, "head": "0" * 40}), encoding="utf-8")
    with pytest.raises(SystemExit, match="different commits"):
        _smoke(stand_in / "merged", "--merge", str(first), str(second))
    key = regenerate.RUN.run_key(REPLICATES, study.PRIMARY_N)
    stamp.write_text(json.dumps(record), encoding="utf-8")
    reasons = regenerate.RUN.merge_refusals([first, second], key, REPLICATES, declared=True)
    assert any("is a smoke shard" in reason for reason in reasons)


def test_a_declared_run_takes_its_five_flags_only() -> None:
    assert primary_shards.FLAGS == ("--output", "--jobs", "--fresh", "--shard", "--merge")
    with pytest.raises(SystemExit, match="takes --output, --jobs, --fresh, --shard, --merge only"):
        regenerate.RUN.main(["--output", "/tmp/elsewhere", "--cache", "/tmp/cache"])
    with pytest.raises(SystemExit, match="a shard or a merge, not both"):
        regenerate.RUN.main(["--shard", "1/3", "--merge", "a", "b"])
    for text in ("0/3", "4/3", "1/1", "one/3"):
        with pytest.raises(SystemExit, match="--shard"):
            primary_shards.parse_shard(text)

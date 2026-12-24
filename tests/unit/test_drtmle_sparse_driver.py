"""X314 seed ownership and checkpoint protocol. No estimator calls."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from tests.studies import drtmle_sparse_support as driver
from tests.studies import sparse_arm_support as historical
from tests.studies.evidence.seeds import replicate_seed


def test_streams_are_distinct_and_cover_the_plan() -> None:
    from tests.studies.drtmle_sparse_support_metrics import REGISTERED

    jobs, boot = driver.schedule()
    assert {k: v[1] for k, v in driver.CELLS.items()} == REGISTERED
    assert set(jobs) == set(boot) == {"smoke", "pilot", "registered"}
    assert driver.DEVELOPMENT == {"smoke": 2, "pilot": 400}
    assert len(jobs["registered"]) == 32800
    all_seeds = []
    for phase, queue in jobs.items():
        expected = {k: driver.DEVELOPMENT.get(phase, count) for k, count in REGISTERED.items()}
        assert Counter(j.cell for j in queue) == expected
        assert boot[phase].keys() == expected.keys()
        all_seeds.extend(boot[phase].values())
        for key, count in expected.items():
            cell = [j for j in queue if j.cell == key]
            assert [j.draw for j in cell] == list(range(count))
            assert sum(j.metadata()["check_bypass"] for j in cell) == min(20, count)
        for job in queue:
            assert job.phase == phase
            all_seeds.extend((job.draw_seed, job.fold_seed))
            if phase == "registered" and job.cell == "Dprimary":
                assert job.draw_seed == replicate_seed(driver.PRIMARY, "Dprimary", job.draw)
    assert len(set(all_seeds)) == len(all_seeds)
    assert min(all_seeds) > 0
    assert max(all_seeds) < 2**32
    assert driver.historical_seeds().isdisjoint(all_seeds)

    # Compare the actual generator states too. F18 used a SeedSequence
    # child directly, so an integer comparison alone would not suffice.
    old = historical.BY_NAME["DRTMLE_scale"]
    assert old.R == 800
    states = set()
    folds = set()
    for i in range(old.R):
        rng, fold = historical.replicate_seeds(old.pair or old.name, i)
        states.add(repr(rng.bit_generator.state))
        folds.add(fold)
    assert folds.isdisjoint(all_seeds)
    assert all(
        repr(np.random.default_rng(seed).bit_generator.state) not in states for seed in all_seeds
    )


def test_fixed_length_stream_keys_and_collision_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(driver, "CELLS", {"Dprimary": (8000, 2), "S": (8000, 2)})
    monkeypatch.setattr(driver, "DEVELOPMENT", {"smoke": 2, "pilot": 2})
    calls = []
    original = driver.stream_seed

    def collide(record, *labels):
        calls.append(labels)
        if labels[-1] == "00":
            return replicate_seed(record, "Dprimary", 0)
        return original(record, *labels)

    monkeypatch.setattr(driver, "stream_seed", collide)
    jobs, bootstrap = driver.schedule()
    assert {tuple(map(len, k)) for k in calls} == {(4, 10, 10, 10, 6, 2)}
    assert len(calls) == len(set(calls))
    assert calls[1][-1] == "01"
    assert driver.schedule() == (jobs, bootstrap)


@pytest.fixture
def pair(monkeypatch: pytest.MonkeyPatch):
    # Isolate the protocol from the separately tested report contract.
    monkeypatch.setattr(driver, "_validate", lambda j, r: None)
    return [driver.Job("smoke", "S", i, 80 + i, 30 + i) for i in range(2)]


def _checkpoint(directory: Path, job: driver.Job) -> None:
    row = job.metadata()
    driver._write(directory / job.filename, {"run": "r", "sha256": driver._digest(row), "row": row})


def test_resume_preserves_out_of_order_results_and_refuses_gaps(tmp_path, pair):
    (tmp_path / pair[0].filename).with_suffix(".tmp").write_bytes(b"{")
    _checkpoint(tmp_path, pair[1])
    assert driver._restore(tmp_path, pair, "r") == [pair[0]]
    with pytest.raises(FileExistsError):
        _checkpoint(tmp_path, pair[1])
    with pytest.raises(ValueError, match="duplicate"):
        driver._restore(tmp_path, pair * 2, "r")
    with pytest.raises(ValueError, match="provenance"):
        driver._restore(tmp_path, pair, "other")
    driver._write(tmp_path / "summary.json", {})
    with pytest.raises(ValueError, match="incomplete"):
        driver._restore(tmp_path, pair, "r")
    _checkpoint(tmp_path, pair[0])
    assert driver._restore(tmp_path, pair, "r") == []


@pytest.mark.parametrize("filename", ["failure.json", "S-00002.json", "other.log"])
def test_resume_rejects_failure_or_foreign_files(tmp_path, pair, filename):
    driver._write(tmp_path / filename, {})
    with pytest.raises(ValueError, match="unexpected"):
        driver._restore(tmp_path, pair, "r")


def test_invalid_checkpoint_is_not_a_missing_draw(tmp_path, pair):
    path = tmp_path / pair[0].filename
    with pytest.raises(ValueError):
        driver._write(path, {"value": float("nan")})
    assert not path.exists()
    path.write_bytes(b'{"a":1,"a":2}\n')
    with pytest.raises(ValueError, match="noncanonical"):
        driver._restore(tmp_path, pair, "r")
    path.write_bytes(driver._encode({"run": "r", "row": {}, "sha256": "bad"}))
    with pytest.raises(ValueError, match="digest"):
        driver._restore(tmp_path, pair, "r")


def test_rekeyed_row_fails_even_with_valid_digest(tmp_path, monkeypatch):
    from tests.studies import drtmle_sparse_support_metrics as metrics

    monkeypatch.setattr(metrics, "validate_row", lambda row: None)
    job = driver.Job("pilot", "S16000", 0, 41, 42)
    row = job.metadata() | {"n": 4000}
    driver._write(tmp_path / job.filename, {"run": "r", "row": row, "sha256": driver._digest(row)})
    with pytest.raises(ValueError, match="metadata"):
        driver._restore(tmp_path, [job], "r")


def test_interrupted_phase_reuses_only_verified_draws(tmp_path, pair, monkeypatch):
    calls = []

    def execute(directory, missing, run, workers):
        calls.append(missing)
        job = missing[-1]
        row = job.metadata()
        driver._write(
            directory / job.filename, {"run": run, "row": row, "sha256": driver._digest(row)}
        )
        if len(calls) == 1:
            raise KeyboardInterrupt

    monkeypatch.setattr(driver, "_execute", execute)
    monkeypatch.setattr(driver, "_aggregate", lambda *args: {"all": True})
    args = (tmp_path, "smoke", pair, {"S": 10})
    env = {"commit": "abc", "workers": 8}
    with pytest.raises(KeyboardInterrupt):
        driver._phase(*args, env, resume=False)
    with pytest.raises(ValueError, match="provenance"):
        driver._phase(*args, env | {"commit": "xyz"}, resume=True)
    with pytest.raises(ValueError, match="complete smoke"):
        driver._phase(*args, env, resume=True, verify_only=True)
    driver._phase(*args, env, resume=True)
    driver._phase(*args, env, resume=True, verify_only=True)
    assert calls == [pair, [pair[0]]]

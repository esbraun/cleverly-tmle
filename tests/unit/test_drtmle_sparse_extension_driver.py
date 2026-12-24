"""X314 extension schedule, frozen provenance and phase isolation. No fits."""

from __future__ import annotations

import sys

import pytest

from tests.studies import drtmle_sparse_support as core
from tests.studies import drtmle_sparse_support_extension as driver


def _distinct(jobs, boot):
    seeds = [seed for phase in boot.values() for seed in phase.values()]
    seeds.extend(
        seed for queue in jobs.values() for j in queue for seed in (j.draw_seed, j.fold_seed)
    )
    assert len(seeds) == len(set(seeds))
    assert 0 < min(seeds) <= max(seeds) < 2**32
    assert core.historical_seeds().isdisjoint(seeds)


def test_all_streams_and_expansion(monkeypatch):
    jobs, boot = core.full_schedule()
    _distinct(jobs, boot)
    # SHA256 of the schedule in the pinned pilot manifest, independent of this driver.
    assert core._digest([j.metadata() for j in jobs["pilot"]]) == (
        "ce91c00c27f5852fa051b29c8e0bebdb9e600cdffd7b38efa663bed554dd00c3"
    )
    assert set(boot["ext_smoke"]) == {"D", "W"}
    assert set(boot["extension"]) == {"D", "W", "pool_D", "pool_W"}
    for phase, n in (("ext_smoke", 2), ("extension", 6400)):
        assert len(jobs[phase]) == 2 * n
        for cell in ("D", "W"):
            queue = [j for j in jobs[phase] if j.cell == cell]
            assert [j.draw for j in queue] == list(range(n))
            assert all(j.phase == phase and j.metadata()["n"] == 8000 for j in queue)
            assert [j.draw for j in queue if j.metadata()["check_bypass"]] == list(
                range(min(n, 20))
            )

    # Exercise a future increase even on a cell that stopped before the old maximum.
    for cell in ("Dprimary", "S4000", "D", "W"):
        n, count = core.CELLS[cell]
        monkeypatch.setitem(core.CELLS, cell, (n, count + 400))
    expanded, expanded_boot = core.full_schedule()
    _distinct(expanded, expanded_boot)
    assert expanded_boot == boot
    assert len(expanded["registered"]) == len(jobs["registered"]) + 1600
    for phase, queue in jobs.items():
        assert expanded[phase][: len(queue)] == queue


def test_prior_rejects_even_internally_consistent_substitution(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "_validate", lambda job, row: None)
    job = core.Job("pilot", "D", 0, 42, 43)
    spec = {"schedule_sha256": core._digest([job.metadata()])}
    run = core._digest(spec)
    row = job.metadata() | {"result": 1}
    summary = {"run": run, "draws_sha256": core._digest({job.filename: core._digest(row)})}
    monkeypatch.setitem(driver.PRIOR, "manifest_sha256", run)
    monkeypatch.setitem(driver.PRIOR, "summary_sha256", core._digest(summary))
    core._write(tmp_path / "manifest.json", spec)
    core._write(tmp_path / "summary.json", summary)
    path = tmp_path / job.filename
    core._write(path, {"run": run, "row": row, "sha256": core._digest(row)})
    assert driver._prior(tmp_path, [job]) == ({"D": [row]}, summary)
    with pytest.raises(ValueError, match="wrong frozen"):
        driver._prior(tmp_path, [job, job])
    row["result"] = 2
    path.write_bytes(core._encode({"run": run, "row": row, "sha256": core._digest(row)}))
    with pytest.raises(ValueError, match="draw set"):
        driver._prior(tmp_path, [job])
    summary["draws_sha256"] = core._digest({job.filename: core._digest(row)})
    (tmp_path / "summary.json").write_bytes(core._encode(summary))
    with pytest.raises(ValueError, match="wrong frozen"):
        driver._prior(tmp_path, [job])


def test_extension_requires_verified_smoke_and_never_repeats_complete_phase(tmp_path, monkeypatch):
    root = tmp_path / "out"
    args = ["extension", "--prior", str(tmp_path / "prior"), "--output", str(root), "--phase"]
    monkeypatch.setattr(driver, "_environment", lambda workers: {"workers": workers})
    monkeypatch.setattr(driver, "_prior", lambda directory, jobs: ({}, {}))
    monkeypatch.setattr(core, "_validate", lambda job, row: None)
    jobs = {"pilot": [], "ext_smoke": [core.Job("ext_smoke", "D", 0, 1, 2)], "extension": []}
    boot = {"ext_smoke": {"D": 3, "W": 4}, "extension": {}}
    monkeypatch.setattr(core, "full_schedule", lambda: (jobs, boot))
    monkeypatch.setattr(sys, "argv", [*args, "pilot"])
    with pytest.raises(FileNotFoundError):
        driver.main()
    assert not (root / "pilot").exists()
    smoke = root / "smoke"
    smoke.mkdir()
    spec = driver.manifest("smoke", jobs["ext_smoke"], boot["ext_smoke"], {"workers": 8})
    core._write(smoke / "manifest.json", spec)
    with pytest.raises(ValueError, match="complete smoke"):
        driver.main()
    assert not (root / "pilot").exists()
    core._write(smoke / "summary.json", {})
    monkeypatch.setattr(sys, "argv", [*args, "smoke", "--resume"])
    with pytest.raises(SystemExit):
        driver.main()

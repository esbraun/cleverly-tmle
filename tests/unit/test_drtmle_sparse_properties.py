"""Synthetic checks of the X314 paired property and checkpoint adapters."""

import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit

from tests.studies import drtmle_sparse_support as study
from tests.studies import drtmle_sparse_support_metrics as metrics
from tests.studies import drtmle_sparse_support_properties as props
from tests.studies.evidence import manifest
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import replication
from tests.unit.test_drtmle_sparse_design import _row


def test_shards_partition_every_declared_draw_and_both_targets():
    keys = props.payloads()
    counts = {s: r for s, (_, r) in study.CELLS.items() if s != study.PRIMARY_SCENARIO}
    assert Counter(job.cell for job, _ in keys) == counts
    assert all(job.phase == "registered" and n == counts[job.cell] for job, n in keys)
    assert set(props.differential_cells()) == {
        f"{study.FAMILY}/{cell}" for cell in study.PROPERTY_CELLS[study.FAMILY]
    }
    assert {name for key in keys for name in props._cells_of(key)} == set(
        props.differential_cells()
    )
    expected = props.shard_checkpoints(None)
    assert len(set(expected)) == len(keys)
    assert Counter(c for i in range(1, 8) for c in props.shard_checkpoints((i, 7))) == Counter(
        expected
    )
    assert all(job.phase == "smoke" and count == 2 for job, count in props.payloads(2))
    with pytest.raises(ValueError, match="smoke"):
        props.payloads(400)
    with pytest.raises(ValueError, match="shard"):
        props.shard_payloads((0, 7))


@pytest.fixture
def pair(monkeypatch):
    jobs = {("D", i): study.Job("smoke", "D", i, 50 + i, 80 + i) for i in range(2)}
    monkeypatch.setattr(study, "CELLS", {"D": (8000, 4400)})
    monkeypatch.setattr(study, "phase_jobs", lambda phase: (jobs, {"D": 105}))
    monkeypatch.setattr(study, "draw_job", lambda job: job.draw)

    def fit(job, drawn):
        assert drawn == job.draw
        return _row(drawn) | job.metadata()

    monkeypatch.setattr(study, "fit_job", fit)
    return [fit(job, job.draw) for job in jobs.values()]


def test_shards_resume_without_redrawing_and_replay_in_draw_order(pair, tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, "BOOTSTRAPS", 4)

    def local_pool(plan, tasks, jobs):
        # The real process pool cannot inherit the stubbed sampler and fitter on Windows.
        for task in tasks:
            yield task, replication._work(plan, task)

    monkeypatch.setattr(replication, "_pool", local_pool)
    shards = []
    for i in (2, 1):
        with replication.checkpoints(tmp_path):
            shards.append(props.generate_shard_rows((i, 2), n_jobs=1, budget=2))
    with replication.checkpoints(tmp_path):
        monkeypatch.setattr(study, "draw_job", lambda job: pytest.fail("redrew a saved key"))
        rows, artifacts = props.generate_property_artifacts(n_jobs=1, budget=2)
    assert props.audit_records(pd.concat(shards), "D", "smoke") == pair
    assert rows["pair_digest"].nunique() == 2
    assert rows["cell"].tolist() == ["D__EY1", "D__EY1", "D__ATE", "D__ATE"]
    path = tmp_path / "property-replicates.parquet"
    manifest.write_spooled_rows(manifest.spool_rows(rows, tmp_path), path)
    rows = manifest.read_rows(path)
    pd.testing.assert_frame_equal(props.readings_table(rows), artifacts[props.READINGS_ARTIFACT])
    assert props.audit_records(rows, "D", "smoke") == pair
    report = json.loads(artifacts[props.READINGS_ARTIFACT].iloc[0]["readings"])
    assert report["converged"]["count"] == 1
    assert report["bypasses"] == 2
    assert "gates" not in report["EY1"]
    assert props.summarize_properties(rows)["passed"].all()


def test_replay_rejects_lost_duplicate_swapped_or_edited_draws(pair):
    rows = props.generate_property_rows(n_jobs=1, budget=2)
    for invalid in (rows.iloc[1:], pd.concat([rows, rows]), rows.iloc[:2]):
        with pytest.raises(ValueError):
            props.audit_records(invalid, "D", "smoke")
    for field, value in (("sparse", True), ("covered", 0), ("estimate", 0.42)):
        edited = rows.copy()
        edited.loc[0, field] = value
        with pytest.raises(ValueError, match="replay"):
            props.audit_records(edited, "D", "smoke")
    swapped = rows.copy()
    swapped.loc[swapped["cell"] == "D__ATE", "replicate"] = [1, 0]
    with pytest.raises(ValueError, match="replay"):
        props.audit_records(swapped, "D", "smoke")
    moved = rows.copy()
    audit = json.loads(moved.loc[0, "audit"])
    audit["draw_seed"] += 1
    moved.loc[0, "audit"] = props._json(audit)
    with pytest.raises(ValueError, match="metadata"):
        props.audit_records(moved, "D", "smoke")


def test_recorded_fit_loss_costs_both_targets_and_publishes_no_complete_case_gates(
    pair, monkeypatch
):
    def fit(job, drawn):
        if drawn:
            raise np.linalg.LinAlgError("singular")
        return pair[0]

    monkeypatch.setattr(study, "fit_job", fit)
    with replication.recording("cleverly") as recorded:
        rows, artifacts = props.generate_property_artifacts(n_jobs=1, budget=2)
    assert set(rows["replicate"]) == {0}
    assert len(recorded.failures) == 1
    assert set(recorded.failures.iloc[0]["scenarios"].split(";")) == set(props.differential_cells())
    report = json.loads(artifacts[props.READINGS_ARTIFACT].iloc[0]["readings"])
    assert report == {"missing_draws": [1], "failed": True}


def test_negative_rows_publish_the_control_and_keep_the_original():
    job = study.Job("smoke", "Dnegative", 0, 23, 27)
    record = _row(0) | job.metadata()
    record["ATE"]["negative"] = {"lower": -0.023, "upper": -0.001, "se": 0.0084}
    row = props._row((job, 2), record, "ATE")
    assert row["role"] == "control"
    assert (row["std_error"], row["covered"], row["rejected"]) == (0.0084, 0, 1)
    assert json.loads(row["audit"])["ATE"]["se"] == 0.012


def test_differential_and_registered_use_same_projection_and_distinct_bootstrap_counts(monkeypatch):
    point = np.array([0.3, 0.4, 0.6])
    se = np.array([0.1, 0.15, 0.2])
    rows = pd.DataFrame(
        {
            "estimate": point,
            "std_error": se,
            "covered": [0, 1, 1],
            "unlabelled": [True, False, True],
            "sparse": [False, True, False],
        }
    )
    calls = []

    def capture(p, s, mask, seed, *, replicates):
        np.testing.assert_allclose(p, logit(point))
        np.testing.assert_allclose(s, se / (point * (1 - point)))
        calls.append((replicates, seed, mask.tolist()))
        return {}

    monkeypatch.setattr(metrics, "_bootstrap", capture)
    props._checks("D", "EY1", rows, 37)
    with pf.reduced(study.STUDY):
        props._checks("D", "EY1", rows, 37)
    assert calls == [
        (count, 37, mask)
        for count in (10000, pf.DIFFERENTIAL_BOOTSTRAP)
        for mask in ([True, True, True], [True, False, True])
    ]
    assert props.STUDY.margins.bootstrap_replicates == metrics.BOOTSTRAPS == 10000

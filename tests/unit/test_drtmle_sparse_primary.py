"""X314 primary adapter checks using synthetic reports, without estimator fits."""

import argparse
import json
import math

import pandas as pd
import pytest

from tests.canonical import regenerate
from tests.studies import drtmle_sparse_support as study
from tests.studies import drtmle_sparse_support_laws as laws
from tests.studies import drtmle_sparse_support_metrics as metrics
from tests.studies.evidence.replication import PhaseResult
from tests.studies.evidence.seeds import replicate_seed
from tests.unit.test_drtmle_sparse_design import _row


def test_primary_keeps_the_ordinary_gates_and_the_pilot_seed_owner():
    record = study.STUDY
    assert record is study.PRIMARY
    assert record.scenarios == {"Dprimary": ("EY1", "ATE")}
    assert record.publication_policy == "gated"
    assert not record.reported_scenarios and not record.point_only_scenarios
    assert record.failure_bound == {record.implementation: 0.0}
    assert record.reference is None
    assert record.margins.standardized_bias == 0.25
    assert record.margins.coverage_floor == 0.90
    assert record.margins.se_ratio_sanity == (0.80, 1.20)
    assert record.extra_artifacts == (study.PRIMARY_AUDIT_FILE, study.PRIMARY_READINGS_FILE)
    assert all("Dprimary" not in cell for cell in study.PROPERTY_CELLS[study.FAMILY])
    for i, job in enumerate(study._primary_jobs(record.replicates)):
        assert job.phase == "registered"
        assert job.draw_seed == replicate_seed(record, "Dprimary", i)
    for size in (1, 3):
        with pytest.raises(ValueError, match="budget"):
            study._primary_jobs(size)


def _audit(job):
    row = _row(job.draw) | job.metadata()
    # Asymmetric, with the truth outside the difference limits on draw zero.
    for name, low, high in (("EY1", 0.34, 0.43), ("ATE", -0.031, 0.04 if job.draw else -0.001)):
        for report in (row[name], row[name]["before"]):
            report.update(lower=low, upper=high)
    return row


def test_preserves_level_standard_errors_and_the_actual_asymmetric_limits(monkeypatch):
    job = study._primary_jobs(2)[0]
    assert job.phase == "smoke"
    sample = (pd.DataFrame({"v": [1]}), ["v"])

    def fit(setting, drawn, fold_seed, *, check_bypass):
        assert drawn is sample
        assert (setting, fold_seed, check_bypass) == ("Dprimary", job.fold_seed, True)
        return {k: v for k, v in _audit(job).items() if k not in job.metadata()}

    monkeypatch.setattr(laws, "fit_sample", fit)
    monkeypatch.setattr(laws, "draw", lambda *args: pytest.fail("redrew inside the fit"))
    mean, difference = study._primary_fit((job.cell, job.draw, job), sample)
    for row in (mean, difference):
        assert row["inference_scale"] == "identity"
        assert row["inference_estimate"] == row["estimate"]
        assert row["std_error"] == 0.012
    assert (mean["ci_lower"], mean["ci_upper"], mean["covered"]) == (0.34, 0.43, 1)
    assert (difference["ci_lower"], difference["ci_upper"], difference["covered"]) == (
        -0.031,
        -0.001,
        0,
    )


def test_audit_replays_each_pair_in_draw_order_and_refuses_moved_rows(monkeypatch):
    monkeypatch.setattr(metrics, "BOOTSTRAPS", 100)
    jobs = study._primary_jobs(2)
    rows = pd.DataFrame([r for job in jobs for r in study.primary_rows(job, _audit(job))])
    artifacts = study.extra_artifacts(rows.iloc[::-1])
    records = [json.loads(value) for value in artifacts[study.PRIMARY_AUDIT_FILE]["audit"]]
    assert records == [_audit(job) for job in jobs]
    reading = artifacts[study.PRIMARY_READINGS_FILE].iloc[0]
    assert (reading.setting, reading.phase) == ("Dprimary", "smoke")
    report = json.loads(reading.readings)
    assert report == metrics.summarize(
        "Dprimary", records, phase="smoke", bootstrap_seed=study.phase_jobs("smoke")[1]["Dprimary"]
    )
    assert report["exits"] == {"limit": 1, "ok": 1}
    assert report["converged"]["fraction"] == 0.5
    for target in study.PRIMARY_ESTIMANDS:
        assert report[target]["groups"]["all"]["share"]["count"] == 2
        assert metrics.gates("Dprimary", target, report[target]) == {}
    mean = report["EY1"]["groups"]["all"]
    assert mean["inference"]["median"] != mean["original"]["median"]
    for bad in (rows.iloc[:-1], pd.concat([rows, rows.iloc[:1]]), rows.assign(ci_lower=-0.5)):
        with pytest.raises(AssertionError):
            study.extra_artifacts(bad)
    wrong = _audit(jobs[0])
    wrong["fold_seed"] = jobs[1].fold_seed
    rows.loc[0, "audit"] = json.dumps(wrong)
    with pytest.raises(ValueError, match="metadata"):
        study.extra_artifacts(rows)


@pytest.mark.parametrize(("target", "interval"), [("EY1", "identity"), ("ATE", "range_logit")])
def test_replay_refuses_two_matching_but_invalid_interval_tags(target, interval):
    job = study._primary_jobs(2)[0]
    audit = _audit(job)
    report = audit[target]
    report["interval"] = report["before"]["interval"] = interval
    with pytest.raises(ValueError, match=f"unexpected {target} interval"):
        study.primary_rows(job, audit)


def test_primary_phase_cache_round_trips_the_exact_report(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, "BOOTSTRAPS", 100)
    jobs = study._primary_jobs(2)
    records = []
    for job in jobs:
        audit = _audit(job)
        for report in (audit["EY1"], audit["EY1"]["before"]):
            report["lower"] = 0.31234567890123456
        records.extend(study.primary_rows(job, audit))
    args = argparse.Namespace(refresh_python=False, n=8000, replicates=2, jobs=1)
    monkeypatch.setattr(regenerate, "RUN_NOTES", [])
    monkeypatch.setattr(study, "draw_and_fit", lambda **kw: PhaseResult(rows=pd.DataFrame(records)))
    fresh = regenerate._python_phase(study, args, tmp_path)
    monkeypatch.setattr(study, "draw_and_fit", lambda **kw: pytest.fail("refitted cached phase"))
    resumed = regenerate._python_phase(study, args, tmp_path)
    assert not fresh.cached and resumed.cached
    pd.testing.assert_frame_equal(fresh.rows, resumed.rows, check_exact=True)
    original = study.extra_artifacts(fresh.rows)
    replay = study.extra_artifacts(resumed.rows)
    for name in study.STUDY.extra_artifacts:
        pd.testing.assert_frame_equal(original[name], replay[name], check_exact=True)
    resumed.rows.loc[0, "ci_lower"] = math.nextafter(resumed.rows.loc[0, "ci_lower"], 0.0)
    with pytest.raises(AssertionError):
        study.extra_artifacts(resumed.rows)

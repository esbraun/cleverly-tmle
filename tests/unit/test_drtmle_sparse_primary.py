"""X314 primary adapter checks using synthetic reports, without estimator fits."""

import json

import pandas as pd
import pytest

from tests.studies import drtmle_sparse_support as study
from tests.studies import drtmle_sparse_support_laws as laws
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
    assert record.extra_artifacts == (study.PRIMARY_AUDIT_FILE,)
    assert all("Dprimary" not in cell for cell in study.PROPERTY_CELLS[study.FAMILY])
    for i, job in enumerate(study._primary_jobs(record.replicates)):
        assert job.phase == "registered"
        assert job.draw_seed == replicate_seed(record, "Dprimary", i)
    with pytest.raises(ValueError, match="budget"):
        study._primary_jobs(3)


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


def test_audit_replays_each_pair_in_draw_order_and_refuses_moved_rows():
    jobs = study._primary_jobs(2)
    rows = pd.DataFrame([r for job in jobs for r in study.primary_rows(job, _audit(job))])
    artifact = study.extra_artifacts(rows.iloc[::-1])[study.PRIMARY_AUDIT_FILE]
    assert [json.loads(value) for value in artifact["audit"]] == [_audit(job) for job in jobs]
    for bad in (rows.iloc[:-1], pd.concat([rows, rows.iloc[:1]]), rows.assign(ci_lower=-0.5)):
        with pytest.raises(AssertionError):
            study.extra_artifacts(bad)
    wrong = _audit(jobs[0])
    wrong["fold_seed"] = jobs[1].fold_seed
    rows.loc[0, "audit"] = json.dumps(wrong)
    with pytest.raises(ValueError, match="metadata"):
        study.extra_artifacts(rows)

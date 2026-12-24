"""Pure fixtures only. No worker, CLI, sampler or estimator entry point is invoked."""

from __future__ import annotations

import gzip
import json
import warnings
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.studies import curve_levels as curves
from tests.studies import curve_levels_pilot as pilot
from tests.studies.evidence import replication


def _collect(d, i, *, fit_error=None, extract_error=None):
    def sample(design, n, seed):
        assert (design, n, seed) == (d, d.n, pilot.seed(d, "smoke", i))
        return "fixture"

    def fit(design, frame):
        assert design == d and frame == "fixture"
        warnings.warn("sample warning", UserWarning, stacklevel=2)
        if fit_error:
            raise fit_error
        return SimpleNamespace(
            fit_warnings=[SimpleNamespace(category="Warning", message="retained", count=2)]
        )

    def extract(design, result):
        if extract_error:
            raise extract_error
        return tuple(
            curves.Observation(level, level.truth, 0.01, level.truth - 0.03, level.truth + 0.05)
            for level in design.levels
        )

    return pilot.collect(
        d,
        "smoke",
        i,
        sample=sample,
        fit=fit,
        extract=extract,
        peak_kib=lambda: 200,
        diagnostics=lambda result: {
            "fold_fingerprint": "folds",
            "data_fingerprint": "data",
            "status": "influence_curve",
            "fits": [{"converged": False}],
        },
    )


@pytest.mark.parametrize("design", curves.WAVE_A)
def test_disjoint_streams_and_complete_vectors(design):
    assert pilot.seed(design, "pilot", 399) == curves.sample_seed(design, "pilot", 399)
    assert pilot.seed(design, "extension", 400) == curves.sample_seed(design, "pilot", 400)
    with pytest.raises(ValueError, match="outside"):
        pilot.seed(design, "extension", 399)
    for i in (0, 1):
        seed = pilot.seed(design, "smoke", i)
        assert seed != pilot.seed(design, "pilot", i)
        row = _collect(design, i)
        pilot.check(design, "smoke", [i], [row])
        assert row["warnings"] == [["UserWarning", "sample warning"]]
        assert row["fit_warnings"] == [["Warning", "retained", 2]]
        assert row["worker_peak_kib"] == 200
        for level, value in zip(design.levels, row["levels"], strict=True):
            assert (value["lower"], value["upper"]) == (level.truth - 0.03, level.truth + 0.05)
        del row["levels"][1]
        with pytest.raises(ValueError):
            pilot.check(design, "smoke", [i], [row])


def test_split_prefix_and_suffix():
    for phase, span in (
        ("smoke", range(2)),
        ("pilot", range(400)),
        ("extension", range(400, 1600)),
    ):
        shards = [pilot.keys(phase, (i, 2)) for i in (1, 2)]
        assert sorted(shards[0] + shards[1]) == pilot.keys(phase, (1, 1)) == list(span)
    with pytest.raises(ValueError, match="empty shard"):
        pilot.keys("smoke", (1, 3))


@pytest.mark.parametrize("stage", ["fit", "extract"])
def test_failed_vector_keeps_warning_clock_and_original_error(stage):
    d = curves.WAVE_A[0]
    error = FloatingPointError("a\nb") if stage == "fit" else curves.InvalidInterval("a\nb")
    row = _collect(d, 1, **{f"{stage}_error": error})
    assert not row["levels"]
    assert row["error"]["stage"] == stage
    assert row["error"]["message"] == "a\nb"
    assert row["warnings"] == [["UserWarning", "sample warning"]]
    message = pilot._invalid(row)
    assert "\n" not in message
    record = {
        "class": replication.INVALID_RESULT,
        "stage": replication.ROW_STAGE,
        "message": message,
        "seed": row["sample_seed"],
        "scenarios": d.slug,
        "replicates": "1",
    }
    outcomes = replication.Outcomes(
        keys=[0, 1], fitted=[_collect(d, 0), None], failed=[1], failures=pd.DataFrame([record])
    )
    rows = pilot._vectors(outcomes)
    pilot.check(d, "smoke", [0, 1], rows)
    assert rows[1] == {**row, "failure_record": {k: v for k, v in record.items() if k != "message"}}
    assert rows[1]["replicate"] == 1
    if stage == "extract":
        assert rows[1]["fit_warnings"] == [["Warning", "retained", 2]]
        assert rows[1]["diagnostics"]["fold_fingerprint"] == "folds"


def test_structural_errors_stop_collection():
    d = curves.WAVE_A[0]
    with pytest.raises(ValueError, match="unexpected target"):
        _collect(d, 0, extract_error=ValueError("unexpected target"))
    with pytest.raises(TypeError, match="programming"):
        _collect(d, 0, fit_error=TypeError("programming"))


@pytest.mark.parametrize(
    "kind,stage",
    [
        (replication.FITTING_FAILURE, replication.FIT_STAGE),
        (replication.INVALID_RESULT, replication.ROW_STAGE),
    ],
)
def test_plain_failure_stops_with_original_context(kind, stage):
    record = {"class": kind, "stage": stage, "call": "sample", "message": "OverflowError: escaped"}
    outcomes = replication.Outcomes(
        keys=[6, 7], fitted=[{}, None], failed=[1], failures=pd.DataFrame([record])
    )
    with pytest.raises(RuntimeError, match=r"at 7.*sample.*OverflowError: escaped"):
        pilot._vectors(outcomes)


def test_resume_and_merge_refuse_stale_parts(tmp_path):
    d = curves.WAVE_A[-1]
    spec = {"design": asdict(d), "phase": "smoke", "shard": None, "provenance": "pinned"}
    parts = [tmp_path / "left", tmp_path / "right"]
    rows = [_collect(d, i) for i in (0, 1)]
    for i, part in enumerate(parts):
        request = {**spec, "shard": [i + 1, 2]}
        pilot.prepare(part, request, resume=False)
        pilot.prepare(part, request, resume=True)
        with pytest.raises(ValueError, match="nonempty"):
            pilot.prepare(part, request, resume=False)
        for key, change in (("phase", "pilot"), ("provenance", "moved"), ("shard", [1, 1])):
            with pytest.raises(ValueError, match="differs"):
                pilot.prepare(part, {**request, key: change}, resume=True)
        with gzip.open(part / "vectors.json.gz", "wt", encoding="utf-8") as handle:
            json.dump([rows[i]], handle)
    assert pilot.merge(d, "smoke", spec, parts) == rows
    with pytest.raises(ValueError, match="wrong shard"):
        pilot.merge(d, "smoke", spec, parts[::-1])
    with pytest.raises(ValueError, match="wrong shard"):
        pilot.merge(d, "smoke", spec, parts[:1])
    with pytest.raises(ValueError, match="duplicated"):
        pilot.check(d, "smoke", [0, 1], [rows[0], rows[0]])
    rows[1]["sample_seed"] = rows[0]["sample_seed"]
    with pytest.raises(ValueError, match="identity"):
        pilot.check(d, "smoke", [0, 1], rows)


def test_clipping_diagnostic_uses_scored_rows_and_visit():
    fit = SimpleNamespace(
        regimen=SimpleNamespace(label="arm1"),
        horizon=2,
        converged=False,
        hazard=SimpleNamespace(n_iter=4),
        effective_n=1.4,
        max_weight=5,
        scored_nodes=[SimpleNamespace(time=2, trained_on=np.array([False, True, True]))],
        cumulative_unbounded=np.array([[1, 0.01], [0.02, 0.2], [1, 0.05]]),
        cumulative=np.array([[1, 0.1], [0.1, 0.2], [1, 0.1]]),
    )
    result = SimpleNamespace(
        fits={"fit": fit},
        inference_status="influence_curve",
        provenance=SimpleNamespace(data_fingerprint="data", fold_fingerprint="folds"),
    )
    reading = pilot._diagnostics(result)["fits"][0]
    assert reading["nodes"] == [{"time": 2, "scored": 2, "clipped": 1, "min_raw": 0.05}]
    assert reading["iterations"] == [4]
    assert not reading["converged"]
